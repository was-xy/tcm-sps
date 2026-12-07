"""Softmax-weighted temporal moments of every spatial token: the PyTorch reference and the fused Triton kernels.

This is the only memory-bound loop over time in the project, shared by the attention read-outs F2-F4
(fm/heads.py).  For every sample b, spatial token n, head h and slot k:

    w[t]    = softmax over the valid t of  logit[b, t, n, h K + k] + bias[b, t, h K + k]
    x[t]    = u[b, t, n, h-slice] + vpos[b, t, h-slice]                          (vpos optional)
    mean    = sum_t w[t] x[t]
    square  = sum_t w[t] x[t]^2                                                  (need_square)
    pair[t] = 0.5 (w[t-1] + w[t]) valid[t-1] valid[t]   for t >= 1               (need_lag)
    lag     = sum_t pair[t] x[t-1] x[t]
    mass    = sum_t pair[t]

A sample without any valid step gets all-zero weights (never happens with real data: every PASTIS patch has
acquisitions in the window; the guard only keeps the function defined).

Layouts (D = H * DH channels, HK = H * K):
    u      (B, T, N, D)      tokens projected by the read-out's stem, zero on padded steps
    logit  (B, T, N, HK)     content score of every token and (head, slot)
    bias   (B, T, HK)        per-frame score shared by the tokens of a sample (date term + window prior), optional
    vpos   (B, T, D)         per-frame value encoding, optional
    valid  (B, T)            1 / 0
    mean, square, lag (B, N, K, D);  mass (B, N, H, K)

Paths (same parameters, same function):
    reference   moments_reference: materialises the weights (B, T, N, H, K); the definition and the ground truth.
    fused       FusedMoments: one Triton program per (head, block of tokens, sample) loops twice over time (softmax
                max / sum, then the moments) with the accumulators in registers; the backward is a second kernel
                with two passes.  Nothing of size T x K is ever written except the input / output gradients.
The fused path is used on CUDA tensors when Triton imports (TCM_FM_TRITON=0 forces the reference) and, for the local
equivalence checks, on CPU tensors under the official Triton interpreter (TRITON_INTERPRET=1).  float64 inputs
accumulate in float64, so the interpreter checks are exact up to rounding (exact up to floating-point rounding).
"""

import math
import os

import torch

try:
    import triton
    import triton.language as tl
except ImportError:          # CPU-only installs
    triton = None

NEG_VALUE = -3.0e38          # "minus infinity" that stays finite in float32 arithmetic
TINY_VALUE = 1.0e-30


def triton_available() -> bool:
    return triton is not None and os.environ.get("TCM_FM_TRITON", "1") != "0"


def use_fused(tensor: torch.Tensor) -> bool:
    """The fused path runs on CUDA, or on CPU under the Triton interpreter (local checks only)."""
    if not triton_available():
        return False
    return tensor.is_cuda or os.environ.get("TRITON_INTERPRET", "0") == "1"


# ---------------------------------------------------------------------------
# reference
# ---------------------------------------------------------------------------

def moments_reference(u, logit, bias, vpos, valid, n_heads: int, n_slots: int,
                      need_square: bool, need_lag: bool):
    """The definition (module docstring).  Returns (mean, square, lag, mass); unused outputs are None."""
    b, t, n, d = u.shape
    h, k = n_heads, n_slots
    dh = d // h
    mask = valid.bool()
    logits = logit if bias is None else logit + bias[:, :, None, :]
    logits = logits.view(b, t, n, h, k)
    m5 = mask[:, :, None, None, None]
    logits = logits.masked_fill(~m5, float("-inf"))
    top = logits.amax(dim=1, keepdim=True)
    top = torch.where(torch.isfinite(top), top, torch.zeros_like(top)).detach()
    e = torch.exp(logits - top) * m5.to(u.dtype)
    w = e / e.sum(dim=1, keepdim=True).clamp(min=TINY_VALUE)                    # (B, T, N, H, K)

    x = u if vpos is None else u + vpos[:, :, None, :]
    xh = x.view(b, t, n, h, dh)

    def moment(weights, values):
        out = torch.einsum("btnhk,btnhe->bnkhe", weights, values)
        return out.reshape(b, n, k, d)

    mean = moment(w, xh)
    square = moment(w, xh * xh) if need_square else None
    lag = mass = None
    if need_lag:
        pair_valid = (mask[:, 1:] & mask[:, :-1]).to(u.dtype)[:, :, None, None, None]
        pair = 0.5 * (w[:, :-1] + w[:, 1:]) * pair_valid                     # pair[t - 1] weights (t - 1, t)
        lag = moment(pair, xh[:, :-1] * xh[:, 1:])
        mass = pair.sum(dim=1)                                                 # (B, N, H, K)
    return mean, square, lag, mass


# ---------------------------------------------------------------------------
# Triton kernels
# ---------------------------------------------------------------------------

if triton is not None:
    NEG = tl.constexpr(NEG_VALUE)
    TINY = tl.constexpr(TINY_VALUE)

    @triton.jit
    def _moments_fwd_kernel(
        u_ptr, l_ptr, b_ptr, vp_ptr, v_ptr,
        mean_ptr, sq_ptr, lag_ptr, mass_ptr, smax_ptr, ssum_ptr,
        T, N,
        H: tl.constexpr, K: tl.constexpr, DH: tl.constexpr, K_PAD: tl.constexpr, DH_PAD: tl.constexpr,
        BLOCK_N: tl.constexpr, HAS_BIAS: tl.constexpr, HAS_VPOS: tl.constexpr,
        NEED_SQ: tl.constexpr, NEED_LAG: tl.constexpr, ACC: tl.constexpr,
    ):
        head = tl.program_id(0)
        blk = tl.program_id(1)
        b = tl.program_id(2).to(tl.int64)
        D = H * DH
        HK = H * K
        tok = (blk * BLOCK_N + tl.arange(0, BLOCK_N)).to(tl.int64)
        ks = tl.arange(0, K_PAD)
        ds = tl.arange(0, DH_PAD)
        tok_ok = tok < N
        k_ok = ks < K
        d_ok = ds < DH
        lk_mask = tok_ok[:, None] & k_ok[None, :]
        x_mask = tok_ok[:, None] & d_ok[None, :]
        l_cols = head * K + ks
        x_cols = head * DH + ds

        # pass 1: running max and sum of the softmax over the valid steps
        smax = tl.full((BLOCK_N, K_PAD), NEG, ACC)
        ssum = tl.zeros((BLOCK_N, K_PAD), ACC)
        for t in range(0, T):
            row = b * T + t
            vt = tl.load(v_ptr + row).to(ACC)
            lg = tl.load(l_ptr + (row * N + tok)[:, None] * HK + l_cols[None, :], mask=lk_mask, other=0.0).to(ACC)
            if HAS_BIAS:
                lg += tl.load(b_ptr + row * HK + l_cols, mask=k_ok, other=0.0).to(ACC)[None, :]
            lg = tl.where(vt > 0, lg, NEG)
            new_max = tl.maximum(smax, lg)
            ssum = ssum * tl.exp(smax - new_max) + vt * tl.exp(lg - new_max)
            smax = new_max
        inv = 1.0 / tl.maximum(ssum, TINY)

        # pass 2: the moments
        acc_mean = tl.zeros((BLOCK_N, K_PAD, DH_PAD), ACC)
        acc_sq = tl.zeros((BLOCK_N, K_PAD, DH_PAD), ACC)
        acc_lag = tl.zeros((BLOCK_N, K_PAD, DH_PAD), ACC)
        mass = tl.zeros((BLOCK_N, K_PAD), ACC)
        x_prev = tl.zeros((BLOCK_N, DH_PAD), ACC)
        w_prev = tl.zeros((BLOCK_N, K_PAD), ACC)
        v_prev = tl.load(v_ptr + b * T).to(ACC) * 0.0
        for t in range(0, T):
            row = b * T + t
            vt = tl.load(v_ptr + row).to(ACC)
            lg = tl.load(l_ptr + (row * N + tok)[:, None] * HK + l_cols[None, :], mask=lk_mask, other=0.0).to(ACC)
            if HAS_BIAS:
                lg += tl.load(b_ptr + row * HK + l_cols, mask=k_ok, other=0.0).to(ACC)[None, :]
            w = tl.where(vt > 0, tl.exp(lg - smax) * inv, 0.0)
            x = tl.load(u_ptr + (row * N + tok)[:, None] * D + x_cols[None, :], mask=x_mask, other=0.0).to(ACC)
            if HAS_VPOS:
                x += tl.load(vp_ptr + row * D + x_cols, mask=d_ok, other=0.0).to(ACC)[None, :]
            acc_mean += w[:, :, None] * x[:, None, :]
            if NEED_SQ:
                acc_sq += w[:, :, None] * (x * x)[:, None, :]
            if NEED_LAG:
                pair = 0.5 * (w_prev + w) * (v_prev * vt)
                acc_lag += pair[:, :, None] * (x_prev * x)[:, None, :]
                mass += pair
            x_prev = x
            w_prev = w
            v_prev = vt

        slot = (b * N + tok)[:, None, None] * K + ks[None, :, None]
        out = slot * D + x_cols[None, None, :]
        o_mask = tok_ok[:, None, None] & k_ok[None, :, None] & d_ok[None, None, :]
        tl.store(mean_ptr + out, acc_mean, mask=o_mask)
        if NEED_SQ:
            tl.store(sq_ptr + out, acc_sq, mask=o_mask)
        st = ((b * N + tok)[:, None] * H + head) * K + ks[None, :]
        if NEED_LAG:
            tl.store(lag_ptr + out, acc_lag, mask=o_mask)
            tl.store(mass_ptr + st, mass, mask=lk_mask)
        tl.store(smax_ptr + st, smax, mask=lk_mask)
        tl.store(ssum_ptr + st, ssum, mask=lk_mask)

    @triton.jit
    def _moments_bwd_kernel(
        u_ptr, l_ptr, b_ptr, vp_ptr, v_ptr, smax_ptr, ssum_ptr,
        gm_ptr, gs_ptr, gl_ptr, gM_ptr,
        du_ptr, dl_ptr,
        T, N,
        H: tl.constexpr, K: tl.constexpr, DH: tl.constexpr, K_PAD: tl.constexpr, DH_PAD: tl.constexpr,
        BLOCK_N: tl.constexpr, HAS_BIAS: tl.constexpr, HAS_VPOS: tl.constexpr,
        NEED_SQ: tl.constexpr, NEED_LAG: tl.constexpr, ACC: tl.constexpr,
    ):
        # dx[t] = sum_k w[t] gm + 2 x[t] w[t] gs + pair[t] x[t-1] gl + pair[t+1] x[t+1] gl
        # dpair[t] = sum_d gl x[t-1] x[t] + gM
        # dw[t] = sum_d (gm x[t] + gs x[t]^2) + 0.5 pv[t] dpair[t] + 0.5 pv[t+1] dpair[t+1]
        # dlogit[t] = w[t] (dw[t] - sum_s w[s] dw[s])
        # Pass A writes dx and stores dw in the dlogit buffer; pass B turns dw into dlogit.
        head = tl.program_id(0)
        blk = tl.program_id(1)
        b = tl.program_id(2).to(tl.int64)
        D = H * DH
        HK = H * K
        tok = (blk * BLOCK_N + tl.arange(0, BLOCK_N)).to(tl.int64)
        ks = tl.arange(0, K_PAD)
        ds = tl.arange(0, DH_PAD)
        tok_ok = tok < N
        k_ok = ks < K
        d_ok = ds < DH
        lk_mask = tok_ok[:, None] & k_ok[None, :]
        x_mask = tok_ok[:, None] & d_ok[None, :]
        l_cols = head * K + ks
        x_cols = head * DH + ds

        st = ((b * N + tok)[:, None] * H + head) * K + ks[None, :]
        smax = tl.load(smax_ptr + st, mask=lk_mask, other=0.0).to(ACC)
        inv = 1.0 / tl.maximum(tl.load(ssum_ptr + st, mask=lk_mask, other=1.0).to(ACC), TINY)
        slot = (b * N + tok)[:, None, None] * K + ks[None, :, None]
        out = slot * D + x_cols[None, None, :]
        o_mask = tok_ok[:, None, None] & k_ok[None, :, None] & d_ok[None, None, :]
        gm = tl.load(gm_ptr + out, mask=o_mask, other=0.0).to(ACC)
        gs = tl.zeros((BLOCK_N, K_PAD, DH_PAD), ACC)
        gl = tl.zeros((BLOCK_N, K_PAD, DH_PAD), ACC)
        gM = tl.zeros((BLOCK_N, K_PAD), ACC)
        if NEED_SQ:
            gs = tl.load(gs_ptr + out, mask=o_mask, other=0.0).to(ACC)
        if NEED_LAG:
            gl = tl.load(gl_ptr + out, mask=o_mask, other=0.0).to(ACC)
            gM = tl.load(gM_ptr + st, mask=lk_mask, other=0.0).to(ACC)

        # pass A
        dot = tl.zeros((BLOCK_N, K_PAD), ACC)
        x_prev = tl.zeros((BLOCK_N, DH_PAD), ACC)
        w_prev = tl.zeros((BLOCK_N, K_PAD), ACC)
        v_prev = tl.load(v_ptr + b * T).to(ACC) * 0.0
        row = b * T
        v_cur = tl.load(v_ptr + row).to(ACC)
        lg = tl.load(l_ptr + (row * N + tok)[:, None] * HK + l_cols[None, :], mask=lk_mask, other=0.0).to(ACC)
        if HAS_BIAS:
            lg += tl.load(b_ptr + row * HK + l_cols, mask=k_ok, other=0.0).to(ACC)[None, :]
        w_cur = tl.where(v_cur > 0, tl.exp(lg - smax) * inv, 0.0)
        x_cur = tl.load(u_ptr + (row * N + tok)[:, None] * D + x_cols[None, :], mask=x_mask, other=0.0).to(ACC)
        if HAS_VPOS:
            x_cur += tl.load(vp_ptr + row * D + x_cols, mask=d_ok, other=0.0).to(ACC)[None, :]
        for t in range(0, T):
            row = b * T + t
            # next step (clamped at the last one, whose weight is then zeroed through v_nxt)
            nxt = tl.minimum(t + 1, T - 1)
            nrow = b * T + nxt
            v_nxt = tl.load(v_ptr + nrow).to(ACC) * (nxt - t)
            lgn = tl.load(l_ptr + (nrow * N + tok)[:, None] * HK + l_cols[None, :], mask=lk_mask, other=0.0).to(ACC)
            if HAS_BIAS:
                lgn += tl.load(b_ptr + nrow * HK + l_cols, mask=k_ok, other=0.0).to(ACC)[None, :]
            w_nxt = tl.where(v_nxt > 0, tl.exp(lgn - smax) * inv, 0.0)
            x_nxt = tl.load(u_ptr + (nrow * N + tok)[:, None] * D + x_cols[None, :], mask=x_mask, other=0.0).to(ACC)
            if HAS_VPOS:
                x_nxt += tl.load(vp_ptr + nrow * D + x_cols, mask=d_ok, other=0.0).to(ACC)[None, :]

            dx = tl.sum(w_cur[:, :, None] * gm, axis=1)
            dw = tl.sum(gm * x_cur[:, None, :], axis=2)
            if NEED_SQ:
                dx += 2.0 * x_cur * tl.sum(w_cur[:, :, None] * gs, axis=1)
                dw += tl.sum(gs * (x_cur * x_cur)[:, None, :], axis=2)
            if NEED_LAG:
                pv_cur = v_prev * v_cur
                pv_nxt = v_cur * v_nxt
                pair_cur = 0.5 * (w_prev + w_cur) * pv_cur
                pair_nxt = 0.5 * (w_cur + w_nxt) * pv_nxt
                dx += x_prev * tl.sum(pair_cur[:, :, None] * gl, axis=1)
                dx += x_nxt * tl.sum(pair_nxt[:, :, None] * gl, axis=1)
                dpair_cur = tl.sum(gl * (x_prev * x_cur)[:, None, :], axis=2) + gM
                dpair_nxt = tl.sum(gl * (x_cur * x_nxt)[:, None, :], axis=2) + gM
                dw += 0.5 * pv_cur * dpair_cur + 0.5 * pv_nxt * dpair_nxt
            tl.store(du_ptr + (row * N + tok)[:, None] * D + x_cols[None, :], dx, mask=x_mask)
            tl.store(dl_ptr + (row * N + tok)[:, None] * HK + l_cols[None, :], dw, mask=lk_mask)
            dot += w_cur * dw
            x_prev = x_cur
            w_prev = w_cur
            v_prev = v_cur
            x_cur = x_nxt
            w_cur = w_nxt
            v_cur = v_nxt

        # pass B
        for t in range(0, T):
            row = b * T + t
            vt = tl.load(v_ptr + row).to(ACC)
            lg = tl.load(l_ptr + (row * N + tok)[:, None] * HK + l_cols[None, :], mask=lk_mask, other=0.0).to(ACC)
            if HAS_BIAS:
                lg += tl.load(b_ptr + row * HK + l_cols, mask=k_ok, other=0.0).to(ACC)[None, :]
            w = tl.where(vt > 0, tl.exp(lg - smax) * inv, 0.0)
            offs = (row * N + tok)[:, None] * HK + l_cols[None, :]
            dw = tl.load(dl_ptr + offs, mask=lk_mask, other=0.0).to(ACC)
            tl.store(dl_ptr + offs, w * (dw - dot), mask=lk_mask)


def _launch_config(n_slots: int, head_dim: int):
    k_pad = triton.next_power_of_2(n_slots)
    dh_pad = triton.next_power_of_2(head_dim)
    block_n = max(1, min(32, 2048 // (k_pad * dh_pad)))
    return k_pad, dh_pad, block_n


def _acc_dtype(dtype):
    return tl.float64 if dtype == torch.float64 else tl.float32


class FusedMoments(torch.autograd.Function):
    """Triton path of moments_reference (same arguments; returns 4 tensors, unused ones empty)."""

    @staticmethod
    def forward(ctx, u, logit, bias, vpos, valid, n_heads, n_slots, need_square, need_lag):
        b, t, n, d = u.shape
        h, k = int(n_heads), int(n_slots)
        dh = d // h
        dtype = torch.float64 if u.dtype == torch.float64 else torch.float32
        u = u.to(dtype).contiguous()
        logit = logit.to(dtype).contiguous()
        bias_c = bias.to(dtype).contiguous() if bias is not None else u.new_zeros(1)
        vpos_c = vpos.to(dtype).contiguous() if vpos is not None else u.new_zeros(1)
        valid_f = valid.to(dtype).contiguous()
        mean = u.new_empty((b, n, k, d))
        square = u.new_empty((b, n, k, d)) if need_square else u.new_zeros(0)
        lag = u.new_empty((b, n, k, d)) if need_lag else u.new_zeros(0)
        mass = u.new_empty((b, n, h, k)) if need_lag else u.new_zeros(0)
        smax = u.new_empty((b, n, h, k))
        ssum = u.new_empty((b, n, h, k))
        k_pad, dh_pad, block_n = _launch_config(k, dh)
        grid = (h, triton.cdiv(n, block_n), b)
        _moments_fwd_kernel[grid](
            u, logit, bias_c, vpos_c, valid_f, mean,
            square if need_square else mean, lag if need_lag else mean, mass if need_lag else smax,
            smax, ssum, t, n,
            H=h, K=k, DH=dh, K_PAD=k_pad, DH_PAD=dh_pad, BLOCK_N=block_n,
            HAS_BIAS=bias is not None, HAS_VPOS=vpos is not None, NEED_SQ=bool(need_square),
            NEED_LAG=bool(need_lag), ACC=_acc_dtype(dtype),
        )
        ctx.save_for_backward(u, logit, bias_c, vpos_c, valid_f, smax, ssum)
        ctx.cfg = (h, k, dh, bool(need_square), bool(need_lag), bias is not None, vpos is not None)
        for unused in ([] if need_square else [square]) + ([] if need_lag else [lag, mass]):
            ctx.mark_non_differentiable(unused)
        return mean, square, lag, mass

    @staticmethod
    def backward(ctx, g_mean, g_square, g_lag, g_mass):
        u, logit, bias_c, vpos_c, valid_f, smax, ssum = ctx.saved_tensors
        h, k, dh, need_square, need_lag, has_bias, has_vpos = ctx.cfg
        b, t, n, d = u.shape

        def ready(g, shape):
            return g.to(u.dtype).contiguous() if g is not None and g.numel() else u.new_zeros(shape)

        gm = ready(g_mean, (b, n, k, d))
        gs = ready(g_square, (b, n, k, d)) if need_square else gm
        gl = ready(g_lag, (b, n, k, d)) if need_lag else gm
        gM = ready(g_mass, (b, n, h, k)) if need_lag else smax
        du = torch.empty_like(u)
        dl = torch.empty_like(logit)
        k_pad, dh_pad, block_n = _launch_config(k, dh)
        grid = (h, triton.cdiv(n, block_n), b)
        _moments_bwd_kernel[grid](
            u, logit, bias_c, vpos_c, valid_f, smax, ssum, gm, gs, gl, gM, du, dl, t, n,
            H=h, K=k, DH=dh, K_PAD=k_pad, DH_PAD=dh_pad, BLOCK_N=block_n,
            HAS_BIAS=has_bias, HAS_VPOS=has_vpos, NEED_SQ=need_square, NEED_LAG=need_lag,
            ACC=_acc_dtype(u.dtype),
        )
        d_bias = dl.sum(dim=2) if has_bias and ctx.needs_input_grad[2] else None
        d_vpos = du.sum(dim=2) if has_vpos and ctx.needs_input_grad[3] else None
        return du, dl, d_bias, d_vpos, None, None, None, None, None


def softmax_moments(u, logit, bias, vpos, valid, n_heads: int, n_slots: int,
                    need_square: bool = False, need_lag: bool = False, fused=None):
    """Entry point.  fused=None picks the path from the tensors (use_fused); True / False force it.
    Returns (mean, square, lag, mass) with None for the outputs that were not requested."""
    if fused is None:
        fused = use_fused(u)
    if not fused:
        return moments_reference(u, logit, bias, vpos, valid, n_heads, n_slots, need_square, need_lag)
    mean, square, lag, mass = FusedMoments.apply(u, logit, bias, vpos, valid, n_heads, n_slots,
                                                 need_square, need_lag)
    if u.dtype not in (torch.float32, torch.float64):
        mean = mean.to(u.dtype)
    return (mean, square if need_square else None, lag if need_lag else None, mass if need_lag else None)
