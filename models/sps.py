"""Vector-free soft-parcel statistics (SPS) over dilated spatial neighborhoods.

Aggregates attention-weighted local mean and standard deviation across content-similar
neighbors on each fused seasonal window map (weights shared across the K maps).
Includes both PyTorch reference and numerically equivalent fused Triton kernels.
"""

import os
from typing import List, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    import triton
    import triton.language as tl
except ImportError:  # CPU-only installs, Windows
    triton = None

#: Optional flag to invoke kernel wrappers on CPU tensors when using an interpreter.
KERNEL_ON_CPU = False


def _use_fused(tensor) -> bool:
    if triton is None or os.environ.get("SITS_SPS_TRITON", "1") == "0":
        return False
    if not (tensor.is_cuda or KERNEL_ON_CPU):
        return False
    return tensor.dtype != torch.float64 or getattr(triton, "__float64__", False)


# ---- fused image mode ----
#
# Layout: q, k (M, H, P, QK), v (M, H, P, DH) contiguous, P = height x width,
# rel_bias (H, T), seg (B, S, P) int32 with B = M / MAPS, seg_beta (H, S).
# Window offset t: (dy, dx) = ((t // side - R) * STEP, (t % side - R) * STEP).

if triton is not None:

    @triton.jit
    def _sps_fwd_kernel(
        q_ptr, k_ptr, v_ptr, bias_ptr, seg_ptr, beta_ptr,
        mean_ptr, square_ptr, smax_ptr, ssum_ptr,
        P, WIDTH, HEIGHT, T, R, STEP, MAPS, S, scale,
        H: tl.constexpr, QK: tl.constexpr, DH: tl.constexpr, QK_PAD: tl.constexpr, DH_PAD: tl.constexpr,
        S_PAD: tl.constexpr, BLOCK_P: tl.constexpr, HAS_QK: tl.constexpr, HAS_SEG: tl.constexpr,
    ):
        blk = tl.program_id(0)
        head = tl.program_id(1)
        m = tl.program_id(2)
        pix = blk * BLOCK_P + tl.arange(0, BLOCK_P)
        pix_ok = pix < P
        y = pix // WIDTH
        x = pix % WIDTH
        qs = tl.arange(0, QK_PAD)
        ds = tl.arange(0, DH_PAD)
        ss = tl.arange(0, S_PAD)
        q_ok = qs < QK
        d_ok = ds < DH
        s_ok = ss < S
        mh = m.to(tl.int64) * H + head
        q_base = mh * P * QK
        v_base = mh * P * DH
        side = 2 * R + 1
        if HAS_QK:
            q = tl.load(q_ptr + q_base + pix[:, None] * QK + qs[None, :],
                        mask=pix_ok[:, None] & q_ok[None, :], other=0.0)
        if HAS_SEG:
            seg_base = (m // MAPS).to(tl.int64) * S * P
            seg_c = tl.load(seg_ptr + seg_base + ss[None, :] * P + pix[:, None],
                            mask=pix_ok[:, None] & s_ok[None, :], other=0)
            beta = tl.load(beta_ptr + head * S + ss, mask=s_ok, other=0.0)

        # pass 1: the largest logit of the window
        smax = tl.full((BLOCK_P,), -1.0e30, tl.float32)
        for t in range(0, T):
            ny = y + (t // side - R) * STEP
            nx = x + (t % side - R) * STEP
            inside = pix_ok & (ny >= 0) & (ny < HEIGHT) & (nx >= 0) & (nx < WIDTH)
            npix = ny * WIDTH + nx
            logit = tl.zeros((BLOCK_P,), tl.float32) + tl.load(bias_ptr + head * T + t)
            if HAS_QK:
                kn = tl.load(k_ptr + q_base + npix[:, None] * QK + qs[None, :],
                             mask=inside[:, None] & q_ok[None, :], other=0.0)
                logit += tl.sum(q * kn, axis=1) * scale
            if HAS_SEG:
                seg_n = tl.load(seg_ptr + seg_base + ss[None, :] * P + npix[:, None],
                                mask=inside[:, None] & s_ok[None, :], other=0)
                same = (seg_n == seg_c) & (seg_c > 0)
                logit += tl.sum(tl.where(same, beta[None, :], 0.0), axis=1)
            smax = tl.where(inside, tl.maximum(smax, logit), smax)

        # pass 2: softmax sum and the two moments
        ssum = tl.zeros((BLOCK_P,), tl.float32)
        acc_mean = tl.zeros((BLOCK_P, DH_PAD), tl.float32)
        acc_square = tl.zeros((BLOCK_P, DH_PAD), tl.float32)
        for t in range(0, T):
            ny = y + (t // side - R) * STEP
            nx = x + (t % side - R) * STEP
            inside = pix_ok & (ny >= 0) & (ny < HEIGHT) & (nx >= 0) & (nx < WIDTH)
            npix = ny * WIDTH + nx
            logit = tl.zeros((BLOCK_P,), tl.float32) + tl.load(bias_ptr + head * T + t)
            if HAS_QK:
                kn = tl.load(k_ptr + q_base + npix[:, None] * QK + qs[None, :],
                             mask=inside[:, None] & q_ok[None, :], other=0.0)
                logit += tl.sum(q * kn, axis=1) * scale
            if HAS_SEG:
                seg_n = tl.load(seg_ptr + seg_base + ss[None, :] * P + npix[:, None],
                                mask=inside[:, None] & s_ok[None, :], other=0)
                same = (seg_n == seg_c) & (seg_c > 0)
                logit += tl.sum(tl.where(same, beta[None, :], 0.0), axis=1)
            w = tl.where(inside, tl.exp(tl.minimum(logit - smax, 0.0)), 0.0)
            vn = tl.load(v_ptr + v_base + npix[:, None] * DH + ds[None, :],
                         mask=inside[:, None] & d_ok[None, :], other=0.0)
            ssum += w
            acc_mean += w[:, None] * vn
            acc_square += w[:, None] * (vn * vn)
        inv = 1.0 / tl.maximum(ssum, 1e-30)
        out = v_base + pix[:, None] * DH + ds[None, :]
        o_mask = pix_ok[:, None] & d_ok[None, :]
        tl.store(mean_ptr + out, acc_mean * inv[:, None], mask=o_mask)
        tl.store(square_ptr + out, acc_square * inv[:, None], mask=o_mask)
        st = mh * P + pix
        tl.store(smax_ptr + st, smax, mask=pix_ok)
        tl.store(ssum_ptr + st, ssum, mask=pix_ok)

    @triton.jit
    def _sps_bwd_query_kernel(
        q_ptr, k_ptr, v_ptr, bias_ptr, seg_ptr, beta_ptr,
        mean_ptr, square_ptr, smax_ptr, ssum_ptr, gmean_ptr, gsquare_ptr,
        dq_ptr, dot_ptr, dbias_ptr, dbeta_ptr,
        P, WIDTH, HEIGHT, T, R, STEP, MAPS, S, scale, NBLK,
        H: tl.constexpr, QK: tl.constexpr, DH: tl.constexpr, QK_PAD: tl.constexpr, DH_PAD: tl.constexpr,
        S_PAD: tl.constexpr, T_PAD: tl.constexpr, BLOCK_P: tl.constexpr, HAS_QK: tl.constexpr,
        HAS_SEG: tl.constexpr,
    ):
        # dL/dlogit_t = w_t (dL/dw_t - sum_s w_s dL/dw_s), dL/dw_t = <g_mean, v_t> + <g_square, v_t^2>,
        # and sum_s w_s dL/dw_s = <g_mean, mean> + <g_square, square> (the "dot").
        blk = tl.program_id(0)
        head = tl.program_id(1)
        m = tl.program_id(2)
        pix = blk * BLOCK_P + tl.arange(0, BLOCK_P)
        pix_ok = pix < P
        y = pix // WIDTH
        x = pix % WIDTH
        qs = tl.arange(0, QK_PAD)
        ds = tl.arange(0, DH_PAD)
        ss = tl.arange(0, S_PAD)
        ts = tl.arange(0, T_PAD)
        q_ok = qs < QK
        d_ok = ds < DH
        s_ok = ss < S
        mh = m.to(tl.int64) * H + head
        q_base = mh * P * QK
        v_base = mh * P * DH
        side = 2 * R + 1
        out = v_base + pix[:, None] * DH + ds[None, :]
        o_mask = pix_ok[:, None] & d_ok[None, :]
        g_mean = tl.load(gmean_ptr + out, mask=o_mask, other=0.0)
        g_square = tl.load(gsquare_ptr + out, mask=o_mask, other=0.0)
        mean = tl.load(mean_ptr + out, mask=o_mask, other=0.0)
        square = tl.load(square_ptr + out, mask=o_mask, other=0.0)
        dot = tl.sum(g_mean * mean + g_square * square, axis=1)
        st = mh * P + pix
        smax = tl.load(smax_ptr + st, mask=pix_ok, other=0.0)
        ssum = tl.load(ssum_ptr + st, mask=pix_ok, other=1.0)
        inv = 1.0 / tl.maximum(ssum, 1e-30)
        if HAS_QK:
            q = tl.load(q_ptr + q_base + pix[:, None] * QK + qs[None, :],
                        mask=pix_ok[:, None] & q_ok[None, :], other=0.0)
            acc_q = tl.zeros((BLOCK_P, QK_PAD), tl.float32)
        if HAS_SEG:
            seg_base = (m // MAPS).to(tl.int64) * S * P
            seg_c = tl.load(seg_ptr + seg_base + ss[None, :] * P + pix[:, None],
                            mask=pix_ok[:, None] & s_ok[None, :], other=0)
            beta = tl.load(beta_ptr + head * S + ss, mask=s_ok, other=0.0)
            acc_beta = tl.zeros((S_PAD,), tl.float32)
        acc_bias = tl.zeros((T_PAD,), tl.float32)
        for t in range(0, T):
            ny = y + (t // side - R) * STEP
            nx = x + (t % side - R) * STEP
            inside = pix_ok & (ny >= 0) & (ny < HEIGHT) & (nx >= 0) & (nx < WIDTH)
            npix = ny * WIDTH + nx
            logit = tl.zeros((BLOCK_P,), tl.float32) + tl.load(bias_ptr + head * T + t)
            if HAS_QK:
                kn = tl.load(k_ptr + q_base + npix[:, None] * QK + qs[None, :],
                             mask=inside[:, None] & q_ok[None, :], other=0.0)
                logit += tl.sum(q * kn, axis=1) * scale
            if HAS_SEG:
                seg_n = tl.load(seg_ptr + seg_base + ss[None, :] * P + npix[:, None],
                                mask=inside[:, None] & s_ok[None, :], other=0)
                same = (seg_n == seg_c) & (seg_c > 0)
                logit += tl.sum(tl.where(same, beta[None, :], 0.0), axis=1)
            w = tl.where(inside, tl.exp(tl.minimum(logit - smax, 0.0)) * inv, 0.0)
            vn = tl.load(v_ptr + v_base + npix[:, None] * DH + ds[None, :],
                         mask=inside[:, None] & d_ok[None, :], other=0.0)
            dw = tl.sum(g_mean * vn + g_square * (vn * vn), axis=1)
            dl = w * (dw - dot)
            if HAS_QK:
                acc_q += dl[:, None] * kn
            if HAS_SEG:
                acc_beta += tl.sum(tl.where(same, dl[:, None], 0.0), axis=0)
            acc_bias += tl.where(ts == t, tl.sum(dl, axis=0), 0.0)
        if HAS_QK:
            tl.store(dq_ptr + q_base + pix[:, None] * QK + qs[None, :], acc_q * scale,
                     mask=pix_ok[:, None] & q_ok[None, :])
        tl.store(dot_ptr + st, dot, mask=pix_ok)
        part = mh * NBLK + blk
        tl.store(dbias_ptr + part * T_PAD + ts, acc_bias)
        if HAS_SEG:
            tl.store(dbeta_ptr + part * S_PAD + ss, acc_beta)

    @triton.jit
    def _sps_bwd_key_kernel(
        q_ptr, k_ptr, v_ptr, bias_ptr, seg_ptr, beta_ptr,
        smax_ptr, ssum_ptr, dot_ptr, gmean_ptr, gsquare_ptr, dk_ptr, dv_ptr,
        P, WIDTH, HEIGHT, T, R, STEP, MAPS, S, scale,
        H: tl.constexpr, QK: tl.constexpr, DH: tl.constexpr, QK_PAD: tl.constexpr, DH_PAD: tl.constexpr,
        S_PAD: tl.constexpr, BLOCK_P: tl.constexpr, HAS_QK: tl.constexpr, HAS_SEG: tl.constexpr,
    ):
        # Pixel n is the neighbour t of the query p = n - offset_t (when p is inside).
        blk = tl.program_id(0)
        head = tl.program_id(1)
        m = tl.program_id(2)
        pix = blk * BLOCK_P + tl.arange(0, BLOCK_P)
        pix_ok = pix < P
        y = pix // WIDTH
        x = pix % WIDTH
        qs = tl.arange(0, QK_PAD)
        ds = tl.arange(0, DH_PAD)
        ss = tl.arange(0, S_PAD)
        q_ok = qs < QK
        d_ok = ds < DH
        s_ok = ss < S
        mh = m.to(tl.int64) * H + head
        q_base = mh * P * QK
        v_base = mh * P * DH
        side = 2 * R + 1
        vn = tl.load(v_ptr + v_base + pix[:, None] * DH + ds[None, :],
                     mask=pix_ok[:, None] & d_ok[None, :], other=0.0)
        acc_v = tl.zeros((BLOCK_P, DH_PAD), tl.float32)
        if HAS_QK:
            kn = tl.load(k_ptr + q_base + pix[:, None] * QK + qs[None, :],
                         mask=pix_ok[:, None] & q_ok[None, :], other=0.0)
            acc_k = tl.zeros((BLOCK_P, QK_PAD), tl.float32)
        if HAS_SEG:
            seg_base = (m // MAPS).to(tl.int64) * S * P
            seg_n = tl.load(seg_ptr + seg_base + ss[None, :] * P + pix[:, None],
                            mask=pix_ok[:, None] & s_ok[None, :], other=0)
            beta = tl.load(beta_ptr + head * S + ss, mask=s_ok, other=0.0)
        for t in range(0, T):
            py = y - (t // side - R) * STEP
            px = x - (t % side - R) * STEP
            qin = pix_ok & (py >= 0) & (py < HEIGHT) & (px >= 0) & (px < WIDTH)
            qpix = py * WIDTH + px
            logit = tl.zeros((BLOCK_P,), tl.float32) + tl.load(bias_ptr + head * T + t)
            if HAS_QK:
                qp = tl.load(q_ptr + q_base + qpix[:, None] * QK + qs[None, :],
                             mask=qin[:, None] & q_ok[None, :], other=0.0)
                logit += tl.sum(qp * kn, axis=1) * scale
            if HAS_SEG:
                seg_q = tl.load(seg_ptr + seg_base + ss[None, :] * P + qpix[:, None],
                                mask=qin[:, None] & s_ok[None, :], other=0)
                same = (seg_n == seg_q) & (seg_q > 0)
                logit += tl.sum(tl.where(same, beta[None, :], 0.0), axis=1)
            qst = mh * P + qpix
            smax = tl.load(smax_ptr + qst, mask=qin, other=0.0)
            ssum = tl.load(ssum_ptr + qst, mask=qin, other=1.0)
            dot = tl.load(dot_ptr + qst, mask=qin, other=0.0)
            w = tl.where(qin, tl.exp(tl.minimum(logit - smax, 0.0)) / tl.maximum(ssum, 1e-30), 0.0)
            qout = v_base + qpix[:, None] * DH + ds[None, :]
            g_mean = tl.load(gmean_ptr + qout, mask=qin[:, None] & d_ok[None, :], other=0.0)
            g_square = tl.load(gsquare_ptr + qout, mask=qin[:, None] & d_ok[None, :], other=0.0)
            dw = tl.sum(g_mean * vn + g_square * (vn * vn), axis=1)
            dl = w * (dw - dot)
            if HAS_QK:
                acc_k += dl[:, None] * qp
            acc_v += w[:, None] * (g_mean + 2.0 * vn * g_square)
        tl.store(dv_ptr + v_base + pix[:, None] * DH + ds[None, :], acc_v,
                 mask=pix_ok[:, None] & d_ok[None, :])
        if HAS_QK:
            tl.store(dk_ptr + q_base + pix[:, None] * QK + qs[None, :], acc_k * scale,
                     mask=pix_ok[:, None] & q_ok[None, :])


def _sps_config(qk: int, dh: int, s: int, t: int):
    pad = triton.next_power_of_2
    return pad(max(qk, 1)), pad(dh), pad(max(s, 1)), pad(t)


BLOCK_FWD, BLOCK_BWD = 64, 32


class _FusedImageStatistics(torch.autograd.Function):
    """Window softmax + first and second moments of image-mode SPS in Triton.

    q, k (M, H, P, QK) or None (uniform attention), v (M, H, P, DH), rel_bias
    (H, T), seg_beta (H, S) or None, seg (B, S, P) int32 or None ->
    mean, square (M, H, P, DH): sum_t w_t v_t and sum_t w_t v_t^2.
    with_lse: also lse (M, H, P) = log sum_t exp(logit_t), the log of the
    unnormalised window mass, from the max and the sum the kernel keeps anyway; it is not differentiable (PS
    uses the effective support size as a known quantity of the previous step, as Polzehl & Spokoiny).
    """

    @staticmethod
    def forward(ctx, q, k, v, rel_bias, seg_beta, seg, height, width, radius, step, maps, scale, with_lse=False):
        m, h, p, dh = v.shape
        has_qk, has_seg = q is not None, seg is not None
        qk = q.shape[-1] if has_qk else 1
        s = seg.shape[1] if has_seg else 1
        t = (2 * radius + 1) ** 2
        qk_pad, dh_pad, s_pad, _ = _sps_config(qk, dh, s, t)
        q_arg = q if has_qk else v
        k_arg = k if has_qk else v
        seg_arg = seg if has_seg else torch.zeros(1, dtype=torch.int32, device=v.device)
        beta_arg = seg_beta.to(v.dtype).contiguous() if has_seg else rel_bias
        mean, square = torch.empty_like(v), torch.empty_like(v)
        smax, ssum = v.new_empty((m, h, p)), v.new_empty((m, h, p))
        _sps_fwd_kernel[(triton.cdiv(p, BLOCK_FWD), h, m)](
            q_arg, k_arg, v, rel_bias, seg_arg, beta_arg, mean, square, smax, ssum,
            p, width, height, t, radius, step, maps, s, float(scale),
            H=h, QK=qk, DH=dh, QK_PAD=qk_pad, DH_PAD=dh_pad, S_PAD=s_pad, BLOCK_P=BLOCK_FWD,
            HAS_QK=has_qk, HAS_SEG=has_seg, num_warps=4,
        )
        ctx.save_for_backward(q_arg, k_arg, v, rel_bias, seg_arg, beta_arg, mean, square, smax, ssum)
        ctx.config = (has_qk, has_seg, height, width, radius, step, maps, float(scale), qk, s, t)
        if with_lse:
            lse = smax + torch.log(ssum)
            ctx.mark_non_differentiable(lse)
            return mean, square, lse
        return mean, square

    @staticmethod
    def backward(ctx, grad_mean, grad_square, *grad_lse):          # lse is not differentiable
        q, k, v, rel_bias, seg, beta, mean, square, smax, ssum = ctx.saved_tensors
        has_qk, has_seg, height, width, radius, step, maps, scale, qk, s, t = ctx.config
        m, h, p, dh = v.shape
        qk_pad, dh_pad, s_pad, t_pad = _sps_config(qk, dh, s, t)
        grad_mean = torch.zeros_like(v) if grad_mean is None else grad_mean.to(v.dtype).contiguous()
        grad_square = torch.zeros_like(v) if grad_square is None else grad_square.to(v.dtype).contiguous()
        nblk = triton.cdiv(p, BLOCK_BWD)
        dq = torch.empty_like(q) if has_qk else v
        dk = torch.empty_like(k) if has_qk else v
        dv = torch.empty_like(v)
        dot = v.new_empty((m, h, p))
        dbias = v.new_empty((m, h, nblk, t_pad))
        dbeta = v.new_empty((m, h, nblk, s_pad)) if has_seg else dbias
        common = dict(H=h, QK=qk, DH=dh, QK_PAD=qk_pad, DH_PAD=dh_pad, S_PAD=s_pad, BLOCK_P=BLOCK_BWD,
                      HAS_QK=has_qk, HAS_SEG=has_seg, num_warps=4)
        _sps_bwd_query_kernel[(nblk, h, m)](
            q, k, v, rel_bias, seg, beta, mean, square, smax, ssum, grad_mean, grad_square,
            dq, dot, dbias, dbeta, p, width, height, t, radius, step, maps, s, scale, nblk,
            T_PAD=t_pad, **common,
        )
        _sps_bwd_key_kernel[(nblk, h, m)](
            q, k, v, rel_bias, seg, beta, smax, ssum, dot, grad_mean, grad_square, dk, dv,
            p, width, height, t, radius, step, maps, s, scale, **common,
        )
        grad_bias = dbias.sum(dim=(0, 2))[:, :t]
        grad_beta = dbeta.sum(dim=(0, 2))[:, :s] if has_seg else None
        return (dq if has_qk else None, dk if has_qk else None, dv, grad_bias, grad_beta,
                None, None, None, None, None, None, None, None)


class SoftParcelStatistics(nn.Module):
    """Dense image-mode SPS over a (2r+1)x(2r+1) dilated window (default r=3, dilation=2 -> 7x7 sampled points over a 13x13 pixel footprint).

    Computes attention-weighted local mean mu_i and std sigma_i with learnable relative position
    bias b_h and outputs z_i + to_out([mu_i, sigma_i]), zero-initialized as an identity residual.
    """

    FUSED_CHUNK = 16

    def __init__(self, dim: int, heads: int = 4, qk_dim: int = 8, radius: int = 3, dilation: int = 2,
                 chunk: int = 4, eps: float = 1e-6):
        super().__init__()
        assert dim % heads == 0, (dim, heads)
        assert radius >= 1 and dilation >= 1
        self.dim, self.heads, self.head_dim, self.qk_dim = dim, heads, dim // heads, qk_dim
        self.radius, self.dilation, self.chunk, self.eps = radius, dilation, max(1, chunk), eps
        self.norm = nn.LayerNorm(dim)
        self.to_v = nn.Linear(dim, dim, bias=False)
        self.to_q = nn.Linear(dim, heads * qk_dim, bias=False)
        self.to_k = nn.Linear(dim, heads * qk_dim, bias=False)
        self.rel_bias = nn.Parameter(torch.zeros(heads, (2 * radius + 1) ** 2))
        self.to_out = nn.Sequential(nn.LayerNorm(2 * dim), nn.Linear(2 * dim, dim), nn.GELU(), nn.Linear(dim, dim))
        nn.init.zeros_(self.to_out[-1].weight)
        nn.init.zeros_(self.to_out[-1].bias)

    def offsets(self) -> List[Tuple[int, int]]:
        """Row-major neighborhood offsets (dy, dx) in pixels aligned with rel_bias[:, t]."""
        r, step = self.radius, self.dilation
        return [(dy * step, dx * step) for dy in range(-r, r + 1) for dx in range(-r, r + 1)]

    @staticmethod
    def neighbours(x: torch.Tensor, offsets, pad: int) -> torch.Tensor:
        """(M, C, H, W) -> (M, C, T, H, W): x at (y + dy, x + dx) for every offset, 0 outside."""
        height, width = x.shape[-2:]
        padded = F.pad(x, (pad, pad, pad, pad))
        return torch.stack([padded[..., pad + dy:pad + dy + height, pad + dx:pad + dx + width]
                            for dy, dx in offsets], dim=2)

    def image_statistics(self, z: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Reference PyTorch path: z (M, d, H, W) -> (mean, std) in float32."""
        m, d, height, width = z.shape
        h, dh = self.heads, self.head_dim
        offsets, pad = self.offsets(), self.radius * self.dilation
        t = len(offsets)
        u = self.norm(z.permute(0, 2, 3, 1))                                   # (M, H, W, d)
        values = self.to_v(u).permute(0, 3, 1, 2)                              # (M, d, H, W)
        inside = self.neighbours(z.new_ones(1, 1, height, width), offsets, pad) > 0   # (1, 1, T, H, W)
        logits = self.rel_bias.float()[None, :, :, None, None]                 # (1, h, T, 1, 1)
        q = self.to_q(u).permute(0, 3, 1, 2).reshape(m, h, self.qk_dim, height, width)
        k = self.neighbours(self.to_k(u).permute(0, 3, 1, 2), offsets, pad)
        k = k.reshape(m, h, self.qk_dim, t, height, width)
        logits = logits + torch.einsum("mhcyx,mhctyx->mhtyx", q, k).float() * self.qk_dim ** -0.5
        logits = logits.expand(m, h, t, height, width).masked_fill(~inside, torch.finfo(torch.float32).min)
        with torch.autocast(device_type=z.device.type, enabled=False):
            weights = torch.softmax(logits, dim=2)                             # (M, h, T, H, W)
            v = self.neighbours(values.float(), offsets, pad).reshape(m, h, dh, t, height, width)
            mean = torch.einsum("mhtyx,mhctyx->mhcyx", weights, v)
            square = torch.einsum("mhtyx,mhctyx->mhcyx", weights, v * v)
            std = torch.sqrt((square - mean * mean).clamp(min=0.0) + self.eps)
        return mean.reshape(m, d, height, width), std.reshape(m, d, height, width)

    def fused_image_statistics(self, z: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Fused Triton kernel path equivalent to _stats_ref."""
        m, d, height, width = z.shape
        h, dh, p = self.heads, self.head_dim, height * width
        dtype = torch.float64 if z.dtype == torch.float64 else torch.float32
        with torch.autocast(device_type=z.device.type, enabled=False):
            u = self.norm(z.permute(0, 2, 3, 1).to(dtype))                     # (M, H, W, d)

            def heads_first(x, width_):
                return x.reshape(m, p, h, width_).permute(0, 2, 1, 3).contiguous()

            v = heads_first(self.to_v(u), dh)
            q = heads_first(self.to_q(u), self.qk_dim)
            k = heads_first(self.to_k(u), self.qk_dim)
            mean, square = _FusedImageStatistics.apply(
                q, k, v, self.rel_bias.to(dtype).contiguous(), None, None, height, width,
                self.radius, self.dilation, 1, self.qk_dim ** -0.5, False)
            std = torch.sqrt((square - mean * mean).clamp(min=0.0) + self.eps)

        def maps(x):                                                          # (M, h, P, dh) -> (M, d, H, W)
            return x.permute(0, 1, 3, 2).reshape(m, d, height, width)

        return maps(mean), maps(std)

    def _out(self, z, mean, std):
        stats = torch.cat([mean, std], dim=1).permute(0, 2, 3, 1).to(z.dtype)   # (M, H, W, 2d)
        return z + self.to_out(stats).permute(0, 3, 1, 2)

    def forward_image(self, z: torch.Tensor) -> torch.Tensor:
        """Apply SPS independently to each map: (M, d, H, W) -> (M, d, H, W)."""
        if _use_fused(z):
            return self._out(z, *self.fused_image_statistics(z))
        parts = []
        for start in range(0, z.shape[0], self.chunk):
            part = z[start:start + self.chunk]
            parts.append(self._out(part, *self.image_statistics(part)))
        return torch.cat(parts, dim=0)


def map_statistics(sps: SoftParcelStatistics, maps: torch.Tensor) -> torch.Tensor:
    """SPS on every map of a batch: (B, K, d, H, W) -> (B, K, d, H, W), shared weights over the K maps."""
    b, k = maps.shape[:2]
    out = sps.forward_image(maps.reshape(b * k, *maps.shape[2:]))
    return out.view(b, k, *out.shape[1:])
