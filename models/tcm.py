"""Temporal Compression Module (TCM) with circular seasonal calendar priors.

Compresses asynchronous variable-length per-pixel time series into K seasonal
window summary maps via softmax-weighted mean and standard deviation.
Runs fused Triton kernels on CUDA (models/tcm_kernels.py) and an equivalent
PyTorch reference path on CPU.
"""

import gc
import math
import os

import torch
import torch.nn as nn

from models.time_encoding import TWO_PI, YEAR_DAYS, TimeEncoder, temporal_coordinates

try:
    import triton
    import triton.language as tl
except ImportError:  # CPU-only installs, Windows
    triton = None

from models.tcm_kernels import _slot_stats_config
if triton is not None:
    from models.tcm_kernels import _slot_stats_bwd_kernel, _slot_stats_fwd_kernel

#: Optional flag to invoke kernel wrappers on CPU tensors when using an interpreter.
KERNEL_ON_CPU = False

# DataLoader workers fork after the kernels are compiled; collecting the garbage before every fork avoids the LLVM
# guards against Triton 3.1 thread-pool issues on worker processes.
if triton is not None and not getattr(triton, "__emulated__", False) and hasattr(os, "register_at_fork"):
    os.register_at_fork(before=gc.collect)

DESCRIPTORS = {"mean": 1, "std": 2}


def _use_triton(tensor) -> bool:
    if triton is None or os.environ.get("SITS_TCM_TRITON", "1") == "0":
        return False
    return tensor.is_cuda or KERNEL_ON_CPU


def _use_fused(tensor) -> bool:
    if not _use_triton(tensor) or os.environ.get("SITS_TCM_FUSED", "1") == "0":
        return False
    # float64 is only used in interpreter validation paths.
    return tensor.dtype != torch.float64 or getattr(triton, "__float64__", False)


def trunc_normal(tensor: torch.Tensor, std: float = 0.02) -> torch.Tensor:
    """Truncated normal initialization matching timm trunc_normal_(t, std=0.02, a=-2, b=2)."""
    return nn.init.trunc_normal_(tensor, std=std, a=-2.0, b=2.0)


# ---- fused per-pixel TCM ----
#
# The reference path below runs every step of the per-pixel attention as a
# separate PyTorch operation on (B * N, heads, K, T) or (B * N * T, dim)
# tensors, for the padded steps as well.  The fused path keeps the same
# parameters and the same mathematics but touches the full-resolution features
# only a few times:
#
# * only the valid steps are processed: they are compacted frame by frame,
#   rows (frame, pixel) = f * N + n, with a (B,) table of first frames and counts
#   (packed valid-frame table), so collate padding costs nothing;
# * stem: the two Linear layers are plain GEMMs (no bias); bias + GroupNorm +
#   ReLU is one row kernel, and the second one also returns the LayerNorm of
#   the features used by the keys;
# * keys are never formed: to_k and the queries fold into one (heads * K, dim)
#   matrix, so logits = LN(v) @ fold^T;
# * one kernel computes, per pixel and head, the softmax over the frames (with
#   the per-frame bias: untied position term + window prior when calendar=True,
#   or zero bias when calendar=False), the value encoding, and the weighted mean
#   and standard deviation, writing cat([mean, spread]) directly. Its backward
#   is one pass over the frames (models/tcm_kernels.py).
#
# All reductions are deterministic (per-program partial sums reduced on the host,
# no atomics).  The fused path works in float32 whatever the autocast state.

if triton is not None:

    @triton.jit
    def _stem_norm_fwd_kernel(
        h_ptr, bias_ptr, gn_w_ptr, gn_b_ptr, y_ptr, mean_ptr, rstd_ptr,
        ln_w_ptr, ln_b_ptr, u_ptr, ln_mean_ptr, ln_rstd_ptr,
        R, eps, ln_eps,
        G: tl.constexpr, CG: tl.constexpr, G_PAD: tl.constexpr, CG_PAD: tl.constexpr,
        BLOCK_R: tl.constexpr, HAS_LN: tl.constexpr,
    ):
        # y = relu(GroupNorm(h + bias)) and, with HAS_LN, u = LayerNorm(y), per row.
        pid = tl.program_id(0)
        rows = pid.to(tl.int64) * BLOCK_R + tl.arange(0, BLOCK_R)
        gs = tl.arange(0, G_PAD)
        cs = tl.arange(0, CG_PAD)
        ch = gs[:, None] * CG + cs[None, :]                                # (G, CG) channel index
        ch_ok = (gs < G)[:, None] & (cs < CG)[None, :]
        row_ok = rows < R
        offs = rows[:, None, None] * (G * CG) + ch[None, :, :]
        mask = row_ok[:, None, None] & ch_ok[None, :, :]

        x = tl.load(h_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        x = tl.where(mask, x + tl.load(bias_ptr + ch, mask=ch_ok, other=0.0)[None, :, :], 0.0)
        mean = tl.sum(x, axis=2) / CG                                       # (BLOCK_R, G)
        xc = tl.where(mask, x - mean[:, :, None], 0.0)
        var = tl.sum(xc * xc, axis=2) / CG
        rstd = 1.0 / tl.sqrt(var + eps)
        gn_w = tl.load(gn_w_ptr + ch, mask=ch_ok, other=0.0)
        gn_b = tl.load(gn_b_ptr + ch, mask=ch_ok, other=0.0)
        y = tl.where(mask, tl.maximum(xc * rstd[:, :, None] * gn_w[None, :, :] + gn_b[None, :, :], 0.0), 0.0)
        tl.store(y_ptr + offs, y, mask=mask)
        st = rows[:, None] * G + gs[None, :]
        st_mask = row_ok[:, None] & (gs < G)[None, :]
        tl.store(mean_ptr + st, mean, mask=st_mask)
        tl.store(rstd_ptr + st, rstd, mask=st_mask)
        if HAS_LN:
            ln_mean = tl.sum(tl.sum(y, axis=2), axis=1) / (G * CG)
            yc = tl.where(mask, y - ln_mean[:, None, None], 0.0)
            ln_var = tl.sum(tl.sum(yc * yc, axis=2), axis=1) / (G * CG)
            ln_rstd = 1.0 / tl.sqrt(ln_var + ln_eps)
            ln_w = tl.load(ln_w_ptr + ch, mask=ch_ok, other=0.0)
            ln_b = tl.load(ln_b_ptr + ch, mask=ch_ok, other=0.0)
            u = yc * ln_rstd[:, None, None] * ln_w[None, :, :] + ln_b[None, :, :]
            tl.store(u_ptr + offs, u, mask=mask)
            tl.store(ln_mean_ptr + rows, ln_mean, mask=row_ok)
            tl.store(ln_rstd_ptr + rows, ln_rstd, mask=row_ok)

    @triton.jit
    def _stem_norm_bwd_kernel(
        h_ptr, bias_ptr, gn_w_ptr, gn_b_ptr, mean_ptr, rstd_ptr, dy_ptr,
        ln_w_ptr, ln_mean_ptr, ln_rstd_ptr, du_ptr, dh_ptr, part_ptr,
        R, ROWS_PER_PROG,
        G: tl.constexpr, CG: tl.constexpr, G_PAD: tl.constexpr, CG_PAD: tl.constexpr,
        BLOCK_R: tl.constexpr, HAS_LN: tl.constexpr,
    ):
        # Gradient w.r.t. h (= w.r.t. the bias) of y / u, and per-program partial
        # sums of the parameter gradients: part (programs, 5, C) holds
        # d gn_w, d gn_b, d bias, d ln_w, d ln_b.
        pid = tl.program_id(0)
        gs = tl.arange(0, G_PAD)
        cs = tl.arange(0, CG_PAD)
        ch = gs[:, None] * CG + cs[None, :]
        ch_ok = (gs < G)[:, None] & (cs < CG)[None, :]
        bias = tl.load(bias_ptr + ch, mask=ch_ok, other=0.0)
        gn_w = tl.load(gn_w_ptr + ch, mask=ch_ok, other=0.0)
        gn_b = tl.load(gn_b_ptr + ch, mask=ch_ok, other=0.0)
        ln_w = tl.load(ln_w_ptr + ch, mask=ch_ok, other=0.0)
        acc_w = tl.zeros((G_PAD, CG_PAD), dtype=tl.float32)
        acc_b = tl.zeros((G_PAD, CG_PAD), dtype=tl.float32)
        acc_bias = tl.zeros((G_PAD, CG_PAD), dtype=tl.float32)
        acc_ln_w = tl.zeros((G_PAD, CG_PAD), dtype=tl.float32)
        acc_ln_b = tl.zeros((G_PAD, CG_PAD), dtype=tl.float32)
        for start in range(0, ROWS_PER_PROG, BLOCK_R):
            rows = pid.to(tl.int64) * ROWS_PER_PROG + start + tl.arange(0, BLOCK_R)
            row_ok = rows < R
            offs = rows[:, None, None] * (G * CG) + ch[None, :, :]
            mask = row_ok[:, None, None] & ch_ok[None, :, :]
            st = rows[:, None] * G + gs[None, :]
            st_mask = row_ok[:, None] & (gs < G)[None, :]
            mean = tl.load(mean_ptr + st, mask=st_mask, other=0.0)
            rstd = tl.load(rstd_ptr + st, mask=st_mask, other=0.0)
            x = tl.load(h_ptr + offs, mask=mask, other=0.0).to(tl.float32) + bias[None, :, :]
            xhat = tl.where(mask, (x - mean[:, :, None]) * rstd[:, :, None], 0.0)
            z = xhat * gn_w[None, :, :] + gn_b[None, :, :]                  # before the ReLU
            g = tl.load(dy_ptr + offs, mask=mask, other=0.0).to(tl.float32)
            if HAS_LN:
                y = tl.where(mask, tl.maximum(z, 0.0), 0.0)
                ln_mean = tl.load(ln_mean_ptr + rows, mask=row_ok, other=0.0)
                ln_rstd = tl.load(ln_rstd_ptr + rows, mask=row_ok, other=0.0)
                uhat = tl.where(mask, (y - ln_mean[:, None, None]) * ln_rstd[:, None, None], 0.0)
                du = tl.load(du_ptr + offs, mask=mask, other=0.0).to(tl.float32)
                acc_ln_w += tl.sum(du * uhat, axis=0)
                acc_ln_b += tl.sum(du, axis=0)
                duhat = du * ln_w[None, :, :]
                m1 = tl.sum(tl.sum(duhat, axis=2), axis=1) / (G * CG)
                m2 = tl.sum(tl.sum(duhat * uhat, axis=2), axis=1) / (G * CG)
                g += ln_rstd[:, None, None] * (duhat - m1[:, None, None] - uhat * m2[:, None, None])
            gz = tl.where(mask & (z > 0), g, 0.0)                           # ReLU
            acc_w += tl.sum(gz * xhat, axis=0)
            acc_b += tl.sum(gz, axis=0)
            dxhat = gz * gn_w[None, :, :]
            c1 = tl.sum(dxhat, axis=2) / CG
            c2 = tl.sum(dxhat * xhat, axis=2) / CG
            dx = tl.where(mask, rstd[:, :, None] * (dxhat - c1[:, :, None] - xhat * c2[:, :, None]), 0.0)
            tl.store(dh_ptr + offs, dx, mask=mask)
            acc_bias += tl.sum(dx, axis=0)
        part = pid.to(tl.int64) * (5 * G * CG) + ch
        tl.store(part_ptr + part, acc_w, mask=ch_ok)
        tl.store(part_ptr + part + G * CG, acc_b, mask=ch_ok)
        tl.store(part_ptr + part + 2 * G * CG, acc_bias, mask=ch_ok)
        if HAS_LN:
            tl.store(part_ptr + part + 3 * G * CG, acc_ln_w, mask=ch_ok)
            tl.store(part_ptr + part + 4 * G * CG, acc_ln_b, mask=ch_ok)


def _stem_norm_config(dim: int, groups: int, backward: bool):
    group_size = dim // groups
    g_pad, cg_pad = triton.next_power_of_2(groups), triton.next_power_of_2(group_size)
    block_r = max(4, min(128, (1024 if backward else 2048) // (g_pad * cg_pad)))
    return group_size, g_pad, cg_pad, block_r


def _stem_rows_per_prog(rows: int, block_r: int) -> int:
    """Rows per program of the stem backward: several tiles per program keep
    the parameter-gradient partial sums small (about 2048 programs)."""
    return block_r * max(1, min(32, triton.cdiv(rows, block_r) // 2048))


class _StemNorm(torch.autograd.Function):
    """relu(GroupNorm(h + bias)) of (rows, C) GEMM outputs and, when the
    LayerNorm parameters are given, also LayerNorm of the result (the input of
    the keys).  Same arguments as the nn modules: GroupNorm(groups, C, eps)."""

    @staticmethod
    def forward(ctx, h, bias, weight, beta, ln_weight, ln_bias, groups, eps, ln_eps):
        rows, dim = h.shape
        has_ln = ln_weight is not None
        group_size, g_pad, cg_pad, block_r = _stem_norm_config(dim, groups, backward=False)
        y = torch.empty_like(h)
        mean = h.new_empty((rows, groups))
        rstd = h.new_empty((rows, groups))
        if has_ln:
            u, ln_mean, ln_rstd = torch.empty_like(h), h.new_empty(rows), h.new_empty(rows)
            ln_w, ln_b = ln_weight, ln_bias
        else:                                         # unused pointers
            u, ln_mean, ln_rstd, ln_w, ln_b = y, mean, rstd, weight, beta
        _stem_norm_fwd_kernel[(triton.cdiv(rows, block_r),)](
            h, bias, weight, beta, y, mean, rstd, ln_w, ln_b, u, ln_mean, ln_rstd,
            rows, float(eps), float(ln_eps),
            G=groups, CG=group_size, G_PAD=g_pad, CG_PAD=cg_pad, BLOCK_R=block_r, HAS_LN=has_ln,
            num_warps=4,
        )
        ctx.groups, ctx.has_ln = groups, has_ln
        if has_ln:
            ctx.save_for_backward(h, bias, weight, beta, mean, rstd, ln_weight, ln_mean, ln_rstd)
            return y, u
        ctx.save_for_backward(h, bias, weight, beta, mean, rstd)
        return y

    @staticmethod
    def backward(ctx, grad_y, grad_u=None):
        h, bias, weight, beta, mean, rstd = ctx.saved_tensors[:6]
        rows, dim = h.shape
        groups, has_ln = ctx.groups, ctx.has_ln
        group_size, g_pad, cg_pad, block_r = _stem_norm_config(dim, groups, backward=True)
        rows_per_prog = _stem_rows_per_prog(rows, block_r)
        n_prog = triton.cdiv(rows, rows_per_prog)
        grad_y = torch.zeros_like(h) if grad_y is None else grad_y.to(h.dtype).contiguous()
        if has_ln:
            ln_weight, ln_mean, ln_rstd = ctx.saved_tensors[6:]
            grad_u = torch.zeros_like(h) if grad_u is None else grad_u.to(h.dtype).contiguous()
        else:
            ln_weight, ln_mean, ln_rstd, grad_u = weight, mean, rstd, grad_y
        grad_h = torch.empty_like(h)
        part = h.new_empty((n_prog, 5, dim))
        _stem_norm_bwd_kernel[(n_prog,)](
            h, bias, weight, beta, mean, rstd, grad_y, ln_weight, ln_mean, ln_rstd, grad_u, grad_h, part,
            rows, rows_per_prog,
            G=groups, CG=group_size, G_PAD=g_pad, CG_PAD=cg_pad, BLOCK_R=block_r, HAS_LN=has_ln,
            num_warps=4,
        )
        sums = part[:, :5 if has_ln else 3].sum(dim=0)
        ln_grads = (sums[3], sums[4]) if has_ln else (None, None)
        return grad_h, sums[2], sums[0], sums[1], *ln_grads, None, None, None


class _SlotStatistics(torch.autograd.Function):
    """Softmax over the frames, pair weights, value encoding, slot moments and
    deviation / trend mixing of every pixel in one kernel (layout above).
    Returns the float32 (B * N, K, 2 C) input of to_out."""

    @staticmethod
    def forward(ctx, values, logits, bias, value_pos, alpha, starts, counts, pairs, n_pixels, n_heads, eps):
        dim = values.shape[1]
        n_slots = logits.shape[1] // n_heads
        head_dim = dim // n_heads
        batch = starts.shape[0]
        k_pad, dh_pad, block_fwd, _ = _slot_stats_config(n_slots, head_dim)
        n_out = batch * n_pixels
        out = values.new_empty((n_out, n_slots, 2 * dim))
        square = values.new_empty((n_out, n_slots, dim))
        lag = values.new_empty((n_out, n_slots, dim))
        smax, ssum, mass = (values.new_empty((n_out, n_heads, n_slots)) for _ in range(3))
        has_vpos = value_pos is not None
        vpos = value_pos if has_vpos else values      # unused pointer
        _slot_stats_fwd_kernel[(n_heads, triton.cdiv(n_pixels, block_fwd), batch)](
            values, logits, bias, vpos, pairs, starts, counts, alpha,
            out, square, lag, smax, ssum, mass, n_pixels, float(eps),
            H=n_heads, K=n_slots, DH=head_dim, K_PAD=k_pad, DH_PAD=dh_pad, BLOCK_P=block_fwd,
            HAS_VPOS=has_vpos, num_warps=4,
        )
        ctx.save_for_backward(values, logits, bias, vpos, alpha, starts, counts, pairs,
                              out, square, lag, smax, ssum, mass)
        ctx.config = (n_pixels, n_heads, float(eps), has_vpos)
        return out

    @staticmethod
    def backward(ctx, grad_out):
        (values, logits, bias, vpos, alpha, starts, counts, pairs,
         out, square, lag, smax, ssum, mass) = ctx.saved_tensors
        n_pixels, n_heads, eps, has_vpos = ctx.config
        dim = values.shape[1]
        n_slots = logits.shape[1] // n_heads
        head_dim = dim // n_heads
        batch = starts.shape[0]
        n_frames = bias.shape[0]
        k_pad, dh_pad, _, block_bwd = _slot_stats_config(n_slots, head_dim)
        n_blocks = triton.cdiv(n_pixels, block_bwd)
        grad_values = torch.empty_like(values)
        grad_logits = torch.empty_like(logits)
        part_alpha = values.new_empty((batch * n_blocks * n_heads,))
        _slot_stats_bwd_kernel[(n_heads, n_blocks, batch)](
            values, logits, bias, vpos, pairs, starts, counts, alpha,
            out, square, lag, smax, ssum, mass, grad_out.to(out.dtype).contiguous(),
            grad_values, grad_logits, part_alpha, n_pixels, eps, n_blocks,
            H=n_heads, K=n_slots, DH=head_dim, K_PAD=k_pad, DH_PAD=dh_pad, BLOCK_P=block_bwd,
            HAS_VPOS=has_vpos, num_warps=4,
        )
        # Per-frame terms are shared by the N pixels of the frame.
        grad_bias = grad_logits.view(n_frames, n_pixels, -1).sum(dim=1) if ctx.needs_input_grad[2] else None
        grad_vpos = (grad_values.view(n_frames, n_pixels, dim).sum(dim=1)
                     if has_vpos and ctx.needs_input_grad[3] else None)
        return (grad_values, grad_logits, grad_bias, grad_vpos, part_alpha.sum().reshape(1),
                None, None, None, None, None, None)


class TCM(nn.Module):
    """Temporal Compression Module.

    forward(x (B, T, C, *S), times (B, T, 2), season (B,), gdd (B, T), valid (B, T))
    -> (maps (B, K or 1, dim, *S), positions (B, K or 1) in days).
    """

    #: Submodules/parameters shared across streams (each stream keeps its own PixelStem)
    SHARED = ("query_embed", "to_q", "to_k", "norm", "to_out", "pos_query", "pos_q_norm", "pos_k", "value_pos")
    SHARED_NOCAL = ("query_embed", "to_q", "to_k", "norm", "to_out", "value_pos")
    WINDOW = ("anchor_shift", "log_sigma", "log_prior_scale")

    def __init__(self, in_channels: int, dim: int = 64, n_slots: int = 4, n_heads: int = 4, pe_dim: int = 32,
                 window: str = "circular", sigma: float = 0.5, dispersion: str = "std", flat: bool = False,
                 window_mask: bool = False, calendar: bool = True, eps: float = 1e-6):
        super().__init__()
        if window_mask and not calendar:
            raise ValueError("empty-window mask requires calendar=True")
        assert dim % n_heads == 0 and (dim // n_heads) % 2 == 0
        assert window in ("circular", "none"), window
        assert dispersion in DESCRIPTORS, dispersion
        if window_mask and window == "none":
            raise ValueError("the empty-window mask needs calendar windows")
        self.dim, self.n_slots, self.n_heads = dim, n_slots, n_heads
        self.head_dim = dim // n_heads
        self.window, self.dispersion, self.eps = window, dispersion, eps
        self.flat, self.window_mask = bool(flat), bool(window_mask)
        self.calendar = bool(calendar)
        self.date_year = "season"

        # ---- Parameter initialization ----
        self.stem = nn.Sequential(
            nn.Linear(in_channels, dim), nn.GroupNorm(4, dim), nn.ReLU(),
            nn.Linear(dim, dim), nn.GroupNorm(4, dim), nn.ReLU(),
        )
        self.norm = nn.LayerNorm(dim)
        self.query_embed = nn.Parameter(torch.randn(n_slots, dim) * 0.02)
        self.to_q = nn.Linear(dim, dim, bias=False)
        self.to_k = nn.Linear(dim, dim, bias=False)
        self.time_encoder = TimeEncoder("sin", "date", pe_dim)          # parameter-free
        self.pos_query = nn.Parameter(trunc_normal(torch.empty(n_slots, dim)))
        self.pos_q_norm = nn.LayerNorm(dim)
        self.pos_k = nn.Sequential(nn.LayerNorm(pe_dim), nn.Linear(pe_dim, dim))
        self.value_pos = nn.Sequential(nn.LayerNorm(pe_dim), nn.Linear(pe_dim, dim))
        self.days_spacing = YEAR_DAYS / n_slots
        self.register_buffer("base_days", (torch.arange(n_slots).float() + 0.5) * self.days_spacing)
        self.anchor_shift = nn.Parameter(torch.zeros(n_slots))
        self.log_sigma = nn.Parameter(torch.full((n_slots,), math.log(sigma * self.days_spacing)))
        self.log_prior_scale = nn.Parameter(torch.zeros(n_slots))
        self.to_out = self._head(2 * dim)
        self._legacy_draws(nn.LayerNorm(n_slots * dim), nn.Linear(n_slots * dim, dim))     # preserves RNG initialization sequence without adding unused parameters
        # ---- Output projection ----
        width = DESCRIPTORS[dispersion] * dim
        if self.flat:                                   # concatenated K-window interface
            self.to_out = self._head(n_slots * width)
        elif width != 2 * dim:                          # mean only
            self.to_out = self._head(width)
        if not self.calendar:
            self.window = "none"
            self.window_mask = False
            del self.pos_query, self.pos_q_norm, self.pos_k
            del self.anchor_shift, self.log_sigma, self.log_prior_scale

    def _head(self, width: int) -> nn.Sequential:
        return nn.Sequential(nn.LayerNorm(width), nn.Linear(width, self.dim), nn.GELU(),
                             nn.Linear(self.dim, self.dim, bias=False))

    @staticmethod
    def _legacy_draws(*modules) -> None:
        """Construct and discard placeholder modules to preserve exact initialization RNG sequence."""
        del modules

    # ---- Calendar windows ----

    @property
    def attn_scale(self) -> float:
        return (2 * self.head_dim) ** -0.5 if self.calendar else self.head_dim ** -0.5

    @property
    def n_maps(self) -> int:
        return 1 if self.flat else self.n_slots

    def anchor_days(self) -> torch.Tensor:
        """Window anchors in days from Jan 1 of the season year (fixed base_days when calendar=False)."""
        if not self.calendar:
            return self.base_days
        return self.base_days + 0.5 * self.days_spacing * torch.tanh(self.anchor_shift)

    def window_prior(self, coords):
        """Log-Gaussian seasonal calendar prior on the circular year, (B, K, T), or None."""
        if not self.calendar or self.window == "none":
            return None
        anchor_phase = TWO_PI * self.anchor_days() / YEAR_DAYS
        diff = coords["phase"][:, None, :] - anchor_phase[None, :, None]
        diff = torch.atan2(torch.sin(diff), torch.cos(diff)) * (YEAR_DAYS / TWO_PI)
        sigma = self.log_sigma.exp()[None, :, None]
        log_bump = (-0.5 * (diff / sigma) ** 2).clamp(min=math.log(self.eps))
        return log_bump * self.log_prior_scale.exp()[None, :, None]

    def slot_positions(self, batch: int) -> torch.Tensor:
        """Output map positions in days: detached learned anchors (separate maps) or mid-year 182.625."""
        if self.flat:
            return self.base_days.new_full((batch, 1), YEAR_DAYS / 2.0)
        if not self.calendar:
            return self.base_days[None].expand(batch, -1)
        return self.anchor_days().detach()[None].expand(batch, -1)

    def window_valid(self, coords, valid) -> torch.Tensor:
        """(B, K) bool mask: True if at least one valid date lies within +/-T/(2K) days of anchor k."""
        if not self.calendar:
            raise RuntimeError("window_valid requires calendar=True")
        anchors = self.anchor_days().detach().double()
        cycle = coords["phase"].double() * (YEAR_DAYS / TWO_PI)
        diff = cycle[:, None, :] - anchors[None, :, None]
        diff = torch.remainder(diff + YEAR_DAYS / 2.0, YEAR_DAYS) - YEAR_DAYS / 2.0
        inside = (diff.abs() <= 0.5 * self.days_spacing) & valid.bool()[:, None, :]
        return inside.any(dim=-1)

    def _window_rows(self, coords, valid, n, dtype):
        return self.window_valid(coords, valid).to(dtype).repeat_interleave(n, dim=0)[..., None]

    def _finish(self, stats, coords, valid, b, n, spatial, dtype):
        """Apply empty-window masking and output projection: (B*N, K, w) -> (B, K or 1, dim, *S)."""
        if self.window_mask:
            stats = stats * self._window_rows(coords, valid, n, stats.dtype)
        stats = stats.to(dtype)
        if self.flat:
            stats = stats.reshape(stats.shape[0], 1, -1)
        maps = self.to_out(stats)
        m = self.n_maps
        return maps.view(b, n, m, self.dim).permute(0, 2, 3, 1).reshape(b, m, self.dim, *spatial)

    # ---- forward ----

    def forward(self, x, times, season, gdd, valid):
        if _use_fused(x):
            maps = self._compress_fused(x, times, season, gdd, valid)
        else:
            maps = self._compress(x, times, season, gdd, valid)
        return maps, self.slot_positions(x.shape[0])

    def _compress(self, x, times, season, gdd, valid):
        """Reference PyTorch path."""
        b, t, c = x.shape[:3]
        spatial = tuple(x.shape[3:])
        n = int(math.prod(spatial)) if spatial else 1
        k, h, dh = self.n_slots, self.n_heads, self.head_dim
        valid = valid.bool()
        coords = temporal_coordinates(times, season, gdd, self.date_year)

        seq = x.reshape(b, t, c, n).permute(0, 3, 1, 2).reshape(b * n, t, c)        # one sequence per pixel
        values = self.stem(seq.reshape(-1, c)).view(b * n, t, self.dim)
        pixel_valid = valid.repeat_interleave(n, dim=0)                             # (B*N, T)
        values = values * pixel_valid[..., None].to(values.dtype)

        keys = self.to_k(self.norm(values)).view(b, n, t, h, dh)
        queries = self.to_q(self.query_embed).view(k, h, dh)
        scale = self.attn_scale
        logits = torch.einsum("bnthd,khd->bnhkt", keys, queries) * scale
        if self.calendar:
            encoding = self.time_encoder(coords, valid)                             # (B, T, pe_dim)
            pos_k = self.pos_k(encoding).view(b, t, h, dh)
            pos_q = self.pos_q_norm(self.pos_query).view(k, h, dh)
            logits = logits + torch.einsum("bthd,khd->bhkt", pos_k, pos_q)[:, None] * scale
            prior = self.window_prior(coords)
            if prior is not None:
                logits = logits + prior[:, None, None]
            logits = logits.double() if values.dtype == torch.float64 else logits.float()
        else:
            logits = logits.double() if values.dtype == torch.float64 else logits.float()
            encoding = self.time_encoder(coords, valid).to(self.value_pos[0].weight.dtype)

        value_pos = self.value_pos(encoding) * valid[..., None].to(encoding.dtype)
        values = values + value_pos.repeat_interleave(n, dim=0).to(values.dtype)

        logits = logits.masked_fill(~valid[:, None, None, None, :], torch.finfo(torch.float32).min)
        attention = torch.softmax(logits, dim=-1)                                   # (B, N, h, K, T)
        with torch.autocast(device_type=x.device.type, enabled=False):
            weights = attention.reshape(b * n, h, k, t)
            v = values.to(weights.dtype).view(b * n, t, h, dh)
            mean = torch.einsum("phkt,pthd->pkhd", weights, v)
            parts = [mean]
            if self.dispersion == "std":
                square = torch.einsum("phkt,pthd->pkhd", weights, v * v)
                parts.append(torch.sqrt((square - mean * mean).clamp(min=0.0) + 1e-8))
        stats = torch.cat([p.reshape(b * n, k, self.dim) for p in parts], dim=-1)
        return self._finish(stats, coords, valid, b, n, spatial, values.dtype)

    def _compress_fused(self, x, times, season, gdd, valid):
        """Fused Triton path equivalent to _compress over valid observations."""
        b, t, c = x.shape[:3]
        spatial = tuple(x.shape[3:])
        n = int(math.prod(spatial)) if spatial else 1
        k, h, dh, d = self.n_slots, self.n_heads, self.head_dim, self.dim
        valid = valid.bool()
        frames = valid.reshape(-1).nonzero().squeeze(1)                 # the path's only host sync
        n_frames = frames.numel()
        if n_frames == 0:                                              # nothing observed at all
            return self._compress(x, times, season, gdd, valid)
        coords = temporal_coordinates(times, season, gdd, self.date_year)
        frame_b, frame_t = frames // t, frames % t
        follows = (frame_b[1:] == frame_b[:-1]) & (frame_t[1:] == frame_t[:-1] + 1)
        pairs = torch.cat([follows.new_zeros(1), follows])
        counts = valid.sum(dim=1, dtype=torch.int32)
        starts = torch.cumsum(counts, dim=0, dtype=torch.int32) - counts

        dtype = torch.float64 if x.dtype == torch.float64 else torch.float32
        with torch.autocast(device_type=x.device.type, enabled=False):
            seq = x.reshape(b * t, c, n).index_select(0, frames).to(dtype)
            seq = seq.transpose(1, 2).reshape(n_frames * n, c)          # rows f * N + n
            linear1, norm1, _, linear2, norm2, _ = self.stem
            hidden = _StemNorm.apply(torch.mm(seq, linear1.weight.to(dtype).t()), linear1.bias.to(dtype),
                                     norm1.weight.to(dtype), norm1.bias.to(dtype), None, None,
                                     norm1.num_groups, norm1.eps, 0.0)
            values, normed = _StemNorm.apply(
                torch.mm(hidden, linear2.weight.to(dtype).t()), linear2.bias.to(dtype), norm2.weight.to(dtype),
                norm2.bias.to(dtype), self.norm.weight.to(dtype), self.norm.bias.to(dtype), norm2.num_groups,
                norm2.eps, self.norm.eps)

            # logits = to_k(LN(v)) . queries * scale = LN(v) @ fold^T, fold (h * K, d).
            queries = self.to_q(self.query_embed.to(dtype)).view(k, h, dh)
            key_weight = self.to_k.weight.to(dtype).view(h, dh, d)
            scale = self.attn_scale
            fold = torch.einsum("khe,hec->hkc", queries, key_weight).reshape(h * k, d) * scale
            logits = torch.mm(normed, fold.t())

            # Per-frame terms, shared by the pixels: optional untied position term + window prior on logits,
            # time encoding on the values.
            if self.calendar:
                bias = logits.new_zeros((b, t, h, k))
                encoding = self.time_encoder(coords, valid)
                pos_k = self.pos_k(encoding).view(b, t, h, dh)
                pos_q = self.pos_q_norm(self.pos_query).view(k, h, dh)
                bias = bias + torch.einsum("bthd,khd->bthk", pos_k, pos_q) * scale
                prior = self.window_prior(coords)
                if prior is not None:
                    bias = bias + prior.transpose(1, 2)[:, :, None, :]
                bias = bias.reshape(b * t, h * k).index_select(0, frames).to(dtype).contiguous()
            else:
                bias = logits.new_zeros((n_frames, h * k))
                encoding = self.time_encoder(coords, valid).to(self.value_pos[0].weight.dtype)
            value_pos = self.value_pos(encoding).reshape(b * t, d).index_select(0, frames).to(dtype).contiguous()
            logits = logits.contiguous()
            pairs = pairs.to(dtype)
            alpha = values.new_ones((), dtype=dtype).reshape(1)        # alpha = 1 in fused kernel -> exact standard deviation
            stats = _SlotStatistics.apply(values, logits, bias, value_pos, alpha, starts, counts, pairs, n, h,
                                          self.eps)                    # (B*N, K, 2 d) = [mu | sigma]
            if self.dispersion == "mean":
                stats = stats[..., :d].contiguous()
        return self._finish(stats, coords, valid, b, n, spatial, stats.dtype)


def share_streams(modules, share_windows: bool = True) -> None:
    """Bind shared TCM parameters across streams to the first stream (keeping per-stream stems)."""
    if len(modules) < 2:
        return
    reference = modules[0]
    use_cal = getattr(reference, "calendar", True)
    shared = TCM.SHARED if use_cal else TCM.SHARED_NOCAL
    for module in modules[1:]:
        if getattr(module, "calendar", True) != use_cal:
            raise ValueError("share_streams requires all stream TCM modules to share the same calendar flag")
    for module in modules[1:]:
        for name in shared:
            setattr(module, name, getattr(reference, name))
        if share_windows and use_cal:
            for name in TCM.WINDOW:
                setattr(module, name, getattr(reference, name))
