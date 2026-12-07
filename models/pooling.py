"""Per-pixel L-TAE baseline temporal aggregation front-end.

- LTAEFront: 16-head L-TAE attentive mean applied per pixel at the front-end.

Executes fused Triton kernels on CUDA (models/pool_kernels.py) and an equivalent
reference implementation on CPU.
"""

import math
import os

import torch
import torch.nn as nn

from models import pool_kernels
from models import tcm as tcm_module                 # models.tcm._StemNorm: the stem kernel of the fused path
from models.ltae import LTAE2d, masked_group_norm
from models.time_encoding import YEAR_DAYS, temporal_coordinates

NORM_GROUPS = 4

#: Optional flag to invoke kernel wrappers on CPU tensors when using an interpreter.
KERNEL_ON_CPU = False


def _use_fused(tensor) -> bool:
    triton = pool_kernels.triton
    if triton is None or os.environ.get("SITS_POOL_TRITON", "1") == "0":
        return False
    if not (tensor.is_cuda or KERNEL_ON_CPU):
        return False
    # float64 is only used in interpreter validation paths
    return tensor.dtype != torch.float64 or getattr(triton, "__float64__", False)


def _use_full() -> bool:
    """The whole front-end fused (on top of _use_fused); SITS_POOL_FUSED=0 forces the reference path."""
    return os.environ.get("SITS_POOL_FUSED", "1") != "0" and tcm_module.triton is not None


# ---- the fused path (compacted layout, see models/pool_kernels.py) ----

class _CompactMoments(torch.autograd.Function):
    """Moments on the compacted layout: values (F N, C) rows f N + n, vpos (F, C) or None (per-frame value
    term), logits (F N, G K) or None (uniform weights), lbias (F, G K) or None (per-frame logit term),
    starts / counts (B,) int32 -> mean, square (B N, K, C) over the observed frames."""

    @staticmethod
    def forward(ctx, values, vpos, logits, lbias, starts, counts, n_pixels, groups, outputs):
        rows, c = values.shape
        n, g, k = int(n_pixels), int(groups), int(outputs)
        batch = starts.shape[0]
        k_pad, cb, lc, blocks, block_p, channelwise = pool_kernels.launch_config(c, g, k)
        mean, square = values.new_empty((batch * n, k, c)), values.new_empty((batch * n, k, c))
        smax, ssum = values.new_empty((batch * n, g * k)), values.new_empty((batch * n, g * k))
        has_logits, has_lbias, has_vpos = logits is not None, lbias is not None, vpos is not None
        l_arg = logits if has_logits else values                            # unused pointers otherwise
        lb_arg = lbias if has_lbias else values
        vp_arg = vpos if has_vpos else values
        flags = dict(K_PAD=k_pad, CB=cb, LC=lc, HAS_LOGITS=has_logits, HAS_LBIAS=has_lbias, HAS_VPOS=has_vpos,
                     CHANNELWISE=channelwise)
        if batch * n > 0:
            pool_kernels._cpool_fwd_kernel[(blocks, pool_kernels.triton.cdiv(n, block_p), batch)](
                values, vp_arg, l_arg, lb_arg, starts, counts, mean, square, smax, ssum,
                n, c, g * k, c // g, k, BLOCK_P=block_p, num_warps=4, **flags,
            )
        ctx.save_for_backward(values, vp_arg, l_arg, lb_arg, starts, counts, mean, square, smax, ssum)
        ctx.config = (n, g, k, flags)
        return mean, square

    @staticmethod
    def backward(ctx, grad_mean, grad_square):
        values, vp_arg, l_arg, lb_arg, starts, counts, mean, square, smax, ssum = ctx.saved_tensors
        n, g, k, flags = ctx.config
        rows, c = values.shape
        batch = starts.shape[0]
        block_p = pool_kernels.backward_block(flags["K_PAD"], flags["CB"])
        blocks = pool_kernels.launch_config(c, g, k)[3]
        grad_mean = torch.zeros_like(mean) if grad_mean is None else grad_mean.to(values.dtype).contiguous()
        grad_square = (torch.zeros_like(square) if grad_square is None
                       else grad_square.to(values.dtype).contiguous())
        grad_values = torch.empty_like(values)
        grad_logits = torch.empty_like(l_arg) if flags["HAS_LOGITS"] else values      # not written without
        if rows > 0:
            pool_kernels._cpool_bwd_kernel[(blocks, pool_kernels.triton.cdiv(n, block_p), batch)](
                values, vp_arg, l_arg, lb_arg, starts, counts, mean, square, smax, ssum, grad_mean, grad_square,
                grad_values, grad_logits, n, c, g * k, c // g, k, BLOCK_P=block_p, num_warps=4, **flags,
            )
        n_frames = rows // n if n else 0
        # per-frame terms are shared by the N pixels of the frame (rows f N ... f N + N - 1)
        grad_vpos = (grad_values.view(n_frames, n, c).sum(dim=1)
                     if flags["HAS_VPOS"] and ctx.needs_input_grad[1] else None)
        grad_lbias = (grad_logits.view(n_frames, n, g * k).sum(dim=1)
                      if flags["HAS_LBIAS"] and ctx.needs_input_grad[3] else None)
        return (grad_values, grad_vpos, grad_logits if flags["HAS_LOGITS"] else None, grad_lbias,
                None, None, None, None, None)


def _segment_sum(x, starts, counts, n_pixels: int):
    """(F N, C) rows f N + n -> (B N, C): per sample, the sum over its frames (deterministic, no atomics)."""
    rows, c = x.shape
    batch = starts.shape[0]
    out = x.new_empty((batch * n_pixels, c))
    triton = pool_kernels.triton
    cb, block_p = min(64, triton.next_power_of_2(c)), 32
    if batch * n_pixels > 0:
        grid = (triton.cdiv(c, cb), triton.cdiv(n_pixels, block_p), batch)
        pool_kernels._segment_sum_kernel[grid](x, starts, counts, out, n_pixels, c, BLOCK_P=block_p, CB=cb,
                                               num_warps=4)
    return out


class _TimeNorm(torch.autograd.Function):
    """GroupNorm whose statistics run over the channels of a group and the observed dates of the pixel
    (models/ltae.masked_group_norm) on the compacted layout: h (F N, C), mu / rstd (B N, G) the per-pixel
    statistics (computed outside, so that their gradients flow back through them), gn_weight / gn_bias (C,),
    frame_sample (F,) int32 -> gn_weight (h - mu) rstd + gn_bias."""

    @staticmethod
    def forward(ctx, h, mu, rstd, gn_weight, gn_bias, frame_sample, starts, counts, n_pixels):
        rows, c = h.shape
        g = mu.shape[1]
        cg, g_pad, cg_pad, block_r = pool_kernels.score_config(c, g, backward=False)
        mu, rstd = mu.contiguous(), rstd.contiguous()
        y = torch.empty_like(h)
        if rows > 0:
            pool_kernels._tnorm_fwd_kernel[(pool_kernels.triton.cdiv(rows, block_r),)](
                h, mu, rstd, gn_weight, gn_bias, frame_sample, y, rows, int(n_pixels),
                G=g, CG=cg, G_PAD=g_pad, CG_PAD=cg_pad, BLOCK_R=block_r, num_warps=4,
            )
        ctx.save_for_backward(h, mu, rstd, gn_weight, frame_sample, starts, counts)
        ctx.n_pixels = int(n_pixels)
        return y

    @staticmethod
    def backward(ctx, grad_y):
        h, mu, rstd, gn_weight, frame_sample, starts, counts = ctx.saved_tensors
        n = ctx.n_pixels
        rows, c = h.shape
        g = mu.shape[1]
        cg, g_pad, cg_pad, block_r = pool_kernels.score_config(c, g, backward=True)
        per_prog = pool_kernels.rows_per_prog(rows, block_r)
        n_prog = max(1, pool_kernels.triton.cdiv(rows, per_prog))
        grad_y = grad_y.to(h.dtype).contiguous()
        grad_h = torch.empty_like(h)
        row_part = h.new_empty((rows, 2 * g))
        part = h.new_zeros((n_prog, 2, c))
        if rows > 0:
            pool_kernels._tnorm_bwd_kernel[(n_prog,)](
                h, mu, rstd, gn_weight, frame_sample, grad_y, grad_h, row_part, part, rows, n, per_prog,
                G=g, CG=cg, G_PAD=g_pad, CG_PAD=cg_pad, BLOCK_R=block_r, num_warps=4,
            )
        sums = _segment_sum(row_part, starts, counts, n)                      # (B N, 2 G): per pixel, over frames
        params = part.sum(dim=0)
        return grad_h, -rstd * sums[:, :g], sums[:, g:], params[0], params[1], None, None, None, None


class _LTAEMoments(torch.autograd.Function):
    """The master-query attention of L-TAE on the compacted layout: x (F N, C), logits (F N, H), lbias (F, H),
    pe (F, E), drop (F N, H) or None (attention dropout factors), starts / counts (B,) -> for every pixel and
    head the softmax over its observed frames, then m (B N, H, C) = sum_t w x, pbar (B N, H, E) = sum_t w pe and
    mass (B N, H) = sum_t w, with w after the dropout factors."""

    @staticmethod
    def forward(ctx, x, logits, lbias, pe, drop, starts, counts, n_pixels):
        rows, c = x.shape
        h, e, n = logits.shape[1], pe.shape[1], int(n_pixels)
        batch = starts.shape[0]
        c_pad, h_pad, e_pad, block_p = pool_kernels.ltae_config(c, h, e)
        m, pbar = x.new_empty((batch * n, h, c)), x.new_empty((batch * n, h, e))
        mass, smax, ssum = (x.new_empty((batch * n, h)) for _ in range(3))
        has_drop = drop is not None
        d_arg = drop if has_drop else logits                                   # unused pointer otherwise
        flags = dict(C_PAD=c_pad, H_PAD=h_pad, E_PAD=e_pad, BLOCK_P=block_p, HAS_DROP=has_drop)
        if batch * n > 0:
            pool_kernels._ltae_fwd_kernel[(pool_kernels.triton.cdiv(n, block_p), batch)](
                x, logits, lbias, pe, d_arg, starts, counts, m, pbar, mass, smax, ssum, n, c, h, e,
                num_warps=4, **flags,
            )
        ctx.save_for_backward(x, logits, lbias, pe, d_arg, starts, counts, m, pbar, mass, smax, ssum)
        ctx.config = (n, flags)
        return m, pbar, mass

    @staticmethod
    def backward(ctx, grad_m, grad_pbar, grad_mass):
        x, logits, lbias, pe, d_arg, starts, counts, m, pbar, mass, smax, ssum = ctx.saved_tensors
        n, flags = ctx.config
        rows, c = x.shape
        h, e = logits.shape[1], pe.shape[1]
        batch = starts.shape[0]
        fill = (lambda grad, like: torch.zeros_like(like) if grad is None             # noqa: E731
                else grad.to(x.dtype).contiguous())
        grad_m, grad_pbar, grad_mass = fill(grad_m, m), fill(grad_pbar, pbar), fill(grad_mass, mass)
        grad_x, grad_logits = torch.empty_like(x), torch.empty_like(logits)
        if rows > 0:
            pool_kernels._ltae_bwd_kernel[(pool_kernels.triton.cdiv(n, flags["BLOCK_P"]), batch)](
                x, logits, lbias, pe, d_arg, starts, counts, m, pbar, mass, smax, ssum, grad_m, grad_pbar,
                grad_mass, grad_x, grad_logits, n, c, h, e, num_warps=4, **flags,
            )
        n_frames = rows // n if n else 0
        grad_lbias = grad_logits.view(n_frames, n, h).sum(dim=1) if ctx.needs_input_grad[2] else None
        return grad_x, grad_logits, grad_lbias, None, None, None, None, None


class _PixelPooling(nn.Module):
    """forward(x (B, T, C, *S), times, season, gdd, valid) -> (maps (B, K, dim, *S), positions (B, K) days)."""

    def slot_positions(self, batch: int) -> torch.Tensor:
        return self.positions[None].expand(batch, -1)

    def forward(self, x, times, season, gdd, valid):
        b, t, c = x.shape[:3]
        spatial = tuple(x.shape[3:])
        n = int(math.prod(spatial)) if spatial else 1
        valid = valid.bool()
        flat = x.reshape(b, t, c, n)
        if _use_fused(flat) and _use_full():
            out = self._pool_full(flat, times, season, gdd, valid)
            if out is not None:                                             # None: no observed frame at all
                return out.reshape(b, self.n_out, self.dim, *spatial), self.slot_positions(b)
        out = self._pool(flat, times, season, gdd, valid, False)
        return out.reshape(b, self.n_out, self.dim, *spatial), self.slot_positions(b)


class LTAEFront(_PixelPooling):
    """U-TAE's L-TAE moved to the front-end: the L-TAE of U-TAE (models/ltae.LTAE2d with U-TAE's settings:
    16 heads, key size 4, d_model 256, the days-sin encoding of period 1000, MLP [256, d] + BatchNorm + ReLU,
    dropout 0.2, out GroupNorm, attention dropout 0.1) on the TCM stem features of every pixel, at full
    resolution, before any spatial processing; it pools each pixel's series into one vector (K = 1), so the
    U-TAE behind it has a sequence of length one (its own L-TAE attends to a single map).  In standard U-TAE the
    same L-TAE runs after the spatial encoder, at 1/8 resolution, on all dates.

    Definition (the reference path): stem -> masked_group_norm (statistics over the channels of a group and the
    observed dates) -> inconv -> + sinusoid of the day -> master-query attention over the observed dates (a
    sample without any gets zero weights; LTAE2d's -1e3 masking is the same function for any sample with a
    date) -> attention dropout -> weighted sum of the head slices -> MLP, dropout, out GroupNorm.

    Fused path (CUDA + Triton): the observed frames compacted as for the other front-ends; the in_norm
    statistics are the uniform moments of the stem features (_CompactMoments) and the normalisation one row
    kernel (_TimeNorm); the keys fold with the master queries, logits = xhat @ fold^T + a per-frame term (the
    encoding and the biases), so no (frames, d_model) tensor is formed; the values of head h are its slice of
    inconv(xhat) + pe, so the attention kernel only accumulates the weighted mean of xhat, of pe and the weight
    mass (_LTAEMoments) and inconv is applied per pixel afterwards.  The attention dropout factors are drawn on
    the padded (B, T, N, H) grid on both paths, so a seeded run draws the same masks on either.

    use_checkpoint is ignored on every path: the MLP of L-TAE has BatchNorm over the pixels (as in U-TAE), so
    chunks of pixels would not be exact.

    Uses U-TAE's 16-head L-TAE (d_k=4, d_model=256, period 1000, attention dropout 0.1,
    MLP dropout 0.2) per pixel over 64-channel stem features to produce a single 64-d
    weighted-mean map positioned at day 182.6."""

    def __init__(self, in_channels: int, dim: int = 64, n_head: int = 16, d_k: int = 4, d_model: int = 256,
                 period: int = 1000, date_year: str = "season", use_checkpoint: bool = False,
                 checkpoint_chunk: int = 4096):
        nn.Module.__init__(self)
        assert dim % NORM_GROUPS == 0 and dim % n_head == 0 and d_model % n_head == 0, (dim, n_head, d_model)
        self.kind, self.dim, self.n_out, self.n_queries, self.concat = "ltae", dim, 1, 1, False
        self.date_year, self.checkpoint_chunk = date_year, checkpoint_chunk
        self.value_encoder, self.value_pos, self.groups, self.hidden = None, None, 1, 0
        self.stem = nn.Sequential(
            nn.Linear(in_channels, dim), nn.GroupNorm(NORM_GROUPS, dim), nn.ReLU(),
            nn.Linear(dim, dim), nn.GroupNorm(NORM_GROUPS, dim), nn.ReLU(),
        )
        self.ltae = LTAE2d(in_channels=dim, n_head=n_head, d_k=d_k, mlp=(d_model, dim), d_model=d_model, T=period)
        self.register_buffer("positions", torch.full((1,), 0.5 * YEAR_DAYS))

    @property
    def use_checkpoint(self):
        return False

    @use_checkpoint.setter
    def use_checkpoint(self, value):                                         # ignored, see the class docstring
        pass

    def _attention_keep(self, b, t, n, device, dtype):
        """Attention dropout factors on the padded grid (B, T, N, H), or None outside training."""
        p = float(self.ltae.attention_heads.dropout.p)
        if not (self.training and p > 0.0):
            return None
        heads = self.ltae.attention_heads.n_head
        return (torch.rand(b, t, n, heads, device=device) >= p).to(dtype) / (1.0 - p)

    def _days(self, times, season, gdd):
        return temporal_coordinates(times, season, gdd, self.date_year)["days"].float()

    def _pool(self, x, times, season, gdd, valid, fused: bool):
        """The definition: x (B, T, C, N) -> (B, 1, d, N)."""
        b, t, c, n = x.shape
        lt, heads = self.ltae, self.ltae.attention_heads
        h_heads, d_model = heads.n_head, lt.d_model
        keep = self._attention_keep(b, t, n, x.device, x.dtype)
        values = self.stem(x.permute(0, 3, 1, 2).reshape(b * n * t, c)).view(b * n, t, self.dim)
        pixel_valid = valid.repeat_interleave(n, dim=0)                     # (B N, T)
        xhat = masked_group_norm(lt.in_norm, values.permute(0, 2, 1), ~pixel_valid).permute(0, 2, 1)
        out = lt.inconv(xhat.permute(0, 2, 1)).permute(0, 2, 1)             # (B N, T, d_model)
        out = out + lt.positional_encoder(self._days(times, season, gdd)).to(out.dtype).repeat_interleave(n, dim=0)
        keys = heads.fc1_k(out).view(b * n, t, h_heads, heads.d_k)
        logits = torch.einsum("hd,pthd->pth", heads.Q, keys) / heads.temperature
        scores = logits.masked_fill(~pixel_valid[..., None], torch.finfo(logits.dtype).min)
        weights = torch.softmax(scores, dim=1) * pixel_valid[..., None].to(logits.dtype)
        if keep is not None:
            weights = weights * keep.permute(0, 2, 1, 3).reshape(b * n, t, h_heads)
        heads_out = torch.einsum("pth,pthe->phe", weights, out.view(b * n, t, h_heads, d_model // h_heads))
        pooled = lt.out_norm(lt.dropout(lt.mlp(heads_out.reshape(b * n, d_model))))       # (B N, d)
        return pooled.view(b, n, 1, self.dim).permute(0, 2, 3, 1)

    def _pool_full(self, x, times, season, gdd, valid):
        """The fused path, or None when the batch has no observed frame.  Same function as _pool."""
        b, t, c, n = x.shape
        lt, heads = self.ltae, self.ltae.attention_heads
        h_heads, d_k, d_model, d = heads.n_head, heads.d_k, lt.d_model, self.dim
        frames = valid.reshape(-1).nonzero().squeeze(1)                     # the path's only host sync
        n_frames = frames.numel()
        if n_frames == 0:
            return None
        counts = valid.sum(dim=1, dtype=torch.int32)
        starts = torch.cumsum(counts, dim=0, dtype=torch.int32) - counts
        frame_sample = torch.div(frames, t, rounding_mode="floor").to(torch.int32)
        dtype = torch.float64 if x.dtype == torch.float64 else torch.float32
        keep = self._attention_keep(b, t, n, x.device, dtype)                # drawn as in _pool
        stem_norm = tcm_module._StemNorm
        with torch.autocast(device_type=x.device.type, enabled=False):
            linear1, norm1, _, linear2, norm2, _ = self.stem
            seq = x.reshape(b * t, c, n).index_select(0, frames).to(dtype)
            seq = seq.transpose(1, 2).reshape(n_frames * n, c)              # rows f N + n
            hidden = stem_norm.apply(torch.mm(seq, linear1.weight.to(dtype).t()), linear1.bias.to(dtype),
                                     norm1.weight.to(dtype), norm1.bias.to(dtype), None, None, norm1.num_groups,
                                     norm1.eps, 0.0)
            values = stem_norm.apply(torch.mm(hidden, linear2.weight.to(dtype).t()), linear2.bias.to(dtype),
                                     norm2.weight.to(dtype), norm2.bias.to(dtype), None, None, norm2.num_groups,
                                     norm2.eps, 0.0)
            # in_norm: statistics over the channels of a group and the observed dates of every pixel
            groups = lt.in_norm.num_groups
            mean, square = _CompactMoments.apply(values, None, None, None, starts, counts, n, 1, 1)    # (B N, 1, d)
            mu = mean.view(-1, groups, d // groups).mean(dim=-1)
            var = (square.view(-1, groups, d // groups).mean(dim=-1) - mu * mu).clamp(min=0.0)
            rstd = torch.rsqrt(var + lt.in_norm.eps)
            xhat = _TimeNorm.apply(values, mu, rstd, lt.in_norm.weight.to(dtype), lt.in_norm.bias.to(dtype),
                                   frame_sample, starts, counts, n)
            # keys folded with the master queries: logit = (u_h . (W_c xhat + b_c + pe) + Q_h . b_k^h) / sqrt(d_k)
            w_conv, b_conv = lt.inconv.weight.to(dtype).view(d_model, d), lt.inconv.bias.to(dtype)
            queries = heads.Q.to(dtype)
            u = torch.einsum("hk,hkj->hj", queries, heads.fc1_k.weight.to(dtype).view(h_heads, d_k, d_model))
            fold = (u @ w_conv) / heads.temperature                         # (H, d)
            pe = lt.positional_encoder(self._days(times, season, gdd)).reshape(b * t, d_model)
            pe = pe.index_select(0, frames).to(dtype)                       # (F, d_model): E values, H times
            key_bias = (queries * heads.fc1_k.bias.to(dtype).view(h_heads, d_k)).sum(dim=-1)
            lbias = ((pe + b_conv) @ u.t() + key_bias) / heads.temperature  # (F, H)
            logits = torch.mm(xhat, fold.t())
            e = d_model // h_heads
            drop = (None if keep is None
                    else keep.reshape(b * t, n, h_heads).index_select(0, frames).reshape(-1, h_heads).contiguous())
            m, pbar, mass = _LTAEMoments.apply(xhat, logits.contiguous(), lbias.contiguous(),
                                               pe[:, :e].contiguous(), drop, starts, counts, n)
            # head h: its slice of inconv applied to the weighted mean, the bias times the mass, the mean encoding
            heads_out = (torch.einsum("phc,hec->phe", m, w_conv.view(h_heads, e, d))
                         + b_conv.view(h_heads, e) * mass[..., None] + pbar)
        pooled = lt.out_norm(lt.dropout(lt.mlp(heads_out.reshape(-1, d_model))))      # (B N, d)
        return pooled.view(b, n, 1, d).permute(0, 2, 3, 1)
