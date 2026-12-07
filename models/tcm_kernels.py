"""Triton kernels of the fused slot statistics of models/tcm.py, in a file without torch.

The kernels operate on flat raw buffers for clean separation from PyTorch wrappers and
numerical verification in float64 against the reference definition and finite
differences.  models/tcm.py wraps them in autograd Functions (_SlotStatistics).

* _slot_stats_fwd_kernel / _slot_stats_bwd_kernel: one pass of TCM (moved here unchanged from models/tcm.py on
  same source, so the same compiled kernels and identical numerics);
Fused Triton kernels for circular-window softmax mean/std compression.
"""

try:
    import triton
    import triton.language as tl
except ImportError:  # CPU-only installs, Windows
    triton = None


if triton is not None:

    # Slot statistics.  Layout (R_f valid frames, N pixels, C = H * DH):
    #   v       (R_f * N, C)      stem features, row f * N + n
    #   logit   (R_f * N, H * K)  LN(v) @ fold^T, column h * K + k
    #   bias    (R_f, H * K)      untied position term + window prior of the frame
    #   vpos    (R_f, C)          value encoding of the frame
    #   pair    (R_f,)            1 if frame f follows frame f - 1 of the same sample
    #   start, count (B,)         first frame and number of frames of every sample
    #   out     (B * N, K, 2 C)   cat([mean, spread]) of every pixel and slot
    # One program handles BLOCK_P pixels of one sample and one head and loops over
    # the frames of the sample: pass 1 the softmax max / sum, pass 2 the moments.

    @triton.jit
    def _slot_stats_fwd_kernel(
        v_ptr, logit_ptr, bias_ptr, vpos_ptr, pair_ptr, start_ptr, count_ptr, alpha_ptr,
        out_ptr, square_ptr, lag_ptr, smax_ptr, ssum_ptr, mass_ptr,
        N, eps,
        H: tl.constexpr, K: tl.constexpr, DH: tl.constexpr, K_PAD: tl.constexpr,
        DH_PAD: tl.constexpr, BLOCK_P: tl.constexpr, HAS_VPOS: tl.constexpr,
    ):
        head = tl.program_id(0)
        blk = tl.program_id(1)
        b = tl.program_id(2)
        pix = blk * BLOCK_P + tl.arange(0, BLOCK_P)
        pix_ok = pix < N
        pix64 = pix.to(tl.int64)
        ks = tl.arange(0, K_PAD)
        ds = tl.arange(0, DH_PAD)
        k_ok = ks < K
        d_ok = ds < DH
        lk_mask = pix_ok[:, None] & k_ok[None, :]
        x_mask = pix_ok[:, None] & d_ok[None, :]
        l_cols = head * K + ks
        x_cols = head * DH + ds
        first = tl.load(start_ptr + b).to(tl.int64)
        n_frames = tl.load(count_ptr + b)

        smax = tl.full((BLOCK_P, K_PAD), -3.0e38, tl.float32)
        ssum = tl.zeros((BLOCK_P, K_PAD), dtype=tl.float32)
        for j in range(0, n_frames):
            f = first + j
            rows = f * N + pix64
            logit = tl.load(logit_ptr + rows[:, None] * (H * K) + l_cols[None, :], mask=lk_mask, other=0.0)
            logit += tl.load(bias_ptr + f * (H * K) + l_cols, mask=k_ok, other=0.0)[None, :]
            new_max = tl.maximum(smax, logit)
            ssum = ssum * tl.exp(smax - new_max) + tl.exp(logit - new_max)
            smax = new_max

        acc_mean = tl.zeros((BLOCK_P, K_PAD, DH_PAD), dtype=tl.float32)
        acc_square = tl.zeros((BLOCK_P, K_PAD, DH_PAD), dtype=tl.float32)
        acc_lag = tl.zeros((BLOCK_P, K_PAD, DH_PAD), dtype=tl.float32)
        mass = tl.zeros((BLOCK_P, K_PAD), dtype=tl.float32)
        x_prev = tl.zeros((BLOCK_P, DH_PAD), dtype=tl.float32)
        w_prev = tl.zeros((BLOCK_P, K_PAD), dtype=tl.float32)
        for j in range(0, n_frames):
            f = first + j
            rows = f * N + pix64
            logit = tl.load(logit_ptr + rows[:, None] * (H * K) + l_cols[None, :], mask=lk_mask, other=0.0)
            logit += tl.load(bias_ptr + f * (H * K) + l_cols, mask=k_ok, other=0.0)[None, :]
            w = tl.exp(logit - smax) / ssum
            x = tl.load(v_ptr + rows[:, None] * (H * DH) + x_cols[None, :], mask=x_mask, other=0.0)
            if HAS_VPOS:
                x += tl.load(vpos_ptr + f * (H * DH) + x_cols, mask=d_ok, other=0.0)[None, :]
            pair = 0.5 * (w_prev + w) * tl.load(pair_ptr + f)
            acc_mean += w[:, :, None] * x[:, None, :]
            acc_square += w[:, :, None] * (x * x)[:, None, :]
            acc_lag += pair[:, :, None] * (x_prev * x)[:, None, :]
            mass += pair
            x_prev = x
            w_prev = w

        # deviation / trend mixing of models.tcm.TCM._compress
        lag = acc_lag / tl.maximum(mass, eps)[:, :, None]
        mean_sq = acc_mean * acc_mean
        dev = tl.sqrt(tl.maximum(acc_square - mean_sq, 0.0) + 1e-8)
        lag_c = lag - mean_sq
        sign = tl.where(lag_c > 0, 1.0, 0.0) - tl.where(lag_c < 0, 1.0, 0.0)
        trend = tl.where((mass > eps)[:, :, None], sign * tl.sqrt(tl.abs(lag_c) + 1e-8), dev)
        alpha = tl.load(alpha_ptr)
        spread = alpha * dev + (1.0 - alpha) * trend

        p64 = b.to(tl.int64) * N + pix64
        slot = p64[:, None, None] * K + ks[None, :, None]
        o_mask = pix_ok[:, None, None] & k_ok[None, :, None] & d_ok[None, None, :]
        out = slot * (2 * H * DH) + x_cols[None, None, :]
        tl.store(out_ptr + out, acc_mean, mask=o_mask)
        tl.store(out_ptr + out + H * DH, spread, mask=o_mask)
        moment = slot * (H * DH) + x_cols[None, None, :]
        tl.store(square_ptr + moment, acc_square, mask=o_mask)
        tl.store(lag_ptr + moment, lag, mask=o_mask)
        st = (p64[:, None] * H + head) * K + ks[None, :]
        tl.store(smax_ptr + st, smax, mask=lk_mask)
        tl.store(ssum_ptr + st, ssum, mask=lk_mask)
        tl.store(mass_ptr + st, mass, mask=lk_mask)

    @triton.jit
    def _slot_stats_bwd_kernel(
        v_ptr, logit_ptr, bias_ptr, vpos_ptr, pair_ptr, start_ptr, count_ptr, alpha_ptr,
        out_ptr, square_ptr, lag_ptr, smax_ptr, ssum_ptr, mass_ptr, grad_ptr,
        dv_ptr, dlogit_ptr, dalpha_ptr,
        N, eps, N_BLOCKS,
        H: tl.constexpr, K: tl.constexpr, DH: tl.constexpr, K_PAD: tl.constexpr,
        DH_PAD: tl.constexpr, BLOCK_P: tl.constexpr, HAS_VPOS: tl.constexpr,
    ):
        head = tl.program_id(0)
        blk = tl.program_id(1)
        b = tl.program_id(2)
        pix = blk * BLOCK_P + tl.arange(0, BLOCK_P)
        pix_ok = pix < N
        pix64 = pix.to(tl.int64)
        ks = tl.arange(0, K_PAD)
        ds = tl.arange(0, DH_PAD)
        k_ok = ks < K
        d_ok = ds < DH
        lk_mask = pix_ok[:, None] & k_ok[None, :]
        x_mask = pix_ok[:, None] & d_ok[None, :]
        l_cols = head * K + ks
        x_cols = head * DH + ds
        first = tl.load(start_ptr + b).to(tl.int64)
        n_frames = tl.load(count_ptr + b)

        p64 = b.to(tl.int64) * N + pix64
        slot = p64[:, None, None] * K + ks[None, :, None]
        o_mask = pix_ok[:, None, None] & k_ok[None, :, None] & d_ok[None, None, :]
        out = slot * (2 * H * DH) + x_cols[None, None, :]
        moment = slot * (H * DH) + x_cols[None, None, :]
        st = (p64[:, None] * H + head) * K + ks[None, :]
        mean = tl.load(out_ptr + out, mask=o_mask, other=0.0)
        g_mean = tl.load(grad_ptr + out, mask=o_mask, other=0.0)
        g_spread = tl.load(grad_ptr + out + H * DH, mask=o_mask, other=0.0)
        square = tl.load(square_ptr + moment, mask=o_mask, other=0.0)
        lag = tl.load(lag_ptr + moment, mask=o_mask, other=0.0)
        smax = tl.load(smax_ptr + st, mask=lk_mask, other=0.0)
        ssum = tl.load(ssum_ptr + st, mask=lk_mask, other=1.0)
        ssum = tl.where(ssum > 0, ssum, 1.0)
        mass = tl.load(mass_ptr + st, mask=lk_mask, other=0.0)
        alpha = tl.load(alpha_ptr)

        # Gradients w.r.t. the three moments (mean, square, normalised lagged sum),
        # with the clamp / sign / sqrt conventions of autograd.
        mean_sq = mean * mean
        var = square - mean_sq
        dev = tl.sqrt(tl.maximum(var, 0.0) + 1e-8)
        lag_c = lag - mean_sq
        root = tl.sqrt(tl.abs(lag_c) + 1e-8)
        sign = tl.where(lag_c > 0, 1.0, 0.0) - tl.where(lag_c < 0, 1.0, 0.0)
        has_pair = (mass > eps)[:, :, None]
        trend = tl.where(has_pair, sign * root, dev)
        part_alpha = tl.sum(tl.sum(tl.sum(tl.where(o_mask, g_spread * (dev - trend), 0.0), axis=2), axis=1), axis=0)
        g_dev = g_spread * (alpha + tl.where(has_pair, 0.0, 1.0 - alpha))
        g_trend = tl.where(has_pair, g_spread * (1.0 - alpha), 0.0)
        g_var = tl.where(var >= 0, g_dev * 0.5 / dev, 0.0)
        g3 = tl.where(lag_c != 0, g_trend * 0.5 / root, 0.0)
        g1 = g_mean - 2.0 * mean * (g_var + g3)
        g2 = g_var
        # lag = sum_t a_t x_{t-1} x_t / max(mass, eps), a_t = (w_{t-1} + w_t) / 2 on pairs:
        # d lag / d a_t = (x_{t-1} x_t - [mass >= eps] lag) / max(mass, eps).
        inv_mass = 1.0 / tl.maximum(mass, eps)
        g3_lag = tl.sum(g3 * lag, axis=2)
        shift = tl.where(mass >= eps, g3_lag, 0.0)
        # sum_t w_t dL/dw_t, the softmax term, in closed form: the pair part only
        # survives when the mass is clamped.
        dot = tl.sum(g1 * mean + g2 * square, axis=2) + tl.where(mass >= eps, 0.0, g3_lag)

        has_first = n_frames > 0
        rows = first * N + pix64
        x_cur = tl.load(v_ptr + rows[:, None] * (H * DH) + x_cols[None, :], mask=x_mask & has_first, other=0.0)
        if HAS_VPOS:
            x_cur += tl.load(vpos_ptr + first * (H * DH) + x_cols, mask=d_ok & has_first, other=0.0)[None, :]
        logit = tl.load(logit_ptr + rows[:, None] * (H * K) + l_cols[None, :], mask=lk_mask & has_first,
                        other=float("-inf"))
        logit += tl.load(bias_ptr + first * (H * K) + l_cols, mask=k_ok & has_first, other=0.0)[None, :]
        w_cur = tl.exp(logit - smax) / ssum
        pair_cur = tl.load(pair_ptr + first, mask=has_first, other=0.0)
        x_prev = tl.zeros((BLOCK_P, DH_PAD), dtype=tl.float32)
        w_prev = tl.zeros((BLOCK_P, K_PAD), dtype=tl.float32)
        da_cur = tl.zeros((BLOCK_P, K_PAD), dtype=tl.float32)
        for j in range(0, n_frames):
            f = first + j
            rows = f * N + pix64
            has_next = j + 1 < n_frames
            x_next = tl.load(v_ptr + (rows + N)[:, None] * (H * DH) + x_cols[None, :], mask=x_mask & has_next,
                             other=0.0)
            if HAS_VPOS:
                x_next += tl.load(vpos_ptr + (f + 1) * (H * DH) + x_cols, mask=d_ok & has_next, other=0.0)[None, :]
            logit = tl.load(logit_ptr + (rows + N)[:, None] * (H * K) + l_cols[None, :], mask=lk_mask & has_next,
                            other=float("-inf"))
            logit += tl.load(bias_ptr + (f + 1) * (H * K) + l_cols, mask=k_ok & has_next, other=0.0)[None, :]
            w_next = tl.exp(logit - smax) / ssum
            pair_next = tl.load(pair_ptr + f + 1, mask=has_next, other=0.0)

            a_cur = 0.5 * (w_prev + w_cur) * pair_cur * inv_mass            # normalised pair weights
            a_next = 0.5 * (w_cur + w_next) * pair_next * inv_mass
            da_next = (tl.sum(g3 * (x_cur * x_next)[:, None, :], axis=2) - shift) * inv_mass
            dw = (tl.sum(g1 * x_cur[:, None, :] + g2 * (x_cur * x_cur)[:, None, :], axis=2)
                  + 0.5 * pair_cur * da_cur + 0.5 * pair_next * da_next)
            dlogit = w_cur * (dw - dot)
            dx = tl.sum(w_cur[:, :, None] * (g1 + 2.0 * x_cur[:, None, :] * g2)
                        + g3 * (a_cur[:, :, None] * x_prev[:, None, :] + a_next[:, :, None] * x_next[:, None, :]),
                        axis=1)
            tl.store(dv_ptr + rows[:, None] * (H * DH) + x_cols[None, :], dx, mask=x_mask)
            tl.store(dlogit_ptr + rows[:, None] * (H * K) + l_cols[None, :], dlogit, mask=lk_mask)
            x_prev = x_cur
            x_cur = x_next
            w_prev = w_cur
            w_cur = w_next
            pair_cur = pair_next
            da_cur = da_next
        tl.store(dalpha_ptr + (b.to(tl.int64) * N_BLOCKS + blk) * H + head, part_alpha)


def _slot_stats_config(n_slots: int, head_dim: int):
    k_pad, dh_pad = triton.next_power_of_2(n_slots), triton.next_power_of_2(head_dim)
    block_fwd = max(4, min(64, 1024 // (k_pad * dh_pad)))       # 16 pixels for K = 4, head size 16
    block_bwd = max(4, min(32, 512 // (k_pad * dh_pad)))        # 8 pixels: ~95 registers, no spill (sm_86)
    return k_pad, dh_pad, block_fwd, block_bwd
