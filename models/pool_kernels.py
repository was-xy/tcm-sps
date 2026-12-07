"""Fused Triton kernels for LTAEFront (models/pooling.py)."""

try:
    import triton
    import triton.language as tl
except ImportError:  # CPU-only installs, Windows
    triton = None


if triton is not None:

    # ---- compacted layout: shared moment kernels for models/pooling.py ----
    #
    # Only the observed frames are stored, frame by frame, with the row table of models/tcm.py (no padded
    # step exists, so nothing is masked over time):
    #
    #     v       (F N, C)      frame features of the F observed frames of the batch, row f N + n (pixel n)
    #     vpos    (F, C)        per-frame value term (the time encoding of the frame), added to every pixel
    #     l       (F N, G K)    attention logits, column g K + k (channel-wise: c K + k); absent: uniform
    #     lb      (F, G K)      per-frame logit term, added to every pixel (optional)
    #     start, count (B,)     first frame and number of frames of every sample (int32)
    #     mean, square          (B N, K, C)   output row b N + n
    #     smax, ssum            (B N, G K)    softmax max and denominator (uniform: 0 and the frame count)
    #
    # One program handles BLOCK_P pixels of one sample and one channel block and loops over the frames of
    # its sample: pass 1 the online softmax max / sum (as the slot statistics of models/tcm.py), pass 2 the
    # normalised weights and the two moments.  A sample without frames gets zero weights and moments.

    @triton.jit
    def _cpool_fwd_kernel(
        v_ptr, vpos_ptr, l_ptr, lb_ptr, start_ptr, count_ptr,
        mean_ptr, square_ptr, smax_ptr, ssum_ptr,
        N, C, GK, CG, K,
        K_PAD: tl.constexpr, CB: tl.constexpr, LC: tl.constexpr, BLOCK_P: tl.constexpr,
        HAS_LOGITS: tl.constexpr, HAS_LBIAS: tl.constexpr, HAS_VPOS: tl.constexpr, CHANNELWISE: tl.constexpr,
    ):
        blk = tl.program_id(0)
        pblk = tl.program_id(1)
        b = tl.program_id(2)
        pix = pblk * BLOCK_P + tl.arange(0, BLOCK_P)
        pix_ok = pix < N
        pix64 = pix.to(tl.int64)
        ks = tl.arange(0, K_PAD)
        k_ok = ks < K
        cl = tl.arange(0, CB)
        if CHANNELWISE:
            cs = blk * CB + cl
            c_ok = cs < C
            col = cs[None, :] * K + ks[:, None]                                # (K_PAD, CB)
            col_ok = k_ok[:, None] & c_ok[None, :]
        else:
            cs = blk * CG + cl
            c_ok = cl < CG
            col = blk * K + ks[:, None]                                        # (K_PAD, 1)
            col_ok = k_ok[:, None]
        l_mask = pix_ok[:, None, None] & col_ok[None, :, :]                    # (BLOCK_P, K_PAD, LC)
        v_mask = pix_ok[:, None] & c_ok[None, :]
        first = tl.load(start_ptr + b).to(tl.int64)
        n_frames = tl.load(count_ptr + b)

        if HAS_LOGITS:
            smax = tl.full((BLOCK_P, K_PAD, LC), -3.0e38, tl.float32)
            ssum = tl.zeros((BLOCK_P, K_PAD, LC), tl.float32)
            for j in range(0, n_frames):
                f = first + j
                rows = f * N + pix64
                logit = tl.load(l_ptr + rows[:, None, None] * GK + col[None, :, :], mask=l_mask,
                                other=0.0).to(tl.float32)
                if HAS_LBIAS:
                    logit += tl.load(lb_ptr + f * GK + col, mask=col_ok, other=0.0).to(tl.float32)[None, :, :]
                new_max = tl.maximum(smax, logit)
                ssum = ssum * tl.exp(smax - new_max) + tl.exp(logit - new_max)
                smax = new_max
            inv = 1.0 / tl.maximum(ssum, 1e-30)
        else:
            smax = tl.zeros((BLOCK_P, K_PAD, LC), tl.float32)
            ssum = smax + n_frames.to(tl.float32)
            inv = 1.0 / tl.maximum(ssum, 1.0)

        acc_mean = tl.zeros((BLOCK_P, K_PAD, CB), tl.float32)
        acc_square = tl.zeros((BLOCK_P, K_PAD, CB), tl.float32)
        for j in range(0, n_frames):
            f = first + j
            rows = f * N + pix64
            v = tl.load(v_ptr + rows[:, None] * C + cs[None, :], mask=v_mask, other=0.0).to(tl.float32)
            if HAS_VPOS:
                v += tl.load(vpos_ptr + f * C + cs, mask=c_ok, other=0.0).to(tl.float32)[None, :]
            if HAS_LOGITS:
                logit = tl.load(l_ptr + rows[:, None, None] * GK + col[None, :, :], mask=l_mask,
                                other=0.0).to(tl.float32)
                if HAS_LBIAS:
                    logit += tl.load(lb_ptr + f * GK + col, mask=col_ok, other=0.0).to(tl.float32)[None, :, :]
                w = tl.exp(logit - smax) * inv
            else:
                w = inv
            acc_mean += w * v[:, None, :]
            acc_square += w * (v * v)[:, None, :]

        p64 = b.to(tl.int64) * N + pix64
        out = (p64[:, None, None] * K + ks[None, :, None]) * C + cs[None, None, :]
        omask = pix_ok[:, None, None] & k_ok[None, :, None] & c_ok[None, None, :]
        tl.store(mean_ptr + out, acc_mean, mask=omask)
        tl.store(square_ptr + out, acc_square, mask=omask)
        st = p64[:, None, None] * GK + col[None, :, :]
        tl.store(smax_ptr + st, smax, mask=l_mask)
        tl.store(ssum_ptr + st, ssum, mask=l_mask)

    @triton.jit
    def _cpool_bwd_kernel(
        v_ptr, vpos_ptr, l_ptr, lb_ptr, start_ptr, count_ptr,
        mean_ptr, square_ptr, smax_ptr, ssum_ptr, gmean_ptr, gsquare_ptr,
        dv_ptr, dl_ptr,
        N, C, GK, CG, K,
        K_PAD: tl.constexpr, CB: tl.constexpr, LC: tl.constexpr, BLOCK_P: tl.constexpr,
        HAS_LOGITS: tl.constexpr, HAS_LBIAS: tl.constexpr, HAS_VPOS: tl.constexpr, CHANNELWISE: tl.constexpr,
    ):
        # d values (F N, C) and d logits (F N, G K) of the compacted moments, one pass over the frames (the
        # formulas of _pool_bwd_kernel); the per-frame terms get the sums over their pixels outside
        blk = tl.program_id(0)
        pblk = tl.program_id(1)
        b = tl.program_id(2)
        pix = pblk * BLOCK_P + tl.arange(0, BLOCK_P)
        pix_ok = pix < N
        pix64 = pix.to(tl.int64)
        ks = tl.arange(0, K_PAD)
        k_ok = ks < K
        cl = tl.arange(0, CB)
        if CHANNELWISE:
            cs = blk * CB + cl
            c_ok = cs < C
            col = cs[None, :] * K + ks[:, None]
            col_ok = k_ok[:, None] & c_ok[None, :]
        else:
            cs = blk * CG + cl
            c_ok = cl < CG
            col = blk * K + ks[:, None]
            col_ok = k_ok[:, None]
        l_mask = pix_ok[:, None, None] & col_ok[None, :, :]
        v_mask = pix_ok[:, None] & c_ok[None, :]
        first = tl.load(start_ptr + b).to(tl.int64)
        n_frames = tl.load(count_ptr + b)

        p64 = b.to(tl.int64) * N + pix64
        out = (p64[:, None, None] * K + ks[None, :, None]) * C + cs[None, None, :]
        omask = pix_ok[:, None, None] & k_ok[None, :, None] & c_ok[None, None, :]
        g_mean = tl.load(gmean_ptr + out, mask=omask, other=0.0).to(tl.float32)
        g_square = tl.load(gsquare_ptr + out, mask=omask, other=0.0).to(tl.float32)
        st = p64[:, None, None] * GK + col[None, :, :]
        ssum = tl.load(ssum_ptr + st, mask=l_mask, other=1.0).to(tl.float32)
        if HAS_LOGITS:
            inv = 1.0 / tl.maximum(ssum, 1e-30)
            smax = tl.load(smax_ptr + st, mask=l_mask, other=0.0).to(tl.float32)
            mean = tl.load(mean_ptr + out, mask=omask, other=0.0).to(tl.float32)
            square = tl.load(square_ptr + out, mask=omask, other=0.0).to(tl.float32)
        else:
            inv = 1.0 / tl.maximum(ssum, 1.0)

        for j in range(0, n_frames):
            f = first + j
            rows = f * N + pix64
            v = tl.load(v_ptr + rows[:, None] * C + cs[None, :], mask=v_mask, other=0.0).to(tl.float32)
            if HAS_VPOS:
                v += tl.load(vpos_ptr + f * C + cs, mask=c_ok, other=0.0).to(tl.float32)[None, :]
            if HAS_LOGITS:
                logit = tl.load(l_ptr + rows[:, None, None] * GK + col[None, :, :], mask=l_mask,
                                other=0.0).to(tl.float32)
                if HAS_LBIAS:
                    logit += tl.load(lb_ptr + f * GK + col, mask=col_ok, other=0.0).to(tl.float32)[None, :, :]
                w = tl.exp(logit - smax) * inv
            else:
                w = inv
            dv = tl.sum(w * (g_mean + 2.0 * v[:, None, :] * g_square), axis=1)
            tl.store(dv_ptr + rows[:, None] * C + cs[None, :], dv, mask=v_mask)
            if HAS_LOGITS:
                e = g_mean * (v[:, None, :] - mean) + g_square * ((v * v)[:, None, :] - square)
                if CHANNELWISE:
                    dl = w * e
                else:
                    dl = w * tl.sum(e, axis=2)[:, :, None]
                tl.store(dl_ptr + rows[:, None, None] * GK + col[None, :, :], dl, mask=l_mask)

    @triton.jit
    def _segment_sum_kernel(x_ptr, start_ptr, count_ptr, out_ptr, N, C, BLOCK_P: tl.constexpr, CB: tl.constexpr):
        # out[b N + n, c] = sum over the frames f of sample b of x[f N + n, c] (per-pixel terms, no atomics)
        cblk = tl.program_id(0)
        pblk = tl.program_id(1)
        b = tl.program_id(2)
        pix = pblk * BLOCK_P + tl.arange(0, BLOCK_P)
        pix64 = pix.to(tl.int64)
        cs = cblk * CB + tl.arange(0, CB)
        mask = (pix < N)[:, None] & (cs < C)[None, :]
        first = tl.load(start_ptr + b).to(tl.int64)
        n_frames = tl.load(count_ptr + b)
        acc = tl.zeros((BLOCK_P, CB), tl.float32)
        for j in range(0, n_frames):
            rows = (first + j) * N + pix64
            acc += tl.load(x_ptr + rows[:, None] * C + cs[None, :], mask=mask, other=0.0).to(tl.float32)
        tl.store(out_ptr + (b.to(tl.int64) * N + pix64)[:, None] * C + cs[None, :], acc, mask=mask)

    # ---- L-TAE front-end on the compacted layout ----
    #
    # U-TAE's L-TAE (models/ltae.LTAE2d) on the stem features of every pixel.  Its keys are linear in the
    # normalised input, so they fold with the master queries into logits = xhat @ fold^T + a per-frame term
    # (models/pooling.LTAEFront); every head then weights the frames with its softmax, and since its values
    # are the head's slice of inconv(xhat) + pe, only the weighted mean of xhat (all C channels), of the per-frame
    # encoding pe and the weight mass are needed:
    #
    #     x       (F N, C)    normalised stem features (in_norm), row f N + n
    #     l       (F N, H)    logits of the H heads;  lb (F, H) per-frame logit term
    #     pe      (F, E)      sinusoid of the acquisition day (the same E = d_model / H values in every head)
    #     d       (F N, H)    attention dropout factors (0 or 1 / (1 - p)), training only
    #     m (B N, H, C), pbar (B N, H, E), mass (B N, H): sum_t w x, sum_t w pe, sum_t w (w after dropout)
    # One program handles BLOCK_P pixels of one sample and every head; pass 1 is the online softmax, pass 2 the
    # weighted sums.  Backward: one pass, d x (summed over the heads in the program) and d logits.

    @triton.jit
    def _ltae_fwd_kernel(
        x_ptr, l_ptr, lb_ptr, pe_ptr, d_ptr, start_ptr, count_ptr,
        m_ptr, pb_ptr, mass_ptr, smax_ptr, ssum_ptr,
        N, C, H, E,
        C_PAD: tl.constexpr, H_PAD: tl.constexpr, E_PAD: tl.constexpr, BLOCK_P: tl.constexpr,
        HAS_DROP: tl.constexpr,
    ):
        pblk = tl.program_id(0)
        b = tl.program_id(1)
        pix = pblk * BLOCK_P + tl.arange(0, BLOCK_P)
        pix_ok = pix < N
        pix64 = pix.to(tl.int64)
        hs = tl.arange(0, H_PAD)
        cs = tl.arange(0, C_PAD)
        es = tl.arange(0, E_PAD)
        h_ok, c_ok, e_ok = hs < H, cs < C, es < E
        lh_mask = pix_ok[:, None] & h_ok[None, :]
        x_mask = pix_ok[:, None] & c_ok[None, :]
        first = tl.load(start_ptr + b).to(tl.int64)
        n_frames = tl.load(count_ptr + b)

        smax = tl.full((BLOCK_P, H_PAD), -3.0e38, tl.float32)
        ssum = tl.zeros((BLOCK_P, H_PAD), tl.float32)
        for j in range(0, n_frames):
            f = first + j
            rows = f * N + pix64
            logit = tl.load(l_ptr + rows[:, None] * H + hs[None, :], mask=lh_mask, other=0.0).to(tl.float32)
            logit += tl.load(lb_ptr + f * H + hs, mask=h_ok, other=0.0).to(tl.float32)[None, :]
            new_max = tl.maximum(smax, logit)
            ssum = ssum * tl.exp(smax - new_max) + tl.exp(logit - new_max)
            smax = new_max
        inv = 1.0 / tl.maximum(ssum, 1e-30)

        acc_m = tl.zeros((BLOCK_P, H_PAD, C_PAD), tl.float32)
        acc_pe = tl.zeros((BLOCK_P, H_PAD, E_PAD), tl.float32)
        acc_mass = tl.zeros((BLOCK_P, H_PAD), tl.float32)
        for j in range(0, n_frames):
            f = first + j
            rows = f * N + pix64
            logit = tl.load(l_ptr + rows[:, None] * H + hs[None, :], mask=lh_mask, other=0.0).to(tl.float32)
            logit += tl.load(lb_ptr + f * H + hs, mask=h_ok, other=0.0).to(tl.float32)[None, :]
            w = tl.exp(logit - smax) * inv
            if HAS_DROP:
                w = w * tl.load(d_ptr + rows[:, None] * H + hs[None, :], mask=lh_mask, other=0.0).to(tl.float32)
            x = tl.load(x_ptr + rows[:, None] * C + cs[None, :], mask=x_mask, other=0.0).to(tl.float32)
            pe = tl.load(pe_ptr + f * E + es, mask=e_ok, other=0.0).to(tl.float32)
            acc_m += w[:, :, None] * x[:, None, :]
            acc_pe += w[:, :, None] * pe[None, None, :]
            acc_mass += w

        p64 = b.to(tl.int64) * N + pix64
        head = p64[:, None, None] * H + hs[None, :, None]
        tl.store(m_ptr + head * C + cs[None, None, :], acc_m,
                 mask=pix_ok[:, None, None] & h_ok[None, :, None] & c_ok[None, None, :])
        tl.store(pb_ptr + head * E + es[None, None, :], acc_pe,
                 mask=pix_ok[:, None, None] & h_ok[None, :, None] & e_ok[None, None, :])
        st = p64[:, None] * H + hs[None, :]
        tl.store(mass_ptr + st, acc_mass, mask=lh_mask)
        tl.store(smax_ptr + st, smax, mask=lh_mask)
        tl.store(ssum_ptr + st, ssum, mask=lh_mask)

    @triton.jit
    def _ltae_bwd_kernel(
        x_ptr, l_ptr, lb_ptr, pe_ptr, d_ptr, start_ptr, count_ptr,
        m_ptr, pb_ptr, mass_ptr, smax_ptr, ssum_ptr, gm_ptr, gpe_ptr, gmass_ptr,
        dx_ptr, dl_ptr,
        N, C, H, E,
        C_PAD: tl.constexpr, H_PAD: tl.constexpr, E_PAD: tl.constexpr, BLOCK_P: tl.constexpr,
        HAS_DROP: tl.constexpr,
    ):
        # with a' = a D (D the dropout factor) and da' = g_m . x + g_pe . pe + g_mass:
        #   d logit = a (D da' - sum_s a'_s da'_s),  sum_s a'_s da'_s = g_m . m + g_pe . pbar + g_mass mass
        #   d x     = sum_h a'_h g_m[h]
        pblk = tl.program_id(0)
        b = tl.program_id(1)
        pix = pblk * BLOCK_P + tl.arange(0, BLOCK_P)
        pix_ok = pix < N
        pix64 = pix.to(tl.int64)
        hs = tl.arange(0, H_PAD)
        cs = tl.arange(0, C_PAD)
        es = tl.arange(0, E_PAD)
        h_ok, c_ok, e_ok = hs < H, cs < C, es < E
        lh_mask = pix_ok[:, None] & h_ok[None, :]
        x_mask = pix_ok[:, None] & c_ok[None, :]
        first = tl.load(start_ptr + b).to(tl.int64)
        n_frames = tl.load(count_ptr + b)

        p64 = b.to(tl.int64) * N + pix64
        head = p64[:, None, None] * H + hs[None, :, None]
        hc_mask = pix_ok[:, None, None] & h_ok[None, :, None] & c_ok[None, None, :]
        he_mask = pix_ok[:, None, None] & h_ok[None, :, None] & e_ok[None, None, :]
        st = p64[:, None] * H + hs[None, :]
        g_m = tl.load(gm_ptr + head * C + cs[None, None, :], mask=hc_mask, other=0.0).to(tl.float32)
        g_pe = tl.load(gpe_ptr + head * E + es[None, None, :], mask=he_mask, other=0.0).to(tl.float32)
        g_mass = tl.load(gmass_ptr + st, mask=lh_mask, other=0.0).to(tl.float32)
        m = tl.load(m_ptr + head * C + cs[None, None, :], mask=hc_mask, other=0.0).to(tl.float32)
        pbar = tl.load(pb_ptr + head * E + es[None, None, :], mask=he_mask, other=0.0).to(tl.float32)
        mass = tl.load(mass_ptr + st, mask=lh_mask, other=0.0).to(tl.float32)
        dot = tl.sum(g_m * m, axis=2) + tl.sum(g_pe * pbar, axis=2) + g_mass * mass
        smax = tl.load(smax_ptr + st, mask=lh_mask, other=0.0).to(tl.float32)
        inv = 1.0 / tl.maximum(tl.load(ssum_ptr + st, mask=lh_mask, other=1.0).to(tl.float32), 1e-30)

        for j in range(0, n_frames):
            f = first + j
            rows = f * N + pix64
            logit = tl.load(l_ptr + rows[:, None] * H + hs[None, :], mask=lh_mask, other=0.0).to(tl.float32)
            logit += tl.load(lb_ptr + f * H + hs, mask=h_ok, other=0.0).to(tl.float32)[None, :]
            w = tl.exp(logit - smax) * inv
            x = tl.load(x_ptr + rows[:, None] * C + cs[None, :], mask=x_mask, other=0.0).to(tl.float32)
            pe = tl.load(pe_ptr + f * E + es, mask=e_ok, other=0.0).to(tl.float32)
            da = tl.sum(g_m * x[:, None, :], axis=2) + tl.sum(g_pe * pe[None, None, :], axis=2) + g_mass
            if HAS_DROP:
                drop = tl.load(d_ptr + rows[:, None] * H + hs[None, :], mask=lh_mask, other=0.0).to(tl.float32)
                wd = w * drop
                da = da * drop
            else:
                wd = w
            dl = w * (da - dot)
            dx = tl.sum(wd[:, :, None] * g_m, axis=1)
            tl.store(dx_ptr + rows[:, None] * C + cs[None, :], dx, mask=x_mask)
            tl.store(dl_ptr + rows[:, None] * H + hs[None, :], dl, mask=lh_mask)

    # ---- in_norm of L-TAE on the compacted layout: GroupNorm whose statistics run over the channels of a group
    # and the observed dates of the pixel (models/ltae.masked_group_norm), from per-pixel mu / rstd ----
    #
    #     h (R, C), mu / rstd (B N, G), gn_w / gn_b (C,), fs (F,) the sample of every frame
    #     y = gn_w (h - mu) rstd + gn_b
    # Backward: d h through y (the statistics' share comes back through mu / rstd), and per row and group
    # rp = [sum_{c in g} gn_w dy, sum_{c in g} gn_w dy (h - mu)] (summed over the frames of each pixel outside:
    # d mu = -rstd sum rp_0, d rstd = sum rp_1), plus per-program partial sums of d gn_w, d gn_b.

    @triton.jit
    def _tnorm_fwd_kernel(
        h_ptr, mu_ptr, rs_ptr, gn_w_ptr, gn_b_ptr, fs_ptr, y_ptr,
        R, N,
        G: tl.constexpr, CG: tl.constexpr, G_PAD: tl.constexpr, CG_PAD: tl.constexpr, BLOCK_R: tl.constexpr,
    ):
        pid = tl.program_id(0)
        rows = pid.to(tl.int64) * BLOCK_R + tl.arange(0, BLOCK_R)
        gs = tl.arange(0, G_PAD)
        cs = tl.arange(0, CG_PAD)
        ch = gs[:, None] * CG + cs[None, :]
        ch_ok = (gs < G)[:, None] & (cs < CG)[None, :]
        row_ok = rows < R
        mask = row_ok[:, None, None] & ch_ok[None, :, :]
        frame = rows // N
        sample = tl.load(fs_ptr + frame, mask=row_ok, other=0).to(tl.int64)
        pixel = sample * N + (rows - frame * N)
        st = pixel[:, None] * G + gs[None, :]
        st_mask = row_ok[:, None] & (gs < G)[None, :]
        mu = tl.load(mu_ptr + st, mask=st_mask, other=0.0).to(tl.float32)
        rs = tl.load(rs_ptr + st, mask=st_mask, other=0.0).to(tl.float32)
        offs = rows[:, None, None] * (G * CG) + ch[None, :, :]
        x = tl.load(h_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        gn_w = tl.load(gn_w_ptr + ch, mask=ch_ok, other=0.0).to(tl.float32)
        gn_b = tl.load(gn_b_ptr + ch, mask=ch_ok, other=0.0).to(tl.float32)
        y = (x - mu[:, :, None]) * rs[:, :, None] * gn_w[None, :, :] + gn_b[None, :, :]
        tl.store(y_ptr + offs, y, mask=mask)

    @triton.jit
    def _tnorm_bwd_kernel(
        h_ptr, mu_ptr, rs_ptr, gn_w_ptr, fs_ptr, dy_ptr, dh_ptr, rp_ptr, part_ptr,
        R, N, ROWS_PER_PROG,
        G: tl.constexpr, CG: tl.constexpr, G_PAD: tl.constexpr, CG_PAD: tl.constexpr, BLOCK_R: tl.constexpr,
    ):
        pid = tl.program_id(0)
        gs = tl.arange(0, G_PAD)
        cs = tl.arange(0, CG_PAD)
        ch = gs[:, None] * CG + cs[None, :]
        ch_ok = (gs < G)[:, None] & (cs < CG)[None, :]
        gn_w = tl.load(gn_w_ptr + ch, mask=ch_ok, other=0.0).to(tl.float32)
        acc_w = tl.zeros((G_PAD, CG_PAD), dtype=tl.float32)
        acc_b = tl.zeros((G_PAD, CG_PAD), dtype=tl.float32)
        for start in range(0, ROWS_PER_PROG, BLOCK_R):
            rows = pid.to(tl.int64) * ROWS_PER_PROG + start + tl.arange(0, BLOCK_R)
            row_ok = rows < R
            mask = row_ok[:, None, None] & ch_ok[None, :, :]
            frame = rows // N
            sample = tl.load(fs_ptr + frame, mask=row_ok, other=0).to(tl.int64)
            pixel = sample * N + (rows - frame * N)
            st = pixel[:, None] * G + gs[None, :]
            st_mask = row_ok[:, None] & (gs < G)[None, :]
            mu = tl.load(mu_ptr + st, mask=st_mask, other=0.0).to(tl.float32)
            rs = tl.load(rs_ptr + st, mask=st_mask, other=0.0).to(tl.float32)
            offs = rows[:, None, None] * (G * CG) + ch[None, :, :]
            x = tl.load(h_ptr + offs, mask=mask, other=0.0).to(tl.float32)
            g = tl.load(dy_ptr + offs, mask=mask, other=0.0).to(tl.float32)
            xc = tl.where(mask, x - mu[:, :, None], 0.0)
            gg = tl.where(mask, g * gn_w[None, :, :], 0.0)
            tl.store(dh_ptr + offs, gg * rs[:, :, None], mask=mask)
            rp = rows[:, None] * (2 * G) + gs[None, :]
            tl.store(rp_ptr + rp, tl.sum(gg, axis=2), mask=st_mask)
            tl.store(rp_ptr + rp + G, tl.sum(gg * xc, axis=2), mask=st_mask)
            acc_w += tl.sum(tl.where(mask, g * xc * rs[:, :, None], 0.0), axis=0)
            acc_b += tl.sum(tl.where(mask, g, 0.0), axis=0)
        part = pid.to(tl.int64) * (2 * G * CG) + ch
        tl.store(part_ptr + part, acc_w, mask=ch_ok)
        tl.store(part_ptr + part + G * CG, acc_b, mask=ch_ok)


def launch_config(channels: int, groups: int, outputs: int):
    """(K_PAD, CB, LC, channel blocks, BLOCK_P, channel-wise) of the kernels."""
    group_channels = channels // groups
    channelwise = group_channels == 1 and channels > 1
    k_pad = triton.next_power_of_2(outputs)
    if channelwise:
        cb = min(64, triton.next_power_of_2(channels))
        lc, blocks = cb, triton.cdiv(channels, cb)
    else:
        cb = triton.next_power_of_2(group_channels)
        lc, blocks = 1, groups
    block_p = max(8, min(64, 2048 // (k_pad * cb)))
    return k_pad, cb, lc, blocks, block_p, channelwise


def backward_block(k_pad: int, cb: int) -> int:
    """BLOCK_P of _cpool_bwd_kernel: half the forward tile (it holds four more (BLOCK_P, K_PAD, CB) blocks)."""
    return max(4, min(32, 1024 // (k_pad * cb)))


def score_config(channels: int, groups: int, backward: bool):
    """(CG, G_PAD, CG_PAD, BLOCK_R) of _score_fwd_kernel / _score_bwd_kernel (the tiles of models/tcm.py's
    stem kernel)."""
    group_size = channels // groups
    g_pad, cg_pad = triton.next_power_of_2(groups), triton.next_power_of_2(group_size)
    block_r = max(4, min(128, (1024 if backward else 2048) // (g_pad * cg_pad)))
    return group_size, g_pad, cg_pad, block_r


def rows_per_prog(rows: int, block_r: int) -> int:
    """Rows per program of _score_bwd_kernel: several tiles per program keep the partial sums small (about
    2048 programs), as models/tcm.py's stem backward."""
    return block_r * max(1, min(32, triton.cdiv(rows, block_r) // 2048))


def ltae_config(channels: int, heads: int, encoding: int):
    """(C_PAD, H_PAD, E_PAD, BLOCK_P) of _ltae_fwd_kernel / _ltae_bwd_kernel: every head of BLOCK_P pixels in
    one program, about 4096 elements per (BLOCK_P, H, C) tile (4 pixels for 16 heads x 64 channels)."""
    c_pad, h_pad = triton.next_power_of_2(channels), triton.next_power_of_2(heads)
    e_pad = triton.next_power_of_2(encoding)
    return c_pad, h_pad, e_pad, max(1, min(8, 4096 // (h_pad * c_pad)))
