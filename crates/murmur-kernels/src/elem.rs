//! Elementwise, normalization, embedding, alignment, and layout kernels for Kokoro-82M.
//!
//! All 2D activation tensors use `[T, C]` (time-major, channel-contiguous) `f32` layout.

use crate::common::{
    bid_x, bid_y, block_sum, chan_idx, f2i_rn, gelu_new, leaky_relu, ntid, rsqrtf, sigmoid, sqrtf,
    sync, tid, welford_merge,
};

#[inline(always)]
unsafe fn load_x_res(
    x: *const f32,
    x_bias: *const f32,
    residual: *const f32,
    base: usize,
    c: usize,
) -> f32 {
    let mut v = unsafe { *x.add(base + c) };
    if !x_bias.is_null() {
        v += unsafe { *x_bias.add(c) };
    }
    if !residual.is_null() {
        v += unsafe { *residual.add(base + c) };
    }
    v
}

#[inline(always)]
unsafe fn row_mean_inv_std(
    x: *const f32,
    x_bias: *const f32,
    residual: *const f32,
    base: usize,
    c_dim: i32,
    eps: f32,
    smem: *mut f32,
) -> (f32, f32) {
    let mut sum = 0.0f32;
    let mut c = tid();
    while c < c_dim {
        sum += unsafe { load_x_res(x, x_bias, residual, base, c as usize) };
        c += ntid();
    }
    let mean = unsafe { block_sum(sum, smem) } / (c_dim as f32);

    let mut var_sum = 0.0f32;
    c = tid();
    while c < c_dim {
        let d = unsafe { load_x_res(x, x_bias, residual, base, c as usize) } - mean;
        var_sum += d * d;
        c += ntid();
    }
    let inv = rsqrtf(unsafe { block_sum(var_sum, smem) } / (c_dim as f32) + eps);
    (mean, inv)
}

// ALBERT embedding lookup + position + token_type(0) + LayerNorm(128, eps=1e-12).
// Grid: `(L,)`, Block: `(128,)`.
gpu_kernel! {
    launch_bounds(128);
    pub unsafe fn albert_embed_norm(
        ids: *const i32,
        word_emb: *const f32,
        pos_emb: *const f32,
        type_emb0: *const f32,
        ln_w: *const f32,
        ln_b: *const f32,
        out: *mut f32,
        eps: f32,
    ) {
        shared_mem!(albert_embed_norm; smem: [f32; 32]);
        let t = bid_x();
        let c = tid(); // 0..128
        let id = unsafe { *ids.add(t as usize) };
        let x = unsafe {
            *word_emb.add(id as usize * 128 + c as usize)
                + *pos_emb.add(t as usize * 128 + c as usize)
                + *type_emb0.add(c as usize)
        };
        let mean = unsafe { block_sum(x, smem) } * (1.0 / 128.0);
        let diff = x - mean;
        let var = unsafe { block_sum(diff * diff, smem) } * (1.0 / 128.0);
        let inv = rsqrtf(var + eps);
        let y = diff * inv * unsafe { *ln_w.add(c as usize) } + unsafe { *ln_b.add(c as usize) };
        unsafe { *out.add(t as usize * 128 + c as usize) = y };
    }
}

// Per-row LayerNorm over `C` (`[T, C]`), with optional `x_bias` and `residual` add before norm,
// affine `(gamma, beta)`, and optional `LeakyReLU(slope)` when `slope > 0.0`.
// `out` may alias `x` or `residual`.
// Grid: `(T,)`, Block: `(256,)`.
gpu_kernel! {
    launch_bounds(256);
    pub unsafe fn layernorm_f32(
        x: *const f32,
        x_bias: *const f32,
        residual: *const f32,
        gamma: *const f32,
        beta: *const f32,
        out: *mut f32,
        c_dim: i32,
        eps: f32,
        lrelu_slope: f32,
    ) {
        shared_mem!(layernorm_f32; smem: [f32; 32]);
        let t = bid_x() as usize;
        let base = t * c_dim as usize;
        let (mean, inv) = unsafe { row_mean_inv_std(x, x_bias, residual, base, c_dim, eps, smem) };

        let mut c = tid();
        while c < c_dim {
            let v = unsafe { load_x_res(x, x_bias, residual, base, c as usize) };
            let mut y = (v - mean) * inv * unsafe { *gamma.add(c as usize) }
                + unsafe { *beta.add(c as usize) };
            if lrelu_slope > 0.0 {
                y = leaky_relu(y, lrelu_slope);
            }
            unsafe { *out.add(base + c as usize) = y };
            c += ntid();
        }
    }
}

// Fused `AdaLayerNorm(512, eps=1e-5)` + concat `style[128]` -> `[T, 640]` (for `DurationEncoder`).
// `gamma_beta` + optional `gb_bias` is `[1024]` (first 512 = gamma, next 512 = beta).
// Grid: `(T,)`, Block: `(256,)`.
gpu_kernel! {
    launch_bounds(256);
    pub unsafe fn ada_layernorm_concat_style(
        x: *const f32,
        gamma_beta: *const f32,
        gb_bias: *const f32,
        style: *const f32,
        out: *mut f32,
        c_dim: i32,
        s_dim: i32,
        eps: f32,
    ) {
        shared_mem!(ada_layernorm_concat_style; smem: [f32; 32]);
        let t = bid_x() as usize;
        let in_base = t * c_dim as usize;
        let out_base = t * (c_dim + s_dim) as usize;
        let (mean, inv) = unsafe {
            row_mean_inv_std(x, core::ptr::null(), core::ptr::null(), in_base, c_dim, eps, smem)
        };
        let has_gb_b = !gb_bias.is_null();

        let mut c = tid();
        while c < c_dim {
            let xn = (unsafe { *x.add(in_base + c as usize) } - mean) * inv;
            let mut g = unsafe { *gamma_beta.add(c as usize) };
            let mut b = unsafe { *gamma_beta.add(c_dim as usize + c as usize) };
            if has_gb_b {
                g += unsafe { *gb_bias.add(c as usize) };
                b += unsafe { *gb_bias.add(c_dim as usize + c as usize) };
            }
            unsafe { *out.add(out_base + c as usize) = (1.0 + g) * xn + b };
            c += ntid();
        }
        let s_idx = tid();
        if s_idx < s_dim {
            let sv = unsafe { *style.add(s_idx as usize) };
            unsafe { *out.add(out_base + c_dim as usize + s_idx as usize) = sv };
        }
    }
}

// Concatenates `x: [T, c_dim]` with broadcast `style: [s_dim]` -> `[T, c_dim + s_dim]`.
// Grid: `(T,)`, Block: `(256,)`.
gpu_kernel! {
    launch_bounds(256);
    pub unsafe fn concat_style_f32(
        x: *const f32,
        style: *const f32,
        out: *mut f32,
        c_dim: i32,
        s_dim: i32,
    ) {
        let t = bid_x() as usize;
        let total = (c_dim + s_dim) as usize;
        let in_base = t * c_dim as usize;
        let out_base = t * total;
        let mut c = tid();
        while c < c_dim + s_dim {
            let v = if c < c_dim {
                unsafe { *x.add(in_base + c as usize) }
            } else {
                unsafe { *style.add((c - c_dim) as usize) }
            };
            unsafe { *out.add(out_base + c as usize) = v };
            c += ntid();
        }
    }
}

// In-place `x[t, c] += bias[c]` with optional activation:
// `act == 0`: none, `act == 1`: `gelu_new`, `act == 2`: `leaky_relu(slope)`.
// Grid: `((T * C).div_ceil(256),)`, Block: `(256,)`.
gpu_kernel! {
    launch_bounds(256);
    pub unsafe fn add_bias_act_f32(
        x: *mut f32,
        bias: *const f32,
        n_total: i32,
        c_dim: i32,
        act: i32,
        slope: f32,
    ) {
        let idx = bid_x() * ntid() + tid();
        if idx >= n_total {
            return;
        }
        let c = chan_idx(idx, c_dim);
        let mut v = unsafe { *x.add(idx as usize) };
        if !bias.is_null() {
            v += unsafe { *bias.add(c) };
        }
        if act == 1 {
            v = gelu_new(v);
        } else if act == 2 {
            v = leaky_relu(v, slope);
        }
        unsafe { *x.add(idx as usize) = v };
    }
}

// Duration prediction: `pred_dur[t] = max(1, round_ties_even(sum_{k=0..max_dur} sigmoid(logits[t, k]) / speed))`.
// Grid: `(L,)`, Block: `(64,)`.
gpu_kernel! {
    launch_bounds(64);
    pub unsafe fn sigmoid_sum_dur(
        logits: *const f32,
        pred_dur: *mut i32,
        max_dur: i32,
        inv_speed: f32,
    ) {
        shared_mem!(sigmoid_sum_dur; smem: [f32; 32]);
        let t = bid_x() as usize;
        let k = tid();
        let v = if k < max_dur {
            sigmoid(unsafe { *logits.add(t * max_dur as usize + k as usize) })
        } else {
            0.0
        };
        let total = unsafe { block_sum(v, smem) } * inv_speed;
        if tid() == 0 {
            let r = f2i_rn(total);
            unsafe { *pred_dur.add(t) = if r < 1 { 1 } else { r } };
        }
    }
}

// Row gather: `dst[r, c] = src[idx[r], c]` (used for embedding lookup & alignment repeat).
// Grid: `(rows,)`, Block: `(256,)`.
gpu_kernel! {
    launch_bounds(256);
    pub unsafe fn gather_rows_f32(
        src: *const f32,
        idx: *const i32,
        dst: *mut f32,
        c_dim: i32,
    ) {
        let r = bid_x() as usize;
        let row = unsafe { *idx.add(r) } as usize;
        let s_base = row * c_dim as usize;
        let d_base = r * c_dim as usize;
        let mut c = tid();
        while c < c_dim {
            unsafe { *dst.add(d_base + c as usize) = *src.add(s_base + c as usize) };
            c += ntid();
        }
    }
}

// Pass 1a of parallel Chan/Welford InstanceNorm1d over `[T, C]`.
// Coalesced across 32 channels per warp: `lane = tid & 31` is channel offset, `wid = tid >> 5`
// (`0..8`) strides across time inside the chunk `[t_start, t_end)`.
// Writes partial `(count, mean, m2)` to `partials[(by * c_dim + c) * 3 + 0..3]`.
// Grid: `(c_dim.div_ceil(32), num_t_blocks)`, Block: `(256,)`.
gpu_kernel! {
    launch_bounds(256);
    pub unsafe fn adain_stats_partials(
        x: *const f32,
        partials: *mut f32,
        t_len: i32,
        c_dim: i32,
    ) {
        // 8 warps x 32 lanes x 3 floats (count, mean, m2)
        shared_mem!(adain_stats_partials; smem: [f32; 768]);
        let s_cnt = smem;
        let s_mean = unsafe { smem.add(256) };
        let s_m2 = unsafe { smem.add(512) };
        let lane = tid() & 31;
        let wid = tid() >> 5; // 0..8
        let c = bid_x() * 32 + lane;
        let tb = bid_y();
        let ntb = crate::common::nbid_y();

        let chunk = (t_len + ntb - 1) / ntb;
        let t0 = tb * chunk;
        let t1 = if t0 + chunk < t_len { t0 + chunk } else { t_len };

        let mut cnt = 0.0f32;
        let mut mean = 0.0f32;
        let mut m2 = 0.0f32;
        if c < c_dim {
            let mut t = t0 + wid;
            while t < t1 {
                let v = unsafe { *x.add(t as usize * c_dim as usize + c as usize) };
                cnt += 1.0;
                let delta = v - mean;
                mean += delta / cnt;
                let delta2 = v - mean;
                m2 += delta * delta2;
                t += 8;
            }
        }
        let slot = (wid * 32 + lane) as usize;
        unsafe {
            *s_cnt.add(slot) = cnt;
            *s_mean.add(slot) = mean;
            *s_m2.add(slot) = m2;
        }
        sync();

        if wid == 0 && c < c_dim {
            let mut tot_cnt = unsafe { *s_cnt.add(lane as usize) };
            let mut tot_mean = unsafe { *s_mean.add(lane as usize) };
            let mut tot_m2 = unsafe { *s_m2.add(lane as usize) };
            let mut w = 1;
            while w < 8 {
                let idx = (w * 32 + lane) as usize;
                let (c_b, m_b, m2_b) =
                    unsafe { (*s_cnt.add(idx), *s_mean.add(idx), *s_m2.add(idx)) };
                welford_merge(&mut tot_cnt, &mut tot_mean, &mut tot_m2, c_b, m_b, m2_b);
                w += 1;
            }
            let out_idx = ((tb as usize) * (c_dim as usize) + (c as usize)) * 3;
            unsafe {
                *partials.add(out_idx) = tot_cnt;
                *partials.add(out_idx + 1) = tot_mean;
                *partials.add(out_idx + 2) = tot_m2;
            }
        }
    }
}

// Pass 1b: combines `num_t_blocks` Chan/Welford partials into `(mean[c], inv_std[c])`.
// Grid: `(c_dim.div_ceil(256),)`, Block: `(256,)`.
gpu_kernel! {
    launch_bounds(256);
    pub unsafe fn adain_stats_finalize(
        partials: *const f32,
        out_mean: *mut f32,
        out_inv_std: *mut f32,
        c_dim: i32,
        num_t_blocks: i32,
        eps: f32,
    ) {
        let c = bid_x() * ntid() + tid();
        if c >= c_dim {
            return;
        }
        let mut tot_cnt = 0.0f32;
        let mut tot_mean = 0.0f32;
        let mut tot_m2 = 0.0f32;
        let mut tb = 0;
        while tb < num_t_blocks {
            let idx = ((tb as usize) * (c_dim as usize) + (c as usize)) * 3;
            let (c_b, m_b, m2_b) =
                unsafe { (*partials.add(idx), *partials.add(idx + 1), *partials.add(idx + 2)) };
            welford_merge(&mut tot_cnt, &mut tot_mean, &mut tot_m2, c_b, m_b, m2_b);
            tb += 1;
        }
        let var = if tot_cnt > 0.0 { tot_m2 / tot_cnt } else { 0.0 };
        unsafe {
            *out_mean.add(c as usize) = tot_mean;
            *out_inv_std.add(c as usize) = 1.0 / sqrtf(var + eps);
        }
    }
}

// Pass 2: Fused `AdaIN1d` + activation (Snake1D when `alpha` is non-null, else LeakyReLU(0.2)).
// `gamma_beta` + optional `gb_bias` is `[2 * C]` (gamma = `0..C`, beta = `C..2C`).
// Grid: `((T * C).div_ceil(256),)`, Block: `(256,)`.
gpu_kernel! {
    launch_bounds(256);
    pub unsafe fn adain_apply_act_f32(
        x: *const f32,
        mean: *const f32,
        inv_std: *const f32,
        gamma_beta: *const f32,
        gb_bias: *const f32,
        alpha: *const f32,
        out: *mut f32,
        n_total: i32,
        c_dim: i32,
    ) {
        let idx = bid_x() * ntid() + tid();
        if idx >= n_total {
            return;
        }
        let c = chan_idx(idx, c_dim);
        let v = unsafe { *x.add(idx as usize) };
        let m = unsafe { *mean.add(c) };
        let inv = unsafe { *inv_std.add(c) };
        let mut g = unsafe { *gamma_beta.add(c) };
        let mut b = unsafe { *gamma_beta.add(c_dim as usize + c) };
        if !gb_bias.is_null() {
            g += unsafe { *gb_bias.add(c) };
            b += unsafe { *gb_bias.add(c_dim as usize + c) };
        }
        let mut xt = (1.0 + g) * ((v - m) * inv) + b;
        if alpha.is_null() {
            xt = leaky_relu(xt, 0.2);
        } else {
            let a = unsafe { *alpha.add(c) };
            let z = a * xt;
            // Fast 2-op range reduction into [-pi, pi] before 1-cycle hardware sin.approx
            let k = crate::common::floorf(z * (1.0 / crate::common::TWO_PI) + 0.5);
            let s = crate::common::sinf(z - k * crate::common::TWO_PI);
            xt = xt + (s * s) / a;
        }
        unsafe { *out.add(idx as usize) = xt };
    }
}

// `out[i] = (a[i] + b[i]) * scale` (`scale = RSQRT2` for `AdainResBlk1d`, `1.0` for plain add).
// Grid: `(n.div_ceil(256),)`, Block: `(256,)`.
gpu_kernel! {
    launch_bounds(256);
    pub unsafe fn add_scaled_f32(
        a: *const f32,
        b: *const f32,
        out: *mut f32,
        n: i32,
        scale: f32,
    ) {
        let idx = bid_x() * ntid() + tid();
        if idx < n {
            let v = (unsafe { *a.add(idx as usize) } + unsafe { *b.add(idx as usize) }) * scale;
            unsafe { *out.add(idx as usize) = v };
        }
    }
}

// `out[i] = act((a[i] + b[i] + c[i]) * (1/3))` for summing the 3 parallel `Generator.resblocks`
// with optional fused LeakyReLU (`lrelu_slope > 0.0`).
// Grid: `(n.div_ceil(256),)`, Block: `(256,)`.
gpu_kernel! {
    launch_bounds(256);
    pub unsafe fn add3_div3_f32(
        a: *const f32,
        b: *const f32,
        c: *const f32,
        out: *mut f32,
        n: i32,
        lrelu_slope: f32,
    ) {
        let idx = bid_x() * ntid() + tid();
        if idx < n {
            let i = idx as usize;
            let mut v = unsafe { (*a.add(i) + *b.add(i) + *c.add(i)) * (1.0 / 3.0) };
            if lrelu_slope > 0.0 && v < 0.0 {
                v *= lrelu_slope;
            }
            unsafe { *out.add(i) = v };
        }
    }
}

// Nearest-neighbor 2x temporal upsample: `[T, C] -> [2*T, C]`.
// Grid: `((2 * T * C).div_ceil(256),)`, Block: `(256,)`.
gpu_kernel! {
    launch_bounds(256);
    pub unsafe fn nearest_upsample2x_f32(
        src: *const f32,
        dst: *mut f32,
        t_in: i32,
        c_dim: i32,
    ) {
        let idx = bid_x() * ntid() + tid();
        let total = 2 * t_in * c_dim;
        if idx >= total {
            return;
        }
        let t_out = idx / c_dim;
        let c = idx % c_dim;
        let t_src = t_out >> 1;
        unsafe { *dst.add(idx as usize) = *src.add((t_src * c_dim + c) as usize) };
    }
}

// Concatenates up to 4 tensors along channel dim: `[T, c0] + [T, c1] + [T, c2] + [T, c3]`.
// Passing `c3 == 0` concatenates 3 tensors (the `d_in` branch is never taken).
// Grid: `((T * c_tot).div_ceil(256),)`, Block: `(256,)`.
gpu_kernel! {
    launch_bounds(256);
    pub unsafe fn concat_channels4_f32(
        a: *const f32,
        b: *const f32,
        c_in: *const f32,
        d_in: *const f32,
        out: *mut f32,
        t_len: i32,
        c0: i32,
        c1: i32,
        c2: i32,
        c3: i32,
    ) {
        let c_tot = c0 + c1 + c2 + c3;
        let idx = bid_x() * ntid() + tid();
        if idx >= t_len * c_tot {
            return;
        }
        let t = (idx / c_tot) as usize;
        let ch = idx % c_tot;
        let v = if ch < c0 {
            unsafe { *a.add(t * c0 as usize + ch as usize) }
        } else if ch < c0 + c1 {
            unsafe { *b.add(t * c1 as usize + (ch - c0) as usize) }
        } else if ch < c0 + c1 + c2 {
            unsafe { *c_in.add(t * c2 as usize + (ch - c0 - c1) as usize) }
        } else {
            unsafe { *d_in.add(t * c3 as usize + (ch - c0 - c1 - c2) as usize) }
        };
        unsafe { *out.add(idx as usize) = v };
    }
}
