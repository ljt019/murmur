//! Bidirectional multi-head self-attention for Kokoro's CustomAlbert (`12` heads, `head_dim = 64`,
//! `L <= 512`).
//!
//! Input `q`, `k`, `v` are `[L, 768]` row-major `f32` (after Q/K/V linear + bias projections).
//! Output `out` is `[L, 768]` row-major `f32`.
//!
//! Each warp (`32` threads) computes one full `(qi, head)` output row using `2` elements per lane
//! (`d0 = lane`, `d1 = lane + 32`), eliminating all `__syncthreads()` barriers and shared memory.

use crate::common::{bid_x, bid_y, expf, tid, warp_sum};

// Grid: `(L.div_ceil(4), 12)`, Block: `(128,)` (4 warps per block = 4 query positions per block).
gpu_kernel! {
    launch_bounds(128);
    pub unsafe fn albert_mha_f32(
        q: *const f32,
        k: *const f32,
        v: *const f32,
        q_bias: *const f32,
        k_bias: *const f32,
        v_bias: *const f32,
        out: *mut f32,
        seq_len: i32,
    ) {
        let t = tid();
        let lane = t & 31;
        let wid = t >> 5; // 0..4
        let qi = bid_x() * 4 + wid;
        if qi >= seq_len {
            return;
        }
        let h = bid_y(); // 0..12
        let col0 = (h * 64 + lane) as usize;
        let col1 = col0 + 32;
        let q_row = (qi as usize) * 768;
        let qv0 = unsafe { *q.add(q_row + col0) + *q_bias.add(col0) };
        let qv1 = unsafe { *q.add(q_row + col1) + *q_bias.add(col1) };
        let kb0 = unsafe { *k_bias.add(col0) };
        let kb1 = unsafe { *k_bias.add(col1) };
        let vb0 = unsafe { *v_bias.add(col0) };
        let vb1 = unsafe { *v_bias.add(col1) };
        let scale = 0.125f32; // 1 / sqrt(64)

        let mut m = -f32::MAX;
        let mut l = 0.0f32;
        let mut acc0 = 0.0f32;
        let mut acc1 = 0.0f32;

        let mut ki = 0;
        while ki < seq_len {
            let k_row = (ki as usize) * 768;
            let kv0 = unsafe { *k.add(k_row + col0) } + kb0;
            let kv1 = unsafe { *k.add(k_row + col1) } + kb1;
            let score = warp_sum(qv0 * kv0 + qv1 * kv1) * scale;

            let m_new = m.max(score);
            let alpha = expf(m - m_new);
            let p = expf(score - m_new);
            let vv0 = unsafe { *v.add(k_row + col0) } + vb0;
            let vv1 = unsafe { *v.add(k_row + col1) } + vb1;
            acc0 = acc0 * alpha + p * vv0;
            acc1 = acc1 * alpha + p * vv1;
            l = l * alpha + p;
            m = m_new;
            ki += 1;
        }

        let inv_l = 1.0 / l;
        unsafe {
            *out.add(q_row + col0) = acc0 * inv_l;
            *out.add(q_row + col1) = acc1 * inv_l;
        }
    }
}
