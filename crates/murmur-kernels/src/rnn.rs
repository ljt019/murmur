//! Fused Bidirectional LSTM step kernel for Kokoro-82M (`hidden_size = 256` per direction).
//!
//! Input projections `X_ih_fwd = X @ W_ih_fwd^T + b_ih_fwd + b_hh_fwd` (`[T, 1024]`) and
//! `X_ih_bwd = X @ W_ih_bwd^T + b_ih_bwd + b_hh_bwd` (`[T, 1024]`) are computed in one batched
//! GEMM up front. Each step `t = 0..T` launches ONE kernel with `grid = (8, 2), block = (256,)`
//! where:
//! - `bid_y == 0` advances the forward direction at timestep `t`
//! - `bid_y == 1` advances the backward direction at timestep `T - 1 - t`
//! - Each block computes 32 hidden units (8 threads per hidden unit cooperating across `k = 0..256`
//!   for all 4 gates `i, f, g, o`, using `h_prev[0..256]` cached in shared memory).

use crate::common::{bid_x, bid_y, shuffle_xor_f32, sigmoid, sync, tanhf, tid};

// Grid: `(8, 2)`, Block: `(256,)` (`H = 256`, 32 hidden units per block, 8 threads per hidden unit).
// `out` is `[T, 512]` (fwd in `0..256`, bwd in `256..512`).
// `h_state` is `[2, 256]` (fwd `0..256`, bwd `256..512`), updated in-place via `h_next`.
// `c_state` is `[2, 256]` (fwd `0..256`, bwd `256..512`), updated in-place.
gpu_kernel! {
    launch_bounds(256);
    pub unsafe fn bilstm_step_h256(
        x_ih_fwd: *const f32,
        x_ih_bwd: *const f32,
        w_hh_fwd: *const f32,
        w_hh_bwd: *const f32,
        h_prev: *const f32,
        h_next: *mut f32,
        c_state: *mut f32,
        out: *mut f32,
        step: i32,
        seq_len: i32,
    ) {
        shared_mem!(bilstm_step_h256; s_h: [f32; 256]);
        let dir = bid_y(); // 0 = fwd, 1 = bwd
        let t = if dir == 0 { step } else { seq_len - 1 - step };
        let dir_off = (dir as usize) * 256;

        // Cooperative load of h_prev[dir, 0..256] into shared memory.
        let lt = tid() as usize;
        let hv = if step == 0 {
            0.0f32
        } else {
            unsafe { *h_prev.add(dir_off + lt) }
        };
        unsafe { *s_h.add(lt) = hv };
        sync();

        // 8 threads per hidden unit j in [bid_x * 32 .. bid_x * 32 + 32)
        let sub = tid() & 7; // 0..8
        let j = (bid_x() * 32 + (tid() >> 3)) as usize; // 0..256

        let w_hh = if dir == 0 { w_hh_fwd } else { w_hh_bwd };
        let x_ih = if dir == 0 { x_ih_fwd } else { x_ih_bwd };

        let row_i = j * 256;
        let row_f = (256 + j) * 256;
        let row_g = (512 + j) * 256;
        let row_o = (768 + j) * 256;

        let mut acc_i = 0.0f32;
        let mut acc_f = 0.0f32;
        let mut acc_g = 0.0f32;
        let mut acc_o = 0.0f32;

        if step > 0 {
            let mut k = sub as usize;
            while k < 256 {
                let h = unsafe { *s_h.add(k) };
                acc_i += unsafe { *w_hh.add(row_i + k) } * h;
                acc_f += unsafe { *w_hh.add(row_f + k) } * h;
                acc_g += unsafe { *w_hh.add(row_g + k) } * h;
                acc_o += unsafe { *w_hh.add(row_o + k) } * h;
                k += 8;
            }
        }

        // Reduce across the 8 threads owning hidden unit j (all within the same warp!).
        acc_i += shuffle_xor_f32(acc_i, 4);
        acc_i += shuffle_xor_f32(acc_i, 2);
        acc_i += shuffle_xor_f32(acc_i, 1);

        acc_f += shuffle_xor_f32(acc_f, 4);
        acc_f += shuffle_xor_f32(acc_f, 2);
        acc_f += shuffle_xor_f32(acc_f, 1);

        acc_g += shuffle_xor_f32(acc_g, 4);
        acc_g += shuffle_xor_f32(acc_g, 2);
        acc_g += shuffle_xor_f32(acc_g, 1);

        acc_o += shuffle_xor_f32(acc_o, 4);
        acc_o += shuffle_xor_f32(acc_o, 2);
        acc_o += shuffle_xor_f32(acc_o, 1);

        if sub == 0 {
            let x_base = (t as usize) * 1024;
            let gi = sigmoid(acc_i + unsafe { *x_ih.add(x_base + j) });
            let gf = sigmoid(acc_f + unsafe { *x_ih.add(x_base + 256 + j) });
            let gg = tanhf(acc_g + unsafe { *x_ih.add(x_base + 512 + j) });
            let go = sigmoid(acc_o + unsafe { *x_ih.add(x_base + 768 + j) });

            let c_prev = if step == 0 {
                0.0f32
            } else {
                unsafe { *c_state.add(dir_off + j) }
            };
            let c_new = gf * c_prev + gi * gg;
            let h_new = go * tanhf(c_new);
            unsafe {
                *c_state.add(dir_off + j) = c_new;
                *h_next.add(dir_off + j) = h_new;
                *out.add((t as usize) * 512 + dir_off + j) = h_new;
            }
        }
    }
}
