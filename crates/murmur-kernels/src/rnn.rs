//! Persistent cooperative Bidirectional LSTM kernel for Kokoro-82M (`hidden_size = 256` per dir).
//!
//! Input projections `X_ih_fwd = X @ W_ih_fwd^T` and `X_ih_bwd = X @ W_ih_bwd^T` (`[T, 1024]`) are
//! computed in one batched GEMM up front. A single cooperative kernel launch (`grid = (32, 2)`,
//! `block = (256,)`) runs all `seq_len` timesteps on GPU using a grid barrier between steps:
//! - `bid_y == 0` advances forward `0..seq_len`, `bid_y == 1` advances backward `seq_len-1..=0`
//! - Each block owns 8 hidden units (1 full warp / 32 threads per unit with 128-bit `F4` loads
//!   across `k = 0..256` for all 4 gates `i, f, g, o`), keeping `c_state` in registers and `h_prev`
//!   in shared memory.

use crate::common::{F4, bid_x, bid_y, grid_sync, sigmoid, sync, tanhf, tid, warp_sum};

#[inline(always)]
fn dot4(a: F4, b: F4) -> f32 {
    a.0 * b.0 + a.1 * b.1 + a.2 * b.2 + a.3 * b.3
}

// Grid: `(32, 2)`, Block: `(256,)` (cooperative launch, 64 co-resident blocks).
// 8 hidden units/block, 1 full warp (32 threads)/unit with 128-bit `F4` coalesced loads (2 iters).
// `out` is `[T, 512]` (fwd in `0..256`, bwd in `256..512`).
gpu_kernel! {
    launch_bounds(256);
    pub unsafe fn bilstm_h256_coop(
        x_ih_fwd: *const f32,
        x_ih_bwd: *const f32,
        b_ih_fwd: *const f32,
        b_ih_bwd: *const f32,
        w_hh_fwd: *const f32,
        w_hh_bwd: *const f32,
        out: *mut f32,
        barrier: *mut u32,
        seq_len: i32,
    ) {
        shared_mem!(bilstm_h256_coop; s_h: [f32; 256]);
        let dir = bid_y(); // 0 = fwd, 1 = bwd
        let dir_off = (dir as usize) * 256;
        let lt = tid() as usize;
        let sub = tid() & 31; // 0..32 (one full warp per hidden unit)
        let j = (bid_x() * 8 + (tid() >> 5)) as usize; // 0..256

        let w_hh = if dir == 0 { w_hh_fwd } else { w_hh_bwd };
        let x_ih = if dir == 0 { x_ih_fwd } else { x_ih_bwd };
        let b_ih = if dir == 0 { b_ih_fwd } else { b_ih_bwd };

        let bi = unsafe { *b_ih.add(j) };
        let bf = unsafe { *b_ih.add(256 + j) };
        let bg = unsafe { *b_ih.add(512 + j) };
        let bo = unsafe { *b_ih.add(768 + j) };

        let row_i = j * 256;
        let row_f = (256 + j) * 256;
        let row_g = (512 + j) * 256;
        let row_o = (768 + j) * 256;

        let mut c_val = 0.0f32;
        let mut step = 0;
        while step < seq_len {
            let t = if dir == 0 { step } else { seq_len - 1 - step };
            let mut acc_i = 0.0f32;
            let mut acc_f = 0.0f32;
            let mut acc_g = 0.0f32;
            let mut acc_o = 0.0f32;

            if step > 0 {
                unsafe { grid_sync(barrier, 64) };
                let prev_t = (if dir == 0 { step - 1 } else { seq_len - step }) as usize;
                unsafe { *s_h.add(lt) = *out.add(prev_t * 512 + dir_off + lt) };
                sync();

                let k0 = (sub as usize) << 2;
                let k1 = k0 + 128;
                let h0 = unsafe { *(s_h.add(k0) as *const F4) };
                let h1 = unsafe { *(s_h.add(k1) as *const F4) };
                acc_i = dot4(unsafe { *(w_hh.add(row_i + k0) as *const F4) }, h0)
                    + dot4(unsafe { *(w_hh.add(row_i + k1) as *const F4) }, h1);
                acc_f = dot4(unsafe { *(w_hh.add(row_f + k0) as *const F4) }, h0)
                    + dot4(unsafe { *(w_hh.add(row_f + k1) as *const F4) }, h1);
                acc_g = dot4(unsafe { *(w_hh.add(row_g + k0) as *const F4) }, h0)
                    + dot4(unsafe { *(w_hh.add(row_g + k1) as *const F4) }, h1);
                acc_o = dot4(unsafe { *(w_hh.add(row_o + k0) as *const F4) }, h0)
                    + dot4(unsafe { *(w_hh.add(row_o + k1) as *const F4) }, h1);
            }

            acc_i = warp_sum(acc_i);
            acc_f = warp_sum(acc_f);
            acc_g = warp_sum(acc_g);
            acc_o = warp_sum(acc_o);

            if sub == 0 {
                let x_base = (t as usize) * 1024;
                let gi = sigmoid(acc_i + (unsafe { *x_ih.add(x_base + j) } + bi));
                let gf = sigmoid(acc_f + (unsafe { *x_ih.add(x_base + 256 + j) } + bf));
                let gg = tanhf(acc_g + (unsafe { *x_ih.add(x_base + 512 + j) } + bg));
                let go = sigmoid(acc_o + (unsafe { *x_ih.add(x_base + 768 + j) } + bo));

                c_val = gf * c_val + gi * gg;
                let h_new = go * tanhf(c_val);
                unsafe { *out.add((t as usize) * 512 + dir_off + j) = h_new };
            }
            step += 1;
        }
    }
}
