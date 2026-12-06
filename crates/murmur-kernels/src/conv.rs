//! 1D Convolution, Transposed Convolution, im2col (+ fused INT8 quant / BF16 cast), and
//! depthwise ConvTranspose1d kernels in `[T, C]` row-major layout.

use crate::common::{
    F4, INT8_MAX_F, bid_x, block_max, clamp_sym, f2i_rn, load_or_zero, ntid, pack_bf2,
    quant_scales, tid, to_bf, warp_max,
};

#[repr(C, align(8))]
#[derive(Copy, Clone)]
struct U2(u32, u32);

#[inline(always)]
fn amax4(v: F4) -> f32 {
    v.0.abs().max(v.1.abs()).max(v.2.abs().max(v.3.abs()))
}

#[inline(always)]
fn quant_pack4(v: F4, inv_scale: f32) -> u32 {
    let q0 = f2i_rn(clamp_sym(v.0 * inv_scale, INT8_MAX_F)) as i8 as u8 as u32;
    let q1 = f2i_rn(clamp_sym(v.1 * inv_scale, INT8_MAX_F)) as i8 as u8 as u32;
    let q2 = f2i_rn(clamp_sym(v.2 * inv_scale, INT8_MAX_F)) as i8 as u8 as u32;
    let q3 = f2i_rn(clamp_sym(v.3 * inv_scale, INT8_MAX_F)) as i8 as u8 as u32;
    q0 | (q1 << 8) | (q2 << 16) | (q3 << 24)
}

trait Im2colStore {
    type Elem: Copy;
    const ZERO: Self::Elem;
    unsafe fn store4(&self, dst: *mut Self::Elem, v: F4);
    unsafe fn store4_zero(&self, dst: *mut Self::Elem);
    fn cvt(&self, v: f32) -> Self::Elem;
}

struct StoreF32;
impl Im2colStore for StoreF32 {
    type Elem = f32;
    const ZERO: f32 = 0.0;
    #[inline(always)]
    unsafe fn store4(&self, dst: *mut f32, v: F4) {
        unsafe { *(dst as *mut F4) = v };
    }
    #[inline(always)]
    unsafe fn store4_zero(&self, dst: *mut f32) {
        unsafe { *(dst as *mut F4) = F4(0.0, 0.0, 0.0, 0.0) };
    }
    #[inline(always)]
    fn cvt(&self, v: f32) -> f32 {
        v
    }
}

struct StoreBf16;
impl Im2colStore for StoreBf16 {
    type Elem = u16;
    const ZERO: u16 = 0;
    #[inline(always)]
    unsafe fn store4(&self, dst: *mut u16, v: F4) {
        unsafe { *(dst as *mut U2) = U2(pack_bf2(v.0, v.1), pack_bf2(v.2, v.3)) };
    }
    #[inline(always)]
    unsafe fn store4_zero(&self, dst: *mut u16) {
        unsafe { *(dst as *mut U2) = U2(0, 0) };
    }
    #[inline(always)]
    fn cvt(&self, v: f32) -> u16 {
        to_bf(v)
    }
}

struct StoreI8(f32);
impl Im2colStore for StoreI8 {
    type Elem = i8;
    const ZERO: i8 = 0;
    #[inline(always)]
    unsafe fn store4(&self, dst: *mut i8, v: F4) {
        unsafe { *(dst as *mut u32) = quant_pack4(v, self.0) };
    }
    #[inline(always)]
    unsafe fn store4_zero(&self, dst: *mut i8) {
        unsafe { *(dst as *mut u32) = 0u32 };
    }
    #[inline(always)]
    fn cvt(&self, v: f32) -> i8 {
        f2i_rn(clamp_sym(v * self.0, INT8_MAX_F)) as i8
    }
}

#[inline(always)]
unsafe fn im2col_body<S: Im2colStore>(
    store: &S,
    src: *const f32,
    dst: *mut S::Elem,
    t_in: i32,
    c_in: i32,
    kernel: i32,
    stride: i32,
    pad: i32,
    dil: i32,
    k_pad: i32,
) {
    let to = bid_x();
    let out_base = (to as usize) * (k_pad as usize);
    let t_base = to * stride - pad;
    let ci = c_in as usize;
    let t_id = tid();
    let nt = ntid();

    if (c_in & 3) == 0 && (k_pad & 3) == 0 {
        let c4_max = c_in >> 2;
        let mut kk = 0;
        while kk < kernel {
            let ti = t_base + kk * dil;
            let dst_off = out_base + (kk as usize) * ci;
            if ti >= 0 && ti < t_in {
                let src_off = (ti as usize) * ci;
                let mut c4 = t_id;
                while c4 < c4_max {
                    let off = (c4 as usize) << 2;
                    unsafe {
                        let v = *(src.add(src_off + off) as *const F4);
                        store.store4(dst.add(dst_off + off), v);
                    }
                    c4 += nt;
                }
            } else {
                let mut c4 = t_id;
                while c4 < c4_max {
                    let off = (c4 as usize) << 2;
                    unsafe { store.store4_zero(dst.add(dst_off + off)) };
                    c4 += nt;
                }
            }
            kk += 1;
        }
    } else {
        let mut kk = 0;
        while kk < kernel {
            let ti = t_base + kk * dil;
            let dst_off = out_base + (kk as usize) * ci;
            if ti >= 0 && ti < t_in {
                let src_off = (ti as usize) * ci;
                let mut c = t_id;
                while c < c_in {
                    unsafe {
                        *dst.add(dst_off + c as usize) = store.cvt(*src.add(src_off + c as usize));
                    }
                    c += nt;
                }
            } else {
                let mut c = t_id;
                while c < c_in {
                    unsafe { *dst.add(dst_off + c as usize) = S::ZERO };
                    c += nt;
                }
            }
            kk += 1;
        }
    }
    let k_active = kernel * c_in;
    let mut col = k_active + t_id;
    while col < k_pad {
        unsafe { *dst.add(out_base + col as usize) = S::ZERO };
        col += nt;
    }
}

// 1D im2col: `src: [t_in, c_in]` -> `dst: [t_out, k_pad]` (`k_pad >= kernel * c_in`).
// Uses 128-bit `F4` coalesced loads/stores whenever `c_in % 4 == 0`.
// Grid: `(t_out,)`, Block: `(32|64|128|256,)`.
gpu_kernel! {
    launch_bounds(256);
    pub unsafe fn im2col_f32(
        src: *const f32,
        dst: *mut f32,
        t_in: i32,
        c_in: i32,
        kernel: i32,
        stride: i32,
        pad: i32,
        dil: i32,
        k_pad: i32,
    ) {
        unsafe { im2col_body(&StoreF32, src, dst, t_in, c_in, kernel, stride, pad, dil, k_pad) };
    }
}

// Fused 1D im2col + f32->bf16 cast for BF16 Tensor Core Conv1d GEMM.
// Grid: `(t_out,)`, Block: `(32|64|128|256,)`.
gpu_kernel! {
    launch_bounds(256);
    pub unsafe fn im2col_bf16(
        src: *const f32,
        dst: *mut u16,
        t_in: i32,
        c_in: i32,
        kernel: i32,
        stride: i32,
        pad: i32,
        dil: i32,
        k_pad: i32,
    ) {
        unsafe { im2col_body(&StoreBf16, src, dst, t_in, c_in, kernel, stride, pad, dil, k_pad) };
    }
}

// Fused 1D im2col + dynamic per-row INT8 quantization (`src: [t_in, c_in]` -> `dst_q: [t_out, k_pad]`,
// `sx: [t_out]`).
// Uses 128-bit `F4` loads + packed 32-bit `u32` (4×i8) stores whenever `c_in % 4 == 0`:
//   - For `c_in == 128` (Stage-1 Generator, launched with 1 warp/row, 4 rows/block):
//     zero shared memory, zero `__syncthreads()`, 1 warp = 128 channels!
//   - For general `c_in % 4 == 0`: 1 block/row with `F4` loads and `u32` stores.
// Grid: `(t_out,)` (or `(t_out.div_ceil(4),)` when `c_in == 128 && k_pad == kernel * 128`), Block: `(128,)` or `(256,)`.
gpu_kernel! {
    launch_bounds(256);
    pub unsafe fn im2col_quant_i8(
        src: *const f32,
        dst_q: *mut i8,
        sx: *mut f32,
        t_in: i32,
        t_out: i32,
        c_in: i32,
        kernel: i32,
        stride: i32,
        pad: i32,
        dil: i32,
        k_pad: i32,
    ) {
        shared_mem!(im2col_quant_i8; smem: [f32; 32]);
        let t_id = tid();
        let nt = ntid();

        // Fast warp-per-row path for `c_in == 128 && k_pad == kernel * 128` (100% of Stage 1 Generator!)
        if c_in == 128 && k_pad == kernel * 128 {
            let lane = t_id & 31;
            let wid = t_id >> 5;
            let to = bid_x() * (nt >> 5) + wid;
            if to >= t_out {
                return;
            }
            let out_base = (to as usize) * (k_pad as usize);
            let t_base = to * stride - pad;
            let c_off = (lane as usize) << 2;

            let mut amax = 0.0f32;
            let mut kk = 0;
            while kk < kernel {
                let ti = t_base + kk * dil;
                if ti >= 0 && ti < t_in {
                    let v = unsafe { *(src.add((ti as usize) * 128 + c_off) as *const F4) };
                    amax = amax.max(amax4(v));
                }
                kk += 1;
            }
            let (scale, inv_scale) = quant_scales(warp_max(amax));
            if lane == 0 {
                unsafe { *sx.add(to as usize) = scale };
            }

            kk = 0;
            while kk < kernel {
                let ti = t_base + kk * dil;
                let dst_off = out_base + (kk as usize) * 128 + c_off;
                let packed = if ti >= 0 && ti < t_in {
                    let v = unsafe { *(src.add((ti as usize) * 128 + c_off) as *const F4) };
                    quant_pack4(v, inv_scale)
                } else {
                    0u32
                };
                unsafe { *(dst_q.add(dst_off) as *mut u32) = packed };
                kk += 1;
            }
            return;
        }

        let to = bid_x();
        let t_base = to * stride - pad;
        let ci = c_in as usize;

        let mut amax = 0.0f32;
        if (c_in & 3) == 0 && (k_pad & 3) == 0 {
            let c4_max = c_in >> 2;
            let mut kk = 0;
            while kk < kernel {
                let ti = t_base + kk * dil;
                if ti >= 0 && ti < t_in {
                    let src_off = (ti as usize) * ci;
                    let mut c4 = t_id;
                    while c4 < c4_max {
                        let v = unsafe { *(src.add(src_off + ((c4 as usize) << 2)) as *const F4) };
                        amax = amax.max(amax4(v));
                        c4 += nt;
                    }
                }
                kk += 1;
            }
        } else {
            // Scalar fallback when `c_in` is not divisible by 4 (e.g. `decoder.decode` c_in=1090).
            let mut kk = 0;
            while kk < kernel {
                let ti = t_base + kk * dil;
                if ti >= 0 && ti < t_in {
                    let src_off = (ti as usize) * ci;
                    let mut c = t_id;
                    while c < c_in {
                        let v = unsafe { *src.add(src_off + c as usize) };
                        amax = amax.max(v.abs());
                        c += nt;
                    }
                }
                kk += 1;
            }
        }
        let (scale, inv_scale) = quant_scales(unsafe { block_max(amax, smem) });
        if t_id == 0 {
            unsafe { *sx.add(to as usize) = scale };
        }
        unsafe {
            im2col_body(
                &StoreI8(inv_scale),
                src,
                dst_q,
                t_in,
                c_in,
                kernel,
                stride,
                pad,
                dil,
                k_pad,
            );
        }
    }
}

// Output-stationary col2im for `ConvTranspose1d` (`ups.0`: k=20, s=10, p=5; `ups.1`: k=12, s=6, p=3).
// `col` is `[t_in, kernel * c_out]` (index `t_in * (kernel * c_out) + kk * c_out + c`),
// produced by `GEMM(x: [t_in, c_in], w_col: [kernel * c_out, c_in])`.
// Output `dst` is `[t_out, c_out]` with `bias[c]` added. When `reflect_left != 0`, fuses
// `ReflectionPad1d((1, 0))` directly (row 0 writes `to = 1`, row `r > 0` writes `to = r - 1`).
// Grid: `(t_out,)`, Block: `(256,)`.
gpu_kernel! {
    launch_bounds(256);
    pub unsafe fn col2im_f32(
        col: *const f32,
        bias: *const f32,
        add_src: *const f32,
        dst: *mut f32,
        t_in: i32,
        t_out: i32,
        c_out: i32,
        kernel: i32,
        stride: i32,
        pad: i32,
        reflect_left: i32,
    ) {
        let row = bid_x();
        let to = if reflect_left == 0 {
            row
        } else if row == 0 {
            if t_out > 2 { 1 } else { 0 }
        } else {
            row - 1
        };
        let kc = (kernel * c_out) as usize;
        let row_off = (row as usize) * (c_out as usize);
        let mut c = tid();
        while c < c_out {
            let mut sum = unsafe { load_or_zero(bias, c as usize) };
            // to + pad = ti * stride + kk, with 0 <= kk < kernel and 0 <= ti < t_in
            let p_idx = to + pad;
            let mut kk = p_idx % stride;
            while kk < kernel {
                let num = p_idx - kk;
                if num >= 0 {
                    let ti = num / stride;
                    if ti < t_in {
                        sum += unsafe { *col.add((ti as usize) * kc + (kk * c_out + c) as usize) };
                    }
                }
                kk += stride;
            }
            sum += unsafe { *add_src.add(row_off + c as usize) };
            unsafe { *dst.add(row_off + c as usize) = sum };
            c += ntid();
        }
    }
}

// Dedicated depthwise `ConvTranspose1d(groups=C, k=3, stride=2, pad=1, output_padding=1)`
// used by `AdainResBlk1d.pool` (`F0.1`, `N.1`, `decode.3`).
// `w` is `[C, 3]` (already weight_norm folded). `src: [t_in, C]` -> `dst: [2 * t_in, C]`.
// Grid: `(2 * t_in,)`, Block: `(256,)`.
gpu_kernel! {
    launch_bounds(256);
    pub unsafe fn depthwise_conv_transpose1d_s2_k3_f32(
        src: *const f32,
        w: *const f32,
        bias: *const f32,
        dst: *mut f32,
        t_in: i32,
        c_dim: i32,
    ) {
        let to = bid_x();
        // to + 1 = 2 * ti + kk, kk in {0, 1, 2}
        let p_idx = to + 1;
        let mut c = tid();
        while c < c_dim {
            let mut sum = unsafe { load_or_zero(bias, c as usize) };
            let w_base = (c as usize) * 3;
            let mut kk = p_idx & 1;
            while kk < 3 {
                let ti = (p_idx - kk) >> 1;
                if ti >= 0 && ti < t_in {
                    let sv = unsafe { *src.add((ti as usize) * (c_dim as usize) + (c as usize)) };
                    let wv = unsafe { *w.add(w_base + kk as usize) };
                    sum += sv * wv;
                }
                kk += 2;
            }
            unsafe { *dst.add((to as usize) * (c_dim as usize) + (c as usize)) = sum };
            c += ntid();
        }
    }
}

// Direct 1-channel Conv1d(k=3, stride=2, pad=1, dil=1) for `F0_conv` and `N_conv`.
// Grid: `(t_out.div_ceil(256),)`, Block: `(256,)`.
gpu_kernel! {
    launch_bounds(256);
    pub unsafe fn conv1d_1ch_k3s2_f32(
        src: *const f32,
        w: *const f32,
        bias: *const f32,
        dst: *mut f32,
        t_in: i32,
        t_out: i32,
    ) {
        let to = bid_x() * ntid() + tid();
        if to >= t_out {
            return;
        }
        let mut sum = unsafe { *bias };
        let mut kk = 0;
        while kk < 3 {
            let ti = 2 * to - 1 + kk;
            if ti >= 0 && ti < t_in {
                sum += unsafe { *src.add(ti as usize) * *w.add(kk as usize) };
            }
            kk += 1;
        }
        unsafe { *dst.add(to as usize) = sum };
    }
}
