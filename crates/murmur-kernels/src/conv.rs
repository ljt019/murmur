//! 1D Convolution, Transposed Convolution, im2col (+ fused INT8 quant / BF16 cast), and
//! depthwise ConvTranspose1d kernels in `[T, C]` row-major layout.

use crate::common::{
    INT8_MAX_F, bid_x, block_max, clamp_sym, f2i_rn, fmaxf, ntid, pack_bf2, quant_scales, tid,
    to_bf, warp_max,
};

#[repr(C, align(16))]
#[derive(Copy, Clone)]
struct F4(f32, f32, f32, f32);

#[repr(C, align(8))]
#[derive(Copy, Clone)]
struct U2(u32, u32);

#[inline(always)]
fn amax4(v: F4) -> f32 {
    let a0 = if v.0 < 0.0 { -v.0 } else { v.0 };
    let a1 = if v.1 < 0.0 { -v.1 } else { v.1 };
    let a2 = if v.2 < 0.0 { -v.2 } else { v.2 };
    let a3 = if v.3 < 0.0 { -v.3 } else { v.3 };
    fmaxf(fmaxf(a0, a1), fmaxf(a2, a3))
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
    unsafe fn store4(dst: *mut Self::Elem, v: F4);
    unsafe fn store4_zero(dst: *mut Self::Elem);
    fn cvt(v: f32) -> Self::Elem;
}

struct StoreF32;
impl Im2colStore for StoreF32 {
    type Elem = f32;
    const ZERO: f32 = 0.0;
    #[inline(always)]
    unsafe fn store4(dst: *mut f32, v: F4) {
        unsafe { *(dst as *mut F4) = v };
    }
    #[inline(always)]
    unsafe fn store4_zero(dst: *mut f32) {
        unsafe { *(dst as *mut F4) = F4(0.0, 0.0, 0.0, 0.0) };
    }
    #[inline(always)]
    fn cvt(v: f32) -> f32 {
        v
    }
}

struct StoreBf16;
impl Im2colStore for StoreBf16 {
    type Elem = u16;
    const ZERO: u16 = 0;
    #[inline(always)]
    unsafe fn store4(dst: *mut u16, v: F4) {
        unsafe { *(dst as *mut U2) = U2(pack_bf2(v.0, v.1), pack_bf2(v.2, v.3)) };
    }
    #[inline(always)]
    unsafe fn store4_zero(dst: *mut u16) {
        unsafe { *(dst as *mut U2) = U2(0, 0) };
    }
    #[inline(always)]
    fn cvt(v: f32) -> u16 {
        to_bf(v)
    }
}

#[inline(always)]
unsafe fn im2col_body<S: Im2colStore>(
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
                        S::store4(dst.add(dst_off + off), v);
                    }
                    c4 += nt;
                }
            } else {
                let mut c4 = t_id;
                while c4 < c4_max {
                    let off = (c4 as usize) << 2;
                    unsafe { S::store4_zero(dst.add(dst_off + off)) };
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
                    unsafe { *dst.add(dst_off + c as usize) = S::cvt(*src.add(src_off + c as usize)) };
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
// Grid: `(t_out,)`, Block: `(128,)` (or `(256,)`).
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
        unsafe { im2col_body::<StoreF32>(src, dst, t_in, c_in, kernel, stride, pad, dil, k_pad) };
    }
}

// Fused 1D im2col + f32->bf16 cast for BF16 Tensor Core Conv1d GEMM.
// Grid: `(t_out,)`, Block: `(128,)` (or `(256,)`).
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
        unsafe { im2col_body::<StoreBf16>(src, dst, t_in, c_in, kernel, stride, pad, dil, k_pad) };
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
                    amax = fmaxf(amax, amax4(v));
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
        let out_base = (to as usize) * (k_pad as usize);
        let t_base = to * stride - pad;
        let ci = c_in as usize;

        if (c_in & 3) == 0 && (k_pad & 3) == 0 {
            let c4_max = c_in >> 2;
            let mut amax = 0.0f32;
            let mut kk = 0;
            while kk < kernel {
                let ti = t_base + kk * dil;
                if ti >= 0 && ti < t_in {
                    let src_off = (ti as usize) * ci;
                    let mut c4 = t_id;
                    while c4 < c4_max {
                        let v = unsafe { *(src.add(src_off + ((c4 as usize) << 2)) as *const F4) };
                        amax = fmaxf(amax, amax4(v));
                        c4 += nt;
                    }
                }
                kk += 1;
            }
            let (scale, inv_scale) = quant_scales(unsafe { block_max(amax, smem) });
            if t_id == 0 {
                unsafe { *sx.add(to as usize) = scale };
            }

            kk = 0;
            while kk < kernel {
                let ti = t_base + kk * dil;
                let dst_off = out_base + (kk as usize) * ci;
                if ti >= 0 && ti < t_in {
                    let src_off = (ti as usize) * ci;
                    let mut c4 = t_id;
                    while c4 < c4_max {
                        let off = (c4 as usize) << 2;
                        let v = unsafe { *(src.add(src_off + off) as *const F4) };
                        unsafe { *(dst_q.add(dst_off + off) as *mut u32) = quant_pack4(v, inv_scale) };
                        c4 += nt;
                    }
                } else {
                    let mut c4 = t_id;
                    while c4 < c4_max {
                        let off = (c4 as usize) << 2;
                        unsafe { *(dst_q.add(dst_off + off) as *mut u32) = 0u32 };
                        c4 += nt;
                    }
                }
                kk += 1;
            }
        } else {
            // Scalar fallback when `c_in` is not divisible by 4 (e.g. `decoder.decode` c_in=1090).
            let mut amax = 0.0f32;
            let mut kk = 0;
            while kk < kernel {
                let ti = t_base + kk * dil;
                if ti >= 0 && ti < t_in {
                    let src_off = (ti as usize) * ci;
                    let mut c = t_id;
                    while c < c_in {
                        let v = unsafe { *src.add(src_off + c as usize) };
                        amax = fmaxf(amax, if v < 0.0 { -v } else { v });
                        c += nt;
                    }
                }
                kk += 1;
            }
            let (scale, inv_scale) = quant_scales(unsafe { block_max(amax, smem) });
            if t_id == 0 {
                unsafe { *sx.add(to as usize) = scale };
            }

            kk = 0;
            while kk < kernel {
                let ti = t_base + kk * dil;
                let dst_off = out_base + (kk as usize) * ci;
                if ti >= 0 && ti < t_in {
                    let src_off = (ti as usize) * ci;
                    let mut c = t_id;
                    while c < c_in {
                        let v = unsafe { *src.add(src_off + c as usize) };
                        let q = f2i_rn(clamp_sym(v * inv_scale, INT8_MAX_F)) as i8;
                        unsafe { *dst_q.add(dst_off + c as usize) = q };
                        c += nt;
                    }
                } else {
                    let mut c = t_id;
                    while c < c_in {
                        unsafe { *dst_q.add(dst_off + c as usize) = 0i8 };
                        c += nt;
                    }
                }
                kk += 1;
            }
        }
        let k_active = kernel * c_in;
        let mut col = k_active + t_id;
        while col < k_pad {
            unsafe { *dst_q.add(out_base + col as usize) = 0i8 };
            col += nt;
        }
    }
}

// Output-stationary col2im for `ConvTranspose1d` (`ups.0`: k=20, s=10, p=5; `ups.1`: k=12, s=6, p=3).
// `col` is `[t_in, kernel * c_out]` (index `t_in * (kernel * c_out) + kk * c_out + c`),
// produced by `GEMM(x: [t_in, c_in], w_col: [kernel * c_out, c_in])`.
// Output `dst` is `[t_out, c_out]` with `bias[c]` added. Zero atomics, 100% coalesced!
// Grid: `(t_out,)`, Block: `(256,)`.
gpu_kernel! {
    launch_bounds(256);
    pub unsafe fn col2im_f32(
        col: *const f32,
        bias: *const f32,
        dst: *mut f32,
        t_in: i32,
        t_out: i32,
        c_out: i32,
        kernel: i32,
        stride: i32,
        pad: i32,
    ) {
        let to = bid_x();
        if to >= t_out {
            return;
        }
        let kc = (kernel * c_out) as usize;
        let has_bias = !bias.is_null();
        let mut c = tid();
        while c < c_out {
            let mut sum = if has_bias {
                unsafe { *bias.add(c as usize) }
            } else {
                0.0f32
            };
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
            unsafe { *dst.add((to as usize) * (c_out as usize) + (c as usize)) = sum };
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
        let t_out = 2 * t_in;
        if to >= t_out {
            return;
        }
        let has_bias = !bias.is_null();
        // to + 1 = 2 * ti + kk, kk in {0, 1, 2}
        let p_idx = to + 1;
        let mut c = tid();
        while c < c_dim {
            let mut sum = if has_bias {
                unsafe { *bias.add(c as usize) }
            } else {
                0.0f32
            };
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

// Direct Conv1d for tiny-channel layers (`F0_conv`, `N_conv`, `F0_proj`, `N_proj`, `noise_convs`,
// `conv_post`, `asr_res`) where `c_in` or `c_out` is small.
// `w` is `[c_out, kernel * c_in]` with inner index `kk * c_in + ci`.
// Grid: `(t_out,)`, Block: `(256,)`.
gpu_kernel! {
    launch_bounds(256);
    pub unsafe fn conv1d_direct_f32(
        src: *const f32,
        w: *const f32,
        bias: *const f32,
        dst: *mut f32,
        t_in: i32,
        t_out: i32,
        c_in: i32,
        c_out: i32,
        kernel: i32,
        stride: i32,
        pad: i32,
        dil: i32,
    ) {
        let to = bid_x();
        if to >= t_out {
            return;
        }
        let k_len = (kernel * c_in) as usize;
        let has_bias = !bias.is_null();
        let mut co = tid();
        while co < c_out {
            let mut sum = if has_bias {
                unsafe { *bias.add(co as usize) }
            } else {
                0.0f32
            };
            let w_base = (co as usize) * k_len;
            let mut kk = 0;
            while kk < kernel {
                let ti = to * stride - pad + kk * dil;
                if ti >= 0 && ti < t_in {
                    let s_base = (ti as usize) * (c_in as usize);
                    let wk_base = w_base + (kk * c_in) as usize;
                    let mut ci = 0;
                    while ci < c_in {
                        sum += unsafe { *src.add(s_base + ci as usize) * *w.add(wk_base + ci as usize) };
                        ci += 1;
                    }
                }
                kk += 1;
            }
            unsafe { *dst.add((to as usize) * (c_out as usize) + (co as usize)) = sum };
            co += ntid();
        }
    }
}
