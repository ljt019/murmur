//! CUDA Ampere/Ada/Blackwell W8A8 INT8 Tensor-Core GEMM outputting `f32` with fused
//! dequantization + optional bias + optional residual addition:
//!   y[m, n] = float(sum_k x_q[m, k] * w_q[n, k]) * sx[m] * sw[n] + bias[n] + res[m, n]
//!
//! Adapted from tusk's `gemm_w8a8::cuda` kernel.

use super::{Tile, swz};
use crate::common::load_or_zero;
use cuda_device::async_copy::{cp_async_commit_group, cp_async_wait_group};
use cuda_device::shared::cvta_generic_to_shared_u32;
use cuda_device::wmma::{ldmatrix_x4_shared_u32, mma_m16n8k32_s32_s8};
use cuda_device::{DynamicSharedArray, kernel, launch_bounds, ptx_asm, thread};

const STAGES: u32 = 4;

#[inline(always)]
unsafe fn cp_async16(smem: u32, gmem: *const i8, valid: bool) {
    let src_bytes: u32 = if valid { 16 } else { 0 };
    unsafe {
        ptx_asm!(
            "cp.async.cg.shared.global [%0], [%1], 16, %2;",
            in("r") smem,
            in("l") gmem as u64,
            in("r") src_bytes,
        );
    }
}

#[inline(always)]
unsafe fn cp_async_chunk<C: Tile>(
    g: *const i8,
    smem_stage: u32,
    row0: u32,
    rows: i32,
    ld: isize,
    k0: u32,
    i: u32,
) {
    let row = i / C::CHUNKS;
    let chunk = i % C::CHUNKS;
    let gr = row0 + row;
    let valid = (gr as i32) < rows;
    let src = unsafe {
        g.offset((if valid { gr as isize } else { 0 }) * ld + (k0 + chunk * 16) as isize)
    };
    unsafe { cp_async16(smem_stage + swz(row, chunk), src, valid) };
}

macro_rules! gemm_kernel_f32 {
    ($name:ident, $cfg:ty, $mi:literal, $ni:literal, $threads:literal, $min_blks:literal) => {
        #[kernel]
        #[launch_bounds($threads, $min_blks)]
        pub unsafe fn $name(
            x: *const i8,
            sx: *const f32,
            w: *const i8,
            sw: *const f32,
            bias: *const f32,
            res: *const f32,
            y: *mut f32,
            m: i32,
            n: i32,
            k: i32,
        ) {
            type C = $cfg;
            const MI: usize = $mi;
            const NI: usize = $ni;
            let tid = thread::threadIdx_x();
            let lane = tid & 31;
            let warp = tid >> 5;
            let wm = warp / C::WARPS_N;
            let wn = warp % C::WARPS_N;
            let m0 = thread::blockIdx_x() * C::BM;
            let n0 = thread::blockIdx_y() * C::BN;
            let k_tiles = (k as u32) / C::BKS;
            let kk64 = k as isize;

            let a_base =
                unsafe { cvta_generic_to_shared_u32(DynamicSharedArray::<u8, 128>::get_raw()) };
            let b_base = a_base + STAGES * C::A_STAGE;

            let mut acc = [[[0i32; 4]; NI]; MI];

            let mut s = 0u32;
            #[unroll]
            while s < STAGES - 1 {
                if s < k_tiles {
                    let k0 = s * C::BKS;
                    let a_st = a_base + s * C::A_STAGE;
                    let b_st = b_base + s * C::B_STAGE;
                    let mut r = 0u32;
                    #[unroll]
                    while r < C::A_ITERS {
                        let i = tid + r * C::THREADS;
                        unsafe { cp_async_chunk::<C>(x, a_st, m0, m, kk64, k0, i) };
                        r += 1;
                    }
                    let mut r = 0u32;
                    #[unroll]
                    while r < C::B_ITERS {
                        let i = tid + r * C::THREADS;
                        unsafe { cp_async_chunk::<C>(w, b_st, n0, n, kk64, k0, i) };
                        r += 1;
                    }
                }
                unsafe { cp_async_commit_group() };
                s += 1;
            }

            let mut kt = 0u32;
            while kt < k_tiles {
                unsafe { cp_async_wait_group(2) };
                thread::sync_threads();
                let next = kt + STAGES - 1;
                if next < k_tiles {
                    let st = next % STAGES;
                    let k0 = next * C::BKS;
                    let a_st = a_base + st * C::A_STAGE;
                    let b_st = b_base + st * C::B_STAGE;
                    let mut r = 0u32;
                    #[unroll]
                    while r < C::A_ITERS {
                        let i = tid + r * C::THREADS;
                        unsafe { cp_async_chunk::<C>(x, a_st, m0, m, kk64, k0, i) };
                        r += 1;
                    }
                    let mut r = 0u32;
                    #[unroll]
                    while r < C::B_ITERS {
                        let i = tid + r * C::THREADS;
                        unsafe { cp_async_chunk::<C>(w, b_st, n0, n, kk64, k0, i) };
                        r += 1;
                    }
                }
                unsafe { cp_async_commit_group() };

                let stage = kt % STAGES;
                let a_st = a_base + stage * C::A_STAGE;
                let b_st = b_base + stage * C::B_STAGE;
                let mut kk = 0u32;
                #[unroll]
                while kk < C::BKS {
                    let c0 = kk >> 4;
                    let mut a = [[0u32; 4]; MI];
                    let mut i = 0usize;
                    #[unroll]
                    while i < MI {
                        let row = wm * C::WM + (i as u32) * 16 + (lane & 7) + ((lane >> 3) & 1) * 8;
                        a[i] = unsafe { ldmatrix_x4_shared_u32(a_st + swz(row, c0 + (lane >> 4))) };
                        i += 1;
                    }
                    let mut b = [[0u32; 2]; NI];
                    let mut j = 0usize;
                    #[unroll]
                    while j < NI {
                        let row = wn * C::WN + (j as u32) * 8 + (lane & 7) + (lane >> 4) * 8;
                        let r = unsafe {
                            ldmatrix_x4_shared_u32(b_st + swz(row, c0 + ((lane >> 3) & 1)))
                        };
                        b[j] = [r[0], r[1]];
                        b[j + 1] = [r[2], r[3]];
                        j += 2;
                    }
                    let mut i = 0usize;
                    #[unroll]
                    while i < MI {
                        let mut j = 0usize;
                        #[unroll]
                        while j < NI {
                            acc[i][j] =
                                unsafe { mma_m16n8k32_s32_s8(acc[i][j], a[i], [b[j][0], b[j][1]]) };
                            j += 1;
                        }
                        i += 1;
                    }
                    kk += 32;
                }
                kt += 1;
            }
            unsafe { cp_async_wait_group(0) };

            let has_res = !res.is_null();
            let group = lane >> 2;
            let tid4 = lane & 3;
            let mut j = 0usize;
            #[unroll]
            while j < NI {
                let col = n0 + wn * C::WN + (j as u32) * 8 + tid4 * 2;
                if (col as i32) < n {
                    let pair = (col as i32 + 1) < n;
                    let c0 = col as usize;
                    let (w0, b0) = unsafe { (*sw.add(c0), load_or_zero(bias, c0)) };
                    let (w1, b1) = if pair {
                        unsafe { (*sw.add(c0 + 1), load_or_zero(bias, c0 + 1)) }
                    } else {
                        (0.0, 0.0)
                    };
                    let mut i = 0usize;
                    #[unroll]
                    while i < MI {
                        let mut h = 0usize;
                        #[unroll]
                        while h < 2 {
                            let row = m0 + wm * C::WM + (i as u32) * 16 + group + (h as u32) * 8;
                            if (row as i32) < m {
                                let s = unsafe { *sx.add(row as usize) };
                                let off = row as isize * n as isize + col as isize;
                                let mut v0 = (acc[i][j][2 * h] as f32) * s * w0 + b0;
                                if has_res {
                                    v0 += unsafe { *res.offset(off) };
                                }
                                unsafe { *y.offset(off) = v0 };
                                if pair {
                                    let mut v1 = (acc[i][j][2 * h + 1] as f32) * s * w1 + b1;
                                    if has_res {
                                        v1 += unsafe { *res.offset(off + 1) };
                                    }
                                    unsafe { *y.offset(off + 1) = v1 };
                                }
                            }
                            h += 1;
                        }
                        i += 1;
                    }
                }
                j += 1;
            }
        }
    };
}

macro_rules! gemm_configs {
    ($( ($cfg:ident, $i8:ident, $bm:literal, $bn:literal, $wm:literal, $wn:literal,
        $threads:literal, $mi:literal, $ni:literal, $mb:literal) ),* $(,)?) => {
        $(
            pub enum $cfg {}
            impl Tile for $cfg {
                const BM: u32 = $bm;
                const BN: u32 = $bn;
                const WM: u32 = $wm;
                const WN: u32 = $wn;
            }
            const _: () = assert!(
                <$cfg as Tile>::THREADS == $threads
                    && <$cfg as Tile>::A_CHUNKS % $threads == 0
                    && <$cfg as Tile>::B_CHUNKS % $threads == 0
                    && $wm / 16 == $mi
                    && $wn / 8 == $ni
                    && $ni % 2 == 0
            );
            gemm_kernel_f32!($i8, $cfg, $mi, $ni, $threads, $mb);
        )*
    };
}

// Tailored tile configs for Kokoro's shapes (M up to 120k, N in {128, 256, 512, 768, 1024, 1536, 2048, 5120}).
gemm_configs! {
    (C0, gemm_w8a8_i8_c0, 64, 128, 64, 32, 128, 4, 4, 2),
    (C4, gemm_w8a8_i8_c4, 64, 64, 32, 32, 128, 2, 4, 2),
    (C5, gemm_w8a8_i8_c5, 32, 64, 32, 16, 128, 2, 2, 2),
}
