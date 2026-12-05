//! CUDA Ampere/Ada/Blackwell W8A8 INT8 Tensor-Core GEMM outputting `f32` with fused
//! dequantization + optional bias + optional residual addition:
//!   y[m, n] = float(sum_k x_q[m, k] * w_q[n, k]) * sx[m] * sw[n] + bias[n] + res[m, n]
//!
//! Adapted from tusk's `gemm_w8a8::cuda` kernel.

use cuda_device::async_copy::{cp_async_commit_group, cp_async_wait_group};
use cuda_device::shared::cvta_generic_to_shared_u32;
use cuda_device::wmma::{ldmatrix_x4_shared_u32, mma_m16n8k32_s32_s8};
use cuda_device::{DynamicSharedArray, kernel, launch_bounds, ptx_asm, thread};

const BK: u32 = 64;

pub trait Cfg {
    const BM: u32;
    const BN: u32;
    const WM: u32;
    const WN: u32;
    const STAGES: u32;
    const BKS: u32;
    const WARPS_N: u32 = Self::BN / Self::WN;
    const THREADS: u32 = (Self::BM / Self::WM) * Self::WARPS_N * 32;
    const CHUNKS: u32 = Self::BKS / 16;
    const A_STAGE: u32 = Self::BM * Self::BKS;
    const B_STAGE: u32 = Self::BN * Self::BKS;
    const A_CHUNKS: u32 = Self::BM * Self::CHUNKS;
    const B_CHUNKS: u32 = Self::BN * Self::CHUNKS;
    const A_ITERS: u32 = Self::A_CHUNKS.div_ceil(Self::THREADS);
    const B_ITERS: u32 = Self::B_CHUNKS.div_ceil(Self::THREADS);
    const A_EVEN: bool = Self::A_CHUNKS % Self::THREADS == 0;
    const B_EVEN: bool = Self::B_CHUNKS % Self::THREADS == 0;
    const HALVES: u32 = Self::BKS / BK;
}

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
fn swz<C: Cfg>(row: u32, chunk: u32) -> u32 {
    if C::BKS == 64 {
        row * 64 + ((chunk ^ ((row >> 1) & 3)) << 4)
    } else {
        row * 128 + ((chunk ^ (row & 7)) << 4)
    }
}

#[inline(always)]
unsafe fn wait_stages<C: Cfg>() {
    unsafe {
        match C::STAGES {
            3 => cp_async_wait_group(1),
            4 => cp_async_wait_group(2),
            6 => cp_async_wait_group(4),
            _ => cp_async_wait_group(6),
        }
    }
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
            let b_base = a_base + C::STAGES * C::A_STAGE;

            let mut acc = [[[0i32; 4]; NI]; MI];

            let mut s = 0u32;
            #[unroll]
            while s < C::STAGES - 1 {
                if s < k_tiles {
                    let k0 = s * C::BKS;
                    let mut r = 0u32;
                    #[unroll]
                    while r < C::A_ITERS {
                        let i = tid + r * C::THREADS;
                        if C::A_EVEN || i < C::A_CHUNKS {
                            let row = i / C::CHUNKS;
                            let chunk = i % C::CHUNKS;
                            let gm = m0 + row;
                            let valid = (gm as i32) < m;
                            let src = unsafe {
                                x.offset(
                                    (if valid { gm as isize } else { 0 }) * kk64
                                        + (k0 + chunk * 16) as isize,
                                )
                            };
                            unsafe {
                                cp_async16(
                                    a_base + s * C::A_STAGE + swz::<C>(row, chunk),
                                    src,
                                    valid,
                                )
                            };
                        }
                        r += 1;
                    }
                    let mut r = 0u32;
                    #[unroll]
                    while r < C::B_ITERS {
                        let i = tid + r * C::THREADS;
                        if C::B_EVEN || i < C::B_CHUNKS {
                            let row = i / C::CHUNKS;
                            let chunk = i % C::CHUNKS;
                            let gn = n0 + row;
                            let valid = (gn as i32) < n;
                            let src = unsafe {
                                w.offset(
                                    (if valid { gn as isize } else { 0 }) * kk64
                                        + (k0 + chunk * 16) as isize,
                                )
                            };
                            unsafe {
                                cp_async16(
                                    b_base + s * C::B_STAGE + swz::<C>(row, chunk),
                                    src,
                                    valid,
                                )
                            };
                        }
                        r += 1;
                    }
                }
                unsafe { cp_async_commit_group() };
                s += 1;
            }

            let mut kt = 0u32;
            while kt < k_tiles {
                unsafe { wait_stages::<C>() };
                thread::sync_threads();
                let next = kt + C::STAGES - 1;
                if next < k_tiles {
                    let st = next % C::STAGES;
                    let k0 = next * C::BKS;
                    let mut r = 0u32;
                    #[unroll]
                    while r < C::A_ITERS {
                        let i = tid + r * C::THREADS;
                        if C::A_EVEN || i < C::A_CHUNKS {
                            let row = i / C::CHUNKS;
                            let chunk = i % C::CHUNKS;
                            let gm = m0 + row;
                            let valid = (gm as i32) < m;
                            let src = unsafe {
                                x.offset(
                                    (if valid { gm as isize } else { 0 }) * kk64
                                        + (k0 + chunk * 16) as isize,
                                )
                            };
                            unsafe {
                                cp_async16(
                                    a_base + st * C::A_STAGE + swz::<C>(row, chunk),
                                    src,
                                    valid,
                                )
                            };
                        }
                        r += 1;
                    }
                    let mut r = 0u32;
                    #[unroll]
                    while r < C::B_ITERS {
                        let i = tid + r * C::THREADS;
                        if C::B_EVEN || i < C::B_CHUNKS {
                            let row = i / C::CHUNKS;
                            let chunk = i % C::CHUNKS;
                            let gn = n0 + row;
                            let valid = (gn as i32) < n;
                            let src = unsafe {
                                w.offset(
                                    (if valid { gn as isize } else { 0 }) * kk64
                                        + (k0 + chunk * 16) as isize,
                                )
                            };
                            unsafe {
                                cp_async16(
                                    b_base + st * C::B_STAGE + swz::<C>(row, chunk),
                                    src,
                                    valid,
                                )
                            };
                        }
                        r += 1;
                    }
                }
                unsafe { cp_async_commit_group() };

                let stage = kt % C::STAGES;
                let a_st = a_base + stage * C::A_STAGE;
                let b_st = b_base + stage * C::B_STAGE;
                let mut half = 0u32;
                #[unroll]
                while half < C::HALVES {
                    let mut kk = 0u32;
                    #[unroll]
                    while kk < BK {
                        let c0 = half * 4 + (kk >> 4);
                        let mut a = [[0u32; 4]; MI];
                        let mut i = 0usize;
                        #[unroll]
                        while i < MI {
                            let row =
                                wm * C::WM + (i as u32) * 16 + (lane & 7) + ((lane >> 3) & 1) * 8;
                            a[i] = unsafe {
                                ldmatrix_x4_shared_u32(a_st + swz::<C>(row, c0 + (lane >> 4)))
                            };
                            i += 1;
                        }
                        let mut b = [[0u32; 2]; NI];
                        let mut j = 0usize;
                        #[unroll]
                        while j < NI {
                            let row = wn * C::WN + (j as u32) * 8 + (lane & 7) + (lane >> 4) * 8;
                            let r = unsafe {
                                ldmatrix_x4_shared_u32(b_st + swz::<C>(row, c0 + ((lane >> 3) & 1)))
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
                                acc[i][j] = unsafe {
                                    mma_m16n8k32_s32_s8(acc[i][j], a[i], [b[j][0], b[j][1]])
                                };
                                j += 1;
                            }
                            i += 1;
                        }
                        kk += 32;
                    }
                    half += 1;
                }
                kt += 1;
            }
            unsafe { cp_async_wait_group(0) };

            let has_bias = !bias.is_null();
            let has_res = !res.is_null();
            let group = lane >> 2;
            let tid4 = lane & 3;
            let mut j = 0usize;
            #[unroll]
            while j < NI {
                let col = n0 + wn * C::WN + (j as u32) * 8 + tid4 * 2;
                if (col as i32) < n {
                    let w0 = unsafe { *sw.add(col as usize) };
                    let w1 = if (col as i32 + 1) < n {
                        unsafe { *sw.add(col as usize + 1) }
                    } else {
                        0.0
                    };
                    let b0 = if has_bias {
                        unsafe { *bias.add(col as usize) }
                    } else {
                        0.0
                    };
                    let b1 = if has_bias && (col as i32 + 1) < n {
                        unsafe { *bias.add(col as usize + 1) }
                    } else {
                        0.0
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
                                if (col as i32 + 1) < n {
                                    let mut v1 = (acc[i][j][2 * h + 1] as f32) * s * w1 + b1;
                                    if has_res {
                                        v1 += unsafe { *res.offset(off + 1) };
                                    }
                                    // `col` is always even (`tid4 * 2`), so `[f32; 2]` is 8-byte aligned when `n` is even.
                                    if (n & 1) == 0 {
                                        unsafe { *(y.offset(off) as *mut [f32; 2]) = [v0, v1] };
                                    } else {
                                        unsafe {
                                            *y.offset(off) = v0;
                                            *y.offset(off + 1) = v1;
                                        }
                                    }
                                } else {
                                    unsafe { *y.offset(off) = v0 };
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
        $st:literal, $bks:literal, $threads:literal, $mi:literal, $ni:literal, $mb:literal) ),* $(,)?) => {
        $(
            pub enum $cfg {}
            impl Cfg for $cfg {
                const BM: u32 = $bm;
                const BN: u32 = $bn;
                const WM: u32 = $wm;
                const WN: u32 = $wn;
                const STAGES: u32 = $st;
                const BKS: u32 = $bks;
            }
            const _: () = assert!(
                <$cfg as Cfg>::THREADS == $threads && $wm / 16 == $mi && $wn / 8 == $ni && $ni % 2 == 0
            );
            gemm_kernel_f32!($i8, $cfg, $mi, $ni, $threads, $mb);
        )*
    };
}

// Tailored tile configs for Kokoro's shapes (M up to 120k, N in {128, 256, 512, 768, 1024, 1536, 2048, 5120}).
gemm_configs! {
    (C0, gemm_w8a8_i8_c0, 64, 128, 64, 32, 4, 64, 128, 4, 4, 2),
    (C1, gemm_w8a8_i8_c1, 128, 128, 64, 32, 4, 64, 256, 4, 4, 1),
    (C2, gemm_w8a8_i8_c2, 128, 256, 64, 64, 3, 64, 256, 4, 8, 1),
    (C3, gemm_w8a8_i8_c3, 256, 128, 64, 64, 3, 64, 256, 4, 8, 1),
    (C4, gemm_w8a8_i8_c4, 64, 64, 32, 32, 4, 64, 128, 2, 4, 2),
    (C5, gemm_w8a8_i8_c5, 32, 64, 32, 16, 4, 64, 128, 2, 2, 2),
}
