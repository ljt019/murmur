//! RDNA 3.5 (`gfx1151`, wave32) fused-epilogue INT8 W8A8 GEMM outputting `f32` with optional
//! bias and optional residual addition using `v_wmma_i32_16x16x16_iu8`.
//!
//! Adapted from tusk's `gemm_w8a8::rocm` kernel.

use super::{Tile, swz};
use crate::arch::{dynamic_smem_u8, wmma_i32_i8};
use crate::common::{bid_x, bid_y, load_or_zero, sync, tid};

#[repr(C, align(16))]
#[derive(Clone, Copy)]
struct U4([u32; 4]);

#[inline(always)]
unsafe fn ld16<T>(p: *const T) -> [u32; 4] {
    unsafe { (*(p as *const U4)).0 }
}

#[inline(always)]
unsafe fn ld_chunk<C: Tile>(
    g: *const i8,
    row0: u32,
    rows: i32,
    ld: isize,
    k0: u32,
    t: u32,
    r: usize,
) -> [u32; 4] {
    let i = t + (r as u32) * C::THREADS;
    let gr = row0 + i / C::CHUNKS;
    if (gr as i32) < rows {
        unsafe { ld16(g.offset(gr as isize * ld + (k0 + (i % C::CHUNKS) * 16) as isize)) }
    } else {
        [0u32; 4]
    }
}

#[inline(always)]
unsafe fn st_chunk<C: Tile>(base: *mut u8, t: u32, r: usize, v: [u32; 4]) {
    let i = t + (r as u32) * C::THREADS;
    unsafe { *(base.add(swz(i / C::CHUNKS, i % C::CHUNKS) as usize) as *mut U4) = U4(v) };
}

macro_rules! for_lit {
    (@emit $v:ident [$($i:literal)*] $body:block) => {{
        #[allow(non_upper_case_globals)]
        {
            $( { const $v: usize = $i; $body } )*
        }
    }};
    ($v:ident in 0..1 => $b:block) => { for_lit!(@emit $v [0] $b) };
    ($v:ident in 0..2 => $b:block) => { for_lit!(@emit $v [0 1] $b) };
    ($v:ident in 0..4 => $b:block) => { for_lit!(@emit $v [0 1 2 3] $b) };
    ($v:ident in 0..8 => $b:block) => { for_lit!(@emit $v [0 1 2 3 4 5 6 7] $b) };
}

macro_rules! gemm_kernel_rocm {
    ($name:ident, $cfg:ty, $mi:tt, $ni:tt, $ai:tt, $bi:tt) => {
        gpu_kernel! {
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
            const AI: usize = $ai;
            const BI: usize = $bi;

            let t = tid() as u32;
            let lane = t & 31;
            let l16 = lane & 15;
            let half = lane >> 4;
            let warp = t >> 5;
            let wm = warp / C::WARPS_N;
            let wn = warp % C::WARPS_N;

            let m0 = (bid_x() as u32) * C::BM;
            let n0 = (bid_y() as u32) * C::BN;
            let k_tiles = (k as u32) / C::BKS;
            let kk = k as isize;

            let smem = dynamic_smem_u8();
            let a_base = smem;
            let b_base = unsafe { smem.add((2 * C::A_STAGE) as usize) };

            let mut acc = [[[0i32; 8]; NI]; MI];

            unsafe {
                for_lit!(r in 0..$ai => {
                    st_chunk::<C>(a_base, t, r, ld_chunk::<C>(x, m0, m, kk, 0, t, r));
                });
                for_lit!(r in 0..$bi => {
                    st_chunk::<C>(b_base, t, r, ld_chunk::<C>(w, n0, n, kk, 0, t, r));
                });
            }
            sync();

            let mut kt = 0u32;
            while kt < k_tiles {
                let cur = kt & 1;
                let a_st = unsafe { a_base.add((cur * C::A_STAGE) as usize) };
                let b_st = unsafe { b_base.add((cur * C::B_STAGE) as usize) };

                let mut a_pref = [[0u32; 4]; AI];
                let mut b_pref = [[0u32; 4]; BI];
                let has_next = kt + 1 < k_tiles;
                if has_next {
                    let k0 = (kt + 1) * C::BKS;
                    unsafe {
                        for_lit!(r in 0..$ai => {
                            a_pref[r] = ld_chunk::<C>(x, m0, m, kk, k0, t, r);
                        });
                        for_lit!(r in 0..$bi => {
                            b_pref[r] = ld_chunk::<C>(w, n0, n, kk, k0, t, r);
                        });
                    }
                }

                let mut ks = 0u32;
                while ks < C::CHUNKS {
                    let mut b_frag = [[0u32; 4]; NI];
                    unsafe {
                        for_lit!(j in 0..$ni => {
                            let row = wn * C::WN + (j as u32) * 16 + l16;
                            b_frag[j] = ld16(b_st.add(swz(row, ks) as usize));
                        });
                        for_lit!(i in 0..$mi => {
                            let row = wm * C::WM + (i as u32) * 16 + l16;
                            let a_frag = ld16(a_st.add(swz(row, ks) as usize));
                            for_lit!(j in 0..$ni => {
                                acc[i][j] = wmma_i32_i8(a_frag, b_frag[j], acc[i][j]);
                            });
                        });
                    }
                    ks += 1;
                }

                if has_next {
                    let nxt = cur ^ 1;
                    let a_nxt = unsafe { a_base.add((nxt * C::A_STAGE) as usize) };
                    let b_nxt = unsafe { b_base.add((nxt * C::B_STAGE) as usize) };
                    unsafe {
                        for_lit!(r in 0..$ai => {
                            st_chunk::<C>(a_nxt, t, r, a_pref[r]);
                        });
                        for_lit!(r in 0..$bi => {
                            st_chunk::<C>(b_nxt, t, r, b_pref[r]);
                        });
                    }
                    sync();
                }

                kt += 1;
            }

            let has_res = !res.is_null();
            unsafe {
                for_lit!(j in 0..$ni => {
                    let col = n0 + wn * C::WN + (j as u32) * 16 + l16;
                    if (col as i32) < n {
                        let w_s = *sw.add(col as usize);
                        let b_v = load_or_zero(bias, col as usize);
                        for_lit!(i in 0..$mi => {
                            let row_base = m0 + wm * C::WM + (i as u32) * 16 + half;
                            for_lit!(e in 0..8 => {
                                let row = row_base + (e as u32) * 2;
                                if (row as i32) < m {
                                    let s_m = *sx.add(row as usize);
                                    let off = row as isize * n as isize + col as isize;
                                    let mut val = (acc[i][j][e] as f32) * s_m * w_s + b_v;
                                    if has_res {
                                        val += *res.offset(off);
                                    }
                                    *y.offset(off) = val;
                                }
                            });
                        });
                    }
                });
            }
        }
        }
    };
}

macro_rules! gemm_configs_rocm {
    ($( ($cfg:ident, $i8:ident, $bm:literal, $bn:literal, $wm:literal, $wn:literal,
        $threads:literal, $mi:tt, $ni:tt, $ai:tt, $bi:tt) ),* $(,)?) => {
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
                    && $wm / 16 == $mi
                    && $wn / 16 == $ni
                    && <$cfg as Tile>::A_CHUNKS % $threads == 0
                    && <$cfg as Tile>::B_CHUNKS % $threads == 0
                    && <$cfg as Tile>::A_ITERS == $ai
                    && <$cfg as Tile>::B_ITERS == $bi
                    && 2 * (<$cfg as Tile>::A_STAGE + <$cfg as Tile>::B_STAGE) <= 65536
            );
            gemm_kernel_rocm!($i8, $cfg, $mi, $ni, $ai, $bi);
        )*
    };
}

gemm_configs_rocm! {
    (C0, gemm_w8a8_i8_c0, 64,  128, 32, 64, 128, 2, 4, 2, 4),
    (C1, gemm_w8a8_i8_c1, 128, 128, 64, 32, 256, 4, 2, 2, 2),
    (C2, gemm_w8a8_i8_c2, 128, 256, 64, 64, 256, 4, 4, 2, 4),
    (C3, gemm_w8a8_i8_c3, 64,  64,  32, 32, 128, 2, 2, 2, 2),
    (C4, gemm_w8a8_i8_c4, 32,  64,  16, 32, 128, 1, 2, 1, 2),
}
