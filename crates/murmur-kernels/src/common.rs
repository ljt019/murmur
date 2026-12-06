//! Shared device helpers (target-agnostic across CUDA PTX and ROCm AMDGCN).

#![allow(dead_code)]

#[allow(unused_imports)]
pub use crate::arch::{
    atan2f, bid_x, bid_y, expf, f2i_rn, floorf, nbid_y, ntid, pack_bf2, rsqrtf, shuffle_xor_f32,
    sinf, sqrtf, sync, tanhf, tid, to_bf,
};

pub const INT8_MAX_F: f32 = 127.0;
pub const PI: f32 = core::f32::consts::PI;
pub const TWO_PI: f32 = 2.0 * core::f32::consts::PI;

#[inline(always)]
pub fn fmaxf(a: f32, b: f32) -> f32 {
    a.max(b)
}

#[inline(always)]
pub fn fminf(a: f32, b: f32) -> f32 {
    a.min(b)
}

#[inline(always)]
pub fn clamp_sym(x: f32, m: f32) -> f32 {
    fminf(fmaxf(x, -m), m)
}

#[inline(always)]
pub fn quant_scales(row_max: f32) -> (f32, f32) {
    if row_max > 0.0 {
        (row_max / INT8_MAX_F, INT8_MAX_F / row_max)
    } else {
        (1.0, 0.0)
    }
}

#[inline(always)]
pub fn welford_merge(
    tot_cnt: &mut f32,
    tot_mean: &mut f32,
    tot_m2: &mut f32,
    c_b: f32,
    m_b: f32,
    m2_b: f32,
) {
    if c_b > 0.0 {
        let new_cnt = *tot_cnt + c_b;
        let delta = m_b - *tot_mean;
        *tot_mean = if *tot_cnt == 0.0 {
            m_b
        } else {
            *tot_mean + delta * (c_b / new_cnt)
        };
        *tot_m2 = *tot_m2 + m2_b + delta * delta * (*tot_cnt * c_b / new_cnt);
        *tot_cnt = new_cnt;
    }
}

#[inline(always)]
pub fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + expf(-x))
}

#[inline(always)]
pub fn leaky_relu(x: f32, slope: f32) -> f32 {
    if x >= 0.0 { x } else { x * slope }
}

/// HuggingFace `gelu_new` (used by `AlbertConfig` default).
#[inline(always)]
pub fn gelu_new(x: f32) -> f32 {
    // 0.5 * x * (1 + tanh(sqrt(2/pi) * (x + 0.044715 * x^3)))
    const SQRT_2_OVER_PI: f32 = 0.797_884_6;
    let inner = SQRT_2_OVER_PI * (x + 0.044_715 * x * x * x);
    0.5 * x * (1.0 + tanhf(inner))
}

#[inline(always)]
pub fn warp_sum(mut v: f32) -> f32 {
    v += shuffle_xor_f32(v, 16);
    v += shuffle_xor_f32(v, 8);
    v += shuffle_xor_f32(v, 4);
    v += shuffle_xor_f32(v, 2);
    v += shuffle_xor_f32(v, 1);
    v
}

#[inline(always)]
pub fn warp_max(mut v: f32) -> f32 {
    v = fmaxf(v, shuffle_xor_f32(v, 16));
    v = fmaxf(v, shuffle_xor_f32(v, 8));
    v = fmaxf(v, shuffle_xor_f32(v, 4));
    v = fmaxf(v, shuffle_xor_f32(v, 2));
    v = fmaxf(v, shuffle_xor_f32(v, 1));
    v
}

/// Race-free two-barrier block reduction (blockDim.x a multiple of 32, at most 1024).
#[inline(always)]
unsafe fn block_reduce<F: Fn(f32) -> f32>(v: f32, smem: *mut f32, identity: f32, warp_op: F) -> f32 {
    let lane = tid() & 31;
    let wid = tid() >> 5;
    let nwarps = ntid() >> 5;
    let v = warp_op(v);
    if lane == 0 {
        unsafe { *smem.add(wid as usize) = v };
    }
    sync();
    let out = if lane < nwarps {
        unsafe { *smem.add(lane as usize) }
    } else {
        identity
    };
    sync();
    warp_op(out)
}

#[inline(always)]
pub unsafe fn block_sum(v: f32, smem: *mut f32) -> f32 {
    unsafe { block_reduce(v, smem, 0.0, warp_sum) }
}

#[inline(always)]
pub unsafe fn block_max(v: f32, smem: *mut f32) -> f32 {
    unsafe { block_reduce(v, smem, -f32::MAX, warp_max) }
}

#[repr(C, align(16))]
#[derive(Clone, Copy)]
pub struct U4(pub [u32; 4]);
