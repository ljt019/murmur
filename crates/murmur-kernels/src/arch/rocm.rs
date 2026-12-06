//! ROCm AMDGCN (`gfx1151` / RDNA 3.5 wave32) target primitives.

use core::arch::amdgpu;
use core::intrinsics::gpu::{amdgpu_dispatch_ptr, gpu_launch_sized_workgroup_mem};
use core::mem::transmute;

#[repr(simd)]
#[derive(Copy, Clone)]
struct I32x8([i32; 8]);

#[repr(simd)]
#[derive(Copy, Clone)]
struct I32x4([i32; 4]);

unsafe extern "unadjusted" {
    #[link_name = "llvm.amdgcn.wmma.i32.16x16x16.iu8.v8i32.v4i32"]
    fn llvm_wmma_i32_iu8(
        a_sign: bool,
        a: I32x4,
        b_sign: bool,
        b: I32x4,
        c: I32x8,
        clamp: bool,
    ) -> I32x8;

    #[link_name = "llvm.amdgcn.ds.swizzle"]
    fn llvm_ds_swizzle(src: i32, pattern: i32) -> i32;

    #[link_name = "llvm.amdgcn.rsq.f32"]
    fn llvm_rsq_f32(x: f32) -> f32;

    #[link_name = "llvm.sqrt.f32"]
    fn llvm_sqrt_f32(x: f32) -> f32;

    #[link_name = "llvm.rint.f32"]
    fn llvm_rint_f32(x: f32) -> f32;

    #[link_name = "llvm.floor.f32"]
    fn llvm_floor_f32(x: f32) -> f32;

    #[link_name = "llvm.exp2.f32"]
    fn llvm_exp2_f32(x: f32) -> f32;
}

#[inline(always)]
pub fn tid() -> i32 {
    amdgpu::workitem_id_x() as i32
}

#[inline(always)]
pub fn ntid() -> i32 {
    let dp = amdgpu_dispatch_ptr() as *const u16;
    unsafe { *dp.add(2) as i32 }
}

#[inline(always)]
pub fn bid_x() -> i32 {
    amdgpu::workgroup_id_x() as i32
}

#[inline(always)]
pub fn bid_y() -> i32 {
    amdgpu::workgroup_id_y() as i32
}

#[inline(always)]
pub fn nbid_y() -> i32 {
    let dp16 = amdgpu_dispatch_ptr() as *const u16;
    let dp32 = amdgpu_dispatch_ptr() as *const u32;
    unsafe {
        let wg_y = *dp16.add(3) as u32;
        (*dp32.add(4) / wg_y) as i32
    }
}

#[inline(always)]
pub fn sync() {
    unsafe {
        core::arch::asm!("s_waitcnt lgkmcnt(0)\n\ts_barrier", options(nostack));
    }
}

/// Self-resetting phase-flip grid barrier across `expected` co-resident workgroups
/// (requires `hipModuleLaunchCooperativeKernel`; `barrier` starts at `0`).
#[inline(always)]
pub unsafe fn grid_sync(barrier: *mut u32, expected: u32) {
    use core::sync::atomic::{AtomicU32, Ordering};
    sync();
    if tid() == 0 {
        let nb = if bid_x() == 0 && bid_y() == 0 {
            0x8000_0000u32.wrapping_sub(expected.wrapping_sub(1))
        } else {
            1u32
        };
        let b = unsafe { &*(barrier as *const AtomicU32) };
        let old = b.fetch_add(nb, Ordering::Release);
        while ((old ^ b.load(Ordering::Acquire)) & 0x8000_0000) == 0 {}
    }
    sync();
}

/// Launch-sized dynamic LDS base pointer (byte-addressed, `addrspace(3)`).
#[inline(always)]
pub fn dynamic_smem_u8() -> *mut u8 {
    gpu_launch_sized_workgroup_mem::<u8>()
}

/// Exact IEEE-754 round-to-nearest-even f32 -> bf16 bits.
#[inline(always)]
pub fn to_bf(x: f32) -> u16 {
    let bits = x.to_bits();
    if (bits & 0x7fff_ffff) > 0x7f80_0000 {
        return ((bits >> 16) | 0x0040) as u16;
    }
    let rounding_bias = 0x7fffu32 + ((bits >> 16) & 1);
    (bits.wrapping_add(rounding_bias) >> 16) as u16
}

#[inline(always)]
pub fn pack_bf2(lo: f32, hi: f32) -> u32 {
    (to_bf(lo) as u32) | ((to_bf(hi) as u32) << 16)
}

/// Round-to-nearest-even f32 -> i32 (`v_rndne_f32`).
#[inline(always)]
pub fn f2i_rn(x: f32) -> i32 {
    unsafe { llvm_rint_f32(x) as i32 }
}

#[inline(always)]
pub fn rsqrtf(x: f32) -> f32 {
    unsafe { llvm_rsq_f32(x) }
}

#[inline(always)]
pub fn sqrtf(x: f32) -> f32 {
    unsafe { llvm_sqrt_f32(x) }
}

pub use libm::{atan2f, tanhf};

/// Pure f32 degree-9 minimax `sin(x)` on `[-pi, pi]` (< 2 ULP, avoids `libm::sinf`'s f64 path).
#[inline(always)]
pub fn sinf(x: f32) -> f32 {
    const PI: f32 = core::f32::consts::PI;
    const HALF_PI: f32 = core::f32::consts::FRAC_PI_2;
    let u = if x > HALF_PI {
        PI - x
    } else if x < -HALF_PI {
        -PI - x
    } else {
        x
    };
    let u2 = u * u;
    let p = 2.752_556_2e-6f32 * u2 - 1.984_087_4e-4;
    let p = p * u2 + 8.333_331e-3;
    let p = p * u2 - 1.666_666_7e-1;
    u + (u * u2) * p
}

#[inline(always)]
pub fn expf(x: f32) -> f32 {
    unsafe { llvm_exp2_f32(x * core::f32::consts::LOG2_E) }
}

#[inline(always)]
pub fn floorf(x: f32) -> f32 {
    unsafe { llvm_floor_f32(x) }
}

#[inline(always)]
pub fn shuffle_xor_f32(v: f32, mask: u32) -> f32 {
    let bits = v.to_bits() as i32;
    let out = unsafe {
        match mask {
            1 => llvm_ds_swizzle(bits, (1 << 10) | 0x1f),
            2 => llvm_ds_swizzle(bits, (2 << 10) | 0x1f),
            4 => llvm_ds_swizzle(bits, (4 << 10) | 0x1f),
            8 => llvm_ds_swizzle(bits, (8 << 10) | 0x1f),
            16 => llvm_ds_swizzle(bits, (16 << 10) | 0x1f),
            _ => {
                let lane = amdgpu::workitem_id_x() & 31;
                amdgpu::ds_bpermute((lane ^ mask) << 2, bits as u32) as i32
            }
        }
    };
    f32::from_bits(out as u32)
}

/// RDNA 3.5 wave32 `v_wmma_i32_16x16x16_iu8` (signed int8 x signed int8 -> exact int32).
#[inline(always)]
pub unsafe fn wmma_i32_i8(a: [u32; 4], b: [u32; 4], c: [i32; 8]) -> [i32; 8] {
    unsafe {
        transmute(llvm_wmma_i32_iu8(
            true,
            transmute::<[u32; 4], I32x4>(a),
            true,
            transmute::<[u32; 4], I32x4>(b),
            I32x8(c),
            false,
        ))
    }
}
