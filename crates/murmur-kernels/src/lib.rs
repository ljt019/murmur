//! murmur's GPU kernels compiled to ROCm AMDGCN HSACO (`rustc --target amdgcn-amd-amdhsa`).
//!
//! Shares all model-level kernels (`attention`, `conv`, `elem`, `rnn`, `signal`) with the CUDA
//! entry point (`src/main.rs`), specializing only `arch::rocm` and `gemm_w8a8::rocm` for RDNA 3.5
//! `gfx1151` WMMA hardware.

#![cfg_attr(feature = "rocm", no_std)]
#![cfg_attr(
    feature = "rocm",
    feature(
        abi_gpu_kernel,
        abi_unadjusted,
        asm_experimental_arch,
        core_intrinsics,
        gpu_intrinsics,
        gpu_launch_sized_workgroup_mem,
        link_llvm_intrinsics,
        repr_simd,
        simd_ffi,
        stdarch_amdgpu,
    )
)]
#![allow(
    clippy::missing_safety_doc,
    clippy::too_many_arguments,
    internal_features,
    improper_ctypes
)]

#[cfg(all(feature = "cuda", feature = "rocm"))]
compile_error!("enable exactly one of `cuda` or `rocm` in murmur-kernels");
#[cfg(not(any(feature = "cuda", feature = "rocm")))]
compile_error!("enable one of `cuda` or `rocm` in murmur-kernels");

#[cfg(feature = "rocm")]
#[macro_use]
mod arch;
#[cfg(feature = "rocm")]
mod attention;
#[cfg(feature = "rocm")]
mod common;
#[cfg(feature = "rocm")]
mod conv;
#[cfg(feature = "rocm")]
mod elem;
#[cfg(feature = "rocm")]
mod gemm_w8a8;
#[cfg(feature = "rocm")]
mod rnn;
#[cfg(feature = "rocm")]
mod signal;

#[cfg(feature = "rocm")]
#[panic_handler]
fn panic(_: &core::panic::PanicInfo) -> ! {
    core::arch::amdgpu::endpgm()
}
