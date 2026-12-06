//! Target-specific GPU primitives and kernel/shared-memory macros.
//!
//! Both CUDA (`cuda-oxide`, `nvptx64`) and ROCm (`rustc`, `amdgcn-amd-amdhsa`) expose the exact
//! same helper surface here so `attention`, `common`, `conv`, `elem`, `rnn`, and `signal` compile
//! unchanged for both targets.

#[cfg(feature = "cuda")]
pub mod cuda;
#[cfg(feature = "cuda")]
pub use cuda::*;

#[cfg(feature = "rocm")]
pub mod rocm;
#[cfg(feature = "rocm")]
pub use rocm::*;

/// Declares a GPU kernel entry point with portable syntax across CUDA (`#[cuda_device::kernel]`)
/// and ROCm (`#[unsafe(no_mangle)] pub unsafe extern "gpu-kernel" fn`).
#[cfg(feature = "cuda")]
macro_rules! gpu_kernel {
    (
        $(launch_bounds($threads:expr $(, $blocks:expr)?);)?
        pub unsafe fn $name:ident($($params:tt)*) $body:block
    ) => {
        #[::cuda_device::kernel]
        $(#[::cuda_device::launch_bounds($threads $(, $blocks)?)])?
        pub unsafe fn $name($($params)*) $body
    };
}

#[cfg(feature = "rocm")]
macro_rules! gpu_kernel {
    (
        $(launch_bounds($threads:expr $(, $blocks:expr)?);)?
        pub unsafe fn $name:ident($($params:tt)*) $body:block
    ) => {
        #[unsafe(no_mangle)]
        pub unsafe extern "gpu-kernel" fn $name($($params)*) $body
    };
}

/// Declares a single workgroup-shared memory buffer (16-byte aligned) and binds `$var` to `*mut $ty`.
///
/// - On CUDA: allocates `static mut SharedArray<$ty, $len, 16>`.
/// - On ROCm: uses launch-sized dynamic LDS and exports `__murmur_lds_<kernel>` so `build.rs`
///   adds the static LDS requirement to every host launch.
#[cfg(feature = "cuda")]
macro_rules! shared_mem {
    ($kernel:ident; $var:ident : [$ty:ty; $len:expr]) => {
        let $var: *mut $ty = {
            static mut BUF: ::cuda_device::SharedArray<$ty, { $len }, 16> =
                ::cuda_device::SharedArray::UNINIT;
            ::core::ptr::addr_of_mut!(BUF) as *mut $ty
        };
    };
}

#[cfg(feature = "rocm")]
macro_rules! shared_mem {
    ($kernel:ident; $var:ident : [$ty:ty; $len:expr]) => {
        #[used]
        #[unsafe(export_name = concat!("__murmur_lds_", stringify!($kernel)))]
        static __MURMUR_LDS_SYM: u32 = (::core::mem::size_of::<$ty>() * ($len)) as u32;
        let $var: *mut $ty = $crate::arch::dynamic_smem_u8() as *mut $ty;
    };
}
