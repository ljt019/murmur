//! Internal compute runtime/BLAS backend seam (`cuda`, `rocm`, or `cpu`).

#[cfg(feature = "cuda")]
mod cuda;
#[cfg(feature = "cuda")]
mod cuda_blas;
#[cfg(feature = "cuda")]
pub use cuda::*;
#[cfg(feature = "cuda")]
pub use cuda_blas::BlasContext;

#[cfg(feature = "rocm")]
mod rocm;
#[cfg(feature = "rocm")]
pub use rocm::*;

#[cfg(feature = "cpu")]
mod cpu;
#[cfg(feature = "cpu")]
pub mod cpu_ops;
#[cfg(feature = "cpu")]
pub use cpu::*;
