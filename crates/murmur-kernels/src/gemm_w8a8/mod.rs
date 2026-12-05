//! W8A8 INT8 Tensor-Core GEMM with fused dequantization + optional bias + optional residual:
//!   y[m, n] = float(sum_k x_q[m, k] * w_q[n, k]) * sx[m] * sw[n] + bias[n] + res[m, n]
//!
//! - CUDA (`cuda`): Ampere/Ada/Blackwell `mma.sync m16n8k32` + `cp.async` + `ldmatrix`.
//! - ROCm (`rocm`): RDNA 3.5 `v_wmma_i32_16x16x16_iu8` + double-buffered XOR-swizzled LDS.

#[cfg(feature = "cuda")]
mod cuda;
#[cfg(feature = "cuda")]
#[allow(unused_imports)]
pub use cuda::*;

#[cfg(feature = "rocm")]
mod rocm;
#[cfg(feature = "rocm")]
#[allow(unused_imports)]
pub use rocm::*;
