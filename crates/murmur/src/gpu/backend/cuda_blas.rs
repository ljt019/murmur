//! CUDA cuBLAS GEMM adapter for FP32 and BF16 Tensor-Core matmuls.
//!
//! Computes row-major `C[M, N] = A[M, K] @ B[N, K]^T` by passing column-major
//! `C^T[N, M] = B^T[N, K]^T @ A^T[K, M]` (`transa = T, transb = N`) to cuBLAS.

use crate::gpu::{DeviceView, DeviceViewMut, GemmInput, Stream, check_gemm, dev_ptr};
use anyhow::{Result, anyhow};
use cudarc::cublas::{result as blas_r, sys as blas};
use std::ffi::c_void;

pub struct BlasContext {
    handle: blas::cublasHandle_t,
}

// SAFETY: BlasContext is owned by the single-threaded engine or guarded by Mutex.
unsafe impl Send for BlasContext {}

impl Drop for BlasContext {
    fn drop(&mut self) {
        unsafe {
            let _ = blas_r::destroy_handle(self.handle);
        }
    }
}

impl BlasContext {
    pub fn new(stream: &Stream) -> Result<Self> {
        super::cuda::bind_context()?;
        let handle = blas_r::create_handle().map_err(|e| anyhow!("cublasCreate: {e}"))?;
        let ctx = Self { handle };
        unsafe {
            blas_r::set_stream(ctx.handle, stream.cu_stream() as blas::cudaStream_t)
                .map_err(|e| anyhow!("cublasSetStream: {e}"))?;
        }
        // `CUBLAS_COMPUTE_32F` in `gemm_ex` uses exact IEEE FP32 (no implicit TF32).
        Ok(ctx)
    }

    /// Row-major `C[m, n] (f32) = A[m, k] (T) @ B[n, k]^T (T)` for `T = f32` (exact IEEE) or `bf16` (Tensor Cores).
    pub fn gemm_nt<T: GemmInput>(
        &self,
        a: DeviceView<'_, T>,
        b: DeviceView<'_, T>,
        c: DeviceViewMut<'_, f32>,
        m: usize,
        n: usize,
        k: usize,
    ) -> Result<()> {
        let (in_ty, algo, label) = if T::IS_BF16 {
            (
                blas::cudaDataType_t::CUDA_R_16BF,
                blas::cublasGemmAlgo_t::CUBLAS_GEMM_DEFAULT_TENSOR_OP,
                "gemm_bf16",
            )
        } else {
            (
                blas::cudaDataType_t::CUDA_R_32F,
                blas::cublasGemmAlgo_t::CUBLAS_GEMM_DEFAULT,
                "sgemm_nt",
            )
        };
        if !check_gemm(label, a.len(), b.len(), c.len(), m, n, k)? {
            return Ok(());
        }
        super::cuda::bind_context()?;
        let (alpha, beta) = (1.0f32, 0.0f32);
        unsafe {
            blas_r::gemm_ex(
                self.handle,
                blas::cublasOperation_t::CUBLAS_OP_T,
                blas::cublasOperation_t::CUBLAS_OP_N,
                n as i32,
                m as i32,
                k as i32,
                &alpha as *const f32 as *const c_void,
                dev_ptr(&b).0 as *const c_void,
                in_ty,
                k as i32,
                dev_ptr(&a).0 as *const c_void,
                in_ty,
                k as i32,
                &beta as *const f32 as *const c_void,
                dev_ptr(&c).0 as *mut c_void,
                blas::cudaDataType_t::CUDA_R_32F,
                n as i32,
                blas::cublasComputeType_t::CUBLAS_COMPUTE_32F,
                algo,
            )
            .map_err(|e| anyhow!("cublasGemmEx({label}) m={m} n={n} k={k}: {e}"))
        }
    }
}
