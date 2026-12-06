//! CUDA cuBLAS GEMM adapter for FP32 and BF16 Tensor-Core matmuls.
//!
//! Computes row-major `C[M, N] = A[M, K] @ B[N, K]^T` by passing column-major
//! `C^T[N, M] = B^T[N, K]^T @ A^T[K, M]` (`transa = T, transb = N`) to cuBLAS.

use crate::gpu::{DeviceView, DeviceViewMut, Pod, Stream, bf16, check_gemm, dev_addr};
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
    pub fn new(_stream: &Stream) -> Result<Self> {
        super::cuda::bind_context()?;
        let handle = blas_r::create_handle().map_err(|e| anyhow!("cublasCreate: {e}"))?;
        // `CUBLAS_COMPUTE_32F` in `gemm_ex` uses exact IEEE FP32 (no implicit TF32).
        Ok(Self { handle })
    }

    fn bind_stream(&self, stream: &Stream) -> Result<()> {
        super::cuda::bind_context()?;
        unsafe {
            blas_r::set_stream(self.handle, stream.cu_stream() as blas::cudaStream_t)
                .map_err(|e| anyhow!("cublasSetStream: {e}"))
        }
    }

    fn gemm_nt_ex<T: Pod>(
        &self,
        stream: &Stream,
        a: DeviceView<'_, T>,
        b: DeviceView<'_, T>,
        c: DeviceViewMut<'_, f32>,
        m: usize,
        n: usize,
        k: usize,
        in_ty: blas::cudaDataType_t,
        algo: blas::cublasGemmAlgo_t,
        label: &str,
    ) -> Result<()> {
        if !check_gemm(label, a.len(), b.len(), c.len(), m, n, k)? {
            return Ok(());
        }
        self.bind_stream(stream)?;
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
                dev_addr(&b) as *const c_void,
                in_ty,
                k as i32,
                dev_addr(&a) as *const c_void,
                in_ty,
                k as i32,
                &beta as *const f32 as *const c_void,
                dev_addr(&c) as *mut c_void,
                blas::cudaDataType_t::CUDA_R_32F,
                n as i32,
                blas::cublasComputeType_t::CUBLAS_COMPUTE_32F,
                algo,
            )
            .map_err(|e| anyhow!("cublasGemmEx({label}) m={m} n={n} k={k}: {e}"))
        }
    }

    /// Row-major `C[m, n] = A[m, k] @ B[n, k]^T` (all FP32, exact IEEE accumulation).
    pub fn sgemm_nt(
        &self,
        stream: &Stream,
        a: DeviceView<'_, f32>,
        b: DeviceView<'_, f32>,
        c: DeviceViewMut<'_, f32>,
        m: usize,
        n: usize,
        k: usize,
    ) -> Result<()> {
        self.gemm_nt_ex(
            stream,
            a,
            b,
            c,
            m,
            n,
            k,
            blas::cudaDataType_t::CUDA_R_32F,
            blas::cublasGemmAlgo_t::CUBLAS_GEMM_DEFAULT,
            "sgemm_nt",
        )
    }

    /// Row-major `C[m, n] (f32) = A[m, k] (bf16) @ B[n, k]^T (bf16)` via Tensor Cores.
    pub fn gemm_bf16_nt_f32(
        &self,
        stream: &Stream,
        a: DeviceView<'_, bf16>,
        b: DeviceView<'_, bf16>,
        c: DeviceViewMut<'_, f32>,
        m: usize,
        n: usize,
        k: usize,
    ) -> Result<()> {
        self.gemm_nt_ex(
            stream,
            a,
            b,
            c,
            m,
            n,
            k,
            blas::cudaDataType_t::CUDA_R_16BF,
            blas::cublasGemmAlgo_t::CUBLAS_GEMM_DEFAULT_TENSOR_OP,
            "gemm_bf16",
        )
    }
}
