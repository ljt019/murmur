//! W8A8 INT8 Tensor-Core GEMM with fused dequantization + optional bias + optional residual:
//!   y[m, n] = float(sum_k x_q[m, k] * w_q[n, k]) * sx[m] * sw[n] + bias[n] + res[m, n]
//!
//! - CUDA (`cuda`): Ampere/Ada/Blackwell `mma.sync m16n8k32` + `cp.async` + `ldmatrix`.
//! - ROCm (`rocm`): RDNA 3.5 `v_wmma_i32_16x16x16_iu8` + double-buffered XOR-swizzled LDS.

#[cfg(feature = "cuda")]
mod cuda;
#[cfg(feature = "rocm")]
mod rocm;

pub trait Tile {
    const BM: u32;
    const BN: u32;
    const WM: u32;
    const WN: u32;
    const BKS: u32 = 64;
    const WARPS_N: u32 = Self::BN / Self::WN;
    const THREADS: u32 = (Self::BM / Self::WM) * Self::WARPS_N * 32;
    const CHUNKS: u32 = Self::BKS / 16;
    const A_STAGE: u32 = Self::BM * Self::BKS;
    const B_STAGE: u32 = Self::BN * Self::BKS;
    const A_CHUNKS: u32 = Self::BM * Self::CHUNKS;
    const B_CHUNKS: u32 = Self::BN * Self::CHUNKS;
    const A_ITERS: u32 = Self::A_CHUNKS / Self::THREADS;
    const B_ITERS: u32 = Self::B_CHUNKS / Self::THREADS;
}

#[inline(always)]
pub fn swz(row: u32, chunk: u32) -> u32 {
    row * 64 + ((chunk ^ ((row >> 1) & 3)) << 4)
}
