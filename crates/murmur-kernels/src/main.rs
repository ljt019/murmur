//! murmur's GPU kernels, compiled to CUDA PTX by cuda-oxide (`cargo oxide build`).
//!
//! Shares all model-level kernels with `src/lib.rs` (ROCm AMDGCN); only `arch::cuda` and
//! `gemm_w8a8::cuda` are CUDA-specific.

#![allow(clippy::missing_safety_doc, clippy::too_many_arguments)]

#[macro_use]
mod arch;
mod attention;
mod common;
mod conv;
mod elem;
mod gemm_w8a8;
mod rnn;
mod signal;

fn main() {}
