#![allow(clippy::too_many_arguments, clippy::missing_safety_doc)]
//! murmur's compute backend layer: CUDA (`cudarc`), ROCm (`rocm-rs`), or pure-Rust CPU (`gemm` + `rayon`).

pub mod backend;
pub mod launch;
#[cfg(not(feature = "cpu"))]
pub mod ops;
#[cfg(feature = "cpu")]
pub use backend::cpu_ops as ops;

#[derive(Clone, Copy, Debug)]
pub struct Conv1dGeom {
    pub c_in: usize,
    pub kernel: usize,
    pub stride: usize,
    pub pad: usize,
    pub dil: usize,
}

impl Conv1dGeom {
    pub fn dense(c_in: usize) -> Self {
        Self {
            c_in,
            kernel: 1,
            stride: 1,
            pad: 0,
            dil: 1,
        }
    }

    pub fn is_pointwise(self) -> bool {
        self.kernel == 1 && self.stride == 1 && self.pad == 0
    }

    pub fn t_out(self, t_in: usize) -> usize {
        (t_in + 2 * self.pad - self.dil * (self.kernel - 1) - 1) / self.stride + 1
    }
}

pub use backend::{
    BlasContext, DeviceBuf, DeviceView, DeviceViewMut, Pod, Stream, alloc_zeros as alloc,
    init_device, mem_info, new_stream,
};
pub use half::bf16;

use anyhow::{Result, bail};
#[cfg(not(feature = "cpu"))]
use backend::RawDevicePtr;
use std::fmt::Display;

#[derive(Debug, Clone)]
pub struct GpuInfo {
    pub arch: String,
    pub sm_count: i32,
}

/// Uploads `data` to a new device buffer and synchronizes.
pub fn upload<T: Pod>(stream: &Stream, data: &[T]) -> Result<DeviceBuf<T>> {
    let mut buf = alloc(stream, data.len())?;
    if !data.is_empty() {
        backend::memcpy_htod(stream, data, &mut buf.as_view_mut())?;
        stream.synchronize()?;
    }
    Ok(buf)
}

/// Stream-ordered host-to-device copy into the start of `dst`.
pub fn write<T: Pod>(stream: &Stream, data: &[T], mut dst: DeviceViewMut<'_, T>) -> Result<()> {
    check_len("host-to-device copy", dst.len(), data.len())?;
    if !data.is_empty() {
        backend::memcpy_htod(stream, data, &mut dst)?;
    }
    Ok(())
}

/// Downloads `src` to host and synchronizes.
pub fn download<T: Pod>(stream: &Stream, src: DeviceView<'_, T>) -> Result<Vec<T>> {
    let mut dst = vec![T::default(); src.len()];
    if !dst.is_empty() {
        backend::memcpy_dtoh(stream, &src, &mut dst)?;
        stream.synchronize()?;
    }
    Ok(dst)
}

/// Typed raw device pointer passed to kernel launchers.
#[cfg(not(feature = "cpu"))]
#[repr(transparent)]
#[derive(Clone, Copy, Debug)]
pub(crate) struct DevPtr(pub(crate) u64);

#[cfg(not(feature = "cpu"))]
impl DevPtr {
    pub(crate) const NULL: Self = Self(0);
}

#[cfg(not(feature = "cpu"))]
pub(crate) fn dev_ptr<T>(v: &impl RawDevicePtr<T>) -> DevPtr {
    DevPtr(v.raw_dev_addr())
}

#[cfg(not(feature = "cpu"))]
pub(crate) fn dev_ptr_mut<T>(v: &mut impl RawDevicePtr<T>) -> DevPtr {
    DevPtr(v.raw_dev_addr())
}

#[cfg(not(feature = "cpu"))]
pub(crate) fn opt_ptr<T>(v: &Option<impl RawDevicePtr<T>>) -> DevPtr {
    v.as_ref().map_or(DevPtr::NULL, dev_ptr)
}

pub(crate) fn check_len(what: impl Display, have: usize, need: usize) -> Result<()> {
    if have < need {
        bail!("{what}: device buffer has {have} elements, needs {need}");
    }
    Ok(())
}

pub trait GemmInput: Pod {
    const IS_BF16: bool;
}
impl GemmInput for f32 {
    const IS_BF16: bool = false;
}
impl GemmInput for bf16 {
    const IS_BF16: bool = true;
}

pub(crate) fn check_gemm(
    label: &str,
    a_len: usize,
    b_len: usize,
    c_len: usize,
    m: usize,
    n: usize,
    k: usize,
) -> Result<bool> {
    if m == 0 || n == 0 || k == 0 {
        return Ok(false);
    }
    check_len(format_args!("{label} A"), a_len, m * k)?;
    check_len(format_args!("{label} B"), b_len, n * k)?;
    check_len(format_args!("{label} C"), c_len, m * n)?;
    Ok(true)
}
