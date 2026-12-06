#![allow(clippy::too_many_arguments, clippy::missing_safety_doc)]
//! murmur's GPU host layer, backed by CUDA (`cudarc`) or ROCm (`rocm-rs`) behind `backend/`.

pub mod backend;
pub mod launch;
pub mod ops;

pub use backend::{
    BlasContext, DeviceBuf, DeviceView, DeviceViewMut, Pod, Stream, init_device, mem_info,
    new_stream,
};
pub use half::bf16;

use anyhow::{Result, bail};
use backend::RawDevicePtr;

#[derive(Debug, Clone)]
pub struct GpuInfo {
    pub arch: String,
    pub sm_count: i32,
}

/// Allocates `len` zeroed elements on `stream`.
pub fn alloc<T: Pod>(stream: &Stream, len: usize) -> Result<DeviceBuf<T>> {
    backend::alloc_zeros(stream, len)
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
    if data.len() > dst.len() {
        bail!(
            "host-to-device copy of {} elements into {}",
            data.len(),
            dst.len()
        );
    }
    if !data.is_empty() {
        backend::memcpy_htod(stream, data, &mut dst)?;
    }
    Ok(())
}

/// Copies the start of `src` into `dst` and synchronizes.
pub fn read<T: Pod>(stream: &Stream, src: DeviceView<'_, T>, dst: &mut [T]) -> Result<()> {
    if dst.len() > src.len() {
        bail!(
            "device-to-host copy of {} elements from {}",
            dst.len(),
            src.len()
        );
    }
    if !dst.is_empty() {
        backend::memcpy_dtoh(stream, &src, dst)?;
        stream.synchronize()?;
    }
    Ok(())
}

/// Downloads the first `len` elements of `src`.
pub fn download<T: Pod>(stream: &Stream, src: DeviceView<'_, T>, len: usize) -> Result<Vec<T>> {
    let mut v = vec![T::default(); len];
    read(stream, src, &mut v)?;
    Ok(v)
}

/// Stream-ordered device-to-device copy.
pub fn copy<T: Pod>(
    stream: &Stream,
    src: DeviceView<'_, T>,
    mut dst: DeviceViewMut<'_, T>,
) -> Result<()> {
    if src.len() > dst.len() {
        bail!("device copy of {} elements into {}", src.len(), dst.len());
    }
    if !src.is_empty() {
        backend::memcpy_dtod(stream, &src, &mut dst)?;
    }
    Ok(())
}

/// Ensures `buf` holds at least `len` elements (contents not preserved).
pub fn grow<T: Pod>(stream: &Stream, buf: &mut DeviceBuf<T>, len: usize) -> Result<()> {
    if len <= buf.len() {
        return Ok(());
    }
    *buf = backend::alloc_empty(stream)?;
    *buf = alloc(stream, len)?;
    Ok(())
}

/// Typed raw device pointer passed to kernel launchers.
#[repr(transparent)]
#[derive(Clone, Copy, Debug)]
pub(crate) struct DevPtr(pub(crate) u64);

impl DevPtr {
    pub(crate) const NULL: Self = Self(0);
}

pub(crate) fn dev_addr<T>(v: &impl RawDevicePtr<T>) -> u64 {
    v.raw_dev_addr()
}

pub(crate) fn dev_ptr<T>(v: &impl RawDevicePtr<T>) -> DevPtr {
    DevPtr(dev_addr(v))
}

pub(crate) fn dev_ptr_mut<T>(v: &mut impl RawDevicePtr<T>) -> DevPtr {
    DevPtr(v.raw_dev_addr())
}

pub(crate) fn opt_ptr<T>(v: &Option<impl RawDevicePtr<T>>) -> DevPtr {
    v.as_ref().map_or(DevPtr::NULL, dev_ptr)
}

pub(crate) fn check_len(what: &str, have: usize, need: usize) -> Result<()> {
    if have < need {
        bail!("{what}: device buffer has {have} elements, needs {need}");
    }
    Ok(())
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
    check_len(&format!("{label} A"), a_len, m * k)?;
    check_len(&format!("{label} B"), b_len, n * k)?;
    check_len(&format!("{label} C"), c_len, m * n)?;
    Ok(true)
}
