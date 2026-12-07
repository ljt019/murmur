//! Pure-Rust CPU runtime & BLAS backend (`gemm` + `rayon`, zero C/FFI).

use crate::gpu::{GemmInput, GpuInfo, bf16, check_gemm};
use anyhow::Result;
use gemm::Parallelism;
use std::ops::{Bound, RangeBounds};
use std::sync::OnceLock;
use std::sync::atomic::{AtomicUsize, Ordering};

pub trait Pod: bytemuck::Pod + Default + Copy + Send + Sync + 'static {}
impl<T: bytemuck::Pod + Default + Copy + Send + Sync + 'static> Pod for T {}

static ALLOCATED_BYTES: AtomicUsize = AtomicUsize::new(0);

fn total_ram_bytes() -> usize {
    static TOTAL: OnceLock<usize> = OnceLock::new();
    *TOTAL.get_or_init(|| {
        std::fs::read_to_string("/proc/meminfo")
            .ok()
            .and_then(|s| {
                s.lines().find_map(|l| {
                    let kb = l.strip_prefix("MemTotal:")?.split_whitespace().next()?;
                    kb.parse::<usize>().ok().map(|v| v.saturating_mul(1024))
                })
            })
            .unwrap_or(16 << 30)
    })
}

fn slice_bounds(len: usize, bounds: impl RangeBounds<usize>) -> (usize, usize) {
    let start = match bounds.start_bound() {
        Bound::Included(&s) => s,
        Bound::Excluded(&s) => s + 1,
        Bound::Unbounded => 0,
    };
    let end = match bounds.end_bound() {
        Bound::Included(&e) => e + 1,
        Bound::Excluded(&e) => e,
        Bound::Unbounded => len,
    };
    assert!(
        start <= end && end <= len,
        "CPU slice range {start}..{end} out of bounds for len {len}"
    );
    (start, end)
}

pub struct DeviceBuf<T> {
    data: Vec<T>,
    bytes: usize,
}

impl<T> Drop for DeviceBuf<T> {
    fn drop(&mut self) {
        ALLOCATED_BYTES.fetch_sub(self.bytes, Ordering::Relaxed);
    }
}

impl<T> DeviceBuf<T> {
    pub fn len(&self) -> usize {
        self.data.len()
    }

    pub fn as_view(&self) -> DeviceView<'_, T> {
        DeviceView(&self.data)
    }

    pub fn as_view_mut(&mut self) -> DeviceViewMut<'_, T> {
        DeviceViewMut(&mut self.data)
    }

    pub fn slice(&self, bounds: impl RangeBounds<usize>) -> DeviceView<'_, T> {
        self.as_view().slice(bounds)
    }

    pub fn slice_mut(&mut self, bounds: impl RangeBounds<usize>) -> DeviceViewMut<'_, T> {
        let (s, e) = slice_bounds(self.data.len(), bounds);
        DeviceViewMut(&mut self.data[s..e])
    }
}

pub struct DeviceView<'a, T>(&'a [T]);

impl<'a, T> DeviceView<'a, T> {
    pub fn len(&self) -> usize {
        self.0.len()
    }

    pub fn slice(&self, bounds: impl RangeBounds<usize>) -> DeviceView<'a, T> {
        let (s, e) = slice_bounds(self.0.len(), bounds);
        DeviceView(&self.0[s..e])
    }

    pub(crate) fn as_slice(&self) -> &'a [T] {
        self.0
    }
}

pub struct DeviceViewMut<'a, T>(&'a mut [T]);

impl<'a, T> DeviceViewMut<'a, T> {
    pub fn len(&self) -> usize {
        self.0.len()
    }

    pub fn slice_mut(&mut self, bounds: impl RangeBounds<usize>) -> DeviceViewMut<'_, T> {
        let (s, e) = slice_bounds(self.0.len(), bounds);
        DeviceViewMut(&mut self.0[s..e])
    }

    pub(crate) fn as_slice(&self) -> &[T] {
        self.0
    }

    pub(crate) fn as_mut_slice(&mut self) -> &mut [T] {
        self.0
    }
}

#[derive(Clone, Default)]
pub struct Stream;

impl Stream {
    pub fn synchronize(&self) -> Result<()> {
        Ok(())
    }
}

pub fn init_device(_device_id: i32) -> Result<GpuInfo> {
    Ok(GpuInfo {
        arch: format!("cpu-{}", std::env::consts::ARCH),
        sm_count: rayon::current_num_threads() as i32,
    })
}

pub fn mem_info() -> Result<(usize, usize)> {
    let total = total_ram_bytes();
    let used = ALLOCATED_BYTES.load(Ordering::Relaxed);
    Ok((total.saturating_sub(used), total))
}

pub fn new_stream() -> Result<Stream> {
    Ok(Stream)
}

pub fn preload_module() -> Result<()> {
    Ok(())
}

pub fn alloc_zeros<T: Pod>(_stream: &Stream, len: usize) -> Result<DeviceBuf<T>> {
    let bytes = len.saturating_mul(size_of::<T>());
    let data = vec![T::default(); len];
    ALLOCATED_BYTES.fetch_add(bytes, Ordering::Relaxed);
    Ok(DeviceBuf { data, bytes })
}

pub fn memcpy_htod<T: Pod>(
    _stream: &Stream,
    data: &[T],
    dst: &mut DeviceViewMut<'_, T>,
) -> Result<()> {
    dst.as_mut_slice()[..data.len()].copy_from_slice(data);
    Ok(())
}

pub fn memcpy_dtoh<T: Pod>(_stream: &Stream, src: &DeviceView<'_, T>, dst: &mut [T]) -> Result<()> {
    dst.copy_from_slice(&src.as_slice()[..dst.len()]);
    Ok(())
}

pub(crate) fn sgemm_nt(a: &[f32], b: &[f32], c: &mut [f32], m: usize, n: usize, k: usize) {
    let par = if m * n * k >= 65_536 {
        Parallelism::Rayon(0)
    } else {
        Parallelism::None
    };
    // Row-major C[m, n] = A[m, k] @ B[n, k]^T (rhs = B^T has cs = k, rs = 1).
    unsafe {
        gemm::gemm(
            m,
            n,
            k,
            c.as_mut_ptr(),
            1,
            n as isize,
            false,
            a.as_ptr(),
            1,
            k as isize,
            b.as_ptr(),
            k as isize,
            1,
            0.0f32,
            1.0f32,
            false,
            false,
            false,
            par,
        );
    }
}

pub struct BlasContext;

impl BlasContext {
    pub fn new(_stream: &Stream) -> Result<Self> {
        Ok(Self)
    }

    /// Row-major `C[m, n] (f32) = A[m, k] (T) @ B[n, k]^T (T)` for `T = f32` or `bf16`.
    pub fn gemm_nt<T: GemmInput>(
        &self,
        a: DeviceView<'_, T>,
        b: DeviceView<'_, T>,
        mut c: DeviceViewMut<'_, f32>,
        m: usize,
        n: usize,
        k: usize,
    ) -> Result<()> {
        let label = if T::IS_BF16 { "gemm_bf16" } else { "sgemm_nt" };
        if !check_gemm(label, a.len(), b.len(), c.len(), m, n, k)? {
            return Ok(());
        }
        if T::IS_BF16 {
            let a_bf: &[bf16] = bytemuck::cast_slice(&a.as_slice()[..m * k]);
            let b_bf: &[bf16] = bytemuck::cast_slice(&b.as_slice()[..n * k]);
            let a_f32: Vec<f32> = a_bf.iter().map(|v| v.to_f32()).collect();
            let b_f32: Vec<f32> = b_bf.iter().map(|v| v.to_f32()).collect();
            sgemm_nt(&a_f32, &b_f32, &mut c.as_mut_slice()[..m * n], m, n, k);
        } else {
            let a_f32: &[f32] = bytemuck::cast_slice(&a.as_slice()[..m * k]);
            let b_f32: &[f32] = bytemuck::cast_slice(&b.as_slice()[..n * k]);
            sgemm_nt(a_f32, b_f32, &mut c.as_mut_slice()[..m * n], m, n, k);
        }
        Ok(())
    }
}
