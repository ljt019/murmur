//! ROCm HIP & rocBLAS backend adapter (built on `rocm-rs`).

use crate::gpu::launch::Dim3;
use crate::gpu::{GpuInfo, bf16, check_len, dev_addr};
use anyhow::{Result, anyhow, bail};
use rocm_rs::hip::{bindings as hip_raw, ffi as hip};
use rocm_rs::rocblas::ffi as rblas;
use std::ffi::{CStr, CString, c_void};
use std::marker::PhantomData;
use std::ops::{Bound, RangeBounds};
use std::sync::{Arc, OnceLock};

pub trait Pod: bytemuck::Pod + Default + 'static {}
impl<T: bytemuck::Pod + Default + 'static> Pod for T {}

pub(crate) trait RawDevicePtr<T> {
    fn raw_dev_addr(&self) -> u64;
}

fn hip_check(err: hip::hipError_t, what: &str) -> Result<()> {
    if err == hip::hipError_t_hipSuccess {
        return Ok(());
    }
    let msg = unsafe {
        let p = hip::hipGetErrorString(err);
        if p.is_null() {
            format!("hipError {err}")
        } else {
            CStr::from_ptr(p).to_string_lossy().into_owned()
        }
    };
    bail!("{what}: {msg} (code {err})");
}

fn rblas_check(st: rblas::rocblas_status, what: &str) -> Result<()> {
    if st == rblas::rocblas_status__rocblas_status_success {
        return Ok(());
    }
    let msg = unsafe {
        let p = rblas::rocblas_status_to_string(st);
        if p.is_null() {
            format!("rocblas_status {st}")
        } else {
            CStr::from_ptr(p).to_string_lossy().into_owned()
        }
    };
    bail!("{what}: {msg} (code {st})");
}

fn resolve_range(len: usize, bounds: impl RangeBounds<usize>) -> (usize, usize) {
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
        "GPU slice range {start}..{end} out of bounds for len {len}"
    );
    (start, end)
}

pub struct DeviceBuf<T> {
    ptr: *mut c_void,
    len: usize,
    _t: PhantomData<T>,
}

unsafe impl<T: Send> Send for DeviceBuf<T> {}
unsafe impl<T: Sync> Sync for DeviceBuf<T> {}

impl<T> Drop for DeviceBuf<T> {
    fn drop(&mut self) {
        if !self.ptr.is_null() {
            unsafe {
                let _ = hip::hipFree(self.ptr);
            }
        }
    }
}

impl<T> DeviceBuf<T> {
    pub fn len(&self) -> usize {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    pub fn num_bytes(&self) -> usize {
        self.len * size_of::<T>()
    }

    pub fn as_view(&self) -> DeviceView<'_, T> {
        DeviceView {
            ptr: self.ptr as u64,
            len: self.len,
            _t: PhantomData,
        }
    }

    pub fn as_view_mut(&mut self) -> DeviceViewMut<'_, T> {
        DeviceViewMut {
            ptr: self.ptr as u64,
            len: self.len,
            _t: PhantomData,
        }
    }

    pub fn slice(&self, bounds: impl RangeBounds<usize>) -> DeviceView<'_, T> {
        self.as_view().slice(bounds)
    }

    pub fn slice_mut(&mut self, bounds: impl RangeBounds<usize>) -> DeviceViewMut<'_, T> {
        let (start, end) = resolve_range(self.len, bounds);
        DeviceViewMut {
            ptr: (self.ptr as u64).wrapping_add((start * size_of::<T>()) as u64),
            len: end - start,
            _t: PhantomData,
        }
    }
}

impl<T> RawDevicePtr<T> for DeviceBuf<T> {
    fn raw_dev_addr(&self) -> u64 {
        self.ptr as u64
    }
}

pub struct DeviceView<'a, T> {
    ptr: u64,
    len: usize,
    _t: PhantomData<&'a [T]>,
}

impl<T> Copy for DeviceView<'_, T> {}
impl<T> Clone for DeviceView<'_, T> {
    fn clone(&self) -> Self {
        *self
    }
}

impl<'a, T> DeviceView<'a, T> {
    pub fn len(&self) -> usize {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    pub fn num_bytes(&self) -> usize {
        self.len * size_of::<T>()
    }

    pub fn as_view(&self) -> DeviceView<'a, T> {
        *self
    }

    pub fn slice(&self, bounds: impl RangeBounds<usize>) -> DeviceView<'a, T> {
        let (start, end) = resolve_range(self.len, bounds);
        DeviceView {
            ptr: self.ptr.wrapping_add((start * size_of::<T>()) as u64),
            len: end - start,
            _t: PhantomData,
        }
    }
}

impl<T> RawDevicePtr<T> for DeviceView<'_, T> {
    fn raw_dev_addr(&self) -> u64 {
        self.ptr
    }
}

pub struct DeviceViewMut<'a, T> {
    ptr: u64,
    len: usize,
    _t: PhantomData<&'a mut [T]>,
}

impl<'a, T> DeviceViewMut<'a, T> {
    pub fn len(&self) -> usize {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    pub fn num_bytes(&self) -> usize {
        self.len * size_of::<T>()
    }

    pub fn as_view(&self) -> DeviceView<'_, T> {
        DeviceView {
            ptr: self.ptr,
            len: self.len,
            _t: PhantomData,
        }
    }

    pub fn as_view_mut(&mut self) -> DeviceViewMut<'_, T> {
        DeviceViewMut {
            ptr: self.ptr,
            len: self.len,
            _t: PhantomData,
        }
    }

    pub fn slice(&self, bounds: impl RangeBounds<usize>) -> DeviceView<'_, T> {
        self.as_view().slice(bounds)
    }

    pub fn slice_mut(&mut self, bounds: impl RangeBounds<usize>) -> DeviceViewMut<'_, T> {
        let (start, end) = resolve_range(self.len, bounds);
        DeviceViewMut {
            ptr: self.ptr.wrapping_add((start * size_of::<T>()) as u64),
            len: end - start,
            _t: PhantomData,
        }
    }
}

impl<T> RawDevicePtr<T> for DeviceViewMut<'_, T> {
    fn raw_dev_addr(&self) -> u64 {
        self.ptr
    }
}

pub struct HipStream {
    raw: hip::hipStream_t,
}

unsafe impl Send for HipStream {}
unsafe impl Sync for HipStream {}

impl HipStream {
    pub fn synchronize(&self) -> Result<()> {
        bind_context()?;
        hip_check(
            unsafe { hip::hipStreamSynchronize(self.raw) },
            "hipStreamSynchronize",
        )
    }

    pub(crate) fn raw(&self) -> hip::hipStream_t {
        self.raw
    }
}

impl Drop for HipStream {
    fn drop(&mut self) {
        if !self.raw.is_null() {
            unsafe {
                let _ = hip::hipStreamDestroy(self.raw);
            }
        }
    }
}

pub type Stream = Arc<HipStream>;

static DEVICE_ID: OnceLock<i32> = OnceLock::new();
static HSACO: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/murmur_kernels.hsaco"));

pub fn bind_context() -> Result<()> {
    let &id = DEVICE_ID
        .get()
        .ok_or_else(|| anyhow!("ROCm HIP used before init_device"))?;
    hip_check(unsafe { hip::hipSetDevice(id) }, "hipSetDevice")
}

fn parse_gfx_arch(raw: &str) -> (String, i32) {
    let base = raw.split(':').next().unwrap_or(raw).trim();
    let code = base
        .strip_prefix("gfx")
        .and_then(|digits| digits.parse::<i32>().ok())
        .unwrap_or(0);
    (base.to_string(), code)
}

pub fn init_device(device_id: i32) -> Result<GpuInfo> {
    if let Some(&existing) = DEVICE_ID.get()
        && existing != device_id
    {
        bail!("ROCm HIP already initialised on device {existing}, cannot switch to {device_id}");
    }
    hip_check(unsafe { hip::hipSetDevice(device_id) }, "hipSetDevice")?;
    let _ = DEVICE_ID.set(device_id);

    let mut props: hip::hipDeviceProp_tR0600 = unsafe { std::mem::zeroed() };
    hip_check(
        unsafe { hip::hipGetDevicePropertiesR0600(&mut props, device_id) },
        "hipGetDeviceProperties",
    )?;
    let arch_raw = unsafe {
        CStr::from_ptr(props.gcnArchName.as_ptr())
            .to_string_lossy()
            .into_owned()
    };
    let (arch, arch_code) = parse_gfx_arch(&arch_raw);
    let (free, total) = mem_info()?;
    Ok(GpuInfo {
        device_id,
        arch,
        arch_code,
        sm_count: props.multiProcessorCount,
        free_bytes: free,
        total_bytes: total,
    })
}

pub fn mem_info() -> Result<(usize, usize)> {
    bind_context()?;
    let (mut free, mut total) = (0usize, 0usize);
    hip_check(
        unsafe { hip::hipMemGetInfo(&mut free, &mut total) },
        "hipMemGetInfo",
    )?;
    Ok((free, total))
}

pub fn new_stream() -> Result<Stream> {
    bind_context()?;
    let mut raw: hip::hipStream_t = std::ptr::null_mut();
    hip_check(unsafe { hip::hipStreamCreate(&mut raw) }, "hipStreamCreate")?;
    Ok(Arc::new(HipStream { raw }))
}

pub fn alloc_zeros<T: Pod>(stream: &Stream, len: usize) -> Result<DeviceBuf<T>> {
    bind_context()?;
    if len == 0 {
        return Ok(DeviceBuf {
            ptr: std::ptr::null_mut(),
            len: 0,
            _t: PhantomData,
        });
    }
    let bytes = len
        .checked_mul(size_of::<T>())
        .ok_or_else(|| anyhow!("alloc_zeros byte size overflow"))?;
    let mut ptr: *mut c_void = std::ptr::null_mut();
    hip_check(unsafe { hip::hipMalloc(&mut ptr, bytes) }, "hipMalloc")?;
    if let Err(e) = hip_check(
        unsafe { hip_raw::hipMemsetAsync(ptr, 0, bytes, stream.raw()) },
        "hipMemsetAsync",
    ) {
        unsafe {
            let _ = hip::hipFree(ptr);
        }
        return Err(e);
    }
    Ok(DeviceBuf {
        ptr,
        len,
        _t: PhantomData,
    })
}

pub fn alloc_empty<T: Pod>(_stream: &Stream) -> Result<DeviceBuf<T>> {
    Ok(DeviceBuf {
        ptr: std::ptr::null_mut(),
        len: 0,
        _t: PhantomData,
    })
}

pub fn memcpy_htod<T: Pod>(
    stream: &Stream,
    data: &[T],
    dst: &mut DeviceViewMut<'_, T>,
) -> Result<()> {
    bind_context()?;
    let bytes = std::mem::size_of_val(data);
    if bytes == 0 {
        return Ok(());
    }
    hip_check(
        unsafe {
            hip::hipMemcpyAsync(
                dst.ptr as *mut c_void,
                data.as_ptr() as *const c_void,
                bytes,
                hip::hipMemcpyKind_hipMemcpyHostToDevice,
                stream.raw(),
            )
        },
        "hipMemcpyAsync HtoD",
    )?;
    stream.synchronize()
}

pub fn memcpy_dtoh<T: Pod>(stream: &Stream, src: &DeviceView<'_, T>, dst: &mut [T]) -> Result<()> {
    bind_context()?;
    let bytes = std::mem::size_of_val(dst);
    if bytes == 0 {
        return Ok(());
    }
    hip_check(
        unsafe {
            hip::hipMemcpyAsync(
                dst.as_mut_ptr() as *mut c_void,
                src.ptr as *const c_void,
                bytes,
                hip::hipMemcpyKind_hipMemcpyDeviceToHost,
                stream.raw(),
            )
        },
        "hipMemcpyAsync DtoH",
    )
}

pub fn memcpy_dtod<T: Pod>(
    stream: &Stream,
    src: &DeviceView<'_, T>,
    dst: &mut DeviceViewMut<'_, T>,
) -> Result<()> {
    bind_context()?;
    let bytes = src.num_bytes();
    if bytes == 0 {
        return Ok(());
    }
    hip_check(
        unsafe {
            hip::hipMemcpyAsync(
                dst.ptr as *mut c_void,
                src.ptr as *const c_void,
                bytes,
                hip::hipMemcpyKind_hipMemcpyDeviceToDevice,
                stream.raw(),
            )
        },
        "hipMemcpyAsync DtoD",
    )
}

pub fn memset_zeros<T: Pod>(stream: &Stream, dst: &mut DeviceViewMut<'_, T>) -> Result<()> {
    bind_context()?;
    let bytes = dst.num_bytes();
    if bytes == 0 {
        return Ok(());
    }
    hip_check(
        unsafe { hip_raw::hipMemsetAsync(dst.ptr as *mut c_void, 0, bytes, stream.raw()) },
        "hipMemsetAsync",
    )
}

pub fn device_identity() -> Result<(String, i32)> {
    let &id = DEVICE_ID
        .get()
        .ok_or_else(|| anyhow!("ROCm HIP used before init_device"))?;
    let mut props: hip::hipDeviceProp_tR0600 = unsafe { std::mem::zeroed() };
    hip_check(
        unsafe { hip::hipGetDevicePropertiesR0600(&mut props, id) },
        "hipGetDeviceProperties",
    )?;
    let name = unsafe {
        CStr::from_ptr(props.name.as_ptr())
            .to_string_lossy()
            .into_owned()
    };
    let mut version = 0;
    hip_check(
        unsafe { hip::hipRuntimeGetVersion(&mut version) },
        "hipRuntimeGetVersion",
    )?;
    Ok((name, version))
}

struct HipModule(hip::hipModule_t);
unsafe impl Send for HipModule {}
unsafe impl Sync for HipModule {}

fn module() -> Result<&'static HipModule> {
    static MODULE: OnceLock<HipModule> = OnceLock::new();
    if let Some(m) = MODULE.get() {
        return Ok(m);
    }
    bind_context()?;
    let mut m: hip::hipModule_t = std::ptr::null_mut();
    hip_check(
        unsafe { hip::hipModuleLoadData(&mut m, HSACO.as_ptr() as *const c_void) },
        "hipModuleLoadData(murmur_kernels.hsaco)",
    )?;
    Ok(MODULE.get_or_init(|| HipModule(m)))
}

pub fn preload_module() -> Result<()> {
    let _ = module()?;
    Ok(())
}

pub(crate) struct Kernel {
    f: hip_raw::hipFunction_t,
    name: &'static str,
}

unsafe impl Send for Kernel {}
unsafe impl Sync for Kernel {}

impl Kernel {
    fn lookup(name: &'static str) -> Result<Self> {
        let cname = CString::new(name)?;
        let mut f: hip_raw::hipFunction_t = std::ptr::null_mut();
        hip_check(
            unsafe { hip::hipModuleGetFunction(&mut f, module()?.0, cname.as_ptr()) },
            &format!("hipModuleGetFunction({name})"),
        )?;
        Ok(Kernel { f, name })
    }

    pub(crate) fn cached(
        slot: &'static OnceLock<Kernel>,
        name: &'static str,
    ) -> Result<&'static Kernel> {
        if let Some(k) = slot.get() {
            return Ok(k);
        }
        let k = Kernel::lookup(name)?;
        Ok(slot.get_or_init(|| k))
    }

    pub(crate) unsafe fn launch(
        &self,
        grid: impl Into<Dim3>,
        block: impl Into<Dim3>,
        smem: usize,
        stream: &Stream,
        args: &mut [*mut c_void],
    ) -> Result<()> {
        bind_context()?;
        let (g, b) = (grid.into(), block.into());
        hip_check(
            unsafe {
                hip::hipModuleLaunchKernel(
                    self.f,
                    g.x,
                    g.y,
                    g.z,
                    b.x,
                    b.y,
                    b.z,
                    smem as u32,
                    stream.raw(),
                    args.as_mut_ptr(),
                    std::ptr::null_mut(),
                )
            },
            &format!("hipModuleLaunchKernel({})", self.name),
        )
    }
}

pub struct BlasContext {
    handle: rblas::rocblas_handle,
}

unsafe impl Send for BlasContext {}

impl Drop for BlasContext {
    fn drop(&mut self) {
        if !self.handle.is_null() {
            unsafe {
                let _ = rblas::rocblas_destroy_handle(self.handle);
            }
        }
    }
}

impl BlasContext {
    pub fn new(_stream: &Stream) -> Result<Self> {
        bind_context()?;
        let mut handle: rblas::rocblas_handle = std::ptr::null_mut();
        rblas_check(
            unsafe { rblas::rocblas_create_handle(&mut handle) },
            "rocblas_create_handle",
        )?;
        Ok(Self { handle })
    }

    fn bind_stream(&self, stream: &Stream) -> Result<()> {
        bind_context()?;
        rblas_check(
            unsafe { rblas::rocblas_set_stream(self.handle, stream.raw() as rblas::hipStream_t) },
            "rocblas_set_stream",
        )
    }

    pub fn sgemm_nt(
        &self,
        stream: &Stream,
        a: DeviceView<'_, f32>,
        b: DeviceView<'_, f32>,
        mut c: DeviceViewMut<'_, f32>,
        m: usize,
        n: usize,
        k: usize,
    ) -> Result<()> {
        if m == 0 || n == 0 || k == 0 {
            return Ok(());
        }
        check_len("sgemm_nt A", a.len(), m * k)?;
        check_len("sgemm_nt B", b.len(), n * k)?;
        check_len("sgemm_nt C", c.len(), m * n)?;
        self.bind_stream(stream)?;
        let alpha = 1.0f32;
        let beta = 0.0f32;
        rblas_check(
            unsafe {
                rblas::rocblas_sgemm(
                    self.handle,
                    rblas::rocblas_operation__rocblas_operation_transpose,
                    rblas::rocblas_operation__rocblas_operation_none,
                    n as rblas::rocblas_int,
                    m as rblas::rocblas_int,
                    k as rblas::rocblas_int,
                    &alpha,
                    dev_addr(&b) as *const f32,
                    k as rblas::rocblas_int,
                    dev_addr(&a) as *const f32,
                    k as rblas::rocblas_int,
                    &beta,
                    dev_addr(&c) as *mut f32,
                    n as rblas::rocblas_int,
                )
            },
            "rocblas_sgemm",
        )?;
        let _ = &mut c;
        Ok(())
    }

    pub fn gemm_bf16_nt_f32(
        &self,
        stream: &Stream,
        a: DeviceView<'_, bf16>,
        b: DeviceView<'_, bf16>,
        mut c: DeviceViewMut<'_, f32>,
        m: usize,
        n: usize,
        k: usize,
    ) -> Result<()> {
        if m == 0 || n == 0 || k == 0 {
            return Ok(());
        }
        check_len("gemm_bf16 A", a.len(), m * k)?;
        check_len("gemm_bf16 B", b.len(), n * k)?;
        check_len("gemm_bf16 C", c.len(), m * n)?;
        self.bind_stream(stream)?;
        let alpha = 1.0f32;
        let beta = 0.0f32;
        rblas_check(
            unsafe {
                rblas::rocblas_gemm_ex(
                    self.handle,
                    rblas::rocblas_operation__rocblas_operation_transpose,
                    rblas::rocblas_operation__rocblas_operation_none,
                    n as rblas::rocblas_int,
                    m as rblas::rocblas_int,
                    k as rblas::rocblas_int,
                    &alpha as *const f32 as *const c_void,
                    dev_addr(&b) as *const c_void,
                    rblas::rocblas_datatype__rocblas_datatype_bf16_r,
                    k as rblas::rocblas_int,
                    dev_addr(&a) as *const c_void,
                    rblas::rocblas_datatype__rocblas_datatype_bf16_r,
                    k as rblas::rocblas_int,
                    &beta as *const f32 as *const c_void,
                    dev_addr(&c) as *const c_void,
                    rblas::rocblas_datatype__rocblas_datatype_f32_r,
                    n as rblas::rocblas_int,
                    dev_addr(&c) as *mut c_void,
                    rblas::rocblas_datatype__rocblas_datatype_f32_r,
                    n as rblas::rocblas_int,
                    rblas::rocblas_datatype__rocblas_datatype_f32_r,
                    rblas::rocblas_gemm_algo__rocblas_gemm_algo_standard,
                    0,
                    0,
                )
            },
            "rocblas_gemm_ex(bf16)",
        )?;
        let _ = &mut c;
        Ok(())
    }
}
