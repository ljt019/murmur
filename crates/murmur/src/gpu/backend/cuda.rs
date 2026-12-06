//! CUDA runtime & driver adapter (built on `cudarc`, dynamically loaded at run time).

use crate::gpu::GpuInfo;
use crate::gpu::launch::Launch;
use anyhow::{Result, anyhow, bail};
use cudarc::driver::{
    CudaContext, CudaFunction, CudaModule, CudaSlice, CudaStream, CudaView, CudaViewMut,
    DevicePtr as CudarcDevicePtr, DeviceRepr, DriverError, ValidAsZeroBits, result, sys,
};
use cudarc::nvrtc::Ptx;
use std::ffi::c_void;
use std::sync::{Arc, OnceLock};

pub type DeviceBuf<T> = CudaSlice<T>;
pub type DeviceView<'a, T> = CudaView<'a, T>;
pub type DeviceViewMut<'a, T> = CudaViewMut<'a, T>;
pub type Stream = Arc<CudaStream>;

pub trait Pod: DeviceRepr + ValidAsZeroBits + bytemuck::Pod + Default + 'static {}
impl<T: DeviceRepr + ValidAsZeroBits + bytemuck::Pod + Default + 'static> Pod for T {}

pub(crate) trait RawDevicePtr<T> {
    fn raw_dev_addr(&self) -> u64;
}

impl<T, P: CudarcDevicePtr<T>> RawDevicePtr<T> for P {
    fn raw_dev_addr(&self) -> u64 {
        self.device_ptr(self.stream()).0
    }
}

static CONTEXT: OnceLock<Arc<CudaContext>> = OnceLock::new();
static FATBIN: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/murmur_kernels.fatbin"));

pub(crate) fn raw_context() -> Result<&'static Arc<CudaContext>> {
    let ctx = CONTEXT
        .get()
        .ok_or_else(|| anyhow!("CUDA used before init_device"))?;
    ctx.bind_to_thread()?;
    Ok(ctx)
}

pub fn bind_context() -> Result<()> {
    raw_context().map(drop)
}

pub fn init_device(device_id: i32) -> Result<GpuInfo> {
    if CONTEXT.get().is_none() {
        let ctx = CudaContext::new(device_id as usize)?;
        // SAFETY: murmur orders all buffer uses on one stream itself (or synchronizes).
        unsafe { ctx.disable_event_tracking() };
        let _ = CONTEXT.set(ctx);
    }
    let ctx = CONTEXT.get().unwrap();
    if ctx.ordinal() != device_id as usize {
        bail!(
            "CUDA already initialised on device {}, cannot switch to {device_id}",
            ctx.ordinal()
        );
    }
    ctx.bind_to_thread()?;
    let (major, minor) = ctx.compute_capability()?;
    let arch_code = major * 10 + minor;
    let sms = ctx.attribute(sys::CUdevice_attribute::CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT)?;
    Ok(GpuInfo {
        arch: format!("sm_{arch_code}"),
        sm_count: sms,
    })
}

pub fn mem_info() -> Result<(usize, usize)> {
    let ctx = raw_context()?;
    unsafe {
        let mut pool = std::ptr::null_mut();
        sys::cuDeviceGetDefaultMemPool(&mut pool, ctx.cu_device()).result()?;
        result::mem_pool::trim_to(pool, 0)?;
    }
    Ok(result::mem_get_info()?)
}

pub fn new_stream() -> Result<Stream> {
    Ok(raw_context()?.new_stream()?)
}

pub fn alloc_zeros<T: Pod>(stream: &Stream, len: usize) -> Result<DeviceBuf<T>> {
    bind_context()?;
    Ok(stream.alloc_zeros::<T>(len)?)
}

pub fn memcpy_htod<T: Pod>(
    stream: &Stream,
    data: &[T],
    dst: &mut DeviceViewMut<'_, T>,
) -> Result<()> {
    Ok(stream.memcpy_htod(data, dst)?)
}

pub fn memcpy_dtoh<T: Pod>(stream: &Stream, src: &DeviceView<'_, T>, dst: &mut [T]) -> Result<()> {
    Ok(stream.memcpy_dtoh(&src.slice(..dst.len()), dst)?)
}

fn module() -> Result<&'static Arc<CudaModule>> {
    static MODULE: OnceLock<Arc<CudaModule>> = OnceLock::new();
    if let Some(m) = MODULE.get() {
        return Ok(m);
    }
    let m = raw_context()?.load_module(Ptx::from_binary(FATBIN.to_vec()))?;
    Ok(MODULE.get_or_init(|| m))
}

pub fn preload_module() -> Result<()> {
    module().map(drop)
}

pub(crate) struct Kernel {
    f: CudaFunction,
    name: &'static str,
}

impl Kernel {
    pub(crate) fn lookup(name: &'static str) -> Result<Self> {
        let f = module()?
            .load_function(name)
            .map_err(|e| anyhow!("kernel {name} not found in the embedded module: {e}"))?;
        Ok(Kernel { f, name })
    }

    pub(crate) unsafe fn launch(
        &self,
        launch: Launch,
        stream: &Stream,
        args: &mut [*mut c_void],
    ) -> Result<()> {
        bind_context()?;
        let (gx, gy) = launch.grid;
        let run = if launch.cooperative {
            result::launch_cooperative_kernel
        } else {
            result::launch_kernel
        };
        unsafe {
            run(
                self.f.cu_function(),
                (gx, gy, 1),
                (launch.block, 1, 1),
                launch.smem as u32,
                stream.cu_stream(),
                args,
            )
        }
        .map_err(|e: DriverError| anyhow!("launching {}: {e}", self.name))
    }
}
