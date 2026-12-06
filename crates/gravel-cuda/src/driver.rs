use std::ffi::{c_char, c_int, c_uint, c_void, CString};
use std::ptr;
use std::sync::Arc;

use gravel_core::{GpuProfile, GravelError, Result};
use libloading::{Library, Symbol};

use crate::ptx::GRAVEL_KERNELS_PTX;

pub type CuResult = c_int;
pub type CuDevice = c_int;
pub type CuContext = *mut c_void;
pub type CuDevicePtr = u64;
pub type CuStream = *mut c_void;
pub type CuEvent = *mut c_void;
pub type CuModule = *mut c_void;
pub type CuFunction = *mut c_void;

const CUDA_SUCCESS: CuResult = 0;

// CUdevice_attribute enum constants
const CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT: c_int = 16;
const CU_DEVICE_ATTRIBUTE_MEMORY_CLOCK_RATE: c_int = 36;
const CU_DEVICE_ATTRIBUTE_GLOBAL_MEMORY_BUS_WIDTH: c_int = 37;
const CU_DEVICE_ATTRIBUTE_L2_CACHE_SIZE: c_int = 38;
const CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR: c_int = 75;
const CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR: c_int = 76;

const CU_STREAM_NON_BLOCKING: c_uint = 1;
const CU_MEMHOSTALLOC_PORTABLE: c_uint = 1;
const CU_MEMHOSTALLOC_WRITECOMBINED: c_uint = 4;

fn cu_check(res: CuResult, op: &str) -> Result<()> {
    if res == CUDA_SUCCESS {
        Ok(())
    } else {
        Err(GravelError::Cuda {
            code: res,
            message: format!("{op} failed with CUresult={res}"),
        })
    }
}

/// Dynamically loaded NVIDIA CUDA Driver API (`nvcuda.dll` / `libcuda.so.1`).
/// Zero compile-time CUDA Toolkit dependency — works on any Blackwell/Ada/Hopper system
/// with the standard NVIDIA display or datacenter driver installed.
pub struct CudaDriver {
    _lib: Library,
    cu_init: unsafe extern "C" fn(c_uint) -> CuResult,
    cu_driver_get_version: unsafe extern "C" fn(*mut c_int) -> CuResult,
    cu_device_get_count: unsafe extern "C" fn(*mut c_int) -> CuResult,
    cu_device_get: unsafe extern "C" fn(*mut CuDevice, c_int) -> CuResult,
    cu_device_get_name: unsafe extern "C" fn(*mut c_char, c_int, CuDevice) -> CuResult,
    cu_device_total_mem: unsafe extern "C" fn(*mut usize, CuDevice) -> CuResult,
    cu_device_get_attribute: unsafe extern "C" fn(*mut c_int, c_int, CuDevice) -> CuResult,
    cu_ctx_create: unsafe extern "C" fn(*mut CuContext, c_uint, CuDevice) -> CuResult,
    cu_ctx_set_current: unsafe extern "C" fn(CuContext) -> CuResult,
    cu_ctx_destroy: unsafe extern "C" fn(CuContext) -> CuResult,
    cu_ctx_synchronize: unsafe extern "C" fn() -> CuResult,
    cu_mem_get_info: unsafe extern "C" fn(*mut usize, *mut usize) -> CuResult,
    cu_mem_alloc: unsafe extern "C" fn(*mut CuDevicePtr, usize) -> CuResult,
    cu_mem_free: unsafe extern "C" fn(CuDevicePtr) -> CuResult,
    cu_mem_host_alloc: unsafe extern "C" fn(*mut *mut c_void, usize, c_uint) -> CuResult,
    cu_mem_free_host: unsafe extern "C" fn(*mut c_void) -> CuResult,
    cu_memcpy_h_to_d: unsafe extern "C" fn(CuDevicePtr, *const c_void, usize) -> CuResult,
    cu_memcpy_d_to_h: unsafe extern "C" fn(*mut c_void, CuDevicePtr, usize) -> CuResult,
    cu_memcpy_h_to_d_async:
        unsafe extern "C" fn(CuDevicePtr, *const c_void, usize, CuStream) -> CuResult,
    #[allow(dead_code)]
    cu_memcpy_d_to_h_async:
        unsafe extern "C" fn(*mut c_void, CuDevicePtr, usize, CuStream) -> CuResult,
    cu_stream_create: unsafe extern "C" fn(*mut CuStream, c_uint) -> CuResult,
    cu_stream_destroy: unsafe extern "C" fn(CuStream) -> CuResult,
    cu_stream_synchronize: unsafe extern "C" fn(CuStream) -> CuResult,
    cu_event_create: unsafe extern "C" fn(*mut CuEvent, c_uint) -> CuResult,
    cu_event_destroy: unsafe extern "C" fn(CuEvent) -> CuResult,
    cu_event_record: unsafe extern "C" fn(CuEvent, CuStream) -> CuResult,
    cu_event_synchronize: unsafe extern "C" fn(CuEvent) -> CuResult,
    cu_event_elapsed_time: unsafe extern "C" fn(*mut f32, CuEvent, CuEvent) -> CuResult,
    cu_module_load_data_ex: unsafe extern "C" fn(
        *mut CuModule,
        *const c_void,
        c_uint,
        *mut c_int,
        *mut *mut c_void,
    ) -> CuResult,
    cu_module_unload: unsafe extern "C" fn(CuModule) -> CuResult,
    cu_module_get_function:
        unsafe extern "C" fn(*mut CuFunction, CuModule, *const c_char) -> CuResult,
    cu_launch_kernel: unsafe extern "C" fn(
        CuFunction,
        c_uint,
        c_uint,
        c_uint,
        c_uint,
        c_uint,
        c_uint,
        c_uint,
        CuStream,
        *mut *mut c_void,
        *mut *mut c_void,
    ) -> CuResult,
}

unsafe impl Send for CudaDriver {}
unsafe impl Sync for CudaDriver {}

impl CudaDriver {
    pub fn load() -> Result<Arc<Self>> {
        let lib_names: &[&str] = if cfg!(windows) {
            &["nvcuda.dll"]
        } else {
            &["libcuda.so.1", "libcuda.so"]
        };

        let mut last_err = String::new();
        let mut loaded = None;
        for name in lib_names {
            match unsafe { Library::new(name) } {
                Ok(l) => {
                    loaded = Some(l);
                    break;
                }
                Err(e) => last_err = format!("{name}: {e}"),
            }
        }
        let lib = loaded.ok_or_else(|| {
            GravelError::CudaUnavailable(format!("failed to load NVIDIA driver: {last_err}"))
        })?;

        unsafe {
            macro_rules! sym {
                ($name:literal, $ty:ty) => {{
                    let s: Symbol<$ty> = lib.get($name).map_err(|e| {
                        GravelError::CudaUnavailable(format!(
                            "missing CUDA symbol {}: {e}",
                            String::from_utf8_lossy($name)
                        ))
                    })?;
                    *s
                }};
            }

            let drv = Self {
                cu_init: sym!(b"cuInit\0", unsafe extern "C" fn(c_uint) -> CuResult),
                cu_driver_get_version: sym!(b"cuDriverGetVersion\0", unsafe extern "C" fn(*mut c_int) -> CuResult),
                cu_device_get_count: sym!(b"cuDeviceGetCount\0", unsafe extern "C" fn(*mut c_int) -> CuResult),
                cu_device_get: sym!(b"cuDeviceGet\0", unsafe extern "C" fn(*mut CuDevice, c_int) -> CuResult),
                cu_device_get_name: sym!(b"cuDeviceGetName\0", unsafe extern "C" fn(*mut c_char, c_int, CuDevice) -> CuResult),
                cu_device_total_mem: sym!(b"cuDeviceTotalMem_v2\0", unsafe extern "C" fn(*mut usize, CuDevice) -> CuResult),
                cu_device_get_attribute: sym!(b"cuDeviceGetAttribute\0", unsafe extern "C" fn(*mut c_int, c_int, CuDevice) -> CuResult),
                cu_ctx_create: sym!(b"cuCtxCreate_v2\0", unsafe extern "C" fn(*mut CuContext, c_uint, CuDevice) -> CuResult),
                cu_ctx_set_current: sym!(b"cuCtxSetCurrent\0", unsafe extern "C" fn(CuContext) -> CuResult),
                cu_ctx_destroy: sym!(b"cuCtxDestroy_v2\0", unsafe extern "C" fn(CuContext) -> CuResult),
                cu_ctx_synchronize: sym!(b"cuCtxSynchronize\0", unsafe extern "C" fn() -> CuResult),
                cu_mem_get_info: sym!(b"cuMemGetInfo_v2\0", unsafe extern "C" fn(*mut usize, *mut usize) -> CuResult),
                cu_mem_alloc: sym!(b"cuMemAlloc_v2\0", unsafe extern "C" fn(*mut CuDevicePtr, usize) -> CuResult),
                cu_mem_free: sym!(b"cuMemFree_v2\0", unsafe extern "C" fn(CuDevicePtr) -> CuResult),
                cu_mem_host_alloc: sym!(b"cuMemHostAlloc\0", unsafe extern "C" fn(*mut *mut c_void, usize, c_uint) -> CuResult),
                cu_mem_free_host: sym!(b"cuMemFreeHost\0", unsafe extern "C" fn(*mut c_void) -> CuResult),
                cu_memcpy_h_to_d: sym!(b"cuMemcpyHtoD_v2\0", unsafe extern "C" fn(CuDevicePtr, *const c_void, usize) -> CuResult),
                cu_memcpy_d_to_h: sym!(b"cuMemcpyDtoH_v2\0", unsafe extern "C" fn(*mut c_void, CuDevicePtr, usize) -> CuResult),
                cu_memcpy_h_to_d_async: sym!(b"cuMemcpyHtoDAsync_v2\0", unsafe extern "C" fn(CuDevicePtr, *const c_void, usize, CuStream) -> CuResult),
                cu_memcpy_d_to_h_async: sym!(b"cuMemcpyDtoHAsync_v2\0", unsafe extern "C" fn(*mut c_void, CuDevicePtr, usize, CuStream) -> CuResult),
                cu_stream_create: sym!(b"cuStreamCreate\0", unsafe extern "C" fn(*mut CuStream, c_uint) -> CuResult),
                cu_stream_destroy: sym!(b"cuStreamDestroy_v2\0", unsafe extern "C" fn(CuStream) -> CuResult),
                cu_stream_synchronize: sym!(b"cuStreamSynchronize\0", unsafe extern "C" fn(CuStream) -> CuResult),
                cu_event_create: sym!(b"cuEventCreate\0", unsafe extern "C" fn(*mut CuEvent, c_uint) -> CuResult),
                cu_event_destroy: sym!(b"cuEventDestroy_v2\0", unsafe extern "C" fn(CuEvent) -> CuResult),
                cu_event_record: sym!(b"cuEventRecord\0", unsafe extern "C" fn(CuEvent, CuStream) -> CuResult),
                cu_event_synchronize: sym!(b"cuEventSynchronize\0", unsafe extern "C" fn(CuEvent) -> CuResult),
                cu_event_elapsed_time: sym!(b"cuEventElapsedTime\0", unsafe extern "C" fn(*mut f32, CuEvent, CuEvent) -> CuResult),
                cu_module_load_data_ex: sym!(
                    b"cuModuleLoadDataEx\0",
                    unsafe extern "C" fn(*mut CuModule, *const c_void, c_uint, *mut c_int, *mut *mut c_void) -> CuResult
                ),
                cu_module_unload: sym!(b"cuModuleUnload\0", unsafe extern "C" fn(CuModule) -> CuResult),
                cu_module_get_function: sym!(b"cuModuleGetFunction\0", unsafe extern "C" fn(*mut CuFunction, CuModule, *const c_char) -> CuResult),
                cu_launch_kernel: sym!(
                    b"cuLaunchKernel\0",
                    unsafe extern "C" fn(
                        CuFunction, c_uint, c_uint, c_uint, c_uint, c_uint, c_uint, c_uint,
                        CuStream, *mut *mut c_void, *mut *mut c_void
                    ) -> CuResult
                ),
                _lib: lib,
            };

            cu_check((drv.cu_init)(0), "cuInit")?;
            Ok(Arc::new(drv))
        }
    }

    pub fn driver_version(&self) -> Result<(i32, i32)> {
        let mut ver: c_int = 0;
        cu_check(unsafe { (self.cu_driver_get_version)(&mut ver) }, "cuDriverGetVersion")?;
        Ok((ver / 1000, (ver % 1000) / 10))
    }

    pub fn device_count(&self) -> Result<i32> {
        let mut n: c_int = 0;
        cu_check(unsafe { (self.cu_device_get_count)(&mut n) }, "cuDeviceGetCount")?;
        Ok(n)
    }

    pub fn probe_device(&self, ordinal: i32) -> Result<GpuProfile> {
        let mut dev: CuDevice = 0;
        cu_check(unsafe { (self.cu_device_get)(&mut dev, ordinal) }, "cuDeviceGet")?;

        let mut name_buf = [0u8; 256];
        cu_check(
            unsafe { (self.cu_device_get_name)(name_buf.as_mut_ptr() as *mut c_char, 256, dev) },
            "cuDeviceGetName",
        )?;
        let nul = name_buf.iter().position(|&b| b == 0).unwrap_or(name_buf.len());
        let name = String::from_utf8_lossy(&name_buf[..nul]).trim().to_string();

        let mut total_mem: usize = 0;
        cu_check(unsafe { (self.cu_device_total_mem)(&mut total_mem, dev) }, "cuDeviceTotalMem")?;

        let attr = |a: c_int| -> i32 {
            let mut v: c_int = 0;
            let _ = unsafe { (self.cu_device_get_attribute)(&mut v, a, dev) };
            v
        };

        let major = attr(CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR);
        let minor = attr(CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR);
        let sm_count = attr(CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT);
        let bus_width = attr(CU_DEVICE_ATTRIBUTE_GLOBAL_MEMORY_BUS_WIDTH);
        let mem_clock_khz = attr(CU_DEVICE_ATTRIBUTE_MEMORY_CLOCK_RATE);
        let l2 = attr(CU_DEVICE_ATTRIBUTE_L2_CACHE_SIZE).max(0) as u64;
        let is_blackwell = major >= 10;

        let mem_bw = GpuProfile::estimate_bandwidth_gbps(&name, bus_width, mem_clock_khz);

        Ok(GpuProfile {
            name,
            compute_major: major,
            compute_minor: minor,
            vram_bytes: total_mem as u64,
            free_vram_bytes: (total_mem as u64).saturating_sub(1024 * 1024 * 1024),
            sm_count,
            l2_cache_bytes: l2,
            mem_bandwidth_gbps: mem_bw,
            pcie_h2d_gbps: if is_blackwell { 28.0 } else { 22.0 },
            native_nvfp4: major >= 10,
            native_fp8: major >= 9 || (major == 8 && minor >= 9),
            is_blackwell,
        })
    }
}

/// Reference-counted CUDA context handle ensuring `cuCtxDestroy` runs ONLY after all
/// `DeviceBuffer`s, `PinnedHostBuffer`s, streams, and modules referencing this context are dropped.
struct CudaContextHandle {
    drv: Arc<CudaDriver>,
    ctx: CuContext,
}

unsafe impl Send for CudaContextHandle {}
unsafe impl Sync for CudaContextHandle {}

impl CudaContextHandle {
    #[inline]
    fn bind(&self) -> Result<()> {
        cu_check(
            unsafe { (self.drv.cu_ctx_set_current)(self.ctx) },
            "cuCtxSetCurrent",
        )
    }
}

impl Drop for CudaContextHandle {
    fn drop(&mut self) {
        if !self.ctx.is_null() {
            unsafe {
                let _ = (self.drv.cu_ctx_destroy)(self.ctx);
            }
        }
    }
}

/// Active Blackwell CUDA execution engine owning a device context, dual async streams
/// (`compute_stream` + `dma_stream`), and JIT-compiled Gravel PTX kernels.
pub struct BlackwellRuntime {
    drv: Arc<CudaDriver>,
    ctx_handle: Arc<CudaContextHandle>,
    module: CuModule,
    pub compute_stream: CuStream,
    pub dma_stream: CuStream,
    pub profile: GpuProfile,

    fn_nvfp4_gemv: CuFunction,
    fn_q8_0_gemv: CuFunction,
    fn_q4_0_gemv: CuFunction,
    fn_f32_gemv: CuFunction,
    fn_rmsnorm: CuFunction,
    fn_swiglu: CuFunction,
    fn_axpy: CuFunction,
    fn_bw_copy: CuFunction,
}

unsafe impl Send for BlackwellRuntime {}
unsafe impl Sync for BlackwellRuntime {}

impl BlackwellRuntime {
    /// Initialize Blackwell CUDA runtime on GPU `ordinal` and JIT-compile all Gravel PTX kernels.
    pub fn new(ordinal: i32) -> Result<Self> {
        let drv = CudaDriver::load()?;
        let mut profile = drv.probe_device(ordinal)?;

        let mut dev: CuDevice = 0;
        cu_check(unsafe { (drv.cu_device_get)(&mut dev, ordinal) }, "cuDeviceGet")?;

        let mut ctx: CuContext = ptr::null_mut();
        cu_check(unsafe { (drv.cu_ctx_create)(&mut ctx, 0, dev) }, "cuCtxCreate")?;

        let mut free: usize = 0;
        let mut total: usize = 0;
        if unsafe { (drv.cu_mem_get_info)(&mut free, &mut total) } == CUDA_SUCCESS {
            profile.free_vram_bytes = free as u64;
            profile.vram_bytes = total as u64;
        }

        let mut compute_stream: CuStream = ptr::null_mut();
        let mut dma_stream: CuStream = ptr::null_mut();
        cu_check(
            unsafe { (drv.cu_stream_create)(&mut compute_stream, CU_STREAM_NON_BLOCKING) },
            "cuStreamCreate(compute)",
        )?;
        cu_check(
            unsafe { (drv.cu_stream_create)(&mut dma_stream, CU_STREAM_NON_BLOCKING) },
            "cuStreamCreate(dma)",
        )?;

        let ptx_cstr = CString::new(GRAVEL_KERNELS_PTX)
            .map_err(|_| GravelError::Config("PTX contains NUL byte".into()))?;
        let mut module: CuModule = ptr::null_mut();
        let mut err_buf = vec![0u8; 4096];
        let mut err_len = err_buf.len();
        // CU_JIT_ERROR_LOG_BUFFER = 5, CU_JIT_ERROR_LOG_BUFFER_SIZE_BYTES = 6
        let mut opts = [5 as c_int, 6 as c_int];
        let mut vals: [*mut c_void; 2] = [
            err_buf.as_mut_ptr() as *mut c_void,
            err_len as *mut c_void,
        ];
        let res = unsafe {
            (drv.cu_module_load_data_ex)(
                &mut module,
                ptx_cstr.as_ptr() as *const c_void,
                2,
                opts.as_mut_ptr(),
                vals.as_mut_ptr(),
            )
        };
        if res != CUDA_SUCCESS {
            err_len = vals[1] as usize;
            let log = String::from_utf8_lossy(&err_buf[..err_len.min(err_buf.len())]);
            return Err(GravelError::Cuda {
                code: res,
                message: format!("PTX JIT failed: {log}"),
            });
        }

        let get_fn = |name: &str| -> Result<CuFunction> {
            let c = CString::new(name).unwrap();
            let mut f: CuFunction = ptr::null_mut();
            cu_check(
                unsafe { (drv.cu_module_get_function)(&mut f, module, c.as_ptr()) },
                name,
            )?;
            Ok(f)
        };

        let fn_nvfp4_gemv = get_fn("gravel_nvfp4_gemv")?;
        let fn_q8_0_gemv = get_fn("gravel_q8_0_gemv")?;
        let fn_q4_0_gemv = get_fn("gravel_q4_0_gemv")?;
        let fn_f32_gemv = get_fn("gravel_f32_gemv")?;
        let fn_rmsnorm = get_fn("gravel_rmsnorm")?;
        let fn_swiglu = get_fn("gravel_swiglu")?;
        let fn_axpy = get_fn("gravel_axpy")?;
        let fn_bw_copy = get_fn("gravel_bw_copy")?;

        let ctx_handle = Arc::new(CudaContextHandle {
            drv: Arc::clone(&drv),
            ctx,
        });

        Ok(Self {
            drv,
            ctx_handle,
            module,
            compute_stream,
            dma_stream,
            profile,
            fn_nvfp4_gemv,
            fn_q8_0_gemv,
            fn_q4_0_gemv,
            fn_f32_gemv,
            fn_rmsnorm,
            fn_swiglu,
            fn_axpy,
            fn_bw_copy,
        })
    }

    /// Bind this runtime's CUDA context to the calling OS thread.
    /// Required whenever `BlackwellRuntime` is accessed from async/Tokio worker threads
    /// other than the thread that created it (prevents `CUDA_ERROR_INVALID_CONTEXT = 201`).
    #[inline]
    pub fn bind_current(&self) -> Result<()> {
        self.ctx_handle.bind()
    }

    pub fn mem_info(&self) -> Result<(u64, u64)> {
        self.bind_current()?;
        let mut free: usize = 0;
        let mut total: usize = 0;
        cu_check(unsafe { (self.drv.cu_mem_get_info)(&mut free, &mut total) }, "cuMemGetInfo")?;
        Ok((free as u64, total as u64))
    }

    pub fn alloc_device(&self, bytes: usize) -> Result<DeviceBuffer> {
        self.bind_current()?;
        let mut ptr: CuDevicePtr = 0;
        cu_check(unsafe { (self.drv.cu_mem_alloc)(&mut ptr, bytes.max(4)) }, "cuMemAlloc")?;
        Ok(DeviceBuffer {
            ctx_handle: Arc::clone(&self.ctx_handle),
            ptr,
            len: bytes,
        })
    }

    pub fn alloc_pinned(&self, bytes: usize) -> Result<PinnedHostBuffer> {
        self.bind_current()?;
        let mut ptr: *mut c_void = ptr::null_mut();
        cu_check(
            unsafe {
                (self.drv.cu_mem_host_alloc)(
                    &mut ptr,
                    bytes.max(4),
                    CU_MEMHOSTALLOC_PORTABLE | CU_MEMHOSTALLOC_WRITECOMBINED,
                )
            },
            "cuMemHostAlloc",
        )?;
        Ok(PinnedHostBuffer {
            ctx_handle: Arc::clone(&self.ctx_handle),
            ptr: ptr as *mut u8,
            len: bytes,
        })
    }

    pub fn upload(&self, dst: &DeviceBuffer, src: &[u8]) -> Result<()> {
        self.bind_current()?;
        cu_check(
            unsafe { (self.drv.cu_memcpy_h_to_d)(dst.ptr, src.as_ptr() as *const c_void, src.len()) },
            "cuMemcpyHtoD",
        )
    }

    pub fn upload_async_dma(&self, dst: &DeviceBuffer, src: &PinnedHostBuffer, bytes: usize) -> Result<()> {
        self.bind_current()?;
        cu_check(
            unsafe {
                (self.drv.cu_memcpy_h_to_d_async)(
                    dst.ptr,
                    src.ptr as *const c_void,
                    bytes,
                    self.dma_stream,
                )
            },
            "cuMemcpyHtoDAsync",
        )
    }

    pub fn download(&self, src: &DeviceBuffer, dst: &mut [u8]) -> Result<()> {
        self.bind_current()?;
        cu_check(
            unsafe { (self.drv.cu_memcpy_d_to_h)(dst.as_mut_ptr() as *mut c_void, src.ptr, dst.len()) },
            "cuMemcpyDtoH",
        )
    }

    pub fn download_f32(&self, src: &DeviceBuffer, dst: &mut [f32]) -> Result<()> {
        let byte_slice = unsafe {
            std::slice::from_raw_parts_mut(dst.as_mut_ptr() as *mut u8, std::mem::size_of_val(dst))
        };
        self.download(src, byte_slice)
    }

    pub fn upload_f32(&self, dst: &DeviceBuffer, src: &[f32]) -> Result<()> {
        let byte_slice = unsafe {
            std::slice::from_raw_parts(src.as_ptr() as *const u8, std::mem::size_of_val(src))
        };
        self.upload(dst, byte_slice)
    }

    pub fn sync_compute(&self) -> Result<()> {
        self.bind_current()?;
        cu_check(unsafe { (self.drv.cu_stream_synchronize)(self.compute_stream) }, "sync_compute")
    }

    pub fn sync_dma(&self) -> Result<()> {
        self.bind_current()?;
        cu_check(unsafe { (self.drv.cu_stream_synchronize)(self.dma_stream) }, "sync_dma")
    }

    pub fn sync_all(&self) -> Result<()> {
        self.bind_current()?;
        cu_check(unsafe { (self.drv.cu_ctx_synchronize)() }, "cuCtxSynchronize")
    }

    /// Launch Blackwell NVFP4 GEMV on `compute_stream`.
    pub fn launch_nvfp4_gemv(
        &self,
        w: &DeviceBuffer,
        x: &DeviceBuffer,
        y: &DeviceBuffer,
        rows: u32,
        cols: u32,
    ) -> Result<()> {
        self.bind_current()?;
        let mut w_ptr = w.ptr;
        let mut x_ptr = x.ptr;
        let mut y_ptr = y.ptr;
        let mut r = rows;
        let mut c = cols;
        let mut params: [*mut c_void; 5] = [
            &mut w_ptr as *mut _ as *mut c_void,
            &mut x_ptr as *mut _ as *mut c_void,
            &mut y_ptr as *mut _ as *mut c_void,
            &mut r as *mut _ as *mut c_void,
            &mut c as *mut _ as *mut c_void,
        ];
        cu_check(
            unsafe {
                (self.drv.cu_launch_kernel)(
                    self.fn_nvfp4_gemv,
                    rows, 1, 1,
                    32, 1, 1,
                    0,
                    self.compute_stream,
                    params.as_mut_ptr(),
                    ptr::null_mut(),
                )
            },
            "launch_nvfp4_gemv",
        )
    }

    /// Launch GGUF Q8_0 GEMV on `compute_stream`.
    pub fn launch_q8_0_gemv(
        &self,
        w: &DeviceBuffer,
        x: &DeviceBuffer,
        y: &DeviceBuffer,
        rows: u32,
        cols: u32,
    ) -> Result<()> {
        self.bind_current()?;
        let mut w_ptr = w.ptr;
        let mut x_ptr = x.ptr;
        let mut y_ptr = y.ptr;
        let mut r = rows;
        let mut c = cols;
        let mut params: [*mut c_void; 5] = [
            &mut w_ptr as *mut _ as *mut c_void,
            &mut x_ptr as *mut _ as *mut c_void,
            &mut y_ptr as *mut _ as *mut c_void,
            &mut r as *mut _ as *mut c_void,
            &mut c as *mut _ as *mut c_void,
        ];
        cu_check(
            unsafe {
                (self.drv.cu_launch_kernel)(
                    self.fn_q8_0_gemv,
                    rows, 1, 1,
                    32, 1, 1,
                    0,
                    self.compute_stream,
                    params.as_mut_ptr(),
                    ptr::null_mut(),
                )
            },
            "launch_q8_0_gemv",
        )
    }

    /// Launch GGUF Q4_0 GEMV on `compute_stream`.
    pub fn launch_q4_0_gemv(
        &self,
        w: &DeviceBuffer,
        x: &DeviceBuffer,
        y: &DeviceBuffer,
        rows: u32,
        cols: u32,
    ) -> Result<()> {
        self.bind_current()?;
        let mut w_ptr = w.ptr;
        let mut x_ptr = x.ptr;
        let mut y_ptr = y.ptr;
        let mut r = rows;
        let mut c = cols;
        let mut params: [*mut c_void; 5] = [
            &mut w_ptr as *mut _ as *mut c_void,
            &mut x_ptr as *mut _ as *mut c_void,
            &mut y_ptr as *mut _ as *mut c_void,
            &mut r as *mut _ as *mut c_void,
            &mut c as *mut _ as *mut c_void,
        ];
        cu_check(
            unsafe {
                (self.drv.cu_launch_kernel)(
                    self.fn_q4_0_gemv,
                    rows, 1, 1,
                    32, 1, 1,
                    0,
                    self.compute_stream,
                    params.as_mut_ptr(),
                    ptr::null_mut(),
                )
            },
            "launch_q4_0_gemv",
        )
    }

    /// Launch FP32 GEMV on `compute_stream`.
    pub fn launch_f32_gemv(
        &self,
        w: &DeviceBuffer,
        x: &DeviceBuffer,
        y: &DeviceBuffer,
        rows: u32,
        cols: u32,
    ) -> Result<()> {
        self.bind_current()?;
        let mut w_ptr = w.ptr;
        let mut x_ptr = x.ptr;
        let mut y_ptr = y.ptr;
        let mut r = rows;
        let mut c = cols;
        let mut params: [*mut c_void; 5] = [
            &mut w_ptr as *mut _ as *mut c_void,
            &mut x_ptr as *mut _ as *mut c_void,
            &mut y_ptr as *mut _ as *mut c_void,
            &mut r as *mut _ as *mut c_void,
            &mut c as *mut _ as *mut c_void,
        ];
        cu_check(
            unsafe {
                (self.drv.cu_launch_kernel)(
                    self.fn_f32_gemv,
                    rows, 1, 1,
                    32, 1, 1,
                    0,
                    self.compute_stream,
                    params.as_mut_ptr(),
                    ptr::null_mut(),
                )
            },
            "launch_f32_gemv",
        )
    }

    /// Launch RMSNorm on `compute_stream`.
    pub fn launch_rmsnorm(
        &self,
        x: &DeviceBuffer,
        w: &DeviceBuffer,
        out: &DeviceBuffer,
        n: u32,
        eps: f32,
        offset: f32,
    ) -> Result<()> {
        self.bind_current()?;
        let mut x_ptr = x.ptr;
        let mut w_ptr = w.ptr;
        let mut out_ptr = out.ptr;
        let mut n_val = n;
        let mut eps_val = eps;
        let mut off_val = offset;
        let mut params: [*mut c_void; 6] = [
            &mut x_ptr as *mut _ as *mut c_void,
            &mut w_ptr as *mut _ as *mut c_void,
            &mut out_ptr as *mut _ as *mut c_void,
            &mut n_val as *mut _ as *mut c_void,
            &mut eps_val as *mut _ as *mut c_void,
            &mut off_val as *mut _ as *mut c_void,
        ];
        cu_check(
            unsafe {
                (self.drv.cu_launch_kernel)(
                    self.fn_rmsnorm,
                    1, 1, 1,
                    32, 1, 1,
                    0,
                    self.compute_stream,
                    params.as_mut_ptr(),
                    ptr::null_mut(),
                )
            },
            "launch_rmsnorm",
        )
    }

    /// Launch fused SwiGLU on `compute_stream`.
    pub fn launch_swiglu(
        &self,
        gate: &DeviceBuffer,
        up: &DeviceBuffer,
        out: &DeviceBuffer,
        n: u32,
    ) -> Result<()> {
        self.bind_current()?;
        let mut g_ptr = gate.ptr;
        let mut u_ptr = up.ptr;
        let mut o_ptr = out.ptr;
        let mut n_val = n;
        let mut params: [*mut c_void; 4] = [
            &mut g_ptr as *mut _ as *mut c_void,
            &mut u_ptr as *mut _ as *mut c_void,
            &mut o_ptr as *mut _ as *mut c_void,
            &mut n_val as *mut _ as *mut c_void,
        ];
        let threads = 256u32;
        let blocks = n.div_ceil(threads);
        cu_check(
            unsafe {
                (self.drv.cu_launch_kernel)(
                    self.fn_swiglu,
                    blocks, 1, 1,
                    threads, 1, 1,
                    0,
                    self.compute_stream,
                    params.as_mut_ptr(),
                    ptr::null_mut(),
                )
            },
            "launch_swiglu",
        )
    }

    /// Launch weighted AXPY (`dst += alpha * src`) on `compute_stream`.
    pub fn launch_axpy(
        &self,
        dst: &DeviceBuffer,
        src: &DeviceBuffer,
        alpha: f32,
        n: u32,
    ) -> Result<()> {
        self.bind_current()?;
        let mut d_ptr = dst.ptr;
        let mut s_ptr = src.ptr;
        let mut a = alpha;
        let mut n_val = n;
        let mut params: [*mut c_void; 4] = [
            &mut d_ptr as *mut _ as *mut c_void,
            &mut s_ptr as *mut _ as *mut c_void,
            &mut a as *mut _ as *mut c_void,
            &mut n_val as *mut _ as *mut c_void,
        ];
        let threads = 256u32;
        let blocks = n.div_ceil(threads);
        cu_check(
            unsafe {
                (self.drv.cu_launch_kernel)(
                    self.fn_axpy,
                    blocks, 1, 1,
                    threads, 1, 1,
                    0,
                    self.compute_stream,
                    params.as_mut_ptr(),
                    ptr::null_mut(),
                )
            },
            "launch_axpy",
        )
    }

    /// Measure real GPU GDDR7 VRAM bandwidth (GB/s) and Async PCIe H2D DMA speed (GB/s)
    /// using hardware CUDA events!
    pub fn benchmark_hardware(&self) -> Result<BlackwellBenchResult> {
        self.bind_current()?;
        // 1. GDDR7 device-to-device float4 copy benchmark (64 MiB x 20 iters)
        let bytes = 64 * 1024 * 1024usize;
        let vec4_count = (bytes / 16) as u32;
        let d_src = self.alloc_device(bytes)?;
        let d_dst = self.alloc_device(bytes)?;

        let mut start_ev: CuEvent = ptr::null_mut();
        let mut stop_ev: CuEvent = ptr::null_mut();
        cu_check(unsafe { (self.drv.cu_event_create)(&mut start_ev, 0) }, "cuEventCreate")?;
        cu_check(unsafe { (self.drv.cu_event_create)(&mut stop_ev, 0) }, "cuEventCreate")?;

        let launch_copy = || -> Result<()> {
            let mut s = d_src.ptr;
            let mut d = d_dst.ptr;
            let mut c = vec4_count;
            let mut params: [*mut c_void; 3] = [
                &mut s as *mut _ as *mut c_void,
                &mut d as *mut _ as *mut c_void,
                &mut c as *mut _ as *mut c_void,
            ];
            let threads = 256u32;
            let blocks = vec4_count.div_ceil(threads);
            cu_check(
                unsafe {
                    (self.drv.cu_launch_kernel)(
                        self.fn_bw_copy,
                        blocks, 1, 1,
                        threads, 1, 1,
                        0,
                        self.compute_stream,
                        params.as_mut_ptr(),
                        ptr::null_mut(),
                    )
                },
                "launch_bw_copy",
            )
        };

        // Warmup
        launch_copy()?;
        self.sync_compute()?;

        let iters = 20;
        cu_check(unsafe { (self.drv.cu_event_record)(start_ev, self.compute_stream) }, "record")?;
        for _ in 0..iters {
            launch_copy()?;
        }
        cu_check(unsafe { (self.drv.cu_event_record)(stop_ev, self.compute_stream) }, "record")?;
        cu_check(unsafe { (self.drv.cu_event_synchronize)(stop_ev) }, "sync")?;
        let mut ms: f32 = 0.0;
        cu_check(unsafe { (self.drv.cu_event_elapsed_time)(&mut ms, start_ev, stop_ev) }, "elapsed")?;
        // Read + Write = 2 * bytes per iter
        let gddr_gbps = (2.0 * bytes as f64 * iters as f64) / (ms as f64 * 1e6);

        // 2. Pinned Async PCIe H2D DMA benchmark (32 MiB x 12 iters)
        let dma_bytes = 32 * 1024 * 1024usize;
        let h_pinned = self.alloc_pinned(dma_bytes)?;
        let d_dma = self.alloc_device(dma_bytes)?;
        self.upload_async_dma(&d_dma, &h_pinned, dma_bytes)?;
        self.sync_dma()?;

        let dma_iters = 12;
        cu_check(unsafe { (self.drv.cu_event_record)(start_ev, self.dma_stream) }, "record")?;
        for _ in 0..dma_iters {
            self.upload_async_dma(&d_dma, &h_pinned, dma_bytes)?;
        }
        cu_check(unsafe { (self.drv.cu_event_record)(stop_ev, self.dma_stream) }, "record")?;
        cu_check(unsafe { (self.drv.cu_event_synchronize)(stop_ev) }, "sync")?;
        let mut dma_ms: f32 = 0.0;
        cu_check(unsafe { (self.drv.cu_event_elapsed_time)(&mut dma_ms, start_ev, stop_ev) }, "elapsed")?;
        let pcie_h2d_gbps = (dma_bytes as f64 * dma_iters as f64) / (dma_ms as f64 * 1e6);

        // 3. NVFP4 MoE expert GEMV benchmark (rows=2048, cols=2048, 60 iters)
        let rows = 2048u32;
        let cols = 2048u32;
        let w_bytes = (rows as usize) * ((cols as usize).div_ceil(16) * 9);
        let d_w = self.alloc_device(w_bytes)?;
        let d_x = self.alloc_device((cols as usize) * 4)?;
        let d_y = self.alloc_device((rows as usize) * 4)?;
        self.launch_nvfp4_gemv(&d_w, &d_x, &d_y, rows, cols)?;
        self.sync_compute()?;

        let gemv_iters = 60;
        cu_check(unsafe { (self.drv.cu_event_record)(start_ev, self.compute_stream) }, "record")?;
        for _ in 0..gemv_iters {
            self.launch_nvfp4_gemv(&d_w, &d_x, &d_y, rows, cols)?;
        }
        cu_check(unsafe { (self.drv.cu_event_record)(stop_ev, self.compute_stream) }, "record")?;
        cu_check(unsafe { (self.drv.cu_event_synchronize)(stop_ev) }, "sync")?;
        let mut gemv_ms: f32 = 0.0;
        cu_check(unsafe { (self.drv.cu_event_elapsed_time)(&mut gemv_ms, start_ev, stop_ev) }, "elapsed")?;
        let nvfp4_gemv_us = (gemv_ms as f64 * 1000.0) / gemv_iters as f64;
        let nvfp4_eff_gbps = (w_bytes as f64 * gemv_iters as f64) / (gemv_ms as f64 * 1e6);

        unsafe {
            (self.drv.cu_event_destroy)(start_ev);
            (self.drv.cu_event_destroy)(stop_ev);
        }

        Ok(BlackwellBenchResult {
            gpu_name: self.profile.name.clone(),
            sm_arch: self.profile.sm_arch(),
            gddr_bandwidth_gbps: gddr_gbps,
            pcie_h2d_dma_gbps: pcie_h2d_gbps,
            nvfp4_gemv_2048_us: nvfp4_gemv_us,
            nvfp4_effective_gbps: nvfp4_eff_gbps,
        })
    }
}

impl Drop for BlackwellRuntime {
    fn drop(&mut self) {
        unsafe {
            let _ = self.ctx_handle.bind();
            let _ = (self.drv.cu_stream_destroy)(self.compute_stream);
            let _ = (self.drv.cu_stream_destroy)(self.dma_stream);
            let _ = (self.drv.cu_module_unload)(self.module);
        }
    }
}

/// Owned GPU VRAM allocation.
pub struct DeviceBuffer {
    ctx_handle: Arc<CudaContextHandle>,
    pub ptr: CuDevicePtr,
    pub len: usize,
}

unsafe impl Send for DeviceBuffer {}
unsafe impl Sync for DeviceBuffer {}

impl Drop for DeviceBuffer {
    fn drop(&mut self) {
        if self.ptr != 0 {
            unsafe {
                let _ = self.ctx_handle.bind();
                let _ = (self.ctx_handle.drv.cu_mem_free)(self.ptr);
            }
        }
    }
}

/// Owned page-locked (pinned) host staging buffer for zero-copy Async PCIe DMA.
pub struct PinnedHostBuffer {
    ctx_handle: Arc<CudaContextHandle>,
    pub ptr: *mut u8,
    pub len: usize,
}

unsafe impl Send for PinnedHostBuffer {}
unsafe impl Sync for PinnedHostBuffer {}

impl PinnedHostBuffer {
    pub fn as_slice(&self) -> &[u8] {
        unsafe { std::slice::from_raw_parts(self.ptr, self.len) }
    }

    pub fn as_mut_slice(&mut self) -> &mut [u8] {
        unsafe { std::slice::from_raw_parts_mut(self.ptr, self.len) }
    }
}

impl Drop for PinnedHostBuffer {
    fn drop(&mut self) {
        if !self.ptr.is_null() {
            unsafe {
                let _ = self.ctx_handle.bind();
                let _ = (self.ctx_handle.drv.cu_mem_free_host)(self.ptr as *mut c_void);
            }
        }
    }
}

#[derive(Debug, Clone)]
pub struct BlackwellBenchResult {
    pub gpu_name: String,
    pub sm_arch: String,
    pub gddr_bandwidth_gbps: f64,
    pub pcie_h2d_dma_gbps: f64,
    pub nvfp4_gemv_2048_us: f64,
    pub nvfp4_effective_gbps: f64,
}

#[cfg(test)]
mod tests {
    use super::*;
    use gravel_core::{matvec_quantized_cpu, quantize_nvfp4, quantize_q4_0, quantize_q8_0, rmsnorm, silu, DType};

    #[test]
    fn test_blackwell_cuda_kernels_against_cpu_oracle() {
        if CudaDriver::load().is_err() {
            eprintln!("Skipping GPU oracle test: no NVIDIA driver available");
            return;
        }
        let rt = BlackwellRuntime::new(0).expect("BlackwellRuntime::new(0) should succeed when NVIDIA driver is present");
        eprintln!(
            "Running Gravel GPU oracle test on {} ({})",
            rt.profile.name,
            rt.profile.sm_arch()
        );

        let rows = 64usize;
        let cols = 256usize;
        let w: Vec<f32> = (0..rows * cols)
            .map(|i| ((i % 23) as f32 - 11.0) * 0.08)
            .collect();
        let x: Vec<f32> = (0..cols).map(|i| ((i % 11) as f32 - 5.0) * 0.15).collect();

        // 1. NVFP4 GEMV GPU vs CPU exact match
        let w_nv = quantize_nvfp4(&w);
        let mut y_cpu = vec![0.0f32; rows];
        matvec_quantized_cpu(DType::NVFP4, &w_nv, rows, cols, &x, &mut y_cpu).unwrap();

        let d_w = rt.alloc_device(w_nv.len()).unwrap();
        let d_x = rt.alloc_device(cols * 4).unwrap();
        let d_y = rt.alloc_device(rows * 4).unwrap();
        rt.upload(&d_w, &w_nv).unwrap();
        rt.upload_f32(&d_x, &x).unwrap();
        rt.launch_nvfp4_gemv(&d_w, &d_x, &d_y, rows as u32, cols as u32).unwrap();
        rt.sync_compute().unwrap();
        let mut y_gpu = vec![0.0f32; rows];
        rt.download_f32(&d_y, &mut y_gpu).unwrap();

        for r in 0..rows {
            let diff = (y_cpu[r] - y_gpu[r]).abs();
            assert!(diff < 1e-3, "NVFP4 GPU/CPU mismatch at row {r}: cpu={} gpu={}", y_cpu[r], y_gpu[r]);
        }

        // 2. Q8_0 GEMV GPU vs CPU
        let w_q8 = quantize_q8_0(&w);
        let mut y_q8_cpu = vec![0.0f32; rows];
        matvec_quantized_cpu(DType::Q8_0, &w_q8, rows, cols, &x, &mut y_q8_cpu).unwrap();
        let d_wq8 = rt.alloc_device(w_q8.len()).unwrap();
        rt.upload(&d_wq8, &w_q8).unwrap();
        rt.launch_q8_0_gemv(&d_wq8, &d_x, &d_y, rows as u32, cols as u32).unwrap();
        rt.sync_compute().unwrap();
        rt.download_f32(&d_y, &mut y_gpu).unwrap();
        for r in 0..rows {
            let diff = (y_q8_cpu[r] - y_gpu[r]).abs();
            assert!(diff < 1e-3, "Q8_0 GPU/CPU mismatch at row {r}: cpu={} gpu={}", y_q8_cpu[r], y_gpu[r]);
        }

        // 3. Q4_0 GEMV GPU vs CPU
        let w_q4 = quantize_q4_0(&w);
        let mut y_q4_cpu = vec![0.0f32; rows];
        matvec_quantized_cpu(DType::Q4_0, &w_q4, rows, cols, &x, &mut y_q4_cpu).unwrap();
        let d_wq4 = rt.alloc_device(w_q4.len()).unwrap();
        rt.upload(&d_wq4, &w_q4).unwrap();
        rt.launch_q4_0_gemv(&d_wq4, &d_x, &d_y, rows as u32, cols as u32).unwrap();
        rt.sync_compute().unwrap();
        rt.download_f32(&d_y, &mut y_gpu).unwrap();
        for r in 0..rows {
            let diff = (y_q4_cpu[r] - y_gpu[r]).abs();
            assert!(diff < 1e-3, "Q4_0 GPU/CPU mismatch at row {r}: cpu={} gpu={}", y_q4_cpu[r], y_gpu[r]);
        }

        // 4. RMSNorm (with Gemma 4 offset=1.0) GPU vs CPU
        let norm_w: Vec<f32> = (0..cols).map(|i| (i as f32) * 0.002).collect();
        let mut norm_cpu = vec![0.0f32; cols];
        rmsnorm(&x, &norm_w, 1e-6, 1.0, &mut norm_cpu);
        let d_nw = rt.alloc_device(cols * 4).unwrap();
        let d_nout = rt.alloc_device(cols * 4).unwrap();
        rt.upload_f32(&d_nw, &norm_w).unwrap();
        rt.launch_rmsnorm(&d_x, &d_nw, &d_nout, cols as u32, 1e-6, 1.0).unwrap();
        rt.sync_compute().unwrap();
        let mut norm_gpu = vec![0.0f32; cols];
        rt.download_f32(&d_nout, &mut norm_gpu).unwrap();
        for i in 0..cols {
            assert!((norm_cpu[i] - norm_gpu[i]).abs() < 1e-3, "RMSNorm mismatch at {i}");
        }

        // 5. SwiGLU GPU vs CPU
        let mut swi_gpu = vec![0.0f32; cols];
        rt.launch_swiglu(&d_x, &d_nw, &d_nout, cols as u32).unwrap();
        rt.sync_compute().unwrap();
        rt.download_f32(&d_nout, &mut swi_gpu).unwrap();
        for i in 0..cols {
            let expected = silu(x[i]) * norm_w[i];
            assert!((expected - swi_gpu[i]).abs() < 1e-3, "SwiGLU mismatch at {i}");
        }
    }

    #[test]
    fn test_cross_thread_cuda_context_binding() {
        let Ok(rt) = BlackwellRuntime::new(0) else {
            return;
        };
        let d_buf = rt.alloc_device(256).unwrap();
        let rt = Arc::new(rt);
        let rt_clone = Arc::clone(&rt);
        // Simulate Tokio spawn_blocking running inference on a different OS thread than model load!
        std::thread::spawn(move || {
            let input: Vec<f32> = (0..64).map(|i| i as f32 * 0.5).collect();
            rt_clone.upload_f32(&d_buf, &input).unwrap();
            let mut output = vec![0.0f32; 64];
            rt_clone.download_f32(&d_buf, &mut output).unwrap();
            assert_eq!(input, output);
        })
        .join()
        .unwrap();
    }
}
