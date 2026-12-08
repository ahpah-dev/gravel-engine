use std::cell::Cell;
use std::ffi::{c_char, c_int, c_uint, c_void, CString};
use std::ptr;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;

use gravel_core::iq_tables::{
    IQ1S_GRID, IQ2S_GRID, IQ2XS_GRID, IQ2XXS_GRID, IQ3S_GRID, IQ3XXS_GRID, KSIGNS_IQ2XS,
    KVALUES_IQ4NL,
};
use gravel_core::{DType, GpuProfile, GravelError, Result};
use libloading::{Library, Symbol};

use crate::ptx::GRAVEL_KERNELS_PTX;
use crate::ptx_ggml::GRAVEL_GGML_KERNELS_PTX;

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
const CU_EVENT_DISABLE_TIMING: c_uint = 2;
const CU_MEMHOSTALLOC_PORTABLE: c_uint = 1;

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
    #[allow(dead_code)]
    cu_memcpy_h_to_d: unsafe extern "C" fn(CuDevicePtr, *const c_void, usize) -> CuResult,
    #[allow(dead_code)]
    cu_memcpy_d_to_h: unsafe extern "C" fn(*mut c_void, CuDevicePtr, usize) -> CuResult,
    cu_memcpy_h_to_d_async:
        unsafe extern "C" fn(CuDevicePtr, *const c_void, usize, CuStream) -> CuResult,
    cu_memcpy_d_to_h_async:
        unsafe extern "C" fn(*mut c_void, CuDevicePtr, usize, CuStream) -> CuResult,
    cu_stream_create: unsafe extern "C" fn(*mut CuStream, c_uint) -> CuResult,
    cu_stream_destroy: unsafe extern "C" fn(CuStream) -> CuResult,
    cu_stream_synchronize: unsafe extern "C" fn(CuStream) -> CuResult,
    cu_stream_wait_event: unsafe extern "C" fn(CuStream, CuEvent, c_uint) -> CuResult,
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
                cu_stream_wait_event: sym!(b"cuStreamWaitEvent\0", unsafe extern "C" fn(CuStream, CuEvent, c_uint) -> CuResult),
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

static NEXT_CTX_ID: AtomicU64 = AtomicU64::new(1);

thread_local! {
    static BOUND_CTX_ID: Cell<u64> = const { Cell::new(0) };
}

/// Reference-counted CUDA context handle ensuring `cuCtxDestroy` runs ONLY after all
/// `DeviceBuffer`s, `PinnedHostBuffer`s, streams, and modules referencing this context are dropped.
struct CudaContextHandle {
    drv: Arc<CudaDriver>,
    ctx: CuContext,
    id: u64,
}

unsafe impl Send for CudaContextHandle {}
unsafe impl Sync for CudaContextHandle {}

impl CudaContextHandle {
    #[inline]
    fn bind(&self) -> Result<()> {
        if BOUND_CTX_ID.with(|c| c.get()) == self.id {
            return Ok(());
        }
        cu_check(
            unsafe { (self.drv.cu_ctx_set_current)(self.ctx) },
            "cuCtxSetCurrent",
        )?;
        BOUND_CTX_ID.with(|c| c.set(self.id));
        Ok(())
    }
}

impl Drop for CudaContextHandle {
    fn drop(&mut self) {
        if !self.ctx.is_null() {
            BOUND_CTX_ID.with(|c| {
                if c.get() == self.id {
                    c.set(0);
                }
            });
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
    ggml_module: CuModule,
    moe_module: CuModule,
    pub compute_stream: CuStream,
    pub dma_stream: CuStream,
    ev_dma_done: CuEvent,
    ev_compute_done: CuEvent,
    ev_router_ready: CuEvent,
    pub profile: GpuProfile,

    fn_nvfp4_gemv: CuFunction,
    fn_nvfp4_gemv_scaled: CuFunction,
    fn_nvfp4_gate_up_swiglu: CuFunction,
    fn_q8_0_gemv: CuFunction,
    fn_q8_0_gemv_scaled: CuFunction,
    fn_q4_0_gemv: CuFunction,
    fn_q4_0_gemv_scaled: CuFunction,
    fn_f32_gemv: CuFunction,
    fn_f32_gemv_scaled: CuFunction,
    fn_rmsnorm: CuFunction,
    fn_swiglu: CuFunction,
    fn_geglu: CuFunction,
    fn_axpy: CuFunction,
    fn_zero_f32: CuFunction,
    fn_add_f32: CuFunction,
    fn_bw_copy: CuFunction,

    // Native GGML 256-element K-quant & IQ-quant GPU GEMV kernels (zero CPU transcoding)
    fn_iq1_s_gemv: CuFunction,
    fn_iq2_xxs_gemv: CuFunction,
    fn_iq2_xs_gemv: CuFunction,
    fn_iq2_s_gemv: CuFunction,
    fn_iq3_xxs_gemv: CuFunction,
    fn_iq3_s_gemv: CuFunction,
    fn_iq4_xs_gemv: CuFunction,
    fn_q2_k_gemv: CuFunction,
    fn_q4_k_gemv: CuFunction,
    fn_q5_k_gemv: CuFunction,
    fn_q6_k_gemv: CuFunction,

    // Full-GPU Attention kernels (eliminates CPU GQA + 3/4 WDDM syncs per layer!)
    fn_qk_norm_rope: CuFunction,
    fn_kv_push_f16: CuFunction,
    fn_flash_decode_gqa_f16: CuFunction,

    // Gravel v4 Batched Multi-Expert MoE, Fused QKV, QK-RoPE-KV-Push & Add-RMSNorm kernels
    fn_add_rmsnorm: CuFunction,
    fn_qk_rope_kv_push_f16: CuFunction,
    fn_moe_gate_up: [CuFunction; 11],
    fn_moe_down_accum: [CuFunction; 11],
    fn_qkv: [CuFunction; 11],

    // Resident L2-cached IQ lattice/sign lookup tables (~33 KiB total)
    d_iq1s_grid: DeviceBuffer,
    d_iq2xxs_grid: DeviceBuffer,
    d_iq2xs_grid: DeviceBuffer,
    d_iq2s_grid: DeviceBuffer,
    d_iq3xxs_grid: DeviceBuffer,
    d_iq3s_grid: DeviceBuffer,
    d_ksigns_iq2xs: DeviceBuffer,
    d_kvalues_iq4nl_f32: DeviceBuffer,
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
        // CU_CTX_SCHED_SPIN (1) eliminates ~180-220 us Windows WDDM thread-sleep wakeup latency
        // on every cuStreamSynchronize() during autoregressive MoE token decode!
        const CU_CTX_SCHED_SPIN: c_uint = 1;
        cu_check(
            unsafe { (drv.cu_ctx_create)(&mut ctx, CU_CTX_SCHED_SPIN, dev) },
            "cuCtxCreate",
        )?;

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

        let mut ev_dma_done: CuEvent = ptr::null_mut();
        let mut ev_compute_done: CuEvent = ptr::null_mut();
        let mut ev_router_ready: CuEvent = ptr::null_mut();
        cu_check(
            unsafe { (drv.cu_event_create)(&mut ev_dma_done, CU_EVENT_DISABLE_TIMING) },
            "cuEventCreate(dma_done)",
        )?;
        cu_check(
            unsafe { (drv.cu_event_create)(&mut ev_compute_done, CU_EVENT_DISABLE_TIMING) },
            "cuEventCreate(compute_done)",
        )?;
        cu_check(
            unsafe { (drv.cu_event_create)(&mut ev_router_ready, CU_EVENT_DISABLE_TIMING) },
            "cuEventCreate(router_ready)",
        )?;

        let load_ptx_module = |ptx_src: &str, label: &str| -> Result<CuModule> {
            let ptx_cstr = CString::new(ptx_src)
                .map_err(|_| GravelError::Config(format!("{label} PTX contains NUL byte")))?;
            let mut m: CuModule = ptr::null_mut();
            let mut err_buf = vec![0u8; 8192];
            let err_len = err_buf.len();
            // CU_JIT_ERROR_LOG_BUFFER = 5, CU_JIT_ERROR_LOG_BUFFER_SIZE_BYTES = 6
            let mut opts = [5 as c_int, 6 as c_int];
            let mut vals: [*mut c_void; 2] = [
                err_buf.as_mut_ptr() as *mut c_void,
                err_len as *mut c_void,
            ];
            let res = unsafe {
                (drv.cu_module_load_data_ex)(
                    &mut m,
                    ptx_cstr.as_ptr() as *const c_void,
                    2,
                    opts.as_mut_ptr(),
                    vals.as_mut_ptr(),
                )
            };
            if res != CUDA_SUCCESS {
                let actual_len = (vals[1] as usize).min(err_buf.len());
                let log = String::from_utf8_lossy(&err_buf[..actual_len]);
                return Err(GravelError::Cuda {
                    code: res,
                    message: format!("{label} PTX JIT failed: {log}"),
                });
            }
            Ok(m)
        };

        let module = load_ptx_module(GRAVEL_KERNELS_PTX, "core")?;
        let ggml_module = load_ptx_module(GRAVEL_GGML_KERNELS_PTX, "ggml")?;
        let moe_ptx = crate::ptx_moe::build_gravel_moe_ptx();
        let moe_module = load_ptx_module(&moe_ptx, "moe")?;

        let get_fn = |m: CuModule, name: &str| -> Result<CuFunction> {
            let c = CString::new(name).unwrap();
            let mut f: CuFunction = ptr::null_mut();
            cu_check(
                unsafe { (drv.cu_module_get_function)(&mut f, m, c.as_ptr()) },
                name,
            )?;
            Ok(f)
        };

        let fn_nvfp4_gemv = get_fn(module, "gravel_nvfp4_gemv")?;
        let fn_nvfp4_gemv_scaled = get_fn(module, "gravel_nvfp4_gemv_scaled")?;
        let fn_nvfp4_gate_up_swiglu = get_fn(module, "gravel_nvfp4_gate_up_swiglu")?;
        let fn_q8_0_gemv = get_fn(module, "gravel_q8_0_gemv")?;
        let fn_q8_0_gemv_scaled = get_fn(module, "gravel_q8_0_gemv_scaled")?;
        let fn_q4_0_gemv = get_fn(module, "gravel_q4_0_gemv")?;
        let fn_q4_0_gemv_scaled = get_fn(module, "gravel_q4_0_gemv_scaled")?;
        let fn_f32_gemv = get_fn(module, "gravel_f32_gemv")?;
        let fn_f32_gemv_scaled = get_fn(module, "gravel_f32_gemv_scaled")?;
        let fn_rmsnorm = get_fn(module, "gravel_rmsnorm")?;
        let fn_swiglu = get_fn(module, "gravel_swiglu")?;
        let fn_geglu = get_fn(module, "gravel_geglu")?;
        let fn_axpy = get_fn(module, "gravel_axpy")?;
        let fn_zero_f32 = get_fn(module, "gravel_zero_f32")?;
        let fn_add_f32 = get_fn(module, "gravel_add_f32")?;
        let fn_bw_copy = get_fn(module, "gravel_bw_copy")?;

        let fn_iq1_s_gemv = get_fn(ggml_module, "gravel_iq1_s_gemv")?;
        let fn_iq2_xxs_gemv = get_fn(ggml_module, "gravel_iq2_xxs_gemv")?;
        let fn_iq2_xs_gemv = get_fn(ggml_module, "gravel_iq2_xs_gemv")?;
        let fn_iq2_s_gemv = get_fn(ggml_module, "gravel_iq2_s_gemv")?;
        let fn_iq3_xxs_gemv = get_fn(ggml_module, "gravel_iq3_xxs_gemv")?;
        let fn_iq3_s_gemv = get_fn(ggml_module, "gravel_iq3_s_gemv")?;
        let fn_iq4_xs_gemv = get_fn(ggml_module, "gravel_iq4_xs_gemv")?;
        let fn_q2_k_gemv = get_fn(ggml_module, "gravel_q2_k_gemv")?;
        let fn_q4_k_gemv = get_fn(ggml_module, "gravel_q4_k_gemv")?;
        let fn_q5_k_gemv = get_fn(ggml_module, "gravel_q5_k_gemv")?;
        let fn_q6_k_gemv = get_fn(ggml_module, "gravel_q6_k_gemv")?;
        let fn_qk_norm_rope = get_fn(ggml_module, "gravel_qk_norm_rope")?;
        let fn_kv_push_f16 = get_fn(ggml_module, "gravel_kv_push_f16")?;
        let fn_flash_decode_gqa_f16 = get_fn(ggml_module, "gravel_flash_decode_gqa_f16")?;

        let fn_add_rmsnorm = get_fn(moe_module, "gravel_add_rmsnorm")?;
        let fn_qk_rope_kv_push_f16 = get_fn(moe_module, "gravel_qk_rope_kv_push_f16")?;
        const MOE_FMT_NAMES: [&str; 11] = [
            "iq1_s", "iq2_xxs", "iq2_xs", "iq2_s", "iq3_xxs", "iq3_s", "iq4_xs",
            "q2_k", "q4_k", "q5_k", "q6_k",
        ];
        let mut fn_moe_gate_up: [CuFunction; 11] = [ptr::null_mut(); 11];
        let mut fn_moe_down_accum: [CuFunction; 11] = [ptr::null_mut(); 11];
        let mut fn_qkv: [CuFunction; 11] = [ptr::null_mut(); 11];
        for (i, name) in MOE_FMT_NAMES.iter().enumerate() {
            fn_moe_gate_up[i] = get_fn(moe_module, &format!("gravel_moe_gate_up_{name}"))?;
            fn_moe_down_accum[i] = get_fn(moe_module, &format!("gravel_moe_down_accum_{name}"))?;
            fn_qkv[i] = get_fn(moe_module, &format!("gravel_qkv_{name}"))?;
        }

        let ctx_id = NEXT_CTX_ID.fetch_add(1, Ordering::Relaxed);
        BOUND_CTX_ID.with(|c| c.set(ctx_id));
        let ctx_handle = Arc::new(CudaContextHandle {
            drv: Arc::clone(&drv),
            ctx,
            id: ctx_id,
        });

        // Upload the 8 static GGML IQ lookup tables (~33 KiB total) once for L2-resident reads
        let upload_table = |bytes: &[u8]| -> Result<DeviceBuffer> {
            let mut ptr_dev: CuDevicePtr = 0;
            cu_check(
                unsafe { (drv.cu_mem_alloc)(&mut ptr_dev, bytes.len().max(4)) },
                "cuMemAlloc(iq_table)",
            )?;
            let buf = DeviceBuffer {
                ctx_handle: Arc::clone(&ctx_handle),
                ptr: ptr_dev,
                len: bytes.len(),
                owns_mem: true,
            };
            cu_check(
                unsafe {
                    (drv.cu_memcpy_h_to_d_async)(
                        buf.ptr,
                        bytes.as_ptr() as *const c_void,
                        bytes.len(),
                        compute_stream,
                    )
                },
                "cuMemcpyHtoDAsync(iq_table)",
            )?;
            cu_check(
                unsafe { (drv.cu_stream_synchronize)(compute_stream) },
                "sync_compute(iq_table)",
            )?;
            Ok(buf)
        };
        let as_bytes = |slice: &[u64]| -> &[u8] {
            unsafe { std::slice::from_raw_parts(slice.as_ptr() as *const u8, std::mem::size_of_val(slice)) }
        };
        let as_bytes_u32 = |slice: &[u32]| -> &[u8] {
            unsafe { std::slice::from_raw_parts(slice.as_ptr() as *const u8, std::mem::size_of_val(slice)) }
        };
        let kvalues_f32: [f32; 16] = KVALUES_IQ4NL.map(|v| v as f32);
        let kvalues_bytes = unsafe {
            std::slice::from_raw_parts(kvalues_f32.as_ptr() as *const u8, std::mem::size_of_val(&kvalues_f32))
        };

        let d_iq1s_grid = upload_table(as_bytes(&IQ1S_GRID))?;
        let d_iq2xxs_grid = upload_table(as_bytes(&IQ2XXS_GRID))?;
        let d_iq2xs_grid = upload_table(as_bytes(&IQ2XS_GRID))?;
        let d_iq2s_grid = upload_table(as_bytes(&IQ2S_GRID))?;
        let d_iq3xxs_grid = upload_table(as_bytes_u32(&IQ3XXS_GRID))?;
        let d_iq3s_grid = upload_table(as_bytes_u32(&IQ3S_GRID))?;
        let d_ksigns_iq2xs = upload_table(&KSIGNS_IQ2XS)?;
        let d_kvalues_iq4nl_f32 = upload_table(kvalues_bytes)?;

        Ok(Self {
            drv,
            ctx_handle,
            module,
            ggml_module,
            moe_module,
            compute_stream,
            dma_stream,
            ev_dma_done,
            ev_compute_done,
            ev_router_ready,
            profile,
            fn_nvfp4_gemv,
            fn_nvfp4_gemv_scaled,
            fn_nvfp4_gate_up_swiglu,
            fn_q8_0_gemv,
            fn_q8_0_gemv_scaled,
            fn_q4_0_gemv,
            fn_q4_0_gemv_scaled,
            fn_f32_gemv,
            fn_f32_gemv_scaled,
            fn_rmsnorm,
            fn_swiglu,
            fn_geglu,
            fn_axpy,
            fn_zero_f32,
            fn_add_f32,
            fn_bw_copy,
            fn_iq1_s_gemv,
            fn_iq2_xxs_gemv,
            fn_iq2_xs_gemv,
            fn_iq2_s_gemv,
            fn_iq3_xxs_gemv,
            fn_iq3_s_gemv,
            fn_iq4_xs_gemv,
            fn_q2_k_gemv,
            fn_q4_k_gemv,
            fn_q5_k_gemv,
            fn_q6_k_gemv,
            fn_qk_norm_rope,
            fn_kv_push_f16,
            fn_flash_decode_gqa_f16,
            fn_add_rmsnorm,
            fn_qk_rope_kv_push_f16,
            fn_moe_gate_up,
            fn_moe_down_accum,
            fn_qkv,
            d_iq1s_grid,
            d_iq2xxs_grid,
            d_iq2xs_grid,
            d_iq2s_grid,
            d_iq3xxs_grid,
            d_iq3s_grid,
            d_ksigns_iq2xs,
            d_kvalues_iq4nl_f32,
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
            owns_mem: true,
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
                    CU_MEMHOSTALLOC_PORTABLE,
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
        if src.is_empty() {
            return Ok(());
        }
        self.bind_current()?;
        // Issue on compute_stream (CU_STREAM_NON_BLOCKING) so subsequent kernels on
        // compute_stream are strictly ordered after the H2D transfer completes.
        cu_check(
            unsafe {
                (self.drv.cu_memcpy_h_to_d_async)(
                    dst.ptr,
                    src.as_ptr() as *const c_void,
                    src.len(),
                    self.compute_stream,
                )
            },
            "cuMemcpyHtoDAsync(upload)",
        )?;
        self.sync_compute()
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

    /// Asynchronously upload raw bytes from a page-locked `PinnedHostBuffer` directly onto
    /// `compute_stream` (13+ GB/s PCIe DMA, strictly ordered before subsequent compute kernels).
    pub fn upload_bytes_compute_async(
        &self,
        dst: &DeviceBuffer,
        src: &PinnedHostBuffer,
        bytes: usize,
    ) -> Result<()> {
        if bytes == 0 {
            return Ok(());
        }
        self.bind_current()?;
        cu_check(
            unsafe {
                (self.drv.cu_memcpy_h_to_d_async)(
                    dst.ptr,
                    src.ptr as *const c_void,
                    bytes,
                    self.compute_stream,
                )
            },
            "cuMemcpyHtoDAsync(bytes_compute)",
        )
    }

    /// Asynchronously download raw bytes from `src` into a page-locked `PinnedHostBuffer`
    /// on `compute_stream` (13+ GB/s PCIe D2H DMA for fast Exclusive Victim Cache demotion!).
    pub fn download_bytes_compute_async(
        &self,
        src: &DeviceBuffer,
        dst: &mut PinnedHostBuffer,
        bytes: usize,
    ) -> Result<()> {
        if bytes == 0 {
            return Ok(());
        }
        self.bind_current()?;
        cu_check(
            unsafe {
                (self.drv.cu_memcpy_d_to_h_async)(
                    dst.ptr as *mut c_void,
                    src.ptr,
                    bytes,
                    self.compute_stream,
                )
            },
            "cuMemcpyDtoHAsync(bytes_compute)",
        )
    }

    pub fn download(&self, src: &DeviceBuffer, dst: &mut [u8]) -> Result<()> {
        if dst.is_empty() {
            return Ok(());
        }
        self.bind_current()?;
        cu_check(
            unsafe {
                (self.drv.cu_memcpy_d_to_h_async)(
                    dst.as_mut_ptr() as *mut c_void,
                    src.ptr,
                    dst.len(),
                    self.compute_stream,
                )
            },
            "cuMemcpyDtoHAsync(download)",
        )?;
        self.sync_compute()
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

    /// Asynchronously upload `count` f32 values from a page-locked `PinnedHostBuffer`
    /// to `dst` on `self.compute_stream` (zero host stall, ordered with subsequent kernels).
    pub fn upload_f32_compute_async(
        &self,
        dst: &DeviceBuffer,
        pinned: &PinnedHostBuffer,
        count: usize,
    ) -> Result<()> {
        let bytes = count * std::mem::size_of::<f32>();
        if bytes == 0 {
            return Ok(());
        }
        if bytes > pinned.len || bytes > dst.len {
            return Err(GravelError::Config(format!(
                "upload_f32_compute_async out of bounds: bytes={bytes}, pinned={}, dst={}",
                pinned.len, dst.len
            )));
        }
        self.bind_current()?;
        cu_check(
            unsafe {
                (self.drv.cu_memcpy_h_to_d_async)(
                    dst.ptr,
                    pinned.ptr as *const c_void,
                    bytes,
                    self.compute_stream,
                )
            },
            "cuMemcpyHtoDAsync(compute)",
        )
    }

    /// Asynchronously download `count` f32 values from `src` into a page-locked
    /// `PinnedHostBuffer` on `self.compute_stream` (caller calls `sync_compute()` before reading).
    pub fn download_f32_compute_async(
        &self,
        src: &DeviceBuffer,
        pinned: &mut PinnedHostBuffer,
        count: usize,
    ) -> Result<()> {
        let bytes = count * std::mem::size_of::<f32>();
        if bytes == 0 {
            return Ok(());
        }
        if bytes > pinned.len || bytes > src.len {
            return Err(GravelError::Config(format!(
                "download_f32_compute_async out of bounds: bytes={bytes}, pinned={}, src={}",
                pinned.len, src.len
            )));
        }
        self.bind_current()?;
        cu_check(
            unsafe {
                (self.drv.cu_memcpy_d_to_h_async)(
                    pinned.ptr as *mut c_void,
                    src.ptr,
                    bytes,
                    self.compute_stream,
                )
            },
            "cuMemcpyDtoHAsync(compute)",
        )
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

    /// Zero-copy async H2D from a page-locked raw pointer (e.g. inside `PinnedRamPool`)
    /// onto either `dma_stream` (for concurrent PCIe DMA + GPU compute overlap) or `compute_stream`.
    ///
    /// # Safety
    /// `src_pinned` must point to at least `bytes` valid bytes inside a CUDA-pinned allocation
    /// that remains unmodified until the target stream finishes the transfer.
    pub unsafe fn upload_pinned_ptr_async(
        &self,
        dst: &DeviceBuffer,
        src_pinned: *const u8,
        bytes: usize,
        on_dma_stream: bool,
    ) -> Result<()> {
        if bytes == 0 {
            return Ok(());
        }
        self.bind_current()?;
        let stream = if on_dma_stream {
            self.dma_stream
        } else {
            self.compute_stream
        };
        cu_check(
            (self.drv.cu_memcpy_h_to_d_async)(
                dst.ptr,
                src_pinned as *const c_void,
                bytes,
                stream,
            ),
            "cuMemcpyHtoDAsync(pinned_ptr)",
        )
    }

    /// GPU-side hardware dependency: make `compute_stream` wait for all prior work on `dma_stream`
    /// with ZERO CPU synchronization or WDDM fence stall!
    pub fn sync_dma_into_compute(&self) -> Result<()> {
        self.bind_current()?;
        cu_check(
            unsafe { (self.drv.cu_event_record)(self.ev_dma_done, self.dma_stream) },
            "cuEventRecord(dma_done)",
        )?;
        cu_check(
            unsafe { (self.drv.cu_stream_wait_event)(self.compute_stream, self.ev_dma_done, 0) },
            "cuStreamWaitEvent(compute<-dma)",
        )
    }

    /// GPU-side hardware dependency: make `dma_stream` wait for all prior work on `compute_stream`
    /// with ZERO CPU synchronization or WDDM fence stall!
    pub fn sync_compute_into_dma(&self) -> Result<()> {
        self.bind_current()?;
        cu_check(
            unsafe { (self.drv.cu_event_record)(self.ev_compute_done, self.compute_stream) },
            "cuEventRecord(compute_done)",
        )?;
        cu_check(
            unsafe { (self.drv.cu_stream_wait_event)(self.dma_stream, self.ev_compute_done, 0) },
            "cuStreamWaitEvent(dma<-compute)",
        )
    }

    /// Record an early-wakeup event on `compute_stream` right after `d_router` D2H DMA is queued
    /// (BEFORE queuing Shared Expert!), so CPU wakes up as soon as `router_logits` arrive while
    /// the GPU executes Shared Expert concurrently!
    pub fn record_router_ready(&self) -> Result<()> {
        self.bind_current()?;
        cu_check(
            unsafe { (self.drv.cu_event_record)(self.ev_router_ready, self.compute_stream) },
            "cuEventRecord(router_ready)",
        )
    }

    /// Wait for `ev_router_ready` (wakes CPU as soon as router logits D2H finishes, WITHOUT
    /// waiting for subsequent Shared Expert kernels already queued on `compute_stream`!).
    pub fn sync_router_ready(&self) -> Result<()> {
        self.bind_current()?;
        cu_check(
            unsafe { (self.drv.cu_event_synchronize)(self.ev_router_ready) },
            "cuEventSynchronize(router_ready)",
        )
    }

    /// Launch Blackwell NVFP4 GEMV on `compute_stream` (4 warps/block = 128 threads).
    pub fn launch_nvfp4_gemv(
        &self,
        w: &DeviceBuffer,
        x: &DeviceBuffer,
        y: &DeviceBuffer,
        rows: u32,
        cols: u32,
    ) -> Result<()> {
        if rows == 0 {
            return Ok(());
        }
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
        let blocks = rows.div_ceil(4);
        cu_check(
            unsafe {
                (self.drv.cu_launch_kernel)(
                    self.fn_nvfp4_gemv,
                    blocks, 1, 1,
                    128, 1, 1,
                    0,
                    self.compute_stream,
                    params.as_mut_ptr(),
                    ptr::null_mut(),
                )
            },
            "launch_nvfp4_gemv",
        )
    }

    /// Launch scaled Blackwell NVFP4 GEMV (`y[row] = scale * dot(W[row], x)`) on `compute_stream`.
    pub fn launch_nvfp4_gemv_scaled(
        &self,
        w: &DeviceBuffer,
        x: &DeviceBuffer,
        y: &DeviceBuffer,
        rows: u32,
        cols: u32,
        scale: f32,
    ) -> Result<()> {
        if rows == 0 {
            return Ok(());
        }
        self.bind_current()?;
        let mut w_ptr = w.ptr;
        let mut x_ptr = x.ptr;
        let mut y_ptr = y.ptr;
        let mut r = rows;
        let mut c = cols;
        let mut s = scale;
        let mut params: [*mut c_void; 6] = [
            &mut w_ptr as *mut _ as *mut c_void,
            &mut x_ptr as *mut _ as *mut c_void,
            &mut y_ptr as *mut _ as *mut c_void,
            &mut r as *mut _ as *mut c_void,
            &mut c as *mut _ as *mut c_void,
            &mut s as *mut _ as *mut c_void,
        ];
        let blocks = rows.div_ceil(4);
        cu_check(
            unsafe {
                (self.drv.cu_launch_kernel)(
                    self.fn_nvfp4_gemv_scaled,
                    blocks, 1, 1,
                    128, 1, 1,
                    0,
                    self.compute_stream,
                    params.as_mut_ptr(),
                    ptr::null_mut(),
                )
            },
            "launch_nvfp4_gemv_scaled",
        )
    }

    /// Launch fused NVFP4 Gate+Up GEMV + scaled SwiGLU on `compute_stream`:
    /// `out[row] = SiLU(scale_gate * (W_gate * x)) * (scale_up * (W_up * x))`
    /// in a single kernel launch with zero intermediate GDDR7 writes.
    #[allow(clippy::too_many_arguments)]
    pub fn launch_nvfp4_gate_up_swiglu(
        &self,
        w_gate: &DeviceBuffer,
        w_up: &DeviceBuffer,
        x: &DeviceBuffer,
        out: &DeviceBuffer,
        rows: u32,
        cols: u32,
        scale_gate: f32,
        scale_up: f32,
    ) -> Result<()> {
        if rows == 0 {
            return Ok(());
        }
        self.bind_current()?;
        let mut wg_ptr = w_gate.ptr;
        let mut wu_ptr = w_up.ptr;
        let mut x_ptr = x.ptr;
        let mut o_ptr = out.ptr;
        let mut r = rows;
        let mut c = cols;
        let mut sg = scale_gate;
        let mut su = scale_up;
        let mut params: [*mut c_void; 8] = [
            &mut wg_ptr as *mut _ as *mut c_void,
            &mut wu_ptr as *mut _ as *mut c_void,
            &mut x_ptr as *mut _ as *mut c_void,
            &mut o_ptr as *mut _ as *mut c_void,
            &mut r as *mut _ as *mut c_void,
            &mut c as *mut _ as *mut c_void,
            &mut sg as *mut _ as *mut c_void,
            &mut su as *mut _ as *mut c_void,
        ];
        let blocks = rows.div_ceil(4);
        cu_check(
            unsafe {
                (self.drv.cu_launch_kernel)(
                    self.fn_nvfp4_gate_up_swiglu,
                    blocks, 1, 1,
                    128, 1, 1,
                    0,
                    self.compute_stream,
                    params.as_mut_ptr(),
                    ptr::null_mut(),
                )
            },
            "launch_nvfp4_gate_up_swiglu",
        )
    }

    /// Launch GGUF Q8_0 GEMV on `compute_stream` (4 warps/block = 128 threads).
    pub fn launch_q8_0_gemv(
        &self,
        w: &DeviceBuffer,
        x: &DeviceBuffer,
        y: &DeviceBuffer,
        rows: u32,
        cols: u32,
    ) -> Result<()> {
        if rows == 0 {
            return Ok(());
        }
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
        let blocks = rows.div_ceil(4);
        cu_check(
            unsafe {
                (self.drv.cu_launch_kernel)(
                    self.fn_q8_0_gemv,
                    blocks, 1, 1,
                    128, 1, 1,
                    0,
                    self.compute_stream,
                    params.as_mut_ptr(),
                    ptr::null_mut(),
                )
            },
            "launch_q8_0_gemv",
        )
    }

    /// Launch scaled GGUF Q8_0 GEMV (`y[row] = scale * dot(W[row], x)`) on `compute_stream`.
    pub fn launch_q8_0_gemv_scaled(
        &self,
        w: &DeviceBuffer,
        x: &DeviceBuffer,
        y: &DeviceBuffer,
        rows: u32,
        cols: u32,
        scale: f32,
    ) -> Result<()> {
        if rows == 0 {
            return Ok(());
        }
        self.bind_current()?;
        let mut w_ptr = w.ptr;
        let mut x_ptr = x.ptr;
        let mut y_ptr = y.ptr;
        let mut r = rows;
        let mut c = cols;
        let mut s = scale;
        let mut params: [*mut c_void; 6] = [
            &mut w_ptr as *mut _ as *mut c_void,
            &mut x_ptr as *mut _ as *mut c_void,
            &mut y_ptr as *mut _ as *mut c_void,
            &mut r as *mut _ as *mut c_void,
            &mut c as *mut _ as *mut c_void,
            &mut s as *mut _ as *mut c_void,
        ];
        let blocks = rows.div_ceil(4);
        cu_check(
            unsafe {
                (self.drv.cu_launch_kernel)(
                    self.fn_q8_0_gemv_scaled,
                    blocks, 1, 1,
                    128, 1, 1,
                    0,
                    self.compute_stream,
                    params.as_mut_ptr(),
                    ptr::null_mut(),
                )
            },
            "launch_q8_0_gemv_scaled",
        )
    }

    /// Launch GGUF Q4_0 GEMV on `compute_stream` (4 warps/block = 128 threads).
    pub fn launch_q4_0_gemv(
        &self,
        w: &DeviceBuffer,
        x: &DeviceBuffer,
        y: &DeviceBuffer,
        rows: u32,
        cols: u32,
    ) -> Result<()> {
        if rows == 0 {
            return Ok(());
        }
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
        let blocks = rows.div_ceil(4);
        cu_check(
            unsafe {
                (self.drv.cu_launch_kernel)(
                    self.fn_q4_0_gemv,
                    blocks, 1, 1,
                    128, 1, 1,
                    0,
                    self.compute_stream,
                    params.as_mut_ptr(),
                    ptr::null_mut(),
                )
            },
            "launch_q4_0_gemv",
        )
    }

    /// Launch scaled GGUF Q4_0 GEMV (`y[row] = scale * dot(W[row], x)`) on `compute_stream`.
    pub fn launch_q4_0_gemv_scaled(
        &self,
        w: &DeviceBuffer,
        x: &DeviceBuffer,
        y: &DeviceBuffer,
        rows: u32,
        cols: u32,
        scale: f32,
    ) -> Result<()> {
        if rows == 0 {
            return Ok(());
        }
        self.bind_current()?;
        let mut w_ptr = w.ptr;
        let mut x_ptr = x.ptr;
        let mut y_ptr = y.ptr;
        let mut r = rows;
        let mut c = cols;
        let mut s = scale;
        let mut params: [*mut c_void; 6] = [
            &mut w_ptr as *mut _ as *mut c_void,
            &mut x_ptr as *mut _ as *mut c_void,
            &mut y_ptr as *mut _ as *mut c_void,
            &mut r as *mut _ as *mut c_void,
            &mut c as *mut _ as *mut c_void,
            &mut s as *mut _ as *mut c_void,
        ];
        let blocks = rows.div_ceil(4);
        cu_check(
            unsafe {
                (self.drv.cu_launch_kernel)(
                    self.fn_q4_0_gemv_scaled,
                    blocks, 1, 1,
                    128, 1, 1,
                    0,
                    self.compute_stream,
                    params.as_mut_ptr(),
                    ptr::null_mut(),
                )
            },
            "launch_q4_0_gemv_scaled",
        )
    }

    /// Launch FP32 GEMV on `compute_stream` (4 warps/block = 128 threads).
    pub fn launch_f32_gemv(
        &self,
        w: &DeviceBuffer,
        x: &DeviceBuffer,
        y: &DeviceBuffer,
        rows: u32,
        cols: u32,
    ) -> Result<()> {
        if rows == 0 {
            return Ok(());
        }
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
        let blocks = rows.div_ceil(4);
        cu_check(
            unsafe {
                (self.drv.cu_launch_kernel)(
                    self.fn_f32_gemv,
                    blocks, 1, 1,
                    128, 1, 1,
                    0,
                    self.compute_stream,
                    params.as_mut_ptr(),
                    ptr::null_mut(),
                )
            },
            "launch_f32_gemv",
        )
    }

    /// Launch scaled FP32 GEMV (`y[row] = scale * dot(W[row], x)`) on `compute_stream`.
    pub fn launch_f32_gemv_scaled(
        &self,
        w: &DeviceBuffer,
        x: &DeviceBuffer,
        y: &DeviceBuffer,
        rows: u32,
        cols: u32,
        scale: f32,
    ) -> Result<()> {
        if rows == 0 {
            return Ok(());
        }
        self.bind_current()?;
        let mut w_ptr = w.ptr;
        let mut x_ptr = x.ptr;
        let mut y_ptr = y.ptr;
        let mut r = rows;
        let mut c = cols;
        let mut s = scale;
        let mut params: [*mut c_void; 6] = [
            &mut w_ptr as *mut _ as *mut c_void,
            &mut x_ptr as *mut _ as *mut c_void,
            &mut y_ptr as *mut _ as *mut c_void,
            &mut r as *mut _ as *mut c_void,
            &mut c as *mut _ as *mut c_void,
            &mut s as *mut _ as *mut c_void,
        ];
        let blocks = rows.div_ceil(4);
        cu_check(
            unsafe {
                (self.drv.cu_launch_kernel)(
                    self.fn_f32_gemv_scaled,
                    blocks, 1, 1,
                    128, 1, 1,
                    0,
                    self.compute_stream,
                    params.as_mut_ptr(),
                    ptr::null_mut(),
                )
            },
            "launch_f32_gemv_scaled",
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
        if n == 0 {
            return Ok(());
        }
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

    /// Launch fused GeGLU (`out[i] = gelu_tanh(gate[i]) * up[i]`) on `compute_stream`.
    pub fn launch_geglu(
        &self,
        gate: &DeviceBuffer,
        up: &DeviceBuffer,
        out: &DeviceBuffer,
        n: u32,
    ) -> Result<()> {
        if n == 0 {
            return Ok(());
        }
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
                    self.fn_geglu,
                    blocks, 1, 1,
                    threads, 1, 1,
                    0,
                    self.compute_stream,
                    params.as_mut_ptr(),
                    ptr::null_mut(),
                )
            },
            "launch_geglu",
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
        if n == 0 {
            return Ok(());
        }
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

    /// Launch fast GPU FP32 zero-fill (`dst[i] = 0.0`) on `compute_stream`.
    pub fn launch_zero_f32(&self, dst: &DeviceBuffer, n: u32) -> Result<()> {
        if n == 0 {
            return Ok(());
        }
        self.bind_current()?;
        let mut d_ptr = dst.ptr;
        let mut n_val = n;
        let mut params: [*mut c_void; 2] = [
            &mut d_ptr as *mut _ as *mut c_void,
            &mut n_val as *mut _ as *mut c_void,
        ];
        let threads = 256u32;
        let blocks = n.div_ceil(threads);
        cu_check(
            unsafe {
                (self.drv.cu_launch_kernel)(
                    self.fn_zero_f32,
                    blocks, 1, 1,
                    threads, 1, 1,
                    0,
                    self.compute_stream,
                    params.as_mut_ptr(),
                    ptr::null_mut(),
                )
            },
            "launch_zero_f32",
        )
    }

    /// Launch elementwise FP32 add (`dst[i] += src[i]`) on `compute_stream`.
    pub fn launch_add_f32(
        &self,
        dst: &DeviceBuffer,
        src: &DeviceBuffer,
        n: u32,
    ) -> Result<()> {
        if n == 0 {
            return Ok(());
        }
        self.bind_current()?;
        let mut d_ptr = dst.ptr;
        let mut s_ptr = src.ptr;
        let mut n_val = n;
        let mut params: [*mut c_void; 3] = [
            &mut d_ptr as *mut _ as *mut c_void,
            &mut s_ptr as *mut _ as *mut c_void,
            &mut n_val as *mut _ as *mut c_void,
        ];
        let threads = 256u32;
        let blocks = n.div_ceil(threads);
        cu_check(
            unsafe {
                (self.drv.cu_launch_kernel)(
                    self.fn_add_f32,
                    blocks, 1, 1,
                    threads, 1, 1,
                    0,
                    self.compute_stream,
                    params.as_mut_ptr(),
                    ptr::null_mut(),
                )
            },
            "launch_add_f32",
        )
    }

    /// Returns true if Gravel has a native batched multi-expert GPU kernel (`gate_up` & `down_accum`)
    /// for `(dtype, cols)`.
    #[inline]
    pub fn supports_batched_moe_dtype(dtype: DType, cols: usize) -> bool {
        Self::moe_dtype_index(dtype).is_some() && cols >= 256 && cols % 256 == 0
    }

    #[inline]
    fn moe_dtype_index(dtype: DType) -> Option<usize> {
        match dtype {
            DType::IQ1S => Some(0),
            DType::IQ2XXS => Some(1),
            DType::IQ2XS => Some(2),
            DType::IQ2S => Some(3),
            DType::IQ3XXS => Some(4),
            DType::IQ3S => Some(5),
            DType::IQ4XS => Some(6),
            DType::Q2_K => Some(7),
            DType::Q4_K => Some(8),
            DType::Q5_K => Some(9),
            DType::Q6_K => Some(10),
            _ => None,
        }
    }

    #[inline]
    fn moe_dtype_tables(&self, dtype: DType) -> (u8, u64, u64) {
        match dtype {
            DType::IQ1S => (1, self.d_iq1s_grid.ptr, 0),
            DType::IQ2XXS => (2, self.d_iq2xxs_grid.ptr, self.d_ksigns_iq2xs.ptr),
            DType::IQ2XS => (2, self.d_iq2xs_grid.ptr, self.d_ksigns_iq2xs.ptr),
            DType::IQ2S => (1, self.d_iq2s_grid.ptr, 0),
            DType::IQ3XXS => (2, self.d_iq3xxs_grid.ptr, self.d_ksigns_iq2xs.ptr),
            DType::IQ3S => (1, self.d_iq3s_grid.ptr, 0),
            DType::IQ4XS => (1, self.d_kvalues_iq4nl_f32.ptr, 0),
            _ => (0, 0, 0),
        }
    }

    /// Launch fused Q+K+V GEMV in ONE single kernel launch sharing `x` in L1/L2 cache!
    #[allow(clippy::too_many_arguments)]
    pub fn launch_qkv_batched(
        &self,
        dtype: DType,
        wq: &DeviceBuffer,
        wk: &DeviceBuffer,
        wv: &DeviceBuffer,
        x: &DeviceBuffer,
        yq: &DeviceBuffer,
        yk: &DeviceBuffer,
        yv: &DeviceBuffer,
        q_rows: u32,
        kv_rows: u32,
        cols: u32,
    ) -> Result<()> {
        let total_rows = q_rows + 2 * kv_rows;
        if total_rows == 0 {
            return Ok(());
        }
        let idx = Self::moe_dtype_index(dtype).ok_or_else(|| {
            GravelError::UnsupportedQuant(format!("no fused QKV kernel for {:?}", dtype))
        })?;
        if cols < 256 || cols % 256 != 0 {
            return Err(GravelError::UnsupportedQuant(format!(
                "fused QKV kernel for {:?} requires cols % 256 == 0, got cols={cols}",
                dtype
            )));
        }
        self.bind_current()?;
        let mut wq_p = wq.ptr;
        let mut wk_p = wk.ptr;
        let mut wv_p = wv.ptr;
        let mut x_p = x.ptr;
        let mut yq_p = yq.ptr;
        let mut yk_p = yk.ptr;
        let mut yv_p = yv.ptr;
        let mut qr = q_rows;
        let mut kvr = kv_rows;
        let mut c = cols;
        let (_nt, mut t1, mut t2) = self.moe_dtype_tables(dtype);
        let mut params: [*mut c_void; 12] = [
            &mut wq_p as *mut _ as *mut c_void,
            &mut wk_p as *mut _ as *mut c_void,
            &mut wv_p as *mut _ as *mut c_void,
            &mut x_p as *mut _ as *mut c_void,
            &mut yq_p as *mut _ as *mut c_void,
            &mut yk_p as *mut _ as *mut c_void,
            &mut yv_p as *mut _ as *mut c_void,
            &mut qr as *mut _ as *mut c_void,
            &mut kvr as *mut _ as *mut c_void,
            &mut c as *mut _ as *mut c_void,
            &mut t1 as *mut _ as *mut c_void,
            &mut t2 as *mut _ as *mut c_void,
        ];
        let blocks = total_rows.div_ceil(4);
        cu_check(
            unsafe {
                (self.drv.cu_launch_kernel)(
                    self.fn_qkv[idx],
                    blocks, 1, 1,
                    128, 1, 1,
                    0,
                    self.compute_stream,
                    params.as_mut_ptr(),
                    ptr::null_mut(),
                )
            },
            "launch_qkv_batched",
        )
    }

    /// Launch fused QK-Norm + RoPE (for BOTH Q and K) + FP16 KV-Cache Push in ONE launch!
    #[allow(clippy::too_many_arguments)]
    pub fn launch_qk_rope_kv_push_f16(
        &self,
        q: &DeviceBuffer,
        k: &DeviceBuffer,
        v: &DeviceBuffer,
        q_norm: Option<&DeviceBuffer>,
        k_norm: Option<&DeviceBuffer>,
        k_cache: &DeviceBuffer,
        v_cache: &DeviceBuffer,
        n_heads: u32,
        n_kv_heads: u32,
        head_dim: u32,
        rotary_dim: u32,
        pos: u32,
        slot: u32,
        eps: f32,
        norm_offset: f32,
        rope_theta: f32,
        apply_rope: bool,
        is_neox: bool,
    ) -> Result<()> {
        let total_heads = n_heads + n_kv_heads;
        if total_heads == 0 {
            return Ok(());
        }
        self.bind_current()?;
        let mut qp = q.ptr;
        let mut kp = k.ptr;
        let mut vp = v.ptr;
        let mut qnp = q_norm.map(|b| b.ptr).unwrap_or(0);
        let mut knp = k_norm.map(|b| b.ptr).unwrap_or(0);
        let mut kcp = k_cache.ptr;
        let mut vcp = v_cache.ptr;
        let mut nh = n_heads;
        let mut nkv = n_kv_heads;
        let mut hd = head_dim;
        let mut rd = rotary_dim;
        let mut p = pos;
        let mut sl = slot;
        let mut e = eps;
        let mut no = norm_offset;
        let mut th = rope_theta;
        let mut fl: u32 = (apply_rope as u32) | ((is_neox as u32) << 1);
        let mut params: [*mut c_void; 17] = [
            &mut qp as *mut _ as *mut c_void,
            &mut kp as *mut _ as *mut c_void,
            &mut vp as *mut _ as *mut c_void,
            &mut qnp as *mut _ as *mut c_void,
            &mut knp as *mut _ as *mut c_void,
            &mut kcp as *mut _ as *mut c_void,
            &mut vcp as *mut _ as *mut c_void,
            &mut nh as *mut _ as *mut c_void,
            &mut nkv as *mut _ as *mut c_void,
            &mut hd as *mut _ as *mut c_void,
            &mut rd as *mut _ as *mut c_void,
            &mut p as *mut _ as *mut c_void,
            &mut sl as *mut _ as *mut c_void,
            &mut e as *mut _ as *mut c_void,
            &mut no as *mut _ as *mut c_void,
            &mut th as *mut _ as *mut c_void,
            &mut fl as *mut _ as *mut c_void,
        ];
        cu_check(
            unsafe {
                (self.drv.cu_launch_kernel)(
                    self.fn_qk_rope_kv_push_f16,
                    total_heads, 1, 1,
                    32, 1, 1,
                    0,
                    self.compute_stream,
                    params.as_mut_ptr(),
                    ptr::null_mut(),
                )
            },
            "launch_qk_rope_kv_push_f16",
        )
    }

    /// Launch 4-warp (128-thread) fused Residual-Add + RMSNorm on `compute_stream`:
    /// `if let Some(r) = res { hidden += r; }`
    /// `out = rmsnorm(hidden, w, eps, offset)`
    #[allow(clippy::too_many_arguments)]
    pub fn launch_add_rmsnorm(
        &self,
        hidden: &DeviceBuffer,
        res: Option<&DeviceBuffer>,
        w: &DeviceBuffer,
        out: &DeviceBuffer,
        n: u32,
        eps: f32,
        offset: f32,
    ) -> Result<()> {
        if n == 0 {
            return Ok(());
        }
        self.bind_current()?;
        let mut h_ptr = hidden.ptr;
        let mut r_ptr = res.map(|b| b.ptr).unwrap_or(0);
        let mut w_ptr = w.ptr;
        let mut o_ptr = out.ptr;
        let mut n_val = n;
        let mut eps_val = eps;
        let mut off_val = offset;
        let mut params: [*mut c_void; 7] = [
            &mut h_ptr as *mut _ as *mut c_void,
            &mut r_ptr as *mut _ as *mut c_void,
            &mut w_ptr as *mut _ as *mut c_void,
            &mut o_ptr as *mut _ as *mut c_void,
            &mut n_val as *mut _ as *mut c_void,
            &mut eps_val as *mut _ as *mut c_void,
            &mut off_val as *mut _ as *mut c_void,
        ];
        cu_check(
            unsafe {
                (self.drv.cu_launch_kernel)(
                    self.fn_add_rmsnorm,
                    1, 1, 1,
                    128, 1, 1,
                    0,
                    self.compute_stream,
                    params.as_mut_ptr(),
                    ptr::null_mut(),
                )
            },
            "launch_add_rmsnorm",
        )
    }

    /// Launch batched multi-expert Gate+Up GEMV for `1 <= k <= 8` experts in ONE kernel launch!
    /// Writes `g_out[e * rows .. (e+1) * rows]` and `u_out[e * rows .. (e+1) * rows]`.
    #[allow(clippy::too_many_arguments)]
    pub fn launch_moe_gate_up_batched(
        &self,
        dtype: DType,
        gate_ptrs: &[u64],
        up_ptrs: &[u64],
        x: &DeviceBuffer,
        g_out: &DeviceBuffer,
        u_out: &DeviceBuffer,
        rows: u32,
        cols: u32,
        scale: f32,
    ) -> Result<()> {
        let k = gate_ptrs.len();
        if k == 0 || rows == 0 {
            return Ok(());
        }
        if k > 8 || up_ptrs.len() != k {
            return Err(GravelError::Config(format!(
                "launch_moe_gate_up_batched expects 1..=8 matched gate/up pointers, got {}/{}",
                k,
                up_ptrs.len()
            )));
        }
        let idx = Self::moe_dtype_index(dtype).ok_or_else(|| {
            GravelError::UnsupportedQuant(format!("no batched MoE kernel for {:?}", dtype))
        })?;
        if cols < 256 || cols % 256 != 0 {
            return Err(GravelError::UnsupportedQuant(format!(
                "batched MoE kernel for {:?} requires cols % 256 == 0, got cols={cols}",
                dtype
            )));
        }
        self.bind_current()?;
        let mut gp = [0u64; 8];
        let mut up = [0u64; 8];
        for i in 0..k {
            gp[i] = gate_ptrs[i];
            up[i] = up_ptrs[i];
        }
        let mut x_ptr = x.ptr;
        let mut go_ptr = g_out.ptr;
        let mut uo_ptr = u_out.ptr;
        let mut r = rows;
        let mut c = cols;
        let mut sc = scale;
        let (_n_t, mut t1, mut t2) = self.moe_dtype_tables(dtype);

        let mut params: [*mut c_void; 24] = [
            &mut gp[0] as *mut _ as *mut c_void,
            &mut gp[1] as *mut _ as *mut c_void,
            &mut gp[2] as *mut _ as *mut c_void,
            &mut gp[3] as *mut _ as *mut c_void,
            &mut gp[4] as *mut _ as *mut c_void,
            &mut gp[5] as *mut _ as *mut c_void,
            &mut gp[6] as *mut _ as *mut c_void,
            &mut gp[7] as *mut _ as *mut c_void,
            &mut up[0] as *mut _ as *mut c_void,
            &mut up[1] as *mut _ as *mut c_void,
            &mut up[2] as *mut _ as *mut c_void,
            &mut up[3] as *mut _ as *mut c_void,
            &mut up[4] as *mut _ as *mut c_void,
            &mut up[5] as *mut _ as *mut c_void,
            &mut up[6] as *mut _ as *mut c_void,
            &mut up[7] as *mut _ as *mut c_void,
            &mut x_ptr as *mut _ as *mut c_void,
            &mut go_ptr as *mut _ as *mut c_void,
            &mut uo_ptr as *mut _ as *mut c_void,
            &mut r as *mut _ as *mut c_void,
            &mut c as *mut _ as *mut c_void,
            &mut sc as *mut _ as *mut c_void,
            &mut t1 as *mut _ as *mut c_void,
            &mut t2 as *mut _ as *mut c_void,
        ];
        let blocks_x = rows.div_ceil(4);
        cu_check(
            unsafe {
                (self.drv.cu_launch_kernel)(
                    self.fn_moe_gate_up[idx],
                    blocks_x,
                    k as u32,
                    2,
                    128,
                    1,
                    1,
                    0,
                    self.compute_stream,
                    params.as_mut_ptr(),
                    ptr::null_mut(),
                )
            },
            "launch_moe_gate_up_batched",
        )
    }

    /// Launch batched multi-expert Down GEMV + router weighting + optional `accum` load +
    /// optional direct residual add into `hidden` in ONE kernel launch (`1 <= k <= 8`).
    ///
    /// Modes:
    /// - `hidden = None, accum = Some(a)`: `a[row] += sum_e rw[e] * dot(D_e[row], x_batch[e])`
    /// - `hidden = Some(h), accum = Some(a)`: `h[row] += a[row] + sum_e rw[e] * dot(D_e[row], x_batch[e])`
    /// - `hidden = Some(h), accum = None`: `h[row] += sum_e rw[e] * dot(D_e[row], x_batch[e])`
    #[allow(clippy::too_many_arguments)]
    pub fn launch_moe_down_accum_batched(
        &self,
        dtype: DType,
        down_ptrs: &[u64],
        router_weights: &[f32],
        x_batch: &DeviceBuffer,
        accum: Option<&DeviceBuffer>,
        hidden: Option<&DeviceBuffer>,
        rows: u32,
        cols: u32,
    ) -> Result<()> {
        let k = down_ptrs.len();
        if k == 0 || rows == 0 {
            return Ok(());
        }
        if k > 8 || router_weights.len() != k {
            return Err(GravelError::Config(format!(
                "launch_moe_down_accum_batched expects 1..=8 matched down/rw entries, got {}/{}",
                k,
                router_weights.len()
            )));
        }
        if accum.is_none() && hidden.is_none() {
            return Err(GravelError::Config(
                "launch_moe_down_accum_batched requires accum or hidden".into(),
            ));
        }
        let idx = Self::moe_dtype_index(dtype).ok_or_else(|| {
            GravelError::UnsupportedQuant(format!("no batched MoE kernel for {:?}", dtype))
        })?;
        if cols < 256 || cols % 256 != 0 {
            return Err(GravelError::UnsupportedQuant(format!(
                "batched MoE kernel for {:?} requires cols % 256 == 0, got cols={cols}",
                dtype
            )));
        }
        self.bind_current()?;
        let mut dp = [0u64; 8];
        let mut rw = [0.0f32; 8];
        for i in 0..k {
            dp[i] = down_ptrs[i];
            rw[i] = router_weights[i];
        }
        let mut xb_ptr = x_batch.ptr;
        let mut acc_ptr = accum.map(|b| b.ptr).unwrap_or(0);
        let mut hid_ptr = hidden.map(|b| b.ptr).unwrap_or(0);
        let mut r = rows;
        let mut c = cols;
        let mut k_val = k as u32;
        let (_n_t, mut t1, mut t2) = self.moe_dtype_tables(dtype);

        let mut params: [*mut c_void; 24] = [
            &mut dp[0] as *mut _ as *mut c_void,
            &mut dp[1] as *mut _ as *mut c_void,
            &mut dp[2] as *mut _ as *mut c_void,
            &mut dp[3] as *mut _ as *mut c_void,
            &mut dp[4] as *mut _ as *mut c_void,
            &mut dp[5] as *mut _ as *mut c_void,
            &mut dp[6] as *mut _ as *mut c_void,
            &mut dp[7] as *mut _ as *mut c_void,
            &mut rw[0] as *mut _ as *mut c_void,
            &mut rw[1] as *mut _ as *mut c_void,
            &mut rw[2] as *mut _ as *mut c_void,
            &mut rw[3] as *mut _ as *mut c_void,
            &mut rw[4] as *mut _ as *mut c_void,
            &mut rw[5] as *mut _ as *mut c_void,
            &mut rw[6] as *mut _ as *mut c_void,
            &mut rw[7] as *mut _ as *mut c_void,
            &mut xb_ptr as *mut _ as *mut c_void,
            &mut acc_ptr as *mut _ as *mut c_void,
            &mut hid_ptr as *mut _ as *mut c_void,
            &mut r as *mut _ as *mut c_void,
            &mut c as *mut _ as *mut c_void,
            &mut k_val as *mut _ as *mut c_void,
            &mut t1 as *mut _ as *mut c_void,
            &mut t2 as *mut _ as *mut c_void,
        ];
        let blocks_x = rows.div_ceil(4);
        cu_check(
            unsafe {
                (self.drv.cu_launch_kernel)(
                    self.fn_moe_down_accum[idx],
                    blocks_x,
                    1,
                    1,
                    128,
                    1,
                    1,
                    0,
                    self.compute_stream,
                    params.as_mut_ptr(),
                    ptr::null_mut(),
                )
            },
            "launch_moe_down_accum_batched",
        )
    }

    /// Returns true if Gravel has a native zero-transcode Blackwell PTX GPU kernel
    /// for `(dtype, cols)` (meaning raw GGUF bytes can be DMA'd directly to VRAM!).
    #[inline]
    pub fn supports_native_gpu_dtype(dtype: DType, cols: usize) -> bool {
        match dtype {
            DType::NVFP4 | DType::Q8_0 | DType::Q4_0 | DType::F32 => true,
            DType::IQ1S
            | DType::IQ2XXS
            | DType::IQ2XS
            | DType::IQ2S
            | DType::IQ3XXS
            | DType::IQ3S
            | DType::IQ4XS
            | DType::Q2_K
            | DType::Q4_K
            | DType::Q5_K
            | DType::Q6_K => cols >= 256 && cols % 256 == 0,
            _ => false,
        }
    }

    /// Unified native GPU GEMV dispatcher (`y[row] = scale * dot(W[row], x)`) on `compute_stream`.
    /// Supports NVFP4, Q8_0, Q4_0, F32, and all 11 GGML 256-elem K-quant / IQ-quant formats
    /// with zero CPU transcoding!
    #[allow(clippy::too_many_arguments)]
    pub fn launch_gemv_native(
        &self,
        dtype: DType,
        w: &DeviceBuffer,
        x: &DeviceBuffer,
        y: &DeviceBuffer,
        rows: u32,
        cols: u32,
        scale: f32,
    ) -> Result<()> {
        if rows == 0 {
            return Ok(());
        }
        match dtype {
            DType::NVFP4 => return self.launch_nvfp4_gemv_scaled(w, x, y, rows, cols, scale),
            DType::Q8_0 => return self.launch_q8_0_gemv_scaled(w, x, y, rows, cols, scale),
            DType::Q4_0 => return self.launch_q4_0_gemv_scaled(w, x, y, rows, cols, scale),
            DType::F32 => return self.launch_f32_gemv_scaled(w, x, y, rows, cols, scale),
            _ => {}
        }
        if cols < 256 || cols % 256 != 0 {
            return Err(GravelError::UnsupportedQuant(format!(
                "native GGML GPU kernel for {:?} requires cols % 256 == 0, got cols={cols}",
                dtype
            )));
        }
        self.bind_current()?;
        let mut w_ptr = w.ptr;
        let mut x_ptr = x.ptr;
        let mut y_ptr = y.ptr;
        let mut r = rows;
        let mut c = cols;
        let mut s = scale;
        let (func, mut t1, mut t2, op) = match dtype {
            DType::IQ1S => (self.fn_iq1_s_gemv, self.d_iq1s_grid.ptr, 0u64, "launch_iq1_s_gemv"),
            DType::IQ2XXS => (
                self.fn_iq2_xxs_gemv,
                self.d_iq2xxs_grid.ptr,
                self.d_ksigns_iq2xs.ptr,
                "launch_iq2_xxs_gemv",
            ),
            DType::IQ2XS => (
                self.fn_iq2_xs_gemv,
                self.d_iq2xs_grid.ptr,
                self.d_ksigns_iq2xs.ptr,
                "launch_iq2_xs_gemv",
            ),
            DType::IQ2S => (self.fn_iq2_s_gemv, self.d_iq2s_grid.ptr, 0u64, "launch_iq2_s_gemv"),
            DType::IQ3XXS => (
                self.fn_iq3_xxs_gemv,
                self.d_iq3xxs_grid.ptr,
                self.d_ksigns_iq2xs.ptr,
                "launch_iq3_xxs_gemv",
            ),
            DType::IQ3S => (self.fn_iq3_s_gemv, self.d_iq3s_grid.ptr, 0u64, "launch_iq3_s_gemv"),
            DType::IQ4XS => (
                self.fn_iq4_xs_gemv,
                self.d_kvalues_iq4nl_f32.ptr,
                0u64,
                "launch_iq4_xs_gemv",
            ),
            DType::Q2_K => (self.fn_q2_k_gemv, 0u64, 0u64, "launch_q2_k_gemv"),
            DType::Q4_K => (self.fn_q4_k_gemv, 0u64, 0u64, "launch_q4_k_gemv"),
            DType::Q5_K => (self.fn_q5_k_gemv, 0u64, 0u64, "launch_q5_k_gemv"),
            DType::Q6_K => (self.fn_q6_k_gemv, 0u64, 0u64, "launch_q6_k_gemv"),
            other => {
                return Err(GravelError::UnsupportedQuant(format!(
                    "no native GPU GEMV kernel for {:?}",
                    other
                )))
            }
        };
        let mut params: [*mut c_void; 8] = [
            &mut w_ptr as *mut _ as *mut c_void,
            &mut x_ptr as *mut _ as *mut c_void,
            &mut y_ptr as *mut _ as *mut c_void,
            &mut r as *mut _ as *mut c_void,
            &mut c as *mut _ as *mut c_void,
            &mut s as *mut _ as *mut c_void,
            &mut t1 as *mut _ as *mut c_void,
            &mut t2 as *mut _ as *mut c_void,
        ];
        let blocks = rows.div_ceil(4);
        cu_check(
            unsafe {
                (self.drv.cu_launch_kernel)(
                    func,
                    blocks, 1, 1,
                    128, 1, 1,
                    0,
                    self.compute_stream,
                    params.as_mut_ptr(),
                    ptr::null_mut(),
                )
            },
            op,
        )
    }

    /// Launch fused per-head QK-RMSNorm + RoPE (Interleaved or NeoX, optional NoPE) in-place on GPU.
    #[allow(clippy::too_many_arguments)]
    pub fn launch_qk_norm_rope(
        &self,
        vec: &DeviceBuffer,
        norm_w: Option<&DeviceBuffer>,
        n_heads: u32,
        head_dim: u32,
        rotary_dim: u32,
        pos: u32,
        eps: f32,
        norm_offset: f32,
        rope_theta: f32,
        apply_rope: bool,
        is_neox: bool,
    ) -> Result<()> {
        if n_heads == 0 || (norm_w.is_none() && !apply_rope) {
            return Ok(());
        }
        self.bind_current()?;
        let mut v_ptr = vec.ptr;
        let mut nw_ptr = norm_w.map(|b| b.ptr).unwrap_or(0);
        let mut nh = n_heads;
        let mut hd = head_dim;
        let mut rd = rotary_dim;
        let mut p = pos;
        let mut e = eps;
        let mut no = norm_offset;
        let mut th = rope_theta;
        let mut fl: u32 = (apply_rope as u32) | ((is_neox as u32) << 1);
        let mut params: [*mut c_void; 10] = [
            &mut v_ptr as *mut _ as *mut c_void,
            &mut nw_ptr as *mut _ as *mut c_void,
            &mut nh as *mut _ as *mut c_void,
            &mut hd as *mut _ as *mut c_void,
            &mut rd as *mut _ as *mut c_void,
            &mut p as *mut _ as *mut c_void,
            &mut e as *mut _ as *mut c_void,
            &mut no as *mut _ as *mut c_void,
            &mut th as *mut _ as *mut c_void,
            &mut fl as *mut _ as *mut c_void,
        ];
        cu_check(
            unsafe {
                (self.drv.cu_launch_kernel)(
                    self.fn_qk_norm_rope,
                    n_heads, 1, 1,
                    32, 1, 1,
                    0,
                    self.compute_stream,
                    params.as_mut_ptr(),
                    ptr::null_mut(),
                )
            },
            "launch_qk_norm_rope",
        )
    }

    /// Push FP32 K and V vectors into the per-layer FP16 GPU KV-cache ring buffer at `slot`.
    pub fn launch_kv_push_f16(
        &self,
        k: &DeviceBuffer,
        v: &DeviceBuffer,
        k_cache: &DeviceBuffer,
        v_cache: &DeviceBuffer,
        kv_dim: u32,
        slot: u32,
    ) -> Result<()> {
        if kv_dim == 0 {
            return Ok(());
        }
        self.bind_current()?;
        let mut kp = k.ptr;
        let mut vp = v.ptr;
        let mut kcp = k_cache.ptr;
        let mut vcp = v_cache.ptr;
        let mut kd = kv_dim;
        let mut sl = slot;
        let mut params: [*mut c_void; 6] = [
            &mut kp as *mut _ as *mut c_void,
            &mut vp as *mut _ as *mut c_void,
            &mut kcp as *mut _ as *mut c_void,
            &mut vcp as *mut _ as *mut c_void,
            &mut kd as *mut _ as *mut c_void,
            &mut sl as *mut _ as *mut c_void,
        ];
        let blocks = kv_dim.div_ceil(256);
        cu_check(
            unsafe {
                (self.drv.cu_launch_kernel)(
                    self.fn_kv_push_f16,
                    blocks, 1, 1,
                    256, 1, 1,
                    0,
                    self.compute_stream,
                    params.as_mut_ptr(),
                    ptr::null_mut(),
                )
            },
            "launch_kv_push_f16",
        )
    }

    /// Launch online Flash-Decode GQA on GPU against the per-layer FP16 KV-cache
    /// (with optional Flint 1.1 learned attention sinks). Supports any `head_dim <= 256`.
    #[allow(clippy::too_many_arguments)]
    pub fn launch_flash_decode_gqa_f16(
        &self,
        q: &DeviceBuffer,
        k_cache: &DeviceBuffer,
        v_cache: &DeviceBuffer,
        sinks: Option<&DeviceBuffer>,
        out: &DeviceBuffer,
        n_heads: u32,
        n_kv_heads: u32,
        head_dim: u32,
        max_slots: u32,
        start_pos: u32,
        seq_len: u32,
    ) -> Result<()> {
        if n_heads == 0 || head_dim == 0 {
            return Ok(());
        }
        self.bind_current()?;
        let mut qp = q.ptr;
        let mut kcp = k_cache.ptr;
        let mut vcp = v_cache.ptr;
        let mut sp = sinks.map(|b| b.ptr).unwrap_or(0);
        let mut op = out.ptr;
        let mut nh = n_heads;
        let mut nkv = n_kv_heads;
        let mut hd = head_dim;
        let mut ms = max_slots;
        let mut st = start_pos;
        let mut sl = seq_len;
        let mut inv_sd = 1.0f32 / (head_dim as f32).sqrt();
        let mut params: [*mut c_void; 12] = [
            &mut qp as *mut _ as *mut c_void,
            &mut kcp as *mut _ as *mut c_void,
            &mut vcp as *mut _ as *mut c_void,
            &mut sp as *mut _ as *mut c_void,
            &mut op as *mut _ as *mut c_void,
            &mut nh as *mut _ as *mut c_void,
            &mut nkv as *mut _ as *mut c_void,
            &mut hd as *mut _ as *mut c_void,
            &mut ms as *mut _ as *mut c_void,
            &mut st as *mut _ as *mut c_void,
            &mut sl as *mut _ as *mut c_void,
            &mut inv_sd as *mut _ as *mut c_void,
        ];
        cu_check(
            unsafe {
                (self.drv.cu_launch_kernel)(
                    self.fn_flash_decode_gqa_f16,
                    n_heads, 1, 1,
                    32, 1, 1,
                    0,
                    self.compute_stream,
                    params.as_mut_ptr(),
                    ptr::null_mut(),
                )
            },
            "launch_flash_decode_gqa_f16",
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
            let _ = (self.drv.cu_event_destroy)(self.ev_dma_done);
            let _ = (self.drv.cu_event_destroy)(self.ev_compute_done);
            let _ = (self.drv.cu_event_destroy)(self.ev_router_ready);
            let _ = (self.drv.cu_stream_destroy)(self.compute_stream);
            let _ = (self.drv.cu_stream_destroy)(self.dma_stream);
            let _ = (self.drv.cu_module_unload)(self.module);
            let _ = (self.drv.cu_module_unload)(self.ggml_module);
            let _ = (self.drv.cu_module_unload)(self.moe_module);
        }
    }
}

/// Owned GPU VRAM allocation (or non-owning sub-view into a pre-allocated VRAM arena).
pub struct DeviceBuffer {
    ctx_handle: Arc<CudaContextHandle>,
    pub ptr: CuDevicePtr,
    pub len: usize,
    owns_mem: bool,
}

unsafe impl Send for DeviceBuffer {}
unsafe impl Sync for DeviceBuffer {}

impl DeviceBuffer {
    /// Create a zero-cost non-owning sub-view into a pre-allocated VRAM slab.
    /// Caller must ensure the parent `DeviceBuffer` outlives all sub-views.
    pub fn sub_view(&self, byte_offset: usize, len: usize) -> Self {
        debug_assert!(byte_offset.saturating_add(len) <= self.len);
        Self {
            ctx_handle: Arc::clone(&self.ctx_handle),
            ptr: self.ptr + byte_offset as u64,
            len,
            owns_mem: false,
        }
    }
}

impl Drop for DeviceBuffer {
    fn drop(&mut self) {
        if self.owns_mem && self.ptr != 0 {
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

    pub fn as_f32_slice(&self) -> &[f32] {
        unsafe { std::slice::from_raw_parts(self.ptr as *const f32, self.len / 4) }
    }

    pub fn as_mut_f32_slice(&mut self) -> &mut [f32] {
        unsafe { std::slice::from_raw_parts_mut(self.ptr as *mut f32, self.len / 4) }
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
    use gravel_core::{
        dot_quantized_row, gelu_tanh, matvec_quantized_cpu, quantize_nvfp4, quantize_q4_0,
        quantize_q8_0, rmsnorm, silu, DType,
    };

    #[test]
    fn test_blackwell_cuda_kernels_against_cpu_oracle() {
        if CudaDriver::load().is_err() {
            eprintln!("Skipping GPU oracle test: no NVIDIA driver available");
            return;
        }
        let rt = BlackwellRuntime::new(0)
            .expect("BlackwellRuntime::new(0) should succeed when NVIDIA driver is present");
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
        rt.launch_nvfp4_gemv(&d_w, &d_x, &d_y, rows as u32, cols as u32)
            .unwrap();
        rt.sync_compute().unwrap();
        let mut y_gpu = vec![0.0f32; rows];
        rt.download_f32(&d_y, &mut y_gpu).unwrap();

        for r in 0..rows {
            let diff = (y_cpu[r] - y_gpu[r]).abs();
            assert!(
                diff < 1e-3,
                "NVFP4 GPU/CPU mismatch at row {r}: cpu={} gpu={}",
                y_cpu[r],
                y_gpu[r]
            );
        }

        // 2. Q8_0 GEMV GPU vs CPU
        let w_q8 = quantize_q8_0(&w);
        let mut y_q8_cpu = vec![0.0f32; rows];
        matvec_quantized_cpu(DType::Q8_0, &w_q8, rows, cols, &x, &mut y_q8_cpu).unwrap();
        let d_wq8 = rt.alloc_device(w_q8.len()).unwrap();
        rt.upload(&d_wq8, &w_q8).unwrap();
        rt.launch_q8_0_gemv(&d_wq8, &d_x, &d_y, rows as u32, cols as u32)
            .unwrap();
        rt.sync_compute().unwrap();
        rt.download_f32(&d_y, &mut y_gpu).unwrap();
        for r in 0..rows {
            let diff = (y_q8_cpu[r] - y_gpu[r]).abs();
            assert!(
                diff < 1e-3,
                "Q8_0 GPU/CPU mismatch at row {r}: cpu={} gpu={}",
                y_q8_cpu[r],
                y_gpu[r]
            );
        }

        // 3. Q4_0 GEMV GPU vs CPU
        let w_q4 = quantize_q4_0(&w);
        let mut y_q4_cpu = vec![0.0f32; rows];
        matvec_quantized_cpu(DType::Q4_0, &w_q4, rows, cols, &x, &mut y_q4_cpu).unwrap();
        let d_wq4 = rt.alloc_device(w_q4.len()).unwrap();
        rt.upload(&d_wq4, &w_q4).unwrap();
        rt.launch_q4_0_gemv(&d_wq4, &d_x, &d_y, rows as u32, cols as u32)
            .unwrap();
        rt.sync_compute().unwrap();
        rt.download_f32(&d_y, &mut y_gpu).unwrap();
        for r in 0..rows {
            let diff = (y_q4_cpu[r] - y_gpu[r]).abs();
            assert!(
                diff < 1e-3,
                "Q4_0 GPU/CPU mismatch at row {r}: cpu={} gpu={}",
                y_q4_cpu[r],
                y_gpu[r]
            );
        }

        // 4. F32 GEMV GPU vs CPU
        let mut y_f32_cpu = vec![0.0f32; rows];
        for r in 0..rows {
            let mut s = 0.0f32;
            for c in 0..cols {
                s += w[r * cols + c] * x[c];
            }
            y_f32_cpu[r] = s;
        }
        let d_wf32 = rt.alloc_device(w.len() * 4).unwrap();
        rt.upload_f32(&d_wf32, &w).unwrap();
        rt.launch_f32_gemv(&d_wf32, &d_x, &d_y, rows as u32, cols as u32)
            .unwrap();
        rt.sync_compute().unwrap();
        rt.download_f32(&d_y, &mut y_gpu).unwrap();
        for r in 0..rows {
            assert!(
                (y_f32_cpu[r] - y_gpu[r]).abs() < 1e-3,
                "F32 GPU/CPU mismatch at row {r}: cpu={} gpu={}",
                y_f32_cpu[r],
                y_gpu[r]
            );
        }

        // 5. RMSNorm (with Gemma 4 offset=1.0) GPU vs CPU
        let norm_w: Vec<f32> = (0..cols).map(|i| (i as f32) * 0.002).collect();
        let mut norm_cpu = vec![0.0f32; cols];
        rmsnorm(&x, &norm_w, 1e-6, 1.0, &mut norm_cpu);
        let d_nw = rt.alloc_device(cols * 4).unwrap();
        let d_nout = rt.alloc_device(cols * 4).unwrap();
        rt.upload_f32(&d_nw, &norm_w).unwrap();
        rt.launch_rmsnorm(&d_x, &d_nw, &d_nout, cols as u32, 1e-6, 1.0)
            .unwrap();
        rt.sync_compute().unwrap();
        let mut norm_gpu = vec![0.0f32; cols];
        rt.download_f32(&d_nout, &mut norm_gpu).unwrap();
        for i in 0..cols {
            assert!(
                (norm_cpu[i] - norm_gpu[i]).abs() < 1e-3,
                "RMSNorm mismatch at {i}"
            );
        }

        // 6. SwiGLU GPU vs CPU
        let mut swi_gpu = vec![0.0f32; cols];
        rt.launch_swiglu(&d_x, &d_nw, &d_nout, cols as u32).unwrap();
        rt.sync_compute().unwrap();
        rt.download_f32(&d_nout, &mut swi_gpu).unwrap();
        for i in 0..cols {
            let expected = silu(x[i]) * norm_w[i];
            assert!(
                (expected - swi_gpu[i]).abs() < 1e-3,
                "SwiGLU mismatch at {i}: cpu={expected} gpu={}",
                swi_gpu[i]
            );
        }

        // 7. GeGLU GPU vs CPU (including wide negative/positive range)
        let geglu_gate: Vec<f32> = (0..cols).map(|i| (i as f32 - 128.0) * 0.05).collect();
        let d_gg = rt.alloc_device(cols * 4).unwrap();
        rt.upload_f32(&d_gg, &geglu_gate).unwrap();
        rt.launch_geglu(&d_gg, &d_nw, &d_nout, cols as u32).unwrap();
        rt.sync_compute().unwrap();
        let mut geglu_gpu = vec![0.0f32; cols];
        rt.download_f32(&d_nout, &mut geglu_gpu).unwrap();
        for i in 0..cols {
            let expected = gelu_tanh(geglu_gate[i]) * norm_w[i];
            assert!(
                (expected - geglu_gpu[i]).abs() < 1e-3,
                "GeGLU mismatch at {i}: cpu={expected} gpu={}",
                geglu_gpu[i]
            );
        }

        // 8. zero_f32, add_f32, and axpy GPU vs CPU
        rt.launch_zero_f32(&d_nout, cols as u32).unwrap();
        rt.sync_compute().unwrap();
        let mut buf_gpu = vec![1.0f32; cols];
        rt.download_f32(&d_nout, &mut buf_gpu).unwrap();
        assert!(buf_gpu.iter().all(|&v| v == 0.0), "zero_f32 failed");

        rt.launch_add_f32(&d_nout, &d_x, cols as u32).unwrap();
        rt.launch_add_f32(&d_nout, &d_nw, cols as u32).unwrap();
        rt.launch_axpy(&d_nout, &d_gg, -0.25, cols as u32).unwrap();
        rt.sync_compute().unwrap();
        rt.download_f32(&d_nout, &mut buf_gpu).unwrap();
        for i in 0..cols {
            let expected = x[i] + norm_w[i] - 0.25 * geglu_gate[i];
            assert!(
                (expected - buf_gpu[i]).abs() < 1e-3,
                "add_f32/axpy mismatch at {i}: cpu={expected} gpu={}",
                buf_gpu[i]
            );
        }
    }

    #[test]
    fn test_scaled_gemvs_fused_gate_up_swiglu_and_all_shapes() {
        let Ok(rt) = BlackwellRuntime::new(0) else {
            return;
        };

        // Test aligned LLM dimensions (512, 2048, 6144) AND arbitrary non-multiples (17, 77, 517, 1029)
        let shapes: &[(usize, usize)] = &[
            (13, 17),
            (19, 77),
            (37, 512),
            (29, 517),
            (23, 1029),
            (32, 2048),
            (16, 6144),
        ];
        let scales = [1e-4f32, -0.375f32];

        for &(rows, cols) in shapes {
            let w: Vec<f32> = (0..rows * cols)
                .map(|i| (((i * 7 + 3) % 29) as f32 - 14.0) * 0.05)
                .collect();
            let w_up: Vec<f32> = (0..rows * cols)
                .map(|i| (((i * 11 + 5) % 31) as f32 - 15.0) * 0.05)
                .collect();
            let x: Vec<f32> = (0..cols)
                .map(|i| (((i * 5 + 1) % 19) as f32 - 9.0) * 0.08)
                .collect();

            let d_x = rt.alloc_device(cols * 4).unwrap();
            let d_y = rt.alloc_device(rows * 4).unwrap();
            rt.upload_f32(&d_x, &x).unwrap();

            // Encode row-by-row for arbitrary non-multiple cols (matches matvec_quantized_cpu layout)
            let encode_rows = |dtype: DType, mat: &[f32]| -> Vec<u8> {
                let mut out = Vec::new();
                for r in 0..rows {
                    let row = &mat[r * cols..(r + 1) * cols];
                    match dtype {
                        DType::NVFP4 => out.extend_from_slice(&quantize_nvfp4(row)),
                        DType::Q8_0 => out.extend_from_slice(&quantize_q8_0(row)),
                        DType::Q4_0 => out.extend_from_slice(&quantize_q4_0(row)),
                        _ => unreachable!(),
                    }
                }
                out
            };

            let w_nv = encode_rows(DType::NVFP4, &w);
            let w_up_nv = encode_rows(DType::NVFP4, &w_up);
            let w_q8 = encode_rows(DType::Q8_0, &w);
            let w_q4 = encode_rows(DType::Q4_0, &w);

            let d_nv = rt.alloc_device(w_nv.len()).unwrap();
            let d_up_nv = rt.alloc_device(w_up_nv.len()).unwrap();
            let d_q8 = rt.alloc_device(w_q8.len()).unwrap();
            let d_q4 = rt.alloc_device(w_q4.len()).unwrap();
            let d_f32 = rt.alloc_device(w.len() * 4).unwrap();
            rt.upload(&d_nv, &w_nv).unwrap();
            rt.upload(&d_up_nv, &w_up_nv).unwrap();
            rt.upload(&d_q8, &w_q8).unwrap();
            rt.upload(&d_q4, &w_q4).unwrap();
            rt.upload_f32(&d_f32, &w).unwrap();

            let mut cpu_nv = vec![0.0f32; rows];
            let mut cpu_up_nv = vec![0.0f32; rows];
            let mut cpu_q8 = vec![0.0f32; rows];
            let mut cpu_q4 = vec![0.0f32; rows];
            let mut cpu_f32 = vec![0.0f32; rows];
            matvec_quantized_cpu(DType::NVFP4, &w_nv, rows, cols, &x, &mut cpu_nv).unwrap();
            matvec_quantized_cpu(DType::NVFP4, &w_up_nv, rows, cols, &x, &mut cpu_up_nv).unwrap();
            matvec_quantized_cpu(DType::Q8_0, &w_q8, rows, cols, &x, &mut cpu_q8).unwrap();
            matvec_quantized_cpu(DType::Q4_0, &w_q4, rows, cols, &x, &mut cpu_q4).unwrap();
            for r in 0..rows {
                cpu_f32[r] = (0..cols).map(|c| w[r * cols + c] * x[c]).sum();
            }

            let mut y_gpu = vec![0.0f32; rows];
            for &scale in &scales {
                // NVFP4 scaled
                rt.launch_nvfp4_gemv_scaled(&d_nv, &d_x, &d_y, rows as u32, cols as u32, scale)
                    .unwrap();
                rt.sync_compute().unwrap();
                rt.download_f32(&d_y, &mut y_gpu).unwrap();
                for r in 0..rows {
                    let exp = cpu_nv[r] * scale;
                    assert!(
                        (exp - y_gpu[r]).abs() < 1e-3,
                        "NVFP4 scaled mismatch ({rows}x{cols}, scale={scale}) row {r}: cpu={exp} gpu={}",
                        y_gpu[r]
                    );
                }

                // Q8_0 scaled
                rt.launch_q8_0_gemv_scaled(&d_q8, &d_x, &d_y, rows as u32, cols as u32, scale)
                    .unwrap();
                rt.sync_compute().unwrap();
                rt.download_f32(&d_y, &mut y_gpu).unwrap();
                for r in 0..rows {
                    let exp = cpu_q8[r] * scale;
                    assert!(
                        (exp - y_gpu[r]).abs() < 1e-3,
                        "Q8_0 scaled mismatch ({rows}x{cols}, scale={scale}) row {r}: cpu={exp} gpu={}",
                        y_gpu[r]
                    );
                }

                // Q4_0 scaled
                rt.launch_q4_0_gemv_scaled(&d_q4, &d_x, &d_y, rows as u32, cols as u32, scale)
                    .unwrap();
                rt.sync_compute().unwrap();
                rt.download_f32(&d_y, &mut y_gpu).unwrap();
                for r in 0..rows {
                    let exp = cpu_q4[r] * scale;
                    assert!(
                        (exp - y_gpu[r]).abs() < 1e-3,
                        "Q4_0 scaled mismatch ({rows}x{cols}, scale={scale}) row {r}: cpu={exp} gpu={}",
                        y_gpu[r]
                    );
                }

                // F32 scaled
                rt.launch_f32_gemv_scaled(&d_f32, &d_x, &d_y, rows as u32, cols as u32, scale)
                    .unwrap();
                rt.sync_compute().unwrap();
                rt.download_f32(&d_y, &mut y_gpu).unwrap();
                for r in 0..rows {
                    let exp = cpu_f32[r] * scale;
                    assert!(
                        (exp - y_gpu[r]).abs() < 1e-3,
                        "F32 scaled mismatch ({rows}x{cols}, scale={scale}) row {r}: cpu={exp} gpu={}",
                        y_gpu[r]
                    );
                }
            }

            // Fused NVFP4 Gate+Up+SwiGLU with two scale pairs (including scale=1e-4)
            for &(sg, su) in &[(1e-4f32, 2.5e-4f32), (0.35f32, -0.45f32)] {
                rt.launch_nvfp4_gate_up_swiglu(
                    &d_nv,
                    &d_up_nv,
                    &d_x,
                    &d_y,
                    rows as u32,
                    cols as u32,
                    sg,
                    su,
                )
                .unwrap();
                rt.sync_compute().unwrap();
                rt.download_f32(&d_y, &mut y_gpu).unwrap();
                for r in 0..rows {
                    let g = cpu_nv[r] * sg;
                    let u = cpu_up_nv[r] * su;
                    let exp = silu(g) * u;
                    assert!(
                        (exp - y_gpu[r]).abs() < 1e-3,
                        "Fused gate_up_swiglu mismatch ({rows}x{cols}, sg={sg}, su={su}) row {r}: cpu={exp} gpu={}",
                        y_gpu[r]
                    );
                }
            }
        }
    }

    #[test]
    fn test_flint_lm_head_150144_rows_oracle() {
        let Ok(rt) = BlackwellRuntime::new(0) else {
            return;
        };
        let rows = 150144usize;
        let cols = 2048usize;
        let scale = 1e-4f32;

        // Build deterministic compact pattern across all 150,144 rows (tiled from 16 distinct rows
        // so host setup takes ~50ms while testing true 150,144-row GPU addressing & grid launch).
        let x: Vec<f32> = (0..cols).map(|i| ((i % 13) as f32 - 6.0) * 0.1).collect();
        let d_x = rt.alloc_device(cols * 4).unwrap();
        let d_y = rt.alloc_device(rows * 4).unwrap();
        rt.upload_f32(&d_x, &x).unwrap();

        let make_pattern_rows = |dtype: DType| -> (Vec<u8>, usize) {
            let row_bytes = dtype.bytes_for_elements(cols);
            let mut tile = Vec::with_capacity(16 * row_bytes);
            for t in 0..16usize {
                let row_f32: Vec<f32> = (0..cols)
                    .map(|c| ((((t * 31 + c * 7) % 23) as f32) - 11.0) * 0.06)
                    .collect();
                match dtype {
                    DType::NVFP4 => tile.extend_from_slice(&quantize_nvfp4(&row_f32)),
                    DType::Q8_0 => tile.extend_from_slice(&quantize_q8_0(&row_f32)),
                    DType::Q4_0 => tile.extend_from_slice(&quantize_q4_0(&row_f32)),
                    _ => unreachable!(),
                }
            }
            let mut full = Vec::with_capacity(rows * row_bytes);
            for r in 0..rows {
                let t = r & 15;
                full.extend_from_slice(&tile[t * row_bytes..(t + 1) * row_bytes]);
            }
            (full, row_bytes)
        };

        let check_rows = [0usize, 1, 2, 3, 4, 7, 15, 16, 1023, 65535, 65536, 100000, 150140, 150141, 150142, 150143];
        let mut y_gpu = vec![0.0f32; rows];

        for &dtype in &[DType::NVFP4, DType::Q8_0, DType::Q4_0] {
            let (mat, row_bytes) = make_pattern_rows(dtype);
            let d_w = rt.alloc_device(mat.len()).unwrap();
            rt.upload(&d_w, &mat).unwrap();
            match dtype {
                DType::NVFP4 => rt.launch_nvfp4_gemv_scaled(&d_w, &d_x, &d_y, rows as u32, cols as u32, scale).unwrap(),
                DType::Q8_0 => rt.launch_q8_0_gemv_scaled(&d_w, &d_x, &d_y, rows as u32, cols as u32, scale).unwrap(),
                DType::Q4_0 => rt.launch_q4_0_gemv_scaled(&d_w, &d_x, &d_y, rows as u32, cols as u32, scale).unwrap(),
                _ => unreachable!(),
            }
            rt.sync_compute().unwrap();
            rt.download_f32(&d_y, &mut y_gpu).unwrap();

            for &r in &check_rows {
                let row_slice = &mat[r * row_bytes..(r + 1) * row_bytes];
                let exp = dot_quantized_row(dtype, row_slice, &x).unwrap() * scale;
                assert!(
                    (exp - y_gpu[r]).abs() < 1e-3,
                    "LM head 150144x2048 {:?} mismatch at row {r}: cpu={exp} gpu={}",
                    dtype,
                    y_gpu[r]
                );
            }
        }
    }

    #[test]
    fn test_async_pinned_compute_staging() {
        let Ok(rt) = BlackwellRuntime::new(0) else {
            return;
        };
        let rows = 64usize;
        let cols = 512usize;
        let w: Vec<f32> = (0..rows * cols)
            .map(|i| ((i % 17) as f32 - 8.0) * 0.05)
            .collect();
        let x: Vec<f32> = (0..cols).map(|i| ((i % 13) as f32 - 6.0) * 0.1).collect();
        let w_nv = quantize_nvfp4(&w);
        let scale = 1e-4f32;

        let mut cpu_y = vec![0.0f32; rows];
        matvec_quantized_cpu(DType::NVFP4, &w_nv, rows, cols, &x, &mut cpu_y).unwrap();

        let d_w = rt.alloc_device(w_nv.len()).unwrap();
        let d_x = rt.alloc_device(cols * 4).unwrap();
        let d_y = rt.alloc_device(rows * 4).unwrap();
        rt.upload(&d_w, &w_nv).unwrap();

        let mut h_in = rt.alloc_pinned(cols * 4).unwrap();
        let mut h_out = rt.alloc_pinned(rows * 4).unwrap();
        h_in.as_mut_f32_slice()[..cols].copy_from_slice(&x);

        // Fully async pipeline on compute_stream: H2D -> GEMV -> D2H -> 1 single sync!
        rt.upload_f32_compute_async(&d_x, &h_in, cols).unwrap();
        rt.launch_nvfp4_gemv_scaled(&d_w, &d_x, &d_y, rows as u32, cols as u32, scale)
            .unwrap();
        rt.download_f32_compute_async(&d_y, &mut h_out, rows)
            .unwrap();
        rt.sync_compute().unwrap();

        let gpu_y = h_out.as_f32_slice();
        for r in 0..rows {
            let exp = cpu_y[r] * scale;
            assert!(
                (exp - gpu_y[r]).abs() < 1e-3,
                "Async pinned staging mismatch at row {r}: cpu={exp} gpu={}",
                gpu_y[r]
            );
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
            let mut h_in = rt_clone.alloc_pinned(256).unwrap();
            let mut h_out = rt_clone.alloc_pinned(256).unwrap();
            h_in.as_mut_f32_slice()[..64].copy_from_slice(&input);
            rt_clone.upload_f32_compute_async(&d_buf, &h_in, 64).unwrap();
            rt_clone
                .download_f32_compute_async(&d_buf, &mut h_out, 64)
                .unwrap();
            rt_clone.sync_compute().unwrap();
            assert_eq!(&h_out.as_f32_slice()[..64], &input[..]);

            let mut output = vec![0.0f32; 64];
            rt_clone.upload_f32(&d_buf, &input).unwrap();
            rt_clone.download_f32(&d_buf, &mut output).unwrap();
            assert_eq!(input, output);
        })
        .join()
        .unwrap();
    }

    #[test]
    fn test_benchmark_kernel_latencies() {
        let Ok(rt) = BlackwellRuntime::new(0) else {
            return;
        };
        let hw = rt.benchmark_hardware().unwrap();
        eprintln!(
            "HW: {} ({}) | GDDR7={:.1} GB/s | PCIe H2D={:.1} GB/s | NVFP4 2048x2048={:.1} us ({:.1} GB/s)",
            hw.gpu_name,
            hw.sm_arch,
            hw.gddr_bandwidth_gbps,
            hw.pcie_h2d_dma_gbps,
            hw.nvfp4_gemv_2048_us,
            hw.nvfp4_effective_gbps
        );

        fn time_op(rt: &BlackwellRuntime, iters: usize, mut f: impl FnMut() -> Result<()>) -> f64 {
            f().unwrap();
            rt.sync_compute().unwrap();
            let mut s: CuEvent = ptr::null_mut();
            let mut e: CuEvent = ptr::null_mut();
            unsafe {
                (rt.drv.cu_event_create)(&mut s, 0);
                (rt.drv.cu_event_create)(&mut e, 0);
                (rt.drv.cu_event_record)(s, rt.compute_stream);
            }
            for _ in 0..iters {
                f().unwrap();
            }
            let mut ms = 0.0f32;
            unsafe {
                (rt.drv.cu_event_record)(e, rt.compute_stream);
                (rt.drv.cu_event_synchronize)(e);
                (rt.drv.cu_event_elapsed_time)(&mut ms, s, e);
                (rt.drv.cu_event_destroy)(s);
                (rt.drv.cu_event_destroy)(e);
            }
            (ms as f64 * 1000.0) / iters as f64
        }

        for &(rows, cols) in &[
            (512u32, 2048u32),
            (2048, 2048),
            (6144, 2048),
            (2048, 6144),
            (150144, 2048),
        ] {
            let d_x = rt.alloc_device(cols as usize * 4).unwrap();
            let d_y = rt.alloc_device(rows as usize * 4).unwrap();

            let nv_bytes = (rows as usize) * ((cols as usize).div_ceil(16) * 9);
            let d_nv = rt.alloc_device(nv_bytes).unwrap();
            let iters = if rows > 50000 { 10 } else { 50 };
            let us_nv = time_op(&rt, iters, || {
                rt.launch_nvfp4_gemv(&d_nv, &d_x, &d_y, rows, cols)
            });
            let gb_nv = (nv_bytes as f64) / (us_nv * 1e3);

            let q8_bytes = (rows as usize) * ((cols as usize).div_ceil(32) * 34);
            let d_q8 = rt.alloc_device(q8_bytes).unwrap();
            let us_q8 = time_op(&rt, iters, || {
                rt.launch_q8_0_gemv(&d_q8, &d_x, &d_y, rows, cols)
            });
            let gb_q8 = (q8_bytes as f64) / (us_q8 * 1e3);

            let q4_bytes = (rows as usize) * ((cols as usize).div_ceil(32) * 18);
            let d_q4 = rt.alloc_device(q4_bytes).unwrap();
            let us_q4 = time_op(&rt, iters, || {
                rt.launch_q4_0_gemv(&d_q4, &d_x, &d_y, rows, cols)
            });
            let gb_q4 = (q4_bytes as f64) / (us_q4 * 1e3);

            eprintln!(
                "Shape {:6}x{:<4} | NVFP4: {:7.1} us ({:5.1} GB/s) | Q8_0: {:7.1} us ({:5.1} GB/s) | Q4_0: {:7.1} us ({:5.1} GB/s)",
                rows, cols, us_nv, gb_nv, us_q8, gb_q8, us_q4, gb_q4
            );
        }

        // Benchmark Fused NVFP4 Gate+Up+SwiGLU vs 3 separate launches
        for &(rows, cols) in &[(512u32, 2048u32), (2048, 2048), (6144, 2048)] {
            let nv_bytes = (rows as usize) * ((cols as usize).div_ceil(16) * 9);
            let d_g = rt.alloc_device(nv_bytes).unwrap();
            let d_u = rt.alloc_device(nv_bytes).unwrap();
            let d_x = rt.alloc_device(cols as usize * 4).unwrap();
            let d_tmp_g = rt.alloc_device(rows as usize * 4).unwrap();
            let d_tmp_u = rt.alloc_device(rows as usize * 4).unwrap();
            let d_out = rt.alloc_device(rows as usize * 4).unwrap();

            let us_sep = time_op(&rt, 50, || {
                rt.launch_nvfp4_gemv_scaled(&d_g, &d_x, &d_tmp_g, rows, cols, 1e-4)?;
                rt.launch_nvfp4_gemv_scaled(&d_u, &d_x, &d_tmp_u, rows, cols, 1e-4)?;
                rt.launch_swiglu(&d_tmp_g, &d_tmp_u, &d_out, rows)
            });
            let us_fused = time_op(&rt, 50, || {
                rt.launch_nvfp4_gate_up_swiglu(&d_g, &d_u, &d_x, &d_out, rows, cols, 1e-4, 1e-4)
            });
            let gb_fused = (2.0 * nv_bytes as f64) / (us_fused * 1e3);
            eprintln!(
                "Gate+Up+SwiGLU {:4}x{:<4} | 3-kernel: {:5.1} us | Fused 1-kernel: {:5.1} us ({:5.1} GB/s, {:.2}x)",
                rows, cols, us_sep, us_fused, gb_fused, us_sep / us_fused
            );
        }
    }

    #[test]
    fn test_all_11_ggml_native_gpu_kernels_against_cpu_oracle() {
        if CudaDriver::load().is_err() {
            eprintln!("Skipping native GGML GPU oracle test: no NVIDIA driver available");
            return;
        }
        let rt = BlackwellRuntime::new(0).expect("BlackwellRuntime::new(0) should load core + ggml PTX");
        eprintln!(
            "=== Gravel v3 Native GGML 11-Kernel GPU vs CPU Oracle on {} ({}) ===",
            rt.profile.name,
            rt.profile.sm_arch()
        );

        let all_dtypes = [
            DType::IQ1S,
            DType::IQ2XXS,
            DType::IQ2XS,
            DType::IQ2S,
            DType::IQ3XXS,
            DType::IQ3S,
            DType::IQ4XS,
            DType::Q2_K,
            DType::Q4_K,
            DType::Q5_K,
            DType::Q6_K,
        ];

        // Deterministic PRNG helper to fill realistic valid GGML superblocks (no NaN/Inf f16 scales)
        let make_blocks = |dtype: DType, rows: usize, cols: usize, seed_init: u64| -> Vec<u8> {
            let nb = cols / 256;
            let bsize = dtype.block_bytes();
            let mut buf = vec![0u8; rows * nb * bsize];
            let mut s = seed_init;
            let mut next_u8 = || -> u8 {
                s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                (s >> 33) as u8
            };
            // Valid small finite f16 values (~0.004 .. ~0.125, positive or negative)
            let write_f16 = |blk: &mut [u8], off: usize, v: u8| {
                let sign: u16 = if (v & 0x80) != 0 { 0x8000 } else { 0 };
                // exponent 8..11 (2^-7 .. 2^-4), mantissa from v
                let exp: u16 = (8 + ((v as u16 >> 4) & 3)) << 10;
                let mant: u16 = ((v as u16) & 0x0f) << 6;
                let bits = sign | exp | mant;
                blk[off] = (bits & 0xff) as u8;
                blk[off + 1] = (bits >> 8) as u8;
            };
            for r in 0..rows {
                for b in 0..nb {
                    let off = (r * nb + b) * bsize;
                    let blk = &mut buf[off..off + bsize];
                    for byte in blk.iter_mut() {
                        *byte = next_u8();
                    }
                    let sv0 = next_u8();
                    let sv1 = next_u8();
                    match dtype {
                        DType::IQ1S
                        | DType::IQ2XXS
                        | DType::IQ2XS
                        | DType::IQ2S
                        | DType::IQ3XXS
                        | DType::IQ3S
                        | DType::IQ4XS => {
                            write_f16(blk, 0, sv0);
                        }
                        DType::Q2_K => {
                            write_f16(blk, 80, sv0);
                            write_f16(blk, 82, sv1);
                        }
                        DType::Q4_K | DType::Q5_K => {
                            write_f16(blk, 0, sv0);
                            write_f16(blk, 2, sv1);
                        }
                        DType::Q6_K => {
                            write_f16(blk, 208, sv0);
                        }
                        _ => unreachable!(),
                    }
                }
            }
            buf
        };

        // 1. Accuracy oracle at non-multiple-of-4 rows=67, cols=512 AND Flint expert shape 512x2048
        for &(rows, cols, scale) in &[(67usize, 512usize, 1.0f32), (512usize, 2048usize, 0.37f32)] {
            let x: Vec<f32> = (0..cols)
                .map(|i| (((i * 7 + 3) % 29) as f32 - 14.0) * 0.09)
                .collect();
            let d_x = rt.alloc_device(cols * 4).unwrap();
            let d_y = rt.alloc_device(rows * 4).unwrap();
            rt.upload_f32(&d_x, &x).unwrap();

            for (idx, &dtype) in all_dtypes.iter().enumerate() {
                assert!(BlackwellRuntime::supports_native_gpu_dtype(dtype, cols));
                let w = make_blocks(dtype, rows, cols, 0xCAFE_BABE + idx as u64 * 997 + cols as u64);
                let mut y_cpu = vec![0.0f32; rows];
                matvec_quantized_cpu(dtype, &w, rows, cols, &x, &mut y_cpu).unwrap();
                for v in &mut y_cpu {
                    *v *= scale;
                }

                let d_w = rt.alloc_device(w.len()).unwrap();
                rt.upload(&d_w, &w).unwrap();
                rt.launch_gemv_native(dtype, &d_w, &d_x, &d_y, rows as u32, cols as u32, scale)
                    .unwrap();
                rt.sync_compute().unwrap();
                let mut y_gpu = vec![0.0f32; rows];
                rt.download_f32(&d_y, &mut y_gpu).unwrap();

                let mut max_abs_err = 0.0f32;
                let mut max_rel_err = 0.0f32;
                let mut worst_row = 0usize;
                let mut non_finite = 0usize;
                for r in 0..rows {
                    if !y_gpu[r].is_finite() || !y_cpu[r].is_finite() {
                        non_finite += 1;
                        if non_finite <= 2 {
                            eprintln!("  [NON-FINITE] {dtype:?} ({rows}x{cols}) row {r}: cpu={} gpu={}", y_cpu[r], y_gpu[r]);
                        }
                        continue;
                    }
                    let diff = (y_cpu[r] - y_gpu[r]).abs();
                    let rel = diff / y_cpu[r].abs().max(1.0);
                    if diff > max_abs_err {
                        max_abs_err = diff;
                        max_rel_err = rel;
                        worst_row = r;
                    }
                }
                eprintln!(
                    "  [{:<4}] {:<8} ({:3}x{:<4}) | non_fin={:<3} | max_err={:.2e} rel={:.2e} (row {}: cpu={:.5} gpu={:.5})",
                    if non_finite == 0 && max_rel_err < 1e-3 && max_abs_err < 5e-3 { "PASS" } else { "FAIL" },
                    format!("{dtype:?}"),
                    rows, cols,
                    non_finite,
                    max_abs_err,
                    max_rel_err,
                    worst_row,
                    y_cpu[worst_row],
                    y_gpu[worst_row]
                );

                assert_eq!(non_finite, 0, "{dtype:?} ({rows}x{cols}) produced {non_finite} non-finite outputs");
                assert!(
                    max_rel_err < 1e-3 && max_abs_err < 1e-2,
                    "{dtype:?} ({rows}x{cols}) GPU/CPU mismatch at row {worst_row}: cpu={} gpu={} abs_err={max_abs_err} rel_err={max_rel_err}",
                    y_cpu[worst_row],
                    y_gpu[worst_row]
                );
                if rows == 512 && cols == 2048 {
                    let iters = 40;
                    let t0 = std::time::Instant::now();
                    for _ in 0..iters {
                        rt.launch_gemv_native(dtype, &d_w, &d_x, &d_y, rows as u32, cols as u32, scale)
                            .unwrap();
                    }
                    rt.sync_compute().unwrap();
                    let us = t0.elapsed().as_secs_f64() * 1e6 / iters as f64;
                    let eff_gbps = (w.len() as f64) / (us * 1e3);
                    eprintln!(
                        "  {:<8} | 512x2048 ({:6} B) | max_err={:.2e} | {:5.1} us | {:5.1} GB/s",
                        format!("{dtype:?}"),
                        w.len(),
                        max_abs_err,
                        us,
                        eff_gbps
                    );
                }
            }
        }
    }

    #[test]
    fn test_gpu_attention_kernels_against_cpu_oracle() {
        use gravel_core::{apply_rope, RopeStyle};

        if CudaDriver::load().is_err() {
            eprintln!("Skipping GPU attention oracle test: no NVIDIA driver available");
            return;
        }
        let rt = BlackwellRuntime::new(0).unwrap();

        let n_heads = 32usize;
        let n_kv_heads = 4usize;
        let head_dim = 128usize;
        let rot_dim = 128usize;
        let max_slots = 512usize;
        let seq_len = 128usize;
        let q_dim = n_heads * head_dim;
        let kv_dim = n_kv_heads * head_dim;

        // 1. Test QK-Norm + RoPE (NeoX + Interleaved)
        let norm_w: Vec<f32> = (0..head_dim).map(|i| 0.8 + (i as f32) * 0.004).collect();
        let d_nw = rt.alloc_device(head_dim * 4).unwrap();
        rt.upload_f32(&d_nw, &norm_w).unwrap();

        for (style, is_neox) in [(RopeStyle::NeoX, true), (RopeStyle::Interleaved, false)] {
            let mut q_cpu: Vec<f32> = (0..q_dim)
                .map(|i| (((i * 13 + 7) % 31) as f32 - 15.0) * 0.11)
                .collect();
            let d_q = rt.alloc_device(q_dim * 4).unwrap();
            rt.upload_f32(&d_q, &q_cpu).unwrap();

            // CPU oracle: per-head rmsnorm + apply_rope
            let mut tmp = vec![0.0f32; head_dim];
            for h in 0..n_heads {
                let off = h * head_dim;
                rmsnorm(&q_cpu[off..off + head_dim], &norm_w, 1e-6, 0.0, &mut tmp);
                q_cpu[off..off + head_dim].copy_from_slice(&tmp);
            }
            apply_rope(&mut q_cpu, n_heads, head_dim, rot_dim, 73, 10000.0, style);

            rt.launch_qk_norm_rope(
                &d_q,
                Some(&d_nw),
                n_heads as u32,
                head_dim as u32,
                rot_dim as u32,
                73,
                1e-6,
                0.0,
                10000.0,
                true,
                is_neox,
            )
            .unwrap();
            rt.sync_compute().unwrap();
            let mut q_gpu = vec![0.0f32; q_dim];
            rt.download_f32(&d_q, &mut q_gpu).unwrap();

            let mut max_err = 0.0f32;
            for i in 0..q_dim {
                max_err = max_err.max((q_cpu[i] - q_gpu[i]).abs());
            }
            assert!(max_err < 1e-3, "QK-Norm+RoPE ({style:?}) mismatch: max_err={max_err}");
        }

        // 2. Test KV-Push FP16 + Flash-Decode GQA (with attention sinks!)
        let d_kc = rt.alloc_device(max_slots * kv_dim * 2).unwrap();
        let d_vc = rt.alloc_device(max_slots * kv_dim * 2).unwrap();
        let d_k = rt.alloc_device(kv_dim * 4).unwrap();
        let d_v = rt.alloc_device(kv_dim * 4).unwrap();
        let d_q = rt.alloc_device(q_dim * 4).unwrap();
        let d_out = rt.alloc_device(q_dim * 4).unwrap();

        let sinks: Vec<f32> = (0..n_heads).map(|h| (h as f32 - 16.0) * 0.05).collect();
        let d_sinks = rt.alloc_device(n_heads * 4).unwrap();
        rt.upload_f32(&d_sinks, &sinks).unwrap();

        let mut k_hist: Vec<Vec<f32>> = Vec::with_capacity(seq_len);
        let mut v_hist: Vec<Vec<f32>> = Vec::with_capacity(seq_len);
        for pos in 0..seq_len {
            let k: Vec<f32> = (0..kv_dim)
                .map(|i| (((pos * 17 + i * 5 + 3) % 29) as f32 - 14.0) * 0.09)
                .collect();
            let v: Vec<f32> = (0..kv_dim)
                .map(|i| (((pos * 23 + i * 7 + 1) % 31) as f32 - 15.0) * 0.08)
                .collect();
            rt.upload_f32(&d_k, &k).unwrap();
            rt.upload_f32(&d_v, &v).unwrap();
            rt.launch_kv_push_f16(&d_k, &d_v, &d_kc, &d_vc, kv_dim as u32, (pos % max_slots) as u32)
                .unwrap();
            k_hist.push(k);
            v_hist.push(v);
        }

        let q: Vec<f32> = (0..q_dim)
            .map(|i| (((i * 11 + 5) % 23) as f32 - 11.0) * 0.1)
            .collect();
        rt.upload_f32(&d_q, &q).unwrap();

        // CPU FP32 oracle with attention sinks
        let group = n_heads / n_kv_heads;
        let inv_sd = 1.0f32 / (head_dim as f32).sqrt();
        let mut out_cpu = vec![0.0f32; q_dim];
        for h in 0..n_heads {
            let kvh = h / group;
            let qh = &q[h * head_dim..(h + 1) * head_dim];
            let mut m_i = sinks[h];
            let mut l_i = 1.0f32;
            let mut acc = vec![0.0f32; head_dim];
            for pos in 0..seq_len {
                let kh = &k_hist[pos][kvh * head_dim..(kvh + 1) * head_dim];
                let vh = &v_hist[pos][kvh * head_dim..(kvh + 1) * head_dim];
                let dot: f32 = qh.iter().zip(kh.iter()).map(|(a, b)| a * b).sum();
                let sc = dot * inv_sd;
                let mn = m_i.max(sc);
                let alpha = (m_i - mn).exp();
                let p = (sc - mn).exp();
                l_i = l_i * alpha + p;
                m_i = mn;
                for d in 0..head_dim {
                    acc[d] = acc[d] * alpha + p * vh[d];
                }
            }
            for d in 0..head_dim {
                out_cpu[h * head_dim + d] = acc[d] / l_i;
            }
        }

        rt.launch_flash_decode_gqa_f16(
            &d_q,
            &d_kc,
            &d_vc,
            Some(&d_sinks),
            &d_out,
            n_heads as u32,
            n_kv_heads as u32,
            head_dim as u32,
            max_slots as u32,
            0,
            seq_len as u32,
        )
        .unwrap();
        rt.sync_compute().unwrap();
        let mut out_gpu = vec![0.0f32; q_dim];
        rt.download_f32(&d_out, &mut out_gpu).unwrap();

        let mut max_err = 0.0f32;
        for i in 0..q_dim {
            max_err = max_err.max((out_cpu[i] - out_gpu[i]).abs());
        }
        // Timing for 32 heads x 128 seq_len x 128 head_dim
        let iters = 100;
        let t0 = std::time::Instant::now();
        for _ in 0..iters {
            rt.launch_flash_decode_gqa_f16(
                &d_q,
                &d_kc,
                &d_vc,
                Some(&d_sinks),
                &d_out,
                n_heads as u32,
                n_kv_heads as u32,
                head_dim as u32,
                max_slots as u32,
                0,
                seq_len as u32,
            )
            .unwrap();
        }
        rt.sync_compute().unwrap();
        let us = t0.elapsed().as_secs_f64() * 1e6 / iters as f64;
        eprintln!(
            "GPU Flash-Decode GQA FP16 (32h x 4kvh x 128d x 128seq + sinks): max_err={max_err:.2e} | {us:.1} us"
        );
        assert!(max_err < 2e-3, "Flash-Decode GQA mismatch: max_err={max_err}");
    }

    #[test]
    fn test_batched_moe_and_add_rmsnorm_against_cpu_oracle() {
        if CudaDriver::load().is_err() {
            eprintln!("Skipping v4 batched MoE oracle test: no NVIDIA driver available");
            return;
        }
        let rt = BlackwellRuntime::new(0)
            .expect("BlackwellRuntime::new(0) should JIT core + ggml + moe PTX");
        eprintln!(
            "=== Gravel v4 Batched MoE (22 kernels) + Add-RMSNorm Oracle on {} ({}) ===",
            rt.profile.name,
            rt.profile.sm_arch()
        );

        // 1. Test 4-warp Fused Add-RMSNorm (both with res=Some and res=None, offset=0.0 and 1.0)
        let n = 2048usize;
        for (has_res, offset) in [(true, 0.0f32), (true, 1.0f32), (false, 0.0f32)] {
            let mut h_cpu: Vec<f32> = (0..n).map(|i| (((i * 11 + 3) % 29) as f32 - 14.0) * 0.13).collect();
            let res: Vec<f32> = (0..n).map(|i| (((i * 7 + 5) % 23) as f32 - 11.0) * 0.07).collect();
            let w: Vec<f32> = (0..n).map(|i| 0.7 + (i as f32) * 0.0002).collect();

            let d_h = rt.alloc_device(n * 4).unwrap();
            let d_r = rt.alloc_device(n * 4).unwrap();
            let d_w = rt.alloc_device(n * 4).unwrap();
            let d_o = rt.alloc_device(n * 4).unwrap();
            rt.upload_f32(&d_h, &h_cpu).unwrap();
            rt.upload_f32(&d_r, &res).unwrap();
            rt.upload_f32(&d_w, &w).unwrap();

            if has_res {
                for i in 0..n {
                    h_cpu[i] += res[i];
                }
            }
            let mut o_cpu = vec![0.0f32; n];
            rmsnorm(&h_cpu, &w, 1e-6, offset, &mut o_cpu);

            rt.launch_add_rmsnorm(
                &d_h,
                if has_res { Some(&d_r) } else { None },
                &d_w,
                &d_o,
                n as u32,
                1e-6,
                offset,
            )
            .unwrap();
            rt.sync_compute().unwrap();

            let mut h_gpu = vec![0.0f32; n];
            let mut o_gpu = vec![0.0f32; n];
            rt.download_f32(&d_h, &mut h_gpu).unwrap();
            rt.download_f32(&d_o, &mut o_gpu).unwrap();

            let mut max_h = 0.0f32;
            let mut max_o = 0.0f32;
            for i in 0..n {
                max_h = max_h.max((h_cpu[i] - h_gpu[i]).abs());
                max_o = max_o.max((o_cpu[i] - o_gpu[i]).abs());
            }
            assert!(max_h < 1e-5, "add_rmsnorm hidden mismatch: {max_h}");
            assert!(max_o < 1e-4, "add_rmsnorm out mismatch (has_res={has_res}, off={offset}): {max_o}");
        }
        eprintln!("  [PASS] gravel_add_rmsnorm (4-warp fused residual-add + RMSNorm)");

        // 1b. Test Fused QK-Norm + RoPE (Q & K) + FP16 KV-Push (1 launch vs 3 launches!)
        {
            let nh = 32usize;
            let nkvh = 4usize;
            let hd = 128usize;
            let qd = nh * hd;
            let kvd = nkvh * hd;
            let q0: Vec<f32> = (0..qd).map(|i| (((i * 13 + 7) % 31) as f32 - 15.0) * 0.09).collect();
            let k0: Vec<f32> = (0..kvd).map(|i| (((i * 17 + 3) % 29) as f32 - 14.0) * 0.08).collect();
            let v0: Vec<f32> = (0..kvd).map(|i| (((i * 19 + 5) % 23) as f32 - 11.0) * 0.07).collect();
            let qnw: Vec<f32> = (0..hd).map(|i| 0.8 + i as f32 * 0.003).collect();
            let knw: Vec<f32> = (0..hd).map(|i| 0.9 + i as f32 * 0.002).collect();

            let d_q_ref = rt.alloc_device(qd * 4).unwrap();
            let d_k_ref = rt.alloc_device(kvd * 4).unwrap();
            let d_v = rt.alloc_device(kvd * 4).unwrap();
            let d_qn = rt.alloc_device(hd * 4).unwrap();
            let d_kn = rt.alloc_device(hd * 4).unwrap();
            let d_kc_ref = rt.alloc_device(16 * kvd * 2).unwrap();
            let d_vc_ref = rt.alloc_device(16 * kvd * 2).unwrap();
            rt.upload_f32(&d_q_ref, &q0).unwrap();
            rt.upload_f32(&d_k_ref, &k0).unwrap();
            rt.upload_f32(&d_v, &v0).unwrap();
            rt.upload_f32(&d_qn, &qnw).unwrap();
            rt.upload_f32(&d_kn, &knw).unwrap();
            rt.launch_qk_norm_rope(&d_q_ref, Some(&d_qn), nh as u32, hd as u32, hd as u32, 41, 1e-6, 0.0, 10000.0, true, true).unwrap();
            rt.launch_qk_norm_rope(&d_k_ref, Some(&d_kn), nkvh as u32, hd as u32, hd as u32, 41, 1e-6, 0.0, 10000.0, true, true).unwrap();
            rt.launch_kv_push_f16(&d_k_ref, &d_v, &d_kc_ref, &d_vc_ref, kvd as u32, 7).unwrap();

            let d_q_fus = rt.alloc_device(qd * 4).unwrap();
            let d_k_fus = rt.alloc_device(kvd * 4).unwrap();
            let d_kc_fus = rt.alloc_device(16 * kvd * 2).unwrap();
            let d_vc_fus = rt.alloc_device(16 * kvd * 2).unwrap();
            rt.upload_f32(&d_q_fus, &q0).unwrap();
            rt.upload_f32(&d_k_fus, &k0).unwrap();
            rt.launch_qk_rope_kv_push_f16(
                &d_q_fus, &d_k_fus, &d_v, Some(&d_qn), Some(&d_kn), &d_kc_fus, &d_vc_fus,
                nh as u32, nkvh as u32, hd as u32, hd as u32, 41, 7, 1e-6, 0.0, 10000.0, true, true,
            ).unwrap();
            rt.sync_compute().unwrap();

            let mut qr = vec![0.0f32; qd]; let mut qf = vec![0.0f32; qd];
            let mut kcr = vec![0u8; 16 * kvd * 2]; let mut kcf = vec![0u8; 16 * kvd * 2];
            let mut vcr = vec![0u8; 16 * kvd * 2]; let mut vcf = vec![0u8; 16 * kvd * 2];
            rt.download_f32(&d_q_ref, &mut qr).unwrap();
            rt.download_f32(&d_q_fus, &mut qf).unwrap();
            rt.download(&d_kc_ref, &mut kcr).unwrap();
            rt.download(&d_kc_fus, &mut kcf).unwrap();
            rt.download(&d_vc_ref, &mut vcr).unwrap();
            rt.download(&d_vc_fus, &mut vcf).unwrap();
            for i in 0..qd {
                assert!((qr[i] - qf[i]).abs() < 1e-5, "fused qk_rope_kv_push Q mismatch at {i}");
            }
            let slot_off = 7 * kvd * 2;
            assert_eq!(&kcr[slot_off..slot_off + kvd * 2], &kcf[slot_off..slot_off + kvd * 2], "fused K-cache FP16 mismatch");
            assert_eq!(&vcr[slot_off..slot_off + kvd * 2], &vcf[slot_off..slot_off + kvd * 2], "fused V-cache FP16 mismatch");
            eprintln!("  [PASS] gravel_qk_rope_kv_push_f16 (bit-exact FP16 KV + QK-norm + RoPE)");
        }

        // 2. Test ALL 11 GGML formats in batched K=6 Gate+Up + SwiGLU + Down+Accum+ResidualAdd
        let all_dtypes = [
            DType::IQ1S,
            DType::IQ2XXS,
            DType::IQ2XS,
            DType::IQ2S,
            DType::IQ3XXS,
            DType::IQ3S,
            DType::IQ4XS,
            DType::Q2_K,
            DType::Q4_K,
            DType::Q5_K,
            DType::Q6_K,
        ];

        let make_blocks = |dtype: DType, rows: usize, cols: usize, seed_init: u64| -> Vec<u8> {
            let nb = cols / 256;
            let bsize = dtype.block_bytes();
            let mut buf = vec![0u8; rows * nb * bsize];
            let mut s = seed_init;
            let mut next_u8 = || -> u8 {
                s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                (s >> 33) as u8
            };
            let write_f16 = |blk: &mut [u8], off: usize, v: u8| {
                let sign: u16 = if (v & 0x80) != 0 { 0x8000 } else { 0 };
                let exp: u16 = (8 + ((v as u16 >> 4) & 3)) << 10;
                let mant: u16 = ((v as u16) & 0x0f) << 6;
                let bits = sign | exp | mant;
                blk[off] = (bits & 0xff) as u8;
                blk[off + 1] = (bits >> 8) as u8;
            };
            for r in 0..rows {
                for b in 0..nb {
                    let off = (r * nb + b) * bsize;
                    let blk = &mut buf[off..off + bsize];
                    for byte in blk.iter_mut() {
                        *byte = next_u8();
                    }
                    let sv0 = next_u8();
                    let sv1 = next_u8();
                    match dtype {
                        DType::IQ1S
                        | DType::IQ2XXS
                        | DType::IQ2XS
                        | DType::IQ2S
                        | DType::IQ3XXS
                        | DType::IQ3S
                        | DType::IQ4XS => write_f16(blk, 0, sv0),
                        DType::Q2_K => {
                            write_f16(blk, 80, sv0);
                            write_f16(blk, 82, sv1);
                        }
                        DType::Q4_K | DType::Q5_K => {
                            write_f16(blk, 0, sv0);
                            write_f16(blk, 2, sv1);
                        }
                        DType::Q6_K => write_f16(blk, 208, sv0),
                        _ => unreachable!(),
                    }
                }
            }
            buf
        };

        let k_experts = 6usize;
        let hidden = 2048usize;
        let inter = 512usize;
        let rws: [f32; 6] = [0.28, 0.22, 0.17, 0.14, 0.11, 0.08];
        let x: Vec<f32> = (0..hidden)
            .map(|i| (((i * 7 + 3) % 29) as f32 - 14.0) * 0.008)
            .collect();
        let accum_init: Vec<f32> = (0..hidden).map(|i| ((i % 19) as f32 - 9.0) * 0.03).collect();
        let hidden_init: Vec<f32> = (0..hidden).map(|i| ((i % 23) as f32 - 11.0) * 0.05).collect();

        let d_x = rt.alloc_device(hidden * 4).unwrap();
        let d_g_batch = rt.alloc_device(k_experts * inter * 4).unwrap();
        let d_u_batch = rt.alloc_device(k_experts * inter * 4).unwrap();
        let d_act_batch = rt.alloc_device(k_experts * inter * 4).unwrap();
        let d_accum = rt.alloc_device(hidden * 4).unwrap();
        let d_hidden = rt.alloc_device(hidden * 4).unwrap();
        let d_tmp_g = rt.alloc_device(inter * 4).unwrap();
        let d_tmp_u = rt.alloc_device(inter * 4).unwrap();
        let d_tmp_act = rt.alloc_device(inter * 4).unwrap();
        let d_tmp_out = rt.alloc_device(hidden * 4).unwrap();
        rt.upload_f32(&d_x, &x).unwrap();

        for (d_idx, &dtype) in all_dtypes.iter().enumerate() {
            assert!(BlackwellRuntime::supports_batched_moe_dtype(dtype, hidden));
            assert!(BlackwellRuntime::supports_batched_moe_dtype(dtype, inter));

            let mut d_gs = Vec::with_capacity(k_experts);
            let mut d_us = Vec::with_capacity(k_experts);
            let mut d_ds = Vec::with_capacity(k_experts);
            let mut g_ptrs = Vec::with_capacity(k_experts);
            let mut u_ptrs = Vec::with_capacity(k_experts);
            let mut d_ptrs = Vec::with_capacity(k_experts);

            let mut cpu_out = hidden_init.clone();
            for i in 0..hidden {
                cpu_out[i] += accum_init[i];
            }

            for e in 0..k_experts {
                let seed_base = 0xBEEF_0000 + d_idx as u64 * 1009 + e as u64 * 97;
                let wg = make_blocks(dtype, inter, hidden, seed_base);
                let wu = make_blocks(dtype, inter, hidden, seed_base + 17);
                let wd = make_blocks(dtype, hidden, inter, seed_base + 31);

                let mut gv = vec![0.0f32; inter];
                let mut uv = vec![0.0f32; inter];
                let mut act = vec![0.0f32; inter];
                let mut dv = vec![0.0f32; hidden];
                matvec_quantized_cpu(dtype, &wg, inter, hidden, &x, &mut gv).unwrap();
                matvec_quantized_cpu(dtype, &wu, inter, hidden, &x, &mut uv).unwrap();
                for j in 0..inter {
                    let s = gv[j] / (1.0 + (-gv[j]).exp());
                    act[j] = s * uv[j];
                }
                matvec_quantized_cpu(dtype, &wd, hidden, inter, &act, &mut dv).unwrap();
                for j in 0..hidden {
                    cpu_out[j] += rws[e] * dv[j];
                }

                let dg = rt.alloc_device(wg.len()).unwrap();
                let du = rt.alloc_device(wu.len()).unwrap();
                let dd = rt.alloc_device(wd.len()).unwrap();
                rt.upload(&dg, &wg).unwrap();
                rt.upload(&du, &wu).unwrap();
                rt.upload(&dd, &wd).unwrap();
                g_ptrs.push(dg.ptr);
                u_ptrs.push(du.ptr);
                d_ptrs.push(dd.ptr);
                d_gs.push(dg);
                d_us.push(du);
                d_ds.push(dd);
            }

            // Test 1-batch full K=6 -> d_hidden directly
            rt.upload_f32(&d_accum, &accum_init).unwrap();
            rt.upload_f32(&d_hidden, &hidden_init).unwrap();
            rt.launch_moe_gate_up_batched(
                dtype,
                &g_ptrs,
                &u_ptrs,
                &d_x,
                &d_g_batch,
                &d_u_batch,
                inter as u32,
                hidden as u32,
                1.0,
            )
            .unwrap();
            rt.launch_swiglu(&d_g_batch, &d_u_batch, &d_act_batch, (k_experts * inter) as u32)
                .unwrap();
            rt.launch_moe_down_accum_batched(
                dtype,
                &d_ptrs,
                &rws,
                &d_act_batch,
                Some(&d_accum),
                Some(&d_hidden),
                hidden as u32,
                inter as u32,
            )
            .unwrap();
            rt.sync_compute().unwrap();

            let mut gpu_out = vec![0.0f32; hidden];
            rt.download_f32(&d_hidden, &mut gpu_out).unwrap();

            let mut max_abs = 0.0f32;
            let mut max_rel = 0.0f32;
            for i in 0..hidden {
                assert!(gpu_out[i].is_finite(), "{dtype:?} produced non-finite output");
                let diff = (cpu_out[i] - gpu_out[i]).abs();
                let rel = diff / cpu_out[i].abs().max(1.0);
                if diff > max_abs {
                    max_abs = diff;
                    max_rel = rel;
                }
            }
            assert!(
                max_rel < 1e-4,
                "{dtype:?} batched MoE mismatch: max_abs={max_abs} max_rel={max_rel}"
            );

            // Also test 2-stage split (4 VRAM-hit experts -> accum, then 2 streamed experts -> hidden)!
            if dtype == DType::IQ2S || dtype == DType::Q2_K {
                rt.upload_f32(&d_accum, &accum_init).unwrap();
                rt.upload_f32(&d_hidden, &hidden_init).unwrap();
                // Stage A: first 4 experts accumulate into d_accum
                rt.launch_moe_gate_up_batched(
                    dtype,
                    &g_ptrs[..4],
                    &u_ptrs[..4],
                    &d_x,
                    &d_g_batch,
                    &d_u_batch,
                    inter as u32,
                    hidden as u32,
                    1.0,
                )
                .unwrap();
                rt.launch_swiglu(&d_g_batch, &d_u_batch, &d_act_batch, (4 * inter) as u32)
                    .unwrap();
                rt.launch_moe_down_accum_batched(
                    dtype,
                    &d_ptrs[..4],
                    &rws[..4],
                    &d_act_batch,
                    Some(&d_accum),
                    None,
                    hidden as u32,
                    inter as u32,
                )
                .unwrap();
                // Stage B: remaining 2 experts read d_accum and add directly into d_hidden
                rt.launch_moe_gate_up_batched(
                    dtype,
                    &g_ptrs[4..],
                    &u_ptrs[4..],
                    &d_x,
                    &d_g_batch,
                    &d_u_batch,
                    inter as u32,
                    hidden as u32,
                    1.0,
                )
                .unwrap();
                rt.launch_swiglu(&d_g_batch, &d_u_batch, &d_act_batch, (2 * inter) as u32)
                    .unwrap();
                rt.launch_moe_down_accum_batched(
                    dtype,
                    &d_ptrs[4..],
                    &rws[4..],
                    &d_act_batch,
                    Some(&d_accum),
                    Some(&d_hidden),
                    hidden as u32,
                    inter as u32,
                )
                .unwrap();
                rt.sync_compute().unwrap();
                let mut gpu_2stage = vec![0.0f32; hidden];
                rt.download_f32(&d_hidden, &mut gpu_2stage).unwrap();
                let mut split_rel = 0.0f32;
                let mut g1_g2_rel = 0.0f32;
                let mut worst_i = 0usize;
                for i in 0..hidden {
                    let diff = (cpu_out[i] - gpu_2stage[i]).abs();
                    let rel = diff / cpu_out[i].abs().max(1.0);
                    if rel > split_rel {
                        split_rel = rel;
                        worst_i = i;
                    }
                    let d12 = (gpu_out[i] - gpu_2stage[i]).abs() / gpu_out[i].abs().max(1.0);
                    g1_g2_rel = g1_g2_rel.max(d12);
                }
                eprintln!(
                    "  [SPLIT] {:<7} worst row {worst_i}: cpu={:.5} gpu1={:.5} gpu2={:.5} rel={:.2e} (g1-g2={:.2e})",
                    format!("{dtype:?}"),
                    cpu_out[worst_i],
                    gpu_out[worst_i],
                    gpu_2stage[worst_i],
                    split_rel,
                    g1_g2_rel
                );
                assert!(split_rel < 1e-3, "{dtype:?} 2-stage split vs CPU mismatch: rel={split_rel}");
                assert!(g1_g2_rel < 1e-4, "{dtype:?} 2-stage vs 1-stage GPU mismatch: rel={g1_g2_rel}");
            }

            // Benchmark old 30-launch loop vs new 3-launch Batched MoE on IQ2S & Q2_K!
            if dtype == DType::IQ2S || dtype == DType::Q2_K {
                let iters = 40;
                let t_old = std::time::Instant::now();
                for _ in 0..iters {
                    for e in 0..k_experts {
                        rt.launch_gemv_native(dtype, &d_gs[e], &d_x, &d_tmp_g, inter as u32, hidden as u32, 1.0).unwrap();
                        rt.launch_gemv_native(dtype, &d_us[e], &d_x, &d_tmp_u, inter as u32, hidden as u32, 1.0).unwrap();
                        rt.launch_swiglu(&d_tmp_g, &d_tmp_u, &d_tmp_act, inter as u32).unwrap();
                        rt.launch_gemv_native(dtype, &d_ds[e], &d_tmp_act, &d_tmp_out, hidden as u32, inter as u32, 1.0).unwrap();
                        rt.launch_axpy(&d_accum, &d_tmp_out, rws[e], hidden as u32).unwrap();
                    }
                    rt.launch_add_f32(&d_hidden, &d_accum, hidden as u32).unwrap();
                }
                rt.sync_compute().unwrap();
                let us_old = t_old.elapsed().as_secs_f64() * 1e6 / iters as f64;

                let t_new = std::time::Instant::now();
                for _ in 0..iters {
                    rt.launch_moe_gate_up_batched(dtype, &g_ptrs, &u_ptrs, &d_x, &d_g_batch, &d_u_batch, inter as u32, hidden as u32, 1.0).unwrap();
                    rt.launch_swiglu(&d_g_batch, &d_u_batch, &d_act_batch, (k_experts * inter) as u32).unwrap();
                    rt.launch_moe_down_accum_batched(dtype, &d_ptrs, &rws, &d_act_batch, Some(&d_accum), Some(&d_hidden), hidden as u32, inter as u32).unwrap();
                }
                rt.sync_compute().unwrap();
                let us_new = t_new.elapsed().as_secs_f64() * 1e6 / iters as f64;

                eprintln!(
                    "  [BENCH] {:<7} K=6 (512x2048) | Old 31-launch: {:6.1} us -> New 3-launch: {:6.1} us ({:.2}x FASTER!)",
                    format!("{dtype:?}"),
                    us_old,
                    us_new,
                    us_old / us_new
                );
            } else {
                eprintln!(
                    "  [PASS]  {:<7} K=6 batched MoE | max_abs={:.2e} rel={:.2e}",
                    format!("{dtype:?}"),
                    max_abs,
                    max_rel
                );
            }
        }
    }
}
