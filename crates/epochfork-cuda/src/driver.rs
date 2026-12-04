//! Zero-SDK dynamic CUDA Driver API (`nvcuda.dll` on Windows x86_64, `libcuda.so.1` on Linux x86_64).
//!
//! Binds to the device's **Primary Context** (`cuDevicePrimaryCtxRetain`) so device allocations
//! and non-blocking async copy streams share the exact same CUDA context as PyTorch for
//! zero-copy DLPack tensor handoff.

use libloading::{Library, Symbol};
use std::ffi::{c_char, c_int, c_uint, c_void, CStr};
use std::ptr;
use std::sync::{Arc, OnceLock};
use thiserror::Error;

pub type CuResult = c_int;
pub type CuDevice = c_int;
pub type CuContext = *mut c_void;
pub type CuStream = *mut c_void;
pub type CuEvent = *mut c_void;
pub type CuModule = *mut c_void;
pub type CuFunction = *mut c_void;
pub type CuDevicePtr = u64;

pub const CUDA_SUCCESS: CuResult = 0;
pub const CU_STREAM_NON_BLOCKING: c_uint = 0x1;
pub const CU_EVENT_DISABLE_TIMING: c_uint = 0x2;
pub const CU_MEMHOSTALLOC_PORTABLE: c_uint = 0x1;

#[derive(Debug, Error)]
pub enum CudaError {
    #[error("CUDA driver library not available: {0}")]
    DriverUnavailable(String),
    #[error("CUDA Driver API error in {op}: code {code}")]
    Api { op: &'static str, code: CuResult },
    #[error("CUDA device index {0} out of range (count={1})")]
    InvalidDevice(i32, i32),
    #[error("requested zero-byte CUDA allocation")]
    ZeroSize,
}

#[derive(Debug, Clone)]
pub struct CudaDeviceInfo {
    pub ordinal: i32,
    pub name: String,
    pub total_mem_bytes: usize,
}

#[allow(non_snake_case)]
struct DriverFns {
    _lib: Library,
    cuInit: unsafe extern "C" fn(c_uint) -> CuResult,
    cuDeviceGetCount: unsafe extern "C" fn(*mut c_int) -> CuResult,
    cuDeviceGet: unsafe extern "C" fn(*mut CuDevice, c_int) -> CuResult,
    cuDeviceGetName: unsafe extern "C" fn(*mut c_char, c_int, CuDevice) -> CuResult,
    cuDeviceTotalMem_v2: unsafe extern "C" fn(*mut usize, CuDevice) -> CuResult,
    cuDevicePrimaryCtxRetain: unsafe extern "C" fn(*mut CuContext, CuDevice) -> CuResult,
    cuDevicePrimaryCtxRelease_v2: unsafe extern "C" fn(CuDevice) -> CuResult,
    cuCtxSetCurrent: unsafe extern "C" fn(CuContext) -> CuResult,
    cuMemHostAlloc: unsafe extern "C" fn(*mut *mut c_void, usize, c_uint) -> CuResult,
    cuMemFreeHost: unsafe extern "C" fn(*mut c_void) -> CuResult,
    cuMemAlloc_v2: unsafe extern "C" fn(*mut CuDevicePtr, usize) -> CuResult,
    cuMemFree_v2: unsafe extern "C" fn(CuDevicePtr) -> CuResult,
    cuMemcpyHtoDAsync_v2:
        unsafe extern "C" fn(CuDevicePtr, *const c_void, usize, CuStream) -> CuResult,
    cuMemcpyDtoHAsync_v2:
        unsafe extern "C" fn(*mut c_void, CuDevicePtr, usize, CuStream) -> CuResult,
    cuStreamCreate: unsafe extern "C" fn(*mut CuStream, c_uint) -> CuResult,
    cuStreamDestroy_v2: unsafe extern "C" fn(CuStream) -> CuResult,
    cuStreamSynchronize: unsafe extern "C" fn(CuStream) -> CuResult,
    cuEventCreate: unsafe extern "C" fn(*mut CuEvent, c_uint) -> CuResult,
    cuEventDestroy_v2: unsafe extern "C" fn(CuEvent) -> CuResult,
    cuEventRecord: unsafe extern "C" fn(CuEvent, CuStream) -> CuResult,
    cuEventSynchronize: unsafe extern "C" fn(CuEvent) -> CuResult,
    cuModuleLoadDataEx: unsafe extern "C" fn(
        *mut CuModule,
        *const c_void,
        c_uint,
        *mut c_int,
        *mut *mut c_void,
    ) -> CuResult,
    cuModuleUnload: unsafe extern "C" fn(CuModule) -> CuResult,
    cuModuleGetFunction:
        unsafe extern "C" fn(*mut CuFunction, CuModule, *const c_char) -> CuResult,
    cuLaunchKernel: unsafe extern "C" fn(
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

// SAFETY: CUDA Driver API function pointers are process-global and thread-safe.
unsafe impl Send for DriverFns {}
unsafe impl Sync for DriverFns {}

static DRIVER: OnceLock<Result<Arc<DriverFns>, String>> = OnceLock::new();

fn load_driver_once() -> Result<Arc<DriverFns>, CudaError> {
    let res = DRIVER.get_or_init(|| {
        #[cfg(windows)]
        let candidates = ["nvcuda.dll"];
        #[cfg(not(windows))]
        let candidates = ["libcuda.so.1", "libcuda.so"];

        let mut last_err = String::new();
        let mut loaded_lib = None;
        for name in candidates {
            // SAFETY: Loading standard system NVIDIA driver library.
            match unsafe { Library::new(name) } {
                Ok(lib) => {
                    loaded_lib = Some(lib);
                    break;
                }
                Err(e) => last_err = e.to_string(),
            }
        }
        let lib = loaded_lib.ok_or(last_err)?;

        macro_rules! sym {
            ($name:ident, $ty:ty) => {{
                let s: Symbol<$ty> = unsafe {
                    lib.get(concat!(stringify!($name), "\0").as_bytes())
                        .map_err(|e| format!("missing {}: {}", stringify!($name), e))?
                };
                *s
            }};
        }

        let fns = DriverFns {
            cuInit: sym!(cuInit, unsafe extern "C" fn(c_uint) -> CuResult),
            cuDeviceGetCount: sym!(cuDeviceGetCount, unsafe extern "C" fn(*mut c_int) -> CuResult),
            cuDeviceGet: sym!(cuDeviceGet, unsafe extern "C" fn(*mut CuDevice, c_int) -> CuResult),
            cuDeviceGetName: sym!(
                cuDeviceGetName,
                unsafe extern "C" fn(*mut c_char, c_int, CuDevice) -> CuResult
            ),
            cuDeviceTotalMem_v2: sym!(
                cuDeviceTotalMem_v2,
                unsafe extern "C" fn(*mut usize, CuDevice) -> CuResult
            ),
            cuDevicePrimaryCtxRetain: sym!(
                cuDevicePrimaryCtxRetain,
                unsafe extern "C" fn(*mut CuContext, CuDevice) -> CuResult
            ),
            cuDevicePrimaryCtxRelease_v2: sym!(
                cuDevicePrimaryCtxRelease_v2,
                unsafe extern "C" fn(CuDevice) -> CuResult
            ),
            cuCtxSetCurrent: sym!(cuCtxSetCurrent, unsafe extern "C" fn(CuContext) -> CuResult),
            cuMemHostAlloc: sym!(
                cuMemHostAlloc,
                unsafe extern "C" fn(*mut *mut c_void, usize, c_uint) -> CuResult
            ),
            cuMemFreeHost: sym!(cuMemFreeHost, unsafe extern "C" fn(*mut c_void) -> CuResult),
            cuMemAlloc_v2: sym!(
                cuMemAlloc_v2,
                unsafe extern "C" fn(*mut CuDevicePtr, usize) -> CuResult
            ),
            cuMemFree_v2: sym!(cuMemFree_v2, unsafe extern "C" fn(CuDevicePtr) -> CuResult),
            cuMemcpyHtoDAsync_v2: sym!(
                cuMemcpyHtoDAsync_v2,
                unsafe extern "C" fn(CuDevicePtr, *const c_void, usize, CuStream) -> CuResult
            ),
            cuMemcpyDtoHAsync_v2: sym!(
                cuMemcpyDtoHAsync_v2,
                unsafe extern "C" fn(*mut c_void, CuDevicePtr, usize, CuStream) -> CuResult
            ),
            cuStreamCreate: sym!(
                cuStreamCreate,
                unsafe extern "C" fn(*mut CuStream, c_uint) -> CuResult
            ),
            cuStreamDestroy_v2: sym!(
                cuStreamDestroy_v2,
                unsafe extern "C" fn(CuStream) -> CuResult
            ),
            cuStreamSynchronize: sym!(
                cuStreamSynchronize,
                unsafe extern "C" fn(CuStream) -> CuResult
            ),
            cuEventCreate: sym!(
                cuEventCreate,
                unsafe extern "C" fn(*mut CuEvent, c_uint) -> CuResult
            ),
            cuEventDestroy_v2: sym!(
                cuEventDestroy_v2,
                unsafe extern "C" fn(CuEvent) -> CuResult
            ),
            cuEventRecord: sym!(
                cuEventRecord,
                unsafe extern "C" fn(CuEvent, CuStream) -> CuResult
            ),
            cuEventSynchronize: sym!(
                cuEventSynchronize,
                unsafe extern "C" fn(CuEvent) -> CuResult
            ),
            cuModuleLoadDataEx: sym!(
                cuModuleLoadDataEx,
                unsafe extern "C" fn(
                    *mut CuModule,
                    *const c_void,
                    c_uint,
                    *mut c_int,
                    *mut *mut c_void,
                ) -> CuResult
            ),
            cuModuleUnload: sym!(cuModuleUnload, unsafe extern "C" fn(CuModule) -> CuResult),
            cuModuleGetFunction: sym!(
                cuModuleGetFunction,
                unsafe extern "C" fn(*mut CuFunction, CuModule, *const c_char) -> CuResult
            ),
            cuLaunchKernel: sym!(
                cuLaunchKernel,
                unsafe extern "C" fn(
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
                ) -> CuResult
            ),
            _lib: lib,
        };

        let rc = unsafe { (fns.cuInit)(0) };
        if rc != CUDA_SUCCESS {
            return Err(format!("cuInit(0) failed with code {rc}"));
        }
        Ok(Arc::new(fns))
    });

    match res {
        Ok(drv) => Ok(Arc::clone(drv)),
        Err(msg) => Err(CudaError::DriverUnavailable(msg.clone())),
    }
}

#[inline]
fn check(op: &'static str, rc: CuResult) -> Result<(), CudaError> {
    if rc == CUDA_SUCCESS {
        Ok(())
    } else {
        Err(CudaError::Api { op, code: rc })
    }
}

/// Primary-context CUDA handle shared safely across background copy threads and PyTorch.
pub struct CudaContextHandle {
    drv: Arc<DriverFns>,
    device: CuDevice,
    ordinal: i32,
    ctx: CuContext,
    info: CudaDeviceInfo,
}

// SAFETY: CUDA primary contexts are thread-safe when bound via `cuCtxSetCurrent`.
unsafe impl Send for CudaContextHandle {}
unsafe impl Sync for CudaContextHandle {}

impl CudaContextHandle {
    pub fn device_count() -> Result<i32, CudaError> {
        let drv = load_driver_once()?;
        let mut count: c_int = 0;
        check("cuDeviceGetCount", unsafe { (drv.cuDeviceGetCount)(&mut count) })?;
        Ok(count)
    }

    pub fn retain_primary(ordinal: i32) -> Result<Arc<Self>, CudaError> {
        let drv = load_driver_once()?;
        let mut count: c_int = 0;
        check("cuDeviceGetCount", unsafe { (drv.cuDeviceGetCount)(&mut count) })?;
        if ordinal < 0 || ordinal >= count {
            return Err(CudaError::InvalidDevice(ordinal, count));
        }
        let mut dev: CuDevice = 0;
        check("cuDeviceGet", unsafe { (drv.cuDeviceGet)(&mut dev, ordinal) })?;

        let mut name_buf = [0u8; 256];
        check("cuDeviceGetName", unsafe {
            (drv.cuDeviceGetName)(name_buf.as_mut_ptr() as *mut c_char, 256, dev)
        })?;
        let name = unsafe { CStr::from_ptr(name_buf.as_ptr() as *const c_char) }
            .to_string_lossy()
            .into_owned();

        let mut total_mem_bytes: usize = 0;
        check("cuDeviceTotalMem_v2", unsafe {
            (drv.cuDeviceTotalMem_v2)(&mut total_mem_bytes, dev)
        })?;

        let mut ctx: CuContext = ptr::null_mut();
        check("cuDevicePrimaryCtxRetain", unsafe {
            (drv.cuDevicePrimaryCtxRetain)(&mut ctx, dev)
        })?;

        let handle = Arc::new(Self {
            drv,
            device: dev,
            ordinal,
            ctx,
            info: CudaDeviceInfo {
                ordinal,
                name,
                total_mem_bytes,
            },
        });
        handle.bind_current_thread()?;
        Ok(handle)
    }

    pub fn info(&self) -> &CudaDeviceInfo {
        &self.info
    }

    pub fn ordinal(&self) -> i32 {
        self.ordinal
    }

    pub fn bind_current_thread(&self) -> Result<(), CudaError> {
        check("cuCtxSetCurrent", unsafe { (self.drv.cuCtxSetCurrent)(self.ctx) })
    }

    pub fn create_stream(self: &Arc<Self>) -> Result<CudaStream, CudaError> {
        self.bind_current_thread()?;
        let mut stream: CuStream = ptr::null_mut();
        check("cuStreamCreate", unsafe {
            (self.drv.cuStreamCreate)(&mut stream, CU_STREAM_NON_BLOCKING)
        })?;
        Ok(CudaStream {
            ctx: Arc::clone(self),
            raw: stream,
        })
    }

    pub fn alloc_pinned(self: &Arc<Self>, bytes: usize) -> Result<PinnedBuffer, CudaError> {
        if bytes == 0 {
            return Err(CudaError::ZeroSize);
        }
        self.bind_current_thread()?;
        let mut ptr_out: *mut c_void = ptr::null_mut();
        check("cuMemHostAlloc", unsafe {
            (self.drv.cuMemHostAlloc)(&mut ptr_out, bytes, CU_MEMHOSTALLOC_PORTABLE)
        })?;
        Ok(PinnedBuffer {
            ctx: Arc::clone(self),
            ptr: ptr_out as *mut u8,
            len: bytes,
        })
    }

    pub fn alloc_device(self: &Arc<Self>, bytes: usize) -> Result<DeviceBuffer, CudaError> {
        if bytes == 0 {
            return Err(CudaError::ZeroSize);
        }
        self.bind_current_thread()?;
        let mut dptr: CuDevicePtr = 0;
        check("cuMemAlloc_v2", unsafe { (self.drv.cuMemAlloc_v2)(&mut dptr, bytes) })?;
        Ok(DeviceBuffer {
            ctx: Arc::clone(self),
            dptr,
            len: bytes,
        })
    }

    /// Loads a compiled multi-SM `.fatbin` or PTX image into the active primary CUDA context.
    pub fn load_module_data(self: &Arc<Self>, image: &[u8]) -> Result<CudaModule, CudaError> {
        if image.is_empty() {
            return Err(CudaError::ZeroSize);
        }
        self.bind_current_thread()?;
        let mut module: CuModule = ptr::null_mut();
        check("cuModuleLoadDataEx", unsafe {
            (self.drv.cuModuleLoadDataEx)(
                &mut module,
                image.as_ptr() as *const c_void,
                0,
                ptr::null_mut(),
                ptr::null_mut(),
            )
        })?;
        Ok(CudaModule {
            ctx: Arc::clone(self),
            raw: module,
        })
    }
}

/// Loaded CUDA fatbin/PTX module owning its `CUmodule` handle.
pub struct CudaModule {
    ctx: Arc<CudaContextHandle>,
    raw: CuModule,
}

unsafe impl Send for CudaModule {}
unsafe impl Sync for CudaModule {}

impl CudaModule {
    pub fn function(&self, name: &str) -> Result<CudaFunction, CudaError> {
        self.ctx.bind_current_thread()?;
        let cname = std::ffi::CString::new(name)
            .map_err(|_| CudaError::Api { op: "cuModuleGetFunction", code: 1 })?;
        let mut func: CuFunction = ptr::null_mut();
        check("cuModuleGetFunction", unsafe {
            (self.ctx.drv.cuModuleGetFunction)(&mut func, self.raw, cname.as_ptr())
        })?;
        Ok(CudaFunction {
            ctx: Arc::clone(&self.ctx),
            raw: func,
        })
    }
}

impl Drop for CudaModule {
    fn drop(&mut self) {
        let _ = self.ctx.bind_current_thread();
        let _ = unsafe { (self.ctx.drv.cuModuleUnload)(self.raw) };
    }
}

/// Handle to a kernel entry point inside a loaded `CudaModule`.
pub struct CudaFunction {
    ctx: Arc<CudaContextHandle>,
    raw: CuFunction,
}

unsafe impl Send for CudaFunction {}
unsafe impl Sync for CudaFunction {}

impl CudaFunction {
    /// Launches the kernel on `stream` with raw kernel parameter pointers.
    ///
    /// # Safety
    /// Caller must ensure `params` matches the kernel's exact C ABI argument layout
    /// and that all device pointers remain valid until the stream completes.
    pub unsafe fn launch(
        &self,
        grid: (u32, u32, u32),
        block: (u32, u32, u32),
        shared_mem_bytes: u32,
        stream: &CudaStream,
        params: &mut [*mut c_void],
    ) -> Result<(), CudaError> {
        self.ctx.bind_current_thread()?;
        check("cuLaunchKernel", (self.ctx.drv.cuLaunchKernel)(
            self.raw,
            grid.0,
            grid.1,
            grid.2,
            block.0,
            block.1,
            block.2,
            shared_mem_bytes,
            stream.raw(),
            params.as_mut_ptr(),
            ptr::null_mut(),
        ))
    }
}

impl Drop for CudaContextHandle {
    fn drop(&mut self) {
        let _ = unsafe { (self.drv.cuDevicePrimaryCtxRelease_v2)(self.device) };
    }
}

pub struct CudaStream {
    ctx: Arc<CudaContextHandle>,
    raw: CuStream,
}

// SAFETY: CUDA stream handles can be passed across threads once context is bound.
unsafe impl Send for CudaStream {}
unsafe impl Sync for CudaStream {}

impl CudaStream {
    pub fn raw(&self) -> CuStream {
        self.raw
    }

    pub fn copy_htod_async(&self, dst: &DeviceBuffer, src: &PinnedBuffer, bytes: usize) -> Result<(), CudaError> {
        assert!(bytes <= dst.len && bytes <= src.len);
        self.ctx.bind_current_thread()?;
        check("cuMemcpyHtoDAsync_v2", unsafe {
            (self.ctx.drv.cuMemcpyHtoDAsync_v2)(dst.dptr, src.ptr as *const c_void, bytes, self.raw)
        })
    }

    pub fn copy_dtoh_async(&self, dst: &mut PinnedBuffer, src: &DeviceBuffer, bytes: usize) -> Result<(), CudaError> {
        assert!(bytes <= dst.len && bytes <= src.len);
        self.ctx.bind_current_thread()?;
        check("cuMemcpyDtoHAsync_v2", unsafe {
            (self.ctx.drv.cuMemcpyDtoHAsync_v2)(dst.ptr as *mut c_void, src.dptr, bytes, self.raw)
        })
    }

    /// Copies arbitrary GPU pointer (e.g. a PyTorch tensor's `data_ptr()`) into pinned host RAM asynchronously.
    ///
    /// # Safety
    /// Caller must ensure `src_dptr` points to at least `bytes` valid CUDA device bytes in this context.
    pub unsafe fn copy_raw_dtoh_async(
        &self,
        dst: &mut PinnedBuffer,
        src_dptr: CuDevicePtr,
        bytes: usize,
    ) -> Result<(), CudaError> {
        assert!(bytes <= dst.len);
        self.ctx.bind_current_thread()?;
        check("cuMemcpyDtoHAsync_v2", unsafe {
            (self.ctx.drv.cuMemcpyDtoHAsync_v2)(dst.ptr as *mut c_void, src_dptr, bytes, self.raw)
        })
    }

    pub fn record_event(&self) -> Result<CudaEvent, CudaError> {
        self.ctx.bind_current_thread()?;
        let mut ev: CuEvent = ptr::null_mut();
        check("cuEventCreate", unsafe {
            (self.ctx.drv.cuEventCreate)(&mut ev, CU_EVENT_DISABLE_TIMING)
        })?;
        check("cuEventRecord", unsafe { (self.ctx.drv.cuEventRecord)(ev, self.raw) })?;
        Ok(CudaEvent {
            ctx: Arc::clone(&self.ctx),
            raw: ev,
        })
    }

    pub fn synchronize(&self) -> Result<(), CudaError> {
        self.ctx.bind_current_thread()?;
        check("cuStreamSynchronize", unsafe {
            (self.ctx.drv.cuStreamSynchronize)(self.raw)
        })
    }
}

impl Drop for CudaStream {
    fn drop(&mut self) {
        let _ = self.ctx.bind_current_thread();
        let _ = unsafe { (self.ctx.drv.cuStreamDestroy_v2)(self.raw) };
    }
}

pub struct CudaEvent {
    ctx: Arc<CudaContextHandle>,
    raw: CuEvent,
}

unsafe impl Send for CudaEvent {}
unsafe impl Sync for CudaEvent {}

impl CudaEvent {
    pub fn synchronize(&self) -> Result<(), CudaError> {
        self.ctx.bind_current_thread()?;
        check("cuEventSynchronize", unsafe {
            (self.ctx.drv.cuEventSynchronize)(self.raw)
        })
    }
}

impl Drop for CudaEvent {
    fn drop(&mut self) {
        let _ = self.ctx.bind_current_thread();
        let _ = unsafe { (self.ctx.drv.cuEventDestroy_v2)(self.raw) };
    }
}

/// Page-locked (pinned) host memory allocated via `cuMemHostAlloc`.
pub struct PinnedBuffer {
    ctx: Arc<CudaContextHandle>,
    ptr: *mut u8,
    len: usize,
}

unsafe impl Send for PinnedBuffer {}
unsafe impl Sync for PinnedBuffer {}

impl PinnedBuffer {
    pub fn len(&self) -> usize {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    pub fn as_slice(&self) -> &[u8] {
        // SAFETY: Valid pinned memory of `self.len` bytes.
        unsafe { std::slice::from_raw_parts(self.ptr, self.len) }
    }

    pub fn as_mut_slice(&mut self) -> &mut [u8] {
        // SAFETY: Exclusive `&mut self` access to valid pinned memory of `self.len` bytes.
        unsafe { std::slice::from_raw_parts_mut(self.ptr, self.len) }
    }
}

impl Drop for PinnedBuffer {
    fn drop(&mut self) {
        let _ = self.ctx.bind_current_thread();
        let _ = unsafe { (self.ctx.drv.cuMemFreeHost)(self.ptr as *mut c_void) };
    }
}

/// Owned CUDA device buffer residing in the device's Primary Context (zero-copy DLPack compatible).
pub struct DeviceBuffer {
    ctx: Arc<CudaContextHandle>,
    dptr: CuDevicePtr,
    len: usize,
}

unsafe impl Send for DeviceBuffer {}
unsafe impl Sync for DeviceBuffer {}

impl DeviceBuffer {
    pub fn device_ptr(&self) -> CuDevicePtr {
        self.dptr
    }

    pub fn device_ordinal(&self) -> i32 {
        self.ctx.ordinal()
    }

    pub fn len(&self) -> usize {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }
}

impl Drop for DeviceBuffer {
    fn drop(&mut self) {
        let _ = self.ctx.bind_current_thread();
        let _ = unsafe { (self.ctx.drv.cuMemFree_v2)(self.dptr) };
    }
}
