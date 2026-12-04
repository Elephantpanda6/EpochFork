//! Zero-SDK dynamic CUDA Driver API (`nvcuda.dll` on Windows x86_64, `libcuda.so.1` on Linux x86_64).
//!
//! Binds to the device's **Primary Context** (`cuDevicePrimaryCtxRetain`) so device allocations
//! and non-blocking async copy streams share the exact same CUDA context as PyTorch for
//! zero-copy DLPack tensor handoff.
//!
//! All CUDA Driver API calls use an RAII `ContextGuard` (`cuCtxGetCurrent` / `cuCtxPushCurrent_v2`
//! / `cuCtxPopCurrent_v2`) so the caller's thread-local CUDA context is never hijacked.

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

const FATBIN_MAGIC: u32 = 0xBA55_ED50;
const FATBIN_HEADER_MIN_SIZE: usize = 16;
const FATBIN_ENTRY_HEADER_MIN_SIZE: usize = 16;
const ELF64_HEADER_MIN_SIZE: usize = 64;

#[cfg(windows)]
const LOAD_LIBRARY_SEARCH_SYSTEM32: u32 = 0x0000_0800;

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
    #[error("CUDA context mismatch between handles")]
    ContextMismatch,
    #[error("invalid CUDA argument: {0}")]
    InvalidArg(String),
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
    cuCtxGetCurrent: unsafe extern "C" fn(*mut CuContext) -> CuResult,
    cuCtxSetCurrent: unsafe extern "C" fn(CuContext) -> CuResult,
    cuCtxPushCurrent_v2: unsafe extern "C" fn(CuContext) -> CuResult,
    cuCtxPopCurrent_v2: unsafe extern "C" fn(*mut CuContext) -> CuResult,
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
        let lib = {
            // SAFETY: Load system `nvcuda.dll` strictly from System32 to prevent DLL search-order hijacking.
            unsafe {
                libloading::os::windows::Library::load_with_flags(
                    "nvcuda.dll",
                    LOAD_LIBRARY_SEARCH_SYSTEM32,
                )
            }
            .map(Library::from)
            .map_err(|e| e.to_string())?
        };

        #[cfg(not(windows))]
        let lib = {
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
            loaded_lib.ok_or(last_err)?
        };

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
            cuCtxGetCurrent: sym!(
                cuCtxGetCurrent,
                unsafe extern "C" fn(*mut CuContext) -> CuResult
            ),
            cuCtxSetCurrent: sym!(cuCtxSetCurrent, unsafe extern "C" fn(CuContext) -> CuResult),
            cuCtxPushCurrent_v2: sym!(
                cuCtxPushCurrent_v2,
                unsafe extern "C" fn(CuContext) -> CuResult
            ),
            cuCtxPopCurrent_v2: sym!(
                cuCtxPopCurrent_v2,
                unsafe extern "C" fn(*mut CuContext) -> CuResult
            ),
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

/// RAII guard that temporarily pushes `target_ctx` onto the calling thread's CUDA context stack
/// if it differs from `cuCtxGetCurrent`, and pops it on Drop to preserve the caller's context.
struct ContextGuard<'a> {
    drv: &'a DriverFns,
    pushed: bool,
}

impl<'a> ContextGuard<'a> {
    fn enter(ctx: &'a CudaContextHandle) -> Result<Self, CudaError> {
        let mut cur: CuContext = ptr::null_mut();
        check("cuCtxGetCurrent", unsafe {
            (ctx.drv.cuCtxGetCurrent)(&mut cur)
        })?;
        if cur == ctx.ctx {
            return Ok(Self {
                drv: &ctx.drv,
                pushed: false,
            });
        }
        check("cuCtxPushCurrent_v2", unsafe {
            (ctx.drv.cuCtxPushCurrent_v2)(ctx.ctx)
        })?;
        Ok(Self {
            drv: &ctx.drv,
            pushed: true,
        })
    }
}

impl Drop for ContextGuard<'_> {
    fn drop(&mut self) {
        if self.pushed {
            let mut popped: CuContext = ptr::null_mut();
            let _ = unsafe { (self.drv.cuCtxPopCurrent_v2)(&mut popped) };
        }
    }
}

pub(crate) enum ValidatedModuleImage<'a> {
    Borrowed(&'a [u8]),
    Aligned(Vec<u64>),
    Ptx(Vec<u8>),
}

impl ValidatedModuleImage<'_> {
    fn as_ptr(&self) -> *const c_void {
        match self {
            Self::Borrowed(b) => b.as_ptr() as *const c_void,
            Self::Aligned(v) => v.as_ptr() as *const c_void,
            Self::Ptx(v) => v.as_ptr() as *const c_void,
        }
    }
}

fn copy_aligned_u64(bytes: &[u8]) -> Vec<u64> {
    let mut buf = vec![0u64; bytes.len().div_ceil(8)];
    // SAFETY: `buf` is freshly allocated with byte capacity `>= bytes.len()`.
    unsafe {
        ptr::copy_nonoverlapping(bytes.as_ptr(), buf.as_mut_ptr() as *mut u8, bytes.len());
    }
    buf
}

/// Validates a CUDA fatbin, ELF64 cubin, or PTX image before passing it to `cuModuleLoadDataEx`.
pub(crate) fn validate_module_image(image: &[u8]) -> Result<ValidatedModuleImage<'_>, CudaError> {
    if image.is_empty() {
        return Err(CudaError::ZeroSize);
    }

    if image.len() >= 4 && u32::from_le_bytes(image[0..4].try_into().unwrap()) == FATBIN_MAGIC {
        if image.len() < FATBIN_HEADER_MIN_SIZE {
            return Err(CudaError::InvalidArg(format!(
                "truncated fatbin header: {} bytes (< {})",
                image.len(),
                FATBIN_HEADER_MIN_SIZE
            )));
        }
        let header_size = u16::from_le_bytes(image[6..8].try_into().unwrap()) as usize;
        if header_size < FATBIN_HEADER_MIN_SIZE {
            return Err(CudaError::InvalidArg(format!(
                "invalid fatbin header_size {header_size} (< {FATBIN_HEADER_MIN_SIZE})"
            )));
        }
        let fat_size_u64 = u64::from_le_bytes(image[8..16].try_into().unwrap());
        if fat_size_u64 == 0 {
            return Err(CudaError::InvalidArg("fatbin payload size is zero".into()));
        }
        let fat_size = usize::try_from(fat_size_u64)
            .map_err(|_| CudaError::InvalidArg("fatbin size overflows usize".into()))?;
        let total_size = header_size
            .checked_add(fat_size)
            .ok_or_else(|| CudaError::InvalidArg("fatbin header_size + fat_size overflow".into()))?;
        if total_size > image.len() {
            return Err(CudaError::InvalidArg(format!(
                "truncated fatbin image: declared {total_size} bytes, got {}",
                image.len()
            )));
        }

        // Walk inner fatbin entry headers to verify all entries lie within [header_size, total_size].
        let mut off = header_size;
        while off < total_size {
            if total_size - off < FATBIN_ENTRY_HEADER_MIN_SIZE {
                return Err(CudaError::InvalidArg(format!(
                    "truncated fatbin entry header at offset {off}"
                )));
            }
            let entry_hdr_size =
                u32::from_le_bytes(image[off + 4..off + 8].try_into().unwrap()) as usize;
            if entry_hdr_size < FATBIN_ENTRY_HEADER_MIN_SIZE {
                return Err(CudaError::InvalidArg(format!(
                    "invalid fatbin entry header_size {entry_hdr_size} at offset {off}"
                )));
            }
            let payload_u64 = u64::from_le_bytes(image[off + 8..off + 16].try_into().unwrap());
            let payload_size = usize::try_from(payload_u64).map_err(|_| {
                CudaError::InvalidArg(format!("fatbin entry payload size overflow at offset {off}"))
            })?;
            let entry_total = entry_hdr_size
                .checked_add(payload_size)
                .ok_or_else(|| {
                    CudaError::InvalidArg(format!("fatbin entry size overflow at offset {off}"))
                })?;
            let next = off.checked_add(entry_total).ok_or_else(|| {
                CudaError::InvalidArg(format!("fatbin entry offset overflow at offset {off}"))
            })?;
            if next > total_size {
                return Err(CudaError::InvalidArg(format!(
                    "fatbin entry at offset {off} extends to {next} beyond fatbin size {total_size}"
                )));
            }
            off = next;
        }

        let slice = &image[..total_size];
        if (slice.as_ptr() as usize) % 8 != 0 {
            return Ok(ValidatedModuleImage::Aligned(copy_aligned_u64(slice)));
        }
        return Ok(ValidatedModuleImage::Borrowed(slice));
    }

    if image.starts_with(b"\x7fELF") {
        if image.len() < ELF64_HEADER_MIN_SIZE {
            return Err(CudaError::InvalidArg(format!(
                "truncated ELF64 cubin image: {} bytes (< {})",
                image.len(),
                ELF64_HEADER_MIN_SIZE
            )));
        }
        if (image.as_ptr() as usize) % 8 != 0 {
            return Ok(ValidatedModuleImage::Aligned(copy_aligned_u64(image)));
        }
        return Ok(ValidatedModuleImage::Borrowed(image));
    }

    // Otherwise treat as PTX source text: reject empty or interior NUL bytes and guarantee a trailing NUL.
    let body = image.strip_suffix(b"\0").unwrap_or(image);
    if body.is_empty() {
        return Err(CudaError::InvalidArg("empty PTX image".into()));
    }
    if body.contains(&0) {
        return Err(CudaError::InvalidArg(
            "PTX image contains interior NUL byte".into(),
        ));
    }
    let mut ptx = Vec::with_capacity(body.len() + 1);
    ptx.extend_from_slice(body);
    ptx.push(0);
    Ok(ValidatedModuleImage::Ptx(ptx))
}

/// Queries CUDA device `(name, total_mem_bytes)` using only context-free Driver API calls
/// (`cuDeviceGet`, `cuDeviceGetName`, `cuDeviceTotalMem_v2`) without calling `cuDevicePrimaryCtxRetain`.
pub fn device_info(ordinal: i32) -> Result<(String, usize), CudaError> {
    let drv = load_driver_once()?;
    let mut count: c_int = 0;
    check("cuDeviceGetCount", unsafe {
        (drv.cuDeviceGetCount)(&mut count)
    })?;
    if ordinal < 0 || ordinal >= count {
        return Err(CudaError::InvalidDevice(ordinal, count));
    }
    let mut dev: CuDevice = 0;
    check("cuDeviceGet", unsafe { (drv.cuDeviceGet)(&mut dev, ordinal) })?;

    let mut name_buf = [0u8; 256];
    check("cuDeviceGetName", unsafe {
        (drv.cuDeviceGetName)(name_buf.as_mut_ptr() as *mut c_char, 256, dev)
    })?;
    name_buf[255] = 0;
    let name = unsafe { CStr::from_ptr(name_buf.as_ptr() as *const c_char) }
        .to_string_lossy()
        .into_owned();

    let mut total_mem_bytes: usize = 0;
    check("cuDeviceTotalMem_v2", unsafe {
        (drv.cuDeviceTotalMem_v2)(&mut total_mem_bytes, dev)
    })?;
    Ok((name, total_mem_bytes))
}

/// Primary-context CUDA handle shared safely across background copy threads and PyTorch.
pub struct CudaContextHandle {
    drv: Arc<DriverFns>,
    device: CuDevice,
    ordinal: i32,
    ctx: CuContext,
    info: CudaDeviceInfo,
}

// SAFETY: CUDA primary contexts are thread-safe when scoped via `ContextGuard` push/pop.
unsafe impl Send for CudaContextHandle {}
unsafe impl Sync for CudaContextHandle {}

impl CudaContextHandle {
    pub fn device_count() -> Result<i32, CudaError> {
        let drv = load_driver_once()?;
        let mut count: c_int = 0;
        check("cuDeviceGetCount", unsafe {
            (drv.cuDeviceGetCount)(&mut count)
        })?;
        Ok(count)
    }

    /// Context-free device query returning `(name, total_mem_bytes)` without retaining a CUDA context.
    pub fn device_info(ordinal: i32) -> Result<(String, usize), CudaError> {
        device_info(ordinal)
    }

    /// Returns the calling thread's current `CUcontext` (`cuCtxGetCurrent`).
    pub fn current_context() -> Result<CuContext, CudaError> {
        let drv = load_driver_once()?;
        let mut cur: CuContext = ptr::null_mut();
        check("cuCtxGetCurrent", unsafe { (drv.cuCtxGetCurrent)(&mut cur) })?;
        Ok(cur)
    }

    pub fn retain_primary(ordinal: i32) -> Result<Arc<Self>, CudaError> {
        let drv = load_driver_once()?;
        let mut count: c_int = 0;
        check("cuDeviceGetCount", unsafe {
            (drv.cuDeviceGetCount)(&mut count)
        })?;
        if ordinal < 0 || ordinal >= count {
            return Err(CudaError::InvalidDevice(ordinal, count));
        }
        let mut dev: CuDevice = 0;
        check("cuDeviceGet", unsafe { (drv.cuDeviceGet)(&mut dev, ordinal) })?;

        let mut name_buf = [0u8; 256];
        check("cuDeviceGetName", unsafe {
            (drv.cuDeviceGetName)(name_buf.as_mut_ptr() as *mut c_char, 256, dev)
        })?;
        name_buf[255] = 0;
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

        Ok(Arc::new(Self {
            drv,
            device: dev,
            ordinal,
            ctx,
            info: CudaDeviceInfo {
                ordinal,
                name,
                total_mem_bytes,
            },
        }))
    }

    pub(crate) fn raw_ctx(&self) -> CuContext {
        self.ctx
    }

    pub fn info(&self) -> &CudaDeviceInfo {
        &self.info
    }

    pub fn ordinal(&self) -> i32 {
        self.ordinal
    }

    /// Explicitly binds this primary context as the calling thread's current CUDA context.
    /// Internal operations do NOT call this; they use RAII push/pop `ContextGuard` instead.
    pub fn bind_current_thread(&self) -> Result<(), CudaError> {
        check("cuCtxSetCurrent", unsafe {
            (self.drv.cuCtxSetCurrent)(self.ctx)
        })
    }

    pub fn create_stream(self: &Arc<Self>) -> Result<CudaStream, CudaError> {
        let _guard = ContextGuard::enter(self)?;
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
        let _guard = ContextGuard::enter(self)?;
        let mut ptr_out: *mut c_void = ptr::null_mut();
        check("cuMemHostAlloc", unsafe {
            (self.drv.cuMemHostAlloc)(&mut ptr_out, bytes, CU_MEMHOSTALLOC_PORTABLE)
        })?;
        if ptr_out.is_null() {
            return Err(CudaError::Api {
                op: "cuMemHostAlloc",
                code: 2,
            });
        }
        // SAFETY: `cuMemHostAlloc` succeeded for `bytes` writable host bytes; zero-initializing
        // prevents exposing uninitialized memory UB through `as_slice()` / `as_mut_slice()`.
        unsafe {
            ptr::write_bytes(ptr_out as *mut u8, 0, bytes);
        }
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
        let _guard = ContextGuard::enter(self)?;
        let mut dptr: CuDevicePtr = 0;
        check("cuMemAlloc_v2", unsafe {
            (self.drv.cuMemAlloc_v2)(&mut dptr, bytes)
        })?;
        Ok(DeviceBuffer {
            ctx: Arc::clone(self),
            dptr,
            len: bytes,
        })
    }

    /// Loads a compiled multi-SM `.fatbin`, ELF64 cubin, or PTX image into the active primary CUDA context.
    pub fn load_module_data(self: &Arc<Self>, image: &[u8]) -> Result<CudaModule, CudaError> {
        let validated = validate_module_image(image)?;
        let _guard = ContextGuard::enter(self)?;
        let mut module: CuModule = ptr::null_mut();
        check("cuModuleLoadDataEx", unsafe {
            (self.drv.cuModuleLoadDataEx)(
                &mut module,
                validated.as_ptr(),
                0,
                ptr::null_mut(),
                ptr::null_mut(),
            )
        })?;
        Ok(CudaModule {
            inner: Arc::new(CudaModuleInner {
                ctx: Arc::clone(self),
                raw: module,
            }),
        })
    }
}

struct CudaModuleInner {
    ctx: Arc<CudaContextHandle>,
    raw: CuModule,
}

unsafe impl Send for CudaModuleInner {}
unsafe impl Sync for CudaModuleInner {}

impl Drop for CudaModuleInner {
    fn drop(&mut self) {
        if let Ok(_guard) = ContextGuard::enter(&self.ctx) {
            let _ = unsafe { (self.ctx.drv.cuModuleUnload)(self.raw) };
        }
    }
}

/// Loaded CUDA fatbin/PTX module owning its `CUmodule` handle via reference-counted inner state.
pub struct CudaModule {
    inner: Arc<CudaModuleInner>,
}

unsafe impl Send for CudaModule {}
unsafe impl Sync for CudaModule {}

impl CudaModule {
    pub fn function(&self, name: &str) -> Result<CudaFunction, CudaError> {
        let _guard = ContextGuard::enter(&self.inner.ctx)?;
        let cname = std::ffi::CString::new(name)
            .map_err(|_| CudaError::InvalidArg(format!("kernel name contains NUL byte: {name:?}")))?;
        let mut func: CuFunction = ptr::null_mut();
        check("cuModuleGetFunction", unsafe {
            (self.inner.ctx.drv.cuModuleGetFunction)(&mut func, self.inner.raw, cname.as_ptr())
        })?;
        Ok(CudaFunction {
            ctx: Arc::clone(&self.inner.ctx),
            _module: Arc::clone(&self.inner),
            raw: func,
        })
    }
}

/// Handle to a kernel entry point inside a loaded `CudaModule`.
/// Keeps its parent `CUmodule` alive even if the original `CudaModule` handle is dropped.
pub struct CudaFunction {
    ctx: Arc<CudaContextHandle>,
    _module: Arc<CudaModuleInner>,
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
        if self.ctx.ctx != stream.ctx.ctx {
            return Err(CudaError::ContextMismatch);
        }
        let _guard = ContextGuard::enter(&self.ctx)?;
        check(
            "cuLaunchKernel",
            (self.ctx.drv.cuLaunchKernel)(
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
            ),
        )
    }
}

impl Drop for CudaContextHandle {
    fn drop(&mut self) {
        let _guard = ContextGuard::enter(self);
        let _ = unsafe { (self.drv.cuDevicePrimaryCtxRelease_v2)(self.device) };
    }
}

pub struct CudaStream {
    ctx: Arc<CudaContextHandle>,
    raw: CuStream,
}

// SAFETY: CUDA stream handles can be passed across threads; every call scopes the context via `ContextGuard`.
unsafe impl Send for CudaStream {}
unsafe impl Sync for CudaStream {}

impl CudaStream {
    pub fn raw(&self) -> CuStream {
        self.raw
    }

    pub(crate) fn raw_ctx(&self) -> CuContext {
        self.ctx.raw_ctx()
    }

    /// Asynchronously copies `bytes` from pinned host buffer `src` to device buffer `dst` on `self`.
    ///
    /// # Safety
    /// Because the copy executes asynchronously on `self`, the caller must guarantee that `src`
    /// and `dst` remain alive and free of conflicting host/device reads or writes until `self`
    /// is synchronized (via `stream.synchronize()` or an event recorded on `self`).
    pub unsafe fn copy_htod_async(
        &self,
        dst: &DeviceBuffer,
        src: &PinnedBuffer,
        bytes: usize,
    ) -> Result<(), CudaError> {
        if self.ctx.ctx != dst.ctx.ctx || self.ctx.ctx != src.ctx.ctx {
            return Err(CudaError::ContextMismatch);
        }
        if bytes > dst.len || bytes > src.len {
            return Err(CudaError::InvalidArg(format!(
                "copy_htod_async bytes ({bytes}) exceeds buffer lengths (dst={}, src={})",
                dst.len, src.len
            )));
        }
        let _guard = ContextGuard::enter(&self.ctx)?;
        check(
            "cuMemcpyHtoDAsync_v2",
            (self.ctx.drv.cuMemcpyHtoDAsync_v2)(
                dst.dptr,
                src.ptr as *const c_void,
                bytes,
                self.raw,
            ),
        )
    }

    /// Asynchronously copies `bytes` from device buffer `src` to pinned host buffer `dst` on `self`.
    ///
    /// # Safety
    /// Because the copy executes asynchronously on `self`, the caller must guarantee that `dst`
    /// and `src` remain alive and that `dst` is neither read nor written on the host until `self`
    /// is synchronized (via `stream.synchronize()` or an event recorded on `self`).
    pub unsafe fn copy_dtoh_async(
        &self,
        dst: &mut PinnedBuffer,
        src: &DeviceBuffer,
        bytes: usize,
    ) -> Result<(), CudaError> {
        if self.ctx.ctx != dst.ctx.ctx || self.ctx.ctx != src.ctx.ctx {
            return Err(CudaError::ContextMismatch);
        }
        if bytes > dst.len || bytes > src.len {
            return Err(CudaError::InvalidArg(format!(
                "copy_dtoh_async bytes ({bytes}) exceeds buffer lengths (dst={}, src={})",
                dst.len, src.len
            )));
        }
        let _guard = ContextGuard::enter(&self.ctx)?;
        check(
            "cuMemcpyDtoHAsync_v2",
            (self.ctx.drv.cuMemcpyDtoHAsync_v2)(
                dst.ptr as *mut c_void,
                src.dptr,
                bytes,
                self.raw,
            ),
        )
    }

    /// Copies arbitrary GPU pointer (e.g. a PyTorch tensor's `data_ptr()`) into pinned host RAM asynchronously.
    ///
    /// # Safety
    /// Caller must ensure `src_dptr` points to at least `bytes` valid CUDA device bytes in this context
    /// and that `dst` remains alive and untouched on the host until `self` is synchronized.
    pub unsafe fn copy_raw_dtoh_async(
        &self,
        dst: &mut PinnedBuffer,
        src_dptr: CuDevicePtr,
        bytes: usize,
    ) -> Result<(), CudaError> {
        if self.ctx.ctx != dst.ctx.ctx {
            return Err(CudaError::ContextMismatch);
        }
        if bytes > dst.len {
            return Err(CudaError::InvalidArg(format!(
                "copy_raw_dtoh_async bytes ({bytes}) exceeds dst length ({})",
                dst.len
            )));
        }
        let _guard = ContextGuard::enter(&self.ctx)?;
        check(
            "cuMemcpyDtoHAsync_v2",
            (self.ctx.drv.cuMemcpyDtoHAsync_v2)(dst.ptr as *mut c_void, src_dptr, bytes, self.raw),
        )
    }

    pub fn record_event(&self) -> Result<CudaEvent, CudaError> {
        let _guard = ContextGuard::enter(&self.ctx)?;
        let mut ev: CuEvent = ptr::null_mut();
        check("cuEventCreate", unsafe {
            (self.ctx.drv.cuEventCreate)(&mut ev, CU_EVENT_DISABLE_TIMING)
        })?;
        // Wrap in RAII `CudaEvent` immediately so `cuEventRecord` failure never leaks `ev`.
        let event = CudaEvent {
            ctx: Arc::clone(&self.ctx),
            raw: ev,
        };
        check("cuEventRecord", unsafe {
            (self.ctx.drv.cuEventRecord)(event.raw, self.raw)
        })?;
        Ok(event)
    }

    pub fn synchronize(&self) -> Result<(), CudaError> {
        let _guard = ContextGuard::enter(&self.ctx)?;
        check("cuStreamSynchronize", unsafe {
            (self.ctx.drv.cuStreamSynchronize)(self.raw)
        })
    }
}

impl Drop for CudaStream {
    fn drop(&mut self) {
        if let Ok(_guard) = ContextGuard::enter(&self.ctx) {
            let _ = unsafe { (self.ctx.drv.cuStreamDestroy_v2)(self.raw) };
        }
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
        let _guard = ContextGuard::enter(&self.ctx)?;
        check("cuEventSynchronize", unsafe {
            (self.ctx.drv.cuEventSynchronize)(self.raw)
        })
    }
}

impl Drop for CudaEvent {
    fn drop(&mut self) {
        if let Ok(_guard) = ContextGuard::enter(&self.ctx) {
            let _ = unsafe { (self.ctx.drv.cuEventDestroy_v2)(self.raw) };
        }
    }
}

/// Page-locked (pinned) host memory allocated via `cuMemHostAlloc` and zero-initialized on creation.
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
        // SAFETY: Valid zero-initialized pinned memory of `self.len` bytes.
        unsafe { std::slice::from_raw_parts(self.ptr, self.len) }
    }

    pub fn as_mut_slice(&mut self) -> &mut [u8] {
        // SAFETY: Exclusive `&mut self` access to valid zero-initialized pinned memory of `self.len` bytes.
        unsafe { std::slice::from_raw_parts_mut(self.ptr, self.len) }
    }
}

impl Drop for PinnedBuffer {
    fn drop(&mut self) {
        if let Ok(_guard) = ContextGuard::enter(&self.ctx) {
            let _ = unsafe { (self.ctx.drv.cuMemFreeHost)(self.ptr as *mut c_void) };
        }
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
        if let Ok(_guard) = ContextGuard::enter(&self.ctx) {
            let _ = unsafe { (self.ctx.drv.cuMemFree_v2)(self.dptr) };
        }
    }
}
