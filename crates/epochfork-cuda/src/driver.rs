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
pub const CUDA_ERROR_NOT_READY: CuResult = 600;
pub const CU_STREAM_NON_BLOCKING: c_uint = 0x1;
pub const CU_EVENT_DISABLE_TIMING: c_uint = 0x2;
pub const CU_MEMHOSTALLOC_PORTABLE: c_uint = 0x1;
const CU_POINTER_ATTRIBUTE_MEMORY_TYPE: c_int = 2;
const CU_POINTER_ATTRIBUTE_DEVICE_ORDINAL: c_int = 9;
const CU_MEMORYTYPE_DEVICE: c_uint = 2;
const CU_JIT_ERROR_LOG_BUFFER: c_int = 5;
const CU_JIT_ERROR_LOG_BUFFER_SIZE_BYTES: c_int = 6;

const FATBIN_MAGIC: u32 = 0xBA55_ED50;
const FATBIN_HEADER_MIN_SIZE: usize = 16;
const FATBIN_ENTRY_HEADER_MIN_SIZE: usize = 64;
const ELF64_HEADER_MIN_SIZE: usize = 64;

#[cfg(windows)]
const LOAD_LIBRARY_SEARCH_SYSTEM32: u32 = 0x0000_0800;

#[derive(Debug, Error)]
pub enum CudaError {
    #[error("CUDA driver library not available: {0}")]
    DriverUnavailable(String),
    #[error("CUDA Driver API error in {op}: code {code}")]
    Api { op: &'static str, code: CuResult },
    #[error("CUDA Driver API error in {op}: code {code} ({detail})")]
    ApiDetail {
        op: &'static str,
        code: CuResult,
        detail: String,
    },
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
    cuStreamWaitEvent: unsafe extern "C" fn(CuStream, CuEvent, c_uint) -> CuResult,
    cuEventCreate: unsafe extern "C" fn(*mut CuEvent, c_uint) -> CuResult,
    cuEventDestroy_v2: unsafe extern "C" fn(CuEvent) -> CuResult,
    cuEventRecord: unsafe extern "C" fn(CuEvent, CuStream) -> CuResult,
    cuEventSynchronize: unsafe extern "C" fn(CuEvent) -> CuResult,
    cuEventQuery: unsafe extern "C" fn(CuEvent) -> CuResult,
    cuPointerGetAttribute: unsafe extern "C" fn(*mut c_void, c_int, CuDevicePtr) -> CuResult,
    cuMemAllocAsync: Option<unsafe extern "C" fn(*mut CuDevicePtr, usize, CuStream) -> CuResult>,
    cuMemFreeAsync: Option<unsafe extern "C" fn(CuDevicePtr, CuStream) -> CuResult>,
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

        macro_rules! opt_sym {
            ($name:ident, $ty:ty) => {{
                unsafe {
                    lib.get::<$ty>(concat!(stringify!($name), "\0").as_bytes())
                        .ok()
                        .map(|s| *s)
                }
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
            cuStreamWaitEvent: sym!(
                cuStreamWaitEvent,
                unsafe extern "C" fn(CuStream, CuEvent, c_uint) -> CuResult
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
            cuEventQuery: sym!(cuEventQuery, unsafe extern "C" fn(CuEvent) -> CuResult),
            cuPointerGetAttribute: sym!(
                cuPointerGetAttribute,
                unsafe extern "C" fn(*mut c_void, c_int, CuDevicePtr) -> CuResult
            ),
            cuMemAllocAsync: opt_sym!(
                cuMemAllocAsync,
                unsafe extern "C" fn(*mut CuDevicePtr, usize, CuStream) -> CuResult
            ),
            cuMemFreeAsync: opt_sym!(
                cuMemFreeAsync,
                unsafe extern "C" fn(CuDevicePtr, CuStream) -> CuResult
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
        let version = u16::from_le_bytes(image[4..6].try_into().unwrap());
        if version != 1 {
            return Err(CudaError::InvalidArg(format!(
                "unsupported fatbin outer version {version} (expected 1)"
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
        // Validate ELF64 little-endian header & program/section table bounds so cuModuleLoadDataEx
        // can never read out of bounds past `image`.
        if image[4] != 2 || image[5] != 1 {
            return Err(CudaError::InvalidArg(format!(
                "unsupported ELF cubin class/endianness ({}, {})",
                image[4], image[5]
            )));
        }
        let e_phoff = u64::from_le_bytes(image[32..40].try_into().unwrap());
        let e_shoff = u64::from_le_bytes(image[40..48].try_into().unwrap());
        let e_phentsize = u16::from_le_bytes(image[54..56].try_into().unwrap()) as u64;
        let e_phnum = u16::from_le_bytes(image[56..58].try_into().unwrap()) as u64;
        let e_shentsize = u16::from_le_bytes(image[58..60].try_into().unwrap()) as u64;
        let e_shnum = u16::from_le_bytes(image[60..62].try_into().unwrap()) as u64;
        let img_len = image.len() as u64;

        if e_phnum > 0 {
            if e_phentsize < 56 {
                return Err(CudaError::InvalidArg(format!(
                    "invalid ELF64 e_phentsize {e_phentsize} (< 56)"
                )));
            }
            let ph_table_end = e_phentsize
                .checked_mul(e_phnum)
                .and_then(|n| e_phoff.checked_add(n))
                .ok_or_else(|| CudaError::InvalidArg("ELF64 program header table overflow".into()))?;
            if ph_table_end > img_len {
                return Err(CudaError::InvalidArg(format!(
                    "ELF64 program header table end ({ph_table_end}) exceeds image len ({img_len})"
                )));
            }
            for i in 0..e_phnum {
                let off = (e_phoff + i * e_phentsize) as usize;
                let p_offset = u64::from_le_bytes(image[off + 8..off + 16].try_into().unwrap());
                let p_filesz = u64::from_le_bytes(image[off + 32..off + 40].try_into().unwrap());
                let seg_end = p_offset
                    .checked_add(p_filesz)
                    .ok_or_else(|| CudaError::InvalidArg("ELF64 segment range overflow".into()))?;
                if seg_end > img_len {
                    return Err(CudaError::InvalidArg(format!(
                        "ELF64 segment {i} end ({seg_end}) exceeds image len ({img_len})"
                    )));
                }
            }
        }
        if e_shnum > 0 {
            if e_shentsize < 64 {
                return Err(CudaError::InvalidArg(format!(
                    "invalid ELF64 e_shentsize {e_shentsize} (< 64)"
                )));
            }
            let sh_table_end = e_shentsize
                .checked_mul(e_shnum)
                .and_then(|n| e_shoff.checked_add(n))
                .ok_or_else(|| CudaError::InvalidArg("ELF64 section header table overflow".into()))?;
            if sh_table_end > img_len {
                return Err(CudaError::InvalidArg(format!(
                    "ELF64 section header table end ({sh_table_end}) exceeds image len ({img_len})"
                )));
            }
            for i in 0..e_shnum {
                let off = (e_shoff + i * e_shentsize) as usize;
                let sh_type = u32::from_le_bytes(image[off + 4..off + 8].try_into().unwrap());
                if sh_type == 8 {
                    // SHT_NOBITS occupies no bytes in the file image.
                    continue;
                }
                let sh_offset = u64::from_le_bytes(image[off + 24..off + 32].try_into().unwrap());
                let sh_size = u64::from_le_bytes(image[off + 32..off + 40].try_into().unwrap());
                let sec_end = sh_offset
                    .checked_add(sh_size)
                    .ok_or_else(|| CudaError::InvalidArg("ELF64 section range overflow".into()))?;
                if sec_end > img_len {
                    return Err(CudaError::InvalidArg(format!(
                        "ELF64 section {i} end ({sec_end}) exceeds image len ({img_len})"
                    )));
                }
            }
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

    /// Records a CUDA event on an arbitrary external/borrowed stream (e.g. PyTorch's
    /// `torch.cuda.current_stream().cuda_stream`) without taking ownership of that stream.
    ///
    /// # Safety
    /// `raw_stream` must be a valid CUDA stream handle for this context (or null for default stream).
    pub unsafe fn record_event_on_raw_stream(
        self: &Arc<Self>,
        raw_stream: CuStream,
    ) -> Result<CudaEvent, CudaError> {
        let _guard = ContextGuard::enter(self)?;
        let mut ev: CuEvent = ptr::null_mut();
        check(
            "cuEventCreate",
            (self.drv.cuEventCreate)(&mut ev, CU_EVENT_DISABLE_TIMING),
        )?;
        let event = CudaEvent {
            ctx: Arc::clone(self),
            raw: ev,
        };
        check(
            "cuEventRecord",
            (self.drv.cuEventRecord)(event.raw, raw_stream),
        )?;
        Ok(event)
    }

    /// Validates that `dptr` is a real CUDA device pointer owned by this device ordinal
    /// and that `dptr + bytes` does not overflow.
    pub fn validate_device_ptr(&self, dptr: CuDevicePtr, bytes: usize) -> Result<(), CudaError> {
        if bytes == 0 {
            return Ok(());
        }
        if dptr == 0 {
            return Err(CudaError::InvalidArg("CUDA device pointer is null".into()));
        }
        if dptr.checked_add(bytes as u64).is_none() {
            return Err(CudaError::InvalidArg(format!(
                "CUDA device pointer range overflow ({dptr:#x} + {bytes})"
            )));
        }
        let _guard = ContextGuard::enter(self)?;
        let mut mem_type: c_uint = 0;
        check("cuPointerGetAttribute(MEMORY_TYPE)", unsafe {
            (self.drv.cuPointerGetAttribute)(
                &mut mem_type as *mut c_uint as *mut c_void,
                CU_POINTER_ATTRIBUTE_MEMORY_TYPE,
                dptr,
            )
        })?;
        if mem_type != CU_MEMORYTYPE_DEVICE {
            return Err(CudaError::InvalidArg(format!(
                "pointer {dptr:#x} is not CUDA device memory (memory_type={mem_type})"
            )));
        }
        let mut dev_ord: c_int = -1;
        check("cuPointerGetAttribute(DEVICE_ORDINAL)", unsafe {
            (self.drv.cuPointerGetAttribute)(
                &mut dev_ord as *mut c_int as *mut c_void,
                CU_POINTER_ATTRIBUTE_DEVICE_ORDINAL,
                dptr,
            )
        })?;
        if dev_ord != self.ordinal {
            return Err(CudaError::InvalidArg(format!(
                "pointer {dptr:#x} belongs to cuda:{dev_ord}, expected cuda:{}",
                self.ordinal
            )));
        }
        Ok(())
    }

    /// Allocates device memory asynchronously on `stream` via `cuMemAllocAsync` when supported,
    /// falling back to `cuMemAlloc_v2` on older drivers (<11.2).
    pub fn alloc_device_async(
        self: &Arc<Self>,
        bytes: usize,
        stream: &CudaStream,
    ) -> Result<DeviceBuffer, CudaError> {
        if bytes == 0 {
            return Err(CudaError::ZeroSize);
        }
        if self.ctx != stream.ctx.ctx {
            return Err(CudaError::ContextMismatch);
        }
        if let (Some(alloc_fn), Some(_free_fn)) = (self.drv.cuMemAllocAsync, self.drv.cuMemFreeAsync)
        {
            let _guard = ContextGuard::enter(self)?;
            let mut dptr: CuDevicePtr = 0;
            if unsafe { alloc_fn(&mut dptr, bytes, stream.raw) } == CUDA_SUCCESS && dptr != 0 {
                return Ok(DeviceBuffer {
                    ctx: Arc::clone(self),
                    dptr,
                    len: bytes,
                    allocated_async: true,
                });
            }
        }
        self.alloc_device(bytes)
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
            allocated_async: false,
        })
    }

    /// Loads a compiled multi-SM `.fatbin`, ELF64 cubin, or PTX image into the active primary CUDA context.
    pub fn load_module_data(self: &Arc<Self>, image: &[u8]) -> Result<CudaModule, CudaError> {
        let validated = validate_module_image(image)?;
        let _guard = ContextGuard::enter(self)?;
        let mut module: CuModule = ptr::null_mut();
        let mut err_buf = [0u8; 4096];
        let mut err_size = err_buf.len();
        let mut opts: [c_int; 2] = [CU_JIT_ERROR_LOG_BUFFER, CU_JIT_ERROR_LOG_BUFFER_SIZE_BYTES];
        let mut opt_vals: [*mut c_void; 2] = [
            err_buf.as_mut_ptr() as *mut c_void,
            err_size as *mut c_void,
        ];
        let rc = unsafe {
            (self.drv.cuModuleLoadDataEx)(
                &mut module,
                validated.as_ptr(),
                opts.len() as c_uint,
                opts.as_mut_ptr(),
                opt_vals.as_mut_ptr(),
            )
        };
        if rc != CUDA_SUCCESS {
            err_size = (opt_vals[1] as usize).min(err_buf.len());
            let detail = if err_size > 0 {
                let raw = &err_buf[..err_size];
                let nul_pos = raw.iter().position(|&b| b == 0).unwrap_or(raw.len());
                String::from_utf8_lossy(&raw[..nul_pos]).trim().to_string()
            } else {
                String::new()
            };
            if !detail.is_empty() {
                return Err(CudaError::ApiDetail {
                    op: "cuModuleLoadDataEx",
                    code: rc,
                    detail,
                });
            }
            return Err(CudaError::Api {
                op: "cuModuleLoadDataEx",
                code: rc,
            });
        }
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
        // BUG-02: `cuDevicePrimaryCtxRelease_v2` is device-scoped and must NOT push `self.ctx`
        // onto the caller's thread context stack prior to releasing it.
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
        // PinnedBuffer is allocated with CU_MEMHOSTALLOC_PORTABLE (valid across all CUDA contexts).
        if self.ctx.ctx != dst.ctx.ctx {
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
        // PinnedBuffer is allocated with CU_MEMHOSTALLOC_PORTABLE (valid across all CUDA contexts).
        if self.ctx.ctx != src.ctx.ctx {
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
        if bytes > dst.len {
            return Err(CudaError::InvalidArg(format!(
                "copy_raw_dtoh_async bytes ({bytes}) exceeds dst length ({})",
                dst.len
            )));
        }
        if bytes == 0 {
            return Ok(());
        }
        if src_dptr == 0 {
            return Err(CudaError::InvalidArg(
                "copy_raw_dtoh_async src_dptr must be non-null when bytes > 0".into(),
            ));
        }
        if src_dptr.checked_add(bytes as u64).is_none() {
            return Err(CudaError::InvalidArg(format!(
                "copy_raw_dtoh_async src_dptr range overflow ({src_dptr:#x} + {bytes})"
            )));
        }
        let _guard = ContextGuard::enter(&self.ctx)?;
        check(
            "cuMemcpyDtoHAsync_v2",
            (self.ctx.drv.cuMemcpyDtoHAsync_v2)(dst.ptr as *mut c_void, src_dptr, bytes, self.raw),
        )
    }

    /// Makes all future work submitted to `self` wait GPU-side for `event` without blocking the host CPU.
    pub fn wait_event(&self, event: &CudaEvent) -> Result<(), CudaError> {
        if self.ctx.ctx != event.ctx.ctx {
            return Err(CudaError::ContextMismatch);
        }
        let _guard = ContextGuard::enter(&self.ctx)?;
        check("cuStreamWaitEvent", unsafe {
            (self.ctx.drv.cuStreamWaitEvent)(self.raw, event.raw, 0)
        })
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

    /// Non-blocking check whether all work prior to this event has completed on the GPU.
    pub fn is_ready(&self) -> Result<bool, CudaError> {
        let _guard = ContextGuard::enter(&self.ctx)?;
        let rc = unsafe { (self.ctx.drv.cuEventQuery)(self.raw) };
        if rc == CUDA_SUCCESS {
            Ok(true)
        } else if rc == CUDA_ERROR_NOT_READY {
            Ok(false)
        } else {
            Err(CudaError::Api {
                op: "cuEventQuery",
                code: rc,
            })
        }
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
    allocated_async: bool,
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
            if self.allocated_async {
                if let Some(free_async) = self.ctx.drv.cuMemFreeAsync {
                    if unsafe { free_async(self.dptr, ptr::null_mut()) } == CUDA_SUCCESS {
                        return;
                    }
                }
            }
            let _ = unsafe { (self.ctx.drv.cuMemFree_v2)(self.dptr) };
        }
    }
}
