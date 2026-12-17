//! High-level safe wrappers around EpochFork's multi-SM CUDA fatbin kernels.

use crate::driver::{
    CuDevicePtr, CudaContextHandle, CudaError, CudaFunction, CudaModule, CudaStream,
};
use std::ffi::c_void;
use std::path::Path;
use std::sync::Arc;

const DEFAULT_BLOCK_SIZE: u32 = 256;

/// Validates that a CUDA device pointer is non-null and naturally aligned to `align` bytes.
pub(crate) fn validate_device_ptr(
    name: &'static str,
    dptr: CuDevicePtr,
    align: u64,
) -> Result<(), CudaError> {
    if dptr == 0 {
        return Err(CudaError::InvalidArg(format!(
            "{name} device pointer must be non-null"
        )));
    }
    if align > 1 && (dptr % align) != 0 {
        return Err(CudaError::InvalidArg(format!(
            "{name} device pointer {dptr:#x} is not {align}-byte aligned"
        )));
    }
    Ok(())
}

/// Computes an uncapped 1D CUDA grid dimension for `n` elements and `block` threads/block,
/// rejecting `block == 0` or any grid count exceeding `i32::MAX` (preventing `u32` wraparound
/// truncation while preserving full coverage for prebuilt non-grid-stride fatbin kernels).
pub(crate) fn checked_grid_dim_1d(n: u64, block: u32) -> Result<u32, CudaError> {
    if block == 0 {
        return Err(CudaError::InvalidArg(
            "CUDA block size must be > 0".to_string(),
        ));
    }
    if n == 0 {
        return Ok(0);
    }
    let blocks = n.div_ceil(block as u64);
    if blocks > i32::MAX as u64 {
        return Err(CudaError::InvalidArg(format!(
            "CUDA 1D grid dimension {blocks} exceeds i32::MAX ({}) for n={n}",
            i32::MAX
        )));
    }
    Ok(blocks as u32)
}

/// Disarmable RAII guard that synchronizes `stream` before owned device/pinned scratch buffers drop
/// if any error or unwind occurs after an async kernel/copy has been enqueued.
struct StreamSyncGuard<'a> {
    stream: &'a CudaStream,
    armed: bool,
}

impl<'a> StreamSyncGuard<'a> {
    fn new(stream: &'a CudaStream) -> Self {
        Self {
            stream,
            armed: false,
        }
    }

    fn arm(&mut self) {
        self.armed = true;
    }

    fn disarm(&mut self) {
        self.armed = false;
    }
}

impl Drop for StreamSyncGuard<'_> {
    fn drop(&mut self) {
        if self.armed {
            let _ = self.stream.synchronize();
        }
    }
}

pub struct EpochForkGpuKernels {
    ctx: Arc<CudaContextHandle>,
    _module: CudaModule,
    f_unpack_u16_to_i64: CudaFunction,
    f_build_varlen_positions: CudaFunction,
    f_tensor_checksum_u32: CudaFunction,
    f_delta_encode_bf16: CudaFunction,
    f_delta_decode_bf16: CudaFunction,
}

impl EpochForkGpuKernels {
    pub fn load_from_bytes(ctx: Arc<CudaContextHandle>, fatbin: &[u8]) -> Result<Self, CudaError> {
        let module = ctx.load_module_data(fatbin)?;
        let f_unpack_u16_to_i64 = module.function("epfk_unpack_u16_to_i64")?;
        let f_build_varlen_positions = module.function("epfk_build_varlen_positions")?;
        let f_tensor_checksum_u32 = module.function("epfk_tensor_checksum_u32")?;
        let f_delta_encode_bf16 = module.function("epfk_delta_encode_bf16_gpu")?;
        let f_delta_decode_bf16 = module.function("epfk_delta_decode_bf16_gpu")?;
        Ok(Self {
            ctx,
            _module: module,
            f_unpack_u16_to_i64,
            f_build_varlen_positions,
            f_tensor_checksum_u32,
            f_delta_encode_bf16,
            f_delta_decode_bf16,
        })
    }

    pub fn load_from_file(
        ctx: Arc<CudaContextHandle>,
        path: impl AsRef<Path>,
    ) -> Result<Self, CudaError> {
        let bytes = std::fs::read(path.as_ref()).map_err(|e| {
            CudaError::DriverUnavailable(format!(
                "failed to read CUDA fatbin '{}': {e}",
                path.as_ref().display()
            ))
        })?;
        Self::load_from_bytes(ctx, &bytes)
    }

    pub fn context(&self) -> &Arc<CudaContextHandle> {
        &self.ctx
    }

    /// Launches `epfk_unpack_u16_to_i64` on `stream`.
    ///
    /// # Safety
    /// Device pointers must be valid for at least `n` elements (`u16` and `i64` respectively).
    pub unsafe fn unpack_u16_to_i64(
        &self,
        stream: &CudaStream,
        mut src_u16_dptr: CuDevicePtr,
        mut dst_i64_dptr: CuDevicePtr,
        mut n: u64,
    ) -> Result<(), CudaError> {
        if n == 0 {
            return Ok(());
        }
        validate_device_ptr("src_u16_dptr", src_u16_dptr, 2)?;
        validate_device_ptr("dst_i64_dptr", dst_i64_dptr, 8)?;
        let block = DEFAULT_BLOCK_SIZE;
        let grid = checked_grid_dim_1d(n, block)?;
        let mut params: [*mut c_void; 3] = [
            &mut src_u16_dptr as *mut CuDevicePtr as *mut c_void,
            &mut dst_i64_dptr as *mut CuDevicePtr as *mut c_void,
            &mut n as *mut u64 as *mut c_void,
        ];
        self.f_unpack_u16_to_i64
            .launch((grid, 1, 1), (block, 1, 1), 0, stream, &mut params)
    }

    /// Launches `epfk_build_varlen_positions` on `stream`.
    ///
    /// # Safety
    /// `cu_seqlens_dptr` has `n_docs + 1` `i32` entries; output pointers have `total_tokens` slots.
    pub unsafe fn build_varlen_positions(
        &self,
        stream: &CudaStream,
        mut cu_seqlens_dptr: CuDevicePtr,
        mut n_docs: u32,
        mut out_pos_ids_dptr: CuDevicePtr,
        mut out_doc_slots_dptr: CuDevicePtr,
        mut total_tokens: u32,
    ) -> Result<(), CudaError> {
        if total_tokens == 0 {
            return Ok(());
        }
        if n_docs == 0 {
            return Err(CudaError::InvalidArg(
                "build_varlen_positions requires n_docs > 0 when total_tokens > 0".to_string(),
            ));
        }
        if n_docs > i32::MAX as u32 {
            return Err(CudaError::InvalidArg(format!(
                "build_varlen_positions n_docs ({n_docs}) exceeds i32::MAX ({})",
                i32::MAX
            )));
        }
        if total_tokens > i32::MAX as u32 {
            return Err(CudaError::InvalidArg(format!(
                "build_varlen_positions total_tokens ({total_tokens}) exceeds i32::MAX ({})",
                i32::MAX
            )));
        }
        validate_device_ptr("cu_seqlens_dptr", cu_seqlens_dptr, 4)?;
        validate_device_ptr("out_pos_ids_dptr", out_pos_ids_dptr, 8)?;
        validate_device_ptr("out_doc_slots_dptr", out_doc_slots_dptr, 4)?;
        let block = DEFAULT_BLOCK_SIZE;
        let grid = checked_grid_dim_1d(total_tokens as u64, block)?;
        let mut params: [*mut c_void; 5] = [
            &mut cu_seqlens_dptr as *mut CuDevicePtr as *mut c_void,
            &mut n_docs as *mut u32 as *mut c_void,
            &mut out_pos_ids_dptr as *mut CuDevicePtr as *mut c_void,
            &mut out_doc_slots_dptr as *mut CuDevicePtr as *mut c_void,
            &mut total_tokens as *mut u32 as *mut c_void,
        ];
        self.f_build_varlen_positions
            .launch((grid, 1, 1), (block, 1, 1), 0, stream, &mut params)
    }

    /// Computes a deterministic parallel GPU 64-bit SplitMix checksum over `n_u32` `u32` words.
    ///
    /// # Safety
    /// `data_dptr` must point to at least `n_u32 * 4` valid CUDA bytes.
    pub unsafe fn tensor_checksum_u32(
        &self,
        stream: &CudaStream,
        mut data_dptr: CuDevicePtr,
        mut n_u32: u64,
    ) -> Result<u64, CudaError> {
        if n_u32 == 0 {
            return Ok(0);
        }
        validate_device_ptr("data_dptr", data_dptr, 4)?;
        if self.ctx.raw_ctx() != stream.raw_ctx() {
            return Err(CudaError::ContextMismatch);
        }

        let block = DEFAULT_BLOCK_SIZE;
        let grid = (n_u32.div_ceil(block as u64)).min(128) as u32;
        let out_bytes = (grid as usize) * std::mem::size_of::<u64>();
        let d_out = self.ctx.alloc_device(out_bytes)?;
        let mut h_out = self.ctx.alloc_pinned(out_bytes)?;
        // Declared AFTER `d_out` and `h_out` so it drops FIRST on error/unwind, synchronizing
        // the stream before GPU/pinned scratch buffers are freed.
        let mut sync_guard = StreamSyncGuard::new(stream);
        let mut out_dptr = d_out.device_ptr();

        let mut params: [*mut c_void; 3] = [
            &mut data_dptr as *mut CuDevicePtr as *mut c_void,
            &mut n_u32 as *mut u64 as *mut c_void,
            &mut out_dptr as *mut CuDevicePtr as *mut c_void,
        ];
        self.f_tensor_checksum_u32
            .launch((grid, 1, 1), (block, 1, 1), 0, stream, &mut params)?;
        sync_guard.arm();
        stream.copy_dtoh_async(&mut h_out, &d_out, out_bytes)?;
        stream.synchronize()?;
        sync_guard.disarm();

        let mut final_hash = 0u64;
        for chunk in h_out.as_slice().chunks_exact(8) {
            final_hash ^= u64::from_le_bytes(chunk.try_into().unwrap());
        }
        Ok(final_hash)
    }

    /// Launches GPU-side Ordered-Float BF16 ZigZag delta + byte-plane split (`out_hi`, `out_lo`).
    ///
    /// # Safety
    /// All device pointers must be valid for at least `n` elements. Output buffers `out_hi_dptr`
    /// and `out_lo_dptr` must NOT alias each other or either input (`__restrict__` CUDA contract).
    pub unsafe fn delta_encode_bf16_gpu(
        &self,
        stream: &CudaStream,
        mut cur_dptr: CuDevicePtr,
        mut base_dptr: CuDevicePtr,
        mut out_hi_dptr: CuDevicePtr,
        mut out_lo_dptr: CuDevicePtr,
        mut n: u64,
    ) -> Result<(), CudaError> {
        if n == 0 {
            return Ok(());
        }
        validate_device_ptr("cur_dptr", cur_dptr, 2)?;
        validate_device_ptr("base_dptr", base_dptr, 2)?;
        validate_device_ptr("out_hi_dptr", out_hi_dptr, 1)?;
        validate_device_ptr("out_lo_dptr", out_lo_dptr, 1)?;
        if out_hi_dptr == out_lo_dptr
            || out_hi_dptr == cur_dptr
            || out_hi_dptr == base_dptr
            || out_lo_dptr == cur_dptr
            || out_lo_dptr == base_dptr
        {
            return Err(CudaError::InvalidArg(
                "delta_encode_bf16_gpu output pointers must not alias inputs or each other".into(),
            ));
        }
        let block = DEFAULT_BLOCK_SIZE;
        let grid = checked_grid_dim_1d(n, block)?;
        let mut params: [*mut c_void; 5] = [
            &mut cur_dptr as *mut CuDevicePtr as *mut c_void,
            &mut base_dptr as *mut CuDevicePtr as *mut c_void,
            &mut out_hi_dptr as *mut CuDevicePtr as *mut c_void,
            &mut out_lo_dptr as *mut CuDevicePtr as *mut c_void,
            &mut n as *mut u64 as *mut c_void,
        ];
        self.f_delta_encode_bf16
            .launch((grid, 1, 1), (block, 1, 1), 0, stream, &mut params)
    }

    /// Inverse GPU-side Ordered-Float BF16 ZigZag delta reconstruction.
    ///
    /// # Safety
    /// All device pointers must be valid for at least `n` elements. `out_cur_dptr` must NOT alias
    /// `base_dptr`, `in_hi_dptr`, or `in_lo_dptr` (`__restrict__` CUDA contract).
    pub unsafe fn delta_decode_bf16_gpu(
        &self,
        stream: &CudaStream,
        mut in_hi_dptr: CuDevicePtr,
        mut in_lo_dptr: CuDevicePtr,
        mut base_dptr: CuDevicePtr,
        mut out_cur_dptr: CuDevicePtr,
        mut n: u64,
    ) -> Result<(), CudaError> {
        if n == 0 {
            return Ok(());
        }
        validate_device_ptr("in_hi_dptr", in_hi_dptr, 1)?;
        validate_device_ptr("in_lo_dptr", in_lo_dptr, 1)?;
        validate_device_ptr("base_dptr", base_dptr, 2)?;
        validate_device_ptr("out_cur_dptr", out_cur_dptr, 2)?;
        if out_cur_dptr == base_dptr || out_cur_dptr == in_hi_dptr || out_cur_dptr == in_lo_dptr {
            return Err(CudaError::InvalidArg(
                "delta_decode_bf16_gpu out_cur_dptr must not alias inputs".into(),
            ));
        }
        let block = DEFAULT_BLOCK_SIZE;
        let grid = checked_grid_dim_1d(n, block)?;
        let mut params: [*mut c_void; 5] = [
            &mut in_hi_dptr as *mut CuDevicePtr as *mut c_void,
            &mut in_lo_dptr as *mut CuDevicePtr as *mut c_void,
            &mut base_dptr as *mut CuDevicePtr as *mut c_void,
            &mut out_cur_dptr as *mut CuDevicePtr as *mut c_void,
            &mut n as *mut u64 as *mut c_void,
        ];
        self.f_delta_decode_bf16
            .launch((grid, 1, 1), (block, 1, 1), 0, stream, &mut params)
    }
}
