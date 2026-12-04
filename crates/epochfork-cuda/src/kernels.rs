//! High-level safe wrappers around EpochFork's multi-SM CUDA fatbin kernels.

use crate::driver::{
    CuDevicePtr, CudaContextHandle, CudaError, CudaFunction, CudaModule, CudaStream,
};
use std::ffi::c_void;
use std::path::Path;
use std::sync::Arc;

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
        let block = 256u32;
        let grid = n.div_ceil(block as u64) as u32;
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
        if total_tokens == 0 || n_docs == 0 {
            return Ok(());
        }
        let block = 256u32;
        let grid = total_tokens.div_ceil(block);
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
        let block = 256u32;
        let grid = (n_u32.div_ceil(block as u64)).min(128) as u32;
        let out_bytes = (grid as usize) * std::mem::size_of::<u64>();
        let d_out = self.ctx.alloc_device(out_bytes)?;
        let mut h_out = self.ctx.alloc_pinned(out_bytes)?;
        let mut out_dptr = d_out.device_ptr();

        let mut params: [*mut c_void; 3] = [
            &mut data_dptr as *mut CuDevicePtr as *mut c_void,
            &mut n_u32 as *mut u64 as *mut c_void,
            &mut out_dptr as *mut CuDevicePtr as *mut c_void,
        ];
        self.f_tensor_checksum_u32
            .launch((grid, 1, 1), (block, 1, 1), 0, stream, &mut params)?;
        stream.copy_dtoh_async(&mut h_out, &d_out, out_bytes)?;
        stream.synchronize()?;

        let mut final_hash = 0u64;
        for chunk in h_out.as_slice().chunks_exact(8) {
            final_hash ^= u64::from_le_bytes(chunk.try_into().unwrap());
        }
        Ok(final_hash)
    }

    /// Launches GPU-side Ordered-Float BF16 ZigZag delta + byte-plane split (`out_hi`, `out_lo`).
    ///
    /// # Safety
    /// All device pointers must be valid for at least `n` elements.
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
        let block = 256u32;
        let grid = n.div_ceil(block as u64) as u32;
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
    /// All device pointers must be valid for at least `n` elements.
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
        let block = 256u32;
        let grid = n.div_ceil(block as u64) as u32;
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
