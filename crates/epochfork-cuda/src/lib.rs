pub mod driver;
pub mod kernels;
pub mod pool;

pub use driver::{
    device_info, CuContext, CuDevice, CuDevicePtr, CuEvent, CuFunction, CuModule, CuResult,
    CuStream, CudaContextHandle, CudaDeviceInfo, CudaError, CudaEvent, CudaFunction, CudaModule,
    CudaStream, DeviceBuffer, PinnedBuffer,
};
pub use kernels::EpochForkGpuKernels;
pub use pool::{
    BorrowedCudaStream, CudaGraphGuard, DeviceRingPool, DeviceRingSlot, IpcBufferHandle,
    PinnedSlabGuard, PinnedSlabPool, PoolConfig,
};

#[cfg(test)]
mod tests {
    use super::*;
    use crate::driver::{validate_module_image, ValidatedModuleImage};
    use crate::kernels::checked_grid_dim_1d;
    use std::path::PathBuf;

    fn fatbin_path() -> PathBuf {
        PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("..")
            .join("..")
            .join("kernels")
            .join("cuda")
            .join("epochfork_kernels.fatbin")
    }

    fn require_gpu() -> Option<i32> {
        match CudaContextHandle::device_count() {
            Ok(c) if c >= 1 => Some(c),
            Ok(_) | Err(CudaError::DriverUnavailable(_)) => None,
            Err(e) => panic!("unexpected CUDA error: {e}"),
        }
    }

    // --- Pure unit tests (no GPU required) ---

    #[test]
    fn cuda03_validate_module_image_rejects_malformed_inputs() {
        assert!(matches!(validate_module_image(&[]), Err(CudaError::ZeroSize)));

        // Truncated 32-byte fatbin prefix
        let mut trunc_fatbin = vec![0u8; 32];
        trunc_fatbin[0..4].copy_from_slice(&0xBA55_ED50u32.to_le_bytes());
        trunc_fatbin[4..6].copy_from_slice(&1u16.to_le_bytes());
        trunc_fatbin[6..8].copy_from_slice(&16u16.to_le_bytes());
        trunc_fatbin[8..16].copy_from_slice(&4096u64.to_le_bytes());
        assert!(matches!(
            validate_module_image(&trunc_fatbin),
            Err(CudaError::InvalidArg(_))
        ));

        // Fatbin with inner entry exceeding declared fat_size
        let mut bad_entry_fatbin = vec![0u8; 48];
        bad_entry_fatbin[0..4].copy_from_slice(&0xBA55_ED50u32.to_le_bytes());
        bad_entry_fatbin[4..6].copy_from_slice(&1u16.to_le_bytes());
        bad_entry_fatbin[6..8].copy_from_slice(&16u16.to_le_bytes());
        bad_entry_fatbin[8..16].copy_from_slice(&32u64.to_le_bytes());
        bad_entry_fatbin[20..24].copy_from_slice(&64u32.to_le_bytes()); // entry header_size=64 > 32
        assert!(matches!(
            validate_module_image(&bad_entry_fatbin),
            Err(CudaError::InvalidArg(_))
        ));

        // Truncated ELF (< 64 bytes)
        let mut trunc_elf = vec![0u8; 32];
        trunc_elf[0..4].copy_from_slice(b"\x7fELF");
        assert!(matches!(
            validate_module_image(&trunc_elf),
            Err(CudaError::InvalidArg(_))
        ));

        // PTX empty/NUL-only and interior NUL
        assert!(matches!(
            validate_module_image(b"\0"),
            Err(CudaError::InvalidArg(_))
        ));
        assert!(matches!(
            validate_module_image(b".version 7.0\0garbage"),
            Err(CudaError::InvalidArg(_))
        ));

        // Valid non-NUL-terminated PTX gets owned trailing NUL
        match validate_module_image(b".version 7.0\n").unwrap() {
            ValidatedModuleImage::Ptx(buf) => {
                assert_eq!(buf, b".version 7.0\n\0");
            }
            _ => panic!("expected ValidatedModuleImage::Ptx"),
        }
    }

    #[test]
    fn cuda07_checked_grid_dim_helper() {
        assert_eq!(checked_grid_dim_1d(0, 256).unwrap(), 0);
        assert_eq!(checked_grid_dim_1d(1, 256).unwrap(), 1);
        assert_eq!(checked_grid_dim_1d(256, 256).unwrap(), 1);
        assert_eq!(checked_grid_dim_1d(257, 256).unwrap(), 2);
        // Wave 0F fatbin kernels use 64-bit grid-stride loops, so gridDim.x caps at 65_535.
        assert_eq!(checked_grid_dim_1d(65_535 * 256, 256).unwrap(), 65_535);
        assert_eq!(checked_grid_dim_1d(65_535 * 256 + 1024, 256).unwrap(), 65_535);
        assert_eq!(checked_grid_dim_1d(u64::MAX, 256).unwrap(), 65_535);
        assert!(matches!(
            checked_grid_dim_1d(16, 0),
            Err(CudaError::InvalidArg(_))
        ));
    }

    // --- Live GPU tests (skip cleanly on CPU-only hosts) ---

    #[test]
    fn cuda_driver_primary_ctx_pinned_roundtrip() {
        if require_gpu().is_none() {
            return;
        }

        let ctx = CudaContextHandle::retain_primary(0).unwrap();
        let stream = ctx.create_stream().unwrap();

        let n = 65_536usize;
        let bytes = n * 4;
        // CUDA-01: Freshly allocated PinnedBuffer must be zero-initialized, even after freeing dirty memory.
        {
            let mut dirty = ctx.alloc_pinned(bytes).unwrap();
            assert!(dirty.as_slice().iter().all(|&b| b == 0));
            dirty.as_mut_slice().fill(0xA5);
        }
        let mut h_src = ctx.alloc_pinned(bytes).unwrap();
        let mut h_dst = ctx.alloc_pinned(bytes).unwrap();
        let d_buf = ctx.alloc_device(bytes).unwrap();

        assert!(h_src.as_slice().iter().all(|&b| b == 0));
        assert!(h_dst.as_slice().iter().all(|&b| b == 0));

        for (i, chunk) in h_src.as_mut_slice().chunks_exact_mut(4).enumerate() {
            chunk.copy_from_slice(&((i as u32).wrapping_mul(2654435761)).to_le_bytes());
        }

        // SAFETY: Buffers live until `ev.synchronize()` completes below.
        unsafe {
            stream.copy_htod_async(&d_buf, &h_src, bytes).unwrap();
            stream.copy_dtoh_async(&mut h_dst, &d_buf, bytes).unwrap();
        }
        let ev = stream.record_event().unwrap();
        ev.synchronize().unwrap();

        assert_eq!(h_src.as_slice(), h_dst.as_slice());

        // Bounds check rejects oversized async copy cleanly.
        let err = unsafe { stream.copy_htod_async(&d_buf, &h_src, bytes + 1) }.unwrap_err();
        assert!(matches!(err, CudaError::InvalidArg(_)), "got {err:?}");
    }

    #[test]
    fn cuda03_load_module_data_truncated_unaligned_and_ptx() {
        if require_gpu().is_none() {
            return;
        }
        let fatbin = std::fs::read(fatbin_path()).expect("prebuilt fatbin should exist");
        let ctx = CudaContextHandle::retain_primary(0).unwrap();

        // 1. Truncated 32-byte fatbin prefix must be rejected before calling cuModuleLoadDataEx.
        let err = ctx.load_module_data(&fatbin[..32]).err().unwrap();
        assert!(matches!(err, CudaError::InvalidArg(_)), "got {err:?}");

        // 2. Unaligned fatbin subslice (1-byte offset) must be copied into 8-byte aligned buffer and load Ok.
        let mut unaligned = Vec::with_capacity(fatbin.len() + 1);
        unaligned.push(0xAA);
        unaligned.extend_from_slice(&fatbin);
        assert_ne!((unaligned[1..].as_ptr() as usize) % 8, 0);
        let module = ctx.load_module_data(&unaligned[1..]).unwrap();
        let _func = module.function("epfk_unpack_u16_to_i64").unwrap();

        // 3. Valid non-NUL-terminated PTX must load cleanly.
        let valid_ptx = b".version 7.0\n.target sm_75\n.address_size 64\n.visible .entry epfk_noop() { ret; }\n";
        let ptx_mod = ctx.load_module_data(valid_ptx).unwrap();
        let _noop = ptx_mod.function("epfk_noop").unwrap();

        // 4. Invalid PTX must return a clean driver error without reading past buffer bounds.
        let bad_ptx = b"this is not valid PTX syntax";
        let ptx_err = ctx.load_module_data(bad_ptx).err().unwrap();
        assert!(
            matches!(
                ptx_err,
                CudaError::Api {
                    op: "cuModuleLoadDataEx",
                    ..
                } | CudaError::ApiDetail {
                    op: "cuModuleLoadDataEx",
                    ..
                }
            ),
            "got {ptx_err:?}"
        );
    }

    #[test]
    fn cuda04_and_py09_context_guard_preserves_thread_current_context() {
        if require_gpu().is_none() {
            return;
        }
        // Run on a dedicated thread so no other test affects `cuCtxGetCurrent`.
        let handle = std::thread::spawn(|| {
            let before = CudaContextHandle::current_context().unwrap();

            // PY-09: Context-free `device_info(0)` must succeed and leave current context untouched.
            let (name, total_mem) = device_info(0).unwrap();
            assert!(!name.is_empty());
            assert!(total_mem > 0);
            assert_eq!(CudaContextHandle::current_context().unwrap(), before);

            let (name2, total_mem2) = CudaContextHandle::device_info(0).unwrap();
            assert_eq!(name, name2);
            assert_eq!(total_mem, total_mem2);
            assert_eq!(CudaContextHandle::current_context().unwrap(), before);

            {
                let ctx = CudaContextHandle::retain_primary(0).unwrap();
                assert_eq!(CudaContextHandle::current_context().unwrap(), before);

                let stream = ctx.create_stream().unwrap();
                assert_eq!(CudaContextHandle::current_context().unwrap(), before);

                let mut h_buf = ctx.alloc_pinned(1024).unwrap();
                let d_buf = ctx.alloc_device(1024).unwrap();
                assert_eq!(CudaContextHandle::current_context().unwrap(), before);
                assert!(h_buf.as_slice().iter().all(|&b| b == 0));

                for (i, b) in h_buf.as_mut_slice().iter_mut().enumerate() {
                    *b = (i & 0xFF) as u8;
                }
                unsafe {
                    stream.copy_htod_async(&d_buf, &h_buf, 1024).unwrap();
                }
                let kernels = EpochForkGpuKernels::load_from_file(ctx.clone(), fatbin_path()).unwrap();
                assert_eq!(CudaContextHandle::current_context().unwrap(), before);

                let cksum = unsafe { kernels.tensor_checksum_u32(&stream, d_buf.device_ptr(), 256) }.unwrap();
                assert_ne!(cksum, 0);
                assert_eq!(CudaContextHandle::current_context().unwrap(), before);

                drop(kernels);
                drop(d_buf);
                drop(h_buf);
                drop(stream);
                assert_eq!(CudaContextHandle::current_context().unwrap(), before);
            }
            // After dropping `CudaContextHandle`, thread's current context is still unchanged!
            assert_eq!(CudaContextHandle::current_context().unwrap(), before);
        });
        handle.join().unwrap();
    }

    #[test]
    fn cuda05_alignment_and_null_validation_keeps_context_healthy() {
        if require_gpu().is_none() {
            return;
        }
        let ctx = CudaContextHandle::retain_primary(0).unwrap();
        let stream = ctx.create_stream().unwrap();
        let kernels = EpochForkGpuKernels::load_from_file(ctx.clone(), fatbin_path()).unwrap();

        let mut h_src = ctx.alloc_pinned(256).unwrap();
        for (i, c) in h_src.as_mut_slice().chunks_exact_mut(4).enumerate() {
            c.copy_from_slice(&(i as u32 + 7).to_le_bytes());
        }
        let d_buf = ctx.alloc_device(256).unwrap();
        unsafe {
            stream.copy_htod_async(&d_buf, &h_src, 256).unwrap();
        }
        stream.synchronize().unwrap();

        // Passing misaligned `dptr + 2` to tensor_checksum_u32 MUST fail cleanly BEFORE launch.
        let misalign_err =
            unsafe { kernels.tensor_checksum_u32(&stream, d_buf.device_ptr() + 2, 16) }.unwrap_err();
        assert!(matches!(misalign_err, CudaError::InvalidArg(_)), "got {misalign_err:?}");

        // Null pointer when count > 0 must also fail cleanly across kernels.
        let null_err = unsafe { kernels.tensor_checksum_u32(&stream, 0, 16) }.unwrap_err();
        assert!(matches!(null_err, CudaError::InvalidArg(_)));
        let null_unpack = unsafe { kernels.unpack_u16_to_i64(&stream, 0, d_buf.device_ptr(), 8) }.unwrap_err();
        assert!(matches!(null_unpack, CudaError::InvalidArg(_)));
        let misalign_dst = unsafe {
            kernels.unpack_u16_to_i64(&stream, d_buf.device_ptr(), d_buf.device_ptr() + 4, 8)
        }
        .unwrap_err();
        assert!(matches!(misalign_dst, CudaError::InvalidArg(_)));
        let misalign_bf16 = unsafe {
            kernels.delta_encode_bf16_gpu(
                &stream,
                d_buf.device_ptr() + 1,
                d_buf.device_ptr(),
                d_buf.device_ptr(),
                d_buf.device_ptr(),
                8,
            )
        }
        .unwrap_err();
        assert!(matches!(misalign_bf16, CudaError::InvalidArg(_)));
        let misalign_dec = unsafe {
            kernels.delta_decode_bf16_gpu(
                &stream,
                d_buf.device_ptr(),
                d_buf.device_ptr(),
                d_buf.device_ptr(),
                d_buf.device_ptr() + 1,
                8,
            )
        }
        .unwrap_err();
        assert!(matches!(misalign_dec, CudaError::InvalidArg(_)));

        // Subsequent valid CUDA operations must remain completely healthy!
        let h1 = unsafe { kernels.tensor_checksum_u32(&stream, d_buf.device_ptr(), 64) }.unwrap();
        let h2 = unsafe { kernels.tensor_checksum_u32(&stream, d_buf.device_ptr(), 64) }.unwrap();
        assert_eq!(h1, h2);
        assert_ne!(h1, 0);
    }

    #[test]
    fn cuda06_function_keeps_module_alive_after_module_drop() {
        if require_gpu().is_none() {
            return;
        }
        let fatbin = std::fs::read(fatbin_path()).expect("prebuilt fatbin should exist");
        let ctx = CudaContextHandle::retain_primary(0).unwrap();
        let stream = ctx.create_stream().unwrap();

        let func = {
            let module = ctx.load_module_data(&fatbin).unwrap();
            module.function("epfk_unpack_u16_to_i64").unwrap()
            // `module` drops right here while `func` lives on!
        };

        let mut n: u64 = 128;
        let mut h_src = ctx.alloc_pinned((n as usize) * 2).unwrap();
        let mut h_dst = ctx.alloc_pinned((n as usize) * 8).unwrap();
        for (i, c) in h_src.as_mut_slice().chunks_exact_mut(2).enumerate() {
            c.copy_from_slice(&((i as u16) * 3 + 11).to_le_bytes());
        }
        let d_src = ctx.alloc_device((n as usize) * 2).unwrap();
        let d_dst = ctx.alloc_device((n as usize) * 8).unwrap();
        let mut src_ptr = d_src.device_ptr();
        let mut dst_ptr = d_dst.device_ptr();

        let mut params: [*mut std::ffi::c_void; 3] = [
            &mut src_ptr as *mut CuDevicePtr as *mut std::ffi::c_void,
            &mut dst_ptr as *mut CuDevicePtr as *mut std::ffi::c_void,
            &mut n as *mut u64 as *mut std::ffi::c_void,
        ];
        let src_bytes = h_src.len();
        let dst_bytes = h_dst.len();
        unsafe {
            stream.copy_htod_async(&d_src, &h_src, src_bytes).unwrap();
            func.launch((1, 1, 1), (256, 1, 1), 0, &stream, &mut params).unwrap();
            stream.copy_dtoh_async(&mut h_dst, &d_dst, dst_bytes).unwrap();
        }
        stream.synchronize().unwrap();

        for (i, c) in h_dst.as_slice().chunks_exact(8).enumerate() {
            let got = i64::from_le_bytes(c.try_into().unwrap());
            assert_eq!(got, (i as i64) * 3 + 11);
        }
    }

    #[test]
    fn cuda08_build_varlen_positions_handles_zero_docs_and_rejects_oversized_counts() {
        if require_gpu().is_none() {
            return;
        }
        let ctx = CudaContextHandle::retain_primary(0).unwrap();
        let stream = ctx.create_stream().unwrap();
        let kernels = EpochForkGpuKernels::load_from_file(ctx.clone(), fatbin_path()).unwrap();

        let d_cu = ctx.alloc_device(64).unwrap();
        let d_pos = ctx.alloc_device(16 * 8).unwrap();
        let d_slots = ctx.alloc_device(16 * 4).unwrap();

        // Pre-fill outputs with sentinel values so we prove the GPU kernel overwrote them.
        let mut h_pos = ctx.alloc_pinned(16 * 8).unwrap();
        let mut h_slots = ctx.alloc_pinned(16 * 4).unwrap();
        for c in h_pos.as_mut_slice().chunks_exact_mut(8) {
            c.copy_from_slice(&999i64.to_le_bytes());
        }
        for c in h_slots.as_mut_slice().chunks_exact_mut(4) {
            c.copy_from_slice(&777i32.to_le_bytes());
        }
        unsafe {
            stream.copy_htod_async(&d_pos, &h_pos, 16 * 8).unwrap();
            stream.copy_htod_async(&d_slots, &h_slots, 16 * 4).unwrap();
        }

        // total_tokens == 0 early-returns Ok even when n_docs == 0.
        unsafe {
            kernels
                .build_varlen_positions(&stream, 0, 0, d_pos.device_ptr(), d_slots.device_ptr(), 0)
                .unwrap();
        }

        // Wave 0F unlocked CUDA-08: n_docs == 0 && total_tokens > 0 safely writes pad (0 / -1)
        // without dereferencing cu_seqlens.
        unsafe {
            kernels
                .build_varlen_positions(&stream, 0, 0, d_pos.device_ptr(), d_slots.device_ptr(), 16)
                .unwrap();
            stream.copy_dtoh_async(&mut h_pos, &d_pos, 16 * 8).unwrap();
            stream.copy_dtoh_async(&mut h_slots, &d_slots, 16 * 4).unwrap();
        }
        stream.synchronize().unwrap();
        for c in h_pos.as_slice().chunks_exact(8) {
            assert_eq!(i64::from_le_bytes(c.try_into().unwrap()), 0);
        }
        for c in h_slots.as_slice().chunks_exact(4) {
            assert_eq!(i32::from_le_bytes(c.try_into().unwrap()), -1);
        }

        // total_tokens > i32::MAX MUST fail with InvalidArg!
        let err2 = unsafe {
            kernels.build_varlen_positions(
                &stream,
                d_cu.device_ptr(),
                2,
                d_pos.device_ptr(),
                d_slots.device_ptr(),
                (i32::MAX as u32) + 1,
            )
        }
        .unwrap_err();
        assert!(matches!(err2, CudaError::InvalidArg(_)), "got {err2:?}");

        // n_docs > i32::MAX MUST fail with InvalidArg! (BUG-14)
        let err3 = unsafe {
            kernels.build_varlen_positions(
                &stream,
                d_cu.device_ptr(),
                (i32::MAX as u32) + 1,
                d_pos.device_ptr(),
                d_slots.device_ptr(),
                16,
            )
        }
        .unwrap_err();
        assert!(matches!(err3, CudaError::InvalidArg(_)), "got {err3:?}");
    }

    #[test]
    fn wave0b_validate_module_image_rejects_16b_fatbin_entry_and_truncated_elf64_sections() {
        // 16-byte fatbin entry header must be rejected (FATBIN_ENTRY_HEADER_MIN_SIZE = 64)
        let mut tiny_entry = vec![0u8; 32];
        tiny_entry[0..4].copy_from_slice(&0xBA55_ED50u32.to_le_bytes());
        tiny_entry[4..6].copy_from_slice(&1u16.to_le_bytes());
        tiny_entry[6..8].copy_from_slice(&16u16.to_le_bytes());
        tiny_entry[8..16].copy_from_slice(&16u64.to_le_bytes());
        tiny_entry[20..24].copy_from_slice(&16u32.to_le_bytes()); // entry_hdr_size = 16 < 64
        assert!(matches!(
            validate_module_image(&tiny_entry),
            Err(CudaError::InvalidArg(_))
        ));

        // 64-byte ELF64 claiming a section header table past EOF must be rejected
        let mut bad_elf = vec![0u8; 64];
        bad_elf[0..4].copy_from_slice(b"\x7fELF");
        bad_elf[4] = 2; // ELFCLASS64
        bad_elf[5] = 1; // ELFDATA2LSB
        bad_elf[40..48].copy_from_slice(&64u64.to_le_bytes()); // e_shoff = 64
        bad_elf[58..60].copy_from_slice(&64u16.to_le_bytes()); // e_shentsize = 64
        bad_elf[60..62].copy_from_slice(&2u16.to_le_bytes()); // e_shnum = 2 -> end 192 > 64
        assert!(matches!(
            validate_module_image(&bad_elf),
            Err(CudaError::InvalidArg(_))
        ));
    }

    #[test]
    fn wave0b_stream_wait_event_validate_ptr_and_raw_dtoh_guards() {
        if require_gpu().is_none() {
            return;
        }
        let ctx = CudaContextHandle::retain_primary(0).unwrap();
        let s1 = ctx.create_stream().unwrap();
        let s2 = ctx.create_stream().unwrap();
        let mut pinned = ctx.alloc_pinned(64).unwrap();
        let dev = ctx.alloc_device(64).unwrap();

        // Valid device pointer passes; null/bogus pointer fails
        ctx.validate_device_ptr(dev.device_ptr(), 64).unwrap();
        assert!(ctx.validate_device_ptr(0, 64).is_err());
        assert!(ctx.validate_device_ptr(0x1234, 64).is_err());

        // copy_raw_dtoh_async rejects null src_dptr and range overflow
        assert!(matches!(
            unsafe { s1.copy_raw_dtoh_async(&mut pinned, 0, 16) },
            Err(CudaError::InvalidArg(_))
        ));
        assert!(matches!(
            unsafe { s1.copy_raw_dtoh_async(&mut pinned, u64::MAX - 4, 16) },
            Err(CudaError::InvalidArg(_))
        ));

        // GPU-side cuStreamWaitEvent between streams succeeds and event becomes ready
        pinned.as_mut_slice().fill(0x5A);
        unsafe { s1.copy_htod_async(&dev, &pinned, 64).unwrap() };
        let ev = s1.record_event().unwrap();
        s2.wait_event(&ev).unwrap();
        let mut out = ctx.alloc_pinned(64).unwrap();
        unsafe { s2.copy_dtoh_async(&mut out, &dev, 64).unwrap() };
        s2.synchronize().unwrap();
        assert!(ev.is_ready().unwrap());
        assert_eq!(out.as_slice(), &[0x5A; 64]);

        // Dropping a second retained handle must NOT corrupt the current context
        let ctx2 = CudaContextHandle::retain_primary(0).unwrap();
        ctx.bind_current_thread().unwrap();
        drop(ctx2);
        s1.synchronize().unwrap();
    }

    /// Minimal self-contained FIPS 180-4 SHA-256 hex digest helper for fatbin provenance tests.
    fn sha256_hex(data: &[u8]) -> String {
        const K: [u32; 64] = [
            0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4,
            0xab1c5ed5, 0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe,
            0x9bdc06a7, 0xc19bf174, 0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f,
            0x4a7484aa, 0x5cb0a9dc, 0x76f988da, 0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7,
            0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967, 0x27b70a85, 0x2e1b2138, 0x4d2c6dfc,
            0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85, 0xa2bfe8a1, 0xa81a664b,
            0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070, 0x19a4c116,
            0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
            0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7,
            0xc67178f2,
        ];
        let mut h: [u32; 8] = [
            0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab,
            0x5be0cd19,
        ];
        let bit_len = (data.len() as u64) * 8;
        let mut msg = data.to_vec();
        msg.push(0x80);
        while (msg.len() % 64) != 56 {
            msg.push(0);
        }
        msg.extend_from_slice(&bit_len.to_be_bytes());
        for chunk in msg.chunks_exact(64) {
            let mut w = [0u32; 64];
            for i in 0..16 {
                w[i] = u32::from_be_bytes(chunk[i * 4..i * 4 + 4].try_into().unwrap());
            }
            for i in 16..64 {
                let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
                let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
                w[i] = w[i - 16]
                    .wrapping_add(s0)
                    .wrapping_add(w[i - 7])
                    .wrapping_add(s1);
            }
            let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut hh] = h;
            for i in 0..64 {
                let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
                let ch = (e & f) ^ ((!e) & g);
                let t1 = hh
                    .wrapping_add(s1)
                    .wrapping_add(ch)
                    .wrapping_add(K[i])
                    .wrapping_add(w[i]);
                let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
                let maj = (a & b) ^ (a & c) ^ (b & c);
                let t2 = s0.wrapping_add(maj);
                hh = g;
                g = f;
                f = e;
                e = d.wrapping_add(t1);
                d = c;
                c = b;
                b = a;
                a = t1.wrapping_add(t2);
            }
            for (dst, add) in h.iter_mut().zip([a, b, c, d, e, f, g, hh]) {
                *dst = dst.wrapping_add(add);
            }
        }
        h.iter().map(|v| format!("{v:08x}")).collect()
    }

    #[test]
    fn wave0f_fatbin_sha256_provenance_matches_manifest() {
        let cuda_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("..")
            .join("..")
            .join("kernels")
            .join("cuda");
        let manifest_path = cuda_dir.join("fatbin.manifest.json");
        let src_path = cuda_dir.join("src").join("pack_unpack.cu");
        let fb_path = cuda_dir.join("epochfork_kernels.fatbin");

        let manifest_str = std::fs::read_to_string(&manifest_path)
            .expect("kernels/cuda/fatbin.manifest.json must exist after Wave 0F rebuild");
        let src_sha = sha256_hex(&std::fs::read(&src_path).expect("pack_unpack.cu must exist"));
        let fb_sha = sha256_hex(&std::fs::read(&fb_path).expect("epochfork_kernels.fatbin must exist"));

        assert!(
            manifest_str.contains(&format!("\"source_sha256\": \"{src_sha}\"")),
            "fatbin.manifest.json source_sha256 mismatch (actual {src_sha}):\n{manifest_str}"
        );
        assert!(
            manifest_str.contains(&format!("\"fatbin_sha256\": \"{fb_sha}\"")),
            "fatbin.manifest.json fatbin_sha256 mismatch (actual {fb_sha}):\n{manifest_str}"
        );
        assert!(manifest_str.contains("sm_89"), "manifest missing sm_89:\n{manifest_str}");
        assert!(manifest_str.contains("sm_120"), "manifest missing sm_120:\n{manifest_str}");
    }

    #[test]
    fn wave0f_tensor_checksum_u32_matches_cpu_reference_and_detects_bitflip() {
        if require_gpu().is_none() {
            return;
        }
        let ctx = CudaContextHandle::retain_primary(0).unwrap();
        let stream = ctx.create_stream().unwrap();
        let kernels = EpochForkGpuKernels::load_from_file(ctx.clone(), fatbin_path()).unwrap();

        let cpu_ref = |words: &[u32]| -> u64 {
            let mut acc = 0u64;
            for (idx, &w) in words.iter().enumerate() {
                let mut v = (w as u64)
                    .wrapping_add(0x9E37_79B9_7F4A_7C15)
                    ^ (idx as u64).wrapping_mul(0x94D0_49BB_1331_11EB);
                v ^= v >> 30;
                v = v.wrapping_mul(0xBF58_476D_1CE4_E5B9);
                v ^= v >> 27;
                v = v.wrapping_mul(0x94D0_49BB_1331_11EB);
                v ^= v >> 31;
                acc ^= v;
            }
            acc
        };

        for &n_u32 in &[17usize, 100_003usize] {
            let mut words: Vec<u32> = (0..n_u32)
                .map(|i| (i as u32).wrapping_mul(2_654_435_761) ^ 0xA5A5_5A5A)
                .collect();
            let bytes = n_u32 * 4;
            let mut h_buf = ctx.alloc_pinned(bytes).unwrap();
            for (dst, &w) in h_buf.as_mut_slice().chunks_exact_mut(4).zip(words.iter()) {
                dst.copy_from_slice(&w.to_le_bytes());
            }
            let d_buf = ctx.alloc_device(bytes).unwrap();
            unsafe {
                stream.copy_htod_async(&d_buf, &h_buf, bytes).unwrap();
            }
            let gpu_hash =
                unsafe { kernels.tensor_checksum_u32(&stream, d_buf.device_ptr(), n_u32 as u64) }
                    .unwrap();
            let expected = cpu_ref(&words);
            assert_eq!(
                gpu_hash, expected,
                "GPU checksum must bit-exactly match canonical grid-independent CPU SplitMix64 XOR for n_u32={n_u32}"
            );

            // Flip 1 bit in the middle word and verify hash changes and matches CPU reference.
            let mid = n_u32 / 2;
            words[mid] ^= 1 << 13;
            h_buf.as_mut_slice()[mid * 4..mid * 4 + 4].copy_from_slice(&words[mid].to_le_bytes());
            unsafe {
                stream.copy_htod_async(&d_buf, &h_buf, bytes).unwrap();
            }
            let gpu_flipped =
                unsafe { kernels.tensor_checksum_u32(&stream, d_buf.device_ptr(), n_u32 as u64) }
                    .unwrap();
            assert_ne!(gpu_flipped, gpu_hash, "1-bit flip must change GPU checksum");
            assert_eq!(gpu_flipped, cpu_ref(&words));
        }
    }
}
