pub mod cursor;
pub mod debug;
pub mod feistel;
pub mod ffi;
pub mod file_lock;
pub mod fs_atomic;
pub mod path_safety;
pub mod prp;

pub use cursor::StreamCursor;
pub use debug::{
    check_failpoint, check_invariant, debug_config, dump_diagnostics_json, record_event,
    BackendOverride, DebugConfig, DiagEvent, FailpointAction, InvariantMode,
};
pub use feistel::FeistelPermutation;
pub use ffi::{
    cpu_features, crc32c, delta_decode_bf16, delta_decode_fp32, delta_encode_bf16,
    delta_encode_fp32, minhash_tokens, ngram_hashes, pack_bfd, v2_crc32c, v2_delta_decode_bf16,
    v2_delta_decode_fp16, v2_delta_decode_fp32, v2_delta_decode_fp8, v2_delta_decode_int8,
    v2_delta_encode_bf16, v2_delta_encode_fp16, v2_delta_encode_fp32, v2_delta_encode_fp8,
    v2_delta_encode_int8, v2_nthash_tokens, v2_pack_bfd_segtree, v2_pack_ffd_segtree,
    v2_philox_permute_batch, v2_philox_unpermute_batch, v2_superminhash_tokens, CpuFeatures,
    KernelError, FEAT_AVX2, FEAT_AVX512, FEAT_SSE42,
};
pub use file_lock::FileLock;
pub use fs_atomic::{atomic_replace, atomic_write_bytes, unique_temp_path};
pub use path_safety::{
    is_windows_reserved_name, validate_path_component, validate_rel_path, validate_shard_id,
    validate_view_name, PathSafetyError,
};
pub use prp::{DomainCursorState, DomainStreamSpec, FastFeistelPermutation, HierarchicalWeightedPrp};

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashSet;

    #[test]
    fn zig_ffi_cpuid_and_crc32c() {
        let feat = cpu_features();
        assert!(feat.sse42(), "x86_64 host should expose SSE4.2");
        assert_eq!(crc32c(0, b"123456789"), 0xE306_9283);
    }

    #[test]
    fn zig_ffi_bf16_fp32_delta_roundtrip() {
        let base_bf16: Vec<u16> = (0..259u16).map(|i| i.wrapping_mul(251)).collect();
        let cur_bf16: Vec<u16> = base_bf16.iter().map(|&v| v.wrapping_add(1)).collect();
        let mut planes = vec![0u8; cur_bf16.len() * 2];
        let mut decoded = vec![0u16; cur_bf16.len()];
        delta_encode_bf16(&cur_bf16, &base_bf16, &mut planes).unwrap();
        delta_decode_bf16(&planes, &base_bf16, &mut decoded).unwrap();
        assert_eq!(cur_bf16, decoded);

        let base_fp32: Vec<u32> = (0..131i32)
            .map(|i| ((i - 65) as f32 * 0.125).to_bits())
            .collect();
        let cur_fp32: Vec<u32> = base_fp32
            .iter()
            .map(|&b| (f32::from_bits(b) + 1e-5).to_bits())
            .collect();
        let mut planes32 = vec![0u8; cur_fp32.len() * 4];
        let mut decoded32 = vec![0u32; cur_fp32.len()];
        delta_encode_fp32(&cur_fp32, &base_fp32, &mut planes32).unwrap();
        delta_decode_fp32(&planes32, &base_fp32, &mut decoded32).unwrap();
        assert_eq!(cur_fp32, decoded32);
    }

    #[test]
    fn feistel_exhaustive_bijection_and_invert() {
        let view_hash = *blake3::hash(b"test-view").as_bytes();
        for n in [1u64, 2, 3, 4, 5, 7, 15, 16, 17, 63, 64, 65, 1000, 4099] {
            let p = FeistelPermutation::new(n, &view_hash, 0, 42);
            let mut seen = HashSet::with_capacity(n as usize);
            for i in 0..n {
                let y = p.permute(i);
                assert!(y < n);
                assert!(seen.insert(y), "duplicate output {y} for n={n}");
                assert_eq!(p.invert(y), i, "invert mismatch for i={i}, n={n}");
            }
            assert_eq!(seen.len() as u64, n);
        }
    }

    #[test]
    fn feistel_different_epochs_produce_different_orders() {
        let view_hash = *blake3::hash(b"epoch-test").as_bytes();
        let p0 = FeistelPermutation::new(10_000, &view_hash, 0, 123);
        let p1 = FeistelPermutation::new(10_000, &view_hash, 1, 123);
        let same = (0..1000).filter(|&i| p0.permute(i) == p1.permute(i)).count();
        assert!(same < 10, "epochs 0 and 1 collided too often: {same}");
    }

    #[test]
    fn cursor_cbor_roundtrip_and_rejects_trailing_bytes() {
        let h = *blake3::hash(b"v1").as_bytes();
        let mut c = StreamCursor::initial(h, 999);
        c.epoch = 2;
        c.doc_cursor = 123_456;
        c.global_tokens_seen = 9_876_543;
        let bytes = c.to_cbor().unwrap();
        let c2 = StreamCursor::from_cbor(&bytes).unwrap();
        assert_eq!(c, c2);

        let mut with_ff = bytes.clone();
        with_ff.push(0xFF);
        assert!(StreamCursor::from_cbor(&with_ff).is_err());

        let mut concatenated = bytes.clone();
        concatenated.extend_from_slice(&bytes);
        assert!(StreamCursor::from_cbor(&concatenated).is_err());
    }

    #[test]
    fn pack_bfd_validates_bounds_and_u32_max_zero_docs() {
        assert!(matches!(
            ffi::validate_pack_bfd_bounds((u32::MAX as usize) + 1, 1024),
            Err(KernelError::InvalidArg(_))
        ));
        assert!(matches!(
            pack_bfd(&[100, 2049], 2048),
            Err(KernelError::InvalidArg(_))
        ));
        let (nb, bins) = pack_bfd(&[0, 0, 0], u32::MAX).unwrap();
        assert_eq!(nb, 1);
        assert_eq!(bins, vec![0, 0, 0]);
    }

    #[test]
    fn path_safety_rejects_traversal_windows_prefixes_and_reserved_names() {
        assert!(validate_path_component("run_id", "run_01-a.b@v2").is_ok());
        for bad in [
            "",
            ".",
            "..",
            "../escape",
            "..\\escape",
            "a/b",
            "a\\b",
            "C:",
            "D:secret",
            "foo:ads",
            "bad\0name",
            "trailing.",
            "CON",
            "nul.txt",
            "Com1",
            "lpt9.cbor",
        ] {
            assert!(
                validate_path_component("branch", bad).is_err(),
                "expected invalid component for {bad:?}"
            );
        }

        assert!(validate_shard_id("0123456789abcdef0123456789abcdef").is_ok());
        assert!(validate_shard_id("0123456789ABCDEF0123456789ABCDEF").is_err());
        assert!(validate_shard_id("../../outside").is_err());
        assert!(validate_shard_id("short").is_err());

        assert!(validate_rel_path("rel", "steps/step_00000000.epckpt").is_ok());
        assert!(validate_rel_path("rel", "HEAD.cbor").is_ok());
        for bad in ["", "/abs", "a/", "a//b", "a/../b", "a\\b", "C:file", "steps/CON"] {
            assert!(
                validate_rel_path("rel", bad).is_err(),
                "expected invalid rel_path for {bad:?}"
            );
        }
    }

    #[test]
    fn atomic_write_bytes_replaces_without_tmp_leaks() {
        let dir = std::env::temp_dir().join(format!("epfk_core_atomic_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let target = dir.join("state.cbor");
        atomic_write_bytes(&target, b"first").unwrap();
        assert_eq!(std::fs::read(&target).unwrap(), b"first");
        atomic_write_bytes(&target, b"second-version").unwrap();
        assert_eq!(std::fs::read(&target).unwrap(), b"second-version");

        let leftovers: Vec<_> = std::fs::read_dir(&dir)
            .unwrap()
            .filter_map(|e| e.ok())
            .filter(|e| e.file_name().to_string_lossy().ends_with(".tmp"))
            .collect();
        assert!(leftovers.is_empty(), "leftover tmp files: {leftovers:?}");

        // Wave 0A (BUG-12): temp filename stays <= 64 bytes even for a 240-byte dest filename
        let long_name = format!("{}.cbor", "a".repeat(235));
        let long_dest = dir.join(&long_name);
        let tmp = unique_temp_path(&long_dest, "very_long_tag_name");
        let tmp_fname = tmp.file_name().unwrap().to_string_lossy();
        assert!(
            tmp_fname.len() <= 64,
            "temp filename too long ({}): {tmp_fname}",
            tmp_fname.len()
        );
        // Two consecutive unique_temp_path calls must differ
        let tmp2 = unique_temp_path(&long_dest, "very_long_tag_name");
        assert_ne!(tmp, tmp2);

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn file_lock_exclusive_contention_and_release() {
        let dir = std::env::temp_dir().join(format!("epfk_core_lock_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let lock_path = dir.join(".writer.lock");

        let guard = FileLock::acquire_exclusive(&lock_path).unwrap();
        // Contending non-blocking acquisition must return Ok(None) while held
        let contended = FileLock::try_acquire_exclusive(&lock_path).unwrap();
        assert!(contended.is_none(), "expected exclusive lock contention");
        drop(guard);

        // After drop, non-blocking acquisition must succeed
        let reacquired = FileLock::try_acquire_exclusive(&lock_path).unwrap();
        assert!(reacquired.is_some(), "expected lock acquisition after drop");
        drop(reacquired);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn cursor_v1_backward_compat_without_window_and_seq_len() {
        #[derive(serde::Serialize)]
        struct LegacyV1Cursor {
            view_hash: [u8; 32],
            epoch: u32,
            doc_cursor: u64,
            intra_doc_offset: u32,
            seed: u64,
            mix_version: u32,
            global_tokens_seen: u64,
            global_batches_seen: u64,
        }
        let legacy = LegacyV1Cursor {
            view_hash: [7u8; 32],
            epoch: 1,
            doc_cursor: 42,
            intra_doc_offset: 3,
            seed: 99,
            mix_version: 0,
            global_tokens_seen: 1000,
            global_batches_seen: 5,
        };
        let mut bytes = Vec::new();
        ciborium::into_writer(&legacy, &mut bytes).unwrap();
        let decoded = StreamCursor::from_cbor(&bytes).unwrap();
        assert_eq!(decoded.doc_cursor, 42);
        assert_eq!(decoded.pack_window_docs, None);
        assert_eq!(decoded.seq_len, None);
    }

    #[test]
    fn zig_ffi_v2_delta_all_dtypes_and_wave0_parity() {
        // BF16 & FP16 (with odd unaligned byte slice offset)
        let base_u16: Vec<u16> = (0..515u16).map(|i| i.wrapping_mul(251)).collect();
        let cur_u16: Vec<u16> = base_u16
            .iter()
            .enumerate()
            .map(|(i, &v)| v.wrapping_add((i as u16) % 7))
            .collect();
        let mut base_b16 = vec![0xAAu8];
        let mut cur_b16 = vec![0x55u8];
        for &v in &base_u16 {
            base_b16.extend_from_slice(&v.to_le_bytes());
        }
        for &v in &cur_u16 {
            cur_b16.extend_from_slice(&v.to_le_bytes());
        }
        let b16 = &base_b16[1..];
        let c16 = &cur_b16[1..];

        let mut planes_w0 = vec![0u8; c16.len()];
        delta_encode_bf16(&cur_u16, &base_u16, &mut planes_w0).unwrap();

        let mut planes_bf16 = vec![0u8; c16.len()];
        let mut dec_bf16 = vec![0u8; c16.len()];
        v2_delta_encode_bf16(c16, b16, &mut planes_bf16).unwrap();
        assert_eq!(planes_bf16, planes_w0);
        v2_delta_decode_bf16(&planes_bf16, b16, &mut dec_bf16).unwrap();
        assert_eq!(dec_bf16, c16);

        let mut planes_fp16 = vec![0u8; c16.len()];
        let mut dec_fp16 = vec![0u8; c16.len()];
        v2_delta_encode_fp16(c16, b16, &mut planes_fp16).unwrap();
        assert_eq!(planes_fp16, planes_w0);
        v2_delta_decode_fp16(&planes_fp16, b16, &mut dec_fp16).unwrap();
        assert_eq!(dec_fp16, c16);

        // FP32 (with unaligned byte slice offset)
        let base_u32: Vec<u32> = (0..261i32)
            .map(|i| ((i - 130) as f32 * 0.125).to_bits())
            .collect();
        let cur_u32: Vec<u32> = base_u32
            .iter()
            .map(|&b| (f32::from_bits(b) + 1e-4).to_bits())
            .collect();
        let mut base_b32 = vec![0xBBu8; 3];
        let mut cur_b32 = vec![0xCCu8; 3];
        for &v in &base_u32 {
            base_b32.extend_from_slice(&v.to_le_bytes());
        }
        for &v in &cur_u32 {
            cur_b32.extend_from_slice(&v.to_le_bytes());
        }
        let b32 = &base_b32[3..];
        let c32 = &cur_b32[3..];

        let mut planes32_w0 = vec![0u8; c32.len()];
        delta_encode_fp32(&cur_u32, &base_u32, &mut planes32_w0).unwrap();

        let mut planes32_v2 = vec![0u8; c32.len()];
        let mut dec32_v2 = vec![0u8; c32.len()];
        v2_delta_encode_fp32(c32, b32, &mut planes32_v2).unwrap();
        assert_eq!(planes32_v2, planes32_w0);
        v2_delta_decode_fp32(&planes32_v2, b32, &mut dec32_v2).unwrap();
        assert_eq!(dec32_v2, c32);

        // FP8 & INT8 across all 256 byte patterns + non-32-multiple length
        let base_u8: Vec<u8> = (0..301usize).map(|i| (i & 0xFF) as u8).collect();
        let cur_u8: Vec<u8> = base_u8
            .iter()
            .enumerate()
            .map(|(i, &b)| b.wrapping_add(((i * 13 + 5) & 0xFF) as u8))
            .collect();

        let mut planes_fp8 = vec![0u8; cur_u8.len()];
        let mut dec_fp8 = vec![0u8; cur_u8.len()];
        v2_delta_encode_fp8(&cur_u8, &base_u8, &mut planes_fp8).unwrap();
        v2_delta_decode_fp8(&planes_fp8, &base_u8, &mut dec_fp8).unwrap();
        assert_eq!(dec_fp8, cur_u8);

        let mut planes_i8 = vec![0u8; cur_u8.len()];
        let mut dec_i8 = vec![0u8; cur_u8.len()];
        v2_delta_encode_int8(&cur_u8, &base_u8, &mut planes_i8).unwrap();
        v2_delta_decode_int8(&planes_i8, &base_u8, &mut dec_i8).unwrap();
        assert_eq!(dec_i8, cur_u8);

        // Misaligned byte lengths must fail closed
        assert!(matches!(
            v2_delta_encode_bf16(&[0u8; 3], &[0u8; 3], &mut [0u8; 3]),
            Err(KernelError::InvalidArg(_))
        ));
        assert!(matches!(
            v2_delta_encode_fp32(&[0u8; 6], &[0u8; 6], &mut [0u8; 6]),
            Err(KernelError::InvalidArg(_))
        ));
    }

    #[test]
    fn zig_ffi_v2_crc32c_pack_hash_and_philox() {
        // CRC32C RFC 3720 + multi-block parity with Wave 0
        assert_eq!(v2_crc32c(0, b"123456789"), 0xE306_9283);
        assert_eq!(v2_crc32c(0, b"123456789"), crc32c(0, b"123456789"));
        let payload: Vec<u8> = (0..4099usize).map(|i| ((i * 73 + 19) & 0xFF) as u8).collect();
        assert_eq!(v2_crc32c(0xDEAD_BEEF, &payload), crc32c(0xDEAD_BEEF, &payload));

        // BFD segtree bit-exact parity with Wave 0 pack_bfd + valid FFD segtree packing
        let doc_lens: Vec<u32> = (0..257u32)
            .map(|i| if i % 29 == 0 { 0 } else { 32 + ((i * 251 + 17) % 1500) })
            .collect();
        let (nb_w0, bins_w0) = pack_bfd(&doc_lens, 2048).unwrap();
        let (nb_v2, bins_v2) = v2_pack_bfd_segtree(&doc_lens, 2048).unwrap();
        assert_eq!(nb_v2, nb_w0);
        assert_eq!(bins_v2, bins_w0);

        let (nb_ffd, bins_ffd) = v2_pack_ffd_segtree(&doc_lens, 2048).unwrap();
        let mut ffd_sums = vec![0u32; nb_ffd];
        for (&len, &bid) in doc_lens.iter().zip(bins_ffd.iter()) {
            ffd_sums[bid as usize] += len;
        }
        assert!(ffd_sums.iter().all(|&s| s <= 2048));

        // Rolling ntHash & SuperMinHash
        let tokens: Vec<u32> = (0..128u32).map(|i| i * 3 + 11).collect();
        let hashes = v2_nthash_tokens(&tokens, 5);
        assert_eq!(hashes.len(), 124);
        let sig = v2_superminhash_tokens(&tokens, 5, 64);
        assert_eq!(sig.len(), 64);
        assert!(sig.iter().all(|&v| v != u64::MAX));

        // Philox batched PRP bijection & exact inverse
        let n = 1025usize;
        let indices: Vec<u64> = (0..n as u64).collect();
        let mut perm = vec![0u64; n];
        let mut unperm = vec![0u64; n];
        v2_philox_permute_batch(&indices, n as u64, 0xCAFE_BABE, 3, &mut perm).unwrap();
        v2_philox_unpermute_batch(&perm, n as u64, 0xCAFE_BABE, 3, &mut unperm).unwrap();
        assert_eq!(unperm, indices);
        let unique: HashSet<u64> = perm.iter().copied().collect();
        assert_eq!(unique.len(), n);
        assert!(perm.iter().all(|&v| v < n as u64));
    }
}
