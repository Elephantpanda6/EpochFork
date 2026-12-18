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
    delta_encode_fp32, minhash_tokens, ngram_hashes, pack_bfd, CpuFeatures, KernelError,
    FEAT_AVX2, FEAT_AVX512, FEAT_SSE42,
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
}
