//! `epochfork-codec`: High-throughput lossless ordered-float delta codecs, blockwise 8-bit
//! optimizer quantization, BLAKE3 Content-Addressed Storage (CAS), and zero-dependency
//! streaming SafeTensors v1 and GGUF v3 readers/writers.

pub mod cas;
pub mod codecs;
pub mod gguf;
pub mod safetensors;

pub use cas::{BlobStore, CasBlobStore, CasConfig, InMemoryBlobStore, CAS_MAGIC};
pub use codecs::{
    decode_delta_bytes, dequantize_fp32_blockwise_i8, encode_delta_bytes, encode_quantized_fp32,
    quantize_fp32_blockwise_i8, CodecError, DeltaCodecConfig, DeltaEncoding, Dtype,
};
pub use gguf::{
    read_gguf_header, read_gguf_tensor_bytes, write_gguf_v3, GgufHeader, GgufMetadataValue,
    GgufTensorInfo, GGUF_DEFAULT_ALIGNMENT, GGUF_MAGIC, GGUF_VERSION_3,
};
pub use safetensors::{
    read_safetensor_bytes, read_safetensors_header, write_safetensors, SafeTensorEntry,
    MAX_SAFETENSORS_HEADER_BYTES,
};

#[cfg(test)]
mod tests {
    use super::*;
    use epochfork_core::debug::{
        clear_failpoint, debug_config, register_failpoint, set_global_debug_config,
        BackendOverride, FailpointAction,
    };
    use std::fs::OpenOptions;
    use std::io::{Read, Seek, SeekFrom, Write};
    use std::path::PathBuf;
    use std::sync::Mutex;

    static TEST_DEBUG_LOCK: Mutex<()> = Mutex::new(());

    fn temp_dir(name: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!(
            "epochfork_codec_test_{}_{}",
            name,
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    #[test]
    fn config_validation_and_dtype_str_parsing() {
        assert!(DeltaCodecConfig::default().validate().is_ok());
        assert!(CasConfig::default().validate().is_ok());

        let bad_delta = DeltaCodecConfig {
            zstd_level: 99,
            quant_block_size: 256,
        };
        assert!(matches!(bad_delta.validate(), Err(CodecError::InvalidArg(_))));

        let bad_block = DeltaCodecConfig {
            zstd_level: 3,
            quant_block_size: 0,
        };
        assert!(matches!(bad_block.validate(), Err(CodecError::InvalidArg(_))));

        let bad_cas = CasConfig {
            root: PathBuf::new(),
            max_blob_bytes: 1024,
        };
        assert!(matches!(bad_cas.validate(), Err(CodecError::InvalidArg(_))));

        for dt in [
            Dtype::Bf16,
            Dtype::Fp16,
            Dtype::Fp32,
            Dtype::Fp8E4M3,
            Dtype::Fp8E5M2,
            Dtype::Int8,
            Dtype::U8,
        ] {
            assert_eq!(Dtype::from_str_name(dt.as_str()), Some(dt));
            assert!(dt.elem_bytes() >= 1);
        }
        assert_eq!(Dtype::from_str_name("BF16"), Some(Dtype::Bf16));
        assert_eq!(Dtype::from_str_name("F16"), Some(Dtype::Fp16));
        assert_eq!(Dtype::from_str_name("F32"), Some(Dtype::Fp32));
        assert_eq!(Dtype::from_str_name("F8_E4M3"), Some(Dtype::Fp8E4M3));
        assert_eq!(Dtype::from_str_name("F8_E5M2"), Some(Dtype::Fp8E5M2));
        assert_eq!(Dtype::from_str_name("I8"), Some(Dtype::Int8));
        assert_eq!(Dtype::from_str_name("unknown"), None);
    }

    #[test]
    fn all_seven_dtypes_bit_exact_roundtrip_and_ieee754_corners() {
        let _guard = TEST_DEBUG_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        // 1. FP32 IEEE-754 corners: +0.0, -0.0, subnormals, +/-Inf, qNaN, sNaN, -NaN, normals
        let fp32_corners: Vec<u32> = vec![
            0x0000_0000, // +0.0
            0x8000_0000, // -0.0
            0x0000_0001, // smallest +subnormal
            0x8000_0001, // smallest -subnormal
            0x007F_FFFF, // largest +subnormal
            0x807F_FFFF, // largest -subnormal
            0x7F80_0000, // +Inf
            0xFF80_0000, // -Inf
            0x7FC0_0000, // +qNaN
            0x7F80_0001, // +sNaN
            0xFFFF_FFFF, // -NaN max payload
            0x3F80_0000, // +1.0
            0xBF80_0000, // -1.0
            0x7F7F_FFFF, // +FLT_MAX
            0xFF7F_FFFF, // -FLT_MAX
        ];
        let mut fp32_cur = Vec::new();
        let mut fp32_base = Vec::new();
        for (i, &bits) in fp32_corners.iter().enumerate() {
            fp32_cur.extend_from_slice(&bits.to_le_bytes());
            let b_bits = fp32_corners[(i + 5) % fp32_corners.len()];
            fp32_base.extend_from_slice(&b_bits.to_le_bytes());
        }
        // Extend with realistic smooth weights
        for i in 0..256i32 {
            let b = ((i - 128) as f32 * 0.01).to_bits();
            let c = (f32::from_bits(b) + 1e-5).to_bits();
            fp32_base.extend_from_slice(&b.to_le_bytes());
            fp32_cur.extend_from_slice(&c.to_le_bytes());
        }

        let (enc0, comp0) = encode_delta_bytes(Dtype::Fp32, &fp32_cur, None, 3).unwrap();
        assert_eq!(enc0, DeltaEncoding::OrderedFloatZeroBaseZstd);
        assert_eq!(
            decode_delta_bytes(Dtype::Fp32, enc0, &comp0, None, fp32_cur.len()).unwrap(),
            fp32_cur
        );
        let (enc1, comp1) =
            encode_delta_bytes(Dtype::Fp32, &fp32_cur, Some(&fp32_base), 3).unwrap();
        assert_eq!(enc1, DeltaEncoding::OrderedFloatDeltaZstd);
        assert_eq!(
            decode_delta_bytes(Dtype::Fp32, enc1, &comp1, Some(&fp32_base), fp32_cur.len())
                .unwrap(),
            fp32_cur
        );

        // 2. BF16 & FP16 IEEE-754 corners
        let f16_corners: Vec<u16> = vec![
            0x0000, 0x8000, 0x0001, 0x8001, 0x007F, 0x03FF, 0x7C00, 0xFC00, 0x7E00, 0x7F80,
            0xFF80, 0x7FC0, 0x7FFF, 0xFFFF, 0x3F80, 0xBF80, 0x3C00, 0xBC00,
        ];
        let mut f16_cur = Vec::new();
        let mut f16_base = Vec::new();
        for (i, &bits) in f16_corners.iter().enumerate() {
            f16_cur.extend_from_slice(&bits.to_le_bytes());
            let b_bits = f16_corners[(i + 7) % f16_corners.len()];
            f16_base.extend_from_slice(&b_bits.to_le_bytes());
        }
        for i in 0..300u16 {
            let b = 0x3F00u16.wrapping_add(i);
            let c = b.wrapping_add(if i % 2 == 0 { 1 } else { 0xFFFF });
            f16_base.extend_from_slice(&b.to_le_bytes());
            f16_cur.extend_from_slice(&c.to_le_bytes());
        }

        for dt in [Dtype::Bf16, Dtype::Fp16] {
            let (e0, c0) = encode_delta_bytes(dt, &f16_cur, None, 3).unwrap();
            assert_eq!(e0, DeltaEncoding::OrderedFloatZeroBaseZstd);
            assert_eq!(
                decode_delta_bytes(dt, e0, &c0, None, f16_cur.len()).unwrap(),
                f16_cur
            );
            let (e1, c1) = encode_delta_bytes(dt, &f16_cur, Some(&f16_base), 3).unwrap();
            assert_eq!(e1, DeltaEncoding::OrderedFloatDeltaZstd);
            assert_eq!(
                decode_delta_bytes(dt, e1, &c1, Some(&f16_base), f16_cur.len()).unwrap(),
                f16_cur
            );
        }

        // 3. Exhaustive all 256 byte patterns for Fp8E4M3, Fp8E5M2, Int8, U8
        let all_bytes_cur: Vec<u8> = (0u8..=255).collect();
        let all_bytes_base: Vec<u8> = (0u8..=255).map(|b| b.wrapping_add(13)).collect();
        for dt in [Dtype::Fp8E4M3, Dtype::Fp8E5M2, Dtype::Int8, Dtype::U8] {
            let (e0, c0) = encode_delta_bytes(dt, &all_bytes_cur, None, 3).unwrap();
            assert_eq!(
                decode_delta_bytes(dt, e0, &c0, None, all_bytes_cur.len()).unwrap(),
                all_bytes_cur
            );
            let (e1, c1) = encode_delta_bytes(dt, &all_bytes_cur, Some(&all_bytes_base), 3).unwrap();
            assert_eq!(e1, DeltaEncoding::BytePlaneDeltaZstd);
            assert_eq!(
                decode_delta_bytes(dt, e1, &c1, Some(&all_bytes_base), all_bytes_cur.len())
                    .unwrap(),
                all_bytes_cur
            );
        }
    }

    #[test]
    fn scalar_and_simd_backends_are_bit_identical() {
        let _guard = TEST_DEBUG_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let orig = debug_config();

        let bf_base: Vec<u8> = (0..513u16)
            .flat_map(|i| i.wrapping_mul(197).to_le_bytes())
            .collect();
        let bf_cur: Vec<u8> = (0..513u16)
            .flat_map(|i| i.wrapping_mul(197).wrapping_add(3).to_le_bytes())
            .collect();
        let fp_base: Vec<u8> = (0..259i32)
            .flat_map(|i| ((i - 120) as f32 * 0.25).to_bits().to_le_bytes())
            .collect();
        let fp_cur: Vec<u8> = (0..259i32)
            .flat_map(|i| (((i - 120) as f32 * 0.25) - 1e-4).to_bits().to_le_bytes())
            .collect();

        let mut scalar_cfg = orig.clone();
        scalar_cfg.backend_override = BackendOverride::ScalarOnly;
        let mut auto_cfg = orig.clone();
        auto_cfg.backend_override = BackendOverride::Auto;

        for (dt, cur, base) in [
            (Dtype::Bf16, &bf_cur, &bf_base),
            (Dtype::Fp16, &bf_cur, &bf_base),
            (Dtype::Fp32, &fp_cur, &fp_base),
        ] {
            set_global_debug_config(scalar_cfg.clone());
            let (enc_s, comp_s) = encode_delta_bytes(dt, cur, Some(base), 3).unwrap();

            set_global_debug_config(auto_cfg.clone());
            let (enc_a, comp_a) = encode_delta_bytes(dt, cur, Some(base), 3).unwrap();
            assert_eq!(enc_s, enc_a);
            assert_eq!(
                comp_s, comp_a,
                "ScalarOnly and SIMD compressed outputs must match bit-for-bit for {dt:?}"
            );

            // Cross-decode: scalar-encoded decoded by SIMD, and SIMD-encoded decoded by scalar
            let dec_by_auto = decode_delta_bytes(dt, enc_s, &comp_s, Some(base), cur.len()).unwrap();
            assert_eq!(&dec_by_auto, cur);

            set_global_debug_config(scalar_cfg.clone());
            let dec_by_scalar =
                decode_delta_bytes(dt, enc_a, &comp_a, Some(base), cur.len()).unwrap();
            assert_eq!(&dec_by_scalar, cur);
        }

        set_global_debug_config(orig);
    }

    #[test]
    fn identical_to_base_zero_byte_skip_and_validation() {
        let _guard = TEST_DEBUG_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        for dt in [
            Dtype::Bf16,
            Dtype::Fp16,
            Dtype::Fp32,
            Dtype::Fp8E4M3,
            Dtype::Fp8E5M2,
            Dtype::Int8,
            Dtype::U8,
        ] {
            let raw = vec![0x3Cu8; dt.elem_bytes() * 64];
            let (enc, comp) = encode_delta_bytes(dt, &raw, Some(&raw), 3).unwrap();
            assert_eq!(enc, DeltaEncoding::IdenticalToBase);
            assert!(comp.is_empty(), "IdenticalToBase must emit 0 bytes");

            let decoded = decode_delta_bytes(dt, enc, &comp, Some(&raw), raw.len()).unwrap();
            assert_eq!(decoded, raw);

            // Missing base fails closed
            assert!(matches!(
                decode_delta_bytes(dt, enc, &comp, None, raw.len()),
                Err(CodecError::InvalidArg(_))
            ));
            // Non-empty payload for IdenticalToBase fails closed
            assert!(matches!(
                decode_delta_bytes(dt, enc, &[1, 2, 3], Some(&raw), raw.len()),
                Err(CodecError::Corrupt(_))
            ));
        }
    }

    #[test]
    fn delta_codec_failpoint_and_zstd_bomb_protection() {
        {
            let _guard = TEST_DEBUG_LOCK.lock().unwrap_or_else(|e| e.into_inner());
            struct ClearGuard;
            impl Drop for ClearGuard {
                fn drop(&mut self) {
                    clear_failpoint("codec.delta.encode");
                }
            }
            let _fp_clear = ClearGuard;
            register_failpoint(
                "codec.delta.encode",
                FailpointAction::Error("injected_delta_err".into()),
            );
            let res = encode_delta_bytes(Dtype::Fp32, &[0u8; 16], None, 3);
            clear_failpoint("codec.delta.encode");
            assert!(matches!(res, Err(CodecError::Failpoint(_))), "got {res:?}");
        }

        // Zstd decompression bomb: 1 MiB of zeros claimed as 16 bytes
        let bomb_raw = vec![0u8; 1024 * 1024];
        let bomb_comp = zstd::bulk::compress(&bomb_raw, 3).unwrap();
        let err = decode_delta_bytes(Dtype::U8, DeltaEncoding::RawZstd, &bomb_comp, None, 16)
            .unwrap_err();
        assert!(matches!(err, CodecError::Corrupt(_)), "got {err:?}");

        // Truncated zstd payload: 8 bytes claimed as 16 bytes
        let short_comp = zstd::bulk::compress(&[0u8; 8], 3).unwrap();
        let err2 = decode_delta_bytes(Dtype::U8, DeltaEncoding::RawZstd, &short_comp, None, 16)
            .unwrap_err();
        assert!(matches!(err2, CodecError::Corrupt(_)), "got {err2:?}");
    }

    #[test]
    fn blockwise_i8_quantizer_accuracy_and_codec_integration() {
        let block_size = 256usize;
        let mut vals = Vec::with_capacity(700);
        // Block 0 (256): mixed signed values in [-1.5, 1.5]
        for i in 0..256 {
            vals.push(((i as f32) * 0.037).sin() * 1.5);
        }
        // Block 1 (256): all zeros
        vals.resize(512, 0.0f32);
        // Block 2 (188, partial block): tiny optimizer variance values ~1e-4
        for i in 0..188 {
            vals.push(((i as f32) * 0.09).cos() * 2e-4);
        }

        let mut fp32_bytes = Vec::with_capacity(vals.len() * 4);
        for &v in &vals {
            fp32_bytes.extend_from_slice(&v.to_le_bytes());
        }

        let quantized = quantize_fp32_blockwise_i8(&fp32_bytes, block_size).unwrap();
        assert!(
            quantized.len() * 3 < fp32_bytes.len(),
            "expected >3x size reduction before zstd ({} -> {})",
            fp32_bytes.len(),
            quantized.len()
        );

        let restored_bytes = dequantize_fp32_blockwise_i8(&quantized, fp32_bytes.len()).unwrap();
        assert_eq!(restored_bytes.len(), fp32_bytes.len());

        let restored: Vec<f32> = restored_bytes
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect();

        for (block_idx, (orig_blk, rest_blk)) in vals
            .chunks(block_size)
            .zip(restored.chunks(block_size))
            .enumerate()
        {
            let absmax = orig_blk.iter().fold(0.0f32, |acc, &v| acc.max(v.abs()));
            let max_tol = absmax / 254.0 + 1e-6;
            for (&o, &r) in orig_blk.iter().zip(rest_blk.iter()) {
                assert!(
                    (o - r).abs() <= max_tol,
                    "block {block_idx}: orig={o} restored={r} diff={} tol={max_tol}",
                    (o - r).abs()
                );
            }
        }
        // Exact zero block must remain exact 0.0
        assert!(restored[256..512].iter().all(|&v| v == 0.0));

        // Round-trip via DeltaEncoding::Quantized8BitZstd
        let (enc, comp) = encode_quantized_fp32(&fp32_bytes, block_size, 3).unwrap();
        assert_eq!(enc, DeltaEncoding::Quantized8BitZstd);
        let dec = decode_delta_bytes(Dtype::Fp32, enc, &comp, None, fp32_bytes.len()).unwrap();
        assert_eq!(dec, restored_bytes);

        // Non-finite values must fail closed
        let mut nan_bytes = Vec::new();
        nan_bytes.extend_from_slice(&f32::NAN.to_le_bytes());
        assert!(matches!(
            quantize_fp32_blockwise_i8(&nan_bytes, 64),
            Err(CodecError::InvalidArg(_))
        ));
    }

    #[test]
    fn cas_blob_store_dedup_bitrot_pin_unpin_gc_and_failpoint() {
        let dir = temp_dir("cas");
        let cas = CasBlobStore::open(&dir).unwrap();

        let payload_a = b"tied embedding weight tensor payload bytes".to_vec();
        let payload_b = b"temporary unreferenced optimizer blob".to_vec();

        // Dedup identical writes
        let h_a1 = cas.put_blob(&payload_a).unwrap();
        let h_a2 = cas.put_blob(&payload_a).unwrap();
        assert_eq!(h_a1, h_a2);
        assert!(cas.has_blob(&h_a1));
        assert_eq!(cas.get_blob(&h_a1).unwrap(), payload_a);

        let h_b = cas.put_blob(&payload_b).unwrap();
        assert_ne!(h_a1, h_b);

        // Shared pins across two owners
        cas.pin_blob(&h_a1, "ckpt_step_10").unwrap();
        cas.pin_blob(&h_a1, "ckpt_step_20").unwrap();

        // GC deletes unpinned B, preserves pinned A
        assert_eq!(cas.gc_unreferenced().unwrap(), 1);
        assert!(!cas.has_blob(&h_b));
        assert!(cas.has_blob(&h_a1));

        // Unpinning first owner keeps A alive because second owner still pins it
        assert_eq!(cas.unpin_owner("ckpt_step_10").unwrap(), 1);
        assert_eq!(cas.gc_unreferenced().unwrap(), 0);
        assert!(cas.has_blob(&h_a1));

        // Unpinning final owner allows GC to reclaim A
        assert_eq!(cas.unpin_owner("ckpt_step_20").unwrap(), 1);
        assert_eq!(cas.gc_unreferenced().unwrap(), 1);
        assert!(!cas.has_blob(&h_a1));
        assert!(matches!(cas.get_blob(&h_a1), Err(CodecError::NotFound(_))));

        // Bitrot detection: flip 1 bit in stored `.epcas` payload -> fail closed with Corrupt
        let payload_c = b"integrity-protected checkpoint shard".to_vec();
        let h_c = cas.put_blob(&payload_c).unwrap();
        let blob_path = cas.blob_path(&h_c);
        {
            let mut f = OpenOptions::new().read(true).write(true).open(&blob_path).unwrap();
            f.seek(SeekFrom::Start(48)).unwrap();
            let mut byte = [0u8; 1];
            f.read_exact(&mut byte).unwrap();
            byte[0] ^= 0x01;
            f.seek(SeekFrom::Start(48)).unwrap();
            f.write_all(&byte).unwrap();
            f.sync_all().unwrap();
        }
        let err = cas.get_blob(&h_c).unwrap_err();
        assert!(matches!(err, CodecError::Corrupt(_)), "expected Corrupt, got {err:?}");

        // Failpoint `"codec.cas.before_commit"` aborts before committing new blob
        {
            let _guard = TEST_DEBUG_LOCK.lock().unwrap_or_else(|e| e.into_inner());
            let new_data = b"blob-blocked-by-failpoint";
            let expected_hash = *blake3::hash(new_data).as_bytes();
            register_failpoint(
                "codec.cas.before_commit",
                FailpointAction::Error("simulated_crash".into()),
            );
            let res = cas.put_blob(new_data);
            clear_failpoint("codec.cas.before_commit");
            assert!(matches!(res, Err(CodecError::Failpoint(_))));
            assert!(!cas.has_blob(&expected_hash));
        }

        // Pluggable in-memory mock backend test via `BlobStore` trait
        let mem = InMemoryBlobStore::new();
        let store: &dyn BlobStore = &mem;
        let hm1 = store.put_blob(b"mock-a").unwrap();
        let hm2 = store.put_blob(b"mock-b").unwrap();
        store.pin_blob(&hm1, "owner_x").unwrap();
        assert_eq!(store.gc_unreferenced().unwrap(), 1);
        assert!(store.has_blob(&hm1));
        assert!(!store.has_blob(&hm2));
        assert_eq!(store.get_blob(&hm1).unwrap(), b"mock-a");

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn safetensors_v1_roundtrip_and_corruption_checks() {
        let dir = temp_dir("safetensors");
        let path = dir.join("model.safetensors");

        let t_bf16: Vec<u8> = [0x3F80u16, 0xBF80, 0x0000, 0x8000]
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect();
        let t_fp16: Vec<u8> = [0x3C00u16, 0xBC00]
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect();
        let t_fp32: Vec<u8> = [1.25f32, -3.5, 0.0]
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect();
        let t_fp8_e4m3 = vec![0x38u8, 0xB8, 0x00, 0x7E];
        let t_fp8_e5m2 = vec![0x3Cu8, 0xBC, 0x7C];
        let t_i8 = vec![0x80u8, 0xFF, 0x00, 0x7F];
        let t_u8 = vec![42u8]; // 0-D scalar tensor

        let specs: Vec<(&str, Dtype, &[usize], &[u8])> = vec![
            ("layers.0.\"q_proj\"/weight", Dtype::Bf16, &[2, 2], &t_bf16),
            ("layers.0.k_proj", Dtype::Fp16, &[2], &t_fp16),
            ("layers.0.norm", Dtype::Fp32, &[3], &t_fp32),
            ("layers.0.fp8_e4m3", Dtype::Fp8E4M3, &[2, 2], &t_fp8_e4m3),
            ("layers.0.fp8_e5m2", Dtype::Fp8E5M2, &[3], &t_fp8_e5m2),
            ("layers.0.qweight", Dtype::Int8, &[4], &t_i8),
            ("scalar.flag", Dtype::U8, &[], &t_u8),
        ];

        write_safetensors(&path, &specs).unwrap();
        let entries = read_safetensors_header(&path).unwrap();
        assert_eq!(entries.len(), specs.len());
        for (entry, &(name, dtype, shape, raw)) in entries.iter().zip(specs.iter()) {
            assert_eq!(entry.name, name);
            assert_eq!(entry.dtype, dtype);
            assert_eq!(entry.shape.as_slice(), shape);
            let read_back = read_safetensor_bytes(&path, entry).unwrap();
            assert_eq!(read_back.as_slice(), raw);
        }

        // Verify `__metadata__` object is skipped cleanly
        let meta_path = dir.join("with_meta.safetensors");
        let meta_json = br#"{"__metadata__":{"format":"pt","author":"epochfork"},"w":{"dtype":"F32","shape":[1],"data_offsets":[0,4]}}"#;
        let mut raw_meta_file = Vec::new();
        raw_meta_file.extend_from_slice(&(meta_json.len() as u64).to_le_bytes());
        raw_meta_file.extend_from_slice(meta_json);
        raw_meta_file.extend_from_slice(&2.5f32.to_le_bytes());
        std::fs::write(&meta_path, &raw_meta_file).unwrap();
        let meta_entries = read_safetensors_header(&meta_path).unwrap();
        assert_eq!(meta_entries.len(), 1);
        assert_eq!(meta_entries[0].name, "w");
        assert_eq!(
            read_safetensor_bytes(&meta_path, &meta_entries[0]).unwrap(),
            2.5f32.to_le_bytes()
        );

        // Corrupt 1: header length exceeding 64 MiB cap
        let huge_hdr = dir.join("huge_hdr.safetensors");
        std::fs::write(&huge_hdr, (MAX_SAFETENSORS_HEADER_BYTES + 1).to_le_bytes()).unwrap();
        assert!(matches!(
            read_safetensors_header(&huge_hdr),
            Err(CodecError::Corrupt(_))
        ));

        // Corrupt 2: overlapping data_offsets
        let overlap_path = dir.join("overlap.safetensors");
        let overlap_json = br#"{"a":{"dtype":"U8","shape":[4],"data_offsets":[0,4]},"b":{"dtype":"U8","shape":[4],"data_offsets":[2,6]}}"#;
        let mut overlap_raw = Vec::new();
        overlap_raw.extend_from_slice(&(overlap_json.len() as u64).to_le_bytes());
        overlap_raw.extend_from_slice(overlap_json);
        overlap_raw.extend_from_slice(&[0u8; 6]);
        std::fs::write(&overlap_path, &overlap_raw).unwrap();
        assert!(matches!(
            read_safetensors_header(&overlap_path),
            Err(CodecError::Corrupt(_))
        ));

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn gguf_v3_roundtrip_and_bounds_checks() {
        let dir = temp_dir("gguf");
        let path = dir.join("model.gguf");

        let metadata = vec![
            (
                "general.architecture".to_string(),
                GgufMetadataValue::String("llama".into()),
            ),
            ("general.alignment".to_string(), GgufMetadataValue::Uint32(64)),
            ("test.u8".to_string(), GgufMetadataValue::Uint8(250)),
            ("test.i8".to_string(), GgufMetadataValue::Int8(-42)),
            ("test.u16".to_string(), GgufMetadataValue::Uint16(65_000)),
            ("test.i16".to_string(), GgufMetadataValue::Int16(-12_345)),
            ("test.i32".to_string(), GgufMetadataValue::Int32(-999_999)),
            ("test.f32".to_string(), GgufMetadataValue::Float32(0.125)),
            ("test.bool".to_string(), GgufMetadataValue::Bool(true)),
            (
                "test.u64".to_string(),
                GgufMetadataValue::Uint64(1u64 << 40),
            ),
            (
                "test.i64".to_string(),
                GgufMetadataValue::Int64(-(1i64 << 40)),
            ),
            (
                "test.f64".to_string(),
                GgufMetadataValue::Float64(std::f64::consts::PI),
            ),
            (
                "tokenizer.tokens".to_string(),
                GgufMetadataValue::Array(vec![
                    GgufMetadataValue::String("<bos>".into()),
                    GgufMetadataValue::String("hello".into()),
                    GgufMetadataValue::String("world".into()),
                ]),
            ),
            (
                "test.empty_arr".to_string(),
                GgufMetadataValue::Array(Vec::new()),
            ),
        ];

        let t_f32: Vec<u8> = [1.0f32, -2.0, 3.5, 4.25]
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect();
        let t_bf16: Vec<u8> = [0x3F80u16, 0x4000, 0xBF80]
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect();
        let t_f16: Vec<u8> = [0x3C00u16, 0x4000]
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect();
        let t_i8 = vec![1u8, 255, 127, 128, 0];
        let t_fp8 = vec![0x38u8, 0xB8];

        let tensors: Vec<(&str, Dtype, &[u64], &[u8])> = vec![
            ("blk.0.attn_norm.weight", Dtype::Fp32, &[4], &t_f32),
            ("blk.0.attn_q.weight", Dtype::Bf16, &[1, 3], &t_bf16),
            ("blk.0.attn_k.weight", Dtype::Fp16, &[2], &t_f16),
            ("blk.0.qweight", Dtype::Int8, &[5], &t_i8),
            ("blk.0.fp8", Dtype::Fp8E4M3, &[2], &t_fp8),
        ];

        write_gguf_v3(&path, &metadata, &tensors).unwrap();

        let hdr = read_gguf_header(&path).unwrap();
        assert_eq!(hdr.version, GGUF_VERSION_3);
        assert_eq!(hdr.alignment, 64);
        assert_eq!(hdr.tensor_data_offset % 64, 0);
        assert_eq!(hdr.metadata, metadata);
        assert_eq!(hdr.tensors.len(), tensors.len());

        for (info, &(name, dtype, shape, raw)) in hdr.tensors.iter().zip(tensors.iter()) {
            assert_eq!(info.name, name);
            assert_eq!(info.dtype, dtype);
            assert_eq!(info.shape.as_slice(), shape);
            assert_eq!(info.offset % 64, 0);
            assert_eq!(info.byte_len, raw.len() as u64);
            let loaded = read_gguf_tensor_bytes(&path, &hdr, info).unwrap();
            assert_eq!(loaded.as_slice(), raw);
        }

        // Corrupt 1: invalid magic
        let bad_magic = dir.join("bad_magic.gguf");
        let mut bytes = std::fs::read(&path).unwrap();
        bytes[0] = b'X';
        std::fs::write(&bad_magic, &bytes).unwrap();
        assert!(matches!(
            read_gguf_header(&bad_magic),
            Err(CodecError::Corrupt(_))
        ));

        // Corrupt 2: unsupported version 2
        let bad_ver = dir.join("bad_ver.gguf");
        let mut bytes2 = std::fs::read(&path).unwrap();
        bytes2[4..8].copy_from_slice(&2u32.to_le_bytes());
        std::fs::write(&bad_ver, &bytes2).unwrap();
        assert!(matches!(
            read_gguf_header(&bad_ver),
            Err(CodecError::Corrupt(_))
        ));

        // Corrupt 3: absurd tensor_count DoS rejected before allocating
        let bad_cnt = dir.join("bad_cnt.gguf");
        let mut dos_hdr = Vec::new();
        dos_hdr.extend_from_slice(GGUF_MAGIC);
        dos_hdr.extend_from_slice(&GGUF_VERSION_3.to_le_bytes());
        dos_hdr.extend_from_slice(&u64::MAX.to_le_bytes());
        dos_hdr.extend_from_slice(&0u64.to_le_bytes());
        std::fs::write(&bad_cnt, &dos_hdr).unwrap();
        assert!(matches!(
            read_gguf_header(&bad_cnt),
            Err(CodecError::Corrupt(_))
        ));

        // Corrupt 4: truncated tensor payload
        let trunc = dir.join("trunc.gguf");
        let mut bytes4 = std::fs::read(&path).unwrap();
        bytes4.truncate(bytes4.len() - 1);
        std::fs::write(&trunc, &bytes4).unwrap();
        assert!(matches!(
            read_gguf_header(&trunc),
            Err(CodecError::Corrupt(_))
        ));

        let _ = std::fs::remove_dir_all(&dir);
    }
}
