pub mod engine;
pub mod manifest;
pub mod streaming;

pub use engine::{
    branch_dir, list_committed_steps, list_committed_steps_with_ancestry, load_manifest,
    load_manifest_with_ancestry, manifest_path, restore_checkpoint, run_dir, verify_checkpoint,
    AsyncCheckpointer, CkptConfig, CkptError, RawCudaPtr, RestoredCheckpoint, RestoredTensor,
    TensorInput, TensorSource,
};
pub use manifest::{BranchHead, CheckpointManifest, TensorChunkMeta, TensorCodec, TensorDtype};

#[cfg(test)]
mod tests {
    use super::*;
    use epochfork_cuda::CudaContextHandle;
    use std::fs::OpenOptions;
    use std::io::{Read, Seek, SeekFrom, Write};

    fn temp_dir(name: &str) -> std::path::PathBuf {
        let p = std::env::temp_dir().join(format!(
            "epochfork_ckpt_test_{}_{}",
            name,
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&p);
        std::fs::create_dir_all(&p).unwrap();
        p
    }

    fn bf16_from_f32(f: f32) -> u16 {
        (f.to_bits() >> 16) as u16
    }

    fn f32_from_bf16(b: u16) -> f32 {
        f32::from_bits((b as u32) << 16)
    }

    #[test]
    fn async_ordered_float_delta_chain_compression_restore_and_bitflip_fail_closed() {
        let dir = temp_dir("delta_chain");
        let mut cfg = CkptConfig::new(&dir, "llama_test", "main");
        cfg.base_interval = 4; // steps 0, 4 are Base; 1,2,3,5 are O(1) Deltas!
        let mut ckptr = AsyncCheckpointer::open(cfg).unwrap();

        let n = 262_144usize; // 512 KB BF16 weight matrix
        let mut weights_bf16: Vec<u16> = (0..n)
            .map(|i| {
                let v = ((i as f32 * 0.00137).sin()) * 0.5;
                bf16_from_f32(v)
            })
            .collect();
        let mut m_fp32: Vec<u32> = (0..n / 2)
            .map(|i| (((i as f32) * 0.0007).cos() * 0.01).to_bits())
            .collect();

        let mut expected_snapshots: Vec<(Vec<u8>, Vec<u8>)> = Vec::new();
        for step in 0..6u64 {
            // Simulate realistic small AdamW update on BF16 weights + FP32 momentum
            if step > 0 {
                for (i, w) in weights_bf16.iter_mut().enumerate() {
                    if i % 3 == 0 {
                        let updated = f32_from_bf16(*w) + if i % 2 == 0 { 1e-3 } else { -1e-3 };
                        *w = bf16_from_f32(updated);
                    }
                }
                for (i, m) in m_fp32.iter_mut().enumerate() {
                    let updated = f32::from_bits(*m) + if i % 2 == 0 { 1e-5 } else { -1e-5 };
                    *m = updated.to_bits();
                }
            }

            let mut w_bytes = Vec::with_capacity(n * 2);
            for &x in &weights_bf16 {
                w_bytes.extend_from_slice(&x.to_le_bytes());
            }
            let mut m_bytes = Vec::with_capacity((n / 2) * 4);
            for &x in &m_fp32 {
                m_bytes.extend_from_slice(&x.to_le_bytes());
            }
            expected_snapshots.push((w_bytes.clone(), m_bytes.clone()));

            let inputs = vec![
                TensorInput {
                    name: "layers.0.weight".into(),
                    shape: vec![512, 512],
                    dtype: TensorDtype::Bf16,
                    source: TensorSource::Host(w_bytes),
                },
                TensorInput {
                    name: "opt.layers.0.exp_avg".into(),
                    shape: vec![256, 512],
                    dtype: TensorDtype::Fp32,
                    source: TensorSource::Host(m_bytes),
                },
            ];
            let rng = format!("rng_step_{step}").into_bytes();
            let stall_us = ckptr
                .save_async(step, inputs, None, Some(rng), format!("{{\"step\":{step}}}"), false)
                .unwrap();
            assert!(stall_us < 500_000);
        }

        let last = ckptr.flush().unwrap().expect("expected final manifest");
        assert_eq!(last.step, 5);
        assert!(!last.is_base);
        assert_eq!(last.base_step, 4);

        let steps = list_committed_steps(&dir, "llama_test", "main").unwrap();
        assert_eq!(steps, vec![0, 1, 2, 3, 4, 5]);

        let m0 = load_manifest(&dir, "llama_test", "main", 0).unwrap();
        let m1 = load_manifest(&dir, "llama_test", "main", 1).unwrap();
        assert!(m0.is_base);
        assert!(!m1.is_base);
        assert_eq!(m1.base_step, 0);
        println!(
            "[ckpt] Base step 0 ratio={:.2}x ({}B -> {}B) | Delta step 1 ratio={:.2}x ({}B -> {}B)",
            m0.compression_ratio(),
            m0.total_raw_bytes,
            m0.total_compressed_bytes,
            m1.compression_ratio(),
            m1.total_raw_bytes,
            m1.total_compressed_bytes
        );
        // Delta checkpoint must beat raw size dramatically and beat Base!
        assert!(m1.compression_ratio() > 2.5, "got ratio {}", m1.compression_ratio());
        assert!(m1.total_compressed_bytes < m0.total_compressed_bytes);

        // Verify BIT-EXACT restore of every step 0..6!
        for step in 0..6usize {
            let restored = restore_checkpoint(&dir, "llama_test", "main", step as u64).unwrap();
            assert_eq!(restored.tensors[0].bytes, expected_snapshots[step].0);
            assert_eq!(restored.tensors[1].bytes, expected_snapshots[step].1);
            assert_eq!(
                restored.rng_blob.unwrap(),
                format!("rng_step_{step}").into_bytes()
            );
        }

        // Simulate a crashed torn `.tmp` file sitting alongside step 5 -> committed steps unaffected
        let steps_dir = branch_dir(&dir, "llama_test", "main").join("steps");
        std::fs::write(steps_dir.join("step_00000006.epckpt.tmp"), b"torn half-written").unwrap();
        assert_eq!(
            list_committed_steps(&dir, "llama_test", "main").unwrap(),
            vec![0, 1, 2, 3, 4, 5]
        );

        // Corrupt 1 single bit in step 1 delta file -> MUST fail closed!
        let dpath = steps_dir.join("step_00000001.epckpt");
        {
            let mut f = OpenOptions::new().read(true).write(true).open(&dpath).unwrap();
            f.seek(SeekFrom::Start(16)).unwrap();
            let mut b = [0u8; 1];
            f.read_exact(&mut b).unwrap();
            b[0] ^= 0x80;
            f.seek(SeekFrom::Start(16)).unwrap();
            f.write_all(&b).unwrap();
            f.sync_all().unwrap();
        }
        let err = restore_checkpoint(&dir, "llama_test", "main", 1).unwrap_err();
        assert!(matches!(err, CkptError::ChecksumMismatch { .. }), "got {err:?}");
        // Step 2 (anchored directly to Base step 0!) MUST STILL RESTORE CLEANLY (fault isolation!)
        let s2 = restore_checkpoint(&dir, "llama_test", "main", 2).unwrap();
        assert_eq!(s2.tensors[0].bytes, expected_snapshots[2].0);

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn cuda_rtx4060_async_d2h_snapshot_and_bit_exact_restore() {
        if CudaContextHandle::device_count().unwrap_or(0) < 1 {
            return;
        }
        let dir = temp_dir("cuda_d2h");
        let ctx = CudaContextHandle::retain_primary(0).unwrap();
        let stream = ctx.create_stream().unwrap();

        let n = 65_536usize;
        let byte_len = n * 2;
        let mut h_src = ctx.alloc_pinned(byte_len).unwrap();
        for (i, c) in h_src.as_mut_slice().chunks_exact_mut(2).enumerate() {
            let bf = bf16_from_f32((i as f32 * 0.003).sin());
            c.copy_from_slice(&bf.to_le_bytes());
        }
        let d_buf = ctx.alloc_device(byte_len).unwrap();
        // SAFETY: `h_src` and `d_buf` remain alive and unmodified until `stream.synchronize()` finishes.
        unsafe {
            stream.copy_htod_async(&d_buf, &h_src, byte_len).unwrap();
        }
        stream.synchronize().unwrap();

        let mut ckptr = AsyncCheckpointer::open(CkptConfig::new(&dir, "gpu_run", "main")).unwrap();
        let stall_us = ckptr
            .save_async(
                0,
                vec![TensorInput {
                    name: "gpu.weight".into(),
                    shape: vec![256, 256],
                    dtype: TensorDtype::Bf16,
                    // SAFETY: `d_buf` is a valid device allocation on ordinal 0 of size `byte_len`.
                    source: unsafe { TensorSource::from_raw_cuda_ptr(0, d_buf.device_ptr(), byte_len) },
                }],
                None,
                None,
                "{}".into(),
                true,
            )
            .unwrap();
        println!("[RTX 4060 async D2H stall] {stall_us} us");
        ckptr.flush().unwrap();

        let restored = restore_checkpoint(&dir, "gpu_run", "main", 0).unwrap();
        assert_eq!(restored.tensors[0].bytes, h_src.as_slice());

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn ckpt01_path_safety_rejects_traversal_and_bad_manifest_paths() {
        let dir = temp_dir("ckpt01_path_safety");
        for bad in ["../escape", "a/b", "a\\b", "C:drive", "CON", "nul.cbor", ""] {
            assert!(
                matches!(
                    AsyncCheckpointer::open(CkptConfig::new(&dir, bad, "main")),
                    Err(CkptError::PathSafety(_))
                ),
                "expected PathSafety for run_id={bad:?}"
            );
            assert!(
                matches!(
                    AsyncCheckpointer::open(CkptConfig::new(&dir, "run1", bad)),
                    Err(CkptError::PathSafety(_))
                ),
                "expected PathSafety for branch={bad:?}"
            );
            assert!(matches!(
                load_manifest(&dir, bad, "main", 0),
                Err(CkptError::PathSafety(_))
            ));
            assert!(matches!(
                list_committed_steps(&dir, "run1", bad),
                Err(CkptError::PathSafety(_))
            ));
            assert!(matches!(
                restore_checkpoint(&dir, bad, "main", 0),
                Err(CkptError::PathSafety(_))
            ));
            assert!(matches!(
                verify_checkpoint(&dir, "run1", bad, 0),
                Err(CkptError::PathSafety(_))
            ));
        }

        // Write valid checkpoint then tamper manifest `data_file` and `base_branch` with traversal paths
        let mut ckptr = AsyncCheckpointer::open(CkptConfig::new(&dir, "run1", "main")).unwrap();
        ckptr
            .save_async(
                0,
                vec![TensorInput {
                    name: "w".into(),
                    shape: vec![4],
                    dtype: TensorDtype::Fp32,
                    source: TensorSource::Host(vec![0u8; 16]),
                }],
                None,
                None,
                "{}".into(),
                true,
            )
            .unwrap();
        let orig = ckptr.flush().unwrap().unwrap();
        drop(ckptr);

        let mpath = manifest_path(&branch_dir(&dir, "run1", "main"), 0);

        let mut bad_df = orig.clone();
        bad_df.data_file = "../../etc/passwd".into();
        let mut buf = Vec::new();
        ciborium::into_writer(&bad_df, &mut buf).unwrap();
        std::fs::write(&mpath, &buf).unwrap();
        assert!(matches!(
            load_manifest(&dir, "run1", "main", 0),
            Err(CkptError::PathSafety(_))
        ));

        let mut bad_bb = orig.clone();
        bad_bb.is_base = false;
        bad_bb.base_branch = "../other".into();
        let mut buf2 = Vec::new();
        ciborium::into_writer(&bad_bb, &mut buf2).unwrap();
        std::fs::write(&mpath, &buf2).unwrap();
        assert!(matches!(
            load_manifest(&dir, "run1", "main", 0),
            Err(CkptError::PathSafety(_))
        ));

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn ckpt03_tile_overflow_and_cuda_ptr_validation() {
        let dir = temp_dir("ckpt03_validation");
        let mut cfg = CkptConfig::new(&dir, "run1", "main");
        cfg.pinned_tile_mb = usize::MAX;
        let mut ckptr = AsyncCheckpointer::open(cfg).unwrap();
        let err = ckptr
            .save_async(
                0,
                vec![TensorInput {
                    name: "w".into(),
                    shape: vec![4],
                    dtype: TensorDtype::U8,
                    source: TensorSource::Host(vec![1, 2, 3, 4]),
                }],
                None,
                None,
                "{}".into(),
                true,
            )
            .unwrap_err();
        assert!(matches!(err, CkptError::InvalidTensor(_, _)), "got {err:?}");
        drop(ckptr);

        // Null pointer and pointer+len overflow must fail with InvalidTensor BEFORE calling CUDA Driver API
        let mut ckptr2 = AsyncCheckpointer::open(CkptConfig::new(&dir, "run2", "main")).unwrap();
        let err_null = ckptr2
            .save_async(
                0,
                vec![TensorInput {
                    name: "null_w".into(),
                    shape: vec![4],
                    dtype: TensorDtype::U8,
                    // SAFETY: Testing fail-closed null validation; never dereferenced.
                    source: unsafe { TensorSource::from_raw_cuda_ptr(0, 0, 4) },
                }],
                None,
                None,
                "{}".into(),
                true,
            )
            .unwrap_err();
        assert!(matches!(err_null, CkptError::InvalidTensor(_, _)), "got {err_null:?}");

        let err_ovf = ckptr2
            .save_async(
                0,
                vec![TensorInput {
                    name: "ovf_w".into(),
                    shape: vec![16],
                    dtype: TensorDtype::U8,
                    // SAFETY: Testing fail-closed pointer overflow validation; never dereferenced.
                    source: unsafe { TensorSource::from_raw_cuda_ptr(0, u64::MAX - 4, 16) },
                }],
                None,
                None,
                "{}".into(),
                true,
            )
            .unwrap_err();
        assert!(matches!(err_ovf, CkptError::InvalidTensor(_, _)), "got {err_ovf:?}");

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn ckpt04_06_resave_active_base_and_reject_delta_cycles_and_chains() {
        let dir = temp_dir("ckpt04_06_cycles");
        let mut cfg = CkptConfig::new(&dir, "run1", "main");
        cfg.base_interval = 10;
        let mut ckptr = AsyncCheckpointer::open(cfg).unwrap();

        let make_tensor = |v: f32| {
            vec![TensorInput {
                name: "w".into(),
                shape: vec![8],
                dtype: TensorDtype::Fp32,
                source: TensorSource::Host(
                    [v; 8].iter().flat_map(|x| x.to_le_bytes()).collect(),
                ),
            }]
        };

        // Save step 0 (base), step 1 (delta anchored to 0), then RE-SAVE step 0!
        ckptr
            .save_async(0, make_tensor(1.0), None, None, "{}".into(), false)
            .unwrap();
        let m0_first = ckptr.flush().unwrap().unwrap();
        assert!(m0_first.is_base);
        assert_eq!(m0_first.data_file, "step_00000000.epckpt");

        ckptr
            .save_async(1, make_tensor(2.0), None, None, "{}".into(), false)
            .unwrap();
        let m1 = ckptr.flush().unwrap().unwrap();
        assert!(!m1.is_base);
        assert_eq!(m1.base_step, 0);

        // Re-save active base step 0: MUST remain is_base=true (never self-referential delta!)
        // and MUST write to a unique sibling data file without overwriting step_00000000.epckpt!
        ckptr
            .save_async(0, make_tensor(3.0), None, None, "{}".into(), false)
            .unwrap();
        let m0_second = ckptr.flush().unwrap().unwrap();
        assert!(m0_second.is_base, "re-saved active base step must remain base");
        assert_ne!(
            m0_second.data_file, "step_00000000.epckpt",
            "re-save must use unique sibling data_file"
        );
        let steps_dir = branch_dir(&dir, "run1", "main").join("steps");
        assert!(steps_dir.join("step_00000000.epckpt").exists());
        assert!(steps_dir.join(&m0_second.data_file).exists());
        drop(ckptr);

        let r0 = restore_checkpoint(&dir, "run1", "main", 0).unwrap();
        let expected3: Vec<u8> = [3.0f32; 8].iter().flat_map(|x| x.to_le_bytes()).collect();
        assert_eq!(r0.tensors[0].bytes, expected3);

        // Craft self-referential delta (step 1 -> step 1) with valid manifest_blake3 -> must fail closed with InvalidTensor
        let m1_path = manifest_path(&branch_dir(&dir, "run1", "main"), 1);
        let mut self_ref = m1.clone();
        self_ref.is_base = false;
        self_ref.base_branch = "main".into();
        self_ref.base_step = 1;
        self_ref.base_manifest_blake3 = None;
        self_ref.manifest_blake3 = Some(self_ref.compute_manifest_blake3().unwrap());
        let mut b = Vec::new();
        ciborium::into_writer(&self_ref, &mut b).unwrap();
        std::fs::write(&m1_path, &b).unwrap();
        let err_self = restore_checkpoint(&dir, "run1", "main", 1).unwrap_err();
        assert!(matches!(err_self, CkptError::InvalidTensor(_, _)), "got {err_self:?}");

        // Craft 2-hop delta chain / cycle (step 2 -> step 1 -> step 2) -> must fail closed with InvalidTensor
        let m2_path = manifest_path(&branch_dir(&dir, "run1", "main"), 2);
        let mut c1 = m1.clone();
        c1.step = 1;
        c1.is_base = false;
        c1.base_branch = "main".into();
        c1.base_step = 2;
        c1.base_manifest_blake3 = None;
        c1.manifest_blake3 = Some(c1.compute_manifest_blake3().unwrap());
        let mut b1 = Vec::new();
        ciborium::into_writer(&c1, &mut b1).unwrap();
        std::fs::write(&m1_path, &b1).unwrap();

        let mut c2 = m1.clone();
        c2.step = 2;
        c2.is_base = false;
        c2.base_branch = "main".into();
        c2.base_step = 1;
        c2.base_manifest_blake3 = None;
        c2.manifest_blake3 = Some(c2.compute_manifest_blake3().unwrap());
        let mut b2 = Vec::new();
        ciborium::into_writer(&c2, &mut b2).unwrap();
        std::fs::write(&m2_path, &b2).unwrap();

        let err_cycle = restore_checkpoint(&dir, "run1", "main", 1).unwrap_err();
        assert!(matches!(err_cycle, CkptError::InvalidTensor(_, _)), "got {err_cycle:?}");

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn ckpt05_rejects_oom_chunk_range_raw_len_tamper_and_zstd_bomb() {
        let dir = temp_dir("ckpt05_bounds");
        let mut ckptr = AsyncCheckpointer::open(CkptConfig::new(&dir, "run1", "main")).unwrap();
        ckptr
            .save_async(
                0,
                vec![TensorInput {
                    name: "w".into(),
                    shape: vec![16],
                    dtype: TensorDtype::U8,
                    source: TensorSource::Host(vec![42u8; 16]),
                }],
                None,
                None,
                "{}".into(),
                true,
            )
            .unwrap();
        let orig = ckptr.flush().unwrap().unwrap();
        drop(ckptr);

        let bdir = branch_dir(&dir, "run1", "main");
        let mpath = manifest_path(&bdir, 0);

        // 1. Huge compressed_len > file_len (even with recomputed manifest_blake3) -> must fail with InvalidTensor BEFORE allocating
        let mut huge_comp = orig.clone();
        huge_comp.tensors[0].compressed_len = 1u64 << 50;
        huge_comp.manifest_blake3 = Some(huge_comp.compute_manifest_blake3().unwrap());
        let mut buf = Vec::new();
        ciborium::into_writer(&huge_comp, &mut buf).unwrap();
        std::fs::write(&mpath, &buf).unwrap();
        let err = restore_checkpoint(&dir, "run1", "main", 0).unwrap_err();
        assert!(matches!(err, CkptError::InvalidTensor(_, _)), "got {err:?}");

        // 2. Tampered raw_len != shape * elem_bytes -> must fail with InvalidTensor BEFORE decompressing
        let mut bad_raw = orig.clone();
        bad_raw.tensors[0].raw_len = 1u64 << 40;
        bad_raw.manifest_blake3 = Some(bad_raw.compute_manifest_blake3().unwrap());
        let mut buf2 = Vec::new();
        ciborium::into_writer(&bad_raw, &mut buf2).unwrap();
        std::fs::write(&mpath, &buf2).unwrap();
        let err2 = restore_checkpoint(&dir, "run1", "main", 0).unwrap_err();
        assert!(matches!(err2, CkptError::InvalidTensor(_, _)), "got {err2:?}");

        // 3. Zstd bomb: compressed payload expands to 2 MiB of zeros, manifest claims shape=[16] (16 bytes) with matching CRC32C
        let bomb_raw = vec![0u8; 2 * 1024 * 1024];
        let bomb_comp = zstd::bulk::compress(&bomb_raw, 3).unwrap();
        let dpath = bdir.join("steps").join(&orig.data_file);
        std::fs::write(&dpath, &bomb_comp).unwrap();

        let mut bomb_manifest = orig.clone();
        bomb_manifest.tensors[0].offset = 0;
        bomb_manifest.tensors[0].compressed_len = bomb_comp.len() as u64;
        bomb_manifest.tensors[0].crc32c = epochfork_core::crc32c(0, &bomb_comp);
        bomb_manifest.tensors[0].raw_len = 16;
        bomb_manifest.manifest_blake3 = Some(bomb_manifest.compute_manifest_blake3().unwrap());
        let mut buf3 = Vec::new();
        ciborium::into_writer(&bomb_manifest, &mut buf3).unwrap();
        std::fs::write(&mpath, &buf3).unwrap();

        let err3 = restore_checkpoint(&dir, "run1", "main", 0).unwrap_err();
        assert!(matches!(err3, CkptError::Zstd(_)), "got {err3:?}");

        // 4. Truncated decompressed payload (valid zstd of 8 bytes when manifest declares 16 bytes)
        let trunc_comp = zstd::bulk::compress(&[0u8; 8], 3).unwrap();
        std::fs::write(&dpath, &trunc_comp).unwrap();
        let mut trunc_manifest = orig.clone();
        trunc_manifest.tensors[0].offset = 0;
        trunc_manifest.tensors[0].compressed_len = trunc_comp.len() as u64;
        trunc_manifest.tensors[0].crc32c = epochfork_core::crc32c(0, &trunc_comp);
        trunc_manifest.tensors[0].raw_len = 16;
        trunc_manifest.manifest_blake3 = Some(trunc_manifest.compute_manifest_blake3().unwrap());
        let mut buf4 = Vec::new();
        ciborium::into_writer(&trunc_manifest, &mut buf4).unwrap();
        std::fs::write(&mpath, &buf4).unwrap();
        let err4 = restore_checkpoint(&dir, "run1", "main", 0).unwrap_err();
        assert!(matches!(err4, CkptError::Zstd(_)), "got {err4:?}");

        // 5. Delta base tensor length mismatch fails closed with InvalidTensor
        let mut ckptr_b = AsyncCheckpointer::open(CkptConfig::new(&dir, "run_delta_len", "main")).unwrap();
        ckptr_b
            .save_async(
                0,
                vec![TensorInput {
                    name: "w".into(),
                    shape: vec![4],
                    dtype: TensorDtype::Bf16,
                    source: TensorSource::Host(vec![0u8; 8]),
                }],
                None,
                None,
                "{}".into(),
                true,
            )
            .unwrap();
        ckptr_b.flush().unwrap();
        ckptr_b
            .save_async(
                1,
                vec![TensorInput {
                    name: "w".into(),
                    shape: vec![4],
                    dtype: TensorDtype::Bf16,
                    source: TensorSource::Host(vec![1u8; 8]),
                }],
                None,
                None,
                "{}".into(),
                false,
            )
            .unwrap();
        let m1 = ckptr_b.flush().unwrap().unwrap();
        drop(ckptr_b);

        // Replace base step 0 with a smaller BF16 tensor [2] (4 bytes) so delta step 1's base has mismatched len!
        let mut ckptr_b2 = AsyncCheckpointer::open(CkptConfig::new(&dir, "run_delta_len", "main")).unwrap();
        ckptr_b2
            .save_async(
                0,
                vec![TensorInput {
                    name: "w".into(),
                    shape: vec![2],
                    dtype: TensorDtype::Bf16,
                    source: TensorSource::Host(vec![0u8; 4]),
                }],
                None,
                None,
                "{}".into(),
                true,
            )
            .unwrap();
        ckptr_b2.flush().unwrap();
        drop(ckptr_b2);
        assert!(!m1.is_base);
        // With BUG-01 fixed, step 1 still pins its original immutable base manifest; clear
        // `base_manifest_blake3` to simulate a legacy v1 manifest resolving the smaller base step 0.
        let mut legacy_m1 = m1.clone();
        legacy_m1.base_manifest_blake3 = None;
        legacy_m1.manifest_blake3 = Some(legacy_m1.compute_manifest_blake3().unwrap());
        let mut legacy_buf = Vec::new();
        ciborium::into_writer(&legacy_m1, &mut legacy_buf).unwrap();
        std::fs::write(
            manifest_path(&branch_dir(&dir, "run_delta_len", "main"), 1),
            &legacy_buf,
        )
        .unwrap();
        let err5 = restore_checkpoint(&dir, "run_delta_len", "main", 1).unwrap_err();
        assert!(matches!(err5, CkptError::InvalidTensor(_, _)), "got {err5:?}");

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn verify_g4_spike_export_checkpoint_fixtures() {
        let ckpt_root = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("..")
            .join("..")
            .join("benchmarks")
            .join("g4_spike_export")
            .join("ckpts");
        let steps = list_committed_steps(&ckpt_root, "g4_spike_run", "main").unwrap();
        assert!(!steps.is_empty());
        for s in steps {
            let m = verify_checkpoint(&ckpt_root, "g4_spike_run", "main", s).unwrap();
            assert_eq!(m.step, s);
        }
    }

    #[test]
    fn ckpt07_08_corrupt_head_fails_closed_and_poisons_queued_jobs_and_latest_step_monotonic() {
        let dir = temp_dir("ckpt07_08_head");
        let mut ckptr = AsyncCheckpointer::open(CkptConfig::new(&dir, "run1", "main")).unwrap();

        let mk = |v: u8| {
            vec![TensorInput {
                name: "w".into(),
                shape: vec![8],
                dtype: TensorDtype::U8,
                source: TensorSource::Host(vec![v; 8]),
            }]
        };

        // Save step 10, then save older step 4 -> HEAD.latest_step must stay monotonic (10)
        ckptr
            .save_async(10, mk(10), None, None, "{}".into(), true)
            .unwrap();
        ckptr.flush().unwrap();
        ckptr
            .save_async(4, mk(4), None, None, "{}".into(), false)
            .unwrap();
        ckptr.flush().unwrap();

        let head_path = branch_dir(&dir, "run1", "main").join("HEAD.cbor");
        let head_bytes = std::fs::read(&head_path).unwrap();
        let head: BranchHead = ciborium::from_reader(&head_bytes[..]).unwrap();
        assert_eq!(head.latest_step, 10, "HEAD.latest_step must not regress");

        // Corrupt HEAD.cbor and queue two saves rapidly -> job 1 fails on HEAD decode, job 2 must NOT commit!
        std::fs::write(&head_path, b"\xFF\xFFnot valid cbor").unwrap();
        let _ = ckptr.save_async(20, mk(20), None, None, "{}".into(), false);
        let _ = ckptr.save_async(21, mk(21), None, None, "{}".into(), false);
        let flush_err = ckptr.flush().unwrap_err();
        assert!(
            matches!(flush_err, CkptError::BackgroundFailure(_)),
            "got {flush_err:?}"
        );
        // Neither step 20 NOR step 21 should commit when HEAD.cbor is corrupt (BUG-08)!
        let steps = list_committed_steps(&dir, "run1", "main").unwrap();
        assert!(
            !steps.contains(&20) && !steps.contains(&21),
            "corrupt HEAD must block both step 20 and queued step 21: {steps:?}"
        );

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn wave0d_base_resave_preserves_dependent_delta_and_manifest_tamper_fails_closed() {
        let dir = temp_dir("wave0d_ckpt");
        let mut cfg = CkptConfig::new(&dir, "run1", "main");
        cfg.base_interval = 10;
        let mut ckptr = AsyncCheckpointer::open(cfg).unwrap();

        let mk_bf16 = |base: u16| -> Vec<TensorInput> {
            let mut bytes = Vec::with_capacity(64);
            for i in 0..32u16 {
                bytes.extend_from_slice(&base.wrapping_add(i).to_le_bytes());
            }
            vec![TensorInput {
                name: "w".into(),
                shape: vec![32],
                dtype: TensorDtype::Bf16,
                source: TensorSource::Host(bytes),
            }]
        };

        // 1. Duplicate tensor names must be rejected up front
        let dup = vec![
            TensorInput { name: "w".into(), shape: vec![4], dtype: TensorDtype::U8, source: TensorSource::Host(vec![1; 4]) },
            TensorInput { name: "w".into(), shape: vec![4], dtype: TensorDtype::U8, source: TensorSource::Host(vec![2; 4]) },
        ];
        assert!(matches!(
            ckptr.save_async(0, dup, None, None, "{}".into(), true),
            Err(CkptError::InvalidTensor(_, _))
        ));

        // 2. Save Base step 0, then Delta step 1, then OVERWRITE Base step 0 with different weights!
        ckptr.save_async(0, mk_bf16(0x3F80), None, None, "{\"v\":1}".into(), true).unwrap();
        ckptr.save_async(1, mk_bf16(0x3F81), None, None, "{\"v\":2}".into(), false).unwrap();
        ckptr.flush().unwrap();
        ckptr.save_async(0, mk_bf16(0x4100), None, None, "{\"v\":3}".into(), true).unwrap();
        ckptr.flush().unwrap();

        // BOTH new step 0 AND old delta step 1 must restore bit-identically (BUG-01)!
        let r0 = restore_checkpoint(&dir, "run1", "main", 0).unwrap();
        assert_eq!(r0.manifest.metadata_json, "{\"v\":3}");
        let r1 = restore_checkpoint(&dir, "run1", "main", 1).unwrap();
        assert_eq!(r1.manifest.metadata_json, "{\"v\":2}");
        assert_eq!(r1.tensors[0].bytes[0..2], 0x3F81u16.to_le_bytes());

        // 3. Tampering with metadata_json inside manifest.cbor must fail manifest_blake3 (BUG-08)!
        let mpath = manifest_path(&branch_dir(&dir, "run1", "main"), 1);
        let mut m = load_manifest(&dir, "run1", "main", 1).unwrap();
        m.metadata_json = "{\"v\":999}".into();
        let mut bad_bytes = Vec::new();
        ciborium::into_writer(&m, &mut bad_bytes).unwrap();
        std::fs::write(&mpath, &bad_bytes).unwrap();
        assert!(matches!(
            load_manifest(&dir, "run1", "main", 1),
            Err(CkptError::IntegrityMismatch { .. })
        ));

        let _ = std::fs::remove_dir_all(&dir);
    }
}
