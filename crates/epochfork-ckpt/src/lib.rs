pub mod engine;
pub mod manifest;

pub use engine::{
    branch_dir, list_committed_steps, load_manifest, manifest_path, restore_checkpoint, run_dir,
    verify_checkpoint, AsyncCheckpointer, CkptConfig, CkptError, RestoredCheckpoint,
    RestoredTensor, TensorInput, TensorSource,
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
        stream.copy_htod_async(&d_buf, &h_src, byte_len).unwrap();
        stream.synchronize().unwrap();

        let mut ckptr = AsyncCheckpointer::open(CkptConfig::new(&dir, "gpu_run", "main")).unwrap();
        let stall_us = ckptr
            .save_async(
                0,
                vec![TensorInput {
                    name: "gpu.weight".into(),
                    shape: vec![256, 256],
                    dtype: TensorDtype::Bf16,
                    source: TensorSource::CudaPtr {
                        device_ordinal: 0,
                        ptr: d_buf.device_ptr(),
                        byte_len,
                    },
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
}
