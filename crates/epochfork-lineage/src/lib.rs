pub mod ops;
pub mod wal;
pub mod watchdog;

pub use ops::{
    bisect_checkpoints, branch_run, export_blame_bundle, load_blame_bundle, load_branch_spec,
    wal_path, BisectReport, BisectVerdict, BlameBundle, BlameDoc, BranchSpec, OpsError,
};
pub use wal::{read_wal, LineageWalWriter, StepLineageRecord, WalError, WalReadResult, GENESIS_HASH};
pub use watchdog::{SpikeAlert, SpikeWatchdog};

#[cfg(test)]
mod tests {
    use super::*;
    use epochfork_ckpt::{AsyncCheckpointer, CkptConfig, TensorDtype, TensorInput, TensorSource};
    use epochfork_core::StreamCursor;
    use epochfork_store::{DatasetStore, DocMeta, IngestOptions};
    use std::fs::OpenOptions;
    use std::io::Write;

    fn temp_dir(name: &str) -> std::path::PathBuf {
        let p = std::env::temp_dir().join(format!(
            "epochfork_lineage_test_{}_{}",
            name,
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&p);
        std::fs::create_dir_all(&p).unwrap();
        p
    }

    #[test]
    fn wal_chain_verification_torn_tail_recovery_and_interior_tamper_detection() {
        let dir = temp_dir("wal");
        let wpath = dir.join("run.epwal");
        let mut writer = LineageWalWriter::open_or_create(&wpath).unwrap();

        for step in 0..10u64 {
            writer
                .append(StepLineageRecord {
                    step,
                    micro_batch: 0,
                    doc_ids: vec![step * 2, step * 2 + 1],
                    doc_token_counts: vec![128, 128],
                    batch_blake3: *blake3::hash(&step.to_le_bytes()).as_bytes(),
                    loss: 2.5 - step as f64 * 0.05,
                    grad_norm: 1.0,
                    lr: 1e-4,
                    tok_per_sec: 50_000.0,
                    ckpt_step: if step % 5 == 0 { Some(step) } else { None },
                    view_hash: [7u8; 32],
                    prev_hash: GENESIS_HASH,
                    record_hash: GENESIS_HASH,
                })
                .unwrap();
        }
        writer.sync().unwrap();
        drop(writer);

        let res = read_wal(&wpath).unwrap();
        assert_eq!(res.records.len(), 10);
        assert_eq!(res.torn_tail_bytes, 0);

        // Append torn crash bytes at EOF -> recover cleanly to 10 records!
        {
            let mut f = OpenOptions::new().append(true).open(&wpath).unwrap();
            f.write_all(&[0xFF, 0x00, 0xAB, 0xCD, 0x11]).unwrap();
            f.sync_all().unwrap();
        }
        let recov = read_wal(&wpath).unwrap();
        assert_eq!(recov.records.len(), 10);
        assert_eq!(recov.torn_tail_bytes, 5);

        // Re-opening writer auto-truncates torn tail and continues the exact BLAKE3 chain!
        let mut writer2 = LineageWalWriter::open_or_create(&wpath).unwrap();
        writer2
            .append(StepLineageRecord {
                step: 10,
                micro_batch: 0,
                doc_ids: vec![20],
                doc_token_counts: vec![128],
                batch_blake3: [9u8; 32],
                loss: 2.0,
                grad_norm: 1.0,
                lr: 1e-4,
                tok_per_sec: 50_000.0,
                ckpt_step: Some(10),
                view_hash: [7u8; 32],
                prev_hash: GENESIS_HASH,
                record_hash: GENESIS_HASH,
            })
            .unwrap();
        writer2.sync().unwrap();
        drop(writer2);

        let after = read_wal(&wpath).unwrap();
        assert_eq!(after.records.len(), 11);
        assert_eq!(after.torn_tail_bytes, 0);

        // Corrupt an interior byte in record 0 -> MUST fail closed!
        let mut raw = std::fs::read(&wpath).unwrap();
        raw[16] ^= 0xFF;
        std::fs::write(&wpath, &raw).unwrap();
        let err = read_wal(&wpath).unwrap_err();
        assert!(matches!(err, WalError::CorruptInterior { index: 0, .. }));

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn watchdog_bisect_blame_and_zero_copy_branch_e2e() {
        let dir = temp_dir("time_travel");
        let store_root = dir.join("store");
        let ckpt_root = dir.join("ckpts");

        let store = DatasetStore::open_or_create(&store_root).unwrap();
        let docs: Vec<(Vec<u32>, DocMeta)> = (0..40u32)
            .map(|i| {
                (
                    (0..64).map(|j| 10 + i * 100 + j).collect(),
                    DocMeta {
                        domain_id: 0,
                        quality_score: 0.9,
                        source_hash: i as u64,
                    },
                )
            })
            .collect();
        store
            .ingest_tokens(
                "train@v1",
                &docs,
                &IngestOptions {
                    dedup_minhash: false,
                    ..Default::default()
                },
            )
            .unwrap();
        let view_hash = store.load_view_manifest("train@v1").unwrap().view_hash;

        let mut ckptr = AsyncCheckpointer::open(CkptConfig::new(&ckpt_root, "r1", "main")).unwrap();
        let mut wal = LineageWalWriter::open_or_create(wal_path(&ckpt_root, "r1", "main")).unwrap();
        let mut wd = SpikeWatchdog::new(32, 6, 4.0);
        let mut spike_step = None;

        for step in 0..=20u64 {
            let loss = if step == 14 { 9.8 } else { 2.0 - step as f64 * 0.02 };
            let gnorm = if step == 14 { 42.0 } else { 1.1 };
            let doc_ids = vec![step, step + 15];
            if let Some(alert) = wd.observe(step, loss, gnorm, &doc_ids) {
                spike_step = Some(alert.step);
            }
            wal.append(StepLineageRecord {
                step,
                micro_batch: 0,
                doc_ids,
                doc_token_counts: vec![64, 64],
                batch_blake3: *blake3::hash(&step.to_le_bytes()).as_bytes(),
                loss,
                grad_norm: gnorm,
                lr: 1e-4,
                tok_per_sec: 40_000.0,
                ckpt_step: if step % 4 == 0 { Some(step) } else { None },
                view_hash,
                prev_hash: GENESIS_HASH,
                record_hash: GENESIS_HASH,
            })
            .unwrap();

            if step % 4 == 0 {
                // Encode step marker into a tiny weight tensor so bisect can simulate eval regression after step 12
                let val: f32 = if step >= 16 { 100.0 } else { 1.0 };
                let mut cur = StreamCursor::initial(view_hash, 42);
                cur.doc_cursor = step;
                ckptr
                    .save_async(
                        step,
                        vec![TensorInput {
                            name: "w".into(),
                            shape: vec![4],
                            dtype: TensorDtype::Fp32,
                            source: TensorSource::Host(
                                [val; 4]
                                    .iter()
                                    .flat_map(|x| x.to_le_bytes())
                                    .collect(),
                            ),
                        }],
                        Some(cur),
                        None,
                        "{}".into(),
                        false,
                    )
                    .unwrap();
            }
        }
        wal.sync().unwrap();
        ckptr.flush().unwrap();
        assert_eq!(spike_step, Some(14));

        // 1. Bisect [0, 20] -> must pinpoint last_good=12, first_bad=16 and include step 14's docs (14, 29)!
        let rep = bisect_checkpoints(&ckpt_root, "r1", "main", 0, 20, |_s, ckpt| {
            let v = f32::from_le_bytes(ckpt.tensors[0].bytes[0..4].try_into().unwrap());
            Ok(if v < 50.0 {
                BisectVerdict::Good
            } else {
                BisectVerdict::Bad
            })
        })
        .unwrap();
        assert_eq!(rep.last_good_step, 12);
        assert_eq!(rep.first_bad_step, 16);
        assert!(rep.suspect_doc_ids.contains(&14));
        assert!(rep.suspect_doc_ids.contains(&29));

        // 2. Export self-contained blame bundle for step 14 -> pre_ckpt must be step 12
        let bpath = dir.join("spike_14.epbundle");
        let bundle =
            export_blame_bundle(&ckpt_root, &store_root, "r1", "main", 14, "train@v1", &bpath)
                .unwrap();
        assert_eq!(bundle.pre_ckpt_step, 12);
        assert_eq!(bundle.docs.len(), 2);
        let reloaded = load_blame_bundle(&bpath).unwrap();
        assert_eq!(reloaded.target_step, 14);
        assert_eq!(reloaded.docs[0].tokens.len(), 64);

        // 3. Zero-copy branch from step 12 dropping toxic doc 14!
        let bspec = branch_run(
            &ckpt_root,
            &store_root,
            "r1",
            "main",
            12,
            "clean_fix",
            "train@v1",
            &[14],
            None,
            Some(5e-5),
        )
        .unwrap();
        assert_eq!(bspec.forked_from_step, 12);
        assert_eq!(bspec.quarantined_doc_ids, vec![14]);
        let clean_view = store.open_view(&bspec.dataset_view_name).unwrap();
        assert_eq!(clean_view.active_doc_count(), 39);

        let _ = std::fs::remove_dir_all(&dir);
    }
}
