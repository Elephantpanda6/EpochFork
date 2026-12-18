pub mod ops;
pub mod segmented_wal;
pub mod unlearn;
pub mod wal;
pub mod watchdog;

pub use ops::{
    bisect_checkpoint_steps, bisect_checkpoints, branch_run, export_blame_bundle,
    load_blame_bundle, load_branch_spec, wal_path, BisectReport, BisectVerdict, BlameBundle,
    BlameDoc, BranchSpec, OpsError, MAX_BLAME_BUNDLE_BYTES,
};
pub use segmented_wal::{
    SegmentedWalConfig, SegmentedWalReader, SegmentedWalSummary, SegmentedWalWriter,
    SparseIndexEntry, EPIDX_MAGIC, EPWAL2_SEG_MAGIC,
};
pub use unlearn::{
    execute_surgical_unlearn, plan_surgical_unlearn, segmented_wal_dir, LineageError, UnlearnPlan,
};
pub use wal::{
    read_wal, LineageWalWriter, StepLineageRecord, WalError, WalReadResult, GENESIS_HASH,
    MAX_WAL_FRAME_LEN, WAL_V2_MAGIC,
};
pub use watchdog::{SpikeAlert, SpikeWatchdog};

#[cfg(test)]
pub(crate) fn rotate_failpoint_lock() -> &'static std::sync::RwLock<()> {
    static LOCK: std::sync::OnceLock<std::sync::RwLock<()>> = std::sync::OnceLock::new();
    LOCK.get_or_init(|| std::sync::RwLock::new(()))
}

#[cfg(test)]
pub(crate) fn unlearn_failpoint_lock() -> &'static std::sync::RwLock<()> {
    static LOCK: std::sync::OnceLock<std::sync::RwLock<()>> = std::sync::OnceLock::new();
    LOCK.get_or_init(|| std::sync::RwLock::new(()))
}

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

    #[test]
    fn legacy_g4_fixtures_wal_v1_and_blame_bundle_load_cleanly() {
        let repo_root = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("..")
            .join("..");
        let wal_fixture = repo_root
            .join("benchmarks")
            .join("g4_spike_export")
            .join("ckpts")
            .join("g4_spike_run")
            .join("branches")
            .join("main")
            .join("run.epwal");
        let bundle_fixture = repo_root
            .join("benchmarks")
            .join("g4_spike_export")
            .join("spike_g4.epbundle");

        // 1. Legacy v1 WAL fixture must parse and verify cleanly with zero torn bytes
        let wal_res = read_wal(&wal_fixture).unwrap();
        assert!(!wal_res.records.is_empty());
        assert_eq!(wal_res.torn_tail_bytes, 0);

        // Copying legacy v1 fixture and opening with LineageWalWriter keeps v1 format (no mixed v1/v2!)
        let dir = temp_dir("legacy_fixture_copy");
        let copy_wal = dir.join("run.epwal");
        std::fs::copy(&wal_fixture, &copy_wal).unwrap();
        {
            let mut w = LineageWalWriter::open_or_create(&copy_wal).unwrap();
            let mut extra = wal_res.records.last().unwrap().clone();
            extra.step += 1;
            w.append(extra).unwrap();
            w.sync().unwrap();
        }
        let after = read_wal(&copy_wal).unwrap();
        assert_eq!(after.records.len(), wal_res.records.len() + 1);
        assert_eq!(after.torn_tail_bytes, 0);

        // LIN-03 on legacy v1 fixture: flipping raw[2] ^= 0x01 in record 0 MUST fail closed
        // with CorruptInterior and open_or_create MUST NOT silently truncate it!
        let mut raw = std::fs::read(&wal_fixture).unwrap();
        raw[2] ^= 0x01;
        let corrupt_v1 = dir.join("corrupt_v1.epwal");
        std::fs::write(&corrupt_v1, &raw).unwrap();
        let err = read_wal(&corrupt_v1).unwrap_err();
        assert!(matches!(err, WalError::CorruptInterior { index: 0, .. }), "got {err:?}");
        assert!(matches!(
            LineageWalWriter::open_or_create(&corrupt_v1),
            Err(WalError::CorruptInterior { .. })
        ));
        assert_eq!(std::fs::metadata(&corrupt_v1).unwrap().len(), raw.len() as u64);

        // 2. Legacy blame bundle fixture loads cleanly with serde(default) store_root = None
        let bundle = load_blame_bundle(&bundle_fixture).unwrap();
        assert_eq!(bundle.run_id, "g4_spike_run");
        assert!(bundle.store_root.is_none());
        assert!(!bundle.docs.is_empty());

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn lin02_03_09_10_wal_v2_magic_header_crc_zero_frames_and_hash_v2() {
        let dir = temp_dir("wal_v2_security");
        let wpath = dir.join("v2.epwal");
        let make_rec = |step: u64, ckpt_step: Option<u64>, tok_per_sec: f64| StepLineageRecord {
            step,
            micro_batch: 0,
            doc_ids: vec![step, step + 1],
            doc_token_counts: vec![64, 64],
            batch_blake3: [step as u8; 32],
            loss: 2.0,
            grad_norm: 1.0,
            lr: 1e-4,
            tok_per_sec,
            ckpt_step,
            view_hash: [3u8; 32],
            prev_hash: GENESIS_HASH,
            record_hash: GENESIS_HASH,
        };

        // LIN-10: compute_hash_v2 covers doc_token_counts, tok_per_sec, ckpt_step, and length-prefixed doc_ids
        let r_base = make_rec(1, None, 1000.0);
        let h_base = r_base.compute_hash_v2();
        let mut r_ckpt_zero = r_base.clone();
        r_ckpt_zero.ckpt_step = Some(0);
        assert_ne!(r_ckpt_zero.compute_hash_v2(), h_base);
        let mut r_tps = r_base.clone();
        r_tps.tok_per_sec = 2000.0;
        assert_ne!(r_tps.compute_hash_v2(), h_base);
        let mut r_tok_cnt = r_base.clone();
        r_tok_cnt.doc_token_counts = vec![63, 65];
        assert_ne!(r_tok_cnt.compute_hash_v2(), h_base);

        // Write v2 WAL and confirm EPWALv2\0 magic header
        {
            let mut w = LineageWalWriter::open_or_create(&wpath).unwrap();
            w.append(make_rec(0, Some(0), 1000.0)).unwrap();
            w.append(make_rec(1, None, 1100.0)).unwrap();
            w.sync().unwrap();
        }
        let orig = std::fs::read(&wpath).unwrap();
        assert!(orig.starts_with(WAL_V2_MAGIC));

        // LIN-02: all-zero tail at EOF -> recoverable torn_tail_bytes
        let ztail = dir.join("zero_tail.epwal");
        let mut with_zeros = orig.clone();
        with_zeros.extend_from_slice(&[0u8; 24]);
        std::fs::write(&ztail, &with_zeros).unwrap();
        let zr = read_wal(&ztail).unwrap();
        assert_eq!(zr.records.len(), 2);
        assert_eq!(zr.torn_tail_bytes, 24);

        // LIN-02: zero-length frame followed by non-zero byte -> CorruptInterior
        let zbad = dir.join("zero_nonzero.epwal");
        let mut bad_zero = orig.clone();
        bad_zero.extend_from_slice(&[0, 0, 0, 0, 0, 0, 0, 0, 0x42]);
        std::fs::write(&zbad, &bad_zero).unwrap();
        assert!(matches!(
            read_wal(&zbad),
            Err(WalError::CorruptInterior { index: 2, .. })
        ));

        // LIN-03: corrupt v2 frame_len byte in record 0 -> header CRC mismatch -> CorruptInterior immediately!
        let hdr_bad = dir.join("hdr_crc_bad.epwal");
        let mut flipped_hdr = orig.clone();
        flipped_hdr[10] ^= 0x01; // byte 2 of record 0's frame_len (after 8B magic)
        std::fs::write(&hdr_bad, &flipped_hdr).unwrap();
        assert!(matches!(
            read_wal(&hdr_bad),
            Err(WalError::CorruptInterior { index: 0, .. })
        ));

        // LIN-10: v2 WAL MUST reject v1 hash downgrade even with valid framing CRCs!
        let downgrade_path = dir.join("v2_downgrade.epwal");
        let mut rec_v1 = make_rec(0, Some(0), 1000.0);
        rec_v1.prev_hash = GENESIS_HASH;
        rec_v1.record_hash = rec_v1.compute_hash(); // v1 hash instead of v2!
        let mut payload = Vec::new();
        ciborium::into_writer(&rec_v1, &mut payload).unwrap();
        let len_bytes = (payload.len() as u32).to_le_bytes();
        let hdr_crc = epochfork_core::crc32c(0, &len_bytes);
        let pay_crc = epochfork_core::crc32c(0, &payload);
        let mut crafted = Vec::new();
        crafted.extend_from_slice(WAL_V2_MAGIC);
        crafted.extend_from_slice(&len_bytes);
        crafted.extend_from_slice(&hdr_crc.to_le_bytes());
        crafted.extend_from_slice(&payload);
        crafted.extend_from_slice(&pay_crc.to_le_bytes());
        std::fs::write(&downgrade_path, &crafted).unwrap();
        assert!(matches!(
            read_wal(&downgrade_path),
            Err(WalError::CorruptInterior { index: 0, .. })
        ));

        // Genuine torn v2 frame at EOF (valid header CRC, truncated payload) recovers cleanly!
        let torn_v2 = dir.join("torn_v2.epwal");
        let truncated = &orig[..orig.len() - 20];
        std::fs::write(&torn_v2, truncated).unwrap();
        let tr = read_wal(&torn_v2).unwrap();
        assert_eq!(tr.records.len(), 1);
        assert!(tr.torn_tail_bytes > 0);

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn lin01_13_cli07_bisect_true_skip_endpoint_accuracy_and_lightweight_steps() {
        let dir = temp_dir("bisect_edge_cases");
        let ckpt_root = dir.join("ckpts");
        let mut ckptr = AsyncCheckpointer::open(CkptConfig::new(&ckpt_root, "r1", "main")).unwrap();
        let mut wal = LineageWalWriter::open_or_create(wal_path(&ckpt_root, "r1", "main")).unwrap();

        for step in [0u64, 10, 20, 30, 40] {
            wal.append(StepLineageRecord {
                step,
                micro_batch: 0,
                doc_ids: vec![step + 100],
                doc_token_counts: vec![32],
                batch_blake3: [step as u8; 32],
                loss: 1.0,
                grad_norm: 1.0,
                lr: 1e-4,
                tok_per_sec: 1000.0,
                ckpt_step: Some(step),
                view_hash: [1u8; 32],
                prev_hash: GENESIS_HASH,
                record_hash: GENESIS_HASH,
            })
            .unwrap();
            ckptr
                .save_async(
                    step,
                    vec![TensorInput {
                        name: "w".into(),
                        shape: vec![4],
                        dtype: TensorDtype::U8,
                        source: TensorSource::Host(vec![step as u8; 4]),
                    }],
                    None,
                    None,
                    format!("{{\"step\":{step}}}"),
                    true,
                )
                .unwrap();
        }
        wal.sync().unwrap();
        ckptr.flush().unwrap();
        drop(ckptr);

        // LIN-01: Step 20 returns Skip, true first bad is step 10 (BEFORE skipped midpoint!).
        // Must NEVER advance `lo` past skipped midpoint — must pinpoint last_good=0, first_bad=10!
        let rep1 = bisect_checkpoint_steps(&ckpt_root, "r1", "main", 0, 40, |step, m| {
            assert_eq!(m.step, step);
            Ok(match step {
                20 => BisectVerdict::Skip,
                s if s >= 10 => BisectVerdict::Bad,
                _ => BisectVerdict::Good,
            })
        })
        .unwrap();
        assert_eq!(rep1.last_good_step, 0);
        assert_eq!(rep1.first_bad_step, 10);
        assert_eq!(rep1.suspect_doc_ids, vec![110]);

        // LIN-01: Step 20 returns Skip, true first bad is step 30 (AFTER skipped midpoint).
        let rep2 = bisect_checkpoint_steps(&ckpt_root, "r1", "main", 0, 40, |step, _| {
            Ok(match step {
                20 => BisectVerdict::Skip,
                s if s >= 30 => BisectVerdict::Bad,
                _ => BisectVerdict::Good,
            })
        })
        .unwrap();
        assert_eq!(rep2.last_good_step, 10);
        assert_eq!(rep2.first_bad_step, 30);

        // LIN-13: window[0] > good_step and window[0] is ALREADY Bad!
        // Range [5, 45] has window [10, 20, 30, 40]; window[0]=10 is Bad -> (5, 10]!
        let rep3 = bisect_checkpoint_steps(&ckpt_root, "r1", "main", 5, 45, |step, _| {
            Ok(if step >= 10 {
                BisectVerdict::Bad
            } else {
                BisectVerdict::Good
            })
        })
        .unwrap();
        assert_eq!(rep3.last_good_step, 5);
        assert_eq!(rep3.first_bad_step, 10);

        // LIN-13: window[last] < bad_step and window[last] is STILL Good!
        // Range [5, 45] with all committed checkpoints Good -> (40, 45]!
        let rep4 = bisect_checkpoint_steps(&ckpt_root, "r1", "main", 5, 45, |_step, _| {
            Ok(BisectVerdict::Good)
        })
        .unwrap();
        assert_eq!(rep4.last_good_step, 40);
        assert_eq!(rep4.first_bad_step, 45);

        // LIN-13: empty window -> InvalidBisect
        let err_empty = bisect_checkpoint_steps(&ckpt_root, "r1", "main", 1, 9, |_, _| {
            Ok(BisectVerdict::Good)
        })
        .unwrap_err();
        assert!(matches!(err_empty, OpsError::InvalidBisect { .. }));

        // CLI-07: Remove .epckpt data blobs and prove `bisect_checkpoint_steps` still runs without restoring tensors!
        let steps_dir = epochfork_ckpt::branch_dir(&ckpt_root, "r1", "main").join("steps");
        for step in [0u64, 10, 20, 30, 40] {
            std::fs::remove_file(steps_dir.join(format!("step_{step:08}.epckpt"))).unwrap();
        }
        let rep5 = bisect_checkpoint_steps(&ckpt_root, "r1", "main", 0, 40, |step, _| {
            Ok(if step >= 30 {
                BisectVerdict::Bad
            } else {
                BisectVerdict::Good
            })
        })
        .unwrap();
        assert_eq!(rep5.last_good_step, 20);
        assert_eq!(rep5.first_bad_step, 30);

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn lin04_05_06_07_08_12_14_15_blame_ancestry_microbatches_branch_cursor_and_watchdog() {
        let dir = temp_dir("ops_comprehensive");
        let store_root = dir.join("store");
        let ckpt_root = dir.join("ckpts");

        // LIN-14: Watchdog normalizes window >= warmup and sanitizes non-finite sigma
        let mut wd_small_win = SpikeWatchdog::new(8, 12, f64::NAN);
        for s in 0..12u64 {
            assert!(wd_small_win.observe(s, 2.0, 1.0, &[s]).is_none());
        }
        // Step 12 MUST now fire because window was normalized to >= warmup (12) and NaN sigma -> 4.5!
        assert!(wd_small_win.observe(12, 10.0, 1.0, &[12]).is_some());

        let mut wd_inf_sigma = SpikeWatchdog::new(16, 4, f64::INFINITY);
        for s in 0..6u64 {
            assert!(wd_inf_sigma.observe(s, 2.0, 1.0, &[s]).is_none());
        }
        assert!(wd_inf_sigma.observe(6, 10.0, 1.0, &[6]).is_some());

        // Set up dataset store and main branch checkpoint at step 12 with non-zero cursor + intra_doc_offset
        let store = DatasetStore::open_or_create(&store_root).unwrap();
        let docs: Vec<(Vec<u32>, DocMeta)> = (0..30u32)
            .map(|i| {
                (
                    (0..32).map(|j| 100 + i * 50 + j).collect(),
                    DocMeta {
                        domain_id: (i % 3) as u16,
                        quality_score: 0.9,
                        source_hash: i as u64,
                    },
                )
            })
            .collect();
        store
            .ingest_tokens(
                "v1",
                &docs,
                &IngestOptions {
                    dedup_minhash: false,
                    ..Default::default()
                },
            )
            .unwrap();
        let vh = store.load_view_manifest("v1").unwrap().view_hash;

        let mut ckptr = AsyncCheckpointer::open(CkptConfig::new(&ckpt_root, "r1", "main")).unwrap();
        let mut cur = StreamCursor::initial(vh, 7);
        cur.epoch = 0;
        cur.doc_cursor = 10;
        cur.intra_doc_offset = 3;
        ckptr
            .save_async(
                12,
                vec![TensorInput {
                    name: "w".into(),
                    shape: vec![4],
                    dtype: TensorDtype::U8,
                    source: TensorSource::Host(vec![1, 2, 3, 4]),
                }],
                Some(cur.clone()),
                None,
                "{}".into(),
                true,
            )
            .unwrap();
        ckptr.flush().unwrap();
        drop(ckptr);

        // LIN-08: Reject path traversal, same-branch fork, and already-existing branch
        assert!(matches!(
            branch_run(&ckpt_root, &store_root, "../bad", "main", 12, "b1", "v1", &[], None, None),
            Err(OpsError::PathSafety(_))
        ));
        assert!(matches!(
            branch_run(&ckpt_root, &store_root, "r1", "main", 12, "main", "v1", &[], None, None),
            Err(OpsError::InvalidBranch(_))
        ));

        // LIN-12 (unchanged view): preserves BOTH doc_cursor=10 AND intra_doc_offset=3 verbatim!
        let spec_same = branch_run(
            &ckpt_root,
            &store_root,
            "r1",
            "main",
            12,
            "same_view_fork",
            "v1",
            &[],
            None,
            None,
        )
        .unwrap();
        let rc_same = spec_same.resume_cursor.unwrap();
        assert_eq!(rc_same.doc_cursor, 10);
        assert_eq!(rc_same.intra_doc_offset, 3);
        assert_eq!(rc_same.epoch, 0);

        // LIN-08: Re-creating already-existing branch fails closed with BranchAlreadyExists
        assert!(matches!(
            branch_run(
                &ckpt_root,
                &store_root,
                "r1",
                "main",
                12,
                "same_view_fork",
                "v1",
                &[],
                None,
                None,
            ),
            Err(OpsError::BranchAlreadyExists(_))
        ));

        // LIN-12 (changed view via drop_doc_ids): resets doc_cursor=0, intra_doc_offset=0, keeps epoch=0!
        let spec_clean = branch_run(
            &ckpt_root,
            &store_root,
            "r1",
            "main",
            12,
            "clean_fork",
            "v1",
            &[5],
            None,
            None,
        )
        .unwrap();
        let rc_clean = spec_clean.resume_cursor.unwrap();
        assert_eq!(rc_clean.doc_cursor, 0);
        assert_eq!(rc_clean.intra_doc_offset, 0);
        assert_eq!(rc_clean.epoch, 0);
        assert_eq!(rc_clean.view_hash, spec_clean.dataset_view_hash);

        // LIN-04 + LIN-05 + LIN-15: Write WAL on `clean_fork` (which has ZERO local checkpoints!)
        // including an earlier retried attempt + 3 micro-batches for step 14 (with NaN loss & high grad_norm).
        let mut child_wal =
            LineageWalWriter::open_or_create(wal_path(&ckpt_root, "r1", "clean_fork")).unwrap();
        // Earlier attempt that reached step 15 before crash/retry from step 13
        for (step, mb, dids, loss, gn) in [
            (13u64, 0u32, vec![1u64], 2.0f64, 1.0f64),
            (14, 0, vec![99], 2.1, 1.1), // stale attempt (doc 99 is out of bounds and must NOT be selected!)
            (15, 0, vec![2], 2.2, 1.2),
            // Retried segment starting at step 13 -> step 14 has 3 micro-batches
            (13, 0, vec![3], 2.0, 1.0),
            (14, 0, vec![4, 6], 2.5, 3.0),
            (14, 1, vec![6, 7], f64::NAN, 12.0),
            (14, 2, vec![8], 9.0, 55.0),
        ] {
            let n_dids = dids.len();
            child_wal
                .append(StepLineageRecord {
                    step,
                    micro_batch: mb,
                    doc_ids: dids,
                    doc_token_counts: vec![32; n_dids],
                    batch_blake3: [mb as u8; 32],
                    loss,
                    grad_norm: gn,
                    lr: 1e-4,
                    tok_per_sec: 1000.0,
                    ckpt_step: None,
                    view_hash: spec_clean.dataset_view_hash,
                    prev_hash: GENESIS_HASH,
                    record_hash: GENESIS_HASH,
                })
                .unwrap();
        }
        child_wal.sync().unwrap();

        // LIN-06 / CLI-06: export_blame_bundle on nonexistent store_root fails WITHOUT creating dirs!
        let missing_store = dir.join("must_not_be_created");
        let bpath = dir.join("child_spike.epbundle");
        assert!(export_blame_bundle(
            &ckpt_root,
            &missing_store,
            "r1",
            "clean_fork",
            14,
            &spec_clean.dataset_view_name,
            &bpath,
        )
        .is_err());
        assert!(!missing_store.exists(), "export_blame_bundle must not create missing store dirs");

        // Export blame bundle from `clean_fork` -> must walk ancestry to ("main", 12),
        // union doc_ids [4, 6, 7, 8] in order, report NaN loss & 55.0 grad_norm, and populate store_root!
        let bundle = export_blame_bundle(
            &ckpt_root,
            &store_root,
            "r1",
            "clean_fork",
            14,
            &spec_clean.dataset_view_name,
            &bpath,
        )
        .unwrap();
        assert_eq!(bundle.pre_ckpt_branch, "main");
        assert_eq!(bundle.pre_ckpt_step, 12);
        assert_eq!(
            bundle.docs.iter().map(|d| d.doc_id).collect::<Vec<_>>(),
            vec![4, 6, 7, 8]
        );
        assert!(bundle.logged_loss.is_nan());
        assert_eq!(bundle.logged_grad_norm, 55.0);
        assert_eq!(
            bundle.store_root.as_deref(),
            Some(store_root.to_string_lossy().as_ref())
        );

        let reloaded = load_blame_bundle(&bpath).unwrap();
        assert_eq!(reloaded.pre_ckpt_branch, "main");
        assert_eq!(reloaded.store_root, bundle.store_root);

        // LIN-07: Zstd bomb rejected by streaming decompressor limit with OpsError::Zstd
        let bomb_path = dir.join("bomb.epbundle");
        let bomb_comp = zstd::bulk::compress(&vec![0u8; 512 * 1024], 3).unwrap();
        std::fs::write(&bomb_path, &bomb_comp).unwrap();
        let err_bomb = ops::load_blame_bundle_with_limit(&bomb_path, 16 * 1024).unwrap_err();
        assert!(matches!(err_bomb, OpsError::Zstd(_)), "got {err_bomb:?}");

        // LIN-05: Cyclic HEAD.cbor ancestry terminates cleanly with NoPriorCheckpoint (no infinite loop!)
        let cyc_a = epochfork_ckpt::branch_dir(&ckpt_root, "r1", "cyc_a");
        let cyc_b = epochfork_ckpt::branch_dir(&ckpt_root, "r1", "cyc_b");
        std::fs::create_dir_all(cyc_a.join("steps")).unwrap();
        std::fs::create_dir_all(cyc_b.join("steps")).unwrap();
        let mut ha = Vec::new();
        ciborium::into_writer(
            &epochfork_ckpt::BranchHead {
                run_id: "r1".into(),
                branch: "cyc_a".into(),
                latest_step: 5,
                parent_branch: Some("cyc_b".into()),
                forked_from_step: Some(5),
            },
            &mut ha,
        )
        .unwrap();
        std::fs::write(cyc_a.join("HEAD.cbor"), &ha).unwrap();
        let mut hb = Vec::new();
        ciborium::into_writer(
            &epochfork_ckpt::BranchHead {
                run_id: "r1".into(),
                branch: "cyc_b".into(),
                latest_step: 5,
                parent_branch: Some("cyc_a".into()),
                forked_from_step: Some(5),
            },
            &mut hb,
        )
        .unwrap();
        std::fs::write(cyc_b.join("HEAD.cbor"), &hb).unwrap();
        let mut cyc_wal =
            LineageWalWriter::open_or_create(wal_path(&ckpt_root, "r1", "cyc_a")).unwrap();
        cyc_wal
            .append(StepLineageRecord {
                step: 6,
                micro_batch: 0,
                doc_ids: vec![0],
                doc_token_counts: vec![32],
                batch_blake3: [1u8; 32],
                loss: 3.0,
                grad_norm: 2.0,
                lr: 1e-4,
                tok_per_sec: 100.0,
                ckpt_step: None,
                view_hash: vh,
                prev_hash: GENESIS_HASH,
                record_hash: GENESIS_HASH,
            })
            .unwrap();
        cyc_wal.sync().unwrap();
        let err_cyc = export_blame_bundle(
            &ckpt_root,
            &store_root,
            "r1",
            "cyc_a",
            6,
            "v1",
            &dir.join("cyc.epbundle"),
        )
        .unwrap_err();
        assert!(matches!(err_cyc, OpsError::NoPriorCheckpoint(6)), "got {err_cyc:?}");

        // LIN-06: 0-doc shard skipping + out-of-bounds gid rejection in export_blame_bundle
        let zstore_dir = dir.join("zstore");
        let _zstore = DatasetStore::open_or_create(&zstore_dir).unwrap();
        let empty_tmp = zstore_dir.join("shards").join("tmp_e.epfk");
        let empty_merkle =
            epochfork_store::write_shard(&empty_tmp, &[], &epochfork_store::ShardWriteConfig::default())
                .unwrap();
        let empty_id = hex::encode(&empty_merkle[0..16]);
        std::fs::rename(
            &empty_tmp,
            zstore_dir.join("shards").join(format!("{empty_id}.epfk")),
        )
        .unwrap();

        let s1_tmp = zstore_dir.join("shards").join("tmp_s1.epfk");
        let s1_toks = [11u32, 12, 13];
        let s1_merkle = epochfork_store::write_shard(
            &s1_tmp,
            &[(
                &s1_toks[..],
                DocMeta {
                    domain_id: 2,
                    quality_score: 0.95,
                    source_hash: 77,
                },
            )],
            &epochfork_store::ShardWriteConfig::default(),
        )
        .unwrap();
        let s1_id = hex::encode(&s1_merkle[0..16]);
        std::fs::rename(
            &s1_tmp,
            zstore_dir.join("shards").join(format!("{s1_id}.epfk")),
        )
        .unwrap();

        let mut zm = epochfork_store::ViewManifest {
            name: "zview".into(),
            parent_hash: None,
            shards: vec![
                epochfork_store::ShardRef {
                    shard_id: empty_id.clone(),
                    merkle_root: empty_merkle,
                    doc_count: 0,
                    token_count: 0,
                },
                epochfork_store::ShardRef {
                    shard_id: s1_id,
                    merkle_root: s1_merkle,
                    doc_count: 1,
                    token_count: 3,
                },
                epochfork_store::ShardRef {
                    shard_id: empty_id,
                    merkle_root: empty_merkle,
                    doc_count: 0,
                    token_count: 0,
                },
            ],
            excluded_bitmap_bytes: Vec::new(),
            total_raw_docs: 1,
            active_doc_count: 1,
            min_quality: f32::NEG_INFINITY,
            domain_weights: std::collections::HashMap::new(),
            view_hash: [0u8; 32],
        };
        zm.view_hash = zm.compute_hash();
        let mut zm_bytes = Vec::new();
        ciborium::into_writer(&zm, &mut zm_bytes).unwrap();
        std::fs::write(zstore_dir.join("views").join("zview.cbor"), &zm_bytes).unwrap();

        let mut zwal = LineageWalWriter::open_or_create(wal_path(&ckpt_root, "r1", "main")).unwrap();
        zwal.append(StepLineageRecord {
            step: 20,
            micro_batch: 0,
            doc_ids: vec![0],
            doc_token_counts: vec![3],
            batch_blake3: [2u8; 32],
            loss: 5.0,
            grad_norm: 4.0,
            lr: 1e-4,
            tok_per_sec: 100.0,
            ckpt_step: None,
            view_hash: zm.view_hash,
            prev_hash: GENESIS_HASH,
            record_hash: GENESIS_HASH,
        })
        .unwrap();
        zwal.append(StepLineageRecord {
            step: 21,
            micro_batch: 0,
            doc_ids: vec![1], // out of bounds (total_docs = 1)!
            doc_token_counts: vec![3],
            batch_blake3: [3u8; 32],
            loss: 5.0,
            grad_norm: 4.0,
            lr: 1e-4,
            tok_per_sec: 100.0,
            ckpt_step: None,
            view_hash: zm.view_hash,
            prev_hash: GENESIS_HASH,
            record_hash: GENESIS_HASH,
        })
        .unwrap();
        zwal.sync().unwrap();

        let zb = export_blame_bundle(
            &ckpt_root,
            &zstore_dir,
            "r1",
            "main",
            20,
            "zview",
            &dir.join("zbundle.epbundle"),
        )
        .unwrap();
        assert_eq!(zb.docs.len(), 1);
        assert_eq!(zb.docs[0].tokens, vec![11, 12, 13]);

        let err_oob = export_blame_bundle(
            &ckpt_root,
            &zstore_dir,
            "r1",
            "main",
            21,
            "zview",
            &dir.join("zbundle_oob.epbundle"),
        )
        .unwrap_err();
        assert!(matches!(err_oob, OpsError::Store(_)), "got {err_oob:?}");

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn wave0d_wal_final_record_bitrot_fails_closed_and_same_step_retry_and_watchdog_recovery() {
        let dir = temp_dir("wave0d_lineage");
        let wpath = dir.join("bitrot.epwal");

        // 1. WAL v2 intact-length final-record bitrot MUST fail closed (NOT silently truncated, BUG-11)
        {
            let mut w = LineageWalWriter::open_or_create(&wpath).unwrap();
            w.append(StepLineageRecord {
                step: 0,
                micro_batch: 0,
                doc_ids: vec![1, 2],
                doc_token_counts: vec![16, 16],
                batch_blake3: [1u8; 32],
                loss: 2.0,
                grad_norm: 0.5,
                lr: 1e-4,
                tok_per_sec: 100.0,
                ckpt_step: None,
                view_hash: [0u8; 32],
                prev_hash: GENESIS_HASH,
                record_hash: GENESIS_HASH,
            })
            .unwrap();
            w.sync().unwrap();
        }
        let mut raw = std::fs::read(&wpath).unwrap();
        // Flip a bit in the final record's payload (before the 4-byte trailing CRC32C)
        let flip_idx = raw.len() - 6;
        raw[flip_idx] ^= 0x01;
        std::fs::write(&wpath, &raw).unwrap();
        assert!(matches!(
            read_wal(&wpath),
            Err(WalError::CorruptInterior { index: 0, .. })
        ));

        // 2. SpikeWatchdog detects spikes under clip_grad_norm_(1.0) AND recovers from regime shifts (BUG-18)
        let mut wd = SpikeWatchdog::new(16, 6, 4.0);
        for s in 0..8u64 {
            assert!(wd.observe(s, 2.0, 0.20, &[s]).is_none());
        }
        // Grad spike to 0.95 (below 1.0 clip!) must NOW be caught (previously unreachable due to 0.25 floor!)
        assert!(wd.observe(8, 2.0, 0.95, &[8]).is_some());
        // Sustained legitimate regime shift (e.g. new LR phase at loss=5.0) must eventually adapt instead of locking out forever
        let mut recovered = false;
        for s in 9..45u64 {
            if wd.observe(s, 5.0, 0.20, &[s]).is_none() {
                recovered = true;
                break;
            }
        }
        assert!(recovered, "SpikeWatchdog permanently locked out on legitimate regime shift");

        // 3. Same-step retry (step=5, mb=0 stale -> step=5, mb=0 fresh) isolates only fresh doc_ids (BUG-18)
        let store_root = dir.join("store");
        let ckpt_root = dir.join("ckpts");
        let store = DatasetStore::open_or_create(&store_root).unwrap();
        let docs: Vec<(Vec<u32>, DocMeta)> = (0..10u32)
            .map(|i| {
                (
                    vec![i + 1, i + 2, i + 3, i + 4],
                    DocMeta { domain_id: 0, quality_score: 1.0, source_hash: i as u64 },
                )
            })
            .collect();
        store.ingest_tokens("v1", &docs, &IngestOptions { dedup_minhash: false, ..Default::default() }).unwrap();
        let vh = store.load_view_manifest("v1").unwrap().view_hash;
        {
            let mut ckptr = AsyncCheckpointer::open(CkptConfig::new(&ckpt_root, "r1", "main")).unwrap();
            ckptr.save_async(
                4,
                vec![TensorInput { name: "w".into(), shape: vec![4], dtype: TensorDtype::U8, source: TensorSource::Host(vec![1; 4]) }],
                Some(StreamCursor::initial(vh, 1)),
                None,
                "{}".into(),
                true,
            ).unwrap();
            ckptr.flush().unwrap();
        }
        {
            let mut w = LineageWalWriter::open_or_create(wal_path(&ckpt_root, "r1", "main")).unwrap();
            for (dids, loss) in [(vec![9u64], 2.0), (vec![2u64], 9.0)] {
                w.append(StepLineageRecord {
                    step: 5,
                    micro_batch: 0,
                    doc_ids: dids,
                    doc_token_counts: vec![4],
                    batch_blake3: [3u8; 32],
                    loss,
                    grad_norm: 1.0,
                    lr: 1e-4,
                    tok_per_sec: 100.0,
                    ckpt_step: None,
                    view_hash: vh,
                    prev_hash: GENESIS_HASH,
                    record_hash: GENESIS_HASH,
                }).unwrap();
            }
            w.sync().unwrap();
        }
        let b = export_blame_bundle(&ckpt_root, &store_root, "r1", "main", 5, "v1", &dir.join("retry.epbundle")).unwrap();
        assert_eq!(b.docs.len(), 1);
        assert_eq!(b.docs[0].doc_id, 2, "stale same-step attempt doc 9 must not bleed into BlameBundle");

        // 4. Grandchild fork (main -> b1 -> b2 at step 4) + invalid override_lr rejection
        assert!(branch_run(&ckpt_root, &store_root, "r1", "main", 4, "bad_lr", "v1", &[], None, Some(-1e-4)).is_err());
        assert!(branch_run(&ckpt_root, &store_root, "r1", "main", 4, "bad_lr2", "v1", &[], None, Some(f64::NAN)).is_err());
        let b1 = branch_run(&ckpt_root, &store_root, "r1", "main", 4, "b1", "v1", &[1], None, None).unwrap();
        assert!(b1.cursor_rewound);
        let b2 = branch_run(&ckpt_root, &store_root, "r1", "b1", 4, "b2", &b1.dataset_view_name, &[2], None, None).unwrap();
        assert_eq!(b2.parent_branch, "b1");
        // Restoring step 4 directly from grandchild branch `b2` walks ancestry to `main`!
        let r_grand = epochfork_ckpt::restore_checkpoint(&ckpt_root, "r1", "b2", 4).unwrap();
        assert_eq!(r_grand.manifest.step, 4);

        let _ = std::fs::remove_dir_all(&dir);
    }
}
