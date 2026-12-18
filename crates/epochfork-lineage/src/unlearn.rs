//! Cryptographic compliance & surgical unlearning (`epochfork unlearn`).
//!
//! Given a set of tainted / opt-out / GDPR-deleted document IDs:
//! 1. Scans the branch's cryptographically verified WAL (supporting both Wave 0 single-file
//!    `run.epwal` and Wave 7 segmented `EPWALv2` in `wal_v2/`) to prove the exact earliest step
//!    that touched ANY tainted document ID, anchored by the WAL head BLAKE3 hash.
//! 2. Locates the latest committed checkpoint strictly `< earliest_tainted_step` (walking branch
//!    ancestry automatically).
//! 3. Forks a zero-copy clean branch and derived MVCC dataset view quarantining every tainted
//!    document ID so retraining resumes cleanly without re-ingesting tainted data.

use crate::ops::{branch_run, wal_path, BranchSpec, OpsError};
use crate::segmented_wal::SegmentedWalReader;
use crate::wal::{read_wal, WalError, GENESIS_HASH};
use epochfork_ckpt::{branch_dir, list_committed_steps_with_ancestry, CkptError};
use epochfork_core::debug::{check_failpoint, check_invariant, debug_config, record_event};
use epochfork_core::{validate_path_component, PathSafetyError};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeSet, HashSet};
use std::path::{Path, PathBuf};
use thiserror::Error;

/// Unified error type for Wave 7 lineage & surgical unlearning operations.
#[derive(Debug, Error)]
pub enum LineageError {
    #[error("time-travel op error: {0}")]
    Ops(#[from] OpsError),
    #[error("WAL error: {0}")]
    Wal(#[from] WalError),
    #[error("checkpoint error: {0}")]
    Ckpt(#[from] CkptError),
    #[error("unsafe path: {0}")]
    PathSafety(#[from] PathSafetyError),
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),
    #[error("no committed checkpoint exists strictly before earliest tainted step {0}")]
    NoCleanCheckpointBefore(u64),
    #[error("failpoint triggered: {0}")]
    Failpoint(String),
    #[error("invariant violation: {0}")]
    InvariantViolation(String),
}

/// Cryptographic audit plan produced by `plan_surgical_unlearn`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct UnlearnPlan {
    pub run_id: String,
    pub branch: String,
    pub tainted_doc_ids: Vec<u64>,
    pub earliest_tainted_step: Option<u64>,
    pub clean_rollback_step: Option<u64>,
    pub affected_docs_found: Vec<u64>,
    pub wal_head_blake3_hex: String,
}

/// Canonical subdirectory for a branch's segmented `EPWALv2` WAL (`branches/<branch>/wal_v2`).
pub fn segmented_wal_dir(ckpt_root: &Path, run_id: &str, branch: &str) -> PathBuf {
    branch_dir(ckpt_root, run_id, branch).join("wal_v2")
}

fn dir_has_v2_segments(dir: &Path) -> Result<bool, WalError> {
    if !dir.is_dir() {
        return Ok(false);
    }
    let reader = SegmentedWalReader::open(dir)?;
    Ok(!reader.segment_paths()?.is_empty())
}

struct WalScanOutcome {
    earliest_tainted_step: Option<u64>,
    affected_docs_found: Vec<u64>,
    wal_head_hash: [u8; 32],
}

fn scan_branch_wal_for_tainted_docs(
    ckpt_root: &Path,
    run_id: &str,
    branch: &str,
    tainted_sorted: &[u64],
) -> Result<WalScanOutcome, LineageError> {
    let bdir = branch_dir(ckpt_root, run_id, branch);
    let v2_subdir = bdir.join("wal_v2");
    let v1_file = wal_path(ckpt_root, run_id, branch);

    let mut earliest_step: Option<u64> = None;
    let mut found_docs = BTreeSet::new();
    let mut head_hash = GENESIS_HASH;
    let mut has_v2 = false;

    // 1. Prefer v2 segmented WAL (`wal_v2/` subdirectory, or segments directly in `branch_dir`).
    let v2_dir = if dir_has_v2_segments(&v2_subdir)? {
        Some(v2_subdir)
    } else if dir_has_v2_segments(&bdir)? {
        Some(bdir)
    } else {
        None
    };

    if let Some(seg_dir) = v2_dir {
        has_v2 = true;
        let reader = SegmentedWalReader::open(&seg_dir)?;
        let summary = reader.verify_all_segments()?;
        head_hash = summary.head_hash;
        if let Some((step, docs)) = reader.find_earliest_step_for_docs(tainted_sorted)? {
            earliest_step = Some(step);
            found_docs.extend(docs);
        }
    }

    // 2. Also scan legacy v1 `run.epwal` if present (supports Wave 0 runs and upgraded branches).
    if v1_file.exists() {
        let wal_res = read_wal(&v1_file)?;
        if !has_v2 {
            head_hash = wal_res.head_hash;
        }
        if !tainted_sorted.is_empty() {
            let target_set: HashSet<u64> = tainted_sorted.iter().copied().collect();
            for rec in &wal_res.records {
                for &doc_id in &rec.doc_ids {
                    if target_set.contains(&doc_id) {
                        found_docs.insert(doc_id);
                        earliest_step = Some(match earliest_step {
                            Some(prev) => prev.min(rec.step),
                            None => rec.step,
                        });
                    }
                }
            }
        }
    }

    Ok(WalScanOutcome {
        earliest_tainted_step: earliest_step,
        affected_docs_found: found_docs.into_iter().collect(),
        wal_head_hash: head_hash,
    })
}

/// Computes a cryptographically verified surgical unlearning plan for `tainted_doc_ids` on
/// `(run_id, branch)`.
///
/// Supports both Wave 0 single-file `run.epwal` and Wave 7 segmented `EPWALv2` WALs, and selects
/// the latest committed checkpoint (walking fork ancestry) strictly `< earliest_tainted_step`.
pub fn plan_surgical_unlearn(
    ckpt_root: &Path,
    run_id: &str,
    branch: &str,
    tainted_doc_ids: &[u64],
) -> Result<UnlearnPlan, LineageError> {
    validate_path_component("run_id", run_id)?;
    validate_path_component("branch", branch)?;

    let unique_tainted: Vec<u64> = tainted_doc_ids
        .iter()
        .copied()
        .collect::<BTreeSet<u64>>()
        .into_iter()
        .collect();

    let scan = scan_branch_wal_for_tainted_docs(ckpt_root, run_id, branch, &unique_tainted)?;
    let committed_steps = list_committed_steps_with_ancestry(ckpt_root, run_id, branch)?;

    let clean_rollback_step = match scan.earliest_tainted_step {
        Some(tainted_step) => committed_steps
            .iter()
            .copied()
            .filter(|&s| s < tainted_step)
            .max(),
        None => committed_steps.iter().copied().max(),
    };

    if let (Some(tainted_step), Some(clean_step)) = (scan.earliest_tainted_step, clean_rollback_step)
    {
        check_invariant(
            "lineage_v2",
            clean_step < tainted_step,
            "clean_rollback_step must be strictly less than earliest_tainted_step",
        )
        .map_err(LineageError::InvariantViolation)?;
    }

    let wal_head_blake3_hex = hex::encode(scan.wal_head_hash);

    let detail = if debug_config().traces_subsystem("lineage_v2") {
        format!(
            "run={run_id} branch={branch} tainted={} found={} earliest={:?} rollback={:?} wal_head={wal_head_blake3_hex}",
            unique_tainted.len(),
            scan.affected_docs_found.len(),
            scan.earliest_tainted_step,
            clean_rollback_step
        )
    } else {
        format!(
            "run={run_id} branch={branch} earliest={:?} rollback={:?}",
            scan.earliest_tainted_step, clean_rollback_step
        )
    };
    record_event("lineage_v2", "unlearn.plan", detail, true);

    Ok(UnlearnPlan {
        run_id: run_id.to_string(),
        branch: branch.to_string(),
        tainted_doc_ids: unique_tainted,
        earliest_tainted_step: scan.earliest_tainted_step,
        clean_rollback_step,
        affected_docs_found: scan.affected_docs_found,
        wal_head_blake3_hex,
    })
}

/// Executes surgical unlearning by computing the cryptographic `UnlearnPlan` and forking a
/// zero-copy clean MVCC view + branch at `clean_rollback_step` via `crate::ops::branch_run`.
///
/// Checks failpoint `"lineage_v2.unlearn.before_branch"` immediately prior to creating the new
/// branch so operators and tests can verify atomic rollback safety.
#[allow(clippy::too_many_arguments)]
pub fn execute_surgical_unlearn(
    ckpt_root: &Path,
    store_root: &Path,
    run_id: &str,
    from_branch: &str,
    new_branch: &str,
    parent_view: &str,
    tainted_doc_ids: &[u64],
) -> Result<(UnlearnPlan, BranchSpec), LineageError> {
    validate_path_component("new_branch", new_branch)?;

    let plan = plan_surgical_unlearn(ckpt_root, run_id, from_branch, tainted_doc_ids)?;

    let rollback_step = match plan.clean_rollback_step {
        Some(step) => step,
        None => {
            return Err(match plan.earliest_tainted_step {
                Some(tainted_step) => LineageError::NoCleanCheckpointBefore(tainted_step),
                None => LineageError::Ops(OpsError::NoPriorCheckpoint(0)),
            });
        }
    };

    if let Some(tainted_step) = plan.earliest_tainted_step {
        check_invariant(
            "lineage_v2",
            rollback_step < tainted_step,
            "execute_surgical_unlearn rollback_step must be strictly < earliest_tainted_step",
        )
        .map_err(LineageError::InvariantViolation)?;
    }

    check_failpoint("lineage_v2.unlearn.before_branch").map_err(LineageError::Failpoint)?;

    let spec = branch_run(
        ckpt_root,
        store_root,
        run_id,
        from_branch,
        rollback_step,
        new_branch,
        parent_view,
        &plan.tainted_doc_ids,
        None,
        None,
    )?;

    record_event(
        "lineage_v2",
        "unlearn.execute",
        format!(
            "forked clean branch '{new_branch}' from '{from_branch}'@{rollback_step} quarantining {} doc(s)",
            plan.tainted_doc_ids.len()
        ),
        true,
    );

    Ok((plan, spec))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::segmented_wal::{SegmentedWalConfig, SegmentedWalWriter};
    use crate::wal::{LineageWalWriter, StepLineageRecord};
    use epochfork_ckpt::{AsyncCheckpointer, CkptConfig, TensorDtype, TensorInput, TensorSource};
    use epochfork_core::debug::{clear_failpoint, register_failpoint, FailpointAction};
    use epochfork_core::StreamCursor;
    use epochfork_store::{DatasetStore, DocMeta, IngestOptions};
    use std::fs;
    use std::sync::atomic::{AtomicU64, Ordering};

    static TEST_COUNTER: AtomicU64 = AtomicU64::new(0);

    fn temp_dir(name: &str) -> PathBuf {
        let id = TEST_COUNTER.fetch_add(1, Ordering::Relaxed);
        let p = std::env::temp_dir().join(format!(
            "epochfork_unlearn_test_{}_{}_{}",
            name,
            std::process::id(),
            id
        ));
        let _ = fs::remove_dir_all(&p);
        fs::create_dir_all(&p).unwrap();
        p
    }

    fn setup_store(store_root: &Path, view_name: &str, num_docs: u32) -> (DatasetStore, [u8; 32]) {
        let store = DatasetStore::open_or_create(store_root).unwrap();
        let docs: Vec<(Vec<u32>, DocMeta)> = (0..num_docs)
            .map(|i| {
                (
                    (0..32).map(|j| 10 + i * 50 + j).collect(),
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
                view_name,
                &docs,
                &IngestOptions {
                    dedup_minhash: false,
                    ..Default::default()
                },
            )
            .unwrap();
        let vh = store.load_view_manifest(view_name).unwrap().view_hash;
        (store, vh)
    }

    fn save_dummy_ckpts(ckpt_root: &Path, run_id: &str, branch: &str, vh: [u8; 32], steps: &[u64]) {
        let mut ckptr = AsyncCheckpointer::open(CkptConfig::new(ckpt_root, run_id, branch)).unwrap();
        for &step in steps {
            let mut cur = StreamCursor::initial(vh, 7);
            cur.doc_cursor = step;
            ckptr
                .save_async(
                    step,
                    vec![TensorInput {
                        name: "w".into(),
                        shape: vec![4],
                        dtype: TensorDtype::U8,
                        source: TensorSource::Host(vec![step as u8; 4]),
                    }],
                    Some(cur),
                    None,
                    format!("{{\"step\":{step}}}"),
                    true,
                )
                .unwrap();
        }
        ckptr.flush().unwrap();
    }

    fn make_record(step: u64, doc_ids: Vec<u64>, view_hash: [u8; 32]) -> StepLineageRecord {
        let n = doc_ids.len();
        StepLineageRecord {
            step,
            micro_batch: 0,
            doc_ids,
            doc_token_counts: vec![32; n],
            batch_blake3: *blake3::hash(&step.to_le_bytes()).as_bytes(),
            loss: 2.0,
            grad_norm: 1.0,
            lr: 1e-4,
            tok_per_sec: 10_000.0,
            ckpt_step: None,
            view_hash,
            prev_hash: GENESIS_HASH,
            record_hash: GENESIS_HASH,
        }
    }

    #[test]
    fn surgical_unlearn_with_v1_wal_rolls_back_strictly_before_tainted_step() {
        let _unlearn_lock = crate::unlearn_failpoint_lock()
            .read()
            .unwrap_or_else(|e| e.into_inner());
        let dir = temp_dir("v1_unlearn");
        let store_root = dir.join("store");
        let ckpt_root = dir.join("ckpts");
        let (store, vh) = setup_store(&store_root, "train@v1", 50);

        // Checkpoints at steps 0, 5, 10, 15, 20.
        // Tainted doc 10 is touched at step 10 (EXACTLY on checkpoint 10!), doc 18 at step 18.
        // Clean rollback MUST be strictly < 10 -> step 5!
        save_dummy_ckpts(&ckpt_root, "r1", "main", vh, &[0, 5, 10, 15, 20]);

        let mut wal = LineageWalWriter::open_or_create(wal_path(&ckpt_root, "r1", "main")).unwrap();
        for step in 0..=20u64 {
            wal.append(make_record(step, vec![step, step + 25], vh))
                .unwrap();
        }
        wal.sync().unwrap();
        let expected_head = hex::encode(wal.head_hash());
        drop(wal);

        let (plan, spec) = execute_surgical_unlearn(
            &ckpt_root,
            &store_root,
            "r1",
            "main",
            "gdpr_clean_v1",
            "train@v1",
            &[18, 10, 10, 49],
        )
        .unwrap();

        assert_eq!(plan.tainted_doc_ids, vec![10, 18, 49]);
        assert_eq!(plan.earliest_tainted_step, Some(10));
        assert_eq!(plan.clean_rollback_step, Some(5));
        assert_eq!(plan.affected_docs_found, vec![10, 18]);
        assert_eq!(plan.wal_head_blake3_hex, expected_head);

        assert_eq!(spec.forked_from_step, 5);
        assert_eq!(spec.parent_branch, "main");
        assert_eq!(spec.quarantined_doc_ids, vec![10, 18, 49]);
        let clean_view = store.open_view(&spec.dataset_view_name).unwrap();
        assert_eq!(clean_view.active_doc_count(), 47);

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn surgical_unlearn_with_v2_segmented_wal_and_failpoint() {
        let _rot_lock = crate::rotate_failpoint_lock()
            .read()
            .unwrap_or_else(|e| e.into_inner());
        let _unlearn_lock = crate::unlearn_failpoint_lock()
            .write()
            .unwrap_or_else(|e| e.into_inner());
        struct ClearGuard;
        impl Drop for ClearGuard {
            fn drop(&mut self) {
                clear_failpoint("lineage_v2.unlearn.before_branch");
            }
        }
        let _guard = ClearGuard;

        let dir = temp_dir("v2_unlearn");
        let store_root = dir.join("store");
        let ckpt_root = dir.join("ckpts");
        let (store, vh) = setup_store(&store_root, "train@v1", 60);

        save_dummy_ckpts(&ckpt_root, "r2", "main", vh, &[0, 4, 8, 12, 16, 20]);

        let seg_dir = segmented_wal_dir(&ckpt_root, "r2", "main");
        let cfg = SegmentedWalConfig {
            segment_max_bytes: 700,
            index_stride_records: 4,
            group_commit_max_batch: 6,
            group_commit_flush_ms: 10,
        };
        let mut sw = SegmentedWalWriter::open_or_create(&seg_dir, cfg).unwrap();
        let records: Vec<StepLineageRecord> = (0..=20u64)
            .map(|step| make_record(step, vec![step, step + 30], vh))
            .collect();
        sw.append_batch(records).unwrap();
        assert!(sw.segment_count() >= 2);
        let expected_head = hex::encode(sw.head_hash());
        drop(sw);

        // Failpoint must abort before creating new branch
        register_failpoint(
            "lineage_v2.unlearn.before_branch",
            FailpointAction::Error("halt_before_fork".into()),
        );
        let fp_err = execute_surgical_unlearn(
            &ckpt_root,
            &store_root,
            "r2",
            "main",
            "gdpr_clean_v2",
            "train@v1",
            &[13, 45],
        )
        .unwrap_err();
        clear_failpoint("lineage_v2.unlearn.before_branch");
        assert!(matches!(fp_err, LineageError::Failpoint(_)));
        assert!(!branch_dir(&ckpt_root, "r2", "gdpr_clean_v2").exists());

        // Clearing failpoint allows clean execution: doc 13 at step 13, doc 45 at step 15 -> rollback to step 12!
        let (plan, spec) = execute_surgical_unlearn(
            &ckpt_root,
            &store_root,
            "r2",
            "main",
            "gdpr_clean_v2",
            "train@v1",
            &[13, 45],
        )
        .unwrap();

        assert_eq!(plan.earliest_tainted_step, Some(13));
        assert_eq!(plan.clean_rollback_step, Some(12));
        assert_eq!(plan.affected_docs_found, vec![13, 45]);
        assert_eq!(plan.wal_head_blake3_hex, expected_head);
        assert_eq!(spec.forked_from_step, 12);
        assert_eq!(
            store
                .open_view(&spec.dataset_view_name)
                .unwrap()
                .active_doc_count(),
            58
        );

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn surgical_unlearn_step_zero_taint_fails_closed_and_untouched_docs_use_latest() {
        let _unlearn_lock = crate::unlearn_failpoint_lock()
            .read()
            .unwrap_or_else(|e| e.into_inner());
        let dir = temp_dir("edge_cases");
        let store_root = dir.join("store");
        let ckpt_root = dir.join("ckpts");
        let (store, vh) = setup_store(&store_root, "train@v1", 20);

        save_dummy_ckpts(&ckpt_root, "r3", "main", vh, &[0, 5]);
        let mut wal = LineageWalWriter::open_or_create(wal_path(&ckpt_root, "r3", "main")).unwrap();
        for step in 0..=5u64 {
            wal.append(make_record(step, vec![step], vh)).unwrap();
        }
        wal.sync().unwrap();
        drop(wal);

        // Doc 0 was trained at step 0 -> no checkpoint strictly < 0 -> NoCleanCheckpointBefore(0)!
        let plan0 = plan_surgical_unlearn(&ckpt_root, "r3", "main", &[0]).unwrap();
        assert_eq!(plan0.earliest_tainted_step, Some(0));
        assert_eq!(plan0.clean_rollback_step, None);
        let err = execute_surgical_unlearn(
            &ckpt_root,
            &store_root,
            "r3",
            "main",
            "cannot_fork",
            "train@v1",
            &[0],
        )
        .unwrap_err();
        assert!(matches!(err, LineageError::NoCleanCheckpointBefore(0)));

        // Doc 19 was never trained on -> rollback uses latest clean checkpoint (step 5) and quarantines doc 19!
        let (plan_clean, spec_clean) = execute_surgical_unlearn(
            &ckpt_root,
            &store_root,
            "r3",
            "main",
            "preventive_quarantine",
            "train@v1",
            &[19],
        )
        .unwrap();
        assert_eq!(plan_clean.earliest_tainted_step, None);
        assert!(plan_clean.affected_docs_found.is_empty());
        assert_eq!(plan_clean.clean_rollback_step, Some(5));
        assert_eq!(spec_clean.forked_from_step, 5);
        assert_eq!(
            store
                .open_view(&spec_clean.dataset_view_name)
                .unwrap()
                .active_doc_count(),
            19
        );

        let _ = fs::remove_dir_all(&dir);
    }
}
