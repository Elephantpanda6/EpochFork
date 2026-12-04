//! Git-style training time-travel operations:
//! - `branch_run`: Zero-copy training fork from `(branch, step)` with optional MVCC doc quarantine.
//! - `export_blame_bundle`: Self-contained forensic repro bundle for local RTX 4060 doc attribution.
//! - `bisect_checkpoints`: Binary search over O(1)-restorable delta checkpoints + suspect doc listing.

use crate::wal::{read_wal, WalError};
use epochfork_ckpt::{
    branch_dir, list_committed_steps, load_manifest, restore_checkpoint, BranchHead, CkptError,
    RestoredCheckpoint,
};
use epochfork_core::StreamCursor;
use epochfork_store::{DatasetStore, ShardError, ShardReader, StoreError};
use serde::{Deserialize, Serialize};
use std::collections::BTreeSet;
use std::fs::{self, File};
use std::io::Write;
use std::path::{Path, PathBuf};
use thiserror::Error;

#[derive(Debug, Error)]
pub enum OpsError {
    #[error("checkpoint error: {0}")]
    Ckpt(#[from] CkptError),
    #[error("store error: {0}")]
    Store(#[from] StoreError),
    #[error("shard error: {0}")]
    Shard(#[from] ShardError),
    #[error("WAL error: {0}")]
    Wal(#[from] WalError),
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),
    #[error("CBOR error: {0}")]
    Cbor(String),
    #[error("Zstd error: {0}")]
    Zstd(String),
    #[error("step {0} not found in run WAL")]
    StepNotInWal(u64),
    #[error("no committed checkpoint found at or before step {0}")]
    NoPriorCheckpoint(u64),
    #[error("invalid bisect range [{good}, {bad}]: {msg}")]
    InvalidBisect { good: u64, bad: u64, msg: String },
}

pub fn wal_path(ckpt_root: &Path, run_id: &str, branch: &str) -> PathBuf {
    branch_dir(ckpt_root, run_id, branch).join("run.epwal")
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BranchSpec {
    pub run_id: String,
    pub branch: String,
    pub parent_branch: String,
    pub forked_from_step: u64,
    pub dataset_view_name: String,
    pub dataset_view_hash: [u8; 32],
    pub quarantined_doc_ids: Vec<u64>,
    pub resume_cursor: Option<StreamCursor>,
    pub override_lr: Option<f64>,
}

/// Forks a training run at `(from_branch, from_step)` into `new_branch` with ZERO checkpoint
/// byte copies and ZERO `.epfk` shard byte copies (creates a derived MVCC view if docs are dropped).
#[allow(clippy::too_many_arguments)]
pub fn branch_run(
    ckpt_root: &Path,
    store_root: &Path,
    run_id: &str,
    from_branch: &str,
    from_step: u64,
    new_branch: &str,
    parent_view_name: &str,
    drop_doc_ids: &[u64],
    min_quality: Option<f32>,
    override_lr: Option<f64>,
) -> Result<BranchSpec, OpsError> {
    let parent_manifest = load_manifest(ckpt_root, run_id, from_branch, from_step)?;
    let store = DatasetStore::open_or_create(store_root)?;

    let (view_name, view_hash) = if !drop_doc_ids.is_empty() || min_quality.is_some() {
        let child_view_name = format!("{parent_view_name}__branch_{new_branch}");
        let child = store.create_derived_view(
            parent_view_name,
            &child_view_name,
            drop_doc_ids,
            min_quality,
        )?;
        (child.name, child.view_hash)
    } else {
        let vm = store.load_view_manifest(parent_view_name)?;
        (vm.name, vm.view_hash)
    };

    let resume_cursor = parent_manifest.cursor.map(|mut c| {
        c.view_hash = view_hash;
        // Because quarantining docs can shrink active doc count slightly, clamp doc_cursor cleanly.
        if let Ok(vm) = store.load_view_manifest(&view_name) {
            if c.doc_cursor >= vm.active_doc_count {
                c.doc_cursor = 0;
                c.intra_doc_offset = 0;
            } else {
                // Reset intra-window bin offset so the new clean window re-packs cleanly without quarantined docs
                c.intra_doc_offset = 0;
            }
        }
        c
    });

    let new_bdir = branch_dir(ckpt_root, run_id, new_branch);
    fs::create_dir_all(new_bdir.join("steps"))?;

    let spec = BranchSpec {
        run_id: run_id.to_string(),
        branch: new_branch.to_string(),
        parent_branch: from_branch.to_string(),
        forked_from_step: from_step,
        dataset_view_name: view_name,
        dataset_view_hash: view_hash,
        quarantined_doc_ids: drop_doc_ids.to_vec(),
        resume_cursor,
        override_lr,
    };

    let mut spec_bytes = Vec::new();
    ciborium::into_writer(&spec, &mut spec_bytes).map_err(|e| OpsError::Cbor(e.to_string()))?;
    fs::write(new_bdir.join("BRANCH.cbor"), &spec_bytes)?;

    let head = BranchHead {
        run_id: run_id.to_string(),
        branch: new_branch.to_string(),
        latest_step: from_step,
        parent_branch: Some(from_branch.to_string()),
        forked_from_step: Some(from_step),
    };
    let mut head_bytes = Vec::new();
    ciborium::into_writer(&head, &mut head_bytes).map_err(|e| OpsError::Cbor(e.to_string()))?;
    fs::write(new_bdir.join("HEAD.cbor"), &head_bytes)?;

    Ok(spec)
}

pub fn load_branch_spec(
    ckpt_root: &Path,
    run_id: &str,
    branch: &str,
) -> Result<BranchSpec, OpsError> {
    let path = branch_dir(ckpt_root, run_id, branch).join("BRANCH.cbor");
    let bytes = fs::read(&path)?;
    ciborium::from_reader(&bytes[..]).map_err(|e| OpsError::Cbor(e.to_string()))
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BlameDoc {
    pub doc_id: u64,
    pub tokens: Vec<u32>,
    pub domain_id: u16,
    pub quality_score: f32,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BlameBundle {
    pub run_id: String,
    pub branch: String,
    pub target_step: u64,
    pub pre_ckpt_branch: String,
    pub pre_ckpt_step: u64,
    pub ckpt_root: String,
    pub view_name: String,
    pub logged_loss: f64,
    pub logged_grad_norm: f64,
    pub logged_lr: f64,
    pub batch_blake3_hex: String,
    pub docs: Vec<BlameDoc>,
}

/// Exports a compact, self-contained forensic bundle for `target_step` containing the
/// nearest pre-spike checkpoint reference and the exact raw token sequences of every
/// document present in the offending micro-batch.
#[allow(clippy::too_many_arguments)]
pub fn export_blame_bundle(
    ckpt_root: &Path,
    store_root: &Path,
    run_id: &str,
    branch: &str,
    target_step: u64,
    view_name: &str,
    out_path: &Path,
) -> Result<BlameBundle, OpsError> {
    let wal = read_wal(&wal_path(ckpt_root, run_id, branch))?;
    let target_rec = wal
        .records
        .iter()
        .find(|r| r.step == target_step)
        .ok_or(OpsError::StepNotInWal(target_step))?;

    let steps = list_committed_steps(ckpt_root, run_id, branch)?;
    // Prefer strictly prior checkpoint (< target_step), else <= target_step
    let pre_step = steps
        .iter()
        .copied()
        .filter(|&s| s < target_step)
        .max()
        .or_else(|| steps.iter().copied().filter(|&s| s <= target_step).max())
        .ok_or(OpsError::NoPriorCheckpoint(target_step))?;

    let store = DatasetStore::open_or_create(store_root)?;
    let manifest = store.load_view_manifest(view_name)?;
    let mut shard_readers = Vec::with_capacity(manifest.shards.len());
    let mut shard_prefixes = Vec::with_capacity(manifest.shards.len());
    let mut prefix = 0u64;
    for sref in &manifest.shards {
        let sp = store_root.join("shards").join(format!("{}.epfk", sref.shard_id));
        shard_readers.push(ShardReader::open(&sp)?);
        shard_prefixes.push(prefix);
        prefix += sref.doc_count;
    }

    let mut unique_ids = BTreeSet::new();
    let mut docs = Vec::new();
    for &gid in &target_rec.doc_ids {
        if !unique_ids.insert(gid) {
            continue;
        }
        let s_idx = match shard_prefixes.binary_search(&gid) {
            Ok(i) => i,
            Err(i) => i - 1,
        };
        let local_id = gid - shard_prefixes[s_idx];
        let reader = &shard_readers[s_idx];
        let tokens = reader.read_doc_tokens(local_id)?;
        let meta = reader.doc_meta(local_id)?;
        docs.push(BlameDoc {
            doc_id: gid,
            tokens,
            domain_id: meta.domain_id,
            quality_score: meta.quality_score,
        });
    }

    let bundle = BlameBundle {
        run_id: run_id.to_string(),
        branch: branch.to_string(),
        target_step,
        pre_ckpt_branch: branch.to_string(),
        pre_ckpt_step: pre_step,
        ckpt_root: ckpt_root.to_string_lossy().to_string(),
        view_name: view_name.to_string(),
        logged_loss: target_rec.loss,
        logged_grad_norm: target_rec.grad_norm,
        logged_lr: target_rec.lr,
        batch_blake3_hex: hex::encode(target_rec.batch_blake3),
        docs,
    };

    let mut raw = Vec::new();
    ciborium::into_writer(&bundle, &mut raw).map_err(|e| OpsError::Cbor(e.to_string()))?;
    let comp = zstd::bulk::compress(&raw, 3).map_err(|e| OpsError::Zstd(e.to_string()))?;
    if let Some(p) = out_path.parent() {
        fs::create_dir_all(p)?;
    }
    let mut f = File::create(out_path)?;
    f.write_all(&comp)?;
    f.sync_all()?;
    Ok(bundle)
}

pub fn load_blame_bundle(path: &Path) -> Result<BlameBundle, OpsError> {
    let comp = fs::read(path)?;
    let raw = zstd::stream::decode_all(&comp[..]).map_err(|e| OpsError::Zstd(e.to_string()))?;
    ciborium::from_reader(&raw[..]).map_err(|e| OpsError::Cbor(e.to_string()))
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BisectVerdict {
    Good,
    Bad,
    Skip,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BisectReport {
    pub last_good_step: u64,
    pub first_bad_step: u64,
    pub tested_steps: Vec<(u64, String)>,
    pub suspect_doc_ids: Vec<u64>,
}

/// Binary searches committed checkpoints in `[good_step, bad_step]`, reconstructing
/// each midpoint checkpoint in O(1) hops and collecting all suspect `doc_id`s from
/// the lineage WAL inside `(last_good_step..=first_bad_step]`.
pub fn bisect_checkpoints<F>(
    ckpt_root: &Path,
    run_id: &str,
    branch: &str,
    good_step: u64,
    bad_step: u64,
    mut eval: F,
) -> Result<BisectReport, OpsError>
where
    F: FnMut(u64, &RestoredCheckpoint) -> Result<BisectVerdict, OpsError>,
{
    if good_step >= bad_step {
        return Err(OpsError::InvalidBisect {
            good: good_step,
            bad: bad_step,
            msg: "good_step must be < bad_step".into(),
        });
    }
    let all_steps = list_committed_steps(ckpt_root, run_id, branch)?;
    let window: Vec<u64> = all_steps
        .into_iter()
        .filter(|&s| s >= good_step && s <= bad_step)
        .collect();
    if window.len() < 2 {
        return Err(OpsError::InvalidBisect {
            good: good_step,
            bad: bad_step,
            msg: "need at least 2 committed checkpoints in range".into(),
        });
    }

    let mut lo = 0usize;
    let mut hi = window.len() - 1;
    let mut tested = Vec::new();

    while hi - lo > 1 {
        let mid = lo + (hi - lo) / 2;
        let step = window[mid];
        let ckpt = restore_checkpoint(ckpt_root, run_id, branch, step)?;
        match eval(step, &ckpt)? {
            BisectVerdict::Good => {
                tested.push((step, "good".into()));
                lo = mid;
            }
            BisectVerdict::Bad => {
                tested.push((step, "bad".into()));
                hi = mid;
            }
            BisectVerdict::Skip => {
                tested.push((step, "skip".into()));
                // Narrow conservatively by removing skipped midpoint
                if mid + 1 < hi {
                    lo = mid;
                } else {
                    break;
                }
            }
        }
    }

    let last_good = window[lo];
    let first_bad = window[hi];

    // Pull every document ingested in (last_good..=first_bad] from the run WAL
    let wal = read_wal(&wal_path(ckpt_root, run_id, branch))?;
    let mut suspect_set = BTreeSet::new();
    for rec in wal.records {
        if rec.step > last_good && rec.step <= first_bad {
            for gid in rec.doc_ids {
                suspect_set.insert(gid);
            }
        }
    }

    Ok(BisectReport {
        last_good_step: last_good,
        first_bad_step: first_bad,
        tested_steps: tested,
        suspect_doc_ids: suspect_set.into_iter().collect(),
    })
}
