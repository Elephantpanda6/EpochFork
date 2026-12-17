//! Git-style training time-travel operations:
//! - `branch_run`: Zero-copy training fork from `(branch, step)` with optional MVCC doc quarantine.
//! - `export_blame_bundle`: Self-contained forensic repro bundle for local RTX 4060 doc attribution.
//! - `bisect_checkpoints`: Binary search over O(1)-restorable delta checkpoints + suspect doc listing.

use crate::wal::{read_wal, StepLineageRecord, WalError};
use epochfork_ckpt::{
    branch_dir, list_committed_steps, list_committed_steps_with_ancestry,
    load_manifest_with_ancestry, restore_checkpoint, BranchHead, CheckpointManifest, CkptError,
    RestoredCheckpoint,
};
use epochfork_core::{
    atomic_write_bytes, validate_path_component, validate_shard_id, validate_view_name,
    PathSafetyError, StreamCursor,
};
use epochfork_store::{DatasetStore, ShardError, ShardReader, StoreError};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeSet, HashSet};
use std::fs::{self, File};
use std::io::{Cursor, Read, Write};
use std::path::{Path, PathBuf};
use thiserror::Error;

pub const MAX_BLAME_BUNDLE_BYTES: u64 = 256 * 1024 * 1024;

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
    #[error("bisect evaluation failed at step {step}: {reason}")]
    EvalFailed { step: u64, reason: String },
    #[error("branch '{0}' already exists")]
    BranchAlreadyExists(String),
    #[error("invalid branch argument: {0}")]
    InvalidBranch(String),
    #[error("unsafe path: {0}")]
    PathSafety(#[from] PathSafetyError),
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
    /// True when changing the dataset view required rewinding `(doc_cursor, intra_doc_offset)` to `(0, 0)`.
    #[serde(default)]
    pub cursor_rewound: bool,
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
    validate_path_component("run_id", run_id)?;
    validate_path_component("from_branch", from_branch)?;
    validate_path_component("new_branch", new_branch)?;

    if new_branch == from_branch {
        return Err(OpsError::InvalidBranch(format!(
            "new_branch '{new_branch}' must differ from from_branch '{from_branch}'"
        )));
    }
    if let Some(lr) = override_lr {
        if !lr.is_finite() || lr <= 0.0 {
            return Err(OpsError::InvalidBranch(format!(
                "override_lr must be finite and > 0.0 (got {lr})"
            )));
        }
    }

    let new_bdir = branch_dir(ckpt_root, run_id, new_branch);
    if new_bdir.join("BRANCH.cbor").exists()
        || new_bdir.join("HEAD.cbor").exists()
        || new_bdir.join("steps").exists()
    {
        return Err(OpsError::BranchAlreadyExists(new_branch.to_string()));
    }

    let (_owner_branch, parent_manifest) =
        load_manifest_with_ancestry(ckpt_root, run_id, from_branch, from_step)?;
    let store = DatasetStore::open_existing(store_root)?;

    let target_vm = if !drop_doc_ids.is_empty() || min_quality.is_some() {
        // Scope derived view name by `(run_id, new_branch)` + short BLAKE3 suffix (capped <= 200B)
        // to prevent cross-run MVCC view clobbering and NAME_MAX overflow (BUG-18).
        let mut nh = blake3::Hasher::new();
        nh.update(run_id.as_bytes());
        nh.update(&[0]);
        nh.update(parent_view_name.as_bytes());
        nh.update(&[0]);
        nh.update(new_branch.as_bytes());
        let short_hex = hex::encode(&nh.finalize().as_bytes()[..6]);
        let pv_trunc: String = parent_view_name.chars().take(64).collect();
        let run_trunc: String = run_id.chars().take(40).collect();
        let br_trunc: String = new_branch.chars().take(48).collect();
        let child_view_name = format!("{pv_trunc}__{run_trunc}__b_{br_trunc}_{short_hex}");
        store.create_derived_view(
            parent_view_name,
            &child_view_name,
            drop_doc_ids,
            min_quality,
        )?
    } else {
        store.load_view_manifest(parent_view_name)?
    };
    let view_name = target_vm.name;
    let view_hash = target_vm.view_hash;
    let active_doc_count = target_vm.active_doc_count;

    // LIN-12: Preserve both `doc_cursor` and `intra_doc_offset` verbatim when the dataset view
    // is unchanged and in-bounds; when the view changed (`FeistelPermutation` keys on
    // `(view_hash, active_n)` and reshuffles `[0, active_n)`), reset `(doc_cursor, intra_doc_offset)`
    // to `(0, 0)` while recording `cursor_rewound = true` explicitly.
    let mut cursor_rewound = false;
    let resume_cursor = parent_manifest.cursor.map(|mut c| {
        let old_view_hash = c.view_hash;
        c.view_hash = view_hash;
        let unchanged_and_valid = view_hash == old_view_hash
            && (c.doc_cursor < active_doc_count
                || (c.doc_cursor == active_doc_count && c.intra_doc_offset == 0));
        if !unchanged_and_valid {
            c.doc_cursor = 0;
            c.intra_doc_offset = 0;
            cursor_rewound = true;
        }
        c
    });

    // Guard partial branch creation so an error before HEAD.cbor commits cleans up `new_bdir`.
    struct BranchDirGuard(PathBuf, bool);
    impl Drop for BranchDirGuard {
        fn drop(&mut self) {
            if self.1 {
                let _ = fs::remove_dir_all(&self.0);
            }
        }
    }
    fs::create_dir_all(new_bdir.join("steps"))?;
    let mut dir_guard = BranchDirGuard(new_bdir.clone(), true);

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
        cursor_rewound,
    };

    let mut spec_bytes = Vec::new();
    ciborium::into_writer(&spec, &mut spec_bytes).map_err(|e| OpsError::Cbor(e.to_string()))?;
    atomic_write_bytes(&new_bdir.join("BRANCH.cbor"), &spec_bytes)?;

    let head = BranchHead {
        run_id: run_id.to_string(),
        branch: new_branch.to_string(),
        latest_step: from_step,
        parent_branch: Some(from_branch.to_string()),
        forked_from_step: Some(from_step),
    };
    let mut head_bytes = Vec::new();
    ciborium::into_writer(&head, &mut head_bytes).map_err(|e| OpsError::Cbor(e.to_string()))?;
    atomic_write_bytes(&new_bdir.join("HEAD.cbor"), &head_bytes)?;
    dir_guard.1 = false;

    Ok(spec)
}

pub fn load_branch_spec(
    ckpt_root: &Path,
    run_id: &str,
    branch: &str,
) -> Result<BranchSpec, OpsError> {
    validate_path_component("run_id", run_id)?;
    validate_path_component("branch", branch)?;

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
    #[serde(default)]
    pub store_root: Option<String>,
    pub view_name: String,
    pub logged_loss: f64,
    pub logged_grad_norm: f64,
    pub logged_lr: f64,
    pub batch_blake3_hex: String,
    pub docs: Vec<BlameDoc>,
}

fn is_worse_metric(candidate: f64, current: f64) -> bool {
    if current.is_nan() {
        return false;
    }
    if candidate.is_nan() {
        return true;
    }
    if !current.is_finite() {
        return !candidate.is_finite() && candidate > current;
    }
    if !candidate.is_finite() {
        return true;
    }
    candidate > current
}

fn select_latest_step_records<'a>(
    records: &'a [StepLineageRecord],
    target_step: u64,
) -> Vec<&'a StepLineageRecord> {
    let Some(last_match) = records.iter().rposition(|r| r.step == target_step) else {
        return Vec::new();
    };

    // Walk backward to the start of the latest monotonic run segment containing `last_match`.
    let mut seg_start = last_match;
    while seg_start > 0 {
        let prev = &records[seg_start - 1];
        let cur = &records[seg_start];
        // BUG-18: `>=` ensures a same-step retry `(step=S, mb=0)` after crash at `(step=S, mb=0)`
        // breaks the segment and does not merge stale pre-crash doc_ids into the latest attempt.
        if prev.step > cur.step || (prev.step == cur.step && prev.micro_batch >= cur.micro_batch) {
            break;
        }
        seg_start -= 1;
    }

    records[seg_start..=last_match]
        .iter()
        .filter(|r| r.step == target_step)
        .collect()
}

fn load_parent_ancestry(
    ckpt_root: &Path,
    run_id: &str,
    branch: &str,
) -> Result<Option<(String, u64)>, OpsError> {
    let bdir = branch_dir(ckpt_root, run_id, branch);
    let spec_path = bdir.join("BRANCH.cbor");
    if spec_path.exists() {
        let spec = load_branch_spec(ckpt_root, run_id, branch)?;
        validate_path_component("parent_branch", &spec.parent_branch)?;
        return Ok(Some((spec.parent_branch, spec.forked_from_step)));
    }
    let head_path = bdir.join("HEAD.cbor");
    match fs::read(&head_path) {
        Ok(bytes) => {
            let head: BranchHead =
                ciborium::from_reader(&bytes[..]).map_err(|e| OpsError::Cbor(e.to_string()))?;
            if let (Some(pb), Some(fs_step)) = (head.parent_branch, head.forked_from_step) {
                validate_path_component("parent_branch", &pb)?;
                return Ok(Some((pb, fs_step)));
            }
            Ok(None)
        }
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(None),
        Err(e) => Err(OpsError::Io(e)),
    }
}

fn resolve_pre_checkpoint(
    ckpt_root: &Path,
    run_id: &str,
    branch: &str,
    target_step: u64,
) -> Result<(String, u64), OpsError> {
    let mut visited = HashSet::new();
    let mut cur_branch = branch.to_string();
    let mut max_allowed: Option<u64> = None;
    let mut best_lt: Option<(String, u64)> = None;
    let mut best_eq: Option<(String, u64)> = None;

    while visited.insert(cur_branch.clone()) {
        let steps = list_committed_steps(ckpt_root, run_id, &cur_branch)?;

        if let Some(s) = steps
            .iter()
            .copied()
            .filter(|&s| s < target_step && max_allowed.map_or(true, |cap| s <= cap))
            .max()
        {
            if best_lt.as_ref().map_or(true, |(_, prev)| s > *prev) {
                best_lt = Some((cur_branch.clone(), s));
            }
        }

        if best_eq.is_none() {
            if let Some(s) = steps
                .iter()
                .copied()
                .filter(|&s| s <= target_step && max_allowed.map_or(true, |cap| s <= cap))
                .max()
            {
                best_eq = Some((cur_branch.clone(), s));
            }
        }

        match load_parent_ancestry(ckpt_root, run_id, &cur_branch)? {
            Some((parent_branch, forked_from_step)) => {
                // If we already have a strictly prior checkpoint at or after the fork point on a
                // descendant branch, no ancestor checkpoint can be strictly closer.
                if let Some((_, best_step)) = &best_lt {
                    if *best_step >= forked_from_step {
                        break;
                    }
                }
                max_allowed = Some(match max_allowed {
                    Some(prev_cap) => prev_cap.min(forked_from_step),
                    None => forked_from_step,
                });
                cur_branch = parent_branch;
            }
            None => break,
        }
    }

    best_lt
        .or(best_eq)
        .ok_or(OpsError::NoPriorCheckpoint(target_step))
}

/// Exports a compact, self-contained forensic bundle for `target_step` containing the
/// nearest pre-spike checkpoint reference (walking fork ancestry if needed) and the exact
/// raw token sequences of every document present across all offending micro-batches.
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
    validate_path_component("run_id", run_id)?;
    validate_path_component("branch", branch)?;

    let wal = read_wal(&wal_path(ckpt_root, run_id, branch))?;
    let matching = select_latest_step_records(&wal.records, target_step);
    if matching.is_empty() {
        return Err(OpsError::StepNotInWal(target_step));
    }

    let (pre_ckpt_branch, pre_ckpt_step) =
        resolve_pre_checkpoint(ckpt_root, run_id, branch, target_step)?;

    let store = DatasetStore::open_existing(store_root)?;
    let manifest = store.load_view_manifest(view_name)?;
    // Verify WAL records match the requested dataset view_hash (when non-zero) so passing a
    // wrong `--view` fails closed instead of attributing unrelated documents (BUG-18).
    for &rec in &matching {
        if rec.view_hash != [0u8; 32] && rec.view_hash != manifest.view_hash {
            return Err(OpsError::Store(StoreError::IntegrityMismatch(format!(
                "WAL step {} view_hash ({}) does not match view '{}' ({})",
                rec.step,
                hex::encode(rec.view_hash),
                view_name,
                hex::encode(manifest.view_hash)
            ))));
        }
    }
    let mut shard_readers = Vec::with_capacity(manifest.shards.len());
    let mut shard_prefixes = Vec::with_capacity(manifest.shards.len());
    let mut prefix = 0u64;
    for sref in &manifest.shards {
        let valid_shard_id = validate_shard_id(&sref.shard_id)?;
        let sp = store
            .root()
            .join("shards")
            .join(format!("{valid_shard_id}.epfk"));
        let reader = ShardReader::open(&sp)?;
        if reader.merkle_root != sref.merkle_root {
            return Err(OpsError::Store(StoreError::IntegrityMismatch(format!(
                "shard '{}' merkle_root does not match view manifest",
                sref.shard_id
            ))));
        }
        if reader.doc_count() != sref.doc_count {
            return Err(OpsError::Store(StoreError::IntegrityMismatch(format!(
                "shard '{}' doc_count ({}) != manifest ({})",
                sref.shard_id,
                reader.doc_count(),
                sref.doc_count
            ))));
        }
        let next_prefix = prefix.checked_add(sref.doc_count).ok_or_else(|| {
            OpsError::Store(StoreError::IntegrityMismatch(
                "shard doc_count prefix sum overflow".into(),
            ))
        })?;
        shard_readers.push(reader);
        shard_prefixes.push(prefix);
        prefix = next_prefix;
    }

    // Aggregate all doc_ids across matching micro-batches preserving order without duplicates,
    // and compute worst (non-finite or max) loss and grad_norm.
    let mut seen_ids = HashSet::new();
    let mut docs = Vec::new();
    let mut worst_loss = matching[0].loss;
    let mut worst_grad_norm = matching[0].grad_norm;
    let mut primary_rec = matching[0];

    for &rec in &matching {
        let loss_worse = is_worse_metric(rec.loss, worst_loss);
        let grad_worse = is_worse_metric(rec.grad_norm, worst_grad_norm);
        if loss_worse {
            worst_loss = rec.loss;
            primary_rec = rec;
        }
        if grad_worse {
            worst_grad_norm = rec.grad_norm;
            if !loss_worse && !worst_loss.is_nan() && worst_loss.is_finite() {
                primary_rec = rec;
            }
        }
        for &gid in &rec.doc_ids {
            if !seen_ids.insert(gid) {
                continue;
            }
            if shard_prefixes.is_empty() || gid >= prefix {
                return Err(OpsError::Store(StoreError::InvalidArgument(format!(
                    "WAL doc_id {gid} out of bounds for view '{view_name}' (total_docs={prefix})"
                ))));
            }
            let s_idx = shard_prefixes
                .partition_point(|&p| p <= gid)
                .saturating_sub(1);
            let local_id = gid.checked_sub(shard_prefixes[s_idx]).ok_or_else(|| {
                OpsError::Store(StoreError::IntegrityMismatch(format!(
                    "doc_id {gid} precedes shard {s_idx} prefix {}",
                    shard_prefixes[s_idx]
                )))
            })?;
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
    }

    let bundle = BlameBundle {
        run_id: run_id.to_string(),
        branch: branch.to_string(),
        target_step,
        pre_ckpt_branch,
        pre_ckpt_step,
        ckpt_root: ckpt_root.to_string_lossy().to_string(),
        store_root: Some(store_root.to_string_lossy().into_owned()),
        view_name: view_name.to_string(),
        logged_loss: worst_loss,
        logged_grad_norm: worst_grad_norm,
        logged_lr: primary_rec.lr,
        batch_blake3_hex: hex::encode(primary_rec.batch_blake3),
        docs,
    };

    let mut raw = Vec::new();
    ciborium::into_writer(&bundle, &mut raw).map_err(|e| OpsError::Cbor(e.to_string()))?;
    if raw.len() as u64 > MAX_BLAME_BUNDLE_BYTES {
        return Err(OpsError::Zstd(format!(
            "blame bundle raw size ({} bytes) exceeds max limit ({MAX_BLAME_BUNDLE_BYTES} bytes)",
            raw.len()
        )));
    }
    let mut comp = Vec::new();
    {
        let mut enc =
            zstd::stream::Encoder::new(&mut comp, 3).map_err(|e| OpsError::Zstd(e.to_string()))?;
        enc.include_checksum(true)
            .map_err(|e| OpsError::Zstd(e.to_string()))?;
        enc.write_all(&raw).map_err(|e| OpsError::Zstd(e.to_string()))?;
        enc.finish().map_err(|e| OpsError::Zstd(e.to_string()))?;
    }
    atomic_write_bytes(out_path, &comp)?;
    Ok(bundle)
}

pub(crate) fn load_blame_bundle_with_limit(
    path: &Path,
    max_bytes: u64,
) -> Result<BlameBundle, OpsError> {
    let file = File::open(path)?;
    let comp_len = file.metadata()?.len();
    if comp_len > max_bytes {
        return Err(OpsError::Zstd(format!(
            "blame bundle compressed size ({comp_len} bytes) exceeds max limit ({max_bytes} bytes)"
        )));
    }
    let decoder = zstd::stream::Decoder::new(file).map_err(|e| OpsError::Zstd(e.to_string()))?;
    let limit = max_bytes.saturating_add(1);
    let mut raw = Vec::new();
    decoder
        .take(limit)
        .read_to_end(&mut raw)
        .map_err(|e| OpsError::Zstd(e.to_string()))?;
    if raw.len() as u64 > max_bytes {
        return Err(OpsError::Zstd(format!(
            "blame bundle decompressed size exceeds max limit ({max_bytes} bytes)"
        )));
    }
    let mut cursor = Cursor::new(&raw[..]);
    let bundle: BlameBundle =
        ciborium::from_reader(&mut cursor).map_err(|e| OpsError::Cbor(e.to_string()))?;
    if cursor.position() as usize != raw.len() {
        return Err(OpsError::Cbor(format!(
            "trailing bytes after CBOR blame bundle ({} of {} bytes consumed)",
            cursor.position(),
            raw.len()
        )));
    }
    validate_path_component("run_id", &bundle.run_id)?;
    validate_path_component("branch", &bundle.branch)?;
    validate_path_component("pre_ckpt_branch", &bundle.pre_ckpt_branch)?;
    validate_view_name(&bundle.view_name)?;
    Ok(bundle)
}

pub fn load_blame_bundle(path: &Path) -> Result<BlameBundle, OpsError> {
    load_blame_bundle_with_limit(path, MAX_BLAME_BUNDLE_BYTES)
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

fn bisect_engine<F>(
    ckpt_root: &Path,
    run_id: &str,
    branch: &str,
    good_step: u64,
    bad_step: u64,
    mut eval_step: F,
) -> Result<BisectReport, OpsError>
where
    F: FnMut(u64) -> Result<BisectVerdict, OpsError>,
{
    validate_path_component("run_id", run_id)?;
    validate_path_component("branch", branch)?;

    if good_step >= bad_step {
        return Err(OpsError::InvalidBisect {
            good: good_step,
            bad: bad_step,
            msg: "good_step must be < bad_step".into(),
        });
    }
    let all_steps = list_committed_steps_with_ancestry(ckpt_root, run_id, branch)?;
    let window: Vec<u64> = all_steps
        .into_iter()
        .filter(|&s| s >= good_step && s <= bad_step)
        .collect();
    if window.is_empty() {
        return Err(OpsError::InvalidBisect {
            good: good_step,
            bad: bad_step,
            msg: "no committed checkpoints in range".into(),
        });
    }

    let mut skipped = vec![false; window.len()];
    let mut tested = Vec::new();
    let mut known_good_step = good_step;
    let mut known_bad_step = bad_step;
    let mut lo_idx: Option<usize> = None;
    let mut hi_idx: Option<usize> = None;
    let mut done = false;

    // LIN-13: Left endpoint verification when window[0] > good_step.
    if window[0] == good_step {
        lo_idx = Some(0);
    } else if window[0] == bad_step {
        hi_idx = Some(0);
        done = true;
    } else {
        let s0 = window[0];
        match eval_step(s0)? {
            BisectVerdict::Bad => {
                tested.push((s0, "bad".into()));
                known_bad_step = s0;
                done = true;
            }
            BisectVerdict::Good => {
                tested.push((s0, "good".into()));
                known_good_step = s0;
                lo_idx = Some(0);
            }
            BisectVerdict::Skip => {
                tested.push((s0, "skip".into()));
                skipped[0] = true;
            }
        }
    }

    // LIN-13: Right endpoint verification when window[last] < bad_step.
    let last = window.len() - 1;
    if !done && last > 0 {
        if window[last] == bad_step {
            hi_idx = Some(last);
        } else {
            let sl = window[last];
            match eval_step(sl)? {
                BisectVerdict::Good => {
                    tested.push((sl, "good".into()));
                    known_good_step = sl;
                    done = true;
                }
                BisectVerdict::Bad => {
                    tested.push((sl, "bad".into()));
                    known_bad_step = sl;
                    hi_idx = Some(last);
                }
                BisectVerdict::Skip => {
                    tested.push((sl, "skip".into()));
                    skipped[last] = true;
                }
            }
        }
    }

    // LIN-01: Binary search over strictly untested indices in (lo_idx, hi_idx) without
    // ever advancing lo or hi on Skip.
    while !done {
        let start = match lo_idx {
            Some(i) => i + 1,
            None => 0,
        };
        let end = match hi_idx {
            Some(i) => i,
            None => window.len(),
        };
        if start >= end {
            break;
        }
        let target = match (lo_idx, hi_idx) {
            (Some(lo), Some(hi)) => lo + (hi - lo) / 2,
            (Some(lo), None) => lo + (window.len() - lo) / 2,
            (None, Some(hi)) => hi / 2,
            (None, None) => window.len() / 2,
        };
        let Some(mid) = (start..end)
            .filter(|&i| !skipped[i])
            .min_by_key(|&i| (i.abs_diff(target), i))
        else {
            break;
        };

        let step = window[mid];
        match eval_step(step)? {
            BisectVerdict::Good => {
                tested.push((step, "good".into()));
                lo_idx = Some(mid);
                known_good_step = step;
            }
            BisectVerdict::Bad => {
                tested.push((step, "bad".into()));
                hi_idx = Some(mid);
                known_bad_step = step;
            }
            BisectVerdict::Skip => {
                tested.push((step, "skip".into()));
                skipped[mid] = true;
            }
        }
    }

    let last_good = known_good_step;
    let first_bad = known_bad_step;

    // Pull every document ingested in (last_good..=first_bad] from the latest monotonic segment
    // of the run WAL so abandoned earlier retry attempts do not pollute suspect_doc_ids (BUG-18).
    let wal = read_wal(&wal_path(ckpt_root, run_id, branch))?;
    let mut suspect_set = BTreeSet::new();
    if let Some(last_idx) = wal
        .records
        .iter()
        .rposition(|r| r.step > last_good && r.step <= first_bad)
    {
        let mut seg_start = last_idx;
        while seg_start > 0 {
            let prev = &wal.records[seg_start - 1];
            let cur = &wal.records[seg_start];
            if prev.step > cur.step || (prev.step == cur.step && prev.micro_batch >= cur.micro_batch)
            {
                break;
            }
            seg_start -= 1;
        }
        for rec in &wal.records[seg_start..=last_idx] {
            if rec.step > last_good && rec.step <= first_bad {
                for &gid in &rec.doc_ids {
                    suspect_set.insert(gid);
                }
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

/// Lightweight checkpoint bisect (CLI-07) that loads only each step's `CheckpointManifest`
/// without retaining restored tensor buffers in parent RAM while evaluating each step.
pub fn bisect_checkpoint_steps<F>(
    ckpt_root: &Path,
    run_id: &str,
    branch: &str,
    good_step: u64,
    bad_step: u64,
    mut eval_step: F,
) -> Result<BisectReport, OpsError>
where
    F: FnMut(u64, &CheckpointManifest) -> Result<BisectVerdict, String>,
{
    bisect_engine(ckpt_root, run_id, branch, good_step, bad_step, |step| {
        let (_owner, manifest) = load_manifest_with_ancestry(ckpt_root, run_id, branch, step)?;
        eval_step(step, &manifest).map_err(|reason| OpsError::EvalFailed { step, reason })
    })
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
    bisect_engine(ckpt_root, run_id, branch, good_step, bad_step, |step| {
        let ckpt = restore_checkpoint(ckpt_root, run_id, branch, step)?;
        eval(step, &ckpt)
    })
}
