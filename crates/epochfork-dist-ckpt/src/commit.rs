//! Two-phase distributed checkpoint commit coordinator and pluggable barrier stores.
//!
//! Ensures atomic all-or-nothing step visibility across all ranks `0..mesh.world_size()`:
//! 1. **Phase 1 (`prepare_rank_vote`)**: Each rank persists its content-addressed
//!    [`RankCommitVote`] (signed by domain-separated BLAKE3 over canonical CBOR).
//! 2. **Phase 2 (`finalize_global_commit`)**: Coordinator verifies that every rank `0..world_size`
//!    voted for `step` with consistent global tensor shapes/dtypes, evaluates failpoint
//!    `"dist_ckpt.barrier.before_commit"`, and atomically publishes [`GlobalStepCommit`].

use crate::mesh::{DeviceMesh, TensorShardSpec};
use epochfork_ckpt::CkptError;
use epochfork_codec::{CodecError, Dtype};
use epochfork_core::debug::{check_failpoint, check_invariant, debug_config, record_event};
use epochfork_core::{atomic_write_bytes, validate_path_component, FileLock, PathSafetyError};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, HashMap, HashSet};
use std::fs;
use std::io::Cursor;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use thiserror::Error;

/// Default maximum CBOR metadata payload size (64 MiB) to guard against OOM on corrupt files.
pub const DEFAULT_MAX_METADATA_BYTES: usize = 64 * 1024 * 1024;

/// Unified error type for `epochfork-dist-ckpt`.
#[derive(Debug, Error)]
pub enum DistCkptError {
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),
    #[error("codec error: {0}")]
    Codec(#[from] CodecError),
    #[error("checkpoint error: {0}")]
    Ckpt(#[from] CkptError),
    #[error("unsafe path: {0}")]
    PathSafety(#[from] PathSafetyError),
    #[error("CBOR serialization error: {0}")]
    Cbor(String),
    #[error("invalid configuration: {0}")]
    InvalidConfig(String),
    #[error("invalid device mesh: {0}")]
    InvalidMesh(String),
    #[error("invalid tensor shard spec for '{name}': {reason}")]
    InvalidShard { name: String, reason: String },
    #[error(
        "barrier incomplete for step {step}: missing ranks {missing_ranks:?} (expected world_size={world_size})"
    )]
    MissingRankVotes {
        step: u64,
        world_size: usize,
        missing_ranks: Vec<usize>,
    },
    #[error("invalid rank vote (rank={rank}, step={step}, world_size={world_size}): {reason}")]
    InvalidRankVote {
        step: u64,
        rank: usize,
        world_size: usize,
        reason: String,
    },
    #[error("inconsistent global tensor metadata for '{name}': {reason}")]
    InconsistentTensorMeta { name: String, reason: String },
    #[error("integrity mismatch: {0}")]
    IntegrityMismatch(String),
    #[error("commit not found for run='{run_id}' branch='{branch}' step={step}")]
    CommitNotFound {
        run_id: String,
        branch: String,
        step: u64,
    },
    #[error("reshard planning error for tensor '{name}': {reason}")]
    ReshardPlanError { name: String, reason: String },
    #[error(
        "reshard coverage incomplete for tensor '{name}': covered {covered} of {expected} elements"
    )]
    ReshardCoverageGap {
        name: String,
        covered: u128,
        expected: u128,
    },
    #[error("reshard overlap detected for tensor '{name}'")]
    ReshardOverlap { name: String },
    #[error("LoRA adapter error for '{adapter}': {reason}")]
    LoRaError { adapter: String, reason: String },
    #[error("failpoint triggered: {0}")]
    Failpoint(String),
    #[error("invariant violation: {0}")]
    InvariantViolation(String),
}

pub(crate) fn encode_cbor<T: Serialize>(value: &T) -> Result<Vec<u8>, DistCkptError> {
    let mut buf = Vec::new();
    ciborium::into_writer(value, &mut buf).map_err(|e| DistCkptError::Cbor(e.to_string()))?;
    Ok(buf)
}

pub(crate) fn decode_cbor_exact<T: serde::de::DeserializeOwned>(
    bytes: &[u8],
) -> Result<T, DistCkptError> {
    let mut cur = Cursor::new(bytes);
    let val: T =
        ciborium::from_reader(&mut cur).map_err(|e| DistCkptError::Cbor(e.to_string()))?;
    if cur.position() as usize != bytes.len() {
        return Err(DistCkptError::Cbor(format!(
            "trailing bytes after CBOR payload ({} of {} consumed)",
            cur.position(),
            bytes.len()
        )));
    }
    Ok(val)
}

pub(crate) fn read_bounded_file(path: &Path, max_bytes: usize) -> Result<Vec<u8>, DistCkptError> {
    let meta = fs::metadata(path)?;
    if meta.len() > max_bytes as u64 {
        return Err(DistCkptError::IntegrityMismatch(format!(
            "metadata file '{}' size {} exceeds limit {}",
            path.display(),
            meta.len(),
            max_bytes
        )));
    }
    Ok(fs::read(path)?)
}

/// Configuration for [`TwoPhaseCommitCoordinator`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DistCkptConfig {
    pub run_id: String,
    pub branch: String,
    pub mesh: DeviceMesh,
    pub max_metadata_bytes: usize,
    pub verify_global_shapes: bool,
}

impl Default for DistCkptConfig {
    fn default() -> Self {
        Self {
            run_id: "default_run".to_string(),
            branch: "main".to_string(),
            mesh: DeviceMesh::single_rank(),
            max_metadata_bytes: DEFAULT_MAX_METADATA_BYTES,
            verify_global_shapes: true,
        }
    }
}

impl DistCkptConfig {
    /// Creates a new configuration for `(run_id, branch, mesh)`.
    pub fn new(run_id: impl Into<String>, branch: impl Into<String>, mesh: DeviceMesh) -> Self {
        Self {
            run_id: run_id.into(),
            branch: branch.into(),
            mesh,
            ..Self::default()
        }
    }

    /// Validates `run_id`, `branch`, `mesh`, and metadata byte bounds.
    pub fn validate(&self) -> Result<(), DistCkptError> {
        validate_path_component("run_id", &self.run_id)?;
        validate_path_component("branch", &self.branch)?;
        self.mesh.validate()?;
        if self.max_metadata_bytes < 1024 {
            return Err(DistCkptError::InvalidConfig(format!(
                "max_metadata_bytes must be >= 1024, got {}",
                self.max_metadata_bytes
            )));
        }
        Ok(())
    }
}

/// Phase-1 vote written by a single rank after its local tensor shards are durably stored in CAS.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RankCommitVote {
    pub rank: usize,
    pub step: u64,
    pub shard_manifest_blake3: [u8; 32],
    pub shards: Vec<TensorShardSpec>,
}

impl RankCommitVote {
    /// Computes the canonical domain-separated BLAKE3 digest for `(rank, step, shards)`.
    pub fn compute_manifest_blake3(
        rank: usize,
        step: u64,
        shards: &[TensorShardSpec],
    ) -> Result<[u8; 32], DistCkptError> {
        let encoded = encode_cbor(&(rank, step, shards))?;
        let mut hasher = blake3::Hasher::new();
        hasher.update(b"epochfork.dist_ckpt.rank_vote.v1");
        hasher.update(&encoded);
        Ok(*hasher.finalize().as_bytes())
    }

    /// Validates all contained [`TensorShardSpec`] entries and verifies `shard_manifest_blake3`.
    pub fn verify(&self) -> Result<(), DistCkptError> {
        for shard in &self.shards {
            shard.validate()?;
        }
        let expected = Self::compute_manifest_blake3(self.rank, self.step, &self.shards)?;
        if expected != self.shard_manifest_blake3 {
            return Err(DistCkptError::IntegrityMismatch(format!(
                "rank {} step {} shard_manifest_blake3 mismatch: expected {}, got {}",
                self.rank,
                self.step,
                hex::encode(expected),
                hex::encode(self.shard_manifest_blake3)
            )));
        }
        Ok(())
    }
}

/// Phase-2 immutable global step commit published only once all `0..mesh.world_size()` ranks vote.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct GlobalStepCommit {
    pub run_id: String,
    pub branch: String,
    pub step: u64,
    pub mesh: DeviceMesh,
    pub rank_votes: Vec<RankCommitVote>,
    pub commit_blake3: [u8; 32],
}

impl GlobalStepCommit {
    /// Computes canonical domain-separated BLAKE3 over the commit metadata and ordered rank votes.
    pub fn compute_commit_blake3(&self) -> Result<[u8; 32], DistCkptError> {
        let encoded = encode_cbor(&(
            &self.run_id,
            &self.branch,
            self.step,
            &self.mesh,
            &self.rank_votes,
        ))?;
        let mut hasher = blake3::Hasher::new();
        hasher.update(b"epochfork.dist_ckpt.global_commit.v1");
        hasher.update(&encoded);
        Ok(*hasher.finalize().as_bytes())
    }

    /// Verifies mesh validity, complete contiguous `0..world_size` rank coverage, per-vote hashes,
    /// and the top-level `commit_blake3`.
    pub fn verify(&self) -> Result<(), DistCkptError> {
        validate_path_component("run_id", &self.run_id)?;
        validate_path_component("branch", &self.branch)?;
        self.mesh.validate()?;
        let ws = self.mesh.checked_world_size()?;
        if self.rank_votes.len() != ws {
            return Err(DistCkptError::IntegrityMismatch(format!(
                "global commit step {} has {} rank votes, expected world_size {}",
                self.step,
                self.rank_votes.len(),
                ws
            )));
        }
        for (expected_rank, vote) in self.rank_votes.iter().enumerate() {
            if vote.rank != expected_rank {
                return Err(DistCkptError::IntegrityMismatch(format!(
                    "global commit step {} expected vote for rank {expected_rank}, found {}",
                    self.step, vote.rank
                )));
            }
            if vote.step != self.step {
                return Err(DistCkptError::IntegrityMismatch(format!(
                    "global commit step {} contains vote for mismatched step {}",
                    self.step, vote.step
                )));
            }
            vote.verify()?;
        }
        let expected = self.compute_commit_blake3()?;
        if expected != self.commit_blake3 {
            return Err(DistCkptError::IntegrityMismatch(format!(
                "global commit step {} blake3 mismatch: expected {}, got {}",
                self.step,
                hex::encode(expected),
                hex::encode(self.commit_blake3)
            )));
        }
        Ok(())
    }

    /// Returns a flattened list of references to every shard across all ranks in this commit.
    pub fn all_shards(&self) -> Vec<&TensorShardSpec> {
        self.rank_votes
            .iter()
            .flat_map(|v| v.shards.iter())
            .collect()
    }

    /// Returns all shards belonging to tensor `name` across all ranks in this commit.
    pub fn shards_for_tensor(&self, name: &str) -> Vec<TensorShardSpec> {
        self.rank_votes
            .iter()
            .flat_map(|v| v.shards.iter())
            .filter(|s| s.name == name)
            .cloned()
            .collect()
    }
}

/// Pluggable storage backend for distributed two-phase commit barriers.
pub trait BarrierStore: Send + Sync {
    /// Persists a single rank's Phase-1 vote atomically.
    fn write_vote(
        &self,
        run_id: &str,
        branch: &str,
        vote: &RankCommitVote,
    ) -> Result<(), DistCkptError>;

    /// Lists all durable Phase-1 rank votes for `(run_id, branch, step)`, ordered by `rank`.
    fn list_votes(
        &self,
        run_id: &str,
        branch: &str,
        step: u64,
    ) -> Result<Vec<RankCommitVote>, DistCkptError>;

    /// Atomically publishes the Phase-2 [`GlobalStepCommit`].
    fn publish_global_commit(&self, commit: &GlobalStepCommit) -> Result<(), DistCkptError>;

    /// Loads the published [`GlobalStepCommit`] for `(run_id, branch, step)`, if present.
    fn load_global_commit(
        &self,
        run_id: &str,
        branch: &str,
        step: u64,
    ) -> Result<Option<GlobalStepCommit>, DistCkptError>;
}

/// Configuration for [`FsBarrierStore`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FsBarrierConfig {
    pub root: PathBuf,
    pub max_metadata_bytes: usize,
}

impl Default for FsBarrierConfig {
    fn default() -> Self {
        Self {
            root: PathBuf::from("dist_ckpt_barriers"),
            max_metadata_bytes: DEFAULT_MAX_METADATA_BYTES,
        }
    }
}

impl FsBarrierConfig {
    pub fn new(root: impl Into<PathBuf>) -> Self {
        Self {
            root: root.into(),
            max_metadata_bytes: DEFAULT_MAX_METADATA_BYTES,
        }
    }

    pub fn validate(&self) -> Result<(), DistCkptError> {
        if self.root.as_os_str().is_empty() {
            return Err(DistCkptError::InvalidConfig(
                "FsBarrierConfig.root must not be empty".into(),
            ));
        }
        if self.max_metadata_bytes < 1024 {
            return Err(DistCkptError::InvalidConfig(format!(
                "FsBarrierConfig.max_metadata_bytes must be >= 1024, got {}",
                self.max_metadata_bytes
            )));
        }
        Ok(())
    }
}

/// Production filesystem barrier store backed by `epochfork_core::atomic_write_bytes` and
/// cross-platform `FileLock` mutual exclusion.
#[derive(Debug, Clone)]
pub struct FsBarrierStore {
    config: FsBarrierConfig,
}

impl FsBarrierStore {
    /// Opens or initializes a filesystem barrier store at `root` with default settings.
    pub fn open(root: impl Into<PathBuf>) -> Result<Self, DistCkptError> {
        Self::open_with_config(FsBarrierConfig::new(root))
    }

    /// Opens or initializes a filesystem barrier store with explicit [`FsBarrierConfig`].
    pub fn open_with_config(config: FsBarrierConfig) -> Result<Self, DistCkptError> {
        config.validate()?;
        fs::create_dir_all(&config.root)?;
        Ok(Self { config })
    }

    pub fn root(&self) -> &Path {
        &self.config.root
    }

    fn step_dir(&self, run_id: &str, branch: &str, step: u64) -> Result<PathBuf, DistCkptError> {
        validate_path_component("run_id", run_id)?;
        validate_path_component("branch", branch)?;
        Ok(self
            .config
            .root
            .join(run_id)
            .join(branch)
            .join("steps")
            .join(format!("step_{step:08}")))
    }

    fn votes_dir(&self, run_id: &str, branch: &str, step: u64) -> Result<PathBuf, DistCkptError> {
        Ok(self.step_dir(run_id, branch, step)?.join("votes"))
    }

    fn lock_path(&self, run_id: &str, branch: &str, step: u64) -> Result<PathBuf, DistCkptError> {
        Ok(self.step_dir(run_id, branch, step)?.join(".barrier.lock"))
    }

    fn vote_path(
        &self,
        run_id: &str,
        branch: &str,
        step: u64,
        rank: usize,
    ) -> Result<PathBuf, DistCkptError> {
        Ok(self
            .votes_dir(run_id, branch, step)?
            .join(format!("rank_{rank:06}.vote.cbor")))
    }

    fn commit_path(&self, run_id: &str, branch: &str, step: u64) -> Result<PathBuf, DistCkptError> {
        Ok(self.step_dir(run_id, branch, step)?.join("commit.cbor"))
    }
}

impl BarrierStore for FsBarrierStore {
    fn write_vote(
        &self,
        run_id: &str,
        branch: &str,
        vote: &RankCommitVote,
    ) -> Result<(), DistCkptError> {
        vote.verify()?;
        let lock_file = self.lock_path(run_id, branch, vote.step)?;
        let _lock = FileLock::acquire_exclusive(&lock_file)?;
        let path = self.vote_path(run_id, branch, vote.step, vote.rank)?;
        let encoded = encode_cbor(vote)?;
        atomic_write_bytes(&path, &encoded)?;
        Ok(())
    }

    fn list_votes(
        &self,
        run_id: &str,
        branch: &str,
        step: u64,
    ) -> Result<Vec<RankCommitVote>, DistCkptError> {
        let dir = self.votes_dir(run_id, branch, step)?;
        if !dir.exists() {
            return Ok(Vec::new());
        }
        let mut votes = Vec::new();
        for entry in fs::read_dir(&dir)? {
            let entry = entry?;
            let fname = entry.file_name();
            let fname_str = fname.to_string_lossy();
            if !fname_str.starts_with("rank_") || !fname_str.ends_with(".vote.cbor") {
                continue;
            }
            let raw = read_bounded_file(&entry.path(), self.config.max_metadata_bytes)?;
            let vote: RankCommitVote = decode_cbor_exact(&raw)?;
            votes.push(vote);
        }
        votes.sort_by_key(|v| v.rank);
        Ok(votes)
    }

    fn publish_global_commit(&self, commit: &GlobalStepCommit) -> Result<(), DistCkptError> {
        commit.verify()?;
        let lock_file = self.lock_path(&commit.run_id, &commit.branch, commit.step)?;
        let _lock = FileLock::acquire_exclusive(&lock_file)?;
        let path = self.commit_path(&commit.run_id, &commit.branch, commit.step)?;
        let encoded = encode_cbor(commit)?;
        atomic_write_bytes(&path, &encoded)?;
        Ok(())
    }

    fn load_global_commit(
        &self,
        run_id: &str,
        branch: &str,
        step: u64,
    ) -> Result<Option<GlobalStepCommit>, DistCkptError> {
        let path = self.commit_path(run_id, branch, step)?;
        if !path.exists() {
            return Ok(None);
        }
        let raw = read_bounded_file(&path, self.config.max_metadata_bytes)?;
        let commit: GlobalStepCommit = decode_cbor_exact(&raw)?;
        Ok(Some(commit))
    }
}

#[derive(Debug, Default)]
struct InMemoryBarrierState {
    votes: BTreeMap<(String, String, u64, usize), RankCommitVote>,
    commits: BTreeMap<(String, String, u64), GlobalStepCommit>,
}

/// Deterministic zero-disk in-memory [`BarrierStore`] for multi-rank testing and fault injection.
///
/// Cloning an `InMemoryBarrierStore` shares the same underlying state via `Arc<Mutex<...>>`.
#[derive(Debug, Clone, Default)]
pub struct InMemoryBarrierStore {
    inner: Arc<Mutex<InMemoryBarrierState>>,
}

impl InMemoryBarrierStore {
    pub fn new() -> Self {
        Self::default()
    }

    /// Returns the total number of stored rank votes across all steps.
    pub fn vote_count(&self) -> usize {
        self.inner
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .votes
            .len()
    }

    /// Returns the total number of published global step commits.
    pub fn commit_count(&self) -> usize {
        self.inner
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .commits
            .len()
    }
}

impl BarrierStore for InMemoryBarrierStore {
    fn write_vote(
        &self,
        run_id: &str,
        branch: &str,
        vote: &RankCommitVote,
    ) -> Result<(), DistCkptError> {
        validate_path_component("run_id", run_id)?;
        validate_path_component("branch", branch)?;
        vote.verify()?;
        let mut guard = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        guard.votes.insert(
            (run_id.to_string(), branch.to_string(), vote.step, vote.rank),
            vote.clone(),
        );
        Ok(())
    }

    fn list_votes(
        &self,
        run_id: &str,
        branch: &str,
        step: u64,
    ) -> Result<Vec<RankCommitVote>, DistCkptError> {
        validate_path_component("run_id", run_id)?;
        validate_path_component("branch", branch)?;
        let guard = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        let mut out: Vec<RankCommitVote> = guard
            .votes
            .iter()
            .filter(|((r, b, s, _), _)| r == run_id && b == branch && *s == step)
            .map(|(_, v)| v.clone())
            .collect();
        out.sort_by_key(|v| v.rank);
        Ok(out)
    }

    fn publish_global_commit(&self, commit: &GlobalStepCommit) -> Result<(), DistCkptError> {
        commit.verify()?;
        let mut guard = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        guard.commits.insert(
            (commit.run_id.clone(), commit.branch.clone(), commit.step),
            commit.clone(),
        );
        Ok(())
    }

    fn load_global_commit(
        &self,
        run_id: &str,
        branch: &str,
        step: u64,
    ) -> Result<Option<GlobalStepCommit>, DistCkptError> {
        validate_path_component("run_id", run_id)?;
        validate_path_component("branch", branch)?;
        let guard = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        Ok(guard
            .commits
            .get(&(run_id.to_string(), branch.to_string(), step))
            .cloned())
    }
}

/// Two-phase commit coordinator driving rank votes and atomic global step publication.
#[derive(Debug)]
pub struct TwoPhaseCommitCoordinator<B: BarrierStore> {
    config: DistCkptConfig,
    store: B,
}

impl<B: BarrierStore> TwoPhaseCommitCoordinator<B> {
    /// Creates a new coordinator after validating `config`.
    pub fn new(config: DistCkptConfig, store: B) -> Result<Self, DistCkptError> {
        config.validate()?;
        Ok(Self { config, store })
    }

    pub fn config(&self) -> &DistCkptConfig {
        &self.config
    }

    pub fn store(&self) -> &B {
        &self.store
    }

    /// Phase 1 (rank-local): validates `shards`, computes `shard_manifest_blake3`, and persists
    /// the rank's vote to the underlying [`BarrierStore`].
    pub fn prepare_rank_vote(
        &self,
        rank: usize,
        step: u64,
        shards: Vec<TensorShardSpec>,
    ) -> Result<RankCommitVote, DistCkptError> {
        let ws = self.config.mesh.checked_world_size()?;
        if rank >= ws {
            return Err(DistCkptError::InvalidRankVote {
                step,
                rank,
                world_size: ws,
                reason: format!("rank {rank} out of bounds for world_size {ws}"),
            });
        }

        let mut seen_keys: HashSet<(String, Option<(usize, usize)>, Vec<usize>)> =
            HashSet::with_capacity(shards.len());
        for shard in &shards {
            shard.validate()?;
            let key = (
                shard.name.clone(),
                shard.expert_placement(),
                shard.local_offset.clone(),
            );
            if !seen_keys.insert(key) {
                return Err(DistCkptError::InvalidShard {
                    name: shard.name.clone(),
                    reason: format!(
                        "duplicate shard entry for tensor '{}' at local_offset={:?} on rank {rank}",
                        shard.name, shard.local_offset
                    ),
                });
            }
        }

        check_failpoint("dist_ckpt.barrier.before_vote").map_err(DistCkptError::Failpoint)?;

        let shard_manifest_blake3 = RankCommitVote::compute_manifest_blake3(rank, step, &shards)?;
        let vote = RankCommitVote {
            rank,
            step,
            shard_manifest_blake3,
            shards,
        };

        self.store
            .write_vote(&self.config.run_id, &self.config.branch, &vote)?;
        record_event(
            "dist_ckpt",
            "prepare_rank_vote",
            format!(
                "run={} branch={} step={} rank={} shards={}",
                self.config.run_id,
                self.config.branch,
                step,
                rank,
                vote.shards.len()
            ),
            true,
        );
        Ok(vote)
    }

    /// Phase 2 (coordinator): verifies that all `0..world_size` ranks submitted valid votes for
    /// `step` with consistent global tensor metadata, checks failpoint
    /// `"dist_ckpt.barrier.before_commit"`, and atomically publishes the [`GlobalStepCommit`].
    pub fn finalize_global_commit(&self, step: u64) -> Result<GlobalStepCommit, DistCkptError> {
        let ws = self.config.mesh.checked_world_size()?;
        let raw_votes = self
            .store
            .list_votes(&self.config.run_id, &self.config.branch, step)?;

        let mut by_rank: BTreeMap<usize, RankCommitVote> = BTreeMap::new();
        for vote in raw_votes {
            if vote.step != step {
                return Err(DistCkptError::InvalidRankVote {
                    step,
                    rank: vote.rank,
                    world_size: ws,
                    reason: format!("vote step {} does not match expected step {step}", vote.step),
                });
            }
            if vote.rank >= ws {
                return Err(DistCkptError::InvalidRankVote {
                    step,
                    rank: vote.rank,
                    world_size: ws,
                    reason: format!("vote rank {} >= world_size {ws}", vote.rank),
                });
            }
            vote.verify()?;
            let rank = vote.rank;
            if by_rank.insert(rank, vote).is_some() {
                return Err(DistCkptError::InvalidRankVote {
                    step,
                    rank,
                    world_size: ws,
                    reason: format!("duplicate vote detected for rank {rank}"),
                });
            }
        }

        let missing_ranks: Vec<usize> = (0..ws).filter(|r| !by_rank.contains_key(r)).collect();
        if !missing_ranks.is_empty() {
            record_event(
                "dist_ckpt",
                "finalize_global_commit",
                format!(
                    "run={} branch={} step={} incomplete missing={:?}",
                    self.config.run_id, self.config.branch, step, missing_ranks
                ),
                false,
            );
            return Err(DistCkptError::MissingRankVotes {
                step,
                world_size: ws,
                missing_ranks,
            });
        }

        let ordered_votes: Vec<RankCommitVote> = (0..ws)
            .map(|r| {
                by_rank
                    .remove(&r)
                    .expect("all ranks 0..world_size verified present")
            })
            .collect();

        if self.config.verify_global_shapes {
            verify_cross_rank_tensor_consistency(&ordered_votes)?;
        }

        check_invariant(
            "dist_ckpt",
            ordered_votes.len() == ws,
            "ordered rank vote count must equal mesh world_size",
        )
        .map_err(DistCkptError::InvariantViolation)?;

        if debug_config().traces_subsystem("dist_ckpt") {
            let total_shards: usize = ordered_votes.iter().map(|v| v.shards.len()).sum();
            record_event(
                "dist_ckpt",
                "barrier_quorum_reached",
                format!(
                    "run={} branch={} step={} ranks={} total_shards={}",
                    self.config.run_id, self.config.branch, step, ws, total_shards
                ),
                true,
            );
        }

        check_failpoint("dist_ckpt.barrier.before_commit").map_err(DistCkptError::Failpoint)?;

        let mut commit = GlobalStepCommit {
            run_id: self.config.run_id.clone(),
            branch: self.config.branch.clone(),
            step,
            mesh: self.config.mesh,
            rank_votes: ordered_votes,
            commit_blake3: [0u8; 32],
        };
        commit.commit_blake3 = commit.compute_commit_blake3()?;

        self.store.publish_global_commit(&commit)?;
        record_event(
            "dist_ckpt",
            "finalize_global_commit",
            format!(
                "run={} branch={} step={} commit={}",
                commit.run_id,
                commit.branch,
                commit.step,
                hex::encode(commit.commit_blake3)
            ),
            true,
        );
        Ok(commit)
    }

    /// Loads and cryptographically verifies a previously published [`GlobalStepCommit`].
    pub fn load_global_commit(&self, step: u64) -> Result<Option<GlobalStepCommit>, DistCkptError> {
        let maybe =
            self.store
                .load_global_commit(&self.config.run_id, &self.config.branch, step)?;
        if let Some(ref commit) = maybe {
            commit.verify()?;
        }
        Ok(maybe)
    }
}

fn verify_cross_rank_tensor_consistency(votes: &[RankCommitVote]) -> Result<(), DistCkptError> {
    struct TensorMetaRef<'a> {
        global_shape: &'a [usize],
        dtype: Dtype,
        num_experts: Option<usize>,
        first_rank: usize,
    }

    let mut seen: HashMap<&str, TensorMetaRef<'_>> = HashMap::new();
    for vote in votes {
        for shard in &vote.shards {
            let shard_num_experts = shard.expert_placement().map(|(_, n)| n);
            match seen.get(shard.name.as_str()) {
                None => {
                    seen.insert(
                        shard.name.as_str(),
                        TensorMetaRef {
                            global_shape: &shard.global_shape,
                            dtype: shard.dtype,
                            num_experts: shard_num_experts,
                            first_rank: vote.rank,
                        },
                    );
                }
                Some(first) => {
                    if first.global_shape != shard.global_shape.as_slice() {
                        return Err(DistCkptError::InconsistentTensorMeta {
                            name: shard.name.clone(),
                            reason: format!(
                                "rank {} reported global_shape {:?}, but rank {} reported {:?}",
                                first.first_rank,
                                first.global_shape,
                                vote.rank,
                                shard.global_shape
                            ),
                        });
                    }
                    if first.dtype != shard.dtype {
                        return Err(DistCkptError::InconsistentTensorMeta {
                            name: shard.name.clone(),
                            reason: format!(
                                "rank {} reported dtype {:?}, but rank {} reported {:?}",
                                first.first_rank, first.dtype, vote.rank, shard.dtype
                            ),
                        });
                    }
                    if first.num_experts != shard_num_experts {
                        return Err(DistCkptError::InconsistentTensorMeta {
                            name: shard.name.clone(),
                            reason: format!(
                                "rank {} reported num_experts {:?}, but rank {} reported {:?}",
                                first.first_rank, first.num_experts, vote.rank, shard_num_experts
                            ),
                        });
                    }
                }
            }
        }
    }
    Ok(())
}
