//! Wave 2 streaming, tile-bounded, content-addressed delta checkpointer.
//!
//! Eliminates full-checkpoint RAM spikes during both save and restore by splitting every tensor
//! into L2-friendly tiles bounded by `arena_mb`, deduplicating tied weights within a step,
//! skipping unchanged tiles with `DeltaEncoding::IdenticalToBase` (0 bytes stored), and storing
//! compressed tile deltas in a content-addressed blob store (`CasBlobStore`) with authenticated
//! CBOR step manifests (`s2_{step:08}.manifest.cbor`) and immutable content-addressed copies
//! (`steps/manifests/{blake3}.manifest.cbor`).

use crossbeam_channel::bounded;
use epochfork_codec::{
    decode_delta_bytes, encode_delta_bytes, CasBlobStore, CodecError, DeltaEncoding, Dtype,
};
use epochfork_core::debug::{
    check_failpoint, check_invariant, debug_config, record_event, BackendOverride,
};
use epochfork_core::{
    atomic_write_bytes, validate_path_component, FileLock, PathSafetyError, StreamCursor,
};
use serde::{Deserialize, Serialize};
use std::collections::{HashMap, HashSet};
use std::fs;
use std::io::Cursor;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, RwLock};
use thiserror::Error;

/// On-disk schema version for streaming v2 checkpoint manifests.
pub const STREAMING_MANIFEST_VERSION: u32 = 2;

const MAX_MANIFEST_BYTES: u64 = 64 * 1024 * 1024;
const MIN_TILE_BYTES: usize = 16;
const MAX_WORKER_THREADS: usize = 256;

/// Errors returned by the streaming delta checkpointer.
#[derive(Debug, Error)]
pub enum StreamingCkptError {
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),
    #[error("codec error: {0}")]
    Codec(#[from] CodecError),
    #[error("unsafe path: {0}")]
    PathSafety(#[from] PathSafetyError),
    #[error("CBOR error: {0}")]
    Cbor(String),
    #[error("invalid argument: {0}")]
    InvalidArg(String),
    #[error("integrity verification failed: {0}")]
    Integrity(String),
    #[error("failpoint triggered: {0}")]
    Failpoint(String),
}

/// Configuration for [`StreamingDeltaCheckpointer`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StreamingCheckpointerConfig {
    pub root_dir: PathBuf,
    pub run_id: String,
    pub branch: String,
    /// Upper bound (in MiB) on active tile-processing working memory.
    pub arena_mb: usize,
    /// Target byte size per L2-friendly tensor tile.
    pub tile_bytes: usize,
    /// Maximum number of tile-compression worker threads.
    pub worker_threads: usize,
    /// Emit a standalone Base checkpoint every `base_interval` saves (O(1) delta depth).
    pub base_interval: usize,
    /// Zstd compression level (`-7..=22`; default `3`).
    pub zstd_level: i32,
}

impl Default for StreamingCheckpointerConfig {
    fn default() -> Self {
        Self {
            root_dir: PathBuf::from("epochfork_ckpt"),
            run_id: "default".to_string(),
            branch: "main".to_string(),
            arena_mb: 64,
            tile_bytes: 4 * 1024 * 1024,
            worker_threads: 4,
            base_interval: 8,
            zstd_level: 3,
        }
    }
}

impl StreamingCheckpointerConfig {
    /// Constructs a configuration targeting `(root_dir, run_id, branch)` with default tuning.
    pub fn new(
        root_dir: impl AsRef<Path>,
        run_id: impl Into<String>,
        branch: impl Into<String>,
    ) -> Self {
        Self {
            root_dir: root_dir.as_ref().to_path_buf(),
            run_id: run_id.into(),
            branch: branch.into(),
            ..Self::default()
        }
    }

    /// Validates all path components, memory bounds, tile sizing, and codec parameters.
    pub fn validate(&self) -> Result<(), StreamingCkptError> {
        if self.root_dir.as_os_str().is_empty() {
            return Err(StreamingCkptError::InvalidArg(
                "root_dir must not be empty".into(),
            ));
        }
        validate_path_component("run_id", &self.run_id)?;
        validate_path_component("branch", &self.branch)?;

        if self.arena_mb == 0 {
            return Err(StreamingCkptError::InvalidArg(
                "arena_mb must be >= 1".into(),
            ));
        }
        let arena_bytes = self
            .arena_mb
            .checked_mul(1024 * 1024)
            .ok_or_else(|| {
                StreamingCkptError::InvalidArg("arena_mb overflows usize bytes".into())
            })?;

        if self.tile_bytes < MIN_TILE_BYTES {
            return Err(StreamingCkptError::InvalidArg(format!(
                "tile_bytes ({}) must be >= {MIN_TILE_BYTES}",
                self.tile_bytes
            )));
        }
        if self.tile_bytes > arena_bytes {
            return Err(StreamingCkptError::InvalidArg(format!(
                "tile_bytes ({}) exceeds arena_mb ({} bytes)",
                self.tile_bytes, arena_bytes
            )));
        }
        if u32::try_from(self.tile_bytes).is_err() {
            return Err(StreamingCkptError::InvalidArg(format!(
                "tile_bytes ({}) exceeds u32::MAX",
                self.tile_bytes
            )));
        }

        if self.worker_threads == 0 || self.worker_threads > MAX_WORKER_THREADS {
            return Err(StreamingCkptError::InvalidArg(format!(
                "worker_threads ({}) must be in 1..={MAX_WORKER_THREADS}",
                self.worker_threads
            )));
        }
        if self.base_interval == 0 {
            return Err(StreamingCkptError::InvalidArg(
                "base_interval must be >= 1".into(),
            ));
        }
        if !(-7..=22).contains(&self.zstd_level) {
            return Err(StreamingCkptError::InvalidArg(format!(
                "zstd_level ({}) must be in -7..=22",
                self.zstd_level
            )));
        }
        Ok(())
    }

    /// Returns the branch directory `<root_dir>/<run_id>/branches/<branch>`.
    pub fn branch_dir(&self) -> PathBuf {
        self.root_dir
            .join(&self.run_id)
            .join("branches")
            .join(&self.branch)
    }

    /// Returns the shared run-scoped CAS blob store directory `<root_dir>/<run_id>/cas`.
    pub fn cas_dir(&self) -> PathBuf {
        self.root_dir.join(&self.run_id).join("cas")
    }
}

/// Pluggable content-addressed blob storage backend for tile payloads.
///
/// Implemented by on-disk [`CasBlobStore`] for production and by [`InMemoryTileBlobStore`]
/// for deterministic zero-disk/zero-GPU debugging and fault injection.
pub trait TileBlobStore: Send + Sync {
    fn put_blob(&self, data: &[u8]) -> Result<[u8; 32], StreamingCkptError>;
    fn get_blob(&self, hash: &[u8; 32]) -> Result<Vec<u8>, StreamingCkptError>;
    fn has_blob(&self, hash: &[u8; 32]) -> bool;
    fn pin_blob(&self, hash: &[u8; 32], owner: &str) -> Result<(), StreamingCkptError>;
    fn unpin_owner(&self, owner: &str) -> Result<usize, StreamingCkptError>;
    fn gc_unreferenced(&self) -> Result<usize, StreamingCkptError>;
}

impl TileBlobStore for CasBlobStore {
    fn put_blob(&self, data: &[u8]) -> Result<[u8; 32], StreamingCkptError> {
        Ok(CasBlobStore::put_blob(self, data)?)
    }

    fn get_blob(&self, hash: &[u8; 32]) -> Result<Vec<u8>, StreamingCkptError> {
        Ok(CasBlobStore::get_blob(self, hash)?)
    }

    fn has_blob(&self, hash: &[u8; 32]) -> bool {
        CasBlobStore::has_blob(self, hash)
    }

    fn pin_blob(&self, hash: &[u8; 32], owner: &str) -> Result<(), StreamingCkptError> {
        Ok(CasBlobStore::pin_blob(self, hash, owner)?)
    }

    fn unpin_owner(&self, owner: &str) -> Result<usize, StreamingCkptError> {
        Ok(CasBlobStore::unpin_owner(self, owner)?)
    }

    fn gc_unreferenced(&self) -> Result<usize, StreamingCkptError> {
        Ok(CasBlobStore::gc_unreferenced(self)?)
    }
}

/// Deterministic thread-safe in-memory mock [`TileBlobStore`] for zero-disk testing and debugging.
#[derive(Debug, Default)]
pub struct InMemoryTileBlobStore {
    inner: RwLock<InMemoryCasState>,
}

#[derive(Debug, Default)]
struct InMemoryCasState {
    blobs: HashMap<[u8; 32], Vec<u8>>,
    pins: HashMap<[u8; 32], HashSet<String>>,
}

impl InMemoryTileBlobStore {
    pub fn new() -> Self {
        Self::default()
    }

    /// Returns the number of blobs currently retained in memory.
    pub fn blob_count(&self) -> usize {
        self.inner
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .blobs
            .len()
    }

    /// Corrupts a single byte of an existing blob in place (for deterministic bitrot testing).
    pub fn corrupt_blob_byte(&self, hash: &[u8; 32], offset: usize, xor_mask: u8) -> bool {
        let mut guard = self.inner.write().unwrap_or_else(|e| e.into_inner());
        if let Some(buf) = guard.blobs.get_mut(hash) {
            if let Some(slot) = buf.get_mut(offset) {
                *slot ^= xor_mask;
                return true;
            }
        }
        false
    }
}

impl TileBlobStore for InMemoryTileBlobStore {
    fn put_blob(&self, data: &[u8]) -> Result<[u8; 32], StreamingCkptError> {
        let digest = *blake3::hash(data).as_bytes();
        let mut guard = self.inner.write().unwrap_or_else(|e| e.into_inner());
        guard.blobs.entry(digest).or_insert_with(|| data.to_vec());
        Ok(digest)
    }

    fn get_blob(&self, hash: &[u8; 32]) -> Result<Vec<u8>, StreamingCkptError> {
        let guard = self.inner.read().unwrap_or_else(|e| e.into_inner());
        let data = guard.blobs.get(hash).ok_or_else(|| {
            StreamingCkptError::Integrity(format!(
                "missing blob {} in InMemoryTileBlobStore",
                hex::encode(hash)
            ))
        })?;
        let actual = *blake3::hash(data).as_bytes();
        if actual != *hash {
            return Err(StreamingCkptError::Integrity(format!(
                "CAS blob digest mismatch for {}: got {}",
                hex::encode(hash),
                hex::encode(actual)
            )));
        }
        Ok(data.clone())
    }

    fn has_blob(&self, hash: &[u8; 32]) -> bool {
        self.inner
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .blobs
            .contains_key(hash)
    }

    fn pin_blob(&self, hash: &[u8; 32], owner: &str) -> Result<(), StreamingCkptError> {
        let mut guard = self.inner.write().unwrap_or_else(|e| e.into_inner());
        if !guard.blobs.contains_key(hash) {
            return Err(StreamingCkptError::Integrity(format!(
                "cannot pin unknown blob {}",
                hex::encode(hash)
            )));
        }
        guard
            .pins
            .entry(*hash)
            .or_default()
            .insert(owner.to_string());
        Ok(())
    }

    fn unpin_owner(&self, owner: &str) -> Result<usize, StreamingCkptError> {
        let mut guard = self.inner.write().unwrap_or_else(|e| e.into_inner());
        let mut removed = 0usize;
        guard.pins.retain(|_, owners| {
            if owners.remove(owner) {
                removed += 1;
            }
            !owners.is_empty()
        });
        Ok(removed)
    }

    fn gc_unreferenced(&self) -> Result<usize, StreamingCkptError> {
        let mut guard = self.inner.write().unwrap_or_else(|e| e.into_inner());
        let pinned_keys: HashSet<[u8; 32]> = guard.pins.keys().copied().collect();
        let before = guard.blobs.len();
        guard.blobs.retain(|k, _| pinned_keys.contains(k));
        Ok(before - guard.blobs.len())
    }
}

/// Metadata for a single L2-friendly tile of a tensor in a streaming checkpoint.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct StreamingTileRecord {
    pub tile_index: u32,
    pub raw_offset: u64,
    pub raw_len: u32,
    pub encoding: DeltaEncoding,
    #[serde(default)]
    pub blob_hash: Option<[u8; 32]>,
    pub raw_blake3: [u8; 32],
}

/// Metadata for a single tensor in a streaming checkpoint.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct StreamingTensorRecord {
    pub name: String,
    pub shape: Vec<usize>,
    pub dtype: Dtype,
    pub raw_len: u64,
    pub raw_blake3: [u8; 32],
    #[serde(default)]
    pub tied_to: Option<String>,
    #[serde(default)]
    pub tiles: Vec<StreamingTileRecord>,
}

/// Authenticated CBOR manifest describing a committed streaming checkpoint step.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct StreamingStepManifest {
    pub version: u32,
    pub run_id: String,
    pub branch: String,
    pub step: u64,
    pub is_base: bool,
    pub base_step: u64,
    #[serde(default)]
    pub base_manifest_blake3: Option<[u8; 32]>,
    #[serde(default)]
    pub manifest_blake3: Option<[u8; 32]>,
    #[serde(default)]
    pub cursor: Option<StreamCursor>,
    pub metadata_json: String,
    pub tensors: Vec<StreamingTensorRecord>,
    pub total_raw_bytes: u64,
    pub total_stored_bytes: u64,
    #[serde(default)]
    pub tied_dedup_bytes: u64,
    #[serde(default)]
    pub identical_skip_bytes: u64,
}

impl StreamingStepManifest {
    /// Computes the canonical domain-separated BLAKE3 digest over this manifest CBOR
    /// (with `manifest_blake3` cleared to `None`).
    pub fn compute_manifest_blake3(&self) -> Result<[u8; 32], StreamingCkptError> {
        let mut copy = self.clone();
        copy.manifest_blake3 = None;
        let mut buf = Vec::new();
        ciborium::into_writer(&copy, &mut buf)
            .map_err(|e| StreamingCkptError::Cbor(e.to_string()))?;
        let mut hasher = blake3::Hasher::new();
        hasher.update(b"epochfork.ckpt.streaming_manifest.v2");
        hasher.update(&buf);
        Ok(*hasher.finalize().as_bytes())
    }

    /// Returns `total_raw_bytes / total_stored_bytes` (or `1.0` when both are zero,
    /// `f64::INFINITY` when all bytes were deduplicated/skipped).
    pub fn compression_ratio(&self) -> f64 {
        if self.total_stored_bytes == 0 {
            if self.total_raw_bytes == 0 {
                1.0
            } else {
                f64::INFINITY
            }
        } else {
            self.total_raw_bytes as f64 / self.total_stored_bytes as f64
        }
    }
}

fn decode_cbor_exact<T: serde::de::DeserializeOwned>(
    bytes: &[u8],
) -> Result<T, StreamingCkptError> {
    let mut cur = Cursor::new(bytes);
    let val: T =
        ciborium::from_reader(&mut cur).map_err(|e| StreamingCkptError::Cbor(e.to_string()))?;
    if cur.position() as usize != bytes.len() {
        return Err(StreamingCkptError::Cbor(format!(
            "trailing bytes after CBOR payload ({} of {} consumed)",
            cur.position(),
            bytes.len()
        )));
    }
    Ok(val)
}

fn encode_cbor<T: Serialize>(value: &T) -> Result<Vec<u8>, StreamingCkptError> {
    let mut bytes = Vec::new();
    ciborium::into_writer(value, &mut bytes)
        .map_err(|e| StreamingCkptError::Cbor(e.to_string()))?;
    Ok(bytes)
}

fn aligned_tile_bytes(tile_bytes: usize, arena_bytes: usize) -> usize {
    let capped = tile_bytes.min(arena_bytes).max(MIN_TILE_BYTES);
    // Align to 16 bytes so every non-final tile boundary is divisible by 1, 2, 4, 8, and 16.
    (capped & !15usize).max(MIN_TILE_BYTES)
}

fn effective_worker_count(cfg: &StreamingCheckpointerConfig, tile_size: usize, jobs: usize) -> usize {
    if jobs <= 1 {
        return 1;
    }
    if debug_config().backend_override == BackendOverride::ScalarOnly {
        return 1;
    }
    let arena_bytes = cfg.arena_mb.saturating_mul(1024 * 1024);
    // Reserve ~2x tile_size working space per active worker (base decode + compressed output).
    let max_by_arena = (arena_bytes / tile_size.saturating_mul(2).max(1)).max(1);
    cfg.worker_threads.min(max_by_arena).min(jobs).max(1)
}

fn parse_step_manifest_filename(name: &str) -> Option<u64> {
    let mid = name.strip_prefix("s2_")?.strip_suffix(".manifest.cbor")?;
    if mid.is_empty() || !mid.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    mid.parse::<u64>().ok()
}

fn validate_manifest_structure(manifest: &StreamingStepManifest) -> Result<(), StreamingCkptError> {
    if manifest.version != STREAMING_MANIFEST_VERSION {
        return Err(StreamingCkptError::Integrity(format!(
            "unsupported streaming manifest version {} (expected {STREAMING_MANIFEST_VERSION})",
            manifest.version
        )));
    }
    validate_path_component("run_id", &manifest.run_id)?;
    validate_path_component("branch", &manifest.branch)?;

    let expected_digest = manifest.manifest_blake3.ok_or_else(|| {
        StreamingCkptError::Integrity("manifest is missing manifest_blake3 digest".into())
    })?;
    let actual_digest = manifest.compute_manifest_blake3()?;
    if actual_digest != expected_digest {
        return Err(StreamingCkptError::Integrity(format!(
            "manifest BLAKE3 mismatch for step {}: expected {}, got {}",
            manifest.step,
            hex::encode(expected_digest),
            hex::encode(actual_digest)
        )));
    }

    if manifest.is_base {
        if manifest.base_step != manifest.step {
            return Err(StreamingCkptError::Integrity(format!(
                "base step {} has mismatched base_step {}",
                manifest.step, manifest.base_step
            )));
        }
        if manifest.base_manifest_blake3.is_some() {
            return Err(StreamingCkptError::Integrity(format!(
                "base step {} must not specify base_manifest_blake3",
                manifest.step
            )));
        }
    } else {
        let base_digest = manifest.base_manifest_blake3.ok_or_else(|| {
            StreamingCkptError::Integrity(format!(
                "delta step {} is missing base_manifest_blake3",
                manifest.step
            ))
        })?;
        if base_digest == expected_digest {
            return Err(StreamingCkptError::Integrity(format!(
                "delta step {} references its own manifest digest",
                manifest.step
            )));
        }
    }

    let mut by_name: HashMap<&str, &StreamingTensorRecord> =
        HashMap::with_capacity(manifest.tensors.len());
    for t in &manifest.tensors {
        if t.name.is_empty() {
            return Err(StreamingCkptError::Integrity(
                "manifest contains tensor with empty name".into(),
            ));
        }
        if by_name.insert(t.name.as_str(), t).is_some() {
            return Err(StreamingCkptError::Integrity(format!(
                "manifest contains duplicate tensor '{}'",
                t.name
            )));
        }
        let elem_count = t
            .shape
            .iter()
            .try_fold(1usize, |acc, &d| acc.checked_mul(d))
            .ok_or_else(|| {
                StreamingCkptError::Integrity(format!("shape overflow for tensor '{}'", t.name))
            })?;
        let expected_bytes = (elem_count as u64)
            .checked_mul(t.dtype.elem_bytes() as u64)
            .ok_or_else(|| {
                StreamingCkptError::Integrity(format!(
                    "byte-length overflow for tensor '{}'",
                    t.name
                ))
            })?;
        if t.raw_len != expected_bytes {
            return Err(StreamingCkptError::Integrity(format!(
                "tensor '{}' raw_len {} does not match shape*dtype ({expected_bytes} bytes)",
                t.name, t.raw_len
            )));
        }
    }

    for t in &manifest.tensors {
        if let Some(ref target_name) = t.tied_to {
            if !t.tiles.is_empty() {
                return Err(StreamingCkptError::Integrity(format!(
                    "tied tensor '{}' must not carry tile records",
                    t.name
                )));
            }
            let target = by_name.get(target_name.as_str()).ok_or_else(|| {
                StreamingCkptError::Integrity(format!(
                    "tied tensor '{}' points to missing canonical tensor '{}'",
                    t.name, target_name
                ))
            })?;
            if target.tied_to.is_some() {
                return Err(StreamingCkptError::Integrity(format!(
                    "tied tensor '{}' points to another tied tensor '{}'",
                    t.name, target_name
                )));
            }
            if target.dtype != t.dtype
                || target.shape != t.shape
                || target.raw_len != t.raw_len
                || target.raw_blake3 != t.raw_blake3
            {
                return Err(StreamingCkptError::Integrity(format!(
                    "tied tensor '{}' metadata does not match canonical tensor '{}'",
                    t.name, target_name
                )));
            }
        } else {
            let mut offset = 0u64;
            for (idx, tile) in t.tiles.iter().enumerate() {
                if tile.tile_index as usize != idx {
                    return Err(StreamingCkptError::Integrity(format!(
                        "tensor '{}' tile index {} out of order (expected {idx})",
                        t.name, tile.tile_index
                    )));
                }
                if tile.raw_offset != offset {
                    return Err(StreamingCkptError::Integrity(format!(
                        "tensor '{}' tile {idx} offset {} != expected {offset}",
                        t.name, tile.raw_offset
                    )));
                }
                if tile.raw_len == 0 {
                    return Err(StreamingCkptError::Integrity(format!(
                        "tensor '{}' tile {idx} has raw_len 0",
                        t.name
                    )));
                }
                if tile.encoding == DeltaEncoding::IdenticalToBase {
                    if manifest.is_base {
                        return Err(StreamingCkptError::Integrity(format!(
                            "base step tensor '{}' tile {idx} cannot use IdenticalToBase",
                            t.name
                        )));
                    }
                    if tile.blob_hash.is_some() {
                        return Err(StreamingCkptError::Integrity(format!(
                            "IdenticalToBase tile {idx} of '{}' must not specify blob_hash",
                            t.name
                        )));
                    }
                } else if tile.blob_hash.is_none() {
                    return Err(StreamingCkptError::Integrity(format!(
                        "non-identical tile {idx} of '{}' is missing blob_hash",
                        t.name
                    )));
                }
                offset = offset.checked_add(tile.raw_len as u64).ok_or_else(|| {
                    StreamingCkptError::Integrity(format!(
                        "tile offset overflow in tensor '{}'",
                        t.name
                    ))
                })?;
            }
            if offset != t.raw_len {
                return Err(StreamingCkptError::Integrity(format!(
                    "tensor '{}' tile coverage ({offset}) != raw_len ({})",
                    t.name, t.raw_len
                )));
            }
        }
    }

    Ok(())
}

fn read_verified_manifest_file(
    path: &Path,
    expected_digest: Option<[u8; 32]>,
) -> Result<StreamingStepManifest, StreamingCkptError> {
    let meta = fs::metadata(path)?;
    if meta.len() > MAX_MANIFEST_BYTES {
        return Err(StreamingCkptError::Integrity(format!(
            "manifest '{}' exceeds maximum allowed size ({} > {MAX_MANIFEST_BYTES})",
            path.display(),
            meta.len()
        )));
    }
    let bytes = fs::read(path)?;
    let manifest: StreamingStepManifest = decode_cbor_exact(&bytes)?;
    validate_manifest_structure(&manifest)?;
    if let Some(exp) = expected_digest {
        if manifest.manifest_blake3 != Some(exp) {
            return Err(StreamingCkptError::Integrity(format!(
                "immutable manifest '{}' digest mismatch: expected {}",
                path.display(),
                hex::encode(exp)
            )));
        }
    }
    Ok(manifest)
}

fn resolve_canonical_tensor<'a>(
    manifest: &'a StreamingStepManifest,
    name: &str,
) -> Result<Option<&'a StreamingTensorRecord>, StreamingCkptError> {
    let Some(t) = manifest.tensors.iter().find(|t| t.name == name) else {
        return Ok(None);
    };
    if let Some(ref canon_name) = t.tied_to {
        let canon = manifest
            .tensors
            .iter()
            .find(|c| c.name == *canon_name)
            .ok_or_else(|| {
                StreamingCkptError::Integrity(format!(
                    "tied tensor '{}' references missing canonical tensor '{canon_name}'",
                    t.name
                ))
            })?;
        if canon.tied_to.is_some() {
            return Err(StreamingCkptError::Integrity(format!(
                "chained tied_to detected: '{}' -> '{canon_name}'",
                t.name
            )));
        }
        Ok(Some(canon))
    } else {
        Ok(Some(t))
    }
}

fn decode_standalone_base_tile(
    store: &dyn TileBlobStore,
    dtype: Dtype,
    tile: &StreamingTileRecord,
    tensor_name: &str,
) -> Result<Vec<u8>, StreamingCkptError> {
    if tile.encoding == DeltaEncoding::IdenticalToBase {
        return Err(StreamingCkptError::Integrity(format!(
            "base tile {} of '{tensor_name}' cannot have IdenticalToBase encoding",
            tile.tile_index
        )));
    }
    let hash = tile.blob_hash.ok_or_else(|| {
        StreamingCkptError::Integrity(format!(
            "base tile {} of '{tensor_name}' is missing blob_hash",
            tile.tile_index
        ))
    })?;
    let compressed = store.get_blob(&hash)?;
    let raw = decode_delta_bytes(dtype, tile.encoding, &compressed, None, tile.raw_len as usize)?;
    if raw.len() != tile.raw_len as usize {
        return Err(StreamingCkptError::Integrity(format!(
            "base tile {} of '{tensor_name}' decoded {} bytes, expected {}",
            tile.tile_index,
            raw.len(),
            tile.raw_len
        )));
    }
    let actual_hash = *blake3::hash(&raw).as_bytes();
    if actual_hash != tile.raw_blake3 {
        return Err(StreamingCkptError::Integrity(format!(
            "base tile {} of '{tensor_name}' BLAKE3 mismatch",
            tile.tile_index
        )));
    }
    Ok(raw)
}

fn find_matching_base_tile<'a>(
    base_manifest: &'a StreamingStepManifest,
    tensor_name: &str,
    dtype: Dtype,
    tile_index: u32,
    raw_offset: u64,
    raw_len: u32,
) -> Result<Option<&'a StreamingTileRecord>, StreamingCkptError> {
    let Some(base_tensor) = resolve_canonical_tensor(base_manifest, tensor_name)? else {
        return Ok(None);
    };
    if base_tensor.dtype != dtype {
        return Ok(None);
    }
    let Some(base_tile) = base_tensor.tiles.get(tile_index as usize) else {
        return Ok(None);
    };
    if base_tile.raw_offset == raw_offset && base_tile.raw_len == raw_len {
        Ok(Some(base_tile))
    } else {
        Ok(None)
    }
}

fn decode_step_tile(
    store: &dyn TileBlobStore,
    manifest: &StreamingStepManifest,
    base_manifest: Option<&StreamingStepManifest>,
    tensor_name: &str,
    dtype: Dtype,
    tile: &StreamingTileRecord,
) -> Result<Vec<u8>, StreamingCkptError> {
    let base_tile_raw: Option<Vec<u8>> = if let Some(bm) = base_manifest {
        if let Some(bt) = find_matching_base_tile(
            bm,
            tensor_name,
            dtype,
            tile.tile_index,
            tile.raw_offset,
            tile.raw_len,
        )? {
            Some(decode_standalone_base_tile(store, dtype, bt, tensor_name)?)
        } else {
            None
        }
    } else {
        None
    };

    let raw = if tile.encoding == DeltaEncoding::IdenticalToBase {
        if manifest.is_base {
            return Err(StreamingCkptError::Integrity(format!(
                "base step {} tensor '{tensor_name}' tile {} cannot be IdenticalToBase",
                manifest.step, tile.tile_index
            )));
        }
        base_tile_raw.ok_or_else(|| {
            StreamingCkptError::Integrity(format!(
                "delta step {} tensor '{tensor_name}' tile {} is IdenticalToBase but matching base tile was not found",
                manifest.step, tile.tile_index
            ))
        })?
    } else {
        let hash = tile.blob_hash.ok_or_else(|| {
            StreamingCkptError::Integrity(format!(
                "step {} tensor '{tensor_name}' tile {} is missing blob_hash",
                manifest.step, tile.tile_index
            ))
        })?;
        let compressed = store.get_blob(&hash)?;
        decode_delta_bytes(
            dtype,
            tile.encoding,
            &compressed,
            base_tile_raw.as_deref(),
            tile.raw_len as usize,
        )?
    };

    if raw.len() != tile.raw_len as usize {
        return Err(StreamingCkptError::Integrity(format!(
            "step {} tensor '{tensor_name}' tile {} decoded {} bytes, expected {}",
            manifest.step,
            tile.tile_index,
            raw.len(),
            tile.raw_len
        )));
    }
    let actual_blake3 = *blake3::hash(&raw).as_bytes();
    if actual_blake3 != tile.raw_blake3 {
        return Err(StreamingCkptError::Integrity(format!(
            "step {} tensor '{tensor_name}' tile {} BLAKE3 mismatch",
            manifest.step, tile.tile_index
        )));
    }
    Ok(raw)
}

struct TileEncodeJob<'a> {
    job_idx: usize,
    tensor_idx: usize,
    tensor_name: &'a str,
    dtype: Dtype,
    tile_index: u32,
    raw_offset: u64,
    cur_slice: &'a [u8],
    base_tile: Option<&'a StreamingTileRecord>,
}

struct TileEncodeOutput {
    tensor_idx: usize,
    record: StreamingTileRecord,
    compressed_len: u64,
    identical_skip_bytes: u64,
}

fn execute_tile_encode_job(
    store: &dyn TileBlobStore,
    zstd_level: i32,
    job: TileEncodeJob<'_>,
) -> Result<TileEncodeOutput, StreamingCkptError> {
    let raw_len_u32 = u32::try_from(job.cur_slice.len()).map_err(|_| {
        StreamingCkptError::InvalidArg(format!(
            "tile length {} exceeds u32::MAX",
            job.cur_slice.len()
        ))
    })?;
    let raw_blake3 = *blake3::hash(job.cur_slice).as_bytes();

    let base_raw = if let Some(bt) = job.base_tile {
        Some(decode_standalone_base_tile(
            store,
            job.dtype,
            bt,
            job.tensor_name,
        )?)
    } else {
        None
    };

    // Fast path: exact match against base tile skips encoding & CAS write entirely (0 bytes).
    if let Some(ref b) = base_raw {
        if b.as_slice() == job.cur_slice {
            return Ok(TileEncodeOutput {
                tensor_idx: job.tensor_idx,
                record: StreamingTileRecord {
                    tile_index: job.tile_index,
                    raw_offset: job.raw_offset,
                    raw_len: raw_len_u32,
                    encoding: DeltaEncoding::IdenticalToBase,
                    blob_hash: None,
                    raw_blake3,
                },
                compressed_len: 0,
                identical_skip_bytes: job.cur_slice.len() as u64,
            });
        }
    }

    let (encoding, compressed) = encode_delta_bytes(
        job.dtype,
        job.cur_slice,
        base_raw.as_deref(),
        zstd_level,
    )?;

    if encoding == DeltaEncoding::IdenticalToBase {
        if job.base_tile.is_none() {
            return Err(StreamingCkptError::Integrity(format!(
                "codec returned IdenticalToBase without a base tile for '{}' tile {}",
                job.tensor_name, job.tile_index
            )));
        }
        return Ok(TileEncodeOutput {
            tensor_idx: job.tensor_idx,
            record: StreamingTileRecord {
                tile_index: job.tile_index,
                raw_offset: job.raw_offset,
                raw_len: raw_len_u32,
                encoding: DeltaEncoding::IdenticalToBase,
                blob_hash: None,
                raw_blake3,
            },
            compressed_len: 0,
            identical_skip_bytes: job.cur_slice.len() as u64,
        });
    }

    let blob_hash = store.put_blob(&compressed)?;
    Ok(TileEncodeOutput {
        tensor_idx: job.tensor_idx,
        record: StreamingTileRecord {
            tile_index: job.tile_index,
            raw_offset: job.raw_offset,
            raw_len: raw_len_u32,
            encoding,
            blob_hash: Some(blob_hash),
            raw_blake3,
        },
        compressed_len: compressed.len() as u64,
        identical_skip_bytes: 0,
    })
}

struct CompactTileJob<'a> {
    job_idx: usize,
    tensor_idx: usize,
    tensor_name: &'a str,
    dtype: Dtype,
    tile: &'a StreamingTileRecord,
}

fn execute_compact_tile_job(
    store: &dyn TileBlobStore,
    orig_manifest: &StreamingStepManifest,
    base_manifest: &StreamingStepManifest,
    zstd_level: i32,
    job: CompactTileJob<'_>,
) -> Result<TileEncodeOutput, StreamingCkptError> {
    let raw = decode_step_tile(
        store,
        orig_manifest,
        Some(base_manifest),
        job.tensor_name,
        job.dtype,
        job.tile,
    )?;
    let (encoding, compressed) = encode_delta_bytes(job.dtype, &raw, None, zstd_level)?;
    if encoding == DeltaEncoding::IdenticalToBase {
        return Err(StreamingCkptError::Integrity(format!(
            "compaction produced IdenticalToBase for standalone base tensor '{}' tile {}",
            job.tensor_name, job.tile.tile_index
        )));
    }
    let blob_hash = store.put_blob(&compressed)?;
    Ok(TileEncodeOutput {
        tensor_idx: job.tensor_idx,
        record: StreamingTileRecord {
            tile_index: job.tile.tile_index,
            raw_offset: job.tile.raw_offset,
            raw_len: job.tile.raw_len,
            encoding,
            blob_hash: Some(blob_hash),
            raw_blake3: job.tile.raw_blake3,
        },
        compressed_len: compressed.len() as u64,
        identical_skip_bytes: 0,
    })
}

/// Streaming, arena-bounded, CAS-backed Base/Delta checkpointer.
pub struct StreamingDeltaCheckpointer {
    cfg: StreamingCheckpointerConfig,
    branch_dir: PathBuf,
    store: Arc<dyn TileBlobStore>,
    active_base: Option<StreamingStepManifest>,
    saves_since_base: usize,
    _lock: FileLock,
}

impl StreamingDeltaCheckpointer {
    /// Opens a streaming checkpointer backed by the on-disk [`CasBlobStore`].
    pub fn open(cfg: StreamingCheckpointerConfig) -> Result<Self, StreamingCkptError> {
        cfg.validate()?;
        let cas = CasBlobStore::open(cfg.cas_dir())?;
        Self::open_with_store(cfg, Arc::new(cas))
    }

    /// Opens a streaming checkpointer with an injected [`TileBlobStore`] backend
    /// (e.g., [`InMemoryTileBlobStore`] for zero-disk testing).
    pub fn open_with_store(
        cfg: StreamingCheckpointerConfig,
        store: Arc<dyn TileBlobStore>,
    ) -> Result<Self, StreamingCkptError> {
        cfg.validate()?;
        let branch_dir = cfg.branch_dir();
        fs::create_dir_all(branch_dir.join("steps").join("manifests"))?;
        let lock = FileLock::acquire_exclusive(&branch_dir.join(".streaming.lock"))?;

        let mut ckptr = Self {
            cfg,
            branch_dir,
            store,
            active_base: None,
            saves_since_base: 0,
            _lock: lock,
        };
        ckptr.recover_active_base_from_disk()?;

        record_event(
            "ckpt_v2",
            "open",
            format!(
                "run={} branch={} active_base={:?}",
                ckptr.cfg.run_id,
                ckptr.cfg.branch,
                ckptr.active_base.as_ref().map(|b| b.step)
            ),
            true,
        );
        Ok(ckptr)
    }

    /// Returns a reference to the active configuration.
    pub fn config(&self) -> &StreamingCheckpointerConfig {
        &self.cfg
    }

    /// Returns the branch directory path.
    pub fn branch_dir(&self) -> &Path {
        &self.branch_dir
    }

    /// Returns the step manifest path `steps/s2_{step:08}.manifest.cbor`.
    pub fn step_manifest_path(&self, step: u64) -> PathBuf {
        self.branch_dir
            .join("steps")
            .join(format!("s2_{step:08}.manifest.cbor"))
    }

    /// Returns the immutable manifest path `steps/manifests/{blake3}.manifest.cbor`.
    pub fn immutable_manifest_path(&self, digest: &[u8; 32]) -> PathBuf {
        self.branch_dir
            .join("steps")
            .join("manifests")
            .join(format!("{}.manifest.cbor", hex::encode(digest)))
    }

    /// Lists all committed streaming step numbers on this branch in ascending order.
    pub fn list_steps(&self) -> Result<Vec<u64>, StreamingCkptError> {
        let steps_dir = self.branch_dir.join("steps");
        if !steps_dir.exists() {
            return Ok(Vec::new());
        }
        let mut steps = Vec::new();
        for entry in fs::read_dir(&steps_dir)? {
            let entry = entry?;
            let fname = entry.file_name();
            if let Some(s) = fname.to_str().and_then(parse_step_manifest_filename) {
                steps.push(s);
            }
        }
        steps.sort_unstable();
        Ok(steps)
    }

    /// Loads and cryptographically verifies the manifest for `step`.
    pub fn load_step_manifest(&self, step: u64) -> Result<StreamingStepManifest, StreamingCkptError> {
        let path = self.step_manifest_path(step);
        let manifest = read_verified_manifest_file(&path, None)?;
        if manifest.step != step {
            return Err(StreamingCkptError::Integrity(format!(
                "manifest at '{}' declares step {} (expected {step})",
                path.display(),
                manifest.step
            )));
        }
        if manifest.run_id != self.cfg.run_id || manifest.branch != self.cfg.branch {
            return Err(StreamingCkptError::Integrity(format!(
                "manifest run/branch mismatch: got '{}/{}', expected '{}/{}'",
                manifest.run_id, manifest.branch, self.cfg.run_id, self.cfg.branch
            )));
        }
        Ok(manifest)
    }

    fn load_base_manifest_for(
        &self,
        manifest: &StreamingStepManifest,
    ) -> Result<Option<StreamingStepManifest>, StreamingCkptError> {
        if manifest.is_base {
            return Ok(None);
        }
        let base_digest = manifest.base_manifest_blake3.ok_or_else(|| {
            StreamingCkptError::Integrity(format!(
                "delta step {} is missing base_manifest_blake3",
                manifest.step
            ))
        })?;
        let imm_path = self.immutable_manifest_path(&base_digest);
        let base_manifest = read_verified_manifest_file(&imm_path, Some(base_digest))?;
        check_invariant(
            "ckpt_v2",
            base_manifest.is_base,
            "anchored base manifest must have is_base=true",
        )
        .map_err(StreamingCkptError::Integrity)?;
        if !base_manifest.is_base {
            return Err(StreamingCkptError::Integrity(format!(
                "anchored manifest {} for delta step {} is not a standalone base",
                hex::encode(base_digest),
                manifest.step
            )));
        }
        Ok(Some(base_manifest))
    }

    fn recover_active_base_from_disk(&mut self) -> Result<(), StreamingCkptError> {
        let steps = self.list_steps()?;
        let Some(&latest_step) = steps.last() else {
            return Ok(());
        };
        let latest = self.load_step_manifest(latest_step)?;
        if latest.is_base {
            self.active_base = Some(latest);
            self.saves_since_base = 1;
        } else if let Some(base) = self.load_base_manifest_for(&latest)? {
            let base_step = base.step;
            let count_since = steps.iter().filter(|&&s| s > base_step).count();
            self.active_base = Some(base);
            self.saves_since_base = count_since.saturating_add(1);
        }
        Ok(())
    }

    fn pin_owner(&self, step: u64) -> String {
        format!("{}:{}:{}", self.cfg.run_id, self.cfg.branch, step)
    }

    /// Saves a checkpoint step using L2-friendly tiled streaming compression, automatic tied-weight
    /// deduplication, `IdenticalToBase` 0-byte tile skipping, and CAS blob pinning.
    pub fn save_step(
        &mut self,
        step: u64,
        tensors: Vec<(String, Vec<usize>, Dtype, Vec<u8>)>,
        cursor: Option<StreamCursor>,
        metadata_json: String,
        force_base: bool,
    ) -> Result<StreamingStepManifest, StreamingCkptError> {
        // 1. Validate tensor names, shapes, and byte lengths up front.
        let mut seen_names: HashSet<&str> = HashSet::with_capacity(tensors.len());
        let mut total_raw_bytes = 0u64;
        for (name, shape, dtype, raw) in &tensors {
            if name.is_empty() {
                return Err(StreamingCkptError::InvalidArg(
                    "tensor name must not be empty".into(),
                ));
            }
            if !seen_names.insert(name.as_str()) {
                return Err(StreamingCkptError::InvalidArg(format!(
                    "duplicate tensor name '{name}'"
                )));
            }
            let elem_count = shape
                .iter()
                .try_fold(1usize, |acc, &d| acc.checked_mul(d))
                .ok_or_else(|| {
                    StreamingCkptError::InvalidArg(format!("shape overflow for tensor '{name}'"))
                })?;
            let expected_bytes = (elem_count as u64)
                .checked_mul(dtype.elem_bytes() as u64)
                .ok_or_else(|| {
                    StreamingCkptError::InvalidArg(format!(
                        "byte-length overflow for tensor '{name}'"
                    ))
                })?;
            if raw.len() as u64 != expected_bytes {
                return Err(StreamingCkptError::InvalidArg(format!(
                    "tensor '{name}' raw byte length {} does not match shape*dtype ({expected_bytes} bytes)",
                    raw.len()
                )));
            }
            total_raw_bytes = total_raw_bytes
                .checked_add(raw.len() as u64)
                .ok_or_else(|| {
                    StreamingCkptError::InvalidArg("total checkpoint raw bytes overflow".into())
                })?;
        }

        // 2. Decide Base vs O(1) Delta (re-saving active base step always remains Base).
        let is_base = force_base
            || self.active_base.is_none()
            || self.active_base.as_ref().map(|b| b.step) == Some(step)
            || self.saves_since_base >= self.cfg.base_interval;
        let base_manifest_ref = if is_base {
            None
        } else {
            self.active_base.as_ref()
        };

        // 3. Compute per-tensor hashes and detect tied weights within this step.
        let arena_bytes = self.cfg.arena_mb * 1024 * 1024;
        let tile_size = aligned_tile_bytes(self.cfg.tile_bytes, arena_bytes);

        let mut seen_weights: HashMap<[u8; 32], Vec<(Dtype, Vec<usize>, String)>> =
            HashMap::with_capacity(tensors.len());
        let mut tensor_records: Vec<StreamingTensorRecord> = Vec::with_capacity(tensors.len());
        let mut jobs: Vec<TileEncodeJob<'_>> = Vec::new();
        let mut tied_dedup_bytes = 0u64;

        for (tensor_idx, (name, shape, dtype, raw)) in tensors.iter().enumerate() {
            let raw_blake3 = *blake3::hash(raw).as_bytes();
            let raw_len_u64 = raw.len() as u64;

            let tied_target = if !raw.is_empty() {
                seen_weights.get(&raw_blake3).and_then(|candidates| {
                    candidates
                        .iter()
                        .find(|(d, s, _)| *d == *dtype && s == shape)
                        .map(|(_, _, canon_name)| canon_name.clone())
                })
            } else {
                None
            };

            if let Some(canon_name) = tied_target {
                tied_dedup_bytes = tied_dedup_bytes.saturating_add(raw_len_u64);
                tensor_records.push(StreamingTensorRecord {
                    name: name.clone(),
                    shape: shape.clone(),
                    dtype: *dtype,
                    raw_len: raw_len_u64,
                    raw_blake3,
                    tied_to: Some(canon_name),
                    tiles: Vec::new(),
                });
                continue;
            }

            if !raw.is_empty() {
                seen_weights
                    .entry(raw_blake3)
                    .or_default()
                    .push((*dtype, shape.clone(), name.clone()));
            }

            let num_tiles = if raw.is_empty() {
                0
            } else {
                raw.len().div_ceil(tile_size)
            };
            tensor_records.push(StreamingTensorRecord {
                name: name.clone(),
                shape: shape.clone(),
                dtype: *dtype,
                raw_len: raw_len_u64,
                raw_blake3,
                tied_to: None,
                tiles: Vec::with_capacity(num_tiles),
            });

            for tile_idx in 0..num_tiles {
                let start = tile_idx * tile_size;
                let end = (start + tile_size).min(raw.len());
                let cur_slice = &raw[start..end];
                let tile_index_u32 = u32::try_from(tile_idx).map_err(|_| {
                    StreamingCkptError::InvalidArg(format!(
                        "tensor '{name}' tile count exceeds u32::MAX"
                    ))
                })?;
                let raw_len_u32 = u32::try_from(cur_slice.len()).map_err(|_| {
                    StreamingCkptError::InvalidArg(format!(
                        "tile length {} exceeds u32::MAX",
                        cur_slice.len()
                    ))
                })?;

                let base_tile = if let Some(bm) = base_manifest_ref {
                    find_matching_base_tile(
                        bm,
                        name,
                        *dtype,
                        tile_index_u32,
                        start as u64,
                        raw_len_u32,
                    )?
                } else {
                    None
                };

                let job_idx = jobs.len();
                jobs.push(TileEncodeJob {
                    job_idx,
                    tensor_idx,
                    tensor_name: name.as_str(),
                    dtype: *dtype,
                    tile_index: tile_index_u32,
                    raw_offset: start as u64,
                    cur_slice,
                    base_tile,
                });
            }
        }

        // 4. Execute tile encode jobs across a bounded scoped worker pool (zero rayon).
        let outputs = self.run_encode_jobs(tile_size, jobs)?;

        let mut total_stored_bytes = 0u64;
        let mut identical_skip_bytes = 0u64;
        let mut unique_hashes: HashSet<[u8; 32]> = HashSet::new();

        for out in outputs {
            identical_skip_bytes = identical_skip_bytes.saturating_add(out.identical_skip_bytes);
            if let Some(h) = out.record.blob_hash {
                if unique_hashes.insert(h) {
                    total_stored_bytes = total_stored_bytes.saturating_add(out.compressed_len);
                }
            }
            tensor_records[out.tensor_idx].tiles.push(out.record);
        }

        for t in &mut tensor_records {
            t.tiles.sort_unstable_by_key(|r| r.tile_index);
        }

        // 5. Assemble and authenticate manifest.
        let (base_step, base_manifest_blake3) = if let Some(bm) = base_manifest_ref {
            (bm.step, bm.manifest_blake3)
        } else {
            (step, None)
        };

        let mut manifest = StreamingStepManifest {
            version: STREAMING_MANIFEST_VERSION,
            run_id: self.cfg.run_id.clone(),
            branch: self.cfg.branch.clone(),
            step,
            is_base,
            base_step,
            base_manifest_blake3,
            manifest_blake3: None,
            cursor,
            metadata_json,
            tensors: tensor_records,
            total_raw_bytes,
            total_stored_bytes,
            tied_dedup_bytes,
            identical_skip_bytes,
        };
        let digest = manifest.compute_manifest_blake3()?;
        manifest.manifest_blake3 = Some(digest);

        check_invariant(
            "ckpt_v2",
            !manifest.is_base || manifest.identical_skip_bytes == 0,
            "base step must have identical_skip_bytes == 0",
        )
        .map_err(StreamingCkptError::Integrity)?;
        validate_manifest_structure(&manifest)?;

        // 6. Failpoint before pinning/committing manifests (leaves zero committed artifacts on error).
        check_failpoint("ckpt_v2.save.before_commit").map_err(StreamingCkptError::Failpoint)?;

        // 7. Pin all referenced CAS blobs to "{run_id}:{branch}:{step}", then commit manifests atomically.
        let owner = self.pin_owner(step);
        for hash in &unique_hashes {
            self.store.pin_blob(hash, &owner)?;
        }

        let manifest_bytes = encode_cbor(&manifest)?;
        let imm_path = self.immutable_manifest_path(&digest);
        let step_path = self.step_manifest_path(step);
        atomic_write_bytes(&imm_path, &manifest_bytes)?;
        atomic_write_bytes(&step_path, &manifest_bytes)?;

        if is_base {
            self.active_base = Some(manifest.clone());
            self.saves_since_base = 1;
        } else {
            self.saves_since_base = self.saves_since_base.saturating_add(1);
        }

        record_event(
            "ckpt_v2",
            "save_step",
            format!(
                "step={} is_base={} raw={} stored={} tied_dedup={} identical_skip={}",
                step,
                is_base,
                manifest.total_raw_bytes,
                manifest.total_stored_bytes,
                manifest.tied_dedup_bytes,
                manifest.identical_skip_bytes
            ),
            true,
        );
        Ok(manifest)
    }

    fn run_encode_jobs<'a>(
        &self,
        tile_size: usize,
        jobs: Vec<TileEncodeJob<'a>>,
    ) -> Result<Vec<TileEncodeOutput>, StreamingCkptError> {
        let total = jobs.len();
        if total == 0 {
            return Ok(Vec::new());
        }
        let num_workers = effective_worker_count(&self.cfg, tile_size, total);
        let zstd_level = self.cfg.zstd_level;
        let store = self.store.as_ref();

        if num_workers <= 1 {
            let mut out = Vec::with_capacity(total);
            for job in jobs {
                out.push(execute_tile_encode_job(store, zstd_level, job)?);
            }
            return Ok(out);
        }

        let results: Mutex<Vec<Option<TileEncodeOutput>>> =
            Mutex::new((0..total).map(|_| None).collect());
        let first_err: Mutex<Option<StreamingCkptError>> = Mutex::new(None);
        let cancel = AtomicBool::new(false);

        std::thread::scope(|scope| {
            let (tx, rx) = bounded::<TileEncodeJob<'a>>(num_workers * 2);

            for _ in 0..num_workers {
                let rx_clone = rx.clone();
                let results_ref = &results;
                let err_ref = &first_err;
                let cancel_ref = &cancel;
                scope.spawn(move || {
                    while let Ok(job) = rx_clone.recv() {
                        if cancel_ref.load(Ordering::Acquire) {
                            break;
                        }
                        let idx = job.job_idx;
                        match execute_tile_encode_job(store, zstd_level, job) {
                            Ok(output) => {
                                let mut slots =
                                    results_ref.lock().unwrap_or_else(|e| e.into_inner());
                                slots[idx] = Some(output);
                            }
                            Err(err) => {
                                cancel_ref.store(true, Ordering::Release);
                                let mut guard = err_ref.lock().unwrap_or_else(|e| e.into_inner());
                                if guard.is_none() {
                                    *guard = Some(err);
                                }
                                break;
                            }
                        }
                    }
                });
            }
            drop(rx);

            for job in jobs {
                if cancel.load(Ordering::Acquire) {
                    break;
                }
                if tx.send(job).is_err() {
                    break;
                }
            }
            drop(tx);
        });

        if let Some(err) = first_err.into_inner().unwrap_or_else(|e| e.into_inner()) {
            return Err(err);
        }

        let slots = results.into_inner().unwrap_or_else(|e| e.into_inner());
        let mut out = Vec::with_capacity(total);
        for (idx, slot) in slots.into_iter().enumerate() {
            let item = slot.ok_or_else(|| {
                StreamingCkptError::Integrity(format!(
                    "worker pool did not produce result for tile job {idx}"
                ))
            })?;
            out.push(item);
        }
        Ok(out)
    }

    fn run_compact_jobs<'a>(
        &self,
        tile_size: usize,
        orig_manifest: &StreamingStepManifest,
        base_manifest: &StreamingStepManifest,
        jobs: Vec<CompactTileJob<'a>>,
    ) -> Result<Vec<TileEncodeOutput>, StreamingCkptError> {
        let total = jobs.len();
        if total == 0 {
            return Ok(Vec::new());
        }
        let num_workers = effective_worker_count(&self.cfg, tile_size, total);
        let zstd_level = self.cfg.zstd_level;
        let store = self.store.as_ref();

        if num_workers <= 1 {
            let mut out = Vec::with_capacity(total);
            for job in jobs {
                out.push(execute_compact_tile_job(
                    store,
                    orig_manifest,
                    base_manifest,
                    zstd_level,
                    job,
                )?);
            }
            return Ok(out);
        }

        let results: Mutex<Vec<Option<TileEncodeOutput>>> =
            Mutex::new((0..total).map(|_| None).collect());
        let first_err: Mutex<Option<StreamingCkptError>> = Mutex::new(None);
        let cancel = AtomicBool::new(false);

        std::thread::scope(|scope| {
            let (tx, rx) = bounded::<CompactTileJob<'a>>(num_workers * 2);

            for _ in 0..num_workers {
                let rx_clone = rx.clone();
                let results_ref = &results;
                let err_ref = &first_err;
                let cancel_ref = &cancel;
                scope.spawn(move || {
                    while let Ok(job) = rx_clone.recv() {
                        if cancel_ref.load(Ordering::Acquire) {
                            break;
                        }
                        let idx = job.job_idx;
                        match execute_compact_tile_job(
                            store,
                            orig_manifest,
                            base_manifest,
                            zstd_level,
                            job,
                        ) {
                            Ok(output) => {
                                let mut slots =
                                    results_ref.lock().unwrap_or_else(|e| e.into_inner());
                                slots[idx] = Some(output);
                            }
                            Err(err) => {
                                cancel_ref.store(true, Ordering::Release);
                                let mut guard = err_ref.lock().unwrap_or_else(|e| e.into_inner());
                                if guard.is_none() {
                                    *guard = Some(err);
                                }
                                break;
                            }
                        }
                    }
                });
            }
            drop(rx);

            for job in jobs {
                if cancel.load(Ordering::Acquire) {
                    break;
                }
                if tx.send(job).is_err() {
                    break;
                }
            }
            drop(tx);
        });

        if let Some(err) = first_err.into_inner().unwrap_or_else(|e| e.into_inner()) {
            return Err(err);
        }

        let slots = results.into_inner().unwrap_or_else(|e| e.into_inner());
        let mut out = Vec::with_capacity(total);
        for (idx, slot) in slots.into_iter().enumerate() {
            let item = slot.ok_or_else(|| {
                StreamingCkptError::Integrity(format!(
                    "worker pool did not produce result for compaction tile job {idx}"
                ))
            })?;
            out.push(item);
        }
        Ok(out)
    }

    /// Streams a committed checkpoint step tile-by-tile directly into caller-provided `on_tile`
    /// with full per-tile and per-tensor BLAKE3 verification and zero full-checkpoint RAM spike.
    pub fn restore_step_into<F>(
        &self,
        step: u64,
        mut on_tile: F,
    ) -> Result<StreamingStepManifest, StreamingCkptError>
    where
        F: FnMut(&str, Dtype, &[usize], u64, &[u8]) -> Result<(), StreamingCkptError>,
    {
        check_failpoint("ckpt_v2.restore.before_read").map_err(StreamingCkptError::Failpoint)?;
        let manifest = self.load_step_manifest(step)?;
        let base_manifest = self.load_base_manifest_for(&manifest)?;
        let store = self.store.as_ref();

        for tensor in &manifest.tensors {
            let source_tensor = if let Some(ref canon_name) = tensor.tied_to {
                manifest
                    .tensors
                    .iter()
                    .find(|c| c.name == *canon_name)
                    .ok_or_else(|| {
                        StreamingCkptError::Integrity(format!(
                            "tied tensor '{}' references missing canonical tensor '{canon_name}'",
                            tensor.name
                        ))
                    })?
            } else {
                tensor
            };

            let mut tensor_hasher = blake3::Hasher::new();
            let mut written = 0u64;

            if source_tensor.tiles.is_empty() {
                if tensor.raw_len != 0 {
                    return Err(StreamingCkptError::Integrity(format!(
                        "tensor '{}' has 0 tiles but raw_len {}",
                        tensor.name, tensor.raw_len
                    )));
                }
                on_tile(&tensor.name, tensor.dtype, &tensor.shape, 0, &[])?;
            } else {
                for tile in &source_tensor.tiles {
                    let tile_raw = decode_step_tile(
                        store,
                        &manifest,
                        base_manifest.as_ref(),
                        &source_tensor.name,
                        source_tensor.dtype,
                        tile,
                    )?;
                    tensor_hasher.update(&tile_raw);
                    written = written.checked_add(tile_raw.len() as u64).ok_or_else(|| {
                        StreamingCkptError::Integrity(format!(
                            "restored byte counter overflow for '{}'",
                            tensor.name
                        ))
                    })?;
                    on_tile(
                        &tensor.name,
                        tensor.dtype,
                        &tensor.shape,
                        tile.raw_offset,
                        &tile_raw,
                    )?;
                }
            }

            check_invariant(
                "ckpt_v2",
                written == tensor.raw_len,
                "restored byte count must equal tensor raw_len",
            )
            .map_err(StreamingCkptError::Integrity)?;

            let actual_tensor_blake3 = *tensor_hasher.finalize().as_bytes();
            if actual_tensor_blake3 != tensor.raw_blake3 {
                return Err(StreamingCkptError::Integrity(format!(
                    "tensor '{}' whole-tensor BLAKE3 mismatch after streaming restore",
                    tensor.name
                )));
            }
        }

        record_event(
            "ckpt_v2",
            "restore_step_into",
            format!("step={} tensors={}", step, manifest.tensors.len()),
            true,
        );
        Ok(manifest)
    }

    /// Convenience helper restoring an entire step into owned `Vec<u8>` buffers via
    /// [`Self::restore_step_into`].
    pub fn restore_step_vec(
        &self,
        step: u64,
    ) -> Result<(StreamingStepManifest, Vec<(String, Vec<usize>, Dtype, Vec<u8>)>), StreamingCkptError>
    {
        let mut buffers: HashMap<String, (Vec<usize>, Dtype, Vec<u8>)> = HashMap::new();

        let manifest = self.restore_step_into(step, |name, dtype, shape, offset, tile_bytes| {
            let entry = buffers
                .entry(name.to_string())
                .or_insert_with(|| (shape.to_vec(), dtype, Vec::new()));
            let end = (offset as usize)
                .checked_add(tile_bytes.len())
                .ok_or_else(|| {
                    StreamingCkptError::Integrity(format!(
                        "tile slice overflow for tensor '{name}'"
                    ))
                })?;
            if entry.2.len() < end {
                entry.2.resize(end, 0);
            }
            if !tile_bytes.is_empty() {
                entry.2[offset as usize..end].copy_from_slice(tile_bytes);
            }
            Ok(())
        })?;

        let mut restored = Vec::with_capacity(manifest.tensors.len());
        for t in &manifest.tensors {
            let (shape, dtype, bytes) = buffers.remove(&t.name).ok_or_else(|| {
                StreamingCkptError::Integrity(format!(
                    "tensor '{}' was not emitted during restore_step_into",
                    t.name
                ))
            })?;
            restored.push((t.name.clone(), shape, dtype, bytes));
        }
        Ok((manifest, restored))
    }

    /// Materializes a Delta checkpoint step into a standalone Base checkpoint step without loading
    /// the full checkpoint into RAM, atomically swapping the step manifest and unpinning obsolete
    /// delta-only blobs so [`Self::gc_unreferenced_blobs`] can reclaim them.
    pub fn compact_step_to_base(
        &mut self,
        step: u64,
    ) -> Result<StreamingStepManifest, StreamingCkptError> {
        let orig = self.load_step_manifest(step)?;
        if orig.is_base {
            record_event(
                "ckpt_v2",
                "compact_step_to_base",
                format!("step={step} already_base=true"),
                true,
            );
            return Ok(orig);
        }

        let base_manifest = self.load_base_manifest_for(&orig)?.ok_or_else(|| {
            StreamingCkptError::Integrity(format!(
                "missing anchored base manifest for delta step {step}"
            ))
        })?;

        let arena_bytes = self.cfg.arena_mb * 1024 * 1024;
        let tile_size = aligned_tile_bytes(self.cfg.tile_bytes, arena_bytes);

        let mut new_tensors: Vec<StreamingTensorRecord> = Vec::with_capacity(orig.tensors.len());
        let mut jobs: Vec<CompactTileJob<'_>> = Vec::new();
        let mut tied_dedup_bytes = 0u64;

        for (tensor_idx, t) in orig.tensors.iter().enumerate() {
            if let Some(ref canon) = t.tied_to {
                tied_dedup_bytes = tied_dedup_bytes.saturating_add(t.raw_len);
                new_tensors.push(StreamingTensorRecord {
                    name: t.name.clone(),
                    shape: t.shape.clone(),
                    dtype: t.dtype,
                    raw_len: t.raw_len,
                    raw_blake3: t.raw_blake3,
                    tied_to: Some(canon.clone()),
                    tiles: Vec::new(),
                });
            } else {
                new_tensors.push(StreamingTensorRecord {
                    name: t.name.clone(),
                    shape: t.shape.clone(),
                    dtype: t.dtype,
                    raw_len: t.raw_len,
                    raw_blake3: t.raw_blake3,
                    tied_to: None,
                    tiles: Vec::with_capacity(t.tiles.len()),
                });
                for tile in &t.tiles {
                    let job_idx = jobs.len();
                    jobs.push(CompactTileJob {
                        job_idx,
                        tensor_idx,
                        tensor_name: t.name.as_str(),
                        dtype: t.dtype,
                        tile,
                    });
                }
            }
        }

        let outputs = self.run_compact_jobs(tile_size, &orig, &base_manifest, jobs)?;

        let mut total_stored_bytes = 0u64;
        let mut unique_hashes: HashSet<[u8; 32]> = HashSet::new();
        for out in outputs {
            if let Some(h) = out.record.blob_hash {
                if unique_hashes.insert(h) {
                    total_stored_bytes = total_stored_bytes.saturating_add(out.compressed_len);
                }
            }
            new_tensors[out.tensor_idx].tiles.push(out.record);
        }
        for t in &mut new_tensors {
            t.tiles.sort_unstable_by_key(|r| r.tile_index);
        }

        let mut compacted = StreamingStepManifest {
            version: STREAMING_MANIFEST_VERSION,
            run_id: orig.run_id.clone(),
            branch: orig.branch.clone(),
            step: orig.step,
            is_base: true,
            base_step: orig.step,
            base_manifest_blake3: None,
            manifest_blake3: None,
            cursor: orig.cursor.clone(),
            metadata_json: orig.metadata_json.clone(),
            tensors: new_tensors,
            total_raw_bytes: orig.total_raw_bytes,
            total_stored_bytes,
            tied_dedup_bytes,
            identical_skip_bytes: 0,
        };
        let digest = compacted.compute_manifest_blake3()?;
        compacted.manifest_blake3 = Some(digest);

        check_invariant(
            "ckpt_v2",
            compacted.is_base && compacted.identical_skip_bytes == 0,
            "compacted base manifest must have is_base=true and identical_skip_bytes=0",
        )
        .map_err(StreamingCkptError::Integrity)?;
        validate_manifest_structure(&compacted)?;

        // Failpoint before swapping manifests or rotating blob pins.
        check_failpoint("ckpt_v2.compact.before_swap").map_err(StreamingCkptError::Failpoint)?;

        let owner = self.pin_owner(step);
        let staging_owner = format!("{owner}:compact");
        for hash in &unique_hashes {
            self.store.pin_blob(hash, &staging_owner)?;
        }

        let manifest_bytes = encode_cbor(&compacted)?;
        atomic_write_bytes(&self.immutable_manifest_path(&digest), &manifest_bytes)?;
        atomic_write_bytes(&self.step_manifest_path(step), &manifest_bytes)?;

        // Rotate pins: release old delta-only pins while staging_owner protects all new blobs.
        let _ = self.store.unpin_owner(&owner)?;
        for hash in &unique_hashes {
            self.store.pin_blob(hash, &owner)?;
        }
        let _ = self.store.unpin_owner(&staging_owner)?;

        if self.active_base.as_ref().map_or(true, |b| step >= b.step) {
            self.active_base = Some(compacted.clone());
            self.saves_since_base = 1;
        }

        record_event(
            "ckpt_v2",
            "compact_step_to_base",
            format!(
                "step={} stored={} tied_dedup={}",
                step, compacted.total_stored_bytes, compacted.tied_dedup_bytes
            ),
            true,
        );
        Ok(compacted)
    }

    /// Garbage-collects all unpinned blobs from the underlying CAS blob store.
    pub fn gc_unreferenced_blobs(&self) -> Result<usize, StreamingCkptError> {
        let removed = self.store.gc_unreferenced()?;
        record_event(
            "ckpt_v2",
            "gc_unreferenced_blobs",
            format!("removed={removed}"),
            true,
        );
        Ok(removed)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use epochfork_core::debug::{clear_failpoint, register_failpoint, FailpointAction};
    use std::sync::atomic::AtomicU64;
    use std::sync::OnceLock;

    // Serializes tests that arm global failpoints against concurrent read-only tests.
    fn failpoint_test_lock() -> &'static RwLock<()> {
        static LOCK: OnceLock<RwLock<()>> = OnceLock::new();
        LOCK.get_or_init(|| RwLock::new(()))
    }

    struct FailpointGuard(&'static str);

    impl Drop for FailpointGuard {
        fn drop(&mut self) {
            clear_failpoint(self.0);
        }
    }

    fn temp_dir(name: &str) -> PathBuf {
        static SEQ: AtomicU64 = AtomicU64::new(1);
        let id = SEQ.fetch_add(1, Ordering::Relaxed);
        let p = std::env::temp_dir().join(format!(
            "epochfork_streaming_ckpt_{}_{}_{}",
            name,
            std::process::id(),
            id
        ));
        let _ = fs::remove_dir_all(&p);
        fs::create_dir_all(&p).unwrap();
        p
    }

    fn bf16_bytes(count: usize, seed: u16) -> Vec<u8> {
        let mut out = Vec::with_capacity(count * 2);
        for i in 0..count {
            let v = ((i as f32 * 0.017 + seed as f32 * 0.1).sin()) * 0.75;
            let bf = (v.to_bits() >> 16) as u16;
            out.extend_from_slice(&bf.to_le_bytes());
        }
        out
    }

    fn fp32_bytes(count: usize, seed: f32) -> Vec<u8> {
        let mut out = Vec::with_capacity(count * 4);
        for i in 0..count {
            let v = ((i as f32 * 0.013).cos()) * 0.25 + seed;
            out.extend_from_slice(&v.to_le_bytes());
        }
        out
    }

    #[test]
    fn config_validation_accepts_default_and_rejects_bad_values() {
        let _rl = failpoint_test_lock().read().unwrap();
        assert!(StreamingCheckpointerConfig::default().validate().is_ok());

        let mut bad = StreamingCheckpointerConfig::default();
        bad.root_dir = PathBuf::new();
        assert!(matches!(bad.validate(), Err(StreamingCkptError::InvalidArg(_))));

        let mut bad_run = StreamingCheckpointerConfig::default();
        bad_run.run_id = "../escape".into();
        assert!(matches!(
            bad_run.validate(),
            Err(StreamingCkptError::PathSafety(_))
        ));

        let mut bad_branch = StreamingCheckpointerConfig::default();
        bad_branch.branch = "CON".into();
        assert!(matches!(
            bad_branch.validate(),
            Err(StreamingCkptError::PathSafety(_))
        ));

        let mut bad_arena = StreamingCheckpointerConfig::default();
        bad_arena.arena_mb = 0;
        assert!(matches!(
            bad_arena.validate(),
            Err(StreamingCkptError::InvalidArg(_))
        ));

        let mut bad_tile = StreamingCheckpointerConfig::default();
        bad_tile.tile_bytes = 8;
        assert!(matches!(
            bad_tile.validate(),
            Err(StreamingCkptError::InvalidArg(_))
        ));

        let mut tile_gt_arena = StreamingCheckpointerConfig::default();
        tile_gt_arena.arena_mb = 1;
        tile_gt_arena.tile_bytes = 2 * 1024 * 1024;
        assert!(matches!(
            tile_gt_arena.validate(),
            Err(StreamingCkptError::InvalidArg(_))
        ));

        let mut bad_workers = StreamingCheckpointerConfig::default();
        bad_workers.worker_threads = 0;
        assert!(matches!(
            bad_workers.validate(),
            Err(StreamingCkptError::InvalidArg(_))
        ));

        let mut bad_interval = StreamingCheckpointerConfig::default();
        bad_interval.base_interval = 0;
        assert!(matches!(
            bad_interval.validate(),
            Err(StreamingCkptError::InvalidArg(_))
        ));

        let mut bad_zstd = StreamingCheckpointerConfig::default();
        bad_zstd.zstd_level = 99;
        assert!(matches!(
            bad_zstd.validate(),
            Err(StreamingCkptError::InvalidArg(_))
        ));
    }

    #[test]
    fn tied_weight_dedup_stores_zero_bytes_and_restores_identically() {
        let _rl = failpoint_test_lock().read().unwrap();
        let dir = temp_dir("tied_dedup");
        let mut cfg = StreamingCheckpointerConfig::new(&dir, "tied_run", "main");
        cfg.tile_bytes = 512;
        cfg.worker_threads = 2;

        let mut ckptr = StreamingDeltaCheckpointer::open(cfg).unwrap();
        let embed = bf16_bytes(1024, 1); // 2048 bytes (4 tiles of 512B)
        let other = fp32_bytes(256, 0.5); // 1024 bytes (2 tiles of 512B)

        let m0 = ckptr
            .save_step(
                0,
                vec![
                    ("embed.weight".into(), vec![32, 32], Dtype::Bf16, embed.clone()),
                    ("lm_head.weight".into(), vec![32, 32], Dtype::Bf16, embed.clone()),
                    ("norm.weight".into(), vec![256], Dtype::Fp32, other.clone()),
                ],
                None,
                "{\"step\":0}".into(),
                true,
            )
            .unwrap();

        assert!(m0.is_base);
        assert_eq!(m0.tensors[0].tied_to, None);
        assert_eq!(m0.tensors[0].tiles.len(), 4);
        assert_eq!(m0.tensors[1].tied_to.as_deref(), Some("embed.weight"));
        assert!(m0.tensors[1].tiles.is_empty());
        assert_eq!(m0.tied_dedup_bytes, embed.len() as u64);
        assert_eq!(
            m0.total_raw_bytes,
            (embed.len() * 2 + other.len()) as u64
        );

        let (restored_m, restored_tensors) = ckptr.restore_step_vec(0).unwrap();
        assert_eq!(restored_m.manifest_blake3, m0.manifest_blake3);
        assert_eq!(restored_tensors.len(), 3);
        assert_eq!(restored_tensors[0].0, "embed.weight");
        assert_eq!(restored_tensors[0].3, embed);
        assert_eq!(restored_tensors[1].0, "lm_head.weight");
        assert_eq!(restored_tensors[1].3, embed);
        assert_eq!(restored_tensors[2].0, "norm.weight");
        assert_eq!(restored_tensors[2].3, other);

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn identical_to_base_zero_byte_skip_and_partial_tile_delta() {
        let _rl = failpoint_test_lock().read().unwrap();
        let dir = temp_dir("identical_skip");
        let mut cfg = StreamingCheckpointerConfig::new(&dir, "skip_run", "main");
        cfg.tile_bytes = 256;
        cfg.base_interval = 10;
        cfg.worker_threads = 4;

        let mut ckptr = StreamingDeltaCheckpointer::open(cfg).unwrap();
        let w0 = bf16_bytes(512, 7); // 1024 bytes -> 4 tiles of 256 bytes

        let m0 = ckptr
            .save_step(
                0,
                vec![("w".into(), vec![512], Dtype::Bf16, w0.clone())],
                None,
                "{}".into(),
                false,
            )
            .unwrap();
        assert!(m0.is_base);
        assert_eq!(m0.tensors[0].tiles.len(), 4);
        assert!(m0.total_stored_bytes > 0);
        assert_eq!(m0.identical_skip_bytes, 0);

        // Step 1: 100% identical weights -> every tile skipped with IdenticalToBase, 0 bytes stored!
        let m1 = ckptr
            .save_step(
                1,
                vec![("w".into(), vec![512], Dtype::Bf16, w0.clone())],
                None,
                "{}".into(),
                false,
            )
            .unwrap();
        assert!(!m1.is_base);
        assert_eq!(m1.base_step, 0);
        assert_eq!(m1.total_stored_bytes, 0);
        assert_eq!(m1.identical_skip_bytes, w0.len() as u64);
        assert!(m1.tensors[0]
            .tiles
            .iter()
            .all(|t| t.encoding == DeltaEncoding::IdenticalToBase && t.blob_hash.is_none()));

        let (_, r1) = ckptr.restore_step_vec(1).unwrap();
        assert_eq!(r1[0].3, w0);

        // Step 2: mutate ONLY tile index 2 (bytes 512..768) -> 3 tiles skipped, 1 tile stored!
        let mut w2 = w0.clone();
        w2[512] ^= 0x01;
        w2[600] ^= 0x04;

        let m2 = ckptr
            .save_step(
                2,
                vec![("w".into(), vec![512], Dtype::Bf16, w2.clone())],
                None,
                "{}".into(),
                false,
            )
            .unwrap();
        assert!(!m2.is_base);
        assert_eq!(m2.identical_skip_bytes, 768);
        assert_eq!(m2.tensors[0].tiles[0].encoding, DeltaEncoding::IdenticalToBase);
        assert_eq!(m2.tensors[0].tiles[1].encoding, DeltaEncoding::IdenticalToBase);
        assert_ne!(m2.tensors[0].tiles[2].encoding, DeltaEncoding::IdenticalToBase);
        assert!(m2.tensors[0].tiles[2].blob_hash.is_some());
        assert_eq!(m2.tensors[0].tiles[3].encoding, DeltaEncoding::IdenticalToBase);

        let (_, r2) = ckptr.restore_step_vec(2).unwrap();
        assert_eq!(r2[0].3, w2);

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn tiled_streaming_base_and_delta_roundtrip_multi_tile_and_reopen() {
        let _rl = failpoint_test_lock().read().unwrap();
        let dir = temp_dir("multi_tile_roundtrip");
        let mut cfg = StreamingCheckpointerConfig::new(&dir, "stream_run", "main");
        cfg.tile_bytes = 256;
        cfg.base_interval = 3; // Steps 0 and 3 are Base; 1, 2, 4 are Delta
        cfg.worker_threads = 4;

        let mut ckptr = StreamingDeltaCheckpointer::open(cfg.clone()).unwrap();

        // Duplicate tensor names must be rejected up front.
        let dup_err = ckptr
            .save_step(
                0,
                vec![
                    ("dup".into(), vec![16], Dtype::U8, vec![1u8; 16]),
                    ("dup".into(), vec![16], Dtype::U8, vec![2u8; 16]),
                ],
                None,
                "{}".into(),
                true,
            )
            .unwrap_err();
        assert!(matches!(dup_err, StreamingCkptError::InvalidArg(_)));

        let mut expected: Vec<(Vec<u8>, Vec<u8>, Vec<u8>)> = Vec::new();
        for step in 0..5u64 {
            let b = bf16_bytes(450, step as u16); // 900 bytes -> 4 tiles (256, 256, 256, 132)
            let f = fp32_bytes(200, step as f32 * 1e-4); // 800 bytes -> 4 tiles (256, 256, 256, 32)
            let u: Vec<u8> = (0..600).map(|i| ((i + step as usize) & 0xFF) as u8).collect();
            expected.push((b.clone(), f.clone(), u.clone()));

            let cur = StreamCursor::initial(*blake3::hash(b"view").as_bytes(), 42 + step);
            let m = ckptr
                .save_step(
                    step,
                    vec![
                        ("bf16.w".into(), vec![450], Dtype::Bf16, b),
                        ("fp32.m".into(), vec![200], Dtype::Fp32, f),
                        ("u8.rng".into(), vec![600], Dtype::U8, u),
                    ],
                    Some(cur),
                    format!("{{\"step\":{step}}}"),
                    false,
                )
                .unwrap();

            if step == 0 || step == 3 {
                assert!(m.is_base, "step {step} should be Base");
            } else {
                assert!(!m.is_base, "step {step} should be Delta");
            }
        }
        drop(ckptr);

        // Reopen checkpointer from disk and verify streaming tile-by-tile restore of all steps.
        let mut reopened = StreamingDeltaCheckpointer::open(cfg).unwrap();
        assert_eq!(reopened.list_steps().unwrap(), vec![0, 1, 2, 3, 4]);

        for step in 0..5usize {
            let mut tile_calls = 0usize;
            let mut max_tile_seen = 0usize;
            let mut reassembled: HashMap<String, Vec<u8>> = HashMap::new();
            let m = reopened
                .restore_step_into(step as u64, |name, _dtype, _shape, offset, bytes| {
                    tile_calls += 1;
                    max_tile_seen = max_tile_seen.max(bytes.len());
                    let buf = reassembled.entry(name.to_string()).or_default();
                    assert_eq!(buf.len(), offset as usize, "tiles must stream in offset order");
                    buf.extend_from_slice(bytes);
                    Ok(())
                })
                .unwrap();

            assert_eq!(m.step, step as u64);
            assert!(tile_calls >= 10, "expected multi-tile streaming callbacks");
            assert!(max_tile_seen <= 256, "tile size exceeded cfg.tile_bytes");
            assert_eq!(reassembled["bf16.w"], expected[step].0);
            assert_eq!(reassembled["fp32.m"], expected[step].1);
            assert_eq!(reassembled["u8.rng"], expected[step].2);
        }

        // Saving step 5 after reopen should anchor as Delta to Base step 3!
        let m5 = reopened
            .save_step(
                5,
                vec![
                    ("bf16.w".into(), vec![450], Dtype::Bf16, expected[4].0.clone()),
                    ("fp32.m".into(), vec![200], Dtype::Fp32, expected[4].1.clone()),
                    ("u8.rng".into(), vec![600], Dtype::U8, expected[4].2.clone()),
                ],
                None,
                "{}".into(),
                false,
            )
            .unwrap();
        assert!(!m5.is_base);
        assert_eq!(m5.base_step, 3);

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn compact_step_to_base_materializes_standalone_base_and_gc() {
        let _rl = failpoint_test_lock().read().unwrap();
        let dir = temp_dir("compact_base");
        let mut cfg = StreamingCheckpointerConfig::new(&dir, "compact_run", "main");
        cfg.tile_bytes = 256;
        cfg.base_interval = 10;
        cfg.worker_threads = 2;

        let mut ckptr = StreamingDeltaCheckpointer::open(cfg).unwrap();
        let w0 = bf16_bytes(512, 1);
        let mut w1 = w0.clone();
        w1[0] ^= 0x01;
        w1[520] ^= 0x03;

        let m0 = ckptr
            .save_step(
                0,
                vec![
                    ("embed.w".into(), vec![512], Dtype::Bf16, w0.clone()),
                    ("head.w".into(), vec![512], Dtype::Bf16, w0.clone()),
                ],
                None,
                "{\"step\":0}".into(),
                true,
            )
            .unwrap();
        let m1_delta = ckptr
            .save_step(
                1,
                vec![
                    ("embed.w".into(), vec![512], Dtype::Bf16, w1.clone()),
                    ("head.w".into(), vec![512], Dtype::Bf16, w1.clone()),
                ],
                None,
                "{\"step\":1}".into(),
                false,
            )
            .unwrap();
        assert!(!m1_delta.is_base);
        assert_eq!(m1_delta.base_step, 0);

        let m1_base = ckptr.compact_step_to_base(1).unwrap();
        assert!(m1_base.is_base);
        assert_eq!(m1_base.base_step, 1);
        assert!(m1_base.base_manifest_blake3.is_none());
        assert_eq!(m1_base.identical_skip_bytes, 0);
        assert_eq!(m1_base.tensors[1].tied_to.as_deref(), Some("embed.w"));
        assert_eq!(m1_base.tied_dedup_bytes, w1.len() as u64);

        // Remove step 0's immutable manifest to prove compacted step 1 is 100% standalone!
        let m0_digest = m0.manifest_blake3.unwrap();
        fs::remove_file(ckptr.immutable_manifest_path(&m0_digest)).unwrap();

        let (_, restored) = ckptr.restore_step_vec(1).unwrap();
        assert_eq!(restored[0].3, w1);
        assert_eq!(restored[1].3, w1);

        // GC should reclaim old delta-only blobs from step 1 cleanly.
        let _reclaimed = ckptr.gc_unreferenced_blobs().unwrap();
        // Compacted step 1 must still restore cleanly after GC!
        let (_, restored_after_gc) = ckptr.restore_step_vec(1).unwrap();
        assert_eq!(restored_after_gc[0].3, w1);

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn bitrot_detection_fails_closed_on_manifest_and_blob_corruption() {
        let _rl = failpoint_test_lock().read().unwrap();
        let dir = temp_dir("bitrot");
        let mut cfg = StreamingCheckpointerConfig::new(&dir, "bitrot_run", "main");
        cfg.tile_bytes = 256;
        let mem_store = Arc::new(InMemoryTileBlobStore::new());

        let mut ckptr =
            StreamingDeltaCheckpointer::open_with_store(cfg, Arc::clone(&mem_store) as Arc<dyn TileBlobStore>)
                .unwrap();

        let w0 = bf16_bytes(384, 3);
        let m0 = ckptr
            .save_step(
                0,
                vec![("w".into(), vec![384], Dtype::Bf16, w0.clone())],
                None,
                "{\"ok\":true}".into(),
                true,
            )
            .unwrap();

        // 1. Corrupt a byte in the stored CAS blob -> restore MUST fail closed with Integrity!
        let tile0_hash = m0.tensors[0].tiles[0].blob_hash.unwrap();
        assert!(mem_store.corrupt_blob_byte(&tile0_hash, 0, 0xFF));
        let err_blob = ckptr.restore_step_vec(0).unwrap_err();
        assert!(
            matches!(err_blob, StreamingCkptError::Integrity(_)),
            "expected Integrity error on corrupted blob, got {err_blob:?}"
        );

        // Restore blob byte back so we can test manifest bitrot independently.
        assert!(mem_store.corrupt_blob_byte(&tile0_hash, 0, 0xFF));
        let (_, ok_restored) = ckptr.restore_step_vec(0).unwrap();
        assert_eq!(ok_restored[0].3, w0);

        // 2. Tamper metadata_json inside step manifest -> MUST fail manifest_blake3!
        let mut tampered = m0.clone();
        tampered.metadata_json = "{\"ok\":false}".into();
        let bad_bytes = encode_cbor(&tampered).unwrap();
        fs::write(ckptr.step_manifest_path(0), bad_bytes).unwrap();
        let err_manifest = ckptr.restore_step_vec(0).unwrap_err();
        assert!(
            matches!(err_manifest, StreamingCkptError::Integrity(_)),
            "expected Integrity error on tampered manifest, got {err_manifest:?}"
        );

        // 3. Tamper per-tile raw_blake3 even with a recomputed manifest_blake3 -> MUST fail per-tile check!
        let mut tampered_tile = m0.clone();
        tampered_tile.tensors[0].tiles[0].raw_blake3[0] ^= 0x55;
        tampered_tile.manifest_blake3 = Some(tampered_tile.compute_manifest_blake3().unwrap());
        let bad_tile_bytes = encode_cbor(&tampered_tile).unwrap();
        fs::write(ckptr.step_manifest_path(0), bad_tile_bytes).unwrap();
        let err_tile_hash = ckptr.restore_step_vec(0).unwrap_err();
        assert!(
            matches!(err_tile_hash, StreamingCkptError::Integrity(_)),
            "expected Integrity error on per-tile BLAKE3 mismatch, got {err_tile_hash:?}"
        );

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn failpoint_injection_aborts_save_and_compact_cleanly() {
        let _wl = failpoint_test_lock().write().unwrap();
        let dir = temp_dir("failpoints");
        let mut cfg = StreamingCheckpointerConfig::new(&dir, "fp_run", "main");
        cfg.tile_bytes = 256;
        let mem_store = Arc::new(InMemoryTileBlobStore::new());

        let mut ckptr = StreamingDeltaCheckpointer::open_with_store(
            cfg,
            Arc::clone(&mem_store) as Arc<dyn TileBlobStore>,
        )
        .unwrap();

        let w0 = bf16_bytes(384, 5);
        let mut w1 = w0.clone();
        w1[10] ^= 0x02;

        // 1. Arm "ckpt_v2.save.before_commit" -> save fails, no manifest committed, GC reclaims blobs.
        {
            let _guard = FailpointGuard("ckpt_v2.save.before_commit");
            register_failpoint(
                "ckpt_v2.save.before_commit",
                FailpointAction::Error("simulated crash before commit".into()),
            );
            let err = ckptr
                .save_step(
                    0,
                    vec![("w".into(), vec![384], Dtype::Bf16, w0.clone())],
                    None,
                    "{}".into(),
                    true,
                )
                .unwrap_err();
            assert!(
                matches!(err, StreamingCkptError::Failpoint(_)),
                "expected Failpoint error, got {err:?}"
            );
            assert!(ckptr.list_steps().unwrap().is_empty());
            assert!(mem_store.blob_count() > 0);
            let reclaimed = ckptr.gc_unreferenced_blobs().unwrap();
            assert!(reclaimed > 0, "expected unpinned blobs to be reclaimed by GC");
            assert_eq!(mem_store.blob_count(), 0);
        }

        // Save step 0 (Base) and step 1 (Delta) normally.
        ckptr
            .save_step(
                0,
                vec![("w".into(), vec![384], Dtype::Bf16, w0.clone())],
                None,
                "{}".into(),
                true,
            )
            .unwrap();
        ckptr
            .save_step(
                1,
                vec![("w".into(), vec![384], Dtype::Bf16, w1.clone())],
                None,
                "{}".into(),
                false,
            )
            .unwrap();

        // 2. Arm "ckpt_v2.compact.before_swap" -> compact fails, delta step 1 remains intact.
        {
            let _guard = FailpointGuard("ckpt_v2.compact.before_swap");
            register_failpoint(
                "ckpt_v2.compact.before_swap",
                FailpointAction::Error("simulated crash before swap".into()),
            );
            let err = ckptr.compact_step_to_base(1).unwrap_err();
            assert!(
                matches!(err, StreamingCkptError::Failpoint(_)),
                "expected Failpoint error, got {err:?}"
            );
        }

        let m1_after = ckptr.load_step_manifest(1).unwrap();
        assert!(!m1_after.is_base, "aborted compact must preserve original delta manifest");
        let (_, r1) = ckptr.restore_step_vec(1).unwrap();
        assert_eq!(r1[0].3, w1);

        let _ = fs::remove_dir_all(&dir);
    }
}
