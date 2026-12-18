//! Wire-level Content-Addressed Storage (CAS) deduplication protocol and incremental
//! lineage WAL delta synchronization state machine.

use epochfork_core::debug::{check_failpoint, check_invariant, record_event};
use epochfork_core::validate_path_component;
use serde::de::DeserializeOwned;
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::io::Cursor;
use std::sync::RwLock;
use thiserror::Error;

/// Errors raised by wire CAS deduplication and WAL delta sync operations.
#[derive(Debug, Error, Clone, PartialEq, Eq)]
pub enum CasWireError {
    #[error("invalid CAS wire configuration: {0}")]
    InvalidConfig(String),
    #[error("CBOR codec error: {0}")]
    Cbor(String),
    #[error("invalid path identifier: {0}")]
    InvalidIdentifier(String),
    #[error("batch size {actual} exceeds max_batch_hashes ({limit})")]
    BatchTooLarge { actual: usize, limit: usize },
    #[error("presence bitmap too short: need at least {needed} bytes for {count} hashes, got {actual}")]
    TruncatedBitmap {
        count: usize,
        needed: usize,
        actual: usize,
    },
    #[error("blob size {actual} exceeds max_blob_bytes ({limit})")]
    BlobTooLarge { actual: u64, limit: u64 },
    #[error("chunk size {actual} exceeds max_chunk_bytes ({limit})")]
    ChunkTooLarge { actual: usize, limit: usize },
    #[error("too many concurrent in-flight CAS uploads (max {limit})")]
    TooManyInflightUploads { limit: usize },
    #[error("chunk offset mismatch for {hash_hex}: expected {expected}, got {actual}")]
    OffsetMismatch {
        hash_hex: String,
        expected: u64,
        actual: u64,
    },
    #[error("chunk total_size mismatch for {hash_hex}: expected {expected}, got {actual}")]
    TotalSizeMismatch {
        hash_hex: String,
        expected: u64,
        actual: u64,
    },
    #[error("chunk exceeds declared total_size ({total_size}): offset {offset} + len {len}")]
    ChunkOutOfBounds {
        offset: u64,
        len: usize,
        total_size: u64,
    },
    #[error("CAS content hash mismatch: expected {expected}, actual {actual}")]
    HashMismatch { expected: String, actual: String },
    #[error("WAL not found for run='{run_id}' branch='{branch}'")]
    WalNotFound { run_id: String, branch: String },
    #[error("WAL offset {requested} exceeds server WAL length {wal_len}")]
    WalOffsetOutOfBounds { requested: u64, wal_len: u64 },
    #[error("WAL prefix hash mismatch at offset {offset}")]
    WalPrefixMismatch { offset: u64 },
    #[error("backend storage error: {0}")]
    Backend(String),
    #[error("failpoint injected: {0}")]
    Failpoint(String),
    #[error("invariant violation: {0}")]
    Invariant(String),
}

/// Request probing which content hashes the remote CAS already holds.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CasHasBatchReq {
    pub hashes: Vec<[u8; 32]>,
}

/// Response bitmap where bit `i` (`(present_bitmap[i / 8] >> (i % 8)) & 1`) is `1`
/// if `hashes[i]` is already present in the remote CAS.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CasHasBatchResp {
    pub present_bitmap: Vec<u8>,
}

/// Chunked content-addressed upload request.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CasPutChunkReq {
    pub hash: [u8; 32],
    pub offset: u64,
    pub total_size: u64,
    pub data: Vec<u8>,
}

/// Acknowledgement returned after processing a [`CasPutChunkReq`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CasPutChunkAck {
    pub hash: [u8; 32],
    pub accepted_bytes: u64,
    pub complete: bool,
    #[serde(default)]
    pub deduplicated: bool,
}

/// Incremental WAL delta synchronization request starting from a verified prefix hash.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct WalDeltaSyncReq {
    pub run_id: String,
    pub branch: String,
    pub from_byte_offset: u64,
    pub expected_prefix_hash: [u8; 32],
}

/// Incremental WAL delta response containing newly appended bytes and updated prefix hash.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct WalDeltaSyncResp {
    pub new_offset: u64,
    pub appended_bytes: Vec<u8>,
    pub head_hash: [u8; 32],
}

/// Encodes any serializable wire message into canonical CBOR bytes.
pub fn encode_cbor<T: Serialize>(value: &T) -> Result<Vec<u8>, CasWireError> {
    let mut out = Vec::new();
    ciborium::into_writer(value, &mut out).map_err(|e| CasWireError::Cbor(e.to_string()))?;
    Ok(out)
}

/// Decodes a CBOR wire message, rejecting trailing bytes to prevent smuggling.
pub fn decode_cbor<T: DeserializeOwned>(bytes: &[u8]) -> Result<T, CasWireError> {
    let mut cursor = Cursor::new(bytes);
    let value: T =
        ciborium::from_reader(&mut cursor).map_err(|e| CasWireError::Cbor(e.to_string()))?;
    if cursor.position() as usize != bytes.len() {
        return Err(CasWireError::Cbor(format!(
            "trailing bytes after CBOR payload: consumed {} of {}",
            cursor.position(),
            bytes.len()
        )));
    }
    Ok(value)
}

/// Packs a slice of boolean presence flags into an LSB-first bitmap.
pub fn encode_presence_bitmap(present: &[bool]) -> Vec<u8> {
    let mut bitmap = vec![0u8; present.len().div_ceil(8)];
    for (idx, &is_present) in present.iter().enumerate() {
        if is_present {
            bitmap[idx / 8] |= 1u8 << (idx % 8);
        }
    }
    bitmap
}

/// Returns `true` if bit `idx` is set in `bitmap`.
pub fn is_hash_present(bitmap: &[u8], idx: usize) -> bool {
    let byte_idx = idx / 8;
    let bit_idx = idx % 8;
    bitmap
        .get(byte_idx)
        .map_or(false, |&b| ((b >> bit_idx) & 1) != 0)
}

/// Computes the subset of `requested` hashes marked absent (`0`) in `present_bitmap`.
pub fn compute_missing_hashes(
    requested: &[[u8; 32]],
    present_bitmap: &[u8],
) -> Result<Vec<[u8; 32]>, CasWireError> {
    let needed = requested.len().div_ceil(8);
    if present_bitmap.len() < needed {
        return Err(CasWireError::TruncatedBitmap {
            count: requested.len(),
            needed,
            actual: present_bitmap.len(),
        });
    }
    let mut missing = Vec::new();
    for (idx, &hash) in requested.iter().enumerate() {
        if !is_hash_present(present_bitmap, idx) {
            missing.push(hash);
        }
    }
    Ok(missing)
}

fn ct_eq_32(a: &[u8; 32], b: &[u8; 32]) -> bool {
    let mut diff = 0u8;
    for i in 0..32 {
        diff |= a[i] ^ b[i];
    }
    diff == 0
}

/// Configuration bounds for [`CasWireEngine`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CasWireConfig {
    pub max_batch_hashes: usize,
    pub max_blob_bytes: u64,
    pub max_chunk_bytes: usize,
    pub max_wal_delta_bytes: usize,
    pub max_inflight_uploads: usize,
}

impl Default for CasWireConfig {
    fn default() -> Self {
        Self {
            max_batch_hashes: 4096,
            max_blob_bytes: 256 * 1024 * 1024,
            max_chunk_bytes: 4 * 1024 * 1024,
            max_wal_delta_bytes: 4 * 1024 * 1024,
            max_inflight_uploads: 256,
        }
    }
}

impl CasWireConfig {
    /// Validates all configured limits.
    pub fn validate(&self) -> Result<(), CasWireError> {
        if self.max_batch_hashes == 0 || self.max_batch_hashes > 1_000_000 {
            return Err(CasWireError::InvalidConfig(format!(
                "max_batch_hashes must be in 1..=1_000_000, got {}",
                self.max_batch_hashes
            )));
        }
        if self.max_blob_bytes == 0 {
            return Err(CasWireError::InvalidConfig(
                "max_blob_bytes must be > 0".to_string(),
            ));
        }
        if self.max_chunk_bytes == 0 || self.max_chunk_bytes as u64 > self.max_blob_bytes {
            return Err(CasWireError::InvalidConfig(format!(
                "max_chunk_bytes ({}) must be in 1..=max_blob_bytes ({})",
                self.max_chunk_bytes, self.max_blob_bytes
            )));
        }
        if self.max_wal_delta_bytes == 0 {
            return Err(CasWireError::InvalidConfig(
                "max_wal_delta_bytes must be > 0".to_string(),
            ));
        }
        if self.max_inflight_uploads == 0 {
            return Err(CasWireError::InvalidConfig(
                "max_inflight_uploads must be > 0".to_string(),
            ));
        }
        Ok(())
    }
}

/// Pluggable storage backend trait for CAS blobs and per-branch lineage WALs.
pub trait CasWireBackend: Send + Sync {
    /// Returns `true` if the blob identified by `hash` is already durably stored.
    fn has_blob(&self, hash: &[u8; 32]) -> bool;

    /// Fetches a stored blob by its BLAKE3 digest.
    fn get_blob(&self, hash: &[u8; 32]) -> Option<Vec<u8>>;

    /// Stores a verified blob under its BLAKE3 digest.
    fn put_blob(&self, hash: [u8; 32], bytes: Vec<u8>) -> Result<(), CasWireError>;

    /// Reads the current full WAL byte stream for `(run_id, branch)`.
    fn read_wal(&self, run_id: &str, branch: &str) -> Option<Vec<u8>>;

    /// Appends bytes to `(run_id, branch)` WAL, returning the new WAL byte length.
    fn append_wal(&self, run_id: &str, branch: &str, bytes: &[u8]) -> Result<u64, CasWireError>;
}

/// Deterministic in-memory [`CasWireBackend`] for zero-disk testing and debugging.
#[derive(Debug, Default)]
pub struct InMemoryCasBackend {
    blobs: RwLock<HashMap<[u8; 32], Vec<u8>>>,
    wals: RwLock<HashMap<(String, String), Vec<u8>>>,
}

impl InMemoryCasBackend {
    pub fn new() -> Self {
        Self::default()
    }

    /// Returns the number of distinct deduplicated blobs currently stored.
    pub fn blob_count(&self) -> usize {
        self.blobs
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .len()
    }
}

impl CasWireBackend for InMemoryCasBackend {
    fn has_blob(&self, hash: &[u8; 32]) -> bool {
        self.blobs
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .contains_key(hash)
    }

    fn get_blob(&self, hash: &[u8; 32]) -> Option<Vec<u8>> {
        self.blobs
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .get(hash)
            .cloned()
    }

    fn put_blob(&self, hash: [u8; 32], bytes: Vec<u8>) -> Result<(), CasWireError> {
        let mut guard = self.blobs.write().unwrap_or_else(|e| e.into_inner());
        guard.insert(hash, bytes);
        Ok(())
    }

    fn read_wal(&self, run_id: &str, branch: &str) -> Option<Vec<u8>> {
        self.wals
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .get(&(run_id.to_string(), branch.to_string()))
            .cloned()
    }

    fn append_wal(&self, run_id: &str, branch: &str, bytes: &[u8]) -> Result<u64, CasWireError> {
        validate_path_component("run_id", run_id)
            .map_err(|e| CasWireError::InvalidIdentifier(e.to_string()))?;
        validate_path_component("branch", branch)
            .map_err(|e| CasWireError::InvalidIdentifier(e.to_string()))?;
        let mut guard = self.wals.write().unwrap_or_else(|e| e.into_inner());
        let entry = guard
            .entry((run_id.to_string(), branch.to_string()))
            .or_default();
        entry.extend_from_slice(bytes);
        Ok(entry.len() as u64)
    }
}

/// Cumulative counters tracked by [`CasWireEngine`].
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct CasWireStats {
    pub has_batches: u64,
    pub dedup_hits: u64,
    pub dedup_misses: u64,
    pub chunks_accepted: u64,
    pub blobs_committed: u64,
    pub wal_syncs: u64,
    pub wal_bytes_served: u64,
}

#[derive(Debug)]
struct InFlightUpload {
    total_size: u64,
    buf: Vec<u8>,
}

/// Stateful wire CAS deduplication and WAL delta sync engine.
pub struct CasWireEngine<B: CasWireBackend = InMemoryCasBackend> {
    backend: B,
    config: CasWireConfig,
    inflight: HashMap<[u8; 32], InFlightUpload>,
    stats: CasWireStats,
}

impl CasWireEngine<InMemoryCasBackend> {
    /// Creates an engine backed by a fresh [`InMemoryCasBackend`].
    pub fn in_memory(config: CasWireConfig) -> Result<Self, CasWireError> {
        Self::new(InMemoryCasBackend::new(), config)
    }
}

impl<B: CasWireBackend> CasWireEngine<B> {
    /// Creates a `CasWireEngine` with a custom [`CasWireBackend`] and validated config.
    pub fn new(backend: B, config: CasWireConfig) -> Result<Self, CasWireError> {
        config.validate()?;
        Ok(Self {
            backend,
            config,
            inflight: HashMap::new(),
            stats: CasWireStats::default(),
        })
    }

    /// Returns a reference to the underlying backend.
    pub fn backend(&self) -> &B {
        &self.backend
    }

    /// Returns a snapshot of engine metrics.
    pub fn stats(&self) -> &CasWireStats {
        &self.stats
    }

    /// Returns the number of currently incomplete multi-chunk uploads.
    pub fn inflight_upload_count(&self) -> usize {
        self.inflight.len()
    }

    /// Evaluates a `CasHasBatchReq` and returns a compact presence bitmap.
    pub fn handle_has_batch(
        &mut self,
        req: &CasHasBatchReq,
    ) -> Result<CasHasBatchResp, CasWireError> {
        check_failpoint("net_v2.cas.has_batch").map_err(CasWireError::Failpoint)?;
        if req.hashes.len() > self.config.max_batch_hashes {
            return Err(CasWireError::BatchTooLarge {
                actual: req.hashes.len(),
                limit: self.config.max_batch_hashes,
            });
        }

        let mut flags = Vec::with_capacity(req.hashes.len());
        let mut hits = 0u64;
        for hash in &req.hashes {
            let present = self.backend.has_blob(hash);
            if present {
                hits += 1;
            }
            flags.push(present);
        }
        let misses = (req.hashes.len() as u64).saturating_sub(hits);
        self.stats.has_batches = self.stats.has_batches.saturating_add(1);
        self.stats.dedup_hits = self.stats.dedup_hits.saturating_add(hits);
        self.stats.dedup_misses = self.stats.dedup_misses.saturating_add(misses);

        let present_bitmap = encode_presence_bitmap(&flags);
        record_event(
            "net_v2.cas",
            "has_batch",
            format!("queried={} hits={} misses={}", req.hashes.len(), hits, misses),
            true,
        );
        Ok(CasHasBatchResp { present_bitmap })
    }

    /// Processes a chunked upload, verifying sequential offset, declared `total_size`,
    /// and final BLAKE3 content digest before committing to the backend.
    pub fn handle_put_chunk(
        &mut self,
        req: CasPutChunkReq,
    ) -> Result<CasPutChunkAck, CasWireError> {
        check_failpoint("net_v2.cas.put_chunk").map_err(CasWireError::Failpoint)?;

        if req.total_size > self.config.max_blob_bytes {
            return Err(CasWireError::BlobTooLarge {
                actual: req.total_size,
                limit: self.config.max_blob_bytes,
            });
        }
        if req.data.len() > self.config.max_chunk_bytes {
            return Err(CasWireError::ChunkTooLarge {
                actual: req.data.len(),
                limit: self.config.max_chunk_bytes,
            });
        }

        // Fast-path dedup if blob is already durably present in the CAS backend.
        if self.backend.has_blob(&req.hash) {
            self.inflight.remove(&req.hash);
            self.stats.dedup_hits = self.stats.dedup_hits.saturating_add(1);
            return Ok(CasPutChunkAck {
                hash: req.hash,
                accepted_bytes: req.total_size,
                complete: true,
                deduplicated: true,
            });
        }

        let end_offset = req
            .offset
            .checked_add(req.data.len() as u64)
            .ok_or(CasWireError::ChunkOutOfBounds {
                offset: req.offset,
                len: req.data.len(),
                total_size: req.total_size,
            })?;
        if end_offset > req.total_size {
            return Err(CasWireError::ChunkOutOfBounds {
                offset: req.offset,
                len: req.data.len(),
                total_size: req.total_size,
            });
        }

        let hash_hex = hex::encode(req.hash);
        if !self.inflight.contains_key(&req.hash) {
            if self.inflight.len() >= self.config.max_inflight_uploads {
                return Err(CasWireError::TooManyInflightUploads {
                    limit: self.config.max_inflight_uploads,
                });
            }
            if req.offset != 0 {
                return Err(CasWireError::OffsetMismatch {
                    hash_hex,
                    expected: 0,
                    actual: req.offset,
                });
            }
            let cap = usize::try_from(req.total_size)
                .unwrap_or(self.config.max_chunk_bytes)
                .min(self.config.max_chunk_bytes.saturating_mul(4));
            self.inflight.insert(
                req.hash,
                InFlightUpload {
                    total_size: req.total_size,
                    buf: Vec::with_capacity(cap),
                },
            );
        }

        let completed_blob: Option<Vec<u8>> = {
            let state = self
                .inflight
                .get_mut(&req.hash)
                .expect("inflight entry inserted above");
            if state.total_size != req.total_size {
                return Err(CasWireError::TotalSizeMismatch {
                    hash_hex,
                    expected: state.total_size,
                    actual: req.total_size,
                });
            }
            let expected_offset = state.buf.len() as u64;
            if req.offset != expected_offset {
                return Err(CasWireError::OffsetMismatch {
                    hash_hex,
                    expected: expected_offset,
                    actual: req.offset,
                });
            }
            state.buf.extend_from_slice(&req.data);
            self.stats.chunks_accepted = self.stats.chunks_accepted.saturating_add(1);

            check_invariant(
                "net_v2.cas",
                (state.buf.len() as u64) <= state.total_size,
                "inflight upload buffer exceeded declared total_size",
            )
            .map_err(CasWireError::Invariant)?;

            if state.buf.len() as u64 == state.total_size {
                let done = self
                    .inflight
                    .remove(&req.hash)
                    .expect("inflight entry exists");
                Some(done.buf)
            } else {
                None
            }
        };

        if let Some(blob) = completed_blob {
            let actual_hash = *blake3::hash(&blob).as_bytes();
            if !ct_eq_32(&actual_hash, &req.hash) {
                record_event(
                    "net_v2.cas",
                    "put_chunk_hash_mismatch",
                    format!("expected={} actual={}", hash_hex, hex::encode(actual_hash)),
                    false,
                );
                return Err(CasWireError::HashMismatch {
                    expected: hash_hex,
                    actual: hex::encode(actual_hash),
                });
            }
            let committed_len = blob.len() as u64;
            self.backend.put_blob(req.hash, blob)?;
            self.stats.blobs_committed = self.stats.blobs_committed.saturating_add(1);
            record_event(
                "net_v2.cas",
                "commit_blob",
                format!("hash={} bytes={}", hash_hex, committed_len),
                true,
            );
            Ok(CasPutChunkAck {
                hash: req.hash,
                accepted_bytes: committed_len,
                complete: true,
                deduplicated: false,
            })
        } else {
            let accepted = self
                .inflight
                .get(&req.hash)
                .map_or(0, |s| s.buf.len() as u64);
            Ok(CasPutChunkAck {
                hash: req.hash,
                accepted_bytes: accepted,
                complete: false,
                deduplicated: false,
            })
        }
    }

    /// Serves incremental WAL delta bytes starting at `req.from_byte_offset`, verifying
    /// `req.expected_prefix_hash` against `blake3(wal[..from_byte_offset])` to fail closed
    /// on divergent branches or truncated histories.
    pub fn handle_wal_delta_sync(
        &mut self,
        req: &WalDeltaSyncReq,
    ) -> Result<WalDeltaSyncResp, CasWireError> {
        check_failpoint("net_v2.cas.wal_sync").map_err(CasWireError::Failpoint)?;
        validate_path_component("run_id", &req.run_id)
            .map_err(|e| CasWireError::InvalidIdentifier(e.to_string()))?;
        validate_path_component("branch", &req.branch)
            .map_err(|e| CasWireError::InvalidIdentifier(e.to_string()))?;

        let wal = self
            .backend
            .read_wal(&req.run_id, &req.branch)
            .ok_or_else(|| CasWireError::WalNotFound {
                run_id: req.run_id.clone(),
                branch: req.branch.clone(),
            })?;

        let wal_len = wal.len() as u64;
        if req.from_byte_offset > wal_len {
            return Err(CasWireError::WalOffsetOutOfBounds {
                requested: req.from_byte_offset,
                wal_len,
            });
        }

        let start = req.from_byte_offset as usize;
        let actual_prefix = *blake3::hash(&wal[..start]).as_bytes();
        if !ct_eq_32(&actual_prefix, &req.expected_prefix_hash) {
            record_event(
                "net_v2.cas",
                "wal_prefix_mismatch",
                format!(
                    "run={} branch={} offset={}",
                    req.run_id, req.branch, req.from_byte_offset
                ),
                false,
            );
            return Err(CasWireError::WalPrefixMismatch {
                offset: req.from_byte_offset,
            });
        }

        let remaining = wal.len() - start;
        let take = remaining.min(self.config.max_wal_delta_bytes);
        let end = start + take;
        let appended_bytes = wal[start..end].to_vec();
        let head_hash = *blake3::hash(&wal[..end]).as_bytes();
        let new_offset = end as u64;

        self.stats.wal_syncs = self.stats.wal_syncs.saturating_add(1);
        self.stats.wal_bytes_served = self.stats.wal_bytes_served.saturating_add(take as u64);

        record_event(
            "net_v2.cas",
            "wal_delta_sync",
            format!(
                "run={} branch={} from={} to={} bytes={}",
                req.run_id, req.branch, req.from_byte_offset, new_offset, take
            ),
            true,
        );

        Ok(WalDeltaSyncResp {
            new_offset,
            appended_bytes,
            head_hash,
        })
    }
}
