//! Content-Addressed Storage (CAS) blob store for deduplicated checkpoint tensors & tied weights.
//!
//! Layout under `<root>`:
//! - `blobs/<hh>/<64hex>.epcas` — immutable framed blob (`EPCAS\x01\x00\x00` + BLAKE3 + u64 len + payload)
//! - `pins.cbor` — atomically persisted owner -> pinned blob hash manifest
//! - `.cas.lock` — cross-platform exclusive lock (`epochfork_core::FileLock`) protecting puts, pins, and GC

use crate::codecs::CodecError;
use epochfork_core::debug::{check_failpoint, check_invariant, record_event};
use epochfork_core::{atomic_write_bytes, FileLock};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::fs;
use std::io::Cursor;
use std::path::{Path, PathBuf};
use std::sync::Mutex;

/// Domain-separated 8-byte CAS blob magic header (`ARCHITECTURE_CONTRACTS.md` §4).
pub const CAS_MAGIC: &[u8; 8] = b"EPCAS\x01\x00\x00";
const CAS_HEADER_LEN: usize = 8 + 32 + 8;
const PIN_MANIFEST_VERSION: u32 = 1;
const DEFAULT_MAX_BLOB_BYTES: u64 = 16 * 1024 * 1024 * 1024; // 16 GiB

/// Configuration for [`CasBlobStore`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CasConfig {
    pub root: PathBuf,
    pub max_blob_bytes: u64,
}

impl Default for CasConfig {
    fn default() -> Self {
        Self {
            root: PathBuf::from(".epochfork_cas"),
            max_blob_bytes: DEFAULT_MAX_BLOB_BYTES,
        }
    }
}

impl CasConfig {
    pub fn new(root: impl AsRef<Path>) -> Self {
        Self {
            root: root.as_ref().to_path_buf(),
            max_blob_bytes: DEFAULT_MAX_BLOB_BYTES,
        }
    }

    pub fn validate(&self) -> Result<(), CodecError> {
        if self.root.as_os_str().is_empty() {
            return Err(CodecError::InvalidArg(
                "CAS root path must not be empty".into(),
            ));
        }
        if self.max_blob_bytes == 0 {
            return Err(CodecError::InvalidArg(
                "CAS max_blob_bytes must be > 0".into(),
            ));
        }
        Ok(())
    }
}

/// Pluggable content-addressed blob storage interface with both filesystem ([`CasBlobStore`])
/// and deterministic in-memory ([`InMemoryBlobStore`]) backends.
pub trait BlobStore: Send + Sync {
    fn put_blob(&self, data: &[u8]) -> Result<[u8; 32], CodecError>;
    fn get_blob(&self, hash: &[u8; 32]) -> Result<Vec<u8>, CodecError>;
    fn has_blob(&self, hash: &[u8; 32]) -> bool;
    fn pin_blob(&self, hash: &[u8; 32], owner: &str) -> Result<(), CodecError>;
    fn unpin_owner(&self, owner: &str) -> Result<usize, CodecError>;
    fn gc_unreferenced(&self) -> Result<usize, CodecError>;
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
struct PinManifest {
    #[serde(default)]
    version: u32,
    #[serde(default)]
    owners: BTreeMap<String, BTreeSet<String>>,
}

fn validate_owner(owner: &str) -> Result<(), CodecError> {
    if owner.is_empty() || owner.len() > 256 {
        return Err(CodecError::InvalidArg(format!(
            "CAS pin owner length must be in 1..=256 (got {})",
            owner.len()
        )));
    }
    if owner.bytes().any(|b| b < 0x20 || b == 0x7F) {
        return Err(CodecError::InvalidArg(
            "CAS pin owner must not contain control characters".into(),
        ));
    }
    Ok(())
}

fn is_valid_hex_hash(s: &str) -> bool {
    s.len() == 64 && s.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f'))
}

fn encode_cas_frame(hash: &[u8; 32], data: &[u8]) -> Vec<u8> {
    let mut frame = Vec::with_capacity(CAS_HEADER_LEN + data.len());
    frame.extend_from_slice(CAS_MAGIC);
    frame.extend_from_slice(hash);
    frame.extend_from_slice(&(data.len() as u64).to_le_bytes());
    frame.extend_from_slice(data);
    frame
}

fn decode_and_verify_cas_frame(raw: &[u8], expected_hash: &[u8; 32]) -> Result<Vec<u8>, CodecError> {
    if raw.len() < CAS_HEADER_LEN {
        return Err(CodecError::Corrupt(format!(
            "CAS blob truncated: {} bytes < header {}",
            raw.len(),
            CAS_HEADER_LEN
        )));
    }
    if &raw[0..8] != CAS_MAGIC {
        return Err(CodecError::Corrupt("CAS blob has invalid EPCAS magic".into()));
    }
    if &raw[8..40] != expected_hash {
        return Err(CodecError::Corrupt(
            "CAS blob header hash does not match requested digest".into(),
        ));
    }
    let payload_len = u64::from_le_bytes([
        raw[40], raw[41], raw[42], raw[43], raw[44], raw[45], raw[46], raw[47],
    ]);
    let actual_payload = &raw[CAS_HEADER_LEN..];
    if (actual_payload.len() as u64) != payload_len {
        return Err(CodecError::Corrupt(format!(
            "CAS blob payload length mismatch: header declares {payload_len}, file has {}",
            actual_payload.len()
        )));
    }
    let computed = *blake3::hash(actual_payload).as_bytes();
    if computed != *expected_hash {
        return Err(CodecError::Corrupt(format!(
            "CAS blob BLAKE3 bitrot detected: expected {}, got {}",
            hex::encode(expected_hash),
            hex::encode(computed)
        )));
    }
    Ok(actual_payload.to_vec())
}

/// Filesystem-backed Content-Addressed Storage (CAS) store with atomic commits,
/// automatic deduplication, BLAKE3 read-time integrity checks, and lock-protected GC.
#[derive(Debug, Clone)]
pub struct CasBlobStore {
    root: PathBuf,
    max_blob_bytes: u64,
}

impl CasBlobStore {
    /// Opens or creates a CAS store rooted at `root`.
    pub fn open(root: impl AsRef<Path>) -> Result<Self, CodecError> {
        Self::open_with_config(CasConfig::new(root))
    }

    /// Opens or creates a CAS store using a validated [`CasConfig`].
    pub fn open_with_config(cfg: CasConfig) -> Result<Self, CodecError> {
        cfg.validate()?;
        fs::create_dir_all(cfg.root.join("blobs"))?;
        record_event(
            "codec",
            "cas_open",
            format!("root={}", cfg.root.display()),
            true,
        );
        Ok(Self {
            root: cfg.root,
            max_blob_bytes: cfg.max_blob_bytes,
        })
    }

    pub fn root(&self) -> &Path {
        &self.root
    }

    fn lock_path(&self) -> PathBuf {
        self.root.join(".cas.lock")
    }

    fn pins_path(&self) -> PathBuf {
        self.root.join("pins.cbor")
    }

    /// Resolves the sharded on-disk path `blobs/{hh}/{64hex}.epcas` for `hash`.
    pub fn blob_path(&self, hash: &[u8; 32]) -> PathBuf {
        let h = hex::encode(hash);
        self.root
            .join("blobs")
            .join(&h[0..2])
            .join(format!("{h}.epcas"))
    }

    fn load_pins_locked(&self) -> Result<PinManifest, CodecError> {
        let p = self.pins_path();
        if !p.exists() {
            return Ok(PinManifest {
                version: PIN_MANIFEST_VERSION,
                owners: BTreeMap::new(),
            });
        }
        let bytes = fs::read(&p)?;
        let mut cur = Cursor::new(bytes.as_slice());
        let manifest: PinManifest = ciborium::from_reader(&mut cur)
            .map_err(|e| CodecError::Corrupt(format!("corrupt CAS pins.cbor: {e}")))?;
        if cur.position() as usize != bytes.len() {
            return Err(CodecError::Corrupt(format!(
                "trailing bytes in CAS pins.cbor ({} of {} consumed)",
                cur.position(),
                bytes.len()
            )));
        }
        if manifest.version != 0 && manifest.version != PIN_MANIFEST_VERSION {
            return Err(CodecError::Corrupt(format!(
                "unsupported CAS pin manifest version {}",
                manifest.version
            )));
        }
        Ok(manifest)
    }

    fn save_pins_locked(&self, manifest: &PinManifest) -> Result<(), CodecError> {
        let mut out = Vec::new();
        ciborium::into_writer(manifest, &mut out)
            .map_err(|e| CodecError::Corrupt(format!("failed to encode CAS pins.cbor: {e}")))?;
        atomic_write_bytes(&self.pins_path(), &out)?;
        Ok(())
    }

    /// Stores `data` content-addressed by its BLAKE3 digest, deduplicating identical blobs
    /// automatically. Checks failpoint `"codec.cas.before_commit"` prior to atomic persistence.
    pub fn put_blob(&self, data: &[u8]) -> Result<[u8; 32], CodecError> {
        if (data.len() as u64) > self.max_blob_bytes {
            return Err(CodecError::InvalidArg(format!(
                "blob length {} exceeds max_blob_bytes {}",
                data.len(),
                self.max_blob_bytes
            )));
        }
        let hash = *blake3::hash(data).as_bytes();
        let _lock = FileLock::acquire_exclusive(&self.lock_path())?;
        let path = self.blob_path(&hash);

        if path.is_file() {
            // Fast-path dedup: verify existing framed header matches before skipping rewrite.
            if let Ok(existing) = fs::read(&path) {
                if decode_and_verify_cas_frame(&existing, &hash).is_ok() {
                    record_event(
                        "codec",
                        "cas_put",
                        format!("hash={} len={} dedup=true", hex::encode(hash), data.len()),
                        true,
                    );
                    return Ok(hash);
                }
            }
        }

        check_failpoint("codec.cas.before_commit").map_err(CodecError::Failpoint)?;

        let frame = encode_cas_frame(&hash, data);
        check_invariant(
            "codec",
            frame.len() == CAS_HEADER_LEN + data.len(),
            "CAS frame length invariant violated",
        )
        .map_err(CodecError::Corrupt)?;

        atomic_write_bytes(&path, &frame)?;
        record_event(
            "codec",
            "cas_put",
            format!("hash={} len={} dedup=false", hex::encode(hash), data.len()),
            true,
        );
        Ok(hash)
    }

    /// Reads and verifies the blob addressed by `hash`, failing closed on bitrot or corruption.
    pub fn get_blob(&self, hash: &[u8; 32]) -> Result<Vec<u8>, CodecError> {
        let path = self.blob_path(hash);
        if !path.is_file() {
            return Err(CodecError::NotFound(format!(
                "CAS blob {} not found",
                hex::encode(hash)
            )));
        }
        let meta = fs::metadata(&path)?;
        let max_frame = self.max_blob_bytes.saturating_add(CAS_HEADER_LEN as u64);
        if meta.len() > max_frame {
            return Err(CodecError::Corrupt(format!(
                "CAS blob {} exceeds max frame size ({} > {max_frame})",
                hex::encode(hash),
                meta.len()
            )));
        }
        let raw = fs::read(&path)?;
        let payload = decode_and_verify_cas_frame(&raw, hash)?;
        record_event(
            "codec",
            "cas_get",
            format!("hash={} len={}", hex::encode(hash), payload.len()),
            true,
        );
        Ok(payload)
    }

    /// Returns `true` if a blob file exists for `hash`.
    pub fn has_blob(&self, hash: &[u8; 32]) -> bool {
        self.blob_path(hash).is_file()
    }

    /// Persists a GC reference pin tying `hash` to `owner` under `.cas.lock`.
    pub fn pin_blob(&self, hash: &[u8; 32], owner: &str) -> Result<(), CodecError> {
        validate_owner(owner)?;
        let _lock = FileLock::acquire_exclusive(&self.lock_path())?;
        if !self.has_blob(hash) {
            return Err(CodecError::NotFound(format!(
                "cannot pin missing CAS blob {}",
                hex::encode(hash)
            )));
        }
        let mut manifest = self.load_pins_locked()?;
        manifest.version = PIN_MANIFEST_VERSION;
        let hex_hash = hex::encode(hash);
        let inserted = manifest
            .owners
            .entry(owner.to_string())
            .or_default()
            .insert(hex_hash.clone());
        if inserted {
            self.save_pins_locked(&manifest)?;
        }
        record_event(
            "codec",
            "cas_pin",
            format!("owner={owner} hash={hex_hash} new={inserted}"),
            true,
        );
        Ok(())
    }

    /// Removes all GC reference pins held by `owner`, returning how many pins were removed.
    pub fn unpin_owner(&self, owner: &str) -> Result<usize, CodecError> {
        validate_owner(owner)?;
        let _lock = FileLock::acquire_exclusive(&self.lock_path())?;
        let mut manifest = self.load_pins_locked()?;
        let removed = manifest.owners.remove(owner).map(|s| s.len()).unwrap_or(0);
        if removed > 0 {
            manifest.version = PIN_MANIFEST_VERSION;
            self.save_pins_locked(&manifest)?;
        }
        record_event(
            "codec",
            "cas_unpin",
            format!("owner={owner} removed={removed}"),
            true,
        );
        Ok(removed)
    }

    /// Deletes all unpinned `.epcas` blobs safely under `.cas.lock`, returning the number deleted.
    pub fn gc_unreferenced(&self) -> Result<usize, CodecError> {
        let _lock = FileLock::acquire_exclusive(&self.lock_path())?;
        let manifest = self.load_pins_locked()?;

        let mut pinned: HashSet<&str> = HashSet::new();
        for hashes in manifest.owners.values() {
            for h in hashes {
                pinned.insert(h.as_str());
            }
        }

        let blobs_dir = self.root.join("blobs");
        if !blobs_dir.is_dir() {
            return Ok(0);
        }

        let mut deleted = 0usize;
        for shard_entry in fs::read_dir(&blobs_dir)? {
            let shard_entry = shard_entry?;
            let shard_path = shard_entry.path();
            if !shard_path.is_dir() {
                continue;
            }
            for blob_entry in fs::read_dir(&shard_path)? {
                let blob_entry = blob_entry?;
                let blob_path = blob_entry.path();
                if !blob_path.is_file() {
                    continue;
                }
                let fname = blob_entry.file_name();
                let fname_str = fname.to_string_lossy();
                let Some(stem) = fname_str.strip_suffix(".epcas") else {
                    continue;
                };
                if !is_valid_hex_hash(stem) {
                    continue;
                }
                if !pinned.contains(stem) {
                    fs::remove_file(&blob_path)?;
                    deleted += 1;
                }
            }
        }

        record_event("codec", "cas_gc", format!("deleted={deleted}"), true);
        Ok(deleted)
    }
}

impl BlobStore for CasBlobStore {
    fn put_blob(&self, data: &[u8]) -> Result<[u8; 32], CodecError> {
        CasBlobStore::put_blob(self, data)
    }

    fn get_blob(&self, hash: &[u8; 32]) -> Result<Vec<u8>, CodecError> {
        CasBlobStore::get_blob(self, hash)
    }

    fn has_blob(&self, hash: &[u8; 32]) -> bool {
        CasBlobStore::has_blob(self, hash)
    }

    fn pin_blob(&self, hash: &[u8; 32], owner: &str) -> Result<(), CodecError> {
        CasBlobStore::pin_blob(self, hash, owner)
    }

    fn unpin_owner(&self, owner: &str) -> Result<usize, CodecError> {
        CasBlobStore::unpin_owner(self, owner)
    }

    fn gc_unreferenced(&self) -> Result<usize, CodecError> {
        CasBlobStore::gc_unreferenced(self)
    }
}

#[derive(Default)]
struct InMemoryCasState {
    blobs: HashMap<[u8; 32], Vec<u8>>,
    owners: BTreeMap<String, BTreeSet<[u8; 32]>>,
}

/// Deterministic in-memory mock [`BlobStore`] for zero-disk, zero-GPU debugging & unit tests.
#[derive(Default)]
pub struct InMemoryBlobStore {
    inner: Mutex<InMemoryCasState>,
}

impl InMemoryBlobStore {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn blob_count(&self) -> usize {
        self.inner
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .blobs
            .len()
    }
}

impl BlobStore for InMemoryBlobStore {
    fn put_blob(&self, data: &[u8]) -> Result<[u8; 32], CodecError> {
        let hash = *blake3::hash(data).as_bytes();
        let mut guard = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        if guard.blobs.contains_key(&hash) {
            return Ok(hash);
        }
        check_failpoint("codec.cas.before_commit").map_err(CodecError::Failpoint)?;
        guard.blobs.insert(hash, data.to_vec());
        Ok(hash)
    }

    fn get_blob(&self, hash: &[u8; 32]) -> Result<Vec<u8>, CodecError> {
        let guard = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        let data = guard
            .blobs
            .get(hash)
            .ok_or_else(|| CodecError::NotFound(format!("CAS blob {} not found", hex::encode(hash))))?;
        let computed = *blake3::hash(data).as_bytes();
        if computed != *hash {
            return Err(CodecError::Corrupt(format!(
                "in-memory CAS blob {} failed BLAKE3 verification",
                hex::encode(hash)
            )));
        }
        Ok(data.clone())
    }

    fn has_blob(&self, hash: &[u8; 32]) -> bool {
        self.inner
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .blobs
            .contains_key(hash)
    }

    fn pin_blob(&self, hash: &[u8; 32], owner: &str) -> Result<(), CodecError> {
        validate_owner(owner)?;
        let mut guard = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        if !guard.blobs.contains_key(hash) {
            return Err(CodecError::NotFound(format!(
                "cannot pin missing CAS blob {}",
                hex::encode(hash)
            )));
        }
        guard
            .owners
            .entry(owner.to_string())
            .or_default()
            .insert(*hash);
        Ok(())
    }

    fn unpin_owner(&self, owner: &str) -> Result<usize, CodecError> {
        validate_owner(owner)?;
        let mut guard = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        Ok(guard.owners.remove(owner).map(|s| s.len()).unwrap_or(0))
    }

    fn gc_unreferenced(&self) -> Result<usize, CodecError> {
        let mut guard = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        let mut pinned: HashSet<[u8; 32]> = HashSet::new();
        for hashes in guard.owners.values() {
            for &h in hashes {
                pinned.insert(h);
            }
        }
        let before = guard.blobs.len();
        guard.blobs.retain(|k, _| pinned.contains(k));
        Ok(before - guard.blobs.len())
    }
}
