//! Process-safe local NVMe tiered LRU cache backed by `epochfork_core::FileLock`,
//! `epochfork_core::atomic_write_bytes`, CBOR metadata indexing, and BLAKE3 key sharding.

use crate::http_range::ByteRange;
use crate::ObjStoreError;
use epochfork_core::{
    atomic_write_bytes, check_failpoint, check_invariant, record_event, FileLock,
};
use serde::{Deserialize, Serialize};
use std::fs;
use std::io;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Mutex;

const CACHE_INDEX_VERSION: u32 = 1;
const CACHE_INDEX_FILENAME: &str = "index.cbor";

/// Configuration for [`NvmeTieredCache`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct NvmeCacheConfig {
    pub root_dir: PathBuf,
    pub max_bytes: u64,
    pub lock_file: PathBuf,
}

impl Default for NvmeCacheConfig {
    fn default() -> Self {
        let root_dir = std::env::temp_dir().join("epochfork-nvme-cache");
        let lock_file = root_dir.join(".nvme_cache.lock");
        Self {
            root_dir,
            max_bytes: 1024 * 1024 * 1024,
            lock_file,
        }
    }
}

impl NvmeCacheConfig {
    /// Convenience constructor placing `.nvme_cache.lock` inside `root_dir`.
    pub fn new(root_dir: impl Into<PathBuf>, max_bytes: u64) -> Self {
        let root_dir = root_dir.into();
        let lock_file = root_dir.join(".nvme_cache.lock");
        Self {
            root_dir,
            max_bytes,
            lock_file,
        }
    }

    /// Validates cache directory, capacity, and lock path fail-closed.
    pub fn validate(&self) -> Result<(), ObjStoreError> {
        if self.root_dir.as_os_str().is_empty() {
            return Err(ObjStoreError::InvalidConfig(
                "NvmeCacheConfig::root_dir must not be empty".into(),
            ));
        }
        if self.lock_file.as_os_str().is_empty() {
            return Err(ObjStoreError::InvalidConfig(
                "NvmeCacheConfig::lock_file must not be empty".into(),
            ));
        }
        if self.max_bytes == 0 {
            return Err(ObjStoreError::InvalidConfig(
                "NvmeCacheConfig::max_bytes must be > 0".into(),
            ));
        }
        Ok(())
    }
}

/// Snapshot of [`NvmeTieredCache`] hit/miss/eviction counters and on-disk occupancy.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct CacheStats {
    pub hits: u64,
    pub misses: u64,
    pub writes: u64,
    pub evictions: u64,
    pub current_bytes: u64,
    pub entry_count: usize,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct CacheEntry {
    key_hash: String,
    cache_key: String,
    size_bytes: u64,
    last_access_tick: u64,
    content_blake3: [u8; 32],
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct CacheIndex {
    version: u32,
    next_tick: u64,
    #[serde(default)]
    entries: Vec<CacheEntry>,
}

impl Default for CacheIndex {
    fn default() -> Self {
        Self {
            version: CACHE_INDEX_VERSION,
            next_tick: 1,
            entries: Vec::new(),
        }
    }
}

impl CacheIndex {
    fn total_bytes(&self) -> u64 {
        self.entries
            .iter()
            .fold(0u64, |acc, e| acc.saturating_add(e.size_bytes))
    }
}

/// Process-safe local NVMe tiered LRU cache.
///
/// All index mutations, writes, and evictions are serialized across threads (via `Mutex`)
/// and across processes (via `epochfork_core::FileLock`), and every file update is crash-safe
/// via `epochfork_core::atomic_write_bytes`.
pub struct NvmeTieredCache {
    config: NvmeCacheConfig,
    in_proc_lock: Mutex<()>,
    hits: AtomicU64,
    misses: AtomicU64,
    writes: AtomicU64,
    evictions: AtomicU64,
}

impl std::fmt::Debug for NvmeTieredCache {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("NvmeTieredCache")
            .field("config", &self.config)
            .field("hits", &self.hits.load(Ordering::Relaxed))
            .field("misses", &self.misses.load(Ordering::Relaxed))
            .field("writes", &self.writes.load(Ordering::Relaxed))
            .field("evictions", &self.evictions.load(Ordering::Relaxed))
            .finish()
    }
}

impl NvmeTieredCache {
    /// Opens or initializes an NVMe tiered cache rooted at `config.root_dir`.
    pub fn open(config: NvmeCacheConfig) -> Result<Self, ObjStoreError> {
        config.validate()?;
        fs::create_dir_all(config.root_dir.join("objects"))?;
        if let Some(parent) = config.lock_file.parent() {
            if !parent.as_os_str().is_empty() {
                fs::create_dir_all(parent)?;
            }
        }
        Ok(Self {
            config,
            in_proc_lock: Mutex::new(()),
            hits: AtomicU64::new(0),
            misses: AtomicU64::new(0),
            writes: AtomicU64::new(0),
            evictions: AtomicU64::new(0),
        })
    }

    pub fn config(&self) -> &NvmeCacheConfig {
        &self.config
    }

    /// Formats a deterministic logical cache key for an object byte range.
    pub fn range_cache_key(object_key: &str, range: ByteRange) -> String {
        format!("{object_key}@{}..{}", range.start, range.end_exclusive)
    }

    /// Computes the two-level BLAKE3 sharded file path (`objects/<aa>/<bb>/<digest>.bin`)
    /// for a 64-character lowercase hexadecimal digest.
    pub fn object_shard_path(&self, digest_hex: &str) -> PathBuf {
        let p1 = digest_hex.get(0..2).unwrap_or("00");
        let p2 = digest_hex.get(2..4).unwrap_or("00");
        self.config
            .root_dir
            .join("objects")
            .join(p1)
            .join(p2)
            .join(format!("{digest_hex}.bin"))
    }

    fn index_path(&self) -> PathBuf {
        self.config.root_dir.join(CACHE_INDEX_FILENAME)
    }

    fn key_digest_hex(cache_key: &str) -> String {
        hex::encode(blake3::hash(cache_key.as_bytes()).as_bytes())
    }

    fn load_index(&self) -> Result<CacheIndex, ObjStoreError> {
        let path = self.index_path();
        let raw = match fs::read(&path) {
            Ok(bytes) => bytes,
            Err(e) if e.kind() == io::ErrorKind::NotFound => return Ok(CacheIndex::default()),
            Err(e) => return Err(ObjStoreError::Io(e)),
        };
        let index: CacheIndex = ciborium::from_reader(raw.as_slice())
            .map_err(|e| ObjStoreError::Cbor(format!("corrupt cache index.cbor: {e}")))?;
        if index.version != CACHE_INDEX_VERSION {
            return Err(ObjStoreError::Cache(format!(
                "unsupported cache index version {}",
                index.version
            )));
        }
        Ok(index)
    }

    fn save_index(&self, index: &CacheIndex) -> Result<(), ObjStoreError> {
        let mut buf = Vec::with_capacity(256 + index.entries.len() * 128);
        ciborium::into_writer(index, &mut buf)
            .map_err(|e| ObjStoreError::Cbor(format!("serialize cache index.cbor: {e}")))?;
        atomic_write_bytes(&self.index_path(), &buf)?;
        Ok(())
    }

    fn remove_shard_file_if_exists(path: &Path) -> Result<(), ObjStoreError> {
        match fs::remove_file(path) {
            Ok(()) => Ok(()),
            Err(e) if e.kind() == io::ErrorKind::NotFound => Ok(()),
            Err(e) => Err(ObjStoreError::Io(e)),
        }
    }

    /// Looks up `cache_key` in the NVMe cache, verifying BLAKE3 integrity and updating LRU recency.
    pub fn get(&self, cache_key: &str) -> Result<Option<Vec<u8>>, ObjStoreError> {
        let _proc_guard = self
            .in_proc_lock
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let _file_lock = FileLock::acquire_exclusive(&self.config.lock_file)?;

        let mut index = self.load_index()?;
        let digest_hex = Self::key_digest_hex(cache_key);
        let pos = index
            .entries
            .iter()
            .position(|e| e.key_hash == digest_hex && e.cache_key == cache_key);

        let Some(idx) = pos else {
            self.misses.fetch_add(1, Ordering::Relaxed);
            record_event("objstore", "cache_miss", format!("key={cache_key}"), true);
            return Ok(None);
        };

        let shard_path = self.object_shard_path(&digest_hex);
        let bytes = match fs::read(&shard_path) {
            Ok(b) => b,
            Err(e) if e.kind() == io::ErrorKind::NotFound => {
                // Self-heal missing backing file.
                index.entries.swap_remove(idx);
                self.save_index(&index)?;
                self.misses.fetch_add(1, Ordering::Relaxed);
                record_event(
                    "objstore",
                    "cache_stale_miss",
                    format!("key={cache_key}"),
                    false,
                );
                return Ok(None);
            }
            Err(e) => return Err(ObjStoreError::Io(e)),
        };

        let expected_hash = index.entries[idx].content_blake3;
        let actual_hash = *blake3::hash(&bytes).as_bytes();
        check_invariant(
            "objstore",
            actual_hash == expected_hash,
            &format!("NVMe cache BLAKE3 integrity mismatch for '{cache_key}'"),
        )
        .map_err(ObjStoreError::Invariant)?;

        index.entries[idx].last_access_tick = index.next_tick;
        index.next_tick = index.next_tick.saturating_add(1);
        self.save_index(&index)?;

        self.hits.fetch_add(1, Ordering::Relaxed);
        record_event(
            "objstore",
            "cache_hit",
            format!("key={cache_key} bytes={}", bytes.len()),
            true,
        );
        Ok(Some(bytes))
    }

    /// Inserts or updates `cache_key` in the NVMe cache, evicting LRU entries as needed
    /// to keep total occupancy `<= max_bytes`.
    ///
    /// Returns `Ok(true)` if cached, or `Ok(false)` if `data.len() > max_bytes` (skipped).
    pub fn put(&self, cache_key: &str, data: &[u8]) -> Result<bool, ObjStoreError> {
        check_failpoint("objstore.cache.write").map_err(ObjStoreError::Failpoint)?;

        let size = data.len() as u64;
        if size > self.config.max_bytes {
            record_event(
                "objstore",
                "cache_skip_oversize",
                format!(
                    "key={cache_key} size={size} max_bytes={}",
                    self.config.max_bytes
                ),
                true,
            );
            return Ok(false);
        }

        let _proc_guard = self
            .in_proc_lock
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let _file_lock = FileLock::acquire_exclusive(&self.config.lock_file)?;

        let mut index = self.load_index()?;
        let digest_hex = Self::key_digest_hex(cache_key);

        if let Some(existing_idx) = index
            .entries
            .iter()
            .position(|e| e.key_hash == digest_hex && e.cache_key == cache_key)
        {
            index.entries.swap_remove(existing_idx);
        }

        let mut current_bytes = index.total_bytes();
        while current_bytes.saturating_add(size) > self.config.max_bytes
            && !index.entries.is_empty()
        {
            let victim_idx = index
                .entries
                .iter()
                .enumerate()
                .min_by_key(|(_, e)| e.last_access_tick)
                .map(|(i, _)| i)
                .expect("non-empty cache entries");
            let victim = index.entries.swap_remove(victim_idx);
            current_bytes = current_bytes.saturating_sub(victim.size_bytes);
            let victim_path = self.object_shard_path(&victim.key_hash);
            Self::remove_shard_file_if_exists(&victim_path)?;
            self.evictions.fetch_add(1, Ordering::Relaxed);
            record_event(
                "objstore",
                "cache_evict",
                format!(
                    "evicted_key={} bytes={} tick={}",
                    victim.cache_key, victim.size_bytes, victim.last_access_tick
                ),
                true,
            );
        }

        let shard_path = self.object_shard_path(&digest_hex);
        atomic_write_bytes(&shard_path, data)?;

        let content_blake3 = *blake3::hash(data).as_bytes();
        let tick = index.next_tick;
        index.next_tick = index.next_tick.saturating_add(1);
        index.entries.push(CacheEntry {
            key_hash: digest_hex,
            cache_key: cache_key.to_string(),
            size_bytes: size,
            last_access_tick: tick,
            content_blake3,
        });

        check_invariant(
            "objstore",
            index.total_bytes() <= self.config.max_bytes,
            "NVMe cache occupancy exceeded max_bytes after eviction",
        )
        .map_err(ObjStoreError::Invariant)?;

        self.save_index(&index)?;
        self.writes.fetch_add(1, Ordering::Relaxed);
        record_event(
            "objstore",
            "cache_write",
            format!("key={cache_key} bytes={size}"),
            true,
        );
        Ok(true)
    }

    /// Removes a specific `cache_key` if present. Returns `true` if an entry was removed.
    pub fn remove(&self, cache_key: &str) -> Result<bool, ObjStoreError> {
        let _proc_guard = self
            .in_proc_lock
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let _file_lock = FileLock::acquire_exclusive(&self.config.lock_file)?;

        let mut index = self.load_index()?;
        let digest_hex = Self::key_digest_hex(cache_key);
        let Some(pos) = index
            .entries
            .iter()
            .position(|e| e.key_hash == digest_hex && e.cache_key == cache_key)
        else {
            return Ok(false);
        };
        let removed = index.entries.swap_remove(pos);
        Self::remove_shard_file_if_exists(&self.object_shard_path(&removed.key_hash))?;
        self.save_index(&index)?;
        Ok(true)
    }

    /// Invalidates all cached entries whose `cache_key` starts with `key_prefix`
    /// (e.g. `"{object_key}@"` when an object is overwritten or deleted).
    pub fn invalidate_prefix(&self, key_prefix: &str) -> Result<usize, ObjStoreError> {
        let _proc_guard = self
            .in_proc_lock
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let _file_lock = FileLock::acquire_exclusive(&self.config.lock_file)?;

        let mut index = self.load_index()?;
        let mut removed_hashes = Vec::new();
        index.entries.retain(|entry| {
            if entry.cache_key.starts_with(key_prefix) {
                removed_hashes.push(entry.key_hash.clone());
                false
            } else {
                true
            }
        });
        let count = removed_hashes.len();
        for h in removed_hashes {
            Self::remove_shard_file_if_exists(&self.object_shard_path(&h))?;
        }
        if count > 0 {
            self.save_index(&index)?;
            record_event(
                "objstore",
                "cache_invalidate_prefix",
                format!("prefix={key_prefix} removed={count}"),
                true,
            );
        }
        Ok(count)
    }

    /// Empties all entries from the cache and persists an empty index.
    pub fn clear(&self) -> Result<(), ObjStoreError> {
        let _proc_guard = self
            .in_proc_lock
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let _file_lock = FileLock::acquire_exclusive(&self.config.lock_file)?;

        let index = self.load_index()?;
        for entry in &index.entries {
            Self::remove_shard_file_if_exists(&self.object_shard_path(&entry.key_hash))?;
        }
        self.save_index(&CacheIndex::default())?;
        Ok(())
    }

    /// Returns a consistent snapshot of cache counters and live on-disk occupancy.
    pub fn stats(&self) -> Result<CacheStats, ObjStoreError> {
        let _proc_guard = self
            .in_proc_lock
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let _file_lock = FileLock::acquire_exclusive(&self.config.lock_file)?;

        let index = self.load_index()?;
        Ok(CacheStats {
            hits: self.hits.load(Ordering::Relaxed),
            misses: self.misses.load(Ordering::Relaxed),
            writes: self.writes.load(Ordering::Relaxed),
            evictions: self.evictions.load(Ordering::Relaxed),
            current_bytes: index.total_bytes(),
            entry_count: index.entries.len(),
        })
    }
}
