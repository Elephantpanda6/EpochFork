//! Scan-resistant S3-FIFO block cache and reusable Zstd decompression context pool.
//!
//! - [`S3FifoCache`]: Authentic three-queue S3-FIFO (Small FIFO, Main FIFO with frequency
//!   saturation `<= 3`, and metadata-only Ghost FIFO) providing scan-resistance for mixed
//!   sequential shard scans and hot random document reads.
//! - [`ZstdDctxPool`]: Thread-safe bounded pool of `zstd::bulk::Decompressor` contexts,
//!   eliminating per-block `ZSTD_DCtx` heap allocation overhead.

use epochfork_core::debug::{check_failpoint, check_invariant, record_event};
use std::collections::{HashMap, HashSet, VecDeque};
use std::hash::Hash;
use std::path::PathBuf;
use std::sync::{Arc, Mutex};
use thiserror::Error;

/// Maximum frequency counter value for S3-FIFO entries (saturated at 3 per S3-FIFO spec).
pub const S3_FIFO_MAX_FREQ: u8 = 3;

/// Errors returned by [`S3FifoCache`] and [`ZstdDctxPool`].
#[derive(Debug, Error)]
pub enum CacheError {
    #[error("invalid cache configuration: {0}")]
    InvalidConfig(String),
    #[error("injected cache failpoint: {0}")]
    Failpoint(String),
    #[error("cache invariant violation: {0}")]
    Invariant(String),
    #[error("zstd decompression failure: {0}")]
    Decompress(#[from] std::io::Error),
}

/// Default block cache key identifying a byte slice within a shard file.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct BlockCacheKey {
    pub path: PathBuf,
    pub offset: u64,
    pub len: usize,
}

impl BlockCacheKey {
    pub fn new(path: impl Into<PathBuf>, offset: u64, len: usize) -> Self {
        Self {
            path: path.into(),
            offset,
            len,
        }
    }
}

/// Configuration for [`S3FifoCache`].
#[derive(Debug, Clone, PartialEq)]
pub struct S3FifoConfig {
    /// Maximum total payload bytes retained across the Small and Main queues.
    pub max_bytes: usize,
    /// Fraction of `max_bytes` budgeted to the Small probation queue (`0.0 < r < 1.0`, default `0.10`).
    pub small_queue_ratio: f64,
    /// Maximum number of evicted Small-queue keys retained in the Ghost FIFO (default `4096`).
    pub ghost_capacity: usize,
}

impl Default for S3FifoConfig {
    fn default() -> Self {
        Self {
            max_bytes: 256 * 1024 * 1024,
            small_queue_ratio: 0.10,
            ghost_capacity: 4096,
        }
    }
}

impl S3FifoConfig {
    /// Validates cache configuration parameters.
    pub fn validate(&self) -> Result<(), CacheError> {
        if self.max_bytes == 0 {
            return Err(CacheError::InvalidConfig(
                "max_bytes must be greater than 0".into(),
            ));
        }
        if !self.small_queue_ratio.is_finite()
            || self.small_queue_ratio <= 0.0
            || self.small_queue_ratio >= 1.0
        {
            return Err(CacheError::InvalidConfig(format!(
                "small_queue_ratio must be finite and in (0.0, 1.0), got {}",
                self.small_queue_ratio
            )));
        }
        if self.ghost_capacity == 0 {
            return Err(CacheError::InvalidConfig(
                "ghost_capacity must be greater than 0".into(),
            ));
        }
        Ok(())
    }

    /// Byte budget allocated to the Small probation FIFO.
    pub fn small_max_bytes(&self) -> usize {
        if self.max_bytes <= 1 {
            return self.max_bytes;
        }
        let raw = ((self.max_bytes as f64) * self.small_queue_ratio).round() as usize;
        raw.clamp(1, self.max_bytes - 1)
    }

    /// Byte budget allocated to the Main protected FIFO.
    pub fn main_max_bytes(&self) -> usize {
        self.max_bytes.saturating_sub(self.small_max_bytes())
    }
}

/// Snapshot of runtime counters for [`S3FifoCache`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct S3FifoStats {
    pub hits: u64,
    pub misses: u64,
    pub evictions: u64,
    pub promotions: u64,
    pub ghost_hits: u64,
    pub current_bytes: usize,
    pub small_bytes: usize,
    pub main_bytes: usize,
    pub entries: usize,
    pub ghost_entries: usize,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum QueueKind {
    Small,
    Main,
}

struct CacheEntry {
    value: Arc<Vec<u8>>,
    bytes: usize,
    freq: u8,
    queue: QueueKind,
    generation: u64,
}

struct S3FifoInner<K> {
    entries: HashMap<K, CacheEntry>,
    small_queue: VecDeque<(K, u64)>,
    main_queue: VecDeque<(K, u64)>,
    ghost_queue: VecDeque<K>,
    ghost_set: HashSet<K>,
    small_bytes: usize,
    main_bytes: usize,
    next_generation: u64,
    hits: u64,
    misses: u64,
    evictions: u64,
    promotions: u64,
    ghost_hits: u64,
}

impl<K: Eq + Hash + Clone> S3FifoInner<K> {
    fn new() -> Self {
        Self {
            entries: HashMap::new(),
            small_queue: VecDeque::new(),
            main_queue: VecDeque::new(),
            ghost_queue: VecDeque::new(),
            ghost_set: HashSet::new(),
            small_bytes: 0,
            main_bytes: 0,
            next_generation: 1,
            hits: 0,
            misses: 0,
            evictions: 0,
            promotions: 0,
            ghost_hits: 0,
        }
    }

    fn alloc_generation(&mut self) -> u64 {
        let g = self.next_generation;
        self.next_generation = self.next_generation.wrapping_add(1).max(1);
        g
    }

    fn total_bytes(&self) -> usize {
        self.small_bytes + self.main_bytes
    }

    fn insert_ghost(&mut self, key: K, ghost_capacity: usize) {
        if self.ghost_set.insert(key.clone()) {
            self.ghost_queue.push_back(key);
        }
        while self.ghost_set.len() > ghost_capacity {
            let Some(oldest) = self.ghost_queue.pop_front() else {
                break;
            };
            self.ghost_set.remove(&oldest);
        }
        // Periodically compact stale ghost queue entries if ghost_set shrank due to ghost hits.
        if self.ghost_queue.len() > ghost_capacity.saturating_mul(2).max(64) {
            self.ghost_queue.retain(|k| self.ghost_set.contains(k));
        }
    }
}

/// Thread-safe authentic S3-FIFO three-queue block cache.
///
/// - New blocks enter the Small FIFO unless their key is present in the Ghost FIFO, in which
///   case they are admitted directly to the Main FIFO.
/// - Cache hits saturate the entry's frequency counter at `<= 3`.
/// - Eviction from Small promotes accessed entries (`freq > 0`) to Main and evicts untouched
///   one-hit-wonders (`freq == 0`) to the Ghost FIFO, protecting hot working sets from scans.
/// - Eviction from Main gives entries with `freq > 0` a second chance (`freq -= 1`, re-queued
///   at tail of Main) and evicts entries whose `freq == 0`.
pub struct S3FifoCache<K = BlockCacheKey> {
    config: S3FifoConfig,
    inner: Mutex<S3FifoInner<K>>,
}

impl<K: Eq + Hash + Clone> S3FifoCache<K> {
    /// Creates a new S3-FIFO cache after validating `config`.
    pub fn new(config: S3FifoConfig) -> Result<Self, CacheError> {
        config.validate()?;
        Ok(Self {
            config,
            inner: Mutex::new(S3FifoInner::new()),
        })
    }

    /// Returns the immutable configuration of this cache.
    pub fn config(&self) -> &S3FifoConfig {
        &self.config
    }

    /// Looks up `key`, incrementing its saturated frequency counter (`<= 3`) on hit.
    pub fn get(&self, key: &K) -> Option<Arc<Vec<u8>>> {
        let mut inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(entry) = inner.entries.get_mut(key) {
            entry.freq = entry.freq.saturating_add(1).min(S3_FIFO_MAX_FREQ);
            let value = Arc::clone(&entry.value);
            inner.hits += 1;
            Some(value)
        } else {
            inner.misses += 1;
            None
        }
    }

    /// Returns `true` if `key` is currently resident in Small or Main without altering frequency.
    pub fn contains_key(&self, key: &K) -> bool {
        let inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        inner.entries.contains_key(key)
    }

    /// Returns `true` if `key` is currently tracked in the Ghost FIFO.
    pub fn contains_ghost(&self, key: &K) -> bool {
        let inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        inner.ghost_set.contains(key)
    }

    /// Inserts or replaces `key` with `value`, running S3-FIFO eviction when budgets are exceeded.
    pub fn put(&self, key: K, value: Arc<Vec<u8>>) -> Result<(), CacheError> {
        let incoming_bytes = value.len();
        let small_max = self.config.small_max_bytes();
        let main_max = self.config.main_max_bytes();

        let mut inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());

        // Never violate max_bytes with a single oversized block.
        if incoming_bytes > self.config.max_bytes {
            if let Some(old) = inner.entries.remove(&key) {
                match old.queue {
                    QueueKind::Small => inner.small_bytes = inner.small_bytes.saturating_sub(old.bytes),
                    QueueKind::Main => inner.main_bytes = inner.main_bytes.saturating_sub(old.bytes),
                }
            }
            record_event(
                "io",
                "cache_skip_oversized",
                format!(
                    "incoming_bytes={} max_bytes={}",
                    incoming_bytes, self.config.max_bytes
                ),
                true,
            );
            return Ok(());
        }

        // Updating an already-cached key preserves its queue membership and FIFO slot.
        if inner.entries.contains_key(&key) {
            if let Some(entry) = inner.entries.get_mut(&key) {
                let old_bytes = entry.bytes;
                let queue = entry.queue;
                entry.value = value;
                entry.bytes = incoming_bytes;
                match queue {
                    QueueKind::Small => {
                        inner.small_bytes =
                            inner.small_bytes.saturating_sub(old_bytes) + incoming_bytes;
                    }
                    QueueKind::Main => {
                        inner.main_bytes =
                            inner.main_bytes.saturating_sub(old_bytes) + incoming_bytes;
                    }
                }
            }
            self.enforce_total_budget(&mut inner, 0, small_max, main_max)?;
            check_invariant(
                "io",
                inner.total_bytes() <= self.config.max_bytes,
                "S3-FIFO total_bytes exceeded max_bytes after update",
            )
            .map_err(CacheError::Invariant)?;
            return Ok(());
        }

        // Admit into Main on Ghost hit, otherwise into Small.
        let target_queue = if inner.ghost_set.remove(&key) {
            inner.ghost_hits += 1;
            if main_max > 0 {
                QueueKind::Main
            } else {
                QueueKind::Small
            }
        } else {
            QueueKind::Small
        };

        // Guard against unbounded 0-byte entries.
        if incoming_bytes == 0 && inner.entries.len() >= self.config.max_bytes {
            if !self.evict_one_from_small(&mut inner, main_max)? {
                let _ = self.evict_one_from_main(&mut inner)?;
            }
        }

        match target_queue {
            QueueKind::Small => {
                while inner.small_bytes.saturating_add(incoming_bytes) > small_max
                    && !inner.small_queue.is_empty()
                {
                    if !self.evict_one_from_small(&mut inner, main_max)? {
                        break;
                    }
                }
                self.enforce_total_budget(&mut inner, incoming_bytes, small_max, main_max)?;
            }
            QueueKind::Main => {
                while main_max > 0
                    && inner.main_bytes.saturating_add(incoming_bytes) > main_max
                    && !inner.main_queue.is_empty()
                {
                    if !self.evict_one_from_main(&mut inner)? {
                        break;
                    }
                }
                self.enforce_total_budget(&mut inner, incoming_bytes, small_max, main_max)?;
            }
        }

        let entry_gen = inner.alloc_generation();
        inner.entries.insert(
            key.clone(),
            CacheEntry {
                value,
                bytes: incoming_bytes,
                freq: 0,
                queue: target_queue,
                generation: entry_gen,
            },
        );
        match target_queue {
            QueueKind::Small => {
                inner.small_bytes += incoming_bytes;
                inner.small_queue.push_back((key, entry_gen));
            }
            QueueKind::Main => {
                inner.main_bytes += incoming_bytes;
                inner.main_queue.push_back((key, entry_gen));
            }
        }

        check_invariant(
            "io",
            inner.total_bytes() <= self.config.max_bytes,
            "S3-FIFO total_bytes exceeded max_bytes after insert",
        )
        .map_err(CacheError::Invariant)?;

        Ok(())
    }

    /// Convenience helper wrapping `value` in an `Arc` and inserting it into the cache.
    pub fn insert_bytes(&self, key: K, value: Vec<u8>) -> Result<Arc<Vec<u8>>, CacheError> {
        let arc = Arc::new(value);
        self.put(key, Arc::clone(&arc))?;
        Ok(arc)
    }

    /// Removes `key` from the cache if present, returning its payload.
    pub fn remove(&self, key: &K) -> Option<Arc<Vec<u8>>> {
        let mut inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        let old = inner.entries.remove(key)?;
        match old.queue {
            QueueKind::Small => inner.small_bytes = inner.small_bytes.saturating_sub(old.bytes),
            QueueKind::Main => inner.main_bytes = inner.main_bytes.saturating_sub(old.bytes),
        }
        Some(old.value)
    }

    /// Drops all cached payloads and ghost metadata, preserving cumulative hit/miss/eviction counters.
    pub fn clear(&self) {
        let mut inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        inner.entries.clear();
        inner.small_queue.clear();
        inner.main_queue.clear();
        inner.ghost_queue.clear();
        inner.ghost_set.clear();
        inner.small_bytes = 0;
        inner.main_bytes = 0;
    }

    /// Returns a point-in-time snapshot of cache statistics.
    pub fn stats(&self) -> S3FifoStats {
        let inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        S3FifoStats {
            hits: inner.hits,
            misses: inner.misses,
            evictions: inner.evictions,
            promotions: inner.promotions,
            ghost_hits: inner.ghost_hits,
            current_bytes: inner.total_bytes(),
            small_bytes: inner.small_bytes,
            main_bytes: inner.main_bytes,
            entries: inner.entries.len(),
            ghost_entries: inner.ghost_set.len(),
        }
    }

    fn enforce_total_budget(
        &self,
        inner: &mut S3FifoInner<K>,
        incoming_bytes: usize,
        small_max: usize,
        main_max: usize,
    ) -> Result<(), CacheError> {
        while inner.total_bytes().saturating_add(incoming_bytes) > self.config.max_bytes {
            let evicted = if !inner.small_queue.is_empty()
                && (inner.small_bytes >= small_max || inner.main_queue.is_empty())
            {
                self.evict_one_from_small(inner, main_max)?
            } else if !inner.main_queue.is_empty() {
                self.evict_one_from_main(inner)?
            } else if !inner.small_queue.is_empty() {
                self.evict_one_from_small(inner, main_max)?
            } else {
                false
            };
            if !evicted {
                break;
            }
        }
        Ok(())
    }

    fn evict_one_from_small(
        &self,
        inner: &mut S3FifoInner<K>,
        main_max: usize,
    ) -> Result<bool, CacheError> {
        while let Some((key, entry_gen)) = inner.small_queue.pop_front() {
            let is_live = inner.entries.get(&key).is_some_and(|e| {
                e.queue == QueueKind::Small && e.generation == entry_gen
            });
            if !is_live {
                continue;
            }

            let (freq, bytes) = {
                let e = inner.entries.get(&key).expect("live small entry");
                (e.freq, e.bytes)
            };

            if freq > 0 && main_max >= bytes {
                // Promote hot Small entry to Main FIFO (reset freq to 0 per S3-FIFO spec).
                let next_gen = inner.alloc_generation();
                if let Some(e) = inner.entries.get_mut(&key) {
                    e.freq = 0;
                    e.queue = QueueKind::Main;
                    e.generation = next_gen;
                }
                inner.small_bytes = inner.small_bytes.saturating_sub(bytes);
                inner.main_bytes += bytes;
                inner.main_queue.push_back((key, next_gen));
                inner.promotions += 1;

                while main_max > 0 && inner.main_bytes > main_max {
                    if !self.evict_one_from_main(inner)? {
                        break;
                    }
                }
                return Ok(true);
            }

            // Untouched entry (freq == 0): check failpoint before mutating cache state.
            if let Err(msg) = check_failpoint("io.cache.evict") {
                inner.small_queue.push_front((key, entry_gen));
                return Err(CacheError::Failpoint(msg));
            }

            inner.entries.remove(&key);
            inner.small_bytes = inner.small_bytes.saturating_sub(bytes);
            inner.insert_ghost(key, self.config.ghost_capacity);
            inner.evictions += 1;
            record_event(
                "io",
                "cache_evict_small",
                format!(
                    "evicted_bytes={bytes} small_bytes={} main_bytes={}",
                    inner.small_bytes, inner.main_bytes
                ),
                true,
            );
            return Ok(true);
        }
        Ok(false)
    }

    fn evict_one_from_main(&self, inner: &mut S3FifoInner<K>) -> Result<bool, CacheError> {
        while let Some((key, entry_gen)) = inner.main_queue.pop_front() {
            let is_live = inner.entries.get(&key).is_some_and(|e| {
                e.queue == QueueKind::Main && e.generation == entry_gen
            });
            if !is_live {
                continue;
            }

            let (freq, bytes) = {
                let e = inner.entries.get(&key).expect("live main entry");
                (e.freq, e.bytes)
            };

            if freq > 0 {
                // Second chance: decrement frequency and re-insert at Main tail.
                let next_gen = inner.alloc_generation();
                if let Some(e) = inner.entries.get_mut(&key) {
                    e.freq -= 1;
                    e.generation = next_gen;
                }
                inner.main_queue.push_back((key, next_gen));
                continue;
            }

            if let Err(msg) = check_failpoint("io.cache.evict") {
                inner.main_queue.push_front((key, entry_gen));
                return Err(CacheError::Failpoint(msg));
            }

            inner.entries.remove(&key);
            inner.main_bytes = inner.main_bytes.saturating_sub(bytes);
            inner.evictions += 1;
            record_event(
                "io",
                "cache_evict_main",
                format!(
                    "evicted_bytes={bytes} small_bytes={} main_bytes={}",
                    inner.small_bytes, inner.main_bytes
                ),
                true,
            );
            return Ok(true);
        }
        Ok(false)
    }
}

/// Configuration for [`ZstdDctxPool`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ZstdDctxPoolConfig {
    /// Maximum number of idle `zstd::bulk::Decompressor` instances retained in the pool.
    pub max_contexts: usize,
}

impl Default for ZstdDctxPoolConfig {
    fn default() -> Self {
        Self { max_contexts: 16 }
    }
}

impl ZstdDctxPoolConfig {
    pub fn validate(&self) -> Result<(), CacheError> {
        if self.max_contexts == 0 {
            return Err(CacheError::InvalidConfig(
                "max_contexts must be greater than 0".into(),
            ));
        }
        Ok(())
    }
}

/// Snapshot of runtime counters for [`ZstdDctxPool`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct ZstdPoolStats {
    pub idle_contexts: usize,
    pub max_contexts: usize,
    pub created: u64,
    pub reused: u64,
    pub returned: u64,
    pub dropped_overflow: u64,
}

struct ZstdPoolInner {
    idle: Vec<zstd::bulk::Decompressor<'static>>,
    created: u64,
    reused: u64,
    returned: u64,
    dropped_overflow: u64,
}

/// Thread-safe reusable pool of `zstd::bulk::Decompressor` contexts bounded to `max_contexts`.
pub struct ZstdDctxPool {
    config: ZstdDctxPoolConfig,
    inner: Mutex<ZstdPoolInner>,
}

impl ZstdDctxPool {
    /// Creates a new Zstd decompression context pool.
    pub fn new(config: ZstdDctxPoolConfig) -> Result<Self, CacheError> {
        config.validate()?;
        Ok(Self {
            inner: Mutex::new(ZstdPoolInner {
                idle: Vec::with_capacity(config.max_contexts.min(64)),
                created: 0,
                reused: 0,
                returned: 0,
                dropped_overflow: 0,
            }),
            config,
        })
    }

    /// Convenience constructor with an explicit `max_contexts` cap.
    pub fn with_max_contexts(max_contexts: usize) -> Result<Self, CacheError> {
        Self::new(ZstdDctxPoolConfig { max_contexts })
    }

    /// Returns the immutable configuration for this pool.
    pub fn config(&self) -> &ZstdDctxPoolConfig {
        &self.config
    }

    /// Acquires a reusable Zstd decompressor from the pool (or allocates a new one if empty).
    pub fn acquire(&self) -> Result<PooledDecompressor<'_>, CacheError> {
        let maybe_dctx = {
            let mut inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
            if let Some(dctx) = inner.idle.pop() {
                inner.reused += 1;
                Some(dctx)
            } else {
                None
            }
        };

        let dctx = match maybe_dctx {
            Some(d) => d,
            None => {
                let d = zstd::bulk::Decompressor::new()?;
                let mut inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
                inner.created += 1;
                record_event(
                    "io",
                    "zstd_dctx_create",
                    format!("created={} max_contexts={}", inner.created, self.config.max_contexts),
                    true,
                );
                d
            }
        };

        Ok(PooledDecompressor {
            pool: self,
            dctx: Some(dctx),
        })
    }

    /// Decompresses `compressed` into a newly allocated buffer of up to `max_uncompressed` bytes.
    pub fn decompress(
        &self,
        compressed: &[u8],
        max_uncompressed: usize,
    ) -> Result<Vec<u8>, CacheError> {
        check_failpoint("io.zstd.decompress").map_err(CacheError::Failpoint)?;
        let mut guard = self.acquire()?;
        guard.decompress(compressed, max_uncompressed)
    }

    /// Decompresses `compressed` directly into caller-provided `dst`, returning bytes written.
    pub fn decompress_to_buffer(
        &self,
        compressed: &[u8],
        dst: &mut [u8],
    ) -> Result<usize, CacheError> {
        check_failpoint("io.zstd.decompress").map_err(CacheError::Failpoint)?;
        let mut guard = self.acquire()?;
        guard.decompress_to_buffer(compressed, dst)
    }

    /// Drops all currently idle contexts from the pool.
    pub fn clear_idle(&self) {
        let mut inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        inner.idle.clear();
    }

    /// Returns a point-in-time snapshot of pool statistics.
    pub fn stats(&self) -> ZstdPoolStats {
        let inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        ZstdPoolStats {
            idle_contexts: inner.idle.len(),
            max_contexts: self.config.max_contexts,
            created: inner.created,
            reused: inner.reused,
            returned: inner.returned,
            dropped_overflow: inner.dropped_overflow,
        }
    }

    fn release(&self, dctx: zstd::bulk::Decompressor<'static>) {
        let mut inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        if inner.idle.len() < self.config.max_contexts {
            inner.idle.push(dctx);
            inner.returned += 1;
        } else {
            inner.dropped_overflow += 1;
        }
    }
}

/// RAII lease for a pooled `zstd::bulk::Decompressor`.
pub struct PooledDecompressor<'a> {
    pool: &'a ZstdDctxPool,
    dctx: Option<zstd::bulk::Decompressor<'static>>,
}

impl PooledDecompressor<'_> {
    /// Decompresses `compressed` into a `Vec<u8>` with capacity `max_uncompressed`.
    pub fn decompress(
        &mut self,
        compressed: &[u8],
        max_uncompressed: usize,
    ) -> Result<Vec<u8>, CacheError> {
        let dctx = self.dctx.as_mut().expect("pooled decompressor active");
        Ok(dctx.decompress(compressed, max_uncompressed)?)
    }

    /// Decompresses `compressed` into `dst`, returning the number of uncompressed bytes written.
    pub fn decompress_to_buffer(
        &mut self,
        compressed: &[u8],
        dst: &mut [u8],
    ) -> Result<usize, CacheError> {
        let dctx = self.dctx.as_mut().expect("pooled decompressor active");
        Ok(dctx.decompress_to_buffer(compressed, dst)?)
    }
}

impl Drop for PooledDecompressor<'_> {
    fn drop(&mut self) {
        if let Some(dctx) = self.dctx.take() {
            self.pool.release(dctx);
        }
    }
}
