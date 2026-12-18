//! High-performance cross-platform block I/O, scan-resistant S3-FIFO caching,
//! reusable Zstd decompression pooling, and bounded LRU file-descriptor management.

pub mod backend;
pub mod cache;
pub mod fd_pool;

pub use backend::{
    AsyncBlockReader, CompletionEntry, InMemoryBlockReader, IoBackendError, LocalBlockReader,
    LocalBlockReaderConfig, ReadRequest, ReadResult, SubmissionBatch, SubmissionEntry,
    UringQueueConfig,
};
pub use cache::{
    BlockCacheKey, CacheError, PooledDecompressor, S3FifoCache, S3FifoConfig, S3FifoStats,
    ZstdDctxPool, ZstdDctxPoolConfig, ZstdPoolStats, S3_FIFO_MAX_FREQ,
};
pub use fd_pool::{FdPoolConfig, FdPoolError, FdPoolStats, LruFdPool, SharedIndexReader};

use epochfork_core::debug::{check_invariant, record_event};
use std::collections::HashMap;
use std::path::Path;
use std::sync::Arc;
use thiserror::Error;

/// Errors returned by [`CachedBlockReader`].
#[derive(Debug, Error)]
pub enum CachedBlockReaderError {
    #[error("I/O backend error: {0}")]
    Backend(#[from] IoBackendError),
    #[error("cache or codec error: {0}")]
    Cache(#[from] CacheError),
    #[error("invalid cached block reader configuration: {0}")]
    InvalidConfig(String),
    #[error("decompressed block size mismatch: expected {expected} bytes, got {actual}")]
    DecompressedSizeMismatch { expected: usize, actual: usize },
    #[error("cached reader invariant violation: {0}")]
    Invariant(String),
}

/// Configuration for [`CachedBlockReader`].
#[derive(Debug, Clone, PartialEq)]
pub struct CachedBlockReaderConfig {
    /// Scan-resistant S3-FIFO block cache settings.
    pub cache: S3FifoConfig,
    /// Bounded Zstd decompression context pool settings.
    pub zstd_pool: ZstdDctxPoolConfig,
    /// When `true` (default), compressed block reads cache decompressed bytes so repeat reads
    /// avoid both disk I/O and Zstd decompression. When `false`, compressed bytes are cached.
    pub cache_decompressed: bool,
}

impl Default for CachedBlockReaderConfig {
    fn default() -> Self {
        Self {
            cache: S3FifoConfig::default(),
            zstd_pool: ZstdDctxPoolConfig::default(),
            cache_decompressed: true,
        }
    }
}

impl CachedBlockReaderConfig {
    /// Validates nested cache and Zstd context pool configurations.
    pub fn validate(&self) -> Result<(), CachedBlockReaderError> {
        self.cache.validate()?;
        self.zstd_pool.validate()?;
        Ok(())
    }
}

/// High-level zero-amplification cached block reader combining an [`AsyncBlockReader`],
/// scan-resistant [`S3FifoCache`], and reusable [`ZstdDctxPool`].
pub struct CachedBlockReader<B: AsyncBlockReader> {
    backend: B,
    cache: S3FifoCache<BlockCacheKey>,
    zstd_pool: ZstdDctxPool,
    config: CachedBlockReaderConfig,
}

impl<B: AsyncBlockReader> CachedBlockReader<B> {
    /// Creates a new [`CachedBlockReader`] wrapping `backend` after validating `config`.
    pub fn new(backend: B, config: CachedBlockReaderConfig) -> Result<Self, CachedBlockReaderError> {
        config.validate()?;
        let cache = S3FifoCache::new(config.cache.clone())?;
        let zstd_pool = ZstdDctxPool::new(config.zstd_pool.clone())?;
        Ok(Self {
            backend,
            cache,
            zstd_pool,
            config,
        })
    }

    /// Returns a reference to the underlying [`AsyncBlockReader`] backend.
    pub fn backend(&self) -> &B {
        &self.backend
    }

    /// Returns a reference to the internal [`S3FifoCache`].
    pub fn cache(&self) -> &S3FifoCache<BlockCacheKey> {
        &self.cache
    }

    /// Returns a reference to the internal [`ZstdDctxPool`].
    pub fn zstd_pool(&self) -> &ZstdDctxPool {
        &self.zstd_pool
    }

    /// Returns the immutable configuration for this reader.
    pub fn config(&self) -> &CachedBlockReaderConfig {
        &self.config
    }

    /// Snapshot of S3-FIFO block cache counters.
    pub fn cache_stats(&self) -> S3FifoStats {
        self.cache.stats()
    }

    /// Snapshot of Zstd decompression context pool counters.
    pub fn zstd_stats(&self) -> ZstdPoolStats {
        self.zstd_pool.stats()
    }

    /// Reads an uncompressed block slice, serving from [`S3FifoCache`] on hit or fetching via
    /// the backend on miss.
    pub fn read_raw_block(
        &self,
        path: &Path,
        offset: u64,
        len: usize,
    ) -> Result<Arc<Vec<u8>>, CachedBlockReaderError> {
        let key = BlockCacheKey::new(path, offset, len);
        if let Some(hit) = self.cache.get(&key) {
            return Ok(hit);
        }

        let bytes = self.backend.read_at(path, offset, len)?;
        let arc = Arc::new(bytes);
        self.cache.put(key, Arc::clone(&arc))?;
        Ok(arc)
    }

    /// Reads a Zstd-compressed shard block and returns its exact `expected_uncompressed_len`
    /// uncompressed payload.
    ///
    /// When `config.cache_decompressed` is `true`, cache hits bypass both backend I/O and Zstd
    /// decompression completely.
    pub fn read_compressed_block(
        &self,
        path: &Path,
        offset: u64,
        compressed_len: usize,
        expected_uncompressed_len: usize,
    ) -> Result<Arc<Vec<u8>>, CachedBlockReaderError> {
        let key = BlockCacheKey::new(path, offset, compressed_len);

        if self.config.cache_decompressed {
            if let Some(hit) = self.cache.get(&key) {
                if hit.len() != expected_uncompressed_len {
                    return Err(CachedBlockReaderError::DecompressedSizeMismatch {
                        expected: expected_uncompressed_len,
                        actual: hit.len(),
                    });
                }
                return Ok(hit);
            }

            let compressed = self.backend.read_at(path, offset, compressed_len)?;
            let raw = self
                .zstd_pool
                .decompress(&compressed, expected_uncompressed_len)?;
            if raw.len() != expected_uncompressed_len {
                return Err(CachedBlockReaderError::DecompressedSizeMismatch {
                    expected: expected_uncompressed_len,
                    actual: raw.len(),
                });
            }
            let arc = Arc::new(raw);
            self.cache.put(key, Arc::clone(&arc))?;
            return Ok(arc);
        }

        let compressed = self.read_raw_block(path, offset, compressed_len)?;
        let raw = self
            .zstd_pool
            .decompress(&compressed, expected_uncompressed_len)?;
        if raw.len() != expected_uncompressed_len {
            return Err(CachedBlockReaderError::DecompressedSizeMismatch {
                expected: expected_uncompressed_len,
                actual: raw.len(),
            });
        }
        Ok(Arc::new(raw))
    }

    /// Zero-amplification batch read for raw blocks: serves hits directly from [`S3FifoCache`],
    /// deduplicates duplicate misses within the batch, and issues at most one backend `read_batch`
    /// call for the unique missing blocks.
    pub fn read_raw_batch(
        &self,
        reqs: &[ReadRequest],
    ) -> Result<Vec<Arc<Vec<u8>>>, CachedBlockReaderError> {
        if reqs.is_empty() {
            return Ok(Vec::new());
        }

        let mut results: Vec<Option<Arc<Vec<u8>>>> = vec![None; reqs.len()];
        let mut unique_keys: Vec<BlockCacheKey> = Vec::new();
        let mut unique_reqs: Vec<ReadRequest> = Vec::new();
        let mut miss_key_to_idx: HashMap<BlockCacheKey, usize> = HashMap::new();
        let mut pending_slots: Vec<(usize, usize)> = Vec::new();

        for (slot_idx, req) in reqs.iter().enumerate() {
            let key = BlockCacheKey::new(&req.path, req.offset, req.len);
            if let Some(hit) = self.cache.get(&key) {
                results[slot_idx] = Some(hit);
            } else {
                let miss_idx = if let Some(&existing) = miss_key_to_idx.get(&key) {
                    existing
                } else {
                    let idx = unique_reqs.len();
                    miss_key_to_idx.insert(key.clone(), idx);
                    unique_keys.push(key);
                    unique_reqs.push(req.clone());
                    idx
                };
                pending_slots.push((slot_idx, miss_idx));
            }
        }

        if !unique_reqs.is_empty() {
            let fetched = self.backend.read_batch(&unique_reqs)?;
            check_invariant(
                "io",
                fetched.len() == unique_reqs.len(),
                "CachedBlockReader::read_raw_batch backend length mismatch",
            )
            .map_err(CachedBlockReaderError::Invariant)?;

            let mut fetched_arcs = Vec::with_capacity(fetched.len());
            for (key, bytes) in unique_keys.into_iter().zip(fetched) {
                let arc = Arc::new(bytes);
                self.cache.put(key, Arc::clone(&arc))?;
                fetched_arcs.push(arc);
            }

            for (slot_idx, miss_idx) in pending_slots {
                results[slot_idx] = Some(Arc::clone(&fetched_arcs[miss_idx]));
            }
        }

        record_event(
            "io",
            "cached_read_raw_batch",
            format!("total={} fetched_misses={}", reqs.len(), unique_reqs.len()),
            true,
        );

        results
            .into_iter()
            .enumerate()
            .map(|(i, slot)| {
                slot.ok_or_else(|| {
                    CachedBlockReaderError::Invariant(format!("unfilled batch slot {i}"))
                })
            })
            .collect()
    }

    /// Zero-amplification batch read for Zstd-compressed blocks `(request, expected_uncompressed_len)`.
    pub fn read_compressed_batch(
        &self,
        reqs: &[(ReadRequest, usize)],
    ) -> Result<Vec<Arc<Vec<u8>>>, CachedBlockReaderError> {
        if reqs.is_empty() {
            return Ok(Vec::new());
        }

        if !self.config.cache_decompressed {
            let raw_reqs: Vec<ReadRequest> = reqs.iter().map(|(r, _)| r.clone()).collect();
            let compressed_blocks = self.read_raw_batch(&raw_reqs)?;
            let mut out = Vec::with_capacity(reqs.len());
            for (compressed, &(_, expected_len)) in compressed_blocks.iter().zip(reqs.iter()) {
                let raw = self.zstd_pool.decompress(compressed, expected_len)?;
                if raw.len() != expected_len {
                    return Err(CachedBlockReaderError::DecompressedSizeMismatch {
                        expected: expected_len,
                        actual: raw.len(),
                    });
                }
                out.push(Arc::new(raw));
            }
            return Ok(out);
        }

        let mut results: Vec<Option<Arc<Vec<u8>>>> = vec![None; reqs.len()];
        let mut unique_keys: Vec<(BlockCacheKey, usize)> = Vec::new();
        let mut unique_reqs: Vec<ReadRequest> = Vec::new();
        let mut miss_key_to_idx: HashMap<(BlockCacheKey, usize), usize> = HashMap::new();
        let mut pending_slots: Vec<(usize, usize)> = Vec::new();

        for (slot_idx, (req, expected_len)) in reqs.iter().enumerate() {
            let key = BlockCacheKey::new(&req.path, req.offset, req.len);
            if let Some(hit) = self.cache.get(&key) {
                if hit.len() != *expected_len {
                    return Err(CachedBlockReaderError::DecompressedSizeMismatch {
                        expected: *expected_len,
                        actual: hit.len(),
                    });
                }
                results[slot_idx] = Some(hit);
            } else {
                let dedup_key = (key.clone(), *expected_len);
                let miss_idx = if let Some(&existing) = miss_key_to_idx.get(&dedup_key) {
                    existing
                } else {
                    let idx = unique_reqs.len();
                    miss_key_to_idx.insert(dedup_key.clone(), idx);
                    unique_keys.push(dedup_key);
                    unique_reqs.push(req.clone());
                    idx
                };
                pending_slots.push((slot_idx, miss_idx));
            }
        }

        if !unique_reqs.is_empty() {
            let fetched = self.backend.read_batch(&unique_reqs)?;
            check_invariant(
                "io",
                fetched.len() == unique_reqs.len(),
                "CachedBlockReader::read_compressed_batch backend length mismatch",
            )
            .map_err(CachedBlockReaderError::Invariant)?;

            let mut decoded_arcs = Vec::with_capacity(fetched.len());
            for ((key, expected_len), compressed) in unique_keys.into_iter().zip(fetched) {
                let raw = self.zstd_pool.decompress(&compressed, expected_len)?;
                if raw.len() != expected_len {
                    return Err(CachedBlockReaderError::DecompressedSizeMismatch {
                        expected: expected_len,
                        actual: raw.len(),
                    });
                }
                let arc = Arc::new(raw);
                self.cache.put(key, Arc::clone(&arc))?;
                decoded_arcs.push(arc);
            }

            for (slot_idx, miss_idx) in pending_slots {
                results[slot_idx] = Some(Arc::clone(&decoded_arcs[miss_idx]));
            }
        }

        record_event(
            "io",
            "cached_read_compressed_batch",
            format!("total={} fetched_misses={}", reqs.len(), unique_reqs.len()),
            true,
        );

        results
            .into_iter()
            .enumerate()
            .map(|(i, slot)| {
                slot.ok_or_else(|| {
                    CachedBlockReaderError::Invariant(format!("unfilled batch slot {i}"))
                })
            })
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use epochfork_core::debug::{
        clear_failpoint, debug_config, register_failpoint, set_global_debug_config,
        BackendOverride, DebugConfig, FailpointAction,
    };
    use std::path::PathBuf;
    use std::sync::RwLock;

    /// Isolates tests that mutate global `epochfork_core::debug` failpoints or `DebugConfig`
    /// while letting all read-only tests execute concurrently.
    static GLOBAL_DEBUG_LOCK: RwLock<()> = RwLock::new(());

    struct FailpointGuard(&'static str);
    impl Drop for FailpointGuard {
        fn drop(&mut self) {
            clear_failpoint(self.0);
        }
    }

    struct DebugConfigGuard(DebugConfig);
    impl Drop for DebugConfigGuard {
        fn drop(&mut self) {
            set_global_debug_config(self.0.clone());
        }
    }

    struct TempDirGuard(PathBuf);
    impl TempDirGuard {
        fn create(label: &str) -> Self {
            let dir = std::env::temp_dir().join(format!(
                "epochfork_io_test_{label}_{}",
                std::process::id()
            ));
            let _ = std::fs::remove_dir_all(&dir);
            std::fs::create_dir_all(&dir).unwrap();
            Self(dir)
        }
        fn path(&self) -> &Path {
            &self.0
        }
    }
    impl Drop for TempDirGuard {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    #[test]
    fn config_validations_reject_invalid_values() {
        assert!(S3FifoConfig::default().validate().is_ok());
        assert!(S3FifoConfig {
            max_bytes: 0,
            ..Default::default()
        }
        .validate()
        .is_err());
        assert!(S3FifoConfig {
            small_queue_ratio: 0.0,
            ..Default::default()
        }
        .validate()
        .is_err());
        assert!(S3FifoConfig {
            small_queue_ratio: 1.0,
            ..Default::default()
        }
        .validate()
        .is_err());
        assert!(S3FifoConfig {
            small_queue_ratio: f64::NAN,
            ..Default::default()
        }
        .validate()
        .is_err());
        assert!(S3FifoConfig {
            ghost_capacity: 0,
            ..Default::default()
        }
        .validate()
        .is_err());

        assert!(ZstdDctxPoolConfig::default().validate().is_ok());
        assert!(ZstdDctxPoolConfig { max_contexts: 0 }.validate().is_err());

        assert!(FdPoolConfig::default().validate().is_ok());
        assert!(FdPoolConfig { max_open_fds: 0 }.validate().is_err());

        assert!(LocalBlockReaderConfig::default().validate().is_ok());
        assert!(LocalBlockReaderConfig {
            max_batch_workers: 0,
            ..Default::default()
        }
        .validate()
        .is_err());
        assert!(LocalBlockReaderConfig {
            max_submission_batch: 0,
            ..Default::default()
        }
        .validate()
        .is_err());

        assert!(UringQueueConfig::default().validate().is_ok());
        assert!(UringQueueConfig {
            sq_entries: 100, // not power of two
            ..Default::default()
        }
        .validate()
        .is_err());
        assert!(UringQueueConfig {
            sq_entries: 64,
            cq_entries: 32, // < sq_entries
            ..Default::default()
        }
        .validate()
        .is_err());

        assert!(CachedBlockReaderConfig::default().validate().is_ok());
    }

    #[test]
    fn s3_fifo_scan_resistance_promotion_and_ghost_readmission() {
        let _lock = GLOBAL_DEBUG_LOCK.read().unwrap_or_else(|e| e.into_inner());

        // 1000B total: 200B Small (2 blocks of 100B), 800B Main (8 blocks of 100B).
        let cfg = S3FifoConfig {
            max_bytes: 1000,
            small_queue_ratio: 0.20,
            ghost_capacity: 64,
        };
        let cache: S3FifoCache<u64> = S3FifoCache::new(cfg).unwrap();

        // Populate 8 hot blocks and access each multiple times so they promote into Main
        // and saturate frequency (<= 3).
        for k in 0..8u64 {
            cache.insert_bytes(k, vec![k as u8; 100]).unwrap();
            assert!(cache.get(&k).is_some());
            assert!(cache.get(&k).is_some());
            assert!(cache.get(&k).is_some());
            assert!(cache.get(&k).is_some()); // saturates at 3
        }
        // Trigger Small -> Main promotion for the last 2 hot blocks still sitting in Small.
        cache.insert_bytes(100, vec![100u8; 100]).unwrap();
        cache.insert_bytes(101, vec![101u8; 100]).unwrap();

        // Touch all 8 hot blocks again so they have high frequency in Main.
        for k in 0..8u64 {
            assert_eq!(cache.get(&k).unwrap().as_slice(), vec![k as u8; 100].as_slice());
        }

        // Now perform a 5x cache-size sequential scan of 50 one-hit-wonder blocks (never re-read).
        for scan_k in 1000..1050u64 {
            cache
                .insert_bytes(scan_k, vec![(scan_k % 251) as u8; 100])
                .unwrap();
        }

        // Authentic S3-FIFO scan resistance: ALL 8 hot working-set blocks MUST survive in Main!
        for k in 0..8u64 {
            let got = cache.get(&k);
            assert!(
                got.is_some(),
                "hot block {k} was evicted by sequential scan!"
            );
            assert_eq!(got.unwrap().as_slice(), vec![k as u8; 100].as_slice());
        }

        // Scan blocks evicted from Small should be recorded in Ghost FIFO.
        assert!(cache.contains_ghost(&1010));
        let before_ghost_hits = cache.stats().ghost_hits;

        // Re-inserting a key present in Ghost admits it directly to Main.
        cache.insert_bytes(1010, vec![0xAA; 100]).unwrap();
        let st = cache.stats();
        assert_eq!(st.ghost_hits, before_ghost_hits + 1);
        assert!(st.current_bytes <= 1000);
        assert!(st.promotions >= 8);
        assert!(st.evictions >= 50);

        // Oversized item (> max_bytes) is safely skipped without breaking budget invariant.
        cache.insert_bytes(9999, vec![0xFF; 1500]).unwrap();
        assert!(!cache.contains_key(&9999));
        assert!(cache.stats().current_bytes <= 1000);
    }

    #[test]
    fn s3_fifo_evict_failpoint_preserves_cache_invariants() {
        let _lock = GLOBAL_DEBUG_LOCK.write().unwrap_or_else(|e| e.into_inner());
        let _fp = FailpointGuard("io.cache.evict");

        let cfg = S3FifoConfig {
            max_bytes: 200,
            small_queue_ratio: 0.50,
            ghost_capacity: 16,
        };
        let cache: S3FifoCache<u64> = S3FifoCache::new(cfg).unwrap();
        cache.insert_bytes(1, vec![1u8; 100]).unwrap();

        register_failpoint("io.cache.evict", FailpointAction::Error("evict_boom".into()));
        let err = cache.insert_bytes(2, vec![2u8; 100]).unwrap_err();
        assert!(matches!(err, CacheError::Failpoint(msg) if msg.contains("evict_boom")));

        // Entry 1 must still be intact because eviction aborted cleanly before mutation.
        assert!(cache.contains_key(&1));
        assert_eq!(cache.stats().current_bytes, 100);
    }

    #[test]
    fn zstd_dctx_pool_reuses_contexts_and_bounds_idle_capacity() {
        let _lock = GLOBAL_DEBUG_LOCK.read().unwrap_or_else(|e| e.into_inner());

        let pool = Arc::new(ZstdDctxPool::with_max_contexts(2).unwrap());
        let raw_payload: Vec<u8> = (0..16_384u32).map(|i| (i % 251) as u8).collect();
        let compressed = zstd::bulk::compress(&raw_payload, 3).unwrap();

        // Sequential decompression across 20 blocks must allocate exactly 1 DCtx and reuse it 19x.
        for _ in 0..20 {
            let out = pool.decompress(&compressed, raw_payload.len()).unwrap();
            assert_eq!(out, raw_payload);
        }
        let st1 = pool.stats();
        assert_eq!(st1.created, 1);
        assert_eq!(st1.reused, 19);
        assert_eq!(st1.idle_contexts, 1);

        // Test decompress_to_buffer reuses the exact same pooled DCtx.
        let mut dst = vec![0u8; raw_payload.len()];
        let n = pool.decompress_to_buffer(&compressed, &mut dst).unwrap();
        assert_eq!(n, raw_payload.len());
        assert_eq!(dst, raw_payload);
        assert_eq!(pool.stats().created, 1);

        // Hold 4 simultaneous leases when max_contexts == 2 -> 2 returned, 2 dropped as overflow.
        let l1 = pool.acquire().unwrap();
        let l2 = pool.acquire().unwrap();
        let l3 = pool.acquire().unwrap();
        let l4 = pool.acquire().unwrap();
        drop((l1, l2, l3, l4));

        let st2 = pool.stats();
        assert_eq!(st2.idle_contexts, 2);
        assert_eq!(st2.dropped_overflow, 2);
    }

    #[test]
    fn lru_fd_pool_enforces_cap_and_failpoint() {
        let _lock = GLOBAL_DEBUG_LOCK.write().unwrap_or_else(|e| e.into_inner());
        let dir = TempDirGuard::create("fd_pool");

        let mut paths = Vec::new();
        for i in 0..8usize {
            let p = dir.path().join(format!("shard_{i:02}.bin"));
            std::fs::write(&p, format!("payload-{i:02}")).unwrap();
            paths.push(p);
        }

        let pool = LruFdPool::new(FdPoolConfig { max_open_fds: 3 }).unwrap();

        // Open 0, 1, 2 -> fills cap without eviction.
        for p in &paths[0..3] {
            let _ = pool.get_or_open(p).unwrap();
        }
        assert_eq!(pool.len(), 3);
        assert_eq!(pool.stats().evictions, 0);

        // Re-touch path 0 so path 1 becomes the LRU victim.
        let _ = pool.get_or_open(&paths[0]).unwrap();
        assert_eq!(pool.stats().hits, 1);

        // Open path 3 -> must evict path 1, keeping paths 0, 2, 3.
        let _ = pool.get_or_open(&paths[3]).unwrap();
        assert_eq!(pool.len(), 3);
        assert!(pool.contains(&paths[0]));
        assert!(!pool.contains(&paths[1]));
        assert!(pool.contains(&paths[2]));
        assert!(pool.contains(&paths[3]));

        // Open remaining paths -> open_fds never exceeds 3.
        for p in &paths[4..8] {
            let _ = pool.get_or_open(p).unwrap();
            assert!(pool.len() <= 3);
        }
        let st = pool.stats();
        assert_eq!(st.open_fds, 3);
        assert_eq!(st.evictions, 5);

        // Verify "io.fd_pool.open" failpoint triggers on cache miss.
        let _fp = FailpointGuard("io.fd_pool.open");
        register_failpoint("io.fd_pool.open", FailpointAction::Error("emfile_sim".into()));
        assert!(!pool.contains(&paths[0]));
        let err = pool.get_or_open(&paths[0]).unwrap_err();
        assert!(matches!(err, FdPoolError::Failpoint(msg) if msg.contains("emfile_sim")));
    }

    #[test]
    fn shared_index_reader_binary_search_and_bounds_validation() {
        let _lock = GLOBAL_DEBUG_LOCK.read().unwrap_or_else(|e| e.into_inner());
        let dir = TempDirGuard::create("shared_index");
        let idx_path = dir.path().join("sparse.epidx");

        // Header (16 bytes) + 100 sorted 16-byte records: (key: u64 LE, offset: u64 LE).
        let mut bytes = vec![0xEEu8; 16];
        for i in 0..100u64 {
            let key = i * 10;
            let off = 4096 + i * 256;
            bytes.extend_from_slice(&key.to_le_bytes());
            bytes.extend_from_slice(&off.to_le_bytes());
        }
        std::fs::write(&idx_path, &bytes).unwrap();

        // 1. Backed by LruFdPool on disk.
        let pool = Arc::new(LruFdPool::new(FdPoolConfig { max_open_fds: 4 }).unwrap());
        let disk_idx =
            SharedIndexReader::from_fd_pool(Arc::clone(&pool), idx_path.clone(), 16, 16, 100)
                .unwrap();

        let found = disk_idx.binary_search_u64_key(470).unwrap().unwrap();
        assert_eq!(found.0, 47);
        assert_eq!(
            u64::from_le_bytes(found.1[8..16].try_into().unwrap()),
            4096 + 47 * 256
        );
        assert!(disk_idx.binary_search_u64_key(475).unwrap().is_none());
        assert_eq!(disk_idx.read_u64_le(99).unwrap(), 990);
        assert!(matches!(
            disk_idx.read_record(100),
            Err(FdPoolError::OutOfBounds {
                index: 100,
                count: 100
            })
        ));

        let range = disk_idx.read_record_range(10, 3).unwrap();
        assert_eq!(range.len(), 48);
        assert_eq!(u64::from_le_bytes(range[0..8].try_into().unwrap()), 100);
        assert_eq!(u64::from_le_bytes(range[32..40].try_into().unwrap()), 120);

        let pp = disk_idx
            .partition_point_by(|rec| u64::from_le_bytes(rec[0..8].try_into().unwrap()) < 355)
            .unwrap();
        assert_eq!(pp, 36);

        // Reject out-of-bounds table declaration.
        assert!(matches!(
            SharedIndexReader::from_fd_pool(Arc::clone(&pool), idx_path.clone(), 16, 16, 101),
            Err(FdPoolError::InvalidIndex(_))
        ));

        // 2. Backed by InMemoryBlockReader.
        let mem = Arc::new(InMemoryBlockReader::new());
        let virt_path = PathBuf::from("virtual/table.epidx");
        mem.insert_file(&virt_path, bytes);
        let mem_idx =
            SharedIndexReader::from_reader(mem, virt_path, 16, 16, 100).unwrap();
        assert_eq!(mem_idx.binary_search_u64_key(0).unwrap().unwrap().0, 0);
        assert_eq!(mem_idx.binary_search_u64_key(990).unwrap().unwrap().0, 99);
    }

    #[test]
    fn in_memory_and_cached_block_reader_hits_dedup_and_failpoint() {
        let _lock = GLOBAL_DEBUG_LOCK.write().unwrap_or_else(|e| e.into_inner());

        let backend = Arc::new(InMemoryBlockReader::new());
        let shard = PathBuf::from("shards/0001.epfk");

        // Build two Zstd-compressed blocks concatenated in a virtual shard.
        let blk0_raw: Vec<u8> = (0..4096u32).map(|i| (i % 199) as u8).collect();
        let blk1_raw: Vec<u8> = (0..4096u32).map(|i| ((i * 7) % 233) as u8).collect();
        let blk0_cmp = zstd::bulk::compress(&blk0_raw, 3).unwrap();
        let blk1_cmp = zstd::bulk::compress(&blk1_raw, 3).unwrap();

        let mut file_bytes = Vec::new();
        let off0 = 0u64;
        file_bytes.extend_from_slice(&blk0_cmp);
        let off1 = file_bytes.len() as u64;
        file_bytes.extend_from_slice(&blk1_cmp);
        backend.insert_file(&shard, file_bytes);

        let reader = CachedBlockReader::new(
            Arc::clone(&backend),
            CachedBlockReaderConfig {
                cache: S3FifoConfig {
                    max_bytes: 64 * 1024,
                    small_queue_ratio: 0.25,
                    ghost_capacity: 64,
                },
                zstd_pool: ZstdDctxPoolConfig { max_contexts: 4 },
                cache_decompressed: true,
            },
        )
        .unwrap();

        // First read: cache miss -> 1 backend read + 1 zstd decompress.
        let got0 = reader
            .read_compressed_block(&shard, off0, blk0_cmp.len(), blk0_raw.len())
            .unwrap();
        assert_eq!(got0.as_slice(), blk0_raw.as_slice());
        assert_eq!(backend.read_count(), 1);
        assert_eq!(reader.zstd_stats().created, 1);

        // Second read: cache hit -> 0 additional backend reads and 0 additional decompressions!
        let got0_hit = reader
            .read_compressed_block(&shard, off0, blk0_cmp.len(), blk0_raw.len())
            .unwrap();
        assert_eq!(got0_hit.as_slice(), blk0_raw.as_slice());
        assert_eq!(backend.read_count(), 1);
        assert_eq!(reader.cache_stats().hits, 1);

        // Batch with [hit(blk0), miss(blk1), duplicate miss(blk1)] -> only 1 backend read!
        let batch_reqs = vec![
            (ReadRequest::new(&shard, off0, blk0_cmp.len()), blk0_raw.len()),
            (ReadRequest::new(&shard, off1, blk1_cmp.len()), blk1_raw.len()),
            (ReadRequest::new(&shard, off1, blk1_cmp.len()), blk1_raw.len()),
        ];
        let batch_out = reader.read_compressed_batch(&batch_reqs).unwrap();
        assert_eq!(batch_out[0].as_slice(), blk0_raw.as_slice());
        assert_eq!(batch_out[1].as_slice(), blk1_raw.as_slice());
        assert_eq!(batch_out[2].as_slice(), blk1_raw.as_slice());
        assert_eq!(backend.read_count(), 2);

        // Size mismatch fails closed even on cached payload.
        let size_err = reader
            .read_compressed_block(&shard, off0, blk0_cmp.len(), blk0_raw.len() + 1)
            .unwrap_err();
        assert!(matches!(
            size_err,
            CachedBlockReaderError::DecompressedSizeMismatch { .. }
        ));

        // Failpoint "io.read_block.before_read" propagates cleanly on cache miss.
        let _fp = FailpointGuard("io.read_block.before_read");
        register_failpoint(
            "io.read_block.before_read",
            FailpointAction::Error("injected_disk_fault".into()),
        );
        reader.cache().clear();
        let fp_err = reader
            .read_raw_block(&shard, off0, blk0_cmp.len())
            .unwrap_err();
        assert!(matches!(
            fp_err,
            CachedBlockReaderError::Backend(IoBackendError::Failpoint(msg))
                if msg.contains("injected_disk_fault")
        ));
    }

    #[test]
    fn local_block_reader_and_uring_submission_batch_roundtrip() {
        let _lock = GLOBAL_DEBUG_LOCK.write().unwrap_or_else(|e| e.into_inner());
        let dir = TempDirGuard::create("local_roundtrip");

        let path_a = dir.path().join("shard_a.bin");
        let path_b = dir.path().join("shard_b.bin");
        let data_a: Vec<u8> = (0..8192usize).map(|i| (i % 251) as u8).collect();
        let data_b: Vec<u8> = (0..4096usize).map(|i| ((i * 13) % 241) as u8).collect();
        std::fs::write(&path_a, &data_a).unwrap();
        std::fs::write(&path_b, &data_b).unwrap();

        let reader = LocalBlockReader::new(LocalBlockReaderConfig {
            fd_pool: FdPoolConfig { max_open_fds: 16 },
            max_batch_workers: 4,
            max_submission_batch: 4,
        })
        .unwrap();

        assert_eq!(reader.file_len(&path_a).unwrap(), data_a.len() as u64);
        assert_eq!(reader.read_at(&path_a, 123, 512).unwrap(), data_a[123..635]);

        // Unexpected EOF fails closed.
        let eof_err = reader.read_at(&path_b, 4000, 200).unwrap_err();
        assert!(matches!(
            eof_err,
            IoBackendError::UnexpectedEof {
                offset: 4000,
                len: 200,
                file_len: 4096,
                ..
            }
        ));

        // Multi-chunk parallel batch read vs BackendOverride::ScalarOnly differential check.
        let reqs = vec![
            ReadRequest::new(&path_a, 0, 256),
            ReadRequest::new(&path_b, 128, 300),
            ReadRequest::new(&path_a, 4096, 1024),
            ReadRequest::new(&path_b, 3500, 596),
            ReadRequest::new(&path_a, 7000, 1192),
            ReadRequest::new(&path_b, 0, 64),
        ];
        let parallel_out = reader.read_batch(&reqs).unwrap();

        let orig_cfg = debug_config();
        let _cfg_guard = DebugConfigGuard(orig_cfg.clone());
        let mut scalar_cfg = orig_cfg;
        scalar_cfg.backend_override = BackendOverride::ScalarOnly;
        set_global_debug_config(scalar_cfg);
        let scalar_out = reader.read_batch(&reqs).unwrap();
        assert_eq!(parallel_out, scalar_out);
        assert_eq!(parallel_out[0], data_a[0..256]);
        assert_eq!(parallel_out[1], data_b[128..428]);
        assert_eq!(parallel_out[2], data_a[4096..5120]);
        assert_eq!(parallel_out[3], data_b[3500..4096]);
        assert_eq!(parallel_out[4], data_a[7000..8192]);
        assert_eq!(parallel_out[5], data_b[0..64]);

        // SubmissionBatch (io_uring-shaped portable queue) via submit_local.
        let mut sq = SubmissionBatch::new(UringQueueConfig {
            sq_entries: 4,
            cq_entries: 8,
            sqpoll: false,
            fallback_workers: 2,
            fd_pool: FdPoolConfig { max_open_fds: 8 },
        })
        .unwrap();
        assert!(!UringQueueConfig::kernel_uring_available());
        sq.push(101, ReadRequest::new(&path_a, 10, 40)).unwrap();
        sq.push(202, ReadRequest::new(&path_b, 20, 50)).unwrap();
        sq.push(303, ReadRequest::new(&path_a, 1000, 80)).unwrap();
        sq.push(404, ReadRequest::new(&path_b, 500, 90)).unwrap();
        // Queue full at sq_entries == 4.
        assert!(matches!(
            sq.push(505, ReadRequest::new(&path_a, 0, 1)),
            Err(IoBackendError::InvalidRequest(_))
        ));

        let completions = sq.submit_local().unwrap();
        assert!(sq.is_empty());
        assert_eq!(completions.len(), 4);
        assert_eq!(completions[0].user_data, 101);
        assert_eq!(completions[0].result.data, data_a[10..50]);
        assert_eq!(completions[1].user_data, 202);
        assert_eq!(completions[1].result.data, data_b[20..70]);
        assert_eq!(completions[2].user_data, 303);
        assert_eq!(completions[2].result.data, data_a[1000..1080]);
        assert_eq!(completions[3].user_data, 404);
        assert_eq!(completions[3].result.data, data_b[500..590]);
    }
}
