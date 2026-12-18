//! Bounded LRU file-descriptor pool and fixed-record binary index reader.
//!
//! - [`LruFdPool`]: Prevents `EMFILE` descriptor exhaustion on 10,000+ shard datasets by caching
//!   at most `max_open_fds` `Arc<std::fs::File>` handles with LRU eviction.
//! - [`SharedIndexReader`]: Zero-`mmap` fixed-record binary offset table reader backed by either
//!   [`LruFdPool`] or [`crate::backend::AsyncBlockReader`], supporting bounds-checked random
//!   access and `O(log N)` binary search.

use crate::backend::AsyncBlockReader;
use epochfork_core::debug::{check_failpoint, check_invariant, record_event};
use std::cmp::Ordering;
use std::collections::{HashMap, VecDeque};
use std::fs::File;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use thiserror::Error;

/// Errors returned by [`LruFdPool`] and [`SharedIndexReader`].
#[derive(Debug, Error)]
pub enum FdPoolError {
    #[error("invalid FD pool configuration: {0}")]
    InvalidConfig(String),
    #[error("I/O error on '{path}': {source}")]
    Io {
        path: PathBuf,
        #[source]
        source: std::io::Error,
    },
    #[error("injected FD pool failpoint: {0}")]
    Failpoint(String),
    #[error("FD pool invariant violation: {0}")]
    Invariant(String),
    #[error("invalid binary index layout: {0}")]
    InvalidIndex(String),
    #[error("index record {index} out of bounds (record_count={count})")]
    OutOfBounds { index: u64, count: u64 },
    #[error("backend read error: {0}")]
    Backend(String),
}

/// Cross-platform positional exact read on an open `std::fs::File` without mutating seek state
/// on Unix and via explicit-offset `seek_read` loop on Windows.
#[cfg(unix)]
pub(crate) fn read_exact_at_file(file: &File, offset: u64, buf: &mut [u8]) -> std::io::Result<()> {
    use std::os::unix::fs::FileExt;
    file.read_exact_at(buf, offset)
}

/// Cross-platform positional exact read on Windows via `FileExt::seek_read` retry loop.
#[cfg(windows)]
pub(crate) fn read_exact_at_file(file: &File, offset: u64, buf: &mut [u8]) -> std::io::Result<()> {
    use std::os::windows::fs::FileExt;
    let mut done = 0usize;
    while done < buf.len() {
        let cur_off = offset.checked_add(done as u64).ok_or_else(|| {
            std::io::Error::new(std::io::ErrorKind::InvalidInput, "read offset overflow")
        })?;
        let n = file.seek_read(&mut buf[done..], cur_off)?;
        if n == 0 {
            return Err(std::io::Error::new(
                std::io::ErrorKind::UnexpectedEof,
                format!(
                    "unexpected EOF at offset {cur_off} (read {done} of {} bytes)",
                    buf.len()
                ),
            ));
        }
        done += n;
    }
    Ok(())
}

/// Configuration for [`LruFdPool`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FdPoolConfig {
    /// Maximum number of concurrently cached open file descriptors (default `256`).
    pub max_open_fds: usize,
}

impl Default for FdPoolConfig {
    fn default() -> Self {
        Self { max_open_fds: 256 }
    }
}

impl FdPoolConfig {
    /// Validates FD pool configuration parameters.
    pub fn validate(&self) -> Result<(), FdPoolError> {
        if self.max_open_fds == 0 {
            return Err(FdPoolError::InvalidConfig(
                "max_open_fds must be greater than 0".into(),
            ));
        }
        Ok(())
    }
}

/// Point-in-time counter snapshot for [`LruFdPool`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct FdPoolStats {
    pub open_fds: usize,
    pub max_open_fds: usize,
    pub hits: u64,
    pub misses: u64,
    pub evictions: u64,
}

struct FdEntry {
    file: Arc<File>,
    tick: u64,
}

struct LruFdInner {
    map: HashMap<PathBuf, FdEntry>,
    order: VecDeque<(PathBuf, u64)>,
    tick: u64,
    hits: u64,
    misses: u64,
    evictions: u64,
}

impl LruFdInner {
    fn new(cap: usize) -> Self {
        Self {
            map: HashMap::with_capacity(cap.min(1024)),
            order: VecDeque::with_capacity(cap.min(1024)),
            tick: 0,
            hits: 0,
            misses: 0,
            evictions: 0,
        }
    }

    fn next_tick(&mut self) -> u64 {
        self.tick = self.tick.wrapping_add(1).max(1);
        self.tick
    }

    fn maybe_compact_order(&mut self, max_open_fds: usize) {
        let limit = max_open_fds.saturating_mul(4).max(64);
        if self.order.len() > limit {
            let mut live: Vec<(PathBuf, u64)> = self
                .map
                .iter()
                .map(|(p, e)| (p.clone(), e.tick))
                .collect();
            live.sort_unstable_by_key(|(_, t)| *t);
            self.order.clear();
            self.order.extend(live);
        }
    }
}

/// Thread-safe bounded LRU file-descriptor cache keyed by `PathBuf`.
pub struct LruFdPool {
    config: FdPoolConfig,
    inner: Mutex<LruFdInner>,
}

impl LruFdPool {
    /// Creates a new bounded LRU file-descriptor pool after validating `config`.
    pub fn new(config: FdPoolConfig) -> Result<Self, FdPoolError> {
        config.validate()?;
        let cap = config.max_open_fds;
        Ok(Self {
            config,
            inner: Mutex::new(LruFdInner::new(cap)),
        })
    }

    /// Returns the immutable pool configuration.
    pub fn config(&self) -> &FdPoolConfig {
        &self.config
    }

    /// Returns a cached `Arc<File>` for `path`, or opens and inserts it while evicting the LRU
    /// descriptor if `max_open_fds` would be exceeded.
    pub fn get_or_open(&self, path: &Path) -> Result<Arc<File>, FdPoolError> {
        {
            let mut inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
            if let Some(file) = inner.map.get(path).map(|e| Arc::clone(&e.file)) {
                let tick = inner.next_tick();
                if let Some(entry) = inner.map.get_mut(path) {
                    entry.tick = tick;
                }
                inner.order.push_back((path.to_path_buf(), tick));
                inner.hits += 1;
                inner.maybe_compact_order(self.config.max_open_fds);
                return Ok(file);
            }
        }

        // Open outside the pool mutex so slow OS opens do not block hits on cached descriptors.
        check_failpoint("io.fd_pool.open").map_err(FdPoolError::Failpoint)?;
        let opened = Arc::new(File::open(path).map_err(|source| FdPoolError::Io {
            path: path.to_path_buf(),
            source,
        })?);

        let mut inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(existing) = inner.map.get(path).map(|e| Arc::clone(&e.file)) {
            let tick = inner.next_tick();
            if let Some(entry) = inner.map.get_mut(path) {
                entry.tick = tick;
            }
            inner.order.push_back((path.to_path_buf(), tick));
            inner.hits += 1;
            inner.maybe_compact_order(self.config.max_open_fds);
            return Ok(existing);
        }

        while inner.map.len() >= self.config.max_open_fds {
            let Some((cand_path, cand_tick)) = inner.order.pop_front() else {
                break;
            };
            let is_lru = inner
                .map
                .get(&cand_path)
                .is_some_and(|e| e.tick == cand_tick);
            if is_lru {
                inner.map.remove(&cand_path);
                inner.evictions += 1;
                record_event(
                    "io",
                    "fd_pool_evict",
                    format!(
                        "evicted={} open_fds={}",
                        cand_path.display(),
                        inner.map.len()
                    ),
                    true,
                );
            }
        }

        let tick = inner.next_tick();
        inner.map.insert(
            path.to_path_buf(),
            FdEntry {
                file: Arc::clone(&opened),
                tick,
            },
        );
        inner.order.push_back((path.to_path_buf(), tick));
        inner.misses += 1;
        inner.maybe_compact_order(self.config.max_open_fds);

        record_event(
            "io",
            "fd_pool_open",
            format!("path={} open_fds={}", path.display(), inner.map.len()),
            true,
        );
        check_invariant(
            "io",
            inner.map.len() <= self.config.max_open_fds,
            "LruFdPool exceeded max_open_fds",
        )
        .map_err(FdPoolError::Invariant)?;

        Ok(opened)
    }

    /// Removes `path` from the pool, closing its handle once all external `Arc<File>` clones drop.
    pub fn invalidate(&self, path: &Path) -> bool {
        let mut inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        inner.map.remove(path).is_some()
    }

    /// Clears all cached descriptors from the pool.
    pub fn clear(&self) {
        let mut inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        inner.map.clear();
        inner.order.clear();
    }

    /// Returns `true` if `path` currently has a cached descriptor in the pool.
    pub fn contains(&self, path: &Path) -> bool {
        let inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        inner.map.contains_key(path)
    }

    /// Number of currently cached descriptors.
    pub fn len(&self) -> usize {
        let inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        inner.map.len()
    }

    /// Returns `true` if no descriptors are currently cached.
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Returns a point-in-time snapshot of pool counters.
    pub fn stats(&self) -> FdPoolStats {
        let inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        FdPoolStats {
            open_fds: inner.map.len(),
            max_open_fds: self.config.max_open_fds,
            hits: inner.hits,
            misses: inner.misses,
            evictions: inner.evictions,
        }
    }
}

enum IndexSource {
    FdPool(Arc<LruFdPool>),
    BlockReader(Arc<dyn AsyncBlockReader>),
}

/// Fixed-record binary offset table reader backed by [`LruFdPool`] or [`AsyncBlockReader`].
///
/// Validates table bounds at construction time against the backing file length and supports
/// random fixed-size record reads and `O(log N)` binary search without `mmap`.
pub struct SharedIndexReader {
    path: PathBuf,
    table_offset: u64,
    record_size: usize,
    record_count: u64,
    source: IndexSource,
}

impl SharedIndexReader {
    /// Opens a fixed-record binary index table backed by an [`LruFdPool`].
    pub fn from_fd_pool(
        pool: Arc<LruFdPool>,
        path: PathBuf,
        table_offset: u64,
        record_size: usize,
        record_count: u64,
    ) -> Result<Self, FdPoolError> {
        let file = pool.get_or_open(&path)?;
        let file_len = file
            .metadata()
            .map_err(|source| FdPoolError::Io {
                path: path.clone(),
                source,
            })?
            .len();
        validate_index_bounds(table_offset, record_size, record_count, file_len)?;
        Ok(Self {
            path,
            table_offset,
            record_size,
            record_count,
            source: IndexSource::FdPool(pool),
        })
    }

    /// Opens a fixed-record binary index table backed by any [`AsyncBlockReader`].
    pub fn from_reader(
        reader: Arc<dyn AsyncBlockReader>,
        path: PathBuf,
        table_offset: u64,
        record_size: usize,
        record_count: u64,
    ) -> Result<Self, FdPoolError> {
        let file_len = reader
            .file_len(&path)
            .map_err(|e| FdPoolError::Backend(e.to_string()))?;
        validate_index_bounds(table_offset, record_size, record_count, file_len)?;
        Ok(Self {
            path,
            table_offset,
            record_size,
            record_count,
            source: IndexSource::BlockReader(reader),
        })
    }

    /// Backing file path.
    pub fn path(&self) -> &Path {
        &self.path
    }

    /// Byte offset where record 0 begins.
    pub fn table_offset(&self) -> u64 {
        self.table_offset
    }

    /// Fixed byte size of each record.
    pub fn record_size(&self) -> usize {
        self.record_size
    }

    /// Total number of records in the table.
    pub fn record_count(&self) -> u64 {
        self.record_count
    }

    /// Reads the exact `record_size` bytes for record `index`.
    pub fn read_record(&self, index: u64) -> Result<Vec<u8>, FdPoolError> {
        if index >= self.record_count {
            return Err(FdPoolError::OutOfBounds {
                index,
                count: self.record_count,
            });
        }
        let byte_off = index
            .checked_mul(self.record_size as u64)
            .and_then(|rel| self.table_offset.checked_add(rel))
            .ok_or_else(|| FdPoolError::InvalidIndex("record offset overflow".into()))?;
        self.read_bytes_at(byte_off, self.record_size)
    }

    /// Reads `count` contiguous records starting at `start_index` in a single read operation.
    pub fn read_record_range(&self, start_index: u64, count: usize) -> Result<Vec<u8>, FdPoolError> {
        if count == 0 {
            if start_index > self.record_count {
                return Err(FdPoolError::OutOfBounds {
                    index: start_index,
                    count: self.record_count,
                });
            }
            return Ok(Vec::new());
        }
        let end_index = start_index
            .checked_add(count as u64)
            .ok_or_else(|| FdPoolError::InvalidIndex("record range end overflow".into()))?;
        if end_index > self.record_count {
            return Err(FdPoolError::OutOfBounds {
                index: end_index - 1,
                count: self.record_count,
            });
        }
        let byte_off = start_index
            .checked_mul(self.record_size as u64)
            .and_then(|rel| self.table_offset.checked_add(rel))
            .ok_or_else(|| FdPoolError::InvalidIndex("record range offset overflow".into()))?;
        let total_len = count
            .checked_mul(self.record_size)
            .ok_or_else(|| FdPoolError::InvalidIndex("record range byte length overflow".into()))?;
        self.read_bytes_at(byte_off, total_len)
    }

    /// Reads the leading little-endian `u64` of record `index`.
    pub fn read_u64_le(&self, index: u64) -> Result<u64, FdPoolError> {
        if self.record_size < 8 {
            return Err(FdPoolError::InvalidIndex(format!(
                "record_size ({}) must be >= 8 to decode u64",
                self.record_size
            )));
        }
        let rec = self.read_record(index)?;
        Ok(u64::from_le_bytes(rec[0..8].try_into().unwrap()))
    }

    /// Performs `O(log N)` binary search over sorted fixed-size records.
    ///
    /// `cmp` receives a record's bytes and returns its ordering relative to the target
    /// (matching [`slice::binary_search_by`]: `Ordering::Less` if the record is less than target).
    /// Returns `Ok(Ok(idx))` on exact match or `Ok(Err(insert_pos))` if not found.
    pub fn binary_search_by<F>(&self, mut cmp: F) -> Result<Result<u64, u64>, FdPoolError>
    where
        F: FnMut(&[u8]) -> Ordering,
    {
        let mut lo = 0u64;
        let mut hi = self.record_count;
        while lo < hi {
            let mid = lo + (hi - lo) / 2;
            let rec = self.read_record(mid)?;
            match cmp(&rec) {
                Ordering::Less => lo = mid + 1,
                Ordering::Greater => hi = mid,
                Ordering::Equal => return Ok(Ok(mid)),
            }
        }
        Ok(Err(lo))
    }

    /// Returns the first record index `i` in `0..=record_count` for which `pred(record)` is `false`
    /// (matching [`slice::partition_point`]).
    pub fn partition_point_by<F>(&self, mut pred: F) -> Result<u64, FdPoolError>
    where
        F: FnMut(&[u8]) -> bool,
    {
        let mut lo = 0u64;
        let mut hi = self.record_count;
        while lo < hi {
            let mid = lo + (hi - lo) / 2;
            let rec = self.read_record(mid)?;
            if pred(&rec) {
                lo = mid + 1;
            } else {
                hi = mid;
            }
        }
        Ok(lo)
    }

    /// Binary-searches a sorted table whose leading 8 bytes per record are a little-endian `u64` key.
    ///
    /// Returns `Ok(Some((index, record_bytes)))` on exact key match, or `Ok(None)` if absent.
    pub fn binary_search_u64_key(
        &self,
        target_key: u64,
    ) -> Result<Option<(u64, Vec<u8>)>, FdPoolError> {
        if self.record_size < 8 {
            return Err(FdPoolError::InvalidIndex(format!(
                "record_size ({}) must be >= 8 for u64 key search",
                self.record_size
            )));
        }
        let mut lo = 0u64;
        let mut hi = self.record_count;
        while lo < hi {
            let mid = lo + (hi - lo) / 2;
            let rec = self.read_record(mid)?;
            let key = u64::from_le_bytes(rec[0..8].try_into().unwrap());
            match key.cmp(&target_key) {
                Ordering::Less => lo = mid + 1,
                Ordering::Greater => hi = mid,
                Ordering::Equal => return Ok(Some((mid, rec))),
            }
        }
        Ok(None)
    }

    fn read_bytes_at(&self, offset: u64, len: usize) -> Result<Vec<u8>, FdPoolError> {
        match &self.source {
            IndexSource::FdPool(pool) => {
                let file = pool.get_or_open(&self.path)?;
                let mut buf = vec![0u8; len];
                read_exact_at_file(&file, offset, &mut buf).map_err(|source| FdPoolError::Io {
                    path: self.path.clone(),
                    source,
                })?;
                Ok(buf)
            }
            IndexSource::BlockReader(reader) => reader
                .read_at(&self.path, offset, len)
                .map_err(|e| FdPoolError::Backend(e.to_string())),
        }
    }
}

fn validate_index_bounds(
    table_offset: u64,
    record_size: usize,
    record_count: u64,
    file_len: u64,
) -> Result<(), FdPoolError> {
    if record_size == 0 {
        return Err(FdPoolError::InvalidIndex(
            "record_size must be greater than 0".into(),
        ));
    }
    let table_bytes = record_count
        .checked_mul(record_size as u64)
        .ok_or_else(|| FdPoolError::InvalidIndex("table byte length overflow".into()))?;
    let table_end = table_offset
        .checked_add(table_bytes)
        .ok_or_else(|| FdPoolError::InvalidIndex("table end offset overflow".into()))?;
    if table_end > file_len {
        return Err(FdPoolError::InvalidIndex(format!(
            "table range [{table_offset}..{table_end}) exceeds file_len {file_len}"
        )));
    }
    Ok(())
}
