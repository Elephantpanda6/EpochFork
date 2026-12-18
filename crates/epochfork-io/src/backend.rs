//! Cross-platform asynchronous-shaped block reader backends and submission batching.
//!
//! - [`AsyncBlockReader`]: Pluggable storage I/O trait supporting both production disk reads
//!   and deterministic in-memory fault-injection mocks.
//! - [`LocalBlockReader`]: Cross-platform disk backend built on [`LruFdPool`] using
//!   `FileExt::read_exact_at` on Unix and `FileExt::seek_read` on Windows, with bounded
//!   `crossbeam-channel` worker batching and `BackendOverride::ScalarOnly` support.
//! - [`UringQueueConfig`] & [`SubmissionBatch`]: Linux `io_uring`-shaped submission/completion
//!   queue abstraction executing through [`LocalBlockReader`] portable fallback without any
//!   external `io-uring` crate dependency.
//! - [`InMemoryBlockReader`]: Thread-safe deterministic mock backend for unit tests and
//!   fault-injection harnesses.

use crate::fd_pool::{read_exact_at_file, FdPoolConfig, FdPoolError, LruFdPool};
use epochfork_core::debug::{
    check_failpoint, check_invariant, debug_config, record_event, BackendOverride,
};
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use thiserror::Error;

/// Errors returned by [`AsyncBlockReader`] implementations and submission queues.
#[derive(Debug, Error)]
pub enum IoBackendError {
    #[error("I/O error on '{path}': {source}")]
    Io {
        path: PathBuf,
        #[source]
        source: std::io::Error,
    },
    #[error("unexpected EOF reading '{path}' at offset {offset} len {len} (file_len={file_len})")]
    UnexpectedEof {
        path: PathBuf,
        offset: u64,
        len: usize,
        file_len: u64,
    },
    #[error("file not found: '{0}'")]
    FileNotFound(PathBuf),
    #[error("invalid read request: {0}")]
    InvalidRequest(String),
    #[error("invalid backend configuration: {0}")]
    InvalidConfig(String),
    #[error("FD pool error: {0}")]
    FdPool(#[from] FdPoolError),
    #[error("injected I/O failpoint: {0}")]
    Failpoint(String),
    #[error("I/O invariant violation: {0}")]
    Invariant(String),
    #[error("batch worker pool failure: {0}")]
    WorkerPool(String),
}

/// Positioned byte-range read request targeting a file path.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct ReadRequest {
    pub path: PathBuf,
    pub offset: u64,
    pub len: usize,
}

impl ReadRequest {
    pub fn new(path: impl Into<PathBuf>, offset: u64, len: usize) -> Self {
        Self {
            path: path.into(),
            offset,
            len,
        }
    }
}

/// Completed read payload returned by [`SubmissionBatch`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ReadResult {
    pub data: Vec<u8>,
}

/// Pluggable thread-safe block I/O backend trait.
pub trait AsyncBlockReader: Send + Sync {
    /// Reads exact `len` bytes starting at `offset` from `path`.
    fn read_at(&self, path: &Path, offset: u64, len: usize) -> Result<Vec<u8>, IoBackendError>;

    /// Reads a batch of byte ranges, returning payloads in exact request order.
    fn read_batch(&self, reqs: &[ReadRequest]) -> Result<Vec<Vec<u8>>, IoBackendError>;

    /// Returns the total byte length of `path`.
    fn file_len(&self, path: &Path) -> Result<u64, IoBackendError>;

    /// Static identifier for diagnostics and telemetry (e.g., `"local-pread-batch"`).
    fn backend_name(&self) -> &'static str;
}

impl<T: AsyncBlockReader + ?Sized> AsyncBlockReader for Arc<T> {
    fn read_at(&self, path: &Path, offset: u64, len: usize) -> Result<Vec<u8>, IoBackendError> {
        (**self).read_at(path, offset, len)
    }

    fn read_batch(&self, reqs: &[ReadRequest]) -> Result<Vec<Vec<u8>>, IoBackendError> {
        (**self).read_batch(reqs)
    }

    fn file_len(&self, path: &Path) -> Result<u64, IoBackendError> {
        (**self).file_len(path)
    }

    fn backend_name(&self) -> &'static str {
        (**self).backend_name()
    }
}

/// Configuration for [`LocalBlockReader`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LocalBlockReaderConfig {
    /// Bounded LRU file-descriptor pool settings.
    pub fd_pool: FdPoolConfig,
    /// Maximum worker threads used during batched reads (ignored when `BackendOverride::ScalarOnly`).
    pub max_batch_workers: usize,
    /// Maximum number of requests dispatched per submission chunk.
    pub max_submission_batch: usize,
}

impl Default for LocalBlockReaderConfig {
    fn default() -> Self {
        Self {
            fd_pool: FdPoolConfig::default(),
            max_batch_workers: 4,
            max_submission_batch: 64,
        }
    }
}

impl LocalBlockReaderConfig {
    /// Validates local backend configuration parameters.
    pub fn validate(&self) -> Result<(), IoBackendError> {
        self.fd_pool.validate()?;
        if self.max_batch_workers == 0 || self.max_batch_workers > 128 {
            return Err(IoBackendError::InvalidConfig(format!(
                "max_batch_workers must be in 1..=128, got {}",
                self.max_batch_workers
            )));
        }
        if self.max_submission_batch == 0 {
            return Err(IoBackendError::InvalidConfig(
                "max_submission_batch must be greater than 0".into(),
            ));
        }
        Ok(())
    }
}

/// Cross-platform production disk backend backed by [`LruFdPool`].
///
/// - On Unix (`#[cfg(unix)]`), performs thread-safe positional `pread` via `FileExt::read_exact_at`
///   with bounded submission batching.
/// - On Windows (`#[cfg(windows)]`), performs positional `FileExt::seek_read` retry loops with
///   bounded worker batching.
/// - Honors `epochfork_core::debug::BackendOverride::ScalarOnly` and failpoint
///   `"io.read_block.before_read"`.
pub struct LocalBlockReader {
    config: LocalBlockReaderConfig,
    fd_pool: Arc<LruFdPool>,
}

impl LocalBlockReader {
    /// Constructs a new [`LocalBlockReader`] with its own [`LruFdPool`].
    pub fn new(config: LocalBlockReaderConfig) -> Result<Self, IoBackendError> {
        config.validate()?;
        let fd_pool = Arc::new(LruFdPool::new(config.fd_pool.clone())?);
        Ok(Self { config, fd_pool })
    }

    /// Constructs a [`LocalBlockReader`] sharing an existing [`Arc<LruFdPool>`].
    pub fn with_fd_pool(
        fd_pool: Arc<LruFdPool>,
        max_batch_workers: usize,
        max_submission_batch: usize,
    ) -> Result<Self, IoBackendError> {
        let config = LocalBlockReaderConfig {
            fd_pool: fd_pool.config().clone(),
            max_batch_workers,
            max_submission_batch,
        };
        config.validate()?;
        Ok(Self { config, fd_pool })
    }

    /// Returns a reference to the underlying bounded FD pool.
    pub fn fd_pool(&self) -> &Arc<LruFdPool> {
        &self.fd_pool
    }

    /// Returns the immutable configuration for this reader.
    pub fn config(&self) -> &LocalBlockReaderConfig {
        &self.config
    }

    fn execute_chunk_parallel(
        &self,
        chunk: &[ReadRequest],
    ) -> Result<Vec<Vec<u8>>, IoBackendError> {
        let worker_count = self.config.max_batch_workers.min(chunk.len());
        let (work_tx, work_rx) = crossbeam_channel::bounded::<(usize, &ReadRequest)>(chunk.len());
        let (res_tx, res_rx) =
            crossbeam_channel::bounded::<(usize, Result<Vec<u8>, IoBackendError>)>(chunk.len());

        for (idx, req) in chunk.iter().enumerate() {
            work_tx
                .send((idx, req))
                .map_err(|e| IoBackendError::WorkerPool(format!("work enqueue failed: {e}")))?;
        }
        drop(work_tx);

        std::thread::scope(|scope| {
            for _ in 0..worker_count {
                let rx = work_rx.clone();
                let tx = res_tx.clone();
                scope.spawn(move || {
                    while let Ok((idx, req)) = rx.recv() {
                        let out = self.read_at(&req.path, req.offset, req.len);
                        let _ = tx.send((idx, out));
                    }
                });
            }
            drop(res_tx);
        });

        let mut slots: Vec<Option<Result<Vec<u8>, IoBackendError>>> =
            (0..chunk.len()).map(|_| None).collect();
        while let Ok((idx, res)) = res_rx.recv() {
            if idx < slots.len() {
                slots[idx] = Some(res);
            }
        }

        let mut ordered = Vec::with_capacity(chunk.len());
        for (idx, slot) in slots.into_iter().enumerate() {
            let res = slot.ok_or_else(|| {
                IoBackendError::WorkerPool(format!("missing completion for batch slot {idx}"))
            })?;
            ordered.push(res?);
        }
        Ok(ordered)
    }
}

impl AsyncBlockReader for LocalBlockReader {
    fn read_at(&self, path: &Path, offset: u64, len: usize) -> Result<Vec<u8>, IoBackendError> {
        let end = offset.checked_add(len as u64).ok_or_else(|| {
            IoBackendError::InvalidRequest(format!(
                "offset {offset} + len {len} overflows u64"
            ))
        })?;

        check_failpoint("io.read_block.before_read").map_err(IoBackendError::Failpoint)?;

        let file = self.fd_pool.get_or_open(path)?;
        if len == 0 {
            let file_len = file
                .metadata()
                .map_err(|source| IoBackendError::Io {
                    path: path.to_path_buf(),
                    source,
                })?
                .len();
            if end > file_len {
                return Err(IoBackendError::UnexpectedEof {
                    path: path.to_path_buf(),
                    offset,
                    len,
                    file_len,
                });
            }
            return Ok(Vec::new());
        }

        let mut buf = vec![0u8; len];
        if let Err(source) = read_exact_at_file(&file, offset, &mut buf) {
            if source.kind() == std::io::ErrorKind::UnexpectedEof {
                let file_len = file.metadata().map(|m| m.len()).unwrap_or(0);
                return Err(IoBackendError::UnexpectedEof {
                    path: path.to_path_buf(),
                    offset,
                    len,
                    file_len,
                });
            }
            return Err(IoBackendError::Io {
                path: path.to_path_buf(),
                source,
            });
        }

        check_invariant(
            "io",
            buf.len() == len,
            "LocalBlockReader::read_at returned unexpected buffer length",
        )
        .map_err(IoBackendError::Invariant)?;
        record_event(
            "io",
            "read_block",
            format!("backend={} offset={offset} len={len}", self.backend_name()),
            true,
        );
        Ok(buf)
    }

    fn read_batch(&self, reqs: &[ReadRequest]) -> Result<Vec<Vec<u8>>, IoBackendError> {
        if reqs.is_empty() {
            return Ok(Vec::new());
        }

        let scalar_forced = debug_config().backend_override == BackendOverride::ScalarOnly;
        if scalar_forced || reqs.len() == 1 || self.config.max_batch_workers <= 1 {
            let mut out = Vec::with_capacity(reqs.len());
            for req in reqs {
                out.push(self.read_at(&req.path, req.offset, req.len)?);
            }
            record_event(
                "io",
                "read_batch_scalar",
                format!("count={} scalar_forced={scalar_forced}", reqs.len()),
                true,
            );
            return Ok(out);
        }

        let mut results = Vec::with_capacity(reqs.len());
        for chunk in reqs.chunks(self.config.max_submission_batch) {
            let mut chunk_out = self.execute_chunk_parallel(chunk)?;
            results.append(&mut chunk_out);
        }

        check_invariant(
            "io",
            results.len() == reqs.len(),
            "LocalBlockReader::read_batch output count mismatch",
        )
        .map_err(IoBackendError::Invariant)?;
        record_event(
            "io",
            "read_batch",
            format!(
                "count={} workers={}",
                reqs.len(),
                self.config.max_batch_workers
            ),
            true,
        );
        Ok(results)
    }

    fn file_len(&self, path: &Path) -> Result<u64, IoBackendError> {
        let file = self.fd_pool.get_or_open(path)?;
        let meta = file.metadata().map_err(|source| IoBackendError::Io {
            path: path.to_path_buf(),
            source,
        })?;
        Ok(meta.len())
    }

    fn backend_name(&self) -> &'static str {
        #[cfg(unix)]
        {
            "local-pread-batch"
        }
        #[cfg(windows)]
        {
            "local-seek-read-batch"
        }
    }
}

/// Configuration for [`SubmissionBatch`], shaped after Linux `io_uring` SQ/CQ ring setup.
///
/// Executes transparently via [`LocalBlockReader`] portable fallback whenever kernel `io_uring`
/// is unavailable (zero uncached `io-uring` external crate dependency).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct UringQueueConfig {
    /// Submission queue capacity (must be a power of two in `1..=32768`, default `128`).
    pub sq_entries: u32,
    /// Completion queue capacity (power of two `>= sq_entries` in `1..=65536`, default `256`).
    pub cq_entries: u32,
    /// Hint requesting kernel `IORING_SETUP_SQPOLL` when native `io_uring` is present.
    pub sqpoll: bool,
    /// Portable fallback worker concurrency when kernel `io_uring` is unavailable.
    pub fallback_workers: usize,
    /// FD pool configuration used by [`SubmissionBatch::submit_local`].
    pub fd_pool: FdPoolConfig,
}

impl Default for UringQueueConfig {
    fn default() -> Self {
        Self {
            sq_entries: 128,
            cq_entries: 256,
            sqpoll: false,
            fallback_workers: 4,
            fd_pool: FdPoolConfig::default(),
        }
    }
}

impl UringQueueConfig {
    /// Validates `io_uring`-shaped queue configuration parameters.
    pub fn validate(&self) -> Result<(), IoBackendError> {
        if self.sq_entries == 0 || !self.sq_entries.is_power_of_two() || self.sq_entries > 32_768 {
            return Err(IoBackendError::InvalidConfig(format!(
                "sq_entries must be a power of two in 1..=32768, got {}",
                self.sq_entries
            )));
        }
        if self.cq_entries < self.sq_entries
            || !self.cq_entries.is_power_of_two()
            || self.cq_entries > 65_536
        {
            return Err(IoBackendError::InvalidConfig(format!(
                "cq_entries must be a power of two >= sq_entries ({}) and <= 65536, got {}",
                self.sq_entries, self.cq_entries
            )));
        }
        if self.fallback_workers == 0 || self.fallback_workers > 128 {
            return Err(IoBackendError::InvalidConfig(format!(
                "fallback_workers must be in 1..=128, got {}",
                self.fallback_workers
            )));
        }
        self.fd_pool.validate()?;
        Ok(())
    }

    /// Reports whether a native kernel `io_uring` driver is compiled in (always `false` in the
    /// portable zero-external-crate build, causing automatic fallback to [`LocalBlockReader`]).
    pub fn kernel_uring_available() -> bool {
        false
    }
}

/// Entry queued into a [`SubmissionBatch`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SubmissionEntry {
    pub user_data: u64,
    pub request: ReadRequest,
}

/// Completion entry returned from [`SubmissionBatch::submit_and_wait`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CompletionEntry {
    pub user_data: u64,
    pub result: ReadResult,
}

/// `io_uring`-shaped batched submission/completion queue abstraction.
///
/// Callers stage up to `sq_entries` tagged [`ReadRequest`]s via [`Self::push`] and drain them in
/// one batched submission via [`Self::submit_and_wait`] or [`Self::submit_local`].
pub struct SubmissionBatch {
    config: UringQueueConfig,
    pending: Vec<SubmissionEntry>,
}

impl SubmissionBatch {
    /// Creates an empty submission queue after validating `config`.
    pub fn new(config: UringQueueConfig) -> Result<Self, IoBackendError> {
        config.validate()?;
        let cap = (config.sq_entries as usize).min(1024);
        Ok(Self {
            config,
            pending: Vec::with_capacity(cap),
        })
    }

    /// Returns the immutable queue configuration.
    pub fn config(&self) -> &UringQueueConfig {
        &self.config
    }

    /// Maximum number of staged entries allowed before submitting.
    pub fn capacity(&self) -> usize {
        self.config.sq_entries as usize
    }

    /// Number of currently staged submission entries.
    pub fn len(&self) -> usize {
        self.pending.len()
    }

    /// Returns `true` if no entries are staged.
    pub fn is_empty(&self) -> bool {
        self.pending.is_empty()
    }

    /// Discards all staged submission entries without executing them.
    pub fn clear(&mut self) {
        self.pending.clear();
    }

    /// Enqueues a tagged read request into the submission ring.
    pub fn push(&mut self, user_data: u64, request: ReadRequest) -> Result<(), IoBackendError> {
        if self.pending.len() >= self.capacity() {
            return Err(IoBackendError::InvalidRequest(format!(
                "submission queue full (sq_entries={})",
                self.config.sq_entries
            )));
        }
        self.pending.push(SubmissionEntry { user_data, request });
        Ok(())
    }

    /// Submits all staged entries against `backend` and returns completions preserving `user_data`.
    pub fn submit_and_wait<B: AsyncBlockReader + ?Sized>(
        &mut self,
        backend: &B,
    ) -> Result<Vec<CompletionEntry>, IoBackendError> {
        if self.pending.is_empty() {
            return Ok(Vec::new());
        }
        check_failpoint("io.uring.submit").map_err(IoBackendError::Failpoint)?;

        let staged: Vec<SubmissionEntry> = std::mem::take(&mut self.pending);
        let reqs: Vec<ReadRequest> = staged.iter().map(|e| e.request.clone()).collect();
        let payloads = backend.read_batch(&reqs)?;

        check_invariant(
            "io",
            payloads.len() == staged.len(),
            "SubmissionBatch completion length mismatch",
        )
        .map_err(IoBackendError::Invariant)?;

        let completions: Vec<CompletionEntry> = staged
            .into_iter()
            .zip(payloads)
            .map(|(entry, data)| CompletionEntry {
                user_data: entry.user_data,
                result: ReadResult { data },
            })
            .collect();

        record_event(
            "io",
            "uring_submit_batch",
            format!(
                "count={} backend={} kernel_uring={}",
                completions.len(),
                backend.backend_name(),
                UringQueueConfig::kernel_uring_available()
            ),
            true,
        );
        Ok(completions)
    }

    /// Submits all staged entries using a portable [`LocalBlockReader`] configured from `self.config`.
    pub fn submit_local(&mut self) -> Result<Vec<CompletionEntry>, IoBackendError> {
        let local_cfg = LocalBlockReaderConfig {
            fd_pool: self.config.fd_pool.clone(),
            max_batch_workers: self.config.fallback_workers,
            max_submission_batch: self.config.sq_entries as usize,
        };
        let reader = LocalBlockReader::new(local_cfg)?;
        self.submit_and_wait(&reader)
    }
}

#[derive(Default)]
struct InMemoryState {
    files: HashMap<PathBuf, Vec<u8>>,
    injected_errors: HashMap<PathBuf, String>,
    read_count: u64,
    batch_count: u64,
    bytes_read: u64,
}

/// Deterministic thread-safe in-memory mock [`AsyncBlockReader`] for unit tests and fault injection.
#[derive(Default)]
pub struct InMemoryBlockReader {
    state: Mutex<InMemoryState>,
}

impl InMemoryBlockReader {
    /// Creates an empty in-memory block store.
    pub fn new() -> Self {
        Self::default()
    }

    /// Inserts or replaces an in-memory virtual file at `path`.
    pub fn insert_file(&self, path: impl Into<PathBuf>, bytes: impl Into<Vec<u8>>) {
        let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
        st.files.insert(path.into(), bytes.into());
    }

    /// Removes a virtual file from the mock store.
    pub fn remove_file(&self, path: &Path) -> Option<Vec<u8>> {
        let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
        st.files.remove(path)
    }

    /// Arms a deterministic per-path read error (returned as [`IoBackendError::Failpoint`]).
    pub fn inject_path_error(&self, path: impl Into<PathBuf>, message: impl Into<String>) {
        let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
        st.injected_errors.insert(path.into(), message.into());
    }

    /// Clears any per-path injected error for `path`.
    pub fn clear_path_error(&self, path: &Path) {
        let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
        st.injected_errors.remove(path);
    }

    /// Total number of individual `read_at` calls served.
    pub fn read_count(&self) -> u64 {
        self.state.lock().unwrap_or_else(|e| e.into_inner()).read_count
    }

    /// Total number of `read_batch` calls served.
    pub fn batch_count(&self) -> u64 {
        self.state
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .batch_count
    }

    /// Total payload bytes returned across all reads.
    pub fn bytes_read(&self) -> u64 {
        self.state.lock().unwrap_or_else(|e| e.into_inner()).bytes_read
    }

    /// Resets read/batch/bytes telemetry counters without removing stored files.
    pub fn reset_counters(&self) {
        let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
        st.read_count = 0;
        st.batch_count = 0;
        st.bytes_read = 0;
    }
}

impl AsyncBlockReader for InMemoryBlockReader {
    fn read_at(&self, path: &Path, offset: u64, len: usize) -> Result<Vec<u8>, IoBackendError> {
        let end = offset.checked_add(len as u64).ok_or_else(|| {
            IoBackendError::InvalidRequest(format!("offset {offset} + len {len} overflows u64"))
        })?;

        check_failpoint("io.read_block.before_read").map_err(IoBackendError::Failpoint)?;

        let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(msg) = st.injected_errors.get(path) {
            return Err(IoBackendError::Failpoint(msg.clone()));
        }

        let data = st
            .files
            .get(path)
            .ok_or_else(|| IoBackendError::FileNotFound(path.to_path_buf()))?;
        let file_len = data.len() as u64;
        if end > file_len {
            return Err(IoBackendError::UnexpectedEof {
                path: path.to_path_buf(),
                offset,
                len,
                file_len,
            });
        }

        let start_usize = usize::try_from(offset)
            .map_err(|_| IoBackendError::InvalidRequest("offset overflows usize".into()))?;
        let end_usize = usize::try_from(end)
            .map_err(|_| IoBackendError::InvalidRequest("end offset overflows usize".into()))?;
        let slice = data[start_usize..end_usize].to_vec();
        st.read_count += 1;
        st.bytes_read += slice.len() as u64;
        Ok(slice)
    }

    fn read_batch(&self, reqs: &[ReadRequest]) -> Result<Vec<Vec<u8>>, IoBackendError> {
        {
            let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
            st.batch_count += 1;
        }
        let mut out = Vec::with_capacity(reqs.len());
        for req in reqs {
            out.push(self.read_at(&req.path, req.offset, req.len)?);
        }
        Ok(out)
    }

    fn file_len(&self, path: &Path) -> Result<u64, IoBackendError> {
        let st = self.state.lock().unwrap_or_else(|e| e.into_inner());
        st.files
            .get(path)
            .map(|d| d.len() as u64)
            .ok_or_else(|| IoBackendError::FileNotFound(path.to_path_buf()))
    }

    fn backend_name(&self) -> &'static str {
        "in-memory-mock"
    }
}
