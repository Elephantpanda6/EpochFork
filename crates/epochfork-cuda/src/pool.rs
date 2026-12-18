//! Persistent CUDA host/device memory pools, 3-slot async ring buffers, non-owning stream
//! wrappers, CUDA Graph capture safety guards, and BLAKE3-authenticated CUDA IPC descriptors.
//!
//! Eliminates per-step `cuMemHostAlloc` / `cuMemFreeHost` and `cuMemAlloc` / `cuMemFree`
//! synchronization stalls on hot training loops while providing full CPU-fallback backends
//! (`PoolConfig::allow_cpu_fallback` + `epochfork_core::debug::BackendOverride::CpuFallback`)
//! for deterministic zero-GPU unit testing and differential debugging.

use crate::driver::{
    CuDevicePtr, CuStream, CudaContextHandle, CudaError, CudaEvent, DeviceBuffer, PinnedBuffer,
    CUDA_ERROR_NOT_READY,
};
use epochfork_core::debug::{
    check_failpoint, check_invariant, debug_config, record_event, BackendOverride,
};
use std::fmt;
use std::ptr;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

const SUBSYSTEM: &str = "cuda_pool";
const MAX_RING_SLOTS: usize = 64;
const MAX_SLAB_BYTES: usize = 64 * 1024 * 1024 * 1024; // 64 GiB sanity cap

/// Size of NVIDIA's `CUipcMemHandle` opaque payload in bytes.
pub const CUDA_IPC_HANDLE_SIZE: usize = 64;

/// Domain-separated magic header for serialized `IpcBufferHandle` descriptors.
pub const IPC_DESCRIPTOR_MAGIC: [u8; 8] = *b"EPFKIPC1";

/// Wire format version for serialized `IpcBufferHandle` descriptors.
pub const IPC_DESCRIPTOR_VERSION: u16 = 1;

/// Exact encoded byte length of `IpcBufferHandle::to_bytes`.
pub const IPC_DESCRIPTOR_ENCODED_LEN: usize = 8 + 2 + 2 + 4 + 4 + 8 + 8 + CUDA_IPC_HANDLE_SIZE + 32;

static NEXT_POOL_ID: AtomicU64 = AtomicU64::new(1);

// ---------------------------------------------------------------------------
// Configuration
// ---------------------------------------------------------------------------

/// Configuration shared by `PinnedSlabPool` and `DeviceRingPool`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PoolConfig {
    /// Fixed byte capacity of each pinned host slab or device ring slot.
    pub slab_bytes: usize,
    /// Maximum number of slabs retained/active in a `PinnedSlabPool`.
    pub max_slabs: usize,
    /// Number of persistent slots in a `DeviceRingPool` (default `3` for triple-buffering).
    pub ring_slots: usize,
    /// Permit allocating deterministic heap-backed CPU buffers instead of CUDA memory
    /// (required when running on CPU-only hosts or under `BackendOverride::CpuFallback`).
    pub allow_cpu_fallback: bool,
}

impl Default for PoolConfig {
    fn default() -> Self {
        Self {
            slab_bytes: 16 * 1024 * 1024, // 16 MiB
            max_slabs: 8,
            ring_slots: 3,
            allow_cpu_fallback: false,
        }
    }
}

impl PoolConfig {
    /// Validates pool geometry and checks for capacity arithmetic overflow.
    pub fn validate(&self) -> Result<(), CudaError> {
        if self.slab_bytes == 0 {
            return Err(CudaError::InvalidArg(
                "PoolConfig::slab_bytes must be > 0".into(),
            ));
        }
        if self.slab_bytes > MAX_SLAB_BYTES {
            return Err(CudaError::InvalidArg(format!(
                "PoolConfig::slab_bytes ({}) exceeds maximum ({MAX_SLAB_BYTES})",
                self.slab_bytes
            )));
        }
        if self.max_slabs == 0 {
            return Err(CudaError::InvalidArg(
                "PoolConfig::max_slabs must be > 0".into(),
            ));
        }
        if self.ring_slots == 0 || self.ring_slots > MAX_RING_SLOTS {
            return Err(CudaError::InvalidArg(format!(
                "PoolConfig::ring_slots ({}) must be in 1..={MAX_RING_SLOTS}",
                self.ring_slots
            )));
        }
        if self.slab_bytes.checked_mul(self.max_slabs).is_none() {
            return Err(CudaError::InvalidArg(format!(
                "PoolConfig slab_bytes ({}) * max_slabs ({}) overflows usize",
                self.slab_bytes, self.max_slabs
            )));
        }
        if self.slab_bytes.checked_mul(self.ring_slots).is_none() {
            return Err(CudaError::InvalidArg(format!(
                "PoolConfig slab_bytes ({}) * ring_slots ({}) overflows usize",
                self.slab_bytes, self.ring_slots
            )));
        }
        Ok(())
    }
}

// ---------------------------------------------------------------------------
// CUDA Graph Capture Safety Guard
// ---------------------------------------------------------------------------

/// Tracks active CUDA Graph capture scopes and rejects synchronous driver memory operations
/// (such as `cuMemFree_v2`, `cuMemHostAlloc`, or host-blocking `cuEventSynchronize`) that would
/// invalidate an active stream capture.
pub struct CudaGraphGuard {
    capture_depth: AtomicUsize,
    rejected_ops: AtomicU64,
    capture_epochs: AtomicU64,
    active_label: Mutex<Option<String>>,
}

impl Default for CudaGraphGuard {
    fn default() -> Self {
        Self::new()
    }
}

impl fmt::Debug for CudaGraphGuard {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("CudaGraphGuard")
            .field("capture_depth", &self.capture_depth())
            .field("rejected_ops", &self.rejected_count())
            .field("capture_epochs", &self.capture_epochs())
            .finish()
    }
}

impl CudaGraphGuard {
    pub fn new() -> Self {
        Self {
            capture_depth: AtomicUsize::new(0),
            rejected_ops: AtomicU64::new(0),
            capture_epochs: AtomicU64::new(0),
            active_label: Mutex::new(None),
        }
    }

    /// Returns `true` if at least one CUDA Graph capture scope is currently active.
    pub fn is_capturing(&self) -> bool {
        self.capture_depth.load(Ordering::Acquire) > 0
    }

    /// Current nesting depth of active capture scopes.
    pub fn capture_depth(&self) -> usize {
        self.capture_depth.load(Ordering::Acquire)
    }

    /// Total number of forbidden synchronous operations rejected during capture.
    pub fn rejected_count(&self) -> u64 {
        self.rejected_ops.load(Ordering::Relaxed)
    }

    /// Total number of capture scopes entered over the lifetime of this guard.
    pub fn capture_epochs(&self) -> u64 {
        self.capture_epochs.load(Ordering::Relaxed)
    }

    /// Enters a CUDA Graph capture scope, returning an RAII `GraphCaptureScope` that automatically
    /// exits capture mode on drop (even during stack unwinding).
    pub fn begin_capture(&self, label: impl Into<String>) -> Result<GraphCaptureScope<'_>, CudaError> {
        check_failpoint("cuda_pool.graph.begin_capture").map_err(CudaError::InvalidArg)?;
        let label_str = label.into();
        let prev = self.capture_depth.fetch_add(1, Ordering::AcqRel);
        let epoch = self.capture_epochs.fetch_add(1, Ordering::Relaxed) + 1;
        {
            let mut slot = self
                .active_label
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            *slot = Some(label_str.clone());
        }
        record_event(
            SUBSYSTEM,
            "graph.begin_capture",
            format!("label={label_str} depth={} epoch={epoch}", prev + 1),
            true,
        );
        Ok(GraphCaptureScope {
            guard: self,
            label: label_str,
        })
    }

    /// Rejects any synchronous CUDA Driver API operation while a graph capture scope is active,
    /// recording a structured failure event in `epochfork_core::debug`.
    pub fn check_sync_op_allowed(&self, op: &'static str) -> Result<(), CudaError> {
        if self.is_capturing() {
            let rejections = self.rejected_ops.fetch_add(1, Ordering::Relaxed) + 1;
            let active = self
                .active_label
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .clone()
                .unwrap_or_else(|| "<unnamed>".to_string());
            record_event(
                SUBSYSTEM,
                "graph.reject_sync_op",
                format!(
                    "rejected synchronous op '{op}' during active CUDA Graph capture '{active}' (rejections={rejections})"
                ),
                false,
            );
            return Err(CudaError::InvalidArg(format!(
                "CUDA Graph capture '{active}' is active: synchronous operation '{op}' is forbidden during capture"
            )));
        }
        Ok(())
    }

    /// Convenience check for synchronous allocation calls (`cuMemAlloc_v2`, `cuMemHostAlloc`).
    pub fn check_alloc_allowed(&self, op: &'static str) -> Result<(), CudaError> {
        self.check_sync_op_allowed(op)
    }

    /// Convenience check for synchronous free calls (`cuMemFree_v2`, `cuMemFreeHost`).
    pub fn check_free_allowed(&self, op: &'static str) -> Result<(), CudaError> {
        self.check_sync_op_allowed(op)
    }
}

/// RAII token representing an active CUDA Graph capture scope owned by a `CudaGraphGuard`.
pub struct GraphCaptureScope<'a> {
    guard: &'a CudaGraphGuard,
    label: String,
}

impl GraphCaptureScope<'_> {
    pub fn label(&self) -> &str {
        &self.label
    }
}

impl Drop for GraphCaptureScope<'_> {
    fn drop(&mut self) {
        let prev = self.guard.capture_depth.fetch_sub(1, Ordering::AcqRel);
        let remaining = prev.saturating_sub(1);
        if remaining == 0 {
            let mut slot = self
                .guard
                .active_label
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            *slot = None;
        }
        record_event(
            SUBSYSTEM,
            "graph.end_capture",
            format!("label={} remaining_depth={remaining}", self.label),
            true,
        );
    }
}

// ---------------------------------------------------------------------------
// Pinned Host Slab Pool
// ---------------------------------------------------------------------------

/// Backing memory for a host slab: either real CUDA page-locked memory or a zero-GPU CPU fallback.
pub enum SlabBacking {
    CudaPinned(PinnedBuffer),
    CpuFallback(Vec<u8>),
}

impl fmt::Debug for SlabBacking {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::CudaPinned(buf) => f
                .debug_struct("SlabBacking::CudaPinned")
                .field("len", &buf.len())
                .finish(),
            Self::CpuFallback(buf) => f
                .debug_struct("SlabBacking::CpuFallback")
                .field("len", &buf.len())
                .finish(),
        }
    }
}

impl SlabBacking {
    pub fn len(&self) -> usize {
        match self {
            Self::CudaPinned(buf) => buf.len(),
            Self::CpuFallback(buf) => buf.len(),
        }
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    pub fn is_cuda_pinned(&self) -> bool {
        matches!(self, Self::CudaPinned(_))
    }

    pub fn as_slice(&self) -> &[u8] {
        match self {
            Self::CudaPinned(buf) => buf.as_slice(),
            Self::CpuFallback(buf) => buf.as_slice(),
        }
    }

    pub fn as_mut_slice(&mut self) -> &mut [u8] {
        match self {
            Self::CudaPinned(buf) => buf.as_mut_slice(),
            Self::CpuFallback(buf) => buf.as_mut_slice(),
        }
    }

    pub fn as_cuda_pinned(&self) -> Option<&PinnedBuffer> {
        match self {
            Self::CudaPinned(buf) => Some(buf),
            Self::CpuFallback(_) => None,
        }
    }

    pub fn as_cuda_pinned_mut(&mut self) -> Option<&mut PinnedBuffer> {
        match self {
            Self::CudaPinned(buf) => Some(buf),
            Self::CpuFallback(_) => None,
        }
    }
}

/// Pluggable host-slab allocator backend enabling zero-GPU deterministic mocking.
pub trait SlabAllocatorBackend: Send + Sync {
    fn alloc_slab(&self, bytes: usize) -> Result<SlabBacking, CudaError>;
    fn is_cpu_fallback(&self) -> bool;
    fn backend_name(&self) -> &'static str;
}

/// Production backend allocating portable page-locked host memory via `cuMemHostAlloc`.
pub struct CudaPinnedBackend {
    ctx: Arc<CudaContextHandle>,
}

impl CudaPinnedBackend {
    pub fn new(ctx: Arc<CudaContextHandle>) -> Self {
        Self { ctx }
    }
}

impl SlabAllocatorBackend for CudaPinnedBackend {
    fn alloc_slab(&self, bytes: usize) -> Result<SlabBacking, CudaError> {
        self.ctx.alloc_pinned(bytes).map(SlabBacking::CudaPinned)
    }

    fn is_cpu_fallback(&self) -> bool {
        false
    }

    fn backend_name(&self) -> &'static str {
        "cuda_pinned"
    }
}

/// Deterministic CPU-only mock backend allocating zeroed `Vec<u8>` slabs.
#[derive(Debug, Default, Clone, Copy)]
pub struct CpuFallbackSlabBackend;

impl SlabAllocatorBackend for CpuFallbackSlabBackend {
    fn alloc_slab(&self, bytes: usize) -> Result<SlabBacking, CudaError> {
        if bytes == 0 {
            return Err(CudaError::ZeroSize);
        }
        Ok(SlabBacking::CpuFallback(vec![0u8; bytes]))
    }

    fn is_cpu_fallback(&self) -> bool {
        true
    }

    fn backend_name(&self) -> &'static str {
        "cpu_fallback"
    }
}

/// Snapshot of `PinnedSlabPool` utilization and hit/miss counters.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PinnedPoolStats {
    pub alloc_hits: u64,
    pub alloc_misses: u64,
    pub peak_in_use: usize,
    pub current_in_use: usize,
    pub available_slabs: usize,
    pub max_slabs: usize,
    pub slab_bytes: usize,
}

struct PinnedPoolState {
    free_slabs: Vec<SlabBacking>,
    alloc_hits: u64,
    alloc_misses: u64,
    in_use: usize,
    peak_in_use: usize,
    next_slab_id: u64,
}

struct PinnedSlabPoolInner {
    config: PoolConfig,
    backend: Arc<dyn SlabAllocatorBackend>,
    state: Mutex<PinnedPoolState>,
}

/// Thread-safe persistent host slab pool eliminating per-step `cuMemHostAlloc` / `cuMemFreeHost`
/// stalls. Slabs are automatically zeroed (over their dirty range) and returned to the pool when
/// their RAII `PinnedSlabGuard` drops.
pub struct PinnedSlabPool {
    inner: Arc<PinnedSlabPoolInner>,
}

impl fmt::Debug for PinnedSlabPool {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let stats = self.stats();
        f.debug_struct("PinnedSlabPool")
            .field("backend", &self.inner.backend.backend_name())
            .field("stats", &stats)
            .finish()
    }
}

impl PinnedSlabPool {
    /// Creates a `PinnedSlabPool` backed by CUDA pinned host memory on `ctx`.
    pub fn new_cuda(
        ctx: Arc<CudaContextHandle>,
        config: PoolConfig,
    ) -> Result<Arc<Self>, CudaError> {
        let backend: Arc<dyn SlabAllocatorBackend> = Arc::new(CudaPinnedBackend::new(ctx));
        Self::with_backend(config, backend)
    }

    /// Creates a CPU-fallback `PinnedSlabPool` for zero-GPU execution and unit tests.
    /// Requires `config.allow_cpu_fallback == true`.
    pub fn new_cpu_fallback(config: PoolConfig) -> Result<Arc<Self>, CudaError> {
        config.validate()?;
        if !config.allow_cpu_fallback {
            return Err(CudaError::InvalidArg(
                "PinnedSlabPool::new_cpu_fallback requires PoolConfig::allow_cpu_fallback = true"
                    .into(),
            ));
        }
        let backend: Arc<dyn SlabAllocatorBackend> = Arc::new(CpuFallbackSlabBackend);
        Self::with_backend(config, backend)
    }

    /// Creates a `PinnedSlabPool` selecting CUDA when `ctx` is `Some` and not overridden by
    /// `BackendOverride::CpuFallback`, or CPU fallback when `config.allow_cpu_fallback` is `true`.
    pub fn new_auto(
        ctx: Option<Arc<CudaContextHandle>>,
        config: PoolConfig,
    ) -> Result<Arc<Self>, CudaError> {
        config.validate()?;
        let force_cpu = debug_config().backend_override == BackendOverride::CpuFallback;
        if force_cpu || ctx.is_none() {
            return Self::new_cpu_fallback(config);
        }
        Self::new_cuda(ctx.expect("checked Some above"), config)
    }

    /// Creates a `PinnedSlabPool` using an arbitrary pluggable `SlabAllocatorBackend`.
    pub fn with_backend(
        config: PoolConfig,
        backend: Arc<dyn SlabAllocatorBackend>,
    ) -> Result<Arc<Self>, CudaError> {
        config.validate()?;
        if backend.is_cpu_fallback() && !config.allow_cpu_fallback {
            return Err(CudaError::InvalidArg(
                "CPU fallback slab backend requires PoolConfig::allow_cpu_fallback = true".into(),
            ));
        }
        record_event(
            SUBSYSTEM,
            "pinned.create",
            format!(
                "backend={} slab_bytes={} max_slabs={} allow_cpu_fallback={}",
                backend.backend_name(),
                config.slab_bytes,
                config.max_slabs,
                config.allow_cpu_fallback
            ),
            true,
        );
        Ok(Arc::new(Self {
            inner: Arc::new(PinnedSlabPoolInner {
                config,
                backend,
                state: Mutex::new(PinnedPoolState {
                    free_slabs: Vec::new(),
                    alloc_hits: 0,
                    alloc_misses: 0,
                    in_use: 0,
                    peak_in_use: 0,
                    next_slab_id: 1,
                }),
            }),
        }))
    }

    pub fn config(&self) -> &PoolConfig {
        &self.inner.config
    }

    /// Returns a point-in-time snapshot of pool hit/miss and occupancy statistics.
    pub fn stats(&self) -> PinnedPoolStats {
        let state = self.inner.state.lock().unwrap_or_else(|e| e.into_inner());
        PinnedPoolStats {
            alloc_hits: state.alloc_hits,
            alloc_misses: state.alloc_misses,
            peak_in_use: state.peak_in_use,
            current_in_use: state.in_use,
            available_slabs: state.free_slabs.len(),
            max_slabs: self.inner.config.max_slabs,
            slab_bytes: self.inner.config.slab_bytes,
        }
    }

    /// Pre-allocates up to `count` slabs into the free list (capped at `config.max_slabs`)
    /// so subsequent `acquire_with_guard` calls during CUDA Graph capture are 100% cache hits.
    pub fn prewarm(&self, count: usize) -> Result<usize, CudaError> {
        let target = count.min(self.inner.config.max_slabs);
        let want_cpu = self.resolve_use_cpu()?;
        let mut allocated = 0usize;
        for _ in 0..target {
            {
                let state = self.inner.state.lock().unwrap_or_else(|e| e.into_inner());
                if state.free_slabs.len() + state.in_use >= self.inner.config.max_slabs {
                    break;
                }
            }
            let slab = self.alloc_backing(want_cpu)?;
            let mut state = self.inner.state.lock().unwrap_or_else(|e| e.into_inner());
            if state.free_slabs.len() + state.in_use < self.inner.config.max_slabs {
                state.free_slabs.push(slab);
                allocated += 1;
            }
        }
        record_event(
            SUBSYSTEM,
            "pinned.prewarm",
            format!("requested={count} prewarmed={allocated} cpu_fallback={want_cpu}"),
            true,
        );
        Ok(allocated)
    }

    /// Acquires a slab from the pool, reusing a cached slab when available or allocating on miss.
    pub fn acquire(&self) -> Result<PinnedSlabGuard, CudaError> {
        self.acquire_inner(None)
    }

    /// Acquires a slab while enforcing `CudaGraphGuard` safety: cached slab reuse succeeds during
    /// capture, whereas a cold miss requiring synchronous `cuMemHostAlloc` is rejected.
    pub fn acquire_with_guard(
        &self,
        graph_guard: &CudaGraphGuard,
    ) -> Result<PinnedSlabGuard, CudaError> {
        self.acquire_inner(Some(graph_guard))
    }

    fn resolve_use_cpu(&self) -> Result<bool, CudaError> {
        let forced_cpu = debug_config().backend_override == BackendOverride::CpuFallback;
        if forced_cpu {
            if !self.inner.config.allow_cpu_fallback {
                record_event(
                    SUBSYSTEM,
                    "pinned.backend_override_denied",
                    "BackendOverride::CpuFallback active with allow_cpu_fallback=false",
                    false,
                );
                return Err(CudaError::InvalidArg(
                    "BackendOverride::CpuFallback is active but PoolConfig::allow_cpu_fallback is false"
                        .into(),
                ));
            }
            return Ok(true);
        }
        Ok(self.inner.backend.is_cpu_fallback())
    }

    fn alloc_backing(&self, use_cpu: bool) -> Result<SlabBacking, CudaError> {
        let bytes = self.inner.config.slab_bytes;
        if use_cpu {
            CpuFallbackSlabBackend.alloc_slab(bytes)
        } else {
            self.inner.backend.alloc_slab(bytes)
        }
    }

    fn acquire_inner(
        &self,
        graph_guard: Option<&CudaGraphGuard>,
    ) -> Result<PinnedSlabGuard, CudaError> {
        check_failpoint("cuda_pool.pinned.acquire").map_err(CudaError::InvalidArg)?;
        let want_cpu = self.resolve_use_cpu()?;

        // Fast path: attempt LIFO reuse of a matching cached slab under the lock.
        {
            let mut state = self.inner.state.lock().unwrap_or_else(|e| e.into_inner());
            if state.in_use >= self.inner.config.max_slabs {
                record_event(
                    SUBSYSTEM,
                    "pinned.exhausted",
                    format!(
                        "in_use={} max_slabs={}",
                        state.in_use, self.inner.config.max_slabs
                    ),
                    false,
                );
                return Err(CudaError::InvalidArg(format!(
                    "PinnedSlabPool exhausted: in_use={} reached max_slabs={}",
                    state.in_use, self.inner.config.max_slabs
                )));
            }

            if let Some(pos) = state
                .free_slabs
                .iter()
                .rposition(|s| s.is_cuda_pinned() == !want_cpu)
            {
                let backing = state.free_slabs.swap_remove(pos);
                state.alloc_hits += 1;
                state.in_use += 1;
                if state.in_use > state.peak_in_use {
                    state.peak_in_use = state.in_use;
                }
                let slab_id = state.next_slab_id;
                state.next_slab_id += 1;
                let in_use = state.in_use;
                let peak = state.peak_in_use;
                drop(state);

                check_invariant(
                    SUBSYSTEM,
                    backing.len() == self.inner.config.slab_bytes,
                    "pooled slab length mismatch on cache hit",
                )
                .map_err(CudaError::InvalidArg)?;
                check_invariant(
                    SUBSYSTEM,
                    peak >= in_use && in_use <= self.inner.config.max_slabs,
                    "PinnedSlabPool occupancy invariant violated",
                )
                .map_err(CudaError::InvalidArg)?;

                return Ok(PinnedSlabGuard {
                    pool: Arc::clone(&self.inner),
                    backing: Some(backing),
                    cursor: 0,
                    dirty_all: false,
                    zero_on_return: true,
                    slab_id,
                });
            }

            // Cold miss: check graph capture safety before performing synchronous allocation.
            if let Some(guard) = graph_guard {
                let op = if want_cpu {
                    "cpu_slab_alloc"
                } else {
                    "cuMemHostAlloc"
                };
                guard.check_alloc_allowed(op)?;
            }

            // Reserve capacity slot while mutex is dropped for the allocation call.
            state.in_use += 1;
        }

        let alloc_res = self.alloc_backing(want_cpu);
        let mut state = self.inner.state.lock().unwrap_or_else(|e| e.into_inner());
        let backing = match alloc_res {
            Ok(b) => b,
            Err(e) => {
                state.in_use = state.in_use.saturating_sub(1);
                record_event(
                    SUBSYSTEM,
                    "pinned.alloc_failed",
                    format!("cpu_fallback={want_cpu} err={e}"),
                    false,
                );
                return Err(e);
            }
        };

        if backing.len() != self.inner.config.slab_bytes {
            state.in_use = state.in_use.saturating_sub(1);
            return Err(CudaError::InvalidArg(format!(
                "allocated slab len {} != configured slab_bytes {}",
                backing.len(),
                self.inner.config.slab_bytes
            )));
        }

        state.alloc_misses += 1;
        if state.in_use > state.peak_in_use {
            state.peak_in_use = state.in_use;
        }
        let slab_id = state.next_slab_id;
        state.next_slab_id += 1;
        let misses = state.alloc_misses;
        let in_use = state.in_use;
        drop(state);

        record_event(
            SUBSYSTEM,
            "pinned.alloc_miss",
            format!(
                "slab_id={slab_id} bytes={} cpu_fallback={want_cpu} misses={misses} in_use={in_use}",
                self.inner.config.slab_bytes
            ),
            true,
        );

        Ok(PinnedSlabGuard {
            pool: Arc::clone(&self.inner),
            backing: Some(backing),
            cursor: 0,
            dirty_all: false,
            zero_on_return: true,
            slab_id,
        })
    }
}

/// RAII handle to a slab leased from `PinnedSlabPool`.
///
/// Automatically zeroes modified bytes, resets its write cursor, and returns the slab to its
/// owning pool on drop.
pub struct PinnedSlabGuard {
    pool: Arc<PinnedSlabPoolInner>,
    backing: Option<SlabBacking>,
    cursor: usize,
    dirty_all: bool,
    zero_on_return: bool,
    slab_id: u64,
}

impl fmt::Debug for PinnedSlabGuard {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("PinnedSlabGuard")
            .field("slab_id", &self.slab_id)
            .field("cursor", &self.cursor)
            .field("backing", &self.backing)
            .finish()
    }
}

impl PinnedSlabGuard {
    /// Monotonic lease identifier assigned by the pool.
    pub fn slab_id(&self) -> u64 {
        self.slab_id
    }

    /// Total capacity of the slab in bytes.
    pub fn capacity(&self) -> usize {
        self.backing().len()
    }

    /// Number of bytes written through cursor-based writes (`write_bytes` / `set_used_len`).
    pub fn used_len(&self) -> usize {
        self.cursor
    }

    /// Returns `true` if backed by real CUDA page-locked memory.
    pub fn is_cuda_pinned(&self) -> bool {
        self.backing().is_cuda_pinned()
    }

    /// Configures whether modified bytes are zeroed before returning the slab to the pool.
    pub fn set_zero_on_return(&mut self, zero: bool) {
        self.zero_on_return = zero;
    }

    /// Immutable access to the underlying `SlabBacking`.
    pub fn backing(&self) -> &SlabBacking {
        self.backing
            .as_ref()
            .expect("PinnedSlabGuard backing present until Drop")
    }

    /// Mutable access to the underlying `SlabBacking` (marks full slab dirty for zeroing on drop).
    pub fn backing_mut(&mut self) -> &mut SlabBacking {
        self.dirty_all = true;
        self.backing
            .as_mut()
            .expect("PinnedSlabGuard backing present until Drop")
    }

    pub fn as_slice(&self) -> &[u8] {
        self.backing().as_slice()
    }

    /// Slice of bytes `[0..self.used_len()]`.
    pub fn as_used_slice(&self) -> &[u8] {
        &self.backing().as_slice()[..self.cursor]
    }

    /// Mutable view of the full slab (marks the entire slab dirty for zeroing on drop).
    pub fn as_mut_slice(&mut self) -> &mut [u8] {
        self.dirty_all = true;
        self.backing
            .as_mut()
            .expect("PinnedSlabGuard backing present until Drop")
            .as_mut_slice()
    }

    /// Appends `data` at the current write cursor and advances `used_len`.
    pub fn write_bytes(&mut self, data: &[u8]) -> Result<usize, CudaError> {
        let cap = self.capacity();
        let end = self.cursor.checked_add(data.len()).ok_or_else(|| {
            CudaError::InvalidArg("PinnedSlabGuard write cursor overflow".into())
        })?;
        if end > cap {
            return Err(CudaError::InvalidArg(format!(
                "PinnedSlabGuard write overflow: cursor={} + len={} > capacity={cap}",
                self.cursor,
                data.len()
            )));
        }
        let start = self.cursor;
        let dst = self
            .backing
            .as_mut()
            .expect("PinnedSlabGuard backing present until Drop")
            .as_mut_slice();
        dst[start..end].copy_from_slice(data);
        self.cursor = end;
        Ok(end)
    }

    /// Sets the logical cursor position after external DMA/direct writes.
    pub fn set_used_len(&mut self, len: usize) -> Result<(), CudaError> {
        let cap = self.capacity();
        if len > cap {
            return Err(CudaError::InvalidArg(format!(
                "PinnedSlabGuard used_len ({len}) exceeds capacity ({cap})"
            )));
        }
        self.cursor = len;
        Ok(())
    }

    /// Resets the write cursor to zero (does not immediately zero memory; drop zeroes dirty bytes).
    pub fn reset_cursor(&mut self) {
        if self.cursor > 0 {
            self.dirty_all = true;
        }
        self.cursor = 0;
    }
}

impl Drop for PinnedSlabGuard {
    fn drop(&mut self) {
        if let Some(mut backing) = self.backing.take() {
            if self.zero_on_return {
                let len = backing.len();
                let zero_len = if self.dirty_all {
                    len
                } else {
                    self.cursor.min(len)
                };
                if zero_len > 0 {
                    backing.as_mut_slice()[..zero_len].fill(0);
                }
            }
            self.cursor = 0;
            self.dirty_all = false;

            let mut state = self.pool.state.lock().unwrap_or_else(|e| e.into_inner());
            state.in_use = state.in_use.saturating_sub(1);
            if state.free_slabs.len() < self.pool.config.max_slabs
                && backing.len() == self.pool.config.slab_bytes
            {
                state.free_slabs.push(backing);
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Persistent 3-Slot Device Ring Buffer
// ---------------------------------------------------------------------------

/// Backing storage for a `DeviceRingPool` slot: GPU `DeviceBuffer` or CPU fallback `Vec<u8>`.
pub enum DeviceSlotBacking {
    CudaDevice(DeviceBuffer),
    CpuFallback(Vec<u8>),
}

impl fmt::Debug for DeviceSlotBacking {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::CudaDevice(buf) => f
                .debug_struct("DeviceSlotBacking::CudaDevice")
                .field("device_ordinal", &buf.device_ordinal())
                .field("dptr", &format_args!("{:#x}", buf.device_ptr()))
                .field("len", &buf.len())
                .finish(),
            Self::CpuFallback(buf) => f
                .debug_struct("DeviceSlotBacking::CpuFallback")
                .field("len", &buf.len())
                .finish(),
        }
    }
}

impl DeviceSlotBacking {
    pub fn len(&self) -> usize {
        match self {
            Self::CudaDevice(buf) => buf.len(),
            Self::CpuFallback(buf) => buf.len(),
        }
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    pub fn is_cuda_device(&self) -> bool {
        matches!(self, Self::CudaDevice(_))
    }

    pub fn device_ptr(&self) -> Option<CuDevicePtr> {
        match self {
            Self::CudaDevice(buf) => Some(buf.device_ptr()),
            Self::CpuFallback(_) => None,
        }
    }

    pub fn as_cuda_buffer(&self) -> Option<&DeviceBuffer> {
        match self {
            Self::CudaDevice(buf) => Some(buf),
            Self::CpuFallback(_) => None,
        }
    }

    pub fn as_cpu_slice(&self) -> Option<&[u8]> {
        match self {
            Self::CudaDevice(_) => None,
            Self::CpuFallback(buf) => Some(buf.as_slice()),
        }
    }

    pub fn as_cpu_slice_mut(&mut self) -> Option<&mut [u8]> {
        match self {
            Self::CudaDevice(_) => None,
            Self::CpuFallback(buf) => Some(buf.as_mut_slice()),
        }
    }
}

/// Readiness handle tracked per `DeviceRingPool` slot.
///
/// Production code attaches a real `CudaEvent` recorded on the consumer stream; zero-GPU unit
/// tests can attach a deterministic `MockReady(Arc<AtomicBool>)` to simulate in-flight GPU work.
pub enum SlotReadyEvent {
    Cuda(CudaEvent),
    MockReady(Arc<AtomicBool>),
}

impl fmt::Debug for SlotReadyEvent {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Cuda(_) => f.write_str("SlotReadyEvent::Cuda(<event>)"),
            Self::MockReady(flag) => f
                .debug_tuple("SlotReadyEvent::MockReady")
                .field(&flag.load(Ordering::Acquire))
                .finish(),
        }
    }
}

impl SlotReadyEvent {
    /// Creates a deterministic mock readiness event for CPU-only testing.
    pub fn mock(ready: bool) -> (Self, Arc<AtomicBool>) {
        let flag = Arc::new(AtomicBool::new(ready));
        (Self::MockReady(Arc::clone(&flag)), flag)
    }

    /// Non-blocking readiness poll (`cuEventQuery` on CUDA).
    pub fn is_ready(&self) -> Result<bool, CudaError> {
        match self {
            Self::Cuda(ev) => ev.is_ready(),
            Self::MockReady(flag) => Ok(flag.load(Ordering::Acquire)),
        }
    }

    /// Synchronizes until the event completes (`cuEventSynchronize` on CUDA).
    ///
    /// For `MockReady(false)`, returns `CUDA_ERROR_NOT_READY` immediately rather than blocking
    /// single-threaded unit tests indefinitely.
    pub fn synchronize(&self) -> Result<(), CudaError> {
        match self {
            Self::Cuda(ev) => ev.synchronize(),
            Self::MockReady(flag) => {
                if flag.load(Ordering::Acquire) {
                    Ok(())
                } else {
                    Err(CudaError::Api {
                        op: "mock_event_synchronize",
                        code: CUDA_ERROR_NOT_READY,
                    })
                }
            }
        }
    }
}

/// Pluggable device-slot allocator backend for `DeviceRingPool`.
pub trait DeviceRingBackend: Send + Sync {
    fn alloc_slot(&self, bytes: usize) -> Result<DeviceSlotBacking, CudaError>;
    fn is_cpu_fallback(&self) -> bool;
    fn backend_name(&self) -> &'static str;
}

/// Production backend allocating persistent `DeviceBuffer` ring slots in the primary CUDA context.
pub struct CudaDeviceRingBackend {
    ctx: Arc<CudaContextHandle>,
}

impl CudaDeviceRingBackend {
    pub fn new(ctx: Arc<CudaContextHandle>) -> Self {
        Self { ctx }
    }
}

impl DeviceRingBackend for CudaDeviceRingBackend {
    fn alloc_slot(&self, bytes: usize) -> Result<DeviceSlotBacking, CudaError> {
        self.ctx
            .alloc_device(bytes)
            .map(DeviceSlotBacking::CudaDevice)
    }

    fn is_cpu_fallback(&self) -> bool {
        false
    }

    fn backend_name(&self) -> &'static str {
        "cuda_device"
    }
}

/// Deterministic CPU-only mock backend for `DeviceRingPool`.
#[derive(Debug, Default, Clone, Copy)]
pub struct CpuFallbackRingBackend;

impl DeviceRingBackend for CpuFallbackRingBackend {
    fn alloc_slot(&self, bytes: usize) -> Result<DeviceSlotBacking, CudaError> {
        if bytes == 0 {
            return Err(CudaError::ZeroSize);
        }
        Ok(DeviceSlotBacking::CpuFallback(vec![0u8; bytes]))
    }

    fn is_cpu_fallback(&self) -> bool {
        true
    }

    fn backend_name(&self) -> &'static str {
        "cpu_fallback"
    }
}

/// Statistics snapshot for `DeviceRingPool`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DeviceRingStats {
    pub ring_slots: usize,
    pub slot_bytes: usize,
    pub in_use: usize,
    pub total_acquires: u64,
    pub total_releases: u64,
    pub event_waits: u64,
    pub next_slot: usize,
}

struct RingSlotEntry {
    backing: Option<DeviceSlotBacking>,
    ready_event: Option<SlotReadyEvent>,
    in_use: bool,
    generation: u64,
}

struct DeviceRingState {
    slots: Vec<RingSlotEntry>,
    next_slot: usize,
    in_use_count: usize,
    total_acquires: u64,
    total_releases: u64,
    event_waits: u64,
}

struct DeviceRingPoolInner {
    pool_id: u64,
    config: PoolConfig,
    backend_name: &'static str,
    state: Mutex<DeviceRingState>,
}

/// Unwind-safe rollback guard restoring a reserved ring slot if event synchronization fails
/// or panics before `DeviceRingSlot` is constructed.
struct RingReserveRollback<'a> {
    inner: &'a DeviceRingPoolInner,
    slot_index: usize,
    saved_event: Option<SlotReadyEvent>,
    armed: bool,
}

impl Drop for RingReserveRollback<'_> {
    fn drop(&mut self) {
        if self.armed {
            let mut state = self.inner.state.lock().unwrap_or_else(|e| e.into_inner());
            let entry = &mut state.slots[self.slot_index];
            entry.in_use = false;
            if let Some(ev) = self.saved_event.take() {
                entry.ready_event = Some(ev);
            }
        }
    }
}

/// Persistent multi-slot (default 3-slot) GPU/CPU ring buffer with per-slot `CudaEvent` readiness
/// tracking and round-robin wrap-around.
pub struct DeviceRingPool {
    inner: Arc<DeviceRingPoolInner>,
}

impl fmt::Debug for DeviceRingPool {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("DeviceRingPool")
            .field("pool_id", &self.inner.pool_id)
            .field("backend", &self.inner.backend_name)
            .field("stats", &self.stats())
            .finish()
    }
}

impl DeviceRingPool {
    /// Allocates a persistent `config.ring_slots`-slot CUDA device ring pool.
    pub fn new_cuda(
        ctx: Arc<CudaContextHandle>,
        config: PoolConfig,
    ) -> Result<Arc<Self>, CudaError> {
        let backend: Arc<dyn DeviceRingBackend> = Arc::new(CudaDeviceRingBackend::new(ctx));
        Self::with_backend(config, backend)
    }

    /// Allocates a deterministic CPU-fallback ring pool (requires `allow_cpu_fallback = true`).
    pub fn new_cpu_fallback(config: PoolConfig) -> Result<Arc<Self>, CudaError> {
        config.validate()?;
        if !config.allow_cpu_fallback {
            return Err(CudaError::InvalidArg(
                "DeviceRingPool::new_cpu_fallback requires PoolConfig::allow_cpu_fallback = true"
                    .into(),
            ));
        }
        let backend: Arc<dyn DeviceRingBackend> = Arc::new(CpuFallbackRingBackend);
        Self::with_backend(config, backend)
    }

    /// Allocates a ring pool automatically honoring `BackendOverride::CpuFallback`.
    pub fn new_auto(
        ctx: Option<Arc<CudaContextHandle>>,
        config: PoolConfig,
    ) -> Result<Arc<Self>, CudaError> {
        config.validate()?;
        let force_cpu = debug_config().backend_override == BackendOverride::CpuFallback;
        if force_cpu || ctx.is_none() {
            return Self::new_cpu_fallback(config);
        }
        Self::new_cuda(ctx.expect("checked Some above"), config)
    }

    /// Allocates a ring pool using an arbitrary pluggable `DeviceRingBackend`.
    pub fn with_backend(
        config: PoolConfig,
        backend: Arc<dyn DeviceRingBackend>,
    ) -> Result<Arc<Self>, CudaError> {
        config.validate()?;
        let force_cpu = debug_config().backend_override == BackendOverride::CpuFallback;
        let use_cpu = force_cpu || backend.is_cpu_fallback();
        if use_cpu && !config.allow_cpu_fallback {
            return Err(CudaError::InvalidArg(
                "CPU fallback ring backend requires PoolConfig::allow_cpu_fallback = true".into(),
            ));
        }

        let effective_name = if force_cpu {
            CpuFallbackRingBackend.backend_name()
        } else {
            backend.backend_name()
        };

        let mut slots = Vec::with_capacity(config.ring_slots);
        for _ in 0..config.ring_slots {
            let backing = if force_cpu {
                CpuFallbackRingBackend.alloc_slot(config.slab_bytes)?
            } else {
                backend.alloc_slot(config.slab_bytes)?
            };
            check_invariant(
                SUBSYSTEM,
                backing.len() == config.slab_bytes,
                "allocated ring slot size mismatch",
            )
            .map_err(CudaError::InvalidArg)?;
            slots.push(RingSlotEntry {
                backing: Some(backing),
                ready_event: None,
                in_use: false,
                generation: 0,
            });
        }

        let pool_id = NEXT_POOL_ID.fetch_add(1, Ordering::Relaxed);
        record_event(
            SUBSYSTEM,
            "ring.create",
            format!(
                "pool_id={pool_id} backend={effective_name} slots={} slot_bytes={}",
                config.ring_slots, config.slab_bytes
            ),
            true,
        );

        Ok(Arc::new(Self {
            inner: Arc::new(DeviceRingPoolInner {
                pool_id,
                config,
                backend_name: effective_name,
                state: Mutex::new(DeviceRingState {
                    slots,
                    next_slot: 0,
                    in_use_count: 0,
                    total_acquires: 0,
                    total_releases: 0,
                    event_waits: 0,
                }),
            }),
        }))
    }

    pub fn config(&self) -> &PoolConfig {
        &self.inner.config
    }

    pub fn stats(&self) -> DeviceRingStats {
        let state = self.inner.state.lock().unwrap_or_else(|e| e.into_inner());
        DeviceRingStats {
            ring_slots: self.inner.config.ring_slots,
            slot_bytes: self.inner.config.slab_bytes,
            in_use: state.in_use_count,
            total_acquires: state.total_acquires,
            total_releases: state.total_releases,
            event_waits: state.event_waits,
            next_slot: state.next_slot,
        }
    }

    /// Acquires the next available ring slot in round-robin order, synchronizing on its prior
    /// `CudaEvent` / `SlotReadyEvent` if one was attached at release time.
    pub fn acquire_slot(&self) -> Result<DeviceRingSlot, CudaError> {
        self.acquire_slot_inner(None)
    }

    /// Acquires the next ring slot while enforcing `CudaGraphGuard`: rejects host-blocking
    /// `cuEventSynchronize` if a pending readiness event would require synchronization during
    /// active graph capture.
    pub fn acquire_slot_with_guard(
        &self,
        graph_guard: &CudaGraphGuard,
    ) -> Result<DeviceRingSlot, CudaError> {
        self.acquire_slot_inner(Some(graph_guard))
    }

    /// Non-blocking ring acquisition: returns `Ok(None)` if the next candidate slot is still
    /// busy on the GPU (`is_ready() == false`) or all slots are checked out.
    pub fn try_acquire_slot(&self) -> Result<Option<DeviceRingSlot>, CudaError> {
        check_failpoint("cuda_pool.ring.acquire").map_err(CudaError::InvalidArg)?;
        let n = self.inner.config.ring_slots;
        let mut state = self.inner.state.lock().unwrap_or_else(|e| e.into_inner());
        let start = state.next_slot;

        for offset in 0..n {
            let idx = (start + offset) % n;
            if state.slots[idx].in_use {
                continue;
            }
            if let Some(ref ev) = state.slots[idx].ready_event {
                if !ev.is_ready()? {
                    continue;
                }
            }
            let entry = &mut state.slots[idx];
            entry.ready_event = None;
            entry.in_use = true;
            entry.generation += 1;
            let generation = entry.generation;
            let backing = entry
                .backing
                .take()
                .ok_or_else(|| CudaError::InvalidArg("ring slot backing missing".into()))?;
            state.in_use_count += 1;
            state.total_acquires += 1;
            state.next_slot = (idx + 1) % n;
            return Ok(Some(DeviceRingSlot {
                inner: Arc::clone(&self.inner),
                slot_index: idx,
                generation,
                backing: Some(backing),
            }));
        }

        Ok(None)
    }

    fn acquire_slot_inner(
        &self,
        graph_guard: Option<&CudaGraphGuard>,
    ) -> Result<DeviceRingSlot, CudaError> {
        check_failpoint("cuda_pool.ring.acquire").map_err(CudaError::InvalidArg)?;
        let n = self.inner.config.ring_slots;

        let (idx, pending_ev) = {
            let mut state = self.inner.state.lock().unwrap_or_else(|e| e.into_inner());
            let start = state.next_slot;
            let mut chosen = None;
            for offset in 0..n {
                let cand = (start + offset) % n;
                if !state.slots[cand].in_use {
                    chosen = Some(cand);
                    break;
                }
            }
            let Some(idx) = chosen else {
                record_event(
                    SUBSYSTEM,
                    "ring.exhausted",
                    format!(
                        "pool_id={} all {} ring slots are in use",
                        self.inner.pool_id, n
                    ),
                    false,
                );
                return Err(CudaError::InvalidArg(format!(
                    "DeviceRingPool exhausted: all {n} ring slots are currently in use"
                )));
            };

            let ev = state.slots[idx].ready_event.take();
            if ev.is_some() {
                if let Some(guard) = graph_guard {
                    if let Err(e) = guard.check_sync_op_allowed("cuEventSynchronize") {
                        // Restore event before failing capture check so state stays spotless.
                        state.slots[idx].ready_event = ev;
                        return Err(e);
                    }
                }
            }
            state.slots[idx].in_use = true;
            (idx, ev)
        };

        let waited = pending_ev.is_some();
        let mut rollback = RingReserveRollback {
            inner: &self.inner,
            slot_index: idx,
            saved_event: pending_ev,
            armed: true,
        };

        if let Some(ref ev) = rollback.saved_event {
            ev.synchronize()?;
        }

        // Event completed (or none existed); clear saved_event and finalize checkout.
        rollback.saved_event = None;
        let mut state = self.inner.state.lock().unwrap_or_else(|e| e.into_inner());
        let entry = &mut state.slots[idx];
        let backing = entry
            .backing
            .take()
            .ok_or_else(|| CudaError::InvalidArg("ring slot backing missing on checkout".into()))?;
        entry.generation += 1;
        let generation = entry.generation;
        state.in_use_count += 1;
        state.total_acquires += 1;
        if waited {
            state.event_waits += 1;
        }
        state.next_slot = (idx + 1) % n;
        rollback.armed = false;
        let in_use_now = state.in_use_count;
        drop(state);

        check_invariant(
            SUBSYSTEM,
            backing.len() == self.inner.config.slab_bytes && in_use_now <= n,
            "DeviceRingPool slot invariant violated",
        )
        .map_err(CudaError::InvalidArg)?;

        record_event(
            SUBSYSTEM,
            "ring.acquire",
            format!(
                "pool_id={} slot={idx} gen={generation} waited={waited} in_use={in_use_now}",
                self.inner.pool_id
            ),
            true,
        );

        Ok(DeviceRingSlot {
            inner: Arc::clone(&self.inner),
            slot_index: idx,
            generation,
            backing: Some(backing),
        })
    }

    /// Returns a checked-out `DeviceRingSlot` back to the ring with an optional readiness event.
    ///
    /// Subsequent acquires of this slot will synchronize on `ready_event` before overwriting it.
    pub fn release_slot(
        &self,
        mut slot: DeviceRingSlot,
        ready_event: Option<SlotReadyEvent>,
    ) -> Result<(), CudaError> {
        if slot.inner.pool_id != self.inner.pool_id {
            return Err(CudaError::InvalidArg(format!(
                "DeviceRingSlot belongs to pool {}, cannot release into pool {}",
                slot.inner.pool_id, self.inner.pool_id
            )));
        }
        let backing = slot
            .backing
            .take()
            .ok_or_else(|| CudaError::InvalidArg("DeviceRingSlot already released".into()))?;
        let idx = slot.slot_index;
        let generation = slot.generation;
        let has_event = ready_event.is_some();

        let mut state = self.inner.state.lock().unwrap_or_else(|e| e.into_inner());
        let entry = &mut state.slots[idx];
        entry.backing = Some(backing);
        entry.ready_event = ready_event;
        entry.in_use = false;
        state.in_use_count = state.in_use_count.saturating_sub(1);
        state.total_releases += 1;
        drop(state);

        record_event(
            SUBSYSTEM,
            "ring.release",
            format!(
                "pool_id={} slot={idx} gen={generation} has_event={has_event}",
                self.inner.pool_id
            ),
            true,
        );
        Ok(())
    }

    /// Convenience wrapper attaching a real `CudaEvent` when releasing a slot back to the ring.
    pub fn release_slot_with_cuda_event(
        &self,
        slot: DeviceRingSlot,
        event: CudaEvent,
    ) -> Result<(), CudaError> {
        self.release_slot(slot, Some(SlotReadyEvent::Cuda(event)))
    }
}

/// Checked-out slot handle from `DeviceRingPool`.
///
/// Prefer returning via `DeviceRingPool::release_slot` so a consumer `CudaEvent` can be attached;
/// if dropped directly (e.g., on early error return or unwind), `Drop` automatically returns the
/// backing buffer to the ring so no slot is ever leaked.
pub struct DeviceRingSlot {
    inner: Arc<DeviceRingPoolInner>,
    slot_index: usize,
    generation: u64,
    backing: Option<DeviceSlotBacking>,
}

impl fmt::Debug for DeviceRingSlot {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("DeviceRingSlot")
            .field("pool_id", &self.inner.pool_id)
            .field("slot_index", &self.slot_index)
            .field("generation", &self.generation)
            .field("backing", &self.backing)
            .finish()
    }
}

impl DeviceRingSlot {
    pub fn slot_index(&self) -> usize {
        self.slot_index
    }

    pub fn generation(&self) -> u64 {
        self.generation
    }

    pub fn len(&self) -> usize {
        self.backing().len()
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    pub fn backing(&self) -> &DeviceSlotBacking {
        self.backing
            .as_ref()
            .expect("DeviceRingSlot backing present until release/Drop")
    }

    pub fn backing_mut(&mut self) -> &mut DeviceSlotBacking {
        self.backing
            .as_mut()
            .expect("DeviceRingSlot backing present until release/Drop")
    }

    pub fn device_ptr(&self) -> Option<CuDevicePtr> {
        self.backing().device_ptr()
    }
}

impl Drop for DeviceRingSlot {
    fn drop(&mut self) {
        if let Some(backing) = self.backing.take() {
            let mut state = self.inner.state.lock().unwrap_or_else(|e| e.into_inner());
            let entry = &mut state.slots[self.slot_index];
            entry.backing = Some(backing);
            entry.ready_event = None;
            entry.in_use = false;
            state.in_use_count = state.in_use_count.saturating_sub(1);
            state.total_releases += 1;
        }
    }
}

// ---------------------------------------------------------------------------
// Non-Owning External CUDA Stream Wrapper
// ---------------------------------------------------------------------------

/// Non-owning wrapper around an externally managed CUDA stream handle (`CUstream`), such as
/// PyTorch's `torch.cuda.current_stream().cuda_stream` pointer.
///
/// Dropping `BorrowedCudaStream` **never** destroys the underlying CUDA stream.
///
/// # Safety Contract
/// Callers creating a non-null `BorrowedCudaStream` must guarantee that the underlying `CUstream`
/// remains valid and associated with the target `CudaContextHandle` for the duration of every
/// method call made on this wrapper.
#[derive(Clone, Copy, PartialEq, Eq)]
pub struct BorrowedCudaStream {
    raw: CuStream,
}

// SAFETY: Raw CUDA stream handles are opaque thread-safe driver pointers; callers enforce lifetime.
unsafe impl Send for BorrowedCudaStream {}
unsafe impl Sync for BorrowedCudaStream {}

impl fmt::Debug for BorrowedCudaStream {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("BorrowedCudaStream")
            .field("raw", &format_args!("{:p}", self.raw))
            .field("is_default", &self.is_default_stream())
            .finish()
    }
}

impl BorrowedCudaStream {
    /// Wraps a raw external `CuStream` pointer without taking ownership.
    ///
    /// # Safety
    /// `raw` must either be null (CUDA default stream) or a live `CUstream` handle valid for the
    /// lifetime of all operations invoked through the returned `BorrowedCudaStream`.
    pub unsafe fn from_raw(raw: CuStream) -> Self {
        Self { raw }
    }

    /// Wraps an external stream address passed as an integer (e.g., from Python / DLPack).
    ///
    /// # Safety
    /// `addr` must be `0` (default stream) or a valid live `CUstream` handle pointer value.
    pub unsafe fn from_usize(addr: usize) -> Self {
        Self {
            raw: addr as CuStream,
        }
    }

    /// Returns a `BorrowedCudaStream` referring to CUDA's legacy default stream (`NULL`).
    pub fn default_stream() -> Self {
        Self {
            raw: ptr::null_mut(),
        }
    }

    /// Returns the underlying raw `CuStream` pointer.
    pub fn raw(&self) -> CuStream {
        self.raw
    }

    /// Returns the raw stream pointer encoded as `usize`.
    pub fn as_usize(&self) -> usize {
        self.raw as usize
    }

    /// Returns `true` if this wrapper refers to CUDA's default stream (`NULL`).
    pub fn is_default_stream(&self) -> bool {
        self.raw.is_null()
    }

    /// Records a `CudaEvent` on this borrowed stream within `ctx`'s primary CUDA context.
    ///
    /// # Safety
    /// `self.raw` must be null or a currently valid `CUstream` belonging to `ctx`'s CUDA context.
    pub unsafe fn record_event_on(
        &self,
        ctx: &Arc<CudaContextHandle>,
    ) -> Result<CudaEvent, CudaError> {
        check_failpoint("cuda_pool.stream.record_event").map_err(CudaError::InvalidArg)?;
        record_event(
            SUBSYSTEM,
            "borrowed_stream.record_event",
            format!("stream={:p} device={}", self.raw, ctx.ordinal()),
            true,
        );
        ctx.record_event_on_raw_stream(self.raw)
    }
}

// ---------------------------------------------------------------------------
// BLAKE3-Authenticated Multi-Process CUDA IPC Buffer Descriptor
// ---------------------------------------------------------------------------

/// Serializable metadata descriptor wrapping a 64-byte CUDA IPC handle (`CUipcMemHandle`)
/// together with tensor bounds, producer process ID, and a domain-separated BLAKE3-256
/// integrity tag for cross-process GPU tensor sharing.
#[derive(Clone, PartialEq, Eq)]
pub struct IpcBufferHandle {
    pub raw_handle: [u8; CUDA_IPC_HANDLE_SIZE],
    pub device_ordinal: i32,
    pub byte_offset: u64,
    pub byte_len: u64,
    pub dtype_code: u16,
    pub producer_pid: u32,
    pub tag: [u8; 32],
}

impl fmt::Debug for IpcBufferHandle {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("IpcBufferHandle")
            .field("device_ordinal", &self.device_ordinal)
            .field("byte_offset", &self.byte_offset)
            .field("byte_len", &self.byte_len)
            .field("dtype_code", &self.dtype_code)
            .field("producer_pid", &self.producer_pid)
            .field("tag", &encode_hex(&self.tag))
            .finish()
    }
}

impl IpcBufferHandle {
    /// Constructs a validated `IpcBufferHandle` and computes its BLAKE3-256 verification tag.
    pub fn new(
        raw_handle: [u8; CUDA_IPC_HANDLE_SIZE],
        device_ordinal: i32,
        byte_offset: u64,
        byte_len: u64,
        dtype_code: u16,
        producer_pid: u32,
    ) -> Result<Self, CudaError> {
        Self::validate_fields(device_ordinal, byte_offset, byte_len)?;
        let mut handle = Self {
            raw_handle,
            device_ordinal,
            byte_offset,
            byte_len,
            dtype_code,
            producer_pid,
            tag: [0u8; 32],
        };
        handle.tag = handle.compute_tag();
        Ok(handle)
    }

    fn validate_fields(
        device_ordinal: i32,
        byte_offset: u64,
        byte_len: u64,
    ) -> Result<(), CudaError> {
        if device_ordinal < 0 {
            return Err(CudaError::InvalidArg(format!(
                "IpcBufferHandle device_ordinal ({device_ordinal}) must be >= 0"
            )));
        }
        if byte_len == 0 {
            return Err(CudaError::ZeroSize);
        }
        if byte_offset.checked_add(byte_len).is_none() {
            return Err(CudaError::InvalidArg(format!(
                "IpcBufferHandle byte range overflow ({byte_offset} + {byte_len})"
            )));
        }
        Ok(())
    }

    /// Computes the canonical domain-separated BLAKE3-256 verification tag over all descriptor
    /// metadata and the 64-byte `raw_handle`.
    pub fn compute_tag(&self) -> [u8; 32] {
        const DOMAIN: &[u8] = b"epochfork.cuda.ipc.v1\0";
        let mut payload = [0u8; 22 + 2 + 4 + 8 + 8 + 2 + 4 + CUDA_IPC_HANDLE_SIZE];
        let mut pos = 0usize;
        payload[pos..pos + DOMAIN.len()].copy_from_slice(DOMAIN);
        pos += DOMAIN.len();
        payload[pos..pos + 2].copy_from_slice(&IPC_DESCRIPTOR_VERSION.to_le_bytes());
        pos += 2;
        payload[pos..pos + 4].copy_from_slice(&self.device_ordinal.to_le_bytes());
        pos += 4;
        payload[pos..pos + 8].copy_from_slice(&self.byte_offset.to_le_bytes());
        pos += 8;
        payload[pos..pos + 8].copy_from_slice(&self.byte_len.to_le_bytes());
        pos += 8;
        payload[pos..pos + 2].copy_from_slice(&self.dtype_code.to_le_bytes());
        pos += 2;
        payload[pos..pos + 4].copy_from_slice(&self.producer_pid.to_le_bytes());
        pos += 4;
        payload[pos..pos + CUDA_IPC_HANDLE_SIZE].copy_from_slice(&self.raw_handle);
        blake3_hash_256(&payload)
    }

    /// Verifies metadata bounds and the BLAKE3-256 tag in constant time.
    pub fn verify(&self) -> Result<(), CudaError> {
        Self::validate_fields(self.device_ordinal, self.byte_offset, self.byte_len)?;
        let expected = self.compute_tag();
        let mut diff = 0u8;
        for (a, b) in self.tag.iter().zip(expected.iter()) {
            diff |= a ^ b;
        }
        if diff != 0 {
            record_event(
                SUBSYSTEM,
                "ipc.verify_failed",
                format!(
                    "device={} byte_len={} pid={}",
                    self.device_ordinal, self.byte_len, self.producer_pid
                ),
                false,
            );
            return Err(CudaError::InvalidArg(
                "IpcBufferHandle BLAKE3 verification tag mismatch".into(),
            ));
        }
        Ok(())
    }

    /// Serializes this descriptor to a fixed-size, little-endian 132-byte wire representation.
    pub fn to_bytes(&self) -> [u8; IPC_DESCRIPTOR_ENCODED_LEN] {
        let mut out = [0u8; IPC_DESCRIPTOR_ENCODED_LEN];
        out[0..8].copy_from_slice(&IPC_DESCRIPTOR_MAGIC);
        out[8..10].copy_from_slice(&IPC_DESCRIPTOR_VERSION.to_le_bytes());
        out[10..12].copy_from_slice(&self.dtype_code.to_le_bytes());
        out[12..16].copy_from_slice(&self.device_ordinal.to_le_bytes());
        out[16..20].copy_from_slice(&self.producer_pid.to_le_bytes());
        out[20..28].copy_from_slice(&self.byte_offset.to_le_bytes());
        out[28..36].copy_from_slice(&self.byte_len.to_le_bytes());
        out[36..100].copy_from_slice(&self.raw_handle);
        out[100..132].copy_from_slice(&self.tag);
        out
    }

    /// Deserializes and verifies an `IpcBufferHandle` from its 132-byte wire format.
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, CudaError> {
        if bytes.len() != IPC_DESCRIPTOR_ENCODED_LEN {
            return Err(CudaError::InvalidArg(format!(
                "IpcBufferHandle encoded length {} != expected {IPC_DESCRIPTOR_ENCODED_LEN}",
                bytes.len()
            )));
        }
        if bytes[0..8] != IPC_DESCRIPTOR_MAGIC {
            return Err(CudaError::InvalidArg(
                "IpcBufferHandle magic header mismatch".into(),
            ));
        }
        let version = u16::from_le_bytes([bytes[8], bytes[9]]);
        if version != IPC_DESCRIPTOR_VERSION {
            return Err(CudaError::InvalidArg(format!(
                "unsupported IpcBufferHandle version {version} (expected {IPC_DESCRIPTOR_VERSION})"
            )));
        }
        let dtype_code = u16::from_le_bytes([bytes[10], bytes[11]]);
        let device_ordinal = i32::from_le_bytes([bytes[12], bytes[13], bytes[14], bytes[15]]);
        let producer_pid = u32::from_le_bytes([bytes[16], bytes[17], bytes[18], bytes[19]]);
        let byte_offset = u64::from_le_bytes(bytes[20..28].try_into().expect("8-byte slice"));
        let byte_len = u64::from_le_bytes(bytes[28..36].try_into().expect("8-byte slice"));
        let mut raw_handle = [0u8; CUDA_IPC_HANDLE_SIZE];
        raw_handle.copy_from_slice(&bytes[36..100]);
        let mut tag = [0u8; 32];
        tag.copy_from_slice(&bytes[100..132]);

        let handle = Self {
            raw_handle,
            device_ordinal,
            byte_offset,
            byte_len,
            dtype_code,
            producer_pid,
            tag,
        };
        handle.verify()?;
        Ok(handle)
    }

    /// Serializes this descriptor to compact JSON with hex-encoded handle and BLAKE3 tag.
    pub fn to_json(&self) -> String {
        format!(
            "{{\"version\":{},\"device_ordinal\":{},\"byte_offset\":{},\"byte_len\":{},\"dtype_code\":{},\"producer_pid\":{},\"raw_handle_hex\":\"{}\",\"blake3_tag_hex\":\"{}\"}}",
            IPC_DESCRIPTOR_VERSION,
            self.device_ordinal,
            self.byte_offset,
            self.byte_len,
            self.dtype_code,
            self.producer_pid,
            encode_hex(&self.raw_handle),
            encode_hex(&self.tag),
        )
    }
}

fn encode_hex(bytes: &[u8]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut out = String::with_capacity(bytes.len() * 2);
    for &b in bytes {
        out.push(HEX[(b >> 4) as usize] as char);
        out.push(HEX[(b & 0x0F) as usize] as char);
    }
    out
}

// ---------------------------------------------------------------------------
// Self-contained spec-exact BLAKE3-256 (zero external crate dependencies)
// ---------------------------------------------------------------------------

const B3_IV: [u32; 8] = [
    0x6A09_E667,
    0xBB67_AE85,
    0x3C6E_F372,
    0xA54F_F53A,
    0x510E_527F,
    0x9B05_688C,
    0x1F83_D9AB,
    0x5BE0_CD19,
];

const B3_MSG_PERM: [usize; 16] = [2, 6, 3, 10, 7, 0, 4, 13, 1, 11, 12, 5, 9, 14, 15, 8];
const B3_BLOCK_LEN: usize = 64;
const B3_CHUNK_LEN: usize = 1024;
const B3_CHUNK_START: u32 = 1 << 0;
const B3_CHUNK_END: u32 = 1 << 1;
const B3_PARENT: u32 = 1 << 2;
const B3_ROOT: u32 = 1 << 3;

#[inline]
fn b3_g(state: &mut [u32; 16], a: usize, b: usize, c: usize, d: usize, mx: u32, my: u32) {
    state[a] = state[a].wrapping_add(state[b]).wrapping_add(mx);
    state[d] = (state[d] ^ state[a]).rotate_right(16);
    state[c] = state[c].wrapping_add(state[d]);
    state[b] = (state[b] ^ state[c]).rotate_right(12);
    state[a] = state[a].wrapping_add(state[b]).wrapping_add(my);
    state[d] = (state[d] ^ state[a]).rotate_right(8);
    state[c] = state[c].wrapping_add(state[d]);
    state[b] = (state[b] ^ state[c]).rotate_right(7);
}

#[inline]
fn b3_round(state: &mut [u32; 16], m: &[u32; 16]) {
    b3_g(state, 0, 4, 8, 12, m[0], m[1]);
    b3_g(state, 1, 5, 9, 13, m[2], m[3]);
    b3_g(state, 2, 6, 10, 14, m[4], m[5]);
    b3_g(state, 3, 7, 11, 15, m[6], m[7]);
    b3_g(state, 0, 5, 10, 15, m[8], m[9]);
    b3_g(state, 1, 6, 11, 12, m[10], m[11]);
    b3_g(state, 2, 7, 8, 13, m[12], m[13]);
    b3_g(state, 3, 4, 9, 14, m[14], m[15]);
}

#[inline]
fn b3_permute(m: &mut [u32; 16]) {
    let mut permuted = [0u32; 16];
    for i in 0..16 {
        permuted[i] = m[B3_MSG_PERM[i]];
    }
    *m = permuted;
}

fn b3_compress(
    cv: &[u32; 8],
    block_words: &[u32; 16],
    counter: u64,
    block_len: u32,
    flags: u32,
) -> [u32; 16] {
    let mut state = [
        cv[0],
        cv[1],
        cv[2],
        cv[3],
        cv[4],
        cv[5],
        cv[6],
        cv[7],
        B3_IV[0],
        B3_IV[1],
        B3_IV[2],
        B3_IV[3],
        counter as u32,
        (counter >> 32) as u32,
        block_len,
        flags,
    ];
    let mut m = *block_words;
    b3_round(&mut state, &m);
    b3_permute(&mut m);
    b3_round(&mut state, &m);
    b3_permute(&mut m);
    b3_round(&mut state, &m);
    b3_permute(&mut m);
    b3_round(&mut state, &m);
    b3_permute(&mut m);
    b3_round(&mut state, &m);
    b3_permute(&mut m);
    b3_round(&mut state, &m);
    b3_permute(&mut m);
    b3_round(&mut state, &m);
    for i in 0..8 {
        state[i] ^= state[i + 8];
        state[i + 8] ^= cv[i];
    }
    state
}

#[inline]
fn b3_first_8(words: [u32; 16]) -> [u32; 8] {
    [
        words[0], words[1], words[2], words[3], words[4], words[5], words[6], words[7],
    ]
}

fn b3_words_from_le_bytes(block: &[u8]) -> [u32; 16] {
    let mut padded = [0u8; B3_BLOCK_LEN];
    padded[..block.len()].copy_from_slice(block);
    let mut words = [0u32; 16];
    for (dst, chunk) in words.iter_mut().zip(padded.chunks_exact(4)) {
        *dst = u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
    }
    words
}

struct B3Output {
    input_cv: [u32; 8],
    block_words: [u32; 16],
    counter: u64,
    block_len: u32,
    flags: u32,
}

impl B3Output {
    fn chaining_value(&self) -> [u32; 8] {
        b3_first_8(b3_compress(
            &self.input_cv,
            &self.block_words,
            self.counter,
            self.block_len,
            self.flags,
        ))
    }

    fn root_hash_32(&self) -> [u8; 32] {
        let out = b3_compress(
            &self.input_cv,
            &self.block_words,
            0,
            self.block_len,
            self.flags | B3_ROOT,
        );
        let mut bytes = [0u8; 32];
        for (dst, word) in bytes.chunks_exact_mut(4).zip(out[..8].iter()) {
            dst.copy_from_slice(&word.to_le_bytes());
        }
        bytes
    }
}

fn b3_chunk_output(chunk: &[u8], chunk_counter: u64) -> B3Output {
    let mut cv = B3_IV;
    if chunk.len() <= B3_BLOCK_LEN {
        return B3Output {
            input_cv: cv,
            block_words: b3_words_from_le_bytes(chunk),
            counter: chunk_counter,
            block_len: chunk.len() as u32,
            flags: B3_CHUNK_START | B3_CHUNK_END,
        };
    }

    let mut offset = 0usize;
    let mut block_idx = 0usize;
    while chunk.len() - offset > B3_BLOCK_LEN {
        let words = b3_words_from_le_bytes(&chunk[offset..offset + B3_BLOCK_LEN]);
        let flags = if block_idx == 0 { B3_CHUNK_START } else { 0 };
        cv = b3_first_8(b3_compress(&cv, &words, chunk_counter, B3_BLOCK_LEN as u32, flags));
        offset += B3_BLOCK_LEN;
        block_idx += 1;
    }

    let rem = &chunk[offset..];
    B3Output {
        input_cv: cv,
        block_words: b3_words_from_le_bytes(rem),
        counter: chunk_counter,
        block_len: rem.len() as u32,
        flags: B3_CHUNK_END,
    }
}

fn b3_parent_output(left_cv: [u32; 8], right_cv: [u32; 8]) -> B3Output {
    let mut block_words = [0u32; 16];
    block_words[..8].copy_from_slice(&left_cv);
    block_words[8..].copy_from_slice(&right_cv);
    B3Output {
        input_cv: B3_IV,
        block_words,
        counter: 0,
        block_len: B3_BLOCK_LEN as u32,
        flags: B3_PARENT,
    }
}

/// Computes the exact 32-byte BLAKE3-256 digest of `input`.
fn blake3_hash_256(input: &[u8]) -> [u8; 32] {
    if input.len() <= B3_CHUNK_LEN {
        return b3_chunk_output(input, 0).root_hash_32();
    }

    let mut cv_stack: Vec<[u32; 8]> = Vec::with_capacity(54);
    let mut chunk_counter = 0u64;
    let mut offset = 0usize;

    while input.len() - offset > B3_CHUNK_LEN {
        let chunk = &input[offset..offset + B3_CHUNK_LEN];
        let mut new_cv = b3_chunk_output(chunk, chunk_counter).chaining_value();
        let mut total_chunks = chunk_counter + 1;
        while (total_chunks & 1) == 0 {
            let left = cv_stack.pop().expect("balanced BLAKE3 CV stack");
            new_cv = b3_parent_output(left, new_cv).chaining_value();
            total_chunks >>= 1;
        }
        cv_stack.push(new_cv);
        chunk_counter += 1;
        offset += B3_CHUNK_LEN;
    }

    let mut output = b3_chunk_output(&input[offset..], chunk_counter);
    while let Some(left) = cv_stack.pop() {
        let right = output.chaining_value();
        output = b3_parent_output(left, right);
    }
    output.root_hash_32()
}

// ---------------------------------------------------------------------------
// Comprehensive Unit Tests (zero-GPU clean via CPU fallback + BackendOverride)
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use epochfork_core::debug::{
        clear_failpoint, register_failpoint, set_global_debug_config, snapshot_events, DebugConfig,
        FailpointAction,
    };
    use std::sync::MutexGuard;

    static TEST_DEBUG_LOCK: Mutex<()> = Mutex::new(());

    /// RAII test fixture serializing global `DebugConfig` & failpoint mutations across parallel tests.
    struct DebugFixture {
        _lock: MutexGuard<'static, ()>,
        orig_cfg: DebugConfig,
        armed_failpoints: Vec<&'static str>,
    }

    impl DebugFixture {
        fn new_cpu_fallback() -> Self {
            let lock = TEST_DEBUG_LOCK.lock().unwrap_or_else(|e| e.into_inner());
            let orig_cfg = debug_config();
            let mut next = orig_cfg.clone();
            next.backend_override = BackendOverride::CpuFallback;
            set_global_debug_config(next);
            Self {
                _lock: lock,
                orig_cfg,
                armed_failpoints: Vec::new(),
            }
        }

        fn arm_failpoint(&mut self, name: &'static str, action: FailpointAction) {
            clear_failpoint(name);
            register_failpoint(name, action);
            self.armed_failpoints.push(name);
        }
    }

    impl Drop for DebugFixture {
        fn drop(&mut self) {
            for &fp in &self.armed_failpoints {
                clear_failpoint(fp);
            }
            set_global_debug_config(self.orig_cfg.clone());
        }
    }

    #[test]
    fn pool_config_validation_rejects_invalid_and_overflow() {
        assert!(PoolConfig::default().validate().is_ok());

        let zero_slab = PoolConfig {
            slab_bytes: 0,
            ..PoolConfig::default()
        };
        assert!(matches!(zero_slab.validate(), Err(CudaError::InvalidArg(_))));

        let zero_max = PoolConfig {
            max_slabs: 0,
            ..PoolConfig::default()
        };
        assert!(matches!(zero_max.validate(), Err(CudaError::InvalidArg(_))));

        let zero_ring = PoolConfig {
            ring_slots: 0,
            ..PoolConfig::default()
        };
        assert!(matches!(zero_ring.validate(), Err(CudaError::InvalidArg(_))));

        let huge_ring = PoolConfig {
            ring_slots: MAX_RING_SLOTS + 1,
            ..PoolConfig::default()
        };
        assert!(matches!(huge_ring.validate(), Err(CudaError::InvalidArg(_))));

        let overflow_cfg = PoolConfig {
            slab_bytes: MAX_SLAB_BYTES,
            max_slabs: usize::MAX,
            ring_slots: 3,
            allow_cpu_fallback: true,
        };
        assert!(matches!(
            overflow_cfg.validate(),
            Err(CudaError::InvalidArg(_))
        ));
    }

    #[test]
    fn pinned_slab_pool_reuse_zeroing_and_capacity_exhaustion() {
        let _fx = DebugFixture::new_cpu_fallback();
        let cfg = PoolConfig {
            slab_bytes: 4096,
            max_slabs: 2,
            ring_slots: 3,
            allow_cpu_fallback: true,
        };
        let pool = PinnedSlabPool::new_auto(None, cfg).unwrap();

        // First lease: cold miss.
        {
            let mut g1 = pool.acquire().unwrap();
            assert!(!g1.is_cuda_pinned());
            assert_eq!(g1.capacity(), 4096);
            assert_eq!(g1.used_len(), 0);
            assert!(g1.as_slice().iter().all(|&b| b == 0));

            g1.write_bytes(b"epochfork-v2-slab").unwrap();
            assert_eq!(g1.as_used_slice(), b"epochfork-v2-slab");

            let s = pool.stats();
            assert_eq!(s.alloc_misses, 1);
            assert_eq!(s.alloc_hits, 0);
            assert_eq!(s.current_in_use, 1);
            assert_eq!(s.peak_in_use, 1);
            assert_eq!(s.available_slabs, 0);
        }

        // After drop, slab returned to pool and zeroed.
        let after_drop = pool.stats();
        assert_eq!(after_drop.current_in_use, 0);
        assert_eq!(after_drop.available_slabs, 1);
        assert_eq!(after_drop.peak_in_use, 1);

        // Second lease: cache hit with zeroed buffer and reset cursor.
        let mut g2 = pool.acquire().unwrap();
        assert_eq!(g2.used_len(), 0);
        assert!(g2.as_slice().iter().all(|&b| b == 0));
        g2.as_mut_slice()[1024..2048].fill(0xCC);

        // Third concurrent lease: cold miss (#2), reaching max_slabs = 2.
        let g3 = pool.acquire().unwrap();
        let s2 = pool.stats();
        assert_eq!(s2.alloc_hits, 1);
        assert_eq!(s2.alloc_misses, 2);
        assert_eq!(s2.current_in_use, 2);
        assert_eq!(s2.peak_in_use, 2);

        // Fourth concurrent lease exceeds max_slabs -> rejected cleanly.
        assert!(matches!(pool.acquire(), Err(CudaError::InvalidArg(_))));

        drop(g2);
        drop(g3);

        // Re-acquiring after full-slice mutation must still see all-zero bytes.
        let g4 = pool.acquire().unwrap();
        assert!(g4.as_slice().iter().all(|&b| b == 0));
        assert_eq!(pool.stats().alloc_hits, 2);
    }

    #[test]
    fn pinned_slab_pool_denies_cpu_override_when_disallowed() {
        let _fx = DebugFixture::new_cpu_fallback();
        let disallowed = PoolConfig {
            slab_bytes: 1024,
            max_slabs: 2,
            ring_slots: 3,
            allow_cpu_fallback: false,
        };
        assert!(matches!(
            PinnedSlabPool::new_auto(None, disallowed.clone()),
            Err(CudaError::InvalidArg(_))
        ));
        assert!(matches!(
            DeviceRingPool::new_auto(None, disallowed),
            Err(CudaError::InvalidArg(_))
        ));
    }

    #[test]
    fn device_ring_pool_3slot_wrap_around_and_event_readiness() {
        let _fx = DebugFixture::new_cpu_fallback();
        let cfg = PoolConfig {
            slab_bytes: 2048,
            max_slabs: 4,
            ring_slots: 3,
            allow_cpu_fallback: true,
        };
        let ring = DeviceRingPool::new_auto(None, cfg).unwrap();

        // Round-robin wrap-around: 0 -> 1 -> 2 -> 0 -> 1.
        let mut seen = Vec::new();
        for step in 0..5u8 {
            let mut slot = ring.acquire_slot().unwrap();
            seen.push(slot.slot_index());
            assert_eq!(slot.len(), 2048);
            slot.backing_mut().as_cpu_slice_mut().unwrap()[0] = step;
            ring.release_slot(slot, None).unwrap();
        }
        assert_eq!(seen, vec![0, 1, 2, 0, 1]);
        assert_eq!(ring.stats().total_acquires, 5);
        assert_eq!(ring.stats().total_releases, 5);

        // Simultaneous checkout of all 3 slots -> 4th fails cleanly.
        let s0 = ring.acquire_slot().unwrap();
        let s1 = ring.acquire_slot().unwrap();
        let s2 = ring.acquire_slot().unwrap();
        assert_eq!(ring.stats().in_use, 3);
        assert!(matches!(ring.acquire_slot(), Err(CudaError::InvalidArg(_))));

        // Release s0 with an unready mock event, and release s1/s2 normally.
        let (ev, ready_flag) = SlotReadyEvent::mock(false);
        let s0_idx = s0.slot_index();
        ring.release_slot(s0, Some(ev)).unwrap();
        // Keep s1 & s2 checked out so only s0 is free (and blocked on mock event).
        assert!(ring.try_acquire_slot().unwrap().is_none());
        let wait_err = ring.acquire_slot().unwrap_err();
        assert!(matches!(
            wait_err,
            CudaError::Api {
                code: CUDA_ERROR_NOT_READY,
                ..
            }
        ));

        // Flip mock event to ready -> both acquire_slot and event_waits succeed!
        ready_flag.store(true, Ordering::Release);
        let reacquired = ring.acquire_slot().unwrap();
        assert_eq!(reacquired.slot_index(), s0_idx);
        assert_eq!(ring.stats().event_waits, 1);

        // Cross-pool release rejection.
        let other_ring = DeviceRingPool::new_cpu_fallback(PoolConfig {
            slab_bytes: 2048,
            max_slabs: 2,
            ring_slots: 2,
            allow_cpu_fallback: true,
        })
        .unwrap();
        assert!(matches!(
            other_ring.release_slot(reacquired, None),
            Err(CudaError::InvalidArg(_))
        ));

        // Dropping s1 & s2 without explicit release returns them automatically.
        drop(s1);
        drop(s2);
        assert_eq!(ring.stats().in_use, 0);
    }

    #[test]
    fn cuda_graph_guard_rejects_sync_ops_during_capture_and_allows_prewarmed_reuse() {
        let _fx = DebugFixture::new_cpu_fallback();
        let guard = CudaGraphGuard::new();
        assert!(!guard.is_capturing());
        assert!(guard.check_free_allowed("cuMemFree_v2").is_ok());

        let pool = PinnedSlabPool::new_cpu_fallback(PoolConfig {
            slab_bytes: 1024,
            max_slabs: 2,
            ring_slots: 3,
            allow_cpu_fallback: true,
        })
        .unwrap();
        assert_eq!(pool.prewarm(1).unwrap(), 1);

        {
            let scope = guard.begin_capture("train_step_graph").unwrap();
            assert_eq!(scope.label(), "train_step_graph");
            assert!(guard.is_capturing());
            assert_eq!(guard.capture_depth(), 1);

            // Direct synchronous cuMemFree must be rejected.
            assert!(matches!(
                guard.check_free_allowed("cuMemFree_v2"),
                Err(CudaError::InvalidArg(_))
            ));

            // First acquire hits the pre-warmed slab -> ALLOWED during graph capture!
            let hit = pool.acquire_with_guard(&guard).unwrap();
            assert_eq!(pool.stats().alloc_hits, 1);

            // Second acquire would require cold allocation -> REJECTED during graph capture!
            assert!(matches!(
                pool.acquire_with_guard(&guard),
                Err(CudaError::InvalidArg(_))
            ));
            assert_eq!(guard.rejected_count(), 2);

            drop(hit);
        }

        // Capture ended on scope drop -> synchronous operations allowed again.
        assert!(!guard.is_capturing());
        assert_eq!(guard.capture_epochs(), 1);
        assert!(guard.check_free_allowed("cuMemFree_v2").is_ok());
        let _g1 = pool.acquire_with_guard(&guard).unwrap();
        let _g2 = pool.acquire_with_guard(&guard).unwrap();

        // Also verify DeviceRingPool::acquire_slot_with_guard rejects event sync during capture
        // and succeeds outside capture.
        let ring = DeviceRingPool::new_cpu_fallback(PoolConfig {
            slab_bytes: 1024,
            max_slabs: 2,
            ring_slots: 1,
            allow_cpu_fallback: true,
        })
        .unwrap();
        let s = ring.acquire_slot().unwrap();
        let (ev, ready_flag) = SlotReadyEvent::mock(true);
        ring.release_slot(s, Some(ev)).unwrap();
        {
            let _scope = guard.begin_capture("ring_sync_check").unwrap();
            assert!(matches!(
                ring.acquire_slot_with_guard(&guard),
                Err(CudaError::InvalidArg(_))
            ));
        }
        ready_flag.store(true, Ordering::Release);
        let s_after = ring.acquire_slot_with_guard(&guard).unwrap();
        ring.release_slot(s_after, None).unwrap();

        // Confirm rejection events were recorded into the diagnostic ring.
        let events = snapshot_events();
        assert!(
            events
                .iter()
                .any(|e| e.subsystem == SUBSYSTEM && e.op == "graph.reject_sync_op" && !e.ok),
            "expected graph.reject_sync_op diagnostic event"
        );
    }

    #[test]
    fn failpoint_injection_blocks_pinned_and_ring_acquire() {
        let mut fx = DebugFixture::new_cpu_fallback();
        let cfg = PoolConfig {
            slab_bytes: 1024,
            max_slabs: 2,
            ring_slots: 3,
            allow_cpu_fallback: true,
        };
        let pinned = PinnedSlabPool::new_cpu_fallback(cfg.clone()).unwrap();
        let ring = DeviceRingPool::new_cpu_fallback(cfg).unwrap();

        fx.arm_failpoint(
            "cuda_pool.pinned.acquire",
            FailpointAction::CountDown(1, Box::new(FailpointAction::Error("pinned_oom".into()))),
        );
        // Hit 0 passes countdown, hit 1 triggers deterministic error.
        let _ok_slab = pinned.acquire().unwrap();
        let err = pinned.acquire().unwrap_err();
        assert!(err.to_string().contains("pinned_oom"), "got: {err}");

        fx.arm_failpoint(
            "cuda_pool.ring.acquire",
            FailpointAction::Error("ring_fault".into()),
        );
        let ring_err = ring.acquire_slot().unwrap_err();
        assert!(ring_err.to_string().contains("ring_fault"), "got: {ring_err}");
    }

    #[test]
    fn borrowed_cuda_stream_is_non_owning_and_copy() {
        let def = BorrowedCudaStream::default_stream();
        assert!(def.is_default_stream());
        assert_eq!(def.as_usize(), 0);

        // SAFETY: Test never dereferences the synthetic address; verifies non-owning handle plumbing.
        let synthetic = unsafe { BorrowedCudaStream::from_usize(0x1234_5678) };
        let copy = synthetic;
        assert!(!copy.is_default_stream());
        assert_eq!(copy.as_usize(), 0x1234_5678);
        assert_eq!(copy.raw(), 0x1234_5678 as CuStream);
    }

    #[test]
    fn ipc_buffer_handle_blake3_vectors_roundtrip_and_tamper_detection() {
        // Official BLAKE3-256 test vector for empty input "".
        assert_eq!(
            encode_hex(&blake3_hash_256(b"")),
            "af1349b9f5f9a1a6a0404dea36dcc9499bcb25c9adc112b7cc9a93cae41f3262"
        );
        // Multi-chunk determinism check (> 1024 bytes).
        let big = vec![0x5Au8; 2500];
        let h1 = blake3_hash_256(&big);
        let h2 = blake3_hash_256(&big);
        assert_eq!(h1, h2);
        let mut big_flipped = big.clone();
        big_flipped[1500] ^= 1;
        assert_ne!(h1, blake3_hash_256(&big_flipped));

        // Round-trip serialization of IpcBufferHandle.
        let mut raw_ipc = [0u8; CUDA_IPC_HANDLE_SIZE];
        for (i, b) in raw_ipc.iter_mut().enumerate() {
            *b = (i as u8).wrapping_mul(7).wrapping_add(3);
        }
        let handle = IpcBufferHandle::new(raw_ipc, 0, 4096, 1_048_576, 1, 4242).unwrap();
        handle.verify().unwrap();

        let wire = handle.to_bytes();
        assert_eq!(wire.len(), IPC_DESCRIPTOR_ENCODED_LEN);
        let decoded = IpcBufferHandle::from_bytes(&wire).unwrap();
        assert_eq!(decoded, handle);

        let json = handle.to_json();
        assert!(json.contains("\"device_ordinal\":0"));
        assert!(json.contains("\"byte_len\":1048576"));
        assert!(json.contains(&encode_hex(&handle.tag)));

        // Flipping ANY single byte in metadata, handle, or tag must fail verification!
        for byte_idx in [0usize, 8, 10, 12, 16, 20, 28, 36, 67, 99, 100, 131] {
            let mut tampered = wire;
            tampered[byte_idx] ^= 0x01;
            assert!(
                IpcBufferHandle::from_bytes(&tampered).is_err(),
                "tampered byte at index {byte_idx} must be rejected"
            );
        }

        // Invalid fields rejected on construction.
        assert!(matches!(
            IpcBufferHandle::new(raw_ipc, -1, 0, 64, 0, 1),
            Err(CudaError::InvalidArg(_))
        ));
        assert!(matches!(
            IpcBufferHandle::new(raw_ipc, 0, 0, 0, 0, 1),
            Err(CudaError::ZeroSize)
        ));
        assert!(matches!(
            IpcBufferHandle::new(raw_ipc, 0, u64::MAX - 8, 16, 0, 1),
            Err(CudaError::InvalidArg(_))
        ));
    }
}
