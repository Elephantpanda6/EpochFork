//! Sub-second 2-stage async GPU -> Pinned Host shadow snapshot & O(1)-restore
//! ordered-float ZigZag delta checkpointer with atomic manifest commits.

use crate::manifest::{BranchHead, CheckpointManifest, TensorChunkMeta, TensorCodec, TensorDtype};
use crossbeam_channel::{bounded, Sender};
use epochfork_core::{
    atomic_replace, atomic_write_bytes, crc32c, delta_decode_bf16, delta_decode_fp32,
    delta_encode_bf16, delta_encode_fp32, unique_temp_path, validate_path_component, FileLock,
    KernelError, PathSafetyError, StreamCursor,
};
use epochfork_cuda::{CudaContextHandle, CudaError};
use std::collections::{HashMap, HashSet};
use std::fs::{self, File, OpenOptions};
use std::io::{BufWriter, Cursor, Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::thread::{self, JoinHandle};
use std::time::Instant;
use thiserror::Error;

const MAX_MANIFEST_BYTES: u64 = 64 * 1024 * 1024;
const MAX_ANCESTRY_DEPTH: usize = 64;

fn decode_cbor_exact<T: serde::de::DeserializeOwned>(bytes: &[u8]) -> Result<T, CkptError> {
    let mut cur = Cursor::new(bytes);
    let val: T = ciborium::from_reader(&mut cur).map_err(|e| CkptError::Cbor(e.to_string()))?;
    if cur.position() as usize != bytes.len() {
        return Err(CkptError::Cbor(format!(
            "trailing bytes after CBOR payload ({} of {} consumed)",
            cur.position(),
            bytes.len()
        )));
    }
    Ok(val)
}

static REWRITE_SEQ: AtomicU64 = AtomicU64::new(1);

struct TempFileGuard {
    path: PathBuf,
    armed: bool,
}

impl TempFileGuard {
    fn new(path: PathBuf) -> Self {
        Self { path, armed: true }
    }

    fn disarm(&mut self) {
        self.armed = false;
    }
}

impl Drop for TempFileGuard {
    fn drop(&mut self) {
        if self.armed {
            let _ = fs::remove_file(&self.path);
        }
    }
}

struct StreamSyncGuard<'a> {
    stream: &'a epochfork_cuda::CudaStream,
    armed: bool,
}

impl<'a> StreamSyncGuard<'a> {
    fn new(stream: &'a epochfork_cuda::CudaStream) -> Self {
        Self {
            stream,
            armed: true,
        }
    }

    fn disarm(&mut self) {
        self.armed = false;
    }
}

impl Drop for StreamSyncGuard<'_> {
    fn drop(&mut self) {
        if self.armed {
            let _ = self.stream.synchronize();
        }
    }
}

#[derive(Debug, Error)]
pub enum CkptError {
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),
    #[error("CUDA error: {0}")]
    Cuda(#[from] CudaError),
    #[error("kernel error: {0}")]
    Kernel(#[from] KernelError),
    #[error("CBOR codec error: {0}")]
    Cbor(String),
    #[error("Zstd codec error: {0}")]
    Zstd(String),
    #[error("checkpoint step {step} not found on branch '{branch}'")]
    NotFound { branch: String, step: u64 },
    #[error("CRC32C mismatch for tensor '{name}': expected {expected:#010x}, got {actual:#010x}")]
    ChecksumMismatch {
        name: String,
        expected: u32,
        actual: u32,
    },
    #[error("BLAKE3 integrity mismatch after restoring tensor '{name}'")]
    IntegrityMismatch { name: String },
    #[error("background checkpoint writer failed: {0}")]
    BackgroundFailure(String),
    #[error("invalid tensor descriptor for '{0}': {1}")]
    InvalidTensor(String, String),
    #[error("unsafe path: {0}")]
    PathSafety(#[from] PathSafetyError),
}

#[derive(Debug, Clone)]
pub struct CkptConfig {
    pub root_dir: PathBuf,
    pub run_id: String,
    pub branch: String,
    /// Write a full Base checkpoint every `base_interval` saves (O(1) restore depth = max 1 delta!).
    pub base_interval: usize,
    /// Zstd compression level (1-6 recommended; default 3).
    pub zstd_level: i32,
    /// Max pinned host staging buffer size per tile in MiB (bounds laptop RAM).
    pub pinned_tile_mb: usize,
    /// Number of queued snapshots allowed before backpressuring the training loop.
    pub max_in_flight: usize,
}

impl CkptConfig {
    pub fn new(root_dir: impl AsRef<Path>, run_id: impl Into<String>, branch: impl Into<String>) -> Self {
        Self {
            root_dir: root_dir.as_ref().to_path_buf(),
            run_id: run_id.into(),
            branch: branch.into(),
            base_interval: 5,
            zstd_level: 3,
            pinned_tile_mb: 128,
            max_in_flight: 2,
        }
    }

    pub fn branch_dir(&self) -> PathBuf {
        branch_dir(&self.root_dir, &self.run_id, &self.branch)
    }
}

pub fn run_dir(root: &Path, run_id: &str) -> PathBuf {
    root.join(run_id)
}

pub fn branch_dir(root: &Path, run_id: &str, branch: &str) -> PathBuf {
    root.join(run_id).join("branches").join(branch)
}

pub fn manifest_path(bdir: &Path, step: u64) -> PathBuf {
    bdir.join("steps").join(format!("step_{step:08}.manifest.cbor"))
}

pub fn data_filename(step: u64) -> String {
    format!("step_{step:08}.epckpt")
}

/// Opaque, private-field descriptor for a caller-owned raw CUDA device pointer.
///
/// Construct exclusively via [`TensorSource::from_raw_cuda_ptr`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RawCudaPtr {
    device_ordinal: i32,
    ptr: u64,
    byte_len: usize,
}

impl RawCudaPtr {
    pub fn device_ordinal(&self) -> i32 {
        self.device_ordinal
    }

    pub fn ptr(&self) -> u64 {
        self.ptr
    }

    pub fn byte_len(&self) -> usize {
        self.byte_len
    }
}

pub enum TensorSource {
    Host(Vec<u8>),
    CudaPtr(RawCudaPtr),
}

impl TensorSource {
    /// Wraps a raw CUDA device pointer (e.g. from a PyTorch tensor's `data_ptr()`).
    ///
    /// # Safety
    /// Caller must guarantee that `ptr` is a valid CUDA device pointer on `device_ordinal`
    /// covering at least `byte_len` readable bytes that remain alive and unmodified until
    /// `AsyncCheckpointer::save_async` completes its Stage 1 D2H snapshot.
    pub unsafe fn from_raw_cuda_ptr(device_ordinal: i32, ptr: u64, byte_len: usize) -> Self {
        Self::CudaPtr(RawCudaPtr {
            device_ordinal,
            ptr,
            byte_len,
        })
    }
}

pub struct TensorInput {
    pub name: String,
    pub shape: Vec<usize>,
    pub dtype: TensorDtype,
    pub source: TensorSource,
}

#[derive(Debug, Clone)]
pub struct RestoredTensor {
    pub name: String,
    pub shape: Vec<usize>,
    pub dtype: TensorDtype,
    pub bytes: Vec<u8>,
}

#[derive(Debug, Clone)]
pub struct RestoredCheckpoint {
    pub manifest: CheckpointManifest,
    pub rng_blob: Option<Vec<u8>>,
    pub tensors: Vec<RestoredTensor>,
}

struct CapturedTensor {
    name: String,
    shape: Vec<usize>,
    dtype: TensorDtype,
    raw_bytes: Vec<u8>,
}

struct SnapshotJob {
    step: u64,
    cursor: Option<StreamCursor>,
    metadata_json: String,
    rng_blob: Option<Vec<u8>>,
    tensors: Vec<CapturedTensor>,
    stall_us: u64,
    force_base: bool,
}

enum WorkerMsg {
    Save(SnapshotJob),
    Flush(crossbeam_channel::Sender<Result<Option<CheckpointManifest>, CkptError>>),
    Shutdown,
}

fn bytes_to_u16_vec(bytes: &[u8]) -> Vec<u16> {
    bytes
        .chunks_exact(2)
        .map(|c| u16::from_le_bytes([c[0], c[1]]))
        .collect()
}

fn bytes_to_u32_vec(bytes: &[u8]) -> Vec<u32> {
    bytes
        .chunks_exact(4)
        .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}

fn u16_vec_to_bytes(v: &[u16]) -> Vec<u8> {
    let mut out = Vec::with_capacity(v.len() * 2);
    for &x in v {
        out.extend_from_slice(&x.to_le_bytes());
    }
    out
}

fn u32_vec_to_bytes(v: &[u32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(v.len() * 4);
    for &x in v {
        out.extend_from_slice(&x.to_le_bytes());
    }
    out
}

fn encode_tensor_payload(
    dtype: TensorDtype,
    cur_raw: &[u8],
    base_raw: Option<&[u8]>,
    zstd_level: i32,
) -> Result<(TensorCodec, Vec<u8>), CkptError> {
    match dtype {
        TensorDtype::Bf16 => {
            let cur = bytes_to_u16_vec(cur_raw);
            let mut planes = vec![0u8; cur_raw.len()];
            let codec = if let Some(b_raw) = base_raw {
                if b_raw.len() == cur_raw.len() {
                    let base = bytes_to_u16_vec(b_raw);
                    delta_encode_bf16(&cur, &base, &mut planes)?;
                    TensorCodec::OrderedFloatDeltaZstd
                } else {
                    let zeros = vec![0u16; cur.len()];
                    delta_encode_bf16(&cur, &zeros, &mut planes)?;
                    TensorCodec::OrderedFloatZeroBaseZstd
                }
            } else {
                let zeros = vec![0u16; cur.len()];
                delta_encode_bf16(&cur, &zeros, &mut planes)?;
                TensorCodec::OrderedFloatZeroBaseZstd
            };
            let compressed = zstd::bulk::compress(&planes, zstd_level)
                .map_err(|e| CkptError::Zstd(e.to_string()))?;
            Ok((codec, compressed))
        }
        TensorDtype::Fp32 => {
            let cur = bytes_to_u32_vec(cur_raw);
            let mut planes = vec![0u8; cur_raw.len()];
            let codec = if let Some(b_raw) = base_raw {
                if b_raw.len() == cur_raw.len() {
                    let base = bytes_to_u32_vec(b_raw);
                    delta_encode_fp32(&cur, &base, &mut planes)?;
                    TensorCodec::OrderedFloatDeltaZstd
                } else {
                    let zeros = vec![0u32; cur.len()];
                    delta_encode_fp32(&cur, &zeros, &mut planes)?;
                    TensorCodec::OrderedFloatZeroBaseZstd
                }
            } else {
                let zeros = vec![0u32; cur.len()];
                delta_encode_fp32(&cur, &zeros, &mut planes)?;
                TensorCodec::OrderedFloatZeroBaseZstd
            };
            let compressed = zstd::bulk::compress(&planes, zstd_level)
                .map_err(|e| CkptError::Zstd(e.to_string()))?;
            Ok((codec, compressed))
        }
        _ => {
            let compressed = zstd::bulk::compress(cur_raw, zstd_level)
                .map_err(|e| CkptError::Zstd(e.to_string()))?;
            Ok((TensorCodec::ZstdRaw, compressed))
        }
    }
}

fn decode_tensor_payload(
    meta: &TensorChunkMeta,
    compressed: &[u8],
    base_raw: Option<&[u8]>,
) -> Result<Vec<u8>, CkptError> {
    let expected_bytes = meta
        .shape
        .iter()
        .try_fold(1usize, |acc, &d| acc.checked_mul(d))
        .and_then(|n| n.checked_mul(meta.dtype.elem_bytes()))
        .ok_or_else(|| {
            CkptError::InvalidTensor(meta.name.clone(), "shape * elem_bytes overflow".into())
        })?;
    if meta.raw_len != expected_bytes as u64 {
        return Err(CkptError::InvalidTensor(
            meta.name.clone(),
            format!(
                "raw_len ({}) != shape/dtype byte size ({expected_bytes})",
                meta.raw_len
            ),
        ));
    }

    let actual_crc = crc32c(0, compressed);
    if actual_crc != meta.crc32c {
        return Err(CkptError::ChecksumMismatch {
            name: meta.name.clone(),
            expected: meta.crc32c,
            actual: actual_crc,
        });
    }

    let max_read = (expected_bytes as u64).checked_add(1).ok_or_else(|| {
        CkptError::InvalidTensor(meta.name.clone(), "expected_bytes + 1 overflow".into())
    })?;
    let decoder =
        zstd::stream::Decoder::new(compressed).map_err(|e| CkptError::Zstd(e.to_string()))?;
    let mut decompressed = Vec::new();
    decoder
        .take(max_read)
        .read_to_end(&mut decompressed)
        .map_err(|e| CkptError::Zstd(e.to_string()))?;
    if decompressed.len() != expected_bytes {
        return Err(CkptError::Zstd(format!(
            "decompressed size mismatch for '{}': expected {expected_bytes} bytes, got {}",
            meta.name,
            decompressed.len()
        )));
    }

    let raw = match (meta.dtype, meta.codec) {
        (TensorDtype::Bf16, TensorCodec::OrderedFloatZeroBaseZstd) => {
            if expected_bytes % 2 != 0 {
                return Err(CkptError::InvalidTensor(
                    meta.name.clone(),
                    format!("BF16 byte length {expected_bytes} is not divisible by 2"),
                ));
            }
            let n = expected_bytes / 2;
            let zeros = vec![0u16; n];
            let mut out = vec![0u16; n];
            delta_decode_bf16(&decompressed, &zeros, &mut out)?;
            u16_vec_to_bytes(&out)
        }
        (TensorDtype::Bf16, TensorCodec::OrderedFloatDeltaZstd) => {
            let b_raw = base_raw.ok_or_else(|| {
                CkptError::InvalidTensor(
                    meta.name.clone(),
                    "missing base tensor for delta decode".into(),
                )
            })?;
            if b_raw.len() != expected_bytes || expected_bytes % 2 != 0 {
                return Err(CkptError::InvalidTensor(
                    meta.name.clone(),
                    format!(
                        "base tensor length ({}) incompatible with BF16 target ({expected_bytes})",
                        b_raw.len()
                    ),
                ));
            }
            let base = bytes_to_u16_vec(b_raw);
            let mut out = vec![0u16; base.len()];
            delta_decode_bf16(&decompressed, &base, &mut out)?;
            u16_vec_to_bytes(&out)
        }
        (TensorDtype::Fp32, TensorCodec::OrderedFloatZeroBaseZstd) => {
            if expected_bytes % 4 != 0 {
                return Err(CkptError::InvalidTensor(
                    meta.name.clone(),
                    format!("FP32 byte length {expected_bytes} is not divisible by 4"),
                ));
            }
            let n = expected_bytes / 4;
            let zeros = vec![0u32; n];
            let mut out = vec![0u32; n];
            delta_decode_fp32(&decompressed, &zeros, &mut out)?;
            u32_vec_to_bytes(&out)
        }
        (TensorDtype::Fp32, TensorCodec::OrderedFloatDeltaZstd) => {
            let b_raw = base_raw.ok_or_else(|| {
                CkptError::InvalidTensor(
                    meta.name.clone(),
                    "missing base tensor for delta decode".into(),
                )
            })?;
            if b_raw.len() != expected_bytes || expected_bytes % 4 != 0 {
                return Err(CkptError::InvalidTensor(
                    meta.name.clone(),
                    format!(
                        "base tensor length ({}) incompatible with FP32 target ({expected_bytes})",
                        b_raw.len()
                    ),
                ));
            }
            let base = bytes_to_u32_vec(b_raw);
            let mut out = vec![0u32; base.len()];
            delta_decode_fp32(&decompressed, &base, &mut out)?;
            u32_vec_to_bytes(&out)
        }
        (_, TensorCodec::ZstdRaw) => decompressed,
        _ => {
            return Err(CkptError::InvalidTensor(
                meta.name.clone(),
                format!(
                    "unsupported dtype/codec pair {:?}/{:?}",
                    meta.dtype, meta.codec
                ),
            ))
        }
    };

    let digest = *blake3::hash(&raw).as_bytes();
    if digest != meta.raw_blake3 {
        return Err(CkptError::IntegrityMismatch {
            name: meta.name.clone(),
        });
    }
    Ok(raw)
}

fn atomic_write_cbor<T: serde::Serialize>(path: &Path, value: &T) -> Result<(), CkptError> {
    let mut bytes = Vec::new();
    ciborium::into_writer(value, &mut bytes).map_err(|e| CkptError::Cbor(e.to_string()))?;
    atomic_write_bytes(path, &bytes)?;
    Ok(())
}

/// Asynchronous 2-stage checkpoint manager for a single `(run_id, branch)`.
pub struct AsyncCheckpointer {
    cfg: CkptConfig,
    tx: Sender<WorkerMsg>,
    worker: Option<JoinHandle<()>>,
    last_err: Arc<Mutex<Option<String>>>,
    last_manifest: Arc<Mutex<Option<CheckpointManifest>>>,
    cuda_ctxs: HashMap<i32, (Arc<CudaContextHandle>, epochfork_cuda::CudaStream)>,
    _writer_lock: FileLock,
}

impl AsyncCheckpointer {
    pub fn open(cfg: CkptConfig) -> Result<Self, CkptError> {
        validate_path_component("run_id", &cfg.run_id)?;
        validate_path_component("branch", &cfg.branch)?;

        let bdir = cfg.branch_dir();
        fs::create_dir_all(bdir.join("steps").join("manifests"))?;
        let writer_lock = FileLock::acquire_exclusive(&bdir.join(".writer.lock"))?;

        let (tx, rx) = bounded::<WorkerMsg>(cfg.max_in_flight.max(1) + 2);
        let last_err = Arc::new(Mutex::new(None));
        let last_manifest = Arc::new(Mutex::new(None));

        let err_bg = Arc::clone(&last_err);
        let man_bg = Arc::clone(&last_manifest);
        let cfg_bg = cfg.clone();

        let worker = thread::Builder::new()
            .name(format!("epochfork-ckpt-{}", cfg.branch))
            .spawn(move || {
                let mut saves_since_base: usize = 0;
                let mut active_base_step: Option<u64> = None;
                let mut active_base_manifest_blake3: Option<[u8; 32]> = None;
                let mut active_base_data_file: Option<String> = None;
                let mut base_cache: HashMap<String, Vec<u8>> = HashMap::new();

                while let Ok(msg) = rx.recv() {
                    match msg {
                        WorkerMsg::Save(job) => {
                            if err_bg.lock().unwrap_or_else(|e| e.into_inner()).is_some() {
                                continue;
                            }
                            let is_base = job.force_base
                                || active_base_step.is_none()
                                || active_base_step == Some(job.step)
                                || saves_since_base >= cfg_bg.base_interval.max(1);

                            match write_job_atomic(
                                &cfg_bg,
                                &job,
                                is_base,
                                active_base_step.unwrap_or(job.step),
                                active_base_manifest_blake3,
                                active_base_data_file.as_deref(),
                                &base_cache,
                            ) {
                                Ok(manifest) => {
                                    if is_base {
                                        active_base_step = Some(job.step);
                                        active_base_manifest_blake3 = manifest.manifest_blake3;
                                        active_base_data_file = Some(manifest.data_file.clone());
                                        saves_since_base = 1;
                                        base_cache.clear();
                                        for t in job.tensors {
                                            base_cache.insert(t.name, t.raw_bytes);
                                        }
                                    } else {
                                        saves_since_base += 1;
                                    }
                                    *man_bg.lock().unwrap_or_else(|e| e.into_inner()) =
                                        Some(manifest);
                                }
                                Err(e) => {
                                    *err_bg.lock().unwrap_or_else(|e| e.into_inner()) =
                                        Some(e.to_string());
                                }
                            }
                        }
                        WorkerMsg::Flush(reply) => {
                            let err = err_bg.lock().unwrap_or_else(|e| e.into_inner()).clone();
                            let res = if let Some(e) = err {
                                Err(CkptError::BackgroundFailure(e))
                            } else {
                                Ok(man_bg.lock().unwrap_or_else(|e| e.into_inner()).clone())
                            };
                            let _ = reply.send(res);
                        }
                        WorkerMsg::Shutdown => break,
                    }
                }
            })?;

        Ok(Self {
            cfg,
            tx,
            worker: Some(worker),
            last_err,
            last_manifest,
            cuda_ctxs: HashMap::new(),
            _writer_lock: writer_lock,
        })
    }

    /// Clears a latched background worker error after the caller has inspected and repaired the
    /// underlying storage issue (e.g., freed disk space or repaired `HEAD.cbor`).
    pub fn reset_error(&mut self) {
        *self.last_err.lock().unwrap_or_else(|e| e.into_inner()) = None;
    }

    /// Stage 1 (on training thread): captures GPU tensors via non-blocking pinned D2H DMA
    /// and dispatches Stage 2 compression + atomic disk commit to the background worker.
    /// Returns measured GPU stall time in microseconds.
    pub fn save_async(
        &mut self,
        step: u64,
        tensors: Vec<TensorInput>,
        cursor: Option<StreamCursor>,
        rng_blob: Option<Vec<u8>>,
        metadata_json: String,
        force_base: bool,
    ) -> Result<u64, CkptError> {
        self.save_async_with_streams(
            step,
            tensors,
            cursor,
            rng_blob,
            metadata_json,
            force_base,
            &[],
        )
    }

    /// Stage 1 with explicit `(device_ordinal, raw_cuda_stream_ptr)` pairs to wait on GPU-side
    /// via `cuStreamWaitEvent` before D2H DMA (eliminating inter-stream races without host sync).
    #[allow(clippy::too_many_arguments)]
    pub fn save_async_with_streams(
        &mut self,
        step: u64,
        tensors: Vec<TensorInput>,
        cursor: Option<StreamCursor>,
        rng_blob: Option<Vec<u8>>,
        metadata_json: String,
        force_base: bool,
        wait_cuda_streams: &[(i32, u64)],
    ) -> Result<u64, CkptError> {
        // Surface any prior background failure early (fail closed)
        if let Some(err) = self
            .last_err
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clone()
        {
            return Err(CkptError::BackgroundFailure(err));
        }

        // Reject duplicate tensor names up front (BUG-18)
        {
            let mut seen_names = HashSet::with_capacity(tensors.len());
            for t in &tensors {
                if !seen_names.insert(t.name.as_str()) {
                    return Err(CkptError::InvalidTensor(
                        t.name.clone(),
                        "duplicate tensor name in checkpoint save".into(),
                    ));
                }
            }
        }

        // Issue GPU-side cuStreamWaitEvent for any caller-specified compute/NCCL streams (BUG-04).
        for &(dev_ord, raw_stream_u64) in wait_cuda_streams {
            if !self.cuda_ctxs.contains_key(&dev_ord) {
                let ctx = CudaContextHandle::retain_primary(dev_ord)?;
                let stream = ctx.create_stream()?;
                self.cuda_ctxs.insert(dev_ord, (ctx, stream));
            }
            let (ctx, copy_stream) = self.cuda_ctxs.get(&dev_ord).unwrap();
            let raw_stream = raw_stream_u64 as epochfork_cuda::CuStream;
            // SAFETY: Caller supplies valid active CUDA stream handle (or 0 for default stream).
            let ev = unsafe { ctx.record_event_on_raw_stream(raw_stream)? };
            copy_stream.wait_event(&ev)?;
        }

        let t0 = Instant::now();
        let tile_bytes = self
            .cfg
            .pinned_tile_mb
            .max(4)
            .checked_mul(1024 * 1024)
            .ok_or_else(|| {
                CkptError::InvalidTensor("__config__".into(), "pinned_tile_mb overflow".into())
            })?;
        let mut captured = Vec::with_capacity(tensors.len());

        for t in tensors {
            let expected_bytes = t
                .shape
                .iter()
                .try_fold(1usize, |acc, &d| acc.checked_mul(d))
                .and_then(|n| n.checked_mul(t.dtype.elem_bytes()))
                .ok_or_else(|| CkptError::InvalidTensor(t.name.clone(), "shape overflow".into()))?;

            let raw_bytes = match t.source {
                TensorSource::Host(bytes) => {
                    if bytes.len() != expected_bytes {
                        return Err(CkptError::InvalidTensor(
                            t.name,
                            format!("host len {} != expected {}", bytes.len(), expected_bytes),
                        ));
                    }
                    bytes
                }
                TensorSource::CudaPtr(raw) => {
                    let device_ordinal = raw.device_ordinal;
                    let ptr = raw.ptr;
                    let byte_len = raw.byte_len;
                    if byte_len != expected_bytes {
                        return Err(CkptError::InvalidTensor(
                            t.name,
                            format!("cuda len {byte_len} != expected {expected_bytes}"),
                        ));
                    }
                    if byte_len == 0 {
                        Vec::new()
                    } else {
                        let byte_len_u64 = u64::try_from(byte_len).map_err(|_| {
                            CkptError::InvalidTensor(
                                t.name.clone(),
                                "cuda byte_len overflows u64".into(),
                            )
                        })?;
                        if ptr == 0 {
                            return Err(CkptError::InvalidTensor(
                                t.name,
                                "null CUDA device pointer for non-empty tensor".into(),
                            ));
                        }
                        if ptr.checked_add(byte_len_u64).is_none() {
                            return Err(CkptError::InvalidTensor(
                                t.name,
                                "CUDA device pointer + byte_len overflows u64".into(),
                            ));
                        }
                        if !self.cuda_ctxs.contains_key(&device_ordinal) {
                            let ctx = CudaContextHandle::retain_primary(device_ordinal)?;
                            let stream = ctx.create_stream()?;
                            self.cuda_ctxs.insert(device_ordinal, (ctx, stream));
                        }
                        let (ctx, stream) = self.cuda_ctxs.get(&device_ordinal).unwrap();

                        let mut out = vec![0u8; byte_len];
                        let mut off = 0usize;
                        while off < byte_len {
                            let chunk = (byte_len - off).min(tile_bytes);
                            let chunk_ptr = ptr.checked_add(off as u64).ok_or_else(|| {
                                CkptError::InvalidTensor(
                                    t.name.clone(),
                                    "CUDA device pointer offset overflow".into(),
                                )
                            })?;
                            let mut pinned = ctx.alloc_pinned(chunk)?;
                            // SAFETY: Caller upheld `from_raw_cuda_ptr` safety contract, `ptr != 0`
                            // and `ptr + byte_len` does not overflow, and `sync_guard` ensures
                            // `stream.synchronize()` runs BEFORE `pinned` drops on any early error.
                            unsafe {
                                stream.copy_raw_dtoh_async(&mut pinned, chunk_ptr, chunk)?;
                            }
                            let mut sync_guard = StreamSyncGuard::new(stream);
                            let ev = stream.record_event()?;
                            ev.synchronize()?;
                            sync_guard.disarm();
                            out[off..off + chunk].copy_from_slice(&pinned.as_slice()[..chunk]);
                            off += chunk;
                        }
                        out
                    }
                }
            };

            captured.push(CapturedTensor {
                name: t.name,
                shape: t.shape,
                dtype: t.dtype,
                raw_bytes,
            });
        }

        let stall_us = t0.elapsed().as_micros() as u64;
        let job = SnapshotJob {
            step,
            cursor,
            metadata_json,
            rng_blob,
            tensors: captured,
            stall_us,
            force_base,
        };
        self.tx
            .send(WorkerMsg::Save(job))
            .map_err(|_| CkptError::BackgroundFailure("writer channel closed".into()))?;
        Ok(stall_us)
    }

    /// Blocks until all queued async checkpoints have been atomically committed to disk.
    pub fn flush(&self) -> Result<Option<CheckpointManifest>, CkptError> {
        let (rtx, rrx) = bounded(1);
        self.tx
            .send(WorkerMsg::Flush(rtx))
            .map_err(|_| CkptError::BackgroundFailure("writer channel closed".into()))?;
        rrx.recv()
            .map_err(|_| CkptError::BackgroundFailure("writer thread panicked".into()))?
    }

    pub fn last_committed(&self) -> Option<CheckpointManifest> {
        self.last_manifest.lock().unwrap().clone()
    }
}

impl Drop for AsyncCheckpointer {
    fn drop(&mut self) {
        let _ = self.flush();
        let _ = self.tx.send(WorkerMsg::Shutdown);
        if let Some(h) = self.worker.take() {
            let _ = h.join();
        }
    }
}

fn write_job_atomic(
    cfg: &CkptConfig,
    job: &SnapshotJob,
    is_base: bool,
    base_step: u64,
    base_manifest_blake3: Option<[u8; 32]>,
    base_data_file: Option<&str>,
    base_cache: &HashMap<String, Vec<u8>>,
) -> Result<CheckpointManifest, CkptError> {
    let bdir = cfg.branch_dir();
    let steps_dir = bdir.join("steps");
    let manifests_dir = steps_dir.join("manifests");
    fs::create_dir_all(&manifests_dir)?;

    // Validate & read existing HEAD.cbor BEFORE publishing any step data/manifest so a corrupt
    // HEAD.cbor fails closed without leaving a half-committed step on disk (BUG-08).
    let head_path = bdir.join("HEAD.cbor");
    let (parent_branch, forked_from_step, prev_latest) = match fs::read(&head_path) {
        Ok(b) => {
            let h: BranchHead = decode_cbor_exact(&b)?;
            (h.parent_branch, h.forked_from_step, h.latest_step)
        }
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => (None, None, 0),
        Err(e) => return Err(CkptError::Io(e)),
    };

    let data_name = {
        let primary = data_filename(job.step);
        if !steps_dir.join(&primary).exists() {
            primary
        } else {
            loop {
                let seq = REWRITE_SEQ.fetch_add(1, Ordering::Relaxed);
                let cand = format!("step_{:08}_r{seq}.epckpt", job.step);
                if !steps_dir.join(&cand).exists() {
                    break cand;
                }
            }
        }
    };
    validate_path_component("data_file", &data_name)?;
    let data_final = steps_dir.join(&data_name);
    let data_tmp = unique_temp_path(&data_final, "ckpt");
    let mut tmp_guard = TempFileGuard::new(data_tmp.clone());

    let file = OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(&data_tmp)?;
    let mut writer = BufWriter::new(file);
    let mut offset = 0u64;
    let mut total_raw = 0u64;
    let mut total_comp = 0u64;
    let mut tensor_metas = Vec::with_capacity(job.tensors.len());

    for t in &job.tensors {
        let raw_blake3 = *blake3::hash(&t.raw_bytes).as_bytes();
        let base_slice = if is_base {
            None
        } else {
            base_cache.get(&t.name).map(|v| v.as_slice())
        };
        let (codec, compressed) =
            encode_tensor_payload(t.dtype, &t.raw_bytes, base_slice, cfg.zstd_level)?;
        let crc = crc32c(0, &compressed);
        writer.write_all(&compressed)?;

        let meta = TensorChunkMeta {
            name: t.name.clone(),
            shape: t.shape.clone(),
            dtype: t.dtype,
            codec,
            offset,
            compressed_len: compressed.len() as u64,
            raw_len: t.raw_bytes.len() as u64,
            crc32c: crc,
            raw_blake3,
        };
        offset += compressed.len() as u64;
        total_raw += t.raw_bytes.len() as u64;
        total_comp += compressed.len() as u64;
        tensor_metas.push(meta);
    }

    let rng_chunk = if let Some(ref rng) = job.rng_blob {
        let raw_blake3 = *blake3::hash(rng).as_bytes();
        let compressed = zstd::bulk::compress(rng, cfg.zstd_level)
            .map_err(|e| CkptError::Zstd(e.to_string()))?;
        let crc = crc32c(0, &compressed);
        writer.write_all(&compressed)?;
        let meta = TensorChunkMeta {
            name: "__rng_state__".to_string(),
            shape: vec![rng.len()],
            dtype: TensorDtype::U8,
            codec: TensorCodec::ZstdRaw,
            offset,
            compressed_len: compressed.len() as u64,
            raw_len: rng.len() as u64,
            crc32c: crc,
            raw_blake3,
        };
        total_raw += rng.len() as u64;
        total_comp += compressed.len() as u64;
        Some(meta)
    } else {
        None
    };

    writer.flush()?;
    let inner_file = writer
        .into_inner()
        .map_err(|e| CkptError::Io(e.into_error()))?;
    inner_file.sync_all()?;
    drop(inner_file);

    atomic_replace(&data_tmp, &data_final)?;
    tmp_guard.disarm();

    let mut manifest = CheckpointManifest {
        version: 2,
        run_id: cfg.run_id.clone(),
        branch: cfg.branch.clone(),
        step: job.step,
        is_base,
        base_branch: cfg.branch.clone(),
        base_step: if is_base { job.step } else { base_step },
        cursor: job.cursor.clone(),
        metadata_json: job.metadata_json.clone(),
        rng_chunk,
        tensors: tensor_metas,
        total_raw_bytes: total_raw,
        total_compressed_bytes: total_comp,
        stall_us: job.stall_us,
        data_file: data_name,
        manifest_blake3: None,
        base_data_file: if is_base {
            None
        } else {
            base_data_file.map(str::to_string)
        },
        base_manifest_blake3: if is_base { None } else { base_manifest_blake3 },
    };
    let mhash = manifest
        .compute_manifest_blake3()
        .map_err(CkptError::Cbor)?;
    manifest.manifest_blake3 = Some(mhash);

    // Persist an immutable content-addressed copy so re-saving a base step NEVER breaks
    // existing delta checkpoints anchored to the previous base (BUG-01).
    let immutable_mpath = manifests_dir.join(format!("{}.manifest.cbor", hex::encode(mhash)));
    if !immutable_mpath.exists() {
        atomic_write_cbor(&immutable_mpath, &manifest)?;
    }

    atomic_write_cbor(&manifest_path(&bdir, job.step), &manifest)?;

    let head = BranchHead {
        run_id: cfg.run_id.clone(),
        branch: cfg.branch.clone(),
        latest_step: prev_latest.max(job.step),
        parent_branch,
        forked_from_step,
    };
    atomic_write_cbor(&head_path, &head)?;

    Ok(manifest)
}

fn validate_loaded_manifest(
    manifest: &CheckpointManifest,
    expected_run_id: &str,
    expected_branch: &str,
    expected_step: u64,
) -> Result<(), CkptError> {
    if manifest.version != 1 && manifest.version != 2 {
        return Err(CkptError::InvalidTensor(
            format!("{expected_branch}:{expected_step}"),
            format!("unsupported manifest version {}", manifest.version),
        ));
    }
    if manifest.run_id != expected_run_id
        || manifest.branch != expected_branch
        || manifest.step != expected_step
    {
        return Err(CkptError::IntegrityMismatch {
            name: format!(
                "manifest identity ({}/{}/{}) != requested ({expected_run_id}/{expected_branch}/{expected_step})",
                manifest.run_id, manifest.branch, manifest.step
            ),
        });
    }
    validate_path_component("data_file", &manifest.data_file)?;
    if !manifest.is_base || !manifest.base_branch.is_empty() {
        validate_path_component("base_branch", &manifest.base_branch)?;
    }
    if let Some(ref bdf) = manifest.base_data_file {
        validate_path_component("base_data_file", bdf)?;
    }
    if let Some(expected_hash) = manifest.manifest_blake3 {
        let actual_hash = manifest
            .compute_manifest_blake3()
            .map_err(CkptError::Cbor)?;
        if actual_hash != expected_hash {
            return Err(CkptError::IntegrityMismatch {
                name: format!("manifest_blake3 ({expected_branch}:{expected_step})"),
            });
        }
    }
    Ok(())
}

fn read_manifest_file(
    mpath: &Path,
    run_id: &str,
    branch: &str,
    step: u64,
) -> Result<CheckpointManifest, CkptError> {
    let meta = fs::metadata(mpath)?;
    if meta.len() > MAX_MANIFEST_BYTES {
        return Err(CkptError::IntegrityMismatch {
            name: format!(
                "manifest file size ({} bytes) exceeds limit ({MAX_MANIFEST_BYTES})",
                meta.len()
            ),
        });
    }
    let bytes = fs::read(mpath)?;
    let manifest: CheckpointManifest = decode_cbor_exact(&bytes)?;
    validate_loaded_manifest(&manifest, run_id, branch, step)?;
    Ok(manifest)
}

pub fn load_manifest(
    root: &Path,
    run_id: &str,
    branch: &str,
    step: u64,
) -> Result<CheckpointManifest, CkptError> {
    validate_path_component("run_id", run_id)?;
    validate_path_component("branch", branch)?;

    let bdir = branch_dir(root, run_id, branch);
    let mpath = manifest_path(&bdir, step);
    if !mpath.exists() {
        return Err(CkptError::NotFound {
            branch: branch.to_string(),
            step,
        });
    }
    read_manifest_file(&mpath, run_id, branch, step)
}

fn read_branch_parent(
    root: &Path,
    run_id: &str,
    branch: &str,
) -> Result<Option<(String, u64)>, CkptError> {
    let head_path = branch_dir(root, run_id, branch).join("HEAD.cbor");
    match fs::read(&head_path) {
        Ok(b) => {
            let h: BranchHead = decode_cbor_exact(&b)?;
            if let (Some(pb), Some(fs_step)) = (h.parent_branch, h.forked_from_step) {
                validate_path_component("parent_branch", &pb)?;
                return Ok(Some((pb, fs_step)));
            }
            Ok(None)
        }
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(None),
        Err(e) => Err(CkptError::Io(e)),
    }
}

/// Resolves `(actual_owner_branch, CheckpointManifest)` for `(branch, step)`, walking parent
/// fork ancestry (`HEAD.cbor`) if `step` was inherited from an ancestor branch (BUG-18).
pub fn load_manifest_with_ancestry(
    root: &Path,
    run_id: &str,
    branch: &str,
    step: u64,
) -> Result<(String, CheckpointManifest), CkptError> {
    validate_path_component("run_id", run_id)?;
    validate_path_component("branch", branch)?;

    let mut cur = branch.to_string();
    let mut visited = HashSet::new();
    let mut max_step: Option<u64> = None;

    for _ in 0..MAX_ANCESTRY_DEPTH {
        if !visited.insert(cur.clone()) {
            break;
        }
        if max_step.map_or(true, |cap| step <= cap) {
            let bdir = branch_dir(root, run_id, &cur);
            let mpath = manifest_path(&bdir, step);
            if mpath.exists() {
                let m = read_manifest_file(&mpath, run_id, &cur, step)?;
                return Ok((cur, m));
            }
        }
        match read_branch_parent(root, run_id, &cur)? {
            Some((pb, fork_step)) => {
                max_step = Some(match max_step {
                    Some(prev) => prev.min(fork_step),
                    None => fork_step,
                });
                cur = pb;
            }
            None => break,
        }
    }

    Err(CkptError::NotFound {
        branch: branch.to_string(),
        step,
    })
}

pub fn list_committed_steps(root: &Path, run_id: &str, branch: &str) -> Result<Vec<u64>, CkptError> {
    validate_path_component("run_id", run_id)?;
    validate_path_component("branch", branch)?;

    let steps_dir = branch_dir(root, run_id, branch).join("steps");
    if !steps_dir.exists() {
        return Ok(Vec::new());
    }
    let mut steps = Vec::new();
    for entry in fs::read_dir(&steps_dir)? {
        let entry = entry?;
        if !entry.file_type()?.is_file() {
            continue;
        }
        let fname = entry.file_name().to_string_lossy().to_string();
        if let Some(rest) = fname
            .strip_prefix("step_")
            .and_then(|s| s.strip_suffix(".manifest.cbor"))
        {
            if let Ok(step) = rest.parse::<u64>() {
                if fname == format!("step_{step:08}.manifest.cbor") {
                    steps.push(step);
                }
            }
        }
    }
    steps.sort_unstable();
    steps.dedup();
    Ok(steps)
}

/// Lists all committed steps visible on `branch`, including inherited steps `<= forked_from_step`
/// from ancestor branches.
pub fn list_committed_steps_with_ancestry(
    root: &Path,
    run_id: &str,
    branch: &str,
) -> Result<Vec<u64>, CkptError> {
    validate_path_component("run_id", run_id)?;
    validate_path_component("branch", branch)?;

    let mut all = Vec::new();
    let mut cur = branch.to_string();
    let mut visited = HashSet::new();
    let mut max_step: Option<u64> = None;

    for _ in 0..MAX_ANCESTRY_DEPTH {
        if !visited.insert(cur.clone()) {
            break;
        }
        let steps = list_committed_steps(root, run_id, &cur)?;
        for s in steps {
            if max_step.map_or(true, |cap| s <= cap) {
                all.push(s);
            }
        }
        match read_branch_parent(root, run_id, &cur)? {
            Some((pb, fork_step)) => {
                max_step = Some(match max_step {
                    Some(prev) => prev.min(fork_step),
                    None => fork_step,
                });
                cur = pb;
            }
            None => break,
        }
    }
    all.sort_unstable();
    all.dedup();
    Ok(all)
}

fn read_chunk_bytes(
    file: &mut File,
    file_len: u64,
    meta: &TensorChunkMeta,
) -> Result<Vec<u8>, CkptError> {
    let end = meta.offset.checked_add(meta.compressed_len).ok_or_else(|| {
        CkptError::InvalidTensor(
            meta.name.clone(),
            format!(
                "chunk range overflow (offset={}, compressed_len={})",
                meta.offset, meta.compressed_len
            ),
        )
    })?;
    if end > file_len {
        return Err(CkptError::InvalidTensor(
            meta.name.clone(),
            format!(
                "chunk range [{}..{}) exceeds data file length {}",
                meta.offset, end, file_len
            ),
        ));
    }
    let comp_len = usize::try_from(meta.compressed_len).map_err(|_| {
        CkptError::InvalidTensor(
            meta.name.clone(),
            format!("compressed_len {} overflows usize", meta.compressed_len),
        )
    })?;
    let mut comp = vec![0u8; comp_len];
    file.seek(SeekFrom::Start(meta.offset))?;
    file.read_exact(&mut comp)?;
    Ok(comp)
}

fn restore_from_manifest(
    root: &Path,
    run_id: &str,
    owner_branch: &str,
    manifest: CheckpointManifest,
    allow_delta: bool,
) -> Result<RestoredCheckpoint, CkptError> {
    if !manifest.is_base && !allow_delta {
        return Err(CkptError::InvalidTensor(
            format!("{owner_branch}:{}", manifest.step),
            "referenced base checkpoint is itself a delta (chained deltas / cycles are forbidden)"
                .into(),
        ));
    }

    let base_map: HashMap<String, Vec<u8>> = if !manifest.is_base {
        if manifest.base_branch == owner_branch && manifest.base_step == manifest.step {
            return Err(CkptError::InvalidTensor(
                format!("{owner_branch}:{}", manifest.step),
                "self-referential delta checkpoint (base_branch/base_step equals self)".into(),
            ));
        }
        // Prefer immutable content-addressed base manifest (immune to base step re-saves, BUG-01).
        let base_ckpt = if let Some(base_hash) = manifest.base_manifest_blake3 {
            let imm_path = branch_dir(root, run_id, &manifest.base_branch)
                .join("steps")
                .join("manifests")
                .join(format!("{}.manifest.cbor", hex::encode(base_hash)));
            if imm_path.exists() {
                let bm =
                    read_manifest_file(&imm_path, run_id, &manifest.base_branch, manifest.base_step)?;
                restore_from_manifest(root, run_id, &manifest.base_branch, bm, false)?
            } else {
                restore_checkpoint_inner(
                    root,
                    run_id,
                    &manifest.base_branch,
                    manifest.base_step,
                    false,
                )?
            }
        } else {
            restore_checkpoint_inner(
                root,
                run_id,
                &manifest.base_branch,
                manifest.base_step,
                false,
            )?
        };
        base_ckpt
            .tensors
            .into_iter()
            .map(|t| (t.name, t.bytes))
            .collect()
    } else {
        HashMap::new()
    };

    let data_path = branch_dir(root, run_id, owner_branch)
        .join("steps")
        .join(&manifest.data_file);
    let mut file = File::open(&data_path)?;
    let file_len = file.metadata()?.len();

    let mut restored_tensors = Vec::with_capacity(manifest.tensors.len());
    for meta in &manifest.tensors {
        let comp = read_chunk_bytes(&mut file, file_len, meta)?;
        let base_slice = base_map.get(&meta.name).map(|v| v.as_slice());
        let raw = decode_tensor_payload(meta, &comp, base_slice)?;
        restored_tensors.push(RestoredTensor {
            name: meta.name.clone(),
            shape: meta.shape.clone(),
            dtype: meta.dtype,
            bytes: raw,
        });
    }

    let rng_blob = if let Some(ref rmeta) = manifest.rng_chunk {
        let comp = read_chunk_bytes(&mut file, file_len, rmeta)?;
        Some(decode_tensor_payload(rmeta, &comp, None)?)
    } else {
        None
    };

    Ok(RestoredCheckpoint {
        manifest,
        rng_blob,
        tensors: restored_tensors,
    })
}

fn restore_checkpoint_inner(
    root: &Path,
    run_id: &str,
    branch: &str,
    step: u64,
    allow_delta: bool,
) -> Result<RestoredCheckpoint, CkptError> {
    validate_path_component("run_id", run_id)?;
    validate_path_component("branch", branch)?;

    let (owner_branch, manifest) = load_manifest_with_ancestry(root, run_id, branch, step)?;
    restore_from_manifest(root, run_id, &owner_branch, manifest, allow_delta)
}

/// Restores any committed checkpoint in O(1) hops (at most 1 Base + 1 Delta),
/// verifying CRC32C and exact BLAKE3 digests on every restored tensor.
pub fn restore_checkpoint(
    root: &Path,
    run_id: &str,
    branch: &str,
    step: u64,
) -> Result<RestoredCheckpoint, CkptError> {
    restore_checkpoint_inner(root, run_id, branch, step, true)
}

pub fn verify_checkpoint(
    root: &Path,
    run_id: &str,
    branch: &str,
    step: u64,
) -> Result<CheckpointManifest, CkptError> {
    validate_path_component("run_id", run_id)?;
    validate_path_component("branch", branch)?;
    let restored = restore_checkpoint(root, run_id, branch, step)?;
    Ok(restored.manifest)
}
