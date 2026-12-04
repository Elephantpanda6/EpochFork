//! Sub-second 2-stage async GPU -> Pinned Host shadow snapshot & O(1)-restore
//! ordered-float ZigZag delta checkpointer with atomic manifest commits.

use crate::manifest::{BranchHead, CheckpointManifest, TensorChunkMeta, TensorCodec, TensorDtype};
use crossbeam_channel::{bounded, Sender};
use epochfork_core::{
    crc32c, delta_decode_bf16, delta_decode_fp32, delta_encode_bf16, delta_encode_fp32,
    KernelError, StreamCursor,
};
use epochfork_cuda::{CudaContextHandle, CudaError};
use std::collections::HashMap;
use std::fs::{self, File};
use std::io::{BufWriter, Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::thread::{self, JoinHandle};
use std::time::Instant;
use thiserror::Error;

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

pub enum TensorSource {
    Host(Vec<u8>),
    CudaPtr {
        device_ordinal: i32,
        ptr: u64,
        byte_len: usize,
    },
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
    let actual_crc = crc32c(0, compressed);
    if actual_crc != meta.crc32c {
        return Err(CkptError::ChecksumMismatch {
            name: meta.name.clone(),
            expected: meta.crc32c,
            actual: actual_crc,
        });
    }
    let decompressed = zstd::bulk::decompress(compressed, meta.raw_len as usize)
        .map_err(|e| CkptError::Zstd(e.to_string()))?;

    let raw = match (meta.dtype, meta.codec) {
        (TensorDtype::Bf16, TensorCodec::OrderedFloatZeroBaseZstd) => {
            let n = meta.raw_len as usize / 2;
            let zeros = vec![0u16; n];
            let mut out = vec![0u16; n];
            delta_decode_bf16(&decompressed, &zeros, &mut out)?;
            u16_vec_to_bytes(&out)
        }
        (TensorDtype::Bf16, TensorCodec::OrderedFloatDeltaZstd) => {
            let b_raw = base_raw.ok_or_else(|| {
                CkptError::InvalidTensor(meta.name.clone(), "missing base tensor for delta decode".into())
            })?;
            let base = bytes_to_u16_vec(b_raw);
            let mut out = vec![0u16; base.len()];
            delta_decode_bf16(&decompressed, &base, &mut out)?;
            u16_vec_to_bytes(&out)
        }
        (TensorDtype::Fp32, TensorCodec::OrderedFloatZeroBaseZstd) => {
            let n = meta.raw_len as usize / 4;
            let zeros = vec![0u32; n];
            let mut out = vec![0u32; n];
            delta_decode_fp32(&decompressed, &zeros, &mut out)?;
            u32_vec_to_bytes(&out)
        }
        (TensorDtype::Fp32, TensorCodec::OrderedFloatDeltaZstd) => {
            let b_raw = base_raw.ok_or_else(|| {
                CkptError::InvalidTensor(meta.name.clone(), "missing base tensor for delta decode".into())
            })?;
            let base = bytes_to_u32_vec(b_raw);
            let mut out = vec![0u32; base.len()];
            delta_decode_fp32(&decompressed, &base, &mut out)?;
            u32_vec_to_bytes(&out)
        }
        (_, TensorCodec::ZstdRaw) => decompressed,
        _ => {
            return Err(CkptError::InvalidTensor(
                meta.name.clone(),
                format!("unsupported dtype/codec pair {:?}/{:?}", meta.dtype, meta.codec),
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
    let tmp = path.with_extension("cbor.tmp");
    {
        let mut f = File::create(&tmp)?;
        f.write_all(&bytes)?;
        f.sync_all()?;
    }
    // On Windows, `fs::rename` replaces existing destination via `MoveFileExW(MOVEFILE_REPLACE_EXISTING)`
    // on modern Rust std, with explicit remove+rename fallback if needed.
    if let Err(_) = fs::rename(&tmp, path) {
        if path.exists() {
            let _ = fs::remove_file(path);
        }
        fs::rename(&tmp, path)?;
    }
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
}

impl AsyncCheckpointer {
    pub fn open(cfg: CkptConfig) -> Result<Self, CkptError> {
        let bdir = cfg.branch_dir();
        fs::create_dir_all(bdir.join("steps"))?;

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
                let mut base_cache: HashMap<String, Vec<u8>> = HashMap::new();

                while let Ok(msg) = rx.recv() {
                    match msg {
                        WorkerMsg::Save(job) => {
                            let is_base = job.force_base
                                || active_base_step.is_none()
                                || saves_since_base >= cfg_bg.base_interval.max(1);

                            match write_job_atomic(
                                &cfg_bg,
                                &job,
                                is_base,
                                active_base_step.unwrap_or(job.step),
                                &base_cache,
                            ) {
                                Ok(manifest) => {
                                    if is_base {
                                        active_base_step = Some(job.step);
                                        saves_since_base = 1;
                                        base_cache.clear();
                                        for t in job.tensors {
                                            base_cache.insert(t.name, t.raw_bytes);
                                        }
                                    } else {
                                        saves_since_base += 1;
                                    }
                                    *man_bg.lock().unwrap() = Some(manifest);
                                }
                                Err(e) => {
                                    *err_bg.lock().unwrap() = Some(e.to_string());
                                }
                            }
                        }
                        WorkerMsg::Flush(reply) => {
                            let err = err_bg.lock().unwrap().clone();
                            let res = if let Some(e) = err {
                                Err(CkptError::BackgroundFailure(e))
                            } else {
                                Ok(man_bg.lock().unwrap().clone())
                            };
                            let _ = reply.send(res);
                        }
                        WorkerMsg::Shutdown => break,
                    }
                }
            })
            .expect("failed to spawn epochfork-ckpt writer thread");

        Ok(Self {
            cfg,
            tx,
            worker: Some(worker),
            last_err,
            last_manifest,
            cuda_ctxs: HashMap::new(),
        })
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
        // Surface any prior background failure early (fail closed)
        if let Some(err) = self.last_err.lock().unwrap().clone() {
            return Err(CkptError::BackgroundFailure(err));
        }

        let t0 = Instant::now();
        let tile_bytes = self.cfg.pinned_tile_mb.max(4) * 1024 * 1024;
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
                TensorSource::CudaPtr {
                    device_ordinal,
                    ptr,
                    byte_len,
                } => {
                    if byte_len != expected_bytes {
                        return Err(CkptError::InvalidTensor(
                            t.name,
                            format!("cuda len {byte_len} != expected {expected_bytes}"),
                        ));
                    }
                    if !self.cuda_ctxs.contains_key(&device_ordinal) {
                        let ctx = CudaContextHandle::retain_primary(device_ordinal)?;
                        let stream = ctx.create_stream()?;
                        self.cuda_ctxs.insert(device_ordinal, (ctx, stream));
                    }
                    let (ctx, stream) = self.cuda_ctxs.get(&device_ordinal).unwrap();

                    if byte_len == 0 {
                        Vec::new()
                    } else {
                        let mut out = vec![0u8; byte_len];
                        let mut off = 0usize;
                        while off < byte_len {
                            let chunk = (byte_len - off).min(tile_bytes);
                            let mut pinned = ctx.alloc_pinned(chunk)?;
                            // SAFETY: Caller supplies valid PyTorch GPU pointer for `byte_len` bytes.
                            unsafe {
                                stream.copy_raw_dtoh_async(
                                    &mut pinned,
                                    ptr + off as u64,
                                    chunk,
                                )?;
                            }
                            let ev = stream.record_event()?;
                            ev.synchronize()?;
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
    base_cache: &HashMap<String, Vec<u8>>,
) -> Result<CheckpointManifest, CkptError> {
    let bdir = cfg.branch_dir();
    let steps_dir = bdir.join("steps");
    fs::create_dir_all(&steps_dir)?;

    let data_name = data_filename(job.step);
    let data_final = steps_dir.join(&data_name);
    let data_tmp = steps_dir.join(format!("{data_name}.tmp"));

    let file = File::create(&data_tmp)?;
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
    let inner_file = writer.into_inner().map_err(|e| CkptError::Io(e.into_error()))?;
    inner_file.sync_all()?;
    drop(inner_file);

    if let Err(_) = fs::rename(&data_tmp, &data_final) {
        if data_final.exists() {
            let _ = fs::remove_file(&data_final);
        }
        fs::rename(&data_tmp, &data_final)?;
    }

    let manifest = CheckpointManifest {
        version: 1,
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
    };

    atomic_write_cbor(&manifest_path(&bdir, job.step), &manifest)?;

    // Update branch HEAD atomically (preserving fork ancestry if already set)
    let head_path = bdir.join("HEAD.cbor");
    let (parent_branch, forked_from_step) = if head_path.exists() {
        fs::read(&head_path)
            .ok()
            .and_then(|b| ciborium::from_reader::<BranchHead, _>(&b[..]).ok())
            .map(|h| (h.parent_branch, h.forked_from_step))
            .unwrap_or((None, None))
    } else {
        (None, None)
    };
    let head = BranchHead {
        run_id: cfg.run_id.clone(),
        branch: cfg.branch.clone(),
        latest_step: job.step,
        parent_branch,
        forked_from_step,
    };
    atomic_write_cbor(&head_path, &head)?;

    Ok(manifest)
}

pub fn load_manifest(
    root: &Path,
    run_id: &str,
    branch: &str,
    step: u64,
) -> Result<CheckpointManifest, CkptError> {
    let bdir = branch_dir(root, run_id, branch);
    let mpath = manifest_path(&bdir, step);
    if !mpath.exists() {
        return Err(CkptError::NotFound {
            branch: branch.to_string(),
            step,
        });
    }
    let bytes = fs::read(&mpath)?;
    ciborium::from_reader(&bytes[..]).map_err(|e| CkptError::Cbor(e.to_string()))
}

pub fn list_committed_steps(root: &Path, run_id: &str, branch: &str) -> Result<Vec<u64>, CkptError> {
    let steps_dir = branch_dir(root, run_id, branch).join("steps");
    if !steps_dir.exists() {
        return Ok(Vec::new());
    }
    let mut steps = Vec::new();
    for entry in fs::read_dir(&steps_dir)? {
        let entry = entry?;
        let fname = entry.file_name().to_string_lossy().to_string();
        if let Some(rest) = fname
            .strip_prefix("step_")
            .and_then(|s| s.strip_suffix(".manifest.cbor"))
        {
            if let Ok(step) = rest.parse::<u64>() {
                steps.push(step);
            }
        }
    }
    steps.sort_unstable();
    Ok(steps)
}

/// Restores any committed checkpoint in O(1) hops (at most 1 Base + 1 Delta),
/// verifying CRC32C and exact BLAKE3 digests on every restored tensor.
pub fn restore_checkpoint(
    root: &Path,
    run_id: &str,
    branch: &str,
    step: u64,
) -> Result<RestoredCheckpoint, CkptError> {
    let manifest = load_manifest(root, run_id, branch, step)?;
    let base_map: HashMap<String, Vec<u8>> = if !manifest.is_base {
        let base_ckpt = restore_checkpoint(root, run_id, &manifest.base_branch, manifest.base_step)?;
        base_ckpt
            .tensors
            .into_iter()
            .map(|t| (t.name, t.bytes))
            .collect()
    } else {
        HashMap::new()
    };

    let data_path = branch_dir(root, run_id, branch)
        .join("steps")
        .join(&manifest.data_file);
    let mut file = File::open(&data_path)?;

    let mut restored_tensors = Vec::with_capacity(manifest.tensors.len());
    for meta in &manifest.tensors {
        let mut comp = vec![0u8; meta.compressed_len as usize];
        file.seek(SeekFrom::Start(meta.offset))?;
        file.read_exact(&mut comp)?;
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
        let mut comp = vec![0u8; rmeta.compressed_len as usize];
        file.seek(SeekFrom::Start(rmeta.offset))?;
        file.read_exact(&mut comp)?;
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

pub fn verify_checkpoint(
    root: &Path,
    run_id: &str,
    branch: &str,
    step: u64,
) -> Result<CheckpointManifest, CkptError> {
    let restored = restore_checkpoint(root, run_id, branch, step)?;
    Ok(restored.manifest)
}
