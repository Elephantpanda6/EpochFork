#![allow(clippy::manual_is_multiple_of, clippy::chunks_exact_to_as_chunks)]

mod dlpack;
mod v2;

use dlpack::PyDlpackBuffer;
use epochfork_ckpt::{
    list_committed_steps, load_manifest, restore_checkpoint, AsyncCheckpointer, CkptConfig,
    CkptError, RestoredCheckpoint, TensorDtype, TensorInput, TensorSource,
};
use epochfork_core::{
    cpu_features, crc32c, delta_decode_bf16, delta_decode_fp32, delta_encode_bf16,
    delta_encode_fp32, validate_path_component, StreamCursor,
};
use epochfork_cuda::{CudaContextHandle, CudaError, CudaStream, EpochForkGpuKernels};
use epochfork_lineage::{
    branch_run, export_blame_bundle, load_blame_bundle, load_branch_spec, read_wal, wal_path,
    BranchSpec, LineageWalWriter, SpikeWatchdog, StepLineageRecord, GENESIS_HASH,
};
use epochfork_net::{start_hub, HubClient, HubConfig, LocalLruCache, RunningHub};
use epochfork_pack::{DeviceMode, ElasticDataLoader, EndOfEpochPolicy, LoaderConfig, PackedBatch};
use epochfork_store::{DatasetStore, DocMeta, IngestOptions};
use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::ffi;
use pyo3::prelude::*;
use pyo3::types::{PyBytes, PyDict, PyList};
use std::collections::HashSet;
use std::path::Path;
use std::sync::{Arc, OnceLock};

fn shared_tokio_runtime() -> PyResult<&'static tokio::runtime::Runtime> {
    static RT: OnceLock<Result<tokio::runtime::Runtime, String>> = OnceLock::new();
    let res = RT.get_or_init(|| {
        tokio::runtime::Builder::new_multi_thread()
            .enable_all()
            .thread_name("epochfork-net")
            .build()
            .map_err(|e| e.to_string())
    });
    match res {
        Ok(rt) => Ok(rt),
        Err(msg) => Err(PyRuntimeError::new_err(format!(
            "failed to initialize shared tokio runtime: {msg}"
        ))),
    }
}

pub(crate) fn validate_component(label: &'static str, value: &str) -> PyResult<()> {
    validate_path_component(label, value)
        .map(|_| ())
        .map_err(|e| PyValueError::new_err(e.to_string()))
}

fn ckpt_err_to_py(e: CkptError) -> PyErr {
    match e {
        CkptError::PathSafety(_) | CkptError::InvalidTensor(_, _) => {
            PyValueError::new_err(e.to_string())
        }
        other => PyRuntimeError::new_err(other.to_string()),
    }
}

pub(crate) fn cuda_err_to_py(e: CudaError) -> PyErr {
    match e {
        CudaError::InvalidArg(_) | CudaError::InvalidDevice(_, _) | CudaError::ZeroSize => {
            PyValueError::new_err(e.to_string())
        }
        other => PyRuntimeError::new_err(other.to_string()),
    }
}

fn validate_gpu_ptr(name: &'static str, ptr: u64, align: u64) -> PyResult<()> {
    if ptr == 0 {
        return Err(PyValueError::new_err(format!(
            "{name} device pointer must be non-null"
        )));
    }
    if align > 1 && (ptr % align) != 0 {
        return Err(PyValueError::new_err(format!(
            "{name} device pointer {ptr:#x} is not {align}-byte aligned"
        )));
    }
    Ok(())
}

pub(crate) fn validate_gpu_ptr_range(
    ctx: &CudaContextHandle,
    name: &'static str,
    ptr: u64,
    align: u64,
    count: u64,
    elem_size: u64,
) -> PyResult<()> {
    if count == 0 {
        return Ok(());
    }
    validate_gpu_ptr(name, ptr, align)?;
    let byte_len_u64 = count.checked_mul(elem_size).ok_or_else(|| {
        PyValueError::new_err(format!("{name} byte size overflow (count={count}, elem={elem_size})"))
    })?;
    let byte_len = usize::try_from(byte_len_u64).map_err(|_| {
        PyValueError::new_err(format!("{name} byte size {byte_len_u64} exceeds usize::MAX"))
    })?;
    ctx.validate_device_ptr(ptr, byte_len)
        .map_err(|e| PyValueError::new_err(format!("{name}: {e}")))
}

/// Panic-safe RAII guard that releases the Python GIL in `Drop` hooks only if Python is
/// initialized and the current OS thread holds the GIL.
pub(crate) struct GilReleaseGuard {
    tstate: *mut ffi::PyThreadState,
}

impl GilReleaseGuard {
    pub(crate) fn acquire_if_held() -> Self {
        // SAFETY: Only invokes `PyEval_SaveThread` when the interpreter is initialized and
        // this thread holds the GIL.
        let tstate = unsafe {
            if ffi::Py_IsInitialized() != 0 && ffi::PyGILState_Check() != 0 {
                ffi::PyEval_SaveThread()
            } else {
                std::ptr::null_mut()
            }
        };
        Self { tstate }
    }
}

impl Drop for GilReleaseGuard {
    fn drop(&mut self) {
        if !self.tstate.is_null() {
            // SAFETY: `self.tstate` was obtained from `PyEval_SaveThread` on this exact thread.
            unsafe {
                ffi::PyEval_RestoreThread(self.tstate);
            }
        }
    }
}

#[pyclass(name = "Batch")]
pub struct PyBatch {
    #[pyo3(get)]
    pub input_ids: Py<PyDlpackBuffer>,
    #[pyo3(get)]
    pub labels: Py<PyDlpackBuffer>,
    #[pyo3(get)]
    pub position_ids: Py<PyDlpackBuffer>,
    #[pyo3(get)]
    pub cu_seqlens: Py<PyDlpackBuffer>,
    #[pyo3(get)]
    pub max_seqlen: u32,
    #[pyo3(get)]
    pub real_max_seqlen: u32,
    #[pyo3(get)]
    pub batch_index: u64,
    #[pyo3(get)]
    pub doc_ids: Vec<u64>,
    #[pyo3(get)]
    pub doc_token_counts: Vec<u32>,
    #[pyo3(get)]
    pub real_tokens: u64,
    #[pyo3(get)]
    pub pad_tokens: u64,
    #[pyo3(get)]
    pub batch_blake3: String,
    cursor_cbor: Vec<u8>,
}

#[pymethods]
impl PyBatch {
    #[getter]
    pub fn cursor_bytes<'py>(&self, py: Python<'py>) -> Bound<'py, PyBytes> {
        PyBytes::new(py, &self.cursor_cbor)
    }

    #[getter]
    pub fn packing_density(&self) -> f64 {
        let total = self.real_tokens + self.pad_tokens;
        if total == 0 {
            0.0
        } else {
            self.real_tokens as f64 / total as f64
        }
    }
}

#[pyclass(name = "DatasetStore")]
pub struct PyDatasetStore {
    inner: DatasetStore,
}

#[pymethods]
impl PyDatasetStore {
    #[new]
    pub fn new(py: Python<'_>, root: &str) -> PyResult<Self> {
        let root_owned = root.to_string();
        let inner = py
            .allow_threads(|| DatasetStore::open_or_create(&root_owned))
            .map_err(|e| PyRuntimeError::new_err(e.to_string()))?;
        Ok(Self { inner })
    }

    #[pyo3(signature = (view_name, docs, domains=None, qualities=None, dedup_minhash=true, contamination_docs=None, shard_max_docs=100000))]
    #[allow(clippy::too_many_arguments)]
    pub fn ingest_tokens<'py>(
        &self,
        py: Python<'py>,
        view_name: &str,
        docs: Vec<Vec<u32>>,
        domains: Option<Vec<u16>>,
        qualities: Option<Vec<f32>>,
        dedup_minhash: bool,
        contamination_docs: Option<Vec<Vec<u32>>>,
        shard_max_docs: usize,
    ) -> PyResult<Bound<'py, PyDict>> {
        if let Some(ref doms) = domains {
            if doms.len() != docs.len() {
                return Err(PyValueError::new_err(format!(
                    "domains length ({}) != docs length ({})",
                    doms.len(),
                    docs.len()
                )));
            }
        }
        if let Some(ref quals) = qualities {
            if quals.len() != docs.len() {
                return Err(PyValueError::new_err(format!(
                    "qualities length ({}) != docs length ({})",
                    quals.len(),
                    docs.len()
                )));
            }
            for (idx, &q) in quals.iter().enumerate() {
                if !q.is_finite() {
                    return Err(PyValueError::new_err(format!(
                        "qualities[{idx}] is not finite ({q})"
                    )));
                }
            }
        }

        let mut contam = HashSet::new();
        if let Some(cdocs) = contamination_docs {
            for cd in cdocs {
                for h in epochfork_core::ngram_hashes(&cd, 13) {
                    contam.insert(h);
                }
            }
        }

        let pairs: Vec<(Vec<u32>, DocMeta)> = docs
            .into_iter()
            .enumerate()
            .map(|(i, toks)| {
                let dom = domains.as_ref().and_then(|v| v.get(i).copied()).unwrap_or(0);
                let qual = qualities
                    .as_ref()
                    .and_then(|v| v.get(i).copied())
                    .unwrap_or(1.0);
                (
                    toks,
                    DocMeta {
                        domain_id: dom,
                        quality_score: qual,
                        source_hash: i as u64,
                    },
                )
            })
            .collect();

        let opts = IngestOptions {
            shard_max_docs,
            dedup_minhash,
            contamination_13gram_hashes: contam,
            ..Default::default()
        };
        let report = py
            .allow_threads(|| self.inner.ingest_tokens(view_name, &pairs, &opts))
            .map_err(|e| PyRuntimeError::new_err(e.to_string()))?;

        let d = PyDict::new(py);
        d.set_item("view_name", report.view_name)?;
        d.set_item("view_hash", report.view_hash_hex)?;
        d.set_item("total_input_docs", report.total_input_docs)?;
        d.set_item("kept_docs", report.kept_docs)?;
        d.set_item("exact_dups_dropped", report.exact_dups_dropped)?;
        d.set_item("near_dups_dropped", report.near_dups_dropped)?;
        d.set_item("contaminated_dropped", report.contaminated_dropped)?;
        d.set_item("empty_docs_dropped", report.empty_docs_dropped)?;
        d.set_item("total_tokens", report.total_tokens)?;
        d.set_item("shard_ids", report.shard_ids)?;
        Ok(d)
    }

    #[pyo3(signature = (parent_view, new_view, quarantine_doc_ids=vec![], min_quality=None))]
    pub fn create_derived_view<'py>(
        &self,
        py: Python<'py>,
        parent_view: &str,
        new_view: &str,
        quarantine_doc_ids: Vec<u64>,
        min_quality: Option<f32>,
    ) -> PyResult<Bound<'py, PyDict>> {
        let child = py
            .allow_threads(|| {
                self.inner.create_derived_view(
                    parent_view,
                    new_view,
                    &quarantine_doc_ids,
                    min_quality,
                )
            })
            .map_err(|e| PyRuntimeError::new_err(e.to_string()))?;
        let d = PyDict::new(py);
        d.set_item("name", child.name)?;
        d.set_item("view_hash", hex::encode(child.view_hash))?;
        d.set_item("active_doc_count", child.active_doc_count)?;
        d.set_item("total_raw_docs", child.total_raw_docs)?;
        Ok(d)
    }

    pub fn verify_view(&self, py: Python<'_>, view_name: &str) -> PyResult<u64> {
        py.allow_threads(|| {
            let opened = self.inner.open_view(view_name)?;
            opened.verify_all_shards()?;
            Ok::<u64, epochfork_store::StoreError>(opened.active_doc_count())
        })
        .map_err(|e| PyRuntimeError::new_err(e.to_string()))
    }
}

#[pyclass(name = "NativeDataLoader")]
pub struct PyNativeDataLoader {
    loader: Option<ElasticDataLoader>,
}

impl Drop for PyNativeDataLoader {
    fn drop(&mut self) {
        if let Some(loader) = self.loader.take() {
            let _gil = GilReleaseGuard::acquire_if_held();
            drop(loader);
        }
    }
}

#[pymethods]
impl PyNativeDataLoader {
    #[new]
    #[pyo3(signature = (
        store_root,
        view_name,
        seq_len=2048,
        batch_size=4,
        device="cpu",
        pad_token_id=0,
        pack_window_docs=128,
        prefetch_batches=3,
        rank=0,
        world_size=1,
        seed=42,
        max_epochs=1,
        cursor_bytes=None,
        end_of_epoch=None,
        shift_labels=true
    ))]
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        py: Python<'_>,
        store_root: &str,
        view_name: &str,
        seq_len: usize,
        batch_size: usize,
        device: &str,
        pad_token_id: i64,
        pack_window_docs: usize,
        prefetch_batches: usize,
        rank: usize,
        world_size: usize,
        seed: u64,
        max_epochs: u32,
        cursor_bytes: Option<&[u8]>,
        end_of_epoch: Option<&str>,
        shift_labels: bool,
    ) -> PyResult<Self> {
        let dev = if device == "cpu" {
            DeviceMode::Cpu
        } else if device == "cuda" {
            DeviceMode::Cuda(0)
        } else if let Some(rest) = device.strip_prefix("cuda:") {
            let ord: i32 = rest
                .parse()
                .map_err(|_| PyValueError::new_err(format!("invalid cuda device: {device}")))?;
            if ord < 0 {
                return Err(PyValueError::new_err(format!("invalid cuda device: {device}")));
            }
            DeviceMode::Cuda(ord)
        } else {
            return Err(PyValueError::new_err(format!(
                "unsupported device '{device}' (expected 'cpu', 'cuda', or 'cuda:<idx>')"
            )));
        };

        let eoe_policy = match end_of_epoch {
            None => None,
            Some("drop_last") => Some(EndOfEpochPolicy::DropLast),
            Some("allow_partial") => Some(EndOfEpochPolicy::AllowPartial),
            Some(other) => {
                return Err(PyValueError::new_err(format!(
                    "unsupported end_of_epoch '{other}' (expected 'drop_last' or 'allow_partial')"
                )));
            }
        };

        let resume = match cursor_bytes {
            Some(b) => Some(
                StreamCursor::from_cbor(b)
                    .map_err(|e| PyValueError::new_err(format!("invalid cursor CBOR: {e}")))?,
            ),
            None => None,
        };

        let cfg = LoaderConfig {
            seq_len,
            batch_size,
            pad_token_id,
            pack_window_docs,
            prefetch_batches,
            rank,
            world_size,
            seed,
            max_epochs,
            device: dev,
            end_of_epoch: eoe_policy,
            shift_labels,
        };
        let store_owned = store_root.to_string();
        let view_owned = view_name.to_string();
        let loader = py
            .allow_threads(move || -> Result<ElasticDataLoader, String> {
                let store =
                    DatasetStore::open_or_create(&store_owned).map_err(|e| e.to_string())?;
                let view = Arc::new(store.open_view(&view_owned).map_err(|e| e.to_string())?);
                ElasticDataLoader::start(view, cfg, resume).map_err(|e| e.to_string())
            })
            .map_err(PyRuntimeError::new_err)?;
        Ok(Self {
            loader: Some(loader),
        })
    }

    pub fn cursor_bytes<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyBytes>> {
        let loader = self
            .loader
            .as_ref()
            .ok_or_else(|| PyRuntimeError::new_err("dataloader is closed"))?;
        let bytes = loader
            .cursor()
            .to_cbor()
            .map_err(|e| PyRuntimeError::new_err(e.to_string()))?;
        Ok(PyBytes::new(py, &bytes))
    }

    pub fn next_batch(&mut self, py: Python<'_>) -> PyResult<Option<PyBatch>> {
        let loader = self
            .loader
            .as_mut()
            .ok_or_else(|| PyRuntimeError::new_err("dataloader is closed"))?;
        let next = py
            .allow_threads(|| loader.next_batch())
            .map_err(|e| PyRuntimeError::new_err(e.to_string()))?;
        let Some(batch) = next else {
            return Ok(None);
        };

        let out = match batch {
            PackedBatch::Cpu(b) => {
                let shape = vec![b.batch_size as i64, b.seq_len as i64];
                let cu_shape = vec![b.cu_seqlens.len() as i64];
                let cursor_cbor = b
                    .lineage
                    .cursor_after
                    .to_cbor()
                    .map_err(|e| PyRuntimeError::new_err(e.to_string()))?;
                PyBatch {
                    input_ids: Py::new(py, PyDlpackBuffer::from_cpu_i64(b.input_ids, shape.clone()))?,
                    labels: Py::new(py, PyDlpackBuffer::from_cpu_i64(b.labels, shape.clone()))?,
                    position_ids: Py::new(py, PyDlpackBuffer::from_cpu_i64(b.position_ids, shape))?,
                    cu_seqlens: Py::new(py, PyDlpackBuffer::from_cpu_i32(b.cu_seqlens, cu_shape))?,
                    max_seqlen: b.max_seqlen,
                    real_max_seqlen: b.real_max_seqlen,
                    batch_index: b.lineage.batch_index,
                    doc_ids: b.lineage.doc_ids,
                    doc_token_counts: b.lineage.doc_token_counts,
                    real_tokens: b.lineage.real_tokens,
                    pad_tokens: b.lineage.pad_tokens,
                    batch_blake3: hex::encode(b.lineage.batch_blake3),
                    cursor_cbor,
                }
            }
            PackedBatch::Cuda(b) => {
                let shape = vec![b.batch_size as i64, b.seq_len as i64];
                let cu_shape = vec![b.cu_seqlens_len as i64];
                let cursor_cbor = b
                    .lineage
                    .cursor_after
                    .to_cbor()
                    .map_err(|e| PyRuntimeError::new_err(e.to_string()))?;
                PyBatch {
                    input_ids: Py::new(py, PyDlpackBuffer::from_cuda(b.input_ids, 64, shape.clone()))?,
                    labels: Py::new(py, PyDlpackBuffer::from_cuda(b.labels, 64, shape.clone()))?,
                    position_ids: Py::new(py, PyDlpackBuffer::from_cuda(b.position_ids, 64, shape))?,
                    cu_seqlens: Py::new(py, PyDlpackBuffer::from_cuda(b.cu_seqlens, 32, cu_shape))?,
                    max_seqlen: b.max_seqlen,
                    real_max_seqlen: b.real_max_seqlen,
                    batch_index: b.lineage.batch_index,
                    doc_ids: b.lineage.doc_ids,
                    doc_token_counts: b.lineage.doc_token_counts,
                    real_tokens: b.lineage.real_tokens,
                    pad_tokens: b.lineage.pad_tokens,
                    batch_blake3: hex::encode(b.lineage.batch_blake3),
                    cursor_cbor,
                }
            }
        };
        Ok(Some(out))
    }
}

// ---------------------------------------------------------------------------
// Phase 3: Native Async Ordered-Float Delta Checkpointer
// ---------------------------------------------------------------------------

#[pyclass(name = "NativeCheckpointer")]
pub struct PyNativeCheckpointer {
    inner: Option<AsyncCheckpointer>,
    root_dir: String,
    run_id: String,
    branch: String,
}

impl Drop for PyNativeCheckpointer {
    fn drop(&mut self) {
        if let Some(inner) = self.inner.take() {
            let _gil = GilReleaseGuard::acquire_if_held();
            drop(inner);
        }
    }
}

#[pymethods]
impl PyNativeCheckpointer {
    #[new]
    #[pyo3(signature = (root_dir, run_id, branch="main", base_interval=5, zstd_level=3, pinned_tile_mb=128))]
    pub fn new(
        py: Python<'_>,
        root_dir: &str,
        run_id: &str,
        branch: &str,
        base_interval: usize,
        zstd_level: i32,
        pinned_tile_mb: usize,
    ) -> PyResult<Self> {
        validate_component("run_id", run_id)?;
        validate_component("branch", branch)?;
        let mut cfg = CkptConfig::new(root_dir, run_id, branch);
        cfg.base_interval = base_interval;
        cfg.zstd_level = zstd_level;
        cfg.pinned_tile_mb = pinned_tile_mb;
        let inner = py
            .allow_threads(|| AsyncCheckpointer::open(cfg))
            .map_err(ckpt_err_to_py)?;
        Ok(Self {
            inner: Some(inner),
            root_dir: root_dir.to_string(),
            run_id: run_id.to_string(),
            branch: branch.to_string(),
        })
    }

    pub fn reset_error(&mut self) -> PyResult<()> {
        let inner = self
            .inner
            .as_mut()
            .ok_or_else(|| PyRuntimeError::new_err("checkpointer is closed"))?;
        inner.reset_error();
        Ok(())
    }

    /// Accepts list of tuples:
    /// `(name: str, shape: list[int], dtype: str, is_cuda: bool, device_ord: int, data_ptr: int, byte_len: int, host_bytes: Optional[bytes])`
    #[pyo3(signature = (step, tensor_specs, cursor_bytes=None, rng_blob=None, metadata_json="{}", force_base=false, wait_cuda_streams=None))]
    #[allow(clippy::type_complexity, clippy::too_many_arguments)]
    pub fn save_async(
        &mut self,
        py: Python<'_>,
        step: u64,
        tensor_specs: Vec<(String, Vec<usize>, String, bool, i32, u64, usize, Option<Vec<u8>>)>,
        cursor_bytes: Option<&[u8]>,
        rng_blob: Option<Vec<u8>>,
        metadata_json: &str,
        force_base: bool,
        wait_cuda_streams: Option<Vec<(i32, u64)>>,
    ) -> PyResult<u64> {
        let cursor = match cursor_bytes {
            Some(b) => Some(
                StreamCursor::from_cbor(b)
                    .map_err(|e| PyValueError::new_err(format!("invalid cursor CBOR: {e}")))?,
            ),
            None => None,
        };

        let mut inputs = Vec::with_capacity(tensor_specs.len());
        for (name, shape, dtype_s, is_cuda, dev_ord, ptr, byte_len, host_opt) in tensor_specs {
            let dtype = TensorDtype::from_str_name(&dtype_s).ok_or_else(|| {
                PyValueError::new_err(format!("unsupported dtype '{dtype_s}' for '{name}'"))
            })?;
            let source = if is_cuda {
                let byte_len_u64 = u64::try_from(byte_len).map_err(|_| {
                    PyValueError::new_err(format!(
                        "byte_len overflows u64 for CUDA tensor '{name}'"
                    ))
                })?;
                if byte_len > 0 && ptr == 0 {
                    return Err(PyValueError::new_err(format!(
                        "null CUDA device pointer for non-empty tensor '{name}' (byte_len={byte_len})"
                    )));
                }
                if ptr.checked_add(byte_len_u64).is_none() {
                    return Err(PyValueError::new_err(format!(
                        "CUDA device pointer {ptr:#x} + byte_len {byte_len} overflows u64 for tensor '{name}'"
                    )));
                }
                // SAFETY: Caller guarantees `ptr` is a valid CUDA device pointer on `dev_ord`
                // covering `byte_len` readable bytes that remain alive until Stage 1 D2H completes.
                unsafe { TensorSource::from_raw_cuda_ptr(dev_ord, ptr, byte_len) }
            } else {
                let bytes = host_opt.ok_or_else(|| {
                    PyValueError::new_err(format!("missing host_bytes for CPU tensor '{name}'"))
                })?;
                TensorSource::Host(bytes)
            };
            inputs.push(TensorInput {
                name,
                shape,
                dtype,
                source,
            });
        }

        let inner = self
            .inner
            .as_mut()
            .ok_or_else(|| PyRuntimeError::new_err("checkpointer is closed"))?;
        let meta_owned = metadata_json.to_string();
        let streams = wait_cuda_streams.unwrap_or_default();
        py.allow_threads(|| {
            if streams.is_empty() {
                inner.save_async(step, inputs, cursor, rng_blob, meta_owned, force_base)
            } else {
                inner.save_async_with_streams(
                    step, inputs, cursor, rng_blob, meta_owned, force_base, &streams,
                )
            }
        })
        .map_err(ckpt_err_to_py)
    }

    pub fn flush<'py>(&self, py: Python<'py>) -> PyResult<Option<Bound<'py, PyDict>>> {
        let inner = self
            .inner
            .as_ref()
            .ok_or_else(|| PyRuntimeError::new_err("checkpointer is closed"))?;
        let man = py
            .allow_threads(|| inner.flush())
            .map_err(ckpt_err_to_py)?;
        match man {
            Some(m) => Ok(Some(manifest_to_pydict(py, &m)?)),
            None => Ok(None),
        }
    }

    #[pyo3(signature = (branch=None))]
    pub fn list_steps(&self, py: Python<'_>, branch: Option<&str>) -> PyResult<Vec<u64>> {
        let b = branch.unwrap_or(&self.branch);
        validate_component("branch", b)?;
        let root_dir = self.root_dir.as_str();
        let run_id = self.run_id.as_str();
        py.allow_threads(|| list_committed_steps(Path::new(root_dir), run_id, b))
            .map_err(ckpt_err_to_py)
    }

    #[pyo3(signature = (step, branch=None))]
    pub fn inspect_step<'py>(
        &self,
        py: Python<'py>,
        step: u64,
        branch: Option<&str>,
    ) -> PyResult<Bound<'py, PyDict>> {
        let b = branch.unwrap_or(&self.branch);
        validate_component("branch", b)?;
        let root_dir = self.root_dir.as_str();
        let run_id = self.run_id.as_str();
        let m = py
            .allow_threads(|| load_manifest(Path::new(root_dir), run_id, b, step))
            .map_err(ckpt_err_to_py)?;
        manifest_to_pydict(py, &m)
    }

    #[pyo3(signature = (step, branch=None))]
    pub fn restore_raw<'py>(
        &self,
        py: Python<'py>,
        step: u64,
        branch: Option<&str>,
    ) -> PyResult<Bound<'py, PyDict>> {
        let b = branch.unwrap_or(&self.branch);
        validate_component("branch", b)?;
        let root_dir = self.root_dir.as_str();
        let run_id = self.run_id.as_str();
        let restored = py
            .allow_threads(|| restore_checkpoint(Path::new(root_dir), run_id, b, step))
            .map_err(ckpt_err_to_py)?;
        restored_checkpoint_to_pydict(py, restored)
    }
}

fn restored_checkpoint_to_pydict<'py>(
    py: Python<'py>,
    restored: RestoredCheckpoint,
) -> PyResult<Bound<'py, PyDict>> {
    let out = PyDict::new(py);
    out.set_item("manifest", manifest_to_pydict(py, &restored.manifest)?)?;
    if let Some(ref cur) = restored.manifest.cursor {
        let cb = cur
            .to_cbor()
            .map_err(|e| PyRuntimeError::new_err(e.to_string()))?;
        out.set_item("cursor_bytes", PyBytes::new(py, &cb))?;
    } else {
        out.set_item("cursor_bytes", py.None())?;
    }
    if let Some(ref rng) = restored.rng_blob {
        out.set_item("rng_blob", PyBytes::new(py, rng))?;
    } else {
        out.set_item("rng_blob", py.None())?;
    }

    let tlist = PyList::empty(py);
    for t in restored.tensors {
        let td = PyDict::new(py);
        td.set_item("name", t.name)?;
        td.set_item("shape", t.shape)?;
        td.set_item("dtype", t.dtype.as_str())?;
        td.set_item("bytes", PyBytes::new(py, &t.bytes))?;
        tlist.append(td)?;
    }
    out.set_item("tensors", tlist)?;
    Ok(out)
}

#[pyfunction]
fn restore_checkpoint_readonly<'py>(
    py: Python<'py>,
    ckpt_root: &str,
    run_id: &str,
    branch: &str,
    step: u64,
) -> PyResult<Bound<'py, PyDict>> {
    validate_component("run_id", run_id)?;
    validate_component("branch", branch)?;
    let restored = py
        .allow_threads(|| restore_checkpoint(Path::new(ckpt_root), run_id, branch, step))
        .map_err(ckpt_err_to_py)?;
    restored_checkpoint_to_pydict(py, restored)
}

#[pyfunction]
fn list_committed_steps_readonly(
    py: Python<'_>,
    ckpt_root: &str,
    run_id: &str,
    branch: &str,
) -> PyResult<Vec<u64>> {
    validate_component("run_id", run_id)?;
    validate_component("branch", branch)?;
    py.allow_threads(|| list_committed_steps(Path::new(ckpt_root), run_id, branch))
        .map_err(ckpt_err_to_py)
}

fn manifest_to_pydict<'py>(
    py: Python<'py>,
    m: &epochfork_ckpt::CheckpointManifest,
) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new(py);
    d.set_item("run_id", &m.run_id)?;
    d.set_item("branch", &m.branch)?;
    d.set_item("step", m.step)?;
    d.set_item("is_base", m.is_base)?;
    d.set_item("base_branch", &m.base_branch)?;
    d.set_item("base_step", m.base_step)?;
    d.set_item("total_raw_bytes", m.total_raw_bytes)?;
    d.set_item("total_compressed_bytes", m.total_compressed_bytes)?;
    d.set_item("compression_ratio", m.compression_ratio())?;
    d.set_item("stall_us", m.stall_us)?;
    d.set_item("metadata_json", &m.metadata_json)?;
    Ok(d)
}

// ---------------------------------------------------------------------------
// Phase 4: Native Run-Lineage WAL, MAD Spike Watchdog, Branch, Blame & Bisect
// ---------------------------------------------------------------------------

#[pyclass(name = "RunTracker")]
pub struct PyRunTracker {
    wal: LineageWalWriter,
    watchdog: SpikeWatchdog,
    view_hash: [u8; 32],
}

#[pymethods]
impl PyRunTracker {
    #[new]
    #[pyo3(signature = (ckpt_root, run_id, branch="main", view_hash_hex=None, spike_sigma=4.5, warmup=8, window=64))]
    pub fn new(
        py: Python<'_>,
        ckpt_root: &str,
        run_id: &str,
        branch: &str,
        view_hash_hex: Option<&str>,
        spike_sigma: f64,
        warmup: usize,
        window: usize,
    ) -> PyResult<Self> {
        validate_component("run_id", run_id)?;
        validate_component("branch", branch)?;
        let mut vh = [0u8; 32];
        if let Some(h) = view_hash_hex {
            let decoded = hex::decode(h)
                .map_err(|e| PyValueError::new_err(format!("invalid view_hash hex: {e}")))?;
            if decoded.len() != 32 {
                return Err(PyValueError::new_err("view_hash must be 32 bytes (64 hex chars)"));
            }
            vh.copy_from_slice(&decoded);
        }
        let wpath = wal_path(Path::new(ckpt_root), run_id, branch);
        let (wal, watchdog) = py
            .allow_threads(move || -> Result<(LineageWalWriter, SpikeWatchdog), String> {
                let mut wd = SpikeWatchdog::new(window, warmup, spike_sigma);
                if wpath.exists() {
                    if let Ok(existing) = read_wal(&wpath) {
                        wd.seed_from_records(&existing.records);
                    }
                }
                let wal = LineageWalWriter::open_or_create(&wpath).map_err(|e| e.to_string())?;
                Ok((wal, wd))
            })
            .map_err(PyRuntimeError::new_err)?;
        Ok(Self {
            wal,
            watchdog,
            view_hash: vh,
        })
    }

    #[pyo3(signature = (step, doc_ids, doc_token_counts, batch_blake3_hex, loss, grad_norm, lr=0.0, tok_per_sec=0.0, ckpt_step=None, micro_batch=0))]
    #[allow(clippy::too_many_arguments)]
    pub fn log_step<'py>(
        &mut self,
        py: Python<'py>,
        step: u64,
        doc_ids: Vec<u64>,
        doc_token_counts: Vec<u32>,
        batch_blake3_hex: &str,
        loss: f64,
        grad_norm: f64,
        lr: f64,
        tok_per_sec: f64,
        ckpt_step: Option<u64>,
        micro_batch: u32,
    ) -> PyResult<Option<Bound<'py, PyDict>>> {
        let decoded = hex::decode(batch_blake3_hex)
            .map_err(|e| PyValueError::new_err(format!("invalid batch_blake3 hex: {e}")))?;
        if decoded.len() != 32 {
            return Err(PyValueError::new_err(format!(
                "batch_blake3_hex must be 32 bytes (64 hex chars), got {} bytes",
                decoded.len()
            )));
        }
        let mut bh = [0u8; 32];
        bh.copy_from_slice(&decoded);

        if doc_ids.len() != doc_token_counts.len() {
            return Err(PyValueError::new_err(format!(
                "doc_ids length ({}) != doc_token_counts length ({})",
                doc_ids.len(),
                doc_token_counts.len()
            )));
        }

        let alert_doc_ids = doc_ids.clone();
        let rec = StepLineageRecord {
            step,
            micro_batch,
            doc_ids,
            doc_token_counts,
            batch_blake3: bh,
            loss,
            grad_norm,
            lr,
            tok_per_sec,
            ckpt_step,
            view_hash: self.view_hash,
            prev_hash: GENESIS_HASH,
            record_hash: GENESIS_HASH,
        };
        let wal = &mut self.wal;
        let watchdog = &mut self.watchdog;
        let alert = py
            .allow_threads(|| -> Result<Option<epochfork_lineage::SpikeAlert>, String> {
                wal.append(rec).map_err(|e| e.to_string())?;
                Ok(watchdog.observe(step, loss, grad_norm, &alert_doc_ids))
            })
            .map_err(PyRuntimeError::new_err)?;

        match alert {
            Some(a) => {
                let d = PyDict::new(py);
                d.set_item("step", a.step)?;
                d.set_item("reason", a.reason)?;
                d.set_item("loss", a.loss)?;
                d.set_item("baseline_median_loss", a.baseline_median_loss)?;
                d.set_item("grad_norm", a.grad_norm)?;
                d.set_item("baseline_median_grad_norm", a.baseline_median_grad_norm)?;
                d.set_item("doc_ids", a.doc_ids)?;
                Ok(Some(d))
            }
            None => Ok(None),
        }
    }

    pub fn sync(&mut self, py: Python<'_>) -> PyResult<()> {
        let wal = &mut self.wal;
        py.allow_threads(|| wal.sync())
            .map_err(|e| PyRuntimeError::new_err(e.to_string()))
    }
}

pub(crate) fn branch_spec_to_pydict<'py>(
    py: Python<'py>,
    spec: BranchSpec,
) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new(py);
    d.set_item("run_id", spec.run_id)?;
    d.set_item("branch", spec.branch)?;
    d.set_item("parent_branch", spec.parent_branch)?;
    d.set_item("forked_from_step", spec.forked_from_step)?;
    d.set_item("dataset_view_name", spec.dataset_view_name)?;
    d.set_item("dataset_view_hash", hex::encode(spec.dataset_view_hash))?;
    d.set_item("quarantined_doc_ids", spec.quarantined_doc_ids)?;
    d.set_item("override_lr", spec.override_lr)?;
    if let Some(cur) = spec.resume_cursor {
        let cb = cur
            .to_cbor()
            .map_err(|e| PyRuntimeError::new_err(e.to_string()))?;
        d.set_item("resume_cursor_bytes", PyBytes::new(py, &cb))?;
    } else {
        d.set_item("resume_cursor_bytes", py.None())?;
    }
    Ok(d)
}

#[pyfunction]
#[pyo3(signature = (ckpt_root, store_root, run_id, from_branch, from_step, new_branch, parent_view, drop_doc_ids=vec![], min_quality=None, override_lr=None))]
#[allow(clippy::too_many_arguments)]
fn py_branch_run<'py>(
    py: Python<'py>,
    ckpt_root: &str,
    store_root: &str,
    run_id: &str,
    from_branch: &str,
    from_step: u64,
    new_branch: &str,
    parent_view: &str,
    drop_doc_ids: Vec<u64>,
    min_quality: Option<f32>,
    override_lr: Option<f64>,
) -> PyResult<Bound<'py, PyDict>> {
    validate_component("run_id", run_id)?;
    validate_component("from_branch", from_branch)?;
    validate_component("new_branch", new_branch)?;
    let spec = py
        .allow_threads(|| {
            branch_run(
                Path::new(ckpt_root),
                Path::new(store_root),
                run_id,
                from_branch,
                from_step,
                new_branch,
                parent_view,
                &drop_doc_ids,
                min_quality,
                override_lr,
            )
        })
        .map_err(|e| PyRuntimeError::new_err(e.to_string()))?;
    branch_spec_to_pydict(py, spec)
}

#[pyfunction]
fn py_load_branch_spec<'py>(
    py: Python<'py>,
    ckpt_root: &str,
    run_id: &str,
    branch: &str,
) -> PyResult<Bound<'py, PyDict>> {
    validate_component("run_id", run_id)?;
    validate_component("branch", branch)?;
    let spec = py
        .allow_threads(|| load_branch_spec(Path::new(ckpt_root), run_id, branch))
        .map_err(|e| PyRuntimeError::new_err(e.to_string()))?;
    branch_spec_to_pydict(py, spec)
}

#[pyfunction]
#[allow(clippy::too_many_arguments)]
fn py_export_blame_bundle<'py>(
    py: Python<'py>,
    ckpt_root: &str,
    store_root: &str,
    run_id: &str,
    branch: &str,
    target_step: u64,
    view_name: &str,
    out_path: &str,
) -> PyResult<Bound<'py, PyDict>> {
    validate_component("run_id", run_id)?;
    validate_component("branch", branch)?;
    let b = py
        .allow_threads(|| {
            export_blame_bundle(
                Path::new(ckpt_root),
                Path::new(store_root),
                run_id,
                branch,
                target_step,
                view_name,
                Path::new(out_path),
            )
        })
        .map_err(|e| PyRuntimeError::new_err(e.to_string()))?;
    blame_bundle_to_pydict(py, &b)
}

#[pyfunction]
fn py_load_blame_bundle<'py>(py: Python<'py>, bundle_path: &str) -> PyResult<Bound<'py, PyDict>> {
    let b = py
        .allow_threads(|| load_blame_bundle(Path::new(bundle_path)))
        .map_err(|e| PyRuntimeError::new_err(e.to_string()))?;
    blame_bundle_to_pydict(py, &b)
}

#[pyfunction]
fn py_wal_suspect_docs(
    py: Python<'_>,
    ckpt_root: &str,
    run_id: &str,
    branch: &str,
    after_step: u64,
    up_to_step: u64,
) -> PyResult<Vec<u64>> {
    validate_component("run_id", run_id)?;
    validate_component("branch", branch)?;
    py.allow_threads(|| {
        let wal = read_wal(&wal_path(Path::new(ckpt_root), run_id, branch))
            .map_err(|e| e.to_string())?;
        let mut set = std::collections::BTreeSet::new();
        for rec in wal.records {
            if rec.step > after_step && rec.step <= up_to_step {
                for d in rec.doc_ids {
                    set.insert(d);
                }
            }
        }
        Ok::<Vec<u64>, String>(set.into_iter().collect())
    })
    .map_err(PyRuntimeError::new_err)
}

fn blame_bundle_to_pydict<'py>(
    py: Python<'py>,
    b: &epochfork_lineage::BlameBundle,
) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new(py);
    d.set_item("run_id", &b.run_id)?;
    d.set_item("branch", &b.branch)?;
    d.set_item("target_step", b.target_step)?;
    d.set_item("pre_ckpt_branch", &b.pre_ckpt_branch)?;
    d.set_item("pre_ckpt_step", b.pre_ckpt_step)?;
    d.set_item("ckpt_root", &b.ckpt_root)?;
    d.set_item("store_root", b.store_root.as_deref())?;
    d.set_item("view_name", &b.view_name)?;
    d.set_item("logged_loss", b.logged_loss)?;
    d.set_item("logged_grad_norm", b.logged_grad_norm)?;
    d.set_item("logged_lr", b.logged_lr)?;
    d.set_item("batch_blake3", &b.batch_blake3_hex)?;

    let docs = PyList::empty(py);
    for doc in &b.docs {
        let dd = PyDict::new(py);
        dd.set_item("doc_id", doc.doc_id)?;
        dd.set_item("tokens", doc.tokens.clone())?;
        dd.set_item("domain_id", doc.domain_id)?;
        dd.set_item("quality_score", doc.quality_score)?;
        docs.append(dd)?;
    }
    d.set_item("docs", docs)?;
    Ok(d)
}

#[pyfunction]
fn hw_info<'py>(py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
    let feat = cpu_features();
    let d = PyDict::new(py);
    d.set_item("cpu_tier", feat.tier_name())?;
    d.set_item("sse42", feat.sse42())?;
    d.set_item("avx2", feat.avx2())?;
    d.set_item("avx512", feat.avx512())?;
    match CudaContextHandle::device_count() {
        Ok(count) if count > 0 => match CudaContextHandle::device_info(0) {
            Ok((name, total_mem_bytes)) => {
                d.set_item("cuda_available", true)?;
                d.set_item("cuda_device_count", count)?;
                d.set_item("cuda_device_name", name)?;
                d.set_item("cuda_total_mib", total_mem_bytes / (1024 * 1024))?;
            }
            Err(_) => {
                d.set_item("cuda_available", false)?;
                d.set_item("cuda_device_count", 0)?;
            }
        },
        _ => {
            d.set_item("cuda_available", false)?;
            d.set_item("cuda_device_count", 0)?;
        }
    }
    Ok(d)
}

#[pyfunction]
fn py_crc32c(py: Python<'_>, data: &[u8]) -> u32 {
    py.allow_threads(|| crc32c(0, data))
}

#[pyfunction]
fn py_delta_encode_bf16<'py>(
    py: Python<'py>,
    cur_bytes: &[u8],
    base_bytes: &[u8],
) -> PyResult<Bound<'py, PyBytes>> {
    if cur_bytes.len() != base_bytes.len() || cur_bytes.len() % 2 != 0 {
        return Err(PyValueError::new_err(
            "bf16 buffers must have equal even byte lengths",
        ));
    }
    let out = py
        .allow_threads(|| -> Result<Vec<u8>, String> {
            let cur: Vec<u16> = cur_bytes
                .chunks_exact(2)
                .map(|c| u16::from_le_bytes([c[0], c[1]]))
                .collect();
            let base: Vec<u16> = base_bytes
                .chunks_exact(2)
                .map(|c| u16::from_le_bytes([c[0], c[1]]))
                .collect();
            let mut out = vec![0u8; cur_bytes.len()];
            delta_encode_bf16(&cur, &base, &mut out).map_err(|e| e.to_string())?;
            Ok(out)
        })
        .map_err(PyRuntimeError::new_err)?;
    Ok(PyBytes::new(py, &out))
}

#[pyfunction]
fn py_delta_decode_bf16<'py>(
    py: Python<'py>,
    planes: &[u8],
    base_bytes: &[u8],
) -> PyResult<Bound<'py, PyBytes>> {
    if planes.len() != base_bytes.len() || base_bytes.len() % 2 != 0 {
        return Err(PyValueError::new_err(
            "bf16 planes and base must have equal even byte lengths",
        ));
    }
    let out = py
        .allow_threads(|| -> Result<Vec<u8>, String> {
            let base: Vec<u16> = base_bytes
                .chunks_exact(2)
                .map(|c| u16::from_le_bytes([c[0], c[1]]))
                .collect();
            let mut cur = vec![0u16; base.len()];
            delta_decode_bf16(planes, &base, &mut cur).map_err(|e| e.to_string())?;
            let mut out = Vec::with_capacity(base_bytes.len());
            for v in cur {
                out.extend_from_slice(&v.to_le_bytes());
            }
            Ok(out)
        })
        .map_err(PyRuntimeError::new_err)?;
    Ok(PyBytes::new(py, &out))
}

#[pyfunction]
fn py_delta_encode_fp32<'py>(
    py: Python<'py>,
    cur_bytes: &[u8],
    base_bytes: &[u8],
) -> PyResult<Bound<'py, PyBytes>> {
    if cur_bytes.len() != base_bytes.len() || cur_bytes.len() % 4 != 0 {
        return Err(PyValueError::new_err(
            "fp32 buffers must have equal 4-byte aligned lengths",
        ));
    }
    let out = py
        .allow_threads(|| -> Result<Vec<u8>, String> {
            let cur: Vec<u32> = cur_bytes
                .chunks_exact(4)
                .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                .collect();
            let base: Vec<u32> = base_bytes
                .chunks_exact(4)
                .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                .collect();
            let mut out = vec![0u8; cur_bytes.len()];
            delta_encode_fp32(&cur, &base, &mut out).map_err(|e| e.to_string())?;
            Ok(out)
        })
        .map_err(PyRuntimeError::new_err)?;
    Ok(PyBytes::new(py, &out))
}

#[pyfunction]
fn py_delta_decode_fp32<'py>(
    py: Python<'py>,
    planes: &[u8],
    base_bytes: &[u8],
) -> PyResult<Bound<'py, PyBytes>> {
    if planes.len() != base_bytes.len() || base_bytes.len() % 4 != 0 {
        return Err(PyValueError::new_err(
            "fp32 planes and base must have equal 4-byte aligned lengths",
        ));
    }
    let out = py
        .allow_threads(|| -> Result<Vec<u8>, String> {
            let base: Vec<u32> = base_bytes
                .chunks_exact(4)
                .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                .collect();
            let mut cur = vec![0u32; base.len()];
            delta_decode_fp32(planes, &base, &mut cur).map_err(|e| e.to_string())?;
            let mut out = Vec::with_capacity(base_bytes.len());
            for v in cur {
                out.extend_from_slice(&v.to_le_bytes());
            }
            Ok(out)
        })
        .map_err(PyRuntimeError::new_err)?;
    Ok(PyBytes::new(py, &out))
}

// ---------------------------------------------------------------------------
// Phase 5: Native TLS 1.3 Hub Server & Resumable Client
// ---------------------------------------------------------------------------

#[pyclass(name = "NativeHubServer")]
pub struct PyHubServer {
    hub: Option<RunningHub>,
    #[pyo3(get)]
    pub addr: String,
    #[pyo3(get)]
    pub cert_fingerprint: String,
}

#[pymethods]
impl PyHubServer {
    #[new]
    #[pyo3(signature = (bind_addr, store_root, ckpt_root, auth_token))]
    pub fn new(
        py: Python<'_>,
        bind_addr: &str,
        store_root: &str,
        ckpt_root: &str,
        auth_token: &str,
    ) -> PyResult<Self> {
        let rt = shared_tokio_runtime()?;
        let bind_owned = bind_addr.to_string();
        let cfg = HubConfig {
            store_root: store_root.into(),
            ckpt_root: ckpt_root.into(),
            auth_token: auth_token.to_string(),
        };
        let hub = py
            .allow_threads(move || rt.block_on(start_hub(&bind_owned, cfg)).map_err(|e| e.to_string()))
            .map_err(PyRuntimeError::new_err)?;
        let addr = hub.addr.to_string();
        let cert_fingerprint = hub.cert_blake3_hex.clone();
        Ok(Self {
            hub: Some(hub),
            addr,
            cert_fingerprint,
        })
    }

    pub fn shutdown(&mut self, py: Python<'_>) {
        if let Some(h) = self.hub.take() {
            if let Ok(rt) = shared_tokio_runtime() {
                py.allow_threads(|| rt.block_on(h.shutdown()));
            }
        }
    }
}

impl Drop for PyHubServer {
    fn drop(&mut self) {
        if let Some(h) = self.hub.take() {
            let _gil = GilReleaseGuard::acquire_if_held();
            if let Ok(rt) = shared_tokio_runtime() {
                rt.block_on(h.shutdown());
            }
        }
    }
}

#[pyclass(name = "NativeHubClient")]
pub struct PyHubClient {
    client: Option<HubClient>,
}

impl Drop for PyHubClient {
    fn drop(&mut self) {
        if let Some(client) = self.client.take() {
            let _gil = GilReleaseGuard::acquire_if_held();
            drop(client);
        }
    }
}

#[pymethods]
impl PyHubClient {
    #[new]
    pub fn new(
        py: Python<'_>,
        addr: &str,
        cert_fingerprint: &str,
        auth_token: &str,
    ) -> PyResult<Self> {
        let rt = shared_tokio_runtime()?;
        let addr_owned = addr.to_string();
        let fp_owned = cert_fingerprint.to_string();
        let token_owned = auth_token.to_string();
        let client = py
            .allow_threads(move || {
                rt.block_on(HubClient::connect(&addr_owned, &fp_owned, &token_owned))
                    .map_err(|e| e.to_string())
            })
            .map_err(PyRuntimeError::new_err)?;
        Ok(Self {
            client: Some(client),
        })
    }

    pub fn reconnect(&mut self, py: Python<'_>) -> PyResult<()> {
        let rt = shared_tokio_runtime()?;
        let client = self
            .client
            .as_mut()
            .ok_or_else(|| PyRuntimeError::new_err("hub client is closed"))?;
        py.allow_threads(|| rt.block_on(client.reconnect()))
            .map_err(|e| PyRuntimeError::new_err(e.to_string()))
    }

    #[pyo3(signature = (view_name, cache_root, max_cache_mb=4096))]
    pub fn sync_view<'py>(
        &mut self,
        py: Python<'py>,
        view_name: &str,
        cache_root: &str,
        max_cache_mb: u64,
    ) -> PyResult<Bound<'py, PyDict>> {
        let rt = shared_tokio_runtime()?;
        let max_cache_bytes = max_cache_mb
            .checked_mul(1024 * 1024)
            .ok_or_else(|| PyValueError::new_err("max_cache_mb overflows byte count"))?;
        let client = self
            .client
            .as_mut()
            .ok_or_else(|| PyRuntimeError::new_err("hub client is closed"))?;
        let vm = py
            .allow_threads(|| {
                let mut cache = LocalLruCache::open(cache_root, max_cache_bytes)
                    .map_err(epochfork_net::HubError::Io)?;
                rt.block_on(client.sync_view_to_cache(view_name, &mut cache))
            })
            .map_err(|e| PyRuntimeError::new_err(e.to_string()))?;
        let d = PyDict::new(py);
        d.set_item("name", vm.name)?;
        d.set_item("view_hash", hex::encode(vm.view_hash))?;
        d.set_item("active_doc_count", vm.active_doc_count)?;
        d.set_item("shard_count", vm.shards.len())?;
        Ok(d)
    }

    #[pyo3(signature = (ckpt_root, run_id, branch, step))]
    pub fn push_checkpoint_step<'py>(
        &mut self,
        py: Python<'py>,
        ckpt_root: &str,
        run_id: &str,
        branch: &str,
        step: u64,
    ) -> PyResult<Bound<'py, PyDict>> {
        validate_component("run_id", run_id)?;
        validate_component("branch", branch)?;
        let rt = shared_tokio_runtime()?;
        let client = self
            .client
            .as_mut()
            .ok_or_else(|| PyRuntimeError::new_err("hub client is closed"))?;
        let s = py
            .allow_threads(|| {
                rt.block_on(client.push_checkpoint_step(
                    Path::new(ckpt_root),
                    run_id,
                    branch,
                    step,
                ))
            })
            .map_err(|e| PyRuntimeError::new_err(e.to_string()))?;
        let d = PyDict::new(py);
        d.set_item("files_uploaded", s.files_uploaded)?;
        d.set_item("total_bytes_sent", s.total_bytes_sent)?;
        d.set_item("resumed_bytes", s.resumed_bytes)?;
        d.set_item("skipped_already_committed", s.skipped_already_committed)?;
        Ok(d)
    }

    #[pyo3(signature = (local_ckpt_root, run_id, branch, step))]
    pub fn pull_checkpoint_step(
        &mut self,
        py: Python<'_>,
        local_ckpt_root: &str,
        run_id: &str,
        branch: &str,
        step: u64,
    ) -> PyResult<()> {
        validate_component("run_id", run_id)?;
        validate_component("branch", branch)?;
        let rt = shared_tokio_runtime()?;
        let client = self
            .client
            .as_mut()
            .ok_or_else(|| PyRuntimeError::new_err("hub client is closed"))?;
        py.allow_threads(|| {
            rt.block_on(client.pull_checkpoint_step(
                Path::new(local_ckpt_root),
                run_id,
                branch,
                step,
            ))
        })
        .map_err(|e| PyRuntimeError::new_err(e.to_string()))
    }
}

// ---------------------------------------------------------------------------
// Phase 6: Multi-SM CUDA Fatbin Kernel Dispatcher (cuModuleLoadDataEx)
// ---------------------------------------------------------------------------

#[pyclass(name = "NativeGpuKernels")]
pub struct PyGpuKernels {
    kernels: Option<EpochForkGpuKernels>,
    stream: Option<CudaStream>,
}

impl Drop for PyGpuKernels {
    fn drop(&mut self) {
        let stream = self.stream.take();
        let kernels = self.kernels.take();
        if stream.is_some() || kernels.is_some() {
            let _gil = GilReleaseGuard::acquire_if_held();
            drop(stream);
            drop(kernels);
        }
    }
}

#[pymethods]
impl PyGpuKernels {
    #[new]
    #[pyo3(signature = (fatbin_path, device_ordinal=0))]
    pub fn new(py: Python<'_>, fatbin_path: &str, device_ordinal: i32) -> PyResult<Self> {
        let fatbin_owned = fatbin_path.to_string();
        let (kernels, stream) = py
            .allow_threads(move || -> Result<(EpochForkGpuKernels, CudaStream), CudaError> {
                let ctx = CudaContextHandle::retain_primary(device_ordinal)?;
                let kernels = EpochForkGpuKernels::load_from_file(Arc::clone(&ctx), &fatbin_owned)?;
                let stream = ctx.create_stream()?;
                Ok((kernels, stream))
            })
            .map_err(cuda_err_to_py)?;
        Ok(Self {
            kernels: Some(kernels),
            stream: Some(stream),
        })
    }

    pub fn unpack_u16_to_i64(
        &self,
        py: Python<'_>,
        src_ptr: u64,
        dst_ptr: u64,
        n: u64,
    ) -> PyResult<()> {
        let kernels = self
            .kernels
            .as_ref()
            .ok_or_else(|| PyRuntimeError::new_err("gpu kernels handle is closed"))?;
        let stream = self
            .stream
            .as_ref()
            .ok_or_else(|| PyRuntimeError::new_err("gpu stream handle is closed"))?;
        if n > 0 {
            let ctx = kernels.context();
            validate_gpu_ptr_range(ctx, "src_ptr", src_ptr, 2, n, 2)?;
            validate_gpu_ptr_range(ctx, "dst_ptr", dst_ptr, 8, n, 8)?;
        }
        py.allow_threads(|| {
            unsafe { kernels.unpack_u16_to_i64(stream, src_ptr, dst_ptr, n) }
                .and_then(|_| stream.synchronize())
        })
        .map_err(cuda_err_to_py)
    }

    pub fn build_varlen_positions(
        &self,
        py: Python<'_>,
        cu_seqlens_ptr: u64,
        n_docs: u32,
        out_pos_ptr: u64,
        out_slots_ptr: u64,
        total_tokens: u32,
    ) -> PyResult<()> {
        let kernels = self
            .kernels
            .as_ref()
            .ok_or_else(|| PyRuntimeError::new_err("gpu kernels handle is closed"))?;
        let stream = self
            .stream
            .as_ref()
            .ok_or_else(|| PyRuntimeError::new_err("gpu stream handle is closed"))?;
        if total_tokens > 0 {
            if n_docs == 0 {
                return Err(PyValueError::new_err(
                    "build_varlen_positions requires n_docs > 0 when total_tokens > 0",
                ));
            }
            if total_tokens > i32::MAX as u32 {
                return Err(PyValueError::new_err(format!(
                    "build_varlen_positions total_tokens ({total_tokens}) exceeds i32::MAX ({})",
                    i32::MAX
                )));
            }
            let ctx = kernels.context();
            validate_gpu_ptr_range(
                ctx,
                "cu_seqlens_ptr",
                cu_seqlens_ptr,
                4,
                (n_docs as u64) + 1,
                4,
            )?;
            validate_gpu_ptr_range(ctx, "out_pos_ptr", out_pos_ptr, 8, total_tokens as u64, 8)?;
            validate_gpu_ptr_range(
                ctx,
                "out_slots_ptr",
                out_slots_ptr,
                4,
                total_tokens as u64,
                4,
            )?;
        }
        py.allow_threads(|| {
            unsafe {
                kernels.build_varlen_positions(
                    stream,
                    cu_seqlens_ptr,
                    n_docs,
                    out_pos_ptr,
                    out_slots_ptr,
                    total_tokens,
                )
            }
            .and_then(|_| stream.synchronize())
        })
        .map_err(cuda_err_to_py)
    }

    pub fn tensor_checksum_u32(
        &self,
        py: Python<'_>,
        data_ptr: u64,
        n_u32: u64,
    ) -> PyResult<u64> {
        let kernels = self
            .kernels
            .as_ref()
            .ok_or_else(|| PyRuntimeError::new_err("gpu kernels handle is closed"))?;
        let stream = self
            .stream
            .as_ref()
            .ok_or_else(|| PyRuntimeError::new_err("gpu stream handle is closed"))?;
        if n_u32 > 0 {
            validate_gpu_ptr_range(kernels.context(), "data_ptr", data_ptr, 4, n_u32, 4)?;
        }
        py.allow_threads(|| unsafe { kernels.tensor_checksum_u32(stream, data_ptr, n_u32) })
            .map_err(cuda_err_to_py)
    }

    pub fn delta_encode_bf16_gpu(
        &self,
        py: Python<'_>,
        cur_ptr: u64,
        base_ptr: u64,
        out_hi_ptr: u64,
        out_lo_ptr: u64,
        n: u64,
    ) -> PyResult<()> {
        let kernels = self
            .kernels
            .as_ref()
            .ok_or_else(|| PyRuntimeError::new_err("gpu kernels handle is closed"))?;
        let stream = self
            .stream
            .as_ref()
            .ok_or_else(|| PyRuntimeError::new_err("gpu stream handle is closed"))?;
        if n > 0 {
            let ctx = kernels.context();
            validate_gpu_ptr_range(ctx, "cur_ptr", cur_ptr, 2, n, 2)?;
            validate_gpu_ptr_range(ctx, "base_ptr", base_ptr, 2, n, 2)?;
            validate_gpu_ptr_range(ctx, "out_hi_ptr", out_hi_ptr, 1, n, 1)?;
            validate_gpu_ptr_range(ctx, "out_lo_ptr", out_lo_ptr, 1, n, 1)?;
        }
        py.allow_threads(|| {
            unsafe {
                kernels.delta_encode_bf16_gpu(
                    stream,
                    cur_ptr,
                    base_ptr,
                    out_hi_ptr,
                    out_lo_ptr,
                    n,
                )
            }
            .and_then(|_| stream.synchronize())
        })
        .map_err(cuda_err_to_py)
    }

    pub fn delta_decode_bf16_gpu(
        &self,
        py: Python<'_>,
        in_hi_ptr: u64,
        in_lo_ptr: u64,
        base_ptr: u64,
        out_cur_ptr: u64,
        n: u64,
    ) -> PyResult<()> {
        let kernels = self
            .kernels
            .as_ref()
            .ok_or_else(|| PyRuntimeError::new_err("gpu kernels handle is closed"))?;
        let stream = self
            .stream
            .as_ref()
            .ok_or_else(|| PyRuntimeError::new_err("gpu stream handle is closed"))?;
        if n > 0 {
            let ctx = kernels.context();
            validate_gpu_ptr_range(ctx, "in_hi_ptr", in_hi_ptr, 1, n, 1)?;
            validate_gpu_ptr_range(ctx, "in_lo_ptr", in_lo_ptr, 1, n, 1)?;
            validate_gpu_ptr_range(ctx, "base_ptr", base_ptr, 2, n, 2)?;
            validate_gpu_ptr_range(ctx, "out_cur_ptr", out_cur_ptr, 2, n, 2)?;
        }
        py.allow_threads(|| {
            unsafe {
                kernels.delta_decode_bf16_gpu(
                    stream,
                    in_hi_ptr,
                    in_lo_ptr,
                    base_ptr,
                    out_cur_ptr,
                    n,
                )
            }
            .and_then(|_| stream.synchronize())
        })
        .map_err(cuda_err_to_py)
    }
}

#[pymodule]
fn _native(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyDlpackBuffer>()?;
    m.add_class::<PyBatch>()?;
    m.add_class::<PyDatasetStore>()?;
    m.add_class::<PyNativeDataLoader>()?;
    m.add_class::<PyNativeCheckpointer>()?;
    m.add_class::<PyRunTracker>()?;
    m.add_class::<PyHubServer>()?;
    m.add_class::<PyHubClient>()?;
    m.add_class::<PyGpuKernels>()?;
    m.add_function(wrap_pyfunction!(hw_info, m)?)?;
    m.add_function(wrap_pyfunction!(py_crc32c, m)?)?;
    m.add_function(wrap_pyfunction!(py_delta_encode_bf16, m)?)?;
    m.add_function(wrap_pyfunction!(py_delta_decode_bf16, m)?)?;
    m.add_function(wrap_pyfunction!(py_delta_encode_fp32, m)?)?;
    m.add_function(wrap_pyfunction!(py_delta_decode_fp32, m)?)?;
    m.add_function(wrap_pyfunction!(py_branch_run, m)?)?;
    m.add_function(wrap_pyfunction!(py_load_branch_spec, m)?)?;
    m.add_function(wrap_pyfunction!(py_export_blame_bundle, m)?)?;
    m.add_function(wrap_pyfunction!(py_load_blame_bundle, m)?)?;
    m.add_function(wrap_pyfunction!(py_wal_suspect_docs, m)?)?;
    m.add_function(wrap_pyfunction!(restore_checkpoint_readonly, m)?)?;
    m.add_function(wrap_pyfunction!(list_committed_steps_readonly, m)?)?;
    v2::register_v2_module(m)?;
    Ok(())
}
