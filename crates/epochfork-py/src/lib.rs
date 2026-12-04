mod dlpack;

use dlpack::PyDlpackBuffer;
use epochfork_core::{
    cpu_features, crc32c, delta_decode_bf16, delta_decode_fp32, delta_encode_bf16,
    delta_encode_fp32, StreamCursor,
};
use epochfork_cuda::CudaContextHandle;
use epochfork_pack::{DeviceMode, ElasticDataLoader, LoaderConfig, PackedBatch};
use epochfork_store::{DatasetStore, DocMeta, IngestOptions};
use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyBytes, PyDict};
use std::collections::HashSet;
use std::sync::Arc;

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
    pub fn new(root: &str) -> PyResult<Self> {
        let inner = DatasetStore::open_or_create(root)
            .map_err(|e| PyRuntimeError::new_err(e.to_string()))?;
        Ok(Self { inner })
    }

    #[pyo3(signature = (view_name, docs, domains=None, qualities=None, dedup_minhash=true, contamination_docs=None, shard_max_docs=100000))]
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
        let child = self
            .inner
            .create_derived_view(parent_view, new_view, &quarantine_doc_ids, min_quality)
            .map_err(|e| PyRuntimeError::new_err(e.to_string()))?;
        let d = PyDict::new(py);
        d.set_item("name", child.name)?;
        d.set_item("view_hash", hex::encode(child.view_hash))?;
        d.set_item("active_doc_count", child.active_doc_count)?;
        d.set_item("total_raw_docs", child.total_raw_docs)?;
        Ok(d)
    }

    pub fn verify_view(&self, view_name: &str) -> PyResult<u64> {
        let opened = self
            .inner
            .open_view(view_name)
            .map_err(|e| PyRuntimeError::new_err(e.to_string()))?;
        opened
            .verify_all_shards()
            .map_err(|e| PyRuntimeError::new_err(e.to_string()))?;
        Ok(opened.active_doc_count())
    }
}

#[pyclass(name = "NativeDataLoader")]
pub struct PyNativeDataLoader {
    loader: ElasticDataLoader,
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
        cursor_bytes=None
    ))]
    #[allow(clippy::too_many_arguments)]
    pub fn new(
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
    ) -> PyResult<Self> {
        let dev = if device == "cpu" {
            DeviceMode::Cpu
        } else if device == "cuda" {
            DeviceMode::Cuda(0)
        } else if let Some(rest) = device.strip_prefix("cuda:") {
            let ord: i32 = rest
                .parse()
                .map_err(|_| PyValueError::new_err(format!("invalid cuda device: {device}")))?;
            DeviceMode::Cuda(ord)
        } else {
            return Err(PyValueError::new_err(format!(
                "unsupported device '{device}' (expected 'cpu', 'cuda', or 'cuda:<idx>')"
            )));
        };

        let store = DatasetStore::open_or_create(store_root)
            .map_err(|e| PyRuntimeError::new_err(e.to_string()))?;
        let view = Arc::new(
            store
                .open_view(view_name)
                .map_err(|e| PyRuntimeError::new_err(e.to_string()))?,
        );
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
        };
        let loader = ElasticDataLoader::start(view, cfg, resume)
            .map_err(|e| PyRuntimeError::new_err(e.to_string()))?;
        Ok(Self { loader })
    }

    pub fn cursor_bytes<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyBytes>> {
        let bytes = self
            .loader
            .cursor()
            .to_cbor()
            .map_err(|e| PyRuntimeError::new_err(e.to_string()))?;
        Ok(PyBytes::new(py, &bytes))
    }

    pub fn next_batch(&mut self, py: Python<'_>) -> PyResult<Option<PyBatch>> {
        let next = py
            .allow_threads(|| self.loader.next_batch())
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

#[pyfunction]
fn hw_info<'py>(py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
    let feat = cpu_features();
    let d = PyDict::new(py);
    d.set_item("cpu_tier", feat.tier_name())?;
    d.set_item("sse42", feat.sse42())?;
    d.set_item("avx2", feat.avx2())?;
    d.set_item("avx512", feat.avx512())?;
    match CudaContextHandle::device_count() {
        Ok(count) if count > 0 => {
            let ctx = CudaContextHandle::retain_primary(0)
                .map_err(|e| PyRuntimeError::new_err(e.to_string()))?;
            d.set_item("cuda_available", true)?;
            d.set_item("cuda_device_count", count)?;
            d.set_item("cuda_device_name", ctx.info().name.clone())?;
            d.set_item("cuda_total_mib", ctx.info().total_mem_bytes / (1024 * 1024))?;
        }
        _ => {
            d.set_item("cuda_available", false)?;
            d.set_item("cuda_device_count", 0)?;
        }
    }
    Ok(d)
}

#[pyfunction]
fn py_crc32c(data: &[u8]) -> u32 {
    crc32c(0, data)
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
    let cur: Vec<u16> = cur_bytes
        .chunks_exact(2)
        .map(|c| u16::from_le_bytes([c[0], c[1]]))
        .collect();
    let base: Vec<u16> = base_bytes
        .chunks_exact(2)
        .map(|c| u16::from_le_bytes([c[0], c[1]]))
        .collect();
    let mut out = vec![0u8; cur_bytes.len()];
    delta_encode_bf16(&cur, &base, &mut out)
        .map_err(|e| PyRuntimeError::new_err(e.to_string()))?;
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
    let base: Vec<u16> = base_bytes
        .chunks_exact(2)
        .map(|c| u16::from_le_bytes([c[0], c[1]]))
        .collect();
    let mut cur = vec![0u16; base.len()];
    delta_decode_bf16(planes, &base, &mut cur)
        .map_err(|e| PyRuntimeError::new_err(e.to_string()))?;
    let mut out = Vec::with_capacity(base_bytes.len());
    for v in cur {
        out.extend_from_slice(&v.to_le_bytes());
    }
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
    let cur: Vec<u32> = cur_bytes
        .chunks_exact(4)
        .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect();
    let base: Vec<u32> = base_bytes
        .chunks_exact(4)
        .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect();
    let mut out = vec![0u8; cur_bytes.len()];
    delta_encode_fp32(&cur, &base, &mut out)
        .map_err(|e| PyRuntimeError::new_err(e.to_string()))?;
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
    let base: Vec<u32> = base_bytes
        .chunks_exact(4)
        .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect();
    let mut cur = vec![0u32; base.len()];
    delta_decode_fp32(planes, &base, &mut cur)
        .map_err(|e| PyRuntimeError::new_err(e.to_string()))?;
    let mut out = Vec::with_capacity(base_bytes.len());
    for v in cur {
        out.extend_from_slice(&v.to_le_bytes());
    }
    Ok(PyBytes::new(py, &out))
}

#[pymodule]
fn _native(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyDlpackBuffer>()?;
    m.add_class::<PyBatch>()?;
    m.add_class::<PyDatasetStore>()?;
    m.add_class::<PyNativeDataLoader>()?;
    m.add_function(wrap_pyfunction!(hw_info, m)?)?;
    m.add_function(wrap_pyfunction!(py_crc32c, m)?)?;
    m.add_function(wrap_pyfunction!(py_delta_encode_bf16, m)?)?;
    m.add_function(wrap_pyfunction!(py_delta_decode_bf16, m)?)?;
    m.add_function(wrap_pyfunction!(py_delta_encode_fp32, m)?)?;
    m.add_function(wrap_pyfunction!(py_delta_decode_fp32, m)?)?;
    Ok(())
}
