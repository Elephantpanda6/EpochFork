//! Waves 1–9 Native Rust PyO3 0.23 Bridge for EpochFork.
//!
//! Exposes high-throughput Rust/SIMD/CUDA v2 engines to Python via `epochfork._native`:
//! - Universal debug & deterministic failpoint bridge (`epochfork-core::debug`)
//! - Lossless ordered-float delta codecs v2, 8-bit blockwise quantization, BLAKE3 CAS,
//!   SafeTensors v1, and GGUF v3 interop (`epochfork-codec`)
//! - Live zero-rewind multi-domain curriculum mixer & Roaring quarantine (`epochfork-curriculum`)
//! - Exact N-dimensional distributed checkpoint resharding (`epochfork-dist-ckpt`)
//! - Policy-versioned RL replay buffer (GRPO) & anomaly blame (`epochfork-rl`)
//! - Adaptive multi-signal watchdogs, cross-rank divergence, SDC triage, & surgical unlearning
//!   (`epochfork-forensics`, `epochfork-lineage`)
//! - CUDA v2 fatbin kernel dispatcher (`epochfork-cuda::EpochForkGpuKernelsV2`)

use crate::{
    branch_spec_to_pydict, cuda_err_to_py, validate_component, validate_gpu_ptr_range,
    GilReleaseGuard,
};
use epochfork_codec::{
    decode_delta_bytes, dequantize_fp32_blockwise_i8, encode_delta_bytes,
    quantize_fp32_blockwise_i8, read_gguf_header, read_safetensor_bytes, read_safetensors_header,
    write_safetensors, CasBlobStore, CodecError, DeltaEncoding, Dtype, GgufMetadataValue,
    MAX_SAFETENSORS_HEADER_BYTES,
};
use epochfork_core::debug::{
    clear_all_failpoints, clear_failpoint, dump_diagnostics_json, json_escape, list_failpoints,
    register_failpoint, FailpointAction,
};
use epochfork_core::{atomic_replace, unique_temp_path, DomainStreamSpec};
use epochfork_cuda::{CudaContextHandle, CudaError, CudaStream, EpochForkGpuKernelsV2};
use epochfork_curriculum::{
    AnnealingSchedule, CurriculumConfig, CurriculumError, LiveCurriculumMixer, QuarantineSkipSet,
};
use epochfork_dist_ckpt::{
    execute_reshard_with_store, plan_reshard, BlobStore as DistBlobStore, DistCkptError,
    InMemoryBlobStore as DistInMemoryBlobStore, TensorShardSpec,
};
use epochfork_forensics::{
    detect_rank_divergence, AdaptiveMultiSignalWatchdog, ForensicsError, MockReplayOracle,
    MultiSignalWatchdogConfig, RankMetric, ReplayOutcome, SdcDiscriminator, SignalKind,
    SignalSample, TriageVerdict,
};
use epochfork_lineage::{
    execute_surgical_unlearn, plan_surgical_unlearn, LineageError, UnlearnPlan,
};
use epochfork_rl::{
    diagnose_rl_anomaly, normalize_grpo_advantages, CompletionSample, PolicyReplayBuffer,
    ReplayBufferConfig, RlAlgorithm, RlError, RolloutGroup,
};
use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyBool, PyBytes, PyDict, PyList};
use std::collections::{BTreeMap, HashMap, HashSet, VecDeque};
use std::fs::{self, File, OpenOptions};
use std::io::{self, BufWriter, Read, Write};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, OnceLock};

// ---------------------------------------------------------------------------
// Error Conversion Helpers
// ---------------------------------------------------------------------------

fn codec_err_to_py(e: CodecError) -> PyErr {
    match e {
        CodecError::InvalidArg(_) => PyValueError::new_err(e.to_string()),
        other => PyRuntimeError::new_err(other.to_string()),
    }
}

fn curriculum_err_to_py(e: CurriculumError) -> PyErr {
    match e {
        CurriculumError::InvalidConfig(_)
        | CurriculumError::Schedule(_)
        | CurriculumError::UnknownDomain(_)
        | CurriculumError::InvalidWeight { .. }
        | CurriculumError::NonPositiveWeightSum
        | CurriculumError::CursorMismatch(_) => PyValueError::new_err(e.to_string()),
        other => PyRuntimeError::new_err(other.to_string()),
    }
}

fn dist_ckpt_err_to_py(e: DistCkptError) -> PyErr {
    match e {
        DistCkptError::InvalidConfig(_)
        | DistCkptError::InvalidMesh(_)
        | DistCkptError::InvalidShard { .. }
        | DistCkptError::PathSafety(_)
        | DistCkptError::InconsistentTensorMeta { .. }
        | DistCkptError::ReshardPlanError { .. }
        | DistCkptError::ReshardCoverageGap { .. }
        | DistCkptError::ReshardOverlap { .. } => PyValueError::new_err(e.to_string()),
        other => PyRuntimeError::new_err(other.to_string()),
    }
}

fn rl_err_to_py(e: RlError) -> PyErr {
    match e {
        RlError::InvalidConfig(_) | RlError::InvalidRollout(_) => {
            PyValueError::new_err(e.to_string())
        }
        other => PyRuntimeError::new_err(other.to_string()),
    }
}

fn forensics_err_to_py(e: ForensicsError) -> PyErr {
    match e {
        ForensicsError::InvalidConfig(_) => PyValueError::new_err(e.to_string()),
        other => PyRuntimeError::new_err(other.to_string()),
    }
}

fn lineage_err_to_py(e: LineageError) -> PyErr {
    match e {
        LineageError::PathSafety(_) => PyValueError::new_err(e.to_string()),
        other => PyRuntimeError::new_err(other.to_string()),
    }
}

fn parse_dtype(dtype: &str) -> PyResult<Dtype> {
    Dtype::from_str_name(dtype)
        .ok_or_else(|| PyValueError::new_err(format!("unsupported dtype '{dtype}'")))
}

fn delta_encoding_to_str(enc: DeltaEncoding) -> &'static str {
    match enc {
        DeltaEncoding::IdenticalToBase => "identical_to_base",
        DeltaEncoding::RawZstd => "raw_zstd",
        DeltaEncoding::OrderedFloatDeltaZstd => "ordered_float_delta_zstd",
        DeltaEncoding::OrderedFloatZeroBaseZstd => "ordered_float_zero_base_zstd",
        DeltaEncoding::BytePlaneDeltaZstd => "byte_plane_delta_zstd",
        DeltaEncoding::Quantized8BitZstd => "quantized_8bit_zstd",
    }
}

fn parse_delta_encoding(s: &str) -> PyResult<DeltaEncoding> {
    match s.trim().to_ascii_lowercase().as_str() {
        "identical_to_base" => Ok(DeltaEncoding::IdenticalToBase),
        "raw_zstd" => Ok(DeltaEncoding::RawZstd),
        "ordered_float_delta_zstd" => Ok(DeltaEncoding::OrderedFloatDeltaZstd),
        "ordered_float_zero_base_zstd" => Ok(DeltaEncoding::OrderedFloatZeroBaseZstd),
        "byte_plane_delta_zstd" => Ok(DeltaEncoding::BytePlaneDeltaZstd),
        "quantized_8bit_zstd" => Ok(DeltaEncoding::Quantized8BitZstd),
        _ => Err(PyValueError::new_err(format!(
            "unsupported delta encoding '{s}'"
        ))),
    }
}

fn parse_hex_hash32(hash_hex: &str) -> PyResult<[u8; 32]> {
    let decoded = hex::decode(hash_hex.trim())
        .map_err(|e| PyValueError::new_err(format!("invalid BLAKE3 hex hash: {e}")))?;
    if decoded.len() != 32 {
        return Err(PyValueError::new_err(format!(
            "BLAKE3 hash must be 32 bytes (64 hex chars), got {} bytes",
            decoded.len()
        )));
    }
    let mut out = [0u8; 32];
    out.copy_from_slice(&decoded);
    Ok(out)
}

fn dtype_safetensors_token(dt: Dtype) -> &'static str {
    match dt {
        Dtype::Bf16 => "BF16",
        Dtype::Fp16 => "F16",
        Dtype::Fp32 => "F32",
        Dtype::Fp8E4M3 => "F8_E4M3",
        Dtype::Fp8E5M2 => "F8_E5M2",
        Dtype::Int8 => "I8",
        Dtype::U8 => "U8",
    }
}

fn parse_signal_kind(signal: &str) -> PyResult<SignalKind> {
    match signal.trim().to_ascii_lowercase().as_str() {
        "loss" => Ok(SignalKind::Loss),
        "grad_norm" | "gradnorm" => Ok(SignalKind::GradNorm),
        "moe_router_entropy" | "moerouterentropy" => Ok(SignalKind::MoeRouterEntropy),
        "moe_load_imbalance" | "moeloadimbalance" => Ok(SignalKind::MoeLoadImbalance),
        "moe_token_drop_rate" | "moetokendroprate" => Ok(SignalKind::MoeTokenDropRate),
        "moe_z_loss" | "moezloss" => Ok(SignalKind::MoeZLoss),
        "attention_max_logit" | "attentionmaxlogit" => Ok(SignalKind::AttentionMaxLogit),
        "param_update_ratio" | "paramupdateratio" => Ok(SignalKind::ParamUpdateRatio),
        "rl_kl_divergence" | "rlkldivergence" | "kl_divergence" | "kl" => {
            Ok(SignalKind::RlKlDivergence)
        }
        "rl_policy_entropy" | "rlpolicyentropy" | "policy_entropy" => {
            Ok(SignalKind::RlPolicyEntropy)
        }
        _ => Err(PyValueError::new_err(format!(
            "unsupported forensic signal '{signal}'"
        ))),
    }
}

// ---------------------------------------------------------------------------
// 1. Universal Debug & Failpoint Bridge (`epochfork-core::debug`)
// ---------------------------------------------------------------------------

fn failpoint_spec_registry() -> &'static Mutex<HashMap<String, String>> {
    static SPECS: OnceLock<Mutex<HashMap<String, String>>> = OnceLock::new();
    SPECS.get_or_init(|| Mutex::new(HashMap::new()))
}

#[pyfunction]
fn py_register_failpoint(name: &str, action_spec: &str) -> PyResult<()> {
    let trimmed_name = name.trim();
    if trimmed_name.is_empty() {
        return Err(PyValueError::new_err("failpoint name must not be empty"));
    }
    let trimmed_spec = action_spec.trim();
    let action = FailpointAction::parse(trimmed_spec).ok_or_else(|| {
        PyValueError::new_err(format!(
            "invalid failpoint action_spec '{action_spec}' (expected 'err:<msg>', 'panic:<msg>', 'delay_ms:<ms>', or 'after:<n>:<action>')"
        ))
    })?;
    register_failpoint(trimmed_name, action);
    let mut specs = failpoint_spec_registry()
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    specs.insert(trimmed_name.to_string(), trimmed_spec.to_string());
    Ok(())
}

#[pyfunction]
fn py_clear_failpoint(name: &str) {
    clear_failpoint(name);
    let mut specs = failpoint_spec_registry()
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    specs.remove(name);
}

#[pyfunction]
fn py_clear_all_failpoints() {
    clear_all_failpoints();
    let mut specs = failpoint_spec_registry()
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    specs.clear();
}

#[pyfunction]
fn py_list_failpoints() -> Vec<(String, String)> {
    let armed = list_failpoints();
    let specs = failpoint_spec_registry()
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    armed
        .into_iter()
        .map(|name| {
            let spec = specs
                .get(&name)
                .cloned()
                .unwrap_or_else(|| "armed".to_string());
            (name, spec)
        })
        .collect()
}

#[pyfunction]
fn py_dump_rust_diagnostics_json() -> String {
    dump_diagnostics_json()
}

// ---------------------------------------------------------------------------
// 2. Codec, Quantization, CAS, SafeTensors, & GGUF (`epochfork-codec`)
// ---------------------------------------------------------------------------

#[pyfunction]
#[pyo3(signature = (dtype, cur, base=None, zstd_level=3))]
fn py_encode_delta_v2<'py>(
    py: Python<'py>,
    dtype: &str,
    cur: &[u8],
    base: Option<&[u8]>,
    zstd_level: i32,
) -> PyResult<(String, Bound<'py, PyBytes>)> {
    let dt = parse_dtype(dtype)?;
    let (enc, compressed) = py
        .allow_threads(|| encode_delta_bytes(dt, cur, base, zstd_level))
        .map_err(codec_err_to_py)?;
    Ok((
        delta_encoding_to_str(enc).to_string(),
        PyBytes::new(py, &compressed),
    ))
}

#[pyfunction]
#[pyo3(signature = (dtype, encoding, compressed, base, expected_raw_len))]
fn py_decode_delta_v2<'py>(
    py: Python<'py>,
    dtype: &str,
    encoding: &str,
    compressed: &[u8],
    base: Option<&[u8]>,
    expected_raw_len: usize,
) -> PyResult<Bound<'py, PyBytes>> {
    let dt = parse_dtype(dtype)?;
    let enc = parse_delta_encoding(encoding)?;
    let decoded = py
        .allow_threads(|| decode_delta_bytes(dt, enc, compressed, base, expected_raw_len))
        .map_err(codec_err_to_py)?;
    Ok(PyBytes::new(py, &decoded))
}

#[pyfunction]
#[pyo3(signature = (raw, block_size=256))]
fn py_quantize_fp32_8bit<'py>(
    py: Python<'py>,
    raw: &[u8],
    block_size: usize,
) -> PyResult<Bound<'py, PyBytes>> {
    let out = py
        .allow_threads(|| quantize_fp32_blockwise_i8(raw, block_size))
        .map_err(codec_err_to_py)?;
    Ok(PyBytes::new(py, &out))
}

#[pyfunction]
fn py_dequantize_fp32_8bit<'py>(
    py: Python<'py>,
    quantized: &[u8],
    expected_raw_len: usize,
) -> PyResult<Bound<'py, PyBytes>> {
    let out = py
        .allow_threads(|| dequantize_fp32_blockwise_i8(quantized, expected_raw_len))
        .map_err(codec_err_to_py)?;
    Ok(PyBytes::new(py, &out))
}

#[pyclass(name = "NativeCasBlobStore")]
pub struct PyCasBlobStore {
    inner: CasBlobStore,
}

#[pymethods]
impl PyCasBlobStore {
    #[new]
    pub fn new(py: Python<'_>, root_dir: &str) -> PyResult<Self> {
        let root_owned = root_dir.to_string();
        let inner = py
            .allow_threads(|| CasBlobStore::open(&root_owned))
            .map_err(codec_err_to_py)?;
        Ok(Self { inner })
    }

    pub fn put_blob(&self, py: Python<'_>, data: &[u8]) -> PyResult<String> {
        let hash = py
            .allow_threads(|| self.inner.put_blob(data))
            .map_err(codec_err_to_py)?;
        Ok(hex::encode(hash))
    }

    pub fn get_blob<'py>(&self, py: Python<'py>, hash_hex: &str) -> PyResult<Bound<'py, PyBytes>> {
        let hash = parse_hex_hash32(hash_hex)?;
        let bytes = py
            .allow_threads(|| self.inner.get_blob(&hash))
            .map_err(codec_err_to_py)?;
        Ok(PyBytes::new(py, &bytes))
    }

    pub fn has_blob(&self, py: Python<'_>, hash_hex: &str) -> PyResult<bool> {
        let hash = parse_hex_hash32(hash_hex)?;
        Ok(py.allow_threads(|| self.inner.has_blob(&hash)))
    }

    pub fn pin_blob(&self, py: Python<'_>, hash_hex: &str, owner: &str) -> PyResult<()> {
        let hash = parse_hex_hash32(hash_hex)?;
        py.allow_threads(|| self.inner.pin_blob(&hash, owner))
            .map_err(codec_err_to_py)
    }

    pub fn unpin_owner(&self, py: Python<'_>, owner: &str) -> PyResult<usize> {
        py.allow_threads(|| self.inner.unpin_owner(owner))
            .map_err(codec_err_to_py)
    }

    pub fn gc_unreferenced(&self, py: Python<'_>) -> PyResult<usize> {
        py.allow_threads(|| self.inner.gc_unreferenced())
            .map_err(codec_err_to_py)
    }
}

// SafeTensors helpers (with optional `__metadata__` preservation)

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

fn create_temp_file_for(dest: &Path, tag: &str) -> io::Result<(PathBuf, File)> {
    if let Some(parent) = dest.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent)?;
        }
    }
    const MAX_RETRIES: usize = 16;
    let mut tmp = unique_temp_path(dest, tag);
    for attempt in 0..MAX_RETRIES {
        match OpenOptions::new().write(true).create_new(true).open(&tmp) {
            Ok(f) => return Ok((tmp, f)),
            Err(e) if e.kind() == io::ErrorKind::AlreadyExists && attempt + 1 < MAX_RETRIES => {
                tmp = unique_temp_path(dest, tag);
            }
            Err(e) => return Err(e),
        }
    }
    Err(io::Error::new(
        io::ErrorKind::AlreadyExists,
        "failed to allocate unique temp file",
    ))
}

fn write_safetensors_with_metadata(
    dest: &Path,
    tensors: &[(&str, Dtype, &[usize], &[u8])],
    metadata: &[(String, String)],
) -> Result<(), CodecError> {
    if metadata.is_empty() {
        return write_safetensors(dest, tensors);
    }

    let mut seen_meta: HashSet<&str> = HashSet::with_capacity(metadata.len());
    let mut header = String::with_capacity(128 + tensors.len() * 96 + metadata.len() * 48);
    header.push_str("{\"__metadata__\":{");
    for (idx, (k, v)) in metadata.iter().enumerate() {
        if !seen_meta.insert(k.as_str()) {
            return Err(CodecError::InvalidArg(format!(
                "duplicate SafeTensors __metadata__ key '{k}'"
            )));
        }
        if idx > 0 {
            header.push(',');
        }
        header.push('"');
        header.push_str(&json_escape(k));
        header.push_str("\":\"");
        header.push_str(&json_escape(v));
        header.push('"');
    }
    header.push('}');

    let mut seen_names: HashSet<&str> = HashSet::with_capacity(tensors.len());
    let mut cursor: u64 = 0;
    for &(name, dtype, shape, bytes) in tensors {
        if name.is_empty() {
            return Err(CodecError::InvalidArg(
                "SafeTensors tensor name must not be empty".into(),
            ));
        }
        if name == "__metadata__" {
            return Err(CodecError::InvalidArg(
                "SafeTensors tensor name cannot be reserved key '__metadata__'".into(),
            ));
        }
        if !seen_names.insert(name) {
            return Err(CodecError::InvalidArg(format!(
                "duplicate SafeTensors tensor name '{name}'"
            )));
        }
        let mut elems: u64 = 1;
        for &dim in shape {
            elems = elems
                .checked_mul(dim as u64)
                .ok_or_else(|| CodecError::InvalidArg("tensor shape element count overflow".into()))?;
        }
        let expected = elems
            .checked_mul(dtype.elem_bytes() as u64)
            .ok_or_else(|| CodecError::InvalidArg("tensor byte size overflow".into()))?;
        if expected != bytes.len() as u64 {
            return Err(CodecError::InvalidArg(format!(
                "tensor '{name}' byte length {} != expected {expected}",
                bytes.len()
            )));
        }
        let start = cursor;
        let end = start
            .checked_add(expected)
            .ok_or_else(|| CodecError::InvalidArg("SafeTensors data offset overflow".into()))?;
        cursor = end;

        header.push_str(",\"");
        header.push_str(&json_escape(name));
        header.push_str("\":{\"dtype\":\"");
        header.push_str(dtype_safetensors_token(dtype));
        header.push_str("\",\"shape\":[");
        for (di, &dim) in shape.iter().enumerate() {
            if di > 0 {
                header.push(',');
            }
            header.push_str(&dim.to_string());
        }
        header.push_str("],\"data_offsets\":[");
        header.push_str(&start.to_string());
        header.push(',');
        header.push_str(&end.to_string());
        header.push_str("]}");
    }
    header.push('}');

    let header_bytes = header.as_bytes();
    if (header_bytes.len() as u64) > MAX_SAFETENSORS_HEADER_BYTES {
        return Err(CodecError::InvalidArg(format!(
            "SafeTensors header length {} exceeds {MAX_SAFETENSORS_HEADER_BYTES} byte cap",
            header_bytes.len()
        )));
    }

    let (tmp_path, file) = create_temp_file_for(dest, "st")?;
    let mut guard = TempFileGuard::new(tmp_path.clone());
    let mut writer = BufWriter::with_capacity(256 * 1024, file);
    writer.write_all(&(header_bytes.len() as u64).to_le_bytes())?;
    writer.write_all(header_bytes)?;
    for &(_, _, _, bytes) in tensors {
        writer.write_all(bytes)?;
    }
    writer.flush()?;
    let inner = writer
        .into_inner()
        .map_err(|e| CodecError::Io(e.into_error()))?;
    inner.sync_all()?;
    drop(inner);
    atomic_replace(&tmp_path, dest)?;
    guard.disarm();
    Ok(())
}

/// Minimal read-only JSON scanner to extract `"__metadata__"` string-to-string pairs from a
/// SafeTensors header already validated by `epochfork_codec::read_safetensors_header`.
struct MetaJsonScanner<'a> {
    src: &'a str,
    bytes: &'a [u8],
    pos: usize,
}

impl<'a> MetaJsonScanner<'a> {
    fn new(src: &'a str) -> Self {
        Self {
            src,
            bytes: src.as_bytes(),
            pos: 0,
        }
    }

    fn skip_ws(&mut self) {
        while self.pos < self.bytes.len() {
            match self.bytes[self.pos] {
                b' ' | b'\t' | b'\r' | b'\n' => self.pos += 1,
                _ => break,
            }
        }
    }

    fn peek(&self) -> Option<u8> {
        self.bytes.get(self.pos).copied()
    }

    fn parse_hex4(&mut self) -> Result<u16, CodecError> {
        let slice = self
            .bytes
            .get(self.pos..self.pos + 4)
            .ok_or_else(|| CodecError::Corrupt("truncated \\uXXXX escape".into()))?;
        let mut val = 0u16;
        for &b in slice {
            let d = match b {
                b'0'..=b'9' => (b - b'0') as u16,
                b'a'..=b'f' => (b - b'a' + 10) as u16,
                b'A'..=b'F' => (b - b'A' + 10) as u16,
                _ => return Err(CodecError::Corrupt("invalid hex digit".into())),
            };
            val = (val << 4) | d;
        }
        self.pos += 4;
        Ok(val)
    }

    fn parse_string(&mut self) -> Result<String, CodecError> {
        self.skip_ws();
        if self.peek() != Some(b'"') {
            return Err(CodecError::Corrupt("expected JSON string".into()));
        }
        self.pos += 1;
        let mut out = String::new();
        while self.pos < self.bytes.len() {
            match self.bytes[self.pos] {
                b'"' => {
                    self.pos += 1;
                    return Ok(out);
                }
                b'\\' => {
                    self.pos += 1;
                    let esc = self
                        .peek()
                        .ok_or_else(|| CodecError::Corrupt("truncated JSON escape".into()))?;
                    self.pos += 1;
                    match esc {
                        b'"' => out.push('"'),
                        b'\\' => out.push('\\'),
                        b'/' => out.push('/'),
                        b'b' => out.push('\u{0008}'),
                        b'f' => out.push('\u{000C}'),
                        b'n' => out.push('\n'),
                        b'r' => out.push('\r'),
                        b't' => out.push('\t'),
                        b'u' => {
                            let code = self.parse_hex4()?;
                            if (0xD800..=0xDBFF).contains(&code) {
                                if self.bytes.get(self.pos..self.pos + 2) != Some(b"\\u") {
                                    return Err(CodecError::Corrupt("unpaired surrogate".into()));
                                }
                                self.pos += 2;
                                let low = self.parse_hex4()?;
                                if !(0xDC00..=0xDFFF).contains(&low) {
                                    return Err(CodecError::Corrupt("invalid low surrogate".into()));
                                }
                                let cp = 0x10000
                                    + (((code - 0xD800) as u32) << 10)
                                    + ((low - 0xDC00) as u32);
                                let ch = char::from_u32(cp)
                                    .ok_or_else(|| CodecError::Corrupt("invalid unicode".into()))?;
                                out.push(ch);
                            } else {
                                let ch = char::from_u32(code as u32)
                                    .ok_or_else(|| CodecError::Corrupt("invalid unicode".into()))?;
                                out.push(ch);
                            }
                        }
                        _ => return Err(CodecError::Corrupt("invalid JSON escape".into())),
                    }
                }
                _ => {
                    let ch = self.src[self.pos..]
                        .chars()
                        .next()
                        .ok_or_else(|| CodecError::Corrupt("unexpected EOF".into()))?;
                    out.push(ch);
                    self.pos += ch.len_utf8();
                }
            }
        }
        Err(CodecError::Corrupt("unterminated JSON string".into()))
    }

    fn skip_value(&mut self, depth: usize) -> Result<(), CodecError> {
        if depth > 64 {
            return Err(CodecError::Corrupt("JSON nesting limit exceeded".into()));
        }
        self.skip_ws();
        match self.peek() {
            Some(b'"') => {
                let _ = self.parse_string()?;
                Ok(())
            }
            Some(b'{') => {
                self.pos += 1;
                self.skip_ws();
                if self.peek() == Some(b'}') {
                    self.pos += 1;
                    return Ok(());
                }
                loop {
                    let _ = self.parse_string()?;
                    self.skip_ws();
                    if self.peek() != Some(b':') {
                        return Err(CodecError::Corrupt("expected ':'".into()));
                    }
                    self.pos += 1;
                    self.skip_value(depth + 1)?;
                    self.skip_ws();
                    match self.peek() {
                        Some(b',') => self.pos += 1,
                        Some(b'}') => {
                            self.pos += 1;
                            return Ok(());
                        }
                        _ => return Err(CodecError::Corrupt("expected ',' or '}'".into())),
                    }
                }
            }
            Some(b'[') => {
                self.pos += 1;
                self.skip_ws();
                if self.peek() == Some(b']') {
                    self.pos += 1;
                    return Ok(());
                }
                loop {
                    self.skip_value(depth + 1)?;
                    self.skip_ws();
                    match self.peek() {
                        Some(b',') => self.pos += 1,
                        Some(b']') => {
                            self.pos += 1;
                            return Ok(());
                        }
                        _ => return Err(CodecError::Corrupt("expected ',' or ']'".into())),
                    }
                }
            }
            Some(_) => {
                while let Some(b) = self.peek() {
                    if matches!(b, b',' | b'}' | b']' | b' ' | b'\t' | b'\r' | b'\n') {
                        break;
                    }
                    self.pos += 1;
                }
                Ok(())
            }
            None => Err(CodecError::Corrupt("unexpected EOF in JSON".into())),
        }
    }

    fn parse_string_object(&mut self) -> Result<Vec<(String, String)>, CodecError> {
        self.skip_ws();
        if self.peek() != Some(b'{') {
            return Err(CodecError::Corrupt("expected '{' for __metadata__".into()));
        }
        self.pos += 1;
        self.skip_ws();
        let mut pairs = Vec::new();
        if self.peek() == Some(b'}') {
            self.pos += 1;
            return Ok(pairs);
        }
        loop {
            let k = self.parse_string()?;
            self.skip_ws();
            if self.peek() != Some(b':') {
                return Err(CodecError::Corrupt("expected ':' in __metadata__".into()));
            }
            self.pos += 1;
            let v = self.parse_string()?;
            pairs.push((k, v));
            self.skip_ws();
            match self.peek() {
                Some(b',') => self.pos += 1,
                Some(b'}') => {
                    self.pos += 1;
                    return Ok(pairs);
                }
                _ => {
                    return Err(CodecError::Corrupt(
                        "expected ',' or '}' in __metadata__".into(),
                    ))
                }
            }
        }
    }

    fn extract_metadata(mut self) -> Result<Vec<(String, String)>, CodecError> {
        self.skip_ws();
        if self.peek() != Some(b'{') {
            return Err(CodecError::Corrupt("expected root JSON object".into()));
        }
        self.pos += 1;
        self.skip_ws();
        if self.peek() == Some(b'}') {
            return Ok(Vec::new());
        }
        loop {
            let key = self.parse_string()?;
            self.skip_ws();
            if self.peek() != Some(b':') {
                return Err(CodecError::Corrupt("expected ':' in root object".into()));
            }
            self.pos += 1;
            if key == "__metadata__" {
                return self.parse_string_object();
            }
            self.skip_value(1)?;
            self.skip_ws();
            match self.peek() {
                Some(b',') => self.pos += 1,
                Some(b'}') => return Ok(Vec::new()),
                _ => return Err(CodecError::Corrupt("expected ',' or '}'".into())),
            }
        }
    }
}

fn read_safetensors_metadata(path: &Path) -> Result<Vec<(String, String)>, CodecError> {
    let mut f = File::open(path)?;
    let mut len_buf = [0u8; 8];
    f.read_exact(&mut len_buf)?;
    let header_len = u64::from_le_bytes(len_buf);
    if header_len == 0 || header_len > MAX_SAFETENSORS_HEADER_BYTES {
        return Err(CodecError::Corrupt("SafeTensors header length invalid".into()));
    }
    let mut header_buf = vec![0u8; header_len as usize];
    f.read_exact(&mut header_buf)?;
    let header_str = std::str::from_utf8(&header_buf)
        .map_err(|e| CodecError::Corrupt(format!("SafeTensors header invalid UTF-8: {e}")))?;
    MetaJsonScanner::new(header_str).extract_metadata()
}

#[pyfunction]
#[pyo3(signature = (path, tensors, metadata=None))]
#[allow(clippy::type_complexity)]
fn py_write_safetensors(
    py: Python<'_>,
    path: &str,
    tensors: Vec<(String, String, Vec<usize>, Vec<u8>)>,
    metadata: Option<Vec<(String, String)>>,
) -> PyResult<()> {
    let mut parsed: Vec<(String, Dtype, Vec<usize>, Vec<u8>)> = Vec::with_capacity(tensors.len());
    for (name, dtype_s, shape, bytes) in tensors {
        let dt = parse_dtype(&dtype_s)?;
        parsed.push((name, dt, shape, bytes));
    }
    let path_owned = PathBuf::from(path);
    let meta = metadata.unwrap_or_default();
    py.allow_threads(move || {
        let specs: Vec<(&str, Dtype, &[usize], &[u8])> = parsed
            .iter()
            .map(|(n, dt, sh, b)| (n.as_str(), *dt, sh.as_slice(), b.as_slice()))
            .collect();
        write_safetensors_with_metadata(&path_owned, &specs, &meta)
    })
    .map_err(codec_err_to_py)
}

#[pyfunction]
fn py_read_safetensors<'py>(py: Python<'py>, path: &str) -> PyResult<Bound<'py, PyDict>> {
    let path_owned = PathBuf::from(path);
    let (meta, tensors) = py
        .allow_threads(move || -> Result<_, CodecError> {
            let entries = read_safetensors_header(&path_owned)?;
            let meta = read_safetensors_metadata(&path_owned)?;
            let mut loaded = Vec::with_capacity(entries.len());
            for entry in entries {
                let raw = read_safetensor_bytes(&path_owned, &entry)?;
                loaded.push((entry, raw));
            }
            Ok((meta, loaded))
        })
        .map_err(codec_err_to_py)?;

    let meta_dict = PyDict::new(py);
    for (k, v) in meta {
        meta_dict.set_item(k, v)?;
    }

    let tensors_dict = PyDict::new(py);
    for (entry, raw) in tensors {
        let td = PyDict::new(py);
        td.set_item("dtype", entry.dtype.as_str())?;
        td.set_item("shape", entry.shape)?;
        td.set_item("bytes", PyBytes::new(py, &raw))?;
        tensors_dict.set_item(entry.name, td)?;
    }

    let out = PyDict::new(py);
    out.set_item("metadata", meta_dict)?;
    out.set_item("tensors", tensors_dict)?;
    Ok(out)
}

fn gguf_value_to_py<'py>(
    py: Python<'py>,
    val: &GgufMetadataValue,
) -> PyResult<Bound<'py, PyAny>> {
    match val {
        GgufMetadataValue::Uint8(v) => match (*v).into_pyobject(py) {
            Ok(b) => Ok(b.into_any()),
            Err(never) => match never {},
        },
        GgufMetadataValue::Int8(v) => match (*v).into_pyobject(py) {
            Ok(b) => Ok(b.into_any()),
            Err(never) => match never {},
        },
        GgufMetadataValue::Uint16(v) => match (*v).into_pyobject(py) {
            Ok(b) => Ok(b.into_any()),
            Err(never) => match never {},
        },
        GgufMetadataValue::Int16(v) => match (*v).into_pyobject(py) {
            Ok(b) => Ok(b.into_any()),
            Err(never) => match never {},
        },
        GgufMetadataValue::Uint32(v) => match (*v).into_pyobject(py) {
            Ok(b) => Ok(b.into_any()),
            Err(never) => match never {},
        },
        GgufMetadataValue::Int32(v) => match (*v).into_pyobject(py) {
            Ok(b) => Ok(b.into_any()),
            Err(never) => match never {},
        },
        GgufMetadataValue::Float32(v) => match (*v as f64).into_pyobject(py) {
            Ok(b) => Ok(b.into_any()),
            Err(never) => match never {},
        },
        GgufMetadataValue::Bool(v) => Ok(PyBool::new(py, *v).to_owned().into_any()),
        GgufMetadataValue::String(s) => match s.as_str().into_pyobject(py) {
            Ok(b) => Ok(b.into_any()),
            Err(never) => match never {},
        },
        GgufMetadataValue::Uint64(v) => match (*v).into_pyobject(py) {
            Ok(b) => Ok(b.into_any()),
            Err(never) => match never {},
        },
        GgufMetadataValue::Int64(v) => match (*v).into_pyobject(py) {
            Ok(b) => Ok(b.into_any()),
            Err(never) => match never {},
        },
        GgufMetadataValue::Float64(v) => match (*v).into_pyobject(py) {
            Ok(b) => Ok(b.into_any()),
            Err(never) => match never {},
        },
        GgufMetadataValue::Array(items) => {
            let list = PyList::empty(py);
            for item in items {
                list.append(gguf_value_to_py(py, item)?)?;
            }
            Ok(list.into_any())
        }
    }
}

#[pyfunction]
fn py_read_gguf_metadata<'py>(py: Python<'py>, path: &str) -> PyResult<Bound<'py, PyDict>> {
    let path_owned = PathBuf::from(path);
    let hdr = py
        .allow_threads(move || read_gguf_header(&path_owned))
        .map_err(codec_err_to_py)?;

    let meta_dict = PyDict::new(py);
    for (k, v) in &hdr.metadata {
        meta_dict.set_item(k, gguf_value_to_py(py, v)?)?;
    }

    let tensors_list = PyList::empty(py);
    for t in &hdr.tensors {
        let td = PyDict::new(py);
        td.set_item("name", &t.name)?;
        td.set_item("dtype", t.dtype.as_str())?;
        td.set_item("shape", t.shape.clone())?;
        td.set_item("offset", t.offset)?;
        td.set_item("byte_len", t.byte_len)?;
        tensors_list.append(td)?;
    }

    let out = PyDict::new(py);
    out.set_item("version", hdr.version)?;
    out.set_item("alignment", hdr.alignment)?;
    out.set_item("tensor_data_offset", hdr.tensor_data_offset)?;
    out.set_item("metadata", meta_dict)?;
    out.set_item("tensors", tensors_list)?;
    Ok(out)
}

// ---------------------------------------------------------------------------
// 3. Live Zero-Rewind Multi-Domain Curriculum Mixer (`epochfork-curriculum`)
// ---------------------------------------------------------------------------

#[pyclass(name = "NativeCurriculumMixer")]
pub struct PyCurriculumMixer {
    inner: LiveCurriculumMixer,
    manual_override: bool,
}

#[pymethods]
impl PyCurriculumMixer {
    #[new]
    #[pyo3(signature = (domain_specs, seed=42, schedule_kind="constant", start_step=0, end_step=0, end_weights=None))]
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        domain_specs: Vec<(u16, u64, f64)>,
        seed: u64,
        schedule_kind: &str,
        start_step: u64,
        end_step: u64,
        end_weights: Option<Vec<(u16, f64)>>,
    ) -> PyResult<Self> {
        let domains: Vec<DomainStreamSpec> = domain_specs
            .iter()
            .map(|&(domain_id, doc_count, weight)| DomainStreamSpec {
                domain_id,
                doc_count,
                weight,
            })
            .collect();
        let start_weights: Vec<(u16, f64)> = domain_specs
            .iter()
            .map(|&(domain_id, _, weight)| (domain_id, weight))
            .collect();

        let schedule = match schedule_kind.trim().to_ascii_lowercase().as_str() {
            "constant" | "none" | "" => None,
            "linear" => {
                let ew = end_weights.unwrap_or_else(|| start_weights.clone());
                Some(AnnealingSchedule::Linear {
                    start_step,
                    end_step,
                    start_weights,
                    end_weights: ew,
                })
            }
            "cosine" => {
                let ew = end_weights.unwrap_or_else(|| start_weights.clone());
                Some(AnnealingSchedule::Cosine {
                    start_step,
                    end_step,
                    start_weights,
                    end_weights: ew,
                })
            }
            "stepped" => {
                let milestones = match end_weights {
                    Some(ew) if end_step > start_step => {
                        vec![(start_step, start_weights), (end_step, ew)]
                    }
                    _ => vec![(start_step, start_weights)],
                };
                Some(AnnealingSchedule::Stepped { milestones })
            }
            other => {
                return Err(PyValueError::new_err(format!(
                    "unsupported schedule_kind '{other}' (expected 'constant', 'linear', 'cosine', 'stepped', or 'none')"
                )));
            }
        };

        let cfg = CurriculumConfig {
            view_hash: [0u8; 32],
            seed,
            domains,
            schedule,
        };
        let inner = LiveCurriculumMixer::new(cfg, QuarantineSkipSet::new())
            .map_err(curriculum_err_to_py)?;
        Ok(Self {
            inner,
            manual_override: false,
        })
    }

    #[pyo3(signature = (step=0))]
    pub fn next_doc(&mut self, step: u64) -> PyResult<(u16, u64)> {
        if !self.manual_override {
            self.inner
                .apply_step_schedule(step)
                .map_err(curriculum_err_to_py)?;
        }
        let draw = self.inner.next_doc().map_err(curriculum_err_to_py)?;
        Ok((draw.domain_id, draw.global_doc_id))
    }

    pub fn update_weights(&mut self, weights: Vec<(u16, f64)>) -> PyResult<u32> {
        let ver = self
            .inner
            .apply_weights(&weights)
            .map_err(curriculum_err_to_py)?;
        self.manual_override = true;
        Ok(ver)
    }

    pub fn quarantine_docs(&mut self, doc_ids: Vec<u64>) -> usize {
        self.inner.quarantine_docs(&doc_ids)
    }

    pub fn cursor_cbor<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyBytes>> {
        let bytes = self
            .inner
            .cursor()
            .to_cbor()
            .map_err(curriculum_err_to_py)?;
        Ok(PyBytes::new(py, &bytes))
    }

    pub fn mix_version(&self) -> u32 {
        self.inner.mix_version()
    }

    pub fn active_weights(&self) -> Vec<(u16, f64)> {
        self.inner.active_weights().to_vec()
    }
}

// ---------------------------------------------------------------------------
// 4. Distributed N-D Checkpoint Resharding (`epochfork-dist-ckpt`)
// ---------------------------------------------------------------------------

#[pyfunction]
#[allow(clippy::type_complexity)]
fn py_execute_reshard_bytes<'py>(
    py: Python<'py>,
    tensor_name: &str,
    global_shape: Vec<usize>,
    dtype: &str,
    src_shards: Vec<(Vec<usize>, Vec<usize>, Vec<u8>)>,
    dst_specs: Vec<(Vec<usize>, Vec<usize>)>,
) -> PyResult<Vec<Bound<'py, PyBytes>>> {
    let dt = parse_dtype(dtype)?;
    let tname = tensor_name.to_string();

    let outputs = py
        .allow_threads(move || -> Result<Vec<Vec<u8>>, DistCkptError> {
            let store = DistInMemoryBlobStore::new();
            let mut src_shard_specs = Vec::with_capacity(src_shards.len());
            for (local_offset, local_shape, raw_bytes) in src_shards {
                let hash = store.put_blob(&raw_bytes)?;
                let spec = TensorShardSpec {
                    name: tname.clone(),
                    global_shape: global_shape.clone(),
                    local_offset,
                    local_shape,
                    dtype: dt,
                    placements: Vec::new(),
                    blob_hash: hash,
                    raw_blake3: hash,
                };
                spec.validate()?;
                let expected_len = spec.local_byte_len()?;
                if raw_bytes.len() != expected_len {
                    return Err(DistCkptError::InvalidShard {
                        name: tname.clone(),
                        reason: format!(
                            "source shard byte length {} != expected {expected_len}",
                            raw_bytes.len()
                        ),
                    });
                }
                src_shard_specs.push(spec);
            }

            let mut results = Vec::with_capacity(dst_specs.len());
            for (local_offset, local_shape) in dst_specs {
                let target_spec = TensorShardSpec {
                    name: tname.clone(),
                    global_shape: global_shape.clone(),
                    local_offset,
                    local_shape,
                    dtype: dt,
                    placements: Vec::new(),
                    blob_hash: [0u8; 32],
                    raw_blake3: [0u8; 32],
                };
                let plan = plan_reshard(&src_shard_specs, &target_spec)?;
                let bytes = execute_reshard_with_store(&plan, &store)?;
                results.push(bytes);
            }
            Ok(results)
        })
        .map_err(dist_ckpt_err_to_py)?;

    Ok(outputs.into_iter().map(|b| PyBytes::new(py, &b)).collect())
}

// ---------------------------------------------------------------------------
// 5. RL Post-Training Policy Replay Buffer & Blame (`epochfork-rl`)
// ---------------------------------------------------------------------------

#[pyclass(name = "NativePolicyReplayBuffer")]
pub struct PyPolicyReplayBuffer {
    inner: PolicyReplayBuffer,
    max_kl: f64,
    next_completion_id: u64,
    sample_counter: u64,
    observed_groups: VecDeque<RolloutGroup>,
    observed_cap: usize,
}

#[pymethods]
impl PyPolicyReplayBuffer {
    #[new]
    pub fn new(capacity: usize, max_policy_lag: u64, max_kl: f64) -> PyResult<Self> {
        let cfg = ReplayBufferConfig {
            max_groups: capacity,
            max_policy_staleness_steps: max_policy_lag,
            max_kl_divergence: max_kl,
            algorithm: RlAlgorithm::Grpo,
        };
        let inner = PolicyReplayBuffer::new(cfg).map_err(rl_err_to_py)?;
        let observed_cap = capacity.clamp(256, 65_536);
        Ok(Self {
            inner,
            max_kl,
            next_completion_id: 0,
            sample_counter: 0,
            observed_groups: VecDeque::with_capacity(observed_cap.min(1024)),
            observed_cap,
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub fn push_rollout(
        &mut self,
        prompt_id: u64,
        group_id: u64,
        policy_version: u64,
        reward: f64,
        kl_div: f64,
        tokens: Vec<u32>,
    ) -> PyResult<bool> {
        let completion_id = self.next_completion_id;
        self.next_completion_id = self.next_completion_id.wrapping_add(1);
        let cur_step = self.inner.current_policy_step().max(policy_version);

        let group = RolloutGroup {
            group_id,
            prompt_id,
            prompt_tokens: Vec::new(),
            policy_ckpt_step: policy_version,
            policy_branch: "main".to_string(),
            completions: vec![CompletionSample {
                completion_id,
                tokens,
                ref_logprobs: Vec::new(),
                old_logprobs: Vec::new(),
                verifier_reward: reward,
                advantage: 0.0,
                kl_divergence: kl_div,
            }],
            created_step: cur_step,
        };

        while self.observed_groups.len() >= self.observed_cap {
            self.observed_groups.pop_front();
        }
        self.observed_groups.push_back(group.clone());

        let outcome = self
            .inner
            .push_group(group, cur_step)
            .map_err(rl_err_to_py)?;
        Ok(outcome.is_admitted())
    }

    pub fn sample_grpo_batch<'py>(
        &mut self,
        py: Python<'py>,
        max_items: usize,
        current_policy_version: u64,
    ) -> PyResult<Vec<Bound<'py, PyDict>>> {
        self.inner.advance_policy_step(current_policy_version);

        // Compute group-relative GRPO advantages across all buffered rollouts sharing `group_id`.
        let mut grouped: BTreeMap<u64, RolloutGroup> = BTreeMap::new();
        for g in self.inner.groups() {
            grouped
                .entry(g.group_id)
                .and_modify(|agg| agg.completions.extend(g.completions.iter().cloned()))
                .or_insert_with(|| g.clone());
        }
        let mut adv_by_completion: HashMap<u64, f64> = HashMap::new();
        for agg in grouped.values_mut() {
            normalize_grpo_advantages(agg);
            for c in &agg.completions {
                adv_by_completion.insert(c.completion_id, c.advantage);
            }
        }

        self.sample_counter = self.sample_counter.wrapping_add(1);
        let sampled = self.inner.sample_groups(max_items, self.sample_counter);

        let mut out = Vec::with_capacity(sampled.len());
        for g in sampled {
            for c in g.completions {
                let adv = adv_by_completion
                    .get(&c.completion_id)
                    .copied()
                    .unwrap_or(c.advantage);
                let d = PyDict::new(py);
                d.set_item("prompt_id", g.prompt_id)?;
                d.set_item("group_id", g.group_id)?;
                d.set_item("policy_version", g.policy_ckpt_step)?;
                d.set_item("reward", c.verifier_reward)?;
                d.set_item("advantage", adv)?;
                d.set_item("kl_div", c.kl_divergence)?;
                d.set_item("tokens", c.tokens)?;
                out.push(d);
            }
        }
        Ok(out)
    }

    pub fn len(&self) -> usize {
        self.inner.len()
    }

    pub fn is_empty(&self) -> bool {
        self.inner.is_empty()
    }

    pub fn __len__(&self) -> usize {
        self.inner.len()
    }

    pub fn diagnose_anomaly<'py>(
        &self,
        py: Python<'py>,
        step: u64,
    ) -> PyResult<Bound<'py, PyDict>> {
        // Aggregate observed rollouts by (group_id, prompt_id, policy_ckpt_step) so multi-completion
        // groups are evaluated holistically by `diagnose_rl_anomaly`.
        let mut by_key: BTreeMap<(u64, u64, u64), RolloutGroup> = BTreeMap::new();
        for g in &self.observed_groups {
            let key = (g.group_id, g.prompt_id, g.policy_ckpt_step);
            by_key
                .entry(key)
                .and_modify(|agg| {
                    agg.created_step = agg.created_step.max(g.created_step);
                    agg.completions.extend(g.completions.iter().cloned());
                })
                .or_insert_with(|| g.clone());
        }
        let combined: Vec<RolloutGroup> = by_key.into_values().collect();
        let report_opt = diagnose_rl_anomaly(&combined, self.max_kl, 3.0);

        let d = PyDict::new(py);
        match report_opt {
            Some(rep) => {
                d.set_item("detected", true)?;
                d.set_item("anomaly", rep.anomaly.as_str())?;
                d.set_item("trigger_step", rep.trigger_step)?;
                d.set_item("suspect_prompt_ids", rep.suspect_prompt_ids)?;
                d.set_item("suspect_group_ids", rep.suspect_group_ids)?;
                d.set_item("recommended_rollback_step", rep.recommended_rollback_step)?;
                d.set_item("summary", rep.summary)?;
            }
            None => {
                d.set_item("detected", false)?;
                d.set_item("anomaly", py.None())?;
                d.set_item("trigger_step", step)?;
                d.set_item("suspect_prompt_ids", Vec::<u64>::new())?;
                d.set_item("suspect_group_ids", Vec::<u64>::new())?;
                d.set_item("recommended_rollback_step", step)?;
                d.set_item("summary", "healthy")?;
            }
        }
        Ok(d)
    }
}

// ---------------------------------------------------------------------------
// 6. Forensics & Surgical Unlearning (`epochfork-forensics`, `epochfork-lineage`)
// ---------------------------------------------------------------------------

#[pyclass(name = "NativeMultiSignalWatchdog")]
pub struct PyMultiSignalWatchdog {
    inner: AdaptiveMultiSignalWatchdog,
}

#[pymethods]
impl PyMultiSignalWatchdog {
    #[new]
    pub fn new() -> PyResult<Self> {
        let inner = AdaptiveMultiSignalWatchdog::new(MultiSignalWatchdogConfig::default())
            .map_err(forensics_err_to_py)?;
        Ok(Self { inner })
    }

    #[pyo3(signature = (step, signal, value, rank=None))]
    pub fn observe<'py>(
        &mut self,
        py: Python<'py>,
        step: u64,
        signal: &str,
        value: f64,
        rank: Option<usize>,
    ) -> PyResult<Vec<Bound<'py, PyDict>>> {
        let kind = parse_signal_kind(signal)?;
        let sample = SignalSample {
            step,
            signal: kind,
            value,
            rank,
        };
        let mut alerts = Vec::new();
        if let Some(alert) = self.inner.observe(&sample) {
            let d = PyDict::new(py);
            d.set_item("step", alert.step)?;
            d.set_item("signal", alert.signal.as_str())?;
            d.set_item("value", alert.value)?;
            d.set_item("expected_ewma", alert.expected_ewma)?;
            d.set_item("z_score", alert.z_score)?;
            d.set_item("rank", alert.rank)?;
            d.set_item("reason", alert.reason)?;
            alerts.push(d);
        }
        Ok(alerts)
    }
}

#[pyfunction]
#[pyo3(signature = (step, metrics, rel_threshold=0.05))]
#[allow(clippy::type_complexity)]
fn py_detect_rank_divergence<'py>(
    py: Python<'py>,
    step: u64,
    metrics: Vec<(usize, String, f64, f64, u64)>,
    rel_threshold: f64,
) -> PyResult<Option<Bound<'py, PyDict>>> {
    let rank_metrics: Vec<RankMetric> = metrics
        .into_iter()
        .map(|(rank, node_id, loss, grad_norm, output_checksum)| RankMetric {
            rank,
            node_id,
            loss,
            grad_norm,
            output_checksum,
        })
        .collect();

    let Some(report) = detect_rank_divergence(step, &rank_metrics, rel_threshold) else {
        return Ok(None);
    };

    let outliers = PyList::empty(py);
    for o in report.outlier_ranks {
        let od = PyDict::new(py);
        od.set_item("rank", o.rank)?;
        od.set_item("node_id", o.node_id)?;
        od.set_item("loss", o.loss)?;
        od.set_item("grad_norm", o.grad_norm)?;
        od.set_item("output_checksum", o.output_checksum)?;
        od.set_item("loss_rel_diff", o.loss_rel_diff)?;
        od.set_item("grad_rel_diff", o.grad_rel_diff)?;
        od.set_item("checksum_mismatch", o.checksum_mismatch)?;
        od.set_item("reason", o.reason)?;
        outliers.append(od)?;
    }

    let d = PyDict::new(py);
    d.set_item("step", report.step)?;
    d.set_item("median_loss", report.median_loss)?;
    d.set_item("median_grad_norm", report.median_grad_norm)?;
    d.set_item("majority_checksum", report.majority_checksum)?;
    d.set_item("outlier_ranks", outliers)?;
    Ok(Some(d))
}

#[pyfunction]
#[allow(clippy::too_many_arguments)]
fn py_triage_sdc<'py>(
    py: Python<'py>,
    step: u64,
    pre_ckpt_step: u64,
    doc_ids: Vec<u64>,
    suspect_node: &str,
    suspect_rank: usize,
    expected_checksum: u64,
    reproduced_spike: bool,
    replay_loss: f64,
    replay_grad_norm: f64,
    replay_checksum: u64,
    healthy_node_id: &str,
) -> PyResult<Bound<'py, PyDict>> {
    let oracle = MockReplayOracle::with_outcome(ReplayOutcome {
        reproduced_spike,
        replay_loss,
        replay_grad_norm,
        replay_checksum,
        healthy_node_id: healthy_node_id.to_string(),
    });
    let verdict = SdcDiscriminator::triage(
        step,
        pre_ckpt_step,
        &doc_ids,
        suspect_node,
        suspect_rank,
        expected_checksum,
        &oracle,
    )
    .map_err(forensics_err_to_py)?;

    let d = PyDict::new(py);
    match verdict {
        TriageVerdict::ToxicData {
            step,
            doc_ids,
            recommended_action,
        } => {
            d.set_item("verdict", "toxic_data")?;
            d.set_item("step", step)?;
            d.set_item("doc_ids", doc_ids)?;
            d.set_item("recommended_action", recommended_action)?;
        }
        TriageVerdict::HardwareSdc {
            step,
            suspect_node_id,
            suspect_rank,
            recommended_action,
        } => {
            d.set_item("verdict", "hardware_sdc")?;
            d.set_item("step", step)?;
            d.set_item("suspect_node_id", suspect_node_id)?;
            d.set_item("suspect_rank", suspect_rank)?;
            d.set_item("recommended_action", recommended_action)?;
        }
        TriageVerdict::Inconclusive { reason } => {
            d.set_item("verdict", "inconclusive")?;
            d.set_item("reason", reason)?;
        }
    }
    Ok(d)
}

fn unlearn_plan_to_pydict<'py>(
    py: Python<'py>,
    plan: UnlearnPlan,
) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new(py);
    d.set_item("run_id", plan.run_id)?;
    d.set_item("branch", plan.branch)?;
    d.set_item("tainted_doc_ids", plan.tainted_doc_ids)?;
    d.set_item("earliest_tainted_step", plan.earliest_tainted_step)?;
    d.set_item("clean_rollback_step", plan.clean_rollback_step)?;
    d.set_item("affected_docs_found", plan.affected_docs_found)?;
    d.set_item("wal_head_blake3_hex", plan.wal_head_blake3_hex)?;
    Ok(d)
}

#[pyfunction]
fn py_plan_surgical_unlearn<'py>(
    py: Python<'py>,
    ckpt_root: &str,
    store_root: &str,
    run_id: &str,
    branch: &str,
    tainted_docs: Vec<u64>,
) -> PyResult<Bound<'py, PyDict>> {
    let _ = store_root;
    validate_component("run_id", run_id)?;
    validate_component("branch", branch)?;
    let plan = py
        .allow_threads(|| {
            plan_surgical_unlearn(Path::new(ckpt_root), run_id, branch, &tainted_docs)
        })
        .map_err(lineage_err_to_py)?;
    unlearn_plan_to_pydict(py, plan)
}

#[pyfunction]
#[allow(clippy::too_many_arguments)]
fn py_execute_surgical_unlearn<'py>(
    py: Python<'py>,
    ckpt_root: &str,
    store_root: &str,
    run_id: &str,
    from_branch: &str,
    new_branch: &str,
    view_name: &str,
    tainted_docs: Vec<u64>,
) -> PyResult<Bound<'py, PyDict>> {
    validate_component("run_id", run_id)?;
    validate_component("from_branch", from_branch)?;
    validate_component("new_branch", new_branch)?;
    let (plan, spec) = py
        .allow_threads(|| {
            execute_surgical_unlearn(
                Path::new(ckpt_root),
                Path::new(store_root),
                run_id,
                from_branch,
                new_branch,
                view_name,
                &tainted_docs,
            )
        })
        .map_err(lineage_err_to_py)?;

    let out = PyDict::new(py);
    out.set_item("plan", unlearn_plan_to_pydict(py, plan)?)?;
    out.set_item("branch_spec", branch_spec_to_pydict(py, spec)?)?;
    Ok(out)
}

// ---------------------------------------------------------------------------
// 7. CUDA v2 Fatbin Kernel Dispatcher (`epochfork-cuda::EpochForkGpuKernelsV2`)
// ---------------------------------------------------------------------------

#[pyclass(name = "NativeGpuKernelsV2")]
pub struct PyGpuKernelsV2 {
    kernels: Option<EpochForkGpuKernelsV2>,
    stream: Option<CudaStream>,
}

impl Drop for PyGpuKernelsV2 {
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
impl PyGpuKernelsV2 {
    #[new]
    #[pyo3(signature = (fatbin_path, device_ordinal=0))]
    pub fn new(py: Python<'_>, fatbin_path: &str, device_ordinal: i32) -> PyResult<Self> {
        let fatbin_owned = fatbin_path.to_string();
        let (kernels, stream) = py
            .allow_threads(move || -> Result<(EpochForkGpuKernelsV2, CudaStream), CudaError> {
                let ctx = CudaContextHandle::retain_primary(device_ordinal)?;
                let kernels =
                    EpochForkGpuKernelsV2::load_from_file(Arc::clone(&ctx), &fatbin_owned)?;
                let stream = ctx.create_stream()?;
                Ok((kernels, stream))
            })
            .map_err(cuda_err_to_py)?;
        Ok(Self {
            kernels: Some(kernels),
            stream: Some(stream),
        })
    }

    pub fn close(&mut self, py: Python<'_>) {
        let stream = self.stream.take();
        let kernels = self.kernels.take();
        if stream.is_some() || kernels.is_some() {
            py.allow_threads(move || {
                drop(stream);
                drop(kernels);
            });
        }
    }

    pub fn unpack_u16_vec4_to_i64(
        &self,
        py: Python<'_>,
        src_ptr: u64,
        dst_ptr: u64,
        n: u64,
    ) -> PyResult<()> {
        let kernels = self
            .kernels
            .as_ref()
            .ok_or_else(|| PyRuntimeError::new_err("gpu kernels v2 handle is closed"))?;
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
            unsafe { kernels.unpack_u16_vec4_to_i64(stream, src_ptr, dst_ptr, n) }
                .and_then(|_| stream.synchronize())
        })
        .map_err(cuda_err_to_py)
    }

    pub fn unpack_u32_to_i64(
        &self,
        py: Python<'_>,
        src_ptr: u64,
        dst_ptr: u64,
        n: u64,
    ) -> PyResult<()> {
        let kernels = self
            .kernels
            .as_ref()
            .ok_or_else(|| PyRuntimeError::new_err("gpu kernels v2 handle is closed"))?;
        let stream = self
            .stream
            .as_ref()
            .ok_or_else(|| PyRuntimeError::new_err("gpu stream handle is closed"))?;
        if n > 0 {
            let ctx = kernels.context();
            validate_gpu_ptr_range(ctx, "src_ptr", src_ptr, 4, n, 4)?;
            validate_gpu_ptr_range(ctx, "dst_ptr", dst_ptr, 8, n, 8)?;
        }
        py.allow_threads(|| {
            unsafe { kernels.unpack_u32_to_i64(stream, src_ptr, dst_ptr, n) }
                .and_then(|_| stream.synchronize())
        })
        .map_err(cuda_err_to_py)
    }

    pub fn delta_encode_fp16_gpu(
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
            .ok_or_else(|| PyRuntimeError::new_err("gpu kernels v2 handle is closed"))?;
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
                kernels.delta_encode_fp16_gpu(stream, cur_ptr, base_ptr, out_hi_ptr, out_lo_ptr, n)
            }
            .and_then(|_| stream.synchronize())
        })
        .map_err(cuda_err_to_py)
    }

    pub fn delta_decode_fp16_gpu(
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
            .ok_or_else(|| PyRuntimeError::new_err("gpu kernels v2 handle is closed"))?;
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
                kernels.delta_decode_fp16_gpu(stream, in_hi_ptr, in_lo_ptr, base_ptr, out_cur_ptr, n)
            }
            .and_then(|_| stream.synchronize())
        })
        .map_err(cuda_err_to_py)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn delta_encode_fp32_gpu(
        &self,
        py: Python<'_>,
        cur_ptr: u64,
        base_ptr: u64,
        out_p3_ptr: u64,
        out_p2_ptr: u64,
        out_p1_ptr: u64,
        out_p0_ptr: u64,
        n: u64,
    ) -> PyResult<()> {
        let kernels = self
            .kernels
            .as_ref()
            .ok_or_else(|| PyRuntimeError::new_err("gpu kernels v2 handle is closed"))?;
        let stream = self
            .stream
            .as_ref()
            .ok_or_else(|| PyRuntimeError::new_err("gpu stream handle is closed"))?;
        if n > 0 {
            let ctx = kernels.context();
            validate_gpu_ptr_range(ctx, "cur_ptr", cur_ptr, 4, n, 4)?;
            validate_gpu_ptr_range(ctx, "base_ptr", base_ptr, 4, n, 4)?;
            validate_gpu_ptr_range(ctx, "out_p3_ptr", out_p3_ptr, 1, n, 1)?;
            validate_gpu_ptr_range(ctx, "out_p2_ptr", out_p2_ptr, 1, n, 1)?;
            validate_gpu_ptr_range(ctx, "out_p1_ptr", out_p1_ptr, 1, n, 1)?;
            validate_gpu_ptr_range(ctx, "out_p0_ptr", out_p0_ptr, 1, n, 1)?;
        }
        py.allow_threads(|| {
            unsafe {
                kernels.delta_encode_fp32_gpu(
                    stream, cur_ptr, base_ptr, out_p3_ptr, out_p2_ptr, out_p1_ptr, out_p0_ptr, n,
                )
            }
            .and_then(|_| stream.synchronize())
        })
        .map_err(cuda_err_to_py)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn delta_decode_fp32_gpu(
        &self,
        py: Python<'_>,
        in_p3_ptr: u64,
        in_p2_ptr: u64,
        in_p1_ptr: u64,
        in_p0_ptr: u64,
        base_ptr: u64,
        out_cur_ptr: u64,
        n: u64,
    ) -> PyResult<()> {
        let kernels = self
            .kernels
            .as_ref()
            .ok_or_else(|| PyRuntimeError::new_err("gpu kernels v2 handle is closed"))?;
        let stream = self
            .stream
            .as_ref()
            .ok_or_else(|| PyRuntimeError::new_err("gpu stream handle is closed"))?;
        if n > 0 {
            let ctx = kernels.context();
            validate_gpu_ptr_range(ctx, "in_p3_ptr", in_p3_ptr, 1, n, 1)?;
            validate_gpu_ptr_range(ctx, "in_p2_ptr", in_p2_ptr, 1, n, 1)?;
            validate_gpu_ptr_range(ctx, "in_p1_ptr", in_p1_ptr, 1, n, 1)?;
            validate_gpu_ptr_range(ctx, "in_p0_ptr", in_p0_ptr, 1, n, 1)?;
            validate_gpu_ptr_range(ctx, "base_ptr", base_ptr, 4, n, 4)?;
            validate_gpu_ptr_range(ctx, "out_cur_ptr", out_cur_ptr, 4, n, 4)?;
        }
        py.allow_threads(|| {
            unsafe {
                kernels.delta_decode_fp32_gpu(
                    stream,
                    in_p3_ptr,
                    in_p2_ptr,
                    in_p1_ptr,
                    in_p0_ptr,
                    base_ptr,
                    out_cur_ptr,
                    n,
                )
            }
            .and_then(|_| stream.synchronize())
        })
        .map_err(cuda_err_to_py)
    }

    pub fn delta_decode_fp8_gpu(
        &self,
        py: Python<'_>,
        in_delta_ptr: u64,
        base_ptr: u64,
        out_cur_ptr: u64,
        n: u64,
    ) -> PyResult<()> {
        let kernels = self
            .kernels
            .as_ref()
            .ok_or_else(|| PyRuntimeError::new_err("gpu kernels v2 handle is closed"))?;
        let stream = self
            .stream
            .as_ref()
            .ok_or_else(|| PyRuntimeError::new_err("gpu stream handle is closed"))?;
        if n > 0 {
            let ctx = kernels.context();
            validate_gpu_ptr_range(ctx, "in_delta_ptr", in_delta_ptr, 1, n, 1)?;
            validate_gpu_ptr_range(ctx, "base_ptr", base_ptr, 1, n, 1)?;
            validate_gpu_ptr_range(ctx, "out_cur_ptr", out_cur_ptr, 1, n, 1)?;
        }
        py.allow_threads(|| {
            unsafe {
                kernels.delta_decode_fp8_gpu(stream, in_delta_ptr, base_ptr, out_cur_ptr, n)
            }
            .and_then(|_| stream.synchronize())
        })
        .map_err(cuda_err_to_py)
    }
}

// ---------------------------------------------------------------------------
// Module Registration
// ---------------------------------------------------------------------------

pub fn register_v2_module(m: &Bound<'_, PyModule>) -> PyResult<()> {
    // Classes
    m.add_class::<PyCasBlobStore>()?;
    m.add_class::<PyCurriculumMixer>()?;
    m.add_class::<PyPolicyReplayBuffer>()?;
    m.add_class::<PyMultiSignalWatchdog>()?;
    m.add_class::<PyGpuKernelsV2>()?;

    // Debug bridge
    m.add_function(wrap_pyfunction!(py_register_failpoint, m)?)?;
    m.add_function(wrap_pyfunction!(py_clear_failpoint, m)?)?;
    m.add_function(wrap_pyfunction!(py_clear_all_failpoints, m)?)?;
    m.add_function(wrap_pyfunction!(py_list_failpoints, m)?)?;
    m.add_function(wrap_pyfunction!(py_dump_rust_diagnostics_json, m)?)?;

    // Codec & Interop
    m.add_function(wrap_pyfunction!(py_encode_delta_v2, m)?)?;
    m.add_function(wrap_pyfunction!(py_decode_delta_v2, m)?)?;
    m.add_function(wrap_pyfunction!(py_quantize_fp32_8bit, m)?)?;
    m.add_function(wrap_pyfunction!(py_dequantize_fp32_8bit, m)?)?;
    m.add_function(wrap_pyfunction!(py_write_safetensors, m)?)?;
    m.add_function(wrap_pyfunction!(py_read_safetensors, m)?)?;
    m.add_function(wrap_pyfunction!(py_read_gguf_metadata, m)?)?;

    // Distributed Checkpointing
    m.add_function(wrap_pyfunction!(py_execute_reshard_bytes, m)?)?;

    // Forensics & Surgical Unlearning
    m.add_function(wrap_pyfunction!(py_detect_rank_divergence, m)?)?;
    m.add_function(wrap_pyfunction!(py_triage_sdc, m)?)?;
    m.add_function(wrap_pyfunction!(py_plan_surgical_unlearn, m)?)?;
    m.add_function(wrap_pyfunction!(py_execute_surgical_unlearn, m)?)?;

    Ok(())
}
