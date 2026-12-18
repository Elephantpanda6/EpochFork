//! Native zero-dependency GGUF v3 reader and writer with strict bounds & alignment checks.
//!
//! Format (`ARCHITECTURE_CONTRACTS.md` §4 & GGUF v3 spec):
//! - `[0..4]`: magic `b"GGUF"`
//! - `[4..8]`: version `u32(3)` LE
//! - `[8..16]`: `tensor_count: u64` LE
//! - `[16..24]`: `metadata_kv_count: u64` LE
//! - metadata KV entries
//! - tensor info entries
//! - zero padding to `alignment` (default 32 bytes, or `"general.alignment"` `Uint32`)
//! - aligned raw little-endian tensor payloads

use crate::codecs::{CodecError, Dtype};
use epochfork_core::debug::{check_invariant, record_event};
use epochfork_core::{atomic_replace, unique_temp_path};
use std::collections::HashSet;
use std::fs::{self, File, OpenOptions};
use std::io::{self, BufReader, BufWriter, Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};

/// 4-byte GGUF file magic header.
pub const GGUF_MAGIC: &[u8; 4] = b"GGUF";
/// Supported GGUF format version.
pub const GGUF_VERSION_3: u32 = 3;
/// Default tensor alignment in bytes per GGUF v3 specification.
pub const GGUF_DEFAULT_ALIGNMENT: u64 = 32;

const MAX_GGUF_TENSORS: u64 = 1_000_000;
const MAX_GGUF_KV_COUNT: u64 = 1_000_000;
const MAX_GGUF_STRING_LEN: u64 = 64 * 1024 * 1024;
const MAX_GGUF_ARRAY_LEN: u64 = 1_000_000;
const MAX_GGUF_ARRAY_DEPTH: usize = 16;
const MAX_GGUF_DIMS: u32 = 16;
const MAX_GGUF_ALIGNMENT: u64 = 65_536;

// Official GGML tensor type IDs + EpochFork extended IDs for U8/FP8.
const GGML_TYPE_F32: u32 = 0;
const GGML_TYPE_F16: u32 = 1;
const GGML_TYPE_I8: u32 = 24;
const GGML_TYPE_BF16: u32 = 30;
const GGML_TYPE_EPFK_U8: u32 = 0x0001_0001;
const GGML_TYPE_EPFK_F8_E4M3: u32 = 0x0001_0002;
const GGML_TYPE_EPFK_F8_E5M2: u32 = 0x0001_0003;

// Official GGUF v3 metadata value type tags.
const GGUF_VAL_UINT8: u32 = 0;
const GGUF_VAL_INT8: u32 = 1;
const GGUF_VAL_UINT16: u32 = 2;
const GGUF_VAL_INT16: u32 = 3;
const GGUF_VAL_UINT32: u32 = 4;
const GGUF_VAL_INT32: u32 = 5;
const GGUF_VAL_FLOAT32: u32 = 6;
const GGUF_VAL_BOOL: u32 = 7;
const GGUF_VAL_STRING: u32 = 8;
const GGUF_VAL_ARRAY: u32 = 9;
const GGUF_VAL_UINT64: u32 = 10;
const GGUF_VAL_INT64: u32 = 11;
const GGUF_VAL_FLOAT64: u32 = 12;

/// Typed metadata value stored in a GGUF v3 header.
#[derive(Debug, Clone, PartialEq)]
pub enum GgufMetadataValue {
    Uint8(u8),
    Int8(i8),
    Uint16(u16),
    Int16(i16),
    Uint32(u32),
    Int32(i32),
    Float32(f32),
    Bool(bool),
    String(String),
    Array(Vec<GgufMetadataValue>),
    Uint64(u64),
    Int64(i64),
    Float64(f64),
}

impl GgufMetadataValue {
    fn type_id(&self) -> u32 {
        match self {
            Self::Uint8(_) => GGUF_VAL_UINT8,
            Self::Int8(_) => GGUF_VAL_INT8,
            Self::Uint16(_) => GGUF_VAL_UINT16,
            Self::Int16(_) => GGUF_VAL_INT16,
            Self::Uint32(_) => GGUF_VAL_UINT32,
            Self::Int32(_) => GGUF_VAL_INT32,
            Self::Float32(_) => GGUF_VAL_FLOAT32,
            Self::Bool(_) => GGUF_VAL_BOOL,
            Self::String(_) => GGUF_VAL_STRING,
            Self::Array(_) => GGUF_VAL_ARRAY,
            Self::Uint64(_) => GGUF_VAL_UINT64,
            Self::Int64(_) => GGUF_VAL_INT64,
            Self::Float64(_) => GGUF_VAL_FLOAT64,
        }
    }
}

/// Tensor descriptor stored in a GGUF v3 header.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GgufTensorInfo {
    pub name: String,
    pub dtype: Dtype,
    pub shape: Vec<u64>,
    /// Byte offset relative to [`GgufHeader::tensor_data_offset`].
    pub offset: u64,
    /// Exact tensor payload byte length (`product(shape) * dtype.elem_bytes()`).
    pub byte_len: u64,
}

/// Complete parsed GGUF v3 header.
#[derive(Debug, Clone, PartialEq)]
pub struct GgufHeader {
    pub version: u32,
    pub alignment: u64,
    /// File byte offset where the aligned tensor payload section begins.
    pub tensor_data_offset: u64,
    pub metadata: Vec<(String, GgufMetadataValue)>,
    pub tensors: Vec<GgufTensorInfo>,
}

fn dtype_to_ggml(dtype: Dtype) -> u32 {
    match dtype {
        Dtype::Fp32 => GGML_TYPE_F32,
        Dtype::Fp16 => GGML_TYPE_F16,
        Dtype::Int8 => GGML_TYPE_I8,
        Dtype::Bf16 => GGML_TYPE_BF16,
        Dtype::U8 => GGML_TYPE_EPFK_U8,
        Dtype::Fp8E4M3 => GGML_TYPE_EPFK_F8_E4M3,
        Dtype::Fp8E5M2 => GGML_TYPE_EPFK_F8_E5M2,
    }
}

fn ggml_to_dtype(id: u32) -> Result<Dtype, CodecError> {
    match id {
        GGML_TYPE_F32 => Ok(Dtype::Fp32),
        GGML_TYPE_F16 => Ok(Dtype::Fp16),
        GGML_TYPE_I8 => Ok(Dtype::Int8),
        GGML_TYPE_BF16 => Ok(Dtype::Bf16),
        GGML_TYPE_EPFK_U8 => Ok(Dtype::U8),
        GGML_TYPE_EPFK_F8_E4M3 => Ok(Dtype::Fp8E4M3),
        GGML_TYPE_EPFK_F8_E5M2 => Ok(Dtype::Fp8E5M2),
        other => Err(CodecError::Corrupt(format!(
            "unsupported GGML tensor type id {other}"
        ))),
    }
}

fn align_up(value: u64, alignment: u64) -> Result<u64, CodecError> {
    let rem = value % alignment;
    if rem == 0 {
        Ok(value)
    } else {
        value
            .checked_add(alignment - rem)
            .ok_or_else(|| CodecError::InvalidArg("GGUF alignment offset overflow".into()))
    }
}

fn validate_alignment(align: u64) -> Result<u64, CodecError> {
    if align == 0 || align > MAX_GGUF_ALIGNMENT || !align.is_power_of_two() {
        return Err(CodecError::InvalidArg(format!(
            "GGUF general.alignment {align} must be a power of 2 in 1..={MAX_GGUF_ALIGNMENT}"
        )));
    }
    Ok(align)
}

fn expected_gguf_bytes(dtype: Dtype, shape: &[u64]) -> Result<u64, CodecError> {
    let mut elems: u64 = 1;
    for &d in shape {
        elems = elems
            .checked_mul(d)
            .ok_or_else(|| CodecError::InvalidArg("GGUF tensor shape overflow".into()))?;
    }
    elems
        .checked_mul(dtype.elem_bytes() as u64)
        .ok_or_else(|| CodecError::InvalidArg("GGUF tensor byte size overflow".into()))
}

struct TempCleanupGuard {
    path: PathBuf,
    armed: bool,
}

impl TempCleanupGuard {
    fn new(path: PathBuf) -> Self {
        Self { path, armed: true }
    }
    fn disarm(&mut self) {
        self.armed = false;
    }
}

impl Drop for TempCleanupGuard {
    fn drop(&mut self) {
        if self.armed {
            let _ = fs::remove_file(&self.path);
        }
    }
}

fn create_unique_temp(dest: &Path, tag: &str) -> io::Result<(PathBuf, File)> {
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
        "failed to allocate unique temp file for GGUF write",
    ))
}

struct CountingWriter<W: Write> {
    inner: W,
    written: u64,
}

impl<W: Write> CountingWriter<W> {
    fn new(inner: W) -> Self {
        Self { inner, written: 0 }
    }

    fn write_bytes(&mut self, data: &[u8]) -> io::Result<()> {
        self.inner.write_all(data)?;
        self.written = self.written.saturating_add(data.len() as u64);
        Ok(())
    }

    fn write_zeros(&mut self, mut count: u64) -> io::Result<()> {
        const ZEROS: [u8; 256] = [0u8; 256];
        while count > 0 {
            let n = (count as usize).min(ZEROS.len());
            self.write_bytes(&ZEROS[..n])?;
            count -= n as u64;
        }
        Ok(())
    }

    fn write_gguf_str(&mut self, s: &str) -> Result<(), CodecError> {
        let bytes = s.as_bytes();
        if (bytes.len() as u64) > MAX_GGUF_STRING_LEN {
            return Err(CodecError::InvalidArg(format!(
                "GGUF string length {} exceeds {MAX_GGUF_STRING_LEN} bytes",
                bytes.len()
            )));
        }
        self.write_bytes(&(bytes.len() as u64).to_le_bytes())?;
        self.write_bytes(bytes)?;
        Ok(())
    }

    fn write_value(&mut self, val: &GgufMetadataValue, depth: usize) -> Result<(), CodecError> {
        if depth > MAX_GGUF_ARRAY_DEPTH {
            return Err(CodecError::InvalidArg(
                "GGUF metadata array exceeds maximum nesting depth".into(),
            ));
        }
        match val {
            GgufMetadataValue::Uint8(v) => self.write_bytes(&[*v])?,
            GgufMetadataValue::Int8(v) => self.write_bytes(&[*v as u8])?,
            GgufMetadataValue::Uint16(v) => self.write_bytes(&v.to_le_bytes())?,
            GgufMetadataValue::Int16(v) => self.write_bytes(&v.to_le_bytes())?,
            GgufMetadataValue::Uint32(v) => self.write_bytes(&v.to_le_bytes())?,
            GgufMetadataValue::Int32(v) => self.write_bytes(&v.to_le_bytes())?,
            GgufMetadataValue::Float32(v) => self.write_bytes(&v.to_le_bytes())?,
            GgufMetadataValue::Bool(v) => self.write_bytes(&[u8::from(*v)])?,
            GgufMetadataValue::String(s) => self.write_gguf_str(s)?,
            GgufMetadataValue::Uint64(v) => self.write_bytes(&v.to_le_bytes())?,
            GgufMetadataValue::Int64(v) => self.write_bytes(&v.to_le_bytes())?,
            GgufMetadataValue::Float64(v) => self.write_bytes(&v.to_le_bytes())?,
            GgufMetadataValue::Array(items) => {
                if (items.len() as u64) > MAX_GGUF_ARRAY_LEN {
                    return Err(CodecError::InvalidArg(format!(
                        "GGUF array length {} exceeds {MAX_GGUF_ARRAY_LEN}",
                        items.len()
                    )));
                }
                let elem_type = match items.first() {
                    Some(first) => first.type_id(),
                    None => GGUF_VAL_UINT8,
                };
                for item in items {
                    if item.type_id() != elem_type {
                        return Err(CodecError::InvalidArg(
                            "GGUF metadata array elements must all share the same value type"
                                .into(),
                        ));
                    }
                }
                self.write_bytes(&elem_type.to_le_bytes())?;
                self.write_bytes(&(items.len() as u64).to_le_bytes())?;
                for item in items {
                    self.write_value(item, depth + 1)?;
                }
            }
        }
        Ok(())
    }
}

/// Streams metadata and tensors atomically into a GGUF v3 file at `path`.
pub fn write_gguf_v3(
    path: impl AsRef<Path>,
    metadata: &[(String, GgufMetadataValue)],
    tensors: &[(&str, Dtype, &[u64], &[u8])],
) -> Result<(), CodecError> {
    let dest = path.as_ref();

    if (metadata.len() as u64) > MAX_GGUF_KV_COUNT {
        return Err(CodecError::InvalidArg(format!(
            "GGUF metadata count {} exceeds {MAX_GGUF_KV_COUNT}",
            metadata.len()
        )));
    }
    if (tensors.len() as u64) > MAX_GGUF_TENSORS {
        return Err(CodecError::InvalidArg(format!(
            "GGUF tensor count {} exceeds {MAX_GGUF_TENSORS}",
            tensors.len()
        )));
    }

    let mut seen_keys: HashSet<&str> = HashSet::with_capacity(metadata.len());
    let mut alignment = GGUF_DEFAULT_ALIGNMENT;
    for (k, v) in metadata {
        if k.is_empty() {
            return Err(CodecError::InvalidArg(
                "GGUF metadata key must not be empty".into(),
            ));
        }
        if !seen_keys.insert(k.as_str()) {
            return Err(CodecError::InvalidArg(format!(
                "duplicate GGUF metadata key '{k}'"
            )));
        }
        if k == "general.alignment" {
            match v {
                GgufMetadataValue::Uint32(a) => {
                    alignment = validate_alignment(*a as u64)?;
                }
                _ => {
                    return Err(CodecError::InvalidArg(
                        "GGUF 'general.alignment' must be a Uint32".into(),
                    ));
                }
            }
        }
    }

    let mut seen_tensors: HashSet<&str> = HashSet::with_capacity(tensors.len());
    let mut tensor_offsets = Vec::with_capacity(tensors.len());
    let mut rel_cursor: u64 = 0;

    for &(name, dtype, shape, bytes) in tensors {
        if name.is_empty() {
            return Err(CodecError::InvalidArg(
                "GGUF tensor name must not be empty".into(),
            ));
        }
        if !seen_tensors.insert(name) {
            return Err(CodecError::InvalidArg(format!(
                "duplicate GGUF tensor name '{name}'"
            )));
        }
        if shape.len() > MAX_GGUF_DIMS as usize {
            return Err(CodecError::InvalidArg(format!(
                "GGUF tensor '{name}' has {} dimensions (max {MAX_GGUF_DIMS})",
                shape.len()
            )));
        }
        let expected = expected_gguf_bytes(dtype, shape)?;
        if expected != bytes.len() as u64 {
            return Err(CodecError::InvalidArg(format!(
                "GGUF tensor '{name}' byte length {} != expected {expected}",
                bytes.len()
            )));
        }
        let aligned_off = align_up(rel_cursor, alignment)?;
        tensor_offsets.push(aligned_off);
        rel_cursor = aligned_off
            .checked_add(expected)
            .ok_or_else(|| CodecError::InvalidArg("GGUF tensor section offset overflow".into()))?;
    }

    let (tmp_path, file) = create_unique_temp(dest, "gguf")?;
    let mut guard = TempCleanupGuard::new(tmp_path.clone());
    let mut cw = CountingWriter::new(BufWriter::with_capacity(256 * 1024, file));

    // Header
    cw.write_bytes(GGUF_MAGIC)?;
    cw.write_bytes(&GGUF_VERSION_3.to_le_bytes())?;
    cw.write_bytes(&(tensors.len() as u64).to_le_bytes())?;
    cw.write_bytes(&(metadata.len() as u64).to_le_bytes())?;

    // Metadata KV pairs
    for (k, v) in metadata {
        cw.write_gguf_str(k)?;
        cw.write_bytes(&v.type_id().to_le_bytes())?;
        cw.write_value(v, 0)?;
    }

    // Tensor info descriptors
    for (idx, &(name, dtype, shape, _)) in tensors.iter().enumerate() {
        cw.write_gguf_str(name)?;
        cw.write_bytes(&(shape.len() as u32).to_le_bytes())?;
        for &dim in shape {
            cw.write_bytes(&dim.to_le_bytes())?;
        }
        cw.write_bytes(&dtype_to_ggml(dtype).to_le_bytes())?;
        cw.write_bytes(&tensor_offsets[idx].to_le_bytes())?;
    }

    // Pad header end to tensor data alignment boundary
    let tensor_data_offset = align_up(cw.written, alignment)?;
    cw.write_zeros(tensor_data_offset - cw.written)?;

    // Stream aligned tensor payloads
    let mut data_written: u64 = 0;
    for (idx, &(_, _, _, bytes)) in tensors.iter().enumerate() {
        let target_off = tensor_offsets[idx];
        if target_off > data_written {
            cw.write_zeros(target_off - data_written)?;
            data_written = target_off;
        }
        cw.write_bytes(bytes)?;
        data_written = data_written
            .checked_add(bytes.len() as u64)
            .ok_or_else(|| CodecError::InvalidArg("GGUF write size overflow".into()))?;
    }

    cw.inner.flush()?;
    let inner = cw
        .inner
        .into_inner()
        .map_err(|e| CodecError::Io(e.into_error()))?;
    inner.sync_all()?;
    drop(inner);

    atomic_replace(&tmp_path, dest)?;
    guard.disarm();

    record_event(
        "codec",
        "gguf_write",
        format!(
            "path={} kv={} tensors={} data_bytes={data_written}",
            dest.display(),
            metadata.len(),
            tensors.len()
        ),
        true,
    );
    Ok(())
}

struct BoundedReader<R: Read> {
    inner: R,
    pos: u64,
    total_len: u64,
}

impl<R: Read> BoundedReader<R> {
    fn new(inner: R, total_len: u64) -> Self {
        Self {
            inner,
            pos: 0,
            total_len,
        }
    }

    fn remaining(&self) -> u64 {
        self.total_len.saturating_sub(self.pos)
    }

    fn read_exact_checked(&mut self, buf: &mut [u8]) -> Result<(), CodecError> {
        if (buf.len() as u64) > self.remaining() {
            return Err(CodecError::Corrupt(format!(
                "unexpected EOF in GGUF header at offset {} (needed {} bytes, {} remaining)",
                self.pos,
                buf.len(),
                self.remaining()
            )));
        }
        self.inner.read_exact(buf)?;
        self.pos += buf.len() as u64;
        Ok(())
    }

    fn read_u8(&mut self) -> Result<u8, CodecError> {
        let mut b = [0u8; 1];
        self.read_exact_checked(&mut b)?;
        Ok(b[0])
    }

    fn read_u16(&mut self) -> Result<u16, CodecError> {
        let mut b = [0u8; 2];
        self.read_exact_checked(&mut b)?;
        Ok(u16::from_le_bytes(b))
    }

    fn read_u32(&mut self) -> Result<u32, CodecError> {
        let mut b = [0u8; 4];
        self.read_exact_checked(&mut b)?;
        Ok(u32::from_le_bytes(b))
    }

    fn read_u64(&mut self) -> Result<u64, CodecError> {
        let mut b = [0u8; 8];
        self.read_exact_checked(&mut b)?;
        Ok(u64::from_le_bytes(b))
    }

    fn read_gguf_str(&mut self) -> Result<String, CodecError> {
        let len = self.read_u64()?;
        if len > MAX_GGUF_STRING_LEN {
            return Err(CodecError::Corrupt(format!(
                "GGUF string length {len} exceeds {MAX_GGUF_STRING_LEN} byte cap"
            )));
        }
        if len > self.remaining() {
            return Err(CodecError::Corrupt(format!(
                "GGUF string length {len} exceeds remaining file bytes {}",
                self.remaining()
            )));
        }
        let mut buf = vec![0u8; len as usize];
        self.read_exact_checked(&mut buf)?;
        String::from_utf8(buf)
            .map_err(|e| CodecError::Corrupt(format!("GGUF string is not valid UTF-8: {e}")))
    }

    fn read_value(&mut self, type_id: u32, depth: usize) -> Result<GgufMetadataValue, CodecError> {
        if depth > MAX_GGUF_ARRAY_DEPTH {
            return Err(CodecError::Corrupt(
                "GGUF metadata array exceeds maximum nesting depth".into(),
            ));
        }
        match type_id {
            GGUF_VAL_UINT8 => Ok(GgufMetadataValue::Uint8(self.read_u8()?)),
            GGUF_VAL_INT8 => Ok(GgufMetadataValue::Int8(self.read_u8()? as i8)),
            GGUF_VAL_UINT16 => Ok(GgufMetadataValue::Uint16(self.read_u16()?)),
            GGUF_VAL_INT16 => Ok(GgufMetadataValue::Int16(self.read_u16()? as i16)),
            GGUF_VAL_UINT32 => Ok(GgufMetadataValue::Uint32(self.read_u32()?)),
            GGUF_VAL_INT32 => Ok(GgufMetadataValue::Int32(self.read_u32()? as i32)),
            GGUF_VAL_FLOAT32 => Ok(GgufMetadataValue::Float32(f32::from_bits(self.read_u32()?))),
            GGUF_VAL_BOOL => {
                let b = self.read_u8()?;
                match b {
                    0 => Ok(GgufMetadataValue::Bool(false)),
                    1 => Ok(GgufMetadataValue::Bool(true)),
                    other => Err(CodecError::Corrupt(format!(
                        "invalid GGUF bool byte {other} (expected 0 or 1)"
                    ))),
                }
            }
            GGUF_VAL_STRING => Ok(GgufMetadataValue::String(self.read_gguf_str()?)),
            GGUF_VAL_UINT64 => Ok(GgufMetadataValue::Uint64(self.read_u64()?)),
            GGUF_VAL_INT64 => Ok(GgufMetadataValue::Int64(self.read_u64()? as i64)),
            GGUF_VAL_FLOAT64 => Ok(GgufMetadataValue::Float64(f64::from_bits(self.read_u64()?))),
            GGUF_VAL_ARRAY => {
                let elem_type = self.read_u32()?;
                let count = self.read_u64()?;
                if count > MAX_GGUF_ARRAY_LEN {
                    return Err(CodecError::Corrupt(format!(
                        "GGUF array length {count} exceeds {MAX_GGUF_ARRAY_LEN}"
                    )));
                }
                let min_elem_bytes: u64 = match elem_type {
                    GGUF_VAL_UINT8 | GGUF_VAL_INT8 | GGUF_VAL_BOOL => 1,
                    GGUF_VAL_UINT16 | GGUF_VAL_INT16 => 2,
                    GGUF_VAL_UINT32 | GGUF_VAL_INT32 | GGUF_VAL_FLOAT32 => 4,
                    GGUF_VAL_UINT64 | GGUF_VAL_INT64 | GGUF_VAL_FLOAT64 | GGUF_VAL_STRING => 8,
                    GGUF_VAL_ARRAY => 12,
                    other => {
                        return Err(CodecError::Corrupt(format!(
                            "unknown GGUF array element type {other}"
                        )))
                    }
                };
                let min_total = count.saturating_mul(min_elem_bytes);
                if min_total > self.remaining() {
                    return Err(CodecError::Corrupt(format!(
                        "GGUF array of {count} elements exceeds remaining file bytes {}",
                        self.remaining()
                    )));
                }
                let mut items = Vec::with_capacity(count as usize);
                for _ in 0..count {
                    items.push(self.read_value(elem_type, depth + 1)?);
                }
                Ok(GgufMetadataValue::Array(items))
            }
            other => Err(CodecError::Corrupt(format!(
                "unknown GGUF metadata value type {other}"
            ))),
        }
    }
}

/// Reads and strictly validates a GGUF v3 file header (magic, version, bounded KV/tensor counts,
/// alignment, file bounds, and non-overlapping tensor ranges).
pub fn read_gguf_header(path: impl AsRef<Path>) -> Result<GgufHeader, CodecError> {
    let path = path.as_ref();
    let file = File::open(path)?;
    let file_len = file.metadata()?.len();
    if file_len < 24 {
        return Err(CodecError::Corrupt(format!(
            "GGUF file too short ({file_len} bytes < 24)"
        )));
    }

    let mut r = BoundedReader::new(BufReader::with_capacity(64 * 1024, file), file_len);

    let mut magic = [0u8; 4];
    r.read_exact_checked(&mut magic)?;
    if &magic != GGUF_MAGIC {
        return Err(CodecError::Corrupt(format!(
            "invalid GGUF magic {:?} (expected {:?})",
            magic, GGUF_MAGIC
        )));
    }

    let version = r.read_u32()?;
    if version != GGUF_VERSION_3 {
        return Err(CodecError::Corrupt(format!(
            "unsupported GGUF version {version} (expected {GGUF_VERSION_3})"
        )));
    }

    let tensor_count = r.read_u64()?;
    let kv_count = r.read_u64()?;

    if tensor_count > MAX_GGUF_TENSORS {
        return Err(CodecError::Corrupt(format!(
            "GGUF tensor_count {tensor_count} exceeds {MAX_GGUF_TENSORS}"
        )));
    }
    if kv_count > MAX_GGUF_KV_COUNT {
        return Err(CodecError::Corrupt(format!(
            "GGUF metadata_kv_count {kv_count} exceeds {MAX_GGUF_KV_COUNT}"
        )));
    }
    if kv_count.saturating_mul(12) > r.remaining() {
        return Err(CodecError::Corrupt(format!(
            "GGUF metadata_kv_count {kv_count} exceeds remaining file size"
        )));
    }
    if tensor_count.saturating_mul(24) > r.remaining() {
        return Err(CodecError::Corrupt(format!(
            "GGUF tensor_count {tensor_count} exceeds remaining file size"
        )));
    }

    let mut metadata = Vec::with_capacity(kv_count as usize);
    let mut seen_keys: HashSet<String> = HashSet::with_capacity(kv_count as usize);
    let mut alignment = GGUF_DEFAULT_ALIGNMENT;

    for _ in 0..kv_count {
        let key = r.read_gguf_str()?;
        if key.is_empty() {
            return Err(CodecError::Corrupt(
                "GGUF metadata key must not be empty".into(),
            ));
        }
        if !seen_keys.insert(key.clone()) {
            return Err(CodecError::Corrupt(format!(
                "duplicate GGUF metadata key '{key}'"
            )));
        }
        let val_type = r.read_u32()?;
        let val = r.read_value(val_type, 0)?;
        if key == "general.alignment" {
            match val {
                GgufMetadataValue::Uint32(a) => {
                    alignment = validate_alignment(a as u64)
                        .map_err(|e| CodecError::Corrupt(e.to_string()))?;
                }
                _ => {
                    return Err(CodecError::Corrupt(
                        "GGUF 'general.alignment' must be Uint32".into(),
                    ));
                }
            }
        }
        metadata.push((key, val));
    }

    let mut tensors = Vec::with_capacity(tensor_count as usize);
    let mut seen_tensors: HashSet<String> = HashSet::with_capacity(tensor_count as usize);
    for _ in 0..tensor_count {
        let name = r.read_gguf_str()?;
        if name.is_empty() {
            return Err(CodecError::Corrupt(
                "GGUF tensor name must not be empty".into(),
            ));
        }
        if !seen_tensors.insert(name.clone()) {
            return Err(CodecError::Corrupt(format!(
                "duplicate GGUF tensor name '{name}'"
            )));
        }
        let n_dims = r.read_u32()?;
        if n_dims > MAX_GGUF_DIMS {
            return Err(CodecError::Corrupt(format!(
                "GGUF tensor '{name}' n_dims {n_dims} exceeds {MAX_GGUF_DIMS}"
            )));
        }
        let mut shape = Vec::with_capacity(n_dims as usize);
        for _ in 0..n_dims {
            shape.push(r.read_u64()?);
        }
        let ggml_type = r.read_u32()?;
        let dtype = ggml_to_dtype(ggml_type)?;
        let offset = r.read_u64()?;
        let byte_len = expected_gguf_bytes(dtype, &shape)
            .map_err(|e| CodecError::Corrupt(format!("tensor '{name}': {e}")))?;

        tensors.push(GgufTensorInfo {
            name,
            dtype,
            shape,
            offset,
            byte_len,
        });
    }

    let tensor_data_offset = align_up(r.pos, alignment)
        .map_err(|e| CodecError::Corrupt(e.to_string()))?;
    if tensor_data_offset > file_len {
        return Err(CodecError::Corrupt(format!(
            "GGUF tensor_data_offset {tensor_data_offset} exceeds file length {file_len}"
        )));
    }
    let data_len = file_len - tensor_data_offset;

    let mut spans: Vec<(u64, u64, usize)> = Vec::with_capacity(tensors.len());
    for (idx, t) in tensors.iter().enumerate() {
        let end = t.offset.checked_add(t.byte_len).ok_or_else(|| {
            CodecError::Corrupt(format!("GGUF tensor '{}' offset + len overflow", t.name))
        })?;
        if end > data_len {
            return Err(CodecError::Corrupt(format!(
                "GGUF tensor '{}' range [{}..{end}] exceeds data section length {data_len}",
                t.name, t.offset
            )));
        }
        spans.push((t.offset, end, idx));
    }

    spans.sort_unstable_by_key(|&(s, e, _)| (s, e));
    for win in spans.windows(2) {
        let (_, prev_end, prev_idx) = win[0];
        let (cur_start, _, cur_idx) = win[1];
        if prev_end > cur_start {
            return Err(CodecError::Corrupt(format!(
                "GGUF overlapping tensor ranges between '{}' and '{}'",
                tensors[prev_idx].name, tensors[cur_idx].name
            )));
        }
    }

    record_event(
        "codec",
        "gguf_read_header",
        format!(
            "path={} kv={} tensors={} data_offset={tensor_data_offset}",
            path.display(),
            metadata.len(),
            tensors.len()
        ),
        true,
    );

    Ok(GgufHeader {
        version,
        alignment,
        tensor_data_offset,
        metadata,
        tensors,
    })
}

/// Streams raw little-endian tensor bytes for a validated [`GgufTensorInfo`] from `path`.
pub fn read_gguf_tensor_bytes(
    path: impl AsRef<Path>,
    header: &GgufHeader,
    info: &GgufTensorInfo,
) -> Result<Vec<u8>, CodecError> {
    let mut file = File::open(path.as_ref())?;
    let file_len = file.metadata()?.len();

    let expected = expected_gguf_bytes(info.dtype, &info.shape)?;
    if expected != info.byte_len {
        return Err(CodecError::Corrupt(format!(
            "GGUF tensor '{}' byte_len {} != expected {expected}",
            info.name, info.byte_len
        )));
    }
    let abs_start = header
        .tensor_data_offset
        .checked_add(info.offset)
        .ok_or_else(|| CodecError::Corrupt("GGUF absolute tensor offset overflow".into()))?;
    let abs_end = abs_start
        .checked_add(info.byte_len)
        .ok_or_else(|| CodecError::Corrupt("GGUF tensor end offset overflow".into()))?;
    if abs_end > file_len {
        return Err(CodecError::Corrupt(format!(
            "GGUF tensor '{}' range [{abs_start}..{abs_end}] exceeds file length {file_len}",
            info.name
        )));
    }

    let len = usize::try_from(info.byte_len).map_err(|_| {
        CodecError::Corrupt(format!(
            "GGUF tensor '{}' byte_len exceeds usize",
            info.name
        ))
    })?;

    file.seek(SeekFrom::Start(abs_start))?;
    let mut buf = vec![0u8; len];
    file.read_exact(&mut buf)?;

    check_invariant(
        "codec",
        buf.len() == len,
        "GGUF read buffer length mismatch",
    )
    .map_err(CodecError::Corrupt)?;
    Ok(buf)
}
