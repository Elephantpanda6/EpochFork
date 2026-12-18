//! Native zero-dependency streaming SafeTensors v1 reader and writer.
//!
//! Format:
//! - `[0..8]`: `header_len: u64` LE (strictly capped at 64 MiB)
//! - `[8..8 + header_len]`: UTF-8 JSON object mapping tensor names -> `{dtype, shape, data_offsets}`
//!   (plus optional `"__metadata__"` string-to-string object)
//! - `[8 + header_len..]`: contiguous little-endian tensor payloads

use crate::codecs::{CodecError, Dtype};
use epochfork_core::debug::{check_invariant, json_escape, record_event};
use epochfork_core::{atomic_replace, unique_temp_path};
use std::collections::HashSet;
use std::fs::{self, File, OpenOptions};
use std::io::{self, BufWriter, Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};

/// Strict 64 MiB cap on SafeTensors JSON header size to prevent OOM DoS.
pub const MAX_SAFETENSORS_HEADER_BYTES: u64 = 64 * 1024 * 1024;
const MAX_JSON_DEPTH: usize = 64;

/// Parsed descriptor for a single tensor in a SafeTensors v1 file.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SafeTensorEntry {
    pub name: String,
    pub dtype: Dtype,
    pub shape: Vec<usize>,
    /// `[start, end)` byte offsets relative to the start of the raw tensor data section.
    pub data_offsets: (u64, u64),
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

fn expected_tensor_bytes(dtype: Dtype, shape: &[usize]) -> Result<u64, CodecError> {
    let mut elems: u64 = 1;
    for &dim in shape {
        elems = elems
            .checked_mul(dim as u64)
            .ok_or_else(|| CodecError::InvalidArg("tensor shape element count overflow".into()))?;
    }
    elems
        .checked_mul(dtype.elem_bytes() as u64)
        .ok_or_else(|| CodecError::InvalidArg("tensor byte size overflow".into()))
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
        "failed to allocate unique temp file for safetensors write",
    ))
}

/// Streams a collection of tensors atomically into a SafeTensors v1 file at `path`.
pub fn write_safetensors(
    path: impl AsRef<Path>,
    tensors: &[(&str, Dtype, &[usize], &[u8])],
) -> Result<(), CodecError> {
    let dest = path.as_ref();
    let mut seen_names: HashSet<&str> = HashSet::with_capacity(tensors.len());
    let mut header = String::with_capacity(64 + tensors.len() * 96);
    header.push('{');

    let mut cursor: u64 = 0;
    for (idx, &(name, dtype, shape, bytes)) in tensors.iter().enumerate() {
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

        let expected = expected_tensor_bytes(dtype, shape)?;
        if expected != bytes.len() as u64 {
            return Err(CodecError::InvalidArg(format!(
                "tensor '{name}' byte length {} != expected {expected} for {:?} {:?}",
                bytes.len(),
                dtype,
                shape
            )));
        }

        let start = cursor;
        let end = start
            .checked_add(expected)
            .ok_or_else(|| CodecError::InvalidArg("SafeTensors data offset overflow".into()))?;
        cursor = end;

        if idx > 0 {
            header.push(',');
        }
        header.push('"');
        header.push_str(&json_escape(name));
        header.push_str("\":{\"dtype\":\"");
        header.push_str(dtype.safetensors_name());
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

    let (tmp_path, file) = create_unique_temp(dest, "st")?;
    let mut guard = TempCleanupGuard::new(tmp_path.clone());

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

    record_event(
        "codec",
        "safetensors_write",
        format!(
            "path={} tensors={} data_bytes={cursor}",
            dest.display(),
            tensors.len()
        ),
        true,
    );
    Ok(())
}

/// Reads and strictly validates a SafeTensors v1 file header (enforcing the 64 MiB header cap,
/// UTF-8 JSON validity, shape/dtype byte-length equality, file bounds, and non-overlapping offsets).
pub fn read_safetensors_header(path: impl AsRef<Path>) -> Result<Vec<SafeTensorEntry>, CodecError> {
    let path = path.as_ref();
    let mut file = File::open(path)?;
    let file_len = file.metadata()?.len();
    if file_len < 8 {
        return Err(CodecError::Corrupt(format!(
            "SafeTensors file too short ({file_len} bytes < 8)"
        )));
    }

    let mut len_buf = [0u8; 8];
    file.read_exact(&mut len_buf)?;
    let header_len = u64::from_le_bytes(len_buf);
    if header_len == 0 || header_len > MAX_SAFETENSORS_HEADER_BYTES {
        return Err(CodecError::Corrupt(format!(
            "SafeTensors header length {header_len} out of bounds (1..={MAX_SAFETENSORS_HEADER_BYTES})"
        )));
    }

    let data_start = 8u64
        .checked_add(header_len)
        .ok_or_else(|| CodecError::Corrupt("SafeTensors header offset overflow".into()))?;
    if data_start > file_len {
        return Err(CodecError::Corrupt(format!(
            "SafeTensors header extends past EOF ({data_start} > {file_len})"
        )));
    }
    let data_len = file_len - data_start;

    let mut header_buf = vec![0u8; header_len as usize];
    file.read_exact(&mut header_buf)?;
    let header_str = std::str::from_utf8(&header_buf)
        .map_err(|e| CodecError::Corrupt(format!("SafeTensors header is not valid UTF-8: {e}")))?;

    let root = JsonParser::new(header_str).parse_root_object()?;
    let mut entries = Vec::with_capacity(root.len());

    for (key, val) in root {
        if key == "__metadata__" {
            let meta_obj = match val {
                JsonValue::Object(pairs) => pairs,
                _ => {
                    return Err(CodecError::Corrupt(
                        "SafeTensors '__metadata__' must be a JSON object".into(),
                    ))
                }
            };
            for (mk, mv) in meta_obj {
                if !matches!(mv, JsonValue::String(_)) {
                    return Err(CodecError::Corrupt(format!(
                        "SafeTensors '__metadata__' key '{mk}' must map to a string"
                    )));
                }
            }
            continue;
        }

        if key.is_empty() {
            return Err(CodecError::Corrupt(
                "SafeTensors header contains empty tensor name".into(),
            ));
        }

        let fields = match val {
            JsonValue::Object(pairs) => pairs,
            _ => {
                return Err(CodecError::Corrupt(format!(
                    "SafeTensors entry '{key}' must be a JSON object"
                )))
            }
        };

        let mut dtype_opt: Option<Dtype> = None;
        let mut shape_opt: Option<Vec<usize>> = None;
        let mut offsets_opt: Option<(u64, u64)> = None;

        for (fk, fv) in fields {
            match fk.as_str() {
                "dtype" => {
                    let s = match fv {
                        JsonValue::String(s) => s,
                        _ => {
                            return Err(CodecError::Corrupt(format!(
                                "SafeTensors tensor '{key}' dtype must be a string"
                            )))
                        }
                    };
                    let dt = Dtype::from_str_name(&s).ok_or_else(|| {
                        CodecError::Corrupt(format!(
                            "SafeTensors tensor '{key}' has unsupported dtype '{s}'"
                        ))
                    })?;
                    dtype_opt = Some(dt);
                }
                "shape" => {
                    let arr = match fv {
                        JsonValue::Array(a) => a,
                        _ => {
                            return Err(CodecError::Corrupt(format!(
                                "SafeTensors tensor '{key}' shape must be an array"
                            )))
                        }
                    };
                    let mut dims = Vec::with_capacity(arr.len());
                    for item in arr {
                        let d_u64 = match item {
                            JsonValue::U64(v) => v,
                            _ => {
                                return Err(CodecError::Corrupt(format!(
                                    "SafeTensors tensor '{key}' shape dimension must be an unsigned integer"
                                )))
                            }
                        };
                        let d_usize = usize::try_from(d_u64).map_err(|_| {
                            CodecError::Corrupt(format!(
                                "SafeTensors tensor '{key}' shape dimension {d_u64} exceeds usize"
                            ))
                        })?;
                        dims.push(d_usize);
                    }
                    shape_opt = Some(dims);
                }
                "data_offsets" => {
                    let arr = match fv {
                        JsonValue::Array(a) => a,
                        _ => {
                            return Err(CodecError::Corrupt(format!(
                                "SafeTensors tensor '{key}' data_offsets must be an array"
                            )))
                        }
                    };
                    if arr.len() != 2 {
                        return Err(CodecError::Corrupt(format!(
                            "SafeTensors tensor '{key}' data_offsets must have exactly 2 elements"
                        )));
                    }
                    let start = match &arr[0] {
                        JsonValue::U64(v) => *v,
                        _ => {
                            return Err(CodecError::Corrupt(format!(
                                "SafeTensors tensor '{key}' start offset must be an unsigned integer"
                            )))
                        }
                    };
                    let end = match &arr[1] {
                        JsonValue::U64(v) => *v,
                        _ => {
                            return Err(CodecError::Corrupt(format!(
                                "SafeTensors tensor '{key}' end offset must be an unsigned integer"
                            )))
                        }
                    };
                    offsets_opt = Some((start, end));
                }
                _ => {}
            }
        }

        let dtype = dtype_opt.ok_or_else(|| {
            CodecError::Corrupt(format!("SafeTensors tensor '{key}' missing 'dtype'"))
        })?;
        let shape = shape_opt.ok_or_else(|| {
            CodecError::Corrupt(format!("SafeTensors tensor '{key}' missing 'shape'"))
        })?;
        let (start, end) = offsets_opt.ok_or_else(|| {
            CodecError::Corrupt(format!("SafeTensors tensor '{key}' missing 'data_offsets'"))
        })?;

        if start > end {
            return Err(CodecError::Corrupt(format!(
                "SafeTensors tensor '{key}' has inverted data_offsets [{start}, {end}]"
            )));
        }
        if end > data_len {
            return Err(CodecError::Corrupt(format!(
                "SafeTensors tensor '{key}' data_offsets [{start}, {end}] exceed data section length {data_len}"
            )));
        }

        let expected = expected_tensor_bytes(dtype, &shape)
            .map_err(|e| CodecError::Corrupt(format!("tensor '{key}': {e}")))?;
        if end - start != expected {
            return Err(CodecError::Corrupt(format!(
                "SafeTensors tensor '{key}' byte span {} != expected {expected}",
                end - start
            )));
        }

        entries.push(SafeTensorEntry {
            name: key,
            dtype,
            shape,
            data_offsets: (start, end),
        });
    }

    // Strict non-overlap verification across all tensor byte ranges.
    let mut spans: Vec<(u64, u64, usize)> = entries
        .iter()
        .enumerate()
        .map(|(i, e)| (e.data_offsets.0, e.data_offsets.1, i))
        .collect();
    spans.sort_unstable_by_key(|&(s, e, _)| (s, e));
    for win in spans.windows(2) {
        let (_, prev_end, prev_idx) = win[0];
        let (cur_start, _, cur_idx) = win[1];
        if prev_end > cur_start {
            return Err(CodecError::Corrupt(format!(
                "SafeTensors overlapping tensor ranges between '{}' and '{}'",
                entries[prev_idx].name, entries[cur_idx].name
            )));
        }
    }

    record_event(
        "codec",
        "safetensors_read_header",
        format!("path={} entries={}", path.display(), entries.len()),
        true,
    );
    Ok(entries)
}

/// Streams raw little-endian bytes for a single validated [`SafeTensorEntry`] from `path`.
pub fn read_safetensor_bytes(
    path: impl AsRef<Path>,
    entry: &SafeTensorEntry,
) -> Result<Vec<u8>, CodecError> {
    let mut file = File::open(path.as_ref())?;
    let file_len = file.metadata()?.len();
    if file_len < 8 {
        return Err(CodecError::Corrupt("SafeTensors file too short".into()));
    }

    let mut len_buf = [0u8; 8];
    file.read_exact(&mut len_buf)?;
    let header_len = u64::from_le_bytes(len_buf);
    if header_len == 0 || header_len > MAX_SAFETENSORS_HEADER_BYTES {
        return Err(CodecError::Corrupt(format!(
            "SafeTensors header length {header_len} exceeds cap"
        )));
    }
    let data_start = 8u64
        .checked_add(header_len)
        .ok_or_else(|| CodecError::Corrupt("SafeTensors data_start overflow".into()))?;
    if data_start > file_len {
        return Err(CodecError::Corrupt(
            "SafeTensors header extends past EOF".into(),
        ));
    }
    let data_len = file_len - data_start;

    let (start, end) = entry.data_offsets;
    if start > end || end > data_len {
        return Err(CodecError::Corrupt(format!(
            "SafeTensors entry '{}' offsets [{start}, {end}] out of bounds (data_len={data_len})",
            entry.name
        )));
    }
    let expected = expected_tensor_bytes(entry.dtype, &entry.shape)?;
    if end - start != expected {
        return Err(CodecError::Corrupt(format!(
            "SafeTensors entry '{}' span {} != expected {expected}",
            entry.name,
            end - start
        )));
    }

    let byte_len = usize::try_from(end - start).map_err(|_| {
        CodecError::Corrupt(format!(
            "SafeTensors entry '{}' byte length exceeds usize",
            entry.name
        ))
    })?;
    let abs_offset = data_start
        .checked_add(start)
        .ok_or_else(|| CodecError::Corrupt("SafeTensors seek offset overflow".into()))?;

    file.seek(SeekFrom::Start(abs_offset))?;
    let mut buf = vec![0u8; byte_len];
    file.read_exact(&mut buf)?;

    check_invariant(
        "codec",
        buf.len() == byte_len,
        "SafeTensors read buffer length mismatch",
    )
    .map_err(CodecError::Corrupt)?;
    Ok(buf)
}

// ---------------------------------------------------------------------------
// Minimal, strict, zero-dependency RFC 8259 JSON parser for SafeTensors headers
// ---------------------------------------------------------------------------

enum JsonValue {
    Null,
    Bool,
    U64(u64),
    Number,
    String(String),
    Array(Vec<JsonValue>),
    Object(Vec<(String, JsonValue)>),
}

struct JsonParser<'a> {
    src: &'a str,
    bytes: &'a [u8],
    pos: usize,
}

impl<'a> JsonParser<'a> {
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

    fn parse_root_object(mut self) -> Result<Vec<(String, JsonValue)>, CodecError> {
        self.skip_ws();
        let pairs = self.parse_object(0)?;
        self.skip_ws();
        if self.pos != self.bytes.len() {
            return Err(CodecError::Corrupt(format!(
                "trailing characters in SafeTensors JSON header at byte {}",
                self.pos
            )));
        }
        Ok(pairs)
    }

    fn parse_value(&mut self, depth: usize) -> Result<JsonValue, CodecError> {
        if depth > MAX_JSON_DEPTH {
            return Err(CodecError::Corrupt(
                "SafeTensors JSON header exceeds maximum nesting depth".into(),
            ));
        }
        self.skip_ws();
        match self.peek() {
            Some(b'{') => Ok(JsonValue::Object(self.parse_object(depth + 1)?)),
            Some(b'[') => Ok(JsonValue::Array(self.parse_array(depth + 1)?)),
            Some(b'"') => Ok(JsonValue::String(self.parse_string()?)),
            Some(b't') => {
                self.expect_literal(b"true")?;
                Ok(JsonValue::Bool)
            }
            Some(b'f') => {
                self.expect_literal(b"false")?;
                Ok(JsonValue::Bool)
            }
            Some(b'n') => {
                self.expect_literal(b"null")?;
                Ok(JsonValue::Null)
            }
            Some(b'-' | b'0'..=b'9') => self.parse_number(),
            Some(b) => Err(CodecError::Corrupt(format!(
                "unexpected byte 0x{b:02x} in SafeTensors JSON header at offset {}",
                self.pos
            ))),
            None => Err(CodecError::Corrupt(
                "unexpected EOF in SafeTensors JSON header".into(),
            )),
        }
    }

    fn expect_literal(&mut self, lit: &[u8]) -> Result<(), CodecError> {
        if self.bytes.get(self.pos..self.pos + lit.len()) == Some(lit) {
            self.pos += lit.len();
            Ok(())
        } else {
            Err(CodecError::Corrupt(format!(
                "invalid JSON literal at offset {}",
                self.pos
            )))
        }
    }

    fn parse_object(&mut self, depth: usize) -> Result<Vec<(String, JsonValue)>, CodecError> {
        if self.peek() != Some(b'{') {
            return Err(CodecError::Corrupt(format!(
                "expected '{{' at offset {}",
                self.pos
            )));
        }
        self.pos += 1;
        self.skip_ws();

        let mut pairs = Vec::new();
        let mut keys = HashSet::new();
        if self.peek() == Some(b'}') {
            self.pos += 1;
            return Ok(pairs);
        }

        loop {
            self.skip_ws();
            let key = self.parse_string()?;
            if !keys.insert(key.clone()) {
                return Err(CodecError::Corrupt(format!(
                    "duplicate JSON key '{key}' in SafeTensors header"
                )));
            }
            self.skip_ws();
            if self.peek() != Some(b':') {
                return Err(CodecError::Corrupt(format!(
                    "expected ':' after key '{key}' at offset {}",
                    self.pos
                )));
            }
            self.pos += 1;
            let val = self.parse_value(depth)?;
            pairs.push((key, val));
            self.skip_ws();
            match self.peek() {
                Some(b',') => {
                    self.pos += 1;
                }
                Some(b'}') => {
                    self.pos += 1;
                    return Ok(pairs);
                }
                _ => {
                    return Err(CodecError::Corrupt(format!(
                        "expected ',' or '}}' in JSON object at offset {}",
                        self.pos
                    )))
                }
            }
        }
    }

    fn parse_array(&mut self, depth: usize) -> Result<Vec<JsonValue>, CodecError> {
        if self.peek() != Some(b'[') {
            return Err(CodecError::Corrupt(format!(
                "expected '[' at offset {}",
                self.pos
            )));
        }
        self.pos += 1;
        self.skip_ws();

        let mut items = Vec::new();
        if self.peek() == Some(b']') {
            self.pos += 1;
            return Ok(items);
        }

        loop {
            let val = self.parse_value(depth)?;
            items.push(val);
            self.skip_ws();
            match self.peek() {
                Some(b',') => {
                    self.pos += 1;
                }
                Some(b']') => {
                    self.pos += 1;
                    return Ok(items);
                }
                _ => {
                    return Err(CodecError::Corrupt(format!(
                        "expected ',' or ']' in JSON array at offset {}",
                        self.pos
                    )))
                }
            }
        }
    }

    fn parse_hex4(&mut self) -> Result<u16, CodecError> {
        let slice = self.bytes.get(self.pos..self.pos + 4).ok_or_else(|| {
            CodecError::Corrupt("truncated \\uXXXX escape in SafeTensors JSON header".into())
        })?;
        let mut val: u16 = 0;
        for &b in slice {
            let digit = match b {
                b'0'..=b'9' => (b - b'0') as u16,
                b'a'..=b'f' => (b - b'a' + 10) as u16,
                b'A'..=b'F' => (b - b'A' + 10) as u16,
                _ => {
                    return Err(CodecError::Corrupt(
                        "invalid hex digit in \\uXXXX escape".into(),
                    ))
                }
            };
            val = (val << 4) | digit;
        }
        self.pos += 4;
        Ok(val)
    }

    fn parse_string(&mut self) -> Result<String, CodecError> {
        if self.peek() != Some(b'"') {
            return Err(CodecError::Corrupt(format!(
                "expected '\"' at offset {}",
                self.pos
            )));
        }
        self.pos += 1;
        let mut out = String::new();

        while self.pos < self.bytes.len() {
            let b = self.bytes[self.pos];
            match b {
                b'"' => {
                    self.pos += 1;
                    return Ok(out);
                }
                b'\\' => {
                    self.pos += 1;
                    let esc = self.peek().ok_or_else(|| {
                        CodecError::Corrupt("truncated escape in JSON string".into())
                    })?;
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
                                    return Err(CodecError::Corrupt(
                                        "unpaired high UTF-16 surrogate in JSON string".into(),
                                    ));
                                }
                                self.pos += 2;
                                let low = self.parse_hex4()?;
                                if !(0xDC00..=0xDFFF).contains(&low) {
                                    return Err(CodecError::Corrupt(
                                        "invalid low UTF-16 surrogate in JSON string".into(),
                                    ));
                                }
                                let cp = 0x10000
                                    + (((code - 0xD800) as u32) << 10)
                                    + ((low - 0xDC00) as u32);
                                let ch = char::from_u32(cp).ok_or_else(|| {
                                    CodecError::Corrupt("invalid Unicode scalar value".into())
                                })?;
                                out.push(ch);
                            } else if (0xDC00..=0xDFFF).contains(&code) {
                                return Err(CodecError::Corrupt(
                                    "unpaired low UTF-16 surrogate in JSON string".into(),
                                ));
                            } else {
                                let ch = char::from_u32(code as u32).ok_or_else(|| {
                                    CodecError::Corrupt("invalid Unicode scalar value".into())
                                })?;
                                out.push(ch);
                            }
                        }
                        other => {
                            return Err(CodecError::Corrupt(format!(
                                "invalid JSON string escape '\\{}'",
                                other as char
                            )))
                        }
                    }
                }
                c if c < 0x20 => {
                    return Err(CodecError::Corrupt(format!(
                        "unescaped control byte 0x{c:02x} in JSON string"
                    )));
                }
                _ => {
                    let ch = self.src[self.pos..].chars().next().ok_or_else(|| {
                        CodecError::Corrupt("unexpected EOF in JSON string".into())
                    })?;
                    out.push(ch);
                    self.pos += ch.len_utf8();
                }
            }
        }

        Err(CodecError::Corrupt(
            "unterminated JSON string in SafeTensors header".into(),
        ))
    }

    fn parse_number(&mut self) -> Result<JsonValue, CodecError> {
        let start = self.pos;
        let is_neg = if self.peek() == Some(b'-') {
            self.pos += 1;
            true
        } else {
            false
        };

        match self.peek() {
            Some(b'0') => {
                self.pos += 1;
            }
            Some(b'1'..=b'9') => {
                self.pos += 1;
                while matches!(self.peek(), Some(b'0'..=b'9')) {
                    self.pos += 1;
                }
            }
            _ => {
                return Err(CodecError::Corrupt(format!(
                    "invalid JSON number at offset {start}"
                )))
            }
        }

        let mut is_float = false;
        if self.peek() == Some(b'.') {
            is_float = true;
            self.pos += 1;
            if !matches!(self.peek(), Some(b'0'..=b'9')) {
                return Err(CodecError::Corrupt(format!(
                    "expected digit after '.' in JSON number at offset {}",
                    self.pos
                )));
            }
            while matches!(self.peek(), Some(b'0'..=b'9')) {
                self.pos += 1;
            }
        }
        if matches!(self.peek(), Some(b'e' | b'E')) {
            is_float = true;
            self.pos += 1;
            if matches!(self.peek(), Some(b'+' | b'-')) {
                self.pos += 1;
            }
            if !matches!(self.peek(), Some(b'0'..=b'9')) {
                return Err(CodecError::Corrupt(format!(
                    "expected digit in JSON exponent at offset {}",
                    self.pos
                )));
            }
            while matches!(self.peek(), Some(b'0'..=b'9')) {
                self.pos += 1;
            }
        }

        let slice = &self.src[start..self.pos];
        if !is_neg && !is_float {
            if let Ok(v) = slice.parse::<u64>() {
                return Ok(JsonValue::U64(v));
            }
        }
        let parsed: f64 = slice.parse().map_err(|_| {
            CodecError::Corrupt(format!("unparseable JSON number '{slice}'"))
        })?;
        if !parsed.is_finite() {
            return Err(CodecError::Corrupt(format!(
                "non-finite JSON number '{slice}'"
            )));
        }
        Ok(JsonValue::Number)
    }
}
