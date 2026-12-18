//! Native zero-external-crate streaming dataset readers for EpochFork ingest:
//! - [`JsonlTokenReader`]: Plain and Zstd-compressed `.jsonl`/`.jsonl.zst` with a pure-Rust JSON parser.
//! - [`WebDatasetTarReader`]: POSIX ustar `.tar` / `.tar.zst` streaming reader grouping multimodal samples by key stem.
//! - [`MegatronBinIdxReader`]: Native Megatron-LM `.idx` (`MMIDIDX\x00\x00`) + `.bin` (`u16`/`i32`/`u32`) reader.
//! - [`ColumnarBatchReader`]: Arrow/Parquet-compatible [`ColumnarBatch`] adapter + CRC32C-verified `EPCOL\x01\x00\x00` reader.
//! - [`InMemoryRecordStream`]: Deterministic in-memory mock [`RecordStream`] for unit & fault-injection tests.

use crate::IngestError;
use epochfork_core::crc32c;
use serde::{Deserialize, Serialize};
use std::collections::VecDeque;
use std::fs::File;
use std::io::{BufRead, BufReader, Cursor, Read, Seek, SeekFrom, Write};
use std::path::Path;

/// Zstandard frame magic bytes (`0xFD2FB528` little-endian).
const ZSTD_MAGIC: [u8; 4] = [0x28, 0xB5, 0x2F, 0xFD];

/// Domain-separated magic header for EpochFork native binary columnar streams (`EPCOL` v1).
pub const EPCOL_MAGIC: [u8; 8] = *b"EPCOL\x01\x00\x00";

/// Megatron-LM IndexedDataset `.idx` magic header.
pub const MEGATRON_IDX_MAGIC: [u8; 9] = *b"MMIDIDX\x00\x00";

/// Upper bound on any single framed EPCOL batch payload (256 MiB zip-bomb / OOM guard).
const MAX_EPCOL_BATCH_BYTES: usize = 256 * 1024 * 1024;

/// Upper bound on any single tar entry payload (512 MiB guard).
const MAX_TAR_ENTRY_BYTES: u64 = 512 * 1024 * 1024;

/// Standard multimodal MIME tags used by [`WebDatasetTarReader`] and `.epfk` v2 shards.
pub const MIME_TAG_JPEG: u16 = 1;
pub const MIME_TAG_PNG: u16 = 2;
pub const MIME_TAG_WEBP: u16 = 3;
pub const MIME_TAG_WAV: u16 = 4;
pub const MIME_TAG_MP3: u16 = 5;
pub const MIME_TAG_FLAC: u16 = 6;
pub const MIME_TAG_MP4: u16 = 7;
pub const MIME_TAG_BIN: u16 = 8;

/// Normalized multimodal / SFT / DPO ingest record produced by all [`RecordStream`] readers.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct IngestRecord {
    pub tokens: Vec<u32>,
    pub loss_mask_bits: Option<Vec<u8>>,
    pub group_id: Option<u64>,
    pub group_role: u8,
    pub media_blobs: Vec<(u16, Vec<u8>)>,
    pub domain_id: u16,
    pub quality_score: f32,
}

impl IngestRecord {
    /// Creates a minimal token-only [`IngestRecord`] with default metadata (`domain_id = 0`, `quality_score = 1.0`).
    pub fn from_tokens(tokens: Vec<u32>) -> Self {
        Self {
            tokens,
            loss_mask_bits: None,
            group_id: None,
            group_role: 0,
            media_blobs: Vec::new(),
            domain_id: 0,
            quality_score: 1.0,
        }
    }
}

/// Unified streaming record source trait consumed by [`crate::pipeline::StreamingIngestPipeline`].
pub trait RecordStream: Send {
    fn next_record(&mut self) -> Result<Option<IngestRecord>, IngestError>;
}

// ============================================================================
// Shared Zstd Auto-Detect Reader Wrapper
// ============================================================================

struct PrependReader {
    prefix: [u8; 4],
    pos: usize,
    len: usize,
    inner: Box<dyn Read + Send>,
}

impl Read for PrependReader {
    fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
        if self.pos < self.len {
            let avail = self.len - self.pos;
            let n = avail.min(buf.len());
            buf[..n].copy_from_slice(&self.prefix[self.pos..self.pos + n]);
            self.pos += n;
            return Ok(n);
        }
        self.inner.read(buf)
    }
}

/// Peeks up to 4 bytes and transparently wraps Zstd-compressed streams in a streaming decoder.
fn auto_decompress_reader(mut inner: Box<dyn Read + Send>) -> Result<Box<dyn Read + Send>, IngestError> {
    let mut prefix = [0u8; 4];
    let mut len = 0usize;
    while len < 4 {
        let n = inner.read(&mut prefix[len..])?;
        if n == 0 {
            break;
        }
        len += n;
    }
    let replay = PrependReader {
        prefix,
        pos: 0,
        len,
        inner,
    };
    if len == 4 && prefix == ZSTD_MAGIC {
        let dec = zstd::stream::read::Decoder::new(replay)?;
        Ok(Box::new(dec))
    } else {
        Ok(Box::new(replay))
    }
}

// ============================================================================
// Pure-Rust JSONL Parser & JsonlTokenReader
// ============================================================================

struct JsonScanner<'a> {
    bytes: &'a [u8],
    pos: usize,
}

impl<'a> JsonScanner<'a> {
    fn new(input: &'a str) -> Self {
        Self {
            bytes: input.as_bytes(),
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

    fn expect_byte(&mut self, expected: u8) -> Result<(), IngestError> {
        self.skip_ws();
        match self.peek() {
            Some(b) if b == expected => {
                self.pos += 1;
                Ok(())
            }
            Some(other) => Err(IngestError::Parse(format!(
                "expected '{}' at byte {}, found '{}'",
                expected as char, self.pos, other as char
            ))),
            None => Err(IngestError::Parse(format!(
                "unexpected EOF expecting '{}' at byte {}",
                expected as char, self.pos
            ))),
        }
    }

    fn parse_string(&mut self) -> Result<String, IngestError> {
        self.expect_byte(b'"')?;
        let mut out = String::new();
        while self.pos < self.bytes.len() {
            let b = self.bytes[self.pos];
            self.pos += 1;
            match b {
                b'"' => return Ok(out),
                b'\\' => {
                    if self.pos >= self.bytes.len() {
                        return Err(IngestError::Parse("unterminated JSON string escape".into()));
                    }
                    let esc = self.bytes[self.pos];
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
                            if self.pos + 4 > self.bytes.len() {
                                return Err(IngestError::Parse("truncated \\uXXXX escape".into()));
                            }
                            let hex_str = std::str::from_utf8(&self.bytes[self.pos..self.pos + 4])
                                .map_err(|_| IngestError::Parse("invalid UTF-8 in \\u escape".into()))?;
                            let code = u16::from_str_radix(hex_str, 16)
                                .map_err(|_| IngestError::Parse(format!("invalid hex escape \\u{hex_str}")))?;
                            self.pos += 4;
                            if let Some(ch) = char::from_u32(code as u32) {
                                out.push(ch);
                            } else {
                                out.push(char::REPLACEMENT_CHARACTER);
                            }
                        }
                        other => {
                            return Err(IngestError::Parse(format!(
                                "invalid JSON escape '\\{}'",
                                other as char
                            )));
                        }
                    }
                }
                c if c < 0x20 => {
                    return Err(IngestError::Parse(format!(
                        "unescaped control byte 0x{c:02x} in JSON string"
                    )));
                }
                _ => {
                    // Decode UTF-8 sequence starting at `self.pos - 1`.
                    let start = self.pos - 1;
                    let rest = std::str::from_utf8(&self.bytes[start..])
                        .map_err(|_| IngestError::Parse("invalid UTF-8 in JSON string".into()))?;
                    let ch = rest
                        .chars()
                        .next()
                        .ok_or_else(|| IngestError::Parse("unexpected EOF in string".into()))?;
                    out.push(ch);
                    self.pos = start + ch.len_utf8();
                }
            }
        }
        Err(IngestError::Parse("unterminated JSON string".into()))
    }

    fn parse_number_str(&mut self) -> Result<&'a str, IngestError> {
        self.skip_ws();
        let start = self.pos;
        if self.peek() == Some(b'-') {
            self.pos += 1;
        }
        let digits_start = self.pos;
        while let Some(b) = self.peek() {
            if b.is_ascii_digit() {
                self.pos += 1;
            } else {
                break;
            }
        }
        if self.pos == digits_start {
            return Err(IngestError::Parse(format!(
                "expected JSON number at byte {}",
                self.pos
            )));
        }
        if self.peek() == Some(b'.') {
            self.pos += 1;
            let frac_start = self.pos;
            while let Some(b) = self.peek() {
                if b.is_ascii_digit() {
                    self.pos += 1;
                } else {
                    break;
                }
            }
            if self.pos == frac_start {
                return Err(IngestError::Parse(format!(
                    "expected fractional digits at byte {}",
                    self.pos
                )));
            }
        }
        if matches!(self.peek(), Some(b'e' | b'E')) {
            self.pos += 1;
            if matches!(self.peek(), Some(b'+' | b'-')) {
                self.pos += 1;
            }
            let exp_start = self.pos;
            while let Some(b) = self.peek() {
                if b.is_ascii_digit() {
                    self.pos += 1;
                } else {
                    break;
                }
            }
            if self.pos == exp_start {
                return Err(IngestError::Parse(format!(
                    "expected exponent digits at byte {}",
                    self.pos
                )));
            }
        }
        std::str::from_utf8(&self.bytes[start..self.pos])
            .map_err(|_| IngestError::Parse("invalid UTF-8 in number".into()))
    }

    fn parse_u64(&mut self) -> Result<u64, IngestError> {
        let s = self.parse_number_str()?;
        s.parse::<u64>()
            .map_err(|_| IngestError::Parse(format!("invalid u64 JSON integer '{s}'")))
    }

    fn parse_u32(&mut self) -> Result<u32, IngestError> {
        let v = self.parse_u64()?;
        u32::try_from(v)
            .map_err(|_| IngestError::Parse(format!("JSON integer {v} overflows u32")))
    }

    fn parse_u16(&mut self) -> Result<u16, IngestError> {
        let v = self.parse_u64()?;
        u16::try_from(v)
            .map_err(|_| IngestError::Parse(format!("JSON integer {v} overflows u16")))
    }

    fn parse_u8(&mut self) -> Result<u8, IngestError> {
        let v = self.parse_u64()?;
        u8::try_from(v)
            .map_err(|_| IngestError::Parse(format!("JSON integer {v} overflows u8")))
    }

    fn parse_f32(&mut self) -> Result<f32, IngestError> {
        let s = self.parse_number_str()?;
        let v = s
            .parse::<f32>()
            .map_err(|_| IngestError::Parse(format!("invalid f32 JSON number '{s}'")))?;
        if !v.is_finite() {
            return Err(IngestError::Parse(format!(
                "non-finite f32 JSON number '{s}'"
            )));
        }
        Ok(v)
    }

    fn parse_u32_array(&mut self) -> Result<Vec<u32>, IngestError> {
        self.expect_byte(b'[')?;
        self.skip_ws();
        let mut out = Vec::new();
        if self.peek() == Some(b']') {
            self.pos += 1;
            return Ok(out);
        }
        loop {
            out.push(self.parse_u32()?);
            self.skip_ws();
            match self.peek() {
                Some(b',') => {
                    self.pos += 1;
                }
                Some(b']') => {
                    self.pos += 1;
                    return Ok(out);
                }
                _ => {
                    return Err(IngestError::Parse(format!(
                        "expected ',' or ']' in u32 array at byte {}",
                        self.pos
                    )));
                }
            }
        }
    }

    fn parse_u8_array(&mut self) -> Result<Vec<u8>, IngestError> {
        self.expect_byte(b'[')?;
        self.skip_ws();
        let mut out = Vec::new();
        if self.peek() == Some(b']') {
            self.pos += 1;
            return Ok(out);
        }
        loop {
            out.push(self.parse_u8()?);
            self.skip_ws();
            match self.peek() {
                Some(b',') => self.pos += 1,
                Some(b']') => {
                    self.pos += 1;
                    return Ok(out);
                }
                _ => {
                    return Err(IngestError::Parse(format!(
                        "expected ',' or ']' in byte array at byte {}",
                        self.pos
                    )));
                }
            }
        }
    }

    /// Parses `"loss_mask": [1, 0, 1, ...]` or `[true, false, true, ...]` into LSB-first packed bits.
    fn parse_loss_mask_bitvec(&mut self) -> Result<Vec<u8>, IngestError> {
        self.expect_byte(b'[')?;
        self.skip_ws();
        let mut bits: Vec<u8> = Vec::new();
        let mut bit_idx = 0usize;
        if self.peek() == Some(b']') {
            self.pos += 1;
            return Ok(bits);
        }
        loop {
            self.skip_ws();
            let bit_on = match self.peek() {
                Some(b't') => {
                    self.expect_literal(b"true")?;
                    true
                }
                Some(b'f') => {
                    self.expect_literal(b"false")?;
                    false
                }
                _ => {
                    let v = self.parse_u64()?;
                    match v {
                        0 => false,
                        1 => true,
                        other => {
                            return Err(IngestError::Parse(format!(
                                "loss_mask entry must be 0, 1, false, or true; found {other}"
                            )));
                        }
                    }
                }
            };
            let byte_idx = bit_idx >> 3;
            if byte_idx >= bits.len() {
                bits.push(0u8);
            }
            if bit_on {
                bits[byte_idx] |= 1u8 << (bit_idx & 7);
            }
            bit_idx += 1;

            self.skip_ws();
            match self.peek() {
                Some(b',') => self.pos += 1,
                Some(b']') => {
                    self.pos += 1;
                    return Ok(bits);
                }
                _ => {
                    return Err(IngestError::Parse(format!(
                        "expected ',' or ']' in loss_mask at byte {}",
                        self.pos
                    )));
                }
            }
        }
    }

    fn expect_literal(&mut self, lit: &[u8]) -> Result<(), IngestError> {
        self.skip_ws();
        if self.bytes[self.pos..].starts_with(lit) {
            self.pos += lit.len();
            Ok(())
        } else {
            Err(IngestError::Parse(format!(
                "expected '{}' at byte {}",
                String::from_utf8_lossy(lit),
                self.pos
            )))
        }
    }

    fn skip_value(&mut self, depth: usize) -> Result<(), IngestError> {
        if depth > 64 {
            return Err(IngestError::Parse("JSON nesting depth exceeded 64".into()));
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
                    self.expect_byte(b':')?;
                    self.skip_value(depth + 1)?;
                    self.skip_ws();
                    match self.peek() {
                        Some(b',') => self.pos += 1,
                        Some(b'}') => {
                            self.pos += 1;
                            return Ok(());
                        }
                        _ => {
                            return Err(IngestError::Parse(format!(
                                "expected ',' or '}}' in JSON object at byte {}",
                                self.pos
                            )));
                        }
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
                        _ => {
                            return Err(IngestError::Parse(format!(
                                "expected ',' or ']' in JSON array at byte {}",
                                self.pos
                            )));
                        }
                    }
                }
            }
            Some(b't') => self.expect_literal(b"true"),
            Some(b'f') => self.expect_literal(b"false"),
            Some(b'n') => self.expect_literal(b"null"),
            Some(b'-' | b'0'..=b'9') => {
                let _ = self.parse_number_str()?;
                Ok(())
            }
            Some(other) => Err(IngestError::Parse(format!(
                "unexpected JSON value byte '{}' at byte {}",
                other as char, self.pos
            ))),
            None => Err(IngestError::Parse("unexpected EOF while parsing JSON value".into())),
        }
    }
}

/// Parses a single JSON object line into an [`IngestRecord`] with zero external dependencies.
pub fn parse_jsonl_record(line: &str) -> Result<IngestRecord, IngestError> {
    let mut sc = JsonScanner::new(line);
    sc.expect_byte(b'{')?;
    sc.skip_ws();

    let mut tokens: Option<Vec<u32>> = None;
    let mut loss_mask_bits: Option<Vec<u8>> = None;
    let mut group_id: Option<u64> = None;
    let mut group_role: u8 = 0;
    let mut domain_id: u16 = 0;
    let mut quality_score: f32 = 1.0;

    if sc.peek() == Some(b'}') {
        sc.pos += 1;
    } else {
        loop {
            let key = sc.parse_string()?;
            sc.expect_byte(b':')?;
            sc.skip_ws();
            match key.as_str() {
                "tokens" => {
                    tokens = Some(sc.parse_u32_array()?);
                }
                "domain_id" => {
                    if sc.peek() == Some(b'n') {
                        sc.expect_literal(b"null")?;
                    } else {
                        domain_id = sc.parse_u16()?;
                    }
                }
                "quality_score" => {
                    if sc.peek() == Some(b'n') {
                        sc.expect_literal(b"null")?;
                    } else {
                        quality_score = sc.parse_f32()?;
                    }
                }
                "loss_mask" => {
                    if sc.peek() == Some(b'n') {
                        sc.expect_literal(b"null")?;
                    } else {
                        loss_mask_bits = Some(sc.parse_loss_mask_bitvec()?);
                    }
                }
                "loss_mask_bits" => {
                    if sc.peek() == Some(b'n') {
                        sc.expect_literal(b"null")?;
                    } else {
                        loss_mask_bits = Some(sc.parse_u8_array()?);
                    }
                }
                "group_id" => {
                    if sc.peek() == Some(b'n') {
                        sc.expect_literal(b"null")?;
                        group_id = None;
                    } else {
                        group_id = Some(sc.parse_u64()?);
                    }
                }
                "group_role" => {
                    if sc.peek() == Some(b'n') {
                        sc.expect_literal(b"null")?;
                    } else {
                        group_role = sc.parse_u8()?;
                    }
                }
                _ => {
                    sc.skip_value(0)?;
                }
            }
            sc.skip_ws();
            match sc.peek() {
                Some(b',') => sc.pos += 1,
                Some(b'}') => {
                    sc.pos += 1;
                    break;
                }
                _ => {
                    return Err(IngestError::Parse(format!(
                        "expected ',' or '}}' at byte {}",
                        sc.pos
                    )));
                }
            }
        }
    }

    sc.skip_ws();
    if sc.pos != sc.bytes.len() {
        return Err(IngestError::Parse(format!(
            "trailing garbage after JSON object at byte {}",
            sc.pos
        )));
    }

    let tokens = tokens.ok_or_else(|| {
        IngestError::Parse("JSONL record missing required \"tokens\" array".to_string())
    })?;

    Ok(IngestRecord {
        tokens,
        loss_mask_bits,
        group_id,
        group_role,
        media_blobs: Vec::new(),
        domain_id,
        quality_score,
    })
}

/// Streaming reader for plain `.jsonl` and Zstd-compressed `.jsonl.zst` tokenized datasets.
pub struct JsonlTokenReader {
    reader: Box<dyn BufRead + Send>,
    line_buf: String,
    line_no: u64,
}

impl JsonlTokenReader {
    /// Opens a `.jsonl` or `.jsonl.zst` file, auto-detecting Zstd compression via magic bytes.
    pub fn open(path: &Path) -> Result<Self, IngestError> {
        let file = File::open(path)?;
        Self::from_reader(Box::new(file))
    }

    /// Creates a reader from any `Read + Send` stream, auto-detecting Zstd compression.
    pub fn from_reader(reader: Box<dyn Read + Send>) -> Result<Self, IngestError> {
        let decoded = auto_decompress_reader(reader)?;
        Ok(Self {
            reader: Box::new(BufReader::new(decoded)),
            line_buf: String::with_capacity(1024),
            line_no: 0,
        })
    }

    /// Creates a reader directly from a pre-buffered plain-text `BufRead + Send` source.
    pub fn from_buf_reader(reader: Box<dyn BufRead + Send>) -> Self {
        Self {
            reader,
            line_buf: String::with_capacity(1024),
            line_no: 0,
        }
    }
}

impl RecordStream for JsonlTokenReader {
    fn next_record(&mut self) -> Result<Option<IngestRecord>, IngestError> {
        loop {
            self.line_buf.clear();
            let n = self.reader.read_line(&mut self.line_buf)?;
            if n == 0 {
                return Ok(None);
            }
            self.line_no += 1;
            let trimmed = self.line_buf.trim();
            if trimmed.is_empty() {
                continue;
            }
            let rec = parse_jsonl_record(trimmed).map_err(|e| {
                IngestError::Parse(format!("line {}: {e}", self.line_no))
            })?;
            return Ok(Some(rec));
        }
    }
}

// ============================================================================
// Native POSIX ustar WebDatasetTarReader
// ============================================================================

/// Maps a file extension (case-insensitive, without leading dot) to a multimodal `mime_tag`.
pub fn mime_tag_for_ext(ext: &str) -> u16 {
    match ext.to_ascii_lowercase().as_str() {
        "jpg" | "jpeg" => MIME_TAG_JPEG,
        "png" => MIME_TAG_PNG,
        "webp" => MIME_TAG_WEBP,
        "wav" => MIME_TAG_WAV,
        "mp3" => MIME_TAG_MP3,
        "flac" => MIME_TAG_FLAC,
        "mp4" => MIME_TAG_MP4,
        _ => MIME_TAG_BIN,
    }
}

/// Splits a tar entry path into `(sample_stem, extension)` using WebDataset conventions:
/// the stem is everything before the first `.` after the final `/`.
fn split_webdataset_key(path: &str) -> Option<(String, String)> {
    let trimmed = path.trim_start_matches("./");
    if trimmed.is_empty() || trimmed.ends_with('/') {
        return None;
    }
    let slash_pos = trimmed.rfind('/').map(|i| i + 1).unwrap_or(0);
    let rel = &trimmed[slash_pos..];
    let dot_off = rel.find('.')?;
    let stem = trimmed[..slash_pos + dot_off].to_string();
    let ext = rel[dot_off + 1..].to_ascii_lowercase();
    if stem.is_empty() || ext.is_empty() {
        return None;
    }
    Some((stem, ext))
}

fn parse_tar_octal(field: &[u8]) -> Result<u64, IngestError> {
    if field.is_empty() {
        return Ok(0);
    }
    // GNU base-256 big-endian extension (high bit set on first byte).
    if (field[0] & 0x80) != 0 {
        let mut val = (field[0] & 0x7F) as u64;
        for &b in &field[1..] {
            val = val
                .checked_shl(8)
                .ok_or_else(|| IngestError::CorruptFormat("tar base-256 size overflow".into()))?
                | (b as u64);
        }
        return Ok(val);
    }
    let end = field.iter().position(|&b| b == 0).unwrap_or(field.len());
    let s = std::str::from_utf8(&field[..end])
        .map_err(|_| IngestError::CorruptFormat("non-UTF8 tar octal header field".into()))?
        .trim();
    if s.is_empty() {
        return Ok(0);
    }
    u64::from_str_radix(s, 8)
        .map_err(|_| IngestError::CorruptFormat(format!("invalid tar octal field '{s}'")))
}

fn parse_tar_cstr(field: &[u8]) -> Result<String, IngestError> {
    let end = field.iter().position(|&b| b == 0).unwrap_or(field.len());
    let s = std::str::from_utf8(&field[..end])
        .map_err(|_| IngestError::CorruptFormat("non-UTF8 tar filename".into()))?;
    Ok(s.to_string())
}

fn verify_tar_checksum(hdr: &[u8; 512]) -> Result<(), IngestError> {
    let stored = parse_tar_octal(&hdr[148..156])?;
    let mut unsigned_sum: u64 = 0;
    let mut signed_sum: i64 = 0;
    for (i, &b) in hdr.iter().enumerate() {
        let byte = if (148..156).contains(&i) { b' ' } else { b };
        unsigned_sum += byte as u64;
        signed_sum += (byte as i8) as i64;
    }
    if stored == unsigned_sum || (signed_sum >= 0 && stored == signed_sum as u64) {
        Ok(())
    } else {
        Err(IngestError::CorruptFormat(format!(
            "tar header checksum mismatch: stored={stored}, computed={unsigned_sum}"
        )))
    }
}

/// Parses a PAX extended header (`len key=value\n`) looking for `path=...`.
fn parse_pax_path(data: &[u8]) -> Option<String> {
    let text = std::str::from_utf8(data).ok()?;
    for line in text.lines() {
        if let Some((_, kv)) = line.split_once(' ') {
            if let Some(p) = kv.strip_prefix("path=") {
                return Some(p.to_string());
            }
        }
    }
    None
}

/// Writes a single POSIX ustar regular-file entry into `out` (useful for tests & packaging tools).
pub fn write_tar_entry(out: &mut Vec<u8>, name: &str, data: &[u8]) -> Result<(), IngestError> {
    let name_bytes = name.as_bytes();
    if name_bytes.is_empty() || name_bytes.len() > 100 {
        return Err(IngestError::InvalidRecord(format!(
            "tar entry name '{}' must be 1..=100 bytes",
            name
        )));
    }
    let mut hdr = [0u8; 512];
    hdr[..name_bytes.len()].copy_from_slice(name_bytes);
    hdr[100..108].copy_from_slice(b"0000644\0");
    hdr[108..116].copy_from_slice(b"0000000\0");
    hdr[116..124].copy_from_slice(b"0000000\0");
    let size_oct = format!("{:011o}\0", data.len());
    hdr[124..136].copy_from_slice(size_oct.as_bytes());
    hdr[136..148].copy_from_slice(b"00000000000\0");
    hdr[148..156].copy_from_slice(b"        ");
    hdr[156] = b'0';
    hdr[257..263].copy_from_slice(b"ustar\0");
    hdr[263..265].copy_from_slice(b"00");

    let csum: u64 = hdr.iter().map(|&b| b as u64).sum();
    let csum_oct = format!("{csum:06o}\0 ");
    hdr[148..156].copy_from_slice(csum_oct.as_bytes());

    out.extend_from_slice(&hdr);
    out.extend_from_slice(data);
    let pad = (512 - (data.len() % 512)) % 512;
    if pad > 0 {
        out.extend_from_slice(&vec![0u8; pad]);
    }
    Ok(())
}

/// Appends the standard POSIX tar 1024-byte (two zero-block) end-of-archive trailer.
pub fn finish_tar_archive(out: &mut Vec<u8>) {
    out.extend_from_slice(&[0u8; 1024]);
}

struct PendingTarSample {
    stem: String,
    record: IngestRecord,
}

impl PendingTarSample {
    fn new(stem: String) -> Self {
        Self {
            stem,
            record: IngestRecord::from_tokens(Vec::new()),
        }
    }

    fn apply_entry(&mut self, ext: &str, payload: Vec<u8>) -> Result<(), IngestError> {
        match ext {
            "tokens" | "tok" | "u32" => {
                if payload.len() % 4 != 0 {
                    return Err(IngestError::CorruptFormat(format!(
                        "tar entry '{}.{ext}' byte length {} is not a multiple of 4",
                        self.stem,
                        payload.len()
                    )));
                }
                let mut toks = Vec::with_capacity(payload.len() / 4);
                for chunk in payload.chunks_exact(4) {
                    toks.push(u32::from_le_bytes(chunk.try_into().unwrap()));
                }
                self.record.tokens = toks;
            }
            "u16" => {
                if payload.len() % 2 != 0 {
                    return Err(IngestError::CorruptFormat(format!(
                        "tar entry '{}.{ext}' byte length {} is not a multiple of 2",
                        self.stem,
                        payload.len()
                    )));
                }
                let mut toks = Vec::with_capacity(payload.len() / 2);
                for chunk in payload.chunks_exact(2) {
                    toks.push(u16::from_le_bytes(chunk.try_into().unwrap()) as u32);
                }
                self.record.tokens = toks;
            }
            "mask" => {
                self.record.loss_mask_bits = Some(payload);
            }
            "json" => {
                let s = std::str::from_utf8(&payload).map_err(|_| {
                    IngestError::Parse(format!("non-UTF8 JSON metadata in '{}.json'", self.stem))
                })?;
                if let Ok(parsed) = parse_jsonl_record(s.trim()) {
                    if self.record.tokens.is_empty() && !parsed.tokens.is_empty() {
                        self.record.tokens = parsed.tokens;
                    }
                    if self.record.loss_mask_bits.is_none() {
                        self.record.loss_mask_bits = parsed.loss_mask_bits;
                    }
                    self.record.domain_id = parsed.domain_id;
                    self.record.quality_score = parsed.quality_score;
                    self.record.group_id = parsed.group_id;
                    self.record.group_role = parsed.group_role;
                }
            }
            other => {
                let mime_tag = mime_tag_for_ext(other);
                self.record.media_blobs.push((mime_tag, payload));
            }
        }
        Ok(())
    }
}

/// Native POSIX ustar `.tar` / `.tar.zst` streaming reader grouping WebDataset entries
/// by key stem prefix (`<key>.tokens` + `<key>.jpg`/`.png`/`.wav`/`.bin`) into [`IngestRecord`].
pub struct WebDatasetTarReader {
    reader: Box<dyn Read + Send>,
    eof: bool,
    pending: Option<PendingTarSample>,
    next_long_name: Option<String>,
}

impl WebDatasetTarReader {
    /// Opens a `.tar` or `.tar.zst` archive file, auto-detecting Zstd compression.
    pub fn open(path: &Path) -> Result<Self, IngestError> {
        let file = File::open(path)?;
        Self::from_reader(Box::new(file))
    }

    /// Creates a streaming tar reader from any `Read + Send` stream (plain or Zstd-compressed).
    pub fn from_reader(reader: Box<dyn Read + Send>) -> Result<Self, IngestError> {
        let decoded = auto_decompress_reader(reader)?;
        Ok(Self {
            reader: decoded,
            eof: false,
            pending: None,
            next_long_name: None,
        })
    }

    fn read_exact_or_eof(&mut self, buf: &mut [u8]) -> Result<bool, IngestError> {
        let mut filled = 0usize;
        while filled < buf.len() {
            let n = self.reader.read(&mut buf[filled..])?;
            if n == 0 {
                if filled == 0 {
                    return Ok(false);
                }
                return Err(IngestError::CorruptFormat(
                    "unexpected EOF inside tar block".into(),
                ));
            }
            filled += n;
        }
        Ok(true)
    }

    fn read_next_file_entry(&mut self) -> Result<Option<(String, Vec<u8>)>, IngestError> {
        loop {
            if self.eof {
                return Ok(None);
            }
            let mut hdr = [0u8; 512];
            if !self.read_exact_or_eof(&mut hdr)? {
                self.eof = true;
                return Ok(None);
            }
            if hdr.iter().all(|&b| b == 0) {
                self.eof = true;
                return Ok(None);
            }
            verify_tar_checksum(&hdr)?;

            let size = parse_tar_octal(&hdr[124..136])?;
            if size > MAX_TAR_ENTRY_BYTES {
                return Err(IngestError::CorruptFormat(format!(
                    "tar entry size ({size}) exceeds safety limit ({MAX_TAR_ENTRY_BYTES})"
                )));
            }
            let typeflag = hdr[156];
            let raw_name = parse_tar_cstr(&hdr[0..100])?;
            let prefix = parse_tar_cstr(&hdr[345..500])?;
            let mut full_name = if let Some(override_name) = self.next_long_name.take() {
                override_name
            } else if prefix.is_empty() {
                raw_name
            } else {
                format!("{prefix}/{raw_name}")
            };
            while full_name.ends_with('\0') {
                full_name.pop();
            }

            let mut payload = vec![0u8; size as usize];
            if size > 0 && !self.read_exact_or_eof(&mut payload)? {
                return Err(IngestError::CorruptFormat(
                    "unexpected EOF inside tar entry payload".into(),
                ));
            }
            let pad = ((512 - (size % 512)) % 512) as usize;
            if pad > 0 {
                let mut skip = [0u8; 512];
                if !self.read_exact_or_eof(&mut skip[..pad])? {
                    return Err(IngestError::CorruptFormat(
                        "unexpected EOF inside tar padding".into(),
                    ));
                }
            }

            match typeflag {
                b'L' => {
                    // GNU LongName extension applies to the immediately following entry.
                    let end = payload.iter().position(|&b| b == 0).unwrap_or(payload.len());
                    let long = std::str::from_utf8(&payload[..end])
                        .map_err(|_| IngestError::CorruptFormat("non-UTF8 GNU LongName".into()))?;
                    self.next_long_name = Some(long.to_string());
                }
                b'x' => {
                    // PAX extended header for the next file entry.
                    if let Some(p) = parse_pax_path(&payload) {
                        self.next_long_name = Some(p);
                    }
                }
                b'0' | 0 => {
                    return Ok(Some((full_name, payload)));
                }
                _ => {
                    // Skip directories ('5'), symlinks, global PAX headers ('g'), etc.
                }
            }
        }
    }
}

impl RecordStream for WebDatasetTarReader {
    fn next_record(&mut self) -> Result<Option<IngestRecord>, IngestError> {
        loop {
            match self.read_next_file_entry()? {
                None => {
                    return Ok(self.pending.take().map(|p| p.record));
                }
                Some((name, payload)) => {
                    let Some((stem, ext)) = split_webdataset_key(&name) else {
                        continue;
                    };
                    let same_stem = self
                        .pending
                        .as_ref()
                        .map(|p| p.stem == stem)
                        .unwrap_or(false);
                    if same_stem {
                        if let Some(ref mut cur) = self.pending {
                            cur.apply_entry(&ext, payload)?;
                        }
                    } else {
                        let finished = self.pending.take();
                        let mut next_sample = PendingTarSample::new(stem);
                        next_sample.apply_entry(&ext, payload)?;
                        self.pending = Some(next_sample);
                        if let Some(done) = finished {
                            return Ok(Some(done.record));
                        }
                    }
                }
            }
        }
    }
}

// ============================================================================
// Native Megatron-LM .bin / .idx Reader
// ============================================================================

/// Helper supertrait allowing `Box<dyn ReadSeekSend>` over `File` and in-memory `Cursor`.
pub trait ReadSeekSend: Read + Seek + Send {}
impl<T: Read + Seek + Send> ReadSeekSend for T {}

/// Supported Megatron-LM `.idx` token element data types.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MegatronDtype {
    U8 = 1,
    I32 = 4,
    U16 = 8,
    U32 = 9,
}

impl MegatronDtype {
    pub fn from_code(code: u8) -> Result<Self, IngestError> {
        match code {
            1 => Ok(Self::U8),
            4 => Ok(Self::I32),
            8 => Ok(Self::U16),
            9 => Ok(Self::U32),
            other => Err(IngestError::CorruptFormat(format!(
                "unsupported Megatron .idx dtype code {other} (supported: 1=u8, 4=i32, 8=u16, 9=u32)"
            ))),
        }
    }

    #[inline]
    pub fn elem_size(self) -> usize {
        match self {
            Self::U8 => 1,
            Self::U16 => 2,
            Self::I32 | Self::U32 => 4,
        }
    }
}

/// Encodes tokenized documents into synthetic Megatron-LM `.idx` and `.bin` byte buffers.
pub fn encode_megatron_bin_idx(
    docs: &[Vec<u32>],
    dtype: MegatronDtype,
) -> Result<(Vec<u8>, Vec<u8>), IngestError> {
    let mut bin = Vec::new();
    let mut seq_lengths: Vec<i32> = Vec::with_capacity(docs.len());
    let mut seq_pointers: Vec<i64> = Vec::with_capacity(docs.len());
    let mut doc_indices: Vec<i64> = Vec::with_capacity(docs.len() + 1);
    doc_indices.push(0);

    for (doc_i, doc) in docs.iter().enumerate() {
        let len_i32 = i32::try_from(doc.len()).map_err(|_| {
            IngestError::InvalidRecord(format!("doc {doc_i} token length overflows i32"))
        })?;
        let ptr_i64 = i64::try_from(bin.len())
            .map_err(|_| IngestError::InvalidRecord("Megatron .bin offset overflows i64".into()))?;
        seq_lengths.push(len_i32);
        seq_pointers.push(ptr_i64);
        doc_indices.push((doc_i + 1) as i64);

        for &tok in doc {
            match dtype {
                MegatronDtype::U8 => {
                    let v = u8::try_from(tok).map_err(|_| {
                        IngestError::InvalidRecord(format!("token {tok} overflows u8"))
                    })?;
                    bin.push(v);
                }
                MegatronDtype::U16 => {
                    let v = u16::try_from(tok).map_err(|_| {
                        IngestError::InvalidRecord(format!("token {tok} overflows u16"))
                    })?;
                    bin.extend_from_slice(&v.to_le_bytes());
                }
                MegatronDtype::I32 => {
                    let v = i32::try_from(tok).map_err(|_| {
                        IngestError::InvalidRecord(format!("token {tok} overflows i32"))
                    })?;
                    bin.extend_from_slice(&v.to_le_bytes());
                }
                MegatronDtype::U32 => {
                    bin.extend_from_slice(&tok.to_le_bytes());
                }
            }
        }
    }

    let seq_count = docs.len() as u64;
    let doc_idx_count = doc_indices.len() as u64;
    let mut idx = Vec::with_capacity(34 + docs.len() * 12 + doc_indices.len() * 8);
    idx.extend_from_slice(&MEGATRON_IDX_MAGIC);
    idx.extend_from_slice(&1u64.to_le_bytes());
    idx.push(dtype as u8);
    idx.extend_from_slice(&seq_count.to_le_bytes());
    idx.extend_from_slice(&doc_idx_count.to_le_bytes());
    for l in seq_lengths {
        idx.extend_from_slice(&l.to_le_bytes());
    }
    for p in seq_pointers {
        idx.extend_from_slice(&p.to_le_bytes());
    }
    for d in doc_indices {
        idx.extend_from_slice(&d.to_le_bytes());
    }
    Ok((idx, bin))
}

/// Native Megatron-LM `.idx` (`MMIDIDX\x00\x00`) + `.bin` (`u8`/`u16`/`i32`/`u32`) streaming reader.
pub struct MegatronBinIdxReader {
    dtype: MegatronDtype,
    seq_lengths: Vec<u32>,
    seq_pointers: Vec<u64>,
    /// Ranges `(start_seq, end_seq)` for each logical document.
    doc_ranges: Vec<(usize, usize)>,
    cursor: usize,
    bin: Box<dyn ReadSeekSend>,
    domain_id: u16,
}

impl MegatronBinIdxReader {
    /// Opens a Megatron-LM dataset from explicit `.idx` and `.bin` file paths.
    pub fn open(idx_path: &Path, bin_path: &Path) -> Result<Self, IngestError> {
        let idx_bytes = std::fs::read(idx_path)?;
        let bin_file = File::open(bin_path)?;
        Self::from_idx_and_bin(&idx_bytes, Box::new(bin_file))
    }

    /// Sets the `domain_id` stamped onto emitted [`IngestRecord`]s.
    pub fn with_domain_id(mut self, domain_id: u16) -> Self {
        self.domain_id = domain_id;
        self
    }

    /// Parses an `.idx` buffer and pairs it with any seekable `.bin` stream.
    pub fn from_idx_and_bin(
        idx_bytes: &[u8],
        bin: Box<dyn ReadSeekSend>,
    ) -> Result<Self, IngestError> {
        const HEADER_LEN: usize = 9 + 8 + 1 + 8 + 8; // 34 bytes
        if idx_bytes.len() < HEADER_LEN {
            return Err(IngestError::CorruptFormat(format!(
                "Megatron .idx truncated: {} bytes < {HEADER_LEN}",
                idx_bytes.len()
            )));
        }
        if idx_bytes[0..9] != MEGATRON_IDX_MAGIC {
            return Err(IngestError::CorruptFormat(
                "invalid Megatron .idx magic (expected MMIDIDX\\x00\\x00)".into(),
            ));
        }
        let version = u64::from_le_bytes(idx_bytes[9..17].try_into().unwrap());
        if version != 1 {
            return Err(IngestError::CorruptFormat(format!(
                "unsupported Megatron .idx version {version} (expected 1)"
            )));
        }
        let dtype = MegatronDtype::from_code(idx_bytes[17])?;
        let seq_count_u64 = u64::from_le_bytes(idx_bytes[18..26].try_into().unwrap());
        let doc_count_u64 = u64::from_le_bytes(idx_bytes[26..34].try_into().unwrap());

        let seq_count = usize::try_from(seq_count_u64).map_err(|_| {
            IngestError::CorruptFormat("Megatron .idx sequence_count overflows usize".into())
        })?;
        let doc_count = usize::try_from(doc_count_u64).map_err(|_| {
            IngestError::CorruptFormat("Megatron .idx document_count overflows usize".into())
        })?;

        let lengths_bytes = seq_count
            .checked_mul(4)
            .ok_or_else(|| IngestError::CorruptFormat("Megatron .idx lengths overflow".into()))?;
        let pointers_bytes = seq_count
            .checked_mul(8)
            .ok_or_else(|| IngestError::CorruptFormat("Megatron .idx pointers overflow".into()))?;
        let doc_idx_bytes = doc_count
            .checked_mul(8)
            .ok_or_else(|| IngestError::CorruptFormat("Megatron .idx doc_indices overflow".into()))?;
        let expected_len = HEADER_LEN
            .checked_add(lengths_bytes)
            .and_then(|v| v.checked_add(pointers_bytes))
            .and_then(|v| v.checked_add(doc_idx_bytes))
            .ok_or_else(|| IngestError::CorruptFormat("Megatron .idx total length overflow".into()))?;
        if idx_bytes.len() != expected_len {
            return Err(IngestError::CorruptFormat(format!(
                "Megatron .idx size mismatch: expected {expected_len} bytes, got {}",
                idx_bytes.len()
            )));
        }

        let mut off = HEADER_LEN;
        let mut seq_lengths = Vec::with_capacity(seq_count);
        for i in 0..seq_count {
            let raw = i32::from_le_bytes(idx_bytes[off..off + 4].try_into().unwrap());
            if raw < 0 {
                return Err(IngestError::CorruptFormat(format!(
                    "Megatron .idx sequence {i} has negative length {raw}"
                )));
            }
            seq_lengths.push(raw as u32);
            off += 4;
        }

        let mut seq_pointers = Vec::with_capacity(seq_count);
        for i in 0..seq_count {
            let raw = i64::from_le_bytes(idx_bytes[off..off + 8].try_into().unwrap());
            if raw < 0 {
                return Err(IngestError::CorruptFormat(format!(
                    "Megatron .idx sequence {i} has negative pointer {raw}"
                )));
            }
            seq_pointers.push(raw as u64);
            off += 8;
        }

        let mut doc_indices = Vec::with_capacity(doc_count);
        for i in 0..doc_count {
            let raw = i64::from_le_bytes(idx_bytes[off..off + 8].try_into().unwrap());
            if raw < 0 || (raw as usize) > seq_count {
                return Err(IngestError::CorruptFormat(format!(
                    "Megatron .idx document_index[{i}]={raw} out of bounds 0..={seq_count}"
                )));
            }
            doc_indices.push(raw as usize);
            off += 8;
        }

        let doc_ranges = if doc_indices.len() >= 2 {
            let mut ranges = Vec::with_capacity(doc_indices.len() - 1);
            for w in doc_indices.windows(2) {
                if w[1] < w[0] {
                    return Err(IngestError::CorruptFormat(format!(
                        "Megatron .idx document_indices not monotonic: {} > {}",
                        w[0], w[1]
                    )));
                }
                ranges.push((w[0], w[1]));
            }
            ranges
        } else {
            (0..seq_count).map(|i| (i, i + 1)).collect()
        };

        Ok(Self {
            dtype,
            seq_lengths,
            seq_pointers,
            doc_ranges,
            cursor: 0,
            bin,
            domain_id: 0,
        })
    }

    pub fn doc_count(&self) -> usize {
        self.doc_ranges.len()
    }

    pub fn dtype(&self) -> MegatronDtype {
        self.dtype
    }

    fn read_sequence(&mut self, seq_idx: usize, out: &mut Vec<u32>) -> Result<(), IngestError> {
        let tok_len = self.seq_lengths[seq_idx] as usize;
        if tok_len == 0 {
            return Ok(());
        }
        let byte_offset = self.seq_pointers[seq_idx];
        let elem_sz = self.dtype.elem_size();
        let byte_len = tok_len
            .checked_mul(elem_sz)
            .ok_or_else(|| IngestError::CorruptFormat("Megatron sequence byte length overflow".into()))?;
        self.bin.seek(SeekFrom::Start(byte_offset))?;
        let mut raw = vec![0u8; byte_len];
        self.bin.read_exact(&mut raw)?;

        out.reserve(tok_len);
        match self.dtype {
            MegatronDtype::U8 => {
                for &b in &raw {
                    out.push(b as u32);
                }
            }
            MegatronDtype::U16 => {
                for c in raw.chunks_exact(2) {
                    out.push(u16::from_le_bytes(c.try_into().unwrap()) as u32);
                }
            }
            MegatronDtype::I32 => {
                for c in raw.chunks_exact(4) {
                    let v = i32::from_le_bytes(c.try_into().unwrap());
                    if v < 0 {
                        return Err(IngestError::CorruptFormat(format!(
                            "Megatron .bin sequence {seq_idx} contains negative i32 token {v}"
                        )));
                    }
                    out.push(v as u32);
                }
            }
            MegatronDtype::U32 => {
                for c in raw.chunks_exact(4) {
                    out.push(u32::from_le_bytes(c.try_into().unwrap()));
                }
            }
        }
        Ok(())
    }
}

impl RecordStream for MegatronBinIdxReader {
    fn next_record(&mut self) -> Result<Option<IngestRecord>, IngestError> {
        if self.cursor >= self.doc_ranges.len() {
            return Ok(None);
        }
        let (start_seq, end_seq) = self.doc_ranges[self.cursor];
        self.cursor += 1;

        let mut tokens = Vec::new();
        for seq_idx in start_seq..end_seq {
            self.read_sequence(seq_idx, &mut tokens)?;
        }
        let mut rec = IngestRecord::from_tokens(tokens);
        rec.domain_id = self.domain_id;
        Ok(Some(rec))
    }
}

// ============================================================================
// Arrow/Parquet-Compatible ColumnarBatch & Native EPCOL\x01\x00\x00 Reader
// ============================================================================

/// Arrow/Parquet-compatible columnar batch using flat list-array value/offset buffers.
///
/// External Arrow/Parquet FFI bridges (e.g., PyArrow or C Data Interface) can zero-copy
/// construct [`ColumnarBatch`] values and feed them into [`ColumnarBatchReader`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ColumnarBatch {
    /// Flat concatenated token values across all rows in this batch.
    pub token_values: Vec<u32>,
    /// Monotonic `num_rows + 1` offsets into `token_values` (starting at `0`, ending at `token_values.len()`).
    pub token_offsets: Vec<u64>,
    /// Optional per-row domain IDs (empty = all `0`, else length `num_rows`).
    #[serde(default)]
    pub domain_ids: Vec<u16>,
    /// Optional per-row quality scores (empty = all `1.0`, else length `num_rows`).
    #[serde(default)]
    pub quality_scores: Vec<f32>,
    /// Optional flat SFT loss-mask bytes across rows.
    #[serde(default)]
    pub loss_mask_values: Vec<u8>,
    /// Optional `num_rows + 1` offsets into `loss_mask_values` (empty if no loss masks present).
    #[serde(default)]
    pub loss_mask_offsets: Vec<u64>,
    /// Optional per-row DPO group IDs (empty or length `num_rows`).
    #[serde(default)]
    pub group_ids: Vec<Option<u64>>,
    /// Optional per-row DPO group roles (empty or length `num_rows`).
    #[serde(default)]
    pub group_roles: Vec<u8>,
}

impl ColumnarBatch {
    /// Constructs a [`ColumnarBatch`] from a slice of [`IngestRecord`]s.
    pub fn from_records(records: &[IngestRecord]) -> Self {
        let n = records.len();
        let total_tokens: usize = records.iter().map(|r| r.tokens.len()).sum();
        let any_mask = records.iter().any(|r| r.loss_mask_bits.is_some());
        let any_group = records.iter().any(|r| r.group_id.is_some() || r.group_role != 0);

        let mut token_values = Vec::with_capacity(total_tokens);
        let mut token_offsets = Vec::with_capacity(n + 1);
        token_offsets.push(0);

        let mut domain_ids = Vec::with_capacity(n);
        let mut quality_scores = Vec::with_capacity(n);
        let mut loss_mask_values = Vec::new();
        let mut loss_mask_offsets = if any_mask {
            let mut v = Vec::with_capacity(n + 1);
            v.push(0);
            v
        } else {
            Vec::new()
        };
        let mut group_ids = if any_group {
            Vec::with_capacity(n)
        } else {
            Vec::new()
        };
        let mut group_roles = if any_group {
            Vec::with_capacity(n)
        } else {
            Vec::new()
        };

        for rec in records {
            token_values.extend_from_slice(&rec.tokens);
            token_offsets.push(token_values.len() as u64);
            domain_ids.push(rec.domain_id);
            quality_scores.push(rec.quality_score);
            if any_mask {
                if let Some(ref bits) = rec.loss_mask_bits {
                    loss_mask_values.extend_from_slice(bits);
                }
                loss_mask_offsets.push(loss_mask_values.len() as u64);
            }
            if any_group {
                group_ids.push(rec.group_id);
                group_roles.push(rec.group_role);
            }
        }

        Self {
            token_values,
            token_offsets,
            domain_ids,
            quality_scores,
            loss_mask_values,
            loss_mask_offsets,
            group_ids,
            group_roles,
        }
    }

    /// Validates all columnar buffer lengths and monotonic offsets, returning `num_rows`.
    pub fn validate(&self) -> Result<usize, IngestError> {
        if self.token_offsets.is_empty() {
            if !self.token_values.is_empty() {
                return Err(IngestError::CorruptFormat(
                    "ColumnarBatch has non-empty token_values with empty token_offsets".into(),
                ));
            }
            return Ok(0);
        }
        let num_rows = self.token_offsets.len() - 1;
        if self.token_offsets[0] != 0 {
            return Err(IngestError::CorruptFormat(format!(
                "ColumnarBatch token_offsets[0] must be 0, got {}",
                self.token_offsets[0]
            )));
        }
        let val_len = self.token_values.len() as u64;
        for w in self.token_offsets.windows(2) {
            if w[1] < w[0] || w[1] > val_len {
                return Err(IngestError::CorruptFormat(format!(
                    "ColumnarBatch non-monotonic or out-of-bounds token offset ({}, {}) for len {val_len}",
                    w[0], w[1]
                )));
            }
        }
        if !self.domain_ids.is_empty() && self.domain_ids.len() != num_rows {
            return Err(IngestError::CorruptFormat(format!(
                "ColumnarBatch domain_ids len {} != num_rows {num_rows}",
                self.domain_ids.len()
            )));
        }
        if !self.quality_scores.is_empty() && self.quality_scores.len() != num_rows {
            return Err(IngestError::CorruptFormat(format!(
                "ColumnarBatch quality_scores len {} != num_rows {num_rows}",
                self.quality_scores.len()
            )));
        }
        if !self.loss_mask_offsets.is_empty() {
            if self.loss_mask_offsets.len() != num_rows + 1 {
                return Err(IngestError::CorruptFormat(format!(
                    "ColumnarBatch loss_mask_offsets len {} != num_rows + 1 ({})",
                    self.loss_mask_offsets.len(),
                    num_rows + 1
                )));
            }
            if self.loss_mask_offsets[0] != 0 {
                return Err(IngestError::CorruptFormat(
                    "ColumnarBatch loss_mask_offsets[0] must be 0".into(),
                ));
            }
            let lm_len = self.loss_mask_values.len() as u64;
            for w in self.loss_mask_offsets.windows(2) {
                if w[1] < w[0] || w[1] > lm_len {
                    return Err(IngestError::CorruptFormat(
                        "ColumnarBatch invalid loss_mask_offsets".into(),
                    ));
                }
            }
        }
        if !self.group_ids.is_empty() && self.group_ids.len() != num_rows {
            return Err(IngestError::CorruptFormat(format!(
                "ColumnarBatch group_ids len {} != num_rows {num_rows}",
                self.group_ids.len()
            )));
        }
        if !self.group_roles.is_empty() && self.group_roles.len() != num_rows {
            return Err(IngestError::CorruptFormat(format!(
                "ColumnarBatch group_roles len {} != num_rows {num_rows}",
                self.group_roles.len()
            )));
        }
        Ok(num_rows)
    }

    /// Extracts row `row_idx` from a validated batch into an [`IngestRecord`].
    pub fn row_to_record(&self, row_idx: usize) -> IngestRecord {
        let t_start = self.token_offsets[row_idx] as usize;
        let t_end = self.token_offsets[row_idx + 1] as usize;
        let tokens = self.token_values[t_start..t_end].to_vec();
        let domain_id = self.domain_ids.get(row_idx).copied().unwrap_or(0);
        let quality_score = self.quality_scores.get(row_idx).copied().unwrap_or(1.0);
        let loss_mask_bits = if self.loss_mask_offsets.is_empty() {
            None
        } else {
            let m_start = self.loss_mask_offsets[row_idx] as usize;
            let m_end = self.loss_mask_offsets[row_idx + 1] as usize;
            if m_start == m_end {
                None
            } else {
                Some(self.loss_mask_values[m_start..m_end].to_vec())
            }
        };
        let group_id = self.group_ids.get(row_idx).copied().flatten();
        let group_role = self.group_roles.get(row_idx).copied().unwrap_or(0);
        IngestRecord {
            tokens,
            loss_mask_bits,
            group_id,
            group_role,
            media_blobs: Vec::new(),
            domain_id,
            quality_score,
        }
    }
}

/// Pluggable trait for Arrow/Parquet/EPCOL columnar batch producers.
pub trait ColumnarBatchSource: Send {
    fn next_batch(&mut self) -> Result<Option<ColumnarBatch>, IngestError>;
}

/// In-memory [`ColumnarBatchSource`] backed by a queue of [`ColumnarBatch`]es.
pub struct VecBatchSource {
    batches: VecDeque<ColumnarBatch>,
}

impl VecBatchSource {
    pub fn new(batches: Vec<ColumnarBatch>) -> Self {
        Self {
            batches: batches.into(),
        }
    }
}

impl ColumnarBatchSource for VecBatchSource {
    fn next_batch(&mut self) -> Result<Option<ColumnarBatch>, IngestError> {
        Ok(self.batches.pop_front())
    }
}

/// Writes one or more [`ColumnarBatch`]es in EpochFork's native `EPCOL\x01\x00\x00`
/// CRC32C-verified binary columnar stream format.
pub fn write_epcol_stream(
    writer: &mut impl Write,
    batches: &[ColumnarBatch],
) -> Result<(), IngestError> {
    writer.write_all(&EPCOL_MAGIC)?;
    for batch in batches {
        batch.validate()?;
        let mut payload = Vec::new();
        ciborium::into_writer(batch, &mut payload)
            .map_err(|e| IngestError::Cbor(e.to_string()))?;
        let payload_len = u32::try_from(payload.len())
            .map_err(|_| IngestError::InvalidRecord("EPCOL batch payload overflows u32".into()))?;
        let crc = crc32c(0, &payload);
        writer.write_all(&payload_len.to_le_bytes())?;
        writer.write_all(&crc.to_le_bytes())?;
        writer.write_all(&payload)?;
    }
    Ok(())
}

/// Streaming reader for EpochFork's native `EPCOL\x01\x00\x00` CRC32C-verified columnar stream.
pub struct EpcolStreamSource {
    reader: Box<dyn Read + Send>,
}

impl EpcolStreamSource {
    pub fn new(mut reader: Box<dyn Read + Send>) -> Result<Self, IngestError> {
        let mut magic = [0u8; 8];
        reader.read_exact(&mut magic).map_err(|_| {
            IngestError::CorruptFormat("truncated EPCOL stream header".into())
        })?;
        if magic != EPCOL_MAGIC {
            return Err(IngestError::CorruptFormat(
                "invalid EPCOL magic header (expected EPCOL\\x01\\x00\\x00)".into(),
            ));
        }
        Ok(Self { reader })
    }
}

impl ColumnarBatchSource for EpcolStreamSource {
    fn next_batch(&mut self) -> Result<Option<ColumnarBatch>, IngestError> {
        let mut hdr = [0u8; 8];
        let mut filled = 0usize;
        while filled < hdr.len() {
            let n = self.reader.read(&mut hdr[filled..])?;
            if n == 0 {
                if filled == 0 {
                    return Ok(None);
                }
                return Err(IngestError::CorruptFormat(
                    "truncated EPCOL batch frame header".into(),
                ));
            }
            filled += n;
        }
        let payload_len = u32::from_le_bytes(hdr[0..4].try_into().unwrap()) as usize;
        let expected_crc = u32::from_le_bytes(hdr[4..8].try_into().unwrap());
        if payload_len > MAX_EPCOL_BATCH_BYTES {
            return Err(IngestError::CorruptFormat(format!(
                "EPCOL batch length ({payload_len}) exceeds limit ({MAX_EPCOL_BATCH_BYTES})"
            )));
        }
        let mut payload = vec![0u8; payload_len];
        self.reader.read_exact(&mut payload)?;
        let actual_crc = crc32c(0, &payload);
        if actual_crc != expected_crc {
            return Err(IngestError::CorruptFormat(format!(
                "EPCOL batch CRC32C mismatch: expected {expected_crc:#010x}, actual {actual_crc:#010x}"
            )));
        }
        let mut cursor = Cursor::new(&payload);
        let batch: ColumnarBatch = ciborium::from_reader(&mut cursor)
            .map_err(|e| IngestError::Cbor(e.to_string()))?;
        if cursor.position() as usize != payload.len() {
            return Err(IngestError::CorruptFormat(
                "trailing bytes inside EPCOL batch CBOR payload".into(),
            ));
        }
        batch.validate()?;
        Ok(Some(batch))
    }
}

/// Columnar record-batch stream adapter implementing [`RecordStream`] over any
/// [`ColumnarBatchSource`] (including native `EPCOL\x01\x00\x00` files or external
/// Arrow/Parquet bridges).
pub struct ColumnarBatchReader {
    source: Box<dyn ColumnarBatchSource>,
    current: Option<ColumnarBatch>,
    current_rows: usize,
    row_idx: usize,
}

impl ColumnarBatchReader {
    /// Wraps any pluggable [`ColumnarBatchSource`] (e.g., an external Arrow/Parquet FFI bridge).
    pub fn from_source(source: Box<dyn ColumnarBatchSource>) -> Self {
        Self {
            source,
            current: None,
            current_rows: 0,
            row_idx: 0,
        }
    }

    /// Creates a reader directly over an in-memory sequence of [`ColumnarBatch`]es.
    pub fn from_batches(batches: Vec<ColumnarBatch>) -> Self {
        Self::from_source(Box::new(VecBatchSource::new(batches)))
    }

    /// Creates a reader from a native `EPCOL\x01\x00\x00` stream (plain or Zstd-compressed).
    pub fn from_epcol_reader(reader: Box<dyn Read + Send>) -> Result<Self, IngestError> {
        let decoded = auto_decompress_reader(reader)?;
        let src = EpcolStreamSource::new(decoded)?;
        Ok(Self::from_source(Box::new(src)))
    }

    /// Opens a native `EPCOL\x01\x00\x00` file on disk.
    pub fn open_epcol(path: &Path) -> Result<Self, IngestError> {
        let file = File::open(path)?;
        Self::from_epcol_reader(Box::new(file))
    }
}

impl RecordStream for ColumnarBatchReader {
    fn next_record(&mut self) -> Result<Option<IngestRecord>, IngestError> {
        loop {
            if let Some(ref batch) = self.current {
                if self.row_idx < self.current_rows {
                    let rec = batch.row_to_record(self.row_idx);
                    self.row_idx += 1;
                    return Ok(Some(rec));
                }
            }
            match self.source.next_batch()? {
                None => {
                    self.current = None;
                    self.current_rows = 0;
                    self.row_idx = 0;
                    return Ok(None);
                }
                Some(batch) => {
                    let num_rows = batch.validate()?;
                    self.current = Some(batch);
                    self.current_rows = num_rows;
                    self.row_idx = 0;
                }
            }
        }
    }
}

// ============================================================================
// Deterministic In-Memory Mock RecordStream
// ============================================================================

/// Deterministic in-memory mock [`RecordStream`] for zero-disk / zero-network testing.
#[derive(Debug, Clone)]
pub struct InMemoryRecordStream {
    records: VecDeque<IngestRecord>,
}

impl InMemoryRecordStream {
    pub fn new(records: Vec<IngestRecord>) -> Self {
        Self {
            records: records.into(),
        }
    }

    pub fn remaining(&self) -> usize {
        self.records.len()
    }
}

impl RecordStream for InMemoryRecordStream {
    fn next_record(&mut self) -> Result<Option<IngestRecord>, IngestError> {
        Ok(self.records.pop_front())
    }
}
