//! Lossless ordered-float ZigZag + byte-plane delta codecs, 0-byte identical-tensor skipping,
//! and blockwise 8-bit optimizer-state quantization with bounded Zstd framing.

use epochfork_core::debug::{
    check_failpoint, check_invariant, debug_config, record_event, BackendOverride,
};
use epochfork_core::{
    v2_delta_decode_bf16, v2_delta_decode_fp16, v2_delta_decode_fp32, v2_delta_decode_fp8,
    v2_delta_decode_int8, v2_delta_encode_bf16, v2_delta_encode_fp16, v2_delta_encode_fp32,
    v2_delta_encode_fp8, v2_delta_encode_int8,
};
use serde::{Deserialize, Serialize};
use std::io::Read;
use thiserror::Error;

const QUANT8_MAGIC: &[u8; 4] = b"EPQ8";
const QUANT8_HEADER_LEN: usize = 16;
const MAX_QUANT_BLOCK_SIZE: usize = 1_048_576;
const MIN_ZSTD_LEVEL: i32 = -131_072;
const MAX_ZSTD_LEVEL: i32 = 22;

/// Unified error type for `epochfork-codec` (delta codecs, CAS store, SafeTensors, and GGUF).
#[derive(Debug, Error)]
pub enum CodecError {
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),
    #[error("invalid argument: {0}")]
    InvalidArg(String),
    #[error("corrupt data: {0}")]
    Corrupt(String),
    #[error("failpoint triggered: {0}")]
    Failpoint(String),
    #[error("not found: {0}")]
    NotFound(String),
}

/// Supported tensor element data types across EpochFork codecs, SafeTensors, and GGUF.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum Dtype {
    Bf16,
    Fp16,
    Fp32,
    Fp8E4M3,
    Fp8E5M2,
    Int8,
    U8,
}

impl Dtype {
    /// Byte width of a single element of this dtype.
    pub fn elem_bytes(&self) -> usize {
        match self {
            Self::Bf16 | Self::Fp16 => 2,
            Self::Fp32 => 4,
            Self::Fp8E4M3 | Self::Fp8E5M2 | Self::Int8 | Self::U8 => 1,
        }
    }

    /// Canonical lowercase EpochFork dtype identifier.
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Bf16 => "bf16",
            Self::Fp16 => "fp16",
            Self::Fp32 => "fp32",
            Self::Fp8E4M3 => "fp8_e4m3",
            Self::Fp8E5M2 => "fp8_e5m2",
            Self::Int8 => "int8",
            Self::U8 => "u8",
        }
    }

    /// Parses canonical or common SafeTensors/PyTorch dtype names (case-insensitive).
    pub fn from_str_name(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "bf16" | "bfloat16" => Some(Self::Bf16),
            "fp16" | "f16" | "float16" => Some(Self::Fp16),
            "fp32" | "f32" | "float32" => Some(Self::Fp32),
            "fp8_e4m3" | "f8_e4m3" | "fp8e4m3" | "float8_e4m3fn" => Some(Self::Fp8E4M3),
            "fp8_e5m2" | "f8_e5m2" | "fp8e5m2" | "float8_e5m2" => Some(Self::Fp8E5M2),
            "int8" | "i8" => Some(Self::Int8),
            "u8" | "uint8" => Some(Self::U8),
            _ => None,
        }
    }

    /// SafeTensors v1 canonical uppercase dtype token.
    pub(crate) fn safetensors_name(&self) -> &'static str {
        match self {
            Self::Bf16 => "BF16",
            Self::Fp16 => "F16",
            Self::Fp32 => "F32",
            Self::Fp8E4M3 => "F8_E4M3",
            Self::Fp8E5M2 => "F8_E5M2",
            Self::Int8 => "I8",
            Self::U8 => "U8",
        }
    }
}

/// On-disk encoding tag stored alongside compressed tensor payloads.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum DeltaEncoding {
    /// Current tensor bytes are bit-identical to the base tensor (0-byte payload).
    IdenticalToBase,
    /// Ordered-float ZigZag delta against `base` + MSB-first byte-plane transpose + Zstd.
    OrderedFloatDeltaZstd,
    /// Ordered-float ZigZag delta against an implicit zero base + byte-plane transpose + Zstd.
    OrderedFloatZeroBaseZstd,
    /// Ordered 8-bit / byte-plane ZigZag delta against `base` + Zstd.
    BytePlaneDeltaZstd,
    /// Lossy blockwise 8-bit absmax-scaled FP32 quantization + Zstd (for optimizer states).
    Quantized8BitZstd,
    /// Direct Zstd compression of raw little-endian bytes.
    RawZstd,
}

/// Configuration for delta encoding and optional blockwise quantization.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DeltaCodecConfig {
    pub zstd_level: i32,
    pub quant_block_size: usize,
}

impl Default for DeltaCodecConfig {
    fn default() -> Self {
        Self {
            zstd_level: 3,
            quant_block_size: 256,
        }
    }
}

impl DeltaCodecConfig {
    pub fn validate(&self) -> Result<(), CodecError> {
        if !(MIN_ZSTD_LEVEL..=MAX_ZSTD_LEVEL).contains(&self.zstd_level) {
            return Err(CodecError::InvalidArg(format!(
                "zstd_level {} out of supported range [{MIN_ZSTD_LEVEL}, {MAX_ZSTD_LEVEL}]",
                self.zstd_level
            )));
        }
        if self.quant_block_size == 0 || self.quant_block_size > MAX_QUANT_BLOCK_SIZE {
            return Err(CodecError::InvalidArg(format!(
                "quant_block_size {} must be in 1..={MAX_QUANT_BLOCK_SIZE}",
                self.quant_block_size
            )));
        }
        Ok(())
    }
}

// ---------------------------------------------------------------------------
// Scalar reference ordered-float bijections & ZigZag helpers (bit-identical to Zig SIMD kernels)
// ---------------------------------------------------------------------------

#[inline]
fn f16_to_ordered(bits: u16) -> u16 {
    let mask: u16 = if (bits & 0x8000) != 0 { 0xFFFF } else { 0x8000 };
    bits ^ mask
}

#[inline]
fn ordered_to_f16(ord: u16) -> u16 {
    let mask: u16 = if (ord & 0x8000) != 0 { 0x8000 } else { 0xFFFF };
    ord ^ mask
}

#[inline]
fn f32_to_ordered(bits: u32) -> u32 {
    let mask: u32 = if (bits & 0x8000_0000) != 0 {
        0xFFFF_FFFF
    } else {
        0x8000_0000
    };
    bits ^ mask
}

#[inline]
fn ordered_to_f32(ord: u32) -> u32 {
    let mask: u32 = if (ord & 0x8000_0000) != 0 {
        0x8000_0000
    } else {
        0xFFFF_FFFF
    };
    ord ^ mask
}

#[inline]
fn f8_to_ordered(bits: u8) -> u8 {
    let mask: u8 = if (bits & 0x80) != 0 { 0xFF } else { 0x80 };
    bits ^ mask
}

#[inline]
fn ordered_to_f8(ord: u8) -> u8 {
    let mask: u8 = if (ord & 0x80) != 0 { 0x80 } else { 0xFF };
    ord ^ mask
}

#[inline]
fn zigzag_u8(diff_u: u8) -> u8 {
    let diff_i = diff_u as i8;
    (diff_u << 1) ^ ((diff_i >> 7) as u8)
}

#[inline]
fn unzigzag_u8(zz: u8) -> u8 {
    (zz >> 1) ^ 0u8.wrapping_sub(zz & 1)
}

fn scalar_delta_encode_f16(cur: &[u16], base: &[u16], out_planes: &mut [u8]) {
    let n = cur.len();
    let (plane_hi, plane_lo) = out_planes.split_at_mut(n);
    for i in 0..n {
        let diff_u = f16_to_ordered(cur[i]).wrapping_sub(f16_to_ordered(base[i]));
        let diff_i = diff_u as i16;
        let zz = (diff_u << 1) ^ ((diff_i >> 15) as u16);
        plane_hi[i] = (zz >> 8) as u8;
        plane_lo[i] = zz as u8;
    }
}

fn scalar_delta_decode_f16(in_planes: &[u8], base: &[u16], out_cur: &mut [u16]) {
    let n = base.len();
    let (plane_hi, plane_lo) = in_planes.split_at(n);
    for i in 0..n {
        let zz = ((plane_hi[i] as u16) << 8) | (plane_lo[i] as u16);
        let diff_u = (zz >> 1) ^ 0u16.wrapping_sub(zz & 1);
        out_cur[i] = ordered_to_f16(f16_to_ordered(base[i]).wrapping_add(diff_u));
    }
}

fn scalar_delta_encode_fp32(cur: &[u32], base: &[u32], out_planes: &mut [u8]) {
    let n = cur.len();
    let (p3, rest) = out_planes.split_at_mut(n);
    let (p2, rest) = rest.split_at_mut(n);
    let (p1, p0) = rest.split_at_mut(n);
    for i in 0..n {
        let diff_u = f32_to_ordered(cur[i]).wrapping_sub(f32_to_ordered(base[i]));
        let diff_i = diff_u as i32;
        let zz = (diff_u << 1) ^ ((diff_i >> 31) as u32);
        p3[i] = (zz >> 24) as u8;
        p2[i] = (zz >> 16) as u8;
        p1[i] = (zz >> 8) as u8;
        p0[i] = zz as u8;
    }
}

fn scalar_delta_decode_fp32(in_planes: &[u8], base: &[u32], out_cur: &mut [u32]) {
    let n = base.len();
    let (p3, rest) = in_planes.split_at(n);
    let (p2, rest) = rest.split_at(n);
    let (p1, p0) = rest.split_at(n);
    for i in 0..n {
        let zz = ((p3[i] as u32) << 24)
            | ((p2[i] as u32) << 16)
            | ((p1[i] as u32) << 8)
            | (p0[i] as u32);
        let diff_u = (zz >> 1) ^ 0u32.wrapping_sub(zz & 1);
        out_cur[i] = ordered_to_f32(f32_to_ordered(base[i]).wrapping_add(diff_u));
    }
}

fn le_bytes_to_u16(bytes: &[u8]) -> Vec<u16> {
    let mut out = Vec::with_capacity(bytes.len() / 2);
    for chunk in bytes.chunks_exact(2) {
        out.push(u16::from_le_bytes([chunk[0], chunk[1]]));
    }
    out
}

fn u16_to_le_bytes(vals: &[u16]) -> Vec<u8> {
    let mut out = Vec::with_capacity(vals.len() * 2);
    for &v in vals {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

fn le_bytes_to_u32(bytes: &[u8]) -> Vec<u32> {
    let mut out = Vec::with_capacity(bytes.len() / 4);
    for chunk in bytes.chunks_exact(4) {
        out.push(u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]));
    }
    out
}

fn u32_to_le_bytes(vals: &[u32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(vals.len() * 4);
    for &v in vals {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

fn zstd_compress(raw: &[u8], level: i32) -> Result<Vec<u8>, CodecError> {
    if !(MIN_ZSTD_LEVEL..=MAX_ZSTD_LEVEL).contains(&level) {
        return Err(CodecError::InvalidArg(format!(
            "zstd_level {level} out of supported range [{MIN_ZSTD_LEVEL}, {MAX_ZSTD_LEVEL}]"
        )));
    }
    zstd::bulk::compress(raw, level)
        .map_err(|e| CodecError::Corrupt(format!("zstd compression failed: {e}")))
}

fn zstd_decompress_exact(compressed: &[u8], expected_len: usize) -> Result<Vec<u8>, CodecError> {
    let decoder = zstd::stream::read::Decoder::new(compressed)
        .map_err(|e| CodecError::Corrupt(format!("zstd decoder init failed: {e}")))?;
    let cap = expected_len.min(16 * 1024 * 1024);
    let mut out = Vec::with_capacity(cap);
    let limit = (expected_len as u64).saturating_add(1);
    decoder
        .take(limit)
        .read_to_end(&mut out)
        .map_err(|e| CodecError::Corrupt(format!("zstd decompression failed: {e}")))?;
    if out.len() != expected_len {
        return Err(CodecError::Corrupt(format!(
            "zstd decompressed length mismatch: expected {expected_len}, got {}",
            out.len()
        )));
    }
    Ok(out)
}

fn zstd_decompress_bounded(compressed: &[u8], max_len: usize) -> Result<Vec<u8>, CodecError> {
    let decoder = zstd::stream::read::Decoder::new(compressed)
        .map_err(|e| CodecError::Corrupt(format!("zstd decoder init failed: {e}")))?;
    let cap = max_len.min(16 * 1024 * 1024);
    let mut out = Vec::with_capacity(cap);
    let limit = (max_len as u64).saturating_add(1);
    decoder
        .take(limit)
        .read_to_end(&mut out)
        .map_err(|e| CodecError::Corrupt(format!("zstd decompression failed: {e}")))?;
    if out.len() > max_len {
        return Err(CodecError::Corrupt(format!(
            "zstd decompressed payload exceeds bound of {max_len} bytes"
        )));
    }
    Ok(out)
}

/// Losslessly encodes raw little-endian tensor bytes, optionally delta-encoded against `base`.
///
/// - When `base == Some(cur)`, immediately returns `(DeltaEncoding::IdenticalToBase, Vec::new())`
///   for 0-byte skipping of unchanged tensors.
/// - For `Bf16`, `Fp16`, and `Fp32`, applies ordered-float ZigZag delta + MSB-first byte-plane
///   transpose + Zstd, honoring `BackendOverride::ScalarOnly` vs `epochfork_core::delta_encode_*`.
/// - For `Fp8E4M3`, `Fp8E5M2`, `Int8`, and `U8`, applies ordered 8-bit ZigZag delta + Zstd when
///   `base` is provided (or zero-base ordered float for FP8 / raw Zstd for integers).
pub fn encode_delta_bytes(
    dtype: Dtype,
    cur: &[u8],
    base: Option<&[u8]>,
    zstd_level: i32,
) -> Result<(DeltaEncoding, Vec<u8>), CodecError> {
    check_failpoint("codec.delta.encode").map_err(CodecError::Failpoint)?;

    if !(MIN_ZSTD_LEVEL..=MAX_ZSTD_LEVEL).contains(&zstd_level) {
        return Err(CodecError::InvalidArg(format!(
            "zstd_level {zstd_level} out of supported range [{MIN_ZSTD_LEVEL}, {MAX_ZSTD_LEVEL}]"
        )));
    }

    let eb = dtype.elem_bytes();
    if cur.len() % eb != 0 {
        return Err(CodecError::InvalidArg(format!(
            "cur length {} is not aligned to {} element size ({eb} bytes)",
            cur.len(),
            dtype.as_str()
        )));
    }

    if let Some(b) = base {
        if b.len() != cur.len() {
            return Err(CodecError::InvalidArg(format!(
                "base length {} != cur length {}",
                b.len(),
                cur.len()
            )));
        }
        if cur == b {
            record_event(
                "codec",
                "delta_encode",
                format!("dtype={} len={} identical_to_base", dtype.as_str(), cur.len()),
                true,
            );
            return Ok((DeltaEncoding::IdenticalToBase, Vec::new()));
        }
    }

    let force_scalar = matches!(debug_config().backend_override, BackendOverride::ScalarOnly);

    let (encoding, compressed) = match dtype {
        Dtype::Bf16 | Dtype::Fp16 => {
            let mut planes = vec![0u8; cur.len()];
            if force_scalar {
                let cur_u16 = le_bytes_to_u16(cur);
                let base_u16 = match base {
                    Some(b) => le_bytes_to_u16(b),
                    None => vec![0u16; cur_u16.len()],
                };
                scalar_delta_encode_f16(&cur_u16, &base_u16, &mut planes);
            } else {
                let zero_buf;
                let base_bytes = match base {
                    Some(b) => b,
                    None => {
                        zero_buf = vec![0u8; cur.len()];
                        &zero_buf
                    }
                };
                if dtype == Dtype::Bf16 {
                    v2_delta_encode_bf16(cur, base_bytes, &mut planes)
                        .map_err(|e| CodecError::InvalidArg(e.to_string()))?;
                } else {
                    v2_delta_encode_fp16(cur, base_bytes, &mut planes)
                        .map_err(|e| CodecError::InvalidArg(e.to_string()))?;
                }
            }
            check_invariant(
                "codec",
                planes.len() == cur.len(),
                "f16 transposed plane length mismatch",
            )
            .map_err(CodecError::Corrupt)?;
            let enc = if base.is_some() {
                DeltaEncoding::OrderedFloatDeltaZstd
            } else {
                DeltaEncoding::OrderedFloatZeroBaseZstd
            };
            (enc, zstd_compress(&planes, zstd_level)?)
        }
        Dtype::Fp32 => {
            let mut planes = vec![0u8; cur.len()];
            if force_scalar {
                let cur_u32 = le_bytes_to_u32(cur);
                let base_u32 = match base {
                    Some(b) => le_bytes_to_u32(b),
                    None => vec![0u32; cur_u32.len()],
                };
                scalar_delta_encode_fp32(&cur_u32, &base_u32, &mut planes);
            } else {
                let zero_buf;
                let base_bytes = match base {
                    Some(b) => b,
                    None => {
                        zero_buf = vec![0u8; cur.len()];
                        &zero_buf
                    }
                };
                v2_delta_encode_fp32(cur, base_bytes, &mut planes)
                    .map_err(|e| CodecError::InvalidArg(e.to_string()))?;
            }
            check_invariant(
                "codec",
                planes.len() == cur.len(),
                "fp32 transposed plane length mismatch",
            )
            .map_err(CodecError::Corrupt)?;
            let enc = if base.is_some() {
                DeltaEncoding::OrderedFloatDeltaZstd
            } else {
                DeltaEncoding::OrderedFloatZeroBaseZstd
            };
            (enc, zstd_compress(&planes, zstd_level)?)
        }
        Dtype::Fp8E4M3 | Dtype::Fp8E5M2 => {
            let zz_buf = if force_scalar {
                let mut buf = Vec::with_capacity(cur.len());
                match base {
                    Some(b) => {
                        for (&c, &bv) in cur.iter().zip(b.iter()) {
                            let diff_u = f8_to_ordered(c).wrapping_sub(f8_to_ordered(bv));
                            buf.push(zigzag_u8(diff_u));
                        }
                    }
                    None => {
                        let zero_ord = f8_to_ordered(0);
                        for &c in cur {
                            let diff_u = f8_to_ordered(c).wrapping_sub(zero_ord);
                            buf.push(zigzag_u8(diff_u));
                        }
                    }
                }
                buf
            } else {
                let zero_buf;
                let base_bytes = match base {
                    Some(b) => b,
                    None => {
                        zero_buf = vec![0u8; cur.len()];
                        &zero_buf
                    }
                };
                let mut buf = vec![0u8; cur.len()];
                v2_delta_encode_fp8(cur, base_bytes, &mut buf)
                    .map_err(|e| CodecError::InvalidArg(e.to_string()))?;
                buf
            };
            let enc = if base.is_some() {
                DeltaEncoding::BytePlaneDeltaZstd
            } else {
                DeltaEncoding::OrderedFloatZeroBaseZstd
            };
            (enc, zstd_compress(&zz_buf, zstd_level)?)
        }
        Dtype::Int8 | Dtype::U8 => match base {
            Some(b) => {
                // For two's complement i8, `(c ^ 0x80).wrapping_sub(b ^ 0x80) == c.wrapping_sub(b)`.
                let zz_buf = if force_scalar {
                    let mut buf = Vec::with_capacity(cur.len());
                    for (&c, &bv) in cur.iter().zip(b.iter()) {
                        let diff_u = c.wrapping_sub(bv);
                        buf.push(zigzag_u8(diff_u));
                    }
                    buf
                } else {
                    let mut buf = vec![0u8; cur.len()];
                    v2_delta_encode_int8(cur, b, &mut buf)
                        .map_err(|e| CodecError::InvalidArg(e.to_string()))?;
                    buf
                };
                (
                    DeltaEncoding::BytePlaneDeltaZstd,
                    zstd_compress(&zz_buf, zstd_level)?,
                )
            }
            None => (DeltaEncoding::RawZstd, zstd_compress(cur, zstd_level)?),
        },
    };

    record_event(
        "codec",
        "delta_encode",
        format!(
            "dtype={} enc={encoding:?} raw={} compressed={}",
            dtype.as_str(),
            cur.len(),
            compressed.len()
        ),
        true,
    );
    Ok((encoding, compressed))
}

/// Inverse of [`encode_delta_bytes`] (and [`encode_quantized_fp32`]), validating exact output
/// length, alignment, Zstd bounds, and required `base` presence.
pub fn decode_delta_bytes(
    dtype: Dtype,
    enc: DeltaEncoding,
    compressed: &[u8],
    base: Option<&[u8]>,
    expected_raw_len: usize,
) -> Result<Vec<u8>, CodecError> {
    let eb = dtype.elem_bytes();
    if expected_raw_len % eb != 0 {
        return Err(CodecError::InvalidArg(format!(
            "expected_raw_len {expected_raw_len} is not aligned to {} element size ({eb} bytes)",
            dtype.as_str()
        )));
    }

    fn require_base<'a>(
        base_opt: Option<&'a [u8]>,
        enc: DeltaEncoding,
        expected_raw_len: usize,
    ) -> Result<&'a [u8], CodecError> {
        let b = base_opt.ok_or_else(|| {
            CodecError::InvalidArg(format!("encoding {enc:?} requires a base tensor"))
        })?;
        if b.len() != expected_raw_len {
            return Err(CodecError::InvalidArg(format!(
                "base length {} != expected_raw_len {expected_raw_len}",
                b.len()
            )));
        }
        Ok(b)
    }

    let force_scalar = matches!(debug_config().backend_override, BackendOverride::ScalarOnly);

    let out = match enc {
        DeltaEncoding::IdenticalToBase => {
            if !compressed.is_empty() {
                return Err(CodecError::Corrupt(format!(
                    "IdenticalToBase must have empty payload, got {} bytes",
                    compressed.len()
                )));
            }
            require_base(base, enc, expected_raw_len)?.to_vec()
        }
        DeltaEncoding::RawZstd => zstd_decompress_exact(compressed, expected_raw_len)?,
        DeltaEncoding::OrderedFloatDeltaZstd => {
            let b = require_base(base, enc, expected_raw_len)?;
            let planes = zstd_decompress_exact(compressed, expected_raw_len)?;
            decode_ordered_float_planes(dtype, &planes, Some(b), force_scalar)?
        }
        DeltaEncoding::OrderedFloatZeroBaseZstd => {
            let planes = zstd_decompress_exact(compressed, expected_raw_len)?;
            decode_ordered_float_planes(dtype, &planes, None, force_scalar)?
        }
        DeltaEncoding::BytePlaneDeltaZstd => {
            let b = require_base(base, enc, expected_raw_len)?;
            let planes = zstd_decompress_exact(compressed, expected_raw_len)?;
            match dtype {
                Dtype::Fp8E4M3 | Dtype::Fp8E5M2 => {
                    if force_scalar {
                        let mut out = Vec::with_capacity(expected_raw_len);
                        for (&zz, &bv) in planes.iter().zip(b.iter()) {
                            let diff_u = unzigzag_u8(zz);
                            out.push(ordered_to_f8(f8_to_ordered(bv).wrapping_add(diff_u)));
                        }
                        out
                    } else {
                        let mut out = vec![0u8; expected_raw_len];
                        v2_delta_decode_fp8(&planes, b, &mut out)
                            .map_err(|e| CodecError::Corrupt(e.to_string()))?;
                        out
                    }
                }
                Dtype::Int8 | Dtype::U8 => {
                    if force_scalar {
                        let mut out = Vec::with_capacity(expected_raw_len);
                        for (&zz, &bv) in planes.iter().zip(b.iter()) {
                            let diff_u = unzigzag_u8(zz);
                            out.push(bv.wrapping_add(diff_u));
                        }
                        out
                    } else {
                        let mut out = vec![0u8; expected_raw_len];
                        v2_delta_decode_int8(&planes, b, &mut out)
                            .map_err(|e| CodecError::Corrupt(e.to_string()))?;
                        out
                    }
                }
                Dtype::Bf16 | Dtype::Fp16 | Dtype::Fp32 => {
                    let n = expected_raw_len / eb;
                    let mut out = vec![0u8; expected_raw_len];
                    for byte_idx in 0..eb {
                        let plane = &planes[byte_idx * n..(byte_idx + 1) * n];
                        for elem_idx in 0..n {
                            let off = elem_idx * eb + byte_idx;
                            out[off] = b[off].wrapping_add(unzigzag_u8(plane[elem_idx]));
                        }
                    }
                    out
                }
            }
        }
        DeltaEncoding::Quantized8BitZstd => {
            if dtype != Dtype::Fp32 {
                return Err(CodecError::InvalidArg(format!(
                    "Quantized8BitZstd only supports Fp32, got {}",
                    dtype.as_str()
                )));
            }
            let num_elems = expected_raw_len / 4;
            let max_quant_len = QUANT8_HEADER_LEN
                .checked_add(
                    num_elems
                        .checked_mul(5)
                        .ok_or_else(|| CodecError::InvalidArg("quantized size overflow".into()))?,
                )
                .ok_or_else(|| CodecError::InvalidArg("quantized size overflow".into()))?;
            let quantized = zstd_decompress_bounded(compressed, max_quant_len)?;
            dequantize_fp32_blockwise_i8(&quantized, expected_raw_len)?
        }
    };

    check_invariant(
        "codec",
        out.len() == expected_raw_len,
        "decoded tensor length mismatch",
    )
    .map_err(CodecError::Corrupt)?;

    Ok(out)
}

fn decode_ordered_float_planes(
    dtype: Dtype,
    planes: &[u8],
    base: Option<&[u8]>,
    force_scalar: bool,
) -> Result<Vec<u8>, CodecError> {
    match dtype {
        Dtype::Bf16 | Dtype::Fp16 => {
            if force_scalar {
                let n = planes.len() / 2;
                let base_u16 = match base {
                    Some(b) => le_bytes_to_u16(b),
                    None => vec![0u16; n],
                };
                let mut out_u16 = vec![0u16; n];
                scalar_delta_decode_f16(planes, &base_u16, &mut out_u16);
                Ok(u16_to_le_bytes(&out_u16))
            } else {
                let zero_buf;
                let base_bytes = match base {
                    Some(b) => b,
                    None => {
                        zero_buf = vec![0u8; planes.len()];
                        &zero_buf
                    }
                };
                let mut out = vec![0u8; planes.len()];
                if dtype == Dtype::Bf16 {
                    v2_delta_decode_bf16(planes, base_bytes, &mut out)
                        .map_err(|e| CodecError::Corrupt(e.to_string()))?;
                } else {
                    v2_delta_decode_fp16(planes, base_bytes, &mut out)
                        .map_err(|e| CodecError::Corrupt(e.to_string()))?;
                }
                Ok(out)
            }
        }
        Dtype::Fp32 => {
            if force_scalar {
                let n = planes.len() / 4;
                let base_u32 = match base {
                    Some(b) => le_bytes_to_u32(b),
                    None => vec![0u32; n],
                };
                let mut out_u32 = vec![0u32; n];
                scalar_delta_decode_fp32(planes, &base_u32, &mut out_u32);
                Ok(u32_to_le_bytes(&out_u32))
            } else {
                let zero_buf;
                let base_bytes = match base {
                    Some(b) => b,
                    None => {
                        zero_buf = vec![0u8; planes.len()];
                        &zero_buf
                    }
                };
                let mut out = vec![0u8; planes.len()];
                v2_delta_decode_fp32(planes, base_bytes, &mut out)
                    .map_err(|e| CodecError::Corrupt(e.to_string()))?;
                Ok(out)
            }
        }
        Dtype::Fp8E4M3 | Dtype::Fp8E5M2 => {
            if force_scalar {
                let mut out = Vec::with_capacity(planes.len());
                match base {
                    Some(b) => {
                        for (&zz, &bv) in planes.iter().zip(b.iter()) {
                            let diff_u = unzigzag_u8(zz);
                            out.push(ordered_to_f8(f8_to_ordered(bv).wrapping_add(diff_u)));
                        }
                    }
                    None => {
                        let zero_ord = f8_to_ordered(0);
                        for &zz in planes {
                            let diff_u = unzigzag_u8(zz);
                            out.push(ordered_to_f8(zero_ord.wrapping_add(diff_u)));
                        }
                    }
                }
                Ok(out)
            } else {
                let zero_buf;
                let base_bytes = match base {
                    Some(b) => b,
                    None => {
                        zero_buf = vec![0u8; planes.len()];
                        &zero_buf
                    }
                };
                let mut out = vec![0u8; planes.len()];
                v2_delta_decode_fp8(planes, base_bytes, &mut out)
                    .map_err(|e| CodecError::Corrupt(e.to_string()))?;
                Ok(out)
            }
        }
        Dtype::Int8 | Dtype::U8 => Err(CodecError::InvalidArg(format!(
            "ordered-float encoding is invalid for integer dtype {}",
            dtype.as_str()
        ))),
    }
}

/// Blockwise symmetric 8-bit absmax quantizer for FP32 optimizer states (Adam `m`/`v`).
///
/// Format:
/// - `[0..4]`: magic `b"EPQ8"`
/// - `[4..8]`: `block_size: u32` LE (`1..=1_048_576`)
/// - `[8..16]`: `num_elems: u64` LE
/// - next `num_blocks * 4` bytes: per-block FP32 `absmax` scales (LE)
/// - next `num_elems` bytes: signed `i8` quantized values in `[-127, 127]`
///
/// Fails closed if any input FP32 element is `NaN` or `±Inf`.
pub fn quantize_fp32_blockwise_i8(
    fp32_bytes: &[u8],
    block_size: usize,
) -> Result<Vec<u8>, CodecError> {
    if fp32_bytes.len() % 4 != 0 {
        return Err(CodecError::InvalidArg(format!(
            "fp32_bytes length {} is not a multiple of 4",
            fp32_bytes.len()
        )));
    }
    if block_size == 0 || block_size > MAX_QUANT_BLOCK_SIZE {
        return Err(CodecError::InvalidArg(format!(
            "block_size {block_size} must be in 1..={MAX_QUANT_BLOCK_SIZE}"
        )));
    }

    let num_elems = fp32_bytes.len() / 4;
    let num_blocks = if num_elems == 0 {
        0
    } else {
        num_elems.div_ceil(block_size)
    };

    let total_len = QUANT8_HEADER_LEN
        .checked_add(
            num_blocks
                .checked_mul(4)
                .ok_or_else(|| CodecError::InvalidArg("quantized scale buffer overflow".into()))?,
        )
        .and_then(|v| v.checked_add(num_elems))
        .ok_or_else(|| CodecError::InvalidArg("quantized output buffer overflow".into()))?;

    let mut out = Vec::with_capacity(total_len);
    out.extend_from_slice(QUANT8_MAGIC);
    out.extend_from_slice(&(block_size as u32).to_le_bytes());
    out.extend_from_slice(&(num_elems as u64).to_le_bytes());

    let scales_offset = out.len();
    out.resize(scales_offset + num_blocks * 4, 0u8);

    let mut vals = Vec::with_capacity(num_elems);
    for chunk in fp32_bytes.chunks_exact(4) {
        let f = f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
        if !f.is_finite() {
            return Err(CodecError::InvalidArg(
                "cannot quantize non-finite FP32 value (NaN or Inf)".into(),
            ));
        }
        vals.push(f);
    }

    for (block_idx, block) in vals.chunks(block_size).enumerate() {
        let mut absmax = 0.0f32;
        for &v in block {
            let a = v.abs();
            if a > absmax {
                absmax = a;
            }
        }
        let s_pos = scales_offset + block_idx * 4;
        out[s_pos..s_pos + 4].copy_from_slice(&absmax.to_le_bytes());

        if absmax == 0.0 {
            out.resize(out.len() + block.len(), 0u8);
        } else {
            let inv_scale = 127.0f32 / absmax;
            for &v in block {
                let q = (v * inv_scale).round().clamp(-127.0, 127.0) as i8;
                out.push(q as u8);
            }
        }
    }

    check_invariant(
        "codec",
        out.len() == total_len,
        "quantized buffer length mismatch",
    )
    .map_err(CodecError::Corrupt)?;

    Ok(out)
}

/// Inverse of [`quantize_fp32_blockwise_i8`], reconstructing FP32 little-endian bytes.
pub fn dequantize_fp32_blockwise_i8(
    quantized: &[u8],
    expected_fp32_bytes: usize,
) -> Result<Vec<u8>, CodecError> {
    if expected_fp32_bytes % 4 != 0 {
        return Err(CodecError::InvalidArg(format!(
            "expected_fp32_bytes {expected_fp32_bytes} is not a multiple of 4"
        )));
    }
    if quantized.len() < QUANT8_HEADER_LEN {
        return Err(CodecError::Corrupt(format!(
            "quantized payload too short: {} bytes",
            quantized.len()
        )));
    }
    if &quantized[0..4] != QUANT8_MAGIC {
        return Err(CodecError::Corrupt("invalid EPQ8 quantization magic".into()));
    }

    let block_size =
        u32::from_le_bytes([quantized[4], quantized[5], quantized[6], quantized[7]]) as usize;
    if block_size == 0 || block_size > MAX_QUANT_BLOCK_SIZE {
        return Err(CodecError::Corrupt(format!(
            "invalid quantized block_size {block_size}"
        )));
    }

    let num_elems_u64 = u64::from_le_bytes([
        quantized[8],
        quantized[9],
        quantized[10],
        quantized[11],
        quantized[12],
        quantized[13],
        quantized[14],
        quantized[15],
    ]);
    let expected_elems = (expected_fp32_bytes / 4) as u64;
    if num_elems_u64 != expected_elems {
        return Err(CodecError::Corrupt(format!(
            "quantized num_elems {num_elems_u64} != expected {expected_elems}"
        )));
    }
    let num_elems = expected_fp32_bytes / 4;
    let num_blocks = if num_elems == 0 {
        0
    } else {
        num_elems.div_ceil(block_size)
    };

    let scales_bytes = num_blocks
        .checked_mul(4)
        .ok_or_else(|| CodecError::Corrupt("quantized scale size overflow".into()))?;
    let expected_quant_len = QUANT8_HEADER_LEN
        .checked_add(scales_bytes)
        .and_then(|v| v.checked_add(num_elems))
        .ok_or_else(|| CodecError::Corrupt("quantized payload size overflow".into()))?;
    if quantized.len() != expected_quant_len {
        return Err(CodecError::Corrupt(format!(
            "quantized payload length {} != expected {expected_quant_len}",
            quantized.len()
        )));
    }

    let scales_slice = &quantized[QUANT8_HEADER_LEN..QUANT8_HEADER_LEN + scales_bytes];
    let data_slice = &quantized[QUANT8_HEADER_LEN + scales_bytes..];

    let mut out = Vec::with_capacity(expected_fp32_bytes);
    for (block_idx, q_block) in data_slice.chunks(block_size).enumerate() {
        let s_off = block_idx * 4;
        let absmax = f32::from_le_bytes([
            scales_slice[s_off],
            scales_slice[s_off + 1],
            scales_slice[s_off + 2],
            scales_slice[s_off + 3],
        ]);
        if !absmax.is_finite() || absmax < 0.0 {
            return Err(CodecError::Corrupt(format!(
                "corrupt quantized block {block_idx} scale: {absmax}"
            )));
        }
        let step = absmax / 127.0f32;
        for &q_u8 in q_block {
            let val = (q_u8 as i8 as f32) * step;
            out.extend_from_slice(&val.to_le_bytes());
        }
    }

    check_invariant(
        "codec",
        out.len() == expected_fp32_bytes,
        "dequantized output length mismatch",
    )
    .map_err(CodecError::Corrupt)?;

    Ok(out)
}

/// Convenience helper combining [`quantize_fp32_blockwise_i8`] with Zstd compression so the
/// result can be decoded directly via [`decode_delta_bytes`] with [`DeltaEncoding::Quantized8BitZstd`].
pub fn encode_quantized_fp32(
    fp32_bytes: &[u8],
    block_size: usize,
    zstd_level: i32,
) -> Result<(DeltaEncoding, Vec<u8>), CodecError> {
    check_failpoint("codec.delta.encode").map_err(CodecError::Failpoint)?;
    let quantized = quantize_fp32_blockwise_i8(fp32_bytes, block_size)?;
    let compressed = zstd_compress(&quantized, zstd_level)?;
    Ok((DeltaEncoding::Quantized8BitZstd, compressed))
}
