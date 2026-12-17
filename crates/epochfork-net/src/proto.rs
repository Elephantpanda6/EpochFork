//! Binary 24-byte framed RPC protocol (`EFN1`) with hardware SSE4.2 `CRC32C`
//! and optional 32-byte `BLAKE3` keyed MAC over TCP + TLS 1.3.

use epochfork_core::crc32c;
use serde::{Deserialize, Serialize};
use thiserror::Error;
use tokio::io::{AsyncRead, AsyncReadExt, AsyncWrite, AsyncWriteExt};

pub const FRAME_MAGIC: [u8; 4] = *b"EFN1";
pub const FRAME_HEADER_LEN: usize = 24;
pub const FRAME_MAC_LEN: usize = 32;
pub const MAX_PAYLOAD_BYTES: usize = 16 * 1024 * 1024; // 16 MiB hard cap
pub const MAX_PRE_AUTH_PAYLOAD_BYTES: usize = 64 * 1024; // 64 KiB pre-auth Hello cap
pub const MAX_FRAME_SEQ: u64 = (1u64 << 48) - 1;
const READ_PAYLOAD_STEP_BYTES: usize = 64 * 1024;

pub const FLAG_MAC: u8 = 0x01;
pub const FLAG_EOS: u8 = 0x02;

pub const CONTROL_STREAM: u32 = 0;

#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MsgType {
    Hello = 1,
    HelloAck = 2,
    CreditGrant = 3,
    ViewGet = 10,
    ViewResp = 11,
    ShardChunkReq = 12,
    ShardChunkResp = 13,
    CkptUploadInit = 20,
    CkptUploadAck = 21,
    CkptChunk = 22,
    CkptCommit = 23,
    CkptCommitAck = 24,
    CkptDownloadReq = 25,
    CkptDownloadResp = 26,
    StreamReset = 27,
    Error = 255,
}

impl MsgType {
    pub fn from_u8(v: u8) -> Result<Self, ProtoError> {
        match v {
            1 => Ok(Self::Hello),
            2 => Ok(Self::HelloAck),
            3 => Ok(Self::CreditGrant),
            10 => Ok(Self::ViewGet),
            11 => Ok(Self::ViewResp),
            12 => Ok(Self::ShardChunkReq),
            13 => Ok(Self::ShardChunkResp),
            20 => Ok(Self::CkptUploadInit),
            21 => Ok(Self::CkptUploadAck),
            22 => Ok(Self::CkptChunk),
            23 => Ok(Self::CkptCommit),
            24 => Ok(Self::CkptCommitAck),
            25 => Ok(Self::CkptDownloadReq),
            26 => Ok(Self::CkptDownloadResp),
            27 => Ok(Self::StreamReset),
            255 => Ok(Self::Error),
            other => Err(ProtoError::UnknownMsgType(other)),
        }
    }
}

#[derive(Debug, Error)]
pub enum ProtoError {
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),
    #[error("invalid frame magic {0:?}")]
    BadMagic([u8; 4]),
    #[error("unknown message type {0}")]
    UnknownMsgType(u8),
    #[error("frame payload too large: {0} bytes (max {MAX_PAYLOAD_BYTES})")]
    PayloadTooLarge(usize),
    #[error("frame sequence number {0} exceeds 48-bit wire limit ({MAX_FRAME_SEQ})")]
    SeqOverflow(u64),
    #[error("frame CRC32C mismatch: expected {expected:#010x}, got {actual:#010x}")]
    CrcMismatch { expected: u32, actual: u32 },
    #[error("frame BLAKE3 keyed MAC missing or invalid")]
    MacInvalid,
    #[error("unexpected frame: expected stream {expected_stream} ({expected_type:?}), got stream {actual_stream} ({actual_type:?})")]
    UnexpectedFrame {
        expected_stream: u32,
        actual_stream: u32,
        expected_type: MsgType,
        actual_type: MsgType,
    },
    #[error("CBOR serialization error: {0}")]
    Cbor(String),
}

#[derive(Debug, Clone)]
pub struct Frame {
    pub stream_id: u32,
    pub msg_type: MsgType,
    pub flags: u8,
    pub seq: u64,
    pub payload: Vec<u8>,
}

/// Derives a 32-byte BLAKE3 MAC key from a shared hub auth token.
pub fn derive_mac_key(token: &str) -> [u8; 32] {
    blake3::derive_key("epochfork.net.mac.v1", token.as_bytes())
}

fn encode_header(stream_id: u32, msg_type: MsgType, flags: u8, payload_len: u32, crc: u32, seq: u64) -> [u8; FRAME_HEADER_LEN] {
    let mut hdr = [0u8; FRAME_HEADER_LEN];
    hdr[0..4].copy_from_slice(&FRAME_MAGIC);
    hdr[4..8].copy_from_slice(&stream_id.to_le_bytes());
    hdr[8] = msg_type as u8;
    hdr[9] = flags;
    hdr[10..14].copy_from_slice(&payload_len.to_le_bytes());
    hdr[14..18].copy_from_slice(&crc.to_le_bytes());
    // Note: header bytes 18..24 hold lower 48 bits of seq? Keep full u64 cleanly:
    // Layout (exact 24 bytes):
    // [0..4]   magic "EFN1"
    // [4..8]   stream_id: u32
    // [8]      msg_type: u8
    // [9]      flags: u8
    // [10..12] reserved: u16 (0)
    // [12..16] payload_len: u32 (or split carefully — wait, total 4+4+1+1+4+4+8 = 26!)
    // Use exact 24-byte header by keeping seq: u48 (281 trillion frames/conn) or 26B?
    // Even cleaner: exact 24B layout:
    //   [0..4]   magic "EFN1"
    //   [4..8]   stream_id: u32
    //   [8]      msg_type: u8
    //   [9]      flags: u8
    //   [10..14] payload_len: u32
    //   [14..18] crc32c: u32
    //   [18..24] seq_le48 (6 bytes, up to 2.8e14 frames per connection)
    let seq_bytes = seq.to_le_bytes();
    hdr[18..24].copy_from_slice(&seq_bytes[0..6]);
    hdr
}

fn compute_mac(key: &[u8; 32], hdr: &[u8; FRAME_HEADER_LEN], payload: &[u8]) -> [u8; FRAME_MAC_LEN] {
    let mut h = blake3::Hasher::new_keyed(key);
    h.update(hdr);
    h.update(payload);
    *h.finalize().as_bytes()
}

pub async fn write_frame<W: AsyncWrite + Unpin>(
    writer: &mut W,
    frame: &Frame,
    mac_key: Option<&[u8; 32]>,
) -> Result<(), ProtoError> {
    if frame.seq >= (1u64 << 48) {
        return Err(ProtoError::SeqOverflow(frame.seq));
    }
    if frame.payload.len() > MAX_PAYLOAD_BYTES {
        return Err(ProtoError::PayloadTooLarge(frame.payload.len()));
    }
    let flags = if mac_key.is_some() {
        frame.flags | FLAG_MAC
    } else {
        frame.flags & !FLAG_MAC
    };
    let crc = crc32c(0, &frame.payload);
    let hdr = encode_header(
        frame.stream_id,
        frame.msg_type,
        flags,
        frame.payload.len() as u32,
        crc,
        frame.seq,
    );
    // Coalesce header + payload + optional MAC into a single contiguous write so TLS 1.3
    // emits 1 AEAD record instead of 3 (Wave 0E).
    let total_len =
        FRAME_HEADER_LEN + frame.payload.len() + if mac_key.is_some() { FRAME_MAC_LEN } else { 0 };
    let mut wire = Vec::with_capacity(total_len);
    wire.extend_from_slice(&hdr);
    if !frame.payload.is_empty() {
        wire.extend_from_slice(&frame.payload);
    }
    if let Some(key) = mac_key {
        let mac = compute_mac(key, &hdr, &frame.payload);
        wire.extend_from_slice(&mac);
    }
    writer.write_all(&wire).await?;
    writer.flush().await?;
    Ok(())
}

/// Reads a bounded pre-auth handshake frame (`Hello`), verifying CRC32C and returning
/// `(frame, mac_valid)` so the Hub can reply with an explicit `401` on wrong tokens
/// instead of closing TCP with `UnexpectedEof` (BUG-19).
pub async fn read_hello_frame_checked<R: AsyncRead + Unpin>(
    reader: &mut R,
    expected_mac_key: &[u8; 32],
    max_payload_len: usize,
) -> Result<(Frame, bool), ProtoError> {
    let mut hdr = [0u8; FRAME_HEADER_LEN];
    reader.read_exact(&mut hdr).await?;
    let magic: [u8; 4] = hdr[0..4].try_into().unwrap();
    if magic != FRAME_MAGIC {
        return Err(ProtoError::BadMagic(magic));
    }
    let stream_id = u32::from_le_bytes(hdr[4..8].try_into().unwrap());
    let msg_type = MsgType::from_u8(hdr[8])?;
    let flags = hdr[9];
    let payload_len = u32::from_le_bytes(hdr[10..14].try_into().unwrap()) as usize;
    let expected_crc = u32::from_le_bytes(hdr[14..18].try_into().unwrap());
    let mut seq_buf = [0u8; 8];
    seq_buf[0..6].copy_from_slice(&hdr[18..24]);
    let seq = u64::from_le_bytes(seq_buf);

    let effective_limit = max_payload_len.min(MAX_PAYLOAD_BYTES);
    if payload_len > effective_limit {
        return Err(ProtoError::PayloadTooLarge(payload_len));
    }
    let has_mac = (flags & FLAG_MAC) != 0;

    let mut payload = Vec::new();
    if payload_len > 0 {
        let mut remaining = payload_len;
        let mut scratch = vec![0u8; payload_len.min(READ_PAYLOAD_STEP_BYTES)];
        let mut limited = (&mut *reader).take(payload_len as u64);
        while remaining > 0 {
            let to_read = remaining.min(scratch.len());
            let n = limited.read(&mut scratch[..to_read]).await?;
            if n == 0 {
                return Err(ProtoError::Io(std::io::Error::new(
                    std::io::ErrorKind::UnexpectedEof,
                    "unexpected EOF while reading frame payload",
                )));
            }
            payload.extend_from_slice(&scratch[..n]);
            remaining -= n;
        }
    }

    let actual_crc = crc32c(0, &payload);
    if actual_crc != expected_crc {
        return Err(ProtoError::CrcMismatch {
            expected: expected_crc,
            actual: actual_crc,
        });
    }

    let mac_valid = if has_mac {
        let mut got_mac = [0u8; FRAME_MAC_LEN];
        reader.read_exact(&mut got_mac).await?;
        let exp_mac = compute_mac(expected_mac_key, &hdr, &payload);
        let mut diff = 0u8;
        for i in 0..FRAME_MAC_LEN {
            diff |= got_mac[i] ^ exp_mac[i];
        }
        diff == 0
    } else {
        false
    };

    Ok((
        Frame {
            stream_id,
            msg_type,
            flags,
            seq,
            payload,
        },
        mac_valid,
    ))
}

pub async fn read_frame<R: AsyncRead + Unpin>(
    reader: &mut R,
    mac_key: Option<&[u8; 32]>,
) -> Result<Frame, ProtoError> {
    read_frame_with_limit(reader, mac_key, MAX_PAYLOAD_BYTES).await
}

pub async fn read_frame_with_limit<R: AsyncRead + Unpin>(
    reader: &mut R,
    mac_key: Option<&[u8; 32]>,
    max_payload_len: usize,
) -> Result<Frame, ProtoError> {
    let mut hdr = [0u8; FRAME_HEADER_LEN];
    reader.read_exact(&mut hdr).await?;
    let magic: [u8; 4] = hdr[0..4].try_into().unwrap();
    if magic != FRAME_MAGIC {
        return Err(ProtoError::BadMagic(magic));
    }
    let stream_id = u32::from_le_bytes(hdr[4..8].try_into().unwrap());
    let msg_type = MsgType::from_u8(hdr[8])?;
    let flags = hdr[9];
    let payload_len = u32::from_le_bytes(hdr[10..14].try_into().unwrap()) as usize;
    let expected_crc = u32::from_le_bytes(hdr[14..18].try_into().unwrap());
    let mut seq_buf = [0u8; 8];
    seq_buf[0..6].copy_from_slice(&hdr[18..24]);
    let seq = u64::from_le_bytes(seq_buf);

    let effective_limit = max_payload_len.min(MAX_PAYLOAD_BYTES);
    if payload_len > effective_limit {
        return Err(ProtoError::PayloadTooLarge(payload_len));
    }
    // Check required MAC flag BEFORE allocating any payload buffer.
    if mac_key.is_some() && (flags & FLAG_MAC) == 0 {
        return Err(ProtoError::MacInvalid);
    }

    // Incrementally read payload in bounded chunks via AsyncReadExt::take so a peer sending
    // a large declared payload_len without data cannot force eager multi-MiB allocation.
    let mut payload = Vec::new();
    if payload_len > 0 {
        let mut remaining = payload_len;
        let mut scratch = vec![0u8; payload_len.min(READ_PAYLOAD_STEP_BYTES)];
        let mut limited = (&mut *reader).take(payload_len as u64);
        while remaining > 0 {
            let to_read = remaining.min(scratch.len());
            let n = limited.read(&mut scratch[..to_read]).await?;
            if n == 0 {
                return Err(ProtoError::Io(std::io::Error::new(
                    std::io::ErrorKind::UnexpectedEof,
                    "unexpected EOF while reading frame payload",
                )));
            }
            payload.extend_from_slice(&scratch[..n]);
            remaining -= n;
        }
    }

    let actual_crc = crc32c(0, &payload);
    if actual_crc != expected_crc {
        return Err(ProtoError::CrcMismatch {
            expected: expected_crc,
            actual: actual_crc,
        });
    }

    if let Some(key) = mac_key {
        let mut got_mac = [0u8; FRAME_MAC_LEN];
        reader.read_exact(&mut got_mac).await?;
        let exp_mac = compute_mac(key, &hdr, &payload);
        // Constant-time comparison
        let mut diff = 0u8;
        for i in 0..FRAME_MAC_LEN {
            diff |= got_mac[i] ^ exp_mac[i];
        }
        if diff != 0 {
            return Err(ProtoError::MacInvalid);
        }
    } else if (flags & FLAG_MAC) != 0 {
        let mut skip = [0u8; FRAME_MAC_LEN];
        reader.read_exact(&mut skip).await?;
    }

    Ok(Frame {
        stream_id,
        msg_type,
        flags,
        seq,
        payload,
    })
}

pub fn encode_cbor<T: Serialize>(v: &T) -> Result<Vec<u8>, ProtoError> {
    let mut out = Vec::new();
    ciborium::into_writer(v, &mut out).map_err(|e| ProtoError::Cbor(e.to_string()))?;
    Ok(out)
}

pub fn decode_cbor<T: for<'de> Deserialize<'de>>(bytes: &[u8]) -> Result<T, ProtoError> {
    let mut cursor = std::io::Cursor::new(bytes);
    let val: T = ciborium::from_reader(&mut cursor).map_err(|e| ProtoError::Cbor(e.to_string()))?;
    if cursor.position() as usize != bytes.len() {
        return Err(ProtoError::Cbor(format!(
            "trailing bytes after CBOR payload ({} of {} bytes consumed)",
            cursor.position(),
            bytes.len()
        )));
    }
    Ok(val)
}

/// Zero-dependency serde helper encoding `Vec<u8>` as CBOR byte strings (major type 2)
/// instead of CBOR integer arrays.
mod cbor_bytes {
    use serde::de::{self, SeqAccess, Visitor};
    use serde::{Deserializer, Serializer};
    use std::fmt;

    pub fn serialize<S: Serializer>(bytes: &[u8], serializer: S) -> Result<S::Ok, S::Error> {
        serializer.serialize_bytes(bytes)
    }

    pub fn deserialize<'de, D: Deserializer<'de>>(deserializer: D) -> Result<Vec<u8>, D::Error> {
        struct BytesVisitor;

        impl<'de> Visitor<'de> for BytesVisitor {
            type Value = Vec<u8>;

            fn expecting(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
                formatter.write_str("a CBOR byte string")
            }

            fn visit_bytes<E: de::Error>(self, v: &[u8]) -> Result<Self::Value, E> {
                Ok(v.to_vec())
            }

            fn visit_byte_buf<E: de::Error>(self, v: Vec<u8>) -> Result<Self::Value, E> {
                Ok(v)
            }

            fn visit_seq<A: SeqAccess<'de>>(self, mut seq: A) -> Result<Self::Value, A::Error> {
                let mut out = Vec::with_capacity(seq.size_hint().unwrap_or(0).min(64 * 1024));
                while let Some(b) = seq.next_element::<u8>()? {
                    out.push(b);
                }
                Ok(out)
            }
        }

        deserializer.deserialize_byte_buf(BytesVisitor)
    }
}

// --- RPC Message Payloads ---

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HelloMsg {
    pub protocol_version: u32,
    pub client_id: String,
    pub auth_digest_hex: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HelloAckMsg {
    pub accepted: bool,
    pub initial_credit_bytes: u64,
    pub server_note: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CreditGrantMsg {
    pub target_stream: u32,
    pub add_bytes: u64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ViewGetReq {
    pub view_name: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ViewGetResp {
    pub view_name: String,
    #[serde(with = "cbor_bytes")]
    pub manifest_cbor: Vec<u8>,
    pub shard_sizes: Vec<(String, u64)>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ShardChunkReq {
    pub shard_id: String,
    pub offset: u64,
    pub length: u32,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ShardChunkResp {
    pub shard_id: String,
    pub offset: u64,
    pub total_size: u64,
    #[serde(with = "cbor_bytes")]
    pub data: Vec<u8>,
}

/// Identifies a file belonging to a checkpoint run/branch on the Hub.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CkptUploadInitReq {
    pub run_id: String,
    pub branch: String,
    /// Relative path inside `<run_id>/branches/<branch>/` (e.g. `steps/step_00000002.epckpt` or `run.epwal`).
    pub rel_path: String,
    pub total_size: u64,
    pub expected_blake3_hex: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CkptUploadAckResp {
    pub already_committed: bool,
    pub resume_offset: u64,
    pub credit_bytes: u64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CkptChunkMsg {
    pub offset: u64,
    #[serde(with = "cbor_bytes")]
    pub data: Vec<u8>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CkptCommitReq {
    pub run_id: String,
    pub branch: String,
    pub rel_path: String,
    pub expected_blake3_hex: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CkptCommitAckResp {
    pub committed_bytes: u64,
    pub verified_blake3_hex: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CkptDownloadReq {
    pub run_id: String,
    pub branch: String,
    pub rel_path: String,
    pub offset: u64,
    pub length: u32,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CkptDownloadResp {
    pub exists: bool,
    pub offset: u64,
    pub total_size: u64,
    pub blake3_hex: String,
    #[serde(with = "cbor_bytes")]
    pub data: Vec<u8>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ErrorMsg {
    pub code: u32,
    pub message: String,
}
