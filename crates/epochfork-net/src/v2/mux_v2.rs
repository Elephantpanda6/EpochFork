//! Full-duplex pipelined multiplexed framing (`EFN2`) with CRC32C, keyed BLAKE3 MAC,
//! single-buffer coalesced encode/decode, per-stream credit flow control, and stream reset.

use crate::mux::CreditWindow;
use epochfork_core::crc32c;
use epochfork_core::debug::{check_failpoint, check_invariant, debug_config, record_event};
use serde::{Deserialize, Serialize};
use std::collections::{HashMap, HashSet, VecDeque};
use thiserror::Error;

/// Domain-separated magic header for EFN2 full-duplex multiplexed frames.
pub const EFN2_MAGIC: [u8; 4] = *b"EFN2";

/// Fixed wire header size in bytes:
/// `[0..4]` magic `"EFN2"`,
/// `[4..8]` `stream_id: u32` LE,
/// `[8]` `msg_type: u8`,
/// `[9]` `flags: u8`,
/// `[10..12]` reserved (`u16` LE, must be `0`),
/// `[12..16]` `payload_len: u32` LE,
/// `[16..20]` `crc32c: u32` LE,
/// `[20..28]` `seq: u64` LE.
pub const EFN2_HEADER_LEN: usize = 28;

/// Length of the optional trailing keyed BLAKE3 authentication tag.
pub const EFN2_MAC_LEN: usize = 32;

/// Hard upper bound for a single EFN2 frame payload (8 MiB).
pub const MAX_FRAME_PAYLOAD: usize = 8 * 1024 * 1024;

/// Control stream identifier (reserved for connection-level messages).
pub const CONTROL_STREAM_V2: u32 = 0;

/// Frame carries a 32-byte trailing keyed BLAKE3 MAC covering header + payload.
pub const FLAG_V2_MAC: u8 = 0x01;

/// Frame marks end-of-stream for the sender's half of `stream_id`.
pub const FLAG_V2_EOS: u8 = 0x02;

/// Frame requests priority scheduling ahead of bulk data frames.
pub const FLAG_V2_PRIORITY: u8 = 0x04;

/// Allowed flag bitmask; unknown flag bits fail closed.
const KNOWN_FLAGS_MASK: u8 = FLAG_V2_MAC | FLAG_V2_EOS | FLAG_V2_PRIORITY;

/// Wire message types for EpochFork Net v2 (`EFN2`).
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum MuxV2MsgType {
    CasHasBatch = 1,
    CasHasResp = 2,
    CasPutChunk = 3,
    CasPutAck = 4,
    WalDeltaReq = 5,
    WalDeltaResp = 6,
    FlowCredit = 7,
    StreamReset = 8,
    Ping = 9,
    Pong = 10,
    Error = 255,
}

impl MuxV2MsgType {
    /// Decodes a wire opcode into a `MuxV2MsgType`, failing closed on unknown values.
    pub fn from_u8(v: u8) -> Result<Self, MuxV2Error> {
        match v {
            1 => Ok(Self::CasHasBatch),
            2 => Ok(Self::CasHasResp),
            3 => Ok(Self::CasPutChunk),
            4 => Ok(Self::CasPutAck),
            5 => Ok(Self::WalDeltaReq),
            6 => Ok(Self::WalDeltaResp),
            7 => Ok(Self::FlowCredit),
            8 => Ok(Self::StreamReset),
            9 => Ok(Self::Ping),
            10 => Ok(Self::Pong),
            255 => Ok(Self::Error),
            other => Err(MuxV2Error::UnknownMsgType(other)),
        }
    }

    /// Returns `true` for control messages that bypass payload byte flow-control credits.
    pub fn is_control(self) -> bool {
        matches!(
            self,
            Self::FlowCredit | Self::StreamReset | Self::Ping | Self::Pong | Self::Error
        )
    }
}

/// Errors produced by EFN2 framing and full-duplex demultiplexing.
#[derive(Debug, Error, Clone, PartialEq, Eq)]
pub enum MuxV2Error {
    #[error("invalid EFN2 configuration: {0}")]
    InvalidConfig(String),
    #[error("truncated frame buffer: need {needed} bytes, got {actual}")]
    Truncated { needed: usize, actual: usize },
    #[error("trailing bytes after frame: consumed {consumed} of {total} bytes")]
    TrailingBytes { consumed: usize, total: usize },
    #[error("invalid EFN2 frame magic: {0:?}")]
    BadMagic([u8; 4]),
    #[error("unknown EFN2 message type: {0}")]
    UnknownMsgType(u8),
    #[error("unsupported EFN2 flags: {0:#04x}")]
    UnknownFlags(u8),
    #[error("non-zero EFN2 reserved header field: {0:#06x}")]
    NonZeroReserved(u16),
    #[error("frame payload {actual} bytes exceeds limit {limit}")]
    PayloadTooLarge { actual: usize, limit: usize },
    #[error("frame CRC32C mismatch: expected {expected:#010x}, actual {actual:#010x}")]
    CrcMismatch { expected: u32, actual: u32 },
    #[error("frame BLAKE3 MAC missing, unexpected, or invalid")]
    MacInvalid,
    #[error("stream {0} has been reset")]
    StreamReset(u32),
    #[error("too many active concurrent streams (max {max})")]
    TooManyStreams { max: usize },
    #[error("stream {stream_id} queue full (limit {limit} frames)")]
    StreamQueueFull { stream_id: u32, limit: usize },
    #[error("stream {stream_id} flow-control credit exceeded: needed {needed}, available {available}")]
    FlowControlExceeded {
        stream_id: u32,
        needed: u64,
        available: u64,
    },
    #[error("malformed control frame payload: {0}")]
    MalformedControlPayload(String),
    #[error("failpoint injected: {0}")]
    Failpoint(String),
    #[error("invariant violation: {0}")]
    Invariant(String),
}

/// A single multiplexed EFN2 frame.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MuxV2Frame {
    pub stream_id: u32,
    pub msg_type: MuxV2MsgType,
    pub flags: u8,
    pub seq: u64,
    pub payload: Vec<u8>,
}

impl MuxV2Frame {
    /// Creates a frame with default (`0`) flags.
    pub fn new(stream_id: u32, msg_type: MuxV2MsgType, seq: u64, payload: Vec<u8>) -> Self {
        Self {
            stream_id,
            msg_type,
            flags: 0,
            seq,
            payload,
        }
    }

    /// Builder helper to set frame flags.
    pub fn with_flags(mut self, flags: u8) -> Self {
        self.flags = flags;
        self
    }

    /// Constructs a `FlowCredit` frame granting `credit_bytes` to `stream_id`.
    pub fn flow_credit(stream_id: u32, seq: u64, credit_bytes: u64) -> Self {
        Self::new(
            stream_id,
            MuxV2MsgType::FlowCredit,
            seq,
            credit_bytes.to_le_bytes().to_vec(),
        )
    }

    /// Constructs a `StreamReset` frame cancelling `stream_id` with an optional UTF-8 reason.
    pub fn stream_reset(stream_id: u32, seq: u64, reason: &str) -> Self {
        Self::new(
            stream_id,
            MuxV2MsgType::StreamReset,
            seq,
            reason.as_bytes().to_vec(),
        )
    }

    /// Returns `true` if the `FLAG_V2_EOS` bit is set.
    pub fn is_eos(&self) -> bool {
        (self.flags & FLAG_V2_EOS) != 0
    }
}

/// Derives a domain-separated 32-byte BLAKE3 MAC key for EFN2 frames from a shared secret.
pub fn derive_v2_mac_key(secret: &str) -> [u8; 32] {
    blake3::derive_key("epochfork.net.v2.mac", secret.as_bytes())
}

fn encode_header(
    stream_id: u32,
    msg_type: MuxV2MsgType,
    flags: u8,
    payload_len: u32,
    crc: u32,
    seq: u64,
) -> [u8; EFN2_HEADER_LEN] {
    let mut hdr = [0u8; EFN2_HEADER_LEN];
    hdr[0..4].copy_from_slice(&EFN2_MAGIC);
    hdr[4..8].copy_from_slice(&stream_id.to_le_bytes());
    hdr[8] = msg_type as u8;
    hdr[9] = flags;
    hdr[10..12].copy_from_slice(&0u16.to_le_bytes());
    hdr[12..16].copy_from_slice(&payload_len.to_le_bytes());
    hdr[16..20].copy_from_slice(&crc.to_le_bytes());
    hdr[20..28].copy_from_slice(&seq.to_le_bytes());
    hdr
}

fn compute_v2_mac(
    key: &[u8; 32],
    hdr: &[u8; EFN2_HEADER_LEN],
    payload: &[u8],
) -> [u8; EFN2_MAC_LEN] {
    let mut hasher = blake3::Hasher::new_keyed(key);
    hasher.update(hdr);
    hasher.update(payload);
    *hasher.finalize().as_bytes()
}

fn ct_eq_32(a: &[u8; 32], b: &[u8; 32]) -> bool {
    let mut diff = 0u8;
    for i in 0..32 {
        diff |= a[i] ^ b[i];
    }
    diff == 0
}

/// Encodes `frame` into a single coalesced wire buffer containing header + payload + optional MAC.
pub fn encode_frame(
    frame: &MuxV2Frame,
    mac_key: Option<&[u8; 32]>,
) -> Result<Vec<u8>, MuxV2Error> {
    if (frame.flags & !KNOWN_FLAGS_MASK) != 0 {
        return Err(MuxV2Error::UnknownFlags(frame.flags));
    }
    if frame.payload.len() > MAX_FRAME_PAYLOAD {
        return Err(MuxV2Error::PayloadTooLarge {
            actual: frame.payload.len(),
            limit: MAX_FRAME_PAYLOAD,
        });
    }

    let flags = if mac_key.is_some() {
        frame.flags | FLAG_V2_MAC
    } else {
        frame.flags & !FLAG_V2_MAC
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

    let total_len = EFN2_HEADER_LEN
        + frame.payload.len()
        + if mac_key.is_some() { EFN2_MAC_LEN } else { 0 };
    let mut wire = Vec::with_capacity(total_len);
    wire.extend_from_slice(&hdr);
    if !frame.payload.is_empty() {
        wire.extend_from_slice(&frame.payload);
    }
    if let Some(key) = mac_key {
        let mac = compute_v2_mac(key, &hdr, &frame.payload);
        wire.extend_from_slice(&mac);
    }
    Ok(wire)
}

/// Decodes a single EFN2 frame from the front of `bytes`, verifying magic, bounds, CRC32C,
/// and keyed BLAKE3 MAC. Returns `(frame, bytes_consumed)`.
pub fn decode_frame(
    bytes: &[u8],
    mac_key: Option<&[u8; 32]>,
) -> Result<(MuxV2Frame, usize), MuxV2Error> {
    if bytes.len() < EFN2_HEADER_LEN {
        return Err(MuxV2Error::Truncated {
            needed: EFN2_HEADER_LEN,
            actual: bytes.len(),
        });
    }

    let mut hdr = [0u8; EFN2_HEADER_LEN];
    hdr.copy_from_slice(&bytes[..EFN2_HEADER_LEN]);

    let magic: [u8; 4] = [hdr[0], hdr[1], hdr[2], hdr[3]];
    if magic != EFN2_MAGIC {
        return Err(MuxV2Error::BadMagic(magic));
    }

    let stream_id = u32::from_le_bytes([hdr[4], hdr[5], hdr[6], hdr[7]]);
    let msg_type = MuxV2MsgType::from_u8(hdr[8])?;
    let flags = hdr[9];
    if (flags & !KNOWN_FLAGS_MASK) != 0 {
        return Err(MuxV2Error::UnknownFlags(flags));
    }

    let reserved = u16::from_le_bytes([hdr[10], hdr[11]]);
    if reserved != 0 {
        return Err(MuxV2Error::NonZeroReserved(reserved));
    }

    let payload_len = u32::from_le_bytes([hdr[12], hdr[13], hdr[14], hdr[15]]) as usize;
    if payload_len > MAX_FRAME_PAYLOAD {
        return Err(MuxV2Error::PayloadTooLarge {
            actual: payload_len,
            limit: MAX_FRAME_PAYLOAD,
        });
    }

    let expected_crc = u32::from_le_bytes([hdr[16], hdr[17], hdr[18], hdr[19]]);
    let seq = u64::from_le_bytes([
        hdr[20], hdr[21], hdr[22], hdr[23], hdr[24], hdr[25], hdr[26], hdr[27],
    ]);

    let has_mac = (flags & FLAG_V2_MAC) != 0;
    let payload_end = EFN2_HEADER_LEN + payload_len;
    let total_len = payload_end + if has_mac { EFN2_MAC_LEN } else { 0 };
    if bytes.len() < total_len {
        return Err(MuxV2Error::Truncated {
            needed: total_len,
            actual: bytes.len(),
        });
    }

    let payload_slice = &bytes[EFN2_HEADER_LEN..payload_end];

    // Verify MAC first when key is present so tampered headers/payloads fail closed cleanly,
    // and also verify CRC32C unconditionally.
    match (mac_key, has_mac) {
        (Some(key), true) => {
            let mut got_mac = [0u8; EFN2_MAC_LEN];
            got_mac.copy_from_slice(&bytes[payload_end..total_len]);
            let expected_mac = compute_v2_mac(key, &hdr, payload_slice);
            let actual_crc = crc32c(0, payload_slice);
            if actual_crc != expected_crc {
                return Err(MuxV2Error::CrcMismatch {
                    expected: expected_crc,
                    actual: actual_crc,
                });
            }
            if !ct_eq_32(&got_mac, &expected_mac) {
                return Err(MuxV2Error::MacInvalid);
            }
        }
        (Some(_), false) | (None, true) => {
            return Err(MuxV2Error::MacInvalid);
        }
        (None, false) => {
            let actual_crc = crc32c(0, payload_slice);
            if actual_crc != expected_crc {
                return Err(MuxV2Error::CrcMismatch {
                    expected: expected_crc,
                    actual: actual_crc,
                });
            }
        }
    }

    Ok((
        MuxV2Frame {
            stream_id,
            msg_type,
            flags,
            seq,
            payload: payload_slice.to_vec(),
        },
        total_len,
    ))
}

/// Decodes a single EFN2 frame and rejects any trailing bytes in `bytes`.
pub fn decode_frame_exact(
    bytes: &[u8],
    mac_key: Option<&[u8; 32]>,
) -> Result<MuxV2Frame, MuxV2Error> {
    let (frame, consumed) = decode_frame(bytes, mac_key)?;
    if consumed != bytes.len() {
        return Err(MuxV2Error::TrailingBytes {
            consumed,
            total: bytes.len(),
        });
    }
    Ok(frame)
}

/// Configuration for [`FullDuplexDemuxer`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct MuxV2Config {
    /// Maximum number of concurrent active logical streams.
    pub max_active_streams: usize,
    /// Maximum number of buffered inbound frames per stream.
    pub max_queue_per_stream: usize,
    /// Initial byte credit window granted to each newly opened stream.
    pub initial_stream_credit_bytes: u64,
    /// Maximum allowed payload size per dispatched frame (<= `MAX_FRAME_PAYLOAD`).
    pub max_frame_payload: usize,
    /// Maximum number of reset stream IDs remembered to reject late frames.
    pub max_reset_history: usize,
}

impl Default for MuxV2Config {
    fn default() -> Self {
        Self {
            max_active_streams: 128,
            max_queue_per_stream: 64,
            initial_stream_credit_bytes: 2 * 1024 * 1024,
            max_frame_payload: MAX_FRAME_PAYLOAD,
            max_reset_history: 4096,
        }
    }
}

impl MuxV2Config {
    /// Validates all bounds so misconfigurations fail closed before creating a demuxer.
    pub fn validate(&self) -> Result<(), MuxV2Error> {
        if self.max_active_streams == 0 || self.max_active_streams > 65_535 {
            return Err(MuxV2Error::InvalidConfig(format!(
                "max_active_streams must be in 1..=65535, got {}",
                self.max_active_streams
            )));
        }
        if self.max_queue_per_stream == 0 || self.max_queue_per_stream > 65_535 {
            return Err(MuxV2Error::InvalidConfig(format!(
                "max_queue_per_stream must be in 1..=65535, got {}",
                self.max_queue_per_stream
            )));
        }
        if self.initial_stream_credit_bytes == 0 {
            return Err(MuxV2Error::InvalidConfig(
                "initial_stream_credit_bytes must be > 0".to_string(),
            ));
        }
        if self.max_frame_payload == 0 || self.max_frame_payload > MAX_FRAME_PAYLOAD {
            return Err(MuxV2Error::InvalidConfig(format!(
                "max_frame_payload must be in 1..={MAX_FRAME_PAYLOAD}, got {}",
                self.max_frame_payload
            )));
        }
        if self.max_reset_history == 0 {
            return Err(MuxV2Error::InvalidConfig(
                "max_reset_history must be > 0".to_string(),
            ));
        }
        Ok(())
    }
}

/// Out-of-order concurrent stream router with per-stream [`CreditWindow`] flow control,
/// bounded per-stream queues, and `StreamReset` cancellation.
pub struct FullDuplexDemuxer {
    config: MuxV2Config,
    credits: CreditWindow,
    queues: HashMap<u32, VecDeque<MuxV2Frame>>,
    reset_streams: HashSet<u32>,
    reset_order: VecDeque<u32>,
    dispatched_frames: u64,
    dropped_on_reset: u64,
}

impl FullDuplexDemuxer {
    /// Creates a validated `FullDuplexDemuxer`.
    pub fn new(config: MuxV2Config) -> Result<Self, MuxV2Error> {
        config.validate()?;
        Ok(Self {
            config,
            credits: CreditWindow::new(),
            queues: HashMap::new(),
            reset_streams: HashSet::new(),
            reset_order: VecDeque::new(),
            dispatched_frames: 0,
            dropped_on_reset: 0,
        })
    }

    /// Returns a reference to the active demuxer configuration.
    pub fn config(&self) -> &MuxV2Config {
        &self.config
    }

    /// Explicitly opens a logical stream and seeds its initial credit window.
    pub fn open_stream(&mut self, stream_id: u32) -> Result<(), MuxV2Error> {
        if self.reset_streams.contains(&stream_id) {
            return Err(MuxV2Error::StreamReset(stream_id));
        }
        if self.queues.contains_key(&stream_id) {
            return Ok(());
        }
        if self.queues.len() >= self.config.max_active_streams {
            return Err(MuxV2Error::TooManyStreams {
                max: self.config.max_active_streams,
            });
        }
        self.queues.insert(stream_id, VecDeque::new());
        self.credits
            .grant(stream_id, self.config.initial_stream_credit_bytes);
        record_event(
            "net_v2.mux",
            "open_stream",
            format!("stream_id={stream_id}"),
            true,
        );
        Ok(())
    }

    /// Grants additional flow-control byte credits to `stream_id`.
    pub fn grant_credit(&mut self, stream_id: u32, add_bytes: u64) -> u64 {
        self.credits.grant(stream_id, add_bytes)
    }

    /// Returns currently available flow-control byte credits for `stream_id`.
    pub fn available_credit(&self, stream_id: u32) -> u64 {
        self.credits.available(stream_id)
    }

    /// Cancels `stream_id`, dropping any queued frames and freeing its credit budget.
    /// Returns `true` if the stream was newly marked reset.
    pub fn reset_stream(&mut self, stream_id: u32) -> bool {
        if let Some(q) = self.queues.remove(&stream_id) {
            self.dropped_on_reset = self.dropped_on_reset.saturating_add(q.len() as u64);
        }
        self.credits.remove(stream_id);
        let inserted = self.reset_streams.insert(stream_id);
        if inserted {
            self.reset_order.push_back(stream_id);
            while self.reset_order.len() > self.config.max_reset_history {
                if let Some(old) = self.reset_order.pop_front() {
                    self.reset_streams.remove(&old);
                }
            }
            record_event(
                "net_v2.mux",
                "reset_stream",
                format!("stream_id={stream_id}"),
                true,
            );
        }
        inserted
    }

    /// Returns `true` if `stream_id` has been cancelled via `StreamReset`.
    pub fn is_stream_reset(&self, stream_id: u32) -> bool {
        self.reset_streams.contains(&stream_id)
    }

    /// Routes an inbound `MuxV2Frame` into its stream queue (or applies control frames).
    ///
    /// Fires failpoint `"net_v2.mux.dispatch"` before mutating demuxer state.
    pub fn dispatch(&mut self, frame: MuxV2Frame) -> Result<(), MuxV2Error> {
        check_failpoint("net_v2.mux.dispatch").map_err(MuxV2Error::Failpoint)?;

        if frame.payload.len() > self.config.max_frame_payload {
            return Err(MuxV2Error::PayloadTooLarge {
                actual: frame.payload.len(),
                limit: self.config.max_frame_payload,
            });
        }

        match frame.msg_type {
            MuxV2MsgType::StreamReset => {
                self.reset_stream(frame.stream_id);
                return Ok(());
            }
            MuxV2MsgType::FlowCredit => {
                if frame.payload.len() != 8 {
                    return Err(MuxV2Error::MalformedControlPayload(format!(
                        "FlowCredit expects 8-byte u64 LE payload, got {} bytes",
                        frame.payload.len()
                    )));
                }
                let mut buf = [0u8; 8];
                buf.copy_from_slice(&frame.payload);
                let delta = u64::from_le_bytes(buf);
                if self.reset_streams.contains(&frame.stream_id) {
                    return Err(MuxV2Error::StreamReset(frame.stream_id));
                }
                let updated = self.credits.grant(frame.stream_id, delta);
                record_event(
                    "net_v2.mux",
                    "flow_credit",
                    format!("stream_id={} delta={} avail={}", frame.stream_id, delta, updated),
                    true,
                );
                return Ok(());
            }
            _ => {}
        }

        let stream_id = frame.stream_id;
        if self.reset_streams.contains(&stream_id) {
            return Err(MuxV2Error::StreamReset(stream_id));
        }

        if !self.queues.contains_key(&stream_id) {
            self.open_stream(stream_id)?;
        }

        let queue_len = self.queues.get(&stream_id).map_or(0, VecDeque::len);
        if queue_len >= self.config.max_queue_per_stream {
            return Err(MuxV2Error::StreamQueueFull {
                stream_id,
                limit: self.config.max_queue_per_stream,
            });
        }

        if !frame.msg_type.is_control() && !frame.payload.is_empty() {
            let cost = frame.payload.len() as u64;
            if !self.credits.try_consume(stream_id, cost) {
                return Err(MuxV2Error::FlowControlExceeded {
                    stream_id,
                    needed: cost,
                    available: self.credits.available(stream_id),
                });
            }
        }

        let is_priority = (frame.flags & FLAG_V2_PRIORITY) != 0;
        if let Some(q) = self.queues.get_mut(&stream_id) {
            if is_priority {
                q.push_front(frame);
            } else {
                q.push_back(frame);
            }
            check_invariant(
                "net_v2.mux",
                q.len() <= self.config.max_queue_per_stream,
                "per-stream queue exceeded configured bound",
            )
            .map_err(MuxV2Error::Invariant)?;
        }

        check_invariant(
            "net_v2.mux",
            self.queues.len() <= self.config.max_active_streams,
            "active stream count exceeded configured bound",
        )
        .map_err(MuxV2Error::Invariant)?;

        self.dispatched_frames = self.dispatched_frames.saturating_add(1);
        if debug_config().traces_subsystem("net_v2.mux") {
            record_event(
                "net_v2.mux",
                "dispatch",
                format!(
                    "stream_id={} total_dispatched={}",
                    stream_id, self.dispatched_frames
                ),
                true,
            );
        }
        Ok(())
    }

    /// Pops the next queued frame for `stream_id`.
    pub fn pop_stream_frame(&mut self, stream_id: u32) -> Option<MuxV2Frame> {
        self.queues.get_mut(&stream_id)?.pop_front()
    }

    /// Closes an idle stream cleanly (without marking it permanently reset) and reclaims state.
    pub fn close_stream(&mut self, stream_id: u32) -> bool {
        self.credits.remove(stream_id);
        self.queues.remove(&stream_id).is_some()
    }

    /// Returns the number of queued frames currently buffered for `stream_id`.
    pub fn queued_len(&self, stream_id: u32) -> usize {
        self.queues.get(&stream_id).map_or(0, VecDeque::len)
    }

    /// Returns the count of currently open active streams.
    pub fn active_stream_count(&self) -> usize {
        self.queues.len()
    }

    /// Returns sorted active stream IDs for deterministic inspection.
    pub fn active_stream_ids(&self) -> Vec<u32> {
        let mut ids: Vec<u32> = self.queues.keys().copied().collect();
        ids.sort_unstable();
        ids
    }

    /// Returns total buffered frames across all active streams.
    pub fn pending_total_frames(&self) -> usize {
        self.queues.values().map(VecDeque::len).sum()
    }

    /// Returns total successfully dispatched non-control frames since creation.
    pub fn dispatched_frames(&self) -> u64 {
        self.dispatched_frames
    }

    /// Returns total queued frames discarded due to `StreamReset`.
    pub fn dropped_on_reset(&self) -> u64 {
        self.dropped_on_reset
    }
}
