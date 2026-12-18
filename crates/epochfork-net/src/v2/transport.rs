//! Pluggable v2 frame transport abstraction (`FrameTransport`) with TLS 1.3 TCP,
//! QUIC datagram-mux configuration, a framed blocking stream backend, and a zero-socket
//! bidirectional [`InMemoryDuplexTransport`] for full-duplex testing and debugging.

use crate::v2::mux_v2::{
    decode_frame_exact, encode_frame, MuxV2Frame, EFN2_HEADER_LEN, EFN2_MAC_LEN, EFN2_MAGIC,
    FLAG_V2_MAC, MAX_FRAME_PAYLOAD,
};
use epochfork_core::debug::{check_failpoint, record_event};
use serde::{Deserialize, Serialize};
use std::collections::VecDeque;
use std::io::{ErrorKind, Read, Write};
use std::sync::{Arc, Condvar, Mutex};
use std::time::{Duration, Instant};

/// Underlying transport mechanism carrying `EFN2` frames.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum TransportKind {
    Tls13Tcp,
    QuicDatagramMux,
    InMemoryDuplex,
}

/// Configuration for QUIC datagram/stream multiplexed transport endpoints.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct QuicTransportConfig {
    pub alpn: String,
    pub max_concurrent_bidi_streams: u32,
    pub idle_timeout_ms: u64,
    pub initial_rtt_ms: u64,
    pub enable_0rtt: bool,
}

impl Default for QuicTransportConfig {
    fn default() -> Self {
        Self {
            alpn: "epochfork-v2".to_string(),
            max_concurrent_bidi_streams: 128,
            idle_timeout_ms: 30_000,
            initial_rtt_ms: 20,
            enable_0rtt: false,
        }
    }
}

impl QuicTransportConfig {
    /// Validates QUIC transport bounds before binding or connecting.
    pub fn validate(&self) -> Result<(), String> {
        if self.alpn.is_empty() || self.alpn.len() > 255 {
            return Err(format!(
                "alpn length must be in 1..=255 bytes, got {}",
                self.alpn.len()
            ));
        }
        if !self
            .alpn
            .bytes()
            .all(|b| b.is_ascii_graphic() && b != b' ')
        {
            return Err("alpn must contain only printable ASCII non-space characters".to_string());
        }
        if self.max_concurrent_bidi_streams == 0 || self.max_concurrent_bidi_streams > 65_535 {
            return Err(format!(
                "max_concurrent_bidi_streams must be in 1..=65535, got {}",
                self.max_concurrent_bidi_streams
            ));
        }
        if self.idle_timeout_ms < 100 || self.idle_timeout_ms > 3_600_000 {
            return Err(format!(
                "idle_timeout_ms must be in 100..=3600000, got {}",
                self.idle_timeout_ms
            ));
        }
        if self.initial_rtt_ms == 0 || self.initial_rtt_ms > 60_000 {
            return Err(format!(
                "initial_rtt_ms must be in 1..=60000, got {}",
                self.initial_rtt_ms
            ));
        }
        Ok(())
    }
}

/// Pluggable full-duplex transport interface for sending and receiving [`MuxV2Frame`]s.
pub trait FrameTransport: Send + Sync {
    /// Sends a single frame to the remote peer, blocking if the outbound channel is full.
    fn send_frame(&self, frame: MuxV2Frame) -> Result<(), String>;

    /// Receives the next frame from the remote peer, returning `Ok(None)` on clean EOF/close.
    fn recv_frame(&self) -> Result<Option<MuxV2Frame>, String>;

    /// Identifies the concrete transport implementation.
    fn transport_kind(&self) -> TransportKind;
}

#[derive(Debug)]
struct PipeState {
    queue: VecDeque<Vec<u8>>,
    sender_closed: bool,
    receiver_closed: bool,
}

#[derive(Debug)]
struct BoundedPipe {
    capacity: usize,
    state: Mutex<PipeState>,
    not_empty: Condvar,
    not_full: Condvar,
}

impl BoundedPipe {
    fn new(capacity: usize) -> Self {
        Self {
            capacity: capacity.max(1),
            state: Mutex::new(PipeState {
                queue: VecDeque::with_capacity(capacity.max(1).min(1024)),
                sender_closed: false,
                receiver_closed: false,
            }),
            not_empty: Condvar::new(),
            not_full: Condvar::new(),
        }
    }

    fn send(&self, item: Vec<u8>) -> Result<(), String> {
        let mut guard = self.state.lock().unwrap_or_else(|e| e.into_inner());
        loop {
            if guard.receiver_closed {
                return Err("peer transport closed".to_string());
            }
            if guard.sender_closed {
                return Err("local transport closed".to_string());
            }
            if guard.queue.len() < self.capacity {
                guard.queue.push_back(item);
                self.not_empty.notify_one();
                return Ok(());
            }
            guard = self.not_full.wait(guard).unwrap_or_else(|e| e.into_inner());
        }
    }

    fn recv(&self) -> Option<Vec<u8>> {
        let mut guard = self.state.lock().unwrap_or_else(|e| e.into_inner());
        loop {
            if let Some(item) = guard.queue.pop_front() {
                self.not_full.notify_one();
                return Some(item);
            }
            if guard.sender_closed || guard.receiver_closed {
                return None;
            }
            guard = self
                .not_empty
                .wait(guard)
                .unwrap_or_else(|e| e.into_inner());
        }
    }

    fn try_recv(&self) -> Result<Option<Vec<u8>>, bool> {
        let mut guard = self.state.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(item) = guard.queue.pop_front() {
            self.not_full.notify_one();
            return Ok(Some(item));
        }
        if guard.sender_closed || guard.receiver_closed {
            return Ok(None);
        }
        Err(true)
    }

    fn recv_timeout(&self, timeout: Duration) -> Result<Option<Vec<u8>>, String> {
        let deadline = Instant::now() + timeout;
        let mut guard = self.state.lock().unwrap_or_else(|e| e.into_inner());
        loop {
            if let Some(item) = guard.queue.pop_front() {
                self.not_full.notify_one();
                return Ok(Some(item));
            }
            if guard.sender_closed || guard.receiver_closed {
                return Ok(None);
            }
            let now = Instant::now();
            if now >= deadline {
                return Err("recv_frame_timeout elapsed".to_string());
            }
            let (next_guard, wait_res) = self
                .not_empty
                .wait_timeout(guard, deadline - now)
                .unwrap_or_else(|e| e.into_inner());
            guard = next_guard;
            if wait_res.timed_out() && guard.queue.is_empty() && !guard.sender_closed {
                return Err("recv_frame_timeout elapsed".to_string());
            }
        }
    }

    fn close_sender(&self) {
        let mut guard = self.state.lock().unwrap_or_else(|e| e.into_inner());
        guard.sender_closed = true;
        self.not_empty.notify_all();
        self.not_full.notify_all();
    }

    fn close_receiver(&self) {
        let mut guard = self.state.lock().unwrap_or_else(|e| e.into_inner());
        guard.receiver_closed = true;
        self.not_empty.notify_all();
        self.not_full.notify_all();
    }
}

/// Real bidirectional bounded in-memory transport encoding/decoding actual `EFN2` wire
/// frames across two paired endpoints for zero-socket full-duplex testing and debugging.
pub struct InMemoryDuplexTransport {
    tx: Arc<BoundedPipe>,
    rx: Arc<BoundedPipe>,
    mac_key: Option<[u8; 32]>,
}

impl InMemoryDuplexTransport {
    /// Creates a connected pair `(endpoint_a, endpoint_b)` with bounded channel `capacity`.
    pub fn pair(capacity: usize) -> (Self, Self) {
        let cap = capacity.max(1);
        let a_to_b = Arc::new(BoundedPipe::new(cap));
        let b_to_a = Arc::new(BoundedPipe::new(cap));
        let a = Self {
            tx: Arc::clone(&a_to_b),
            rx: Arc::clone(&b_to_a),
            mac_key: None,
        };
        let b = Self {
            tx: b_to_a,
            rx: a_to_b,
            mac_key: None,
        };
        (a, b)
    }

    /// Creates a connected pair enforcing keyed BLAKE3 MAC authentication on every wire frame.
    pub fn pair_with_mac(capacity: usize, mac_key: [u8; 32]) -> (Self, Self) {
        let (mut a, mut b) = Self::pair(capacity);
        a.mac_key = Some(mac_key);
        b.mac_key = Some(mac_key);
        (a, b)
    }

    /// Returns the configured bounded capacity per direction.
    pub fn capacity(&self) -> usize {
        self.tx.capacity
    }

    /// Explicitly closes this endpoint, waking any peer blocked on send or receive.
    pub fn close(&self) {
        self.tx.close_sender();
        self.rx.close_receiver();
    }

    /// Non-blocking receive poll: returns `Ok(Some(frame))`, `Ok(None)` when empty/closed,
    /// or `Err(...)` if wire decode fails.
    pub fn try_recv_frame(&self) -> Result<Option<MuxV2Frame>, String> {
        match self.rx.try_recv() {
            Ok(Some(wire)) => decode_frame_exact(&wire, self.mac_key.as_ref())
                .map(Some)
                .map_err(|e| e.to_string()),
            Ok(None) | Err(_) => Ok(None),
        }
    }

    /// Receives a frame with a bounded wait duration.
    pub fn recv_frame_timeout(&self, timeout: Duration) -> Result<Option<MuxV2Frame>, String> {
        check_failpoint("net_v2.transport.recv")?;
        match self.rx.recv_timeout(timeout)? {
            Some(wire) => decode_frame_exact(&wire, self.mac_key.as_ref())
                .map(Some)
                .map_err(|e| e.to_string()),
            None => Ok(None),
        }
    }
}

impl Drop for InMemoryDuplexTransport {
    fn drop(&mut self) {
        self.close();
    }
}

impl FrameTransport for InMemoryDuplexTransport {
    fn send_frame(&self, frame: MuxV2Frame) -> Result<(), String> {
        check_failpoint("net_v2.transport.send")?;
        let wire = encode_frame(&frame, self.mac_key.as_ref()).map_err(|e| e.to_string())?;
        self.tx.send(wire)?;
        Ok(())
    }

    fn recv_frame(&self) -> Result<Option<MuxV2Frame>, String> {
        check_failpoint("net_v2.transport.recv")?;
        let Some(wire) = self.rx.recv() else {
            return Ok(None);
        };
        let frame = decode_frame_exact(&wire, self.mac_key.as_ref()).map_err(|e| e.to_string())?;
        Ok(Some(frame))
    }

    fn transport_kind(&self) -> TransportKind {
        TransportKind::InMemoryDuplex
    }
}

/// Production [`FrameTransport`] wrapping split blocking reader/writer byte streams
/// (e.g., cloned `TcpStream` halves, split TLS stream, or pipes) with independent
/// read/write locks for deadlock-free full-duplex `EFN2` framing and optional BLAKE3 MAC.
pub struct FramedStreamTransport<R: Read + Send, W: Write + Send> {
    reader: Mutex<R>,
    writer: Mutex<W>,
    kind: TransportKind,
    mac_key: Option<[u8; 32]>,
}

impl<R: Read + Send, W: Write + Send> FramedStreamTransport<R, W> {
    /// Creates a new full-duplex stream-backed `EFN2` frame transport with independent
    /// reader and writer handles.
    pub fn new(reader: R, writer: W, kind: TransportKind, mac_key: Option<[u8; 32]>) -> Self {
        Self {
            reader: Mutex::new(reader),
            writer: Mutex::new(writer),
            kind,
            mac_key,
        }
    }
}

impl<R: Read + Send, W: Write + Send> FrameTransport for FramedStreamTransport<R, W> {
    fn send_frame(&self, frame: MuxV2Frame) -> Result<(), String> {
        check_failpoint("net_v2.transport.send")?;
        let wire = encode_frame(&frame, self.mac_key.as_ref()).map_err(|e| e.to_string())?;
        let mut guard = self.writer.lock().unwrap_or_else(|e| e.into_inner());
        guard.write_all(&wire).map_err(|e| e.to_string())?;
        guard.flush().map_err(|e| e.to_string())?;
        Ok(())
    }

    fn recv_frame(&self) -> Result<Option<MuxV2Frame>, String> {
        check_failpoint("net_v2.transport.recv")?;
        let mut guard = self.reader.lock().unwrap_or_else(|e| e.into_inner());
        let mut hdr = [0u8; EFN2_HEADER_LEN];
        let mut read_so_far = 0usize;
        while read_so_far < EFN2_HEADER_LEN {
            match guard.read(&mut hdr[read_so_far..]) {
                Ok(0) => {
                    if read_so_far == 0 {
                        return Ok(None);
                    }
                    return Err("unexpected EOF while reading EFN2 header".to_string());
                }
                Ok(n) => read_so_far += n,
                Err(e) if e.kind() == ErrorKind::Interrupted => continue,
                Err(e) => return Err(e.to_string()),
            }
        }

        if hdr[0..4] != EFN2_MAGIC {
            return Err(format!("invalid EFN2 frame magic: {:?}", &hdr[0..4]));
        }

        let payload_len = u32::from_le_bytes([hdr[12], hdr[13], hdr[14], hdr[15]]) as usize;
        if payload_len > MAX_FRAME_PAYLOAD {
            record_event(
                "net_v2.transport",
                "recv_reject_oversize",
                format!("payload_len={payload_len} max={MAX_FRAME_PAYLOAD}"),
                false,
            );
            return Err(format!(
                "EFN2 payload {payload_len} exceeds MAX_FRAME_PAYLOAD ({MAX_FRAME_PAYLOAD})"
            ));
        }

        let has_mac = (hdr[9] & FLAG_V2_MAC) != 0;
        let tail_len = payload_len + if has_mac { EFN2_MAC_LEN } else { 0 };
        let mut full = vec![0u8; EFN2_HEADER_LEN + tail_len];
        full[..EFN2_HEADER_LEN].copy_from_slice(&hdr);
        if tail_len > 0 {
            guard
                .read_exact(&mut full[EFN2_HEADER_LEN..])
                .map_err(|e| e.to_string())?;
        }
        let frame = decode_frame_exact(&full, self.mac_key.as_ref()).map_err(|e| e.to_string())?;
        Ok(Some(frame))
    }

    fn transport_kind(&self) -> TransportKind {
        self.kind
    }
}
