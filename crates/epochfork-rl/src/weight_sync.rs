//! Fast delta-weight synchronization protocol for online RL inference workers (`vLLM` / `SGLang`).
//!
//! Tracks last-published policy weights per tensor, computes ordered-float byte-plane deltas via
//! `epochfork_codec::encode_delta_bytes`, skips unchanged tensors (`DeltaEncoding::IdenticalToBase`),
//! and reconstructs bit-exact tensors on receivers with mandatory BLAKE3 verification.

use crate::RlError;
use crossbeam_channel::{bounded, unbounded, Receiver, Sender, TryRecvError};
use epochfork_codec::{decode_delta_bytes, encode_delta_bytes, DeltaEncoding, Dtype};
use epochfork_core::debug::{check_failpoint, check_invariant, record_event};
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::io::Cursor;

/// Default maximum raw tensor size accepted per packet (512 MiB).
pub const DEFAULT_MAX_WEIGHT_TENSOR_BYTES: usize = 512 * 1024 * 1024;

/// Configuration for [`DeltaWeightSyncChannel`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct WeightSyncConfig {
    /// Zstd compression level (`1..=22`) passed to `epochfork_codec::encode_delta_bytes`.
    pub zstd_level: i32,
    /// When `true`, skip transmitting tensors whose delta encodes as [`DeltaEncoding::IdenticalToBase`].
    pub skip_identical: bool,
    /// Upper bound on a single tensor's raw byte length to prevent OOM on corrupt packets.
    pub max_tensor_bytes: usize,
}

impl Default for WeightSyncConfig {
    fn default() -> Self {
        Self {
            zstd_level: 3,
            skip_identical: true,
            max_tensor_bytes: DEFAULT_MAX_WEIGHT_TENSOR_BYTES,
        }
    }
}

impl WeightSyncConfig {
    /// Validates weight-sync codec and memory bounds.
    pub fn validate(&self) -> Result<(), RlError> {
        if !(1..=22).contains(&self.zstd_level) {
            return Err(RlError::InvalidConfig(format!(
                "zstd_level must be in 1..=22, got {}",
                self.zstd_level
            )));
        }
        if self.max_tensor_bytes == 0 {
            return Err(RlError::InvalidConfig(
                "max_tensor_bytes must be at least 1".into(),
            ));
        }
        Ok(())
    }
}

/// Wire packet carrying a compressed base or ordered-float delta tensor update between
/// trainer and inference rollout workers.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct WeightDeltaPacket {
    pub policy_step: u64,
    pub base_policy_step: u64,
    pub tensor_name: String,
    pub dtype: Dtype,
    pub shape: Vec<usize>,
    pub encoding: DeltaEncoding,
    pub payload: Vec<u8>,
    pub raw_blake3: [u8; 32],
    pub raw_len: usize,
}

impl WeightDeltaPacket {
    /// Returns the payload compression ratio (`raw_len / payload.len()`).
    pub fn compression_ratio(&self) -> f64 {
        if self.payload.is_empty() {
            if self.raw_len == 0 {
                1.0
            } else {
                f64::INFINITY
            }
        } else {
            self.raw_len as f64 / self.payload.len() as f64
        }
    }

    /// Serializes this packet into compact CBOR bytes.
    pub fn to_cbor(&self) -> Result<Vec<u8>, RlError> {
        let mut buf = Vec::new();
        ciborium::into_writer(self, &mut buf).map_err(|e| RlError::Cbor(e.to_string()))?;
        Ok(buf)
    }

    /// Deserializes a packet from CBOR bytes, rejecting trailing garbage.
    pub fn from_cbor(bytes: &[u8]) -> Result<Self, RlError> {
        let mut cur = Cursor::new(bytes);
        let pkt: Self =
            ciborium::from_reader(&mut cur).map_err(|e| RlError::Cbor(e.to_string()))?;
        if cur.position() as usize != bytes.len() {
            return Err(RlError::Cbor(format!(
                "trailing bytes after WeightDeltaPacket CBOR ({} of {} consumed)",
                cur.position(),
                bytes.len()
            )));
        }
        Ok(pkt)
    }
}

/// Pluggable transport abstraction for shipping [`WeightDeltaPacket`]s to inference workers
/// (e.g. IPC/TCP/RDMA in production, [`InMemoryWeightTransport`] in unit/local debugging).
pub trait RolloutWeightTransport: Send + Sync {
    /// Publishes an encoded weight delta packet toward inference worker(s).
    fn publish_packet(&self, packet: WeightDeltaPacket) -> Result<(), RlError>;

    /// Non-blocking poll for the next pending weight delta packet.
    fn poll_packet(&self) -> Result<Option<WeightDeltaPacket>, RlError>;
}

/// Deterministic in-memory [`RolloutWeightTransport`] backed by `crossbeam-channel`
/// for zero-GPU / zero-network unit testing and local debugging.
#[derive(Debug, Clone)]
pub struct InMemoryWeightTransport {
    tx: Sender<WeightDeltaPacket>,
    rx: Receiver<WeightDeltaPacket>,
}

impl Default for InMemoryWeightTransport {
    fn default() -> Self {
        Self::new()
    }
}

impl InMemoryWeightTransport {
    /// Creates an unbounded in-memory weight transport channel.
    pub fn new() -> Self {
        let (tx, rx) = unbounded();
        Self { tx, rx }
    }

    /// Creates a bounded in-memory weight transport channel with backpressure capacity `cap`.
    pub fn bounded(cap: usize) -> Result<Self, RlError> {
        if cap == 0 {
            return Err(RlError::InvalidConfig(
                "InMemoryWeightTransport bounded capacity must be at least 1".into(),
            ));
        }
        let (tx, rx) = bounded(cap);
        Ok(Self { tx, rx })
    }

    /// Returns the number of packets currently queued in the channel.
    pub fn pending_len(&self) -> usize {
        self.rx.len()
    }
}

impl RolloutWeightTransport for InMemoryWeightTransport {
    fn publish_packet(&self, packet: WeightDeltaPacket) -> Result<(), RlError> {
        self.tx
            .send(packet)
            .map_err(|e| RlError::Transport(format!("in-memory weight transport closed: {e}")))
    }

    fn poll_packet(&self) -> Result<Option<WeightDeltaPacket>, RlError> {
        match self.rx.try_recv() {
            Ok(pkt) => Ok(Some(pkt)),
            Err(TryRecvError::Empty) => Ok(None),
            Err(TryRecvError::Disconnected) => Err(RlError::Transport(
                "in-memory weight transport disconnected".into(),
            )),
        }
    }
}

/// Outcome of pushing a single tensor through [`DeltaWeightSyncChannel::push_tensor`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WeightPushOutcome {
    Pushed {
        encoding: DeltaEncoding,
        payload_bytes: usize,
        raw_bytes: usize,
    },
    SkippedIdentical {
        policy_step: u64,
        base_policy_step: u64,
    },
}

/// Cumulative counters for [`DeltaWeightSyncChannel`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct WeightSyncStats {
    pub packets_pushed: u64,
    pub tensors_skipped_identical: u64,
    pub packets_applied: u64,
    pub total_raw_bytes_sent: u64,
    pub total_payload_bytes_sent: u64,
}

#[derive(Debug, Clone)]
struct CachedTensor {
    policy_step: u64,
    dtype: Dtype,
    shape: Vec<usize>,
    bytes: Vec<u8>,
}

/// Stateful delta-weight synchronization channel coordinating trainer pushes and
/// bit-exact inference-worker reconstructions over a pluggable [`RolloutWeightTransport`].
pub struct DeltaWeightSyncChannel<T: RolloutWeightTransport> {
    transport: T,
    config: WeightSyncConfig,
    published: HashMap<String, CachedTensor>,
    applied: HashMap<String, CachedTensor>,
    stats: WeightSyncStats,
}

impl<T: RolloutWeightTransport> DeltaWeightSyncChannel<T> {
    /// Creates a new delta weight sync channel with [`WeightSyncConfig::default()`].
    pub fn new(transport: T) -> Self {
        Self {
            transport,
            config: WeightSyncConfig::default(),
            published: HashMap::new(),
            applied: HashMap::new(),
            stats: WeightSyncStats::default(),
        }
    }

    /// Creates a new delta weight sync channel after validating `config`.
    pub fn with_config(transport: T, config: WeightSyncConfig) -> Result<Self, RlError> {
        config.validate()?;
        Ok(Self {
            transport,
            config,
            published: HashMap::new(),
            applied: HashMap::new(),
            stats: WeightSyncStats::default(),
        })
    }

    pub fn config(&self) -> &WeightSyncConfig {
        &self.config
    }

    pub fn transport(&self) -> &T {
        &self.transport
    }

    pub fn stats(&self) -> WeightSyncStats {
        self.stats
    }

    /// Returns the latest reconstructed raw bytes for `tensor_name` on the receiver side.
    pub fn receiver_tensor(&self, tensor_name: &str) -> Option<&[u8]> {
        self.applied.get(tensor_name).map(|c| c.bytes.as_slice())
    }

    /// Returns the latest reconstructed policy step for `tensor_name` on the receiver side.
    pub fn receiver_step(&self, tensor_name: &str) -> Option<u64> {
        self.applied.get(tensor_name).map(|c| c.policy_step)
    }

    /// Computes an ordered-float delta against the last published version of `tensor_name`
    /// and pushes a [`WeightDeltaPacket`] onto the transport.
    ///
    /// When the tensor is bit-identical to the last published weight and `config.skip_identical`
    /// is enabled, returns [`WeightPushOutcome::SkippedIdentical`] without emitting a packet.
    /// Fires failpoint `"rl.weight_sync.push"` prior to publishing.
    pub fn push_tensor(
        &mut self,
        policy_step: u64,
        tensor_name: impl Into<String>,
        dtype: Dtype,
        shape: Vec<usize>,
        raw_bytes: &[u8],
    ) -> Result<WeightPushOutcome, RlError> {
        check_failpoint("rl.weight_sync.push").map_err(RlError::Failpoint)?;

        let tensor_name = tensor_name.into();
        if raw_bytes.len() > self.config.max_tensor_bytes {
            return Err(RlError::WeightIntegrity {
                tensor_name,
                reason: format!(
                    "raw tensor length {} exceeds max_tensor_bytes {}",
                    raw_bytes.len(),
                    self.config.max_tensor_bytes
                ),
            });
        }

        let compatible_base = self.published.get(&tensor_name).filter(|prev| {
            prev.dtype == dtype && prev.shape == shape && prev.bytes.len() == raw_bytes.len()
        });
        let base_policy_step = compatible_base.map(|b| b.policy_step).unwrap_or(0);
        let base_slice = compatible_base.map(|b| b.bytes.as_slice());

        let (encoding, payload) =
            encode_delta_bytes(dtype, raw_bytes, base_slice, self.config.zstd_level)
                .map_err(|e| RlError::Codec(e.to_string()))?;

        if encoding == DeltaEncoding::IdenticalToBase && self.config.skip_identical {
            self.stats.tensors_skipped_identical += 1;
            record_event(
                "rl.weight_sync",
                "skip_identical",
                format!(
                    "tensor={tensor_name} policy_step={policy_step} base_step={base_policy_step}"
                ),
                true,
            );
            return Ok(WeightPushOutcome::SkippedIdentical {
                policy_step,
                base_policy_step,
            });
        }

        let raw_blake3 = *blake3::hash(raw_bytes).as_bytes();
        let payload_bytes = payload.len();
        let raw_len = raw_bytes.len();
        let packet = WeightDeltaPacket {
            policy_step,
            base_policy_step,
            tensor_name: tensor_name.clone(),
            dtype,
            shape: shape.clone(),
            encoding,
            payload,
            raw_blake3,
            raw_len,
        };

        self.transport.publish_packet(packet)?;

        self.published.insert(
            tensor_name.clone(),
            CachedTensor {
                policy_step,
                dtype,
                shape,
                bytes: raw_bytes.to_vec(),
            },
        );
        self.stats.packets_pushed += 1;
        self.stats.total_raw_bytes_sent += raw_len as u64;
        self.stats.total_payload_bytes_sent += payload_bytes as u64;

        record_event(
            "rl.weight_sync",
            "push_tensor",
            format!(
                "tensor={tensor_name} step={policy_step} base={base_policy_step} enc={encoding:?} raw={raw_len} payload={payload_bytes}"
            ),
            true,
        );

        Ok(WeightPushOutcome::Pushed {
            encoding,
            payload_bytes,
            raw_bytes: raw_len,
        })
    }

    /// Reconstructs a bit-exact tensor from `packet`, verifies its byte length and BLAKE3 digest,
    /// and updates the receiver's cached weight table.
    pub fn apply_packet(&mut self, packet: &WeightDeltaPacket) -> Result<Vec<u8>, RlError> {
        if packet.raw_len > self.config.max_tensor_bytes {
            return Err(RlError::WeightIntegrity {
                tensor_name: packet.tensor_name.clone(),
                reason: format!(
                    "packet raw_len {} exceeds max_tensor_bytes {}",
                    packet.raw_len, self.config.max_tensor_bytes
                ),
            });
        }

        let reconstructed = if packet.encoding == DeltaEncoding::IdenticalToBase {
            let base = self.applied.get(&packet.tensor_name).ok_or_else(|| {
                RlError::WeightIntegrity {
                    tensor_name: packet.tensor_name.clone(),
                    reason: "received IdenticalToBase packet with no cached receiver base tensor"
                        .into(),
                }
            })?;
            if base.dtype != packet.dtype
                || base.shape != packet.shape
                || base.bytes.len() != packet.raw_len
            {
                return Err(RlError::WeightIntegrity {
                    tensor_name: packet.tensor_name.clone(),
                    reason: "cached base tensor metadata mismatches IdenticalToBase packet".into(),
                });
            }
            base.bytes.clone()
        } else {
            let base_slice = self
                .applied
                .get(&packet.tensor_name)
                .filter(|b| b.dtype == packet.dtype && b.bytes.len() == packet.raw_len)
                .map(|b| b.bytes.as_slice());

            decode_delta_bytes(
                packet.dtype,
                packet.encoding,
                &packet.payload,
                base_slice,
                packet.raw_len,
            )
            .map_err(|e| RlError::Codec(e.to_string()))?
        };

        check_invariant(
            "rl.weight_sync",
            reconstructed.len() == packet.raw_len,
            "reconstructed tensor byte length mismatched packet.raw_len",
        )
        .map_err(RlError::Invariant)?;

        if reconstructed.len() != packet.raw_len {
            return Err(RlError::WeightIntegrity {
                tensor_name: packet.tensor_name.clone(),
                reason: format!(
                    "reconstructed length {} != expected raw_len {}",
                    reconstructed.len(),
                    packet.raw_len
                ),
            });
        }

        let actual_blake3 = *blake3::hash(&reconstructed).as_bytes();
        if actual_blake3 != packet.raw_blake3 {
            return Err(RlError::WeightIntegrity {
                tensor_name: packet.tensor_name.clone(),
                reason: format!(
                    "BLAKE3 mismatch (expected {}, got {})",
                    hex::encode(packet.raw_blake3),
                    hex::encode(actual_blake3)
                ),
            });
        }

        self.applied.insert(
            packet.tensor_name.clone(),
            CachedTensor {
                policy_step: packet.policy_step,
                dtype: packet.dtype,
                shape: packet.shape.clone(),
                bytes: reconstructed.clone(),
            },
        );
        self.stats.packets_applied += 1;

        record_event(
            "rl.weight_sync",
            "apply_packet",
            format!(
                "tensor={} step={} enc={:?} raw_len={}",
                packet.tensor_name, packet.policy_step, packet.encoding, packet.raw_len
            ),
            true,
        );

        Ok(reconstructed)
    }

    /// Polls one packet from the underlying transport and applies it if available.
    pub fn poll_and_apply(&mut self) -> Result<Option<(WeightDeltaPacket, Vec<u8>)>, RlError> {
        let Some(packet) = self.transport.poll_packet()? else {
            return Ok(None);
        };
        let bytes = self.apply_packet(&packet)?;
        Ok(Some((packet, bytes)))
    }
}
