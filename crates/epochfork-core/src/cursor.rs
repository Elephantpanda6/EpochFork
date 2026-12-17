//! Serializable elastic training cursor capturing exact dataset position.

use serde::{Deserialize, Serialize};

/// Canonical resumable state for an EpochFork training stream.
/// Independent of `world_size`, `rank`, `batch_size`, and GPU hardware.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct StreamCursor {
    /// Content-addressed BLAKE3 hash of the active MVCC dataset view.
    pub view_hash: [u8; 32],
    /// Current 0-based epoch index.
    pub epoch: u32,
    /// Next logical document position (pre-Feistel) to consume in `[0, view_doc_count)`.
    pub doc_cursor: u64,
    /// Intra-document token offset when a long document spans multiple packed bins.
    pub intra_doc_offset: u32,
    /// Deterministic shuffle seed.
    pub seed: u64,
    /// Monotonic curriculum mix version (bumped on dynamic domain-weight updates).
    pub mix_version: u32,
    /// Total packed real (non-padding) tokens yielded prior to this cursor.
    pub global_tokens_seen: u64,
    /// Total micro-batches yielded globally prior to this cursor.
    pub global_batches_seen: u64,
    /// Optional packing window size recorded when emitting this cursor (guards mid-window resume).
    #[serde(default)]
    pub pack_window_docs: Option<u32>,
    /// Optional sequence length recorded when emitting this cursor (guards mid-window resume).
    #[serde(default)]
    pub seq_len: Option<u32>,
}

impl StreamCursor {
    pub fn initial(view_hash: [u8; 32], seed: u64) -> Self {
        Self {
            view_hash,
            epoch: 0,
            doc_cursor: 0,
            intra_doc_offset: 0,
            seed,
            mix_version: 0,
            global_tokens_seen: 0,
            global_batches_seen: 0,
            pack_window_docs: None,
            seq_len: None,
        }
    }

    pub fn to_cbor(&self) -> Result<Vec<u8>, ciborium::ser::Error<std::io::Error>> {
        let mut buf = Vec::new();
        ciborium::into_writer(self, &mut buf)?;
        Ok(buf)
    }

    pub fn from_cbor(bytes: &[u8]) -> Result<Self, ciborium::de::Error<std::io::Error>> {
        let mut rdr = bytes;
        let cursor: Self = ciborium::from_reader(&mut rdr)?;
        if !rdr.is_empty() {
            return Err(ciborium::de::Error::Syntax(bytes.len() - rdr.len()));
        }
        Ok(cursor)
    }

    pub fn blake3_hex(&self) -> String {
        let bytes = self.to_cbor().expect("StreamCursor CBOR serialization cannot fail");
        hex::encode(blake3::hash(&bytes).as_bytes())
    }
}
