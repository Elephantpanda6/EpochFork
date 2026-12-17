//! Manifest and chunk metadata structures for EpochFork O(1)-restore Base/Delta checkpoints.

use epochfork_core::StreamCursor;
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum TensorDtype {
    Bf16,
    Fp32,
    Fp16,
    I64,
    I32,
    U8,
}

impl TensorDtype {
    pub fn elem_bytes(self) -> usize {
        match self {
            TensorDtype::Bf16 | TensorDtype::Fp16 => 2,
            TensorDtype::Fp32 | TensorDtype::I32 => 4,
            TensorDtype::I64 => 8,
            TensorDtype::U8 => 1,
        }
    }

    pub fn from_str_name(s: &str) -> Option<Self> {
        match s.to_ascii_lowercase().as_str() {
            "bf16" | "bfloat16" | "torch.bfloat16" => Some(Self::Bf16),
            "fp32" | "float32" | "torch.float32" => Some(Self::Fp32),
            "fp16" | "float16" | "torch.float16" => Some(Self::Fp16),
            "i64" | "int64" | "torch.int64" => Some(Self::I64),
            "i32" | "int32" | "torch.int32" => Some(Self::I32),
            "u8" | "uint8" | "torch.uint8" => Some(Self::U8),
            _ => None,
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            TensorDtype::Bf16 => "bf16",
            TensorDtype::Fp32 => "fp32",
            TensorDtype::Fp16 => "fp16",
            TensorDtype::I64 => "i64",
            TensorDtype::I32 => "i32",
            TensorDtype::U8 => "u8",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum TensorCodec {
    /// Ordered-float byte-plane transpose against zero-base + Zstd (ZipNN-class lossless base).
    OrderedFloatZeroBaseZstd,
    /// Ordered-float ZigZag signed residual vs anchored `base_step` + byte-plane transpose + Zstd.
    OrderedFloatDeltaZstd,
    /// Raw Zstd compression (for FP16, integer tensors, RNG blobs).
    ZstdRaw,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TensorChunkMeta {
    pub name: String,
    pub shape: Vec<usize>,
    pub dtype: TensorDtype,
    pub codec: TensorCodec,
    pub offset: u64,
    pub compressed_len: u64,
    pub raw_len: u64,
    pub crc32c: u32,
    pub raw_blake3: [u8; 32],
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CheckpointManifest {
    pub version: u32,
    pub run_id: String,
    pub branch: String,
    pub step: u64,
    pub is_base: bool,
    pub base_branch: String,
    pub base_step: u64,
    pub cursor: Option<StreamCursor>,
    pub metadata_json: String,
    pub rng_chunk: Option<TensorChunkMeta>,
    pub tensors: Vec<TensorChunkMeta>,
    pub total_raw_bytes: u64,
    pub total_compressed_bytes: u64,
    pub stall_us: u64,
    pub data_file: String,
    /// Content-addressed BLAKE3 digest over canonical manifest CBOR (with this field set to `None`).
    #[serde(default)]
    pub manifest_blake3: Option<[u8; 32]>,
    /// Exact immutable data file of the anchored base checkpoint (guards base re-save).
    #[serde(default)]
    pub base_data_file: Option<String>,
    /// Exact immutable `manifest_blake3` of the anchored base checkpoint (BUG-01).
    #[serde(default)]
    pub base_manifest_blake3: Option<[u8; 32]>,
}

impl CheckpointManifest {
    pub fn compute_manifest_blake3(&self) -> Result<[u8; 32], String> {
        let mut copy = self.clone();
        copy.manifest_blake3 = None;
        let mut buf = Vec::new();
        ciborium::into_writer(&copy, &mut buf).map_err(|e| e.to_string())?;
        let mut h = blake3::Hasher::new();
        h.update(b"epochfork.ckpt.manifest.v2");
        h.update(&buf);
        Ok(*h.finalize().as_bytes())
    }

    pub fn compression_ratio(&self) -> f64 {
        if self.total_compressed_bytes == 0 {
            1.0
        } else {
            self.total_raw_bytes as f64 / self.total_compressed_bytes as f64
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BranchHead {
    pub run_id: String,
    pub branch: String,
    pub latest_step: u64,
    pub parent_branch: Option<String>,
    pub forked_from_step: Option<u64>,
}
