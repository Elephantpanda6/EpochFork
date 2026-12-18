//! `.epfk` v2 columnar + multimodal shard format, O(log N) Roaring rank/select active-doc index,
//! and refcounted shard garbage collector.
//!
//! Binary layout of `.epfk` v2:
//!   `[0 .. 128)`                           `V2ShardHeader` (128B, CRC32C-verified, BLAKE3 Merkle root)
//!   `[128 .. doc_table_offset)`            64B-aligned column blocks (`TokensU32`, `SftLossMaskBits`,
//!                                          `DpoGroupMeta`, `MultimodalBlob { mime_tag }`)
//!   `[doc_table_offset .. block_table_offset)`
//!                                          CRC32C-verified `DocTable` (`V2DocRecord` array + `V2MediaRef` array)
//!   `[block_table_offset .. eof)`          CRC32C-verified monotonic non-overlapping `BlockTable` (`V2BlockEntry` array)

use crate::format::ShardError;
use crate::io::{open_shard_io, IoError, ShardIo};
use crate::store::{StoreError, ViewManifest};
use blake3::Hasher;
use epochfork_core::debug::{
    check_failpoint, check_invariant, debug_config, record_event, InvariantMode,
};
use epochfork_core::{atomic_write_bytes, crc32c, validate_shard_id, FileLock};
use roaring::RoaringTreemap;
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, HashMap, HashSet};
use std::fs;
use std::io::Cursor;
use std::path::{Path, PathBuf};
use std::sync::Arc;

/// Domain-separated magic header for `.epfk` v2 shards.
pub const EPFK_V2_MAGIC: [u8; 8] = *b"EPFK\x02\x00\x00\x00";
pub const EPFK_V2_VERSION: u32 = 2;
pub const V2_HEADER_SIZE: usize = 128;
pub const V2_BLOCK_ENTRY_SIZE: usize = 32;
pub const V2_DOC_RECORD_SIZE: usize = 56;
pub const V2_MEDIA_REF_SIZE: usize = 16;
pub const DEFAULT_V2_BLOCK_TOKENS: u32 = 65_536;
pub const MAX_V2_BLOCK_TOKENS: u32 = 16 * 1024 * 1024;
/// Upper bound on any single decompressed v2 block payload (256 MiB zip-bomb guard).
pub const MAX_V2_BLOCK_RAW_BYTES: u32 = 256 * 1024 * 1024;

pub const V2_FLAG_ZSTD: u32 = 1 << 0;
const V2_KNOWN_HEADER_FLAGS: u32 = V2_FLAG_ZSTD;
const V2_KNOWN_BLOCK_FLAGS: u32 = V2_FLAG_ZSTD;

const DOC_FLAG_HAS_LOSS_MASK: u8 = 1 << 0;
const DOC_FLAG_HAS_GROUP_ID: u8 = 1 << 1;

const COL_TAG_TOKENS_U32: u16 = 1;
const COL_TAG_SFT_LOSS_MASK_BITS: u16 = 2;
const COL_TAG_DPO_GROUP_META: u16 = 3;
const COL_TAG_MULTIMODAL_BLOB: u16 = 4;

/// Column type stored in an `.epfk` v2 block.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum ColumnKind {
    TokensU32,
    SftLossMaskBits,
    DpoGroupMeta,
    MultimodalBlob { mime_tag: u16 },
}

impl ColumnKind {
    #[inline]
    pub fn to_tag_and_aux(self) -> (u16, u16) {
        match self {
            Self::TokensU32 => (COL_TAG_TOKENS_U32, 0),
            Self::SftLossMaskBits => (COL_TAG_SFT_LOSS_MASK_BITS, 0),
            Self::DpoGroupMeta => (COL_TAG_DPO_GROUP_META, 0),
            Self::MultimodalBlob { mime_tag } => (COL_TAG_MULTIMODAL_BLOB, mime_tag),
        }
    }

    pub fn from_tag_and_aux(tag: u16, aux: u16) -> Result<Self, StoreError> {
        match tag {
            COL_TAG_TOKENS_U32 if aux == 0 => Ok(Self::TokensU32),
            COL_TAG_SFT_LOSS_MASK_BITS if aux == 0 => Ok(Self::SftLossMaskBits),
            COL_TAG_DPO_GROUP_META if aux == 0 => Ok(Self::DpoGroupMeta),
            COL_TAG_MULTIMODAL_BLOB => Ok(Self::MultimodalBlob { mime_tag: aux }),
            _ => Err(StoreError::Shard(ShardError::Corrupt(format!(
                "invalid v2 column tag={tag} aux={aux}"
            )))),
        }
    }
}

/// A single columnar + multimodal document in `.epfk` v2.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct V2Document {
    pub doc_id: u64,
    pub tokens: Vec<u32>,
    pub loss_mask_bits: Option<Vec<u8>>,
    pub group_id: Option<u64>,
    pub group_role: u8,
    pub media_blobs: Vec<(u16, Vec<u8>)>,
    pub domain_id: u16,
    pub quality_score: f32,
}

/// Configuration for writing `.epfk` v2 shards.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct V2WriteConfig {
    pub block_tokens: u32,
    pub compress_zstd: bool,
    pub zstd_level: i32,
    pub tokenizer_hash: [u8; 32],
}

impl Default for V2WriteConfig {
    fn default() -> Self {
        Self {
            block_tokens: DEFAULT_V2_BLOCK_TOKENS,
            compress_zstd: true,
            zstd_level: 3,
            tokenizer_hash: [0u8; 32],
        }
    }
}

impl V2WriteConfig {
    pub fn validate(&self) -> Result<(), StoreError> {
        if self.block_tokens == 0 || self.block_tokens > MAX_V2_BLOCK_TOKENS {
            return Err(StoreError::InvalidArgument(format!(
                "v2 block_tokens ({}) must be in 1..={MAX_V2_BLOCK_TOKENS}",
                self.block_tokens
            )));
        }
        if self.compress_zstd && (self.zstd_level < -131_072 || self.zstd_level > 22) {
            return Err(StoreError::InvalidArgument(format!(
                "v2 zstd_level ({}) out of valid range -131072..=22",
                self.zstd_level
            )));
        }
        Ok(())
    }
}

/// On-disk 32-byte descriptor for one 64B-aligned column block.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct V2BlockEntry {
    pub column: ColumnKind,
    pub flags: u32,
    pub offset: u64,
    pub compressed_len: u32,
    pub raw_len: u32,
    pub item_count: u32,
    pub crc32c: u32,
}

impl V2BlockEntry {
    #[inline]
    pub fn is_zstd(&self) -> bool {
        (self.flags & V2_FLAG_ZSTD) != 0
    }

    pub fn to_bytes(&self) -> [u8; V2_BLOCK_ENTRY_SIZE] {
        let (tag, aux) = self.column.to_tag_and_aux();
        let mut b = [0u8; V2_BLOCK_ENTRY_SIZE];
        b[0..2].copy_from_slice(&tag.to_le_bytes());
        b[2..4].copy_from_slice(&aux.to_le_bytes());
        b[4..8].copy_from_slice(&self.flags.to_le_bytes());
        b[8..16].copy_from_slice(&self.offset.to_le_bytes());
        b[16..20].copy_from_slice(&self.compressed_len.to_le_bytes());
        b[20..24].copy_from_slice(&self.raw_len.to_le_bytes());
        b[24..28].copy_from_slice(&self.item_count.to_le_bytes());
        b[28..32].copy_from_slice(&self.crc32c.to_le_bytes());
        b
    }

    pub fn from_bytes(b: &[u8; V2_BLOCK_ENTRY_SIZE]) -> Result<Self, StoreError> {
        let tag = u16::from_le_bytes(b[0..2].try_into().unwrap());
        let aux = u16::from_le_bytes(b[2..4].try_into().unwrap());
        let column = ColumnKind::from_tag_and_aux(tag, aux)?;
        let flags = u32::from_le_bytes(b[4..8].try_into().unwrap());
        if (flags & !V2_KNOWN_BLOCK_FLAGS) != 0 {
            return Err(StoreError::Shard(ShardError::Corrupt(format!(
                "unknown v2 block flags {flags:#010x}"
            ))));
        }
        Ok(Self {
            column,
            flags,
            offset: u64::from_le_bytes(b[8..16].try_into().unwrap()),
            compressed_len: u32::from_le_bytes(b[16..20].try_into().unwrap()),
            raw_len: u32::from_le_bytes(b[20..24].try_into().unwrap()),
            item_count: u32::from_le_bytes(b[24..28].try_into().unwrap()),
            crc32c: u32::from_le_bytes(b[28..32].try_into().unwrap()),
        })
    }
}

/// 128-byte CRC32C-verified header for `.epfk` v2 shards.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct V2ShardHeader {
    pub version: u32,
    pub flags: u32,
    pub doc_count: u64,
    pub token_count: u64,
    pub block_count: u32,
    pub block_table_crc32c: u32,
    pub block_table_offset: u64,
    pub doc_table_offset: u64,
    pub doc_table_crc32c: u32,
    pub header_crc32c: u32,
    pub tokenizer_hash: [u8; 32],
    pub merkle_root: [u8; 32],
}

impl V2ShardHeader {
    #[inline]
    pub fn is_zstd(&self) -> bool {
        (self.flags & V2_FLAG_ZSTD) != 0
    }

    fn compute_header_crc(raw: &[u8; V2_HEADER_SIZE]) -> u32 {
        let c1 = crc32c(0, &raw[0..60]);
        crc32c(c1, &raw[64..V2_HEADER_SIZE])
    }

    pub fn to_bytes(&self) -> [u8; V2_HEADER_SIZE] {
        let mut b = [0u8; V2_HEADER_SIZE];
        b[0..8].copy_from_slice(&EPFK_V2_MAGIC);
        b[8..12].copy_from_slice(&self.version.to_le_bytes());
        b[12..16].copy_from_slice(&self.flags.to_le_bytes());
        b[16..24].copy_from_slice(&self.doc_count.to_le_bytes());
        b[24..32].copy_from_slice(&self.token_count.to_le_bytes());
        b[32..36].copy_from_slice(&self.block_count.to_le_bytes());
        b[36..40].copy_from_slice(&self.block_table_crc32c.to_le_bytes());
        b[40..48].copy_from_slice(&self.block_table_offset.to_le_bytes());
        b[48..56].copy_from_slice(&self.doc_table_offset.to_le_bytes());
        b[56..60].copy_from_slice(&self.doc_table_crc32c.to_le_bytes());
        b[64..96].copy_from_slice(&self.tokenizer_hash);
        b[96..128].copy_from_slice(&self.merkle_root);
        let hcrc = Self::compute_header_crc(&b);
        b[60..64].copy_from_slice(&hcrc.to_le_bytes());
        b
    }

    pub fn from_bytes(b: &[u8; V2_HEADER_SIZE]) -> Result<Self, StoreError> {
        if b[0..8] != EPFK_V2_MAGIC {
            return Err(StoreError::Shard(ShardError::InvalidHeader));
        }
        let stored_crc = u32::from_le_bytes(b[60..64].try_into().unwrap());
        let actual_crc = Self::compute_header_crc(b);
        if stored_crc != actual_crc {
            return Err(StoreError::Shard(ShardError::ChecksumMismatch {
                block_idx: usize::MAX,
                expected: stored_crc,
                actual: actual_crc,
            }));
        }
        let version = u32::from_le_bytes(b[8..12].try_into().unwrap());
        if version != EPFK_V2_VERSION {
            return Err(StoreError::Shard(ShardError::InvalidHeader));
        }
        let flags = u32::from_le_bytes(b[12..16].try_into().unwrap());
        if (flags & !V2_KNOWN_HEADER_FLAGS) != 0 {
            return Err(StoreError::Shard(ShardError::InvalidHeader));
        }
        Ok(Self {
            version,
            flags,
            doc_count: u64::from_le_bytes(b[16..24].try_into().unwrap()),
            token_count: u64::from_le_bytes(b[24..32].try_into().unwrap()),
            block_count: u32::from_le_bytes(b[32..36].try_into().unwrap()),
            block_table_crc32c: u32::from_le_bytes(b[36..40].try_into().unwrap()),
            block_table_offset: u64::from_le_bytes(b[40..48].try_into().unwrap()),
            doc_table_offset: u64::from_le_bytes(b[48..56].try_into().unwrap()),
            doc_table_crc32c: u32::from_le_bytes(b[56..60].try_into().unwrap()),
            header_crc32c: stored_crc,
            tokenizer_hash: b[64..96].try_into().unwrap(),
            merkle_root: b[96..128].try_into().unwrap(),
        })
    }
}

#[derive(Debug, Clone, Copy)]
struct V2DocRecord {
    doc_id: u64,
    token_start: u64,
    token_len: u32,
    flags: u8,
    group_role: u8,
    domain_id: u16,
    quality_score: f32,
    group_id: u64,
    loss_mask_offset: u64,
    loss_mask_len: u32,
    media_start: u32,
    media_count: u32,
}

impl V2DocRecord {
    fn to_bytes(self) -> [u8; V2_DOC_RECORD_SIZE] {
        let mut b = [0u8; V2_DOC_RECORD_SIZE];
        b[0..8].copy_from_slice(&self.doc_id.to_le_bytes());
        b[8..16].copy_from_slice(&self.token_start.to_le_bytes());
        b[16..20].copy_from_slice(&self.token_len.to_le_bytes());
        b[20] = self.flags;
        b[21] = self.group_role;
        b[22..24].copy_from_slice(&self.domain_id.to_le_bytes());
        b[24..28].copy_from_slice(&self.quality_score.to_le_bytes());
        b[28..36].copy_from_slice(&self.group_id.to_le_bytes());
        b[36..44].copy_from_slice(&self.loss_mask_offset.to_le_bytes());
        b[44..48].copy_from_slice(&self.loss_mask_len.to_le_bytes());
        b[48..52].copy_from_slice(&self.media_start.to_le_bytes());
        b[52..56].copy_from_slice(&self.media_count.to_le_bytes());
        b
    }

    fn from_bytes(b: &[u8; V2_DOC_RECORD_SIZE]) -> Result<Self, StoreError> {
        let flags = b[20];
        if (flags & !(DOC_FLAG_HAS_LOSS_MASK | DOC_FLAG_HAS_GROUP_ID)) != 0 {
            return Err(StoreError::Shard(ShardError::Corrupt(format!(
                "invalid v2 doc record flags {flags:#04x}"
            ))));
        }
        Ok(Self {
            doc_id: u64::from_le_bytes(b[0..8].try_into().unwrap()),
            token_start: u64::from_le_bytes(b[8..16].try_into().unwrap()),
            token_len: u32::from_le_bytes(b[16..20].try_into().unwrap()),
            flags,
            group_role: b[21],
            domain_id: u16::from_le_bytes(b[22..24].try_into().unwrap()),
            quality_score: f32::from_le_bytes(b[24..28].try_into().unwrap()),
            group_id: u64::from_le_bytes(b[28..36].try_into().unwrap()),
            loss_mask_offset: u64::from_le_bytes(b[36..44].try_into().unwrap()),
            loss_mask_len: u32::from_le_bytes(b[44..48].try_into().unwrap()),
            media_start: u32::from_le_bytes(b[48..52].try_into().unwrap()),
            media_count: u32::from_le_bytes(b[52..56].try_into().unwrap()),
        })
    }
}

#[derive(Debug, Clone, Copy)]
struct V2MediaRef {
    block_idx: u32,
    offset_in_block: u32,
    len: u32,
    mime_tag: u16,
}

impl V2MediaRef {
    fn to_bytes(self) -> [u8; V2_MEDIA_REF_SIZE] {
        let mut b = [0u8; V2_MEDIA_REF_SIZE];
        b[0..4].copy_from_slice(&self.block_idx.to_le_bytes());
        b[4..8].copy_from_slice(&self.offset_in_block.to_le_bytes());
        b[8..12].copy_from_slice(&self.len.to_le_bytes());
        b[12..14].copy_from_slice(&self.mime_tag.to_le_bytes());
        b[14..16].copy_from_slice(&0u16.to_le_bytes());
        b
    }

    fn from_bytes(b: &[u8; V2_MEDIA_REF_SIZE]) -> Result<Self, StoreError> {
        let reserved = u16::from_le_bytes(b[14..16].try_into().unwrap());
        if reserved != 0 {
            return Err(StoreError::Shard(ShardError::Corrupt(format!(
                "non-zero reserved field {reserved} in v2 media ref"
            ))));
        }
        Ok(Self {
            block_idx: u32::from_le_bytes(b[0..4].try_into().unwrap()),
            offset_in_block: u32::from_le_bytes(b[4..8].try_into().unwrap()),
            len: u32::from_le_bytes(b[8..12].try_into().unwrap()),
            mime_tag: u16::from_le_bytes(b[12..14].try_into().unwrap()),
        })
    }
}

/// Computes the domain-separated BLAKE3 leaf digest for a v2 block descriptor + on-disk payload.
pub fn block_leaf_hash(entry: &V2BlockEntry, on_disk_payload: &[u8]) -> [u8; 32] {
    let mut h = Hasher::new();
    h.update(b"epfk.v2.leaf");
    h.update(&entry.to_bytes());
    h.update(on_disk_payload);
    *h.finalize().as_bytes()
}

#[inline]
fn merkle_parent_hash(left: &[u8; 32], right: &[u8; 32]) -> [u8; 32] {
    let mut h = Hasher::new();
    h.update(b"epfk.v2.node");
    h.update(left);
    h.update(right);
    *h.finalize().as_bytes()
}

/// Computes a binary BLAKE3 Merkle tree root over an ordered slice of 32-byte block leaves.
pub fn merkle_root_from_leaves(leaves: &[[u8; 32]]) -> [u8; 32] {
    if leaves.is_empty() {
        return *blake3::hash(b"epfk.v2.merkle.empty").as_bytes();
    }
    if leaves.len() == 1 {
        return leaves[0];
    }
    let mut level: Vec<[u8; 32]> = leaves.to_vec();
    while level.len() > 1 {
        let next_len = level.len().div_ceil(2);
        let mut next = Vec::with_capacity(next_len);
        let mut i = 0usize;
        while i < level.len() {
            let left = level[i];
            let right = if i + 1 < level.len() {
                level[i + 1]
            } else {
                left
            };
            next.push(merkle_parent_hash(&left, &right));
            i += 2;
        }
        level = next;
    }
    level[0]
}

/// Binary Merkle inclusion proof for a single block leaf.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MerkleProof {
    pub leaf_index: usize,
    pub siblings: Vec<[u8; 32]>,
}

/// Builds a binary Merkle inclusion proof for `leaves[leaf_index]`.
pub fn build_merkle_proof(leaves: &[[u8; 32]], leaf_index: usize) -> Option<MerkleProof> {
    if leaf_index >= leaves.len() {
        return None;
    }
    let mut siblings = Vec::new();
    let mut level: Vec<[u8; 32]> = leaves.to_vec();
    let mut idx = leaf_index;
    while level.len() > 1 {
        let sib_idx = if idx % 2 == 0 {
            if idx + 1 < level.len() {
                idx + 1
            } else {
                idx
            }
        } else {
            idx - 1
        };
        siblings.push(level[sib_idx]);
        let mut next = Vec::with_capacity(level.len().div_ceil(2));
        let mut i = 0usize;
        while i < level.len() {
            let left = level[i];
            let right = if i + 1 < level.len() {
                level[i + 1]
            } else {
                left
            };
            next.push(merkle_parent_hash(&left, &right));
            i += 2;
        }
        level = next;
        idx /= 2;
    }
    Some(MerkleProof {
        leaf_index,
        siblings,
    })
}

/// Verifies a binary Merkle inclusion proof against `expected_root`.
pub fn verify_merkle_proof(
    leaf: &[u8; 32],
    proof: &MerkleProof,
    expected_root: &[u8; 32],
) -> bool {
    let mut cur = *leaf;
    let mut idx = proof.leaf_index;
    for sib in &proof.siblings {
        cur = if idx % 2 == 0 {
            merkle_parent_hash(&cur, sib)
        } else {
            merkle_parent_hash(sib, &cur)
        };
        idx /= 2;
    }
    &cur == expected_root
}

/// Deterministic in-memory `ShardIo` mock for zero-disk unit and fault-injection testing.
#[derive(Debug, Clone)]
pub struct InMemoryShardIo {
    data: Vec<u8>,
}

impl InMemoryShardIo {
    pub fn new(data: Vec<u8>) -> Self {
        Self { data }
    }

    pub fn as_bytes(&self) -> &[u8] {
        &self.data
    }
}

impl ShardIo for InMemoryShardIo {
    fn file_len(&self) -> u64 {
        self.data.len() as u64
    }

    fn read_exact_at(&self, offset: u64, buf: &mut [u8]) -> Result<(), IoError> {
        let file_len = self.data.len() as u64;
        let end = offset.checked_add(buf.len() as u64).ok_or(IoError::UnexpectedEof {
            offset,
            len: buf.len(),
            file_len,
        })?;
        if end > file_len {
            return Err(IoError::UnexpectedEof {
                offset,
                len: buf.len(),
                file_len,
            });
        }
        buf.copy_from_slice(&self.data[offset as usize..end as usize]);
        Ok(())
    }
}

fn push_block(
    out: &mut Vec<u8>,
    blocks: &mut Vec<V2BlockEntry>,
    leaves: &mut Vec<[u8; 32]>,
    column: ColumnKind,
    raw_bytes: &[u8],
    item_count: u32,
    cfg: &V2WriteConfig,
) -> Result<u32, StoreError> {
    let raw_len = u32::try_from(raw_bytes.len()).map_err(|_| {
        StoreError::InvalidArgument(format!(
            "v2 block raw length ({}) overflows u32",
            raw_bytes.len()
        ))
    })?;
    if raw_len > MAX_V2_BLOCK_RAW_BYTES {
        return Err(StoreError::InvalidArgument(format!(
            "v2 block raw length ({raw_len}) exceeds limit ({MAX_V2_BLOCK_RAW_BYTES})"
        )));
    }

    let (payload, block_flags) = if cfg.compress_zstd {
        let compressed = zstd::bulk::compress(raw_bytes, cfg.zstd_level)
            .map_err(|e| StoreError::Shard(ShardError::Codec(e.to_string())))?;
        (compressed, V2_FLAG_ZSTD)
    } else {
        (raw_bytes.to_vec(), 0u32)
    };

    let compressed_len = u32::try_from(payload.len()).map_err(|_| {
        StoreError::InvalidArgument(format!(
            "v2 compressed block length ({}) overflows u32",
            payload.len()
        ))
    })?;

    // Align block start to 64 bytes.
    let pad = (64 - (out.len() % 64)) % 64;
    if pad > 0 {
        out.extend_from_slice(&[0u8; 64][..pad]);
    }
    let offset = out.len() as u64;
    let crc = crc32c(0, &payload);

    let entry = V2BlockEntry {
        column,
        flags: block_flags,
        offset,
        compressed_len,
        raw_len,
        item_count,
        crc32c: crc,
    };
    let leaf = block_leaf_hash(&entry, &payload);
    out.extend_from_slice(&payload);

    let block_idx = u32::try_from(blocks.len())
        .map_err(|_| StoreError::InvalidArgument("v2 block count overflows u32".into()))?;
    blocks.push(entry);
    leaves.push(leaf);
    Ok(block_idx)
}

/// Serializes an `.epfk` v2 shard into an owned byte vector alongside its `V2ShardHeader`.
pub fn serialize_v2_shard_bytes(
    docs: &[V2Document],
    cfg: &V2WriteConfig,
) -> Result<(Vec<u8>, V2ShardHeader), StoreError> {
    cfg.validate()?;

    let mut all_tokens: Vec<u32> = Vec::new();
    let mut all_loss_mask: Vec<u8> = Vec::new();
    let mut dpo_meta_raw: Vec<u8> = Vec::with_capacity(docs.len() * 24);
    let mut media_by_mime: BTreeMap<u16, Vec<u8>> = BTreeMap::new();
    let mut doc_records: Vec<V2DocRecord> = Vec::with_capacity(docs.len());
    // Pending media placements: (mime_tag, offset_in_mime_buf, len)
    let mut pending_media: Vec<(u16, u32, u32)> = Vec::new();

    for doc in docs {
        if doc.quality_score.is_nan() {
            return Err(StoreError::InvalidArgument(format!(
                "v2 document {} has NaN quality_score",
                doc.doc_id
            )));
        }
        let token_start = all_tokens.len() as u64;
        let token_len = u32::try_from(doc.tokens.len()).map_err(|_| {
            StoreError::InvalidArgument(format!(
                "v2 document {} token count ({}) overflows u32",
                doc.doc_id,
                doc.tokens.len()
            ))
        })?;
        all_tokens.extend_from_slice(&doc.tokens);

        let mut flags = 0u8;
        let loss_mask_offset = all_loss_mask.len() as u64;
        let loss_mask_len = match &doc.loss_mask_bits {
            Some(bits) => {
                flags |= DOC_FLAG_HAS_LOSS_MASK;
                let len = u32::try_from(bits.len()).map_err(|_| {
                    StoreError::InvalidArgument(format!(
                        "v2 document {} loss_mask_bits length overflows u32",
                        doc.doc_id
                    ))
                })?;
                all_loss_mask.extend_from_slice(bits);
                len
            }
            None => 0u32,
        };

        let group_id = match doc.group_id {
            Some(gid) => {
                flags |= DOC_FLAG_HAS_GROUP_ID;
                gid
            }
            None => 0u64,
        };

        // Columnar DPO/group metadata record (24 bytes per doc)
        dpo_meta_raw.extend_from_slice(&doc.doc_id.to_le_bytes());
        dpo_meta_raw.push(if doc.group_id.is_some() { 1 } else { 0 });
        dpo_meta_raw.push(doc.group_role);
        dpo_meta_raw.extend_from_slice(&doc.domain_id.to_le_bytes());
        dpo_meta_raw.extend_from_slice(&doc.quality_score.to_le_bytes());
        dpo_meta_raw.extend_from_slice(&group_id.to_le_bytes());

        let media_start = u32::try_from(pending_media.len())
            .map_err(|_| StoreError::InvalidArgument("v2 media ref count overflows u32".into()))?;
        let media_count = u32::try_from(doc.media_blobs.len()).map_err(|_| {
            StoreError::InvalidArgument("v2 per-doc media blob count overflows u32".into())
        })?;
        for (mime_tag, blob) in &doc.media_blobs {
            let buf = media_by_mime.entry(*mime_tag).or_default();
            let off = u32::try_from(buf.len()).map_err(|_| {
                StoreError::InvalidArgument(format!(
                    "v2 media column for mime_tag={mime_tag} exceeds u32 bytes"
                ))
            })?;
            let blen = u32::try_from(blob.len()).map_err(|_| {
                StoreError::InvalidArgument(format!(
                    "v2 media blob length ({}) overflows u32",
                    blob.len()
                ))
            })?;
            buf.extend_from_slice(blob);
            pending_media.push((*mime_tag, off, blen));
        }

        doc_records.push(V2DocRecord {
            doc_id: doc.doc_id,
            token_start,
            token_len,
            flags,
            group_role: doc.group_role,
            domain_id: doc.domain_id,
            quality_score: doc.quality_score,
            group_id,
            loss_mask_offset,
            loss_mask_len,
            media_start,
            media_count,
        });
    }

    let mut out: Vec<u8> = Vec::with_capacity(V2_HEADER_SIZE + all_tokens.len() * 4);
    out.resize(V2_HEADER_SIZE, 0u8);

    let mut blocks: Vec<V2BlockEntry> = Vec::new();
    let mut leaves: Vec<[u8; 32]> = Vec::new();

    // 1. TokensU32 blocks
    let block_tokens = cfg.block_tokens as usize;
    for chunk in all_tokens.chunks(block_tokens) {
        let mut raw = Vec::with_capacity(chunk.len() * 4);
        for &tok in chunk {
            raw.extend_from_slice(&tok.to_le_bytes());
        }
        push_block(
            &mut out,
            &mut blocks,
            &mut leaves,
            ColumnKind::TokensU32,
            &raw,
            chunk.len() as u32,
            cfg,
        )?;
    }

    // 2. SftLossMaskBits blocks (chunked at 1 MiB raw)
    if !all_loss_mask.is_empty() {
        const LOSS_MASK_BLOCK_BYTES: usize = 1024 * 1024;
        for chunk in all_loss_mask.chunks(LOSS_MASK_BLOCK_BYTES) {
            push_block(
                &mut out,
                &mut blocks,
                &mut leaves,
                ColumnKind::SftLossMaskBits,
                chunk,
                chunk.len() as u32,
                cfg,
            )?;
        }
    }

    // 3. DpoGroupMeta block
    if !dpo_meta_raw.is_empty() {
        let item_count = u32::try_from(docs.len())
            .map_err(|_| StoreError::InvalidArgument("v2 doc count overflows u32".into()))?;
        push_block(
            &mut out,
            &mut blocks,
            &mut leaves,
            ColumnKind::DpoGroupMeta,
            &dpo_meta_raw,
            item_count,
            cfg,
        )?;
    }

    // 4. MultimodalBlob { mime_tag } blocks (one per distinct mime_tag)
    let mut mime_to_block_idx: HashMap<u16, u32> = HashMap::with_capacity(media_by_mime.len());
    for (mime_tag, raw_blob_col) in &media_by_mime {
        let bidx = push_block(
            &mut out,
            &mut blocks,
            &mut leaves,
            ColumnKind::MultimodalBlob {
                mime_tag: *mime_tag,
            },
            raw_blob_col,
            raw_blob_col.len() as u32,
            cfg,
        )?;
        mime_to_block_idx.insert(*mime_tag, bidx);
    }

    // 5. Serialize DocTable (aligned to 64B)
    let doc_pad = (64 - (out.len() % 64)) % 64;
    if doc_pad > 0 {
        out.extend_from_slice(&[0u8; 64][..doc_pad]);
    }
    let doc_table_offset = out.len() as u64;
    let mut doc_table_bytes =
        Vec::with_capacity(doc_records.len() * V2_DOC_RECORD_SIZE + 4 + pending_media.len() * V2_MEDIA_REF_SIZE);
    for rec in &doc_records {
        doc_table_bytes.extend_from_slice(&rec.to_bytes());
    }
    let media_ref_count = u32::try_from(pending_media.len())
        .map_err(|_| StoreError::InvalidArgument("v2 media ref count overflows u32".into()))?;
    doc_table_bytes.extend_from_slice(&media_ref_count.to_le_bytes());
    for (mime_tag, off, len) in pending_media {
        let block_idx = mime_to_block_idx[&mime_tag];
        let mref = V2MediaRef {
            block_idx,
            offset_in_block: off,
            len,
            mime_tag,
        };
        doc_table_bytes.extend_from_slice(&mref.to_bytes());
    }
    let doc_table_crc32c = crc32c(0, &doc_table_bytes);
    out.extend_from_slice(&doc_table_bytes);

    // 6. Serialize BlockTable
    let block_table_offset = out.len() as u64;
    let mut block_table_bytes = Vec::with_capacity(blocks.len() * V2_BLOCK_ENTRY_SIZE);
    for entry in &blocks {
        block_table_bytes.extend_from_slice(&entry.to_bytes());
    }
    let block_table_crc32c = crc32c(0, &block_table_bytes);
    out.extend_from_slice(&block_table_bytes);

    // 7. Finalize Header + Binary Merkle Root
    let merkle_root = merkle_root_from_leaves(&leaves);
    let header_flags = if cfg.compress_zstd { V2_FLAG_ZSTD } else { 0 };
    let mut header = V2ShardHeader {
        version: EPFK_V2_VERSION,
        flags: header_flags,
        doc_count: docs.len() as u64,
        token_count: all_tokens.len() as u64,
        block_count: blocks.len() as u32,
        block_table_crc32c,
        block_table_offset,
        doc_table_offset,
        doc_table_crc32c,
        header_crc32c: 0,
        tokenizer_hash: cfg.tokenizer_hash,
        merkle_root,
    };
    let header_bytes = header.to_bytes();
    header.header_crc32c = u32::from_le_bytes(header_bytes[60..64].try_into().unwrap());
    out[0..V2_HEADER_SIZE].copy_from_slice(&header_bytes);

    if debug_config().invariant_mode != InvariantMode::Off {
        check_invariant(
            "store_v2",
            out.len() as u64 == block_table_offset + (blocks.len() as u64) * (V2_BLOCK_ENTRY_SIZE as u64),
            "serialized v2 shard length mismatch",
        )
        .map_err(StoreError::IntegrityMismatch)?;
    }

    Ok((out, header))
}

/// Atomically writes an `.epfk` v2 shard with configurable block sizing and compression.
pub fn write_v2_shard_with_config(
    path: &Path,
    docs: &[V2Document],
    cfg: &V2WriteConfig,
) -> Result<V2ShardHeader, StoreError> {
    let (bytes, header) = serialize_v2_shard_bytes(docs, cfg)?;

    check_failpoint("store_v2.write_shard.before_rename")
        .map_err(|msg| StoreError::Io(std::io::Error::new(std::io::ErrorKind::Other, msg)))?;

    atomic_write_bytes(path, &bytes)?;

    record_event(
        "store_v2",
        "write_shard",
        format!(
            "path={} docs={} tokens={} blocks={} bytes={}",
            path.display(),
            header.doc_count,
            header.token_count,
            header.block_count,
            bytes.len()
        ),
        true,
    );
    Ok(header)
}

/// Atomically writes an `.epfk` v2 columnar + multimodal shard using `epochfork_core::atomic_write_bytes`.
pub fn write_v2_shard(
    path: &Path,
    docs: &[V2Document],
    tokenizer_hash: [u8; 32],
    zstd_level: i32,
) -> Result<V2ShardHeader, StoreError> {
    let cfg = V2WriteConfig {
        block_tokens: DEFAULT_V2_BLOCK_TOKENS,
        compress_zstd: true,
        zstd_level,
        tokenizer_hash,
    };
    write_v2_shard_with_config(path, docs, &cfg)
}

/// Random-access reader for `.epfk` v2 shards with strict bounds/overlap checks and CRC32C/Merkle verification.
pub struct V2ShardReader {
    io: Arc<dyn ShardIo>,
    header: V2ShardHeader,
    blocks: Vec<V2BlockEntry>,
    doc_records: Vec<V2DocRecord>,
    media_refs: Vec<V2MediaRef>,
    /// Cumulative token start offsets for each `TokensU32` block: `(block_idx, token_start, token_len)`.
    token_blocks: Vec<(usize, u64, u32)>,
    /// Cumulative byte start offsets for each `SftLossMaskBits` block: `(block_idx, byte_start, byte_len)`.
    loss_mask_blocks: Vec<(usize, u64, u32)>,
}

impl V2ShardReader {
    pub fn open(path: &Path) -> Result<Self, StoreError> {
        let io = open_shard_io(path).map_err(ShardError::Io)?;
        Self::from_io(Arc::from(io))
    }

    pub fn from_io(io: Arc<dyn ShardIo>) -> Result<Self, StoreError> {
        let file_len = io.file_len();
        if file_len < V2_HEADER_SIZE as u64 {
            return Err(StoreError::Shard(ShardError::InvalidHeader));
        }

        let mut hdr_buf = [0u8; V2_HEADER_SIZE];
        io.read_exact_at(0, &mut hdr_buf).map_err(ShardError::Io)?;
        let header = V2ShardHeader::from_bytes(&hdr_buf)?;

        if header.doc_table_offset < V2_HEADER_SIZE as u64
            || header.block_table_offset < header.doc_table_offset
            || header.block_table_offset > file_len
        {
            return Err(StoreError::Shard(ShardError::Corrupt(format!(
                "invalid v2 section offsets: doc_table={} block_table={} file_len={file_len}",
                header.doc_table_offset, header.block_table_offset
            ))));
        }

        let expected_bt_bytes = (header.block_count as u64)
            .checked_mul(V2_BLOCK_ENTRY_SIZE as u64)
            .ok_or_else(|| StoreError::Shard(ShardError::Corrupt("block_table size overflow".into())))?;
        let actual_bt_bytes = file_len - header.block_table_offset;
        if actual_bt_bytes != expected_bt_bytes {
            return Err(StoreError::Shard(ShardError::Corrupt(format!(
                "block_table byte length mismatch: expected {expected_bt_bytes}, got {actual_bt_bytes}"
            ))));
        }

        // Read and CRC32C-verify BlockTable.
        let bt_len_usize = usize::try_from(actual_bt_bytes)
            .map_err(|_| StoreError::Shard(ShardError::Corrupt("block_table too large".into())))?;
        let mut bt_bytes = vec![0u8; bt_len_usize];
        if !bt_bytes.is_empty() {
            io.read_exact_at(header.block_table_offset, &mut bt_bytes)
                .map_err(ShardError::Io)?;
        }
        let bt_crc = crc32c(0, &bt_bytes);
        if bt_crc != header.block_table_crc32c {
            return Err(StoreError::Shard(ShardError::ChecksumMismatch {
                block_idx: usize::MAX - 1,
                expected: header.block_table_crc32c,
                actual: bt_crc,
            }));
        }

        // Parse BlockTable with strict monotonic non-overlapping bounds validation.
        let mut blocks = Vec::with_capacity(header.block_count as usize);
        let mut token_blocks = Vec::new();
        let mut loss_mask_blocks = Vec::new();
        let mut prev_end: u64 = V2_HEADER_SIZE as u64;
        let mut total_block_tokens: u64 = 0;
        let mut total_loss_mask_bytes: u64 = 0;

        for idx in 0..(header.block_count as usize) {
            let start = idx * V2_BLOCK_ENTRY_SIZE;
            let raw_entry: &[u8; V2_BLOCK_ENTRY_SIZE] = bt_bytes[start..start + V2_BLOCK_ENTRY_SIZE]
                .try_into()
                .unwrap();
            let entry = V2BlockEntry::from_bytes(raw_entry)?;

            if entry.offset < prev_end {
                return Err(StoreError::Shard(ShardError::Corrupt(format!(
                    "v2 block {idx} offset {} overlaps or precedes previous block end {prev_end}",
                    entry.offset
                ))));
            }
            let end = entry
                .offset
                .checked_add(entry.compressed_len as u64)
                .ok_or_else(|| {
                    StoreError::Shard(ShardError::Corrupt(format!(
                        "v2 block {idx} offset+compressed_len overflow"
                    )))
                })?;
            if end > header.doc_table_offset {
                return Err(StoreError::Shard(ShardError::Corrupt(format!(
                    "v2 block {idx} end {end} exceeds doc_table_offset {}",
                    header.doc_table_offset
                ))));
            }
            if entry.raw_len > MAX_V2_BLOCK_RAW_BYTES {
                return Err(StoreError::Shard(ShardError::Corrupt(format!(
                    "v2 block {idx} raw_len {} exceeds MAX_V2_BLOCK_RAW_BYTES",
                    entry.raw_len
                ))));
            }
            if !entry.is_zstd() && entry.compressed_len != entry.raw_len {
                return Err(StoreError::Shard(ShardError::Corrupt(format!(
                    "uncompressed v2 block {idx} compressed_len {} != raw_len {}",
                    entry.compressed_len, entry.raw_len
                ))));
            }

            match entry.column {
                ColumnKind::TokensU32 => {
                    let expected_raw = (entry.item_count as u64).checked_mul(4).ok_or_else(|| {
                        StoreError::Shard(ShardError::Corrupt("token block raw_len overflow".into()))
                    })?;
                    if entry.raw_len as u64 != expected_raw {
                        return Err(StoreError::Shard(ShardError::Corrupt(format!(
                            "TokensU32 block {idx} raw_len {} != item_count*4 ({expected_raw})",
                            entry.raw_len
                        ))));
                    }
                    token_blocks.push((idx, total_block_tokens, entry.item_count));
                    total_block_tokens = total_block_tokens
                        .checked_add(entry.item_count as u64)
                        .ok_or_else(|| {
                            StoreError::Shard(ShardError::Corrupt("total_block_tokens overflow".into()))
                        })?;
                }
                ColumnKind::SftLossMaskBits => {
                    if entry.raw_len != entry.item_count {
                        return Err(StoreError::Shard(ShardError::Corrupt(format!(
                            "SftLossMaskBits block {idx} raw_len {} != item_count {}",
                            entry.raw_len, entry.item_count
                        ))));
                    }
                    loss_mask_blocks.push((idx, total_loss_mask_bytes, entry.raw_len));
                    total_loss_mask_bytes = total_loss_mask_bytes
                        .checked_add(entry.raw_len as u64)
                        .ok_or_else(|| {
                            StoreError::Shard(ShardError::Corrupt("total_loss_mask_bytes overflow".into()))
                        })?;
                }
                ColumnKind::DpoGroupMeta | ColumnKind::MultimodalBlob { .. } => {}
            }

            prev_end = end;
            blocks.push(entry);
        }

        if total_block_tokens != header.token_count {
            return Err(StoreError::Shard(ShardError::Corrupt(format!(
                "v2 token blocks sum ({total_block_tokens}) != header.token_count ({})",
                header.token_count
            ))));
        }

        // Read and CRC32C-verify DocTable.
        let dt_len_u64 = header.block_table_offset - header.doc_table_offset;
        let min_dt_len = header
            .doc_count
            .checked_mul(V2_DOC_RECORD_SIZE as u64)
            .and_then(|v| v.checked_add(4))
            .ok_or_else(|| StoreError::Shard(ShardError::Corrupt("doc_table size overflow".into())))?;
        if dt_len_u64 < min_dt_len {
            return Err(StoreError::Shard(ShardError::Corrupt(format!(
                "doc_table length {dt_len_u64} smaller than required {min_dt_len}"
            ))));
        }
        let dt_len_usize = usize::try_from(dt_len_u64)
            .map_err(|_| StoreError::Shard(ShardError::Corrupt("doc_table too large".into())))?;
        let mut dt_bytes = vec![0u8; dt_len_usize];
        io.read_exact_at(header.doc_table_offset, &mut dt_bytes)
            .map_err(ShardError::Io)?;
        let dt_crc = crc32c(0, &dt_bytes);
        if dt_crc != header.doc_table_crc32c {
            return Err(StoreError::Shard(ShardError::ChecksumMismatch {
                block_idx: usize::MAX - 2,
                expected: header.doc_table_crc32c,
                actual: dt_crc,
            }));
        }

        let doc_count_usize = usize::try_from(header.doc_count)
            .map_err(|_| StoreError::Shard(ShardError::Corrupt("doc_count overflows usize".into())))?;
        let records_byte_len = doc_count_usize * V2_DOC_RECORD_SIZE;
        let media_ref_count = u32::from_le_bytes(
            dt_bytes[records_byte_len..records_byte_len + 4]
                .try_into()
                .unwrap(),
        ) as usize;
        let expected_dt_len = records_byte_len
            .checked_add(4)
            .and_then(|v| v.checked_add(media_ref_count.checked_mul(V2_MEDIA_REF_SIZE)?))
            .ok_or_else(|| StoreError::Shard(ShardError::Corrupt("doc_table exact size overflow".into())))?;
        if expected_dt_len != dt_bytes.len() {
            return Err(StoreError::Shard(ShardError::Corrupt(format!(
                "doc_table length {} != expected {expected_dt_len}",
                dt_bytes.len()
            ))));
        }

        let mut doc_records = Vec::with_capacity(doc_count_usize);
        for i in 0..doc_count_usize {
            let off = i * V2_DOC_RECORD_SIZE;
            let raw_rec: &[u8; V2_DOC_RECORD_SIZE] =
                dt_bytes[off..off + V2_DOC_RECORD_SIZE].try_into().unwrap();
            let rec = V2DocRecord::from_bytes(raw_rec)?;

            let tok_end = rec
                .token_start
                .checked_add(rec.token_len as u64)
                .ok_or_else(|| StoreError::Shard(ShardError::Corrupt("doc token span overflow".into())))?;
            if tok_end > header.token_count {
                return Err(StoreError::Shard(ShardError::Corrupt(format!(
                    "doc {i} token span [{}, {tok_end}) exceeds token_count {}",
                    rec.token_start, header.token_count
                ))));
            }
            if (rec.flags & DOC_FLAG_HAS_LOSS_MASK) != 0 {
                let lm_end = rec
                    .loss_mask_offset
                    .checked_add(rec.loss_mask_len as u64)
                    .ok_or_else(|| {
                        StoreError::Shard(ShardError::Corrupt("doc loss_mask span overflow".into()))
                    })?;
                if lm_end > total_loss_mask_bytes {
                    return Err(StoreError::Shard(ShardError::Corrupt(format!(
                        "doc {i} loss_mask span [{}, {lm_end}) exceeds {total_loss_mask_bytes}",
                        rec.loss_mask_offset
                    ))));
                }
            }
            let m_end = (rec.media_start as usize)
                .checked_add(rec.media_count as usize)
                .ok_or_else(|| StoreError::Shard(ShardError::Corrupt("doc media span overflow".into())))?;
            if m_end > media_ref_count {
                return Err(StoreError::Shard(ShardError::Corrupt(format!(
                    "doc {i} media span [{}, {m_end}) exceeds media_ref_count {media_ref_count}",
                    rec.media_start
                ))));
            }
            doc_records.push(rec);
        }

        let mut media_refs = Vec::with_capacity(media_ref_count);
        let media_base = records_byte_len + 4;
        for i in 0..media_ref_count {
            let off = media_base + i * V2_MEDIA_REF_SIZE;
            let raw_m: &[u8; V2_MEDIA_REF_SIZE] =
                dt_bytes[off..off + V2_MEDIA_REF_SIZE].try_into().unwrap();
            let mref = V2MediaRef::from_bytes(raw_m)?;
            let blk = blocks.get(mref.block_idx as usize).ok_or_else(|| {
                StoreError::Shard(ShardError::Corrupt(format!(
                    "media_ref {i} block_idx {} out of bounds",
                    mref.block_idx
                )))
            })?;
            match blk.column {
                ColumnKind::MultimodalBlob { mime_tag } if mime_tag == mref.mime_tag => {}
                other => {
                    return Err(StoreError::Shard(ShardError::Corrupt(format!(
                        "media_ref {i} mime_tag {} mismatches block column {other:?}",
                        mref.mime_tag
                    ))));
                }
            }
            let blob_end = mref
                .offset_in_block
                .checked_add(mref.len)
                .ok_or_else(|| StoreError::Shard(ShardError::Corrupt("media_ref span overflow".into())))?;
            if blob_end > blk.raw_len {
                return Err(StoreError::Shard(ShardError::Corrupt(format!(
                    "media_ref {i} span [{}, {blob_end}) exceeds block raw_len {}",
                    mref.offset_in_block, blk.raw_len
                ))));
            }
            media_refs.push(mref);
        }

        record_event(
            "store_v2",
            "open_shard",
            format!(
                "docs={} tokens={} blocks={}",
                header.doc_count, header.token_count, header.block_count
            ),
            true,
        );

        Ok(Self {
            io,
            header,
            blocks,
            doc_records,
            media_refs,
            token_blocks,
            loss_mask_blocks,
        })
    }

    pub fn header(&self) -> &V2ShardHeader {
        &self.header
    }

    pub fn doc_count(&self) -> u64 {
        self.header.doc_count
    }

    pub fn block_count(&self) -> usize {
        self.blocks.len()
    }

    pub fn merkle_root(&self) -> [u8; 32] {
        self.header.merkle_root
    }

    pub fn blocks(&self) -> &[V2BlockEntry] {
        &self.blocks
    }

    /// O(1) metadata-only token length lookup without touching block payloads.
    pub fn doc_len(&self, doc_index: u64) -> Result<u32, StoreError> {
        let rec = self.doc_record(doc_index)?;
        Ok(rec.token_len)
    }

    fn doc_record(&self, doc_index: u64) -> Result<&V2DocRecord, StoreError> {
        let idx = usize::try_from(doc_index).map_err(|_| {
            StoreError::Shard(ShardError::DocOutOfBounds {
                doc_id: doc_index,
                doc_count: self.header.doc_count,
            })
        })?;
        self.doc_records.get(idx).ok_or_else(|| {
            StoreError::Shard(ShardError::DocOutOfBounds {
                doc_id: doc_index,
                doc_count: self.header.doc_count,
            })
        })
    }

    fn read_block_compressed(&self, block_idx: usize) -> Result<Vec<u8>, StoreError> {
        let entry = self.blocks.get(block_idx).ok_or(ShardError::BlockOutOfBounds {
            block_idx,
            block_count: self.blocks.len(),
        })?;
        let mut buf = vec![0u8; entry.compressed_len as usize];
        if !buf.is_empty() {
            self.io
                .read_exact_at(entry.offset, &mut buf)
                .map_err(ShardError::Io)?;
        }
        let actual_crc = crc32c(0, &buf);
        if actual_crc != entry.crc32c {
            return Err(StoreError::Shard(ShardError::ChecksumMismatch {
                block_idx,
                expected: entry.crc32c,
                actual: actual_crc,
            }));
        }
        Ok(buf)
    }

    /// Reads, CRC32C-verifies, and decompresses block `block_idx`.
    pub fn read_block_raw(&self, block_idx: usize) -> Result<Vec<u8>, StoreError> {
        let entry = self.blocks.get(block_idx).ok_or(ShardError::BlockOutOfBounds {
            block_idx,
            block_count: self.blocks.len(),
        })?;
        let payload = self.read_block_compressed(block_idx)?;
        let raw = if entry.is_zstd() {
            zstd::bulk::decompress(&payload, entry.raw_len as usize)
                .map_err(|e| StoreError::Shard(ShardError::Codec(e.to_string())))?
        } else {
            payload
        };
        if raw.len() != entry.raw_len as usize {
            return Err(StoreError::Shard(ShardError::Corrupt(format!(
                "v2 block {block_idx} decompressed length {} != expected {}",
                raw.len(),
                entry.raw_len
            ))));
        }
        Ok(raw)
    }

    /// Verifies every block's CRC32C and the full binary BLAKE3 Merkle tree root against the header.
    pub fn verify_integrity(&self) -> Result<(), StoreError> {
        let mut leaves = Vec::with_capacity(self.blocks.len());
        for (idx, entry) in self.blocks.iter().enumerate() {
            let compressed = self.read_block_compressed(idx)?;
            leaves.push(block_leaf_hash(entry, &compressed));
        }
        let root = merkle_root_from_leaves(&leaves);
        if root != self.header.merkle_root {
            record_event("store_v2", "verify_integrity", "merkle root mismatch", false);
            return Err(StoreError::Shard(ShardError::MerkleMismatch));
        }
        record_event(
            "store_v2",
            "verify_integrity",
            format!("verified {} blocks", self.blocks.len()),
            true,
        );
        Ok(())
    }

    /// Reads a complete `V2Document` at `doc_index`, touching only the blocks needed for that document.
    pub fn read_doc(&self, doc_index: u64) -> Result<V2Document, StoreError> {
        let rec = *self.doc_record(doc_index)?;

        // 1. Reconstruct token slice from overlapping `TokensU32` blocks.
        let mut tokens = Vec::with_capacity(rec.token_len as usize);
        if rec.token_len > 0 {
            let want_start = rec.token_start;
            let want_end = rec.token_start + rec.token_len as u64;
            let mut pos = self
                .token_blocks
                .partition_point(|&(_, b_start, b_len)| b_start + b_len as u64 <= want_start);
            while pos < self.token_blocks.len() {
                let (blk_idx, b_start, b_len) = self.token_blocks[pos];
                if b_start >= want_end {
                    break;
                }
                let raw = self.read_block_raw(blk_idx)?;
                let b_end = b_start + b_len as u64;
                let lo = want_start.max(b_start) - b_start;
                let hi = want_end.min(b_end) - b_start;
                for t_i in lo..hi {
                    let byte_off = (t_i as usize) * 4;
                    let tok = u32::from_le_bytes(raw[byte_off..byte_off + 4].try_into().unwrap());
                    tokens.push(tok);
                }
                pos += 1;
            }
            check_invariant(
                "store_v2",
                tokens.len() == rec.token_len as usize,
                "reconstructed v2 doc token length mismatch",
            )
            .map_err(StoreError::IntegrityMismatch)?;
        }

        // 2. Reconstruct optional SFT loss-mask bitmap.
        let loss_mask_bits = if (rec.flags & DOC_FLAG_HAS_LOSS_MASK) != 0 {
            let mut mask = Vec::with_capacity(rec.loss_mask_len as usize);
            if rec.loss_mask_len > 0 {
                let want_start = rec.loss_mask_offset;
                let want_end = rec.loss_mask_offset + rec.loss_mask_len as u64;
                let mut pos = self
                    .loss_mask_blocks
                    .partition_point(|&(_, b_start, b_len)| b_start + b_len as u64 <= want_start);
                while pos < self.loss_mask_blocks.len() {
                    let (blk_idx, b_start, b_len) = self.loss_mask_blocks[pos];
                    if b_start >= want_end {
                        break;
                    }
                    let raw = self.read_block_raw(blk_idx)?;
                    let b_end = b_start + b_len as u64;
                    let lo = (want_start.max(b_start) - b_start) as usize;
                    let hi = (want_end.min(b_end) - b_start) as usize;
                    mask.extend_from_slice(&raw[lo..hi]);
                    pos += 1;
                }
            }
            Some(mask)
        } else {
            None
        };

        // 3. Reconstruct multimodal blobs (caching decompressed blocks within this doc read).
        let mut media_blobs = Vec::with_capacity(rec.media_count as usize);
        if rec.media_count > 0 {
            let mut block_cache: HashMap<u32, Vec<u8>> = HashMap::new();
            let start = rec.media_start as usize;
            let end = start + rec.media_count as usize;
            for mref in &self.media_refs[start..end] {
                let raw = match block_cache.get(&mref.block_idx) {
                    Some(b) => b,
                    None => {
                        let decoded = self.read_block_raw(mref.block_idx as usize)?;
                        block_cache.insert(mref.block_idx, decoded);
                        &block_cache[&mref.block_idx]
                    }
                };
                let lo = mref.offset_in_block as usize;
                let hi = lo + mref.len as usize;
                media_blobs.push((mref.mime_tag, raw[lo..hi].to_vec()));
            }
        }

        let group_id = if (rec.flags & DOC_FLAG_HAS_GROUP_ID) != 0 {
            Some(rec.group_id)
        } else {
            None
        };

        Ok(V2Document {
            doc_id: rec.doc_id,
            tokens,
            loss_mask_bits,
            group_id,
            group_role: rec.group_role,
            media_blobs,
            domain_id: rec.domain_id,
            quality_score: rec.quality_score,
        })
    }
}

/// Compact O(log N) rank/select active-document index backed by `roaring::RoaringTreemap`.
///
/// Eliminates the `8 * N`-byte `Vec<u64>` dense active-ID lookup table on 1B-document views:
/// only the excluded/quarantined document IDs are stored in a compressed `RoaringTreemap`,
/// while `select_active(dense_idx)` maps any dense active index `[0, active_count)` to its
/// global document ID in `O(log(excluded.len()))` using `RoaringTreemap::rank`.
#[derive(Debug, Clone)]
pub struct RoaringRankSelectIndex {
    total_raw_docs: u64,
    excluded: RoaringTreemap,
}

impl RoaringRankSelectIndex {
    /// Builds an index over `[0, total_raw_docs)` excluding all IDs in `excluded`.
    /// Any excluded IDs `>= total_raw_docs` are ignored defensively.
    pub fn from_excluded(total_raw_docs: u64, excluded: RoaringTreemap) -> Self {
        let clamped: RoaringTreemap = if excluded.max().is_some_and(|m| m >= total_raw_docs) {
            excluded
                .into_iter()
                .filter(|&id| id < total_raw_docs)
                .collect()
        } else {
            excluded
        };
        Self {
            total_raw_docs,
            excluded: clamped,
        }
    }

    /// Builds an index from serialized `RoaringTreemap` excluded-bitmap bytes.
    pub fn from_excluded_bytes(total_raw_docs: u64, bytes: &[u8]) -> Result<Self, StoreError> {
        let excluded = if bytes.is_empty() {
            RoaringTreemap::new()
        } else {
            RoaringTreemap::deserialize_from(bytes)?
        };
        Ok(Self::from_excluded(total_raw_docs, excluded))
    }

    /// Builds an index with zero excluded documents (`[0, total_raw_docs)` all active).
    pub fn full(total_raw_docs: u64) -> Self {
        Self {
            total_raw_docs,
            excluded: RoaringTreemap::new(),
        }
    }

    #[inline]
    pub fn total_raw_docs(&self) -> u64 {
        self.total_raw_docs
    }

    #[inline]
    pub fn excluded_count(&self) -> u64 {
        self.excluded.len()
    }

    #[inline]
    pub fn active_count(&self) -> u64 {
        self.total_raw_docs.saturating_sub(self.excluded.len())
    }

    #[inline]
    pub fn is_active(&self, global_id: u64) -> bool {
        global_id < self.total_raw_docs && !self.excluded.contains(global_id)
    }

    /// Excludes `global_id` if `< total_raw_docs`. Returns `true` if newly excluded.
    pub fn exclude(&mut self, global_id: u64) -> bool {
        if global_id >= self.total_raw_docs {
            return false;
        }
        self.excluded.insert(global_id)
    }

    /// Re-includes a previously excluded `global_id`. Returns `true` if it was excluded.
    pub fn include(&mut self, global_id: u64) -> bool {
        self.excluded.remove(global_id)
    }

    pub fn excluded_treemap(&self) -> &RoaringTreemap {
        &self.excluded
    }

    pub fn serialize_excluded(&self) -> Result<Vec<u8>, StoreError> {
        let mut out = Vec::new();
        self.excluded.serialize_into(&mut out)?;
        Ok(out)
    }

    /// Returns the number of active documents with ID `<= global_id` in `O(1)` per 32-bit chunk.
    pub fn rank_active(&self, global_id: u64) -> u64 {
        if self.total_raw_docs == 0 {
            return 0;
        }
        let g = global_id.min(self.total_raw_docs - 1);
        let excl = self.excluded.rank(g);
        (g + 1) - excl
    }

    /// Returns the 0-based dense active index of `global_id`, or `None` if excluded / out of range.
    pub fn dense_index_of(&self, global_id: u64) -> Option<u64> {
        if !self.is_active(global_id) {
            return None;
        }
        let excl_before = if global_id == 0 {
            0
        } else {
            self.excluded.rank(global_id - 1)
        };
        Some(global_id - excl_before)
    }

    /// Maps dense active index `dense_idx in [0, active_count())` to its global document ID
    /// in `O(log(excluded.len()))` without allocating any `Vec<u64>`.
    pub fn select_active(&self, dense_idx: u64) -> Option<u64> {
        let active = self.active_count();
        if dense_idx >= active {
            return None;
        }
        if self.excluded.is_empty() {
            return Some(dense_idx);
        }

        let mut lo = dense_idx;
        let mut hi = dense_idx
            .saturating_add(self.excluded.len())
            .min(self.total_raw_docs - 1);

        while lo < hi {
            let mid = lo + (hi - lo) / 2;
            let excl_le = self.excluded.rank(mid);
            // Active count in [0..=mid] is `(mid + 1) - excl_le`.
            // Compare `(mid + 1) - excl_le >= dense_idx + 1` without `+ 1` overflow:
            // equivalent to `mid.checked_sub(excl_le) >= Some(dense_idx)`.
            let enough = mid.checked_sub(excl_le).is_some_and(|v| v >= dense_idx);
            if enough {
                hi = mid;
            } else {
                lo = mid + 1;
            }
        }
        Some(lo)
    }

    /// Delegates to `RoaringTreemap::rank` on the excluded set.
    #[inline]
    pub fn rank_excluded(&self, value: u64) -> u64 {
        self.excluded.rank(value)
    }

    /// Delegates to `RoaringTreemap::select` on the excluded set.
    #[inline]
    pub fn select_excluded(&self, n: u64) -> Option<u64> {
        self.excluded.select(n)
    }
}

/// Configuration for `ShardRefGc`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GcConfig {
    /// When `true`, scans and reports unreferenced shards without deleting any files.
    pub dry_run: bool,
    /// When `false` (default), fails closed if any view manifest under `views/` is corrupt,
    /// preventing accidental deletion of shards referenced by unreadable manifests.
    pub allow_corrupt_views: bool,
}

impl Default for GcConfig {
    fn default() -> Self {
        Self {
            dry_run: false,
            allow_corrupt_views: false,
        }
    }
}

impl GcConfig {
    pub fn validate(&self) -> Result<(), StoreError> {
        Ok(())
    }
}

/// Summary report returned by `ShardRefGc::collect`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GcReport {
    pub live_views: usize,
    pub live_shards: usize,
    pub removed_shards: Vec<String>,
    pub reclaimed_bytes: u64,
    pub dry_run: bool,
}

/// Refcounted shard garbage collector scanning live view manifests under `<root>/views/`
/// and safely removing unreferenced `.epfk` / `.epfk2` shards under `<root>/shards/`.
#[derive(Debug, Clone)]
pub struct ShardRefGc {
    store_root: PathBuf,
}

impl ShardRefGc {
    pub fn new(store_root: impl Into<PathBuf>) -> Self {
        Self {
            store_root: store_root.into(),
        }
    }

    pub fn store_root(&self) -> &Path {
        &self.store_root
    }

    /// Scans all `.cbor` view manifests under `<root>/views/` and returns `(live_view_count, refcounts)`.
    pub fn scan_refcounts(
        &self,
        allow_corrupt_views: bool,
    ) -> Result<(usize, HashMap<String, usize>), StoreError> {
        let views_dir = self.store_root.join("views");
        if !views_dir.exists() {
            return Ok((0, HashMap::new()));
        }

        let mut live_views = 0usize;
        let mut refcounts: HashMap<String, usize> = HashMap::new();

        for entry_res in fs::read_dir(&views_dir)? {
            let entry = entry_res?;
            let path = entry.path();
            if !path.is_file() {
                continue;
            }
            if path.extension().and_then(|e| e.to_str()) != Some("cbor") {
                continue;
            }
            let bytes = match fs::read(&path) {
                Ok(b) => b,
                Err(e) if allow_corrupt_views => {
                    record_event(
                        "store_v2",
                        "gc_skip_unreadable_view",
                        format!("path={} err={e}", path.display()),
                        false,
                    );
                    continue;
                }
                Err(e) => return Err(StoreError::Io(e)),
            };

            let mut cursor = Cursor::new(&bytes[..]);
            let manifest: ViewManifest = match ciborium::from_reader(&mut cursor) {
                Ok(m) if cursor.position() as usize == bytes.len() => m,
                Ok(_) => {
                    if allow_corrupt_views {
                        continue;
                    }
                    return Err(StoreError::Cbor(format!(
                        "trailing bytes in view manifest '{}'",
                        path.display()
                    )));
                }
                Err(e) => {
                    if allow_corrupt_views {
                        record_event(
                            "store_v2",
                            "gc_skip_corrupt_view",
                            format!("path={} err={e}", path.display()),
                            false,
                        );
                        continue;
                    }
                    return Err(StoreError::Cbor(format!(
                        "failed decoding view manifest '{}': {e}",
                        path.display()
                    )));
                }
            };

            if manifest.compute_hash() != manifest.view_hash {
                if allow_corrupt_views {
                    record_event(
                        "store_v2",
                        "gc_skip_tampered_view",
                        format!("path={}", path.display()),
                        false,
                    );
                    continue;
                }
                return Err(StoreError::IntegrityMismatch(format!(
                    "view manifest '{}' failed view_hash verification during GC",
                    path.display()
                )));
            }

            live_views += 1;
            let mut seen_in_view: HashSet<String> = HashSet::with_capacity(manifest.shards.len());
            for sref in &manifest.shards {
                validate_shard_id(&sref.shard_id)?;
                if seen_in_view.insert(sref.shard_id.clone()) {
                    *refcounts.entry(sref.shard_id.clone()).or_insert(0) += 1;
                }
            }
        }

        Ok((live_views, refcounts))
    }

    /// Runs a serialized GC sweep under `<root>/.gc.lock`, removing unreferenced `.epfk`/`.epfk2`
    /// shard files from `<root>/shards/`.
    pub fn collect(&self, cfg: &GcConfig) -> Result<GcReport, StoreError> {
        cfg.validate()?;
        fs::create_dir_all(&self.store_root)?;
        let lock_path = self.store_root.join(".gc.lock");
        let _lock = FileLock::acquire_exclusive(&lock_path)?;

        let (live_views, refcounts) = self.scan_refcounts(cfg.allow_corrupt_views)?;
        let shards_dir = self.store_root.join("shards");
        let mut removed_shards = Vec::new();
        let mut reclaimed_bytes = 0u64;

        if shards_dir.is_dir() {
            let mut candidates: Vec<(String, PathBuf, u64)> = Vec::new();
            for entry_res in fs::read_dir(&shards_dir)? {
                let entry = entry_res?;
                let path = entry.path();
                if !path.is_file() {
                    continue;
                }
                let ext = match path.extension().and_then(|e| e.to_str()) {
                    Some(e @ ("epfk" | "epfk2")) => e,
                    _ => continue,
                };
                let stem = match path.file_stem().and_then(|s| s.to_str()) {
                    Some(s) => s.to_string(),
                    None => continue,
                };
                if refcounts.get(&stem).copied().unwrap_or(0) == 0 {
                    let size = entry.metadata()?.len();
                    candidates.push((format!("{stem}.{ext}"), path, size));
                }
            }
            candidates.sort_by(|a, b| a.0.cmp(&b.0));

            if !candidates.is_empty() && !cfg.dry_run {
                check_failpoint("store_v2.gc.before_delete").map_err(|msg| {
                    StoreError::Io(std::io::Error::new(std::io::ErrorKind::Other, msg))
                })?;
            }

            for (name, path, size) in candidates {
                if !cfg.dry_run {
                    fs::remove_file(&path)?;
                }
                reclaimed_bytes = reclaimed_bytes.saturating_add(size);
                removed_shards.push(name);
            }
        }

        let report = GcReport {
            live_views,
            live_shards: refcounts.len(),
            removed_shards,
            reclaimed_bytes,
            dry_run: cfg.dry_run,
        };

        record_event(
            "store_v2",
            "gc_collect",
            format!(
                "views={} live_shards={} removed={} reclaimed_bytes={} dry_run={}",
                report.live_views,
                report.live_shards,
                report.removed_shards.len(),
                report.reclaimed_bytes,
                report.dry_run
            ),
            true,
        );

        Ok(report)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::store::ShardRef;
    use epochfork_core::debug::{clear_failpoint, register_failpoint, FailpointAction};
    use std::sync::atomic::{AtomicU64, Ordering};

    fn unique_temp_dir(tag: &str) -> PathBuf {
        static CTR: AtomicU64 = AtomicU64::new(0);
        let n = CTR.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!(
            "epochfork_store_v2_{tag}_{}_{n}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        dir
    }

    fn sample_v2_docs() -> Vec<V2Document> {
        vec![
            V2Document {
                doc_id: 100,
                tokens: (1..=300u32).collect(),
                loss_mask_bits: Some(vec![0xFF; 38]),
                group_id: Some(777),
                group_role: 1,
                media_blobs: vec![(1, b"fake-png-bytes-doc0".to_vec()), (2, b"audio0".to_vec())],
                domain_id: 3,
                quality_score: 0.92,
            },
            V2Document {
                doc_id: 101,
                tokens: (500..=1100u32).collect(),
                loss_mask_bits: None,
                group_id: Some(777),
                group_role: 2,
                media_blobs: vec![(1, b"fake-png-bytes-doc1".to_vec())],
                domain_id: 3,
                quality_score: 0.85,
            },
            V2Document {
                doc_id: 102,
                tokens: vec![42, 43, 44],
                loss_mask_bits: Some(vec![0b0000_0101]),
                group_id: None,
                group_role: 0,
                media_blobs: Vec::new(),
                domain_id: 9,
                quality_score: 0.50,
            },
        ]
    }

    #[test]
    fn v2_shard_write_read_verify_and_bitflip_fail_closed() {
        let dir = unique_temp_dir("roundtrip");
        let path = dir.join("shard.epfk2");
        let docs = sample_v2_docs();
        let tok_hash = *blake3::hash(b"llama3-tokenizer").as_bytes();

        let cfg = V2WriteConfig {
            block_tokens: 128, // force multi-block token reads
            compress_zstd: true,
            zstd_level: 3,
            tokenizer_hash: tok_hash,
        };
        let hdr = write_v2_shard_with_config(&path, &docs, &cfg).unwrap();
        assert_eq!(hdr.doc_count, 3);
        assert_eq!(hdr.tokenizer_hash, tok_hash);

        let reader = V2ShardReader::open(&path).unwrap();
        assert_eq!(reader.doc_count(), 3);
        assert_eq!(reader.merkle_root(), hdr.merkle_root);
        reader.verify_integrity().unwrap();

        for (i, expected) in docs.iter().enumerate() {
            assert_eq!(reader.doc_len(i as u64).unwrap(), expected.tokens.len() as u32);
            let got = reader.read_doc(i as u64).unwrap();
            assert_eq!(&got, expected);
        }

        // Flip 1 bit in block 0 payload via InMemoryShardIo -> CRC32C MUST fail closed!
        let mut raw = fs::read(&path).unwrap();
        let blk0_off = reader.blocks()[0].offset as usize;
        raw[blk0_off] ^= 0x01;
        let bad_reader = V2ShardReader::from_io(Arc::new(InMemoryShardIo::new(raw))).unwrap();
        assert!(matches!(
            bad_reader.read_doc(0),
            Err(StoreError::Shard(ShardError::ChecksumMismatch { .. }))
        ));
        assert!(matches!(
            bad_reader.verify_integrity(),
            Err(StoreError::Shard(ShardError::ChecksumMismatch { .. }))
        ));

        // Flip 1 bit in header -> header CRC32C MUST reject on open!
        let mut bad_hdr = fs::read(&path).unwrap();
        bad_hdr[20] ^= 0x80;
        assert!(matches!(
            V2ShardReader::from_io(Arc::new(InMemoryShardIo::new(bad_hdr))),
            Err(StoreError::Shard(ShardError::ChecksumMismatch { .. }))
        ));

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn v2_shard_empty_and_write_v2_shard_api_with_failpoint() {
        let dir = unique_temp_dir("empty_fp");
        let empty_path = dir.join("empty.epfk2");
        let tok_hash = [0xABu8; 32];
        let hdr = write_v2_shard(&empty_path, &[], tok_hash, 1).unwrap();
        assert_eq!(hdr.doc_count, 0);
        assert_eq!(hdr.block_count, 0);
        assert_eq!(hdr.merkle_root, merkle_root_from_leaves(&[]));

        let reader = V2ShardReader::open(&empty_path).unwrap();
        reader.verify_integrity().unwrap();
        assert!(matches!(
            reader.read_doc(0),
            Err(StoreError::Shard(ShardError::DocOutOfBounds { .. }))
        ));

        // Verify failpoint `"store_v2.write_shard.before_rename"` aborts before creating target file.
        let fp_name = "store_v2.write_shard.before_rename";
        let fp_path = dir.join("should_not_exist.epfk2");
        register_failpoint(fp_name, FailpointAction::Error("simulated crash".into()));
        let res = write_v2_shard(&fp_path, &sample_v2_docs(), tok_hash, 3);
        clear_failpoint(fp_name);
        assert!(res.is_err());
        assert!(!fp_path.exists());

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn v2_rejects_overlapping_block_table_entries() {
        let docs = sample_v2_docs();
        let cfg = V2WriteConfig {
            block_tokens: 128,
            compress_zstd: false,
            zstd_level: 1,
            tokenizer_hash: [1u8; 32],
        };
        let (mut bytes, mut hdr) = serialize_v2_shard_bytes(&docs, &cfg).unwrap();
        assert!(hdr.block_count >= 2);

        // Corrupt block 1's offset to equal block 0's offset (overlapping!), then recompute CRCs
        // to prove structural overlap detection fires independently of CRC32C.
        let bt_off = hdr.block_table_offset as usize;
        let blk0_offset_bytes: [u8; 8] = bytes[bt_off + 8..bt_off + 16].try_into().unwrap();
        bytes[bt_off + V2_BLOCK_ENTRY_SIZE + 8..bt_off + V2_BLOCK_ENTRY_SIZE + 16]
            .copy_from_slice(&blk0_offset_bytes);
        hdr.block_table_crc32c = crc32c(0, &bytes[bt_off..]);
        let new_hdr = hdr.to_bytes();
        bytes[0..V2_HEADER_SIZE].copy_from_slice(&new_hdr);

        let err = V2ShardReader::from_io(Arc::new(InMemoryShardIo::new(bytes)))
            .err()
            .expect("expected overlap corruption error");
        assert!(
            matches!(err, StoreError::Shard(ShardError::Corrupt(ref s)) if s.contains("overlaps")),
            "got {err:?}"
        );
    }

    #[test]
    fn merkle_tree_proof_verification_for_odd_and_even_leaf_counts() {
        for n in [1usize, 2, 3, 4, 5, 7, 8, 13] {
            let leaves: Vec<[u8; 32]> = (0..n)
                .map(|i| *blake3::hash(&i.to_le_bytes()).as_bytes())
                .collect();
            let root = merkle_root_from_leaves(&leaves);
            for (idx, leaf) in leaves.iter().enumerate() {
                let proof = build_merkle_proof(&leaves, idx).unwrap();
                assert!(verify_merkle_proof(leaf, &proof, &root));
                let mut tampered = *leaf;
                tampered[0] ^= 0xFF;
                assert!(!verify_merkle_proof(&tampered, &proof, &root));
            }
        }
    }

    #[test]
    fn roaring_rank_select_exact_bijection_and_billion_doc_scale() {
        // Exhaustive check against reference Vec<u64> on a tricky exclusion pattern.
        let total = 2000u64;
        let mut excluded = RoaringTreemap::new();
        for id in [0u64, 1, 2, 5, 6, 7, 100, 101, 999, 1500, 1998, 1999] {
            excluded.insert(id);
        }
        for id in (200..400).step_by(3) {
            excluded.insert(id);
        }
        let idx = RoaringRankSelectIndex::from_excluded(total, excluded.clone());
        let expected_active: Vec<u64> = (0..total).filter(|g| !excluded.contains(*g)).collect();

        assert_eq!(idx.active_count(), expected_active.len() as u64);
        for (dense, &gid) in expected_active.iter().enumerate() {
            assert_eq!(idx.select_active(dense as u64), Some(gid));
            assert_eq!(idx.dense_index_of(gid), Some(dense as u64));
            assert_eq!(idx.rank_active(gid), dense as u64 + 1);
        }
        assert_eq!(idx.select_active(expected_active.len() as u64), None);
        assert_eq!(idx.dense_index_of(0), None);
        assert_eq!(idx.dense_index_of(1999), None);

        // 1-billion-document view with sparse quarantines: zero Vec<u64> allocation!
        let one_billion = 1_000_000_000u64;
        let mut big_excl = RoaringTreemap::new();
        big_excl.insert(0);
        big_excl.insert(500_000_000);
        big_excl.insert(500_000_001);
        big_excl.insert(999_999_999);
        let big = RoaringRankSelectIndex::from_excluded(one_billion, big_excl);
        assert_eq!(big.active_count(), one_billion - 4);
        assert_eq!(big.select_active(0), Some(1));
        assert_eq!(big.select_active(499_999_998), Some(499_999_999));
        assert_eq!(big.select_active(499_999_999), Some(500_000_002));
        assert_eq!(big.select_active(one_billion - 5), Some(999_999_998));
        assert_eq!(big.select_active(one_billion - 4), None);
    }

    #[test]
    fn shard_ref_gc_removes_only_unreferenced_shards_and_fails_closed_on_corrupt_view() {
        let dir = unique_temp_dir("gc");
        let shards_dir = dir.join("shards");
        let views_dir = dir.join("views");
        fs::create_dir_all(&shards_dir).unwrap();
        fs::create_dir_all(&views_dir).unwrap();

        let live_id = "0123456789abcdef0123456789abcdef";
        let dead_v1_id = "fedcba9876543210fedcba9876543210";
        let dead_v2_id = "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa";

        fs::write(shards_dir.join(format!("{live_id}.epfk")), b"live-data").unwrap();
        fs::write(shards_dir.join(format!("{dead_v1_id}.epfk")), b"orphan-v1").unwrap();
        fs::write(shards_dir.join(format!("{dead_v2_id}.epfk2")), b"orphan-v2-bytes").unwrap();
        // Non-shard file must be ignored by GC.
        fs::write(shards_dir.join("README.txt"), b"keep-me").unwrap();

        let mut manifest = ViewManifest {
            name: "main".to_string(),
            parent_hash: None,
            shards: vec![ShardRef {
                shard_id: live_id.to_string(),
                merkle_root: [0x11u8; 32],
                doc_count: 10,
                token_count: 100,
            }],
            excluded_bitmap_bytes: Vec::new(),
            total_raw_docs: 10,
            active_doc_count: 10,
            min_quality: f32::NEG_INFINITY,
            domain_weights: HashMap::new(),
            view_hash: [0u8; 32],
        };
        manifest.view_hash = manifest.compute_hash();
        let mut cbor = Vec::new();
        ciborium::into_writer(&manifest, &mut cbor).unwrap();
        fs::write(views_dir.join("main.cbor"), &cbor).unwrap();

        let gc = ShardRefGc::new(&dir);

        // Dry run reports both orphans without deleting anything.
        let dry = gc
            .collect(&GcConfig {
                dry_run: true,
                allow_corrupt_views: false,
            })
            .unwrap();
        assert_eq!(dry.live_views, 1);
        assert_eq!(dry.live_shards, 1);
        assert_eq!(dry.removed_shards.len(), 2);
        assert!(shards_dir.join(format!("{dead_v1_id}.epfk")).exists());
        assert!(shards_dir.join(format!("{dead_v2_id}.epfk2")).exists());

        // Real GC deletes orphans and preserves live shard + README.txt.
        let real = gc.collect(&GcConfig::default()).unwrap();
        assert_eq!(real.removed_shards.len(), 2);
        assert_eq!(real.reclaimed_bytes, (b"orphan-v1".len() + b"orphan-v2-bytes".len()) as u64);
        assert!(shards_dir.join(format!("{live_id}.epfk")).exists());
        assert!(!shards_dir.join(format!("{dead_v1_id}.epfk")).exists());
        assert!(!shards_dir.join(format!("{dead_v2_id}.epfk2")).exists());
        assert!(shards_dir.join("README.txt").exists());

        // Corrupt view manifest MUST fail closed by default (protecting live shards).
        fs::write(views_dir.join("corrupt.cbor"), b"\xff\xffnot-cbor").unwrap();
        assert!(gc.collect(&GcConfig::default()).is_err());
        assert!(shards_dir.join(format!("{live_id}.epfk")).exists());

        let _ = fs::remove_dir_all(&dir);
    }
}
