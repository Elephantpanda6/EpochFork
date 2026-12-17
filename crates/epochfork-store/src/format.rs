//! 64-byte aligned content-addressed `.epfk` shard binary format.
//!
//! Layout:
//!   [0..64)                    Header (64B)
//!   [64..index_offset)         64B-aligned compressed/raw token blocks (64K tokens/block default)
//!   [index_offset..bt_offset)  Columnar DocIndex (offsets, domains, quality, source_hashes)
//!   [bt_offset..eof-48)        BlockTable (`block_count * 24` bytes)
//!   [eof-48..eof)              Footer (48B: block_table_offset, magic, BLAKE3 Merkle root)

use crate::io::{open_shard_io, IoError, ShardIo};
use blake3::Hasher;
use epochfork_core::crc32c;
use std::io::{BufWriter, Write};
use std::path::{Path, PathBuf};
use thiserror::Error;

pub const SHARD_MAGIC: [u8; 8] = *b"EPFK0001";
pub const FOOTER_MAGIC: [u8; 8] = *b"EPFKEND1";
pub const FORMAT_VERSION: u32 = 1;
pub const HEADER_SIZE: usize = 64;
pub const FOOTER_SIZE: usize = 48;
pub const BLOCK_ENTRY_SIZE: usize = 24;
pub const DEFAULT_BLOCK_TOKENS: u32 = 65_536;
/// Safe upper bound on tokens per block (64M tokens => <= 256 MiB raw u32 payload, well below `u32::MAX / 4`).
pub const MAX_BLOCK_TOKENS: u32 = 64 * 1024 * 1024;

pub const FLAG_ZSTD: u32 = 1 << 0;
pub const FLAG_U16_TOKENS: u32 = 1 << 1;
const KNOWN_FLAGS: u32 = FLAG_ZSTD | FLAG_U16_TOKENS;

#[derive(Debug, Error)]
pub enum ShardError {
    #[error("shard I/O failure: {0}")]
    Io(#[from] IoError),
    #[error("std I/O failure: {0}")]
    StdIo(#[from] std::io::Error),
    #[error("corrupt shard header or magic")]
    InvalidHeader,
    #[error("corrupt shard footer or magic")]
    InvalidFooter,
    #[error("corrupt shard structure: {0}")]
    Corrupt(String),
    #[error("invalid shard configuration: {0}")]
    InvalidConfig(String),
    #[error("block {block_idx} CRC32C mismatch: expected {expected:#010x}, got {actual:#010x}")]
    ChecksumMismatch {
        block_idx: usize,
        expected: u32,
        actual: u32,
    },
    #[error("shard BLAKE3 Merkle root mismatch (tampered or truncated shard)")]
    MerkleMismatch,
    #[error("document index {doc_id} out of bounds (doc_count={doc_count})")]
    DocOutOfBounds { doc_id: u64, doc_count: u64 },
    #[error("block index {block_idx} out of bounds (block_count={block_count})")]
    BlockOutOfBounds { block_idx: usize, block_count: usize },
    #[error("zstd codec error: {0}")]
    Codec(String),
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ShardHeader {
    pub version: u32,
    pub flags: u32,
    pub block_tokens: u32,
    pub block_count: u32,
    pub doc_count: u64,
    pub token_count: u64,
    pub index_offset: u64,
    pub tokenizer_hash: [u8; 16],
}

impl ShardHeader {
    pub fn to_bytes(&self) -> [u8; HEADER_SIZE] {
        let mut b = [0u8; HEADER_SIZE];
        b[0..8].copy_from_slice(&SHARD_MAGIC);
        b[8..12].copy_from_slice(&self.version.to_le_bytes());
        b[12..16].copy_from_slice(&self.flags.to_le_bytes());
        b[16..20].copy_from_slice(&self.block_tokens.to_le_bytes());
        b[20..24].copy_from_slice(&self.block_count.to_le_bytes());
        b[24..32].copy_from_slice(&self.doc_count.to_le_bytes());
        b[32..40].copy_from_slice(&self.token_count.to_le_bytes());
        b[40..48].copy_from_slice(&self.index_offset.to_le_bytes());
        b[48..64].copy_from_slice(&self.tokenizer_hash);
        b
    }

    pub fn from_bytes(b: &[u8; HEADER_SIZE]) -> Result<Self, ShardError> {
        if b[0..8] != SHARD_MAGIC {
            return Err(ShardError::InvalidHeader);
        }
        let version = u32::from_le_bytes(b[8..12].try_into().unwrap());
        if version != FORMAT_VERSION {
            return Err(ShardError::InvalidHeader);
        }
        let flags = u32::from_le_bytes(b[12..16].try_into().unwrap());
        if (flags & !KNOWN_FLAGS) != 0 {
            return Err(ShardError::InvalidHeader);
        }
        let block_tokens = u32::from_le_bytes(b[16..20].try_into().unwrap());
        if block_tokens == 0 || block_tokens > MAX_BLOCK_TOKENS {
            return Err(ShardError::InvalidHeader);
        }
        Ok(Self {
            version,
            flags,
            block_tokens,
            block_count: u32::from_le_bytes(b[20..24].try_into().unwrap()),
            doc_count: u64::from_le_bytes(b[24..32].try_into().unwrap()),
            token_count: u64::from_le_bytes(b[32..40].try_into().unwrap()),
            index_offset: u64::from_le_bytes(b[40..48].try_into().unwrap()),
            tokenizer_hash: b[48..64].try_into().unwrap(),
        })
    }

    pub fn is_zstd(&self) -> bool {
        (self.flags & FLAG_ZSTD) != 0
    }

    pub fn is_u16_tokens(&self) -> bool {
        (self.flags & FLAG_U16_TOKENS) != 0
    }
}

#[derive(Debug, Clone, Copy)]
pub struct BlockEntry {
    pub offset: u64,
    pub compressed_len: u32,
    pub raw_len: u32,
    pub token_count: u32,
    pub crc32c: u32,
}

impl BlockEntry {
    fn to_bytes(self) -> [u8; BLOCK_ENTRY_SIZE] {
        let mut b = [0u8; BLOCK_ENTRY_SIZE];
        b[0..8].copy_from_slice(&self.offset.to_le_bytes());
        b[8..12].copy_from_slice(&self.compressed_len.to_le_bytes());
        b[12..16].copy_from_slice(&self.raw_len.to_le_bytes());
        b[16..20].copy_from_slice(&self.token_count.to_le_bytes());
        b[20..24].copy_from_slice(&self.crc32c.to_le_bytes());
        b
    }

    fn from_bytes(b: &[u8]) -> Self {
        Self {
            offset: u64::from_le_bytes(b[0..8].try_into().unwrap()),
            compressed_len: u32::from_le_bytes(b[8..12].try_into().unwrap()),
            raw_len: u32::from_le_bytes(b[12..16].try_into().unwrap()),
            token_count: u32::from_le_bytes(b[16..20].try_into().unwrap()),
            crc32c: u32::from_le_bytes(b[20..24].try_into().unwrap()),
        }
    }
}

#[derive(Debug, Clone)]
pub struct DocMeta {
    pub domain_id: u16,
    pub quality_score: f32,
    pub source_hash: u64,
}

#[derive(Debug, Clone)]
pub struct ShardWriteConfig {
    pub block_tokens: u32,
    pub compress_zstd: bool,
    pub zstd_level: i32,
    pub tokenizer_hash: [u8; 16],
}

impl Default for ShardWriteConfig {
    fn default() -> Self {
        Self {
            block_tokens: DEFAULT_BLOCK_TOKENS,
            compress_zstd: true,
            zstd_level: 3,
            tokenizer_hash: [0u8; 16],
        }
    }
}

fn checked_index_len_u64(doc_count: u64) -> Option<u64> {
    // (doc_count + 1) * 8 (offsets) + doc_count * (2 + 4 + 8) (domains, quality, hashes)
    // = doc_count * 22 + 8
    doc_count.checked_mul(22)?.checked_add(8)
}

/// Writes an immutable 64B-aligned `.epfk` shard and returns its 32-byte BLAKE3 Merkle root.
pub fn write_shard(
    path: &Path,
    docs: &[(&[u32], DocMeta)],
    cfg: &ShardWriteConfig,
) -> Result<[u8; 32], ShardError> {
    if cfg.block_tokens == 0 || cfg.block_tokens > MAX_BLOCK_TOKENS {
        return Err(ShardError::InvalidConfig(format!(
            "block_tokens ({}) must be in 1..={MAX_BLOCK_TOKENS}",
            cfg.block_tokens
        )));
    }

    let mut all_tokens: Vec<u32> = Vec::new();
    let mut doc_offsets: Vec<u64> = Vec::with_capacity(docs.len() + 1);
    let mut doc_domains: Vec<u16> = Vec::with_capacity(docs.len());
    let mut doc_quality: Vec<f32> = Vec::with_capacity(docs.len());
    let mut doc_hashes: Vec<u64> = Vec::with_capacity(docs.len());

    let mut max_tok: u32 = 0;
    doc_offsets.push(0);
    for (toks, meta) in docs {
        for &t in *toks {
            if t > max_tok {
                max_tok = t;
            }
        }
        all_tokens.extend_from_slice(toks);
        doc_offsets.push(all_tokens.len() as u64);
        doc_domains.push(meta.domain_id);
        doc_quality.push(meta.quality_score);
        doc_hashes.push(meta.source_hash);
    }

    let use_u16 = max_tok <= u16::MAX as u32;
    let mut flags = 0u32;
    if cfg.compress_zstd {
        flags |= FLAG_ZSTD;
    }
    if use_u16 {
        flags |= FLAG_U16_TOKENS;
    }

    let block_tokens = cfg.block_tokens as usize;
    let tmp_path = epochfork_core::unique_temp_path(path, "shard");
    struct TmpCleanup(std::path::PathBuf, bool);
    impl Drop for TmpCleanup {
        fn drop(&mut self) {
            if self.1 {
                let _ = std::fs::remove_file(&self.0);
            }
        }
    }
    let mut tmp_guard = TmpCleanup(tmp_path.clone(), true);
    let file = std::fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(&tmp_path)?;
    let mut writer = BufWriter::new(file);

    // Reserve 64B header space (overwritten once offsets are finalized).
    writer.write_all(&[0u8; HEADER_SIZE])?;
    let mut cur_offset: u64 = HEADER_SIZE as u64;

    let mut blocks: Vec<BlockEntry> = Vec::new();
    let mut block_merkle = Hasher::new();

    for chunk in all_tokens.chunks(block_tokens) {
        let mut raw_bytes = Vec::with_capacity(chunk.len() * if use_u16 { 2 } else { 4 });
        if use_u16 {
            for &t in chunk {
                raw_bytes.extend_from_slice(&(t as u16).to_le_bytes());
            }
        } else {
            for &t in chunk {
                raw_bytes.extend_from_slice(&t.to_le_bytes());
            }
        }

        let payload = if cfg.compress_zstd {
            zstd::bulk::compress(&raw_bytes, cfg.zstd_level)
                .map_err(|e| ShardError::Codec(e.to_string()))?
        } else {
            raw_bytes.clone()
        };

        let compressed_len = u32::try_from(payload.len()).map_err(|_| {
            ShardError::InvalidConfig(format!(
                "compressed block length ({}) overflows u32",
                payload.len()
            ))
        })?;
        let raw_len = u32::try_from(raw_bytes.len()).map_err(|_| {
            ShardError::InvalidConfig(format!(
                "raw block length ({}) overflows u32",
                raw_bytes.len()
            ))
        })?;
        let token_count = u32::try_from(chunk.len()).map_err(|_| {
            ShardError::InvalidConfig(format!(
                "block token_count ({}) overflows u32",
                chunk.len()
            ))
        })?;

        let crc = crc32c(0, &payload);
        block_merkle.update(&payload);

        let entry = BlockEntry {
            offset: cur_offset,
            compressed_len,
            raw_len,
            token_count,
            crc32c: crc,
        };
        writer.write_all(&payload)?;
        cur_offset += payload.len() as u64;

        // Pad to 64-byte alignment
        let pad = ((64 - (cur_offset % 64)) % 64) as usize;
        if pad > 0 {
            writer.write_all(&[0u8; 64][..pad])?;
            cur_offset += pad as u64;
        }
        blocks.push(entry);
    }

    let block_count = u32::try_from(blocks.len()).map_err(|_| {
        ShardError::InvalidConfig(format!("block_count ({}) overflows u32", blocks.len()))
    })?;

    let index_offset = cur_offset;
    let mut index_buf = Vec::with_capacity(
        doc_offsets.len() * 8 + doc_domains.len() * 2 + doc_quality.len() * 4 + doc_hashes.len() * 8,
    );
    for &off in &doc_offsets {
        index_buf.extend_from_slice(&off.to_le_bytes());
    }
    for &d in &doc_domains {
        index_buf.extend_from_slice(&d.to_le_bytes());
    }
    for &q in &doc_quality {
        index_buf.extend_from_slice(&q.to_le_bytes());
    }
    for &h in &doc_hashes {
        index_buf.extend_from_slice(&h.to_le_bytes());
    }
    writer.write_all(&index_buf)?;
    cur_offset += index_buf.len() as u64;

    let pad = ((64 - (cur_offset % 64)) % 64) as usize;
    if pad > 0 {
        writer.write_all(&[0u8; 64][..pad])?;
        cur_offset += pad as u64;
    }

    let block_table_offset = cur_offset;
    let mut bt_buf = Vec::with_capacity(blocks.len() * BLOCK_ENTRY_SIZE);
    for entry in &blocks {
        bt_buf.extend_from_slice(&entry.to_bytes());
    }
    writer.write_all(&bt_buf)?;

    let header = ShardHeader {
        version: FORMAT_VERSION,
        flags,
        block_tokens: cfg.block_tokens,
        block_count,
        doc_count: docs.len() as u64,
        token_count: all_tokens.len() as u64,
        index_offset,
        tokenizer_hash: cfg.tokenizer_hash,
    };
    let header_bytes = header.to_bytes();

    let mut root_hasher = Hasher::new();
    root_hasher.update(&header_bytes);
    root_hasher.update(block_merkle.finalize().as_bytes());
    root_hasher.update(&index_buf);
    root_hasher.update(&bt_buf);
    let merkle_root = *root_hasher.finalize().as_bytes();

    let mut footer = [0u8; FOOTER_SIZE];
    footer[0..8].copy_from_slice(&block_table_offset.to_le_bytes());
    footer[8..16].copy_from_slice(&FOOTER_MAGIC);
    footer[16..48].copy_from_slice(&merkle_root);
    writer.write_all(&footer)?;
    writer.flush()?;

    // Write finalized header at offset 0, sync to disk, close handle, and atomically replace `path`.
    let mut file = writer
        .into_inner()
        .map_err(|e| ShardError::StdIo(e.into_error()))?;
    use std::io::{Seek, SeekFrom};
    file.seek(SeekFrom::Start(0))?;
    file.write_all(&header_bytes)?;
    file.sync_all()?;
    drop(file);
    epochfork_core::atomic_replace(&tmp_path, path)?;
    tmp_guard.1 = false;

    Ok(merkle_root)
}

pub struct ShardReader {
    path: PathBuf,
    io: Box<dyn ShardIo>,
    pub header: ShardHeader,
    pub merkle_root: [u8; 32],
    blocks: Vec<BlockEntry>,
    doc_offsets: Vec<u64>,
    doc_domains: Vec<u16>,
    doc_quality: Vec<f32>,
    doc_hashes: Vec<u64>,
}

impl ShardReader {
    pub fn open(path: &Path) -> Result<Self, ShardError> {
        let io = open_shard_io(path)?;
        let file_len = io.file_len();
        if file_len < (HEADER_SIZE + FOOTER_SIZE) as u64 {
            return Err(ShardError::InvalidHeader);
        }

        let mut hbuf = [0u8; HEADER_SIZE];
        io.read_exact_at(0, &mut hbuf)?;
        let header = ShardHeader::from_bytes(&hbuf)?;

        let footer_offset = file_len - FOOTER_SIZE as u64;
        let mut fbuf = [0u8; FOOTER_SIZE];
        io.read_exact_at(footer_offset, &mut fbuf)?;
        let block_table_offset = u64::from_le_bytes(fbuf[0..8].try_into().unwrap());
        if fbuf[8..16] != FOOTER_MAGIC {
            return Err(ShardError::InvalidFooter);
        }
        let merkle_root: [u8; 32] = fbuf[16..48].try_into().unwrap();

        // Checked arithmetic & strict region ordering BEFORE allocating any table buffers:
        // HEADER_SIZE <= index_offset <= index_offset + idx_len <= block_table_offset
        //             <= block_table_offset + bt_bytes_len <= file_len - FOOTER_SIZE
        let bt_bytes_len_u64 = (header.block_count as u64)
            .checked_mul(BLOCK_ENTRY_SIZE as u64)
            .ok_or(ShardError::InvalidFooter)?;
        let bt_end = block_table_offset
            .checked_add(bt_bytes_len_u64)
            .ok_or(ShardError::InvalidFooter)?;

        let idx_len_u64 = checked_index_len_u64(header.doc_count).ok_or(ShardError::InvalidFooter)?;
        let idx_end = header
            .index_offset
            .checked_add(idx_len_u64)
            .ok_or(ShardError::InvalidFooter)?;

        if (HEADER_SIZE as u64) > header.index_offset
            || idx_end > block_table_offset
            || bt_end != footer_offset
        {
            return Err(ShardError::InvalidFooter);
        }
        // Only up to 63 bytes of zero-alignment padding is permitted between index and block table.
        let idx_gap = block_table_offset - idx_end;
        if idx_gap >= 64 {
            return Err(ShardError::Corrupt(format!(
                "unexpected unhashed gap of {idx_gap} bytes between DocIndex and BlockTable"
            )));
        }
        if idx_gap > 0 {
            let mut pad_buf = vec![0u8; idx_gap as usize];
            io.read_exact_at(idx_end, &mut pad_buf)?;
            if pad_buf.iter().any(|&b| b != 0) {
                return Err(ShardError::Corrupt(
                    "non-zero bytes in DocIndex/BlockTable alignment gap".into(),
                ));
            }
        }

        let bt_bytes_len =
            usize::try_from(bt_bytes_len_u64).map_err(|_| ShardError::InvalidFooter)?;
        let idx_len = usize::try_from(idx_len_u64).map_err(|_| ShardError::InvalidFooter)?;
        let dc = usize::try_from(header.doc_count).map_err(|_| ShardError::InvalidFooter)?;

        let mut bt_buf = vec![0u8; bt_bytes_len];
        io.read_exact_at(block_table_offset, &mut bt_buf)?;
        let blocks: Vec<BlockEntry> = bt_buf
            .chunks_exact(BLOCK_ENTRY_SIZE)
            .map(BlockEntry::from_bytes)
            .collect();

        // Validate every BlockEntry before any block read allocates (monotonic non-overlapping!).
        let tok_width: u64 = if header.is_u16_tokens() { 2 } else { 4 };
        let mut sum_tokens: u64 = 0;
        let mut prev_block_end: u64 = HEADER_SIZE as u64;
        for (idx, entry) in blocks.iter().enumerate() {
            if entry.offset < prev_block_end {
                return Err(ShardError::Corrupt(format!(
                    "block {idx} offset {} overlaps prior region (min expected {prev_block_end})",
                    entry.offset
                )));
            }
            let gap = entry.offset - prev_block_end;
            if gap >= 64 {
                return Err(ShardError::Corrupt(format!(
                    "block {idx} has unexpected unhashed gap of {gap} bytes"
                )));
            }
            let entry_end = entry
                .offset
                .checked_add(entry.compressed_len as u64)
                .ok_or_else(|| ShardError::Corrupt(format!("block {idx} end offset overflow")))?;
            if entry_end > header.index_offset {
                return Err(ShardError::Corrupt(format!(
                    "block {idx} end ({entry_end}) exceeds index_offset ({})",
                    header.index_offset
                )));
            }
            prev_block_end = entry_end;
            if entry.token_count == 0 || entry.token_count > header.block_tokens {
                return Err(ShardError::Corrupt(format!(
                    "block {idx} token_count ({}) not in 1..={}",
                    entry.token_count, header.block_tokens
                )));
            }
            if idx + 1 < blocks.len() && entry.token_count != header.block_tokens {
                return Err(ShardError::Corrupt(format!(
                    "non-final block {idx} token_count ({}) != block_tokens ({})",
                    entry.token_count, header.block_tokens
                )));
            }
            let expected_raw = (entry.token_count as u64)
                .checked_mul(tok_width)
                .and_then(|v| u32::try_from(v).ok())
                .ok_or_else(|| ShardError::Corrupt(format!("block {idx} raw_len overflow")))?;
            if entry.raw_len != expected_raw {
                return Err(ShardError::Corrupt(format!(
                    "block {idx} raw_len ({}) != token_count * {tok_width} ({expected_raw})",
                    entry.raw_len
                )));
            }
            if !header.is_zstd() && entry.compressed_len != entry.raw_len {
                return Err(ShardError::Corrupt(format!(
                    "uncompressed block {idx} compressed_len ({}) != raw_len ({})",
                    entry.compressed_len, entry.raw_len
                )));
            }
            sum_tokens = sum_tokens
                .checked_add(entry.token_count as u64)
                .ok_or_else(|| ShardError::Corrupt("block token_count sum overflow".into()))?;
        }
        if sum_tokens != header.token_count {
            return Err(ShardError::Corrupt(format!(
                "sum of block token counts ({sum_tokens}) != header.token_count ({})",
                header.token_count
            )));
        }

        let mut idx_buf = vec![0u8; idx_len];
        io.read_exact_at(header.index_offset, &mut idx_buf)?;

        let mut cursor = 0usize;
        let mut doc_offsets = Vec::with_capacity(dc + 1);
        for _ in 0..=dc {
            doc_offsets.push(u64::from_le_bytes(
                idx_buf[cursor..cursor + 8].try_into().unwrap(),
            ));
            cursor += 8;
        }
        if doc_offsets[0] != 0 {
            return Err(ShardError::Corrupt(format!(
                "doc_offsets[0] must be 0, got {}",
                doc_offsets[0]
            )));
        }
        for (i, w) in doc_offsets.windows(2).enumerate() {
            if w[0] > w[1] {
                return Err(ShardError::Corrupt(format!(
                    "non-monotonic doc_offsets at doc {i}: {} > {}",
                    w[0], w[1]
                )));
            }
        }
        if doc_offsets[dc] != header.token_count {
            return Err(ShardError::Corrupt(format!(
                "doc_offsets[{dc}] ({}) != header.token_count ({})",
                doc_offsets[dc], header.token_count
            )));
        }

        let mut doc_domains = Vec::with_capacity(dc);
        for _ in 0..dc {
            doc_domains.push(u16::from_le_bytes(
                idx_buf[cursor..cursor + 2].try_into().unwrap(),
            ));
            cursor += 2;
        }
        let mut doc_quality = Vec::with_capacity(dc);
        for _ in 0..dc {
            doc_quality.push(f32::from_le_bytes(
                idx_buf[cursor..cursor + 4].try_into().unwrap(),
            ));
            cursor += 4;
        }
        let mut doc_hashes = Vec::with_capacity(dc);
        for _ in 0..dc {
            doc_hashes.push(u64::from_le_bytes(
                idx_buf[cursor..cursor + 8].try_into().unwrap(),
            ));
            cursor += 8;
        }

        Ok(Self {
            path: path.to_path_buf(),
            io,
            header,
            merkle_root,
            blocks,
            doc_offsets,
            doc_domains,
            doc_quality,
            doc_hashes,
        })
    }

    pub fn path(&self) -> &Path {
        &self.path
    }

    pub fn doc_count(&self) -> u64 {
        self.header.doc_count
    }

    pub fn block_count(&self) -> usize {
        self.blocks.len()
    }

    pub fn doc_len(&self, doc_id: u64) -> Result<u32, ShardError> {
        if doc_id >= self.header.doc_count {
            return Err(ShardError::DocOutOfBounds {
                doc_id,
                doc_count: self.header.doc_count,
            });
        }
        let i = doc_id as usize;
        let len_u64 = self.doc_offsets[i + 1]
            .checked_sub(self.doc_offsets[i])
            .ok_or_else(|| {
                ShardError::Corrupt(format!("non-monotonic doc_offsets for doc {doc_id}"))
            })?;
        u32::try_from(len_u64).map_err(|_| {
            ShardError::Corrupt(format!(
                "document {doc_id} length ({len_u64}) exceeds u32::MAX"
            ))
        })
    }

    pub fn doc_meta(&self, doc_id: u64) -> Result<DocMeta, ShardError> {
        if doc_id >= self.header.doc_count {
            return Err(ShardError::DocOutOfBounds {
                doc_id,
                doc_count: self.header.doc_count,
            });
        }
        let i = doc_id as usize;
        Ok(DocMeta {
            domain_id: self.doc_domains[i],
            quality_score: self.doc_quality[i],
            source_hash: self.doc_hashes[i],
        })
    }

    fn decode_block_payload(
        &self,
        block_idx: usize,
        payload: &[u8],
    ) -> Result<Vec<u32>, ShardError> {
        let entry = *self.blocks.get(block_idx).ok_or(ShardError::BlockOutOfBounds {
            block_idx,
            block_count: self.blocks.len(),
        })?;
        let actual = crc32c(0, payload);
        if actual != entry.crc32c {
            return Err(ShardError::ChecksumMismatch {
                block_idx,
                expected: entry.crc32c,
                actual,
            });
        }
        let expected_raw_len = entry.raw_len as usize;
        let raw = if self.header.is_zstd() {
            // `entry.raw_len` is pre-validated in `open()` against `token_count * tok_width <= MAX_BLOCK_TOKENS * 4`.
            zstd::bulk::decompress(payload, expected_raw_len)
                .map_err(|e| ShardError::Codec(e.to_string()))?
        } else {
            payload.to_vec()
        };
        if raw.len() != expected_raw_len {
            return Err(ShardError::Corrupt(format!(
                "block {block_idx} decoded byte length ({}) != declared raw_len ({expected_raw_len})",
                raw.len()
            )));
        }

        let mut out = Vec::with_capacity(entry.token_count as usize);
        if self.header.is_u16_tokens() {
            for c in raw.chunks_exact(2) {
                out.push(u16::from_le_bytes([c[0], c[1]]) as u32);
            }
        } else {
            for c in raw.chunks_exact(4) {
                out.push(u32::from_le_bytes([c[0], c[1], c[2], c[3]]));
            }
        }
        if out.len() != entry.token_count as usize {
            return Err(ShardError::Corrupt(format!(
                "block {block_idx} decoded token count ({}) != declared token_count ({})",
                out.len(),
                entry.token_count
            )));
        }
        Ok(out)
    }

    pub fn read_block(&self, block_idx: usize) -> Result<Vec<u32>, ShardError> {
        let entry = *self.blocks.get(block_idx).ok_or(ShardError::BlockOutOfBounds {
            block_idx,
            block_count: self.blocks.len(),
        })?;
        let mut payload = vec![0u8; entry.compressed_len as usize];
        self.io.read_exact_at(entry.offset, &mut payload)?;
        self.decode_block_payload(block_idx, &payload)
    }

    /// Reads an exact document's token sequence using batched overlapped/pread I/O when spanning blocks.
    pub fn read_doc_tokens(&self, doc_id: u64) -> Result<Vec<u32>, ShardError> {
        if doc_id >= self.header.doc_count {
            return Err(ShardError::DocOutOfBounds {
                doc_id,
                doc_count: self.header.doc_count,
            });
        }
        let i = doc_id as usize;
        let tok_start = self.doc_offsets[i];
        let tok_end = self.doc_offsets[i + 1];
        if tok_start == tok_end {
            return Ok(Vec::new());
        }
        let expected_u64 = tok_end.checked_sub(tok_start).ok_or_else(|| {
            ShardError::Corrupt(format!("non-monotonic doc_offsets for doc {doc_id}"))
        })?;
        let expected_len = usize::try_from(expected_u64).map_err(|_| {
            ShardError::Corrupt(format!("doc {doc_id} length {expected_u64} overflows usize"))
        })?;

        let bt = self.header.block_tokens as u64;
        let first_blk = usize::try_from(tok_start / bt)
            .map_err(|_| ShardError::Corrupt("first_blk overflow".into()))?;
        let last_blk = usize::try_from((tok_end - 1) / bt)
            .map_err(|_| ShardError::Corrupt("last_blk overflow".into()))?;
        if last_blk >= self.blocks.len() || first_blk > last_blk {
            return Err(ShardError::BlockOutOfBounds {
                block_idx: last_blk,
                block_count: self.blocks.len(),
            });
        }

        let mut reqs: Vec<(u64, Vec<u8>)> = (first_blk..=last_blk)
            .map(|b| {
                (
                    self.blocks[b].offset,
                    vec![0u8; self.blocks[b].compressed_len as usize],
                )
            })
            .collect();
        self.io.read_batch_at(&mut reqs)?;

        let mut out = Vec::with_capacity(expected_len);
        for (rel, (_, payload)) in reqs.iter().enumerate() {
            let b_idx = first_blk + rel;
            let blk_toks = self.decode_block_payload(b_idx, payload)?;
            let blk_global_start = (b_idx as u64)
                .checked_mul(bt)
                .ok_or_else(|| ShardError::Corrupt("block token offset overflow".into()))?;
            let slice_start = usize::try_from(tok_start.saturating_sub(blk_global_start))
                .map_err(|_| ShardError::Corrupt("slice_start overflow".into()))?;
            let slice_end = usize::try_from(
                tok_end
                    .checked_sub(blk_global_start)
                    .ok_or_else(|| ShardError::Corrupt("tok_end precedes block start".into()))?
                    .min(blk_toks.len() as u64),
            )
            .map_err(|_| ShardError::Corrupt("slice_end overflow".into()))?;
            if slice_start > slice_end || slice_end > blk_toks.len() {
                return Err(ShardError::Corrupt(format!(
                    "invalid token slice {slice_start}..{slice_end} in block {b_idx} (len={})",
                    blk_toks.len()
                )));
            }
            out.extend_from_slice(&blk_toks[slice_start..slice_end]);
        }
        if out.len() != expected_len {
            return Err(ShardError::Corrupt(format!(
                "doc {doc_id} assembled {} tokens, expected {expected_len}",
                out.len()
            )));
        }
        Ok(out)
    }

    /// Full cryptographic verification: re-reads header, blocks, index, block table, and footer
    /// directly from disk (no memory/disk TOCTOU), verifying every block CRC32C and the BLAKE3 Merkle root.
    pub fn verify_integrity(&self) -> Result<(), ShardError> {
        let mut hdr_disk = [0u8; HEADER_SIZE];
        self.io.read_exact_at(0, &mut hdr_disk)?;
        let disk_header = ShardHeader::from_bytes(&hdr_disk)?;
        if disk_header != self.header {
            return Err(ShardError::Corrupt(
                "on-disk ShardHeader diverged from opened header".into(),
            ));
        }

        let file_len = self.io.file_len();
        if file_len < (HEADER_SIZE + FOOTER_SIZE) as u64 {
            return Err(ShardError::InvalidFooter);
        }
        let footer_offset = file_len - FOOTER_SIZE as u64;
        let mut footer_disk = [0u8; FOOTER_SIZE];
        self.io.read_exact_at(footer_offset, &mut footer_disk)?;
        if footer_disk[8..16] != FOOTER_MAGIC {
            return Err(ShardError::InvalidFooter);
        }
        let bt_off_disk = u64::from_le_bytes(footer_disk[0..8].try_into().unwrap());
        let mut merkle_disk = [0u8; 32];
        merkle_disk.copy_from_slice(&footer_disk[16..48]);
        if merkle_disk != self.merkle_root {
            return Err(ShardError::MerkleMismatch);
        }

        let bt_bytes_len = (self.blocks.len() as u64)
            .checked_mul(BLOCK_ENTRY_SIZE as u64)
            .and_then(|v| usize::try_from(v).ok())
            .ok_or(ShardError::InvalidFooter)?;
        if bt_off_disk.checked_add(bt_bytes_len as u64) != Some(footer_offset) {
            return Err(ShardError::InvalidFooter);
        }
        let mut bt_buf = vec![0u8; bt_bytes_len];
        self.io.read_exact_at(bt_off_disk, &mut bt_buf)?;

        let mut block_merkle = Hasher::new();
        for (b_idx, entry) in self.blocks.iter().enumerate() {
            let mut payload = vec![0u8; entry.compressed_len as usize];
            self.io.read_exact_at(entry.offset, &mut payload)?;
            let actual = crc32c(0, &payload);
            if actual != entry.crc32c {
                return Err(ShardError::ChecksumMismatch {
                    block_idx: b_idx,
                    expected: entry.crc32c,
                    actual,
                });
            }
            block_merkle.update(&payload);
        }

        let idx_len_u64 =
            checked_index_len_u64(self.header.doc_count).ok_or(ShardError::InvalidFooter)?;
        let idx_len = usize::try_from(idx_len_u64).map_err(|_| ShardError::InvalidFooter)?;
        let mut idx_buf = vec![0u8; idx_len];
        self.io.read_exact_at(self.header.index_offset, &mut idx_buf)?;

        let mut root_hasher = Hasher::new();
        root_hasher.update(&hdr_disk);
        root_hasher.update(block_merkle.finalize().as_bytes());
        root_hasher.update(&idx_buf);
        root_hasher.update(&bt_buf);
        let computed = *root_hasher.finalize().as_bytes();
        if computed != merkle_disk {
            return Err(ShardError::MerkleMismatch);
        }
        Ok(())
    }
}
