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
use std::fs::File;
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

pub const FLAG_ZSTD: u32 = 1 << 0;
pub const FLAG_U16_TOKENS: u32 = 1 << 1;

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
    #[error("zstd codec error: {0}")]
    Codec(String),
}

#[derive(Debug, Clone)]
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
        Ok(Self {
            version,
            flags: u32::from_le_bytes(b[12..16].try_into().unwrap()),
            block_tokens: u32::from_le_bytes(b[16..20].try_into().unwrap()),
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

/// Writes an immutable 64B-aligned `.epfk` shard and returns its 32-byte BLAKE3 Merkle root.
pub fn write_shard(
    path: &Path,
    docs: &[(&[u32], DocMeta)],
    cfg: &ShardWriteConfig,
) -> Result<[u8; 32], ShardError> {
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

    let block_tokens = cfg.block_tokens.max(1024) as usize;
    let file = File::create(path)?;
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

        let crc = crc32c(0, &payload);
        block_merkle.update(&payload);

        let entry = BlockEntry {
            offset: cur_offset,
            compressed_len: payload.len() as u32,
            raw_len: raw_bytes.len() as u32,
            token_count: chunk.len() as u32,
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
        block_tokens: block_tokens as u32,
        block_count: blocks.len() as u32,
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

    // Write finalized header at offset 0 and sync to disk
    let mut file = writer.into_inner().map_err(|e| ShardError::StdIo(e.into_error()))?;
    use std::io::{Seek, SeekFrom};
    file.seek(SeekFrom::Start(0))?;
    file.write_all(&header_bytes)?;
    file.sync_all()?;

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

        let mut fbuf = [0u8; FOOTER_SIZE];
        io.read_exact_at(file_len - FOOTER_SIZE as u64, &mut fbuf)?;
        let block_table_offset = u64::from_le_bytes(fbuf[0..8].try_into().unwrap());
        if fbuf[8..16] != FOOTER_MAGIC {
            return Err(ShardError::InvalidFooter);
        }
        let merkle_root: [u8; 32] = fbuf[16..48].try_into().unwrap();

        let bt_bytes_len = header.block_count as usize * BLOCK_ENTRY_SIZE;
        if block_table_offset + bt_bytes_len as u64 > file_len - FOOTER_SIZE as u64 {
            return Err(ShardError::InvalidFooter);
        }
        let mut bt_buf = vec![0u8; bt_bytes_len];
        io.read_exact_at(block_table_offset, &mut bt_buf)?;
        let blocks: Vec<BlockEntry> = bt_buf
            .chunks_exact(BLOCK_ENTRY_SIZE)
            .map(BlockEntry::from_bytes)
            .collect();

        let dc = header.doc_count as usize;
        let idx_len = (dc + 1) * 8 + dc * 2 + dc * 4 + dc * 8;
        if header.index_offset + idx_len as u64 > block_table_offset {
            return Err(ShardError::InvalidFooter);
        }
        let mut idx_buf = vec![0u8; idx_len];
        io.read_exact_at(header.index_offset, &mut idx_buf)?;

        let mut cursor = 0usize;
        let mut doc_offsets = Vec::with_capacity(dc + 1);
        for _ in 0..=dc {
            doc_offsets.push(u64::from_le_bytes(idx_buf[cursor..cursor + 8].try_into().unwrap()));
            cursor += 8;
        }
        let mut doc_domains = Vec::with_capacity(dc);
        for _ in 0..dc {
            doc_domains.push(u16::from_le_bytes(idx_buf[cursor..cursor + 2].try_into().unwrap()));
            cursor += 2;
        }
        let mut doc_quality = Vec::with_capacity(dc);
        for _ in 0..dc {
            doc_quality.push(f32::from_le_bytes(idx_buf[cursor..cursor + 4].try_into().unwrap()));
            cursor += 4;
        }
        let mut doc_hashes = Vec::with_capacity(dc);
        for _ in 0..dc {
            doc_hashes.push(u64::from_le_bytes(idx_buf[cursor..cursor + 8].try_into().unwrap()));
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

    pub fn doc_len(&self, doc_id: u64) -> Result<u32, ShardError> {
        if doc_id >= self.header.doc_count {
            return Err(ShardError::DocOutOfBounds {
                doc_id,
                doc_count: self.header.doc_count,
            });
        }
        let i = doc_id as usize;
        Ok((self.doc_offsets[i + 1] - self.doc_offsets[i]) as u32)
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

    fn decode_block_payload(&self, block_idx: usize, payload: &[u8]) -> Result<Vec<u32>, ShardError> {
        let entry = self.blocks[block_idx];
        let actual = crc32c(0, payload);
        if actual != entry.crc32c {
            return Err(ShardError::ChecksumMismatch {
                block_idx,
                expected: entry.crc32c,
                actual,
            });
        }
        let raw = if self.header.is_zstd() {
            zstd::bulk::decompress(payload, entry.raw_len as usize)
                .map_err(|e| ShardError::Codec(e.to_string()))?
        } else {
            payload.to_vec()
        };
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
        Ok(out)
    }

    pub fn read_block(&self, block_idx: usize) -> Result<Vec<u32>, ShardError> {
        let entry = self.blocks[block_idx];
        let mut payload = vec![0u8; entry.compressed_len as usize];
        self.io.read_exact_at(entry.offset, &mut payload)?;
        self.decode_block_payload(block_idx, &payload)
    }

    /// Reads an exact document's token sequence using batched IOCP/pread I/O when spanning blocks.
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

        let bt = self.header.block_tokens as u64;
        let first_blk = (tok_start / bt) as usize;
        let last_blk = ((tok_end - 1) / bt) as usize;

        let mut reqs: Vec<(u64, Vec<u8>)> = (first_blk..=last_blk)
            .map(|b| (self.blocks[b].offset, vec![0u8; self.blocks[b].compressed_len as usize]))
            .collect();
        self.io.read_batch_at(&mut reqs)?;

        let mut out = Vec::with_capacity((tok_end - tok_start) as usize);
        for (rel, (_, payload)) in reqs.iter().enumerate() {
            let b_idx = first_blk + rel;
            let blk_toks = self.decode_block_payload(b_idx, payload)?;
            let blk_global_start = b_idx as u64 * bt;
            let slice_start = tok_start.saturating_sub(blk_global_start) as usize;
            let slice_end = (tok_end - blk_global_start).min(blk_toks.len() as u64) as usize;
            out.extend_from_slice(&blk_toks[slice_start..slice_end]);
        }
        Ok(out)
    }

    /// Full cryptographic verification: checks every block CRC32C and the full BLAKE3 Merkle root.
    pub fn verify_integrity(&self) -> Result<(), ShardError> {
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

        let dc = self.header.doc_count as usize;
        let idx_len = (dc + 1) * 8 + dc * 2 + dc * 4 + dc * 8;
        let mut idx_buf = vec![0u8; idx_len];
        self.io.read_exact_at(self.header.index_offset, &mut idx_buf)?;

        let mut bt_buf = Vec::with_capacity(self.blocks.len() * BLOCK_ENTRY_SIZE);
        for entry in &self.blocks {
            bt_buf.extend_from_slice(&entry.to_bytes());
        }

        let mut root_hasher = Hasher::new();
        root_hasher.update(&self.header.to_bytes());
        root_hasher.update(block_merkle.finalize().as_bytes());
        root_hasher.update(&idx_buf);
        root_hasher.update(&bt_buf);
        let computed = *root_hasher.finalize().as_bytes();
        if computed != self.merkle_root {
            return Err(ShardError::MerkleMismatch);
        }
        Ok(())
    }
}
