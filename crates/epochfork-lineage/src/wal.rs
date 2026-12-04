//! BLAKE3-chained per-microbatch Run-Lineage Write-Ahead Log (`run.epwal`)
//! with CRC32C frame protection and crash-safe torn-tail recovery.

use blake3::Hasher;
use epochfork_core::crc32c;
use serde::{Deserialize, Serialize};
use std::fs::{self, File, OpenOptions};
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use thiserror::Error;

pub const GENESIS_HASH: [u8; 32] = [0u8; 32];

#[derive(Debug, Error)]
pub enum WalError {
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),
    #[error("CBOR error: {0}")]
    Cbor(String),
    #[error("WAL integrity broken at record {index}: {reason}")]
    CorruptInterior { index: usize, reason: String },
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct StepLineageRecord {
    pub step: u64,
    pub micro_batch: u32,
    pub doc_ids: Vec<u64>,
    pub doc_token_counts: Vec<u32>,
    pub batch_blake3: [u8; 32],
    pub loss: f64,
    pub grad_norm: f64,
    pub lr: f64,
    pub tok_per_sec: f64,
    pub ckpt_step: Option<u64>,
    pub view_hash: [u8; 32],
    pub prev_hash: [u8; 32],
    pub record_hash: [u8; 32],
}

impl StepLineageRecord {
    pub fn compute_hash(&self) -> [u8; 32] {
        let mut h = Hasher::new();
        h.update(b"epochfork.wal.v1");
        h.update(&self.prev_hash);
        h.update(&self.step.to_le_bytes());
        h.update(&self.micro_batch.to_le_bytes());
        for &d in &self.doc_ids {
            h.update(&d.to_le_bytes());
        }
        h.update(&self.batch_blake3);
        h.update(&self.loss.to_bits().to_le_bytes());
        h.update(&self.grad_norm.to_bits().to_le_bytes());
        h.update(&self.lr.to_bits().to_le_bytes());
        h.update(&self.view_hash);
        *h.finalize().as_bytes()
    }
}

#[derive(Debug, Clone)]
pub struct WalReadResult {
    pub records: Vec<StepLineageRecord>,
    pub valid_bytes: u64,
    pub torn_tail_bytes: u64,
    pub head_hash: [u8; 32],
}

/// Reads and verifies a WAL file. Cleanly detects a torn crash tail at EOF while
/// failing closed on any tampered interior record.
pub fn read_wal(path: &Path) -> Result<WalReadResult, WalError> {
    if !path.exists() {
        return Ok(WalReadResult {
            records: Vec::new(),
            valid_bytes: 0,
            torn_tail_bytes: 0,
            head_hash: GENESIS_HASH,
        });
    }

    let mut data = Vec::new();
    File::open(path)?.read_to_end(&mut data)?;
    let total_len = data.len();

    let mut records = Vec::new();
    let mut offset = 0usize;
    let mut expected_prev = GENESIS_HASH;

    while offset < total_len {
        let remaining = total_len - offset;
        if remaining < 8 {
            // Torn length/CRC header at EOF
            return Ok(WalReadResult {
                records,
                valid_bytes: offset as u64,
                torn_tail_bytes: remaining as u64,
                head_hash: expected_prev,
            });
        }
        let frame_len = u32::from_le_bytes(data[offset..offset + 4].try_into().unwrap()) as usize;
        let expected_crc = u32::from_le_bytes(data[offset + 4..offset + 8].try_into().unwrap());
        let frame_end = offset.saturating_add(8).saturating_add(frame_len);
        if frame_end > total_len {
            // Torn payload at EOF
            return Ok(WalReadResult {
                records,
                valid_bytes: offset as u64,
                torn_tail_bytes: remaining as u64,
                head_hash: expected_prev,
            });
        }

        let payload = &data[offset + 8..frame_end];
        let actual_crc = crc32c(0, payload);
        if actual_crc != expected_crc {
            // If this is the final frame at EOF, treat as torn write; if more valid-sized frames follow, tamper!
            if frame_end == total_len {
                return Ok(WalReadResult {
                    records,
                    valid_bytes: offset as u64,
                    torn_tail_bytes: remaining as u64,
                    head_hash: expected_prev,
                });
            }
            return Err(WalError::CorruptInterior {
                index: records.len(),
                reason: format!(
                    "CRC32C mismatch (expected {expected_crc:#010x}, got {actual_crc:#010x})"
                ),
            });
        }

        let rec: StepLineageRecord =
            ciborium::from_reader(payload).map_err(|e| WalError::Cbor(e.to_string()))?;
        if rec.prev_hash != expected_prev {
            return Err(WalError::CorruptInterior {
                index: records.len(),
                reason: "BLAKE3 prev_hash chain broken".into(),
            });
        }
        if rec.compute_hash() != rec.record_hash {
            return Err(WalError::CorruptInterior {
                index: records.len(),
                reason: "BLAKE3 record_hash mismatch".into(),
            });
        }

        expected_prev = rec.record_hash;
        records.push(rec);
        offset = frame_end;
    }

    Ok(WalReadResult {
        records,
        valid_bytes: offset as u64,
        torn_tail_bytes: 0,
        head_hash: expected_prev,
    })
}

pub struct LineageWalWriter {
    path: PathBuf,
    file: File,
    head_hash: [u8; 32],
    count: usize,
}

impl LineageWalWriter {
    pub fn open_or_create(path: impl AsRef<Path>) -> Result<Self, WalError> {
        let path = path.as_ref().to_path_buf();
        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent)?;
        }

        let parsed = read_wal(&path)?;
        if parsed.torn_tail_bytes > 0 {
            // Crash recovery: truncate torn tail cleanly before appending new records
            let f = OpenOptions::new().write(true).open(&path)?;
            f.set_len(parsed.valid_bytes)?;
            f.sync_all()?;
        }

        let file = OpenOptions::new().create(true).append(true).open(&path)?;
        Ok(Self {
            path,
            file,
            head_hash: parsed.head_hash,
            count: parsed.records.len(),
        })
    }

    pub fn path(&self) -> &Path {
        &self.path
    }

    pub fn head_hash(&self) -> [u8; 32] {
        self.head_hash
    }

    pub fn record_count(&self) -> usize {
        self.count
    }

    pub fn append(&mut self, mut rec: StepLineageRecord) -> Result<[u8; 32], WalError> {
        rec.prev_hash = self.head_hash;
        rec.record_hash = rec.compute_hash();

        let mut payload = Vec::new();
        ciborium::into_writer(&rec, &mut payload).map_err(|e| WalError::Cbor(e.to_string()))?;
        let crc = crc32c(0, &payload);

        let mut frame = Vec::with_capacity(8 + payload.len());
        frame.extend_from_slice(&(payload.len() as u32).to_le_bytes());
        frame.extend_from_slice(&crc.to_le_bytes());
        frame.extend_from_slice(&payload);

        self.file.write_all(&frame)?;
        self.head_hash = rec.record_hash;
        self.count += 1;
        Ok(rec.record_hash)
    }

    pub fn sync(&mut self) -> Result<(), WalError> {
        self.file.flush()?;
        self.file.sync_data()?;
        Ok(())
    }
}
