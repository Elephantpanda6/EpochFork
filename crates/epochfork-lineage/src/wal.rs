//! BLAKE3-chained per-microbatch Run-Lineage Write-Ahead Log (`run.epwal`)
//! with CRC32C frame protection and crash-safe torn-tail recovery.

use blake3::Hasher;
use epochfork_core::{crc32c, FileLock};
use serde::{Deserialize, Serialize};
use std::fs::{self, File, OpenOptions};
use std::io::{Cursor, Read, Write};
use std::path::{Path, PathBuf};
use thiserror::Error;

pub const GENESIS_HASH: [u8; 32] = [0u8; 32];
pub const WAL_V2_MAGIC: &[u8; 8] = b"EPWALv2\0";
pub const MAX_WAL_FRAME_LEN: usize = 16 * 1024 * 1024;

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
    /// Legacy v1 hash (kept strictly for backward-compatible reading/appending of legacy v1 WALs).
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

    /// Domain-separated v2 hash covering every lineage field with explicit length prefixes
    /// and presence tagging so no field can be tampered or ambiguously shifted.
    pub fn compute_hash_v2(&self) -> [u8; 32] {
        let mut h = Hasher::new();
        h.update(b"epochfork.wal.v2");
        h.update(&self.prev_hash);
        h.update(&self.step.to_le_bytes());
        h.update(&self.micro_batch.to_le_bytes());
        h.update(&(self.doc_ids.len() as u64).to_le_bytes());
        for &d in &self.doc_ids {
            h.update(&d.to_le_bytes());
        }
        h.update(&(self.doc_token_counts.len() as u64).to_le_bytes());
        for &c in &self.doc_token_counts {
            h.update(&c.to_le_bytes());
        }
        h.update(&self.batch_blake3);
        h.update(&self.loss.to_bits().to_le_bytes());
        h.update(&self.grad_norm.to_bits().to_le_bytes());
        h.update(&self.lr.to_bits().to_le_bytes());
        h.update(&self.tok_per_sec.to_bits().to_le_bytes());
        match self.ckpt_step {
            None => {
                h.update(&[0u8]);
            }
            Some(step) => {
                h.update(&[1u8]);
                h.update(&step.to_le_bytes());
            }
        }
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

fn decode_cbor_exact(payload: &[u8], index: usize) -> Result<StepLineageRecord, WalError> {
    let mut cur = Cursor::new(payload);
    let rec: StepLineageRecord =
        ciborium::from_reader(&mut cur).map_err(|e| WalError::Cbor(e.to_string()))?;
    if cur.position() as usize != payload.len() {
        return Err(WalError::CorruptInterior {
            index,
            reason: format!(
                "trailing bytes inside WAL frame CBOR ({} of {} bytes consumed)",
                cur.position(),
                payload.len()
            ),
        });
    }
    Ok(rec)
}

fn read_wal_detailed(path: &Path) -> Result<(WalReadResult, bool), WalError> {
    if !path.exists() {
        return Ok((
            WalReadResult {
                records: Vec::new(),
                valid_bytes: 0,
                torn_tail_bytes: 0,
                head_hash: GENESIS_HASH,
            },
            false,
        ));
    }

    let mut data = Vec::new();
    File::open(path)?.read_to_end(&mut data)?;
    let total_len = data.len();

    if total_len == 0 {
        return Ok((
            WalReadResult {
                records: Vec::new(),
                valid_bytes: 0,
                torn_tail_bytes: 0,
                head_hash: GENESIS_HASH,
            },
            false,
        ));
    }

    let is_v2 = data.starts_with(WAL_V2_MAGIC);
    let mut records = Vec::new();
    let mut offset = if is_v2 { WAL_V2_MAGIC.len() } else { 0 };
    let mut expected_prev = GENESIS_HASH;

    while offset < total_len {
        let remaining = total_len - offset;
        if remaining < 8 {
            // Torn frame header at EOF
            return Ok((
                WalReadResult {
                    records,
                    valid_bytes: offset as u64,
                    torn_tail_bytes: remaining as u64,
                    head_hash: expected_prev,
                },
                is_v2,
            ));
        }

        let len_bytes: [u8; 4] = data[offset..offset + 4].try_into().unwrap();
        let frame_len = u32::from_le_bytes(len_bytes) as usize;

        // LIN-02: Zero-length frame check BEFORE CRC/CBOR.
        if frame_len == 0 {
            if data[offset..].iter().all(|&b| b == 0) {
                return Ok((
                    WalReadResult {
                        records,
                        valid_bytes: offset as u64,
                        torn_tail_bytes: remaining as u64,
                        head_hash: expected_prev,
                    },
                    is_v2,
                ));
            }
            return Err(WalError::CorruptInterior {
                index: records.len(),
                reason: "zero-length WAL frame followed by non-zero data".into(),
            });
        }

        if is_v2 {
            // v2 frame layout: [4B frame_len LE][4B header_crc32c(frame_len)][payload][4B payload_crc32c]
            let header_crc = u32::from_le_bytes(data[offset + 4..offset + 8].try_into().unwrap());
            let expected_hdr_crc = crc32c(0, &len_bytes);
            if header_crc != expected_hdr_crc {
                return Err(WalError::CorruptInterior {
                    index: records.len(),
                    reason: format!(
                        "v2 frame header CRC32C mismatch (expected {expected_hdr_crc:#010x}, got {header_crc:#010x})"
                    ),
                });
            }
            if frame_len > MAX_WAL_FRAME_LEN {
                return Err(WalError::CorruptInterior {
                    index: records.len(),
                    reason: format!(
                        "v2 WAL frame length {frame_len} exceeds max {MAX_WAL_FRAME_LEN}"
                    ),
                });
            }
            let frame_end = offset
                .checked_add(12)
                .and_then(|v| v.checked_add(frame_len))
                .ok_or_else(|| WalError::CorruptInterior {
                    index: records.len(),
                    reason: "v2 WAL frame offset overflow".into(),
                })?;
            if frame_end > total_len {
                // Header CRC matched and frame_len <= MAX_WAL_FRAME_LEN -> genuine torn tail at EOF.
                return Ok((
                    WalReadResult {
                        records,
                        valid_bytes: offset as u64,
                        torn_tail_bytes: remaining as u64,
                        head_hash: expected_prev,
                    },
                    true,
                ));
            }

            let payload = &data[offset + 8..offset + 8 + frame_len];
            let expected_crc = u32::from_le_bytes(
                data[offset + 8 + frame_len..frame_end].try_into().unwrap(),
            );
            let actual_crc = crc32c(0, payload);
            if actual_crc != expected_crc {
                // BUG-11: Intact frame length (`frame_end == total_len`) with mismatched payload
                // CRC32C is bitrot/tampering and MUST fail closed rather than silently truncating!
                return Err(WalError::CorruptInterior {
                    index: records.len(),
                    reason: format!(
                        "v2 payload CRC32C mismatch (expected {expected_crc:#010x}, got {actual_crc:#010x})"
                    ),
                });
            }

            let rec = decode_cbor_exact(payload, records.len())?;
            if rec.prev_hash != expected_prev {
                return Err(WalError::CorruptInterior {
                    index: records.len(),
                    reason: "BLAKE3 prev_hash chain broken".into(),
                });
            }
            // Strictly enforce v2 hash inside a v2 WAL (no v1 downgrade!).
            if rec.compute_hash_v2() != rec.record_hash {
                return Err(WalError::CorruptInterior {
                    index: records.len(),
                    reason: "BLAKE3 v2 record_hash mismatch".into(),
                });
            }

            expected_prev = rec.record_hash;
            records.push(rec);
            offset = frame_end;
        } else {
            // Legacy v1 frame layout: [4B frame_len LE][4B payload_crc32c][payload]
            if frame_len > MAX_WAL_FRAME_LEN {
                return Err(WalError::CorruptInterior {
                    index: records.len(),
                    reason: format!(
                        "v1 WAL frame length {frame_len} exceeds max {MAX_WAL_FRAME_LEN}"
                    ),
                });
            }
            let expected_crc = u32::from_le_bytes(data[offset + 4..offset + 8].try_into().unwrap());
            let frame_end = offset
                .checked_add(8)
                .and_then(|v| v.checked_add(frame_len))
                .ok_or_else(|| WalError::CorruptInterior {
                    index: records.len(),
                    reason: "v1 WAL frame offset overflow".into(),
                })?;
            if frame_end > total_len {
                // LIN-03: Distinguish genuine torn tail from interior frame_len corruption (e.g. raw[2] ^= 0x01).
                if remaining > MAX_WAL_FRAME_LEN {
                    return Err(WalError::CorruptInterior {
                        index: records.len(),
                        reason: format!(
                            "v1 remaining tail ({remaining} bytes) exceeds max frame size"
                        ),
                    });
                }
                // If the bytes after the 8-byte header already decode as a complete StepLineageRecord
                // shorter than `frame_len`, the length header was corrupted mid-stream!
                let mut probe = Cursor::new(&data[offset + 8..]);
                if ciborium::from_reader::<StepLineageRecord, _>(&mut probe).is_ok()
                    && (probe.position() as usize) != frame_len
                {
                    return Err(WalError::CorruptInterior {
                        index: records.len(),
                        reason: format!(
                            "v1 corrupt frame_len ({frame_len}) disagrees with embedded CBOR record length ({})",
                            probe.position()
                        ),
                    });
                }
                // Torn payload at EOF
                return Ok((
                    WalReadResult {
                        records,
                        valid_bytes: offset as u64,
                        torn_tail_bytes: remaining as u64,
                        head_hash: expected_prev,
                    },
                    false,
                ));
            }

            let payload = &data[offset + 8..frame_end];
            let actual_crc = crc32c(0, payload);
            if actual_crc != expected_crc {
                if frame_end == total_len {
                    return Ok((
                        WalReadResult {
                            records,
                            valid_bytes: offset as u64,
                            torn_tail_bytes: remaining as u64,
                            head_hash: expected_prev,
                        },
                        false,
                    ));
                }
                return Err(WalError::CorruptInterior {
                    index: records.len(),
                    reason: format!(
                        "CRC32C mismatch (expected {expected_crc:#010x}, got {actual_crc:#010x})"
                    ),
                });
            }

            let rec = decode_cbor_exact(payload, records.len())?;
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
    }

    Ok((
        WalReadResult {
            records,
            valid_bytes: offset as u64,
            torn_tail_bytes: 0,
            head_hash: expected_prev,
        },
        is_v2,
    ))
}

/// Reads and verifies a WAL file (v2 or legacy v1). Cleanly detects a torn crash tail at EOF
/// while failing closed on any tampered interior record or header.
pub fn read_wal(path: &Path) -> Result<WalReadResult, WalError> {
    Ok(read_wal_detailed(path)?.0)
}

pub struct LineageWalWriter {
    path: PathBuf,
    file: File,
    head_hash: [u8; 32],
    count: usize,
    valid_bytes: u64,
    is_v2: bool,
    poisoned: bool,
    _lock: FileLock,
}

impl LineageWalWriter {
    pub fn open_or_create(path: impl AsRef<Path>) -> Result<Self, WalError> {
        let path = path.as_ref().to_path_buf();
        if let Some(parent) = path.parent() {
            if !parent.as_os_str().is_empty() {
                fs::create_dir_all(parent)?;
            }
        }
        let lock_path = path.with_extension("epwal.lock");
        let lock = FileLock::acquire_exclusive(&lock_path)?;

        let (parsed, existing_is_v2) = read_wal_detailed(&path)?;
        if parsed.torn_tail_bytes > 0 {
            // Quarantine torn tail bytes for forensic audit before truncating cleanly (BUG-11).
            if let Ok(full) = fs::read(&path) {
                let start = (parsed.valid_bytes as usize).min(full.len());
                if start < full.len() {
                    let bak_path = path.with_extension("epwal.torn.bak");
                    let _ = fs::write(&bak_path, &full[start..]);
                }
            }
            let f = OpenOptions::new().write(true).open(&path)?;
            f.set_len(parsed.valid_bytes)?;
            f.sync_all()?;
        }

        let mut file = OpenOptions::new()
            .create(true)
            .write(true)
            .append(true)
            .open(&path)?;

        let (is_v2, valid_bytes) = if parsed.valid_bytes == 0 {
            // Brand-new or empty WAL -> write v2 magic header
            if let Err(err) = file.write_all(WAL_V2_MAGIC) {
                let _ = file
                    .set_len(0)
                    .and_then(|_| file.sync_all())
                    .or_else(|_| {
                        let f = OpenOptions::new().write(true).open(&path)?;
                        f.set_len(0)?;
                        f.sync_all()
                    });
                return Err(WalError::Io(err));
            }
            file.sync_all()?;
            #[cfg(not(windows))]
            {
                let parent = match path.parent() {
                    Some(p) if !p.as_os_str().is_empty() => p,
                    _ => Path::new("."),
                };
                let dir = File::open(parent)?;
                dir.sync_all()?;
            }
            (true, WAL_V2_MAGIC.len() as u64)
        } else {
            // Preserve version of existing non-empty WAL so mixed-version files never occur
            (existing_is_v2, parsed.valid_bytes)
        };

        Ok(Self {
            path,
            file,
            head_hash: parsed.head_hash,
            count: parsed.records.len(),
            valid_bytes,
            is_v2,
            poisoned: false,
            _lock: lock,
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
        if self.poisoned {
            return Err(WalError::CorruptInterior {
                index: self.count,
                reason: "WAL writer is poisoned after an unrecoverable partial write".into(),
            });
        }
        if rec.doc_ids.len() != rec.doc_token_counts.len() {
            return Err(WalError::CorruptInterior {
                index: self.count,
                reason: format!(
                    "doc_ids.len() ({}) != doc_token_counts.len() ({})",
                    rec.doc_ids.len(),
                    rec.doc_token_counts.len()
                ),
            });
        }

        rec.prev_hash = self.head_hash;
        rec.record_hash = if self.is_v2 {
            rec.compute_hash_v2()
        } else {
            rec.compute_hash()
        };

        let mut payload = Vec::new();
        ciborium::into_writer(&rec, &mut payload).map_err(|e| WalError::Cbor(e.to_string()))?;
        if payload.len() > MAX_WAL_FRAME_LEN {
            return Err(WalError::CorruptInterior {
                index: self.count,
                reason: format!(
                    "WAL record payload size {} exceeds max frame length {}",
                    payload.len(),
                    MAX_WAL_FRAME_LEN
                ),
            });
        }
        let len_u32 = u32::try_from(payload.len()).map_err(|_| WalError::CorruptInterior {
            index: self.count,
            reason: format!("WAL record payload size {} overflows u32", payload.len()),
        })?;
        let len_bytes = len_u32.to_le_bytes();
        let payload_crc = crc32c(0, &payload);

        let frame = if self.is_v2 {
            let header_crc = crc32c(0, &len_bytes);
            let mut buf = Vec::with_capacity(12 + payload.len());
            buf.extend_from_slice(&len_bytes);
            buf.extend_from_slice(&header_crc.to_le_bytes());
            buf.extend_from_slice(&payload);
            buf.extend_from_slice(&payload_crc.to_le_bytes());
            buf
        } else {
            let mut buf = Vec::with_capacity(8 + payload.len());
            buf.extend_from_slice(&len_bytes);
            buf.extend_from_slice(&payload_crc.to_le_bytes());
            buf.extend_from_slice(&payload);
            buf
        };

        if let Err(write_err) = self.file.write_all(&frame) {
            let rollback_res = self
                .file
                .set_len(self.valid_bytes)
                .and_then(|_| self.file.sync_all())
                .or_else(|_| {
                    let f = OpenOptions::new().write(true).open(&self.path)?;
                    f.set_len(self.valid_bytes)?;
                    f.sync_all()
                });
            if rollback_res.is_err() {
                self.poisoned = true;
            }
            return Err(WalError::Io(write_err));
        }

        self.valid_bytes = self
            .valid_bytes
            .checked_add(frame.len() as u64)
            .ok_or_else(|| {
                self.poisoned = true;
                WalError::CorruptInterior {
                    index: self.count,
                    reason: "WAL valid_bytes offset overflow".into(),
                }
            })?;
        self.head_hash = rec.record_hash;
        self.count += 1;
        Ok(rec.record_hash)
    }

    pub fn sync(&mut self) -> Result<(), WalError> {
        if self.poisoned {
            return Err(WalError::CorruptInterior {
                index: self.count,
                reason: "WAL writer is poisoned after an unrecoverable partial write".into(),
            });
        }
        if let Err(e) = self.file.flush().and_then(|_| self.file.sync_data()) {
            self.poisoned = true;
            return Err(WalError::Io(e));
        }
        Ok(())
    }
}
