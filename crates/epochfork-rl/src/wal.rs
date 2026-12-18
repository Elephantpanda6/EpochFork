//! Policy-versioned BLAKE3-chained Rollout Write-Ahead Log (`.eprlw`)
//! with CRC32C-framed CBOR records, exclusive `FileLock` protection, and torn-tail recovery.

use crate::buffer::RolloutGroup;
use crate::RlError;
use blake3::Hasher;
use epochfork_core::debug::{check_failpoint, check_invariant, record_event};
use epochfork_core::{crc32c, FileLock};
use serde::{Deserialize, Serialize};
use std::fs::{self, File, OpenOptions};
use std::io::{Cursor, Read, Write};
use std::path::{Path, PathBuf};

/// Domain-separated 8-byte magic header for EpochFork RL rollout WAL files.
pub const EPRLW_MAGIC: [u8; 8] = *b"EPRLW\x01\x00\x00";

/// Initial `prev_hash` for sequence 0 in a rollout WAL chain.
pub const ROLLOUT_WAL_GENESIS_HASH: [u8; 32] = [0u8; 32];

/// Upper bound on a single CBOR rollout frame payload (32 MiB) to prevent OOM on corrupt headers.
pub const MAX_ROLLOUT_WAL_FRAME_LEN: usize = 32 * 1024 * 1024;

/// A single BLAKE3-chained rollout record stored in `.eprlw`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RolloutWalRecord {
    pub seq: u64,
    pub group: RolloutGroup,
    pub prev_hash: [u8; 32],
    pub record_hash: [u8; 32],
}

impl RolloutWalRecord {
    /// Computes the domain-separated BLAKE3 chain digest covering `prev_hash`, `seq`,
    /// and every field of `group` with explicit length prefixes.
    pub fn compute_hash(&self) -> [u8; 32] {
        let mut h = Hasher::new();
        h.update(b"epochfork.rl.wal.v1");
        h.update(&self.prev_hash);
        h.update(&self.seq.to_le_bytes());
        h.update(&self.group.content_blake3());
        *h.finalize().as_bytes()
    }
}

/// Output of reading and verifying a rollout WAL file.
#[derive(Debug, Clone)]
pub struct RolloutWalReadResult {
    pub records: Vec<RolloutWalRecord>,
    pub valid_bytes: u64,
    pub torn_tail_bytes: u64,
    pub head_hash: [u8; 32],
}

impl RolloutWalReadResult {
    /// Clones out the underlying [`RolloutGroup`] sequence in WAL order.
    pub fn groups(&self) -> Vec<RolloutGroup> {
        self.records.iter().map(|r| r.group.clone()).collect()
    }
}

fn lock_path_for(path: &Path) -> PathBuf {
    path.with_extension("eprlw.lock")
}

fn decode_cbor_exact(payload: &[u8], index: usize) -> Result<RolloutWalRecord, RlError> {
    let mut cur = Cursor::new(payload);
    let rec: RolloutWalRecord =
        ciborium::from_reader(&mut cur).map_err(|e| RlError::Cbor(e.to_string()))?;
    if cur.position() as usize != payload.len() {
        return Err(RlError::WalCorrupt {
            index,
            reason: format!(
                "trailing bytes inside rollout WAL CBOR frame ({} of {} bytes consumed)",
                cur.position(),
                payload.len()
            ),
        });
    }
    Ok(rec)
}

/// Reads and verifies a rollout WAL file, checking `EPRLW_MAGIC`, header/payload CRC32C,
/// exact CBOR decoding, monotonic `seq`, and the BLAKE3 hash chain.
///
/// Genuine torn crash tails at EOF are reported in `torn_tail_bytes`; any interior corruption
/// or hash-chain tampering fails closed with [`RlError::WalCorrupt`].
pub fn read_rollout_wal(path: impl AsRef<Path>) -> Result<RolloutWalReadResult, RlError> {
    let path = path.as_ref();
    if !path.exists() {
        return Ok(RolloutWalReadResult {
            records: Vec::new(),
            valid_bytes: 0,
            torn_tail_bytes: 0,
            head_hash: ROLLOUT_WAL_GENESIS_HASH,
        });
    }

    let mut data = Vec::new();
    File::open(path)?.read_to_end(&mut data)?;
    let total_len = data.len();

    if total_len == 0 {
        return Ok(RolloutWalReadResult {
            records: Vec::new(),
            valid_bytes: 0,
            torn_tail_bytes: 0,
            head_hash: ROLLOUT_WAL_GENESIS_HASH,
        });
    }

    if total_len < EPRLW_MAGIC.len() || data[..EPRLW_MAGIC.len()] != EPRLW_MAGIC {
        return Err(RlError::WalCorrupt {
            index: 0,
            reason: "invalid or truncated EPRLW magic header".into(),
        });
    }

    let mut records = Vec::new();
    let mut offset = EPRLW_MAGIC.len();
    let mut expected_prev = ROLLOUT_WAL_GENESIS_HASH;

    while offset < total_len {
        let remaining = total_len - offset;
        if remaining < 8 {
            return Ok(RolloutWalReadResult {
                records,
                valid_bytes: offset as u64,
                torn_tail_bytes: remaining as u64,
                head_hash: expected_prev,
            });
        }

        let len_bytes: [u8; 4] = [
            data[offset],
            data[offset + 1],
            data[offset + 2],
            data[offset + 3],
        ];
        let frame_len = u32::from_le_bytes(len_bytes) as usize;

        if frame_len == 0 {
            if data[offset..].iter().all(|&b| b == 0) {
                return Ok(RolloutWalReadResult {
                    records,
                    valid_bytes: offset as u64,
                    torn_tail_bytes: remaining as u64,
                    head_hash: expected_prev,
                });
            }
            return Err(RlError::WalCorrupt {
                index: records.len(),
                reason: "zero-length rollout WAL frame followed by non-zero bytes".into(),
            });
        }

        // Frame layout: [4B frame_len LE][4B header_crc32c][payload CBOR][4B payload_crc32c]
        let header_crc = u32::from_le_bytes([
            data[offset + 4],
            data[offset + 5],
            data[offset + 6],
            data[offset + 7],
        ]);
        let expected_hdr_crc = crc32c(0, &len_bytes);
        if header_crc != expected_hdr_crc {
            return Err(RlError::WalCorrupt {
                index: records.len(),
                reason: format!(
                    "frame header CRC32C mismatch (expected {expected_hdr_crc:#010x}, got {header_crc:#010x})"
                ),
            });
        }

        if frame_len > MAX_ROLLOUT_WAL_FRAME_LEN {
            return Err(RlError::WalCorrupt {
                index: records.len(),
                reason: format!(
                    "frame length {frame_len} exceeds maximum {MAX_ROLLOUT_WAL_FRAME_LEN}"
                ),
            });
        }

        let frame_end = offset
            .checked_add(12)
            .and_then(|v| v.checked_add(frame_len))
            .ok_or_else(|| RlError::WalCorrupt {
                index: records.len(),
                reason: "frame offset overflow".into(),
            })?;

        if frame_end > total_len {
            // Header CRC verified and length is bounded -> genuine torn crash tail at EOF.
            return Ok(RolloutWalReadResult {
                records,
                valid_bytes: offset as u64,
                torn_tail_bytes: remaining as u64,
                head_hash: expected_prev,
            });
        }

        let payload = &data[offset + 8..offset + 8 + frame_len];
        let crc_off = offset + 8 + frame_len;
        let expected_crc = u32::from_le_bytes([
            data[crc_off],
            data[crc_off + 1],
            data[crc_off + 2],
            data[crc_off + 3],
        ]);
        let actual_crc = crc32c(0, payload);
        if actual_crc != expected_crc {
            return Err(RlError::WalCorrupt {
                index: records.len(),
                reason: format!(
                    "payload CRC32C mismatch (expected {expected_crc:#010x}, got {actual_crc:#010x})"
                ),
            });
        }

        let rec = decode_cbor_exact(payload, records.len())?;
        let expected_seq = records.len() as u64;
        if rec.seq != expected_seq {
            return Err(RlError::WalCorrupt {
                index: records.len(),
                reason: format!(
                    "sequence mismatch (expected {expected_seq}, got {})",
                    rec.seq
                ),
            });
        }
        if rec.prev_hash != expected_prev {
            return Err(RlError::WalCorrupt {
                index: records.len(),
                reason: "BLAKE3 prev_hash chain broken".into(),
            });
        }
        let computed = rec.compute_hash();
        if computed != rec.record_hash {
            return Err(RlError::WalCorrupt {
                index: records.len(),
                reason: format!(
                    "BLAKE3 record_hash mismatch (expected {}, got {})",
                    hex::encode(rec.record_hash),
                    hex::encode(computed)
                ),
            });
        }

        expected_prev = rec.record_hash;
        records.push(rec);
        offset = frame_end;
    }

    Ok(RolloutWalReadResult {
        records,
        valid_bytes: offset as u64,
        torn_tail_bytes: 0,
        head_hash: expected_prev,
    })
}

/// Exclusive-locked, crash-safe writer for `.eprlw` policy-versioned rollout WAL files.
pub struct RolloutWalWriter {
    path: PathBuf,
    file: File,
    head_hash: [u8; 32],
    count: usize,
    valid_bytes: u64,
    poisoned: bool,
    _lock: FileLock,
}

impl RolloutWalWriter {
    /// Opens an existing rollout WAL (verifying integrity and truncating any torn EOF tail)
    /// or creates a fresh `.eprlw` file with `EPRLW_MAGIC` under an exclusive `.eprlw.lock`.
    pub fn open_or_create(path: impl AsRef<Path>) -> Result<Self, RlError> {
        let path = path.as_ref().to_path_buf();
        if let Some(parent) = path.parent() {
            if !parent.as_os_str().is_empty() {
                fs::create_dir_all(parent)?;
            }
        }

        let lock_path = lock_path_for(&path);
        let lock = FileLock::acquire_exclusive(&lock_path)?;

        let parsed = read_rollout_wal(&path)?;
        if parsed.torn_tail_bytes > 0 {
            if let Ok(full) = fs::read(&path) {
                let start = (parsed.valid_bytes as usize).min(full.len());
                if start < full.len() {
                    let bak_path = path.with_extension("eprlw.torn.bak");
                    let _ = fs::write(&bak_path, &full[start..]);
                }
            }
            let f = OpenOptions::new().write(true).open(&path)?;
            f.set_len(parsed.valid_bytes)?;
            f.sync_all()?;
            record_event(
                "rl.wal",
                "truncate_torn_tail",
                format!(
                    "path={} truncated_bytes={}",
                    path.display(),
                    parsed.torn_tail_bytes
                ),
                true,
            );
        }

        let mut file = OpenOptions::new()
            .create(true)
            .write(true)
            .append(true)
            .open(&path)?;

        let valid_bytes = if parsed.valid_bytes == 0 {
            if let Err(err) = file.write_all(&EPRLW_MAGIC) {
                let _ = file
                    .set_len(0)
                    .and_then(|_| file.sync_all())
                    .or_else(|_| {
                        let f = OpenOptions::new().write(true).open(&path)?;
                        f.set_len(0)?;
                        f.sync_all()
                    });
                return Err(RlError::Io(err));
            }
            file.sync_all()?;
            #[cfg(unix)]
            {
                let parent = match path.parent() {
                    Some(p) if !p.as_os_str().is_empty() => p,
                    _ => Path::new("."),
                };
                let dir = File::open(parent)?;
                dir.sync_all()?;
            }
            EPRLW_MAGIC.len() as u64
        } else {
            parsed.valid_bytes
        };

        record_event(
            "rl.wal",
            "open_or_create",
            format!(
                "path={} records={} valid_bytes={}",
                path.display(),
                parsed.records.len(),
                valid_bytes
            ),
            true,
        );

        Ok(Self {
            path,
            file,
            head_hash: parsed.head_hash,
            count: parsed.records.len(),
            valid_bytes,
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

    /// Appends a [`RolloutGroup`] to the BLAKE3-chained WAL and returns its new `record_hash`.
    ///
    /// Fires failpoint `"rl.wal.before_append"` before touching disk so callers can test
    /// atomic failure isolation.
    pub fn append(&mut self, group: &RolloutGroup) -> Result<[u8; 32], RlError> {
        check_failpoint("rl.wal.before_append").map_err(RlError::Failpoint)?;

        if self.poisoned {
            return Err(RlError::WalCorrupt {
                index: self.count,
                reason: "rollout WAL writer is poisoned after an unrecoverable write error".into(),
            });
        }

        let seq = self.count as u64;
        let mut rec = RolloutWalRecord {
            seq,
            group: group.clone(),
            prev_hash: self.head_hash,
            record_hash: ROLLOUT_WAL_GENESIS_HASH,
        };
        rec.record_hash = rec.compute_hash();

        check_invariant(
            "rl.wal",
            rec.record_hash != ROLLOUT_WAL_GENESIS_HASH,
            "computed rollout WAL record hash was unexpectedly all-zero",
        )
        .map_err(RlError::Invariant)?;

        let mut payload = Vec::new();
        ciborium::into_writer(&rec, &mut payload).map_err(|e| RlError::Cbor(e.to_string()))?;
        if payload.len() > MAX_ROLLOUT_WAL_FRAME_LEN {
            return Err(RlError::WalCorrupt {
                index: self.count,
                reason: format!(
                    "rollout WAL payload size {} exceeds max frame length {}",
                    payload.len(),
                    MAX_ROLLOUT_WAL_FRAME_LEN
                ),
            });
        }

        let len_u32 = u32::try_from(payload.len()).map_err(|_| RlError::WalCorrupt {
            index: self.count,
            reason: format!("rollout WAL payload size {} overflows u32", payload.len()),
        })?;
        let len_bytes = len_u32.to_le_bytes();
        let header_crc = crc32c(0, &len_bytes);
        let payload_crc = crc32c(0, &payload);

        let mut frame = Vec::with_capacity(12 + payload.len());
        frame.extend_from_slice(&len_bytes);
        frame.extend_from_slice(&header_crc.to_le_bytes());
        frame.extend_from_slice(&payload);
        frame.extend_from_slice(&payload_crc.to_le_bytes());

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
            return Err(RlError::Io(write_err));
        }

        self.valid_bytes = self
            .valid_bytes
            .checked_add(frame.len() as u64)
            .ok_or_else(|| {
                self.poisoned = true;
                RlError::WalCorrupt {
                    index: self.count,
                    reason: "rollout WAL valid_bytes offset overflow".into(),
                }
            })?;
        self.head_hash = rec.record_hash;
        self.count += 1;

        record_event(
            "rl.wal",
            "append",
            format!(
                "seq={} group_id={} ckpt_step={} bytes={}",
                seq,
                group.group_id,
                group.policy_ckpt_step,
                frame.len()
            ),
            true,
        );
        Ok(rec.record_hash)
    }

    /// Flushes and `sync_data`s all appended rollout frames to durable storage.
    pub fn sync(&mut self) -> Result<(), RlError> {
        if self.poisoned {
            return Err(RlError::WalCorrupt {
                index: self.count,
                reason: "rollout WAL writer is poisoned after an unrecoverable write error".into(),
            });
        }
        if let Err(err) = self.file.flush().and_then(|_| self.file.sync_data()) {
            self.poisoned = true;
            return Err(RlError::Io(err));
        }
        record_event(
            "rl.wal",
            "sync",
            format!("records={} valid_bytes={}", self.count, self.valid_bytes),
            true,
        );
        Ok(())
    }
}
