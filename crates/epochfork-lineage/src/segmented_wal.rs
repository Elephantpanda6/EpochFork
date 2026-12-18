//! 64 MiB Segmented `EPWALv2` Write-Ahead Log (`seg_XXXXXXXX.epwal2`) + Sparse `.epidx` Step Index.
//!
//! Designed for billion-step / multi-terabyte training runs without loading the full WAL into RAM:
//! - Automatic segment rotation (`seg_00000000.epwal2`, `seg_00000001.epwal2`, ...) with continuous
//!   BLAKE3 hash chaining anchored in every segment header (`base_prev_hash`).
//! - Fixed-size 56-byte CRC32C-protected sparse index records (`steps.epidx`) enabling true
//!   `O(log N)` on-disk binary search via `SegmentedWalReader::seek_step`.
//! - Batched group-commit (`append_batch`) minimizing `fsync` overhead under high micro-batch rates.
//! - Exclusive `FileLock` writer coordination, torn-tail quarantine on the final segment, and
//!   fail-closed CRC32C + BLAKE3 v2 chain verification across segment boundaries.

use crate::wal::{StepLineageRecord, WalError, GENESIS_HASH, MAX_WAL_FRAME_LEN};
use epochfork_core::debug::{check_failpoint, check_invariant, debug_config, record_event};
use epochfork_core::{atomic_write_bytes, crc32c, FileLock};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeSet, HashSet};
use std::fs::{self, File, OpenOptions};
use std::io::{BufReader, Cursor, Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

/// Binary magic header for segmented `EPWALv2` segment files (`seg_XXXXXXXX.epwal2`).
pub const EPWAL2_SEG_MAGIC: [u8; 8] = *b"EPWAL\x02\x00\x00";

/// Binary magic header for sparse `.epidx` step index files (`steps.epidx`).
pub const EPIDX_MAGIC: [u8; 8] = *b"EPIDX\x01\x00\x00";

/// Default maximum segment size (64 MiB).
pub const DEFAULT_SEGMENT_MAX_BYTES: u64 = 64 * 1024 * 1024;

/// Maximum permitted segment size (16 GiB sanity cap).
pub const MAX_SEGMENT_MAX_BYTES: u64 = 16 * 1024 * 1024 * 1024;

/// Minimum permitted segment size (must exceed segment header + minimal frame).
pub const MIN_SEGMENT_MAX_BYTES: u64 = 128;

/// Segment header size: 8B magic + 4B segment_id + 32B base_prev_hash + 4B header_crc32c.
pub const SEGMENT_HEADER_LEN: usize = 48;

/// Index header size: 8B magic + 4B entry_size + 4B header_crc32c.
pub const EPIDX_HEADER_LEN: usize = 16;

/// Fixed sparse index entry size: 8B step + 4B segment_id + 8B byte_offset + 32B record_hash + 4B crc32c.
pub const EPIDX_ENTRY_LEN: usize = 56;

const INDEX_FILE_NAME: &str = "steps.epidx";
const LOCK_FILE_NAME: &str = ".wal.lock";

/// Configuration for `SegmentedWalWriter`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SegmentedWalConfig {
    /// Maximum byte size per `.epwal2` segment before rotating (default: 64 MiB).
    pub segment_max_bytes: u64,
    /// Emit one sparse `.epidx` entry every `index_stride_records` records (default: 64).
    pub index_stride_records: u32,
    /// Maximum records grouped into a single write + fsync batch (default: 32).
    pub group_commit_max_batch: usize,
    /// Maximum elapsed milliseconds before an unflushed single-record `append` auto-syncs (default: 10 ms).
    pub group_commit_flush_ms: u64,
}

impl Default for SegmentedWalConfig {
    fn default() -> Self {
        Self {
            segment_max_bytes: DEFAULT_SEGMENT_MAX_BYTES,
            index_stride_records: 64,
            group_commit_max_batch: 32,
            group_commit_flush_ms: 10,
        }
    }
}

impl SegmentedWalConfig {
    /// Validates all configuration bounds before opening or creating a segmented WAL.
    pub fn validate(&self) -> Result<(), WalError> {
        if self.segment_max_bytes < MIN_SEGMENT_MAX_BYTES {
            return Err(invalid_input(format!(
                "segment_max_bytes ({}) must be >= {MIN_SEGMENT_MAX_BYTES}",
                self.segment_max_bytes
            )));
        }
        if self.segment_max_bytes > MAX_SEGMENT_MAX_BYTES {
            return Err(invalid_input(format!(
                "segment_max_bytes ({}) exceeds max {MAX_SEGMENT_MAX_BYTES}",
                self.segment_max_bytes
            )));
        }
        if self.index_stride_records == 0 {
            return Err(invalid_input(
                "index_stride_records must be >= 1".to_string(),
            ));
        }
        if self.group_commit_max_batch == 0 {
            return Err(invalid_input(
                "group_commit_max_batch must be >= 1".to_string(),
            ));
        }
        if self.group_commit_flush_ms > 60_000 {
            return Err(invalid_input(format!(
                "group_commit_flush_ms ({}) exceeds max 60000 ms",
                self.group_commit_flush_ms
            )));
        }
        Ok(())
    }
}

/// Fixed-size sparse index entry persisted in `steps.epidx`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct SparseIndexEntry {
    pub step: u64,
    pub segment_id: u32,
    pub byte_offset: u64,
    pub record_hash: [u8; 32],
}

impl SparseIndexEntry {
    fn encode(&self) -> [u8; EPIDX_ENTRY_LEN] {
        let mut buf = [0u8; EPIDX_ENTRY_LEN];
        buf[0..8].copy_from_slice(&self.step.to_le_bytes());
        buf[8..12].copy_from_slice(&self.segment_id.to_le_bytes());
        buf[12..20].copy_from_slice(&self.byte_offset.to_le_bytes());
        buf[20..52].copy_from_slice(&self.record_hash);
        let crc = crc32c(0, &buf[0..52]);
        buf[52..56].copy_from_slice(&crc.to_le_bytes());
        buf
    }

    fn decode(buf: &[u8; EPIDX_ENTRY_LEN], entry_idx: u64) -> Result<Self, WalError> {
        let expected_crc = u32::from_le_bytes(buf[52..56].try_into().unwrap());
        let actual_crc = crc32c(0, &buf[0..52]);
        if actual_crc != expected_crc {
            return Err(WalError::CorruptInterior {
                index: entry_idx as usize,
                reason: format!(
                    "sparse index entry {entry_idx} CRC32C mismatch (expected {expected_crc:#010x}, got {actual_crc:#010x})"
                ),
            });
        }
        let step = u64::from_le_bytes(buf[0..8].try_into().unwrap());
        let segment_id = u32::from_le_bytes(buf[8..12].try_into().unwrap());
        let byte_offset = u64::from_le_bytes(buf[12..20].try_into().unwrap());
        let mut record_hash = [0u8; 32];
        record_hash.copy_from_slice(&buf[20..52]);
        if byte_offset < SEGMENT_HEADER_LEN as u64 {
            return Err(WalError::CorruptInterior {
                index: entry_idx as usize,
                reason: format!(
                    "sparse index entry {entry_idx} byte_offset {byte_offset} precedes segment header"
                ),
            });
        }
        Ok(Self {
            step,
            segment_id,
            byte_offset,
            record_hash,
        })
    }
}

/// Verification summary returned by `SegmentedWalReader::verify_all_segments`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SegmentedWalSummary {
    pub segment_count: u32,
    pub record_count: u64,
    pub head_hash: [u8; 32],
    pub first_step: Option<u64>,
    pub last_step: Option<u64>,
    pub torn_tail_bytes: u64,
}

fn invalid_input(msg: String) -> WalError {
    WalError::Io(std::io::Error::new(std::io::ErrorKind::InvalidInput, msg))
}

fn other_io_err(msg: String) -> WalError {
    WalError::Io(std::io::Error::new(std::io::ErrorKind::Other, msg))
}

/// Formats the canonical filename for segment `segment_id`.
pub fn segment_file_name(segment_id: u32) -> String {
    format!("seg_{segment_id:08}.epwal2")
}

/// Formats the canonical path for segment `segment_id` inside `dir`.
pub fn segment_path(dir: &Path, segment_id: u32) -> PathBuf {
    dir.join(segment_file_name(segment_id))
}

/// Returns the canonical sparse index path (`steps.epidx`) inside `dir`.
pub fn index_path(dir: &Path) -> PathBuf {
    dir.join(INDEX_FILE_NAME)
}

fn encode_segment_header(segment_id: u32, base_prev_hash: [u8; 32]) -> [u8; SEGMENT_HEADER_LEN] {
    let mut hdr = [0u8; SEGMENT_HEADER_LEN];
    hdr[0..8].copy_from_slice(&EPWAL2_SEG_MAGIC);
    hdr[8..12].copy_from_slice(&segment_id.to_le_bytes());
    hdr[12..44].copy_from_slice(&base_prev_hash);
    let crc = crc32c(0, &hdr[0..44]);
    hdr[44..48].copy_from_slice(&crc.to_le_bytes());
    hdr
}

fn decode_segment_header(
    hdr: &[u8; SEGMENT_HEADER_LEN],
    expected_seg_id: u32,
) -> Result<[u8; 32], WalError> {
    if hdr[0..8] != EPWAL2_SEG_MAGIC {
        return Err(WalError::CorruptInterior {
            index: 0,
            reason: format!(
                "segment {expected_seg_id} magic mismatch (got {:?})",
                &hdr[0..8]
            ),
        });
    }
    let expected_crc = u32::from_le_bytes(hdr[44..48].try_into().unwrap());
    let actual_crc = crc32c(0, &hdr[0..44]);
    if actual_crc != expected_crc {
        return Err(WalError::CorruptInterior {
            index: 0,
            reason: format!(
                "segment {expected_seg_id} header CRC32C mismatch (expected {expected_crc:#010x}, got {actual_crc:#010x})"
            ),
        });
    }
    let segment_id = u32::from_le_bytes(hdr[8..12].try_into().unwrap());
    if segment_id != expected_seg_id {
        return Err(WalError::CorruptInterior {
            index: 0,
            reason: format!(
                "segment header id {segment_id} does not match expected {expected_seg_id}"
            ),
        });
    }
    let mut base_prev_hash = [0u8; 32];
    base_prev_hash.copy_from_slice(&hdr[12..44]);
    Ok(base_prev_hash)
}

fn encode_index_header() -> [u8; EPIDX_HEADER_LEN] {
    let mut hdr = [0u8; EPIDX_HEADER_LEN];
    hdr[0..8].copy_from_slice(&EPIDX_MAGIC);
    hdr[8..12].copy_from_slice(&(EPIDX_ENTRY_LEN as u32).to_le_bytes());
    let crc = crc32c(0, &hdr[0..12]);
    hdr[12..16].copy_from_slice(&crc.to_le_bytes());
    hdr
}

fn verify_index_header(hdr: &[u8; EPIDX_HEADER_LEN]) -> Result<(), WalError> {
    if hdr[0..8] != EPIDX_MAGIC {
        return Err(WalError::CorruptInterior {
            index: 0,
            reason: format!("sparse index magic mismatch (got {:?})", &hdr[0..8]),
        });
    }
    let entry_len = u32::from_le_bytes(hdr[8..12].try_into().unwrap()) as usize;
    if entry_len != EPIDX_ENTRY_LEN {
        return Err(WalError::CorruptInterior {
            index: 0,
            reason: format!(
                "sparse index entry size {entry_len} != expected {EPIDX_ENTRY_LEN}"
            ),
        });
    }
    let expected_crc = u32::from_le_bytes(hdr[12..16].try_into().unwrap());
    let actual_crc = crc32c(0, &hdr[0..12]);
    if actual_crc != expected_crc {
        return Err(WalError::CorruptInterior {
            index: 0,
            reason: format!(
                "sparse index header CRC32C mismatch (expected {expected_crc:#010x}, got {actual_crc:#010x})"
            ),
        });
    }
    Ok(())
}

fn decode_cbor_exact(payload: &[u8], index: usize) -> Result<StepLineageRecord, WalError> {
    let mut cur = Cursor::new(payload);
    let rec: StepLineageRecord =
        ciborium::from_reader(&mut cur).map_err(|e| WalError::Cbor(e.to_string()))?;
    if cur.position() as usize != payload.len() {
        return Err(WalError::CorruptInterior {
            index,
            reason: format!(
                "trailing bytes inside segmented WAL CBOR ({} of {} bytes consumed)",
                cur.position(),
                payload.len()
            ),
        });
    }
    Ok(rec)
}

fn encode_frame(rec: &StepLineageRecord, global_index: usize) -> Result<Vec<u8>, WalError> {
    let mut payload = Vec::new();
    ciborium::into_writer(rec, &mut payload).map_err(|e| WalError::Cbor(e.to_string()))?;
    if payload.len() > MAX_WAL_FRAME_LEN {
        return Err(WalError::CorruptInterior {
            index: global_index,
            reason: format!(
                "WAL record payload size {} exceeds max frame length {MAX_WAL_FRAME_LEN}",
                payload.len()
            ),
        });
    }
    let len_u32 = u32::try_from(payload.len()).map_err(|_| WalError::CorruptInterior {
        index: global_index,
        reason: format!("WAL record payload size {} overflows u32", payload.len()),
    })?;
    let len_bytes = len_u32.to_le_bytes();
    let hdr_crc = crc32c(0, &len_bytes);
    let payload_crc = crc32c(0, &payload);

    let mut frame = Vec::with_capacity(12 + payload.len());
    frame.extend_from_slice(&len_bytes);
    frame.extend_from_slice(&hdr_crc.to_le_bytes());
    frame.extend_from_slice(&payload);
    frame.extend_from_slice(&payload_crc.to_le_bytes());
    Ok(frame)
}

enum NextFrame {
    Record {
        record: StepLineageRecord,
        frame_offset: u64,
        frame_bytes: u64,
    },
    Eof,
    TornTail {
        valid_bytes: u64,
        torn_bytes: u64,
    },
}

/// Reads a single v2 frame from a streaming `BufReader<File>` positioned at `offset`.
fn read_next_frame(
    reader: &mut BufReader<File>,
    offset: u64,
    file_len: u64,
    allow_torn_tail: bool,
    record_index: usize,
) -> Result<NextFrame, WalError> {
    if offset >= file_len {
        return Ok(NextFrame::Eof);
    }
    let remaining = file_len - offset;
    if remaining < 8 {
        if allow_torn_tail {
            return Ok(NextFrame::TornTail {
                valid_bytes: offset,
                torn_bytes: remaining,
            });
        }
        return Err(WalError::CorruptInterior {
            index: record_index,
            reason: format!(
                "truncated frame header ({remaining} bytes) in non-final segment"
            ),
        });
    }

    let mut hdr = [0u8; 8];
    reader.read_exact(&mut hdr)?;
    let len_bytes: [u8; 4] = hdr[0..4].try_into().unwrap();
    let frame_len = u32::from_le_bytes(len_bytes) as usize;

    if frame_len == 0 {
        let mut tail = Vec::with_capacity((remaining - 8).min(65536) as usize);
        reader.read_to_end(&mut tail)?;
        if allow_torn_tail && hdr[4..8].iter().all(|&b| b == 0) && tail.iter().all(|&b| b == 0) {
            return Ok(NextFrame::TornTail {
                valid_bytes: offset,
                torn_bytes: remaining,
            });
        }
        return Err(WalError::CorruptInterior {
            index: record_index,
            reason: "zero-length WAL frame followed by non-zero data".into(),
        });
    }

    let header_crc = u32::from_le_bytes(hdr[4..8].try_into().unwrap());
    let expected_hdr_crc = crc32c(0, &len_bytes);
    if header_crc != expected_hdr_crc {
        return Err(WalError::CorruptInterior {
            index: record_index,
            reason: format!(
                "v2 frame header CRC32C mismatch (expected {expected_hdr_crc:#010x}, got {header_crc:#010x})"
            ),
        });
    }
    if frame_len > MAX_WAL_FRAME_LEN {
        return Err(WalError::CorruptInterior {
            index: record_index,
            reason: format!(
                "v2 WAL frame length {frame_len} exceeds max {MAX_WAL_FRAME_LEN}"
            ),
        });
    }

    let frame_total = 12u64
        .checked_add(frame_len as u64)
        .ok_or_else(|| WalError::CorruptInterior {
            index: record_index,
            reason: "v2 WAL frame size overflow".into(),
        })?;
    let frame_end = offset
        .checked_add(frame_total)
        .ok_or_else(|| WalError::CorruptInterior {
            index: record_index,
            reason: "v2 WAL frame offset overflow".into(),
        })?;

    if frame_end > file_len {
        if allow_torn_tail {
            return Ok(NextFrame::TornTail {
                valid_bytes: offset,
                torn_bytes: remaining,
            });
        }
        return Err(WalError::CorruptInterior {
            index: record_index,
            reason: format!(
                "truncated frame payload in non-final segment (need {frame_total} bytes, have {remaining})"
            ),
        });
    }

    let mut payload = vec![0u8; frame_len];
    reader.read_exact(&mut payload)?;
    let mut crc_bytes = [0u8; 4];
    reader.read_exact(&mut crc_bytes)?;
    let expected_crc = u32::from_le_bytes(crc_bytes);
    let actual_crc = crc32c(0, &payload);
    if actual_crc != expected_crc {
        return Err(WalError::CorruptInterior {
            index: record_index,
            reason: format!(
                "v2 payload CRC32C mismatch (expected {expected_crc:#010x}, got {actual_crc:#010x})"
            ),
        });
    }

    let rec = decode_cbor_exact(&payload, record_index)?;
    Ok(NextFrame::Record {
        record: rec,
        frame_offset: offset,
        frame_bytes: frame_total,
    })
}

fn discover_segments(dir: &Path) -> Result<Vec<(u32, PathBuf)>, WalError> {
    if !dir.exists() {
        return Ok(Vec::new());
    }
    let mut segs = Vec::new();
    for entry in fs::read_dir(dir)? {
        let entry = entry?;
        if !entry.file_type()?.is_file() {
            continue;
        }
        let fname = entry.file_name().to_string_lossy().to_string();
        if let Some(rest) = fname
            .strip_prefix("seg_")
            .and_then(|s| s.strip_suffix(".epwal2"))
        {
            if let Ok(seg_id) = rest.parse::<u32>() {
                if fname == segment_file_name(seg_id) {
                    segs.push((seg_id, entry.path()));
                }
            }
        }
    }
    segs.sort_by_key(|(id, _)| *id);

    // Ensure contiguous segment IDs 0..N (no missing or deleted interior segments!).
    for (expected, (actual, _)) in segs.iter().enumerate() {
        if *actual != expected as u32 {
            return Err(WalError::CorruptInterior {
                index: expected,
                reason: format!(
                    "missing WAL segment: expected seg_{expected:08}.epwal2, found seg_{actual:08}.epwal2"
                ),
            });
        }
    }
    Ok(segs)
}

#[cfg(not(windows))]
fn sync_parent_dir(dir: &Path) -> Result<(), WalError> {
    let target = if dir.as_os_str().is_empty() {
        Path::new(".")
    } else {
        dir
    };
    let d = File::open(target)?;
    d.sync_all()?;
    Ok(())
}

#[cfg(windows)]
fn sync_parent_dir(_dir: &Path) -> Result<(), WalError> {
    Ok(())
}

struct RecoveredState {
    current_seg_id: u32,
    current_seg_bytes: u64,
    current_seg_records: u64,
    total_records: u64,
    head_hash: [u8; 32],
    expected_index: Vec<SparseIndexEntry>,
    torn_tail_bytes: u64,
}

fn scan_and_recover_segments(
    segs: &[(u32, PathBuf)],
    index_stride: u32,
) -> Result<RecoveredState, WalError> {
    let mut expected_prev = GENESIS_HASH;
    let mut total_records = 0u64;
    let mut last_seg_id = 0u32;
    let mut last_seg_bytes = SEGMENT_HEADER_LEN as u64;
    let mut last_seg_records = 0u64;
    let mut torn_tail_bytes = 0u64;
    let mut expected_index = Vec::new();
    let stride = u64::from(index_stride.max(1));

    for (pos, (seg_id, path)) in segs.iter().enumerate() {
        let is_last = pos + 1 == segs.len();
        let file = File::open(path)?;
        let file_len = file.metadata()?.len();
        if file_len < SEGMENT_HEADER_LEN as u64 {
            return Err(WalError::CorruptInterior {
                index: total_records as usize,
                reason: format!(
                    "segment {seg_id} truncated header ({file_len} < {SEGMENT_HEADER_LEN} bytes)"
                ),
            });
        }

        let mut reader = BufReader::new(file);
        let mut hdr_buf = [0u8; SEGMENT_HEADER_LEN];
        reader.read_exact(&mut hdr_buf)?;
        let base_prev_hash = decode_segment_header(&hdr_buf, *seg_id)?;
        if base_prev_hash != expected_prev {
            return Err(WalError::CorruptInterior {
                index: total_records as usize,
                reason: format!(
                    "segment {seg_id} base_prev_hash breaks cross-segment BLAKE3 chain"
                ),
            });
        }

        let mut offset = SEGMENT_HEADER_LEN as u64;
        let mut seg_records = 0u64;
        loop {
            match read_next_frame(
                &mut reader,
                offset,
                file_len,
                is_last,
                total_records as usize,
            )? {
                NextFrame::Eof => break,
                NextFrame::TornTail {
                    valid_bytes,
                    torn_bytes,
                } => {
                    offset = valid_bytes;
                    torn_tail_bytes = torn_bytes;
                    break;
                }
                NextFrame::Record {
                    record,
                    frame_offset,
                    frame_bytes,
                } => {
                    if record.prev_hash != expected_prev {
                        return Err(WalError::CorruptInterior {
                            index: total_records as usize,
                            reason: format!(
                                "BLAKE3 prev_hash chain broken in segment {seg_id} at record {total_records}"
                            ),
                        });
                    }
                    if record.compute_hash_v2() != record.record_hash {
                        return Err(WalError::CorruptInterior {
                            index: total_records as usize,
                            reason: format!(
                                "BLAKE3 v2 record_hash mismatch in segment {seg_id} at record {total_records}"
                            ),
                        });
                    }
                    if total_records % stride == 0 {
                        expected_index.push(SparseIndexEntry {
                            step: record.step,
                            segment_id: *seg_id,
                            byte_offset: frame_offset,
                            record_hash: record.record_hash,
                        });
                    }
                    expected_prev = record.record_hash;
                    total_records += 1;
                    seg_records += 1;
                    offset = frame_offset + frame_bytes;
                }
            }
        }

        last_seg_id = *seg_id;
        last_seg_bytes = offset;
        last_seg_records = seg_records;
    }

    Ok(RecoveredState {
        current_seg_id: last_seg_id,
        current_seg_bytes: last_seg_bytes,
        current_seg_records: last_seg_records,
        total_records,
        head_hash: expected_prev,
        expected_index,
        torn_tail_bytes,
    })
}

fn write_full_index_atomic(idx_path: &Path, entries: &[SparseIndexEntry]) -> Result<u64, WalError> {
    let mut bytes = Vec::with_capacity(EPIDX_HEADER_LEN + entries.len() * EPIDX_ENTRY_LEN);
    bytes.extend_from_slice(&encode_index_header());
    for entry in entries {
        bytes.extend_from_slice(&entry.encode());
    }
    atomic_write_bytes(idx_path, &bytes)?;
    Ok(bytes.len() as u64)
}

/// Exclusive-locked writer for segmented `EPWALv2` WALs with sparse `.epidx` indexing and
/// batched group-commit.
pub struct SegmentedWalWriter {
    dir: PathBuf,
    config: SegmentedWalConfig,
    current_seg_id: u32,
    current_seg_file: File,
    current_seg_bytes: u64,
    current_seg_records: u64,
    index_file: File,
    index_valid_bytes: u64,
    index_entry_count: u64,
    total_records: u64,
    head_hash: [u8; 32],
    pending_unflushed: usize,
    last_flush: Instant,
    poisoned: bool,
    _lock: FileLock,
}

impl SegmentedWalWriter {
    /// Opens an existing segmented WAL directory (verifying integrity, recovering any torn tail
    /// on the last segment, and reconciling `steps.epidx`) or initializes segment 0 if empty.
    pub fn open_or_create(
        dir: impl AsRef<Path>,
        config: SegmentedWalConfig,
    ) -> Result<Self, WalError> {
        config.validate()?;
        let dir = dir.as_ref().to_path_buf();
        fs::create_dir_all(&dir)?;

        let lock = FileLock::acquire_exclusive(&dir.join(LOCK_FILE_NAME))?;
        let segs = discover_segments(&dir)?;
        let idx_path = index_path(&dir);

        if segs.is_empty() {
            let seg0_path = segment_path(&dir, 0);
            {
                let mut init_file = OpenOptions::new()
                    .create(true)
                    .truncate(true)
                    .write(true)
                    .open(&seg0_path)?;
                let hdr = encode_segment_header(0, GENESIS_HASH);
                init_file.write_all(&hdr)?;
                init_file.sync_all()?;
            }
            let seg_file = OpenOptions::new().write(true).append(true).open(&seg0_path)?;

            let index_valid_bytes = write_full_index_atomic(&idx_path, &[])?;
            let index_file = OpenOptions::new().write(true).append(true).open(&idx_path)?;
            sync_parent_dir(&dir)?;

            record_event(
                "lineage_v2",
                "wal.create",
                format!("initialized segmented WAL at {}", dir.display()),
                true,
            );

            return Ok(Self {
                dir,
                config,
                current_seg_id: 0,
                current_seg_file: seg_file,
                current_seg_bytes: SEGMENT_HEADER_LEN as u64,
                current_seg_records: 0,
                index_file,
                index_valid_bytes,
                index_entry_count: 0,
                total_records: 0,
                head_hash: GENESIS_HASH,
                pending_unflushed: 0,
                last_flush: Instant::now(),
                poisoned: false,
                _lock: lock,
            });
        }

        let recovered = scan_and_recover_segments(&segs, config.index_stride_records)?;
        let last_seg_path = segment_path(&dir, recovered.current_seg_id);

        if recovered.torn_tail_bytes > 0 {
            if let Ok(full) = fs::read(&last_seg_path) {
                let start = (recovered.current_seg_bytes as usize).min(full.len());
                if start < full.len() {
                    let bak_path = dir.join(format!(
                        "seg_{:08}.epwal2.torn.bak",
                        recovered.current_seg_id
                    ));
                    let _ = fs::write(&bak_path, &full[start..]);
                }
            }
            let f = OpenOptions::new().write(true).open(&last_seg_path)?;
            f.set_len(recovered.current_seg_bytes)?;
            f.sync_all()?;
            record_event(
                "lineage_v2",
                "wal.recover_torn_tail",
                format!(
                    "truncated {} torn bytes on seg_{:08}.epwal2",
                    recovered.torn_tail_bytes, recovered.current_seg_id
                ),
                true,
            );
        }

        // Reconcile sparse index against verified segments so `.epidx` is always exact.
        let expected_idx_len =
            (EPIDX_HEADER_LEN + recovered.expected_index.len() * EPIDX_ENTRY_LEN) as u64;
        let exact_len_ok = fs::metadata(&idx_path)
            .map(|m| m.len() == expected_idx_len)
            .unwrap_or(false);
        let index_matches = exact_len_ok
            && SegmentedWalReader::open(&dir)
                .and_then(|r| r.read_index_entries())
                .map(|existing| existing == recovered.expected_index)
                .unwrap_or(false);

        let index_valid_bytes = if index_matches {
            expected_idx_len
        } else {
            write_full_index_atomic(&idx_path, &recovered.expected_index)?
        };

        let current_seg_file = OpenOptions::new()
            .write(true)
            .append(true)
            .open(&last_seg_path)?;
        let index_file = OpenOptions::new().write(true).append(true).open(&idx_path)?;

        Ok(Self {
            dir,
            config,
            current_seg_id: recovered.current_seg_id,
            current_seg_file,
            current_seg_bytes: recovered.current_seg_bytes,
            current_seg_records: recovered.current_seg_records,
            index_file,
            index_valid_bytes,
            index_entry_count: recovered.expected_index.len() as u64,
            total_records: recovered.total_records,
            head_hash: recovered.head_hash,
            pending_unflushed: 0,
            last_flush: Instant::now(),
            poisoned: false,
            _lock: lock,
        })
    }

    pub fn dir(&self) -> &Path {
        &self.dir
    }

    pub fn config(&self) -> &SegmentedWalConfig {
        &self.config
    }

    pub fn head_hash(&self) -> [u8; 32] {
        self.head_hash
    }

    pub fn record_count(&self) -> u64 {
        self.total_records
    }

    pub fn current_segment_id(&self) -> u32 {
        self.current_seg_id
    }

    pub fn segment_count(&self) -> u32 {
        self.current_seg_id + 1
    }

    pub fn index_entry_count(&self) -> u64 {
        self.index_entry_count
    }

    fn ensure_not_poisoned(&self) -> Result<(), WalError> {
        if self.poisoned {
            return Err(WalError::CorruptInterior {
                index: self.total_records as usize,
                reason: "segmented WAL writer is poisoned after an unrecoverable partial write"
                    .into(),
            });
        }
        Ok(())
    }

    fn rotate_segment(&mut self) -> Result<(), WalError> {
        check_failpoint("lineage_v2.wal.rotate").map_err(other_io_err)?;

        let next_seg_id = self
            .current_seg_id
            .checked_add(1)
            .ok_or_else(|| other_io_err("segment_id overflow".into()))?;

        // Flush and sync current segment before switching to the new segment.
        self.current_seg_file.flush()?;
        self.current_seg_file.sync_data()?;

        let next_path = segment_path(&self.dir, next_seg_id);
        let mut next_file = OpenOptions::new()
            .create(true)
            .truncate(true)
            .write(true)
            .open(&next_path)?;
        let hdr = encode_segment_header(next_seg_id, self.head_hash);
        if let Err(err) = next_file.write_all(&hdr).and_then(|_| next_file.sync_all()) {
            let _ = fs::remove_file(&next_path);
            return Err(WalError::Io(err));
        }
        sync_parent_dir(&self.dir)?;

        // Re-open in append mode for uniform writes.
        let append_file = OpenOptions::new().write(true).append(true).open(&next_path)?;
        self.current_seg_file = append_file;
        self.current_seg_id = next_seg_id;
        self.current_seg_bytes = SEGMENT_HEADER_LEN as u64;
        self.current_seg_records = 0;

        if debug_config().traces_subsystem("lineage_v2") {
            record_event(
                "lineage_v2",
                "wal.rotate",
                format!(
                    "rotated to {} base_prev_hash={}",
                    segment_file_name(next_seg_id),
                    hex::encode(self.head_hash)
                ),
                true,
            );
        } else {
            record_event(
                "lineage_v2",
                "wal.rotate",
                format!("rotated to {}", segment_file_name(next_seg_id)),
                true,
            );
        }

        Ok(())
    }

    fn write_segment_chunk(&mut self, buf: &[u8]) -> Result<(), WalError> {
        if buf.is_empty() {
            return Ok(());
        }
        if let Err(write_err) = self.current_seg_file.write_all(buf) {
            let seg_path = segment_path(&self.dir, self.current_seg_id);
            let rollback_res = self
                .current_seg_file
                .set_len(self.current_seg_bytes)
                .and_then(|_| self.current_seg_file.sync_all())
                .or_else(|_| {
                    let f = OpenOptions::new().write(true).open(&seg_path)?;
                    f.set_len(self.current_seg_bytes)?;
                    f.sync_all()
                });
            if rollback_res.is_err() {
                self.poisoned = true;
            }
            return Err(WalError::Io(write_err));
        }
        Ok(())
    }

    fn write_index_chunk(&mut self, buf: &[u8], added_entries: u64) -> Result<(), WalError> {
        if buf.is_empty() {
            return Ok(());
        }
        if let Err(write_err) = self.index_file.write_all(buf) {
            let idx_path = index_path(&self.dir);
            let rollback_res = self
                .index_file
                .set_len(self.index_valid_bytes)
                .and_then(|_| self.index_file.sync_all())
                .or_else(|_| {
                    let f = OpenOptions::new().write(true).open(&idx_path)?;
                    f.set_len(self.index_valid_bytes)?;
                    f.sync_all()
                });
            if rollback_res.is_err() {
                self.poisoned = true;
            }
            return Err(WalError::Io(write_err));
        }
        self.index_valid_bytes = self
            .index_valid_bytes
            .checked_add(buf.len() as u64)
            .ok_or_else(|| {
                self.poisoned = true;
                other_io_err("sparse index size overflow".into())
            })?;
        self.index_entry_count += added_entries;
        Ok(())
    }

    /// Appends a single `StepLineageRecord` to the segmented WAL. Auto-rotates when exceeding
    /// `segment_max_bytes` and auto-syncs when the group-commit batch count or flush interval
    /// threshold is reached.
    pub fn append(&mut self, mut rec: StepLineageRecord) -> Result<[u8; 32], WalError> {
        self.ensure_not_poisoned()?;
        if rec.doc_ids.len() != rec.doc_token_counts.len() {
            return Err(WalError::CorruptInterior {
                index: self.total_records as usize,
                reason: format!(
                    "doc_ids.len() ({}) != doc_token_counts.len() ({})",
                    rec.doc_ids.len(),
                    rec.doc_token_counts.len()
                ),
            });
        }

        rec.prev_hash = self.head_hash;
        rec.record_hash = rec.compute_hash_v2();
        let frame = encode_frame(&rec, self.total_records as usize)?;

        if self.current_seg_records > 0
            && self
                .current_seg_bytes
                .saturating_add(frame.len() as u64)
                > self.config.segment_max_bytes
        {
            self.rotate_segment()?;
        }

        let frame_offset = self.current_seg_bytes;
        self.write_segment_chunk(&frame)?;

        let stride = u64::from(self.config.index_stride_records);
        let maybe_idx = if self.total_records % stride == 0 {
            Some(SparseIndexEntry {
                step: rec.step,
                segment_id: self.current_seg_id,
                byte_offset: frame_offset,
                record_hash: rec.record_hash,
            })
        } else {
            None
        };

        self.current_seg_bytes = self
            .current_seg_bytes
            .checked_add(frame.len() as u64)
            .ok_or_else(|| {
                self.poisoned = true;
                other_io_err("segment byte offset overflow".into())
            })?;
        self.current_seg_records += 1;
        self.head_hash = rec.record_hash;
        self.total_records += 1;
        self.pending_unflushed += 1;

        if let Some(entry) = maybe_idx {
            let encoded = entry.encode();
            self.write_index_chunk(&encoded, 1)?;
        }

        let flush_window = Duration::from_millis(self.config.group_commit_flush_ms);
        if self.pending_unflushed >= self.config.group_commit_max_batch
            || self.last_flush.elapsed() >= flush_window
        {
            self.sync()?;
        }

        Ok(rec.record_hash)
    }

    /// Appends a batch of `StepLineageRecord`s using group-commit buffering: writes contiguous
    /// segment buffers per group-commit chunk, rotates segments transparently, appends sparse
    /// `.epidx` entries, and executes a single `sync_data()` per commit chunk.
    pub fn append_batch(
        &mut self,
        records: Vec<StepLineageRecord>,
    ) -> Result<Vec<[u8; 32]>, WalError> {
        self.ensure_not_poisoned()?;
        if records.is_empty() {
            return Ok(Vec::new());
        }

        // Validate all records up front so invalid batches fail cleanly before mutating disk.
        for (i, rec) in records.iter().enumerate() {
            if rec.doc_ids.len() != rec.doc_token_counts.len() {
                return Err(WalError::CorruptInterior {
                    index: (self.total_records as usize).saturating_add(i),
                    reason: format!(
                        "batch record {i}: doc_ids.len() ({}) != doc_token_counts.len() ({})",
                        rec.doc_ids.len(),
                        rec.doc_token_counts.len()
                    ),
                });
            }
        }

        let mut hashes = Vec::with_capacity(records.len());
        let stride = u64::from(self.config.index_stride_records);
        let max_batch = self.config.group_commit_max_batch;

        let mut iter = records.into_iter().peekable();
        while iter.peek().is_some() {
            let mut seg_buf = Vec::new();
            let mut seg_buf_records = 0u64;
            let mut idx_buf = Vec::new();
            let mut idx_added = 0u64;
            let mut pending_head_hash = self.head_hash;
            let mut pending_total_records = self.total_records;
            let mut pending_hashes = Vec::new();

            for _ in 0..max_batch {
                let Some(mut rec) = iter.next() else {
                    break;
                };
                rec.prev_hash = pending_head_hash;
                rec.record_hash = rec.compute_hash_v2();
                let frame = encode_frame(&rec, pending_total_records as usize)?;

                let projected_seg_bytes = self
                    .current_seg_bytes
                    .saturating_add(seg_buf.len() as u64)
                    .saturating_add(frame.len() as u64);
                let has_records_in_seg = self.current_seg_records + seg_buf_records > 0;

                if has_records_in_seg && projected_seg_bytes > self.config.segment_max_bytes {
                    // Flush buffered frames for the current segment before rotating.
                    if !seg_buf.is_empty() {
                        self.write_segment_chunk(&seg_buf)?;
                        self.current_seg_bytes += seg_buf.len() as u64;
                        self.current_seg_records += seg_buf_records;
                        self.head_hash = pending_head_hash;
                        self.total_records = pending_total_records;
                        hashes.append(&mut pending_hashes);
                        seg_buf.clear();
                        seg_buf_records = 0;
                    }
                    if !idx_buf.is_empty() {
                        self.write_index_chunk(&idx_buf, idx_added)?;
                        idx_buf.clear();
                        idx_added = 0;
                    }
                    self.rotate_segment()?;
                }

                let frame_offset = self.current_seg_bytes + seg_buf.len() as u64;
                if pending_total_records % stride == 0 {
                    let entry = SparseIndexEntry {
                        step: rec.step,
                        segment_id: self.current_seg_id,
                        byte_offset: frame_offset,
                        record_hash: rec.record_hash,
                    };
                    idx_buf.extend_from_slice(&entry.encode());
                    idx_added += 1;
                }

                seg_buf.extend_from_slice(&frame);
                seg_buf_records += 1;
                pending_head_hash = rec.record_hash;
                pending_total_records += 1;
                pending_hashes.push(rec.record_hash);
            }

            if !seg_buf.is_empty() {
                self.write_segment_chunk(&seg_buf)?;
                self.current_seg_bytes += seg_buf.len() as u64;
                self.current_seg_records += seg_buf_records;
                self.head_hash = pending_head_hash;
                self.total_records = pending_total_records;
                hashes.append(&mut pending_hashes);
            }
            if !idx_buf.is_empty() {
                self.write_index_chunk(&idx_buf, idx_added)?;
            }
            self.sync()?;
        }

        check_invariant(
            "lineage_v2",
            self.current_seg_bytes >= SEGMENT_HEADER_LEN as u64,
            "current_seg_bytes must remain >= SEGMENT_HEADER_LEN",
        )
        .map_err(other_io_err)?;

        Ok(hashes)
    }

    /// Flushes and durably syncs both the active segment and the sparse `.epidx` file.
    pub fn sync(&mut self) -> Result<(), WalError> {
        self.ensure_not_poisoned()?;
        if let Err(e) = self
            .current_seg_file
            .flush()
            .and_then(|_| self.current_seg_file.sync_data())
            .and_then(|_| self.index_file.flush())
            .and_then(|_| self.index_file.sync_data())
        {
            self.poisoned = true;
            return Err(WalError::Io(e));
        }
        self.pending_unflushed = 0;
        self.last_flush = Instant::now();
        Ok(())
    }
}

/// Streaming reader for segmented `EPWALv2` WALs supporting `O(log N)` indexed step lookups
/// without loading the full WAL into RAM.
#[derive(Debug, Clone)]
pub struct SegmentedWalReader {
    dir: PathBuf,
}

impl SegmentedWalReader {
    /// Opens a segmented WAL directory for read-only verification and indexed lookup.
    pub fn open(dir: impl AsRef<Path>) -> Result<Self, WalError> {
        let dir = dir.as_ref().to_path_buf();
        if !dir.exists() {
            return Err(WalError::Io(std::io::Error::new(
                std::io::ErrorKind::NotFound,
                format!("segmented WAL directory does not exist: {}", dir.display()),
            )));
        }
        Ok(Self { dir })
    }

    pub fn dir(&self) -> &Path {
        &self.dir
    }

    /// Returns all discovered `(segment_id, path)` pairs in contiguous ascending order.
    pub fn segment_paths(&self) -> Result<Vec<(u32, PathBuf)>, WalError> {
        discover_segments(&self.dir)
    }

    /// Returns the number of complete sparse index entries in `steps.epidx`.
    pub fn index_len(&self) -> Result<u64, WalError> {
        let idx_path = index_path(&self.dir);
        if !idx_path.exists() {
            return Ok(0);
        }
        let mut f = File::open(&idx_path)?;
        let len = f.metadata()?.len();
        if len < EPIDX_HEADER_LEN as u64 {
            return Err(WalError::CorruptInterior {
                index: 0,
                reason: format!("sparse index truncated ({len} < {EPIDX_HEADER_LEN} bytes)"),
            });
        }
        let mut hdr = [0u8; EPIDX_HEADER_LEN];
        f.read_exact(&mut hdr)?;
        verify_index_header(&hdr)?;
        Ok((len - EPIDX_HEADER_LEN as u64) / EPIDX_ENTRY_LEN as u64)
    }

    /// Reads a single sparse index entry at `entry_idx` via direct `seek` + `read_exact`.
    pub fn read_index_entry(&self, entry_idx: u64) -> Result<SparseIndexEntry, WalError> {
        let idx_path = index_path(&self.dir);
        let mut f = File::open(&idx_path)?;
        let mut hdr = [0u8; EPIDX_HEADER_LEN];
        f.read_exact(&mut hdr)?;
        verify_index_header(&hdr)?;
        read_index_entry_from_file(&mut f, entry_idx)
    }

    /// Reads all sparse index entries from `steps.epidx` (intended for diagnostics and tests).
    pub fn read_index_entries(&self) -> Result<Vec<SparseIndexEntry>, WalError> {
        let idx_path = index_path(&self.dir);
        if !idx_path.exists() {
            return Ok(Vec::new());
        }
        let mut f = File::open(&idx_path)?;
        let len = f.metadata()?.len();
        if len < EPIDX_HEADER_LEN as u64 {
            return Err(WalError::CorruptInterior {
                index: 0,
                reason: format!("sparse index truncated ({len} < {EPIDX_HEADER_LEN} bytes)"),
            });
        }
        let mut hdr = [0u8; EPIDX_HEADER_LEN];
        f.read_exact(&mut hdr)?;
        verify_index_header(&hdr)?;

        let count = (len - EPIDX_HEADER_LEN as u64) / EPIDX_ENTRY_LEN as u64;
        let mut entries = Vec::with_capacity(count as usize);
        let mut raw = [0u8; EPIDX_ENTRY_LEN];
        for i in 0..count {
            f.read_exact(&mut raw)?;
            entries.push(SparseIndexEntry::decode(&raw, i)?);
        }
        Ok(entries)
    }

    /// Seeks to `target_step` using `O(log N)` binary search directly over `steps.epidx` on disk
    /// without loading the full WAL or full index into RAM, returning all micro-batch
    /// `StepLineageRecord`s matching `target_step`.
    pub fn seek_step(&self, target_step: u64) -> Result<Vec<StepLineageRecord>, WalError> {
        let segs = discover_segments(&self.dir)?;
        if segs.is_empty() {
            return Ok(Vec::new());
        }

        // O(log N) binary search over `steps.epidx` on disk to find the largest entry with
        // `entry.step < target_step`. Starting strictly before `target_step` guarantees we never
        // miss earlier micro-batches of `target_step`.
        let (start_seg_id, start_offset, anchor_hash) = self.binary_search_index(target_step)?;

        let mut results = Vec::new();
        let mut cur_seg_idx = segs
            .iter()
            .position(|(id, _)| *id == start_seg_id)
            .ok_or_else(|| WalError::CorruptInterior {
                index: 0,
                reason: format!(
                    "sparse index points to missing segment seg_{start_seg_id:08}.epwal2"
                ),
            })?;

        let mut expected_prev: Option<[u8; 32]> = None;
        let mut expected_first_hash = anchor_hash;
        let mut first_segment = true;
        let mut scanned_count = 0usize;

        while cur_seg_idx < segs.len() {
            let (seg_id, ref path) = segs[cur_seg_idx];
            let is_last = cur_seg_idx + 1 == segs.len();
            let mut file = File::open(path)?;
            let file_len = file.metadata()?.len();
            if file_len < SEGMENT_HEADER_LEN as u64 {
                return Err(WalError::CorruptInterior {
                    index: scanned_count,
                    reason: format!("segment {seg_id} header truncated"),
                });
            }

            let mut hdr_buf = [0u8; SEGMENT_HEADER_LEN];
            file.read_exact(&mut hdr_buf)?;
            let base_prev_hash = decode_segment_header(&hdr_buf, seg_id)?;
            if let Some(prev) = expected_prev {
                if base_prev_hash != prev {
                    return Err(WalError::CorruptInterior {
                        index: scanned_count,
                        reason: format!(
                            "segment {seg_id} base_prev_hash mismatch while scanning step {target_step}"
                        ),
                    });
                }
            }

            let mut offset = if first_segment {
                first_segment = false;
                if start_offset > file_len {
                    return Err(WalError::CorruptInterior {
                        index: 0,
                        reason: format!(
                            "sparse index offset {start_offset} exceeds segment {seg_id} size {file_len}"
                        ),
                    });
                }
                if start_offset != SEGMENT_HEADER_LEN as u64 {
                    file.seek(SeekFrom::Start(start_offset))?;
                }
                start_offset
            } else {
                SEGMENT_HEADER_LEN as u64
            };

            let mut reader = BufReader::new(file);
            loop {
                match read_next_frame(&mut reader, offset, file_len, is_last, scanned_count)? {
                    NextFrame::Eof | NextFrame::TornTail { .. } => break,
                    NextFrame::Record {
                        record,
                        frame_offset,
                        frame_bytes,
                    } => {
                        if let Some(anchor) = expected_first_hash.take() {
                            if record.record_hash != anchor {
                                return Err(WalError::CorruptInterior {
                                    index: scanned_count,
                                    reason: format!(
                                        "sparse index anchor hash mismatch at seg_{seg_id:08}.epwal2 offset {frame_offset}"
                                    ),
                                });
                            }
                        }
                        if let Some(prev) = expected_prev {
                            if record.prev_hash != prev {
                                return Err(WalError::CorruptInterior {
                                    index: scanned_count,
                                    reason: "BLAKE3 prev_hash chain broken during seek_step".into(),
                                });
                            }
                        } else if seg_id == 0 && frame_offset == SEGMENT_HEADER_LEN as u64 {
                            if record.prev_hash != GENESIS_HASH {
                                return Err(WalError::CorruptInterior {
                                    index: 0,
                                    reason: "first WAL record prev_hash != GENESIS_HASH".into(),
                                });
                            }
                        }
                        if record.compute_hash_v2() != record.record_hash {
                            return Err(WalError::CorruptInterior {
                                index: scanned_count,
                                reason: "BLAKE3 v2 record_hash mismatch during seek_step".into(),
                            });
                        }

                        expected_prev = Some(record.record_hash);
                        scanned_count += 1;
                        offset = frame_offset + frame_bytes;

                        if record.step == target_step {
                            results.push(record);
                        } else if record.step > target_step {
                            return Ok(results);
                        }
                    }
                }
            }

            cur_seg_idx += 1;
        }

        Ok(results)
    }

    fn binary_search_index(
        &self,
        target_step: u64,
    ) -> Result<(u32, u64, Option<[u8; 32]>), WalError> {
        let idx_path = index_path(&self.dir);
        if !idx_path.exists() {
            return Ok((0, SEGMENT_HEADER_LEN as u64, None));
        }

        let mut f = File::open(&idx_path)?;
        let len = f.metadata()?.len();
        if len < EPIDX_HEADER_LEN as u64 {
            return Err(WalError::CorruptInterior {
                index: 0,
                reason: format!("sparse index truncated ({len} < {EPIDX_HEADER_LEN} bytes)"),
            });
        }
        let mut hdr = [0u8; EPIDX_HEADER_LEN];
        f.read_exact(&mut hdr)?;
        verify_index_header(&hdr)?;

        let num_entries = (len - EPIDX_HEADER_LEN as u64) / EPIDX_ENTRY_LEN as u64;
        if num_entries == 0 {
            return Ok((0, SEGMENT_HEADER_LEN as u64, None));
        }

        // Standard lower-bound binary search: find smallest `lo` with `entry[lo].step >= target_step`.
        let mut lo = 0u64;
        let mut hi = num_entries;
        while lo < hi {
            let mid = lo + (hi - lo) / 2;
            let entry = read_index_entry_from_file(&mut f, mid)?;
            if entry.step < target_step {
                lo = mid + 1;
            } else {
                hi = mid;
            }
        }

        if lo == 0 {
            Ok((0, SEGMENT_HEADER_LEN as u64, None))
        } else {
            let start_entry = read_index_entry_from_file(&mut f, lo - 1)?;
            Ok((
                start_entry.segment_id,
                start_entry.byte_offset,
                Some(start_entry.record_hash),
            ))
        }
    }

    /// Streams and cryptographically verifies every segment header, frame CRC32C, CBOR record,
    /// cross-segment BLAKE3 hash chain, and (if present) every sparse `.epidx` entry.
    pub fn verify_all_segments(&self) -> Result<SegmentedWalSummary, WalError> {
        let segs = discover_segments(&self.dir)?;
        if segs.is_empty() {
            return Ok(SegmentedWalSummary {
                segment_count: 0,
                record_count: 0,
                head_hash: GENESIS_HASH,
                first_step: None,
                last_step: None,
                torn_tail_bytes: 0,
            });
        }

        let index_entries = self.read_index_entries()?;
        let mut next_idx_pos = 0usize;

        let mut expected_prev = GENESIS_HASH;
        let mut record_count = 0u64;
        let mut first_step: Option<u64> = None;
        let mut last_step: Option<u64> = None;
        let mut torn_tail_bytes = 0u64;

        for (pos, (seg_id, path)) in segs.iter().enumerate() {
            let is_last = pos + 1 == segs.len();
            let file = File::open(path)?;
            let file_len = file.metadata()?.len();
            if file_len < SEGMENT_HEADER_LEN as u64 {
                return Err(WalError::CorruptInterior {
                    index: record_count as usize,
                    reason: format!("segment {seg_id} header truncated"),
                });
            }

            let mut reader = BufReader::new(file);
            let mut hdr_buf = [0u8; SEGMENT_HEADER_LEN];
            reader.read_exact(&mut hdr_buf)?;
            let base_prev_hash = decode_segment_header(&hdr_buf, *seg_id)?;
            if base_prev_hash != expected_prev {
                return Err(WalError::CorruptInterior {
                    index: record_count as usize,
                    reason: format!(
                        "segment {seg_id} base_prev_hash breaks cross-segment BLAKE3 chain"
                    ),
                });
            }

            let mut offset = SEGMENT_HEADER_LEN as u64;
            loop {
                match read_next_frame(&mut reader, offset, file_len, is_last, record_count as usize)?
                {
                    NextFrame::Eof => break,
                    NextFrame::TornTail { torn_bytes, .. } => {
                        torn_tail_bytes = torn_bytes;
                        break;
                    }
                    NextFrame::Record {
                        record,
                        frame_offset,
                        frame_bytes,
                    } => {
                        if record.prev_hash != expected_prev {
                            return Err(WalError::CorruptInterior {
                                index: record_count as usize,
                                reason: format!(
                                    "BLAKE3 prev_hash chain broken at segment {seg_id} record {record_count}"
                                ),
                            });
                        }
                        if record.compute_hash_v2() != record.record_hash {
                            return Err(WalError::CorruptInterior {
                                index: record_count as usize,
                                reason: format!(
                                    "BLAKE3 v2 record_hash mismatch at segment {seg_id} record {record_count}"
                                ),
                            });
                        }

                        if let Some(idx_entry) = index_entries.get(next_idx_pos) {
                            if idx_entry.segment_id == *seg_id
                                && idx_entry.byte_offset == frame_offset
                            {
                                if idx_entry.step != record.step
                                    || idx_entry.record_hash != record.record_hash
                                {
                                    return Err(WalError::CorruptInterior {
                                        index: record_count as usize,
                                        reason: format!(
                                            "sparse index entry {next_idx_pos} disagrees with segment {seg_id} offset {frame_offset}"
                                        ),
                                    });
                                }
                                next_idx_pos += 1;
                            }
                        }

                        if first_step.is_none() {
                            first_step = Some(record.step);
                        }
                        last_step = Some(record.step);
                        expected_prev = record.record_hash;
                        record_count += 1;
                        offset = frame_offset + frame_bytes;
                    }
                }
            }
        }

        if next_idx_pos != index_entries.len() {
            return Err(WalError::CorruptInterior {
                index: next_idx_pos,
                reason: format!(
                    "sparse index contains {} unmatched trailing/dangling entries",
                    index_entries.len() - next_idx_pos
                ),
            });
        }

        record_event(
            "lineage_v2",
            "wal.verify_all",
            format!(
                "verified {} segments, {} records, torn_tail={}B",
                segs.len(),
                record_count,
                torn_tail_bytes
            ),
            true,
        );

        Ok(SegmentedWalSummary {
            segment_count: segs.len() as u32,
            record_count,
            head_hash: expected_prev,
            first_step,
            last_step,
            torn_tail_bytes,
        })
    }

    /// Streams all segments (verifying CRC32C and BLAKE3 integrity on the fly) to find the
    /// earliest training step touching ANY document in `doc_ids`.
    ///
    /// Returns `Ok(Some((earliest_step, matched_doc_ids)))` where `matched_doc_ids` is the sorted
    /// deduplicated list of all requested document IDs observed anywhere in the WAL, or `Ok(None)`
    /// if none of `doc_ids` ever appeared.
    pub fn find_earliest_step_for_docs(
        &self,
        doc_ids: &[u64],
    ) -> Result<Option<(u64, Vec<u64>)>, WalError> {
        if doc_ids.is_empty() {
            return Ok(None);
        }
        let target_set: HashSet<u64> = doc_ids.iter().copied().collect();
        let segs = discover_segments(&self.dir)?;
        if segs.is_empty() {
            return Ok(None);
        }

        let mut expected_prev = GENESIS_HASH;
        let mut record_count = 0usize;
        let mut earliest_step: Option<u64> = None;
        let mut matched_docs = BTreeSet::new();

        for (pos, (seg_id, path)) in segs.iter().enumerate() {
            let is_last = pos + 1 == segs.len();
            let file = File::open(path)?;
            let file_len = file.metadata()?.len();
            if file_len < SEGMENT_HEADER_LEN as u64 {
                return Err(WalError::CorruptInterior {
                    index: record_count,
                    reason: format!("segment {seg_id} header truncated"),
                });
            }

            let mut reader = BufReader::new(file);
            let mut hdr_buf = [0u8; SEGMENT_HEADER_LEN];
            reader.read_exact(&mut hdr_buf)?;
            let base_prev_hash = decode_segment_header(&hdr_buf, *seg_id)?;
            if base_prev_hash != expected_prev {
                return Err(WalError::CorruptInterior {
                    index: record_count,
                    reason: format!(
                        "segment {seg_id} base_prev_hash breaks cross-segment BLAKE3 chain"
                    ),
                });
            }

            let mut offset = SEGMENT_HEADER_LEN as u64;
            loop {
                match read_next_frame(&mut reader, offset, file_len, is_last, record_count)? {
                    NextFrame::Eof | NextFrame::TornTail { .. } => break,
                    NextFrame::Record {
                        record,
                        frame_offset,
                        frame_bytes,
                    } => {
                        if record.prev_hash != expected_prev {
                            return Err(WalError::CorruptInterior {
                                index: record_count,
                                reason: "BLAKE3 prev_hash chain broken during doc scan".into(),
                            });
                        }
                        if record.compute_hash_v2() != record.record_hash {
                            return Err(WalError::CorruptInterior {
                                index: record_count,
                                reason: "BLAKE3 v2 record_hash mismatch during doc scan".into(),
                            });
                        }

                        for &d in &record.doc_ids {
                            if target_set.contains(&d) {
                                matched_docs.insert(d);
                                earliest_step = Some(match earliest_step {
                                    Some(prev) => prev.min(record.step),
                                    None => record.step,
                                });
                            }
                        }

                        expected_prev = record.record_hash;
                        record_count += 1;
                        offset = frame_offset + frame_bytes;
                    }
                }
            }
        }

        Ok(earliest_step.map(|s| (s, matched_docs.into_iter().collect())))
    }
}

fn read_index_entry_from_file(file: &mut File, entry_idx: u64) -> Result<SparseIndexEntry, WalError> {
    let byte_pos = (EPIDX_HEADER_LEN as u64)
        .checked_add(
            entry_idx
                .checked_mul(EPIDX_ENTRY_LEN as u64)
                .ok_or_else(|| other_io_err("sparse index entry offset overflow".into()))?,
        )
        .ok_or_else(|| other_io_err("sparse index byte offset overflow".into()))?;
    file.seek(SeekFrom::Start(byte_pos))?;
    let mut raw = [0u8; EPIDX_ENTRY_LEN];
    file.read_exact(&mut raw)?;
    SparseIndexEntry::decode(&raw, entry_idx)
}

#[cfg(test)]
mod tests {
    use super::*;
    use epochfork_core::debug::{clear_failpoint, register_failpoint, FailpointAction};
    use std::sync::atomic::{AtomicU64, Ordering};

    static TEST_COUNTER: AtomicU64 = AtomicU64::new(0);

    fn temp_dir(name: &str) -> PathBuf {
        let id = TEST_COUNTER.fetch_add(1, Ordering::Relaxed);
        let p = std::env::temp_dir().join(format!(
            "epochfork_segwal_test_{}_{}_{}",
            name,
            std::process::id(),
            id
        ));
        let _ = fs::remove_dir_all(&p);
        fs::create_dir_all(&p).unwrap();
        p
    }

    fn make_rec(step: u64, micro_batch: u32, doc_ids: Vec<u64>) -> StepLineageRecord {
        let n = doc_ids.len();
        StepLineageRecord {
            step,
            micro_batch,
            doc_ids,
            doc_token_counts: vec![128; n],
            batch_blake3: *blake3::hash(&step.to_le_bytes()).as_bytes(),
            loss: 2.5 - (step as f64) * 0.001,
            grad_norm: 1.0,
            lr: 1e-4,
            tok_per_sec: 45_000.0,
            ckpt_step: if step % 10 == 0 { Some(step) } else { None },
            view_hash: [0xAB; 32],
            prev_hash: GENESIS_HASH,
            record_hash: GENESIS_HASH,
        }
    }

    #[test]
    fn config_validation_rejects_invalid_bounds() {
        let def = SegmentedWalConfig::default();
        assert_eq!(def.segment_max_bytes, 64 * 1024 * 1024);
        assert_eq!(def.index_stride_records, 64);
        assert_eq!(def.group_commit_max_batch, 32);
        assert_eq!(def.group_commit_flush_ms, 10);
        assert!(def.validate().is_ok());

        let mut bad = def.clone();
        bad.segment_max_bytes = 64;
        assert!(bad.validate().is_err());

        let mut bad = def.clone();
        bad.index_stride_records = 0;
        assert!(bad.validate().is_err());

        let mut bad = def.clone();
        bad.group_commit_max_batch = 0;
        assert!(bad.validate().is_err());

        let mut bad = def;
        bad.group_commit_flush_ms = 60_001;
        assert!(bad.validate().is_err());
    }

    #[test]
    fn rotation_cross_segment_chain_sparse_index_seek_and_doc_scan() {
        let _fp_lock = crate::rotate_failpoint_lock()
            .read()
            .unwrap_or_else(|e| e.into_inner());
        let dir = temp_dir("rotation_seek");
        let cfg = SegmentedWalConfig {
            segment_max_bytes: 1200, // forces frequent segment rotation
            index_stride_records: 5,
            group_commit_max_batch: 8,
            group_commit_flush_ms: 5,
        };

        let mut writer = SegmentedWalWriter::open_or_create(&dir, cfg.clone()).unwrap();
        let mut batch = Vec::new();
        for step in 0..60u64 {
            for mb in 0..2u32 {
                let base_doc = step * 10 + (mb as u64) * 2;
                batch.push(make_rec(step, mb, vec![base_doc, base_doc + 1]));
            }
        }
        let hashes = writer.append_batch(batch).unwrap();
        assert_eq!(hashes.len(), 120);
        assert!(
            writer.segment_count() >= 4,
            "expected multiple segments, got {}",
            writer.segment_count()
        );
        assert_eq!(writer.index_entry_count(), 24); // 120 / 5
        let expected_head = writer.head_hash();
        drop(writer);

        let reader = SegmentedWalReader::open(&dir).unwrap();
        let summary = reader.verify_all_segments().unwrap();
        assert_eq!(summary.record_count, 120);
        assert_eq!(summary.head_hash, expected_head);
        assert_eq!(summary.first_step, Some(0));
        assert_eq!(summary.last_step, Some(59));
        assert_eq!(summary.torn_tail_bytes, 0);

        // O(log N) binary-search seek across first, middle, boundary, and last steps
        for step in [0u64, 1, 7, 15, 29, 44, 59] {
            let recs = reader.seek_step(step).unwrap();
            assert_eq!(recs.len(), 2, "step {step} should have 2 micro-batches");
            assert_eq!(recs[0].step, step);
            assert_eq!(recs[0].micro_batch, 0);
            assert_eq!(recs[1].step, step);
            assert_eq!(recs[1].micro_batch, 1);
        }
        assert!(reader.seek_step(999).unwrap().is_empty());

        // Doc scan across multiple segments
        // Doc 250 appears at step 25 mb=0; doc 403 appears at step 40 mb=1; doc 99999 never appears.
        let found = reader
            .find_earliest_step_for_docs(&[403, 250, 99999])
            .unwrap()
            .unwrap();
        assert_eq!(found.0, 25);
        assert_eq!(found.1, vec![250, 403]);
        assert!(reader
            .find_earliest_step_for_docs(&[88888, 99999])
            .unwrap()
            .is_none());

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn torn_tail_recovery_reopen_continuation_and_tamper_detection() {
        let _fp_lock = crate::rotate_failpoint_lock()
            .read()
            .unwrap_or_else(|e| e.into_inner());
        let dir = temp_dir("torn_and_tamper");
        let cfg = SegmentedWalConfig {
            segment_max_bytes: 900,
            index_stride_records: 3,
            group_commit_max_batch: 4,
            group_commit_flush_ms: 10,
        };

        let last_seg_id = {
            let mut w = SegmentedWalWriter::open_or_create(&dir, cfg.clone()).unwrap();
            for step in 0..15u64 {
                w.append(make_rec(step, 0, vec![step, step + 100])).unwrap();
            }
            w.sync().unwrap();
            w.current_segment_id()
        };
        assert!(last_seg_id >= 1);

        // Append torn crash bytes to the final segment
        let last_seg = segment_path(&dir, last_seg_id);
        {
            let mut f = OpenOptions::new().append(true).open(&last_seg).unwrap();
            f.write_all(&[0xDE, 0xAD, 0xBE, 0xEF, 0x42]).unwrap();
            f.sync_all().unwrap();
        }
        let reader = SegmentedWalReader::open(&dir).unwrap();
        let sum_torn = reader.verify_all_segments().unwrap();
        assert_eq!(sum_torn.record_count, 15);
        assert_eq!(sum_torn.torn_tail_bytes, 5);

        // Re-open writer -> truncates torn tail, continues BLAKE3 chain cleanly!
        {
            let mut w2 = SegmentedWalWriter::open_or_create(&dir, cfg).unwrap();
            w2.append(make_rec(15, 0, vec![15, 115])).unwrap();
            w2.sync().unwrap();
        }
        let sum_after = reader.verify_all_segments().unwrap();
        assert_eq!(sum_after.record_count, 16);
        assert_eq!(sum_after.torn_tail_bytes, 0);
        assert_eq!(reader.seek_step(15).unwrap().len(), 1);

        // Corrupt a byte in segment 0 -> verify_all_segments MUST fail closed!
        let seg0 = segment_path(&dir, 0);
        let mut raw = fs::read(&seg0).unwrap();
        raw[SEGMENT_HEADER_LEN + 2] ^= 0xFF;
        fs::write(&seg0, &raw).unwrap();
        let err = reader.verify_all_segments().unwrap_err();
        assert!(matches!(err, WalError::CorruptInterior { .. }), "got {err:?}");

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn failpoint_triggers_on_segment_rotation() {
        let _fp_lock = crate::rotate_failpoint_lock()
            .write()
            .unwrap_or_else(|e| e.into_inner());
        struct ClearGuard;
        impl Drop for ClearGuard {
            fn drop(&mut self) {
                clear_failpoint("lineage_v2.wal.rotate");
            }
        }
        let _guard = ClearGuard;

        let dir = temp_dir("failpoint_rotate");
        let cfg = SegmentedWalConfig {
            segment_max_bytes: 350, // tiny so 2nd/3rd record rotates
            index_stride_records: 2,
            group_commit_max_batch: 2,
            group_commit_flush_ms: 10,
        };

        let mut w = SegmentedWalWriter::open_or_create(&dir, cfg).unwrap();
        w.append(make_rec(0, 0, vec![1, 2])).unwrap();

        register_failpoint(
            "lineage_v2.wal.rotate",
            FailpointAction::Error("injected rotate failure".into()),
        );
        let mut hit_err = false;
        for step in 1..10u64 {
            if let Err(err) = w.append(make_rec(step, 0, vec![step, step + 1])) {
                assert!(err.to_string().contains("injected rotate failure"));
                hit_err = true;
                break;
            }
        }
        clear_failpoint("lineage_v2.wal.rotate");
        assert!(hit_err, "expected lineage_v2.wal.rotate failpoint to fire");

        // After clearing failpoint, rotation succeeds cleanly and chain verifies!
        w.append(make_rec(10, 0, vec![10, 11])).unwrap();
        w.sync().unwrap();
        drop(w);

        let reader = SegmentedWalReader::open(&dir).unwrap();
        let sum = reader.verify_all_segments().unwrap();
        assert!(sum.record_count >= 2);

        let _ = fs::remove_dir_all(&dir);
    }
}
