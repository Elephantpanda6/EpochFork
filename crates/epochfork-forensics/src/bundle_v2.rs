//! Self-contained `.epbundle` v2 forensic artifact format (`EPBND\x02\x00\x00`).
//!
//! Envelope layout (52-byte header + Zstd-compressed CBOR):
//! - `[0..8]`   `EPBND_V2_MAGIC` (`b"EPBND\x02\x00\x00"`)
//! - `[8..16]`  `uncompressed_cbor_len: u64` LE (checked against 256 MiB cap before decompression)
//! - `[16..48]` `blake3_digest: [u8; 32]` (`BLAKE3("epochfork.epbundle.v2\0" || cbor_bytes)`)
//! - `[48..52]` `header_crc32c: u32` LE over bytes `[0..48]`
//! - `[52..]`   Zstd stream (with content checksum) of exact CBOR payload
//!
//! Captures multi-signal watchdog alerts, cross-rank divergence telemetry, suspect documents
//! with optional per-token SFT loss masks, pre-spike checkpoint provenance, and SDC triage
//! verdict in a single cryptographically verified file.

use crate::sdc::{RankDivergenceReport, TriageVerdict};
use crate::watchdogs::ForensicAlert;
use crate::ForensicsError;
use epochfork_core::debug::{check_failpoint, check_invariant, record_event};
use epochfork_core::{atomic_write_bytes, crc32c};
use epochfork_lineage::BlameDoc;
use serde::{Deserialize, Serialize};
use std::fs::File;
use std::io::{Cursor, Read, Write};
use std::path::Path;

/// Domain-separated magic header for `.epbundle` v2 artifacts.
pub const EPBND_V2_MAGIC: [u8; 8] = *b"EPBND\x02\x00\x00";

/// Hard upper bound on decompressed `.epbundle` v2 CBOR payload (256 MiB).
pub const MAX_BUNDLE_V2_BYTES: u64 = 256 * 1024 * 1024;

/// Fixed envelope header size in bytes (8B magic + 8B length + 32B BLAKE3 + 4B CRC32C).
pub const BUNDLE_V2_HEADER_LEN: usize = 52;

/// Current `.epbundle` v2 schema version.
pub const BUNDLE_V2_SCHEMA_VERSION: u32 = 2;

/// Suspect training document captured inside a v2 blame bundle, with optional per-token SFT mask.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BlameDocV2 {
    pub doc_id: u64,
    pub tokens: Vec<u32>,
    pub domain_id: u16,
    pub quality_score: f32,
    /// Optional per-token SFT loss mask (`1` = supervised target token, `0` = masked prompt token).
    #[serde(default)]
    pub sft_loss_mask: Option<Vec<u8>>,
}

impl From<BlameDoc> for BlameDocV2 {
    fn from(d: BlameDoc) -> Self {
        Self {
            doc_id: d.doc_id,
            tokens: d.tokens,
            domain_id: d.domain_id,
            quality_score: d.quality_score,
            sft_loss_mask: None,
        }
    }
}

/// Pre-spike checkpoint & dataset lineage provenance embedded in `.epbundle` v2.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CheckpointProvenance {
    pub ckpt_root: String,
    pub pre_ckpt_branch: String,
    pub pre_ckpt_step: u64,
    #[serde(default)]
    pub store_root: Option<String>,
    pub view_name: String,
    pub view_hash_hex: String,
    #[serde(default)]
    pub wal_head_blake3_hex: String,
}

/// Complete v2 forensic blame bundle for offline reproduction and automated triage.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BlameBundleV2 {
    pub schema_version: u32,
    pub run_id: String,
    pub branch: String,
    pub target_step: u64,
    pub provenance: CheckpointProvenance,
    pub alerts: Vec<ForensicAlert>,
    #[serde(default)]
    pub rank_divergence: Option<RankDivergenceReport>,
    pub docs: Vec<BlameDocV2>,
    #[serde(default)]
    pub triage_verdict: Option<TriageVerdict>,
    #[serde(default)]
    pub logged_loss: f64,
    #[serde(default)]
    pub logged_grad_norm: f64,
    #[serde(default)]
    pub logged_lr: f64,
    #[serde(default)]
    pub batch_blake3_hex: String,
}

impl BlameBundleV2 {
    /// Validates structural invariants (schema version, identifiers, and SFT mask alignment).
    pub fn validate(&self) -> Result<(), ForensicsError> {
        if self.schema_version != BUNDLE_V2_SCHEMA_VERSION {
            return Err(ForensicsError::InvalidConfig(format!(
                "unsupported BlameBundleV2 schema_version {} (expected {BUNDLE_V2_SCHEMA_VERSION})",
                self.schema_version
            )));
        }
        if self.run_id.trim().is_empty() {
            return Err(ForensicsError::InvalidConfig(
                "BlameBundleV2 run_id must be non-empty".into(),
            ));
        }
        if self.branch.trim().is_empty() {
            return Err(ForensicsError::InvalidConfig(
                "BlameBundleV2 branch must be non-empty".into(),
            ));
        }
        for doc in &self.docs {
            if let Some(ref mask) = doc.sft_loss_mask {
                if mask.len() != doc.tokens.len() {
                    return Err(ForensicsError::InvalidConfig(format!(
                        "doc_id {} sft_loss_mask length ({}) != tokens length ({})",
                        doc.doc_id,
                        mask.len(),
                        doc.tokens.len()
                    )));
                }
            }
        }
        Ok(())
    }
}

/// Computes the domain-separated BLAKE3 integrity digest of raw uncompressed CBOR bytes.
pub fn compute_bundle_v2_digest(raw_cbor: &[u8]) -> [u8; 32] {
    let mut h = blake3::Hasher::new();
    h.update(b"epochfork.epbundle.v2\0");
    h.update(raw_cbor);
    *h.finalize().as_bytes()
}

/// Serializes, Zstd-compresses, wraps in a BLAKE3-verified `EPBND\x02\x00\x00` envelope, and
/// atomically writes `bundle` to `path`. Returns the 32-byte BLAKE3 payload digest.
pub fn write_bundle_v2(path: &Path, bundle: &BlameBundleV2) -> Result<[u8; 32], ForensicsError> {
    bundle.validate()?;
    check_failpoint("forensics.bundle_v2.write").map_err(ForensicsError::Failpoint)?;

    let mut raw_cbor = Vec::new();
    ciborium::into_writer(bundle, &mut raw_cbor)
        .map_err(|e| ForensicsError::Cbor(e.to_string()))?;

    let raw_len = raw_cbor.len() as u64;
    if raw_len > MAX_BUNDLE_V2_BYTES {
        return Err(ForensicsError::DecompressionLimitExceeded {
            max_bytes: MAX_BUNDLE_V2_BYTES,
        });
    }

    let digest = compute_bundle_v2_digest(&raw_cbor);
    let mut header = [0u8; BUNDLE_V2_HEADER_LEN];
    header[0..8].copy_from_slice(&EPBND_V2_MAGIC);
    header[8..16].copy_from_slice(&raw_len.to_le_bytes());
    header[16..48].copy_from_slice(&digest);
    let hdr_crc = crc32c(0, &header[0..48]);
    header[48..52].copy_from_slice(&hdr_crc.to_le_bytes());

    let mut out = Vec::with_capacity(BUNDLE_V2_HEADER_LEN + raw_cbor.len() / 2);
    out.extend_from_slice(&header);
    {
        let mut enc = zstd::stream::Encoder::new(&mut out, 3)
            .map_err(|e| ForensicsError::Zstd(e.to_string()))?;
        enc.include_checksum(true)
            .map_err(|e| ForensicsError::Zstd(e.to_string()))?;
        enc.write_all(&raw_cbor)
            .map_err(|e| ForensicsError::Zstd(e.to_string()))?;
        enc.finish()
            .map_err(|e| ForensicsError::Zstd(e.to_string()))?;
    }

    atomic_write_bytes(path, &out)?;

    record_event(
        "forensics",
        "bundle_v2.write",
        format!(
            "wrote {} ({}B raw -> {}B total, blake3={})",
            path.display(),
            raw_len,
            out.len(),
            hex::encode(&digest[..8])
        ),
        true,
    );

    Ok(digest)
}

/// Reads and verifies an `.epbundle` v2 artifact enforcing the 256 MiB decompression cap.
pub fn read_bundle_v2(path: &Path) -> Result<BlameBundleV2, ForensicsError> {
    read_bundle_v2_with_limit(path, MAX_BUNDLE_V2_BYTES)
}

/// Reads and verifies an `.epbundle` v2 artifact enforcing an explicit `max_bytes` decompression cap.
pub fn read_bundle_v2_with_limit(
    path: &Path,
    max_bytes: u64,
) -> Result<BlameBundleV2, ForensicsError> {
    let mut file = File::open(path)?;
    let file_len = file.metadata()?.len();
    if file_len < BUNDLE_V2_HEADER_LEN as u64 {
        return Err(ForensicsError::IntegrityMismatch(format!(
            "bundle v2 file too short ({file_len} < {BUNDLE_V2_HEADER_LEN} bytes)"
        )));
    }
    let max_file_len = max_bytes.saturating_add(BUNDLE_V2_HEADER_LEN as u64 + 1024 * 1024);
    if file_len > max_file_len {
        return Err(ForensicsError::DecompressionLimitExceeded { max_bytes });
    }

    let mut header = [0u8; BUNDLE_V2_HEADER_LEN];
    file.read_exact(&mut header)?;

    let mut magic = [0u8; 8];
    magic.copy_from_slice(&header[0..8]);
    if magic != EPBND_V2_MAGIC {
        return Err(ForensicsError::InvalidMagic {
            expected: EPBND_V2_MAGIC,
            got: magic,
        });
    }

    let expected_hdr_crc = u32::from_le_bytes(header[48..52].try_into().unwrap());
    let actual_hdr_crc = crc32c(0, &header[0..48]);
    if actual_hdr_crc != expected_hdr_crc {
        return Err(ForensicsError::IntegrityMismatch(format!(
            "bundle v2 header CRC32C mismatch (expected {expected_hdr_crc:#010x}, got {actual_hdr_crc:#010x})"
        )));
    }

    let declared_len = u64::from_le_bytes(header[8..16].try_into().unwrap());
    if declared_len > max_bytes {
        return Err(ForensicsError::DecompressionLimitExceeded { max_bytes });
    }

    let mut expected_digest = [0u8; 32];
    expected_digest.copy_from_slice(&header[16..48]);

    let decoder =
        zstd::stream::Decoder::new(file).map_err(|e| ForensicsError::Zstd(e.to_string()))?;
    let limit = max_bytes.saturating_add(1);
    let mut raw_cbor = Vec::with_capacity(declared_len.min(4 * 1024 * 1024) as usize);
    decoder
        .take(limit)
        .read_to_end(&mut raw_cbor)
        .map_err(|e| ForensicsError::Zstd(e.to_string()))?;

    if raw_cbor.len() as u64 > max_bytes {
        return Err(ForensicsError::DecompressionLimitExceeded { max_bytes });
    }
    if raw_cbor.len() as u64 != declared_len {
        return Err(ForensicsError::IntegrityMismatch(format!(
            "bundle v2 decompressed length ({}) != declared header length ({declared_len})",
            raw_cbor.len()
        )));
    }

    let actual_digest = compute_bundle_v2_digest(&raw_cbor);
    if actual_digest != expected_digest {
        return Err(ForensicsError::IntegrityMismatch(format!(
            "bundle v2 BLAKE3 mismatch (expected {}, got {})",
            hex::encode(expected_digest),
            hex::encode(actual_digest)
        )));
    }

    let mut cursor = Cursor::new(&raw_cbor[..]);
    let bundle: BlameBundleV2 =
        ciborium::from_reader(&mut cursor).map_err(|e| ForensicsError::Cbor(e.to_string()))?;
    if cursor.position() as usize != raw_cbor.len() {
        return Err(ForensicsError::IntegrityMismatch(format!(
            "trailing bytes inside bundle v2 CBOR ({} of {} bytes consumed)",
            cursor.position(),
            raw_cbor.len()
        )));
    }

    bundle.validate()?;
    check_invariant(
        "forensics",
        bundle.schema_version == BUNDLE_V2_SCHEMA_VERSION,
        "decoded BlameBundleV2 must have schema_version == 2",
    )
    .map_err(ForensicsError::InvariantViolation)?;

    Ok(bundle)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sdc::{RankMetric, detect_rank_divergence};
    use crate::watchdogs::SignalKind;
    use std::fs;
    use std::path::PathBuf;
    use std::sync::atomic::{AtomicU64, Ordering};

    static TEST_COUNTER: AtomicU64 = AtomicU64::new(0);

    fn temp_dir(name: &str) -> PathBuf {
        let id = TEST_COUNTER.fetch_add(1, Ordering::Relaxed);
        let p = std::env::temp_dir().join(format!(
            "epochfork_bundle_v2_test_{}_{}_{}",
            name,
            std::process::id(),
            id
        ));
        let _ = fs::remove_dir_all(&p);
        fs::create_dir_all(&p).unwrap();
        p
    }

    fn sample_bundle() -> BlameBundleV2 {
        let rank_div = detect_rank_divergence(
            128,
            &[
                RankMetric {
                    rank: 0,
                    node_id: "gpu-0".into(),
                    loss: 2.0,
                    grad_norm: 1.0,
                    output_checksum: 0x1111,
                },
                RankMetric {
                    rank: 1,
                    node_id: "gpu-0".into(),
                    loss: 2.01,
                    grad_norm: 1.0,
                    output_checksum: 0x1111,
                },
                RankMetric {
                    rank: 2,
                    node_id: "gpu-1".into(),
                    loss: 9.5,
                    grad_norm: 40.0,
                    output_checksum: 0x9999,
                },
            ],
            0.05,
        );

        BlameBundleV2 {
            schema_version: BUNDLE_V2_SCHEMA_VERSION,
            run_id: "llama3_70b_run".into(),
            branch: "main".into(),
            target_step: 128,
            provenance: CheckpointProvenance {
                ckpt_root: "/ckpts".into(),
                pre_ckpt_branch: "main".into(),
                pre_ckpt_step: 120,
                store_root: Some("/store".into()),
                view_name: "sft@v2".into(),
                view_hash_hex: hex::encode([0x33u8; 32]),
                wal_head_blake3_hex: hex::encode([0x44u8; 32]),
            },
            alerts: vec![ForensicAlert {
                step: 128,
                signal: SignalKind::MoeRouterEntropy,
                value: 0.12,
                expected_ewma: 2.05,
                z_score: -48.0,
                rank: Some(2),
                reason: "moe_router_entropy collapse".into(),
            }],
            rank_divergence: rank_div,
            docs: vec![BlameDocV2 {
                doc_id: 777,
                tokens: vec![1, 42, 99, 100, 2],
                domain_id: 3,
                quality_score: 0.88,
                sft_loss_mask: Some(vec![0, 0, 1, 1, 1]),
            }],
            triage_verdict: Some(TriageVerdict::HardwareSdc {
                step: 128,
                suspect_node_id: "gpu-1".into(),
                suspect_rank: 2,
                recommended_action: "cordon node gpu-1".into(),
            }),
            logged_loss: 9.5,
            logged_grad_norm: 40.0,
            logged_lr: 1e-4,
            batch_blake3_hex: hex::encode([0x55u8; 32]),
        }
    }

    #[test]
    fn bundle_v2_roundtrip_and_integrity_checks() {
        let dir = temp_dir("roundtrip");
        let bpath = dir.join("spike_128.epbundle");
        let bundle = sample_bundle();

        let digest = write_bundle_v2(&bpath, &bundle).unwrap();
        let raw_file = fs::read(&bpath).unwrap();
        assert!(raw_file.starts_with(&EPBND_V2_MAGIC));

        let decoded = read_bundle_v2(&bpath).unwrap();
        assert_eq!(decoded, bundle);
        assert_eq!(decoded.docs[0].sft_loss_mask, Some(vec![0, 0, 1, 1, 1]));

        // 1. Corrupt magic -> InvalidMagic
        let bad_magic = dir.join("bad_magic.epbundle");
        let mut bm = raw_file.clone();
        bm[5] = 0x01;
        fs::write(&bad_magic, &bm).unwrap();
        assert!(matches!(
            read_bundle_v2(&bad_magic),
            Err(ForensicsError::InvalidMagic { .. })
        ));

        // 2. Corrupt header byte -> header CRC32C IntegrityMismatch
        let bad_hdr = dir.join("bad_hdr.epbundle");
        let mut bh = raw_file.clone();
        bh[20] ^= 0xFF;
        fs::write(&bad_hdr, &bh).unwrap();
        assert!(matches!(
            read_bundle_v2(&bad_hdr),
            Err(ForensicsError::IntegrityMismatch(_))
        ));

        // 3. Recompress a tampered CBOR payload while keeping original header digest -> BLAKE3 mismatch!
        let tampered_path = dir.join("tampered.epbundle");
        let mut tampered_bundle = bundle.clone();
        tampered_bundle.target_step = 999; // same length CBOR structure? Use same byte length string!
        tampered_bundle.run_id = "llama3_70b_ruX".into();
        tampered_bundle.target_step = 128;
        let mut tampered_cbor = Vec::new();
        ciborium::into_writer(&tampered_bundle, &mut tampered_cbor).unwrap();
        let mut crafted = Vec::new();
        let mut crafted_hdr = [0u8; BUNDLE_V2_HEADER_LEN];
        crafted_hdr[0..8].copy_from_slice(&EPBND_V2_MAGIC);
        crafted_hdr[8..16].copy_from_slice(&(tampered_cbor.len() as u64).to_le_bytes());
        crafted_hdr[16..48].copy_from_slice(&digest); // original digest!
        let crc = crc32c(0, &crafted_hdr[0..48]);
        crafted_hdr[48..52].copy_from_slice(&crc.to_le_bytes());
        crafted.extend_from_slice(&crafted_hdr);
        crafted.extend_from_slice(&zstd::bulk::compress(&tampered_cbor, 3).unwrap());
        fs::write(&tampered_path, &crafted).unwrap();
        assert!(matches!(
            read_bundle_v2(&tampered_path),
            Err(ForensicsError::IntegrityMismatch(_))
        ));

        // 4. Zstd bomb rejected by streaming decompression limit even with forged small header length!
        let bomb_path = dir.join("bomb.epbundle");
        let bomb_payload = vec![0u8; 256 * 1024];
        let mut bomb_hdr = [0u8; BUNDLE_V2_HEADER_LEN];
        bomb_hdr[0..8].copy_from_slice(&EPBND_V2_MAGIC);
        bomb_hdr[8..16].copy_from_slice(&1024u64.to_le_bytes()); // forged small declared length!
        bomb_hdr[16..48].copy_from_slice(&compute_bundle_v2_digest(&bomb_payload));
        let bcrc = crc32c(0, &bomb_hdr[0..48]);
        bomb_hdr[48..52].copy_from_slice(&bcrc.to_le_bytes());
        let mut bomb_file = Vec::new();
        bomb_file.extend_from_slice(&bomb_hdr);
        bomb_file.extend_from_slice(&zstd::bulk::compress(&bomb_payload, 3).unwrap());
        fs::write(&bomb_path, &bomb_file).unwrap();
        assert!(matches!(
            read_bundle_v2_with_limit(&bomb_path, 16 * 1024),
            Err(ForensicsError::DecompressionLimitExceeded { .. })
        ));

        // 5. Invalid SFT mask length rejected by validate() on write
        let mut bad_mask = bundle;
        bad_mask.docs[0].sft_loss_mask = Some(vec![0, 1]);
        assert!(matches!(
            write_bundle_v2(&dir.join("bad_mask.epbundle"), &bad_mask),
            Err(ForensicsError::InvalidConfig(_))
        ));

        let _ = fs::remove_dir_all(&dir);
    }
}
