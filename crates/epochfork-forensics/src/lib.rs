//! Wave 7 Forensics crate: Adaptive Multi-Signal Watchdogs (LLM/MoE/RL),
//! Automated SDC vs. Toxic-Data Discriminator, and `.epbundle` v2 artifacts.

pub mod bundle_v2;
pub mod sdc;
pub mod watchdogs;

use thiserror::Error;

/// Unified error type for `epochfork-forensics`.
#[derive(Debug, Error)]
pub enum ForensicsError {
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),
    #[error("CBOR error: {0}")]
    Cbor(String),
    #[error("Zstd error: {0}")]
    Zstd(String),
    #[error("invalid forensics configuration: {0}")]
    InvalidConfig(String),
    #[error("forensic artifact integrity mismatch: {0}")]
    IntegrityMismatch(String),
    #[error("invalid binary magic header (expected {expected:?}, got {got:?})")]
    InvalidMagic { expected: [u8; 8], got: [u8; 8] },
    #[error("decompressed payload exceeds max limit of {max_bytes} bytes")]
    DecompressionLimitExceeded { max_bytes: u64 },
    #[error("healthy replay oracle failed: {0}")]
    ReplayFailed(String),
    #[error("failpoint triggered: {0}")]
    Failpoint(String),
    #[error("invariant violation: {0}")]
    InvariantViolation(String),
}

pub use bundle_v2::{
    compute_bundle_v2_digest, read_bundle_v2, read_bundle_v2_with_limit, write_bundle_v2,
    BlameBundleV2, BlameDocV2, CheckpointProvenance, BUNDLE_V2_HEADER_LEN,
    BUNDLE_V2_SCHEMA_VERSION, EPBND_V2_MAGIC, MAX_BUNDLE_V2_BYTES,
};
pub use sdc::{
    detect_rank_divergence, HealthyReplayOracle, MockReplayOracle, RankDivergenceReport,
    RankMetric, RankOutlier, RecordedReplayCall, ReplayOutcome, SdcDiscriminator, TriageVerdict,
};
pub use watchdogs::{
    AdaptiveMultiSignalWatchdog, ForensicAlert, MultiSignalWatchdogConfig, SignalKind, SignalRule,
    SignalSample,
};

#[cfg(test)]
pub(crate) fn sdc_failpoint_lock() -> &'static std::sync::RwLock<()> {
    static LOCK: std::sync::OnceLock<std::sync::RwLock<()>> = std::sync::OnceLock::new();
    LOCK.get_or_init(|| std::sync::RwLock::new(()))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;
    use std::path::PathBuf;
    use std::sync::atomic::{AtomicU64, Ordering};

    static TEST_COUNTER: AtomicU64 = AtomicU64::new(0);

    fn temp_dir(name: &str) -> PathBuf {
        let id = TEST_COUNTER.fetch_add(1, Ordering::Relaxed);
        let p = std::env::temp_dir().join(format!(
            "epochfork_forensics_e2e_{}_{}_{}",
            name,
            std::process::id(),
            id
        ));
        let _ = fs::remove_dir_all(&p);
        fs::create_dir_all(&p).unwrap();
        p
    }

    #[test]
    fn end_to_end_watchdog_divergence_sdc_triage_and_bundle_v2_export() {
        let _sdc_lock = crate::sdc_failpoint_lock()
            .read()
            .unwrap_or_else(|e| e.into_inner());
        let dir = temp_dir("e2e_pipeline");

        // 1. Multi-signal watchdog detects MoE load imbalance & loss spike on rank 3.
        let mut wd = AdaptiveMultiSignalWatchdog::new(MultiSignalWatchdogConfig::default()).unwrap();
        for step in 0..12u64 {
            assert!(wd
                .observe_batch(&[
                    SignalSample {
                        step,
                        signal: SignalKind::Loss,
                        value: 2.2 - step as f64 * 0.02,
                        rank: Some(3),
                    },
                    SignalSample {
                        step,
                        signal: SignalKind::MoeLoadImbalance,
                        value: 1.05,
                        rank: Some(3),
                    },
                ])
                .is_empty());
        }

        let alerts = wd.observe_batch(&[
            SignalSample {
                step: 12,
                signal: SignalKind::Loss,
                value: 14.2,
                rank: Some(3),
            },
            SignalSample {
                step: 12,
                signal: SignalKind::MoeLoadImbalance,
                value: 4.8,
                rank: Some(3),
            },
        ]);
        assert_eq!(alerts.len(), 2);

        // 2. Cross-rank divergence pinpoints rank 3 on node gpu-rack4-n2.
        let metrics = vec![
            RankMetric {
                rank: 0,
                node_id: "gpu-rack4-n1".into(),
                loss: 1.96,
                grad_norm: 1.02,
                output_checksum: 0xABCD_1234,
            },
            RankMetric {
                rank: 1,
                node_id: "gpu-rack4-n1".into(),
                loss: 1.97,
                grad_norm: 1.00,
                output_checksum: 0xABCD_1234,
            },
            RankMetric {
                rank: 2,
                node_id: "gpu-rack4-n2".into(),
                loss: 1.95,
                grad_norm: 0.99,
                output_checksum: 0xABCD_1234,
            },
            RankMetric {
                rank: 3,
                node_id: "gpu-rack4-n2".into(),
                loss: 14.2,
                grad_norm: 62.0,
                output_checksum: 0xBAD0_C0DE,
            },
        ];
        let div = detect_rank_divergence(12, &metrics, 0.05).expect("expected rank 3 outlier");
        assert_eq!(div.outlier_ranks.len(), 1);
        let suspect = &div.outlier_ranks[0];
        assert_eq!(suspect.rank, 3);

        // 3. Automated SDC discriminator replays on healthy GPU -> spike vanishes -> HardwareSdc.
        let oracle = MockReplayOracle::with_outcome(ReplayOutcome {
            reproduced_spike: false,
            replay_loss: 1.96,
            replay_grad_norm: 1.01,
            replay_checksum: 0xABCD_1234,
            healthy_node_id: "gpu-canary-0".into(),
        });
        let verdict = SdcDiscriminator::triage(
            12,
            10,
            &[9001, 9002],
            &suspect.node_id,
            suspect.rank,
            suspect.output_checksum,
            &oracle,
        )
        .unwrap();
        assert!(matches!(
            verdict,
            TriageVerdict::HardwareSdc {
                step: 12,
                suspect_rank: 3,
                ..
            }
        ));

        // 4. Persist full `.epbundle` v2 artifact and reload with BLAKE3 verification.
        let bundle = BlameBundleV2 {
            schema_version: BUNDLE_V2_SCHEMA_VERSION,
            run_id: "moe_8x7b".into(),
            branch: "main".into(),
            target_step: 12,
            provenance: CheckpointProvenance {
                ckpt_root: "/mnt/ckpts".into(),
                pre_ckpt_branch: "main".into(),
                pre_ckpt_step: 10,
                store_root: Some("/mnt/store".into()),
                view_name: "mix@v3".into(),
                view_hash_hex: hex::encode([0x12u8; 32]),
                wal_head_blake3_hex: hex::encode([0x34u8; 32]),
            },
            alerts,
            rank_divergence: Some(div),
            docs: vec![
                BlameDocV2 {
                    doc_id: 9001,
                    tokens: vec![1, 10, 20, 30, 2],
                    domain_id: 1,
                    quality_score: 0.92,
                    sft_loss_mask: Some(vec![0, 0, 1, 1, 1]),
                },
                BlameDocV2::from(epochfork_lineage::BlameDoc {
                    doc_id: 9002,
                    tokens: vec![1, 50, 60, 2],
                    domain_id: 2,
                    quality_score: 0.85,
                }),
            ],
            triage_verdict: Some(verdict),
            logged_loss: 14.2,
            logged_grad_norm: 62.0,
            logged_lr: 3e-4,
            batch_blake3_hex: hex::encode([0x78u8; 32]),
        };

        let out_path = dir.join("moe_step_12.epbundle");
        let _digest = write_bundle_v2(&out_path, &bundle).unwrap();
        let reloaded = read_bundle_v2(&out_path).unwrap();
        assert_eq!(reloaded, bundle);

        let _ = fs::remove_dir_all(&dir);
    }
}
