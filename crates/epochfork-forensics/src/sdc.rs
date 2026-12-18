//! Automated Silent Data Corruption (SDC) vs. Toxic-Data Discriminator.
//!
//! Large-scale GPU clusters suffer silent bitflips (HBM ECC misses, tensor-core voltage droop,
//! NVLink corruption) that look identical to toxic training batches in aggregate loss curves.
//! This module separates them cleanly:
//! 1. `detect_rank_divergence`: flags outlier ranks whose loss, gradient norm, or replicated
//!    output checksum deviates from the peer median / majority consensus.
//! 2. `SdcDiscriminator::triage`: replays the suspect micro-batch from `pre_ckpt_step` on a
//!    verified healthy GPU via the pluggable `HealthyReplayOracle` trait:
//!    - Spike reproduces on healthy hardware -> `TriageVerdict::ToxicData` (quarantine docs).
//!    - Spike vanishes / checksum mismatches -> `TriageVerdict::HardwareSdc` (cordon node).
//!    - Non-isolated replay or missing lineage -> `TriageVerdict::Inconclusive`.

use crate::ForensicsError;
use epochfork_core::debug::{check_failpoint, check_invariant, debug_config, record_event};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, HashMap};
use std::sync::Mutex;

/// Per-rank step telemetry used to detect cross-rank divergence.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RankMetric {
    pub rank: usize,
    pub node_id: String,
    pub loss: f64,
    pub grad_norm: f64,
    pub output_checksum: u64,
}

/// Detailed diagnostic record for a single outlier rank.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RankOutlier {
    pub rank: usize,
    pub node_id: String,
    pub loss: f64,
    pub grad_norm: f64,
    pub output_checksum: u64,
    pub loss_rel_diff: f64,
    pub grad_rel_diff: f64,
    pub checksum_mismatch: bool,
    pub reason: String,
}

/// Cross-rank divergence report produced by `detect_rank_divergence`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RankDivergenceReport {
    pub step: u64,
    pub median_loss: f64,
    pub median_grad_norm: f64,
    pub majority_checksum: Option<u64>,
    pub outlier_ranks: Vec<RankOutlier>,
}

fn median_finite(vals: impl Iterator<Item = f64>) -> Option<f64> {
    let mut finite: Vec<f64> = vals.filter(|v| v.is_finite()).collect();
    if finite.is_empty() {
        return None;
    }
    finite.sort_by(|a, b| a.total_cmp(b));
    let mid = finite.len() / 2;
    if finite.len() % 2 == 1 {
        Some(finite[mid])
    } else {
        Some(0.5 * (finite[mid - 1] + finite[mid]))
    }
}

/// Compares per-rank loss, gradient norm, and output checksum against peer medians and strict
/// checksum majority consensus.
///
/// Returns `Some(RankDivergenceReport)` if one or more ranks deviate beyond `rel_tol`, emit
/// non-finite values, or disagree with a strict majority output checksum.
pub fn detect_rank_divergence(
    step: u64,
    metrics: &[RankMetric],
    rel_tol: f64,
) -> Option<RankDivergenceReport> {
    if metrics.len() < 2 {
        return None;
    }
    let tol = if rel_tol.is_finite() && rel_tol >= 0.0 {
        rel_tol
    } else {
        0.05
    };

    let median_loss = median_finite(metrics.iter().map(|m| m.loss)).unwrap_or(0.0);
    let median_grad_norm = median_finite(metrics.iter().map(|m| m.grad_norm)).unwrap_or(0.0);

    // Determine strict majority checksum (> 50% of ranks and >= 2 ranks) so replicated TP/probe
    // passes catch single-bit SDC without false-triggering when DP ranks process distinct batches.
    let mut cksum_counts: HashMap<u64, usize> = HashMap::new();
    for m in metrics {
        *cksum_counts.entry(m.output_checksum).or_insert(0) += 1;
    }
    let majority_checksum = cksum_counts
        .into_iter()
        .filter(|&(_, count)| count >= 2 && count * 2 > metrics.len())
        .max_by_key(|&(_, count)| count)
        .map(|(cksum, _)| cksum);

    let loss_denom = median_loss.abs().max(1e-6);
    let grad_denom = median_grad_norm.abs().max(1e-6);

    let mut outlier_ranks = Vec::new();
    for m in metrics {
        let loss_non_finite = !m.loss.is_finite();
        let grad_non_finite = !m.grad_norm.is_finite();
        let loss_rel_diff = if loss_non_finite {
            f64::INFINITY
        } else {
            (m.loss - median_loss).abs() / loss_denom
        };
        let grad_rel_diff = if grad_non_finite {
            f64::INFINITY
        } else {
            (m.grad_norm - median_grad_norm).abs() / grad_denom
        };
        let checksum_mismatch = majority_checksum.is_some_and(|mc| m.output_checksum != mc);

        let loss_outlier = loss_non_finite || loss_rel_diff > tol;
        let grad_outlier = grad_non_finite || grad_rel_diff > tol;

        if loss_outlier || grad_outlier || checksum_mismatch {
            let mut reasons = Vec::new();
            if loss_non_finite {
                reasons.push(format!("non-finite loss ({})", m.loss));
            } else if loss_outlier {
                reasons.push(format!(
                    "loss {:.4} deviates {:.1}% from median {:.4}",
                    m.loss,
                    loss_rel_diff * 100.0,
                    median_loss
                ));
            }
            if grad_non_finite {
                reasons.push(format!("non-finite grad_norm ({})", m.grad_norm));
            } else if grad_outlier {
                reasons.push(format!(
                    "grad_norm {:.4} deviates {:.1}% from median {:.4}",
                    m.grad_norm,
                    grad_rel_diff * 100.0,
                    median_grad_norm
                ));
            }
            if checksum_mismatch {
                let mc = majority_checksum.unwrap_or(0);
                reasons.push(format!(
                    "output_checksum {:#018x} != majority {mc:#018x}",
                    m.output_checksum
                ));
            }

            outlier_ranks.push(RankOutlier {
                rank: m.rank,
                node_id: m.node_id.clone(),
                loss: m.loss,
                grad_norm: m.grad_norm,
                output_checksum: m.output_checksum,
                loss_rel_diff,
                grad_rel_diff,
                checksum_mismatch,
                reason: reasons.join("; "),
            });
        }
    }

    if outlier_ranks.is_empty() {
        return None;
    }

    record_event(
        "forensics",
        "sdc.rank_divergence",
        format!(
            "step={step} flagged {} outlier rank(s) out of {}",
            outlier_ranks.len(),
            metrics.len()
        ),
        false,
    );

    Some(RankDivergenceReport {
        step,
        median_loss,
        median_grad_norm,
        majority_checksum,
        outlier_ranks,
    })
}

/// Result returned by a healthy replay node re-running `(pre_ckpt_step, doc_ids)`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ReplayOutcome {
    pub reproduced_spike: bool,
    pub replay_loss: f64,
    pub replay_grad_norm: f64,
    pub replay_checksum: u64,
    pub healthy_node_id: String,
}

/// Final automated triage verdict distinguishing toxic data from hardware SDC.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum TriageVerdict {
    ToxicData {
        step: u64,
        doc_ids: Vec<u64>,
        recommended_action: String,
    },
    HardwareSdc {
        step: u64,
        suspect_node_id: String,
        suspect_rank: usize,
        recommended_action: String,
    },
    Inconclusive {
        reason: String,
    },
}

/// Pluggable oracle executing deterministic step replay on a verified healthy GPU node.
pub trait HealthyReplayOracle: Send + Sync {
    fn replay_step(
        &self,
        step: u64,
        pre_ckpt_step: u64,
        doc_ids: &[u64],
    ) -> Result<ReplayOutcome, ForensicsError>;
}

/// Recorded replay invocation for `MockReplayOracle` assertions.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RecordedReplayCall {
    pub step: u64,
    pub pre_ckpt_step: u64,
    pub doc_ids: Vec<u64>,
}

/// Deterministic in-memory `HealthyReplayOracle` for zero-GPU / zero-network testing.
#[derive(Debug)]
pub struct MockReplayOracle {
    default_outcome: ReplayOutcome,
    per_step_outcomes: BTreeMap<u64, ReplayOutcome>,
    injected_error: Option<String>,
    calls: Mutex<Vec<RecordedReplayCall>>,
}

impl MockReplayOracle {
    /// Creates a mock oracle always returning `outcome`.
    pub fn with_outcome(outcome: ReplayOutcome) -> Self {
        Self {
            default_outcome: outcome,
            per_step_outcomes: BTreeMap::new(),
            injected_error: None,
            calls: Mutex::new(Vec::new()),
        }
    }

    /// Registers a step-specific replay outcome override.
    pub fn with_step_outcome(mut self, step: u64, outcome: ReplayOutcome) -> Self {
        self.per_step_outcomes.insert(step, outcome);
        self
    }

    /// Forces `replay_step` to return `Err(ForensicsError::ReplayFailed(msg))`.
    pub fn with_error(mut self, msg: impl Into<String>) -> Self {
        self.injected_error = Some(msg.into());
        self
    }

    /// Returns all replay calls observed by this mock oracle.
    pub fn recorded_calls(&self) -> Vec<RecordedReplayCall> {
        self.calls
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clone()
    }
}

impl HealthyReplayOracle for MockReplayOracle {
    fn replay_step(
        &self,
        step: u64,
        pre_ckpt_step: u64,
        doc_ids: &[u64],
    ) -> Result<ReplayOutcome, ForensicsError> {
        self.calls
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .push(RecordedReplayCall {
                step,
                pre_ckpt_step,
                doc_ids: doc_ids.to_vec(),
            });
        if let Some(ref err) = self.injected_error {
            return Err(ForensicsError::ReplayFailed(err.clone()));
        }
        Ok(self
            .per_step_outcomes
            .get(&step)
            .cloned()
            .unwrap_or_else(|| self.default_outcome.clone()))
    }
}

/// Orchestrates automated SDC vs. Toxic-Data triage via `HealthyReplayOracle`.
pub struct SdcDiscriminator;

impl SdcDiscriminator {
    /// Replays suspect step `step` from `pre_ckpt_step` on a verified healthy GPU via `oracle`:
    /// - Reproduces spike -> `TriageVerdict::ToxicData`
    /// - Spike vanishes or output checksum diverges on healthy GPU -> `TriageVerdict::HardwareSdc`
    /// - Missing lineage, same-node replay, or inconsistent telemetry -> `TriageVerdict::Inconclusive`
    ///
    /// Checks failpoint `"forensics.sdc.replay"` prior to invoking `oracle.replay_step`.
    #[allow(clippy::too_many_arguments)]
    pub fn triage(
        step: u64,
        pre_ckpt_step: u64,
        doc_ids: &[u64],
        suspect_node_id: &str,
        suspect_rank: usize,
        expected_checksum: u64,
        oracle: &dyn HealthyReplayOracle,
    ) -> Result<TriageVerdict, ForensicsError> {
        check_invariant(
            "forensics",
            pre_ckpt_step <= step,
            "pre_ckpt_step must be <= target step for SDC replay",
        )
        .map_err(ForensicsError::InvariantViolation)?;

        if doc_ids.is_empty() {
            return Ok(TriageVerdict::Inconclusive {
                reason: format!("step {step} has empty suspect doc_ids; cannot replay batch"),
            });
        }
        if suspect_node_id.trim().is_empty() {
            return Ok(TriageVerdict::Inconclusive {
                reason: "suspect_node_id is empty; cannot attribute potential hardware SDC".into(),
            });
        }

        check_failpoint("forensics.sdc.replay").map_err(ForensicsError::Failpoint)?;

        let outcome = oracle.replay_step(step, pre_ckpt_step, doc_ids)?;

        if outcome.healthy_node_id.trim().is_empty() {
            return Ok(TriageVerdict::Inconclusive {
                reason: "replay oracle reported an empty healthy_node_id".into(),
            });
        }
        if outcome.healthy_node_id == suspect_node_id {
            return Ok(TriageVerdict::Inconclusive {
                reason: format!(
                    "replay executed on suspect node '{}' itself; re-run on an independent verified node",
                    suspect_node_id
                ),
            });
        }

        let verdict = if outcome.reproduced_spike {
            TriageVerdict::ToxicData {
                step,
                doc_ids: doc_ids.to_vec(),
                recommended_action: format!(
                    "quarantine {} suspect doc(s) via zero-copy MVCC view and fork from clean checkpoint step {pre_ckpt_step}",
                    doc_ids.len()
                ),
            }
        } else if !outcome.replay_loss.is_finite() || !outcome.replay_grad_norm.is_finite() {
            TriageVerdict::Inconclusive {
                reason: format!(
                    "oracle reported reproduced_spike=false yet non-finite replay telemetry (loss={}, grad_norm={})",
                    outcome.replay_loss, outcome.replay_grad_norm
                ),
            }
        } else {
            let checksum_note =
                if expected_checksum != 0 && outcome.replay_checksum != expected_checksum {
                    format!(
                        " (checksum mismatch: suspect={expected_checksum:#018x} vs healthy={:#018x})",
                        outcome.replay_checksum
                    )
                } else {
                    String::new()
                };
            TriageVerdict::HardwareSdc {
                step,
                suspect_node_id: suspect_node_id.to_string(),
                suspect_rank,
                recommended_action: format!(
                    "cordon node '{suspect_node_id}' (rank {suspect_rank}), run GPU ECC/DCGM diagnostics, and resume from step {pre_ckpt_step}{checksum_note}"
                ),
            }
        };

        let detail = if debug_config().traces_subsystem("forensics") {
            format!(
                "step={step} pre_ckpt={pre_ckpt_step} suspect={suspect_node_id}/r{suspect_rank} healthy={} verdict={verdict:?}",
                outcome.healthy_node_id
            )
        } else {
            format!(
                "step={step} suspect={suspect_node_id}/r{suspect_rank} reproduced={}",
                outcome.reproduced_spike
            )
        };
        record_event("forensics", "sdc.triage", detail, true);

        Ok(verdict)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use epochfork_core::debug::{clear_failpoint, register_failpoint, FailpointAction};

    #[test]
    fn detect_rank_divergence_flags_outlier_loss_grad_and_checksum() {
        let healthy = vec![
            RankMetric {
                rank: 0,
                node_id: "node-a".into(),
                loss: 2.01,
                grad_norm: 1.00,
                output_checksum: 0xAAAA_BBBB,
            },
            RankMetric {
                rank: 1,
                node_id: "node-a".into(),
                loss: 2.00,
                grad_norm: 1.02,
                output_checksum: 0xAAAA_BBBB,
            },
            RankMetric {
                rank: 2,
                node_id: "node-b".into(),
                loss: 1.99,
                grad_norm: 0.98,
                output_checksum: 0xAAAA_BBBB,
            },
            RankMetric {
                rank: 3,
                node_id: "node-b".into(),
                loss: 2.02,
                grad_norm: 1.01,
                output_checksum: 0xAAAA_BBBB,
            },
        ];
        assert!(detect_rank_divergence(100, &healthy, 0.05).is_none());

        // Inject silent bitflip on rank 2 (checksum + loss spike)
        let mut corrupted = healthy;
        corrupted[2].loss = 6.50;
        corrupted[2].output_checksum = 0xDEAD_BEEF;

        let report = detect_rank_divergence(101, &corrupted, 0.05).expect("expected outlier");
        assert_eq!(report.step, 101);
        assert_eq!(report.majority_checksum, Some(0xAAAA_BBBB));
        assert_eq!(report.outlier_ranks.len(), 1);
        assert_eq!(report.outlier_ranks[0].rank, 2);
        assert_eq!(report.outlier_ranks[0].node_id, "node-b");
        assert!(report.outlier_ranks[0].checksum_mismatch);
        assert!(report.outlier_ranks[0].loss_rel_diff > 1.0);
    }

    #[test]
    fn discriminator_separates_toxic_data_hardware_sdc_inconclusive_and_failpoint() {
        // 1. Spike reproduces on healthy GPU -> ToxicData
        let toxic_oracle = MockReplayOracle::with_outcome(ReplayOutcome {
            reproduced_spike: true,
            replay_loss: 18.4,
            replay_grad_norm: 95.0,
            replay_checksum: 0x1111_2222,
            healthy_node_id: "node-healthy-0".into(),
        });
        let verdict = SdcDiscriminator::triage(
            42,
            40,
            &[101, 202],
            "node-suspect-3",
            7,
            0x1111_2222,
            &toxic_oracle,
        )
        .unwrap();
        assert!(matches!(
            verdict,
            TriageVerdict::ToxicData { step: 42, ref doc_ids, .. } if doc_ids == &[101, 202]
        ));
        assert_eq!(toxic_oracle.recorded_calls().len(), 1);

        // 2. Spike vanishes + checksum differs on healthy GPU -> HardwareSdc + cordon
        let sdc_oracle = MockReplayOracle::with_outcome(ReplayOutcome {
            reproduced_spike: false,
            replay_loss: 2.01,
            replay_grad_norm: 1.05,
            replay_checksum: 0xAAAA_BBBB,
            healthy_node_id: "node-healthy-1".into(),
        });
        let verdict_sdc = SdcDiscriminator::triage(
            42,
            40,
            &[101, 202],
            "node-suspect-3",
            7,
            0xDEAD_BEEF,
            &sdc_oracle,
        )
        .unwrap();
        match verdict_sdc {
            TriageVerdict::HardwareSdc {
                step,
                suspect_node_id,
                suspect_rank,
                recommended_action,
            } => {
                assert_eq!(step, 42);
                assert_eq!(suspect_node_id, "node-suspect-3");
                assert_eq!(suspect_rank, 7);
                assert!(recommended_action.contains("cordon"));
                assert!(recommended_action.contains("checksum mismatch"));
            }
            other => panic!("expected HardwareSdc, got {other:?}"),
        }

        // 3. Replaying on suspect node itself -> Inconclusive
        let same_node_oracle = MockReplayOracle::with_outcome(ReplayOutcome {
            reproduced_spike: false,
            replay_loss: 2.0,
            replay_grad_norm: 1.0,
            replay_checksum: 0x1234,
            healthy_node_id: "node-suspect-3".into(),
        });
        let inc = SdcDiscriminator::triage(
            42,
            40,
            &[101],
            "node-suspect-3",
            7,
            0x1234,
            &same_node_oracle,
        )
        .unwrap();
        assert!(matches!(inc, TriageVerdict::Inconclusive { .. }));

        // 4. Failpoint `forensics.sdc.replay` interrupts replay cleanly
        let _sdc_lock = crate::sdc_failpoint_lock()
            .write()
            .unwrap_or_else(|e| e.into_inner());
        struct ClearGuard;
        impl Drop for ClearGuard {
            fn drop(&mut self) {
                clear_failpoint("forensics.sdc.replay");
            }
        }
        let _guard = ClearGuard;

        register_failpoint(
            "forensics.sdc.replay",
            FailpointAction::Error("oracle_offline".into()),
        );
        let fp_err = SdcDiscriminator::triage(
            42,
            40,
            &[101],
            "node-suspect-3",
            7,
            0x1234,
            &sdc_oracle,
        )
        .unwrap_err();
        clear_failpoint("forensics.sdc.replay");
        assert!(matches!(fp_err, ForensicsError::Failpoint(_)));
    }
}
