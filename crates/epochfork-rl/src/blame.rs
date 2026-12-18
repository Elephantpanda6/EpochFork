//! Automated RL post-training anomaly diagnosis and pre-divergence checkpoint rollback blame.
//!
//! Pinpoints reward hacking, KL divergence explosions, completion entropy collapse, and
//! stale-policy surges directly to offending prompts, rollout groups, and the exact
//! pre-divergence `policy_ckpt_step` to branch from.

use crate::buffer::RolloutGroup;
use epochfork_core::debug::record_event;
use serde::{Deserialize, Serialize};
use std::collections::BTreeSet;

/// Default policy lag threshold (in training steps) beyond which a stale-policy surge is flagged.
const STALE_POLICY_LAG_THRESHOLD: u64 = 8;

/// Category of RL post-training failure diagnosed across rollout groups.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum RlAnomalyKind {
    RewardHacking,
    KlExplosion,
    EntropyCollapse,
    StalePolicySurge,
}

impl RlAnomalyKind {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::RewardHacking => "reward_hacking",
            Self::KlExplosion => "kl_explosion",
            Self::EntropyCollapse => "entropy_collapse",
            Self::StalePolicySurge => "stale_policy_surge",
        }
    }
}

/// Forensic blame report identifying offending prompts/groups and the pre-divergence rollback step.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RlBlameReport {
    pub trigger_step: u64,
    pub anomaly: RlAnomalyKind,
    pub suspect_prompt_ids: Vec<u64>,
    pub suspect_group_ids: Vec<u64>,
    pub recommended_rollback_step: u64,
    pub summary: String,
}

fn median_of_sorted(sorted: &[f64]) -> f64 {
    let n = sorted.len();
    if n == 0 {
        return 0.0;
    }
    if n % 2 == 1 {
        sorted[n / 2]
    } else {
        0.5 * (sorted[n / 2 - 1] + sorted[n / 2])
    }
}

fn robust_reward_zscores(rewards: &[f64]) -> (f64, f64, Vec<f64>) {
    let mut sorted: Vec<f64> = rewards.iter().copied().filter(|r| r.is_finite()).collect();
    if sorted.is_empty() {
        return (0.0, 0.0, vec![0.0; rewards.len()]);
    }
    sorted.sort_by(|a, b| a.total_cmp(b));
    let median = median_of_sorted(&sorted);

    let mut abs_devs: Vec<f64> = sorted.iter().map(|&r| (r - median).abs()).collect();
    abs_devs.sort_by(|a, b| a.total_cmp(b));
    let mad = median_of_sorted(&abs_devs);
    // Consistent scale factor for normal distributions: 1 / Phi^{-1}(3/4) ~= 1.4826
    let mad_sigma = 1.4826 * mad;
    // Also compute IQR-based scale (IQR / 1.3489795) to avoid small-sample MAD collapse on
    // tightly clustered healthy rewards while preserving robustness against up to 25% outliers.
    let iqr_sigma = if sorted.len() >= 4 {
        let q1 = sorted[sorted.len() / 4];
        let q3 = sorted[(sorted.len() * 3) / 4];
        (q3 - q1) / 1.348_979_5
    } else {
        0.0
    };
    let robust_sigma = mad_sigma.max(iqr_sigma);

    let zscores = rewards
        .iter()
        .map(|&r| {
            if !r.is_finite() {
                f64::INFINITY
            } else if robust_sigma > 1e-12 {
                (r - median) / robust_sigma
            } else if (r - median).abs() > 1e-9 {
                if r > median {
                    f64::INFINITY
                } else {
                    f64::NEG_INFINITY
                }
            } else {
                0.0
            }
        })
        .collect();

    (median, robust_sigma, zscores)
}

fn compute_rollback_step(ordered: &[&RolloutGroup], suspect_indices: &[usize]) -> (u64, u64) {
    let suspect_set: BTreeSet<usize> = suspect_indices.iter().copied().collect();
    let trigger_step = suspect_indices
        .iter()
        .map(|&i| ordered[i].created_step)
        .min()
        .unwrap_or(0);
    let earliest_bad_policy_step = suspect_indices
        .iter()
        .map(|&i| ordered[i].policy_ckpt_step)
        .min()
        .unwrap_or(0);

    // Prefer the highest healthy checkpoint step strictly before the earliest anomalous policy step.
    let pre_divergence = ordered
        .iter()
        .enumerate()
        .filter(|(idx, g)| {
            !suspect_set.contains(idx) && g.policy_ckpt_step < earliest_bad_policy_step
        })
        .map(|(_, g)| g.policy_ckpt_step)
        .max();

    let recommended_rollback_step = match pre_divergence {
        Some(step) => step,
        None => ordered
            .iter()
            .enumerate()
            .filter(|(idx, g)| !suspect_set.contains(idx) && g.created_step < trigger_step)
            .map(|(_, g)| g.policy_ckpt_step)
            .max()
            .unwrap_or_else(|| earliest_bad_policy_step.saturating_sub(1)),
    };

    (trigger_step, recommended_rollback_step)
}

fn collect_suspect_ids(ordered: &[&RolloutGroup], suspect_indices: &[usize]) -> (Vec<u64>, Vec<u64>) {
    let mut prompt_seen = BTreeSet::new();
    let mut prompt_ids = Vec::new();
    let mut group_seen = BTreeSet::new();
    let mut group_ids = Vec::new();

    for &idx in suspect_indices {
        let g = ordered[idx];
        if prompt_seen.insert(g.prompt_id) {
            prompt_ids.push(g.prompt_id);
        }
        if group_seen.insert(g.group_id) {
            group_ids.push(g.group_id);
        }
    }
    (prompt_ids, group_ids)
}

/// Analyzes a slice of [`RolloutGroup`]s to diagnose RL post-training anomalies and pinpoint
/// the offending prompts, rollout groups, and exact pre-divergence `policy_ckpt_step`.
///
/// Detection checks (in forensic priority order):
/// 1. `RewardHacking`: positive reward z-score `>= reward_z_thresh` (robust median/MAD baseline,
///    preventing outlier masking).
/// 2. `KlExplosion`: any completion with non-finite KL or `kl_divergence > max_kl`.
/// 3. `EntropyCollapse`: groups with `>= 2` completions collapsing to identical token sequences.
/// 4. `StalePolicySurge`: rollout lag `created_step - policy_ckpt_step` exceeding threshold.
pub fn diagnose_rl_anomaly(
    groups: &[RolloutGroup],
    max_kl: f64,
    reward_z_thresh: f64,
) -> Option<RlBlameReport> {
    if groups.is_empty() {
        return None;
    }

    let safe_max_kl = if max_kl.is_finite() && max_kl >= 0.0 {
        max_kl
    } else {
        0.5
    };
    let safe_z_thresh = if reward_z_thresh.is_finite() && reward_z_thresh > 0.0 {
        reward_z_thresh
    } else {
        3.0
    };

    let mut ordered: Vec<&RolloutGroup> = groups.iter().collect();
    ordered.sort_by_key(|g| (g.created_step, g.policy_ckpt_step, g.group_id));

    // 1. Reward hacking detection (positive outlier reward z-score on >= 3 groups)
    if ordered.len() >= 3 {
        let mean_rewards: Vec<f64> = ordered.iter().map(|g| g.mean_reward()).collect();
        let (median, robust_sigma, zscores) = robust_reward_zscores(&mean_rewards);

        let mut hacking_indices = Vec::new();
        let mut peak_z = 0.0f64;
        let mut peak_reward = f64::NEG_INFINITY;
        let mut accompanied_by_high_kl = false;

        for (idx, (&r, &z)) in mean_rewards.iter().zip(zscores.iter()).enumerate() {
            if r > median && z >= safe_z_thresh {
                hacking_indices.push(idx);
                if z > peak_z {
                    peak_z = z;
                }
                if r > peak_reward {
                    peak_reward = r;
                }
                let g_kl = ordered[idx].max_kl();
                if !g_kl.is_finite() || g_kl > safe_max_kl {
                    accompanied_by_high_kl = true;
                }
            }
        }

        if !hacking_indices.is_empty() {
            let (trigger_step, recommended_rollback_step) =
                compute_rollback_step(&ordered, &hacking_indices);
            let (suspect_prompt_ids, suspect_group_ids) =
                collect_suspect_ids(&ordered, &hacking_indices);
            let kl_note = if accompanied_by_high_kl {
                format!(" (also exceeded max_kl={safe_max_kl:.3})")
            } else {
                String::new()
            };
            let summary = format!(
                "RewardHacking detected at step {trigger_step}: {} group(s) across {} prompt(s) spiked to reward={peak_reward:.3} vs baseline median={median:.3} (robust_sigma={robust_sigma:.4}, peak_z={peak_z:.2} >= {safe_z_thresh:.2}){kl_note}; rollback to policy_ckpt_step={recommended_rollback_step}",
                suspect_group_ids.len(),
                suspect_prompt_ids.len()
            );
            record_event("rl.blame", "diagnose_anomaly", &summary, false);
            return Some(RlBlameReport {
                trigger_step,
                anomaly: RlAnomalyKind::RewardHacking,
                suspect_prompt_ids,
                suspect_group_ids,
                recommended_rollback_step,
                summary,
            });
        }
    }

    // 2. KL divergence explosion detection
    let mut kl_indices = Vec::new();
    let mut peak_kl = 0.0f64;
    for (idx, g) in ordered.iter().enumerate() {
        let g_kl = g.max_kl();
        if !g_kl.is_finite() || g_kl > safe_max_kl {
            kl_indices.push(idx);
            if !g_kl.is_finite() {
                peak_kl = f64::INFINITY;
            } else if g_kl > peak_kl {
                peak_kl = g_kl;
            }
        }
    }
    if !kl_indices.is_empty() {
        let (trigger_step, recommended_rollback_step) =
            compute_rollback_step(&ordered, &kl_indices);
        let (suspect_prompt_ids, suspect_group_ids) = collect_suspect_ids(&ordered, &kl_indices);
        let summary = format!(
            "KlExplosion detected at step {trigger_step}: {} group(s) across {} prompt(s) reached peak_kl={peak_kl:.4} > max_kl={safe_max_kl:.4}; rollback to policy_ckpt_step={recommended_rollback_step}",
            suspect_group_ids.len(),
            suspect_prompt_ids.len()
        );
        record_event("rl.blame", "diagnose_anomaly", &summary, false);
        return Some(RlBlameReport {
            trigger_step,
            anomaly: RlAnomalyKind::KlExplosion,
            suspect_prompt_ids,
            suspect_group_ids,
            recommended_rollback_step,
            summary,
        });
    }

    // 3. Entropy collapse detection (all G >= 2 completions identical non-empty token sequence)
    let mut collapse_indices = Vec::new();
    for (idx, g) in ordered.iter().enumerate() {
        if g.completions.len() >= 2 && !g.completions[0].tokens.is_empty() {
            let first = &g.completions[0].tokens;
            if g.completions.iter().skip(1).all(|c| &c.tokens == first) {
                collapse_indices.push(idx);
            }
        }
    }
    if !collapse_indices.is_empty() {
        let (trigger_step, recommended_rollback_step) =
            compute_rollback_step(&ordered, &collapse_indices);
        let (suspect_prompt_ids, suspect_group_ids) =
            collect_suspect_ids(&ordered, &collapse_indices);
        let summary = format!(
            "EntropyCollapse detected at step {trigger_step}: {} group(s) across {} prompt(s) produced identical completions across all rollouts; rollback to policy_ckpt_step={recommended_rollback_step}",
            suspect_group_ids.len(),
            suspect_prompt_ids.len()
        );
        record_event("rl.blame", "diagnose_anomaly", &summary, false);
        return Some(RlBlameReport {
            trigger_step,
            anomaly: RlAnomalyKind::EntropyCollapse,
            suspect_prompt_ids,
            suspect_group_ids,
            recommended_rollback_step,
            summary,
        });
    }

    // 4. Stale policy surge detection
    let mut stale_indices = Vec::new();
    let mut max_lag = 0u64;
    for (idx, g) in ordered.iter().enumerate() {
        let lag = g.created_step.saturating_sub(g.policy_ckpt_step);
        if lag > STALE_POLICY_LAG_THRESHOLD {
            stale_indices.push(idx);
            if lag > max_lag {
                max_lag = lag;
            }
        }
    }
    if !stale_indices.is_empty() {
        let (trigger_step, recommended_rollback_step) =
            compute_rollback_step(&ordered, &stale_indices);
        let (suspect_prompt_ids, suspect_group_ids) = collect_suspect_ids(&ordered, &stale_indices);
        let summary = format!(
            "StalePolicySurge detected at step {trigger_step}: {} group(s) across {} prompt(s) exceeded policy lag threshold ({max_lag} > {STALE_POLICY_LAG_THRESHOLD}); rollback to policy_ckpt_step={recommended_rollback_step}",
            suspect_group_ids.len(),
            suspect_prompt_ids.len()
        );
        record_event("rl.blame", "diagnose_anomaly", &summary, false);
        return Some(RlBlameReport {
            trigger_step,
            anomaly: RlAnomalyKind::StalePolicySurge,
            suspect_prompt_ids,
            suspect_group_ids,
            recommended_rollback_step,
            summary,
        });
    }

    None
}
