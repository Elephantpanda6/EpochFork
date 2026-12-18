//! Policy-versioned RL rollout replay buffer with atomic staleness & KL gating,
//! GRPO group-relative advantage normalization, and deterministic Feistel batch sampling.

use crate::RlError;
use blake3::Hasher;
use epochfork_core::debug::{check_invariant, record_event};
use epochfork_core::FeistelPermutation;
use serde::{Deserialize, Serialize};
use std::collections::VecDeque;

/// Default numerical stability epsilon for GRPO group-relative advantage normalization.
pub const GRPO_ADVANTAGE_EPS: f64 = 1e-8;

/// Supported online/offline RL post-training algorithms.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
pub enum RlAlgorithm {
    #[default]
    Grpo,
    Dpo,
    Orpo,
    Ppo,
    Rlvr,
}

impl RlAlgorithm {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Grpo => "grpo",
            Self::Dpo => "dpo",
            Self::Orpo => "orpo",
            Self::Ppo => "ppo",
            Self::Rlvr => "rlvr",
        }
    }
}

/// A single generated completion belonging to a prompt rollout group.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CompletionSample {
    pub completion_id: u64,
    pub tokens: Vec<u32>,
    pub ref_logprobs: Vec<f32>,
    pub old_logprobs: Vec<f32>,
    pub verifier_reward: f64,
    pub advantage: f64,
    pub kl_divergence: f64,
}

impl CompletionSample {
    /// Validates basic structural invariants of this completion sample.
    pub fn validate(&self) -> Result<(), RlError> {
        if !self.verifier_reward.is_finite() {
            return Err(RlError::InvalidRollout(format!(
                "completion {} has non-finite verifier_reward {}",
                self.completion_id, self.verifier_reward
            )));
        }
        if !self.advantage.is_finite() {
            return Err(RlError::InvalidRollout(format!(
                "completion {} has non-finite advantage {}",
                self.completion_id, self.advantage
            )));
        }
        if !self.ref_logprobs.is_empty()
            && !self.old_logprobs.is_empty()
            && self.ref_logprobs.len() != self.old_logprobs.len()
        {
            return Err(RlError::InvalidRollout(format!(
                "completion {} ref_logprobs.len() ({}) != old_logprobs.len() ({})",
                self.completion_id,
                self.ref_logprobs.len(),
                self.old_logprobs.len()
            )));
        }
        Ok(())
    }

    /// Computes mean token-level `old_logprob - ref_logprob` if both logprob vectors are present
    /// and non-empty with equal length.
    pub fn empirical_kl(&self) -> Option<f64> {
        if self.old_logprobs.is_empty() || self.old_logprobs.len() != self.ref_logprobs.len() {
            return None;
        }
        let sum: f64 = self
            .old_logprobs
            .iter()
            .zip(self.ref_logprobs.iter())
            .map(|(&old_lp, &ref_lp)| (old_lp as f64) - (ref_lp as f64))
            .sum();
        Some(sum / self.old_logprobs.len() as f64)
    }
}

/// A prompt paired with all completions generated under a single policy checkpoint version.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RolloutGroup {
    pub group_id: u64,
    pub prompt_id: u64,
    pub prompt_tokens: Vec<u32>,
    pub policy_ckpt_step: u64,
    pub policy_branch: String,
    pub completions: Vec<CompletionSample>,
    pub created_step: u64,
}

impl RolloutGroup {
    /// Returns the maximum KL divergence across completions (`f64::INFINITY` if any is non-finite,
    /// `0.0` if empty).
    pub fn max_kl(&self) -> f64 {
        if self.completions.is_empty() {
            return 0.0;
        }
        let mut max_val = f64::NEG_INFINITY;
        for c in &self.completions {
            if !c.kl_divergence.is_finite() {
                return f64::INFINITY;
            }
            if c.kl_divergence > max_val {
                max_val = c.kl_divergence;
            }
        }
        max_val
    }

    /// Returns the arithmetic mean KL divergence across completions (`0.0` if empty).
    pub fn mean_kl(&self) -> f64 {
        if self.completions.is_empty() {
            return 0.0;
        }
        let sum: f64 = self.completions.iter().map(|c| c.kl_divergence).sum();
        sum / self.completions.len() as f64
    }

    /// Returns the arithmetic mean verifier reward across completions (`0.0` if empty).
    pub fn mean_reward(&self) -> f64 {
        if self.completions.is_empty() {
            return 0.0;
        }
        let sum: f64 = self.completions.iter().map(|c| c.verifier_reward).sum();
        sum / self.completions.len() as f64
    }

    /// Returns the population standard deviation of verifier rewards across completions.
    pub fn reward_std(&self) -> f64 {
        if self.completions.len() <= 1 {
            return 0.0;
        }
        let mean = self.mean_reward();
        let var: f64 = self
            .completions
            .iter()
            .map(|c| {
                let d = c.verifier_reward - mean;
                d * d
            })
            .sum::<f64>()
            / self.completions.len() as f64;
        var.sqrt()
    }

    /// Computes a deterministic domain-separated BLAKE3 digest covering every field of this group.
    pub fn content_blake3(&self) -> [u8; 32] {
        let mut h = Hasher::new();
        h.update(b"epochfork.rl.rollout_group.v1");
        h.update(&self.group_id.to_le_bytes());
        h.update(&self.prompt_id.to_le_bytes());
        h.update(&(self.prompt_tokens.len() as u64).to_le_bytes());
        for &tok in &self.prompt_tokens {
            h.update(&tok.to_le_bytes());
        }
        h.update(&self.policy_ckpt_step.to_le_bytes());
        h.update(&(self.policy_branch.len() as u64).to_le_bytes());
        h.update(self.policy_branch.as_bytes());
        h.update(&self.created_step.to_le_bytes());
        h.update(&(self.completions.len() as u64).to_le_bytes());
        for c in &self.completions {
            h.update(&c.completion_id.to_le_bytes());
            h.update(&(c.tokens.len() as u64).to_le_bytes());
            for &tok in &c.tokens {
                h.update(&tok.to_le_bytes());
            }
            h.update(&(c.ref_logprobs.len() as u64).to_le_bytes());
            for &lp in &c.ref_logprobs {
                h.update(&lp.to_bits().to_le_bytes());
            }
            h.update(&(c.old_logprobs.len() as u64).to_le_bytes());
            for &lp in &c.old_logprobs {
                h.update(&lp.to_bits().to_le_bytes());
            }
            h.update(&c.verifier_reward.to_bits().to_le_bytes());
            h.update(&c.advantage.to_bits().to_le_bytes());
            h.update(&c.kl_divergence.to_bits().to_le_bytes());
        }
        *h.finalize().as_bytes()
    }
}

/// Configuration for [`PolicyReplayBuffer`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ReplayBufferConfig {
    pub max_groups: usize,
    pub max_policy_staleness_steps: u64,
    pub max_kl_divergence: f64,
    pub algorithm: RlAlgorithm,
}

impl Default for ReplayBufferConfig {
    fn default() -> Self {
        Self {
            max_groups: 4096,
            max_policy_staleness_steps: 4,
            max_kl_divergence: 0.5,
            algorithm: RlAlgorithm::Grpo,
        }
    }
}

impl ReplayBufferConfig {
    /// Validates replay buffer bounds and hyperparameters.
    pub fn validate(&self) -> Result<(), RlError> {
        if self.max_groups == 0 {
            return Err(RlError::InvalidConfig(
                "max_groups must be at least 1".into(),
            ));
        }
        if !self.max_kl_divergence.is_finite() || self.max_kl_divergence < 0.0 {
            return Err(RlError::InvalidConfig(format!(
                "max_kl_divergence must be finite and >= 0.0, got {}",
                self.max_kl_divergence
            )));
        }
        Ok(())
    }
}

/// Result of attempting to admit a [`RolloutGroup`] into [`PolicyReplayBuffer`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum AdmissionOutcome {
    /// Group passed staleness and KL gates and was atomically inserted.
    Admitted { evicted_groups: usize },
    /// Group was generated from a policy checkpoint older than `max_policy_staleness_steps`.
    RejectedStalePolicy {
        policy_ckpt_step: u64,
        current_policy_step: u64,
        staleness: u64,
        max_allowed: u64,
    },
    /// At least one completion exceeded `max_kl_divergence` (or produced non-finite KL).
    RejectedKlExplosion { observed_kl: f64, max_kl: f64 },
    /// Group contained zero completions.
    RejectedEmptyGroup,
    /// At least one completion had a non-finite verifier reward.
    RejectedNonFiniteReward,
}

impl AdmissionOutcome {
    pub fn is_admitted(&self) -> bool {
        matches!(self, Self::Admitted { .. })
    }
}

/// Cumulative telemetry counters for [`PolicyReplayBuffer`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct ReplayBufferStats {
    pub admitted: u64,
    pub evicted_capacity: u64,
    pub evicted_stale: u64,
    pub rejected_stale: u64,
    pub rejected_kl: u64,
    pub rejected_invalid: u64,
    pub batches_sampled: u64,
}

/// Computes GRPO group-relative normalized advantages in-place using [`GRPO_ADVANTAGE_EPS`]:
/// `A_i = (r_i - mean(r)) / (std(r) + eps)` (or `0.0` when all rewards are equal and `eps == 0`).
///
/// Idempotent because it derives advantages purely from `verifier_reward`.
pub fn normalize_grpo_advantages(group: &mut RolloutGroup) {
    normalize_grpo_advantages_with_eps(group, GRPO_ADVANTAGE_EPS);
}

/// Computes GRPO group-relative normalized advantages in-place with an explicit epsilon.
pub fn normalize_grpo_advantages_with_eps(group: &mut RolloutGroup, eps: f64) {
    if group.completions.is_empty() {
        return;
    }
    let safe_eps = if eps.is_finite() && eps >= 0.0 {
        eps
    } else {
        GRPO_ADVANTAGE_EPS
    };

    let n = group.completions.len() as f64;
    let mean = group
        .completions
        .iter()
        .map(|c| c.verifier_reward)
        .sum::<f64>()
        / n;
    let var = group
        .completions
        .iter()
        .map(|c| {
            let d = c.verifier_reward - mean;
            d * d
        })
        .sum::<f64>()
        / n;
    let std = var.sqrt();
    let denom = std + safe_eps;

    if denom == 0.0 || !denom.is_finite() {
        for c in &mut group.completions {
            c.advantage = 0.0;
        }
        return;
    }

    for c in &mut group.completions {
        let adv = (c.verifier_reward - mean) / denom;
        c.advantage = if adv.is_finite() { adv } else { 0.0 };
    }
}

/// Policy-versioned replay buffer enforcing staleness bounds, KL divergence gating,
/// GRPO advantage normalization, and deterministic Feistel-permuted batch sampling.
#[derive(Debug, Clone)]
pub struct PolicyReplayBuffer {
    config: ReplayBufferConfig,
    current_policy_step: u64,
    groups: VecDeque<RolloutGroup>,
    stats: ReplayBufferStats,
}

impl PolicyReplayBuffer {
    /// Creates an empty replay buffer after validating `config`.
    pub fn new(config: ReplayBufferConfig) -> Result<Self, RlError> {
        config.validate()?;
        Ok(Self {
            config,
            current_policy_step: 0,
            groups: VecDeque::new(),
            stats: ReplayBufferStats::default(),
        })
    }

    pub fn config(&self) -> &ReplayBufferConfig {
        &self.config
    }

    pub fn current_policy_step(&self) -> u64 {
        self.current_policy_step
    }

    pub fn len(&self) -> usize {
        self.groups.len()
    }

    pub fn is_empty(&self) -> bool {
        self.groups.is_empty()
    }

    pub fn stats(&self) -> ReplayBufferStats {
        self.stats
    }

    pub fn groups(&self) -> &VecDeque<RolloutGroup> {
        &self.groups
    }

    /// Advances the tracked trainer policy step monotonically and evicts any buffered groups
    /// that now exceed `max_policy_staleness_steps`. Returns the number of evicted groups.
    pub fn advance_policy_step(&mut self, new_policy_step: u64) -> usize {
        if new_policy_step > self.current_policy_step {
            self.current_policy_step = new_policy_step;
        }
        let max_stale = self.config.max_policy_staleness_steps;
        let cur_step = self.current_policy_step;
        let before = self.groups.len();
        self.groups
            .retain(|g| cur_step.saturating_sub(g.policy_ckpt_step) <= max_stale);
        let evicted = before - self.groups.len();
        if evicted > 0 {
            self.stats.evicted_stale += evicted as u64;
            record_event(
                "rl.buffer",
                "evict_stale",
                format!("step={cur_step} evicted={evicted}"),
                true,
            );
        }
        evicted
    }

    /// Atomically evaluates staleness and KL gates for `group` against `current_policy_step`.
    ///
    /// On admission under `Grpo` or `Rlvr`, group-relative advantages are normalized in-place.
    /// Rejected groups never modify buffered entries.
    pub fn push_group(
        &mut self,
        mut group: RolloutGroup,
        current_policy_step: u64,
    ) -> Result<AdmissionOutcome, RlError> {
        if current_policy_step > self.current_policy_step {
            self.current_policy_step = current_policy_step;
        }
        let effective_step = self.current_policy_step;

        if group.completions.is_empty() {
            self.stats.rejected_invalid += 1;
            record_event(
                "rl.buffer",
                "reject_empty",
                format!("group_id={}", group.group_id),
                false,
            );
            return Ok(AdmissionOutcome::RejectedEmptyGroup);
        }

        if group
            .completions
            .iter()
            .any(|c| !c.verifier_reward.is_finite())
        {
            self.stats.rejected_invalid += 1;
            record_event(
                "rl.buffer",
                "reject_non_finite_reward",
                format!("group_id={}", group.group_id),
                false,
            );
            return Ok(AdmissionOutcome::RejectedNonFiniteReward);
        }

        // 1. Staleness gate
        let staleness = effective_step.saturating_sub(group.policy_ckpt_step);
        if staleness > self.config.max_policy_staleness_steps {
            self.stats.rejected_stale += 1;
            record_event(
                "rl.buffer",
                "reject_stale",
                format!(
                    "group_id={} ckpt_step={} cur_step={} staleness={} max={}",
                    group.group_id,
                    group.policy_ckpt_step,
                    effective_step,
                    staleness,
                    self.config.max_policy_staleness_steps
                ),
                false,
            );
            return Ok(AdmissionOutcome::RejectedStalePolicy {
                policy_ckpt_step: group.policy_ckpt_step,
                current_policy_step: effective_step,
                staleness,
                max_allowed: self.config.max_policy_staleness_steps,
            });
        }

        // 2. KL divergence gate (fail closed on NaN/Inf or > max_kl_divergence)
        let observed_kl = group.max_kl();
        if !observed_kl.is_finite() || observed_kl > self.config.max_kl_divergence {
            self.stats.rejected_kl += 1;
            record_event(
                "rl.buffer",
                "reject_kl",
                format!(
                    "group_id={} observed_kl={} max_kl={}",
                    group.group_id, observed_kl, self.config.max_kl_divergence
                ),
                false,
            );
            return Ok(AdmissionOutcome::RejectedKlExplosion {
                observed_kl,
                max_kl: self.config.max_kl_divergence,
            });
        }

        // 3. Normalize GRPO/RLVR group-relative advantages prior to admission
        if matches!(self.config.algorithm, RlAlgorithm::Grpo | RlAlgorithm::Rlvr) {
            normalize_grpo_advantages(&mut group);
            let all_finite = group.completions.iter().all(|c| c.advantage.is_finite());
            check_invariant(
                "rl.buffer",
                all_finite,
                "GRPO advantage normalization produced non-finite value",
            )
            .map_err(RlError::Invariant)?;
        }

        // 4. Evict any stale buffered entries first, then FIFO capacity eviction
        let stale_evicted = self.advance_policy_step(effective_step);
        let mut cap_evicted = 0usize;
        while self.groups.len() >= self.config.max_groups {
            self.groups.pop_front();
            cap_evicted += 1;
        }
        if cap_evicted > 0 {
            self.stats.evicted_capacity += cap_evicted as u64;
        }

        let group_id = group.group_id;
        self.groups.push_back(group);
        self.stats.admitted += 1;

        check_invariant(
            "rl.buffer",
            self.groups.len() <= self.config.max_groups,
            "PolicyReplayBuffer exceeded max_groups capacity invariant",
        )
        .map_err(RlError::Invariant)?;

        let evicted_groups = stale_evicted + cap_evicted;
        record_event(
            "rl.buffer",
            "admit_group",
            format!(
                "group_id={} algo={} len={} evicted={}",
                group_id,
                self.config.algorithm.as_str(),
                self.groups.len(),
                evicted_groups
            ),
            true,
        );
        Ok(AdmissionOutcome::Admitted { evicted_groups })
    }

    /// Re-normalizes GRPO group-relative advantages across all currently buffered rollout groups.
    pub fn normalize_grpo_advantages(&mut self) {
        for group in &mut self.groups {
            normalize_grpo_advantages(group);
        }
    }

    /// Deterministically samples up to `batch_size` rollout groups without replacement using
    /// an O(1)-memory BLAKE3-Feistel bijection keyed by `seed`.
    pub fn sample_groups(&mut self, batch_size: usize, seed: u64) -> Vec<RolloutGroup> {
        let n = self.groups.len();
        let take = batch_size.min(n);
        if take == 0 {
            return Vec::new();
        }
        let domain_hash = *blake3::hash(b"epochfork.rl.replay_sample.v1").as_bytes();
        let perm = FeistelPermutation::new(n as u64, &domain_hash, 0, seed);
        let mut batch = Vec::with_capacity(take);
        for i in 0..take {
            let idx = perm.permute(i as u64) as usize;
            if let Some(g) = self.groups.get(idx) {
                batch.push(g.clone());
            }
        }
        self.stats.batches_sampled += 1;
        record_event(
            "rl.buffer",
            "sample_groups",
            format!("take={} pool={} seed={}", batch.len(), n, seed),
            true,
        );
        batch
    }
}
