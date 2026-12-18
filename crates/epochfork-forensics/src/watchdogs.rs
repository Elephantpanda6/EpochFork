//! Adaptive Multi-Signal Watchdog for LLM, MoE, and RLHF/GRPO training forensics.
//!
//! Tracks per-`(SignalKind, Option<rank>)` EWMA + Holt linear trend + detrended residual MAD:
//! - Immediate NaN / Inf detection without polluting healthy baselines.
//! - Upward spike detection across loss, gradient norm, MoE imbalance/drop/z-loss, attention
//!   logits, parameter update ratios, and RL KL divergence.
//! - Downward collapse detection for entropy signals (`MoeRouterEntropy`, `RlPolicyEntropy`).
//! - Zero-false-positive tracking of smooth LR/loss decay and automatic recovery after
//!   sustained regime shifts (`regime_shift_reset_limit`).

use crate::ForensicsError;
use epochfork_core::debug::{check_invariant, debug_config, record_event};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, HashMap, VecDeque};

const MAX_DETREND_WINDOW: usize = 10_000;

fn default_scale_floor() -> f64 {
    1e-4
}

/// Monitored training stability signal across dense, MoE, and RL post-training runs.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
pub enum SignalKind {
    Loss,
    GradNorm,
    MoeRouterEntropy,
    MoeLoadImbalance,
    MoeTokenDropRate,
    MoeZLoss,
    AttentionMaxLogit,
    ParamUpdateRatio,
    RlKlDivergence,
    RlPolicyEntropy,
}

impl SignalKind {
    /// Returns all 10 built-in forensic signal kinds in deterministic order.
    pub const fn all() -> [SignalKind; 10] {
        [
            SignalKind::Loss,
            SignalKind::GradNorm,
            SignalKind::MoeRouterEntropy,
            SignalKind::MoeLoadImbalance,
            SignalKind::MoeTokenDropRate,
            SignalKind::MoeZLoss,
            SignalKind::AttentionMaxLogit,
            SignalKind::ParamUpdateRatio,
            SignalKind::RlKlDivergence,
            SignalKind::RlPolicyEntropy,
        ]
    }

    /// True for signals where sharp downward collapse is a critical failure mode.
    pub const fn default_detect_collapse(self) -> bool {
        matches!(
            self,
            SignalKind::MoeRouterEntropy | SignalKind::RlPolicyEntropy
        )
    }

    /// Canonical short name for structured diagnostics.
    pub const fn as_str(self) -> &'static str {
        match self {
            SignalKind::Loss => "loss",
            SignalKind::GradNorm => "grad_norm",
            SignalKind::MoeRouterEntropy => "moe_router_entropy",
            SignalKind::MoeLoadImbalance => "moe_load_imbalance",
            SignalKind::MoeTokenDropRate => "moe_token_drop_rate",
            SignalKind::MoeZLoss => "moe_z_loss",
            SignalKind::AttentionMaxLogit => "attention_max_logit",
            SignalKind::ParamUpdateRatio => "param_update_ratio",
            SignalKind::RlKlDivergence => "rl_kl_divergence",
            SignalKind::RlPolicyEntropy => "rl_policy_entropy",
        }
    }
}

/// Per-signal detector parameters for `AdaptiveMultiSignalWatchdog`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SignalRule {
    /// EWMA smoothing factor in `(0.0, 1.0]`.
    pub ewma_alpha: f64,
    /// Rolling window length of detrended residuals used for MAD scale estimation.
    pub detrend_window: usize,
    /// Modified z-score threshold above which an observation triggers a `ForensicAlert`.
    pub z_score_threshold: f64,
    /// Minimum finite baseline observations before z-score alerting activates.
    pub warmup_steps: usize,
    /// Number of consecutive finite alerts before auto-recovering to the new regime.
    pub regime_shift_reset_limit: usize,
    /// When true, also flags sharp negative z-scores (entropy collapse).
    #[serde(default)]
    pub detect_collapse: bool,
    /// Scale floor preventing divide-by-zero on low-variance or clipped signals.
    #[serde(default = "default_scale_floor")]
    pub scale_floor: f64,
}

impl SignalRule {
    pub fn validate(&self, label: &str) -> Result<(), ForensicsError> {
        if !self.ewma_alpha.is_finite() || self.ewma_alpha <= 0.0 || self.ewma_alpha > 1.0 {
            return Err(ForensicsError::InvalidConfig(format!(
                "{label}: ewma_alpha ({}) must be finite and in (0.0, 1.0]",
                self.ewma_alpha
            )));
        }
        if self.detrend_window < 4 || self.detrend_window > MAX_DETREND_WINDOW {
            return Err(ForensicsError::InvalidConfig(format!(
                "{label}: detrend_window ({}) must be in [4, {MAX_DETREND_WINDOW}]",
                self.detrend_window
            )));
        }
        if !self.z_score_threshold.is_finite() || self.z_score_threshold <= 0.0 {
            return Err(ForensicsError::InvalidConfig(format!(
                "{label}: z_score_threshold ({}) must be finite and > 0.0",
                self.z_score_threshold
            )));
        }
        if self.warmup_steps < 2 || self.warmup_steps > self.detrend_window {
            return Err(ForensicsError::InvalidConfig(format!(
                "{label}: warmup_steps ({}) must be in [2, detrend_window ({})]",
                self.warmup_steps, self.detrend_window
            )));
        }
        if self.regime_shift_reset_limit == 0 {
            return Err(ForensicsError::InvalidConfig(format!(
                "{label}: regime_shift_reset_limit must be >= 1"
            )));
        }
        if !self.scale_floor.is_finite() || self.scale_floor <= 0.0 {
            return Err(ForensicsError::InvalidConfig(format!(
                "{label}: scale_floor ({}) must be finite and > 0.0",
                self.scale_floor
            )));
        }
        Ok(())
    }
}

/// Configuration for `AdaptiveMultiSignalWatchdog` with global defaults and per-signal overrides.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MultiSignalWatchdogConfig {
    pub default_ewma_alpha: f64,
    pub default_detrend_window: usize,
    pub default_z_score_threshold: f64,
    pub default_warmup_steps: usize,
    pub default_regime_shift_reset_limit: usize,
    #[serde(default)]
    pub per_signal: BTreeMap<SignalKind, SignalRule>,
}

impl Default for MultiSignalWatchdogConfig {
    fn default() -> Self {
        let mut per_signal = BTreeMap::new();
        for kind in SignalKind::all() {
            let (alpha, z_thresh, scale_floor) = match kind {
                SignalKind::Loss => (0.15, 4.5, 1e-4),
                SignalKind::GradNorm => (0.15, 4.5, 1e-3),
                SignalKind::MoeRouterEntropy => (0.12, 4.0, 1e-3),
                SignalKind::MoeLoadImbalance => (0.15, 4.5, 1e-3),
                SignalKind::MoeTokenDropRate => (0.20, 4.0, 1e-3),
                SignalKind::MoeZLoss => (0.15, 4.5, 1e-4),
                SignalKind::AttentionMaxLogit => (0.15, 4.5, 1e-2),
                SignalKind::ParamUpdateRatio => (0.15, 4.5, 1e-5),
                SignalKind::RlKlDivergence => (0.15, 4.0, 1e-4),
                SignalKind::RlPolicyEntropy => (0.12, 4.0, 1e-3),
            };
            per_signal.insert(
                kind,
                SignalRule {
                    ewma_alpha: alpha,
                    detrend_window: 32,
                    z_score_threshold: z_thresh,
                    warmup_steps: 8,
                    regime_shift_reset_limit: 8,
                    detect_collapse: kind.default_detect_collapse(),
                    scale_floor,
                },
            );
        }

        Self {
            default_ewma_alpha: 0.15,
            default_detrend_window: 32,
            default_z_score_threshold: 4.5,
            default_warmup_steps: 8,
            default_regime_shift_reset_limit: 8,
            per_signal,
        }
    }
}

impl MultiSignalWatchdogConfig {
    /// Returns the effective `SignalRule` for `signal`, falling back to global defaults if not
    /// explicitly present in `per_signal`.
    pub fn rule_for(&self, signal: SignalKind) -> SignalRule {
        if let Some(rule) = self.per_signal.get(&signal) {
            return rule.clone();
        }
        SignalRule {
            ewma_alpha: self.default_ewma_alpha,
            detrend_window: self.default_detrend_window,
            z_score_threshold: self.default_z_score_threshold,
            warmup_steps: self.default_warmup_steps,
            regime_shift_reset_limit: self.default_regime_shift_reset_limit,
            detect_collapse: signal.default_detect_collapse(),
            scale_floor: default_scale_floor(),
        }
    }

    /// Validates both global defaults and every per-signal override rule.
    pub fn validate(&self) -> Result<(), ForensicsError> {
        let default_rule = SignalRule {
            ewma_alpha: self.default_ewma_alpha,
            detrend_window: self.default_detrend_window,
            z_score_threshold: self.default_z_score_threshold,
            warmup_steps: self.default_warmup_steps,
            regime_shift_reset_limit: self.default_regime_shift_reset_limit,
            detect_collapse: false,
            scale_floor: default_scale_floor(),
        };
        default_rule.validate("default")?;

        for (&kind, rule) in &self.per_signal {
            rule.validate(kind.as_str())?;
        }
        Ok(())
    }
}

/// Single telemetry observation fed into `AdaptiveMultiSignalWatchdog`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SignalSample {
    pub step: u64,
    pub signal: SignalKind,
    pub value: f64,
    pub rank: Option<usize>,
}

/// Anomaly alert emitted by `AdaptiveMultiSignalWatchdog`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ForensicAlert {
    pub step: u64,
    pub signal: SignalKind,
    pub value: f64,
    pub expected_ewma: f64,
    pub z_score: f64,
    pub rank: Option<usize>,
    pub reason: String,
}

#[derive(Debug, Clone)]
struct ChannelState {
    ewma: Option<f64>,
    trend: f64,
    residuals: VecDeque<f64>,
    observed_count: usize,
    consecutive_alerts: usize,
    shift_buffer: VecDeque<f64>,
}

impl ChannelState {
    fn new(window: usize) -> Self {
        Self {
            ewma: None,
            trend: 0.0,
            residuals: VecDeque::with_capacity(window),
            observed_count: 0,
            consecutive_alerts: 0,
            shift_buffer: VecDeque::with_capacity(16),
        }
    }

    fn predicted(&self, fallback: f64) -> f64 {
        match self.ewma {
            Some(level) => level + self.trend,
            None => fallback,
        }
    }

    fn push_residual(&mut self, residual: f64, max_window: usize) {
        while self.residuals.len() >= max_window {
            self.residuals.pop_front();
        }
        self.residuals.push_back(residual);
    }

    fn update_baseline(&mut self, value: f64, rule: &SignalRule) {
        match self.ewma {
            None => {
                self.ewma = Some(value);
                self.trend = 0.0;
            }
            Some(prev_level) => {
                let pred = prev_level + self.trend;
                let residual = value - pred;
                self.push_residual(residual, rule.detrend_window);
                let alpha = rule.ewma_alpha;
                let new_level = alpha * value + (1.0 - alpha) * pred;
                let beta = (alpha * 0.5).clamp(0.02, 0.25);
                self.trend = beta * (new_level - prev_level) + (1.0 - beta) * self.trend;
                self.ewma = Some(new_level);
            }
        }
        self.observed_count += 1;
    }

    fn apply_regime_reset(&mut self, rule: &SignalRule) {
        if self.shift_buffer.is_empty() {
            return;
        }
        let (med, _) = median_and_mad(&self.shift_buffer);
        self.ewma = Some(med);
        self.trend = 0.0;
        self.residuals.clear();
        let shift_vals = std::mem::take(&mut self.shift_buffer);
        for v in shift_vals {
            self.push_residual(v - med, rule.detrend_window);
        }
        self.observed_count = self.observed_count.max(rule.warmup_steps);
        self.consecutive_alerts = 0;
    }
}

fn median_and_mad(vals: &VecDeque<f64>) -> (f64, f64) {
    if vals.is_empty() {
        return (0.0, 0.0);
    }
    let mut sorted: Vec<f64> = vals.iter().copied().collect();
    sorted.sort_by(|a, b| a.total_cmp(b));
    let med = sorted[sorted.len() / 2];
    let mut devs: Vec<f64> = sorted
        .iter()
        .map(|&v| {
            let d = (v - med).abs();
            if d.is_finite() {
                d
            } else {
                0.0
            }
        })
        .collect();
    devs.sort_by(|a, b| a.total_cmp(b));
    let mad = devs[devs.len() / 2];
    (med, mad)
}

/// Multi-signal online forensic watchdog tracking EWMA + detrended residual MAD independently
/// per `(SignalKind, Option<rank>)`.
#[derive(Debug, Clone)]
pub struct AdaptiveMultiSignalWatchdog {
    config: MultiSignalWatchdogConfig,
    channels: HashMap<(SignalKind, Option<usize>), ChannelState>,
}

impl AdaptiveMultiSignalWatchdog {
    /// Constructs a validated `AdaptiveMultiSignalWatchdog`.
    pub fn new(config: MultiSignalWatchdogConfig) -> Result<Self, ForensicsError> {
        config.validate()?;
        Ok(Self {
            config,
            channels: HashMap::new(),
        })
    }

    pub fn config(&self) -> &MultiSignalWatchdogConfig {
        &self.config
    }

    /// Number of distinct `(SignalKind, Option<rank>)` channels currently tracked.
    pub fn tracked_channels(&self) -> usize {
        self.channels.len()
    }

    /// Clears state for a specific `(signal, rank)` channel.
    pub fn reset_channel(&mut self, signal: SignalKind, rank: Option<usize>) {
        self.channels.remove(&(signal, rank));
    }

    /// Observes a batch of samples and returns all triggered `ForensicAlert`s in order.
    pub fn observe_batch(&mut self, samples: &[SignalSample]) -> Vec<ForensicAlert> {
        let mut alerts = Vec::new();
        for sample in samples {
            if let Some(alert) = self.observe(sample) {
                alerts.push(alert);
            }
        }
        alerts
    }

    /// Observes a single `SignalSample`.
    ///
    /// Returns `Some(ForensicAlert)` immediately on NaN/Inf, upward spikes, or downward entropy
    /// collapse, without polluting the healthy rolling baseline (except upon reaching
    /// `regime_shift_reset_limit` consecutive finite alerts, which triggers automatic recovery).
    pub fn observe(&mut self, sample: &SignalSample) -> Option<ForensicAlert> {
        let rule = self.config.rule_for(sample.signal);
        let key = (sample.signal, sample.rank);
        let state = self
            .channels
            .entry(key)
            .or_insert_with(|| ChannelState::new(rule.detrend_window));

        // 1. Immediate non-finite detection (never pollutes EWMA or residual window).
        if !sample.value.is_finite() {
            let expected = state.predicted(0.0);
            let reason = format!(
                "non-finite {} value ({}) on rank {:?}",
                sample.signal.as_str(),
                sample.value,
                sample.rank
            );
            record_event("forensics", "watchdog.non_finite", &reason, false);
            return Some(ForensicAlert {
                step: sample.step,
                signal: sample.signal,
                value: sample.value,
                expected_ewma: expected,
                z_score: f64::INFINITY,
                rank: sample.rank,
                reason,
            });
        }

        // 2. Anomaly evaluation once warmup has completed.
        if state.observed_count >= rule.warmup_steps {
            let expected = state.predicted(sample.value);
            let residual = sample.value - expected;
            let (med_r, mad_r) = median_and_mad(&state.residuals);

            // Robust scale combining detrended residual MAD, small relative tolerance, and floor.
            let scale = (1.4826 * mad_r)
                .max(expected.abs() * 0.015)
                .max(rule.scale_floor);
            let _ = check_invariant(
                "forensics",
                scale.is_finite() && scale > 0.0,
                "watchdog robust scale must be finite and strictly positive",
            );

            let z_score = (residual - med_r) / scale;
            let is_spike = z_score.is_finite() && z_score > rule.z_score_threshold;
            let is_collapse =
                rule.detect_collapse && z_score.is_finite() && z_score < -rule.z_score_threshold;

            if is_spike || is_collapse {
                state.consecutive_alerts += 1;
                if state.shift_buffer.len() >= rule.regime_shift_reset_limit {
                    state.shift_buffer.pop_front();
                }
                state.shift_buffer.push_back(sample.value);

                let kind_word = if is_collapse { "collapse" } else { "spike" };
                let reason = format!(
                    "{} {kind_word} (value={:.4}, expected={:.4}, z={:.2}, thresh={:.2})",
                    sample.signal.as_str(),
                    sample.value,
                    expected,
                    z_score,
                    rule.z_score_threshold
                );

                if state.consecutive_alerts >= rule.regime_shift_reset_limit {
                    state.apply_regime_reset(&rule);
                    record_event(
                        "forensics",
                        "watchdog.regime_reset",
                        format!(
                            "auto-recovered {} rank {:?} at step {} after {} consecutive alerts",
                            sample.signal.as_str(),
                            sample.rank,
                            sample.step,
                            rule.regime_shift_reset_limit
                        ),
                        true,
                    );
                } else if debug_config().traces_subsystem("forensics") {
                    record_event("forensics", "watchdog.alert", &reason, false);
                }

                return Some(ForensicAlert {
                    step: sample.step,
                    signal: sample.signal,
                    value: sample.value,
                    expected_ewma: expected,
                    z_score,
                    rank: sample.rank,
                    reason,
                });
            }
        }

        // 3. Healthy observation: update EWMA + trend + detrended residual window.
        state.consecutive_alerts = 0;
        state.shift_buffer.clear();
        state.update_baseline(sample.value, &rule);
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn config_validation_accepts_defaults_and_rejects_bad_rules() {
        let cfg = MultiSignalWatchdogConfig::default();
        assert!(cfg.validate().is_ok());
        assert_eq!(cfg.per_signal.len(), 10);

        let mut bad_alpha = cfg.clone();
        bad_alpha.default_ewma_alpha = 0.0;
        assert!(bad_alpha.validate().is_err());

        let mut bad_win = cfg.clone();
        bad_win.default_detrend_window = 2;
        assert!(bad_win.validate().is_err());

        let mut bad_warmup = cfg.clone();
        bad_warmup.default_warmup_steps = 64; // > default_detrend_window (32)
        assert!(bad_warmup.validate().is_err());

        let mut bad_signal = cfg;
        bad_signal
            .per_signal
            .get_mut(&SignalKind::MoeZLoss)
            .unwrap()
            .z_score_threshold = f64::NAN;
        assert!(bad_signal.validate().is_err());
    }

    #[test]
    fn detects_nan_inf_spikes_and_entropy_collapse_per_rank() {
        let mut wd = AdaptiveMultiSignalWatchdog::new(MultiSignalWatchdogConfig::default()).unwrap();

        // Warm up smooth decaying loss on ranks 0 and 1, plus stable MoE router entropy.
        for step in 0..16u64 {
            let loss = 3.0 - (step as f64) * 0.04;
            for rank in [0usize, 1] {
                assert!(wd
                    .observe(&SignalSample {
                        step,
                        signal: SignalKind::Loss,
                        value: loss,
                        rank: Some(rank),
                    })
                    .is_none());
            }
            assert!(wd
                .observe(&SignalSample {
                    step,
                    signal: SignalKind::MoeRouterEntropy,
                    value: 2.05 + if step % 2 == 0 { 0.01 } else { -0.01 },
                    rank: None,
                })
                .is_none());
        }

        // Rank 1 spikes sharply; rank 0 stays healthy.
        let r0 = wd.observe(&SignalSample {
            step: 16,
            signal: SignalKind::Loss,
            value: 3.0 - 16.0 * 0.04,
            rank: Some(0),
        });
        assert!(r0.is_none());

        let r1 = wd
            .observe(&SignalSample {
                step: 16,
                signal: SignalKind::Loss,
                value: 8.5,
                rank: Some(1),
            })
            .expect("expected loss spike on rank 1");
        assert_eq!(r1.rank, Some(1));
        assert_eq!(r1.signal, SignalKind::Loss);
        assert!(r1.z_score > 4.5);

        // NaN on RL KL divergence fires immediately even before warmup!
        let nan_alert = wd
            .observe(&SignalSample {
                step: 16,
                signal: SignalKind::RlKlDivergence,
                value: f64::NAN,
                rank: Some(0),
            })
            .expect("expected immediate NaN alert");
        assert!(nan_alert.value.is_nan());
        assert!(nan_alert.z_score.is_infinite());

        // MoE router entropy collapse (sharp downward drop from ~2.05 to 0.15) triggers alert!
        let collapse = wd
            .observe(&SignalSample {
                step: 16,
                signal: SignalKind::MoeRouterEntropy,
                value: 0.15,
                rank: None,
            })
            .expect("expected MoE router entropy collapse alert");
        assert!(collapse.z_score < -4.0);
        assert!(collapse.reason.contains("collapse"));
    }

    #[test]
    fn auto_recovers_on_sustained_regime_shift() {
        let mut cfg = MultiSignalWatchdogConfig::default();
        cfg.per_signal
            .get_mut(&SignalKind::GradNorm)
            .unwrap()
            .regime_shift_reset_limit = 5;
        let mut wd = AdaptiveMultiSignalWatchdog::new(cfg).unwrap();

        // Warmup in regime A (~1.0)
        for step in 0..12u64 {
            assert!(wd
                .observe(&SignalSample {
                    step,
                    signal: SignalKind::GradNorm,
                    value: 1.0 + (step % 2) as f64 * 0.02,
                    rank: None,
                })
                .is_none());
        }

        // Abrupt permanent shift to regime B (~4.0) (e.g., sequence-length ramp)
        for step in 12..17u64 {
            assert!(
                wd.observe(&SignalSample {
                    step,
                    signal: SignalKind::GradNorm,
                    value: 4.0,
                    rank: None,
                })
                .is_some(),
                "expected alert before reset at step {step}"
            );
        }

        // After 5 consecutive alerts, watchdog auto-recovers -> step 17 at 4.02 is healthy!
        assert!(
            wd.observe(&SignalSample {
                step: 17,
                signal: SignalKind::GradNorm,
                value: 4.02,
                rank: None,
            })
            .is_none(),
            "expected regime recovery after reset limit"
        );
    }
}
