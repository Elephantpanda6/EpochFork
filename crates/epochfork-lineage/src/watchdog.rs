//! Online robust Median + MAD loss/gradient-norm spike & NaN anomaly watchdog.
//!
//! Features:
//! - Immediate non-finite detection (reporting both loss and grad_norm when both are non-finite).
//! - Scale-relative MAD floors (detecting spikes even under `clip_grad_norm_(1.0)` or low SFT loss).
//! - Automatic regime-shift recovery after sustained consecutive finite alerts (preventing
//!   permanent alert lockout on legitimate LR/curriculum shifts).
//! - Resume warm-start via `seed_from_records`.

use crate::wal::StepLineageRecord;
use serde::{Deserialize, Serialize};
use std::collections::VecDeque;

const MAX_WATCHDOG_WINDOW: usize = 10_000;
const REGIME_RECOVERY_STREAK: usize = 8;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SpikeAlert {
    pub step: u64,
    pub reason: String,
    pub loss: f64,
    pub baseline_median_loss: f64,
    pub grad_norm: f64,
    pub baseline_median_grad_norm: f64,
    pub doc_ids: Vec<u64>,
}

pub struct SpikeWatchdog {
    window: usize,
    warmup: usize,
    sigma: f64,
    losses: VecDeque<f64>,
    gnorms: VecDeque<f64>,
    consecutive_alerts: usize,
}

impl SpikeWatchdog {
    pub fn new(window: usize, warmup: usize, sigma: f64) -> Self {
        let warmup = warmup.clamp(4, MAX_WATCHDOG_WINDOW);
        let window = window.max(warmup).clamp(8, MAX_WATCHDOG_WINDOW);
        let sigma = if sigma.is_finite() && sigma > 0.0 {
            sigma.max(1.5)
        } else {
            4.5
        };
        Self {
            window,
            warmup,
            sigma,
            losses: VecDeque::with_capacity(window),
            gnorms: VecDeque::with_capacity(window),
            consecutive_alerts: 0,
        }
    }

    /// Seeds the rolling baseline window from the trailing healthy records of an existing WAL
    /// on run resume so anomaly detection is immediately active without a blind warmup gap.
    pub fn seed_from_records(&mut self, records: &[StepLineageRecord]) {
        let start = records.len().saturating_sub(self.window);
        for rec in &records[start..] {
            if rec.loss.is_finite() && rec.grad_norm.is_finite() {
                self.push_baseline(rec.loss, rec.grad_norm);
            }
        }
        self.consecutive_alerts = 0;
    }

    fn push_baseline(&mut self, loss: f64, grad_norm: f64) {
        if self.losses.len() == self.window {
            self.losses.pop_front();
        }
        if self.gnorms.len() == self.window {
            self.gnorms.pop_front();
        }
        self.losses.push_back(loss);
        self.gnorms.push_back(grad_norm);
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
            .map(|v| {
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

    /// Observes `(step, loss, grad_norm, doc_ids)`. Returns `Some(SpikeAlert)` immediately
    /// on NaN/Inf or robust MAD anomaly without polluting the healthy baseline window.
    pub fn observe(
        &mut self,
        step: u64,
        loss: f64,
        grad_norm: f64,
        doc_ids: &[u64],
    ) -> Option<SpikeAlert> {
        // Check non-finite inputs first (before sorting medians) and report both if both bad.
        let loss_bad = !loss.is_finite();
        let grad_bad = !grad_norm.is_finite();
        if loss_bad || grad_bad {
            let (med_l, _) = Self::median_and_mad(&self.losses);
            let (med_g, _) = Self::median_and_mad(&self.gnorms);
            let reason = if loss_bad && grad_bad {
                format!("non-finite loss ({loss}) AND grad_norm ({grad_norm})")
            } else if loss_bad {
                format!("non-finite loss ({loss})")
            } else {
                format!("non-finite grad_norm ({grad_norm})")
            };
            return Some(SpikeAlert {
                step,
                reason,
                loss,
                baseline_median_loss: med_l,
                grad_norm,
                baseline_median_grad_norm: med_g,
                doc_ids: doc_ids.to_vec(),
            });
        }

        if self.losses.len() >= self.warmup {
            let (med_l, mad_l) = Self::median_and_mad(&self.losses);
            let (med_g, mad_g) = Self::median_and_mad(&self.gnorms);

            // Scale-relative floors allow detecting grad spikes under `clip_grad_norm_(1.0)`
            // and loss spikes in low-loss SFT/RLHF runs (BUG-18).
            let scale_l = (1.4826 * mad_l).max(med_l.abs() * 0.02).max(1e-4);
            let scale_g = (1.4826 * mad_g).max(med_g.abs() * 0.05).max(1e-3);
            let loss_thresh = med_l + self.sigma * scale_l;
            let grad_thresh = med_g + self.sigma * scale_g;

            let loss_spike = loss_thresh.is_finite() && loss > loss_thresh;
            let grad_spike = grad_thresh.is_finite() && grad_norm > grad_thresh;

            if loss_spike || grad_spike {
                self.consecutive_alerts += 1;
                // Prevent permanent baseline lockout on legitimate regime shifts (LR warmup,
                // curriculum shift, sequence-length ramp) by admitting sustained finite shifts.
                if self.consecutive_alerts >= REGIME_RECOVERY_STREAK {
                    self.push_baseline(loss, grad_norm);
                }
                let reason = if loss_spike && grad_spike {
                    format!(
                        "loss ({loss:.4} > {loss_thresh:.4}) AND grad_norm ({grad_norm:.4} > {grad_thresh:.4}) spike"
                    )
                } else if loss_spike {
                    format!("loss spike ({loss:.4} > {loss_thresh:.4}, med={med_l:.4})")
                } else {
                    format!("grad_norm spike ({grad_norm:.4} > {grad_thresh:.4}, med={med_g:.4})")
                };
                return Some(SpikeAlert {
                    step,
                    reason,
                    loss,
                    baseline_median_loss: med_l,
                    grad_norm,
                    baseline_median_grad_norm: med_g,
                    doc_ids: doc_ids.to_vec(),
                });
            }
        }

        self.consecutive_alerts = 0;
        self.push_baseline(loss, grad_norm);
        None
    }
}
