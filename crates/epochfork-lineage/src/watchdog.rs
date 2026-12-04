//! Online robust Median + MAD loss/gradient-norm spike & NaN anomaly watchdog.

use serde::{Deserialize, Serialize};
use std::collections::VecDeque;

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
}

impl SpikeWatchdog {
    pub fn new(window: usize, warmup: usize, sigma: f64) -> Self {
        let warmup = warmup.max(4);
        let window = window.max(warmup).max(8);
        let sigma = if sigma.is_finite() {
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
        }
    }

    fn median_and_mad(vals: &VecDeque<f64>) -> (f64, f64) {
        if vals.is_empty() {
            return (0.0, 0.0);
        }
        let mut sorted: Vec<f64> = vals.iter().copied().collect();
        sorted.sort_by(|a, b| a.total_cmp(b));
        let med = sorted[sorted.len() / 2];
        let mut devs: Vec<f64> = sorted.iter().map(|v| (v - med).abs()).collect();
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
        let (med_l, mad_l) = Self::median_and_mad(&self.losses);
        let (med_g, mad_g) = Self::median_and_mad(&self.gnorms);

        if !loss.is_finite() {
            return Some(SpikeAlert {
                step,
                reason: format!("non-finite loss ({loss})"),
                loss,
                baseline_median_loss: med_l,
                grad_norm,
                baseline_median_grad_norm: med_g,
                doc_ids: doc_ids.to_vec(),
            });
        }
        if !grad_norm.is_finite() {
            return Some(SpikeAlert {
                step,
                reason: format!("non-finite grad_norm ({grad_norm})"),
                loss,
                baseline_median_loss: med_l,
                grad_norm,
                baseline_median_grad_norm: med_g,
                doc_ids: doc_ids.to_vec(),
            });
        }

        if self.losses.len() >= self.warmup {
            let scale_l = (1.4826 * mad_l).max(0.05);
            let scale_g = (1.4826 * mad_g).max(0.25);
            let loss_thresh = med_l + self.sigma * scale_l;
            let grad_thresh = med_g + self.sigma * scale_g;

            if loss > loss_thresh || grad_norm > grad_thresh {
                let reason = if loss > loss_thresh && grad_norm > grad_thresh {
                    format!(
                        "loss ({loss:.4} > {loss_thresh:.4}) AND grad_norm ({grad_norm:.4} > {grad_thresh:.4}) spike"
                    )
                } else if loss > loss_thresh {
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

        if self.losses.len() == self.window {
            self.losses.pop_front();
        }
        if self.gnorms.len() == self.window {
            self.gnorms.pop_front();
        }
        self.losses.push_back(loss);
        self.gnorms.push_back(grad_norm);
        None
    }
}
