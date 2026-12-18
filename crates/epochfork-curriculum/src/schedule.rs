//! Deterministic multi-domain curriculum annealing schedules.
//!
//! Supports constant, linear, cosine, and stepped milestone weight schedules over
//! training steps `u64`, with strict validation and deterministic `domain_id`-ordered
//! evaluation.

use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};
use thiserror::Error;

/// Errors produced when validating an [`AnnealingSchedule`].
#[derive(Debug, Error, Clone, PartialEq, Eq)]
pub enum ScheduleError {
    #[error("schedule weight list '{context}' must not be empty")]
    EmptyWeights { context: &'static str },

    #[error("duplicate domain_id {domain_id} in '{context}'")]
    DuplicateDomain {
        context: &'static str,
        domain_id: u16,
    },

    #[error("invalid non-finite or negative weight for domain {domain_id} in '{context}'")]
    InvalidWeight {
        context: &'static str,
        domain_id: u16,
    },

    #[error("sum of weights in '{context}' must be finite and > 0")]
    NonPositiveWeightSum { context: &'static str },

    #[error("invalid annealing step range: end_step ({end_step}) must be > start_step ({start_step})")]
    InvalidStepRange { start_step: u64, end_step: u64 },

    #[error("stepped schedule must contain at least one milestone")]
    EmptyMilestones,

    #[error("stepped schedule milestones must have strictly increasing steps (prev={prev_step}, next={next_step})")]
    NonMonotonicMilestones { prev_step: u64, next_step: u64 },
}

/// Deterministic curriculum domain-weight annealing schedule indexed by global step.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum AnnealingSchedule {
    /// Fixed domain weights across all training steps.
    Constant(Vec<(u16, f64)>),
    /// Linearly interpolates domain weights from `start_weights` at `start_step` to
    /// `end_weights` at `end_step`, clamping outside `[start_step, end_step]`.
    Linear {
        start_step: u64,
        end_step: u64,
        start_weights: Vec<(u16, f64)>,
        end_weights: Vec<(u16, f64)>,
    },
    /// Smooth half-cosine S-curve interpolation (`0.5 * (1 - cos(pi * progress))`)
    /// from `start_weights` at `start_step` to `end_weights` at `end_step`.
    Cosine {
        start_step: u64,
        end_step: u64,
        start_weights: Vec<(u16, f64)>,
        end_weights: Vec<(u16, f64)>,
    },
    /// Piecewise-constant schedule holding each milestone's weights until the next
    /// strictly greater milestone step is reached.
    Stepped {
        milestones: Vec<(u64, Vec<(u16, f64)>)>,
    },
}

impl AnnealingSchedule {
    /// Convenience constructor for [`AnnealingSchedule::Constant`].
    pub fn constant(weights: Vec<(u16, f64)>) -> Self {
        Self::Constant(weights)
    }

    /// Convenience constructor for [`AnnealingSchedule::Linear`].
    pub fn linear(
        start_step: u64,
        end_step: u64,
        start_weights: Vec<(u16, f64)>,
        end_weights: Vec<(u16, f64)>,
    ) -> Self {
        Self::Linear {
            start_step,
            end_step,
            start_weights,
            end_weights,
        }
    }

    /// Convenience constructor for [`AnnealingSchedule::Cosine`].
    pub fn cosine(
        start_step: u64,
        end_step: u64,
        start_weights: Vec<(u16, f64)>,
        end_weights: Vec<(u16, f64)>,
    ) -> Self {
        Self::Cosine {
            start_step,
            end_step,
            start_weights,
            end_weights,
        }
    }

    /// Convenience constructor for [`AnnealingSchedule::Stepped`].
    pub fn stepped(milestones: Vec<(u64, Vec<(u16, f64)>)>) -> Self {
        Self::Stepped { milestones }
    }

    /// Validates invariants of this schedule (positive finite weight sums, no duplicate
    /// domain IDs, valid step ranges, and strictly increasing milestones).
    pub fn validate(&self) -> Result<(), ScheduleError> {
        match self {
            Self::Constant(weights) => validate_weights(weights, "constant"),
            Self::Linear {
                start_step,
                end_step,
                start_weights,
                end_weights,
            }
            | Self::Cosine {
                start_step,
                end_step,
                start_weights,
                end_weights,
            } => {
                if end_step <= start_step {
                    return Err(ScheduleError::InvalidStepRange {
                        start_step: *start_step,
                        end_step: *end_step,
                    });
                }
                validate_weights(start_weights, "start_weights")?;
                validate_weights(end_weights, "end_weights")?;
                Ok(())
            }
            Self::Stepped { milestones } => {
                if milestones.is_empty() {
                    return Err(ScheduleError::EmptyMilestones);
                }
                let mut prev: Option<u64> = None;
                for (step, weights) in milestones {
                    if let Some(p) = prev {
                        if *step <= p {
                            return Err(ScheduleError::NonMonotonicMilestones {
                                prev_step: p,
                                next_step: *step,
                            });
                        }
                    }
                    validate_weights(weights, "milestone")?;
                    prev = Some(*step);
                }
                Ok(())
            }
        }
    }

    /// Returns the sorted set of all domain IDs referenced by this schedule.
    pub fn referenced_domains(&self) -> BTreeSet<u16> {
        let mut set = BTreeSet::new();
        match self {
            Self::Constant(weights) => {
                for &(d, _) in weights {
                    set.insert(d);
                }
            }
            Self::Linear {
                start_weights,
                end_weights,
                ..
            }
            | Self::Cosine {
                start_weights,
                end_weights,
                ..
            } => {
                for &(d, _) in start_weights {
                    set.insert(d);
                }
                for &(d, _) in end_weights {
                    set.insert(d);
                }
            }
            Self::Stepped { milestones } => {
                for (_, weights) in milestones {
                    for &(d, _) in weights {
                        set.insert(d);
                    }
                }
            }
        }
        set
    }

    /// Evaluates the schedule at `step`, returning deterministic `(domain_id, weight)` pairs
    /// ordered by ascending `domain_id`.
    pub fn evaluate(&self, step: u64) -> Vec<(u16, f64)> {
        match self {
            Self::Constant(weights) => sorted_weights(weights),
            Self::Linear {
                start_step,
                end_step,
                start_weights,
                end_weights,
            } => {
                let alpha = linear_progress(step, *start_step, *end_step);
                interpolate_weights(start_weights, end_weights, alpha)
            }
            Self::Cosine {
                start_step,
                end_step,
                start_weights,
                end_weights,
            } => {
                let progress = linear_progress(step, *start_step, *end_step);
                let alpha = (0.5 * (1.0 - (std::f64::consts::PI * progress).cos())).clamp(0.0, 1.0);
                interpolate_weights(start_weights, end_weights, alpha)
            }
            Self::Stepped { milestones } => {
                if milestones.is_empty() {
                    return Vec::new();
                }
                let mut selected = &milestones[0].1;
                for (m_step, weights) in milestones {
                    if *m_step <= step {
                        selected = weights;
                    } else {
                        break;
                    }
                }
                sorted_weights(selected)
            }
        }
    }
}

fn validate_weights(weights: &[(u16, f64)], context: &'static str) -> Result<(), ScheduleError> {
    if weights.is_empty() {
        return Err(ScheduleError::EmptyWeights { context });
    }
    let mut seen = BTreeSet::new();
    let mut sum = 0.0f64;
    for &(domain_id, w) in weights {
        if !seen.insert(domain_id) {
            return Err(ScheduleError::DuplicateDomain { context, domain_id });
        }
        if !w.is_finite() || w < 0.0 {
            return Err(ScheduleError::InvalidWeight { context, domain_id });
        }
        sum += w;
    }
    if !sum.is_finite() || sum <= 0.0 {
        return Err(ScheduleError::NonPositiveWeightSum { context });
    }
    Ok(())
}

fn sorted_weights(weights: &[(u16, f64)]) -> Vec<(u16, f64)> {
    let mut map = BTreeMap::new();
    for &(domain_id, w) in weights {
        map.insert(domain_id, w);
    }
    map.into_iter().collect()
}

fn linear_progress(step: u64, start_step: u64, end_step: u64) -> f64 {
    if step <= start_step {
        return 0.0;
    }
    if step >= end_step || end_step <= start_step {
        return 1.0;
    }
    ((step - start_step) as f64 / (end_step - start_step) as f64).clamp(0.0, 1.0)
}

fn interpolate_weights(
    start_weights: &[(u16, f64)],
    end_weights: &[(u16, f64)],
    alpha: f64,
) -> Vec<(u16, f64)> {
    let mut merged: BTreeMap<u16, (f64, f64)> = BTreeMap::new();
    for &(domain_id, w0) in start_weights {
        merged.entry(domain_id).or_insert((0.0, 0.0)).0 = w0;
    }
    for &(domain_id, w1) in end_weights {
        merged.entry(domain_id).or_insert((0.0, 0.0)).1 = w1;
    }
    merged
        .into_iter()
        .map(|(domain_id, (w0, w1))| {
            let w = if alpha <= 0.0 {
                w0
            } else if alpha >= 1.0 {
                w1
            } else {
                (w0 + alpha * (w1 - w0)).max(0.0)
            };
            (domain_id, w)
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn validate_rejects_invalid_schedules() {
        assert!(matches!(
            AnnealingSchedule::Constant(vec![]).validate(),
            Err(ScheduleError::EmptyWeights { .. })
        ));
        assert!(matches!(
            AnnealingSchedule::Constant(vec![(0, 0.5), (0, 0.5)]).validate(),
            Err(ScheduleError::DuplicateDomain { domain_id: 0, .. })
        ));
        assert!(matches!(
            AnnealingSchedule::Constant(vec![(0, -0.1), (1, 1.0)]).validate(),
            Err(ScheduleError::InvalidWeight { domain_id: 0, .. })
        ));
        assert!(matches!(
            AnnealingSchedule::Constant(vec![(0, f64::NAN)]).validate(),
            Err(ScheduleError::InvalidWeight { domain_id: 0, .. })
        ));
        assert!(matches!(
            AnnealingSchedule::Constant(vec![(0, 0.0), (1, 0.0)]).validate(),
            Err(ScheduleError::NonPositiveWeightSum { .. })
        ));
        assert!(matches!(
            AnnealingSchedule::linear(100, 100, vec![(0, 1.0)], vec![(0, 1.0)]).validate(),
            Err(ScheduleError::InvalidStepRange {
                start_step: 100,
                end_step: 100
            })
        ));
        assert!(matches!(
            AnnealingSchedule::stepped(vec![]).validate(),
            Err(ScheduleError::EmptyMilestones)
        ));
        assert!(matches!(
            AnnealingSchedule::stepped(vec![
                (10, vec![(0, 1.0)]),
                (10, vec![(0, 1.0)]),
            ])
            .validate(),
            Err(ScheduleError::NonMonotonicMilestones {
                prev_step: 10,
                next_step: 10
            })
        ));
    }

    #[test]
    fn linear_and_cosine_evaluate_boundaries_and_midpoint() {
        let lin = AnnealingSchedule::linear(
            100,
            200,
            vec![(0, 0.8), (1, 0.2)],
            vec![(0, 0.2), (1, 0.8)],
        );
        lin.validate().unwrap();
        assert_eq!(lin.evaluate(0), vec![(0, 0.8), (1, 0.2)]);
        assert_eq!(lin.evaluate(100), vec![(0, 0.8), (1, 0.2)]);
        let mid = lin.evaluate(150);
        assert!((mid[0].1 - 0.5).abs() < 1e-12);
        assert!((mid[1].1 - 0.5).abs() < 1e-12);
        assert_eq!(lin.evaluate(200), vec![(0, 0.2), (1, 0.8)]);
        assert_eq!(lin.evaluate(500), vec![(0, 0.2), (1, 0.8)]);

        let cos = AnnealingSchedule::cosine(
            0,
            100,
            vec![(0, 1.0), (1, 0.0)],
            vec![(0, 0.0), (1, 1.0)],
        );
        cos.validate().unwrap();
        let q1 = cos.evaluate(25);
        let q2 = cos.evaluate(50);
        let q3 = cos.evaluate(75);
        // Cosine starts slow, crosses 0.5 at midpoint, finishes slow.
        assert!(q1[1].1 > 0.14 && q1[1].1 < 0.15);
        assert!((q2[1].1 - 0.5).abs() < 1e-12);
        assert!(q3[1].1 > 0.85 && q3[1].1 < 0.86);
    }

    #[test]
    fn stepped_evaluates_milestones_piecewise() {
        let sched = AnnealingSchedule::stepped(vec![
            (10, vec![(0, 0.9), (1, 0.1)]),
            (50, vec![(0, 0.5), (1, 0.5)]),
            (100, vec![(0, 0.1), (1, 0.9)]),
        ]);
        sched.validate().unwrap();
        assert_eq!(sched.evaluate(0), vec![(0, 0.9), (1, 0.1)]);
        assert_eq!(sched.evaluate(10), vec![(0, 0.9), (1, 0.1)]);
        assert_eq!(sched.evaluate(49), vec![(0, 0.9), (1, 0.1)]);
        assert_eq!(sched.evaluate(50), vec![(0, 0.5), (1, 0.5)]);
        assert_eq!(sched.evaluate(99), vec![(0, 0.5), (1, 0.5)]);
        assert_eq!(sched.evaluate(100), vec![(0, 0.1), (1, 0.9)]);
        assert_eq!(sched.evaluate(999), vec![(0, 0.1), (1, 0.9)]);
    }
}
