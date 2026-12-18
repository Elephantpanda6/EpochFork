//! EpochFork live multi-domain curriculum mixing, step-based annealing schedules,
//! and zero-rewind Roaring-bitmap document quarantine.

pub mod mixer;
pub mod quarantine;
pub mod schedule;

pub use mixer::{
    CurriculumConfig, CurriculumCursor, CurriculumDraw, CurriculumError, CurriculumSource,
    LiveCurriculumMixer, MockCurriculumSource, DEFAULT_MAX_CONSECUTIVE_SKIPS,
    FAILPOINT_MIXER_NEXT, FAILPOINT_MIXER_REWEIGHT,
};
pub use quarantine::{
    decode_domain_doc_id, encode_domain_doc_id, QuarantineError, QuarantineSkipSet,
    DOMAIN_DOC_KEY_TAG, MAX_DOMAIN_LOCAL_DOC_ID,
};
pub use schedule::{AnnealingSchedule, ScheduleError};

#[cfg(test)]
mod tests {
    use super::*;
    use epochfork_core::debug::{
        clear_failpoint, register_failpoint, snapshot_events, FailpointAction,
    };
    use epochfork_core::{DomainCursorState, DomainStreamSpec};
    use std::collections::HashSet;
    use std::sync::{OnceLock, RwLock};

    /// Coordinates concurrent tests against the process-global failpoint registry so
    /// failpoint-injection tests run exclusively while normal tests execute in parallel.
    fn failpoint_lock() -> &'static RwLock<()> {
        static LOCK: OnceLock<RwLock<()>> = OnceLock::new();
        LOCK.get_or_init(|| RwLock::new(()))
    }

    struct FailpointGuard {
        name: &'static str,
    }

    impl Drop for FailpointGuard {
        fn drop(&mut self) {
            clear_failpoint(self.name);
        }
    }

    fn two_domain_config(schedule: Option<AnnealingSchedule>) -> CurriculumConfig {
        CurriculumConfig {
            view_hash: *blake3::hash(b"epochfork-curriculum-test-view").as_bytes(),
            seed: 0xC0FFEE_1234,
            domains: vec![
                DomainStreamSpec {
                    domain_id: 0,
                    doc_count: 100,
                    weight: 0.8,
                },
                DomainStreamSpec {
                    domain_id: 1,
                    doc_count: 100,
                    weight: 0.2,
                },
            ],
            schedule,
        }
    }

    #[test]
    fn config_default_validates_and_invalid_configs_fail() {
        let def = CurriculumConfig::default();
        assert!(def.validate().is_ok());

        let mut empty = def.clone();
        empty.domains.clear();
        assert!(matches!(
            empty.validate(),
            Err(CurriculumError::InvalidConfig(_))
        ));

        let mut dup = two_domain_config(None);
        dup.domains.push(DomainStreamSpec {
            domain_id: 0,
            doc_count: 10,
            weight: 1.0,
        });
        assert!(matches!(
            dup.validate(),
            Err(CurriculumError::InvalidConfig(_))
        ));

        let bad_sched_cfg = two_domain_config(Some(AnnealingSchedule::Constant(vec![(99, 1.0)])));
        assert!(matches!(
            bad_sched_cfg.validate(),
            Err(CurriculumError::InvalidConfig(_))
        ));
    }

    #[test]
    fn zero_rewind_domain_reweighting_preserves_cursors_and_shifts_distribution() {
        let _read = failpoint_lock().read().unwrap();
        let cfg = two_domain_config(None);
        let mut mixer = LiveCurriculumMixer::new(cfg, QuarantineSkipSet::new()).unwrap();

        let mut seen_d0 = HashSet::new();
        let mut seen_d1 = HashSet::new();
        let mut phase1_d0 = 0usize;

        for _ in 0..60 {
            let draw = mixer.next_doc().unwrap();
            if draw.domain_id == 0 {
                phase1_d0 += 1;
                assert!(
                    seen_d0.insert(draw.local_doc_id),
                    "domain 0 repeated doc {} in epoch 0",
                    draw.local_doc_id
                );
            } else {
                assert!(
                    seen_d1.insert(draw.local_doc_id),
                    "domain 1 repeated doc {} in epoch 0",
                    draw.local_doc_id
                );
            }
        }
        assert!(phase1_d0 > 35, "expected domain 0 majority, got {phase1_d0}");

        let cursors_before = mixer.domain_cursors().to_vec();
        let v1 = mixer.apply_weights(&[(0, 0.1), (1, 0.9)]).unwrap();
        assert_eq!(v1, 1);
        // Zero-rewind invariant: domain cursors must be completely untouched.
        assert_eq!(mixer.domain_cursors(), cursors_before.as_slice());

        // Atomic validation failure must not mutate weights or bump mix_version.
        assert!(mixer.apply_weights(&[(0, 0.0), (1, 0.0)]).is_err());
        assert_eq!(mixer.mix_version(), 1);
        assert_eq!(mixer.domain_cursors(), cursors_before.as_slice());

        let mut phase2_d1 = 0usize;
        for _ in 0..60 {
            let draw = mixer.next_doc().unwrap();
            if draw.domain_id == 0 {
                if mixer.domain_cursors()[0].epoch == 0 {
                    assert!(
                        seen_d0.insert(draw.local_doc_id),
                        "domain 0 repeated doc {} after reweight",
                        draw.local_doc_id
                    );
                }
            } else {
                phase2_d1 += 1;
                if mixer.domain_cursors()[1].epoch == 0 {
                    assert!(
                        seen_d1.insert(draw.local_doc_id),
                        "domain 1 repeated doc {} after reweight",
                        draw.local_doc_id
                    );
                }
            }
        }
        assert!(
            phase2_d1 > 40,
            "expected domain 1 majority after reweight, got {phase2_d1}"
        );
    }

    #[test]
    fn linear_cosine_and_stepped_annealing_schedules_bump_smoothly() {
        let _read = failpoint_lock().read().unwrap();

        // 1. Linear schedule
        let lin_sched = AnnealingSchedule::Linear {
            start_step: 0,
            end_step: 100,
            start_weights: vec![(0, 0.8), (1, 0.2)],
            end_weights: vec![(0, 0.2), (1, 0.8)],
        };
        let mut lin_mixer =
            LiveCurriculumMixer::new(two_domain_config(Some(lin_sched)), QuarantineSkipSet::new())
                .unwrap();
        // Step 0 matches initial weights -> no redundant mix_version bump.
        assert_eq!(lin_mixer.apply_step_schedule(0).unwrap(), 0);
        let _ = lin_mixer.next_doc().unwrap();
        let pos_before = lin_mixer.domain_cursors().to_vec();
        assert_eq!(lin_mixer.apply_step_schedule(50).unwrap(), 1);
        assert_eq!(lin_mixer.domain_cursors(), pos_before.as_slice());
        assert!((lin_mixer.active_weights()[0].1 - 0.5).abs() < 1e-12);
        assert!((lin_mixer.active_weights()[1].1 - 0.5).abs() < 1e-12);
        // Post-end plateau clamps cleanly without redundant version bumps.
        assert_eq!(lin_mixer.apply_step_schedule(100).unwrap(), 2);
        assert_eq!(lin_mixer.apply_step_schedule(150).unwrap(), 2);

        // 2. Cosine schedule
        let cos_sched = AnnealingSchedule::Cosine {
            start_step: 10,
            end_step: 110,
            start_weights: vec![(0, 0.9), (1, 0.1)],
            end_weights: vec![(0, 0.1), (1, 0.9)],
        };
        let mut cos_mixer =
            LiveCurriculumMixer::new(two_domain_config(Some(cos_sched)), QuarantineSkipSet::new())
                .unwrap();
        assert_eq!(cos_mixer.apply_step_schedule(10).unwrap(), 1);
        assert!((cos_mixer.active_weights()[0].1 - 0.9).abs() < 1e-12);
        assert_eq!(cos_mixer.apply_step_schedule(60).unwrap(), 2);
        assert!((cos_mixer.active_weights()[0].1 - 0.5).abs() < 1e-12);
        assert_eq!(cos_mixer.apply_step_schedule(110).unwrap(), 3);
        assert!((cos_mixer.active_weights()[0].1 - 0.1).abs() < 1e-12);

        // 3. Stepped schedule
        let step_sched = AnnealingSchedule::Stepped {
            milestones: vec![
                (0, vec![(0, 0.8), (1, 0.2)]),
                (500, vec![(0, 0.5), (1, 0.5)]),
                (1000, vec![(0, 0.1), (1, 0.9)]),
            ],
        };
        let mut step_mixer = LiveCurriculumMixer::new(
            two_domain_config(Some(step_sched)),
            QuarantineSkipSet::new(),
        )
        .unwrap();
        assert_eq!(step_mixer.apply_step_schedule(100).unwrap(), 0);
        assert_eq!(step_mixer.apply_step_schedule(499).unwrap(), 0);
        assert_eq!(step_mixer.apply_step_schedule(500).unwrap(), 1);
        assert_eq!(step_mixer.apply_step_schedule(750).unwrap(), 1);
        assert_eq!(step_mixer.apply_step_schedule(1000).unwrap(), 2);
        assert!((step_mixer.active_weights()[1].1 - 0.9).abs() < 1e-12);
    }

    #[test]
    fn zero_rewind_quarantine_skips_exact_docs_without_perturbing_others() {
        let _read = failpoint_lock().read().unwrap();
        let cfg = two_domain_config(None);

        // Baseline unquarantined sequence of 80 draws.
        let mut baseline =
            LiveCurriculumMixer::new(cfg.clone(), QuarantineSkipSet::new()).unwrap();
        let baseline_seq: Vec<CurriculumDraw> =
            (0..80).map(|_| baseline.next_doc().unwrap()).collect();

        // Pick 3 global doc IDs and 2 domain-scoped doc IDs from the baseline stream.
        let global_ban_a = baseline_seq[5].global_doc_id;
        let global_ban_b = baseline_seq[17].global_doc_id;
        let global_ban_c = baseline_seq[42].global_doc_id;
        let dom_ban_a = baseline_seq[11];
        let dom_ban_b = baseline_seq[33];

        let mut quarantined_mixer =
            LiveCurriculumMixer::new(cfg.clone(), QuarantineSkipSet::new()).unwrap();
        let added = quarantined_mixer.quarantine_docs(&[global_ban_a, global_ban_b, global_ban_c]);
        assert!(added >= 1);
        quarantined_mixer
            .quarantine_domain_doc(dom_ban_a.domain_id, dom_ban_a.local_doc_id)
            .unwrap();
        quarantined_mixer
            .quarantine_domain_doc(dom_ban_b.domain_id, dom_ban_b.local_doc_id)
            .unwrap();

        let expected_filtered: Vec<CurriculumDraw> = baseline_seq
            .iter()
            .copied()
            .filter(|d| {
                d.global_doc_id != global_ban_a
                    && d.global_doc_id != global_ban_b
                    && d.global_doc_id != global_ban_c
                    && !(d.domain_id == dom_ban_a.domain_id
                        && d.local_doc_id == dom_ban_a.local_doc_id)
                    && !(d.domain_id == dom_ban_b.domain_id
                        && d.local_doc_id == dom_ban_b.local_doc_id)
            })
            .collect();

        let actual_filtered: Vec<CurriculumDraw> = (0..expected_filtered.len())
            .map(|_| quarantined_mixer.next_doc().unwrap())
            .collect();

        // Every non-quarantined doc arrives in the EXACT same order with zero rewind!
        assert_eq!(actual_filtered, expected_filtered);
        assert!(quarantined_mixer.skipped_quarantined_docs() > 0);
        // Domain cursors match baseline identically (quarantined docs advanced cursors without rewind).
        assert_eq!(
            quarantined_mixer.domain_cursors(),
            baseline.domain_cursors()
        );

        // Exhaustion guard: quarantining every doc in a tiny corpus fails cleanly.
        let tiny_cfg = CurriculumConfig {
            view_hash: [0x55u8; 32],
            seed: 9,
            domains: vec![DomainStreamSpec {
                domain_id: 0,
                doc_count: 8,
                weight: 1.0,
            }],
            schedule: None,
        };
        let mut tiny_q = QuarantineSkipSet::new();
        tiny_q.add_docs(&(0..8u64).collect::<Vec<_>>());
        let mut tiny_mixer = LiveCurriculumMixer::new(tiny_cfg, tiny_q).unwrap();
        assert!(matches!(
            tiny_mixer.next_doc(),
            Err(CurriculumError::AllDocsQuarantined)
        ));
    }

    #[test]
    fn cbor_cursor_save_restore_is_bit_for_bit_deterministic() {
        let _read = failpoint_lock().read().unwrap();
        let sched = AnnealingSchedule::Cosine {
            start_step: 0,
            end_step: 200,
            start_weights: vec![(0, 0.85), (1, 0.15)],
            end_weights: vec![(0, 0.25), (1, 0.75)],
        };
        let cfg = two_domain_config(Some(sched));
        let mut live = LiveCurriculumMixer::new(cfg.clone(), QuarantineSkipSet::new()).unwrap();

        // Drive mixer across draws, step annealing, manual reweight, epoch rollover, and quarantine.
        for _ in 0..45 {
            let _ = live.next_doc().unwrap();
        }
        live.apply_step_schedule(80).unwrap();
        live.quarantine_docs(&[3, 19, 104, 155]);
        live.quarantine_domain_doc(1, 22).unwrap();
        for _ in 0..90 {
            let _ = live.next_doc().unwrap();
        }
        live.apply_weights(&[(0, 0.35), (1, 0.65)]).unwrap();
        for _ in 0..25 {
            let _ = live.next_doc().unwrap();
        }

        // Persist cursor via CBOR and quarantine set via Roaring bytes.
        let cursor = live.cursor();
        let cbor_bytes = cursor.to_cbor().unwrap();
        let decoded_cursor = CurriculumCursor::from_cbor(&cbor_bytes).unwrap();
        assert_eq!(decoded_cursor, cursor);
        assert_eq!(
            decoded_cursor.blake3_hex().unwrap(),
            cursor.blake3_hex().unwrap()
        );

        // Trailing bytes must be rejected.
        let mut corrupted = cbor_bytes.clone();
        corrupted.push(0x00);
        assert!(matches!(
            CurriculumCursor::from_cbor(&corrupted),
            Err(CurriculumError::CborDecode(_))
        ));

        let q_bytes = live.quarantine().to_bytes().unwrap();
        let decoded_q = QuarantineSkipSet::from_bytes(&q_bytes).unwrap();

        // Restore mixer and compare the next 250 draws (crossing multiple domain epochs).
        let mut restored =
            LiveCurriculumMixer::from_cursor(cfg.clone(), decoded_cursor.clone(), decoded_q)
                .unwrap();

        for i in 0..250 {
            if i == 100 {
                live.apply_step_schedule(160).unwrap();
                restored.apply_step_schedule(160).unwrap();
            }
            let a = live.next_doc().unwrap();
            let b = restored.next_doc().unwrap();
            assert_eq!(a, b, "divergence at draw {i}");
        }
        assert_eq!(live.cursor(), restored.cursor());

        // Mismatched quarantine hash fails closed under strict `from_cursor`.
        let mut altered_q = live.quarantine().clone();
        altered_q.add_doc(199);
        assert!(matches!(
            LiveCurriculumMixer::from_cursor(cfg.clone(), decoded_cursor.clone(), altered_q.clone()),
            Err(CurriculumError::QuarantineHashMismatch { .. })
        ));

        // Explicit override succeeds for post-hoc zero-rewind poisoning mitigation on resume.
        let mut overridden = LiveCurriculumMixer::from_cursor_with_quarantine_override(
            cfg.clone(),
            decoded_cursor,
            altered_q,
        )
        .unwrap();
        for _ in 0..50 {
            let d = overridden.next_doc().unwrap();
            assert_ne!(d.global_doc_id, 199);
        }
    }

    #[test]
    fn legacy_seven_field_cbor_cursor_deserializes_with_defaults() {
        let _read = failpoint_lock().read().unwrap();
        #[derive(serde::Serialize)]
        struct MinimalCursor {
            view_hash: [u8; 32],
            seed: u64,
            mix_version: u32,
            step: u64,
            global_draws: u64,
            domain_cursors: Vec<DomainCursorState>,
            quarantine_hash: [u8; 32],
        }

        let cfg = two_domain_config(None);
        let q = QuarantineSkipSet::new();
        let minimal = MinimalCursor {
            view_hash: cfg.view_hash,
            seed: cfg.seed,
            mix_version: 0,
            step: 0,
            global_draws: 0,
            domain_cursors: vec![
                DomainCursorState {
                    domain_id: 0,
                    epoch: 0,
                    position: 0,
                },
                DomainCursorState {
                    domain_id: 1,
                    epoch: 0,
                    position: 0,
                },
            ],
            quarantine_hash: q.blake3_hash(),
        };
        let mut bytes = Vec::new();
        ciborium::into_writer(&minimal, &mut bytes).unwrap();
        let cur = CurriculumCursor::from_cbor(&bytes).unwrap();
        assert!(cur.active_weights.is_empty());
        assert_eq!(cur.skipped_quarantined_docs, 0);

        let mut restored = LiveCurriculumMixer::from_cursor(cfg.clone(), cur, q).unwrap();
        let mut fresh = LiveCurriculumMixer::new(cfg, QuarantineSkipSet::new()).unwrap();
        for _ in 0..20 {
            assert_eq!(restored.next_doc().unwrap(), fresh.next_doc().unwrap());
        }
    }

    #[test]
    fn failpoint_injection_on_curriculum_mixer_next_and_reweight() {
        let _write = failpoint_lock().write().unwrap();
        let _guard_next = FailpointGuard {
            name: FAILPOINT_MIXER_NEXT,
        };
        let _guard_reweight = FailpointGuard {
            name: FAILPOINT_MIXER_REWEIGHT,
        };

        let cfg = two_domain_config(None);
        let mut mixer = LiveCurriculumMixer::new(cfg, QuarantineSkipSet::new()).unwrap();

        // Countdown failpoint: allow 2 draws, fail on the 3rd.
        register_failpoint(
            FAILPOINT_MIXER_NEXT,
            FailpointAction::CountDown(2, Box::new(FailpointAction::Error("injected_io_err".into()))),
        );
        assert!(mixer.next_doc().is_ok());
        assert!(mixer.next_doc().is_ok());
        let err = mixer.next_doc().unwrap_err();
        assert!(
            matches!(err, CurriculumError::Failpoint(ref msg) if msg.contains("injected_io_err")),
            "unexpected error: {err:?}"
        );

        clear_failpoint(FAILPOINT_MIXER_NEXT);
        assert!(mixer.next_doc().is_ok());

        // Reweight failpoint must abort without mutating mix_version.
        let v_before = mixer.mix_version();
        register_failpoint(
            FAILPOINT_MIXER_REWEIGHT,
            FailpointAction::Error("reweight_blocked".into()),
        );
        assert!(matches!(
            mixer.apply_weights(&[(0, 0.5), (1, 0.5)]),
            Err(CurriculumError::Failpoint(_))
        ));
        assert_eq!(mixer.mix_version(), v_before);

        // Verify diagnostic events were recorded.
        let events = snapshot_events();
        assert!(events.iter().any(|e| e.subsystem == "curriculum"));
    }

    #[test]
    fn mock_curriculum_source_supports_quarantine_and_cursor() {
        let _read = failpoint_lock().read().unwrap();
        let draws = vec![
            CurriculumDraw {
                domain_id: 0,
                local_doc_id: 0,
                global_doc_id: 0,
            },
            CurriculumDraw {
                domain_id: 0,
                local_doc_id: 1,
                global_doc_id: 1,
            },
            CurriculumDraw {
                domain_id: 1,
                local_doc_id: 0,
                global_doc_id: 10,
            },
        ];
        let mut mock = MockCurriculumSource::new([0xAAu8; 32], 7, draws);
        mock.quarantine_docs(&[1]);
        assert_eq!(mock.next_doc().unwrap().global_doc_id, 0);
        assert_eq!(mock.next_doc().unwrap().global_doc_id, 10);
        assert_eq!(mock.apply_weights(&[(0, 0.5), (1, 0.5)]).unwrap(), 1);
        assert_eq!(mock.apply_step_schedule(42).unwrap(), 1);
        let cur = mock.cursor();
        assert_eq!(cur.step, 42);
        assert_eq!(cur.mix_version, 1);
        assert_eq!(cur.skipped_quarantined_docs, 1);
    }
}
