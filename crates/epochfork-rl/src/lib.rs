//! EpochFork RL post-training runtime: policy-versioned replay buffer (GRPO/DPO/ORPO/PPO/RLVR),
//! BLAKE3-chained rollout WAL (`.eprlw`), fast ordered-float delta-weight sync for vLLM/SGLang
//! inference workers, and automated reward-hacking / KL-explosion blame diagnosis.

pub mod blame;
pub mod buffer;
pub mod wal;
pub mod weight_sync;

use thiserror::Error;

/// Unified error type across all `epochfork-rl` subsystems.
#[derive(Debug, Error)]
pub enum RlError {
    #[error("invalid RL configuration: {0}")]
    InvalidConfig(String),
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),
    #[error("CBOR serialization error: {0}")]
    Cbor(String),
    #[error("rollout WAL integrity error at record {index}: {reason}")]
    WalCorrupt { index: usize, reason: String },
    #[error("delta codec error: {0}")]
    Codec(String),
    #[error("weight sync integrity error for tensor '{tensor_name}': {reason}")]
    WeightIntegrity { tensor_name: String, reason: String },
    #[error("weight transport error: {0}")]
    Transport(String),
    #[error("failpoint triggered: {0}")]
    Failpoint(String),
    #[error("invariant violation: {0}")]
    Invariant(String),
    #[error("invalid rollout sample: {0}")]
    InvalidRollout(String),
}

pub use blame::{diagnose_rl_anomaly, RlAnomalyKind, RlBlameReport};
pub use buffer::{
    normalize_grpo_advantages, normalize_grpo_advantages_with_eps, AdmissionOutcome,
    CompletionSample, PolicyReplayBuffer, ReplayBufferConfig, ReplayBufferStats, RlAlgorithm,
    RolloutGroup, GRPO_ADVANTAGE_EPS,
};
pub use wal::{
    read_rollout_wal, RolloutWalReadResult, RolloutWalRecord, RolloutWalWriter, EPRLW_MAGIC,
    MAX_ROLLOUT_WAL_FRAME_LEN, ROLLOUT_WAL_GENESIS_HASH,
};
pub use weight_sync::{
    DeltaWeightSyncChannel, InMemoryWeightTransport, RolloutWeightTransport, WeightDeltaPacket,
    WeightPushOutcome, WeightSyncConfig, WeightSyncStats, DEFAULT_MAX_WEIGHT_TENSOR_BYTES,
};

#[cfg(test)]
mod tests {
    use super::*;
    use epochfork_codec::{DeltaEncoding, Dtype};
    use epochfork_core::debug::{clear_failpoint, register_failpoint, FailpointAction};
    use std::collections::HashSet;
    use std::fs::OpenOptions;
    use std::io::Write;
    use std::path::PathBuf;

    struct FailpointGuard(&'static str);

    impl FailpointGuard {
        fn arm(name: &'static str, action: FailpointAction) -> Self {
            register_failpoint(name, action);
            Self(name)
        }
    }

    impl Drop for FailpointGuard {
        fn drop(&mut self) {
            clear_failpoint(self.0);
        }
    }

    fn temp_dir(tag: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!("epochfork_rl_{tag}_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    fn make_completion(id: u64, tokens: Vec<u32>, reward: f64, kl: f64) -> CompletionSample {
        CompletionSample {
            completion_id: id,
            tokens,
            ref_logprobs: vec![-1.2, -0.8],
            old_logprobs: vec![-1.15, -0.75],
            verifier_reward: reward,
            advantage: 0.0,
            kl_divergence: kl,
        }
    }

    fn make_group(
        group_id: u64,
        prompt_id: u64,
        policy_ckpt_step: u64,
        created_step: u64,
        rewards_and_kls: &[(f64, f64)],
    ) -> RolloutGroup {
        let completions = rewards_and_kls
            .iter()
            .enumerate()
            .map(|(idx, &(r, kl))| {
                make_completion(
                    group_id * 100 + idx as u64,
                    vec![
                        10 + prompt_id as u32,
                        20 + idx as u32,
                        30 + group_id as u32,
                    ],
                    r,
                    kl,
                )
            })
            .collect();
        RolloutGroup {
            group_id,
            prompt_id,
            prompt_tokens: vec![1, 2, prompt_id as u32],
            policy_ckpt_step,
            policy_branch: "main".into(),
            completions,
            created_step,
        }
    }

    fn bf16_from_f32(f: f32) -> u16 {
        (f.to_bits() >> 16) as u16
    }

    fn f32_from_bf16(b: u16) -> f32 {
        f32::from_bits((b as u32) << 16)
    }

    #[test]
    fn config_validation_rejects_invalid_bounds() {
        let mut bad_buf = ReplayBufferConfig::default();
        bad_buf.max_groups = 0;
        assert!(matches!(bad_buf.validate(), Err(RlError::InvalidConfig(_))));

        let mut bad_kl = ReplayBufferConfig::default();
        bad_kl.max_kl_divergence = -0.1;
        assert!(matches!(bad_kl.validate(), Err(RlError::InvalidConfig(_))));

        let mut nan_kl = ReplayBufferConfig::default();
        nan_kl.max_kl_divergence = f64::NAN;
        assert!(matches!(nan_kl.validate(), Err(RlError::InvalidConfig(_))));

        let mut bad_sync = WeightSyncConfig::default();
        bad_sync.zstd_level = 0;
        assert!(matches!(
            bad_sync.validate(),
            Err(RlError::InvalidConfig(_))
        ));

        let mut bad_sync_max = WeightSyncConfig::default();
        bad_sync_max.max_tensor_bytes = 0;
        assert!(matches!(
            bad_sync_max.validate(),
            Err(RlError::InvalidConfig(_))
        ));
    }

    #[test]
    fn grpo_advantage_normalization_mean_zero_unit_scale_and_degenerate_constant() {
        let mut group = make_group(1, 10, 5, 5, &[(0.0, 0.05), (1.0, 0.04), (2.0, 0.06), (3.0, 0.05)]);
        normalize_grpo_advantages(&mut group);

        let advs: Vec<f64> = group.completions.iter().map(|c| c.advantage).collect();
        let mean: f64 = advs.iter().sum::<f64>() / advs.len() as f64;
        let std: f64 = (advs.iter().map(|a| (a - mean).powi(2)).sum::<f64>() / advs.len() as f64)
            .sqrt();
        assert!(mean.abs() < 1e-12, "expected zero mean, got {mean}");
        assert!((std - 1.0).abs() < 1e-6, "expected ~unit std, got {std}");
        assert!(advs[0] < advs[1] && advs[1] < advs[2] && advs[2] < advs[3]);

        // Idempotency check
        let first_pass = advs.clone();
        normalize_grpo_advantages(&mut group);
        let second_pass: Vec<f64> = group.completions.iter().map(|c| c.advantage).collect();
        assert_eq!(first_pass, second_pass);

        // Constant rewards must yield finite 0.0 advantages (never NaN)
        let mut constant_group = make_group(2, 11, 5, 5, &[(1.0, 0.02), (1.0, 0.02), (1.0, 0.02)]);
        normalize_grpo_advantages_with_eps(&mut constant_group, 0.0);
        for c in &constant_group.completions {
            assert_eq!(c.advantage, 0.0);
            assert!(c.advantage.is_finite());
        }
    }

    #[test]
    fn replay_buffer_staleness_kl_gating_eviction_and_deterministic_sampling() {
        let cfg = ReplayBufferConfig {
            max_groups: 3,
            max_policy_staleness_steps: 2,
            max_kl_divergence: 0.4,
            algorithm: RlAlgorithm::Grpo,
        };
        let mut buf = PolicyReplayBuffer::new(cfg).unwrap();

        // Admit 3 healthy groups at policy steps 8, 9, 10
        for i in 0..3u64 {
            let g = make_group(i, 100 + i, 8 + i, 10, &[(0.0, 0.1), (2.0, 0.2)]);
            let outcome = buf.push_group(g, 10).unwrap();
            assert_eq!(outcome, AdmissionOutcome::Admitted { evicted_groups: 0 });
        }
        assert_eq!(buf.len(), 3);
        // Verify GRPO advantages were normalized automatically on admission
        for g in buf.groups() {
            assert!(g.completions[0].advantage < 0.0);
            assert!(g.completions[1].advantage > 0.0);
        }

        // Reject stale group (policy_ckpt_step=5 vs current_policy_step=10 -> staleness 5 > 2)
        let stale = make_group(99, 200, 5, 10, &[(1.0, 0.1)]);
        let stale_out = buf.push_group(stale, 10).unwrap();
        assert_eq!(
            stale_out,
            AdmissionOutcome::RejectedStalePolicy {
                policy_ckpt_step: 5,
                current_policy_step: 10,
                staleness: 5,
                max_allowed: 2,
            }
        );
        assert_eq!(buf.len(), 3);

        // Reject KL-exploded group (0.95 > 0.4) and NaN KL group
        let kl_bad = make_group(100, 201, 10, 10, &[(1.0, 0.1), (1.5, 0.95)]);
        let kl_out = buf.push_group(kl_bad, 10).unwrap();
        assert!(matches!(
            kl_out,
            AdmissionOutcome::RejectedKlExplosion { observed_kl, max_kl }
            if (observed_kl - 0.95).abs() < 1e-12 && (max_kl - 0.4).abs() < 1e-12
        ));

        let kl_nan = make_group(101, 202, 10, 10, &[(1.0, f64::NAN)]);
        assert!(matches!(
            buf.push_group(kl_nan, 10).unwrap(),
            AdmissionOutcome::RejectedKlExplosion { .. }
        ));

        // Deterministic sampling: same seed -> identical batch without duplicates
        let b1 = buf.sample_groups(2, 42);
        let b2 = buf.sample_groups(2, 42);
        assert_eq!(b1, b2);
        assert_eq!(b1.len(), 2);
        let ids: HashSet<u64> = b1.iter().map(|g| g.group_id).collect();
        assert_eq!(ids.len(), 2);

        // Admit a 4th group at step 10 -> evicts oldest (FIFO capacity eviction)
        let g4 = make_group(3, 103, 10, 10, &[(0.5, 0.1), (1.5, 0.15)]);
        let out4 = buf.push_group(g4, 10).unwrap();
        assert_eq!(out4, AdmissionOutcome::Admitted { evicted_groups: 1 });
        assert_eq!(buf.len(), 3);
        assert_eq!(buf.stats().evicted_capacity, 1);
        assert_eq!(buf.stats().rejected_stale, 1);
        assert_eq!(buf.stats().rejected_kl, 2);

        // Advancing policy step to 12 evicts step 9 group (12 - 9 = 3 > 2)
        let evicted_stale = buf.advance_policy_step(12);
        assert_eq!(evicted_stale, 1);
        assert_eq!(buf.stats().evicted_stale, 1);
    }

    #[test]
    fn rollout_wal_chain_torn_tail_tamper_detection_and_failpoint() {
        let dir = temp_dir("wal_test");
        let wal_path = dir.join("rollouts.eprlw");

        let mut writer = RolloutWalWriter::open_or_create(&wal_path).unwrap();
        for step in 0..5u64 {
            let g = make_group(step, 50 + step, step, step, &[(0.2, 0.05), (1.2, 0.08)]);
            writer.append(&g).unwrap();
        }
        writer.sync().unwrap();
        assert_eq!(writer.record_count(), 5);

        // Failpoint `"rl.wal.before_append"` must fail cleanly without advancing WAL state!
        {
            let _fp = FailpointGuard::arm(
                "rl.wal.before_append",
                FailpointAction::Error("injected_wal_crash".into()),
            );
            let g_fail = make_group(99, 99, 5, 5, &[(1.0, 0.05)]);
            let err = writer.append(&g_fail).unwrap_err();
            assert!(matches!(err, RlError::Failpoint(msg) if msg.contains("injected_wal_crash")));
            assert_eq!(writer.record_count(), 5);
        }
        drop(writer);

        // Verify magic header and clean read
        let raw_bytes = std::fs::read(&wal_path).unwrap();
        assert!(raw_bytes.starts_with(&EPRLW_MAGIC));
        let read1 = read_rollout_wal(&wal_path).unwrap();
        assert_eq!(read1.records.len(), 5);
        assert_eq!(read1.torn_tail_bytes, 0);

        // Append genuine torn tail (valid 4B len + valid 4B header CRC, truncated payload)
        {
            let mut f = OpenOptions::new().append(true).open(&wal_path).unwrap();
            let fake_len = 512u32.to_le_bytes();
            let fake_hdr_crc = epochfork_core::crc32c(0, &fake_len).to_le_bytes();
            f.write_all(&fake_len).unwrap();
            f.write_all(&fake_hdr_crc).unwrap();
            f.write_all(&[0xAA, 0xBB, 0xCC]).unwrap();
            f.sync_all().unwrap();
        }
        let recov = read_rollout_wal(&wal_path).unwrap();
        assert_eq!(recov.records.len(), 5);
        assert_eq!(recov.torn_tail_bytes, 11);

        // Re-opening writer auto-truncates torn tail and continues BLAKE3 chain seamlessly
        let mut writer2 = RolloutWalWriter::open_or_create(&wal_path).unwrap();
        let g5 = make_group(5, 55, 5, 5, &[(0.8, 0.03), (1.4, 0.04)]);
        writer2.append(&g5).unwrap();
        writer2.sync().unwrap();
        drop(writer2);

        let after = read_rollout_wal(&wal_path).unwrap();
        assert_eq!(after.records.len(), 6);
        assert_eq!(after.torn_tail_bytes, 0);

        // Corrupt an interior payload byte in record 0 -> MUST fail closed with WalCorrupt!
        let mut tampered = std::fs::read(&wal_path).unwrap();
        tampered[20] ^= 0xFF;
        std::fs::write(&wal_path, &tampered).unwrap();
        let tamper_err = read_rollout_wal(&wal_path).unwrap_err();
        assert!(matches!(tamper_err, RlError::WalCorrupt { index: 0, .. }));

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn delta_weight_sync_bit_exact_bf16_fp32_identical_skip_and_failpoint() {
        let transport = InMemoryWeightTransport::new();
        let mut sender = DeltaWeightSyncChannel::new(transport.clone());
        let mut receiver = DeltaWeightSyncChannel::new(transport.clone());

        // 1. BF16 tensor: base step 0, small update step 1, identical step 2
        let n_bf16 = 4096usize;
        let mut bf16_vals: Vec<u16> = (0..n_bf16)
            .map(|i| bf16_from_f32((i as f32 * 0.013).sin() * 0.5))
            .collect();
        let to_bf16_bytes = |vals: &[u16]| -> Vec<u8> {
            let mut out = Vec::with_capacity(vals.len() * 2);
            for &v in vals {
                out.extend_from_slice(&v.to_le_bytes());
            }
            out
        };

        let bf16_step0 = to_bf16_bytes(&bf16_vals);
        let push0 = sender
            .push_tensor(0, "layers.0.q_proj", Dtype::Bf16, vec![64, 64], &bf16_step0)
            .unwrap();
        assert!(matches!(push0, WeightPushOutcome::Pushed { .. }));
        let (pkt0, rec0) = receiver.poll_and_apply().unwrap().expect("expected step 0 pkt");
        assert_eq!(pkt0.policy_step, 0);
        assert_eq!(rec0, bf16_step0);

        // Small realistic policy step update on 25% of BF16 elements
        for (i, v) in bf16_vals.iter_mut().enumerate() {
            if i % 4 == 0 {
                *v = bf16_from_f32(f32_from_bf16(*v) + 1e-3);
            }
        }
        let bf16_step1 = to_bf16_bytes(&bf16_vals);
        let push1 = sender
            .push_tensor(1, "layers.0.q_proj", Dtype::Bf16, vec![64, 64], &bf16_step1)
            .unwrap();
        match push1 {
            WeightPushOutcome::Pushed {
                encoding,
                payload_bytes,
                raw_bytes,
            } => {
                assert_ne!(encoding, DeltaEncoding::IdenticalToBase);
                assert!(
                    payload_bytes < raw_bytes,
                    "expected BF16 delta compression ({payload_bytes} < {raw_bytes})"
                );
            }
            other => panic!("expected Pushed, got {other:?}"),
        }
        let (pkt1, rec1) = receiver.poll_and_apply().unwrap().expect("expected step 1 pkt");
        assert_eq!(pkt1.policy_step, 1);
        assert_eq!(pkt1.base_policy_step, 0);
        assert_eq!(rec1, bf16_step1);

        // Identical BF16 weights at step 2 -> MUST be skipped (IdenticalToBase) with zero packets sent!
        let push2 = sender
            .push_tensor(2, "layers.0.q_proj", Dtype::Bf16, vec![64, 64], &bf16_step1)
            .unwrap();
        assert_eq!(
            push2,
            WeightPushOutcome::SkippedIdentical {
                policy_step: 2,
                base_policy_step: 1,
            }
        );
        assert_eq!(transport.pending_len(), 0);
        assert_eq!(sender.stats().tensors_skipped_identical, 1);

        // 2. FP32 tensor: base step 0 + small update step 1 bit-exact roundtrip
        let n_fp32 = 2048usize;
        let mut fp32_vals: Vec<u32> = (0..n_fp32)
            .map(|i| (((i as f32) * 0.007).cos() * 0.25).to_bits())
            .collect();
        let to_fp32_bytes = |vals: &[u32]| -> Vec<u8> {
            let mut out = Vec::with_capacity(vals.len() * 4);
            for &v in vals {
                out.extend_from_slice(&v.to_le_bytes());
            }
            out
        };
        let fp32_step0 = to_fp32_bytes(&fp32_vals);
        sender
            .push_tensor(0, "lm_head.norm", Dtype::Fp32, vec![n_fp32], &fp32_step0)
            .unwrap();
        let (_, rec_fp0) = receiver.poll_and_apply().unwrap().unwrap();
        assert_eq!(rec_fp0, fp32_step0);

        for v in &mut fp32_vals {
            *v = (f32::from_bits(*v) + 1e-5).to_bits();
        }
        let fp32_step1 = to_fp32_bytes(&fp32_vals);
        sender
            .push_tensor(1, "lm_head.norm", Dtype::Fp32, vec![n_fp32], &fp32_step1)
            .unwrap();
        let (_pkt_fp1, rec_fp1) = receiver.poll_and_apply().unwrap().unwrap();
        assert_eq!(rec_fp1, fp32_step1);

        // 3. BLAKE3 integrity verification fails closed on tampered packet digest (even when decoded bytes are valid)
        let mut bad_pkt = pkt0.clone();
        bad_pkt.raw_blake3[0] ^= 0xFF;
        let integrity_err = receiver.apply_packet(&bad_pkt).unwrap_err();
        assert!(matches!(integrity_err, RlError::WeightIntegrity { .. }));

        // 4. Failpoint `"rl.weight_sync.push"` aborts cleanly before transport publish
        {
            let _fp = FailpointGuard::arm(
                "rl.weight_sync.push",
                FailpointAction::Error("net_drop".into()),
            );
            let fp_err = sender
                .push_tensor(3, "lm_head.norm", Dtype::Fp32, vec![n_fp32], &fp32_step0)
                .unwrap_err();
            assert!(matches!(fp_err, RlError::Failpoint(msg) if msg.contains("net_drop")));
            assert_eq!(transport.pending_len(), 0);
        }
    }

    #[test]
    fn diagnose_rl_anomaly_pinpoints_reward_hacking_kl_explosion_collapse_and_staleness() {
        // 1. Healthy run -> None
        let healthy = vec![
            make_group(0, 10, 0, 1, &[(1.0, 0.05), (1.1, 0.06)]),
            make_group(1, 11, 5, 6, &[(0.95, 0.07), (1.05, 0.08)]),
            make_group(2, 12, 10, 11, &[(1.02, 0.06), (1.08, 0.09)]),
            make_group(3, 13, 15, 16, &[(0.98, 0.08), (1.04, 0.07)]),
        ];
        assert!(diagnose_rl_anomaly(&healthy, 0.5, 3.0).is_none());

        // 2. Reward hacking on prompt 999 at policy_ckpt_step=20 -> rollback to pre-divergence step 15!
        let mut hacking = healthy.clone();
        hacking.push(make_group(4, 999, 20, 21, &[(25.0, 0.9), (26.0, 1.1)]));
        let rh_report = diagnose_rl_anomaly(&hacking, 0.5, 3.0).expect("expected reward hacking");
        assert_eq!(rh_report.anomaly, RlAnomalyKind::RewardHacking);
        assert_eq!(rh_report.trigger_step, 21);
        assert_eq!(rh_report.suspect_prompt_ids, vec![999]);
        assert_eq!(rh_report.suspect_group_ids, vec![4]);
        assert_eq!(rh_report.recommended_rollback_step, 15);

        // 3. Pure KL explosion (normal/degraded rewards, KL=3.2 > 0.5) at policy_ckpt_step=20 -> rollback to 15!
        let mut kl_run = healthy.clone();
        kl_run.push(make_group(5, 777, 20, 21, &[(0.8, 3.2), (0.9, 2.8)]));
        let kl_report = diagnose_rl_anomaly(&kl_run, 0.5, 3.0).expect("expected KL explosion");
        assert_eq!(kl_report.anomaly, RlAnomalyKind::KlExplosion);
        assert_eq!(kl_report.trigger_step, 21);
        assert_eq!(kl_report.suspect_prompt_ids, vec![777]);
        assert_eq!(kl_report.suspect_group_ids, vec![5]);
        assert_eq!(kl_report.recommended_rollback_step, 15);

        // 4. Entropy collapse (all completions identical tokens) -> rollback to 15
        let mut collapsed = healthy.clone();
        collapsed.push(RolloutGroup {
            group_id: 6,
            prompt_id: 888,
            prompt_tokens: vec![1, 2, 3],
            policy_ckpt_step: 20,
            policy_branch: "main".into(),
            completions: vec![
                make_completion(600, vec![42, 42, 42], 1.0, 0.05),
                make_completion(601, vec![42, 42, 42], 1.0, 0.05),
            ],
            created_step: 21,
        });
        let ec_report = diagnose_rl_anomaly(&collapsed, 0.5, 3.0).expect("expected collapse");
        assert_eq!(ec_report.anomaly, RlAnomalyKind::EntropyCollapse);
        assert_eq!(ec_report.suspect_prompt_ids, vec![888]);
        assert_eq!(ec_report.recommended_rollback_step, 15);

        // 5. Stale policy surge (lag = 35 - 15 = 20 > 8)
        let mut stale_run = healthy;
        stale_run.push(make_group(7, 555, 15, 35, &[(1.0, 0.05), (1.05, 0.06)]));
        let stale_report = diagnose_rl_anomaly(&stale_run, 0.5, 3.0).expect("expected stale surge");
        assert_eq!(stale_report.anomaly, RlAnomalyKind::StalePolicySurge);
        assert_eq!(stale_report.suspect_prompt_ids, vec![555]);
        assert_eq!(stale_report.recommended_rollback_step, 10);
    }
}
