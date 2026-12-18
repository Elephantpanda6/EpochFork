//! Distributed 5D checkpoint coordination, exact N-dimensional load-time resharding, and
//! lightweight CAS-backed LoRA delta branches for EpochFork.

pub mod commit;
pub mod lora;
pub mod mesh;
pub mod reshard;

pub use commit::{
    BarrierStore, DistCkptConfig, DistCkptError, FsBarrierConfig, FsBarrierStore,
    GlobalStepCommit, InMemoryBarrierStore, RankCommitVote, TwoPhaseCommitCoordinator,
    DEFAULT_MAX_METADATA_BYTES,
};
pub use lora::{
    is_lora_tensor_name, LoRaAdapterMeta, LoRaDeltaBranch, LoRaTensorData, LoRaTensorEntry,
    LORA_BRANCH_VERSION,
};
pub use mesh::{DeviceMesh, MeshCoords, ShardAxis, TensorShardSpec};
pub use reshard::{
    execute_reshard, execute_reshard_with_store, plan_reshard, BlobReader, BlobStore,
    InMemoryBlobStore, ReshardPlan, ReshardSliceOp,
};

#[cfg(test)]
mod tests {
    use super::*;
    use epochfork_codec::{CasBlobStore, Dtype};
    use epochfork_core::debug::{clear_failpoint, register_failpoint, FailpointAction};
    use std::collections::HashSet;
    use std::path::PathBuf;
    use std::sync::RwLock;

    static FAILPOINT_RWLOCK: RwLock<()> = RwLock::new(());

    struct FailpointGuard {
        name: &'static str,
    }

    impl FailpointGuard {
        fn arm(name: &'static str, action: FailpointAction) -> Self {
            register_failpoint(name, action);
            Self { name }
        }
    }

    impl Drop for FailpointGuard {
        fn drop(&mut self) {
            clear_failpoint(self.name);
        }
    }

    fn temp_dir(tag: &str) -> PathBuf {
        let p = std::env::temp_dir().join(format!(
            "epochfork_dist_ckpt_test_{}_{}",
            tag,
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&p);
        std::fs::create_dir_all(&p).unwrap();
        p
    }

    /// Extracts an N-D sub-slice from a contiguous row-major full tensor buffer for test fixtures.
    fn slice_nd(
        full: &[u8],
        global_shape: &[usize],
        offset: &[usize],
        local_shape: &[usize],
        elem_bytes: usize,
    ) -> Vec<u8> {
        let ndim = global_shape.len();
        if ndim == 0 {
            return full[..elem_bytes].to_vec();
        }
        let mut strides = vec![1usize; ndim];
        for d in (0..ndim - 1).rev() {
            strides[d] = strides[d + 1] * global_shape[d + 1];
        }
        let total_elems: usize = local_shape.iter().product();
        let mut out = Vec::with_capacity(total_elems * elem_bytes);
        let mut coord = vec![0usize; ndim];
        loop {
            let mut idx = 0usize;
            for d in 0..ndim {
                idx += (offset[d] + coord[d]) * strides[d];
            }
            let b = idx * elem_bytes;
            out.extend_from_slice(&full[b..b + elem_bytes]);

            let mut dim = ndim;
            while dim > 0 {
                dim -= 1;
                coord[dim] += 1;
                if coord[dim] < local_shape[dim] {
                    break;
                }
                coord[dim] = 0;
                if dim == 0 {
                    return out;
                }
            }
        }
    }

    fn put_shard(
        store: &InMemoryBlobStore,
        name: &str,
        global_shape: Vec<usize>,
        local_offset: Vec<usize>,
        local_shape: Vec<usize>,
        dtype: Dtype,
        placements: Vec<ShardAxis>,
        bytes: &[u8],
    ) -> TensorShardSpec {
        let blob_hash = store.put_blob(bytes).unwrap();
        let raw_blake3 = *blake3::hash(bytes).as_bytes();
        TensorShardSpec {
            name: name.to_string(),
            global_shape,
            local_offset,
            local_shape,
            dtype,
            placements,
            blob_hash,
            raw_blake3,
        }
    }

    fn make_pattern_bytes(num_elems: usize, elem_bytes: usize, seed: u32) -> Vec<u8> {
        let mut out = Vec::with_capacity(num_elems * elem_bytes);
        for i in 0..num_elems {
            let v = (i as u32)
                .wrapping_mul(2654435761)
                .wrapping_add(seed.wrapping_mul(1013904223));
            let le = v.to_le_bytes();
            for b in 0..elem_bytes {
                out.push(le[b % 4] ^ ((i.wrapping_add(b * 37)) as u8));
            }
        }
        out
    }

    #[test]
    fn device_mesh_bijection_and_validation() {
        let meshes = [
            DeviceMesh::single_rank(),
            DeviceMesh::new(2, 4, 2, 2, 2),
            DeviceMesh::new(3, 2, 5, 1, 2),
            DeviceMesh::new(1, 8, 1, 2, 4),
        ];
        for mesh in meshes {
            mesh.validate().unwrap();
            let ws = mesh.world_size();
            assert_eq!(ws, mesh.checked_world_size().unwrap());
            let mut seen_coords = HashSet::with_capacity(ws);
            for rank in 0..ws {
                let coords = mesh.coords_for_rank(rank);
                assert!(seen_coords.insert(coords), "duplicate coords {coords:?}");
                assert_eq!(mesh.rank_for_coords(coords), rank);
            }
            assert_eq!(seen_coords.len(), ws);
            assert!(mesh.try_coords_for_rank(ws).is_err());
            assert!(mesh
                .try_rank_for_coords(MeshCoords {
                    dp: mesh.dp,
                    tp: 0,
                    pp: 0,
                    cp: 0,
                    ep: 0,
                })
                .is_err());
        }

        // Zero dimensions & overflow fail closed.
        assert!(DeviceMesh::new(0, 1, 1, 1, 1).validate().is_err());
        assert!(DeviceMesh::new(1, 0, 1, 1, 1).validate().is_err());
        assert!(DeviceMesh::new(1, 1, 0, 1, 1).validate().is_err());
        assert!(DeviceMesh::new(1, 1, 1, 0, 1).validate().is_err());
        assert!(DeviceMesh::new(1, 1, 1, 1, 0).validate().is_err());
        assert!(DeviceMesh::new(usize::MAX, 2, 1, 1, 1).validate().is_err());
    }

    #[test]
    fn tensor_shard_spec_validation_edges() {
        let valid_2d = TensorShardSpec {
            name: "layers.0.weight".into(),
            global_shape: vec![8, 16],
            local_offset: vec![0, 8],
            local_shape: vec![8, 8],
            dtype: Dtype::Bf16,
            placements: vec![ShardAxis::Sharded {
                dim: 1,
                shard_idx: 1,
                num_shards: 2,
            }],
            blob_hash: [1u8; 32],
            raw_blake3: [1u8; 32],
        };
        valid_2d.validate().unwrap();
        assert_eq!(valid_2d.local_num_elements().unwrap(), 64);
        assert_eq!(valid_2d.local_byte_len().unwrap(), 64 * Dtype::Bf16.elem_bytes());
        assert!(!valid_2d.is_replicated());

        // 0-D scalar is valid.
        let scalar = TensorShardSpec {
            name: "loss_scale".into(),
            global_shape: vec![],
            local_offset: vec![],
            local_shape: vec![],
            dtype: Dtype::Fp32,
            placements: vec![ShardAxis::Replicated],
            blob_hash: [2u8; 32],
            raw_blake3: [2u8; 32],
        };
        scalar.validate().unwrap();
        assert_eq!(scalar.local_num_elements().unwrap(), 1);
        assert!(scalar.is_replicated());

        // Out-of-bounds offset + shape fails closed.
        let mut oob = valid_2d.clone();
        oob.local_offset = vec![0, 10];
        assert!(matches!(oob.validate(), Err(DistCkptError::InvalidShard { .. })));

        // Invalid Sharded placement dim / shard_idx fails closed.
        let mut bad_dim = valid_2d.clone();
        bad_dim.placements = vec![ShardAxis::Sharded {
            dim: 2,
            shard_idx: 0,
            num_shards: 2,
        }];
        assert!(matches!(
            bad_dim.validate(),
            Err(DistCkptError::InvalidShard { .. })
        ));

        let mut dup_expert = valid_2d.clone();
        dup_expert.placements = vec![
            ShardAxis::ExpertLocal {
                expert_id: 0,
                num_experts: 4,
            },
            ShardAxis::ExpertLocal {
                expert_id: 1,
                num_experts: 4,
            },
        ];
        assert!(matches!(
            dup_expert.validate(),
            Err(DistCkptError::InvalidShard { .. })
        ));
    }

    #[test]
    fn two_phase_barrier_in_memory_commit_missing_rank_and_failpoint() {
        let _fp_lock = FAILPOINT_RWLOCK.write().unwrap_or_else(|e| e.into_inner());

        let mesh = DeviceMesh::new(1, 2, 2, 1, 1); // 4 ranks
        let cfg = DistCkptConfig::new("run_2pc", "main", mesh);
        let store = InMemoryBarrierStore::new();
        let coord = TwoPhaseCommitCoordinator::new(cfg, store.clone()).unwrap();

        let make_shard = |rank: usize| TensorShardSpec {
            name: "w".into(),
            global_shape: vec![16, 16],
            local_offset: vec![(rank / 2) * 8, (rank % 2) * 8],
            local_shape: vec![8, 8],
            dtype: Dtype::Fp32,
            placements: vec![ShardAxis::Sharded {
                dim: 1,
                shard_idx: rank % 2,
                num_shards: 2,
            }],
            blob_hash: [rank as u8; 32],
            raw_blake3: [rank as u8; 32],
        };

        // Submit votes for ranks 0, 1, 2 only -> finalize MUST fail closed with MissingRankVotes([3]).
        for r in 0..3 {
            coord.prepare_rank_vote(r, 10, vec![make_shard(r)]).unwrap();
        }
        let err = coord.finalize_global_commit(10).unwrap_err();
        match err {
            DistCkptError::MissingRankVotes {
                step,
                world_size,
                missing_ranks,
            } => {
                assert_eq!(step, 10);
                assert_eq!(world_size, 4);
                assert_eq!(missing_ranks, vec![3]);
            }
            other => panic!("expected MissingRankVotes, got {other:?}"),
        }
        assert!(coord.load_global_commit(10).unwrap().is_none());

        // Submit rank 3 vote, then trigger failpoint before commit -> NO global commit published!
        coord.prepare_rank_vote(3, 10, vec![make_shard(3)]).unwrap();
        {
            let _fp = FailpointGuard::arm(
                "dist_ckpt.barrier.before_commit",
                FailpointAction::Error("simulated coordinator crash".into()),
            );
            let fp_err = coord.finalize_global_commit(10).unwrap_err();
            assert!(matches!(fp_err, DistCkptError::Failpoint(_)), "got {fp_err:?}");
            assert!(coord.load_global_commit(10).unwrap().is_none());
        }

        // Failpoint cleared -> finalize succeeds atomically.
        let commit = coord.finalize_global_commit(10).unwrap();
        assert_eq!(commit.step, 10);
        assert_eq!(commit.rank_votes.len(), 4);
        commit.verify().unwrap();
        let loaded = coord.load_global_commit(10).unwrap().unwrap();
        assert_eq!(loaded, commit);
        assert_eq!(store.commit_count(), 1);

        // Cross-rank shape mismatch must fail closed.
        for r in 0..4 {
            let mut s = make_shard(r);
            if r == 2 {
                s.global_shape = vec![32, 16];
            }
            coord.prepare_rank_vote(r, 11, vec![s]).unwrap();
        }
        let shape_err = coord.finalize_global_commit(11).unwrap_err();
        assert!(
            matches!(shape_err, DistCkptError::InconsistentTensorMeta { .. }),
            "got {shape_err:?}"
        );
    }

    #[test]
    fn fs_barrier_store_atomic_commit_and_tamper_detection() {
        let _fp_lock = FAILPOINT_RWLOCK.read().unwrap_or_else(|e| e.into_inner());
        let dir = temp_dir("fs_barrier");

        let mesh = DeviceMesh::new(1, 2, 1, 1, 1);
        let store = FsBarrierStore::open(&dir).unwrap();
        let coord =
            TwoPhaseCommitCoordinator::new(DistCkptConfig::new("fs_run", "main", mesh), store)
                .unwrap();

        for r in 0..2 {
            let shard = TensorShardSpec {
                name: "embed.weight".into(),
                global_shape: vec![8, 4],
                local_offset: vec![r * 4, 0],
                local_shape: vec![4, 4],
                dtype: Dtype::Bf16,
                placements: vec![ShardAxis::Sharded {
                    dim: 0,
                    shard_idx: r,
                    num_shards: 2,
                }],
                blob_hash: [(r + 1) as u8; 32],
                raw_blake3: [(r + 1) as u8; 32],
            };
            coord.prepare_rank_vote(r, 5, vec![shard]).unwrap();
        }

        let commit = coord.finalize_global_commit(5).unwrap();
        let reloaded = coord.load_global_commit(5).unwrap().unwrap();
        assert_eq!(reloaded, commit);

        // Path traversal must fail closed.
        assert!(matches!(
            DistCkptConfig::new("../escape", "main", mesh).validate(),
            Err(DistCkptError::PathSafety(_))
        ));
        assert!(matches!(
            DistCkptConfig::new("fs_run", "CON", mesh).validate(),
            Err(DistCkptError::PathSafety(_))
        ));

        // Tampering with committed file fails closed on reload.
        let commit_file = dir
            .join("fs_run")
            .join("main")
            .join("steps")
            .join("step_00000005")
            .join("commit.cbor");
        let mut tampered = commit.clone();
        tampered.step = 999; // invalidates commit_blake3
        let mut buf = Vec::new();
        ciborium::into_writer(&tampered, &mut buf).unwrap();
        std::fs::write(&commit_file, &buf).unwrap();
        assert!(matches!(
            coord.load_global_commit(5),
            Err(DistCkptError::IntegrityMismatch(_))
        ));

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn reshard_tp2_pp2_to_tp4_pp1_and_tp4_to_tp1_bit_exact() {
        let _fp_lock = FAILPOINT_RWLOCK.read().unwrap_or_else(|e| e.into_inner());
        let blobs = InMemoryBlobStore::new();

        // Two 2D BF16 weight matrices: [16, 32] each.
        let shape = vec![16usize, 32usize];
        let eb = Dtype::Bf16.elem_bytes();
        let layer0_full = make_pattern_bytes(16 * 32, eb, 101);
        let layer1_full = make_pattern_bytes(16 * 32, eb, 202);

        // Source topology: TP=2, PP=2 (4 ranks).
        // PP=0 owns layers.0.weight split across TP=2 on dim 1 ([16, 16] each).
        // PP=1 owns layers.1.weight split across TP=2 on dim 1 ([16, 16] each).
        let src_mesh = DeviceMesh::new(1, 2, 2, 1, 1);
        let coord = TwoPhaseCommitCoordinator::new(
            DistCkptConfig::new("reshard_run", "main", src_mesh),
            InMemoryBarrierStore::new(),
        )
        .unwrap();

        for rank in 0..src_mesh.world_size() {
            let c = src_mesh.coords_for_rank(rank);
            let (name, full) = if c.pp == 0 {
                ("layers.0.weight", &layer0_full)
            } else {
                ("layers.1.weight", &layer1_full)
            };
            let local_offset = vec![0, c.tp * 16];
            let local_shape = vec![16, 16];
            let slice = slice_nd(full, &shape, &local_offset, &local_shape, eb);
            let spec = put_shard(
                &blobs,
                name,
                shape.clone(),
                local_offset,
                local_shape,
                Dtype::Bf16,
                vec![ShardAxis::Sharded {
                    dim: 1,
                    shard_idx: c.tp,
                    num_shards: 2,
                }],
                &slice,
            );
            coord.prepare_rank_vote(rank, 1, vec![spec]).unwrap();
        }
        let commit = coord.finalize_global_commit(1).unwrap();
        let src_all: Vec<TensorShardSpec> = commit.all_shards().into_iter().cloned().collect();

        // Target topology 1: TP=4, PP=1 (each of 4 ranks loads 1/4 of BOTH layers along dim 1).
        let mut tp4_layer0_shards = Vec::new();
        for tp_rank in 0..4usize {
            for (name, full) in [
                ("layers.0.weight", &layer0_full),
                ("layers.1.weight", &layer1_full),
            ] {
                let target_offset = vec![0, tp_rank * 8];
                let target_shape = vec![16, 8];
                let target_spec = TensorShardSpec {
                    name: name.into(),
                    global_shape: shape.clone(),
                    local_offset: target_offset.clone(),
                    local_shape: target_shape.clone(),
                    dtype: Dtype::Bf16,
                    placements: vec![ShardAxis::Sharded {
                        dim: 1,
                        shard_idx: tp_rank,
                        num_shards: 4,
                    }],
                    blob_hash: [0u8; 32],
                    raw_blake3: [0u8; 32],
                };
                let plan = plan_reshard(&src_all, &target_spec).unwrap();
                let resharded = execute_reshard_with_store(&plan, &blobs).unwrap();
                let expected = slice_nd(full, &shape, &target_offset, &target_shape, eb);
                assert_eq!(
                    resharded, expected,
                    "bit-exact mismatch for {name} on TP=4 rank {tp_rank}"
                );

                if name == "layers.0.weight" {
                    tp4_layer0_shards.push(put_shard(
                        &blobs,
                        name,
                        shape.clone(),
                        target_offset,
                        target_shape,
                        Dtype::Bf16,
                        vec![ShardAxis::Sharded {
                            dim: 1,
                            shard_idx: tp_rank,
                            num_shards: 4,
                        }],
                        &resharded,
                    ));
                }
            }
        }

        // Target topology 2: Orthogonal reshard from col-split TP=2 -> row-split TP=4 ([4, 32] each)!
        for row_rank in 0..4usize {
            let target_offset = vec![row_rank * 4, 0];
            let target_shape = vec![4, 32];
            let target_spec = TensorShardSpec {
                name: "layers.0.weight".into(),
                global_shape: shape.clone(),
                local_offset: target_offset.clone(),
                local_shape: target_shape.clone(),
                dtype: Dtype::Bf16,
                placements: vec![ShardAxis::Sharded {
                    dim: 0,
                    shard_idx: row_rank,
                    num_shards: 4,
                }],
                blob_hash: [0u8; 32],
                raw_blake3: [0u8; 32],
            };
            let plan = plan_reshard(&src_all, &target_spec).unwrap();
            assert_eq!(plan.ops.len(), 2, "each row slice spans both TP=2 col halves");
            let resharded = execute_reshard_with_store(&plan, &blobs).unwrap();
            let expected = slice_nd(&layer0_full, &shape, &target_offset, &target_shape, eb);
            assert_eq!(resharded, expected);
        }

        // Target topology 3: TP=4 -> TP=1 (merge 4 column shards back into full unsharded tensor).
        let unsharded_target = TensorShardSpec {
            name: "layers.0.weight".into(),
            global_shape: shape.clone(),
            local_offset: vec![0, 0],
            local_shape: shape.clone(),
            dtype: Dtype::Bf16,
            placements: vec![ShardAxis::Replicated],
            blob_hash: [0u8; 32],
            raw_blake3: [0u8; 32],
        };
        let merge_plan = plan_reshard(&tp4_layer0_shards, &unsharded_target).unwrap();
        assert_eq!(merge_plan.ops.len(), 4);
        let merged = execute_reshard_with_store(&merge_plan, &blobs).unwrap();
        assert_eq!(merged, layer0_full);

        // DP replica deduplication: duplicating all TP=4 shards (DP=2) must succeed cleanly.
        let mut dp2_shards = tp4_layer0_shards.clone();
        dp2_shards.extend(tp4_layer0_shards.clone());
        let dp_plan = plan_reshard(&dp2_shards, &unsharded_target).unwrap();
        assert_eq!(dp_plan.ops.len(), 4);
        assert_eq!(execute_reshard_with_store(&dp_plan, &blobs).unwrap(), layer0_full);

        // Divergent DP replica (same slice, different raw_blake3) MUST fail closed!
        dp2_shards[4].raw_blake3[0] ^= 0xFF;
        assert!(matches!(
            plan_reshard(&dp2_shards, &unsharded_target),
            Err(DistCkptError::IntegrityMismatch(_))
        ));
    }

    #[test]
    fn reshard_3d_scalar_coverage_gap_overlap_and_failpoint() {
        let _fp_lock = FAILPOINT_RWLOCK.write().unwrap_or_else(|e| e.into_inner());
        let blobs = InMemoryBlobStore::new();

        // 3D tensor [4, 6, 8] FP32 partitioned into 2x2x2 = 8 sub-blocks -> merged to [4, 6, 8].
        let shape = vec![4usize, 6usize, 8usize];
        let eb = Dtype::Fp32.elem_bytes();
        let full_3d = make_pattern_bytes(4 * 6 * 8, eb, 77);
        let mut src_3d = Vec::new();
        for z in 0..2 {
            for y in 0..2 {
                for x in 0..2 {
                    let off = vec![z * 2, y * 3, x * 4];
                    let lshape = vec![2, 3, 4];
                    let slice = slice_nd(&full_3d, &shape, &off, &lshape, eb);
                    src_3d.push(put_shard(
                        &blobs,
                        "conv3d.weight",
                        shape.clone(),
                        off,
                        lshape,
                        Dtype::Fp32,
                        vec![],
                        &slice,
                    ));
                }
            }
        }

        let target_sub = TensorShardSpec {
            name: "conv3d.weight".into(),
            global_shape: shape.clone(),
            local_offset: vec![1, 1, 2],
            local_shape: vec![3, 4, 5],
            dtype: Dtype::Fp32,
            placements: vec![],
            blob_hash: [0u8; 32],
            raw_blake3: [0u8; 32],
        };
        let plan = plan_reshard(&src_3d, &target_sub).unwrap();
        let got = execute_reshard_with_store(&plan, &blobs).unwrap();
        let expected = slice_nd(&full_3d, &shape, &[1, 1, 2], &[3, 4, 5], eb);
        assert_eq!(got, expected);

        // Failpoint `"dist_ckpt.reshard.copy"` must abort copy.
        {
            let _fp = FailpointGuard::arm(
                "dist_ckpt.reshard.copy",
                FailpointAction::Error("injected copy error".into()),
            );
            let err = execute_reshard_with_store(&plan, &blobs).unwrap_err();
            assert!(matches!(err, DistCkptError::Failpoint(_)), "got {err:?}");
        }

        // Coverage gap: drop 1 of the 8 octants -> must fail with ReshardCoverageGap.
        let incomplete = &src_3d[..7];
        let full_target = TensorShardSpec {
            name: "conv3d.weight".into(),
            global_shape: shape.clone(),
            local_offset: vec![0, 0, 0],
            local_shape: shape.clone(),
            dtype: Dtype::Fp32,
            placements: vec![ShardAxis::Replicated],
            blob_hash: [0u8; 32],
            raw_blake3: [0u8; 32],
        };
        let gap_err = plan_reshard(incomplete, &full_target).unwrap_err();
        match gap_err {
            DistCkptError::ReshardCoverageGap {
                covered, expected, ..
            } => {
                assert_eq!(expected, 4 * 6 * 8);
                assert_eq!(covered, 7 * 2 * 3 * 4);
            }
            other => panic!("expected ReshardCoverageGap, got {other:?}"),
        }

        // Partial overlap between distinct source boxes -> must fail with ReshardOverlap.
        let mut overlapping = src_3d.clone();
        let extra_slice = slice_nd(&full_3d, &shape, &[1, 0, 0], &[2, 6, 8], eb);
        overlapping.push(put_shard(
            &blobs,
            "conv3d.weight",
            shape.clone(),
            vec![1, 0, 0],
            vec![2, 6, 8],
            Dtype::Fp32,
            vec![],
            &extra_slice,
        ));
        assert!(matches!(
            plan_reshard(&overlapping, &full_target),
            Err(DistCkptError::ReshardOverlap { .. })
        ));

        // 0-D scalar round-trip.
        let scalar_bytes = 3.1415927f32.to_le_bytes().to_vec();
        let scalar_src = put_shard(
            &blobs,
            "grad_scale",
            vec![],
            vec![],
            vec![],
            Dtype::Fp32,
            vec![ShardAxis::Replicated],
            &scalar_bytes,
        );
        let scalar_plan = plan_reshard(&[scalar_src.clone()], &scalar_src).unwrap();
        assert_eq!(
            execute_reshard_with_store(&scalar_plan, &blobs).unwrap(),
            scalar_bytes
        );
    }

    #[test]
    fn moe_expert_resharding_ep2_to_ep4() {
        let _fp_lock = FAILPOINT_RWLOCK.read().unwrap_or_else(|e| e.into_inner());
        let blobs = InMemoryBlobStore::new();
        let num_experts = 8usize;
        let eb = Dtype::Bf16.elem_bytes();

        // Part A: Per-expert ExpertLocal placement + TP=2 on (EP=2, TP=2) -> resharded to (EP=4, TP=1).
        let expert_shape = vec![8usize, 16usize];
        let expert_truth: Vec<Vec<u8>> = (0..num_experts)
            .map(|e| make_pattern_bytes(8 * 16, eb, 500 + e as u32))
            .collect();

        let src_mesh = DeviceMesh::new(1, 2, 1, 1, 2); // EP=2, TP=2 => 4 ranks
        let mut src_shards = Vec::new();
        for rank in 0..src_mesh.world_size() {
            let c = src_mesh.coords_for_rank(rank);
            let e_start = c.ep * 4;
            for expert_id in e_start..(e_start + 4) {
                let off = vec![0, c.tp * 8];
                let lshape = vec![8, 8];
                let slice = slice_nd(&expert_truth[expert_id], &expert_shape, &off, &lshape, eb);
                src_shards.push(put_shard(
                    &blobs,
                    "layers.0.moe.w_gate",
                    expert_shape.clone(),
                    off,
                    lshape,
                    Dtype::Bf16,
                    vec![
                        ShardAxis::ExpertLocal {
                            expert_id,
                            num_experts,
                        },
                        ShardAxis::Sharded {
                            dim: 1,
                            shard_idx: c.tp,
                            num_shards: 2,
                        },
                    ],
                    &slice,
                ));
            }
        }

        // Target mesh: EP=4, TP=1 => 4 ranks, each rank loads 2 full experts.
        let dst_mesh = DeviceMesh::new(1, 1, 1, 1, 4);
        for dst_rank in 0..dst_mesh.world_size() {
            let c = dst_mesh.coords_for_rank(dst_rank);
            let e_start = c.ep * 2;
            for expert_id in e_start..(e_start + 2) {
                let target = TensorShardSpec {
                    name: "layers.0.moe.w_gate".into(),
                    global_shape: expert_shape.clone(),
                    local_offset: vec![0, 0],
                    local_shape: expert_shape.clone(),
                    dtype: Dtype::Bf16,
                    placements: vec![ShardAxis::ExpertLocal {
                        expert_id,
                        num_experts,
                    }],
                    blob_hash: [0u8; 32],
                    raw_blake3: [0u8; 32],
                };
                let plan = plan_reshard(&src_shards, &target).unwrap();
                assert_eq!(plan.ops.len(), 2, "each expert merges TP=2 halves");
                let restored = execute_reshard_with_store(&plan, &blobs).unwrap();
                assert_eq!(
                    restored, expert_truth[expert_id],
                    "MoE expert {expert_id} mismatch on EP=4 rank {dst_rank}"
                );
            }
        }

        // Part B: Fused 3D expert tensor [8, 6, 12] sharded along expert axis dim 0 (EP=2 -> EP=4).
        let fused_shape = vec![8usize, 6usize, 12usize];
        let fused_full = make_pattern_bytes(8 * 6 * 12, eb, 900);
        let mut fused_src = Vec::new();
        for ep_rank in 0..2usize {
            let off = vec![ep_rank * 4, 0, 0];
            let lshape = vec![4, 6, 12];
            let slice = slice_nd(&fused_full, &fused_shape, &off, &lshape, eb);
            fused_src.push(put_shard(
                &blobs,
                "layers.0.moe.experts_fused",
                fused_shape.clone(),
                off,
                lshape,
                Dtype::Bf16,
                vec![ShardAxis::Sharded {
                    dim: 0,
                    shard_idx: ep_rank,
                    num_shards: 2,
                }],
                &slice,
            ));
        }
        for ep_rank in 0..4usize {
            let off = vec![ep_rank * 2, 0, 0];
            let lshape = vec![2, 6, 12];
            let target = TensorShardSpec {
                name: "layers.0.moe.experts_fused".into(),
                global_shape: fused_shape.clone(),
                local_offset: off.clone(),
                local_shape: lshape.clone(),
                dtype: Dtype::Bf16,
                placements: vec![ShardAxis::Sharded {
                    dim: 0,
                    shard_idx: ep_rank,
                    num_shards: 4,
                }],
                blob_hash: [0u8; 32],
                raw_blake3: [0u8; 32],
            };
            let plan = plan_reshard(&fused_src, &target).unwrap();
            let restored = execute_reshard_with_store(&plan, &blobs).unwrap();
            let expected = slice_nd(&fused_full, &fused_shape, &off, &lshape, eb);
            assert_eq!(restored, expected);
        }
    }

    #[test]
    fn lora_delta_branch_roundtrip_size_reduction_and_integrity() {
        let _fp_lock = FAILPOINT_RWLOCK.read().unwrap_or_else(|e| e.into_inner());
        let dir = temp_dir("lora_branch");
        let blobs = InMemoryBlobStore::new();

        let meta = LoRaAdapterMeta {
            adapter_name: "sft_math_r4".into(),
            base_run_id: "llama3_8b_pretrain".into(),
            base_branch: "main".into(),
            base_step: 42_000,
            rank: 4,
            alpha: 16.0,
            target_modules: vec!["q_proj".into(), "v_proj".into()],
        };
        meta.validate().unwrap();
        assert!((meta.scaling() - 4.0).abs() < 1e-6);

        let eb = Dtype::Fp32.elem_bytes();
        // Large frozen base weights: 2 * [512, 512] FP32 = 2,097,152 bytes (2 MiB).
        let base_q = make_pattern_bytes(512 * 512, eb, 11);
        let base_v = make_pattern_bytes(512 * 512, eb, 22);
        // Lightweight rank=4 BF16 LoRA tensors: 4 * (4 * 512 * 2B) = 16,384 bytes (128x smaller).
        let lora_eb = Dtype::Bf16.elem_bytes();
        let q_a = make_pattern_bytes(4 * 512, lora_eb, 33);
        let q_b = make_pattern_bytes(512 * 4, lora_eb, 44);
        let v_a = make_pattern_bytes(4 * 512, lora_eb, 55);
        let v_b = make_pattern_bytes(512 * 4, lora_eb, 66);

        let full_state = vec![
            LoRaTensorData {
                name: "layers.0.q_proj.weight".into(),
                shape: vec![512, 512],
                dtype: Dtype::Fp32,
                bytes: base_q.clone(),
            },
            LoRaTensorData {
                name: "layers.0.v_proj.weight".into(),
                shape: vec![512, 512],
                dtype: Dtype::Fp32,
                bytes: base_v.clone(),
            },
            LoRaTensorData {
                name: "layers.0.q_proj.lora_A.weight".into(),
                shape: vec![4, 512],
                dtype: Dtype::Bf16,
                bytes: q_a.clone(),
            },
            LoRaTensorData {
                name: "layers.0.q_proj.lora_B.weight".into(),
                shape: vec![512, 4],
                dtype: Dtype::Bf16,
                bytes: q_b.clone(),
            },
            LoRaTensorData {
                name: "layers.0.v_proj.lora_A.weight".into(),
                shape: vec![4, 512],
                dtype: Dtype::Bf16,
                bytes: v_a.clone(),
            },
            LoRaTensorData {
                name: "layers.0.v_proj.lora_B.weight".into(),
                shape: vec![512, 4],
                dtype: Dtype::Bf16,
                bytes: v_b.clone(),
            },
        ];

        // Strict save MUST reject base weights.
        assert!(matches!(
            LoRaDeltaBranch::save_with_store(meta.clone(), None, &full_state, &blobs),
            Err(DistCkptError::LoRaError { .. })
        ));

        // Filtered save stores ONLY lora_A / lora_B tensors (>100x smaller than base weights!).
        let base_pin = *blake3::hash(b"immutable-base-step-42000").as_bytes();
        let branch =
            LoRaDeltaBranch::save_filtered_with_store(meta.clone(), Some(base_pin), &full_state, &blobs)
                .unwrap();
        assert_eq!(branch.tensors.len(), 4);
        assert_eq!(branch.base_manifest_blake3, Some(base_pin));

        let base_total_bytes = (base_q.len() + base_v.len()) as u64;
        assert!(
            base_total_bytes / branch.total_raw_bytes >= 128,
            "expected >100x smaller fork: base={}B lora={}B",
            base_total_bytes,
            branch.total_raw_bytes
        );
        assert_eq!(blobs.total_bytes() as u64, branch.total_raw_bytes);

        // Persist & reload branch manifest from disk atomically.
        let manifest_file = dir.join("sft_math_r4.lora.cbor");
        branch.write_manifest(&manifest_file).unwrap();
        let loaded = LoRaDeltaBranch::load_manifest(&manifest_file).unwrap();
        assert_eq!(loaded, branch);

        // Restore bit-exact LoRA tensors.
        let restored = loaded.restore_with_store(&blobs).unwrap();
        assert_eq!(restored.len(), 4);
        let by_name = |n: &str| restored.iter().find(|t| t.name == n).unwrap().bytes.clone();
        assert_eq!(by_name("layers.0.q_proj.lora_A.weight"), q_a);
        assert_eq!(by_name("layers.0.q_proj.lora_B.weight"), q_b);
        assert_eq!(by_name("layers.0.v_proj.lora_A.weight"), v_a);
        assert_eq!(by_name("layers.0.v_proj.lora_B.weight"), v_b);

        // Tampered manifest fails closed.
        let mut tampered = loaded.clone();
        tampered.meta.base_step = 99_999;
        assert!(matches!(
            tampered.verify(),
            Err(DistCkptError::IntegrityMismatch(_))
        ));

        // Bitflip inside CAS blob fails closed on restore.
        let first_hash = loaded.tensors[0].blob_hash;
        assert!(blobs.corrupt_blob_for_test(&first_hash, 0, 0x80));
        assert!(matches!(
            loaded.restore_with_store(&blobs),
            Err(DistCkptError::IntegrityMismatch(_))
        ));

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn cas_blob_store_reshard_and_lora_end_to_end() {
        let _fp_lock = FAILPOINT_RWLOCK.read().unwrap_or_else(|e| e.into_inner());
        let dir = temp_dir("cas_e2e");
        let cas = CasBlobStore::open(&dir).unwrap();

        // 1. Store TP=2 shards into real CasBlobStore and execute_reshard to TP=1.
        let shape = vec![8usize, 16usize];
        let eb = Dtype::Bf16.elem_bytes();
        let full = make_pattern_bytes(8 * 16, eb, 314);
        let mut src_shards = Vec::new();
        for tp in 0..2usize {
            let off = vec![0, tp * 8];
            let lshape = vec![8, 8];
            let slice = slice_nd(&full, &shape, &off, &lshape, eb);
            let blob_hash = cas.put_blob(&slice).unwrap();
            let raw_blake3 = *blake3::hash(&slice).as_bytes();
            src_shards.push(TensorShardSpec {
                name: "attn.o_proj.weight".into(),
                global_shape: shape.clone(),
                local_offset: off,
                local_shape: lshape,
                dtype: Dtype::Bf16,
                placements: vec![ShardAxis::Sharded {
                    dim: 1,
                    shard_idx: tp,
                    num_shards: 2,
                }],
                blob_hash,
                raw_blake3,
            });
        }
        let target = TensorShardSpec {
            name: "attn.o_proj.weight".into(),
            global_shape: shape.clone(),
            local_offset: vec![0, 0],
            local_shape: shape,
            dtype: Dtype::Bf16,
            placements: vec![ShardAxis::Replicated],
            blob_hash: [0u8; 32],
            raw_blake3: [0u8; 32],
        };
        let plan = plan_reshard(&src_shards, &target).unwrap();
        let restored = execute_reshard(&plan, &cas).unwrap();
        assert_eq!(restored, full);

        // 2. Save & restore LoRaDeltaBranch directly via real CasBlobStore.
        let meta = LoRaAdapterMeta {
            adapter_name: "cas_lora_r4".into(),
            base_run_id: "pretrain_v1".into(),
            base_branch: "main".into(),
            base_step: 1000,
            rank: 4,
            alpha: 8.0,
            target_modules: vec!["q_proj".into()],
        };
        let lora_a = make_pattern_bytes(4 * 32, eb, 901);
        let lora_b = make_pattern_bytes(32 * 4, eb, 902);
        let tensors = vec![
            LoRaTensorData {
                name: "layers.0.q_proj.lora_A.weight".into(),
                shape: vec![4, 32],
                dtype: Dtype::Bf16,
                bytes: lora_a.clone(),
            },
            LoRaTensorData {
                name: "layers.0.q_proj.lora_B.weight".into(),
                shape: vec![32, 4],
                dtype: Dtype::Bf16,
                bytes: lora_b.clone(),
            },
        ];
        let branch = LoRaDeltaBranch::save(meta, None, &tensors, &cas).unwrap();
        let out = branch.restore(&cas).unwrap();
        assert_eq!(out[0].bytes, lora_a);
        assert_eq!(out[1].bytes, lora_b);

        let _ = std::fs::remove_dir_all(&dir);
    }
}
