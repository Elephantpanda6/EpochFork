//! Exact N-dimensional load-time resharding planner and strided CAS slice executor.
//!
//! Supports arbitrary 5D `(dp, tp, pp, cp, ep)` topology changes (including MoE expert remapping
//! and DP replica deduplication) with mathematical 100% coverage & zero-overlap verification in
//! `O(K^2 * ndim)` time without allocating per-element bitmaps.

use crate::commit::DistCkptError;
use crate::mesh::{checked_shape_elements, TensorShardSpec};
use epochfork_codec::{CasBlobStore, Dtype};
use epochfork_core::debug::{check_failpoint, check_invariant, debug_config, record_event};
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::sync::{Arc, Mutex};

/// Pluggable read-only content-addressed blob interface for zero-disk resharding and tests.
pub trait BlobReader: Send + Sync {
    fn get_blob(&self, hash: &[u8; 32]) -> Result<Vec<u8>, DistCkptError>;
}

/// Pluggable read-write content-addressed blob store interface.
pub trait BlobStore: BlobReader {
    fn put_blob(&self, bytes: &[u8]) -> Result<[u8; 32], DistCkptError>;
    fn contains_blob(&self, hash: &[u8; 32]) -> bool;
}

impl BlobReader for CasBlobStore {
    fn get_blob(&self, hash: &[u8; 32]) -> Result<Vec<u8>, DistCkptError> {
        CasBlobStore::get_blob(self, hash).map_err(DistCkptError::Codec)
    }
}

impl BlobStore for CasBlobStore {
    fn put_blob(&self, bytes: &[u8]) -> Result<[u8; 32], DistCkptError> {
        CasBlobStore::put_blob(self, bytes).map_err(DistCkptError::Codec)
    }

    fn contains_blob(&self, hash: &[u8; 32]) -> bool {
        CasBlobStore::has_blob(self, hash)
    }
}

/// Deterministic zero-disk in-memory CAS blob store for unit tests and fault injection.
#[derive(Debug, Clone, Default)]
pub struct InMemoryBlobStore {
    blobs: Arc<Mutex<HashMap<[u8; 32], Vec<u8>>>>,
}

impl InMemoryBlobStore {
    pub fn new() -> Self {
        Self::default()
    }

    /// Returns the number of unique content-addressed blobs currently stored.
    pub fn len(&self) -> usize {
        self.blobs.lock().unwrap_or_else(|e| e.into_inner()).len()
    }

    /// Returns `true` if no blobs are stored.
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Returns the sum of raw byte lengths across all stored blobs.
    pub fn total_bytes(&self) -> usize {
        self.blobs
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .values()
            .map(Vec::len)
            .sum()
    }

    /// Corrupts an already-stored blob in place (useful for bitflip integrity tests).
    pub fn corrupt_blob_for_test(&self, hash: &[u8; 32], byte_idx: usize, xor_mask: u8) -> bool {
        let mut guard = self.blobs.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(buf) = guard.get_mut(hash) {
            if byte_idx < buf.len() {
                buf[byte_idx] ^= xor_mask;
                return true;
            }
        }
        false
    }
}

impl BlobReader for InMemoryBlobStore {
    fn get_blob(&self, hash: &[u8; 32]) -> Result<Vec<u8>, DistCkptError> {
        let guard = self.blobs.lock().unwrap_or_else(|e| e.into_inner());
        guard.get(hash).cloned().ok_or_else(|| {
            DistCkptError::IntegrityMismatch(format!("CAS blob {} not found", hex::encode(hash)))
        })
    }
}

impl BlobStore for InMemoryBlobStore {
    fn put_blob(&self, bytes: &[u8]) -> Result<[u8; 32], DistCkptError> {
        let hash = *blake3::hash(bytes).as_bytes();
        let mut guard = self.blobs.lock().unwrap_or_else(|e| e.into_inner());
        guard.entry(hash).or_insert_with(|| bytes.to_vec());
        Ok(hash)
    }

    fn contains_blob(&self, hash: &[u8; 32]) -> bool {
        self.blobs
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .contains_key(hash)
    }
}

/// A single N-dimensional strided sub-tensor copy from one source CAS blob into the target shard.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ReshardSliceOp {
    pub src_blob_hash: [u8; 32],
    pub src_local_shape: Vec<usize>,
    pub src_slice_offset: Vec<usize>,
    pub dst_slice_offset: Vec<usize>,
    pub copy_shape: Vec<usize>,
}

/// Complete, verified N-dimensional resharding execution plan for one target local tensor shard.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ReshardPlan {
    pub tensor_name: String,
    pub dtype: Dtype,
    pub target_local_shape: Vec<usize>,
    pub ops: Vec<ReshardSliceOp>,
}

impl ReshardPlan {
    /// Returns the total element count of the target local shard (`1` for 0-D scalars).
    pub fn target_num_elements(&self) -> Result<usize, DistCkptError> {
        checked_shape_elements(&self.target_local_shape, &self.tensor_name)
    }

    /// Returns the total contiguous byte size of the target local shard.
    pub fn target_byte_len(&self) -> Result<usize, DistCkptError> {
        let elems = self.target_num_elements()?;
        elems.checked_mul(self.dtype.elem_bytes()).ok_or_else(|| {
            DistCkptError::ReshardPlanError {
                name: self.tensor_name.clone(),
                reason: "target local byte length overflow".into(),
            }
        })
    }

    /// Validates dimensionality, slice bounds, disjointness, and exact 100% coverage of `self`.
    pub fn validate(&self) -> Result<(), DistCkptError> {
        let ndim = self.target_local_shape.len();
        if self.dtype.elem_bytes() == 0 {
            return Err(DistCkptError::ReshardPlanError {
                name: self.tensor_name.clone(),
                reason: "dtype elem_bytes must be > 0".into(),
            });
        }
        let _ = self.target_byte_len()?;

        for (idx, op) in self.ops.iter().enumerate() {
            if op.src_local_shape.len() != ndim
                || op.src_slice_offset.len() != ndim
                || op.dst_slice_offset.len() != ndim
                || op.copy_shape.len() != ndim
            {
                return Err(DistCkptError::ReshardPlanError {
                    name: self.tensor_name.clone(),
                    reason: format!("op {idx} rank mismatch against target ndim={ndim}"),
                });
            }

            let src_elems = checked_shape_elements(&op.src_local_shape, &self.tensor_name)?;
            let _ = src_elems
                .checked_mul(self.dtype.elem_bytes())
                .ok_or_else(|| DistCkptError::ReshardPlanError {
                    name: self.tensor_name.clone(),
                    reason: format!("op {idx} source byte length overflow"),
                })?;

            for d in 0..ndim {
                if op.copy_shape[d] == 0 {
                    return Err(DistCkptError::ReshardPlanError {
                        name: self.tensor_name.clone(),
                        reason: format!("op {idx} has zero copy_shape on dim {d}"),
                    });
                }
                let src_end = op.src_slice_offset[d]
                    .checked_add(op.copy_shape[d])
                    .ok_or_else(|| DistCkptError::ReshardPlanError {
                        name: self.tensor_name.clone(),
                        reason: format!("op {idx} src slice overflow on dim {d}"),
                    })?;
                if src_end > op.src_local_shape[d] {
                    return Err(DistCkptError::ReshardPlanError {
                        name: self.tensor_name.clone(),
                        reason: format!(
                            "op {idx} src slice [{}..{src_end}) exceeds src_local_shape[{d}]={}",
                            op.src_slice_offset[d], op.src_local_shape[d]
                        ),
                    });
                }
                let dst_end = op.dst_slice_offset[d]
                    .checked_add(op.copy_shape[d])
                    .ok_or_else(|| DistCkptError::ReshardPlanError {
                        name: self.tensor_name.clone(),
                        reason: format!("op {idx} dst slice overflow on dim {d}"),
                    })?;
                if dst_end > self.target_local_shape[d] {
                    return Err(DistCkptError::ReshardPlanError {
                        name: self.tensor_name.clone(),
                        reason: format!(
                            "op {idx} dst slice [{}..{dst_end}) exceeds target_local_shape[{d}]={}",
                            op.dst_slice_offset[d], self.target_local_shape[d]
                        ),
                    });
                }
            }
        }

        verify_ops_disjoint_and_complete(
            &self.tensor_name,
            &self.target_local_shape,
            &self.ops,
        )?;
        Ok(())
    }
}

/// Computes an exact N-dimensional [`ReshardPlan`] mapping `source_shards` to `target_spec`.
///
/// - Deduplicates identical DP/replicated source shards (failing closed if two replicas for the
///   same region report divergent `raw_blake3` or `blob_hash`).
/// - Preserves MoE `ShardAxis::ExpertLocal` affinity so experts are remapped cleanly across any
///   `EP` (and combined `TP`/`PP`/`CP`/`DP`) topology change.
/// - Proves 100% element coverage with zero gaps and zero overlaps before returning.
pub fn plan_reshard(
    source_shards: &[TensorShardSpec],
    target_spec: &TensorShardSpec,
) -> Result<ReshardPlan, DistCkptError> {
    target_spec.validate()?;

    let target_expert = target_spec.expert_placement();
    let ndim = target_spec.global_shape.len();

    type ReplicaKey = (Vec<usize>, Vec<usize>, Option<(usize, usize)>);
    let mut dedup_map: HashMap<ReplicaKey, &TensorShardSpec> = HashMap::new();
    let mut unique_sources: Vec<&TensorShardSpec> = Vec::new();
    let mut saw_any_name_match = false;

    for src in source_shards {
        if src.name != target_spec.name {
            continue;
        }
        saw_any_name_match = true;
        src.validate()?;

        if src.global_shape != target_spec.global_shape {
            return Err(DistCkptError::InconsistentTensorMeta {
                name: target_spec.name.clone(),
                reason: format!(
                    "source global_shape {:?} != target global_shape {:?}",
                    src.global_shape, target_spec.global_shape
                ),
            });
        }
        if src.dtype != target_spec.dtype {
            return Err(DistCkptError::InconsistentTensorMeta {
                name: target_spec.name.clone(),
                reason: format!(
                    "source dtype {:?} != target dtype {:?}",
                    src.dtype, target_spec.dtype
                ),
            });
        }

        let src_expert = src.expert_placement();
        match (target_expert, src_expert) {
            (Some((t_eid, t_num)), Some((s_eid, s_num))) => {
                if s_num != t_num {
                    return Err(DistCkptError::ReshardPlanError {
                        name: target_spec.name.clone(),
                        reason: format!(
                            "MoE num_experts mismatch: source has {s_num}, target expects {t_num}"
                        ),
                    });
                }
                if s_eid != t_eid {
                    continue;
                }
            }
            (Some(_), None) | (None, Some(_)) => {
                continue;
            }
            (None, None) => {}
        }

        let key: ReplicaKey = (
            src.local_offset.clone(),
            src.local_shape.clone(),
            src_expert,
        );
        if let Some(prev) = dedup_map.get(&key) {
            if prev.raw_blake3 != src.raw_blake3 || prev.blob_hash != src.blob_hash {
                return Err(DistCkptError::IntegrityMismatch(format!(
                    "divergent replica shards for tensor '{}' at offset {:?}: {} vs {}",
                    src.name,
                    src.local_offset,
                    hex::encode(prev.raw_blake3),
                    hex::encode(src.raw_blake3)
                )));
            }
            continue;
        }
        dedup_map.insert(key, src);
        unique_sources.push(src);
    }

    let expected_elems = shape_volume_u128(&target_spec.local_shape);
    if !saw_any_name_match && expected_elems > 0 {
        return Err(DistCkptError::ReshardPlanError {
            name: target_spec.name.clone(),
            reason: "no source shards found for target tensor".into(),
        });
    }

    let mut ops: Vec<ReshardSliceOp> = Vec::new();
    if expected_elems > 0 {
        for src in unique_sources {
            let mut src_slice_offset = Vec::with_capacity(ndim);
            let mut dst_slice_offset = Vec::with_capacity(ndim);
            let mut copy_shape = Vec::with_capacity(ndim);
            let mut intersects = true;

            for d in 0..ndim {
                let s_start = src.local_offset[d];
                let s_end = s_start + src.local_shape[d];
                let t_start = target_spec.local_offset[d];
                let t_end = t_start + target_spec.local_shape[d];

                let i_start = s_start.max(t_start);
                let i_end = s_end.min(t_end);
                if i_start >= i_end {
                    intersects = false;
                    break;
                }
                src_slice_offset.push(i_start - s_start);
                dst_slice_offset.push(i_start - t_start);
                copy_shape.push(i_end - i_start);
            }

            if intersects {
                ops.push(ReshardSliceOp {
                    src_blob_hash: src.blob_hash,
                    src_local_shape: src.local_shape.clone(),
                    src_slice_offset,
                    dst_slice_offset,
                    copy_shape,
                });
            }
        }
    }

    ops.sort_by(|a, b| {
        (&a.dst_slice_offset, &a.copy_shape, &a.src_blob_hash).cmp(&(
            &b.dst_slice_offset,
            &b.copy_shape,
            &b.src_blob_hash,
        ))
    });

    verify_ops_disjoint_and_complete(&target_spec.name, &target_spec.local_shape, &ops)?;

    let plan = ReshardPlan {
        tensor_name: target_spec.name.clone(),
        dtype: target_spec.dtype,
        target_local_shape: target_spec.local_shape.clone(),
        ops,
    };

    check_invariant(
        "dist_ckpt",
        expected_elems == 0 || !plan.ops.is_empty(),
        "non-empty reshard target must produce at least one copy op",
    )
    .map_err(DistCkptError::InvariantViolation)?;

    record_event(
        "dist_ckpt",
        "plan_reshard",
        format!(
            "tensor={} target_shape={:?} ops={}",
            plan.tensor_name,
            plan.target_local_shape,
            plan.ops.len()
        ),
        true,
    );
    Ok(plan)
}

/// Executes a verified [`ReshardPlan`] against a production [`CasBlobStore`], returning the
/// contiguous row-major target tensor shard bytes.
pub fn execute_reshard(
    plan: &ReshardPlan,
    cas: &CasBlobStore,
) -> Result<Vec<u8>, DistCkptError> {
    execute_reshard_with_store(plan, cas)
}

/// Executes a verified [`ReshardPlan`] against any pluggable [`BlobReader`] (production
/// [`CasBlobStore`] or [`InMemoryBlobStore`]).
pub fn execute_reshard_with_store<S: BlobReader + ?Sized>(
    plan: &ReshardPlan,
    store: &S,
) -> Result<Vec<u8>, DistCkptError> {
    plan.validate()?;

    let elem_bytes = plan.dtype.elem_bytes();
    let target_byte_len = plan.target_byte_len()?;
    let mut dst = vec![0u8; target_byte_len];
    let mut blob_cache: HashMap<[u8; 32], Vec<u8>> = HashMap::new();
    let trace_ops = debug_config().traces_subsystem("dist_ckpt");

    for (op_idx, op) in plan.ops.iter().enumerate() {
        check_failpoint("dist_ckpt.reshard.copy").map_err(DistCkptError::Failpoint)?;

        let expected_src_bytes =
            checked_shape_elements(&op.src_local_shape, &plan.tensor_name)?
                .checked_mul(elem_bytes)
                .ok_or_else(|| DistCkptError::ReshardPlanError {
                    name: plan.tensor_name.clone(),
                    reason: format!("op {op_idx} source byte length overflow"),
                })?;

        if !blob_cache.contains_key(&op.src_blob_hash) {
            let bytes = store.get_blob(&op.src_blob_hash)?;
            blob_cache.insert(op.src_blob_hash, bytes);
        }
        let src = blob_cache
            .get(&op.src_blob_hash)
            .expect("blob inserted into cache immediately above");

        if src.len() != expected_src_bytes {
            return Err(DistCkptError::IntegrityMismatch(format!(
                "source blob {} for tensor '{}' has {} bytes, expected {} for shape {:?}",
                hex::encode(op.src_blob_hash),
                plan.tensor_name,
                src.len(),
                expected_src_bytes,
                op.src_local_shape
            )));
        }

        copy_nd_slice(
            src,
            &mut dst,
            &op.src_local_shape,
            &plan.target_local_shape,
            &op.src_slice_offset,
            &op.dst_slice_offset,
            &op.copy_shape,
            elem_bytes,
        );

        if trace_ops {
            record_event(
                "dist_ckpt",
                "reshard_slice_copy",
                format!(
                    "tensor={} op={} dst_off={:?} copy_shape={:?}",
                    plan.tensor_name, op_idx, op.dst_slice_offset, op.copy_shape
                ),
                true,
            );
        }
    }

    check_invariant(
        "dist_ckpt",
        dst.len() == target_byte_len,
        "resharded output buffer size mismatch",
    )
    .map_err(DistCkptError::InvariantViolation)?;

    record_event(
        "dist_ckpt",
        "execute_reshard",
        format!(
            "tensor={} ops={} out_bytes={}",
            plan.tensor_name,
            plan.ops.len(),
            dst.len()
        ),
        true,
    );
    Ok(dst)
}

fn shape_volume_u128(shape: &[usize]) -> u128 {
    shape.iter().fold(1u128, |acc, &d| acc.saturating_mul(d as u128))
}

fn boxes_overlap(a: &ReshardSliceOp, b: &ReshardSliceOp) -> bool {
    let ndim = a.copy_shape.len();
    for d in 0..ndim {
        let a_start = a.dst_slice_offset[d];
        let a_end = a_start + a.copy_shape[d];
        let b_start = b.dst_slice_offset[d];
        let b_end = b_start + b.copy_shape[d];
        if a_start.max(b_start) >= a_end.min(b_end) {
            return false;
        }
    }
    // For ndim == 0 (scalar) or when every dimension overlaps, the two ops overlap.
    true
}

fn verify_ops_disjoint_and_complete(
    tensor_name: &str,
    target_local_shape: &[usize],
    ops: &[ReshardSliceOp],
) -> Result<(), DistCkptError> {
    for i in 0..ops.len() {
        for j in (i + 1)..ops.len() {
            if boxes_overlap(&ops[i], &ops[j]) {
                return Err(DistCkptError::ReshardOverlap {
                    name: tensor_name.to_string(),
                });
            }
        }
    }

    let expected = shape_volume_u128(target_local_shape);
    let mut covered: u128 = 0;
    for op in ops {
        covered = covered.saturating_add(shape_volume_u128(&op.copy_shape));
    }

    if covered != expected {
        return Err(DistCkptError::ReshardCoverageGap {
            name: tensor_name.to_string(),
            covered,
            expected,
        });
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn copy_nd_slice(
    src: &[u8],
    dst: &mut [u8],
    src_shape: &[usize],
    dst_shape: &[usize],
    src_offset: &[usize],
    dst_offset: &[usize],
    copy_shape: &[usize],
    elem_bytes: usize,
) {
    let ndim = copy_shape.len();
    if ndim == 0 {
        dst[..elem_bytes].copy_from_slice(&src[..elem_bytes]);
        return;
    }

    let mut src_strides = vec![1usize; ndim];
    let mut dst_strides = vec![1usize; ndim];
    for d in (0..ndim - 1).rev() {
        src_strides[d] = src_strides[d + 1] * src_shape[d + 1];
        dst_strides[d] = dst_strides[d + 1] * dst_shape[d + 1];
    }

    // Coalesce contiguous full trailing dimensions into a single bulk `copy_from_slice`.
    let mut outer_ndim = ndim - 1;
    let mut inner_elems = copy_shape[ndim - 1];
    while outer_ndim > 0
        && copy_shape[outer_ndim] == src_shape[outer_ndim]
        && copy_shape[outer_ndim] == dst_shape[outer_ndim]
        && src_offset[outer_ndim] == 0
        && dst_offset[outer_ndim] == 0
    {
        outer_ndim -= 1;
        inner_elems *= copy_shape[outer_ndim];
    }

    let chunk_bytes = inner_elems * elem_bytes;
    let mut src_tail_elem = 0usize;
    let mut dst_tail_elem = 0usize;
    for d in outer_ndim..ndim {
        src_tail_elem += src_offset[d] * src_strides[d];
        dst_tail_elem += dst_offset[d] * dst_strides[d];
    }

    if outer_ndim == 0 {
        let s_byte = src_tail_elem * elem_bytes;
        let d_byte = dst_tail_elem * elem_bytes;
        dst[d_byte..d_byte + chunk_bytes].copy_from_slice(&src[s_byte..s_byte + chunk_bytes]);
        return;
    }

    let mut coord = vec![0usize; outer_ndim];
    loop {
        let mut s_elem = src_tail_elem;
        let mut d_elem = dst_tail_elem;
        for d in 0..outer_ndim {
            s_elem += (src_offset[d] + coord[d]) * src_strides[d];
            d_elem += (dst_offset[d] + coord[d]) * dst_strides[d];
        }
        let s_byte = s_elem * elem_bytes;
        let d_byte = d_elem * elem_bytes;
        dst[d_byte..d_byte + chunk_bytes].copy_from_slice(&src[s_byte..s_byte + chunk_bytes]);

        let mut dim = outer_ndim;
        while dim > 0 {
            dim -= 1;
            coord[dim] += 1;
            if coord[dim] < copy_shape[dim] {
                break;
            }
            coord[dim] = 0;
            if dim == 0 {
                return;
            }
        }
    }
}
