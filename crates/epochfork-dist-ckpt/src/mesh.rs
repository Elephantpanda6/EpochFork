//! 5D parallelism device mesh (`DP x PP x EP x CP x TP`) and N-dimensional tensor shard descriptors.
//!
//! Rank-to-coordinate mapping uses standard intra-node locality order `(dp, pp, ep, cp, tp)` with
//! `tp` fastest-varying so tensor-parallel ranks map to contiguous NVLink peers.

use crate::commit::DistCkptError;
use epochfork_codec::Dtype;
use epochfork_core::debug::check_invariant;
use serde::{Deserialize, Serialize};

/// 5D coordinate tuple locating a single rank inside a [`DeviceMesh`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct MeshCoords {
    pub dp: usize,
    pub tp: usize,
    pub pp: usize,
    pub cp: usize,
    pub ep: usize,
}

/// 5D distributed parallelism topology (`DP`, `TP`, `PP`, `CP`, `EP`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct DeviceMesh {
    pub dp: usize,
    pub tp: usize,
    pub pp: usize,
    pub cp: usize,
    pub ep: usize,
}

impl Default for DeviceMesh {
    fn default() -> Self {
        Self::single_rank()
    }
}

impl DeviceMesh {
    /// Creates a 5D `DeviceMesh` with explicit parallelism degrees.
    pub const fn new(dp: usize, tp: usize, pp: usize, cp: usize, ep: usize) -> Self {
        Self { dp, tp, pp, cp, ep }
    }

    /// Returns a trivial single-rank `(1, 1, 1, 1, 1)` mesh.
    pub const fn single_rank() -> Self {
        Self {
            dp: 1,
            tp: 1,
            pp: 1,
            cp: 1,
            ep: 1,
        }
    }

    /// Validates that all 5 mesh dimensions are strictly positive and their product fits in `usize`.
    pub fn validate(&self) -> Result<(), DistCkptError> {
        let dims = [
            ("dp", self.dp),
            ("tp", self.tp),
            ("pp", self.pp),
            ("cp", self.cp),
            ("ep", self.ep),
        ];
        for (name, val) in dims {
            if val == 0 {
                return Err(DistCkptError::InvalidMesh(format!(
                    "mesh dimension '{name}' must be >= 1, got 0"
                )));
            }
        }
        let _ = self.checked_world_size()?;
        Ok(())
    }

    /// Computes total world size (`dp * tp * pp * cp * ep`) with overflow checking.
    pub fn checked_world_size(&self) -> Result<usize, DistCkptError> {
        self.dp
            .checked_mul(self.tp)
            .and_then(|v| v.checked_mul(self.pp))
            .and_then(|v| v.checked_mul(self.cp))
            .and_then(|v| v.checked_mul(self.ep))
            .ok_or_else(|| {
                DistCkptError::InvalidMesh(format!(
                    "mesh world_size overflow for (dp={}, tp={}, pp={}, cp={}, ep={})",
                    self.dp, self.tp, self.pp, self.cp, self.ep
                ))
            })
    }

    /// Returns total world size (`dp * tp * pp * cp * ep`).
    pub fn world_size(&self) -> usize {
        self.dp
            .saturating_mul(self.tp)
            .saturating_mul(self.pp)
            .saturating_mul(self.cp)
            .saturating_mul(self.ep)
    }

    /// Fallible conversion from a linear global `rank` in `0..world_size()` to 5D [`MeshCoords`].
    ///
    /// Uses row-major order `(dp, pp, ep, cp, tp)` with `tp` fastest-varying.
    pub fn try_coords_for_rank(&self, rank: usize) -> Result<MeshCoords, DistCkptError> {
        self.validate()?;
        let ws = self.checked_world_size()?;
        if rank >= ws {
            return Err(DistCkptError::InvalidMesh(format!(
                "rank {rank} out of bounds for world_size {ws}"
            )));
        }

        let tp = rank % self.tp;
        let rem = rank / self.tp;
        let cp = rem % self.cp;
        let rem = rem / self.cp;
        let ep = rem % self.ep;
        let rem = rem / self.ep;
        let pp = rem % self.pp;
        let dp = rem / self.pp;

        let coords = MeshCoords { dp, tp, pp, cp, ep };
        check_invariant(
            "dist_ckpt",
            dp < self.dp && tp < self.tp && pp < self.pp && cp < self.cp && ep < self.ep,
            "computed MeshCoords exceeded mesh bounds",
        )
        .map_err(DistCkptError::InvariantViolation)?;
        Ok(coords)
    }

    /// Converts a linear global `rank` in `0..world_size()` to 5D [`MeshCoords`].
    ///
    /// # Panics
    /// Panics if the mesh is invalid or `rank >= self.world_size()`.
    pub fn coords_for_rank(&self, rank: usize) -> MeshCoords {
        self.try_coords_for_rank(rank)
            .expect("DeviceMesh::coords_for_rank called with invalid mesh or out-of-range rank")
    }

    /// Fallible inverse mapping from 5D [`MeshCoords`] back to a linear global rank.
    pub fn try_rank_for_coords(&self, coords: MeshCoords) -> Result<usize, DistCkptError> {
        self.validate()?;
        if coords.dp >= self.dp
            || coords.tp >= self.tp
            || coords.pp >= self.pp
            || coords.cp >= self.cp
            || coords.ep >= self.ep
        {
            return Err(DistCkptError::InvalidMesh(format!(
                "coords {coords:?} out of bounds for mesh {self:?}"
            )));
        }

        let rank = ((((coords.dp * self.pp + coords.pp) * self.ep + coords.ep) * self.cp
            + coords.cp)
            * self.tp)
            + coords.tp;
        Ok(rank)
    }

    /// Converts 5D [`MeshCoords`] back to its unique linear global rank in `0..world_size()`.
    ///
    /// # Panics
    /// Panics if the mesh is invalid or any coordinate exceeds its mesh dimension.
    pub fn rank_for_coords(&self, coords: MeshCoords) -> usize {
        self.try_rank_for_coords(coords)
            .expect("DeviceMesh::rank_for_coords called with invalid mesh or out-of-range coords")
    }
}

/// Placement annotation describing how one parallelism axis distributes a tensor shard.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum ShardAxis {
    /// Full tensor (or local sub-slice) is replicated across this parallelism group.
    Replicated,
    /// Tensor is partitioned along tensor dimension `dim` into `num_shards`, holding `shard_idx`.
    Sharded {
        dim: usize,
        shard_idx: usize,
        num_shards: usize,
    },
    /// Mixture-of-Experts local placement pinning this shard to a specific logical `expert_id`.
    ExpertLocal {
        expert_id: usize,
        num_experts: usize,
    },
}

/// Content-addressed descriptor for a single rank's N-dimensional shard of a global tensor.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TensorShardSpec {
    pub name: String,
    pub global_shape: Vec<usize>,
    pub local_offset: Vec<usize>,
    pub local_shape: Vec<usize>,
    pub dtype: Dtype,
    pub placements: Vec<ShardAxis>,
    pub blob_hash: [u8; 32],
    pub raw_blake3: [u8; 32],
}

impl TensorShardSpec {
    /// Validates shard tensor name, dimensionality, bounding box, checked byte size, and placements.
    pub fn validate(&self) -> Result<(), DistCkptError> {
        let err = |reason: String| DistCkptError::InvalidShard {
            name: self.name.clone(),
            reason,
        };

        if self.name.is_empty() || self.name.len() > 512 || self.name.contains('\0') {
            return Err(err(
                "tensor name must be 1..=512 bytes and must not contain NUL".into(),
            ));
        }

        let ndim = self.global_shape.len();
        if self.local_offset.len() != ndim || self.local_shape.len() != ndim {
            return Err(err(format!(
                "rank mismatch: global_shape ndim={}, local_offset ndim={}, local_shape ndim={}",
                ndim,
                self.local_offset.len(),
                self.local_shape.len()
            )));
        }

        for d in 0..ndim {
            let g = self.global_shape[d];
            let off = self.local_offset[d];
            let len = self.local_shape[d];
            if g > 0 && len == 0 {
                return Err(err(format!(
                    "dim {d}: local_shape must be > 0 when global_shape[{d}]={g}"
                )));
            }
            let end = off.checked_add(len).ok_or_else(|| {
                err(format!("dim {d}: local_offset ({off}) + local_shape ({len}) overflows usize"))
            })?;
            if end > g {
                return Err(err(format!(
                    "dim {d}: local slice [{off}..{end}) exceeds global_shape[{d}]={g}"
                )));
            }
        }

        let elem_bytes = self.dtype.elem_bytes();
        if elem_bytes == 0 {
            return Err(err("dtype elem_bytes must be > 0".into()));
        }

        let _ = self.global_byte_len()?;
        let _ = self.local_byte_len()?;

        let mut seen_expert = false;
        for placement in &self.placements {
            match *placement {
                ShardAxis::Replicated => {}
                ShardAxis::Sharded {
                    dim,
                    shard_idx,
                    num_shards,
                } => {
                    if dim >= ndim {
                        return Err(err(format!(
                            "Sharded placement dim {dim} out of range for ndim={ndim}"
                        )));
                    }
                    if num_shards == 0 {
                        return Err(err("Sharded placement num_shards must be >= 1".into()));
                    }
                    if shard_idx >= num_shards {
                        return Err(err(format!(
                            "Sharded placement shard_idx {shard_idx} >= num_shards {num_shards}"
                        )));
                    }
                }
                ShardAxis::ExpertLocal {
                    expert_id,
                    num_experts,
                } => {
                    if seen_expert {
                        return Err(err(
                            "duplicate ExpertLocal placement on single TensorShardSpec".into(),
                        ));
                    }
                    seen_expert = true;
                    if num_experts == 0 {
                        return Err(err(
                            "ExpertLocal placement num_experts must be >= 1".into(),
                        ));
                    }
                    if expert_id >= num_experts {
                        return Err(err(format!(
                            "ExpertLocal placement expert_id {expert_id} >= num_experts {num_experts}"
                        )));
                    }
                }
            }
        }

        Ok(())
    }

    /// Computes total element count of this local shard (`1` for 0-D scalars).
    pub fn local_num_elements(&self) -> Result<usize, DistCkptError> {
        checked_shape_elements(&self.local_shape, &self.name)
    }

    /// Computes exact byte size of this local shard's raw tensor payload.
    pub fn local_byte_len(&self) -> Result<usize, DistCkptError> {
        let elems = self.local_num_elements()?;
        elems.checked_mul(self.dtype.elem_bytes()).ok_or_else(|| {
            DistCkptError::InvalidShard {
                name: self.name.clone(),
                reason: "local shard byte length overflow".into(),
            }
        })
    }

    /// Computes total element count of the global tensor (`1` for 0-D scalars).
    pub fn global_num_elements(&self) -> Result<usize, DistCkptError> {
        checked_shape_elements(&self.global_shape, &self.name)
    }

    /// Computes exact byte size of the global tensor.
    pub fn global_byte_len(&self) -> Result<usize, DistCkptError> {
        let elems = self.global_num_elements()?;
        elems.checked_mul(self.dtype.elem_bytes()).ok_or_else(|| {
            DistCkptError::InvalidShard {
                name: self.name.clone(),
                reason: "global tensor byte length overflow".into(),
            }
        })
    }

    /// Returns `(expert_id, num_experts)` if this shard carries an [`ShardAxis::ExpertLocal`] placement.
    pub fn expert_placement(&self) -> Option<(usize, usize)> {
        self.placements.iter().find_map(|p| match *p {
            ShardAxis::ExpertLocal {
                expert_id,
                num_experts,
            } => Some((expert_id, num_experts)),
            _ => None,
        })
    }

    /// Returns `true` if the local shard spans the entire global tensor.
    pub fn is_replicated(&self) -> bool {
        self.local_offset.iter().all(|&o| o == 0) && self.local_shape == self.global_shape
    }
}

pub(crate) fn checked_shape_elements(shape: &[usize], name: &str) -> Result<usize, DistCkptError> {
    shape
        .iter()
        .try_fold(1usize, |acc, &d| acc.checked_mul(d))
        .ok_or_else(|| DistCkptError::InvalidShard {
            name: name.to_string(),
            reason: format!("element count overflow for shape {shape:?}"),
        })
}
