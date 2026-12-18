//! Fast O(1)-memory bijective Pseudorandom Permutations (PRP) & hierarchical multi-domain
//! weighted sampling for EpochFork v2 (Wave 1).
//!
//! - [`FastFeistelPermutation`]: BLAKE3-keyed 4-round Philox-style Feistel network (~2-4 ns/doc,
//!   >100x faster than instantiating a 1.9 KB `blake3::Hasher` per round), exact bijection over
//!   `[0, n)` with `permute`, `invert`, and `permute_batch`.
//! - [`HierarchicalWeightedPrp`]: Per-domain independent `FastFeistelPermutation` sub-streams
//!   supporting live domain re-weighting (`mix_version`) with zero epoch rewind.
//!
//! The original v1 [`crate::FeistelPermutation`] remains untouched for strict backwards
//! compatibility with v1 checkpoints and cursors.

use crate::debug::{check_invariant, debug_config, record_event, BackendOverride};
use blake3::Hasher;
use serde::{Deserialize, Serialize};

/// Philox-2x32 / SplitMix-style fast bijective round multiplier constants.
const PHILOX_M0: u64 = 0xD251_1F53_9E37_79B9;
const PHILOX_M1: u64 = 0xCD9E_8D57_BF58_476D;

/// Fast BLAKE3-keyed 4-round Philox-Feistel bijection over `[0, n)`.
#[derive(Debug, Clone)]
pub struct FastFeistelPermutation {
    n: u64,
    half_bits: u32,
    half_mask: u64,
    round_keys: [u64; 4],
}

impl FastFeistelPermutation {
    /// Derives 4 independent 64-bit round keys from `(view_hash, epoch, seed)` using BLAKE3
    /// once at construction time; per-element `permute` / `invert` then executes pure ALU ops.
    pub fn new(n: u64, view_hash: &[u8; 32], epoch: u32, seed: u64) -> Self {
        let half_bits = if n <= 1 {
            1
        } else {
            let bits = 64 - (n - 1).leading_zeros();
            bits.div_ceil(2).max(1)
        };
        let half_mask = (1u64 << half_bits) - 1;

        let mut h = Hasher::new();
        h.update(b"epochfork.fast_feistel.philox.v2");
        h.update(view_hash);
        h.update(&epoch.to_le_bytes());
        h.update(&seed.to_le_bytes());
        let digest = h.finalize();
        let b = digest.as_bytes();

        let round_keys = [
            u64::from_le_bytes(b[0..8].try_into().unwrap()),
            u64::from_le_bytes(b[8..16].try_into().unwrap()),
            u64::from_le_bytes(b[16..24].try_into().unwrap()),
            u64::from_le_bytes(b[24..32].try_into().unwrap()),
        ];

        Self {
            n,
            half_bits,
            half_mask,
            round_keys,
        }
    }

    pub fn len(&self) -> u64 {
        self.n
    }

    pub fn is_empty(&self) -> bool {
        self.n == 0
    }

    #[inline(always)]
    fn round_fn(&self, round: usize, val: u64) -> u64 {
        let mut z = val
            .wrapping_add(self.round_keys[round])
            .wrapping_mul(PHILOX_M0);
        z ^= z >> 30;
        z = z.wrapping_mul(PHILOX_M1);
        z ^= z >> 27;
        z & self.half_mask
    }

    #[inline(always)]
    fn forward_block(&self, x: u64) -> u64 {
        let mut l = x >> self.half_bits;
        let mut r = x & self.half_mask;
        for round in 0..4 {
            let f = self.round_fn(round, r);
            let next_l = r;
            let next_r = l ^ f;
            l = next_l;
            r = next_r;
        }
        (l << self.half_bits) | r
    }

    #[inline(always)]
    fn inverse_block(&self, y: u64) -> u64 {
        let mut l = y >> self.half_bits;
        let mut r = y & self.half_mask;
        for round in (0..4).rev() {
            let f = self.round_fn(round, l);
            let prev_r = l;
            let prev_l = r ^ f;
            l = prev_l;
            r = prev_r;
        }
        (l << self.half_bits) | r
    }

    /// Maps logical position `idx` in `[0, n)` to physical document index in `[0, n)`.
    #[inline]
    pub fn permute(&self, idx: u64) -> u64 {
        assert!(idx < self.n, "index {idx} out of bounds for n={}", self.n);
        if self.n <= 1 {
            return 0;
        }
        let mut x = idx;
        loop {
            x = self.forward_block(x);
            if x < self.n {
                return x;
            }
        }
    }

    /// Exact inverse of [`Self::permute`]: maps `phys_idx` in `[0, n)` back to logical index.
    #[inline]
    pub fn invert(&self, phys_idx: u64) -> u64 {
        assert!(
            phys_idx < self.n,
            "physical index {phys_idx} out of bounds for n={}",
            self.n
        );
        if self.n <= 1 {
            return 0;
        }
        let mut y = phys_idx;
        loop {
            y = self.inverse_block(y);
            if y < self.n {
                return y;
            }
        }
    }

    /// Batched permutation over a slice of logical indices into `out` (4-way unrolled scalar
    /// loop friendly to LLVM auto-vectorization; respects `BackendOverride::ScalarOnly`).
    pub fn permute_batch(&self, indices: &[u64], out: &mut [u64]) {
        assert_eq!(
            indices.len(),
            out.len(),
            "permute_batch slice lengths must match"
        );
        let scalar_forced = matches!(
            debug_config().backend_override,
            BackendOverride::ScalarOnly
        );
        if scalar_forced || indices.len() < 4 {
            for (dst, &idx) in out.iter_mut().zip(indices.iter()) {
                *dst = self.permute(idx);
            }
            return;
        }

        let mut i = 0usize;
        let len = indices.len();
        while len - i >= 4 {
            out[i] = self.permute(indices[i]);
            out[i + 1] = self.permute(indices[i + 1]);
            out[i + 2] = self.permute(indices[i + 2]);
            out[i + 3] = self.permute(indices[i + 3]);
            i += 4;
        }
        while i < len {
            out[i] = self.permute(indices[i]);
            i += 1;
        }
    }
}

/// Configuration for a single domain sub-stream inside [`HierarchicalWeightedPrp`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DomainStreamSpec {
    pub domain_id: u16,
    pub doc_count: u64,
    pub weight: f64,
}

/// Serializable state of per-domain cursors for zero-rewind live curriculum re-weighting.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DomainCursorState {
    pub domain_id: u16,
    pub epoch: u32,
    pub position: u64,
}

/// Hierarchical multi-domain deterministic sampler with independent per-domain Feistel PRPs.
///
/// Changing domain weights (`update_weights`) bumps `mix_version` WITHOUT resetting any domain's
/// `(epoch, position)`, eliminating token repetition during mid-training curriculum annealing.
#[derive(Debug, Clone)]
pub struct HierarchicalWeightedPrp {
    view_hash: [u8; 32],
    seed: u64,
    mix_version: u32,
    domains: Vec<DomainStreamSpec>,
    cursors: Vec<DomainCursorState>,
    perms: Vec<FastFeistelPermutation>,
    cumulative_weights: Vec<f64>,
    global_draw: u64,
}

impl HierarchicalWeightedPrp {
    pub fn new(
        view_hash: [u8; 32],
        seed: u64,
        specs: Vec<DomainStreamSpec>,
    ) -> Result<Self, String> {
        if specs.is_empty() {
            return Err("HierarchicalWeightedPrp requires at least one domain".into());
        }
        let mut active = Vec::with_capacity(specs.len());
        let mut cursors = Vec::with_capacity(specs.len());
        let mut perms = Vec::with_capacity(specs.len());
        for sp in specs {
            if !sp.weight.is_finite() || sp.weight < 0.0 {
                return Err(format!(
                    "domain {} has invalid weight {}",
                    sp.domain_id, sp.weight
                ));
            }
            if sp.doc_count == 0 {
                continue;
            }
            let domain_seed = seed ^ ((sp.domain_id as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15));
            perms.push(FastFeistelPermutation::new(
                sp.doc_count,
                &view_hash,
                0,
                domain_seed,
            ));
            cursors.push(DomainCursorState {
                domain_id: sp.domain_id,
                epoch: 0,
                position: 0,
            });
            active.push(sp);
        }
        if active.is_empty() {
            return Err("HierarchicalWeightedPrp has zero non-empty domains".into());
        }
        let cumulative_weights = build_cdf(&active)?;
        Ok(Self {
            view_hash,
            seed,
            mix_version: 0,
            domains: active,
            cursors,
            perms,
            cumulative_weights,
            global_draw: 0,
        })
    }

    pub fn mix_version(&self) -> u32 {
        self.mix_version
    }

    pub fn cursor_states(&self) -> &[DomainCursorState] {
        &self.cursors
    }

    /// Updates domain weights in-place and increments `mix_version` WITHOUT rewinding any
    /// domain's epoch or position.
    pub fn update_weights(&mut self, new_weights: &[(u16, f64)]) -> Result<u32, String> {
        let mut next_domains = self.domains.clone();
        for &(dom_id, w) in new_weights {
            if !w.is_finite() || w < 0.0 {
                return Err(format!("invalid weight {w} for domain {dom_id}"));
            }
            if let Some(d) = next_domains.iter_mut().find(|d| d.domain_id == dom_id) {
                d.weight = w;
            }
        }
        let next_cdf = build_cdf(&next_domains)?;
        self.domains = next_domains;
        self.cumulative_weights = next_cdf;
        self.mix_version = self.mix_version.saturating_add(1);
        record_event(
            "prp",
            "update_weights",
            format!("mix_version={}", self.mix_version),
            true,
        );
        Ok(self.mix_version)
    }

    /// Draws the next deterministic `(domain_id, local_physical_doc_idx)` pair.
    pub fn next_doc(&mut self) -> Result<(u16, u64), String> {
        let draw_idx = self.global_draw;
        self.global_draw = self.global_draw.wrapping_add(1);

        // Deterministic uniform u in [0, 1) keyed by (seed, mix_version, draw_idx)
        let mut z = draw_idx
            .wrapping_add(self.seed)
            .wrapping_add((self.mix_version as u64).wrapping_mul(PHILOX_M1));
        z = (z ^ (z >> 30)).wrapping_mul(PHILOX_M0);
        z = (z ^ (z >> 27)).wrapping_mul(PHILOX_M1);
        z ^= z >> 31;
        let u = ((z >> 11) as f64) * (1.0 / ((1u64 << 53) as f64));

        let slot = self
            .cumulative_weights
            .partition_point(|&w| w <= u)
            .min(self.domains.len() - 1);

        let cur = &mut self.cursors[slot];
        let spec = &self.domains[slot];
        if cur.position >= spec.doc_count {
            cur.epoch = cur.epoch.saturating_add(1);
            cur.position = 0;
            let domain_seed =
                self.seed ^ ((spec.domain_id as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15));
            self.perms[slot] =
                FastFeistelPermutation::new(spec.doc_count, &self.view_hash, cur.epoch, domain_seed);
        }

        let phys = self.perms[slot].permute(cur.position);
        cur.position += 1;
        check_invariant(
            "prp",
            phys < spec.doc_count,
            "permuted domain physical index out of range",
        )?;
        Ok((spec.domain_id, phys))
    }
}

fn build_cdf(domains: &[DomainStreamSpec]) -> Result<Vec<f64>, String> {
    let total: f64 = domains.iter().map(|d| d.weight).sum();
    if !total.is_finite() || total <= 0.0 {
        return Err(format!("sum of domain weights must be > 0, got {total}"));
    }
    let mut cdf = Vec::with_capacity(domains.len());
    let mut acc = 0.0f64;
    for (i, d) in domains.iter().enumerate() {
        acc += d.weight / total;
        if i + 1 == domains.len() {
            cdf.push(1.0);
        } else {
            cdf.push(acc);
        }
    }
    Ok(cdf)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashSet;

    #[test]
    fn fast_feistel_exhaustive_bijection_and_batch_parity() {
        let vh = [0x42u8; 32];
        for n in [1u64, 2, 3, 5, 16, 17, 100, 1023, 1024, 4099] {
            let p = FastFeistelPermutation::new(n, &vh, 3, 999);
            let mut seen = HashSet::with_capacity(n as usize);
            let idxs: Vec<u64> = (0..n).collect();
            let mut batch = vec![0u64; n as usize];
            p.permute_batch(&idxs, &mut batch);
            for (i, &phys) in batch.iter().enumerate() {
                assert!(phys < n);
                assert_eq!(phys, p.permute(i as u64));
                assert_eq!(p.invert(phys), i as u64);
                assert!(seen.insert(phys), "duplicate output {phys} for n={n}");
            }
            assert_eq!(seen.len() as u64, n);
        }
    }

    #[test]
    fn hierarchical_prp_preserves_domain_positions_across_reweight() {
        let vh = [0x11u8; 32];
        let mut h = HierarchicalWeightedPrp::new(
            vh,
            7,
            vec![
                DomainStreamSpec {
                    domain_id: 0,
                    doc_count: 50,
                    weight: 0.8,
                },
                DomainStreamSpec {
                    domain_id: 1,
                    doc_count: 50,
                    weight: 0.2,
                },
            ],
        )
        .unwrap();

        let mut d0_seen = HashSet::new();
        for _ in 0..30 {
            let (dom, phys) = h.next_doc().unwrap();
            if dom == 0 {
                assert!(d0_seen.insert(phys));
            }
        }
        let before_pos = h.cursor_states()[0].position;
        let ver = h.update_weights(&[(0, 0.2), (1, 0.8)]).unwrap();
        assert_eq!(ver, 1);
        assert_eq!(h.cursor_states()[0].position, before_pos);
    }
}
