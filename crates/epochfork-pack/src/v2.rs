//! High-performance Packing v2 engine:
//! - `SegmentTreeBfdPacker`: $O(N \log B)$ max-segment-tree accelerated Best-Fit Decreasing
//!   bin packer + Thue-Morse FLOP-balanced bin ordering.
//! - `ContextParallelScheme` + `slice_for_context_parallel`: exact balanced causal Ring-Attention
//!   sharding (`ZigZag` and `Striped`).
//! - `MetadataFirstPacker`: metadata-only global window packing followed by rank filtering BEFORE
//!   fetching any document tokens (eliminating `world_size`× read amplification), with SFT
//!   per-token loss-mask bitmaps and `shift_labels` support.
//! - `PersistentBatchRing`: 3-slot bounded reusable buffer ring for zero-allocation steady-state packing.

use crate::{PackError, IGNORE_INDEX};
use blake3::Hasher;
use crossbeam_channel::{bounded, Receiver, Sender};
use epochfork_core::debug::{
    check_failpoint, check_invariant, debug_config, record_event, InvariantMode,
};
use epochfork_core::FeistelPermutation;
use epochfork_store::OpenedView;
use serde::{Deserialize, Serialize};
use std::cmp::Reverse;
use std::collections::{BTreeSet, HashMap};
use std::ops::{Deref, DerefMut};
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};

/// Default number of pre-allocated reusable batch slots in `PersistentBatchRing`.
pub const DEFAULT_RING_SLOTS: usize = 3;

/// Iterative max-segment-tree over bin remaining capacities `[0..cap)`.
/// Supports `O(1)` root max query, `O(log B)` point update, and `O(log B)` leftmost-fit query.
struct MaxSegTree {
    size: usize,
    tree: Vec<u32>,
}

impl MaxSegTree {
    fn new(max_bins: usize) -> Self {
        let size = max_bins.max(1).next_power_of_two();
        Self {
            size,
            tree: vec![0u32; size * 2],
        }
    }

    #[inline]
    fn max_all(&self) -> u32 {
        self.tree[1]
    }

    #[inline]
    fn update(&mut self, bin_idx: usize, rem_cap: u32) {
        let mut pos = self.size + bin_idx;
        self.tree[pos] = rem_cap;
        pos >>= 1;
        while pos >= 1 {
            self.tree[pos] = self.tree[pos << 1].max(self.tree[(pos << 1) | 1]);
            pos >>= 1;
        }
    }

    /// Finds the leftmost bin index with `rem_cap >= needed`, or `None` if no bin fits.
    fn find_first_at_least(&self, needed: u32) -> Option<usize> {
        if self.tree[1] < needed {
            return None;
        }
        let mut idx = 1usize;
        while idx < self.size {
            let left = idx << 1;
            if self.tree[left] >= needed {
                idx = left;
            } else {
                idx = left | 1;
            }
        }
        Some(idx - self.size)
    }
}

/// $O(N \log B)$ max-segment-tree Best-Fit Decreasing sequence bin packer and FLOP-balanced
/// bin orderer.
#[derive(Debug, Default, Clone, Copy)]
pub struct SegmentTreeBfdPacker;

impl SegmentTreeBfdPacker {
    /// Packs `doc_lens` into bins of capacity `seq_len` using exact Best-Fit Decreasing in
    /// $O(N \log B)$ time.
    ///
    /// Uses a `MaxSegTree` for `O(1)` root-maximum early rejection (avoiding ordered-set lookups
    /// whenever no open bin can fit the next item) paired with an ordered `(rem_cap, bin_id)`
    /// index for `O(log B)` tightest-fit selection.
    ///
    /// Returns `(bin_ids, num_bins)` where `bin_ids[i]` is the assigned bin index for `doc_lens[i]`.
    pub fn pack(doc_lens: &[u32], seq_len: u32) -> (Vec<u32>, usize) {
        let n = doc_lens.len();
        if n == 0 {
            return (Vec::new(), 0);
        }

        // Sort indices descending by doc_len (tie-break by original index ascending for determinism).
        let mut order: Vec<usize> = (0..n).collect();
        order.sort_unstable_by_key(|&i| (Reverse(doc_lens[i]), i));

        let mut bin_ids = vec![0u32; n];
        let mut seg = MaxSegTree::new(n);
        let mut by_rem: BTreeSet<(u32, u32)> = BTreeSet::new();
        let mut num_bins: usize = 0;

        for idx in order {
            let len = doc_lens[idx];
            if len > seq_len {
                // Defensive non-panicking placement for oversized items: dedicated saturated bin.
                let b = num_bins as u32;
                num_bins += 1;
                bin_ids[idx] = b;
                continue;
            }

            if len == 0 {
                // Zero-length items fit into the tightest open bin (or open bin 0 if none exist).
                if num_bins == 0 {
                    let b = 0u32;
                    num_bins = 1;
                    seg.update(0, seq_len);
                    by_rem.insert((seq_len, b));
                    bin_ids[idx] = b;
                } else if let Some(&(_rem, b)) = by_rem.iter().next() {
                    bin_ids[idx] = b;
                } else {
                    bin_ids[idx] = 0;
                }
                continue;
            }

            // O(1) max-segment-tree early rejection when no open bin has capacity >= len.
            if num_bins > 0 && seg.max_all() >= len {
                if let Some(&(best_rem, best_bin)) = by_rem.range((len, 0)..).next() {
                    by_rem.remove(&(best_rem, best_bin));
                    let new_rem = best_rem - len;
                    seg.update(best_bin as usize, new_rem);
                    if new_rem > 0 {
                        by_rem.insert((new_rem, best_bin));
                    }
                    bin_ids[idx] = best_bin;
                    continue;
                }
            }

            // Open a new bin.
            let b = num_bins as u32;
            let rem = seq_len - len;
            seg.update(num_bins, rem);
            if rem > 0 {
                by_rem.insert((rem, b));
            }
            num_bins += 1;
            bin_ids[idx] = b;
        }

        (bin_ids, num_bins)
    }

    /// Pure max-segment-tree First-Fit Decreasing bin packer in $O(N \log B)$ time.
    pub fn pack_ffd_segtree(doc_lens: &[u32], seq_len: u32) -> (Vec<u32>, usize) {
        let n = doc_lens.len();
        if n == 0 {
            return (Vec::new(), 0);
        }

        let mut order: Vec<usize> = (0..n).collect();
        order.sort_unstable_by_key(|&i| (Reverse(doc_lens[i]), i));

        let mut bin_ids = vec![0u32; n];
        let mut seg = MaxSegTree::new(n);
        let mut bin_rem = Vec::with_capacity(n.min(256));

        for idx in order {
            let len = doc_lens[idx];
            if len > seq_len {
                let b = bin_rem.len();
                bin_rem.push(0u32);
                bin_ids[idx] = b as u32;
                continue;
            }
            if len == 0 {
                if bin_rem.is_empty() {
                    bin_rem.push(seq_len);
                    seg.update(0, seq_len);
                }
                bin_ids[idx] = 0;
                continue;
            }
            if let Some(b) = seg.find_first_at_least(len) {
                let new_rem = bin_rem[b] - len;
                bin_rem[b] = new_rem;
                seg.update(b, new_rem);
                bin_ids[idx] = b as u32;
            } else {
                let b = bin_rem.len();
                let rem = seq_len - len;
                bin_rem.push(rem);
                seg.update(b, rem);
                bin_ids[idx] = b as u32;
            }
        }

        (bin_ids, bin_rem.len())
    }

    /// Produces a deterministic permutation of `0..bin_token_counts.len()` that balances
    /// attention FLOPs across consecutive microbatches and DDP/FSDP ranks using Thue-Morse
    /// heavy-light pairing.
    pub fn flop_balanced_bin_order(bin_token_counts: &[u32]) -> Vec<usize> {
        let n = bin_token_counts.len();
        if n <= 1 {
            return (0..n).collect();
        }

        let mut sorted: Vec<usize> = (0..n).collect();
        sorted.sort_unstable_by_key(|&i| (Reverse(bin_token_counts[i]), i));

        let mut out = Vec::with_capacity(n);
        let pairs = n / 2;
        for k in 0..pairs {
            let heavy = sorted[k];
            let light = sorted[n - 1 - k];
            if k.count_ones() % 2 == 0 {
                out.push(heavy);
                out.push(light);
            } else {
                out.push(light);
                out.push(heavy);
            }
        }
        if n % 2 == 1 {
            out.push(sorted[pairs]);
        }
        out
    }
}

/// Context-Parallel sequence sharding scheme for Ring-Attention / Striped Attention.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum ContextParallelScheme {
    None,
    /// Zig-Zag Ring-Attention: splits the sequence into `2 * cp_world_size` chunks and assigns
    /// chunks `(cp_rank, 2 * cp_world_size - 1 - cp_rank)` to `cp_rank`, yielding mathematically
    /// identical causal attention FLOPs on every rank.
    ZigZag {
        cp_rank: usize,
        cp_world_size: usize,
    },
    /// Striped Attention: assigns every `cp_world_size`-th token (`idx % cp_world_size == cp_rank`).
    Striped {
        cp_rank: usize,
        cp_world_size: usize,
    },
}

impl Default for ContextParallelScheme {
    fn default() -> Self {
        Self::None
    }
}

impl ContextParallelScheme {
    pub fn cp_world_size(&self) -> usize {
        match *self {
            Self::None => 1,
            Self::ZigZag { cp_world_size, .. } | Self::Striped { cp_world_size, .. } => {
                cp_world_size
            }
        }
    }

    pub fn validate(&self, seq_len: usize) -> Result<(), PackError> {
        match *self {
            Self::None => Ok(()),
            Self::ZigZag {
                cp_rank,
                cp_world_size,
            } => {
                if cp_world_size == 0 {
                    return Err(PackError::InvalidConfig(
                        "ZigZag cp_world_size must be > 0".into(),
                    ));
                }
                if cp_rank >= cp_world_size {
                    return Err(PackError::InvalidConfig(format!(
                        "ZigZag cp_rank ({cp_rank}) must be < cp_world_size ({cp_world_size})"
                    )));
                }
                let chunks = cp_world_size.checked_mul(2).ok_or_else(|| {
                    PackError::InvalidConfig("ZigZag 2 * cp_world_size overflow".into())
                })?;
                if seq_len % chunks != 0 {
                    return Err(PackError::InvalidConfig(format!(
                        "ZigZag requires seq_len ({seq_len}) divisible by 2 * cp_world_size ({chunks})"
                    )));
                }
                Ok(())
            }
            Self::Striped {
                cp_rank,
                cp_world_size,
            } => {
                if cp_world_size == 0 {
                    return Err(PackError::InvalidConfig(
                        "Striped cp_world_size must be > 0".into(),
                    ));
                }
                if cp_rank >= cp_world_size {
                    return Err(PackError::InvalidConfig(format!(
                        "Striped cp_rank ({cp_rank}) must be < cp_world_size ({cp_world_size})"
                    )));
                }
                if seq_len % cp_world_size != 0 {
                    return Err(PackError::InvalidConfig(format!(
                        "Striped requires seq_len ({seq_len}) divisible by cp_world_size ({cp_world_size})"
                    )));
                }
                Ok(())
            }
        }
    }

    /// Computes the local sequence length owned by this rank after sharding a `global_seq_len` row.
    pub fn local_seq_len(&self, global_seq_len: usize) -> usize {
        match *self {
            Self::None => global_seq_len,
            Self::ZigZag {
                cp_rank,
                cp_world_size,
            } => {
                if cp_world_size == 0 || cp_rank >= cp_world_size {
                    return 0;
                }
                let total_chunks = cp_world_size * 2;
                let (s0, e0) = balanced_chunk_range(global_seq_len, total_chunks, cp_rank);
                let (s1, e1) =
                    balanced_chunk_range(global_seq_len, total_chunks, total_chunks - 1 - cp_rank);
                (e0 - s0) + (e1 - s1)
            }
            Self::Striped {
                cp_rank,
                cp_world_size,
            } => {
                if cp_world_size == 0 || cp_rank >= cp_world_size || cp_rank >= global_seq_len {
                    return 0;
                }
                (global_seq_len - 1 - cp_rank) / cp_world_size + 1
            }
        }
    }
}

#[inline]
fn balanced_chunk_range(total_len: usize, total_chunks: usize, chunk_idx: usize) -> (usize, usize) {
    let start = (chunk_idx * total_len) / total_chunks;
    let end = ((chunk_idx + 1) * total_len) / total_chunks;
    (start, end)
}

/// Slices a single packed sequence `(tokens, labels, pos_ids)` according to `scheme`,
/// preserving exact causal attention FLOP balance for Ring-Attention (`ZigZag`) or
/// `Striped` Attention.
pub fn slice_for_context_parallel(
    tokens: &[i64],
    labels: &[i64],
    pos_ids: &[i64],
    scheme: ContextParallelScheme,
) -> (Vec<i64>, Vec<i64>, Vec<i64>) {
    let n = tokens.len().min(labels.len()).min(pos_ids.len());
    match scheme {
        ContextParallelScheme::None => (
            tokens[..n].to_vec(),
            labels[..n].to_vec(),
            pos_ids[..n].to_vec(),
        ),
        ContextParallelScheme::ZigZag {
            cp_rank,
            cp_world_size,
        } => {
            if cp_world_size == 0 || cp_rank >= cp_world_size || n == 0 {
                return (Vec::new(), Vec::new(), Vec::new());
            }
            let total_chunks = cp_world_size * 2;
            let (s0, e0) = balanced_chunk_range(n, total_chunks, cp_rank);
            let (s1, e1) = balanced_chunk_range(n, total_chunks, total_chunks - 1 - cp_rank);
            let out_len = (e0 - s0) + (e1 - s1);
            let mut out_t = Vec::with_capacity(out_len);
            let mut out_l = Vec::with_capacity(out_len);
            let mut out_p = Vec::with_capacity(out_len);

            out_t.extend_from_slice(&tokens[s0..e0]);
            out_t.extend_from_slice(&tokens[s1..e1]);
            out_l.extend_from_slice(&labels[s0..e0]);
            out_l.extend_from_slice(&labels[s1..e1]);
            out_p.extend_from_slice(&pos_ids[s0..e0]);
            out_p.extend_from_slice(&pos_ids[s1..e1]);
            (out_t, out_l, out_p)
        }
        ContextParallelScheme::Striped {
            cp_rank,
            cp_world_size,
        } => {
            if cp_world_size == 0 || cp_rank >= cp_world_size || n == 0 {
                return (Vec::new(), Vec::new(), Vec::new());
            }
            let out_len = scheme.local_seq_len(n);
            let mut out_t = Vec::with_capacity(out_len);
            let mut out_l = Vec::with_capacity(out_len);
            let mut out_p = Vec::with_capacity(out_len);
            let mut idx = cp_rank;
            while idx < n {
                out_t.push(tokens[idx]);
                out_l.push(labels[idx]);
                out_p.push(pos_ids[idx]);
                idx += cp_world_size;
            }
            (out_t, out_l, out_p)
        }
    }
}

/// Applies the identical `ContextParallelScheme` index mapping to a per-token byte mask.
pub fn slice_mask_for_context_parallel(mask: &[u8], scheme: ContextParallelScheme) -> Vec<u8> {
    let n = mask.len();
    match scheme {
        ContextParallelScheme::None => mask.to_vec(),
        ContextParallelScheme::ZigZag {
            cp_rank,
            cp_world_size,
        } => {
            if cp_world_size == 0 || cp_rank >= cp_world_size || n == 0 {
                return Vec::new();
            }
            let total_chunks = cp_world_size * 2;
            let (s0, e0) = balanced_chunk_range(n, total_chunks, cp_rank);
            let (s1, e1) = balanced_chunk_range(n, total_chunks, total_chunks - 1 - cp_rank);
            let mut out = Vec::with_capacity((e0 - s0) + (e1 - s1));
            out.extend_from_slice(&mask[s0..e0]);
            out.extend_from_slice(&mask[s1..e1]);
            out
        }
        ContextParallelScheme::Striped {
            cp_rank,
            cp_world_size,
        } => {
            if cp_world_size == 0 || cp_rank >= cp_world_size || n == 0 {
                return Vec::new();
            }
            let mut out = Vec::with_capacity(scheme.local_seq_len(n));
            let mut idx = cp_rank;
            while idx < n {
                out.push(mask[idx]);
                idx += cp_world_size;
            }
            out
        }
    }
}

/// Configuration for the Packing v2 engine.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PackV2Config {
    pub seq_len: usize,
    pub batch_size: usize,
    pub rank: usize,
    pub world_size: usize,
    pub cp_scheme: ContextParallelScheme,
    pub shift_labels: bool,
    pub apply_sft_mask: bool,
    pub ring_slots: usize,
    pub pad_token_id: i64,
}

impl Default for PackV2Config {
    fn default() -> Self {
        Self {
            seq_len: 2048,
            batch_size: 4,
            rank: 0,
            world_size: 1,
            cp_scheme: ContextParallelScheme::None,
            shift_labels: true,
            apply_sft_mask: false,
            ring_slots: DEFAULT_RING_SLOTS,
            pad_token_id: 0,
        }
    }
}

impl PackV2Config {
    pub fn validate(&self) -> Result<(), PackError> {
        if self.seq_len == 0 {
            return Err(PackError::InvalidConfig("seq_len must be > 0".into()));
        }
        if self.seq_len > u32::MAX as usize {
            return Err(PackError::InvalidConfig(format!(
                "seq_len ({}) exceeds u32::MAX",
                self.seq_len
            )));
        }
        if self.batch_size == 0 {
            return Err(PackError::InvalidConfig("batch_size must be > 0".into()));
        }
        if self.world_size == 0 {
            return Err(PackError::InvalidConfig("world_size must be > 0".into()));
        }
        if self.rank >= self.world_size {
            return Err(PackError::InvalidConfig(format!(
                "rank ({}) must be < world_size ({})",
                self.rank, self.world_size
            )));
        }
        if self.ring_slots == 0 {
            return Err(PackError::InvalidConfig("ring_slots must be > 0".into()));
        }
        self.cp_scheme.validate(self.seq_len)?;
        let total_tokens = self
            .batch_size
            .checked_mul(self.seq_len)
            .ok_or_else(|| PackError::InvalidConfig("batch_size * seq_len overflow".into()))?;
        if total_tokens > i32::MAX as usize {
            return Err(PackError::InvalidConfig(format!(
                "batch_size * seq_len ({total_tokens}) exceeds i32::MAX for cu_seqlens"
            )));
        }
        Ok(())
    }

    /// Returns the per-row local sequence length after applying `cp_scheme`.
    pub fn local_seq_len(&self) -> usize {
        self.cp_scheme.local_seq_len(self.seq_len)
    }
}

/// A single packed v2 training batch with SFT loss mask, FlashAttention varlen `cu_seqlens`,
/// document lineage IDs, and deterministic BLAKE3 fingerprint.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PackedV2Batch {
    pub batch_size: usize,
    pub seq_len: usize,
    pub input_ids: Vec<i64>,
    pub labels: Vec<i64>,
    pub position_ids: Vec<i64>,
    pub loss_mask: Vec<u8>,
    pub cu_seqlens: Vec<i32>,
    pub real_max_seqlen: u32,
    pub doc_ids: Vec<u64>,
    pub batch_blake3: [u8; 32],
}

impl PackedV2Batch {
    /// Pre-allocates an empty `PackedV2Batch` with exact backing capacity for `batch_size * seq_len`.
    pub fn with_capacity(batch_size: usize, seq_len: usize) -> Self {
        let cap = batch_size.saturating_mul(seq_len);
        Self {
            batch_size: 0,
            seq_len,
            input_ids: Vec::with_capacity(cap),
            labels: Vec::with_capacity(cap),
            position_ids: Vec::with_capacity(cap),
            loss_mask: Vec::with_capacity(cap),
            cu_seqlens: Vec::with_capacity(batch_size.saturating_mul(8).saturating_add(1)),
            real_max_seqlen: 0,
            doc_ids: Vec::with_capacity(batch_size.saturating_mul(4)),
            batch_blake3: [0u8; 32],
        }
    }

    /// Resets logical lengths to zero while preserving heap allocations for steady-state reuse.
    pub fn clear_for_reuse(&mut self) {
        self.batch_size = 0;
        self.input_ids.clear();
        self.labels.clear();
        self.position_ids.clear();
        self.loss_mask.clear();
        self.cu_seqlens.clear();
        self.real_max_seqlen = 0;
        self.doc_ids.clear();
        self.batch_blake3 = [0u8; 32];
    }

    /// Computes the deterministic domain-separated BLAKE3 digest of this batch.
    pub fn compute_blake3(&self) -> [u8; 32] {
        let mut h = Hasher::new();
        h.update(b"epochfork.pack.v2.batch");
        h.update(&(self.batch_size as u64).to_le_bytes());
        h.update(&(self.seq_len as u64).to_le_bytes());
        h.update(&(self.input_ids.len() as u64).to_le_bytes());
        for &v in &self.input_ids {
            h.update(&v.to_le_bytes());
        }
        for &v in &self.labels {
            h.update(&v.to_le_bytes());
        }
        for &v in &self.position_ids {
            h.update(&v.to_le_bytes());
        }
        h.update(&self.loss_mask);
        h.update(&(self.cu_seqlens.len() as u64).to_le_bytes());
        for &v in &self.cu_seqlens {
            h.update(&v.to_le_bytes());
        }
        h.update(&(self.doc_ids.len() as u64).to_le_bytes());
        for &id in &self.doc_ids {
            h.update(&id.to_le_bytes());
        }
        *h.finalize().as_bytes()
    }
}

/// Bounded reusable buffer ring (default 3 slots) for zero-allocation steady-state packing.
pub struct PersistentBatchRing {
    slots: usize,
    batch_size: usize,
    seq_len: usize,
    free_tx: Sender<PackedV2Batch>,
    free_rx: Receiver<PackedV2Batch>,
    acquire_count: AtomicU64,
    recycle_count: AtomicU64,
}

/// RAII lease to a `PackedV2Batch` slot owned by `PersistentBatchRing`.
/// Dropping the lease clears logical lengths (preserving `Vec` capacities) and returns the slot
/// to the ring with zero heap deallocation.
pub struct RingBatchLease<'a> {
    ring: &'a PersistentBatchRing,
    slot: Option<PackedV2Batch>,
}

impl Deref for RingBatchLease<'_> {
    type Target = PackedV2Batch;

    fn deref(&self) -> &Self::Target {
        self.slot.as_ref().expect("ring lease slot already taken")
    }
}

impl DerefMut for RingBatchLease<'_> {
    fn deref_mut(&mut self) -> &mut Self::Target {
        self.slot.as_mut().expect("ring lease slot already taken")
    }
}

impl RingBatchLease<'_> {
    /// Detaches the filled `PackedV2Batch` from the lease and replenishes the ring with a
    /// pre-sized replacement slot so the ring stays full.
    pub fn into_owned(mut self) -> PackedV2Batch {
        let batch = self.slot.take().expect("ring lease slot already taken");
        let fresh = PackedV2Batch::with_capacity(self.ring.batch_size, self.ring.seq_len);
        let _ = self.ring.free_tx.try_send(fresh);
        batch
    }
}

impl Drop for RingBatchLease<'_> {
    fn drop(&mut self) {
        if let Some(mut batch) = self.slot.take() {
            batch.clear_for_reuse();
            if self.ring.free_tx.try_send(batch).is_ok() {
                self.ring.recycle_count.fetch_add(1, Ordering::Relaxed);
            }
        }
    }
}

impl PersistentBatchRing {
    /// Creates a bounded reusable buffer ring with `slots` pre-allocated `PackedV2Batch` slots.
    pub fn new(slots: usize, batch_size: usize, seq_len: usize) -> Result<Self, PackError> {
        if slots == 0 {
            return Err(PackError::InvalidConfig(
                "PersistentBatchRing slots must be > 0".into(),
            ));
        }
        let (free_tx, free_rx) = bounded(slots);
        for _ in 0..slots {
            let buf = PackedV2Batch::with_capacity(batch_size, seq_len);
            free_tx
                .send(buf)
                .map_err(|_| PackError::WorkerStopped)?;
        }
        Ok(Self {
            slots,
            batch_size,
            seq_len,
            free_tx,
            free_rx,
            acquire_count: AtomicU64::new(0),
            recycle_count: AtomicU64::new(0),
        })
    }

    pub fn slots(&self) -> usize {
        self.slots
    }

    pub fn available(&self) -> usize {
        self.free_rx.len()
    }

    pub fn acquire_count(&self) -> u64 {
        self.acquire_count.load(Ordering::Relaxed)
    }

    pub fn recycle_count(&self) -> u64 {
        self.recycle_count.load(Ordering::Relaxed)
    }

    /// Non-blocking slot acquisition. Checks failpoint `"pack_v2.ring.acquire"`.
    pub fn try_acquire(&self) -> Result<Option<RingBatchLease<'_>>, PackError> {
        check_failpoint("pack_v2.ring.acquire")
            .map_err(|msg| PackError::Io(std::io::Error::new(std::io::ErrorKind::Other, msg)))?;
        match self.free_rx.try_recv() {
            Ok(mut batch) => {
                batch.clear_for_reuse();
                self.acquire_count.fetch_add(1, Ordering::Relaxed);
                Ok(Some(RingBatchLease {
                    ring: self,
                    slot: Some(batch),
                }))
            }
            Err(crossbeam_channel::TryRecvError::Empty) => Ok(None),
            Err(crossbeam_channel::TryRecvError::Disconnected) => Err(PackError::WorkerStopped),
        }
    }

    /// Blocking slot acquisition. Checks failpoint `"pack_v2.ring.acquire"`.
    pub fn acquire(&self) -> Result<RingBatchLease<'_>, PackError> {
        check_failpoint("pack_v2.ring.acquire")
            .map_err(|msg| PackError::Io(std::io::Error::new(std::io::ErrorKind::Other, msg)))?;
        let mut batch = self.free_rx.recv().map_err(|_| PackError::WorkerStopped)?;
        batch.clear_for_reuse();
        self.acquire_count.fetch_add(1, Ordering::Relaxed);
        Ok(RingBatchLease {
            ring: self,
            slot: Some(batch),
        })
    }

    /// Manually recycles a previously detached `PackedV2Batch` back into the ring if space exists.
    pub fn release(&self, mut batch: PackedV2Batch) {
        batch.clear_for_reuse();
        if self.free_tx.try_send(batch).is_ok() {
            self.recycle_count.fetch_add(1, Ordering::Relaxed);
        }
    }
}

/// Token + optional SFT loss-mask payload fetched for a single document.
#[derive(Debug, Clone)]
pub struct DocPayload {
    pub doc_id: u64,
    pub tokens: Vec<u32>,
    /// Optional packed LSB-first per-token SFT loss mask (`bit (pos & 7)` of byte `pos >> 3`).
    pub loss_mask_bits: Option<Vec<u8>>,
}

/// Pluggable metadata-first document source separating O(1) metadata length queries from
/// on-demand token payload fetches.
pub trait PackV2DocSource {
    fn active_doc_count(&self) -> u64;
    fn doc_len(&self, dense_idx: u64) -> Result<u32, PackError>;
    fn fetch_doc(&self, dense_idx: u64) -> Result<DocPayload, PackError>;
}

impl PackV2DocSource for OpenedView {
    fn active_doc_count(&self) -> u64 {
        OpenedView::active_doc_count(self)
    }

    fn doc_len(&self, dense_idx: u64) -> Result<u32, PackError> {
        Ok(OpenedView::doc_len(self, dense_idx)?)
    }

    fn fetch_doc(&self, dense_idx: u64) -> Result<DocPayload, PackError> {
        let (doc_id, tokens, _meta) = OpenedView::read_doc(self, dense_idx)?;
        Ok(DocPayload {
            doc_id,
            tokens,
            loss_mask_bits: None,
        })
    }
}

/// Deterministic in-memory `PackV2DocSource` mock with atomic read counters for proving
/// zero-GPU / zero-disk rank-filtered read-amplification elimination.
#[derive(Debug)]
pub struct InMemoryDocSource {
    docs: Vec<DocPayload>,
    doc_len_calls: AtomicUsize,
    fetch_calls: AtomicUsize,
}

impl InMemoryDocSource {
    pub fn new(docs: Vec<DocPayload>) -> Self {
        Self {
            docs,
            doc_len_calls: AtomicUsize::new(0),
            fetch_calls: AtomicUsize::new(0),
        }
    }

    pub fn doc_len_calls(&self) -> usize {
        self.doc_len_calls.load(Ordering::Relaxed)
    }

    pub fn fetch_calls(&self) -> usize {
        self.fetch_calls.load(Ordering::Relaxed)
    }

    pub fn reset_counters(&self) {
        self.doc_len_calls.store(0, Ordering::Relaxed);
        self.fetch_calls.store(0, Ordering::Relaxed);
    }
}

impl PackV2DocSource for InMemoryDocSource {
    fn active_doc_count(&self) -> u64 {
        self.docs.len() as u64
    }

    fn doc_len(&self, dense_idx: u64) -> Result<u32, PackError> {
        self.doc_len_calls.fetch_add(1, Ordering::Relaxed);
        let idx = usize::try_from(dense_idx)
            .map_err(|_| PackError::InvalidConfig(format!("dense_idx {dense_idx} out of range")))?;
        let doc = self
            .docs
            .get(idx)
            .ok_or_else(|| PackError::InvalidConfig(format!("dense_idx {dense_idx} out of range")))?;
        u32::try_from(doc.tokens.len())
            .map_err(|_| PackError::InvalidConfig("doc token len overflows u32".into()))
    }

    fn fetch_doc(&self, dense_idx: u64) -> Result<DocPayload, PackError> {
        self.fetch_calls.fetch_add(1, Ordering::Relaxed);
        let idx = usize::try_from(dense_idx)
            .map_err(|_| PackError::InvalidConfig(format!("dense_idx {dense_idx} out of range")))?;
        self.docs
            .get(idx)
            .cloned()
            .ok_or_else(|| PackError::InvalidConfig(format!("dense_idx {dense_idx} out of range")))
    }
}

#[inline]
fn sft_bit_is_set(bits: &[u8], token_idx: usize) -> bool {
    let byte = bits.get(token_idx >> 3).copied().unwrap_or(0);
    ((byte >> (token_idx & 7)) & 1) != 0
}

#[derive(Debug, Clone, Copy)]
struct PlannedSlice {
    dense_idx: u64,
    start: usize,
    len: usize,
    has_next_tok: bool,
}

/// Metadata-first rank-filtered sequence packer.
///
/// Packs the entire deterministic window using O(1) metadata lengths ONLY, reorders bins for
/// balanced FLOPs, filters down to ONLY `cfg.rank`'s assigned bins, and ONLY THEN fetches token
/// payloads for the documents appearing in this rank's bins — cutting disk/network read
/// amplification by `cfg.world_size`×.
#[derive(Debug, Default, Clone, Copy)]
pub struct MetadataFirstPacker;

impl MetadataFirstPacker {
    /// Convenience entry point driving `window_dense_indices` directly from a `FeistelPermutation`
    /// over `[win_start, win_end)`.
    pub fn pack_feistel_window_rank_filtered<S: PackV2DocSource>(
        source: &S,
        perm: &FeistelPermutation,
        win_start: u64,
        win_end: u64,
        cfg: &PackV2Config,
        ring: Option<&PersistentBatchRing>,
        drop_last: bool,
    ) -> Result<Vec<PackedV2Batch>, PackError> {
        let clamped_end = win_end.min(source.active_doc_count());
        let cap = clamped_end.saturating_sub(win_start) as usize;
        let mut indices = Vec::with_capacity(cap);
        for pos in win_start..clamped_end {
            indices.push(perm.permute(pos));
        }
        Self::pack_window_rank_filtered(source, &indices, cfg, ring, drop_last)
    }

    /// Packs a deterministic window of `window_dense_indices` metadata-first, filters to
    /// `cfg.rank`'s bins BEFORE fetching tokens, and materializes `PackedV2Batch` outputs
    /// supporting SFT loss-mask bitmaps, `shift_labels`, `ContextParallelScheme`, and optional
    /// `PersistentBatchRing` buffer reuse.
    pub fn pack_window_rank_filtered<S: PackV2DocSource>(
        source: &S,
        window_dense_indices: &[u64],
        cfg: &PackV2Config,
        ring: Option<&PersistentBatchRing>,
        drop_last: bool,
    ) -> Result<Vec<PackedV2Batch>, PackError> {
        cfg.validate()?;

        // Phase 1: Metadata-only slice planning (ZERO token block reads!).
        let mut planned: Vec<PlannedSlice> = Vec::with_capacity(window_dense_indices.len());
        for &dense_idx in window_dense_indices {
            let doc_len = source.doc_len(dense_idx)? as usize;
            if doc_len == 0 {
                continue;
            }
            if doc_len <= cfg.seq_len {
                planned.push(PlannedSlice {
                    dense_idx,
                    start: 0,
                    len: doc_len,
                    has_next_tok: false,
                });
            } else {
                let mut start = 0usize;
                while start < doc_len {
                    let end = (start + cfg.seq_len).min(doc_len);
                    let has_next_tok = end < doc_len;
                    // Skip unsupervised 1-token trailing chunk at document end when shift_labels=true.
                    if end - start == 1 && !has_next_tok && cfg.shift_labels {
                        break;
                    }
                    planned.push(PlannedSlice {
                        dense_idx,
                        start,
                        len: end - start,
                        has_next_tok,
                    });
                    start = end;
                }
            }
        }

        if planned.is_empty() {
            return Ok(Vec::new());
        }

        // Phase 2: Global O(N log B) BFD bin packing on lengths only + FLOP-balanced ordering.
        let lens: Vec<u32> = planned.iter().map(|s| s.len as u32).collect();
        let (bin_ids, n_bins) = SegmentTreeBfdPacker::pack(&lens, cfg.seq_len as u32);

        let mut bins: Vec<Vec<PlannedSlice>> = vec![Vec::new(); n_bins];
        let mut bin_token_counts: Vec<u32> = vec![0u32; n_bins];
        for (slice_idx, &b) in bin_ids.iter().enumerate() {
            let b_usize = b as usize;
            bins[b_usize].push(planned[slice_idx]);
            bin_token_counts[b_usize] = bin_token_counts[b_usize].saturating_add(lens[slice_idx]);
        }

        if debug_config().invariant_mode != InvariantMode::Off {
            for (b_idx, &tok_sum) in bin_token_counts.iter().enumerate() {
                check_invariant(
                    "pack_v2",
                    tok_sum as usize <= cfg.seq_len,
                    &format!("bin {b_idx} token sum {tok_sum} exceeds seq_len {}", cfg.seq_len),
                )
                .map_err(PackError::InvalidConfig)?;
            }
        }

        let ordered_bin_indices = SegmentTreeBfdPacker::flop_balanced_bin_order(&bin_token_counts);

        // Phase 3: Rank filtering BEFORE fetching any tokens!
        // Assign full `batch_size`-sized microbatches round-robin across `world_size` ranks:
        // global step `s`, rank `r` owns `ordered_bin_indices[s*W*B + r*B .. s*W*B + (r+1)*B]`.
        let global_step_bins = cfg
            .world_size
            .checked_mul(cfg.batch_size)
            .ok_or_else(|| PackError::InvalidConfig("world_size * batch_size overflow".into()))?;
        let full_global_steps = ordered_bin_indices.len() / global_step_bins;
        let full_limit = full_global_steps * global_step_bins;

        let mut my_bins: Vec<usize> = Vec::new();
        for (ord_idx, &bin_idx) in ordered_bin_indices[..full_limit].iter().enumerate() {
            let owner_rank = (ord_idx / cfg.batch_size) % cfg.world_size;
            if owner_rank == cfg.rank {
                my_bins.push(bin_idx);
            }
        }
        if !drop_last {
            // Distribute any trailing `< world_size * batch_size` bins round-robin with zero overlap.
            for (tail_offset, &bin_idx) in ordered_bin_indices[full_limit..].iter().enumerate() {
                let owner_rank = tail_offset % cfg.world_size;
                if owner_rank == cfg.rank {
                    my_bins.push(bin_idx);
                }
            }
        }

        if my_bins.is_empty() {
            return Ok(Vec::new());
        }

        // Phase 4: Fetch ONLY documents referenced by THIS rank's selected bins (deduped in cache).
        let mut fetched_docs: HashMap<u64, DocPayload> = HashMap::new();
        for &bin_idx in &my_bins {
            for slice in &bins[bin_idx] {
                if !fetched_docs.contains_key(&slice.dense_idx) {
                    let payload = source.fetch_doc(slice.dense_idx)?;
                    fetched_docs.insert(slice.dense_idx, payload);
                }
                let needed = slice.start
                    + slice.len
                    + usize::from(cfg.shift_labels && slice.has_next_tok);
                let actual = fetched_docs[&slice.dense_idx].tokens.len();
                if actual < needed {
                    return Err(PackError::InvalidConfig(format!(
                        "fetched doc {} length {} smaller than planned end {}",
                        slice.dense_idx, actual, needed
                    )));
                }
            }
        }

        // Phase 5: Materialize PackedV2Batch chunks of size `<= cfg.batch_size`.
        let local_seq_len = cfg.local_seq_len();
        let mut out_batches: Vec<PackedV2Batch> = Vec::with_capacity(my_bins.len().div_ceil(cfg.batch_size));

        // Scratch row buffers reused across every bin in the window (zero per-bin heap churn).
        let mut row_input = vec![cfg.pad_token_id; cfg.seq_len];
        let mut row_labels = vec![IGNORE_INDEX; cfg.seq_len];
        let mut row_pos = vec![0i64; cfg.seq_len];
        let mut row_mask = vec![0u8; cfg.seq_len];

        for bin_chunk in my_bins.chunks(cfg.batch_size) {
            let mut batch = if let Some(r) = ring {
                let lease = r.acquire()?;
                lease.into_owned()
            } else {
                check_failpoint("pack_v2.ring.acquire").map_err(|msg| {
                    PackError::Io(std::io::Error::new(std::io::ErrorKind::Other, msg))
                })?;
                PackedV2Batch::with_capacity(bin_chunk.len(), local_seq_len)
            };

            batch.clear_for_reuse();
            batch.batch_size = bin_chunk.len();
            batch.seq_len = local_seq_len;
            batch.cu_seqlens.push(0);
            let mut cu_running: i32 = 0;

            for &bin_idx in bin_chunk {
                row_input.fill(cfg.pad_token_id);
                row_labels.fill(IGNORE_INDEX);
                row_pos.fill(0);
                row_mask.fill(0);

                let mut cursor = 0usize;
                for slice in &bins[bin_idx] {
                    let doc = &fetched_docs[&slice.dense_idx];
                    let dlen = slice.len;
                    for j in 0..dlen {
                        let doc_pos = slice.start + j;
                        row_input[cursor + j] = doc.tokens[doc_pos] as i64;
                        row_pos[cursor + j] = j as i64;

                        let target: Option<(u32, usize)> = if cfg.shift_labels {
                            if j + 1 < dlen {
                                Some((doc.tokens[doc_pos + 1], doc_pos + 1))
                            } else if slice.has_next_tok {
                                Some((doc.tokens[doc_pos + 1], doc_pos + 1))
                            } else {
                                None
                            }
                        } else {
                            Some((doc.tokens[doc_pos], doc_pos))
                        };

                        if let Some((target_tok, target_pos)) = target {
                            let supervised = if cfg.apply_sft_mask {
                                match &doc.loss_mask_bits {
                                    Some(bits) => sft_bit_is_set(bits, target_pos),
                                    None => true,
                                }
                            } else {
                                true
                            };
                            if supervised {
                                row_labels[cursor + j] = target_tok as i64;
                                row_mask[cursor + j] = 1;
                            } else {
                                row_labels[cursor + j] = IGNORE_INDEX;
                                row_mask[cursor + j] = 0;
                            }
                        } else {
                            row_labels[cursor + j] = IGNORE_INDEX;
                            row_mask[cursor + j] = 0;
                        }
                    }

                    batch.real_max_seqlen = batch.real_max_seqlen.max(dlen as u32);
                    batch.doc_ids.push(doc.doc_id);

                    if cfg.cp_scheme == ContextParallelScheme::None {
                        cu_running += dlen as i32;
                        batch.cu_seqlens.push(cu_running);
                    }
                    cursor += dlen;
                }

                if cfg.cp_scheme == ContextParallelScheme::None {
                    let pad = cfg.seq_len - cursor;
                    if pad > 0 {
                        cu_running += pad as i32;
                        batch.cu_seqlens.push(cu_running);
                    }
                    batch.input_ids.extend_from_slice(&row_input);
                    batch.labels.extend_from_slice(&row_labels);
                    batch.position_ids.extend_from_slice(&row_pos);
                    batch.loss_mask.extend_from_slice(&row_mask);
                } else {
                    let (cp_in, cp_lbl, cp_pos) =
                        slice_for_context_parallel(&row_input, &row_labels, &row_pos, cfg.cp_scheme);
                    let cp_mask = slice_mask_for_context_parallel(&row_mask, cfg.cp_scheme);
                    cu_running += cp_in.len() as i32;
                    batch.cu_seqlens.push(cu_running);
                    batch.input_ids.extend_from_slice(&cp_in);
                    batch.labels.extend_from_slice(&cp_lbl);
                    batch.position_ids.extend_from_slice(&cp_pos);
                    batch.loss_mask.extend_from_slice(&cp_mask);
                }
            }

            if debug_config().invariant_mode != InvariantMode::Off {
                let expected_elems = batch.batch_size * batch.seq_len;
                let ok = batch.input_ids.len() == expected_elems
                    && batch.labels.len() == expected_elems
                    && batch.position_ids.len() == expected_elems
                    && batch.loss_mask.len() == expected_elems
                    && *batch.cu_seqlens.last().unwrap_or(&-1) as usize == expected_elems;
                check_invariant(
                    "pack_v2",
                    ok,
                    "PackedV2Batch tensor length or cu_seqlens invariant violated",
                )
                .map_err(PackError::InvalidConfig)?;
            }

            batch.batch_blake3 = batch.compute_blake3();
            out_batches.push(batch);
        }

        record_event(
            "pack_v2",
            "pack_window_rank_filtered",
            format!(
                "rank={}/{} window_docs={} total_bins={} rank_bins={} fetched_docs={} batches={}",
                cfg.rank,
                cfg.world_size,
                window_dense_indices.len(),
                n_bins,
                my_bins.len(),
                fetched_docs.len(),
                out_batches.len()
            ),
            true,
        );

        Ok(out_batches)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use epochfork_core::debug::{clear_failpoint, register_failpoint, FailpointAction};
    use std::collections::HashSet;

    /// Textbook $O(N \cdot B)$ reference Best-Fit Decreasing implementation for differential checks.
    fn reference_bfd(doc_lens: &[u32], seq_len: u32) -> (Vec<u32>, usize) {
        let n = doc_lens.len();
        if n == 0 {
            return (Vec::new(), 0);
        }
        let mut order: Vec<usize> = (0..n).collect();
        order.sort_unstable_by_key(|&i| (Reverse(doc_lens[i]), i));
        let mut rem: Vec<u32> = Vec::new();
        let mut bins = vec![0u32; n];
        for idx in order {
            let len = doc_lens[idx];
            if len > seq_len {
                let b = rem.len();
                rem.push(0);
                bins[idx] = b as u32;
                continue;
            }
            let mut best: Option<(u32, usize)> = None;
            for (b, &r) in rem.iter().enumerate() {
                if r >= len && (len > 0 || r > 0) {
                    let better = match best {
                        None => true,
                        Some((br, _)) => r < br,
                    };
                    if better {
                        best = Some((r, b));
                    }
                }
            }
            if let Some((_, b)) = best {
                rem[b] -= len;
                bins[idx] = b as u32;
            } else {
                let b = rem.len();
                rem.push(seq_len - len);
                bins[idx] = b as u32;
            }
        }
        (bins, rem.len())
    }

    #[test]
    fn segtree_bfd_matches_reference_and_balances_flops() {
        let mut state: u64 = 0xDEAD_BEEF_CAFE_BABE;
        let mut next_u32 = || {
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (state >> 32) as u32
        };

        for (seq_len, n) in [(64u32, 200usize), (512, 600), (2048, 1200)] {
            let lens: Vec<u32> = (0..n).map(|_| 1 + (next_u32() % seq_len)).collect();
            let (got_bins, got_n) = SegmentTreeBfdPacker::pack(&lens, seq_len);
            let (ref_bins, ref_n) = reference_bfd(&lens, seq_len);
            assert_eq!(got_n, ref_n, "bin count mismatch for seq_len={seq_len}");
            assert_eq!(got_bins, ref_bins, "exact BFD assignment mismatch");

            // Verify every bin's sum <= seq_len.
            let mut sums = vec![0u32; got_n];
            for (&b, &l) in got_bins.iter().zip(&lens) {
                sums[b as usize] += l;
            }
            for &s in &sums {
                assert!(s <= seq_len);
            }

            // Also verify pure segtree FFD produces valid capacity-respecting bins.
            let (ffd_bins, ffd_n) = SegmentTreeBfdPacker::pack_ffd_segtree(&lens, seq_len);
            assert_eq!(ffd_bins.len(), n);
            let mut ffd_sums = vec![0u32; ffd_n];
            for (&b, &l) in ffd_bins.iter().zip(&lens) {
                ffd_sums[b as usize] += l;
            }
            assert!(ffd_sums.iter().all(|&s| s <= seq_len));
        }

        // Verify flop_balanced_bin_order is a valid permutation and balances pair sums.
        let counts: Vec<u32> = vec![1000, 900, 800, 700, 600, 500, 400, 300];
        let ord = SegmentTreeBfdPacker::flop_balanced_bin_order(&counts);
        assert_eq!(ord.len(), counts.len());
        let unique: HashSet<usize> = ord.iter().copied().collect();
        assert_eq!(unique.len(), counts.len());
        for pair in ord.chunks(2) {
            assert_eq!(counts[pair[0]] + counts[pair[1]], 1300);
        }
    }

    #[test]
    fn context_parallel_zigzag_and_striped_balance_and_reconstruction() {
        let seq_len = 64usize;
        let tokens: Vec<i64> = (1000..1000 + seq_len as i64).collect();
        let labels: Vec<i64> = (2000..2000 + seq_len as i64).collect();
        let pos_ids: Vec<i64> = (0..seq_len as i64).collect();
        let mask: Vec<u8> = (0..seq_len).map(|i| (i % 2) as u8).collect();

        for cp_world in [1usize, 2, 4, 8] {
            // 1. ZigZag: exact equal causal FLOP load on every rank + exact reconstruction.
            let mut zz_causal_loads = Vec::new();
            let mut zz_reconstructed = vec![(-1i64, -1i64, 255u8); seq_len];
            for r in 0..cp_world {
                let scheme = ContextParallelScheme::ZigZag {
                    cp_rank: r,
                    cp_world_size: cp_world,
                };
                let (t, l, p) = slice_for_context_parallel(&tokens, &labels, &pos_ids, scheme);
                let m = slice_mask_for_context_parallel(&mask, scheme);
                assert_eq!(t.len(), seq_len / cp_world);
                assert_eq!(l.len(), t.len());
                assert_eq!(p.len(), t.len());
                assert_eq!(m.len(), t.len());

                // Causal attention FLOPs for token at 0-based position `pos` is proportional to `pos + 1`.
                let load: i64 = p.iter().map(|&pos| pos + 1).sum();
                zz_causal_loads.push(load);

                for i in 0..t.len() {
                    let orig_pos = p[i] as usize;
                    assert_eq!(zz_reconstructed[orig_pos].0, -1, "duplicate token in ZigZag");
                    zz_reconstructed[orig_pos] = (t[i], l[i], m[i]);
                }
            }
            assert!(
                zz_causal_loads.windows(2).all(|w| w[0] == w[1]),
                "ZigZag causal FLOPs must be identical across all ranks: {zz_causal_loads:?}"
            );
            for i in 0..seq_len {
                assert_eq!(zz_reconstructed[i], (tokens[i], labels[i], mask[i]));
            }

            // 2. Striped: exact token count balance + exact reconstruction.
            let mut st_reconstructed = vec![(-1i64, -1i64, 255u8); seq_len];
            for r in 0..cp_world {
                let scheme = ContextParallelScheme::Striped {
                    cp_rank: r,
                    cp_world_size: cp_world,
                };
                let (t, l, p) = slice_for_context_parallel(&tokens, &labels, &pos_ids, scheme);
                let m = slice_mask_for_context_parallel(&mask, scheme);
                assert_eq!(t.len(), seq_len / cp_world);
                for i in 0..t.len() {
                    let orig_pos = p[i] as usize;
                    assert_eq!(st_reconstructed[orig_pos].0, -1, "duplicate token in Striped");
                    st_reconstructed[orig_pos] = (t[i], l[i], m[i]);
                }
            }
            for i in 0..seq_len {
                assert_eq!(st_reconstructed[i], (tokens[i], labels[i], mask[i]));
            }
        }
    }

    #[test]
    fn sft_loss_mask_bitmap_masks_prompt_tokens_to_ignore_index() {
        // 8-token doc: tokens 0..4 are prompt (mask bit = 0), tokens 4..8 are completion (mask bit = 1).
        // LSB-first byte: bits 4,5,6,7 set => 0b1111_0000 = 0xF0.
        let doc = DocPayload {
            doc_id: 42,
            tokens: vec![10, 11, 12, 13, 14, 15, 16, 17],
            loss_mask_bits: Some(vec![0b1111_0000]),
        };
        let src = InMemoryDocSource::new(vec![doc]);

        // Case A: shift_labels = true -> labels[j] predicts tokens[j+1] with mask bit (j+1).
        // j=0 -> target pos 1 (bit 0 -> IGNORE)
        // j=1 -> target pos 2 (bit 0 -> IGNORE)
        // j=2 -> target pos 3 (bit 0 -> IGNORE)
        // j=3 -> target pos 4 (bit 1 -> 14)
        // j=4 -> target pos 5 (bit 1 -> 15)
        // j=5 -> target pos 6 (bit 1 -> 16)
        // j=6 -> target pos 7 (bit 1 -> 17)
        // j=7 -> doc end (IGNORE)
        let cfg_shift = PackV2Config {
            seq_len: 8,
            batch_size: 1,
            shift_labels: true,
            apply_sft_mask: true,
            ..Default::default()
        };
        let batches =
            MetadataFirstPacker::pack_window_rank_filtered(&src, &[0], &cfg_shift, None, false)
                .unwrap();
        assert_eq!(batches.len(), 1);
        let b = &batches[0];
        assert_eq!(
            b.labels,
            vec![
                IGNORE_INDEX,
                IGNORE_INDEX,
                IGNORE_INDEX,
                14,
                15,
                16,
                17,
                IGNORE_INDEX
            ]
        );
        assert_eq!(b.loss_mask, vec![0, 0, 0, 1, 1, 1, 1, 0]);

        // Case B: shift_labels = false -> labels[j] aligns directly with token j & mask bit j.
        let cfg_noshift = PackV2Config {
            seq_len: 8,
            batch_size: 1,
            shift_labels: false,
            apply_sft_mask: true,
            ..Default::default()
        };
        let batches2 =
            MetadataFirstPacker::pack_window_rank_filtered(&src, &[0], &cfg_noshift, None, false)
                .unwrap();
        let b2 = &batches2[0];
        assert_eq!(
            b2.labels,
            vec![
                IGNORE_INDEX,
                IGNORE_INDEX,
                IGNORE_INDEX,
                IGNORE_INDEX,
                14,
                15,
                16,
                17
            ]
        );
        assert_eq!(b2.loss_mask, vec![0, 0, 0, 0, 1, 1, 1, 1]);
    }

    #[test]
    fn metadata_first_rank_filtered_zero_overlap_full_coverage_and_kills_read_amp() {
        // 64 unique documents, each <= seq_len=64, packed across world_size=4 ranks.
        let n_docs = 64usize;
        let docs: Vec<DocPayload> = (0..n_docs)
            .map(|i| {
                let len = 10 + (i * 7) % 45;
                let tokens: Vec<u32> = (0..len).map(|j| (i * 100 + j + 1) as u32).collect();
                DocPayload {
                    doc_id: 1000 + i as u64,
                    tokens,
                    loss_mask_bits: None,
                }
            })
            .collect();
        let window: Vec<u64> = (0..n_docs as u64).collect();
        let world_size = 4usize;

        let mut seen_docs: HashSet<u64> = HashSet::new();
        let mut total_fetches_across_ranks = 0usize;

        for rank in 0..world_size {
            let src = InMemoryDocSource::new(docs.clone());
            let cfg = PackV2Config {
                seq_len: 64,
                batch_size: 2,
                rank,
                world_size,
                cp_scheme: ContextParallelScheme::None,
                shift_labels: true,
                apply_sft_mask: false,
                ring_slots: 3,
                pad_token_id: 0,
            };
            let batches =
                MetadataFirstPacker::pack_window_rank_filtered(&src, &window, &cfg, None, false)
                    .unwrap();
            // Metadata was inspected for all 64 docs, but token payloads were ONLY fetched for this rank's bins!
            assert_eq!(src.doc_len_calls(), n_docs);
            assert!(
                src.fetch_calls() < n_docs / 2,
                "rank {rank} fetched {} docs out of {n_docs} (expected ~1/world_size)",
                src.fetch_calls()
            );
            total_fetches_across_ranks += src.fetch_calls();

            for b in batches {
                assert_eq!(b.batch_blake3, b.compute_blake3());
                for doc_id in b.doc_ids {
                    assert!(
                        seen_docs.insert(doc_id),
                        "duplicate doc_id {doc_id} emitted on rank {rank}"
                    );
                }
            }
        }

        // Exact zero-overlap + 100% coverage across all 4 ranks AND total fetches == n_docs (1× read amp, not 4×!).
        assert_eq!(seen_docs.len(), n_docs);
        assert_eq!(total_fetches_across_ranks, n_docs);
    }

    #[test]
    fn persistent_batch_ring_zero_allocation_reuse_and_failpoint() {
        let ring = PersistentBatchRing::new(3, 2, 16).unwrap();
        assert_eq!(ring.slots(), 3);
        assert_eq!(ring.available(), 3);

        // Collect the 3 initial backing buffer pointers.
        let mut initial_ptrs: HashSet<usize> = HashSet::new();
        {
            let l0 = ring.acquire().unwrap();
            let l1 = ring.acquire().unwrap();
            let l2 = ring.acquire().unwrap();
            assert_eq!(ring.available(), 0);
            assert!(ring.try_acquire().unwrap().is_none());
            initial_ptrs.insert(l0.input_ids.as_ptr() as usize);
            initial_ptrs.insert(l1.input_ids.as_ptr() as usize);
            initial_ptrs.insert(l2.input_ids.as_ptr() as usize);
        }
        assert_eq!(initial_ptrs.len(), 3);
        assert_eq!(ring.available(), 3);
        assert_eq!(ring.recycle_count(), 3);

        // Steady-state reuse across 50 cycles: every acquired buffer keeps an initial heap pointer!
        for step in 0..50usize {
            let mut lease = ring.acquire().unwrap();
            assert!(initial_ptrs.contains(&(lease.input_ids.as_ptr() as usize)));
            lease.batch_size = 2;
            lease.input_ids.resize(32, step as i64);
            lease.labels.resize(32, step as i64);
            lease.position_ids.resize(32, 0);
            lease.loss_mask.resize(32, 1);
            // Still same backing buffer pointer (capacity == 32, zero reallocations).
            assert!(initial_ptrs.contains(&(lease.input_ids.as_ptr() as usize)));
        }
        assert_eq!(ring.available(), 3);
        assert_eq!(ring.recycle_count(), 53);

        // Verify failpoint `"pack_v2.ring.acquire"` triggers cleanly.
        let fp = "pack_v2.ring.acquire";
        register_failpoint(fp, FailpointAction::Error("ring starved".into()));
        let err = ring.acquire().err().expect("expected failpoint error");
        clear_failpoint(fp);
        assert!(format!("{err}").contains("ring starved"));
    }

    #[test]
    fn pack_v2_config_validation_rejects_invalid_configs() {
        assert!(PackV2Config::default().validate().is_ok());

        let mut bad = PackV2Config::default();
        bad.seq_len = 0;
        assert!(bad.validate().is_err());

        let mut bad = PackV2Config::default();
        bad.rank = 2;
        bad.world_size = 2;
        assert!(bad.validate().is_err());

        let mut bad = PackV2Config::default();
        bad.ring_slots = 0;
        assert!(bad.validate().is_err());

        // ZigZag requires seq_len divisible by 2 * cp_world_size.
        let mut bad = PackV2Config {
            seq_len: 10,
            cp_scheme: ContextParallelScheme::ZigZag {
                cp_rank: 0,
                cp_world_size: 4,
            },
            ..Default::default()
        };
        assert!(bad.validate().is_err());

        bad.seq_len = 16;
        assert!(bad.validate().is_ok());
    }
}
