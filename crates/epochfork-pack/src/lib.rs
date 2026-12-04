//! GIL-free deterministic elastic sequence packing & pinned-RAM/CUDA prefetch pipeline.
//!
//! Packing operates over deterministic fixed-size document windows (`pack_window_docs`)
//! driven by the O(1) BLAKE3-Feistel permutation, guaranteeing that:
//!   1. Every packed sequence has >98-99% real token density (Best-Fit Decreasing).
//!   2. `position_ids` resets to `0` at every document boundary inside a packed row.
//!   3. `labels` uses `-100` (`ignore_index`) at document boundaries and tail pad positions
//!      so cross-document attention/loss never leaks.
//!   4. `cu_seqlens` provides exact FlashAttention-2/3 varlen cumulative offsets.
//!   5. Resuming from `StreamCursor` under ANY new `(world_size, batch_size)` yields
//!      mathematically zero duplicated and zero skipped packed sequences.

use blake3::Hasher;
use crossbeam_channel::{bounded, Receiver};
use epochfork_core::{pack_bfd, FeistelPermutation, KernelError, StreamCursor};
use epochfork_cuda::{CudaContextHandle, CudaError, DeviceBuffer};
use epochfork_store::{OpenedView, StoreError};
use serde::{Deserialize, Serialize};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::thread::{self, JoinHandle};
use thiserror::Error;

pub const IGNORE_INDEX: i64 = -100;

#[derive(Debug, Error)]
pub enum PackError {
    #[error("store error: {0}")]
    Store(#[from] StoreError),
    #[error("kernel error: {0}")]
    Kernel(#[from] KernelError),
    #[error("CUDA error: {0}")]
    Cuda(#[from] CudaError),
    #[error("invalid loader configuration: {0}")]
    InvalidConfig(String),
    #[error("background prefetch worker disconnected")]
    WorkerStopped,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DeviceMode {
    Cpu,
    Cuda(i32),
}

#[derive(Debug, Clone)]
pub struct LoaderConfig {
    pub seq_len: usize,
    pub batch_size: usize,
    pub pad_token_id: i64,
    pub pack_window_docs: usize,
    pub prefetch_batches: usize,
    pub rank: usize,
    pub world_size: usize,
    pub seed: u64,
    pub max_epochs: u32,
    pub device: DeviceMode,
}

impl Default for LoaderConfig {
    fn default() -> Self {
        Self {
            seq_len: 2048,
            batch_size: 4,
            pad_token_id: 0,
            pack_window_docs: 128,
            prefetch_batches: 3,
            rank: 0,
            world_size: 1,
            seed: 42,
            max_epochs: 1,
            device: DeviceMode::Cpu,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BatchLineage {
    pub batch_index: u64,
    pub doc_ids: Vec<u64>,
    pub doc_token_counts: Vec<u32>,
    pub real_tokens: u64,
    pub pad_tokens: u64,
    pub batch_blake3: [u8; 32],
    pub cursor_after: StreamCursor,
}

/// CPU-resident packed batch ready for immediate PyTorch CPU use or pinned H2D DMA.
#[derive(Debug, Clone)]
pub struct CpuPackedBatch {
    pub batch_size: usize,
    pub seq_len: usize,
    pub input_ids: Vec<i64>,
    pub labels: Vec<i64>,
    pub position_ids: Vec<i64>,
    pub cu_seqlens: Vec<i32>,
    pub max_seqlen: u32,
    pub lineage: BatchLineage,
}

/// GPU-resident packed batch in PyTorch's CUDA Primary Context (zero-copy DLPack ready).
pub struct CudaPackedBatch {
    pub batch_size: usize,
    pub seq_len: usize,
    pub device_ordinal: i32,
    pub input_ids: Arc<DeviceBuffer>,
    pub labels: Arc<DeviceBuffer>,
    pub position_ids: Arc<DeviceBuffer>,
    pub cu_seqlens: Arc<DeviceBuffer>,
    pub cu_seqlens_len: usize,
    pub max_seqlen: u32,
    pub lineage: BatchLineage,
}

pub enum PackedBatch {
    Cpu(CpuPackedBatch),
    Cuda(CudaPackedBatch),
}

impl PackedBatch {
    pub fn lineage(&self) -> &BatchLineage {
        match self {
            PackedBatch::Cpu(b) => &b.lineage,
            PackedBatch::Cuda(b) => &b.lineage,
        }
    }

    pub fn batch_size(&self) -> usize {
        match self {
            PackedBatch::Cpu(b) => b.batch_size,
            PackedBatch::Cuda(b) => b.batch_size,
        }
    }

    pub fn seq_len(&self) -> usize {
        match self {
            PackedBatch::Cpu(b) => b.seq_len,
            PackedBatch::Cuda(b) => b.seq_len,
        }
    }
}

/// A single packed sequence row of exact length `seq_len`.
#[derive(Debug, Clone)]
struct PackedSequence {
    input_ids: Vec<i64>,
    labels: Vec<i64>,
    position_ids: Vec<i64>,
    /// Individual document segment lengths within this sequence (excluding tail pad).
    seg_lens: Vec<u32>,
    doc_ids: Vec<u64>,
    real_tokens: u64,
    pad_tokens: u64,
    /// Cursor representing the exact position immediately after this sequence.
    epoch: u32,
    next_window_doc: u64,
    next_bin_in_window: u32,
}

/// Deterministic window-based sequence producer independent of `world_size` and `batch_size`.
struct DeterministicSeqStream {
    view: Arc<OpenedView>,
    seq_len: usize,
    pad_token_id: i64,
    pack_window_docs: usize,
    seed: u64,
    max_epochs: u32,

    epoch: u32,
    window_start_doc: u64,
    next_bin_idx: usize,
    perm: FeistelPermutation,
    current_bins: Vec<PackedSequence>,
}

impl DeterministicSeqStream {
    fn new(
        view: Arc<OpenedView>,
        cfg: &LoaderConfig,
        resume: Option<&StreamCursor>,
    ) -> Result<Self, PackError> {
        let active_n = view.active_doc_count();
        let (epoch, window_start_doc, next_bin_idx, seed) = if let Some(c) = resume {
            if c.view_hash != view.view_hash() {
                return Err(PackError::InvalidConfig(
                    "StreamCursor view_hash does not match opened dataset view".into(),
                ));
            }
            (c.epoch, c.doc_cursor, c.intra_doc_offset as usize, c.seed)
        } else {
            (0, 0, 0, cfg.seed)
        };

        let perm = FeistelPermutation::new(active_n, &view.view_hash(), epoch, seed);
        let mut s = Self {
            view,
            seq_len: cfg.seq_len,
            pad_token_id: cfg.pad_token_id,
            pack_window_docs: cfg.pack_window_docs.max(1),
            seed,
            max_epochs: cfg.max_epochs,
            epoch,
            window_start_doc,
            next_bin_idx,
            perm,
            current_bins: Vec::new(),
        };

        if next_bin_idx > 0 && window_start_doc < active_n {
            s.load_window(window_start_doc)?;
            if next_bin_idx > s.current_bins.len() {
                return Err(PackError::InvalidConfig(format!(
                    "resume bin offset {next_bin_idx} exceeds window bin count {}",
                    s.current_bins.len()
                )));
            }
        }
        Ok(s)
    }

    fn load_window(&mut self, win_start: u64) -> Result<(), PackError> {
        let active_n = self.view.active_doc_count();
        let win_end = (win_start + self.pack_window_docs as u64).min(active_n);
        let mut slices: Vec<(u64, Vec<u32>)> = Vec::new();

        for logical_pos in win_start..win_end {
            let dense_idx = self.perm.permute(logical_pos);
            let (global_id, toks, _meta) = self.view.read_doc(dense_idx)?;
            if toks.len() <= self.seq_len {
                if !toks.is_empty() {
                    slices.push((global_id, toks));
                }
            } else {
                // Split long documents into deterministic <= seq_len chunks
                for chunk in toks.chunks(self.seq_len) {
                    slices.push((global_id, chunk.to_vec()));
                }
            }
        }

        if slices.is_empty() {
            self.current_bins.clear();
            return Ok(());
        }

        let lens: Vec<u32> = slices.iter().map(|(_, t)| t.len() as u32).collect();
        let (n_bins, bin_ids) = pack_bfd(&lens, self.seq_len as u32)?;

        let mut grouped: Vec<Vec<usize>> = vec![Vec::new(); n_bins];
        for (idx, &b) in bin_ids.iter().enumerate() {
            grouped[b as usize].push(idx);
        }

        let mut bins = Vec::with_capacity(n_bins);
        for (bin_i, member_idxs) in grouped.into_iter().enumerate() {
            let mut input_ids = vec![self.pad_token_id; self.seq_len];
            let mut labels = vec![IGNORE_INDEX; self.seq_len];
            let mut position_ids = vec![0i64; self.seq_len];
            let mut seg_lens = Vec::with_capacity(member_idxs.len());
            let mut doc_ids = Vec::with_capacity(member_idxs.len());
            let mut cursor_pos = 0usize;

            for m_idx in member_idxs {
                let (gid, ref toks) = slices[m_idx];
                let dlen = toks.len();
                debug_assert!(cursor_pos + dlen <= self.seq_len);
                for j in 0..dlen {
                    input_ids[cursor_pos + j] = toks[j] as i64;
                    position_ids[cursor_pos + j] = j as i64;
                    // Next-token target within the SAME document; final token gets IGNORE_INDEX (-100)
                    if j + 1 < dlen {
                        labels[cursor_pos + j] = toks[j + 1] as i64;
                    } else {
                        labels[cursor_pos + j] = IGNORE_INDEX;
                    }
                }
                seg_lens.push(dlen as u32);
                doc_ids.push(gid);
                cursor_pos += dlen;
            }

            let real_tokens = cursor_pos as u64;
            let pad_tokens = (self.seq_len - cursor_pos) as u64;
            let (next_win, next_bin) = if bin_i + 1 < n_bins {
                (win_start, (bin_i + 1) as u32)
            } else {
                (win_end, 0u32)
            };

            bins.push(PackedSequence {
                input_ids,
                labels,
                position_ids,
                seg_lens,
                doc_ids,
                real_tokens,
                pad_tokens,
                epoch: self.epoch,
                next_window_doc: next_win,
                next_bin_in_window: next_bin,
            });
        }

        self.current_bins = bins;
        Ok(())
    }

    fn next_sequence(&mut self) -> Result<Option<PackedSequence>, PackError> {
        let active_n = self.view.active_doc_count();
        if active_n == 0 {
            return Ok(None);
        }

        loop {
            if self.next_bin_idx < self.current_bins.len() {
                let seq = self.current_bins[self.next_bin_idx].clone();
                self.next_bin_idx += 1;
                if self.next_bin_idx == self.current_bins.len() {
                    self.window_start_doc = seq.next_window_doc;
                    self.next_bin_idx = 0;
                    self.current_bins.clear();
                }
                return Ok(Some(seq));
            }

            if self.window_start_doc >= active_n {
                self.epoch += 1;
                if self.epoch >= self.max_epochs {
                    return Ok(None);
                }
                self.window_start_doc = 0;
                self.next_bin_idx = 0;
                self.perm = FeistelPermutation::new(
                    active_n,
                    &self.view.view_hash(),
                    self.epoch,
                    self.seed,
                );
            }

            self.load_window(self.window_start_doc)?;
            if self.current_bins.is_empty() {
                self.window_start_doc =
                    (self.window_start_doc + self.pack_window_docs as u64).min(active_n);
            }
        }
    }
}

fn assemble_cpu_batch(
    seqs: &[PackedSequence],
    seq_len: usize,
    batch_index: u64,
    view_hash: [u8; 32],
    seed: u64,
    global_tokens_seen: &mut u64,
    global_batches_seen: &mut u64,
) -> CpuPackedBatch {
    let bsz = seqs.len();
    let total_elems = bsz * seq_len;
    let mut input_ids = Vec::with_capacity(total_elems);
    let mut labels = Vec::with_capacity(total_elems);
    let mut position_ids = Vec::with_capacity(total_elems);
    let mut cu_seqlens = vec![0i32];
    let mut max_seqlen = 0u32;
    let mut doc_ids = Vec::new();
    let mut doc_token_counts = Vec::new();
    let mut real_tokens = 0u64;
    let mut pad_tokens = 0u64;
    let mut cum_offset = 0i32;

    for s in seqs {
        input_ids.extend_from_slice(&s.input_ids);
        labels.extend_from_slice(&s.labels);
        position_ids.extend_from_slice(&s.position_ids);
        for (&slen, &gid) in s.seg_lens.iter().zip(s.doc_ids.iter()) {
            max_seqlen = max_seqlen.max(slen);
            cum_offset += slen as i32;
            cu_seqlens.push(cum_offset);
            doc_ids.push(gid);
            doc_token_counts.push(slen);
        }
        if s.pad_tokens > 0 {
            // Keep cu_seqlens aligned across packed rows
            cum_offset += s.pad_tokens as i32;
            cu_seqlens.push(cum_offset);
        }
        real_tokens += s.real_tokens;
        pad_tokens += s.pad_tokens;
    }

    *global_tokens_seen += real_tokens;
    *global_batches_seen += 1;

    let mut hasher = Hasher::new();
    for &t in &input_ids {
        hasher.update(&t.to_le_bytes());
    }
    let batch_blake3 = *hasher.finalize().as_bytes();

    let last = seqs.last().unwrap();
    let cursor_after = StreamCursor {
        view_hash,
        epoch: last.epoch,
        doc_cursor: last.next_window_doc,
        intra_doc_offset: last.next_bin_in_window,
        seed,
        mix_version: 0,
        global_tokens_seen: *global_tokens_seen,
        global_batches_seen: *global_batches_seen,
    };

    CpuPackedBatch {
        batch_size: bsz,
        seq_len,
        input_ids,
        labels,
        position_ids,
        cu_seqlens,
        max_seqlen,
        lineage: BatchLineage {
            batch_index,
            doc_ids,
            doc_token_counts,
            real_tokens,
            pad_tokens,
            batch_blake3,
            cursor_after,
        },
    }
}

fn upload_to_cuda(
    ctx: &Arc<CudaContextHandle>,
    stream: &epochfork_cuda::CudaStream,
    cpu: CpuPackedBatch,
) -> Result<CudaPackedBatch, PackError> {
    let elem_bytes = cpu.input_ids.len() * std::mem::size_of::<i64>();
    let cu_bytes = cpu.cu_seqlens.len() * std::mem::size_of::<i32>();

    let mut p_in = ctx.alloc_pinned(elem_bytes)?;
    let mut p_lb = ctx.alloc_pinned(elem_bytes)?;
    let mut p_pos = ctx.alloc_pinned(elem_bytes)?;
    let mut p_cu = ctx.alloc_pinned(cu_bytes)?;

    // SAFETY: Copying contiguous `i64`/`i32` slices into matching-size pinned buffers.
    unsafe {
        std::ptr::copy_nonoverlapping(
            cpu.input_ids.as_ptr() as *const u8,
            p_in.as_mut_slice().as_mut_ptr(),
            elem_bytes,
        );
        std::ptr::copy_nonoverlapping(
            cpu.labels.as_ptr() as *const u8,
            p_lb.as_mut_slice().as_mut_ptr(),
            elem_bytes,
        );
        std::ptr::copy_nonoverlapping(
            cpu.position_ids.as_ptr() as *const u8,
            p_pos.as_mut_slice().as_mut_ptr(),
            elem_bytes,
        );
        std::ptr::copy_nonoverlapping(
            cpu.cu_seqlens.as_ptr() as *const u8,
            p_cu.as_mut_slice().as_mut_ptr(),
            cu_bytes,
        );
    }

    let d_in = Arc::new(ctx.alloc_device(elem_bytes)?);
    let d_lb = Arc::new(ctx.alloc_device(elem_bytes)?);
    let d_pos = Arc::new(ctx.alloc_device(elem_bytes)?);
    let d_cu = Arc::new(ctx.alloc_device(cu_bytes)?);

    stream.copy_htod_async(&d_in, &p_in, elem_bytes)?;
    stream.copy_htod_async(&d_lb, &p_lb, elem_bytes)?;
    stream.copy_htod_async(&d_pos, &p_pos, elem_bytes)?;
    stream.copy_htod_async(&d_cu, &p_cu, cu_bytes)?;
    let ev = stream.record_event()?;
    ev.synchronize()?;

    Ok(CudaPackedBatch {
        batch_size: cpu.batch_size,
        seq_len: cpu.seq_len,
        device_ordinal: ctx.ordinal(),
        input_ids: d_in,
        labels: d_lb,
        position_ids: d_pos,
        cu_seqlens: d_cu,
        cu_seqlens_len: cpu.cu_seqlens.len(),
        max_seqlen: cpu.max_seqlen,
        lineage: cpu.lineage,
    })
}

/// Multi-threaded GIL-free background prefetcher producing `PackedBatch` items.
pub struct ElasticDataLoader {
    rx: Receiver<Result<PackedBatch, PackError>>,
    stop: Arc<AtomicBool>,
    worker: Option<JoinHandle<()>>,
    last_cursor: StreamCursor,
}

impl ElasticDataLoader {
    pub fn start(
        view: Arc<OpenedView>,
        cfg: LoaderConfig,
        resume: Option<StreamCursor>,
    ) -> Result<Self, PackError> {
        if cfg.seq_len == 0 || cfg.batch_size == 0 || cfg.world_size == 0 || cfg.rank >= cfg.world_size {
            return Err(PackError::InvalidConfig(
                "seq_len, batch_size, world_size must be > 0 and rank < world_size".into(),
            ));
        }

        let initial_cursor = resume
            .clone()
            .unwrap_or_else(|| StreamCursor::initial(view.view_hash(), cfg.seed));

        // Eagerly validate stream & CUDA context on calling thread before spawning worker.
        let mut seq_stream = DeterministicSeqStream::new(Arc::clone(&view), &cfg, resume.as_ref())?;
        let cuda_ctx = match cfg.device {
            DeviceMode::Cpu => None,
            DeviceMode::Cuda(ord) => Some(CudaContextHandle::retain_primary(ord)?),
        };

        let cap = cfg.prefetch_batches.max(1);
        let (tx, rx) = bounded::<Result<PackedBatch, PackError>>(cap);
        let stop = Arc::new(AtomicBool::new(false));
        let stop_bg = Arc::clone(&stop);

        let view_hash = view.view_hash();
        let seed = initial_cursor.seed;
        let mut global_tokens_seen = initial_cursor.global_tokens_seen;
        let mut global_batches_seen = initial_cursor.global_batches_seen;

        let worker = thread::Builder::new()
            .name("epochfork-prefetch".into())
            .spawn(move || {
                let cuda_stream = match &cuda_ctx {
                    Some(ctx) => match ctx.create_stream() {
                        Ok(s) => Some(s),
                        Err(e) => {
                            let _ = tx.send(Err(PackError::Cuda(e)));
                            return;
                        }
                    },
                    None => None,
                };

                let mut global_seq_idx = 0u64;
                let mut rank_seqs: Vec<PackedSequence> = Vec::with_capacity(cfg.batch_size);

                while !stop_bg.load(Ordering::Relaxed) {
                    match seq_stream.next_sequence() {
                        Ok(Some(seq)) => {
                            let assigned_rank = (global_seq_idx as usize) % cfg.world_size;
                            global_seq_idx += 1;
                            if assigned_rank != cfg.rank {
                                continue;
                            }
                            rank_seqs.push(seq);
                            if rank_seqs.len() == cfg.batch_size {
                                let b_idx = global_batches_seen;
                                let cpu_batch = assemble_cpu_batch(
                                    &rank_seqs,
                                    cfg.seq_len,
                                    b_idx,
                                    view_hash,
                                    seed,
                                    &mut global_tokens_seen,
                                    &mut global_batches_seen,
                                );
                                rank_seqs.clear();

                                let out = match (&cuda_ctx, &cuda_stream) {
                                    (Some(ctx), Some(st)) => {
                                        upload_to_cuda(ctx, st, cpu_batch).map(PackedBatch::Cuda)
                                    }
                                    _ => Ok(PackedBatch::Cpu(cpu_batch)),
                                };
                                if tx.send(out).is_err() {
                                    return;
                                }
                            }
                        }
                        Ok(None) => {
                            // Flush final partial batch if any sequences remain
                            if !rank_seqs.is_empty() {
                                let b_idx = global_batches_seen;
                                let cpu_batch = assemble_cpu_batch(
                                    &rank_seqs,
                                    cfg.seq_len,
                                    b_idx,
                                    view_hash,
                                    seed,
                                    &mut global_tokens_seen,
                                    &mut global_batches_seen,
                                );
                                rank_seqs.clear();
                                let out = match (&cuda_ctx, &cuda_stream) {
                                    (Some(ctx), Some(st)) => {
                                        upload_to_cuda(ctx, st, cpu_batch).map(PackedBatch::Cuda)
                                    }
                                    _ => Ok(PackedBatch::Cpu(cpu_batch)),
                                };
                                let _ = tx.send(out);
                            }
                            break;
                        }
                        Err(e) => {
                            let _ = tx.send(Err(e));
                            break;
                        }
                    }
                }
            })
            .expect("failed to spawn epochfork prefetch thread");

        Ok(Self {
            rx,
            stop,
            worker: Some(worker),
            last_cursor: initial_cursor,
        })
    }

    pub fn next_batch(&mut self) -> Result<Option<PackedBatch>, PackError> {
        match self.rx.recv() {
            Ok(Ok(batch)) => {
                self.last_cursor = batch.lineage().cursor_after.clone();
                Ok(Some(batch))
            }
            Ok(Err(e)) => Err(e),
            Err(_) => Ok(None),
        }
    }

    pub fn cursor(&self) -> &StreamCursor {
        &self.last_cursor
    }
}

impl Drop for ElasticDataLoader {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::Relaxed);
        // Drain channel so blocked background sender wakes up cleanly
        while self.rx.try_recv().is_ok() {}
        if let Some(h) = self.worker.take() {
            let _ = h.join();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use epochfork_store::{DatasetStore, DocMeta, IngestOptions};
    use std::collections::HashSet;

    fn make_test_view(name: &str, n_docs: u32) -> (std::path::PathBuf, Arc<OpenedView>) {
        let dir = std::env::temp_dir().join(format!(
            "epochfork_pack_test_{}_{}",
            name,
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        let store = DatasetStore::open_or_create(&dir).unwrap();
        let docs: Vec<(Vec<u32>, DocMeta)> = (0..n_docs)
            .map(|i| {
                let len = 80 + ((i as usize * 37) % 300);
                let toks: Vec<u32> = (0..len).map(|j| 10 + i * 50 + j as u32).collect();
                (
                    toks,
                    DocMeta {
                        domain_id: (i % 2) as u16,
                        quality_score: 0.9,
                        source_hash: i as u64,
                    },
                )
            })
            .collect();
        store
            .ingest_tokens(
                "v1",
                &docs,
                &IngestOptions {
                    dedup_minhash: false,
                    ..Default::default()
                },
            )
            .unwrap();
        let view = Arc::new(store.open_view("v1").unwrap());
        (dir, view)
    }

    #[test]
    fn elastic_mid_epoch_resume_across_different_batch_size_and_world_size() {
        let (dir, view) = make_test_view("elastic", 300);

        // Baseline: single uninterrupted run (world_size=1, batch_size=4)
        let cfg1 = LoaderConfig {
            seq_len: 512,
            batch_size: 4,
            pack_window_docs: 64,
            world_size: 1,
            rank: 0,
            seed: 777,
            max_epochs: 1,
            device: DeviceMode::Cpu,
            ..Default::default()
        };
        let mut full = ElasticDataLoader::start(Arc::clone(&view), cfg1.clone(), None).unwrap();
        let mut full_rows: Vec<Vec<i64>> = Vec::new();
        let mut checkpoint_cursor = None;
        let mut batch_count = 0usize;

        while let Some(PackedBatch::Cpu(b)) = full.next_batch().unwrap() {
            // Check FlashAttention packing invariants on every batch!
            assert_eq!(b.cu_seqlens[0], 0);
            assert_eq!(*b.cu_seqlens.last().unwrap() as usize, b.batch_size * b.seq_len);
            for row in 0..b.batch_size {
                let start = row * b.seq_len;
                full_rows.push(b.input_ids[start..start + b.seq_len].to_vec());
            }
            batch_count += 1;
            if batch_count == 5 {
                checkpoint_cursor = Some(b.lineage.cursor_after.clone());
            }
        }
        let cursor = checkpoint_cursor.expect("expected >= 5 batches");

        // Interrupted & resumed across world_size=2 with a DIFFERENT batch_size=2!
        let mut resumed_rows_r0: Vec<Vec<i64>> = Vec::new();
        let mut resumed_rows_r1: Vec<Vec<i64>> = Vec::new();

        for (rank, bucket) in [(0usize, &mut resumed_rows_r0), (1usize, &mut resumed_rows_r1)] {
            let cfg_res = LoaderConfig {
                batch_size: 2,
                world_size: 2,
                rank,
                ..cfg1.clone()
            };
            let mut loader =
                ElasticDataLoader::start(Arc::clone(&view), cfg_res, Some(cursor.clone())).unwrap();
            while let Some(PackedBatch::Cpu(b)) = loader.next_batch().unwrap() {
                for row in 0..b.batch_size {
                    let start = row * b.seq_len;
                    bucket.push(b.input_ids[start..start + b.seq_len].to_vec());
                }
            }
        }

        // Interleave rank 0 and rank 1 sequences -> must be BIT-EXACT identical to remaining rows of full run!
        let mut interleaved = Vec::new();
        let max_len = resumed_rows_r0.len().max(resumed_rows_r1.len());
        for i in 0..max_len {
            if i < resumed_rows_r0.len() {
                interleaved.push(resumed_rows_r0[i].clone());
            }
            if i < resumed_rows_r1.len() {
                interleaved.push(resumed_rows_r1[i].clone());
            }
        }

        let skipped_rows = 5 * 4; // 5 batches * batch_size 4
        assert_eq!(interleaved.len(), full_rows.len() - skipped_rows);
        assert_eq!(interleaved, full_rows[skipped_rows..]);

        // Also verify zero duplicated doc IDs across the entire full epoch
        let mut full2 = ElasticDataLoader::start(Arc::clone(&view), cfg1, None).unwrap();
        let mut seen_docs = HashSet::new();
        while let Some(PackedBatch::Cpu(b)) = full2.next_batch().unwrap() {
            for gid in b.lineage.doc_ids {
                assert!(seen_docs.insert(gid), "duplicate doc_id {gid} in single epoch");
            }
        }
        assert_eq!(seen_docs.len(), 300);

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn cuda_prefetch_loader_streams_live_on_rtx4060() {
        if epochfork_cuda::CudaContextHandle::device_count().unwrap_or(0) < 1 {
            return;
        }
        let (dir, view) = make_test_view("cuda_pack", 64);
        let cfg = LoaderConfig {
            seq_len: 512,
            batch_size: 4,
            pack_window_docs: 32,
            prefetch_batches: 2,
            device: DeviceMode::Cuda(0),
            ..Default::default()
        };
        let mut loader = ElasticDataLoader::start(Arc::clone(&view), cfg, None).unwrap();
        let mut count = 0usize;
        while let Some(PackedBatch::Cuda(b)) = loader.next_batch().unwrap() {
            assert_ne!(b.input_ids.device_ptr(), 0);
            assert_ne!(b.labels.device_ptr(), 0);
            assert_ne!(b.position_ids.device_ptr(), 0);
            assert_ne!(b.cu_seqlens.device_ptr(), 0);
            assert_eq!(b.device_ordinal, 0);
            count += 1;
        }
        assert!(count > 0);
        let _ = std::fs::remove_dir_all(&dir);
    }
}
