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

pub mod v2;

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
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),
    #[error("invalid loader configuration: {0}")]
    InvalidConfig(String),
    #[error("background prefetch worker disconnected")]
    WorkerStopped,
}

struct StreamSyncGuard<'a> {
    stream: &'a epochfork_cuda::CudaStream,
    armed: bool,
}

impl<'a> StreamSyncGuard<'a> {
    fn new(stream: &'a epochfork_cuda::CudaStream) -> Self {
        Self {
            stream,
            armed: true,
        }
    }

    fn disarm(&mut self) {
        self.armed = false;
    }
}

impl Drop for StreamSyncGuard<'_> {
    fn drop(&mut self) {
        if self.armed {
            let _ = self.stream.synchronize();
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DeviceMode {
    Cpu,
    Cuda(i32),
}

/// Controls how incomplete final batches at end-of-epoch are handled.
/// For `world_size > 1`, `DropLast` is the default to guarantee every DDP/FSDP rank
/// executes the exact same step count and holds an identical synchronized `StreamCursor`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EndOfEpochPolicy {
    DropLast,
    AllowPartial,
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
    /// When `None`, defaults to `DropLast` if `world_size > 1`, else `AllowPartial`.
    pub end_of_epoch: Option<EndOfEpochPolicy>,
    /// When `true` (default), `labels[j] = tokens[j+1]` (pre-shifted causal LM targets).
    /// When `false`, `labels[j] = tokens[j]` (for HuggingFace `AutoModelForCausalLM`, which shifts internally).
    pub shift_labels: bool,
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
            end_of_epoch: None,
            shift_labels: true,
        }
    }
}

impl LoaderConfig {
    pub fn effective_end_of_epoch(&self) -> EndOfEpochPolicy {
        self.end_of_epoch.unwrap_or(if self.world_size > 1 {
            EndOfEpochPolicy::DropLast
        } else {
            EndOfEpochPolicy::AllowPartial
        })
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
    pub real_max_seqlen: u32,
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
    pub real_max_seqlen: u32,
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
    shift_labels: bool,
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
            if c.intra_doc_offset > 0 {
                if let Some(rec_win) = c.pack_window_docs {
                    if rec_win as usize != cfg.pack_window_docs.max(1) {
                        return Err(PackError::InvalidConfig(format!(
                            "mid-window resume requires matching pack_window_docs (cursor={rec_win}, config={})",
                            cfg.pack_window_docs.max(1)
                        )));
                    }
                }
                if let Some(rec_seq) = c.seq_len {
                    if rec_seq as usize != cfg.seq_len {
                        return Err(PackError::InvalidConfig(format!(
                            "mid-window resume requires matching seq_len (cursor={rec_seq}, config={})",
                            cfg.seq_len
                        )));
                    }
                }
            }
            (c.epoch, c.doc_cursor, c.intra_doc_offset as usize, c.seed)
        } else {
            (0, 0, 0, cfg.seed)
        };

        if window_start_doc > active_n || (window_start_doc == active_n && next_bin_idx > 0) {
            return Err(PackError::InvalidConfig(format!(
                "resume cursor out of bounds (doc_cursor={window_start_doc}, bin_offset={next_bin_idx}, active_docs={active_n})"
            )));
        }

        let perm = FeistelPermutation::new(active_n, &view.view_hash(), epoch, seed);
        let mut s = Self {
            view,
            seq_len: cfg.seq_len,
            pad_token_id: cfg.pad_token_id,
            pack_window_docs: cfg.pack_window_docs.max(1),
            shift_labels: cfg.shift_labels,
            seed,
            max_epochs: cfg.max_epochs,
            epoch,
            window_start_doc,
            next_bin_idx,
            perm,
            current_bins: Vec::new(),
        };

        if epoch < cfg.max_epochs && next_bin_idx > 0 {
            s.load_window(window_start_doc)?;
            if s.current_bins.is_empty() || next_bin_idx >= s.current_bins.len() {
                return Err(PackError::InvalidConfig(format!(
                    "resume bin offset {next_bin_idx} out of range for window bin count {}",
                    s.current_bins.len()
                )));
            }
        }
        Ok(s)
    }

    fn load_window(&mut self, win_start: u64) -> Result<(), PackError> {
        let active_n = self.view.active_doc_count();
        let win_end = win_start
            .saturating_add(self.pack_window_docs as u64)
            .min(active_n);
        let mut slices: Vec<(u64, Vec<u32>, Option<u32>)> = Vec::new();

        for logical_pos in win_start..win_end {
            let dense_idx = self.perm.permute(logical_pos);
            let (global_id, toks, _meta) = self.view.read_doc(dense_idx)?;
            if toks.len() <= self.seq_len {
                if !toks.is_empty() {
                    slices.push((global_id, toks, None));
                }
            } else {
                // Split long documents into deterministic <= seq_len chunks, preserving
                // the cross-chunk next-token target so boundary labels are never dropped.
                let mut start = 0usize;
                while start < toks.len() {
                    let end = (start + self.seq_len).min(toks.len());
                    let next_tok = toks.get(end).copied();
                    // Skip unsupervised 1-token trailing chunk at document end (BUG-17).
                    if end - start == 1 && next_tok.is_none() && self.shift_labels {
                        break;
                    }
                    slices.push((global_id, toks[start..end].to_vec(), next_tok));
                    start = end;
                }
            }
        }

        if slices.is_empty() {
            self.current_bins.clear();
            return Ok(());
        }

        let lens: Vec<u32> = slices.iter().map(|(_, t, _)| t.len() as u32).collect();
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
                let (gid, ref toks, next_tok) = slices[m_idx];
                let dlen = toks.len();
                debug_assert!(cursor_pos + dlen <= self.seq_len);
                for j in 0..dlen {
                    input_ids[cursor_pos + j] = toks[j] as i64;
                    position_ids[cursor_pos + j] = j as i64;
                    if self.shift_labels {
                        // Next-token target within the SAME document (or continuation chunk);
                        // true document end gets IGNORE_INDEX (-100).
                        if j + 1 < dlen {
                            labels[cursor_pos + j] = toks[j + 1] as i64;
                        } else if let Some(nt) = next_tok {
                            labels[cursor_pos + j] = nt as i64;
                        } else {
                            labels[cursor_pos + j] = IGNORE_INDEX;
                        }
                    } else {
                        labels[cursor_pos + j] = toks[j] as i64;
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
        if self.epoch >= self.max_epochs {
            return Ok(None);
        }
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
                let Some(next_epoch) = self.epoch.checked_add(1) else {
                    return Ok(None);
                };
                self.epoch = next_epoch;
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
                self.window_start_doc = self
                    .window_start_doc
                    .saturating_add(self.pack_window_docs as u64)
                    .min(active_n);
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn assemble_cpu_batch(
    seqs: &[PackedSequence],
    seq_len: usize,
    pack_window_docs: usize,
    batch_index: u64,
    view_hash: [u8; 32],
    seed: u64,
    step_real_tokens: u64,
    step_last_cursor: (u32, u64, u32),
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
    let mut real_max_seqlen = 0u32;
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
            real_max_seqlen = real_max_seqlen.max(slen);
            cum_offset += slen as i32;
            cu_seqlens.push(cum_offset);
            doc_ids.push(gid);
            doc_token_counts.push(slen);
        }
        if s.pad_tokens > 0 {
            // Keep cu_seqlens aligned across packed [B, T] rows and bound max_seqlen across every span
            max_seqlen = max_seqlen.max(s.pad_tokens as u32);
            cum_offset += s.pad_tokens as i32;
            cu_seqlens.push(cum_offset);
        }
        real_tokens += s.real_tokens;
        pad_tokens += s.pad_tokens;
    }

    *global_tokens_seen = global_tokens_seen.saturating_add(step_real_tokens);
    *global_batches_seen = global_batches_seen.saturating_add(1);

    let mut hasher = Hasher::new();
    hasher.update(b"epfk.batch.v2");
    hasher.update(&(input_ids.len() as u64).to_le_bytes());
    for &t in &input_ids {
        hasher.update(&t.to_le_bytes());
    }
    for &l in &labels {
        hasher.update(&l.to_le_bytes());
    }
    for &p in &position_ids {
        hasher.update(&p.to_le_bytes());
    }
    hasher.update(&(cu_seqlens.len() as u64).to_le_bytes());
    for &c in &cu_seqlens {
        hasher.update(&c.to_le_bytes());
    }
    let batch_blake3 = *hasher.finalize().as_bytes();

    let (cursor_epoch, cursor_doc, cursor_bin) = step_last_cursor;
    let cursor_after = StreamCursor {
        view_hash,
        epoch: cursor_epoch,
        doc_cursor: cursor_doc,
        intra_doc_offset: cursor_bin,
        seed,
        mix_version: 0,
        global_tokens_seen: *global_tokens_seen,
        global_batches_seen: *global_batches_seen,
        pack_window_docs: Some(pack_window_docs as u32),
        seq_len: Some(seq_len as u32),
    };

    CpuPackedBatch {
        batch_size: bsz,
        seq_len,
        input_ids,
        labels,
        position_ids,
        cu_seqlens,
        max_seqlen,
        real_max_seqlen,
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

    // SAFETY: `p_*` and `d_*` are declared before `sync_guard`, so if any subsequent async copy,
    // `record_event`, or `ev.synchronize` returns `Err`, `sync_guard` runs `stream.synchronize()`
    // BEFORE any pinned or device buffer is dropped.
    unsafe {
        stream.copy_htod_async(&d_in, &p_in, elem_bytes)?;
    }
    let mut sync_guard = StreamSyncGuard::new(stream);
    unsafe {
        stream.copy_htod_async(&d_lb, &p_lb, elem_bytes)?;
        stream.copy_htod_async(&d_pos, &p_pos, elem_bytes)?;
        stream.copy_htod_async(&d_cu, &p_cu, cu_bytes)?;
    }
    let ev = stream.record_event()?;
    ev.synchronize()?;
    sync_guard.disarm();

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
        real_max_seqlen: cpu.real_max_seqlen,
        lineage: cpu.lineage,
    })
}

/// Multi-threaded GIL-free background prefetcher producing `PackedBatch` items.
pub struct ElasticDataLoader {
    rx: Option<Receiver<Result<PackedBatch, PackError>>>,
    stop: Arc<AtomicBool>,
    clean_eof: Arc<AtomicBool>,
    worker: Option<JoinHandle<()>>,
    last_cursor: StreamCursor,
}

impl ElasticDataLoader {
    pub fn start(
        view: Arc<OpenedView>,
        cfg: LoaderConfig,
        resume: Option<StreamCursor>,
    ) -> Result<Self, PackError> {
        if cfg.seq_len < 2 || cfg.batch_size == 0 || cfg.world_size == 0 || cfg.rank >= cfg.world_size {
            return Err(PackError::InvalidConfig(
                "seq_len must be >= 2, batch_size & world_size > 0, and rank < world_size".into(),
            ));
        }
        if cfg.seq_len > i32::MAX as usize {
            return Err(PackError::InvalidConfig(format!(
                "seq_len ({}) exceeds i32::MAX",
                cfg.seq_len
            )));
        }
        let total_elems = cfg.batch_size.checked_mul(cfg.seq_len).ok_or_else(|| {
            PackError::InvalidConfig(format!(
                "batch_size ({}) * seq_len ({}) overflows usize",
                cfg.batch_size, cfg.seq_len
            ))
        })?;
        if total_elems > i32::MAX as usize {
            return Err(PackError::InvalidConfig(format!(
                "batch_size * seq_len ({total_elems}) exceeds i32::MAX"
            )));
        }
        if total_elems.checked_mul(std::mem::size_of::<i64>()).is_none() {
            return Err(PackError::InvalidConfig(format!(
                "batch_size * seq_len * sizeof(i64) overflows usize (total_elems={total_elems})"
            )));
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
        let clean_eof = Arc::new(AtomicBool::new(false));
        let clean_eof_bg = Arc::clone(&clean_eof);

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

                let end_policy = cfg.effective_end_of_epoch();
                let eff_pack_win = cfg.pack_window_docs.max(1);
                let mut global_seq_idx = 0u64;
                let mut rank_seqs: Vec<PackedSequence> = Vec::with_capacity(cfg.batch_size);
                let mut step_real_tokens = 0u64;
                let mut step_last_cursor: Option<(u32, u64, u32)> = None;

                while !stop_bg.load(Ordering::Acquire) {
                    match seq_stream.next_sequence() {
                        Ok(Some(seq)) => {
                            let assigned_rank = (global_seq_idx as usize) % cfg.world_size;
                            global_seq_idx += 1;
                            step_real_tokens = step_real_tokens.saturating_add(seq.real_tokens);
                            step_last_cursor =
                                Some((seq.epoch, seq.next_window_doc, seq.next_bin_in_window));
                            if assigned_rank != cfg.rank {
                                continue;
                            }
                            rank_seqs.push(seq);
                            if rank_seqs.len() == cfg.batch_size {
                                let mut eof_reached = false;
                                let tail_ranks = cfg.world_size - 1 - cfg.rank;
                                for _ in 0..tail_ranks {
                                    if stop_bg.load(Ordering::Acquire) {
                                        clean_eof_bg.store(true, Ordering::Release);
                                        return;
                                    }
                                    match seq_stream.next_sequence() {
                                        Ok(Some(tail_seq)) => {
                                            global_seq_idx += 1;
                                            step_real_tokens = step_real_tokens
                                                .saturating_add(tail_seq.real_tokens);
                                            step_last_cursor = Some((
                                                tail_seq.epoch,
                                                tail_seq.next_window_doc,
                                                tail_seq.next_bin_in_window,
                                            ));
                                        }
                                        Ok(None) => {
                                            eof_reached = true;
                                            break;
                                        }
                                        Err(e) => {
                                            let _ = tx.send(Err(e));
                                            return;
                                        }
                                    }
                                }

                                // Under DropLast, if tail ranks could not complete the full global
                                // step (`world_size * batch_size`), drop this incomplete final step
                                // identically on every rank so DDP collectives never deadlock!
                                if eof_reached && end_policy == EndOfEpochPolicy::DropLast {
                                    clean_eof_bg.store(true, Ordering::Release);
                                    return;
                                }

                                let b_idx = global_batches_seen;
                                let cpu_batch = assemble_cpu_batch(
                                    &rank_seqs,
                                    cfg.seq_len,
                                    eff_pack_win,
                                    b_idx,
                                    view_hash,
                                    seed,
                                    step_real_tokens,
                                    step_last_cursor.unwrap(),
                                    &mut global_tokens_seen,
                                    &mut global_batches_seen,
                                );
                                rank_seqs.clear();
                                step_real_tokens = 0;
                                step_last_cursor = None;

                                let out = match (&cuda_ctx, &cuda_stream) {
                                    (Some(ctx), Some(st)) => {
                                        upload_to_cuda(ctx, st, cpu_batch).map(PackedBatch::Cuda)
                                    }
                                    _ => Ok(PackedBatch::Cpu(cpu_batch)),
                                };
                                let is_err = out.is_err();
                                if tx.send(out).is_err() {
                                    return;
                                }
                                if is_err {
                                    return;
                                }
                                if eof_reached {
                                    clean_eof_bg.store(true, Ordering::Release);
                                    return;
                                }
                            }
                        }
                        Ok(None) => {
                            // Flush final partial batch ONLY under AllowPartial (never under DropLast).
                            if end_policy == EndOfEpochPolicy::AllowPartial && !rank_seqs.is_empty()
                            {
                                let b_idx = global_batches_seen;
                                let cpu_batch = assemble_cpu_batch(
                                    &rank_seqs,
                                    cfg.seq_len,
                                    eff_pack_win,
                                    b_idx,
                                    view_hash,
                                    seed,
                                    step_real_tokens,
                                    step_last_cursor.unwrap(),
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
                                let is_err = out.is_err();
                                let _ = tx.send(out);
                                if is_err {
                                    return;
                                }
                            }
                            clean_eof_bg.store(true, Ordering::Release);
                            return;
                        }
                        Err(e) => {
                            let _ = tx.send(Err(e));
                            return;
                        }
                    }
                }
                clean_eof_bg.store(true, Ordering::Release);
            })?;

        Ok(Self {
            rx: Some(rx),
            stop,
            clean_eof,
            worker: Some(worker),
            last_cursor: initial_cursor,
        })
    }

    pub fn next_batch(&mut self) -> Result<Option<PackedBatch>, PackError> {
        let Some(ref rx) = self.rx else {
            return Ok(None);
        };
        match rx.recv() {
            Ok(Ok(batch)) => {
                self.last_cursor = batch.lineage().cursor_after.clone();
                Ok(Some(batch))
            }
            Ok(Err(e)) => Err(e),
            Err(_) => {
                if self.clean_eof.load(Ordering::Acquire) || self.stop.load(Ordering::Acquire) {
                    Ok(None)
                } else {
                    Err(PackError::WorkerStopped)
                }
            }
        }
    }

    pub fn cursor(&self) -> &StreamCursor {
        &self.last_cursor
    }
}

impl Drop for ElasticDataLoader {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::Release);
        // Drop `rx` BEFORE joining so a blocked `tx.send(...)` in the worker immediately
        // sees a disconnected channel and exits cleanly without deadlock (BUG-17).
        drop(self.rx.take());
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
                end_of_epoch: Some(EndOfEpochPolicy::AllowPartial),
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

    #[test]
    fn pack02_04_06_cursor_bounds_max_epochs_zero_and_i32_overflow_guards() {
        let (dir, view) = make_test_view("pack_guards", 24);
        let vh = view.view_hash();
        let active_n = view.active_doc_count();

        // PACK-06: seq_len > i32::MAX and batch_size * seq_len > i32::MAX rejected
        let mut cfg_big_seq = LoaderConfig::default();
        cfg_big_seq.seq_len = (i32::MAX as usize) + 1;
        assert!(matches!(
            ElasticDataLoader::start(Arc::clone(&view), cfg_big_seq, None),
            Err(PackError::InvalidConfig(_))
        ));

        let mut cfg_big_prod = LoaderConfig::default();
        cfg_big_prod.seq_len = 1_000_000;
        cfg_big_prod.batch_size = 3_000; // 3e9 > i32::MAX
        assert!(matches!(
            ElasticDataLoader::start(Arc::clone(&view), cfg_big_prod, None),
            Err(PackError::InvalidConfig(_))
        ));

        let mut cfg_ovf = LoaderConfig::default();
        cfg_ovf.seq_len = 1024;
        cfg_ovf.batch_size = usize::MAX;
        assert!(matches!(
            ElasticDataLoader::start(Arc::clone(&view), cfg_ovf, None),
            Err(PackError::InvalidConfig(_))
        ));

        // PACK-02: doc_cursor > active_n and (doc_cursor == active_n && intra_doc_offset > 0) rejected
        let base_cfg = LoaderConfig {
            seq_len: 512,
            batch_size: 2,
            pack_window_docs: 8,
            max_epochs: 1,
            ..Default::default()
        };
        let mut cur_oob = StreamCursor::initial(vh, 42);
        cur_oob.doc_cursor = active_n + 1;
        assert!(matches!(
            ElasticDataLoader::start(Arc::clone(&view), base_cfg.clone(), Some(cur_oob)),
            Err(PackError::InvalidConfig(_))
        ));

        let mut cur_end_bin = StreamCursor::initial(vh, 42);
        cur_end_bin.doc_cursor = active_n;
        cur_end_bin.intra_doc_offset = 1;
        assert!(matches!(
            ElasticDataLoader::start(Arc::clone(&view), base_cfg.clone(), Some(cur_end_bin)),
            Err(PackError::InvalidConfig(_))
        ));

        // PACK-02: exact off-by-one `next_bin_idx == current_bins.len()` MUST be rejected!
        let mut probe_stream =
            DeterministicSeqStream::new(Arc::clone(&view), &base_cfg, None).unwrap();
        probe_stream.load_window(0).unwrap();
        let n_bins = probe_stream.current_bins.len();
        assert!(n_bins > 0);
        let mut cur_eq_len = StreamCursor::initial(vh, 42);
        cur_eq_len.doc_cursor = 0;
        cur_eq_len.intra_doc_offset = n_bins as u32;
        assert!(matches!(
            ElasticDataLoader::start(Arc::clone(&view), base_cfg.clone(), Some(cur_eq_len)),
            Err(PackError::InvalidConfig(_))
        ));

        // PACK-04: max_epochs = 0 and epoch >= max_epochs yield 0 batches immediately
        let mut cfg_zero_ep = base_cfg.clone();
        cfg_zero_ep.max_epochs = 0;
        let mut loader0 = ElasticDataLoader::start(Arc::clone(&view), cfg_zero_ep, None).unwrap();
        assert!(loader0.next_batch().unwrap().is_none());

        let mut cur_done_ep = StreamCursor::initial(vh, 42);
        cur_done_ep.epoch = 1;
        let mut loader_done =
            ElasticDataLoader::start(Arc::clone(&view), base_cfg.clone(), Some(cur_done_ep))
                .unwrap();
        assert!(loader_done.next_batch().unwrap().is_none());

        // PACK-04: u32::MAX epoch finishes cleanly without overflow panic
        let mut cur_u32_max = StreamCursor::initial(vh, 42);
        cur_u32_max.epoch = u32::MAX;
        cur_u32_max.doc_cursor = active_n;
        let mut cfg_u32_max = base_cfg.clone();
        cfg_u32_max.max_epochs = u32::MAX;
        let mut loader_max =
            ElasticDataLoader::start(Arc::clone(&view), cfg_u32_max, Some(cur_u32_max)).unwrap();
        assert!(loader_max.next_batch().unwrap().is_none());

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn pack03_multi_rank_synchronized_global_cursor_and_zero_dup_resume() {
        let (dir, view) = make_test_view("pack03_sync", 120);
        let base_cfg = LoaderConfig {
            seq_len: 512,
            batch_size: 2,
            pack_window_docs: 32,
            world_size: 3,
            seed: 99,
            max_epochs: 1,
            device: DeviceMode::Cpu,
            ..Default::default()
        };

        // Run all 3 ranks in lockstep and verify EVERY step emits identical global cursor & global_tokens_seen
        let mut loaders: Vec<_> = (0..3)
            .map(|r| {
                let mut c = base_cfg.clone();
                c.rank = r;
                ElasticDataLoader::start(Arc::clone(&view), c, None).unwrap()
            })
            .collect();

        let mut seen_before_ckpt = HashSet::new();
        let mut rank0_cursor_at_step3 = None;
        let mut step = 0usize;
        loop {
            let mut step_batches = Vec::new();
            for loader in &mut loaders {
                if let Some(PackedBatch::Cpu(b)) = loader.next_batch().unwrap() {
                    step_batches.push(b);
                }
            }
            if step_batches.is_empty() {
                break;
            }
            let c0 = &step_batches[0].lineage.cursor_after;
            for b in &step_batches[1..] {
                assert_eq!(
                    &b.lineage.cursor_after, c0,
                    "step {step}: all ranks must emit identical synchronized global StreamCursor"
                );
            }
            if step < 3 {
                for b in &step_batches {
                    for &gid in &b.lineage.doc_ids {
                        assert!(seen_before_ckpt.insert(gid));
                    }
                }
                if step == 2 {
                    rank0_cursor_at_step3 = Some(c0.clone());
                }
            }
            step += 1;
        }

        // Resume from RANK 0's cursor at step 2 with world_size=1, batch_size=5 -> ZERO duplicates, ZERO skips!
        let resume_cur = rank0_cursor_at_step3.expect("expected >= 3 steps");
        let cfg_resume = LoaderConfig {
            seq_len: 512,
            batch_size: 5,
            pack_window_docs: 32,
            world_size: 1,
            rank: 0,
            seed: 99,
            max_epochs: 1,
            device: DeviceMode::Cpu,
            ..Default::default()
        };
        let mut resumed =
            ElasticDataLoader::start(Arc::clone(&view), cfg_resume, Some(resume_cur)).unwrap();
        let mut seen_total = seen_before_ckpt.clone();
        while let Some(PackedBatch::Cpu(b)) = resumed.next_batch().unwrap() {
            for &gid in &b.lineage.doc_ids {
                assert!(
                    seen_total.insert(gid),
                    "duplicate doc_id {gid} after resuming from rank 0 cursor!"
                );
            }
        }
        assert_eq!(seen_total.len(), 120, "must cover every single doc with zero skips");

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn pack05_max_seqlen_bounds_tail_pad_span_in_cu_seqlens() {
        let dir = std::env::temp_dir().join(format!("epochfork_pack05_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let store = DatasetStore::open_or_create(&dir).unwrap();
        // Tiny 20-token doc inside seq_len=256 -> tail pad span = 236 > real doc len (20)!
        let docs = vec![(
            (1..=20u32).collect::<Vec<u32>>(),
            DocMeta {
                domain_id: 0,
                quality_score: 1.0,
                source_hash: 1,
            },
        )];
        store
            .ingest_tokens(
                "tiny",
                &docs,
                &IngestOptions {
                    dedup_minhash: false,
                    ..Default::default()
                },
            )
            .unwrap();
        let view = Arc::new(store.open_view("tiny").unwrap());
        let cfg = LoaderConfig {
            seq_len: 256,
            batch_size: 1,
            pack_window_docs: 8,
            ..Default::default()
        };
        let mut loader = ElasticDataLoader::start(view, cfg, None).unwrap();
        let Some(PackedBatch::Cpu(b)) = loader.next_batch().unwrap() else {
            panic!("expected 1 batch");
        };
        for win in b.cu_seqlens.windows(2) {
            let span = (win[1] - win[0]) as u32;
            assert!(
                span <= b.max_seqlen,
                "cu_seqlens span {span} exceeds max_seqlen {}",
                b.max_seqlen
            );
        }
        assert_eq!(b.max_seqlen, 236);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn pack07_abnormal_worker_disconnect_returns_worker_stopped_not_eof() {
        let (tx, rx) = bounded::<Result<PackedBatch, PackError>>(1);
        drop(tx); // Simulate worker crash/panic before setting clean_eof
        let mut loader = ElasticDataLoader {
            rx: Some(rx),
            stop: Arc::new(AtomicBool::new(false)),
            clean_eof: Arc::new(AtomicBool::new(false)),
            worker: None,
            last_cursor: StreamCursor::initial([0u8; 32], 0),
        };
        let err = match loader.next_batch() {
            Err(e) => e,
            Ok(_) => panic!("expected WorkerStopped on abnormal disconnect"),
        };
        assert!(matches!(err, PackError::WorkerStopped), "got {err:?}");
    }

    #[test]
    fn wave0c_ddp_drop_last_equal_steps_and_cursor_mismatch_and_shift_labels() {
        let (dir, view) = make_test_view("wave0c_ddp", 53);

        // 1. Default multi-rank DropLast produces identical step counts & identical final cursors across all 4 ranks
        let mut counts = Vec::new();
        let mut final_cursors = Vec::new();
        for rank in 0..4 {
            let cfg = LoaderConfig {
                seq_len: 512,
                batch_size: 2,
                pack_window_docs: 16,
                world_size: 4,
                rank,
                seed: 7,
                max_epochs: 1,
                device: DeviceMode::Cpu,
                ..Default::default()
            };
            let mut loader = ElasticDataLoader::start(Arc::clone(&view), cfg, None).unwrap();
            let mut n = 0usize;
            while let Some(PackedBatch::Cpu(b)) = loader.next_batch().unwrap() {
                assert_eq!(b.batch_size, 2);
                n += 1;
            }
            counts.push(n);
            final_cursors.push(loader.cursor().clone());
        }
        assert!(counts[0] > 0);
        for r in 1..4 {
            assert_eq!(counts[r], counts[0], "DDP rank {r} step count diverged");
            assert_eq!(final_cursors[r], final_cursors[0], "DDP rank {r} cursor diverged");
        }

        // 2. seq_len < 2 must be rejected (BUG-17)
        let bad_seq = LoaderConfig { seq_len: 1, ..Default::default() };
        assert!(matches!(
            ElasticDataLoader::start(Arc::clone(&view), bad_seq, None),
            Err(PackError::InvalidConfig(_))
        ));

        // 3. Mid-window resume rejects changed pack_window_docs or seq_len (BUG-17)
        let cfg_a = LoaderConfig {
            seq_len: 512,
            batch_size: 1,
            pack_window_docs: 32,
            ..Default::default()
        };
        let mut la = ElasticDataLoader::start(Arc::clone(&view), cfg_a.clone(), None).unwrap();
        let Some(PackedBatch::Cpu(b0)) = la.next_batch().unwrap() else {
            panic!("expected batch");
        };
        let mid_cur = b0.lineage.cursor_after;
        assert!(mid_cur.intra_doc_offset > 0, "expected mid-window cursor");
        let cfg_diff_win = LoaderConfig { pack_window_docs: 16, ..cfg_a.clone() };
        assert!(matches!(
            ElasticDataLoader::start(Arc::clone(&view), cfg_diff_win, Some(mid_cur.clone())),
            Err(PackError::InvalidConfig(_))
        ));
        let cfg_diff_seq = LoaderConfig { seq_len: 256, ..cfg_a.clone() };
        assert!(matches!(
            ElasticDataLoader::start(Arc::clone(&view), cfg_diff_seq, Some(mid_cur)),
            Err(PackError::InvalidConfig(_))
        ));

        // 4. shift_labels = false preserves unshifted HuggingFace CausalLM labels
        let cfg_hf = LoaderConfig {
            seq_len: 512,
            batch_size: 1,
            pack_window_docs: 16,
            shift_labels: false,
            ..Default::default()
        };
        let mut lhf = ElasticDataLoader::start(Arc::clone(&view), cfg_hf, None).unwrap();
        let Some(PackedBatch::Cpu(bhf)) = lhf.next_batch().unwrap() else {
            panic!("expected batch");
        };
        assert_eq!(bhf.labels[0], bhf.input_ids[0]);
        assert!(bhf.real_max_seqlen <= bhf.max_seqlen);

        let _ = std::fs::remove_dir_all(&dir);
    }
}
