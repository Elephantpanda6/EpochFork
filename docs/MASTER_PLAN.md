# EpochFork Flagship Master Plan (v0.1 → v2.0 Production Scale)

> **Grounded Baseline:** Built from a line-by-line audit of all **75 files / 25,154 LOC** in `epochfork` (`04f89e8` + `HANDOFF.md`), cross-referenced against the original architecture drafts and 2025–2026 frontier ML infrastructure (`ByteCheckpoint`, `DataStates-LLM`, `TorchTitan / PyTorch DCP`, `LitData`, `MosaicML StreamingDataset`, `Google Grain`, `ZipNN`, `veRL`, `OpenRLHF`).
>
> **Engineering Principle:** Never scale a 25k LOC foundation to a 120k+ LOC production engine on top of latent concurrency bugs or $O(N^2)$ / $O(\text{world\_size})$ bottlenecks. **Wave 0** eradicates every verified P0/P1 defect and enables hardware SIMD hashing first; **Waves 1–9** expand EpochFork into the unified production engine for AI training data, distributed delta checkpointing, post-training RL lineage, and autonomous forensics.

---

## 1. Strategic Positioning: The 8 Top-Notch Use Cases

Modern AI training infrastructure is split across five incompatible silos:
- **Dataloaders** (`LitData`, `MosaicML Streaming`, `Google Grain`) own token streams, not model/optimizer checkpoint deltas or forensic replay.
- **Distributed Checkpointers** (`ByteCheckpoint`, `DataStates-LLM`, `TorchTitan / PyTorch DCP`) own fast async tensor persistence & resharding, not MVCC dataset cursors, lossless temporal float deltas, or document-level blame.
- **Tensor Codecs** (`ZipNN`) compress static checkpoints, not temporal delta trajectories coupled to live training loops.
- **Post-Training RL Engines** (`veRL`, `OpenRLHF`) stitch together ad-hoc rollout buffers and weight syncs with fragile crash recovery and no cryptographic rollout-to-checkpoint lineage.
- **Experiment Trackers** (`W&B`, `MLflow`) plot scalar loss curves without deterministic replay bundles, MVCC document quarantine, or Silent Data Corruption (SDC) isolation.

**EpochFork's Core Moat — Atomic Tri-State Training Transactions:**
Every training step $t$ cryptographically binds three planes inside one native **Rust + Zig SIMD + CUDA** engine (zero-copy `PyO3` + `DLPack`):

$$\text{Step } t \equiv (\text{MVCC Dataset View} + \text{Hierarchical Elastic Cursor}) \;\Longleftrightarrow\; (\text{Parallelism-Agnostic Async Delta State}) \;\Longleftrightarrow\; (\text{BLAKE3-Chained Step / Rollout WAL})$$

### The 8 Flagship Use Cases

| # | Flagship Use Case | Why Existing Tools Fail | How EpochFork Excels Top-Notch |
|---|---|---|---|
| **1** | **Frontier LLM Pretraining** (`125M` → `70B+`, `1` → `512+` GPUs, FSDP2 / TP / PP / EP) | Python GIL stalls, 512× redundant cluster reads, `30–180s` `torch.save` pauses, TB-scale checkpoint bloat, broken resume on topology resize. | Metadata-first rank-filtered BFD packing (`>99.5%` density), GPU-side token unpack + `cuStreamWaitEvent` zero-sync ring, `<50 ms` Stage-1 async delta saves, parallelism-agnostic load-time resharding + lossless temporal deltas (`2×–5×` smaller). |
| **2** | **Mid-Training, Long-Context Extension (`32K–1M`) & Live Curriculum Annealing** | Changing domain mix or quarantining toxic docs forces epoch resets and repeats billions of seen tokens; Context Parallelism breaks standard packers. | Per-domain independent Feistel sub-streams + `mix_version` live re-weighting **with zero epoch rewind**; surgical quarantine skip-sets; built-in Context Parallelism (CP) zig-zag/striped Ring-Attention slicing and cross-chunk continuity without dropping boundary labels. |
| **3** | **Post-Training: Multi-Turn SFT, DPO/ORPO & RLVR/GRPO Reasoning Loops** | SFT needs per-token assistant loss masks; DPO/GRPO need atomic co-located prompt+completion groups; async RLVR suffers policy-staleness collapse and broken crash recovery between actor, ref-model, optimizer, and rollout queue. | Native SFT loss-mask bitmaps + HF/causal `shift_labels` toggle; atomic DPO/GRPO group packing; **Policy-Versioned Rollout Replay Buffer** coupling `(prompt_id, policy_ckpt_step, completion_tokens, ref_logprobs, verifier_reward, advantage, staleness)` with fast delta-weight sync to `vLLM`/`SGLang` and `blame`/`branch` for reward-hacking or KL explosions. |
| **4** | **Mixture-of-Experts (MoE) Training & Sparse Delta Persistence** | Router collapse & expert load imbalance silently ruin runs; cold/frozen experts waste checkpoint bandwidth; changing Expert Parallelism (EP) requires offline conversion scripts. | Dedicated MoE stability watchdogs (router entropy, load imbalance, token drop rate, z-loss); `IdenticalToBase` zero-byte skipping + CAS dedup for unchanged experts; native EP-aware sharded checkpointing & load-time resharding. |
| **5** | **Multimodal (VLM / Audio / Video) Native Columnar Training** | WebDataset `.tar` archives lack $O(1)$ random seek, MVCC branching, and token-aligned packing; storing media separately breaks lineage and cursor determinism. | `.epfk` v2 extensible columnar schema storing compressed variable-length binary media blobs (images, audio frames, video clips, VAE/ViT latents) alongside interleaved token spans, async pinned decode, and unified lineage. |
| **6** | **Preemptible Spot / Colab / Hybrid Workstation ↔ Cloud Training** | Spot VMs & Colab Pro+ preempt mid-epoch; HPC engines require Linux `io_uring` + Lustre; debugging a cloud spike locally on a Windows RTX workstation is painful. | First-class **Windows x64 + Linux x64 + ARM64 (`GH200`/`GB200`)**; direct S3/GCS/R2/HF byte-range streaming & multipart delta upload + full-duplex multiplexed Hub (TCP+TLS 1.3 & QUIC); 1-command `blame` bundle export from `H100`/`B200` to local `RTX 4060`. |
| **7** | **Autonomous Loss-Spike Forensics & Silent Data Corruption (SDC) Triage** | Distinguishing a poisoned batch from transient GPU Tensor Core SDC wastes days of cluster compute; manual `git bisect` over checkpoints is slow and ad-hoc. | Adaptive multi-signal watchdogs + per-rank divergence detection + automated **SDC vs. Toxic-Data Discriminator**: replays `step S-1` + exact micro-batch on a verified healthy GPU — reproduces → `replay_blame` + quarantine + `branch`; vanishes → flag hardware SDC, cordon node, auto-rollback. |
| **8** | **Cryptographic Data Governance, Compliance & Surgical Unlearning** | Copyright/PII takedowns or newly discovered eval leaks force full retraining because teams cannot prove which step first saw tainted documents. | End-to-end `BLAKE3` data-to-weight provenance; `epochfork unlearn --docs <ids>` locates the exact earliest WAL step touching any tainted doc in $O(\log N)$, mints a zero-copy clean MVCC view, and forks a clean checkpoint branch from `step - 1`. |

---

## 2. Verified Wave 0 Bug & Safety Ledger

Every defect below was verified line-by-line in the v0.1 codebase and is remediated in **Wave 0** with dedicated regression tests.

### 2.1 Critical (`P0`) Defects

| ID | Subsystem & Location | Verified Root Cause & Failure Mode | Fix & Regression Oracle |
|---|---|---|---|
| **BUG-01** | **Ckpt Base Re-Save Breaks Dependent Deltas** (`crates/epochfork-ckpt/src/engine.rs:744-757, 854, 992-998`, `manifest.rs:74-90`) | Re-saving Base step `0` overwrites `step_00000000.manifest.cbor` to point to `_r1.epckpt` without pinning `base_manifest_blake3`, breaking all dependent delta checkpoints permanently and leaking old `.epckpt` blobs. | Persist immutable `steps/manifests/{manifest_blake3}.manifest.cbor` + record `manifest_blake3`, `base_manifest_blake3`, `base_data_file` (`#[serde(default)]`). Resolve deltas via `base_manifest_blake3` first. |
| **BUG-02** | **CUDA Primary Context Stack Corruption on Drop** (`crates/epochfork-cuda/src/driver.rs:767-772`) | `CudaContextHandle::drop` calls `ContextGuard::enter(self)` right before `cuDevicePrimaryCtxRelease_v2(self.device)`, popping PyTorch's underlying active CUDA context off the thread stack when refcount hits 0. | Remove `ContextGuard::enter(self)` in `CudaContextHandle::drop`. |
| **BUG-03** | **Stale `epochfork_kernels.fatbin` Fails on `sm_100` & Runs Unpatched Kernels** (`kernels/cuda/src/pack_unpack.cu`, `colab/build_fatbin.py`, `crates/epochfork-cuda/src/kernels.rs:33`) | Pre-audit fatbin lacks `sm_100` cubin and `compute_90` PTX (`CUDA_ERROR_NO_BINARY_FOR_GPU` on B100/B200), lacks grid-stride loops & `n_docs==0` / leading-pad guards, and is not bundled in the Python wheel. | Rebuild on Colab G4 (`nvcc >= 12.8`) with `sm_75,80,89,90,100,120` + `compute_90`/`compute_120` PTX, drop `--use_fast_math`, emit `fatbin.manifest.json` SHA-256 provenance, bundle in wheel, enable `65_535` grid-stride & `n_docs==0` GPU pad fill. |
| **BUG-04** | **Inter-Stream CUDA Race on `CU_STREAM_NON_BLOCKING`** (`crates/epochfork-ckpt/src/engine.rs:648-678`, `driver.rs:600-610`, `python/epochfork/__init__.py:534-535`) | `AsyncCheckpointer` copy stream does not wait on external compute/NCCL streams via `cuStreamWaitEvent`, risking torn GPU snapshots. | Bind `cuStreamWaitEvent` and `record_event_on_raw_stream` in `driver.rs`; allow passing compute/NCCL streams into `save_async` for GPU-side synchronization. |
| **BUG-05** | **`dlpack_deleter` Runs Synchronous `cuMemFree_v2` Under Python GIL** (`crates/epochfork-py/src/dlpack.rs:114-122`, `driver.rs:1009-1015`) | Dropping each `TorchBatch` triggers 4× `cuMemFree_v2` under the GIL (4 full-device syncs/step, breaks CUDA Graphs, missing `catch_unwind` across FFI). | Wrap deleter in `catch_unwind`, offload CUDA free to async/background stream outside GIL, upgrade `__dlpack__` signature to DLPack v1.0 kwargs. |
| **BUG-06** | **DDP/FSDP Collective Deadlock & Cursor Divergence on Partial Final Batches** (`crates/epochfork-pack/src/lib.rs:640-745`) | When $1 \le R < \text{world\_size}$, lower ranks emit a 1-row batch and enter `AllReduce` while higher ranks exit (NCCL deadlock + divergent cursors). | Add `EndOfEpochPolicy::{DropLast, AllowPartial}` (defaulting to `DropLast` when `world_size > 1`), ensuring identical step count & cursor across every rank. |
| **BUG-07** | **Zero Multi-Process Locking on Checkpointer & WAL** (`crates/epochfork-ckpt/src/engine.rs:489`, `crates/epochfork-lineage/src/wal.rs:400`) | Concurrent writers clobber `.epckpt`, regress `HEAD.cbor`, break WAL BLAKE3 chains, or truncate live writes via `set_len`. | Add cross-platform RAII `FileLock` (`LockFileEx` on Windows, `flock` on Unix) acquired exclusively on checkpointer branch & WAL lockfiles. |
| **BUG-08** | **Manifest/`HEAD.cbor` Split-Brain Commit, Unauthenticated Manifest & Permanent Worker Poisoning** (`crates/epochfork-ckpt/src/engine.rs:514-586, 833-929`) | Step manifest publishes before `HEAD.cbor` is validated; manifests lack integrity hash over `metadata_json`/`cursor`/`tensors`; `load_manifest` lacks size cap, exact CBOR & field checks; `list_committed_steps` accepts non-canonical filenames. | Validate `HEAD.cbor` before writing step manifest; authenticate manifests via `manifest_blake3`; cap/validate `load_manifest`; enforce canonical `step_{:08}.manifest.cbor` + `.dedup()`; add `reset_error()`. |
| **BUG-09** | **Hub Missing Post-Auth Timeouts & `TCP_KEEPALIVE` → Permanent `409 Conflict` Deadlock & Pre-Auth DoS** (`crates/epochfork-net/src/hub.rs:356-397, 483-555, 844-857, 1405-1562`) | Silent worker drop holds `UploadTargetLock`, FD, and `conn_sem` forever; pre-auth idle sockets starve `max_connections`; client has zero connect/I/O timeouts. | Separate `pre_auth_sem`, set `TCP_NODELAY` & `TCP_KEEPALIVE` via `socket2`, enforce read/write/idle/connect timeouts, add TTL leases to `UploadTargetLock`. |
| **BUG-10** | **Hub Mid-Upload Error Floods Stream & Missing `StreamReset`/`UploadAbort`** (`crates/epochfork-net/src/hub.rs:980-1098, 1851-1903`, `proto.rs:24-40`) | Server sends up to 31 extra `Error(400)` frames for pipelined in-flight chunks, desynchronizing `HubClient`; local read abort leaves upload locked. | Add `MsgType::StreamReset`, track failed/aborted streams on server to suppress duplicate errors, send `StreamReset` on local client abort. |
| **BUG-11** | **WAL v2 Torn-Tail vs Bitrot Misclassification** (`crates/epochfork-lineage/src/wal.rs:158-249, 294-343, 409-414`) | Torn `>=8B` header at EOF bricks recovery, while bitrot in an intact-length final record is silently reclassified as torn tail and auto-truncated. | Fail closed (`CorruptInterior`) on intact-length payload CRC mismatch at EOF; allow recovery only for genuinely truncated/zero-filled EOF frames with quarantine `.bak` copy; validate `doc_ids.len() == doc_token_counts.len()`. |
| **BUG-12** | **`fs_atomic` Container PID-1 Restart Deadlock, `NAME_MAX` Overflow & Sync Bugs** (`crates/epochfork-core/src/fs_atomic.rs:17-121`) | PID 1 + `seq=0` collides after `SIGKILL` (`AlreadyExists`); temp suffix exceeds 255B `NAME_MAX`; Unix skips bare-path dir `fsync` & swallows `EIO`; Windows lacks `\\?\` long-path and `ERROR_USER_MAPPED_FILE (1224)` retry. | CSPRNG nonce + short temp names (`<=64B`), retry `AlreadyExists` up to 16×, Unix `fsync(".")` propagating `EIO`, Windows `\\?\` & `ERROR_USER_MAPPED_FILE` retry. |

### 2.2 High & Medium (`P1`/`P2`) Defects

- **BUG-13 (CUDA ELF64/Fatbin Validation):** Validate ELF64 `e_phoff`/`e_shoff` section/segment bounds, fatbin outer version & `entry_hdr_size >= 64`, and capture `CU_JIT_ERROR_LOG_BUFFER` in `crates/epochfork-cuda/src/driver.rs:363-453`.
- **BUG-14 (GPU Checksum & Varlen Guards):** Make `epfk_tensor_checksum_u32` canonical & grid-independent (`__launch_bounds__(256)` + warp shuffle over only `idx < n_u32`); guard `n_docs <= i32::MAX` in `kernels.rs`; guard null/overflow in `copy_raw_dtoh_async`; lift `ContextMismatch` on `CU_MEMHOSTALLOC_PORTABLE` buffers; guard `__restrict__` pointer aliasing.
- **BUG-15 (`.epfk` Integrity & I/O):** Enforce strictly monotonic non-overlapping blocks (kills 26 GB compression-bomb OOM), reject unhashed gaps, fix `verify_integrity` disk/memory TOCTOU, make `write_shard` atomic, verify existing shards on re-ingest, enforce uniform `tokenizer_hash` per view, validate `domain_weights` finite/non-negative, track `empty_docs_dropped`, unify `ShardIo` empty-slice bounds & Windows `\\?\` paths.
- **BUG-16 (MinHash LSH & Zig Math):** Precompute `(a, b)` once, switch to Mersenne prime $2^{61}-1$ (eliminates `mod 2^64` MSB correlation) with 32-bit token mixing, and verify exact per-candidate MinHash Jaccard in `store.rs` (eliminating cross-doc "Frankenstein" false positives).
- **BUG-17 (Packing & Cursor Semantics):** Bind optional `pack_window_docs` & `seq_len` into `StreamCursor`, preserve cross-chunk prediction targets & skip 1-token unsupervised chunks, reject `seq_len < 2`, add `shift_labels` toggle, track `real_max_seqlen` alongside flat `[B, T]` `max_seqlen`, include `labels`/`position_ids`/`cu_seqlens` in `batch_blake3`, drop `self.rx` before `worker.join()` with `Acquire`/`Release`.
- **BUG-18 (Lineage Ops, Ancestry & Watchdog):** Reject duplicate tensor names; resolve parent-branch ancestry in `load_manifest`/`list_committed_steps`/`restore_checkpoint`/`branch_run`/`bisect_engine`; fix `select_latest_step_records` `>=` retry boundary; scope branch view names by `{run_id}__{branch}` + hash suffix; roll back partial branch dirs; validate `override_lr`; verify `view_hash`, symmetric bundle size cap, Zstd checksum & loaded path components on `BlameBundle`; filter retries & verify endpoints in `bisect_engine`; fix `SpikeWatchdog` regime-shift lockout, scale-relative floors (compatible with `clip_grad_norm_(1.0)`), overflow-safe MAD, and WAL-replayed resume state.
- **BUG-19 (Net Cache, Auth & Protocol):** Pin active view shards in `LocalLruCache` (preventing self-eviction), preserve sibling PIDs' `.tmp` files & mtime LRU order, fix `digest_cache` TOCTOU & size cap, GC orphaned `.upload_*.part`, send `Error(401)` on wrong auth token, enforce monotonic `Frame.seq` & bounded `CreditGrant`, single-buffer `write_frame`, symlink-aware `ensure_contained_under`, configurable SNI & pulled manifest validation.
- **BUG-20 (PyTorch, PyO3 GIL, CLI & Colab):** Shared `OnceLock<Runtime>`, `GilReleaseGuard` on `Drop` (`DataLoader`/`HubClient`/`GpuKernels`), `py.allow_threads` on blocking ops, `cuPointerGetAttribute` validation, TransformerEngine FP8 `_extra_state` & 0-D `Tensor` `lr` & `torch.cuda.current_device()` & per-tensor device maps, weakref chainable/restorable `install_preemption_handler`, chunked deterministic `replay_blame` & safe quoting, CLI `SIGTERM` in `serve` + `--token-file` + context-free multi-GPU `hwinfo` + `open_existing` in `quarantine` + Windows `bisect` stderr, `build.rs` `linux-musl` + `OPT_LEVEL`, Colab fail-closed `rustup` & user Zig SHA pin & Linux `pytest`.

---

## 3. Efficiency & Systems Performance Engineering Blueprint

| Subsystem / Metric | v0.1 Audited Bottleneck | Target Production Architecture | Quantitative SLO Target |
|---|---|---|---|
| **Hashing (`BLAKE3`)** | `features = ["std", "pure"]` (~0.5 GB/s scalar). | Native SIMD (`SSE4.1`/`AVX2`/`AVX-512`/`NEON`) + `rayon` parallel tree hashing. | **15–40 GB/s** (**25×–60× faster**) |
| **Feistel Permutation** | 1.9 KB `blake3::Hasher` × 8–16 per doc (~600 ns/doc). | BLAKE3-keyed 4-round **Philox-4x32 / SipHash-1-3** + SIMD `permute_batch` (v1 compat retained). | **<5 ns/doc** (**>100× faster**) |
| **CRC32C** | Serial 1-stream `crc32q` (~8 GB/s). | 3-way parallel `crc32q` + `VPCLMULQDQ` folding + ARMv8 `crc32x`. | **35–60 GB/s** (**5×–7× faster**) |
| **Delta SIMD Codecs** | Narrow scattered stores, `Vec<u16>` copies + dummy zero buffers. | 4×-unrolled L2-tiled non-temporal (`vmovntdq`) Zig AVX2/AVX-512/NEON on raw `&[u8]`, covering `BF16`/`FP16`/`FP32`/`FP8`/`INT8`. | **>30 GB/s/socket** (**4×–8× faster**) |
| **MinHash & 13-Gram** | Inner-loop `mix64` + non-rolling $O(N \cdot k)$ FNV-1a. | True $O(N)$ `ntHash` rolling hash + AVX2/512 SuperMinHash + Rayon streaming. | **50×–100× faster** (>2 GB/s/node) |
| **BFD Sequence Packer** | Linear $O(N^2)$ bin scan + raw length waves. | $O(N \log B)$ segment-tree BFD + FLOP-balanced bin shuffling. | **100k docs <5 ms** |
| **1B-Doc / 10k-Shard View** | Eager 10k FDs (`EMFILE`) + `240 GB/node` RAM (`Vec<u64>`). | LRU FD pool (`<=256`), OS-shared `mmap` `DocIndex`, Roaring rank/select. | **<200 MB/rank** (**>150× RAM reduction**) |
| **Multi-Rank Disk I/O** | Zero block cache (100×) × all-ranks decode (512×) = **50,000×**. | Metadata-first rank-filtered BFD + S3-FIFO block cache + Windows IOCP / Linux `io_uring`. | **~1.05× I/O** (**~50,000× reduction**) |
| **DataLoader → GPU** | 24 B/tok (`3×i64`), per-batch `cuMemHostAlloc` + `cuMemFree_v2` sync. | Compact `u16`/`u20`/`u32` + persistent 3-slot ring → GPU unpack → `cuStreamWaitEvent` → DLPack v1.0. | **6×–12× less PCIe**, **0 syncs/step** |
| **Stage-1 Ckpt Stall & RAM** | `260.7 ms` stall on 109M G4; **7× peak RAM** (~686 GB at 7B). | Persistent `PinnedSlabPool` + `cuStreamWaitEvent` + disk/`mmap` L2-tiled base diff + tied-weight dedup. | **<25 ms** (125M), **<150 ms** (7B), **constant `--arena-mb` RAM** |
| **Stage-2 Ckpt & Restore** | Single-thread Zstd (`350 MB/s`), 5–6× Python restore copies. | Rayon multi-threaded Zstd/LZ4 + direct in-place streaming GPU restore (`0×` extra VRAM). | **4–12 GB/s** (**15×–30× faster**) |
| **WAL Seek & Append** | Full-file RAM load + blocking `sync_data` per step. | 64 MiB segments + sparse `.epidx` step index + async group-commit writer. | **$O(\log N)$ (<2 ms at 1M steps)**, **<5 µs/step** |
| **Hub & Cloud Transfer** | Stop-and-wait 512 KiB (~10 MB/s WAN), inline HoL blocking. | Full-duplex pipelined TLS 1.3 + optional QUIC, native S3/GCS/R2 range/multipart, wire CAS & WAL delta. | **>1 GB/s LAN / >500 MB/s WAN** |

---

## 4. Target Production Codebase Architecture (~115k–145k LOC)

```mermaid
flowchart TB
    subgraph L0["Layer 0: Native SIMD & GPU Kernels (~16k LOC)"]
        K_X64["kernels/cpu-x64 (Zig: baseline, v3 AVX2, v4 AVX-512)"]
        K_ARM["kernels/cpu-arm64 (Zig: aarch64 NEON, SVE2, CRC32)"]
        K_CUDA["kernels/cuda (CUDA C++: multi-SM fatbin sm_75..120)"]
    end

    subgraph L1["Layer 1: Core, Storage I/O & CUDA Runtime (~18k LOC)"]
        Core["epochfork-core (Cursor v2, Fast Feistel, fs_atomic, FileLock)"]
        IO["epochfork-io (Win IOCP, io_uring/preadv, mmap, S3-FIFO Cache)"]
        Cuda["epochfork-cuda (nvcuda/libcuda, PinnedSlab, MemPool, IPC, Graphs)"]
    end

    subgraph L2["Layer 2: Versioned Storage, Cloud & Ingest (~20k LOC)"]
        Store["epochfork-store (.epfk v2 Columnar+Multimodal, MVCC Roaring, GC)"]
        Obj["epochfork-objstore (S3, GCS, R2, Azure, HF Hub Range + Multipart)"]
        Ingest["epochfork-ingest (Parquet, Arrow, WebDataset, JSONL, Megatron, Dedup)"]
    end

    subgraph L3["Layer 3: Data Plane, Curriculum & RLVR (~18k LOC)"]
        Pack["epochfork-pack (Metadata-First BFD, SFT Masks, CP Zig-Zag, GPU Ring)"]
        Curr["epochfork-curriculum (Per-Domain Feistel, Live Mixing, Zero-Rewind Quarantine)"]
        RL["epochfork-rl (GRPO/DPO/RLVR Rollout Buffer, Policy Lineage, vLLM/SGLang Sync)"]
    end

    subgraph L4["Layer 4: Distributed Checkpointing & Codecs (~22k LOC)"]
        Codec["epochfork-codec (CAS Blobs, BF16/FP16/FP32/FP8/INT8, SafeTensors, GGUF)"]
        Ckpt["epochfork-ckpt (Streaming L2-Tiled Delta, Pinned Arena, In-Place GPU Restore)"]
        DistCkpt["epochfork-dist-ckpt (FSDP2/TP/PP/CP/EP Sharded Ckpt + Load-Time Resharding)"]
    end

    subgraph L5["Layer 5: Lineage, Autonomous Forensics & Governance (~14k LOC)"]
        Lineage["epochfork-lineage (Segmented Indexed WAL, Branch, Bisect, Blame, Unlearn)"]
        Forensics["epochfork-forensics (Adaptive/MoE/RL Watchdogs, SDC Discriminator, .epbundle v2)"]
    end

    subgraph L6["Layer 6: Network, Telemetry, CLI, Python & Adapters (~28k LOC)"]
        Net["epochfork-net (Full-Duplex TLS 1.3 + QUIC, Wire CAS, RBAC, mTLS Hub)"]
        Tel["epochfork-telemetry (Prometheus, OTel, Ratatui TUI + Web Forensic Explorer)"]
        CLI["epochfork-cli (Unified Operator CLI + doctor/bench/unlearn/sdc-check)"]
        Py["epochfork-py + python/epochfork (PyO3, DLPack v1.0, FSDP2/DCP/HF/TRL/veRL)"]
    end

    L0 --> L1
    L1 --> L2
    L1 --> L3
    L2 --> L3
    L1 --> L4
    L2 --> L4
    L3 --> L5
    L4 --> L5
    L2 --> L6
    L4 --> L6
    L5 --> L6
```

### Target Crate & Component Map

| Layer / Component | Est. LOC | Responsibilities |
|---|---:|---|
| `kernels/cpu-x64` (Zig) | ~6,500 | `baseline`/`v3`/`v4` L2-tiled non-temporal `BF16`/`FP16`/`FP32`/`FP8`/`INT8` delta codecs, 3-way+`VPCLMULQDQ` CRC32C, `ntHash`+SuperMinHash, $O(N \log B)$ segtree BFD, batched Philox PRP. |
| `kernels/cpu-arm64` (Zig) | ~4,000 | `aarch64` NEON + SVE2 + ARMv8 CRC32 parity for NVIDIA `GH200`/`GB200`, AWS Graviton, Apple Silicon. |
| `kernels/cuda` (CUDA C++) | ~5,500 | Vectorized `uint4` `u16`/`u20`/`u32` unpack, shared-mem `cu_seqlens` varlen + CP zig-zag + SFT masks, `BF16`/`FP16`/`FP32`/`FP8` delta + warp zero-skip, canonical GPU checksum, fatbin `sm_75..120` + provenance manifest. |
| `crates/epochfork-core` | ~4,500 | Deterministic CBOR `StreamCursor` v2, fast Philox-Feistel + hierarchical weighted PRP, hardened `fs_atomic`, `FileLock`, `path_safety`, hardware-SIMD `blake3`. |
| `crates/epochfork-io` | ~6,500 | Real Windows IOCP (`GetQueuedCompletionStatusEx`), Linux `io_uring` + `preadv` fallback, shared `mmap` indexes, LRU FD pool, S3-FIFO block cache + `ZSTD_DCtx` pool. |
| `crates/epochfork-cuda` | ~7,000 | Dynamic `nvcuda.dll`/`libcuda.so`, `CudaStream::from_raw_borrowed`, `cuStreamWaitEvent`, `PinnedSlabPool`, `cuMemAllocAsync`/`cuMemFreeAsync`, multi-GPU peer/IPC, CUDA Graph safety, hardened ELF64/fatbin parser. |
| `crates/epochfork-store` | ~8,000 | `.epfk` v2 (Header/Index/BlockTable CRC, binary Merkle tree, SFT masks, DPO/GRPO groups, multimodal binary blobs, v1 compat), MVCC Roaring rank/select, refcounted GC. |
| `crates/epochfork-objstore` | ~6,000 | S3/GCS/R2/Azure/HF Hub coalesced async Range-GET, process-safe local NVMe tiered LRU cache, parallel multipart delta upload. |
| `crates/epochfork-ingest` | ~6,500 | Streaming Parquet/Arrow, WebDataset, JSONL/Zstd, HF Hub, Megatron `.bin/.idx` ingest; SuperMinHash+Jaccard dedup & 13-gram contamination gate. |
| `crates/epochfork-pack` | ~7,500 | Metadata-first rank-filtered BFD, FLOP-balanced bin ordering, `EndOfEpochPolicy`, SFT loss masks + `shift_labels`, long-doc continuity, CP zig-zag/striped slicing, 3-slot GPU unpack ring. |
| `crates/epochfork-curriculum` | ~4,500 | Per-domain independent Feistel sub-streams, live `mix_version` annealing without epoch reset, zero-rewind quarantine skip-sets. |
| `crates/epochfork-rl` | ~6,000 | Atomic RLVR/GRPO/DPO/PPO rollout replay buffer & WAL, policy-version & staleness lineage, delta-weight push to `vLLM`/`SGLang`, reward-hacking/KL blame. |
| `crates/epochfork-codec` | ~7,500 | CAS blob store, tied-weight dedup, `IdenticalToBase` 0-byte skip, `BF16`/`FP16`/`FP32`/`FP8`/`INT8` delta codecs, optional quantized optimizer-state tier, streaming SafeTensors & GGUF import/export. |
| `crates/epochfork-ckpt` | ~8,000 | Streaming L2-tiled base-diff (constant `--arena-mb` RAM), persistent pinned shadow arena, Rayon multi-threaded Zstd/LZ4, authenticated manifests, cross-branch delta ancestry, compaction/GC, direct in-place GPU restore. |
| `crates/epochfork-dist-ckpt` | ~7,000 | Parallelism-agnostic `DeviceMesh` `(dp,tp,pp,cp,ep)` sharded checkpointing, 2-phase barriered global commit, automatic load-time resharding, MoE expert resharding, LoRA branches. |
| `crates/epochfork-lineage` | ~6,500 | 64 MiB segmented `EPWALv2` + `.epidx` sparse step index + async group-commit + OS locks + strict torn-EOF recovery; `branch`, `bisect`, `blame`, `unlearn`. |
| `crates/epochfork-forensics` | ~7,500 | Adaptive EWMA/detrended multi-signal watchdogs (loss, grad, MoE router, attention logits, update ratios, RL KL/entropy), per-rank divergence & automated SDC vs. Toxic-Data discriminator, `.epbundle` v2. |
| `crates/epochfork-net` | ~9,500 | Full-duplex pipelined TCP+TLS 1.3 + optional QUIC, wire CAS dedup & incremental WAL sync, multi-tenant RBAC + mTLS + reloadable CA certs + TTL upload leases. |
| `crates/epochfork-telemetry` | ~6,500 | Prometheus `/metrics`, OpenTelemetry OTLP, `/healthz`/`/readyz`, Ratatui TUI + optional embedded Web Forensic Explorer. |
| `crates/epochfork-cli` | ~4,500 | Complete CLI (`ingest`, `view`, `quarantine`, `unlearn`, `ckpt`, `verify-wal`, `log`, `branch`, `blame`, `bisect`, `sdc-check`, `serve`, `sync-push`, `sync-pull`, `tui`, `bench`, `doctor`, `hwinfo`) + `--json` + `--token-file` + `SIGTERM`. |
| `epochfork-py` + `python/` | ~9,500 | GIL-free PyO3 + DLPack v1.0, shared Tokio runtime, TE FP8 & 0-D `lr` & multi-device safe `Checkpointer`, bundled fatbin wheel, and adapters (`fsdp2`, `dcp`, `torchtitan`, `megatron`, `hf_trainer`, `trl`, `verl`, `deepspeed`, `lightning`). |
| Verification & Benchmarks | ~8,000+ | `proptest`, deterministic `failpoints`, `cargo-fuzz`, `compute-sanitizer`, differential SIMD/GPU tests, `125M`–`7B` pretraining + SFT + GRPO + preemption + SDC suites. |

---

## 5. Phased Execution Roadmap (Waves 0 → 9)

- **Wave 0 (Critical Bug Eradication, SIMD Hashing & Fatbin Refresh):** Fix all `BUG-01`..`BUG-20`, enable hardware SIMD `blake3`, rebuild `epochfork_kernels.fatbin` (`sm_75..120` + `compute_90`/`compute_120` PTX) + `fatbin.manifest.json` on ephemeral Colab G4, bundle fatbin in wheel, unlock `CUDA-07`/`CUDA-08` guards.
- **Wave 1 (Compute, SIMD & Zero-Sync CUDA Runtime):** L2-tiled non-temporal Zig AVX2/AVX-512 + ARM64 NEON/SVE2 codecs, 3-way+`VPCLMULQDQ` CRC32C, `ntHash`+SuperMinHash, $O(N \log B)$ segtree BFD, Philox PRP, `PinnedSlabPool`, `cuMemAllocAsync`, vectorized `uint4` GPU unpack & `BF16`/`FP16`/`FP32`/`FP8` delta kernels, DLPack v1.0.
- **Wave 2 (Scale-Out `epochfork-io`, `.epfk` v2 & Zero-Amplification Packing):** Real Windows IOCP & Linux `io_uring`, LRU FD pool, shared `mmap` index, S3-FIFO block cache, metadata-first rank-filtered BFD, 3-slot zero-sync GPU unpack ring, SFT masks + CP zig-zag slicing.
- **Wave 3 (Bounded-RAM Streaming Async Checkpointer & Codec Plane):** `epochfork-codec` CAS store, tied-weight dedup, `IdenticalToBase`, SafeTensors/GGUF streaming I/O, disk/`mmap`-streamed L2-tiled base diff (`<= arena_mb` RAM), Rayon Zstd/LZ4, direct in-place GPU restore (`<25 ms` 125M G4 stall).
- **Wave 4 (Parallelism-Agnostic Distributed Checkpointing & Resharding):** `DeviceMesh` `(dp,tp,pp,cp,ep)` sharded checkpoints, 2-phase barriered commit, automatic load-time resharding, MoE expert resharding, LoRA branches, PyTorch DCP / FSDP2 / TorchTitan / Megatron adapters.
- **Wave 5 (Live Curriculum, Multimodal Columns & Streaming Ingest / Cloud Object Store):** Per-domain Feistel & `mix_version` annealing without epoch reset, zero-rewind quarantine skip-sets, Parquet/Arrow/WebDataset/HF/Megatron streaming ingest, multimodal binary columns, direct S3/GCS/R2/Azure range-GET & multipart upload.
- **Wave 6 (Post-Training RLVR / GRPO / DPO Engine):** Atomic rollout replay buffer & policy-versioned WAL, staleness gating, `vLLM`/`SGLang` delta weight sync, RL blame/branch, `trl`/`verl` adapters.
- **Wave 7 (Segmented Indexed WAL, Autonomous Forensics, SDC Triage & Governance):** 64 MiB segmented WAL + `.epidx`, group-commit writer, adaptive multi-signal MoE/RL watchdogs, automated SDC vs. Toxic-Data discriminator, `epochfork unlearn`, `.epbundle` v2.
- **Wave 8 (10–100 Gbps Full-Duplex Hub TLS 1.3 + QUIC, Wire CAS & Multi-Tenant Security):** Full-duplex pipelined TCP+TLS 1.3 + QUIC, wire CAS dedup, incremental WAL sync, RBAC/mTLS/reloadable CA certs/TTL leases.
- **Wave 9 (Observability, TUI/Web Explorer, Ecosystem Adapters & Frontier Benchmarks):** Prometheus/OTel, Ratatui TUI + Web Forensic Explorer, complete CLI, `hf_trainer`/`deepspeed`/`lightning` adapters, `125M`–`7B` Colab `G4`/`H100` benchmark report, multi-arch wheels & public `README.md`.

---

## 6. Continuous Bug-Prevention & Verification Discipline

1. **Differential Compute Oracles:** Scalar vs. AVX2 vs. AVX-512 vs. ARM64 vs. CUDA bit-exact tests across edge lengths and IEEE-754 corners (`±0.0`, subnormals, `±Inf`, `NaN`, power-of-2 crossings).
2. **Deterministic Crash-Injection (`failpoints`):** Randomized mid-write truncation tests on every atomic boundary in `.epfk`, `.epckpt`, `HEAD.cbor`, `BRANCH.cbor`, and `EPWALv2`.
3. **Structured Fuzzing (`cargo-fuzz`):** Continuous fuzzing of untrusted binary parsers (`.epfk`, `EPWALv2`, `EFN1`, `BlameBundle`, ELF64/fatbin validator).
4. **Sanitizers & GPU Checkers:** `RUSTFLAGS="-D warnings"`, `compute-sanitizer --tool memcheck` & `--tool racecheck`, `pytest` under both `python` and `python -O`, and CI SHA-256 provenance verification of `epochfork_kernels.fatbin`.
5. **Windows Low-RAM Host Guardrail:** Serialize all local builds/tests with `-j1` (`zig build test -j1`, `cargo test ... -j1`, `maturin develop --release --uv -j 1`) and use ephemeral zero-idle Colab `G4`/`H100` runs for fatbin builds and large-GPU benchmarks.
