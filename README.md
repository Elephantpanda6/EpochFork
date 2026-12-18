# EpochFork

**Git-style time-travel data engine, elastic exact-once sequence packer, sub-second ordered-float delta checkpointer, and cryptographic training-lineage forensics platform for LLM, MoE, and RL post-training workloads.**

[![CI](https://github.com/Elephantpanda6/EpochFork/actions/workflows/ci.yml/badge.svg)](https://github.com/Elephantpanda6/EpochFork/actions/workflows/ci.yml)
[![Workspace](https://img.shields.io/badge/Rust_Workspace-18_Crates-orange)](#workspace-map-18-acyclic-crates)
[![Zig SIMD](https://img.shields.io/badge/Zig_0.17.1-AVX2_%7C_AVX--512_%7C_NEON_%7C_SVE2-f7a41d)](#hardware-acceleration-architecture)
[![CUDA](https://img.shields.io/badge/CUDA_13.0-sm__75..sm__120_%2B_PTX-76b900)](#hardware-acceleration-architecture)
[![Python Adapters](https://img.shields.io/badge/Python_Adapters-10_Native_%2B_Zero--Dep-3776ab)](#use-case-10-drop-in-integrations-across-10-pytorch--llm--rl-frameworks)
[![Verified](https://img.shields.io/badge/Verified-221_Rust_%7C_17_Zig_%7C_50_Pytest-brightgreen)](#verified-test-matrix-colab-gpu--github-actions-ci)
[![License](https://img.shields.io/badge/License-MIT_OR_Apache--2.0-blue)](#license)

---

## Table of Contents

- [Full-System Architecture — Everything Working Together](#full-system-architecture--everything-working-together)
- [Use Cases Deep Dive](#use-cases-deep-dive)
  - [Use Case 1: Elastic, Exact-Once Data Loading & Preemption-Proof Sequence Packing](#use-case-1-elastic-exact-once-data-loading--preemption-proof-sequence-packing)
  - [Use Case 2: Live Curriculum Reweighting, Zero-Copy Quarantine & MVCC Dataset Views](#use-case-2-live-curriculum-reweighting-zero-copy-quarantine--mvcc-dataset-views)
  - [Use Case 3: Sub-Second Lossless Ordered-Float Delta Checkpointing & CAS Deduplication](#use-case-3-sub-second-lossless-ordered-float-delta-checkpointing--cas-deduplication)
  - [Use Case 4: 5D Distributed Checkpointing, Two-Phase Commit & Topology-Agnostic Resharding](#use-case-4-5d-distributed-checkpointing-two-phase-commit--topology-agnostic-resharding)
  - [Use Case 5: Automated Loss-Spike Forensics, `replay_blame`, `bisect`, & Hardware SDC vs. Toxic-Data Triage](#use-case-5-automated-loss-spike-forensics-replay_blame-bisect--hardware-sdc-vs-toxic-data-triage)
  - [Use Case 6: Cryptographic Surgical Unlearning (GDPR / Copyright / Poisoning Rollback)](#use-case-6-cryptographic-surgical-unlearning-gdpr--copyright--poisoning-rollback)
  - [Use Case 7: RL Post-Training (GRPO / DPO / ORPO / PPO / RLVR) & Delta Weight Sync to vLLM / SGLang](#use-case-7-rl-post-training-grpo--dpo--orpo--ppo--rlvr--delta-weight-sync-to-vllm--sglang)
  - [Use Case 8: Streaming Ingestion, Contamination Gating, Cloud Object Storage & TLS 1.3 Hub Sync](#use-case-8-streaming-ingestion-contamination-gating-cloud-object-storage--tls-13-hub-sync)
  - [Use Case 9: Production Observability, Live TUI & Symmetric Failpoint / Differential A/B Debugging](#use-case-9-production-observability-live-tui--symmetric-failpoint--differential-ab-debugging)
  - [Use Case 10: Drop-In Integrations Across 10 PyTorch / LLM / RL Frameworks](#use-case-10-drop-in-integrations-across-10-pytorch--llm--rl-frameworks)
- [Hardware Acceleration Architecture](#hardware-acceleration-architecture)
- [Workspace Map (18 Acyclic Crates)](#workspace-map-18-acyclic-crates)
- [CLI Reference](#cli-reference)
- [Quick Start & Build Commands](#quick-start--build-commands)
- [Verified Test Matrix (Colab GPU + GitHub Actions CI)](#verified-test-matrix-colab-gpu--github-actions-ci)
- [Documentation](#documentation)
- [License](#license)

---

## Full-System Architecture — Everything Working Together

EpochFork replaces a fragile stack of ad-hoc dataloaders, blocking `.pt` checkpointers, manual spike debugging scripts, and separate RL sync bridges with **one cohesive, cryptographically verifiable engine** organized into five interacting planes:

```mermaid
flowchart TD
    subgraph P1["1. Ingestion, Deduplication and Cloud/NVMe Storage Plane"]
        RAW["Raw Corpora (JSONL / WebDataset TAR / Megatron .bin+.idx / EPCOL)"]
        ING["epochfork-ingest (ntHash Contamination Gate + SuperMinHash Dedup)"]
        OBJ["epochfork-objstore (Pure-Rust SigV4 + Coalesced TLS Range-GET + NVMe Tiered Cache)"]
        IO["epochfork-io (S3-FIFO Block Cache + Zstd DCTX Pool + LRU FD Pool)"]
        STORE["epochfork-store (.epfk v1/v2 Shards + CRC32C + BLAKE3 Merkle + Roaring MVCC Views)"]
        RAW --> ING
        ING --> STORE
        OBJ --> IO
        IO --> STORE
    end

    subgraph P2["2. Live Curriculum, Bijective Shuffling and Sequence Packing Plane"]
        CURR["epochfork-curriculum (Linear/Cosine/Stepped Annealing + Roaring Quarantine Skip-Set)"]
        PRP["epochfork-core (4-Round Philox-Feistel PRP + Hierarchical Weighted PRP)"]
        PACK["epochfork-pack (O(N log B) SegTree BFD + ZigZag/Striped Context Parallelism + Batch Ring)"]
        PYDLP["epochfork-py (PyO3 + Zero-Copy DLPack GPU Tensor Handoff)"]
        STORE --> CURR
        CURR --> PRP
        PRP --> PACK
        PACK --> PYDLP
    end

    subgraph P3["3. Training, RL Post-Training and Lossless Delta Checkpointing Plane"]
        TRAIN["PyTorch / LLM / MoE / RL Loop (10 Lazy Adapters: FSDP2, DCP, TorchTitan, Megatron, HF, TRL, veRL, DeepSpeed, Lightning)"]
        RL["epochfork-rl (GRPO/DPO/ORPO/PPO/RLVR Replay Buffer + EPRLW WAL + DeltaWeightSyncChannel)"]
        VLLM["Inference Fleet (vLLM / SGLang Workers via vllm_sync)"]
        CUDA["epochfork-cuda (Zero-SDK Driver API + Pinned Slab & Device Ring Pools + Multi-SM CUDA Fatbins)"]
        CODEC["epochfork-codec (7-Dtype Ordered-Float Delta + EPQ8 Quantizer + EPCAS + SafeTensors v1 / GGUF v3)"]
        CKPT["epochfork-ckpt (Async v1 + L2-Tiled Streaming CAS Checkpointer + Compaction & GC)"]
        DIST["epochfork-dist-ckpt (5D DeviceMesh DP/TP/PP/CP/EP + 2PC Barrier + Exact N-D Resharder + LoRA)"]
        PYDLP --> TRAIN
        TRAIN <--> RL
        RL <--> VLLM
        TRAIN --> CUDA
        CUDA --> CODEC
        CODEC --> CKPT
        CKPT --> DIST
    end

    subgraph P4["4. Cryptographic Lineage, Forensics and Time-Travel Plane"]
        WAL["epochfork-lineage (BLAKE3 EPWALv2 + .epidx O(log N) Seek + branch / bisect / surgical unlearn)"]
        FOR["epochfork-forensics (10-Signal Watchdog + Cross-Rank Divergence + SDC vs Toxic-Data Triage + .epbundle v2)"]
        TRAIN --> WAL
        WAL --> FOR
        CKPT --> WAL
        FOR -->|"Toxic Data Quarantine & Rollback"| CURR
        WAL -->|"Zero-Copy Branch / Unlearn"| STORE
    end

    subgraph P5["5. Multi-Cluster Sync, Observability and Operator Control Plane"]
        NET["epochfork-net (TLS 1.3 Hub + EFN2 Full-Duplex Mux + Wire CAS Dedup + Multi-Tenant RBAC)"]
        TEL["epochfork-telemetry (Prometheus /metrics + OTLP JSON + ANSI TUI + HTTP Web Forensic Explorer)"]
        CLI["epochfork-cli (20 Commands: hwinfo, doctor, ingest, view, unlearn, log, sdc-check, tui, bench, serve, sync, branch, blame, bisect)"]
        DBG["Symmetric Debug Engine (epochfork-core::debug + epochfork.debug: Failpoints, Diag Ring, DifferentialOracle)"]
        DIST <--> NET
        STORE <--> NET
        WAL --> TEL
        FOR --> TEL
        DBG --> TEL
        CLI --> STORE
        CLI --> WAL
        CLI --> FOR
        CLI --> NET
        CLI --> DBG
    end
```

### How the Five Planes Connect
1. **Plane 1 (Ingest & Storage):** Corpora enter via `epochfork-ingest` (filtered against benchmark contamination via rolling `ntHash` and deduplicated via `SuperMinHash`) into immutable `.epfk` v1/v2 shards with CRC32C and BLAKE3 Merkle roots, backed by `epochfork-io` (S3-FIFO + Zstd pools) and `epochfork-objstore` (S3/GCS/R2 SigV4 + NVMe cache).
2. **Plane 2 (Curriculum & Packing):** `epochfork-curriculum` applies live annealing schedules and Roaring quarantine masks on top of `epochfork-core`'s $O(1)$ bijective Philox-Feistel PRP; `epochfork-pack` packs sequences in $O(N \log B)$ with FlashAttention `cu_seqlens` and hands GPU tensors directly to PyTorch via zero-copy DLPack (`epochfork-py`).
3. **Plane 3 (Training, RL & Delta Checkpointing):** Your existing training or RL stack hooks in through 10 zero-dep adapters. `epochfork-cuda` snapshots tensors asynchronously through pinned slabs and device rings into `epochfork-codec` (7-dtype ordered-float delta + CAS dedup), persisted by `epochfork-ckpt` and coordinated across 5D meshes with exact load-time resharding by `epochfork-dist-ckpt`. RL rollouts flow through `epochfork-rl` with sparse delta weight sync to vLLM/SGLang.
4. **Plane 4 (Lineage, Forensics & Time-Travel):** Every micro-batch's exact `doc_ids`, token counts, loss, grad-norm, and checkpoint pointer are chained in `EPWALv2` (`epochfork-lineage`). When anomalies occur, `epochfork-forensics` isolates Hardware SDC vs. Toxic Data, exports self-contained `.epbundle` v2 bundles, and feeds quarantine/unlearn decisions cleanly back into Plane 1 & Plane 2.
5. **Plane 5 (Sync, Observability & Control):** `epochfork-net` syncs datasets and checkpoints across clusters over authenticated TLS 1.3 (`EFN2` mux + wire CAS dedup + RBAC), while `epochfork-telemetry`, `epochfork-cli`, and symmetric Rust/Python failpoints provide full operator control and A/B debugging.

---

## Use Cases Deep Dive

Each section below explains **the production pain point**, **how EpochFork solves it**, **a workflow diagram**, **ready-to-run Python or CLI snippets**, and **verified measurements**.

---

### Use Case 1: Elastic, Exact-Once Data Loading & Preemption-Proof Sequence Packing

**The Problem:**
During long LLM runs on spot/preemptible GPU clusters, nodes fail or scale elastically (e.g., resuming an 8-GPU job on 16 GPUs, or changing micro-batch size). Conventional dataloaders either drop unseen documents, train on duplicates, restart the epoch from scratch, or waste 15–30% of compute on padding tokens.

**How EpochFork Works:**
- **Bijective $O(1)$ Shuffling:** `FastFeistelPermutation` (4-round Philox-Feistel keyed by `(view_hash, epoch, seed)`) computes the exact shuffled index of any document in $O(1)$ time with zero shuffle-index RAM.
- **Elastic Cursor:** A compact CBOR `StreamCursor` (stored atomically inside every checkpoint) captures exact logical position (`epoch`, `doc_cursor`, `global_tokens_seen`, `view_hash`). Resuming with any new `(world_size, rank, batch_size)` partitions remaining documents deterministically with **0 skips and 0 duplicates**.
- **$O(N \log B)$ Packing + Context Parallelism:** `SegmentTreeBfdPacker` achieves ~98–99% token density, emits FlashAttention-ready `cu_seqlens` and reset `position_ids`, supports `ZigZag` and `Striped` Context Parallelism sharding, and reuses pre-allocated `PersistentBatchRing` buffers before zero-copy DLPack transfer to PyTorch.

```mermaid
flowchart LR
    V["MVCC View (.epfk Shards)"] --> PRP["4-Round Philox-Feistel PRP (O(1) Bijection)"]
    PRP --> META["Metadata-First Window Planner (Lengths Only)"]
    META --> BFD["SegmentTreeBfdPacker (O(N log B) Best-Fit Decreasing)"]
    BFD --> CP["Context Parallel Sharding (ZigZag / Striped)"]
    CP --> RING["PersistentBatchRing (Zero-Alloc Buffer Reuse)"]
    RING --> DLP["Zero-Copy DLPack Tensor Handoff (input_ids, labels, position_ids, cu_seqlens)"]
```

```mermaid
sequenceDiagram
    participant W1 as Worker Run 1 (world_size=1, batch_size=4)
    participant CK as Checkpointer (Cursor + Weights)
    participant W2R0 as Resumed Rank 0 (world_size=2, batch_size=2)
    participant W2R1 as Resumed Rank 1 (world_size=2, batch_size=2)

    W1->>W1: Train steps 0..2 (12 unique docs seen)
    W1->>CK: save_async(step=2, cursor_bytes) + flush()
    Note over W1: Hard SIGKILL (rc = -9) mid-epoch!
    W2R0->>CK: restore(step=2) -> exact cursor_bytes
    W2R1->>CK: restore(step=2) -> exact cursor_bytes
    W2R0->>W2R0: Elastic rank 0 consumes disjoint even partition
    W2R1->>W2R1: Elastic rank 1 consumes disjoint odd partition
    Note over W2R0,W2R1: Combined = 12 pre + 84 post = 96/96 exact unique docs (0 skips, 0 dups)
```

```python
import epochfork

# 1. Start deterministic GPU dataloader (zero-copy DLPack tensors)
loader = epochfork.DataLoader(
    store_root="/mnt/store",
    view_name="train@v1",
    seq_len=2048,
    batch_size=4,
    device="cuda:0",
    rank=0,
    world_size=1,
    prefetch_batches=3,
)

for step, batch in enumerate(loader):
    assert batch.input_ids.data_ptr() == batch.input_ids_ptr  # zero-copy GPU memory
    # Save batch.cursor_bytes inside your checkpoint for exact elastic resume
    saved_cursor = batch.cursor_bytes
    break

# 2. Resume after preemption on DIFFERENT world_size=2, batch_size=2
resumed_rank0 = epochfork.DataLoader(
    store_root="/mnt/store",
    view_name="train@v1",
    seq_len=2048,
    batch_size=2,
    device="cuda:0",
    rank=0,
    world_size=2,
    cursor_bytes=saved_cursor,
    end_of_epoch="allow_partial",
)
```

**Verified on NVIDIA L4 (`colab_waves1_9_validation_report.json`):** `98.9%` packing density, `42,683 tok/s` on 109.5M Llama BF16, and live `SIGKILL` (`rc=-9`) mid-epoch elastic resume yielding `96/96` exact unique documents (`0` skips, `0` duplicates).

---

### Use Case 2: Live Curriculum Reweighting, Zero-Copy Quarantine & MVCC Dataset Views

**The Problem:**
Modern pretraining shifts domain mixtures over time (e.g., ramping up code and math during late-stage annealing) and discovers toxic or corrupted documents mid-run. Traditionally, changing mixture ratios or dropping bad documents requires rebuilding multi-terabyte shards or losing your place in every domain's epoch.

**How EpochFork Works:**
- **Zero-Rewind Domain Reweighting:** `HierarchicalWeightedPrp` maintains an independent `DomainCursorState` (`epoch`, `position`) per domain. When `AnnealingSchedule` (`Constant`, `Linear`, `Cosine`, or `Stepped`) updates mixture weights at step $t$, `mix_version` increments and sampling ratios shift smoothly **without rewinding a single domain's cursor**.
- **Zero-Copy Quarantine & MVCC Views:** `QuarantineSkipSet` (backed by 64-bit `RoaringTreemap`) and `RoaringRankSelectIndex` let you derive a new immutable MVCC dataset view (`train@v1` -> `train@v2_clean`) excluding toxic document IDs in milliseconds without rewriting a single shard byte.

```mermaid
flowchart LR
    SHARDS["Immutable .epfk v2 Shards (Zero Rewrite)"] --> MVCC["MVCC View Manifest + RoaringRankSelectIndex"]
    QUAR["QuarantineSkipSet (64-bit RoaringTreemap)"] -->|"O(1) Skip Excluded Docs"| MIX["LiveCurriculumMixer"]
    SCHED["AnnealingSchedule (Constant / Linear / Cosine / Stepped)"] -->|"Exact Endpoint Weights"| MIX
    MVCC --> MIX
    MIX --> HPRP["HierarchicalWeightedPrp (Per-Domain Independent Cursors)"]
    HPRP --> OUT["Deterministic Mixed Doc Stream (No Epoch Rewind)"]
```

```bash
# Inspect an existing MVCC view (active docs, shard Merkle roots, view BLAKE3 hash)
epochfork view --store /mnt/store --view train@v1 --json

# Create a zero-copy derived MVCC view quarantining suspect documents (0 shard bytes copied)
epochfork quarantine \
  --store /mnt/store \
  --from train@v1 \
  --name train@v2_clean \
  --docs 10482,55109,99123
```

---

### Use Case 3: Sub-Second Lossless Ordered-Float Delta Checkpointing & CAS Deduplication

**The Problem:**
Saving full BF16/FP32 weights + AdamW optimizer states via `torch.save` stalls training for seconds to minutes per checkpoint and consumes massive storage, because consecutive training steps change weights by tiny floating-point deltas—which standard raw compression cannot exploit across IEEE-754 sign/exponent bit boundaries.

**How EpochFork Works:**
1. **Async Non-Blocking Capture:** Stage 1 issues GPU-side `cuStreamWaitEvent` + D2H copy into pre-allocated pinned RAM slabs (`PinnedSlabPool`) without host-blocking `cudaStreamSynchronize`, returning immediately to the training loop.
2. **Ordered-Float Byte-Plane Delta Codec (`epochfork-codec`):** Transforms IEEE-754 floats (`BF16`, `FP16`, `FP32`, `FP8 E4M3/E5M2`, plus `INT8`/`U8`) into order-preserving integers, subtracts the base step, applies ZigZag encoding, and transposes bytes into high/low planes. Because small weight updates rarely change the upper byte, **~99.9% of BF16 high-byte delta planes collapse to zero** before Zstd compression.
3. **L2-Tiled CAS & Tied-Weight Dedup (`epochfork-ckpt::streaming`):** Splits large tensors into L2-cache-friendly tiles, skips unchanged tiles (`IdenticalToBase`, 0 bytes), deduplicates tied weights (e.g., `lm_head.weight` == `tok_emb.weight`), stores tiles in content-addressed `EPCAS\x01` blobs, and publishes manifests atomically with full BLAKE3 integrity verification. Optional `EPQ8` blockwise 8-bit quantization compresses FP32 optimizer states even further.

```mermaid
flowchart LR
    GPU["GPU Weights + Optimizer State"] -->|"cuStreamWaitEvent + Async D2H"| PIN["PinnedSlabPool (Host Pinned RAM)"]
    PIN --> TIED["Tied-Weight Dedup + L2 Tile Slicer"]
    TIED -->|"Identical Tile"| ZERO["IdenticalToBase (0 Bytes Stored)"]
    TIED -->|"Changed Tile"| OF["Ordered-Float Transform + Delta + ZigZag + Byte-Plane Split"]
    OF -->|"99.9% Zero High-Byte Plane"| ZSTD["Zstd Compression"]
    ZSTD --> CAS["EPCAS Content-Addressed Blob Store + BLAKE3 Digest"]
    ZERO --> MAN["Atomic Step Manifest Publish (Bit-Exact Verified Restore)"]
    CAS --> MAN
```

```python
import epochfork

with epochfork.Checkpointer(
    root_dir="/mnt/ckpts",
    run_id="llama_run",
    branch="main",
    base_interval=5,
    zstd_level=3,
    pinned_tile_mb=128,
) as ckptr:
    ckptr.install_preemption_handler()  # weakref-safe SIGTERM/SIGINT flush flag

    # Non-blocking GPU->Pinned snapshot; background Zig AVX-512/AVX2 + Zstd delta encode
    stall_ms = ckptr.save_async(
        step=100,
        model=model,
        optimizer=optimizer,
        cursor_bytes=batch.cursor_bytes,
    )
    manifest = ckptr.flush()

    # Bit-exact BLAKE3-verified restore on any device
    restored = ckptr.restore(100, model, optimizer, device="cuda:0", restore_rng=True)
```

**Verified 109.53M Llama BF16 Benchmark on NVIDIA L4 (`benchmarks/colab_waves1_9_validation_report.json`):**

| Method | Stored Scope | Size (MB) | Ratio vs. Raw | Bit-Exact Restore |
| :--- | :--- | :---: | :---: | :---: |
| `torch.save` | Model + AdamW | 626.84 MB | 1.07x | Yes |
| `safetensors` | Weights only (no optimizer, no tied weights) | 208.92 MB | — | Weights only |
| **EpochFork Base** | Model + AdamW + RNG + Cursor | 406.02 MB | **1.66x** | **Yes (BLAKE3 verified)** |
| **EpochFork Delta** | Model + AdamW + RNG + Cursor | **315.77 MB** | **2.13x** | **Yes (BLAKE3 verified)** |

*CUDA v1 vs. Zig AVX-512 BF16 kernel parity on NVIDIA L4: `99.90%` high-byte zero collapse, `0.53 ms` GPU encode+decode for 524K BF16 elements, bit-identical output.*

---

### Use Case 4: 5D Distributed Checkpointing, Two-Phase Commit & Topology-Agnostic Resharding

**The Problem:**
Large models train across 5D parallelism (`DP × TP × PP × CP × EP` for MoE). If one rank fails mid-save, the checkpoint directory is left half-written and unusable. Worse, if you want to resume a `TP=2, PP=2` checkpoint on `TP=4, PP=1` (or change MoE `EP=2` to `EP=4`), traditional rank-indexed checkpoints break.

**How EpochFork Works:**
- **5D `DeviceMesh` + All-or-Nothing 2PC (`epochfork-dist-ckpt`):** `TwoPhaseCommitCoordinator` collects cryptographic rank votes (`Phase 1`) before atomically publishing the global step commit (`Phase 2`). If any rank crashes or times out, the previous global checkpoint remains completely intact.
- **Exact N-D Load-Time Resharding:** `plan_reshard` and `execute_reshard` compute exact hyper-rectangle intersections between saved `TensorShardSpec` slices and target topology slices (validating zero gaps and zero overlaps), reconstructing bit-exact target shards across arbitrary TP/PP/FSDP/MoE EP reconfigurations.
- **Ecosystem Interop & LoRA Branches:** Built-in `LoRaDeltaBranch` stores lightweight adapter forks on top of frozen bases, while zero-dependency streaming **SafeTensors v1** and **GGUF v3** readers/writers (`epochfork-codec`) allow direct import/export without external libraries.

```mermaid
flowchart TD
    MESH["5D Source Mesh (DP / TP / PP / CP / EP)"] --> P1["Phase 1: Parallel Per-Rank Shard Write to CAS + Rank Vote"]
    P1 --> BAR["TwoPhaseCommitCoordinator (All-or-Nothing Barrier)"]
    BAR -->|"All Ranks Verified"| P2["Phase 2: Atomic Global Commit Manifest"]
    BAR -->|"Any Rank Fails"| ABORT["Clean Abort (Prior Global Step Intact)"]
    P2 --> PLAN["plan_reshard (Exact N-D Slice Intersection + Gap/Overlap Check)"]
    PLAN --> EXEC["execute_reshard (Arbitrary Target Topology: e.g. TP2xPP2 -> TP4xPP1 or MoE EP2 -> EP4)"]
    P2 --> INTEROP["Zero-Dep Streaming Export (SafeTensors v1 / GGUF v3 / LoRaDeltaBranch)"]
```

```python
from epochfork.adapters import FSDP2CheckpointerAdapter, FSDP2Config

# Save on 4-rank FSDP2 topology with 2PC barrier, reshard seamlessly to 2 ranks on load
adapter = FSDP2CheckpointerAdapter(FSDP2Config(world_size=4, rank=0))
# Or plug directly into PyTorch Distributed Checkpoint (DCP):
# from epochfork.adapters import EpochForkStorageWriter, EpochForkStorageReader
```

---

### Use Case 5: Automated Loss-Spike Forensics, `replay_blame`, `bisect`, & Hardware SDC vs. Toxic-Data Triage

**The Problem:**
When loss or gradient norms explode at step 42,000 of a multi-node run, engineers face two costly mysteries: *(1)* Did a silently malfunctioning GPU (**Silent Data Corruption / SDC**) corrupt activations, or did a **toxic document** poison the batch? *(2)* Which exact document or step introduced the regression?

**How EpochFork Works:**
1. **BLAKE3-Chained Lineage WAL (`EPWALv2` + `.epidx`):** Every micro-batch's exact `doc_ids`, token counts, loss, grad-norm, and checkpoint reference are cryptographically chained with $O(\log N)$ step seek and automatic torn-tail crash recovery.
2. **10-Signal Watchdog & Cross-Rank Divergence (`epochfork-forensics`):** Monitors LLM loss/grad-norm, MoE expert routing load imbalance, and RL KL/reward collapse using detrended MAD statistics; `detect_rank_divergence` pinpoints outlier ranks and nodes.
3. **Automated SDC vs. Toxic-Data Discriminator:** Exports a tiny self-contained `.epbundle` v2 artifact (suspect docs + provenance + checksums) and replays the suspect micro-batch on a healthy canary GPU:
   - **Spike vanishes & checksum differs -> `HardwareSdc`:** Cordon the faulty GPU node and resume from the pre-spike checkpoint.
   - **Spike reproduces -> `ToxicData`:** Run `epochfork.replay_blame` (even on a single local workstation GPU like an RTX 4060!) to score every document in the batch individually by per-doc gradient L2 norm & loss, ranking the exact culprit `doc_id` #1 and printing the exact `epochfork branch --drop-docs` recovery command.
4. **Git-Style `bisect`:** Binary-search committed checkpoints in $O(\log S)$ steps (`epochfork bisect` / `epochfork.bisect_run`) to isolate the exact step a capability regression started.

```mermaid
sequenceDiagram
    participant TR as Training Loop
    participant WAL as EPWALv2 + .epidx (BLAKE3 Chain)
    participant WD as 10-Signal Watchdog + Rank Divergence
    participant BND as .epbundle v2 Artifact
    participant SDC as SdcDiscriminator (Healthy Canary GPU)
    participant OP as Operator / Auto-Recovery

    TR->>WAL: Log micro-batch (step, doc_ids, loss, grad_norm, checksum)
    TR->>WD: Observe metrics (LLM / MoE / RL signals)
    WD-->>BND: Anomaly detected -> export self-contained .epbundle v2
    BND->>SDC: Replay suspect step from pre-spike checkpoint on healthy GPU
    alt Spike disappears and checksum differs
        SDC-->>OP: Verdict = HardwareSdc (cordon suspect node, resume clean ckpt)
    else Spike reproduces on healthy GPU
        SDC-->>OP: Verdict = ToxicData -> run replay_blame per-doc gradient ranking
        OP->>WAL: epochfork branch --from-step pre_ckpt --drop-docs culprit_id
    end
```

```bash
# 1. Inspect recent BLAKE3-verified lineage steps from EPWALv2 or v1 WAL
epochfork log --ckpt-root /mnt/ckpts --run llama70b --branch main --limit 25

# 2. Discriminate Hardware SDC vs. Toxic Data from an exported .epbundle v2
epochfork sdc-check --bundle /mnt/forensics/step_12450.epbundle --json

# 3. Git-style O(log N) bisect across committed checkpoints to pinpoint a regression
epochfork bisect \
  --ckpt-root /mnt/ckpts --run llama70b --branch main \
  --good-step 1000 --bad-step 12450 \
  --eval-cmd "python3 eval_probe.py --step {step}"
```

```python
import epochfork

# Replay a cluster spike bundle on a single local GPU to rank culprit docs #1..#N
result = epochfork.replay_blame(
    bundle_path="spike_g4.epbundle",
    model_builder=build_model,
    device="cuda:0",
)
print("Top culprit doc_id:", result["top_culprit_doc_id"])
print("Suggested fix:", result["suggested_branch_cmd"])
```

**Verified on NVIDIA L4 (`colab_waves1_9_validation_report.json`):** MAD watchdog caught injected toxic `doc_id=55` at step `20` (`loss=1.2812` vs median `0.3984`), TLS 1.3 Hub synced the pre-spike checkpoint (`step=18`), and `replay_blame` ranked `doc_id=55` **#1**.

---

### Use Case 6: Cryptographic Surgical Unlearning (GDPR / Copyright / Poisoning Rollback)

**The Problem:**
When a legal takedown, GDPR deletion request, or delayed poisoning discovery identifies tainted document IDs after thousands of training steps, teams need a **verifiable audit trail** proving exactly when those documents first entered training and a clean rollback point guaranteed never to have seen them.

**How EpochFork Works:**
- `plan_surgical_unlearn` scans the BLAKE3-verified `EPWALv2` (using `.epidx`) or v1 WAL to locate the exact earliest step $t^*$ at which any requested `doc_id` appeared, verifies the WAL head digest, and selects the latest committed checkpoint strictly `< t*`.
- `execute_surgical_unlearn` creates a zero-copy derived MVCC dataset view quarantining all tainted document IDs and atomically forks a clean branch from the verified pre-taint checkpoint—supporting `--dry-run` inspection before mutating any state.

```mermaid
flowchart LR
    DOCS["Tainted Doc IDs (GDPR / Copyright / Poisoning)"] --> SCAN["EPWALv2 .epidx Verified Scan (BLAKE3 Head Digest)"]
    SCAN --> TSTAR["Earliest Tainted Step t*"]
    TSTAR --> CKPT["Latest Committed Checkpoint Strictly < t*"]
    DOCS --> QVIEW["Zero-Copy Quarantine MVCC View (Roaring Excluded)"]
    CKPT --> FORK["Atomic branch_run -> Clean Branch + UnlearnPlan Audit Receipt"]
    QVIEW --> FORK
```

```bash
# Dry-run first to inspect earliest tainted step, rollback target, and WAL BLAKE3 digest
epochfork unlearn \
  --ckpt-root /mnt/ckpts --store /mnt/store \
  --run llama70b --from-branch main --new-branch gdpr_clean_v2 \
  --view mix@v3 --docs 10482,99123 --dry-run --json

# Execute surgical unlearning (creates quarantine view + atomic rollback branch)
epochfork unlearn \
  --ckpt-root /mnt/ckpts --store /mnt/store \
  --run llama70b --from-branch main --new-branch gdpr_clean_v2 \
  --view mix@v3 --docs 10482,99123
```

---

### Use Case 7: RL Post-Training (GRPO / DPO / ORPO / PPO / RLVR) & Delta Weight Sync to vLLM / SGLang

**The Problem:**
Asynchronous RL post-training (GRPO, PPO, RLVR) couples inference rollout fleets (`vLLM`/`SGLang`) with training workers. Without strict policy-version tracking, stale rollouts destabilize KL divergence, reward hacking goes undiagnosed, and broadcasting full model weights to inference workers every step bottlenecks iteration latency.

**How EpochFork Works:**
- **Policy-Versioned Replay & Rollout WAL (`epochfork-rl`):** `PolicyReplayBuffer` enforces staleness windows and KL-divergence gates, performs exact GRPO group advantage normalization, and persists rollouts to a CRC/BLAKE3-verified `EPRLW\x01` WAL.
- **RL Blame Forensics:** `diagnose_rl_anomaly` inspects rollout groups, reward distributions, and KL spikes to separate reward hacking, entropy collapse, and stale-policy drift.
- **Delta Weight Sync (`DeltaWeightSyncChannel` & `vllm_sync`):** Computes compressed/sparse delta packets relative to the last synced policy version and streams chunked weight updates to inference workers with atomic version bumps.

```mermaid
flowchart LR
    INF["vLLM / SGLang Inference Workers (Policy v_k)"] -->|"Rollouts + Logprobs + Rewards"| WAL["EPRLW Rollout WAL + PolicyReplayBuffer"]
    WAL -->|"Staleness Gate + KL Gate + GRPO Norm"| TRN["RL Trainer Step (TRL / veRL / Custom)"]
    TRN -->|"Updated Weights (Policy v_k+1)"| SYNC["DeltaWeightSyncChannel (Sparse / Delta Diff Packets)"]
    SYNC -->|"Chunked Low-Bandwidth Sync"| INF
    WAL --> BLAME["diagnose_rl_anomaly (Reward Hacking / Entropy Collapse / Staleness)"]
```

```python
from epochfork.adapters import (
    VerlAdapterConfig,
    VerlRolloutLineageAdapter,
    VllmSglangWeightSync,
    WeightSyncConfig,
    DryRunWeightSyncTransport,
)

# 1. Track policy-versioned RL rollouts with staleness & KL alerts
rl_adapter = VerlRolloutLineageAdapter(VerlAdapterConfig(max_policy_lag=2, max_kl=0.25))

# 2. Stream compressed/sparse delta weight updates to vLLM/SGLang workers
sync = VllmSglangWeightSync(
    WeightSyncConfig(sparsity_threshold=1e-4, chunk_bytes=1 << 20),
    transport=DryRunWeightSyncTransport(),
)
```

---

### Use Case 8: Streaming Ingestion, Contamination Gating, Cloud Object Storage & TLS 1.3 Hub Sync

**The Problem:**
Training pipelines often pull terabytes of raw corpora in heterogeneous formats (JSONL, WebDataset TAR, Megatron `.bin`/`.idx`), need fast benchmark-contamination checks before writing shards, read remotely from S3/GCS/R2 with high latency, and transfer checkpoints securely between cloud training clusters and local debug workstations.

**How EpochFork Works:**
- **Streaming Ingest (`epochfork-ingest`):** Zero-dependency readers for JSONL (plain & Zstd), WebDataset TAR, Megatron `.bin`/`.idx`, and `EPCOL` feed an $O(N)$ rolling `ntHash` **contamination gate** and early-exit `SuperMinHash` near-deduplicator directly into `.epfk` v1/v2 shards.
- **Cloud Object Storage (`epochfork-objstore` + `epochfork-io`):** Pure-Rust SHA-256/HMAC/AWS **SigV4** signing, coalesced HTTP/1.1 + `tokio-rustls` Range-GETs, multipart uploads, an `NvmeTieredCache`, and S3-FIFO block caching (`epochfork-io`).
- **Secure Multi-Cluster Hub (`epochfork-net` v1 + v2):** Authenticated TLS 1.3 Hub with certificate fingerprint pinning, resumable push/pull, `EFN2` full-duplex out-of-order multiplexing, wire-level CAS deduplication (`CasHasBatch` presence bitmaps skip already-present blobs), multi-tenant RBAC, and atomic hot-reloadable TLS cert stores.

```mermaid
flowchart LR
    SRC["JSONL / WebDataset TAR / Megatron .bin+.idx / EPCOL"] --> GATE["NtHashRolling Contamination Gate + SuperMinHash Dedup"]
    GATE --> SHARD[".epfk v1/v2 Shards"]
    SHARD <--> OBJ["epochfork-objstore (Pure-Rust SigV4 + Coalesced Range-GET + NVMe Cache)"]
    SHARD <--> HUB["epochfork-net TLS 1.3 Hub (EFN2 Full-Duplex Mux + Wire CAS Dedup + RBAC)"]
    HUB <--> EDGE["Remote Cluster or Local Debug Workstation"]
```

```bash
# Stream-ingest a corpus with MinHash dedup into .epfk v2 shards
epochfork ingest --input /data/corpus.jsonl.zst --format jsonl --store /mnt/store --view train@v1 --v2 --dedup-minhash

# Serve an authenticated TLS 1.3 Hub (prints CERT_BLAKE3_FINGERPRINT for pinning)
epochfork serve --bind 0.0.0.0:9443 --store /mnt/store --ckpt-root /mnt/ckpts --token-file /run/secrets/hub.tok

# Resumable push/pull of checkpoints or dataset views with certificate pinning
epochfork sync-push --addr hub.internal:9443 --fingerprint <HEX> --token-file /run/secrets/hub.tok \
  --ckpt-root /mnt/ckpts --run llama70b --branch main --step 12450
```

---

### Use Case 9: Production Observability, Live TUI & Symmetric Failpoint / Differential A/B Debugging

**The Problem:**
Distributed storage, SIMD kernels, and GPU checkpoint engines are notoriously hard to debug when subtle bit-level bugs or crash-recovery races occur only under rare disk-full, network-drop, or hardware-backend conditions.

**How EpochFork Works:**
- **Zero-Overhead Symmetric Debug Controls (`epochfork-core::debug` + `epochfork.debug`):** Shared across Rust and Python via environment variables (`EPOCHFORK_DEBUG`, `EPOCHFORK_BACKEND`, `EPOCHFORK_INVARIANT_MODE`, `EPOCHFORK_FAILPOINT`, `EPOCHFORK_DIAG_RING`).
- **Deterministic Fault Injection:** 27+ Rust failpoints and 24 Python adapter failpoints support `err:<msg>`, `panic:<msg>`, `delay_ms:<ms>`, and `after:<n>:<action>` countdowns to deterministically test crash-recovery and rollback safety.
- **Differential A/B Debugging:** Force `EPOCHFORK_BACKEND=scalar` or `cpu` and compare against SIMD/GPU via `epochfork bench --json` or Python's `DifferentialOracle` (bit-exact or `rtol`/`atol`).
- **Built-In Telemetry (`epochfork-telemetry`):** Lock-free atomic metrics exported as Prometheus 0.0.4 `/metrics`, pure-Rust OTLP JSON, a live ANSI terminal dashboard (`epochfork tui`), and an embedded HTTP Web Forensic Explorer (`/healthz`, `/readyz`, `/api/diagnostics`, `/api/snapshot`).

```mermaid
flowchart LR
    ENV["EPOCHFORK_* Controls (DEBUG / BACKEND / INVARIANT_MODE / FAILPOINT)"] --> CORE["epochfork-core::debug + epochfork.debug (Diag Ring + DifferentialOracle)"]
    CORE --> PROM["Prometheus /metrics + OTLP JSON Exporter"]
    CORE --> TUI["ANSI Terminal Dashboard (epochfork tui)"]
    CORE --> WEB["Embedded HTTP Web Forensic Explorer (/api/diagnostics, /api/snapshot)"]
    CORE --> DOC["Context-Free Diagnostics (epochfork doctor / diag-dump / bench)"]
```

```bash
# Context-free health check (never touches CUDA contexts or creates missing dirs)
EPOCHFORK_BACKEND=cpu epochfork doctor --json

# Bit-exact A/B kernel parity check: scalar reference vs active SIMD tier
EPOCHFORK_BACKEND=scalar epochfork bench --elems 262144 --iters 8 --json
EPOCHFORK_BACKEND=auto   epochfork bench --elems 262144 --iters 8 --json

# Render live ANSI telemetry dashboard (displays armed failpoints banner)
epochfork tui --run llama70b --branch main --step 12450 --loss 1.852 --grad-norm 0.64 --width 88
```

```python
from epochfork.debug import BackendOverride, DifferentialOracle, FailpointAction, InvariantMode, debug_scope, failpoint

with debug_scope(trace=("vllm_sync", "verl"), backend=BackendOverride.CPU_FALLBACK, invariant_mode=InvariantMode.STRICT):
    with failpoint("vllm_sync.delta.compute", FailpointAction.from_spec("after:2:err:transient_sync")):
        # Hits 1 and 2 succeed; hit 3 deterministically raises FailpointError
        pass

oracle = DifferentialOracle(reference_fn=ref_fn, candidate_fn=cand_fn, bit_exact=True)
report = oracle.assert_equivalent(sample_input)
```

---

### Use Case 10: Drop-In Integrations Across 10 PyTorch / LLM / RL Frameworks

All 10 adapters under [`python/epochfork/adapters/`](python/epochfork/adapters/) are **lazy-loaded**, automatically accelerate hot paths through the native Rust/Zig/CUDA PyO3 extension (`epochfork._native`) when installed (verifiable via `.using_native`), and fall back transparently to **100% pure Python** (`EPOCHFORK_ADAPTER_BACKEND=python` or without a compiled wheel) requiring **zero third-party ML libraries at import time** for fast CPU-only CI testing:

| # | Adapter Module | Primary Exports | Target Ecosystem |
| :-: | :--- | :--- | :--- |
| 1 | `epochfork.adapters.fsdp2` | `FSDP2Config`, `FSDP2CheckpointerAdapter`, `TensorShardSpec` | PyTorch FSDP2 / DTensor sharded save, 2PC barrier & reshard |
| 2 | `epochfork.adapters.dcp` | `DcpStorageConfig`, `EpochForkStorageWriter`, `EpochForkStorageReader` | PyTorch Distributed Checkpoint (`torch.distributed.checkpoint`) |
| 3 | `epochfork.adapters.torchtitan` | `TorchTitanConfig`, `TorchTitanIntegration`, `OnlineMadWatchdog` | TorchTitan elastic training, checkpoints & MAD spike watchdog |
| 4 | `epochfork.adapters.megatron` | `MegatronMeshConfig`, `MegatronAdapter`, `MegatronIndexedDatasetBridge`, `PipelineStageCheckpointCoordinator` | Megatron-LM 4D mesh, `.bin`/`.idx` bridge & PP stage commit |
| 5 | `epochfork.adapters.hf_trainer` | `HfTrainerAdapterConfig`, `EpochForkHfDataset`, `EpochForkTrainerCallback` | HuggingFace `Trainer` (`shift_labels=False` + blame export) |
| 6 | `epochfork.adapters.trl` | `TrlAdapterConfig`, `TrlSftDpoGrpoAdapter`, `SftPackedSample`, `DpoPairBatch`, `GrpoGroupBatch` | TRL SFT loss-mask bitmaps, DPO pairs & GRPO group packing |
| 7 | `epochfork.adapters.verl` | `VerlAdapterConfig`, `VerlRolloutLineageAdapter`, `RolloutRecord`, `RolloutAlert` | veRL policy-versioned rollout lineage, staleness & KL guards |
| 8 | `epochfork.adapters.vllm_sync` | `WeightSyncConfig`, `VllmSglangWeightSync`, `WeightDeltaPacket` | vLLM / SGLang sparse/delta chunked weight synchronization |
| 9 | `epochfork.adapters.deepspeed` | `DeepSpeedZeroConfig`, `DeepSpeedZeroAdapter`, `ZeroPartitionMeta` | DeepSpeed ZeRO-1/2/3 capture, consolidate & repartition |
| 10 | `epochfork.adapters.lightning` | `LightningAdapterConfig`, `EpochForkLightningCheckpointIO`, `EpochForkLightningCallback` | PyTorch Lightning `CheckpointIO`, preemption flush & lineage |

---

## Hardware Acceleration Architecture

EpochFork isolates every ISA into separate compilation units so high-tier instructions (AVX-512, SVE2) can never leak into lower-tier CPUs, while CUDA loads prebuilt multi-SM fatbins directly via the NVIDIA Driver API (`libcuda.so.1` / `nvcuda.dll`) with **zero CUDA SDK runtime dependency**:

```mermaid
flowchart LR
    CALL["Rust / Python Kernel Call"] --> OVR{"EPOCHFORK_BACKEND Override?"}
    OVR -->|"scalar"| SCALAR["Reference Scalar Path (Bit-Exact Oracle)"]
    OVR -->|"auto (x86-64)"| X64{"Runtime CPUID + XGETBV"}
    X64 -->|"AVX-512"| AVX512["Zig x86_64_v4 Unit (avx512.zig + fast_v2.zig)"]
    X64 -->|"AVX2 + BMI2"| AVX2["Zig x86_64_v3 Unit (avx2.zig + fast_v2.zig)"]
    X64 -->|"Baseline"| SSE42["Zig x86_64 SSE4.2 Unit (root.zig)"]
    OVR -->|"auto (ARM64)"| ARM{"Runtime HWCAP / HWCAP2"}
    ARM -->|"SVE2 + CRC32"| SVE2["Zig ARM64 SVE2 Unit (sve2.zig)"]
    ARM -->|"NEON + CRC32"| NEON["Zig ARM64 NEON Unit (neon.zig)"]
    OVR -->|"auto (NVIDIA GPU)"| DRV["Zero-SDK CUDA Driver API (Primary Context)"]
    DRV --> FAT["Multi-SM Fatbins (sm_75, 80, 89, 90, 100, 120 + PTX)"]
```

| Kernel Suite | Source | Key Primitives |
| :--- | :--- | :--- |
| **Zig x86-64 Wave 0** | [`kernels/cpu-x64/src/{root,avx2,avx512}.zig`](kernels/cpu-x64/src/) | Hardware CRC32C, BF16/FP32 ordered-float delta encode/decode, MinHash, n-gram hashing, BFD packer |
| **Zig x86-64 v2** | [`kernels/cpu-x64/src/fast_v2.zig`](kernels/cpu-x64/src/fast_v2.zig) | L2-tiled BF16/FP16/FP32/FP8/INT8 codecs, 3-way parallel CRC32C, rolling `ntHash`, SuperMinHash, $O(N \log B)$ segtree BFD, batched Philox PRP |
| **Zig ARM64** | [`kernels/cpu-arm64/`](kernels/cpu-arm64/) | NEON + SVE2 ordered-float delta codecs, 3-way hardware CRC32C, runtime Linux `auxv` HWCAP/HWCAP2 detection |
| **CUDA v1 + v2** | [`kernels/cuda/src/pack_unpack.cu`](kernels/cuda/src/pack_unpack.cu), [`v2_kernels.cu`](kernels/cuda/src/v2_kernels.cu) | `u16 -> i64` unpack, FlashAttention `cu_seqlens` varlen positions, GPU tensor checksum, GPU BF16/FP16/FP32/FP8 delta codecs, quantized optimizer & sparse sync kernels |

---

## Workspace Map (18 Acyclic Crates)

Every workspace crate follows a strict acyclic dependency DAG (documented in [`docs/ARCHITECTURE_CONTRACTS.md`](docs/ARCHITECTURE_CONTRACTS.md)) with zero uncached third-party crates beyond the locked [`Cargo.lock`](Cargo.lock):

| Layer | Crate | Responsibility |
| :---: | :--- | :--- |
| **1** | [`epochfork-core`](crates/epochfork-core/) | Zig SIMD FFI, `debug`/failpoints/diag-ring, Philox-Feistel & hierarchical PRP, `StreamCursor`, atomic I/O, path safety |
| **1** | [`epochfork-io`](crates/epochfork-io/) | S3-FIFO block cache, Zstd DCTX pool, LRU FD pool, async/local/in-memory block readers |
| **1** | [`epochfork-cuda`](crates/epochfork-cuda/) | Zero-SDK CUDA Driver API, fatbin validator & launcher, `PinnedSlabPool`, `DeviceRingPool`, CUDA Graph guard, IPC handles |
| **2** | [`epochfork-codec`](crates/epochfork-codec/) | 7-dtype lossless ordered-float delta codecs, `EPQ8` blockwise FP32 quantizer, `EPCAS` blob store, SafeTensors v1 & GGUF v3 |
| **2** | [`epochfork-store`](crates/epochfork-store/) | `.epfk` v1/v2 columnar & multimodal shards, CRC32C + BLAKE3 Merkle trees, MVCC views, Roaring rank/select index, refcounted GC |
| **2** | [`epochfork-objstore`](crates/epochfork-objstore/) | Cloud URI parser, pure-Rust SHA-256/HMAC/SigV4, coalesced HTTP/1.1 TLS Range-GET & multipart upload, `NvmeTieredCache` |
| **2** | [`epochfork-ingest`](crates/epochfork-ingest/) | `NtHashRolling` contamination gate, `SuperMinHash` dedup, JSONL/TAR/Megatron/EPCOL readers, `StreamingIngestPipeline` |
| **3** | [`epochfork-pack`](crates/epochfork-pack/) | `ElasticDataLoader` v1 + `SegmentTreeBfdPacker`, ZigZag/Striped Context Parallelism, `MetadataFirstPacker`, `PersistentBatchRing` |
| **3** | [`epochfork-curriculum`](crates/epochfork-curriculum/) | `AnnealingSchedule`, `QuarantineSkipSet`, `CurriculumCursor`, `LiveCurriculumMixer` |
| **3** | [`epochfork-rl`](crates/epochfork-rl/) | `PolicyReplayBuffer` (GRPO/DPO/ORPO/PPO/RLVR), `EPRLW` rollout WAL, `DeltaWeightSyncChannel`, `diagnose_rl_anomaly` |
| **4** | [`epochfork-ckpt`](crates/epochfork-ckpt/) | Async `Checkpointer` v1 + L2-tiled `StreamingDeltaCheckpointer` v2, tied-weight dedup, compaction & GC |
| **4** | [`epochfork-dist-ckpt`](crates/epochfork-dist-ckpt/) | 5D `DeviceMesh`, `TwoPhaseCommitCoordinator`, exact N-D resharder (incl. MoE), `LoRaDeltaBranch` |
| **5** | [`epochfork-lineage`](crates/epochfork-lineage/) | BLAKE3 WAL v1 + segmented `EPWALv2`/`.epidx` $O(\log N)$ seek, `branch`, `bisect`, `blame`, `plan/execute_surgical_unlearn` |
| **5** | [`epochfork-forensics`](crates/epochfork-forensics/) | 10-signal `AdaptiveMultiSignalWatchdog`, `detect_rank_divergence`, `SdcDiscriminator`, `.epbundle` v2 |
| **6** | [`epochfork-net`](crates/epochfork-net/) | TLS 1.3 Hub v1 + `EFN2` full-duplex out-of-order mux, wire CAS dedup, multi-tenant RBAC, hot-reloadable cert store |
| **6** | [`epochfork-telemetry`](crates/epochfork-telemetry/) | Lock-free metrics, Prometheus `/metrics`, OTLP JSON exporter, ANSI TUI dashboard, embedded HTTP Web Forensic Explorer |
| **6** | [`epochfork-cli`](crates/epochfork-cli/) | Unified operator CLI (`epochfork`) combining Wave 0 + Wave 1–9 subcommands with pure-Rust JSON output |
| **6** | [`epochfork-py`](crates/epochfork-py/) | PyO3 native extension (`epochfork._native`) + DLPack zero-copy tensor bridge |

---

## CLI Reference

| Command | Category | Description |
| :--- | :--- | :--- |
| `epochfork hwinfo` | System | Print detected x86-64 SIMD tier and NVIDIA CUDA Primary-Context device info |
| `epochfork doctor [--json]` | System | Context-free health check (SIMD, CUDA availability, env vars, armed failpoints, store/ckpt checks) |
| `epochfork bench [--json]` | System | Micro-benchmark CRC32C, BF16 delta encode, and `FastFeistelPermutation` (supports `EPOCHFORK_BACKEND=scalar` A/B parity) |
| `epochfork diag-dump [--json]` | System | Export the live bounded diagnostic event ring and armed failpoints |
| `epochfork tui` | Telemetry | Render a live ANSI terminal telemetry dashboard with loss sparklines and failpoint banners |
| `epochfork ingest` | Data | Stream-ingest JSONL, WebDataset TAR, Megatron `.bin`/`.idx`, or `EPCOL` into `.epfk` v1/v2 shards |
| `epochfork view [--json]` | Data | Inspect an MVCC dataset view (active docs, shard Merkle roots, token counts, view hash) |
| `epochfork verify` | Data | Cryptographically verify all `.epfk` shards (CRC32C + BLAKE3 Merkle roots) referenced by a view |
| `epochfork quarantine` | Data | Create a zero-copy derived MVCC view excluding specified document IDs |
| `epochfork ckpt list \| verify` | Checkpoint | List committed checkpoint steps or verify BLAKE3 integrity of a checkpoint step |
| `epochfork log [--json]` | Lineage | Display recent step lineage records from `EPWALv2` (`wal_v2/`) or v1 `run.epwal` |
| `epochfork verify-wal` | Lineage | Verify the cryptographic BLAKE3 hash chain of a run's WAL and report any torn tail |
| `epochfork branch` | Time-Travel | Fork a run from any committed step, optionally quarantining documents in a zero-copy MVCC view |
| `epochfork unlearn [--dry-run]` | Time-Travel | Plan or execute cryptographic surgical unlearning (earliest tainted step -> rollback + quarantine branch) |
| `epochfork blame` | Forensics | Export a self-contained `.epbundle` spike-forensics bundle for local GPU replay |
| `epochfork bisect` | Forensics | Run $O(\log N)$ `git bisect`-style binary search across committed checkpoints |
| `epochfork sdc-check [--json]` | Forensics | Run automated Hardware SDC vs. Toxic-Data triage on a dry-run case or `.epbundle` v2 |
| `epochfork serve` | Hub Sync | Launch the authenticated TLS 1.3 multiplexed Dataset & Checkpoint Hub server |
| `epochfork sync-push` | Hub Sync | Resumably push a committed checkpoint step to a pinned TLS 1.3 Hub |
| `epochfork sync-pull` | Hub Sync | Pull a dataset view (into a bounded LRU cache) or checkpoint step from a pinned TLS 1.3 Hub |

---

## Quick Start & Build Commands

### Prerequisites
- **Rust** (stable, edition 2021)
- **Zig 0.17.1** (invoked automatically by [`crates/epochfork-core/build.rs`](crates/epochfork-core/build.rs))
- **Python 3.12–3.13**, `pytest`, and `maturin` (matches [`pyproject.toml`](pyproject.toml))
- **NVIDIA CUDA Toolkit (`nvcc`)** *(optional — prebuilt multi-SM `.fatbin` binaries for `sm_75..sm_120` + PTX are already included in [`kernels/cuda/`](kernels/cuda/))*

### Build & Verify

```bash
export RUSTFLAGS="-D warnings"
export EPOCHFORK_INVARIANT_MODE="strict"

# 1. Zig SIMD kernel tests (Wave 0 x86-64 + Wave 1-9 fast_v2 + ARM64 cross-compile)
zig build test --summary all
zig test -fllvm -OReleaseSafe kernels/cpu-x64/src/fast_v2.zig
(cd kernels/cpu-arm64 && zig build -Doptimize=ReleaseFast)

# 2. Full 18-crate Rust workspace check & unit test suite
cargo check --workspace --all-targets
cargo test --workspace --exclude epochfork-py -- --test-threads=4

# 3. Differential scalar vs. SIMD backend verification
EPOCHFORK_BACKEND=scalar cargo test -p epochfork-core -p epochfork-codec -p epochfork-cuda

# 4. Operator CLI release build & smoke test
cargo build --release -p epochfork-cli
./target/release/epochfork doctor --json
./target/release/epochfork bench --elems 262144 --iters 8 --json

# 5. Pure-Python debug & 10-adapter tests (zero PyTorch / native wheel required)
PYTHONPATH=python pytest -v tests/python/test_waves1_9_adapters.py

# 6. Full native wheel + GPU test suite
maturin develop --release -m crates/epochfork-py/Cargo.toml
pytest -v tests/python
```

---

## Verified Test Matrix (Colab GPU + GitHub Actions CI)

Full machine-readable report: [`benchmarks/colab_waves1_9_validation_report.json`](benchmarks/colab_waves1_9_validation_report.json). Continuous integration runs on every push/PR via [`.github/workflows/ci.yml`](.github/workflows/ci.yml) (Linux Rust/Zig/Python wheel, Windows Rust/Zig, and zero-dep pure-Python), with release wheel builds in [`.github/workflows/release-wheels.yml`](.github/workflows/release-wheels.yml).

| Suite | Environment | Result | Highlights |
| :--- | :--- | :--- | :--- |
| **Zig x86-64 Unified (`zig build test`)** | `zig 0.17.1` (Linux x86-64) | **17/17 PASS** | 9 Wave 0 (AVX2/AVX-512/SSE4.2) + 8 `fast_v2.zig` (5-dtype tiled codecs, 3-way CRC32C, `ntHash`, SuperMinHash, segtree BFD, Philox PRP) |
| **Zig ARM64 NEON + SVE2** | `zig 0.17.1` (`aarch64-linux-gnu`) | **BUILD PASS** | Clean cross-compilation of `neon`, `sve2`, and `arm64_core` static libs |
| **CUDA v1 + v2 Fatbins** | `nvcc 13.0.88` (NVIDIA L4 & T4) | **PASS (0 warnings)** | `142,544B` (v1) + `330,752B` (v2) + SHA-256 manifests across `sm_75, 80, 89, 90, 100, 120` + PTX |
| **Rust Workspace (`-D warnings`)** | `rustc 1.100.1` (`strict` invariants) | **18/18 check, 221/221 PASS** | Includes `v2_*` Zig FFI codecs, loopback HTTP/1.1 SigV4 S3 + Range + multipart + NVMe cache, and live CUDA v2 kernel parity; 0 warnings; 0 uncached crates |
| **Rust Differential & GPU Suites** | Colab CPU + NVIDIA T4/L4 | **Scalar + 77/77 GPU PASS** | Bit-exact scalar vs. Zig SIMD v2 parity and live `libcuda.so.1` v1/v2 fatbin verification |
| **CLI v2 Release & Parity** | `target/release/epochfork` | **PASS** | `doctor`, `tui`, `diag-dump`, `sdc-check`, and bit-exact scalar vs. `auto` `bench` |
| **Python Adapters + Native PyO3 v2 Wheel** | `Python 3.13`, `pytest 9.2`, `maturin` | **16/16 pure + 50/50 GPU PASS** | Passed under normal Python and `python3 -O`; includes live 2-rank `torch.distributed` Gloo FSDP2 reshard, live `GpuKernelsV2` parity, unified Rust+Python failpoints, and native-vs-Python adapter parity |
| **Live GPU E2E Validation** | `NVIDIA L4 23GB` & `Tesla T4 15GB` | **4/4 PASS** | `99.90%` BF16 zero collapse (`0.53 ms` L4 / `0.55 ms` T4), `98.9%` density, `2.13x` delta compression, `96/96` SIGKILL elastic resume, TLS 1.3 Hub + culprit `doc_id=55` #1 |

---

## Documentation

- [`docs/ARCHITECTURE_CONTRACTS.md`](docs/ARCHITECTURE_CONTRACTS.md) — Acyclic crate DAG, wire magic headers, and failpoint contracts
- [`docs/DEBUGGING_GUIDE.md`](docs/DEBUGGING_GUIDE.md) — `EPOCHFORK_*` env vars, complete failpoint catalog, differential A/B oracle, and Colab / incremental compile workflows
- [`docs/MASTER_PLAN.md`](docs/MASTER_PLAN.md) — Full Waves 0–9 architectural roadmap and bug ledger
- [`benchmarks/colab_waves1_9_validation_report.json`](benchmarks/colab_waves1_9_validation_report.json) — Machine-readable CPU + NVIDIA L4 verification report

---

## License

Dual-licensed under **MIT OR Apache-2.0**.
