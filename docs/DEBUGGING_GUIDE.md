# EpochFork Waves 0–9 Operator & Developer Debugging Guide

> Practical reference for runtime tracing, deterministic fault injection, differential A/B kernel verification, zero-GPU/zero-network testing, and one-shot Google Colab T4/L4/G4 verification across all **18 Rust workspace crates**, **3 native kernel trees**, and **10 Python framework adapters**.

---

## 1. Complete Crate, Kernel & Python Architecture Map (Waves 0–9)

EpochFork follows a strict acyclic 7-layer dependency DAG (`Layer 0` native kernels through `Layer 6` operator interfaces). Every I/O, GPU, network, object-store, and distributed coordination component exposes a pluggable trait with a **deterministic in-memory mock backend** so the entire stack can be debugged and tested with **zero GPU and zero network**.

### 1.1 Native Kernel Trees (Layer 0)

| Tree | Toolchain | Architecture / Targets | Primary Kernels |
| :--- | :--- | :--- | :--- |
| `kernels/cpu-x64` | Zig 0.17.1 | x86-64 (SSE4.2, AVX2+BMI2, AVX-512) | `crc32c`, BF16/FP32 ordered-float ZigZag delta encode/decode, MinHash/n-gram hashing, BFD packing |
| `kernels/cpu-arm64` | Zig 0.17.1 | AArch64 (NEON, CRC32) | Portable ARM64 NEON/CRC32 equivalents for Grace-Hopper / Apple Silicon / Graviton |
| `kernels/cuda` | `nvcc` / CUDA C++ | `sm_75` (T4), `sm_86` (RTX 30/A10), `sm_89` (L4/RTX 4060/G4), `sm_90` (H100) | Multi-arch `.fatbin` GPU delta encode/decode, checksum, and packing kernels loaded via zero-SDK Driver API (`nvcuda.dll` / `libcuda.so.1`) |

### 1.2 All 18 Rust Workspace Crates (Layers 1–6)

| Layer | # | Crate | Wave | Key Modules & Responsibilities | Pluggable Mock / CPU Fallback |
| :---: | :-: | :--- | :---: | :--- | :--- |
| **1** | 1 | `epochfork-core` | 0 + 1 | `debug` (failpoints, diag ring, `BackendOverride`, `InvariantMode`, `json_escape`), `ffi` (Zig kernels), `feistel` (v1), `prp` (v2 `FastFeistelPermutation`, `HierarchicalWeightedPrp`), `cursor`, `fs_atomic`, `file_lock`, `path_safety` | `BackendOverride::ScalarOnly` / `CpuFallback` |
| **1** | 2 | `epochfork-io` | 1 | `backend` (`AsyncBlockReader`, `LocalBlockReader`, `UringQueueConfig`), `cache` (`S3FifoCache`, `ZstdDctxPool`), `fd_pool` (`LruFdPool`) | `InMemoryBlockReader` |
| **1** | 3 | `epochfork-cuda` | 0 + 1 | `driver` (zero-SDK Primary Context Driver API), `kernels` (fatbin launcher), `pool` (`PinnedSlabPool`, `DeviceRingPool`, `IpcBufferHandle`, CUDA Graph guard) | `PoolConfig::allow_cpu_fallback` + `BackendOverride::CpuFallback` |
| **2** | 4 | `epochfork-codec` | 2 | `codecs` (7-dtype lossless ordered-float delta + 8-bit blockwise optimizer quantization), `cas` (`CasBlobStore` `EPCAS\x01`), `safetensors` (v1), `gguf` (v3) | `InMemoryBlobStore`, scalar fallback |
| **2** | 5 | `epochfork-store` | 0 + 2 | `format` (`.epfk` v1), `store` (`DatasetStore`, MVCC views), `io`, `v2` (`.epfk` v2 columnar + multimodal shards, Roaring rank/select index, refcounted GC) | Local temp-dir + `V2ShardReader` |
| **2** | 6 | `epochfork-objstore` | 3 | `uri`, `sigv4` (pure-Rust SHA-256/HMAC/SigV4), `http_range` (HTTP/1.1 + `tokio-rustls` range coalescing, `LocalFsObjectStore`), `nvme_cache` (`NvmeTieredCache`), `mock` | `MockObjectStore` |
| **2** | 7 | `epochfork-ingest` | 4 | `dedup` (`NtHashRolling`, `ContaminationGate`, `SuperMinHash`, `StreamingDeduplicator`), `formats` (JSONL, WebDataset TAR, Megatron `.bin`/`.idx`, `EPCOL`), `pipeline` (`StreamingIngestPipeline`) | `InMemoryRecordStream`, `InMemoryShardSink` |
| **3** | 8 | `epochfork-pack` | 0 + 3 | `lib` (v1 `ElasticDataLoader`), `v2` (`SegmentTreeBfdPacker` $O(N \log B)$, Thue-Morse balancing, ZigZag/Striped Context Parallelism, `MetadataFirstPacker`, `PersistentBatchRing`) | `DeviceMode::Cpu` |
| **3** | 9 | `epochfork-curriculum` | 4 | `mixer` (`LiveCurriculumMixer`), `schedule` (`AnnealingSchedule`), `quarantine` (`QuarantineSkipSet` Roaring bitmap) | `MockCurriculumSource` |
| **3** | 10 | `epochfork-rl` | 5 | `buffer` (`PolicyReplayBuffer`, GRPO/DPO/ORPO/PPO/RLVR), `wal` (`EPRLW\x01` rollout WAL), `weight_sync` (`DeltaWeightSyncChannel`), `blame` (`diagnose_rl_anomaly`) | `InMemoryWeightTransport` |
| **4** | 11 | `epochfork-ckpt` | 0 + 2 | `engine` (v1 `AsyncCheckpointer`), `manifest`, `streaming` (v2 tile-bounded CAS `StreamingDeltaCheckpointer` + compaction) | Host-memory `TensorSource::Host` |
| **4** | 12 | `epochfork-dist-ckpt` | 6 | `mesh` (5D `dp/tp/pp/cp/ep` `DeviceMesh`), `commit` (`TwoPhaseCommitCoordinator`), `reshard` (exact N-D load-time resharding), `lora` (`LoRaDeltaBranch`) | `InMemoryBarrierStore`, `InMemoryBlobStore` |
| **5** | 13 | `epochfork-lineage` | 0 + 7 | `wal` (v1 `run.epwal`), `ops` (`branch_run`, `bisect_checkpoints`, `export_blame_bundle`), `watchdog`, `segmented_wal` (`EPWALv2` + `.epidx` $O(\log N)$ seek), `unlearn` (`plan_surgical_unlearn`, `execute_surgical_unlearn`) | Deterministic temp-dir WAL & checkpoints |
| **5** | 14 | `epochfork-forensics` | 7 | `watchdogs` (`AdaptiveMultiSignalWatchdog` for LLM/MoE/RL), `sdc` (`detect_rank_divergence`, `SdcDiscriminator`), `bundle_v2` (`EPBND\x02` `.epbundle` v2) | `MockReplayOracle` |
| **6** | 15 | `epochfork-net` | 0 + 8 | `hub` (TLS 1.3 Hub server/client), `proto`, `tls`, `mux` (`CreditWindow`, `LocalLruCache`), `v2` (`EFN2` full-duplex multiplexed streaming) | Loopback `127.0.0.1:0` ephemeral TLS tests |
| **6** | 16 | `epochfork-telemetry` | 8 | `metrics` (lock-free `Counter`/`Gauge`/`Histogram` + Prometheus text), `otlp` (pure-Rust OTLP/HTTP JSON), `tui` (ANSI dashboard + sparklines), `http` (`/metrics`, `/healthz`, `/readyz`, `/api/diagnostics`, `/api/snapshot`, Web Forensic Explorer) | `InMemoryOtlpSink`, `TelemetryServer::dispatch` |
| **6** | 17 | `epochfork-cli` | 0 + 9 | `main.rs` (Wave 0 commands: `hwinfo`, `verify`, `quarantine`, `ckpt`, `verify-wal`, `branch`, `blame`, `bisect`, `serve`, `sync-push`, `sync-pull`), `v2_commands.rs` (`ingest`, `view`, `unlearn`, `log`, `sdc-check`, `tui`, `bench`, `doctor`, `diag-dump`) | Zero-GPU unit tests in `v2_commands::tests` |
| **6** | 18 | `epochfork-py` | 0 + 9 | PyO3 extension module (`_native` / `epochfork._native`) + DLPack zero-copy tensor handoff + Python debug bridge | Pure-Python fallback in `python/epochfork/` |

### 1.3 Python Package & 10 Zero-Dependency Framework Adapters (`python/epochfork/`)

All adapters lazy-load via `epochfork.adapters` without requiring PyTorch or any third-party ML library to be installed:

| # | Module | Primary Exports | Built-in Mock / Dry-Run Backend |
| :-: | :--- | :--- | :--- |
| 0 | `epochfork.debug` | `DebugState`, `FailpointAction`, `DifferentialOracle`, `debug_scope`, `failpoint`, `dump_python_diagnostics` | Pure Python stdlib (never imports `torch` or initializes CUDA) |
| 1 | `epochfork.adapters.fsdp2` | `FSDP2Config`, `FSDP2CheckpointerAdapter`, `TensorShardSpec` | `InMemoryShardStore`, `InMemoryBarrier` |
| 2 | `epochfork.adapters.dcp` | `DcpStorageConfig`, `EpochForkStorageWriter`, `EpochForkStorageReader` | `InMemoryDeltaBackend` |
| 3 | `epochfork.adapters.torchtitan` | `TorchTitanConfig`, `TorchTitanIntegration`, `OnlineMadWatchdog` | Pure-Python step hooks |
| 4 | `epochfork.adapters.megatron` | `MegatronMeshConfig`, `MegatronAdapter`, `MegatronIndexedDatasetBridge`, `PipelineStageCheckpointCoordinator` | In-memory 4D mesh coordinator |
| 5 | `epochfork.adapters.hf_trainer` | `HfTrainerAdapterConfig`, `EpochForkHfDataset`, `EpochForkTrainerCallback` | Duck-typed `TrainerState` / `TrainerControl` |
| 6 | `epochfork.adapters.trl` | `TrlAdapterConfig`, `TrlSftDpoGrpoAdapter`, `SftPackedSample`, `DpoPairBatch`, `GrpoGroupBatch` | Pure-Python packing & group batches |
| 7 | `epochfork.adapters.verl` | `VerlAdapterConfig`, `VerlRolloutLineageAdapter`, `RolloutRecord`, `RolloutAlert` | In-memory policy-versioned ring buffer |
| 8 | `epochfork.adapters.vllm_sync` | `WeightSyncConfig`, `VllmSglangWeightSync`, `WeightDeltaPacket` | `MockWeightSyncTransport`, `DryRunWeightSyncTransport` |
| 9 | `epochfork.adapters.deepspeed` | `DeepSpeedZeroConfig`, `DeepSpeedZeroAdapter`, `ZeroPartitionMeta` | `InMemoryZeroStore` |
| 10 | `epochfork.adapters.lightning` | `LightningAdapterConfig`, `EpochForkLightningCheckpointIO`, `EpochForkLightningCallback` | `InMemoryLightningStore` |

---

## 2. `EPOCHFORK_*` Environment Variables Reference

All runtime debug controls are shared symmetrically between Rust (`epochfork_core::debug`) and Python (`epochfork.debug`). Invalid values never panic; Rust falls back to safe defaults and logs diagnostics.

| Variable | Accepted Values | Default | Behavior |
| :--- | :--- | :--- | :--- |
| `EPOCHFORK_DEBUG` | `1`, `true`, `all`, `*`, `yes`, or comma-separated subsystems (e.g. `store,ckpt,lineage_v2,forensics`) | *(unset / off)* | Streams structured `[epochfork::<subsystem>][<op>] ok=<bool> <detail>` trace lines to `stderr` while always recording into the diagnostic ring. |
| `EPOCHFORK_BACKEND` | `auto`, `scalar` (`scalar_only`), `avx2` (`avx2_only`), `avx512` (`avx512_only`), `cpu` (`cpu_fallback`, `no_cuda`) | `auto` | Forces execution backend for differential A/B debugging. `cpu` bypasses CUDA driver loading completely (ideal for CPU-only CI or `epochfork doctor`). |
| `EPOCHFORK_INVARIANT_MODE` | `strict` (`error`, `fail`), `warn` (`warn_only`, `log`), `off` (`none`, `disabled`) | `strict` | Controls `check_invariant(...)`: `strict` fails closed with an error; `warn` records to diag ring + prints `[INVARIANT WARN]` to stderr; `off` skips non-critical runtime checks on hot paths. |
| `EPOCHFORK_FAILPOINT` | Semicolon-separated `<name>=<action>` pairs (see action grammar below) | *(empty)* | Arms deterministic fault injection at startup. Example: `ckpt_v2.save.before_commit=err:disk_full;io.read_block.before_read=delay_ms:15` |
| `EPOCHFORK_DIAG_RING` | Integer capacity clamped to `[16, 1_000_000]` | `1024` | Bounded FIFO ring size for `record_event(...)`, exposed via `epochfork diag-dump --json` and telemetry `GET /api/diagnostics`. |
| `EPOCHFORK_HUB_TOKEN` | Bearer token string | *(unset)* | Auth token for `epochfork serve` / `sync-push` / `sync-pull`. `epochfork doctor` **never** prints its value (only `hub_token_set: true/false`). |

### Failpoint Action Grammar (`EPOCHFORK_FAILPOINT` & `FailpointAction::parse`)

| Syntax | Rust `FailpointAction` | Python `FailpointAction` | Effect |
| :--- | :--- | :--- | :--- |
| `err:<message>` | `FailpointAction::Error(msg)` | `FailpointAction.error(msg)` | Returns deterministic `Err("failpoint '<name>': <msg>")` / raises `FailpointError`. |
| `panic:<message>` | `FailpointAction::Panic(msg)` | `FailpointAction.panic(msg)` | Triggers immediate panic / `SystemError` for crash-recovery unwind testing. |
| `delay_ms:<u64>` | `FailpointAction::DelayMs(ms)` | `FailpointAction.delay(ms)` | Sleeps current thread for `<ms>` milliseconds to expose lock contention / timeout races. |
| `after:<n>:<inner>` | `FailpointAction::CountDown(n, Box::new(inner))` | `FailpointAction.countdown(n, inner)` | Passes the first `n` hits cleanly, then arms and triggers `<inner>` on hit `n + 1` and subsequent hits. |

---

## 3. Complete Armed Failpoint Catalog (All Crates & Python Adapters)

Every failpoint follows the canonical naming contract `<crate_short>.<op>.<point>`. When unarmed, `check_failpoint(...)` is a fast no-op.

### 3.1 Rust Workspace Failpoints

| Failpoint ID | Crate / Module | Trigger Location | Typical Fault Test |
| :--- | :--- | :--- | :--- |
| `io.read_block.before_read` | `epochfork-io::backend` | Immediately before `LocalBlockReader::read_at` / `InMemoryBlockReader::read_at` | Simulate transient NVMe read errors or high tail latency (`delay_ms:25`) |
| `io.cache.evict` | `epochfork-io::cache` | Inside `S3FifoCache` Small/Main queue eviction | Verify cache budget invariants under eviction failures |
| `codec.cas.before_commit` | `epochfork-codec::cas` | Immediately before atomic write of a CAS blob in `CasBlobStore::put_blob` | Crash-recovery test proving no partial `.epcas` files are left behind |
| `codec.delta.encode` | `epochfork-codec::codecs` | At entry to `encode_delta_bytes` | Fault injection during checkpoint or RL delta compression |
| `cuda_pool.pinned.acquire` | `epochfork-cuda::pool` | Acquiring a pinned slab from `PinnedSlabPool` | Test backpressure and fallback when pinned host pool is exhausted |
| `cuda_pool.ring.acquire` | `epochfork-cuda::pool` | Acquiring a triple-buffer slot from `DeviceRingPool` | Verify stream/event synchronization rollback on slot acquisition failure |
| `store_v2.write_shard.before_rename` | `epochfork-store::v2` | Immediately prior to atomic rename of a written `.epfk` v2 shard | Verify atomic shard visibility and temp-file cleanup on crash |
| `store_v2.gc.before_delete` | `epochfork-store::v2` | Prior to unlinking an unreferenced shard in refcounted GC | Verify live views remain intact if GC aborts mid-sweep |
| `pack_v2.ring.acquire` | `epochfork-pack::v2` | Acquiring a reusable slot from `PersistentBatchRing` | Test clean stall / error propagation in zero-alloc packer loop |
| `ckpt_v2.save.before_commit` | `epochfork-ckpt::streaming` | After writing tiles/CAS blobs, right before atomic manifest publish | Prove atomic step visibility — crashed save leaves prior step intact |
| `ckpt_v2.compact.before_swap` | `epochfork-ckpt::streaming` | Before swapping compacted base checkpoint manifest | Verify delta chain remains restorable if compaction crashes |
| `dist_ckpt.barrier.before_commit` | `epochfork-dist-ckpt::commit` | Phase 2 of `TwoPhaseCommitCoordinator::finalize_global_commit` after all rank votes verified | Prove all-or-nothing global visibility across `world_size` ranks |
| `dist_ckpt.reshard.copy` | `epochfork-dist-ckpt::reshard` | During strided N-D slice copy in `execute_reshard` | Verify partial reshard errors never corrupt destination tensors |
| `curriculum.mixer.next` | `epochfork-curriculum::mixer` | At entry to `LiveCurriculumMixer::next_doc` (`FAILPOINT_MIXER_NEXT`) | Verify cursor atomicity when a draw fails mid-batch |
| `curriculum.mixer.reweight` | `epochfork-curriculum::mixer` | At entry to `LiveCurriculumMixer::apply_weights` (`FAILPOINT_MIXER_REWEIGHT`) | Verify domain weights remain unchanged if live reweight fails |
| `objstore.get_range.before_net` | `epochfork-objstore::http_range` / `mock` | Immediately before issuing HTTP/TLS Range-GET or local range read | Test retry, range coalescing, and NVMe cache fallback on network fault |
| `objstore.multipart.before_complete` | `epochfork-objstore::http_range` / `mock` | Immediately before completing a multipart upload | Verify incomplete multipart uploads do not overwrite target object |
| `ingest.pipeline.emit_shard` | `epochfork-ingest::pipeline` | Before flushing a batch of kept documents to `ShardSink` | Verify zero partial shards emitted on disk-full simulation |
| `rl.wal.before_append` | `epochfork-rl::wal` | Before appending a `RolloutWalRecord` to `.eprlw` | Verify BLAKE3 rollout WAL chain integrity after interrupted write |
| `rl.weight_sync.push` | `epochfork-rl::weight_sync` | At entry to `DeltaWeightSyncChannel::push_tensor` | Verify inference worker weight state stays consistent on sync abort |
| `lineage_v2.wal.rotate` | `epochfork-lineage::segmented_wal` | Inside `SegmentedWalWriter::rotate_segment` before creating next `.epwal2` | Verify segment boundary hash chain stays intact on rotation failure |
| `lineage_v2.unlearn.before_branch` | `epochfork-lineage::unlearn` | Inside `execute_surgical_unlearn` after planning, right before `branch_run` | Verify atomic rollback safety — no partial unlearned branch created |
| `forensics.sdc.replay` | `epochfork-forensics::sdc` | Inside `SdcDiscriminator::triage` prior to invoking `HealthyReplayOracle::replay_step` | Test operator alerting when healthy canary replay node is unreachable |
| `net_v2.mux.dispatch` | `epochfork-net::v2` | Dispatching a full-duplex `EFN2` multiplexed frame | Test flow-control credit window and stream reset recovery |
| `telemetry.http.serve` | `epochfork-telemetry::http` | Handling any HTTP/1.1 request in `TelemetryServer::dispatch` | Verify 500 error formatting and server liveness under fault injection |
| `telemetry.otlp.export` | `epochfork-telemetry::otlp` | Before flushing OTLP JSON trace/metric payloads to `OtlpSink` | Verify training loop stays non-blocking when collector is unavailable |
| `cli.v2.dispatch` | `epochfork-cli::v2_commands` | At entry to `execute_v2_command` | End-to-end CLI error handling & JSON exit-code testing |

### 3.2 Python Adapter Failpoints (`epochfork.debug.check_failpoint`)

| Adapter Module | Armed Failpoint IDs | Purpose |
| :--- | :--- | :--- |
| `fsdp2.py` | `fsdp2.extract.before_capture`, `fsdp2.barrier.before_commit`, `fsdp2.commit.before_publish`, `fsdp2.reshard.copy` | Test distributed commit rollback & DTensor reshard fault paths |
| `dcp.py` | `dcp.writer.before_write`, `dcp.writer.before_finish`, `dcp.reader.before_read` | Inject DCP `SavePlan` / `LoadPlan` delta backend faults |
| `torchtitan.py` | `torchtitan.ckpt.before_save`, `torchtitan.watchdog.spike` | Test step hook & online MAD spike watchdog error handling |
| `megatron.py` | `megatron.idx.before_write`, `megatron.pp_ckpt.before_commit` | Test pipeline-stage checkpoint barrier & indexed dataset bridge |
| `hf_trainer.py` | `hf_trainer.save.before_async`, `hf_trainer.blame.before_export` | Test HuggingFace Trainer callback resilience |
| `trl.py` | `trl.sft.build_mask`, `trl.dpo.group_pairs`, `trl.grpo.pack_groups` | Test SFT/DPO/GRPO batching fault isolation |
| `verl.py` | `verl.rollout.before_record`, `verl.rollout.before_sample` | Inject rollout ingestion/sampling fault prior to KL / reward-hacking checks |
| `vllm_sync.py` | `vllm_sync.delta.compute`, `vllm_sync.transport.push` | Test sparse/delta diff failure & worker transport retry logic |
| `deepspeed.py` | `deepspeed.zero.before_capture`, `deepspeed.zero.before_restore` | Test ZeRO-1/2/3 partition save/restore rollback |
| `lightning.py` | `lightning.ckpt_io.before_save`, `lightning.ckpt_io.before_load`, `lightning.ckpt_io.preempt_flush` | Test PyTorch Lightning `CheckpointIO` hook failures |

---

## 4. Differential A/B Debugging Guide

### 4.1 Scalar vs. SIMD / CPU vs. CUDA Verification (Rust & CLI)

When debugging subtle numerical or checksum discrepancies across x86-64 AVX-512, AVX2, ARM64 NEON, or CUDA fatbin kernels, force the reference scalar path with `EPOCHFORK_BACKEND=scalar` or `EPOCHFORK_BACKEND=cpu` and compare against `auto`:

```bash
# 1. Verify active SIMD tier, CUDA status (context-free!), env, and armed failpoints
EPOCHFORK_BACKEND=cpu epochfork doctor --json

# 2. A/B compare CRC32C checksum, BF16 delta encode, and FastFeistelPermutation accumulator
EPOCHFORK_BACKEND=scalar epochfork bench --elems 262144 --iters 8 --json > /tmp/bench_scalar.json
EPOCHFORK_BACKEND=auto   epochfork bench --elems 262144 --iters 8 --json > /tmp/bench_auto.json

# The `crc32c.checksum` and `fast_feistel.acc` fields MUST be bit-identical between scalar and auto!
python3 -c '
import json
a, b = json.load(open("/tmp/bench_scalar.json")), json.load(open("/tmp/bench_auto.json"))
assert a["crc32c"]["checksum"] == b["crc32c"]["checksum"], "CRC32C mismatch!"
assert a["fast_feistel"]["acc"] == b["fast_feistel"]["acc"], "FastFeistel mismatch!"
print("BIT-EXACT MATCH:", a["cpu_simd_tier"], "vs scalar")
'

# 3. Run codec & core tests forcing scalar fallback
EPOCHFORK_BACKEND=scalar EPOCHFORK_INVARIANT_MODE=strict cargo test -p epochfork-core -p epochfork-codec

# 4. Run CUDA memory-pool tests on a CPU-only machine using deterministic CPU fallback
EPOCHFORK_BACKEND=cpu cargo test -p epochfork-cuda
```

### 4.2 Python `DifferentialOracle`, `debug_scope`, and Scoped Failpoints

Use `epochfork.debug` for bit-exact or tolerance-bounded A/B comparisons between scalar/CPU reference paths and SIMD/GPU/adapter paths without initializing CUDA:

```python
from epochfork.debug import (
    BackendOverride,
    DifferentialOracle,
    FailpointAction,
    InvariantMode,
    debug_scope,
    dump_python_diagnostics,
    failpoint,
)

# 1. Differential A/B comparison (supports dicts, lists, bytes, NumPy arrays, PyTorch tensors)
oracle = DifferentialOracle(
    reference_fn=lambda x: run_with_backend(x, "scalar"),
    candidate_fn=lambda x: run_with_backend(x, "auto"),
    bit_exact=True,
    label_a="scalar_ref",
    label_b="avx512_cand",
)
report = oracle.assert_equivalent(sample_batch)
print(report.format_summary())

# 2. Floating-point tolerance comparison (e.g., BF16/FP32 GPU vs CPU forward pass)
fp_oracle = DifferentialOracle(
    bit_exact=False,
    rtol=1e-4,
    atol=1e-5,
    equal_nan=False,
    label_a="cpu_fp32",
    label_b="cuda_bf16",
)
fp_report = fp_oracle.compare(cpu_logits, gpu_logits)
assert fp_report.matched, fp_report.format_summary()

# 3. Scoped debug overrides + countdown failpoint injection (auto-cleaned on exit)
with debug_scope(
    trace=("vllm_sync", "verl"),
    backend=BackendOverride.CPU_FALLBACK,
    invariant_mode=InvariantMode.STRICT,
):
    with failpoint("vllm_sync.delta.compute", FailpointAction.from_spec("after:2:err:transient_sync")):
        sync.compute_deltas(1, state)  # hit 1 -> OK
        sync.compute_deltas(2, state)  # hit 2 -> OK
        # hit 3 -> raises FailpointError("failpoint 'vllm_sync.delta.compute': transient_sync")

# 4. Dump complete diagnostics JSON (NEVER imports torch or initializes CUDA if uninitialized)
print(dump_python_diagnostics(as_json=True))
```

### 4.3 Operator Forensics & Incident Triage Workflow

```bash
# 1. Inspect system health without creating missing directories or touching GPU contexts
epochfork doctor --store /mnt/store --ckpt-root /mnt/ckpts --json

# 2. Tail recent step lineage from either segmented EPWALv2 (`wal_v2/`) or v1 `run.epwal`
epochfork log --ckpt-root /mnt/ckpts --run llama70b --branch main --limit 25

# 3. Discriminate Hardware SDC vs. Toxic Data from an exported `.epbundle` v2 artifact
epochfork sdc-check --bundle /mnt/forensics/step_12450.epbundle --json

# 4. Dry-run cryptographic surgical unlearning before mutating any branch or view
epochfork unlearn \
  --ckpt-root /mnt/ckpts \
  --store /mnt/store \
  --run llama70b \
  --from-branch main \
  --new-branch gdpr_clean_v2 \
  --view mix@v3 \
  --docs 10482,99123 \
  --dry-run \
  --json

# 5. Render a one-shot ANSI telemetry snapshot (automatically displays armed failpoints banner)
epochfork tui --run llama70b --branch main --step 12450 --loss 1.852 --grad-norm 0.64 --width 88

# 6. Export live Rust diagnostic ring buffer
epochfork diag-dump --json
```

---

## 5. Google Colab T4 / L4 / G4 One-Shot Compile & Test Commands

Run the entire 18-crate Rust workspace, native Zig + CUDA fatbin build, and Python test suite on a **Google Colab T4, L4, or G4 VM** without putting any compile load on a local workstation CPU.

### 5.1 One-Shot Colab Verification Cell (Copy-Paste into a Colab Notebook Cell)

```bash
%%bash
set -euo pipefail

# ---------------------------------------------------------------------------
# 1. Verify Colab GPU & System Info
# ---------------------------------------------------------------------------
nvidia-smi --query-gpu=name,compute_cap,memory.total --format=csv
nproc && free -h

# ---------------------------------------------------------------------------
# 2. Install Rust (stable) + Zig 0.17.1 + maturin + pytest (idempotent)
# ---------------------------------------------------------------------------
if ! command -v cargo >/dev/null 2>&1; then
  curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y --default-toolchain stable
fi
export PATH="$HOME/.cargo/bin:$PATH"

if ! command -v zig >/dev/null 2>&1; then
  ZIG_VER="0.17.1"
  curl -sSL "https://ziglang.org/download/${ZIG_VER}/zig-x86_64-linux-${ZIG_VER}.tar.xz" -o /tmp/zig.tar.xz
  tar -xf /tmp/zig.tar.xz -C /opt
  ln -sf "/opt/zig-x86_64-linux-${ZIG_VER}/zig" /usr/local/bin/zig
fi
rustc --version && cargo --version && zig version

python3 -m pip install -q --upgrade pip pytest maturin

# ---------------------------------------------------------------------------
# 3. Clone or cd into EpochFork Repo (update REPO_DIR as needed)
# ---------------------------------------------------------------------------
REPO_DIR="${REPO_DIR:-/content/epochfork}"
cd "$REPO_DIR"

# ---------------------------------------------------------------------------
# 4. Build Native Kernels: Multi-Arch CUDA Fatbin (T4/L4/G4/H100)
#    (Note: `crates/epochfork-core/build.rs` compiles `kernels/cpu-x64/src/*.zig`
#    automatically during `cargo check`/`cargo build`/`cargo test`.)
# ---------------------------------------------------------------------------
if command -v nvcc >/dev/null 2>&1; then
  python3 colab/build_fatbin.py
  ls -lh kernels/cuda/epochfork_kernels.fatbin
fi

# ---------------------------------------------------------------------------
# 5. Strict Zero-Warning Workspace Check & Full 18-Crate Test Suite
#    (Note: First `cargo check --workspace` refreshes `Cargo.lock` with the 9
#    new local workspace crates without fetching external crates; do not pass
#    `--locked` on the first build.)
# ---------------------------------------------------------------------------
export RUSTFLAGS="-D warnings"
export EPOCHFORK_INVARIANT_MODE="strict"

cargo check --workspace --all-targets
cargo test --workspace -- --test-threads=4

# Differential scalar vs SIMD sanity pass on core & codec
EPOCHFORK_BACKEND=scalar cargo test -p epochfork-core -p epochfork-codec -- --test-threads=4

# ---------------------------------------------------------------------------
# 6. CLI Smoke Test (Doctor, Bench, TUI, DiagDump)
# ---------------------------------------------------------------------------
cargo build --release -p epochfork-cli
./target/release/epochfork doctor --json
./target/release/epochfork bench --elems 262144 --iters 8
./target/release/epochfork tui --run colab_verify --branch main --step 100 --loss 1.92 --grad-norm 0.55 --width 88
./target/release/epochfork diag-dump --json

# ---------------------------------------------------------------------------
# 7. Python Extension + Pure-Python Adapter & Debug Test Suite
# ---------------------------------------------------------------------------
maturin develop --release -m crates/epochfork-py/Cargo.toml
PYTHONPATH=python pytest -q tests/python
```

### 5.2 Per-Crate Incremental `cargo check -p` / `cargo test -p` Workflow (Strict DAG Order)

When iterating on a single bug or diagnosing a compile/test failure on a low-RAM machine or Colab instance, compile and test **one layer at a time** (pass `-j1` on low-RAM hosts):

```bash
export RUSTFLAGS="-D warnings"
export EPOCHFORK_INVARIANT_MODE="strict"

# Layer 1 — Core, I/O, CUDA
cargo check -j1 -p epochfork-core       && cargo test -j1 -p epochfork-core
cargo check -j1 -p epochfork-io         && cargo test -j1 -p epochfork-io
cargo check -j1 -p epochfork-cuda       && cargo test -j1 -p epochfork-cuda

# Layer 2 — Codec, Store, Object Store, Ingest
cargo check -j1 -p epochfork-codec      && cargo test -j1 -p epochfork-codec
cargo check -j1 -p epochfork-store      && cargo test -j1 -p epochfork-store
cargo check -j1 -p epochfork-objstore   && cargo test -j1 -p epochfork-objstore
cargo check -j1 -p epochfork-ingest     && cargo test -j1 -p epochfork-ingest

# Layer 3 — Pack, Curriculum, RL
cargo check -j1 -p epochfork-pack       && cargo test -j1 -p epochfork-pack
cargo check -j1 -p epochfork-curriculum && cargo test -j1 -p epochfork-curriculum
cargo check -j1 -p epochfork-rl         && cargo test -j1 -p epochfork-rl

# Layer 4 — Checkpointing & Distributed 5D Resharding
cargo check -j1 -p epochfork-ckpt       && cargo test -j1 -p epochfork-ckpt
cargo check -j1 -p epochfork-dist-ckpt  && cargo test -j1 -p epochfork-dist-ckpt

# Layer 5 — Lineage & Forensics
cargo check -j1 -p epochfork-lineage    && cargo test -j1 -p epochfork-lineage
cargo check -j1 -p epochfork-forensics  && cargo test -j1 -p epochfork-forensics

# Layer 6 — Network, Telemetry, CLI, Python Bindings
cargo check -j1 -p epochfork-net        && cargo test -j1 -p epochfork-net
cargo check -j1 -p epochfork-telemetry  && cargo test -j1 -p epochfork-telemetry
cargo check -j1 -p epochfork-cli        && cargo test -j1 -p epochfork-cli
cargo check -j1 -p epochfork-py
```

### 5.3 Targeted Single-Test Debugging Recipes

```bash
# Re-run one failing test with full stderr tracing for a single subsystem
EPOCHFORK_DEBUG=lineage_v2 cargo test -p epochfork-lineage unlearn -- --nocapture

# Inject a failpoint into a specific CLI command to verify clean failure handling
EPOCHFORK_FAILPOINT="forensics.sdc.replay=err:canary_offline" \
  cargo run -p epochfork-cli -- sdc-check --step 12 --pre-ckpt-step 10 --expected-checksum 1 --actual-checksum 2

# Run Python adapter tests with zero GPU and zero third-party ML frameworks installed
EPOCHFORK_DEBUG=fsdp2,dcp,verl,vllm_sync EPOCHFORK_BACKEND=cpu \
  PYTHONPATH=python pytest -v tests/python
```
