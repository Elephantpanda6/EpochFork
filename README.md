# EpochFork

**EpochFork** is a high-performance, Git-style time-travel data engine, elastic deterministic sequence packer, async ordered-float delta checkpointer, and cryptographic training-lineage forensics platform for LLM, MoE, and RL post-training workloads.

Built with an **18-crate acyclic Rust workspace**, **Zig 0.17.1 SIMD kernels** (x86-64 AVX2/AVX-512 + ARM64 NEON/SVE2), **zero-SDK NVIDIA CUDA multi-SM fatbin kernels** (`sm_75`..`sm_120` + PTX), and **10 lazy-loading Python framework adapters** (zero hard ML framework dependencies at import time).

---

## Key Capabilities

- **Deterministic Elastic Data & Packing (`epochfork-core`, `epochfork-store`, `epochfork-pack`, `epochfork-curriculum`):**
  - 4-round Philox-Feistel bijective PRP (`FastFeistelPermutation`) + `HierarchicalWeightedPrp` with live zero-rewind domain reweighting, annealing schedules (`Constant`, `Linear`, `Cosine`, `Stepped`), and Roaring-bitmap quarantine skip-sets.
  - `.epfk` v1/v2 columnar & multimodal shards with CRC32C, BLAKE3 Merkle trees, rank/select Roaring indices, and refcounted GC.
  - $O(N \log B)$ Segment-Tree Best-Fit-Decreasing packer with ZigZag/Striped Context Parallelism, metadata-first packing, persistent zero-alloc batch rings, and DLPack zero-copy GPU handoff.
- **Sub-Second Ordered-Float Delta Checkpointing & 5D Resharding (`epochfork-codec`, `epochfork-ckpt`, `epochfork-dist-ckpt`):**
  - Lossless ordered-float byte-plane delta codecs across 7 dtypes (`BF16`, `FP16`, `FP32`, `FP8 E4M3/E5M2`, `INT8`, `U8`), blockwise 8-bit FP32 optimizer quantization (`EPQ8`), content-addressed CAS blob storage (`EPCAS\x01`), and zero-dependency streaming SafeTensors v1 + GGUF v3 readers/writers.
  - L2-tiled streaming checkpointer with tied-weight deduplication, compaction, and GC.
  - 5D (`dp/tp/pp/cp/ep`) `DeviceMesh`, two-phase global commit coordinator, exact N-D load-time resharding (including MoE experts), and `LoRaDeltaBranch`.
- **Cryptographic Lineage, Surgical Unlearning & SDC Forensics (`epochfork-lineage`, `epochfork-forensics`):**
  - BLAKE3-chained `EPWAL\x02` segmented WAL with `.epidx` $O(\log N)$ step seek and torn-tail crash recovery.
  - `plan_surgical_unlearn` / `execute_surgical_unlearn` for provable GDPR/toxic-doc rollback and branching.
  - 10-signal `AdaptiveMultiSignalWatchdog` (LLM/MoE/RL), cross-rank divergence detector, automated **Hardware SDC vs. Toxic-Data Discriminator**, and self-contained `.epbundle` v2 forensic bundles.
- **RL Post-Training, Streaming Ingest, Cloud Object Storage & Telemetry (`epochfork-rl`, `epochfork-ingest`, `epochfork-objstore`, `epochfork-io`, `epochfork-net`, `epochfork-telemetry`):**
  - Policy-versioned `PolicyReplayBuffer` (GRPO/DPO/ORPO/PPO/RLVR), `EPRLW\x01` rollout WAL, and `DeltaWeightSyncChannel` for inference-worker weight sync.
  - Streaming `ntHash` contamination gating, `SuperMinHash` deduplication, and JSONL / WebDataset TAR / Megatron `.bin`+`.idx` / `EPCOL` readers.
  - Pure-Rust AWS SigV4 + coalesced HTTP/1.1 TLS Range-GET & multipart upload + NVMe tiered cache + S3-FIFO block cache.
  - Full-duplex `EFN2` multiplexed TLS 1.3 Hub with wire CAS dedup, RBAC, and hot-reloadable cert store.
  - Lock-free Prometheus metrics, OTLP JSON export, ANSI TUI dashboard, and embedded HTTP Web Forensic Explorer (`/metrics`, `/healthz`, `/readyz`, `/api/diagnostics`, `/api/snapshot`).
- **Python Ecosystem (`python/epochfork/`):**
  - Native PyO3 + DLPack extension (`epochfork._native`) with pure-Python graceful fallback.
  - 10 zero-dep lazy-loading adapters: `fsdp2`, `dcp`, `torchtitan`, `megatron`, `hf_trainer`, `trl`, `verl`, `vllm_sync`, `deepspeed`, `lightning`.
  - Symmetric Rust/Python debugging & deterministic fault injection (`EPOCHFORK_DEBUG`, `EPOCHFORK_BACKEND`, `EPOCHFORK_INVARIANT_MODE`, `EPOCHFORK_FAILPOINT`, `DifferentialOracle`).

---

## Repository Layout

```text
├── build.zig                         # Wave 0 x86-64 AVX2/AVX-512 Zig kernel build & tests
├── Cargo.toml                        # 18-crate acyclic Rust workspace
├── kernels/
│   ├── cpu-x64/src/                  # Zig x86-64 SSE4.2 / AVX2 / AVX-512 + fast_v2 kernels
│   ├── cpu-arm64/                    # Zig ARM64 NEON + SVE2 kernels & build.zig
│   └── cuda/                         # Multi-SM CUDA v1 + v2 kernels (.cu + prebuilt .fatbin)
├── crates/
│   ├── epochfork-core/               # Zig FFI, debug/failpoints, Philox-Feistel PRP, atomic I/O
│   ├── epochfork-io/                 # S3-FIFO cache, Zstd DCTX pool, LRU FD pool, block I/O
│   ├── epochfork-cuda/               # Zero-SDK CUDA Driver API, fatbin loader, pinned/ring pools
│   ├── epochfork-codec/              # 7-dtype delta codecs, EPQ8 quantizer, CAS, SafeTensors, GGUF
│   ├── epochfork-store/              # .epfk v1/v2 MVCC dataset store, Merkle proofs, Roaring index
│   ├── epochfork-objstore/           # Pure-Rust SigV4, HTTP/TLS Range-GET, NVMe tiered cache
│   ├── epochfork-ingest/             # ntHash, SuperMinHash, JSONL/TAR/Megatron/EPCOL pipeline
│   ├── epochfork-pack/               # ElasticDataLoader v1 + O(N log B) segtree/CP packer v2
│   ├── epochfork-curriculum/         # LiveCurriculumMixer, annealing schedules, quarantine skip-set
│   ├── epochfork-rl/                 # PolicyReplayBuffer, rollout WAL, delta weight sync, blame
│   ├── epochfork-ckpt/               # Async checkpointer v1 + L2-tiled streaming CAS v2
│   ├── epochfork-dist-ckpt/          # 5D DeviceMesh, 2PC coordinator, exact N-D resharder, LoRA
│   ├── epochfork-lineage/            # BLAKE3 WAL v1/v2 (.epidx), branch/bisect/blame, unlearning
│   ├── epochfork-forensics/          # 10-signal watchdog, rank divergence, SDC triage, .epbundle v2
│   ├── epochfork-net/                # TLS 1.3 Hub v1 + EFN2 full-duplex mux, CAS wire, RBAC v2
│   ├── epochfork-telemetry/          # Prometheus, OTLP JSON, ANSI TUI, HTTP forensic explorer
│   ├── epochfork-cli/                # Operator CLI (`epochfork`)
│   └── epochfork-py/                 # PyO3 + DLPack extension (`epochfork._native`)
├── python/epochfork/                 # Python API, `debug.py`, and 10 framework adapters
├── tests/python/                     # Unit, regression, adapter, and GPU E2E pytest suites
├── colab/                            # Multi-SM fatbin builder & Colab GPU validation scripts
└── docs/
    ├── MASTER_PLAN.md                # Full Waves 0–9 engineering roadmap & bug ledger
    ├── ARCHITECTURE_CONTRACTS.md     # Crate DAG, wire magic headers, and failpoint contracts
    └── DEBUGGING_GUIDE.md            # Env vars, failpoint catalog, A/B oracle, Colab & CLI recipes
```

---

## Quick Start & Verification Commands

### Prerequisites
- **Rust** (stable, edition 2021)
- **Zig 0.17.1** (used automatically by `crates/epochfork-core/build.rs`)
- **Python 3.10+**, `pytest`, and `maturin` (optional, for Python bindings)
- **NVIDIA CUDA Toolkit (`nvcc`)** (optional, only to rebuild `.fatbin` files; prebuilt multi-SM fatbins are included)

### Build & Test

```bash
export RUSTFLAGS="-D warnings"
export EPOCHFORK_INVARIANT_MODE="strict"

# 1. Zig SIMD kernel tests (x86-64 Wave 0 + fast_v2 + ARM64 cross-compile)
zig build test --summary all
zig test -fllvm -OReleaseSafe kernels/cpu-x64/src/fast_v2.zig
(cd kernels/cpu-arm64 && zig build -Doptimize=ReleaseFast)

# 2. Full 18-crate Rust workspace check & test suite
cargo check --workspace --all-targets
cargo test --workspace --exclude epochfork-py -- --test-threads=4

# 3. Differential scalar vs SIMD sanity pass
EPOCHFORK_BACKEND=scalar cargo test -p epochfork-core -p epochfork-codec -p epochfork-cuda

# 4. Operator CLI
cargo build --release -p epochfork-cli
./target/release/epochfork doctor --json
./target/release/epochfork bench --elems 262144 --iters 8 --json

# 5. Pure-Python debug & 10-adapter suite (zero PyTorch / native wheel required)
PYTHONPATH=python pytest -v tests/python/test_waves1_9_adapters.py

# 6. Full native wheel + GPU test suite
maturin develop --release -m crates/epochfork-py/Cargo.toml
pytest -v tests/python
```

---

## Latest Verified Test Matrix (Colab High-RAM CPU + NVIDIA L4 `sm_89` / AVX-512)

Full machine-readable report: [`benchmarks/colab_waves1_9_validation_report.json`](benchmarks/colab_waves1_9_validation_report.json).

- **Zig Kernels (`zig 0.17.1`):** Wave 0 x64 **9/9 PASS**, Wave 1–9 x64 `fast_v2.zig` **8/8 PASS**, ARM64 NEON+SVE2 cross-build **PASS**.
- **CUDA Fatbins (`nvcc 13.0.88`, `sm_75..sm_120` + PTX):** `pack_unpack.cu` (`142,544B`) **PASS**, `v2_kernels.cu` (`330,752B`, 0 warnings) **PASS**.
- **Rust Workspace (`rustc 1.100.1`, `RUSTFLAGS="-D warnings"`):** **18/18 crates check clean**, **217/217 workspace unit tests PASS**, **45/45 scalar-backend differential tests PASS**, **49/49 GPU crate tests PASS**.
- **CLI v2 (`epochfork` release):** `doctor`, `tui`, `diag-dump`, `sdc-check`, and scalar-vs-auto bit-exact `bench` parity **PASS**.
- **Python Suite (`Python 3.13`, `pytest 9.2`):** **16/16 pure-Python** (no wheel, normal & `-O`) + **44/44 full wheel+GPU** (normal & `-O`) **PASS**.
- **Live L4 GPU E2E (`colab/run_g4_validation.py`):** **4/4 suites PASS** — bit-exact CUDA vs Zig AVX-512 (`99.90%` BF16 high-byte zero collapse, `0.53 ms` for 524K elems), 109.5M Llama BF16 (`98.9%` packing density, `42,683 tok/s`, `2.13x` delta compression, bit-exact restore), `SIGKILL` elastic resume (`96/96` exact unique docs), and TLS 1.3 Hub + spike culprit ranking.

---

## Documentation

- [Architecture & Crate Contracts](docs/ARCHITECTURE_CONTRACTS.md)
- [Debugging, Failpoints & Colab Guide](docs/DEBUGGING_GUIDE.md)
- [Flagship Master Plan (Waves 0–9)](docs/MASTER_PLAN.md)

## License

Dual-licensed under **MIT OR Apache-2.0**.
