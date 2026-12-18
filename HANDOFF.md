# EpochFork — Saved Progress & Resume / Setup Guide

**Repository:** `https://github.com/Elephantpanda6/EpochFork`  
**Branch:** `main`  
**Current Milestone:** Waves 0–9 complete and verified (18-crate Rust workspace, Zig x64 + ARM64 kernels, CUDA 13.0 v1/v2 multi-SM fatbins, 10 Python framework adapters, CLI v2, and live Colab L4 GPU + CPU validation — see `benchmarks/colab_waves1_9_validation_report.json` and `docs/DEBUGGING_GUIDE.md`).

---

## 1. Completed & Verified State

All **6 implementation phases** plus a full **7-slice pre-release bug-fixing round (99/99 findings resolved)** are complete and verified locally on Windows x86-64 (`AVX2`, RTX 4060 `sm_89`):

| Layer | Status | Verified Gate |
|---|---|---|
| **Zig SIMD Kernels** (`kernels/cpu-x64`, `build.zig`) | Complete | `zig build test -j1`: **8/8 passed** (`x86_64`, `x86_64_v3` AVX2, `x86_64_v4` AVX-512 isolated units; full psABI `CPUID`+`XGETBV` checks; baseline `epfk_sse42_crc32c`; Linux `.pic = true`) |
| **Rust Core Workspace** (`crates/epochfork-{core,store,cuda,pack,ckpt,lineage,net,cli}`) | Complete | `RUSTFLAGS="-D warnings" cargo test --workspace --exclude epochfork-py -j1`: **70/70 passed, 0 warnings** (includes live RTX 4060 CUDA tests, Windows overlapped event I/O concurrency tests, v2 WAL `EPWALv2\0` + legacy v1 G4 fixture tests, TLS 1.3 Hub + credit flow-control + path-safety tests) |
| **CLI Binary** (`target/release/epochfork.exe`) | Built & Verified | `cargo build --release -p epochfork-cli -j1` + `.\target\release\epochfork.exe hwinfo` (`x86_64_v3` + RTX 4060 `8187 MiB`) |
| **Python / PyTorch Wheel** (`crates/epochfork-py`, `python/epochfork`, `pyproject.toml`) | Built & Verified | `maturin develop --release --uv -j 1` (`0` warnings); **`24/24` pytest passed** under both normal `python` and `python -O` (`tests/python/test_rtx4060_e2e.py`, `test_time_travel_rtx4060.py`, `test_phase5_6_e2e.py`, `test_audit_regressions.py`) |
| **Prior Colab G4 Blackwell Run** (`benchmarks/g4_validation_report.json`, `benchmarks/g4_spike_export/`) | Verified (pre-audit) | `109.53M` Llama BF16 (`148,355.8 tok/s`, `2.09×` O(1) delta vs `torch.save`), `SIGKILL` elastic resume (`96/96`), cross-arch G4 → RTX 4060 `replay_blame` (`doc_id=55` #1, `15.3×` separation) |

### Key Commit History
- `053a415` — Phases 1–2: Zig x86-64 SIMD kernels, `.epfk` shard store, CUDA Driver API, elastic packer, `PyO3`/`DLPack` bridge, CLI.
- `fa74231` — Phases 3–4: Async ordered-float delta checkpointer, `BLAKE3`-chained WAL, MAD spike watchdog, zero-copy `branch`, `.epbundle` `blame`, `O(log N)` `bisect`.
- `0ea994d` — Phases 5–6: TLS 1.3 multiplexed Hub RPC, 77 KiB multi-SM CUDA fatbin, Colab G4 Blackwell + local RTX 4060 E2E validation.
- `04f89e8` — Pre-release audit & bug-fixing round: all `99/99` defects (`10` P0, `43` P1, `35` P2, `11` P3) fixed with regression tests across Waves 0–4.

---

## 2. Local Windows Setup & Verification Commands (PowerShell 5.1)

> Note: On this Windows low-RAM host, always serialize builds with `-j1` and use `;` (never `&&`/`||`) in PowerShell 5.1.

```powershell
Set-Location <REPO_ROOT>

# 1. Zig SIMD kernel tests
zig build test -j1 --summary all

# 2. Rust workspace tests (strict zero warnings)
$env:RUSTFLAGS = "-D warnings"
cargo test --workspace --exclude epochfork-py -j1

# 3. Release CLI build & hardware smoke check
cargo build --release -p epochfork-cli -j1
.\target\release\epochfork.exe hwinfo

# 4. Rebuild Python native extension into .venv and run full pytest (normal + -O)
$env:VIRTUAL_ENV = "<REPO_ROOT>\.venv"
$env:PYO3_PYTHON = "<REPO_ROOT>\.venv\Scripts\python.exe"
.\.venv\Scripts\maturin.exe develop --release --uv -j 1
.\.venv\Scripts\python.exe -m pytest tests\python -v
.\.venv\Scripts\python.exe -O -m pytest tests\python -v
```

---

## 3. Pending Follow-Up: Colab G4 (Linux `AVX-512` + Blackwell `sm_120`) Pass

`kernels/cuda/src/pack_unpack.cu` and `colab/build_fatbin.py` were updated in commit `04f89e8` with:
- Grid-stride loops in `epfk_unpack_u16_to_i64`, `epfk_delta_encode_bf16_gpu`, and `epfk_delta_decode_bf16_gpu` (`CUDA-07`).
- `n_docs == 0` pad fill and `int64_t` lower/upper bounds in `epfk_build_varlen_positions` (`CUDA-08`).
- Baseline `compute_90` PTX alongside `compute_120` PTX (for `sm_100` B100/B200 JIT) + `nvcc` version gating + atomic `.tmp` publish (`CUDA-10`).

Because `nvcc` is not installed locally on Windows, `kernels/cuda/epochfork_kernels.fatbin` is still the pre-audit binary, and `crates/epochfork-cuda/src/kernels.rs` intentionally keeps prebuilt-fatbin guards active (`n.div_ceil(256) <= i32::MAX` without `65_535` grid-stride capping, and rejecting `n_docs == 0 && total_tokens > 0`) until the fatbin is rebuilt.

### Steps to Run Later on Colab G4

1. **Check Colab CCU balance and active sessions (read-only, zero CCU burn):**
   ```powershell
   wsl -d Ubuntu -- /root/.local/bin/colab usage
   wsl -d Ubuntu -- /root/.local/bin/colab sessions
   ```
   *(If `ple-vllm` is still active with high GPU utilization, prefer a fresh ephemeral G4 via `colab run --gpu G4` so benchmarks do not contend with `llama-server`.)*

2. **Rebuild `epochfork_kernels.fatbin` and run Linux `AVX-512` + `sm_120` validation on an ephemeral G4:**
   - Upload the repo archive (excluding `target/`, `.venv/`, `.git/`, `zig-out/`, `.zig-cache/`).
   - Run `python3 colab/build_fatbin.py` (`nvcc >= 12.8`) and download the updated `kernels/cuda/epochfork_kernels.fatbin` back to `<REPO_ROOT>/kernels/cuda/epochfork_kernels.fatbin`.
   - Run `python3 colab/g4_setup_and_build.py` (Zig `AVX-512` tests + Cargo workspace tests + Linux `cp313` wheel) and `python3 colab/run_g4_validation.py`.

3. **After downloading the rebuilt `epochfork_kernels.fatbin` locally:**
   - Optionally enable the `65_535` grid-stride cap (`CUDA-07`) and `n_docs == 0` GPU pad fill (`CUDA-08`) in `crates/epochfork-cuda/src/kernels.rs`.
   - Re-run local Windows verification (`cargo test -p epochfork-cuda -j1`, `maturin develop --release --uv -j 1`, and `pytest tests\python -v`) to confirm the new multi-SM fatbin on RTX 4060 (`sm_89`).
   - Commit the refreshed `kernels/cuda/epochfork_kernels.fatbin` and `benchmarks/g4_validation_report.json`.

---

## 4. Optional Next Milestones

- **GitHub Repository:** Published at `https://github.com/Elephantpanda6/EpochFork`.
- **Documentation & Packaging:** Add a public-facing `README.md` and build redistributable wheels (`maturin build --release -j 1`) for Windows `cp312` and Linux `cp313`.
