# EpochFork Waves 1–9 Architecture Contracts & Coding Rules

> Single source of truth for all parallel Wave 1–9 crates, modules, binary formats, traits, and debugging hooks.

## 1. Non-Negotiable Build & Dependency Rules
1. **ZERO new uncached external crates.** Every `Cargo.toml` may ONLY depend on `std`, workspace-internal crates (`epochfork-*`), and the locked `[workspace.dependencies]` already in root `Cargo.toml`:
   - `anyhow`, `thiserror`, `serde` (`derive`), `ciborium`, `blake3`, `getrandom`, `libc`, `socket2`, `zstd`, `roaring`, `crossbeam-channel`, `libloading`, `clap` (`derive`, `env`), `hex`, `tokio` (`rt-multi-thread`, `net`, `io-util`, `sync`, `time`, `macros`, `fs`, `signal`), `rustls`, `tokio-rustls`, `rcgen`, `pyo3`, `windows-sys`.
   - Do **NOT** add `serde_json`, `rayon`, `quinn`, `ratatui`, `parquet`, `arrow`, `reqwest`, `sha2`, `hmac`, `memmap2`, `io-uring`, or any other uncached external crate! Implement compact JSON serialization using `epochfork_core::debug::json_escape`, threadpools using `std::thread` + `crossbeam-channel`, SHA-256/HMAC-SHA256/SigV4 in pure Rust, and HTTP/TLS using `tokio` + `tokio-rustls`.
2. **Rust Edition 2021 + `RUSTFLAGS="-D warnings"` clean on BOTH Windows and Linux:**
   - Gate platform-specific imports (`windows_sys`, `libc`, `std::os::windows`, `std::os::unix`) strictly inside `#[cfg(windows)]` / `#[cfg(unix)]` blocks so neither platform produces unused import/variable warnings.
   - Zero `todo!()`, `unimplemented!()`, dead code, or unused `mut` / variables.
3. **100% Wave 0 Backwards Compatibility:**
   - Never break or remove existing Wave 0 public APIs, struct fields, or test fixtures.
   - New fields on serialized structs must use `#[serde(default)]`.

## 2. Universal Debugging & Fault-Injection Contract (`epochfork_core::debug`)
Every new crate and v2 module MUST wire:
- `epochfork_core::debug::{check_failpoint, check_invariant, debug_config, record_event, BackendOverride, DebugConfig, FailpointAction, InvariantMode}`
- **Failpoint naming convention:** `"<crate_short>.<op>.<point>"`, e.g.:
  - `io.read_block.before_read`, `io.cache.evict`
  - `codec.cas.before_commit`, `codec.delta.encode`
  - `store_v2.write_shard.before_rename`, `pack_v2.ring.acquire`
  - `ckpt_v2.save.before_commit`, `ckpt_v2.compact.before_swap`
  - `dist_ckpt.barrier.before_commit`, `dist_ckpt.reshard.copy`
  - `curriculum.mixer.next`, `objstore.get_range.before_net`, `objstore.multipart.before_complete`
  - `ingest.pipeline.emit_shard`, `rl.wal.before_append`, `rl.weight_sync.push`
  - `lineage_v2.wal.rotate`, `forensics.sdc.replay`, `net_v2.mux.dispatch`, `telemetry.http.serve`
- **Config validation:** Every public `*Config` struct implements `Default`, `Debug`, `Clone`, and `pub fn validate(&self) -> Result<(), ...>`.
- **Pluggable mockable traits:** Every I/O, network, GPU, and distributed coordination component exposes a clean trait with BOTH a production backend AND an in-memory deterministic mock backend for zero-GPU / zero-network debugging.

## 3. Workspace Dependency DAG (Acyclic — Strict Layer Ordering)
- **Layer 0 (Native Kernels):** `kernels/cpu-x64`, `kernels/cpu-arm64`, `kernels/cuda`
- **Layer 1 (Core & Runtime):**
  - `epochfork-core` (leaf)
  - `epochfork-io` -> `epochfork-core`
  - `epochfork-cuda` -> `epochfork-core`
- **Layer 2 (Storage, Codecs, Cloud & Ingest):**
  - `epochfork-codec` -> `epochfork-core`
  - `epochfork-store` -> `epochfork-core`, `epochfork-io` (optional/additive)
  - `epochfork-objstore` -> `epochfork-core`
  - `epochfork-ingest` -> `epochfork-core`, `epochfork-store`
- **Layer 3 (Data Plane, Curriculum & RL):**
  - `epochfork-pack` -> `epochfork-core`, `epochfork-cuda`, `epochfork-store`
  - `epochfork-curriculum` -> `epochfork-core`
  - `epochfork-rl` -> `epochfork-core`, `epochfork-codec`
- **Layer 4 (Checkpointing & Distributed Resharding):**
  - `epochfork-ckpt` -> `epochfork-core`, `epochfork-cuda`, `epochfork-codec`
  - `epochfork-dist-ckpt` -> `epochfork-core`, `epochfork-codec`, `epochfork-ckpt`
- **Layer 5 (Lineage & Forensics):**
  - `epochfork-lineage` -> `epochfork-core`, `epochfork-store`, `epochfork-ckpt`
  - `epochfork-forensics` -> `epochfork-core`, `epochfork-lineage`
- **Layer 6 (Network, Telemetry, CLI & Python):**
  - `epochfork-net` -> `epochfork-core`, `epochfork-store`, `epochfork-ckpt`
  - `epochfork-telemetry` -> `epochfork-core`
  - `epochfork-cli` -> all operator crates
  - `epochfork-py` + `python/epochfork/`

## 4. Binary Magic Headers (Domain-Separated)
- `.epfk` v1: `b"EPFK\x01\x00\x00\x00"` (untouched)
- `.epfk` v2: `b"EPFK\x02\x00\x00\x00"`
- `EPWALv2` segmented WAL: `b"EPWAL\x02\x00\x00"` + sparse index `.epidx`: `b"EPIDX\x01\x00\x00"`
- `.epbundle` v2: `b"EPBND\x02\x00\x00"`
- CAS blob header: `b"EPCAS\x01\x00\x00"`
- RL rollout WAL: `b"EPRLW\x01\x00\x00"`
- EFN2 full-duplex mux frame magic: `b"EFN2"`
- SafeTensors v1: 8-byte LE header length + UTF-8 JSON header + raw tensor bytes
- GGUF v3: `b"GGUF"` + `u32(3)` LE version + `u64` tensor count + `u64` kv count
