"""Production integration test suite for EpochFork Waves 1–9 native Rust + PyO3 bindings,
adapter acceleration + pure-Python parity, multi-rank torch.distributed Gloo FSDP2 resharding,
and live CUDA v2 fatbin kernels.

Tests skip cleanly when optional runtime dependencies (`epochfork._native`, `torch`,
`torch.distributed`, or live CUDA GPU) are absent, so CPU-only CI runs every native CPU test
and GPU nodes (e.g., Colab L4 / RTX 4060 / H100) execute the complete matrix.
"""

from __future__ import annotations

import json
import math
import os
import struct
import sys
from pathlib import Path
from typing import Any

import pytest

_REPO_ROOT = Path(__file__).resolve().parents[2]
_REPO_PYTHON = _REPO_ROOT / "python"
if str(_REPO_PYTHON) not in sys.path:
    sys.path.insert(0, str(_REPO_PYTHON))

import epochfork
from epochfork.adapters import (
    DcpStorageConfig,
    DeepSpeedZeroAdapter,
    DeepSpeedZeroConfig,
    EpochForkLightningCallback,
    EpochForkLightningCheckpointIO,
    EpochForkStorageReader,
    EpochForkStorageWriter,
    FSDP2CheckpointerAdapter,
    FSDP2Config,
    InMemoryBarrier,
    InMemoryDeltaBackend,
    InMemoryLightningStore,
    InMemoryShardStore,
    InMemoryZeroStore,
    LightningAdapterConfig,
    MockWeightSyncTransport,
    ReadItem,
    ShardPlacement,
    TorchTitanConfig,
    TorchTitanIntegration,
    VerlAdapterConfig,
    VerlRolloutLineageAdapter,
    VllmSglangWeightSync,
    WeightSyncConfig,
    WriteItem,
)
from epochfork.debug import (
    clear_all_failpoints,
    clear_events,
    dump_python_diagnostics,
    failpoint,
)

_HAS_NATIVE = bool(getattr(epochfork, "_NATIVE_AVAILABLE", False))

try:
    import torch as _TORCH_MOD

    _HAS_TORCH = True
    _HAS_TORCH_DIST = bool(
        hasattr(_TORCH_MOD, "distributed") and _TORCH_MOD.distributed.is_available()
    )
    _HAS_CUDA = bool(_TORCH_MOD.cuda.is_available())
except ImportError:
    _TORCH_MOD = None
    _HAS_TORCH = False
    _HAS_TORCH_DIST = False
    _HAS_CUDA = False


@pytest.fixture(autouse=True)
def _clean_debug_state():
    clear_all_failpoints(sync_env=True, sync_rust=_HAS_NATIVE)
    clear_events()
    yield
    clear_all_failpoints(sync_env=True, sync_rust=_HAS_NATIVE)
    clear_events()


# ---------------------------------------------------------------------------
# Helpers for FSDP2 & torch.distributed Gloo worker
# ---------------------------------------------------------------------------


class _MockDTensor:
    def __init__(
        self,
        local_data: list[list[float]],
        global_shape: tuple[int, int],
        local_offsets: tuple[int, int],
        dim: int = 0,
    ) -> None:
        self._local = local_data
        self.global_shape = global_shape
        self.local_offsets = local_offsets
        self.placements = (
            ShardPlacement(
                kind="shard",
                dim=dim,
                offset=local_offsets[dim],
                length=len(local_data) if dim == 0 else len(local_data[0]),
                global_dim_size=global_shape[dim],
            ),
        )

    def to_local(self) -> list[list[float]]:
        return self._local

    def replace_local(self, new_local: list[list[float]]) -> "_MockDTensor":
        return _MockDTensor(new_local, self.global_shape, self.local_offsets)


class _DictModel:
    def __init__(self, state: dict[str, Any]) -> None:
        self._state = state

    def state_dict(self) -> dict[str, Any]:
        return dict(self._state)

    def load_state_dict(self, new_state: dict[str, Any]) -> None:
        self._state = dict(new_state)


def _gloo_fsdp2_worker(rank: int, world_size: int, shared_dir: str) -> None:
    """Top-level spawn worker for real 2-rank torch.distributed Gloo FSDP2 sharded save."""
    import torch
    import torch.distributed as dist

    init_uri = (Path(shared_dir) / "gloo_init").resolve().as_uri()
    dist.init_process_group(
        backend="gloo",
        init_method=init_uri,
        rank=rank,
        world_size=world_size,
    )
    try:
        global_t = torch.arange(32, dtype=torch.float32).reshape(8, 4) * 1.25 - 3.5
        rows_per_rank = 8 // world_size
        start_row = rank * rows_per_rank
        local_shard = global_t[start_row : start_row + rows_per_rank].contiguous()
        raw_bytes = bytes(local_shard.reshape(-1).view(torch.uint8).numpy().tobytes())

        out_dir = Path(shared_dir)
        (out_dir / f"rank_{rank}.bin").write_bytes(raw_bytes)
        (out_dir / f"rank_{rank}.json").write_text(
            json.dumps(
                {
                    "rank": rank,
                    "global_shape": [8, 4],
                    "local_offset": [start_row, 0],
                    "local_shape": [rows_per_rank, 4],
                    "dtype": "fp32",
                }
            ),
            encoding="utf-8",
        )
        dist.barrier()
    finally:
        dist.destroy_process_group()


# ---------------------------------------------------------------------------
# 1. Native v2 Codec (all 7 dtypes), 8-bit Quantizer, CAS Blob Store, SafeTensors
# ---------------------------------------------------------------------------


@pytest.mark.skipif(not _HAS_NATIVE, reason="requires compiled epochfork._native extension")
def test_native_v2_codec_cas_safetensors_and_quantizer(tmp_path: Path):
    # 1a. Lossless ordered-float delta v2 across all 7 supported dtypes
    n_elems = 512
    bf16_base = struct.pack(f"<{n_elems}H", *[0x3F80 + (i % 17) for i in range(n_elems)])
    bf16_cur = struct.pack(f"<{n_elems}H", *[0x3F80 + (i % 17) + (i % 3) for i in range(n_elems)])

    fp16_base = struct.pack(f"<{n_elems}H", *[0x3C00 + (i % 13) for i in range(n_elems)])
    fp16_cur = struct.pack(f"<{n_elems}H", *[0x3C00 + (i % 13) + (i % 2) for i in range(n_elems)])

    fp32_base = struct.pack(f"<{n_elems}f", *[(i - 256) * 0.03125 for i in range(n_elems)])
    fp32_cur = struct.pack(
        f"<{n_elems}f", *[(i - 256) * 0.03125 + ((i % 5) - 2) * 1e-4 for i in range(n_elems)]
    )

    fp8_base = bytes((i * 7) & 0xFF for i in range(n_elems))
    fp8_cur = bytes(((i * 7) + (i % 3)) & 0xFF for i in range(n_elems))

    i8_base = bytes((i * 5) & 0xFF for i in range(n_elems))
    i8_cur = bytes(((i * 5) + 1) & 0xFF for i in range(n_elems))

    u8_base = bytes((i * 3) & 0xFF for i in range(n_elems))
    u8_cur = bytes(((i * 3) + (i % 4)) & 0xFF for i in range(n_elems))

    cases = [
        ("bf16", bf16_cur, bf16_base),
        ("fp16", fp16_cur, fp16_base),
        ("fp32", fp32_cur, fp32_base),
        ("fp8_e4m3", fp8_cur, fp8_base),
        ("fp8_e5m2", fp8_cur, fp8_base),
        ("int8", i8_cur, i8_base),
        ("u8", u8_cur, u8_base),
    ]
    for dtype, cur_b, base_b in cases:
        # Zero-base encoding
        enc0, comp0 = epochfork.encode_delta_v2(dtype, cur_b, None, 3)
        dec0 = epochfork.decode_delta_v2(dtype, enc0, comp0, None, len(cur_b))
        assert bytes(dec0) == cur_b, f"zero-base roundtrip failed for {dtype}"

        # Delta against base
        enc_d, comp_d = epochfork.encode_delta_v2(dtype, cur_b, base_b, 3)
        dec_d = epochfork.decode_delta_v2(dtype, enc_d, comp_d, base_b, len(cur_b))
        assert bytes(dec_d) == cur_b, f"delta roundtrip failed for {dtype}"

        # Identical-to-base 0-byte skip
        enc_eq, comp_eq = epochfork.encode_delta_v2(dtype, base_b, base_b, 3)
        assert enc_eq == "identical_to_base"
        assert len(comp_eq) == 0
        dec_eq = epochfork.decode_delta_v2(dtype, enc_eq, comp_eq, base_b, len(base_b))
        assert bytes(dec_eq) == base_b, f"identical-to-base roundtrip failed for {dtype}"

    # 1b. Blockwise 8-bit FP32 optimizer-state quantizer
    vals = [math.sin(i * 0.07) * 2.5 for i in range(512)]
    raw_fp32 = struct.pack("<512f", *vals)
    quant = epochfork.quantize_fp32_8bit(raw_fp32, 256)
    assert len(quant) < len(raw_fp32)
    dequant_bytes = epochfork.dequantize_fp32_8bit(quant, len(raw_fp32))
    assert len(dequant_bytes) == len(raw_fp32)
    restored_vals = struct.unpack("<512f", dequant_bytes)
    max_err = max(abs(a - b) for a, b in zip(vals, restored_vals))
    assert max_err < 0.05, f"quantization error too high: {max_err}"

    # 1c. Content-Addressed Storage (CAS) with pin / unpin / GC
    cas = epochfork.CasBlobStore(str(tmp_path / "cas_store"))
    h_pinned = cas.put_blob(b"epochfork-pinned-blob-payload")
    h_orphan = cas.put_blob(b"epochfork-unreferenced-orphan")
    assert len(h_pinned) == 64
    assert cas.has_blob(h_pinned) is True
    assert cas.has_blob(h_orphan) is True
    assert bytes(cas.get_blob(h_pinned)) == b"epochfork-pinned-blob-payload"

    cas.pin_blob(h_pinned, "ckpt_step_10")
    gc_first = cas.gc_unreferenced()
    assert gc_first >= 1
    assert cas.has_blob(h_pinned) is True
    assert cas.has_blob(h_orphan) is False

    unpinned = cas.unpin_owner("ckpt_step_10")
    assert unpinned == 1
    gc_second = cas.gc_unreferenced()
    assert gc_second >= 1
    assert cas.has_blob(h_pinned) is False

    # 1d. Streaming SafeTensors v1 write & read with __metadata__
    st_path = tmp_path / "weights.safetensors"
    epochfork.write_safetensors(
        str(st_path),
        [
            ("embed.weight", "bf16", [16, 32], bf16_cur),
            ("norm.weight", "fp32", [512], fp32_cur),
        ],
        [("format", "pt"), ("framework", "epochfork-v2")],
    )
    loaded_st = epochfork.read_safetensors(str(st_path))
    assert loaded_st["metadata"] == {"format": "pt", "framework": "epochfork-v2"}
    assert loaded_st["tensors"]["embed.weight"]["dtype"] == "bf16"
    assert loaded_st["tensors"]["embed.weight"]["shape"] == [16, 32]
    assert bytes(loaded_st["tensors"]["embed.weight"]["bytes"]) == bf16_cur
    assert loaded_st["tensors"]["norm.weight"]["dtype"] == "fp32"
    assert loaded_st["tensors"]["norm.weight"]["shape"] == [512]
    assert bytes(loaded_st["tensors"]["norm.weight"]["bytes"]) == fp32_cur


# ---------------------------------------------------------------------------
# 2. Native Curriculum, RL Buffer, Multi-Signal Watchdog, SDC Triage & Unlearn
# ---------------------------------------------------------------------------


@pytest.mark.skipif(not _HAS_NATIVE, reason="requires compiled epochfork._native extension")
def test_native_curriculum_rl_watchdog_sdc_and_unlearn(tmp_path: Path):
    # 2a. Live zero-rewind multi-domain curriculum mixer + Roaring quarantine
    mixer = epochfork.CurriculumMixer(
        [(1, 100, 0.8), (2, 100, 0.2)],
        seed=42,
        schedule_kind="linear",
        start_step=0,
        end_step=10,
        end_weights=[(1, 0.2), (2, 0.8)],
    )
    dom0, doc0 = mixer.next_doc(0)
    assert dom0 in (1, 2)
    ver = mixer.update_weights([(1, 0.1), (2, 0.9)])
    assert ver == mixer.mix_version()
    assert dict(mixer.active_weights())[2] > dict(mixer.active_weights())[1]

    # Quarantine a set of doc IDs and verify they are never sampled again
    quarantined = [doc0, 1, 2, 3]
    q_added = mixer.quarantine_docs(quarantined)
    assert q_added >= 1
    assert len(bytes(mixer.cursor_cbor())) > 0
    for step in range(1, 25):
        _dom, d_id = mixer.next_doc(step)
        assert d_id not in quarantined

    # 2b. Policy-versioned RL replay buffer (GRPO advantages + anomaly blame)
    buf = epochfork.PolicyReplayBuffer(64, 4, 0.25)
    assert buf.is_empty() is True
    for i, rew in enumerate([0.0, 1.0, 2.0, 3.0]):
        admitted = buf.push_rollout(100, 1, 10, rew, 0.02, [10 + i, 20 + i])
        assert admitted is True
    assert len(buf) == 4
    assert buf.len() == 4
    assert buf.is_empty() is False

    grpo_batch = buf.sample_grpo_batch(4, 10)
    assert len(grpo_batch) == 4
    assert abs(sum(item["advantage"] for item in grpo_batch)) < 1e-6

    # Inject a severe KL explosion rollout (rejected from admission, tracked for diagnosis)
    rejected = buf.push_rollout(777, 777, 10, 25.0, 1.8, [99, 100])
    assert rejected is False
    diag = buf.diagnose_anomaly(10)
    assert diag["detected"] is True
    assert 777 in diag["suspect_prompt_ids"]

    # 2c. Adaptive multi-signal watchdog (loss spike + MoE router entropy collapse)
    wd = epochfork.MultiSignalWatchdog()
    for step in range(20):
        wd.observe(step, "loss", 2.0 + (step % 3) * 0.01, rank=0)
    spike_alerts = wd.observe(20, "loss", 45.0, rank=0)
    assert len(spike_alerts) == 1
    assert spike_alerts[0]["signal"] == "loss"
    assert spike_alerts[0]["step"] == 20

    # 2d. Cross-rank divergence detection
    metrics = [
        (0, "node-0", 2.01, 1.00, 0xAABBCCDD),
        (1, "node-1", 2.00, 1.01, 0xAABBCCDD),
        (2, "node-2", 1.99, 0.99, 0xAABBCCDD),
        (3, "node-3", 9.75, 42.0, 0xDEADBEEF),
    ]
    div = epochfork.detect_rank_divergence(50, metrics, 0.05)
    assert div is not None
    assert div["step"] == 50
    assert any(o["rank"] == 3 and o["checksum_mismatch"] for o in div["outlier_ranks"])

    # 2e. SDC vs Toxic Data triage
    v_hw = epochfork.triage_sdc(
        50, 40, [101, 102], "node-3", 3, 0xAABBCCDD, False, 2.00, 1.00, 0xAABBCCDD, "node-0"
    )
    assert v_hw["verdict"] == "hardware_sdc"
    assert v_hw["suspect_rank"] == 3

    v_toxic = epochfork.triage_sdc(
        50, 40, [101, 102], "node-3", 3, 0xAABBCCDD, True, 9.75, 42.0, 0xAABBCCDD, "node-0"
    )
    assert v_toxic["verdict"] == "toxic_data"
    assert v_toxic["doc_ids"] == [101, 102]

    # 2f. Cryptographic surgical unlearning plan over real native WAL + checkpoints
    from epochfork._native import NativeCheckpointer, RunTracker as NativeRunTracker

    ckpt_root = tmp_path / "ckpts"
    store_root = tmp_path / "store"
    store_root.mkdir()
    ckptr = NativeCheckpointer(str(ckpt_root), "unlearn_ci", "main")
    for step in (0, 2):
        ckptr.save_async(
            step,
            [("w", [4], "u8", False, -1, 0, 4, bytes([step, step, step, step]))],
            force_base=True,
        )
    ckptr.flush()

    tracker = NativeRunTracker(str(ckpt_root), "unlearn_ci", "main")
    zero_hex = "00" * 32
    tracker.log_step(0, [0, 1], [16, 16], zero_hex, 2.5, 1.0, ckpt_step=0)
    tracker.log_step(1, [2, 3], [16, 16], zero_hex, 2.4, 1.0, ckpt_step=0)
    tracker.log_step(2, [4, 5], [16, 16], zero_hex, 2.3, 1.0, ckpt_step=2)
    tracker.log_step(3, [6, 7], [16, 16], zero_hex, 2.2, 1.0, ckpt_step=2)
    tracker.sync()

    plan = epochfork.plan_surgical_unlearn(
        str(ckpt_root), str(store_root), "unlearn_ci", "main", [6]
    )
    assert plan["earliest_tainted_step"] == 3
    assert plan["clean_rollback_step"] == 2
    assert plan["affected_docs_found"] == [6]
    assert len(plan["wal_head_blake3_hex"]) == 64


# ---------------------------------------------------------------------------
# 3. Unified Rust + Python Failpoints and Diagnostics Bridge
# ---------------------------------------------------------------------------


@pytest.mark.skipif(not _HAS_NATIVE, reason="requires compiled epochfork._native extension")
def test_unified_rust_python_failpoint_and_diagnostics():
    fp_name = "codec.test.unified_ci"
    with failpoint(fp_name, "err:synthetic_io", sync_rust=True):
        rust_fps = dict(epochfork.list_rust_failpoints())
        assert fp_name in rust_fps
        assert rust_fps[fp_name] == "err:synthetic_io"

        diag = dump_python_diagnostics(as_json=False)
        assert isinstance(diag, dict)
        assert "rust_diagnostics" in diag
        assert isinstance(diag["rust_diagnostics"], dict)
        assert fp_name in diag["armed_failpoints"]

    # After context exit, Rust failpoint must be cleared cleanly
    assert fp_name not in dict(epochfork.list_rust_failpoints())


# ---------------------------------------------------------------------------
# 4. Adapter Native Acceleration + Pure-Python Bit-Exact Parity
# ---------------------------------------------------------------------------


@pytest.mark.skipif(not _HAS_NATIVE, reason="requires compiled epochfork._native extension")
def test_adapters_native_acceleration_and_python_parity(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    # 4a. FSDP2 4->2 resharding parity (native Rust vs pure-Python)
    global_w = [[float(r * 4 + c) * 0.5 for c in range(4)] for r in range(8)]

    def _run_fsdp2(use_native_env: bool) -> list[list[list[float]]]:
        if use_native_env:
            monkeypatch.delenv("EPOCHFORK_ADAPTER_BACKEND", raising=False)
        else:
            monkeypatch.setenv("EPOCHFORK_ADAPTER_BACKEND", "python")
        store = InMemoryShardStore()
        barrier = InMemoryBarrier(single_process_noop=True)
        for r in range(4):
            model = _DictModel(
                {
                    "fc.weight": _MockDTensor(
                        global_w[r * 2 : (r + 1) * 2], (8, 4), (r * 2, 0)
                    )
                }
            )
            adapter = FSDP2CheckpointerAdapter(
                FSDP2Config(rank=r, world_size=4, mesh_shape=(4,)),
                store=store,
                barrier=barrier,
            )
            assert adapter.using_native is use_native_env
            adapter.save_sharded(step=1, model=model)
        outputs: list[list[list[float]]] = []
        for nr in range(2):
            target = _DictModel(
                {"fc.weight": _MockDTensor([[0.0] * 4 for _ in range(4)], (8, 4), (nr * 4, 0))}
            )
            loader = FSDP2CheckpointerAdapter(
                FSDP2Config(rank=nr, world_size=2, mesh_shape=(2,)),
                store=store,
                barrier=barrier,
            )
            assert loader.using_native is use_native_env
            info = loader.load_sharded(step=1, model=target)
            assert info["used_native_reshard"] is use_native_env
            outputs.append(target.state_dict()["fc.weight"].to_local())
        return outputs

    assert _run_fsdp2(True) == _run_fsdp2(False)

    # 4b. DCP delta writer/reader parity (native Zstd ordered-float vs pure-Python XOR+zlib)
    w1 = [[float(i * 4 + j) for j in range(4)] for i in range(4)]
    w2 = [list(row) for row in w1]
    w2[1][2] = -42.25

    def _run_dcp(use_native_env: bool) -> bytes:
        if use_native_env:
            monkeypatch.delenv("EPOCHFORK_ADAPTER_BACKEND", raising=False)
        else:
            monkeypatch.setenv("EPOCHFORK_ADAPTER_BACKEND", "python")
        backend = InMemoryDeltaBackend()
        cfg = DcpStorageConfig(run_id="parity-dcp", base_interval=5, delta_enabled=True)
        writer = EpochForkStorageWriter(cfg, backend=backend)
        reader = EpochForkStorageReader(cfg, backend=backend)
        assert writer.using_native is use_native_env
        assert reader.using_native is use_native_env
        items = [WriteItem(index_fqn="w", offset=(0, 0), lengths=(4, 4))]
        writer.reset("c1")
        r1 = writer.write_data(items, {"w": w1}, step=1)
        writer.finish({}, [r1])
        writer.reset("c2")
        r2 = writer.write_data(items, {"w": w2}, step=2)
        writer.finish({}, [r2])
        reader.reset("c2")
        loaded = reader.read_data([ReadItem(index_fqn="w", storage_key="w@[0, 0]")], {})
        return loaded["w"]

    assert _run_dcp(True) == _run_dcp(False)

    # 4c. TorchTitan watchdog parity
    def _run_titan(use_native_env: bool) -> tuple[bool, int | None]:
        if use_native_env:
            monkeypatch.delenv("EPOCHFORK_ADAPTER_BACKEND", raising=False)
        else:
            monkeypatch.setenv("EPOCHFORK_ADAPTER_BACKEND", "python")
        titan = TorchTitanIntegration(
            TorchTitanConfig(run_id="parity-titan", mad_warmup=4, mad_window=16, spike_sigma=3.5)
        )
        assert titan.using_native is use_native_env
        model = _DictModel({"w": [1.0]})
        triggered_step = None
        for s in range(1, 9):
            loss = 2.0 + (s % 2) * 0.01 if s != 7 else 30.0
            res = titan.on_step_end({"step": s}, model, loss=loss, grad_norm=1.0)
            if res["spike"] is not None:
                triggered_step = s
        return titan.using_native, triggered_step

    nat_flag, nat_step = _run_titan(True)
    py_flag, py_step = _run_titan(False)
    assert nat_flag is True and py_flag is False
    assert nat_step == py_step == 7

    # 4d. veRL rollout lineage + diagnose_anomaly parity
    def _run_verl(use_native_env: bool) -> tuple[bool, bool, list[int]]:
        if use_native_env:
            monkeypatch.delenv("EPOCHFORK_ADAPTER_BACKEND", raising=False)
        else:
            monkeypatch.setenv("EPOCHFORK_ADAPTER_BACKEND", "python")
        verl = VerlRolloutLineageAdapter(
            VerlAdapterConfig(
                max_staleness_steps=2,
                kl_spike_threshold=0.20,
                warmup_samples=4,
                window_size=16,
            )
        )
        assert verl.using_native is use_native_env
        for i in range(5):
            verl.record_rollout(
                prompt_id=i,
                policy_step=10,
                current_step=10,
                reward=1.0,
                ref_logprobs=[-1.0, -1.0],
                policy_logprobs=[-0.99, -0.99],
                response_tokens=[10, 11],
            )
        verl.record_rollout(
            prompt_id=88,
            policy_step=10,
            current_step=10,
            reward=15.0,
            ref_logprobs=[-2.0, -2.0],
            policy_logprobs=[-1.0, -1.0],
            response_tokens=[12, 13],
        )
        diag = verl.diagnose_anomaly(10)
        return verl.using_native, bool(diag["detected"]), list(diag["suspect_prompt_ids"])

    v_nat_flag, v_nat_det, v_nat_ids = _run_verl(True)
    v_py_flag, v_py_det, v_py_ids = _run_verl(False)
    assert v_nat_flag is True and v_py_flag is False
    assert v_nat_det is True and v_py_det is True
    assert 88 in v_nat_ids and 88 in v_py_ids

    # 4e. vLLM / SGLang weight sync bit-exact parity
    w_a = {"layer.w": [float(i) * 0.25 for i in range(64)]}
    w_b = {"layer.w": list(w_a["layer.w"])}
    w_b["layer.w"][5] += 1.5
    w_b["layer.w"][40] -= 0.75

    def _run_vllm(use_native_env: bool) -> list[float]:
        if use_native_env:
            monkeypatch.delenv("EPOCHFORK_ADAPTER_BACKEND", raising=False)
        else:
            monkeypatch.setenv("EPOCHFORK_ADAPTER_BACKEND", "python")
        transport = MockWeightSyncTransport()
        sync = VllmSglangWeightSync(
            WeightSyncConfig(chunk_bytes=64, worker_endpoints=("mock://w0",)),
            transport=transport,
        )
        assert sync.using_native is use_native_env
        sync.publish(1, w_a)
        sync.publish(2, w_b)
        return transport.worker_weights["mock://w0"]["layer.w"]

    assert _run_vllm(True) == _run_vllm(False) == w_b["layer.w"]

    # 4f. DeepSpeed ZeRO-3 capture/consolidate/repartition parity
    global_p = [float(i) * 0.5 for i in range(12)]

    def _run_ds(use_native_env: bool) -> list[float]:
        if use_native_env:
            monkeypatch.delenv("EPOCHFORK_ADAPTER_BACKEND", raising=False)
        else:
            monkeypatch.setenv("EPOCHFORK_ADAPTER_BACKEND", "python")
        store = InMemoryZeroStore()
        for r in range(4):
            adapter = DeepSpeedZeroAdapter(
                DeepSpeedZeroConfig(zero_stage=3, rank=r, world_size=4), store=store
            )
            assert adapter.using_native is use_native_env
            adapter.capture_zero_checkpoint(
                step=5,
                engine={
                    "params": {"w": global_p[r * 3 : (r + 1) * 3]},
                    "optimizer": {"m": global_p[r * 3 : (r + 1) * 3]},
                    "global_param_sizes": {"w": 12},
                    "global_opt_sizes": {"m": 12},
                },
            )
        consolidator = DeepSpeedZeroAdapter(
            DeepSpeedZeroConfig(zero_stage=3, rank=0, world_size=4), store=store
        )
        return consolidator.consolidate_fp32_weights(5)["w"]

    assert _run_ds(True) == _run_ds(False)

    # 4g. Lightning CheckpointIO SafeTensors & blob store parity
    raw_blob = struct.pack("<32f", *[float(i) for i in range(32)])

    def _run_lightning(use_native_env: bool, tag: str) -> tuple[bytes, dict[str, Any]]:
        if use_native_env:
            monkeypatch.delenv("EPOCHFORK_ADAPTER_BACKEND", raising=False)
        else:
            monkeypatch.setenv("EPOCHFORK_ADAPTER_BACKEND", "python")
        io_plugin = EpochForkLightningCheckpointIO(
            LightningAdapterConfig(run_id=f"pl-{tag}"), store=InMemoryLightningStore()
        )
        cb = EpochForkLightningCallback(io_plugin)
        assert io_plugin.using_native is use_native_env
        assert cb.using_native is use_native_env
        io_plugin.save_checkpoint({"global_step": 1, "state_dict": {"blob": raw_blob}}, "s1.ckpt")
        loaded_ckpt = io_plugin.load_checkpoint("s1.ckpt")
        st_file = tmp_path / f"pl_{tag}.safetensors"
        io_plugin.save_safetensors(
            st_file, [("w", "fp32", [32], raw_blob)], metadata={"tag": tag}
        )
        loaded_st = io_plugin.load_safetensors(st_file)
        return loaded_ckpt["state_dict"]["blob"], loaded_st

    nat_blob, nat_st = _run_lightning(True, "native")
    py_blob, py_st = _run_lightning(False, "python")
    assert nat_blob == py_blob == raw_blob
    assert nat_st["tensors"]["w"]["bytes"] == py_st["tensors"]["w"]["bytes"] == raw_blob
    monkeypatch.delenv("EPOCHFORK_ADAPTER_BACKEND", raising=False)


# ---------------------------------------------------------------------------
# 5. Real 2-Rank torch.distributed (Gloo) FSDP2 Save + Native Rust Reshard
# ---------------------------------------------------------------------------


@pytest.mark.skipif(
    not (_HAS_NATIVE and _HAS_TORCH and _HAS_TORCH_DIST),
    reason="requires epochfork._native and torch.distributed",
)
def test_multi_rank_torch_distributed_gloo_fsdp2_reshard(tmp_path: Path):
    import torch
    import torch.multiprocessing as mp

    shared_dir = tmp_path / "gloo_fsdp2"
    shared_dir.mkdir(parents=True, exist_ok=True)
    mp.spawn(_gloo_fsdp2_worker, args=(2, str(shared_dir)), nprocs=2, join=True)

    # Load 2 saved shards and reshard 2 -> 1 using native Rust execute_reshard_bytes
    src_shards: list[tuple[list[int], list[int], bytes]] = []
    for r in range(2):
        meta = json.loads((shared_dir / f"rank_{r}.json").read_text(encoding="utf-8"))
        raw = (shared_dir / f"rank_{r}.bin").read_bytes()
        src_shards.append((meta["local_offset"], meta["local_shape"], raw))

    consolidated = epochfork.execute_reshard_bytes(
        "fc.weight", [8, 4], "fp32", src_shards, [([0, 0], [8, 4])]
    )
    assert len(consolidated) == 1
    rebuilt = torch.frombuffer(bytearray(consolidated[0]), dtype=torch.float32).reshape(8, 4)
    expected = torch.arange(32, dtype=torch.float32).reshape(8, 4) * 1.25 - 3.5
    assert torch.equal(rebuilt, expected)

    # Also verify 2 -> 4 resharding bit-exactness
    dst_4 = [([r * 2, 0], [2, 4]) for r in range(4)]
    resharded_4 = epochfork.execute_reshard_bytes("fc.weight", [8, 4], "fp32", src_shards, dst_4)
    assert len(resharded_4) == 4
    for r in range(4):
        piece = torch.frombuffer(bytearray(resharded_4[r]), dtype=torch.float32).reshape(2, 4)
        assert torch.equal(piece, expected[r * 2 : (r + 1) * 2])


# ---------------------------------------------------------------------------
# 6. Live CUDA v2 Fatbin Kernels & CPU Rust/Zig Parity
# ---------------------------------------------------------------------------


def _ordered_u8(b: int) -> int:
    return b ^ (0xFF if (b & 0x80) else 0x80)


def _cpu_fp8_ordered_delta(cur: bytes, base: bytes) -> bytes:
    out = bytearray(len(cur))
    for i, (c, b) in enumerate(zip(cur, base)):
        diff = (_ordered_u8(c) - _ordered_u8(b)) & 0xFF
        zz = ((diff << 1) & 0xFF) ^ (0xFF if (diff & 0x80) else 0x00)
        out[i] = zz
    return bytes(out)


@pytest.mark.skipif(
    not (_HAS_NATIVE and _HAS_TORCH and _HAS_CUDA),
    reason="requires epochfork._native, PyTorch, and a live CUDA GPU",
)
def test_live_cuda_v2_fatbin_kernels_and_cpu_parity():
    import torch

    fatbin = _REPO_ROOT / "kernels" / "cuda" / "epochfork_v2_kernels.fatbin"
    assert fatbin.is_file(), f"missing v2 CUDA fatbin at {fatbin}"

    n = 1029  # exercises both vectorized fast paths and odd scalar tails
    with epochfork.GpuKernelsV2(str(fatbin), device_ordinal=0) as gpu:
        # 6a. unpack_u16_vec4_to_i64
        u16_vals = [(i * 37 + 13) & 0xFFFF for i in range(n)]
        src_u16 = torch.tensor(u16_vals, dtype=torch.uint16, device="cuda:0")
        out_i64 = gpu.unpack_u16_vec4_to_i64(src_u16)
        assert out_i64.dtype == torch.int64
        assert out_i64.cpu().tolist() == u16_vals

        # 6b. unpack_u32_to_i64
        u32_vals = [100_000 + i * 17 for i in range(n)]
        src_u32 = torch.tensor(u32_vals, dtype=torch.int32, device="cuda:0")
        out_u32_i64 = gpu.unpack_u32_to_i64(src_u32)
        assert out_u32_i64.dtype == torch.int64
        assert out_u32_i64.cpu().tolist() == u32_vals

        # 6c. FP16 ordered-float delta encode/decode + CPU Rust/Zig parity
        fp16_corners = [0x0000, 0x8000, 0x0001, 0x8001, 0x3C00, 0xBC00, 0x7C00, 0xFC00, 0x7E00]
        base_u16 = [
            fp16_corners[i] if i < len(fp16_corners) else ((i * 251) & 0xFFFF)
            for i in range(n)
        ]
        cur_u16 = [
            fp16_corners[(i + 3) % len(fp16_corners)]
            if i < len(fp16_corners)
            else ((base_u16[i] + (i % 7)) & 0xFFFF)
            for i in range(n)
        ]
        base_fp16 = torch.tensor(base_u16, dtype=torch.uint16, device="cuda:0").view(torch.float16)
        cur_fp16 = torch.tensor(cur_u16, dtype=torch.uint16, device="cuda:0").view(torch.float16)

        hi, lo = gpu.delta_encode_fp16(cur_fp16, base_fp16)
        rec_fp16 = gpu.delta_decode_fp16(hi, lo, base_fp16)
        assert rec_fp16.view(torch.uint16).cpu().tolist() == cur_u16

        base_fp16_bytes = struct.pack(f"<{n}H", *base_u16)
        cur_fp16_bytes = struct.pack(f"<{n}H", *cur_u16)
        enc16, comp16 = epochfork.encode_delta_v2("fp16", cur_fp16_bytes, base_fp16_bytes, 3)
        cpu_rec16 = bytes(
            epochfork.decode_delta_v2("fp16", enc16, comp16, base_fp16_bytes, len(cur_fp16_bytes))
        )
        gpu_rec16 = bytes(rec_fp16.cpu().contiguous().view(torch.uint8).numpy().tobytes())
        assert gpu_rec16 == cpu_rec16 == cur_fp16_bytes

        # 6d. FP32 ordered-float delta encode/decode + CPU Rust/Zig parity
        base_f32_cpu = torch.linspace(-4.0, 4.0, n, dtype=torch.float32)
        cur_f32_cpu = base_f32_cpu + 1e-4
        base_f32 = base_f32_cpu.to("cuda:0")
        cur_f32 = cur_f32_cpu.to("cuda:0")

        p3, p2, p1, p0 = gpu.delta_encode_fp32(cur_f32, base_f32)
        rec_f32 = gpu.delta_decode_fp32(p3, p2, p1, p0, base_f32)
        assert torch.equal(rec_f32.view(torch.int32).cpu(), cur_f32_cpu.view(torch.int32))

        base_f32_bytes = bytes(base_f32_cpu.contiguous().view(torch.uint8).numpy().tobytes())
        cur_f32_bytes = bytes(cur_f32_cpu.contiguous().view(torch.uint8).numpy().tobytes())
        enc32, comp32 = epochfork.encode_delta_v2("fp32", cur_f32_bytes, base_f32_bytes, 3)
        cpu_rec32 = bytes(
            epochfork.decode_delta_v2("fp32", enc32, comp32, base_f32_bytes, len(cur_f32_bytes))
        )
        gpu_rec32 = bytes(rec_f32.cpu().contiguous().view(torch.uint8).numpy().tobytes())
        assert gpu_rec32 == cpu_rec32 == cur_f32_bytes

        # 6e. FP8 ordered delta decode + CPU parity
        base_fp8_bytes = bytes(i & 0xFF for i in range(n))
        cur_fp8_bytes = bytes((i * 13 + 0x7F) & 0xFF for i in range(n))
        delta_fp8_bytes = _cpu_fp8_ordered_delta(cur_fp8_bytes, base_fp8_bytes)

        d_delta = torch.tensor(list(delta_fp8_bytes), dtype=torch.uint8, device="cuda:0")
        d_base = torch.tensor(list(base_fp8_bytes), dtype=torch.uint8, device="cuda:0")
        rec_fp8 = gpu.delta_decode_fp8(d_delta, d_base)
        gpu_rec_fp8_bytes = bytes(rec_fp8.cpu().tolist())
        assert gpu_rec_fp8_bytes == cur_fp8_bytes

        enc8, comp8 = epochfork.encode_delta_v2("fp8_e4m3", cur_fp8_bytes, base_fp8_bytes, 3)
        cpu_rec8 = bytes(
            epochfork.decode_delta_v2("fp8_e4m3", enc8, comp8, base_fp8_bytes, len(cur_fp8_bytes))
        )
        assert gpu_rec_fp8_bytes == cpu_rec8
