"""Comprehensive CPU-only, zero-external-ML-framework test suite for EpochFork Waves 1–9
Python debug controller and all 10 framework adapters."""

from __future__ import annotations

import json
import os
import struct
import sys
import types
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pytest

# Allow running this pure-Python test suite both when `epochfork._native` is compiled
# AND in pure-Python environments where the Rust extension has not been built yet.
_REPO_PYTHON = Path(__file__).resolve().parents[2] / "python"
if str(_REPO_PYTHON) not in sys.path:
    sys.path.insert(0, str(_REPO_PYTHON))

try:
    import epochfork.debug as _ef_debug  # noqa: F401
except ModuleNotFoundError as _exc:
    if _exc.name != "epochfork._native":
        raise
    _pkg = types.ModuleType("epochfork")
    _pkg.__path__ = [str(_REPO_PYTHON / "epochfork")]  # type: ignore[attr-defined]
    sys.modules["epochfork"] = _pkg

import epochfork.adapters as ef_adapters
from epochfork.adapters import (
    DcpStorageConfig,
    DeepSpeedZeroAdapter,
    DeepSpeedZeroConfig,
    EpochForkHfDataset,
    EpochForkLightningCallback,
    EpochForkLightningCheckpointIO,
    EpochForkStorageReader,
    EpochForkStorageWriter,
    EpochForkTrainerCallback,
    FSDP2CheckpointerAdapter,
    FSDP2Config,
    HfTrainerAdapterConfig,
    InMemoryBarrier,
    InMemoryDeltaBackend,
    InMemoryLightningStore,
    InMemoryShardStore,
    InMemoryZeroStore,
    LightningAdapterConfig,
    MegatronAdapter,
    MegatronIndexedDatasetBridge,
    MegatronMeshConfig,
    MockWeightSyncTransport,
    ReadItem,
    ShardPlacement,
    TorchTitanConfig,
    TorchTitanIntegration,
    TrlAdapterConfig,
    TrlSftDpoGrpoAdapter,
    VerlAdapterConfig,
    VerlRolloutLineageAdapter,
    VllmSglangWeightSync,
    WeightSyncConfig,
    WriteItem,
)
from epochfork.adapters.vllm_sync import DryRunWeightSyncTransport
from epochfork.debug import (
    BackendOverride,
    DebugState,
    DifferentialOracle,
    FailpointError,
    InvariantMode,
    InvariantViolationError,
    check_failpoint,
    check_invariant,
    clear_all_failpoints,
    clear_events,
    configure_debug,
    debug_scope,
    dump_python_diagnostics,
    failpoint,
    list_failpoints,
    record_event,
    snapshot_events,
)


@pytest.fixture(autouse=True)
def _clean_debug_globals():
    clear_all_failpoints(sync_env=True)
    clear_events()
    yield
    clear_all_failpoints(sync_env=True)
    clear_events()


# ---------------------------------------------------------------------------
# 1. epochfork.debug tests
# ---------------------------------------------------------------------------


def test_debug_configure_and_scope_env_sync():
    with debug_scope(
        trace="fsdp2,dcp",
        backend="scalar",
        invariant_mode="warn",
        diag_ring_capacity=64,
    ) as st:
        assert st.traces_subsystem("fsdp2")
        assert st.traces_subsystem("DCP")
        assert not st.traces_subsystem("verl")
        assert st.backend_override is BackendOverride.SCALAR_ONLY
        assert st.invariant_mode is InvariantMode.WARN_ONLY
        assert os.environ["EPOCHFORK_DEBUG"] == "fsdp2,dcp"
        assert os.environ["EPOCHFORK_BACKEND"] == "scalar"
        assert os.environ["EPOCHFORK_INVARIANT_MODE"] == "warn"
        assert os.environ["EPOCHFORK_DIAG_RING"] == "64"

        # Warn mode should log instead of raising
        check_invariant("test_sub", False, "non-fatal warn")
        events = snapshot_events(subsystem="test_sub")
        assert any(e.op == "invariant_warn" for e in events)

    # Strict mode raises InvariantViolationError
    with debug_scope(invariant_mode="strict"):
        with pytest.raises(InvariantViolationError, match="must hold"):
            check_invariant("test_sub", False, "must hold")

    # Off mode is a silent no-op
    with debug_scope(invariant_mode="off"):
        check_invariant("test_sub", False, "ignored")


def test_debug_state_validation():
    with pytest.raises(ValueError):
        DebugState(diag_ring_capacity=4).validate()
    with pytest.raises(ValueError):
        configure_debug(backend="quantum_warp")
    with pytest.raises(ValueError):
        configure_debug(invariant_mode="maybe")


def test_failpoint_context_manager_error_countdown_and_callback():
    key = "py.test.inject"
    with failpoint(key, "err:boom", sync_env=True):
        assert key in list_failpoints()
        assert "py.test.inject=err:boom" in os.environ.get("EPOCHFORK_FAILPOINT", "")
        with pytest.raises(FailpointError, match="boom"):
            check_failpoint(key)
    assert key not in list_failpoints()
    check_failpoint(key)  # no-op after exit

    # Countdown action skips first 2 hits then raises on 3rd
    with failpoint(key, "after:2:err:third_hit"):
        check_failpoint(key)
        check_failpoint(key)
        with pytest.raises(FailpointError, match="third_hit"):
            check_failpoint(key)

    # Callback action
    hits: list[str] = []
    with failpoint(key, lambda name: hits.append(name)):
        check_failpoint(key)
    assert hits == [key]


def test_differential_oracle_exact_tolerance_and_mismatch_report():
    oracle_exact = DifferentialOracle(
        lambda x: {"vals": [v * 2.0 for v in x], "raw": b"\x01\x02\x03"},
        lambda x: {"vals": [v + v for v in x], "raw": b"\x01\x02\x03"},
        bit_exact=True,
        label_a="scalar",
        label_b="simd",
    )
    rep = oracle_exact.assert_equivalent([1.0, 2.5, -4.0])
    assert rep.matched
    assert rep.elements_compared == 6

    oracle_tol = DifferentialOracle(
        lambda: [1.0, 2.0, 3.0],
        lambda: [1.0 + 1e-6, 2.0 - 1e-6, 3.0],
        bit_exact=False,
        rtol=1e-5,
        atol=1e-5,
    )
    assert oracle_tol.assert_equivalent().matched

    oracle_fail = DifferentialOracle(
        lambda: {"a": [1.0, 2.0], "b": b"\xaa\xbb"},
        lambda: {"a": [1.0, 2.5], "b": b"\xaa\xcc"},
        bit_exact=True,
    )
    with pytest.raises(AssertionError) as exc_info:
        oracle_fail.assert_equivalent()
    msg = str(exc_info.value)
    assert "root.a[1]" in msg
    assert "root.b[byte:1]" in msg


def test_dump_python_diagnostics_never_initializes_cuda():
    record_event("adapter_test", "ping", "hello", ok=True)

    # Install a fake torch module in sys.modules whose CUDA methods explode if called
    # while cuda.is_initialized() is False!
    class _FakeCuda:
        @staticmethod
        def is_initialized() -> bool:
            return False

        @staticmethod
        def current_device() -> int:
            raise AssertionError("CUDA must NOT be initialized during dump_python_diagnostics!")

        @staticmethod
        def is_available() -> bool:
            raise AssertionError("cuda.is_available() must not be called when uninitialized!")

    fake_torch = types.ModuleType("torch")
    fake_torch.__version__ = "2.6.0-mock"  # type: ignore[attr-defined]
    fake_torch.version = types.SimpleNamespace(cuda="12.6")  # type: ignore[attr-defined]
    fake_torch.cuda = _FakeCuda  # type: ignore[attr-defined]

    prev_torch = sys.modules.get("torch")
    sys.modules["torch"] = fake_torch
    try:
        diag = dump_python_diagnostics(as_json=False)
        assert isinstance(diag, dict)
        assert diag["pytorch"]["imported"] is True
        assert diag["pytorch"]["cuda_initialized"] is False
        assert diag["pytorch"]["version"] == "2.6.0-mock"
        assert any(e["subsystem"] == "adapter_test" for e in diag["events"])

        diag_json = dump_python_diagnostics(as_json=True)
        assert isinstance(diag_json, str)
        parsed = json.loads(diag_json)
        assert parsed["pytorch"]["cuda_initialized"] is False
    finally:
        if prev_torch is None:
            sys.modules.pop("torch", None)
        else:
            sys.modules["torch"] = prev_torch


# ---------------------------------------------------------------------------
# 2. adapters/__init__.py lazy re-exports
# ---------------------------------------------------------------------------


def test_adapters_lazy_exports_and_dir():
    names = dir(ef_adapters)
    for expected in (
        "FSDP2CheckpointerAdapter",
        "EpochForkStorageWriter",
        "EpochForkStorageReader",
        "TorchTitanIntegration",
        "MegatronAdapter",
        "EpochForkTrainerCallback",
        "EpochForkHfDataset",
        "TrlSftDpoGrpoAdapter",
        "VerlRolloutLineageAdapter",
        "VllmSglangWeightSync",
        "DeepSpeedZeroAdapter",
        "EpochForkLightningCheckpointIO",
    ):
        assert expected in names
        assert getattr(ef_adapters, expected) is not None

    with pytest.raises(AttributeError):
        _ = getattr(ef_adapters, "NonExistentAdapterXYZ")


# ---------------------------------------------------------------------------
# 3. FSDP2 / DTensor adapter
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


def test_fsdp2_sharded_save_barrier_and_reshard_4_to_2():
    with pytest.raises(ValueError):
        FSDP2Config(rank=4, world_size=4).validate()

    # Global 8x4 weight matrix
    global_w = [[float(r * 4 + c) for c in range(4)] for r in range(8)]
    store = InMemoryShardStore()
    barrier = InMemoryBarrier(single_process_noop=True)
    before_hooks: list[int] = []
    after_hooks: list[int] = []

    # Save from 4 ranks (each owns 2x4 rows)
    for r in range(4):
        local_rows = global_w[r * 2 : (r + 1) * 2]
        model = _DictModel(
            {"fc.weight": _MockDTensor(local_rows, global_shape=(8, 4), local_offsets=(r * 2, 0))}
        )
        adapter = FSDP2CheckpointerAdapter(
            FSDP2Config(rank=r, world_size=4, mesh_shape=(4,)),
            store=store,
            barrier=barrier,
            on_before_commit=lambda step, _specs: before_hooks.append(step),
            on_after_commit=lambda step, _rec: after_hooks.append(step),
        )
        adapter.save_sharded(step=10, model=model)

    assert len(before_hooks) == 4
    assert len(after_hooks) == 4
    assert len(barrier.wait_history) == 4
    assert store.list_committed_steps() == [10]

    # Reshard on load onto 2 ranks (each owns 4x4 rows)
    for new_r in range(2):
        zeros = [[0.0] * 4 for _ in range(4)]
        target_model = _DictModel(
            {
                "fc.weight": _MockDTensor(
                    zeros, global_shape=(8, 4), local_offsets=(new_r * 4, 0)
                )
            }
        )
        loader = FSDP2CheckpointerAdapter(
            FSDP2Config(rank=new_r, world_size=2, mesh_shape=(2,)),
            store=store,
            barrier=barrier,
        )
        info = loader.load_sharded(step=10, model=target_model)
        assert info["resharded"] is True
        assert info["source_world_size"] == 4
        assert info["target_world_size"] == 2
        restored = target_model.state_dict()["fc.weight"].to_local()
        assert restored == global_w[new_r * 4 : (new_r + 1) * 4]

    # Failpoint on barrier commit
    fail_adapter = FSDP2CheckpointerAdapter(FSDP2Config(rank=0, world_size=1), store=store)
    m = _DictModel({"w": [[1.0, 2.0]]})
    with failpoint("fsdp2.barrier.before_commit", "err:barrier_timeout"):
        with pytest.raises(FailpointError, match="barrier_timeout"):
            fail_adapter.save_sharded(step=11, model=m)


# ---------------------------------------------------------------------------
# 4. PyTorch DCP StorageWriter & StorageReader
# ---------------------------------------------------------------------------


def test_dcp_storage_writer_reader_delta_and_slicing():
    with pytest.raises(ValueError):
        DcpStorageConfig(base_interval=0).validate()

    backend = InMemoryDeltaBackend()
    cfg = DcpStorageConfig(run_id="dcp-test", base_interval=5, delta_enabled=True)
    writer = EpochForkStorageWriter(cfg, backend=backend)
    reader = EpochForkStorageReader(cfg, backend=backend)

    # Step 1 (base)
    w1 = [[float(i * 4 + j) for j in range(4)] for i in range(4)]
    writer.reset("ckpt-1")
    items = [WriteItem(index_fqn="layer.weight", offset=(0, 0), lengths=(4, 4))]
    res1 = writer.write_data(items, {"layer.weight": w1}, step=1)
    assert res1[0].is_delta is False
    meta1 = writer.finish({"epoch": 1}, [res1])
    assert meta1.base_checkpoint_id is None

    # Step 2 (sparse delta on top of Step 1)
    w2 = [list(row) for row in w1]
    w2[2][3] = 99.5
    writer.reset("ckpt-2")
    res2 = writer.write_data(items, {"layer.weight": w2}, step=2)
    assert res2[0].is_delta is True
    assert res2[0].size_in_bytes < res1[0].raw_bytes
    meta2 = writer.finish({"epoch": 2}, [res2])
    assert meta2.base_checkpoint_id == "ckpt-1"

    # Full read & sub-tensor slice read from delta checkpoint
    reader.reset("ckpt-2")
    loaded_meta = reader.read_metadata()
    assert loaded_meta.step == 2
    full_plan = [ReadItem(index_fqn="layer.weight", storage_key="layer.weight@[0, 0]")]
    out_full = reader.read_data(full_plan, {})
    assert len(out_full["layer.weight"]) == 4 * 4 * 4

    # Read 2x2 sub-slice starting at offset (2, 2) -> should include 99.5 at (2, 3)
    slice_plan = [
        ReadItem(
            index_fqn="layer.weight",
            storage_key="layer.weight@[0, 0]",
            storage_offset=(2, 2),
            lengths=(2, 2),
        )
    ]
    out_slice = reader.read_data(slice_plan, {})
    vals = list(struct.unpack("<4f", out_slice["layer.weight"]))
    assert vals == [10.0, 99.5, 14.0, 15.0]

    # Failpoint on writer
    with failpoint("dcp.writer.before_write", "err:disk_full"):
        with pytest.raises(FailpointError, match="disk_full"):
            writer.write_data(items, {"layer.weight": w2}, step=3)


# ---------------------------------------------------------------------------
# 5. TorchTitan integration
# ---------------------------------------------------------------------------


@dataclass
class _MockTrainState:
    step: int = 0
    lr: float = 1e-3

    def state_dict(self) -> dict[str, Any]:
        return {"step": self.step, "lr": self.lr}

    def load_state_dict(self, sd: dict[str, Any]) -> None:
        self.step = int(sd["step"])
        self.lr = float(sd["lr"])


def test_torchtitan_dataloader_checkpoint_resume_and_mad_watchdog():
    with pytest.raises(ValueError):
        TorchTitanConfig(mad_warmup=10, mad_window=5).validate()

    batches = [
        {
            "input_ids": [1, 2, 3, 4],
            "doc_ids": [100 + i],
            "batch_blake3": f"hash-{i}",
            "cursor_bytes": f"cur-{i}".encode(),
        }
        for i in range(1, 15)
    ]
    spikes_seen: list[Any] = []
    titan = TorchTitanIntegration(
        TorchTitanConfig(
            run_id="titan-unit",
            checkpoint_interval=5,
            spike_sigma=4.0,
            mad_warmup=6,
            mad_window=16,
        ),
        dataloader=batches,
        on_spike=spikes_seen.append,
    )

    ts = _MockTrainState()
    model = _DictModel({"w": [1.0, 2.0]})
    opt = _DictModel({"m": [0.1, 0.2]})

    for step_idx in range(1, 12):
        batch = titan.next_batch()
        ts.step = step_idx
        model._state["w"] = [float(step_idx), float(step_idx * 2)]
        # Inject an obvious loss spike at step 10
        loss = 2.0 + (step_idx % 3) * 0.02
        if step_idx == 10:
            loss = 25.0
        res = titan.on_step_end(ts, model, opt, loss=loss, grad_norm=1.0, lr=1e-3, batch=batch)
        if step_idx in (5, 10):
            assert res["checkpoint_saved"] is True
        if step_idx == 10:
            assert res["spike"] is not None
            assert res["spike"].metric == "loss"
            assert res["spike"].doc_ids == (110,)
            assert res["spike"].pre_ckpt_step == 5

    assert len(spikes_seen) == 1

    # Resume back to step 5 (pre-spike) and verify exact TrainState + weights + cursor
    ts_resumed = _MockTrainState(step=0, lr=0.0)
    model_resumed = _DictModel({"w": [0.0, 0.0]})
    restored = titan.resume_state(ts_resumed, model_resumed, opt, step=5)
    assert ts_resumed.step == 5
    assert model_resumed.state_dict()["w"] == [5.0, 10.0]
    assert restored["cursor_bytes"] == b"cur-5"


# ---------------------------------------------------------------------------
# 6. Megatron 4D mesh, .bin/.idx bridge, and PP coordinator
# ---------------------------------------------------------------------------


def test_megatron_4d_mesh_indexed_dataset_and_pp_coordinator(tmp_path: Path):
    with pytest.raises(ValueError):
        MegatronMeshConfig(world_size=7, tensor_model_parallel_size=2).validate()

    cfg = MegatronMeshConfig(
        world_size=16,
        tensor_model_parallel_size=2,
        pipeline_model_parallel_size=2,
        context_parallel_size=2,
        expert_model_parallel_size=2,
    )
    adapter = MegatronAdapter(cfg)
    assert adapter.mesh.dp == 2
    c0 = adapter.rank_coord(0)
    assert (c0.tp_rank, c0.cp_rank, c0.dp_rank, c0.pp_rank, c0.ep_rank) == (0, 0, 0, 0, 0)
    assert c0.is_first_pp_stage and not c0.is_last_pp_stage
    assert len(adapter.mesh.tp_group(0)) == 2
    assert len(adapter.mesh.pp_group(0)) == 2
    assert len(adapter.mesh.cp_group(0)) == 2
    assert len(adapter.mesh.ep_group(0)) == 2
    assert len(adapter.mesh.dp_group(0)) == 2
    manifest = adapter.mesh_manifest()
    assert len(manifest["ranks"]) == 16

    # .bin / .idx bridge roundtrip
    docs = [[10, 11, 12], [20, 21, 22, 23, 24], [30]]
    prefix = tmp_path / "megatron_corpus"
    bin_p, idx_p = MegatronIndexedDatasetBridge.write_indexed_dataset(prefix, docs, dtype="int32")
    assert bin_p.exists() and idx_p.exists()
    assert MegatronIndexedDatasetBridge.read_documents(prefix) == docs
    assert MegatronIndexedDatasetBridge.read_documents(prefix, doc_ids=[2, 0]) == [[30], [10, 11, 12]]
    view_manifest = MegatronIndexedDatasetBridge.export_epochfork_view_manifest(prefix)
    assert view_manifest["num_docs"] == 3
    assert view_manifest["total_tokens"] == 9

    # PP checkpoint coordinator quorum enforcement
    adapter.pp_coordinator.stage_pp_checkpoint(step=50, rank=0, state_dict={"embed": [1.0]})
    with pytest.raises(InvariantViolationError, match="incomplete PP stages"):
        adapter.pp_coordinator.commit_step(step=50)

    # Stage PP rank 1 (global rank 8 in tp=2,cp=2,dp=2,pp=2 layout)
    pp1_rank = adapter.mesh.rank_of(tp=0, cp=0, dp=0, pp=1)
    st_info = adapter.pp_coordinator.stage_pp_checkpoint(
        step=50, rank=pp1_rank, state_dict={"lm_head": [2.0]}
    )
    assert st_info["all_pp_stages_ready"] is True
    committed = adapter.pp_coordinator.commit_step(step=50)
    assert committed["step"] == 50
    assert adapter.pp_coordinator.load_stage(50, pp_rank=1, tp_rank=0) == {"lm_head": [2.0]}


# ---------------------------------------------------------------------------
# 7. HuggingFace Trainer callback & dataset
# ---------------------------------------------------------------------------


def test_hf_trainer_dataset_shift_labels_false_and_blame_export(tmp_path: Path):
    raw_batches = [
        {"input_ids": [10, 20, 30, 0], "doc_ids": [42], "batch_blake3": "b3-42", "cursor_bytes": b"c42"},
    ]
    # Default shift_labels=False keeps 1:1 alignment and masks pad=0 to -100
    ds = EpochForkHfDataset(raw_batches, pad_token_id=0)
    sample = next(iter(ds))
    assert sample["input_ids"] == [10, 20, 30, 0]
    assert sample["labels"] == [10, 20, 30, -100]
    assert sample["attention_mask"] == [1, 1, 1, 0]
    assert sample["_epochfork_meta"]["shift_labels"] is False

    # Explicit shift_labels=True shifts left by 1
    ds_shifted = EpochForkHfDataset(raw_batches, shift_labels=True, pad_token_id=0)
    sample_shifted = next(iter(ds_shifted))
    assert sample_shifted["labels"] == [20, 30, -100, -100]

    # Callback async delta save + spike blame export
    blame_dir = tmp_path / "blames"
    cfg = HfTrainerAdapterConfig(
        run_id="hf-unit",
        save_steps=4,
        mad_warmup=4,
        mad_window=16,
        spike_sigma=3.5,
        export_blame_dir=str(blame_dir),
    )
    cb = EpochForkTrainerCallback(cfg, dataset=ds)
    args = types.SimpleNamespace(output_dir=str(tmp_path))
    control = types.SimpleNamespace(should_training_stop=False)
    model = _DictModel({"lm": [1.0]})

    cb.on_train_begin(args, types.SimpleNamespace(global_step=0), control)
    for step in range(1, 8):
        state = types.SimpleNamespace(global_step=step)
        cb.on_step_end(args, state, control, model=model)
        loss = 1.5 + (step % 2) * 0.01
        if step == 6:
            loss = 19.0
        cb.on_log(args, state, control, logs={"loss": loss, "grad_norm": 0.8})

    cb.on_train_end(args, types.SimpleNamespace(global_step=7), control)
    assert cb.saved_steps == [4]
    assert len(cb.exported_blames) == 1
    blame = cb.exported_blames[0]
    assert blame["pre_ckpt_step"] == 4
    assert blame["suspect_doc_ids"] == [42]
    assert Path(blame["exported_path"]).exists()


# ---------------------------------------------------------------------------
# 8. TRL SFT / DPO / GRPO adapter
# ---------------------------------------------------------------------------


def test_trl_sft_bitmap_dpo_pairs_and_grpo_packing():
    trl = TrlSftDpoGrpoAdapter(TrlAdapterConfig(seq_len=16, pad_token_id=0, ignore_index=-100))

    # SFT assistant-only loss mask + bit-packed bitmap
    turns = [
        {"role": "system", "tokens": [1, 2]},
        {"role": "user", "tokens": [3, 4, 5]},
        {"role": "assistant", "tokens": [6, 7, 8]},
    ]
    sft = trl.build_sft_loss_mask(turns, doc_id=7)
    assert sft.input_ids == (1, 2, 3, 4, 5, 6, 7, 8)
    assert sft.labels == (-100, -100, -100, -100, -100, 6, 7, 8)
    assert sft.loss_mask == (0, 0, 0, 0, 0, 1, 1, 1)
    assert sft.assistant_token_count == 3
    assert sft.unpack_bitmap(sft.packed_bitmap_bytes, len(sft.loss_mask)) == list(sft.loss_mask)

    # Multi-conversation packing
    bins = trl.pack_sft_batch([{"doc_id": 1, "turns": turns}, {"doc_id": 2, "turns": turns}])
    assert len(bins) == 1
    assert bins[0].cu_seqlens == (0, 8, 16)
    assert bins[0].doc_ids == (1, 2)

    # DPO preference pairs
    dpo = trl.group_dpo_pairs(
        [
            {
                "pair_id": "p1",
                "doc_id": 10,
                "prompt_tokens": [10, 11],
                "chosen_tokens": [12, 13],
                "rejected_tokens": [14, 15, 16],
            }
        ]
    )
    assert dpo.chosen_labels[0] == (-100, -100, 12, 13)
    assert dpo.rejected_loss_mask[0] == (0, 0, 1, 1, 1)

    # GRPO completion group packing + normalized group advantages
    grpo = trl.pack_grpo_groups(
        [
            {
                "doc_id": 99,
                "prompt_tokens": [50, 51],
                "completions": [[60, 61], [62, 63], [64], [65, 66]],
                "rewards": [0.0, 1.0, 2.0, 3.0],
            }
        ]
    )
    assert grpo.group_offsets == (0, 4)
    assert abs(sum(grpo.advantages)) < 1e-6
    assert grpo.advantages[3] > grpo.advantages[0]
    assert grpo.completion_masks[0] == (0, 0, 1, 1)


# ---------------------------------------------------------------------------
# 9. veRL rollout lineage & KL/reward-hacking alert adapter
# ---------------------------------------------------------------------------


def test_verl_rollout_lineage_staleness_kl_and_reward_hacking():
    alerts_hook: list[Any] = []
    verl = VerlRolloutLineageAdapter(
        VerlAdapterConfig(
            max_staleness_steps=2,
            kl_spike_threshold=0.20,
            reward_hacking_z_threshold=3.5,
            reward_hacking_kl_floor=0.10,
            warmup_samples=5,
            window_size=16,
        ),
        on_alert=alerts_hook.append,
    )

    # Warmup healthy rollouts
    for i in range(6):
        rec, emitted = verl.record_rollout(
            prompt_id=i,
            policy_step=10,
            current_step=10,
            reward=1.0 + (i % 2) * 0.05,
            ref_logprobs=[-1.0, -1.2],
            policy_logprobs=[-0.99, -1.19],
            response_tokens=[100, 101],
        )
        assert rec.staleness == 0
        assert emitted == []

    # Trigger staleness + KL spike + reward hacking together
    _, emitted = verl.record_rollout(
        prompt_id=99,
        policy_step=7,
        current_step=12,
        reward=12.0,
        ref_logprobs=[-2.0, -2.0],
        policy_logprobs=[-1.5, -1.5],  # mean KL = 0.5 > 0.20
    )
    kinds = {a.kind for a in emitted}
    assert kinds == {"staleness_exceeded", "kl_spike", "reward_hacking"}
    assert len(alerts_hook) == 3

    # Fresh batch sampling excludes stale records (policy_step=7 at current_step=12 -> staleness 5)
    batch = verl.sample_fresh_batch(10, current_step=12)
    assert all(r.policy_step == 10 for r in batch["records"])
    assert batch["skipped_stale"] == 1
    assert verl.evict_stale(current_step=12) == 1
    manifest = verl.export_lineage_manifest()
    assert manifest["buffered_rollouts"] == 6


# ---------------------------------------------------------------------------
# 10. vLLM / SGLang sparse/delta weight sync
# ---------------------------------------------------------------------------


def test_vllm_sglang_sparse_delta_chunked_sync_and_dry_run():
    mock_transport = MockWeightSyncTransport()
    sync = VllmSglangWeightSync(
        WeightSyncConfig(
            target_engine="vllm",
            chunk_bytes=64,  # force multi-chunk splitting
            delta_threshold_ratio=0.5,
            max_retries=2,
            worker_endpoints=("mock://w0", "mock://w1"),
        ),
        transport=mock_transport,
    )

    # Step 1: initial full publish
    w_init = {
        "layer0.weight": [float(i) for i in range(64)],
        "layer1.bias": [0.5] * 16,
    }
    r1 = sync.publish(1, w_init)
    assert r1.full_params == 2
    assert r1.sparse_params == 0
    assert mock_transport.worker_weights["mock://w0"]["layer0.weight"] == w_init["layer0.weight"]
    assert mock_transport.worker_weights["mock://w1"]["layer1.bias"] == w_init["layer1.bias"]

    # Step 2: sparse update (only 2 elements changed in layer0, layer1 unchanged)
    w_next = {
        "layer0.weight": list(w_init["layer0.weight"]),
        "layer1.bias": list(w_init["layer1.bias"]),
    }
    w_next["layer0.weight"][3] += 0.25
    w_next["layer0.weight"][50] -= 1.5

    # Test transient transport failure recovered via retry
    with failpoint("vllm_sync.transport.push", "after:0:err:transient"):
        # Using countdown 0 raises every time -> verify retry exhaustion raises FailpointError
        with pytest.raises(FailpointError, match="transient"):
            sync.publish(2, w_next)

    r2 = sync.publish(2, w_next)
    assert r2.sparse_params == 1
    assert r2.unchanged_params == 1
    assert r2.bytes_sent < r2.full_bytes
    assert r2.compression_ratio > 5.0
    for ep in ("mock://w0", "mock://w1"):
        assert mock_transport.worker_policy_step[ep] == 2
        assert mock_transport.worker_weights[ep]["layer0.weight"] == pytest.approx(
            w_next["layer0.weight"], abs=1e-12
        )

    # Dry-run transport mode
    dry_sync = VllmSglangWeightSync(
        WeightSyncConfig(target_engine="sglang", dry_run=True, worker_endpoints=("http://unused",))
    )
    assert isinstance(dry_sync.transport, DryRunWeightSyncTransport)
    dry_rep = dry_sync.publish(1, {"p": [1.0, 2.0]})
    assert dry_rep.dry_run is True
    assert len(dry_sync.transport.sent_packets) == 1


# ---------------------------------------------------------------------------
# 11. DeepSpeed ZeRO-1/2/3 adapter
# ---------------------------------------------------------------------------


def test_deepspeed_zero3_capture_consolidate_and_repartition():
    with pytest.raises(ValueError):
        DeepSpeedZeroConfig(zero_stage=4).validate()

    store = InMemoryZeroStore()
    global_param = [float(i) for i in range(12)]
    global_opt = [float(i) * 0.1 for i in range(12)]

    # Capture from 4 ranks under ZeRO-3 (3 elems per rank)
    for r in range(4):
        eng = {
            "params": {"w": global_param[r * 3 : (r + 1) * 3]},
            "optimizer": {"exp_avg": global_opt[r * 3 : (r + 1) * 3]},
            "global_param_sizes": {"w": 12},
            "global_opt_sizes": {"exp_avg": 12},
        }
        adapter = DeepSpeedZeroAdapter(
            DeepSpeedZeroConfig(zero_stage=3, rank=r, world_size=4),
            store=store,
        )
        cap = adapter.capture_zero_checkpoint(step=20, engine=eng)
        assert cap["zero_stage"] == 3

    # Consolidate full FP32 weights
    consolidator = DeepSpeedZeroAdapter(
        DeepSpeedZeroConfig(zero_stage=3, rank=0, world_size=4), store=store
    )
    consolidated = consolidator.consolidate_fp32_weights(step=20)
    assert consolidated["w"] == pytest.approx(global_param, abs=1e-6)

    # Restore onto 2 ranks (6 elems per rank) -> automatic re-partitioning
    for new_r in range(2):
        target_eng: dict[str, Any] = {}
        restorer = DeepSpeedZeroAdapter(
            DeepSpeedZeroConfig(zero_stage=3, rank=new_r, world_size=2),
            store=store,
        )
        res = restorer.restore_zero_checkpoint(step=20, engine=target_eng)
        assert res["repartitioned"] is True
        assert target_eng["params"]["w"] == pytest.approx(
            global_param[new_r * 6 : (new_r + 1) * 6], abs=1e-6
        )
        assert target_eng["optimizer"]["exp_avg"] == pytest.approx(
            global_opt[new_r * 6 : (new_r + 1) * 6], abs=1e-6
        )


# ---------------------------------------------------------------------------
# 12. PyTorch Lightning CheckpointIO & Callback
# ---------------------------------------------------------------------------


def test_lightning_checkpoint_io_preemption_flush_and_lineage():
    store = InMemoryLightningStore()
    io_plugin = EpochForkLightningCheckpointIO(
        LightningAdapterConfig(run_id="pl-unit", mad_warmup=4, mad_window=16, spike_sigma=3.5),
        store=store,
    )
    cb = EpochForkLightningCallback(io_plugin)

    trainer = types.SimpleNamespace(global_step=0, current_epoch=0, should_stop=False)
    pl_module = _DictModel({"net.weight": [1.0, 2.0]})

    # Direct save / load / remove roundtrip
    io_plugin.save_checkpoint({"global_step": 1, "state_dict": {"a": 1}}, "epoch0.ckpt")
    loaded = io_plugin.load_checkpoint("epoch0.ckpt")
    assert loaded["global_step"] == 1
    io_plugin.remove_checkpoint("epoch0.ckpt")
    with pytest.raises(FileNotFoundError):
        io_plugin.load_checkpoint("epoch0.ckpt")

    # Training loop with MAD spike & spot preemption flush
    cb.on_train_start(trainer, pl_module)
    for step in range(1, 7):
        trainer.global_step = step
        loss = 1.0 + (step % 2) * 0.02
        if step == 5:
            loss = 15.0  # trigger MAD spike
        if step == 6:
            io_plugin.preemption_requested = True
        cb.on_train_batch_end(
            trainer,
            pl_module,
            outputs={"loss": loss, "grad_norm": 0.5},
            batch={"doc_ids": [step], "batch_blake3": f"h-{step}"},
            batch_idx=step,
        )

    assert len(cb.spikes) == 1
    assert cb.spikes[0].step == 5
    assert trainer.should_stop is True
    assert cb.preempt_flushes == ["preempt_step_6.ckpt"]
    preempt_ckpt = io_plugin.load_checkpoint("preempt_step_6.ckpt")
    assert preempt_ckpt["global_step"] == 6
    assert preempt_ckpt["_epochfork_storage_options"]["preempted"] is True

    # Exception hook triggers emergency flush too
    trainer.global_step = 7
    cb.on_exception(trainer, pl_module, RuntimeError("oom"))
    assert "preempt_step_7.ckpt" in store.list_keys()

    cb.on_train_end(trainer, pl_module)
    assert io_plugin.teardown_called is True
    lineage_parsed = json.loads(cb.export_lineage_json())
    assert len(lineage_parsed["entries"]) == 6
    assert len(lineage_parsed["spikes"]) == 1
