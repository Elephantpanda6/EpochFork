"""Wave 4 comprehensive regression suite covering PY-01..PY-14, LIN-15, LIN-01 skip, and CKPT-03 lockstep."""

from __future__ import annotations

import gc
import io
import os
import shlex
import subprocess
import sys
import threading
import time
import tomllib
import weakref
from pathlib import Path

import pytest
import torch
import torch.nn as nn

import epochfork
from epochfork import _native

REPO_ROOT = Path(__file__).resolve().parents[2]
FATBIN_PATH = REPO_ROOT / "kernels" / "cuda" / "epochfork_kernels.fatbin"


# ---------------------------------------------------------------------------
# PY-01: Non-contiguous transposed GPU tensors & keepalive + stream sync
# ---------------------------------------------------------------------------


def test_py01_noncontiguous_transposed_gpu_tensors_and_keepalive(tmp_path):
    assert torch.cuda.is_available()
    torch.manual_seed(101)
    device = "cuda:0"

    # Verify `_tensor_to_spec` returns `(spec, keepalive_tensor)` with matching data_ptr.
    raw_gpu = torch.randn(64, 128, dtype=torch.bfloat16, device=device)
    transposed = raw_gpu.t()
    assert not transposed.is_contiguous()
    spec, keepalive = epochfork._tensor_to_spec("model::t", transposed)
    assert keepalive.is_contiguous()
    assert spec[0] == "model::t"
    assert spec[1] == [128, 64]
    assert spec[2] == "bf16"
    assert spec[3] is True
    assert spec[5] == keepalive.data_ptr()

    class NonContigModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.linear = nn.Linear(256, 256, bias=False)
            # Register a genuinely non-contiguous transposed GPU buffer
            base_mat = torch.randn(256, 256, dtype=torch.float32)
            self.register_buffer("transposed_buf", base_mat.t())

    model = NonContigModel().to(device)
    assert not model.transposed_buf.is_contiguous()
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)

    ckpt_root = str(tmp_path / "ckpts_py01")
    with epochfork.Checkpointer(ckpt_root, "py01_run", base_interval=5) as ckptr:
        # Enqueue GPU work immediately prior to save_async (without manual user sync)
        x = torch.randn(32, 256, device=device)
        loss = (model.linear(x) @ model.transposed_buf).pow(2).mean()
        loss.backward()
        opt.step()
        opt.zero_grad(set_to_none=True)

        # Mutate non-contiguous buffer in-place via async CUDA matmul right before save_async
        model.transposed_buf.copy_((x.t() @ x).t())
        assert not model.transposed_buf.is_contiguous()

        # Also put a non-contiguous GPU tensor into optimizer state
        opt_state = opt.state[model.linear.weight]
        opt_state["exp_avg"] = opt_state["exp_avg"].t().contiguous().t()
        assert not opt_state["exp_avg"].is_contiguous()

        ckptr.save_async(0, model, opt, force_base=True)
        ref_weight = model.linear.weight.detach().clone()
        ref_buf = model.transposed_buf.detach().clone()
        ref_exp_avg = opt.state[model.linear.weight]["exp_avg"].detach().clone()
        ckptr.flush()

        # Save a delta step as well
        model.transposed_buf.mul_(1.5)
        ckptr.save_async(1, model, opt)
        ref_buf_s1 = model.transposed_buf.detach().clone()
        ckptr.flush()

    fresh = NonContigModel().to(device)
    fresh_opt = torch.optim.AdamW(fresh.parameters(), lr=1e-3)
    with epochfork.Checkpointer(ckpt_root, "py01_run") as ckptr:
        ckptr.restore(0, fresh, fresh_opt, device=device)
        assert torch.equal(fresh.linear.weight, ref_weight)
        assert torch.equal(fresh.transposed_buf, ref_buf)
        assert torch.equal(fresh_opt.state_dict()["state"][0]["exp_avg"], ref_exp_avg)

        ckptr.restore(1, fresh, device=device)
        assert torch.equal(fresh.transposed_buf, ref_buf_s1)


# ---------------------------------------------------------------------------
# PY-02: GpuKernels validation (safe under `python -O`), odd-offset checksum,
#        and native PyGpuKernels null/misaligned/varlen rejection
# ---------------------------------------------------------------------------


def test_py02_gpu_kernels_validation_without_asserts_and_odd_offset_checksum():
    assert torch.cuda.is_available()
    assert FATBIN_PATH.is_file(), f"Missing fatbin: {FATBIN_PATH}"
    gk = epochfork.GpuKernels(str(FATBIN_PATH), device_ordinal=0)

    # 1. CPU tensors must raise ValueError in ALL 5 methods (even under `python -O`!).
    cpu_u16 = torch.randint(0, 100, (8,), dtype=torch.uint16)
    cpu_i32 = torch.tensor([0, 4, 8], dtype=torch.int32)
    cpu_bf16 = torch.randn(16, dtype=torch.bfloat16)
    cpu_u8 = torch.zeros(16, dtype=torch.uint8)
    gpu_bf16 = cpu_bf16.cuda()
    gpu_u8 = cpu_u8.cuda()

    with pytest.raises(ValueError):
        gk.unpack_u16_to_i64(cpu_u16)
    with pytest.raises(ValueError):
        gk.build_varlen_positions(cpu_i32, 8)
    with pytest.raises(ValueError):
        gk.tensor_checksum(cpu_bf16)
    with pytest.raises(ValueError):
        gk.delta_encode_bf16(cpu_bf16, gpu_bf16)
    with pytest.raises(ValueError):
        gk.delta_encode_bf16(gpu_bf16, cpu_bf16)
    with pytest.raises(ValueError):
        gk.delta_decode_bf16(cpu_u8, gpu_u8, gpu_bf16)
    with pytest.raises(ValueError):
        gk.delta_decode_bf16(gpu_u8, cpu_u8, gpu_bf16)
    with pytest.raises(ValueError):
        gk.delta_decode_bf16(gpu_u8, gpu_u8, cpu_bf16)

    # Non-tensor inputs raise TypeError.
    with pytest.raises(TypeError):
        gk.tensor_checksum([1, 2, 3, 4])  # type: ignore[arg-type]

    # 2. delta_decode_bf16 validates hi/lo dtypes and numel matches base.
    with pytest.raises(ValueError):
        gk.delta_decode_bf16(gpu_u8.to(torch.int32), gpu_u8, gpu_bf16)
    with pytest.raises(ValueError):
        gk.delta_decode_bf16(gpu_u8, gpu_u8.to(torch.int16), gpu_bf16)
    with pytest.raises(ValueError):
        gk.delta_decode_bf16(gpu_u8[:8], gpu_u8, gpu_bf16)
    with pytest.raises(ValueError):
        gk.delta_decode_bf16(gpu_u8, gpu_u8[:8], gpu_bf16)

    # 3. build_varlen_positions validates cu_seqlens length & total_tokens bounds.
    with pytest.raises(ValueError):
        gk.build_varlen_positions(torch.tensor([0], dtype=torch.int32, device="cuda:0"), 4)
    with pytest.raises(ValueError):
        gk.build_varlen_positions(torch.tensor([0, 4], dtype=torch.int32, device="cuda:0"), -1)
    with pytest.raises(ValueError):
        gk.build_varlen_positions(
            torch.tensor([0, 4], dtype=torch.int32, device="cuda:0"), 0x8000_0000
        )

    # 4. tensor_checksum rejects non-4-byte-multiple lengths & clones odd-offset slices.
    with pytest.raises(ValueError):
        gk.tensor_checksum(torch.randn(3, dtype=torch.bfloat16, device="cuda:0"))  # 6 bytes
    with pytest.raises(ValueError):
        gk.tensor_checksum(torch.zeros(5, dtype=torch.uint8, device="cuda:0"))  # 5 bytes

    x = torch.randn(32, dtype=torch.bfloat16, device="cuda:0")
    odd_bf16_slice = x[1:9]  # 8 bf16 = 16 bytes, data_ptr() % 4 == 2!
    assert odd_bf16_slice.is_contiguous()
    assert odd_bf16_slice.data_ptr() % 4 == 2
    assert gk.tensor_checksum(odd_bf16_slice) == gk.tensor_checksum(odd_bf16_slice.clone())

    u = torch.randint(0, 255, (32,), dtype=torch.uint8, device="cuda:0")
    odd_u8_slice = u[1:17]  # 16 bytes, data_ptr() % 4 == 1!
    assert odd_u8_slice.is_contiguous()
    assert odd_u8_slice.data_ptr() % 4 == 1
    assert gk.tensor_checksum(odd_u8_slice) == gk.tensor_checksum(odd_u8_slice.clone())

    # 5. Native PyGpuKernels rejects null/misaligned pointers & invalid varlen with ValueError.
    native_gk = gk._native
    d_base = torch.zeros(64, dtype=torch.int64, device="cuda:0")
    ptr = d_base.data_ptr()
    assert ptr % 8 == 0

    with pytest.raises(ValueError):
        native_gk.unpack_u16_to_i64(0, ptr, 8)
    with pytest.raises(ValueError):
        native_gk.unpack_u16_to_i64(ptr + 1, ptr, 8)
    with pytest.raises(ValueError):
        native_gk.unpack_u16_to_i64(ptr, ptr + 4, 8)
    with pytest.raises(ValueError):
        native_gk.tensor_checksum_u32(0, 4)
    with pytest.raises(ValueError):
        native_gk.tensor_checksum_u32(ptr + 2, 4)
    with pytest.raises(ValueError):
        native_gk.delta_encode_bf16_gpu(ptr + 1, ptr, ptr, ptr, 8)
    with pytest.raises(ValueError):
        native_gk.delta_decode_bf16_gpu(ptr, ptr, ptr, ptr + 1, 8)
    with pytest.raises(ValueError):
        native_gk.build_varlen_positions(ptr, 0, ptr, ptr, 16)
    with pytest.raises(ValueError):
        native_gk.build_varlen_positions(ptr, 1, ptr, ptr, 0x8000_0000)
    with pytest.raises(ValueError):
        native_gk.build_varlen_positions(ptr + 2, 1, ptr, ptr, 16)

    # CUDA context must remain healthy after all rejected native calls!
    assert gk.tensor_checksum(odd_bf16_slice.clone()) != 0


# ---------------------------------------------------------------------------
# PY-03: DLPack owned CPU buffer & raw Box shape/strides lifetime safety
# ---------------------------------------------------------------------------


def test_py03_dlpack_cpu_and_cuda_lifetime_and_capsule_cleanup(tmp_path):
    store_root = str(tmp_path / "dlpack_store")
    ds = epochfork.DatasetStore(store_root)
    docs = [[(i * 13 + j) % 500 + 1 for j in range(40)] for i in range(16)]
    ds.ingest_tokens("dl_v1", docs, dedup_minhash=False)

    # 1. CPU DLPack: verify zero-copy ptr, in-place mutation safety, and surviving parent drop.
    cpu_loader = epochfork.DataLoader(store_root, "dl_v1", seq_len=64, batch_size=2, device="cpu")
    batch = next(cpu_loader)
    t_in = batch.input_ids
    t_cu = batch.cu_seqlens
    assert t_in.data_ptr() == batch.input_ids_ptr
    assert t_in.device.type == "cpu"
    orig_val = int(t_in[0, 0].item())
    # Drop batch container & loader while tensors stay alive via ManagedContext Arc!
    del batch
    del cpu_loader
    gc.collect()
    assert int(t_in[0, 0].item()) == orig_val
    # Mutate in-place through DLPack-handed CPU tensor (verifies mutable raw-buffer provenance).
    t_in[0, 0] = orig_val + 7
    assert int(t_in[0, 0].item()) == orig_val + 7
    assert t_cu.dtype == torch.int32

    # 2. Unconsumed DLPack capsule must invoke capsule_destructor cleanly on GC without leaking.
    native_loader = _native.NativeDataLoader(store_root, "dl_v1", seq_len=64, batch_size=2, device="cpu")
    nb = native_loader.next_batch()
    assert nb is not None
    cap = nb.input_ids.__dlpack__()
    del cap
    del nb
    del native_loader
    gc.collect()


# ---------------------------------------------------------------------------
# PY-04: Bit-exact preservation of unsupported dtypes & empty (0, 4) tensors
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("device", ["cpu", "cuda:0"])
def test_py04_unsupported_dtypes_and_empty_tensors_bit_exact_roundtrip(tmp_path, device):
    if device.startswith("cuda") and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")

    class ExoticDtypeModel(nn.Module):
        def __init__(self, init_random: bool = True):
            super().__init__()
            self.w = nn.Parameter(torch.randn(4, 4, dtype=torch.bfloat16))
            self.w_f64 = nn.Parameter(
                torch.tensor(
                    [[1.1234567890123456, -2.9876543210987654]],
                    dtype=torch.float64,
                )
                if init_random
                else torch.zeros((1, 2), dtype=torch.float64)
            )
            if init_random:
                f64 = torch.tensor(
                    [[1.2345678901234567, -0.0, 3.141592653589793, 1e-300]],
                    dtype=torch.float64,
                )
                c64 = torch.complex(
                    torch.tensor([[1.25, -2.5]], dtype=torch.float32),
                    torch.tensor([[3.75, -4.125]], dtype=torch.float32),
                )
                c128 = torch.complex(
                    torch.tensor([1.111111111111111], dtype=torch.float64),
                    torch.tensor([-2.222222222222222], dtype=torch.float64),
                )
                b = torch.tensor([[True, False, True, False]], dtype=torch.bool)
                i8 = torch.tensor([-128, -1, 0, 127], dtype=torch.int8)
                i16 = torch.tensor([-32768, 42, 32767], dtype=torch.int16)
                u16 = torch.tensor([0, 12345, 65535], dtype=torch.uint16)
                scalar_f64 = torch.tensor(2.718281828459045, dtype=torch.float64)
            else:
                f64 = torch.zeros((1, 4), dtype=torch.float64)
                c64 = torch.zeros((1, 2), dtype=torch.complex64)
                c128 = torch.zeros((1,), dtype=torch.complex128)
                b = torch.zeros((1, 4), dtype=torch.bool)
                i8 = torch.zeros((4,), dtype=torch.int8)
                i16 = torch.zeros((3,), dtype=torch.int16)
                u16 = torch.zeros((3,), dtype=torch.uint16)
                scalar_f64 = torch.tensor(0.0, dtype=torch.float64)

            self.register_buffer("buf_f64", f64)
            self.register_buffer("buf_c64", c64)
            self.register_buffer("buf_c128", c128)
            self.register_buffer("buf_bool", b)
            self.register_buffer("buf_i8", i8)
            self.register_buffer("buf_i16", i16)
            self.register_buffer("buf_u16", u16)
            self.register_buffer("buf_scalar_f64", scalar_f64)
            self.register_buffer("empty_fp32", torch.empty((0, 4), dtype=torch.float32))
            self.register_buffer("empty_f64", torch.empty((0, 4), dtype=torch.float64))
            self.register_buffer("empty_bool", torch.empty((0, 4), dtype=torch.bool))

    model = ExoticDtypeModel(init_random=True).to(device)
    opt = torch.optim.SGD(model.parameters(), lr=0.1)
    # Seed optimizer state with non-native dtypes:
    # - bool/int8 on bf16 param (pid 0)
    # - float64 + empty (0, 4) float64 on float64 param (pid 1, so PyTorch Optimizer.load_state_dict preserves float64)
    opt.state[model.w]["custom_bool"] = torch.tensor([True, False, True], dtype=torch.bool, device=device)
    opt.state[model.w]["custom_i8"] = torch.tensor([-5, 0, 127], dtype=torch.int8, device=device)
    opt.state[model.w_f64]["custom_f64"] = torch.tensor(
        [9.876543210987654, -1.234567890123456], dtype=torch.float64, device=device
    )
    opt.state[model.w_f64]["custom_empty"] = torch.empty((0, 4), dtype=torch.float64, device=device)

    ckpt_root = str(tmp_path / f"ckpts_py04_{device.replace(':', '_')}")
    with epochfork.Checkpointer(ckpt_root, "exotic_run", base_interval=5) as ckptr:
        ckptr.save_async(0, model, opt, metadata={"user_tag": "ok"}, save_rng=False, force_base=True)
        # Also save a delta step (step 1) with updated values.
        model.buf_f64.add_(1e-12)
        model.buf_bool.logical_not_()
        ckptr.save_async(1, model, opt, metadata={"user_tag": "delta"}, save_rng=False)
        ckptr.flush()

        ref_s1 = {k: v.detach().clone() for k, v in model.state_dict().items()}
        ref_opt_bool = opt.state[model.w]["custom_bool"].detach().clone()
        ref_opt_i8 = opt.state[model.w]["custom_i8"].detach().clone()
        ref_opt_f64 = opt.state[model.w_f64]["custom_f64"].detach().clone()

    fresh = ExoticDtypeModel(init_random=False).to(device)
    fresh_opt = torch.optim.SGD(fresh.parameters(), lr=0.1)
    with epochfork.Checkpointer(ckpt_root, "exotic_run") as ckptr:
        rep = ckptr.restore(1, fresh, fresh_opt, device=device)

    assert rep["metadata"] == {"user_tag": "delta"}
    assert "__raw_dtypes__" not in rep["metadata"]

    for name, expected in ref_s1.items():
        got = fresh.state_dict()[name]
        assert got.dtype == expected.dtype, f"dtype mismatch for {name}: {got.dtype} != {expected.dtype}"
        assert got.shape == expected.shape, f"shape mismatch for {name}: {got.shape} != {expected.shape}"
        if expected.numel() > 0:
            exp_u8 = (
                torch.view_as_real(expected).reshape(-1).view(torch.uint8)
                if expected.is_complex()
                else expected.reshape(-1).view(torch.uint8)
            )
            got_u8 = (
                torch.view_as_real(got).reshape(-1).view(torch.uint8)
                if got.is_complex()
                else got.reshape(-1).view(torch.uint8)
            )
            assert torch.equal(got_u8, exp_u8), f"bit-exact mismatch for {name}"

    got_opt_state1 = fresh_opt.state_dict()["state"][1]
    assert got_opt_state1["custom_f64"].dtype == torch.float64
    assert torch.equal(
        got_opt_state1["custom_f64"].view(torch.uint8), ref_opt_f64.view(torch.uint8)
    )
    assert got_opt_state1["custom_empty"].dtype == torch.float64
    assert tuple(got_opt_state1["custom_empty"].shape) == (0, 4)

    # Also verify exact non-floating optimizer tensor dtypes (`bool`, `int8`) reconstructed
    # by Checkpointer.restore BEFORE PyTorch's SGD.load_state_dict casts state to param.dtype!
    captured_opt_sd: dict = {}

    class _RecordingOpt:
        def load_state_dict(self, sd):
            captured_opt_sd.update(sd)

    fresh2 = ExoticDtypeModel(init_random=False).to(device)
    with epochfork.Checkpointer(ckpt_root, "exotic_run") as ckptr:
        ckptr.restore(1, fresh2, _RecordingOpt(), device=device)  # type: ignore[arg-type]

    assert captured_opt_sd["state"][0]["custom_bool"].dtype == torch.bool
    assert torch.equal(captured_opt_sd["state"][0]["custom_bool"], ref_opt_bool)
    assert captured_opt_sd["state"][0]["custom_i8"].dtype == torch.int8
    assert torch.equal(captured_opt_sd["state"][0]["custom_i8"], ref_opt_i8)
    assert captured_opt_sd["state"][1]["custom_f64"].dtype == torch.float64
    assert torch.equal(
        captured_opt_sd["state"][1]["custom_f64"].view(torch.uint8), ref_opt_f64.view(torch.uint8)
    )


# ---------------------------------------------------------------------------
# PY-05: load_branch_spec includes resume_cursor_bytes
# ---------------------------------------------------------------------------


def test_py05_load_branch_spec_includes_resume_cursor_bytes(tmp_path):
    store_root = str(tmp_path / "store")
    ckpt_root = str(tmp_path / "ckpts")
    ds = epochfork.DatasetStore(store_root)
    docs = [[(i * 17 + j) % 250 + 1 for j in range(32)] for i in range(16)]
    ds.ingest_tokens("v1", docs, dedup_minhash=False)

    loader = epochfork.DataLoader(store_root, "v1", seq_len=64, batch_size=2, device="cpu")
    batch = next(loader)
    model = nn.Linear(4, 4)
    with epochfork.Checkpointer(ckpt_root, "br_run") as ckptr:
        ckptr.save_async(0, model, cursor_bytes=batch.cursor_bytes, save_rng=False, force_base=True)
        ckptr.save_async(1, model, cursor_bytes=None, save_rng=False)
        ckptr.flush()

    created = epochfork.branch_run(
        ckpt_root, store_root, "br_run", "main", 0, "fork_with_cur", "v1", drop_doc_ids=[0]
    )
    loaded = epochfork.load_branch_spec(ckpt_root, "br_run", "fork_with_cur")
    assert "resume_cursor_bytes" in loaded
    assert isinstance(loaded["resume_cursor_bytes"], bytes)
    assert len(loaded["resume_cursor_bytes"]) > 0
    assert loaded["resume_cursor_bytes"] == created["resume_cursor_bytes"]

    created_none = epochfork.branch_run(
        ckpt_root, store_root, "br_run", "main", 1, "fork_no_cur", "v1"
    )
    loaded_none = epochfork.load_branch_spec(ckpt_root, "br_run", "fork_no_cur")
    assert "resume_cursor_bytes" in loaded_none
    assert created_none["resume_cursor_bytes"] is None
    assert loaded_none["resume_cursor_bytes"] is None


# ---------------------------------------------------------------------------
# PY-06: HubClient.sync_view rejects max_cache_mb overflow with ValueError
# ---------------------------------------------------------------------------


def test_py06_sync_view_max_cache_mb_overflow_rejected(tmp_path):
    hub_store = str(tmp_path / "hub_store")
    hub_ckpt = str(tmp_path / "hub_ckpts")
    cache_dir = str(tmp_path / "cache")
    ds = epochfork.DatasetStore(hub_store)
    ds.ingest_tokens("v1", [[1, 2, 3, 4, 5]], dedup_minhash=False)

    with epochfork.HubServer("127.0.0.1:0", hub_store, hub_ckpt, "secret-token") as hub:
        client = epochfork.HubClient(hub.addr, hub.cert_fingerprint, "secret-token")
        with pytest.raises(ValueError, match="overflow"):
            client.sync_view("v1", cache_dir, max_cache_mb=1 << 44)


# ---------------------------------------------------------------------------
# PY-07 & LIN-15: Path traversal rejection + BlameBundle store_root + quoting
# ---------------------------------------------------------------------------


def test_py07_and_lin15_path_traversal_and_blame_store_root_quoting(tmp_path):
    ckpt_root = str(tmp_path / "dir with space" / "ckpts")
    store_root = str(tmp_path / "store with space & meta" / "store")
    bad_inputs = ["../escape", "a/b", "a\\b", "CON", "C:drive", ""]

    for bad in bad_inputs:
        with pytest.raises(ValueError):
            epochfork.Checkpointer(ckpt_root, bad)
        with pytest.raises(ValueError):
            epochfork.Checkpointer(ckpt_root, "valid_run", branch=bad)
        with pytest.raises(ValueError):
            epochfork.RunTracker(ckpt_root, bad)
        with pytest.raises(ValueError):
            epochfork.RunTracker(ckpt_root, "valid_run", branch=bad)
        with pytest.raises(ValueError):
            epochfork.branch_run(ckpt_root, store_root, bad, "main", 0, "b2", "v1")
        with pytest.raises(ValueError):
            epochfork.branch_run(ckpt_root, store_root, "valid_run", bad, 0, "b2", "v1")
        with pytest.raises(ValueError):
            epochfork.branch_run(ckpt_root, store_root, "valid_run", "main", 0, bad, "v1")
        with pytest.raises(ValueError):
            epochfork.load_branch_spec(ckpt_root, bad, "main")
        with pytest.raises(ValueError):
            epochfork.load_branch_spec(ckpt_root, "valid_run", bad)
        with pytest.raises(ValueError):
            epochfork.export_blame_bundle(
                ckpt_root, store_root, bad, "main", 0, "v1", str(tmp_path / "out.epbundle")
            )
        with pytest.raises(ValueError):
            epochfork.export_blame_bundle(
                ckpt_root, store_root, "valid_run", bad, 0, "v1", str(tmp_path / "out.epbundle")
            )
        with pytest.raises(ValueError):
            epochfork.wal_suspect_docs(ckpt_root, bad, "main", 0, 1)
        with pytest.raises(ValueError):
            epochfork.wal_suspect_docs(ckpt_root, "valid_run", bad, 0, 1)
        with pytest.raises(ValueError):
            epochfork.restore_checkpoint_readonly(ckpt_root, bad, "main", 0)
        with pytest.raises(ValueError):
            epochfork.restore_checkpoint_readonly(ckpt_root, "valid_run", bad, 0)
        with pytest.raises(ValueError):
            epochfork.list_committed_steps_readonly(ckpt_root, bad, "main")
        with pytest.raises(ValueError):
            epochfork.list_committed_steps_readonly(ckpt_root, "valid_run", bad)

    # End-to-end blame bundle with spaces/metacharacters in paths + store_root propagation!
    ds = epochfork.DatasetStore(store_root)
    docs = [[(i * 7 + t) % 60 + 1 for t in range(16)] for i in range(6)]
    rep = ds.ingest_tokens("v1", docs, dedup_minhash=False)

    def build_model():
        return nn.Sequential(nn.Embedding(64, 16), nn.Linear(16, 64))

    model = build_model()
    with epochfork.Checkpointer(ckpt_root, "blame_run") as ckptr:
        ckptr.save_async(0, model, save_rng=False, force_base=True)
        ckptr.flush()

    tracker = epochfork.RunTracker(ckpt_root, "blame_run", branch="main", view_hash=rep["view_hash"])
    valid_hex = "ab" * 32
    tracker._native.log_step(1, [0, 1], [16, 16], valid_hex, 5.0, 10.0, 1e-3, 100.0, None, 0)
    tracker.sync()

    bundle_path = str(tmp_path / "dir with space" / "blame.epbundle")
    exported = epochfork.export_blame_bundle(
        ckpt_root, store_root, "blame_run", "main", 1, "v1", bundle_path
    )
    loaded = epochfork.load_blame_bundle(bundle_path)
    assert exported["store_root"] == store_root
    assert loaded["store_root"] == store_root

    res = epochfork.replay_blame(bundle_path, build_model, device="cpu")
    cmd = res["suggested_branch_cmd"]
    assert "--store" in cmd
    assert "--ckpt-root" in cmd
    # Both paths have spaces (and store_root has `&`) so both MUST be quoted!
    assert f'"{ckpt_root}"' in cmd or shlex.quote(ckpt_root) in cmd
    assert f'"{store_root}"' in cmd or shlex.quote(store_root) in cmd

    # Explicit overrides take precedence in suggested_branch_cmd.
    alt_store = str(tmp_path / "override store; evil")
    res_ov = epochfork.replay_blame(
        bundle_path,
        build_model,
        device="cpu",
        ckpt_root_override=ckpt_root,
        store_root_override=alt_store,
    )
    assert "--store" in res_ov["suggested_branch_cmd"]
    assert f'"{alt_store}"' in res_ov["suggested_branch_cmd"] or shlex.quote(alt_store) in res_ov["suggested_branch_cmd"]

    # HubClient also rejects path traversal in run_id/branch with ValueError.
    with epochfork.HubServer("127.0.0.1:0", store_root, ckpt_root, "tok-py07") as hub:
        client = epochfork.HubClient(hub.addr, hub.cert_fingerprint, "tok-py07")
        for bad in ("../escape", "CON", "a/b"):
            with pytest.raises(ValueError):
                client.push_checkpoint_step(ckpt_root, bad, "main", 0)
            with pytest.raises(ValueError):
                client.push_checkpoint_step(ckpt_root, "blame_run", bad, 0)
            with pytest.raises(ValueError):
                client.pull_checkpoint_step(ckpt_root, bad, "main", 0)
            with pytest.raises(ValueError):
                client.pull_checkpoint_step(ckpt_root, "blame_run", bad, 0)


# ---------------------------------------------------------------------------
# PY-08: Weakref Checkpointer GC, close()/context mgr, read-only replay/bisect,
#        and LIN-01 bisect Skip handling
# ---------------------------------------------------------------------------


def test_py08_checkpointer_weakref_gc_close_readonly_and_bisect_skip(tmp_path, monkeypatch):
    ckpt_root = str(tmp_path / "ckpts_py08")
    store_root = str(tmp_path / "store_py08")

    # 1. Weakref GC reclamation (atexit must NOT hold a strong reference to Checkpointer!).
    ck = epochfork.Checkpointer(ckpt_root, "gc_run")
    w = weakref.ref(ck)
    del ck
    gc.collect()
    assert w() is None, "Checkpointer leaked due to strong atexit reference!"

    # 2. Context manager + close() marks Checkpointer closed cleanly.
    model = nn.Sequential(nn.Embedding(64, 16), nn.Linear(16, 64))
    with epochfork.Checkpointer(ckpt_root, "ro_run", base_interval=2) as ckptr:
        for step in (0, 2, 4, 6, 8):
            with torch.no_grad():
                model[1].weight.fill_(float(step))
            ckptr.save_async(step, model, save_rng=False)
        ckptr.flush()
    with pytest.raises(RuntimeError, match="closed"):
        ckptr.flush()

    # Populate WAL for bisect + blame
    ds = epochfork.DatasetStore(store_root)
    docs = [[(i * 5 + t) % 60 + 1 for t in range(12)] for i in range(10)]
    ds.ingest_tokens("v1", docs, dedup_minhash=False)
    tracker = epochfork.RunTracker(ckpt_root, "ro_run")
    h = "01" * 32
    for step in range(1, 9):
        tracker._native.log_step(step, [step], [12], h, 1.0, 1.0, 1e-3, 10.0, None, 0)
    tracker.sync()

    bundle_path = str(tmp_path / "ro_blame.epbundle")
    epochfork.export_blame_bundle(ckpt_root, store_root, "ro_run", "main", 4, "v1", bundle_path)

    # 3. Ensure read-only helpers never create directories, and `replay_blame` / `bisect_run`
    #    NEVER instantiate `Checkpointer`.
    nonexistent_root = tmp_path / "must_never_be_created"
    assert epochfork.list_committed_steps_readonly(str(nonexistent_root), "ro_run", "main") == []
    assert not nonexistent_root.exists()
    with pytest.raises(RuntimeError):
        epochfork.restore_checkpoint_readonly(str(nonexistent_root), "ro_run", "main", 0)
    assert not nonexistent_root.exists()

    def _forbid_checkpointer(*_args, **_kwargs):
        raise AssertionError("read-only replay_blame/bisect_run must NEVER instantiate Checkpointer!")

    monkeypatch.setattr(epochfork, "Checkpointer", _forbid_checkpointer)
    before_files = sorted(str(p.relative_to(ckpt_root)) for p in Path(ckpt_root).rglob("*"))

    def build_m():
        return nn.Sequential(nn.Embedding(64, 16), nn.Linear(16, 64))

    replay_res = epochfork.replay_blame(bundle_path, build_m, device="cpu")
    assert replay_res["top_culprit_doc_id"] == 4
    assert sorted(str(p.relative_to(ckpt_root)) for p in Path(ckpt_root).rglob("*")) == before_files

    # 4. LIN-01 bisect Skip test: step 4 returns "skip", step 2 is bad!
    #    Buggy `lo = mid` on skip would wrongly mark step 4 good and miss step 2 being bad!
    def eval_skip_early_bad(step: int, m: nn.Module):
        assert float(m[1].weight[0, 0].item()) == float(step)
        if step == 4:
            return "skip"
        return step < 2

    rep1 = epochfork.bisect_run(
        ckpt_root, "ro_run", "main", 0, 8, eval_skip_early_bad, build_m, device="cpu"
    )
    assert rep1["last_good_step"] == 0
    assert rep1["first_bad_step"] == 2
    assert (4, "skip") in rep1["tested_steps"]
    assert 2 in rep1["suspect_doc_ids"]

    # Second skip scenario: step 4 returns None (skip), step 2 is good, step 6 is bad -> [2, 6].
    def eval_skip_middle(step: int, _m: nn.Module):
        if step == 4:
            return None
        return step <= 2

    rep2 = epochfork.bisect_run(
        ckpt_root, "ro_run", "main", 0, 8, eval_skip_middle, build_m, device="cpu"
    )
    assert rep2["last_good_step"] == 2
    assert rep2["first_bad_step"] == 6
    assert set(rep2["suspect_doc_ids"]) >= {3, 4, 5, 6}


# ---------------------------------------------------------------------------
# PY-09: hw_info() is context-free and never initializes a CUDA context
# ---------------------------------------------------------------------------


def test_py09_hw_info_does_not_create_cuda_context():
    code = (
        "import torch, epochfork\n"
        "assert not torch.cuda.is_initialized()\n"
        "info = epochfork.hw_info()\n"
        "assert 'cpu_tier' in info and 'cuda_available' in info\n"
        "assert not torch.cuda.is_initialized(), 'hw_info() must not retain/initialize CUDA primary context!'\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"stderr:\n{proc.stderr}\nstdout:\n{proc.stdout}"


# ---------------------------------------------------------------------------
# PY-10: RunTracker.log_step validates blake3 hex & doc_ids/counts length
# ---------------------------------------------------------------------------


def test_py10_run_tracker_log_step_validation(tmp_path):
    ckpt_root = str(tmp_path / "ckpts_py10")
    tracker = epochfork.RunTracker(ckpt_root, "val_run", warmup=2, spike_sigma=3.0)
    good_hex = "fe" * 32

    # Invalid hex string -> ValueError (never silently zeroed!)
    with pytest.raises(ValueError, match="hex"):
        tracker._native.log_step(0, [1], [10], "not-valid-hex!!", 1.0, 1.0)

    # Valid hex but wrong length (not 32 bytes / 64 hex chars) -> ValueError
    with pytest.raises(ValueError, match="32 bytes"):
        tracker._native.log_step(0, [1], [10], "abcd", 1.0, 1.0)

    # Mismatched doc_ids vs doc_token_counts lengths -> ValueError
    with pytest.raises(ValueError, match="length"):
        tracker._native.log_step(0, [1, 2], [10], good_hex, 1.0, 1.0)

    # Valid call succeeds cleanly
    alert = tracker._native.log_step(0, [1, 2], [10, 20], good_hex, 1.0, 1.0)
    assert alert is None
    tracker.sync()


# ---------------------------------------------------------------------------
# PY-11: _restore_rng_blob scales down 4-GPU RNG state onto 1-GPU machine
# ---------------------------------------------------------------------------


def test_py11_restore_rng_blob_multi_gpu_scale_down():
    assert torch.cuda.is_available()
    torch.cuda.manual_seed(2026)
    s0 = torch.cuda.get_rng_state(device=0).clone()
    expected_next = torch.randn(8, device="cuda:0")

    # Build a synthetic 4-GPU RNG blob (e.g. checkpointed on a 4xH100 node)
    blob_io = io.BytesIO()
    torch.save(
        {
            "cpu": torch.get_rng_state(),
            "cuda": [s0.clone(), s0.clone(), s0.clone(), s0.clone()],
        },
        blob_io,
    )

    # Advance CUDA RNG state away from s0
    _ = torch.randn(1024, device="cuda:0")

    # Restoring a 4-GPU RNG blob on this 1-GPU machine must succeed & restore device 0!
    epochfork._restore_rng_blob(blob_io.getvalue())
    got_next = torch.randn(8, device="cuda:0")
    assert torch.equal(got_next, expected_next)


# ---------------------------------------------------------------------------
# PY-12: `import epochfork` & non-PyTorch APIs work without `torch` installed
# ---------------------------------------------------------------------------


def test_py12_import_epochfork_without_torch_and_pyproject_optional_dep(tmp_path):
    # 1. Verify pyproject.toml declares optional `torch` dependency.
    pyproject = tomllib.loads((REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    opt_deps = pyproject["project"]["optional-dependencies"]
    assert "torch" in opt_deps
    assert any(dep.startswith("torch>=") for dep in opt_deps["torch"])

    # 2. Verify importing epochfork and calling all non-PyTorch APIs works with torch absent!
    store_dir = str(tmp_path / "no_torch_store")
    ckpt_dir = str(tmp_path / "no_torch_ckpts")
    code = f"""
import sys
sys.modules["torch"] = None
import epochfork

info = epochfork.hw_info()
assert "cpu_tier" in info
assert epochfork.crc32c(b"123456789") == 0xE3069283
enc = epochfork.delta_encode_bf16(b"\\x00\\x3f\\x01\\x3f", b"\\x00\\x3f\\x00\\x3f")
assert epochfork.delta_decode_bf16(enc, b"\\x00\\x3f\\x00\\x3f") == b"\\x00\\x3f\\x01\\x3f"

ds = epochfork.DatasetStore({store_dir!r})
rep = ds.ingest_tokens("v1", [[1, 2, 3, 4], [5, 6, 7, 8]], dedup_minhash=False)
assert rep["kept_docs"] == 2

tracker = epochfork.RunTracker({ckpt_dir!r}, "notorch_run")
tracker._native.log_step(0, [0], [4], "aa" * 32, 1.0, 0.5)
tracker.sync()
assert epochfork.list_committed_steps_readonly({ckpt_dir!r}, "notorch_run", "main") == []

with epochfork.HubServer("127.0.0.1:0", {store_dir!r}, {ckpt_dir!r}, "tok123") as hub:
    client = epochfork.HubClient(hub.addr, hub.cert_fingerprint, "tok123")
    synced = client.sync_view("v1", {str(tmp_path / 'no_torch_cache')!r}, max_cache_mb=64)
    assert synced["name"] == "v1"

try:
    epochfork.DataLoader({store_dir!r}, "v1", device="cpu")
    raise AssertionError("DataLoader should require torch")
except ImportError as exc:
    assert "torch" in str(exc).lower()
"""
    proc = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"stderr:\n{proc.stderr}\nstdout:\n{proc.stdout}"


# ---------------------------------------------------------------------------
# PY-13: DatasetStore.ingest_tokens validates domains/qualities lengths & finiteness
# ---------------------------------------------------------------------------


def test_py13_ingest_tokens_validates_lengths_and_finite_qualities(tmp_path):
    ds = epochfork.DatasetStore(str(tmp_path / "py13_store"))
    docs = [[1, 2, 3], [4, 5, 6]]

    with pytest.raises(ValueError, match="domains"):
        ds.ingest_tokens("v1", docs, domains=[0])
    with pytest.raises(ValueError, match="qualities"):
        ds.ingest_tokens("v1", docs, qualities=[0.5])
    with pytest.raises(ValueError, match="finite"):
        ds.ingest_tokens("v1", docs, qualities=[0.5, float("nan")])
    with pytest.raises(ValueError, match="finite"):
        ds.ingest_tokens("v1", docs, qualities=[float("inf"), 0.5])
    with pytest.raises(ValueError, match="finite"):
        ds.ingest_tokens("v1", docs, qualities=[0.5, float("-inf")])

    ok = ds.ingest_tokens("v1", docs, domains=[1, 2], qualities=[0.8, 0.9], dedup_minhash=False)
    assert ok["kept_docs"] == 2


# ---------------------------------------------------------------------------
# PY-14: GIL release concurrency & HubServer.drop without deadlocking Python threads
# ---------------------------------------------------------------------------


def test_py14_gil_release_concurrency_and_hub_server_drop(tmp_path):
    hub_store = str(tmp_path / "hub_store")
    hub_ckpt = str(tmp_path / "hub_ckpts")
    local_ckpt = str(tmp_path / "local_ckpt")
    local_cache = str(tmp_path / "local_cache")

    ds = epochfork.DatasetStore(hub_store)
    docs = [[(i * 19 + j) % 400 + 1 for j in range(64)] for i in range(64)]
    ds.ingest_tokens("v_gil", docs, dedup_minhash=False)

    stop = threading.Event()
    ticks = 0

    def _counter():
        nonlocal ticks
        while not stop.is_set():
            ticks += 1
            time.sleep(0.001)

    t = threading.Thread(target=_counter, daemon=True)
    t.start()
    try:
        # Start HubServer without context manager and drop via GC later to exercise PyHubServer::drop GIL release!
        srv = epochfork.HubServer("127.0.0.1:0", hub_store, hub_ckpt, "gil-token")
        client = epochfork.HubClient(srv.addr, srv.cert_fingerprint, "gil-token")

        before = ticks
        rep = client.sync_view("v_gil", local_cache, max_cache_mb=128)
        assert rep["name"] == "v_gil"

        # Exercise Checkpointer save_async + flush + restore_checkpoint_readonly while counter runs.
        model = nn.Sequential(nn.Linear(256, 256), nn.Linear(256, 256))
        if torch.cuda.is_available():
            model = model.cuda()
        with epochfork.Checkpointer(local_ckpt, "gil_run") as ckptr:
            for step in range(4):
                ckptr.save_async(step, model, save_rng=False)
            ckptr.flush()

        _ = epochfork.list_committed_steps_readonly(local_ckpt, "gil_run", "main")
        _ = epochfork.restore_checkpoint_readonly(local_ckpt, "gil_run", "main", 3)

        client.push_checkpoint_step(local_ckpt, "gil_run", "main", 3)
        client.pull_checkpoint_step(str(tmp_path / "pulled"), "gil_run", "main", 3)

        # Explicitly drop HubServer via GC (without calling shutdown()) while Python thread runs!
        del client
        del srv
        gc.collect()

        assert ticks > before, "Python thread made zero progress (GIL was held across blocking ops!)"
    finally:
        stop.set()
        t.join(timeout=5.0)
        assert not t.is_alive()


# ---------------------------------------------------------------------------
# CKPT-03 Lockstep: NativeCheckpointer rejects null & overflowing CUDA ptrs
# ---------------------------------------------------------------------------


def test_ckpt03_native_checkpointer_rejects_null_and_overflow_cuda_ptr(tmp_path):
    ckpt_root = str(tmp_path / "ckpts_ckpt03")
    with epochfork.Checkpointer(ckpt_root, "ptr_run") as ckptr:
        native = ckptr._native
        assert native is not None

        # Non-empty tensor with null CUDA ptr -> ValueError
        with pytest.raises(ValueError, match="null CUDA"):
            native.save_async(
                0,
                [("w", [4], "fp32", True, 0, 0, 16, None)],
                None,
                None,
                "{}",
                True,
            )

        # ptr + byte_len overflowing u64 -> ValueError
        with pytest.raises(ValueError, match="overflow"):
            native.save_async(
                0,
                [("w", [4], "fp32", True, 0, (1 << 64) - 4, 16, None)],
                None,
                None,
                "{}",
                True,
            )

        # Empty CUDA tensor (byte_len=0, ptr=0) must be accepted cleanly!
        native.save_async(
            0,
            [("empty_w", [0, 4], "fp32", True, 0, 0, 0, None)],
            None,
            None,
            "{}",
            True,
        )
        ckptr.flush()

    restored = epochfork.restore_checkpoint_readonly(ckpt_root, "ptr_run", "main", 0)
    assert len(restored["tensors"]) == 1
    assert restored["tensors"][0]["bytes"] == b""
    assert restored["tensors"][0]["shape"] == [0, 4]


# ---------------------------------------------------------------------------
# Wave 0E Regressions: TE _extra_state, 0-D Tensor lr / tuple betas,
#                      preemption handler GC/restore, DLPack v1.0, replay_blame chunking
# ---------------------------------------------------------------------------


def test_wave0e_non_tensor_extra_state_and_typed_optimizer_roundtrip(tmp_path):
    class ExtraStateModule(nn.Module):
        def __init__(self, payload: bytes):
            super().__init__()
            self.linear = nn.Linear(8, 8)
            self._te_payload = payload

        def forward(self, x):
            return self.linear(x)

        def get_extra_state(self):
            return io.BytesIO(self._te_payload)

        def set_extra_state(self, state):
            assert isinstance(state, io.BytesIO)
            self._te_payload = state.getvalue()

    dev = "cuda:0" if torch.cuda.is_available() else "cpu"
    model = ExtraStateModule(b"fp8-amax-history-v1\x00\xff").to(dev)
    # 0-D Tensor lr + tuple betas (capturable AdamW / LR scheduler pattern)
    opt = torch.optim.AdamW(
        model.parameters(),
        lr=torch.tensor(2.5e-4, dtype=torch.float32),
        betas=(0.9, 0.95),
    )
    x = torch.randn(2, 8, device=dev)
    model(x).pow(2).mean().backward()
    opt.step()

    ckpt_root = str(tmp_path / "ckpts_extra")
    with epochfork.Checkpointer(ckpt_root, "extra_run", base_interval=4) as ckptr:
        ckptr.save_async(0, model, opt, save_rng=False, force_base=True)
        ckptr.flush()

    fresh = ExtraStateModule(b"stale").to(dev)
    fresh_opt = torch.optim.AdamW(
        fresh.parameters(),
        lr=torch.tensor(1.0e-3, dtype=torch.float32),
        betas=(0.5, 0.5),
    )
    with epochfork.Checkpointer(ckpt_root, "extra_run") as ckptr:
        rep = ckptr.restore(0, fresh, fresh_opt, device=dev)

    assert "__model_extra_state__" not in rep["metadata"]
    assert "__tensor_devices__" not in rep["metadata"]
    assert fresh._te_payload == b"fp8-amax-history-v1\x00\xff"
    assert torch.equal(fresh.linear.weight, model.linear.weight)

    pg = fresh_opt.param_groups[0]
    assert isinstance(pg["betas"], tuple)
    assert pg["betas"] == (0.9, 0.95)
    assert isinstance(pg["lr"], torch.Tensor)
    assert pg["lr"].ndim == 0
    assert torch.isclose(pg["lr"].cpu(), torch.tensor(2.5e-4, dtype=torch.float32))


def test_wave0e_preemption_handler_weakref_restore_and_thread_guard(tmp_path):
    import signal

    ckpt_root = str(tmp_path / "ckpts_sig")
    orig_sigint = signal.getsignal(signal.SIGINT)
    orig_sigterm = signal.getsignal(signal.SIGTERM)

    # 1. Calling from non-main thread must raise RuntimeError.
    with epochfork.Checkpointer(ckpt_root, "sig_thread") as ckptr:
        err_holder: list[Exception] = []

        def _worker():
            try:
                ckptr.install_preemption_handler()
            except Exception as exc:
                err_holder.append(exc)

        t = threading.Thread(target=_worker)
        t.start()
        t.join(timeout=5.0)
        assert len(err_holder) == 1 and isinstance(err_holder[0], RuntimeError)

    # 2. Installing on main thread restores original handlers on close().
    with epochfork.Checkpointer(ckpt_root, "sig_close") as ckptr:
        ckptr.install_preemption_handler()
        assert signal.getsignal(signal.SIGINT) is not orig_sigint
    assert signal.getsignal(signal.SIGINT) is orig_sigint
    assert signal.getsignal(signal.SIGTERM) is orig_sigterm

    # 3. Installing handler does NOT hold a strong reference preventing GC!
    ck = epochfork.Checkpointer(ckpt_root, "sig_gc")
    ck.install_preemption_handler()
    w = weakref.ref(ck)
    del ck
    gc.collect()
    assert w() is None, "install_preemption_handler leaked Checkpointer reference!"
    assert signal.getsignal(signal.SIGINT) is orig_sigint
    assert signal.getsignal(signal.SIGTERM) is orig_sigterm


def test_wave0e_dlpack_v1_kwargs_and_device_validation(tmp_path):
    store_root = str(tmp_path / "dlv1_store")
    ds = epochfork.DatasetStore(store_root)
    docs = [[(i * 11 + j) % 200 + 1 for j in range(32)] for i in range(8)]
    ds.ingest_tokens("dl_v1", docs, dedup_minhash=False)

    # Strict device validation
    for bad_dev in ("meta", "mps", "xpu", "cuda:-1", "cuda:abc"):
        with pytest.raises(ValueError):
            epochfork.DataLoader(store_root, "dl_v1", seq_len=32, batch_size=2, device=bad_dev)

    native_loader = _native.NativeDataLoader(
        store_root, "dl_v1", seq_len=32, batch_size=2, device="cpu"
    )
    nb = native_loader.next_batch()
    assert nb is not None
    # DLPack v1.0 signature kwargs accepted cleanly
    cap = nb.input_ids.__dlpack__(stream=None, max_version=(1, 0), dl_device=None, copy=None)
    t = torch.from_dlpack(nb.input_ids)
    assert tuple(t.shape) == (2, 32)
    del cap
    with pytest.raises(ValueError, match="copy=True"):
        nb.input_ids.__dlpack__(copy=True)

    # Verify world_size=2 defaults to DropLast (equal batch counts across ranks),
    # while explicit end_of_epoch="allow_partial" delivers every trailing row.
    docs_odd = [[(i * 17 + j) % 200 + 1 for j in range(30)] for i in range(9)]
    ds.ingest_tokens("dl_odd", docs_odd, dedup_minhash=False)
    r0_drop = list(
        epochfork.DataLoader(
            store_root, "dl_odd", seq_len=32, batch_size=2, device="cpu", rank=0, world_size=2
        )
    )
    r1_drop = list(
        epochfork.DataLoader(
            store_root, "dl_odd", seq_len=32, batch_size=2, device="cpu", rank=1, world_size=2
        )
    )
    assert len(r0_drop) == len(r1_drop)
    r0_part = sum(
        b.input_ids.shape[0]
        for b in epochfork.DataLoader(
            store_root,
            "dl_odd",
            seq_len=32,
            batch_size=2,
            device="cpu",
            rank=0,
            world_size=2,
            end_of_epoch="allow_partial",
        )
    )
    r1_part = sum(
        b.input_ids.shape[0]
        for b in epochfork.DataLoader(
            store_root,
            "dl_odd",
            seq_len=32,
            batch_size=2,
            device="cpu",
            rank=1,
            world_size=2,
            end_of_epoch="allow_partial",
        )
    )
    assert r0_part + r1_part == 9


def test_wave0e_replay_blame_long_doc_chunking_rng_preservation_and_default_fatbin(tmp_path):
    store_root = str(tmp_path / "chunk_store")
    ckpt_root = str(tmp_path / "chunk_ckpts")

    # Model with strict max positional embedding of 32 tokens!
    class BoundedPosModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.tok = nn.Embedding(64, 16)
            self.pos = nn.Embedding(32, 16)
            self.bn = nn.BatchNorm1d(16)
            self.head = nn.Linear(16, 64)

        def forward(self, x):
            b, t = x.shape
            assert t <= 32, f"sequence length {t} exceeded pos embedding limit 32"
            positions = torch.arange(t, device=x.device).unsqueeze(0).expand(b, t)
            h = self.tok(x) + self.pos(positions)
            h = self.bn(h.transpose(1, 2)).transpose(1, 2)
            return self.head(h)

    ds = epochfork.DatasetStore(store_root)
    # 120-token document (> 32 max_seq_len) would crash positional embedding without chunking!
    docs = [
        [((t * 3 + 1) % 60) + 1 for t in range(120)],
        [((t * 5 + 2) % 60) + 1 for t in range(24)],
    ]
    rep = ds.ingest_tokens("chunk_v1", docs, dedup_minhash=False)

    model = BoundedPosModel()
    with epochfork.Checkpointer(ckpt_root, "chunk_run") as ckptr:
        ckptr.save_async(0, model, save_rng=False, force_base=True)
        ckptr.flush()

    tracker = epochfork.RunTracker(ckpt_root, "chunk_run", view_hash=rep["view_hash"])
    tracker._native.log_step(1, [0, 1], [120, 24], "cc" * 32, 4.0, 2.0, 1e-3, 100.0, None, 0)
    tracker.sync()

    bundle_path = str(tmp_path / "chunk.epbundle")
    epochfork.export_blame_bundle(
        ckpt_root, store_root, "chunk_run", "main", 1, "chunk_v1", bundle_path
    )

    torch.manual_seed(98765)
    expected_rand = torch.randn(8)
    torch.manual_seed(98765)
    res = epochfork.replay_blame(
        bundle_path, BoundedPosModel, device="cpu", max_seq_len=32
    )
    after_rand = torch.randn(8)
    assert torch.equal(after_rand, expected_rand), "replay_blame mutated caller CPU RNG state!"
    assert len(res["ranked_docs"]) == 2
    assert {d["doc_id"] for d in res["ranked_docs"]} == {0, 1}

    if torch.cuda.is_available():
        gk_default = epochfork.GpuKernels()
        t_gpu = torch.zeros(16, dtype=torch.bfloat16, device="cuda:0")
        assert gk_default.tensor_checksum(t_gpu) == gk_default.tensor_checksum(t_gpu)
