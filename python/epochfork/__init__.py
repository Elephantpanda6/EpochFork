"""EpochFork — x86-64 + CUDA Git-style time-travel, deterministic elastic data engine
and async ordered-float delta checkpointer for PyTorch."""

from __future__ import annotations

import atexit
import io
import json
import math
import signal
from dataclasses import dataclass
from typing import Any, Callable, Iterator, Optional

import torch

from epochfork._native import (
    Batch as _NativeBatch,
    DatasetStore,
    DlpackBuffer,
    NativeCheckpointer as _NativeCheckpointer,
    NativeDataLoader as _NativeDataLoader,
    NativeGpuKernels as _NativeGpuKernels,
    NativeHubClient as _NativeHubClient,
    NativeHubServer as _NativeHubServer,
    RunTracker as _NativeRunTracker,
    hw_info,
    py_branch_run as branch_run,
    py_crc32c as crc32c,
    py_delta_decode_bf16 as delta_decode_bf16,
    py_delta_decode_fp32 as delta_decode_fp32,
    py_delta_encode_bf16 as delta_encode_bf16,
    py_delta_encode_fp32 as delta_encode_fp32,
    py_export_blame_bundle as export_blame_bundle,
    py_load_blame_bundle as load_blame_bundle,
    py_load_branch_spec as load_branch_spec,
    py_wal_suspect_docs as wal_suspect_docs,
)

__all__ = [
    "DatasetStore",
    "DataLoader",
    "TorchBatch",
    "Checkpointer",
    "RunTracker",
    "DlpackBuffer",
    "hw_info",
    "crc32c",
    "delta_encode_bf16",
    "delta_decode_bf16",
    "delta_encode_fp32",
    "delta_decode_fp32",
    "branch_run",
    "load_branch_spec",
    "export_blame_bundle",
    "load_blame_bundle",
    "replay_blame",
    "bisect_run",
    "HubServer",
    "HubClient",
    "GpuKernels",
]

_DTYPE_TO_STR = {
    torch.bfloat16: "bf16",
    torch.float32: "fp32",
    torch.float16: "fp16",
    torch.int64: "i64",
    torch.int32: "i32",
    torch.uint8: "u8",
}

_STR_TO_DTYPE = {v: k for k, v in _DTYPE_TO_STR.items()}


@dataclass
class TorchBatch:
    """Zero-copy PyTorch tensor view over an EpochFork packed batch."""

    input_ids: torch.Tensor
    labels: torch.Tensor
    position_ids: torch.Tensor
    cu_seqlens: torch.Tensor
    max_seqlen: int
    batch_index: int
    doc_ids: list[int]
    doc_token_counts: list[int]
    real_tokens: int
    pad_tokens: int
    packing_density: float
    batch_blake3: str
    cursor_bytes: bytes
    input_ids_ptr: int


class DataLoader:
    """Drop-in PyTorch elastic deterministic DataLoader backed by Rust + Zig AVX2 + CUDA DLPack."""

    def __init__(
        self,
        store_root: str,
        view_name: str,
        *,
        seq_len: int = 2048,
        batch_size: int = 4,
        device: str = "cuda",
        pad_token_id: int = 0,
        pack_window_docs: int = 128,
        prefetch_batches: int = 3,
        rank: int = 0,
        world_size: int = 1,
        seed: int = 42,
        max_epochs: int = 1,
        cursor_bytes: Optional[bytes] = None,
    ) -> None:
        if device.startswith("cuda") and torch.cuda.is_available():
            idx = int(device.split(":")[1]) if ":" in device else 0
            torch.cuda.init()
            _ = torch.empty(1, device=f"cuda:{idx}")

        self._native = _NativeDataLoader(
            store_root=store_root,
            view_name=view_name,
            seq_len=seq_len,
            batch_size=batch_size,
            device=device,
            pad_token_id=pad_token_id,
            pack_window_docs=pack_window_docs,
            prefetch_batches=prefetch_batches,
            rank=rank,
            world_size=world_size,
            seed=seed,
            max_epochs=max_epochs,
            cursor_bytes=cursor_bytes,
        )

    def cursor_bytes(self) -> bytes:
        return bytes(self._native.cursor_bytes())

    def __iter__(self) -> Iterator[TorchBatch]:
        return self

    def __next__(self) -> TorchBatch:
        nb: Optional[_NativeBatch] = self._native.next_batch()
        if nb is None:
            raise StopIteration
        raw_in = nb.input_ids
        ptr = raw_in.data_ptr
        return TorchBatch(
            input_ids=torch.from_dlpack(raw_in),
            labels=torch.from_dlpack(nb.labels),
            position_ids=torch.from_dlpack(nb.position_ids),
            cu_seqlens=torch.from_dlpack(nb.cu_seqlens),
            max_seqlen=nb.max_seqlen,
            batch_index=nb.batch_index,
            doc_ids=nb.doc_ids,
            doc_token_counts=nb.doc_token_counts,
            real_tokens=nb.real_tokens,
            pad_tokens=nb.pad_tokens,
            packing_density=nb.packing_density,
            batch_blake3=nb.batch_blake3,
            cursor_bytes=bytes(nb.cursor_bytes),
            input_ids_ptr=ptr,
        )


def _tensor_to_spec(name: str, tensor: torch.Tensor):
    t = tensor.detach().contiguous()
    if t.dtype not in _DTYPE_TO_STR:
        t = t.to(torch.float32)
    dtype_str = _DTYPE_TO_STR[t.dtype]
    shape = list(t.shape)
    byte_len = t.numel() * t.element_size()
    if t.is_cuda:
        return (name, shape, dtype_str, True, t.device.index or 0, t.data_ptr(), byte_len, None)
    raw = bytes(t.reshape(-1).view(torch.uint8).numpy().tobytes())
    return (name, shape, dtype_str, False, -1, 0, byte_len, raw)


def _bytes_to_tensor(raw_bytes: bytes, shape: list[int], dtype_str: str, device: str) -> torch.Tensor:
    dtype = _STR_TO_DTYPE[dtype_str]
    buf = torch.frombuffer(bytearray(raw_bytes), dtype=torch.uint8)
    t = buf.view(dtype).reshape(shape).clone()
    return t.to(device)


def _capture_rng_blob() -> bytes:
    state: dict[str, Any] = {"cpu": torch.get_rng_state()}
    if torch.cuda.is_available():
        state["cuda"] = torch.cuda.get_rng_state_all()
    bio = io.BytesIO()
    torch.save(state, bio)
    return bio.getvalue()


def _restore_rng_blob(blob: bytes) -> None:
    bio = io.BytesIO(blob)
    state = torch.load(bio, map_location="cpu", weights_only=True)
    if "cpu" in state:
        torch.set_rng_state(state["cpu"])
    if "cuda" in state and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(state["cuda"])


class Checkpointer:
    """Sub-second async ordered-float delta checkpointer for PyTorch models & optimizers."""

    def __init__(
        self,
        root_dir: str,
        run_id: str,
        *,
        branch: str = "main",
        base_interval: int = 5,
        zstd_level: int = 3,
        pinned_tile_mb: int = 128,
    ) -> None:
        self.root_dir = root_dir
        self.run_id = run_id
        self.branch = branch
        self._native = _NativeCheckpointer(
            root_dir=root_dir,
            run_id=run_id,
            branch=branch,
            base_interval=base_interval,
            zstd_level=zstd_level,
            pinned_tile_mb=pinned_tile_mb,
        )
        self._preempt_requested = False
        atexit.register(self._safe_atexit_flush)

    def _safe_atexit_flush(self) -> None:
        try:
            self._native.flush()
        except Exception:
            pass

    def install_preemption_handler(self) -> None:
        """Installs a SIGTERM/SIGINT handler setting `preemption_requested` for clean emergency flush."""

        def _handler(_signum, _frame):
            self._preempt_requested = True

        signal.signal(signal.SIGTERM, _handler)
        signal.signal(signal.SIGINT, _handler)

    @property
    def preemption_requested(self) -> bool:
        return self._preempt_requested

    def save_async(
        self,
        step: int,
        model: torch.nn.Module,
        optimizer: Optional[torch.optim.Optimizer] = None,
        *,
        cursor_bytes: Optional[bytes] = None,
        metadata: Optional[dict[str, Any]] = None,
        save_rng: bool = True,
        force_base: bool = False,
    ) -> float:
        """Captures GPU weights + optimizer state into pinned RAM and returns GPU stall time in ms."""
        if torch.cuda.is_available():
            # Ensure PyTorch compute stream has finished updating weights before async D2H reads them
            torch.cuda.current_stream().synchronize()

        specs = []
        meta = dict(metadata or {})
        for name, tensor in model.state_dict().items():
            specs.append(_tensor_to_spec(f"model::{name}", tensor))

        if optimizer is not None:
            opt_sd = optimizer.state_dict()
            opt_meta: dict[str, Any] = {
                "param_groups": opt_sd["param_groups"],
                "state_scalars": {},
                "tensor_on_cpu": {},
            }
            for pid, pstate in opt_sd["state"].items():
                pid_s = str(pid)
                opt_meta["state_scalars"][pid_s] = {}
                opt_meta["tensor_on_cpu"][pid_s] = {}
                for k, v in pstate.items():
                    if isinstance(v, torch.Tensor):
                        specs.append(_tensor_to_spec(f"opt::{pid_s}::{k}", v))
                        opt_meta["tensor_on_cpu"][pid_s][k] = not v.is_cuda
                    else:
                        opt_meta["state_scalars"][pid_s][k] = v
            meta["__optimizer__"] = opt_meta

        rng_blob = _capture_rng_blob() if save_rng else None
        stall_us = self._native.save_async(
            step=step,
            tensor_specs=specs,
            cursor_bytes=cursor_bytes,
            rng_blob=rng_blob,
            metadata_json=json.dumps(meta),
            force_base=force_base,
        )
        return stall_us / 1000.0

    def flush(self) -> Optional[dict[str, Any]]:
        return self._native.flush()

    def list_steps(self, branch: Optional[str] = None) -> list[int]:
        return list(self._native.list_steps(branch=branch))

    def inspect_step(self, step: int, branch: Optional[str] = None) -> dict[str, Any]:
        return dict(self._native.inspect_step(step=step, branch=branch))

    def restore(
        self,
        step: int,
        model: torch.nn.Module,
        optimizer: Optional[torch.optim.Optimizer] = None,
        *,
        branch: Optional[str] = None,
        device: str = "cuda:0",
        restore_rng: bool = False,
    ) -> dict[str, Any]:
        """Restores exact bit-identical weights (verified via BLAKE3) into `model` and optional `optimizer`."""
        raw = self._native.restore_raw(step=step, branch=branch)
        model_sd: dict[str, torch.Tensor] = {}
        opt_tensors: dict[str, dict[str, torch.Tensor]] = {}

        meta = json.loads(raw["manifest"]["metadata_json"] or "{}")
        opt_cpu_flags = meta.get("__optimizer__", {}).get("tensor_on_cpu", {})
        for td in raw["tensors"]:
            name = td["name"]
            if name.startswith("model::"):
                key = name[len("model::") :]
                model_sd[key] = _bytes_to_tensor(td["bytes"], td["shape"], td["dtype"], device)
            elif name.startswith("opt::"):
                _, pid_s, k = name.split("::", 2)
                target_dev = "cpu" if opt_cpu_flags.get(pid_s, {}).get(k, False) else device
                opt_tensors.setdefault(pid_s, {})[k] = _bytes_to_tensor(
                    td["bytes"], td["shape"], td["dtype"], target_dev
                )

        model.load_state_dict(model_sd, strict=True)

        if optimizer is not None and "__optimizer__" in meta:
            opt_meta = meta["__optimizer__"]
            rebuilt_state: dict[int, dict[str, Any]] = {}
            all_pids = set(opt_meta.get("state_scalars", {}).keys()) | set(opt_tensors.keys())
            for pid_s in all_pids:
                entry: dict[str, Any] = dict(opt_meta.get("state_scalars", {}).get(pid_s, {}))
                entry.update(opt_tensors.get(pid_s, {}))
                rebuilt_state[int(pid_s)] = entry
            optimizer.load_state_dict(
                {"state": rebuilt_state, "param_groups": opt_meta["param_groups"]}
            )

        if restore_rng and raw["rng_blob"] is not None:
            _restore_rng_blob(bytes(raw["rng_blob"]))

        return {
            "manifest": raw["manifest"],
            "cursor_bytes": bytes(raw["cursor_bytes"]) if raw["cursor_bytes"] is not None else None,
            "metadata": {k: v for k, v in meta.items() if k != "__optimizer__"},
        }


class RunTracker:
    """BLAKE3-chained per-microbatch lineage WAL + online MAD loss/grad-norm spike watchdog."""

    def __init__(
        self,
        ckpt_root: str,
        run_id: str,
        *,
        branch: str = "main",
        view_hash: Optional[str] = None,
        spike_sigma: float = 4.5,
        warmup: int = 8,
        window: int = 64,
    ) -> None:
        self._native = _NativeRunTracker(
            ckpt_root=ckpt_root,
            run_id=run_id,
            branch=branch,
            view_hash_hex=view_hash,
            spike_sigma=spike_sigma,
            warmup=warmup,
            window=window,
        )

    def log(
        self,
        step: int,
        batch: TorchBatch,
        *,
        loss: float,
        grad_norm: float,
        lr: float = 0.0,
        tok_per_sec: float = 0.0,
        ckpt_step: Optional[int] = None,
        micro_batch: int = 0,
    ) -> Optional[dict[str, Any]]:
        return self._native.log_step(
            step=step,
            doc_ids=batch.doc_ids,
            doc_token_counts=batch.doc_token_counts,
            batch_blake3_hex=batch.batch_blake3,
            loss=float(loss),
            grad_norm=float(grad_norm),
            lr=float(lr),
            tok_per_sec=float(tok_per_sec),
            ckpt_step=ckpt_step,
            micro_batch=micro_batch,
        )

    def sync(self) -> None:
        self._native.sync()


def replay_blame(
    bundle_path: str,
    model_builder: Callable[[], torch.nn.Module],
    *,
    loss_fn: Optional[Callable[[torch.nn.Module, torch.Tensor, torch.Tensor], torch.Tensor]] = None,
    device: str = "cuda:0",
    ckpt_root_override: Optional[str] = None,
) -> dict[str, Any]:
    """Replays each individual document in a `spike.epbundle` against the pre-spike checkpoint
    on `device` (e.g., local RTX 4060) and ranks documents by per-doc gradient L2 norm & loss."""
    bundle = load_blame_bundle(bundle_path)
    effective_ckpt_root = ckpt_root_override or bundle["ckpt_root"]
    model = model_builder().to(device)
    ckptr = Checkpointer(
        effective_ckpt_root,
        bundle["run_id"],
        branch=bundle["pre_ckpt_branch"],
    )
    ckptr.restore(bundle["pre_ckpt_step"], model, device=device)
    model.train()

    if loss_fn is None:
        ce = torch.nn.CrossEntropyLoss(ignore_index=-100)

        def _default_loss(m, x, y):
            logits = m(x)
            return ce(logits.reshape(-1, logits.size(-1)), y.reshape(-1))

        loss_fn = _default_loss

    ranked = []
    for doc in bundle["docs"]:
        toks = doc["tokens"]
        if len(toks) < 2:
            continue
        x = torch.tensor(toks[:-1], dtype=torch.long, device=device).unsqueeze(0)
        y = torch.tensor(toks[1:], dtype=torch.long, device=device).unsqueeze(0)

        model.zero_grad(set_to_none=True)
        loss = loss_fn(model, x, y)
        loss_val = float(loss.detach().item())
        if math.isfinite(loss_val):
            loss.backward()
            sq_sum = 0.0
            for p in model.parameters():
                if p.grad is not None:
                    g = float(p.grad.detach().float().norm(2).item())
                    sq_sum += g * g
            gnorm = math.sqrt(sq_sum)
        else:
            gnorm = float("inf")

        ranked.append(
            {
                "doc_id": int(doc["doc_id"]),
                "loss": loss_val,
                "grad_norm": gnorm,
                "num_tokens": len(toks),
                "domain_id": doc["domain_id"],
                "quality_score": doc["quality_score"],
            }
        )

    def _sort_key(item: dict[str, Any]):
        g = item["grad_norm"]
        l = item["loss"]
        return (
            0 if (math.isnan(g) or math.isinf(g) or math.isnan(l) or math.isinf(l)) else 1,
            -(g if math.isfinite(g) else 1e30),
            -(l if math.isfinite(l) else 1e30),
        )

    ranked.sort(key=_sort_key)
    top_doc = ranked[0]["doc_id"] if ranked else None
    cmd = (
        f"epochfork branch --ckpt-root {bundle['ckpt_root']} --run {bundle['run_id']} "
        f"--from-branch {bundle['pre_ckpt_branch']} --from-step {bundle['pre_ckpt_step']} "
        f"--new-branch clean_fix --view {bundle['view_name']} --drop-docs {top_doc}"
        if top_doc is not None
        else ""
    )
    return {
        "run_id": bundle["run_id"],
        "target_step": bundle["target_step"],
        "pre_ckpt_step": bundle["pre_ckpt_step"],
        "logged_loss": bundle["logged_loss"],
        "logged_grad_norm": bundle["logged_grad_norm"],
        "ranked_docs": ranked,
        "top_culprit_doc_id": top_doc,
        "suggested_branch_cmd": cmd,
    }


def bisect_run(
    ckpt_root: str,
    run_id: str,
    branch: str,
    good_step: int,
    bad_step: int,
    eval_fn: Callable[[int, torch.nn.Module], bool],
    model_builder: Callable[[], torch.nn.Module],
    *,
    device: str = "cuda:0",
) -> dict[str, Any]:
    """Git-style binary search across committed delta checkpoints using O(1) restore."""
    ckptr = Checkpointer(ckpt_root, run_id, branch=branch)
    steps = [s for s in ckptr.list_steps(branch) if good_step <= s <= bad_step]
    if len(steps) < 2:
        raise ValueError(f"need >= 2 committed checkpoints in [{good_step}, {bad_step}], found {steps}")

    model = model_builder().to(device)
    lo, hi = 0, len(steps) - 1
    tested: list[tuple[int, str]] = []

    while hi - lo > 1:
        mid = lo + (hi - lo) // 2
        step = steps[mid]
        ckptr.restore(step, model, device=device)
        model.eval()
        ok = bool(eval_fn(step, model))
        if ok:
            tested.append((step, "good"))
            lo = mid
        else:
            tested.append((step, "bad"))
            hi = mid

    last_good = steps[lo]
    first_bad = steps[hi]
    suspects = wal_suspect_docs(ckpt_root, run_id, branch, last_good, first_bad)
    return {
        "last_good_step": last_good,
        "first_bad_step": first_bad,
        "tested_steps": tested,
        "suspect_doc_ids": suspects,
    }


class HubServer:
    """TLS 1.3 multiplexed dataset + resumable delta-checkpoint Hub server."""

    def __init__(self, bind_addr: str, store_root: str, ckpt_root: str, auth_token: str) -> None:
        self._native = _NativeHubServer(bind_addr, store_root, ckpt_root, auth_token)

    @property
    def addr(self) -> str:
        return self._native.addr

    @property
    def cert_fingerprint(self) -> str:
        return self._native.cert_fingerprint

    def shutdown(self) -> None:
        self._native.shutdown()

    def __enter__(self) -> "HubServer":
        return self

    def __exit__(self, *_exc) -> None:
        self.shutdown()


class HubClient:
    """Authenticated TLS 1.3 client for view streaming and resumable delta-checkpoint sync."""

    def __init__(self, addr: str, cert_fingerprint: str, auth_token: str) -> None:
        self._native = _NativeHubClient(addr, cert_fingerprint, auth_token)

    def reconnect(self) -> None:
        self._native.reconnect()

    def sync_view(self, view_name: str, cache_root: str, *, max_cache_mb: int = 4096) -> dict[str, Any]:
        return dict(self._native.sync_view(view_name, cache_root, max_cache_mb))

    def push_checkpoint_step(
        self, ckpt_root: str, run_id: str, branch: str, step: int
    ) -> dict[str, Any]:
        return dict(self._native.push_checkpoint_step(ckpt_root, run_id, branch, step))

    def pull_checkpoint_step(
        self, local_ckpt_root: str, run_id: str, branch: str, step: int
    ) -> None:
        self._native.pull_checkpoint_step(local_ckpt_root, run_id, branch, step)


class GpuKernels:
    """Multi-SM CUDA fatbin kernel dispatcher running on PyTorch's active CUDA Primary Context."""

    def __init__(self, fatbin_path: str, *, device_ordinal: int = 0) -> None:
        if torch.cuda.is_available():
            torch.cuda.init()
            _ = torch.empty(1, device=f"cuda:{device_ordinal}")
        self.device = torch.device(f"cuda:{device_ordinal}")
        self._native = _NativeGpuKernels(fatbin_path, device_ordinal)

    def unpack_u16_to_i64(self, src_u16: torch.Tensor) -> torch.Tensor:
        src = src_u16.contiguous()
        assert src.is_cuda and src.dtype == torch.uint16
        out = torch.empty(src.shape, dtype=torch.int64, device=src.device)
        torch.cuda.current_stream(src.device).synchronize()
        self._native.unpack_u16_to_i64(src.data_ptr(), out.data_ptr(), src.numel())
        return out

    def build_varlen_positions(
        self, cu_seqlens: torch.Tensor, total_tokens: int
    ) -> tuple[torch.Tensor, torch.Tensor]:
        cu = cu_seqlens.contiguous()
        assert cu.is_cuda and cu.dtype == torch.int32 and cu.ndim == 1 and cu.numel() >= 2
        n_docs = cu.numel() - 1
        pos_ids = torch.empty((total_tokens,), dtype=torch.int64, device=cu.device)
        doc_slots = torch.empty((total_tokens,), dtype=torch.int32, device=cu.device)
        torch.cuda.current_stream(cu.device).synchronize()
        self._native.build_varlen_positions(
            cu.data_ptr(), n_docs, pos_ids.data_ptr(), doc_slots.data_ptr(), total_tokens
        )
        return pos_ids, doc_slots

    def tensor_checksum(self, tensor: torch.Tensor) -> int:
        t = tensor.detach().contiguous()
        assert t.is_cuda
        nbytes = t.numel() * t.element_size()
        assert nbytes % 4 == 0, "tensor byte length must be a multiple of 4 for u32 GPU checksum"
        torch.cuda.current_stream(t.device).synchronize()
        return int(self._native.tensor_checksum_u32(t.data_ptr(), nbytes // 4))

    def delta_encode_bf16(
        self, cur: torch.Tensor, base: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        c = cur.detach().contiguous()
        b = base.detach().contiguous()
        assert c.is_cuda and b.is_cuda and c.dtype == torch.bfloat16 and b.dtype == torch.bfloat16
        assert c.numel() == b.numel()
        hi = torch.empty((c.numel(),), dtype=torch.uint8, device=c.device)
        lo = torch.empty((c.numel(),), dtype=torch.uint8, device=c.device)
        torch.cuda.current_stream(c.device).synchronize()
        self._native.delta_encode_bf16_gpu(c.data_ptr(), b.data_ptr(), hi.data_ptr(), lo.data_ptr(), c.numel())
        return hi, lo

    def delta_decode_bf16(
        self, hi: torch.Tensor, lo: torch.Tensor, base: torch.Tensor
    ) -> torch.Tensor:
        h = hi.detach().contiguous()
        l = lo.detach().contiguous()
        b = base.detach().contiguous()
        assert h.is_cuda and l.is_cuda and b.is_cuda and b.dtype == torch.bfloat16
        out = torch.empty_like(b)
        torch.cuda.current_stream(b.device).synchronize()
        self._native.delta_decode_bf16_gpu(h.data_ptr(), l.data_ptr(), b.data_ptr(), out.data_ptr(), b.numel())
        return out
