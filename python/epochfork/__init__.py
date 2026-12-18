"""EpochFork — x86-64 + CUDA Git-style time-travel, deterministic elastic data engine
and async ordered-float delta checkpointer for PyTorch."""

from __future__ import annotations

import atexit
import base64
import io
import json
import math
import os
import re
import shlex
import signal
import sys
import threading
import weakref
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Iterator, Optional

torch: Any = None

_NATIVE_EXPORTS = (
    "DatasetStore",
    "DlpackBuffer",
    "hw_info",
    "list_committed_steps_readonly",
    "branch_run",
    "crc32c",
    "delta_encode_bf16",
    "delta_decode_bf16",
    "delta_encode_fp32",
    "delta_decode_fp32",
    "export_blame_bundle",
    "load_blame_bundle",
    "load_branch_spec",
    "wal_suspect_docs",
    "restore_checkpoint_readonly",
    # Waves 1–9 native v2 bindings
    "CasBlobStore",
    "CurriculumMixer",
    "PolicyReplayBuffer",
    "MultiSignalWatchdog",
    "encode_delta_v2",
    "decode_delta_v2",
    "quantize_fp32_8bit",
    "dequantize_fp32_8bit",
    "write_safetensors",
    "read_safetensors",
    "read_gguf_metadata",
    "execute_reshard_bytes",
    "detect_rank_divergence",
    "triage_sdc",
    "plan_surgical_unlearn",
    "execute_surgical_unlearn",
    "register_rust_failpoint",
    "clear_rust_failpoint",
    "clear_all_rust_failpoints",
    "list_rust_failpoints",
    "dump_rust_diagnostics_json",
)
_NATIVE_IMPORT_ERROR: Optional[ModuleNotFoundError] = None
try:
    from epochfork._native import (
        Batch as _NativeBatch,
        DatasetStore,
        DlpackBuffer,
        NativeCasBlobStore as CasBlobStore,
        NativeCheckpointer as _NativeCheckpointer,
        NativeCurriculumMixer as CurriculumMixer,
        NativeDataLoader as _NativeDataLoader,
        NativeGpuKernels as _NativeGpuKernels,
        NativeGpuKernelsV2 as _NativeGpuKernelsV2,
        NativeHubClient as _NativeHubClient,
        NativeHubServer as _NativeHubServer,
        NativeMultiSignalWatchdog as MultiSignalWatchdog,
        NativePolicyReplayBuffer as PolicyReplayBuffer,
        RunTracker as _NativeRunTracker,
        hw_info,
        list_committed_steps_readonly,
        py_branch_run as branch_run,
        py_clear_all_failpoints as clear_all_rust_failpoints,
        py_clear_failpoint as clear_rust_failpoint,
        py_crc32c as crc32c,
        py_decode_delta_v2 as decode_delta_v2,
        py_delta_decode_bf16 as delta_decode_bf16,
        py_delta_decode_fp32 as delta_decode_fp32,
        py_delta_encode_bf16 as delta_encode_bf16,
        py_delta_encode_fp32 as delta_encode_fp32,
        py_dequantize_fp32_8bit as dequantize_fp32_8bit,
        py_detect_rank_divergence as detect_rank_divergence,
        py_dump_rust_diagnostics_json as dump_rust_diagnostics_json,
        py_encode_delta_v2 as encode_delta_v2,
        py_execute_reshard_bytes as execute_reshard_bytes,
        py_execute_surgical_unlearn as execute_surgical_unlearn,
        py_export_blame_bundle as export_blame_bundle,
        py_list_failpoints as list_rust_failpoints,
        py_load_blame_bundle as load_blame_bundle,
        py_load_branch_spec as load_branch_spec,
        py_plan_surgical_unlearn as plan_surgical_unlearn,
        py_quantize_fp32_8bit as quantize_fp32_8bit,
        py_read_gguf_metadata as read_gguf_metadata,
        py_read_safetensors as read_safetensors,
        py_register_failpoint as register_rust_failpoint,
        py_triage_sdc as triage_sdc,
        py_wal_suspect_docs as wal_suspect_docs,
        py_write_safetensors as write_safetensors,
        restore_checkpoint_readonly,
    )

    _NATIVE_AVAILABLE = True
except ModuleNotFoundError as _exc:
    if _exc.name not in ("epochfork._native", "_native"):
        raise
    _NATIVE_AVAILABLE = False
    _NATIVE_IMPORT_ERROR = _exc


def __getattr__(name: str) -> Any:
    if not _NATIVE_AVAILABLE and name in _NATIVE_EXPORTS:
        raise ImportError(
            f"epochfork.{name} requires the compiled native extension `epochfork._native` "
            "(build it with `maturin develop --release -m crates/epochfork-py/Cargo.toml`)."
        ) from _NATIVE_IMPORT_ERROR
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

from epochfork import adapters, debug
from epochfork.debug import (
    DifferentialOracle,
    configure_debug,
    dump_python_diagnostics,
    failpoint,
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
    "wal_suspect_docs",
    "restore_checkpoint_readonly",
    "list_committed_steps_readonly",
    "replay_blame",
    "bisect_run",
    "HubServer",
    "HubClient",
    "GpuKernels",
    "GpuKernelsV2",
    "CasBlobStore",
    "CurriculumMixer",
    "PolicyReplayBuffer",
    "MultiSignalWatchdog",
    "encode_delta_v2",
    "decode_delta_v2",
    "quantize_fp32_8bit",
    "dequantize_fp32_8bit",
    "write_safetensors",
    "read_safetensors",
    "read_gguf_metadata",
    "execute_reshard_bytes",
    "detect_rank_divergence",
    "triage_sdc",
    "plan_surgical_unlearn",
    "execute_surgical_unlearn",
    "register_rust_failpoint",
    "clear_rust_failpoint",
    "clear_all_rust_failpoints",
    "list_rust_failpoints",
    "dump_rust_diagnostics_json",
    "debug",
    "adapters",
    "configure_debug",
    "failpoint",
    "DifferentialOracle",
    "dump_python_diagnostics",
]

_DTYPE_TO_STR: Optional[dict[Any, str]] = None
_STR_TO_DTYPE: Optional[dict[str, Any]] = None
_WIN_SAFE_ARG_RE = re.compile(r"^[A-Za-z0-9_./:@\\=-]+$")


def _require_torch():
    """Returns the imported `torch` module or raises an actionable ImportError."""
    global torch
    if torch is None:
        try:
            import torch as _torch

            torch = _torch
        except ImportError as exc:
            raise ImportError(
                "PyTorch is required for this EpochFork API. "
                "Install it with `pip install 'epochfork[torch]'` or `pip install torch>=2.2`."
            ) from exc
    return torch


def _get_dtype_maps() -> tuple[dict[Any, str], dict[str, Any]]:
    global _DTYPE_TO_STR, _STR_TO_DTYPE
    if _DTYPE_TO_STR is None or _STR_TO_DTYPE is None:
        torch_mod = _require_torch()
        _DTYPE_TO_STR = {
            torch_mod.bfloat16: "bf16",
            torch_mod.float32: "fp32",
            torch_mod.float16: "fp16",
            torch_mod.int64: "i64",
            torch_mod.int32: "i32",
            torch_mod.uint8: "u8",
        }
        _STR_TO_DTYPE = {v: k for k, v in _DTYPE_TO_STR.items()}
    return _DTYPE_TO_STR, _STR_TO_DTYPE


def _quote_cli_arg(arg: str) -> str:
    if "\x00" in arg or "\r" in arg or "\n" in arg:
        raise ValueError("CLI argument must not contain NUL or newline characters")
    if os.name != "nt":
        return shlex.quote(arg)
    if arg and _WIN_SAFE_ARG_RE.match(arg):
        return arg
    # Windows MS CRT / CreateProcess double-quote escaping, also quoting shell metacharacters.
    # Escape `%` as `%%` when present so cmd.exe does not expand environment variables.
    safe_arg = arg.replace("%", "%%")
    out = ['"']
    bs_count = 0
    for ch in safe_arg:
        if ch == "\\":
            bs_count += 1
        elif ch == '"':
            out.append("\\" * (bs_count * 2 + 1))
            out.append('"')
            bs_count = 0
        else:
            if bs_count:
                out.append("\\" * bs_count)
                bs_count = 0
            out.append(ch)
    if bs_count:
        out.append("\\" * (bs_count * 2))
    out.append('"')
    return "".join(out)


def _resolve_device(device: Any) -> str:
    """Normalizes and strictly validates a target device string (`cpu`, `cuda`, `cuda:<int>`)."""
    torch_mod = _require_torch()
    if isinstance(device, torch_mod.device):
        dev_str = str(device)
    elif isinstance(device, str):
        dev_str = device.strip()
    else:
        raise ValueError(f"unsupported device {device!r} (expected 'cpu', 'cuda', or 'cuda:<idx>')")

    if dev_str == "cpu":
        return "cpu"
    if dev_str == "cuda":
        if not torch_mod.cuda.is_available():
            raise RuntimeError("CUDA device requested, but torch.cuda.is_available() is False")
        return f"cuda:{torch_mod.cuda.current_device()}"
    if dev_str.startswith("cuda:"):
        idx_s = dev_str[len("cuda:") :]
        if not idx_s.isdigit():
            raise ValueError(f"invalid cuda device '{dev_str}' (expected non-negative integer index)")
        return f"cuda:{int(idx_s)}"
    raise ValueError(
        f"unsupported device '{dev_str}' (expected 'cpu', 'cuda', or 'cuda:<idx>')"
    )


def _format_shell_cmd(args: list[str]) -> str:
    return " ".join(_quote_cli_arg(a) for a in args)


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
    real_max_seqlen: int = 0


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
        end_of_epoch: Optional[str] = None,
        shift_labels: bool = True,
    ) -> None:
        torch_mod = _require_torch()
        resolved_device = _resolve_device(device)
        if resolved_device.startswith("cuda:") and torch_mod.cuda.is_available():
            idx = int(resolved_device.split(":")[1])
            torch_mod.cuda.init()
            _ = torch_mod.empty(1, device=f"cuda:{idx}")

        self._native = _NativeDataLoader(
            store_root=store_root,
            view_name=view_name,
            seq_len=seq_len,
            batch_size=batch_size,
            device=resolved_device,
            pad_token_id=pad_token_id,
            pack_window_docs=pack_window_docs,
            prefetch_batches=prefetch_batches,
            rank=rank,
            world_size=world_size,
            seed=seed,
            max_epochs=max_epochs,
            cursor_bytes=cursor_bytes,
            end_of_epoch=end_of_epoch,
            shift_labels=shift_labels,
        )

    def cursor_bytes(self) -> bytes:
        return bytes(self._native.cursor_bytes())

    def __iter__(self) -> Iterator[TorchBatch]:
        return self

    def __next__(self) -> TorchBatch:
        torch_mod = _require_torch()
        nb: Optional[_NativeBatch] = self._native.next_batch()
        if nb is None:
            raise StopIteration
        raw_in = nb.input_ids
        ptr = raw_in.data_ptr
        return TorchBatch(
            input_ids=torch_mod.from_dlpack(raw_in),
            labels=torch_mod.from_dlpack(nb.labels),
            position_ids=torch_mod.from_dlpack(nb.position_ids),
            cu_seqlens=torch_mod.from_dlpack(nb.cu_seqlens),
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
            real_max_seqlen=nb.real_max_seqlen,
        )


def _tensor_to_spec(
    name: str,
    tensor: torch.Tensor,
    raw_dtypes: Optional[dict[str, dict[str, Any]]] = None,
) -> tuple[tuple[Any, ...], torch.Tensor]:
    """Converts a PyTorch tensor to a native tensor spec tuple alongside a keepalive tensor."""
    torch_mod = _require_torch()
    dtype_to_str, _ = _get_dtype_maps()
    t = tensor.detach().contiguous()
    byte_len = t.numel() * t.element_size()

    if t.dtype in dtype_to_str:
        dtype_str = dtype_to_str[t.dtype]
        shape = list(t.shape)
    else:
        dtype_str = "u8"
        shape = [byte_len]
        if raw_dtypes is not None:
            raw_dtypes[name] = {
                "dtype": str(t.dtype).removeprefix("torch."),
                "shape": list(t.shape),
            }

    if t.is_cuda:
        spec = (name, shape, dtype_str, True, t.device.index or 0, t.data_ptr(), byte_len, None)
        return spec, t

    if byte_len == 0:
        raw = b""
    else:
        u8_view = (
            torch_mod.view_as_real(t).reshape(-1).view(torch_mod.uint8)
            if t.is_complex()
            else t.reshape(-1).view(torch_mod.uint8)
        )
        raw = bytes(u8_view.numpy().tobytes())
    spec = (name, shape, dtype_str, False, -1, 0, byte_len, raw)
    return spec, t


def _bytes_to_tensor(
    raw_bytes: bytes,
    shape: list[int],
    dtype_str: str,
    device: str,
    *,
    raw_dtype_info: Optional[dict[str, Any]] = None,
) -> torch.Tensor:
    torch_mod = _require_torch()
    _, str_to_dtype = _get_dtype_maps()

    if raw_dtype_info is not None:
        dtype_name = raw_dtype_info["dtype"]
        orig_dtype = getattr(torch_mod, dtype_name, None)
        if not isinstance(orig_dtype, torch_mod.dtype):
            raise ValueError(f"unsupported torch dtype '{dtype_name}' in checkpoint metadata")
        target_dtype = orig_dtype
        target_shape = list(raw_dtype_info["shape"])
    else:
        target_dtype = str_to_dtype[dtype_str]
        target_shape = shape

    if len(raw_bytes) == 0:
        return torch_mod.empty(target_shape, dtype=target_dtype, device=device)

    buf = torch_mod.frombuffer(bytearray(raw_bytes), dtype=torch_mod.uint8)
    t = buf.view(target_dtype).reshape(target_shape).clone()
    return t.to(device)


def _capture_rng_blob() -> bytes:
    torch_mod = _require_torch()
    state: dict[str, Any] = {"cpu": torch_mod.get_rng_state()}
    if torch_mod.cuda.is_available():
        state["cuda"] = torch_mod.cuda.get_rng_state_all()
    bio = io.BytesIO()
    torch_mod.save(state, bio)
    return bio.getvalue()


def _restore_rng_blob(blob: bytes) -> None:
    torch_mod = _require_torch()
    bio = io.BytesIO(blob)
    state = torch_mod.load(bio, map_location="cpu", weights_only=True)
    if "cpu" in state:
        torch_mod.set_rng_state(state["cpu"])
    if "cuda" in state and torch_mod.cuda.is_available():
        cuda_states = state["cuda"]
        n = min(len(cuda_states), torch_mod.cuda.device_count())
        for i in range(n):
            torch_mod.cuda.set_rng_state(cuda_states[i], device=i)


def _encode_meta_value(value: Any) -> Any:
    """Recursively encodes Python/PyTorch metadata values (tuples, 0-D tensors, BytesIO, bytes,
    non-finite floats) into lossless JSON-safe structures."""
    torch_mod = _require_torch()
    if value is None or isinstance(value, (bool, int, str)):
        return value
    if isinstance(value, float):
        if math.isfinite(value):
            return value
        return {"__epfk_type__": "float", "repr": repr(value)}
    if isinstance(value, io.BytesIO):
        return {
            "__epfk_type__": "bytesio",
            "b64": base64.b64encode(value.getvalue()).decode("ascii"),
        }
    if isinstance(value, (bytes, bytearray)):
        return {
            "__epfk_type__": "bytes",
            "b64": base64.b64encode(bytes(value)).decode("ascii"),
        }
    if isinstance(value, torch_mod.Tensor):
        t = value.detach().cpu().contiguous()
        byte_len = t.numel() * t.element_size()
        if byte_len == 0:
            raw = b""
        else:
            u8_view = (
                torch_mod.view_as_real(t).reshape(-1).view(torch_mod.uint8)
                if t.is_complex()
                else t.reshape(-1).view(torch_mod.uint8)
            )
            raw = bytes(u8_view.numpy().tobytes())
        return {
            "__epfk_type__": "tensor",
            "dtype": str(t.dtype).removeprefix("torch."),
            "shape": list(t.shape),
            "device": str(value.device),
            "b64": base64.b64encode(raw).decode("ascii"),
        }
    if isinstance(value, tuple):
        return {
            "__epfk_type__": "tuple",
            "items": [_encode_meta_value(v) for v in value],
        }
    if isinstance(value, list):
        return [_encode_meta_value(v) for v in value]
    if isinstance(value, dict):
        if "__epfk_type__" in value or any(not isinstance(k, str) for k in value):
            return {
                "__epfk_type__": "dict",
                "entries": [[_encode_meta_value(k), _encode_meta_value(v)] for k, v in value.items()],
            }
        return {k: _encode_meta_value(v) for k, v in value.items()}
    raise TypeError(
        f"unsupported non-tensor checkpoint metadata/extra_state value of type {type(value).__name__}"
    )


def _decode_meta_value(value: Any, *, default_device: str, map_location: Optional[str] = None) -> Any:
    """Reconstructs typed values previously serialized by `_encode_meta_value`."""
    torch_mod = _require_torch()
    if isinstance(value, list):
        return [
            _decode_meta_value(v, default_device=default_device, map_location=map_location)
            for v in value
        ]
    if isinstance(value, dict):
        tag = value.get("__epfk_type__")
        if tag == "tuple":
            return tuple(
                _decode_meta_value(v, default_device=default_device, map_location=map_location)
                for v in value["items"]
            )
        if tag == "float":
            return float(value["repr"])
        if tag == "bytesio":
            return io.BytesIO(base64.b64decode(value["b64"]))
        if tag == "bytes":
            return base64.b64decode(value["b64"])
        if tag == "none":
            return None
        if tag == "dict":
            return {
                _decode_meta_value(k, default_device=default_device, map_location=map_location): _decode_meta_value(
                    v, default_device=default_device, map_location=map_location
                )
                for k, v in value["entries"]
            }
        if tag == "tensor":
            raw = base64.b64decode(value["b64"])
            saved_dev = value.get("device", default_device)
            if map_location is not None:
                target_dev = map_location
            elif saved_dev == "cpu":
                target_dev = "cpu"
            else:
                target_dev = default_device
            return _bytes_to_tensor(
                raw,
                list(value["shape"]),
                "u8",
                target_dev,
                raw_dtype_info={"dtype": value["dtype"], "shape": list(value["shape"])},
            )
        return {
            k: _decode_meta_value(v, default_device=default_device, map_location=map_location)
            for k, v in value.items()
        }
    return value


def _apply_restored_raw(
    raw: dict[str, Any],
    model: torch.nn.Module,
    optimizer: Optional[torch.optim.Optimizer] = None,
    *,
    device: str = "cuda:0",
    map_location: Optional[str] = None,
    restore_rng: bool = False,
) -> dict[str, Any]:
    _require_torch()
    resolved_device = _resolve_device(map_location if map_location is not None else device)
    resolved_map_loc = _resolve_device(map_location) if map_location is not None else None
    model_sd: dict[str, Any] = {}
    opt_tensors: dict[str, dict[str, torch.Tensor]] = {}

    meta = json.loads(raw["manifest"]["metadata_json"] or "{}")
    raw_dtypes = meta.get("__raw_dtypes__", {})
    opt_cpu_flags = meta.get("__optimizer__", {}).get("tensor_on_cpu", {})
    tensor_devices = meta.get("__tensor_devices__", {})
    for td in raw["tensors"]:
        name = td["name"]
        raw_info = raw_dtypes.get(name)
        if name.startswith("model::"):
            key = name[len("model::") :]
            saved_dev = tensor_devices.get(name)
            if resolved_map_loc is not None:
                target_dev = resolved_map_loc
            elif saved_dev == "cpu" and device == "cpu":
                target_dev = "cpu"
            else:
                target_dev = resolved_device
            model_sd[key] = _bytes_to_tensor(
                td["bytes"], td["shape"], td["dtype"], target_dev, raw_dtype_info=raw_info
            )
        elif name.startswith("opt::"):
            _, pid_s, k = name.split("::", 2)
            if resolved_map_loc is not None:
                target_dev = resolved_map_loc
            elif opt_cpu_flags.get(pid_s, {}).get(k, False):
                target_dev = "cpu"
            else:
                target_dev = resolved_device
            opt_tensors.setdefault(pid_s, {})[k] = _bytes_to_tensor(
                td["bytes"], td["shape"], td["dtype"], target_dev, raw_dtype_info=raw_info
            )

    for extra_key, encoded_extra in meta.get("__model_extra_state__", {}).items():
        model_sd[extra_key] = _decode_meta_value(
            encoded_extra, default_device=resolved_device, map_location=resolved_map_loc
        )

    model.load_state_dict(model_sd, strict=True)

    if optimizer is not None and "__optimizer__" in meta:
        opt_meta = meta["__optimizer__"]
        rebuilt_state: dict[int, dict[str, Any]] = {}
        all_pids = set(opt_meta.get("state_scalars", {}).keys()) | set(opt_tensors.keys())
        for pid_s in all_pids:
            decoded_scalars = _decode_meta_value(
                opt_meta.get("state_scalars", {}).get(pid_s, {}),
                default_device=resolved_device,
                map_location=resolved_map_loc,
            )
            entry: dict[str, Any] = dict(decoded_scalars)
            entry.update(opt_tensors.get(pid_s, {}))
            rebuilt_state[int(pid_s)] = entry
        param_groups = _decode_meta_value(
            opt_meta["param_groups"],
            default_device=resolved_device,
            map_location=resolved_map_loc,
        )
        optimizer.load_state_dict({"state": rebuilt_state, "param_groups": param_groups})

    if restore_rng and raw["rng_blob"] is not None:
        _restore_rng_blob(bytes(raw["rng_blob"]))

    _internal_keys = {
        "__optimizer__",
        "__raw_dtypes__",
        "__model_extra_state__",
        "__tensor_devices__",
    }
    return {
        "manifest": raw["manifest"],
        "cursor_bytes": bytes(raw["cursor_bytes"]) if raw["cursor_bytes"] is not None else None,
        "metadata": {k: v for k, v in meta.items() if k not in _internal_keys},
    }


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
        self._native: Optional[_NativeCheckpointer] = _NativeCheckpointer(
            root_dir=root_dir,
            run_id=run_id,
            branch=branch,
            base_interval=base_interval,
            zstd_level=zstd_level,
            pinned_tile_mb=pinned_tile_mb,
        )
        self._closed = False
        self._preempt_requested = False
        self._prev_signal_handlers: dict[int, Any] = {}
        self._installed_signal_handler: Optional[Callable[..., Any]] = None
        self._signal_finalizer: Optional[weakref.finalize] = None

        weak_self = weakref.ref(self)

        def _atexit_flush() -> None:
            obj = weak_self()
            if obj is not None:
                obj._safe_atexit_flush()

        self._atexit_cb = _atexit_flush
        atexit.register(self._atexit_cb)
        self._finalizer = weakref.finalize(self, atexit.unregister, self._atexit_cb)

    @staticmethod
    def _restore_signal_handlers(
        prev_handlers: dict[int, Any], installed_handler: Optional[Callable[..., Any]]
    ) -> None:
        if not prev_handlers or threading.current_thread() is not threading.main_thread():
            prev_handlers.clear()
            return
        for sig, prev in list(prev_handlers.items()):
            try:
                if installed_handler is None or signal.getsignal(sig) is installed_handler:
                    signal.signal(sig, prev)
            except (ValueError, OSError):
                pass
        prev_handlers.clear()

    def _require_open(self) -> _NativeCheckpointer:
        if self._closed or self._native is None:
            raise RuntimeError("Checkpointer is closed")
        return self._native

    def _safe_atexit_flush(self) -> None:
        if self._closed or self._native is None:
            return
        try:
            self._native.flush()
        except Exception as exc:
            print(
                f"epochfork.Checkpointer: atexit flush failed: {exc}",
                file=sys.stderr,
            )

    def close(self) -> None:
        """Flushes pending async checkpoints, restores signal handlers, unregisters atexit hooks,
        and releases native resources."""
        if self._closed:
            return
        self._closed = True
        atexit.unregister(self._atexit_cb)
        self._finalizer.detach()
        if self._signal_finalizer is not None:
            self._signal_finalizer.detach()
            self._signal_finalizer = None
        self._restore_signal_handlers(self._prev_signal_handlers, self._installed_signal_handler)
        self._installed_signal_handler = None
        native = self._native
        try:
            if native is not None:
                native.flush()
        finally:
            self._native = None

    def __enter__(self) -> "Checkpointer":
        return self

    def __exit__(self, *_exc) -> None:
        self.close()

    def install_preemption_handler(self) -> None:
        """Installs a weakref-safe SIGTERM/SIGINT handler setting `preemption_requested` for clean
        emergency flush; previous handlers are restored automatically on `close()` or GC."""
        if threading.current_thread() is not threading.main_thread():
            raise RuntimeError("install_preemption_handler() must be called from the main thread")
        if self._installed_signal_handler is not None:
            return

        weak_self = weakref.ref(self)
        prev_handlers = self._prev_signal_handlers

        def _handler(signum, frame):
            obj = weak_self()
            if obj is not None:
                obj._preempt_requested = True
            else:
                prev = prev_handlers.get(signum)
                if callable(prev):
                    prev(signum, frame)

        for sig in (signal.SIGTERM, signal.SIGINT):
            prev_handlers[sig] = signal.getsignal(sig)
            signal.signal(sig, _handler)
        self._installed_signal_handler = _handler
        self._signal_finalizer = weakref.finalize(
            self,
            Checkpointer._restore_signal_handlers,
            prev_handlers,
            _handler,
        )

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
        torch_mod = _require_torch()
        native = self._require_open()

        specs = []
        keepalive: list[torch.Tensor] = []
        cuda_devices: set[Any] = set()
        raw_dtypes: dict[str, dict[str, Any]] = {}
        tensor_devices: dict[str, str] = {}
        model_extra_state: dict[str, Any] = {}
        meta = dict(metadata or {})

        model_sd = model.state_dict()
        for name, value in model_sd.items():
            if isinstance(value, torch_mod.Tensor):
                full_name = f"model::{name}"
                spec, ka = _tensor_to_spec(full_name, value, raw_dtypes=raw_dtypes)
                specs.append(spec)
                keepalive.append(ka)
                tensor_devices[full_name] = str(value.device)
                if ka.is_cuda:
                    cuda_devices.add(ka.device)
            else:
                model_extra_state[name] = _encode_meta_value(value)

        opt_sd = None
        if optimizer is not None:
            opt_sd = optimizer.state_dict()
            opt_meta: dict[str, Any] = {
                "param_groups": _encode_meta_value(opt_sd["param_groups"]),
                "state_scalars": {},
                "tensor_on_cpu": {},
            }
            for pid, pstate in opt_sd["state"].items():
                pid_s = str(pid)
                opt_meta["state_scalars"][pid_s] = {}
                opt_meta["tensor_on_cpu"][pid_s] = {}
                for k, v in pstate.items():
                    if isinstance(v, torch_mod.Tensor):
                        full_name = f"opt::{pid_s}::{k}"
                        spec, ka = _tensor_to_spec(full_name, v, raw_dtypes=raw_dtypes)
                        specs.append(spec)
                        keepalive.append(ka)
                        tensor_devices[full_name] = str(v.device)
                        if ka.is_cuda:
                            cuda_devices.add(ka.device)
                        opt_meta["tensor_on_cpu"][pid_s][k] = not v.is_cuda
                    else:
                        opt_meta["state_scalars"][pid_s][k] = _encode_meta_value(v)
            meta["__optimizer__"] = opt_meta

        if raw_dtypes:
            meta["__raw_dtypes__"] = raw_dtypes
        if model_extra_state:
            meta["__model_extra_state__"] = model_extra_state
        if tensor_devices:
            meta["__tensor_devices__"] = tensor_devices

        rng_blob = _capture_rng_blob() if save_rng else None

        # Pass PyTorch's active compute streams per CUDA device so native Stage 1 D2H uses
        # GPU-side `cuStreamWaitEvent` instead of host-blocking `current_stream.synchronize()`.
        wait_cuda_streams = [
            (
                dev.index if dev.index is not None else torch_mod.cuda.current_device(),
                int(torch_mod.cuda.current_stream(dev).cuda_stream),
            )
            for dev in cuda_devices
        ]

        stall_us = native.save_async(
            step=step,
            tensor_specs=specs,
            cursor_bytes=cursor_bytes,
            rng_blob=rng_blob,
            metadata_json=json.dumps(meta),
            force_base=force_base,
            wait_cuda_streams=wait_cuda_streams or None,
        )
        # Keep temporary contiguous tensors and state dicts alive until native Stage 1 D2H finishes.
        del keepalive, model_sd, opt_sd
        return stall_us / 1000.0

    def flush(self) -> Optional[dict[str, Any]]:
        return self._require_open().flush()

    def list_steps(self, branch: Optional[str] = None) -> list[int]:
        return list(self._require_open().list_steps(branch=branch))

    def inspect_step(self, step: int, branch: Optional[str] = None) -> dict[str, Any]:
        return dict(self._require_open().inspect_step(step=step, branch=branch))

    def restore(
        self,
        step: int,
        model: torch.nn.Module,
        optimizer: Optional[torch.optim.Optimizer] = None,
        *,
        branch: Optional[str] = None,
        device: str = "cuda:0",
        map_location: Optional[str] = None,
        restore_rng: bool = False,
    ) -> dict[str, Any]:
        """Restores exact bit-identical weights (verified via BLAKE3) into `model` and optional `optimizer`."""
        raw = self._require_open().restore_raw(step=step, branch=branch)
        return _apply_restored_raw(
            raw,
            model,
            optimizer,
            device=device,
            map_location=map_location,
            restore_rng=restore_rng,
        )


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
    max_seq_len: int = 2048,
    ckpt_root_override: Optional[str] = None,
    store_root_override: Optional[str] = None,
) -> dict[str, Any]:
    """Replays each individual document in a `spike.epbundle` against the pre-spike checkpoint
    on `device` (e.g., local RTX 4060) and ranks documents by per-doc gradient L2 norm & loss."""
    torch_mod = _require_torch()
    if isinstance(max_seq_len, bool) or not isinstance(max_seq_len, int) or max_seq_len < 2:
        raise ValueError(f"max_seq_len must be an int >= 2, got {max_seq_len!r}")
    resolved_device = _resolve_device(device)

    saved_cpu_rng = torch_mod.get_rng_state()
    saved_cuda_rng = (
        torch_mod.cuda.get_rng_state_all() if torch_mod.cuda.is_available() else None
    )
    try:
        bundle = load_blame_bundle(bundle_path)
        effective_ckpt_root = ckpt_root_override or bundle["ckpt_root"]
        effective_store_root = store_root_override or bundle.get("store_root") or "<STORE_ROOT>"
        model = model_builder().to(resolved_device)

        raw = restore_checkpoint_readonly(
            effective_ckpt_root,
            bundle["run_id"],
            bundle["pre_ckpt_branch"],
            bundle["pre_ckpt_step"],
        )
        _apply_restored_raw(raw, model, device=resolved_device)
        model.train()
        # Freeze BatchNorm running statistics so replay does not mutate running mean/var across docs.
        for mod in model.modules():
            if isinstance(mod, torch_mod.nn.modules.batchnorm._BatchNorm):
                mod.eval()

        if loss_fn is None:
            ce = torch_mod.nn.CrossEntropyLoss(ignore_index=-100)

            def _default_loss(m, x, y):
                logits = m(x)
                return ce(logits.reshape(-1, logits.size(-1)), y.reshape(-1))

            loss_fn = _default_loss

        ranked = []
        for doc in bundle["docs"]:
            toks = doc["tokens"]
            if len(toks) < 2:
                continue

            chunks = []
            for start in range(0, len(toks), max_seq_len):
                seg = toks[start : start + max_seq_len]
                if len(seg) >= 2:
                    chunks.append(seg)
            if not chunks:
                continue

            model.zero_grad(set_to_none=True)
            total_targets = sum(len(seg) - 1 for seg in chunks)
            weighted_loss = 0.0
            non_finite = False
            for seg in chunks:
                x = torch_mod.tensor(seg[:-1], dtype=torch_mod.long, device=resolved_device).unsqueeze(0)
                y = torch_mod.tensor(seg[1:], dtype=torch_mod.long, device=resolved_device).unsqueeze(0)
                chunk_loss = loss_fn(model, x, y)
                c_val = float(chunk_loss.detach().item())
                if not math.isfinite(c_val):
                    weighted_loss = c_val
                    non_finite = True
                    break
                weight = float(len(seg) - 1) / float(total_targets)
                weighted_loss += c_val * weight
                (chunk_loss * weight).backward()

            if non_finite:
                loss_val = weighted_loss
                gnorm = float("inf")
            else:
                loss_val = weighted_loss
                sq_sum = 0.0
                for p in model.parameters():
                    if p.grad is not None:
                        g = float(p.grad.detach().float().norm(2).item())
                        sq_sum += g * g
                gnorm = math.sqrt(sq_sum)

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
    finally:
        torch_mod.set_rng_state(saved_cpu_rng)
        if saved_cuda_rng is not None and torch_mod.cuda.is_available():
            n_devs = min(len(saved_cuda_rng), torch_mod.cuda.device_count())
            for i in range(n_devs):
                torch_mod.cuda.set_rng_state(saved_cuda_rng[i], device=i)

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
        _format_shell_cmd(
            [
                "epochfork",
                "branch",
                "--ckpt-root",
                str(effective_ckpt_root),
                "--store",
                str(effective_store_root),
                "--run",
                str(bundle["run_id"]),
                "--from-branch",
                str(bundle["pre_ckpt_branch"]),
                "--from-step",
                str(bundle["pre_ckpt_step"]),
                "--new-branch",
                "clean_fix",
                "--view",
                str(bundle["view_name"]),
                "--drop-docs",
                str(top_doc),
            ]
        )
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


def _parse_bisect_verdict(verdict: Any) -> str:
    if verdict is None:
        return "skip"
    if isinstance(verdict, str):
        v = verdict.strip().lower()
        if v in ("good", "bad", "skip"):
            return v
        raise ValueError(
            f"invalid bisect verdict {verdict!r}; expected bool, 'good', 'bad', or 'skip'/None"
        )
    return "good" if bool(verdict) else "bad"


def bisect_run(
    ckpt_root: str,
    run_id: str,
    branch: str,
    good_step: int,
    bad_step: int,
    eval_fn: Callable[[int, torch.nn.Module], Any],
    model_builder: Callable[[], torch.nn.Module],
    *,
    device: str = "cuda:0",
) -> dict[str, Any]:
    """Git-style binary search across committed delta checkpoints using O(1) read-only restore."""
    _require_torch()
    if good_step >= bad_step:
        raise ValueError(f"good_step ({good_step}) must be < bad_step ({bad_step})")

    all_steps = list_committed_steps_readonly(ckpt_root, run_id, branch)
    window = [s for s in all_steps if good_step <= s <= bad_step]
    if not window:
        raise ValueError(
            f"no committed checkpoints found in [{good_step}, {bad_step}]"
        )

    resolved_device = _resolve_device(device)
    model = model_builder().to(resolved_device)
    skipped = [False] * len(window)
    tested: list[tuple[int, str]] = []
    known_good_step = good_step
    known_bad_step = bad_step
    lo_idx: Optional[int] = None
    hi_idx: Optional[int] = None
    done = False

    def _eval_step(step: int) -> str:
        raw = restore_checkpoint_readonly(ckpt_root, run_id, branch, step)
        _apply_restored_raw(raw, model, device=resolved_device)
        model.eval()
        return _parse_bisect_verdict(eval_fn(step, model))

    # Left endpoint verification when window[0] > good_step.
    if window[0] == good_step:
        lo_idx = 0
    elif window[0] == bad_step:
        hi_idx = 0
        done = True
    else:
        s0 = window[0]
        v0 = _eval_step(s0)
        tested.append((s0, v0))
        if v0 == "bad":
            known_bad_step = s0
            done = True
        elif v0 == "good":
            known_good_step = s0
            lo_idx = 0
        else:
            skipped[0] = True

    # Right endpoint verification when window[-1] < bad_step.
    last = len(window) - 1
    if not done and last > 0:
        if window[last] == bad_step:
            hi_idx = last
        else:
            sl = window[last]
            vl = _eval_step(sl)
            tested.append((sl, vl))
            if vl == "good":
                known_good_step = sl
                done = True
            elif vl == "bad":
                known_bad_step = sl
                hi_idx = last
            else:
                skipped[last] = True

    # LIN-01: Binary search strictly untested indices in (lo_idx, hi_idx) without
    # ever advancing lo_idx or hi_idx on "skip".
    while not done:
        start = (lo_idx + 1) if lo_idx is not None else 0
        end = hi_idx if hi_idx is not None else len(window)
        if start >= end:
            break
        if lo_idx is not None and hi_idx is not None:
            target = lo_idx + (hi_idx - lo_idx) // 2
        elif lo_idx is not None:
            target = lo_idx + (len(window) - lo_idx) // 2
        elif hi_idx is not None:
            target = hi_idx // 2
        else:
            target = len(window) // 2

        candidates = [i for i in range(start, end) if not skipped[i]]
        if not candidates:
            break
        mid = min(candidates, key=lambda i: (abs(i - target), i))
        step = window[mid]
        verdict = _eval_step(step)
        tested.append((step, verdict))
        if verdict == "good":
            lo_idx = mid
            known_good_step = step
        elif verdict == "bad":
            hi_idx = mid
            known_bad_step = step
        else:
            skipped[mid] = True

    last_good = known_good_step
    first_bad = known_bad_step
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


def _resolve_default_fatbin_path() -> str:
    pkg_dir = Path(__file__).resolve().parent
    candidates = [
        pkg_dir / "kernels" / "epochfork_kernels.fatbin",
        pkg_dir / "kernels" / "cuda" / "epochfork_kernels.fatbin",
        pkg_dir.parents[0] / "kernels" / "cuda" / "epochfork_kernels.fatbin",
        pkg_dir.parents[1] / "kernels" / "cuda" / "epochfork_kernels.fatbin",
    ]
    for p in candidates:
        if p.is_file():
            return str(p)
    searched = ", ".join(str(p) for p in candidates)
    raise FileNotFoundError(
        f"Could not locate bundled epochfork_kernels.fatbin (searched: {searched}). "
        "Pass `fatbin_path=...` explicitly or build it with `colab/build_fatbin.py`."
    )


class GpuKernels:
    """Multi-SM CUDA fatbin kernel dispatcher running on PyTorch's active CUDA Primary Context."""

    def __init__(self, fatbin_path: Optional[str] = None, *, device_ordinal: int = 0) -> None:
        torch_mod = _require_torch()
        if isinstance(device_ordinal, bool) or not isinstance(device_ordinal, int):
            raise TypeError(f"device_ordinal must be an int, got {type(device_ordinal).__name__}")
        if device_ordinal < 0:
            raise ValueError(f"device_ordinal must be >= 0, got {device_ordinal}")
        resolved_fatbin = _resolve_default_fatbin_path() if fatbin_path is None else str(fatbin_path)
        if torch_mod.cuda.is_available():
            torch_mod.cuda.init()
            _ = torch_mod.empty(1, device=f"cuda:{device_ordinal}")
        self.device = torch_mod.device(f"cuda:{device_ordinal}")
        self._native = _NativeGpuKernels(resolved_fatbin, device_ordinal)

    def _validate_cuda_tensor(
        self,
        name: str,
        tensor: Any,
        *,
        dtype: Any = None,
        ndim: Optional[int] = None,
    ) -> torch.Tensor:
        torch_mod = _require_torch()
        if not isinstance(tensor, torch_mod.Tensor):
            raise TypeError(f"{name} must be a torch.Tensor, got {type(tensor).__name__}")
        if not tensor.is_cuda:
            raise ValueError(f"{name} must be a CUDA tensor on {self.device}, got {tensor.device}")
        if tensor.device != self.device:
            raise ValueError(f"{name} must reside on {self.device}, got {tensor.device}")
        if dtype is not None and tensor.dtype != dtype:
            raise ValueError(f"{name} must have dtype {dtype}, got {tensor.dtype}")
        if ndim is not None and tensor.ndim != ndim:
            raise ValueError(f"{name} must be {ndim}D, got {tensor.ndim}D")
        return tensor

    def unpack_u16_to_i64(self, src_u16: torch.Tensor) -> torch.Tensor:
        torch_mod = _require_torch()
        self._validate_cuda_tensor("src_u16", src_u16, dtype=torch_mod.uint16)
        src = src_u16.detach().contiguous()
        out = torch_mod.empty(src.shape, dtype=torch_mod.int64, device=self.device)
        torch_mod.cuda.current_stream(self.device).synchronize()
        self._native.unpack_u16_to_i64(src.data_ptr(), out.data_ptr(), src.numel())
        return out

    def build_varlen_positions(
        self, cu_seqlens: torch.Tensor, total_tokens: int
    ) -> tuple[torch.Tensor, torch.Tensor]:
        torch_mod = _require_torch()
        self._validate_cuda_tensor("cu_seqlens", cu_seqlens, dtype=torch_mod.int32, ndim=1)
        if isinstance(total_tokens, bool) or not isinstance(total_tokens, int):
            raise TypeError(f"total_tokens must be an int, got {type(total_tokens).__name__}")
        if total_tokens < 0 or total_tokens > 0x7FFF_FFFF:
            raise ValueError(
                f"total_tokens must be in [0, 0x7FFF_FFFF], got {total_tokens}"
            )
        cu = cu_seqlens.detach().contiguous()
        if cu.numel() < 2:
            raise ValueError(
                f"cu_seqlens must contain at least 2 elements, got {cu.numel()}"
            )
        n_docs = cu.numel() - 1
        pos_ids = torch_mod.empty((total_tokens,), dtype=torch_mod.int64, device=self.device)
        doc_slots = torch_mod.empty((total_tokens,), dtype=torch_mod.int32, device=self.device)
        torch_mod.cuda.current_stream(self.device).synchronize()
        self._native.build_varlen_positions(
            cu.data_ptr(), n_docs, pos_ids.data_ptr(), doc_slots.data_ptr(), total_tokens
        )
        return pos_ids, doc_slots

    def tensor_checksum(self, tensor: torch.Tensor) -> int:
        torch_mod = _require_torch()
        self._validate_cuda_tensor("tensor", tensor)
        t = tensor.detach().contiguous()
        nbytes = t.numel() * t.element_size()
        if nbytes % 4 != 0:
            raise ValueError(
                f"tensor byte length ({nbytes}) must be a multiple of 4 for u32 GPU checksum"
            )
        if nbytes > 0 and (t.data_ptr() % 4) != 0:
            t = t.clone()
        torch_mod.cuda.current_stream(self.device).synchronize()
        return int(self._native.tensor_checksum_u32(t.data_ptr(), nbytes // 4))

    def delta_encode_bf16(
        self, cur: torch.Tensor, base: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        torch_mod = _require_torch()
        self._validate_cuda_tensor("cur", cur, dtype=torch_mod.bfloat16)
        self._validate_cuda_tensor("base", base, dtype=torch_mod.bfloat16)
        c = cur.detach().contiguous()
        b = base.detach().contiguous()
        if c.numel() != b.numel():
            raise ValueError(
                f"cur.numel() ({c.numel()}) must equal base.numel() ({b.numel()})"
            )
        hi = torch_mod.empty((c.numel(),), dtype=torch_mod.uint8, device=self.device)
        lo = torch_mod.empty((c.numel(),), dtype=torch_mod.uint8, device=self.device)
        torch_mod.cuda.current_stream(self.device).synchronize()
        self._native.delta_encode_bf16_gpu(
            c.data_ptr(), b.data_ptr(), hi.data_ptr(), lo.data_ptr(), c.numel()
        )
        return hi, lo

    def delta_decode_bf16(
        self, hi: torch.Tensor, lo: torch.Tensor, base: torch.Tensor
    ) -> torch.Tensor:
        torch_mod = _require_torch()
        self._validate_cuda_tensor("hi", hi, dtype=torch_mod.uint8)
        self._validate_cuda_tensor("lo", lo, dtype=torch_mod.uint8)
        self._validate_cuda_tensor("base", base, dtype=torch_mod.bfloat16)
        h = hi.detach().contiguous()
        l = lo.detach().contiguous()
        b = base.detach().contiguous()
        if h.numel() != b.numel():
            raise ValueError(
                f"hi.numel() ({h.numel()}) must equal base.numel() ({b.numel()})"
            )
        if l.numel() != b.numel():
            raise ValueError(
                f"lo.numel() ({l.numel()}) must equal base.numel() ({b.numel()})"
            )
        out = torch_mod.empty_like(b)
        torch_mod.cuda.current_stream(self.device).synchronize()
        self._native.delta_decode_bf16_gpu(
            h.data_ptr(), l.data_ptr(), b.data_ptr(), out.data_ptr(), b.numel()
        )
        return out


def _resolve_default_v2_fatbin_path() -> str:
    pkg_dir = Path(__file__).resolve().parent
    candidates = [
        pkg_dir / "kernels" / "epochfork_v2_kernels.fatbin",
        pkg_dir / "kernels" / "cuda" / "epochfork_v2_kernels.fatbin",
        pkg_dir.parents[0] / "kernels" / "cuda" / "epochfork_v2_kernels.fatbin",
        pkg_dir.parents[1] / "kernels" / "cuda" / "epochfork_v2_kernels.fatbin",
    ]
    for p in candidates:
        if p.is_file():
            return str(p)
    searched = ", ".join(str(p) for p in candidates)
    raise FileNotFoundError(
        f"Could not locate bundled epochfork_v2_kernels.fatbin (searched: {searched}). "
        "Pass `fatbin_path=...` explicitly or build it with `colab/build_fatbin.py`."
    )


class GpuKernelsV2:
    """Waves 1–9 CUDA v2 fatbin kernel dispatcher (vec4 u16/u32 unpack, FP16/FP32/FP8 delta codecs)."""

    def __init__(self, fatbin_path: Optional[str] = None, *, device_ordinal: int = 0) -> None:
        if not _NATIVE_AVAILABLE:
            raise ImportError(
                "epochfork.GpuKernelsV2 requires the compiled native extension `epochfork._native` "
                "(build it with `maturin develop --release -m crates/epochfork-py/Cargo.toml`)."
            ) from _NATIVE_IMPORT_ERROR
        torch_mod = _require_torch()
        if isinstance(device_ordinal, bool) or not isinstance(device_ordinal, int):
            raise TypeError(f"device_ordinal must be an int, got {type(device_ordinal).__name__}")
        if device_ordinal < 0:
            raise ValueError(f"device_ordinal must be >= 0, got {device_ordinal}")
        resolved_fatbin = (
            _resolve_default_v2_fatbin_path() if fatbin_path is None else str(fatbin_path)
        )
        if torch_mod.cuda.is_available():
            torch_mod.cuda.init()
            _ = torch_mod.empty(1, device=f"cuda:{device_ordinal}")
        self.device = torch_mod.device(f"cuda:{device_ordinal}")
        self._native = _NativeGpuKernelsV2(resolved_fatbin, device_ordinal)
        self._closed = False

    def close(self) -> None:
        if not self._closed:
            self._closed = True
            self._native.close()

    def __enter__(self) -> "GpuKernelsV2":
        return self

    def __exit__(self, *_exc: Any) -> None:
        self.close()

    def _validate_cuda_tensor(
        self,
        name: str,
        tensor: Any,
        *,
        dtype: Any = None,
        allowed_dtypes: Optional[tuple[Any, ...]] = None,
        ndim: Optional[int] = None,
    ) -> torch.Tensor:
        torch_mod = _require_torch()
        if not isinstance(tensor, torch_mod.Tensor):
            raise TypeError(f"{name} must be a torch.Tensor, got {type(tensor).__name__}")
        if not tensor.is_cuda:
            raise ValueError(f"{name} must be a CUDA tensor on {self.device}, got {tensor.device}")
        if tensor.device != self.device:
            raise ValueError(f"{name} must reside on {self.device}, got {tensor.device}")
        if dtype is not None and tensor.dtype != dtype:
            raise ValueError(f"{name} must have dtype {dtype}, got {tensor.dtype}")
        if allowed_dtypes is not None and tensor.dtype not in allowed_dtypes:
            raise ValueError(f"{name} must have dtype in {allowed_dtypes}, got {tensor.dtype}")
        if ndim is not None and tensor.ndim != ndim:
            raise ValueError(f"{name} must be {ndim}D, got {tensor.ndim}D")
        return tensor

    def unpack_u16_vec4_to_i64(self, src_u16: torch.Tensor) -> torch.Tensor:
        torch_mod = _require_torch()
        self._validate_cuda_tensor("src_u16", src_u16, dtype=torch_mod.uint16)
        src = src_u16.detach().contiguous()
        out = torch_mod.empty(src.shape, dtype=torch_mod.int64, device=self.device)
        torch_mod.cuda.current_stream(self.device).synchronize()
        self._native.unpack_u16_vec4_to_i64(src.data_ptr(), out.data_ptr(), src.numel())
        return out

    def unpack_u32_to_i64(self, src_u32: torch.Tensor) -> torch.Tensor:
        torch_mod = _require_torch()
        allowed: list[Any] = [torch_mod.int32]
        if hasattr(torch_mod, "uint32"):
            allowed.append(torch_mod.uint32)
        self._validate_cuda_tensor("src_u32", src_u32, allowed_dtypes=tuple(allowed))
        src = src_u32.detach().contiguous()
        out = torch_mod.empty(src.shape, dtype=torch_mod.int64, device=self.device)
        torch_mod.cuda.current_stream(self.device).synchronize()
        self._native.unpack_u32_to_i64(src.data_ptr(), out.data_ptr(), src.numel())
        return out

    def delta_encode_fp16(
        self, cur: torch.Tensor, base: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        torch_mod = _require_torch()
        self._validate_cuda_tensor("cur", cur, dtype=torch_mod.float16)
        self._validate_cuda_tensor("base", base, dtype=torch_mod.float16)
        c = cur.detach().contiguous()
        b = base.detach().contiguous()
        if c.numel() != b.numel():
            raise ValueError(
                f"cur.numel() ({c.numel()}) must equal base.numel() ({b.numel()})"
            )
        hi = torch_mod.empty((c.numel(),), dtype=torch_mod.uint8, device=self.device)
        lo = torch_mod.empty((c.numel(),), dtype=torch_mod.uint8, device=self.device)
        torch_mod.cuda.current_stream(self.device).synchronize()
        self._native.delta_encode_fp16_gpu(
            c.data_ptr(), b.data_ptr(), hi.data_ptr(), lo.data_ptr(), c.numel()
        )
        return hi, lo

    def delta_decode_fp16(
        self, hi: torch.Tensor, lo: torch.Tensor, base: torch.Tensor
    ) -> torch.Tensor:
        torch_mod = _require_torch()
        self._validate_cuda_tensor("hi", hi, dtype=torch_mod.uint8)
        self._validate_cuda_tensor("lo", lo, dtype=torch_mod.uint8)
        self._validate_cuda_tensor("base", base, dtype=torch_mod.float16)
        h = hi.detach().contiguous()
        l = lo.detach().contiguous()
        b = base.detach().contiguous()
        if h.numel() != b.numel():
            raise ValueError(
                f"hi.numel() ({h.numel()}) must equal base.numel() ({b.numel()})"
            )
        if l.numel() != b.numel():
            raise ValueError(
                f"lo.numel() ({l.numel()}) must equal base.numel() ({b.numel()})"
            )
        out = torch_mod.empty_like(b)
        torch_mod.cuda.current_stream(self.device).synchronize()
        self._native.delta_decode_fp16_gpu(
            h.data_ptr(), l.data_ptr(), b.data_ptr(), out.data_ptr(), b.numel()
        )
        return out

    def delta_encode_fp32(
        self, cur: torch.Tensor, base: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        torch_mod = _require_torch()
        self._validate_cuda_tensor("cur", cur, dtype=torch_mod.float32)
        self._validate_cuda_tensor("base", base, dtype=torch_mod.float32)
        c = cur.detach().contiguous()
        b = base.detach().contiguous()
        if c.numel() != b.numel():
            raise ValueError(
                f"cur.numel() ({c.numel()}) must equal base.numel() ({b.numel()})"
            )
        n = c.numel()
        p3 = torch_mod.empty((n,), dtype=torch_mod.uint8, device=self.device)
        p2 = torch_mod.empty((n,), dtype=torch_mod.uint8, device=self.device)
        p1 = torch_mod.empty((n,), dtype=torch_mod.uint8, device=self.device)
        p0 = torch_mod.empty((n,), dtype=torch_mod.uint8, device=self.device)
        torch_mod.cuda.current_stream(self.device).synchronize()
        self._native.delta_encode_fp32_gpu(
            c.data_ptr(),
            b.data_ptr(),
            p3.data_ptr(),
            p2.data_ptr(),
            p1.data_ptr(),
            p0.data_ptr(),
            n,
        )
        return p3, p2, p1, p0

    def delta_decode_fp32(
        self,
        p3: torch.Tensor,
        p2: torch.Tensor,
        p1: torch.Tensor,
        p0: torch.Tensor,
        base: torch.Tensor,
    ) -> torch.Tensor:
        torch_mod = _require_torch()
        self._validate_cuda_tensor("p3", p3, dtype=torch_mod.uint8)
        self._validate_cuda_tensor("p2", p2, dtype=torch_mod.uint8)
        self._validate_cuda_tensor("p1", p1, dtype=torch_mod.uint8)
        self._validate_cuda_tensor("p0", p0, dtype=torch_mod.uint8)
        self._validate_cuda_tensor("base", base, dtype=torch_mod.float32)
        t3 = p3.detach().contiguous()
        t2 = p2.detach().contiguous()
        t1 = p1.detach().contiguous()
        t0 = p0.detach().contiguous()
        b = base.detach().contiguous()
        n = b.numel()
        for pname, pt in (("p3", t3), ("p2", t2), ("p1", t1), ("p0", t0)):
            if pt.numel() != n:
                raise ValueError(f"{pname}.numel() ({pt.numel()}) must equal base.numel() ({n})")
        out = torch_mod.empty_like(b)
        torch_mod.cuda.current_stream(self.device).synchronize()
        self._native.delta_decode_fp32_gpu(
            t3.data_ptr(),
            t2.data_ptr(),
            t1.data_ptr(),
            t0.data_ptr(),
            b.data_ptr(),
            out.data_ptr(),
            n,
        )
        return out

    def delta_decode_fp8(self, delta: torch.Tensor, base: torch.Tensor) -> torch.Tensor:
        torch_mod = _require_torch()
        self._validate_cuda_tensor("delta", delta)
        self._validate_cuda_tensor("base", base)
        if delta.element_size() != 1:
            raise ValueError(f"delta must be a 1-byte dtype, got {delta.dtype}")
        if base.element_size() != 1:
            raise ValueError(f"base must be a 1-byte dtype, got {base.dtype}")
        d = delta.detach().contiguous()
        b = base.detach().contiguous()
        if d.numel() != b.numel():
            raise ValueError(
                f"delta.numel() ({d.numel()}) must equal base.numel() ({b.numel()})"
            )
        out = torch_mod.empty_like(b)
        torch_mod.cuda.current_stream(self.device).synchronize()
        self._native.delta_decode_fp8_gpu(d.data_ptr(), b.data_ptr(), out.data_ptr(), b.numel())
        return out
