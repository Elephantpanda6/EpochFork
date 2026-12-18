"""FSDP2 / DTensor sharded state-dict adapter with barriered commits and load-time resharding."""

from __future__ import annotations

import hashlib
import math
import struct
import sys
import threading
from dataclasses import dataclass
from typing import Any, Callable, Mapping, Optional, Protocol, Sequence

from epochfork.adapters import _get_native
from epochfork.debug import check_failpoint, check_invariant, record_event

__all__ = [
    "FSDP2Config",
    "ShardPlacement",
    "TensorShardSpec",
    "ReshardCopyOp",
    "ShardStoreBackend",
    "InMemoryShardStore",
    "BarrierCoordinator",
    "InMemoryBarrier",
    "TorchDistBarrier",
    "FSDP2CheckpointerAdapter",
]


@dataclass
class FSDP2Config:
    """Configuration for `FSDP2CheckpointerAdapter`."""

    rank: int = 0
    world_size: int = 1
    mesh_shape: tuple[int, ...] = ()
    strict_reshard: bool = True
    async_commit: bool = True
    barrier_timeout_s: float = 60.0
    run_id: str = "fsdp2-run"
    branch: str = "main"

    def validate(self) -> None:
        if isinstance(self.world_size, bool) or self.world_size < 1:
            raise ValueError(f"world_size must be >= 1, got {self.world_size!r}")
        if isinstance(self.rank, bool) or not (0 <= self.rank < self.world_size):
            raise ValueError(
                f"rank must satisfy 0 <= rank < world_size ({self.world_size}), got {self.rank!r}"
            )
        if self.mesh_shape:
            prod = 1
            for dim in self.mesh_shape:
                if dim < 1:
                    raise ValueError(f"mesh_shape dimensions must be >= 1, got {self.mesh_shape!r}")
                prod *= dim
            if prod != self.world_size:
                raise ValueError(
                    f"product of mesh_shape {self.mesh_shape} ({prod}) must equal world_size ({self.world_size})"
                )
        if self.barrier_timeout_s <= 0.0:
            raise ValueError(f"barrier_timeout_s must be > 0, got {self.barrier_timeout_s}")
        if not self.run_id.strip():
            raise ValueError("run_id must be non-empty")
        if not self.branch.strip():
            raise ValueError("branch must be non-empty")

    @property
    def effective_mesh_shape(self) -> tuple[int, ...]:
        return self.mesh_shape if self.mesh_shape else (self.world_size,)


@dataclass(frozen=True)
class ShardPlacement:
    """Describes one DTensor placement axis (`shard`, `replicate`, or `partial`)."""

    kind: str  # "shard" | "replicate" | "partial"
    dim: Optional[int] = None
    offset: int = 0
    length: int = 0
    global_dim_size: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "kind": self.kind,
            "dim": self.dim,
            "offset": self.offset,
            "length": self.length,
            "global_dim_size": self.global_dim_size,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "ShardPlacement":
        return cls(
            kind=str(data["kind"]),
            dim=None if data.get("dim") is None else int(data["dim"]),
            offset=int(data.get("offset", 0)),
            length=int(data.get("length", 0)),
            global_dim_size=int(data.get("global_dim_size", 0)),
        )


@dataclass(frozen=True)
class TensorShardSpec:
    """Per-rank shard descriptor persisted alongside tensor payloads."""

    name: str
    global_shape: tuple[int, ...]
    local_shape: tuple[int, ...]
    local_offsets: tuple[int, ...]
    dtype: str
    placements: tuple[ShardPlacement, ...]
    rank: int
    world_size: int
    mesh_shape: tuple[int, ...]
    nbytes: int
    checksum: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "global_shape": list(self.global_shape),
            "local_shape": list(self.local_shape),
            "local_offsets": list(self.local_offsets),
            "dtype": self.dtype,
            "placements": [p.to_dict() for p in self.placements],
            "rank": self.rank,
            "world_size": self.world_size,
            "mesh_shape": list(self.mesh_shape),
            "nbytes": self.nbytes,
            "checksum": self.checksum,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "TensorShardSpec":
        return cls(
            name=str(data["name"]),
            global_shape=tuple(int(x) for x in data["global_shape"]),
            local_shape=tuple(int(x) for x in data["local_shape"]),
            local_offsets=tuple(int(x) for x in data["local_offsets"]),
            dtype=str(data["dtype"]),
            placements=tuple(ShardPlacement.from_dict(p) for p in data.get("placements", ())),
            rank=int(data["rank"]),
            world_size=int(data["world_size"]),
            mesh_shape=tuple(int(x) for x in data.get("mesh_shape", ())),
            nbytes=int(data["nbytes"]),
            checksum=str(data["checksum"]),
        )


@dataclass(frozen=True)
class ReshardCopyOp:
    """Single source-to-destination N-D hyper-rectangle copy operation."""

    tensor_name: str
    src_rank: int
    dst_rank: int
    src_slices: tuple[tuple[int, int], ...]
    dst_slices: tuple[tuple[int, int], ...]
    overlap_shape: tuple[int, ...]


class ShardStoreBackend(Protocol):
    """Pluggable storage backend for per-rank FSDP2 shards and committed step manifests."""

    def write_rank_shard(
        self,
        step: int,
        rank: int,
        tensors: Mapping[str, bytes],
        specs: Mapping[str, TensorShardSpec],
        metadata: Mapping[str, Any],
    ) -> None: ...

    def commit_step(self, step: int, rank: int, commit_meta: Mapping[str, Any]) -> dict[str, Any]: ...

    def read_rank_shard(
        self, step: int, rank: int
    ) -> tuple[dict[str, bytes], dict[str, TensorShardSpec], dict[str, Any]]: ...

    def list_ranks_for_step(self, step: int) -> list[int]: ...

    def list_committed_steps(self) -> list[int]: ...


class InMemoryShardStore:
    """Thread-safe deterministic in-memory shard store for zero-GPU/zero-network testing."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._shards: dict[int, dict[int, tuple[dict[str, bytes], dict[str, TensorShardSpec], dict[str, Any]]]] = {}
        self._commits: dict[int, dict[int, dict[str, Any]]] = {}

    def write_rank_shard(
        self,
        step: int,
        rank: int,
        tensors: Mapping[str, bytes],
        specs: Mapping[str, TensorShardSpec],
        metadata: Mapping[str, Any],
    ) -> None:
        with self._lock:
            self._shards.setdefault(step, {})[rank] = (
                {k: bytes(v) for k, v in tensors.items()},
                dict(specs),
                dict(metadata),
            )

    def commit_step(self, step: int, rank: int, commit_meta: Mapping[str, Any]) -> dict[str, Any]:
        with self._lock:
            rec = {"step": step, "rank": rank, **dict(commit_meta)}
            self._commits.setdefault(step, {})[rank] = rec
            return rec

    def read_rank_shard(
        self, step: int, rank: int
    ) -> tuple[dict[str, bytes], dict[str, TensorShardSpec], dict[str, Any]]:
        with self._lock:
            if step not in self._shards or rank not in self._shards[step]:
                raise KeyError(f"missing shard for step={step}, rank={rank}")
            tensors, specs, meta = self._shards[step][rank]
            return dict(tensors), dict(specs), dict(meta)

    def list_ranks_for_step(self, step: int) -> list[int]:
        with self._lock:
            return sorted(self._shards.get(step, {}).keys())

    def list_committed_steps(self) -> list[int]:
        with self._lock:
            return sorted(self._commits.keys())


class BarrierCoordinator(Protocol):
    """Pluggable distributed barrier for atomic multi-rank FSDP2 commit publication."""

    def wait(self, tag: str, rank: int, world_size: int, timeout_s: float) -> None: ...


class InMemoryBarrier:
    """Deterministic barrier usable in both single-thread simulations and multi-threaded tests."""

    def __init__(self, *, single_process_noop: bool = True) -> None:
        self.single_process_noop = single_process_noop
        self._lock = threading.Lock()
        self._barriers: dict[str, threading.Barrier] = {}
        self.wait_history: list[tuple[str, int, int]] = []

    def wait(self, tag: str, rank: int, world_size: int, timeout_s: float) -> None:
        with self._lock:
            self.wait_history.append((tag, rank, world_size))
            if self.single_process_noop or world_size <= 1:
                return
            bar = self._barriers.get(tag)
            if bar is None:
                bar = threading.Barrier(world_size)
                self._barriers[tag] = bar
        bar.wait(timeout=timeout_s)


class TorchDistBarrier:
    """Delegates barrier synchronization to `torch.distributed.barrier()` when initialized."""

    def wait(self, tag: str, rank: int, world_size: int, timeout_s: float) -> None:
        if world_size <= 1:
            return
        torch_mod = sys.modules.get("torch")
        if torch_mod is None:
            import torch as torch_mod
        dist = getattr(torch_mod, "distributed", None)
        if dist is not None and dist.is_available() and dist.is_initialized():
            dist.barrier()


_DTYPE_STRUCT: dict[str, tuple[str, int]] = {
    "float32": ("f", 4),
    "fp32": ("f", 4),
    "torch.float32": ("f", 4),
    "float64": ("d", 8),
    "fp64": ("d", 8),
    "torch.float64": ("d", 8),
    "int64": ("q", 8),
    "i64": ("q", 8),
    "torch.int64": ("q", 8),
    "int32": ("i", 4),
    "i32": ("i", 4),
    "torch.int32": ("i", 4),
    "uint8": ("B", 1),
    "u8": ("B", 1),
    "torch.uint8": ("B", 1),
    "int8": ("b", 1),
    "i8": ("b", 1),
    "torch.int8": ("b", 1),
    "fp8_e4m3": ("B", 1),
    "torch.float8_e4m3fn": ("B", 1),
    "fp8_e5m2": ("B", 1),
    "torch.float8_e5m2": ("B", 1),
    "float16": ("e", 2),
    "fp16": ("e", 2),
    "torch.float16": ("e", 2),
    "bfloat16": ("H", 2),
    "bf16": ("H", 2),
    "torch.bfloat16": ("H", 2),
}

_NATIVE_RESHARD_DTYPES = frozenset(
    {
        "bf16",
        "bfloat16",
        "fp16",
        "float16",
        "fp32",
        "float32",
        "fp8_e4m3",
        "fp8_e5m2",
        "i8",
        "int8",
        "u8",
        "uint8",
    }
)


def _normalize_dtype(dtype_obj: Any) -> str:
    s = str(dtype_obj).strip().lower()
    mapping = {
        "torch.float32": "float32",
        "fp32": "float32",
        "float32": "float32",
        "torch.float64": "float64",
        "fp64": "float64",
        "float64": "float64",
        "torch.float16": "float16",
        "fp16": "float16",
        "float16": "float16",
        "torch.bfloat16": "bfloat16",
        "bf16": "bfloat16",
        "bfloat16": "bfloat16",
        "torch.int64": "int64",
        "i64": "int64",
        "int64": "int64",
        "torch.int32": "int32",
        "i32": "int32",
        "int32": "int32",
        "torch.uint8": "uint8",
        "u8": "uint8",
        "uint8": "uint8",
        "torch.int8": "int8",
        "i8": "int8",
        "int8": "int8",
        "torch.float8_e4m3fn": "fp8_e4m3",
        "fp8_e4m3": "fp8_e4m3",
        "torch.float8_e5m2": "fp8_e5m2",
        "fp8_e5m2": "fp8_e5m2",
    }
    return mapping.get(s, s)


def _tensor_to_bytes_and_meta(obj: Any) -> tuple[bytes, tuple[int, ...], str]:
    """Serializes a torch.Tensor, numpy.ndarray, or nested numeric sequence to contiguous bytes."""
    torch_mod = sys.modules.get("torch")
    if torch_mod is not None and isinstance(obj, torch_mod.Tensor):
        t = obj.detach().cpu().contiguous()
        dtype_name = _normalize_dtype(t.dtype)
        shape = tuple(int(d) for d in t.shape)
        if t.numel() == 0:
            raw = b""
        else:
            raw = bytes(t.reshape(-1).view(torch_mod.uint8).numpy().tobytes())
        return raw, shape, dtype_name

    np_mod = sys.modules.get("numpy")
    if np_mod is not None and isinstance(obj, np_mod.ndarray):
        arr = np_mod.ascontiguousarray(obj)
        return arr.tobytes(), tuple(int(d) for d in arr.shape), _normalize_dtype(arr.dtype)

    if isinstance(obj, (bytes, bytearray, memoryview)):
        raw = bytes(obj)
        return raw, (len(raw),), "uint8"

    # Duck-typed tensor / mock array with `.tobytes()`, `.shape`, `.dtype`
    if hasattr(obj, "tobytes") and hasattr(obj, "shape") and hasattr(obj, "dtype"):
        return bytes(obj.tobytes()), tuple(int(d) for d in obj.shape), _normalize_dtype(obj.dtype)

    # Nested Python list/tuple -> float32
    shape_list: list[int] = []
    cur: Any = obj
    while isinstance(cur, (list, tuple)):
        shape_list.append(len(cur))
        cur = cur[0] if len(cur) > 0 else None
    flat: list[float] = []

    def _flatten(node: Any) -> None:
        if isinstance(node, (list, tuple)):
            for item in node:
                _flatten(item)
        else:
            flat.append(float(node))

    _flatten(obj)
    raw = struct.pack(f"<{len(flat)}f", *flat) if flat else b""
    return raw, tuple(shape_list), "float32"


def _bytes_to_like(raw: bytes, shape: tuple[int, ...], dtype: str, template: Any) -> Any:
    """Reconstructs raw bytes into the same container type as `template`."""
    torch_mod = sys.modules.get("torch")
    if torch_mod is not None and isinstance(template, torch_mod.Tensor):
        dtype_map = {
            "float32": torch_mod.float32,
            "float64": torch_mod.float64,
            "float16": torch_mod.float16,
            "bfloat16": torch_mod.bfloat16,
            "int64": torch_mod.int64,
            "int32": torch_mod.int32,
            "uint8": torch_mod.uint8,
        }
        target_dtype = dtype_map.get(dtype, template.dtype)
        if len(raw) == 0:
            return torch_mod.empty(shape, dtype=target_dtype, device=template.device)
        u8 = torch_mod.frombuffer(bytearray(raw), dtype=torch_mod.uint8)
        out = u8.view(target_dtype).reshape(shape).clone()
        return out.to(device=template.device)

    np_mod = sys.modules.get("numpy")
    if np_mod is not None and isinstance(template, np_mod.ndarray):
        np_dtype = getattr(np_mod, dtype, template.dtype)
        return np_mod.frombuffer(raw, dtype=np_dtype).reshape(shape).copy()

    if isinstance(template, (bytes, bytearray)):
        return bytes(raw)

    fmt_char, itemsize = _DTYPE_STRUCT.get(dtype, ("f", 4))
    count = len(raw) // itemsize
    flat = list(struct.unpack(f"<{count}{fmt_char}", raw)) if count > 0 else []

    def _reshape(vals: Sequence[Any], dims: tuple[int, ...]) -> Any:
        if len(dims) == 0:
            return vals[0] if vals else 0
        if len(dims) == 1:
            return list(vals[: dims[0]])
        stride = math.prod(dims[1:])
        return [_reshape(vals[i * stride : (i + 1) * stride], dims[1:]) for i in range(dims[0])]

    return _reshape(flat, shape)


def _compute_offsets_and_placements(
    obj: Any,
    local_shape: tuple[int, ...],
    rank: int,
    world_size: int,
    mesh_shape: tuple[int, ...],
) -> tuple[tuple[int, ...], tuple[int, ...], tuple[ShardPlacement, ...]]:
    """Extracts `(global_shape, local_offsets, placements)` from a DTensor, mock DTensor, or plain tensor."""
    if hasattr(obj, "global_shape") and hasattr(obj, "local_offsets"):
        g_shape = tuple(int(d) for d in obj.global_shape)
        l_offs = tuple(int(d) for d in obj.local_offsets)
        raw_p = getattr(obj, "placements", ())
        placements: list[ShardPlacement] = []
        for p in raw_p:
            if isinstance(p, ShardPlacement):
                placements.append(p)
            elif hasattr(p, "dim"):
                dim = int(p.dim)
                placements.append(
                    ShardPlacement(
                        kind="shard",
                        dim=dim,
                        offset=l_offs[dim],
                        length=local_shape[dim],
                        global_dim_size=g_shape[dim],
                    )
                )
            else:
                placements.append(ShardPlacement(kind="replicate"))
        if not placements:
            placements.append(ShardPlacement(kind="replicate"))
        return g_shape, l_offs, tuple(placements)

    if hasattr(obj, "to_local") and hasattr(obj, "placements"):
        g_shape = tuple(int(d) for d in obj.shape)
        l_offs = [0] * len(g_shape)
        placements = []
        mesh_coords = _rank_to_mesh_coords(rank, mesh_shape)
        for axis_idx, p in enumerate(obj.placements):
            p_name = type(p).__name__.lower()
            if "shard" in p_name and hasattr(p, "dim"):
                dim = int(p.dim)
                axis_size = mesh_shape[axis_idx] if axis_idx < len(mesh_shape) else world_size
                axis_coord = mesh_coords[axis_idx] if axis_idx < len(mesh_coords) else rank
                chunk = (g_shape[dim] + axis_size - 1) // axis_size
                offset = min(axis_coord * chunk, g_shape[dim])
                length = local_shape[dim]
                l_offs[dim] = offset
                placements.append(
                    ShardPlacement(
                        kind="shard",
                        dim=dim,
                        offset=offset,
                        length=length,
                        global_dim_size=g_shape[dim],
                    )
                )
            elif "partial" in p_name:
                placements.append(ShardPlacement(kind="partial"))
            else:
                placements.append(ShardPlacement(kind="replicate"))
        return g_shape, tuple(l_offs), tuple(placements)

    # Plain replicated tensor
    return local_shape, tuple(0 for _ in local_shape), (ShardPlacement(kind="replicate"),)


def _rank_to_mesh_coords(rank: int, mesh_shape: tuple[int, ...]) -> tuple[int, ...]:
    if not mesh_shape:
        return (rank,)
    coords: list[int] = []
    rem = rank
    for dim in reversed(mesh_shape):
        coords.append(rem % dim)
        rem //= dim
    return tuple(reversed(coords))


def _unravel_index(flat_idx: int, shape: tuple[int, ...]) -> tuple[int, ...]:
    coords: list[int] = []
    rem = flat_idx
    for dim in reversed(shape):
        coords.append(rem % dim)
        rem //= dim
    return tuple(reversed(coords))


def _ravel_index(coords: Sequence[int], shape: tuple[int, ...]) -> int:
    idx = 0
    for c, dim in zip(coords, shape):
        idx = idx * dim + c
    return idx


def _copy_nd_slice_bytes(
    src_bytes: bytes,
    src_shape: tuple[int, ...],
    src_slices: tuple[tuple[int, int], ...],
    dst_buf: bytearray,
    dst_shape: tuple[int, ...],
    dst_slices: tuple[tuple[int, int], ...],
    itemsize: int,
) -> None:
    """Copies an N-D hyper-rectangle from `src_bytes` into `dst_buf` with pure-Python byte slices."""
    overlap_shape = tuple(end - start for start, end in src_slices)
    total_elems = math.prod(overlap_shape) if overlap_shape else 1
    if total_elems == 0:
        return

    # Fast path when innermost dimension is contiguous
    inner_len = overlap_shape[-1] if overlap_shape else 1
    outer_shape = overlap_shape[:-1]
    outer_count = math.prod(outer_shape) if outer_shape else 1
    row_bytes = inner_len * itemsize

    for outer_i in range(outer_count):
        outer_coords = _unravel_index(outer_i, outer_shape) if outer_shape else ()
        src_coords = [src_slices[d][0] + outer_coords[d] for d in range(len(outer_coords))]
        dst_coords = [dst_slices[d][0] + outer_coords[d] for d in range(len(outer_coords))]
        if overlap_shape:
            src_coords.append(src_slices[-1][0])
            dst_coords.append(dst_slices[-1][0])
        src_elem_off = _ravel_index(src_coords, src_shape)
        dst_elem_off = _ravel_index(dst_coords, dst_shape)
        s_byte = src_elem_off * itemsize
        d_byte = dst_elem_off * itemsize
        dst_buf[d_byte : d_byte + row_bytes] = src_bytes[s_byte : s_byte + row_bytes]


class FSDP2CheckpointerAdapter:
    """DTensor / FSDP2 sharded state-dict adapter with barriered commit hooks and resharding shim."""

    def __init__(
        self,
        config: FSDP2Config,
        *,
        store: Optional[ShardStoreBackend] = None,
        barrier: Optional[BarrierCoordinator] = None,
        on_before_commit: Optional[Callable[[int, dict[str, TensorShardSpec]], None]] = None,
        on_after_commit: Optional[Callable[[int, dict[str, Any]], None]] = None,
        use_native: Optional[bool] = None,
    ) -> None:
        config.validate()
        self.config = config
        self.store: ShardStoreBackend = store if store is not None else InMemoryShardStore()
        self.barrier: BarrierCoordinator = barrier if barrier is not None else InMemoryBarrier()
        self.on_before_commit = on_before_commit
        self.on_after_commit = on_after_commit
        self._use_native = use_native

    @property
    def using_native(self) -> bool:
        return _get_native(self._use_native) is not None

    def compress_shard_delta(
        self,
        dtype: str,
        cur_bytes: bytes,
        base_bytes: Optional[bytes] = None,
        *,
        zstd_level: int = 3,
    ) -> tuple[str, bytes]:
        """Compresses a shard payload (or delta vs `base_bytes`) using native v2 codec when available."""
        native = _get_native(self._use_native)
        norm_dt = _normalize_dtype(dtype)
        if native is not None and norm_dt in _NATIVE_RESHARD_DTYPES:
            enc, blob = native.py_encode_delta_v2(norm_dt, cur_bytes, base_bytes, int(zstd_level))
            return str(enc), bytes(blob)
        import zlib

        if base_bytes is not None and len(base_bytes) == len(cur_bytes):
            diff = bytes(a ^ b for a, b in zip(cur_bytes, base_bytes))
            return "py_xor_zlib", zlib.compress(diff, level=max(0, min(9, int(zstd_level))))
        return "py_raw_zlib", zlib.compress(cur_bytes, level=max(0, min(9, int(zstd_level))))

    def decompress_shard_delta(
        self,
        dtype: str,
        encoding: str,
        compressed: bytes,
        expected_raw_len: int,
        base_bytes: Optional[bytes] = None,
    ) -> bytes:
        """Decompresses a shard payload produced by `compress_shard_delta`."""
        if encoding == "py_raw_zlib":
            import zlib

            return zlib.decompress(compressed)
        if encoding == "py_xor_zlib":
            import zlib

            diff = zlib.decompress(compressed)
            if base_bytes is None:
                raise ValueError("base_bytes required to decode py_xor_zlib delta")
            return bytes(a ^ b for a, b in zip(diff, base_bytes))
        native = _get_native(use_native=True)
        if native is None:
            raise RuntimeError(
                f"native extension `epochfork._native` required to decode '{encoding}'"
            )
        norm_dt = _normalize_dtype(dtype)
        return bytes(
            native.py_decode_delta_v2(norm_dt, encoding, compressed, base_bytes, int(expected_raw_len))
        )

    def extract_sharded_state_dict(
        self,
        model: Any,
        optimizer: Optional[Any] = None,
    ) -> tuple[dict[str, bytes], dict[str, TensorShardSpec], dict[str, Any]]:
        """Extracts local shard bytes and `TensorShardSpec` metadata from FSDP2/DTensor state."""
        check_failpoint("fsdp2.extract.before_capture")

        raw_model_sd = model.state_dict() if hasattr(model, "state_dict") else dict(model)
        tensors: dict[str, bytes] = {}
        specs: dict[str, TensorShardSpec] = {}
        extra_meta: dict[str, Any] = {}

        def _capture_entry(full_name: str, value: Any) -> None:
            local_val = value.to_local() if hasattr(value, "to_local") else value
            payload, local_shape, dtype_name = _tensor_to_bytes_and_meta(local_val)
            global_shape, local_offsets, placements = _compute_offsets_and_placements(
                value,
                local_shape,
                self.config.rank,
                self.config.world_size,
                self.config.effective_mesh_shape,
            )
            checksum = hashlib.blake2b(payload, digest_size=16).hexdigest()
            tensors[full_name] = payload
            specs[full_name] = TensorShardSpec(
                name=full_name,
                global_shape=global_shape,
                local_shape=local_shape,
                local_offsets=local_offsets,
                dtype=dtype_name,
                placements=placements,
                rank=self.config.rank,
                world_size=self.config.world_size,
                mesh_shape=self.config.effective_mesh_shape,
                nbytes=len(payload),
                checksum=checksum,
            )

        for key, value in raw_model_sd.items():
            _capture_entry(f"model::{key}", value)

        if optimizer is not None:
            opt_sd = optimizer.state_dict() if hasattr(optimizer, "state_dict") else dict(optimizer)
            opt_state = opt_sd.get("state", {})
            opt_scalars: dict[str, dict[str, Any]] = {}
            for pid, pstate in opt_state.items():
                pid_s = str(pid)
                opt_scalars[pid_s] = {}
                for k, v in pstate.items():
                    if isinstance(v, (int, float, bool, str)) or v is None:
                        opt_scalars[pid_s][k] = v
                    else:
                        _capture_entry(f"opt::{pid_s}::{k}", v)
            extra_meta["optimizer_param_groups"] = opt_sd.get("param_groups", [])
            extra_meta["optimizer_scalars"] = opt_scalars

        record_event(
            "fsdp2",
            "extract_sharded_state_dict",
            f"rank={self.config.rank}/{self.config.world_size} tensors={len(tensors)}",
        )
        return tensors, specs, extra_meta

    def save_sharded(
        self,
        step: int,
        model: Any,
        optimizer: Optional[Any] = None,
        *,
        metadata: Optional[Mapping[str, Any]] = None,
        cursor_bytes: Optional[bytes] = None,
    ) -> dict[str, Any]:
        """Captures local FSDP2 shards, writes to store, synchronizes on barrier, and commits."""
        check_invariant("fsdp2", step >= 0, f"step must be >= 0, got {step}")
        tensors, specs, extra_meta = self.extract_sharded_state_dict(model, optimizer)
        merged_meta: dict[str, Any] = {
            **dict(metadata or {}),
            **extra_meta,
            "run_id": self.config.run_id,
            "branch": self.config.branch,
            "rank": self.config.rank,
            "world_size": self.config.world_size,
            "mesh_shape": list(self.config.effective_mesh_shape),
            "has_cursor": cursor_bytes is not None,
        }

        self.store.write_rank_shard(step, self.config.rank, tensors, specs, merged_meta)

        if self.on_before_commit is not None:
            self.on_before_commit(step, specs)

        check_failpoint("fsdp2.barrier.before_commit")
        self.barrier.wait(
            tag=f"fsdp2:commit:{self.config.run_id}:{step}",
            rank=self.config.rank,
            world_size=self.config.world_size,
            timeout_s=self.config.barrier_timeout_s,
        )

        check_failpoint("fsdp2.commit.before_publish")
        commit_record = self.store.commit_step(
            step,
            self.config.rank,
            {
                "num_tensors": len(specs),
                "total_bytes": sum(s.nbytes for s in specs.values()),
                "world_size": self.config.world_size,
            },
        )
        if self.on_after_commit is not None:
            self.on_after_commit(step, commit_record)

        record_event(
            "fsdp2",
            "save_sharded",
            f"step={step} rank={self.config.rank} bytes={commit_record['total_bytes']}",
        )
        return commit_record

    @staticmethod
    def plan_reshard(
        source_specs_by_rank: Mapping[int, Mapping[str, TensorShardSpec]],
        target_specs: Mapping[str, TensorShardSpec],
    ) -> dict[str, list[ReshardCopyOp]]:
        """Computes deterministic N-D slice intersections from source rank shards to target specs."""
        plan: dict[str, list[ReshardCopyOp]] = {}
        for name, dst_spec in target_specs.items():
            ops: list[ReshardCopyOp] = []
            dst_ranges = [
                (off, off + length)
                for off, length in zip(dst_spec.local_offsets, dst_spec.local_shape)
            ]
            covered_elems = 0
            target_elems = math.prod(dst_spec.local_shape) if dst_spec.local_shape else 1
            seen_regions: set[tuple[tuple[int, int], ...]] = set()

            for src_rank in sorted(source_specs_by_rank.keys()):
                src_spec = source_specs_by_rank[src_rank].get(name)
                if src_spec is None:
                    continue
                check_invariant(
                    "fsdp2",
                    src_spec.global_shape == dst_spec.global_shape,
                    f"global_shape mismatch for {name}: {src_spec.global_shape} vs {dst_spec.global_shape}",
                )
                src_ranges = [
                    (off, off + length)
                    for off, length in zip(src_spec.local_offsets, src_spec.local_shape)
                ]
                src_slices: list[tuple[int, int]] = []
                dst_slices: list[tuple[int, int]] = []
                global_overlap: list[tuple[int, int]] = []
                overlaps = True
                for (s_lo, s_hi), (d_lo, d_hi) in zip(src_ranges, dst_ranges):
                    lo = max(s_lo, d_lo)
                    hi = min(s_hi, d_hi)
                    if hi <= lo:
                        overlaps = False
                        break
                    global_overlap.append((lo, hi))
                    src_slices.append((lo - s_lo, hi - s_lo))
                    dst_slices.append((lo - d_lo, hi - d_lo))

                if not overlaps:
                    continue
                region_key = tuple(global_overlap)
                if region_key in seen_regions:
                    # Replicated shard already covers this exact region
                    continue
                seen_regions.add(region_key)
                overlap_shape = tuple(hi - lo for lo, hi in global_overlap)
                covered_elems += math.prod(overlap_shape) if overlap_shape else 1
                ops.append(
                    ReshardCopyOp(
                        tensor_name=name,
                        src_rank=src_rank,
                        dst_rank=dst_spec.rank,
                        src_slices=tuple(src_slices),
                        dst_slices=tuple(dst_slices),
                        overlap_shape=overlap_shape,
                    )
                )
                if covered_elems >= target_elems:
                    break
            plan[name] = ops
        return plan

    def load_sharded(
        self,
        step: int,
        model: Any,
        optimizer: Optional[Any] = None,
        *,
        source_ranks: Optional[Sequence[int]] = None,
    ) -> dict[str, Any]:
        """Loads sharded checkpoint into `model`/`optimizer`, resharding across topologies if needed."""
        avail_ranks = (
            list(source_ranks) if source_ranks is not None else self.store.list_ranks_for_step(step)
        )
        check_invariant(
            "fsdp2",
            len(avail_ranks) > 0,
            f"no source shards found for step={step}",
        )

        # Inspect target model/optimizer shard layout
        _, target_specs, _ = self.extract_sharded_state_dict(model, optimizer)

        # Load source rank shards and validate checksums
        src_bytes_by_rank: dict[int, dict[str, bytes]] = {}
        src_specs_by_rank: dict[int, dict[str, TensorShardSpec]] = {}
        first_meta: dict[str, Any] = {}
        for r in avail_ranks:
            raw_tensors, raw_specs, meta = self.store.read_rank_shard(step, r)
            for tname, payload in raw_tensors.items():
                expected = raw_specs[tname].checksum
                actual = hashlib.blake2b(payload, digest_size=16).hexdigest()
                check_invariant(
                    "fsdp2",
                    actual == expected,
                    f"checksum mismatch on step={step} rank={r} tensor={tname}",
                )
            src_bytes_by_rank[r] = raw_tensors
            src_specs_by_rank[r] = raw_specs
            if not first_meta:
                first_meta = meta

        plan = self.plan_reshard(src_specs_by_rank, target_specs)
        rebuilt_bytes: dict[str, bytes] = {}
        total_ops = 0
        native = _get_native(self._use_native)
        used_native_reshard = False

        for name, dst_spec in target_specs.items():
            ops = plan.get(name, [])
            if self.config.strict_reshard:
                check_invariant(
                    "fsdp2",
                    len(ops) > 0,
                    f"reshard plan found no source coverage for target tensor '{name}'",
                )
            if (
                native is not None
                and ops
                and dst_spec.nbytes > 0
                and dst_spec.dtype in _NATIVE_RESHARD_DTYPES
            ):
                seen_src_ranks: set[int] = set()
                native_src_shards: list[tuple[list[int], list[int], bytes]] = []
                for op in ops:
                    check_failpoint("fsdp2.reshard.copy")
                    if op.src_rank not in seen_src_ranks:
                        seen_src_ranks.add(op.src_rank)
                        src_spec = src_specs_by_rank[op.src_rank][name]
                        native_src_shards.append(
                            (
                                list(src_spec.local_offsets),
                                list(src_spec.local_shape),
                                src_bytes_by_rank[op.src_rank][name],
                            )
                        )
                    total_ops += 1
                res_list = native.py_execute_reshard_bytes(
                    name,
                    list(dst_spec.global_shape),
                    dst_spec.dtype,
                    native_src_shards,
                    [(list(dst_spec.local_offsets), list(dst_spec.local_shape))],
                )
                rebuilt_bytes[name] = bytes(res_list[0])
                used_native_reshard = True
            else:
                _, itemsize = _DTYPE_STRUCT.get(dst_spec.dtype, ("f", 4))
                dst_buf = bytearray(dst_spec.nbytes)
                for op in ops:
                    check_failpoint("fsdp2.reshard.copy")
                    src_spec = src_specs_by_rank[op.src_rank][name]
                    src_raw = src_bytes_by_rank[op.src_rank][name]
                    _copy_nd_slice_bytes(
                        src_raw,
                        src_spec.local_shape,
                        op.src_slices,
                        dst_buf,
                        dst_spec.local_shape,
                        op.dst_slices,
                        itemsize,
                    )
                    total_ops += 1
                rebuilt_bytes[name] = bytes(dst_buf)

        # Apply reconstructed local shards into model and optional optimizer
        model_sd = model.state_dict() if hasattr(model, "state_dict") else dict(model)
        updated_model_sd: dict[str, Any] = {}
        for key, orig_val in model_sd.items():
            full_name = f"model::{key}"
            spec = target_specs[full_name]
            local_template = orig_val.to_local() if hasattr(orig_val, "to_local") else orig_val
            restored_local = _bytes_to_like(
                rebuilt_bytes[full_name], spec.local_shape, spec.dtype, local_template
            )
            if hasattr(orig_val, "replace_local"):
                updated_model_sd[key] = orig_val.replace_local(restored_local)
            else:
                updated_model_sd[key] = restored_local

        if hasattr(model, "load_state_dict"):
            model.load_state_dict(updated_model_sd)
        elif isinstance(model, dict):
            model.update(updated_model_sd)

        if optimizer is not None:
            opt_sd = optimizer.state_dict() if hasattr(optimizer, "state_dict") else dict(optimizer)
            new_state: dict[Any, dict[str, Any]] = {}
            saved_scalars = first_meta.get("optimizer_scalars", {})
            for pid, pstate in opt_sd.get("state", {}).items():
                pid_s = str(pid)
                entry: dict[str, Any] = dict(saved_scalars.get(pid_s, {}))
                for k, orig_v in pstate.items():
                    full_name = f"opt::{pid_s}::{k}"
                    if full_name in rebuilt_bytes:
                        spec = target_specs[full_name]
                        tmpl = orig_v.to_local() if hasattr(orig_v, "to_local") else orig_v
                        restored_v = _bytes_to_like(
                            rebuilt_bytes[full_name], spec.local_shape, spec.dtype, tmpl
                        )
                        entry[k] = (
                            orig_v.replace_local(restored_v)
                            if hasattr(orig_v, "replace_local")
                            else restored_v
                        )
                new_state[pid] = entry
            rebuilt_opt = {
                "state": new_state,
                "param_groups": first_meta.get(
                    "optimizer_param_groups", opt_sd.get("param_groups", [])
                ),
            }
            if hasattr(optimizer, "load_state_dict"):
                optimizer.load_state_dict(rebuilt_opt)
            elif isinstance(optimizer, dict):
                optimizer.update(rebuilt_opt)

        resharded = len(avail_ranks) != self.config.world_size
        record_event(
            "fsdp2",
            "load_sharded",
            f"step={step} rank={self.config.rank} src_ranks={len(avail_ranks)} resharded={resharded} ops={total_ops}",
        )
        return {
            "step": step,
            "rank": self.config.rank,
            "source_world_size": len(avail_ranks),
            "target_world_size": self.config.world_size,
            "resharded": resharded,
            "copy_ops": total_ops,
            "used_native_reshard": used_native_reshard,
        }
