"""PyTorch Distributed Checkpoint (DCP) StorageWriter & StorageReader adapter.

Routes DCP `SavePlan` / `LoadPlan` tensor slices through EpochFork's delta
checkpointer protocol with deterministic checksum verification and zero hard
dependency on `torch.distributed.checkpoint`.
"""

from __future__ import annotations

import hashlib
import math
import struct
import sys
import threading
import zlib
from dataclasses import dataclass, field
from typing import Any, Mapping, Optional, Protocol, Sequence

from epochfork.adapters import _get_native
from epochfork.debug import check_failpoint, check_invariant, record_event

__all__ = [
    "DcpStorageConfig",
    "WriteItem",
    "WriteResult",
    "ReadItem",
    "DcpMetadata",
    "DeltaStoreBackend",
    "InMemoryDeltaBackend",
    "EpochForkStorageWriter",
    "EpochForkStorageReader",
]


@dataclass
class DcpStorageConfig:
    """Configuration for `EpochForkStorageWriter` and `EpochForkStorageReader`."""

    root_dir: str = ".epochfork_dcp"
    run_id: str = "dcp-run"
    branch: str = "main"
    base_interval: int = 5
    rank: int = 0
    world_size: int = 1
    verify_checksums: bool = True
    delta_enabled: bool = True
    compression_level: int = 3

    def validate(self) -> None:
        if not self.root_dir.strip():
            raise ValueError("root_dir must be non-empty")
        if not self.run_id.strip():
            raise ValueError("run_id must be non-empty")
        if not self.branch.strip():
            raise ValueError("branch must be non-empty")
        if self.base_interval < 1:
            raise ValueError(f"base_interval must be >= 1, got {self.base_interval}")
        if self.world_size < 1:
            raise ValueError(f"world_size must be >= 1, got {self.world_size}")
        if not (0 <= self.rank < self.world_size):
            raise ValueError(f"rank {self.rank} out of bounds for world_size {self.world_size}")
        if not (0 <= self.compression_level <= 9):
            raise ValueError(f"compression_level must be in [0, 9], got {self.compression_level}")


@dataclass(frozen=True)
class WriteItem:
    """DCP-compatible write item representing a tensor shard or byte blob."""

    index_fqn: str
    offset: tuple[int, ...] = ()
    lengths: tuple[int, ...] = ()
    dtype: str = "float32"
    item_type: str = "tensor"  # "tensor" | "bytes"
    storage_key: str = ""

    @property
    def effective_key(self) -> str:
        return self.storage_key or f"{self.index_fqn}@{list(self.offset)}"


@dataclass(frozen=True)
class WriteResult:
    """DCP-compatible write result summarizing delta compression and integrity."""

    index_fqn: str
    size_in_bytes: int
    raw_bytes: int
    storage_key: str
    is_delta: bool
    checksum: str
    storage_data: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class ReadItem:
    """DCP-compatible read item supporting sub-tensor offset/length slices."""

    index_fqn: str
    storage_key: str
    storage_offset: tuple[int, ...] = ()
    dest_offset: tuple[int, ...] = ()
    lengths: tuple[int, ...] = ()
    item_type: str = "tensor"


@dataclass
class DcpMetadata:
    """Global checkpoint metadata written by coordinator on `finish()`."""

    checkpoint_id: str
    step: int
    base_checkpoint_id: Optional[str]
    state_dict_metadata: dict[str, Any] = field(default_factory=dict)
    storage_data: dict[str, Any] = field(default_factory=dict)
    planner_data: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class _StoredDeltaEntry:
    checkpoint_id: str
    storage_key: str
    shape: tuple[int, ...]
    dtype: str
    raw_nbytes: int
    is_delta: bool
    base_checkpoint_id: Optional[str]
    compressed_payload: bytes
    raw_checksum: str
    native_encoding: Optional[str] = None


_NATIVE_CODEC_DTYPES = frozenset(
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


def _xor_bytes(a: bytes, b: bytes) -> bytes:
    return bytes(x ^ y for x, y in zip(a, b))


class DeltaStoreBackend(Protocol):
    """Pluggable delta-encoded tensor storage backend for DCP writer/reader."""

    def put_tensor(
        self,
        checkpoint_id: str,
        storage_key: str,
        raw_bytes: bytes,
        shape: tuple[int, ...],
        dtype: str,
        *,
        base_checkpoint_id: Optional[str],
        compression_level: int,
    ) -> WriteResult: ...

    def get_tensor(
        self,
        checkpoint_id: str,
        storage_key: str,
        *,
        verify_checksum: bool,
    ) -> tuple[bytes, tuple[int, ...], str]: ...

    def put_metadata(self, checkpoint_id: str, metadata: DcpMetadata) -> None: ...

    def get_metadata(self, checkpoint_id: str) -> DcpMetadata: ...

    def list_checkpoints(self) -> list[str]: ...


class InMemoryDeltaBackend:
    """Deterministic in-memory delta backend using native Rust Zstd ordered-float codecs when
    available and falling back to pure-Python XOR + zlib otherwise."""

    def __init__(self, *, use_native: Optional[bool] = None) -> None:
        self._lock = threading.RLock()
        self._entries: dict[str, dict[str, _StoredDeltaEntry]] = {}
        self._metadata: dict[str, DcpMetadata] = {}
        self._use_native = use_native

    @property
    def using_native(self) -> bool:
        return _get_native(self._use_native) is not None

    def put_tensor(
        self,
        checkpoint_id: str,
        storage_key: str,
        raw_bytes: bytes,
        shape: tuple[int, ...],
        dtype: str,
        *,
        base_checkpoint_id: Optional[str],
        compression_level: int,
    ) -> WriteResult:
        raw_checksum = hashlib.blake2b(raw_bytes, digest_size=16).hexdigest()
        native = _get_native(self._use_native)
        with self._lock:
            is_delta = False
            effective_base: Optional[str] = None
            base_raw: Optional[bytes] = None

            if base_checkpoint_id is not None and base_checkpoint_id in self._entries:
                base_entry = self._entries[base_checkpoint_id].get(storage_key)
                if (
                    base_entry is not None
                    and base_entry.shape == shape
                    and base_entry.dtype == dtype
                    and base_entry.raw_nbytes == len(raw_bytes)
                ):
                    base_raw = self._reconstruct_locked(base_checkpoint_id, storage_key)
                    is_delta = True
                    effective_base = base_checkpoint_id

            native_encoding: Optional[str] = None
            if native is not None and dtype in _NATIVE_CODEC_DTYPES:
                enc_name, comp_bytes = native.py_encode_delta_v2(
                    dtype, raw_bytes, base_raw, int(compression_level)
                )
                native_encoding = str(enc_name)
                compressed = bytes(comp_bytes)
            else:
                payload_to_compress = (
                    _xor_bytes(raw_bytes, base_raw) if base_raw is not None else raw_bytes
                )
                compressed = zlib.compress(payload_to_compress, level=compression_level)

            entry = _StoredDeltaEntry(
                checkpoint_id=checkpoint_id,
                storage_key=storage_key,
                shape=shape,
                dtype=dtype,
                raw_nbytes=len(raw_bytes),
                is_delta=is_delta,
                base_checkpoint_id=effective_base,
                compressed_payload=compressed,
                raw_checksum=raw_checksum,
                native_encoding=native_encoding,
            )
            self._entries.setdefault(checkpoint_id, {})[storage_key] = entry
            storage_data: dict[str, Any] = {
                "checkpoint_id": checkpoint_id,
                "shape": list(shape),
                "dtype": dtype,
                "base_checkpoint_id": effective_base,
            }
            if native_encoding is not None:
                storage_data["native_encoding"] = native_encoding
            return WriteResult(
                index_fqn=storage_key.split("@", 1)[0],
                size_in_bytes=len(compressed),
                raw_bytes=len(raw_bytes),
                storage_key=storage_key,
                is_delta=is_delta,
                checksum=raw_checksum,
                storage_data=storage_data,
            )

    def _reconstruct_locked(self, checkpoint_id: str, storage_key: str) -> bytes:
        chain: list[_StoredDeltaEntry] = []
        cur_id: Optional[str] = checkpoint_id
        visited: set[str] = set()
        while cur_id is not None:
            if cur_id in visited:
                raise RuntimeError(f"delta chain cycle detected at checkpoint '{cur_id}'")
            visited.add(cur_id)
            ckpt_map = self._entries.get(cur_id)
            if ckpt_map is None or storage_key not in ckpt_map:
                raise KeyError(f"missing storage_key '{storage_key}' in checkpoint '{cur_id}'")
            entry = ckpt_map[storage_key]
            chain.append(entry)
            if not entry.is_delta:
                break
            cur_id = entry.base_checkpoint_id

        chain.reverse()
        head = chain[0]
        if head.native_encoding is not None:
            native = _get_native(use_native=True)
            if native is None:
                raise RuntimeError(
                    "native extension `epochfork._native` required to decode native delta entry"
                )
            acc = bytes(
                native.py_decode_delta_v2(
                    head.dtype, head.native_encoding, head.compressed_payload, None, head.raw_nbytes
                )
            )
        else:
            acc = zlib.decompress(head.compressed_payload)

        for delta_entry in chain[1:]:
            if delta_entry.native_encoding is not None:
                native = _get_native(use_native=True)
                if native is None:
                    raise RuntimeError(
                        "native extension `epochfork._native` required to decode native delta entry"
                    )
                acc = bytes(
                    native.py_decode_delta_v2(
                        delta_entry.dtype,
                        delta_entry.native_encoding,
                        delta_entry.compressed_payload,
                        acc,
                        delta_entry.raw_nbytes,
                    )
                )
            else:
                diff = zlib.decompress(delta_entry.compressed_payload)
                acc = _xor_bytes(acc, diff)
        return acc

    def get_tensor(
        self,
        checkpoint_id: str,
        storage_key: str,
        *,
        verify_checksum: bool,
    ) -> tuple[bytes, tuple[int, ...], str]:
        with self._lock:
            ckpt_map = self._entries.get(checkpoint_id)
            if ckpt_map is None or storage_key not in ckpt_map:
                raise KeyError(f"missing storage_key '{storage_key}' in checkpoint '{checkpoint_id}'")
            entry = ckpt_map[storage_key]
            raw = self._reconstruct_locked(checkpoint_id, storage_key)
            if verify_checksum:
                actual = hashlib.blake2b(raw, digest_size=16).hexdigest()
                check_invariant(
                    "dcp",
                    actual == entry.raw_checksum,
                    f"checksum mismatch for {checkpoint_id}/{storage_key}: {actual} != {entry.raw_checksum}",
                )
            return raw, entry.shape, entry.dtype

    def put_metadata(self, checkpoint_id: str, metadata: DcpMetadata) -> None:
        with self._lock:
            self._metadata[checkpoint_id] = metadata

    def get_metadata(self, checkpoint_id: str) -> DcpMetadata:
        with self._lock:
            if checkpoint_id not in self._metadata:
                raise KeyError(f"missing DCP metadata for checkpoint '{checkpoint_id}'")
            return self._metadata[checkpoint_id]

    def list_checkpoints(self) -> list[str]:
        with self._lock:
            return sorted(self._metadata.keys())


def _serialize_item_payload(payload: Any) -> tuple[bytes, tuple[int, ...], str]:
    torch_mod = sys.modules.get("torch")
    if torch_mod is not None and isinstance(payload, torch_mod.Tensor):
        t = payload.detach().cpu().contiguous()
        if t.numel() == 0:
            raw = b""
        else:
            raw = bytes(t.reshape(-1).view(torch_mod.uint8).numpy().tobytes())
        return raw, tuple(int(d) for d in t.shape), str(t.dtype).replace("torch.", "")

    np_mod = sys.modules.get("numpy")
    if np_mod is not None and isinstance(payload, np_mod.ndarray):
        arr = np_mod.ascontiguousarray(payload)
        return arr.tobytes(), tuple(int(d) for d in arr.shape), str(arr.dtype)

    if isinstance(payload, (bytes, bytearray, memoryview)):
        b = bytes(payload)
        return b, (len(b),), "uint8"

    # Python numeric sequence -> float32
    shape: list[int] = []
    cur = payload
    while isinstance(cur, (list, tuple)):
        shape.append(len(cur))
        cur = cur[0] if len(cur) > 0 else None
    flat: list[float] = []

    def _walk(node: Any) -> None:
        if isinstance(node, (list, tuple)):
            for x in node:
                _walk(x)
        else:
            flat.append(float(node))

    _walk(payload)
    raw = struct.pack(f"<{len(flat)}f", *flat) if flat else b""
    return raw, tuple(shape), "float32"


def _itemsize_for_dtype(dtype: str) -> int:
    sizes = {
        "float64": 8,
        "int64": 8,
        "float32": 4,
        "int32": 4,
        "float16": 2,
        "bfloat16": 2,
        "uint8": 1,
    }
    return sizes.get(dtype, 4)


def _slice_raw_tensor(
    raw: bytes,
    shape: tuple[int, ...],
    dtype: str,
    offsets: tuple[int, ...],
    lengths: tuple[int, ...],
) -> bytes:
    """Extracts an N-D sub-tensor slice from contiguous `raw` bytes."""
    if not offsets or not lengths or (all(o == 0 for o in offsets) and lengths == shape):
        return raw
    itemsize = _itemsize_for_dtype(dtype)
    out = bytearray(math.prod(lengths) * itemsize)
    inner = lengths[-1]
    outer_shape = lengths[:-1]
    outer_count = math.prod(outer_shape) if outer_shape else 1
    row_bytes = inner * itemsize

    for outer_i in range(outer_count):
        rem = outer_i
        outer_coords: list[int] = []
        for dim in reversed(outer_shape):
            outer_coords.append(rem % dim)
            rem //= dim
        outer_coords.reverse()

        src_coords = [offsets[d] + outer_coords[d] for d in range(len(outer_coords))] + [offsets[-1]]
        dst_coords = outer_coords + [0]

        src_idx = 0
        for c, dim in zip(src_coords, shape):
            src_idx = src_idx * dim + c
        dst_idx = 0
        for c, dim in zip(dst_coords, lengths):
            dst_idx = dst_idx * dim + c

        s_off = src_idx * itemsize
        d_off = dst_idx * itemsize
        out[d_off : d_off + row_bytes] = raw[s_off : s_off + row_bytes]
    return bytes(out)


class EpochForkStorageWriter:
    """PyTorch DCP-compatible `StorageWriter` routing tensors through EpochFork delta storage."""

    def __init__(
        self,
        config: DcpStorageConfig,
        *,
        backend: Optional[DeltaStoreBackend] = None,
        use_native: Optional[bool] = None,
    ) -> None:
        config.validate()
        self.config = config
        self._use_native = use_native
        self.backend: DeltaStoreBackend = (
            backend if backend is not None else InMemoryDeltaBackend(use_native=use_native)
        )
        self.checkpoint_id: str = f"{config.run_id}:{config.branch}:step-0"
        self.is_coordinator: bool = config.rank == 0
        self._step_counter: int = 0
        self._last_base_checkpoint_id: Optional[str] = None
        self._last_checkpoint_id: Optional[str] = None
        self.total_raw_bytes: int = 0
        self.total_stored_bytes: int = 0

    @property
    def using_native(self) -> bool:
        if hasattr(self.backend, "using_native"):
            return bool(getattr(self.backend, "using_native"))
        return _get_native(self._use_native) is not None

    @classmethod
    def validate_checkpoint_id(cls, checkpoint_id: Any) -> bool:
        return isinstance(checkpoint_id, str) and bool(checkpoint_id.strip())

    def reset(self, checkpoint_id: Optional[str] = None) -> None:
        if checkpoint_id is not None:
            check_invariant(
                "dcp",
                self.validate_checkpoint_id(checkpoint_id),
                f"invalid checkpoint_id: {checkpoint_id!r}",
            )
            self.checkpoint_id = checkpoint_id
        else:
            self._step_counter += 1
            self.checkpoint_id = f"{self.config.run_id}:{self.config.branch}:step-{self._step_counter}"

    def set_up_storage_writer(self, is_coordinator: bool) -> None:
        self.is_coordinator = bool(is_coordinator)

    def prepare_local_plan(self, plan: Any) -> Any:
        return plan

    def prepare_global_plan(self, plans: Sequence[Any]) -> list[Any]:
        return list(plans)

    def _select_base_checkpoint_id(self) -> Optional[str]:
        if not self.config.delta_enabled:
            return None
        if self._last_checkpoint_id is None:
            return None
        if self._step_counter % self.config.base_interval == 0:
            return None
        return self._last_checkpoint_id

    def write_data(
        self,
        plan: Any,
        planner: Any,
        *,
        step: Optional[int] = None,
    ) -> list[WriteResult]:
        """Executes a DCP `SavePlan`, routing every tensor through the EpochFork delta backend."""
        check_failpoint("dcp.writer.before_write")
        if step is not None:
            self._step_counter = int(step)
        items: Sequence[Any] = getattr(plan, "items", plan)
        base_ckpt = self._select_base_checkpoint_id()
        results: list[WriteResult] = []

        for item in items:
            if isinstance(item, WriteItem):
                storage_key = item.effective_key
                fqn = item.index_fqn
            else:
                fqn = str(getattr(getattr(item, "index", None), "fqn", str(item)))
                offset = tuple(getattr(getattr(item, "index", None), "offset", ()) or ())
                storage_key = f"{fqn}@{list(offset)}"

            if hasattr(planner, "resolve_data"):
                payload = planner.resolve_data(item)
            elif isinstance(planner, Mapping):
                payload = planner[fqn]
            else:
                raise TypeError("planner must expose `resolve_data(item)` or be a Mapping")

            raw, shape, dtype = _serialize_item_payload(payload)
            res = self.backend.put_tensor(
                self.checkpoint_id,
                storage_key,
                raw,
                shape,
                dtype,
                base_checkpoint_id=base_ckpt,
                compression_level=self.config.compression_level,
            )
            self.total_raw_bytes += res.raw_bytes
            self.total_stored_bytes += res.size_in_bytes
            results.append(res)

        record_event(
            "dcp",
            "write_data",
            f"ckpt={self.checkpoint_id} items={len(results)} base={base_ckpt}",
        )
        return results

    def finish(
        self,
        metadata: Optional[Mapping[str, Any]],
        results: Sequence[Sequence[WriteResult]],
    ) -> DcpMetadata:
        """Finalizes checkpoint metadata publication across all ranks."""
        check_failpoint("dcp.writer.before_finish")
        flat_results = [r for rank_res in results for r in rank_res]
        storage_data = {r.storage_key: r.storage_data for r in flat_results}
        base_id = next(
            (r.storage_data.get("base_checkpoint_id") for r in flat_results if r.is_delta),
            None,
        )
        meta = DcpMetadata(
            checkpoint_id=self.checkpoint_id,
            step=self._step_counter,
            base_checkpoint_id=base_id,
            state_dict_metadata=dict(metadata or {}),
            storage_data=storage_data,
        )
        if self.is_coordinator:
            self.backend.put_metadata(self.checkpoint_id, meta)
        self._last_checkpoint_id = self.checkpoint_id
        if base_id is None:
            self._last_base_checkpoint_id = self.checkpoint_id
        record_event(
            "dcp",
            "finish",
            f"ckpt={self.checkpoint_id} entries={len(storage_data)} base={base_id}",
        )
        return meta


class EpochForkStorageReader:
    """PyTorch DCP-compatible `StorageReader` reconstructing delta-encoded tensors & slices."""

    def __init__(
        self,
        config: DcpStorageConfig,
        *,
        backend: Optional[DeltaStoreBackend] = None,
        use_native: Optional[bool] = None,
    ) -> None:
        config.validate()
        self.config = config
        self._use_native = use_native
        self.backend: DeltaStoreBackend = (
            backend if backend is not None else InMemoryDeltaBackend(use_native=use_native)
        )
        self.checkpoint_id: str = f"{config.run_id}:{config.branch}:step-0"
        self.is_coordinator: bool = config.rank == 0
        self.metadata: Optional[DcpMetadata] = None

    @property
    def using_native(self) -> bool:
        if hasattr(self.backend, "using_native"):
            return bool(getattr(self.backend, "using_native"))
        return _get_native(self._use_native) is not None

    @classmethod
    def validate_checkpoint_id(cls, checkpoint_id: Any) -> bool:
        return isinstance(checkpoint_id, str) and bool(checkpoint_id.strip())

    def reset(self, checkpoint_id: Optional[str] = None) -> None:
        if checkpoint_id is not None:
            check_invariant(
                "dcp",
                self.validate_checkpoint_id(checkpoint_id),
                f"invalid checkpoint_id: {checkpoint_id!r}",
            )
            self.checkpoint_id = checkpoint_id

    def read_metadata(self) -> DcpMetadata:
        self.metadata = self.backend.get_metadata(self.checkpoint_id)
        return self.metadata

    def set_up_storage_reader(self, metadata: DcpMetadata, is_coordinator: bool) -> None:
        self.metadata = metadata
        self.is_coordinator = bool(is_coordinator)

    def prepare_local_plan(self, plan: Any) -> Any:
        return plan

    def prepare_global_plan(self, plans: Sequence[Any]) -> list[Any]:
        return list(plans)

    def read_data(self, plan: Any, planner: Any) -> dict[str, bytes]:
        """Executes a DCP `LoadPlan`, reconstructing full or sliced tensors with checksum validation."""
        check_failpoint("dcp.reader.before_read")
        items: Sequence[Any] = getattr(plan, "items", plan)
        loaded: dict[str, bytes] = {}

        for item in items:
            if isinstance(item, ReadItem):
                storage_key = item.storage_key
                fqn = item.index_fqn
                s_off = item.storage_offset
                lengths = item.lengths
            else:
                fqn = str(getattr(getattr(item, "dest_index", None), "fqn", str(item)))
                storage_key = str(getattr(item, "storage_key", f"{fqn}@[]"))
                s_off = tuple(getattr(item, "storage_offsets", ()) or ())
                lengths = tuple(getattr(item, "lengths", ()) or ())

            raw, shape, dtype = self.backend.get_tensor(
                self.checkpoint_id,
                storage_key,
                verify_checksum=self.config.verify_checksums,
            )
            sliced = _slice_raw_tensor(raw, shape, dtype, s_off, lengths)
            loaded[fqn] = sliced

            if hasattr(planner, "commit_tensor"):
                planner.commit_tensor(item, sliced)
            elif isinstance(planner, dict):
                planner[fqn] = sliced

        record_event(
            "dcp",
            "read_data",
            f"ckpt={self.checkpoint_id} items={len(loaded)}",
        )
        return loaded
