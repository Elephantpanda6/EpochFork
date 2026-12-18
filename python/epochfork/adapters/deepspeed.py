"""DeepSpeed ZeRO-1/2/3 partitioned optimizer & parameter capture/restore shim for EpochFork."""

from __future__ import annotations

import hashlib
import struct
import sys
import threading
from dataclasses import dataclass
from typing import Any, Mapping, Optional, Protocol

from epochfork.adapters import _get_native
from epochfork.debug import check_failpoint, check_invariant, record_event

__all__ = [
    "DeepSpeedZeroConfig",
    "ZeroPartitionMeta",
    "ZeroCheckpointStore",
    "InMemoryZeroStore",
    "DeepSpeedZeroAdapter",
]


@dataclass
class DeepSpeedZeroConfig:
    """Configuration for `DeepSpeedZeroAdapter`."""

    zero_stage: int = 3  # 1, 2, or 3
    rank: int = 0
    world_size: int = 1
    offload_optimizer: bool = False
    offload_param: bool = False
    gather_16bit_on_save: bool = False
    run_id: str = "deepspeed-run"

    def validate(self) -> None:
        if self.zero_stage not in {1, 2, 3}:
            raise ValueError(f"zero_stage must be 1, 2, or 3, got {self.zero_stage!r}")
        if self.world_size < 1:
            raise ValueError(f"world_size must be >= 1, got {self.world_size}")
        if not (0 <= self.rank < self.world_size):
            raise ValueError(f"rank {self.rank} out of bounds for world_size {self.world_size}")
        if not self.run_id.strip():
            raise ValueError("run_id must be non-empty")


@dataclass(frozen=True)
class ZeroPartitionMeta:
    """Per-rank ZeRO partition metadata enabling world-size-independent restore & consolidation."""

    name: str
    kind: str  # "param" | "optimizer" | "grad"
    rank: int
    world_size: int
    zero_stage: int
    global_numel: int
    partition_offset: int
    partition_numel: int
    dtype: str
    offloaded: bool
    checksum: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "kind": self.kind,
            "rank": self.rank,
            "world_size": self.world_size,
            "zero_stage": self.zero_stage,
            "global_numel": self.global_numel,
            "partition_offset": self.partition_offset,
            "partition_numel": self.partition_numel,
            "dtype": self.dtype,
            "offloaded": self.offloaded,
            "checksum": self.checksum,
        }


class ZeroCheckpointStore(Protocol):
    """Pluggable store persisting per-rank ZeRO partitions."""

    def save_rank_partition(
        self,
        step: int,
        rank: int,
        blobs: Mapping[str, bytes],
        metas: Mapping[str, ZeroPartitionMeta],
        extra_meta: Mapping[str, Any],
    ) -> None: ...

    def load_rank_partition(
        self, step: int, rank: int
    ) -> tuple[dict[str, bytes], dict[str, ZeroPartitionMeta], dict[str, Any]]: ...

    def list_ranks(self, step: int) -> list[int]: ...


class InMemoryZeroStore:
    """Thread-safe in-memory ZeRO partition store with optional native Rust delta compression."""

    def __init__(self, *, use_native: Optional[bool] = None) -> None:
        self._lock = threading.RLock()
        self._use_native = use_native
        self._data: dict[
            int,
            dict[
                int,
                tuple[
                    dict[str, tuple[Optional[str], bytes, int]],
                    dict[str, ZeroPartitionMeta],
                    dict[str, Any],
                ],
            ],
        ] = {}

    @property
    def using_native(self) -> bool:
        return _get_native(self._use_native) is not None

    def save_rank_partition(
        self,
        step: int,
        rank: int,
        blobs: Mapping[str, bytes],
        metas: Mapping[str, ZeroPartitionMeta],
        extra_meta: Mapping[str, Any],
    ) -> None:
        native = _get_native(self._use_native)
        encoded_blobs: dict[str, tuple[Optional[str], bytes, int]] = {}
        for k, v in blobs.items():
            raw = bytes(v)
            if native is not None and len(raw) > 0 and (len(raw) % 4 == 0):
                enc, comp = native.py_encode_delta_v2("fp32", raw, None, 3)
                encoded_blobs[k] = (str(enc), bytes(comp), len(raw))
            else:
                encoded_blobs[k] = (None, raw, len(raw))
        with self._lock:
            self._data.setdefault(step, {})[rank] = (
                encoded_blobs,
                dict(metas),
                dict(extra_meta),
            )

    def load_rank_partition(
        self, step: int, rank: int
    ) -> tuple[dict[str, bytes], dict[str, ZeroPartitionMeta], dict[str, Any]]:
        with self._lock:
            if step not in self._data or rank not in self._data[step]:
                raise KeyError(f"missing ZeRO partition for step={step} rank={rank}")
            encoded_blobs, metas, extra = self._data[step][rank]
            decoded_blobs: dict[str, bytes] = {}
            native: Any = None
            for k, (enc, payload, raw_len) in encoded_blobs.items():
                if enc is not None:
                    if native is None:
                        native = _get_native(use_native=True)
                        if native is None:
                            raise RuntimeError(
                                "native extension `epochfork._native` required to decode ZeRO partition"
                            )
                    decoded_blobs[k] = bytes(
                        native.py_decode_delta_v2("fp32", enc, payload, None, int(raw_len))
                    )
                else:
                    decoded_blobs[k] = payload
            return decoded_blobs, dict(metas), dict(extra)

    def list_ranks(self, step: int) -> list[int]:
        with self._lock:
            return sorted(self._data.get(step, {}).keys())


def _flatten_to_f32_bytes(obj: Any) -> tuple[bytes, int, str]:
    torch_mod = sys.modules.get("torch")
    if torch_mod is not None and isinstance(obj, torch_mod.Tensor):
        t = obj.detach().cpu().to(torch_mod.float32).contiguous().reshape(-1)
        return bytes(t.view(torch_mod.uint8).numpy().tobytes()), int(t.numel()), "float32"
    np_mod = sys.modules.get("numpy")
    if np_mod is not None and isinstance(obj, np_mod.ndarray):
        arr = np_mod.ascontiguousarray(obj, dtype=np_mod.float32).reshape(-1)
        return arr.tobytes(), int(arr.size), "float32"
    if isinstance(obj, (bytes, bytearray, memoryview)):
        raw = bytes(obj)
        return raw, len(raw) // 4, "float32"
    vals = [float(x) for x in obj]
    return (struct.pack(f"<{len(vals)}f", *vals) if vals else b""), len(vals), "float32"


def _f32_bytes_to_list(raw: bytes) -> list[float]:
    count = len(raw) // 4
    return list(struct.unpack(f"<{count}f", raw)) if count else []


def _partition_bounds(global_numel: int, rank: int, world_size: int) -> tuple[int, int]:
    """Computes even contiguous partition `(offset, count)` for `rank` out of `world_size`."""
    base = global_numel // world_size
    rem = global_numel % world_size
    offset = rank * base + min(rank, rem)
    count = base + (1 if rank < rem else 0)
    return offset, count


class DeepSpeedZeroAdapter:
    """ZeRO-1/2/3 partitioned parameter & optimizer checkpoint capture, restore, and consolidation."""

    def __init__(
        self,
        config: DeepSpeedZeroConfig,
        *,
        store: Optional[ZeroCheckpointStore] = None,
        use_native: Optional[bool] = None,
    ) -> None:
        config.validate()
        self.config = config
        self._use_native = use_native
        self.store: ZeroCheckpointStore = (
            store if store is not None else InMemoryZeroStore(use_native=use_native)
        )

    @property
    def using_native(self) -> bool:
        if hasattr(self.store, "using_native"):
            return bool(getattr(self.store, "using_native"))
        return _get_native(self._use_native) is not None

    def _detect_stage(self, engine: Any) -> int:
        if hasattr(engine, "zero_optimization_stage") and callable(engine.zero_optimization_stage):
            return int(engine.zero_optimization_stage())
        return self.config.zero_stage

    def capture_zero_checkpoint(
        self,
        step: int,
        engine: Any,
        *,
        metadata: Optional[Mapping[str, Any]] = None,
    ) -> dict[str, Any]:
        """Captures ZeRO-1/2/3 partitioned parameters, optimizer states, and optional gradients."""
        check_failpoint("deepspeed.zero.before_capture")
        stage = self._detect_stage(engine)
        check_invariant("deepspeed", stage in {1, 2, 3}, f"invalid ZeRO stage: {stage}")

        blobs: dict[str, bytes] = {}
        metas: dict[str, ZeroPartitionMeta] = {}

        # 1. Model parameters (partitioned across ranks in ZeRO-3, replicated in ZeRO-1/2)
        if hasattr(engine, "param_partitions"):
            raw_params = dict(engine.param_partitions)
        elif hasattr(engine, "module") and hasattr(engine.module, "state_dict"):
            raw_params = dict(engine.module.state_dict())
        elif isinstance(engine, Mapping):
            raw_params = dict(engine.get("params", {}))
        else:
            raw_params = {}

        global_param_sizes: Mapping[str, int] = getattr(
            engine,
            "global_param_sizes",
            engine.get("global_param_sizes", {}) if isinstance(engine, Mapping) else {},
        )
        param_offsets: Mapping[str, int] = getattr(
            engine,
            "param_offsets",
            engine.get("param_offsets", {}) if isinstance(engine, Mapping) else {},
        )

        for pname, pval in raw_params.items():
            raw, local_numel, dtype = _flatten_to_f32_bytes(pval)
            if stage == 3:
                g_numel = int(global_param_sizes.get(pname, local_numel * self.config.world_size))
                p_off = int(
                    param_offsets.get(
                        pname, _partition_bounds(g_numel, self.config.rank, self.config.world_size)[0]
                    )
                )
            else:
                g_numel = local_numel
                p_off = 0
            key = f"param::{pname}"
            blobs[key] = raw
            metas[key] = ZeroPartitionMeta(
                name=key,
                kind="param",
                rank=self.config.rank,
                world_size=self.config.world_size,
                zero_stage=stage,
                global_numel=g_numel,
                partition_offset=p_off,
                partition_numel=local_numel,
                dtype=dtype,
                offloaded=self.config.offload_param,
                checksum=hashlib.blake2b(raw, digest_size=16).hexdigest(),
            )

        # 2. Partitioned optimizer states (all ZeRO stages 1/2/3 partition optimizer states)
        if hasattr(engine, "optimizer_partitions"):
            raw_opt = dict(engine.optimizer_partitions)
        elif hasattr(engine, "optimizer") and hasattr(engine.optimizer, "state_dict"):
            raw_opt = dict(engine.optimizer.state_dict())
        elif isinstance(engine, Mapping):
            raw_opt = dict(engine.get("optimizer", {}))
        else:
            raw_opt = {}

        global_opt_sizes: Mapping[str, int] = getattr(
            engine,
            "global_opt_sizes",
            engine.get("global_opt_sizes", {}) if isinstance(engine, Mapping) else {},
        )
        opt_offsets: Mapping[str, int] = getattr(
            engine,
            "opt_offsets",
            engine.get("opt_offsets", {}) if isinstance(engine, Mapping) else {},
        )

        for oname, oval in raw_opt.items():
            raw, local_numel, dtype = _flatten_to_f32_bytes(oval)
            g_numel = int(global_opt_sizes.get(oname, local_numel * self.config.world_size))
            o_off = int(
                opt_offsets.get(
                    oname, _partition_bounds(g_numel, self.config.rank, self.config.world_size)[0]
                )
            )
            key = f"opt::{oname}"
            blobs[key] = raw
            metas[key] = ZeroPartitionMeta(
                name=key,
                kind="optimizer",
                rank=self.config.rank,
                world_size=self.config.world_size,
                zero_stage=stage,
                global_numel=g_numel,
                partition_offset=o_off,
                partition_numel=local_numel,
                dtype=dtype,
                offloaded=self.config.offload_optimizer,
                checksum=hashlib.blake2b(raw, digest_size=16).hexdigest(),
            )

        # 3. Partitioned gradients (ZeRO-2/3)
        raw_grads: Mapping[str, Any] = (
            dict(engine.grad_partitions)
            if hasattr(engine, "grad_partitions")
            else (dict(engine.get("grads", {})) if isinstance(engine, Mapping) else {})
        )
        if stage >= 2:
            for gname, gval in raw_grads.items():
                raw, local_numel, dtype = _flatten_to_f32_bytes(gval)
                g_numel = local_numel * self.config.world_size
                g_off = _partition_bounds(g_numel, self.config.rank, self.config.world_size)[0]
                key = f"grad::{gname}"
                blobs[key] = raw
                metas[key] = ZeroPartitionMeta(
                    name=key,
                    kind="grad",
                    rank=self.config.rank,
                    world_size=self.config.world_size,
                    zero_stage=stage,
                    global_numel=g_numel,
                    partition_offset=g_off,
                    partition_numel=local_numel,
                    dtype=dtype,
                    offloaded=False,
                    checksum=hashlib.blake2b(raw, digest_size=16).hexdigest(),
                )

        extra_meta = {
            "run_id": self.config.run_id,
            "zero_stage": stage,
            "rank": self.config.rank,
            "world_size": self.config.world_size,
            **dict(metadata or {}),
        }
        self.store.save_rank_partition(step, self.config.rank, blobs, metas, extra_meta)

        total_bytes = sum(len(b) for b in blobs.values())
        record_event(
            "deepspeed",
            "capture_zero_checkpoint",
            f"step={step} stage={stage} rank={self.config.rank}/{self.config.world_size} bytes={total_bytes}",
        )
        return {
            "step": step,
            "zero_stage": stage,
            "rank": self.config.rank,
            "entries": len(blobs),
            "total_bytes": total_bytes,
        }

    def _assemble_global_buffers(
        self, step: int
    ) -> tuple[dict[str, list[float]], dict[str, ZeroPartitionMeta], int]:
        ranks = self.store.list_ranks(step)
        check_invariant("deepspeed", len(ranks) > 0, f"no ZeRO partitions saved for step={step}")

        pieces: dict[str, list[tuple[int, list[float], ZeroPartitionMeta]]] = {}
        first_metas: dict[str, ZeroPartitionMeta] = {}
        saved_world_size = len(ranks)

        for r in ranks:
            blobs, metas, _extra = self.store.load_rank_partition(step, r)
            for key, raw in blobs.items():
                meta = metas[key]
                actual = hashlib.blake2b(raw, digest_size=16).hexdigest()
                check_invariant(
                    "deepspeed",
                    actual == meta.checksum,
                    f"checksum mismatch on step={step} rank={r} key={key}",
                )
                first_metas.setdefault(key, meta)
                pieces.setdefault(key, []).append(
                    (meta.partition_offset, _f32_bytes_to_list(raw), meta)
                )

        assembled: dict[str, list[float]] = {}
        for key, part_list in pieces.items():
            sample_meta = first_metas[key]
            if sample_meta.kind == "param" and sample_meta.zero_stage < 3:
                # Replicated across ranks: take rank 0's full copy
                assembled[key] = list(part_list[0][1])
            else:
                full = [0.0] * sample_meta.global_numel
                for offset, vals, _m in sorted(part_list, key=lambda x: x[0]):
                    full[offset : offset + len(vals)] = vals
                assembled[key] = full

        return assembled, first_metas, saved_world_size

    def consolidate_fp32_weights(self, step: int) -> dict[str, list[float]]:
        """Reconstructs full unpartitioned FP32 model parameters from ZeRO-1/2/3 rank shards."""
        assembled, metas, _ = self._assemble_global_buffers(step)
        out = {
            key[len("param::") :]: vals
            for key, vals in assembled.items()
            if metas[key].kind == "param"
        }
        record_event(
            "deepspeed",
            "consolidate_fp32_weights",
            f"step={step} params={len(out)}",
        )
        return out

    def restore_zero_checkpoint(
        self,
        step: int,
        engine: Any,
    ) -> dict[str, Any]:
        """Restores ZeRO-1/2/3 partitions into `engine`, re-partitioning automatically if world_size changed."""
        check_failpoint("deepspeed.zero.before_restore")
        assembled, metas, saved_world_size = self._assemble_global_buffers(step)

        restored_params: dict[str, list[float]] = {}
        restored_opt: dict[str, list[float]] = {}
        restored_grads: dict[str, list[float]] = {}

        for key, full_vals in assembled.items():
            meta = metas[key]
            if meta.kind == "param":
                pname = key[len("param::") :]
                if meta.zero_stage == 3:
                    off, cnt = _partition_bounds(len(full_vals), self.config.rank, self.config.world_size)
                    restored_params[pname] = full_vals[off : off + cnt]
                else:
                    restored_params[pname] = list(full_vals)
            elif meta.kind == "optimizer":
                oname = key[len("opt::") :]
                off, cnt = _partition_bounds(len(full_vals), self.config.rank, self.config.world_size)
                restored_opt[oname] = full_vals[off : off + cnt]
            elif meta.kind == "grad":
                gname = key[len("grad::") :]
                off, cnt = _partition_bounds(len(full_vals), self.config.rank, self.config.world_size)
                restored_grads[gname] = full_vals[off : off + cnt]

        if hasattr(engine, "load_zero_partitions"):
            engine.load_zero_partitions(
                params=restored_params,
                optimizer=restored_opt,
                grads=restored_grads,
            )
        elif isinstance(engine, dict):
            engine["params"] = restored_params
            engine["optimizer"] = restored_opt
            if restored_grads:
                engine["grads"] = restored_grads

        repartitioned = saved_world_size != self.config.world_size
        record_event(
            "deepspeed",
            "restore_zero_checkpoint",
            (
                f"step={step} rank={self.config.rank}/{self.config.world_size} "
                f"saved_world_size={saved_world_size} repartitioned={repartitioned}"
            ),
        )
        return {
            "step": step,
            "rank": self.config.rank,
            "saved_world_size": saved_world_size,
            "target_world_size": self.config.world_size,
            "repartitioned": repartitioned,
            "params_restored": len(restored_params),
            "optimizer_restored": len(restored_opt),
        }
