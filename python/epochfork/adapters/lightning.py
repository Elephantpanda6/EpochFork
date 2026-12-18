"""PyTorch Lightning CheckpointIO and Callback adapter with preemption flush & lineage logging."""

from __future__ import annotations

import copy
import hashlib
import json
import math
import struct
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Mapping, Optional, Protocol, Sequence, Union

from epochfork.adapters import _get_native
from epochfork.adapters.torchtitan import OnlineMadWatchdog, SpikeEvent
from epochfork.debug import check_failpoint, check_invariant, record_event

__all__ = [
    "LightningAdapterConfig",
    "LightningStoreBackend",
    "InMemoryLightningStore",
    "EpochForkLightningCheckpointIO",
    "EpochForkLightningCallback",
]


@dataclass
class LightningAdapterConfig:
    """Configuration for `EpochForkLightningCheckpointIO` and `EpochForkLightningCallback`."""

    run_id: str = "lightning-run"
    branch: str = "main"
    preemption_flush: bool = True
    log_lineage: bool = True
    spike_sigma: float = 4.5
    mad_warmup: int = 8
    mad_window: int = 64
    verify_checksums: bool = True

    def validate(self) -> None:
        if not self.run_id.strip():
            raise ValueError("run_id must be non-empty")
        if not self.branch.strip():
            raise ValueError("branch must be non-empty")
        if not math.isfinite(self.spike_sigma) or self.spike_sigma <= 0.0:
            raise ValueError(f"spike_sigma must be finite and > 0, got {self.spike_sigma}")
        if self.mad_warmup < 2:
            raise ValueError(f"mad_warmup must be >= 2, got {self.mad_warmup}")
        if self.mad_window < self.mad_warmup:
            raise ValueError(
                f"mad_window ({self.mad_window}) must be >= mad_warmup ({self.mad_warmup})"
            )


class LightningStoreBackend(Protocol):
    """Pluggable storage backend for `EpochForkLightningCheckpointIO`."""

    def write(self, path_key: str, checkpoint: Mapping[str, Any], storage_options: Optional[Mapping[str, Any]]) -> str: ...

    def read(self, path_key: str, *, verify_checksum: bool) -> dict[str, Any]: ...

    def remove(self, path_key: str) -> None: ...

    def flush(self) -> int: ...

    def list_keys(self) -> list[str]: ...


_ST_DTYPE_TO_TOKEN: dict[str, str] = {
    "bf16": "BF16",
    "bfloat16": "BF16",
    "fp16": "F16",
    "float16": "F16",
    "f16": "F16",
    "fp32": "F32",
    "float32": "F32",
    "f32": "F32",
    "fp8_e4m3": "F8_E4M3",
    "f8_e4m3": "F8_E4M3",
    "fp8_e5m2": "F8_E5M2",
    "f8_e5m2": "F8_E5M2",
    "int8": "I8",
    "i8": "I8",
    "u8": "U8",
    "uint8": "U8",
}
_ST_TOKEN_TO_DTYPE: dict[str, str] = {
    "BF16": "bf16",
    "F16": "fp16",
    "F32": "fp32",
    "F8_E4M3": "fp8_e4m3",
    "F8_E5M2": "fp8_e5m2",
    "I8": "int8",
    "U8": "u8",
}


class InMemoryLightningStore:
    """Deterministic thread-safe in-memory checkpoint store with optional native delta compression."""

    def __init__(self, *, use_native: Optional[bool] = None) -> None:
        self._lock = threading.RLock()
        self._use_native = use_native
        self._entries: dict[
            str, tuple[dict[str, Any], str, dict[str, tuple[str, bytes, int]]]
        ] = {}
        self.flush_count: int = 0

    @property
    def using_native(self) -> bool:
        return _get_native(self._use_native) is not None

    @staticmethod
    def _digest(obj: Mapping[str, Any]) -> str:
        encoded = repr(sorted((str(k), repr(v)) for k, v in obj.items())).encode("utf-8")
        return hashlib.blake2b(encoded, digest_size=16).hexdigest()

    def write(
        self,
        path_key: str,
        checkpoint: Mapping[str, Any],
        storage_options: Optional[Mapping[str, Any]],
    ) -> str:
        snap = copy.deepcopy(dict(checkpoint))
        if storage_options:
            snap["_epochfork_storage_options"] = copy.deepcopy(dict(storage_options))
        checksum = self._digest(snap)
        compressed_blobs: dict[str, tuple[str, bytes, int]] = {}
        native = _get_native(self._use_native)
        if native is not None and isinstance(snap.get("state_dict"), dict):
            sd = snap["state_dict"]
            for k, v in list(sd.items()):
                if isinstance(v, (bytes, bytearray)) and len(v) > 0:
                    raw = bytes(v)
                    enc, comp = native.py_encode_delta_v2("u8", raw, None, 3)
                    compressed_blobs[str(k)] = (str(enc), bytes(comp), len(raw))
                    sd[k] = None
        with self._lock:
            self._entries[path_key] = (snap, checksum, compressed_blobs)
        return checksum

    def read(self, path_key: str, *, verify_checksum: bool) -> dict[str, Any]:
        with self._lock:
            if path_key not in self._entries:
                raise FileNotFoundError(f"checkpoint not found: {path_key}")
            snap_stored, expected, compressed_blobs = self._entries[path_key]
            snap = copy.deepcopy(snap_stored)
            if compressed_blobs and isinstance(snap.get("state_dict"), dict):
                native = _get_native(use_native=True)
                if native is None:
                    raise RuntimeError(
                        "native extension `epochfork._native` required to decode Lightning blob"
                    )
                sd = snap["state_dict"]
                for k, (enc, comp, raw_len) in compressed_blobs.items():
                    sd[k] = bytes(native.py_decode_delta_v2("u8", enc, comp, None, int(raw_len)))
            if verify_checksum:
                actual = self._digest(snap)
                check_invariant(
                    "lightning",
                    actual == expected,
                    f"checkpoint integrity check failed for {path_key}",
                )
            return snap

    def remove(self, path_key: str) -> None:
        with self._lock:
            self._entries.pop(path_key, None)

    def flush(self) -> int:
        with self._lock:
            self.flush_count += 1
            return self.flush_count

    def list_keys(self) -> list[str]:
        with self._lock:
            return sorted(self._entries.keys())


class EpochForkLightningCheckpointIO:
    """PyTorch Lightning `CheckpointIO` plugin routing saves/loads through EpochFork."""

    def __init__(
        self,
        config: Optional[LightningAdapterConfig] = None,
        *,
        store: Optional[LightningStoreBackend] = None,
        use_native: Optional[bool] = None,
    ) -> None:
        self.config = config if config is not None else LightningAdapterConfig()
        self.config.validate()
        self._use_native = use_native
        self.store: LightningStoreBackend = (
            store if store is not None else InMemoryLightningStore(use_native=use_native)
        )
        self.preemption_requested: bool = False
        self.saved_paths: list[str] = []
        self.teardown_called: bool = False

    @property
    def using_native(self) -> bool:
        if hasattr(self.store, "using_native"):
            return bool(getattr(self.store, "using_native"))
        return _get_native(self._use_native) is not None

    def save_safetensors(
        self,
        path: Union[str, Path],
        tensors: Sequence[tuple[str, str, Sequence[int], bytes]],
        *,
        metadata: Optional[Mapping[str, str]] = None,
    ) -> None:
        """Writes tensors to SafeTensors v1 format using Rust `py_write_safetensors` when available."""
        dest = Path(path)
        native = _get_native(self._use_native)
        meta_pairs = [(str(k), str(v)) for k, v in (metadata or {}).items()]
        if native is not None:
            specs = [
                (str(name), str(dtype), [int(d) for d in shape], bytes(raw))
                for name, dtype, shape, raw in tensors
            ]
            native.py_write_safetensors(str(dest), specs, meta_pairs or None)
            return

        # Pure-Python SafeTensors v1 fallback
        header: dict[str, Any] = {}
        if meta_pairs:
            header["__metadata__"] = dict(meta_pairs)
        offset = 0
        payload_chunks: list[bytes] = []
        for name, dtype, shape, raw in tensors:
            raw_b = bytes(raw)
            token = _ST_DTYPE_TO_TOKEN.get(str(dtype).strip().lower())
            if token is None:
                raise ValueError(f"unsupported SafeTensors dtype '{dtype}'")
            end = offset + len(raw_b)
            header[str(name)] = {
                "dtype": token,
                "shape": [int(d) for d in shape],
                "data_offsets": [offset, end],
            }
            payload_chunks.append(raw_b)
            offset = end
        header_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
        dest.parent.mkdir(parents=True, exist_ok=True)
        with dest.open("wb") as f:
            f.write(struct.pack("<Q", len(header_bytes)))
            f.write(header_bytes)
            for chunk in payload_chunks:
                f.write(chunk)

    def load_safetensors(self, path: Union[str, Path]) -> dict[str, Any]:
        """Reads SafeTensors v1 file using Rust `py_read_safetensors` when available."""
        src = Path(path)
        native = _get_native(self._use_native)
        if native is not None:
            raw_out = native.py_read_safetensors(str(src))
            return {
                "metadata": dict(raw_out["metadata"]),
                "tensors": {
                    k: {
                        "dtype": str(v["dtype"]),
                        "shape": list(v["shape"]),
                        "bytes": bytes(v["bytes"]),
                    }
                    for k, v in raw_out["tensors"].items()
                },
            }

        data = src.read_bytes()
        (header_len,) = struct.unpack_from("<Q", data, 0)
        header = json.loads(data[8 : 8 + header_len].decode("utf-8"))
        base_off = 8 + header_len
        meta = dict(header.pop("__metadata__", {}))
        tensors_out: dict[str, dict[str, Any]] = {}
        for name, info in header.items():
            start, end = info["data_offsets"]
            tensors_out[name] = {
                "dtype": _ST_TOKEN_TO_DTYPE.get(info["dtype"], info["dtype"].lower()),
                "shape": list(info["shape"]),
                "bytes": data[base_off + start : base_off + end],
            }
        return {"metadata": meta, "tensors": tensors_out}

    def save_checkpoint(
        self,
        checkpoint: dict[str, Any],
        path: Union[str, Path],
        storage_options: Optional[Any] = None,
    ) -> str:
        """Saves a Lightning checkpoint dictionary via EpochFork storage backend."""
        check_failpoint("lightning.ckpt_io.before_save")
        path_key = str(path)
        opts = dict(storage_options) if isinstance(storage_options, Mapping) else {}
        opts.setdefault("run_id", self.config.run_id)
        opts.setdefault("branch", self.config.branch)
        checksum = self.store.write(path_key, checkpoint, opts)
        self.saved_paths.append(path_key)
        record_event(
            "lightning",
            "save_checkpoint",
            f"path={path_key} checksum={checksum[:12]}",
        )
        return checksum

    def load_checkpoint(
        self,
        path: Union[str, Path],
        map_location: Optional[Any] = None,
        weights_only: Optional[bool] = None,
    ) -> dict[str, Any]:
        """Loads and verifies a Lightning checkpoint dictionary."""
        check_failpoint("lightning.ckpt_io.before_load")
        path_key = str(path)
        ckpt = self.store.read(path_key, verify_checksum=self.config.verify_checksums)
        record_event("lightning", "load_checkpoint", f"path={path_key}")
        return ckpt

    def remove_checkpoint(self, path: Union[str, Path]) -> None:
        path_key = str(path)
        self.store.remove(path_key)
        record_event("lightning", "remove_checkpoint", f"path={path_key}")

    def flush(self) -> int:
        return self.store.flush()

    def preempt_flush(
        self,
        checkpoint: dict[str, Any],
        path: Union[str, Path],
    ) -> str:
        """Performs an emergency synchronous flush on spot preemption or exception."""
        check_failpoint("lightning.ckpt_io.preempt_flush")
        checksum = self.save_checkpoint(
            checkpoint,
            path,
            storage_options={"preempted": True},
        )
        self.flush()
        record_event("lightning", "preempt_flush", f"path={path}")
        return checksum

    def teardown(self) -> None:
        self.flush()
        self.teardown_called = True
        record_event("lightning", "teardown", f"saved={len(self.saved_paths)}")


class EpochForkLightningCallback:
    """PyTorch Lightning `Callback` adapter providing preemption flush and per-step lineage logging."""

    def __init__(
        self,
        checkpoint_io: EpochForkLightningCheckpointIO,
        *,
        preempt_path_template: str = "preempt_step_{step}.ckpt",
        on_spike: Optional[Callable[[SpikeEvent], None]] = None,
        use_native: Optional[bool] = None,
    ) -> None:
        self.checkpoint_io = checkpoint_io
        self.preempt_path_template = preempt_path_template
        self.on_spike = on_spike
        cfg = checkpoint_io.config
        effective_use_native = (
            use_native if use_native is not None else getattr(checkpoint_io, "_use_native", None)
        )
        self.watchdog = OnlineMadWatchdog(
            spike_sigma=cfg.spike_sigma,
            warmup=cfg.mad_warmup,
            window=cfg.mad_window,
            use_native=effective_use_native,
        )
        self.lineage_entries: list[dict[str, Any]] = []
        self.spikes: list[SpikeEvent] = []
        self.preempt_flushes: list[str] = []
        self.last_ckpt_step: Optional[int] = None

    @property
    def using_native(self) -> bool:
        return self.checkpoint_io.using_native or self.watchdog.using_native

    def _build_emergency_checkpoint(self, trainer: Any, pl_module: Any) -> dict[str, Any]:
        step = int(getattr(trainer, "global_step", 0))
        epoch = int(getattr(trainer, "current_epoch", 0))
        state_dict = (
            pl_module.state_dict()
            if hasattr(pl_module, "state_dict")
            else (dict(pl_module) if isinstance(pl_module, Mapping) else {})
        )
        return {
            "epoch": epoch,
            "global_step": step,
            "state_dict": state_dict,
            "run_id": self.checkpoint_io.config.run_id,
            "branch": self.checkpoint_io.config.branch,
        }

    def on_train_start(self, trainer: Any, pl_module: Any) -> None:
        record_event(
            "lightning",
            "on_train_start",
            f"run_id={self.checkpoint_io.config.run_id}",
        )

    def on_train_batch_end(
        self,
        trainer: Any,
        pl_module: Any,
        outputs: Any,
        batch: Any,
        batch_idx: int,
    ) -> Optional[SpikeEvent]:
        step = int(getattr(trainer, "global_step", batch_idx))
        if isinstance(outputs, Mapping):
            loss = float(outputs.get("loss", 0.0))
            grad_norm = float(outputs.get("grad_norm", 0.0))
        else:
            loss = float(getattr(outputs, "loss", outputs if isinstance(outputs, (int, float)) else 0.0))
            grad_norm = float(getattr(outputs, "grad_norm", 0.0))

        if isinstance(batch, Mapping):
            doc_ids = tuple(int(d) for d in batch.get("doc_ids", ()))
            b3 = str(batch.get("batch_blake3", ""))
        else:
            doc_ids = tuple(int(d) for d in getattr(batch, "doc_ids", ()))
            b3 = str(getattr(batch, "batch_blake3", ""))

        spike = self.watchdog.observe(
            step,
            loss=loss,
            grad_norm=grad_norm,
            doc_ids=doc_ids,
            batch_blake3=b3,
            pre_ckpt_step=self.last_ckpt_step,
        )

        if self.checkpoint_io.config.log_lineage:
            self.lineage_entries.append(
                {
                    "step": step,
                    "batch_idx": batch_idx,
                    "loss": loss,
                    "grad_norm": grad_norm,
                    "doc_ids": list(doc_ids),
                    "batch_blake3": b3,
                    "spike": spike.to_dict() if spike is not None else None,
                }
            )

        if spike is not None:
            self.spikes.append(spike)
            if self.on_spike is not None:
                self.on_spike(spike)

        if (
            self.checkpoint_io.config.preemption_flush
            and self.checkpoint_io.preemption_requested
        ):
            ckpt = self._build_emergency_checkpoint(trainer, pl_module)
            target = self.preempt_path_template.format(step=step)
            self.checkpoint_io.preempt_flush(ckpt, target)
            self.preempt_flushes.append(target)
            self.last_ckpt_step = step
            if hasattr(trainer, "should_stop"):
                trainer.should_stop = True

        return spike

    def on_validation_end(self, trainer: Any, pl_module: Any) -> None:
        step = int(getattr(trainer, "global_step", 0))
        self.last_ckpt_step = step
        record_event("lightning", "on_validation_end", f"step={step}")

    def on_exception(self, trainer: Any, pl_module: Any, exception: BaseException) -> None:
        if self.checkpoint_io.config.preemption_flush:
            step = int(getattr(trainer, "global_step", 0))
            ckpt = self._build_emergency_checkpoint(trainer, pl_module)
            ckpt["exception"] = repr(exception)
            target = self.preempt_path_template.format(step=step)
            self.checkpoint_io.preempt_flush(ckpt, target)
            self.preempt_flushes.append(target)

    def on_train_end(self, trainer: Any, pl_module: Any) -> None:
        self.checkpoint_io.teardown()

    def export_lineage_json(self) -> str:
        return json.dumps(
            {
                "run_id": self.checkpoint_io.config.run_id,
                "branch": self.checkpoint_io.config.branch,
                "entries": self.lineage_entries,
                "spikes": [s.to_dict() for s in self.spikes],
                "preempt_flushes": self.preempt_flushes,
            },
            indent=2,
            sort_keys=True,
        )
