"""PyTorch Lightning CheckpointIO and Callback adapter with preemption flush & lineage logging."""

from __future__ import annotations

import copy
import hashlib
import json
import math
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Mapping, Optional, Protocol, Union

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


class InMemoryLightningStore:
    """Deterministic thread-safe in-memory checkpoint store for zero-GPU Lightning testing."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._entries: dict[str, tuple[dict[str, Any], str]] = {}
        self.flush_count: int = 0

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
        with self._lock:
            self._entries[path_key] = (snap, checksum)
        return checksum

    def read(self, path_key: str, *, verify_checksum: bool) -> dict[str, Any]:
        with self._lock:
            if path_key not in self._entries:
                raise FileNotFoundError(f"checkpoint not found: {path_key}")
            snap, expected = self._entries[path_key]
            if verify_checksum:
                actual = self._digest(snap)
                check_invariant(
                    "lightning",
                    actual == expected,
                    f"checkpoint integrity check failed for {path_key}",
                )
            return copy.deepcopy(snap)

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
    ) -> None:
        self.config = config if config is not None else LightningAdapterConfig()
        self.config.validate()
        self.store: LightningStoreBackend = (
            store if store is not None else InMemoryLightningStore()
        )
        self.preemption_requested: bool = False
        self.saved_paths: list[str] = []
        self.teardown_called: bool = False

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
    ) -> None:
        self.checkpoint_io = checkpoint_io
        self.preempt_path_template = preempt_path_template
        self.on_spike = on_spike
        cfg = checkpoint_io.config
        self.watchdog = OnlineMadWatchdog(
            spike_sigma=cfg.spike_sigma,
            warmup=cfg.mad_warmup,
            window=cfg.mad_window,
        )
        self.lineage_entries: list[dict[str, Any]] = []
        self.spikes: list[SpikeEvent] = []
        self.preempt_flushes: list[str] = []
        self.last_ckpt_step: Optional[int] = None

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
