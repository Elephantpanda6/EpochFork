"""TorchTitan drop-in dataloader, async delta checkpoint, and MAD spike watchdog integration."""

from __future__ import annotations

import copy
import math
import statistics
from collections import deque
from dataclasses import dataclass
from typing import Any, Callable, Iterable, Iterator, Mapping, Optional, Protocol, Sequence

from epochfork.adapters import _get_native
from epochfork.debug import check_failpoint, check_invariant, record_event

__all__ = [
    "TorchTitanConfig",
    "SpikeEvent",
    "OnlineMadWatchdog",
    "TitanCheckpointerProtocol",
    "InMemoryTitanCheckpointer",
    "TorchTitanIntegration",
]


@dataclass
class TorchTitanConfig:
    """Configuration for `TorchTitanIntegration`."""

    run_id: str = "torchtitan-run"
    branch: str = "main"
    checkpoint_interval: int = 100
    spike_sigma: float = 4.5
    mad_warmup: int = 8
    mad_window: int = 64
    async_checkpoint: bool = True
    export_blame_on_spike: bool = True
    max_grad_norm_alert: Optional[float] = None

    def validate(self) -> None:
        if not self.run_id.strip():
            raise ValueError("run_id must be non-empty")
        if not self.branch.strip():
            raise ValueError("branch must be non-empty")
        if self.checkpoint_interval < 1:
            raise ValueError(
                f"checkpoint_interval must be >= 1, got {self.checkpoint_interval}"
            )
        if not math.isfinite(self.spike_sigma) or self.spike_sigma <= 0.0:
            raise ValueError(f"spike_sigma must be finite and > 0, got {self.spike_sigma}")
        if self.mad_warmup < 2:
            raise ValueError(f"mad_warmup must be >= 2, got {self.mad_warmup}")
        if self.mad_window < self.mad_warmup:
            raise ValueError(
                f"mad_window ({self.mad_window}) must be >= mad_warmup ({self.mad_warmup})"
            )
        if self.max_grad_norm_alert is not None and (
            not math.isfinite(self.max_grad_norm_alert) or self.max_grad_norm_alert <= 0.0
        ):
            raise ValueError(
                f"max_grad_norm_alert must be finite and > 0, got {self.max_grad_norm_alert}"
            )


@dataclass(frozen=True)
class SpikeEvent:
    """Structured loss or grad-norm anomaly reported by `OnlineMadWatchdog`."""

    step: int
    metric: str  # "loss" | "grad_norm" | "non_finite"
    value: float
    median: float
    mad: float
    z_score: float
    doc_ids: tuple[int, ...] = ()
    batch_blake3: str = ""
    pre_ckpt_step: Optional[int] = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "step": self.step,
            "metric": self.metric,
            "value": self.value,
            "median": self.median,
            "mad": self.mad,
            "z_score": self.z_score,
            "doc_ids": list(self.doc_ids),
            "batch_blake3": self.batch_blake3,
            "pre_ckpt_step": self.pre_ckpt_step,
        }


class OnlineMadWatchdog:
    """Deterministic sliding-window Median Absolute Deviation (MAD) spike watchdog."""

    # Consistency factor for normal distribution: sigma ≈ 1.4826 * MAD
    _MAD_SCALE = 1.4826

    def __init__(
        self,
        *,
        spike_sigma: float = 4.5,
        warmup: int = 8,
        window: int = 64,
        eps: float = 1e-6,
        use_native: Optional[bool] = None,
    ) -> None:
        if spike_sigma <= 0.0 or not math.isfinite(spike_sigma):
            raise ValueError(f"spike_sigma must be > 0, got {spike_sigma}")
        if warmup < 2:
            raise ValueError(f"warmup must be >= 2, got {warmup}")
        if window < warmup:
            raise ValueError(f"window ({window}) must be >= warmup ({warmup})")
        self.spike_sigma = float(spike_sigma)
        self.warmup = int(warmup)
        self.window = int(window)
        self.eps = float(eps)
        self._history: dict[str, deque[float]] = {
            "loss": deque(maxlen=window),
            "grad_norm": deque(maxlen=window),
        }
        native = _get_native(use_native)
        self._native_watchdog: Any = (
            native.NativeMultiSignalWatchdog() if native is not None else None
        )
        self.native_alerts: list[dict[str, Any]] = []

    @property
    def using_native(self) -> bool:
        return self._native_watchdog is not None

    def observe_signal(
        self,
        step: int,
        signal: str,
        value: float,
        *,
        rank: Optional[int] = None,
    ) -> list[dict[str, Any]]:
        """Feeds an arbitrary forensic signal into `NativeMultiSignalWatchdog` when available."""
        if self._native_watchdog is None:
            return []
        alerts = [
            dict(a)
            for a in self._native_watchdog.observe(int(step), str(signal), float(value), rank)
        ]
        if alerts:
            self.native_alerts.extend(alerts)
        return alerts

    def observe(
        self,
        step: int,
        *,
        loss: float,
        grad_norm: float,
        doc_ids: Sequence[int] = (),
        batch_blake3: str = "",
        pre_ckpt_step: Optional[int] = None,
    ) -> Optional[SpikeEvent]:
        """Observes `(loss, grad_norm)` and returns a `SpikeEvent` if an anomaly is triggered."""
        if self._native_watchdog is not None and step >= 0:
            self.observe_signal(step, "loss", float(loss))
            self.observe_signal(step, "grad_norm", float(grad_norm))
        for metric_name, val in (("loss", float(loss)), ("grad_norm", float(grad_norm))):
            if not math.isfinite(val):
                return SpikeEvent(
                    step=step,
                    metric="non_finite",
                    value=val,
                    median=float("nan"),
                    mad=float("nan"),
                    z_score=float("inf"),
                    doc_ids=tuple(int(d) for d in doc_ids),
                    batch_blake3=batch_blake3,
                    pre_ckpt_step=pre_ckpt_step,
                )

            hist = self._history[metric_name]
            spike: Optional[SpikeEvent] = None
            if len(hist) >= self.warmup:
                med = statistics.median(hist)
                abs_devs = [abs(x - med) for x in hist]
                mad = statistics.median(abs_devs)
                scale = max(self._MAD_SCALE * mad, self.eps)
                z = (val - med) / scale
                if z > self.spike_sigma:
                    spike = SpikeEvent(
                        step=step,
                        metric=metric_name,
                        value=val,
                        median=med,
                        mad=mad,
                        z_score=z,
                        doc_ids=tuple(int(d) for d in doc_ids),
                        batch_blake3=batch_blake3,
                        pre_ckpt_step=pre_ckpt_step,
                    )
            # Only append healthy observations so a spike doesn't poison the sliding baseline
            if spike is None:
                hist.append(val)
            else:
                return spike
        return None


class TitanCheckpointerProtocol(Protocol):
    """Minimal checkpointer interface compatible with `epochfork.Checkpointer` and mocks."""

    def save_async(
        self,
        step: int,
        model: Any,
        optimizer: Optional[Any] = None,
        *,
        cursor_bytes: Optional[bytes] = None,
        metadata: Optional[dict[str, Any]] = None,
        force_base: bool = False,
    ) -> float: ...

    def flush(self) -> Optional[dict[str, Any]]: ...

    def list_steps(self) -> list[int]: ...

    def restore(
        self,
        step: int,
        model: Any,
        optimizer: Optional[Any] = None,
    ) -> dict[str, Any]: ...


class InMemoryTitanCheckpointer:
    """Zero-GPU in-memory checkpointer for deterministic TorchTitan loop testing."""

    def __init__(self) -> None:
        self._snapshots: dict[int, dict[str, Any]] = {}
        self.preemption_requested: bool = False
        self.flush_count: int = 0

    def save_async(
        self,
        step: int,
        model: Any,
        optimizer: Optional[Any] = None,
        *,
        cursor_bytes: Optional[bytes] = None,
        metadata: Optional[dict[str, Any]] = None,
        force_base: bool = False,
    ) -> float:
        model_sd = model.state_dict() if hasattr(model, "state_dict") else dict(model)
        opt_sd = (
            None
            if optimizer is None
            else (optimizer.state_dict() if hasattr(optimizer, "state_dict") else dict(optimizer))
        )
        self._snapshots[int(step)] = {
            "step": int(step),
            "model": copy.deepcopy(model_sd),
            "optimizer": copy.deepcopy(opt_sd),
            "cursor_bytes": None if cursor_bytes is None else bytes(cursor_bytes),
            "metadata": copy.deepcopy(metadata or {}),
            "force_base": bool(force_base),
        }
        return 0.05

    def flush(self) -> Optional[dict[str, Any]]:
        self.flush_count += 1
        last_step = max(self._snapshots.keys()) if self._snapshots else None
        return {"flushed_step": last_step, "flush_count": self.flush_count}

    def list_steps(self) -> list[int]:
        return sorted(self._snapshots.keys())

    def restore(
        self,
        step: int,
        model: Any,
        optimizer: Optional[Any] = None,
    ) -> dict[str, Any]:
        if step not in self._snapshots:
            raise KeyError(f"checkpoint step {step} not found")
        snap = self._snapshots[step]
        if hasattr(model, "load_state_dict"):
            model.load_state_dict(copy.deepcopy(snap["model"]))
        elif isinstance(model, dict):
            model.clear()
            model.update(copy.deepcopy(snap["model"]))
        if optimizer is not None and snap["optimizer"] is not None:
            if hasattr(optimizer, "load_state_dict"):
                optimizer.load_state_dict(copy.deepcopy(snap["optimizer"]))
            elif isinstance(optimizer, dict):
                optimizer.clear()
                optimizer.update(copy.deepcopy(snap["optimizer"]))
        return {
            "step": step,
            "cursor_bytes": snap["cursor_bytes"],
            "metadata": copy.deepcopy(snap["metadata"]),
        }


def _get_train_state_step(train_state: Any) -> int:
    if isinstance(train_state, Mapping):
        return int(train_state["step"])
    return int(getattr(train_state, "step"))


def _set_train_state_step(train_state: Any, step: int) -> None:
    if isinstance(train_state, dict):
        train_state["step"] = int(step)
    else:
        setattr(train_state, "step", int(step))


class TorchTitanIntegration:
    """Drop-in dataloader, async delta checkpointer, and MAD spike watchdog for TorchTitan."""

    def __init__(
        self,
        config: TorchTitanConfig,
        *,
        dataloader: Optional[Iterable[Any]] = None,
        checkpointer: Optional[TitanCheckpointerProtocol] = None,
        run_tracker: Optional[Any] = None,
        on_spike: Optional[Callable[[SpikeEvent], None]] = None,
        use_native: Optional[bool] = None,
    ) -> None:
        config.validate()
        self.config = config
        self._dataloader = dataloader
        self._data_iter: Optional[Iterator[Any]] = None
        self.checkpointer: TitanCheckpointerProtocol = (
            checkpointer if checkpointer is not None else InMemoryTitanCheckpointer()
        )
        self.run_tracker = run_tracker
        self.on_spike = on_spike
        self.watchdog = OnlineMadWatchdog(
            spike_sigma=config.spike_sigma,
            warmup=config.mad_warmup,
            window=config.mad_window,
            use_native=use_native,
        )
        self.last_cursor_bytes: Optional[bytes] = None
        self.last_batch_meta: dict[str, Any] = {}
        self.last_ckpt_step: Optional[int] = None
        self.lineage_log: list[dict[str, Any]] = []
        self.spikes: list[SpikeEvent] = []
        self.checkpoint_stalls_ms: list[tuple[int, float]] = []

    @property
    def using_native(self) -> bool:
        return self.watchdog.using_native

    def observe_signal(
        self,
        step: int,
        signal: str,
        value: float,
        *,
        rank: Optional[int] = None,
    ) -> list[dict[str, Any]]:
        """Forwards multi-signal telemetry (e.g. MoE router entropy, attention max logit) to watchdog."""
        return self.watchdog.observe_signal(step, signal, value, rank=rank)

    def iter_batches(self) -> Iterator[Any]:
        """Yields batches from the wrapped EpochFork/TorchTitan dataloader while tracking cursors."""
        if self._dataloader is None:
            raise RuntimeError("no dataloader attached to TorchTitanIntegration")
        for batch in self._dataloader:
            self._capture_batch_provenance(batch)
            yield batch

    def next_batch(self) -> Any:
        """Pulls the next batch from the wrapped dataloader and records its provenance."""
        if self._dataloader is None:
            raise RuntimeError("no dataloader attached to TorchTitanIntegration")
        if self._data_iter is None:
            self._data_iter = iter(self._dataloader)
        batch = next(self._data_iter)
        self._capture_batch_provenance(batch)
        return batch

    def _capture_batch_provenance(self, batch: Any) -> None:
        if isinstance(batch, Mapping):
            cursor = batch.get("cursor_bytes")
            doc_ids = tuple(int(d) for d in batch.get("doc_ids", ()))
            b3 = str(batch.get("batch_blake3", ""))
        else:
            cursor = getattr(batch, "cursor_bytes", None)
            doc_ids = tuple(int(d) for d in getattr(batch, "doc_ids", ()))
            b3 = str(getattr(batch, "batch_blake3", ""))
        if cursor is not None:
            self.last_cursor_bytes = bytes(cursor)
        self.last_batch_meta = {
            "doc_ids": doc_ids,
            "batch_blake3": b3,
        }

    def save_state(
        self,
        train_state: Any,
        model: Any,
        optimizer: Optional[Any] = None,
        *,
        force_base: bool = False,
        extra_metadata: Optional[Mapping[str, Any]] = None,
    ) -> float:
        """Saves model, optimizer, dataloader cursor, and TorchTitan `TrainState` asynchronously."""
        check_failpoint("torchtitan.ckpt.before_save")
        step = _get_train_state_step(train_state)
        check_invariant("torchtitan", step >= 0, f"train_state.step must be >= 0, got {step}")

        ts_dict = (
            train_state.state_dict()
            if hasattr(train_state, "state_dict")
            else dict(train_state)
        )
        meta: dict[str, Any] = {
            "train_state": ts_dict,
            "run_id": self.config.run_id,
            "branch": self.config.branch,
            **dict(extra_metadata or {}),
        }
        stall_ms = self.checkpointer.save_async(
            step,
            model,
            optimizer,
            cursor_bytes=self.last_cursor_bytes,
            metadata=meta,
            force_base=force_base,
        )
        self.last_ckpt_step = step
        self.checkpoint_stalls_ms.append((step, float(stall_ms)))
        record_event(
            "torchtitan",
            "save_state",
            f"step={step} stall_ms={stall_ms:.3f} force_base={force_base}",
        )
        return float(stall_ms)

    def resume_state(
        self,
        train_state: Any,
        model: Any,
        optimizer: Optional[Any] = None,
        *,
        step: Optional[int] = None,
    ) -> dict[str, Any]:
        """Resumes TorchTitan `TrainState`, model, optimizer, and dataloader cursor."""
        target_step = step
        if target_step is None:
            steps = self.checkpointer.list_steps()
            check_invariant("torchtitan", len(steps) > 0, "no committed checkpoints to resume")
            target_step = steps[-1]

        restored = self.checkpointer.restore(target_step, model, optimizer)
        ts_saved = restored.get("metadata", {}).get("train_state")
        if ts_saved is not None:
            if hasattr(train_state, "load_state_dict"):
                train_state.load_state_dict(ts_saved)
            elif isinstance(train_state, dict):
                train_state.update(ts_saved)
        _set_train_state_step(train_state, target_step)
        self.last_cursor_bytes = restored.get("cursor_bytes")
        self.last_ckpt_step = target_step
        record_event("torchtitan", "resume_state", f"step={target_step}")
        return restored

    def on_step_end(
        self,
        train_state: Any,
        model: Any,
        optimizer: Optional[Any] = None,
        *,
        loss: float,
        grad_norm: float,
        lr: float = 0.0,
        tok_per_sec: float = 0.0,
        batch: Optional[Any] = None,
    ) -> dict[str, Any]:
        """Hook invoked at the end of every TorchTitan optimizer step."""
        if batch is not None:
            self._capture_batch_provenance(batch)

        step = _get_train_state_step(train_state)
        doc_ids: tuple[int, ...] = tuple(self.last_batch_meta.get("doc_ids", ()))
        b3: str = str(self.last_batch_meta.get("batch_blake3", ""))

        spike = self.watchdog.observe(
            step,
            loss=loss,
            grad_norm=grad_norm,
            doc_ids=doc_ids,
            batch_blake3=b3,
            pre_ckpt_step=self.last_ckpt_step,
        )
        if (
            spike is None
            and self.config.max_grad_norm_alert is not None
            and grad_norm > self.config.max_grad_norm_alert
        ):
            spike = SpikeEvent(
                step=step,
                metric="grad_norm",
                value=float(grad_norm),
                median=self.config.max_grad_norm_alert,
                mad=0.0,
                z_score=float("inf"),
                doc_ids=doc_ids,
                batch_blake3=b3,
                pre_ckpt_step=self.last_ckpt_step,
            )

        if self.run_tracker is not None and batch is not None and hasattr(self.run_tracker, "log"):
            self.run_tracker.log(
                step=step,
                batch=batch,
                loss=loss,
                grad_norm=grad_norm,
                lr=lr,
                tok_per_sec=tok_per_sec,
                ckpt_step=self.last_ckpt_step,
            )

        self.lineage_log.append(
            {
                "step": step,
                "loss": float(loss),
                "grad_norm": float(grad_norm),
                "lr": float(lr),
                "tok_per_sec": float(tok_per_sec),
                "doc_ids": list(doc_ids),
                "batch_blake3": b3,
                "spike": spike.to_dict() if spike is not None else None,
            }
        )

        if spike is not None:
            check_failpoint("torchtitan.watchdog.spike")
            self.spikes.append(spike)
            record_event(
                "torchtitan",
                "spike_detected",
                f"step={step} metric={spike.metric} value={spike.value:.4g} z={spike.z_score:.2f}",
                ok=False,
            )
            if self.on_spike is not None:
                self.on_spike(spike)

        preempted = bool(getattr(self.checkpointer, "preemption_requested", False))
        saved_stall_ms: Optional[float] = None
        if preempted or (step > 0 and step % self.config.checkpoint_interval == 0):
            saved_stall_ms = self.save_state(
                train_state,
                model,
                optimizer,
                extra_metadata={"preempted": preempted},
            )
            if preempted:
                self.flush()

        return {
            "step": step,
            "spike": spike,
            "checkpoint_saved": saved_stall_ms is not None,
            "checkpoint_stall_ms": saved_stall_ms,
            "preempted": preempted,
        }

    def flush(self) -> Optional[dict[str, Any]]:
        if self.run_tracker is not None and hasattr(self.run_tracker, "sync"):
            self.run_tracker.sync()
        return self.checkpointer.flush()

    def summary(self) -> dict[str, Any]:
        return {
            "run_id": self.config.run_id,
            "steps_logged": len(self.lineage_log),
            "spikes_detected": len(self.spikes),
            "last_ckpt_step": self.last_ckpt_step,
            "checkpoints_saved": len(self.checkpoint_stalls_ms),
        }
