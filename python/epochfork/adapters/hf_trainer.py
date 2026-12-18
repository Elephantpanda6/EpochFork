"""HuggingFace Trainer callback and causal-LM dataset adapter for EpochFork.

Key compatibility guarantee:
HuggingFace `*ForCausalLM` models internally shift `logits[..., :-1, :]` and
`labels[..., 1:]` inside `forward()`. `EpochForkHfDataset` therefore enforces
`shift_labels=False` by default so labels stay aligned with `input_ids` without
double-shifting, while preserving per-batch document lineage for spike blame exports.
"""

from __future__ import annotations

import copy
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Iterable, Iterator, Mapping, Optional, Sequence

from epochfork.adapters import _get_native
from epochfork.adapters.torchtitan import (
    InMemoryTitanCheckpointer,
    OnlineMadWatchdog,
    SpikeEvent,
    TitanCheckpointerProtocol,
)
from epochfork.debug import check_failpoint, record_event

__all__ = [
    "HfTrainerAdapterConfig",
    "EpochForkHfDataset",
    "EpochForkTrainerCallback",
]


@dataclass
class HfTrainerAdapterConfig:
    """Configuration for `EpochForkTrainerCallback` and `EpochForkHfDataset`."""

    run_id: str = "hf-trainer-run"
    branch: str = "main"
    save_steps: int = 100
    shift_labels: bool = False
    pad_token_id: int = 0
    ignore_index: int = -100
    spike_sigma: float = 4.5
    mad_warmup: int = 8
    mad_window: int = 64
    async_save: bool = True
    export_blame_dir: Optional[str] = None

    def validate(self) -> None:
        if not self.run_id.strip():
            raise ValueError("run_id must be non-empty")
        if not self.branch.strip():
            raise ValueError("branch must be non-empty")
        if self.save_steps < 1:
            raise ValueError(f"save_steps must be >= 1, got {self.save_steps}")
        if not math.isfinite(self.spike_sigma) or self.spike_sigma <= 0.0:
            raise ValueError(f"spike_sigma must be finite and > 0, got {self.spike_sigma}")
        if self.mad_warmup < 2:
            raise ValueError(f"mad_warmup must be >= 2, got {self.mad_warmup}")
        if self.mad_window < self.mad_warmup:
            raise ValueError(
                f"mad_window ({self.mad_window}) must be >= mad_warmup ({self.mad_warmup})"
            )


class EpochForkHfDataset:
    """HuggingFace-compatible iterable dataset adapter with `shift_labels=False` causal LM safety."""

    def __init__(
        self,
        source: Iterable[Any],
        *,
        shift_labels: bool = False,
        pad_token_id: int = 0,
        ignore_index: int = -100,
        include_lineage_meta: bool = True,
        use_native: Optional[bool] = None,
    ) -> None:
        self.source = source
        self.shift_labels = bool(shift_labels)
        self.pad_token_id = int(pad_token_id)
        self.ignore_index = int(ignore_index)
        self.include_lineage_meta = bool(include_lineage_meta)
        self._use_native = use_native
        self.last_batch_meta: dict[str, Any] = {}

    @property
    def using_native(self) -> bool:
        return _get_native(self._use_native) is not None

    def _build_labels(self, input_ids: Sequence[int]) -> list[int]:
        if not self.shift_labels:
            # HF CausalLM models perform the 1-token shift internally; keep 1:1 alignment
            # while masking pad tokens to ignore_index (-100).
            return [
                self.ignore_index if int(tok) == self.pad_token_id else int(tok)
                for tok in input_ids
            ]
        # Explicit pre-shifted mode when user disables HF internal shift
        n = len(input_ids)
        if n == 0:
            return []
        shifted = [
            self.ignore_index if int(input_ids[i + 1]) == self.pad_token_id else int(input_ids[i + 1])
            for i in range(n - 1)
        ]
        shifted.append(self.ignore_index)
        return shifted

    def _normalize_item(self, raw: Any) -> dict[str, Any]:
        if isinstance(raw, Mapping):
            input_ids = raw["input_ids"]
            labels = raw.get("labels")
            position_ids = raw.get("position_ids")
            doc_ids = tuple(int(d) for d in raw.get("doc_ids", ()))
            b3 = str(raw.get("batch_blake3", ""))
            cursor = raw.get("cursor_bytes")
        else:
            input_ids = getattr(raw, "input_ids")
            labels = getattr(raw, "labels", None)
            position_ids = getattr(raw, "position_ids", None)
            doc_ids = tuple(int(d) for d in getattr(raw, "doc_ids", ()))
            b3 = str(getattr(raw, "batch_blake3", ""))
            cursor = getattr(raw, "cursor_bytes", None)

        if hasattr(input_ids, "tolist"):
            ids_list = input_ids.tolist()
        else:
            ids_list = list(input_ids)

        is_batched = bool(ids_list) and isinstance(ids_list[0], (list, tuple))
        if labels is None or not self.shift_labels:
            if is_batched:
                built_labels: Any = [self._build_labels(row) for row in ids_list]
                attn_mask: Any = [
                    [0 if int(t) == self.pad_token_id else 1 for t in row] for row in ids_list
                ]
            else:
                built_labels = self._build_labels(ids_list)
                attn_mask = [0 if int(t) == self.pad_token_id else 1 for t in ids_list]
        else:
            built_labels = labels.tolist() if hasattr(labels, "tolist") else list(labels)
            if is_batched:
                attn_mask = [
                    [0 if int(t) == self.pad_token_id else 1 for t in row] for row in ids_list
                ]
            else:
                attn_mask = [0 if int(t) == self.pad_token_id else 1 for t in ids_list]

        sample: dict[str, Any] = {
            "input_ids": ids_list,
            "labels": built_labels,
            "attention_mask": attn_mask,
        }
        if position_ids is not None:
            sample["position_ids"] = (
                position_ids.tolist() if hasattr(position_ids, "tolist") else list(position_ids)
            )

        meta = {
            "doc_ids": list(doc_ids),
            "batch_blake3": b3,
            "cursor_bytes": None if cursor is None else bytes(cursor),
            "shift_labels": self.shift_labels,
        }
        self.last_batch_meta = meta
        if self.include_lineage_meta:
            sample["_epochfork_meta"] = meta
        return sample

    def __iter__(self) -> Iterator[dict[str, Any]]:
        for raw in self.source:
            yield self._normalize_item(raw)


class EpochForkTrainerCallback:
    """HuggingFace `TrainerCallback`-compatible hook for async delta saves & spike blame exports.

    Works identically with `transformers.Trainer` or lightweight duck-typed
    `args`, `state`, and `control` objects in CPU-only unit tests.
    """

    def __init__(
        self,
        config: HfTrainerAdapterConfig,
        *,
        checkpointer: Optional[TitanCheckpointerProtocol] = None,
        dataset: Optional[EpochForkHfDataset] = None,
        on_blame_exported: Optional[Callable[[dict[str, Any]], None]] = None,
        use_native: Optional[bool] = None,
    ) -> None:
        config.validate()
        self.config = config
        self._use_native = use_native
        self.checkpointer: TitanCheckpointerProtocol = (
            checkpointer if checkpointer is not None else InMemoryTitanCheckpointer()
        )
        self.dataset = dataset
        self.on_blame_exported = on_blame_exported
        self.watchdog = OnlineMadWatchdog(
            spike_sigma=config.spike_sigma,
            warmup=config.mad_warmup,
            window=config.mad_window,
            use_native=use_native,
        )
        self.last_ckpt_step: Optional[int] = None
        self.saved_steps: list[int] = []
        self.exported_blames: list[dict[str, Any]] = []
        self.train_started: bool = False
        self.train_ended: bool = False

    @property
    def using_native(self) -> bool:
        return self.watchdog.using_native

    def _current_meta(self) -> dict[str, Any]:
        if self.dataset is not None:
            return dict(self.dataset.last_batch_meta)
        return {"doc_ids": [], "batch_blake3": "", "cursor_bytes": None}

    def on_train_begin(
        self,
        args: Any,
        state: Any,
        control: Any,
        **kwargs: Any,
    ) -> Any:
        self.train_started = True
        record_event("hf_trainer", "on_train_begin", f"run_id={self.config.run_id}")
        return control

    def on_step_end(
        self,
        args: Any,
        state: Any,
        control: Any,
        *,
        model: Optional[Any] = None,
        optimizer: Optional[Any] = None,
        **kwargs: Any,
    ) -> Any:
        step = int(getattr(state, "global_step", 0))
        preempted = bool(getattr(self.checkpointer, "preemption_requested", False))
        if preempted or (step > 0 and step % self.config.save_steps == 0):
            if model is not None:
                self._async_save(step, model, optimizer, preempted=preempted)
            if preempted and hasattr(control, "should_training_stop"):
                control.should_training_stop = True
        return control

    def on_save(
        self,
        args: Any,
        state: Any,
        control: Any,
        *,
        model: Optional[Any] = None,
        optimizer: Optional[Any] = None,
        **kwargs: Any,
    ) -> Any:
        step = int(getattr(state, "global_step", 0))
        if model is not None and (not self.saved_steps or self.saved_steps[-1] != step):
            self._async_save(step, model, optimizer, preempted=False)
        return control

    def on_log(
        self,
        args: Any,
        state: Any,
        control: Any,
        *,
        logs: Optional[Mapping[str, Any]] = None,
        **kwargs: Any,
    ) -> Any:
        if not logs:
            return control
        step = int(getattr(state, "global_step", 0))
        loss = logs.get("loss")
        grad_norm = logs.get("grad_norm", 0.0)
        if loss is None:
            return control

        meta = self._current_meta()
        spike = self.watchdog.observe(
            step,
            loss=float(loss),
            grad_norm=float(grad_norm),
            doc_ids=meta.get("doc_ids", ()),
            batch_blake3=str(meta.get("batch_blake3", "")),
            pre_ckpt_step=self.last_ckpt_step,
        )
        if spike is not None:
            self.export_spike_blame(spike, extra_logs=dict(logs))
        return control

    def on_train_end(
        self,
        args: Any,
        state: Any,
        control: Any,
        **kwargs: Any,
    ) -> Any:
        self.checkpointer.flush()
        self.train_ended = True
        record_event(
            "hf_trainer",
            "on_train_end",
            f"saved={len(self.saved_steps)} blames={len(self.exported_blames)}",
        )
        return control

    def _async_save(
        self,
        step: int,
        model: Any,
        optimizer: Optional[Any],
        *,
        preempted: bool,
    ) -> float:
        check_failpoint("hf_trainer.save.before_async")
        meta = self._current_meta()
        stall_ms = self.checkpointer.save_async(
            step,
            model,
            optimizer,
            cursor_bytes=meta.get("cursor_bytes"),
            metadata={
                "run_id": self.config.run_id,
                "branch": self.config.branch,
                "preempted": preempted,
                "shift_labels": self.config.shift_labels,
            },
        )
        self.last_ckpt_step = step
        self.saved_steps.append(step)
        if preempted:
            self.checkpointer.flush()
        record_event(
            "hf_trainer",
            "async_save",
            f"step={step} stall_ms={stall_ms:.3f} preempted={preempted}",
        )
        return float(stall_ms)

    def export_spike_blame(
        self,
        spike: SpikeEvent,
        *,
        extra_logs: Optional[Mapping[str, Any]] = None,
    ) -> dict[str, Any]:
        """Exports a deterministic spike blame payload (and optional JSON file) for root-cause replay."""
        check_failpoint("hf_trainer.blame.before_export")
        blame: dict[str, Any] = {
            "format": "epochfork_hf_blame_v1",
            "run_id": self.config.run_id,
            "branch": self.config.branch,
            "spike": spike.to_dict(),
            "pre_ckpt_step": spike.pre_ckpt_step,
            "suspect_doc_ids": list(spike.doc_ids),
            "batch_blake3": spike.batch_blake3,
            "logs": copy.deepcopy(dict(extra_logs or {})),
        }
        if self.config.export_blame_dir is not None:
            out_dir = Path(self.config.export_blame_dir)
            out_dir.mkdir(parents=True, exist_ok=True)
            out_path = out_dir / f"spike_step_{spike.step}.blame.json"
            out_path.write_text(json.dumps(blame, indent=2, sort_keys=True), encoding="utf-8")
            blame["exported_path"] = str(out_path)

        self.exported_blames.append(blame)
        record_event(
            "hf_trainer",
            "export_spike_blame",
            f"step={spike.step} metric={spike.metric} docs={len(spike.doc_ids)}",
            ok=False,
        )
        if self.on_blame_exported is not None:
            self.on_blame_exported(blame)
        return blame
