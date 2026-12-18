"""veRL policy-versioned rollout lineage buffer with KL & reward-hacking spike alert hooks."""

from __future__ import annotations

import math
import statistics
import threading
from collections import deque
from dataclasses import dataclass, field
from typing import Any, Callable, Mapping, Optional, Sequence

from epochfork.adapters import _get_native
from epochfork.debug import check_failpoint, check_invariant, record_event

__all__ = [
    "VerlAdapterConfig",
    "RolloutRecord",
    "RolloutAlert",
    "VerlRolloutLineageAdapter",
]


@dataclass
class VerlAdapterConfig:
    """Configuration for `VerlRolloutLineageAdapter`."""

    max_staleness_steps: int = 4
    kl_spike_threshold: float = 0.25
    reward_hacking_z_threshold: float = 4.0
    reward_hacking_kl_floor: float = 0.10
    buffer_capacity: int = 8192
    warmup_samples: int = 8
    window_size: int = 64

    def validate(self) -> None:
        if self.max_staleness_steps < 0:
            raise ValueError(
                f"max_staleness_steps must be >= 0, got {self.max_staleness_steps}"
            )
        if not math.isfinite(self.kl_spike_threshold) or self.kl_spike_threshold <= 0.0:
            raise ValueError(
                f"kl_spike_threshold must be finite and > 0, got {self.kl_spike_threshold}"
            )
        if (
            not math.isfinite(self.reward_hacking_z_threshold)
            or self.reward_hacking_z_threshold <= 0.0
        ):
            raise ValueError(
                f"reward_hacking_z_threshold must be finite and > 0, got {self.reward_hacking_z_threshold}"
            )
        if not math.isfinite(self.reward_hacking_kl_floor) or self.reward_hacking_kl_floor < 0.0:
            raise ValueError(
                f"reward_hacking_kl_floor must be finite and >= 0, got {self.reward_hacking_kl_floor}"
            )
        if self.buffer_capacity < 1:
            raise ValueError(f"buffer_capacity must be >= 1, got {self.buffer_capacity}")
        if self.warmup_samples < 2:
            raise ValueError(f"warmup_samples must be >= 2, got {self.warmup_samples}")
        if self.window_size < self.warmup_samples:
            raise ValueError(
                f"window_size ({self.window_size}) must be >= warmup_samples ({self.warmup_samples})"
            )


@dataclass(frozen=True)
class RolloutRecord:
    """Single policy-versioned RL rollout with provenance, reward, ref logprobs, and staleness."""

    rollout_id: int
    prompt_id: int
    policy_step: int
    recorded_at_step: int
    staleness: int
    reward: float
    ref_logprobs: tuple[float, ...]
    policy_logprobs: tuple[float, ...]
    kl_divergence: float
    response_tokens: tuple[int, ...] = ()
    metadata: dict[str, Any] = field(default_factory=dict)

    def staleness_at(self, current_step: int) -> int:
        return int(current_step) - self.policy_step

    def to_dict(self) -> dict[str, Any]:
        return {
            "rollout_id": self.rollout_id,
            "prompt_id": self.prompt_id,
            "policy_step": self.policy_step,
            "recorded_at_step": self.recorded_at_step,
            "staleness": self.staleness,
            "reward": self.reward,
            "kl_divergence": self.kl_divergence,
            "num_tokens": len(self.response_tokens) or len(self.ref_logprobs),
            "metadata": dict(self.metadata),
        }


@dataclass(frozen=True)
class RolloutAlert:
    """Alert emitted on KL divergence spikes, reward hacking, or stale rollout violation."""

    kind: str  # "kl_spike" | "reward_hacking" | "staleness_exceeded"
    rollout_id: int
    prompt_id: int
    policy_step: int
    current_step: int
    kl_divergence: float
    reward: float
    z_score: float
    detail: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "kind": self.kind,
            "rollout_id": self.rollout_id,
            "prompt_id": self.prompt_id,
            "policy_step": self.policy_step,
            "current_step": self.current_step,
            "kl_divergence": self.kl_divergence,
            "reward": self.reward,
            "z_score": self.z_score,
            "detail": self.detail,
        }


class VerlRolloutLineageAdapter:
    """Policy-versioned rollout buffer + KL/reward-hacking spike alert monitor for veRL."""

    _MAD_SCALE = 1.4826

    def __init__(
        self,
        config: Optional[VerlAdapterConfig] = None,
        *,
        on_alert: Optional[Callable[[RolloutAlert], None]] = None,
        use_native: Optional[bool] = None,
    ) -> None:
        self.config = config if config is not None else VerlAdapterConfig()
        self.config.validate()
        self.on_alert = on_alert
        self._lock = threading.RLock()
        self._next_id: int = 1
        self._buffer: deque[RolloutRecord] = deque(maxlen=self.config.buffer_capacity)
        self._reward_hist: deque[float] = deque(maxlen=self.config.window_size)
        self._kl_hist: deque[float] = deque(maxlen=self.config.window_size)
        self.alerts: list[RolloutAlert] = []
        native = _get_native(use_native)
        self._native_buffer: Any = (
            native.NativePolicyReplayBuffer(
                self.config.buffer_capacity,
                self.config.max_staleness_steps,
                self.config.kl_spike_threshold,
            )
            if native is not None
            else None
        )

    @property
    def using_native(self) -> bool:
        return self._native_buffer is not None

    @staticmethod
    def _compute_mean_kl(
        policy_logprobs: Sequence[float],
        ref_logprobs: Sequence[float],
    ) -> float:
        if not policy_logprobs or not ref_logprobs:
            return 0.0
        check_invariant(
            "verl",
            len(policy_logprobs) == len(ref_logprobs),
            f"policy_logprobs ({len(policy_logprobs)}) and ref_logprobs ({len(ref_logprobs)}) length mismatch",
        )
        # Standard Schulman KL proxy: mean(log pi - log pi_ref)
        diffs = [float(p) - float(r) for p, r in zip(policy_logprobs, ref_logprobs)]
        return sum(diffs) / len(diffs)

    def _emit_alert(self, alert: RolloutAlert) -> None:
        self.alerts.append(alert)
        record_event(
            "verl",
            f"alert:{alert.kind}",
            f"rollout={alert.rollout_id} prompt={alert.prompt_id} kl={alert.kl_divergence:.4f} reward={alert.reward:.4f}",
            ok=False,
        )
        if self.on_alert is not None:
            self.on_alert(alert)

    def record_rollout(
        self,
        *,
        prompt_id: int,
        policy_step: int,
        current_step: int,
        reward: float,
        ref_logprobs: Sequence[float],
        policy_logprobs: Optional[Sequence[float]] = None,
        kl_divergence: Optional[float] = None,
        response_tokens: Sequence[int] = (),
        metadata: Optional[Mapping[str, Any]] = None,
    ) -> tuple[RolloutRecord, list[RolloutAlert]]:
        """Records a policy-versioned rollout and evaluates staleness, KL spike, and reward hacking."""
        check_failpoint("verl.rollout.before_record")
        check_invariant("verl", policy_step >= 0, f"policy_step must be >= 0, got {policy_step}")
        check_invariant(
            "verl",
            current_step >= policy_step,
            f"current_step ({current_step}) cannot precede policy_step ({policy_step})",
        )

        ref_t = tuple(float(x) for x in ref_logprobs)
        pol_t = tuple(float(x) for x in (policy_logprobs if policy_logprobs is not None else ref_logprobs))
        kl_val = (
            float(kl_divergence)
            if kl_divergence is not None
            else self._compute_mean_kl(pol_t, ref_t)
        )
        staleness = int(current_step) - int(policy_step)

        emitted: list[RolloutAlert] = []
        with self._lock:
            rid = self._next_id
            self._next_id += 1
            rec = RolloutRecord(
                rollout_id=rid,
                prompt_id=int(prompt_id),
                policy_step=int(policy_step),
                recorded_at_step=int(current_step),
                staleness=staleness,
                reward=float(reward),
                ref_logprobs=ref_t,
                policy_logprobs=pol_t,
                kl_divergence=kl_val,
                response_tokens=tuple(int(t) for t in response_tokens),
                metadata=dict(metadata or {}),
            )
            self._buffer.append(rec)
            if (
                self._native_buffer is not None
                and math.isfinite(rec.reward)
                and math.isfinite(kl_val)
            ):
                group_id = int(rec.metadata.get("group_id", rec.prompt_id))
                u32_tokens = [int(t) for t in rec.response_tokens if 0 <= int(t) <= 0xFFFF_FFFF]
                self._native_buffer.push_rollout(
                    max(0, rec.prompt_id),
                    max(0, group_id),
                    max(0, rec.policy_step),
                    rec.reward,
                    kl_val,
                    u32_tokens,
                )

            # 1. Staleness alert
            if staleness > self.config.max_staleness_steps:
                alert = RolloutAlert(
                    kind="staleness_exceeded",
                    rollout_id=rid,
                    prompt_id=rec.prompt_id,
                    policy_step=rec.policy_step,
                    current_step=current_step,
                    kl_divergence=kl_val,
                    reward=rec.reward,
                    z_score=0.0,
                    detail=(
                        f"rollout staleness {staleness} > max_staleness_steps "
                        f"({self.config.max_staleness_steps})"
                    ),
                )
                emitted.append(alert)
                self._emit_alert(alert)

            # 2. KL divergence spike alert
            if not math.isfinite(kl_val) or abs(kl_val) > self.config.kl_spike_threshold:
                alert = RolloutAlert(
                    kind="kl_spike",
                    rollout_id=rid,
                    prompt_id=rec.prompt_id,
                    policy_step=rec.policy_step,
                    current_step=current_step,
                    kl_divergence=kl_val,
                    reward=rec.reward,
                    z_score=float("inf") if not math.isfinite(kl_val) else abs(kl_val) / self.config.kl_spike_threshold,
                    detail=(
                        f"KL divergence {kl_val:.4f} exceeded threshold "
                        f"{self.config.kl_spike_threshold:.4f}"
                    ),
                )
                emitted.append(alert)
                self._emit_alert(alert)

            # 3. Reward-hacking detector: abrupt reward jump coupled with elevated KL divergence
            reward_z = 0.0
            is_reward_hack = False
            if len(self._reward_hist) >= self.config.warmup_samples and math.isfinite(rec.reward):
                med_r = statistics.median(self._reward_hist)
                mad_r = statistics.median([abs(x - med_r) for x in self._reward_hist])
                scale_r = max(self._MAD_SCALE * mad_r, 1e-4)
                reward_z = (rec.reward - med_r) / scale_r
                if (
                    reward_z > self.config.reward_hacking_z_threshold
                    and abs(kl_val) >= self.config.reward_hacking_kl_floor
                ):
                    is_reward_hack = True
                    alert = RolloutAlert(
                        kind="reward_hacking",
                        rollout_id=rid,
                        prompt_id=rec.prompt_id,
                        policy_step=rec.policy_step,
                        current_step=current_step,
                        kl_divergence=kl_val,
                        reward=rec.reward,
                        z_score=reward_z,
                        detail=(
                            f"reward jump z={reward_z:.2f} (reward={rec.reward:.3f} vs med={med_r:.3f}) "
                            f"with elevated KL={kl_val:.4f}"
                        ),
                    )
                    emitted.append(alert)
                    self._emit_alert(alert)

            if not is_reward_hack and math.isfinite(rec.reward):
                self._reward_hist.append(rec.reward)
            if math.isfinite(kl_val) and abs(kl_val) <= self.config.kl_spike_threshold:
                self._kl_hist.append(kl_val)

        return rec, emitted

    def sample_fresh_batch(
        self,
        batch_size: int,
        *,
        current_step: int,
        max_staleness: Optional[int] = None,
    ) -> dict[str, Any]:
        """Returns up to `batch_size` fresh rollouts (staleness <= limit) plus staleness diagnostics."""
        check_failpoint("verl.rollout.before_sample")
        check_invariant("verl", batch_size >= 1, f"batch_size must be >= 1, got {batch_size}")
        limit = self.config.max_staleness_steps if max_staleness is None else int(max_staleness)

        with self._lock:
            fresh: list[RolloutRecord] = []
            skipped_stale = 0
            staleness_hist: dict[int, int] = {}
            for rec in self._buffer:
                st = rec.staleness_at(current_step)
                if st < 0 or st > limit:
                    skipped_stale += 1
                    continue
                fresh.append(rec)
                staleness_hist[st] = staleness_hist.get(st, 0) + 1
                if len(fresh) >= batch_size:
                    break

        record_event(
            "verl",
            "sample_fresh_batch",
            f"step={current_step} sampled={len(fresh)} skipped_stale={skipped_stale}",
        )
        return {
            "records": fresh,
            "current_step": current_step,
            "skipped_stale": skipped_stale,
            "staleness_histogram": staleness_hist,
            "policy_steps": sorted({r.policy_step for r in fresh}),
        }

    def evict_stale(self, current_step: int) -> int:
        """Evicts rollouts whose staleness at `current_step` exceeds `max_staleness_steps`."""
        with self._lock:
            before = len(self._buffer)
            kept = [
                r
                for r in self._buffer
                if 0 <= r.staleness_at(current_step) <= self.config.max_staleness_steps
            ]
            self._buffer = deque(kept, maxlen=self.config.buffer_capacity)
            evicted = before - len(self._buffer)
        record_event("verl", "evict_stale", f"step={current_step} evicted={evicted}")
        return evicted

    def sample_grpo_batch(
        self,
        max_items: int,
        *,
        current_policy_version: int,
    ) -> list[dict[str, Any]]:
        """Samples GRPO rollouts with group-normalized advantages via native Rust buffer or Python fallback."""
        check_invariant("verl", max_items >= 1, f"max_items must be >= 1, got {max_items}")
        with self._lock:
            if self._native_buffer is not None:
                return [
                    dict(item)
                    for item in self._native_buffer.sample_grpo_batch(
                        int(max_items), max(0, int(current_policy_version))
                    )
                ]
            fresh = [
                r
                for r in self._buffer
                if 0 <= r.staleness_at(current_policy_version) <= self.config.max_staleness_steps
            ]
            by_group: dict[int, list[RolloutRecord]] = {}
            for r in fresh:
                gid = int(r.metadata.get("group_id", r.prompt_id))
                by_group.setdefault(gid, []).append(r)
            out: list[dict[str, Any]] = []
            for gid, grp in by_group.items():
                rewards = [r.reward for r in grp]
                mean_r = sum(rewards) / len(rewards)
                var_r = sum((x - mean_r) ** 2 for x in rewards) / len(rewards)
                std_r = math.sqrt(var_r)
                for r in grp:
                    adv = (r.reward - mean_r) / std_r if std_r > 1e-8 else 0.0
                    out.append(
                        {
                            "prompt_id": r.prompt_id,
                            "group_id": gid,
                            "policy_version": r.policy_step,
                            "reward": r.reward,
                            "advantage": adv,
                            "kl_div": r.kl_divergence,
                            "tokens": list(r.response_tokens),
                        }
                    )
                    if len(out) >= max_items:
                        return out
            return out

    def diagnose_anomaly(self, step: int) -> dict[str, Any]:
        """Diagnoses RL KL explosions / reward-hacking anomalies using Rust `epochfork-rl` when available."""
        with self._lock:
            if self._native_buffer is not None:
                return dict(self._native_buffer.diagnose_anomaly(max(0, int(step))))
            kl_alerts = [a for a in self.alerts if a.kind == "kl_spike"]
            rh_alerts = [a for a in self.alerts if a.kind == "reward_hacking"]
            chosen = kl_alerts or rh_alerts
            if chosen:
                suspect_prompts = sorted({a.prompt_id for a in chosen})
                min_policy = min(a.policy_step for a in chosen)
                kind = "kl_explosion" if kl_alerts else "reward_hacking"
                return {
                    "detected": True,
                    "anomaly": kind,
                    "trigger_step": int(step),
                    "suspect_prompt_ids": suspect_prompts,
                    "suspect_group_ids": suspect_prompts,
                    "recommended_rollback_step": max(0, min_policy - 1),
                    "summary": chosen[-1].detail,
                }
            return {
                "detected": False,
                "anomaly": None,
                "trigger_step": int(step),
                "suspect_prompt_ids": [],
                "suspect_group_ids": [],
                "recommended_rollback_step": int(step),
                "summary": "healthy",
            }

    def export_lineage_manifest(self) -> dict[str, Any]:
        with self._lock:
            records = list(self._buffer)
            alerts = list(self.alerts)
        return {
            "buffered_rollouts": len(records),
            "policy_steps": sorted({r.policy_step for r in records}),
            "prompt_ids": sorted({r.prompt_id for r in records}),
            "alert_count": len(alerts),
            "alerts_by_kind": {
                kind: sum(1 for a in alerts if a.kind == kind)
                for kind in ("kl_spike", "reward_hacking", "staleness_exceeded")
            },
        }
