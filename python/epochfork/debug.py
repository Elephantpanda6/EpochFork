"""Python debug, fault-injection, differential oracle, and diagnostics controller.

Mirrors `crates/epochfork-core/src/debug.rs` on the Python side so adapters,
training loops, and CPU-only unit tests share one uniform observability and
deterministic fault-injection surface:

- `EPOCHFORK_DEBUG=1` or `EPOCHFORK_DEBUG=fsdp2,dcp,verl`
- `EPOCHFORK_BACKEND=auto|scalar|avx2|avx512|cpu`
- `EPOCHFORK_INVARIANT_MODE=strict|warn|off`
- `EPOCHFORK_FAILPOINT=<name>=<action>;...`
- `EPOCHFORK_DIAG_RING=<capacity>`
"""

from __future__ import annotations

import contextlib
import json
import math
import os
import platform
import struct
import sys
import threading
import time
from collections import deque
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Callable, Iterator, Mapping, Optional, Sequence, Union

__all__ = [
    "InvariantMode",
    "BackendOverride",
    "FailpointError",
    "InvariantViolationError",
    "FailpointAction",
    "DiagEvent",
    "DebugState",
    "get_debug_state",
    "configure_debug",
    "debug_scope",
    "register_failpoint",
    "clear_failpoint",
    "clear_all_failpoints",
    "list_failpoints",
    "check_failpoint",
    "failpoint",
    "record_event",
    "snapshot_events",
    "clear_events",
    "check_invariant",
    "OracleMismatch",
    "OracleReport",
    "DifferentialOracle",
    "dump_python_diagnostics",
]


class InvariantMode(str, Enum):
    """Controls how runtime invariant checks behave across Python adapters."""

    STRICT = "strict"
    WARN_ONLY = "warn"
    OFF = "off"

    @classmethod
    def parse(cls, value: Union[str, "InvariantMode"]) -> "InvariantMode":
        if isinstance(value, cls):
            return value
        normalized = str(value).strip().lower()
        if normalized in {"strict", "error", "fail"}:
            return cls.STRICT
        if normalized in {"warn", "warn_only", "log"}:
            return cls.WARN_ONLY
        if normalized in {"off", "none", "disabled"}:
            return cls.OFF
        raise ValueError(
            f"unsupported invariant_mode {value!r} (expected 'strict', 'warn', or 'off')"
        )


class BackendOverride(str, Enum):
    """Forces execution backends for differential A/B debugging."""

    AUTO = "auto"
    SCALAR_ONLY = "scalar"
    AVX2_ONLY = "avx2"
    AVX512_ONLY = "avx512"
    CPU_FALLBACK = "cpu"

    @classmethod
    def parse(cls, value: Union[str, "BackendOverride"]) -> "BackendOverride":
        if isinstance(value, cls):
            return value
        normalized = str(value).strip().lower()
        if normalized in {"auto", ""}:
            return cls.AUTO
        if normalized in {"scalar", "scalar_only"}:
            return cls.SCALAR_ONLY
        if normalized in {"avx2", "avx2_only"}:
            return cls.AVX2_ONLY
        if normalized in {"avx512", "avx512_only"}:
            return cls.AVX512_ONLY
        if normalized in {"cpu", "cpu_fallback", "no_cuda"}:
            return cls.CPU_FALLBACK
        raise ValueError(
            f"unsupported backend {value!r} "
            "(expected 'auto', 'scalar', 'avx2', 'avx512', or 'cpu')"
        )


class FailpointError(RuntimeError):
    """Deterministic fault injected by an armed EpochFork failpoint."""

    def __init__(self, name: str, message: str) -> None:
        self.failpoint_name = name
        self.detail = message
        super().__init__(f"failpoint '{name}': {message}")


class InvariantViolationError(AssertionError):
    """Raised in `InvariantMode.STRICT` when an adapter invariant fails."""

    def __init__(self, subsystem: str, message: str) -> None:
        self.subsystem = subsystem
        self.detail = message
        super().__init__(f"invariant violation in '{subsystem}': {message}")


@dataclass
class FailpointAction:
    """Action executed when a named failpoint is reached."""

    kind: str  # "error", "panic", "delay_ms", "countdown", "callback"
    message: str = ""
    delay_ms: int = 0
    remaining: int = 0
    inner: Optional["FailpointAction"] = None
    callback: Optional[Callable[[str], Any]] = None

    def validate(self) -> None:
        valid_kinds = {"error", "panic", "delay_ms", "countdown", "callback"}
        if self.kind not in valid_kinds:
            raise ValueError(f"invalid FailpointAction kind: {self.kind!r}")
        if self.kind == "delay_ms" and self.delay_ms < 0:
            raise ValueError(f"delay_ms must be >= 0, got {self.delay_ms}")
        if self.kind == "countdown":
            if self.remaining < 0:
                raise ValueError(f"countdown remaining must be >= 0, got {self.remaining}")
            if self.inner is None:
                raise ValueError("countdown FailpointAction requires an inner action")
            self.inner.validate()
        if self.kind == "callback" and not callable(self.callback):
            raise ValueError("callback FailpointAction requires a callable")

    @classmethod
    def error(cls, message: str = "injected") -> "FailpointAction":
        return cls(kind="error", message=message)

    @classmethod
    def panic(cls, message: str = "panic") -> "FailpointAction":
        return cls(kind="panic", message=message)

    @classmethod
    def delay(cls, delay_ms: int) -> "FailpointAction":
        act = cls(kind="delay_ms", delay_ms=int(delay_ms))
        act.validate()
        return act

    @classmethod
    def countdown(cls, skip_hits: int, inner: "FailpointAction") -> "FailpointAction":
        act = cls(kind="countdown", remaining=int(skip_hits), inner=inner)
        act.validate()
        return act

    @classmethod
    def from_spec(
        cls, action: Union[str, "FailpointAction", Callable[[str], Any]]
    ) -> "FailpointAction":
        if isinstance(action, cls):
            action.validate()
            return action
        if callable(action):
            return cls(kind="callback", callback=action)
        spec = str(action).strip()
        if spec.startswith("err:") or spec.startswith("raise:"):
            _, msg = spec.split(":", 1)
            return cls.error(msg)
        if spec.startswith("panic:"):
            return cls.panic(spec[len("panic:") :])
        if spec.startswith("delay_ms:"):
            ms = int(spec[len("delay_ms:") :].strip())
            return cls.delay(ms)
        if spec.startswith("after:"):
            rest = spec[len("after:") :]
            cnt_s, inner_s = rest.split(":", 1)
            return cls.countdown(int(cnt_s.strip()), cls.from_spec(inner_s))
        raise ValueError(
            f"invalid failpoint action spec {action!r} "
            "(expected 'err:<msg>', 'panic:<msg>', 'delay_ms:<ms>', 'after:<n>:<inner>', or callable)"
        )

    def to_env_spec(self) -> Optional[str]:
        if self.kind == "error":
            return f"err:{self.message}"
        if self.kind == "panic":
            return f"panic:{self.message}"
        if self.kind == "delay_ms":
            return f"delay_ms:{self.delay_ms}"
        if self.kind == "countdown" and self.inner is not None:
            inner_spec = self.inner.to_env_spec()
            if inner_spec is not None:
                return f"after:{self.remaining}:{inner_spec}"
        return None


@dataclass(frozen=True)
class DiagEvent:
    """Structured event stored in the bounded Python diagnostic ring."""

    ts_us: int
    subsystem: str
    op: str
    detail: str
    ok: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "ts_us": self.ts_us,
            "subsystem": self.subsystem,
            "op": self.op,
            "detail": self.detail,
            "ok": self.ok,
        }


@dataclass
class DebugState:
    """Active Python-side debug & observability configuration."""

    trace_all: bool = False
    trace_subsystems: tuple[str, ...] = ()
    backend_override: BackendOverride = BackendOverride.AUTO
    invariant_mode: InvariantMode = InvariantMode.STRICT
    diag_ring_capacity: int = 1024

    def validate(self) -> None:
        if not isinstance(self.backend_override, BackendOverride):
            raise ValueError(f"invalid backend_override: {self.backend_override!r}")
        if not isinstance(self.invariant_mode, InvariantMode):
            raise ValueError(f"invalid invariant_mode: {self.invariant_mode!r}")
        if (
            isinstance(self.diag_ring_capacity, bool)
            or not isinstance(self.diag_ring_capacity, int)
            or self.diag_ring_capacity < 16
            or self.diag_ring_capacity > 1_000_000
        ):
            raise ValueError(
                f"diag_ring_capacity must be an int in [16, 1_000_000], got {self.diag_ring_capacity!r}"
            )

    @classmethod
    def from_env(cls, env: Optional[Mapping[str, str]] = None) -> "DebugState":
        src = os.environ if env is None else env
        state = cls()

        raw_debug = src.get("EPOCHFORK_DEBUG", "").strip()
        if raw_debug:
            low = raw_debug.lower()
            if low in {"1", "true", "all", "*", "yes"}:
                state.trace_all = True
            elif low not in {"0", "false", "off"}:
                state.trace_subsystems = tuple(
                    part.strip().lower() for part in raw_debug.split(",") if part.strip()
                )

        raw_backend = src.get("EPOCHFORK_BACKEND", "").strip()
        if raw_backend:
            try:
                state.backend_override = BackendOverride.parse(raw_backend)
            except ValueError:
                state.backend_override = BackendOverride.AUTO

        raw_inv = src.get("EPOCHFORK_INVARIANT_MODE", "").strip()
        if raw_inv:
            try:
                state.invariant_mode = InvariantMode.parse(raw_inv)
            except ValueError:
                state.invariant_mode = InvariantMode.STRICT

        raw_cap = src.get("EPOCHFORK_DIAG_RING", "").strip()
        if raw_cap:
            try:
                cap = int(raw_cap)
                state.diag_ring_capacity = max(16, min(1_000_000, cap))
            except ValueError:
                pass

        return state

    def traces_subsystem(self, subsystem: str) -> bool:
        if self.trace_all:
            return True
        if not self.trace_subsystems:
            return False
        return subsystem.strip().lower() in self.trace_subsystems

    def to_dict(self) -> dict[str, Any]:
        return {
            "trace_all": self.trace_all,
            "trace_subsystems": list(self.trace_subsystems),
            "backend_override": self.backend_override.value,
            "invariant_mode": self.invariant_mode.value,
            "diag_ring_capacity": self.diag_ring_capacity,
        }


def _now_epoch_us() -> int:
    return time.time_ns() // 1_000


_LOCK = threading.RLock()
_STATE: DebugState = DebugState.from_env()
_DIAG_RING: deque[DiagEvent] = deque(maxlen=_STATE.diag_ring_capacity)
_FAILPOINTS: dict[str, FailpointAction] = {}


def _load_initial_failpoints_from_env() -> None:
    raw = os.environ.get("EPOCHFORK_FAILPOINT", "").strip()
    if not raw:
        return
    for entry in raw.split(";"):
        entry = entry.strip()
        if not entry or "=" not in entry:
            continue
        name, spec = entry.split("=", 1)
        name = name.strip()
        if not name:
            continue
        try:
            _FAILPOINTS[name] = FailpointAction.from_spec(spec)
        except ValueError:
            continue


_load_initial_failpoints_from_env()


def get_debug_state() -> DebugState:
    """Returns a copy of the active Python `DebugState`."""
    with _LOCK:
        return DebugState(
            trace_all=_STATE.trace_all,
            trace_subsystems=_STATE.trace_subsystems,
            backend_override=_STATE.backend_override,
            invariant_mode=_STATE.invariant_mode,
            diag_ring_capacity=_STATE.diag_ring_capacity,
        )


def configure_debug(
    *,
    trace: Optional[Union[bool, str, Sequence[str]]] = None,
    backend: Optional[Union[str, BackendOverride]] = None,
    invariant_mode: Optional[Union[str, InvariantMode]] = None,
    diag_ring_capacity: Optional[int] = None,
    sync_env: bool = True,
) -> DebugState:
    """Configures Python debug state and cleanly updates `EPOCHFORK_*` environment variables."""
    global _STATE, _DIAG_RING
    with _LOCK:
        next_state = get_debug_state()

        if trace is not None:
            if isinstance(trace, bool):
                next_state.trace_all = trace
                next_state.trace_subsystems = ()
            elif isinstance(trace, str):
                trimmed = trace.strip()
                low = trimmed.lower()
                if low in {"1", "true", "all", "*", "yes"}:
                    next_state.trace_all = True
                    next_state.trace_subsystems = ()
                elif low in {"", "0", "false", "off"}:
                    next_state.trace_all = False
                    next_state.trace_subsystems = ()
                else:
                    next_state.trace_all = False
                    next_state.trace_subsystems = tuple(
                        p.strip().lower() for p in trimmed.split(",") if p.strip()
                    )
            else:
                next_state.trace_all = False
                next_state.trace_subsystems = tuple(
                    str(p).strip().lower() for p in trace if str(p).strip()
                )

        if backend is not None:
            next_state.backend_override = BackendOverride.parse(backend)

        if invariant_mode is not None:
            next_state.invariant_mode = InvariantMode.parse(invariant_mode)

        if diag_ring_capacity is not None:
            next_state.diag_ring_capacity = diag_ring_capacity

        next_state.validate()
        _STATE = next_state

        if _DIAG_RING.maxlen != next_state.diag_ring_capacity:
            existing = list(_DIAG_RING)[-next_state.diag_ring_capacity :]
            _DIAG_RING = deque(existing, maxlen=next_state.diag_ring_capacity)

        if sync_env:
            if next_state.trace_all:
                os.environ["EPOCHFORK_DEBUG"] = "1"
            elif next_state.trace_subsystems:
                os.environ["EPOCHFORK_DEBUG"] = ",".join(next_state.trace_subsystems)
            else:
                os.environ.pop("EPOCHFORK_DEBUG", None)

            os.environ["EPOCHFORK_BACKEND"] = next_state.backend_override.value
            os.environ["EPOCHFORK_INVARIANT_MODE"] = next_state.invariant_mode.value
            os.environ["EPOCHFORK_DIAG_RING"] = str(next_state.diag_ring_capacity)

        return get_debug_state()


@contextlib.contextmanager
def debug_scope(
    *,
    trace: Optional[Union[bool, str, Sequence[str]]] = None,
    backend: Optional[Union[str, BackendOverride]] = None,
    invariant_mode: Optional[Union[str, InvariantMode]] = None,
    diag_ring_capacity: Optional[int] = None,
    sync_env: bool = True,
) -> Iterator[DebugState]:
    """Context manager that temporarily overrides `DebugState` and restores prior state & env."""
    global _STATE, _DIAG_RING
    env_keys = (
        "EPOCHFORK_DEBUG",
        "EPOCHFORK_BACKEND",
        "EPOCHFORK_INVARIANT_MODE",
        "EPOCHFORK_DIAG_RING",
    )
    prev_state = get_debug_state()
    prev_env = {k: os.environ.get(k) for k in env_keys}
    try:
        yield configure_debug(
            trace=trace,
            backend=backend,
            invariant_mode=invariant_mode,
            diag_ring_capacity=diag_ring_capacity,
            sync_env=sync_env,
        )
    finally:
        with _LOCK:
            _STATE = prev_state
            if _DIAG_RING.maxlen != prev_state.diag_ring_capacity:
                existing = list(_DIAG_RING)[-prev_state.diag_ring_capacity :]
                _DIAG_RING = deque(existing, maxlen=prev_state.diag_ring_capacity)
            if sync_env:
                for key, old_val in prev_env.items():
                    if old_val is None:
                        os.environ.pop(key, None)
                    else:
                        os.environ[key] = old_val


def _sync_failpoints_env_locked() -> None:
    parts: list[str] = []
    for fp_name in sorted(_FAILPOINTS.keys()):
        spec = _FAILPOINTS[fp_name].to_env_spec()
        if spec is not None:
            parts.append(f"{fp_name}={spec}")
    if parts:
        os.environ["EPOCHFORK_FAILPOINT"] = ";".join(parts)
    else:
        os.environ.pop("EPOCHFORK_FAILPOINT", None)


def _try_get_native_for_sync() -> Any:
    """Returns `epochfork._native` if loaded or importable; returns `None` if not built."""
    mod = sys.modules.get("epochfork._native")
    if mod is not None:
        return mod
    try:
        import epochfork._native as native_mod

        return native_mod
    except ModuleNotFoundError as exc:
        if exc.name not in ("epochfork._native", "_native"):
            raise
        return None


def register_failpoint(
    name: str,
    action: Union[str, FailpointAction, Callable[[str], Any]] = "err:injected",
    *,
    sync_env: bool = False,
    sync_rust: bool = False,
) -> None:
    """Registers a deterministic failpoint action under `name`."""
    if not name or not name.strip():
        raise ValueError("failpoint name must be non-empty")
    key = name.strip()
    parsed = FailpointAction.from_spec(action)
    with _LOCK:
        _FAILPOINTS[key] = parsed
        if sync_env:
            _sync_failpoints_env_locked()
    if sync_rust:
        spec = parsed.to_env_spec()
        if spec is not None:
            native = _try_get_native_for_sync()
            if native is not None and callable(getattr(native, "py_register_failpoint", None)):
                native.py_register_failpoint(key, spec)


def clear_failpoint(name: str, *, sync_env: bool = False, sync_rust: bool = False) -> None:
    """Removes a previously registered failpoint."""
    key = name.strip()
    with _LOCK:
        _FAILPOINTS.pop(key, None)
        if sync_env:
            _sync_failpoints_env_locked()
    if sync_rust:
        native = _try_get_native_for_sync()
        if native is not None and callable(getattr(native, "py_clear_failpoint", None)):
            native.py_clear_failpoint(key)


def clear_all_failpoints(*, sync_env: bool = False, sync_rust: bool = False) -> None:
    """Clears all armed failpoints."""
    with _LOCK:
        _FAILPOINTS.clear()
        if sync_env:
            os.environ.pop("EPOCHFORK_FAILPOINT", None)
    if sync_rust:
        native = _try_get_native_for_sync()
        if native is not None and callable(getattr(native, "py_clear_all_failpoints", None)):
            native.py_clear_all_failpoints()


def list_failpoints() -> list[str]:
    """Returns sorted names of all currently armed failpoints."""
    with _LOCK:
        return sorted(_FAILPOINTS.keys())


def check_failpoint(name: str) -> None:
    """Evaluates failpoint `name`. Fast-path no-op when not armed."""
    triggered: Optional[FailpointAction] = None
    with _LOCK:
        act = _FAILPOINTS.get(name)
        if act is None:
            return
        if act.kind == "countdown":
            if act.remaining > 0:
                act.remaining -= 1
                return
            assert act.inner is not None
            triggered = act.inner
            _FAILPOINTS[name] = triggered
        else:
            triggered = act

    record_event("failpoint", name, f"triggered kind={triggered.kind}", ok=False)
    if triggered.kind == "error":
        raise FailpointError(name, triggered.message)
    if triggered.kind == "panic":
        raise SystemError(f"failpoint panic '{name}': {triggered.message}")
    if triggered.kind == "delay_ms":
        time.sleep(triggered.delay_ms / 1000.0)
        return
    if triggered.kind == "callback" and triggered.callback is not None:
        triggered.callback(name)


@contextlib.contextmanager
def failpoint(
    name: str,
    action: Union[str, FailpointAction, Callable[[str], Any]] = "err:injected",
    *,
    sync_env: bool = False,
    sync_rust: bool = False,
) -> Iterator[str]:
    """Context manager arming failpoint `name` for deterministic fault injection in tests."""
    if not name or not name.strip():
        raise ValueError("failpoint name must be non-empty")
    key = name.strip()
    parsed = FailpointAction.from_spec(action)
    rust_native: Any = None
    rust_synced = False
    prev_rust_spec: Optional[str] = None
    with _LOCK:
        had_prev = key in _FAILPOINTS
        prev_action = _FAILPOINTS.get(key)
        prev_env = os.environ.get("EPOCHFORK_FAILPOINT")
        _FAILPOINTS[key] = parsed
        if sync_env:
            _sync_failpoints_env_locked()
    if sync_rust:
        spec = parsed.to_env_spec()
        if spec is not None:
            rust_native = _try_get_native_for_sync()
            if rust_native is not None and callable(
                getattr(rust_native, "py_register_failpoint", None)
            ):
                if callable(getattr(rust_native, "py_list_failpoints", None)):
                    prev_rust_spec = dict(rust_native.py_list_failpoints()).get(key)
                rust_native.py_register_failpoint(key, spec)
                rust_synced = True
    try:
        yield key
    finally:
        with _LOCK:
            if had_prev and prev_action is not None:
                _FAILPOINTS[key] = prev_action
            else:
                _FAILPOINTS.pop(key, None)
            if sync_env:
                if prev_env is None:
                    os.environ.pop("EPOCHFORK_FAILPOINT", None)
                else:
                    os.environ["EPOCHFORK_FAILPOINT"] = prev_env
        if rust_synced and rust_native is not None:
            if prev_rust_spec is not None and prev_rust_spec != "armed":
                rust_native.py_register_failpoint(key, prev_rust_spec)
            elif callable(getattr(rust_native, "py_clear_failpoint", None)):
                rust_native.py_clear_failpoint(key)


def record_event(
    subsystem: str,
    op: str,
    detail: str = "",
    *,
    ok: bool = True,
) -> DiagEvent:
    """Appends a structured diagnostic event to the bounded Python ring."""
    ev = DiagEvent(
        ts_us=_now_epoch_us(),
        subsystem=str(subsystem),
        op=str(op),
        detail=str(detail),
        ok=bool(ok),
    )
    with _LOCK:
        trace = _STATE.traces_subsystem(ev.subsystem)
        _DIAG_RING.append(ev)
    if trace:
        print(
            f"[epochfork.py::{ev.subsystem}][{ev.op}] ok={ev.ok} {ev.detail}",
            file=sys.stderr,
        )
    return ev


def snapshot_events(
    *,
    subsystem: Optional[str] = None,
    limit: Optional[int] = None,
) -> list[DiagEvent]:
    """Returns chronological diagnostic events, optionally filtered by subsystem and tail limit."""
    with _LOCK:
        events = list(_DIAG_RING)
    if subsystem is not None:
        sub_low = subsystem.strip().lower()
        events = [e for e in events if e.subsystem.lower() == sub_low]
    if limit is not None:
        if limit <= 0:
            return []
        events = events[-limit:]
    return events


def clear_events() -> None:
    """Clears all diagnostic events in the Python ring."""
    with _LOCK:
        _DIAG_RING.clear()


def check_invariant(subsystem: str, condition: bool, message: str) -> None:
    """Checks a runtime invariant honoring `DebugState.invariant_mode`."""
    if condition:
        return
    mode = get_debug_state().invariant_mode
    if mode is InvariantMode.OFF:
        return
    if mode is InvariantMode.WARN_ONLY:
        record_event(subsystem, "invariant_warn", message, ok=False)
        print(f"[epochfork.py::{subsystem}][INVARIANT WARN] {message}", file=sys.stderr)
        return
    record_event(subsystem, "invariant_violation", message, ok=False)
    raise InvariantViolationError(subsystem, message)


@dataclass(frozen=True)
class OracleMismatch:
    """Single localized discrepancy found by `DifferentialOracle`."""

    path: str
    reason: str
    ref_value: Any
    cand_value: Any
    abs_diff: Optional[float] = None
    rel_diff: Optional[float] = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "path": self.path,
            "reason": self.reason,
            "ref_value": repr(self.ref_value),
            "cand_value": repr(self.cand_value),
            "abs_diff": self.abs_diff,
            "rel_diff": self.rel_diff,
        }


@dataclass
class OracleReport:
    """Structured result of a `DifferentialOracle` comparison."""

    matched: bool
    label_a: str
    label_b: str
    bit_exact: bool
    rtol: float
    atol: float
    elements_compared: int = 0
    max_abs_diff: float = 0.0
    max_rel_diff: float = 0.0
    mismatches: list[OracleMismatch] = field(default_factory=list)
    truncated: bool = False
    ref_elapsed_us: Optional[int] = None
    cand_elapsed_us: Optional[int] = None

    def format_summary(self) -> str:
        header = (
            f"DifferentialOracle({self.label_a} vs {self.label_b}): "
            f"matched={self.matched}, bit_exact={self.bit_exact}, "
            f"rtol={self.rtol}, atol={self.atol}, "
            f"elements={self.elements_compared}, "
            f"max_abs_diff={self.max_abs_diff:.6g}, max_rel_diff={self.max_rel_diff:.6g}"
        )
        if self.matched:
            return header
        lines = [header, f"Mismatches ({len(self.mismatches)}{'+' if self.truncated else ''}):"]
        for m in self.mismatches:
            diff_str = ""
            if m.abs_diff is not None:
                diff_str = f" abs_diff={m.abs_diff:.6g}"
            if m.rel_diff is not None:
                diff_str += f" rel_diff={m.rel_diff:.6g}"
            lines.append(
                f"  - {m.path}: {m.reason} "
                f"({self.label_a}={m.ref_value!r}, {self.label_b}={m.cand_value!r}{diff_str})"
            )
        return "\n".join(lines)

    def to_dict(self) -> dict[str, Any]:
        return {
            "matched": self.matched,
            "label_a": self.label_a,
            "label_b": self.label_b,
            "bit_exact": self.bit_exact,
            "rtol": self.rtol,
            "atol": self.atol,
            "elements_compared": self.elements_compared,
            "max_abs_diff": self.max_abs_diff,
            "max_rel_diff": self.max_rel_diff,
            "mismatches": [m.to_dict() for m in self.mismatches],
            "truncated": self.truncated,
            "ref_elapsed_us": self.ref_elapsed_us,
            "cand_elapsed_us": self.cand_elapsed_us,
        }


def _float64_bits(val: float) -> bytes:
    return struct.pack("<d", float(val))


def _is_torch_tensor(obj: Any) -> bool:
    torch_mod = sys.modules.get("torch")
    return torch_mod is not None and isinstance(obj, torch_mod.Tensor)


def _is_numpy_array(obj: Any) -> bool:
    np_mod = sys.modules.get("numpy")
    return np_mod is not None and isinstance(obj, np_mod.ndarray)


def _to_flat_sequence(obj: Any) -> tuple[tuple[int, ...], str, list[Any]]:
    """Extracts `(shape, dtype_str, flat_values)` from a torch.Tensor or numpy.ndarray."""
    if _is_torch_tensor(obj):
        cpu_t = obj.detach().cpu()
        shape = tuple(int(d) for d in cpu_t.shape)
        dtype_str = str(cpu_t.dtype)
        return shape, dtype_str, cpu_t.reshape(-1).tolist()
    if _is_numpy_array(obj):
        shape = tuple(int(d) for d in obj.shape)
        dtype_str = str(obj.dtype)
        return shape, dtype_str, obj.reshape(-1).tolist()
    raise TypeError(f"unsupported array type: {type(obj)!r}")


class DifferentialOracle:
    """Compares two implementations (e.g. CPU vs GPU or scalar vs SIMD) with rich diagnostics."""

    def __init__(
        self,
        reference_fn: Optional[Callable[..., Any]] = None,
        candidate_fn: Optional[Callable[..., Any]] = None,
        *,
        bit_exact: bool = True,
        rtol: float = 0.0,
        atol: float = 0.0,
        equal_nan: bool = False,
        max_mismatches: int = 16,
        label_a: str = "reference",
        label_b: str = "candidate",
    ) -> None:
        if rtol < 0.0 or atol < 0.0:
            raise ValueError(f"rtol ({rtol}) and atol ({atol}) must be >= 0")
        if max_mismatches < 1:
            raise ValueError(f"max_mismatches must be >= 1, got {max_mismatches}")
        self.reference_fn = reference_fn
        self.candidate_fn = candidate_fn
        self.bit_exact = bit_exact
        self.rtol = float(rtol)
        self.atol = float(atol)
        self.equal_nan = equal_nan
        self.max_mismatches = max_mismatches
        self.label_a = label_a
        self.label_b = label_b

    def compare(self, ref_val: Any, cand_val: Any, *, root_path: str = "root") -> OracleReport:
        report = OracleReport(
            matched=True,
            label_a=self.label_a,
            label_b=self.label_b,
            bit_exact=self.bit_exact,
            rtol=self.rtol,
            atol=self.atol,
        )
        self._compare_node(ref_val, cand_val, root_path, report)
        report.matched = len(report.mismatches) == 0
        record_event(
            "oracle",
            f"{self.label_a}_vs_{self.label_b}",
            (
                f"matched={report.matched} elems={report.elements_compared} "
                f"max_abs={report.max_abs_diff:.6g} mismatches={len(report.mismatches)}"
            ),
            ok=report.matched,
        )
        return report

    def run(self, *args: Any, **kwargs: Any) -> OracleReport:
        if self.reference_fn is None or self.candidate_fn is None:
            raise ValueError("DifferentialOracle.run() requires both reference_fn and candidate_fn")
        t0 = time.perf_counter_ns()
        ref_out = self.reference_fn(*args, **kwargs)
        t1 = time.perf_counter_ns()
        cand_out = self.candidate_fn(*args, **kwargs)
        t2 = time.perf_counter_ns()

        report = self.compare(ref_out, cand_out)
        report.ref_elapsed_us = (t1 - t0) // 1_000
        report.cand_elapsed_us = (t2 - t1) // 1_000
        return report

    def assert_equivalent(self, *args: Any, **kwargs: Any) -> OracleReport:
        report = self.run(*args, **kwargs)
        if not report.matched:
            raise AssertionError(report.format_summary())
        return report

    def _add_mismatch(self, report: OracleReport, mismatch: OracleMismatch) -> None:
        if len(report.mismatches) < self.max_mismatches:
            report.mismatches.append(mismatch)
        else:
            report.truncated = True

    def _compare_numbers(
        self, a: Union[int, float], b: Union[int, float], path: str, report: OracleReport
    ) -> None:
        report.elements_compared += 1
        if isinstance(a, bool) or isinstance(b, bool):
            if bool(a) != bool(b):
                self._add_mismatch(report, OracleMismatch(path, "bool_mismatch", a, b))
            return

        if isinstance(a, int) and isinstance(b, int):
            if a != b:
                diff = float(abs(a - b))
                report.max_abs_diff = max(report.max_abs_diff, diff)
                self._add_mismatch(
                    report, OracleMismatch(path, "int_mismatch", a, b, abs_diff=diff)
                )
            return

        fa = float(a)
        fb = float(b)
        if math.isnan(fa) or math.isnan(fb):
            if math.isnan(fa) and math.isnan(fb) and self.equal_nan:
                return
            self._add_mismatch(report, OracleMismatch(path, "nan_mismatch", fa, fb))
            return

        if math.isinf(fa) or math.isinf(fb):
            if fa == fb:
                return
            self._add_mismatch(report, OracleMismatch(path, "inf_mismatch", fa, fb))
            return

        if self.bit_exact and self.rtol == 0.0 and self.atol == 0.0:
            if _float64_bits(fa) != _float64_bits(fb):
                abs_d = abs(fa - fb)
                rel_d = abs_d / max(abs(fa), 1e-30)
                report.max_abs_diff = max(report.max_abs_diff, abs_d)
                report.max_rel_diff = max(report.max_rel_diff, rel_d)
                self._add_mismatch(
                    report,
                    OracleMismatch(
                        path,
                        "bit_mismatch",
                        fa,
                        fb,
                        abs_diff=abs_d,
                        rel_diff=rel_d,
                    ),
                )
            return

        abs_d = abs(fa - fb)
        denom = max(abs(fa), abs(fb), 1e-30)
        rel_d = abs_d / denom if abs_d > 0.0 else 0.0
        report.max_abs_diff = max(report.max_abs_diff, abs_d)
        report.max_rel_diff = max(report.max_rel_diff, rel_d)
        tol = self.atol + self.rtol * abs(fa)
        if abs_d > tol:
            self._add_mismatch(
                report,
                OracleMismatch(
                    path,
                    f"tolerance_exceeded(tol={tol:.6g})",
                    fa,
                    fb,
                    abs_diff=abs_d,
                    rel_diff=rel_d,
                ),
            )

    def _compare_bytes(
        self, a: bytes, b: bytes, path: str, report: OracleReport
    ) -> None:
        report.elements_compared += max(len(a), len(b))
        if len(a) != len(b):
            self._add_mismatch(
                report,
                OracleMismatch(path, "bytes_length_mismatch", len(a), len(b)),
            )
            return
        if a == b:
            return
        for idx, (ba, bb) in enumerate(zip(a, b)):
            if ba != bb:
                self._add_mismatch(
                    report,
                    OracleMismatch(
                        f"{path}[byte:{idx}]",
                        "byte_mismatch",
                        f"0x{ba:02x}",
                        f"0x{bb:02x}",
                        abs_diff=float(abs(ba - bb)),
                    ),
                )
                if report.truncated:
                    break

    def _compare_node(self, a: Any, b: Any, path: str, report: OracleReport) -> None:
        if (_is_torch_tensor(a) or _is_numpy_array(a)) and (
            _is_torch_tensor(b) or _is_numpy_array(b)
        ):
            shape_a, dtype_a, vals_a = _to_flat_sequence(a)
            shape_b, dtype_b, vals_b = _to_flat_sequence(b)
            if shape_a != shape_b:
                self._add_mismatch(
                    report, OracleMismatch(path, "shape_mismatch", shape_a, shape_b)
                )
                return
            if self.bit_exact and dtype_a != dtype_b:
                self._add_mismatch(
                    report, OracleMismatch(path, "dtype_mismatch", dtype_a, dtype_b)
                )
                return
            for i, (va, vb) in enumerate(zip(vals_a, vals_b)):
                self._compare_numbers(va, vb, f"{path}[{i}]", report)
                if report.truncated:
                    break
            return

        if isinstance(a, (bytes, bytearray, memoryview)) and isinstance(
            b, (bytes, bytearray, memoryview)
        ):
            self._compare_bytes(bytes(a), bytes(b), path, report)
            return

        if isinstance(a, Mapping) and isinstance(b, Mapping):
            keys_a = set(a.keys())
            keys_b = set(b.keys())
            for missing in sorted(keys_a - keys_b, key=repr):
                self._add_mismatch(
                    report,
                    OracleMismatch(f"{path}.{missing}", "missing_in_candidate", a[missing], None),
                )
            for extra in sorted(keys_b - keys_a, key=repr):
                self._add_mismatch(
                    report,
                    OracleMismatch(f"{path}.{extra}", "unexpected_in_candidate", None, b[extra]),
                )
            for k in sorted(keys_a & keys_b, key=repr):
                self._compare_node(a[k], b[k], f"{path}.{k}", report)
            return

        if isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):
            if len(a) != len(b):
                self._add_mismatch(
                    report, OracleMismatch(path, "sequence_length_mismatch", len(a), len(b))
                )
                return
            for i, (va, vb) in enumerate(zip(a, b)):
                self._compare_node(va, vb, f"{path}[{i}]", report)
                if report.truncated:
                    break
            return

        if isinstance(a, (int, float, bool)) and isinstance(b, (int, float, bool)):
            self._compare_numbers(a, b, path, report)
            return

        report.elements_compared += 1
        if a != b:
            self._add_mismatch(report, OracleMismatch(path, "value_mismatch", a, b))


def _collect_pytorch_state_no_cuda_init() -> dict[str, Any]:
    """Inspects PyTorch/CUDA state WITHOUT importing torch or initializing CUDA if uninitialized."""
    torch_mod = sys.modules.get("torch")
    if torch_mod is None:
        return {
            "imported": False,
            "version": None,
            "cuda_build_version": None,
            "cuda_initialized": False,
        }

    info: dict[str, Any] = {
        "imported": True,
        "version": getattr(torch_mod, "__version__", None),
        "cuda_build_version": getattr(getattr(torch_mod, "version", None), "cuda", None),
        "cuda_initialized": False,
    }
    cuda_mod = getattr(torch_mod, "cuda", None)
    if cuda_mod is not None and callable(getattr(cuda_mod, "is_initialized", None)):
        initialized = bool(cuda_mod.is_initialized())
        info["cuda_initialized"] = initialized
        # Strictly avoid any CUDA API call when CUDA is not already initialized!
        if initialized:
            try:
                cur_dev = int(cuda_mod.current_device())
                info["current_device"] = cur_dev
                info["device_count"] = int(cuda_mod.device_count())
                info["device_name"] = str(cuda_mod.get_device_name(cur_dev))
                info["memory_allocated_bytes"] = int(cuda_mod.memory_allocated(cur_dev))
                info["memory_reserved_bytes"] = int(cuda_mod.memory_reserved(cur_dev))
            except Exception as exc:
                info["cuda_query_error"] = str(exc)
    return info


def dump_python_diagnostics(
    *,
    as_json: bool = False,
    include_env: bool = True,
    max_events: int = 128,
) -> Union[dict[str, Any], str]:
    """Returns structured diagnostics of environment, PyTorch/CUDA state (without initializing CUDA),
    active debug config, armed failpoints, and recent adapter events."""
    state = get_debug_state()
    events = snapshot_events(limit=max_events)
    fps = list_failpoints()

    env_snapshot: dict[str, str] = {}
    if include_env:
        interesting_exact = {
            "CUDA_VISIBLE_DEVICES",
            "RANK",
            "LOCAL_RANK",
            "WORLD_SIZE",
            "MASTER_ADDR",
            "MASTER_PORT",
        }
        for key in sorted(os.environ.keys()):
            if key.startswith("EPOCHFORK_") or key in interesting_exact:
                env_snapshot[key] = os.environ[key]

    payload: dict[str, Any] = {
        "timestamp_us": _now_epoch_us(),
        "python": {
            "version": platform.python_version(),
            "implementation": platform.python_implementation(),
            "platform": platform.platform(),
            "pid": os.getpid(),
            "thread_name": threading.current_thread().name,
        },
        "debug_state": state.to_dict(),
        "armed_failpoints": fps,
        "env": env_snapshot,
        "pytorch": _collect_pytorch_state_no_cuda_init(),
        "events": [ev.to_dict() for ev in events],
    }
    native_mod = sys.modules.get("epochfork._native")
    if native_mod is not None:
        dump_rust_fn = getattr(native_mod, "py_dump_rust_diagnostics_json", None)
        if callable(dump_rust_fn):
            try:
                payload["rust_diagnostics"] = json.loads(dump_rust_fn())
            except Exception as exc:
                payload["rust_diagnostics_error"] = str(exc)
    if as_json:
        return json.dumps(payload, indent=2, sort_keys=True)
    return payload
