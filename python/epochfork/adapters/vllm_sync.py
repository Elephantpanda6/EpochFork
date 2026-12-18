"""Sparse/delta weight synchronization adapter for vLLM and SGLang RL worker fleets."""

from __future__ import annotations

import base64
import hashlib
import json
import math
import struct
import sys
import threading
import urllib.request
from dataclasses import dataclass
from typing import Any, Mapping, Optional, Protocol, Sequence

from epochfork.adapters import _get_native
from epochfork.debug import check_failpoint, check_invariant, record_event

__all__ = [
    "WeightSyncConfig",
    "WeightDeltaPacket",
    "WeightSyncReport",
    "WeightSyncTransport",
    "DryRunWeightSyncTransport",
    "MockWeightSyncTransport",
    "HttpJsonWeightSyncTransport",
    "VllmSglangWeightSync",
]

_SPARSE_MAGIC = b"EFWS"
_NATIVE_V2_MAGIC = b"EFN2"
_NATIVE_ENC_TO_CODE: dict[str, int] = {
    "identical_to_base": 0,
    "raw_zstd": 1,
    "ordered_float_delta_zstd": 2,
    "ordered_float_zero_base_zstd": 3,
    "byte_plane_delta_zstd": 4,
    "quantized_8bit_zstd": 5,
}
_CODE_TO_NATIVE_ENC: dict[int, str] = {v: k for k, v in _NATIVE_ENC_TO_CODE.items()}


def _compress_native_frame(native: Any, payload: bytes, *, zstd_level: int = 3) -> bytes:
    enc_name, comp = native.py_encode_delta_v2("u8", payload, None, int(zstd_level))
    code = _NATIVE_ENC_TO_CODE[str(enc_name)]
    return _NATIVE_V2_MAGIC + struct.pack("<IB", len(payload), code) + bytes(comp)


def _decompress_native_frame(frame: bytes) -> bytes:
    check_invariant(
        "vllm_sync",
        len(frame) >= 9 and frame[:4] == _NATIVE_V2_MAGIC,
        "corrupt native v2 weight sync frame",
    )
    raw_len, code = struct.unpack_from("<IB", frame, 4)
    enc_name = _CODE_TO_NATIVE_ENC.get(code)
    check_invariant("vllm_sync", enc_name is not None, f"unknown native encoding code: {code}")
    native = _get_native(use_native=True)
    if native is None:
        raise RuntimeError(
            "native extension `epochfork._native` required to decode EFN2 weight sync frame"
        )
    assert enc_name is not None
    return bytes(native.py_decode_delta_v2("u8", enc_name, frame[9:], None, int(raw_len)))


@dataclass
class WeightSyncConfig:
    """Configuration for `VllmSglangWeightSync`."""

    target_engine: str = "vllm"  # "vllm" | "sglang"
    chunk_bytes: int = 1024 * 1024
    sparsity_eps: float = 0.0
    delta_threshold_ratio: float = 0.5
    max_retries: int = 2
    timeout_s: float = 15.0
    dry_run: bool = False
    worker_endpoints: tuple[str, ...] = ("mock://worker-0",)

    def validate(self) -> None:
        if self.target_engine not in {"vllm", "sglang"}:
            raise ValueError(
                f"target_engine must be 'vllm' or 'sglang', got {self.target_engine!r}"
            )
        if self.chunk_bytes < 32:
            raise ValueError(f"chunk_bytes must be >= 32, got {self.chunk_bytes}")
        if not math.isfinite(self.sparsity_eps) or self.sparsity_eps < 0.0:
            raise ValueError(f"sparsity_eps must be finite and >= 0, got {self.sparsity_eps}")
        if not (0.0 < self.delta_threshold_ratio <= 1.0):
            raise ValueError(
                f"delta_threshold_ratio must be in (0, 1], got {self.delta_threshold_ratio}"
            )
        if self.max_retries < 0:
            raise ValueError(f"max_retries must be >= 0, got {self.max_retries}")
        if self.timeout_s <= 0.0:
            raise ValueError(f"timeout_s must be > 0, got {self.timeout_s}")
        if not self.worker_endpoints:
            raise ValueError("worker_endpoints must contain at least one endpoint")


@dataclass(frozen=True)
class WeightDeltaPacket:
    """Chunked parameter delta or full-replacement packet shipped to inference workers."""

    sync_id: str
    target_engine: str
    from_policy_step: Optional[int]
    to_policy_step: int
    param_name: str
    dtype: str
    shape: tuple[int, ...]
    encoding: str  # "sparse_delta" | "full_replace"
    chunk_index: int
    total_chunks: int
    nnz: int
    total_elements: int
    payload: bytes
    checksum: str

    def to_wire_dict(self) -> dict[str, Any]:
        return {
            "sync_id": self.sync_id,
            "target_engine": self.target_engine,
            "from_policy_step": self.from_policy_step,
            "to_policy_step": self.to_policy_step,
            "param_name": self.param_name,
            "dtype": self.dtype,
            "shape": list(self.shape),
            "encoding": self.encoding,
            "chunk_index": self.chunk_index,
            "total_chunks": self.total_chunks,
            "nnz": self.nnz,
            "total_elements": self.total_elements,
            "payload_b64": base64.b64encode(self.payload).decode("ascii"),
            "checksum": self.checksum,
        }


@dataclass(frozen=True)
class WeightSyncReport:
    """Summary of a published policy weight sync round."""

    sync_id: str
    from_policy_step: Optional[int]
    to_policy_step: int
    packets_sent: int
    bytes_sent: int
    full_bytes: int
    compression_ratio: float
    sparse_params: int
    full_params: int
    unchanged_params: int
    worker_acks: dict[str, int]
    dry_run: bool


def _extract_flat_floats(value: Any) -> tuple[list[float], tuple[int, ...], str]:
    """Converts a torch.Tensor, numpy.ndarray, or nested numeric sequence into `(flat_f64, shape, dtype)`."""
    torch_mod = sys.modules.get("torch")
    if torch_mod is not None and isinstance(value, torch_mod.Tensor):
        t = value.detach().cpu()
        return (
            [float(x) for x in t.reshape(-1).tolist()],
            tuple(int(d) for d in t.shape),
            str(t.dtype).replace("torch.", ""),
        )
    np_mod = sys.modules.get("numpy")
    if np_mod is not None and isinstance(value, np_mod.ndarray):
        return (
            [float(x) for x in value.reshape(-1).tolist()],
            tuple(int(d) for d in value.shape),
            str(value.dtype),
        )
    shape: list[int] = []
    cur: Any = value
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

    _walk(value)
    return flat, tuple(shape) if shape else (len(flat),), "float32"


def _encode_sparse_delta(indices: Sequence[int], deltas: Sequence[float]) -> bytes:
    """Encodes `(indices, deltas)` into compact binary frame `EFWS + u32(nnz) + u32[] + f64[]`."""
    nnz = len(indices)
    buf = bytearray()
    buf.extend(_SPARSE_MAGIC)
    buf.extend(struct.pack("<I", nnz))
    if nnz > 0:
        buf.extend(struct.pack(f"<{nnz}I", *indices))
        buf.extend(struct.pack(f"<{nnz}d", *deltas))
    return bytes(buf)


def _decode_sparse_delta(payload: bytes) -> tuple[list[int], list[float]]:
    check_invariant(
        "vllm_sync",
        len(payload) >= 8 and payload[:4] == _SPARSE_MAGIC,
        "corrupt sparse weight delta header",
    )
    (nnz,) = struct.unpack_from("<I", payload, 4)
    off = 8
    indices = list(struct.unpack_from(f"<{nnz}I", payload, off)) if nnz else []
    off += nnz * 4
    deltas = list(struct.unpack_from(f"<{nnz}d", payload, off)) if nnz else []
    return indices, deltas


def _encode_full_floats(values: Sequence[float]) -> bytes:
    return struct.pack(f"<{len(values)}d", *values) if values else b""


def _decode_full_floats(payload: bytes, count: int) -> list[float]:
    return list(struct.unpack(f"<{count}d", payload)) if count else []


class WeightSyncTransport(Protocol):
    """Pluggable transport pushing chunked weight delta packets to vLLM/SGLang workers."""

    def send_packet(self, endpoint: str, packet: WeightDeltaPacket, timeout_s: float) -> dict[str, Any]: ...


class DryRunWeightSyncTransport:
    """Validates packet integrity and records transmissions without touching network or workers."""

    def __init__(self) -> None:
        self.sent_packets: list[tuple[str, WeightDeltaPacket]] = []

    def send_packet(
        self, endpoint: str, packet: WeightDeltaPacket, timeout_s: float
    ) -> dict[str, Any]:
        actual = hashlib.blake2b(packet.payload, digest_size=16).hexdigest()
        check_invariant(
            "vllm_sync",
            actual == packet.checksum,
            f"checksum mismatch in dry-run packet for {packet.param_name} chunk {packet.chunk_index}",
        )
        self.sent_packets.append((endpoint, packet))
        return {"ok": True, "dry_run": True, "endpoint": endpoint}


class MockWeightSyncTransport:
    """In-memory vLLM/SGLang worker simulator that reassembles chunks and applies sparse deltas."""

    def __init__(self, *, use_native: Optional[bool] = None) -> None:
        self._lock = threading.RLock()
        self.worker_weights: dict[str, dict[str, list[float]]] = {}
        self.worker_policy_step: dict[str, int] = {}
        self._pending_chunks: dict[tuple[str, str, str], dict[int, WeightDeltaPacket]] = {}
        self.packets_received: int = 0
        self._use_native = use_native

    @property
    def using_native(self) -> bool:
        return _get_native(self._use_native) is not None

    def send_packet(
        self, endpoint: str, packet: WeightDeltaPacket, timeout_s: float
    ) -> dict[str, Any]:
        actual = hashlib.blake2b(packet.payload, digest_size=16).hexdigest()
        check_invariant(
            "vllm_sync",
            actual == packet.checksum,
            f"packet checksum mismatch for {packet.param_name} chunk {packet.chunk_index}",
        )
        with self._lock:
            self.packets_received += 1
            key = (endpoint, packet.sync_id, packet.param_name)
            bucket = self._pending_chunks.setdefault(key, {})
            bucket[packet.chunk_index] = packet

            if len(bucket) == packet.total_chunks:
                ordered = [bucket[i] for i in range(packet.total_chunks)]
                full_payload = b"".join(p.payload for p in ordered)
                del self._pending_chunks[key]

                if full_payload.startswith(_NATIVE_V2_MAGIC):
                    full_payload = _decompress_native_frame(full_payload)

                w_table = self.worker_weights.setdefault(endpoint, {})
                if packet.encoding == "full_replace":
                    w_table[packet.param_name] = _decode_full_floats(
                        full_payload, packet.total_elements
                    )
                elif packet.encoding == "sparse_delta":
                    cur = list(w_table.get(packet.param_name, [0.0] * packet.total_elements))
                    indices, deltas = _decode_sparse_delta(full_payload)
                    for idx, delta in zip(indices, deltas):
                        cur[idx] += delta
                    w_table[packet.param_name] = cur
                else:
                    raise ValueError(f"unsupported packet encoding {packet.encoding!r}")
                self.worker_policy_step[endpoint] = packet.to_policy_step
        return {"ok": True, "endpoint": endpoint, "policy_step": packet.to_policy_step}


class HttpJsonWeightSyncTransport:
    """Stdlib HTTP JSON transport pushing chunked weight updates to vLLM/SGLang worker endpoints."""

    def send_packet(
        self, endpoint: str, packet: WeightDeltaPacket, timeout_s: float
    ) -> dict[str, Any]:
        body = json.dumps(packet.to_wire_dict()).encode("utf-8")
        req = urllib.request.Request(
            url=endpoint,
            data=body,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            raw = resp.read().decode("utf-8")
            return json.loads(raw) if raw.strip() else {"ok": resp.status < 300}


class VllmSglangWeightSync:
    """Computes sparse/delta parameter diffs since last published `policy_step` and syncs workers."""

    def __init__(
        self,
        config: Optional[WeightSyncConfig] = None,
        *,
        transport: Optional[WeightSyncTransport] = None,
        use_native: Optional[bool] = None,
    ) -> None:
        self.config = config if config is not None else WeightSyncConfig()
        self.config.validate()
        self._use_native = use_native
        if transport is not None:
            self.transport: WeightSyncTransport = transport
        elif self.config.dry_run:
            self.transport = DryRunWeightSyncTransport()
        else:
            self.transport = MockWeightSyncTransport(use_native=use_native)
        self.last_published_step: Optional[int] = None
        self._last_snapshot: dict[str, tuple[list[float], tuple[int, ...], str]] = {}
        self.history: list[WeightSyncReport] = []

    @property
    def using_native(self) -> bool:
        return _get_native(self._use_native) is not None

    def encode_tensor_delta(
        self,
        dtype: str,
        cur_bytes: bytes,
        base_bytes: Optional[bytes] = None,
        *,
        zstd_level: int = 3,
    ) -> tuple[str, bytes]:
        """Compresses a typed weight tensor (or delta vs `base_bytes`) via native v2 codec when available."""
        native = _get_native(self._use_native)
        if native is not None:
            enc, comp = native.py_encode_delta_v2(dtype, cur_bytes, base_bytes, int(zstd_level))
            return str(enc), bytes(comp)
        import zlib

        if base_bytes is not None and len(base_bytes) == len(cur_bytes):
            diff = bytes(a ^ b for a, b in zip(cur_bytes, base_bytes))
            return "py_xor_zlib", zlib.compress(diff, level=max(0, min(9, int(zstd_level))))
        return "py_raw_zlib", zlib.compress(cur_bytes, level=max(0, min(9, int(zstd_level))))

    def decode_tensor_delta(
        self,
        dtype: str,
        encoding: str,
        compressed: bytes,
        expected_raw_len: int,
        base_bytes: Optional[bytes] = None,
    ) -> bytes:
        """Decompresses a typed weight tensor produced by `encode_tensor_delta`."""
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
        return bytes(
            native.py_decode_delta_v2(dtype, encoding, compressed, base_bytes, int(expected_raw_len))
        )

    def compute_deltas(
        self,
        policy_step: int,
        state_dict: Mapping[str, Any],
    ) -> tuple[list[WeightDeltaPacket], dict[str, int]]:
        """Computes sparse/full chunked delta packets against the last published `policy_step`."""
        check_failpoint("vllm_sync.delta.compute")
        check_invariant("vllm_sync", policy_step >= 0, f"policy_step must be >= 0, got {policy_step}")
        if self.last_published_step is not None:
            check_invariant(
                "vllm_sync",
                policy_step >= self.last_published_step,
                f"policy_step {policy_step} regressed below last_published_step {self.last_published_step}",
            )

        sync_id = f"{self.config.target_engine}-step-{policy_step}"
        packets: list[WeightDeltaPacket] = []
        stats = {
            "sparse_params": 0,
            "full_params": 0,
            "unchanged_params": 0,
            "full_bytes": 0,
            "bytes_sent": 0,
        }

        for param_name in sorted(state_dict.keys()):
            flat, shape, dtype = _extract_flat_floats(state_dict[param_name])
            total_elems = len(flat)
            full_param_bytes = total_elems * 8
            stats["full_bytes"] += full_param_bytes

            prev_entry = self._last_snapshot.get(param_name)
            encoding = "full_replace"
            payload = b""
            nnz = total_elems

            if prev_entry is not None and prev_entry[1] == shape and len(prev_entry[0]) == total_elems:
                prev_flat = prev_entry[0]
                indices: list[int] = []
                deltas: list[float] = []
                eps = self.config.sparsity_eps
                for idx, (cur_v, old_v) in enumerate(zip(flat, prev_flat)):
                    diff = cur_v - old_v
                    if abs(diff) > eps:
                        indices.append(idx)
                        deltas.append(diff)
                nnz = len(indices)
                if nnz == 0:
                    stats["unchanged_params"] += 1
                    continue
                density = nnz / max(total_elems, 1)
                if density <= self.config.delta_threshold_ratio:
                    encoding = "sparse_delta"
                    payload = _encode_sparse_delta(indices, deltas)
                    stats["sparse_params"] += 1
                else:
                    encoding = "full_replace"
                    payload = _encode_full_floats(flat)
                    stats["full_params"] += 1
            else:
                encoding = "full_replace"
                payload = _encode_full_floats(flat)
                stats["full_params"] += 1

            native = _get_native(self._use_native)
            if native is not None and payload:
                payload = _compress_native_frame(native, payload)

            # Split payload into `chunk_bytes` packets
            chunk_sz = self.config.chunk_bytes
            total_chunks = max(1, (len(payload) + chunk_sz - 1) // chunk_sz)
            for c_idx in range(total_chunks):
                chunk = payload[c_idx * chunk_sz : (c_idx + 1) * chunk_sz]
                checksum = hashlib.blake2b(chunk, digest_size=16).hexdigest()
                packets.append(
                    WeightDeltaPacket(
                        sync_id=sync_id,
                        target_engine=self.config.target_engine,
                        from_policy_step=self.last_published_step,
                        to_policy_step=policy_step,
                        param_name=param_name,
                        dtype=dtype,
                        shape=shape,
                        encoding=encoding,
                        chunk_index=c_idx,
                        total_chunks=total_chunks,
                        nnz=nnz,
                        total_elements=total_elems,
                        payload=chunk,
                        checksum=checksum,
                    )
                )
                stats["bytes_sent"] += len(chunk)

        return packets, stats

    def publish(
        self,
        policy_step: int,
        state_dict: Mapping[str, Any],
        *,
        workers: Optional[Sequence[str]] = None,
    ) -> WeightSyncReport:
        """Computes deltas since last published step and pushes chunked packets to all workers."""
        endpoints = tuple(workers) if workers is not None else self.config.worker_endpoints
        packets, stats = self.compute_deltas(policy_step, state_dict)
        worker_acks: dict[str, int] = {ep: 0 for ep in endpoints}

        for ep in endpoints:
            for pkt in packets:
                last_err: Optional[Exception] = None
                for _attempt in range(self.config.max_retries + 1):
                    try:
                        check_failpoint("vllm_sync.transport.push")
                        self.transport.send_packet(ep, pkt, self.config.timeout_s)
                        worker_acks[ep] += 1
                        last_err = None
                        break
                    except Exception as exc:
                        last_err = exc
                if last_err is not None:
                    raise last_err

        # Update published baseline only after all workers acknowledged
        for param_name, val in state_dict.items():
            self._last_snapshot[param_name] = _extract_flat_floats(val)
        prev_step = self.last_published_step
        self.last_published_step = policy_step

        ratio = (
            stats["full_bytes"] / max(stats["bytes_sent"], 1)
            if stats["full_bytes"] > 0
            else 1.0
        )
        report = WeightSyncReport(
            sync_id=f"{self.config.target_engine}-step-{policy_step}",
            from_policy_step=prev_step,
            to_policy_step=policy_step,
            packets_sent=len(packets) * len(endpoints),
            bytes_sent=stats["bytes_sent"],
            full_bytes=stats["full_bytes"],
            compression_ratio=ratio,
            sparse_params=stats["sparse_params"],
            full_params=stats["full_params"],
            unchanged_params=stats["unchanged_params"],
            worker_acks=worker_acks,
            dry_run=self.config.dry_run,
        )
        self.history.append(report)
        record_event(
            "vllm_sync",
            "publish",
            (
                f"engine={self.config.target_engine} step={policy_step} "
                f"packets={report.packets_sent} bytes={report.bytes_sent}/{report.full_bytes} "
                f"sparse={report.sparse_params} unchanged={report.unchanged_params}"
            ),
        )
        return report
