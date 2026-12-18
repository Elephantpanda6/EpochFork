"""Megatron-LM / Megatron-Core 4D mesh descriptor, .bin/.idx dataset bridge, and PP checkpointer."""

from __future__ import annotations

import hashlib
import struct
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence, Union

from epochfork.adapters import _get_native
from epochfork.debug import check_failpoint, check_invariant, record_event

__all__ = [
    "MegatronMeshConfig",
    "Rank4DCoord",
    "MegatronMeshDescriptor",
    "MegatronIndexedDatasetBridge",
    "PipelineStageCheckpointCoordinator",
    "MegatronAdapter",
]

# Megatron-LM MMapIndexedDataset header constants
_MEGATRON_IDX_MAGIC = b"MMIDIDX\x00\x00"
_MEGATRON_IDX_VERSION = 1

_DTYPE_CODE_TO_STRUCT: dict[int, tuple[str, int, str]] = {
    1: ("B", 1, "uint8"),
    2: ("b", 1, "int8"),
    3: ("h", 2, "int16"),
    4: ("i", 4, "int32"),
    5: ("q", 8, "int64"),
    6: ("f", 4, "float32"),
    7: ("d", 8, "float64"),
    8: ("H", 2, "uint16"),
}
_DTYPE_NAME_TO_CODE: dict[str, int] = {info[2]: code for code, info in _DTYPE_CODE_TO_STRUCT.items()}


@dataclass
class MegatronMeshConfig:
    """4D parallelism mesh configuration (TP x CP x EP/DP x PP)."""

    world_size: int = 8
    tensor_model_parallel_size: int = 2
    pipeline_model_parallel_size: int = 2
    context_parallel_size: int = 1
    expert_model_parallel_size: int = 1
    data_parallel_size: Optional[int] = None

    def validate(self) -> None:
        for field_name in (
            "world_size",
            "tensor_model_parallel_size",
            "pipeline_model_parallel_size",
            "context_parallel_size",
            "expert_model_parallel_size",
        ):
            val = getattr(self, field_name)
            if isinstance(val, bool) or not isinstance(val, int) or val < 1:
                raise ValueError(f"{field_name} must be an int >= 1, got {val!r}")

        model_parallel = (
            self.tensor_model_parallel_size
            * self.pipeline_model_parallel_size
            * self.context_parallel_size
        )
        if self.world_size % model_parallel != 0:
            raise ValueError(
                f"world_size ({self.world_size}) must be divisible by "
                f"TP*PP*CP ({self.tensor_model_parallel_size}*"
                f"{self.pipeline_model_parallel_size}*{self.context_parallel_size}={model_parallel})"
            )
        computed_dp = self.world_size // model_parallel
        if self.data_parallel_size is not None and self.data_parallel_size != computed_dp:
            raise ValueError(
                f"data_parallel_size ({self.data_parallel_size}) inconsistent with "
                f"world_size // (TP*PP*CP) = {computed_dp}"
            )
        if (computed_dp * self.context_parallel_size) % self.expert_model_parallel_size != 0:
            raise ValueError(
                f"DP*CP ({computed_dp * self.context_parallel_size}) must be divisible by "
                f"expert_model_parallel_size ({self.expert_model_parallel_size})"
            )

    @property
    def effective_dp_size(self) -> int:
        self.validate()
        return self.world_size // (
            self.tensor_model_parallel_size
            * self.pipeline_model_parallel_size
            * self.context_parallel_size
        )


@dataclass(frozen=True)
class Rank4DCoord:
    """Exact 4D+DP mesh coordinates for a single global rank."""

    rank: int
    tp_rank: int
    cp_rank: int
    dp_rank: int
    pp_rank: int
    ep_rank: int
    is_first_pp_stage: bool
    is_last_pp_stage: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "rank": self.rank,
            "tp_rank": self.tp_rank,
            "cp_rank": self.cp_rank,
            "dp_rank": self.dp_rank,
            "pp_rank": self.pp_rank,
            "ep_rank": self.ep_rank,
            "is_first_pp_stage": self.is_first_pp_stage,
            "is_last_pp_stage": self.is_last_pp_stage,
        }


class MegatronMeshDescriptor:
    """Deterministic builder for Megatron TP/CP/DP/EP/PP process groups and rank coordinates.

    Follows standard Megatron-Core `tp-cp-dp-pp` rank ordering:
        rank = tp + TP * (cp + CP * (dp + DP * pp))
        ep_rank = (dp * CP + cp) % EP
    """

    def __init__(self, config: MegatronMeshConfig) -> None:
        config.validate()
        self.config = config
        self.tp = config.tensor_model_parallel_size
        self.cp = config.context_parallel_size
        self.dp = config.effective_dp_size
        self.pp = config.pipeline_model_parallel_size
        self.ep = config.expert_model_parallel_size
        self._coords: tuple[Rank4DCoord, ...] = tuple(
            self._build_coord(r) for r in range(config.world_size)
        )

    def _build_coord(self, rank: int) -> Rank4DCoord:
        tp_r = rank % self.tp
        rem = rank // self.tp
        cp_r = rem % self.cp
        rem //= self.cp
        dp_r = rem % self.dp
        pp_r = rem // self.dp
        ep_r = (dp_r * self.cp + cp_r) % self.ep
        return Rank4DCoord(
            rank=rank,
            tp_rank=tp_r,
            cp_rank=cp_r,
            dp_rank=dp_r,
            pp_rank=pp_r,
            ep_rank=ep_r,
            is_first_pp_stage=(pp_r == 0),
            is_last_pp_stage=(pp_r == self.pp - 1),
        )

    def coord_of(self, rank: int) -> Rank4DCoord:
        check_invariant(
            "megatron",
            0 <= rank < self.config.world_size,
            f"rank {rank} out of bounds for world_size={self.config.world_size}",
        )
        return self._coords[rank]

    def rank_of(self, *, tp: int, cp: int, dp: int, pp: int) -> int:
        check_invariant("megatron", 0 <= tp < self.tp, f"tp={tp} out of range")
        check_invariant("megatron", 0 <= cp < self.cp, f"cp={cp} out of range")
        check_invariant("megatron", 0 <= dp < self.dp, f"dp={dp} out of range")
        check_invariant("megatron", 0 <= pp < self.pp, f"pp={pp} out of range")
        return tp + self.tp * (cp + self.cp * (dp + self.dp * pp))

    def tp_group(self, rank: int) -> list[int]:
        c = self.coord_of(rank)
        return [self.rank_of(tp=t, cp=c.cp_rank, dp=c.dp_rank, pp=c.pp_rank) for t in range(self.tp)]

    def cp_group(self, rank: int) -> list[int]:
        c = self.coord_of(rank)
        return [self.rank_of(tp=c.tp_rank, cp=k, dp=c.dp_rank, pp=c.pp_rank) for k in range(self.cp)]

    def dp_group(self, rank: int) -> list[int]:
        c = self.coord_of(rank)
        return [self.rank_of(tp=c.tp_rank, cp=c.cp_rank, dp=d, pp=c.pp_rank) for d in range(self.dp)]

    def pp_group(self, rank: int) -> list[int]:
        c = self.coord_of(rank)
        return [self.rank_of(tp=c.tp_rank, cp=c.cp_rank, dp=c.dp_rank, pp=p) for p in range(self.pp)]

    def ep_group(self, rank: int) -> list[int]:
        c = self.coord_of(rank)
        flat_dp_cp = c.dp_rank * self.cp + c.cp_rank
        ep_bucket = flat_dp_cp // self.ep
        members: list[int] = []
        for e in range(self.ep):
            idx = ep_bucket * self.ep + e
            dp_r = idx // self.cp
            cp_r = idx % self.cp
            members.append(self.rank_of(tp=c.tp_rank, cp=cp_r, dp=dp_r, pp=c.pp_rank))
        return members

    def to_manifest(self) -> dict[str, Any]:
        return {
            "world_size": self.config.world_size,
            "tp": self.tp,
            "cp": self.cp,
            "dp": self.dp,
            "pp": self.pp,
            "ep": self.ep,
            "order": "tp-cp-dp-pp",
            "ranks": [c.to_dict() for c in self._coords],
        }


class MegatronIndexedDatasetBridge:
    """Pure-Python bidirectional bridge for Megatron-LM `.bin` / `.idx` mmap datasets."""

    @staticmethod
    def write_indexed_dataset(
        prefix: Union[str, Path],
        documents: Sequence[Sequence[int]],
        *,
        dtype: str = "int32",
    ) -> tuple[Path, Path]:
        """Writes Megatron-LM `.bin` and `.idx` (`MMIDIDX\\x00\\x00` v1) files from token lists."""
        check_failpoint("megatron.idx.before_write")
        if dtype not in _DTYPE_NAME_TO_CODE:
            raise ValueError(
                f"unsupported Megatron dtype {dtype!r}; supported: {sorted(_DTYPE_NAME_TO_CODE)}"
            )
        dtype_code = _DTYPE_NAME_TO_CODE[dtype]
        fmt_char, itemsize, _ = _DTYPE_CODE_TO_STRUCT[dtype_code]

        prefix_path = Path(prefix)
        prefix_path.parent.mkdir(parents=True, exist_ok=True)
        bin_path = prefix_path.with_suffix(".bin")
        idx_path = prefix_path.with_suffix(".idx")

        seq_lengths: list[int] = []
        seq_pointers: list[int] = []
        doc_indices: list[int] = [0]

        byte_offset = 0
        with bin_path.open("wb") as bf:
            for doc in documents:
                seq_lengths.append(len(doc))
                seq_pointers.append(byte_offset)
                if doc:
                    bf.write(struct.pack(f"<{len(doc)}{fmt_char}", *doc))
                    byte_offset += len(doc) * itemsize
                doc_indices.append(len(seq_lengths))

        with idx_path.open("wb") as ixf:
            ixf.write(_MEGATRON_IDX_MAGIC)
            ixf.write(struct.pack("<Q", _MEGATRON_IDX_VERSION))
            ixf.write(struct.pack("<B", dtype_code))
            ixf.write(struct.pack("<Q", len(seq_lengths)))
            ixf.write(struct.pack("<Q", len(doc_indices)))
            if seq_lengths:
                ixf.write(struct.pack(f"<{len(seq_lengths)}i", *seq_lengths))
                ixf.write(struct.pack(f"<{len(seq_pointers)}q", *seq_pointers))
            ixf.write(struct.pack(f"<{len(doc_indices)}q", *doc_indices))

        record_event(
            "megatron",
            "write_indexed_dataset",
            f"prefix={prefix_path} docs={len(documents)} dtype={dtype} bytes={byte_offset}",
        )
        return bin_path, idx_path

    @staticmethod
    def read_index(idx_path: Union[str, Path]) -> dict[str, Any]:
        """Parses a Megatron `.idx` header, sequence lengths, byte pointers, and document indices."""
        path = Path(idx_path)
        data = path.read_bytes()
        check_invariant(
            "megatron",
            len(data) >= 9 + 8 + 1 + 8 + 8,
            f"Megatron .idx file truncated: {len(data)} bytes",
        )
        magic = data[:9]
        check_invariant(
            "megatron",
            magic == _MEGATRON_IDX_MAGIC,
            f"invalid Megatron .idx magic: {magic!r}",
        )
        version, dtype_code, seq_count, doc_idx_count = struct.unpack_from("<QBQQ", data, 9)
        check_invariant(
            "megatron",
            version == _MEGATRON_IDX_VERSION,
            f"unsupported Megatron .idx version: {version}",
        )
        check_invariant(
            "megatron",
            dtype_code in _DTYPE_CODE_TO_STRUCT,
            f"unknown Megatron dtype_code: {dtype_code}",
        )
        fmt_char, itemsize, dtype_name = _DTYPE_CODE_TO_STRUCT[dtype_code]
        off = 9 + 25
        seq_lengths = list(struct.unpack_from(f"<{seq_count}i", data, off)) if seq_count else []
        off += seq_count * 4
        seq_pointers = list(struct.unpack_from(f"<{seq_count}q", data, off)) if seq_count else []
        off += seq_count * 8
        doc_indices = (
            list(struct.unpack_from(f"<{doc_idx_count}q", data, off)) if doc_idx_count else []
        )
        return {
            "version": version,
            "dtype_code": dtype_code,
            "dtype": dtype_name,
            "fmt_char": fmt_char,
            "itemsize": itemsize,
            "seq_count": seq_count,
            "seq_lengths": seq_lengths,
            "seq_pointers": seq_pointers,
            "doc_indices": doc_indices,
        }

    @classmethod
    def read_documents(
        cls,
        prefix: Union[str, Path],
        *,
        doc_ids: Optional[Sequence[int]] = None,
    ) -> list[list[int]]:
        """Reads all or selected documents from a Megatron `.bin`/`.idx` pair."""
        prefix_path = Path(prefix)
        idx = cls.read_index(prefix_path.with_suffix(".idx"))
        bin_path = prefix_path.with_suffix(".bin")
        fmt_char = idx["fmt_char"]
        itemsize = idx["itemsize"]
        lengths = idx["seq_lengths"]
        pointers = idx["seq_pointers"]

        target_ids = list(range(len(lengths))) if doc_ids is None else list(doc_ids)
        docs: list[list[int]] = []
        with bin_path.open("rb") as bf:
            for doc_id in target_ids:
                check_invariant(
                    "megatron",
                    0 <= doc_id < len(lengths),
                    f"doc_id {doc_id} out of range [0, {len(lengths)})",
                )
                n_toks = lengths[doc_id]
                bf.seek(pointers[doc_id])
                raw = bf.read(n_toks * itemsize)
                toks = list(struct.unpack(f"<{n_toks}{fmt_char}", raw)) if n_toks else []
                docs.append(toks)
        return docs

    @classmethod
    def export_epochfork_view_manifest(cls, prefix: Union[str, Path]) -> dict[str, Any]:
        """Builds an EpochFork-compatible view manifest summarizing a Megatron `.bin`/`.idx` dataset."""
        prefix_path = Path(prefix)
        idx = cls.read_index(prefix_path.with_suffix(".idx"))
        bin_bytes = prefix_path.with_suffix(".bin").read_bytes()
        return {
            "format": "megatron_mmap_v1",
            "prefix": str(prefix_path),
            "dtype": idx["dtype"],
            "num_docs": idx["seq_count"],
            "total_tokens": sum(idx["seq_lengths"]),
            "bin_blake2b": hashlib.blake2b(bin_bytes, digest_size=16).hexdigest(),
        }


@dataclass
class _StagePayload:
    pp_rank: int
    tp_rank: int
    state_dict: dict[str, Any]
    metadata: dict[str, Any]
    checksum: str


class PipelineStageCheckpointCoordinator:
    """Coordinates atomic multi-stage pipeline-parallel checkpoint commits across PP ranks."""

    def __init__(
        self,
        mesh: MegatronMeshDescriptor,
        *,
        use_native: Optional[bool] = None,
    ) -> None:
        self.mesh = mesh
        self._use_native = use_native
        self._lock = threading.RLock()
        self._staged: dict[int, dict[tuple[int, int], _StagePayload]] = {}
        self._committed: dict[int, dict[str, Any]] = {}

    @property
    def using_native(self) -> bool:
        return _get_native(self._use_native) is not None

    def stage_pp_checkpoint(
        self,
        step: int,
        rank: int,
        state_dict: Mapping[str, Any],
        *,
        metadata: Optional[Mapping[str, Any]] = None,
    ) -> dict[str, Any]:
        """Registers a PP/TP stage's state slice for `step`."""
        coord = self.mesh.coord_of(rank)
        raw_repr = repr(sorted((k, repr(v)) for k, v in state_dict.items())).encode("utf-8")
        checksum = hashlib.blake2b(raw_repr, digest_size=16).hexdigest()
        payload = _StagePayload(
            pp_rank=coord.pp_rank,
            tp_rank=coord.tp_rank,
            state_dict=dict(state_dict),
            metadata=dict(metadata or {}),
            checksum=checksum,
        )
        with self._lock:
            step_map = self._staged.setdefault(step, {})
            step_map[(coord.pp_rank, coord.tp_rank)] = payload
            staged_pp = sorted({pp for (pp, _tp) in step_map.keys()})
            ready = len(staged_pp) == self.mesh.pp
        record_event(
            "megatron",
            "stage_pp_checkpoint",
            f"step={step} rank={rank} pp={coord.pp_rank} tp={coord.tp_rank} ready={ready}",
        )
        return {
            "step": step,
            "pp_rank": coord.pp_rank,
            "tp_rank": coord.tp_rank,
            "checksum": checksum,
            "all_pp_stages_ready": ready,
        }

    def commit_step(self, step: int) -> dict[str, Any]:
        """Commits `step` once all `pp` pipeline stages have been captured."""
        check_failpoint("megatron.pp_ckpt.before_commit")
        with self._lock:
            step_map = self._staged.get(step, {})
            present_pp = sorted({pp for (pp, _tp) in step_map.keys()})
            expected_pp = list(range(self.mesh.pp))
            check_invariant(
                "megatron",
                present_pp == expected_pp,
                f"incomplete PP stages for step={step}: present={present_pp}, expected={expected_pp}",
            )
            manifest = {
                "step": step,
                "pp_size": self.mesh.pp,
                "tp_size": self.mesh.tp,
                "stages": {
                    f"pp{pp}_tp{tp}": {
                        "checksum": p.checksum,
                        "keys": sorted(p.state_dict.keys()),
                        "metadata": p.metadata,
                    }
                    for (pp, tp), p in sorted(step_map.items())
                },
            }
            self._committed[step] = manifest
        record_event("megatron", "commit_step", f"step={step} stages={len(manifest['stages'])}")
        return manifest

    def load_stage(self, step: int, pp_rank: int, tp_rank: int = 0) -> dict[str, Any]:
        with self._lock:
            if step not in self._committed:
                raise KeyError(f"step {step} is not committed")
            payload = self._staged[step].get((pp_rank, tp_rank))
            if payload is None:
                raise KeyError(f"missing checkpoint payload for step={step}, pp={pp_rank}, tp={tp_rank}")
            return dict(payload.state_dict)

    def list_committed_steps(self) -> list[int]:
        with self._lock:
            return sorted(self._committed.keys())


class MegatronAdapter:
    """Unified Megatron-LM / Megatron-Core adapter for EpochFork."""

    def __init__(
        self,
        config: MegatronMeshConfig,
        *,
        use_native: Optional[bool] = None,
    ) -> None:
        config.validate()
        self.config = config
        self._use_native = use_native
        self.mesh = MegatronMeshDescriptor(config)
        self.dataset_bridge = MegatronIndexedDatasetBridge()
        self.pp_coordinator = PipelineStageCheckpointCoordinator(
            self.mesh, use_native=use_native
        )

    @property
    def using_native(self) -> bool:
        return _get_native(self._use_native) is not None

    def rank_coord(self, rank: int) -> Rank4DCoord:
        return self.mesh.coord_of(rank)

    def mesh_manifest(self) -> dict[str, Any]:
        return self.mesh.to_manifest()

    def reshard_tensor_bytes(
        self,
        tensor_name: str,
        global_shape: Sequence[int],
        dtype: str,
        src_shards: Sequence[tuple[Sequence[int], Sequence[int], bytes]],
        dst_specs: Sequence[tuple[Sequence[int], Sequence[int]]],
    ) -> list[bytes]:
        """Reshards TP/PP tensor shard bytes via Rust `py_execute_reshard_bytes` when available."""
        native = _get_native(self._use_native)
        if native is not None:
            res = native.py_execute_reshard_bytes(
                tensor_name,
                [int(d) for d in global_shape],
                dtype,
                [
                    ([int(o) for o in off], [int(s) for s in shp], bytes(raw))
                    for off, shp, raw in src_shards
                ],
                [([int(o) for o in off], [int(s) for s in shp]) for off, shp in dst_specs],
            )
            return [bytes(b) for b in res]
        from epochfork.adapters.fsdp2 import _DTYPE_STRUCT, _copy_nd_slice_bytes

        _, itemsize = _DTYPE_STRUCT.get(dtype.lower(), ("f", 4))
        outputs: list[bytes] = []
        for dst_off, dst_shp in dst_specs:
            d_off = tuple(int(x) for x in dst_off)
            d_shp = tuple(int(x) for x in dst_shp)
            total = 1
            for dim in d_shp:
                total *= dim
            dst_buf = bytearray(total * itemsize)
            for src_off, src_shp, src_raw in src_shards:
                s_off = tuple(int(x) for x in src_off)
                s_shp = tuple(int(x) for x in src_shp)
                s_slices: list[tuple[int, int]] = []
                d_slices: list[tuple[int, int]] = []
                overlaps = True
                for so, sl, do, dl in zip(s_off, s_shp, d_off, d_shp):
                    lo = max(so, do)
                    hi = min(so + sl, do + dl)
                    if hi <= lo:
                        overlaps = False
                        break
                    s_slices.append((lo - so, hi - so))
                    d_slices.append((lo - do, hi - do))
                if overlaps:
                    _copy_nd_slice_bytes(
                        bytes(src_raw),
                        s_shp,
                        tuple(s_slices),
                        dst_buf,
                        d_shp,
                        tuple(d_slices),
                        itemsize,
                    )
            outputs.append(bytes(dst_buf))
        return outputs
