"""Lazy-loaded framework adapters for EpochFork Waves 1–9.

Importing `epochfork.adapters` or accessing any adapter class NEVER requires
PyTorch or external ML frameworks (`transformers`, `trl`, `verl`, `deepspeed`,
`lightning`, `vllm`, `sglang`, `megatron`, `torchtitan`) to be installed.
"""

from __future__ import annotations

import importlib
import os
import sys
from typing import Any, Optional

_NATIVE_PROBE_DONE = False
_NATIVE_MODULE: Any = None


def _get_native(use_native: Optional[bool] = None) -> Any:
    """Returns `epochfork._native` when compiled and enabled, otherwise `None`.

    Never raises if the Rust extension is absent. Honors `use_native=False` or
    `EPOCHFORK_ADAPTER_BACKEND=python` for pure-Python A/B parity testing.
    """
    if use_native is False:
        return None
    if use_native is None:
        if os.environ.get("EPOCHFORK_ADAPTER_BACKEND", "").strip().lower() == "python":
            return None

    global _NATIVE_PROBE_DONE, _NATIVE_MODULE
    loaded = sys.modules.get("epochfork._native")
    if loaded is not None:
        _NATIVE_MODULE = loaded
        _NATIVE_PROBE_DONE = True
        return loaded
    if not _NATIVE_PROBE_DONE:
        try:
            _NATIVE_MODULE = importlib.import_module("epochfork._native")
        except ModuleNotFoundError as exc:
            if exc.name not in ("epochfork._native", "_native"):
                raise
            _NATIVE_MODULE = None
        _NATIVE_PROBE_DONE = True
    return _NATIVE_MODULE

ADAPTER_EXPORTS: dict[str, tuple[str, str]] = {
    # FSDP2 / DTensor
    "FSDP2Config": ("epochfork.adapters.fsdp2", "FSDP2Config"),
    "ShardPlacement": ("epochfork.adapters.fsdp2", "ShardPlacement"),
    "TensorShardSpec": ("epochfork.adapters.fsdp2", "TensorShardSpec"),
    "InMemoryShardStore": ("epochfork.adapters.fsdp2", "InMemoryShardStore"),
    "InMemoryBarrier": ("epochfork.adapters.fsdp2", "InMemoryBarrier"),
    "FSDP2CheckpointerAdapter": ("epochfork.adapters.fsdp2", "FSDP2CheckpointerAdapter"),
    # PyTorch Distributed Checkpoint (DCP)
    "DcpStorageConfig": ("epochfork.adapters.dcp", "DcpStorageConfig"),
    "WriteItem": ("epochfork.adapters.dcp", "WriteItem"),
    "WriteResult": ("epochfork.adapters.dcp", "WriteResult"),
    "ReadItem": ("epochfork.adapters.dcp", "ReadItem"),
    "DcpMetadata": ("epochfork.adapters.dcp", "DcpMetadata"),
    "InMemoryDeltaBackend": ("epochfork.adapters.dcp", "InMemoryDeltaBackend"),
    "EpochForkStorageWriter": ("epochfork.adapters.dcp", "EpochForkStorageWriter"),
    "EpochForkStorageReader": ("epochfork.adapters.dcp", "EpochForkStorageReader"),
    # TorchTitan
    "TorchTitanConfig": ("epochfork.adapters.torchtitan", "TorchTitanConfig"),
    "SpikeEvent": ("epochfork.adapters.torchtitan", "SpikeEvent"),
    "OnlineMadWatchdog": ("epochfork.adapters.torchtitan", "OnlineMadWatchdog"),
    "TorchTitanIntegration": ("epochfork.adapters.torchtitan", "TorchTitanIntegration"),
    # Megatron-LM / Megatron-Core
    "MegatronMeshConfig": ("epochfork.adapters.megatron", "MegatronMeshConfig"),
    "Rank4DCoord": ("epochfork.adapters.megatron", "Rank4DCoord"),
    "MegatronMeshDescriptor": ("epochfork.adapters.megatron", "MegatronMeshDescriptor"),
    "MegatronIndexedDatasetBridge": ("epochfork.adapters.megatron", "MegatronIndexedDatasetBridge"),
    "PipelineStageCheckpointCoordinator": (
        "epochfork.adapters.megatron",
        "PipelineStageCheckpointCoordinator",
    ),
    "MegatronAdapter": ("epochfork.adapters.megatron", "MegatronAdapter"),
    # HuggingFace Trainer
    "HfTrainerAdapterConfig": ("epochfork.adapters.hf_trainer", "HfTrainerAdapterConfig"),
    "EpochForkHfDataset": ("epochfork.adapters.hf_trainer", "EpochForkHfDataset"),
    "EpochForkTrainerCallback": ("epochfork.adapters.hf_trainer", "EpochForkTrainerCallback"),
    # HuggingFace TRL (SFT / DPO / GRPO)
    "TrlAdapterConfig": ("epochfork.adapters.trl", "TrlAdapterConfig"),
    "SftPackedSample": ("epochfork.adapters.trl", "SftPackedSample"),
    "DpoPairBatch": ("epochfork.adapters.trl", "DpoPairBatch"),
    "GrpoGroupBatch": ("epochfork.adapters.trl", "GrpoGroupBatch"),
    "TrlSftDpoGrpoAdapter": ("epochfork.adapters.trl", "TrlSftDpoGrpoAdapter"),
    # veRL Rollout Lineage
    "VerlAdapterConfig": ("epochfork.adapters.verl", "VerlAdapterConfig"),
    "RolloutRecord": ("epochfork.adapters.verl", "RolloutRecord"),
    "RolloutAlert": ("epochfork.adapters.verl", "RolloutAlert"),
    "VerlRolloutLineageAdapter": ("epochfork.adapters.verl", "VerlRolloutLineageAdapter"),
    # vLLM / SGLang Weight Sync
    "WeightSyncConfig": ("epochfork.adapters.vllm_sync", "WeightSyncConfig"),
    "WeightDeltaPacket": ("epochfork.adapters.vllm_sync", "WeightDeltaPacket"),
    "WeightSyncReport": ("epochfork.adapters.vllm_sync", "WeightSyncReport"),
    "MockWeightSyncTransport": ("epochfork.adapters.vllm_sync", "MockWeightSyncTransport"),
    "DryRunWeightSyncTransport": ("epochfork.adapters.vllm_sync", "DryRunWeightSyncTransport"),
    "HttpJsonWeightSyncTransport": ("epochfork.adapters.vllm_sync", "HttpJsonWeightSyncTransport"),
    "VllmSglangWeightSync": ("epochfork.adapters.vllm_sync", "VllmSglangWeightSync"),
    # DeepSpeed ZeRO-1/2/3
    "DeepSpeedZeroConfig": ("epochfork.adapters.deepspeed", "DeepSpeedZeroConfig"),
    "ZeroPartitionMeta": ("epochfork.adapters.deepspeed", "ZeroPartitionMeta"),
    "InMemoryZeroStore": ("epochfork.adapters.deepspeed", "InMemoryZeroStore"),
    "DeepSpeedZeroAdapter": ("epochfork.adapters.deepspeed", "DeepSpeedZeroAdapter"),
    # PyTorch Lightning
    "LightningAdapterConfig": ("epochfork.adapters.lightning", "LightningAdapterConfig"),
    "InMemoryLightningStore": ("epochfork.adapters.lightning", "InMemoryLightningStore"),
    "EpochForkLightningCheckpointIO": (
        "epochfork.adapters.lightning",
        "EpochForkLightningCheckpointIO",
    ),
    "EpochForkLightningCallback": ("epochfork.adapters.lightning", "EpochForkLightningCallback"),
}

__all__ = ["ADAPTER_EXPORTS", *ADAPTER_EXPORTS.keys()]


def __getattr__(name: str) -> Any:
    target = ADAPTER_EXPORTS.get(name)
    if target is None:
        raise AttributeError(f"module 'epochfork.adapters' has no attribute {name!r}")
    module_name, attr_name = target
    mod = importlib.import_module(module_name)
    value = getattr(mod, attr_name)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted(set(globals().keys()) | set(ADAPTER_EXPORTS.keys()))
