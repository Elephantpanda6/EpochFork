"""EpochFork — x86-64 + CUDA deterministic elastic data engine & time-travel training runtime."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterator, Optional

import torch

from epochfork._native import (
    Batch as _NativeBatch,
    DatasetStore,
    DlpackBuffer,
    NativeDataLoader as _NativeDataLoader,
    hw_info,
    py_crc32c as crc32c,
    py_delta_decode_bf16 as delta_decode_bf16,
    py_delta_decode_fp32 as delta_decode_fp32,
    py_delta_encode_bf16 as delta_encode_bf16,
    py_delta_encode_fp32 as delta_encode_fp32,
)

__all__ = [
    "DatasetStore",
    "DataLoader",
    "TorchBatch",
    "DlpackBuffer",
    "hw_info",
    "crc32c",
    "delta_encode_bf16",
    "delta_decode_bf16",
    "delta_encode_fp32",
    "delta_decode_fp32",
]


@dataclass
class TorchBatch:
    """Zero-copy PyTorch tensor view over an EpochFork packed batch."""

    input_ids: torch.Tensor
    labels: torch.Tensor
    position_ids: torch.Tensor
    cu_seqlens: torch.Tensor
    max_seqlen: int
    batch_index: int
    doc_ids: list[int]
    doc_token_counts: list[int]
    real_tokens: int
    pad_tokens: int
    packing_density: float
    batch_blake3: str
    cursor_bytes: bytes
    input_ids_ptr: int


class DataLoader:
    """Drop-in PyTorch elastic deterministic DataLoader backed by Rust + Zig AVX2 + CUDA DLPack."""

    def __init__(
        self,
        store_root: str,
        view_name: str,
        *,
        seq_len: int = 2048,
        batch_size: int = 4,
        device: str = "cuda",
        pad_token_id: int = 0,
        pack_window_docs: int = 128,
        prefetch_batches: int = 3,
        rank: int = 0,
        world_size: int = 1,
        seed: int = 42,
        max_epochs: int = 1,
        cursor_bytes: Optional[bytes] = None,
    ) -> None:
        if device.startswith("cuda") and torch.cuda.is_available():
            # Ensure PyTorch has initialized the CUDA Primary Context before retaining it via nvcuda.dll
            idx = int(device.split(":")[1]) if ":" in device else 0
            torch.cuda.init()
            _ = torch.empty(1, device=f"cuda:{idx}")

        self._native = _NativeDataLoader(
            store_root=store_root,
            view_name=view_name,
            seq_len=seq_len,
            batch_size=batch_size,
            device=device,
            pad_token_id=pad_token_id,
            pack_window_docs=pack_window_docs,
            prefetch_batches=prefetch_batches,
            rank=rank,
            world_size=world_size,
            seed=seed,
            max_epochs=max_epochs,
            cursor_bytes=cursor_bytes,
        )

    def cursor_bytes(self) -> bytes:
        return bytes(self._native.cursor_bytes())

    def __iter__(self) -> Iterator[TorchBatch]:
        return self

    def __next__(self) -> TorchBatch:
        nb: Optional[_NativeBatch] = self._native.next_batch()
        if nb is None:
            raise StopIteration
        raw_in = nb.input_ids
        ptr = raw_in.data_ptr
        return TorchBatch(
            input_ids=torch.from_dlpack(raw_in),
            labels=torch.from_dlpack(nb.labels),
            position_ids=torch.from_dlpack(nb.position_ids),
            cu_seqlens=torch.from_dlpack(nb.cu_seqlens),
            max_seqlen=nb.max_seqlen,
            batch_index=nb.batch_index,
            doc_ids=nb.doc_ids,
            doc_token_counts=nb.doc_token_counts,
            real_tokens=nb.real_tokens,
            pad_tokens=nb.pad_tokens,
            packing_density=nb.packing_density,
            batch_blake3=nb.batch_blake3,
            cursor_bytes=bytes(nb.cursor_bytes),
            input_ids_ptr=ptr,
        )
