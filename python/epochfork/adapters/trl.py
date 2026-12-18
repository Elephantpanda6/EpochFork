"""HuggingFace TRL adapter: SFT assistant loss-mask bitmaps, DPO pair grouping, and GRPO packing."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Mapping, Optional, Sequence

from epochfork.adapters import _get_native
from epochfork.debug import check_failpoint, check_invariant, record_event

__all__ = [
    "TrlAdapterConfig",
    "SftPackedSample",
    "DpoPairBatch",
    "GrpoGroupBatch",
    "TrlSftDpoGrpoAdapter",
]


@dataclass
class TrlAdapterConfig:
    """Configuration for `TrlSftDpoGrpoAdapter`."""

    seq_len: int = 2048
    pad_token_id: int = 0
    ignore_index: int = -100
    eos_token_id: int = 2
    assistant_roles: tuple[str, ...] = ("assistant",)
    max_group_size: int = 16
    advantage_eps: float = 1e-6

    def validate(self) -> None:
        if self.seq_len < 2:
            raise ValueError(f"seq_len must be >= 2, got {self.seq_len}")
        if self.max_group_size < 1:
            raise ValueError(f"max_group_size must be >= 1, got {self.max_group_size}")
        if not self.assistant_roles:
            raise ValueError("assistant_roles must contain at least one role")
        if self.advantage_eps <= 0.0 or not math.isfinite(self.advantage_eps):
            raise ValueError(f"advantage_eps must be finite and > 0, got {self.advantage_eps}")


@dataclass(frozen=True)
class SftPackedSample:
    """Assistant-masked SFT sequence (single or multi-conversation packed) with bit-packed mask."""

    input_ids: tuple[int, ...]
    labels: tuple[int, ...]
    loss_mask: tuple[int, ...]  # 1 = compute loss (assistant token), 0 = masked
    packed_bitmap_bytes: bytes
    cu_seqlens: tuple[int, ...]
    assistant_token_count: int
    total_token_count: int
    doc_ids: tuple[int, ...]

    @staticmethod
    def unpack_bitmap(bitmap_bytes: bytes, length: int) -> list[int]:
        bits: list[int] = []
        for idx in range(length):
            byte_val = bitmap_bytes[idx // 8]
            bits.append((byte_val >> (idx % 8)) & 1)
        return bits


@dataclass(frozen=True)
class DpoPairBatch:
    """Aligned batch of DPO `(prompt, chosen, rejected)` preference pairs with assistant masks."""

    pair_ids: tuple[str, ...]
    prompt_ids: tuple[tuple[int, ...], ...]
    chosen_ids: tuple[tuple[int, ...], ...]
    chosen_labels: tuple[tuple[int, ...], ...]
    chosen_loss_mask: tuple[tuple[int, ...], ...]
    rejected_ids: tuple[tuple[int, ...], ...]
    rejected_labels: tuple[tuple[int, ...], ...]
    rejected_loss_mask: tuple[tuple[int, ...], ...]
    doc_ids: tuple[int, ...]


@dataclass(frozen=True)
class GrpoGroupBatch:
    """Packed GRPO completion groups with group-normalized advantages and completion masks."""

    prompt_ids: tuple[tuple[int, ...], ...]
    completion_input_ids: tuple[tuple[int, ...], ...]
    completion_masks: tuple[tuple[int, ...], ...]
    rewards: tuple[float, ...]
    advantages: tuple[float, ...]
    group_offsets: tuple[int, ...]  # CSR-style boundaries into completion_input_ids
    prompt_doc_ids: tuple[int, ...]


def _pack_bits_le(bits: Sequence[int]) -> bytes:
    out = bytearray((len(bits) + 7) // 8)
    for idx, bit in enumerate(bits):
        if bit:
            out[idx // 8] |= 1 << (idx % 8)
    return bytes(out)


class TrlSftDpoGrpoAdapter:
    """Builds SFT assistant loss-mask bitmaps, DPO preference pairs, and GRPO completion groups."""

    def __init__(
        self,
        config: Optional[TrlAdapterConfig] = None,
        *,
        use_native: Optional[bool] = None,
    ) -> None:
        self.config = config if config is not None else TrlAdapterConfig()
        self.config.validate()
        self._use_native = use_native

    @property
    def using_native(self) -> bool:
        return _get_native(self._use_native) is not None

    def create_native_replay_buffer(
        self,
        *,
        capacity: int = 1024,
        max_policy_lag: int = 4,
        max_kl: float = 0.25,
    ) -> Any:
        """Creates a native Rust `NativePolicyReplayBuffer` when compiled, else returns `None`."""
        native = _get_native(self._use_native)
        if native is None:
            return None
        return native.NativePolicyReplayBuffer(int(capacity), int(max_policy_lag), float(max_kl))

    def build_sft_loss_mask(
        self,
        turns: Sequence[Mapping[str, Any]],
        *,
        doc_id: int = 0,
        assistant_roles: Optional[Sequence[str]] = None,
    ) -> SftPackedSample:
        """Builds token-level assistant-only loss mask & bit-packed bitmap for a multi-turn sample.

        Each turn mapping must contain `"role": str` and `"tokens": Sequence[int]`.
        """
        check_failpoint("trl.sft.build_mask")
        roles = set(assistant_roles if assistant_roles is not None else self.config.assistant_roles)
        input_ids: list[int] = []
        labels: list[int] = []
        loss_mask: list[int] = []

        for turn in turns:
            role = str(turn["role"])
            tokens = [int(t) for t in turn["tokens"]]
            is_assistant = role in roles
            for tok in tokens:
                if len(input_ids) >= self.config.seq_len:
                    break
                input_ids.append(tok)
                if is_assistant:
                    labels.append(tok)
                    loss_mask.append(1)
                else:
                    labels.append(self.config.ignore_index)
                    loss_mask.append(0)
            if len(input_ids) >= self.config.seq_len:
                break

        bitmap = _pack_bits_le(loss_mask)
        sample = SftPackedSample(
            input_ids=tuple(input_ids),
            labels=tuple(labels),
            loss_mask=tuple(loss_mask),
            packed_bitmap_bytes=bitmap,
            cu_seqlens=(0, len(input_ids)),
            assistant_token_count=sum(loss_mask),
            total_token_count=len(input_ids),
            doc_ids=(int(doc_id),),
        )
        record_event(
            "trl",
            "build_sft_loss_mask",
            f"tokens={sample.total_token_count} assistant={sample.assistant_token_count}",
        )
        return sample

    def pack_sft_batch(
        self,
        conversations: Sequence[Mapping[str, Any]],
    ) -> list[SftPackedSample]:
        """Packs multiple multi-turn SFT conversations into `seq_len` bins with `cu_seqlens`."""
        bins: list[SftPackedSample] = []
        cur_ids: list[int] = []
        cur_labels: list[int] = []
        cur_mask: list[int] = []
        cur_cu: list[int] = [0]
        cur_docs: list[int] = []

        def _flush_bin() -> None:
            nonlocal cur_ids, cur_labels, cur_mask, cur_cu, cur_docs
            if not cur_ids:
                return
            pad_needed = self.config.seq_len - len(cur_ids)
            padded_ids = cur_ids + [self.config.pad_token_id] * pad_needed
            padded_labels = cur_labels + [self.config.ignore_index] * pad_needed
            padded_mask = cur_mask + [0] * pad_needed
            bins.append(
                SftPackedSample(
                    input_ids=tuple(padded_ids),
                    labels=tuple(padded_labels),
                    loss_mask=tuple(padded_mask),
                    packed_bitmap_bytes=_pack_bits_le(padded_mask),
                    cu_seqlens=tuple(cur_cu),
                    assistant_token_count=sum(cur_mask),
                    total_token_count=len(cur_ids),
                    doc_ids=tuple(cur_docs),
                )
            )
            cur_ids = []
            cur_labels = []
            cur_mask = []
            cur_cu = [0]
            cur_docs = []

        for idx, conv in enumerate(conversations):
            doc_id = int(conv.get("doc_id", idx))
            built = self.build_sft_loss_mask(conv["turns"], doc_id=doc_id)
            if built.total_token_count == 0:
                continue
            if cur_ids and len(cur_ids) + built.total_token_count > self.config.seq_len:
                _flush_bin()
            cur_ids.extend(built.input_ids)
            cur_labels.extend(built.labels)
            cur_mask.extend(built.loss_mask)
            cur_cu.append(len(cur_ids))
            cur_docs.append(doc_id)

        _flush_bin()
        return bins

    def group_dpo_pairs(
        self,
        examples: Sequence[Mapping[str, Any]],
    ) -> DpoPairBatch:
        """Groups `(prompt_tokens, chosen_tokens, rejected_tokens)` into an aligned DPO pair batch."""
        check_failpoint("trl.dpo.group_pairs")
        check_invariant("trl", len(examples) > 0, "DPO pair batch must contain at least one pair")

        pair_ids: list[str] = []
        prompts: list[tuple[int, ...]] = []
        chosen_seqs: list[tuple[int, ...]] = []
        chosen_lbls: list[tuple[int, ...]] = []
        chosen_masks: list[tuple[int, ...]] = []
        rejected_seqs: list[tuple[int, ...]] = []
        rejected_lbls: list[tuple[int, ...]] = []
        rejected_masks: list[tuple[int, ...]] = []
        doc_ids: list[int] = []

        for idx, ex in enumerate(examples):
            prompt = [int(t) for t in ex["prompt_tokens"]]
            chosen = [int(t) for t in ex["chosen_tokens"]]
            rejected = [int(t) for t in ex["rejected_tokens"]]
            check_invariant(
                "trl",
                len(chosen) > 0 and len(rejected) > 0,
                f"DPO pair {idx} must have non-empty chosen and rejected completions",
            )

            c_full = (prompt + chosen)[: self.config.seq_len]
            r_full = (prompt + rejected)[: self.config.seq_len]
            prompt_len = min(len(prompt), self.config.seq_len)

            c_mask = [0] * prompt_len + [1] * max(0, len(c_full) - prompt_len)
            r_mask = [0] * prompt_len + [1] * max(0, len(r_full) - prompt_len)
            c_lbl = [
                tok if m else self.config.ignore_index for tok, m in zip(c_full, c_mask)
            ]
            r_lbl = [
                tok if m else self.config.ignore_index for tok, m in zip(r_full, r_mask)
            ]

            pair_ids.append(str(ex.get("pair_id", f"pair-{idx}")))
            prompts.append(tuple(prompt[: self.config.seq_len]))
            chosen_seqs.append(tuple(c_full))
            chosen_lbls.append(tuple(c_lbl))
            chosen_masks.append(tuple(c_mask))
            rejected_seqs.append(tuple(r_full))
            rejected_lbls.append(tuple(r_lbl))
            rejected_masks.append(tuple(r_mask))
            doc_ids.append(int(ex.get("doc_id", idx)))

        batch = DpoPairBatch(
            pair_ids=tuple(pair_ids),
            prompt_ids=tuple(prompts),
            chosen_ids=tuple(chosen_seqs),
            chosen_labels=tuple(chosen_lbls),
            chosen_loss_mask=tuple(chosen_masks),
            rejected_ids=tuple(rejected_seqs),
            rejected_labels=tuple(rejected_lbls),
            rejected_loss_mask=tuple(rejected_masks),
            doc_ids=tuple(doc_ids),
        )
        record_event("trl", "group_dpo_pairs", f"pairs={len(pair_ids)}")
        return batch

    def pack_grpo_groups(
        self,
        groups: Sequence[Mapping[str, Any]],
        *,
        normalize_advantages: bool = True,
    ) -> GrpoGroupBatch:
        """Packs GRPO prompt completion groups and computes group-relative advantages."""
        check_failpoint("trl.grpo.pack_groups")
        check_invariant("trl", len(groups) > 0, "GRPO groups must be non-empty")

        prompt_ids: list[tuple[int, ...]] = []
        completion_inputs: list[tuple[int, ...]] = []
        completion_masks: list[tuple[int, ...]] = []
        rewards: list[float] = []
        advantages: list[float] = []
        offsets: list[int] = [0]
        doc_ids: list[int] = []

        for g_idx, grp in enumerate(groups):
            prompt = [int(t) for t in grp["prompt_tokens"]]
            completions = grp["completions"]
            grp_rewards = [float(r) for r in grp["rewards"]]
            check_invariant(
                "trl",
                len(completions) == len(grp_rewards) and len(completions) > 0,
                f"GRPO group {g_idx} completions ({len(completions)}) must match rewards ({len(grp_rewards)})",
            )
            check_invariant(
                "trl",
                len(completions) <= self.config.max_group_size,
                f"GRPO group {g_idx} size {len(completions)} exceeds max_group_size={self.config.max_group_size}",
            )

            mean_r = sum(grp_rewards) / len(grp_rewards)
            var_r = sum((r - mean_r) ** 2 for r in grp_rewards) / len(grp_rewards)
            std_r = math.sqrt(var_r)

            prompt_ids.append(tuple(prompt[: self.config.seq_len]))
            doc_ids.append(int(grp.get("doc_id", g_idx)))

            for comp, rew in zip(completions, grp_rewards):
                comp_toks = [int(t) for t in comp]
                full = (prompt + comp_toks)[: self.config.seq_len]
                p_len = min(len(prompt), self.config.seq_len)
                mask = [0] * p_len + [1] * max(0, len(full) - p_len)
                adv = (
                    (rew - mean_r) / (std_r + self.config.advantage_eps)
                    if normalize_advantages
                    else (rew - mean_r)
                )
                completion_inputs.append(tuple(full))
                completion_masks.append(tuple(mask))
                rewards.append(rew)
                advantages.append(adv)

            offsets.append(len(completion_inputs))

        batch = GrpoGroupBatch(
            prompt_ids=tuple(prompt_ids),
            completion_input_ids=tuple(completion_inputs),
            completion_masks=tuple(completion_masks),
            rewards=tuple(rewards),
            advantages=tuple(advantages),
            group_offsets=tuple(offsets),
            prompt_doc_ids=tuple(doc_ids),
        )
        record_event(
            "trl",
            "pack_grpo_groups",
            f"groups={len(groups)} total_completions={len(completion_inputs)}",
        )
        return batch
