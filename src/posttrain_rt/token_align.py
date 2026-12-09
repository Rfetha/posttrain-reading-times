"""Prompt prefix building, sliding-window planning, and Kiegeland subtoken-to-word alignment."""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass

import pandas as pd
from transformers import PreTrainedTokenizerBase

from posttrain_rt.config import MAX_LEN, STRIDE, CheckpointSpec, PromptMode

MINIMAL_CHAT_USER_PROMPT: str = "Continue reading the following text."
MINIMAL_CHAT_SYSTEM_PROMPT: str = "You are a helpful assistant."


@dataclass(frozen=True)
class WindowSpec:
    """Sliding-window slice and scoring start index in the concatenated token sequence."""

    start: int
    end: int
    score_from: int


@dataclass(frozen=True)
class PassageAlignment:
    """Tokenized passage IDs and Kiegeland core-span subtoken mapping per word row."""

    passage_token_ids: list[int]
    word_subtoken_indices: list[list[int]]
    punctuation_merged: list[bool]


def _extract_token_ids(encoded: object) -> list[int]:
    raw_ids = encoded["input_ids"] if isinstance(encoded, Mapping) else encoded
    if hasattr(raw_ids, "tolist"):
        raw_ids = raw_ids.tolist()
    if isinstance(raw_ids, list) and len(raw_ids) == 1 and isinstance(raw_ids[0], list):
        raw_ids = raw_ids[0]
    if not isinstance(raw_ids, Iterable) or isinstance(raw_ids, (str, bytes)):
        raise TypeError(f"Expected sequence of token IDs, got {type(raw_ids).__name__}")
    return [int(tok_id) for tok_id in raw_ids]


def build_prompt_prefix(
    tokenizer: PreTrainedTokenizerBase,
    spec: CheckpointSpec,
    prompt_mode: PromptMode,
) -> list[int]:
    """Build deterministic prefix token IDs for ``raw`` or ``minimal_chat`` mode."""
    if prompt_mode not in ("raw", "minimal_chat"):
        raise ValueError(f"Unsupported prompt_mode: {prompt_mode!r}")

    if prompt_mode == "raw" or not spec.has_chat_template:
        return [int(spec.bos_token_id)]

    if spec.chat_family == "tulu3":
        messages = [{"role": "user", "content": MINIMAL_CHAT_USER_PROMPT}]
    elif spec.chat_family == "chatml":
        messages = [
            {"role": "system", "content": MINIMAL_CHAT_SYSTEM_PROMPT},
            {"role": "user", "content": MINIMAL_CHAT_USER_PROMPT},
        ]
    else:
        raise ValueError(
            f"Checkpoint {spec.repo_id!r} has invalid chat_family {spec.chat_family!r} "
            "for minimal_chat mode."
        )

    encoded = tokenizer.apply_chat_template(
        messages,
        tokenize=True,
        add_generation_prompt=True,
    )
    prefix_ids = _extract_token_ids(encoded)
    if not prefix_ids:
        raise ValueError(f"Chat template for {spec.repo_id!r} produced an empty prefix.")

    # Guard against Olmo-3's default <functions></functions> system prompt leaking in.
    if spec.chat_family == "chatml" and hasattr(tokenizer, "decode"):
        decoded = tokenizer.decode(prefix_ids)
        if isinstance(decoded, str) and "<functions>" in decoded:
            raise ValueError(
                f"Unexpected <functions> default prompt leaked into prefix for {spec.repo_id!r}."
            )

    return prefix_ids


def plan_sliding_windows(
    total_len: int,
    prefix_len: int,
    max_len: int = MAX_LEN,
    stride: int = STRIDE,
) -> list[WindowSpec]:
    """Plan sliding windows so every index in ``[prefix_len, total_len)`` is scored once."""
    if stride <= 0:
        raise ValueError(f"stride must be > 0, got {stride}")
    if max_len <= stride:
        raise ValueError(f"max_len ({max_len}) must be > stride ({stride})")
    if prefix_len < 1:
        raise ValueError(f"prefix_len must be >= 1, got {prefix_len}")
    if prefix_len >= max_len - stride:
        raise ValueError(
            f"prefix_len ({prefix_len}) must be < max_len - stride ({max_len - stride})"
        )
    if total_len <= prefix_len:
        raise ValueError(f"total_len ({total_len}) must be > prefix_len ({prefix_len})")

    windows: list[WindowSpec] = []
    start = 0
    end = min(max_len, total_len)
    windows.append(WindowSpec(start=start, end=end, score_from=prefix_len))

    while end < total_len:
        prev_end = end
        start += stride
        end = min(start + max_len, total_len)
        windows.append(WindowSpec(start=start, end=end, score_from=prev_end))

    return windows


def _has_non_whitespace_edge(
    passage_text: str,
    ts: int,
    te: int,
    core_start: int,
    core_end: int,
) -> bool:
    if ts < core_start and any(not ch.isspace() for ch in passage_text[ts:core_start]):
        return True
    if te > core_end and any(not ch.isspace() for ch in passage_text[core_end:te]):
        return True
    return False


def _collect_word_subtokens(
    passage_text: str,
    core_start: int,
    core_end: int,
    offsets: Sequence[tuple[int, int]],
    start_idx: int,
    stop_after_end: bool,
) -> tuple[list[int], bool]:
    sub_indices: list[int] = []
    merged = False
    for j in range(start_idx, len(offsets)):
        ts, te = offsets[j]
        if stop_after_end and ts >= core_end:
            break
        if max(ts, core_start) < min(te, core_end):
            sub_indices.append(j)
            if _has_non_whitespace_edge(passage_text, ts, te, core_start, core_end):
                merged = True
    return sub_indices, merged


def align_passage_words(
    passage_text: str,
    words_df: pd.DataFrame,
    tokenizer: PreTrainedTokenizerBase,
) -> PassageAlignment:
    """Tokenize ``passage_text`` and align subtokens to each word's core character span."""
    if "core_start" not in words_df.columns or "core_end" not in words_df.columns:
        raise KeyError("words_df must contain 'core_start' and 'core_end' columns.")

    text_len = len(passage_text)
    word_spans: list[tuple[int, int]] = [
        (int(cs), int(ce))
        for cs, ce in zip(
            words_df["core_start"].tolist(),
            words_df["core_end"].tolist(),
            strict=True,
        )
    ]
    for cs, ce in word_spans:
        if cs < 0 or ce < cs or ce > text_len:
            raise ValueError(
                f"Invalid core span ({cs}, {ce}) for passage_text of length {text_len}."
            )

    encoded = tokenizer(
        passage_text,
        add_special_tokens=False,
        return_offsets_mapping=True,
    )
    if "offset_mapping" not in encoded:
        raise ValueError("Tokenizer output missing 'offset_mapping'; use a fast tokenizer.")

    passage_token_ids = _extract_token_ids(encoded["input_ids"])
    raw_offsets = encoded["offset_mapping"]
    if hasattr(raw_offsets, "tolist"):
        raw_offsets = raw_offsets.tolist()
    offsets: list[tuple[int, int]] = [(int(ts), int(te)) for ts, te in raw_offsets]

    if len(offsets) != len(passage_token_ids):
        raise ValueError(
            f"Token/offset length mismatch: {len(passage_token_ids)} vs {len(offsets)}."
        )

    is_monotonic = all(
        word_spans[i][0] <= word_spans[i + 1][0] for i in range(len(word_spans) - 1)
    ) and all(
        offsets[j][0] <= offsets[j + 1][0] and offsets[j][1] <= offsets[j + 1][1]
        for j in range(len(offsets) - 1)
    )

    word_subtoken_indices: list[list[int]] = []
    punctuation_merged: list[bool] = []
    tok_ptr = 0
    n_tokens = len(offsets)

    for core_start, core_end in word_spans:
        if core_start == core_end:
            word_subtoken_indices.append([])
            punctuation_merged.append(False)
            continue
        if is_monotonic:
            while tok_ptr < n_tokens and offsets[tok_ptr][1] <= core_start:
                tok_ptr += 1
            start_idx = tok_ptr
        else:
            start_idx = 0

        sub_indices, merged = _collect_word_subtokens(
            passage_text=passage_text,
            core_start=core_start,
            core_end=core_end,
            offsets=offsets,
            start_idx=start_idx,
            stop_after_end=is_monotonic,
        )
        word_subtoken_indices.append(sub_indices)
        punctuation_merged.append(merged)

    return PassageAlignment(
        passage_token_ids=passage_token_ids,
        word_subtoken_indices=word_subtoken_indices,
        punctuation_merged=punctuation_merged,
    )
