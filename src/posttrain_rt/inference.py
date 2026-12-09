"""Single-pass bf16/float32 T-grid inference and validation logit extraction."""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    PreTrainedModel,
    PreTrainedTokenizerBase,
)

from posttrain_rt.config import MAX_LEN, STRIDE, T_GRID, CheckpointSpec, PromptMode, temp_col_suffix
from posttrain_rt.token_align import (
    PassageAlignment,
    WindowSpec,
    align_passage_words,
    build_prompt_prefix,
    plan_sliding_windows,
)

LN2: float = math.log(2.0)
_MIN_CHUNK_SIZE: int = 32
_REQUIRED_TEXTS_COLS: tuple[str, ...] = (
    "corpus",
    "text_id",
    "word_id",
    "word",
    "core_start",
    "core_end",
)
_REQUIRED_PASSAGES_COLS: tuple[str, ...] = ("corpus", "text_id", "text_full")


def load_model_and_tokenizer(
    spec: CheckpointSpec,
    device_map: str | None = "auto",
    dtype: torch.dtype = torch.bfloat16,
) -> tuple[PreTrainedModel, PreTrainedTokenizerBase]:
    """Load an unquantized causal LM in ``eval()`` mode alongside its fast tokenizer."""
    tokenizer: PreTrainedTokenizerBase = AutoTokenizer.from_pretrained(
        spec.repo_id,
        use_fast=True,
    )
    if getattr(tokenizer, "is_fast", True) is False:
        raise ValueError(f"Expected a fast tokenizer for {spec.repo_id!r}, got slow tokenizer.")

    load_kwargs: dict[str, object] = {"dtype": dtype}
    if device_map is not None:
        load_kwargs["device_map"] = device_map

    model: PreTrainedModel = AutoModelForCausalLM.from_pretrained(spec.repo_id, **load_kwargs)
    if getattr(model.config, "quantization_config", None) is not None or bool(
        getattr(model, "is_quantized", False)
    ):
        raise ValueError(
            f"Quantized model detected for {spec.repo_id!r}; unquantized precision is required."
        )

    model.eval()
    return model, tokenizer


def _validate_t_grid(t_grid: Sequence[float]) -> tuple[float, ...]:
    temps = tuple(float(t) for t in t_grid)
    if not temps or any((not math.isfinite(t)) or t <= 0.0 for t in temps):
        raise ValueError(f"t_grid must contain positive finite temperatures, got {t_grid!r}")
    return temps


def _run_with_oom_chunk_backoff[T](chunk_size: int, fn: Callable[[int], T]) -> T:
    if chunk_size < 1:
        raise ValueError(f"chunk_size must be >= 1, got {chunk_size}")
    current_chunk = chunk_size
    while True:
        try:
            return fn(current_chunk)
        except torch.cuda.OutOfMemoryError:
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            if current_chunk <= _MIN_CHUNK_SIZE:
                raise
            current_chunk = max(_MIN_CHUNK_SIZE, current_chunk // 2)


def compute_t_grid_metrics_from_logits(
    logits_f32: torch.Tensor,
    target_ids: torch.Tensor,
    t_grid: Sequence[float] = T_GRID,
    chunk_size: int = 256,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute float32 surprisal and next-token entropy (in bits) across ``t_grid``.

    Uses mini-chunks along the sequence dimension and halves ``chunk_size`` down to
    32 on ``torch.cuda.OutOfMemoryError`` before re-raising.
    """
    if logits_f32.ndim != 2:
        raise ValueError(f"Expected 2D logits tensor [N, V], got shape {tuple(logits_f32.shape)}")
    if target_ids.ndim != 1 or target_ids.shape[0] != logits_f32.shape[0]:
        raise ValueError(
            f"target_ids shape {tuple(target_ids.shape)} does not match "
            f"logits batch size {logits_f32.shape[0]}"
        )
    temps = _validate_t_grid(t_grid)
    n_tokens = int(logits_f32.shape[0])
    n_temps = len(temps)
    if n_tokens == 0:
        return (
            np.empty((0, n_temps), dtype=np.float32),
            np.empty((0, n_temps), dtype=np.float32),
        )

    targets_dev = target_ids.to(device=logits_f32.device, dtype=torch.long)

    def _run_chunks(cur_chunk: int) -> tuple[np.ndarray, np.ndarray]:
        with torch.inference_mode():
            surprisal_out = torch.empty((n_tokens, n_temps), dtype=torch.float32, device="cpu")
            entropy_out = torch.empty((n_tokens, n_temps), dtype=torch.float32, device="cpu")

            for start in range(0, n_tokens, cur_chunk):
                end = min(start + cur_chunk, n_tokens)
                chunk = logits_f32[start:end]
                if chunk.dtype != torch.float32:
                    chunk = chunk.to(dtype=torch.float32)
                chunk_targets = targets_dev[start:end]
                ar = torch.arange(end - start, device=chunk.device)

                for t_idx, temp in enumerate(temps):
                    log_probs = F.log_softmax(chunk / temp, dim=-1)
                    token_surprisal = -log_probs[ar, chunk_targets] / LN2
                    entropy_terms = log_probs.exp() * log_probs
                    entropy_terms.masked_fill_(log_probs == float("-inf"), 0.0)
                    token_entropy = -entropy_terms.sum(dim=-1) / LN2

                    surprisal_out[start:end, t_idx] = token_surprisal.detach().cpu()
                    entropy_out[start:end, t_idx] = token_entropy.detach().cpu()

            return surprisal_out.numpy(), entropy_out.numpy()

    return _run_with_oom_chunk_backoff(chunk_size, _run_chunks)


def _get_model_input_device(model: PreTrainedModel) -> torch.device:
    embed = model.get_input_embeddings() if hasattr(model, "get_input_embeddings") else None
    weight = getattr(embed, "weight", None)
    if isinstance(weight, torch.Tensor) and weight.device.type != "meta":
        return weight.device
    device = getattr(model, "device", None)
    if isinstance(device, torch.device) and device.type != "meta":
        return device
    for param in model.parameters():
        if param.device.type != "meta":
            return param.device
    return torch.device("cpu")


def _validate_and_index_passages(
    texts_df: pd.DataFrame,
    passages_df: pd.DataFrame,
) -> tuple[dict[tuple[str, str], str], dict[tuple[str, str], list[int]]]:
    missing_texts = [c for c in _REQUIRED_TEXTS_COLS if c not in texts_df.columns]
    if missing_texts:
        raise KeyError(f"texts_df missing required columns: {missing_texts}")
    missing_passages = [c for c in _REQUIRED_PASSAGES_COLS if c not in passages_df.columns]
    if missing_passages:
        raise KeyError(f"passages_df missing required columns: {missing_passages}")

    passage_map: dict[tuple[str, str], str] = {}
    p_corpora = passages_df["corpus"].astype(str).tolist()
    p_tids = passages_df["text_id"].astype(str).tolist()
    p_texts = passages_df["text_full"].astype(str).tolist()
    for corpus_val, tid_val, text_full in zip(p_corpora, p_tids, p_texts, strict=True):
        key = (corpus_val, tid_val)
        if key in passage_map:
            raise ValueError(f"Duplicate passage key in passages_df: {key!r}")
        passage_map[key] = text_full

    group_positions: dict[tuple[str, str], list[int]] = {}
    t_corpora = texts_df["corpus"].astype(str).tolist()
    t_tids = texts_df["text_id"].astype(str).tolist()
    for row_pos, (corpus_val, tid_val) in enumerate(zip(t_corpora, t_tids, strict=True)):
        key = (corpus_val, tid_val)
        if key not in passage_map:
            raise KeyError(f"Missing passage in passages_df for key {key!r}")
        group_positions.setdefault(key, []).append(row_pos)

    return passage_map, group_positions


def _forward_window_logits(
    model: PreTrainedModel,
    full_ids: Sequence[int],
    win: WindowSpec,
    input_device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Run one window forward pass and return detached scored-slice ``(logits, targets)``."""
    with torch.inference_mode():
        window_ids = torch.tensor(
            [full_ids[win.start : win.end]],
            dtype=torch.long,
            device=input_device,
        )
        outputs = model(input_ids=window_ids, use_cache=False)
        logits_full = outputs.logits
        del outputs

        window_len = win.end - win.start
        p_start = win.score_from - win.start - 1
        p_end = window_len - 1
        win_logits = logits_full[0, p_start:p_end, :]
        if (p_end - p_start) < window_len:
            win_logits = win_logits.clone()
        del logits_full

        win_targets = window_ids[0, win.score_from - win.start : window_len].clone()
        del window_ids
        return win_logits, win_targets


def _score_passage_tokens(
    model: PreTrainedModel,
    prefix_ids: Sequence[int],
    alignment: PassageAlignment,
    temps: Sequence[float],
    chunk_size: int,
    max_len: int,
    stride: int,
    input_device: torch.device,
) -> tuple[np.ndarray, np.ndarray, set[int]]:
    passage_ids = alignment.passage_token_ids
    passage_len = len(passage_ids)
    n_temps = len(temps)
    if passage_len == 0:
        return (
            np.empty((0, n_temps), dtype=np.float32),
            np.empty((0, n_temps), dtype=np.float32),
            set(),
        )

    prefix_len = len(prefix_ids)
    full_ids = list(prefix_ids) + passage_ids
    windows = plan_sliding_windows(
        total_len=len(full_ids),
        prefix_len=prefix_len,
        max_len=max_len,
        stride=stride,
    )
    seam_passage_indices = {w.score_from - prefix_len for w in windows if w.start > 0}
    passage_surprisal = np.empty((passage_len, n_temps), dtype=np.float32)
    passage_entropy = np.empty((passage_len, n_temps), dtype=np.float32)

    for win in windows:
        win_logits, win_targets = _forward_window_logits(
            model, full_ids, win, input_device
        )
        win_surp, win_ent = compute_t_grid_metrics_from_logits(
            win_logits, win_targets, t_grid=temps, chunk_size=chunk_size
        )
        del win_logits, win_targets
        p_lo = win.score_from - prefix_len
        p_hi = win.end - prefix_len
        passage_surprisal[p_lo:p_hi] = win_surp
        passage_entropy[p_lo:p_hi] = win_ent

    return passage_surprisal, passage_entropy, seam_passage_indices


def score_corpus(
    model: PreTrainedModel,
    tokenizer: PreTrainedTokenizerBase,
    spec: CheckpointSpec,
    texts_df: pd.DataFrame,
    passages_df: pd.DataFrame,
    prompt_mode: PromptMode,
    t_grid: Sequence[float] = T_GRID,
    chunk_size: int = 256,
    max_len: int = MAX_LEN,
    stride: int = STRIDE,
) -> pd.DataFrame:
    """Compute word-level surprisal and next-token entropy (bits) across ``t_grid``."""
    temps = _validate_t_grid(t_grid)
    if chunk_size < 1:
        raise ValueError(f"chunk_size must be >= 1, got {chunk_size}")
    passage_map, group_positions = _validate_and_index_passages(texts_df, passages_df)

    n_rows = len(texts_df)
    n_temps = len(temps)
    n_subtokens_arr = np.zeros(n_rows, dtype=np.int16)
    punct_merged_arr = np.zeros(n_rows, dtype=bool)
    window_boundary_arr = np.zeros(n_rows, dtype=bool)
    surprisal_mat = np.full((n_rows, n_temps), np.nan, dtype=np.float32)
    entropy_first_mat = np.full((n_rows, n_temps), np.nan, dtype=np.float32)
    entropy_mean_mat = np.full((n_rows, n_temps), np.nan, dtype=np.float32)

    if n_rows > 0:
        prefix_ids = build_prompt_prefix(tokenizer, spec, prompt_mode)
        input_device = _get_model_input_device(model)

        for key, pos_list in group_positions.items():
            group_df = texts_df.iloc[pos_list]
            alignment = align_passage_words(passage_map[key], group_df, tokenizer)
            passage_surprisal, passage_entropy, seam_passage_indices = _score_passage_tokens(
                model=model,
                prefix_ids=prefix_ids,
                alignment=alignment,
                temps=temps,
                chunk_size=chunk_size,
                max_len=max_len,
                stride=stride,
                input_device=input_device,
            )

            for local_i, row_pos in enumerate(pos_list):
                sub_indices = alignment.word_subtoken_indices[local_i]
                n_sub = len(sub_indices)
                n_subtokens_arr[row_pos] = np.int16(n_sub)
                punct_merged_arr[row_pos] = bool(alignment.punctuation_merged[local_i])
                if n_sub == 0:
                    window_boundary_arr[row_pos] = False
                    continue

                idx_arr = np.asarray(sub_indices, dtype=np.intp)
                window_boundary_arr[row_pos] = any(
                    tok_idx in seam_passage_indices for tok_idx in sub_indices
                )
                surprisal_mat[row_pos] = passage_surprisal[idx_arr].sum(axis=0, dtype=np.float32)
                entropy_first_mat[row_pos] = passage_entropy[sub_indices[0]]
                entropy_mean_mat[row_pos] = passage_entropy[idx_arr].mean(
                    axis=0, dtype=np.float32
                )

    word_id_vals = (
        np.asarray(texts_df["word_id"].tolist(), dtype=np.int32)
        if n_rows > 0
        else np.empty(0, dtype=np.int32)
    )
    corpus_vals = texts_df["corpus"].astype(str).tolist() if n_rows > 0 else []
    text_id_vals = texts_df["text_id"].astype(str).tolist() if n_rows > 0 else []
    word_vals = (
        ["" if pd.isna(v) else str(v) for v in texts_df["word"].tolist()] if n_rows > 0 else []
    )

    columns: dict[str, pd.Series] = {
        "corpus": pd.Series(corpus_vals, dtype="string"),
        "text_id": pd.Series(text_id_vals, dtype="string"),
        "word_id": pd.Series(word_id_vals, dtype="int32"),
        "word": pd.Series(word_vals, dtype="string"),
        "n_subtokens": pd.Series(n_subtokens_arr, dtype="int16"),
        "punctuation_merged": pd.Series(punct_merged_arr, dtype="bool"),
        "window_boundary": pd.Series(window_boundary_arr, dtype="bool"),
    }
    suffixes = [temp_col_suffix(temp) for temp in temps]
    for t_idx, suf in enumerate(suffixes):
        columns[f"surprisal_{suf}"] = pd.Series(surprisal_mat[:, t_idx], dtype="float32")
    for t_idx, suf in enumerate(suffixes):
        columns[f"entropy_first_{suf}"] = pd.Series(entropy_first_mat[:, t_idx], dtype="float32")
    for t_idx, suf in enumerate(suffixes):
        columns[f"entropy_mean_{suf}"] = pd.Series(entropy_mean_mat[:, t_idx], dtype="float32")

    return pd.DataFrame(columns)


def _compute_val_logit_chunk_outputs(
    kept_logits: torch.Tensor,
    kept_targets: torch.Tensor,
    chunk_size: int = 256,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    n_tok = int(kept_logits.shape[0])
    vocab_size = int(kept_logits.shape[1])
    targets_dev = kept_targets.to(device=kept_logits.device, dtype=torch.long)

    def _run_chunks(cur_chunk: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        with torch.inference_mode():
            logits_f16_cpu = torch.empty((n_tok, vocab_size), dtype=torch.float16, device="cpu")
            target_lp_cpu = torch.empty((n_tok,), dtype=torch.float32, device="cpu")
            abs_err_cpu = torch.empty((n_tok,), dtype=torch.float32, device="cpu")

            for start in range(0, n_tok, cur_chunk):
                end = min(start + cur_chunk, n_tok)
                chunk_f32 = kept_logits[start:end].to(dtype=torch.float32)
                chunk_targets = targets_dev[start:end]
                ar = torch.arange(end - start, device=chunk_f32.device)

                target_lp_f32 = F.log_softmax(chunk_f32, dim=-1)[ar, chunk_targets]
                chunk_f16 = chunk_f32.to(dtype=torch.float16)
                lp_from_f16 = F.log_softmax(
                    chunk_f16.to(dtype=torch.float32), dim=-1
                )[ar, chunk_targets]
                abs_err_bits = (lp_from_f16 - target_lp_f32).abs() / LN2

                logits_f16_cpu[start:end] = chunk_f16.detach().cpu()
                target_lp_cpu[start:end] = target_lp_f32.detach().cpu()
                abs_err_cpu[start:end] = abs_err_bits.detach().cpu()

            return logits_f16_cpu.numpy(), target_lp_cpu.numpy(), abs_err_cpu.numpy()

    return _run_with_oom_chunk_backoff(chunk_size, _run_chunks)


def _extract_passage_validation_logits(
    model: PreTrainedModel,
    prefix_ids: Sequence[int],
    alignment: PassageAlignment,
    group_word_ids: Sequence[int],
    max_len: int,
    stride: int,
    input_device: torch.device,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None:
    passage_ids = alignment.passage_token_ids
    if not passage_ids:
        return None

    kept_by_tok: dict[int, list[tuple[int, int]]] = {}
    n_kept_passage = 0
    for wid, sub_indices in zip(group_word_ids, alignment.word_subtoken_indices, strict=True):
        for tok_idx in sub_indices:
            kept_by_tok.setdefault(tok_idx, []).append((n_kept_passage, wid))
            n_kept_passage += 1

    if n_kept_passage == 0:
        return None

    prefix_len = len(prefix_ids)
    full_ids = list(prefix_ids) + passage_ids
    windows = plan_sliding_windows(
        total_len=len(full_ids),
        prefix_len=prefix_len,
        max_len=max_len,
        stride=stride,
    )

    p_logits_f16: np.ndarray | None = None
    p_target_ids = np.empty((n_kept_passage,), dtype=np.int32)
    p_target_lp = np.empty((n_kept_passage,), dtype=np.float32)
    p_word_ids = np.empty((n_kept_passage,), dtype=np.int32)
    p_abs_err = np.empty((n_kept_passage,), dtype=np.float32)

    for win in windows:
        p_lo = win.score_from - prefix_len
        p_hi = win.end - prefix_len
        win_rel_indices: list[int] = []
        win_order_positions: list[int] = []
        win_wids: list[int] = []

        for tok_idx in range(p_lo, p_hi):
            entries = kept_by_tok.get(tok_idx)
            if not entries:
                continue
            rel_idx = tok_idx - p_lo
            for order_pos, wid in entries:
                win_rel_indices.append(rel_idx)
                win_order_positions.append(order_pos)
                win_wids.append(wid)

        if not win_rel_indices:
            continue

        win_logits, win_targets = _forward_window_logits(
            model, full_ids, win, input_device
        )
        rel_tensor = torch.tensor(win_rel_indices, dtype=torch.long, device=win_logits.device)
        kept_logits = win_logits[rel_tensor]
        kept_targets = win_targets[rel_tensor.to(device=win_targets.device)]
        del win_logits, win_targets, rel_tensor

        if p_logits_f16 is None:
            p_logits_f16 = np.empty(
                (n_kept_passage, int(kept_logits.shape[1])), dtype=np.float16
            )

        f16_np, lp_f32_np, err_np = _compute_val_logit_chunk_outputs(
            kept_logits, kept_targets, chunk_size=256
        )
        kept_target_ids_np = kept_targets.detach().cpu().numpy().astype(np.int32)
        del kept_logits, kept_targets

        order_arr = np.asarray(win_order_positions, dtype=np.intp)
        p_logits_f16[order_arr] = f16_np
        p_target_ids[order_arr] = kept_target_ids_np
        p_target_lp[order_arr] = lp_f32_np
        p_word_ids[order_arr] = np.asarray(win_wids, dtype=np.int32)
        p_abs_err[order_arr] = err_np

    if p_logits_f16 is None:
        raise RuntimeError("No validation logits collected despite non-empty core-token map.")
    return p_logits_f16, p_target_ids, p_target_lp, p_word_ids, p_abs_err


def extract_validation_logits(
    model: PreTrainedModel,
    tokenizer: PreTrainedTokenizerBase,
    spec: CheckpointSpec,
    val_texts_df: pd.DataFrame,
    val_passages_df: pd.DataFrame,
    prompt_mode: PromptMode,
    max_len: int = MAX_LEN,
    stride: int = STRIDE,
) -> tuple[dict[str, np.ndarray], dict[str, object]]:
    """Extract float16 logits and float32 T=1.0 target log-probs for Kiegeland core tokens.

    Stores ``target_log_prob_f32`` as exact ``float32`` natural log-probabilities
    (``F.log_softmax(logits_f32, dim=-1)[target]`` at ``T=1.0``) and records
    ``max_abs_err_bits`` / ``mean_abs_err_bits`` comparing ``float16`` roundtrip
    log-probabilities against ``target_log_prob_f32`` divided by ``ln(2)``.
    """
    passage_map, group_positions = _validate_and_index_passages(val_texts_df, val_passages_df)
    vocab_size = int(getattr(model.config, "vocab_size", spec.vocab_size))

    corpus_names: list[str] = []
    corpus_to_idx: dict[str, int] = {}
    text_ids: list[str] = []
    text_id_to_idx: dict[str, int] = {}

    if len(val_texts_df) > 0:
        for corpus_val in val_texts_df["corpus"].astype(str).tolist():
            if corpus_val not in corpus_to_idx:
                corpus_to_idx[corpus_val] = len(corpus_names)
                corpus_names.append(corpus_val)
        for tid_val in val_texts_df["text_id"].astype(str).tolist():
            if tid_val not in text_id_to_idx:
                text_id_to_idx[tid_val] = len(text_ids)
                text_ids.append(tid_val)

    logits_f16_chunks: list[np.ndarray] = []
    target_ids_chunks: list[np.ndarray] = []
    target_lp_f32_chunks: list[np.ndarray] = []
    corpus_idx_chunks: list[np.ndarray] = []
    text_id_idx_chunks: list[np.ndarray] = []
    word_id_chunks: list[np.ndarray] = []
    abs_err_chunks: list[np.ndarray] = []

    if len(val_texts_df) > 0:
        prefix_ids = build_prompt_prefix(tokenizer, spec, prompt_mode)
        input_device = _get_model_input_device(model)

        for (corpus_val, tid_val), pos_list in group_positions.items():
            group_df = val_texts_df.iloc[pos_list]
            alignment = align_passage_words(
                passage_map[(corpus_val, tid_val)], group_df, tokenizer
            )
            extracted = _extract_passage_validation_logits(
                model=model,
                prefix_ids=prefix_ids,
                alignment=alignment,
                group_word_ids=[int(v) for v in group_df["word_id"].tolist()],
                max_len=max_len,
                stride=stride,
                input_device=input_device,
            )
            if extracted is None:
                continue
            p_logits_f16, p_target_ids, p_target_lp, p_word_ids, p_abs_err = extracted
            n_kept_passage = int(p_logits_f16.shape[0])
            logits_f16_chunks.append(p_logits_f16)
            target_ids_chunks.append(p_target_ids)
            target_lp_f32_chunks.append(p_target_lp)
            corpus_idx_chunks.append(
                np.full((n_kept_passage,), corpus_to_idx[corpus_val], dtype=np.int16)
            )
            text_id_idx_chunks.append(
                np.full((n_kept_passage,), text_id_to_idx[tid_val], dtype=np.int32)
            )
            word_id_chunks.append(p_word_ids)
            abs_err_chunks.append(p_abs_err)

    if logits_f16_chunks:
        logits_f16_all = np.concatenate(logits_f16_chunks, axis=0)
        target_ids_all = np.concatenate(target_ids_chunks, axis=0)
        target_lp_f32_all = np.concatenate(target_lp_f32_chunks, axis=0)
        corpus_idx_all = np.concatenate(corpus_idx_chunks, axis=0)
        text_id_idx_all = np.concatenate(text_id_idx_chunks, axis=0)
        word_id_all = np.concatenate(word_id_chunks, axis=0)
        abs_err_all = np.concatenate(abs_err_chunks, axis=0)
        max_abs_err_bits = float(np.max(abs_err_all))
        mean_abs_err_bits = float(np.mean(abs_err_all))
    else:
        logits_f16_all = np.empty((0, vocab_size), dtype=np.float16)
        target_ids_all = np.empty((0,), dtype=np.int32)
        target_lp_f32_all = np.empty((0,), dtype=np.float32)
        corpus_idx_all = np.empty((0,), dtype=np.int16)
        text_id_idx_all = np.empty((0,), dtype=np.int32)
        word_id_all = np.empty((0,), dtype=np.int32)
        max_abs_err_bits = 0.0
        mean_abs_err_bits = 0.0

    arrays: dict[str, np.ndarray] = {
        "logits_f16": logits_f16_all,
        "target_ids": target_ids_all,
        "target_log_prob_f32": target_lp_f32_all,
        "corpus_idx": corpus_idx_all,
        "text_id_idx": text_id_idx_all,
        "word_id": word_id_all,
    }
    meta: dict[str, object] = {
        "corpus_names": corpus_names,
        "text_ids": text_ids,
        "max_abs_err_bits": max_abs_err_bits,
        "mean_abs_err_bits": mean_abs_err_bits,
        "n_val_tokens": int(logits_f16_all.shape[0]),
    }
    return arrays, meta
