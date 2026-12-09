from __future__ import annotations

import math
import re
import weakref
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import torch
import torch.nn.functional as F
from transformers import BatchEncoding, Olmo2Config, Olmo2ForCausalLM

from posttrain_rt.config import T_GRID, CheckpointSpec, temp_col_suffix
from posttrain_rt.corpora import reconstruct_passage_offsets
from posttrain_rt.inference import (
    _forward_window_logits,
    compute_t_grid_metrics_from_logits,
    extract_validation_logits,
    load_model_and_tokenizer,
    score_corpus,
)
from posttrain_rt.token_align import WindowSpec, align_passage_words, plan_sliding_windows

LN2 = math.log(2.0)


class _DeterministicTestTokenizer:
    """Fast-tokenizer double producing deterministic subwords and exact char offsets."""

    is_fast: bool = True

    def __init__(
        self,
        vocab_size: int = 256,
        merged_punct_words: set[str] | None = None,
    ) -> None:
        self._vocab_size = vocab_size
        self._merged_punct_words = merged_punct_words or set()

    def _token_id(self, piece: str) -> int:
        acc = 17
        for ch in piece:
            acc = (acc * 131 + ord(ch)) % (self._vocab_size - 16)
        return 16 + acc

    def _tokenize_with_offsets(self, text: str) -> tuple[list[int], list[tuple[int, int]]]:
        token_ids: list[int] = []
        offsets: list[tuple[int, int]] = []
        idx = 0
        n = len(text)
        while idx < n:
            # Capture optional single leading space with the next non-space token, like BPE Ġ.
            start = idx
            if text[idx] == " " and idx + 1 < n and text[idx + 1] != " ":
                idx += 1
            if idx < n and text[idx] in ",.!?()":
                # Consume consecutive punctuation (e.g. "...") as one punct token.
                while idx < n and text[idx] in ",.!?()":
                    idx += 1
                offsets.append((start, idx))
                token_ids.append(self._token_id(text[start:idx]))
                continue

            # Consume alphanumeric/apostrophe/hyphen run.
            word_start = idx
            while idx < n and text[idx] != " " and text[idx] not in ",.!?()":
                idx += 1
            # Optionally merge trailing punctuation for testing punctuation_merged=True.
            if text[word_start:idx] in self._merged_punct_words and idx < n and text[idx] in ",.!?":
                idx += 1

            span_end = idx
            if span_end - start <= 4:
                offsets.append((start, span_end))
                token_ids.append(self._token_id(text[start:span_end]))
            else:
                # Split longer words into deterministic 3-char subtokens.
                cur = start
                while cur < span_end:
                    nxt = min(cur + 3, span_end)
                    offsets.append((cur, nxt))
                    token_ids.append(self._token_id(text[cur:nxt]))
                    cur = nxt

            # Skip standalone spaces if any remain.
            while idx < n and text[idx] == " " and (idx + 1 == n or text[idx + 1] == " "):
                idx += 1

        return token_ids, offsets

    def __call__(
        self,
        text: str,
        *,
        add_special_tokens: bool = True,
        return_offsets_mapping: bool = False,
    ) -> BatchEncoding:
        assert add_special_tokens is False
        assert return_offsets_mapping is True
        token_ids, offsets = self._tokenize_with_offsets(text)
        return BatchEncoding(
            {
                "input_ids": token_ids,
                "attention_mask": [1] * len(token_ids),
                "offset_mapping": offsets,
            }
        )

    def apply_chat_template(
        self,
        messages: list[dict[str, str]],
        *,
        tokenize: bool = False,
        add_generation_prompt: bool = False,
    ) -> list[int]:
        assert tokenize is True
        assert add_generation_prompt is True
        return [1, 5, 6, 7]

    def decode(self, token_ids: list[int]) -> str:
        return " ".join(str(tid) for tid in token_ids)


def _tiny_spec(*, bos_token_id: int = 1, has_chat_template: bool = False) -> CheckpointSpec:
    return CheckpointSpec(
        family="olmo2_7b",
        stage="base" if not has_chat_template else "sft",
        repo_id="dummy/tiny-olmo2",
        model_type="olmo2",
        max_position_embeddings=256,
        vocab_size=256,
        bos_token_id=bos_token_id,
        has_chat_template=has_chat_template,
        chat_family="none" if not has_chat_template else "tulu3",
    )


def _tiny_olmo2_model(seed: int = 1234) -> Olmo2ForCausalLM:
    torch.manual_seed(seed)
    cfg = Olmo2Config(
        vocab_size=256,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=2,
        bos_token_id=1,
        eos_token_id=2,
        pad_token_id=0,
    )
    model = Olmo2ForCausalLM(cfg)
    model.eval()
    return model


def _build_corpus_frames(
    passages: list[tuple[str, str, list[str]]],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    text_rows: list[dict[str, object]] = []
    passage_rows: list[dict[str, object]] = []
    for corpus, text_id, words in passages:
        text_full, offsets = reconstruct_passage_offsets(words)
        passage_rows.append({"corpus": corpus, "text_id": text_id, "text_full": text_full})
        for wid, (word, (cs, ce, core_s, core_e)) in enumerate(
            zip(words, offsets, strict=True)
        ):
            text_rows.append(
                {
                    "corpus": corpus,
                    "text_id": text_id,
                    "word_id": wid,
                    "word": word,
                    "word_clean": re.sub(r"^[^\w]+|[^\w]+$", "", word).lower(),
                    "char_start": cs,
                    "char_end": ce,
                    "core_start": core_s,
                    "core_end": core_e,
                }
            )
    texts_df = pd.DataFrame(text_rows)
    texts_df["word_id"] = texts_df["word_id"].astype("int32")
    passages_df = pd.DataFrame(passage_rows)
    return texts_df, passages_df


def test_compute_t_grid_metrics_exact_bit_math_and_chunk_equivalence() -> None:
    torch.manual_seed(7)
    logits_f32 = torch.randn(19, 256, dtype=torch.float32) * 3.5
    logits_bf16 = logits_f32.to(dtype=torch.bfloat16)
    target_ids = torch.randint(0, 256, (19,), dtype=torch.long)

    surp_256, ent_256 = compute_t_grid_metrics_from_logits(
        logits_f32, target_ids, t_grid=T_GRID, chunk_size=256
    )
    surp_3, ent_3 = compute_t_grid_metrics_from_logits(
        logits_f32, target_ids, t_grid=T_GRID, chunk_size=3
    )

    assert surp_256.dtype == np.float32
    assert ent_256.dtype == np.float32
    assert surp_256.shape == (19, len(T_GRID))
    assert ent_256.shape == (19, len(T_GRID))

    np.testing.assert_allclose(surp_256, surp_3, atol=1e-6, rtol=0.0)
    np.testing.assert_allclose(ent_256, ent_3, atol=1e-6, rtol=0.0)

    expected_surp = np.empty((19, len(T_GRID)), dtype=np.float32)
    expected_ent = np.empty((19, len(T_GRID)), dtype=np.float32)
    ar = torch.arange(19)
    for t_idx, temp in enumerate(T_GRID):
        log_probs = F.log_softmax(logits_f32 / temp, dim=-1)
        expected_surp[:, t_idx] = (-log_probs[ar, target_ids] / LN2).numpy()
        expected_ent[:, t_idx] = (-(log_probs.exp() * log_probs).sum(dim=-1) / LN2).numpy()

    assert float(np.max(np.abs(surp_256 - expected_surp))) < 1e-5
    assert float(np.max(np.abs(ent_256 - expected_ent))) < 1e-5
    assert float(np.max(np.abs(surp_3 - expected_surp))) < 1e-5
    assert float(np.max(np.abs(ent_3 - expected_ent))) < 1e-5

    # Also verify bfloat16 input is promoted to float32 before log_softmax.
    surp_bf16, ent_bf16 = compute_t_grid_metrics_from_logits(
        logits_bf16, target_ids, t_grid=T_GRID, chunk_size=5
    )
    promoted = logits_bf16.to(dtype=torch.float32)
    exp_lp = F.log_softmax(promoted / 1.0, dim=-1)
    t1_idx = T_GRID.index(1.0)
    np.testing.assert_allclose(
        surp_bf16[:, t1_idx], (-exp_lp[ar, target_ids] / LN2).numpy(), atol=1e-5
    )
    np.testing.assert_allclose(
        ent_bf16[:, t1_idx], (-(exp_lp.exp() * exp_lp).sum(dim=-1) / LN2).numpy(), atol=1e-5
    )


def test_compute_t_grid_oom_halves_chunk_size(monkeypatch: pytest.MonkeyPatch) -> None:
    torch.manual_seed(99)
    logits = torch.randn(300, 64, dtype=torch.float32)
    targets = torch.randint(0, 64, (300,), dtype=torch.long)

    ref_surp, ref_ent = compute_t_grid_metrics_from_logits(
        logits, targets, t_grid=(1.0,), chunk_size=64
    )

    real_log_softmax = F.log_softmax
    seen_batch_sizes: list[int] = []
    empty_cache_calls = 0

    def _fake_empty_cache() -> None:
        nonlocal empty_cache_calls
        empty_cache_calls += 1

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "empty_cache", _fake_empty_cache)

    def _oom_above_64(input_tensor: torch.Tensor, dim: int = -1) -> torch.Tensor:
        seen_batch_sizes.append(int(input_tensor.shape[0]))
        if input_tensor.shape[0] > 64:
            raise torch.cuda.OutOfMemoryError("Simulated CUDA OOM")
        return real_log_softmax(input_tensor, dim=dim)

    monkeypatch.setattr(F, "log_softmax", _oom_above_64)
    surp, ent = compute_t_grid_metrics_from_logits(
        logits, targets, t_grid=(1.0,), chunk_size=256
    )

    # First attempt uses 256 -> OOM, second uses 128 -> OOM, third uses 64 -> succeeds.
    assert seen_batch_sizes[:2] == [256, 128]
    assert all(bs <= 64 for bs in seen_batch_sizes[2:])
    assert empty_cache_calls == 2
    np.testing.assert_allclose(surp, ref_surp, atol=1e-6)
    np.testing.assert_allclose(ent, ref_ent, atol=1e-6)

    # Persistent OOM even at chunk_size <= 32 must re-raise cleanly.
    seen_persistent: list[int] = []

    def _oom_always(input_tensor: torch.Tensor, dim: int = -1) -> torch.Tensor:
        seen_persistent.append(int(input_tensor.shape[0]))
        raise torch.cuda.OutOfMemoryError("Persistent CUDA OOM")

    monkeypatch.setattr(F, "log_softmax", _oom_always)
    with pytest.raises(torch.cuda.OutOfMemoryError, match="Persistent CUDA OOM"):
        compute_t_grid_metrics_from_logits(logits, targets, t_grid=(1.0,), chunk_size=256)
    assert seen_persistent == [256, 128, 64, 32]


def test_score_corpus_schema_sliding_window_and_empty_subtokens() -> None:
    model = _tiny_olmo2_model(seed=11)
    spec = _tiny_spec()
    tokenizer = _DeterministicTestTokenizer(vocab_size=256, merged_punct_words={"merged"})

    words = [
        "Alpha",
        "...",
        "bravo,",
        "charlie",
        "delta",
        "echo",
        "foxtrot",
        "golf",
        "hotel",
        "india",
        "merged!",
        "juliet",
        "kilo",
        "lima",
        "mike",
        "november",
        "oscar",
    ]
    texts_df, passages_df = _build_corpus_frames([("provo", "p1", words)])
    # Non-contiguous index must be handled cleanly while preserving row order.
    texts_df.index = pd.Index([100 + i * 3 for i in range(len(texts_df))])

    result = score_corpus(
        model=model,
        tokenizer=tokenizer,  # type: ignore[arg-type]
        spec=spec,
        texts_df=texts_df,
        passages_df=passages_df,
        prompt_mode="raw",
        t_grid=T_GRID,
        chunk_size=4,
        max_len=16,
        stride=4,
    )

    expected_cols = (
        [
            "corpus",
            "text_id",
            "word_id",
            "word",
            "n_subtokens",
            "punctuation_merged",
            "window_boundary",
        ]
        + [f"surprisal_{temp_col_suffix(t)}" for t in T_GRID]
        + [f"entropy_first_{temp_col_suffix(t)}" for t in T_GRID]
        + [f"entropy_mean_{temp_col_suffix(t)}" for t in T_GRID]
    )
    assert len(expected_cols) == 70
    assert result.columns.tolist() == expected_cols
    assert len(result) == len(words)
    assert result["word_id"].tolist() == list(range(len(words)))
    assert result["word"].tolist() == words

    assert result["word_id"].dtype == np.int32
    assert result["n_subtokens"].dtype == np.int16
    assert result["punctuation_merged"].dtype == np.bool_
    assert result["window_boundary"].dtype == np.bool_
    for col in expected_cols[7:]:
        assert result[col].dtype == np.float32

    # Standalone "..." row has n_subtokens == 0, window_boundary == False, and NaN metrics.
    punct_row = result.iloc[1]
    assert punct_row["word"] == "..."
    assert int(punct_row["n_subtokens"]) == 0
    assert bool(punct_row["punctuation_merged"]) is False
    assert bool(punct_row["window_boundary"]) is False
    assert result.iloc[1][expected_cols[7:]].isna().all()

    # Merged punctuation row is scored and flagged punctuation_merged=True.
    merged_row = result.loc[result["word"] == "merged!"].iloc[0]
    assert bool(merged_row["punctuation_merged"]) is True
    assert int(merged_row["n_subtokens"]) >= 1
    assert np.isfinite(float(merged_row["surprisal_t1_00"]))

    # Real words have finite positive surprisal and entropy at T=1.0.
    real_mask = result["n_subtokens"] > 0
    assert real_mask.sum() == len(words) - 1
    assert np.all(np.isfinite(result.loc[real_mask, "surprisal_t1_00"].to_numpy()))
    assert np.all(result.loc[real_mask, "surprisal_t1_00"].to_numpy() > 0.0)
    assert np.all(result.loc[real_mask, "entropy_first_t1_00"].to_numpy() > 0.0)
    assert np.all(result.loc[real_mask, "entropy_mean_t1_00"].to_numpy() > 0.0)

    # Verify sliding-window seam detection against plan_sliding_windows.
    passage_text = str(passages_df["text_full"].iloc[0])
    alignment = align_passage_words(passage_text, texts_df, tokenizer)  # type: ignore[arg-type]
    windows = plan_sliding_windows(
        total_len=1 + len(alignment.passage_token_ids),
        prefix_len=1,
        max_len=16,
        stride=4,
    )
    assert len(windows) > 1
    seam_tok_indices = {w.score_from - 1 for w in windows if w.start > 0}
    expected_boundaries = [
        len(sub) > 0 and any(tok in seam_tok_indices for tok in sub)
        for sub in alignment.word_subtoken_indices
    ]
    assert result["window_boundary"].tolist() == expected_boundaries
    assert any(expected_boundaries)


def test_extract_validation_logits_precision_and_word_roundtrip() -> None:
    model = _tiny_olmo2_model(seed=42)
    spec = _tiny_spec()
    tokenizer = _DeterministicTestTokenizer(vocab_size=256)

    # Include two corpora that share the same text_id ("1") and a standalone "..." row.
    val_texts_df, val_passages_df = _build_corpus_frames(
        [
            ("provo", "1", ["Alpha", "bravo,", "...", "charlie", "delta", "echo", "foxtrot"]),
            ("geco", "1", ["Uniform", "victor", "whiskey", "xray", "yankee", "zulu"]),
        ]
    )

    arrays, meta = extract_validation_logits(
        model=model,
        tokenizer=tokenizer,  # type: ignore[arg-type]
        spec=spec,
        val_texts_df=val_texts_df,
        val_passages_df=val_passages_df,
        prompt_mode="raw",
        max_len=12,
        stride=4,
    )

    scored_df = score_corpus(
        model=model,
        tokenizer=tokenizer,  # type: ignore[arg-type]
        spec=spec,
        texts_df=val_texts_df,
        passages_df=val_passages_df,
        prompt_mode="raw",
        t_grid=(1.0,),
        chunk_size=4,
        max_len=12,
        stride=4,
    )

    expected_n_tok = int(scored_df["n_subtokens"].sum())
    assert meta["n_val_tokens"] == expected_n_tok
    assert meta["corpus_names"] == ["provo", "geco"]
    assert meta["text_ids"] == ["1"]
    assert float(meta["max_abs_err_bits"]) < 2e-2  # type: ignore[arg-type]
    assert float(meta["mean_abs_err_bits"]) < 5e-3  # type: ignore[arg-type]

    assert arrays["logits_f16"].dtype == np.float16
    assert arrays["logits_f16"].shape == (expected_n_tok, 256)
    assert arrays["target_ids"].dtype == np.int32
    assert arrays["target_log_prob_f32"].dtype == np.float32
    assert arrays["corpus_idx"].dtype == np.int16
    assert arrays["text_id_idx"].dtype == np.int32
    assert arrays["word_id"].dtype == np.int32

    # Reconstruct token-level log-probs from float16 logits and aggregate per word.
    logits_f32 = torch.from_numpy(arrays["logits_f16"].astype(np.float32))
    targets = torch.from_numpy(arrays["target_ids"].astype(np.int64))
    lp_from_f16 = F.log_softmax(logits_f32, dim=-1)[torch.arange(expected_n_tok), targets].numpy()
    surp_from_f16 = (-lp_from_f16 / LN2).astype(np.float64)

    corpus_names = meta["corpus_names"]
    text_ids = meta["text_ids"]
    assert isinstance(corpus_names, list)
    assert isinstance(text_ids, list)

    word_surp_from_f16: dict[tuple[str, str, int], float] = {}
    for tok_i in range(expected_n_tok):
        key = (
            str(corpus_names[int(arrays["corpus_idx"][tok_i])]),
            str(text_ids[int(arrays["text_id_idx"][tok_i])]),
            int(arrays["word_id"][tok_i]),
        )
        word_surp_from_f16[key] = word_surp_from_f16.get(key, 0.0) + float(surp_from_f16[tok_i])

    # Standalone "..." word must not appear in validation logit arrays.
    assert ("provo", "1", 2) not in word_surp_from_f16

    scored_non_empty = scored_df[scored_df["n_subtokens"] > 0]
    assert len(word_surp_from_f16) == len(scored_non_empty)
    max_word_diff = 0.0
    for _, row in scored_non_empty.iterrows():
        key = (str(row["corpus"]), str(row["text_id"]), int(row["word_id"]))
        diff = abs(word_surp_from_f16[key] - float(row["surprisal_t1_00"]))
        max_word_diff = max(max_word_diff, diff)
    assert max_word_diff < 2e-2


def test_load_model_and_tokenizer_rejects_quantization_and_sets_eval(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    model_dir = tmp_path / "tiny_olmo2"
    raw_model = _tiny_olmo2_model(seed=5)
    raw_model.train()
    raw_model.save_pretrained(model_dir)

    spec = CheckpointSpec(
        family="olmo2_7b",
        stage="base",
        repo_id=str(model_dir),
        model_type="olmo2",
        max_position_embeddings=256,
        vocab_size=256,
        bos_token_id=1,
        has_chat_template=False,
        chat_family="none",
    )

    dummy_tok = _DeterministicTestTokenizer(vocab_size=256)
    monkeypatch.setattr(
        "posttrain_rt.inference.AutoTokenizer.from_pretrained",
        lambda repo_id, **kwargs: dummy_tok,
    )

    loaded_model, loaded_tok = load_model_and_tokenizer(
        spec, device_map="cpu", dtype=torch.bfloat16
    )
    assert loaded_tok is dummy_tok
    assert loaded_model.training is False
    assert next(loaded_model.parameters()).dtype == torch.bfloat16

    # Reject quantization_config on model.config.
    fake_quant_model = _tiny_olmo2_model(seed=5)
    fake_quant_model.config.quantization_config = SimpleNamespace(load_in_4bit=True)
    monkeypatch.setattr(
        "posttrain_rt.inference.AutoModelForCausalLM.from_pretrained",
        lambda repo_id, **kwargs: fake_quant_model,
    )
    with pytest.raises(ValueError, match="[Qq]uantiz"):
        load_model_and_tokenizer(spec, device_map="cpu", dtype=torch.bfloat16)

    # Reject is_quantized=True on model.
    fake_quant_flag = _tiny_olmo2_model(seed=5)
    fake_quant_flag.is_quantized = True  # type: ignore[assignment]
    monkeypatch.setattr(
        "posttrain_rt.inference.AutoModelForCausalLM.from_pretrained",
        lambda repo_id, **kwargs: fake_quant_flag,
    )
    with pytest.raises(ValueError, match="[Qq]uantiz"):
        load_model_and_tokenizer(spec, device_map="cpu", dtype=torch.bfloat16)


def test_score_corpus_empty_dataframe_and_multi_subtoken_aggregation() -> None:
    model = _tiny_olmo2_model(seed=77)
    spec = _tiny_spec()
    tokenizer = _DeterministicTestTokenizer(vocab_size=256)

    empty_texts = pd.DataFrame(
        columns=["corpus", "text_id", "word_id", "word", "core_start", "core_end"]
    )
    empty_passages = pd.DataFrame(columns=["corpus", "text_id", "text_full"])
    empty_out = score_corpus(
        model=model,
        tokenizer=tokenizer,  # type: ignore[arg-type]
        spec=spec,
        texts_df=empty_texts,
        passages_df=empty_passages,
        prompt_mode="raw",
    )
    assert empty_out.empty
    assert len(empty_out.columns) == 70
    assert empty_out["word_id"].dtype == np.int32
    assert empty_out["n_subtokens"].dtype == np.int16

    # Verify exact multi-subtoken aggregation (sum surprisal, first entropy, mean entropy).
    words = ["hi", "extraordinary"]
    texts_df, passages_df = _build_corpus_frames([("provo", "m1", words)])
    out = score_corpus(
        model=model,
        tokenizer=tokenizer,  # type: ignore[arg-type]
        spec=spec,
        texts_df=texts_df,
        passages_df=passages_df,
        prompt_mode="raw",
        t_grid=(1.0,),
        max_len=64,
        stride=16,
    )
    passage_text = str(passages_df["text_full"].iloc[0])
    alignment = align_passage_words(passage_text, texts_df, tokenizer)  # type: ignore[arg-type]
    full_ids = [spec.bos_token_id] + alignment.passage_token_ids
    with torch.inference_mode():
        logits = model(torch.tensor([full_ids], dtype=torch.long), use_cache=False).logits[0, :-1]
    sub_surp, sub_ent = compute_t_grid_metrics_from_logits(
        logits, torch.tensor(alignment.passage_token_ids, dtype=torch.long), t_grid=(1.0,)
    )
    idx_word1 = alignment.word_subtoken_indices[1]
    assert len(idx_word1) >= 3
    assert int(out.iloc[1]["n_subtokens"]) == len(idx_word1)
    np.testing.assert_allclose(
        float(out.iloc[1]["surprisal_t1_00"]),
        float(sub_surp[idx_word1, 0].sum()),
        atol=1e-6,
    )
    np.testing.assert_allclose(
        float(out.iloc[1]["entropy_first_t1_00"]),
        float(sub_ent[idx_word1[0], 0]),
        atol=1e-6,
    )
    np.testing.assert_allclose(
        float(out.iloc[1]["entropy_mean_t1_00"]),
        float(sub_ent[idx_word1, 0].mean()),
        atol=1e-6,
    )


def test_bfloat16_minimal_chat_and_interleaved_row_order() -> None:
    model = _tiny_olmo2_model(seed=314).to(dtype=torch.bfloat16)
    spec_chat = _tiny_spec(has_chat_template=True)
    tokenizer = _DeterministicTestTokenizer(vocab_size=256)

    texts_df, passages_df = _build_corpus_frames(
        [
            ("provo", "1", ["Alpha", "bravo", "charlie", "delta", "echo", "foxtrot"]),
            ("geco", "1", ["Uniform", "victor", "whiskey", "xray"]),
        ]
    )
    # Shuffle row order to verify score_corpus preserves exact input row order.
    shuffled_order = [6, 0, 7, 2, 1, 8, 4, 9, 3, 5]
    shuffled_texts = texts_df.iloc[shuffled_order].copy()
    shuffled_texts.index = pd.Index([50 + i * 2 for i in range(len(shuffled_texts))])

    scored = score_corpus(
        model=model,
        tokenizer=tokenizer,  # type: ignore[arg-type]
        spec=spec_chat,
        texts_df=shuffled_texts,
        passages_df=passages_df,
        prompt_mode="minimal_chat",
        t_grid=(1.0,),
        chunk_size=4,
        max_len=12,
        stride=4,
    )
    assert scored["corpus"].tolist() == shuffled_texts["corpus"].tolist()
    assert scored["text_id"].tolist() == shuffled_texts["text_id"].tolist()
    assert scored["word_id"].tolist() == shuffled_texts["word_id"].tolist()
    assert scored["word"].tolist() == shuffled_texts["word"].tolist()

    arrays, meta = extract_validation_logits(
        model=model,
        tokenizer=tokenizer,  # type: ignore[arg-type]
        spec=spec_chat,
        val_texts_df=shuffled_texts,
        val_passages_df=passages_df,
        prompt_mode="minimal_chat",
        max_len=12,
        stride=4,
    )
    assert float(meta["max_abs_err_bits"]) < 2e-2  # type: ignore[arg-type]
    assert int(meta["n_val_tokens"]) == int(scored["n_subtokens"].sum())  # type: ignore[arg-type]

    # Check exact roundtrip between target_log_prob_f32 and score_corpus surprisal_t1_00.
    corpus_names = meta["corpus_names"]
    text_ids = meta["text_ids"]
    assert isinstance(corpus_names, list)
    assert isinstance(text_ids, list)
    surp_by_word: dict[tuple[str, str, int], float] = {}
    for i in range(len(arrays["target_ids"])):
        key = (
            str(corpus_names[int(arrays["corpus_idx"][i])]),
            str(text_ids[int(arrays["text_id_idx"][i])]),
            int(arrays["word_id"][i]),
        )
        surp_by_word[key] = surp_by_word.get(key, 0.0) + (
            -float(arrays["target_log_prob_f32"][i]) / LN2
        )
    for _, row in scored.iterrows():
        key = (str(row["corpus"]), str(row["text_id"]), int(row["word_id"]))
        np.testing.assert_allclose(surp_by_word[key], float(row["surprisal_t1_00"]), atol=1e-5)


def test_forward_window_logits_clones_scored_slice_and_releases_full_storage(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    model = _tiny_olmo2_model(seed=2026)
    spec = _tiny_spec()
    tokenizer = _DeterministicTestTokenizer(vocab_size=256)

    # Direct check on _forward_window_logits with a strided window (score 4 of 16 tokens).
    full_ids = [1] + [16 + (i % 100) for i in range(30)]
    strided_win = WindowSpec(start=4, end=20, score_from=16)

    orig_forward = model.forward
    captured_refs: list[weakref.ref[torch.Tensor]] = []

    def _tracking_forward(*args: object, **kwargs: object) -> object:
        # Before running window k+1, previous window's logits_full must already be freed.
        for prev_ref in captured_refs:
            assert prev_ref() is None
        out = orig_forward(*args, **kwargs)
        captured_refs.append(weakref.ref(out.logits))
        return out

    monkeypatch.setattr(model, "forward", _tracking_forward)

    win_logits, win_targets = _forward_window_logits(
        model, full_ids, strided_win, torch.device("cpu")
    )
    assert len(captured_refs) == 1
    assert captured_refs[0]() is None  # Full [1, 16, 256] logits already freed.

    scored_len = strided_win.end - strided_win.score_from
    window_len = strided_win.end - strided_win.start
    assert scored_len == 4
    assert window_len == 16
    assert win_logits.shape == (scored_len, 256)
    assert win_targets.shape == (scored_len,)
    assert win_logits.untyped_storage().size() == scored_len * 256 * win_logits.element_size()
    assert win_logits.untyped_storage().size() < window_len * 256 * win_logits.element_size()
    assert win_targets.untyped_storage().size() == scored_len * win_targets.element_size()
    del win_logits, win_targets

    # Verify multi-window score_corpus and extract_validation_logits release logits_full between
    # every window forward pass and match an unpatched independent window reference exactly.
    words = [
        "alpha",
        "bravo",
        "charlie",
        "delta",
        "echo",
        "foxtrot",
        "golf",
        "hotel",
        "india",
        "juliet",
        "kilo",
        "lima",
        "mike",
        "november",
        "oscar",
    ]
    texts_df, passages_df = _build_corpus_frames([("provo", "w1", words)])

    captured_refs.clear()
    scored_tracked = score_corpus(
        model=model,
        tokenizer=tokenizer,  # type: ignore[arg-type]
        spec=spec,
        texts_df=texts_df,
        passages_df=passages_df,
        prompt_mode="raw",
        t_grid=(0.5, 1.0, 2.0),
        chunk_size=4,
        max_len=16,
        stride=4,
    )
    assert len(captured_refs) > 1
    assert all(ref() is None for ref in captured_refs)

    captured_refs.clear()
    val_arrays, val_meta = extract_validation_logits(
        model=model,
        tokenizer=tokenizer,  # type: ignore[arg-type]
        spec=spec,
        val_texts_df=texts_df,
        val_passages_df=passages_df,
        prompt_mode="raw",
        max_len=16,
        stride=4,
    )
    assert len(captured_refs) > 1
    assert all(ref() is None for ref in captured_refs)

    # Restore original forward and verify multi-window numeric equivalence against manual passes.
    monkeypatch.setattr(model, "forward", orig_forward)
    passage_text = str(passages_df["text_full"].iloc[0])
    alignment = align_passage_words(passage_text, texts_df, tokenizer)  # type: ignore[arg-type]
    passage_ids = alignment.passage_token_ids
    full_passage_ids = [spec.bos_token_id] + passage_ids
    windows = plan_sliding_windows(
        total_len=len(full_passage_ids), prefix_len=1, max_len=16, stride=4
    )
    manual_logits_parts: list[torch.Tensor] = []
    with torch.inference_mode():
        for win in windows:
            w_in = torch.tensor([full_passage_ids[win.start : win.end]], dtype=torch.long)
            w_out = orig_forward(input_ids=w_in, use_cache=False).logits
            p_s = win.score_from - win.start - 1
            p_e = win.end - win.start - 1
            manual_logits_parts.append(w_out[0, p_s:p_e, :].clone())
    manual_logits = torch.cat(manual_logits_parts, dim=0)
    manual_surp, manual_ent = compute_t_grid_metrics_from_logits(
        manual_logits,
        torch.tensor(passage_ids, dtype=torch.long),
        t_grid=(0.5, 1.0, 2.0),
    )

    for wid, sub_idx in enumerate(alignment.word_subtoken_indices):
        np.testing.assert_allclose(
            float(scored_tracked.iloc[wid]["surprisal_t1_00"]),
            float(manual_surp[sub_idx, 1].sum()),
            atol=1e-6,
        )
        np.testing.assert_allclose(
            float(scored_tracked.iloc[wid]["entropy_first_t0_50"]),
            float(manual_ent[sub_idx[0], 0]),
            atol=1e-6,
        )
        np.testing.assert_allclose(
            float(scored_tracked.iloc[wid]["entropy_mean_t2_00"]),
            float(manual_ent[sub_idx, 2].mean()),
            atol=1e-6,
        )

    assert int(val_meta["n_val_tokens"]) == len(passage_ids)
    np.testing.assert_array_equal(
        val_arrays["logits_f16"], manual_logits.to(dtype=torch.float16).numpy()
    )
