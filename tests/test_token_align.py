from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest
from transformers import AutoTokenizer, BatchEncoding

from posttrain_rt.config import MAX_LEN, STRIDE, CheckpointSpec, get_checkpoint, iter_checkpoints
from posttrain_rt.corpora import reconstruct_passage_offsets
from posttrain_rt.token_align import (
    MINIMAL_CHAT_SYSTEM_PROMPT,
    MINIMAL_CHAT_USER_PROMPT,
    PassageAlignment,
    WindowSpec,
    align_passage_words,
    build_prompt_prefix,
    plan_sliding_windows,
)


class _MockFastTokenizer:
    """Minimal fast-tokenizer double supporting deterministic offset mappings and chat templates."""

    def __init__(
        self,
        expected_text: str,
        token_ids: list[int],
        offsets: list[tuple[int, int]],
        chat_return: object = None,
        decoded_chat: str | None = None,
    ) -> None:
        self._expected_text = expected_text
        self._token_ids = token_ids
        self._offsets = offsets
        self._chat_return = chat_return
        self._decoded_chat = decoded_chat
        self.chat_calls: list[tuple[list[dict[str, str]], bool, bool]] = []

    def __call__(
        self,
        text: str,
        *,
        add_special_tokens: bool = True,
        return_offsets_mapping: bool = False,
    ) -> BatchEncoding:
        assert text == self._expected_text
        assert add_special_tokens is False
        assert return_offsets_mapping is True
        return BatchEncoding(
            {
                "input_ids": list(self._token_ids),
                "attention_mask": [1] * len(self._token_ids),
                "offset_mapping": list(self._offsets),
            }
        )

    def apply_chat_template(
        self,
        messages: list[dict[str, str]],
        *,
        tokenize: bool = False,
        add_generation_prompt: bool = False,
    ) -> object:
        assert tokenize is True
        assert add_generation_prompt is True
        self.chat_calls.append((messages, tokenize, add_generation_prompt))
        return self._chat_return

    def decode(self, token_ids: list[int]) -> str:
        if self._decoded_chat is not None:
            return self._decoded_chat
        return " ".join(str(tid) for tid in token_ids)


@pytest.mark.parametrize("prefix_len", [1, 25])
@pytest.mark.parametrize("passage_len", [1, 10, 2047, 2048, 2049, 4500])
def test_plan_sliding_windows_exact_once_coverage(prefix_len: int, passage_len: int) -> None:
    total_len = prefix_len + passage_len
    windows = plan_sliding_windows(total_len=total_len, prefix_len=prefix_len)

    assert len(windows) >= 1
    assert isinstance(windows[0], WindowSpec)
    assert windows[0].start == 0
    assert windows[0].end == min(MAX_LEN, total_len)
    assert windows[0].score_from == prefix_len

    for idx, win in enumerate(windows):
        assert 0 <= win.start < win.score_from <= win.end <= total_len
        assert win.end - win.start <= MAX_LEN
        assert win.score_from >= win.start + 1
        if idx > 0:
            prev = windows[idx - 1]
            assert win.start == prev.start + STRIDE
            assert win.start > 0
            assert win.score_from == prev.end

    covered = [tok_idx for win in windows for tok_idx in range(win.score_from, win.end)]
    assert covered == list(range(prefix_len, total_len))


def test_plan_sliding_windows_custom_bounds_and_validation() -> None:
    small_windows = plan_sliding_windows(total_len=25, prefix_len=3, max_len=16, stride=4)
    assert small_windows == [
        WindowSpec(start=0, end=16, score_from=3),
        WindowSpec(start=4, end=20, score_from=16),
        WindowSpec(start=8, end=24, score_from=20),
        WindowSpec(start=12, end=25, score_from=24),
    ]

    with pytest.raises(ValueError):
        plan_sliding_windows(total_len=3000, prefix_len=MAX_LEN - STRIDE)
    with pytest.raises(ValueError):
        plan_sliding_windows(total_len=3000, prefix_len=MAX_LEN - STRIDE + 1)
    with pytest.raises(ValueError):
        plan_sliding_windows(total_len=100, prefix_len=0)
    with pytest.raises(ValueError):
        plan_sliding_windows(total_len=5, prefix_len=5)
    with pytest.raises(ValueError):
        plan_sliding_windows(total_len=100, prefix_len=1, max_len=16, stride=0)
    with pytest.raises(ValueError):
        plan_sliding_windows(total_len=100, prefix_len=1, max_len=16, stride=16)


def test_align_passage_words_kiegeland_excludes_punct_and_flags_merged() -> None:
    passage_text = "Hello, world! ..."
    words_df = pd.DataFrame(
        {
            "word_id": [0, 1, 2],
            "word": ["Hello,", "world!", "..."],
            "char_start": [0, 7, 14],
            "char_end": [6, 13, 17],
            "core_start": [0, 7, 14],
            "core_end": [5, 12, 14],
        },
        index=pd.Index([10, 25, 42]),  # non-contiguous index must be handled positionally
    )

    # Case 1: "," is separate (excluded from word 0), " world!" is a synthetic merged token
    # overlapping word 1's core span (included + punctuation_merged=True), "..." has empty core.
    merged_tok = _MockFastTokenizer(
        expected_text=passage_text,
        token_ids=[10, 11, 12, 13],
        offsets=[(0, 5), (5, 6), (6, 13), (13, 17)],
    )
    alignment = align_passage_words(passage_text, words_df, merged_tok)  # type: ignore[arg-type]
    assert isinstance(alignment, PassageAlignment)
    assert alignment.passage_token_ids == [10, 11, 12, 13]
    assert alignment.word_subtoken_indices == [[0], [2], []]
    assert alignment.punctuation_merged == [False, True, False]

    # Case 2: BPE leading space (" world") with separate "!" must NOT set punctuation_merged=True.
    split_tok = _MockFastTokenizer(
        expected_text=passage_text,
        token_ids=[10, 11, 22, 23, 13],
        offsets=[(0, 5), (5, 6), (6, 12), (12, 13), (13, 17)],
    )
    split_alignment = align_passage_words(
        passage_text, words_df, split_tok  # type: ignore[arg-type]
    )
    assert split_alignment.passage_token_ids == [10, 11, 22, 23, 13]
    assert split_alignment.word_subtoken_indices == [[0], [2], []]
    assert split_alignment.punctuation_merged == [False, False, False]


def test_align_passage_words_leading_merged_punct_and_edge_cases() -> None:
    passage_text = "Hi (world)"
    words_df = pd.DataFrame(
        {
            "core_start": [0, 4],
            "core_end": [2, 9],
        }
    )
    tok = _MockFastTokenizer(
        expected_text=passage_text,
        token_ids=[1, 2, 3],
        offsets=[(0, 2), (2, 9), (9, 10)],
    )
    alignment = align_passage_words(passage_text, words_df, tok)  # type: ignore[arg-type]
    assert alignment.word_subtoken_indices == [[0], [1]]
    assert alignment.punctuation_merged == [False, True]

    empty_df = pd.DataFrame(
        {
            "core_start": pd.Series(dtype="int32"),
            "core_end": pd.Series(dtype="int32"),
        }
    )
    empty_alignment = align_passage_words(passage_text, empty_df, tok)  # type: ignore[arg-type]
    assert empty_alignment.passage_token_ids == [1, 2, 3]
    assert empty_alignment.word_subtoken_indices == []
    assert empty_alignment.punctuation_merged == []

    # Out-of-order word rows exercise the non-monotonic fallback path positionally.
    reordered_df = pd.DataFrame({"core_start": [4, 0], "core_end": [9, 2]})
    reordered = align_passage_words(passage_text, reordered_df, tok)  # type: ignore[arg-type]
    assert reordered.word_subtoken_indices == [[1], [0]]
    assert reordered.punctuation_merged == [True, False]

    bad_df = pd.DataFrame({"core_start": [0], "core_end": [99]})
    with pytest.raises(ValueError):
        align_passage_words(passage_text, bad_df, tok)  # type: ignore[arg-type]


def test_build_prompt_prefix_mock_handles_list_batch_encoding_and_chatml_guard() -> None:
    olmo2_sft = get_checkpoint("olmo2_7b", "sft")
    tok_list = _MockFastTokenizer(
        expected_text="",
        token_ids=[],
        offsets=[],
        chat_return=[100257, 27, 91, 882],
    )
    assert build_prompt_prefix(tok_list, olmo2_sft, "minimal_chat") == [100257, 27, 91, 882]  # type: ignore[arg-type]
    assert tok_list.chat_calls == [
        ([{"role": "user", "content": MINIMAL_CHAT_USER_PROMPT}], True, True)
    ]

    olmo3_sft = get_checkpoint("olmo3_7b", "sft")
    tok_batch = _MockFastTokenizer(
        expected_text="",
        token_ids=[],
        offsets=[],
        chat_return=BatchEncoding({"input_ids": [100264, 9125, 198], "attention_mask": [1, 1, 1]}),
        decoded_chat="<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n",
    )
    assert build_prompt_prefix(tok_batch, olmo3_sft, "minimal_chat") == [100264, 9125, 198]  # type: ignore[arg-type]
    assert tok_batch.chat_calls == [
        (
            [
                {"role": "system", "content": MINIMAL_CHAT_SYSTEM_PROMPT},
                {"role": "user", "content": MINIMAL_CHAT_USER_PROMPT},
            ],
            True,
            True,
        )
    ]

    tok_leaked = _MockFastTokenizer(
        expected_text="",
        token_ids=[],
        offsets=[],
        chat_return=BatchEncoding({"input_ids": [100264, 9125]}),
        decoded_chat="<|im_start|>system\n<functions></functions><|im_end|>\n",
    )
    with pytest.raises(ValueError, match="functions"):
        build_prompt_prefix(tok_leaked, olmo3_sft, "minimal_chat")  # type: ignore[arg-type]

    bad_spec = CheckpointSpec(
        family="olmo2_7b",
        stage="sft",
        repo_id="dummy/bad",
        model_type="olmo2",
        max_position_embeddings=4096,
        vocab_size=100,
        bos_token_id=100257,
        has_chat_template=True,
        chat_family="none",
    )
    with pytest.raises(ValueError):
        build_prompt_prefix(tok_list, bad_spec, "minimal_chat")  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        build_prompt_prefix(tok_list, olmo2_sft, "invalid_mode")  # type: ignore[arg-type]

    tok_empty_chat = _MockFastTokenizer(
        expected_text="",
        token_ids=[],
        offsets=[],
        chat_return=[],
    )
    with pytest.raises(ValueError, match="empty"):
        build_prompt_prefix(tok_empty_chat, olmo2_sft, "minimal_chat")  # type: ignore[arg-type]


def test_real_olmo2_and_olmo3_tokenizers_bos_and_chat_templates() -> None:
    specs = [
        get_checkpoint("olmo2_7b", "base"),
        get_checkpoint("olmo2_7b", "rlvr"),
        get_checkpoint("olmo3_7b", "base"),
        get_checkpoint("olmo3_7b", "rlvr"),
    ]
    tokenizers = {
        spec.repo_id: AutoTokenizer.from_pretrained(spec.repo_id, local_files_only=True)
        for spec in specs
    }

    assert tokenizers["allenai/Olmo-3-1025-7B"].bos_token_id is None

    for spec in specs:
        tok = tokenizers[spec.repo_id]
        assert build_prompt_prefix(tok, spec, "raw") == [100257]
        if not spec.has_chat_template:
            assert build_prompt_prefix(tok, spec, "minimal_chat") == [100257]

    olmo2_instruct_spec = get_checkpoint("olmo2_7b", "rlvr")
    olmo2_instruct_tok = tokenizers[olmo2_instruct_spec.repo_id]
    olmo2_prefix = build_prompt_prefix(olmo2_instruct_tok, olmo2_instruct_spec, "minimal_chat")
    olmo2_decoded = olmo2_instruct_tok.decode(olmo2_prefix)
    assert "<|user|>" in olmo2_decoded
    assert "<|assistant|>" in olmo2_decoded
    assert olmo2_decoded.endswith("<|assistant|>\n")

    olmo3_instruct_spec = get_checkpoint("olmo3_7b", "rlvr")
    olmo3_instruct_tok = tokenizers[olmo3_instruct_spec.repo_id]
    olmo3_prefix = build_prompt_prefix(olmo3_instruct_tok, olmo3_instruct_spec, "minimal_chat")
    olmo3_decoded = olmo3_instruct_tok.decode(olmo3_prefix)
    assert "<|im_start|>" in olmo3_decoded
    assert "<|im_end|>" in olmo3_decoded
    assert "<functions>" not in olmo3_decoded
    assert olmo3_decoded.endswith("<|im_start|>assistant\n")

    words = ["Hello,", "(don't)", "stop!"]
    passage_text, offsets = reconstruct_passage_offsets(words)
    assert passage_text == "Hello, (don't) stop!"
    words_df = pd.DataFrame(
        [
            {
                "word_id": wid,
                "word": word,
                "char_start": cs,
                "char_end": ce,
                "core_start": core_s,
                "core_end": core_e,
            }
            for wid, (word, (cs, ce, core_s, core_e)) in enumerate(
                zip(words, offsets, strict=True)
            )
        ]
    )

    for spec in specs:
        tok = tokenizers[spec.repo_id]
        alignment = align_passage_words(passage_text, words_df, tok)
        assert alignment.punctuation_merged == [False, False, False]
        decoded_per_word = [
            tok.decode([alignment.passage_token_ids[idx] for idx in indices])
            for indices in alignment.word_subtoken_indices
        ]
        assert decoded_per_word == ["Hello", "don't", " stop"]
        assert len(alignment.passage_token_ids) == 8

        if spec.has_chat_template:
            prefix = build_prompt_prefix(tok, spec, "minimal_chat")
            combined_decoded = tok.decode(prefix + alignment.passage_token_ids)
            assert combined_decoded == tok.decode(prefix) + passage_text


def _provo_passages(n: int = 3) -> list[str]:
    path = Path(__file__).resolve().parents[1] / "data" / "processed" / "provo_passages.parquet"
    return [str(t) for t in pd.read_parquet(path)["text_full"].head(n)]


@pytest.mark.slow
def test_raw_prefix_single_bos_llama() -> None:
    spec = get_checkpoint("tulu3_8b", "base")
    tokenizer = AutoTokenizer.from_pretrained(spec.repo_id)
    prefix = build_prompt_prefix(tokenizer, spec, "raw")
    for text in _provo_passages():
        ids = prefix + tokenizer(text, add_special_tokens=False)["input_ids"]
        assert ids.count(128000) == 1
        assert ids[0] == 128000


@pytest.mark.slow
def test_tulu_tokenization_matches_base_on_plain_text() -> None:
    tokenizers = [
        AutoTokenizer.from_pretrained(spec.repo_id) for spec in iter_checkpoints("tulu3_8b")
    ]
    for text in _provo_passages():
        ids = [tok(text, add_special_tokens=False)["input_ids"] for tok in tokenizers]
        assert all(i == ids[0] for i in ids[1:])
