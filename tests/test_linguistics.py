"""Unit tests for WP3.3/WP4.3 linguistic pre-tagging, GECO shadow/chunking, and NS gold UD."""

from __future__ import annotations

import importlib.util
import json
import re
from collections.abc import Iterable, Iterator, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import openpyxl
import pandas as pd
import pytest

from posttrain_rt.corpora import _word_features, reconstruct_passage_offsets
from posttrain_rt.linguistics import (
    LINGUISTICS_COLUMNS,
    LINGUISTICS_SUMMARY_COLUMNS,
    annotate_corpus_linguistics,
    build_linguistics_summary,
    download_natural_stories_gold,
)


class _FakeHeadRef:
    """Mutable placeholder resolved to a ``_FakeToken`` once doc construction completes."""

    def __init__(self, target_idx: int) -> None:
        self.target_idx = target_idx


class _FakeToken:
    def __init__(
        self,
        *,
        i: int,
        text: str,
        idx: int,
        pos_: str,
        dep_: str,
        head_idx: int,
        is_space: bool = False,
        is_sent_start: bool = False,
    ) -> None:
        self.i = i
        self.text = text
        self.idx = idx
        self.pos_ = pos_
        self.dep_ = dep_
        self._head_idx = head_idx
        self.head: _FakeToken = self
        self.is_space = is_space
        self.is_sent_start = is_sent_start


class _FakeSpan:
    def __init__(self, doc: _FakeDoc, start: int, end: int) -> None:
        self._doc = doc
        self.start = start
        self.end = end

    def __iter__(self) -> Iterator[_FakeToken]:
        return iter(self._doc._tokens[self.start : self.end])

    def __len__(self) -> int:
        return self.end - self.start


class _FakeDoc:
    def __init__(
        self, text: str, tokens: list[_FakeToken], sent_bounds: list[tuple[int, int]]
    ) -> None:
        self.text = text
        self._tokens = tokens
        self._sent_bounds = sent_bounds

    def __iter__(self) -> Iterator[_FakeToken]:
        return iter(self._tokens)

    def __len__(self) -> int:
        return len(self._tokens)

    def __getitem__(self, idx: int) -> _FakeToken:
        return self._tokens[idx]

    @property
    def sents(self) -> list[_FakeSpan]:
        return [_FakeSpan(self, lo, hi) for lo, hi in self._sent_bounds]


def _tokenize_with_spans(text: str) -> list[tuple[str, int]]:
    """Tokenize shadow text with exact character offsets for testing."""
    pattern = re.compile(
        r"\.{3}|[A-Za-z]+n't|[A-Za-z]+'(?:s|re|ve|ll|d|m)|[A-Za-z0-9]+|[.,!?;:\"'()-]"
    )
    return [(m.group(0), m.start()) for m in pattern.finditer(text)]


class _FakeNlp:
    """Deterministic fake spaCy pipeline recording chunks and constructing realistic UD links."""

    def __init__(self, *, forbid_raw_ellipsis_join: bool = True) -> None:
        self.forbid_raw_ellipsis_join = forbid_raw_ellipsis_join
        self.pipe_calls: list[list[str]] = []

    def __call__(self, text: str) -> _FakeDoc:
        return next(self.pipe([text]))

    def pipe(self, texts: Iterable[str], **_: object) -> Iterator[_FakeDoc]:
        batch = list(texts)
        self.pipe_calls.append(batch)
        for text in batch:
            if self.forbid_raw_ellipsis_join and re.search(r"[A-Za-z]\.{3}[A-Za-z]", text):
                raise AssertionError(f"Unshadowed glued ellipsis passed to spaCy: {text!r}")

            raw_pieces = _tokenize_with_spans(text)
            # Split contractions like "don't" -> ("do", "n't") while preserving exact char idx
            pieces: list[tuple[str, int]] = []
            for tok_str, tok_idx in raw_pieces:
                if tok_str.lower().endswith("n't") and len(tok_str) > 3:
                    stem = tok_str[:-3]
                    pieces.append((stem, tok_idx))
                    pieces.append(("n't", tok_idx + len(stem)))
                else:
                    pieces.append((tok_str, tok_idx))

            # Sentence split on ., !, ? (but not standalone "...")
            sent_ranges: list[tuple[int, int]] = []
            s_lo = 0
            for idx, (tok_str, _) in enumerate(pieces):
                if tok_str in {".", "!", "?"}:
                    sent_ranges.append((s_lo, idx + 1))
                    s_lo = idx + 1
            if s_lo < len(pieces):
                sent_ranges.append((s_lo, len(pieces)))

            tokens: list[_FakeToken] = []
            for s_lo, s_hi in sent_ranges:
                # Choose sentence root: prefer non-punct token around middle/verb position
                non_punct = [
                    k
                    for k in range(s_lo, s_hi)
                    if pieces[k][0] not in {".", "!", "?", ",", ";", ":", '"', "'", "-", "..."}
                ]
                root_idx = non_punct[len(non_punct) // 2] if non_punct else s_lo

                # Build realistic heads including internal span attachments for contractions/hyphens
                k = s_lo
                while k < s_hi:
                    tok_str, char_idx = pieces[k]
                    low = tok_str.lower()

                    if low == "do" and (k + 1) < s_hi and pieces[k + 1][0] == "n't":
                        # "do" points to root (outside span), "n't" points to "do" (inside span)
                        head_do = root_idx if root_idx not in {k, k + 1} else s_hi - 1
                        if head_do in {k, k + 1} and s_hi - 1 > k + 1:
                            head_do = s_hi - 1
                        tokens.append(
                            _FakeToken(
                                i=k,
                                text=tok_str,
                                idx=char_idx,
                                pos_="AUX",
                                dep_="aux",
                                head_idx=head_do,
                                is_sent_start=(k == s_lo),
                            )
                        )
                        tokens.append(
                            _FakeToken(
                                i=k + 1,
                                text=pieces[k + 1][0],
                                idx=pieces[k + 1][1],
                                pos_="PART",
                                dep_="neg",
                                head_idx=k,
                                is_sent_start=False,
                            )
                        )
                        k += 2
                        continue

                    if (
                        low == "long"
                        and (k + 2) < s_hi
                        and pieces[k + 1][0] == "-"
                        and pieces[k + 2][0].lower() == "bearded"
                    ):
                        # "long" -> "bearded" (inside), "bearded" -> next word / root (outside)
                        ext_head = k + 3 if (k + 3) < s_hi else root_idx
                        tokens.append(
                            _FakeToken(
                                i=k,
                                text=tok_str,
                                idx=char_idx,
                                pos_="ADV",
                                dep_="advmod",
                                head_idx=k + 2,
                                is_sent_start=(k == s_lo),
                            )
                        )
                        tokens.append(
                            _FakeToken(
                                i=k + 1,
                                text="-",
                                idx=pieces[k + 1][1],
                                pos_="PUNCT",
                                dep_="punct",
                                head_idx=k + 2,
                                is_sent_start=False,
                            )
                        )
                        tokens.append(
                            _FakeToken(
                                i=k + 2,
                                text=pieces[k + 2][0],
                                idx=pieces[k + 2][1],
                                pos_="ADJ",
                                dep_="amod",
                                head_idx=ext_head,
                                is_sent_start=False,
                            )
                        )
                        k += 3
                        continue

                    if k == root_idx:
                        pos, dep, head_idx = "VERB", "ROOT", k
                    elif tok_str in {".", "!", "?", ",", ";", ":", '"', "'", "-", "..."}:
                        pos, dep, head_idx = "PUNCT", "punct", root_idx
                    else:
                        pos = "NOUN" if k % 2 == 0 else "DET"
                        dep = "nsubj" if k < root_idx else "dobj"
                        head_idx = root_idx
                    tokens.append(
                        _FakeToken(
                            i=k,
                            text=tok_str,
                            idx=char_idx,
                            pos_=pos,
                            dep_=dep,
                            head_idx=head_idx,
                            is_sent_start=(k == s_lo),
                        )
                    )
                    k += 1

            for tok in tokens:
                tok.head = tokens[tok._head_idx]
            yield _FakeDoc(text=text, tokens=tokens, sent_bounds=sent_ranges)


def _build_corpus_frames(
    corpus: str,
    passages_words: Sequence[tuple[str, Sequence[str]]],
    *,
    include_text_features: bool = False,
    zero_subtoken_keys: set[tuple[str, int]] | None = None,
    omit_rt_keys: set[tuple[str, int]] | None = None,
    extra_skip_by_key: dict[tuple[str, int], int] | None = None,
    seed: int = 7,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    rng = np.random.default_rng(seed)
    zero_keys = zero_subtoken_keys or set()
    omit_keys = omit_rt_keys or set()
    skip_map = extra_skip_by_key or {}

    text_rows: list[dict[str, object]] = []
    passage_rows: list[dict[str, object]] = []
    rt_rows: list[dict[str, object]] = []
    inf2_rows: list[dict[str, object]] = []
    inf3_rows: list[dict[str, object]] = []

    for tid, words in passages_words:
        text_full, offsets = reconstruct_passage_offsets(list(words))
        passage_rows.append({"corpus": corpus, "text_id": tid, "text_full": text_full})
        for wid, (word, (cs, ce, ks, ke)) in enumerate(zip(words, offsets, strict=True)):
            word_clean, word_len, log_freq, is_oov, has_non_alpha, has_punct = _word_features(word)
            t_row: dict[str, object] = {
                "corpus": corpus,
                "text_id": tid,
                "word_id": np.int32(wid),
                "word": word,
                "word_clean": word_clean,
                "char_start": np.int32(cs),
                "char_end": np.int32(ce),
                "core_start": np.int32(ks),
                "core_end": np.int32(ke),
            }
            if include_text_features:
                t_row["log_freq"] = np.float32(log_freq)
                t_row["has_non_alpha"] = bool(has_non_alpha)
            text_rows.append(t_row)

            key = (tid, wid)
            n_sub = 0 if key in zero_keys else 1
            ent2 = np.nan if n_sub == 0 else float(rng.uniform(1.0, 9.0))
            ent3 = np.nan if n_sub == 0 else float(rng.uniform(1.0, 9.0))
            inf2_rows.append(
                {
                    "corpus": corpus,
                    "text_id": tid,
                    "word_id": np.int32(wid),
                    "word": word,
                    "n_subtokens": np.int16(n_sub),
                    "entropy_first_t1_00": np.float32(ent2),
                    "surprisal_t1_00": np.float32(rng.uniform(1.0, 12.0)),
                }
            )
            inf3_rows.append(
                {
                    "corpus": corpus,
                    "text_id": tid,
                    "word_id": np.int32(wid),
                    "word": word,
                    "n_subtokens": np.int16(n_sub),
                    "entropy_first_t1_00": np.float32(ent3),
                    "surprisal_t1_00": np.float32(rng.uniform(1.0, 12.0)),
                }
            )

            if key in omit_keys:
                continue
            n_reps = skip_map.get(key, 1)
            for s_idx in range(n_reps):
                rt_rows.append(
                    {
                        "corpus": corpus,
                        "modality": "spr" if corpus == "natural_stories" else "eye_tracking",
                        "subject_id": f"s{s_idx + 1}",
                        "text_id": tid,
                        "word_id": np.int32(wid),
                        "word": word,
                        "word_clean": word_clean,
                        "RT": np.float32(250.0),
                        "rt_first_pass": np.float32(250.0),
                        "rt_go_past": np.float32(260.0),
                        "rt_total": np.float32(270.0),
                        "skipped": bool(s_idx > 0),
                        "word_len": np.int16(word_len),
                        "log_freq": np.float32(log_freq),
                        "is_oov_freq": bool(is_oov),
                        "position_in_text": np.int32(wid),
                        "position_in_line": np.int16(wid),
                        "is_line_initial": False,
                        "is_line_final": False,
                        "is_passage_initial_2": wid < 2,
                        "has_non_alpha": bool(has_non_alpha),
                        "has_attached_punct": bool(has_punct),
                    }
                )

    return (
        pd.DataFrame(text_rows),
        pd.DataFrame(passage_rows),
        pd.DataFrame(rt_rows),
        pd.DataFrame(inf2_rows),
        pd.DataFrame(inf3_rows),
    )


def test_stimulus_quantiles_and_nullable_int8_roundtrip(tmp_path: Path) -> None:
    """Quantiles & p75 use valid unique words only, mask invalid rows, and keep Int8 Parquet."""
    words = [
        "the",
        "zebra",
        "ran",
        "123",
        "quickly",
        "towards",
        "quiet",
        "forest",
        "meadow",
        "river",
        "ancient",
        "oak",
        "?",
    ]
    # Wid 3 ("123") has has_non_alpha=True; wid 12 ("?") has n_subtokens=0 & has_non_alpha=True.
    # Wid 10 ("ancient") is omitted from rt_df to verify deterministic fallback from texts_df.
    texts_a, passages_a, rt_a, inf2_a, inf3_a = _build_corpus_frames(
        "provo",
        [("1", words)],
        include_text_features=False,
        zero_subtoken_keys={("1", 12)},
        omit_rt_keys={("1", 10)},
        extra_skip_by_key={("1", 0): 1, ("1", 1): 1},
    )
    # Heavily skewed rt_df skip/observation counts on "the" (index 0) and "zebra" (index 1)
    _, _, rt_b, _, _ = _build_corpus_frames(
        "provo",
        [("1", words)],
        include_text_features=False,
        zero_subtoken_keys={("1", 12)},
        omit_rt_keys={("1", 10)},
        extra_skip_by_key={("1", 0): 25, ("1", 1): 15},
    )

    nlp = _FakeNlp()
    ling_a = annotate_corpus_linguistics(
        corpus="provo",
        texts_df=texts_a,
        passages_df=passages_a,
        rt_df=rt_a,
        base_olmo2_inf=inf2_a,
        base_olmo3_inf=inf3_a,
        nlp=nlp,
    )
    ling_b = annotate_corpus_linguistics(
        corpus="provo",
        texts_df=texts_a,
        passages_df=passages_a,
        rt_df=rt_b,
        base_olmo2_inf=inf2_a,
        base_olmo3_inf=inf3_a,
        nlp=nlp,
    )

    assert list(ling_a.columns) == list(LINGUISTICS_COLUMNS)
    assert len(ling_a) == len(texts_a)
    for col in ("freq_quartile", "entropy_bin_olmo2_base", "entropy_bin_olmo3_base"):
        assert ling_a[col].dtype == pd.Int8Dtype()
        assert ling_a[col].equals(ling_b[col])

    assert ling_a["is_high_dep_len"].equals(ling_b["is_high_dep_len"])

    # Masked rows: "123" (wid 3) and "?" (wid 12)
    for masked_wid in (3, 12):
        row = ling_a.loc[ling_a["word_id"] == masked_wid].iloc[0]
        assert pd.isna(row["freq_quartile"])
        assert pd.isna(row["entropy_bin_olmo2_base"])
        assert pd.isna(row["entropy_bin_olmo3_base"])
        assert not bool(row["spacy_align_ok"])
        assert np.isnan(row["spacy_dep_len"])
        assert np.isnan(row["spacy_max_dep_len"])
        assert not bool(row["is_high_dep_len"])

    # Row omitted from rt_df ("ancient", wid 10) still receives valid stimulus quantiles
    row_omitted = ling_a.loc[ling_a["word_id"] == 10].iloc[0]
    assert int(row_omitted["freq_quartile"]) in {1, 2, 3, 4}
    assert bool(row_omitted["spacy_align_ok"])

    # Verify non-natural_stories defaults for gold columns
    assert ling_a["gold_dep_len"].isna().all()
    assert ling_a["gold_deprel"].isna().all()
    assert not ling_a["is_garden_path"].any()
    assert ling_a["construction_type"].isna().all()

    # Verify Parquet roundtrip preserves Int8Dtype and <NA>
    pq_path = tmp_path / "provo_linguistics.parquet"
    ling_a.to_parquet(pq_path, index=False)
    reloaded = pd.read_parquet(pq_path)
    for col in ("freq_quartile", "entropy_bin_olmo2_base", "entropy_bin_olmo3_base"):
        assert reloaded[col].dtype == pd.Int8Dtype()
        assert pd.isna(reloaded.loc[reloaded["word_id"] == 3, col].iloc[0])
        assert pd.isna(reloaded.loc[reloaded["word_id"] == 12, col].iloc[0])


def test_geco_ellipsis_shadow_chunking_and_multitoken_span_head() -> None:
    """GECO parse shadow protects neighbors around ellipses/quotes; chunking & span heads work."""
    # Build >4,200 words across two GECO chapters (long chapter 1 + short chapter 2)
    # Chapter 1 includes "again...after", '"Yes"" ...his', "don't", and "long-bearded".
    base_sentence = [
        "The",
        "quick",
        "brown",
        "fox",
        "watched",
        "the",
        "quiet",
        "garden",
        "closely.",
    ]
    special_sent = [
        "They",
        "don't",
        "wait",
        "again...after",
        "those",
        '"Yes"" ...his',
        "long-bearded",
        "guards",
        "arrived.",
    ]
    ch1_words: list[str] = list(special_sent)
    # Add ~4,300 words across clean sentences so ~2,000-word chunking produces >= 3 chunks
    while len(ch1_words) < 4300:
        ch1_words.extend(base_sentence)
    ch2_words = ["I", "don't", "leave", "yet."]

    texts_df, passages_df, rt_df, inf2_df, inf3_df = _build_corpus_frames(
        "geco",
        [("1", ch1_words), ("2", ch2_words)],
        include_text_features=True,
    )
    nlp = _FakeNlp(forbid_raw_ellipsis_join=True)
    ling_df = annotate_corpus_linguistics(
        corpus="geco",
        texts_df=texts_df,
        passages_df=passages_df,
        rt_df=rt_df,
        base_olmo2_inf=inf2_df,
        base_olmo3_inf=inf3_df,
        nlp=nlp,
    )

    # Verify chunking ran >1 chunk for Chapter 1 via nlp.pipe
    total_docs_parsed = sum(len(call) for call in nlp.pipe_calls)
    assert total_docs_parsed >= 3

    ch1 = ling_df[ling_df["text_id"] == "1"].sort_values("word_id").reset_index(drop=True)
    # Check dirty compound tokens are masked
    for dirty_wid in (3, 5):  # "again...after" and '"Yes"" ...his'
        dirty_row = ch1.loc[dirty_wid]
        assert not bool(dirty_row["spacy_align_ok"])
        assert np.isnan(dirty_row["spacy_dep_len"])
        assert np.isnan(dirty_row["spacy_max_dep_len"])
        assert pd.isna(dirty_row["freq_quartile"])

    # Check neighboring valid words around dirty tokens aligned cleanly
    for neighbor_wid in (2, 4, 7, 8):  # "wait", "those", "guards", "arrived."
        nrow = ch1.loc[neighbor_wid]
        assert bool(nrow["spacy_align_ok"])
        assert np.isfinite(nrow["spacy_dep_len"])

    # Multi-token span head selection on "don't" (wid 1): "do" points outside span, "n't" -> "do"
    dont_row = ch1.loc[1]
    assert bool(dont_row["spacy_align_ok"])
    assert str(dont_row["spacy_pos"]) == "AUX"
    assert str(dont_row["spacy_dep"]) == "aux"
    assert float(dont_row["spacy_dep_len"]) > 1.0  # "do" -> root (word "guards" or "arrived")
    assert float(dont_row["spacy_max_dep_len"]) >= float(dont_row["spacy_dep_len"])
    assert bool(dont_row["spacy_is_head_right"])

    # Multi-token span head selection on "long-bearded" (wid 6): "bearded" -> "guards" (dist 1)
    lb_row = ch1.loc[6]
    assert bool(lb_row["spacy_align_ok"])
    assert str(lb_row["spacy_pos"]) == "ADJ"
    assert str(lb_row["spacy_dep"]) == "amod"
    assert float(lb_row["spacy_dep_len"]) == pytest.approx(1.0)
    assert float(lb_row["spacy_max_dep_len"]) == pytest.approx(2.0)  # "long" -> "bearded" dist 2

    # Check ROOT has dep_len == 0.0 and monotonic spacy_sent_id across chunks in chapter 1
    valid_ch1 = ch1[ch1["spacy_align_ok"]]
    assert (valid_ch1["spacy_dep"] == "ROOT").any()
    root_rows = valid_ch1[valid_ch1["spacy_dep"] == "ROOT"]
    assert np.allclose(root_rows["spacy_dep_len"].to_numpy(), 0.0)
    assert not bool(root_rows["spacy_is_head_right"].iloc[0])

    sent_ids = valid_ch1["spacy_sent_id"].to_numpy()
    assert np.all(np.diff(sent_ids) >= 0)
    assert int(sent_ids[-1]) > 400  # >430 sentences of 9 words each across chunks!


def test_natural_stories_gold_ud_alignment(tmp_path: Path) -> None:
    """Natural Stories aligns gold UD + garden-path/construction tags and builds summary CSV."""
    # Two sentences in Story 1; sentence 2 is a classic MV/RR garden-path sentence.
    words = [
        "If",
        "you",
        "journey,",
        "you",
        "smile.",
        "The",
        "horse",
        "raced",
        "past",
        "the",
        "barn",
        "fell.",
    ]
    texts_df, passages_df, rt_df, inf2_df, inf3_df = _build_corpus_frames(
        "natural_stories",
        [("1", words)],
        include_text_features=True,
    )

    gold_dir = tmp_path / "natural_stories" / "gold_ud"
    gold_dir.mkdir(parents=True, exist_ok=True)
    # CoNLL-X / CoNLL-U with TokenId=1.zone(.sub) matching stories-aligned.conllx
    conllx_lines = [
        "1\tIf\t_\tIN\tIN\t_\t3\tmark\t_\tTokenId=1.1",
        "2\tyou\t_\tPRP\tPRP\t_\t3\tnsubj\t_\tTokenId=1.2",
        "3\tjourney\t_\tVBP\tVBP\t_\t5\tadvcl\t_\tTokenId=1.3.1",
        "4\t,\t_\t,\t,\t_\t5\tpunct\t_\tTokenId=1.3.2",
        "5\tyou\t_\tPRP\tPRP\t_\t5\tnsubj\t_\tTokenId=1.4",
        "6\tsmile\t_\tVBP\tVBP\t_\t0\troot\t_\tTokenId=1.5.1",
        "7\t.\t_\t.\t.\t_\t5\tpunct\t_\tTokenId=1.5.2",
        "",
        "1\tThe\t_\tDT\tDT\t_\t2\tdet\t_\tTokenId=1.6",
        "2\thorse\t_\tNN\tNN\t_\t7\tnsubj\t_\tTokenId=1.7",
        "3\traced\t_\tVBN\tVBN\t_\t2\tacl\t_\tTokenId=1.8",
        "4\tpast\t_\tIN\tIN\t_\t6\tcase\t_\tTokenId=1.9",
        "5\tthe\t_\tDT\tDT\t_\t6\tdet\t_\tTokenId=1.10",
        "6\tbarn\t_\tNN\tNN\t_\t3\tnmod\t_\tTokenId=1.11",
        "7\tfell\t_\tVBD\tVBD\t_\t0\troot\t_\tTokenId=1.12.1",
        "8\t.\t_\t.\t.\t_\t7\tpunct\t_\tTokenId=1.12.2",
        "",
    ]
    (gold_dir / "stories-aligned.conllx").write_text("\n".join(conllx_lines), encoding="utf-8")

    # Construction TSV keyed by (story, sent_num) or sentence text
    tsv_lines = [
        "text_id\tsent_idx\tis_garden_path\tconstruction_type",
        "1\t0\t0\tif...then constr",
        "1\t1\t1\tMV/RR ambig HARD",
    ]
    (gold_dir / "constructions.tsv").write_text("\n".join(tsv_lines) + "\n", encoding="utf-8")

    nlp = _FakeNlp()
    ling_df = annotate_corpus_linguistics(
        corpus="natural_stories",
        texts_df=texts_df,
        passages_df=passages_df,
        rt_df=rt_df,
        base_olmo2_inf=inf2_df,
        base_olmo3_inf=inf3_df,
        nlp=nlp,
        gold_ns_dir=gold_dir,
    )

    assert len(ling_df) == len(words)
    # "journey," -> TokenId=1.3.1 (non-punct head=5, id=3 => |3 - 5| = 2.0, deprel="advcl")
    j_row = ling_df.loc[ling_df["word_id"] == 2].iloc[0]
    assert float(j_row["gold_dep_len"]) == pytest.approx(2.0)
    assert str(j_row["gold_deprel"]) == "advcl"

    # "horse" -> TokenId=1.7 (id=2, head=7 => |2 - 7| = 5.0, deprel="nsubj")
    h_row = ling_df.loc[ling_df["word_id"] == 6].iloc[0]
    assert float(h_row["gold_dep_len"]) == pytest.approx(5.0)
    assert str(h_row["gold_deprel"]) == "nsubj"

    # "fell." -> TokenId=1.12.1 (id=7, head=0 => dep_len=0.0, deprel="root")
    f_row = ling_df.loc[ling_df["word_id"] == 11].iloc[0]
    assert float(f_row["gold_dep_len"]) == pytest.approx(0.0)
    assert str(f_row["gold_deprel"]) == "root"

    # Garden-path flags: sent 0 (wids 0..4) False, sent 1 (wids 5..11) True
    assert not ling_df.loc[ling_df["word_id"] <= 4, "is_garden_path"].any()
    assert ling_df.loc[ling_df["word_id"] >= 5, "is_garden_path"].all()
    ctype_val = str(ling_df.loc[ling_df["word_id"] == 6, "construction_type"].iloc[0])
    assert ctype_val == "MV/RR ambig HARD"

    # Summary CSV + exact correlation verification
    summary_path = tmp_path / "outputs" / "diagnostics" / "linguistics_summary.csv"
    summary_df = build_linguistics_summary({"natural_stories": ling_df}, summary_path)
    assert summary_path.is_file()
    assert list(summary_df.columns) == list(LINGUISTICS_SUMMARY_COLUMNS)
    srow = summary_df.iloc[0]
    assert srow["corpus"] == "natural_stories"
    assert int(srow["n_words"]) == 12
    assert int(srow["n_valid_alpha"]) == 12
    assert float(srow["align_ok_rate"]) == pytest.approx(1.0)
    assert int(srow["n_garden_path"]) == 7
    assert np.isfinite(float(srow["spacy_vs_gold_spearman"]))
    assert np.isfinite(float(srow["spacy_vs_gold_pearson"]))
    assert np.isfinite(float(srow["p75_dep_len"]))


def test_natural_stories_swapped_xlsx_sheet_alignment(tmp_path: Path) -> None:
    """xlsx matches story sheets by sentence text, not sheet index (Tourette vs Tulips)."""
    story9_words = ["Tulip", "mania", "was", "a", "period."]
    story10_words = ["Tourette's", "syndrome", "was", "named."]
    texts_df, passages_df, rt_df, inf2_df, inf3_df = _build_corpus_frames(
        "natural_stories",
        [("9", story9_words), ("10", story10_words)],
        include_text_features=True,
    )
    gold_dir = tmp_path / "gold_ud"
    gold_dir.mkdir(parents=True, exist_ok=True)
    conllx_lines = [
        "1\tTulip\t_\tNN\tNN\t_\t2\tcompound\t_\tTokenId=9.1",
        "2\tmania\t_\tNN\tNN\t_\t3\tnsubj\t_\tTokenId=9.2",
        "3\twas\t_\tVBD\tVBD\t_\t5\tcop\t_\tTokenId=9.3",
        "4\ta\t_\tDT\tDT\t_\t5\tdet\t_\tTokenId=9.4",
        "5\tperiod\t_\tNN\tNN\t_\t0\troot\t_\tTokenId=9.5.1",
        "6\t.\t_\t.\t.\t_\t5\tpunct\t_\tTokenId=9.5.2",
        "",
        "1\tTourette's\t_\tNNP\tNNP\t_\t2\tposs\t_\tTokenId=10.1",
        "2\tsyndrome\t_\tNN\tNN\t_\t4\tnsubjpass\t_\tTokenId=10.2",
        "3\twas\t_\tVBD\tVBD\t_\t4\tauxpass\t_\tTokenId=10.3",
        "4\tnamed\t_\tVBN\tVBN\t_\t0\troot\t_\tTokenId=10.4.1",
        "5\t.\t_\t.\t.\t_\t4\tpunct\t_\tTokenId=10.4.2",
        "",
    ]
    (gold_dir / "stories-aligned.conllx").write_text("\n".join(conllx_lines), encoding="utf-8")

    # Build xlsx with sheet order swapped like real parsed-natural-stories.xlsx (Tourette first)
    wb = openpyxl.Workbook()
    ws_tourette = wb.active
    assert ws_tourette is not None
    ws_tourette.title = "Tourette"
    ws_tourette.append(["SentNum", "Sentence", "NP/S ambig", "inanimate subjects"])
    ws_tourette.append([1, "Tourette's syndrome was named.", 1, None])

    ws_tulips = wb.create_sheet("Tulips")
    ws_tulips.append(["SentNum", "Sentence", "NP/S ambig", "inanimate subjects"])
    ws_tulips.append([1, "Tulip mania was a period.", None, 1])
    wb.save(gold_dir / "parsed-natural-stories.xlsx")

    ling_df = annotate_corpus_linguistics(
        corpus="natural_stories",
        texts_df=texts_df,
        passages_df=passages_df,
        rt_df=rt_df,
        base_olmo2_inf=inf2_df,
        base_olmo3_inf=inf3_df,
        nlp=_FakeNlp(),
        gold_ns_dir=gold_dir,
    )
    s9 = ling_df[ling_df["text_id"] == "9"]
    s10 = ling_df[ling_df["text_id"] == "10"]
    assert not s9["is_garden_path"].any()
    assert str(s9["construction_type"].iloc[0]) == "inanimate subjects"
    assert s10["is_garden_path"].all()
    assert str(s10["construction_type"].iloc[0]) == "NP/S ambig"


def test_download_natural_stories_gold_uses_atomic_helper(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """download_natural_stories_gold calls _download_file_atomic into natural_stories/gold_ud."""
    calls: list[tuple[str, Path, bool]] = []

    def _fake_dl(url: str, dest: Path, force: bool = False) -> Path:
        calls.append((url, dest, force))
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text("stub", encoding="utf-8")
        return dest

    monkeypatch.setattr("posttrain_rt.corpora._download_file_atomic", _fake_dl)
    out_dir = download_natural_stories_gold(tmp_path, force=True)
    assert out_dir == tmp_path / "natural_stories" / "gold_ud"
    assert len(calls) == 2
    urls = {c[0] for c in calls}
    dests = {c[1].name for c in calls}
    assert any("stories-aligned.conllx" in u for u in urls)
    assert any("parsed-natural-stories.xlsx" in u for u in urls)
    assert dests == {"stories-aligned.conllx", "parsed-natural-stories.xlsx"}
    assert all(c[2] is True for c in calls)


def _load_prepare_linguistics_module() -> Any:
    script_path = Path(__file__).resolve().parents[1] / "scripts" / "prepare_linguistics.py"
    spec = importlib.util.spec_from_file_location("prepare_linguistics_script", script_path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_prepare_linguistics_cli_cuda_fallback_and_blind_manifest(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """CLI falls back CUDA -> CPU, writes atomic outputs, and keeps manifest double-blind."""
    prep_script = _load_prepare_linguistics_module()

    raw_dir = tmp_path / "data" / "raw"
    proc_dir = tmp_path / "data" / "processed"
    out_dir = tmp_path / "outputs"
    texts_df, passages_df, rt_df, inf2_df, inf3_df = _build_corpus_frames(
        "provo",
        [("1", ["The", "cat", "slept", "quietly."])],
        include_text_features=False,
    )
    proc_dir.mkdir(parents=True, exist_ok=True)
    texts_df.to_parquet(proc_dir / "provo_texts.parquet", index=False)
    passages_df.to_parquet(proc_dir / "provo_passages.parquet", index=False)
    rt_df.to_parquet(proc_dir / "provo_rt.parquet", index=False)
    for fam, df in (("olmo2_7b", inf2_df), ("olmo3_7b", inf3_df)):
        p = out_dir / "inference" / fam / "base" / "provo.parquet"
        p.parent.mkdir(parents=True, exist_ok=True)
        df.to_parquet(p, index=False)

    fake_nlp = _FakeNlp()
    monkeypatch.setattr("spacy.prefer_gpu", lambda: False)
    monkeypatch.setattr("spacy.require_cpu", lambda: True)
    monkeypatch.setattr("spacy.load", lambda model_name: fake_nlp)

    rc = prep_script.main(
        [
            "--corpora",
            "provo",
            "--device",
            "auto",
            "--project-root",
            str(tmp_path),
            "--raw-dir",
            str(raw_dir),
            "--processed-dir",
            str(proc_dir),
            "--outputs-dir",
            str(out_dir),
        ]
    )
    assert rc == 0

    ling_path = proc_dir / "provo_linguistics.parquet"
    summary_path = out_dir / "diagnostics" / "linguistics_summary.csv"
    manifest_path = proc_dir / "linguistics.manifest.json"
    assert ling_path.is_file()
    assert summary_path.is_file()
    assert manifest_path.is_file()

    manifest_text = manifest_path.read_text(encoding="utf-8")
    assert "/home/" not in manifest_text
    assert "/Users/" not in manifest_text
    manifest = json.loads(manifest_text)
    assert manifest["device_requested"] == "auto"
    assert manifest["device_used"] == "cpu"
    assert manifest["corpora"]["provo"]["n_rows"] == 4

    # Re-run without --force should hit SHA-256 resume cache and NOT invoke nlp.pipe again
    prev_calls = len(fake_nlp.pipe_calls)
    rc2 = prep_script.main(
        [
            "--corpora",
            "provo",
            "--device",
            "auto",
            "--project-root",
            str(tmp_path),
            "--raw-dir",
            str(raw_dir),
            "--processed-dir",
            str(proc_dir),
            "--outputs-dir",
            str(out_dir),
        ]
    )
    assert rc2 == 0
    assert len(fake_nlp.pipe_calls) == prev_calls

    # Re-run with --force and simulated GPU load failure -> deterministic CUDA -> CPU fallback
    on_gpu = {"active": False}
    cpu_required = {"called": False}

    def _prefer_gpu() -> bool:
        on_gpu["active"] = True
        return True

    def _require_cpu() -> bool:
        on_gpu["active"] = False
        cpu_required["called"] = True
        return True

    def _load_gpu_fails_then_cpu(model_name: str) -> _FakeNlp:
        if on_gpu["active"]:
            raise RuntimeError("CUDA out of memory during model load")
        return fake_nlp

    monkeypatch.setattr("spacy.prefer_gpu", _prefer_gpu)
    monkeypatch.setattr("spacy.require_cpu", _require_cpu)
    monkeypatch.setattr("spacy.load", _load_gpu_fails_then_cpu)

    rc3 = prep_script.main(
        [
            "--corpora",
            "provo",
            "--device",
            "auto",
            "--force",
            "--project-root",
            str(tmp_path),
            "--raw-dir",
            str(raw_dir),
            "--processed-dir",
            str(proc_dir),
            "--outputs-dir",
            str(out_dir),
        ]
    )
    assert rc3 == 0
    assert cpu_required["called"] is True
    assert len(fake_nlp.pipe_calls) == prev_calls + 1
    manifest_after = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert manifest_after["device_used"] == "cpu"

    # Missing model fails fast with actionable install hint and no personal paths
    monkeypatch.setattr(
        "spacy.load",
        lambda model_name: (_ for _ in ()).throw(OSError("[E050] Can't find model")),
    )
    with pytest.raises(RuntimeError, match="python -m spacy download"):
        prep_script.main(
            [
                "--corpora",
                "provo",
                "--device",
                "cpu",
                "--force",
                "--project-root",
                str(tmp_path),
                "--raw-dir",
                str(raw_dir),
                "--processed-dir",
                str(proc_dir),
                "--outputs-dir",
                str(out_dir),
            ]
        )


def test_natural_stories_plain_conllu_fallback_alignment(tmp_path: Path) -> None:
    """Plain .conllu without TokenId= tags still aligns multi-token words and constructions."""
    words = ["The", "boar's", "head", "fell."]
    texts_df, passages_df, rt_df, inf2_df, inf3_df = _build_corpus_frames(
        "natural_stories",
        [("1", words)],
        include_text_features=True,
    )
    gold_dir = tmp_path / "gold_ud"
    gold_dir.mkdir(parents=True, exist_ok=True)
    conllu_lines = [
        "# text_id = 1",
        "1\tThe\tthe\tDET\tDT\t_\t4\tdet\t_\t_",
        "2\tboar\tboar\tNOUN\tNN\t_\t4\tnmod:poss\t_\t_",
        "3\t's\t's\tPART\tPOS\t_\t2\tcase\t_\t_",
        "4\thead\thead\tNOUN\tNN\t_\t5\tnsubj\t_\t_",
        "5\tfell\tfall\tVERB\tVBD\t_\t0\troot\t_\t_",
        "6\t.\t.\tPUNCT\t.\t_\t5\tpunct\t_\t_",
        "",
    ]
    (gold_dir / "ns.conllu").write_text("\n".join(conllu_lines), encoding="utf-8")
    (gold_dir / "constructions.tsv").write_text(
        "text_id\tword_id\tis_garden_path\tconstruction_type\n1\t3\t1\tNP/S ambig\n",
        encoding="utf-8",
    )

    ling_df = annotate_corpus_linguistics(
        corpus="natural_stories",
        texts_df=texts_df,
        passages_df=passages_df,
        rt_df=rt_df,
        base_olmo2_inf=inf2_df,
        base_olmo3_inf=inf3_df,
        nlp=_FakeNlp(),
        gold_ns_dir=gold_dir,
    )
    boars = ling_df.loc[ling_df["word_id"] == 1].iloc[0]
    assert float(boars["gold_dep_len"]) == pytest.approx(2.0)
    assert str(boars["gold_deprel"]) == "nmod:poss"
    fell = ling_df.loc[ling_df["word_id"] == 3].iloc[0]
    assert float(fell["gold_dep_len"]) == pytest.approx(0.0)
    assert bool(fell["is_garden_path"]) is True
    assert str(fell["construction_type"]) == "NP/S ambig"
