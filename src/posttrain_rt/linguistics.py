"""WP3.3/WP4.3 linguistic pre-tagging, GECO parse-shadow/chunking, and Natural Stories gold UD."""

from __future__ import annotations

import difflib
import logging
import os
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import openpyxl
import pandas as pd
from scipy.stats import pearsonr, spearmanr

import posttrain_rt.corpora as corpora
from posttrain_rt.config import CorpusName
from posttrain_rt.corpora import _clean_id_series, reconstruct_passage_offsets, strip_edge_punct
from posttrain_rt.lme_cv import _coerce_bool_series, _compute_fallback_word_features

logger = logging.getLogger(__name__)

_NS_GOLD_BASE_URL = "https://raw.githubusercontent.com/languageMIT/naturalstories/master/"
_NS_CONLLX_REL = "parses/ud/stories-aligned.conllx"
_NS_XLSX_REL = "parsed-natural-stories.xlsx"

_DEFAULT_CHUNK_WORDS: int = 2000
_CHUNK_SEARCH_RADIUS: int = 500
_MIN_TAIL_CHUNK_WORDS: int = 300

_SENT_END_PUNCT_RE = re.compile(r"(?<!\.)[.!?][\"')\]]*$")
_ANY_SENT_END_RE = re.compile(r"[.!?][\"')\]]*$")
_ABBR_RE = re.compile(r"^(?:mr|mrs|ms|dr|prof|sr|jr|st)\.$", re.IGNORECASE)
_ALNUM_NORM_RE = re.compile(r"[^a-z0-9]+")
_TOKEN_ID_MISC_RE = re.compile(r"(?:^|\|)TokenId=([^|\s]+)")

_AMBIG_CONSTRUCTION_COLS: frozenset[str] = frozenset(
    {
        "np/s ambig",
        "mv/rr ambig easier",
        "mv/rr ambig hard",
        "attachment ambig",
    }
)

LINGUISTICS_COLUMNS: tuple[str, ...] = (
    "corpus",
    "text_id",
    "word_id",
    "word",
    "word_clean",
    "freq_quartile",
    "entropy_bin_olmo2_base",
    "entropy_bin_olmo3_base",
    "spacy_pos",
    "spacy_dep",
    "spacy_dep_len",
    "spacy_max_dep_len",
    "spacy_is_head_right",
    "spacy_sent_id",
    "spacy_word_in_sent",
    "spacy_align_ok",
    "is_high_dep_len",
    "gold_dep_len",
    "gold_deprel",
    "is_garden_path",
    "construction_type",
)

LINGUISTICS_SUMMARY_COLUMNS: tuple[str, ...] = (
    "corpus",
    "n_words",
    "n_valid_alpha",
    "align_ok_rate",
    "spacy_vs_gold_spearman",
    "spacy_vs_gold_pearson",
    "p75_dep_len",
    "n_garden_path",
)


@dataclass(frozen=True)
class _ShadowWordSpan:
    orig_pos: int
    shadow_char_start: int
    shadow_char_end: int
    shadow_core_start: int
    shadow_core_end: int
    raw_word: str
    valid: bool


@dataclass(frozen=True)
class _ConllToken:
    tok_id: int
    form: str
    head_id: int
    deprel: str
    token_id_tag: str | None


def _resolve_gold_ud_dir(raw_dir: Path) -> Path:
    if raw_dir.name == "gold_ud":
        return raw_dir
    if raw_dir.name == "natural_stories":
        return raw_dir / "gold_ud"
    return raw_dir / "natural_stories" / "gold_ud"


def download_natural_stories_gold(raw_dir: Path, force: bool = False) -> Path:
    """Download Natural Stories gold UD parses and construction labels atomically."""
    gold_dir = _resolve_gold_ud_dir(raw_dir)
    gold_dir.mkdir(parents=True, exist_ok=True)
    targets = (
        (f"{_NS_GOLD_BASE_URL}{_NS_CONLLX_REL}", gold_dir / "stories-aligned.conllx"),
        (f"{_NS_GOLD_BASE_URL}{_NS_XLSX_REL}", gold_dir / "parsed-natural-stories.xlsx"),
    )
    for url, dest in targets:
        corpora._download_file_atomic(url, dest, force=force)
    return gold_dir


def _clean_shadow_edge_punct(segment: str) -> str:
    if not segment:
        return ""
    cleaned = re.sub(r"\.{3,}|…", " ... ", segment)
    cleaned = re.sub(r'"{2,}', '"', cleaned)
    return re.sub(r" {2,}", " ", cleaned)


def _clean_shadow_masked_word(word: str) -> str:
    cleaned = re.sub(r"\.{2,}|…", " ... ", word)
    cleaned = re.sub(r'"{2,}', '" ', cleaned)
    cleaned = re.sub(r"(?<=[A-Za-z])\.(?=[A-Z][a-z])", ". ", cleaned)
    cleaned = re.sub(r" {2,}", " ", cleaned).strip()
    return cleaned if cleaned else word


def _build_passage_parse_shadow(
    text_full: str,
    char_starts: np.ndarray,
    char_ends: np.ndarray,
    core_starts: np.ndarray,
    core_ends: np.ndarray,
    raw_words: Sequence[str],
    orig_positions: Sequence[int],
    valid_flags: Sequence[bool],
) -> tuple[str, list[_ShadowWordSpan]]:
    parts: list[str] = []
    spans: list[_ShadowWordSpan] = []
    prev_end = 0
    shadow_cursor = 0

    for idx in range(len(orig_positions)):
        cs = int(char_starts[idx])
        ce = int(char_ends[idx])
        ks = int(core_starts[idx])
        ke = int(core_ends[idx])
        raw_word = text_full[cs:ce] if 0 <= cs <= ce <= len(text_full) else str(raw_words[idx])
        gap = text_full[prev_end:cs] if prev_end <= cs <= len(text_full) else " "
        parts.append(gap)
        shadow_cursor += len(gap)

        is_valid = bool(valid_flags[idx]) and (ke > ks)
        if not is_valid:
            sw = _clean_shadow_masked_word(raw_word)
            parts.append(sw)
            spans.append(
                _ShadowWordSpan(
                    orig_pos=int(orig_positions[idx]),
                    shadow_char_start=shadow_cursor,
                    shadow_char_end=shadow_cursor + len(sw),
                    shadow_core_start=shadow_cursor,
                    shadow_core_end=shadow_cursor,
                    raw_word=raw_word,
                    valid=False,
                )
            )
            shadow_cursor += len(sw)
        else:
            rel_ks = max(0, min(len(raw_word), ks - cs))
            rel_ke = max(rel_ks, min(len(raw_word), ke - cs))
            pref = _clean_shadow_edge_punct(raw_word[:rel_ks]).lstrip()
            core = raw_word[rel_ks:rel_ke]
            suff = _clean_shadow_edge_punct(raw_word[rel_ke:]).rstrip()
            sw = pref + core + suff
            parts.append(sw)
            sh_core_s = shadow_cursor + len(pref)
            sh_core_e = sh_core_s + len(core)
            spans.append(
                _ShadowWordSpan(
                    orig_pos=int(orig_positions[idx]),
                    shadow_char_start=shadow_cursor,
                    shadow_char_end=shadow_cursor + len(sw),
                    shadow_core_start=sh_core_s,
                    shadow_core_end=sh_core_e,
                    raw_word=raw_word,
                    valid=True,
                )
            )
            shadow_cursor += len(sw)

        prev_end = ce

    if prev_end < len(text_full):
        parts.append(text_full[prev_end:])
    return "".join(parts), spans


def _plan_sentence_safe_chunks(
    spans: Sequence[_ShadowWordSpan],
    *,
    target_words: int = _DEFAULT_CHUNK_WORDS,
    search_radius: int = _CHUNK_SEARCH_RADIUS,
    min_tail_words: int = _MIN_TAIL_CHUNK_WORDS,
) -> list[tuple[int, int]]:
    n_words = len(spans)
    if n_words == 0:
        return []
    if n_words <= target_words + min_tail_words:
        return [(0, n_words)]

    chunks: list[tuple[int, int]] = []
    lo = 0
    while lo < n_words:
        if n_words - lo <= target_words + min_tail_words:
            chunks.append((lo, n_words))
            break

        ideal = min(n_words - 1, lo + target_words)
        win_lo = max(lo + max(1, target_words // 2), ideal - search_radius)
        win_hi = min(n_words - 1, ideal + search_radius)

        best_split: int | None = None
        best_dist = 10**9
        for cand in range(win_lo, win_hi + 1):
            w = spans[cand].raw_word
            if spans[cand].valid and _SENT_END_PUNCT_RE.search(w) and not _ABBR_RE.match(w):
                dist = abs((cand + 1) - ideal)
                if dist < best_dist:
                    best_dist = dist
                    best_split = cand + 1

        if best_split is None:
            for cand in range(win_lo, win_hi + 1):
                w = spans[cand].raw_word
                if _ANY_SENT_END_RE.search(w) and not _ABBR_RE.match(w):
                    dist = abs((cand + 1) - ideal)
                    if dist < best_dist:
                        best_dist = dist
                        best_split = cand + 1

        if best_split is None:
            for cand in range(lo + 1, n_words - 1):
                w = spans[cand].raw_word
                if _ANY_SENT_END_RE.search(w) and not _ABBR_RE.match(w):
                    dist = abs((cand + 1) - ideal)
                    if dist < best_dist:
                        best_dist = dist
                        best_split = cand + 1

        if best_split is None or best_split <= lo:
            best_split = max(lo + 1, ideal)
        chunks.append((lo, best_split))
        lo = best_split

    return chunks


def _run_nlp_pipe(nlp: Any, texts: Sequence[str]) -> list[Any]:
    if not texts:
        return []
    if hasattr(nlp, "pipe"):
        return list(nlp.pipe(texts))
    return [nlp(text) for text in texts]


def _extract_doc_sent_positions(
    doc: Any, sent_offset: int
) -> tuple[dict[int, tuple[int, int]], int]:
    sent_map: dict[int, tuple[int, int]] = {}
    if hasattr(doc, "sents"):
        sents = list(doc.sents)
        if sents:
            for local_sid, sent in enumerate(sents):
                global_sid = sent_offset + local_sid
                for pos_in_sent, tok in enumerate(sent):
                    sent_map[int(tok.i)] = (global_sid, pos_in_sent)
            return sent_map, len(sents)

    cur_sid = -1
    pos_in_sent = 0
    for tok in doc:
        if cur_sid < 0 or bool(getattr(tok, "is_sent_start", False)):
            cur_sid += 1
            pos_in_sent = 0
        sent_map[int(tok.i)] = (sent_offset + cur_sid, pos_in_sent)
        pos_in_sent += 1
    n_sents = (cur_sid + 1) if cur_sid >= 0 else 0
    return sent_map, n_sents


def _select_spacy_span_head(matched: Sequence[Any]) -> Any:
    span_indices = {int(tok.i) for tok in matched}
    for tok in matched:
        if str(tok.pos_) != "PUNCT" and int(tok.head.i) not in span_indices:
            return tok
    for tok in matched:
        if int(tok.head.i) not in span_indices:
            return tok
    for tok in matched:
        if int(tok.head.i) == int(tok.i):
            return tok
    return matched[-1]


def _spacy_token_dep_len(tok: Any) -> float:
    head_i = int(tok.head.i)
    tok_i = int(tok.i)
    return 0.0 if head_i == tok_i else float(abs(tok_i - head_i))


def _resolve_text_word_features(
    corpus: CorpusName,
    texts_df: pd.DataFrame,
    rt_df: pd.DataFrame,
) -> tuple[pd.Series, np.ndarray, np.ndarray]:
    tids = _clean_id_series(texts_df["text_id"])
    wids = pd.to_numeric(texts_df["word_id"], errors="raise").astype("int32")
    raw_words = ["" if pd.isna(v) else str(v) for v in texts_df["word"].tolist()]

    if "word_clean" in texts_df.columns:
        raw_clean = texts_df["word_clean"].tolist()
        clean_list = [
            strip_edge_punct(w)[0] if (c is None or pd.isna(c)) else str(c)
            for w, c in zip(raw_words, raw_clean, strict=True)
        ]
    else:
        clean_list = [strip_edge_punct(w)[0] for w in raw_words]
    word_clean_series = pd.Series(clean_list, index=texts_df.index, dtype="string")

    rt_lookup: pd.DataFrame | None = None
    if not rt_df.empty and {"text_id", "word_id"}.issubset(rt_df.columns):
        rt_sub = rt_df
        if "corpus" in rt_df.columns and rt_df["corpus"].astype(str).nunique() > 1:
            rt_sub = rt_df[rt_df["corpus"].astype(str) == corpus]
        if not rt_sub.empty:
            rt_keys = pd.DataFrame(
                {
                    "_tid": _clean_id_series(rt_sub["text_id"]),
                    "_wid": pd.to_numeric(rt_sub["word_id"], errors="raise").astype("int32"),
                },
                index=rt_sub.index,
            )
            if "log_freq" in rt_sub.columns:
                rt_keys["_rt_log_freq"] = pd.to_numeric(rt_sub["log_freq"], errors="coerce")
            if "has_non_alpha" in rt_sub.columns:
                rt_keys["_rt_has_non_alpha"] = _coerce_bool_series(rt_sub["has_non_alpha"])
            rt_lookup = rt_keys.drop_duplicates(subset=["_tid", "_wid"], keep="first")

    text_key_df = pd.DataFrame({"_tid": tids, "_wid": wids}, index=texts_df.index)
    merged_rt = (
        text_key_df.merge(rt_lookup, on=["_tid", "_wid"], how="left")
        if rt_lookup is not None
        else text_key_df
    )

    # Resolve log_freq
    if "log_freq" in texts_df.columns:
        log_freq_s = pd.to_numeric(texts_df["log_freq"], errors="coerce").astype("float64")
        if "_rt_log_freq" in merged_rt.columns:
            rt_lf = pd.Series(
                merged_rt["_rt_log_freq"].to_numpy(dtype=np.float64), index=texts_df.index
            )
            log_freq_s = log_freq_s.fillna(rt_lf)
    elif "_rt_log_freq" in merged_rt.columns:
        log_freq_s = pd.Series(
            merged_rt["_rt_log_freq"].to_numpy(dtype=np.float64), index=texts_df.index
        )
    else:
        log_freq_s = pd.Series(np.nan, index=texts_df.index, dtype="float64")

    # Resolve has_non_alpha
    if "has_non_alpha" in texts_df.columns:
        has_non_alpha_arr = _coerce_bool_series(texts_df["has_non_alpha"]).to_numpy(dtype=bool)
    elif "_rt_has_non_alpha" in merged_rt.columns:
        rt_hna = merged_rt["_rt_has_non_alpha"].to_numpy(dtype=object)
        has_non_alpha_arr = np.empty(len(texts_df), dtype=bool)
        for pos, (val, w, wc) in enumerate(zip(rt_hna, raw_words, clean_list, strict=True)):
            if val is None or pd.isna(val):
                _, _, fallback_hna = _compute_fallback_word_features(w, wc)
                has_non_alpha_arr[pos] = fallback_hna
            else:
                has_non_alpha_arr[pos] = bool(val)
    else:
        has_non_alpha_arr = np.array(
            [
                _compute_fallback_word_features(w, wc)[2]
                for w, wc in zip(raw_words, clean_list, strict=True)
            ],
            dtype=bool,
        )

    log_freq_arr = log_freq_s.to_numpy(dtype=np.float64, copy=True)
    missing_lf = ~np.isfinite(log_freq_arr)
    if missing_lf.any():
        for row_i in np.flatnonzero(missing_lf):
            pos_i = int(row_i)
            _, fb_lf, _ = _compute_fallback_word_features(raw_words[pos_i], clean_list[pos_i])
            log_freq_arr[pos_i] = fb_lf

    return word_clean_series, log_freq_arr, has_non_alpha_arr


def _align_base_inference(
    corpus: CorpusName,
    texts_df: pd.DataFrame,
    inf_df: pd.DataFrame,
    label: str,
) -> tuple[np.ndarray, np.ndarray]:
    required = {"text_id", "word_id", "n_subtokens", "entropy_first_t1_00"}
    missing = sorted(required - set(inf_df.columns))
    if missing:
        raise KeyError(f"{label} inference frame missing required columns: {missing}")

    sub = inf_df
    if "corpus" in inf_df.columns and inf_df["corpus"].astype(str).nunique() > 1:
        sub = inf_df[inf_df["corpus"].astype(str) == corpus]

    inf_keys = pd.DataFrame(
        {
            "_tid": _clean_id_series(sub["text_id"]),
            "_wid": pd.to_numeric(sub["word_id"], errors="raise").astype("int32"),
            "_nsub": pd.to_numeric(sub["n_subtokens"], errors="coerce").fillna(0).astype("int32"),
            "_ent": pd.to_numeric(sub["entropy_first_t1_00"], errors="coerce").astype("float64"),
        }
    )
    if inf_keys.duplicated(subset=["_tid", "_wid"]).any():
        raise ValueError(f"Duplicate (text_id, word_id) keys found in {label} inference frame.")

    text_keys = pd.DataFrame(
        {
            "_tid": _clean_id_series(texts_df["text_id"]),
            "_wid": pd.to_numeric(texts_df["word_id"], errors="raise").astype("int32"),
        }
    )
    merged = text_keys.merge(inf_keys, on=["_tid", "_wid"], how="left")
    nsub = merged["_nsub"].fillna(0).to_numpy(dtype=np.int32)
    ent = merged["_ent"].to_numpy(dtype=np.float64)
    return nsub, ent


def _compute_quartile_bins(values: np.ndarray, valid_mask: np.ndarray) -> pd.Series:
    n = len(values)
    out = pd.Series(pd.NA, index=range(n), dtype="Int8")
    eligible = valid_mask & np.isfinite(values)
    if not eligible.any():
        return out

    sub = pd.Series(values[eligible], dtype="float64")
    if sub.nunique() < 2:
        out.iloc[np.flatnonzero(eligible)] = np.int8(1)
        return out

    binned = pd.qcut(sub, q=4, labels=False, duplicates="drop")
    if binned.isna().any():
        binned = binned.fillna(0)
    out.iloc[np.flatnonzero(eligible)] = (binned.to_numpy(dtype=np.int16) + 1).astype(np.int8)
    return out


def _resolve_offsets_for_group(
    group_df: pd.DataFrame,
    text_full: str,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    has_cols = {"char_start", "char_end", "core_start", "core_end"}.issubset(group_df.columns)
    if has_cols:
        cs = pd.to_numeric(group_df["char_start"], errors="raise").to_numpy(dtype=np.int32)
        ce = pd.to_numeric(group_df["char_end"], errors="raise").to_numpy(dtype=np.int32)
        ks = pd.to_numeric(group_df["core_start"], errors="raise").to_numpy(dtype=np.int32)
        ke = pd.to_numeric(group_df["core_end"], errors="raise").to_numpy(dtype=np.int32)
        return cs, ce, ks, ke

    words = ["" if pd.isna(v) else str(v) for v in group_df["word"].tolist()]
    rebuilt_text, offsets = reconstruct_passage_offsets(words)
    if rebuilt_text != text_full:
        # Locate words sequentially inside text_full when spacing differs from canonical offsets
        cs_list: list[int] = []
        ce_list: list[int] = []
        ks_list: list[int] = []
        ke_list: list[int] = []
        cursor = 0
        for word in words:
            found = text_full.find(word, cursor)
            if found < 0:
                raise ValueError(f"Could not align word {word!r} in passage text.")
            _, rel_ks, rel_ke = strip_edge_punct(word)
            cs_list.append(found)
            ce_list.append(found + len(word))
            ks_list.append(found + rel_ks)
            ke_list.append(found + rel_ke)
            cursor = found + len(word)
        return (
            np.asarray(cs_list, dtype=np.int32),
            np.asarray(ce_list, dtype=np.int32),
            np.asarray(ks_list, dtype=np.int32),
            np.asarray(ke_list, dtype=np.int32),
        )

    return (
        np.asarray([o[0] for o in offsets], dtype=np.int32),
        np.asarray([o[1] for o in offsets], dtype=np.int32),
        np.asarray([o[2] for o in offsets], dtype=np.int32),
        np.asarray([o[3] for o in offsets], dtype=np.int32),
    )


def _norm_alnum(text: str) -> str:
    return _ALNUM_NORM_RE.sub("", text.lower())


def _parse_conll_sentences(path: Path) -> list[tuple[str | None, list[_ConllToken]]]:
    sentences: list[tuple[str | None, list[_ConllToken]]] = []
    cur_doc: str | None = None
    cur_tokens: list[_ConllToken] = []

    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line:
            if cur_tokens:
                sentences.append((cur_doc, cur_tokens))
                cur_tokens = []
            continue
        if line.startswith("#"):
            m = re.match(r"^#\s*(?:newdoc\s+id|text_id|story_id)\s*=\s*(\S+)", line)
            if m is not None:
                cur_doc = m.group(1)
            continue
        cols = raw_line.split("\t")
        if len(cols) < 8:
            continue
        tok_id_str = cols[0].strip()
        if not tok_id_str.isdigit():
            continue
        tok_id = int(tok_id_str)
        form = cols[1]
        head_str = cols[6].strip()
        head_id = int(head_str) if head_str.isdigit() else 0
        deprel = cols[7].strip()
        misc = cols[9].strip() if len(cols) > 9 else "_"
        m_tid = _TOKEN_ID_MISC_RE.search(misc)
        tag = m_tid.group(1) if m_tid is not None else None
        cur_tokens.append(
            _ConllToken(
                tok_id=tok_id,
                form=form,
                head_id=head_id,
                deprel=deprel,
                token_id_tag=tag,
            )
        )

    if cur_tokens:
        sentences.append((cur_doc, cur_tokens))
    return sentences


def _select_conll_span_head(tokens: Sequence[_ConllToken]) -> _ConllToken:
    non_punct = [t for t in tokens if t.deprel.lower() != "punct"]
    cand = non_punct if non_punct else list(tokens)
    span_ids = {t.tok_id for t in cand}
    for tok in cand:
        if tok.head_id != 0 and tok.head_id not in span_ids:
            return tok
    for tok in cand:
        if tok.head_id == 0:
            return tok
    return cand[-1]


def _extract_gold_ud_alignments(
    conll_path: Path,
    texts_df: pd.DataFrame,
) -> tuple[
    dict[tuple[str, int], tuple[float, str, int]],
    dict[str, list[tuple[int, str]]],
]:
    """Return word-level ``(gold_dep_len, gold_deprel, sent_idx)`` and per-story sentence texts."""
    sentences = _parse_conll_sentences(conll_path)
    has_token_ids = any(
        tok.token_id_tag is not None for _, sent in sentences for tok in sent
    )

    word_gold: dict[tuple[str, int], tuple[float, str, int]] = {}
    story_sents: dict[str, list[tuple[int, str]]] = {}

    if has_token_ids:
        sent_counter_by_story: dict[str, int] = {}
        by_story_zone: dict[tuple[str, int], list[tuple[_ConllToken, int]]] = {}
        for _, sent in sentences:
            if not sent:
                continue
            first_tag = next((t.token_id_tag for t in sent if t.token_id_tag), None)
            if first_tag is None:
                continue
            story_id = first_tag.split(".", 1)[0]
            sent_idx = sent_counter_by_story.get(story_id, 0)
            sent_counter_by_story[story_id] = sent_idx + 1
            story_sents.setdefault(story_id, []).append(
                (sent_idx, " ".join(tok.form for tok in sent))
            )
            for tok in sent:
                if not tok.token_id_tag:
                    continue
                parts = tok.token_id_tag.split(".")
                if len(parts) < 2 or not parts[1].isdigit():
                    continue
                by_story_zone.setdefault((parts[0], int(parts[1])), []).append((tok, sent_idx))

        # Map (story, zone) -> (text_id, word_id) where zone is 1-based matching corpora.py order
        unique_zones_by_story: dict[str, list[int]] = {}
        for st, z in by_story_zone:
            unique_zones_by_story.setdefault(st, []).append(z)

        tids_s = _clean_id_series(texts_df["text_id"])
        wids_s = pd.to_numeric(texts_df["word_id"], errors="raise").astype("int32")
        for tid in sorted(set(tids_s.tolist())):
            zones = sorted(set(unique_zones_by_story.get(tid, [])))
            if not zones:
                continue
            sub_wids = sorted(wids_s[tids_s == tid].tolist())
            if len(zones) == len(sub_wids):
                zone_to_wid = dict(zip(zones, sub_wids, strict=True))
            else:
                zone_to_wid = {z: z - 1 for z in zones}

            for zone in zones:
                entries = by_story_zone[(tid, zone)]
                toks = [e[0] for e in entries]
                sent_idx = entries[0][1]
                head_tok = _select_conll_span_head(toks)
                dep_len = (
                    0.0
                    if head_tok.head_id == 0
                    else float(abs(head_tok.tok_id - head_tok.head_id))
                )
                word_gold[(tid, zone_to_wid[zone])] = (dep_len, head_tok.deprel, sent_idx)
        return word_gold, story_sents

    # Fallback sequential alignment when CoNLL-U omits TokenId= tags
    sents_by_doc: dict[str, list[tuple[int, list[_ConllToken]]]] = {}
    counters: dict[str, int] = {}
    for doc_id, sent in sentences:
        tid = doc_id or "1"
        s_idx = counters.get(tid, 0)
        counters[tid] = s_idx + 1
        sents_by_doc.setdefault(tid, []).append((s_idx, sent))
        story_sents.setdefault(tid, []).append((s_idx, " ".join(tok.form for tok in sent)))

    tids_s = _clean_id_series(texts_df["text_id"])
    wids_s = pd.to_numeric(texts_df["word_id"], errors="raise").astype("int32")
    words_s = ["" if pd.isna(v) else str(v) for v in texts_df["word"].tolist()]
    for tid, doc_sents in sents_by_doc.items():
        flat_toks: list[tuple[_ConllToken, int]] = [
            (tok, s_idx) for s_idx, sent in doc_sents for tok in sent
        ]
        mask = (tids_s == tid).to_numpy(dtype=bool)
        row_indices = np.flatnonzero(mask)
        order = sorted(row_indices.tolist(), key=lambda i: int(wids_s.iloc[i]))
        t_ptr = 0
        for row_i in order:
            wid = int(wids_s.iloc[row_i])
            target_norm = _norm_alnum(words_s[row_i])
            if not target_norm:
                continue
            while t_ptr < len(flat_toks) and not _norm_alnum(flat_toks[t_ptr][0].form):
                t_ptr += 1
            if t_ptr >= len(flat_toks):
                break
            matched: list[tuple[_ConllToken, int]] = []
            acc = ""
            k = t_ptr
            while k < len(flat_toks) and len(acc) < len(target_norm):
                matched.append(flat_toks[k])
                acc += _norm_alnum(flat_toks[k][0].form)
                k += 1
            if acc == target_norm and matched:
                t_ptr = k
                while t_ptr < len(flat_toks) and not _norm_alnum(flat_toks[t_ptr][0].form):
                    t_ptr += 1
                head_tok = _select_conll_span_head([m[0] for m in matched])
                dep_len = (
                    0.0 if head_tok.head_id == 0 else float(abs(head_tok.tok_id - head_tok.head_id))
                )
                word_gold[(tid, wid)] = (dep_len, head_tok.deprel, matched[0][1])

    return word_gold, story_sents


def _is_truthy_flag(val: object) -> bool:
    if val is None or bool(pd.isna(val)):
        return False
    if isinstance(val, (bool, np.bool_)):
        return bool(val)
    if isinstance(val, (int, float, np.integer, np.floating)):
        return float(val) > 0.0
    text = str(val).strip().lower()
    if text in {"", "0", "0.0", "false", "no", "none", "na", "nan"}:
        return False
    try:
        return float(text) > 0.0
    except ValueError:
        return text in {"true", "yes", "y", "1", "t"}


def _load_constructions_from_tsv(
    tsv_path: Path,
) -> tuple[
    dict[tuple[str, int], tuple[bool, str | None]],
    dict[tuple[str, int], tuple[bool, str | None]],
]:
    df = pd.read_csv(tsv_path, sep="\t", keep_default_na=False)
    sent_map: dict[tuple[str, int], tuple[bool, str | None]] = {}
    word_map: dict[tuple[str, int], tuple[bool, str | None]] = {}

    cols_lower = {c.lower(): c for c in df.columns}
    tid_col = next(
        (cols_lower[k] for k in ("text_id", "story_id", "item") if k in cols_lower), None
    )
    if tid_col is None:
        raise KeyError(f"Construction TSV {tsv_path.name} missing text_id/story_id/item column.")
    wid_col = next((cols_lower[k] for k in ("word_id", "zone") if k in cols_lower), None)
    sidx_col = next(
        (
            cols_lower[k]
            for k in ("sent_idx", "sent_id", "sentnum", "sentence_id")
            if k in cols_lower
        ),
        None,
    )
    gp_col = cols_lower.get("is_garden_path")
    ctype_col = cols_lower.get("construction_type")

    for _, row in df.iterrows():
        tid = str(row[tid_col]).strip()
        if tid.endswith(".0"):
            tid = tid[:-2]
        is_gp = _is_truthy_flag(row[gp_col]) if gp_col is not None else False
        ctype_raw = str(row[ctype_col]).strip() if ctype_col is not None else ""
        ctype = ctype_raw if ctype_raw else None
        if not is_gp and ctype is not None:
            low_parts = {p.strip().lower() for p in ctype.split(";")}
            if low_parts & _AMBIG_CONSTRUCTION_COLS:
                is_gp = True

        if wid_col is not None and str(row[wid_col]).strip() != "":
            wid_val = int(float(str(row[wid_col])))
            if wid_col.lower() == "zone":
                wid_val -= 1
            word_map[(tid, wid_val)] = (is_gp, ctype)
        elif sidx_col is not None and str(row[sidx_col]).strip() != "":
            s_val = int(float(str(row[sidx_col])))
            sent_map[(tid, s_val)] = (is_gp, ctype)

    return sent_map, word_map


def _load_constructions_from_xlsx(
    xlsx_path: Path,
    story_sents: Mapping[str, Sequence[tuple[int, str]]],
) -> dict[tuple[str, int], tuple[bool, str | None]]:
    sent_map: dict[tuple[str, int], tuple[bool, str | None]] = {}
    wb = openpyxl.load_workbook(xlsx_path, read_only=True, data_only=True)
    try:
        story_norms: dict[str, tuple[str, list[tuple[int, int, int]]]] = {}
        for tid, s_list in story_sents.items():
            spans: list[tuple[int, int, int]] = []
            parts: list[str] = []
            pos = 0
            for s_idx, s_txt in s_list:
                n_txt = _norm_alnum(s_txt)
                parts.append(n_txt)
                spans.append((pos, pos + len(n_txt), s_idx))
                pos += len(n_txt)
            story_norms[tid] = ("".join(parts), spans)

        for sheet_name in wb.sheetnames:
            ws = wb[sheet_name]
            rows = list(ws.iter_rows(values_only=True))
            if len(rows) < 2:
                continue
            headers = rows[0]
            data_rows = [r for r in rows[1:] if r and r[0] is not None and r[1] is not None]
            if not data_rows:
                continue

            # Match sheet to story_id by prefix, handling swapped Tourette/Tulips sheet order
            first_norm = _norm_alnum(str(data_rows[0][1]))
            matched_tid: str | None = None
            best_prefix_score = -1.0
            for tid, s_list in story_sents.items():
                if not s_list:
                    continue
                cand_norm = _norm_alnum(s_list[0][1])
                k = min(25, len(first_norm), len(cand_norm))
                if k > 0 and first_norm[:k] == cand_norm[:k]:
                    matched_tid = tid
                    break
                score = difflib.SequenceMatcher(None, first_norm[:60], cand_norm[:60]).ratio()
                if score > best_prefix_score:
                    best_prefix_score = score
                    matched_tid = tid
            if matched_tid is None or (
                best_prefix_score >= 0 and best_prefix_score < 0.65 and not first_norm
            ):
                continue
            # Skip non-story sheets (e.g. "Dundee Sentences")
            if best_prefix_score >= 0 and best_prefix_score < 0.65:
                first_cand = _norm_alnum(story_sents[matched_tid][0][1])
                if not (first_norm[:15] and first_norm[:15] == first_cand[:15]):
                    continue

            c_full, c_spans = story_norms[matched_tid]
            x_spans: list[tuple[int, int, tuple[object, ...]]] = []
            x_parts: list[str] = []
            x_pos = 0
            for r in data_rows:
                rn = _norm_alnum(str(r[1]))
                x_parts.append(rn)
                x_spans.append((x_pos, x_pos + len(rn), r))
                x_pos += len(rn)
            x_full = "".join(x_parts)

            sm = difflib.SequenceMatcher(None, c_full, x_full, autojunk=False)
            blocks = sm.get_matching_blocks()

            def _map_pos(ci: int, _blocks: Sequence[difflib.Match] = blocks) -> int:
                best_b = 0
                best_d = 10**9
                for a, b, size in _blocks:
                    if size == 0:
                        continue
                    if a <= ci < a + size:
                        return b + (ci - a)
                    d = min(abs(ci - a), abs(ci - (a + size - 1)))
                    if d < best_d:
                        best_d = d
                        best_b = b if ci < a else b + size - 1
                return best_b

            constr_cols = [
                (col_i, str(h).strip())
                for col_i, h in enumerate(headers)
                if h is not None and str(h).strip() not in {"SentNum", "Sentence"}
            ]
            for s_lo, s_hi, s_idx in c_spans:
                mid = (s_lo + s_hi) // 2
                xp = _map_pos(mid)
                matched_row = next(
                    (r for x_lo, x_hi, r in x_spans if x_lo <= xp < x_hi),
                    data_rows[-1],
                )
                active: list[str] = []
                is_gp = False
                for col_i, col_name in constr_cols:
                    val = matched_row[col_i] if col_i < len(matched_row) else None
                    if _is_truthy_flag(val):
                        active.append(col_name)
                        if col_name.lower() in _AMBIG_CONSTRUCTION_COLS:
                            is_gp = True
                sent_map[(matched_tid, s_idx)] = (is_gp, ";".join(active) if active else None)
    finally:
        wb.close()
    return sent_map


def _load_natural_stories_gold(
    gold_ns_dir: Path | None,
    texts_df: pd.DataFrame,
) -> tuple[
    dict[tuple[str, int], tuple[float, str, int]],
    dict[tuple[str, int], tuple[bool, str | None]],
    dict[tuple[str, int], tuple[bool, str | None]],
]:
    if gold_ns_dir is None:
        default_dir = Path("data/raw/natural_stories/gold_ud")
        if default_dir.is_dir():
            gold_ns_dir = default_dir
        else:
            raise FileNotFoundError(
                "gold_ns_dir is required for natural_stories; run download_natural_stories_gold()."
            )
    if not gold_ns_dir.is_dir():
        raise FileNotFoundError(f"Natural Stories gold_ud directory does not exist: {gold_ns_dir}")

    conll_candidates = sorted(
        [*gold_ns_dir.glob("*.conllx"), *gold_ns_dir.glob("*.conllu")]
    )
    if not conll_candidates:
        raise FileNotFoundError(f"No .conllx or .conllu file found in {gold_ns_dir}")
    conll_path = next(
        (p for p in conll_candidates if p.name == "stories-aligned.conllx"),
        conll_candidates[0],
    )

    word_gold, story_sents = _extract_gold_ud_alignments(conll_path, texts_df)

    sent_constructions: dict[tuple[str, int], tuple[bool, str | None]] = {}
    word_constructions: dict[tuple[str, int], tuple[bool, str | None]] = {}

    tsv_candidates = sorted(
        p
        for p in gold_ns_dir.glob("*.tsv")
        if p.name != "words.tsv" and not p.name.startswith("processed_")
    )
    xlsx_path = gold_ns_dir / "parsed-natural-stories.xlsx"
    if not xlsx_path.is_file():
        xlsx_list = sorted(gold_ns_dir.glob("*.xlsx"))
        xlsx_path = xlsx_list[0] if xlsx_list else xlsx_path

    if tsv_candidates:
        sent_constructions, word_constructions = _load_constructions_from_tsv(tsv_candidates[0])
    elif xlsx_path.is_file():
        sent_constructions = _load_constructions_from_xlsx(xlsx_path, story_sents)

    return word_gold, sent_constructions, word_constructions


def annotate_corpus_linguistics(
    corpus: CorpusName,
    texts_df: pd.DataFrame,
    passages_df: pd.DataFrame,
    rt_df: pd.DataFrame,
    base_olmo2_inf: pd.DataFrame,
    base_olmo3_inf: pd.DataFrame,
    nlp: Any,
    gold_ns_dir: Path | None = None,
) -> pd.DataFrame:
    """Annotate word-level stimulus quantiles, spaCy parses, and Natural Stories gold UD tags."""
    if len(texts_df) == 0:
        return pd.DataFrame(
            {
                "corpus": pd.Series([], dtype="string"),
                "text_id": pd.Series([], dtype="string"),
                "word_id": pd.Series([], dtype="int32"),
                "word": pd.Series([], dtype="string"),
                "word_clean": pd.Series([], dtype="string"),
                "freq_quartile": pd.Series([], dtype="Int8"),
                "entropy_bin_olmo2_base": pd.Series([], dtype="Int8"),
                "entropy_bin_olmo3_base": pd.Series([], dtype="Int8"),
                "spacy_pos": pd.Series([], dtype="string"),
                "spacy_dep": pd.Series([], dtype="string"),
                "spacy_dep_len": pd.Series([], dtype="float32"),
                "spacy_max_dep_len": pd.Series([], dtype="float32"),
                "spacy_is_head_right": pd.Series([], dtype="bool"),
                "spacy_sent_id": pd.Series([], dtype="int32"),
                "spacy_word_in_sent": pd.Series([], dtype="int32"),
                "spacy_align_ok": pd.Series([], dtype="bool"),
                "is_high_dep_len": pd.Series([], dtype="bool"),
                "gold_dep_len": pd.Series([], dtype="float32"),
                "gold_deprel": pd.Series([], dtype="string"),
                "is_garden_path": pd.Series([], dtype="bool"),
                "construction_type": pd.Series([], dtype="string"),
            }
        )

    n_rows = len(texts_df)
    tids = _clean_id_series(texts_df["text_id"])
    wids = pd.to_numeric(texts_df["word_id"], errors="raise").astype("int32")
    words_list = ["" if pd.isna(v) else str(v) for v in texts_df["word"].tolist()]
    word_clean_series, log_freq_arr, has_non_alpha_arr = _resolve_text_word_features(
        corpus, texts_df, rt_df
    )

    nsub_o2, ent_o2 = _align_base_inference(corpus, texts_df, base_olmo2_inf, "olmo2_7b/base")
    nsub_o3, ent_o3 = _align_base_inference(corpus, texts_df, base_olmo3_inf, "olmo3_7b/base")
    n_subtokens_ok = (nsub_o2 > 0) & (nsub_o3 > 0)
    if "n_subtokens" in texts_df.columns:
        t_nsub = pd.to_numeric(texts_df["n_subtokens"], errors="coerce").fillna(0).to_numpy()
        n_subtokens_ok &= t_nsub > 0

    valid_mask = (~has_non_alpha_arr) & n_subtokens_ok

    freq_quartile = _compute_quartile_bins(log_freq_arr, valid_mask)
    entropy_bin_o2 = _compute_quartile_bins(ent_o2, valid_mask)
    entropy_bin_o3 = _compute_quartile_bins(ent_o3, valid_mask)

    # Index passages by cleaned text_id
    passage_map: dict[str, str] = {}
    p_tids = _clean_id_series(passages_df["text_id"]).tolist()
    p_texts = passages_df["text_full"].astype(str).tolist()
    for p_tid, p_text in zip(p_tids, p_texts, strict=True):
        passage_map[p_tid] = p_text

    # Prepare output arrays aligned to texts_df row positions
    spacy_pos_arr: list[object] = [pd.NA] * n_rows
    spacy_dep_arr: list[object] = [pd.NA] * n_rows
    spacy_dep_len_arr = np.full(n_rows, np.nan, dtype=np.float32)
    spacy_max_dep_len_arr = np.full(n_rows, np.nan, dtype=np.float32)
    spacy_is_head_right_arr = np.zeros(n_rows, dtype=bool)
    spacy_sent_id_arr = np.full(n_rows, -1, dtype=np.int32)
    spacy_word_in_sent_arr = np.full(n_rows, -1, dtype=np.int32)
    spacy_align_ok_arr = np.zeros(n_rows, dtype=bool)

    # Group rows by text_id in passage order
    group_indices: dict[str, list[int]] = {}
    for pos, tid_val in enumerate(tids.tolist()):
        group_indices.setdefault(tid_val, []).append(pos)

    for tid_val, row_positions in group_indices.items():
        if tid_val not in passage_map:
            raise KeyError(f"Missing passage in passages_df for text_id={tid_val!r}")
        sorted_pos = sorted(row_positions, key=lambda i: int(wids.iloc[i]))
        group_df = texts_df.iloc[sorted_pos]
        text_full = passage_map[tid_val]
        cs_arr, ce_arr, ks_arr, ke_arr = _resolve_offsets_for_group(group_df, text_full)

        shadow_text, spans = _build_passage_parse_shadow(
            text_full=text_full,
            char_starts=cs_arr,
            char_ends=ce_arr,
            core_starts=ks_arr,
            core_ends=ke_arr,
            raw_words=[words_list[i] for i in sorted_pos],
            orig_positions=sorted_pos,
            valid_flags=[bool(valid_mask[i]) for i in sorted_pos],
        )

        chunks = _plan_sentence_safe_chunks(spans)
        chunk_texts = [
            shadow_text[spans[lo].shadow_char_start : spans[hi - 1].shadow_char_end]
            for lo, hi in chunks
        ]
        docs = _run_nlp_pipe(nlp, chunk_texts)

        sent_offset = 0
        for (lo, hi), doc in zip(chunks, docs, strict=True):
            chunk_base = spans[lo].shadow_char_start
            sent_info, n_sents = _extract_doc_sent_positions(doc, sent_offset)
            tok_spans = [
                (chunk_base + int(tok.idx), chunk_base + int(tok.idx) + len(str(tok.text)), tok)
                for tok in doc
                if not bool(getattr(tok, "is_space", False)) and str(tok.text) != ""
            ]
            t_ptr = 0
            for span_i in range(lo, hi):
                sp = spans[span_i]
                if not sp.valid:
                    continue
                ks = sp.shadow_core_start
                ke = sp.shadow_core_end
                while t_ptr < len(tok_spans) and tok_spans[t_ptr][1] <= ks:
                    t_ptr += 1
                j = t_ptr
                matched_toks: list[Any] = []
                while j < len(tok_spans) and tok_spans[j][0] < ke:
                    if tok_spans[j][1] > ks:
                        matched_toks.append(tok_spans[j][2])
                    j += 1

                if not matched_toks:
                    continue

                head_tok = _select_spacy_span_head(matched_toks)
                dep_len = _spacy_token_dep_len(head_tok)
                max_dep_len = max(_spacy_token_dep_len(t) for t in matched_toks)
                s_id, w_in_s = sent_info.get(int(head_tok.i), (-1, -1))

                rpos = sp.orig_pos
                spacy_pos_arr[rpos] = str(head_tok.pos_)
                spacy_dep_arr[rpos] = str(head_tok.dep_)
                spacy_dep_len_arr[rpos] = np.float32(dep_len)
                spacy_max_dep_len_arr[rpos] = np.float32(max_dep_len)
                spacy_is_head_right_arr[rpos] = int(head_tok.head.i) > int(head_tok.i)
                spacy_sent_id_arr[rpos] = np.int32(s_id)
                spacy_word_in_sent_arr[rpos] = np.int32(w_in_s)
                spacy_align_ok_arr[rpos] = True

            sent_offset += n_sents

    # Compute p75 dependency distance on valid aligned unique words
    dep_eligible = valid_mask & spacy_align_ok_arr & np.isfinite(spacy_dep_len_arr)
    is_high_dep_len_arr = np.zeros(n_rows, dtype=bool)
    if dep_eligible.any():
        p75 = float(np.percentile(spacy_dep_len_arr[dep_eligible].astype(np.float64), 75.0))
        is_high_dep_len_arr[dep_eligible] = spacy_dep_len_arr[dep_eligible] >= p75

    # Natural Stories gold UD + garden-path / construction alignment
    gold_dep_len_arr = np.full(n_rows, np.nan, dtype=np.float32)
    gold_deprel_arr: list[object] = [pd.NA] * n_rows
    is_garden_path_arr = np.zeros(n_rows, dtype=bool)
    construction_type_arr: list[object] = [pd.NA] * n_rows

    if corpus == "natural_stories":
        word_gold, sent_constructions, word_constructions = _load_natural_stories_gold(
            gold_ns_dir, texts_df
        )
        for pos, (tid_val, wid_val) in enumerate(zip(tids.tolist(), wids.tolist(), strict=True)):
            key = (tid_val, int(wid_val))
            sent_idx: int | None = None
            if key in word_gold:
                gdl, gdeprel, s_idx = word_gold[key]
                gold_dep_len_arr[pos] = np.float32(gdl)
                gold_deprel_arr[pos] = gdeprel
                sent_idx = s_idx
            if key in word_constructions:
                is_gp, ctype = word_constructions[key]
                is_garden_path_arr[pos] = bool(is_gp)
                construction_type_arr[pos] = ctype if ctype is not None else pd.NA
            elif sent_idx is not None and (tid_val, sent_idx) in sent_constructions:
                is_gp, ctype = sent_constructions[(tid_val, sent_idx)]
                is_garden_path_arr[pos] = bool(is_gp)
                construction_type_arr[pos] = ctype if ctype is not None else pd.NA

    out = pd.DataFrame(
        {
            "corpus": pd.Series([corpus] * n_rows, dtype="string"),
            "text_id": tids.astype("string").reset_index(drop=True),
            "word_id": pd.Series(wids.to_numpy(dtype=np.int32), dtype="int32"),
            "word": pd.Series(words_list, dtype="string"),
            "word_clean": word_clean_series.reset_index(drop=True),
            "freq_quartile": freq_quartile.reset_index(drop=True),
            "entropy_bin_olmo2_base": entropy_bin_o2.reset_index(drop=True),
            "entropy_bin_olmo3_base": entropy_bin_o3.reset_index(drop=True),
            "spacy_pos": pd.Series(spacy_pos_arr, dtype="string"),
            "spacy_dep": pd.Series(spacy_dep_arr, dtype="string"),
            "spacy_dep_len": pd.Series(spacy_dep_len_arr, dtype="float32"),
            "spacy_max_dep_len": pd.Series(spacy_max_dep_len_arr, dtype="float32"),
            "spacy_is_head_right": pd.Series(spacy_is_head_right_arr, dtype="bool"),
            "spacy_sent_id": pd.Series(spacy_sent_id_arr, dtype="int32"),
            "spacy_word_in_sent": pd.Series(spacy_word_in_sent_arr, dtype="int32"),
            "spacy_align_ok": pd.Series(spacy_align_ok_arr, dtype="bool"),
            "is_high_dep_len": pd.Series(is_high_dep_len_arr, dtype="bool"),
            "gold_dep_len": pd.Series(gold_dep_len_arr, dtype="float32"),
            "gold_deprel": pd.Series(gold_deprel_arr, dtype="string"),
            "is_garden_path": pd.Series(is_garden_path_arr, dtype="bool"),
            "construction_type": pd.Series(construction_type_arr, dtype="string"),
        }
    )
    return out.loc[:, list(LINGUISTICS_COLUMNS)]


def _write_text_atomic(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(path.name + ".tmp")
    tmp_path.unlink(missing_ok=True)
    try:
        tmp_path.write_text(text, encoding="utf-8")
        os.replace(tmp_path, path)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise


def build_linguistics_summary(
    ling_dfs: Mapping[CorpusName, pd.DataFrame],
    out_path: Path,
) -> pd.DataFrame:
    """Summarize linguistic annotation coverage, dependency thresholds, and gold correlations."""
    rows: list[dict[str, object]] = []
    for corpus, df in ling_dfs.items():
        n_words = int(len(df))
        valid_mask = (
            df["freq_quartile"].notna().to_numpy(dtype=bool) if n_words else np.zeros(0, dtype=bool)
        )
        n_valid_alpha = int(valid_mask.sum())

        align_ok_arr = (
            df["spacy_align_ok"].fillna(False).to_numpy(dtype=bool)
            if n_words
            else np.zeros(0, dtype=bool)
        )
        if n_valid_alpha > 0:
            align_ok_rate = float(align_ok_arr[valid_mask].mean())
        elif n_words > 0:
            align_ok_rate = float(align_ok_arr.mean())
        else:
            align_ok_rate = float("nan")

        spacy_dl = pd.to_numeric(df["spacy_dep_len"], errors="coerce").to_numpy(dtype=np.float64)
        gold_dl = pd.to_numeric(df["gold_dep_len"], errors="coerce").to_numpy(dtype=np.float64)

        dep_valid = valid_mask & np.isfinite(spacy_dl)
        p75_dep_len = (
            float(np.percentile(spacy_dl[dep_valid], 75.0)) if dep_valid.any() else float("nan")
        )

        corr_mask = np.isfinite(spacy_dl) & np.isfinite(gold_dl)
        spearman_val = float("nan")
        pearson_val = float("nan")
        if int(corr_mask.sum()) >= 2:
            x = spacy_dl[corr_mask]
            y = gold_dl[corr_mask]
            if np.std(x) > 0.0 and np.std(y) > 0.0:
                spearman_val = float(spearmanr(x, y).statistic)
                pearson_val = float(pearsonr(x, y).statistic)

        n_garden_path = int(df["is_garden_path"].fillna(False).astype(bool).sum()) if n_words else 0
        rows.append(
            {
                "corpus": corpus,
                "n_words": n_words,
                "n_valid_alpha": n_valid_alpha,
                "align_ok_rate": align_ok_rate,
                "spacy_vs_gold_spearman": spearman_val,
                "spacy_vs_gold_pearson": pearson_val,
                "p75_dep_len": p75_dep_len,
                "n_garden_path": n_garden_path,
            }
        )

    summary_df = pd.DataFrame(rows, columns=list(LINGUISTICS_SUMMARY_COLUMNS))
    _write_text_atomic(out_path, summary_df.to_csv(index=False))
    return summary_df
