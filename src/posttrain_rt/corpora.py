"""Corpus downloaders, unified RT/text schema normalization, and validation subset builder."""

from __future__ import annotations

import csv
import json
import logging
import os
import random
import re
import unicodedata
import zipfile
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import asdict
from datetime import UTC, datetime
from functools import lru_cache
from hashlib import sha256
from pathlib import Path
from typing import Literal

import numpy as np
import openpyxl
import pandas as pd
import rdata
import requests
from wordfreq import zipf_frequency

from posttrain_rt.config import (
    OPEN_CORPORA,
    REPLICATION_CORPORA,
    CleaningConfig,
    CorpusName,
    relpath_clean,
)

logger = logging.getLogger(__name__)

_OSF_PROVO_URL = "https://api.osf.io/v2/nodes/sjefs/files/osfstorage/"
_OSF_MECO_URL = "https://api.osf.io/v2/nodes/3527a/files/osfstorage/"
_OSF_ONESTOP_URL = "https://api.osf.io/v2/nodes/zn9sq/files/osfstorage/"
_ONESTOP_IA_ZIP = "ia_Paragraph_ordinary.csv.zip"
_GECO_BASE_URL = "https://expsy.ugent.be/downloads/geco/"
_NATURAL_STORIES_BASE_URL = (
    "https://raw.githubusercontent.com/languageMIT/naturalstories/master/naturalstories_RTS/"
)
_REQUEST_TIMEOUT: tuple[int, int] = (15, 120)
_DEFAULT_CLEANING_CFG = CleaningConfig()

RT_COLUMNS: tuple[str, ...] = (
    "corpus",
    "modality",
    "subject_id",
    "text_id",
    "word_id",
    "word",
    "word_clean",
    "RT",
    "rt_first_pass",
    "rt_go_past",
    "rt_total",
    "skipped",
    "word_len",
    "log_freq",
    "is_oov_freq",
    "position_in_text",
    "position_in_line",
    "is_line_initial",
    "is_line_final",
    "is_passage_initial_2",
    "has_non_alpha",
    "has_attached_punct",
)

TEXTS_COLUMNS: tuple[str, ...] = (
    "corpus",
    "text_id",
    "word_id",
    "word",
    "word_clean",
    "char_start",
    "char_end",
    "core_start",
    "core_end",
)

PASSAGES_COLUMNS: tuple[str, ...] = (
    "corpus",
    "text_id",
    "text_full",
)


def _is_unicode_punct(ch: str) -> bool:
    return unicodedata.category(ch).startswith("P")


def _is_standalone_punct(word: str) -> bool:
    return bool(word) and all(_is_unicode_punct(ch) for ch in word)


def strip_edge_punct(word: str) -> tuple[str, int, int]:
    """Strip leading/trailing Unicode ``P*`` characters while keeping internal marks.

    Returns ``(word_clean_lower, rel_core_start, rel_core_end)`` where slice
    ``word[rel_core_start:rel_core_end]`` spans the non-punctuation core.
    """
    start = 0
    end = len(word)
    while start < end and _is_unicode_punct(word[start]):
        start += 1
    while end > start and _is_unicode_punct(word[end - 1]):
        end -= 1
    if start == end:
        return ("", 0, 0)
    return (word[start:end].lower(), start, end)


def reconstruct_passage_offsets(
    words: Sequence[str],
) -> tuple[str, list[tuple[int, int, int, int]]]:
    """Join words into ``text_full`` and compute exact full/core character offsets.

    Standalone Unicode ``P*`` rows receive no artificial leading space; all other
    non-initial tokens are separated by a single ASCII space. Enforces
    ``text_full[char_start:char_end] == word`` for every word.
    """
    parts: list[str] = []
    offsets: list[tuple[int, int, int, int]] = []
    cursor = 0

    for idx, word in enumerate(words):
        if idx > 0 and not _is_standalone_punct(word):
            parts.append(" ")
            cursor += 1
        char_start = cursor
        parts.append(word)
        cursor += len(word)
        char_end = cursor
        _, rel_cs, rel_ce = strip_edge_punct(word)
        offsets.append((char_start, char_end, char_start + rel_cs, char_start + rel_ce))

    text_full = "".join(parts)
    for word, (cs, ce, _, _) in zip(words, offsets, strict=True):
        if text_full[cs:ce] != word:
            raise ValueError(
                f"Offset alignment invariant failed: {text_full[cs:ce]!r} != {word!r}"
            )
    return text_full, offsets


@lru_cache(maxsize=200_000)
def _word_features(word: str) -> tuple[str, int, float, bool, bool, bool]:
    word_clean, _, _ = strip_edge_punct(word)
    word_len = len(word_clean)
    log_freq = float(zipf_frequency(word_clean, "en")) if word_clean else 0.0
    is_oov_freq = log_freq == 0.0
    has_non_alpha = (
        (not word_clean)
        or (not any(ch.isalpha() for ch in word_clean))
        or any(not (ch.isalpha() or ch in {"'", "’", "-"}) for ch in word_clean)
    )
    has_attached_punct = (word.lower() != word_clean) or any(
        _is_unicode_punct(ch) and ch not in {"'", "’", "-"} for ch in word
    )
    return (
        word_clean,
        word_len,
        log_freq,
        is_oov_freq,
        has_non_alpha,
        has_attached_punct,
    )


def _clean_id_series(series: pd.Series) -> pd.Series:
    def _fmt(val: object) -> str:
        if val is None or bool(pd.isna(val)):
            return ""
        if isinstance(val, (int, np.integer)):
            return str(int(val))
        if isinstance(val, (float, np.floating)):
            fval = float(val)
            return str(int(fval)) if fval.is_integer() else str(fval)
        text = str(val).strip()
        if text.endswith(".0") and text[:-2].lstrip("-").isdigit():
            return text[:-2]
        return text

    return pd.Series([_fmt(v) for v in series.tolist()], index=series.index, dtype="string")


def _parse_bool_series(series: pd.Series) -> pd.Series:
    def _to_bool(val: object) -> bool:
        if val is None or bool(pd.isna(val)):
            return False
        if isinstance(val, (bool, np.bool_)):
            return bool(val)
        if isinstance(val, (int, float, np.integer, np.floating)):
            return float(val) != 0.0
        text = str(val).strip().lower()
        return text in {"1", "true", "t", "yes", "y"}

    return pd.Series([_to_bool(v) for v in series.tolist()], index=series.index, dtype="bool")


def _sort_key_text_id(tid: str) -> tuple[int, int | str]:
    return (0, int(tid)) if tid.lstrip("-").isdigit() else (1, tid)


def _enforce_rt_dtypes(df: pd.DataFrame) -> pd.DataFrame:
    out = df.loc[:, list(RT_COLUMNS)].copy()
    for col in ("corpus", "modality", "subject_id", "text_id", "word", "word_clean"):
        out[col] = out[col].astype("string")
    for col in ("word_id", "position_in_text"):
        out[col] = out[col].astype("int32")
    for col in ("word_len", "position_in_line"):
        out[col] = out[col].astype("int16")
    for col in ("RT", "rt_first_pass", "rt_go_past", "rt_total", "log_freq"):
        out[col] = out[col].astype("float32")
    for col in (
        "skipped",
        "is_oov_freq",
        "is_line_initial",
        "is_line_final",
        "is_passage_initial_2",
        "has_non_alpha",
        "has_attached_punct",
    ):
        out[col] = out[col].astype("bool")
    return out


def _enforce_texts_dtypes(df: pd.DataFrame) -> pd.DataFrame:
    out = df.loc[:, list(TEXTS_COLUMNS)].copy()
    for col in ("corpus", "text_id", "word", "word_clean"):
        out[col] = out[col].astype("string")
    for col in ("word_id", "char_start", "char_end", "core_start", "core_end"):
        out[col] = out[col].astype("int32")
    return out


def _enforce_passages_dtypes(df: pd.DataFrame) -> pd.DataFrame:
    out = df.loc[:, list(PASSAGES_COLUMNS)].copy()
    for col in PASSAGES_COLUMNS:
        out[col] = out[col].astype("string")
    return out


def _select_primary_rt(
    rt_first_pass: pd.Series,
    rt_go_past: pd.Series,
    rt_total: pd.Series,
    modality_series: pd.Series,
    primary_metric: str,
) -> pd.Series:
    metric_map = {
        "first_pass": rt_first_pass,
        "go_past": rt_go_past,
        "total": rt_total,
    }
    if primary_metric not in metric_map:
        raise ValueError(f"Unsupported primary_rt_metric: {primary_metric!r}")
    chosen = metric_map[primary_metric].astype("float32").copy()
    spr_mask = (modality_series == "spr").to_numpy(dtype=bool)
    if spr_mask.any():
        chosen.iloc[spr_mask] = rt_total.astype("float32").iloc[spr_mask]
    return chosen.astype("float32")


def _finalize_corpus_tables_with_texts(
    raw_rt: pd.DataFrame,
    corpus: CorpusName,
    modality: Literal["eye_tracking", "spr"],
    cfg: CleaningConfig = _DEFAULT_CLEANING_CFG,
    canonical_texts: pd.DataFrame | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    if raw_rt.empty:
        raise ValueError(f"Corpus {corpus!r} produced zero reading-time rows.")

    df = raw_rt.copy().reset_index(drop=True)
    df["subject_id"] = _clean_id_series(df["subject_id"])
    df["text_id"] = _clean_id_series(df["text_id"])
    df["word"] = df["word"].astype(str).str.strip()
    df["word_id"] = pd.to_numeric(df["word_id"], errors="raise").astype("int32")

    # Ensure word_id is 0-based contiguous per text_id
    if canonical_texts is not None:
        base_texts = canonical_texts.copy()
        base_texts["text_id"] = _clean_id_series(base_texts["text_id"])
        base_texts["word"] = base_texts["word"].astype(str).str.strip()
        base_texts["word_id"] = pd.to_numeric(base_texts["word_id"], errors="raise").astype("int32")
    else:
        base_texts = (
            df.loc[:, ["text_id", "word_id", "word"]]
            .drop_duplicates(subset=["text_id", "word_id"])
            .copy()
        )

    ordered_tids = sorted(base_texts["text_id"].unique().tolist(), key=_sort_key_text_id)
    id_remap_rows: list[tuple[str, int, int]] = []
    text_rows: list[dict[str, object]] = []
    passage_rows: list[dict[str, object]] = []

    for tid in ordered_tids:
        sub_t = base_texts[base_texts["text_id"] == tid].sort_values("word_id")
        raw_wids = sub_t["word_id"].tolist()
        words = sub_t["word"].tolist()
        needs_remap = raw_wids != list(range(len(raw_wids)))
        if needs_remap:
            for new_wid, old_wid in enumerate(raw_wids):
                id_remap_rows.append((tid, int(old_wid), new_wid))
        text_full, offsets = reconstruct_passage_offsets(words)
        passage_rows.append({"corpus": corpus, "text_id": tid, "text_full": text_full})
        for new_wid, (w, (cs, ce, core_s, core_e)) in enumerate(zip(words, offsets, strict=True)):
            w_clean, *_ = _word_features(w)
            text_rows.append(
                {
                    "corpus": corpus,
                    "text_id": tid,
                    "word_id": new_wid,
                    "word": w,
                    "word_clean": w_clean,
                    "char_start": cs,
                    "char_end": ce,
                    "core_start": core_s,
                    "core_end": core_e,
                }
            )

    if id_remap_rows:
        remap_df = pd.DataFrame(id_remap_rows, columns=["text_id", "old_wid", "new_wid"])
        df = df.merge(
            remap_df,
            left_on=["text_id", "word_id"],
            right_on=["text_id", "old_wid"],
            how="left",
        )
        df["word_id"] = df["new_wid"].fillna(df["word_id"]).astype("int32")
        df = df.drop(columns=["old_wid", "new_wid"])

    n_rows = len(df)
    nan_f32 = pd.Series(np.full(n_rows, np.nan, dtype=np.float32), index=df.index)

    rt_first_pass = (
        pd.to_numeric(df["rt_first_pass"], errors="coerce").astype("float32")
        if "rt_first_pass" in df.columns
        else nan_f32.copy()
    )
    rt_go_past = (
        pd.to_numeric(df["rt_go_past"], errors="coerce").astype("float32")
        if "rt_go_past" in df.columns
        else nan_f32.copy()
    )
    if "rt_total" in df.columns:
        rt_total = pd.to_numeric(df["rt_total"], errors="coerce").astype("float32")
    elif "RT" in df.columns and modality == "spr":
        rt_total = pd.to_numeric(df["RT"], errors="coerce").astype("float32")
    else:
        rt_total = nan_f32.copy()

    raw_skipped = (
        _parse_bool_series(df["skipped"])
        if "skipped" in df.columns
        else pd.Series(np.zeros(n_rows, dtype=bool), index=df.index, dtype="bool")
    )

    if modality == "spr":
        rt_first_pass = nan_f32.copy()
        rt_go_past = nan_f32.copy()
        skipped = raw_skipped
    else:
        skipped = (raw_skipped | rt_first_pass.isna() | (rt_first_pass <= 0.0)).astype("bool")

    skip_arr = skipped.to_numpy(dtype=bool)
    if skip_arr.any():
        rt_first_pass = rt_first_pass.mask(skip_arr, np.nan).astype("float32")
        rt_go_past = rt_go_past.mask(skip_arr, np.nan).astype("float32")
        rt_total = rt_total.mask(skip_arr, np.nan).astype("float32")

    modality_series = pd.Series([modality] * n_rows, index=df.index, dtype="string")
    rt_primary = _select_primary_rt(
        rt_first_pass, rt_go_past, rt_total, modality_series, cfg.primary_rt_metric
    )
    if skip_arr.any():
        rt_primary = rt_primary.mask(skip_arr, np.nan).astype("float32")

    feat_tuples = [_word_features(w) for w in df["word"].tolist()]
    word_clean_vals = [f[0] for f in feat_tuples]
    word_len_vals = [f[1] for f in feat_tuples]
    log_freq_vals = [f[2] for f in feat_tuples]
    is_oov_vals = [f[3] for f in feat_tuples]
    has_non_alpha_vals = [f[4] for f in feat_tuples]
    has_attached_punct_vals = [f[5] for f in feat_tuples]

    if "position_in_line" in df.columns:
        pos_line = (
            pd.to_numeric(df["position_in_line"], errors="coerce")
            .fillna(-1)
            .astype("int16")
        )
    else:
        pos_line = pd.Series(np.full(n_rows, -1, dtype=np.int16), index=df.index)

    if "is_line_initial" in df.columns:
        is_line_initial = _parse_bool_series(df["is_line_initial"])
    elif "position_in_line" in df.columns:
        is_line_initial = (pos_line == 0).astype("bool")
    else:
        is_line_initial = pd.Series(np.zeros(n_rows, dtype=bool), index=df.index, dtype="bool")

    if "is_line_final" in df.columns:
        is_line_final = _parse_bool_series(df["is_line_final"])
    else:
        is_line_final = pd.Series(np.zeros(n_rows, dtype=bool), index=df.index, dtype="bool")

    pos_text = df["word_id"].astype("int32")

    rt_df = pd.DataFrame(
        {
            "corpus": pd.Series([corpus] * n_rows, index=df.index, dtype="string"),
            "modality": modality_series,
            "subject_id": df["subject_id"],
            "text_id": df["text_id"],
            "word_id": df["word_id"],
            "word": df["word"].astype("string"),
            "word_clean": pd.Series(word_clean_vals, index=df.index, dtype="string"),
            "RT": rt_primary,
            "rt_first_pass": rt_first_pass,
            "rt_go_past": rt_go_past,
            "rt_total": rt_total,
            "skipped": skipped,
            "word_len": pd.Series(word_len_vals, index=df.index, dtype="int16"),
            "log_freq": pd.Series(log_freq_vals, index=df.index, dtype="float32"),
            "is_oov_freq": pd.Series(is_oov_vals, index=df.index, dtype="bool"),
            "position_in_text": pos_text,
            "position_in_line": pos_line,
            "is_line_initial": is_line_initial,
            "is_line_final": is_line_final,
            "is_passage_initial_2": (pos_text < 2).astype("bool"),
            "has_non_alpha": pd.Series(has_non_alpha_vals, index=df.index, dtype="bool"),
            "has_attached_punct": pd.Series(
                has_attached_punct_vals, index=df.index, dtype="bool"
            ),
        }
    )

    texts_df = _enforce_texts_dtypes(pd.DataFrame(text_rows))
    passages_df = _enforce_passages_dtypes(pd.DataFrame(passage_rows))
    return _enforce_rt_dtypes(rt_df), texts_df, passages_df


def finalize_corpus_tables(
    raw_rt: pd.DataFrame,
    corpus: CorpusName,
    modality: Literal["eye_tracking", "spr"],
    cfg: CleaningConfig = _DEFAULT_CLEANING_CFG,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Compute lexical features, canonicalize skipped RTs to NaN, and return unified tables."""
    return _finalize_corpus_tables_with_texts(raw_rt, corpus, modality, cfg=cfg)


def apply_cleaning_filters(df: pd.DataFrame, cfg: CleaningConfig) -> pd.DataFrame:
    """Populate ``RT`` from ``cfg.primary_rt_metric`` and filter by cleaning flags and RT bounds."""
    out = df.copy()
    modality_series = (
        out["modality"].astype("string")
        if "modality" in out.columns
        else pd.Series(["eye_tracking"] * len(out), index=out.index, dtype="string")
    )
    out["RT"] = _select_primary_rt(
        out["rt_first_pass"],
        out["rt_go_past"],
        out["rt_total"],
        modality_series,
        cfg.primary_rt_metric,
    )
    if "skipped" in out.columns:
        skip_arr = out["skipped"].to_numpy(dtype=bool)
        if skip_arr.any():
            out["RT"] = out["RT"].mask(skip_arr, np.nan).astype("float32")

    keep = np.ones(len(out), dtype=bool)
    if cfg.exclude_skipped and "skipped" in out.columns:
        keep &= ~out["skipped"].to_numpy(dtype=bool)
    if cfg.exclude_line_initial and "is_line_initial" in out.columns:
        keep &= ~out["is_line_initial"].to_numpy(dtype=bool)
    if cfg.exclude_line_final and "is_line_final" in out.columns:
        keep &= ~out["is_line_final"].to_numpy(dtype=bool)
    if cfg.exclude_passage_initial_2 and "is_passage_initial_2" in out.columns:
        keep &= ~out["is_passage_initial_2"].to_numpy(dtype=bool)
    if cfg.exclude_non_alpha and "has_non_alpha" in out.columns:
        keep &= ~out["has_non_alpha"].to_numpy(dtype=bool)

    rt_vals = out["RT"].to_numpy(dtype=np.float32)
    keep &= (~np.isnan(rt_vals)) & (rt_vals >= cfg.min_rt_ms) & (rt_vals <= cfg.max_rt_ms)
    return out.loc[keep].reset_index(drop=True)


def _download_file_atomic(url: str, dest: Path, force: bool = False) -> Path:
    if dest.exists() and dest.stat().st_size > 0 and not force:
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    part_path = dest.with_name(dest.name + ".part")
    part_path.unlink(missing_ok=True)
    try:
        total_bytes = 0
        with requests.get(url, stream=True, timeout=_REQUEST_TIMEOUT) as resp:
            resp.raise_for_status()
            with part_path.open("wb") as fh:
                for chunk in resp.iter_content(chunk_size=65536):
                    if chunk:
                        fh.write(chunk)
                        total_bytes += len(chunk)
        if total_bytes == 0:
            raise OSError(f"Downloaded empty payload from {url}")
        os.replace(part_path, dest)
        return dest
    except BaseException:
        part_path.unlink(missing_ok=True)
        raise


def _iter_osf_files(api_url: str, prefix: str = "") -> Iterator[tuple[str, str, str]]:
    next_url: str | None = api_url
    while next_url:
        with requests.get(next_url, timeout=_REQUEST_TIMEOUT) as resp:
            resp.raise_for_status()
            payload = resp.json()
        for item in payload.get("data", []):
            attrs = item.get("attributes", {})
            name = str(attrs.get("name", ""))
            kind = str(attrs.get("kind", ""))
            rel_path = f"{prefix}/{name}" if prefix else name
            if kind == "file":
                dl = item.get("links", {}).get("download")
                if dl:
                    yield (rel_path, name, str(dl))
            elif kind == "folder":
                related = (
                    item.get("relationships", {})
                    .get("files", {})
                    .get("links", {})
                    .get("related", {})
                    .get("href")
                )
                if related:
                    yield from _iter_osf_files(str(related), rel_path)
        next_link = payload.get("links", {}).get("next")
        next_url = str(next_link) if next_link else None


def _version_sort_key(path_str: str) -> tuple[int, ...]:
    return tuple(int(m) for m in re.findall(r"\d+", path_str))


def _select_meco_file(files: Sequence[tuple[str, str, str]]) -> tuple[str, str]:
    exact = [f for f in files if f[1].lower() == "joint_data_trimmed.rda"]
    if exact:
        exact.sort(key=lambda f: _version_sort_key(f[0]), reverse=True)
        return exact[0][1], exact[0][2]

    l1_trimmed = [
        f
        for f in files
        if f[1].lower().endswith(".rda")
        and "joint" in f[1].lower()
        and "trimmed" in f[1].lower()
        and not any(bad in f[1].lower() for bad in ("readrate", "sac", "fix", "sent", "passage"))
    ]
    if l1_trimmed:
        l1_trimmed.sort(
            key=lambda f: (
                1 if "l1" in f[1].lower() else 0,
                1 if "wave 1" in f[0].lower() else 0,
                _version_sort_key(f[0]),
            ),
            reverse=True,
        )
        return l1_trimmed[0][1], l1_trimmed[0][2]

    raise FileNotFoundError("Could not locate joint_data_trimmed.rda or L1 trimmed .rda on OSF")


def download_corpus(corpus: CorpusName, raw_dir: Path, force: bool = False) -> Path:
    """Download raw files for an open corpus into ``raw_dir`` atomically via ``.part`` files."""
    if corpus == "dundee":
        raise NotImplementedError(
            "Dundee corpus requires manual/licensed placement in data/raw/dundee/; "
            "automatic download is not supported."
        )

    raw_dir.mkdir(parents=True, exist_ok=True)

    if corpus == "provo":
        target = raw_dir / "Provo_Corpus-Eyetracking_Data.csv"
        if target.exists() and target.stat().st_size > 0 and not force:
            return raw_dir
        files = list(_iter_osf_files(_OSF_PROVO_URL))
        matches = [f for f in files if f[1] == "Provo_Corpus-Eyetracking_Data.csv"]
        if not matches:
            raise FileNotFoundError("Provo_Corpus-Eyetracking_Data.csv not found on OSF sjefs")
        _download_file_atomic(matches[0][2], target, force=force)
        return raw_dir

    if corpus == "geco":
        for fname in ("MonolingualReadingData.xlsx", "EnglishMaterial.xlsx"):
            dest = raw_dir / fname
            if dest.exists() and dest.stat().st_size > 0 and not force:
                continue
            try:
                _download_file_atomic(f"{_GECO_BASE_URL}files/{fname}", dest, force=force)
            except requests.HTTPError as exc:
                if exc.response is not None and exc.response.status_code == 404:
                    _download_file_atomic(f"{_GECO_BASE_URL}{fname}", dest, force=force)
                else:
                    raise
        return raw_dir

    if corpus == "meco_en":
        cached = [p for p in raw_dir.glob("*.rda") if p.stat().st_size > 0]
        if cached and not force:
            return raw_dir
        files = list(_iter_osf_files(_OSF_MECO_URL))
        fname, dl_url = _select_meco_file(files)
        _download_file_atomic(dl_url, raw_dir / fname, force=force)
        return raw_dir

    if corpus == "natural_stories":
        for fname in ("processed_RTs.tsv", "all_stories.tok"):
            _download_file_atomic(
                f"{_NATURAL_STORIES_BASE_URL}{fname}", raw_dir / fname, force=force
            )
        return raw_dir

    raise ValueError(f"Unsupported corpus: {corpus!r}")


def _find_col(
    columns: Sequence[object], candidates: Sequence[str], required: bool = True
) -> str | None:
    col_strs = [str(c) for c in columns]
    exact_map = {c: c for c in col_strs}
    lower_map = {c.lower().strip(): c for c in col_strs}
    norm_map = {re.sub(r"[^a-z0-9]", "", c.lower()): c for c in col_strs}

    for cand in candidates:
        if cand in exact_map:
            return exact_map[cand]
    for cand in candidates:
        low = cand.lower().strip()
        if low in lower_map:
            return lower_map[low]
    for cand in candidates:
        norm = re.sub(r"[^a-z0-9]", "", cand.lower())
        if norm in norm_map:
            return norm_map[norm]

    if required:
        raise KeyError(f"Missing required column; tried {list(candidates)}, found {col_strs}")
    return None


def _compute_line_flags(
    df: pd.DataFrame,
    group_cols: list[str],
    line_col: str,
) -> tuple[pd.Series, pd.Series, pd.Series]:
    line_num = pd.to_numeric(df[line_col], errors="coerce")
    n_rows = len(df)
    pos_arr = np.full(n_rows, -1, dtype=np.int16)
    init_arr = np.zeros(n_rows, dtype=bool)
    final_arr = np.zeros(n_rows, dtype=bool)

    valid_mask = line_num.notna().to_numpy(dtype=bool)
    if not valid_mask.any():
        return (
            pd.Series(pos_arr, index=df.index, dtype="int16"),
            pd.Series(init_arr, index=df.index, dtype="bool"),
            pd.Series(final_arr, index=df.index, dtype="bool"),
        )

    work = df.loc[valid_mask, [*group_cols, "word_id"]].copy()
    work["_line"] = line_num.loc[valid_mask].to_numpy()
    work["_orig_idx"] = np.flatnonzero(valid_mask)
    work = work.sort_values([*group_cols, "_line", "word_id"], kind="mergesort")

    grp_keys = [*group_cols, "_line"]
    pos_in_line = work.groupby(grp_keys, sort=False).cumcount()
    grp_size = work.groupby(grp_keys, sort=False)["_orig_idx"].transform("size")

    orig_idx = work["_orig_idx"].to_numpy()
    pos_vals = pos_in_line.to_numpy(dtype=np.int16)
    pos_arr[orig_idx] = pos_vals
    init_arr[orig_idx] = pos_vals == 0
    final_arr[orig_idx] = pos_vals == (grp_size.to_numpy() - 1)

    return (
        pd.Series(pos_arr, index=df.index, dtype="int16"),
        pd.Series(init_arr, index=df.index, dtype="bool"),
        pd.Series(final_arr, index=df.index, dtype="bool"),
    )


def _normalize_word_ids(
    df: pd.DataFrame,
    text_col: str,
    sort_cols: Sequence[str],
) -> pd.DataFrame:
    unique_tokens = df.loc[:, [text_col, *sort_cols]].drop_duplicates(
        subset=[text_col, *sort_cols]
    )
    unique_tokens = unique_tokens.sort_values([text_col, *sort_cols], kind="mergesort").copy()
    unique_tokens["word_id"] = (
        unique_tokens.groupby(text_col, sort=False).cumcount().astype("int32")
    )
    return df.merge(unique_tokens, on=[text_col, *sort_cols], how="left")


def _build_eye_tracking_staged(
    work: pd.DataFrame,
    fp_series: pd.Series,
    gp_series: pd.Series | None,
    tot_series: pd.Series | None,
    skip_series: pd.Series | None,
) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "subject_id": work["_subj"],
            "text_id": work["_text"],
            "word_id": work["word_id"],
            "word": work["_word"],
            "rt_first_pass": pd.to_numeric(fp_series, errors="coerce"),
            "rt_go_past": (
                pd.to_numeric(gp_series, errors="coerce") if gp_series is not None else np.nan
            ),
            "rt_total": (
                pd.to_numeric(tot_series, errors="coerce") if tot_series is not None else np.nan
            ),
            "skipped": _parse_bool_series(skip_series) if skip_series is not None else False,
        }
    )


def load_provo(
    raw_dir: Path, cfg: CleaningConfig = _DEFAULT_CLEANING_CFG
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Load Provo eye-tracking CSV into the unified ``(rt_df, texts_df, passages_df)`` schema."""
    csv_path = raw_dir / "Provo_Corpus-Eyetracking_Data.csv"
    if not csv_path.exists():
        csvs = sorted(raw_dir.glob("*.csv"))
        if not csvs:
            raise FileNotFoundError(f"No Provo CSV file found in {raw_dir}")
        csv_path = csvs[0]

    raw = pd.read_csv(csv_path, keep_default_na=False, low_memory=False)
    subj_col = _find_col(raw.columns, ["Participant_ID", "subject_id", "participant_id"])
    text_col = _find_col(raw.columns, ["Text_ID", "text_id"])
    wnum_col = _find_col(raw.columns, ["IA_ID", "Word_Number", "word_number", "word_id"])
    word_col = _find_col(raw.columns, ["Word", "word"], required=False)
    ia_label_col = _find_col(raw.columns, ["IA_LABEL", "ia_label"], required=False)
    if word_col is None and ia_label_col is None:
        raise KeyError("Provo CSV missing required word column ('Word' or 'IA_LABEL').")
    fp_col = _find_col(
        raw.columns,
        ["IA_FIRST_RUN_DWELL_TIME", "IA_GAZE_DURATION", "first_pass", "rt_first_pass"],
    )
    gp_col = _find_col(
        raw.columns,
        ["IA_REGRESSION_PATH_DURATION", "go_past", "rt_go_past"],
        required=False,
    )
    tot_col = _find_col(
        raw.columns,
        ["IA_DWELL_TIME", "total_reading_time", "rt_total"],
        required=False,
    )
    skip_col = _find_col(raw.columns, ["IA_SKIP", "skipped", "skip"], required=False)
    line_col = _find_col(
        raw.columns,
        ["Word_Line_Number", "Line_Number", "line", "IA_TOP"],
        required=False,
    )

    assert subj_col and text_col and wnum_col and fp_col
    work = raw.copy()
    work["_subj"] = _clean_id_series(work[subj_col])
    work["_text"] = _clean_id_series(work[text_col])
    if word_col is not None and ia_label_col is not None:
        resolved_words: list[str] = []
        for raw_w, raw_lbl in zip(
            work[word_col].tolist(), work[ia_label_col].tolist(), strict=True
        ):
            w_str = "" if pd.isna(raw_w) else str(raw_w).strip()
            lbl_str = "" if pd.isna(raw_lbl) else str(raw_lbl).strip()
            if w_str in ("", "NA", "NaN", "nan"):
                resolved_words.append(lbl_str)
            elif (
                lbl_str
                and w_str.upper() in ("TRUE", "FALSE")
                and lbl_str.lower() == w_str.lower()
            ):
                resolved_words.append(lbl_str)
            elif (
                lbl_str
                and lbl_str.startswith(w_str)
                and len(lbl_str) > len(w_str)
                and all(unicodedata.category(ch).startswith("P") for ch in lbl_str[len(w_str) :])
            ):
                resolved_words.append(lbl_str)
            else:
                resolved_words.append(w_str)
        work["_word"] = pd.Series(resolved_words, index=work.index, dtype="object")
    else:
        src_word_col = word_col if word_col is not None else ia_label_col
        assert src_word_col is not None
        work = work[work[src_word_col].notna()].copy()
        work["_word"] = work[src_word_col].astype(str).str.strip()
        work = work[~work["_word"].isin({"NA", "NaN", "nan"})].copy()
    work["_wnum"] = pd.to_numeric(work[wnum_col], errors="coerce")
    work = work[(work["_word"] != "") & work["_wnum"].notna()].copy()
    work = _normalize_word_ids(work, "_text", ["_wnum"])

    staged = _build_eye_tracking_staged(
        work,
        fp_series=work[fp_col],
        gp_series=work[gp_col] if gp_col else None,
        tot_series=work[tot_col] if tot_col else None,
        skip_series=work[skip_col] if skip_col else None,
    )

    if line_col is not None:
        work["_line_raw"] = work[line_col]
        pos_l, init_l, final_l = _compute_line_flags(
            work.assign(subject_id=work["_subj"], text_id=work["_text"]),
            ["subject_id", "text_id"],
            "_line_raw",
        )
        staged["position_in_line"] = pos_l
        staged["is_line_initial"] = init_l
        staged["is_line_final"] = final_l

    return finalize_corpus_tables(staged, "provo", "eye_tracking", cfg=cfg)


def _read_xlsx_selected_columns(
    xlsx_path: Path,
    desired_aliases: Mapping[str, Sequence[str]],
    preferred_sheet: str | None = None,
    required_match_keys: Sequence[str] = (),
) -> pd.DataFrame:
    wb = openpyxl.load_workbook(xlsx_path, read_only=True, data_only=True)
    try:
        if not wb.sheetnames:
            raise ValueError(f"Workbook {xlsx_path} has no readable worksheet.")

        candidate_names: list[str]
        preferred_matched = False
        if preferred_sheet is not None:
            target = preferred_sheet.strip().lower()
            matched_pref = [n for n in wb.sheetnames if n.strip().lower() == target]
            if matched_pref:
                candidate_names = [matched_pref[0]]
                preferred_matched = True
            else:
                candidate_names = list(wb.sheetnames)
        else:
            candidate_names = list(wb.sheetnames)

        sheet_infos: list[tuple[str, dict[str, int]]] = []
        for name in candidate_names:
            sheet = wb[name]
            header_raw = next(sheet.iter_rows(values_only=True), None)
            if header_raw is None:
                continue
            headers = [
                str(h).strip() if h is not None else f"col_{i}"
                for i, h in enumerate(header_raw)
            ]
            col_indices: dict[str, int] = {}
            for canonical, aliases in desired_aliases.items():
                matched = _find_col(headers, aliases, required=False)
                if matched is not None:
                    col_indices[canonical] = headers.index(matched)
            sheet_infos.append((name, col_indices))

        if not sheet_infos:
            raise ValueError(f"Workbook {xlsx_path} worksheet is empty.")

        if preferred_matched:
            selected_sheets = sheet_infos
        else:
            strict_matches = (
                [
                    (n, ci)
                    for n, ci in sheet_infos
                    if all(req in ci for req in required_match_keys)
                ]
                if required_match_keys
                else []
            )
            if strict_matches:
                selected_sheets = strict_matches
            else:
                any_matches = [(n, ci) for n, ci in sheet_infos if ci]
                if not any_matches:
                    raise ValueError(
                        f"Workbook {xlsx_path} has no worksheet matching expected columns."
                    )
                selected_sheets = any_matches

        all_cols = [
            canonical
            for canonical in desired_aliases
            if any(canonical in ci for _, ci in selected_sheets)
        ]

        frames: list[pd.DataFrame] = []
        for name, col_indices in selected_sheets:
            sheet = wb[name]
            rows_iter = sheet.iter_rows(values_only=True)
            next(rows_iter, None)  # skip header row already inspected above
            selected_items = list(col_indices.items())
            idx_tuple = tuple(idx for _, idx in selected_items)
            records: list[tuple[object, ...]] = []
            for row in rows_iter:
                if row is None or not any(v is not None for v in row):
                    continue
                row_len = len(row)
                records.append(tuple(row[i] if i < row_len else None for i in idx_tuple))
            if records:
                frames.append(
                    pd.DataFrame.from_records(records, columns=[k for k, _ in selected_items])
                )

        if not frames:
            return pd.DataFrame(columns=all_cols)
        df = frames[0] if len(frames) == 1 else pd.concat(frames, ignore_index=True)
        for col in all_cols:
            if col not in df.columns:
                df[col] = np.nan
        return df.loc[:, all_cols]
    finally:
        wb.close()


def _parse_geco_word_id_key(val: object) -> tuple[int, ...]:
    parts = re.findall(r"\d+", str(val))
    return tuple(int(p) for p in parts) if parts else (0,)


def load_geco(
    raw_dir: Path, cfg: CleaningConfig = _DEFAULT_CLEANING_CFG
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Load GECO monolingual eye-tracking Excel workbook into unified schema."""
    reading_path = raw_dir / "MonolingualReadingData.xlsx"
    if not reading_path.exists():
        candidates = sorted(
            p for p in raw_dir.glob("*.xlsx") if "material" not in p.name.lower()
        )
        if not candidates:
            raise FileNotFoundError(f"No MonolingualReadingData.xlsx found in {raw_dir}")
        reading_path = candidates[0]

    df = _read_xlsx_selected_columns(
        reading_path,
        desired_aliases={
            "subject_id": ("PP_NR", "subject_id", "participant_id", "ppnr"),
            "part": ("PART", "part"),
            "trial": ("TRIAL", "trial"),
            "raw_word_id": ("WORD_ID", "word_id", "word_number"),
            "word": ("WORD", "word"),
            "rt_first_pass": (
                "WORD_GAZE_DURATION",
                "gaze_duration",
                "first_pass",
                "rt_first_pass",
            ),
            "rt_go_past": ("WORD_GO_PAST_TIME", "go_past_time", "go_past", "rt_go_past"),
            "rt_total": (
                "WORD_TOTAL_READING_TIME",
                "total_reading_time",
                "rt_total",
            ),
            "skipped": ("WORD_SKIP", "skip", "skipped"),
            "line": (
                "WORD_LINE_NUMBER",
                "WORD_LINE",
                "LINE",
                "line_number",
                "line",
            ),
        },
        required_match_keys=("subject_id", "raw_word_id"),
    )

    for req in ("subject_id", "raw_word_id", "rt_first_pass"):
        if req not in df.columns:
            raise KeyError(f"GECO reading file missing required column mapping for {req!r}")

    material_path = raw_dir / "EnglishMaterial.xlsx"
    if ("word" not in df.columns or "line" not in df.columns) and material_path.exists():
        mat_df = _read_xlsx_selected_columns(
            material_path,
            desired_aliases={
                "raw_word_id": ("WORD_ID", "word_id"),
                "word": ("WORD", "word"),
                "line": ("WORD_LINE_NUMBER", "WORD_LINE", "LINE", "line", "IA_TOP"),
            },
            preferred_sheet="ALL",
            required_match_keys=("raw_word_id",),
        )
        if "raw_word_id" in df.columns and "raw_word_id" in mat_df.columns:
            df = df.copy()
            df["raw_word_id"] = df["raw_word_id"].astype(str).str.strip()
            mat_df = mat_df[mat_df["raw_word_id"].notna()].copy()
            mat_df["raw_word_id"] = mat_df["raw_word_id"].astype(str).str.strip()
            mat_df = mat_df[mat_df["raw_word_id"] != ""].drop_duplicates(subset=["raw_word_id"])
            merge_cols = [
                c for c in ("word", "line") if c in mat_df.columns and c not in df.columns
            ]
            if merge_cols:
                df = df.merge(mat_df[["raw_word_id", *merge_cols]], on="raw_word_id", how="left")

    for req in ("subject_id", "raw_word_id", "rt_first_pass", "word"):
        if req not in df.columns:
            raise KeyError(f"GECO reading file missing required column mapping for {req!r}")

    work = df[df["word"].notna()].copy()
    work["_subj"] = _clean_id_series(work["subject_id"])
    if "part" in work.columns:
        work["_text"] = _clean_id_series(work["part"])
    elif "trial" in work.columns:
        work["_text"] = _clean_id_series(work["trial"])
    else:
        work["_text"] = pd.Series(["1"] * len(work), index=work.index, dtype="string")

    work["_trial_num"] = (
        pd.to_numeric(work["trial"], errors="coerce").fillna(0).astype("int64")
        if "trial" in work.columns
        else np.zeros(len(work), dtype=np.int64)
    )
    work["_wid_str"] = work["raw_word_id"].astype(str).str.strip()
    work["_wid_key"] = [_parse_geco_word_id_key(v) for v in work["_wid_str"].tolist()]
    work["_word"] = work["word"].astype(str).str.strip()
    work = work[work["_word"] != ""].copy()
    work = _normalize_word_ids(work, "_text", ["_trial_num", "_wid_key"])

    staged = _build_eye_tracking_staged(
        work,
        fp_series=work["rt_first_pass"],
        gp_series=work["rt_go_past"] if "rt_go_past" in work.columns else None,
        tot_series=work["rt_total"] if "rt_total" in work.columns else None,
        skip_series=work["skipped"] if "skipped" in work.columns else None,
    )

    if "line" in work.columns:
        pos_l, init_l, final_l = _compute_line_flags(
            work.assign(subject_id=work["_subj"], text_id=work["_text"]),
            ["subject_id", "text_id", "_trial_num"],
            "line",
        )
        staged["position_in_line"] = pos_l
        staged["is_line_initial"] = init_l
        staged["is_line_final"] = final_l

    return finalize_corpus_tables(staged, "geco", "eye_tracking", cfg=cfg)


def load_meco_en(
    raw_dir: Path, cfg: CleaningConfig = _DEFAULT_CLEANING_CFG
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Load MECO-EN from an ``.rda`` file filtered to ``lang == 'en'``."""
    rda_path = raw_dir / "joint_data_trimmed.rda"
    if not rda_path.exists():
        candidates = sorted(raw_dir.glob("*.rda"))
        if not candidates:
            raise FileNotFoundError(f"No MECO .rda file found in {raw_dir}")
        trimmed = [p for p in candidates if "trimmed" in p.name.lower()]
        rda_path = trimmed[0] if trimmed else candidates[0]

    parsed = rdata.read_rda(rda_path)
    raw_df: pd.DataFrame | None = None
    for preferred_key in ("joint.data", "joint_data_trimmed", "joint_data", "joint.l1.data"):
        val = parsed.get(preferred_key)
        if isinstance(val, pd.DataFrame):
            raw_df = val
            break
    if raw_df is None:
        for val in parsed.values():
            if isinstance(val, pd.DataFrame):
                raw_df = val
                break
    if raw_df is None:
        raise ValueError(f"No DataFrame found inside MECO archive {rda_path.name}")

    work = raw_df.copy()
    lang_col = _find_col(work.columns, ["lang", "language"], required=False)
    if lang_col is not None:
        lang_norm = work[lang_col].astype(str).str.strip().str.lower()
        work = work[lang_norm.isin({"en", "eng", "english"})].copy()
        if work.empty:
            raise ValueError(f"No English rows (lang=='en') found in {rda_path.name}")

    subj_col = _find_col(work.columns, ["uniform_id", "subid", "subject_id", "participant_id"])
    text_col = _find_col(work.columns, ["trialid", "trial_id", "text_id", "itemid"])
    wnum_col = _find_col(work.columns, ["ianum", "wordnum", "word_num", "word_id", "ia_id"])
    word_col = _find_col(work.columns, ["ia", "word", "word_text"])
    fp_col = _find_col(
        work.columns,
        ["firstrun.dur", "firstrun_dur", "gaze", "gaze_duration", "first_pass", "rt_first_pass"],
    )
    gp_col = _find_col(
        work.columns,
        ["firstrun.gopast", "gopast", "firstrun_gopast", "go_past", "rt_go_past"],
        required=False,
    )
    tot_col = _find_col(
        work.columns,
        ["dur", "total_dur", "total_reading_time", "rt_total"],
        required=False,
    )
    skip_col = _find_col(
        work.columns,
        ["skip", "skipped", "firstrun.skip", "firstrun_skip"],
        required=False,
    )

    assert subj_col and text_col and wnum_col and word_col and fp_col
    work = work[work[word_col].notna()].copy()
    work["_subj"] = _clean_id_series(work[subj_col])
    work["_text"] = _clean_id_series(work[text_col])
    work["_word"] = work[word_col].astype(str).str.strip()
    work["_wnum"] = pd.to_numeric(work[wnum_col], errors="coerce")
    work = work[(work["_word"] != "") & work["_wnum"].notna()].copy()
    work = _normalize_word_ids(work, "_text", ["_wnum"])

    staged = _build_eye_tracking_staged(
        work,
        fp_series=work[fp_col],
        gp_series=work[gp_col] if gp_col else None,
        tot_series=work[tot_col] if tot_col else None,
        skip_series=work[skip_col] if skip_col else None,
    )
    return finalize_corpus_tables(staged, "meco_en", "eye_tracking", cfg=cfg)


def load_natural_stories(
    raw_dir: Path, cfg: CleaningConfig = _DEFAULT_CLEANING_CFG
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Load Natural Stories self-paced reading TSV (and optional ``all_stories.tok``)."""
    rt_path = raw_dir / "processed_RTs.tsv"
    if not rt_path.exists():
        tsvs = sorted(raw_dir.glob("*.tsv"))
        if not tsvs:
            raise FileNotFoundError(f"No processed_RTs.tsv found in {raw_dir}")
        rt_path = tsvs[0]

    raw = pd.read_csv(
        rt_path,
        sep="\t",
        keep_default_na=False,
        low_memory=False,
        quoting=csv.QUOTE_NONE,
    )
    subj_col = _find_col(raw.columns, ["WorkerId", "worker_id", "subject_id"])
    text_col = _find_col(raw.columns, ["item", "text_id", "story_id"])
    zone_col = _find_col(raw.columns, ["zone", "word_id", "word_num"])
    rt_col = _find_col(raw.columns, ["RT", "rt", "rt_total"])
    word_col = _find_col(raw.columns, ["word", "token"], required=False)

    assert subj_col and text_col and zone_col and rt_col
    work = raw.copy()
    work["_subj"] = _clean_id_series(work[subj_col])
    work["_text"] = _clean_id_series(work[text_col])
    work["_zone"] = pd.to_numeric(work[zone_col], errors="coerce")
    work = work[work["_zone"].notna()].copy()

    canonical_texts: pd.DataFrame | None = None
    tok_path = raw_dir / "all_stories.tok"
    if tok_path.exists():
        tok_df = pd.read_csv(
            tok_path,
            sep="\t",
            keep_default_na=False,
            low_memory=False,
            quoting=csv.QUOTE_NONE,
        )
        t_item_col = _find_col(tok_df.columns, ["item", "text_id"])
        t_zone_col = _find_col(tok_df.columns, ["zone", "word_id"])
        t_word_col = _find_col(tok_df.columns, ["word", "token"])
        assert t_item_col and t_zone_col and t_word_col
        tok_df = tok_df[tok_df[t_word_col].notna()].copy()
        tok_clean = pd.DataFrame(
            {
                "_text": _clean_id_series(tok_df[t_item_col]),
                "_zone": pd.to_numeric(tok_df[t_zone_col], errors="coerce"),
                "_tok_word": tok_df[t_word_col].astype(str).str.strip(),
            }
        )
        tok_clean = tok_clean[tok_clean["_zone"].notna() & (tok_clean["_tok_word"] != "")]
        active_items = set(work["_text"].unique().tolist())
        tok_clean = tok_clean[tok_clean["_text"].isin(active_items)].copy()
        if word_col is None:
            work = work.merge(tok_clean, on=["_text", "_zone"], how="inner")
            work["_word"] = work["_tok_word"]
        else:
            work = work[work[word_col].notna()].copy()
            work["_word"] = work[word_col].astype(str).str.strip()

        work = work[work["_word"] != ""].copy()

        # Union ensures canonical story tokens are retained without losing any RT rows
        rt_tok = (
            work.loc[:, ["_text", "_zone", "_word"]]
            .drop_duplicates(subset=["_text", "_zone"])
            .rename(columns={"_word": "_tok_word"})
        )
        merged_tok = pd.concat([tok_clean, rt_tok], ignore_index=True).drop_duplicates(
            subset=["_text", "_zone"], keep="first"
        )
        merged_tok = merged_tok.sort_values(["_text", "_zone"], kind="mergesort").copy()
        merged_tok["word_id"] = (
            merged_tok.groupby("_text", sort=False).cumcount().astype("int32")
        )
        work = work.merge(
            merged_tok[["_text", "_zone", "word_id"]], on=["_text", "_zone"], how="left"
        )
        canonical_texts = merged_tok.rename(
            columns={"_text": "text_id", "_tok_word": "word"}
        ).loc[:, ["text_id", "word_id", "word"]]
    else:
        if word_col is None:
            raise KeyError("Natural Stories missing 'word' column and all_stories.tok not found.")
        work = work[work[word_col].notna()].copy()
        work["_word"] = work[word_col].astype(str).str.strip()
        work = work[work["_word"] != ""].copy()
        work = _normalize_word_ids(work, "_text", ["_zone"])

    work = work[work["_word"] != ""].copy()
    staged = pd.DataFrame(
        {
            "subject_id": work["_subj"],
            "text_id": work["_text"],
            "word_id": work["word_id"],
            "word": work["_word"],
            "rt_total": pd.to_numeric(work[rt_col], errors="coerce"),
            "skipped": False,
        }
    )
    return _finalize_corpus_tables_with_texts(
        staged, "natural_stories", "spr", cfg=cfg, canonical_texts=canonical_texts
    )


def load_dundee(
    raw_dir: Path,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame] | None:
    """Adapter for licensed Dundee corpus files.

    Returns ``None`` when ``raw_dir`` does not exist or contains no non-hidden files.
    Raises ``NotImplementedError`` detailing expected file layout once raw files arrive.
    """
    if not raw_dir.exists():
        return None
    non_hidden = [p for p in raw_dir.rglob("*") if p.is_file() and not p.name.startswith(".")]
    if not non_hidden:
        return None
    raise NotImplementedError(
        "Dundee raw files detected, but parser is awaiting licensed dataset inspection. "
        "Expected Dundee file layout: per-text token files (tx01..tx20*.dat) and per-subject "
        "eye-tracking gaze/first-pass/total files (sg*.dat / sa*.dat) — plug parser into "
        "load_dundee()."
    )


_ONESTOP_TEXT_COLS: tuple[str, ...] = (
    "participant_id",
    "article_batch",
    "article_id",
    "paragraph_id",
    "difficulty_level",
    "practice_trial",
    "repeated_reading_trial",
    "question_preview",
    "IA_ID",
    "IA_LABEL",
    "IA_TOP",
    "IA_SKIP",
    "IA_FIRST_RUN_DWELL_TIME",
    "IA_REGRESSION_PATH_DURATION",
    "IA_DWELL_TIME",
)
_ONESTOP_NUMERIC_COLS: tuple[str, ...] = (
    "IA_ID",
    "IA_TOP",
    "IA_FIRST_RUN_DWELL_TIME",
    "IA_REGRESSION_PATH_DURATION",
    "IA_DWELL_TIME",
)


def _read_onestop_ia(raw_dir: Path) -> pd.DataFrame:
    """Read the needed OneStop IA-report columns from the extracted CSV or the OSF zip."""
    csv_path = raw_dir / "ia_Paragraph_ordinary.csv"
    zip_path = raw_dir / _ONESTOP_IA_ZIP
    kwargs: dict[str, object] = {
        "usecols": list(_ONESTOP_TEXT_COLS),
        "keep_default_na": False,
        "na_values": {c: ["."] for c in _ONESTOP_NUMERIC_COLS},
        "low_memory": False,
    }
    if csv_path.exists():
        return pd.read_csv(csv_path, **kwargs)
    if not zip_path.exists():
        raise FileNotFoundError(f"No OneStop IA report ({_ONESTOP_IA_ZIP}) found in {raw_dir}")
    with zipfile.ZipFile(zip_path) as zf:
        member = next(n for n in zf.namelist() if n.endswith(".csv") and "__MACOSX" not in n)
        with zf.open(member) as fh:
            return pd.read_csv(fh, **kwargs)


def load_onestop(
    raw_dir: Path, cfg: CleaningConfig = _DEFAULT_CLEANING_CFG
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Load OneStop Ordinary Reading (first reading only) into the unified table schema.

    ``article_id`` is only unique within ``article_batch``, so the article key is
    ``b<batch>a<article_id>`` (30 articles). ``text_id = <article>__<paragraph>__<level>``.
    Trials whose word sequence deviates from the modal one of their text are dropped.
    """
    raw = _read_onestop_ia(raw_dir)

    def _flag(col: str) -> pd.Series:
        return raw[col].astype(str).str.strip().str.lower().eq("true")

    keep = ~_flag("practice_trial") & ~_flag("repeated_reading_trial") & ~_flag("question_preview")
    work = raw.loc[keep].copy()
    if work.empty:
        raise ValueError("OneStop Ordinary Reading first-reading filter produced zero rows.")

    article = "b" + work["article_batch"].astype(str) + "a" + work["article_id"].astype(str)
    level = work["difficulty_level"].astype(str).str.strip().str.lower()
    if not level.isin({"adv", "ele"}).all():
        raise ValueError("OneStop difficulty_level must be Adv or Ele.")
    work["_subj"] = work["participant_id"].astype(str)
    work["_text"] = article + "__" + work["paragraph_id"].astype(str) + "__" + level
    work["_wnum"] = work["IA_ID"]
    work["_word"] = work["IA_LABEL"].astype(str).str.strip()
    work = work[(work["_word"] != "") & work["_wnum"].notna()].copy()

    # Why: a few readers saw a differently tokenized version of a paragraph; word ids are
    # only comparable inside one canonical word sequence per text.
    work = work.sort_values(["_text", "_subj", "_wnum"], kind="mergesort")
    seq = work.groupby(["_text", "_subj"], sort=False)["_word"].agg("\x1f".join)
    modal = seq.groupby(level=0, sort=False).agg(lambda s: s.value_counts().sort_index().idxmax())
    ok = seq.eq(modal.reindex(seq.index.get_level_values(0)).to_numpy())
    n_dropped = int((~ok).sum())
    if n_dropped:
        logger.warning("OneStop: dropped %d trials with non-modal word sequence.", n_dropped)
    ok_idx = seq.index[ok.to_numpy()]
    work = work[pd.MultiIndex.from_frame(work[["_text", "_subj"]]).isin(ok_idx)].copy()
    work = _normalize_word_ids(work, "_text", ["_wnum"])

    staged = _build_eye_tracking_staged(
        work,
        fp_series=work["IA_FIRST_RUN_DWELL_TIME"],
        gp_series=work["IA_REGRESSION_PATH_DURATION"],
        tot_series=work["IA_DWELL_TIME"],
        skip_series=work["IA_SKIP"],
    )
    pos_l, init_l, final_l = _compute_line_flags(
        work.assign(subject_id=work["_subj"], text_id=work["_text"]),
        ["subject_id", "text_id"],
        "IA_TOP",
    )
    staged["position_in_line"] = pos_l
    staged["is_line_initial"] = init_l
    staged["is_line_final"] = final_l
    tables = finalize_corpus_tables(staged, "onestop", "eye_tracking", cfg=cfg)
    tables[0].attrs["n_dropped_nonmodal_trials"] = n_dropped
    return tables


def build_validation_subset(
    texts_by_corpus: Mapping[str, pd.DataFrame],
    passages_by_corpus: Mapping[str, pd.DataFrame],
    seed: int = 42,
    target_words_per_corpus: int = 380,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Select deterministic contiguous passage prefixes starting at ``word_id == 0``."""
    val_text_frames: list[pd.DataFrame] = []
    val_passage_rows: list[dict[str, object]] = []

    for corpus in texts_by_corpus:
        texts_df = texts_by_corpus[corpus]
        passages_df = passages_by_corpus[corpus]
        passage_map = {
            str(r["text_id"]): str(r["text_full"]) for _, r in passages_df.iterrows()
        }

        tids = sorted(texts_df["text_id"].astype(str).unique().tolist(), key=_sort_key_text_id)
        rng = random.Random(f"{seed}:{corpus}")
        rng.shuffle(tids)

        remaining = target_words_per_corpus
        for tid in tids:
            if remaining <= 0:
                break
            p_words = texts_df[texts_df["text_id"].astype(str) == tid].sort_values("word_id")
            if p_words.empty:
                continue
            if int(p_words["word_id"].iloc[0]) != 0:
                raise ValueError(f"Passage ({corpus}, {tid}) does not start at word_id == 0")

            take_n = min(len(p_words), remaining)
            slice_words = p_words.iloc[:take_n].copy()
            if slice_words["word_id"].tolist() != list(range(take_n)):
                raise ValueError(f"Non-contiguous word_ids in ({corpus}, {tid})")

            last_char_end = int(slice_words["char_end"].iloc[-1])
            slice_text = passage_map[tid][:last_char_end]
            val_text_frames.append(slice_words)
            val_passage_rows.append(
                {"corpus": corpus, "text_id": tid, "text_full": slice_text}
            )
            remaining -= take_n

    val_texts_df = (
        _enforce_texts_dtypes(pd.concat(val_text_frames, ignore_index=True))
        if val_text_frames
        else _enforce_texts_dtypes(pd.DataFrame(columns=list(TEXTS_COLUMNS)))
    )
    val_passages_df = (
        _enforce_passages_dtypes(pd.DataFrame(val_passage_rows))
        if val_passage_rows
        else _enforce_passages_dtypes(pd.DataFrame(columns=list(PASSAGES_COLUMNS)))
    )
    return val_texts_df, val_passages_df


def _write_parquet_atomic(df: pd.DataFrame, path: Path) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(path.name + ".tmp")
    tmp_path.unlink(missing_ok=True)
    try:
        df.to_parquet(tmp_path, index=False)
        os.replace(tmp_path, path)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise
    return _sha256_file(path)


def _write_text_atomic(text: str, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(path.name + ".tmp")
    tmp_path.unlink(missing_ok=True)
    try:
        tmp_path.write_text(text, encoding="utf-8")
        os.replace(tmp_path, path)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise


def _sha256_file(path: Path) -> str:
    digest = sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def prepare_all_corpora(
    raw_root: Path,
    processed_root: Path,
    diagnostics_root: Path,
    project_root: Path,
    corpora: Sequence[CorpusName] = OPEN_CORPORA,
    cfg: CleaningConfig = _DEFAULT_CLEANING_CFG,
    download: bool = True,
    force: bool = False,
) -> dict[str, object]:
    """Download, normalize, summarize, and freeze corpora and the validation subset."""
    raw_root.mkdir(parents=True, exist_ok=True)
    processed_root.mkdir(parents=True, exist_ok=True)
    diagnostics_root.mkdir(parents=True, exist_ok=True)

    active_corpora: list[CorpusName] = list(corpora)
    dundee_loaded: tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame] | None = None
    if "dundee" in active_corpora:
        dundee_loaded = load_dundee(raw_root / "dundee")
        if dundee_loaded is None:
            logger.warning(
                "Dundee requested but data/raw/dundee is empty; falling back to natural_stories."
            )
            active_corpora = [c for c in active_corpora if c != "dundee"]
            if "natural_stories" not in active_corpora:
                active_corpora.append("natural_stories")
    else:
        dundee_dir = raw_root / "dundee"
        try:
            dundee_loaded = load_dundee(dundee_dir)
        except NotImplementedError:
            logger.warning(
                "Dundee raw files detected but parser is not enabled yet; "
                "using natural_stories_fallback."
            )
            dundee_loaded = None

    fourth_corpus_mode = (
        "dundee" if ("dundee" in active_corpora or dundee_loaded is not None) else (
            "natural_stories_fallback"
        )
    )
    if dundee_loaded is not None and "dundee" not in active_corpora:
        active_corpora.append("dundee")

    loaders = {
        "provo": load_provo,
        "geco": load_geco,
        "meco_en": load_meco_en,
        "natural_stories": load_natural_stories,
    }

    texts_by_corpus: dict[str, pd.DataFrame] = {}
    passages_by_corpus: dict[str, pd.DataFrame] = {}
    summary_rows: list[dict[str, object]] = []
    corpus_manifest: dict[str, object] = {}

    for corpus in active_corpora:
        c_raw_dir = raw_root / corpus
        if corpus == "dundee":
            assert dundee_loaded is not None
            rt_df, texts_df, passages_df = dundee_loaded
        else:
            if download:
                download_corpus(corpus, c_raw_dir, force=force)
            rt_df, texts_df, passages_df = loaders[corpus](c_raw_dir, cfg=cfg)

        texts_by_corpus[corpus] = texts_df
        passages_by_corpus[corpus] = passages_df

        rt_path = processed_root / f"{corpus}_rt.parquet"
        texts_path = processed_root / f"{corpus}_texts.parquet"
        passages_path = processed_root / f"{corpus}_passages.parquet"

        rt_sha = _write_parquet_atomic(rt_df, rt_path)
        texts_sha = _write_parquet_atomic(texts_df, texts_path)
        passages_sha = _write_parquet_atomic(passages_df, passages_path)

        clean_df = apply_cleaning_filters(rt_df, cfg)
        n_rt_rows = int(len(rt_df))
        n_skipped = int(rt_df["skipped"].sum())
        skip_rate = float(n_skipped / n_rt_rows) if n_rt_rows else 0.0
        n_clean = int(len(clean_df))
        mean_rt = float(clean_df["RT"].mean()) if n_clean else float("nan")
        median_rt = float(clean_df["RT"].median()) if n_clean else float("nan")
        oov_rate = float(rt_df["is_oov_freq"].mean()) if n_rt_rows else 0.0
        modality_val = str(rt_df["modality"].iloc[0])

        summary_rows.append(
            {
                "corpus": corpus,
                "modality": modality_val,
                "n_passages": int(len(passages_df)),
                "n_words_unique": int(len(texts_df)),
                "n_subjects": int(rt_df["subject_id"].nunique()),
                "n_rt_rows": n_rt_rows,
                "n_skipped": n_skipped,
                "skip_rate": round(skip_rate, 6),
                "n_clean_rows": n_clean,
                "mean_rt_clean_ms": round(mean_rt, 3) if not np.isnan(mean_rt) else np.nan,
                "median_rt_clean_ms": round(median_rt, 3) if not np.isnan(median_rt) else np.nan,
                "oov_rate": round(oov_rate, 6),
            }
        )

        corpus_manifest[corpus] = {
            "modality": modality_val,
            "raw_dir": relpath_clean(c_raw_dir, project_root),
            "files": {
                "rt": relpath_clean(rt_path, project_root),
                "texts": relpath_clean(texts_path, project_root),
                "passages": relpath_clean(passages_path, project_root),
            },
            "sha256": {
                "rt": rt_sha,
                "texts": texts_sha,
                "passages": passages_sha,
            },
            "n_passages": int(len(passages_df)),
            "n_words_unique": int(len(texts_df)),
            "n_subjects": int(rt_df["subject_id"].nunique()),
            "n_rt_rows": n_rt_rows,
            "n_clean_rows": n_clean,
            "skip_rate": round(skip_rate, 6),
        }

    val_texts_df, val_passages_df = build_validation_subset(
        texts_by_corpus, passages_by_corpus, seed=42, target_words_per_corpus=380
    )
    val_texts_path = processed_root / "validation_subset.parquet"
    val_passages_path = processed_root / "validation_passages.parquet"
    val_texts_sha = _write_parquet_atomic(val_texts_df, val_texts_path)
    val_passages_sha = _write_parquet_atomic(val_passages_df, val_passages_path)

    summary_path = diagnostics_root / "corpora_summary.csv"
    summary_csv_text = pd.DataFrame(summary_rows).to_csv(index=False)
    _write_text_atomic(summary_csv_text, summary_path)

    manifest: dict[str, object] = {
        "fourth_corpus_mode": fourth_corpus_mode,
        "active_corpora": list(active_corpora),
        "cleaning_config": asdict(cfg),
        "created_utc": datetime.now(UTC).isoformat(),
        "corpora": corpus_manifest,
        "validation_subset": {
            "seed": 42,
            "target_words_per_corpus": 380,
            "n_words": int(len(val_texts_df)),
            "n_passages": int(len(val_passages_df)),
            "files": {
                "texts": relpath_clean(val_texts_path, project_root),
                "passages": relpath_clean(val_passages_path, project_root),
            },
            "sha256": {
                "texts": val_texts_sha,
                "passages": val_passages_sha,
            },
        },
        "summary_csv": relpath_clean(summary_path, project_root),
    }

    manifest_path = processed_root / "corpora_manifest.json"
    _write_text_atomic(json.dumps(manifest, indent=2, sort_keys=False) + "\n", manifest_path)
    return manifest


def prepare_replication_corpus(
    corpus: CorpusName,
    project_root: Path,
    raw_dir: Path,
    processed_dir: Path,
    cfg: CleaningConfig = _DEFAULT_CLEANING_CFG,
    force: bool = False,
) -> dict[str, object]:
    """Build ``<corpus>_{rt,texts,passages}.parquet`` and merge into ``replication_manifest.json``.

    Never touches the discovery-corpus files (``corpora_manifest.json``, ``validation_*``).
    """
    if corpus not in REPLICATION_CORPORA:
        raise ValueError(f"Unsupported replication corpus: {corpus!r}")
    c_raw_dir = raw_dir / corpus
    c_raw_dir.mkdir(parents=True, exist_ok=True)
    zip_path = c_raw_dir / _ONESTOP_IA_ZIP
    if not (c_raw_dir / "ia_Paragraph_ordinary.csv").exists():
        matches = [f for f in _iter_osf_files(_OSF_ONESTOP_URL) if f[1] == _ONESTOP_IA_ZIP]
        if not matches and not zip_path.exists():
            raise FileNotFoundError(f"{_ONESTOP_IA_ZIP} not found on OSF zn9sq")
        if matches:
            _download_file_atomic(matches[0][2], zip_path, force=force)

    rt_df, texts_df, passages_df = load_onestop(c_raw_dir, cfg=cfg)
    processed_dir.mkdir(parents=True, exist_ok=True)
    rt_path = processed_dir / f"{corpus}_rt.parquet"
    texts_path = processed_dir / f"{corpus}_texts.parquet"
    passages_path = processed_dir / f"{corpus}_passages.parquet"
    shas = {
        "rt": _write_parquet_atomic(rt_df, rt_path),
        "texts": _write_parquet_atomic(texts_df, texts_path),
        "passages": _write_parquet_atomic(passages_df, passages_path),
    }
    clean_df = apply_cleaning_filters(rt_df, cfg)
    article_ids = rt_df["text_id"].astype(str).str.split("__").str[0]
    entry: dict[str, object] = {
        "modality": "eye_tracking",
        "source": "OSF zn9sq",
        "source_file": _ONESTOP_IA_ZIP,
        "source_sha256": _sha256_file(zip_path) if zip_path.exists() else None,
        "raw_dir": relpath_clean(c_raw_dir, project_root),
        "files": {
            "rt": relpath_clean(rt_path, project_root),
            "texts": relpath_clean(texts_path, project_root),
            "passages": relpath_clean(passages_path, project_root),
        },
        "sha256": shas,
        "n_dropped_nonmodal_trials": int(rt_df.attrs.get("n_dropped_nonmodal_trials", 0)),
        "dropped_trials_reason": (
            "reader-trials whose word sequence differs from the modal sequence of their text"
        ),
        "n_subjects": int(rt_df["subject_id"].nunique()),
        "n_articles": int(article_ids.nunique()),
        "n_passages": int(len(passages_df)),
        "n_words_unique": int(len(texts_df)),
        "n_rt_rows": int(len(rt_df)),
        "n_clean_rows": int(len(clean_df)),
        "skip_rate": round(float(rt_df["skipped"].mean()), 6),
    }
    manifest_path = processed_dir / "replication_manifest.json"
    manifest: dict[str, object] = {"corpora": {}}
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    corpora_entries = dict(manifest.get("corpora", {}))  # type: ignore[call-overload]
    corpora_entries[corpus] = entry
    manifest["corpora"] = corpora_entries
    manifest["cleaning_config"] = asdict(cfg)
    manifest["created_utc"] = datetime.now(UTC).isoformat()
    _write_text_atomic(json.dumps(manifest, indent=2) + "\n", manifest_path)
    return manifest
