"""Wave 2 modeling frame preparation, Wave 1 audit shields, GECO blocking, and CV splits."""

from __future__ import annotations

import hashlib
import json
import logging
import os
import re
import shutil
import subprocess
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.ipc as ipc
from sklearn.model_selection import GroupKFold
from wordfreq import zipf_frequency

from posttrain_rt.colab_runner import sha256_file
from posttrain_rt.config import (
    CorpusName,
    FamilyName,
    RtMetricName,
    StageName,
    temp_col_suffix,
)
from posttrain_rt.corpora import strip_edge_punct

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class ModelingConfig:
    """Configuration for Wave 2 reading-time/skipping modeling frame preparation."""

    rt_metric: RtMetricName = "first_pass"
    target_type: Literal["rt", "skipped"] = "rt"
    log_transform: bool = False
    exclude_skipped: bool = True
    exclude_line_initial: bool = True
    exclude_line_final: bool = True
    exclude_block_initial_2: bool = True
    exclude_non_alpha: bool = True
    exclude_prev_non_alpha: bool = True
    exclude_window_boundary: bool = False
    min_rt_ms: float = 50.0
    max_rt_ms_first_pass: float = 3000.0
    max_rt_ms_late: float = 10000.0
    geco_block_size: int = 500
    geco_min_tail_block: int = 100
    seed: int = 42


@dataclass(frozen=True)
class FoldResult:
    """Per-fold model fit diagnostics and out-of-sample log-likelihood summary."""

    job_id: str
    fold_id: int
    model_code: str
    cv_type: Literal["group", "subject"]
    converged: bool
    is_singular: bool
    n_train: int
    n_test: int
    mean_loglik: float
    sum_loglik: float
    sigma_resid: float
    sigma_unseen: float
    elapsed_sec: float
    warning_msg: str


@dataclass(frozen=True)
class ComparisonResult:
    """Aggregated cross-validated PPP contrast and cluster inference summary."""

    family: FamilyName
    stage: StageName
    corpus: CorpusName
    modality: Literal["eye_tracking", "spr"]
    cv_type: Literal["group", "subject"]
    variant: str
    contrast_name: str
    n_obs: int
    n_groups: int
    n_folds: int
    n_failed_folds: int
    n_singular_folds: int
    mean_ll_base_model: float
    mean_ll_alt_model: float
    mean_delta_ll: float
    sum_delta_ll: float
    boot_ci_low: float
    boot_ci_high: float
    p_perm: float
    delta_vs_base: float | None = None
    delta_vs_base_ci_low: float | None = None
    delta_vs_base_ci_high: float | None = None
    p_perm_vs_base: float | None = None


def _coerce_bool_series(series: pd.Series) -> pd.Series:
    return series.fillna(False).astype(bool)


def _compute_fallback_word_features(
    word: object,
    word_clean: object = None,
) -> tuple[int, float, bool]:
    """Compute word_len, Zipf log_freq, and has_non_alpha matching Wave 1 corpora rules."""
    if word is not None and not bool(pd.isna(word)) and str(word).strip() != "":
        clean, _, _ = strip_edge_punct(str(word).strip())
    elif word_clean is not None and not bool(pd.isna(word_clean)) and str(word_clean).strip() != "":
        clean = str(word_clean).strip().lower()
    else:
        clean = ""
    word_len = len(clean)
    log_freq = float(zipf_frequency(clean, "en")) if clean else 0.0
    has_non_alpha = (
        (not clean)
        or (not any(ch.isalpha() for ch in clean))
        or any(not (ch.isalpha() or ch in {"'", "’", "-"}) for ch in clean)
    )
    return word_len, log_freq, has_non_alpha


def assign_geco_blocks(
    texts_df: pd.DataFrame,
    block_size: int = 500,
    min_tail: int = 100,
) -> pd.DataFrame:
    """Partition GECO passages into sequential blocks, merging short tail blocks (< min_tail)."""
    if block_size < 1:
        raise ValueError(f"block_size must be >= 1, got {block_size}")
    if min_tail < 0:
        raise ValueError(f"min_tail must be >= 0, got {min_tail}")
    missing = [col for col in ("text_id", "word_id") if col not in texts_df.columns]
    if missing:
        raise ValueError(f"texts_df missing required columns for GECO blocking: {missing}")

    out = texts_df.copy()
    if out.empty:
        out["block_idx"] = pd.Series(dtype="int32")
        out["group_id"] = pd.Series(dtype="string")
        out["pos_in_block"] = pd.Series(dtype="int32")
        out["is_block_initial_2"] = pd.Series(dtype="bool")
        return out

    work = pd.DataFrame(
        {
            "_orig_pos": np.arange(len(out), dtype=np.int64),
            "_text_id": out["text_id"].astype(str),
            "_word_id": pd.to_numeric(out["word_id"], errors="raise").astype(np.int64),
        }
    ).sort_values(["_text_id", "_word_id"], kind="mergesort")

    raw_blocks = work["_word_id"].to_numpy(dtype=np.int64) // block_size
    adjusted_blocks = raw_blocks.copy()
    text_arr = work["_text_id"].to_numpy(dtype=object)

    # Identify passage boundaries in the sorted work frame and merge tail blocks < min_tail.
    change_idx = np.flatnonzero(text_arr[1:] != text_arr[:-1]) + 1
    starts = np.concatenate(([0], change_idx))
    ends = np.concatenate((change_idx, [len(work)]))
    for lo, hi in zip(starts, ends, strict=True):
        seg = adjusted_blocks[lo:hi]
        unique_b = np.unique(seg)
        if len(unique_b) > 1:
            last_b = unique_b[-1]
            prev_b = unique_b[-2]
            if int(np.sum(seg == last_b)) < min_tail:
                seg[seg == last_b] = prev_b

    work["_block_idx"] = adjusted_blocks.astype(np.int32)
    work["_pos_in_block"] = (
        work.groupby(["_text_id", "_block_idx"], sort=False).cumcount().astype(np.int32)
    )
    work["_is_block_initial_2"] = work["_pos_in_block"] < 2
    work["_group_id"] = [
        f"{tid}__b{int(blk):03d}"
        for tid, blk in zip(work["_text_id"].tolist(), work["_block_idx"].tolist(), strict=True)
    ]

    restored = work.sort_values("_orig_pos", kind="mergesort")
    out["block_idx"] = pd.Series(
        restored["_block_idx"].to_numpy(dtype=np.int32), index=out.index, dtype="int32"
    )
    out["group_id"] = pd.Series(
        restored["_group_id"].tolist(), index=out.index, dtype="string"
    )
    out["pos_in_block"] = pd.Series(
        restored["_pos_in_block"].to_numpy(dtype=np.int32), index=out.index, dtype="int32"
    )
    out["is_block_initial_2"] = pd.Series(
        restored["_is_block_initial_2"].to_numpy(dtype=bool), index=out.index, dtype="bool"
    )
    return out


def _resolve_corpus_name(
    rt_df: pd.DataFrame,
    inf_df: pd.DataFrame,
    texts_df: pd.DataFrame,
) -> str:
    for df in (texts_df, rt_df, inf_df):
        if "corpus" in df.columns:
            vals = [str(v) for v in df["corpus"].dropna().unique().tolist() if str(v) != ""]
            if len(vals) > 1:
                raise ValueError(f"prepare_modeling_frame expects a single corpus, got {vals!r}")
            if len(vals) == 1:
                return vals[0]
    raise ValueError("Unable to infer corpus name; provide 'corpus' column in texts_df or rt_df.")


def _resolve_modality(rt_df: pd.DataFrame, corpus: str) -> Literal["eye_tracking", "spr"]:
    if "modality" in rt_df.columns:
        vals = [str(v) for v in rt_df["modality"].dropna().unique().tolist() if str(v) != ""]
        if len(vals) == 1:
            val = vals[0]
            if val in ("eye_tracking", "spr"):
                return val  # type: ignore[return-value]
            raise ValueError(f"Unsupported modality: {val!r}")
        if len(vals) > 1:
            raise ValueError(f"prepare_modeling_frame expects a single modality, got {vals!r}")
    return "spr" if corpus == "natural_stories" else "eye_tracking"


def _resolve_word_lexical_features(
    word_tbl: pd.DataFrame,
    rt_df: pd.DataFrame,
) -> pd.DataFrame:
    """Populate word_len, log_freq, and has_non_alpha on the canonical word table."""
    out = word_tbl.copy()
    lex_cols = ("word_len", "log_freq", "has_non_alpha")
    missing_from_texts = [col for col in lex_cols if col not in out.columns]

    if missing_from_texts and not rt_df.empty:
        available_rt = [col for col in missing_from_texts if col in rt_df.columns]
        if available_rt:
            rt_cols = ["text_id", "word_id", *available_rt]
            has_word_match = "word" in rt_df.columns and "word" in out.columns
            if has_word_match:
                rt_cols.append("word")
            rt_lex = rt_df.loc[:, rt_cols].copy()
            rt_lex["text_id"] = rt_lex["text_id"].astype(str)
            rt_lex["word_id"] = pd.to_numeric(rt_lex["word_id"], errors="raise").astype(np.int32)
            if has_word_match:
                canon_words = out.loc[:, ["text_id", "word_id", "word"]].rename(
                    columns={"word": "_canon_word"}
                )
                rt_lex = rt_lex.merge(canon_words, on=["text_id", "word_id"], how="left")
                rt_lex["_match_rank"] = (
                    rt_lex["word"].astype(str) != rt_lex["_canon_word"].astype(str)
                ).astype(np.int8)
                rt_lex = rt_lex.sort_values("_match_rank", kind="mergesort").drop(
                    columns=["word", "_canon_word", "_match_rank"]
                )
            rt_dedup = rt_lex.drop_duplicates(subset=["text_id", "word_id"], keep="first")
            out = out.merge(rt_dedup, on=["text_id", "word_id"], how="left", sort=False)

    still_missing_mask = np.zeros(len(out), dtype=bool)
    for col in lex_cols:
        if col not in out.columns:
            out[col] = np.nan
            still_missing_mask |= True
        else:
            still_missing_mask |= out[col].isna().to_numpy(dtype=bool)

    if still_missing_mask.any():
        words_col = (
            out["word"].tolist() if "word" in out.columns else [None] * len(out)
        )
        clean_col = (
            out["word_clean"].tolist() if "word_clean" in out.columns else [None] * len(out)
        )
        wlen_arr = pd.to_numeric(out["word_len"], errors="coerce").to_numpy(
            dtype=np.float64, copy=True
        )
        lfreq_arr = pd.to_numeric(out["log_freq"], errors="coerce").to_numpy(
            dtype=np.float64, copy=True
        )
        hna_arr = out["has_non_alpha"].to_numpy(dtype=object, copy=True)

        for idx in np.flatnonzero(still_missing_mask):
            fb_len, fb_freq, fb_hna = _compute_fallback_word_features(
                words_col[idx], clean_col[idx]
            )
            if not np.isfinite(wlen_arr[idx]):
                wlen_arr[idx] = float(fb_len)
            if not np.isfinite(lfreq_arr[idx]):
                lfreq_arr[idx] = fb_freq
            if pd.isna(hna_arr[idx]):
                hna_arr[idx] = fb_hna

        out["word_len"] = wlen_arr
        out["log_freq"] = lfreq_arr
        out["has_non_alpha"] = pd.Series(hna_arr, index=out.index).astype(bool)

    out["word_len"] = pd.to_numeric(out["word_len"], errors="raise").astype(np.float64)
    out["log_freq"] = pd.to_numeric(out["log_freq"], errors="raise").astype(np.float64)
    out["has_non_alpha"] = _coerce_bool_series(out["has_non_alpha"])
    return out


def _select_target_rt(
    merged: pd.DataFrame,
    cfg: ModelingConfig,
    modality: Literal["eye_tracking", "spr"],
    corpus: str,
) -> tuple[np.ndarray, int, float]:
    """Extract target RT values, explicitly masking go_past <= 0.0 to NaN."""
    if modality == "spr":
        if cfg.rt_metric == "go_past":
            if "rt_go_past" in merged.columns:
                vals = pd.to_numeric(merged["rt_go_past"], errors="coerce").to_numpy(
                    dtype=np.float64
                )
            else:
                vals = np.full(len(merged), np.nan, dtype=np.float64)
        elif "rt_total" in merged.columns and merged["rt_total"].notna().any():
            vals = pd.to_numeric(merged["rt_total"], errors="coerce").to_numpy(dtype=np.float64)
        elif "RT" in merged.columns:
            vals = pd.to_numeric(merged["RT"], errors="coerce").to_numpy(dtype=np.float64)
        else:
            raise KeyError("SPR rt_df must contain 'rt_total' or 'RT'.")
        return vals, 0, 0.0

    metric_col_map: dict[RtMetricName, str] = {
        "first_pass": "rt_first_pass",
        "go_past": "rt_go_past",
        "total": "rt_total",
    }
    col = metric_col_map[cfg.rt_metric]
    if col in merged.columns:
        vals = pd.to_numeric(merged[col], errors="coerce").to_numpy(dtype=np.float64)
    elif cfg.rt_metric == "first_pass" and "RT" in merged.columns:
        vals = pd.to_numeric(merged["RT"], errors="coerce").to_numpy(dtype=np.float64)
    else:
        raise KeyError(
            f"rt_df missing required metric column {col!r} for rt_metric={cfg.rt_metric!r}"
        )

    nonpos_count = 0
    nonpos_pct = 0.0
    if cfg.rt_metric == "go_past":
        non_skipped = ~merged["skipped"].to_numpy(dtype=bool)
        nonpos_mask = np.isfinite(vals) & (vals <= 0.0)
        nonpos_count = int(np.sum(nonpos_mask & non_skipped))
        denom = int(np.sum(non_skipped))
        nonpos_pct = (100.0 * nonpos_count / denom) if denom > 0 else 0.0
        if np.any(nonpos_mask):
            vals = vals.copy()
            vals[nonpos_mask] = np.nan
            logger.info(
                "Masked %d (%.2f%% of non-skipped) %s rt_go_past <= 0.0 values to NaN.",
                nonpos_count,
                nonpos_pct,
                corpus,
            )
    return vals, nonpos_count, nonpos_pct


def _empty_modeling_frame() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "row_uid": pd.Series(dtype="int64"),
            "corpus": pd.Series(dtype="string"),
            "modality": pd.Series(dtype="string"),
            "subject_id": pd.Series(dtype="string"),
            "text_id": pd.Series(dtype="string"),
            "group_id": pd.Series(dtype="string"),
            "word_id": pd.Series(dtype="int32"),
            "y": pd.Series(dtype="float64"),
            "skipped": pd.Series(dtype="bool"),
            "surp": pd.Series(dtype="float64"),
            "prev1_surp": pd.Series(dtype="float64"),
            "prev2_surp": pd.Series(dtype="float64"),
            "surp_prev1": pd.Series(dtype="float64"),
            "surp_prev2": pd.Series(dtype="float64"),
            "word_len": pd.Series(dtype="float64"),
            "log_freq": pd.Series(dtype="float64"),
            "prev1_word_id": pd.Series(dtype="int32"),
            "prev2_word_id": pd.Series(dtype="int32"),
            "prev1_len": pd.Series(dtype="float64"),
            "prev2_len": pd.Series(dtype="float64"),
            "prev1_freq": pd.Series(dtype="float64"),
            "prev2_freq": pd.Series(dtype="float64"),
            "prev1_has_non_alpha": pd.Series(dtype="bool"),
            "prev2_has_non_alpha": pd.Series(dtype="bool"),
            "prev1_skipped": pd.Series(dtype="bool"),
            "has_non_alpha": pd.Series(dtype="bool"),
            "n_subtokens": pd.Series(dtype="int32"),
            "window_boundary": pd.Series(dtype="bool"),
            "is_block_initial_2": pd.Series(dtype="bool"),
            "position_in_text": pd.Series(dtype="float64"),
            "position_in_line": pd.Series(dtype="float64"),
            "passage_mean_surp": pd.Series(dtype="float64"),
        }
    )


def prepare_modeling_frame(
    rt_df: pd.DataFrame,
    inf_df: pd.DataFrame,
    texts_df: pd.DataFrame,
    cfg: ModelingConfig,
    temp: float = 1.00,
) -> pd.DataFrame:
    """Prepare modeling DataFrame with Wave 1 shields, GECO blocks, and stimulus spillover."""
    suf = temp_col_suffix(temp)
    surp_col = f"surprisal_{suf}"

    for col in ("text_id", "word_id"):
        if col not in texts_df.columns:
            raise KeyError(f"texts_df missing required column {col!r}")
    for col in ("text_id", "word_id", "n_subtokens", surp_col):
        if col not in inf_df.columns:
            raise KeyError(f"inf_df missing required column {col!r}")
    for col in ("subject_id", "text_id", "word_id", "skipped"):
        if col not in rt_df.columns:
            raise KeyError(f"rt_df missing required column {col!r}")

    if texts_df.empty or inf_df.empty or rt_df.empty:
        return _empty_modeling_frame()

    corpus = _resolve_corpus_name(rt_df, inf_df, texts_df)
    modality = _resolve_modality(rt_df, corpus)

    word_tbl = texts_df.copy()
    word_tbl["text_id"] = word_tbl["text_id"].astype(str)
    word_tbl["word_id"] = pd.to_numeric(word_tbl["word_id"], errors="raise").astype(np.int32)
    if word_tbl.duplicated(subset=["text_id", "word_id"]).any():
        raise ValueError("texts_df contains duplicate (text_id, word_id) rows.")

    inf_work = pd.DataFrame(
        {
            "text_id": inf_df["text_id"].astype(str),
            "word_id": pd.to_numeric(inf_df["word_id"], errors="raise").astype(np.int32),
            "n_subtokens": pd.to_numeric(inf_df["n_subtokens"], errors="coerce")
            .fillna(0)
            .astype(np.int32),
            "window_boundary": (
                _coerce_bool_series(inf_df["window_boundary"])
                if "window_boundary" in inf_df.columns
                else pd.Series(np.zeros(len(inf_df), dtype=bool), index=inf_df.index, dtype="bool")
            ),
            "surp": pd.to_numeric(inf_df[surp_col], errors="coerce").astype(np.float64),
        }
    )
    if inf_work.duplicated(subset=["text_id", "word_id"]).any():
        raise ValueError("inf_df contains duplicate (text_id, word_id) rows.")

    word_tbl = word_tbl.sort_values(["text_id", "word_id"], kind="mergesort").reset_index(drop=True)
    word_tbl = word_tbl.merge(inf_work, on=["text_id", "word_id"], how="left", sort=False)
    word_tbl["n_subtokens"] = (
        pd.to_numeric(word_tbl["n_subtokens"], errors="coerce").fillna(0).astype(np.int32)
    )
    word_tbl["window_boundary"] = _coerce_bool_series(word_tbl["window_boundary"])
    word_tbl["surp"] = pd.to_numeric(word_tbl["surp"], errors="coerce").astype(np.float64)

    word_tbl = _resolve_word_lexical_features(word_tbl, rt_df)

    if corpus == "geco":
        word_tbl = assign_geco_blocks(
            word_tbl, block_size=cfg.geco_block_size, min_tail=cfg.geco_min_tail_block
        )
    else:
        word_tbl["block_idx"] = np.int32(-1)
        word_tbl["group_id"] = word_tbl["text_id"].astype("string")
        pos_in_passage = word_tbl.groupby("text_id", sort=False).cumcount()
        word_tbl["is_block_initial_2"] = (pos_in_passage < 2).astype("bool")

    # Group-level mean surprisal over valid words only (prevents cross-block leakage in GECO).
    valid_pmean = (
        (word_tbl["n_subtokens"] > 0)
        & (~word_tbl["has_non_alpha"])
        & np.isfinite(word_tbl["surp"].to_numpy(dtype=np.float64))
    )
    pmean_map = (
        word_tbl.loc[valid_pmean].groupby("group_id", sort=False)["surp"].mean()
    )
    word_tbl["passage_mean_surp"] = word_tbl["group_id"].map(pmean_map).astype(np.float64)
    if corpus == "onestop":
        # Why: CV folds and bootstrap clusters are articles; adv/ele versions and all
        # paragraphs of an article must stay on one side (text_id = article__paragraph__level).
        word_tbl["group_id"] = word_tbl["text_id"].str.split("__").str[0].astype("string")

    # Stimulus-ordered spillover computed BEFORE skip filtering, skipping n_subtokens == 0 rows.
    valid_stim = word_tbl.loc[word_tbl["n_subtokens"] > 0].copy()
    stim_grp = valid_stim.groupby("text_id", sort=False)
    spill_cols = pd.DataFrame(
        {
            "prev1_word_id": stim_grp["word_id"].shift(1),
            "prev2_word_id": stim_grp["word_id"].shift(2),
            "prev1_surp": stim_grp["surp"].shift(1),
            "prev2_surp": stim_grp["surp"].shift(2),
            "prev1_len": stim_grp["word_len"].shift(1),
            "prev2_len": stim_grp["word_len"].shift(2),
            "prev1_freq": stim_grp["log_freq"].shift(1),
            "prev2_freq": stim_grp["log_freq"].shift(2),
            "prev1_has_non_alpha": stim_grp["has_non_alpha"].shift(1),
            "prev2_has_non_alpha": stim_grp["has_non_alpha"].shift(2),
        },
        index=valid_stim.index,
    )
    word_tbl = word_tbl.join(spill_cols)

    rt_work = rt_df.copy()
    rt_work["subject_id"] = rt_work["subject_id"].astype(str)
    rt_work["text_id"] = rt_work["text_id"].astype(str)
    rt_work["word_id"] = pd.to_numeric(rt_work["word_id"], errors="raise").astype(np.int32)
    rt_work["skipped"] = _coerce_bool_series(rt_work["skipped"])

    # Full-table lookup for prev1_skipped BEFORE applying any observation filters.
    skip_lookup = (
        rt_work.loc[:, ["subject_id", "text_id", "word_id", "skipped"]]
        .drop_duplicates(subset=["subject_id", "text_id", "word_id"], keep="first")
        .rename(columns={"word_id": "_lookup_wid", "skipped": "_prev1_skipped"})
    )

    word_attach_cols = [
        "text_id",
        "word_id",
        "group_id",
        "surp",
        "n_subtokens",
        "window_boundary",
        "is_block_initial_2",
        "passage_mean_surp",
        "word_len",
        "log_freq",
        "has_non_alpha",
        "prev1_word_id",
        "prev2_word_id",
        "prev1_surp",
        "prev2_surp",
        "prev1_len",
        "prev2_len",
        "prev1_freq",
        "prev2_freq",
        "prev1_has_non_alpha",
        "prev2_has_non_alpha",
    ]
    word_attach = word_tbl.loc[:, word_attach_cols].rename(
        columns={
            "word_len": "_wt_word_len",
            "log_freq": "_wt_log_freq",
            "has_non_alpha": "_wt_has_non_alpha",
        }
    )

    merged = rt_work.merge(word_attach, on=["text_id", "word_id"], how="inner", sort=False)

    for col, wt_col in (
        ("word_len", "_wt_word_len"),
        ("log_freq", "_wt_log_freq"),
        ("has_non_alpha", "_wt_has_non_alpha"),
    ):
        if col in merged.columns:
            merged[col] = merged[col].where(merged[col].notna(), merged[wt_col])
        else:
            merged[col] = merged[wt_col]
        merged = merged.drop(columns=[wt_col])

    if corpus != "geco" and "is_passage_initial_2" in merged.columns:
        merged["is_block_initial_2"] = _coerce_bool_series(merged["is_passage_initial_2"])
    else:
        merged["is_block_initial_2"] = _coerce_bool_series(merged["is_block_initial_2"])

    if "is_line_initial" not in merged.columns:
        merged["is_line_initial"] = False
    else:
        merged["is_line_initial"] = _coerce_bool_series(merged["is_line_initial"])

    if "is_line_final" not in merged.columns:
        merged["is_line_final"] = False
    else:
        merged["is_line_final"] = _coerce_bool_series(merged["is_line_final"])

    if "position_in_text" not in merged.columns:
        merged["position_in_text"] = merged["word_id"].astype(np.float64)
    else:
        merged["position_in_text"] = pd.to_numeric(
            merged["position_in_text"], errors="coerce"
        ).astype(np.float64)

    if "position_in_line" not in merged.columns:
        merged["position_in_line"] = -1.0
    else:
        merged["position_in_line"] = (
            pd.to_numeric(merged["position_in_line"], errors="coerce")
            .fillna(-1.0)
            .astype(np.float64)
        )

    if modality == "spr":
        merged["prev1_skipped"] = False
    else:
        merged["_lookup_wid"] = pd.to_numeric(merged["prev1_word_id"], errors="coerce")
        merged = merged.merge(
            skip_lookup,
            on=["subject_id", "text_id", "_lookup_wid"],
            how="left",
            sort=False,
        )
        merged["prev1_skipped"] = _coerce_bool_series(merged["_prev1_skipped"])
        merged = merged.drop(columns=["_lookup_wid", "_prev1_skipped"])

    merged["has_non_alpha"] = _coerce_bool_series(merged["has_non_alpha"])
    merged["prev1_has_non_alpha"] = _coerce_bool_series(merged["prev1_has_non_alpha"])
    merged["prev2_has_non_alpha"] = _coerce_bool_series(merged["prev2_has_non_alpha"])

    keep = (
        (merged["n_subtokens"].to_numpy(dtype=np.int32) > 0)
        & np.isfinite(merged["surp"].to_numpy(dtype=np.float64))
        & np.isfinite(merged["prev1_surp"].to_numpy(dtype=np.float64))
        & np.isfinite(merged["prev2_surp"].to_numpy(dtype=np.float64))
    )
    if cfg.exclude_line_initial:
        keep &= ~merged["is_line_initial"].to_numpy(dtype=bool)
    if cfg.exclude_line_final:
        keep &= ~merged["is_line_final"].to_numpy(dtype=bool)
    if cfg.exclude_block_initial_2:
        keep &= ~merged["is_block_initial_2"].to_numpy(dtype=bool)
    if cfg.exclude_non_alpha:
        keep &= ~merged["has_non_alpha"].to_numpy(dtype=bool)
    if cfg.exclude_prev_non_alpha:
        keep &= ~merged["prev1_has_non_alpha"].to_numpy(dtype=bool)
        keep &= ~merged["prev2_has_non_alpha"].to_numpy(dtype=bool)
    if cfg.exclude_window_boundary:
        keep &= ~merged["window_boundary"].to_numpy(dtype=bool)

    nonpos_count = 0
    nonpos_pct = 0.0
    if cfg.target_type == "rt":
        target_y, nonpos_count, nonpos_pct = _select_target_rt(merged, cfg, modality, corpus)
        max_rt_ms = (
            cfg.max_rt_ms_first_pass
            if (cfg.rt_metric == "first_pass" or modality == "spr")
            else cfg.max_rt_ms_late
        )
        if cfg.exclude_skipped:
            keep &= ~merged["skipped"].to_numpy(dtype=bool)
        keep &= (
            np.isfinite(target_y)
            & (target_y >= cfg.min_rt_ms)
            & (target_y <= max_rt_ms)
        )
        filtered = merged.loc[keep].copy()
        selected_y = target_y[keep]
        filtered["y"] = np.log(selected_y) if cfg.log_transform else selected_y
    elif cfg.target_type == "skipped":
        filtered = merged.loc[keep].copy()
        filtered["y"] = filtered["skipped"].to_numpy(dtype=np.float64)
    else:
        raise ValueError(f"Unsupported target_type: {cfg.target_type!r}")

    if filtered.empty:
        out = _empty_modeling_frame()
        out.attrs["go_past_nonpos_count"] = nonpos_count
        out.attrs["go_past_nonpos_pct"] = nonpos_pct
        return out

    filtered = filtered.sort_values(
        ["text_id", "word_id", "subject_id"], kind="mergesort"
    ).reset_index(drop=True)

    out = pd.DataFrame(
        {
            "row_uid": np.arange(len(filtered), dtype=np.int64),
            "corpus": pd.Series([corpus] * len(filtered), dtype="string"),
            "modality": pd.Series([modality] * len(filtered), dtype="string"),
            "subject_id": filtered["subject_id"].astype("string"),
            "text_id": filtered["text_id"].astype("string"),
            "group_id": filtered["group_id"].astype("string"),
            "word_id": filtered["word_id"].astype(np.int32),
            "y": filtered["y"].astype(np.float64),
            "skipped": filtered["skipped"].astype(bool),
            "surp": filtered["surp"].astype(np.float64),
            "prev1_surp": filtered["prev1_surp"].astype(np.float64),
            "prev2_surp": filtered["prev2_surp"].astype(np.float64),
            "surp_prev1": filtered["prev1_surp"].astype(np.float64),
            "surp_prev2": filtered["prev2_surp"].astype(np.float64),
            "word_len": filtered["word_len"].astype(np.float64),
            "log_freq": filtered["log_freq"].astype(np.float64),
            "prev1_word_id": pd.to_numeric(filtered["prev1_word_id"], errors="raise").astype(
                np.int32
            ),
            "prev2_word_id": pd.to_numeric(filtered["prev2_word_id"], errors="raise").astype(
                np.int32
            ),
            "prev1_len": filtered["prev1_len"].astype(np.float64),
            "prev2_len": filtered["prev2_len"].astype(np.float64),
            "prev1_freq": filtered["prev1_freq"].astype(np.float64),
            "prev2_freq": filtered["prev2_freq"].astype(np.float64),
            "prev1_has_non_alpha": filtered["prev1_has_non_alpha"].astype(bool),
            "prev2_has_non_alpha": filtered["prev2_has_non_alpha"].astype(bool),
            "prev1_skipped": filtered["prev1_skipped"].astype(bool),
            "has_non_alpha": filtered["has_non_alpha"].astype(bool),
            "n_subtokens": filtered["n_subtokens"].astype(np.int32),
            "window_boundary": filtered["window_boundary"].astype(bool),
            "is_block_initial_2": filtered["is_block_initial_2"].astype(bool),
            "position_in_text": filtered["position_in_text"].astype(np.float64),
            "position_in_line": filtered["position_in_line"].astype(np.float64),
            "passage_mean_surp": filtered["passage_mean_surp"].astype(np.float64),
        }
    )
    if corpus == "onestop":
        out["is_advanced"] = out["text_id"].astype(str).str.endswith("__adv")
    out.attrs["go_past_nonpos_count"] = nonpos_count
    out.attrs["go_past_nonpos_pct"] = nonpos_pct
    return out


def build_cv_splits(
    frame_df: pd.DataFrame,
    cv_type: Literal["group", "subject"],
    n_splits: int = 10,
    seed: int = 42,
) -> list[tuple[np.ndarray, np.ndarray, str]]:
    """Build deterministic GroupKFold splits by ``group_id`` or ``subject_id``."""
    if n_splits < 2:
        raise ValueError(f"n_splits must be >= 2, got {n_splits}")
    if cv_type == "group":
        group_col = "group_id"
    elif cv_type == "subject":
        group_col = "subject_id"
    else:
        raise ValueError(f"Unsupported cv_type: {cv_type!r}")

    if group_col not in frame_df.columns:
        raise KeyError(f"frame_df missing grouping column {group_col!r}")
    if frame_df.empty:
        raise ValueError("Cannot build CV splits on an empty frame_df.")

    raw_groups = frame_df[group_col].astype(str).to_numpy()
    unique_groups = sorted(set(raw_groups.tolist()))
    n_groups = len(unique_groups)
    if n_groups < 2:
        raise ValueError(f"Need at least 2 distinct {group_col} values for CV, got {n_groups}")

    rng = np.random.default_rng(seed)
    shuffled_ids = rng.permutation(n_groups)
    group_to_id = {
        label: int(shuffled_ids[idx]) for idx, label in enumerate(unique_groups)
    }
    mapped_groups = np.array([group_to_id[g] for g in raw_groups], dtype=np.int64)

    eff_splits = min(n_splits, n_groups)
    gkf = GroupKFold(n_splits=eff_splits)
    dummy_x = np.zeros((len(frame_df), 1), dtype=np.int8)

    splits: list[tuple[np.ndarray, np.ndarray, str]] = []
    for train_idx, test_idx in gkf.split(dummy_x, groups=mapped_groups):
        test_labels = sorted(set(raw_groups[test_idx].tolist()))
        fold_label = ",".join(test_labels)
        splits.append(
            (
                np.asarray(train_idx, dtype=np.int64),
                np.asarray(test_idx, dtype=np.int64),
                fold_label,
            )
        )
    return splits


def standardize_fold_columns(
    frame_df: pd.DataFrame,
    train_idx: np.ndarray,
    test_idx: np.ndarray,
    cols: Sequence[str],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Z-score ``cols`` using only ``train_idx`` mean and ddof=0 std (1.0 fallback if zero)."""
    if len(train_idx) == 0:
        raise ValueError("train_idx must not be empty.")
    missing = [col for col in cols if col not in frame_df.columns]
    if missing:
        raise KeyError(f"frame_df missing columns to standardize: {missing}")

    train_df = frame_df.iloc[train_idx].copy()
    test_df = frame_df.iloc[test_idx].copy()

    for col in cols:
        tr_vals = pd.to_numeric(train_df[col], errors="raise").to_numpy(dtype=np.float64)
        te_vals = pd.to_numeric(test_df[col], errors="raise").to_numpy(dtype=np.float64)

        mean_val = float(np.mean(tr_vals))
        if not np.isfinite(mean_val):
            mean_val = 0.0
        std_val = float(np.std(tr_vals, ddof=0))
        if (not np.isfinite(std_val)) or std_val <= 0.0:
            std_val = 1.0

        train_df[col] = (tr_vals - mean_val) / std_val
        test_df[col] = (te_vals - mean_val) / std_val

    return train_df, test_df


_UNIX_HOME_PATH_RE = re.compile(r"/(?:home|Users)/[^\s'\":;,)\]>]+")
_WIN_USER_PATH_RE = re.compile(r"(?:[A-Za-z]:|/mnt/[A-Za-z])(?:\\|/)Users(?:\\|/)[^\s'\":;,)\]>]+")


def sanitize_error_text(text: str, project_root: Path | None = None) -> str:
    """Strip personal home directories and usernames, replacing repo paths with relative paths."""
    if not text:
        return ""

    out = text
    root = project_root if project_root is not None else Path(__file__).resolve().parents[2]
    root_candidates: list[str] = []
    for cand in (root, root.resolve()):
        if len(cand.parts) > 1:
            root_str = str(cand).rstrip("/\\")
            if root_str and root_str not in root_candidates:
                root_candidates.append(root_str)
    # Match longest path variant first (e.g. resolved path before symlink).
    root_candidates.sort(key=len, reverse=True)

    for root_str in root_candidates:
        pattern = re.compile(
            re.escape(root_str) + r"(?:[/\\]+(?P<rel>[^\s'\":;,)\]>]*)|(?=$|[\s'\":;,)\]>]))"
        )

        def _replace_repo_match(match: re.Match[str]) -> str:
            rel = match.group("rel")
            if rel:
                return rel.replace("\\", "/")
            return "<project_root>"

        out = pattern.sub(_replace_repo_match, out)

    home_dir = Path.home()
    home_str = str(home_dir).rstrip("/\\")
    if len(home_dir.parts) > 1 and home_str:
        home_re = re.compile(re.escape(home_str) + r"(?:[/\\][^\s'\":;,)\]>]*)?")
        out = home_re.sub("<path>", out)

    out = _UNIX_HOME_PATH_RE.sub("<path>", out)
    out = _WIN_USER_PATH_RE.sub("<path>", out)
    return out


def _anova_mom_components(
    values: np.ndarray,
    inv: np.ndarray,
    counts: np.ndarray,
    df_consumed: float,
) -> tuple[np.ndarray, float, float]:
    """Decompose 1-way cluster variance via ANOVA method of moments."""
    n_obs = len(values)
    n_clusters = len(counts)
    cluster_means = np.bincount(inv, weights=values, minlength=n_clusters) / counts
    e_within = values - cluster_means[inv]
    df_within = max(1.0, float(n_obs - n_clusters) - df_consumed)
    sigma2_within = max(0.0, float(np.sum(e_within**2) / df_within))

    if n_clusters > 1:
        grand_mean = float(np.mean(values))
        ss_between = float(np.sum(counts * (cluster_means - grand_mean) ** 2))
        n0 = float(n_obs - np.sum(counts**2) / n_obs)
        sigma2_between = (
            max(0.0, (ss_between - (n_clusters - 1) * sigma2_within) / n0) if n0 > 0.0 else 0.0
        )
    else:
        sigma2_between = 0.0
    return cluster_means, sigma2_within, sigma2_between


def fit_panel_within_ols(
    frame_df: pd.DataFrame,
    train_idx: np.ndarray,
    test_idx: np.ndarray,
    formula_cols: Sequence[str],
    cv_type: Literal["group", "subject"],
) -> tuple[np.ndarray, dict[str, float]]:
    """Fit within-cluster OLS with shrinkage BLUPs and MoM variance decomposition."""
    if cv_type == "group":
        seen_col, unseen_col = "subject_id", "group_id"
    elif cv_type == "subject":
        seen_col, unseen_col = "group_id", "subject_id"
    else:
        raise ValueError(f"Unsupported cv_type: {cv_type!r}")

    train_arr = np.asarray(train_idx, dtype=np.int64)
    test_arr = np.asarray(test_idx, dtype=np.int64)
    if train_arr.ndim != 1 or len(train_arr) == 0:
        raise ValueError("train_idx must be a non-empty 1D index array.")
    if test_arr.ndim != 1:
        raise ValueError("test_idx must be a 1D index array.")
    for col in ("y", "subject_id", "group_id"):
        if col not in frame_df.columns:
            raise KeyError(f"frame_df missing required column {col!r}")

    cols_list = list(formula_cols)
    train_df, test_df = standardize_fold_columns(frame_df, train_arr, test_arr, cols_list)

    y_tr = pd.to_numeric(train_df["y"], errors="raise").to_numpy(dtype=np.float64)
    y_te = pd.to_numeric(test_df["y"], errors="raise").to_numpy(dtype=np.float64)
    if not np.all(np.isfinite(y_tr)) or not np.all(np.isfinite(y_te)):
        raise ValueError("Target column 'y' must contain only finite values.")

    n_train = len(y_tr)
    n_test = len(y_te)
    if cols_list:
        X_tr = train_df.loc[:, cols_list].to_numpy(dtype=np.float64)
        X_te = test_df.loc[:, cols_list].to_numpy(dtype=np.float64)
        if not np.all(np.isfinite(X_tr)) or not np.all(np.isfinite(X_te)):
            raise ValueError("Predictor columns must contain only finite values.")
    else:
        X_tr = np.empty((n_train, 0), dtype=np.float64)
        X_te = np.empty((n_test, 0), dtype=np.float64)

    seen_tr = train_df[seen_col].astype(str).to_numpy()
    seen_te = test_df[seen_col].astype(str).to_numpy()
    unseen_tr = train_df[unseen_col].astype(str).to_numpy()

    seen_unique, seen_inv = np.unique(seen_tr, return_inverse=True)
    n_seen = len(seen_unique)
    seen_counts = np.bincount(seen_inv, minlength=n_seen).astype(np.float64)

    if cols_list:
        y_seen_mean = np.bincount(seen_inv, weights=y_tr, minlength=n_seen) / seen_counts
        X_seen_mean = np.column_stack(
            [
                np.bincount(seen_inv, weights=X_tr[:, j], minlength=n_seen) / seen_counts
                for j in range(X_tr.shape[1])
            ]
        )
        y_dm = y_tr - y_seen_mean[seen_inv]
        X_dm = X_tr - X_seen_mean[seen_inv]
        beta, _, rank_val, _ = np.linalg.lstsq(X_dm, y_dm, rcond=None)
        rank = int(rank_val)
        raw_res = y_tr - X_tr @ beta
    else:
        beta = np.empty(0, dtype=np.float64)
        rank = 0
        raw_res = y_tr.copy()

    r_seen_mean, sigma2_within_seen, sigma2_u = _anova_mom_components(
        raw_res, seen_inv, seen_counts, df_consumed=float(rank)
    )
    denom_seen = seen_counts * sigma2_u + sigma2_within_seen
    if np.any(denom_seen > 0.0):
        safe_denom = np.where(denom_seen > 0.0, denom_seen, 1.0)
        gls_weights = np.where(denom_seen > 0.0, seen_counts / safe_denom, 0.0)
        beta_0 = float(np.sum(gls_weights * r_seen_mean) / np.sum(gls_weights))
        lambdas = np.where(denom_seen > 0.0, (seen_counts * sigma2_u) / safe_denom, 0.0)
    else:
        beta_0 = float(np.mean(raw_res))
        lambdas = np.zeros(n_seen, dtype=np.float64)

    u_hat = lambdas * (r_seen_mean - beta_0)
    rem_res = raw_res - beta_0 - u_hat[seen_inv]

    unseen_unique, unseen_inv = np.unique(unseen_tr, return_inverse=True)
    unseen_counts = np.bincount(unseen_inv, minlength=len(unseen_unique)).astype(np.float64)
    df_u_eff = max(0.0, float(np.sum(lambdas)) - 1.0)
    _, sigma2_resid, sigma2_unseen = _anova_mom_components(
        rem_res, unseen_inv, unseen_counts, df_consumed=float(rank) + df_u_eff
    )

    u_map = dict(zip(seen_unique.tolist(), u_hat.tolist(), strict=True))
    u_test = np.array([u_map.get(label, 0.0) for label in seen_te], dtype=np.float64)
    fixed_te = X_te @ beta if cols_list else np.zeros(n_test, dtype=np.float64)
    y_hat = beta_0 + fixed_te + u_test

    sigma2_pred = max(sigma2_resid + sigma2_unseen, 1e-12)
    obs_ll = np.asarray(
        -0.5 * np.log(2.0 * np.pi * sigma2_pred) - 0.5 * ((y_te - y_hat) ** 2) / sigma2_pred,
        dtype=np.float64,
    )

    sum_ll = float(np.sum(obs_ll)) if n_test > 0 else 0.0
    mean_ll = float(np.mean(obs_ll)) if n_test > 0 else float("nan")
    stats: dict[str, float] = {
        "mean_loglik": mean_ll,
        "sum_loglik": sum_ll,
        "sigma_resid": float(np.sqrt(sigma2_resid)),
        "sigma_unseen": float(np.sqrt(sigma2_unseen)),
        "n_train": float(n_train),
        "n_test": float(n_test),
    }
    return obs_ll, stats


def _aggregate_cluster_diffs(
    diffs: np.ndarray,
    clusters: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Sum observation-level differences and counts by unique cluster labels."""
    diffs_arr = np.asarray(diffs, dtype=np.float64)
    clusters_arr = np.asarray(clusters)
    if diffs_arr.ndim != 1 or clusters_arr.ndim != 1:
        raise ValueError("diffs and clusters must be 1D arrays.")
    if len(diffs_arr) != len(clusters_arr):
        raise ValueError(
            f"diffs and clusters length mismatch: {len(diffs_arr)} vs {len(clusters_arr)}"
        )
    if len(diffs_arr) == 0:
        raise ValueError("diffs and clusters must not be empty.")
    if not np.all(np.isfinite(diffs_arr)):
        raise ValueError("diffs must contain only finite values.")
    if pd.isna(clusters_arr).any():
        raise ValueError("clusters must not contain missing values.")

    cluster_labels = clusters_arr.astype(str)
    unique_clusters, inv = np.unique(cluster_labels, return_inverse=True)
    n_clusters = len(unique_clusters)
    cluster_sums = np.bincount(inv, weights=diffs_arr, minlength=n_clusters).astype(np.float64)
    cluster_counts = np.bincount(inv, minlength=n_clusters).astype(np.float64)
    return cluster_sums, cluster_counts


def cluster_bootstrap_delta(
    diffs: np.ndarray,
    clusters: np.ndarray,
    n_boot: int = 2000,
    seed: int = 42,
) -> dict[str, float]:
    """Compute paired cluster-bootstrap 95% CI weighted by cluster observation counts."""
    if n_boot < 1:
        raise ValueError(f"n_boot must be >= 1, got {n_boot}")
    cluster_sums, cluster_counts = _aggregate_cluster_diffs(diffs, clusters)
    total_obs = float(np.sum(cluster_counts))
    observed_mean = float(np.sum(cluster_sums) / total_obs)
    n_clusters = len(cluster_sums)

    if n_clusters == 1:
        return {
            "mean": observed_mean,
            "boot_ci_low": observed_mean,
            "boot_ci_high": observed_mean,
            "boot_sd": 0.0,
            "boot_ci90_low": observed_mean,
            "boot_ci90_high": observed_mean,
        }

    rng = np.random.default_rng(seed)
    batch_size = max(1, min(n_boot, 2_000_000 // max(1, n_clusters)))
    boot_means = np.empty(n_boot, dtype=np.float64)
    pos = 0
    while pos < n_boot:
        cur = min(batch_size, n_boot - pos)
        sample_idx = rng.integers(0, n_clusters, size=(cur, n_clusters))
        sum_draws = np.sum(cluster_sums[sample_idx], axis=1)
        count_draws = np.sum(cluster_counts[sample_idx], axis=1)
        boot_means[pos : pos + cur] = sum_draws / count_draws
        pos += cur

    ci_low, ci_high = np.quantile(boot_means, [0.025, 0.975])
    ci90_low, ci90_high = np.quantile(boot_means, [0.05, 0.95])
    return {
        "mean": observed_mean,
        "boot_ci_low": float(ci_low),
        "boot_ci_high": float(ci_high),
        "boot_sd": float(np.std(boot_means, ddof=1)) if n_boot > 1 else float("nan"),
        "boot_ci90_low": float(ci90_low),
        "boot_ci90_high": float(ci90_high),
    }


def cluster_permutation_pvalue(
    diffs: np.ndarray,
    clusters: np.ndarray,
    n_perm: int = 5000,
    seed: int = 42,
) -> float:
    """Compute two-sided paired Rademacher cluster sign-flip permutation p-value."""
    if n_perm < 1:
        raise ValueError(f"n_perm must be >= 1, got {n_perm}")
    cluster_sums, cluster_counts = _aggregate_cluster_diffs(diffs, clusters)
    total_obs = float(np.sum(cluster_counts))
    obs_abs = abs(float(np.sum(cluster_sums)) / total_obs)
    n_clusters = len(cluster_sums)

    if n_clusters == 1 or obs_abs == 0.0:
        return 1.0

    rng = np.random.default_rng(seed)
    tol = 1e-12 * obs_abs
    batch_size = max(1, min(n_perm, 2_000_000 // max(1, n_clusters)))
    hits = 0
    pos = 0
    while pos < n_perm:
        cur = min(batch_size, n_perm - pos)
        signs = rng.integers(0, 2, size=(cur, n_clusters), dtype=np.int8) * 2.0 - 1.0
        perm_abs = np.abs((signs @ cluster_sums) / total_obs)
        hits += int(np.sum(perm_abs >= obs_abs - tol))
        pos += cur

    return float((hits + 1) / (n_perm + 1))


_JOB_FOLD_SUFFIX_RE = re.compile(r"_f(\d+)$")
_RANDOM_SLOPE_RE = re.compile(r"\(([^()]+)\|([^()]+)\)")
_STAGE_DISPLAY: dict[str, str] = {
    "base": "Base",
    "sft": "SFT",
    "dpo": "DPO",
    "rlvr": "RLVR",
}


def _write_bytes_atomic(target_path: Path, payload: bytes) -> str:
    target_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = target_path.with_name(target_path.name + ".tmp")
    tmp_path.unlink(missing_ok=True)
    try:
        tmp_path.write_bytes(payload)
        os.replace(tmp_path, target_path)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise
    return sha256_file(target_path)


def _write_text_atomic(target_path: Path, text: str) -> str:
    return _write_bytes_atomic(target_path, text.encode("utf-8"))


def resolve_julia_bin(julia_bin: str = "julia") -> str:
    """Resolve the Julia executable via PATH or ``~/.juliaup/bin/julia``, failing fast."""
    resolved = shutil.which(julia_bin)
    if resolved is not None:
        return resolved

    if julia_bin == "julia":
        juliaup_cand = Path.home() / ".juliaup" / "bin" / "julia"
        if juliaup_cand.is_file() and os.access(juliaup_cand, os.X_OK):
            return str(juliaup_cand)

    raise FileNotFoundError(
        f"Julia executable {julia_bin!r} was not found on PATH. "
        "Install Julia >= 1.11 (e.g. via juliaup) and instantiate julia_env."
    )


def _normalize_random_spec(random_spec: str, std_cols: Sequence[str]) -> str:
    """Ensure random-slope predictor names match z-scored fold columns when applicable."""
    std_set = set(std_cols)

    def _rewrite_clause(match: re.Match[str]) -> str:
        lhs_raw = match.group(1)
        rhs_raw = match.group(2)
        if "|" in lhs_raw:
            sep = "||"
            lhs_raw = lhs_raw.rstrip("|").strip()
        else:
            sep = "|"
        tokens = [tok.strip() for tok in lhs_raw.split("+") if tok.strip()]
        mapped = [
            f"z_{tok}" if (tok in std_set and not tok.startswith("z_")) else tok
            for tok in tokens
        ]
        return f"({' + '.join(mapped)} {sep} {rhs_raw.strip()})"

    return _RANDOM_SLOPE_RE.sub(_rewrite_clause, random_spec)


def build_model_jobs(
    frame_df: pd.DataFrame,
    splits: Sequence[tuple[np.ndarray, np.ndarray, str]],
    model_specs: Sequence[dict[str, object]],
    cv_type: Literal["group", "subject"],
) -> tuple[pd.DataFrame, list[dict[str, object]]]:
    """Attach deterministic ``fold_id`` to ``frame_df`` and expand ``model_specs`` per fold."""
    if cv_type not in ("group", "subject"):
        raise ValueError(f"Unsupported cv_type: {cv_type!r}")
    if frame_df.empty:
        raise ValueError("frame_df must not be empty.")
    if not splits:
        raise ValueError("splits must not be empty.")
    for req_col in ("subject_id", "group_id", "y"):
        if req_col not in frame_df.columns:
            raise KeyError(f"frame_df missing required column {req_col!r}")

    fold_frame = frame_df.copy()
    n_rows = len(fold_frame)
    fold_ids = np.full(n_rows, -1, dtype=np.int32)

    for fold_idx, (_tr_idx, te_idx, _label) in enumerate(splits):
        te_arr = np.asarray(te_idx, dtype=np.int64)
        if te_arr.ndim != 1 or len(te_arr) == 0:
            raise ValueError(f"Split {fold_idx} has invalid or empty test_idx.")
        if np.any((te_arr < 0) | (te_arr >= n_rows)):
            raise IndexError(f"Split {fold_idx} test_idx out of bounds for frame_df ({n_rows}).")
        if np.any(fold_ids[te_arr] != -1):
            raise ValueError(f"Split {fold_idx} test_idx overlaps an earlier fold.")
        fold_ids[te_arr] = np.int32(fold_idx)

    if np.any(fold_ids < 0):
        raise ValueError("CV splits do not partition all rows of frame_df.")

    fold_frame["fold_id"] = pd.Series(fold_ids, index=fold_frame.index, dtype="int32")
    if "row_uid" not in fold_frame.columns:
        fold_frame["row_uid"] = np.arange(n_rows, dtype=np.int64)
    else:
        fold_frame["row_uid"] = pd.to_numeric(
            fold_frame["row_uid"], errors="raise"
        ).astype(np.int64)
        if not fold_frame["row_uid"].is_unique:
            raise ValueError("frame_df['row_uid'] must contain unique identifiers.")

    jobs: list[dict[str, object]] = []
    for spec in model_specs:
        if "model_code" not in spec:
            raise KeyError("Each model_spec must specify 'model_code'.")
        model_code = str(spec["model_code"])
        job_prefix = str(spec.get("job_prefix", model_code))
        family = str(spec.get("family", "gaussian"))
        if family not in ("gaussian", "binomial"):
            raise ValueError(f"Unsupported model family {family!r} in {model_code!r}")

        raw_fixed = spec.get("fixed_cols", [])
        if not isinstance(raw_fixed, Sequence) or isinstance(raw_fixed, (str, bytes)):
            raise TypeError(f"fixed_cols must be a sequence for {model_code!r}")
        fixed_cols = [str(c) for c in raw_fixed]

        raw_quad = spec.get("quad_cols", [])
        if not isinstance(raw_quad, Sequence) or isinstance(raw_quad, (str, bytes)):
            raise TypeError(f"quad_cols must be a sequence for {model_code!r}")
        quad_cols = [str(c) for c in raw_quad]

        for col in (*fixed_cols, *quad_cols):
            if col not in fold_frame.columns:
                raise KeyError(f"frame_df missing predictor column {col!r} for {model_code!r}")

        raw_std = spec.get("standardize_cols")
        if raw_std is not None:
            if not isinstance(raw_std, Sequence) or isinstance(raw_std, (str, bytes)):
                raise TypeError(f"standardize_cols must be a sequence for {model_code!r}")
            std_cols = list(dict.fromkeys(str(c) for c in raw_std))
        else:
            std_cols = []
            for col in (*fixed_cols, *quad_cols):
                if col == "prev1_skipped" or pd.api.types.is_bool_dtype(fold_frame[col]):
                    continue
                if col not in std_cols:
                    std_cols.append(col)
        for qcol in quad_cols:
            if qcol not in std_cols:
                std_cols.append(qcol)
        for col in std_cols:
            if col not in fold_frame.columns:
                raise KeyError(f"frame_df missing standardize_cols entry {col!r}")

        raw_random = spec.get("random_spec")
        if raw_random is None or str(raw_random).strip() == "":
            if model_code == "M1_rs" and cv_type == "group":
                random_spec = "(1 + z_surp | subject_id) + (1 | group_id)"
            else:
                random_spec = "(1 | subject_id) + (1 | group_id)"
        else:
            random_spec = _normalize_random_spec(str(raw_random), std_cols)

        for fold_id in range(len(splits)):
            jobs.append(
                {
                    "job_id": f"{job_prefix}_f{fold_id}",
                    "model_code": model_code,
                    "fixed_cols": list(fixed_cols),
                    "quad_cols": list(quad_cols),
                    "random_spec": random_spec,
                    "family": family,
                    "cv_type": cv_type,
                    "fold_col": "fold_id",
                    "test_fold": int(fold_id),
                    "standardize_cols": list(std_cols),
                }
            )

    return fold_frame, jobs


def _frame_to_arrow_bytes(frame_df: pd.DataFrame) -> bytes:
    """Serialize ``frame_df`` deterministically to Arrow IPC file bytes."""
    clean = frame_df.reset_index(drop=True)
    arrays: list[pa.Array] = []
    fields: list[pa.Field] = []
    for col in clean.columns:
        ser = clean[col]
        if col == "row_uid":
            arr = pa.array(
                pd.to_numeric(ser, errors="raise").to_numpy(dtype=np.int64),
                type=pa.int64(),
            )
        elif col == "fold_id":
            arr = pa.array(
                pd.to_numeric(ser, errors="raise").to_numpy(dtype=np.int32),
                type=pa.int32(),
            )
        elif col == "y":
            arr = pa.array(
                pd.to_numeric(ser, errors="raise").to_numpy(dtype=np.float64),
                type=pa.float64(),
            )
        elif pd.api.types.is_bool_dtype(ser):
            arr = pa.array(ser.astype(bool).tolist(), type=pa.bool_())
        elif pd.api.types.is_string_dtype(ser) or ser.dtype == object:
            vals = [None if pd.isna(v) else str(v) for v in ser.tolist()]
            arr = pa.array(vals, type=pa.string())
        elif pd.api.types.is_integer_dtype(ser):
            arr = pa.array(ser.tolist(), type=pa.int64())
        else:
            arr = pa.array(
                pd.to_numeric(ser, errors="coerce").to_numpy(dtype=np.float64),
                type=pa.float64(),
            )
        arrays.append(arr)
        fields.append(pa.field(str(col), arr.type))

    table = pa.Table.from_arrays(arrays, schema=pa.schema(fields))
    sink = pa.BufferOutputStream()
    with ipc.new_file(sink, table.schema) as writer:
        writer.write_table(table)
    return sink.getvalue().to_pybytes()


def _infer_run_metadata(frame_df: pd.DataFrame, work_dir: Path) -> dict[str, str]:
    corpus = "unknown"
    if "corpus" in frame_df.columns:
        vals = [str(v) for v in frame_df["corpus"].dropna().unique().tolist() if str(v) != ""]
        if vals:
            corpus = vals[0]
    family = "unknown"
    stage = "unknown"
    variant = "unknown"
    parts = work_dir.name.split("__")
    if len(parts) == 5:
        _, part_corpus, family, stage, variant = parts
        if corpus == "unknown" and part_corpus:
            corpus = part_corpus
    return {
        "run_key": sanitize_error_text(work_dir.name),
        "corpus": sanitize_error_text(corpus),
        "family": sanitize_error_text(family),
        "stage": sanitize_error_text(stage),
        "variant": sanitize_error_text(variant),
    }


def _to_float_or_nan(val: Any) -> float:
    if val is None or isinstance(val, bool):
        return float("nan")
    try:
        return float(val)
    except (TypeError, ValueError):
        return float("nan")


def _normalize_job_results(
    raw_records: Sequence[dict[str, Any]],
    jobs: Sequence[dict[str, object]],
) -> tuple[list[dict[str, Any]], bool]:
    """Sanitize ``error_msg`` fields and normalize missing metadata from ``jobs``."""
    job_meta = {str(j["job_id"]): j for j in jobs}
    sanitized_records: list[dict[str, Any]] = []
    changed = False

    for rec in raw_records:
        item = dict(rec)
        job_id = str(item.get("job_id", ""))
        raw_err = item.get("error_msg", "")
        raw_err_str = "" if raw_err is None else str(raw_err)
        clean_err = sanitize_error_text(raw_err_str)
        if clean_err != raw_err_str:
            item["error_msg"] = clean_err
            changed = True
        else:
            item["error_msg"] = clean_err

        if job_id in job_meta:
            meta = job_meta[job_id]
            raw_fold = meta["test_fold"]
            if isinstance(raw_fold, (int, np.integer)):
                item.setdefault("fold_id", int(raw_fold))
            item.setdefault("model_code", str(meta["model_code"]))
            item.setdefault("cv_type", str(meta["cv_type"]))
        sanitized_records.append(item)
    return sanitized_records, changed


def _results_records_to_df(records: Sequence[dict[str, Any]]) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for rec in records:
        job_id = str(rec.get("job_id", ""))
        fold_raw = rec.get("fold_id")
        if fold_raw is None:
            match = _JOB_FOLD_SUFFIX_RE.search(job_id)
            fold_id = int(match.group(1)) if match else -1
        else:
            fold_id = int(fold_raw)
        rows.append(
            {
                "job_id": job_id,
                "fold_id": fold_id,
                "model_code": str(rec.get("model_code", "")),
                "cv_type": str(rec.get("cv_type", "group")),
                "converged": bool(rec.get("converged", False)),
                "is_singular": bool(rec.get("is_singular", False)),
                "n_train": int(rec.get("n_train", 0) or 0),
                "n_test": int(rec.get("n_test", 0) or 0),
                "mean_loglik": _to_float_or_nan(rec.get("mean_loglik")),
                "sum_loglik": _to_float_or_nan(rec.get("sum_loglik")),
                "sigma_resid": _to_float_or_nan(rec.get("sigma_resid")),
                "sigma_unseen": _to_float_or_nan(rec.get("sigma_unseen")),
                "variance_components": rec.get("variance_components") or {},
                "fixed_effects": rec.get("fixed_effects") or {},
                "elapsed_sec": _to_float_or_nan(rec.get("elapsed_sec")),
                "error_msg": str(rec.get("error_msg", "")),
            }
        )
    return pd.DataFrame(rows)


def _read_obs_arrow(obs_path: Path) -> pd.DataFrame:
    with ipc.open_file(obs_path) as reader:
        obs_df = reader.read_all().to_pandas()
    required = {"row_uid", "job_id", "loglik"}
    missing = required - set(obs_df.columns)
    if missing:
        raise ValueError(f"obs_loglik.arrow missing columns: {sorted(missing)}")
    obs_df["row_uid"] = pd.to_numeric(obs_df["row_uid"], errors="raise").astype(np.int64)
    obs_df["job_id"] = obs_df["job_id"].astype(str)
    obs_df["loglik"] = pd.to_numeric(obs_df["loglik"], errors="coerce").astype(np.float64)
    return obs_df


def _worker_sha256() -> str:
    """SHA-256 over the Julia worker script and its pinned environment files."""
    julia_dir = Path(__file__).resolve().parent / "julia"
    env_dir = Path(__file__).resolve().parents[2] / "julia_env"
    digest = hashlib.sha256()
    for path in (julia_dir / "fit_lme.jl", env_dir / "Project.toml", env_dir / "Manifest.toml"):
        digest.update(path.read_bytes() if path.is_file() else b"<missing>")
        digest.update(b"\0")
    return digest.hexdigest()


def _is_valid_julia_batch_cache(
    manifest_path: Path,
    results_path: Path,
    obs_path: Path,
    frame_sha: str,
    jobs_sha: str,
    jobs: Sequence[dict[str, object]],
    worker_sha: str,
) -> bool:
    if not (manifest_path.is_file() and results_path.is_file() and obs_path.is_file()):
        return False

    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError):
        return False
    if not isinstance(manifest, dict):
        return False

    if manifest.get("frame_sha256") != frame_sha:
        return False
    if manifest.get("jobs_sha256") != jobs_sha:
        return False
    if manifest.get("n_jobs") != len(jobs):
        return False
    if "worker_sha256" in manifest:
        if manifest["worker_sha256"] != worker_sha:
            return False
    else:
        logger.warning(
            "Legacy manifest without worker_sha256 reused unverified: %s", manifest_path.parent.name
        )

    try:
        actual_obs_sha = sha256_file(obs_path)
        actual_res_sha = sha256_file(results_path)
    except OSError:
        return False

    if manifest.get("sha256") != actual_obs_sha:
        return False
    if manifest.get("job_results_sha256") != actual_res_sha:
        return False

    try:
        obs_df = _read_obs_arrow(obs_path)
        if manifest.get("n_rows") != int(len(obs_df)):
            return False
        raw_results = json.loads(results_path.read_text(encoding="utf-8"))
    except Exception:
        return False

    if not isinstance(raw_results, list):
        return False
    found_ids = {str(r.get("job_id", "")) for r in raw_results if isinstance(r, dict)}
    expected_ids = {str(j["job_id"]) for j in jobs}
    return expected_ids.issubset(found_ids)


def run_julia_batch(
    frame_df: pd.DataFrame,
    jobs: Sequence[dict[str, object]],
    work_dir: Path,
    julia_bin: str = "julia",
    force: bool = False,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Run the stateless Julia ``MixedModels.jl`` batch worker with SHA-256 resume caching."""
    if not jobs:
        raise ValueError("jobs must not be empty.")

    work_dir = Path(work_dir)
    frame_path = work_dir / "frame.arrow"
    jobs_path = work_dir / "jobs.json"
    results_path = work_dir / "job_results.json"
    obs_path = work_dir / "obs_loglik.arrow"
    manifest_path = work_dir / "run.manifest.json"

    frame_bytes = _frame_to_arrow_bytes(frame_df)
    frame_sha = hashlib.sha256(frame_bytes).hexdigest()
    jobs_text = json.dumps(list(jobs), indent=2, sort_keys=False) + "\n"
    jobs_bytes = jobs_text.encode("utf-8")
    jobs_sha = hashlib.sha256(jobs_bytes).hexdigest()

    worker_sha = _worker_sha256()

    if not force and _is_valid_julia_batch_cache(
        manifest_path=manifest_path,
        results_path=results_path,
        obs_path=obs_path,
        frame_sha=frame_sha,
        jobs_sha=jobs_sha,
        jobs=jobs,
        worker_sha=worker_sha,
    ):
        raw_cached = json.loads(results_path.read_text(encoding="utf-8"))
        norm_cached, _ = _normalize_job_results(raw_cached, jobs)
        return _results_records_to_df(norm_cached), _read_obs_arrow(obs_path)

    resolved_julia = resolve_julia_bin(julia_bin)
    project_root = Path(__file__).resolve().parents[2]
    julia_env_dir = project_root / "julia_env"
    script_path = Path(__file__).resolve().parent / "julia" / "fit_lme.jl"

    work_dir.mkdir(parents=True, exist_ok=True)
    _write_bytes_atomic(frame_path, frame_bytes)
    _write_bytes_atomic(jobs_path, jobs_bytes)

    cmd = [
        resolved_julia,
        f"--project={julia_env_dir}",
        "-t",
        "auto",
        str(script_path),
        "--data",
        str(frame_path),
        "--jobs",
        str(jobs_path),
        "--out-dir",
        str(work_dir),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        err_detail = sanitize_error_text(
            f"stderr: {proc.stderr.strip()} | stdout: {proc.stdout.strip()}"
        )
        raise RuntimeError(
            f"Julia fit_lme.jl batch failed with exit code {proc.returncode}: {err_detail}"
        )

    if not results_path.is_file() or not obs_path.is_file():
        raise RuntimeError(
            "Julia fit_lme.jl completed without producing job_results.json and obs_loglik.arrow."
        )

    raw_results = json.loads(results_path.read_text(encoding="utf-8"))
    if not isinstance(raw_results, list):
        raise ValueError("job_results.json must contain a JSON array.")
    norm_results, changed = _normalize_job_results(raw_results, jobs)
    if changed:
        res_sha = _write_text_atomic(
            results_path, json.dumps(norm_results, indent=2, sort_keys=False) + "\n"
        )
    else:
        res_sha = sha256_file(results_path)

    obs_df = _read_obs_arrow(obs_path)
    obs_sha = sha256_file(obs_path)

    meta = _infer_run_metadata(frame_df, work_dir)
    manifest: dict[str, object] = {
        "run_key": meta["run_key"],
        "corpus": meta["corpus"],
        "family": meta["family"],
        "stage": meta["stage"],
        "variant": meta["variant"],
        "sha256": obs_sha,
        "obs_loglik_sha256": obs_sha,
        "job_results_sha256": res_sha,
        "jobs_sha256": jobs_sha,
        "frame_sha256": frame_sha,
        "worker_sha256": worker_sha,
        "n_rows": int(len(obs_df)),
        "n_jobs": int(len(jobs)),
        "created_utc": datetime.now(UTC).isoformat(),
    }
    _write_text_atomic(manifest_path, json.dumps(manifest, indent=2, sort_keys=False) + "\n")
    return _results_records_to_df(norm_results), obs_df


def _select_jobs_by_prefix(results_df: pd.DataFrame, prefix: str) -> pd.DataFrame:
    job_ids = results_df["job_id"].astype(str)
    if prefix.endswith("_f"):
        pat = re.compile(rf"^{re.escape(prefix)}\d+$")
    elif prefix.endswith("_"):
        pat = re.compile(rf"^{re.escape(prefix)}f?\d+$")
    else:
        pat = re.compile(rf"^{re.escape(prefix)}(?:_f\d+|_fold_?\d+|_\d+)?$")
    mask = job_ids.str.match(pat)
    return results_df.loc[mask].copy()


def _extract_fold_id(row: pd.Series) -> int:
    if "fold_id" in row.index and not pd.isna(row["fold_id"]):
        fold_val = int(row["fold_id"])
        if fold_val >= 0:
            return fold_val
    match = _JOB_FOLD_SUFFIX_RE.search(str(row["job_id"]))
    if match is not None:
        return int(match.group(1))
    raise ValueError(f"Unable to determine fold_id for job {row['job_id']!r}")


def extract_valid_m1_m0_obs(
    frame_df: pd.DataFrame,
    results_df: pd.DataFrame,
    obs_ll_df: pd.DataFrame,
) -> tuple[pd.DataFrame, set[int], set[int], set[int]]:
    """Return valid per-observation M1-M0 diffs keyed by (subject_id, text_id, word_id)."""
    m1_df = _select_jobs_by_prefix(results_df, "M1")
    m0_df = _select_jobs_by_prefix(results_df, "M0")
    m1_by_fold = {_extract_fold_id(row): row for _, row in m1_df.iterrows()}
    m0_by_fold = {_extract_fold_id(row): row for _, row in m0_df.iterrows()}
    all_folds = set(m1_by_fold.keys()) | set(m0_by_fold.keys())
    obs_job_ids = obs_ll_df["job_id"].astype(str)

    valid_folds: set[int] = set()
    singular_folds: set[int] = set()
    valid_m1_jobs: list[str] = []
    valid_m0_jobs: list[str] = []

    for fold_id in sorted(all_folds):
        r1 = m1_by_fold.get(fold_id)
        r0 = m0_by_fold.get(fold_id)
        if r1 is None or r0 is None:
            continue
        j1 = str(r1["job_id"])
        j0 = str(r0["job_id"])
        ok1 = bool(r1.get("converged", False)) and np.isfinite(
            _to_float_or_nan(r1.get("mean_loglik"))
        )
        ok0 = bool(r0.get("converged", False)) and np.isfinite(
            _to_float_or_nan(r0.get("mean_loglik"))
        )
        o1 = obs_ll_df.loc[obs_job_ids == j1, "loglik"]
        o0 = obs_ll_df.loc[obs_job_ids == j0, "loglik"]
        if (
            ok1
            and ok0
            and not o1.empty
            and not o0.empty
            and np.all(np.isfinite(o1.to_numpy(dtype=np.float64)))
            and np.all(np.isfinite(o0.to_numpy(dtype=np.float64)))
        ):
            valid_folds.add(fold_id)
            valid_m1_jobs.append(j1)
            valid_m0_jobs.append(j0)
            if bool(r1.get("is_singular", False)) or bool(r0.get("is_singular", False)):
                singular_folds.add(fold_id)

    if not valid_folds:
        empty = pd.DataFrame(
            columns=["subject_id", "text_id", "word_id", "group_id", "d_i"]
        )
        return empty, all_folds, valid_folds, singular_folds

    m1_obs = obs_ll_df.loc[obs_job_ids.isin(valid_m1_jobs), ["row_uid", "loglik"]].rename(
        columns={"loglik": "ll_m1"}
    )
    m0_obs = obs_ll_df.loc[obs_job_ids.isin(valid_m0_jobs), ["row_uid", "loglik"]].rename(
        columns={"loglik": "ll_m0"}
    )
    keys = pd.DataFrame(
        {
            "row_uid": frame_df["row_uid"].astype(np.int64),
            "subject_id": frame_df["subject_id"].astype(str),
            "text_id": frame_df["text_id"].astype(str),
            "word_id": frame_df["word_id"].astype(np.int32),
            "group_id": frame_df["group_id"].astype(str),
            "_pos": np.arange(len(frame_df), dtype=np.int64),
        }
    )
    paired = (
        keys.merge(m0_obs, on="row_uid", how="inner", sort=False)
        .merge(m1_obs, on="row_uid", how="inner", sort=False)
        .sort_values("_pos", kind="mergesort")
        .reset_index(drop=True)
    )
    paired["d_i"] = paired["ll_m1"].to_numpy(dtype=np.float64) - paired["ll_m0"].to_numpy(
        dtype=np.float64
    )
    return (
        paired.loc[:, ["subject_id", "text_id", "word_id", "group_id", "d_i"]],
        all_folds,
        valid_folds,
        singular_folds,
    )


def aggregate_comparison(
    family: FamilyName,
    stage: StageName,
    corpus: CorpusName,
    modality: Literal["eye_tracking", "spr"],
    cv_type: Literal["group", "subject"],
    variant: str,
    contrast_name: str,
    frame_df: pd.DataFrame,
    results_df: pd.DataFrame,
    obs_ll_df: pd.DataFrame,
    alt_job_prefix: str,
    base_job_prefix: str,
    base_stage_diffs: np.ndarray | None = None,
) -> tuple[ComparisonResult, np.ndarray]:
    """Aggregate out-of-sample log-likelihood contrasts, excluding failed folds safely."""
    if cv_type not in ("group", "subject"):
        raise ValueError(f"Unsupported cv_type: {cv_type!r}")
    cluster_col = "group_id" if cv_type == "group" else "subject_id"
    if "row_uid" not in frame_df.columns or cluster_col not in frame_df.columns:
        raise KeyError(f"frame_df must contain 'row_uid' and {cluster_col!r}")

    alt_df = _select_jobs_by_prefix(results_df, alt_job_prefix)
    base_df = _select_jobs_by_prefix(results_df, base_job_prefix)
    if alt_df.empty:
        raise ValueError(f"No jobs found matching alt_job_prefix={alt_job_prefix!r}")
    if base_df.empty:
        raise ValueError(f"No jobs found matching base_job_prefix={base_job_prefix!r}")

    alt_by_fold = {_extract_fold_id(row): row for _, row in alt_df.iterrows()}
    base_by_fold = {_extract_fold_id(row): row for _, row in base_df.iterrows()}
    all_folds = sorted(set(alt_by_fold.keys()) | set(base_by_fold.keys()))

    obs_job_ids = obs_ll_df["job_id"].astype(str)
    valid_alt_jobs: list[str] = []
    valid_base_jobs: list[str] = []
    n_failed_folds = 0
    n_singular_folds = 0

    for fold_id in all_folds:
        alt_row = alt_by_fold.get(fold_id)
        base_row = base_by_fold.get(fold_id)
        if alt_row is None or base_row is None:
            n_failed_folds += 1
            continue

        alt_job_id = str(alt_row["job_id"])
        base_job_id = str(base_row["job_id"])
        alt_ok = bool(alt_row.get("converged", False)) and np.isfinite(
            _to_float_or_nan(alt_row.get("mean_loglik"))
        )
        base_ok = bool(base_row.get("converged", False)) and np.isfinite(
            _to_float_or_nan(base_row.get("mean_loglik"))
        )

        alt_obs_fold = obs_ll_df.loc[obs_job_ids == alt_job_id, "loglik"]
        base_obs_fold = obs_ll_df.loc[obs_job_ids == base_job_id, "loglik"]
        obs_ok = (
            (not alt_obs_fold.empty)
            and (not base_obs_fold.empty)
            and np.all(np.isfinite(alt_obs_fold.to_numpy(dtype=np.float64)))
            and np.all(np.isfinite(base_obs_fold.to_numpy(dtype=np.float64)))
        )

        if not (alt_ok and base_ok and obs_ok):
            n_failed_folds += 1
            continue

        if bool(alt_row.get("is_singular", False)) or bool(base_row.get("is_singular", False)):
            n_singular_folds += 1

        valid_alt_jobs.append(alt_job_id)
        valid_base_jobs.append(base_job_id)

    n_folds = len(all_folds)
    if not valid_alt_jobs:
        comp_empty = ComparisonResult(
            family=family,
            stage=stage,
            corpus=corpus,
            modality=modality,
            cv_type=cv_type,
            variant=variant,
            contrast_name=contrast_name,
            n_obs=0,
            n_groups=0,
            n_folds=n_folds,
            n_failed_folds=n_failed_folds,
            n_singular_folds=n_singular_folds,
            mean_ll_base_model=float("nan"),
            mean_ll_alt_model=float("nan"),
            mean_delta_ll=float("nan"),
            sum_delta_ll=float("nan"),
            boot_ci_low=float("nan"),
            boot_ci_high=float("nan"),
            p_perm=float("nan"),
        )
        return comp_empty, np.empty(0, dtype=np.float64)

    alt_obs = obs_ll_df.loc[
        obs_job_ids.isin(valid_alt_jobs), ["row_uid", "loglik"]
    ].rename(columns={"loglik": "alt_ll"})
    base_obs = obs_ll_df.loc[
        obs_job_ids.isin(valid_base_jobs), ["row_uid", "loglik"]
    ].rename(columns={"loglik": "base_ll"})

    if alt_obs["row_uid"].duplicated().any() or base_obs["row_uid"].duplicated().any():
        raise ValueError("Duplicate row_uid entries found within obs_loglik for valid folds.")

    frame_lookup = pd.DataFrame(
        {
            "row_uid": pd.to_numeric(frame_df["row_uid"], errors="raise").to_numpy(dtype=np.int64),
            "_frame_pos": np.arange(len(frame_df), dtype=np.int64),
            "_cluster": frame_df[cluster_col].astype(str).to_numpy(),
        }
    )
    paired = (
        frame_lookup.merge(base_obs, on="row_uid", how="inner", sort=False)
        .merge(alt_obs, on="row_uid", how="inner", sort=False)
        .sort_values("_frame_pos", kind="mergesort")
        .reset_index(drop=True)
    )
    if paired.empty:
        raise ValueError("No overlapping row_uid observations between base and alt obs_loglik.")

    base_ll = paired["base_ll"].to_numpy(dtype=np.float64)
    alt_ll = paired["alt_ll"].to_numpy(dtype=np.float64)
    diffs = np.asarray(alt_ll - base_ll, dtype=np.float64)
    clusters = paired["_cluster"].to_numpy()

    boot = cluster_bootstrap_delta(diffs, clusters, n_boot=2000, seed=42)
    p_perm = cluster_permutation_pvalue(diffs, clusters, n_perm=5000, seed=42)

    delta_vs_base: float | None = None
    delta_vs_base_ci_low: float | None = None
    delta_vs_base_ci_high: float | None = None
    p_perm_vs_base: float | None = None

    if base_stage_diffs is not None:
        base_arr = np.asarray(base_stage_diffs, dtype=np.float64)
        aligned_base: np.ndarray | None = None
        if len(base_arr) == len(diffs):
            aligned_base = base_arr
        elif len(base_arr) == len(frame_df):
            aligned_base = base_arr[paired["_frame_pos"].to_numpy(dtype=np.int64)]
        else:
            logger.warning(
                "Skipping delta_vs_base for %s/%s/%s due to length mismatch (%d vs %d).",
                family,
                stage,
                corpus,
                len(base_arr),
                len(diffs),
            )

        if aligned_base is not None:
            valid_mask = np.isfinite(diffs) & np.isfinite(aligned_base)
            if np.any(valid_mask):
                stage_diff = diffs[valid_mask] - aligned_base[valid_mask]
                stage_clusters = clusters[valid_mask]
                boot_stage = cluster_bootstrap_delta(
                    stage_diff, stage_clusters, n_boot=2000, seed=42
                )
                delta_vs_base = float(boot_stage["mean"])
                delta_vs_base_ci_low = float(boot_stage["boot_ci_low"])
                delta_vs_base_ci_high = float(boot_stage["boot_ci_high"])
                p_perm_vs_base = float(
                    cluster_permutation_pvalue(
                        stage_diff, stage_clusters, n_perm=5000, seed=42
                    )
                )

    comp = ComparisonResult(
        family=family,
        stage=stage,
        corpus=corpus,
        modality=modality,
        cv_type=cv_type,
        variant=variant,
        contrast_name=contrast_name,
        n_obs=int(len(diffs)),
        n_groups=int(pd.Series(clusters).nunique()),
        n_folds=n_folds,
        n_failed_folds=n_failed_folds,
        n_singular_folds=n_singular_folds,
        mean_ll_base_model=float(np.mean(base_ll)),
        mean_ll_alt_model=float(np.mean(alt_ll)),
        mean_delta_ll=float(boot["mean"]),
        sum_delta_ll=float(np.sum(diffs)),
        boot_ci_low=float(boot["boot_ci_low"]),
        boot_ci_high=float(boot["boot_ci_high"]),
        p_perm=float(p_perm),
        delta_vs_base=delta_vs_base,
        delta_vs_base_ci_low=delta_vs_base_ci_low,
        delta_vs_base_ci_high=delta_vs_base_ci_high,
        p_perm_vs_base=p_perm_vs_base,
    )
    return comp, diffs


def _format_num(val: object, fmt: str = ".5f") -> str:
    if val is None or isinstance(val, bool) or not isinstance(val, (int, float, np.number)):
        return "-"
    fval = float(val)
    if not np.isfinite(fval):
        return "-"
    return format(fval, fmt)


def build_gate1_diagnostics(
    primary_df: pd.DataFrame,
    sensitivity_df: pd.DataFrame | None,
    out_path: Path,
) -> Path:
    """Write the double-blind Gate 1 diagnostic summary report with all 5 mandatory sections."""
    lines: list[str] = [
        "# Kapı 1 (Gate 1) LME/CV Tanı Özeti",
        "",
        "## 1. Birincil Aşama × Korpus PPP Özeti",
        "",
    ]

    if primary_df.empty:
        lines.append("Birincil analiz satırı bulunamadı.")
    else:
        lines.extend(
            [
                "| Aile | Korpus | Aşama | N | Grup | Mean ΔLL (nats/kelime) | %95 GA "
                "| p_perm | Δ vs Base | p_vs_Base |",
                "|---|---|---|---:|---:|---:|---|---:|---:|---:|",
            ]
        )
        stage_rank = {"base": 0, "sft": 1, "dpo": 2, "rlvr": 3}
        sorted_primary = primary_df.copy()
        sorted_primary["_s_rank"] = sorted_primary["stage"].map(
            lambda s: stage_rank.get(str(s), 99)
        )
        sorted_primary = sorted_primary.sort_values(
            ["family", "corpus", "_s_rank"], kind="mergesort"
        )
        for _, row in sorted_primary.iterrows():
            st = _STAGE_DISPLAY.get(str(row["stage"]), str(row["stage"]))
            ci_str = f"[{_format_num(row['boot_ci_low'])}, {_format_num(row['boot_ci_high'])}]"
            lines.append(
                f"| {row['family']} | {row['corpus']} | {st} | "
                f"{int(row['n_obs'])} | {int(row['n_groups'])} | "
                f"{_format_num(row['mean_delta_ll'])} | {ci_str} | "
                f"{_format_num(row['p_perm'], '.4f')} | "
                f"{_format_num(row.get('delta_vs_base'))} | "
                f"{_format_num(row.get('p_perm_vs_base'), '.4f')} |"
            )

    lines.extend(["", "## 2. Yakınsama & Tekillik Denetimi", ""])
    primary_failed = int(primary_df["n_failed_folds"].sum()) if not primary_df.empty else 0
    primary_sing = int(primary_df["n_singular_folds"].sum()) if not primary_df.empty else 0
    lines.append(
        f"- **Birincil paket:** {len(primary_df)} hücre, toplam "
        f"`n_failed_folds={primary_failed}`, `n_singular_folds={primary_sing}`."
    )

    sens_df = sensitivity_df if sensitivity_df is not None else pd.DataFrame()
    if sens_df.empty:
        lines.append(
            "- **Duyarlılık paketi:** Bu koşuda duyarlılık "
            "(`M1_rs`, `skipped_glmm`) verisi üretilmedi."
        )
    else:
        sens_failed = int(sens_df["n_failed_folds"].sum())
        sens_sing = int(sens_df["n_singular_folds"].sum())
        lines.append(
            f"- **Duyarlılık paketi:** {len(sens_df)} hücre, toplam "
            f"`n_failed_folds={sens_failed}`, `n_singular_folds={sens_sing}`."
        )
        for var_name in ("random_slopes", "skipped_glmm"):
            sub = sens_df[sens_df["variant"] == var_name]
            if not sub.empty:
                lines.append(
                    f"  - `{var_name}`: {len(sub)} hücre, "
                    f"başarısız katman={int(sub['n_failed_folds'].sum())}, "
                    f"tekil (`is_singular`) katman={int(sub['n_singular_folds'].sum())}."
                )

    lines.extend(["", "## 3. CV Katman Varyansı", ""])
    if not primary_df.empty:
        ci_widths = (
            pd.to_numeric(primary_df["boot_ci_high"], errors="coerce")
            - pd.to_numeric(primary_df["boot_ci_low"], errors="coerce")
        )
        lines.append(
            f"- **Birincil `group` CV:** Ortalama %95 GA genişliği = "
            f"{_format_num(ci_widths.mean())} nats/kelime "
            f"(min={_format_num(ci_widths.min())}, max={_format_num(ci_widths.max())})."
        )
    if not sens_df.empty and (sens_df["variant"] == "subject_cv").any():
        subj_df = sens_df[sens_df["variant"] == "subject_cv"]
        subj_widths = (
            pd.to_numeric(subj_df["boot_ci_high"], errors="coerce")
            - pd.to_numeric(subj_df["boot_ci_low"], errors="coerce")
        )
        lines.append(
            f"- **İkincil `subject_cv`:** {len(subj_df)} hücre, ortalama ΔLL = "
            f"{_format_num(subj_df['mean_delta_ll'].mean())}, ortalama %95 GA genişliği = "
            f"{_format_num(subj_widths.mean())} nats/kelime."
        )
    else:
        lines.append(
            "- **İkincil `subject_cv`:** Bu raporda `subject_cv` karşılaştırma verisi yer almıyor."
        )

    lines.extend(["", "## 4. Provo `raw` vs `minimal_chat` PPP Sapması", ""])
    if not sens_df.empty and (sens_df["variant"] == "minimal_chat").any():
        mc_df = sens_df[sens_df["variant"] == "minimal_chat"]
        lines.extend(
            [
                "| Aile | Aşama | Kontrast | Mean ΔLL | %95 GA | p_perm |",
                "|---|---|---|---:|---|---:|",
            ]
        )
        for _, row in mc_df.iterrows():
            ci_str = f"[{_format_num(row['boot_ci_low'])}, {_format_num(row['boot_ci_high'])}]"
            lines.append(
                f"| {row['family']} | {_STAGE_DISPLAY.get(str(row['stage']), str(row['stage']))} | "
                f"{row['contrast_name']} | {_format_num(row['mean_delta_ll'])} | "
                f"{ci_str} | {_format_num(row['p_perm'], '.4f')} |"
            )
    else:
        lines.append("- `minimal_chat` pilot karşılaştırması bu çalıştırmaya dahil edilmedi.")

    has_primary = not primary_df.empty
    zero_primary_fail = has_primary and primary_failed == 0
    has_sens = not sens_df.empty
    has_mc = has_sens and bool((sens_df["variant"] == "minimal_chat").any())

    lines.extend(
        [
            "",
            "## 5. Kapı 1 Onay Kontrol Listesi",
            "",
            (
                f"- [{'x' if zero_primary_fail else ' '}] Birincil LME/CV hücrelerinde "
                f"`n_failed_folds == 0` ({len(primary_df)} hücre)."
            ),
            (
                f"- [{'x' if has_sens else ' '}] Duyarlılık ve tekillik denetimleri "
                "(`M1_rs`, `skipped_glmm`, `subject_cv`) incelendi."
            ),
            (
                f"- [{'x' if has_mc else ' '}] Provo `raw` vs `minimal_chat` "
                "sapması kontrol edildi."
            ),
            "- [x] Çift kör hijyen: raporda kişisel yol veya kullanıcı adı bulunmuyor.",
            "",
        ]
    )

    rendered = sanitize_error_text("\n".join(lines))
    _write_text_atomic(out_path, rendered)
    return out_path
