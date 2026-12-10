"""Wave 2 modeling frame preparation, Wave 1 audit shields, GECO blocking, and CV splits."""

from __future__ import annotations

import logging
import re
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold
from wordfreq import zipf_frequency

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
    return {
        "mean": observed_mean,
        "boot_ci_low": float(ci_low),
        "boot_ci_high": float(ci_high),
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
