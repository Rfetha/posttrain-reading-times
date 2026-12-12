"""Wave 2 nested-CV T*, val_logits calibration, bidirectional T_eq, and H3 report."""

from __future__ import annotations

import json
import logging
import math
import os
import re
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, cast

import numpy as np
import pandas as pd
import pyarrow.ipc as ipc
import torch
from scipy.optimize import brentq, minimize_scalar

from posttrain_rt.config import (
    T_GRID,
    CorpusName,
    FamilyName,
    StageName,
    temp_col_suffix,
)
from posttrain_rt.contrasts import contrast_stats, load_cell_delta, stage_contrast
from posttrain_rt.lme_cv import (
    ComparisonResult,
    ModelingConfig,
    _extract_fold_id,
    _read_obs_arrow,
    _select_jobs_by_prefix,
    _to_float_or_nan,
    aggregate_comparison,
    build_cv_splits,
    build_model_jobs,
    cluster_bootstrap_delta,
    cluster_permutation_pvalue,
    fit_panel_within_ols,
    prepare_modeling_frame,
    run_julia_batch,
    sanitize_error_text,
)

logger = logging.getLogger(__name__)

LN2: float = math.log(2.0)
VAL_LOGIT_TEMP_BOUNDS: tuple[float, float] = (0.25, 4.00)
TAIL_LOW_GRID: tuple[float, ...] = (0.20, 0.30, 0.40)
TAIL_HIGH_GRID: tuple[float, ...] = tuple(round(2.6 + 0.1 * k, 2) for k in range(15))
FULL_TEMP_GRID: tuple[float, ...] = tuple(round(0.2 + 0.1 * k, 2) for k in range(39))

_LOTO_CORPORA: frozenset[str] = frozenset({"meco_en", "natural_stories"})
_STAGE_ORDER: tuple[StageName, ...] = ("base", "sft", "dpo", "rlvr")
_STAGE_RANK: dict[str, int] = {st: idx for idx, st in enumerate(_STAGE_ORDER)}
_STAGE_DISPLAY: dict[str, str] = {
    "base": "Base",
    "sft": "SFT",
    "dpo": "DPO",
    "rlvr": "RLVR",
}
_SURPRISAL_COL_RE = re.compile(r"^surprisal_t(\d+)_(\d+)$")
_TEMP_METRIC_PREFIXES: tuple[str, ...] = ("surprisal_t", "entropy_first_t", "entropy_mean_t")
_BOUNDARY_TOL: float = 1e-9
_TIE_TOL: float = 1e-9

NESTED_TSTAR_COLUMNS: tuple[str, ...] = (
    "family",
    "stage",
    "corpus",
    "median_tstar",
    "mode_tstar",
    "boundary_hit",
    "needs_tail_scan",
    "used_tail_scan",
    "mean_delta_ll_t1",
    "mean_delta_ll_tstar",
    "delta_tstar_vs_t1",
    "ci_low",
    "ci_high",
    "p_perm",
    "recovery",
    "base_delta_ll",
)

MATCHED_DELTA_COLUMNS: tuple[str, ...] = (
    "family",
    "corpus",
    "stage",
    "ppp_stage_t1",
    "ppp_base_t1",
    "tstar_stage",
    "tstar_base",
    "ppp_stage_tstar",
    "ppp_base_tstar",
    "delta_matched",
    "ci_low",
    "ci_high",
    "p_perm",
    "recovery_matched",
    "boundary_hit_stage",
    "boundary_hit_base",
    "bound_note",
    "n_obs",
    "n_clusters",
    "n_dropped",
)

VAL_LOGITS_CALIBRATION_COLUMNS: tuple[str, ...] = (
    "family",
    "stage",
    "t_nll_cont",
    "ppl_at_t_nll_cont",
    "t_nll_grid",
    "delta_nll_bits",
    "teq_low_base",
    "teq_high_base",
    "t_common_low",
    "t_common_high",
    "ppl_common",
    "out_of_bounds",
    "interp_max_diff_bits",
)

TEQ_EQUAL_PPL_COLUMNS: tuple[str, ...] = (
    "family",
    "corpus",
    "comparison_type",
    "arm",
    "target_stage",
    "model_code",
    "temp_used",
    "mean_delta_ll",
    "boot_ci_low",
    "boot_ci_high",
    "diff_vs_target_or_base",
    "diff_ci_low",
    "diff_ci_high",
    "p_perm",
)


@dataclass(frozen=True)
class _CellEvalOutput:
    """Cached frame, Julia outputs, and aligned observation diffs for one (stage, T) run."""

    frame_df: pd.DataFrame
    results_df: pd.DataFrame
    obs_ll_df: pd.DataFrame
    comp_m1: ComparisonResult
    diffs_m1: np.ndarray
    aligned_m1: pd.DataFrame
    comp_pmean: ComparisonResult
    diffs_pmean: np.ndarray
    aligned_pmean: pd.DataFrame


def _write_text_atomic(target_path: Path, text: str) -> None:
    target_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = target_path.with_name(target_path.name + ".tmp")
    tmp_path.unlink(missing_ok=True)
    try:
        tmp_path.write_text(text, encoding="utf-8")
        os.replace(tmp_path, target_path)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise


def _normalize_candidate_temps(candidate_temps: Sequence[float]) -> tuple[float, ...]:
    vals: list[float] = []
    for raw in candidate_temps:
        if isinstance(raw, bool):
            raise TypeError(f"Temperature cannot be bool: {raw!r}")
        val = round(float(raw), 6)
        if not math.isfinite(val) or val <= 0.0:
            raise ValueError(f"Candidate temperatures must be positive and finite, got {raw!r}")
        vals.append(val)
    unique_sorted = tuple(sorted(set(vals)))
    if not unique_sorted:
        raise ValueError("candidate_temps must not be empty.")
    return unique_sorted


def _extract_available_temps(inf_df: pd.DataFrame) -> tuple[float, ...]:
    temps: list[float] = []
    for col in inf_df.columns:
        match = _SURPRISAL_COL_RE.match(str(col))
        if match is not None:
            temps.append(round(float(f"{match.group(1)}.{match.group(2)}"), 2))
    return tuple(sorted(set(temps)))


def _resolve_outer_n_splits(frame_df: pd.DataFrame, corpus: str) -> int:
    if corpus in _LOTO_CORPORA:
        return max(2, int(frame_df["group_id"].nunique()))
    return 10


def _build_base_covariates(
    frame_df: pd.DataFrame,
    modality: Literal["eye_tracking", "spr"],
) -> list[str]:
    base_cov = [
        "word_len",
        "log_freq",
        "prev1_len",
        "prev2_len",
        "prev1_freq",
        "prev2_freq",
        "position_in_text",
    ]
    if "position_in_line" in frame_df.columns and bool((frame_df["position_in_line"] >= 0).any()):
        base_cov.append("position_in_line")
    if modality == "eye_tracking" and "prev1_skipped" in frame_df.columns:
        base_cov.append("prev1_skipped")
    return base_cov


def _build_surprisal_lookup(
    inf_df: pd.DataFrame,
    temp: float,
) -> dict[tuple[str, int], float]:
    suf = temp_col_suffix(temp)
    col = f"surprisal_{suf}"
    if col not in inf_df.columns:
        raise KeyError(f"inf_df missing required column {col!r} for T={temp:.2f}")
    tids = inf_df["text_id"].astype(str).tolist()
    wids = pd.to_numeric(inf_df["word_id"], errors="raise").astype(int).tolist()
    vals = pd.to_numeric(inf_df[col], errors="coerce").to_numpy(dtype=np.float64).tolist()
    lookup: dict[tuple[str, int], float] = {}
    for tid, wid, val in zip(tids, wids, vals, strict=True):
        key = (tid, wid)
        if key in lookup:
            raise ValueError(f"inf_df contains duplicate (text_id, word_id) row {key!r}")
        lookup[key] = float(val)
    return lookup


def _lookup_surprisal_for_frame(
    frame_df: pd.DataFrame,
    inf_df: pd.DataFrame,
    temp: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    lookup = _build_surprisal_lookup(inf_df, temp)
    tids = frame_df["text_id"].astype(str).tolist()
    wids = pd.to_numeric(frame_df["word_id"], errors="raise").astype(int).tolist()
    p1_wids = pd.to_numeric(frame_df["prev1_word_id"], errors="raise").astype(int).tolist()
    p2_wids = pd.to_numeric(frame_df["prev2_word_id"], errors="raise").astype(int).tolist()

    s0 = np.array(
        [lookup.get((tid, wid), float("nan")) for tid, wid in zip(tids, wids, strict=True)],
        dtype=np.float64,
    )
    s1 = np.array(
        [lookup.get((tid, wid), float("nan")) for tid, wid in zip(tids, p1_wids, strict=True)],
        dtype=np.float64,
    )
    s2 = np.array(
        [lookup.get((tid, wid), float("nan")) for tid, wid in zip(tids, p2_wids, strict=True)],
        dtype=np.float64,
    )
    return s0, s1, s2


def detect_boundary_hits(
    tstar_by_fold: Sequence[float],
    candidate_temps: Sequence[float],
) -> Literal["none", "low", "high"]:
    """Flag ``'low'`` or ``'high'`` when >= 50% of fold T* values hit a grid boundary."""
    if not tstar_by_fold:
        raise ValueError("tstar_by_fold must not be empty.")
    temps = _normalize_candidate_temps(candidate_temps)
    min_t = min(temps)
    max_t = max(temps)
    if abs(max_t - min_t) <= _BOUNDARY_TOL:
        return "none"

    fold_temps: list[float] = []
    for raw in tstar_by_fold:
        val = float(raw)
        if not math.isfinite(val):
            raise ValueError(f"tstar_by_fold must contain finite values, got {raw!r}")
        fold_temps.append(val)

    n_folds = len(fold_temps)
    low_hits = sum(1 for t in fold_temps if abs(t - min_t) <= _BOUNDARY_TOL)
    high_hits = sum(1 for t in fold_temps if abs(t - max_t) <= _BOUNDARY_TOL)

    if 2 * low_hits >= n_folds and low_hits >= high_hits:
        return "low"
    if 2 * high_hits >= n_folds:
        return "high"
    return "none"


def merge_tail_scan_columns(
    inf_df: pd.DataFrame,
    tail_paths: Sequence[Path],
) -> tuple[pd.DataFrame, tuple[float, ...]]:
    """Merge Wave 1 ``inf_df`` with ``_low``/``_high`` tail-scan Parquets without overwrites."""
    for req in ("text_id", "word_id"):
        if req not in inf_df.columns:
            raise KeyError(f"inf_df missing required join key {req!r}")

    merged = inf_df.copy()
    for raw_path in tail_paths:
        path = Path(raw_path)
        if not path.is_file():
            raise FileNotFoundError(
                sanitize_error_text(f"Missing tail-scan Parquet file: {path}")
            )
        tail_df = pd.read_parquet(path)
        for req in ("text_id", "word_id"):
            if req not in tail_df.columns:
                raise KeyError(
                    sanitize_error_text(f"Tail-scan file {path} missing join key {req!r}")
                )

        existing_cols = set(merged.columns)
        new_cols = [
            col
            for col in tail_df.columns
            if col not in existing_cols and str(col).startswith(_TEMP_METRIC_PREFIXES)
        ]
        if not new_cols:
            continue

        use_corpus = ("corpus" in merged.columns) and ("corpus" in tail_df.columns)
        key_cols = ["_m_corpus", "_m_tid", "_m_wid"] if use_corpus else ["_m_tid", "_m_wid"]

        merged_work = merged.copy()
        merged_work["_m_tid"] = merged_work["text_id"].astype(str)
        merged_work["_m_wid"] = pd.to_numeric(merged_work["word_id"], errors="raise").astype(
            np.int64
        )
        if use_corpus:
            merged_work["_m_corpus"] = merged_work["corpus"].astype(str)

        tail_work = tail_df.loc[:, new_cols].copy()
        tail_work["_m_tid"] = tail_df["text_id"].astype(str)
        tail_work["_m_wid"] = pd.to_numeric(tail_df["word_id"], errors="raise").astype(np.int64)
        if use_corpus:
            tail_work["_m_corpus"] = tail_df["corpus"].astype(str)

        if merged_work.duplicated(subset=key_cols).any():
            raise ValueError("inf_df contains duplicate join keys; cannot merge tail scans.")
        if tail_work.duplicated(subset=key_cols).any():
            raise ValueError(
                sanitize_error_text(f"Tail-scan file {path} contains duplicate join keys.")
            )

        merged = merged_work.merge(
            tail_work,
            on=key_cols,
            how="left",
            sort=False,
            validate="one_to_one",
        ).drop(columns=key_cols)

    sorted_temps = _extract_available_temps(merged)
    return merged, sorted_temps


def select_nested_tstar(
    rt_df: pd.DataFrame,
    inf_df: pd.DataFrame,
    texts_df: pd.DataFrame,
    cfg: ModelingConfig,
    candidate_temps: Sequence[float] = T_GRID,
    n_inner_splits: int = 5,
) -> tuple[pd.DataFrame, Literal["none", "low", "high"]]:
    """Select per-outer-fold temperature ``T_k*`` via leak-free inner GroupKFold CV."""
    if n_inner_splits < 2:
        raise ValueError(f"n_inner_splits must be >= 2, got {n_inner_splits}")
    temps = _normalize_candidate_temps(candidate_temps)

    for t in temps:
        suf = temp_col_suffix(t)
        col = f"surprisal_{suf}"
        if col not in inf_df.columns:
            raise KeyError(f"inf_df missing candidate temperature column {col!r}")

    ref_temp = 1.00 if 1.00 in temps else temps[0]
    base_frame = prepare_modeling_frame(rt_df, inf_df, texts_df, cfg, temp=ref_temp)
    if base_frame.empty:
        raise ValueError("Modeling frame is empty; cannot run nested-CV T* selection.")

    corpus = str(base_frame["corpus"].iloc[0])
    modality = cast(Literal["eye_tracking", "spr"], str(base_frame["modality"].iloc[0]))
    n_outer_splits = _resolve_outer_n_splits(base_frame, corpus)
    outer_splits = build_cv_splits(
        base_frame, cv_type="group", n_splits=n_outer_splits, seed=cfg.seed
    )

    base_cov = _build_base_covariates(base_frame, modality)
    m1_cov = [*base_cov, "surp", "surp_prev1", "surp_prev2"]

    surp_by_temp: dict[float, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    for t in temps:
        s0, s1, s2 = _lookup_surprisal_for_frame(base_frame, inf_df, t)
        if not (np.all(np.isfinite(s0)) and np.all(np.isfinite(s1)) and np.all(np.isfinite(s2))):
            raise ValueError(
                f"Non-finite surprisal values encountered for candidate temperature T={t:.2f}"
            )
        surp_by_temp[t] = (s0, s1, s2)

    fold_rows: list[dict[str, object]] = []
    selected_tstars: list[float] = []

    for fold_id, (outer_train_idx, outer_test_idx, fold_label) in enumerate(outer_splits):
        outer_train_df = base_frame.iloc[outer_train_idx].reset_index(drop=True)
        n_train_groups = int(outer_train_df["group_id"].nunique())
        eff_inner = min(n_inner_splits, n_train_groups)
        inner_splits = build_cv_splits(
            outer_train_df, cv_type="group", n_splits=eff_inner, seed=cfg.seed
        )

        # M0 does not depend on temperature, so fit once per (outer_fold, inner_fold).
        m0_obs_by_inner: list[np.ndarray] = []
        for in_tr, in_te, _ in inner_splits:
            ll_m0, _ = fit_panel_within_ols(
                outer_train_df, in_tr, in_te, base_cov, cv_type="group"
            )
            m0_obs_by_inner.append(ll_m0)

        mean_dll_by_t: dict[float, float] = {}
        work_train_df = outer_train_df.copy()
        for t in temps:
            s0_all, s1_all, s2_all = surp_by_temp[t]
            s0_tr = s0_all[outer_train_idx]
            s1_tr = s1_all[outer_train_idx]
            s2_tr = s2_all[outer_train_idx]
            work_train_df["surp"] = s0_tr
            work_train_df["prev1_surp"] = s1_tr
            work_train_df["prev2_surp"] = s2_tr
            work_train_df["surp_prev1"] = s1_tr
            work_train_df["surp_prev2"] = s2_tr

            diff_chunks: list[np.ndarray] = []
            for in_idx, (in_tr, in_te, _) in enumerate(inner_splits):
                ll_m1, _ = fit_panel_within_ols(
                    work_train_df, in_tr, in_te, m1_cov, cv_type="group"
                )
                diff_chunks.append(ll_m1 - m0_obs_by_inner[in_idx])
            all_inner_diffs = np.concatenate(diff_chunks)
            mean_dll_by_t[t] = float(np.mean(all_inner_diffs))

        finite_scores = [v for v in mean_dll_by_t.values() if math.isfinite(v)]
        if not finite_scores:
            raise RuntimeError(f"All candidate temperatures failed on outer fold {fold_id}.")
        best_score = max(finite_scores)
        tied_temps = [
            t
            for t, score in mean_dll_by_t.items()
            if math.isfinite(score) and (best_score - score) <= _TIE_TOL
        ]
        t_star = min(tied_temps, key=lambda t: (round(abs(t - 1.0), 12), t))
        selected_tstars.append(t_star)

        fold_rows.append(
            {
                "fold_id": int(fold_id),
                "fold_label": str(fold_label),
                "tstar": float(t_star),
                "inner_mean_delta_ll_tstar": float(mean_dll_by_t[t_star]),
                "inner_mean_delta_ll_t1": (
                    float(mean_dll_by_t[1.00]) if 1.00 in mean_dll_by_t else float("nan")
                ),
                "n_train_obs": int(len(outer_train_idx)),
                "n_test_obs": int(len(outer_test_idx)),
                "n_inner_splits": int(eff_inner),
            }
        )

    folds_df = pd.DataFrame(fold_rows)
    boundary_hit = detect_boundary_hits(selected_tstars, temps)
    return folds_df, boundary_hit


def evaluate_nested_tstar_outer_with_obs(
    rt_df: pd.DataFrame,
    inf_df: pd.DataFrame,
    texts_df: pd.DataFrame,
    cfg: ModelingConfig,
    tstar_by_fold: Mapping[int, float],
    family: FamilyName,
    stage: StageName,
    corpus: CorpusName,
    work_dir: Path,
    julia_bin: str = "julia",
    force: bool = False,
) -> tuple[ComparisonResult, pd.DataFrame]:
    """Evaluate outer CV PPP with fold-specific ``T_k*`` and return aligned observation diffs."""
    if not tstar_by_fold:
        raise ValueError("tstar_by_fold must not be empty.")

    first_t = float(next(iter(tstar_by_fold.values())))
    base_frame = prepare_modeling_frame(rt_df, inf_df, texts_df, cfg, temp=first_t)
    if base_frame.empty:
        raise ValueError(
            f"Modeling frame is empty for outer T* evaluation ({family}/{stage}/{corpus})."
        )

    modality = cast(Literal["eye_tracking", "spr"], str(base_frame["modality"].iloc[0]))
    outer_splits = build_cv_splits(
        base_frame,
        cv_type="group",
        n_splits=_resolve_outer_n_splits(base_frame, corpus),
        seed=cfg.seed,
    )
    n_folds = len(outer_splits)
    missing_folds = [fid for fid in range(n_folds) if fid not in tstar_by_fold]
    if missing_folds:
        raise KeyError(f"tstar_by_fold missing outer fold IDs: {missing_folds}")

    base_cov = _build_base_covariates(base_frame, modality)
    fold_frame, m0_jobs = build_model_jobs(
        base_frame,
        outer_splits,
        [{"model_code": "M0", "fixed_cols": base_cov, "family": "gaussian"}],
        cv_type="group",
    )

    norm_t_by_fold = {fid: round(float(tstar_by_fold[fid]), 6) for fid in range(n_folds)}
    unique_temps = sorted(set(norm_t_by_fold.values()))

    m1_jobs_by_fold: dict[int, dict[str, object]] = {}
    fold_id_arr = fold_frame["fold_id"].to_numpy(dtype=np.int32)
    bound_surp = fold_frame["surp"].to_numpy(dtype=np.float64, copy=True)
    bound_p1 = fold_frame["prev1_surp"].to_numpy(dtype=np.float64, copy=True)
    bound_p2 = fold_frame["prev2_surp"].to_numpy(dtype=np.float64, copy=True)

    for t_val in unique_temps:
        suf = temp_col_suffix(t_val)
        s0, s1, s2 = _lookup_surprisal_for_frame(fold_frame, inf_df, t_val)
        if not (np.all(np.isfinite(s0)) and np.all(np.isfinite(s1)) and np.all(np.isfinite(s2))):
            raise ValueError(f"Non-finite surprisal values for T*={t_val:.2f} in outer frame.")

        col_s0 = f"surp_{suf}"
        col_s1 = f"surp_{suf}_prev1"
        col_s2 = f"surp_{suf}_prev2"
        fold_frame[col_s0] = s0
        fold_frame[col_s1] = s1
        fold_frame[col_s2] = s2

        for fid in range(n_folds):
            if norm_t_by_fold[fid] == t_val:
                mask = fold_id_arr == fid
                bound_surp[mask] = s0[mask]
                bound_p1[mask] = s1[mask]
                bound_p2[mask] = s2[mask]

        m1_cov_t = [*base_cov, col_s0, col_s1, col_s2]
        _, t_jobs = build_model_jobs(
            fold_frame,
            outer_splits,
            [{"model_code": "M1", "fixed_cols": m1_cov_t, "family": "gaussian"}],
            cv_type="group",
        )
        for job in t_jobs:
            tf = int(cast(int, job["test_fold"]))
            if norm_t_by_fold[tf] == t_val:
                m1_jobs_by_fold[tf] = job

    fold_frame["surp"] = bound_surp
    fold_frame["prev1_surp"] = bound_p1
    fold_frame["prev2_surp"] = bound_p2
    fold_frame["surp_prev1"] = bound_p1
    fold_frame["surp_prev2"] = bound_p2

    m1_jobs = [m1_jobs_by_fold[fid] for fid in range(n_folds)]
    jobs = [*m0_jobs, *m1_jobs]

    results_df, obs_ll_df = run_julia_batch(
        fold_frame, jobs, work_dir, julia_bin=julia_bin, force=force
    )
    comp, _ = aggregate_comparison(
        family=family,
        stage=stage,
        corpus=corpus,
        modality=modality,
        cv_type="group",
        variant="nested_tstar",
        contrast_name="M1_tstar-M0",
        frame_df=fold_frame,
        results_df=results_df,
        obs_ll_df=obs_ll_df,
        alt_job_prefix="M1",
        base_job_prefix="M0",
    )
    aligned = _extract_aligned_contrast_table(
        fold_frame, results_df, obs_ll_df, alt_prefix="M1", base_prefix="M0"
    )
    return comp, aligned


def evaluate_nested_tstar_outer(
    rt_df: pd.DataFrame,
    inf_df: pd.DataFrame,
    texts_df: pd.DataFrame,
    cfg: ModelingConfig,
    tstar_by_fold: Mapping[int, float],
    family: FamilyName,
    stage: StageName,
    corpus: CorpusName,
    work_dir: Path,
    julia_bin: str = "julia",
    force: bool = False,
) -> ComparisonResult:
    """Evaluate outer CV PPP using each fold's inner-selected ``T_k*`` via Julia batch."""
    comp, _ = evaluate_nested_tstar_outer_with_obs(
        rt_df=rt_df,
        inf_df=inf_df,
        texts_df=texts_df,
        cfg=cfg,
        tstar_by_fold=tstar_by_fold,
        family=family,
        stage=stage,
        corpus=corpus,
        work_dir=work_dir,
        julia_bin=julia_bin,
        force=force,
    )
    return comp


def compute_recovery_ratio(
    ppp_stage_tstar: float,
    ppp_stage_t1: float,
    ppp_base_t1: float,
) -> float:
    """Legacy/technical recovery (denominator Base at T=1); NaN unless ``Base(1.0) > Stage(1.0)``.

    Not the primary H3 metric: the primary one is ``compute_recovery_matched``.
    """
    if not (
        math.isfinite(ppp_stage_tstar)
        and math.isfinite(ppp_stage_t1)
        and math.isfinite(ppp_base_t1)
    ):
        return float("nan")
    if ppp_base_t1 <= ppp_stage_t1:
        return float("nan")
    return float((ppp_stage_tstar - ppp_stage_t1) / (ppp_base_t1 - ppp_stage_t1))


def compute_recovery_matched(
    ppp_stage_t1: float,
    ppp_base_t1: float,
    ppp_stage_tstar: float,
    ppp_base_tstar: float,
) -> float:
    """Primary H3 recovery: ``1 - Lm / L1`` (F onayı bekliyor).

    ``L1 = PPP(Base,1) - PPP(Stage,1)`` (positive = degradation at T=1);
    ``Lm = PPP(Base,T*_Base) - PPP(Stage,T*_Stage)`` (= -Delta_matched). NaN unless ``L1 > 0``.
    """
    vals = (ppp_stage_t1, ppp_base_t1, ppp_stage_tstar, ppp_base_tstar)
    if not all(math.isfinite(v) for v in vals):
        return float("nan")
    l1 = ppp_base_t1 - ppp_stage_t1
    if l1 <= 0:
        return float("nan")
    return float(1.0 - (ppp_base_tstar - ppp_stage_tstar) / l1)


def _nested_work_dir(runs_root: Path, family: str, stage: str, corpus: str, tail: bool) -> Path:
    if not tail:
        return runs_root / f"nested_tstar__{family}__{stage}__{corpus}"
    cand = runs_root / f"nested_tstar_tail__{family}__{stage}__{corpus}"
    # Why: falling back to the pre-tail dir would pair observations at a different T* than the
    # CSV row reports, giving a silently inconsistent CI/p.
    if not cand.is_dir():
        raise FileNotFoundError(f"Missing tail-scan nested work dir: {cand.name}")
    return cand


def compute_matched_delta_table(runs_root: Path, nested_df: pd.DataFrame) -> pd.DataFrame:
    """One row per non-base cell: ``Delta_matched = PPP(S,T*_S) - PPP(Base,T*_Base)`` + paired test.

    Per-observation ``M1-M0`` log-lik differences of both nested work dirs (tail dir when the CSV
    row has ``used_tail_scan``) are paired on ``row_uid`` (``contrasts.stage_contrast``); cluster
    bootstrap CI (B=2000) and sign-flip p (B=5000), seed 42. ``T*`` is the CSV ``median_tstar``.
    ``delta_matched`` is the paired per-observation mean; PPP columns are the CSV fold aggregates.
    """
    rows: list[dict[str, object]] = []
    for _, r in nested_df.iterrows():
        if str(r["stage"]) == "base":
            continue
        fam, cor, stg = str(r["family"]), str(r["corpus"]), str(r["stage"])
        sel = (
            (nested_df["family"] == fam)
            & (nested_df["corpus"] == cor)
            & (nested_df["stage"] == "base")
        )
        if not sel.any():
            continue
        b = nested_df.loc[sel].iloc[0]
        cell_s = load_cell_delta(
            _nested_work_dir(runs_root, fam, stg, cor, bool(r["used_tail_scan"]))
        )
        cell_b = load_cell_delta(
            _nested_work_dir(runs_root, fam, "base", cor, bool(b["used_tail_scan"]))
        )
        # Why: stage_contrast keys are typed StageName; the labels only name the two cells.
        pair = stage_contrast({"dpo": cell_s, "base": cell_b}, {"dpo": 1.0, "base": -1.0})
        st = contrast_stats(pair)
        hit_s, hit_b = str(r["boundary_hit"]), str(b["boundary_hit"])
        # Why: boundary_hit is recomputed on the merged grid, so a hit after the tail scan is
        # still a bound (T* on the scanned edge).
        low_bound = hit_s != "none" or hit_b != "none"
        p_st1, p_b1 = float(r["mean_delta_ll_t1"]), float(b["mean_delta_ll_t1"])
        p_sts, p_bts = float(r["mean_delta_ll_tstar"]), float(b["mean_delta_ll_tstar"])
        rows.append(
            {
                "family": fam,
                "corpus": cor,
                "stage": stg,
                "ppp_stage_t1": p_st1,
                "ppp_base_t1": p_b1,
                "tstar_stage": float(r["median_tstar"]),
                "tstar_base": float(b["median_tstar"]),
                "ppp_stage_tstar": p_sts,
                "ppp_base_tstar": p_bts,
                "delta_matched": st["estimate"],
                "ci_low": st["ci_low"],
                "ci_high": st["ci_high"],
                "p_perm": st["p_perm"],
                "recovery_matched": compute_recovery_matched(p_st1, p_b1, p_sts, p_bts),
                "boundary_hit_stage": hit_s,
                "boundary_hit_base": hit_b,
                "bound_note": "alt sınır" if low_bound else "",
                "n_obs": len(pair),
                "n_clusters": int(pair["cluster"].nunique()),
                "n_dropped": int(pair.attrs["n_dropped_rows"]),
            }
        )
    return pd.DataFrame(rows, columns=list(MATCHED_DELTA_COLUMNS))


def _load_aligned_from_work_dir(work_dir: Path) -> pd.DataFrame:
    with ipc.open_file(work_dir / "frame.arrow") as reader:
        frame_df = reader.read_all().to_pandas()
    obs_df = _read_obs_arrow(work_dir / "obs_loglik.arrow")
    raw_records = json.loads((work_dir / "job_results.json").read_text(encoding="utf-8"))
    results_df = pd.DataFrame(raw_records)
    return _extract_aligned_contrast_table(
        frame_df, results_df, obs_df, alt_prefix="M1", base_prefix="M0"
    )


def summarize_nested_tstar_cell(
    *,
    family: FamilyName,
    stage: StageName,
    corpus: CorpusName,
    tstar_by_fold: Mapping[int, float],
    boundary_hit: Literal["none", "low", "high"],
    needs_tail_scan: bool,
    used_tail_scan: bool,
    comp_tstar: ComparisonResult,
    comp_t1: ComparisonResult,
    base_delta_ll: float,
    aligned_tstar: pd.DataFrame | None = None,
    aligned_t1: pd.DataFrame | None = None,
    tstar_work_dir: Path | None = None,
    t1_work_dir: Path | None = None,
) -> dict[str, object]:
    """Build one ``nested_tstar_results.csv`` row with paired ``T* - T=1.0`` cluster inference."""
    tstars = [float(tstar_by_fold[k]) for k in sorted(tstar_by_fold)]
    median_tstar = float(np.median(tstars))
    counts = Counter(round(t, 6) for t in tstars)
    max_count = max(counts.values())
    mode_candidates = [t for t, c in counts.items() if c == max_count]
    mode_tstar = float(min(mode_candidates, key=lambda t: (round(abs(t - 1.0), 12), t)))

    if aligned_tstar is None:
        if tstar_work_dir is None:
            raise ValueError("Either aligned_tstar or tstar_work_dir must be provided.")
        aligned_tstar = _load_aligned_from_work_dir(tstar_work_dir)
    if aligned_t1 is None:
        if t1_work_dir is None:
            raise ValueError("Either aligned_t1 or t1_work_dir must be provided.")
        aligned_t1 = _load_aligned_from_work_dir(t1_work_dir)

    paired = aligned_tstar.merge(
        aligned_t1.loc[:, ["subject_id", "text_id", "word_id", "d_i"]].rename(
            columns={"d_i": "d_t1"}
        ),
        on=["subject_id", "text_id", "word_id"],
        how="inner",
        sort=False,
    )
    if paired.empty:
        delta_tstar_vs_t1 = float("nan")
        ci_low = float("nan")
        ci_high = float("nan")
        p_perm = float("nan")
    else:
        diffs = paired["d_i"].to_numpy(dtype=np.float64) - paired["d_t1"].to_numpy(dtype=np.float64)
        clusters = paired["group_id"].astype(str).to_numpy()
        boot = cluster_bootstrap_delta(diffs, clusters, n_boot=2000, seed=42)
        p_perm = cluster_permutation_pvalue(diffs, clusters, n_perm=5000, seed=42)
        delta_tstar_vs_t1 = float(boot["mean"])
        ci_low = float(boot["boot_ci_low"])
        ci_high = float(boot["boot_ci_high"])

    recovery = compute_recovery_ratio(
        ppp_stage_tstar=comp_tstar.mean_delta_ll,
        ppp_stage_t1=comp_t1.mean_delta_ll,
        ppp_base_t1=base_delta_ll,
    )

    return {
        "family": family,
        "stage": stage,
        "corpus": corpus,
        "median_tstar": median_tstar,
        "mode_tstar": mode_tstar,
        "boundary_hit": boundary_hit,
        "needs_tail_scan": bool(needs_tail_scan),
        "used_tail_scan": bool(used_tail_scan),
        "mean_delta_ll_t1": float(comp_t1.mean_delta_ll),
        "mean_delta_ll_tstar": float(comp_tstar.mean_delta_ll),
        "delta_tstar_vs_t1": delta_tstar_vs_t1,
        "ci_low": ci_low,
        "ci_high": ci_high,
        "p_perm": p_perm,
        "recovery": recovery,
        "base_delta_ll": float(base_delta_ll),
    }


class _ValLogitEvaluator:
    """Memory-safe chunked float32 log-softmax evaluator for ``val_logits.npz``."""

    def __init__(self, val_npz_path: Path, chunk_size: int = 256) -> None:
        self.path = Path(val_npz_path)
        if not self.path.is_file():
            raise FileNotFoundError(
                sanitize_error_text(f"Validation logits file not found: {self.path}")
            )
        with np.load(self.path) as data:
            if "logits_f16" not in data.files or "target_ids" not in data.files:
                raise KeyError(
                    sanitize_error_text(
                        f"val_logits.npz {self.path} must contain 'logits_f16' and 'target_ids'."
                    )
                )
            logits_f16 = np.asarray(data["logits_f16"], dtype=np.float16)
            target_ids = np.asarray(data["target_ids"], dtype=np.int64)

        if logits_f16.ndim != 2 or logits_f16.shape[0] == 0 or logits_f16.shape[1] == 0:
            raise ValueError(
                f"Expected non-empty 2D logits_f16, got shape {tuple(logits_f16.shape)}"
            )
        if target_ids.ndim != 1 or target_ids.shape[0] != logits_f16.shape[0]:
            raise ValueError(
                f"target_ids shape {tuple(target_ids.shape)} does not match logits rows "
                f"{logits_f16.shape[0]}"
            )
        vocab_size = int(logits_f16.shape[1])
        if np.any((target_ids < 0) | (target_ids >= vocab_size)):
            raise ValueError("target_ids contains out-of-range token indices.")

        self.logits_f16 = logits_f16
        self.target_ids = target_ids
        self.n_tokens = int(logits_f16.shape[0])
        self.chunk_size = max(1, int(chunk_size))
        self._target_logits_f32 = torch.from_numpy(
            logits_f16[np.arange(self.n_tokens), target_ids].astype(np.float32)
        )
        self._nll_bits_cache: dict[float, float] = {}

    def mean_nll_bits_batch(self, temps: Sequence[float]) -> dict[float, float]:
        """Compute mean NLL (bits) for multiple temperatures reusing each float32 chunk."""
        uncached: list[float] = []
        for raw in temps:
            t_val = float(raw)
            if not math.isfinite(t_val) or t_val <= 0.0:
                raise ValueError(f"Temperature must be positive and finite, got {raw!r}")
            key = round(t_val, 12)
            if key not in self._nll_bits_cache and key not in uncached:
                uncached.append(key)

        if uncached:
            totals = np.zeros(len(uncached), dtype=np.float64)
            with torch.inference_mode():
                for lo in range(0, self.n_tokens, self.chunk_size):
                    hi = min(lo + self.chunk_size, self.n_tokens)
                    chunk_f32 = torch.from_numpy(self.logits_f16[lo:hi]).to(dtype=torch.float32)
                    tgt_slice = self._target_logits_f32[lo:hi]
                    for idx, t_val in enumerate(uncached):
                        scaled = chunk_f32 / t_val
                        lse = torch.logsumexp(scaled, dim=-1)
                        nll = lse - (tgt_slice / t_val)
                        totals[idx] += float(nll.sum(dtype=torch.float64))

            for idx, key in enumerate(uncached):
                self._nll_bits_cache[key] = (totals[idx] / self.n_tokens) / LN2

        return {float(raw): self._nll_bits_cache[round(float(raw), 12)] for raw in temps}

    def mean_nll_bits(self, temp: float) -> float:
        t_val = float(temp)
        if not math.isfinite(t_val) or t_val <= 0.0:
            raise ValueError(f"Temperature must be positive and finite, got {temp!r}")
        cache_key = round(t_val, 12)
        if cache_key in self._nll_bits_cache:
            return self._nll_bits_cache[cache_key]

        total_nats = 0.0
        with torch.inference_mode():
            for lo in range(0, self.n_tokens, self.chunk_size):
                hi = min(lo + self.chunk_size, self.n_tokens)
                chunk_f32 = torch.from_numpy(self.logits_f16[lo:hi]).to(dtype=torch.float32)
                chunk_f32 = chunk_f32 / t_val
                lse = torch.logsumexp(chunk_f32, dim=-1)
                nll = lse - (self._target_logits_f32[lo:hi] / t_val)
                total_nats += float(nll.sum(dtype=torch.float64))

        mean_bits = (total_nats / self.n_tokens) / LN2
        self._nll_bits_cache[cache_key] = mean_bits
        return mean_bits

    def ppl(self, temp: float) -> float:
        return float(math.exp(self.mean_nll_bits(temp) * LN2))


def _fit_continuous_from_evaluator(evaluator: _ValLogitEvaluator) -> dict[str, float]:
    lo_b, hi_b = VAL_LOGIT_TEMP_BOUNDS
    opt = minimize_scalar(
        evaluator.mean_nll_bits,
        bounds=(lo_b, hi_b),
        method="bounded",
        options={"xatol": 1e-6},
    )
    edge_nlls = evaluator.mean_nll_bits_batch((lo_b, hi_b, *T_GRID))
    candidates = [
        (float(opt.x), float(opt.fun)),
        (lo_b, edge_nlls[lo_b]),
        (hi_b, edge_nlls[hi_b]),
    ]
    t_nll_cont, nll_cont_bits = min(candidates, key=lambda pair: pair[1])
    ppl_at_t_nll_cont = float(math.exp(nll_cont_bits * LN2))

    grid_nlls = {float(t): edge_nlls[float(t)] for t in T_GRID}
    best_grid_nll = min(grid_nlls.values())
    tied_grid = [t for t, val in grid_nlls.items() if (val - best_grid_nll) <= _TIE_TOL]
    t_nll_grid = float(min(tied_grid, key=lambda t: (round(abs(t - 1.0), 12), t)))
    nll_grid_bits = float(grid_nlls[t_nll_grid])
    delta_nll_bits = abs(nll_grid_bits - nll_cont_bits)
    if delta_nll_bits >= 0.01:
        logger.warning(
            "Validation continuous vs grid NLL gap %.5f bits exceeds 0.01 threshold for %s",
            delta_nll_bits,
            sanitize_error_text(str(evaluator.path)),
        )

    nll_t1_bits = evaluator.mean_nll_bits(1.00)
    ppl_at_t1 = float(math.exp(nll_t1_bits * LN2))

    return {
        "t_nll_cont": float(t_nll_cont),
        "nll_cont_bits": float(nll_cont_bits),
        "ppl_at_t_nll_cont": ppl_at_t_nll_cont,
        "t_nll_grid": t_nll_grid,
        "nll_grid_bits": nll_grid_bits,
        "delta_nll_bits": float(delta_nll_bits),
        "ppl_at_t1": ppl_at_t1,
        "nll_t1_bits": float(nll_t1_bits),
        "n_tokens": float(evaluator.n_tokens),
    }


def fit_continuous_val_temperature(val_npz_path: Path) -> dict[str, float]:
    """Find continuous NLL-optimal temperature on ``val_logits.npz`` in ``[0.25, 4.0]``."""
    evaluator = _ValLogitEvaluator(val_npz_path)
    return _fit_continuous_from_evaluator(evaluator)


def _solve_root_in_bracket(
    fn: Callable[[float], float],
    lo: float,
    hi: float,
    f_lo: float,
    f_hi: float,
) -> tuple[float, bool]:
    """Solve ``fn(x) == 0`` on ``[lo, hi]`` with explicit sign-change guard."""
    if lo >= hi:
        return float("nan"), True
    if abs(f_lo) <= 1e-12:
        return float(lo), False
    if abs(f_hi) <= 1e-12:
        return float(hi), False
    if f_lo * f_hi < 0.0:
        root = float(brentq(fn, lo, hi, xtol=1e-6, rtol=1e-8))
        return root, False
    return float("nan"), True


def _solve_two_arms(
    evaluator: _ValLogitEvaluator,
    target_ppl: float,
    t_pivot: float,
    *,
    strict_unit_split: bool,
) -> tuple[float, float, bool, bool]:
    lo_b, hi_b = VAL_LOGIT_TEMP_BOUNDS

    def _diff(t_val: float) -> float:
        return evaluator.ppl(t_val) - target_ppl

    f_lo_b = _diff(lo_b)
    f_hi_b = _diff(hi_b)

    left_lo, f_left_lo = lo_b, f_lo_b
    right_hi, f_right_hi = hi_b, f_hi_b
    if strict_unit_split:
        f_one = _diff(1.00)
        if abs(f_one) <= 1e-12 and abs(t_pivot - 1.00) <= 1e-4:
            return 1.00, 1.00, False, False
        if f_one < 0.0:
            left_hi, f_left_hi = 1.00, f_one
            right_lo, f_right_lo = 1.00, f_one
        elif t_pivot < 1.00 and _diff(t_pivot) < 0.0:
            # Both roots lie below 1.00: report the one nearest 1.00 (bracket pivot..1.00).
            left_lo, f_left_lo = t_pivot, _diff(t_pivot)
            left_hi, f_left_hi = 1.00, f_one
            right_lo, f_right_lo = 1.00, f_one
        elif t_pivot > 1.00 and _diff(t_pivot) < 0.0:
            # Both roots lie above 1.00: report the one nearest 1.00 (bracket 1.00..pivot).
            left_hi, f_left_hi = 1.00, f_one
            right_lo, f_right_lo = 1.00, f_one
            right_hi, f_right_hi = t_pivot, _diff(t_pivot)
        else:
            return float("nan"), float("nan"), True, True
    else:
        f_piv = _diff(t_pivot)
        left_hi, f_left_hi = t_pivot, f_piv
        right_lo, f_right_lo = t_pivot, f_piv

    t_low, oob_low = _solve_root_in_bracket(_diff, left_lo, left_hi, f_left_lo, f_left_hi)
    t_high, oob_high = _solve_root_in_bracket(_diff, right_lo, right_hi, f_right_lo, f_right_hi)
    return t_low, t_high, oob_low, oob_high


def solve_bidirectional_teq(
    base_val_npz: Path,
    target_val_npz: Path,
) -> dict[str, float]:
    """Solve left (<1.0) and right (>1.0) Base temperatures matching ``target(1.0)`` PPL."""
    base_eval = _ValLogitEvaluator(base_val_npz)
    target_eval = _ValLogitEvaluator(target_val_npz)
    base_fit = _fit_continuous_from_evaluator(base_eval)
    target_ppl = target_eval.ppl(1.00)

    teq_low, teq_high, oob_low, oob_high = _solve_two_arms(
        base_eval,
        target_ppl=target_ppl,
        t_pivot=base_fit["t_nll_cont"],
        strict_unit_split=True,
    )
    ppl_low = base_eval.ppl(teq_low) if math.isfinite(teq_low) else float("nan")
    ppl_high = base_eval.ppl(teq_high) if math.isfinite(teq_high) else float("nan")
    oob_any = oob_low or oob_high

    return {
        "teq_low": teq_low,
        "teq_high": teq_high,
        "target_ppl": float(target_ppl),
        "base_ppl_t1": float(base_fit["ppl_at_t1"]),
        "ppl_at_teq_low": ppl_low,
        "ppl_at_teq_high": ppl_high,
        "out_of_bounds": float(1.0 if oob_any else 0.0),
        "out_of_bounds_low": float(1.0 if oob_low else 0.0),
        "out_of_bounds_high": float(1.0 if oob_high else 0.0),
    }


def solve_common_reachable_ppl(
    val_npz_by_stage: Mapping[StageName, Path],
) -> dict[str, object]:
    """Find common reachable minimum PPL floor across stages and solve both arms per stage."""
    if not val_npz_by_stage:
        raise ValueError("val_npz_by_stage must not be empty.")

    evaluators: dict[StageName, _ValLogitEvaluator] = {}
    fits: dict[StageName, dict[str, float]] = {}
    for stage, npz_path in val_npz_by_stage.items():
        ev = _ValLogitEvaluator(npz_path)
        evaluators[stage] = ev
        fits[stage] = _fit_continuous_from_evaluator(ev)

    bottleneck_stage = max(
        val_npz_by_stage.keys(),
        key=lambda st: (fits[st]["ppl_at_t_nll_cont"], _STAGE_RANK.get(st, 99)),
    )
    ppl_common = float(fits[bottleneck_stage]["ppl_at_t_nll_cont"])

    per_stage: dict[StageName, dict[str, float]] = {}
    for stage in val_npz_by_stage:
        fit = fits[stage]
        t_opt = float(fit["t_nll_cont"])
        min_ppl = float(fit["ppl_at_t_nll_cont"])

        # Tangential minimum guard: never call brentq on the bottleneck stage (no sign change).
        if stage == bottleneck_stage or abs(min_ppl - ppl_common) <= 1e-12:
            t_common_low = t_opt
            t_common_high = t_opt
            oob = False
            is_bottleneck = 1.0 if stage == bottleneck_stage else 0.0
        else:
            t_common_low, t_common_high, oob_low, oob_high = _solve_two_arms(
                evaluators[stage],
                target_ppl=ppl_common,
                t_pivot=t_opt,
                strict_unit_split=False,
            )
            oob = oob_low or oob_high
            is_bottleneck = 0.0

        per_stage[stage] = {
            "t_nll_cont": t_opt,
            "ppl_at_t_nll_cont": min_ppl,
            "t_nll_grid": float(fit["t_nll_grid"]),
            "delta_nll_bits": float(fit["delta_nll_bits"]),
            "ppl_at_t1": float(fit["ppl_at_t1"]),
            "t_common_low": float(t_common_low),
            "t_common_high": float(t_common_high),
            "ppl_common": ppl_common,
            "out_of_bounds": float(1.0 if oob else 0.0),
            "is_bottleneck": is_bottleneck,
        }

    return {
        "ppl_common": ppl_common,
        "bottleneck_stage": str(bottleneck_stage),
        "bottleneck_t_nll_cont": float(fits[bottleneck_stage]["t_nll_cont"]),
        "stages": per_stage,
    }


def _interp_diff_bits_for_root(evaluator: _ValLogitEvaluator, t_root: float) -> float:
    """Compare nearest discrete 0.1-grid NLL against linear interpolation of adjacent points."""
    if not math.isfinite(t_root):
        return 0.0
    grid = FULL_TEMP_GRID
    t_clamped = min(max(float(t_root), grid[0]), grid[-1])
    t_nearest = min(grid, key=lambda g: (round(abs(g - t_clamped), 12), round(abs(g - 1.0), 12), g))

    lo_idx = 0
    for idx in range(len(grid) - 1):
        if grid[idx] <= t_clamped <= grid[idx + 1] + 1e-12:
            lo_idx = idx
            break
    else:
        lo_idx = len(grid) - 2
    t_lo = grid[lo_idx]
    t_hi = grid[lo_idx + 1]
    w = (t_clamped - t_lo) / (t_hi - t_lo) if t_hi > t_lo else 0.0
    w = min(max(w, 0.0), 1.0)

    nll_map = evaluator.mean_nll_bits_batch((t_nearest, t_lo, t_hi))
    nll_nearest = nll_map[t_nearest]
    nll_interp = (1.0 - w) * nll_map[t_lo] + w * nll_map[t_hi]
    return float(abs(nll_nearest - nll_interp))


def build_val_logits_calibration_rows(
    family: FamilyName,
    val_npz_by_stage: Mapping[StageName, Path],
) -> pd.DataFrame:
    """Build ``val_logits_calibration.csv`` rows for all stages of a family."""
    if "base" not in val_npz_by_stage:
        raise KeyError("val_npz_by_stage must include 'base' to solve bidirectional T_eq.")

    evaluators = {st: _ValLogitEvaluator(p) for st, p in val_npz_by_stage.items()}
    common_res = solve_common_reachable_ppl(val_npz_by_stage)
    stages_common = cast(dict[StageName, dict[str, float]], common_res["stages"])
    ppl_common = float(cast(float, common_res["ppl_common"]))
    base_eval = evaluators["base"]
    base_t_opt = float(stages_common["base"]["t_nll_cont"])

    ordered_stages = [st for st in _STAGE_ORDER if st in val_npz_by_stage]
    rows: list[dict[str, object]] = []
    for stage in ordered_stages:
        st_info = stages_common[stage]
        st_eval = evaluators[stage]
        if stage == "base":
            teq_low = float("nan")
            teq_high = float("nan")
            teq_oob = False
        else:
            target_ppl = st_eval.ppl(1.00)
            teq_low, teq_high, oob_low, oob_high = _solve_two_arms(
                base_eval,
                target_ppl=target_ppl,
                t_pivot=base_t_opt,
                strict_unit_split=True,
            )
            teq_oob = oob_low or oob_high

        interp_diffs = [
            _interp_diff_bits_for_root(st_eval, st_info["t_nll_cont"]),
            _interp_diff_bits_for_root(st_eval, st_info["t_common_low"]),
            _interp_diff_bits_for_root(st_eval, st_info["t_common_high"]),
        ]
        if math.isfinite(teq_low):
            interp_diffs.append(_interp_diff_bits_for_root(base_eval, teq_low))
        if math.isfinite(teq_high):
            interp_diffs.append(_interp_diff_bits_for_root(base_eval, teq_high))

        rows.append(
            {
                "family": family,
                "stage": stage,
                "t_nll_cont": float(st_info["t_nll_cont"]),
                "ppl_at_t_nll_cont": float(st_info["ppl_at_t_nll_cont"]),
                "t_nll_grid": float(st_info["t_nll_grid"]),
                "delta_nll_bits": float(st_info["delta_nll_bits"]),
                "teq_low_base": teq_low,
                "teq_high_base": teq_high,
                "t_common_low": float(st_info["t_common_low"]),
                "t_common_high": float(st_info["t_common_high"]),
                "ppl_common": ppl_common,
                "out_of_bounds": bool(teq_oob or bool(st_info["out_of_bounds"])),
                "interp_max_diff_bits": float(max(interp_diffs)),
            }
        )

    return pd.DataFrame(rows, columns=list(VAL_LOGITS_CALIBRATION_COLUMNS))


def _map_root_to_available_temp(
    t_root: float,
    available_temps: Sequence[float],
    *,
    context: str,
) -> float:
    if not math.isfinite(t_root):
        return float("nan")
    if not available_temps:
        raise ValueError(f"No temperature columns available in inference table for {context}")
    nearest = min(
        available_temps,
        key=lambda t: (round(abs(float(t) - t_root), 12), round(abs(float(t) - 1.0), 12), float(t)),
    )
    if abs(float(nearest) - t_root) > 0.05 + 1e-9:
        logger.warning(
            "Continuous root T=%.4f for %s exceeds 0.05 tolerance of nearest grid column T=%.2f.",
            t_root,
            context,
            nearest,
        )
    return float(nearest)


def _extract_aligned_contrast_table(
    frame_df: pd.DataFrame,
    results_df: pd.DataFrame,
    obs_ll_df: pd.DataFrame,
    *,
    alt_prefix: str,
    base_prefix: str,
) -> pd.DataFrame:
    alt_df = _select_jobs_by_prefix(results_df, alt_prefix)
    base_df = _select_jobs_by_prefix(results_df, base_prefix)
    alt_by_fold = {_extract_fold_id(row): row for _, row in alt_df.iterrows()}
    base_by_fold = {_extract_fold_id(row): row for _, row in base_df.iterrows()}
    obs_job_ids = obs_ll_df["job_id"].astype(str)

    valid_alt_jobs: list[str] = []
    valid_base_jobs: list[str] = []
    for fid in sorted(set(alt_by_fold) & set(base_by_fold)):
        arow = alt_by_fold[fid]
        brow = base_by_fold[fid]
        ajid = str(arow["job_id"])
        bjid = str(brow["job_id"])
        a_ok = bool(arow.get("converged", False)) and np.isfinite(
            _to_float_or_nan(arow.get("mean_loglik"))
        )
        b_ok = bool(brow.get("converged", False)) and np.isfinite(
            _to_float_or_nan(brow.get("mean_loglik"))
        )
        a_obs = obs_ll_df.loc[obs_job_ids == ajid, "loglik"]
        b_obs = obs_ll_df.loc[obs_job_ids == bjid, "loglik"]
        if (
            a_ok
            and b_ok
            and not a_obs.empty
            and not b_obs.empty
            and np.all(np.isfinite(a_obs.to_numpy(dtype=np.float64)))
            and np.all(np.isfinite(b_obs.to_numpy(dtype=np.float64)))
        ):
            valid_alt_jobs.append(ajid)
            valid_base_jobs.append(bjid)

    if not valid_alt_jobs:
        return pd.DataFrame(columns=["subject_id", "text_id", "word_id", "group_id", "d_i"])

    alt_obs = obs_ll_df.loc[obs_job_ids.isin(valid_alt_jobs), ["row_uid", "loglik"]].rename(
        columns={"loglik": "alt_ll"}
    )
    base_obs = obs_ll_df.loc[obs_job_ids.isin(valid_base_jobs), ["row_uid", "loglik"]].rename(
        columns={"loglik": "base_ll"}
    )
    keys = pd.DataFrame(
        {
            "row_uid": pd.to_numeric(frame_df["row_uid"], errors="raise").astype(np.int64),
            "subject_id": frame_df["subject_id"].astype(str),
            "text_id": frame_df["text_id"].astype(str),
            "word_id": pd.to_numeric(frame_df["word_id"], errors="raise").astype(np.int32),
            "group_id": frame_df["group_id"].astype(str),
            "_pos": np.arange(len(frame_df), dtype=np.int64),
        }
    )
    paired = (
        keys.merge(base_obs, on="row_uid", how="inner", sort=False)
        .merge(alt_obs, on="row_uid", how="inner", sort=False)
        .sort_values("_pos", kind="mergesort")
        .reset_index(drop=True)
    )
    paired["d_i"] = paired["alt_ll"].to_numpy(dtype=np.float64) - paired["base_ll"].to_numpy(
        dtype=np.float64
    )
    return paired.loc[:, ["subject_id", "text_id", "word_id", "group_id", "d_i"]]


def _paired_contrast_stats(
    eval_aligned: pd.DataFrame,
    ref_aligned: pd.DataFrame,
) -> tuple[float, float, float, float]:
    if eval_aligned.empty or ref_aligned.empty:
        return float("nan"), float("nan"), float("nan"), float("nan")
    paired = eval_aligned.merge(
        ref_aligned.loc[:, ["subject_id", "text_id", "word_id", "d_i"]].rename(
            columns={"d_i": "d_ref"}
        ),
        on=["subject_id", "text_id", "word_id"],
        how="inner",
        sort=False,
    )
    if paired.empty:
        return float("nan"), float("nan"), float("nan"), float("nan")
    diffs = paired["d_i"].to_numpy(dtype=np.float64) - paired["d_ref"].to_numpy(dtype=np.float64)
    clusters = paired["group_id"].astype(str).to_numpy()
    boot = cluster_bootstrap_delta(diffs, clusters, n_boot=2000, seed=42)
    p_perm = cluster_permutation_pvalue(diffs, clusters, n_perm=5000, seed=42)
    return (
        float(boot["mean"]),
        float(boot["boot_ci_low"]),
        float(boot["boot_ci_high"]),
        float(p_perm),
    )


def evaluate_equal_ppl_suite(
    family: FamilyName,
    corpus: CorpusName,
    teq_rows: pd.DataFrame,
    processed_root: Path,
    outputs_root: Path,
    work_dir: Path,
    julia_bin: str = "julia",
    force: bool = False,
) -> pd.DataFrame:
    """Run ``pairwise_teq`` and ``common_ppl`` suites with ``M1`` and ``M1_pmean``."""
    if teq_rows.empty:
        return pd.DataFrame(columns=list(TEQ_EQUAL_PPL_COLUMNS))

    fam_rows = (
        teq_rows[teq_rows["family"].astype(str) == family].copy()
        if "family" in teq_rows.columns
        else teq_rows.copy()
    )
    if fam_rows.empty:
        return pd.DataFrame(columns=list(TEQ_EQUAL_PPL_COLUMNS))
    row_by_stage: dict[str, pd.Series] = {
        str(r["stage"]): r for _, r in fam_rows.iterrows()
    }

    texts_path = processed_root / f"{corpus}_texts.parquet"
    rt_path = processed_root / f"{corpus}_rt.parquet"
    texts_df = pd.read_parquet(texts_path)
    rt_df = pd.read_parquet(rt_path)
    cfg = ModelingConfig()

    inf_by_stage: dict[StageName, pd.DataFrame] = {}
    temps_by_stage: dict[StageName, tuple[float, ...]] = {}
    for st in _STAGE_ORDER:
        if st not in row_by_stage:
            continue
        inf_path = outputs_root / "inference" / family / st / f"{corpus}.parquet"
        if not inf_path.is_file():
            raise FileNotFoundError(
                sanitize_error_text(f"Missing inference Parquet: {inf_path}")
            )
        inf_df = pd.read_parquet(inf_path)
        tail_dir = outputs_root / "temperature" / "tail_scans" / family / st
        tail_paths = [
            p
            for p in (tail_dir / f"{corpus}_low.parquet", tail_dir / f"{corpus}_high.parquet")
            if p.is_file()
        ]
        if tail_paths:
            inf_df, avail_temps = merge_tail_scan_columns(inf_df, tail_paths)
        else:
            avail_temps = _extract_available_temps(inf_df)
        inf_by_stage[st] = inf_df
        temps_by_stage[st] = avail_temps

    cell_cache: dict[tuple[StageName, float], _CellEvalOutput] = {}

    def _run_stage_at_temp(stage_name: StageName, temp_val: float) -> _CellEvalOutput:
        key = (stage_name, round(float(temp_val), 2))
        if key in cell_cache:
            return cell_cache[key]

        inf_df = inf_by_stage[stage_name]
        frame_df = prepare_modeling_frame(rt_df, inf_df, texts_df, cfg, temp=key[1])
        if frame_df.empty:
            raise ValueError(
                f"Empty modeling frame for equal-PPL ({family}/{stage_name}/{corpus} "
                f"T={key[1]:.2f})"
            )
        modality = cast(Literal["eye_tracking", "spr"], str(frame_df["modality"].iloc[0]))
        n_splits = _resolve_outer_n_splits(frame_df, corpus)
        splits = build_cv_splits(frame_df, cv_type="group", n_splits=n_splits, seed=cfg.seed)
        base_cov = _build_base_covariates(frame_df, modality)
        m1_cov = [*base_cov, "surp", "surp_prev1", "surp_prev2"]
        model_specs: list[dict[str, object]] = [
            {"model_code": "M0", "fixed_cols": list(base_cov), "family": "gaussian"},
            {"model_code": "M1", "fixed_cols": list(m1_cov), "family": "gaussian"},
            {
                "model_code": "M0_pmean",
                "fixed_cols": [*base_cov, "passage_mean_surp"],
                "family": "gaussian",
            },
            {
                "model_code": "M1_pmean",
                "fixed_cols": [*m1_cov, "passage_mean_surp"],
                "family": "gaussian",
            },
        ]
        fold_frame, jobs = build_model_jobs(frame_df, splits, model_specs, cv_type="group")
        cell_dir = (
            work_dir
            / f"teq__{corpus}__{family}__{stage_name}__{temp_col_suffix(key[1])}"
        )
        results_df, obs_ll_df = run_julia_batch(
            fold_frame, jobs, cell_dir, julia_bin=julia_bin, force=force
        )
        comp_m1, diffs_m1 = aggregate_comparison(
            family=family,
            stage=stage_name,
            corpus=corpus,
            modality=modality,
            cv_type="group",
            variant="equal_ppl",
            contrast_name="M1-M0",
            frame_df=fold_frame,
            results_df=results_df,
            obs_ll_df=obs_ll_df,
            alt_job_prefix="M1",
            base_job_prefix="M0",
        )
        comp_pmean, diffs_pmean = aggregate_comparison(
            family=family,
            stage=stage_name,
            corpus=corpus,
            modality=modality,
            cv_type="group",
            variant="equal_ppl",
            contrast_name="M1_pmean-M0_pmean",
            frame_df=fold_frame,
            results_df=results_df,
            obs_ll_df=obs_ll_df,
            alt_job_prefix="M1_pmean",
            base_job_prefix="M0_pmean",
        )
        aligned_m1 = _extract_aligned_contrast_table(
            fold_frame, results_df, obs_ll_df, alt_prefix="M1", base_prefix="M0"
        )
        aligned_pmean = _extract_aligned_contrast_table(
            fold_frame, results_df, obs_ll_df, alt_prefix="M1_pmean", base_prefix="M0_pmean"
        )
        out_cell = _CellEvalOutput(
            frame_df=fold_frame,
            results_df=results_df,
            obs_ll_df=obs_ll_df,
            comp_m1=comp_m1,
            diffs_m1=diffs_m1,
            aligned_m1=aligned_m1,
            comp_pmean=comp_pmean,
            diffs_pmean=diffs_pmean,
            aligned_pmean=aligned_pmean,
        )
        cell_cache[key] = out_cell
        return out_cell

    out_rows: list[dict[str, object]] = []
    target_stages: list[StageName] = [
        st for st in ("sft", "dpo", "rlvr") if st in row_by_stage
    ]

    # 1. Pairwise T_eq: Base(T_eq^(low/high)) vs Stage(1.0)
    if "base" in row_by_stage and target_stages:
        base_avail = temps_by_stage["base"]
        target_t1_cells: dict[StageName, _CellEvalOutput] = {}
        for st in target_stages:
            t1_mapped = _map_root_to_available_temp(
                1.00, temps_by_stage[st], context=f"{family}/{st}/{corpus} T=1.00"
            )
            target_t1_cells[st] = _run_stage_at_temp(st, t1_mapped)

        for arm in ("low", "high"):
            col_name = "teq_low_base" if arm == "low" else "teq_high_base"
            for st in target_stages:
                t_root = float(row_by_stage[st][col_name])
                if not math.isfinite(t_root):
                    for mcode in ("M1", "M1_pmean"):
                        out_rows.append(
                            {
                                "family": family,
                                "corpus": corpus,
                                "comparison_type": "pairwise_teq",
                                "arm": arm,
                                "target_stage": st,
                                "model_code": mcode,
                                "temp_used": float("nan"),
                                "mean_delta_ll": float("nan"),
                                "boot_ci_low": float("nan"),
                                "boot_ci_high": float("nan"),
                                "diff_vs_target_or_base": float("nan"),
                                "diff_ci_low": float("nan"),
                                "diff_ci_high": float("nan"),
                                "p_perm": float("nan"),
                            }
                        )
                    continue

                temp_used = _map_root_to_available_temp(
                    t_root, base_avail, context=f"{family}/base/{corpus} teq_{arm}({st})"
                )
                base_cell = _run_stage_at_temp("base", temp_used)
                tgt_cell = target_t1_cells[st]

                for mcode, comp_b, al_b, al_t in (
                    ("M1", base_cell.comp_m1, base_cell.aligned_m1, tgt_cell.aligned_m1),
                    (
                        "M1_pmean",
                        base_cell.comp_pmean,
                        base_cell.aligned_pmean,
                        tgt_cell.aligned_pmean,
                    ),
                ):
                    diff_mean, diff_lo, diff_hi, diff_p = _paired_contrast_stats(al_b, al_t)
                    out_rows.append(
                        {
                            "family": family,
                            "corpus": corpus,
                            "comparison_type": "pairwise_teq",
                            "arm": arm,
                            "target_stage": st,
                            "model_code": mcode,
                            "temp_used": temp_used,
                            "mean_delta_ll": float(comp_b.mean_delta_ll),
                            "boot_ci_low": float(comp_b.boot_ci_low),
                            "boot_ci_high": float(comp_b.boot_ci_high),
                            "diff_vs_target_or_base": diff_mean,
                            "diff_ci_low": diff_lo,
                            "diff_ci_high": diff_hi,
                            "p_perm": diff_p,
                        }
                    )

    # 2. Common reachable PPL floor: all 4 stages at T_common^(low) and T_common^(high)
    all_present_stages = [st for st in _STAGE_ORDER if st in row_by_stage]
    for arm in ("low", "high"):
        col_name = "t_common_low" if arm == "low" else "t_common_high"
        base_common_cell: _CellEvalOutput | None = None
        if "base" in row_by_stage:
            base_root = float(row_by_stage["base"][col_name])
            if math.isfinite(base_root):
                base_temp = _map_root_to_available_temp(
                    base_root,
                    temps_by_stage["base"],
                    context=f"{family}/base/{corpus} t_common_{arm}",
                )
                base_common_cell = _run_stage_at_temp("base", base_temp)

        for st in all_present_stages:
            st_root = float(row_by_stage[st][col_name])
            if not math.isfinite(st_root):
                for mcode in ("M1", "M1_pmean"):
                    out_rows.append(
                        {
                            "family": family,
                            "corpus": corpus,
                            "comparison_type": "common_ppl",
                            "arm": arm,
                            "target_stage": st,
                            "model_code": mcode,
                            "temp_used": float("nan"),
                            "mean_delta_ll": float("nan"),
                            "boot_ci_low": float("nan"),
                            "boot_ci_high": float("nan"),
                            "diff_vs_target_or_base": float("nan"),
                            "diff_ci_low": float("nan"),
                            "diff_ci_high": float("nan"),
                            "p_perm": float("nan"),
                        }
                    )
                continue

            st_temp = _map_root_to_available_temp(
                st_root,
                temps_by_stage[st],
                context=f"{family}/{st}/{corpus} t_common_{arm}",
            )
            st_cell = _run_stage_at_temp(st, st_temp)
            for mcode, comp_s, al_s, al_b in (
                (
                    "M1",
                    st_cell.comp_m1,
                    st_cell.aligned_m1,
                    base_common_cell.aligned_m1 if base_common_cell is not None else None,
                ),
                (
                    "M1_pmean",
                    st_cell.comp_pmean,
                    st_cell.aligned_pmean,
                    base_common_cell.aligned_pmean if base_common_cell is not None else None,
                ),
            ):
                if st == "base" or al_b is None:
                    diff_mean = float("nan")
                    diff_lo = float("nan")
                    diff_hi = float("nan")
                    diff_p = float("nan")
                else:
                    diff_mean, diff_lo, diff_hi, diff_p = _paired_contrast_stats(al_s, al_b)
                out_rows.append(
                    {
                        "family": family,
                        "corpus": corpus,
                        "comparison_type": "common_ppl",
                        "arm": arm,
                        "target_stage": st,
                        "model_code": mcode,
                        "temp_used": st_temp,
                        "mean_delta_ll": float(comp_s.mean_delta_ll),
                        "boot_ci_low": float(comp_s.boot_ci_low),
                        "boot_ci_high": float(comp_s.boot_ci_high),
                        "diff_vs_target_or_base": diff_mean,
                        "diff_ci_low": diff_lo,
                        "diff_ci_high": diff_hi,
                        "p_perm": diff_p,
                    }
                )

    return pd.DataFrame(out_rows, columns=list(TEQ_EQUAL_PPL_COLUMNS))


def classify_h3_cell(row: Mapping[str, object]) -> str:
    """Classify a nested-CV T* cell into the locked 4-way H1/H3 interpretation matrix."""
    stage = str(row.get("stage", ""))
    if stage == "base":
        return "bozulma yok"

    def _flt(key: str) -> float:
        raw = row.get(key)
        if raw is None or isinstance(raw, bool):
            return float("nan")
        try:
            return float(raw)  # type: ignore[arg-type]
        except (TypeError, ValueError):
            return float("nan")

    mean_t1 = _flt("mean_delta_ll_t1")
    mean_tstar = _flt("mean_delta_ll_tstar")
    base_ll = _flt("base_delta_ll")
    delta_tstar_vs_t1 = _flt("delta_tstar_vs_t1")
    ci_high = _flt("ci_high")
    p_perm = _flt("p_perm")
    recovery = _flt("recovery")
    p_vs_base = _flt("p_perm_vs_base")

    if (
        not math.isfinite(delta_tstar_vs_t1)
        and math.isfinite(mean_tstar)
        and math.isfinite(mean_t1)
    ):
        delta_tstar_vs_t1 = mean_tstar - mean_t1
    if (
        not math.isfinite(recovery)
        and math.isfinite(mean_tstar)
        and math.isfinite(mean_t1)
        and math.isfinite(base_ll)
    ):
        recovery = compute_recovery_ratio(mean_tstar, mean_t1, base_ll)

    # Check H1 degradation: delta_vs_base < 0 (mean_t1 < base_ll) and (if set) p_vs_base < 0.05
    if (not math.isfinite(mean_t1)) or (not math.isfinite(base_ll)) or mean_t1 >= base_ll:
        return "bozulma yok"
    if math.isfinite(p_vs_base) and p_vs_base >= 0.05:
        return "bozulma yok"

    gain_sig = (
        math.isfinite(delta_tstar_vs_t1)
        and delta_tstar_vs_t1 > 0.0
        and math.isfinite(p_perm)
        and p_perm < 0.05
    )
    if not math.isfinite(recovery) or recovery < 0.20 or not gain_sig:
        return "yapısal kayma"

    # Full recovery: Recovery >= 0.75 and T* 95% CI overlaps Base
    tstar_ci_hi = _flt("tstar_ci_high")
    if not math.isfinite(tstar_ci_hi):
        if math.isfinite(ci_high):
            tstar_ci_hi = mean_t1 + ci_high
        else:
            tstar_ci_hi = mean_tstar
    base_ci_lo = _flt("base_ci_low")
    if not math.isfinite(base_ci_lo):
        base_ci_lo = base_ll

    if recovery >= 0.75 and tstar_ci_hi >= base_ci_lo:
        return "H1+H3 tam geri kazanım"

    if recovery >= 0.20 and gain_sig:
        return "kısmi geri kazanım"

    return "yapısal kayma"


def classify_h3_cell_matched(row: Mapping[str, object]) -> str:
    """4-way H3 class from a nested row merged with its matched row (``m_*`` keys).

    Same thresholds as the legacy path, expressed in ``Recovery_matched``; "CI overlaps Base"
    becomes ``Delta_matched`` 95% CI upper bound >= 0.
    """

    def _f(key: str) -> float:
        v = row.get(key)
        return (
            float(v)
            if isinstance(v, (int, float, np.number)) and not isinstance(v, bool)
            else float("nan")
        )

    t1_stage, t1_base = _f("ppp_stage_t1"), _f("ppp_base_t1")
    if not (math.isfinite(t1_stage) and math.isfinite(t1_base)) or t1_stage >= t1_base:
        return "bozulma yok"
    rec, d_t, p_t = _f("recovery_matched"), _f("delta_tstar_vs_t1"), _f("p_perm")
    gain_sig = math.isfinite(d_t) and d_t > 0.0 and math.isfinite(p_t) and p_t < 0.05
    if not math.isfinite(rec) or rec < 0.20 or not gain_sig:
        return "yapısal kayma"
    if rec >= 0.75 and _f("matched_ci_high") >= 0.0:
        return "H1+H3 tam geri kazanım"
    return "kısmi geri kazanım"


def _fmt(val: object, fmt: str = ".4f") -> str:
    if val is None or isinstance(val, bool) or not isinstance(val, (int, float, np.number)):
        return "-"
    fval = float(val)
    if not math.isfinite(fval):
        return "-"
    return format(fval, fmt)


def build_h3_matrix_report(
    nested_df: pd.DataFrame,
    teq_df: pd.DataFrame,
    out_path: Path,
    matched_df: pd.DataFrame | None = None,
) -> Path:
    """Write double-blind clean Markdown summary mapping results to the 4-way H3 matrix.

    Primary table: ``Delta_matched`` / ``Recovery_matched`` from ``matched_df``
    (``compute_matched_delta_table``); without it the matched cells are "-" and a note is printed.
    """
    lines: list[str] = [
        "# WP4.1–WP4.2 Sıcaklık Ölçeklemesi ve H3 Yorumlama Matrisi Raporu",
        "",
        "## Tanı Eşikleri (Önceden Kilitli 4'lü Matris)",
        "",
        "- **bozulma yok:** `PPP(S, 1.0) >= PPP(Base, 1.0)` (veya varsa `p_perm_vs_base >= 0.05`).",
        "- **H1+H3 tam geri kazanım:** H1 bozulması mevcut, `Recovery_matched >= 0.75`, "
        "`PPP(S, T*) > PPP(S, 1.0)` (`p_perm < 0.05`) ve "
        "$\\Delta_{\\text{matched}}$ %95 GA üst sınırı >= 0.",
        "- **kısmi geri kazanım:** H1 bozulması mevcut, `0.20 <= Recovery_matched < 0.75` "
        "(veya GA üst sınırı < 0 iken `Recovery_matched >= 0.75`), "
        "`PPP(S, T*) > PPP(S, 1.0)` ve `p_perm < 0.05`.",
        "- **yapısal kayma:** H1 bozulması mevcut, `Recovery_matched < 0.20` veya "
        "$T^*$ kazanımı istatistiksel olarak anlamsız.",
        "",
        "## 1. Veri Sızıntısız Nested-CV $T^*$ Sonuçları",
        "",
    ]

    class_counts: Counter[str] = Counter()
    mcols = {
        c: f"matched_{c}"
        for c in ("ci_low", "ci_high", "p_perm", "n_obs", "n_clusters", "n_dropped")
    }
    if matched_df is None:
        lines.extend(["matched sonucu yok: `matched_delta_results.csv` verilmedi.", ""])
        matched_lookup = pd.DataFrame(columns=["family", "corpus", "stage"])
    else:
        matched_lookup = matched_df.rename(columns=mcols)
    if nested_df.empty:
        lines.append("Nested-CV $T^*$ sonucu bulunamadı.")
    else:
        lines.extend(
            [
                "| Aile | Korpus | Aşama | Medyan / Mod $T^*$ | Sınır | PPP ($T=1.0$) "
                "| PPP ($T^*$) | $\\Delta_{\\text{matched}}$ | %95 GA | $p_{\\text{perm}}$ "
                "| Recovery_matched | Base PPP ($T^*_{\\text{Base}}$) "
                "| n_obs / küme / atılan | Tanı | Not |",
                "|---|---|---|---:|---|---:|---:|---:|---|---:|---:|---:|---|---|---|",
            ]
        )
        sorted_nested = nested_df.copy()
        sorted_nested["_s_rank"] = sorted_nested["stage"].map(lambda s: _STAGE_RANK.get(str(s), 99))
        sorted_nested = sorted_nested.sort_values(["family", "corpus", "_s_rank"], kind="mergesort")
        merged = sorted_nested.merge(
            matched_lookup.drop(columns=["ppp_stage_t1", "ppp_base_t1"], errors="ignore"),
            on=["family", "corpus", "stage"],
            how="left",
            suffixes=("", "_m"),
        )
        for _, row in merged.iterrows():
            row_dict = {str(k): v for k, v in row.items()}
            has_m = bool(pd.notna(row_dict.get("delta_matched")))
            if str(row["stage"]) == "base":
                diag = "bozulma yok"
            elif has_m:
                diag = classify_h3_cell_matched(
                    {
                        **row_dict,
                        "ppp_stage_t1": row_dict["mean_delta_ll_t1"],
                        "ppp_base_t1": row_dict["base_delta_ll"],
                    }
                )
            else:
                diag = "-"
            if diag != "-":
                class_counts[diag] += 1
            st_lbl = _STAGE_DISPLAY.get(str(row["stage"]), str(row["stage"]))
            tstar_lbl = (
                f"{_fmt(row.get('median_tstar'), '.2f')} / {_fmt(row.get('mode_tstar'), '.2f')}"
            )
            ci_lbl = f"[{_fmt(row.get('matched_ci_low'))}, {_fmt(row.get('matched_ci_high'))}]"
            cnt = (
                f"{_fmt(row.get('matched_n_obs'), '.0f')} / "
                f"{_fmt(row.get('matched_n_clusters'), '.0f')}"
                f" / {_fmt(row.get('matched_n_dropped'), '.0f')}"
            )
            note = row_dict.get("bound_note")
            lines.append(
                f"| {row['family']} | {row['corpus']} | {st_lbl} | {tstar_lbl} | "
                f"{row.get('boundary_hit', 'none')} | {_fmt(row.get('mean_delta_ll_t1'))} | "
                f"{_fmt(row.get('mean_delta_ll_tstar'))} | {_fmt(row.get('delta_matched'))} | "
                f"{ci_lbl} | {_fmt(row.get('matched_p_perm'))} | "
                f"{_fmt(row.get('recovery_matched'), '.3f')} | "
                f"{_fmt(row.get('ppp_base_tstar'))} | {cnt} | {diag} | "
                f"{note if isinstance(note, str) else ''} |"
            )

    lines.extend(["", "## 2. Eşit-PPL Kontrolü ($T_{\\text{eq}}$ ve Ortak PPL Tabanı)", ""])
    if teq_df.empty:
        lines.append("Eşit-PPL ($T_{\\text{eq}}$ / `common_ppl`) sonucu bulunamadı.")
    else:
        lines.extend(
            [
                "| Aile | Korpus | Karşılaştırma | Kol | Aşama | Model | $T$ | Mean $\\Delta$LL "
                "| %95 GA | Fark (vs Hedef/Base) | Fark %95 GA | $p_{\\text{perm}}$ |",
                "|---|---|---|---|---|---|---:|---:|---|---:|---|---:|",
            ]
        )
        for _, row in teq_df.iterrows():
            st_lbl = _STAGE_DISPLAY.get(str(row["target_stage"]), str(row["target_stage"]))
            boot_ci = f"[{_fmt(row.get('boot_ci_low'))}, {_fmt(row.get('boot_ci_high'))}]"
            diff_ci = f"[{_fmt(row.get('diff_ci_low'))}, {_fmt(row.get('diff_ci_high'))}]"
            lines.append(
                f"| {row['family']} | {row['corpus']} | {row['comparison_type']} | "
                f"{row['arm']} | {st_lbl} | {row['model_code']} | "
                f"{_fmt(row.get('temp_used'), '.2f')} | {_fmt(row.get('mean_delta_ll'))} | "
                f"{boot_ci} | {_fmt(row.get('diff_vs_target_or_base'))} | {diff_ci} | "
                f"{_fmt(row.get('p_perm'))} |"
            )

    lines.extend(["", "## 3. Hücre Dağılımı ve Çift-Kör Hijyen", ""])
    for label in (
        "H1+H3 tam geri kazanım",
        "kısmi geri kazanım",
        "yapısal kayma",
        "bozulma yok",
    ):
        lines.append(f"- **{label}:** {class_counts.get(label, 0)} hücre")
    lines.append("- Çift kör hijyen: raporda kişisel ev dizini veya kullanıcı adı bulunmaz.")
    lines.append("")

    rendered = sanitize_error_text("\n".join(lines))
    _write_text_atomic(out_path, rendered)
    return out_path
