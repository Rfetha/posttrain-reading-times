"""CLI orchestrator for WP3.1-WP3.2 LME/CV primary, sensitivity, and Gate 1 outputs."""

from __future__ import annotations

import argparse
import json
import logging
import os
from collections.abc import Sequence
from dataclasses import asdict, fields
from pathlib import Path
from typing import Literal, cast

import numpy as np
import pandas as pd

import posttrain_rt.lme_cv as lme_cv
from posttrain_rt.config import (
    OPEN_CORPORA,
    CheckpointSpec,
    CorpusName,
    FamilyName,
    StageName,
    iter_checkpoints,
)

logger = logging.getLogger(__name__)

_ALL_CORPUS_CHOICES: tuple[CorpusName, ...] = (
    "provo",
    "geco",
    "meco_en",
    "natural_stories",
    "dundee",
)
_STAGE_ORDER: dict[StageName, int] = {"base": 0, "sft": 1, "dpo": 2, "rlvr": 3}
_LOTO_CORPORA: frozenset[str] = frozenset({"meco_en", "natural_stories"})
_COMPARISON_COLUMNS: list[str] = [f.name for f in fields(lme_cv.ComparisonResult)]


class _VariantSpec:
    """Definition of a primary or sensitivity LME/CV variant."""

    __slots__ = (
        "name",
        "cfg",
        "cv_type",
        "corpus_scope",
        "stage_scope",
        "model_kind",
        "contrasts",
    )

    def __init__(
        self,
        *,
        name: str,
        cfg: lme_cv.ModelingConfig,
        cv_type: Literal["group", "subject"],
        corpus_scope: Literal["all", "eye_tracking", "geco", "provo"],
        stage_scope: Literal["all", "base_rlvr"],
        model_kind: Literal["linear", "skipped", "quadratic", "random_slopes"],
        contrasts: tuple[tuple[str, str, str], ...],
    ) -> None:
        self.name = name
        self.cfg = cfg
        self.cv_type = cv_type
        self.corpus_scope = corpus_scope
        self.stage_scope = stage_scope
        self.model_kind = model_kind
        self.contrasts = contrasts


_PRIMARY_SPEC = _VariantSpec(
    name="primary",
    cfg=lme_cv.ModelingConfig(rt_metric="first_pass", target_type="rt", log_transform=False),
    cv_type="group",
    corpus_scope="all",
    stage_scope="all",
    model_kind="linear",
    contrasts=(("M1-M0", "M1", "M0"),),
)

_SENSITIVITY_SPECS: tuple[_VariantSpec, ...] = (
    _VariantSpec(
        name="log_rt",
        cfg=lme_cv.ModelingConfig(rt_metric="first_pass", target_type="rt", log_transform=True),
        cv_type="group",
        corpus_scope="all",
        stage_scope="all",
        model_kind="linear",
        contrasts=(("M1-M0", "M1", "M0"),),
    ),
    _VariantSpec(
        name="go_past",
        cfg=lme_cv.ModelingConfig(rt_metric="go_past", target_type="rt", log_transform=False),
        cv_type="group",
        corpus_scope="eye_tracking",
        stage_scope="all",
        model_kind="linear",
        contrasts=(("M1-M0", "M1", "M0"),),
    ),
    _VariantSpec(
        name="total",
        cfg=lme_cv.ModelingConfig(rt_metric="total", target_type="rt", log_transform=False),
        cv_type="group",
        corpus_scope="eye_tracking",
        stage_scope="all",
        model_kind="linear",
        contrasts=(("M1-M0", "M1", "M0"),),
    ),
    _VariantSpec(
        name="skipped_glmm",
        cfg=lme_cv.ModelingConfig(
            rt_metric="first_pass", target_type="skipped", log_transform=False
        ),
        cv_type="group",
        corpus_scope="eye_tracking",
        stage_scope="all",
        model_kind="skipped",
        contrasts=(("M1_skip-M0_skip", "M1_skip", "M0_skip"),),
    ),
    _VariantSpec(
        name="quadratic",
        cfg=lme_cv.ModelingConfig(rt_metric="first_pass", target_type="rt", log_transform=False),
        cv_type="group",
        corpus_scope="all",
        stage_scope="all",
        model_kind="quadratic",
        contrasts=(("M1_quad-M0", "M1_quad", "M0"), ("M1_quad-M1", "M1_quad", "M1")),
    ),
    _VariantSpec(
        name="random_slopes",
        cfg=lme_cv.ModelingConfig(rt_metric="first_pass", target_type="rt", log_transform=False),
        cv_type="group",
        corpus_scope="all",
        stage_scope="all",
        model_kind="random_slopes",
        contrasts=(("M1_rs-M0", "M1_rs", "M0"),),
    ),
    _VariantSpec(
        name="subject_cv",
        cfg=lme_cv.ModelingConfig(rt_metric="first_pass", target_type="rt", log_transform=False),
        cv_type="subject",
        corpus_scope="all",
        stage_scope="all",
        model_kind="linear",
        contrasts=(("M1-M0", "M1", "M0"),),
    ),
    _VariantSpec(
        name="no_window_boundary",
        cfg=lme_cv.ModelingConfig(
            rt_metric="first_pass",
            target_type="rt",
            log_transform=False,
            exclude_window_boundary=True,
        ),
        cv_type="group",
        corpus_scope="geco",
        stage_scope="all",
        model_kind="linear",
        contrasts=(("M1-M0", "M1", "M0"),),
    ),
    _VariantSpec(
        name="minimal_chat",
        cfg=lme_cv.ModelingConfig(rt_metric="first_pass", target_type="rt", log_transform=False),
        cv_type="group",
        corpus_scope="provo",
        stage_scope="base_rlvr",
        model_kind="linear",
        contrasts=(("M1-M0", "M1", "M0"),),
    ),
)


class _CellOutput:
    """Intermediate frame, Julia outputs, and aggregated contrasts for one run cell."""

    __slots__ = ("frame_df", "results_df", "obs_ll_df", "comparisons")

    def __init__(
        self,
        *,
        frame_df: pd.DataFrame,
        results_df: pd.DataFrame,
        obs_ll_df: pd.DataFrame,
        comparisons: dict[str, tuple[lme_cv.ComparisonResult, np.ndarray]],
    ) -> None:
        self.frame_df = frame_df
        self.results_df = results_df
        self.obs_ll_df = obs_ll_df
        self.comparisons = comparisons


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


def _build_parser(default_root: Path) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run WP3.1-WP3.2 cross-validated LME/GLMM primary and sensitivity suites."
    )
    parser.add_argument(
        "--corpora",
        nargs="+",
        choices=list(_ALL_CORPUS_CHOICES),
        default=None,
        help="Corpora to model (default: all 4 open corpora).",
    )
    parser.add_argument(
        "--family",
        choices=["olmo2_7b", "olmo3_7b", "all"],
        default="all",
        help="Model family filter (default: all).",
    )
    parser.add_argument(
        "--stage",
        choices=["base", "sft", "dpo", "rlvr", "all"],
        default="all",
        help="Post-training stage filter (default: all).",
    )
    parser.add_argument(
        "--suite",
        choices=["primary", "sensitivity", "all"],
        default="primary",
        help="Which suite to execute (default: primary).",
    )
    parser.add_argument(
        "--skip-minimal-chat",
        action="store_true",
        help="Skip minimal_chat variant in sensitivity suite if pilot inference files are absent.",
    )
    parser.add_argument(
        "--julia-bin",
        type=str,
        default="julia",
        help="Path or name of Julia executable (default: julia).",
    )
    parser.add_argument(
        "--processed-dir",
        type=Path,
        default=default_root / "data" / "processed",
        help="Processed corpus Parquet directory (default: data/processed).",
    )
    parser.add_argument(
        "--inference-dir",
        type=Path,
        default=default_root / "outputs" / "inference",
        help="Raw inference Parquet directory (default: outputs/inference).",
    )
    parser.add_argument(
        "--pilot-dir",
        type=Path,
        default=default_root / "outputs" / "pilot" / "runs" / "minimal_chat" / "inference",
        help="Minimal-chat pilot inference directory.",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=default_root / "outputs" / "lme_cv",
        help="Output directory for summary CSVs and Gate 1 report (default: outputs/lme_cv).",
    )
    parser.add_argument(
        "--work-dir",
        type=Path,
        default=None,
        help="Julia batch work directory root (default: <out-dir>/runs).",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Re-run Julia batches even when SHA-256 run manifests are valid.",
    )
    return parser


def _filter_corpora(
    requested: Sequence[CorpusName],
    scope: Literal["all", "eye_tracking", "geco", "provo"],
) -> list[CorpusName]:
    if scope == "all":
        return list(requested)
    if scope == "eye_tracking":
        return [c for c in requested if c != "natural_stories"]
    if scope == "geco":
        return [c for c in requested if c == "geco"]
    if scope == "provo":
        return [c for c in requested if c == "provo"]
    raise ValueError(f"Unsupported corpus_scope: {scope!r}")


def _filter_specs(
    specs: Sequence[CheckpointSpec],
    scope: Literal["all", "base_rlvr"],
) -> list[CheckpointSpec]:
    if scope == "all":
        return list(specs)
    if scope == "base_rlvr":
        return [cp for cp in specs if cp.stage in ("base", "rlvr")]
    raise ValueError(f"Unsupported stage_scope: {scope!r}")


def _validate_inputs(
    corpora: Sequence[CorpusName],
    specs: Sequence[CheckpointSpec],
    suite: Literal["primary", "sensitivity", "all"],
    skip_minimal_chat: bool,
    processed_dir: Path,
    inference_dir: Path,
    pilot_dir: Path,
) -> None:
    missing_files: list[str] = []
    for corpus in corpora:
        for suffix in ("texts", "rt"):
            p = processed_dir / f"{corpus}_{suffix}.parquet"
            if not p.is_file():
                missing_files.append(f"processed/{corpus}_{suffix}.parquet")

    for cp in specs:
        for corpus in corpora:
            p = inference_dir / cp.family / cp.stage / f"{corpus}.parquet"
            if not p.is_file():
                missing_files.append(f"inference/{cp.family}/{cp.stage}/{corpus}.parquet")

    if missing_files:
        preview = ", ".join(missing_files[:6])
        more = f" (+{len(missing_files) - 6} more)" if len(missing_files) > 6 else ""
        raise FileNotFoundError(
            lme_cv.sanitize_error_text(f"Missing required input Parquet files: {preview}{more}")
        )

    if suite in ("sensitivity", "all") and not skip_minimal_chat and "provo" in corpora:
        mc_specs = _filter_specs(specs, "base_rlvr")
        missing_mc: list[str] = []
        for cp in mc_specs:
            mc_path = pilot_dir / cp.family / cp.stage / "provo.parquet"
            if not mc_path.is_file():
                missing_mc.append(f"{cp.family}/{cp.stage}/provo.parquet")
        if missing_mc:
            raise FileNotFoundError(
                lme_cv.sanitize_error_text(
                    "Missing required minimal_chat pilot Parquet files for sensitivity suite: "
                    f"{', '.join(missing_mc)}. Pass --skip-minimal-chat to omit minimal_chat."
                )
            )


def _build_model_specs(
    frame_df: pd.DataFrame,
    modality: Literal["eye_tracking", "spr"],
    model_kind: Literal["linear", "skipped", "quadratic", "random_slopes"],
) -> list[dict[str, object]]:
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

    surp_terms = ["surp", "surp_prev1", "surp_prev2"]
    m1_cov = base_cov + surp_terms

    if model_kind == "linear":
        return [
            {"model_code": "M0", "fixed_cols": list(base_cov), "family": "gaussian"},
            {"model_code": "M1", "fixed_cols": list(m1_cov), "family": "gaussian"},
        ]
    if model_kind == "skipped":
        return [
            {"model_code": "M0_skip", "fixed_cols": list(base_cov), "family": "binomial"},
            {"model_code": "M1_skip", "fixed_cols": list(m1_cov), "family": "binomial"},
        ]
    if model_kind == "quadratic":
        return [
            {"model_code": "M0", "fixed_cols": list(base_cov), "family": "gaussian"},
            {"model_code": "M1", "fixed_cols": list(m1_cov), "family": "gaussian"},
            {
                "model_code": "M1_quad",
                "fixed_cols": list(m1_cov),
                "quad_cols": list(surp_terms),
                "family": "gaussian",
            },
        ]
    if model_kind == "random_slopes":
        return [
            {"model_code": "M0", "fixed_cols": list(base_cov), "family": "gaussian"},
            {"model_code": "M1_rs", "fixed_cols": list(m1_cov), "family": "gaussian"},
        ]
    raise ValueError(f"Unsupported model_kind: {model_kind!r}")


def _resolve_n_splits(
    frame_df: pd.DataFrame,
    corpus: CorpusName,
    cv_type: Literal["group", "subject"],
) -> int:
    if cv_type == "group" and corpus in _LOTO_CORPORA:
        return max(2, int(frame_df["group_id"].nunique()))
    return 10


def _aligned_full_diffs(
    frame_df: pd.DataFrame,
    results_df: pd.DataFrame,
    obs_ll_df: pd.DataFrame,
    alt_prefix: str,
    base_prefix: str,
    paired_diffs: np.ndarray,
) -> np.ndarray:
    """Align valid-fold diffs to full ``frame_df`` indices (NaN for failed folds)."""
    if len(paired_diffs) == len(frame_df):
        return paired_diffs

    alt_df = lme_cv._select_jobs_by_prefix(results_df, alt_prefix)
    base_df = lme_cv._select_jobs_by_prefix(results_df, base_prefix)
    alt_by_fold = {lme_cv._extract_fold_id(row): row for _, row in alt_df.iterrows()}
    base_by_fold = {lme_cv._extract_fold_id(row): row for _, row in base_df.iterrows()}
    obs_job_ids = obs_ll_df["job_id"].astype(str)

    valid_alt_jobs: list[str] = []
    valid_base_jobs: list[str] = []
    for fold_id in sorted(set(alt_by_fold.keys()) & set(base_by_fold.keys())):
        arow = alt_by_fold[fold_id]
        brow = base_by_fold[fold_id]
        ajid = str(arow["job_id"])
        bjid = str(brow["job_id"])
        a_ok = bool(arow.get("converged", False)) and np.isfinite(
            lme_cv._to_float_or_nan(arow.get("mean_loglik"))
        )
        b_ok = bool(brow.get("converged", False)) and np.isfinite(
            lme_cv._to_float_or_nan(brow.get("mean_loglik"))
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

    alt_uids = set(obs_ll_df.loc[obs_job_ids.isin(valid_alt_jobs), "row_uid"].astype(np.int64))
    base_uids = set(obs_ll_df.loc[obs_job_ids.isin(valid_base_jobs), "row_uid"].astype(np.int64))
    common_uids = alt_uids & base_uids
    mask = frame_df["row_uid"].astype(np.int64).isin(common_uids).to_numpy(dtype=bool)
    full = np.full(len(frame_df), np.nan, dtype=np.float64)
    if int(np.sum(mask)) == len(paired_diffs):
        full[mask] = paired_diffs
    return full


def _extract_valid_m1_m0_obs(
    frame_df: pd.DataFrame,
    results_df: pd.DataFrame,
    obs_ll_df: pd.DataFrame,
) -> tuple[pd.DataFrame, set[int], set[int], set[int]]:
    """Return valid per-observation M1-M0 diffs keyed by (subject_id, text_id, word_id)."""
    m1_df = lme_cv._select_jobs_by_prefix(results_df, "M1")
    m0_df = lme_cv._select_jobs_by_prefix(results_df, "M0")
    m1_by_fold = {lme_cv._extract_fold_id(row): row for _, row in m1_df.iterrows()}
    m0_by_fold = {lme_cv._extract_fold_id(row): row for _, row in m0_df.iterrows()}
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
            lme_cv._to_float_or_nan(r1.get("mean_loglik"))
        )
        ok0 = bool(r0.get("converged", False)) and np.isfinite(
            lme_cv._to_float_or_nan(r0.get("mean_loglik"))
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


def _compute_raw_vs_minimal_chat(
    cp: CheckpointSpec,
    raw_cell: _CellOutput,
    mc_cell: _CellOutput,
) -> lme_cv.ComparisonResult:
    raw_obs, raw_all, raw_valid, raw_sing = _extract_valid_m1_m0_obs(
        raw_cell.frame_df, raw_cell.results_df, raw_cell.obs_ll_df
    )
    mc_obs, mc_all, mc_valid, mc_sing = _extract_valid_m1_m0_obs(
        mc_cell.frame_df, mc_cell.results_df, mc_cell.obs_ll_df
    )
    all_folds = raw_all | mc_all
    both_valid = raw_valid & mc_valid
    n_folds = len(all_folds)
    n_failed_folds = len(all_folds - both_valid)
    n_singular_folds = len((raw_sing | mc_sing) & both_valid)

    paired = mc_obs.merge(
        raw_obs.rename(columns={"d_i": "d_raw"}).drop(columns=["group_id"]),
        on=["subject_id", "text_id", "word_id"],
        how="inner",
        sort=False,
    )
    if paired.empty:
        return lme_cv.ComparisonResult(
            family=cp.family,
            stage=cp.stage,
            corpus="provo",
            modality="eye_tracking",
            cv_type="group",
            variant="minimal_chat",
            contrast_name="raw_vs_minimal_chat",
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

    d_raw = paired["d_raw"].to_numpy(dtype=np.float64)
    d_mc = paired["d_i"].to_numpy(dtype=np.float64)
    diffs = d_mc - d_raw
    clusters = paired["group_id"].astype(str).to_numpy()
    boot = lme_cv.cluster_bootstrap_delta(diffs, clusters, n_boot=2000, seed=42)
    p_perm = lme_cv.cluster_permutation_pvalue(diffs, clusters, n_perm=5000, seed=42)

    return lme_cv.ComparisonResult(
        family=cp.family,
        stage=cp.stage,
        corpus="provo",
        modality="eye_tracking",
        cv_type="group",
        variant="minimal_chat",
        contrast_name="raw_vs_minimal_chat",
        n_obs=int(len(diffs)),
        n_groups=int(pd.Series(clusters).nunique()),
        n_folds=n_folds,
        n_failed_folds=n_failed_folds,
        n_singular_folds=n_singular_folds,
        mean_ll_base_model=float(np.mean(d_raw)),
        mean_ll_alt_model=float(np.mean(d_mc)),
        mean_delta_ll=float(boot["mean"]),
        sum_delta_ll=float(np.sum(diffs)),
        boot_ci_low=float(boot["boot_ci_low"]),
        boot_ci_high=float(boot["boot_ci_high"]),
        p_perm=float(p_perm),
    )


def _run_cell(
    *,
    suite_name: Literal["primary", "sensitivity"],
    variant: _VariantSpec,
    cp: CheckpointSpec,
    corpus: CorpusName,
    rt_df: pd.DataFrame,
    texts_df: pd.DataFrame,
    inf_df: pd.DataFrame,
    work_root: Path,
    julia_bin: str,
    force: bool,
    base_diffs_by_key: dict[tuple[FamilyName, CorpusName, str, str], np.ndarray],
) -> _CellOutput:
    frame_df = lme_cv.prepare_modeling_frame(rt_df, inf_df, texts_df, variant.cfg, temp=1.00)
    if frame_df.empty:
        raise ValueError(
            f"Empty modeling frame for {suite_name}/{variant.name} "
            f"({cp.family}/{cp.stage}/{corpus})."
        )
    modality = cast(Literal["eye_tracking", "spr"], str(frame_df["modality"].iloc[0]))
    n_splits = _resolve_n_splits(frame_df, corpus, variant.cv_type)
    splits = lme_cv.build_cv_splits(
        frame_df, cv_type=variant.cv_type, n_splits=n_splits, seed=variant.cfg.seed
    )
    model_specs = _build_model_specs(frame_df, modality, variant.model_kind)
    fold_frame, jobs = lme_cv.build_model_jobs(
        frame_df, splits, model_specs, cv_type=variant.cv_type
    )

    cell_dir = work_root / f"{suite_name}__{corpus}__{cp.family}__{cp.stage}__{variant.name}"
    results_df, obs_ll_df = lme_cv.run_julia_batch(
        fold_frame, jobs, cell_dir, julia_bin=julia_bin, force=force
    )

    comparisons: dict[str, tuple[lme_cv.ComparisonResult, np.ndarray]] = {}
    for contrast_name, alt_prefix, base_prefix in variant.contrasts:
        key = (cp.family, corpus, variant.name, contrast_name)
        base_stage_diffs = None if cp.stage == "base" else base_diffs_by_key.get(key)
        comp, diffs = lme_cv.aggregate_comparison(
            family=cp.family,
            stage=cp.stage,
            corpus=corpus,
            modality=modality,
            cv_type=variant.cv_type,
            variant=variant.name,
            contrast_name=contrast_name,
            frame_df=fold_frame,
            results_df=results_df,
            obs_ll_df=obs_ll_df,
            alt_job_prefix=alt_prefix,
            base_job_prefix=base_prefix,
            base_stage_diffs=base_stage_diffs,
        )
        if cp.stage == "base":
            base_diffs_by_key[key] = _aligned_full_diffs(
                fold_frame, results_df, obs_ll_df, alt_prefix, base_prefix, diffs
            )
        comparisons[contrast_name] = (comp, diffs)

    return _CellOutput(
        frame_df=fold_frame,
        results_df=results_df,
        obs_ll_df=obs_ll_df,
        comparisons=comparisons,
    )


def _results_to_dataframe(results: Sequence[lme_cv.ComparisonResult]) -> pd.DataFrame:
    if not results:
        return pd.DataFrame(columns=_COMPARISON_COLUMNS)
    df = pd.DataFrame([asdict(r) for r in results])
    return df.loc[:, _COMPARISON_COLUMNS]


def main(argv: Sequence[str] | None = None) -> int:
    """Execute WP3.1-WP3.2 LME/CV primary/sensitivity suites and Gate 1 report."""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    default_root = Path(__file__).resolve().parents[1]
    parser = _build_parser(default_root)
    args = parser.parse_args(argv)

    processed_dir: Path = args.processed_dir.resolve()
    inference_dir: Path = args.inference_dir.resolve()
    pilot_dir: Path = args.pilot_dir.resolve()
    out_dir: Path = args.out_dir.resolve()
    work_root: Path = (args.work_dir or (out_dir / "runs")).resolve()

    corpora: list[CorpusName] = (
        cast(list[CorpusName], list(args.corpora))
        if args.corpora is not None
        else list(OPEN_CORPORA)
    )
    family_filter: FamilyName | None = (
        None if args.family == "all" else cast(FamilyName, args.family)
    )
    stage_filter: StageName | None = None if args.stage == "all" else cast(StageName, args.stage)
    specs = sorted(
        iter_checkpoints(family=family_filter, stage=stage_filter),
        key=lambda cp: (cp.family, _STAGE_ORDER[cp.stage]),
    )
    if not specs:
        raise ValueError("No checkpoints matched --family and --stage filters.")

    suite = cast(Literal["primary", "sensitivity", "all"], args.suite)
    skip_minimal_chat = bool(args.skip_minimal_chat)
    julia_bin = str(args.julia_bin)
    force = bool(args.force)

    _validate_inputs(
        corpora=corpora,
        specs=specs,
        suite=suite,
        skip_minimal_chat=skip_minimal_chat,
        processed_dir=processed_dir,
        inference_dir=inference_dir,
        pilot_dir=pilot_dir,
    )

    corpus_cache: dict[CorpusName, tuple[pd.DataFrame, pd.DataFrame]] = {}
    for corpus in corpora:
        texts_df = pd.read_parquet(processed_dir / f"{corpus}_texts.parquet")
        rt_df = pd.read_parquet(processed_dir / f"{corpus}_rt.parquet")
        corpus_cache[corpus] = (texts_df, rt_df)

    raw_inf_cache: dict[tuple[FamilyName, StageName, CorpusName], pd.DataFrame] = {}

    def _get_raw_inf(cp: CheckpointSpec, corpus: CorpusName) -> pd.DataFrame:
        key = (cp.family, cp.stage, corpus)
        if key not in raw_inf_cache:
            raw_inf_cache[key] = pd.read_parquet(
                inference_dir / cp.family / cp.stage / f"{corpus}.parquet"
            )
        return raw_inf_cache[key]

    base_diffs_by_key: dict[tuple[FamilyName, CorpusName, str, str], np.ndarray] = {}
    primary_cells: dict[tuple[FamilyName, StageName, CorpusName], _CellOutput] = {}
    primary_results: list[lme_cv.ComparisonResult] = []
    sensitivity_results: list[lme_cv.ComparisonResult] = []

    if suite in ("primary", "all"):
        for corpus in corpora:
            texts_df, rt_df = corpus_cache[corpus]
            for cp in specs:
                logger.info("Running primary LME/CV: %s %s %s", cp.family, cp.stage, corpus)
                cell = _run_cell(
                    suite_name="primary",
                    variant=_PRIMARY_SPEC,
                    cp=cp,
                    corpus=corpus,
                    rt_df=rt_df,
                    texts_df=texts_df,
                    inf_df=_get_raw_inf(cp, corpus),
                    work_root=work_root,
                    julia_bin=julia_bin,
                    force=force,
                    base_diffs_by_key=base_diffs_by_key,
                )
                primary_cells[(cp.family, cp.stage, corpus)] = cell
                primary_results.append(cell.comparisons["M1-M0"][0])

    if suite in ("sensitivity", "all"):
        for variant in _SENSITIVITY_SPECS:
            if variant.name == "minimal_chat" and skip_minimal_chat:
                logger.info("Skipping minimal_chat sensitivity variant (--skip-minimal-chat).")
                continue
            var_corpora = _filter_corpora(corpora, variant.corpus_scope)
            var_specs = _filter_specs(specs, variant.stage_scope)
            if not var_corpora or not var_specs:
                continue

            for corpus in var_corpora:
                texts_df, rt_df = corpus_cache[corpus]
                for cp in var_specs:
                    logger.info(
                        "Running sensitivity %s: %s %s %s",
                        variant.name,
                        cp.family,
                        cp.stage,
                        corpus,
                    )
                    if variant.name == "minimal_chat":
                        inf_df = pd.read_parquet(pilot_dir / cp.family / cp.stage / "provo.parquet")
                    else:
                        inf_df = _get_raw_inf(cp, corpus)

                    cell = _run_cell(
                        suite_name="sensitivity",
                        variant=variant,
                        cp=cp,
                        corpus=corpus,
                        rt_df=rt_df,
                        texts_df=texts_df,
                        inf_df=inf_df,
                        work_root=work_root,
                        julia_bin=julia_bin,
                        force=force,
                        base_diffs_by_key=base_diffs_by_key,
                    )
                    for contrast_name, _, _ in variant.contrasts:
                        sensitivity_results.append(cell.comparisons[contrast_name][0])

                    if variant.name == "minimal_chat":
                        raw_key = (cp.family, cp.stage, corpus)
                        if raw_key not in primary_cells:
                            primary_cells[raw_key] = _run_cell(
                                suite_name="primary",
                                variant=_PRIMARY_SPEC,
                                cp=cp,
                                corpus=corpus,
                                rt_df=rt_df,
                                texts_df=texts_df,
                                inf_df=_get_raw_inf(cp, corpus),
                                work_root=work_root,
                                julia_bin=julia_bin,
                                force=force,
                                base_diffs_by_key=base_diffs_by_key,
                            )
                        sensitivity_results.append(
                            _compute_raw_vs_minimal_chat(cp, primary_cells[raw_key], cell)
                        )

    primary_csv = out_dir / "summary_primary.csv"
    sensitivity_csv = out_dir / "summary_sensitivity.csv"
    gate1_md = out_dir / "gate1_diagnostics.md"

    if suite in ("primary", "all"):
        primary_df = _results_to_dataframe(primary_results)
        _write_text_atomic(primary_csv, primary_df.to_csv(index=False))
    elif primary_csv.is_file():
        primary_df = pd.read_csv(primary_csv)
    else:
        primary_df = _results_to_dataframe([])

    sensitivity_df: pd.DataFrame | None
    if suite in ("sensitivity", "all"):
        sensitivity_df = _results_to_dataframe(sensitivity_results)
        _write_text_atomic(sensitivity_csv, sensitivity_df.to_csv(index=False))
    elif sensitivity_csv.is_file():
        sensitivity_df = pd.read_csv(sensitivity_csv)
    else:
        sensitivity_df = None

    lme_cv.build_gate1_diagnostics(primary_df, sensitivity_df, gate1_md)

    summary_payload = {
        "suite": suite,
        "corpora": corpora,
        "n_checkpoints": len(specs),
        "primary_rows": int(len(primary_results)) if suite in ("primary", "all") else 0,
        "sensitivity_rows": int(len(sensitivity_results)) if suite in ("sensitivity", "all") else 0,
        "gate1_diagnostics": gate1_md.name,
    }
    print(json.dumps(summary_payload, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
