"""Real Julia MixedModels.jl Arrow IPC batch worker integration tests."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from posttrain_rt.lme_cv import (
    aggregate_comparison,
    build_cv_splits,
    build_model_jobs,
    fit_panel_within_ols,
    resolve_julia_bin,
    run_julia_batch,
)


def _make_gaussian_crossed_frame(seed: int = 2027) -> pd.DataFrame:
    """Create N=1200 crossed subject x group dataset with linear, quadratic, and RS signals."""
    rng = np.random.default_rng(seed)
    n_subjects = 20
    n_groups = 12
    n_words = 5  # 20 * 12 * 5 = 1200
    subj_intercepts = rng.normal(0.0, 25.0, size=n_subjects)
    subj_slopes = rng.normal(0.0, 5.0, size=n_subjects)
    group_intercepts = rng.normal(0.0, 18.0, size=n_groups)

    rows: list[dict[str, object]] = []
    row_uid = 0
    for s_idx in range(n_subjects):
        for g_idx in range(n_groups):
            for _w_idx in range(n_words):
                word_len = float(rng.normal(5.0, 1.4))
                log_freq = float(rng.normal(4.5, 1.2))
                surp = float(rng.normal(4.0, 1.5))
                z_surp = (surp - 4.0) / 1.5
                y = (
                    240.0
                    + 8.0 * ((word_len - 5.0) / 1.4)
                    - 6.0 * ((log_freq - 4.5) / 1.2)
                    + (16.0 + subj_slopes[s_idx]) * z_surp
                    + 3.5 * (z_surp**2)
                    + subj_intercepts[s_idx]
                    + group_intercepts[g_idx]
                    + float(rng.normal(0.0, 16.0))
                )
                rows.append(
                    {
                        "row_uid": row_uid,
                        "subject_id": f"s{s_idx:02d}",
                        "group_id": f"g{g_idx:02d}",
                        "word_len": word_len,
                        "log_freq": log_freq,
                        "surp": surp,
                        "y": y,
                    }
                )
                row_uid += 1
    return pd.DataFrame(rows)


def _make_binomial_crossed_frame(seed: int = 99) -> pd.DataFrame:
    """Create N=800 crossed subject x group binary skip dataset."""
    rng = np.random.default_rng(seed)
    n_subjects = 16
    n_groups = 10
    n_words = 5  # 16 * 10 * 5 = 800
    subj_intercepts = rng.normal(0.0, 0.45, size=n_subjects)
    group_intercepts = rng.normal(0.0, 0.35, size=n_groups)

    rows: list[dict[str, object]] = []
    row_uid = 0
    for s_idx in range(n_subjects):
        for g_idx in range(n_groups):
            for _w_idx in range(n_words):
                word_len = float(rng.normal(5.0, 1.3))
                log_freq = float(rng.normal(4.5, 1.1))
                surp = float(rng.normal(4.0, 1.4))
                eta = (
                    -0.4
                    - 0.7 * ((word_len - 5.0) / 1.3)
                    + 0.4 * ((log_freq - 4.5) / 1.1)
                    - 0.9 * ((surp - 4.0) / 1.4)
                    + subj_intercepts[s_idx]
                    + group_intercepts[g_idx]
                )
                prob = 1.0 / (1.0 + np.exp(-eta))
                y = float(rng.random() < prob)
                rows.append(
                    {
                        "row_uid": row_uid,
                        "subject_id": f"s{s_idx:02d}",
                        "group_id": f"g{g_idx:02d}",
                        "word_len": word_len,
                        "log_freq": log_freq,
                        "surp": surp,
                        "y": y,
                    }
                )
                row_uid += 1
    return pd.DataFrame(rows)


@pytest.mark.julia
def test_julia_gaussian_lme_matches_python_panel(tmp_path: Path) -> None:
    frame_df = _make_gaussian_crossed_frame(seed=2027)
    assert len(frame_df) == 1200
    splits = build_cv_splits(frame_df, cv_type="group", n_splits=6, seed=42)
    specs = [
        {"model_code": "M0", "fixed_cols": ["word_len", "log_freq"]},
        {"model_code": "M1", "fixed_cols": ["word_len", "log_freq", "surp"]},
        {
            "model_code": "M1_quad",
            "fixed_cols": ["word_len", "log_freq", "surp"],
            "quad_cols": ["surp"],
        },
        {
            "model_code": "M1_rs",
            "fixed_cols": ["word_len", "log_freq", "surp"],
            "random_spec": "(1 + z_surp | subject_id) + (1 | group_id)",
        },
    ]
    fold_df, jobs = build_model_jobs(frame_df, splits, specs, cv_type="group")

    work_dir = tmp_path / "julia_gaussian"
    results_df, obs_ll_df = run_julia_batch(fold_df, jobs, work_dir)
    assert len(results_df) == 4 * 6
    assert results_df["converged"].all()
    assert len(obs_ll_df) == 4 * len(fold_df)
    assert np.all(np.isfinite(obs_ll_df["loglik"].to_numpy(dtype=np.float64)))

    # Compare per-fold mean_loglik against fit_panel_within_ols for M0 & M1
    julia_fold_lls: list[float] = []
    python_fold_lls: list[float] = []
    py_m0_sum = 0.0
    py_m1_sum = 0.0
    for fold_id, (tr_idx, te_idx, _) in enumerate(splits):
        for model_code, cols in (
            ("M0", ["word_len", "log_freq"]),
            ("M1", ["word_len", "log_freq", "surp"]),
        ):
            _, py_stats = fit_panel_within_ols(fold_df, tr_idx, te_idx, cols, cv_type="group")
            jl_row = results_df[
                (results_df["model_code"] == model_code) & (results_df["fold_id"] == fold_id)
            ].iloc[0]
            julia_fold_lls.append(float(jl_row["mean_loglik"]))
            python_fold_lls.append(float(py_stats["mean_loglik"]))
            if model_code == "M0":
                py_m0_sum += float(py_stats["sum_loglik"])
            else:
                py_m1_sum += float(py_stats["sum_loglik"])

    corr = float(np.corrcoef(julia_fold_lls, python_fold_lls)[0, 1])
    assert corr > 0.99
    assert py_m1_sum > py_m0_sum

    comp_m1, _ = aggregate_comparison(
        family="olmo2_7b",
        stage="base",
        corpus="provo",
        modality="eye_tracking",
        cv_type="group",
        variant="primary",
        contrast_name="M1-M0",
        frame_df=fold_df,
        results_df=results_df,
        obs_ll_df=obs_ll_df,
        alt_job_prefix="M1",
        base_job_prefix="M0",
    )
    assert comp_m1.n_failed_folds == 0
    assert comp_m1.mean_delta_ll > 0.0
    assert comp_m1.p_perm < 0.05

    comp_quad, _ = aggregate_comparison(
        family="olmo2_7b",
        stage="base",
        corpus="provo",
        modality="eye_tracking",
        cv_type="group",
        variant="quadratic",
        contrast_name="M1_quad-M1",
        frame_df=fold_df,
        results_df=results_df,
        obs_ll_df=obs_ll_df,
        alt_job_prefix="M1_quad",
        base_job_prefix="M1",
    )
    assert comp_quad.n_failed_folds == 0
    assert comp_quad.mean_delta_ll > 0.0


@pytest.mark.julia
def test_julia_binomial_glmm_and_partial_failure(tmp_path: Path) -> None:
    frame_df = _make_binomial_crossed_frame(seed=99)
    splits = build_cv_splits(frame_df, cv_type="group", n_splits=5, seed=42)
    specs = [
        {"model_code": "M0_skip", "fixed_cols": ["word_len", "log_freq"], "family": "binomial"},
        {
            "model_code": "M1_skip",
            "fixed_cols": ["word_len", "log_freq", "surp"],
            "family": "binomial",
        },
    ]
    fold_df, jobs = build_model_jobs(frame_df, splits, specs, cv_type="group")
    jobs_with_bad = [
        *jobs,
        {
            "job_id": "BAD_JOB_f0",
            "model_code": "BAD_JOB",
            "fixed_cols": ["missing_predictor_çğıöşü"],
            "quad_cols": [],
            "random_spec": "(1 | subject_id) + (1 | group_id)",
            "family": "binomial",
            "cv_type": "group",
            "fold_col": "fold_id",
            "test_fold": 0,
            "standardize_cols": ["missing_predictor_çğıöşü"],
        },
    ]

    work_dir = tmp_path / "julia_binomial"
    results_df, obs_ll_df = run_julia_batch(fold_df, jobs_with_bad, work_dir)
    assert len(results_df) == len(jobs_with_bad)

    bad_row = results_df[results_df["job_id"] == "BAD_JOB_f0"].iloc[0]
    assert bool(bad_row["converged"]) is False
    assert str(bad_row["error_msg"]) != ""
    assert "/home/" not in str(bad_row["error_msg"])
    assert (obs_ll_df["job_id"] == "BAD_JOB_f0").sum() == 0

    valid_rows = results_df[results_df["job_id"] != "BAD_JOB_f0"]
    assert valid_rows["converged"].all()
    assert len(obs_ll_df) == 2 * len(fold_df)
    ll_vals = obs_ll_df["loglik"].to_numpy(dtype=np.float64)
    assert np.all(np.isfinite(ll_vals))
    assert np.all(ll_vals <= 0.0)

    comp_skip, _ = aggregate_comparison(
        family="olmo2_7b",
        stage="base",
        corpus="provo",
        modality="eye_tracking",
        cv_type="group",
        variant="skipped_glmm",
        contrast_name="M1_skip-M0_skip",
        frame_df=fold_df,
        results_df=results_df,
        obs_ll_df=obs_ll_df,
        alt_job_prefix="M1_skip",
        base_job_prefix="M0_skip",
    )
    assert comp_skip.n_failed_folds == 0
    assert comp_skip.mean_delta_ll > 0.0
    assert comp_skip.p_perm < 0.05


@pytest.mark.julia
def test_julia_sanitize_error_text_multibyte_utf8() -> None:
    repo_root = Path(__file__).resolve().parents[1]
    fit_lme_jl = repo_root / "src" / "posttrain_rt" / "julia" / "fit_lme.jl"
    julia_env = repo_root / "julia_env"
    julia_exe = resolve_julia_bin("julia")

    julia_code = (
        f"include({json.dumps(str(fit_lme_jl))}); "
        's1 = joinpath(PROJECT_ROOT, "çğıöşü_deneme") * ": hata sonrası_çğıöşü"; '
        'c1 = sanitize_error_text(s1); '
        '@assert c1 == "çğıöşü_deneme: hata sonrası_çğıöşü" "got: $c1"; '
        's2 = joinpath(PROJECT_ROOT, "alt_çğıöşü") * " " * PROJECT_ROOT * " bitiş"; '
        'c2 = sanitize_error_text(s2); '
        '@assert c2 == "alt_çğıöşü <project_root> bitiş" "got: $c2"; '
        's3 = "prefix_çğıöşü " * joinpath(PROJECT_ROOT, "dosya_üöç.jl") * ":42"; '
        'c3 = sanitize_error_text(s3); '
        '@assert c3 == "prefix_çğıöşü dosya_üöç.jl:42" "got: $c3"; '
        'println("UTF8_SANITIZE_OK")'
    )
    proc = subprocess.run(
        [julia_exe, f"--project={julia_env}", "-e", julia_code],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"stderr: {proc.stderr}\nstdout: {proc.stdout}"
    assert "UTF8_SANITIZE_OK" in proc.stdout
