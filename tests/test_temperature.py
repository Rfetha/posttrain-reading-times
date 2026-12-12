"""Unit tests for Wave 2 nested-CV T*, val_logits calibration, bidirectional T_eq, and H3 report."""

from __future__ import annotations

import json
import math
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from posttrain_rt.config import T_GRID, CheckpointSpec, temp_col_suffix
from posttrain_rt.lme_cv import ComparisonResult, ModelingConfig
from posttrain_rt.temperature import (
    MATCHED_DELTA_COLUMNS,
    NESTED_TSTAR_COLUMNS,
    TAIL_HIGH_GRID,
    TAIL_LOW_GRID,
    TEQ_EQUAL_PPL_COLUMNS,
    VAL_LOGITS_CALIBRATION_COLUMNS,
    build_h3_matrix_report,
    build_val_logits_calibration_rows,
    compute_matched_delta_table,
    compute_recovery_matched,
    compute_recovery_ratio,
    detect_boundary_hits,
    evaluate_equal_ppl_suite,
    evaluate_nested_tstar_outer,
    evaluate_nested_tstar_outer_with_obs,
    fit_continuous_val_temperature,
    merge_tail_scan_columns,
    select_nested_tstar,
    solve_bidirectional_teq,
    solve_common_reachable_ppl,
    summarize_nested_tstar_cell,
)


def _make_synthetic_t_grid_corpus(
    *,
    corpus: str = "provo",
    n_passages: int = 8,
    n_subjects: int = 4,
    n_words: int = 12,
    temps: tuple[float, ...] = T_GRID,
    optimal_temp: float = 1.50,
    seed: int = 11,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Build synthetic corpus where true reading times align best with ``optimal_temp``."""
    rng = np.random.default_rng(seed)
    words_vocab = [
        "The",
        "quick",
        "brown",
        "fox",
        "jumps",
        "over",
        "lazy",
        "dogs",
        "under",
        "bright",
        "clear",
        "skies",
        "while",
        "quiet",
        "rivers",
        "flow",
    ]
    text_rows: list[dict[str, object]] = []
    inf_rows: list[dict[str, object]] = []
    rt_rows: list[dict[str, object]] = []

    surp_opt_by_key: dict[tuple[str, int], float] = {}
    for p_idx in range(n_passages):
        tid = f"p{p_idx + 1}"
        for wid in range(n_words):
            w = words_vocab[wid % len(words_vocab)]
            wc = w.lower()
            wlen = len(wc)
            lf = 4.0 + 0.3 * ((wid + p_idx) % 5)
            text_rows.append(
                {
                    "corpus": corpus,
                    "text_id": tid,
                    "word_id": wid,
                    "word": w,
                    "word_clean": wc,
                    "char_start": wid * 7,
                    "char_end": wid * 7 + len(w),
                    "core_start": wid * 7,
                    "core_end": wid * 7 + len(w),
                    "word_len": wlen,
                    "log_freq": lf,
                    "has_non_alpha": False,
                }
            )
            base_s = float(rng.uniform(1.0, 9.0))
            surp_opt_by_key[(tid, wid)] = base_s
            inf_row: dict[str, object] = {
                "corpus": corpus,
                "text_id": tid,
                "word_id": wid,
                "word": w,
                "n_subtokens": 1,
                "punctuation_merged": False,
                "window_boundary": False,
            }
            for t in temps:
                suf = temp_col_suffix(t)
                dist = abs(float(t) - optimal_temp)
                if dist <= 1e-9:
                    val = base_s
                else:
                    # Add temperature-dependent distortion so only optimal_temp matches RT cleanly.
                    noise = float(rng.normal(0.0, 2.5 * min(1.5, dist + 0.25)))
                    val = max(0.05, base_s * (1.0 + 0.25 * (float(t) - optimal_temp)) + noise)
                inf_row[f"surprisal_{suf}"] = float(val)
                inf_row[f"entropy_first_{suf}"] = float(2.0 + 0.5 * float(t))
                inf_row[f"entropy_mean_{suf}"] = float(2.0 + 0.5 * float(t))
            inf_rows.append(inf_row)

        subj_offsets = [float(rng.normal(0.0, 8.0)) for _ in range(n_subjects)]
        passage_offset = float(rng.normal(0.0, 6.0))
        for s_idx in range(n_subjects):
            subj = f"s{s_idx + 1}"
            for wid in range(n_words):
                s_cur = surp_opt_by_key[(tid, wid)]
                s_p1 = surp_opt_by_key.get((tid, wid - 1), 0.0)
                s_p2 = surp_opt_by_key.get((tid, wid - 2), 0.0)
                w = words_vocab[wid % len(words_vocab)]
                wc = w.lower()
                wlen = len(wc)
                lf = 4.0 + 0.3 * ((wid + p_idx) % 5)
                rt_val = (
                    210.0
                    + subj_offsets[s_idx]
                    + passage_offset
                    + 2.0 * wlen
                    - 1.5 * lf
                    + 18.0 * s_cur
                    + 7.0 * s_p1
                    + 3.0 * s_p2
                    + float(rng.normal(0.0, 1.5))
                )
                rt_val = float(np.clip(rt_val, 60.0, 2500.0))
                rt_rows.append(
                    {
                        "corpus": corpus,
                        "modality": "eye_tracking",
                        "subject_id": subj,
                        "text_id": tid,
                        "word_id": wid,
                        "word": w,
                        "word_clean": wc,
                        "RT": rt_val,
                        "rt_first_pass": rt_val,
                        "rt_go_past": rt_val,
                        "rt_total": rt_val + 25.0,
                        "skipped": False,
                        "word_len": wlen,
                        "log_freq": lf,
                        "is_oov_freq": False,
                        "position_in_text": wid,
                        "position_in_line": wid % 5,
                        "is_line_initial": False,
                        "is_line_final": False,
                        "is_passage_initial_2": wid < 2,
                        "has_non_alpha": False,
                        "has_attached_punct": False,
                    }
                )

    return pd.DataFrame(text_rows), pd.DataFrame(inf_rows), pd.DataFrame(rt_rows)


def _write_synthetic_val_npz(
    out_path: Path,
    *,
    t_opt: float,
    q_top: float,
    vocab_size: int = 16,
    n_groups: int = 20,
) -> Path:
    """Create synthetic ``val_logits.npz`` with analytical minimum NLL at ``t_opt``."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    # 15 non-top tokens per group (V=16) so empirical probs match softmax([c, 0, ..., 0] / t_opt).
    n_other = vocab_size - 1

    # Construct exact discrete empirical fraction so T*_NLL is exact.
    n_other_tokens = n_other * n_groups
    n_top_tokens = max(1, round(n_other_tokens * q_top / (1.0 - q_top)))
    q_exact = n_top_tokens / (n_top_tokens + n_other_tokens)
    logit_top = float(t_opt * math.log(n_other * q_exact / (1.0 - q_exact)))

    n_total = n_top_tokens + n_other_tokens
    logits_f32 = np.zeros((n_total, vocab_size), dtype=np.float32)
    logits_f32[:, 0] = logit_top

    target_ids = np.empty((n_total,), dtype=np.int32)
    target_ids[:n_top_tokens] = 0
    other_ids = np.tile(np.arange(1, vocab_size, dtype=np.int32), n_groups)
    target_ids[n_top_tokens:] = other_ids

    # Compute exact T=1.0 natural log-probs for Wave 1 schema parity
    logits_f16 = logits_f32.astype(np.float16)
    f32 = logits_f16.astype(np.float32)
    row_max = np.max(f32, axis=-1, keepdims=True)
    lse = row_max[:, 0] + np.log(np.sum(np.exp(f32 - row_max), axis=-1))
    target_log_prob_f32 = (f32[np.arange(n_total), target_ids] - lse).astype(np.float32)

    np.savez_compressed(
        out_path,
        logits_f16=logits_f16,
        target_ids=target_ids,
        target_log_prob_f32=target_log_prob_f32,
        corpus_idx=np.zeros((n_total,), dtype=np.int16),
        text_id_idx=np.zeros((n_total,), dtype=np.int32),
        word_id=np.arange(n_total, dtype=np.int32),
    )
    return out_path


def test_detect_boundary_hits_even_fold_tie_and_merge_tail_scans(tmp_path: Path) -> None:
    # 5/10 hitting max(candidate_temps) -> "high" (exact 50% tie on even fold count)
    assert detect_boundary_hits([2.50] * 5 + [1.50] * 5, T_GRID) == "high"
    assert detect_boundary_hits([2.50 - 5e-10] * 5 + [1.20] * 5, T_GRID) == "high"
    # 4/10 hitting max -> "none"
    assert detect_boundary_hits([2.50] * 4 + [1.50] * 6, T_GRID) == "none"
    # 5/10 hitting min -> "low"
    assert detect_boundary_hits([0.50] * 5 + [1.00] * 5, T_GRID) == "low"
    assert detect_boundary_hits([0.50 + 5e-10] * 6 + [1.10] * 4, T_GRID) == "low"

    # Merge Wave 1 inf_df + _low + _high tail scans without overwriting Wave 1 or duplicating cols
    texts_df, wave1_inf, rt_df = _make_synthetic_t_grid_corpus(
        n_passages=4,
        n_subjects=3,
        n_words=8,
        temps=(0.50, 0.80, 1.00, 1.50, 2.50),
        optimal_temp=1.00,
    )
    low_df = wave1_inf.loc[:, ["corpus", "text_id", "word_id", "word", "n_subtokens"]].copy()
    low_df["surprisal_t0_20"] = wave1_inf["surprisal_t1_00"] * 1.4
    low_df["surprisal_t0_30"] = wave1_inf["surprisal_t1_00"] * 1.3
    low_df["surprisal_t0_40"] = wave1_inf["surprisal_t1_00"] * 1.2
    # Intentionally inject overlapping Wave 1 col to ensure Wave 1 is NEVER overwritten
    low_df["surprisal_t0_50"] = 9999.0
    low_path = tmp_path / "provo_low.parquet"
    low_df.to_parquet(low_path, index=False)

    high_df = wave1_inf.loc[:, ["corpus", "text_id", "word_id", "word", "n_subtokens"]].copy()
    high_df["surprisal_t2_60"] = wave1_inf["surprisal_t1_00"] * 0.9
    high_df["surprisal_t2_70"] = wave1_inf["surprisal_t1_00"] * 0.85
    high_path = tmp_path / "provo_high.parquet"
    high_df.to_parquet(high_path, index=False)

    merged_df, sorted_temps = merge_tail_scan_columns(wave1_inf, [low_path, high_path])
    assert sorted_temps == (0.20, 0.30, 0.40, 0.50, 0.80, 1.00, 1.50, 2.50, 2.60, 2.70)
    assert len(merged_df) == len(wave1_inf)
    assert len(merged_df.columns) == len(set(merged_df.columns))
    assert not any(c.endswith(("_x", "_y")) for c in merged_df.columns)
    assert np.allclose(merged_df["surprisal_t0_50"], wave1_inf["surprisal_t0_50"])
    assert np.allclose(merged_df["surprisal_t0_20"], low_df["surprisal_t0_20"])
    assert np.allclose(merged_df["surprisal_t2_70"], high_df["surprisal_t2_70"])

    # Tie-breaking within 1e-9 nats/word prefers T closest to 1.00
    tie_inf = wave1_inf.copy()
    for t in (0.60, 1.00, 1.80):
        tie_inf[f"surprisal_{temp_col_suffix(t)}"] = wave1_inf["surprisal_t1_00"].to_numpy()
    cfg = ModelingConfig()
    tie_folds, _ = select_nested_tstar(
        rt_df,
        tie_inf,
        texts_df,
        cfg,
        candidate_temps=(0.60, 1.00, 1.80),
        n_inner_splits=3,
    )
    assert (tie_folds["tstar"] == 1.00).all()


def test_select_nested_tstar_leak_free(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    texts_df, inf_df, rt_df = _make_synthetic_t_grid_corpus(
        corpus="provo",
        n_passages=7,
        n_subjects=4,
        n_words=12,
        temps=(0.50, 1.00, 1.50, 2.00, 2.50),
        optimal_temp=1.50,
        seed=23,
    )
    cfg = ModelingConfig(seed=42)
    folds_df, boundary_hit = select_nested_tstar(
        rt_df,
        inf_df,
        texts_df,
        cfg,
        candidate_temps=(0.50, 1.00, 1.50, 2.00, 2.50),
        n_inner_splits=5,
    )
    assert boundary_hit == "none"
    assert len(folds_df) == 7
    assert (folds_df["tstar"] == 1.50).all()

    # Leak-free check: corrupt outer fold 0's test passage RT/surprisal so fold 0 aligns with 0.50
    fold0_label = str(folds_df.loc[folds_df["fold_id"] == 0, "fold_label"].iloc[0])
    fold0_passages = set(fold0_label.split(","))
    pert_rt = rt_df.copy()
    pert_inf = inf_df.copy()
    mask_rt0 = pert_rt["text_id"].isin(fold0_passages)
    pert_rt.loc[mask_rt0, "rt_first_pass"] = (
        250.0
        + 30.0
        * pert_inf.set_index(["text_id", "word_id"])
        .loc[
            list(
                zip(pert_rt.loc[mask_rt0, "text_id"], pert_rt.loc[mask_rt0, "word_id"], strict=True)
            ),
            "surprisal_t0_50",
        ]
        .to_numpy()
    )
    pert_rt.loc[mask_rt0, "RT"] = pert_rt.loc[mask_rt0, "rt_first_pass"]

    folds_pert, _ = select_nested_tstar(
        pert_rt,
        pert_inf,
        texts_df,
        cfg,
        candidate_temps=(0.50, 1.00, 1.50, 2.00, 2.50),
        n_inner_splits=5,
    )
    fold0_tstar_pert = float(folds_pert.loc[folds_pert["fold_id"] == 0, "tstar"].iloc[0])
    assert fold0_tstar_pert == 1.50

    # Mock Julia run in evaluate_nested_tstar_outer and verify fold-specific surprisal binding
    tstar_by_fold = {int(r["fold_id"]): float(r["tstar"]) for _, r in folds_df.iterrows()}
    tstar_by_fold[0] = 2.00  # Force a heterogeneous fold 0 to verify per-fold binding!

    seen_jobs: list[dict[str, object]] = []
    captured_surp_by_fold: dict[int, np.ndarray] = {}

    def _fake_run_julia_batch(
        frame_df: pd.DataFrame,
        jobs: list[dict[str, object]],
        work_dir: Path,
        julia_bin: str = "julia",
        force: bool = False,
    ) -> tuple[pd.DataFrame, pd.DataFrame]:
        del work_dir, julia_bin, force
        seen_jobs.extend(jobs)
        res_rows: list[dict[str, object]] = []
        obs_chunks: list[pd.DataFrame] = []
        for job in jobs:
            jid = str(job["job_id"])
            mcode = str(job["model_code"])
            tf = int(job["test_fold"])  # type: ignore[arg-type]
            te = frame_df[frame_df["fold_id"] == tf]
            if mcode == "M1":
                captured_surp_by_fold[tf] = te["surp"].to_numpy(dtype=np.float64)
                # Also verify job fixed_cols point to fold's chosen temp column
                suf = temp_col_suffix(tstar_by_fold[tf])
                assert f"surp_{suf}" in list(job["fixed_cols"])  # type: ignore[arg-type]
            ll_val = -4.2 if mcode == "M0" else -4.05
            ll_arr = np.full(len(te), ll_val, dtype=np.float64)
            obs_chunks.append(
                pd.DataFrame(
                    {
                        "row_uid": te["row_uid"].to_numpy(dtype=np.int64),
                        "job_id": [jid] * len(te),
                        "loglik": ll_arr,
                    }
                )
            )
            res_rows.append(
                {
                    "job_id": jid,
                    "fold_id": tf,
                    "model_code": mcode,
                    "cv_type": str(job["cv_type"]),
                    "converged": True,
                    "is_singular": False,
                    "n_train": int(len(frame_df) - len(te)),
                    "n_test": int(len(te)),
                    "mean_loglik": float(np.mean(ll_arr)),
                    "sum_loglik": float(np.sum(ll_arr)),
                    "sigma_resid": 10.0,
                    "sigma_unseen": 5.0,
                    "variance_components": {},
                    "fixed_effects": {},
                    "elapsed_sec": 0.01,
                    "error_msg": "",
                }
            )
        return pd.DataFrame(res_rows), pd.concat(obs_chunks, ignore_index=True)

    monkeypatch.setattr("posttrain_rt.temperature.run_julia_batch", _fake_run_julia_batch)

    comp = evaluate_nested_tstar_outer(
        rt_df=rt_df,
        inf_df=inf_df,
        texts_df=texts_df,
        cfg=cfg,
        tstar_by_fold=tstar_by_fold,
        family="olmo2_7b",
        stage="rlvr",
        corpus="provo",
        work_dir=tmp_path / "outer_work",
    )
    assert isinstance(comp, ComparisonResult)
    assert comp.variant == "nested_tstar"
    assert comp.contrast_name == "M1_tstar-M0"
    assert np.isclose(comp.mean_delta_ll, 0.15)
    assert len(seen_jobs) == 2 * len(folds_df)

    # Verify fold 0 bound surprisal_t2_00 while fold 1 bound surprisal_t1_50
    inf_lookup = inf_df.set_index(["text_id", "word_id"])
    fold0_te_keys = list(
        zip(
            rt_df.loc[rt_df["text_id"].isin(fold0_passages), "text_id"].drop_duplicates(),
            [2] * 1,
            strict=False,
        )
    )
    expected_f0_val = float(inf_lookup.loc[fold0_te_keys[0], "surprisal_t2_00"])
    assert expected_f0_val in captured_surp_by_fold[0]

    # Recovery calculation: defined only when base_delta_ll > stage_t1_delta_ll
    rec = compute_recovery_ratio(
        ppp_stage_tstar=0.15,
        ppp_stage_t1=0.10,
        ppp_base_t1=0.20,
    )
    assert np.isclose(rec, 0.50)
    assert math.isnan(compute_recovery_ratio(0.15, 0.20, 0.20))
    assert math.isnan(compute_recovery_ratio(0.15, 0.22, 0.20))

    comp_obs, aligned_tstar = evaluate_nested_tstar_outer_with_obs(
        rt_df=rt_df,
        inf_df=inf_df,
        texts_df=texts_df,
        cfg=cfg,
        tstar_by_fold=tstar_by_fold,
        family="olmo2_7b",
        stage="rlvr",
        corpus="provo",
        work_dir=tmp_path / "outer_work_obs",
    )
    assert np.isclose(comp_obs.mean_delta_ll, 0.15)
    aligned_t1 = aligned_tstar.copy()
    aligned_t1["d_i"] = aligned_t1["d_i"] - 0.05
    comp_t1 = ComparisonResult(
        family=comp_obs.family,
        stage=comp_obs.stage,
        corpus=comp_obs.corpus,
        modality=comp_obs.modality,
        cv_type=comp_obs.cv_type,
        variant="primary",
        contrast_name="M1-M0",
        n_obs=comp_obs.n_obs,
        n_groups=comp_obs.n_groups,
        n_folds=comp_obs.n_folds,
        n_failed_folds=0,
        n_singular_folds=0,
        mean_ll_base_model=comp_obs.mean_ll_base_model,
        mean_ll_alt_model=comp_obs.mean_ll_alt_model - 0.05,
        mean_delta_ll=0.10,
        sum_delta_ll=0.10 * comp_obs.n_obs,
        boot_ci_low=0.08,
        boot_ci_high=0.12,
        p_perm=0.001,
    )
    summary_row = summarize_nested_tstar_cell(
        family="olmo2_7b",
        stage="rlvr",
        corpus="provo",
        tstar_by_fold=tstar_by_fold,
        boundary_hit=boundary_hit,
        needs_tail_scan=False,
        used_tail_scan=False,
        comp_tstar=comp_obs,
        comp_t1=comp_t1,
        base_delta_ll=0.20,
        aligned_tstar=aligned_tstar,
        aligned_t1=aligned_t1,
    )
    assert np.isclose(float(summary_row["recovery"]), 0.50)  # type: ignore[arg-type]
    assert np.isclose(float(summary_row["delta_tstar_vs_t1"]), 0.05)  # type: ignore[arg-type]


def test_val_logits_continuous_bidirectional_teq_and_common_tangential_min(
    tmp_path: Path,
) -> None:
    # Base: T* = 1.00 (PPL ~ 4.2), SFT: T* = 1.10 (PPL ~ 6.1), RLVR: T* = 1.20 (PPL ~ 8.4)
    base_npz = _write_synthetic_val_npz(tmp_path / "base_val.npz", t_opt=1.00, q_top=0.70)
    sft_npz = _write_synthetic_val_npz(tmp_path / "sft_val.npz", t_opt=1.10, q_top=0.56)
    dpo_npz = _write_synthetic_val_npz(tmp_path / "dpo_val.npz", t_opt=1.15, q_top=0.50)
    rlvr_npz = _write_synthetic_val_npz(tmp_path / "rlvr_val.npz", t_opt=1.20, q_top=0.45)

    base_fit = fit_continuous_val_temperature(base_npz)
    rlvr_fit = fit_continuous_val_temperature(rlvr_npz)
    assert abs(base_fit["t_nll_cont"] - 1.00) < 1e-3
    assert abs(rlvr_fit["t_nll_cont"] - 1.20) < 1e-3
    assert base_fit["delta_nll_bits"] < 0.01
    assert rlvr_fit["delta_nll_bits"] < 0.01
    assert 3.5 < base_fit["ppl_at_t_nll_cont"] < 5.0
    assert 7.5 < rlvr_fit["ppl_at_t_nll_cont"] < 9.5

    # Bidirectional T_eq: Base(teq_low) and Base(teq_high) match RLVR(1.0) PPL within 1e-4
    teq = solve_bidirectional_teq(base_npz, rlvr_npz)
    assert not bool(teq["out_of_bounds"])
    assert 0.25 < teq["teq_low"] < 1.00
    assert 1.00 < teq["teq_high"] < 4.00
    assert abs(teq["ppl_at_teq_low"] - teq["target_ppl"]) < 1e-4
    assert abs(teq["ppl_at_teq_high"] - teq["target_ppl"]) < 1e-4

    # Out-of-bounds target (PPL unreachable by Base inside [0.25, 4.0]) -> oob=True
    impossible_npz = _write_synthetic_val_npz(
        tmp_path / "impossible_val.npz", t_opt=1.00, q_top=0.95
    )
    teq_oob = solve_bidirectional_teq(base_npz, impossible_npz)
    assert bool(teq_oob["out_of_bounds"])
    assert math.isnan(teq_oob["teq_low"])
    assert math.isnan(teq_oob["teq_high"])

    # Common reachable PPL: RLVR bottleneck uses tangential minimum without brentq crash!
    common = solve_common_reachable_ppl(
        {
            "base": base_npz,
            "sft": sft_npz,
            "dpo": dpo_npz,
            "rlvr": rlvr_npz,
        }
    )
    assert common["bottleneck_stage"] == "rlvr"
    stages_map = common["stages"]
    assert isinstance(stages_map, dict)
    rlvr_common = stages_map["rlvr"]
    assert np.isclose(rlvr_common["t_common_low"], rlvr_common["t_nll_cont"], atol=1e-9)
    assert np.isclose(rlvr_common["t_common_high"], rlvr_common["t_nll_cont"], atol=1e-9)
    assert not bool(rlvr_common["out_of_bounds"])

    base_common = stages_map["base"]
    assert 0.25 < base_common["t_common_low"] < 1.00
    assert 1.00 < base_common["t_common_high"] < 4.00
    assert not bool(base_common["out_of_bounds"])

    calib_df = build_val_logits_calibration_rows(
        "olmo2_7b",
        {
            "base": base_npz,
            "sft": sft_npz,
            "dpo": dpo_npz,
            "rlvr": rlvr_npz,
        },
    )
    assert tuple(calib_df.columns) == VAL_LOGITS_CALIBRATION_COLUMNS
    assert len(calib_df) == 4
    assert (calib_df["interp_max_diff_bits"] >= 0.0).all()


def test_evaluate_equal_ppl_suite_pairwise_and_common_pmean(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    processed_root = tmp_path / "data" / "processed"
    outputs_root = tmp_path / "outputs"
    work_dir = tmp_path / "work_eq"
    processed_root.mkdir(parents=True, exist_ok=True)

    texts_df, inf_df, rt_df = _make_synthetic_t_grid_corpus(
        corpus="provo",
        n_passages=5,
        n_subjects=3,
        n_words=10,
        temps=(0.50, 0.70, 1.00, 1.20, 1.80, 2.50),
        optimal_temp=1.00,
    )
    texts_df.to_parquet(processed_root / "provo_texts.parquet", index=False)
    rt_df.to_parquet(processed_root / "provo_rt.parquet", index=False)

    for stage in ("base", "sft", "dpo", "rlvr"):
        inf_dir = outputs_root / "inference" / "olmo2_7b" / stage
        inf_dir.mkdir(parents=True, exist_ok=True)
        inf_df.to_parquet(inf_dir / "provo.parquet", index=False)

    # Add a tail scan for base high to confirm merge + mapping works seamlessly
    tail_dir = outputs_root / "temperature" / "tail_scans" / "olmo2_7b" / "base"
    tail_dir.mkdir(parents=True, exist_ok=True)
    tail_high = inf_df.loc[:, ["corpus", "text_id", "word_id"]].copy()
    tail_high["surprisal_t2_80"] = inf_df["surprisal_t2_50"] * 0.95
    tail_high.to_parquet(tail_dir / "provo_high.parquet", index=False)

    teq_rows = pd.DataFrame(
        [
            {
                "family": "olmo2_7b",
                "stage": "base",
                "t_nll_cont": 1.00,
                "ppl_at_t_nll_cont": 4.2,
                "t_nll_grid": 1.00,
                "delta_nll_bits": 0.0,
                "teq_low_base": float("nan"),
                "teq_high_base": float("nan"),
                "t_common_low": 0.71,
                "t_common_high": 1.79,
                "ppl_common": 8.4,
                "out_of_bounds": False,
                "interp_max_diff_bits": 0.01,
            },
            {
                "family": "olmo2_7b",
                "stage": "sft",
                "t_nll_cont": 1.10,
                "ppl_at_t_nll_cont": 6.1,
                "t_nll_grid": 1.10,
                "delta_nll_bits": 0.0,
                "teq_low_base": 0.72,
                "teq_high_base": 1.78,
                "t_common_low": 0.72,
                "t_common_high": 1.78,
                "ppl_common": 8.4,
                "out_of_bounds": False,
                "interp_max_diff_bits": 0.01,
            },
            {
                "family": "olmo2_7b",
                "stage": "dpo",
                "t_nll_cont": 1.15,
                "ppl_at_t_nll_cont": 7.2,
                "t_nll_grid": 1.20,
                "delta_nll_bits": 0.0,
                "teq_low_base": 0.70,
                "teq_high_base": 2.48,
                "t_common_low": 1.01,
                "t_common_high": 1.21,
                "ppl_common": 8.4,
                "out_of_bounds": False,
                "interp_max_diff_bits": 0.01,
            },
            {
                "family": "olmo2_7b",
                "stage": "rlvr",
                "t_nll_cont": 1.20,
                "ppl_at_t_nll_cont": 8.4,
                "t_nll_grid": 1.20,
                "delta_nll_bits": 0.0,
                "teq_low_base": 0.69,
                "teq_high_base": 2.81,  # maps to tail-scanned 2.80!
                "t_common_low": 1.20,
                "t_common_high": 1.20,
                "ppl_common": 8.4,
                "out_of_bounds": False,
                "interp_max_diff_bits": 0.01,
            },
        ]
    )

    seen_model_codes: set[str] = set()

    def _fake_run_julia_batch(
        frame_df: pd.DataFrame,
        jobs: list[dict[str, object]],
        work_dir: Path,
        julia_bin: str = "julia",
        force: bool = False,
    ) -> tuple[pd.DataFrame, pd.DataFrame]:
        del julia_bin, force
        assert "passage_mean_surp" in frame_df.columns
        assert np.all(np.isfinite(frame_df["passage_mean_surp"].to_numpy(dtype=np.float64)))
        is_base = "__base__" in work_dir.name
        res_rows: list[dict[str, object]] = []
        obs_chunks: list[pd.DataFrame] = []
        for job in jobs:
            jid = str(job["job_id"])
            mcode = str(job["model_code"])
            seen_model_codes.add(mcode)
            tf = int(job["test_fold"])  # type: ignore[arg-type]
            te = frame_df[frame_df["fold_id"] == tf]
            base_ll = -4.50
            if mcode == "M1":
                ll_val = base_ll + (0.20 if is_base else 0.12)
            elif mcode == "M1_pmean":
                ll_val = base_ll + (0.18 if is_base else 0.10)
            else:
                ll_val = base_ll
            ll_arr = np.full(len(te), ll_val, dtype=np.float64)
            obs_chunks.append(
                pd.DataFrame(
                    {
                        "row_uid": te["row_uid"].to_numpy(dtype=np.int64),
                        "job_id": [jid] * len(te),
                        "loglik": ll_arr,
                    }
                )
            )
            res_rows.append(
                {
                    "job_id": jid,
                    "fold_id": tf,
                    "model_code": mcode,
                    "cv_type": str(job["cv_type"]),
                    "converged": True,
                    "is_singular": False,
                    "n_train": int(len(frame_df) - len(te)),
                    "n_test": int(len(te)),
                    "mean_loglik": float(np.mean(ll_arr)),
                    "sum_loglik": float(np.sum(ll_arr)),
                    "sigma_resid": 10.0,
                    "sigma_unseen": 5.0,
                    "variance_components": {},
                    "fixed_effects": {},
                    "elapsed_sec": 0.01,
                    "error_msg": "",
                }
            )
        return pd.DataFrame(res_rows), pd.concat(obs_chunks, ignore_index=True)

    monkeypatch.setattr("posttrain_rt.temperature.run_julia_batch", _fake_run_julia_batch)

    out_df = evaluate_equal_ppl_suite(
        family="olmo2_7b",
        corpus="provo",
        teq_rows=teq_rows,
        processed_root=processed_root,
        outputs_root=outputs_root,
        work_dir=work_dir,
    )
    assert tuple(out_df.columns) == TEQ_EQUAL_PPL_COLUMNS
    assert seen_model_codes == {"M0", "M1", "M0_pmean", "M1_pmean"}
    assert set(out_df["comparison_type"]) == {"pairwise_teq", "common_ppl"}
    assert set(out_df["arm"]) == {"low", "high"}
    assert set(out_df["model_code"]) == {"M1", "M1_pmean"}
    # pairwise: 3 stages * 2 arms * 2 models = 12; common_ppl: 4 stages * 2 arms * 2 models = 16
    assert len(out_df) == 28

    rlvr_high_m1 = out_df[
        (out_df["comparison_type"] == "pairwise_teq")
        & (out_df["arm"] == "high")
        & (out_df["target_stage"] == "rlvr")
        & (out_df["model_code"] == "M1")
    ].iloc[0]
    assert np.isclose(rlvr_high_m1["temp_used"], 2.80)
    assert np.isclose(rlvr_high_m1["diff_vs_target_or_base"], 0.08)


def test_build_h3_matrix_report_classifications(tmp_path: Path) -> None:
    nested_df = pd.DataFrame(
        [
            {
                "family": "olmo2_7b",
                "stage": "sft",
                "corpus": "provo",
                "median_tstar": 1.30,
                "mode_tstar": 1.30,
                "boundary_hit": "none",
                "needs_tail_scan": False,
                "used_tail_scan": False,
                "mean_delta_ll_t1": 0.0100,
                "mean_delta_ll_tstar": 0.0450,
                "delta_tstar_vs_t1": 0.0350,
                "ci_low": 0.0250,
                "ci_high": 0.0450,  # 0.0100 + 0.0450 = 0.0550 >= 0.0500 (overlaps Base)
                "p_perm": 0.0002,
                "recovery": 0.8750,
                "base_delta_ll": 0.0500,
            },
            {
                "family": "olmo2_7b",
                "stage": "dpo",
                "corpus": "provo",
                "median_tstar": 1.40,
                "mode_tstar": 1.40,
                "boundary_hit": "none",
                "needs_tail_scan": False,
                "used_tail_scan": False,
                "mean_delta_ll_t1": 0.0100,
                "mean_delta_ll_tstar": 0.0280,
                "delta_tstar_vs_t1": 0.0180,
                "ci_low": 0.0100,
                "ci_high": 0.0260,
                "p_perm": 0.0010,
                "recovery": 0.4500,
                "base_delta_ll": 0.0500,
            },
            {
                "family": "olmo3_7b",
                "stage": "rlvr",
                "corpus": "geco",
                "median_tstar": 1.20,
                "mode_tstar": 1.20,
                "boundary_hit": "none",
                "needs_tail_scan": False,
                "used_tail_scan": False,
                "mean_delta_ll_t1": 0.0100,
                "mean_delta_ll_tstar": 0.0120,
                "delta_tstar_vs_t1": 0.0020,
                "ci_low": -0.0020,
                "ci_high": 0.0060,
                "p_perm": 0.3500,
                "recovery": 0.0500,
                "base_delta_ll": 0.0500,
            },
            {
                "family": "olmo2_7b",
                "stage": "sft",
                "corpus": "natural_stories",
                "median_tstar": 1.00,
                "mode_tstar": 1.00,
                "boundary_hit": "none",
                "needs_tail_scan": False,
                "used_tail_scan": False,
                "mean_delta_ll_t1": 0.0520,
                "mean_delta_ll_tstar": 0.0530,
                "delta_tstar_vs_t1": 0.0010,
                "ci_low": -0.0010,
                "ci_high": 0.0030,
                "p_perm": 0.4000,
                "recovery": float("nan"),
                "base_delta_ll": 0.0500,
            },
        ],
        columns=list(NESTED_TSTAR_COLUMNS),
    )

    teq_df = pd.DataFrame(
        [
            {
                "family": "olmo2_7b",
                "corpus": "provo",
                "comparison_type": "pairwise_teq",
                "arm": "high",
                "target_stage": "sft",
                "model_code": "M1",
                "temp_used": 1.80,
                "mean_delta_ll": 0.0480,
                "boot_ci_low": 0.0400,
                "boot_ci_high": 0.0560,
                "diff_vs_target_or_base": 0.0380,
                "diff_ci_low": 0.0250,
                "diff_ci_high": 0.0510,
                "p_perm": 0.0002,
            },
            {
                "family": "olmo2_7b",
                "corpus": "provo",
                "comparison_type": "common_ppl",
                "arm": "high",
                "target_stage": "sft",
                "model_code": "M1_pmean",
                "temp_used": 1.80,
                "mean_delta_ll": 0.0410,
                "boot_ci_low": 0.0340,
                "boot_ci_high": 0.0480,
                "diff_vs_target_or_base": -0.0050,
                "diff_ci_low": -0.0110,
                "diff_ci_high": 0.0010,
                "p_perm": 0.0900,
            },
        ],
        columns=list(TEQ_EQUAL_PPL_COLUMNS),
    )

    out_path = tmp_path / "outputs" / "temperature" / "h3_matrix_report.md"

    def _m(fam: str, cor: str, stg: str, rec: float, hi: float, p: float) -> dict[str, object]:
        return {
            "family": fam,
            "corpus": cor,
            "stage": stg,
            "delta_matched": hi - 0.01,
            "ci_low": 0.0250,
            "ci_high": hi,
            "p_perm": p,
            "recovery_matched": rec,
            "ppp_base_tstar": 0.05,
            "bound_note": "",
            "n_obs": 10,
            "n_clusters": 2,
            "n_dropped": 0,
        }

    matched_df = pd.DataFrame(
        [
            _m("olmo2_7b", "provo", "sft", 0.8750, 0.0010, 0.0002),
            _m("olmo2_7b", "provo", "dpo", 0.4500, -0.0100, 0.0100),
            _m("olmo3_7b", "geco", "rlvr", 0.0500, -0.0300, 0.3000),
            _m("olmo2_7b", "natural_stories", "sft", float("nan"), 0.0, 0.4),
        ]
    )
    res_path = build_h3_matrix_report(nested_df, teq_df, out_path, matched_df=matched_df)
    assert res_path == out_path
    assert out_path.is_file()

    report_text = out_path.read_text(encoding="utf-8")
    assert "H1+H3 tam geri kazanım" in report_text
    assert "kısmi geri kazanım" in report_text
    assert "yapısal kayma" in report_text
    assert "bozulma yok" in report_text
    assert "0.0002" in report_text
    assert "0.0250" in report_text
    assert "0.875" in report_text
    assert "M1_pmean" in report_text
    assert "/home/" not in report_text
    assert "/Users/" not in report_text


def _persist_fake_batch(
    work_dir: Path, frame_df: pd.DataFrame, res_df: pd.DataFrame, obs_df: pd.DataFrame
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Write the artifacts the real run_julia_batch leaves in work_dir (read by Delta_matched)."""
    work_dir.mkdir(parents=True, exist_ok=True)
    frame_df.reset_index(drop=True).to_feather(work_dir / "frame.arrow")
    obs_df.reset_index(drop=True).to_feather(work_dir / "obs_loglik.arrow")
    (work_dir / "job_results.json").write_text(res_df.to_json(orient="records"))
    return res_df, obs_df


def test_run_temperature_cli_boundary_without_and_with_tail_scan(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    import importlib.util
    import logging

    processed_dir = tmp_path / "data" / "processed"
    outputs_dir = tmp_path / "outputs"
    work_dir = tmp_path / "work_temp"
    processed_dir.mkdir(parents=True, exist_ok=True)

    # Build a synthetic corpus where base=1.00, sft=1.50, dpo=1.80, rlvr=2.90 (hits 2.50 on Wave 1).
    texts_df, full_inf_template, rt_df = _make_synthetic_t_grid_corpus(
        corpus="provo",
        n_passages=6,
        n_subjects=4,
        n_words=10,
        temps=(*T_GRID, *TAIL_HIGH_GRID),
        optimal_temp=2.90,
        seed=41,
    )
    texts_df.to_parquet(processed_dir / "provo_texts.parquet", index=False)
    rt_df.to_parquet(processed_dir / "provo_rt.parquet", index=False)

    # Reference optimal surprisal that generated rt_df.
    opt_surp = full_inf_template["surprisal_t2_90"].to_numpy(dtype=np.float64)
    rng = np.random.default_rng(77)

    def _build_stage_inf(opt_t: float, temps: Sequence[float]) -> pd.DataFrame:
        df = full_inf_template.loc[
            :,
            [
                "corpus",
                "text_id",
                "word_id",
                "word",
                "n_subtokens",
                "punctuation_merged",
                "window_boundary",
            ],
        ].copy()
        for t in temps:
            suf = temp_col_suffix(t)
            dist = abs(float(t) - opt_t)
            if dist <= 1e-9:
                vals = opt_surp
            elif opt_t > 2.50 and abs(float(t) - 2.50) <= 1e-9:
                # Best available on Wave 1 grid [0.50, 2.50] when true optimum is 2.90.
                vals = np.maximum(0.05, opt_surp + rng.normal(0.0, 0.05, size=len(opt_surp)))
            else:
                noise = rng.normal(0.0, 3.5 * max(0.35, dist), size=len(opt_surp))
                vals = np.maximum(0.05, opt_surp * (1.0 + 0.25 * (float(t) - opt_t)) + noise)
            df[f"surprisal_{suf}"] = vals
            df[f"entropy_first_{suf}"] = 2.0 + 0.5 * float(t)
            df[f"entropy_mean_{suf}"] = 2.0 + 0.5 * float(t)
        return df

    stage_opt_temps = {"base": 1.00, "sft": 1.50, "dpo": 1.80, "rlvr": 2.90}
    tail_source_by_stage: dict[str, pd.DataFrame] = {}
    for stage, opt_t in stage_opt_temps.items():
        inf_dir = outputs_dir / "inference" / "olmo2_7b" / stage
        inf_dir.mkdir(parents=True, exist_ok=True)
        wave1_inf = _build_stage_inf(opt_t, T_GRID)
        wave1_inf.to_parquet(inf_dir / "provo.parquet", index=False)
        tail_source_by_stage[stage] = _build_stage_inf(opt_t, TAIL_HIGH_GRID)

    # Build val_logits.npz where ONLY rlvr/base need high tail scan (teq_high_base ~ 2.66).
    q_by_stage = {
        "base": (1.00, 0.66),
        "sft": (1.05, 0.60),
        "dpo": (1.08, 0.58),
        "rlvr": (1.10, 0.49),
    }
    for stage, (t_opt, q_top) in q_by_stage.items():
        val_path = outputs_dir / "validation_logits" / "olmo2_7b" / stage / "val_logits.npz"
        _write_synthetic_val_npz(val_path, t_opt=t_opt, q_top=q_top)

    def _fake_run_julia_batch(
        frame_df: pd.DataFrame,
        jobs: list[dict[str, object]],
        batch_work_dir: Path,
        julia_bin: str = "julia",
        force: bool = False,
    ) -> tuple[pd.DataFrame, pd.DataFrame]:
        del julia_bin, force
        name = batch_work_dir.name
        is_base = "__base__" in name
        is_tstar = name.startswith("nested_tstar")
        res_rows: list[dict[str, object]] = []
        obs_chunks: list[pd.DataFrame] = []
        for job in jobs:
            jid = str(job["job_id"])
            mcode = str(job["model_code"])
            tf = int(job["test_fold"])  # type: ignore[arg-type]
            te = frame_df[frame_df["fold_id"] == tf]
            base_ll = -4.50
            if mcode in ("M1", "M1_pmean"):
                bonus = 0.20 if is_base else (0.17 if is_tstar else 0.10)
                ll_val = base_ll + bonus
            else:
                ll_val = base_ll
            ll_arr = np.full(len(te), ll_val, dtype=np.float64) + 0.002 * (
                te["row_uid"].to_numpy(dtype=np.float64) % 3
            )
            obs_chunks.append(
                pd.DataFrame(
                    {
                        "row_uid": te["row_uid"].to_numpy(dtype=np.int64),
                        "job_id": [jid] * len(te),
                        "loglik": ll_arr,
                    }
                )
            )
            res_rows.append(
                {
                    "job_id": jid,
                    "fold_id": tf,
                    "model_code": mcode,
                    "cv_type": str(job["cv_type"]),
                    "converged": True,
                    "is_singular": False,
                    "n_train": int(len(frame_df) - len(te)),
                    "n_test": int(len(te)),
                    "mean_loglik": float(np.mean(ll_arr)),
                    "sum_loglik": float(np.sum(ll_arr)),
                    "sigma_resid": 10.0,
                    "sigma_unseen": 5.0,
                    "variance_components": {},
                    "fixed_effects": {},
                    "elapsed_sec": 0.01,
                    "error_msg": "",
                }
            )
        return _persist_fake_batch(
            batch_work_dir,
            frame_df,
            pd.DataFrame(res_rows),
            pd.concat(obs_chunks, ignore_index=True),
        )

    tail_calls: list[list[tuple[str, str, str, str, tuple[float, ...]]]] = []

    def _fake_run_modal_tail_scan(
        targets: list[tuple[CheckpointSpec, str, str, tuple[float, ...]]],
        processed_root: Path,
        outputs_root: Path,
        gpu: str = "auto",
        force: bool = False,
    ) -> list[Path]:
        del processed_root, gpu, force
        call_summary: list[tuple[str, str, str, str, tuple[float, ...]]] = []
        produced: list[Path] = []
        for spec_obj, corpus_name, side, t_grid in targets:
            fam = str(spec_obj.family)
            stg = str(spec_obj.stage)
            call_summary.append((fam, stg, corpus_name, side, tuple(t_grid)))
            tail_dir = outputs_root / "temperature" / "tail_scans" / fam / stg
            tail_dir.mkdir(parents=True, exist_ok=True)
            out_pq = tail_dir / f"{corpus_name}_{side}.parquet"
            src_df = tail_source_by_stage[stg]
            src_df.to_parquet(out_pq, index=False)
            produced.append(out_pq)
        tail_calls.append(call_summary)
        return produced

    monkeypatch.setattr("posttrain_rt.temperature.run_julia_batch", _fake_run_julia_batch)
    monkeypatch.setattr("posttrain_rt.modal_runner.run_modal_tail_scan", _fake_run_modal_tail_scan)

    script_path = Path(__file__).resolve().parents[1] / "scripts" / "run_temperature.py"
    spec = importlib.util.spec_from_file_location("run_temperature_script", script_path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    # 1. Without --run-tail-scan: logs warning, sets needs_tail_scan=True, used_tail_scan=False
    caplog.clear()
    with caplog.at_level(logging.WARNING):
        rc1 = module.main(
            [
                "--corpora",
                "provo",
                "--family",
                "olmo2_7b",
                "--processed-dir",
                str(processed_dir),
                "--outputs-dir",
                str(outputs_dir),
                "--work-dir",
                str(work_dir),
            ]
        )
    assert rc1 == 0
    assert len(tail_calls) == 0
    assert any(rec.levelno >= logging.WARNING for rec in caplog.records)

    temp_out = outputs_dir / "temperature"
    nested_df_1 = pd.read_csv(temp_out / "nested_tstar_results.csv")
    calib_df_1 = pd.read_csv(temp_out / "val_logits_calibration.csv")
    teq_df_1 = pd.read_csv(temp_out / "teq_equal_ppl_results.csv")
    report_path = temp_out / "h3_matrix_report.md"

    assert tuple(nested_df_1.columns) == NESTED_TSTAR_COLUMNS
    assert tuple(calib_df_1.columns) == VAL_LOGITS_CALIBRATION_COLUMNS
    assert tuple(teq_df_1.columns) == TEQ_EQUAL_PPL_COLUMNS
    assert report_path.is_file()
    assert not (nested_df_1["used_tail_scan"].astype(bool)).any()

    rlvr_1 = nested_df_1[nested_df_1["stage"] == "rlvr"].iloc[0]
    assert rlvr_1["boundary_hit"] == "high"
    assert bool(rlvr_1["needs_tail_scan"]) is True
    assert bool(rlvr_1["used_tail_scan"]) is False
    assert np.isclose(float(rlvr_1["median_tstar"]), 2.50)

    # 2. With --run-tail-scan: calls run_modal_tail_scan ONLY for boundary/out-of-range targets,
    #    merges tail scan columns, re-runs targeted nested-CV, and sets used_tail_scan=True.
    rc2 = module.main(
        [
            "--corpora",
            "provo",
            "--family",
            "olmo2_7b",
            "--run-tail-scan",
            "--gpu",
            "L4",
            "--processed-dir",
            str(processed_dir),
            "--outputs-dir",
            str(outputs_dir),
            "--work-dir",
            str(work_dir),
            "--force",
        ]
    )
    assert rc2 == 0
    assert len(tail_calls) == 1
    called_targets = {(fam, stg, corp, side) for fam, stg, corp, side, _ in tail_calls[0]}
    assert called_targets == {
        ("olmo2_7b", "base", "provo", "high"),
        ("olmo2_7b", "rlvr", "provo", "high"),
    }
    for _, _, _, side, grid in tail_calls[0]:
        assert side == "high"
        assert grid == TAIL_HIGH_GRID
    assert TAIL_LOW_GRID == (0.2, 0.3, 0.4)

    nested_df_2 = pd.read_csv(temp_out / "nested_tstar_results.csv")
    teq_df_2 = pd.read_csv(temp_out / "teq_equal_ppl_results.csv")

    rlvr_2 = nested_df_2[nested_df_2["stage"] == "rlvr"].iloc[0]
    assert bool(rlvr_2["used_tail_scan"]) is True
    assert rlvr_2["boundary_hit"] == "none"
    assert np.isclose(float(rlvr_2["median_tstar"]), 2.90)

    for non_target_stage in ("sft", "dpo"):
        row_nt = nested_df_2[nested_df_2["stage"] == non_target_stage].iloc[0]
        assert bool(row_nt["used_tail_scan"]) is False

    rlvr_pair = teq_df_2[
        (teq_df_2["comparison_type"] == "pairwise_teq")
        & (teq_df_2["arm"] == "high")
        & (teq_df_2["target_stage"] == "rlvr")
        & (teq_df_2["model_code"] == "M1")
    ].iloc[0]
    assert float(rlvr_pair["temp_used"]) > 2.50

    report_text = report_path.read_text(encoding="utf-8")
    assert "/home/" not in report_text
    assert "/Users/" not in report_text
    # The pipeline itself must produce the primary matched-delta table and feed it to the report.
    matched_out = pd.read_csv(temp_out / "matched_delta_results.csv")
    assert tuple(matched_out.columns) == MATCHED_DELTA_COLUMNS
    assert set(matched_out["stage"]) == {"sft", "dpo", "rlvr"}
    assert "matched sonucu yok" not in report_text


def test_run_temperature_cli_no_targets_skips_tail_scan(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import importlib.util

    processed_dir = tmp_path / "data" / "processed"
    outputs_dir = tmp_path / "outputs"
    processed_dir.mkdir(parents=True, exist_ok=True)

    texts_df, inf_template, rt_df = _make_synthetic_t_grid_corpus(
        corpus="provo",
        n_passages=5,
        n_subjects=3,
        n_words=10,
        temps=T_GRID,
        optimal_temp=1.50,
        seed=99,
    )
    texts_df.to_parquet(processed_dir / "provo_texts.parquet", index=False)
    rt_df.to_parquet(processed_dir / "provo_rt.parquet", index=False)

    for stage in ("base", "sft", "dpo", "rlvr"):
        inf_dir = outputs_dir / "inference" / "olmo2_7b" / stage
        inf_dir.mkdir(parents=True, exist_ok=True)
        inf_template.to_parquet(inf_dir / "provo.parquet", index=False)

    q_by_stage = {
        "base": (1.00, 0.66),
        "sft": (1.05, 0.60),
        "dpo": (1.08, 0.58),
        "rlvr": (1.10, 0.54),
    }
    for stage, (t_opt, q_top) in q_by_stage.items():
        val_path = outputs_dir / "validation_logits" / "olmo2_7b" / stage / "val_logits.npz"
        _write_synthetic_val_npz(val_path, t_opt=t_opt, q_top=q_top)

    def _fake_run_julia_batch(
        frame_df: pd.DataFrame,
        jobs: list[dict[str, object]],
        batch_work_dir: Path,
        julia_bin: str = "julia",
        force: bool = False,
    ) -> tuple[pd.DataFrame, pd.DataFrame]:
        del julia_bin, force
        res_rows: list[dict[str, object]] = []
        obs_chunks: list[pd.DataFrame] = []
        for job in jobs:
            jid = str(job["job_id"])
            mcode = str(job["model_code"])
            tf = int(job["test_fold"])  # type: ignore[arg-type]
            te = frame_df[frame_df["fold_id"] == tf]
            ll_val = -4.50 + (0.15 if mcode in ("M1", "M1_pmean") else 0.0)
            ll_arr = np.full(len(te), ll_val, dtype=np.float64)
            obs_chunks.append(
                pd.DataFrame(
                    {
                        "row_uid": te["row_uid"].to_numpy(dtype=np.int64),
                        "job_id": [jid] * len(te),
                        "loglik": ll_arr,
                    }
                )
            )
            res_rows.append(
                {
                    "job_id": jid,
                    "fold_id": tf,
                    "model_code": mcode,
                    "cv_type": str(job["cv_type"]),
                    "converged": True,
                    "is_singular": False,
                    "n_train": int(len(frame_df) - len(te)),
                    "n_test": int(len(te)),
                    "mean_loglik": float(np.mean(ll_arr)),
                    "sum_loglik": float(np.sum(ll_arr)),
                    "sigma_resid": 10.0,
                    "sigma_unseen": 5.0,
                    "variance_components": {},
                    "fixed_effects": {},
                    "elapsed_sec": 0.01,
                    "error_msg": "",
                }
            )
        return _persist_fake_batch(
            batch_work_dir,
            frame_df,
            pd.DataFrame(res_rows),
            pd.concat(obs_chunks, ignore_index=True),
        )

    tail_called = 0

    def _fake_run_modal_tail_scan(*args: object, **kwargs: object) -> list[Path]:
        nonlocal tail_called
        del args, kwargs
        tail_called += 1
        return []

    monkeypatch.setattr("posttrain_rt.temperature.run_julia_batch", _fake_run_julia_batch)
    monkeypatch.setattr("posttrain_rt.modal_runner.run_modal_tail_scan", _fake_run_modal_tail_scan)

    script_path = Path(__file__).resolve().parents[1] / "scripts" / "run_temperature.py"
    spec = importlib.util.spec_from_file_location("run_temperature_script_notarget", script_path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    rc = module.main(
        [
            "--corpora",
            "provo",
            "--family",
            "olmo2_7b",
            "--run-tail-scan",
            "--processed-dir",
            str(processed_dir),
            "--outputs-dir",
            str(outputs_dir),
        ]
    )
    assert rc == 0
    assert tail_called == 0
    nested_df = pd.read_csv(outputs_dir / "temperature" / "nested_tstar_results.csv")
    assert not (nested_df["needs_tail_scan"].astype(bool)).any()
    assert not (nested_df["used_tail_scan"].astype(bool)).any()


class _ParabolaEvaluator:
    """Fake PPL curve ``10 + 100 (t - t_min)^2``; roots are ``t_min +/- sqrt((p - 10) / 100)``."""

    def __init__(self, t_min: float) -> None:
        self.t_min = t_min

    def ppl(self, t_val: float) -> float:
        return 10.0 + 100.0 * (t_val - self.t_min) ** 2


def _solve_parabola(t_min: float, target: float) -> tuple[float, float, bool, bool]:
    from posttrain_rt.temperature import _solve_two_arms

    return _solve_two_arms(
        _ParabolaEvaluator(t_min),  # type: ignore[arg-type]
        target,
        t_min,
        strict_unit_split=True,
    )


def test_solve_two_arms_pivot_below_one_same_side_returns_root_nearest_one() -> None:
    t_low, t_high, oob_low, oob_high = _solve_parabola(0.6, 20.0)
    assert t_low == pytest.approx(0.6 + math.sqrt(0.1), abs=1e-5)
    assert oob_low is False
    assert math.isnan(t_high)
    assert oob_high is True


def test_solve_two_arms_pivot_above_one_same_side_returns_root_nearest_one() -> None:
    t_low, t_high, oob_low, oob_high = _solve_parabola(1.6, 20.0)
    assert math.isnan(t_low)
    assert oob_low is True
    assert t_high == pytest.approx(1.6 - math.sqrt(0.1), abs=1e-5)
    assert oob_high is False


def test_solve_two_arms_two_sided_case_unchanged() -> None:
    t_low, t_high, oob_low, oob_high = _solve_parabola(1.2, 20.0)
    assert t_low == pytest.approx(1.2 - math.sqrt(0.1), abs=1e-5)
    assert t_high == pytest.approx(1.2 + math.sqrt(0.1), abs=1e-5)
    assert (oob_low, oob_high) == (False, False)


def test_solve_two_arms_target_below_minimum_is_unreachable() -> None:
    t_low, t_high, oob_low, oob_high = _solve_parabola(0.6, 5.0)
    assert math.isnan(t_low) and math.isnan(t_high)
    assert (oob_low, oob_high) == (True, True)


def _write_nested_dir(
    root: Path,
    name: str,
    effect: float,
    *,
    corpus: str = "provo",
    drop_uid: int | None = None,
) -> None:
    """Tiny nested work dir: 12 groups x 5 rows, 2 folds, M1-M0 delta = effect."""
    run = root / name
    run.mkdir(parents=True)
    n = 60
    group = np.repeat(np.arange(12), 5)
    fold = group % 2
    frame = pd.DataFrame(
        {
            "row_uid": np.arange(n, dtype=np.int64),
            "corpus": corpus,
            "subject_id": [f"s{i % 5}" for i in range(n)],
            "text_id": [f"t{g}" for g in group],
            "group_id": [f"t{g}" for g in group],
            "word_id": np.arange(n, dtype=np.int32),
        }
    )
    rng = np.random.default_rng(sum(map(ord, name)))
    noise = rng.normal(0.0, 1e-4, n)
    obs, jobs = [], []
    for f in (0, 1):
        idx = np.flatnonzero(fold == f)
        if drop_uid is not None:
            idx = idx[idx != drop_uid]
        obs.append(pd.DataFrame({"row_uid": idx, "job_id": f"M0_f{f}", "loglik": -6.0}))
        obs.append(
            pd.DataFrame(
                {
                    "row_uid": idx,
                    "job_id": f"M1_f{f}",
                    "loglik": -6.0 + effect + noise[idx],
                }
            )
        )
        for m in (0, 1):
            jobs.append(
                {
                    "job_id": f"M{m}_f{f}",
                    "fold_id": f,
                    "converged": True,
                    "mean_loglik": -6.0,
                }
            )
    frame.to_feather(run / "frame.arrow")
    pd.concat(obs, ignore_index=True).to_feather(run / "obs_loglik.arrow")
    (run / "job_results.json").write_text(json.dumps(jobs))


def _nested_row(stage: str, t1: float, ts: float, tstar: float, **kw: object) -> dict[str, object]:
    row: dict[str, object] = {
        "family": "fam",
        "stage": stage,
        "corpus": "provo",
        "median_tstar": tstar,
        "mode_tstar": tstar,
        "boundary_hit": "none",
        "needs_tail_scan": False,
        "used_tail_scan": False,
        "mean_delta_ll_t1": t1,
        "mean_delta_ll_tstar": ts,
        "delta_tstar_vs_t1": ts - t1,
        "ci_low": 0.0,
        "ci_high": 0.0,
        "p_perm": 0.5,
        "recovery": float("nan"),
        "base_delta_ll": 0.0,
    }
    row.update(kw)
    return row


def test_compute_recovery_matched_definition_and_nan_guard() -> None:
    # L1 = 0.010 - 0.004 = 0.006 ; Lm = 0.012 - 0.0105 = 0.0015 ; Recovery_matched = 0.75
    rec = compute_recovery_matched(0.004, 0.010, 0.0105, 0.012)
    assert rec == pytest.approx(0.75)
    # No degradation at T=1 (L1 <= 0): undefined.
    assert math.isnan(compute_recovery_matched(0.010, 0.004, 0.011, 0.012))
    assert math.isnan(compute_recovery_matched(0.004, float("nan"), 0.011, 0.012))


def test_compute_matched_delta_table_pairs_on_row_uid_and_reports_dropped(
    tmp_path: Path,
) -> None:
    runs = tmp_path / "runs"
    _write_nested_dir(runs, "nested_tstar__fam__base__provo", 0.010)
    _write_nested_dir(runs, "nested_tstar__fam__dpo__provo", 0.0095, drop_uid=7)
    nested = pd.DataFrame(
        [
            _nested_row("base", 0.008, 0.010, 1.5),
            _nested_row("dpo", 0.004, 0.0095, 1.3),
        ]
    )
    out = compute_matched_delta_table(runs, nested)
    assert list(out.columns) == list(MATCHED_DELTA_COLUMNS)
    assert len(out) == 1  # base rows excluded
    r = out.iloc[0]
    assert r["stage"] == "dpo" and r["tstar_stage"] == 1.3 and r["tstar_base"] == 1.5
    assert r["delta_matched"] == pytest.approx(-0.0005, abs=1e-4)
    assert r["n_obs"] == 59 and r["n_dropped"] == 1 and r["n_clusters"] == 12
    assert r["ci_low"] < r["delta_matched"] < r["ci_high"]
    assert r["bound_note"] == ""
    # Recovery from CSV PPPs: L1 = 0.008-0.004 ; Lm = 0.010-0.0095
    assert r["recovery_matched"] == pytest.approx(1 - 0.0005 / 0.004)


def test_compute_matched_delta_table_prefers_tail_dir_and_flags_boundary(
    tmp_path: Path,
) -> None:
    runs = tmp_path / "runs"
    _write_nested_dir(runs, "nested_tstar__fam__base__provo", 0.010)
    _write_nested_dir(runs, "nested_tstar__fam__dpo__provo", 0.0001)  # must NOT be used
    _write_nested_dir(runs, "nested_tstar_tail__fam__dpo__provo", 0.0095)
    nested = pd.DataFrame(
        [
            _nested_row("base", 0.008, 0.010, 1.5, boundary_hit="high"),
            _nested_row("dpo", 0.004, 0.0095, 1.3, used_tail_scan=True, boundary_hit="high"),
        ]
    )
    r = compute_matched_delta_table(runs, nested).iloc[0]
    assert r["delta_matched"] == pytest.approx(-0.0005, abs=1e-4)
    assert r["bound_note"] == "alt sınır"  # base hit boundary without tail scan


def test_compute_matched_delta_table_flags_boundary_hit_after_tail_scan(
    tmp_path: Path,
) -> None:
    # T* still on the merged-grid edge (e.g. 4.0) after the tail scan is still a bound.
    runs = tmp_path / "runs"
    _write_nested_dir(runs, "nested_tstar__fam__base__provo", 0.010)
    _write_nested_dir(runs, "nested_tstar_tail__fam__dpo__provo", 0.0095)
    nested = pd.DataFrame(
        [
            _nested_row("base", 0.008, 0.010, 1.5),
            _nested_row("dpo", 0.004, 0.0095, 4.0, used_tail_scan=True, boundary_hit="high"),
        ]
    )
    assert compute_matched_delta_table(runs, nested).iloc[0]["bound_note"] == "alt sınır"


def test_compute_matched_delta_table_raises_when_tail_dir_missing(tmp_path: Path) -> None:
    # A row flagged used_tail_scan must never fall back to the pre-tail work dir silently.
    runs = tmp_path / "runs"
    _write_nested_dir(runs, "nested_tstar__fam__base__provo", 0.010)
    _write_nested_dir(runs, "nested_tstar__fam__dpo__provo", 0.0095)
    nested = pd.DataFrame(
        [
            _nested_row("base", 0.008, 0.010, 1.5),
            _nested_row("dpo", 0.004, 0.0095, 3.0, used_tail_scan=True),
        ]
    )
    with pytest.raises(FileNotFoundError, match="nested_tstar_tail__fam__dpo__provo"):
        compute_matched_delta_table(runs, nested)


def test_build_h3_matrix_report_uses_matched_metric_and_notes_when_absent(
    tmp_path: Path,
) -> None:
    nested = pd.DataFrame(
        [
            _nested_row("base", 0.008, 0.010, 1.5),
            _nested_row("dpo", 0.004, 0.0095, 1.3, p_perm=0.01),
        ],
        columns=list(NESTED_TSTAR_COLUMNS),
    )
    teq = pd.DataFrame(columns=list(TEQ_EQUAL_PPL_COLUMNS))
    matched = pd.DataFrame(
        [
            {
                "family": "fam",
                "corpus": "provo",
                "stage": "dpo",
                "ppp_stage_t1": 0.004,
                "ppp_base_t1": 0.008,
                "tstar_stage": 1.3,
                "tstar_base": 1.5,
                "ppp_stage_tstar": 0.0095,
                "ppp_base_tstar": 0.010,
                "delta_matched": -0.0005,
                "ci_low": -0.0009,
                "ci_high": 0.0001,
                "p_perm": 0.123,
                "recovery_matched": 0.875,
                "boundary_hit_stage": "none",
                "boundary_hit_base": "none",
                "bound_note": "",
                "n_obs": 59,
                "n_clusters": 12,
                "n_dropped": 1,
            }
        ]
    )
    with_m = build_h3_matrix_report(nested, teq, tmp_path / "a.md", matched_df=matched).read_text()
    assert "Recovery_matched" in with_m and "0.875" in with_m and "H1+H3 tam geri kazanım" in with_m
    assert "Recovery |" not in with_m
    without = build_h3_matrix_report(nested, teq, tmp_path / "b.md").read_text()
    assert "matched sonucu yok" in without
