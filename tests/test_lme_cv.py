"""Unit tests for Wave 2 modeling frame prep, Wave 1 shields, GECO blocking, and CV splits."""

from __future__ import annotations

import json
import re
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.ipc as ipc
import pytest

from posttrain_rt.lme_cv import (
    ComparisonResult,
    FoldResult,
    ModelingConfig,
    aggregate_comparison,
    assign_geco_blocks,
    build_cv_splits,
    build_gate1_diagnostics,
    build_model_jobs,
    cluster_bootstrap_delta,
    cluster_permutation_pvalue,
    fit_panel_within_ols,
    prepare_modeling_frame,
    resolve_julia_bin,
    run_julia_batch,
    sanitize_error_text,
    standardize_fold_columns,
)


def _make_synthetic_corpus(
    corpus: str = "provo",
    modality: str = "eye_tracking",
    include_lex_on_texts: bool = True,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Build synthetic texts_df, inf_df, and rt_df covering Wave 1 audit edge cases."""
    words = [
        ("The", "the", 3, 7.5, False, 1, False, 1.0, 1.2),
        ("quick", "quick", 5, 5.2, False, 1, False, 2.0, 2.3),
        ("brown", "brown", 5, 4.8, False, 1, False, 3.0, 3.3),
        ("?", "", 0, 0.0, True, 0, False, np.nan, np.nan),  # zero_subtokens
        ("fox", "fox", 3, 4.5, False, 1, False, 4.0, 4.4),
        ("jumps", "jumps", 5, 4.1, False, 1, False, 5.0, 5.5),
        ("again...after", "again...after", 13, 0.0, True, 3, False, 15.0, 16.0),  # dirty neighbor
        ("over", "over", 4, 6.1, False, 1, False, 6.0, 6.6),
        ("the", "the", 3, 7.5, False, 1, False, 7.0, 7.7),
        ("lazy", "lazy", 4, 4.3, False, 1, False, 8.0, 8.8),
        ("dog", "dog", 3, 5.1, False, 1, True, 9.0, 9.9),  # window_boundary
        ("today", "today", 5, 5.9, False, 1, False, 10.0, 10.5),
    ]

    text_rows: list[dict[str, object]] = []
    inf_rows: list[dict[str, object]] = []
    for wid, (w, wc, wlen, lf, hna, nsub, wb, s10, s15) in enumerate(words):
        t_row: dict[str, object] = {
            "corpus": corpus,
            "text_id": "p1",
            "word_id": wid,
            "word": w,
            "word_clean": wc,
            "char_start": wid * 6,
            "char_end": wid * 6 + len(w),
            "core_start": wid * 6,
            "core_end": wid * 6 + len(w),
        }
        if include_lex_on_texts:
            t_row["word_len"] = wlen
            t_row["log_freq"] = lf
            t_row["has_non_alpha"] = hna
        text_rows.append(t_row)
        inf_rows.append(
            {
                "corpus": corpus,
                "text_id": "p1",
                "word_id": wid,
                "word": w,
                "n_subtokens": nsub,
                "punctuation_merged": False,
                "window_boundary": wb,
                "surprisal_t1_00": s10,
                "surprisal_t1_50": s15,
            }
        )

    # Extra word absent from rt_df to exercise deterministic fallback when texts lacks lex cols.
    extra_t: dict[str, object] = {
        "corpus": corpus,
        "text_id": "p1",
        "word_id": 12,
        "word": "silent",
        "word_clean": "silent",
        "char_start": 72,
        "char_end": 78,
        "core_start": 72,
        "core_end": 78,
    }
    if include_lex_on_texts:
        extra_t["word_len"] = 6
        extra_t["log_freq"] = 4.6
        extra_t["has_non_alpha"] = False
    text_rows.append(extra_t)
    inf_rows.append(
        {
            "corpus": corpus,
            "text_id": "p1",
            "word_id": 12,
            "word": "silent",
            "n_subtokens": 1,
            "punctuation_merged": False,
            "window_boundary": False,
            "surprisal_t1_00": 11.0,
            "surprisal_t1_50": 11.5,
        }
    )

    # Word 13 follows word 12 (absent from rt_df) so its prev1_* directly checks fallback features
    follow_t: dict[str, object] = {
        "corpus": corpus,
        "text_id": "p1",
        "word_id": 13,
        "word": "night",
        "word_clean": "night",
        "char_start": 79,
        "char_end": 84,
        "core_start": 79,
        "core_end": 84,
    }
    if include_lex_on_texts:
        follow_t["word_len"] = 5
        follow_t["log_freq"] = 5.4
        follow_t["has_non_alpha"] = False
    text_rows.append(follow_t)
    inf_rows.append(
        {
            "corpus": corpus,
            "text_id": "p1",
            "word_id": 13,
            "word": "night",
            "n_subtokens": 1,
            "punctuation_merged": False,
            "window_boundary": False,
            "surprisal_t1_00": 12.0,
            "surprisal_t1_50": 12.6,
        }
    )

    rt_rows: list[dict[str, object]] = []
    for subj in ("s1", "s2"):
        for wid, (w, wc, wlen, lf, hna, _nsub, _wb, _s10, _s15) in enumerate(words):
            is_skipped = bool(subj == "s1" and wid == 4 and modality == "eye_tracking")
            if is_skipped:
                fp = np.nan
            elif subj == "s2" and wid == 11 and modality == "eye_tracking":
                fp = 3500.0
            else:
                fp = 210.0 + 10.0 * wid
            if subj == "s1" and wid == 11:
                gp = 0.0
            elif subj == "s2" and wid == 11:
                gp = 4500.0
            else:
                gp = fp
            tot = 320.0 + 10.0 * wid if not is_skipped else np.nan
            if modality == "spr":
                fp = np.nan
                gp = np.nan
                tot = 300.0 + 10.0 * wid
                is_skipped = False
            rt_rows.append(
                {
                    "corpus": corpus,
                    "modality": modality,
                    "subject_id": subj,
                    "text_id": "p1",
                    "word_id": wid,
                    "word": w,
                    "word_clean": wc,
                    "RT": tot if modality == "spr" else fp,
                    "rt_first_pass": fp,
                    "rt_go_past": np.nan if is_skipped else gp,
                    "rt_total": tot,
                    "skipped": is_skipped,
                    "word_len": wlen,
                    "log_freq": lf,
                    "is_oov_freq": lf == 0.0,
                    "position_in_text": wid,
                    "position_in_line": -1 if corpus in {"meco_en", "natural_stories"} else wid % 6,
                    "is_line_initial": False,
                    "is_line_final": False,
                    "is_passage_initial_2": wid < 2,
                    "has_non_alpha": hna,
                    "has_attached_punct": False,
                }
            )
        rt_rows.append(
            {
                "corpus": corpus,
                "modality": modality,
                "subject_id": subj,
                "text_id": "p1",
                "word_id": 13,
                "word": "night",
                "word_clean": "night",
                "RT": 315.0 if modality == "spr" else 245.0,
                "rt_first_pass": np.nan if modality == "spr" else 245.0,
                "rt_go_past": np.nan if modality == "spr" else 245.0,
                "rt_total": 315.0,
                "skipped": False,
                "word_len": 5,
                "log_freq": 5.4,
                "is_oov_freq": False,
                "position_in_text": 13,
                "position_in_line": -1 if corpus in {"meco_en", "natural_stories"} else 1,
                "is_line_initial": False,
                "is_line_final": False,
                "is_passage_initial_2": False,
                "has_non_alpha": False,
                "has_attached_punct": False,
            }
        )

    return pd.DataFrame(text_rows), pd.DataFrame(inf_rows), pd.DataFrame(rt_rows)


def test_modeling_dataclasses_schema_and_defaults() -> None:
    cfg = ModelingConfig()
    assert cfg.rt_metric == "first_pass"
    assert cfg.target_type == "rt"
    assert cfg.exclude_prev_non_alpha is True
    assert cfg.exclude_window_boundary is False
    assert cfg.min_rt_ms == 50.0
    assert cfg.max_rt_ms_first_pass == 3000.0
    assert cfg.max_rt_ms_late == 10000.0
    assert cfg.geco_block_size == 500
    assert cfg.geco_min_tail_block == 100
    assert cfg.seed == 42

    fold = FoldResult(
        job_id="M1_f0",
        fold_id=0,
        model_code="M1",
        cv_type="group",
        converged=True,
        is_singular=False,
        n_train=100,
        n_test=20,
        mean_loglik=-1.2,
        sum_loglik=-24.0,
        sigma_resid=0.5,
        sigma_unseen=0.2,
        elapsed_sec=0.1,
        warning_msg="",
    )
    assert fold.converged is True

    comp = ComparisonResult(
        family="olmo2_7b",
        stage="base",
        corpus="provo",
        modality="eye_tracking",
        cv_type="group",
        variant="primary",
        contrast_name="M1-M0",
        n_obs=100,
        n_groups=10,
        n_folds=10,
        n_failed_folds=0,
        n_singular_folds=0,
        mean_ll_base_model=-2.0,
        mean_ll_alt_model=-1.9,
        mean_delta_ll=0.1,
        sum_delta_ll=10.0,
        boot_ci_low=0.05,
        boot_ci_high=0.15,
        p_perm=0.001,
    )
    assert comp.delta_vs_base is None


def test_assign_geco_blocks_merges_short_tail() -> None:
    df_1050 = pd.DataFrame(
        {
            "text_id": ["1"] * 1050,
            "word_id": np.arange(1050, dtype=np.int32),
        }
    )
    out_1050 = assign_geco_blocks(df_1050, block_size=500, min_tail=100)
    assert out_1050["block_idx"].nunique() == 2
    assert out_1050["group_id"].nunique() == 2
    assert set(out_1050["group_id"]) == {"1__b000", "1__b001"}
    b0 = out_1050[out_1050["block_idx"] == 0]
    b1 = out_1050[out_1050["block_idx"] == 1]
    assert len(b0) == 500 and int(b0["word_id"].min()) == 0 and int(b0["word_id"].max()) == 499
    assert len(b1) == 550 and int(b1["word_id"].min()) == 500 and int(b1["word_id"].max()) == 1049
    assert out_1050.loc[out_1050["word_id"].isin([0, 1, 500, 501]), "is_block_initial_2"].all()
    non_init_wids = [2, 499, 502, 1000, 1001]
    assert not out_1050.loc[out_1050["word_id"].isin(non_init_wids), "is_block_initial_2"].any()

    df_1150 = pd.DataFrame(
        {
            "text_id": ["2"] * 1150,
            "word_id": np.arange(1150, dtype=np.int32),
        }
    )
    out_1150 = assign_geco_blocks(df_1150, block_size=500, min_tail=100)
    assert out_1150["block_idx"].nunique() == 3
    assert set(out_1150["group_id"]) == {"2__b000", "2__b001", "2__b002"}
    assert (out_1150["block_idx"] == 2).sum() == 150
    init_wids = set(out_1150.loc[out_1150["is_block_initial_2"], "word_id"].tolist())
    assert init_wids == {0, 1, 500, 501, 1000, 1001}

    # Short single-block passage (< min_tail) keeps block 0 without error
    df_short = pd.DataFrame({"text_id": ["3"] * 40, "word_id": np.arange(40, dtype=np.int32)})
    out_short = assign_geco_blocks(df_short, block_size=500, min_tail=100)
    assert set(out_short["group_id"]) == {"3__b000"}
    assert set(out_short.loc[out_short["is_block_initial_2"], "word_id"].tolist()) == {0, 1}
    with pytest.raises(ValueError):
        assign_geco_blocks(df_short, block_size=0)


def test_prepare_modeling_frame_wave1_shields_and_spillover() -> None:
    # Use Wave 1 schema where texts_df omits word_len, log_freq, has_non_alpha
    texts_df, inf_df, rt_df = _make_synthetic_corpus(
        corpus="meco_en", modality="eye_tracking", include_lex_on_texts=False
    )

    cfg_default = ModelingConfig(rt_metric="first_pass", exclude_prev_non_alpha=True)
    frame = prepare_modeling_frame(rt_df, inf_df, texts_df, cfg_default, temp=1.00)

    # row_uid must be deterministic int64 0..N-1
    assert frame["row_uid"].dtype == np.int64
    assert np.array_equal(frame["row_uid"].to_numpy(), np.arange(len(frame), dtype=np.int64))

    # Word 4 ("fox") skips zero-subtoken word 3 ("?") -> prev1=word 2 (3.0), prev2=word 1 (2.0).
    w4_s2 = frame[(frame["subject_id"] == "s2") & (frame["word_id"] == 4)].iloc[0]
    assert int(w4_s2["prev1_word_id"]) == 2
    assert int(w4_s2["prev2_word_id"]) == 1
    assert np.isclose(w4_s2["prev1_surp"], 3.0)
    assert np.isclose(w4_s2["prev2_surp"], 2.0)
    assert np.isclose(w4_s2["surp_prev1"], 3.0)
    assert np.isclose(w4_s2["surp_prev2"], 2.0)

    # Word 5 ("jumps"): prev1=word 4 (skipped by s1, read by s2), prev2=word 2 (skips word 3).
    w5_s1 = frame[(frame["subject_id"] == "s1") & (frame["word_id"] == 5)].iloc[0]
    w5_s2 = frame[(frame["subject_id"] == "s2") & (frame["word_id"] == 5)].iloc[0]
    assert bool(w5_s1["prev1_skipped"]) is True
    assert bool(w5_s2["prev1_skipped"]) is False
    assert np.isclose(w5_s1["prev1_surp"], 4.0)
    assert np.isclose(w5_s1["prev2_surp"], 3.0)

    # exclude_prev_non_alpha=True drops words 7 and 8 (2 words following word 6 has_non_alpha=True)
    assert not frame["word_id"].isin([7, 8]).any()
    assert frame["word_id"].isin([9]).any()

    # exclude_prev_non_alpha=False retains words 7 and 8
    cfg_keep_dirty = ModelingConfig(rt_metric="first_pass", exclude_prev_non_alpha=False)
    frame_keep_dirty = prepare_modeling_frame(rt_df, inf_df, texts_df, cfg_keep_dirty, temp=1.00)
    assert set(frame_keep_dirty["word_id"].tolist()) >= {7, 8}

    # passage_mean_surp excludes n_subtokens==0 (word 3) and has_non_alpha==True (word 6, surp=15.0)
    valid_surps = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 11.0, 12.0]
    expected_pmean = float(np.mean(valid_surps))
    assert np.allclose(frame["passage_mean_surp"].to_numpy(), expected_pmean)

    # Word 13 verifies deterministic fallback features for word 12 ("silent", absent from rt_df)
    w13 = frame[(frame["subject_id"] == "s1") & (frame["word_id"] == 13)].iloc[0]
    assert int(w13["prev1_word_id"]) == 12
    assert float(w13["prev1_len"]) == 6.0
    assert float(w13["prev1_freq"]) > 0.0
    assert bool(w13["prev1_has_non_alpha"]) is False

    # first_pass drops s2 on word 11 (>3000 ms) and keeps s1 (320 ms, even with go_past=0.0).
    w11_fp = frame[frame["word_id"] == 11]
    assert set(w11_fp["subject_id"].tolist()) == {"s1"}

    # go_past masks <= 0.0 to NaN (excluded even at min_rt_ms=0.0) and allows up to 10000 ms.
    cfg_gp = ModelingConfig(rt_metric="go_past", min_rt_ms=0.0)
    frame_gp = prepare_modeling_frame(rt_df, inf_df, texts_df, cfg_gp, temp=1.00)
    w11_gp = frame_gp[frame_gp["word_id"] == 11]
    assert set(w11_gp["subject_id"].tolist()) == {"s2"}
    assert np.isclose(float(w11_gp.iloc[0]["y"]), 4500.0)

    # target_type="skipped" keeps skipped=True rows as y == 1 and skipped=False as y == 0
    cfg_skip = ModelingConfig(target_type="skipped")
    frame_skip = prepare_modeling_frame(rt_df, inf_df, texts_df, cfg_skip, temp=1.00)
    w4_skip = frame_skip[frame_skip["word_id"] == 4].set_index("subject_id")
    assert w4_skip.loc["s1", "y"] == 1
    assert w4_skip.loc["s2", "y"] == 0
    assert not frame_skip["word_id"].isin([7, 8]).any()

    # exclude_window_boundary drops word 10
    cfg_wb = ModelingConfig(exclude_window_boundary=True)
    frame_wb = prepare_modeling_frame(rt_df, inf_df, texts_df, cfg_wb, temp=1.00)
    assert not (frame_wb["word_id"] == 10).any()

    # temp=1.50 reads surprisal_t1_50 and log_transform applies np.log
    cfg_log = ModelingConfig(log_transform=True)
    frame_log = prepare_modeling_frame(rt_df, inf_df, texts_df, cfg_log, temp=1.50)
    w5_log = frame_log[(frame_log["subject_id"] == "s1") & (frame_log["word_id"] == 5)].iloc[0]
    assert np.isclose(w5_log["surp"], 5.5)
    assert np.isclose(w5_log["prev1_surp"], 4.4)
    assert np.isclose(w5_log["y"], np.log(260.0))

    # SPR (natural_stories) forces prev1_skipped == False and uses RT/rt_total under first_pass.
    texts_spr, inf_spr, rt_spr = _make_synthetic_corpus(
        corpus="natural_stories", modality="spr", include_lex_on_texts=True
    )
    frame_spr = prepare_modeling_frame(rt_spr, inf_spr, texts_spr, ModelingConfig(), temp=1.00)
    assert not frame_spr["prev1_skipped"].any()
    assert len(frame_spr) > 0


def test_prepare_modeling_frame_geco_block_passage_mean_surp() -> None:
    # Verify GECO computes passage_mean_surp per 500-word block (no cross-block CV leakage)
    n_words = 1050
    texts_df = pd.DataFrame(
        {
            "corpus": ["geco"] * n_words,
            "text_id": ["1"] * n_words,
            "word_id": np.arange(n_words, dtype=np.int32),
            "word": ["word"] * n_words,
            "word_clean": ["word"] * n_words,
            "word_len": np.full(n_words, 4, dtype=np.int16),
            "log_freq": np.full(n_words, 5.0, dtype=np.float32),
            "has_non_alpha": np.zeros(n_words, dtype=bool),
        }
    )
    surps = np.where(np.arange(n_words) < 500, 2.0, 8.0)
    inf_df = pd.DataFrame(
        {
            "corpus": ["geco"] * n_words,
            "text_id": ["1"] * n_words,
            "word_id": np.arange(n_words, dtype=np.int32),
            "word": ["word"] * n_words,
            "n_subtokens": np.ones(n_words, dtype=np.int16),
            "punctuation_merged": np.zeros(n_words, dtype=bool),
            "window_boundary": np.zeros(n_words, dtype=bool),
            "surprisal_t1_00": surps,
        }
    )
    rt_df = pd.DataFrame(
        {
            "corpus": ["geco"] * n_words,
            "modality": ["eye_tracking"] * n_words,
            "subject_id": ["pp1"] * n_words,
            "text_id": ["1"] * n_words,
            "word_id": np.arange(n_words, dtype=np.int32),
            "word": ["word"] * n_words,
            "word_clean": ["word"] * n_words,
            "RT": np.full(n_words, 250.0, dtype=np.float32),
            "rt_first_pass": np.full(n_words, 250.0, dtype=np.float32),
            "rt_go_past": np.full(n_words, 250.0, dtype=np.float32),
            "rt_total": np.full(n_words, 250.0, dtype=np.float32),
            "skipped": np.zeros(n_words, dtype=bool),
            "word_len": np.full(n_words, 4, dtype=np.int16),
            "log_freq": np.full(n_words, 5.0, dtype=np.float32),
            "position_in_text": np.arange(n_words, dtype=np.int32),
            "position_in_line": np.zeros(n_words, dtype=np.int16),
            "is_line_initial": np.zeros(n_words, dtype=bool),
            "is_line_final": np.zeros(n_words, dtype=bool),
            "is_passage_initial_2": np.arange(n_words) < 2,
            "has_non_alpha": np.zeros(n_words, dtype=bool),
        }
    )
    frame = prepare_modeling_frame(rt_df, inf_df, texts_df, ModelingConfig(), temp=1.00)
    assert set(frame["group_id"]) == {"1__b000", "1__b001"}
    assert not frame["word_id"].isin([0, 1, 500, 501]).any()
    assert np.allclose(frame.loc[frame["group_id"] == "1__b000", "passage_mean_surp"], 2.0)
    assert np.allclose(frame.loc[frame["group_id"] == "1__b001", "passage_mean_surp"], 8.0)


def test_build_cv_splits_and_leak_free_standardization() -> None:
    rows: list[dict[str, object]] = []
    for g in ("g0", "g1", "g2", "g3"):
        for s in ("s0", "s1", "s2", "s3", "s4"):
            for _k in range(3):
                rows.append(
                    {
                        "group_id": g,
                        "subject_id": s,
                        "surp": 1.0 + len(rows) * 0.1,
                        "const_col": 7.5,
                    }
                )
    frame_df = pd.DataFrame(rows)

    # LOTO behavior when n_groups <= n_splits
    group_splits = build_cv_splits(frame_df, cv_type="group", n_splits=10, seed=42)
    assert len(group_splits) == 4
    seen_test_groups: list[str] = []
    for train_idx, test_idx, label in group_splits:
        assert isinstance(label, str) and len(label) > 0
        tr_g = set(frame_df.iloc[train_idx]["group_id"])
        te_g = set(frame_df.iloc[test_idx]["group_id"])
        assert tr_g.isdisjoint(te_g)
        assert len(te_g) == 1
        seen_test_groups.extend(te_g)
        assert len(train_idx) + len(test_idx) == len(frame_df)
    assert set(seen_test_groups) == {"g0", "g1", "g2", "g3"}

    # Subject CV disjointness and fold count
    subj_splits = build_cv_splits(frame_df, cv_type="subject", n_splits=3, seed=42)
    assert len(subj_splits) == 3
    for train_idx, test_idx, _ in subj_splits:
        tr_s = set(frame_df.iloc[train_idx]["subject_id"])
        te_s = set(frame_df.iloc[test_idx]["subject_id"])
        assert tr_s.isdisjoint(te_s)

    # Deterministic repeatability
    assert all(
        np.array_equal(a[0], b[0]) and np.array_equal(a[1], b[1])
        for a, b in zip(
            group_splits,
            build_cv_splits(frame_df, cv_type="group", n_splits=10, seed=42),
            strict=True,
        )
    )

    # Leak-free standardization and std==0 fallback to 1.0
    train_idx, test_idx, _ = group_splits[0]
    tr_clean, te_clean = standardize_fold_columns(
        frame_df, train_idx, test_idx, cols=("surp", "const_col")
    )
    assert np.allclose(tr_clean["const_col"].to_numpy(), 0.0)
    assert np.allclose(te_clean["const_col"].to_numpy(), 0.0)
    assert not tr_clean["const_col"].isna().any()
    assert not te_clean["const_col"].isna().any()

    # Perturbing test rows must not alter train standardized values
    perturbed = frame_df.copy()
    perturbed.loc[test_idx, "surp"] = 1_000_000.0
    perturbed.loc[test_idx, "const_col"] = -999.0
    tr_pert, te_pert = standardize_fold_columns(
        perturbed, train_idx, test_idx, cols=("surp", "const_col")
    )
    assert np.allclose(tr_pert["surp"].to_numpy(), tr_clean["surp"].to_numpy())
    assert np.allclose(tr_pert["const_col"].to_numpy(), 0.0)
    # Test column uses train mean (7.5) and fallback std (1.0)
    assert np.allclose(te_pert["const_col"].to_numpy(), -999.0 - 7.5)
    # Input frame_df must remain unmodified
    assert np.allclose(frame_df["const_col"].to_numpy(), 7.5)


def _make_crossed_panel_frame(seed: int = 123) -> pd.DataFrame:
    """Create a synthetic crossed subject x group dataset with positive surprisal effect."""
    rng = np.random.default_rng(seed)
    n_subjects = 18
    n_groups = 12
    n_words = 8
    subj_effects = rng.normal(0.0, 28.0, size=n_subjects)
    group_effects = rng.normal(0.0, 18.0, size=n_groups)

    rows: list[dict[str, object]] = []
    row_uid = 0
    for s_idx in range(n_subjects):
        for g_idx in range(n_groups):
            for _w_idx in range(n_words):
                word_len = float(rng.normal(5.0, 1.5))
                log_freq = float(rng.normal(4.5, 1.2))
                surp = float(rng.normal(4.0, 1.4))
                noise = float(rng.normal(0.0, 20.0))
                y = (
                    240.0
                    + 8.0 * word_len
                    - 6.0 * log_freq
                    + 14.0 * surp
                    + subj_effects[s_idx]
                    + group_effects[g_idx]
                    + noise
                )
                rows.append(
                    {
                        "row_uid": row_uid,
                        "subject_id": f"s{s_idx:02d}",
                        "group_id": f"g{g_idx:02d}",
                        "word_len": word_len,
                        "log_freq": log_freq,
                        "surp": surp,
                        "const_col": 3.5,
                        "y": y,
                    }
                )
                row_uid += 1
    return pd.DataFrame(rows)


def test_fit_panel_within_ols_recovers_surprisal_signal() -> None:
    frame_df = _make_crossed_panel_frame(seed=123)
    group_splits = build_cv_splits(frame_df, cv_type="group", n_splits=6, seed=42)

    m0_sum_ll = 0.0
    m1_sum_ll = 0.0
    expected_keys = {
        "mean_loglik",
        "sum_loglik",
        "sigma_resid",
        "sigma_unseen",
        "n_train",
        "n_test",
    }

    for train_idx, test_idx, _ in group_splits:
        ll_m0, stats_m0 = fit_panel_within_ols(
            frame_df, train_idx, test_idx, ["word_len", "log_freq"], cv_type="group"
        )
        ll_m1, stats_m1 = fit_panel_within_ols(
            frame_df, train_idx, test_idx, ["word_len", "log_freq", "surp"], cv_type="group"
        )
        assert set(stats_m0.keys()) == expected_keys
        assert set(stats_m1.keys()) == expected_keys
        assert ll_m0.shape == (len(test_idx),)
        assert ll_m1.shape == (len(test_idx),)
        assert np.all(np.isfinite(ll_m0))
        assert np.all(np.isfinite(ll_m1))
        assert np.isclose(stats_m1["sum_loglik"], float(np.sum(ll_m1)))
        assert np.isclose(stats_m1["mean_loglik"], float(np.mean(ll_m1)))
        assert stats_m1["sigma_resid"] > 0.0
        assert stats_m1["sigma_unseen"] >= 0.0
        assert stats_m1["n_train"] == len(train_idx)
        assert stats_m1["n_test"] == len(test_idx)
        m0_sum_ll += stats_m0["sum_loglik"]
        m1_sum_ll += stats_m1["sum_loglik"]

    assert m1_sum_ll > m0_sum_ll

    # Intercept-only (formula_cols == []) and subject CV work cleanly without NaNs
    train_idx, test_idx, _ = group_splits[0]
    ll_null, stats_null = fit_panel_within_ols(
        frame_df, train_idx, test_idx, [], cv_type="group"
    )
    assert set(stats_null.keys()) == expected_keys
    assert np.all(np.isfinite(ll_null))

    subj_splits = build_cv_splits(frame_df, cv_type="subject", n_splits=6, seed=42)
    s_tr, s_te, _ = subj_splits[0]
    ll_s0, stats_s0 = fit_panel_within_ols(
        frame_df, s_tr, s_te, ["word_len", "log_freq"], cv_type="subject"
    )
    ll_s1, stats_s1 = fit_panel_within_ols(
        frame_df, s_tr, s_te, ["word_len", "log_freq", "surp"], cv_type="subject"
    )
    assert np.all(np.isfinite(ll_s0)) and np.all(np.isfinite(ll_s1))
    assert stats_s1["sum_loglik"] > stats_s0["sum_loglik"]

    # Constant predictor (std == 0) produces no NaNs and matches model without constant column
    ll_base, stats_base = fit_panel_within_ols(
        frame_df, train_idx, test_idx, ["word_len", "log_freq", "surp"], cv_type="group"
    )
    ll_const, stats_const = fit_panel_within_ols(
        frame_df,
        train_idx,
        test_idx,
        ["word_len", "log_freq", "surp", "const_col"],
        cv_type="group",
    )
    assert np.all(np.isfinite(ll_const))
    assert np.allclose(ll_const, ll_base)
    assert np.isclose(stats_const["sigma_resid"], stats_base["sigma_resid"])
    assert np.isclose(stats_const["sigma_unseen"], stats_base["sigma_unseen"])

    # Test-perturbation invariance: perturbing test_idx must not leak into train or test_idx[0]
    perturbed = frame_df.copy()
    pert_slice = test_idx[1:]
    perturbed.loc[pert_slice, "surp"] = 9999.0
    perturbed.loc[pert_slice, "const_col"] = -777.0
    perturbed.loc[pert_slice, "y"] = 50_000.0
    ll_pert, stats_pert = fit_panel_within_ols(
        perturbed,
        train_idx,
        test_idx,
        ["word_len", "log_freq", "surp", "const_col"],
        cv_type="group",
    )
    assert np.isclose(stats_pert["sigma_resid"], stats_const["sigma_resid"])
    assert np.isclose(stats_pert["sigma_unseen"], stats_const["sigma_unseen"])
    assert np.isclose(ll_pert[0], ll_const[0])


def test_cluster_bootstrap_and_permutation() -> None:
    # Unequal cluster sizes with strong positive cluster-level signal (12 clusters)
    diffs_pos: list[float] = []
    clusters_pos: list[str] = []
    for k in range(12):
        size = 5 + (k % 4) * 3
        val = 0.08 + 0.01 * (k % 3)
        diffs_pos.extend([val] * size)
        clusters_pos.extend([f"g{k:02d}"] * size)
    arr_pos = np.asarray(diffs_pos, dtype=np.float64)
    cl_pos = np.asarray(clusters_pos)

    boot1 = cluster_bootstrap_delta(arr_pos, cl_pos, n_boot=2000, seed=42)
    boot2 = cluster_bootstrap_delta(arr_pos, cl_pos, n_boot=2000, seed=42)
    assert boot1 == boot2
    assert boot1["boot_ci_low"] < boot1["mean"] < boot1["boot_ci_high"]
    assert np.isclose(boot1["mean"], float(np.mean(arr_pos)))

    # Cluster-size weighting: size 1 (val=0) and size 9 (val=10) -> weighted mean 9.0
    arr_w = np.asarray([0.0] + [10.0] * 9, dtype=np.float64)
    cl_w = np.asarray(["small"] + ["large"] * 9)
    boot_w = cluster_bootstrap_delta(arr_w, cl_w, n_boot=2000, seed=42)
    assert np.isclose(boot_w["mean"], 9.0)
    assert boot_w["mean"] > 5.0

    p_pos = cluster_permutation_pvalue(arr_pos, cl_pos, n_perm=5000, seed=42)
    p_pos_repeat = cluster_permutation_pvalue(arr_pos, cl_pos, n_perm=5000, seed=42)
    assert p_pos == p_pos_repeat
    assert 0.0 < p_pos < 0.01

    # Symmetric zero-mean clusters -> non-significant p_perm > 0.2
    diffs_sym = np.concatenate([np.full(10, 0.25), np.full(10, -0.25)] * 5)
    cl_sym = np.repeat([f"c{i}" for i in range(10)], 10)
    p_sym = cluster_permutation_pvalue(diffs_sym, cl_sym, n_perm=5000, seed=42)
    assert p_sym > 0.2

    # Single-cluster boundary case: CI collapses to observed mean, p_perm == 1.0
    arr_single = np.array([0.1, 0.2, 0.3], dtype=np.float64)
    cl_single = np.array(["only", "only", "only"])
    boot_single = cluster_bootstrap_delta(arr_single, cl_single, n_boot=200, seed=42)
    assert np.isclose(boot_single["boot_ci_low"], 0.2)
    assert np.isclose(boot_single["mean"], 0.2)
    assert np.isclose(boot_single["boot_ci_high"], 0.2)
    assert cluster_permutation_pvalue(arr_single, cl_single, n_perm=200, seed=42) == 1.0


def test_sanitize_error_text_strips_home_paths() -> None:
    repo_root = Path("/home/alice/code/posttrain-reading-times")
    raw = (
        "Error in /home/alice/code/posttrain-reading-times/src/posttrain_rt/julia/fit_lme.jl "
        "using --project=/home/alice/code/posttrain-reading-times; "
        "see /home/alice/code/other_repo/err.log, "
        "/Users/charlie/Documents/trace.txt, "
        "and C:\\Users\\bob\\AppData\\Local\\julia_err.txt"
    )
    cleaned = sanitize_error_text(raw, project_root=repo_root)
    assert "src/posttrain_rt/julia/fit_lme.jl" in cleaned
    assert "<project_root>" in cleaned
    assert "<path>" in cleaned
    assert "/home/" not in cleaned
    assert "/Users/" not in cleaned
    assert "C:\\Users\\" not in cleaned
    assert "alice" not in cleaned
    assert "bob" not in cleaned
    assert "charlie" not in cleaned
    assert "other_repo" not in cleaned

    # Default project_root (None) resolves repo root and yields clean relative path
    default_cleaned = sanitize_error_text(f"Trace at {Path(__file__).resolve()}", project_root=None)
    assert default_cleaned == "Trace at tests/test_lme_cv.py"
    assert "/home/" not in default_cleaned
    assert sanitize_error_text("") == ""


def test_run_julia_batch_resume_and_partial_failure(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    frame_df = _make_crossed_panel_frame(seed=7)
    splits = build_cv_splits(frame_df, cv_type="group", n_splits=4, seed=42)
    specs = [
        {"model_code": "M0", "fixed_cols": ["word_len", "log_freq"]},
        {"model_code": "M1", "fixed_cols": ["word_len", "log_freq", "surp"]},
        {
            "model_code": "M1_quad",
            "fixed_cols": ["word_len", "log_freq", "surp"],
            "quad_cols": ["surp"],
        },
    ]
    fold_df, jobs = build_model_jobs(frame_df, splits, specs, cv_type="group")
    assert "fold_id" in fold_df.columns
    assert len(jobs) == 3 * 4
    expected_keys = {
        "job_id",
        "model_code",
        "fixed_cols",
        "quad_cols",
        "random_spec",
        "family",
        "cv_type",
        "fold_col",
        "test_fold",
        "standardize_cols",
    }
    assert all(expected_keys.issubset(job.keys()) for job in jobs)

    calls: list[list[str]] = []

    def _fake_subprocess_run(
        cmd: list[str],
        *,
        capture_output: bool = True,
        text: bool = True,
        check: bool = False,
    ) -> subprocess.CompletedProcess[str]:
        del capture_output, text, check
        calls.append(list(cmd))
        data_path = Path(cmd[cmd.index("--data") + 1])
        jobs_path = Path(cmd[cmd.index("--jobs") + 1])
        out_dir = Path(cmd[cmd.index("--out-dir") + 1])

        with ipc.open_file(data_path) as reader:
            arrow_df = reader.read_all().to_pandas()
        loaded_jobs = json.loads(jobs_path.read_text(encoding="utf-8"))

        job_results: list[dict[str, object]] = []
        obs_chunks: list[pd.DataFrame] = []
        for job in loaded_jobs:
            job_id = str(job["job_id"])
            model_code = str(job["model_code"])
            test_fold = int(job["test_fold"])
            te_rows = arrow_df[arrow_df["fold_id"] == test_fold]
            tr_rows = arrow_df[arrow_df["fold_id"] != test_fold]

            if job_id == "M1_f0":
                job_results.append(
                    {
                        "job_id": job_id,
                        "converged": False,
                        "is_singular": False,
                        "n_train": int(len(tr_rows)),
                        "n_test": int(len(te_rows)),
                        "mean_loglik": None,
                        "sum_loglik": None,
                        "sigma_resid": None,
                        "sigma_unseen": None,
                        "variance_components": {},
                        "fixed_effects": {},
                        "elapsed_sec": 0.02,
                        "error_msg": "/home/user/err: singular step at /Users/alice/bad.jl",
                    }
                )
                continue

            is_sing = job_id == "M1_f1"
            base_ll = -4.2 if model_code == "M0" else (-4.0 if model_code == "M1" else -3.95)
            ll_vals = np.full(len(te_rows), base_ll, dtype=np.float64) + 0.01 * (
                te_rows["row_uid"].to_numpy(dtype=np.float64) % 5
            )
            obs_chunks.append(
                pd.DataFrame(
                    {
                        "row_uid": te_rows["row_uid"].to_numpy(dtype=np.int64),
                        "job_id": [job_id] * len(te_rows),
                        "loglik": ll_vals,
                    }
                )
            )
            job_results.append(
                {
                    "job_id": job_id,
                    "converged": True,
                    "is_singular": is_sing,
                    "n_train": int(len(tr_rows)),
                    "n_test": int(len(te_rows)),
                    "mean_loglik": float(np.mean(ll_vals)),
                    "sum_loglik": float(np.sum(ll_vals)),
                    "sigma_resid": 20.0,
                    "sigma_unseen": 15.0,
                    "variance_components": {"resid": 20.0, "group_id": 15.0},
                    "fixed_effects": {"(Intercept)": 240.0},
                    "elapsed_sec": 0.05,
                    "error_msg": "",
                }
            )

        (out_dir / "job_results.json").write_text(
            json.dumps(job_results, indent=2), encoding="utf-8"
        )
        obs_df = pd.concat(obs_chunks, ignore_index=True)
        obs_table = pa.Table.from_pandas(obs_df, preserve_index=False)
        with ipc.new_file(out_dir / "obs_loglik.arrow", obs_table.schema) as writer:
            writer.write_table(obs_table)
        return subprocess.CompletedProcess(cmd, 0, stdout="OK", stderr="")

    monkeypatch.setattr("posttrain_rt.lme_cv.subprocess.run", _fake_subprocess_run)
    monkeypatch.setattr(
        "posttrain_rt.lme_cv.shutil.which",
        lambda name: "/usr/bin/julia" if name == "julia" else None,
    )

    work_dir = tmp_path / "runs" / "primary__provo__olmo2_7b__base__primary"
    results_df, obs_ll_df = run_julia_batch(fold_df, jobs, work_dir, julia_bin="julia")
    assert len(calls) == 1
    assert "--project=" in " ".join(calls[0])
    assert "julia_env" in " ".join(calls[0])

    manifest_path = work_dir / "run.manifest.json"
    assert manifest_path.is_file()
    manifest_text = manifest_path.read_text(encoding="utf-8")
    assert "/home/" not in manifest_text
    assert "/Users/" not in manifest_text
    disk_results_text = (work_dir / "job_results.json").read_text(encoding="utf-8")
    assert "/home/" not in disk_results_text
    assert "/Users/" not in disk_results_text

    failed_row = results_df[results_df["job_id"] == "M1_f0"].iloc[0]
    assert bool(failed_row["converged"]) is False
    assert "/home/" not in str(failed_row["error_msg"])
    assert "/Users/" not in str(failed_row["error_msg"])
    assert "<path>" in str(failed_row["error_msg"])

    # Valid manifest SHA-256 cache skips re-running subprocess
    results_cached, obs_cached = run_julia_batch(fold_df, jobs, work_dir, julia_bin="julia")
    assert len(calls) == 1
    assert len(results_cached) == len(results_df)
    assert len(obs_cached) == len(obs_ll_df)

    # Corrupt manifest triggers re-run
    manifest_data = json.loads(manifest_text)
    manifest_data["sha256"] = "0" * 64
    manifest_path.write_text(json.dumps(manifest_data), encoding="utf-8")
    run_julia_batch(fold_df, jobs, work_dir, julia_bin="julia")
    assert len(calls) == 2

    # Missing julia binary fails fast on fresh work_dir
    with pytest.raises(FileNotFoundError):
        run_julia_batch(
            fold_df,
            jobs,
            tmp_path / "fresh_missing_bin",
            julia_bin="missing_julia_xyz",
        )

    # aggregate_comparison excludes only failed fold 0, counts n_failed_folds=1, n_singular_folds=1,
    # and does not conflate prefix "M1" with "M1_quad"
    comp, diffs = aggregate_comparison(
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
    expected_valid_obs = int((fold_df["fold_id"] != 0).sum())
    assert comp.n_folds == 4
    assert comp.n_failed_folds == 1
    assert comp.n_singular_folds == 1
    assert comp.n_obs == expected_valid_obs
    assert np.all(np.isfinite(diffs))
    assert len(diffs) == expected_valid_obs
    assert np.isclose(comp.mean_delta_ll, 0.2)
    assert comp.boot_ci_low <= comp.mean_delta_ll <= comp.boot_ci_high
    assert 0.0 < comp.p_perm < 0.05

    # Stage comparison against base_stage_diffs (aligned with full frame_df)
    full_base_diffs = np.full(len(fold_df), 0.1, dtype=np.float64)
    comp_vs_base, _ = aggregate_comparison(
        family="olmo2_7b",
        stage="sft",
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
        base_stage_diffs=full_base_diffs,
    )
    assert comp_vs_base.delta_vs_base is not None
    assert np.isclose(comp_vs_base.delta_vs_base, 0.1)
    assert comp_vs_base.p_perm_vs_base is not None


def test_build_gate1_diagnostics_sections(tmp_path: Path) -> None:
    primary_rows = [
        ComparisonResult(
            family="olmo2_7b",
            stage="base",
            corpus="provo",
            modality="eye_tracking",
            cv_type="group",
            variant="primary",
            contrast_name="M1-M0",
            n_obs=1000,
            n_groups=10,
            n_folds=10,
            n_failed_folds=0,
            n_singular_folds=0,
            mean_ll_base_model=-4.50,
            mean_ll_alt_model=-4.40,
            mean_delta_ll=0.10,
            sum_delta_ll=100.0,
            boot_ci_low=0.07,
            boot_ci_high=0.13,
            p_perm=0.0002,
        ),
        ComparisonResult(
            family="olmo2_7b",
            stage="rlvr",
            corpus="provo",
            modality="eye_tracking",
            cv_type="group",
            variant="primary",
            contrast_name="M1-M0",
            n_obs=1000,
            n_groups=10,
            n_folds=10,
            n_failed_folds=0,
            n_singular_folds=0,
            mean_ll_base_model=-4.50,
            mean_ll_alt_model=-4.44,
            mean_delta_ll=0.06,
            sum_delta_ll=60.0,
            boot_ci_low=0.04,
            boot_ci_high=0.08,
            p_perm=0.001,
            delta_vs_base=-0.04,
            delta_vs_base_ci_low=-0.06,
            delta_vs_base_ci_high=-0.02,
            p_perm_vs_base=0.004,
        ),
    ]
    sensitivity_rows = [
        ComparisonResult(
            family="olmo2_7b",
            stage="base",
            corpus="provo",
            modality="eye_tracking",
            cv_type="group",
            variant="random_slopes",
            contrast_name="M1_rs-M0",
            n_obs=1000,
            n_groups=10,
            n_folds=10,
            n_failed_folds=0,
            n_singular_folds=3,
            mean_ll_base_model=-4.50,
            mean_ll_alt_model=-4.39,
            mean_delta_ll=0.11,
            sum_delta_ll=110.0,
            boot_ci_low=0.08,
            boot_ci_high=0.14,
            p_perm=0.0002,
        ),
        ComparisonResult(
            family="olmo2_7b",
            stage="base",
            corpus="provo",
            modality="eye_tracking",
            cv_type="subject",
            variant="subject_cv",
            contrast_name="M1-M0",
            n_obs=1000,
            n_groups=8,
            n_folds=8,
            n_failed_folds=0,
            n_singular_folds=0,
            mean_ll_base_model=-4.52,
            mean_ll_alt_model=-4.43,
            mean_delta_ll=0.09,
            sum_delta_ll=90.0,
            boot_ci_low=0.06,
            boot_ci_high=0.12,
            p_perm=0.0005,
        ),
        ComparisonResult(
            family="olmo2_7b",
            stage="rlvr",
            corpus="provo",
            modality="eye_tracking",
            cv_type="group",
            variant="minimal_chat",
            contrast_name="raw_vs_minimal_chat",
            n_obs=1000,
            n_groups=10,
            n_folds=10,
            n_failed_folds=0,
            n_singular_folds=0,
            mean_ll_base_model=-4.44,
            mean_ll_alt_model=-4.45,
            mean_delta_ll=-0.01,
            sum_delta_ll=-10.0,
            boot_ci_low=-0.02,
            boot_ci_high=0.00,
            p_perm=0.12,
        ),
    ]
    primary_df = pd.DataFrame(primary_rows)
    sensitivity_df = pd.DataFrame(sensitivity_rows)

    out_path = tmp_path / "gate1_diagnostics.md"
    returned = build_gate1_diagnostics(primary_df, sensitivity_df, out_path)
    assert returned == out_path
    assert out_path.is_file()
    text = out_path.read_text(encoding="utf-8")
    for kw in ("Birincil", "Yakınsama", "CV", "raw", "minimal_chat", "Kapı 1"):
        assert kw in text
    assert "/home/" not in text
    assert "/Users/" not in text

    # Also handles sensitivity_df=None cleanly
    out_path_none = tmp_path / "gate1_diagnostics_none.md"
    build_gate1_diagnostics(primary_df, None, out_path_none)
    text_none = out_path_none.read_text(encoding="utf-8")
    for kw in ("Birincil", "Yakınsama", "CV", "raw", "minimal_chat", "Kapı 1"):
        assert kw in text_none
    assert "/home/" not in text_none


def test_resolve_julia_bin_juliaup_fallback_and_subject_cv_specs(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake_home = tmp_path / "fake_home"
    juliaup_bin = fake_home / ".juliaup" / "bin" / "julia"
    juliaup_bin.parent.mkdir(parents=True, exist_ok=True)
    juliaup_bin.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
    juliaup_bin.chmod(0o755)

    monkeypatch.setattr("posttrain_rt.lme_cv.shutil.which", lambda _name: None)
    monkeypatch.setattr("posttrain_rt.lme_cv.Path.home", lambda: fake_home)
    assert resolve_julia_bin("julia") == str(juliaup_bin)

    # Without executable bit / missing file -> FileNotFoundError
    juliaup_bin.unlink()
    with pytest.raises(FileNotFoundError, match="Install Julia"):
        resolve_julia_bin("julia")

    frame_df = _make_crossed_panel_frame(seed=11)
    frame_df["prev1_skipped"] = np.arange(len(frame_df)) % 3 == 0
    splits = build_cv_splits(frame_df, cv_type="subject", n_splits=3, seed=42)
    _, subj_jobs = build_model_jobs(
        frame_df,
        splits,
        [
            {
                "model_code": "M1_rs",
                "fixed_cols": ["word_len", "log_freq", "prev1_skipped", "surp"],
            }
        ],
        cv_type="subject",
    )
    assert len(subj_jobs) == 3
    assert subj_jobs[0]["random_spec"] == "(1 | subject_id) + (1 | group_id)"
    assert subj_jobs[0]["standardize_cols"] == ["word_len", "log_freq", "surp"]
    assert "prev1_skipped" in subj_jobs[0]["fixed_cols"]  # type: ignore[operator]


def test_select_jobs_by_prefix_does_not_misattribute_suffix_models() -> None:
    frame_df = _make_crossed_panel_frame(seed=17)
    splits = build_cv_splits(frame_df, cv_type="group", n_splits=3, seed=42)
    fold_df, _ = build_model_jobs(
        frame_df,
        splits,
        [{"model_code": "M0", "fixed_cols": ["word_len", "log_freq"]}],
        cv_type="group",
    )

    # Batch has M0, M1_quad, and M1_rs, but NO M1 jobs
    rows: list[dict[str, object]] = []
    obs_chunks: list[pd.DataFrame] = []
    for fold_id in range(3):
        te_uids = fold_df.loc[fold_df["fold_id"] == fold_id, "row_uid"].to_numpy(dtype=np.int64)
        for prefix, mcode in (("M0", "M0"), ("M1_quad", "M1_quad"), ("M1_rs", "M1_rs")):
            jid = f"{prefix}_f{fold_id}"
            rows.append(
                {
                    "job_id": jid,
                    "fold_id": fold_id,
                    "model_code": mcode,
                    "cv_type": "group",
                    "converged": True,
                    "is_singular": False,
                    "n_train": len(fold_df) - len(te_uids),
                    "n_test": len(te_uids),
                    "mean_loglik": -4.0,
                    "sum_loglik": -4.0 * len(te_uids),
                    "sigma_resid": 15.0,
                    "sigma_unseen": 10.0,
                    "error_msg": "",
                }
            )
            obs_chunks.append(
                pd.DataFrame(
                    {
                        "row_uid": te_uids,
                        "job_id": [jid] * len(te_uids),
                        "loglik": np.full(len(te_uids), -4.0, dtype=np.float64),
                    }
                )
            )
    results_df = pd.DataFrame(rows)
    obs_ll_df = pd.concat(obs_chunks, ignore_index=True)

    with pytest.raises(ValueError, match="alt_job_prefix='M1'"):
        aggregate_comparison(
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

    # Exact prefix M1_quad still works cleanly
    comp_quad, _ = aggregate_comparison(
        family="olmo2_7b",
        stage="base",
        corpus="provo",
        modality="eye_tracking",
        cv_type="group",
        variant="quadratic",
        contrast_name="M1_quad-M0",
        frame_df=fold_df,
        results_df=results_df,
        obs_ll_df=obs_ll_df,
        alt_job_prefix="M1_quad",
        base_job_prefix="M0",
    )
    assert comp_quad.n_folds == 3
    assert comp_quad.n_obs == len(fold_df)


def _make_multi_group_corpus(
    corpus: str,
    modality: str,
    n_passages: int = 3,
    n_subjects: int = 3,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Build a multi-passage, multi-subject synthetic corpus suitable for LME/CV CLI tests."""
    words = [
        ("The", "the", 3, 7.5, False, 1, False),
        ("quick", "quick", 5, 5.2, False, 1, False),
        ("brown", "brown", 5, 4.8, False, 1, False),
        ("fox", "fox", 3, 4.5, False, 1, False),
        ("jumps", "jumps", 5, 4.1, False, 1, False),
        ("over", "over", 4, 6.1, False, 1, False),
        ("lazy", "lazy", 4, 4.3, False, 1, False),
        ("dogs", "dogs", 4, 5.0, False, 1, True),
        ("today", "today", 5, 5.9, False, 1, False),
    ]
    text_rows: list[dict[str, object]] = []
    inf_rows: list[dict[str, object]] = []
    rt_rows: list[dict[str, object]] = []

    for p_idx in range(n_passages):
        tid = f"p{p_idx + 1}"
        for wid, (w, wc, wlen, lf, hna, nsub, wb) in enumerate(words):
            text_rows.append(
                {
                    "corpus": corpus,
                    "text_id": tid,
                    "word_id": wid,
                    "word": w,
                    "word_clean": wc,
                    "char_start": wid * 6,
                    "char_end": wid * 6 + len(w),
                    "core_start": wid * 6,
                    "core_end": wid * 6 + len(w),
                    "word_len": wlen,
                    "log_freq": lf,
                    "has_non_alpha": hna,
                }
            )
            inf_rows.append(
                {
                    "corpus": corpus,
                    "text_id": tid,
                    "word_id": wid,
                    "word": w,
                    "n_subtokens": nsub,
                    "punctuation_merged": False,
                    "window_boundary": wb,
                    "surprisal_t1_00": 2.0 + 0.5 * wid + 0.2 * p_idx,
                }
            )
            for s_idx in range(n_subjects):
                subj = f"s{s_idx + 1}"
                is_skipped = bool(modality == "eye_tracking" and s_idx == 0 and wid == 3)
                fp = np.nan if is_skipped else 210.0 + 12.0 * wid + 5.0 * s_idx
                gp = fp
                tot = np.nan if is_skipped else 260.0 + 15.0 * wid + 5.0 * s_idx
                rt_rows.append(
                    {
                        "corpus": corpus,
                        "modality": modality,
                        "subject_id": subj,
                        "text_id": tid,
                        "word_id": wid,
                        "word": w,
                        "word_clean": wc,
                        "RT": tot if modality == "spr" else fp,
                        "rt_first_pass": np.nan if modality == "spr" else fp,
                        "rt_go_past": np.nan if modality == "spr" else gp,
                        "rt_total": tot,
                        "skipped": False if modality == "spr" else is_skipped,
                        "word_len": wlen,
                        "log_freq": lf,
                        "is_oov_freq": False,
                        "position_in_text": wid,
                        "position_in_line": (
                            -1 if corpus in {"meco_en", "natural_stories"} else wid % 5
                        ),
                        "is_line_initial": False,
                        "is_line_final": False,
                        "is_passage_initial_2": wid < 2,
                        "has_non_alpha": hna,
                        "has_attached_punct": False,
                    }
                )
    return pd.DataFrame(text_rows), pd.DataFrame(inf_rows), pd.DataFrame(rt_rows)


def test_run_lme_cv_cli_primary_and_missing_minimal_chat(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import importlib.util
    from dataclasses import fields

    processed_dir = tmp_path / "data" / "processed"
    inference_dir = tmp_path / "outputs" / "inference"
    pilot_dir = tmp_path / "outputs" / "pilot" / "runs" / "minimal_chat" / "inference"
    out_dir = tmp_path / "outputs" / "lme_cv"
    processed_dir.mkdir(parents=True, exist_ok=True)

    provo_texts, provo_inf, provo_rt = _make_multi_group_corpus("provo", "eye_tracking")
    provo_texts.to_parquet(processed_dir / "provo_texts.parquet", index=False)
    provo_rt.to_parquet(processed_dir / "provo_rt.parquet", index=False)

    ns_texts, ns_inf, ns_rt = _make_multi_group_corpus("natural_stories", "spr")
    ns_texts.to_parquet(processed_dir / "natural_stories_texts.parquet", index=False)
    ns_rt.to_parquet(processed_dir / "natural_stories_rt.parquet", index=False)

    for stage_idx, stage in enumerate(("base", "sft", "dpo", "rlvr")):
        stage_dir = inference_dir / "olmo2_7b" / stage
        stage_dir.mkdir(parents=True, exist_ok=True)
        p_inf = provo_inf.copy()
        p_inf["surprisal_t1_00"] = p_inf["surprisal_t1_00"] + 0.1 * stage_idx
        p_inf.to_parquet(stage_dir / "provo.parquet", index=False)

        n_inf = ns_inf.copy()
        n_inf["surprisal_t1_00"] = n_inf["surprisal_t1_00"] + 0.1 * stage_idx
        n_inf.to_parquet(stage_dir / "natural_stories.parquet", index=False)

    recorded_batches: list[tuple[str, tuple[str, ...], tuple[str, ...]]] = []

    def _fake_run_julia_batch(
        frame_df: pd.DataFrame,
        jobs: list[dict[str, object]],
        work_dir: Path,
        julia_bin: str = "julia",
        force: bool = False,
    ) -> tuple[pd.DataFrame, pd.DataFrame]:
        del julia_bin, force
        model_codes = tuple(sorted({str(j["model_code"]) for j in jobs}))
        families = tuple(sorted({str(j["family"]) for j in jobs}))
        recorded_batches.append((work_dir.name, model_codes, families))

        parts = work_dir.name.split("__")
        stage_name = parts[3] if len(parts) == 5 else "base"
        variant_name = parts[4] if len(parts) == 5 else "primary"
        stage_bonus = 0.25 if stage_name == "base" else 0.10
        mc_offset = -0.02 if variant_name == "minimal_chat" else 0.0

        ll_by_model = {
            "M0": -4.50,
            "M1": -4.50 + stage_bonus + mc_offset,
            "M1_quad": -4.50 + stage_bonus + 0.05,
            "M1_rs": -4.50 + stage_bonus + 0.02,
            "M0_skip": -0.60,
            "M1_skip": -0.60 + stage_bonus,
        }

        res_rows: list[dict[str, object]] = []
        obs_chunks: list[pd.DataFrame] = []
        for job in jobs:
            job_id = str(job["job_id"])
            mcode = str(job["model_code"])
            test_fold = int(job["test_fold"])  # type: ignore[arg-type]
            te_rows = frame_df[frame_df["fold_id"] == test_fold]
            base_ll = ll_by_model[mcode]
            ll_vals = np.full(len(te_rows), base_ll, dtype=np.float64) + 0.005 * (
                te_rows["row_uid"].to_numpy(dtype=np.float64) % 4
            )
            obs_chunks.append(
                pd.DataFrame(
                    {
                        "row_uid": te_rows["row_uid"].to_numpy(dtype=np.int64),
                        "job_id": [job_id] * len(te_rows),
                        "loglik": ll_vals,
                    }
                )
            )
            res_rows.append(
                {
                    "job_id": job_id,
                    "fold_id": test_fold,
                    "model_code": mcode,
                    "cv_type": str(job["cv_type"]),
                    "converged": True,
                    "is_singular": bool(mcode == "M1_rs" and test_fold == 0),
                    "n_train": int(len(frame_df) - len(te_rows)),
                    "n_test": int(len(te_rows)),
                    "mean_loglik": float(np.mean(ll_vals)),
                    "sum_loglik": float(np.sum(ll_vals)),
                    "sigma_resid": 10.0,
                    "sigma_unseen": 5.0,
                    "variance_components": {},
                    "fixed_effects": {},
                    "elapsed_sec": 0.01,
                    "error_msg": "",
                }
            )
        return pd.DataFrame(res_rows), pd.concat(obs_chunks, ignore_index=True)

    monkeypatch.setattr("posttrain_rt.lme_cv.run_julia_batch", _fake_run_julia_batch)

    script_path = Path(__file__).resolve().parents[1] / "scripts" / "run_lme_cv.py"
    spec = importlib.util.spec_from_file_location("run_lme_cv_script", script_path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    expected_cols = [f.name for f in fields(ComparisonResult)]

    # 1. Primary suite for provo & olmo2_7b produces summary_primary.csv and gate1_diagnostics.md
    rc = module.main(
        [
            "--suite",
            "primary",
            "--corpora",
            "provo",
            "--family",
            "olmo2_7b",
            "--processed-dir",
            str(processed_dir),
            "--inference-dir",
            str(inference_dir),
            "--pilot-dir",
            str(pilot_dir),
            "--out-dir",
            str(out_dir),
        ]
    )
    assert rc == 0
    primary_csv = out_dir / "summary_primary.csv"
    gate1_md = out_dir / "gate1_diagnostics.md"
    assert primary_csv.is_file()
    assert gate1_md.is_file()

    primary_df = pd.read_csv(primary_csv)
    assert list(primary_df.columns) == expected_cols
    assert len(primary_df) == 4
    assert set(primary_df["stage"]) == {"base", "sft", "dpo", "rlvr"}
    assert (primary_df["variant"] == "primary").all()
    assert (primary_df["contrast_name"] == "M1-M0").all()
    base_row = primary_df[primary_df["stage"] == "base"].iloc[0]
    assert pd.isna(base_row["delta_vs_base"])
    non_base = primary_df[primary_df["stage"] != "base"]
    assert non_base["delta_vs_base"].notna().all()
    assert non_base["p_perm_vs_base"].notna().all()
    assert np.allclose(non_base["delta_vs_base"].to_numpy(), -0.15)

    # 1b. A second invocation into the same --out-dir adds its cells instead of erasing the first.
    rc_ns = module.main(
        [
            "--suite",
            "primary",
            "--corpora",
            "natural_stories",
            "--family",
            "olmo2_7b",
            "--processed-dir",
            str(processed_dir),
            "--inference-dir",
            str(inference_dir),
            "--pilot-dir",
            str(pilot_dir),
            "--out-dir",
            str(out_dir),
        ]
    )
    assert rc_ns == 0
    merged_df = pd.read_csv(primary_csv)
    assert list(merged_df.columns) == expected_cols
    assert len(merged_df) == 8
    assert set(merged_df["corpus"]) == {"provo", "natural_stories"}

    # 2. Missing minimal_chat pilot files without --skip-minimal-chat fails fast before Julia runs
    recorded_batches.clear()
    with pytest.raises(FileNotFoundError, match="minimal_chat"):
        module.main(
            [
                "--suite",
                "sensitivity",
                "--corpora",
                "provo",
                "natural_stories",
                "--family",
                "olmo2_7b",
                "--processed-dir",
                str(processed_dir),
                "--inference-dir",
                str(inference_dir),
                "--pilot-dir",
                str(pilot_dir),
                "--out-dir",
                str(out_dir),
            ]
        )
    assert recorded_batches == []

    # 3. With --skip-minimal-chat, sensitivity runs M1_quad-M0 & M1_quad-M1 and gates eye-tracking
    rc_sens = module.main(
        [
            "--suite",
            "sensitivity",
            "--corpora",
            "provo",
            "natural_stories",
            "--family",
            "olmo2_7b",
            "--skip-minimal-chat",
            "--processed-dir",
            str(processed_dir),
            "--inference-dir",
            str(inference_dir),
            "--pilot-dir",
            str(pilot_dir),
            "--out-dir",
            str(out_dir),
        ]
    )
    assert rc_sens == 0
    sens_csv = out_dir / "summary_sensitivity.csv"
    assert sens_csv.is_file()
    sens_df = pd.read_csv(sens_csv)
    assert list(sens_df.columns) == expected_cols

    # natural_stories (SPR) is excluded from eye-tracking-only variants
    ns_variants = set(sens_df.loc[sens_df["corpus"] == "natural_stories", "variant"])
    assert ns_variants == {"log_rt", "quadratic", "random_slopes", "subject_cv"}
    for et_only in ("go_past", "total", "skipped_glmm", "no_window_boundary", "minimal_chat"):
        assert et_only not in ns_variants

    provo_variants = set(sens_df.loc[sens_df["corpus"] == "provo", "variant"])
    assert provo_variants == {
        "log_rt",
        "go_past",
        "total",
        "skipped_glmm",
        "quadratic",
        "random_slopes",
        "subject_cv",
    }

    quad_df = sens_df[sens_df["variant"] == "quadratic"]
    assert set(quad_df["contrast_name"]) == {"M1_quad-M0", "M1_quad-M1"}
    # 2 corpora * 4 stages * 2 contrasts = 16 rows
    assert len(quad_df) == 16
    assert quad_df[quad_df["stage"] != "base"]["delta_vs_base"].notna().all()

    skip_df = sens_df[sens_df["variant"] == "skipped_glmm"]
    assert set(skip_df["contrast_name"]) == {"M1_skip-M0_skip"}
    assert set(skip_df["corpus"]) == {"provo"}
    assert any(fam == ("binomial",) for _, _, fam in recorded_batches)

    rs_df = sens_df[sens_df["variant"] == "random_slopes"]
    assert (rs_df["n_singular_folds"] == 1).all()

    # 4. When minimal_chat pilot files exist, minimal_chat emits M1-M0 and raw_vs_minimal_chat
    for st in ("base", "rlvr"):
        mc_stage_dir = pilot_dir / "olmo2_7b" / st
        mc_stage_dir.mkdir(parents=True, exist_ok=True)
        provo_inf.to_parquet(mc_stage_dir / "provo.parquet", index=False)

    rc_mc = module.main(
        [
            "--suite",
            "sensitivity",
            "--corpora",
            "provo",
            "--family",
            "olmo2_7b",
            "--processed-dir",
            str(processed_dir),
            "--inference-dir",
            str(inference_dir),
            "--pilot-dir",
            str(pilot_dir),
            "--out-dir",
            str(out_dir),
        ]
    )
    assert rc_mc == 0
    sens_mc_df = pd.read_csv(sens_csv)
    mc_rows = sens_mc_df[sens_mc_df["variant"] == "minimal_chat"]
    assert set(mc_rows["stage"]) == {"base", "rlvr"}
    assert set(mc_rows["contrast_name"]) == {"M1-M0", "raw_vs_minimal_chat"}
    raw_vs_mc = mc_rows[mc_rows["contrast_name"] == "raw_vs_minimal_chat"]
    assert len(raw_vs_mc) == 2
    assert np.allclose(raw_vs_mc["mean_delta_ll"].to_numpy(), -0.02)

    gate1_text = gate1_md.read_text(encoding="utf-8")
    assert "raw_vs_minimal_chat" in gate1_text
    assert "/home/" not in gate1_text
    assert "/Users/" not in gate1_text


def test_run_lme_cv_cli_geco_loto_and_suite_all(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import importlib.util

    processed_dir = tmp_path / "data" / "processed"
    inference_dir = tmp_path / "outputs" / "inference"
    pilot_dir = tmp_path / "outputs" / "pilot" / "runs" / "minimal_chat" / "inference"
    out_dir = tmp_path / "outputs" / "lme_cv"
    custom_work_dir = tmp_path / "custom_runs"
    processed_dir.mkdir(parents=True, exist_ok=True)

    geco_texts, geco_inf, geco_rt = _make_multi_group_corpus(
        "geco", "eye_tracking", n_passages=3, n_subjects=3
    )
    geco_texts.to_parquet(processed_dir / "geco_texts.parquet", index=False)
    geco_rt.to_parquet(processed_dir / "geco_rt.parquet", index=False)

    # Create 11 passages for meco_en to confirm LOTO uses n_groups=11 (> default 10 cap)
    meco_texts, meco_inf, meco_rt = _make_multi_group_corpus(
        "meco_en", "eye_tracking", n_passages=11, n_subjects=2
    )
    meco_texts.to_parquet(processed_dir / "meco_en_texts.parquet", index=False)
    meco_rt.to_parquet(processed_dir / "meco_en_rt.parquet", index=False)

    provo_texts, provo_inf, provo_rt = _make_multi_group_corpus(
        "provo", "eye_tracking", n_passages=3, n_subjects=2
    )
    provo_texts.to_parquet(processed_dir / "provo_texts.parquet", index=False)
    provo_rt.to_parquet(processed_dir / "provo_rt.parquet", index=False)

    for stage in ("base", "rlvr"):
        sdir = inference_dir / "olmo3_7b" / stage
        sdir.mkdir(parents=True, exist_ok=True)
        geco_inf.to_parquet(sdir / "geco.parquet", index=False)
        meco_inf.to_parquet(sdir / "meco_en.parquet", index=False)
        provo_inf.to_parquet(sdir / "provo.parquet", index=False)

        pdir = pilot_dir / "olmo3_7b" / stage
        pdir.mkdir(parents=True, exist_ok=True)
        provo_inf.to_parquet(pdir / "provo.parquet", index=False)

    seen_work_dirs: list[Path] = []
    meco_primary_folds: set[int] = set()

    def _fake_run_julia_batch(
        frame_df: pd.DataFrame,
        jobs: list[dict[str, object]],
        work_dir: Path,
        julia_bin: str = "julia",
        force: bool = False,
    ) -> tuple[pd.DataFrame, pd.DataFrame]:
        del julia_bin, force
        seen_work_dirs.append(work_dir)
        if work_dir.name == "primary__meco_en__olmo3_7b__base__primary":
            meco_primary_folds.update(int(j["test_fold"]) for j in jobs)  # type: ignore[arg-type]

        res_rows: list[dict[str, object]] = []
        obs_chunks: list[pd.DataFrame] = []
        for job in jobs:
            job_id = str(job["job_id"])
            mcode = str(job["model_code"])
            test_fold = int(job["test_fold"])  # type: ignore[arg-type]
            te_rows = frame_df[frame_df["fold_id"] == test_fold]
            base_ll = -4.0 if mcode.startswith("M0") else -3.8
            ll_vals = np.full(len(te_rows), base_ll, dtype=np.float64) + 0.002 * (
                te_rows["row_uid"].to_numpy(dtype=np.float64) % 3
            )
            obs_chunks.append(
                pd.DataFrame(
                    {
                        "row_uid": te_rows["row_uid"].to_numpy(dtype=np.int64),
                        "job_id": [job_id] * len(te_rows),
                        "loglik": ll_vals,
                    }
                )
            )
            res_rows.append(
                {
                    "job_id": job_id,
                    "fold_id": test_fold,
                    "model_code": mcode,
                    "cv_type": str(job["cv_type"]),
                    "converged": True,
                    "is_singular": False,
                    "n_train": int(len(frame_df) - len(te_rows)),
                    "n_test": int(len(te_rows)),
                    "mean_loglik": float(np.mean(ll_vals)),
                    "sum_loglik": float(np.sum(ll_vals)),
                    "sigma_resid": 10.0,
                    "sigma_unseen": 5.0,
                    "variance_components": {},
                    "fixed_effects": {},
                    "elapsed_sec": 0.01,
                    "error_msg": "",
                }
            )
        return pd.DataFrame(res_rows), pd.concat(obs_chunks, ignore_index=True)

    monkeypatch.setattr("posttrain_rt.lme_cv.run_julia_batch", _fake_run_julia_batch)

    script_path = Path(__file__).resolve().parents[1] / "scripts" / "run_lme_cv.py"
    spec = importlib.util.spec_from_file_location("run_lme_cv_script_all", script_path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    rc = module.main(
        [
            "--suite",
            "all",
            "--corpora",
            "geco",
            "meco_en",
            "provo",
            "--family",
            "olmo3_7b",
            "--stage",
            "base",
            "--processed-dir",
            str(processed_dir),
            "--inference-dir",
            str(inference_dir),
            "--pilot-dir",
            str(pilot_dir),
            "--out-dir",
            str(out_dir),
            "--work-dir",
            str(custom_work_dir),
        ]
    )
    assert rc == 0
    assert all(p.parent == custom_work_dir for p in seen_work_dirs)
    assert len(meco_primary_folds) == 11
    # Primary provo batch ran once and was reused for raw_vs_minimal_chat
    assert sum(p.name == "primary__provo__olmo3_7b__base__primary" for p in seen_work_dirs) == 1

    sens_df = pd.read_csv(out_dir / "summary_sensitivity.csv")
    nwb = sens_df[sens_df["variant"] == "no_window_boundary"]
    assert set(nwb["corpus"]) == {"geco"}
    # Primary geco retains word 7 (window_boundary=True), so nwb has 3*3 = 9 fewer obs
    prim_df = pd.read_csv(out_dir / "summary_primary.csv")
    prim_geco_obs = int(prim_df.loc[prim_df["corpus"] == "geco", "n_obs"].iloc[0])
    assert int(nwb["n_obs"].iloc[0]) == prim_geco_obs - 9


def _setup_fake_julia_batch(
    monkeypatch: pytest.MonkeyPatch,
) -> tuple[pd.DataFrame, list[dict[str, object]], list[list[str]]]:
    frame_df = _make_crossed_panel_frame(seed=7)
    splits = build_cv_splits(frame_df, cv_type="group", n_splits=4, seed=42)
    specs = [{"model_code": "M0", "fixed_cols": ["word_len", "log_freq"]}]
    fold_df, jobs = build_model_jobs(frame_df, splits, specs, cv_type="group")
    calls: list[list[str]] = []

    def _fake_run(cmd: list[str], **_: object) -> subprocess.CompletedProcess[str]:
        calls.append(list(cmd))
        data_path = Path(cmd[cmd.index("--data") + 1])
        out_dir = Path(cmd[cmd.index("--out-dir") + 1])
        with ipc.open_file(data_path) as reader:
            arrow_df = reader.read_all().to_pandas()
        results: list[dict[str, object]] = []
        chunks: list[pd.DataFrame] = []
        for job in json.loads(Path(cmd[cmd.index("--jobs") + 1]).read_text(encoding="utf-8")):
            te = arrow_df[arrow_df["fold_id"] == int(job["test_fold"])]
            chunks.append(
                pd.DataFrame(
                    {
                        "row_uid": te["row_uid"].to_numpy(dtype=np.int64),
                        "job_id": [str(job["job_id"])] * len(te),
                        "loglik": np.full(len(te), -4.0),
                    }
                )
            )
            results.append(
                {
                    "job_id": str(job["job_id"]),
                    "converged": True,
                    "is_singular": False,
                    "n_train": int(len(arrow_df) - len(te)),
                    "n_test": int(len(te)),
                    "mean_loglik": -4.0,
                    "sum_loglik": -4.0 * len(te),
                    "sigma_resid": 20.0,
                    "sigma_unseen": 15.0,
                    "variance_components": {},
                    "fixed_effects": {},
                    "elapsed_sec": 0.01,
                    "error_msg": "",
                }
            )
        (out_dir / "job_results.json").write_text(json.dumps(results), encoding="utf-8")
        table = pa.Table.from_pandas(pd.concat(chunks, ignore_index=True), preserve_index=False)
        with ipc.new_file(out_dir / "obs_loglik.arrow", table.schema) as writer:
            writer.write_table(table)
        return subprocess.CompletedProcess(cmd, 0, stdout="OK", stderr="")

    monkeypatch.setattr("posttrain_rt.lme_cv.subprocess.run", _fake_run)
    monkeypatch.setattr(
        "posttrain_rt.lme_cv.shutil.which",
        lambda name: "/usr/bin/julia" if name == "julia" else None,
    )
    return fold_df, jobs, calls


def test_run_julia_batch_manifest_records_worker_sha256(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fold_df, jobs, calls = _setup_fake_julia_batch(monkeypatch)
    work_dir = tmp_path / "run_a"
    run_julia_batch(fold_df, jobs, work_dir, julia_bin="julia")
    manifest = json.loads((work_dir / "run.manifest.json").read_text(encoding="utf-8"))
    assert re.fullmatch(r"[0-9a-f]{64}", manifest["worker_sha256"])
    run_julia_batch(fold_df, jobs, work_dir, julia_bin="julia")
    assert len(calls) == 1  # same worker hash -> cache hit


def test_run_julia_batch_changed_worker_sha256_reruns(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fold_df, jobs, calls = _setup_fake_julia_batch(monkeypatch)
    work_dir = tmp_path / "run_b"
    run_julia_batch(fold_df, jobs, work_dir, julia_bin="julia")
    monkeypatch.setattr("posttrain_rt.lme_cv._worker_sha256", lambda: "f" * 64)
    run_julia_batch(fold_df, jobs, work_dir, julia_bin="julia")
    assert len(calls) == 2


def test_run_julia_batch_legacy_manifest_without_worker_sha_hits_cache_and_warns(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    fold_df, jobs, calls = _setup_fake_julia_batch(monkeypatch)
    work_dir = tmp_path / "legacy_run_dir"
    run_julia_batch(fold_df, jobs, work_dir, julia_bin="julia")
    manifest_path = work_dir / "run.manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    del manifest["worker_sha256"]
    legacy_text = json.dumps(manifest)
    manifest_path.write_text(legacy_text, encoding="utf-8")
    with caplog.at_level("WARNING", logger="posttrain_rt.lme_cv"):
        run_julia_batch(fold_df, jobs, work_dir, julia_bin="julia")
    assert len(calls) == 1
    assert [r.getMessage() for r in caplog.records if "legacy_run_dir" in r.getMessage()]
    assert str(tmp_path) not in caplog.text
    assert manifest_path.read_text(encoding="utf-8") == legacy_text
