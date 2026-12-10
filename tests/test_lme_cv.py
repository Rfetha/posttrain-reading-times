"""Unit tests for Wave 2 modeling frame prep, Wave 1 shields, GECO blocking, and CV splits."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from posttrain_rt.lme_cv import (
    ComparisonResult,
    FoldResult,
    ModelingConfig,
    assign_geco_blocks,
    build_cv_splits,
    prepare_modeling_frame,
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
