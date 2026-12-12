from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from posttrain_rt.contrasts import (
    Arm,
    arm_outcome,
    confirmatory_test,
    contrast_stats,
    holm,
    load_cell_delta,
    random_effects_meta,
    stage_contrast,
    tost_class,
)


def _cell(vals: list[float], uids: list[int] | None = None) -> pd.DataFrame:
    uids = uids if uids is not None else list(range(len(vals)))
    return pd.DataFrame(
        {
            "row_uid": np.array(uids, dtype=np.int64),
            "cluster": [f"c:{u % 2}" for u in uids],
            "delta_ll": np.array(vals, dtype=np.float64),
        }
    )


def test_stage_contrast_weights_mean_dpo_rlvr_minus_sft() -> None:
    a, b, c = [1.0, 2.0, 3.0, 4.0], [0.5, 0.25, 2.0, 1.0], [0.1, 0.2, 0.3, 0.4]
    out = stage_contrast(
        {"dpo": _cell(a), "rlvr": _cell(b), "sft": _cell(c)},
        {"dpo": 0.5, "rlvr": 0.5, "sft": -1.0},
    )
    expected = 0.5 * (np.array(a) + np.array(b)) - np.array(c)
    assert np.array_equal(out["d"].to_numpy(), expected)
    assert out.attrs["n_dropped_rows"] == 0


def test_stage_contrast_aligns_on_common_row_uid_and_reports_dropped() -> None:
    full = _cell([1.0, 2.0, 3.0, 4.0])
    sft = _cell([10.0, 30.0, 40.0], uids=[0, 2, 3])
    out = stage_contrast({"dpo": full, "sft": sft}, {"dpo": 1.0, "sft": -1.0})
    assert out["row_uid"].tolist() == [0, 2, 3]
    assert out["d"].tolist() == [-9.0, -27.0, -36.0]
    assert out.attrs["n_dropped_rows"] == 1


def test_random_effects_meta_homogeneous_tau2_zero() -> None:
    res = random_effects_meta(np.array([0.3, 0.3, 0.3]), np.array([0.1, 0.2, 0.3]))
    assert res["tau2"] == 0.0
    assert res["estimate"] == pytest.approx(0.3)


def test_random_effects_meta_pm_known_values() -> None:
    # Equal ses 0.1: Q*(tau2) = 0.3875 / (0.01 + tau2) = k - 1 = 3 -> tau2 = 0.3875/3 - 0.01;
    # then q = 1 exactly, HK se = sqrt(0.3875 / 12), t(3, .975) = 3.182446305284263.
    res = random_effects_meta(np.array([0.1, 0.5, 0.2, 0.9]), np.full(4, 0.1))
    assert abs(res["tau2"] - (0.3875 / 3 - 0.01)) < 1e-9
    assert abs(res["estimate"] - 0.425) < 1e-9
    assert abs(res["se"] - 0.17969882210706523) < 1e-9
    assert abs(res["ci_low"] - (-0.14688185247846403)) < 1e-6
    assert abs(res["ci_high"] - 0.996881852478464) < 1e-6
    assert abs(res["p"] - 0.0989445969540242) < 1e-6
    assert res["fe_estimate"] == pytest.approx(0.425)
    assert res["fe_ci_high"] - res["fe_ci_low"] == pytest.approx(2 * 1.959963984540054 * 0.05)


def test_random_effects_meta_hk_truncation_uses_q_star_one() -> None:
    # tau2 = 0 and q = 0.01 < 1 -> se = sqrt(1 / 300), not sqrt(0.01 / 300).
    res = random_effects_meta(np.array([0.30, 0.31, 0.29]), np.full(3, 0.1))
    se = (1 / 300) ** 0.5
    assert res["tau2"] == 0.0
    assert res["se"] == pytest.approx(se)
    assert res["ci_high"] - 0.3 == pytest.approx(4.302652729911275 * se)


def test_random_effects_meta_rejects_bad_se() -> None:
    for bad in (0.0, -0.1, float("nan"), float("inf")):
        with pytest.raises(ValueError):
            random_effects_meta(np.array([0.1, 0.2, 0.3]), np.array([0.1, bad, 0.1]))


def test_holm_two_and_three() -> None:
    assert holm([0.01, 0.04]) == pytest.approx([0.02, 0.04])
    assert holm([0.01, 0.02, 0.03]) == pytest.approx([0.03, 0.04, 0.04])
    assert holm([0.03, 0.01, 0.02]) == pytest.approx([0.04, 0.03, 0.04])


def test_tost_class_three_outcomes() -> None:
    d = 0.13e-3
    assert tost_class(-0.05e-3, 0.06e-3, -0.07e-3, 0.08e-3) == "neutral"
    assert tost_class(0.05e-3, 0.30e-3, 0.02e-3, 0.33e-3) == "not_neutral"
    assert tost_class(-0.2e-3, 0.3e-3, -0.25e-3, 0.35e-3) == "inconclusive"
    assert tost_class(-d, 0.0, -0.2e-3, 0.1e-3) == "inconclusive"  # boundary is not inside


def test_arm_outcome_three_classes_and_reverse() -> None:
    th = 0.3e-3
    assert arm_outcome(-0.5e-3, -0.8e-3, 0.01, th) == "replicated"
    assert arm_outcome(0.5e-3, 0.2e-3, 0.01, th) == "not_replicated_reverse"
    assert arm_outcome(-0.05e-3, -0.2e-3, 0.4, th) == "not_replicated"  # ci_low > -theta33
    assert arm_outcome(-0.2e-3, -0.9e-3, 0.4, th) == "inconclusive"
    assert arm_outcome(-0.5e-3, -0.8e-3, float("nan"), th) == "descriptive_only"


def test_contrast_stats_se_is_bootstrap_sd_and_needs_two_clusters() -> None:
    d = pd.DataFrame({"d": [1.0, 2.0, 3.0, 5.0], "cluster": ["a", "a", "b", "b"]})
    st = contrast_stats(d, base_ppp=2.0, n_boot=200, n_perm=200)
    assert st["estimate"] == pytest.approx(2.75)
    assert st["rel_to_base"] == pytest.approx(1.375)
    assert st["ci90_low"] >= st["ci_low"] and st["ci90_high"] <= st["ci_high"]
    assert st["se"] > 0
    with pytest.raises(ValueError):
        contrast_stats(d.assign(cluster="a"), base_ppp=None)


def test_stage_contrast_rejects_cluster_disagreement() -> None:
    a = _cell([1.0, 2.0])
    b = _cell([1.0, 2.0]).assign(cluster=["x", "y"])
    with pytest.raises(ValueError, match="cluster labels"):
        stage_contrast({"dpo": a, "sft": b}, {"dpo": 1.0, "sft": -1.0})


def _write_run(root: Path, corpus: str, family: str, stage: str, effect: float) -> None:
    """Tiny LME run dir: 12 groups x 5 rows, 2 folds, delta = effect + small noise."""
    run = root / f"primary__{corpus}__{family}__{stage}__primary"
    run.mkdir(parents=True)
    rng = np.random.default_rng(sum(map(ord, family + stage)))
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
    noise = rng.normal(0.0, 1e-4, n)
    obs = []
    for f in (0, 1):
        idx = np.flatnonzero(fold == f)
        obs.append(pd.DataFrame({"row_uid": idx, "job_id": f"M0_f{f}", "loglik": -6.0}))
        m1 = -6.0 + effect + noise[idx]
        obs.append(pd.DataFrame({"row_uid": idx, "job_id": f"M1_f{f}", "loglik": m1}))
    jobs = [
        {"job_id": f"M{m}_f{f}", "fold_id": f, "converged": True, "mean_loglik": -6.0,
         "is_singular": False}
        for m in (0, 1) for f in (0, 1)
    ]  # fmt: skip
    frame.to_feather(run / "frame.arrow")
    pd.concat(obs, ignore_index=True).to_feather(run / "obs_loglik.arrow")
    (run / "job_results.json").write_text(json.dumps(jobs))


def test_confirmatory_test_end_to_end_on_synthetic_runs(tmp_path: Path) -> None:
    # effects (base, sft, dpo, rlvr): loss arm C = -0.003, reverse arm C = +0.003.
    effects = {
        "loss": {"base": 0.002, "sft": 0.003, "dpo": 0.0, "rlvr": 0.0},
        "rev": {"base": 0.002, "sft": 0.0, "dpo": 0.003, "rlvr": 0.003},
    }
    for fam, eff in effects.items():
        for corpus in ("c1", "c2"):
            for stage, e in eff.items():
                _write_run(tmp_path, corpus, fam, stage, e)
    arms = [
        Arm("a", "loss", ("c1",)),
        Arm("b", "rev", ("c1",)),
        Arm("c", "loss", ("c1", "c2")),  # k = 2 -> descriptive
    ]
    out = confirmatory_test(tmp_path, arms, theta33=0.001, n_boot=50, n_perm=500).set_index("arm")
    assert out.loc["a", "outcome"] == "replicated"
    assert out.loc["b", "outcome"] == "not_replicated_reverse"
    assert out.loc["c", "outcome"] == "descriptive_only"
    assert np.isnan(out.loc["c", "p"]) and np.isnan(out.loc["c", "p_holm"])
    assert out.loc["a", "estimate"] == pytest.approx(-0.003, abs=1e-4)
    assert out.loc["a", "rel_loss_pct"] == pytest.approx(100 * 0.003 / 0.002, rel=0.05)
    assert out.loc["a", "mde80"] == pytest.approx(2.8 * out.loc["a", "se"])
    assert out.loc["a", "n_dropped_rows"] == 0
    assert out.loc["a", "sft_tost"].startswith("c1:not_neutral")


@pytest.mark.slow
def test_load_cell_delta_matches_existing_summary() -> None:
    run = Path("outputs/lme_cv/runs/primary__geco__olmo2_7b__dpo__primary")
    summary = pd.read_csv("outputs/lme_cv/summary_primary.csv")
    row = summary[
        (summary.family == "olmo2_7b") & (summary.stage == "dpo") & (summary.corpus == "geco")
    ].iloc[0]
    cell = load_cell_delta(run)
    assert cell.dtypes["row_uid"] == np.int64
    assert abs(cell["delta_ll"].mean() - row["mean_delta_ll"]) < 1e-9
