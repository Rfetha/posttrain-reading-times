from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from posttrain_rt.contrasts import (
    holm,
    load_cell_delta,
    random_effects_meta,
    stage_contrast,
    tost_neutral,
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


def test_random_effects_meta_known_values() -> None:
    # Equal ses: mu = mean = 0.425; Q = 38.75, C = 300 -> tau2 = 35.75/300;
    # HK se = sqrt(0.3875 / 12), t(3, .975) = 3.182446305284263.
    res = random_effects_meta(np.array([0.1, 0.5, 0.2, 0.9]), np.full(4, 0.1))
    assert abs(res["tau2"] - 35.75 / 300) < 1e-6
    assert abs(res["estimate"] - 0.425) < 1e-6
    assert abs(res["ci_low"] - (-0.14688185247846403)) < 1e-6
    assert abs(res["ci_high"] - 0.996881852478464) < 1e-6
    assert abs(res["p"] - 0.0989445969540242) < 1e-6
    assert abs(res["i2"] - 0.9225806451612903) < 1e-6


def test_holm_two_and_three() -> None:
    assert holm([0.01, 0.04]) == pytest.approx([0.02, 0.04])
    assert holm([0.01, 0.02, 0.03]) == pytest.approx([0.03, 0.04, 0.04])
    assert holm([0.03, 0.01, 0.02]) == pytest.approx([0.04, 0.03, 0.04])


def test_tost_neutral_margin() -> None:
    assert tost_neutral(-0.01, 0.02, 0.05)
    assert not tost_neutral(-0.06, 0.02, 0.05)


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
