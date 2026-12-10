from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from posttrain_rt.extras import (
    base_signal_vs_loss,
    base_stage_correlation,
    generation_calibration,
    meta_estimate,
)


def _summary() -> pd.DataFrame:
    # GECO numbers from research-plan 4.3 (PPP in nats/obs).
    rows = []
    ppp = {("olmo2_7b", "base"): 2.154e-3, ("olmo3_7b", "base"): 3.090e-3}
    delta = {
        ("olmo2_7b", "sft"): 0.067e-3,
        ("olmo2_7b", "dpo"): -0.161e-3,
        ("olmo2_7b", "rlvr"): -0.196e-3,
        ("olmo3_7b", "sft"): -0.080e-3,
        ("olmo3_7b", "dpo"): -0.446e-3,
        ("olmo3_7b", "rlvr"): -0.549e-3,
    }
    for fam in ("olmo2_7b", "olmo3_7b"):
        for corpus in ("provo", "geco", "meco_en"):
            for stage in ("base", "sft", "dpo", "rlvr"):
                d = delta.get((fam, stage), np.nan)
                scale = {"provo": 0.5, "geco": 1.0, "meco_en": 0.7}[corpus]
                rows.append(
                    dict(
                        family=fam,
                        stage=stage,
                        corpus=corpus,
                        mean_delta_ll=ppp.get(
                            (fam, stage), ppp[(fam, "base")] + (0 if np.isnan(d) else d)
                        )
                        * scale,
                        delta_vs_base=d * scale,
                        delta_vs_base_ci_low=d * scale - 0.2e-3,
                        delta_vs_base_ci_high=d * scale + 0.2e-3,
                    )
                )
    return pd.DataFrame(rows)


def test_generation_calibration_geco_ratio() -> None:
    out = generation_calibration(_summary())
    g = out[out.corpus == "geco"].set_index("stage")
    assert g.loc["dpo", "gap"] == pytest.approx(0.936e-3, abs=1e-6)
    assert 0.45e-3 - 1e-5 <= g.loc["dpo", "loss"] <= 0.55e-3 + 1e-5
    assert 0.45e-3 - 1e-5 <= g.loc["rlvr", "loss"] <= 0.55e-3 + 1e-5
    assert 0.47 <= g.loc["dpo", "ratio"] <= 0.60
    assert 0.47 <= g.loc["rlvr", "ratio"] <= 0.60


def test_base_signal_vs_loss_columns() -> None:
    out = base_signal_vs_loss(_summary())
    assert {"family", "stage", "corpus", "base_ppp", "loss", "rel_loss"} <= set(out.columns)
    assert set(out.stage) == {"sft", "dpo", "rlvr"}
    r = out[(out.family == "olmo3_7b") & (out.stage == "dpo") & (out.corpus == "geco")].iloc[0]
    assert r.loss == pytest.approx(0.446e-3)
    assert r.rel_loss == pytest.approx(0.446e-3 / 3.090e-3)


def test_meta_estimate_columns_and_se() -> None:
    out = meta_estimate(_summary())
    assert len(out) == 2 * 3
    assert {"family", "stage", "estimate", "se", "ci_low", "ci_high", "p", "k"} <= set(out.columns)
    assert (out.k == 3).all() and (out.se > 0).all()


def _write(root: Path, fam: str, stage: str, corpus: str, s: np.ndarray) -> None:
    d = root / fam / stage
    d.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(
        {
            "text_id": "t",
            "word_id": np.arange(len(s), dtype=np.int32),
            "n_subtokens": np.ones(len(s), dtype=np.int16),
            "surprisal_t1_00": s.astype(np.float32),
        }
    ).to_parquet(d / f"{corpus}.parquet")


def test_base_stage_correlation_identity_is_one(tmp_path: Path) -> None:
    s = np.random.default_rng(0).gamma(2.0, 2.0, 200)
    s[3] = np.nan  # invalid word is dropped
    for stage in ("base", "sft", "dpo", "rlvr"):
        _write(tmp_path, "olmo2_7b", stage, "geco", s)
    out = base_stage_correlation(tmp_path, ["olmo2_7b"], ["geco"])
    assert len(out) == 3
    assert out.pearson_r.to_numpy() == pytest.approx(1.0)
    assert out.spearman_rho.to_numpy() == pytest.approx(1.0)
    assert (out.n_words == 199).all()


def test_generation_calibration_near_zero_gap_is_nan() -> None:
    out = generation_calibration(_summary())
    p = out[out.corpus == "provo"]
    assert not p.interpretable.any() and p.ratio.isna().all()
    assert out[out.corpus == "geco"].interpretable.all()


@pytest.mark.slow
def test_generation_calibration_real_geco_values() -> None:
    path = Path("outputs/lme_cv/summary_primary.csv")
    if not path.exists():
        pytest.skip("summary_primary.csv absent")
    g = generation_calibration(pd.read_csv(path))
    g = g[g.corpus == "geco"].set_index("stage")
    assert g.gap.iloc[0] == pytest.approx(0.935e-3, abs=0.005e-3)
    assert g.loc["dpo", "loss"] == pytest.approx(0.446e-3, abs=0.005e-3)
    assert g.loc["rlvr", "loss"] == pytest.approx(0.549e-3, abs=0.005e-3)
