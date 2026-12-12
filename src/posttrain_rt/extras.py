"""Exploratory post-hoc analyses on existing Wave 2 outputs (reported as exploratory)."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from posttrain_rt.contrasts import random_effects_meta

POST_STAGES = ("sft", "dpo", "rlvr")
DISCOVERY_CORPORA = ("provo", "geco", "meco_en")
SURPRISAL_COL = "surprisal_t1_00"  # temperature 1.0, the unscaled model distribution
Z95 = 1.959963984540054
# Why: the gap must exceed the largest discovery loss (~0.55e-3) for loss/gap to be a calibration.
MIN_GAP = 0.5e-3


def _post_rows(summary: pd.DataFrame, corpora: Sequence[str]) -> pd.DataFrame:
    """Post-trained stage rows with their Base PPP attached (Base rows carry no delta)."""
    base = summary[summary.stage == "base"][["family", "corpus", "mean_delta_ll"]]
    base = base.rename(columns={"mean_delta_ll": "base_ppp"})
    post = summary[summary.stage.isin(POST_STAGES) & summary.corpus.isin(corpora)]
    return post.merge(base, on=["family", "corpus"], how="left", validate="m:1")


def meta_estimate(
    summary: pd.DataFrame, corpora: Sequence[str] = DISCOVERY_CORPORA
) -> pd.DataFrame:
    """Random-effects meta-estimate of delta_vs_base per family x stage over corpora.

    Per-corpus SE = CI width / (2 * 1.96) from the percentile bootstrap CI in summary_primary.csv.
    This differs from the bootstrap-SD SE of the confirmatory contrasts.py; exploratory only.
    """
    rows: list[dict[str, object]] = []
    post = _post_rows(summary, corpora)
    for (family, stage), g in post.groupby(["family", "stage"], sort=False):
        se = (g.delta_vs_base_ci_high - g.delta_vs_base_ci_low).to_numpy() / (2 * Z95)
        res = random_effects_meta(g.delta_vs_base.to_numpy(), se)
        rows.append({"family": family, "stage": stage, "k": len(g), **res})
    return pd.DataFrame(rows)


def base_signal_vs_loss(summary: pd.DataFrame) -> pd.DataFrame:
    """Per cell: Base PPP (signal), loss L = -delta_vs_base and relative loss L / Base PPP."""
    out = _post_rows(summary, sorted(summary.corpus.unique()))
    out = out.assign(loss=-out.delta_vs_base, rel_loss=-out.delta_vs_base / out.base_ppp)
    return out[["family", "stage", "corpus", "base_ppp", "loss", "rel_loss"]].reset_index(drop=True)


def generation_calibration(summary: pd.DataFrame) -> pd.DataFrame:
    """Per corpus x stage: OLMo-3 loss against the OLMo-3 minus OLMo-2 Base PPP gap.

    `ratio` is NaN (`interpretable` False) unless the gap is >= MIN_GAP; among the eye-tracking
    discovery corpora only GECO qualifies.
    """
    base = summary[summary.stage == "base"].pivot(
        index="corpus", columns="family", values="mean_delta_ll"
    )
    gap = (base["olmo3_7b"] - base["olmo2_7b"]).rename("gap")
    loss = base_signal_vs_loss(summary)
    loss = loss[(loss.family == "olmo3_7b") & loss.stage.isin(("dpo", "rlvr"))]
    out = loss.merge(gap, left_on="corpus", right_index=True)
    out["interpretable"] = out.gap >= MIN_GAP
    out["ratio"] = (out.loss / out.gap).where(out.interpretable)
    return out[["corpus", "stage", "gap", "loss", "ratio", "interpretable"]].reset_index(drop=True)


def _word_surprisal(path: Path) -> pd.Series:
    """Valid words: n_subtokens > 0 and finite surprisal (mirrors the lme_cv stimulus rule)."""
    df = pd.read_parquet(path, columns=["text_id", "word_id", "n_subtokens", SURPRISAL_COL])
    df = df[(df.n_subtokens > 0) & np.isfinite(df[SURPRISAL_COL])]
    return df.set_index(["text_id", "word_id"])[SURPRISAL_COL]


def base_stage_correlation(
    inference_root: Path, families: Sequence[str], corpora: Sequence[str]
) -> pd.DataFrame:
    """Pearson r and Spearman rho of Base vs stage word surprisal over words valid in both."""
    rows: list[dict[str, object]] = []
    for family in families:
        for corpus in corpora:
            base = _word_surprisal(inference_root / family / "base" / f"{corpus}.parquet")
            for stage in POST_STAGES:
                other = _word_surprisal(inference_root / family / stage / f"{corpus}.parquet")
                both = pd.concat([base, other], axis=1, join="inner")
                a, b = both.iloc[:, 0].to_numpy(np.float64), both.iloc[:, 1].to_numpy(np.float64)
                rows.append(
                    {
                        "family": family,
                        "stage": stage,
                        "corpus": corpus,
                        "n_words": len(a),
                        "pearson_r": float(stats.pearsonr(a, b)[0]),
                        "spearman_rho": float(stats.spearmanr(a, b)[0]),
                    }
                )
    return pd.DataFrame(rows)
