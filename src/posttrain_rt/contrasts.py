"""Confirmatory stage contrast, random-effects meta-estimate and sequential stage contrasts."""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import NamedTuple

import numpy as np
import pandas as pd
from scipy import stats

from posttrain_rt.config import StageName
from posttrain_rt.lme_cv import (
    cluster_bootstrap_delta,
    cluster_permutation_pvalue,
    extract_valid_m1_m0_obs,
)

STAGES: tuple[StageName, ...] = ("base", "sft", "dpo", "rlvr")
TOST_MARGIN_FRAC = 0.05
# Sequential contrasts as stage weights; "pref" is the mean of DPO and RLVR.
SEQUENTIAL_WEIGHTS: dict[str, dict[StageName, float]] = {
    "sft-base": {"sft": 1.0, "base": -1.0},
    "dpo-sft": {"dpo": 1.0, "sft": -1.0},
    "rlvr-dpo": {"rlvr": 1.0, "dpo": -1.0},
    "pref-sft": {"dpo": 0.5, "rlvr": 0.5, "sft": -1.0},
}


SEQUENTIAL_WEIGHTS_ALL: dict[str, dict[StageName, float]] = {
    **SEQUENTIAL_WEIGHTS,
    "pref-base": {"dpo": 0.5, "rlvr": 0.5, "base": -1.0},
}


class Arm(NamedTuple):
    name: str
    family: str
    corpora: tuple[str, ...]


def run_dir(runs_root: Path, family: str, corpus: str, stage: str) -> Path:
    return runs_root / f"primary__{corpus}__{family}__{stage}__primary"


def load_cell_delta(run_dir: Path) -> pd.DataFrame:
    """Per-observation delta LL (M1 - M0) of one run, over rows from valid folds only."""
    frame = pd.read_feather(run_dir / "frame.arrow")
    obs = pd.read_feather(run_dir / "obs_loglik.arrow")
    results = pd.DataFrame(json.loads((run_dir / "job_results.json").read_text()))
    paired, _, _, _ = extract_valid_m1_m0_obs(frame, results, obs)
    keys = pd.DataFrame(
        {
            "row_uid": frame["row_uid"].astype(np.int64),
            "subject_id": frame["subject_id"].astype(str),
            "text_id": frame["text_id"].astype(str),
            "word_id": frame["word_id"].astype(np.int32),
            "cluster": frame["corpus"].astype(str) + ":" + frame["group_id"].astype(str),
        }
    )
    paired = paired.copy()
    paired["word_id"] = paired["word_id"].astype(np.int32)
    out = paired.merge(
        keys, on=["subject_id", "text_id", "word_id"], how="left", validate="many_to_one"
    )
    if out["row_uid"].isna().any():
        raise ValueError(f"row_uid could not be recovered for {run_dir.name}")
    return pd.DataFrame(
        {
            "row_uid": out["row_uid"].to_numpy(dtype=np.int64),
            "cluster": out["cluster"].astype(str).to_numpy(),
            "delta_ll": out["d_i"].to_numpy(dtype=np.float64),
        }
    )


def stage_contrast(
    cells: Mapping[StageName, pd.DataFrame], weights: Mapping[StageName, float]
) -> pd.DataFrame:
    """Weighted sum of delta LL over the row_uid set common to all given cells.

    Weights may be zero: a zero-weight cell still restricts the common rows.
    """
    if set(cells) != set(weights):
        raise ValueError("cells and weights must cover the same stages")
    names = list(cells)
    merged: pd.DataFrame | None = None
    for name in names:
        part = cells[name].rename(columns={"delta_ll": f"ll_{name}", "cluster": f"cl_{name}"})
        merged = part if merged is None else merged.merge(part, on="row_uid", how="inner")
    assert merged is not None
    d = sum(weights[n] * merged[f"ll_{n}"].to_numpy(dtype=np.float64) for n in names)
    out = pd.DataFrame(
        {
            "row_uid": merged["row_uid"].to_numpy(dtype=np.int64),
            "cluster": merged[f"cl_{names[0]}"].astype(str).to_numpy(),
            "d": np.asarray(d, dtype=np.float64),
        }
    )
    out.attrs["n_dropped_rows"] = max(len(c) for c in cells.values()) - len(out)
    return out


def _cluster_se(d: np.ndarray, clusters: np.ndarray) -> float:
    """Cluster-robust SE of the observation mean (ratio estimator, G/(G-1) correction)."""
    _, inv = np.unique(clusters, return_inverse=True)
    sums = np.bincount(inv, weights=d)
    counts = np.bincount(inv).astype(np.float64)
    g, n, mean = len(sums), float(len(d)), float(d.mean())
    if g < 2:
        return float("nan")
    resid = sums - mean * counts
    return float(np.sqrt(g / (g - 1) * np.sum(resid**2)) / n)


def contrast_stats(
    d: pd.DataFrame,
    base_ppp: float | None,
    n_boot: int = 2000,
    n_perm: int = 5000,
    seed: int = 42,
) -> dict[str, float]:
    """Mean contrast with 95% cluster bootstrap CI, 90% t CI (for TOST), SE and sign-flip p."""
    vals = d["d"].to_numpy(dtype=np.float64)
    clusters = d["cluster"].to_numpy()
    boot = cluster_bootstrap_delta(vals, clusters, n_boot=n_boot, seed=seed)
    p_perm = cluster_permutation_pvalue(vals, clusters, n_perm=n_perm, seed=seed)
    est = boot["mean"]
    se = _cluster_se(vals, clusters)
    n_clusters = len(np.unique(clusters))
    half90 = float(stats.t.ppf(0.95, max(n_clusters - 1, 1))) * se
    return {
        "estimate": est,
        "ci_low": boot["boot_ci_low"],
        "ci_high": boot["boot_ci_high"],
        "ci90_low": est - half90,
        "ci90_high": est + half90,
        "se": se,
        "p_perm": p_perm,
        "rel_to_base": est / base_ppp if base_ppp else float("nan"),
    }


def random_effects_meta(estimates: np.ndarray, ses: np.ndarray) -> dict[str, float]:
    """DerSimonian-Laird tau^2 with Hartung-Knapp t-based CI and p."""
    y = np.asarray(estimates, dtype=np.float64)
    s = np.asarray(ses, dtype=np.float64)
    k = len(y)
    if k < 2 or len(s) != k:
        raise ValueError("need >= 2 matching estimates and ses")
    w = 1.0 / s**2
    mu_fe = float(np.sum(w * y) / np.sum(w))
    q = float(np.sum(w * (y - mu_fe) ** 2))
    c = float(np.sum(w) - np.sum(w**2) / np.sum(w))
    tau2 = max(0.0, (q - (k - 1)) / c)
    ws = 1.0 / (s**2 + tau2)
    mu = float(np.sum(ws * y) / np.sum(ws))
    se_hk = float(np.sqrt(np.sum(ws * (y - mu) ** 2) / ((k - 1) * np.sum(ws))))
    tcrit = float(stats.t.ppf(0.975, k - 1))
    if se_hk == 0.0:
        p = 1.0 if mu == 0.0 else 0.0
    else:
        p = float(2 * stats.t.sf(abs(mu / se_hk), k - 1))
    return {
        "estimate": mu,
        "ci_low": mu - tcrit * se_hk,
        "ci_high": mu + tcrit * se_hk,
        "p": p,
        "tau2": tau2,
        "i2": max(0.0, (q - (k - 1)) / q) if q > 0 else 0.0,
    }


def holm(pvalues: Sequence[float]) -> list[float]:
    """Holm step-down adjusted p-values, in input order."""
    m = len(pvalues)
    order = np.argsort(pvalues)
    adj = [0.0] * m
    running = 0.0
    for rank, idx in enumerate(order):
        running = max(running, min(1.0, (m - rank) * float(pvalues[idx])))
        adj[int(idx)] = running
    return adj


def tost_neutral(ci90_low: float, ci90_high: float, margin: float) -> bool:
    return bool(ci90_low > -margin and ci90_high < margin)


def _load_stages(runs_root: Path, family: str, corpus: str) -> dict[StageName, pd.DataFrame]:
    return {s: load_cell_delta(run_dir(runs_root, family, corpus, s)) for s in STAGES}


def _corpus_contrasts(
    cells: Mapping[StageName, pd.DataFrame], names: Sequence[str], **kw: int
) -> dict[str, dict[str, float]]:
    """Stats of named contrasts on the rows common to all four stages."""
    base_ppp = float(cells["base"]["delta_ll"].mean())
    out: dict[str, dict[str, float]] = {}
    for name in names:
        w = {s: SEQUENTIAL_WEIGHTS_ALL[name].get(s, 0.0) for s in STAGES}
        d = stage_contrast(cells, w)
        st = contrast_stats(d, base_ppp, **kw)
        st.update(
            n_obs=float(len(d)),
            n_clusters=float(d["cluster"].nunique()),
            n_dropped_rows=float(d.attrs["n_dropped_rows"]),
            base_ppp=base_ppp,
        )
        out[name] = st
    return out


def _pool(per_corpus: Sequence[dict[str, float]]) -> dict[str, float]:
    """Single corpus: pass through; several: random-effects meta."""
    if len(per_corpus) == 1:
        s = per_corpus[0]
        return {k: s[k] for k in ("estimate", "ci_low", "ci_high")} | {"p": s["p_perm"]}
    return random_effects_meta(
        np.array([s["estimate"] for s in per_corpus]), np.array([s["se"] for s in per_corpus])
    )


def confirmatory_test(runs_root: Path, arms: Sequence[Arm], **kw: int) -> pd.DataFrame:
    """One row per arm: pref-sft contrast (meta-pooled over corpora), Holm over arms."""
    names = ("pref-sft", "pref-base", "sft-base")
    rows: list[dict[str, object]] = []
    for arm in arms:
        per = [
            _corpus_contrasts(_load_stages(runs_root, arm.family, c), names, **kw)
            for c in arm.corpora
        ]
        main = _pool([p["pref-sft"] for p in per])
        pref_base = _pool([p["pref-base"] for p in per])
        sft_base = _pool([p["sft-base"] for p in per])
        base_ppp = float(np.mean([p["pref-sft"]["base_ppp"] for p in per]))
        if len(per) > 1:
            # Pooled 90% CI: rescale the HK 95% half-width by the t quantile ratio.
            df = len(per) - 1
            half = (sft_base["ci_high"] - sft_base["ci_low"]) / 2
            half *= float(stats.t.ppf(0.95, df) / stats.t.ppf(0.975, df))
            lo90, hi90 = sft_base["estimate"] - half, sft_base["estimate"] + half
        else:
            lo90, hi90 = per[0]["sft-base"]["ci90_low"], per[0]["sft-base"]["ci90_high"]
        rows.append(
            {
                "arm": arm.name,
                "family": arm.family,
                "corpora": ",".join(arm.corpora),
                "estimate": main["estimate"],
                "ci_low": main["ci_low"],
                "ci_high": main["ci_high"],
                "p": main["p"],
                "pref_minus_base": pref_base["estimate"],
                "sft_minus_base": sft_base["estimate"],
                "sft_neutral_tost": tost_neutral(lo90, hi90, TOST_MARGIN_FRAC * abs(base_ppp)),
                "rel_loss_pct": 100.0 * pref_base["estimate"] / base_ppp,
                "n_obs": int(sum(p["pref-sft"]["n_obs"] for p in per)),
                "n_clusters": int(sum(p["pref-sft"]["n_clusters"] for p in per)),
                "n_dropped_rows": int(sum(p["pref-sft"]["n_dropped_rows"] for p in per)),
            }
        )
    out = pd.DataFrame(rows)
    out.insert(out.columns.get_loc("p") + 1, "p_holm", holm(out["p"].tolist()))
    return out


def sequential_contrasts(
    runs_root: Path, families: Sequence[str], corpora: Sequence[str], **kw: int
) -> pd.DataFrame:
    """Corpus x family x {sft-base, dpo-sft, rlvr-dpo, pref-sft} contrast table."""
    rows: list[dict[str, object]] = []
    for family in families:
        for corpus in corpora:
            res = _corpus_contrasts(
                _load_stages(runs_root, family, corpus), tuple(SEQUENTIAL_WEIGHTS), **kw
            )
            for name, st in res.items():
                rows.append({"corpus": corpus, "family": family, "contrast": name, **st})
    return pd.DataFrame(rows)
