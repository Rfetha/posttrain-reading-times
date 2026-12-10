"""Confirmatory stage contrast, random-effects meta-estimate and sequential stage contrasts."""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import NamedTuple

import numpy as np
import pandas as pd
from scipy import optimize, stats

from posttrain_rt.config import StageName
from posttrain_rt.lme_cv import (
    cluster_bootstrap_delta,
    cluster_permutation_pvalue,
    extract_valid_m1_m0_obs,
)

STAGES: tuple[StageName, ...] = ("base", "sft", "dpo", "rlvr")
# Why: Lock 1 fixes an absolute margin (5% of the mean discovery Base PPP of GECO/Provo),
# smaller than the smallest significant discovery loss, so "neutral" stays apart from "harmful".
TOST_DELTA = 0.13e-3
SEQUENTIAL_NAMES = ("sft-base", "dpo-sft", "rlvr-dpo", "pref-sft")
# Contrasts as stage weights; "pref" is the mean of DPO and RLVR.
CONTRAST_WEIGHTS: dict[str, dict[StageName, float]] = {
    "sft-base": {"sft": 1.0, "base": -1.0},
    "dpo-sft": {"dpo": 1.0, "sft": -1.0},
    "rlvr-dpo": {"rlvr": 1.0, "dpo": -1.0},
    "pref-sft": {"dpo": 0.5, "rlvr": 0.5, "sft": -1.0},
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
    for n in names[1:]:
        if not (merged[f"cl_{n}"] == merged[f"cl_{names[0]}"]).all():
            raise ValueError(f"cluster labels disagree between stages {names[0]} and {n}")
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




def contrast_stats(
    d: pd.DataFrame,
    base_ppp: float | None = None,
    n_boot: int = 2000,
    n_perm: int = 5000,
    seed: int = 42,
) -> dict[str, float]:
    """Mean contrast; 95%/90% cluster-bootstrap CIs, bootstrap SD as SE, sign-flip p."""
    vals = d["d"].to_numpy(dtype=np.float64)
    clusters = d["cluster"].to_numpy()
    if len(np.unique(clusters)) < 2:
        raise ValueError("contrast_stats needs at least 2 clusters")
    boot = cluster_bootstrap_delta(vals, clusters, n_boot=n_boot, seed=seed)
    return {
        "estimate": boot["mean"],
        "ci_low": boot["boot_ci_low"],
        "ci_high": boot["boot_ci_high"],
        "ci90_low": boot["boot_ci90_low"],
        "ci90_high": boot["boot_ci90_high"],
        "se": boot["boot_sd"],
        "p_perm": cluster_permutation_pvalue(vals, clusters, n_perm=n_perm, seed=seed),
        "rel_to_base": boot["mean"] / base_ppp if base_ppp else float("nan"),
    }


def _pm_tau2(y: np.ndarray, s2: np.ndarray) -> float:
    """Paule-Mandel tau^2: solve Q*(tau2) = k - 1; 0 when Q*(0) <= k - 1."""
    k = len(y)

    def excess(tau2: float) -> float:
        w = 1.0 / (s2 + tau2)
        mu = np.sum(w * y) / np.sum(w)
        return float(np.sum(w * (y - mu) ** 2)) - (k - 1)

    if excess(0.0) <= 0.0:
        return 0.0
    hi = float(np.var(y)) + float(np.max(s2)) + 1e-12
    while excess(hi) > 0.0:
        hi *= 2.0
    return float(optimize.brentq(excess, 0.0, hi, xtol=1e-14, rtol=1e-12))


def meta_weights(ses: np.ndarray, tau2: float) -> np.ndarray:
    """Normalised random-effects weights."""
    w = 1.0 / (np.asarray(ses, dtype=np.float64) ** 2 + tau2)
    return w / np.sum(w)


def random_effects_meta(estimates: np.ndarray, ses: np.ndarray) -> dict[str, float]:
    """Paule-Mandel tau^2; Hartung-Knapp CI/p (df = k-1, q* = max(1, q)); fixed effect alongside."""
    y = np.asarray(estimates, dtype=np.float64)
    s = np.asarray(ses, dtype=np.float64)
    k = len(y)
    if k < 2 or len(s) != k:
        raise ValueError("need >= 2 matching estimates and ses")
    if not (np.all(np.isfinite(y)) and np.all(np.isfinite(s)) and np.all(s > 0)):
        raise ValueError("estimates must be finite and ses finite and > 0")
    tau2 = _pm_tau2(y, s**2)
    ws = 1.0 / (s**2 + tau2)
    mu = float(np.sum(ws * y) / np.sum(ws))
    q = float(np.sum(ws * (y - mu) ** 2)) / (k - 1)
    se = float(np.sqrt(max(1.0, q) / np.sum(ws)))
    tcrit = float(stats.t.ppf(0.975, k - 1))
    w = 1.0 / s**2
    mu_fe = float(np.sum(w * y) / np.sum(w))
    se_fe = float(1.0 / np.sqrt(np.sum(w)))
    q_fe = float(np.sum(w * (y - mu_fe) ** 2))
    z = float(stats.norm.ppf(0.975))
    return {
        "estimate": mu,
        "se": se,
        "ci_low": mu - tcrit * se,
        "ci_high": mu + tcrit * se,
        "p": float(2 * stats.t.sf(abs(mu / se), k - 1)),
        "tau2": tau2,
        "i2": max(0.0, (q_fe - (k - 1)) / q_fe) if q_fe > 0 else 0.0,
        "fe_estimate": mu_fe,
        "fe_ci_low": mu_fe - z * se_fe,
        "fe_ci_high": mu_fe + z * se_fe,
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


def tost_class(
    ci90_low: float,
    ci90_high: float,
    ci95_low: float,
    ci95_high: float,
    delta: float = TOST_DELTA,
) -> str:
    """neutral: 90% CI inside (-delta, delta); not_neutral: 95% CI excludes 0; else inconclusive."""
    if ci90_low > -delta and ci90_high < delta:
        return "neutral"
    if ci95_low > 0 or ci95_high < 0:
        return "not_neutral"
    return "inconclusive"


def arm_outcome(estimate: float, ci_low: float, p_holm: float, theta33: float) -> str:
    """H-R1 outcome for C = mean(DPO, RLVR) - SFT (loss L = -C)."""
    if np.isnan(p_holm):
        return "descriptive_only"
    if p_holm < 0.05:
        return "replicated" if estimate < 0 else "not_replicated_reverse"
    if ci_low > -theta33:
        return "not_replicated"
    return "inconclusive"


def _load_stages(runs_root: Path, family: str, corpus: str) -> dict[StageName, pd.DataFrame]:
    return {s: load_cell_delta(run_dir(runs_root, family, corpus, s)) for s in STAGES}


def _corpus_contrasts(
    cells: Mapping[StageName, pd.DataFrame], names: Sequence[str], **kw: int
) -> dict[str, dict[str, float]]:
    """Stats of named contrasts on the rows common to all four stages."""
    zero: dict[StageName, float] = {s: 0.0 for s in STAGES}
    base_ppp = float(stage_contrast(cells, zero | {"base": 1.0})["d"].mean())
    out: dict[str, dict[str, float]] = {}
    for name in names:
        d = stage_contrast(cells, zero | CONTRAST_WEIGHTS[name])
        st = contrast_stats(d, base_ppp, **kw)
        st.update(
            n_obs=float(len(d)),
            n_clusters=float(d["cluster"].nunique()),
            n_dropped_rows=float(d.attrs["n_dropped_rows"]),
            base_ppp=base_ppp,
        )
        out[name] = st
    return out


_NAN = float("nan")


def _pool(per_corpus: Sequence[dict[str, float]]) -> dict[str, float]:
    """Single corpus: pass through its bootstrap result; several: random-effects meta."""
    if len(per_corpus) == 1:
        s = per_corpus[0]
        return {
            "estimate": s["estimate"],
            "ci_low": s["ci_low"],
            "ci_high": s["ci_high"],
            "se": s["se"],
            "p": s["p_perm"],
            "tau2": _NAN,
            "fe_estimate": _NAN,
            "fe_ci_low": _NAN,
            "fe_ci_high": _NAN,
        }
    return random_effects_meta(
        np.array([s["estimate"] for s in per_corpus]), np.array([s["se"] for s in per_corpus])
    )


def confirmatory_test(
    runs_root: Path, arms: Sequence[Arm], theta33: float, **kw: int
) -> pd.DataFrame:
    """One row per arm (Lock 1): C = pref-sft, Holm over arms that have a p, H-R1/2/3 outputs."""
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
        # Relative loss L / PPP_Base per corpus, combined with the same random-effects weights.
        rel = np.array([-p["pref-sft"]["estimate"] / p["pref-sft"]["base_ppp"] for p in per])
        if len(per) > 1:
            w = meta_weights(np.array([p["pref-sft"]["se"] for p in per]), main["tau2"])
        else:
            w = np.ones(1)
        tost = ";".join(
            f"{c}:{tost_class(s['ci90_low'], s['ci90_high'], s['ci_low'], s['ci_high'])}"
            for c, s in zip(arm.corpora, (p["sft-base"] for p in per), strict=True)
        )
        rows.append(
            {
                "arm": arm.name,
                "family": arm.family,
                "corpora": ",".join(arm.corpora),
                "estimate": main["estimate"],
                "ci_low": main["ci_low"],
                "ci_high": main["ci_high"],
                "se": main["se"],
                "p": _NAN if 1 < len(per) < 3 else main["p"],
                "tau2": main["tau2"],
                "fe_estimate": main["fe_estimate"],
                "fe_ci_low": main["fe_ci_low"],
                "fe_ci_high": main["fe_ci_high"],
                "pref_minus_base": pref_base["estimate"],
                "pref_base_ci_low": pref_base["ci_low"],
                "pref_base_ci_high": pref_base["ci_high"],
                "sft_minus_base": sft_base["estimate"],
                "sft_tost": tost,
                "rel_loss_pct": 100.0 * float(np.sum(w * rel)),
                "mde80": 2.8 * main["se"],
                "n_obs": int(sum(p["pref-sft"]["n_obs"] for p in per)),
                "n_clusters": int(sum(p["pref-sft"]["n_clusters"] for p in per)),
                "n_dropped_rows": int(sum(p["pref-sft"]["n_dropped_rows"] for p in per)),
            }
        )
    out = pd.DataFrame(rows)
    adj = np.full(len(out), _NAN)
    ok = out["p"].notna().to_numpy()
    if ok.any():
        adj[ok] = holm(out.loc[ok, "p"].tolist())
    out.insert(out.columns.get_loc("p") + 1, "p_holm", adj)
    out["outcome"] = [
        arm_outcome(r.estimate, r.ci_low, r.p_holm, theta33) for r in out.itertuples()
    ]
    return out


def discovery_estimate(
    runs_root: Path, families: Sequence[str], corpora: Sequence[str], **kw: int
) -> tuple[pd.DataFrame, dict[str, float]]:
    """C per family x corpus, k-cell random-effects meta, theta33 = 1.52 * SE(meta)."""
    cells: list[dict[str, float]] = []
    rows: list[dict[str, object]] = []
    for family in families:
        for corpus in corpora:
            stage_files = _load_stages(runs_root, family, corpus)
            st = _corpus_contrasts(stage_files, ("pref-sft",), **kw)["pref-sft"]
            cells.append(st)
            rows.append({"family": family, "corpus": corpus, **st})
    meta = random_effects_meta(
        np.array([c["estimate"] for c in cells]), np.array([c["se"] for c in cells])
    )
    rows.append({"family": "meta", "corpus": f"k={len(cells)}", **meta})
    info = {
        "theta33": 1.52 * meta["se"],
        "se": meta["se"],
        "estimate": meta["estimate"],
        "k": float(len(cells)),
    }
    return pd.DataFrame(rows), info


def sequential_contrasts(
    runs_root: Path, families: Sequence[str], corpora: Sequence[str], **kw: int
) -> pd.DataFrame:
    """Corpus x family x {sft-base, dpo-sft, rlvr-dpo, pref-sft} contrast table."""
    rows: list[dict[str, object]] = []
    for family in families:
        for corpus in corpora:
            cells = _load_stages(runs_root, family, corpus)
            for name, st in _corpus_contrasts(cells, SEQUENTIAL_NAMES, **kw).items():
                rows.append({"corpus": corpus, "family": family, "contrast": name, **st})
    return pd.DataFrame(rows)
