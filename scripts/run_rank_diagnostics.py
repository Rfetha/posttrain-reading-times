"""Token-level rank diagnostics (Base vs SFT/DPO/RLVR) from validation logits; zero GPU."""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import numpy as np
import pandas as pd

from posttrain_rt.rank_diagnostics import (
    POSITION_COLUMNS,
    entropy_nats,
    position_rank_stats,
)

logger = logging.getLogger(__name__)
STAGES = ("sft", "dpo", "rlvr")
_META = ("target_ids", "corpus_idx", "text_id_idx", "word_id")


def _agg(df: pd.DataFrame, family: str, stage: str, tercile: str) -> dict[str, object]:
    row: dict[str, object] = {"family": family, "stage": stage, "tercile": tercile, "n": len(df)}
    for col in POSITION_COLUMNS:
        if col in ("base_target_rank", "stage_target_rank"):
            continue
        v = df[col]
        row[f"{col}_mean"] = v.mean()
        row[f"{col}_median"] = v.median()
        row[f"{col}_p05"] = v.quantile(0.05)
        row[f"{col}_p95"] = v.quantile(0.95)
    return row


def run_family(root: Path, family: str, out_dir: Path) -> list[dict[str, object]]:
    base = np.load(root / family / "base" / "val_logits.npz")
    base_logits = base["logits_f16"]
    meta = {k: base[k] for k in _META}
    entropy = np.array([entropy_nats(r.astype(np.float32)) for r in base_logits])
    edges = np.quantile(entropy, [1 / 3, 2 / 3])
    tercile = np.array(["low", "mid", "high"])[np.searchsorted(edges, entropy)]
    rows: list[dict[str, object]] = []
    for stage in STAGES:
        z = np.load(root / family / stage / "val_logits.npz")
        for k in _META:
            assert np.array_equal(z[k], meta[k]), f"{family}/{stage}: {k} differs from base"
        logits = z["logits_f16"]
        recs = [
            position_rank_stats(base_logits[i], logits[i], int(meta["target_ids"][i]))
            for i in range(len(logits))
        ]
        df = pd.DataFrame(recs, columns=list(POSITION_COLUMNS))
        df["tercile"] = tercile
        df["base_entropy_nats"] = entropy
        df.to_csv(out_dir / f"rank_positions_{family}_{stage}.csv", index=False)
        rows.append(_agg(df, family, stage, "all"))
        rows += [_agg(df[df.tercile == t], family, stage, t) for t in ("low", "mid", "high")]
        logger.info("%s/%s done", family, stage)
    return rows


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--validation-root", type=Path, default=Path("outputs/validation_logits"))
    p.add_argument("--out-dir", type=Path, default=Path("outputs/diagnostics"))
    p.add_argument("--families", nargs="+", default=["olmo2_7b", "olmo3_7b"])
    a = p.parse_args()
    logging.basicConfig(level=logging.INFO)
    a.out_dir.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, object]] = []
    for fam in a.families:
        rows += run_family(a.validation_root, fam, a.out_dir)
    pd.DataFrame(rows).to_csv(a.out_dir / "rank_diagnostics_summary.csv", index=False)


if __name__ == "__main__":
    main()
