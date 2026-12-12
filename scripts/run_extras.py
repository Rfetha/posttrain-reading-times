"""Write the exploratory extra-analysis tables (meta, base signal, calibration, profiles)."""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from posttrain_rt.extras import (
    DISCOVERY_CORPORA,
    base_signal_vs_loss,
    base_stage_correlation,
    generation_calibration,
    meta_estimate,
)

FAMILIES = ("olmo2_7b", "olmo3_7b")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--summary", type=Path, default=Path("outputs/lme_cv/summary_primary.csv"))
    parser.add_argument("--inference-root", type=Path, default=Path("outputs/inference"))
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    summary = pd.read_csv(args.summary)
    tables = {
        "meta_estimate": meta_estimate(summary),
        "base_signal_vs_loss": base_signal_vs_loss(summary),
        "generation_calibration": generation_calibration(summary),
        "base_stage_correlation": base_stage_correlation(
            args.inference_root, FAMILIES, DISCOVERY_CORPORA
        ),
    }
    for name, table in tables.items():
        table.to_csv(args.out_dir / f"{name}.csv", index=False)
        print(f"{name}: {len(table)} rows")


if __name__ == "__main__":
    main()
