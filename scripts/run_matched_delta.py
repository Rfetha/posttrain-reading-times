"""Matched H3 metric: Delta_matched = PPP(Stage, T*_Stage) - PPP(Base, T*_Base) with paired test."""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from posttrain_rt.temperature import compute_matched_delta_table


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs-root", type=Path, required=True)
    parser.add_argument("--nested-csv", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    table = compute_matched_delta_table(args.runs_root, pd.read_csv(args.nested_csv))
    table.to_csv(args.out_dir / "matched_delta_results.csv", index=False)


if __name__ == "__main__":
    main()
