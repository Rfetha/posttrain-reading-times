"""Run the confirmatory test (replication) or the discovery estimate and stage contrasts."""

from __future__ import annotations

import argparse
from pathlib import Path

from posttrain_rt.contrasts import Arm, confirmatory_test, sequential_contrasts

DISCOVERY_FAMILIES = ("olmo2_7b", "olmo3_7b")
DISCOVERY_CORPORA = ("provo", "geco", "meco_en", "natural_stories")
CONFIRMATORY_ARMS = (
    Arm("a_olmo2_onestop", "olmo2_7b", ("onestop",)),
    Arm("b_olmo3_onestop", "olmo3_7b", ("onestop",)),
    Arm("c_tulu3_meta", "tulu3_8b", ("provo", "geco", "meco_en", "onestop")),
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs-root", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--mode", choices=("confirmatory", "discovery"), required=True)
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    if args.mode == "confirmatory":
        confirmatory_test(args.runs_root, CONFIRMATORY_ARMS).to_csv(
            args.out_dir / "confirmatory_test.csv", index=False
        )
        return
    arms = [Arm(f"disc_{f}", f, DISCOVERY_CORPORA) for f in DISCOVERY_FAMILIES]
    confirmatory_test(args.runs_root, arms).to_csv(
        args.out_dir / "discovery_estimate.csv", index=False
    )
    sequential_contrasts(args.runs_root, DISCOVERY_FAMILIES, DISCOVERY_CORPORA).to_csv(
        args.out_dir / "sequential_contrasts.csv", index=False
    )


if __name__ == "__main__":
    main()
