"""Run the confirmatory test (replication) or the discovery estimate and stage contrasts."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from posttrain_rt.contrasts import (
    Arm,
    confirmatory_test,
    discovery_estimate,
    sequential_contrasts,
)

DISCOVERY_FAMILIES = ("olmo2_7b", "olmo3_7b")
# Lock 1: discovery estimate uses eye-tracking corpora only (k = 6 family x corpus cells).
DISCOVERY_CORPORA = ("provo", "geco", "meco_en")
SEQUENTIAL_CORPORA = (*DISCOVERY_CORPORA, "natural_stories")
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
    parser.add_argument("--theta33", type=float, help="confirmatory: small-telescopes threshold")
    parser.add_argument("--theta33-json", type=Path, help="confirmatory: discovery_theta33.json")
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    if args.mode == "confirmatory":
        if (args.theta33 is None) == (args.theta33_json is None):
            parser.error("confirmatory needs exactly one of --theta33 / --theta33-json")
        theta33 = args.theta33
        if theta33 is None:
            theta33 = float(json.loads(args.theta33_json.read_text())["theta33"])
        confirmatory_test(args.runs_root, CONFIRMATORY_ARMS, theta33).to_csv(
            args.out_dir / "confirmatory_test.csv", index=False
        )
        return
    table, info = discovery_estimate(args.runs_root, DISCOVERY_FAMILIES, DISCOVERY_CORPORA)
    table.to_csv(args.out_dir / "discovery_estimate.csv", index=False)
    (args.out_dir / "discovery_theta33.json").write_text(json.dumps(info, indent=2))
    sequential_contrasts(args.runs_root, DISCOVERY_FAMILIES, SEQUENTIAL_CORPORA).to_csv(
        args.out_dir / "sequential_contrasts.csv", index=False
    )


if __name__ == "__main__":
    main()
