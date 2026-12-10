"""CLI entrypoint for WP1.2-WP1.3 corpus download, normalization, and validation subset build."""

from __future__ import annotations

import argparse
import json
import logging
from collections.abc import Sequence
from pathlib import Path

from posttrain_rt.config import (
    OPEN_CORPORA,
    REPLICATION_CORPORA,
    CleaningConfig,
    CorpusName,
    RtMetricName,
)
from posttrain_rt.corpora import prepare_all_corpora, prepare_replication_corpus

_ALL_CORPUS_CHOICES: tuple[CorpusName, ...] = (
    "provo",
    "geco",
    "meco_en",
    "natural_stories",
    "dundee",
)
_RT_METRIC_CHOICES: tuple[RtMetricName, ...] = ("first_pass", "go_past", "total")


def _build_parser(default_root: Path) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Download, normalize, and freeze eye-tracking/SPR corpora for F1 Faz 1."
    )
    parser.add_argument(
        "--corpora",
        nargs="+",
        choices=list(_ALL_CORPUS_CHOICES),
        default=list(OPEN_CORPORA),
        help="Corpora to download and normalize (default: all 4 open corpora).",
    )
    parser.add_argument(
        "--replication",
        choices=list(REPLICATION_CORPORA),
        default=None,
        help="Prepare only this replication corpus (<corpus>_* and replication_manifest.json).",
    )
    parser.add_argument(
        "--rt-metric",
        choices=list(_RT_METRIC_CHOICES),
        default="first_pass",
        help="Primary RT metric for eye-tracking corpora (default: first_pass).",
    )
    parser.add_argument(
        "--no-download",
        action="store_true",
        help="Skip downloading and load existing raw files only.",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Re-download raw files even if already cached locally.",
    )
    parser.add_argument(
        "--project-root",
        type=Path,
        default=default_root,
        help="Project root used to compute double-blind relative manifest paths.",
    )
    parser.add_argument(
        "--raw-dir",
        type=Path,
        default=None,
        help="Raw corpora directory (default: <project-root>/data/raw).",
    )
    parser.add_argument(
        "--processed-dir",
        type=Path,
        default=None,
        help="Processed Parquet output directory (default: <project-root>/data/processed).",
    )
    parser.add_argument(
        "--diagnostics-dir",
        type=Path,
        default=None,
        help="Diagnostics CSV output directory (default: <project-root>/outputs/diagnostics).",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Run corpus preparation and print the generated double-blind manifest summary."""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    default_root = Path(__file__).resolve().parents[1]
    parser = _build_parser(default_root)
    args = parser.parse_args(argv)

    project_root: Path = args.project_root.resolve()
    raw_root: Path = (args.raw_dir or (project_root / "data" / "raw")).resolve()
    processed_root: Path = (args.processed_dir or (project_root / "data" / "processed")).resolve()
    diagnostics_root: Path = (
        args.diagnostics_dir or (project_root / "outputs" / "diagnostics")
    ).resolve()

    cfg = CleaningConfig(primary_rt_metric=args.rt_metric)
    if args.replication is not None:
        rep_manifest = prepare_replication_corpus(
            args.replication, project_root, raw_root, processed_root, cfg, force=args.force
        )
        print(json.dumps(rep_manifest, indent=2))
        return 0
    corpora: list[CorpusName] = list(args.corpora)
    manifest = prepare_all_corpora(
        raw_root=raw_root,
        processed_root=processed_root,
        diagnostics_root=diagnostics_root,
        project_root=project_root,
        corpora=corpora,
        cfg=cfg,
        download=not args.no_download,
        force=args.force,
    )
    print(json.dumps(manifest, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
