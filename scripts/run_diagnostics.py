"""CLI entrypoint for WP2.2 diagnostics plots and WP2.3 spike/cleaning audits."""

from __future__ import annotations

import argparse
import json
import logging
from collections.abc import Sequence
from pathlib import Path

import pandas as pd

from posttrain_rt.config import CleaningConfig
from posttrain_rt.diagnostics import (
    build_cleaning_audit,
    build_spike_audit,
    compute_stage_summaries,
    plot_entropy_by_stage,
    plot_ppl_by_stage,
)

logger = logging.getLogger(__name__)
_DEFAULT_CLEANING_CFG = CleaningConfig()
_INF_JOIN_COLS: tuple[str, ...] = ("corpus", "text_id", "word_id", "punctuation_merged")


def _build_parser(default_root: Path) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Generate WP2.2 PPL/entropy diagnostics plots and WP2.3 audit CSVs."
    )
    parser.add_argument(
        "--inference-dir",
        type=Path,
        default=default_root / "outputs" / "inference",
        help="Inference outputs directory (default: outputs/inference).",
    )
    parser.add_argument(
        "--processed-dir",
        type=Path,
        default=default_root / "data" / "processed",
        help="Processed reading-time Parquet directory (default: data/processed).",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=default_root / "outputs" / "diagnostics",
        help="Diagnostics output directory (default: outputs/diagnostics).",
    )
    return parser


def _load_corpus_inference_punct(inference_dir: Path, corpus: str) -> pd.DataFrame | None:
    if not inference_dir.exists() or not inference_dir.is_dir():
        return None
    frames: list[pd.DataFrame] = []
    for path in sorted(inference_dir.glob(f"*/*/{corpus}.parquet")):
        if not path.is_file():
            continue
        rel_parts = path.relative_to(inference_dir).parts
        if len(rel_parts) != 3 or any(part.startswith(".") for part in rel_parts):
            continue
        frames.append(pd.read_parquet(path, columns=list(_INF_JOIN_COLS)))
    if not frames:
        return None
    return pd.concat(frames, ignore_index=True)


def run_diagnostics(
    inference_dir: Path,
    processed_dir: Path,
    out_dir: Path,
    cfg: CleaningConfig = _DEFAULT_CLEANING_CFG,
) -> dict[str, object]:
    """Run stage summaries, diagnostic plots, spike audit, and per-corpus cleaning audits."""
    out_dir.mkdir(parents=True, exist_ok=True)

    summary_df = compute_stage_summaries(inference_dir)
    ppl_path = plot_ppl_by_stage(summary_df, out_dir / "ppl_by_stage.png")
    entropy_path = plot_entropy_by_stage(summary_df, out_dir / "entropy_by_stage.png")
    spike_df = build_spike_audit(inference_dir, out_dir / "spike_audit.csv")

    cleaning_counts: dict[str, int] = {}
    if processed_dir.exists() and processed_dir.is_dir():
        for rt_path in sorted(processed_dir.glob("*_rt.parquet")):
            if not rt_path.is_file() or rt_path.name.startswith("."):
                continue
            corpus = rt_path.name.removesuffix("_rt.parquet")
            rt_df = pd.read_parquet(rt_path)
            inf_df = _load_corpus_inference_punct(inference_dir, corpus)
            audit_path = out_dir / f"cleaning_audit_{corpus}.csv"
            cleaning_df = build_cleaning_audit(rt_df, inf_df, audit_path, cfg=cfg)
            cleaning_counts[corpus] = int(len(cleaning_df))
            logger.info("Wrote %s (%d rows)", audit_path.name, len(cleaning_df))

    return {
        "stage_summary_rows": int(len(summary_df)),
        "ppl_plot": ppl_path.name,
        "entropy_plot": entropy_path.name,
        "spike_audit_rows": int(len(spike_df)),
        "cleaning_audit_rows": cleaning_counts,
    }


def main(argv: Sequence[str] | None = None) -> int:
    """Execute diagnostics pipeline and print JSON summary."""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    default_root = Path(__file__).resolve().parents[1]
    parser = _build_parser(default_root)
    args = parser.parse_args(argv)

    summary = run_diagnostics(
        inference_dir=args.inference_dir.resolve(),
        processed_dir=args.processed_dir.resolve(),
        out_dir=args.out_dir.resolve(),
    )
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
