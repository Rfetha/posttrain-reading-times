"""CLI entrypoint for WP1.1 throughput pilot and WP1.4 chat-template sensitivity pilot."""

from __future__ import annotations

import argparse
import logging
from collections.abc import Sequence
from pathlib import Path
from typing import Literal, cast

from posttrain_rt.colab_runner import DEFAULT_COLAB_BIN
from posttrain_rt.pilot import BackendName, dumps_strict_json, run_pilot


def _build_parser(default_root: Path) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run WP1.1 Colab throughput pilot and WP1.4 chat-template pilot on Provo."
    )
    parser.add_argument(
        "--backend",
        choices=["colab", "modal"],
        default="colab",
        help="Remote GPU execution backend (default: colab).",
    )
    parser.add_argument(
        "--gpu",
        choices=["L4", "A100", "auto"],
        default="L4",
        help="Remote GPU accelerator: L4, A100, or auto (L4 with A100 fallback; default: L4).",
    )
    parser.add_argument(
        "--skip-chat-pilot",
        action="store_true",
        help="Run only olmo2_7b/base under raw prompt_mode for WP1.1 throughput benchmark.",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Re-run pilot inference even for cached outputs passing SHA-256 validation.",
    )
    parser.add_argument(
        "--project-root",
        type=Path,
        default=default_root,
        help="Repository root containing src/posttrain_rt.",
    )
    parser.add_argument(
        "--processed-dir",
        type=Path,
        default=None,
        help="Processed Parquet directory (default: <project-root>/data/processed).",
    )
    parser.add_argument(
        "--outputs-dir",
        type=Path,
        default=None,
        help="Outputs directory (default: <project-root>/outputs).",
    )
    parser.add_argument(
        "--colab-bin",
        type=str,
        default=DEFAULT_COLAB_BIN,
        help="Path to google-colab-cli executable.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Execute the Provo throughput and chat-template pilot and print JSON summary."""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    default_root = Path(__file__).resolve().parents[1]
    parser = _build_parser(default_root)
    args = parser.parse_args(argv)

    project_root: Path = args.project_root.resolve()
    processed_root: Path = (args.processed_dir or (project_root / "data" / "processed")).resolve()
    outputs_root: Path = (args.outputs_dir or (project_root / "outputs")).resolve()

    summary = run_pilot(
        processed_root=processed_root,
        outputs_root=outputs_root,
        project_root=project_root,
        gpu=cast(Literal["L4", "A100", "auto"], args.gpu),
        skip_chat_pilot=bool(args.skip_chat_pilot),
        force=bool(args.force),
        colab_bin=str(args.colab_bin),
        backend=cast(BackendName, args.backend),
    )
    print(dumps_strict_json(summary))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
