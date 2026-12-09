"""CLI entrypoint for WP2.1 stateless Colab GPU inference across checkpoints and corpora."""

from __future__ import annotations

import argparse
import json
import logging
from collections.abc import Sequence
from pathlib import Path
from typing import Literal, cast

from posttrain_rt.colab_runner import DEFAULT_COLAB_BIN, run_remote_inference
from posttrain_rt.config import (
    OPEN_CORPORA,
    CorpusName,
    FamilyName,
    PromptMode,
    StageName,
    iter_checkpoints,
    relpath_clean,
)

_ALL_CORPUS_CHOICES: tuple[CorpusName, ...] = (
    "provo",
    "geco",
    "meco_en",
    "natural_stories",
    "dundee",
)


def _resolve_default_corpora(processed_root: Path) -> list[CorpusName]:
    manifest_path = processed_root / "corpora_manifest.json"
    if manifest_path.is_file():
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            active = manifest.get("active_corpora")
            if isinstance(active, list) and active:
                valid = [c for c in active if c in _ALL_CORPUS_CHOICES]
                if valid:
                    return cast(list[CorpusName], valid)
        except (OSError, UnicodeDecodeError, json.JSONDecodeError):
            pass
    return list(OPEN_CORPORA)


def _build_parser(default_root: Path) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run WP2.1 unquantized bf16 inference and validation logits on Colab."
    )
    parser.add_argument(
        "--prompt-mode",
        choices=["raw", "minimal_chat"],
        required=True,
        help="Prompt formatting mode locked after WP1.4 pilot approval.",
    )
    parser.add_argument(
        "--family",
        choices=["olmo2_7b", "olmo3_7b", "all"],
        default="all",
        help="Model family filter (default: all).",
    )
    parser.add_argument(
        "--stage",
        choices=["base", "sft", "dpo", "rlvr", "all"],
        default="all",
        help="Post-training stage filter (default: all).",
    )
    parser.add_argument(
        "--corpora",
        nargs="+",
        choices=list(_ALL_CORPUS_CHOICES),
        default=None,
        help=(
            "Corpora to score (default: active_corpora from corpora_manifest.json or OPEN_CORPORA)."
        ),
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
        "--force",
        action="store_true",
        help="Re-run inference even for outputs passing SHA-256 and row-count validation.",
    )
    parser.add_argument(
        "--no-val-logits",
        action="store_true",
        help="Skip extraction of validation_subset raw float16 logits.",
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
    """Filter checkpoints/corpora, orchestrate Colab inference, and print relative summary."""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    default_root = Path(__file__).resolve().parents[1]
    parser = _build_parser(default_root)
    args = parser.parse_args(argv)

    project_root: Path = args.project_root.resolve()
    processed_root: Path = (args.processed_dir or (project_root / "data" / "processed")).resolve()
    outputs_root: Path = (args.outputs_dir or (project_root / "outputs")).resolve()

    family_filter: FamilyName | None = (
        None if args.family == "all" else cast(FamilyName, args.family)
    )
    stage_filter: StageName | None = None if args.stage == "all" else cast(StageName, args.stage)
    specs = iter_checkpoints(family=family_filter, stage=stage_filter)
    corpora: list[CorpusName] = (
        cast(list[CorpusName], list(args.corpora))
        if args.corpora is not None
        else _resolve_default_corpora(processed_root)
    )

    if args.backend == "modal":
        from posttrain_rt.modal_runner import run_modal_inference

        produced = run_modal_inference(
            specs=specs,
            corpora=corpora,
            prompt_mode=cast(PromptMode, args.prompt_mode),
            processed_root=processed_root,
            outputs_root=outputs_root,
            project_root=project_root,
            gpu=cast(Literal["L4", "A100", "auto"], args.gpu),
            force=bool(args.force),
            extract_val_logits=not bool(args.no_val_logits),
        )
    elif args.gpu == "auto":
        produced = run_remote_inference(
            specs=specs,
            corpora=corpora,
            prompt_mode=cast(PromptMode, args.prompt_mode),
            processed_root=processed_root,
            outputs_root=outputs_root,
            project_root=project_root,
            gpu="L4",
            fallback_gpus=("A100",),
            force=bool(args.force),
            extract_val_logits=not bool(args.no_val_logits),
            colab_bin=str(args.colab_bin),
        )
    else:
        produced = run_remote_inference(
            specs=specs,
            corpora=corpora,
            prompt_mode=cast(PromptMode, args.prompt_mode),
            processed_root=processed_root,
            outputs_root=outputs_root,
            project_root=project_root,
            gpu=cast(Literal["L4", "A100"], args.gpu),
            force=bool(args.force),
            extract_val_logits=not bool(args.no_val_logits),
            colab_bin=str(args.colab_bin),
        )
    produced_rel: list[str] = []
    for path in produced:
        try:
            produced_rel.append(relpath_clean(path, project_root))
        except ValueError:
            produced_rel.append(relpath_clean(path, outputs_root))

    summary = {
        "backend": args.backend,
        "prompt_mode": args.prompt_mode,
        "gpu": args.gpu,
        "n_checkpoints": len(specs),
        "corpora": corpora,
        "produced_files": produced_rel,
    }
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
