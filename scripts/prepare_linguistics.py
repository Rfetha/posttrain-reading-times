"""CLI entrypoint for WP3.3/WP4.3 spaCy trf pre-tagging and Natural Stories gold UD alignment."""

from __future__ import annotations

import argparse
import json
import logging
import os
import time
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal, cast

import pandas as pd
import spacy

from posttrain_rt.colab_runner import sha256_file
from posttrain_rt.config import OPEN_CORPORA, CorpusName, relpath_clean
from posttrain_rt.linguistics import (
    LINGUISTICS_COLUMNS,
    annotate_corpus_linguistics,
    build_linguistics_summary,
    download_natural_stories_gold,
)
from posttrain_rt.lme_cv import sanitize_error_text

logger = logging.getLogger(__name__)

_ALL_CORPUS_CHOICES: tuple[CorpusName, ...] = (
    "provo",
    "geco",
    "meco_en",
    "natural_stories",
    "dundee",
)
DeviceMode = Literal["auto", "cuda", "cpu"]


def _safe_relpath(path: Path, project_root: Path, secondary_root: Path) -> str:
    for root in (project_root, secondary_root):
        try:
            return relpath_clean(path, root)
        except ValueError:
            continue
    return path.name


def _write_bytes_atomic(path: Path, write_fn: Any) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(path.name + ".tmp")
    tmp_path.unlink(missing_ok=True)
    try:
        write_fn(tmp_path)
        os.replace(tmp_path, path)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise
    return sha256_file(path)


def _write_text_atomic(path: Path, text: str) -> str:
    return _write_bytes_atomic(path, lambda tmp: tmp.write_text(text, encoding="utf-8"))


class _MissingSpacyModelError(RuntimeError):
    """Raised when the requested spaCy model package cannot be loaded."""


def _load_spacy_pipeline(model_name: str, device: DeviceMode) -> tuple[Any, str]:
    def _load_or_fail() -> Any:
        try:
            return spacy.load(model_name)
        except OSError as exc:
            raise _MissingSpacyModelError(
                sanitize_error_text(
                    f"spaCy model {model_name!r} is missing or unreadable. "
                    f"Install with: python -m spacy download {model_name}"
                )
            ) from exc

    if device == "cpu":
        spacy.require_cpu()
        return _load_or_fail(), "cpu"

    if device == "cuda":
        try:
            spacy.require_gpu()
        except Exception as exc:
            raise RuntimeError(
                sanitize_error_text(
                    f"CUDA requested for spaCy (--device cuda) but GPU backend failed: {exc}"
                )
            ) from exc
        return _load_or_fail(), "cuda"

    # auto: prefer CUDA/GPU deterministically, fall back to CPU on unavailability or runtime failure
    try:
        gpu_ok = bool(spacy.prefer_gpu())
    except Exception as exc:
        logger.warning(
            "spacy.prefer_gpu() failed (%s); falling back to CPU.",
            sanitize_error_text(str(exc)),
        )
        gpu_ok = False

    if gpu_ok:
        try:
            nlp = _load_or_fail()
            return nlp, "cuda"
        except _MissingSpacyModelError:
            raise
        except Exception as exc:
            logger.warning(
                "GPU initialization failed for %s (%s); falling back to CPU.",
                model_name,
                sanitize_error_text(str(exc)),
            )

    spacy.require_cpu()
    return _load_or_fail(), "cpu"


def _validate_inputs(
    corpora: Sequence[CorpusName],
    processed_dir: Path,
    outputs_dir: Path,
) -> None:
    missing: list[str] = []
    for corpus in corpora:
        for suffix in ("texts", "passages", "rt"):
            p = processed_dir / f"{corpus}_{suffix}.parquet"
            if not p.is_file():
                missing.append(f"processed/{corpus}_{suffix}.parquet")
        for family in ("olmo2_7b", "olmo3_7b"):
            inf_p = outputs_dir / "inference" / family / "base" / f"{corpus}.parquet"
            if not inf_p.is_file():
                missing.append(f"inference/{family}/base/{corpus}.parquet")

    if missing:
        preview = ", ".join(missing[:6])
        more = f" (+{len(missing) - 6} more)" if len(missing) > 6 else ""
        raise FileNotFoundError(
            sanitize_error_text(f"Missing required inputs for prepare_linguistics: {preview}{more}")
        )


def _load_existing_manifest(manifest_path: Path) -> dict[str, Any]:
    if not manifest_path.is_file():
        return {}
    try:
        payload = json.loads(manifest_path.read_text(encoding="utf-8"))
        return payload if isinstance(payload, dict) else {}
    except Exception:
        return {}


def _is_cached_linguistics_valid(
    parquet_path: Path,
    manifest_entry: object,
) -> pd.DataFrame | None:
    if not parquet_path.is_file() or not isinstance(manifest_entry, dict):
        return None
    expected_sha = manifest_entry.get("sha256")
    expected_rows = manifest_entry.get("n_rows")
    if not isinstance(expected_sha, str) or not isinstance(expected_rows, int):
        return None
    if sha256_file(parquet_path) != expected_sha:
        return None
    df = pd.read_parquet(parquet_path)
    if len(df) != expected_rows or list(df.columns) != list(LINGUISTICS_COLUMNS):
        return None
    return df


def _build_parser(default_root: Path) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run WP3.3/WP4.3 spaCy trf pre-tagging and Natural Stories gold UD alignment."
    )
    parser.add_argument(
        "--corpora",
        nargs="+",
        choices=list(_ALL_CORPUS_CHOICES),
        default=list(OPEN_CORPORA),
        help="Corpora to annotate (default: all 4 open corpora).",
    )
    parser.add_argument(
        "--spacy-model",
        type=str,
        default="en_core_web_trf",
        help="spaCy model package name (default: en_core_web_trf).",
    )
    parser.add_argument(
        "--device",
        choices=["auto", "cuda", "cpu"],
        default="auto",
        help="Device mode with deterministic CUDA -> CPU fallback under auto (default: auto).",
    )
    parser.add_argument(
        "--project-root",
        type=Path,
        default=default_root,
        help="Project root used to compute double-blind relative manifest paths.",
    )
    parser.add_argument(
        "--processed-dir",
        type=Path,
        default=None,
        help="Processed Parquet directory (default: <project-root>/data/processed).",
    )
    parser.add_argument(
        "--raw-dir",
        type=Path,
        default=None,
        help="Raw corpora directory (default: <project-root>/data/raw).",
    )
    parser.add_argument(
        "--outputs-dir",
        type=Path,
        default=None,
        help="Outputs directory containing inference parquets (default: <project-root>/outputs).",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Re-download Natural Stories gold files and recompute all linguistics Parquets.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Annotate corpus linguistics, write summary CSV, and emit a double-blind SHA-256 manifest."""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    default_root = Path(__file__).resolve().parents[1]
    args = _build_parser(default_root).parse_args(argv)

    project_root = args.project_root.resolve()
    processed_dir = (args.processed_dir or (project_root / "data" / "processed")).resolve()
    raw_dir = (args.raw_dir or (project_root / "data" / "raw")).resolve()
    outputs_dir = (args.outputs_dir or (project_root / "outputs")).resolve()
    corpora: list[CorpusName] = [cast(CorpusName, c) for c in args.corpora]

    _validate_inputs(corpora, processed_dir, outputs_dir)

    gold_ns_dir: Path | None = None
    if "natural_stories" in corpora:
        gold_ns_dir = download_natural_stories_gold(raw_dir, force=args.force)

    manifest_path = processed_dir / "linguistics.manifest.json"
    prev_manifest = _load_existing_manifest(manifest_path)
    prev_corpora = (
        prev_manifest.get("corpora", {})
        if isinstance(prev_manifest.get("corpora"), dict)
        and prev_manifest.get("spacy_model") == args.spacy_model
        else {}
    )

    nlp: Any | None = None
    device_used: str = str(prev_manifest.get("device_used", args.device))
    ling_dfs: dict[CorpusName, pd.DataFrame] = {}
    corpus_manifest: dict[str, object] = {}

    for corpus in corpora:
        out_parquet = processed_dir / f"{corpus}_linguistics.parquet"
        cached_df = (
            None
            if args.force
            else _is_cached_linguistics_valid(out_parquet, prev_corpora.get(corpus))
        )
        if cached_df is not None:
            logger.info("Reusing SHA-256 verified %s", out_parquet.name)
            ling_dfs[corpus] = cached_df
            corpus_manifest[corpus] = dict(prev_corpora[corpus])
            continue

        if nlp is None:
            nlp, device_used = _load_spacy_pipeline(args.spacy_model, cast(DeviceMode, args.device))
            logger.info("Loaded spaCy model %s on device=%s", args.spacy_model, device_used)

        t0 = time.perf_counter()
        texts_df = pd.read_parquet(processed_dir / f"{corpus}_texts.parquet")
        passages_df = pd.read_parquet(processed_dir / f"{corpus}_passages.parquet")
        rt_df = pd.read_parquet(processed_dir / f"{corpus}_rt.parquet")
        inf_o2 = pd.read_parquet(
            outputs_dir / "inference" / "olmo2_7b" / "base" / f"{corpus}.parquet"
        )
        inf_o3 = pd.read_parquet(
            outputs_dir / "inference" / "olmo3_7b" / "base" / f"{corpus}.parquet"
        )

        ling_df = annotate_corpus_linguistics(
            corpus=corpus,
            texts_df=texts_df,
            passages_df=passages_df,
            rt_df=rt_df,
            base_olmo2_inf=inf_o2,
            base_olmo3_inf=inf_o3,
            nlp=nlp,
            gold_ns_dir=gold_ns_dir if corpus == "natural_stories" else None,
        )
        sha = _write_bytes_atomic(
            out_parquet,
            lambda tmp, _df=ling_df: _df.to_parquet(tmp, index=False),
        )
        elapsed = round(time.perf_counter() - t0, 4)

        n_valid = int(ling_df["freq_quartile"].notna().sum())
        align_ok_rate = (
            float(ling_df.loc[ling_df["freq_quartile"].notna(), "spacy_align_ok"].mean())
            if n_valid > 0
            else 0.0
        )
        ling_dfs[corpus] = ling_df
        corpus_manifest[corpus] = {
            "file": _safe_relpath(out_parquet, project_root, processed_dir),
            "sha256": sha,
            "n_rows": int(len(ling_df)),
            "n_valid_alpha": n_valid,
            "align_ok_rate": round(align_ok_rate, 6),
            "elapsed_sec": elapsed,
        }

    summary_path = outputs_dir / "diagnostics" / "linguistics_summary.csv"
    build_linguistics_summary(ling_dfs, summary_path)
    summary_sha = sha256_file(summary_path)

    manifest: dict[str, object] = {
        "spacy_model": args.spacy_model,
        "device_requested": args.device,
        "device_used": device_used,
        "created_utc": datetime.now(UTC).isoformat(),
        "corpora": corpus_manifest,
        "summary_csv": _safe_relpath(summary_path, project_root, outputs_dir),
        "summary_sha256": summary_sha,
    }
    if gold_ns_dir is not None:
        gold_files: dict[str, str] = {}
        for fname in ("stories-aligned.conllx", "parsed-natural-stories.xlsx"):
            fpath = gold_ns_dir / fname
            if fpath.is_file():
                gold_files[fname] = sha256_file(fpath)
        manifest["natural_stories_gold_ud"] = {
            "dir": _safe_relpath(gold_ns_dir, project_root, raw_dir),
            "sha256": gold_files,
        }

    _write_text_atomic(manifest_path, json.dumps(manifest, indent=2, sort_keys=False) + "\n")
    print(json.dumps(manifest, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
