"""Colab VM inference worker CLI for corpus scoring and validation logit extraction."""

from __future__ import annotations

import argparse
import gc
import json
import logging
import math
import os
import shutil
import time
from collections.abc import Callable, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import cast, get_args

import numpy as np
import pandas as pd
import torch
import transformers
from transformers import PreTrainedModel, PreTrainedTokenizerBase

from posttrain_rt.colab_runner import sha256_file
from posttrain_rt.config import (
    MAX_LEN,
    STRIDE,
    T_GRID,
    CheckpointSpec,
    CorpusName,
    FamilyName,
    PromptMode,
    StageName,
    get_checkpoint,
)
from posttrain_rt.inference import (
    extract_validation_logits,
    load_model_and_tokenizer,
    score_corpus,
)

logger = logging.getLogger(__name__)

def resolve_default_hf_cache_dir() -> Path:
    """Resolve the Hugging Face hub cache directory from environment or home default."""
    hf_hub_cache = os.environ.get("HF_HUB_CACHE", "").strip()
    if hf_hub_cache:
        return Path(hf_hub_cache).expanduser()
    hf_home = os.environ.get("HF_HOME", "").strip()
    if hf_home:
        return Path(hf_home).expanduser() / "hub"
    return Path.home() / ".cache" / "huggingface" / "hub"


DEFAULT_HF_CACHE_DIR: Path = resolve_default_hf_cache_dir()

_FAMILY_CHOICES: tuple[FamilyName, ...] = get_args(FamilyName)
_STAGE_CHOICES: tuple[StageName, ...] = ("base", "sft", "dpo", "rlvr")
_CORPUS_CHOICES: tuple[CorpusName, ...] = (
    "provo",
    "geco",
    "meco_en",
    "natural_stories",
    "dundee",
)
_PROMPT_MODE_CHOICES: tuple[PromptMode, ...] = ("raw", "minimal_chat")

_MODEL_CACHE: dict[str, tuple[PreTrainedModel, PreTrainedTokenizerBase]] = {}


def _write_atomic_via(target_path: Path, writer: Callable[[Path], object]) -> str:
    """Write ``target_path`` via a sibling ``.tmp`` file, ``os.replace``, and return its SHA-256."""
    target_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = target_path.with_name(target_path.name + ".tmp")
    tmp_path.unlink(missing_ok=True)
    try:
        writer(tmp_path)
        os.replace(tmp_path, target_path)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise
    return sha256_file(target_path)


def _write_json_atomic(payload: dict[str, object], target_path: Path) -> None:
    text = json.dumps(payload, indent=2, sort_keys=False) + "\n"
    _write_atomic_via(target_path, lambda tmp: tmp.write_text(text, encoding="utf-8"))


def _release_cached_models() -> None:
    _MODEL_CACHE.clear()
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def purge_hf_cache_dir(hf_cache_dir: Path | None = None) -> None:
    """Release loaded models/CUDA cache and remove HF ``hub`` and sibling ``xet`` caches."""
    _release_cached_models()
    hub_dir = hf_cache_dir if hf_cache_dir is not None else resolve_default_hf_cache_dir()
    for cache_dir in (hub_dir, hub_dir.parent / "xet"):
        try:
            exists = cache_dir.exists()
        except PermissionError:
            exists = False
        if exists:
            shutil.rmtree(cache_dir)


def _get_or_load_model(
    spec: CheckpointSpec,
    *,
    reuse_model_cache: bool,
) -> tuple[PreTrainedModel, PreTrainedTokenizerBase]:
    cached = _MODEL_CACHE.get(spec.repo_id)
    if cached is not None:
        return cached
    if _MODEL_CACHE:
        _release_cached_models()
    t0 = time.perf_counter()
    print(f"[worker] loading model {spec.repo_id} ...", flush=True)
    model, tokenizer = load_model_and_tokenizer(spec)
    print(
        f"[worker] loaded {spec.repo_id} in {time.perf_counter() - t0:.1f}s",
        flush=True,
    )
    if reuse_model_cache:
        _MODEL_CACHE[spec.repo_id] = (model, tokenizer)
    return model, tokenizer


def _collect_runtime_metadata(elapsed_sec: float) -> dict[str, object]:
    has_cuda = torch.cuda.is_available()
    peak_vram_gb = (
        round(float(torch.cuda.max_memory_allocated()) / (1024**3), 4) if has_cuda else 0.0
    )
    gpu_name = str(torch.cuda.get_device_name(0)) if has_cuda else "cpu"
    return {
        "elapsed_sec": round(elapsed_sec, 4),
        "peak_vram_gb": peak_vram_gb,
        "gpu_name": gpu_name,
        "torch_version": str(torch.__version__),
        "transformers_version": str(transformers.__version__),
        "created_utc": datetime.now(UTC).isoformat(),
    }


def _score_and_write_corpus(
    model: PreTrainedModel,
    tokenizer: PreTrainedTokenizerBase,
    spec: CheckpointSpec,
    corpus: CorpusName,
    prompt_mode: PromptMode,
    input_dir: Path,
    output_dir: Path,
    t_grid: Sequence[float] = T_GRID,
) -> Path:
    texts_df = pd.read_parquet(input_dir / f"{corpus}_texts.parquet")
    passages_df = pd.read_parquet(input_dir / f"{corpus}_passages.parquet")

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    t0 = time.perf_counter()
    scored_df = score_corpus(
        model=model,
        tokenizer=tokenizer,
        spec=spec,
        texts_df=texts_df,
        passages_df=passages_df,
        prompt_mode=prompt_mode,
        t_grid=t_grid,
        max_len=MAX_LEN,
        stride=STRIDE,
    )
    parquet_path = output_dir / f"{corpus}.parquet"
    artifact_sha = _write_atomic_via(
        parquet_path,
        lambda tmp: scored_df.to_parquet(tmp, index=False),
    )
    elapsed = time.perf_counter() - t0

    manifest: dict[str, object] = {
        "family": spec.family,
        "stage": spec.stage,
        "repo_id": spec.repo_id,
        "corpus": corpus,
        "prompt_mode": prompt_mode,
        "bos_token_id": spec.bos_token_id,
        "max_len": MAX_LEN,
        "stride": STRIDE,
        "t_grid": [float(x) for x in t_grid],
        "n_rows": int(len(scored_df)),
        "sha256": artifact_sha,
        **_collect_runtime_metadata(elapsed),
    }
    _write_json_atomic(manifest, output_dir / f"{corpus}.manifest.json")
    return parquet_path


def _extract_and_write_val_logits(
    model: PreTrainedModel,
    tokenizer: PreTrainedTokenizerBase,
    spec: CheckpointSpec,
    prompt_mode: PromptMode,
    val_texts_path: Path,
    val_passages_path: Path,
    val_output_dir: Path,
) -> Path:
    val_texts_df = pd.read_parquet(val_texts_path)
    val_passages_df = pd.read_parquet(val_passages_path)

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    t0 = time.perf_counter()
    arrays, meta = extract_validation_logits(
        model=model,
        tokenizer=tokenizer,
        spec=spec,
        val_texts_df=val_texts_df,
        val_passages_df=val_passages_df,
        prompt_mode=prompt_mode,
        max_len=MAX_LEN,
        stride=STRIDE,
    )
    max_err_val = meta["max_abs_err_bits"]
    if isinstance(max_err_val, (int, float, np.floating)) and not isinstance(max_err_val, bool):
        max_err = float(max_err_val)
    else:
        max_err = 0.0
    mean_err_val = meta["mean_abs_err_bits"]
    if isinstance(mean_err_val, (int, float, np.floating)) and not isinstance(mean_err_val, bool):
        mean_err = float(mean_err_val)
    else:
        mean_err = 0.0
    if not math.isfinite(max_err) or max_err >= 2e-2:
        logger.warning(
            "Validation float16 roundtrip error %.5f bits exceeds 2e-2 threshold for %s/%s.",
            max_err,
            spec.family,
            spec.stage,
        )

    npz_path = val_output_dir / "val_logits.npz"

    def _save_npz(tmp: Path) -> None:
        with tmp.open("wb") as fh:
            np.savez_compressed(
                fh,
                logits_f16=arrays["logits_f16"],
                target_ids=arrays["target_ids"],
                target_log_prob_f32=arrays["target_log_prob_f32"],
                corpus_idx=arrays["corpus_idx"],
                text_id_idx=arrays["text_id_idx"],
                word_id=arrays["word_id"],
            )

    artifact_sha = _write_atomic_via(npz_path, _save_npz)
    elapsed = time.perf_counter() - t0

    manifest: dict[str, object] = {
        "family": spec.family,
        "stage": spec.stage,
        "repo_id": spec.repo_id,
        "prompt_mode": prompt_mode,
        "bos_token_id": spec.bos_token_id,
        "max_len": MAX_LEN,
        "stride": STRIDE,
        "n_val_tokens": meta["n_val_tokens"],
        "corpus_names": meta["corpus_names"],
        "text_ids": meta["text_ids"],
        "max_abs_err_bits": max_err,
        "mean_abs_err_bits": mean_err,
        "sha256": artifact_sha,
        **_collect_runtime_metadata(elapsed),
    }
    _write_json_atomic(manifest, val_output_dir / "val_logits.manifest.json")
    return npz_path


def run_worker(
    *,
    family: FamilyName,
    stage: StageName,
    prompt_mode: PromptMode,
    corpus: CorpusName | None = None,
    input_dir: Path | None = None,
    output_dir: Path | None = None,
    t_grid: Sequence[float] = T_GRID,
    extract_val_logits: bool = False,
    val_texts_path: Path | None = None,
    val_passages_path: Path | None = None,
    val_output_dir: Path | None = None,
    purge_hf_cache: bool = False,
    reuse_model_cache: bool = False,
    hf_cache_dir: Path | None = None,
) -> list[Path]:
    """Load checkpoint, run requested corpus/validation passes, and optionally purge VM caches."""
    spec = get_checkpoint(family, stage)
    written: list[Path] = []
    model: PreTrainedModel | None = None
    tokenizer: PreTrainedTokenizerBase | None = None

    try:
        model, tokenizer = _get_or_load_model(spec, reuse_model_cache=reuse_model_cache)
        if corpus is not None:
            if input_dir is None or output_dir is None:
                raise ValueError("input_dir and output_dir are required when corpus is specified.")
            written.append(
                _score_and_write_corpus(
                    model=model,
                    tokenizer=tokenizer,
                    spec=spec,
                    corpus=corpus,
                    prompt_mode=prompt_mode,
                    input_dir=input_dir,
                    output_dir=output_dir,
                    t_grid=t_grid,
                )
            )

        if extract_val_logits:
            if val_texts_path is None or val_passages_path is None or val_output_dir is None:
                raise ValueError(
                    "val_texts_path, val_passages_path, and val_output_dir are required "
                    "when extract_val_logits is True."
                )
            written.append(
                _extract_and_write_val_logits(
                    model=model,
                    tokenizer=tokenizer,
                    spec=spec,
                    prompt_mode=prompt_mode,
                    val_texts_path=val_texts_path,
                    val_passages_path=val_passages_path,
                    val_output_dir=val_output_dir,
                )
            )
    finally:
        del model, tokenizer
        if purge_hf_cache:
            purge_hf_cache_dir(hf_cache_dir)
        elif not reuse_model_cache:
            _release_cached_models()

    return written


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Remote Colab worker for single-pass surprisal and validation logit extraction."
    )
    parser.add_argument("--family", choices=list(_FAMILY_CHOICES), required=True)
    parser.add_argument("--stage", choices=list(_STAGE_CHOICES), required=True)
    parser.add_argument("--corpus", choices=list(_CORPUS_CHOICES), default=None)
    parser.add_argument("--prompt-mode", choices=list(_PROMPT_MODE_CHOICES), required=True)
    parser.add_argument("--input-dir", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--extract-val-logits", action="store_true")
    parser.add_argument("--val-texts", type=Path, default=None)
    parser.add_argument("--val-passages", type=Path, default=None)
    parser.add_argument("--val-output-dir", type=Path, default=None)
    parser.add_argument("--purge-hf-cache", action="store_true")
    parser.add_argument("--reuse-model-cache", action="store_true")
    parser.add_argument("--hf-cache-dir", type=Path, default=None)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint for ``python -m posttrain_rt.colab_worker``."""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    parser = _build_parser()
    args = parser.parse_args(argv)

    if args.corpus is None and not args.extract_val_logits:
        parser.error("At least one of --corpus or --extract-val-logits must be provided.")
    if args.corpus is not None and (args.input_dir is None or args.output_dir is None):
        parser.error("--input-dir and --output-dir are required when --corpus is specified.")

    val_texts_path: Path | None = args.val_texts
    val_passages_path: Path | None = args.val_passages
    val_output_dir: Path | None = args.val_output_dir
    if args.extract_val_logits:
        if val_texts_path is None and args.input_dir is not None:
            val_texts_path = args.input_dir / "validation_subset.parquet"
        if val_passages_path is None and args.input_dir is not None:
            val_passages_path = args.input_dir / "validation_passages.parquet"
        if val_output_dir is None and args.output_dir is not None:
            val_output_dir = args.output_dir
        if val_texts_path is None or val_passages_path is None or val_output_dir is None:
            parser.error(
                "--extract-val-logits requires --val-texts, --val-passages, and "
                "--val-output-dir (or --input-dir/--output-dir defaults)."
            )

    run_worker(
        family=cast(FamilyName, args.family),
        stage=cast(StageName, args.stage),
        prompt_mode=cast(PromptMode, args.prompt_mode),
        corpus=cast(CorpusName | None, args.corpus),
        input_dir=args.input_dir,
        output_dir=args.output_dir,
        extract_val_logits=bool(args.extract_val_logits),
        val_texts_path=val_texts_path,
        val_passages_path=val_passages_path,
        val_output_dir=val_output_dir,
        purge_hf_cache=bool(args.purge_hf_cache),
        reuse_model_cache=bool(args.reuse_model_cache),
        hf_cache_dir=args.hf_cache_dir,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
