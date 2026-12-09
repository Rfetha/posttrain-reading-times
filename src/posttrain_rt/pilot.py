"""WP1.1 throughput pilot and WP1.4 chat-template sensitivity comparison."""

from __future__ import annotations

import json
import math
import os
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, Literal

import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr

from posttrain_rt.colab_runner import (
    DEFAULT_COLAB_BIN,
    run_remote_inference,
    run_remote_multi_mode_inference,
)
from posttrain_rt.config import (
    CheckpointSpec,
    CorpusName,
    FamilyName,
    PromptMode,
    StageName,
    get_checkpoint,
    relpath_clean,
)

PILOT_CORPUS: CorpusName = "provo"
BackendName = Literal["colab", "modal"]
PILOT_CHECKPOINT_KEYS: tuple[tuple[FamilyName, StageName], ...] = (
    ("olmo2_7b", "base"),
    ("olmo2_7b", "rlvr"),
    ("olmo3_7b", "base"),
    ("olmo3_7b", "rlvr"),
)
_REQUIRED_COMPARE_COLS: tuple[str, ...] = (
    "corpus",
    "text_id",
    "word_id",
    "n_subtokens",
    "surprisal_t1_00",
)


def _sanitize_json_value(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {k: _sanitize_json_value(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_sanitize_json_value(v) for v in value]
    if isinstance(value, np.floating):
        f_val = float(value)
        return f_val if math.isfinite(f_val) else None
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    return value


def dumps_strict_json(payload: Any) -> str:
    """Serialize ``payload`` to strict RFC 8259 JSON, converting NaN/Inf to ``null``."""
    return json.dumps(_sanitize_json_value(payload), indent=2, allow_nan=False)


def _write_text_atomic(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(path.name + ".tmp")
    tmp_path.unlink(missing_ok=True)
    try:
        tmp_path.write_text(text, encoding="utf-8")
        os.replace(tmp_path, path)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise


def _inference_artifact_path(
    outputs_root: Path,
    spec: CheckpointSpec,
    ext: str,
) -> Path:
    return outputs_root / "inference" / spec.family / spec.stage / f"{PILOT_CORPUS}.{ext}"


def _safe_relpath(path: Path, project_root: Path, outputs_root: Path) -> str:
    for root in (project_root, outputs_root):
        try:
            return relpath_clean(path, root)
        except ValueError:
            continue
    return path.name


def _safe_correlations(x: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    if len(x) < 2 or float(np.ptp(x)) == 0.0 or float(np.ptp(y)) == 0.0:
        return float("nan"), float("nan")
    p_res = pearsonr(x, y)
    s_res = spearmanr(x, y)
    return float(p_res.statistic), float(s_res.statistic)


def compare_prompt_modes(raw_df: pd.DataFrame, chat_df: pd.DataFrame) -> dict[str, float]:
    """Compare word-level ``raw`` vs ``minimal_chat`` surprisal outputs on aligned words."""
    for name, df in (("raw_df", raw_df), ("chat_df", chat_df)):
        missing = [col for col in _REQUIRED_COMPARE_COLS if col not in df.columns]
        if missing:
            raise ValueError(f"{name} missing required columns: {missing}")

    raw_sub = raw_df[list(_REQUIRED_COMPARE_COLS)].copy()
    chat_sub = chat_df[list(_REQUIRED_COMPARE_COLS)].copy()
    for sub in (raw_sub, chat_sub):
        sub["corpus"] = sub["corpus"].astype(str)
        sub["text_id"] = sub["text_id"].astype(str)
        sub["word_id"] = pd.to_numeric(sub["word_id"], errors="coerce")

    merged = pd.merge(
        raw_sub,
        chat_sub,
        on=["corpus", "text_id", "word_id"],
        how="inner",
        suffixes=("_raw", "_chat"),
        validate="one_to_one",
    )

    s_raw = merged["surprisal_t1_00_raw"].to_numpy(dtype=np.float64)
    s_chat = merged["surprisal_t1_00_chat"].to_numpy(dtype=np.float64)
    n_raw = merged["n_subtokens_raw"].to_numpy(dtype=np.float64)
    n_chat = merged["n_subtokens_chat"].to_numpy(dtype=np.float64)
    word_ids = merged["word_id"].to_numpy(dtype=np.float64)

    valid = (
        np.isfinite(s_raw)
        & np.isfinite(s_chat)
        & np.isfinite(n_raw)
        & np.isfinite(n_chat)
        & np.isfinite(word_ids)
        & (n_raw > 0.0)
        & (n_chat > 0.0)
    )
    s_raw = s_raw[valid]
    s_chat = s_chat[valid]
    n_raw = n_raw[valid]
    n_chat = n_chat[valid]
    word_ids = word_ids[valid]

    if len(s_raw) == 0:
        raise ValueError(
            "No aligned valid rows with positive n_subtokens and finite surprisal_t1_00."
        )

    pearson_r, spearman_r = _safe_correlations(s_raw, s_chat)
    diff = s_chat - s_raw
    first5_mask = word_ids < 5.0
    first5_mean_diff = float(np.mean(diff[first5_mask])) if np.any(first5_mask) else float("nan")

    return {
        "ppl_word_raw": float(2.0 ** float(np.mean(s_raw))),
        "ppl_word_chat": float(2.0 ** float(np.mean(s_chat))),
        "ppl_token_raw": float(2.0 ** float(np.sum(s_raw) / np.sum(n_raw))),
        "ppl_token_chat": float(2.0 ** float(np.sum(s_chat) / np.sum(n_chat))),
        "pearson_r": pearson_r,
        "spearman_r": spearman_r,
        "mean_surprisal_diff_bits": float(np.mean(diff)),
        "first5_mean_diff_bits": first5_mean_diff,
        "n_words": float(len(s_raw)),
    }


def _fmt_metric(value: float, fmt: str) -> str:
    if math.isnan(value):
        return "nan"
    return format(value, fmt)


def render_chat_pilot_markdown(results: Mapping[str, Mapping[str, float]]) -> str:
    """Render a double-blind Markdown comparison table for the WP1.4 human gate."""
    lines = [
        "# WP1.4 Chat-Template Pilot Comparison (Provo)",
        "",
        "| Checkpoint | n_words | PPL_word (raw) | PPL_word (chat) | PPL_tok (raw) "
        "| PPL_tok (chat) | Pearson r | Spearman r | Mean Diff (bits) | First-5 Diff (bits) |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for label, metrics in results.items():
        n_words = int(round(metrics["n_words"])) if not math.isnan(metrics["n_words"]) else 0
        row = (
            f"| {label} "
            f"| {n_words} "
            f"| {_fmt_metric(metrics['ppl_word_raw'], '.2f')} "
            f"| {_fmt_metric(metrics['ppl_word_chat'], '.2f')} "
            f"| {_fmt_metric(metrics['ppl_token_raw'], '.2f')} "
            f"| {_fmt_metric(metrics['ppl_token_chat'], '.2f')} "
            f"| {_fmt_metric(metrics['pearson_r'], '.4f')} "
            f"| {_fmt_metric(metrics['spearman_r'], '.4f')} "
            f"| {_fmt_metric(metrics['mean_surprisal_diff_bits'], '+.4f')} "
            f"| {_fmt_metric(metrics['first5_mean_diff_bits'], '+.4f')} |"
        )
        lines.append(row)

    lines.extend(
        [
            "",
            "## Gate Decision Notes",
            "",
            "- Base checkpoints (`*/base`) always use the `raw` BOS prefix internally; "
            "a `0.0000` bit difference confirms pipeline invariance.",
            "- Post-trained checkpoints (`*/rlvr`) measure the effect of wrapping passages "
            "in the `minimal_chat` template, with `First-5 Diff` isolating passage-onset drift.",
            "- After reviewing the table, lock the chosen `--prompt-mode` (`raw` or "
            "`minimal_chat`) for full WP2.1 inference "
            "(`scripts/run_inference.py --prompt-mode ...`).",
            "",
        ]
    )
    return "\n".join(lines)


def summarize_throughput(
    run_entries: Sequence[tuple[CheckpointSpec, PromptMode, Path]],
    *,
    gpu_requested: str,
    project_root: Path,
    outputs_root: Path,
) -> dict[str, Any]:
    """Aggregate runtime, VRAM, and throughput metrics from Provo manifest JSONs."""
    runs: list[dict[str, Any]] = []
    for spec, prompt_mode, run_outputs_root in run_entries:
        manifest_path = _inference_artifact_path(run_outputs_root, spec, "manifest.json")
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        elapsed_sec = float(manifest["elapsed_sec"])
        n_rows = int(manifest["n_rows"])
        peak_vram_gb = float(manifest["peak_vram_gb"])
        gpu_name = str(manifest["gpu_name"])
        words_per_sec = round(n_rows / elapsed_sec, 4) if elapsed_sec > 0.0 else 0.0
        runs.append(
            {
                "family": spec.family,
                "stage": spec.stage,
                "repo_id": str(manifest.get("repo_id", spec.repo_id)),
                "prompt_mode": prompt_mode,
                "gpu_name": gpu_name,
                "n_rows": n_rows,
                "elapsed_sec": round(elapsed_sec, 4),
                "peak_vram_gb": round(peak_vram_gb, 4),
                "words_per_sec": words_per_sec,
                "transformers_version": str(manifest.get("transformers_version", "")),
                "torch_version": str(manifest.get("torch_version", "")),
                "manifest_relpath": _safe_relpath(manifest_path, project_root, outputs_root),
            }
        )

    total_rows = sum(int(item["n_rows"]) for item in runs)
    total_elapsed = sum(float(item["elapsed_sec"]) for item in runs)
    max_peak_vram = max((float(item["peak_vram_gb"]) for item in runs), default=0.0)
    overall_wps = round(total_rows / total_elapsed, 4) if total_elapsed > 0.0 else 0.0
    gpu_names = sorted({str(item["gpu_name"]) for item in runs})

    return {
        "corpus": PILOT_CORPUS,
        "gpu_requested": gpu_requested,
        "n_runs": len(runs),
        "total_rows": total_rows,
        "total_elapsed_sec": round(total_elapsed, 4),
        "max_peak_vram_gb": round(max_peak_vram, 4),
        "words_per_sec": overall_wps,
        "gpu_names": gpu_names,
        "runs": runs,
    }


def run_pilot(
    processed_root: Path,
    outputs_root: Path,
    project_root: Path,
    *,
    gpu: Literal["L4", "A100", "auto"] = "L4",
    skip_chat_pilot: bool = False,
    force: bool = False,
    colab_bin: str = DEFAULT_COLAB_BIN,
    backend: BackendName = "colab",
) -> dict[str, Any]:
    """Execute WP1.1 throughput pilot and (optionally) WP1.4 chat-template comparison."""
    pilot_dir = outputs_root / "pilot"
    raw_outputs_root = pilot_dir / "runs" / "raw"
    chat_outputs_root = pilot_dir / "runs" / "minimal_chat"

    if backend not in ("colab", "modal"):
        raise ValueError(f"Unsupported backend: {backend!r}")

    primary_gpu: Literal["L4", "A100"] = "L4" if gpu == "auto" else gpu
    fallback_gpus: tuple[Literal["L4", "A100"], ...] = ("A100",) if gpu == "auto" else ()

    if skip_chat_pilot:
        pilot_specs = [get_checkpoint("olmo2_7b", "base")]
        modes_to_run: list[tuple[PromptMode, Path]] = [("raw", raw_outputs_root)]
        if backend == "modal":
            from posttrain_rt.modal_runner import run_modal_inference

            run_modal_inference(
                specs=pilot_specs,
                corpora=[PILOT_CORPUS],
                prompt_mode="raw",
                processed_root=processed_root,
                outputs_root=raw_outputs_root,
                project_root=project_root,
                gpu=gpu,
                force=force,
                extract_val_logits=False,
            )
        elif fallback_gpus:
            run_remote_inference(
                specs=pilot_specs,
                corpora=[PILOT_CORPUS],
                prompt_mode="raw",
                processed_root=processed_root,
                outputs_root=raw_outputs_root,
                project_root=project_root,
                gpu=primary_gpu,
                fallback_gpus=fallback_gpus,
                force=force,
                extract_val_logits=False,
                colab_bin=colab_bin,
            )
        else:
            run_remote_inference(
                specs=pilot_specs,
                corpora=[PILOT_CORPUS],
                prompt_mode="raw",
                processed_root=processed_root,
                outputs_root=raw_outputs_root,
                project_root=project_root,
                gpu=primary_gpu,
                force=force,
                extract_val_logits=False,
                colab_bin=colab_bin,
            )
    else:
        pilot_specs = [get_checkpoint(family, stage) for family, stage in PILOT_CHECKPOINT_KEYS]
        modes_to_run = [("raw", raw_outputs_root), ("minimal_chat", chat_outputs_root)]
        if backend == "modal":
            from posttrain_rt.modal_runner import run_modal_multi_mode_inference

            run_modal_multi_mode_inference(
                specs=pilot_specs,
                corpora=[PILOT_CORPUS],
                mode_outputs=modes_to_run,
                processed_root=processed_root,
                project_root=project_root,
                gpu=gpu,
                force=force,
            )
        else:
            run_remote_multi_mode_inference(
                specs=pilot_specs,
                corpora=[PILOT_CORPUS],
                mode_outputs=modes_to_run,
                processed_root=processed_root,
                project_root=project_root,
                gpu=primary_gpu,
                fallback_gpus=fallback_gpus,
                force=force,
                colab_bin=colab_bin,
            )

    run_entries: list[tuple[CheckpointSpec, PromptMode, Path]] = [
        (spec, prompt_mode, mode_outputs_root)
        for prompt_mode, mode_outputs_root in modes_to_run
        for spec in pilot_specs
    ]

    throughput_summary = summarize_throughput(
        run_entries,
        gpu_requested=gpu,
        project_root=project_root,
        outputs_root=outputs_root,
    )
    throughput_path = pilot_dir / "throughput_pilot.json"
    _write_text_atomic(throughput_path, dumps_strict_json(throughput_summary) + "\n")

    summary: dict[str, Any] = {
        "corpus": PILOT_CORPUS,
        "backend": backend,
        "gpu": gpu,
        "skip_chat_pilot": skip_chat_pilot,
        "throughput_pilot": _safe_relpath(throughput_path, project_root, outputs_root),
        "throughput_summary": {
            "n_runs": throughput_summary["n_runs"],
            "total_rows": throughput_summary["total_rows"],
            "total_elapsed_sec": throughput_summary["total_elapsed_sec"],
            "max_peak_vram_gb": throughput_summary["max_peak_vram_gb"],
            "words_per_sec": throughput_summary["words_per_sec"],
        },
    }

    if not skip_chat_pilot:
        chat_results: dict[str, dict[str, float]] = {}
        for spec in pilot_specs:
            raw_pq = _inference_artifact_path(raw_outputs_root, spec, "parquet")
            chat_pq = _inference_artifact_path(chat_outputs_root, spec, "parquet")
            raw_df = pd.read_parquet(raw_pq)
            chat_df = pd.read_parquet(chat_pq)
            chat_results[f"{spec.family}/{spec.stage}"] = compare_prompt_modes(raw_df, chat_df)

        chat_json_path = pilot_dir / "chat_template_pilot.json"
        chat_md_path = pilot_dir / "chat_template_pilot.md"
        _write_text_atomic(
            chat_json_path,
            dumps_strict_json({"corpus": PILOT_CORPUS, "results": chat_results}) + "\n",
        )
        _write_text_atomic(chat_md_path, render_chat_pilot_markdown(chat_results))

        summary["chat_template_pilot_json"] = _safe_relpath(
            chat_json_path, project_root, outputs_root
        )
        summary["chat_template_pilot_md"] = _safe_relpath(chat_md_path, project_root, outputs_root)
        summary["chat_results"] = chat_results

    return summary
