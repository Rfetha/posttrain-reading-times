"""Stateless Modal GPU orchestrator reusing colab_worker and manifest verification."""

from __future__ import annotations

import logging
import os
import uuid
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, cast

import modal

from posttrain_rt.colab_runner import _resolve_local_hf_token, is_valid_manifest_output
from posttrain_rt.colab_worker import run_worker
from posttrain_rt.config import (
    T_GRID,
    CheckpointSpec,
    CorpusName,
    FamilyName,
    PromptMode,
    StageName,
)

logger = logging.getLogger(__name__)

ModalGpu = Literal["L4", "A100", "auto"]
MODAL_APP_NAME: str = "posttrain-rt-inference"
MODAL_VOLUME_NAME: str = "posttrain-rt-work"
MODAL_VOL_ROOT: str = "/vol"
MODAL_HF_CACHE_ROOT: str = "/tmp/hf_cache"
MODAL_STEP_TIMEOUT_SEC: int = 2400

app = modal.App(MODAL_APP_NAME)
WORK_VOLUME = modal.Volume.from_name(MODAL_VOLUME_NAME, create_if_missing=True)
MODAL_IMAGE = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install(
        "torch>=2.5.0",
        "transformers>=5.0.0,<6",
        "accelerate>=1.0.0",
        "huggingface_hub>=1.0.0",
        "numpy",
        "pandas",
        "pyarrow",
    )
    .env(
        {
            "HF_HOME": MODAL_HF_CACHE_ROOT,
            "HF_HUB_CACHE": f"{MODAL_HF_CACHE_ROOT}/hub",
        }
    )
    .add_local_python_source("posttrain_rt")
)


@dataclass(frozen=True)
class _ModalPlannedStep:
    """Internal specification pairing a remote volume task with its verified local targets."""

    prompt_mode: PromptMode
    corpus: CorpusName | None
    extract_val_logits: bool
    remote_rel_output_dir: str
    remote_rel_val_dir: str | None
    local_artifact: Path
    local_manifest: Path
    expected_corpus: str | None
    t_grid: tuple[float, ...] | None = None


def _execute_checkpoint_steps_on_volume(
    family: FamilyName,
    stage: StageName,
    steps: Sequence[dict[str, Any]],
    run_id: str,
) -> list[dict[str, Any]]:
    """Run all queued steps for one checkpoint inside a Modal container, reusing VRAM."""
    if not steps:
        return []

    WORK_VOLUME.reload()
    vol_root = Path(MODAL_VOL_ROOT)
    input_dir = vol_root / run_id / "inputs"
    val_texts_path = input_dir / "validation_subset.parquet"
    val_passages_path = input_dir / "validation_passages.parquet"
    hf_cache_dir = Path(MODAL_HF_CACHE_ROOT) / "hub"

    produced: list[dict[str, Any]] = []
    total = len(steps)
    for idx, step in enumerate(steps):
        prompt_mode = cast(PromptMode, step["prompt_mode"])
        corpus = cast(CorpusName | None, step.get("corpus"))
        do_val = bool(step.get("extract_val_logits", False))
        rel_out_dir = str(step["remote_rel_output_dir"])
        rel_val_dir = (
            str(step["remote_rel_val_dir"]) if step.get("remote_rel_val_dir") else None
        )
        raw_t_grid = step.get("t_grid")
        step_t_grid: tuple[float, ...] = (
            tuple(float(x) for x in raw_t_grid) if raw_t_grid is not None else T_GRID
        )
        is_final = idx == total - 1

        run_worker(
            family=family,
            stage=stage,
            prompt_mode=prompt_mode,
            corpus=corpus,
            input_dir=input_dir if corpus is not None else None,
            output_dir=(vol_root / rel_out_dir) if corpus is not None else None,
            t_grid=step_t_grid,
            extract_val_logits=do_val,
            val_texts_path=val_texts_path if do_val else None,
            val_passages_path=val_passages_path if do_val else None,
            val_output_dir=(vol_root / rel_val_dir) if (do_val and rel_val_dir) else None,
            reuse_model_cache=True,
            purge_hf_cache=is_final,
            hf_cache_dir=hf_cache_dir,
        )
        WORK_VOLUME.commit()

        if corpus is not None:
            produced.append(
                {
                    "artifact": f"{rel_out_dir}/{corpus}.parquet",
                    "manifest": f"{rel_out_dir}/{corpus}.manifest.json",
                    "prompt_mode": prompt_mode,
                    "corpus": corpus,
                    "is_val": False,
                }
            )
        if do_val and rel_val_dir is not None:
            produced.append(
                {
                    "artifact": f"{rel_val_dir}/val_logits.npz",
                    "manifest": f"{rel_val_dir}/val_logits.manifest.json",
                    "prompt_mode": prompt_mode,
                    "corpus": None,
                    "is_val": True,
                }
            )

    return produced


@app.function(
    image=MODAL_IMAGE,
    gpu=["L4", "A100"],
    volumes={MODAL_VOL_ROOT: WORK_VOLUME},
    timeout=MODAL_STEP_TIMEOUT_SEC,
)
def _modal_run_checkpoint_auto(
    family: FamilyName,
    stage: StageName,
    steps: list[dict[str, Any]],
    run_id: str,
) -> list[dict[str, Any]]:
    return _execute_checkpoint_steps_on_volume(family, stage, steps, run_id)


@app.function(
    image=MODAL_IMAGE,
    gpu="L4",
    volumes={MODAL_VOL_ROOT: WORK_VOLUME},
    timeout=MODAL_STEP_TIMEOUT_SEC,
)
def _modal_run_checkpoint_fixed(
    family: FamilyName,
    stage: StageName,
    steps: list[dict[str, Any]],
    run_id: str,
) -> list[dict[str, Any]]:
    return _execute_checkpoint_steps_on_volume(family, stage, steps, run_id)


def _resolve_remote_fn(gpu: ModalGpu, hf_token: str | None) -> Any:
    """Select auto-fallback or single-GPU Modal function and attach optional HF secret."""
    if gpu == "auto":
        fn: Any = _modal_run_checkpoint_auto
    elif gpu in ("L4", "A100"):
        fn = _modal_run_checkpoint_fixed.with_options(gpu=gpu)
    else:
        raise ValueError(f"Unsupported Modal GPU type: {gpu!r}")

    if hf_token:
        fn = fn.with_options(secrets=[modal.Secret.from_dict({"HF_TOKEN": hf_token})])
    return fn


def _download_volume_file(volume: Any, remote_rel_path: str, local_path: Path) -> None:
    """Stream a file from ``volume`` into a sibling ``.tmp`` file and atomically replace."""
    local_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = local_path.with_name(local_path.name + ".tmp")
    tmp_path.unlink(missing_ok=True)
    try:
        with tmp_path.open("wb") as fh:
            volume.read_file_into_fileobj(remote_rel_path, fh)
        os.replace(tmp_path, local_path)
    finally:
        tmp_path.unlink(missing_ok=True)


def _run_modal_plan(
    work_plan: list[tuple[CheckpointSpec, list[_ModalPlannedStep]]],
    required_inputs: Sequence[Path],
    *,
    run_id: str,
    gpu: ModalGpu,
) -> list[Path]:
    """Upload inputs to ``WORK_VOLUME``, execute per-checkpoint Modal jobs, and verify outputs."""
    if not work_plan:
        return []

    for req_path in required_inputs:
        if not req_path.is_file():
            raise FileNotFoundError(f"Required processed input missing: {req_path}")

    hf_token = _resolve_local_hf_token()
    remote_fn = _resolve_remote_fn(gpu, hf_token)
    produced_paths: list[Path] = []

    with modal.enable_output():
        # Why: detach keeps the Modal app (and remote jobs) alive if this client process dies;
        # artifacts stay on WORK_VOLUME until a later run downloads them.
        with app.run(detach=True):
            try:
                with WORK_VOLUME.batch_upload(force=True) as batch:
                    for input_path in required_inputs:
                        batch.put_file(str(input_path), f"{run_id}/inputs/{input_path.name}")

                for spec, planned_steps in work_plan:
                    step_payloads = [
                        {
                            "prompt_mode": s.prompt_mode,
                            "corpus": s.corpus,
                            "extract_val_logits": s.extract_val_logits,
                            "remote_rel_output_dir": s.remote_rel_output_dir,
                            "remote_rel_val_dir": s.remote_rel_val_dir,
                            **({"t_grid": list(s.t_grid)} if s.t_grid is not None else {}),
                        }
                        for s in planned_steps
                    ]
                    logger.info(
                        "Executing Modal checkpoint job: %s/%s (%d step(s), gpu=%s)",
                        spec.family,
                        spec.stage,
                        len(step_payloads),
                        gpu,
                    )
                    remote_fn.remote(spec.family, spec.stage, step_payloads, run_id)

                    for s in planned_steps:
                        if s.corpus is not None:
                            remote_art = f"{s.remote_rel_output_dir}/{s.corpus}.parquet"
                            remote_mf = f"{s.remote_rel_output_dir}/{s.corpus}.manifest.json"
                        elif s.extract_val_logits and s.remote_rel_val_dir is not None:
                            remote_art = f"{s.remote_rel_val_dir}/val_logits.npz"
                            remote_mf = f"{s.remote_rel_val_dir}/val_logits.manifest.json"
                        else:
                            continue

                        _download_volume_file(WORK_VOLUME, remote_art, s.local_artifact)
                        _download_volume_file(WORK_VOLUME, remote_mf, s.local_manifest)
                        if not is_valid_manifest_output(
                            s.local_artifact,
                            s.local_manifest,
                            s.prompt_mode,
                            expected_family=spec.family,
                            expected_stage=spec.stage,
                            expected_corpus=s.expected_corpus,
                            expected_t_grid=s.t_grid,
                        ):
                            raise RuntimeError(
                                "Downloaded Modal artifact failed integrity check: "
                                f"{s.local_artifact} / {s.local_manifest}"
                            )
                        logger.info(
                            "Verified Modal artifact for %s/%s (%s): %s",
                            spec.family,
                            spec.stage,
                            s.prompt_mode,
                            s.local_artifact.name,
                        )
                        produced_paths.append(s.local_artifact)
            finally:
                try:
                    WORK_VOLUME.remove_file(run_id, recursive=True)
                except Exception as exc:
                    logger.warning("Failed best-effort cleanup of Modal volume %s: %s", run_id, exc)

    return produced_paths


def run_modal_multi_mode_inference(
    specs: Sequence[CheckpointSpec],
    corpora: Sequence[CorpusName],
    mode_outputs: Sequence[tuple[PromptMode, Path]],
    *,
    processed_root: Path,
    project_root: Path,
    gpu: ModalGpu = "auto",
    force: bool = False,
) -> list[Path]:
    """Run multiple ``prompt_mode`` passes per checkpoint on Modal, reusing GPU VRAM."""
    del project_root
    run_id = f"run_{uuid.uuid4().hex[:12]}"
    work_plan: list[tuple[CheckpointSpec, list[_ModalPlannedStep]]] = []
    needed_corpora: list[CorpusName] = []

    for spec in specs:
        planned_steps: list[_ModalPlannedStep] = []
        for prompt_mode, mode_out_root in mode_outputs:
            inf_dir = mode_out_root / "inference" / spec.family / spec.stage
            for corpus in corpora:
                local_pq = inf_dir / f"{corpus}.parquet"
                local_mf = inf_dir / f"{corpus}.manifest.json"
                if not force and is_valid_manifest_output(
                    local_pq,
                    local_mf,
                    prompt_mode,
                    expected_family=spec.family,
                    expected_stage=spec.stage,
                    expected_corpus=corpus,
                ):
                    logger.info(
                        "Skipping valid cached output: %s/%s/%s (%s)",
                        spec.family,
                        spec.stage,
                        corpus,
                        prompt_mode,
                    )
                    continue
                if local_pq.exists() or local_mf.exists():
                    logger.warning(
                        "Re-running invalid/corrupt or mismatched output: %s/%s/%s (%s)",
                        spec.family,
                        spec.stage,
                        corpus,
                        prompt_mode,
                    )
                rel_out_dir = f"{run_id}/inference/{prompt_mode}/{spec.family}/{spec.stage}"
                planned_steps.append(
                    _ModalPlannedStep(
                        prompt_mode=prompt_mode,
                        corpus=corpus,
                        extract_val_logits=False,
                        remote_rel_output_dir=rel_out_dir,
                        remote_rel_val_dir=None,
                        local_artifact=local_pq,
                        local_manifest=local_mf,
                        expected_corpus=corpus,
                    )
                )
                if corpus not in needed_corpora:
                    needed_corpora.append(corpus)
        if planned_steps:
            work_plan.append((spec, planned_steps))

    if not work_plan:
        logger.info("All requested multi-mode artifacts are valid locally; skipping Modal run.")
        return []

    required_inputs: list[Path] = []
    for corpus in needed_corpora:
        required_inputs.append(processed_root / f"{corpus}_texts.parquet")
        required_inputs.append(processed_root / f"{corpus}_passages.parquet")

    return _run_modal_plan(work_plan, required_inputs, run_id=run_id, gpu=gpu)


def run_modal_inference(
    specs: Sequence[CheckpointSpec],
    corpora: Sequence[CorpusName],
    prompt_mode: PromptMode,
    processed_root: Path,
    outputs_root: Path,
    project_root: Path,
    gpu: ModalGpu = "auto",
    force: bool = False,
    extract_val_logits: bool = True,
) -> list[Path]:
    """Run checkpoint x corpus inference and val-logit extraction on Modal with resume."""
    del project_root
    run_id = f"run_{uuid.uuid4().hex[:12]}"
    work_plan: list[tuple[CheckpointSpec, list[_ModalPlannedStep]]] = []
    needed_corpora: list[CorpusName] = []
    any_val_needed = False

    for spec in specs:
        planned_steps: list[_ModalPlannedStep] = []
        inf_dir = outputs_root / "inference" / spec.family / spec.stage
        rel_inf_dir = f"{run_id}/inference/{spec.family}/{spec.stage}"
        for corpus in corpora:
            local_pq = inf_dir / f"{corpus}.parquet"
            local_mf = inf_dir / f"{corpus}.manifest.json"
            if not force and is_valid_manifest_output(
                local_pq,
                local_mf,
                prompt_mode,
                expected_family=spec.family,
                expected_stage=spec.stage,
                expected_corpus=corpus,
            ):
                logger.info(
                    "Skipping valid cached output: %s/%s/%s",
                    spec.family,
                    spec.stage,
                    corpus,
                )
                continue
            if local_pq.exists() or local_mf.exists():
                logger.warning(
                    "Re-running invalid/corrupt or mismatched output: %s/%s/%s",
                    spec.family,
                    spec.stage,
                    corpus,
                )
            planned_steps.append(
                _ModalPlannedStep(
                    prompt_mode=prompt_mode,
                    corpus=corpus,
                    extract_val_logits=False,
                    remote_rel_output_dir=rel_inf_dir,
                    remote_rel_val_dir=None,
                    local_artifact=local_pq,
                    local_manifest=local_mf,
                    expected_corpus=corpus,
                )
            )
            if corpus not in needed_corpora:
                needed_corpora.append(corpus)

        if extract_val_logits:
            val_dir = outputs_root / "validation_logits" / spec.family / spec.stage
            local_val_npz = val_dir / "val_logits.npz"
            local_val_mf = val_dir / "val_logits.manifest.json"
            if not force and is_valid_manifest_output(
                local_val_npz,
                local_val_mf,
                prompt_mode,
                expected_family=spec.family,
                expected_stage=spec.stage,
            ):
                logger.info("Skipping valid cached val_logits: %s/%s", spec.family, spec.stage)
            else:
                if local_val_npz.exists() or local_val_mf.exists():
                    logger.warning(
                        "Re-running invalid/corrupt or mismatched val_logits: %s/%s",
                        spec.family,
                        spec.stage,
                    )
                planned_steps.append(
                    _ModalPlannedStep(
                        prompt_mode=prompt_mode,
                        corpus=None,
                        extract_val_logits=True,
                        remote_rel_output_dir=rel_inf_dir,
                        remote_rel_val_dir=f"{run_id}/validation_logits/{spec.family}/{spec.stage}",
                        local_artifact=local_val_npz,
                        local_manifest=local_val_mf,
                        expected_corpus=None,
                    )
                )
                any_val_needed = True

        if planned_steps:
            work_plan.append((spec, planned_steps))

    if not work_plan:
        logger.info("All requested artifacts are already valid locally; skipping Modal run.")
        return []

    required_inputs: list[Path] = []
    for corpus in needed_corpora:
        required_inputs.append(processed_root / f"{corpus}_texts.parquet")
        required_inputs.append(processed_root / f"{corpus}_passages.parquet")
    if any_val_needed:
        required_inputs.append(processed_root / "validation_subset.parquet")
        required_inputs.append(processed_root / "validation_passages.parquet")

    return _run_modal_plan(work_plan, required_inputs, run_id=run_id, gpu=gpu)


def run_modal_tail_scan(
    targets: Sequence[tuple[CheckpointSpec, CorpusName, Literal["low", "high"], tuple[float, ...]]],
    processed_root: Path,
    outputs_root: Path,
    gpu: ModalGpu = "auto",
    force: bool = False,
) -> list[Path]:
    """Run targeted tail-temperature scoring on Modal for boundary-hitting targets."""
    if not targets:
        return []

    run_id = f"tail_{uuid.uuid4().hex[:12]}"
    prompt_mode: PromptMode = "raw"
    grouped: dict[tuple[FamilyName, StageName], tuple[CheckpointSpec, list[_ModalPlannedStep]]] = {}
    needed_corpora: list[CorpusName] = []

    for spec, corpus, side, t_grid in targets:
        if side not in ("low", "high"):
            raise ValueError(f"Unsupported tail scan side: {side!r}")
        normalized_grid = tuple(float(x) for x in t_grid)
        if not normalized_grid:
            raise ValueError(
                f"Tail scan target ({spec.family}/{spec.stage}/{corpus}/{side}) has empty t_grid."
            )

        tail_dir = outputs_root / "temperature" / "tail_scans" / spec.family / spec.stage
        local_pq = tail_dir / f"{corpus}_{side}.parquet"
        local_mf = tail_dir / f"{corpus}_{side}.manifest.json"

        if not force and is_valid_manifest_output(
            local_pq,
            local_mf,
            prompt_mode,
            expected_family=spec.family,
            expected_stage=spec.stage,
            expected_corpus=corpus,
            expected_t_grid=normalized_grid,
        ):
            logger.info(
                "Skipping valid cached tail scan: %s/%s/%s (%s)",
                spec.family,
                spec.stage,
                corpus,
                side,
            )
            continue
        if local_pq.exists() or local_mf.exists():
            logger.warning(
                "Re-running invalid/corrupt or mismatched tail scan: %s/%s/%s (%s)",
                spec.family,
                spec.stage,
                corpus,
                side,
            )

        rel_out_dir = f"{run_id}/tail_scans/{spec.family}/{spec.stage}/{side}"
        step = _ModalPlannedStep(
            prompt_mode=prompt_mode,
            corpus=corpus,
            extract_val_logits=False,
            remote_rel_output_dir=rel_out_dir,
            remote_rel_val_dir=None,
            local_artifact=local_pq,
            local_manifest=local_mf,
            expected_corpus=corpus,
            t_grid=normalized_grid,
        )
        key = (spec.family, spec.stage)
        if key not in grouped:
            grouped[key] = (spec, [])
        grouped[key][1].append(step)
        if corpus not in needed_corpora:
            needed_corpora.append(corpus)

    work_plan = list(grouped.values())
    if not work_plan:
        logger.info(
            "All requested tail scan artifacts are already valid locally; skipping Modal run."
        )
        return []

    required_inputs: list[Path] = []
    for corpus in needed_corpora:
        required_inputs.append(processed_root / f"{corpus}_texts.parquet")
        required_inputs.append(processed_root / f"{corpus}_passages.parquet")

    return _run_modal_plan(work_plan, required_inputs, run_id=run_id, gpu=gpu)

