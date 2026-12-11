from __future__ import annotations

import importlib.util
import json
import logging
import shutil
import sys
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
import torch

from posttrain_rt import modal_runner
from posttrain_rt.colab_runner import sha256_file
from posttrain_rt.config import T_GRID, get_checkpoint
from posttrain_rt.corpora import reconstruct_passage_offsets


def _build_synthetic_corpus_tables(corpus: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    words = ["The", "cat", "sat", "quietly", "."]
    text_full, spans = reconstruct_passage_offsets(words)
    rows: list[dict[str, object]] = []
    for wid, (word, (cs, ce, ks, ke)) in enumerate(zip(words, spans, strict=True)):
        rows.append(
            {
                "corpus": corpus,
                "text_id": f"{corpus}_p0",
                "word_id": wid,
                "word": word,
                "word_clean": word.lower().strip("."),
                "char_start": cs,
                "char_end": ce,
                "core_start": ks,
                "core_end": ke,
            }
        )
    texts_df = pd.DataFrame(rows)
    passages_df = pd.DataFrame(
        [{"corpus": corpus, "text_id": f"{corpus}_p0", "text_full": text_full}]
    )
    return texts_df, passages_df


def _write_dummy_parquet_with_manifest(
    parquet_path: Path,
    manifest_path: Path,
    *,
    prompt_mode: str = "raw",
    corpus: str = "provo",
    family: str = "olmo2_7b",
    stage: str = "base",
) -> None:
    parquet_path.parent.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(
        {
            "corpus": [corpus, corpus],
            "text_id": ["t0", "t0"],
            "word_id": [0, 1],
            "word": ["Hello", "world"],
            "n_subtokens": np.array([1, 1], dtype=np.int16),
            "surprisal_t1_00": np.array([1.5, 2.5], dtype=np.float32),
        }
    )
    df.to_parquet(parquet_path, index=False)
    manifest = {
        "family": family,
        "stage": stage,
        "repo_id": get_checkpoint(family, stage).repo_id,  # type: ignore[arg-type]
        "corpus": corpus,
        "prompt_mode": prompt_mode,
        "bos_token_id": 100257,
        "max_len": 2048,
        "stride": 512,
        "t_grid": list(T_GRID),
        "n_rows": len(df),
        "sha256": sha256_file(parquet_path),
        "elapsed_sec": 0.12,
        "peak_vram_gb": 0.0,
        "gpu_name": "NVIDIA L4",
        "torch_version": torch.__version__,
        "transformers_version": "5.0.0",
        "created_utc": "2026-12-09T00:00:00+00:00",
    }
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")


def _write_dummy_val_logits_with_manifest(
    npz_path: Path,
    manifest_path: Path,
    *,
    prompt_mode: str = "raw",
    family: str = "olmo2_7b",
    stage: str = "base",
    max_abs_err_bits: float = 0.002,
) -> None:
    npz_path.parent.mkdir(parents=True, exist_ok=True)
    arrays = {
        "logits_f16": np.zeros((3, 32), dtype=np.float16),
        "target_ids": np.array([1, 2, 3], dtype=np.int32),
        "target_log_prob_f32": np.array([-3.0, -3.1, -3.2], dtype=np.float32),
        "corpus_idx": np.array([0, 0, 0], dtype=np.int16),
        "text_id_idx": np.array([0, 0, 0], dtype=np.int32),
        "word_id": np.array([0, 1, 2], dtype=np.int32),
    }
    with npz_path.open("wb") as fh:
        np.savez_compressed(fh, **arrays)
    manifest = {
        "family": family,
        "stage": stage,
        "repo_id": get_checkpoint(family, stage).repo_id,  # type: ignore[arg-type]
        "prompt_mode": prompt_mode,
        "bos_token_id": 100257,
        "max_len": 2048,
        "stride": 512,
        "n_val_tokens": 3,
        "corpus_names": ["provo"],
        "text_ids": ["provo_p0"],
        "max_abs_err_bits": max_abs_err_bits,
        "mean_abs_err_bits": 0.001,
        "sha256": sha256_file(npz_path),
        "elapsed_sec": 0.05,
        "peak_vram_gb": 0.0,
        "gpu_name": "NVIDIA L4",
        "torch_version": torch.__version__,
        "transformers_version": "5.0.0",
        "created_utc": "2026-12-09T00:00:00+00:00",
    }
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")


class _FakeModalVolume:
    """In-directory fake ``modal.Volume`` supporting batch_upload, reload, commit, read, remove."""

    def __init__(self, root: Path) -> None:
        self.root = root
        self.root.mkdir(parents=True, exist_ok=True)
        self.reloads: int = 0
        self.commits: int = 0
        self.removed_paths: list[tuple[str, bool]] = []

    @contextmanager
    def batch_upload(self, force: bool = False) -> Any:
        del force
        vol_root = self.root

        class _Batch:
            def put_file(self, local_file: str, remote_path: str) -> None:
                dest = vol_root / remote_path.lstrip("/")
                dest.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(local_file, dest)

        yield _Batch()

    def reload(self) -> None:
        self.reloads += 1

    def commit(self) -> None:
        self.commits += 1

    def read_file_into_fileobj(self, path: str, fileobj: Any) -> int:
        src = self.root / path.lstrip("/")
        data = src.read_bytes()
        fileobj.write(data)
        return len(data)

    def remove_file(self, path: str, recursive: bool = False) -> None:
        self.removed_paths.append((path, recursive))
        target = self.root / path.lstrip("/")
        if target.exists():
            if target.is_dir():
                shutil.rmtree(target)
            else:
                target.unlink()


class _FakeModalApp:
    def __init__(self) -> None:
        self.runs: int = 0
        self.detached: bool = False

    @contextmanager
    def run(self, *, detach: bool = False) -> Any:
        self.detached = detach
        self.runs += 1
        yield self


def _patch_modal_runtime(
    monkeypatch: pytest.MonkeyPatch,
    vol_root: Path,
    *,
    fail_on_call: int | None = None,
) -> tuple[_FakeModalApp, _FakeModalVolume, list[dict[str, Any]]]:
    fake_app = _FakeModalApp()
    fake_vol = _FakeModalVolume(vol_root)
    calls: list[dict[str, Any]] = []

    @contextmanager
    def _enable_output() -> Any:
        yield

    monkeypatch.setattr(modal_runner, "app", fake_app)
    monkeypatch.setattr(modal_runner, "WORK_VOLUME", fake_vol)
    monkeypatch.setattr(modal_runner.modal, "enable_output", _enable_output)

    class _FakeSecret:
        def __init__(self, env_dict: dict[str, Any]) -> None:
            self.env_dict = env_dict

    monkeypatch.setattr(
        modal_runner.modal.Secret,
        "from_dict",
        staticmethod(lambda env_dict: _FakeSecret(env_dict)),
    )

    class _FakeFn:
        def __init__(self, gpu_spec: Any, secrets: list[Any] | None = None) -> None:
            self.gpu_spec = gpu_spec
            self.secrets = list(secrets or [])

        def with_options(self, **kwargs: Any) -> _FakeFn:
            gpu_spec = kwargs.get("gpu", self.gpu_spec)
            secrets = kwargs.get("secrets", self.secrets)
            return _FakeFn(gpu_spec=gpu_spec, secrets=secrets)

        def remote(
            self,
            family: str,
            stage: str,
            steps: list[dict[str, Any]],
            run_id: str,
        ) -> list[dict[str, Any]]:
            call_idx = len(calls)
            calls.append(
                {
                    "family": family,
                    "stage": stage,
                    "steps": steps,
                    "run_id": run_id,
                    "gpu_spec": self.gpu_spec,
                    "secrets": self.secrets,
                }
            )
            if fail_on_call is not None and call_idx == fail_on_call:
                raise RuntimeError("Simulated Modal container failure")

            out: list[dict[str, Any]] = []
            for step in steps:
                pm = step["prompt_mode"]
                corpus = step.get("corpus")
                do_val = bool(step.get("extract_val_logits", False))
                rel_out = str(step["remote_rel_output_dir"])
                rel_val = step.get("remote_rel_val_dir")
                if corpus is not None:
                    _write_dummy_parquet_with_manifest(
                        fake_vol.root / rel_out / f"{corpus}.parquet",
                        fake_vol.root / rel_out / f"{corpus}.manifest.json",
                        prompt_mode=pm,
                        corpus=corpus,
                        family=family,
                        stage=stage,
                    )
                    out.append(
                        {
                            "artifact": f"{rel_out}/{corpus}.parquet",
                            "manifest": f"{rel_out}/{corpus}.manifest.json",
                        }
                    )
                if do_val and rel_val:
                    _write_dummy_val_logits_with_manifest(
                        fake_vol.root / str(rel_val) / "val_logits.npz",
                        fake_vol.root / str(rel_val) / "val_logits.manifest.json",
                        prompt_mode=pm,
                        family=family,
                        stage=stage,
                    )
                    out.append(
                        {
                            "artifact": f"{rel_val}/val_logits.npz",
                            "manifest": f"{rel_val}/val_logits.manifest.json",
                        }
                    )
            return out

    monkeypatch.setattr(modal_runner, "_modal_run_checkpoint_auto", _FakeFn(["L4", "A100"]))
    monkeypatch.setattr(modal_runner, "_modal_run_checkpoint_fixed", _FakeFn("L4"))
    return fake_app, fake_vol, calls


def test_modal_runner_skips_valid_cached_and_aborts_on_missing_inputs(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    project_root = tmp_path / "repo"
    processed_root = project_root / "data" / "processed"
    outputs_root = project_root / "outputs"
    processed_root.mkdir(parents=True)

    spec = get_checkpoint("olmo2_7b", "base")
    inf_dir = outputs_root / "inference" / spec.family / spec.stage
    _write_dummy_parquet_with_manifest(
        inf_dir / "provo.parquet",
        inf_dir / "provo.manifest.json",
        prompt_mode="raw",
        corpus="provo",
        family=spec.family,
        stage=spec.stage,
    )
    fake_app, _, calls = _patch_modal_runtime(monkeypatch, tmp_path / "vol")

    # All requested artifacts already valid -> never starts Modal app.
    produced = modal_runner.run_modal_inference(
        specs=[spec],
        corpora=["provo"],
        prompt_mode="raw",
        processed_root=processed_root,
        outputs_root=outputs_root,
        project_root=project_root,
        gpu="auto",
        extract_val_logits=False,
    )
    assert produced == []
    assert fake_app.runs == 0
    assert calls == []

    # Missing processed corpus input aborts before opening Modal app.
    with pytest.raises(FileNotFoundError, match="provo_texts.parquet"):
        modal_runner.run_modal_inference(
            specs=[spec],
            corpora=["provo"],
            prompt_mode="raw",
            processed_root=processed_root,
            outputs_root=outputs_root,
            project_root=project_root,
            gpu="L4",
            force=True,
            extract_val_logits=False,
        )
    assert fake_app.runs == 0


def test_modal_multi_mode_inference_executes_and_cleans_volume_on_error(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    project_root = tmp_path / "repo"
    processed_root = project_root / "data" / "processed"
    processed_root.mkdir(parents=True)
    t_df, p_df = _build_synthetic_corpus_tables("provo")
    t_df.to_parquet(processed_root / "provo_texts.parquet", index=False)
    p_df.to_parquet(processed_root / "provo_passages.parquet", index=False)

    raw_root = project_root / "outputs" / "pilot" / "runs" / "raw"
    chat_root = project_root / "outputs" / "pilot" / "runs" / "minimal_chat"
    fake_app, fake_vol, calls = _patch_modal_runtime(monkeypatch, tmp_path / "vol")
    monkeypatch.setenv("HF_TOKEN", "hf_super_secret_token")

    specs = [get_checkpoint("olmo2_7b", "base"), get_checkpoint("olmo3_7b", "rlvr")]
    produced = modal_runner.run_modal_multi_mode_inference(
        specs=specs,
        corpora=["provo"],
        mode_outputs=[("raw", raw_root), ("minimal_chat", chat_root)],
        processed_root=processed_root,
        project_root=project_root,
        gpu="auto",
    )

    assert fake_app.runs == 1
    assert fake_app.detached is True
    assert len(calls) == 2
    assert calls[0]["gpu_spec"] == ["L4", "A100"]
    assert len(calls[0]["secrets"]) == 1
    assert calls[0]["secrets"][0].env_dict == {"HF_TOKEN": "hf_super_secret_token"}
    assert [s["prompt_mode"] for s in calls[0]["steps"]] == ["raw", "minimal_chat"]
    assert len(produced) == 4
    assert (raw_root / "inference" / "olmo3_7b" / "rlvr" / "provo.parquet").is_file()
    assert (chat_root / "inference" / "olmo3_7b" / "rlvr" / "provo.parquet").is_file()
    # Volume run directory removed after completion.
    run_id = calls[0]["run_id"]
    assert (run_id, True) in fake_vol.removed_paths
    assert not (fake_vol.root / run_id).exists()

    # Volume cleanup also runs in finally when a checkpoint step fails.
    fake_app_err, fake_vol_err, err_calls = _patch_modal_runtime(
        monkeypatch, tmp_path / "vol_err", fail_on_call=0
    )
    with pytest.raises(RuntimeError, match="Simulated Modal container failure"):
        modal_runner.run_modal_multi_mode_inference(
            specs=specs,
            corpora=["provo"],
            mode_outputs=[("raw", raw_root), ("minimal_chat", chat_root)],
            processed_root=processed_root,
            project_root=project_root,
            gpu="A100",
            force=True,
        )
    assert fake_app_err.runs == 1
    assert err_calls[0]["gpu_spec"] == "A100"
    err_run_id = err_calls[0]["run_id"]
    assert (err_run_id, True) in fake_vol_err.removed_paths
    assert not (fake_vol_err.root / err_run_id).exists()


def test_modal_inference_validates_val_logits_and_resumes_corrupt(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    project_root = tmp_path / "repo"
    processed_root = project_root / "data" / "processed"
    outputs_root = project_root / "outputs"
    processed_root.mkdir(parents=True)
    for corpus in ("provo",):
        t_df, p_df = _build_synthetic_corpus_tables(corpus)
        t_df.to_parquet(processed_root / f"{corpus}_texts.parquet", index=False)
        p_df.to_parquet(processed_root / f"{corpus}_passages.parquet", index=False)
    vt_df, vp_df = _build_synthetic_corpus_tables("provo")
    vt_df.to_parquet(processed_root / "validation_subset.parquet", index=False)
    vp_df.to_parquet(processed_root / "validation_passages.parquet", index=False)

    spec = get_checkpoint("olmo2_7b", "base")
    inf_dir = outputs_root / "inference" / spec.family / spec.stage
    _write_dummy_parquet_with_manifest(
        inf_dir / "provo.parquet",
        inf_dir / "provo.manifest.json",
        prompt_mode="raw",
        corpus="provo",
        family=spec.family,
        stage=spec.stage,
    )
    # Write bad val_logits (error >= 2e-2) -> must trigger re-run of ONLY val_logits.
    val_dir = outputs_root / "validation_logits" / spec.family / spec.stage
    _write_dummy_val_logits_with_manifest(
        val_dir / "val_logits.npz",
        val_dir / "val_logits.manifest.json",
        prompt_mode="raw",
        family=spec.family,
        stage=spec.stage,
        max_abs_err_bits=0.05,
    )

    _, _, calls = _patch_modal_runtime(monkeypatch, tmp_path / "vol")
    monkeypatch.setenv("HF_TOKEN", "hf_secret_never_logged_xyz")

    with caplog.at_level(logging.INFO):
        produced = modal_runner.run_modal_inference(
            specs=[spec],
            corpora=["provo"],
            prompt_mode="raw",
            processed_root=processed_root,
            outputs_root=outputs_root,
            project_root=project_root,
            gpu="L4",
            extract_val_logits=True,
        )

    assert len(calls) == 1
    assert calls[0]["gpu_spec"] == "L4"
    assert len(calls[0]["steps"]) == 1
    assert calls[0]["steps"][0]["extract_val_logits"] is True
    assert calls[0]["steps"][0]["corpus"] is None
    assert produced == [val_dir / "val_logits.npz"]
    assert "hf_secret_never_logged_xyz" not in caplog.text


def test_execute_checkpoint_steps_on_volume_reuses_cache_and_purges_last_only(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    fake_vol = _FakeModalVolume(tmp_path / "vol")
    monkeypatch.setattr(modal_runner, "WORK_VOLUME", fake_vol)
    monkeypatch.setattr(modal_runner, "MODAL_VOL_ROOT", str(fake_vol.root))

    worker_calls: list[dict[str, Any]] = []

    def _fake_run_worker(**kwargs: Any) -> list[Path]:
        worker_calls.append(kwargs)
        corpus = kwargs.get("corpus")
        out_dir = kwargs.get("output_dir")
        val_dir = kwargs.get("val_output_dir")
        written: list[Path] = []
        if corpus is not None and out_dir is not None:
            pq = Path(out_dir) / f"{corpus}.parquet"
            mf = Path(out_dir) / f"{corpus}.manifest.json"
            _write_dummy_parquet_with_manifest(pq, mf, corpus=corpus, prompt_mode="raw")
            written.append(pq)
        if kwargs.get("extract_val_logits") and val_dir is not None:
            npz = Path(val_dir) / "val_logits.npz"
            mf = Path(val_dir) / "val_logits.manifest.json"
            _write_dummy_val_logits_with_manifest(npz, mf, prompt_mode="raw")
            written.append(npz)
        return written

    monkeypatch.setattr(modal_runner, "run_worker", _fake_run_worker)

    steps = [
        {
            "prompt_mode": "raw",
            "corpus": "provo",
            "extract_val_logits": False,
            "remote_rel_output_dir": "run1/inference/olmo2_7b/base",
            "remote_rel_val_dir": None,
        },
        {
            "prompt_mode": "raw",
            "corpus": None,
            "extract_val_logits": True,
            "remote_rel_output_dir": "run1/inference/olmo2_7b/base",
            "remote_rel_val_dir": "run1/validation_logits/olmo2_7b/base",
        },
    ]
    produced = modal_runner._execute_checkpoint_steps_on_volume(
        "olmo2_7b", "base", steps, "run1"
    )

    assert fake_vol.reloads == 1
    assert fake_vol.commits == 2
    assert len(worker_calls) == 2
    assert worker_calls[0]["reuse_model_cache"] is True
    assert worker_calls[0]["purge_hf_cache"] is False
    assert worker_calls[1]["reuse_model_cache"] is True
    assert worker_calls[1]["purge_hf_cache"] is True
    assert worker_calls[1]["hf_cache_dir"] == Path("/tmp/hf_cache/hub")
    assert len(produced) == 2


def test_run_inference_cli_dispatches_modal_backend(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    calls: list[dict[str, Any]] = []

    def _fake_modal_inference(**kwargs: Any) -> list[Path]:
        calls.append(kwargs)
        out = tmp_path / "repo" / "outputs" / "inference" / "olmo2_7b" / "base" / "provo.parquet"
        return [out]

    monkeypatch.setattr(modal_runner, "run_modal_inference", _fake_modal_inference)

    script_path = Path(__file__).resolve().parents[1] / "scripts" / "run_inference.py"
    spec = importlib.util.spec_from_file_location("run_inference_modal_cli", script_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules["run_inference_modal_cli"] = mod
    spec.loader.exec_module(mod)

    rc = mod.main(
        [
            "--backend",
            "modal",
            "--prompt-mode",
            "minimal_chat",
            "--family",
            "olmo2_7b",
            "--stage",
            "base",
            "--corpora",
            "provo",
            "--gpu",
            "auto",
            "--no-val-logits",
            "--project-root",
            str(tmp_path / "repo"),
        ]
    )
    assert rc == 0
    assert len(calls) == 1
    assert calls[0]["gpu"] == "auto"
    assert calls[0]["prompt_mode"] == "minimal_chat"
    assert calls[0]["extract_val_logits"] is False
    summary = json.loads(capsys.readouterr().out)
    assert summary["backend"] == "modal"
    assert summary["gpu"] == "auto"
    assert summary["produced_files"] == ["outputs/inference/olmo2_7b/base/provo.parquet"]
