from __future__ import annotations

import io
import json
import logging
import os
import signal
import subprocess
import tarfile
from contextlib import redirect_stdout
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
import torch
from transformers import BatchEncoding, Olmo2Config, Olmo2ForCausalLM

from posttrain_rt import colab_worker
from posttrain_rt.colab_runner import (
    ColabSession,
    is_valid_manifest_output,
    run_remote_inference,
    sha256_file,
)
from posttrain_rt.config import T_GRID, CheckpointSpec, get_checkpoint
from posttrain_rt.corpora import reconstruct_passage_offsets


class _TinyTestTokenizer:
    """Fast-tokenizer test double for tiny Olmo2 CPU inference in worker tests."""

    is_fast: bool = True

    def __init__(self, vocab_size: int = 256) -> None:
        self._vocab_size = vocab_size

    def _token_id(self, piece: str) -> int:
        acc = 17
        for ch in piece:
            acc = (acc * 131 + ord(ch)) % (self._vocab_size - 16)
        return 16 + acc

    def __call__(
        self,
        text: str,
        *,
        return_offsets_mapping: bool = False,
        add_special_tokens: bool = False,
    ) -> BatchEncoding:
        del add_special_tokens
        token_ids: list[int] = []
        offsets: list[tuple[int, int]] = []
        idx = 0
        n = len(text)
        while idx < n:
            start = idx
            if text[idx] == " " and idx + 1 < n and text[idx + 1] != " ":
                idx += 1
            if idx < n and text[idx] in ",.!?()":
                while idx < n and text[idx] in ",.!?()":
                    idx += 1
                offsets.append((start, idx))
                token_ids.append(self._token_id(text[start:idx]))
                continue
            while idx < n and text[idx] != " " and text[idx] not in ",.!?()":
                idx += 1
            if idx > start:
                offsets.append((start, idx))
                token_ids.append(self._token_id(text[start:idx]))
            else:
                idx += 1
        data: dict[str, Any] = {"input_ids": token_ids}
        if return_offsets_mapping:
            data["offset_mapping"] = offsets
        return BatchEncoding(data)


def _build_synthetic_corpus_tables(
    corpus: str,
) -> tuple[pd.DataFrame, pd.DataFrame]:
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
        "gpu_name": "cpu",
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
        "max_abs_err_bits": 0.002,
        "mean_abs_err_bits": 0.001,
        "sha256": sha256_file(npz_path),
        "elapsed_sec": 0.05,
        "peak_vram_gb": 0.0,
        "gpu_name": "cpu",
        "torch_version": torch.__version__,
        "transformers_version": "5.0.0",
        "created_utc": "2026-12-09T00:00:00+00:00",
    }
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")


def test_colab_session_always_stops_on_normal_exit_and_exception(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    recorded: list[list[str]] = []

    def fake_run(cmd: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        del kwargs
        recorded.append(list(cmd))
        if cmd[1] == "sessions":
            return subprocess.CompletedProcess(
                cmd,
                0,
                stdout="[orphan] ep123 | Hardware: L4 | Shape: Standard | Variant: GPU\n",
                stderr="",
            )
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    monkeypatch.setattr(subprocess, "run", fake_run)

    with caplog.at_level(logging.WARNING):
        with ColabSession(gpu="L4", session_name="f1-normal", colab_bin="/usr/bin/colab"):
            pass

    assert any("orphan" in rec.message.lower() for rec in caplog.records)
    assert recorded == [
        ["/usr/bin/colab", "sessions"],
        ["/usr/bin/colab", "new", "-s", "f1-normal", "--gpu", "L4"],
        ["/usr/bin/colab", "stop", "-s", "f1-normal"],
    ]

    recorded.clear()
    with pytest.raises(RuntimeError, match="boom"):
        with ColabSession(gpu="A100", session_name="f1-err", colab_bin="/usr/bin/colab"):
            raise RuntimeError("boom")

    assert recorded == [
        ["/usr/bin/colab", "sessions"],
        ["/usr/bin/colab", "new", "-s", "f1-err", "--gpu", "A100"],
        ["/usr/bin/colab", "stop", "-s", "f1-err"],
    ]


def test_colab_session_stops_on_sigterm(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    recorded: list[list[str]] = []

    def fake_run(cmd: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        del kwargs
        recorded.append(list(cmd))
        if cmd[1] == "sessions":
            return subprocess.CompletedProcess(
                cmd, 0, stdout="[colab] No active sessions found on server.\n", stderr=""
            )
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    monkeypatch.setattr(subprocess, "run", fake_run)

    orig_sigint = signal.getsignal(signal.SIGINT)
    orig_sigterm = signal.getsignal(signal.SIGTERM)

    with caplog.at_level(logging.WARNING):
        with pytest.raises(SystemExit):
            with ColabSession(gpu="L4", session_name="f1-sigterm", colab_bin="/usr/bin/colab"):
                os.kill(os.getpid(), signal.SIGTERM)

    assert not caplog.records
    assert signal.getsignal(signal.SIGINT) is orig_sigint
    assert signal.getsignal(signal.SIGTERM) is orig_sigterm
    stop_calls = [cmd for cmd in recorded if cmd[1] == "stop"]
    assert stop_calls == [["/usr/bin/colab", "stop", "-s", "f1-sigterm"]]


def test_colab_session_orphan_warning_ignores_colab_status_and_flags_real_sessions(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    sessions_stdout = "[colab] No active sessions found on server.\n"

    def fake_run(cmd: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        del kwargs
        if cmd[1] == "sessions":
            return subprocess.CompletedProcess(cmd, 0, stdout=sessions_stdout, stderr="")
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    monkeypatch.setattr(subprocess, "run", fake_run)

    with caplog.at_level(logging.WARNING):
        with ColabSession(gpu="L4", session_name="f1-clean", colab_bin="/usr/bin/colab"):
            pass
    assert not caplog.records

    caplog.clear()
    sessions_stdout = (
        "[colab] Refreshing state...\n"
        "[?] ep-orphan | Hardware: T4 | Shape: Standard | Variant: GPU\n"
    )
    with caplog.at_level(logging.WARNING):
        with ColabSession(gpu="L4", session_name="f1-orphan", colab_bin="/usr/bin/colab"):
            pass
    assert len(caplog.records) == 1
    assert "orphan" in caplog.records[0].message.lower()
    assert "ep-orphan" in caplog.records[0].message
    assert "[colab]" not in caplog.records[0].message


def test_colab_session_upload_dir_packages_tarball_and_ensure_olmo3_installs_when_missing(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    pkg_dir = tmp_path / "src" / "posttrain_rt"
    pkg_dir.mkdir(parents=True)
    (pkg_dir / "__init__.py").write_text('__version__ = "0.1.0"\n', encoding="utf-8")
    (pkg_dir / "config.py").write_text("BOS_TOKEN_ID = 100257\n", encoding="utf-8")
    pycache = pkg_dir / "__pycache__"
    pycache.mkdir()
    (pycache / "config.cpython-312.pyc").write_bytes(b"pyc")

    recorded: list[tuple[list[str], str | None]] = []
    olmo3_state = {"installed": False}
    uploaded_tar_members: list[str] = []

    def fake_run(cmd: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        stdin_text = kwargs.get("input")
        recorded.append((list(cmd), stdin_text))
        sub = cmd[1]
        if sub == "sessions":
            return subprocess.CompletedProcess(
                cmd, 0, stdout="[colab] No active sessions found on server.\n", stderr=""
            )
        if sub == "upload":
            local_archive = Path(cmd[4])
            assert local_archive.exists()
            with tarfile.open(local_archive, "r:gz") as tf:
                uploaded_tar_members.extend(tf.getnames())
            return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")
        if sub == "exec":
            assert stdin_text is not None
            if "Olmo3ForCausalLM" in stdin_text and not olmo3_state["installed"]:
                raise subprocess.CalledProcessError(returncode=2, cmd=cmd, output="", stderr="")
            return subprocess.CompletedProcess(cmd, 0, stdout="OK\n", stderr="")
        if sub == "install":
            olmo3_state["installed"] = True
            return subprocess.CompletedProcess(cmd, 0, stdout="Installed\n", stderr="")
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    monkeypatch.setattr(subprocess, "run", fake_run)

    with ColabSession(gpu="L4", session_name="f1-pkg", colab_bin="/usr/bin/colab") as session:
        session.ensure_olmo3_support()
        # Second check should NOT invoke colab install again.
        session.ensure_olmo3_support()
        session.upload(pkg_dir, "/content/f1_work/code")

    install_calls = [cmd for cmd, _ in recorded if cmd[1] == "install"]
    assert len(install_calls) == 1
    assert install_calls[0] == [
        "/usr/bin/colab",
        "install",
        "-s",
        "f1-pkg",
        "transformers>=5.0.0,<6",
        "accelerate",
        "pyarrow",
    ]
    assert "posttrain_rt/__init__.py" in uploaded_tar_members
    assert "posttrain_rt/config.py" in uploaded_tar_members
    assert all("__pycache__" not in name for name in uploaded_tar_members)
    exec_bodies = [stdin or "" for cmd, stdin in recorded if cmd[1] == "exec"]
    assert any("tarfile" in body and "/content/f1_work/code" in body for body in exec_bodies)


def test_is_valid_manifest_output_detects_corruption_and_prompt_mismatch(
    tmp_path: Path,
) -> None:
    pq_path = tmp_path / "inference" / "olmo2_7b" / "base" / "provo.parquet"
    mf_path = tmp_path / "inference" / "olmo2_7b" / "base" / "provo.manifest.json"
    _write_dummy_parquet_with_manifest(pq_path, mf_path, prompt_mode="raw")

    manifest_text = mf_path.read_text(encoding="utf-8")
    assert "/home/" not in manifest_text
    assert Path.home().name not in manifest_text
    assert is_valid_manifest_output(pq_path, mf_path, "raw") is True
    assert is_valid_manifest_output(pq_path, mf_path, "minimal_chat") is False

    # Mutate 1 byte of the Parquet file -> SHA-256 mismatch
    raw_bytes = bytearray(pq_path.read_bytes())
    raw_bytes[len(raw_bytes) // 2] ^= 0x01
    pq_path.write_bytes(bytes(raw_bytes))
    assert is_valid_manifest_output(pq_path, mf_path, "raw") is False

    # Rewrite valid Parquet, keep matching SHA-256, but tamper n_rows in manifest -> must fail
    _write_dummy_parquet_with_manifest(pq_path, mf_path, prompt_mode="raw")
    tampered = json.loads(mf_path.read_text(encoding="utf-8"))
    tampered["n_rows"] = 999
    mf_path.write_text(json.dumps(tampered), encoding="utf-8")
    assert is_valid_manifest_output(pq_path, mf_path, "raw") is False

    # Invalid JSON manifest -> False
    mf_path.write_text("{not-json", encoding="utf-8")
    assert is_valid_manifest_output(pq_path, mf_path, "raw") is False

    # Also validate .npz + val_logits.manifest.json
    npz_path = tmp_path / "validation_logits" / "olmo2_7b" / "base" / "val_logits.npz"
    val_mf_path = tmp_path / "validation_logits" / "olmo2_7b" / "base" / "val_logits.manifest.json"
    _write_dummy_val_logits_with_manifest(npz_path, val_mf_path, prompt_mode="raw")
    assert is_valid_manifest_output(npz_path, val_mf_path, "raw") is True
    assert is_valid_manifest_output(npz_path, val_mf_path, "minimal_chat") is False
    assert (
        is_valid_manifest_output(npz_path, val_mf_path, "raw", expected_family="olmo3_7b")
        is False
    )
    tampered_val = json.loads(val_mf_path.read_text(encoding="utf-8"))
    tampered_val["n_val_tokens"] = 999
    val_mf_path.write_text(json.dumps(tampered_val), encoding="utf-8")
    assert is_valid_manifest_output(npz_path, val_mf_path, "raw") is False

    _write_dummy_val_logits_with_manifest(npz_path, val_mf_path, prompt_mode="raw")
    npz_bytes = bytearray(npz_path.read_bytes())
    npz_bytes[10] ^= 0xFF
    npz_path.write_bytes(bytes(npz_bytes))
    assert is_valid_manifest_output(npz_path, val_mf_path, "raw") is False


def test_colab_worker_cli_writes_atomic_outputs_manifests_and_purges_cache(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    input_dir = tmp_path / "inputs"
    input_dir.mkdir()
    texts_df, passages_df = _build_synthetic_corpus_tables("provo")
    texts_df.to_parquet(input_dir / "provo_texts.parquet", index=False)
    passages_df.to_parquet(input_dir / "provo_passages.parquet", index=False)
    val_texts_path = input_dir / "validation_subset.parquet"
    val_passages_path = input_dir / "validation_passages.parquet"
    texts_df.to_parquet(val_texts_path, index=False)
    passages_df.to_parquet(val_passages_path, index=False)

    out_dir = tmp_path / "outputs" / "inference" / "olmo2_7b" / "base"
    val_out_dir = tmp_path / "outputs" / "validation_logits" / "olmo2_7b" / "base"
    fake_hf_cache = tmp_path / "hf_cache" / "hub"
    blob = fake_hf_cache / "models--allenai--OLMo-2-1124-7B" / "snapshots" / "abc" / "model.bin"
    blob.parent.mkdir(parents=True)
    blob.write_bytes(b"weights")

    torch.manual_seed(0)
    cfg = Olmo2Config(
        vocab_size=100352,
        hidden_size=8,
        intermediate_size=16,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=2,
        max_position_embeddings=256,
        bos_token_id=100257,
        eos_token_id=100257,
        pad_token_id=0,
    )
    model = Olmo2ForCausalLM(cfg).eval()
    tokenizer = _TinyTestTokenizer(vocab_size=256)

    def fake_loader(spec: CheckpointSpec, **kwargs: Any) -> tuple[Any, Any]:
        del kwargs
        assert spec.repo_id == "allenai/OLMo-2-1124-7B"
        return model, tokenizer

    monkeypatch.setattr(colab_worker, "load_model_and_tokenizer", fake_loader)

    rc = colab_worker.main(
        [
            "--family",
            "olmo2_7b",
            "--stage",
            "base",
            "--corpus",
            "provo",
            "--prompt-mode",
            "raw",
            "--input-dir",
            str(input_dir),
            "--output-dir",
            str(out_dir),
            "--extract-val-logits",
            "--val-texts",
            str(val_texts_path),
            "--val-passages",
            str(val_passages_path),
            "--val-output-dir",
            str(val_out_dir),
            "--purge-hf-cache",
            "--hf-cache-dir",
            str(fake_hf_cache),
        ]
    )
    assert rc == 0

    pq_path = out_dir / "provo.parquet"
    mf_path = out_dir / "provo.manifest.json"
    npz_path = val_out_dir / "val_logits.npz"
    val_mf_path = val_out_dir / "val_logits.manifest.json"

    assert pq_path.is_file()
    assert mf_path.is_file()
    assert npz_path.is_file()
    assert val_mf_path.is_file()
    assert not list(out_dir.glob("*.tmp"))
    assert not list(val_out_dir.glob("*.tmp"))
    assert not fake_hf_cache.exists()

    mf_text = mf_path.read_text(encoding="utf-8")
    val_mf_text = val_mf_path.read_text(encoding="utf-8")
    assert "/home/" not in mf_text and Path.home().name not in mf_text
    assert "/home/" not in val_mf_text and Path.home().name not in val_mf_text

    mf = json.loads(mf_text)
    expected_corpus_keys = {
        "family",
        "stage",
        "repo_id",
        "corpus",
        "prompt_mode",
        "bos_token_id",
        "max_len",
        "stride",
        "t_grid",
        "n_rows",
        "sha256",
        "elapsed_sec",
        "peak_vram_gb",
        "gpu_name",
        "torch_version",
        "transformers_version",
        "created_utc",
    }
    assert expected_corpus_keys.issubset(mf.keys())
    assert mf["n_rows"] == len(texts_df)
    assert is_valid_manifest_output(pq_path, mf_path, "raw") is True

    val_mf = json.loads(val_mf_text)
    expected_val_keys = {
        "family",
        "stage",
        "repo_id",
        "prompt_mode",
        "bos_token_id",
        "max_len",
        "stride",
        "n_val_tokens",
        "corpus_names",
        "text_ids",
        "max_abs_err_bits",
        "mean_abs_err_bits",
        "sha256",
        "elapsed_sec",
        "peak_vram_gb",
        "gpu_name",
        "torch_version",
        "transformers_version",
        "created_utc",
    }
    assert expected_val_keys.issubset(val_mf.keys())
    assert val_mf["max_abs_err_bits"] < 2e-2
    assert is_valid_manifest_output(npz_path, val_mf_path, "raw") is True


def test_run_remote_inference_resumes_valid_and_reruns_corrupt_and_purges_cache(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    project_root = tmp_path / "repo"
    pkg_dir = project_root / "src" / "posttrain_rt"
    pkg_dir.mkdir(parents=True)
    (pkg_dir / "__init__.py").write_text('__version__ = "0.1.0"\n', encoding="utf-8")

    processed_root = project_root / "data" / "processed"
    processed_root.mkdir(parents=True)
    outputs_root = project_root / "outputs"

    for corpus in ("provo", "geco"):
        t_df, p_df = _build_synthetic_corpus_tables(corpus)
        t_df.to_parquet(processed_root / f"{corpus}_texts.parquet", index=False)
        p_df.to_parquet(processed_root / f"{corpus}_passages.parquet", index=False)
    vt_df, vp_df = _build_synthetic_corpus_tables("provo")
    vt_df.to_parquet(processed_root / "validation_subset.parquet", index=False)
    vp_df.to_parquet(processed_root / "validation_passages.parquet", index=False)

    inf_dir = outputs_root / "inference" / "olmo2_7b" / "base"
    # Valid provo pair -> must be skipped
    _write_dummy_parquet_with_manifest(
        inf_dir / "provo.parquet",
        inf_dir / "provo.manifest.json",
        prompt_mode="raw",
        corpus="provo",
    )
    # Corrupt geco pair -> must be re-run
    _write_dummy_parquet_with_manifest(
        inf_dir / "geco.parquet", inf_dir / "geco.manifest.json", prompt_mode="raw", corpus="geco"
    )
    corrupted = bytearray((inf_dir / "geco.parquet").read_bytes())
    corrupted[5] ^= 0xFF
    (inf_dir / "geco.parquet").write_bytes(bytes(corrupted))

    events: list[tuple[str, Any]] = []
    stage_dir = tmp_path / "remote_stage"
    stage_dir.mkdir()

    class FakeColabSession:
        def __init__(self, gpu: str = "L4", colab_bin: str = "colab", **kwargs: Any) -> None:
            del kwargs
            events.append(("init", (gpu, colab_bin)))

        def __enter__(self) -> FakeColabSession:
            events.append(("enter", None))
            return self

        def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
            del exc_type, exc, tb
            events.append(("exit", None))

        def ensure_olmo3_support(self) -> None:
            events.append(("ensure_olmo3", None))

        def upload(self, local_path: Path, remote_path: str) -> None:
            events.append(("upload", (local_path.name, remote_path)))

        def exec_code(
            self,
            code: str,
            timeout: float = 0.0,
            env: dict[str, str] | None = None,
        ) -> subprocess.CompletedProcess[str]:
            del env
            del timeout
            events.append(("exec_code", code))
            if "geco" in code and "--corpus" in code:
                _write_dummy_parquet_with_manifest(
                    stage_dir / "geco.parquet",
                    stage_dir / "geco.manifest.json",
                    prompt_mode="raw",
                    corpus="geco",
                )
            if "--extract-val-logits" in code:
                _write_dummy_val_logits_with_manifest(
                    stage_dir / "val_logits.npz",
                    stage_dir / "val_logits.manifest.json",
                    prompt_mode="raw",
                )
            return subprocess.CompletedProcess(["colab", "exec"], 0, stdout="", stderr="")

        def download(
            self,
            remote_path: str,
            local_path: Path,
            *,
            chunked: bool = False,
            chunk_size_bytes: int = 24 * 1024 * 1024,
        ) -> None:
            del chunk_size_bytes
            events.append(("download", (remote_path, local_path, chunked)))
            local_path.parent.mkdir(parents=True, exist_ok=True)
            name = Path(remote_path).name
            local_path.write_bytes((stage_dir / name).read_bytes())

    monkeypatch.setattr("posttrain_rt.colab_runner.ColabSession", FakeColabSession)

    spec = get_checkpoint("olmo2_7b", "base")
    produced = run_remote_inference(
        specs=[spec],
        corpora=["provo", "geco"],
        prompt_mode="raw",
        processed_root=processed_root,
        outputs_root=outputs_root,
        project_root=project_root,
        gpu="L4",
        force=False,
        extract_val_logits=True,
    )

    assert inf_dir / "geco.parquet" in produced
    assert outputs_root / "validation_logits" / "olmo2_7b" / "base" / "val_logits.npz" in produced
    assert inf_dir / "provo.parquet" not in produced

    exec_codes = [payload for kind, payload in events if kind == "exec_code"]
    worker_calls = [c for c in exec_codes if "colab_worker" in c]
    assert len(worker_calls) == 2
    assert not any("provo" in c and "--corpus" in c for c in worker_calls)
    assert "--corpus" in worker_calls[0] and "geco" in worker_calls[0]
    assert "--purge-hf-cache" not in worker_calls[0]
    assert "--extract-val-logits" in worker_calls[1]
    assert "--purge-hf-cache" in worker_calls[1]

    # Verify geco was downloaded IMMEDIATELY after geco execution, BEFORE val_logits execution
    geco_exec_idx = next(
        i for i, (k, p) in enumerate(events) if k == "exec_code" and "'geco'" in p
    )
    geco_dl_idx = next(
        i
        for i, (k, p) in enumerate(events)
        if k == "download" and p[0].endswith("geco.parquet")
    )
    assert events[geco_dl_idx][1][2] is False
    val_dl_idx = next(
        i
        for i, (k, p) in enumerate(events)
        if k == "download" and p[0].endswith("val_logits.npz")
    )
    assert events[val_dl_idx][1][2] is True
    val_exec_idx = next(
        i for i, (k, p) in enumerate(events) if k == "exec_code" and "--extract-val-logits" in p
    )
    assert geco_exec_idx < geco_dl_idx < val_exec_idx

    # Re-running with all valid outputs must NOT start a ColabSession at all
    events.clear()
    produced_noop = run_remote_inference(
        specs=[spec],
        corpora=["provo", "geco"],
        prompt_mode="raw",
        processed_root=processed_root,
        outputs_root=outputs_root,
        project_root=project_root,
        gpu="L4",
        force=False,
        extract_val_logits=True,
    )
    assert produced_noop == []
    assert events == []


def test_run_inference_cli_dispatches_filtered_specs(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    import importlib.util

    script_path = Path(__file__).resolve().parents[1] / "scripts" / "run_inference.py"
    spec = importlib.util.spec_from_file_location("run_inference_cli", script_path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    captured: dict[str, Any] = {}

    def fake_run_remote_inference(**kwargs: Any) -> list[Path]:
        captured.update(kwargs)
        return []

    monkeypatch.setattr(module, "run_remote_inference", fake_run_remote_inference)

    rc = module.main(
        [
            "--prompt-mode",
            "minimal_chat",
            "--family",
            "olmo3_7b",
            "--stage",
            "rlvr",
            "--corpora",
            "provo",
            "natural_stories",
            "--gpu",
            "A100",
            "--force",
            "--project-root",
            str(tmp_path),
        ]
    )
    assert rc == 0
    assert captured["specs"] == [get_checkpoint("olmo3_7b", "rlvr")]
    assert captured["corpora"] == ["provo", "natural_stories"]
    assert captured["prompt_mode"] == "minimal_chat"
    assert captured["gpu"] == "A100"
    assert captured["force"] is True
    assert captured["processed_root"] == (tmp_path / "data" / "processed").resolve()
    assert captured["outputs_root"] == (tmp_path / "outputs").resolve()


def test_colab_worker_reuses_model_cache_and_evicts_on_checkpoint_switch(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    input_dir = tmp_path / "inputs"
    input_dir.mkdir()
    for corpus in ("provo", "geco"):
        t_df, p_df = _build_synthetic_corpus_tables(corpus)
        t_df.to_parquet(input_dir / f"{corpus}_texts.parquet", index=False)
        p_df.to_parquet(input_dir / f"{corpus}_passages.parquet", index=False)

    torch.manual_seed(0)
    cfg = Olmo2Config(
        vocab_size=100352,
        hidden_size=8,
        intermediate_size=16,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=2,
        max_position_embeddings=256,
        bos_token_id=100257,
        eos_token_id=100257,
        pad_token_id=0,
    )
    model = Olmo2ForCausalLM(cfg).eval()
    tokenizer = _TinyTestTokenizer(vocab_size=256)
    loaded_repos: list[str] = []

    def fake_loader(spec: CheckpointSpec, **kwargs: Any) -> tuple[Any, Any]:
        del kwargs
        loaded_repos.append(spec.repo_id)
        return model, tokenizer

    monkeypatch.setattr(colab_worker, "load_model_and_tokenizer", fake_loader)
    colab_worker._MODEL_CACHE.clear()

    base_out = tmp_path / "out_base"
    colab_worker.main(
        [
            "--family",
            "olmo2_7b",
            "--stage",
            "base",
            "--corpus",
            "provo",
            "--prompt-mode",
            "raw",
            "--input-dir",
            str(input_dir),
            "--output-dir",
            str(base_out),
            "--reuse-model-cache",
        ]
    )
    colab_worker.main(
        [
            "--family",
            "olmo2_7b",
            "--stage",
            "base",
            "--corpus",
            "geco",
            "--prompt-mode",
            "raw",
            "--input-dir",
            str(input_dir),
            "--output-dir",
            str(base_out),
            "--reuse-model-cache",
        ]
    )
    assert loaded_repos == ["allenai/OLMo-2-1124-7B"]

    # Switching to another checkpoint must evict the prior checkpoint and load the new one
    sft_out = tmp_path / "out_sft"
    colab_worker.main(
        [
            "--family",
            "olmo2_7b",
            "--stage",
            "sft",
            "--corpus",
            "provo",
            "--prompt-mode",
            "raw",
            "--input-dir",
            str(input_dir),
            "--output-dir",
            str(sft_out),
            "--reuse-model-cache",
            "--purge-hf-cache",
            "--hf-cache-dir",
            str(tmp_path / "missing_hf_hub"),
        ]
    )
    assert loaded_repos == ["allenai/OLMo-2-1124-7B", "allenai/OLMo-2-1124-7B-SFT"]
    assert colab_worker._MODEL_CACHE == {}


def test_run_remote_inference_missing_inputs_aborts_before_starting_vm(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    session_started = False

    class ForbiddenSession:
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            nonlocal session_started
            session_started = True

    monkeypatch.setattr("posttrain_rt.colab_runner.ColabSession", ForbiddenSession)

    with pytest.raises(FileNotFoundError, match="provo_texts.parquet"):
        run_remote_inference(
            specs=[get_checkpoint("olmo2_7b", "base")],
            corpora=["provo"],
            prompt_mode="raw",
            processed_root=tmp_path / "processed",
            outputs_root=tmp_path / "outputs",
            project_root=tmp_path,
            extract_val_logits=False,
        )
    assert session_started is False


def test_run_remote_inference_without_val_logits_purges_cache_on_last_corpus(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    project_root = tmp_path / "repo"
    (project_root / "src" / "posttrain_rt").mkdir(parents=True)
    processed_root = project_root / "data" / "processed"
    processed_root.mkdir(parents=True)
    outputs_root = project_root / "outputs"

    t_df, p_df = _build_synthetic_corpus_tables("geco")
    t_df.to_parquet(processed_root / "geco_texts.parquet", index=False)
    p_df.to_parquet(processed_root / "geco_passages.parquet", index=False)

    stage_dir = tmp_path / "stage"
    stage_dir.mkdir()
    exec_calls: list[str] = []

    class FakeSession:
        def __init__(self, **kwargs: Any) -> None:
            del kwargs

        def __enter__(self) -> FakeSession:
            return self

        def __exit__(self, *args: Any) -> None:
            del args

        def ensure_olmo3_support(self) -> None:
            pass

        def upload(self, local_path: Path, remote_path: str) -> None:
            del local_path, remote_path

        def exec_code(
            self,
            code: str,
            timeout: float = 0.0,
            env: dict[str, str] | None = None,
        ) -> subprocess.CompletedProcess[str]:
            del env
            del timeout
            exec_calls.append(code)
            if "--corpus" in code:
                _write_dummy_parquet_with_manifest(
                    stage_dir / "geco.parquet",
                    stage_dir / "geco.manifest.json",
                    prompt_mode="raw",
                    corpus="geco",
                )
            return subprocess.CompletedProcess(["colab", "exec"], 0, stdout="", stderr="")

        def download(
            self,
            remote_path: str,
            local_path: Path,
            *,
            chunked: bool = False,
            chunk_size_bytes: int = 24 * 1024 * 1024,
        ) -> None:
            del chunked, chunk_size_bytes
            local_path.parent.mkdir(parents=True, exist_ok=True)
            local_path.write_bytes((stage_dir / Path(remote_path).name).read_bytes())

    monkeypatch.setattr("posttrain_rt.colab_runner.ColabSession", FakeSession)

    produced = run_remote_inference(
        specs=[get_checkpoint("olmo2_7b", "base")],
        corpora=["geco"],
        prompt_mode="raw",
        processed_root=processed_root,
        outputs_root=outputs_root,
        project_root=project_root,
        extract_val_logits=False,
    )
    assert produced == [outputs_root / "inference" / "olmo2_7b" / "base" / "geco.parquet"]
    worker_calls = [c for c in exec_calls if "colab_worker" in c]
    assert len(worker_calls) == 1
    assert "--purge-hf-cache" in worker_calls[0]


def test_colab_session_download_cleans_tmp_and_does_not_retry_keyboard_interrupt(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    attempts = 0

    def fake_run(cmd: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        nonlocal attempts
        del kwargs
        if cmd[1] == "download":
            attempts += 1
            Path(cmd[-1]).write_bytes(b"partial")
            raise KeyboardInterrupt
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    monkeypatch.setattr(subprocess, "run", fake_run)
    dest = tmp_path / "out" / "provo.parquet"

    with pytest.raises(KeyboardInterrupt):
        with ColabSession(gpu="L4", session_name="f1-dl", colab_bin="/usr/bin/colab") as session:
            session.download("/content/f1_work/outputs/provo.parquet", dest)

    assert attempts == 1
    assert not dest.exists()
    assert not (dest.with_name(dest.name + ".tmp")).exists()


def test_colab_session_startup_failure_and_interrupt_attempt_best_effort_stop(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    recorded: list[list[str]] = []
    stop_should_fail = False
    sigterm_during_new = False

    def fake_run(cmd: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        del kwargs
        recorded.append(list(cmd))
        sub = cmd[1]
        if sub == "sessions":
            return subprocess.CompletedProcess(
                cmd, 0, stdout="[colab] No active sessions found on server.\n", stderr=""
            )
        if sub == "new":
            if sigterm_during_new:
                os.kill(os.getpid(), signal.SIGTERM)
            raise KeyboardInterrupt("user interrupt during new")
        if sub == "stop" and stop_should_fail:
            raise subprocess.CalledProcessError(
                returncode=1, cmd=cmd, output="", stderr="not found"
            )
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    monkeypatch.setattr(subprocess, "run", fake_run)
    orig_sigint = signal.getsignal(signal.SIGINT)
    orig_sigterm = signal.getsignal(signal.SIGTERM)

    # 1) Direct interruption during `colab new` triggers stop and restores signal handlers.
    with pytest.raises(KeyboardInterrupt):
        with ColabSession(gpu="L4", session_name="f1-new-int", colab_bin="/usr/bin/colab"):
            pass
    assert recorded == [
        ["/usr/bin/colab", "sessions"],
        ["/usr/bin/colab", "new", "-s", "f1-new-int", "--gpu", "L4"],
        ["/usr/bin/colab", "stop", "-s", "f1-new-int"],
    ]
    assert signal.getsignal(signal.SIGINT) is orig_sigint
    assert signal.getsignal(signal.SIGTERM) is orig_sigterm

    # 2) Failing `colab stop` during failed `colab new` does not raise secondary CalledProcessError.
    recorded.clear()
    stop_should_fail = True
    with pytest.raises(KeyboardInterrupt):
        with ColabSession(gpu="A100", session_name="f1-new-fail", colab_bin="/usr/bin/colab"):
            pass
    assert recorded == [
        ["/usr/bin/colab", "sessions"],
        ["/usr/bin/colab", "new", "-s", "f1-new-fail", "--gpu", "A100"],
        ["/usr/bin/colab", "stop", "-s", "f1-new-fail"],
    ]
    assert signal.getsignal(signal.SIGINT) is orig_sigint
    assert signal.getsignal(signal.SIGTERM) is orig_sigterm

    # 3) SIGTERM arriving mid-`colab new` stops exactly once via signal handler and exits cleanly.
    recorded.clear()
    stop_should_fail = False
    sigterm_during_new = True
    with pytest.raises(SystemExit):
        with ColabSession(gpu="L4", session_name="f1-new-sig", colab_bin="/usr/bin/colab"):
            pass
    assert [c for c in recorded if c[1] == "stop"] == [
        ["/usr/bin/colab", "stop", "-s", "f1-new-sig"]
    ]
    assert signal.getsignal(signal.SIGINT) is orig_sigint
    assert signal.getsignal(signal.SIGTERM) is orig_sigterm


def test_is_valid_manifest_output_npz_keys_shapes_and_err_bits(tmp_path: Path) -> None:
    npz_path = tmp_path / "val_logits.npz"
    mf_path = tmp_path / "val_logits.manifest.json"

    def _write_npz_case(
        arrays: dict[str, np.ndarray],
        *,
        n_val_tokens: int = 3,
        max_abs_err_bits: Any = 0.002,
        include_err_key: bool = True,
    ) -> None:
        with npz_path.open("wb") as fh:
            np.savez_compressed(fh, **arrays)
        manifest: dict[str, Any] = {
            "family": "olmo2_7b",
            "stage": "base",
            "prompt_mode": "raw",
            "n_val_tokens": n_val_tokens,
            "sha256": sha256_file(npz_path),
        }
        if include_err_key:
            manifest["max_abs_err_bits"] = max_abs_err_bits
        mf_path.write_text(json.dumps(manifest), encoding="utf-8")

    base_arrays = {
        "logits_f16": np.zeros((3, 16), dtype=np.float16),
        "target_ids": np.array([1, 2, 3], dtype=np.int32),
        "target_log_prob_f32": np.array([-1.0, -2.0, -3.0], dtype=np.float32),
        "corpus_idx": np.array([0, 0, 0], dtype=np.int16),
        "text_id_idx": np.array([0, 0, 0], dtype=np.int32),
        "word_id": np.array([0, 1, 2], dtype=np.int32),
    }

    _write_npz_case(base_arrays, max_abs_err_bits=0.019)
    assert is_valid_manifest_output(npz_path, mf_path, "raw") is True

    # Missing any required NPZ key invalidates output.
    for missing_key in tuple(base_arrays.keys()):
        partial = {k: v for k, v in base_arrays.items() if k != missing_key}
        _write_npz_case(partial)
        assert is_valid_manifest_output(npz_path, mf_path, "raw") is False

    # Mismatched logits_f16.shape[0] or word_id.shape[0] invalidates output.
    bad_logits = {**base_arrays, "logits_f16": np.zeros((2, 16), dtype=np.float16)}
    _write_npz_case(bad_logits, n_val_tokens=3)
    assert is_valid_manifest_output(npz_path, mf_path, "raw") is False

    bad_word_id = {**base_arrays, "word_id": np.array([0, 1], dtype=np.int32)}
    _write_npz_case(bad_word_id, n_val_tokens=3)
    assert is_valid_manifest_output(npz_path, mf_path, "raw") is False

    # max_abs_err_bits >= 2e-2 or non-finite/non-numeric invalidates output.
    for bad_err in (0.02, 0.05, float("nan"), float("inf"), "bad", True):
        _write_npz_case(base_arrays, max_abs_err_bits=bad_err)
        assert is_valid_manifest_output(npz_path, mf_path, "raw") is False


def test_colab_worker_numpy_err_warning_and_hf_cache_env_and_xet_purge(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    # 1) Cache resolution priority: HF_HUB_CACHE > HF_HOME/hub > ~/.cache/huggingface/hub.
    monkeypatch.delenv("HF_HUB_CACHE", raising=False)
    monkeypatch.delenv("HF_HOME", raising=False)
    assert colab_worker.resolve_default_hf_cache_dir() == (
        Path.home() / ".cache" / "huggingface" / "hub"
    )

    hf_home = tmp_path / "hf_home"
    monkeypatch.setenv("HF_HOME", str(hf_home))
    assert colab_worker.resolve_default_hf_cache_dir() == hf_home / "hub"

    hf_hub = tmp_path / "custom_hf" / "hub"
    monkeypatch.setenv("HF_HUB_CACHE", str(hf_hub))
    assert colab_worker.resolve_default_hf_cache_dir() == hf_hub

    # 2) purge_hf_cache_dir(None) removes resolved hub dir AND sibling xet dir.
    (hf_hub / "models--foo").mkdir(parents=True)
    (hf_hub / "models--foo" / "weights.bin").write_bytes(b"123")
    xet_dir = hf_hub.parent / "xet"
    xet_dir.mkdir(parents=True)
    (xet_dir / "chunk.bin").write_bytes(b"456")

    colab_worker.purge_hf_cache_dir()
    assert not hf_hub.exists()
    assert not xet_dir.exists()

    # 3) _extract_and_write_val_logits logs warning when max_abs_err_bits is np.floating >= 2e-2.
    val_dir = tmp_path / "val_inputs"
    val_dir.mkdir()
    t_df, p_df = _build_synthetic_corpus_tables("provo")
    t_path = val_dir / "validation_subset.parquet"
    p_path = val_dir / "validation_passages.parquet"
    t_df.to_parquet(t_path, index=False)
    p_df.to_parquet(p_path, index=False)

    def fake_extract(**kwargs: Any) -> tuple[dict[str, np.ndarray], dict[str, object]]:
        del kwargs
        return (
            {
                "logits_f16": np.zeros((2, 8), dtype=np.float16),
                "target_ids": np.array([1, 2], dtype=np.int32),
                "target_log_prob_f32": np.array([-1.0, -2.0], dtype=np.float32),
                "corpus_idx": np.array([0, 0], dtype=np.int16),
                "text_id_idx": np.array([0, 0], dtype=np.int32),
                "word_id": np.array([0, 1], dtype=np.int32),
            },
            {
                "n_val_tokens": 2,
                "corpus_names": ["provo"],
                "text_ids": ["provo_p0"],
                "max_abs_err_bits": np.float32(0.05),
                "mean_abs_err_bits": np.float32(0.02),
            },
        )

    monkeypatch.setattr(colab_worker, "extract_validation_logits", fake_extract)
    with caplog.at_level(logging.WARNING):
        colab_worker._extract_and_write_val_logits(
            model=None,  # type: ignore[arg-type]
            tokenizer=None,  # type: ignore[arg-type]
            spec=get_checkpoint("olmo2_7b", "base"),
            prompt_mode="raw",
            val_texts_path=t_path,
            val_passages_path=p_path,
            val_output_dir=tmp_path / "val_out",
        )
    assert any("exceeds 2e-2" in rec.message for rec in caplog.records)


def test_run_remote_inference_surfaces_remote_warnings_and_stderr(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    project_root = tmp_path / "repo"
    (project_root / "src" / "posttrain_rt").mkdir(parents=True)
    processed_root = project_root / "data" / "processed"
    processed_root.mkdir(parents=True)
    outputs_root = project_root / "outputs"

    t_df, p_df = _build_synthetic_corpus_tables("provo")
    t_df.to_parquet(processed_root / "provo_texts.parquet", index=False)
    p_df.to_parquet(processed_root / "provo_passages.parquet", index=False)

    stage_dir = tmp_path / "stage"
    stage_dir.mkdir()

    class WarningSession:
        def __init__(self, **kwargs: Any) -> None:
            del kwargs

        def __enter__(self) -> WarningSession:
            return self

        def __exit__(self, *args: Any) -> None:
            del args

        def ensure_olmo3_support(self) -> None:
            pass

        def upload(self, local_path: Path, remote_path: str) -> None:
            del local_path, remote_path

        def exec_code(
            self,
            code: str,
            timeout: float = 0.0,
            env: dict[str, str] | None = None,
        ) -> subprocess.CompletedProcess[str]:
            del env
            del timeout
            if "--corpus" in code:
                _write_dummy_parquet_with_manifest(
                    stage_dir / "provo.parquet",
                    stage_dir / "provo.manifest.json",
                    prompt_mode="raw",
                    corpus="provo",
                )
                return subprocess.CompletedProcess(
                    ["colab", "exec"],
                    0,
                    stdout="WARNING simulated stdout warning\n",
                    stderr="INFO worker progress line\nUserWarning: simulated stderr warning\n",
                )
            return subprocess.CompletedProcess(["colab", "exec"], 0, stdout="", stderr="")

        def download(self, remote_path: str, local_path: Path, **kwargs: Any) -> None:
            del kwargs
            local_path.parent.mkdir(parents=True, exist_ok=True)
            local_path.write_bytes((stage_dir / Path(remote_path).name).read_bytes())

    monkeypatch.setattr("posttrain_rt.colab_runner.ColabSession", WarningSession)

    with caplog.at_level(logging.INFO):
        run_remote_inference(
            specs=[get_checkpoint("olmo2_7b", "base")],
            corpora=["provo"],
            prompt_mode="raw",
            processed_root=processed_root,
            outputs_root=outputs_root,
            project_root=project_root,
            extract_val_logits=False,
        )

    warn_msgs = [r.message for r in caplog.records if r.levelno == logging.WARNING]
    info_msgs = [r.message for r in caplog.records if r.levelno == logging.INFO]
    assert any("simulated stdout warning" in m for m in warn_msgs)
    assert any("simulated stderr warning" in m for m in warn_msgs)
    assert any("INFO worker progress line" in m for m in info_msgs)
    assert any("Executing remote worker step: olmo2_7b/base/provo" in m for m in info_msgs)


def test_colab_session_download_chunked_reassembly_and_remote_cleanup(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    remote_root = tmp_path / "remote_content"
    remote_file = remote_root / "f1_work" / "outputs" / "val_logits.npz"
    remote_file.parent.mkdir(parents=True)
    payload = bytes((i * 37 + 11) % 256 for i in range(100))
    remote_file.write_bytes(payload)

    fail_chunk_index: int | None = None
    downloaded_chunks: list[str] = []

    def fake_run(cmd: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        sub = cmd[1]
        if sub == "sessions":
            return subprocess.CompletedProcess(
                cmd, 0, stdout="[colab] No active sessions found on server.\n", stderr=""
            )
        if sub == "exec":
            stdin_text = str(kwargs.get("input", ""))
            mapped = stdin_text.replace("/content", str(remote_root))
            buf = io.StringIO()
            with redirect_stdout(buf):
                exec(compile(mapped, "<remote_exec>", "exec"), {})
            return subprocess.CompletedProcess(cmd, 0, stdout=buf.getvalue(), stderr="")
        if sub == "download":
            remote_api_path = cmd[4]
            dest = Path(cmd[5])
            downloaded_chunks.append(remote_api_path)
            if fail_chunk_index is not None and f"part_{fail_chunk_index:04d}" in remote_api_path:
                dest.write_bytes(b"corrupt-partial")
                raise subprocess.CalledProcessError(returncode=1, cmd=cmd, output="", stderr="drop")
            candidate = Path("/" + remote_api_path)
            src_file = candidate if candidate.exists() else remote_root / remote_api_path
            dest.write_bytes(src_file.read_bytes())
            return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    monkeypatch.setattr(subprocess, "run", fake_run)
    monkeypatch.setattr("posttrain_rt.colab_runner._TRANSFER_RETRY_DELAY_SEC", 0.0)

    local_dest = tmp_path / "local" / "val_logits.npz"
    with ColabSession(gpu="L4", session_name="f1-chunk", colab_bin="/usr/bin/colab") as session:
        session.download(
            "/content/f1_work/outputs/val_logits.npz",
            local_dest,
            chunked=True,
            chunk_size_bytes=30,
        )

    assert len(downloaded_chunks) == 4
    assert local_dest.read_bytes() == payload
    assert not list(remote_root.glob("_f1_dl_chunks_*"))
    assert not list(local_dest.parent.glob("*.tmp"))

    # Failure mid-download must still clean up local temp files AND remote chunk directory.
    downloaded_chunks.clear()
    fail_chunk_index = 2
    local_fail = tmp_path / "local_fail" / "val_logits.npz"
    with pytest.raises(subprocess.CalledProcessError):
        with ColabSession(gpu="L4", session_name="f1-chunk-err", colab_bin="/usr/bin/colab") as s2:
            s2.download(
                "/content/f1_work/outputs/val_logits.npz",
                local_fail,
                chunked=True,
                chunk_size_bytes=30,
            )

    assert not local_fail.exists()
    assert not list(local_fail.parent.glob("*.tmp"))
    assert not list(remote_root.glob("_f1_dl_chunks_*"))


def test_run_remote_multi_mode_reuses_single_session_and_falls_back_gpu(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    from posttrain_rt.colab_runner import run_remote_multi_mode_inference

    project_root = tmp_path / "repo"
    pkg_dir = project_root / "src" / "posttrain_rt"
    pkg_dir.mkdir(parents=True)
    (pkg_dir / "__init__.py").write_text('__version__ = "0.1.0"\n', encoding="utf-8")

    processed_root = project_root / "data" / "processed"
    processed_root.mkdir(parents=True)
    t_df, p_df = _build_synthetic_corpus_tables("provo")
    t_df.to_parquet(processed_root / "provo_texts.parquet", index=False)
    p_df.to_parquet(processed_root / "provo_passages.parquet", index=False)

    raw_root = project_root / "outputs" / "pilot" / "runs" / "raw"
    chat_root = project_root / "outputs" / "pilot" / "runs" / "minimal_chat"
    stage_dir = tmp_path / "stage"
    stage_dir.mkdir()

    gpus_attempted: list[str] = []
    worker_steps: list[str] = []

    class FallbackSession:
        def __init__(self, gpu: str = "L4", colab_bin: str = "colab", **kwargs: Any) -> None:
            del colab_bin, kwargs
            self.gpu = gpu
            gpus_attempted.append(gpu)

        def __enter__(self) -> FallbackSession:
            if self.gpu == "L4":
                raise subprocess.CalledProcessError(1, ["colab", "new", "--gpu", "L4"])
            return self

        def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
            del exc_type, exc_val, exc_tb

        def ensure_olmo3_support(self) -> None:
            return None

        def upload(self, local_path: Path, remote_path: str) -> None:
            del local_path, remote_path

        def exec_code(
            self, code: str, timeout: float = 0.0, env: dict[str, str] | None = None
        ) -> subprocess.CompletedProcess[str]:
            del timeout, env
            if "_worker_main" in code:
                worker_steps.append(code)
                mode = "minimal_chat" if "'minimal_chat'" in code else "raw"
                _write_dummy_parquet_with_manifest(
                    stage_dir / f"{mode}_provo.parquet",
                    stage_dir / f"{mode}_provo.manifest.json",
                    prompt_mode=mode,
                    corpus="provo",
                )
            return subprocess.CompletedProcess(["colab", "exec"], 0, stdout="", stderr="")

        def download(self, remote_path: str, local_path: Path, **kwargs: Any) -> None:
            del kwargs
            mode = "minimal_chat" if "/minimal_chat/" in remote_path else "raw"
            suffix = "manifest.json" if remote_path.endswith(".manifest.json") else "parquet"
            src = stage_dir / f"{mode}_provo.{suffix}"
            local_path.parent.mkdir(parents=True, exist_ok=True)
            local_path.write_bytes(src.read_bytes())

    monkeypatch.setattr("posttrain_rt.colab_runner.ColabSession", FallbackSession)

    spec = get_checkpoint("olmo2_7b", "base")
    produced = run_remote_multi_mode_inference(
        specs=[spec],
        corpora=["provo"],
        mode_outputs=[("raw", raw_root), ("minimal_chat", chat_root)],
        processed_root=processed_root,
        project_root=project_root,
        gpu="L4",
        fallback_gpus=("A100",),
    )

    # Fell back from L4 -> A100 in a single session, running raw then minimal_chat,
    # purging HF cache ONLY on the second (final) step for the checkpoint.
    assert gpus_attempted == ["L4", "A100"]
    assert len(worker_steps) == 2
    assert "'raw'" in worker_steps[0] and "'--purge-hf-cache'" not in worker_steps[0]
    assert "'minimal_chat'" in worker_steps[1] and "'--purge-hf-cache'" in worker_steps[1]
    assert len(produced) == 2
    assert (raw_root / "inference" / "olmo2_7b" / "base" / "provo.parquet").is_file()
    assert (chat_root / "inference" / "olmo2_7b" / "base" / "provo.parquet").is_file()


def test_is_valid_manifest_output_expected_t_grid_validation(tmp_path: Path) -> None:
    pq_path = tmp_path / "temperature" / "tail_scans" / "olmo2_7b" / "sft" / "provo_high.parquet"
    mf_path = (
        tmp_path / "temperature" / "tail_scans" / "olmo2_7b" / "sft" / "provo_high.manifest.json"
    )
    _write_dummy_parquet_with_manifest(
        pq_path, mf_path, prompt_mode="raw", corpus="provo", family="olmo2_7b", stage="sft"
    )

    # Wave 1 behavior preserved when expected_t_grid is omitted.
    assert is_valid_manifest_output(pq_path, mf_path, "raw") is True

    # Rewrite manifest with custom tail t_grid.
    manifest = json.loads(mf_path.read_text(encoding="utf-8"))
    manifest["t_grid"] = [2.6, 2.7]
    mf_path.write_text(json.dumps(manifest), encoding="utf-8")

    # Wave 1 check (expected_t_grid=None) still passes.
    assert is_valid_manifest_output(pq_path, mf_path, "raw") is True
    # Matching expected_t_grid passes (including 6-decimal rounding tolerance).
    assert is_valid_manifest_output(pq_path, mf_path, "raw", expected_t_grid=(2.6, 2.7)) is True
    assert (
        is_valid_manifest_output(
            pq_path, mf_path, "raw", expected_t_grid=(2.6000001, 2.6999999)
        )
        is True
    )
    # Mismatched values or length fail.
    assert is_valid_manifest_output(pq_path, mf_path, "raw", expected_t_grid=(2.6, 2.8)) is False
    assert is_valid_manifest_output(pq_path, mf_path, "raw", expected_t_grid=(2.6,)) is False

    # Bool / non-numeric / missing t_grid must fail when expected_t_grid is specified.
    for bad_grid in ([True, False], ["2.6", "2.7"], "2.6,2.7", None):
        bad_manifest = dict(manifest)
        if bad_grid is None:
            bad_manifest.pop("t_grid", None)
        else:
            bad_manifest["t_grid"] = bad_grid
        mf_path.write_text(json.dumps(bad_manifest), encoding="utf-8")
        assert (
            is_valid_manifest_output(pq_path, mf_path, "raw", expected_t_grid=(2.6, 2.7))
            is False
        )


def test_colab_worker_accepts_custom_t_grid_and_writes_manifest(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    input_dir = tmp_path / "inputs"
    output_dir = tmp_path / "outputs"
    input_dir.mkdir(parents=True)
    t_df, p_df = _build_synthetic_corpus_tables("provo")
    t_df.to_parquet(input_dir / "provo_texts.parquet", index=False)
    p_df.to_parquet(input_dir / "provo_passages.parquet", index=False)

    seen_t_grids: list[tuple[float, ...]] = []

    def fake_load_model_and_tokenizer(spec: CheckpointSpec) -> tuple[Any, Any]:
        del spec
        return object(), object()

    def fake_score_corpus(
        *,
        t_grid: Any,
        **kwargs: Any,
    ) -> pd.DataFrame:
        del kwargs
        seen_t_grids.append(tuple(float(x) for x in t_grid))
        return pd.DataFrame(
            {
                "corpus": ["provo"],
                "text_id": ["provo_p0"],
                "word_id": [0],
                "word": ["The"],
                "n_subtokens": np.array([1], dtype=np.int16),
                "surprisal_t2_60": np.array([1.2], dtype=np.float32),
            }
        )

    monkeypatch.setattr(colab_worker, "load_model_and_tokenizer", fake_load_model_and_tokenizer)
    monkeypatch.setattr(colab_worker, "score_corpus", fake_score_corpus)

    written = colab_worker.run_worker(
        family="olmo2_7b",
        stage="sft",
        prompt_mode="raw",
        corpus="provo",
        input_dir=input_dir,
        output_dir=output_dir,
        t_grid=(2.6, 2.7),
    )

    assert written == [output_dir / "provo.parquet"]
    assert seen_t_grids == [(2.6, 2.7)]
    manifest = json.loads((output_dir / "provo.manifest.json").read_text(encoding="utf-8"))
    assert manifest["t_grid"] == [2.6, 2.7]
    assert (
        is_valid_manifest_output(
            output_dir / "provo.parquet",
            output_dir / "provo.manifest.json",
            "raw",
            expected_family="olmo2_7b",
            expected_stage="sft",
            expected_corpus="provo",
            expected_t_grid=(2.6, 2.7),
        )
        is True
    )


def test_run_modal_tail_scan_routes_sides_separately_and_skips_inference_dir(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    import shutil
    from contextlib import contextmanager

    from posttrain_rt import modal_runner

    processed_root = tmp_path / "data" / "processed"
    outputs_root = tmp_path / "outputs"
    processed_root.mkdir(parents=True)

    for corpus in ("provo", "geco"):
        t_df, p_df = _build_synthetic_corpus_tables(corpus)
        t_df.to_parquet(processed_root / f"{corpus}_texts.parquet", index=False)
        p_df.to_parquet(processed_root / f"{corpus}_passages.parquet", index=False)

    vol_root = tmp_path / "vol"
    vol_root.mkdir(parents=True)
    uploaded_paths: list[str] = []
    remote_calls: list[dict[str, Any]] = []

    class _FakeVol:
        @contextmanager
        def batch_upload(self, force: bool = False) -> Any:
            del force

            class _Batch:
                def put_file(self, local_file: str, remote_path: str) -> None:
                    uploaded_paths.append(remote_path)
                    dest = vol_root / remote_path.lstrip("/")
                    dest.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(local_file, dest)

            yield _Batch()

        def read_file_into_fileobj(self, path: str, fileobj: Any) -> int:
            data = (vol_root / path.lstrip("/")).read_bytes()
            fileobj.write(data)
            return len(data)

        def remove_file(self, path: str, recursive: bool = False) -> None:
            del recursive
            target = vol_root / path.lstrip("/")
            if target.exists():
                shutil.rmtree(target)

    class _FakeApp:
        def __init__(self) -> None:
            self.runs = 0

        @contextmanager
        def run(self, *, detach: bool = False) -> Any:
            del detach
            self.runs += 1
            yield self

    class _FakeFn:
        def with_options(self, **kwargs: Any) -> _FakeFn:
            del kwargs
            return self

        def remote(
            self,
            family: str,
            stage: str,
            steps: list[dict[str, Any]],
            run_id: str,
        ) -> list[dict[str, Any]]:
            remote_calls.append(
                {"family": family, "stage": stage, "steps": steps, "run_id": run_id}
            )
            for step in steps:
                corpus = str(step["corpus"])
                rel_out = str(step["remote_rel_output_dir"])
                t_grid = [float(x) for x in step["t_grid"]]
                pq_path = vol_root / rel_out / f"{corpus}.parquet"
                mf_path = vol_root / rel_out / f"{corpus}.manifest.json"
                _write_dummy_parquet_with_manifest(
                    pq_path,
                    mf_path,
                    prompt_mode=step["prompt_mode"],
                    corpus=corpus,
                    family=family,
                    stage=stage,
                )
                mf = json.loads(mf_path.read_text(encoding="utf-8"))
                mf["t_grid"] = t_grid
                mf_path.write_text(json.dumps(mf), encoding="utf-8")
            return []

    @contextmanager
    def _enable_output() -> Any:
        yield

    fake_app = _FakeApp()
    monkeypatch.setattr(modal_runner, "app", fake_app)
    monkeypatch.setattr(modal_runner, "WORK_VOLUME", _FakeVol())
    monkeypatch.setattr(modal_runner.modal, "enable_output", _enable_output)
    monkeypatch.setattr(modal_runner, "_modal_run_checkpoint_auto", _FakeFn())
    monkeypatch.setattr(modal_runner, "_modal_run_checkpoint_fixed", _FakeFn())

    spec = get_checkpoint("olmo2_7b", "sft")
    low_grid = (0.2, 0.3, 0.4)
    high_grid = (2.6, 2.7, 2.8)
    targets: list[tuple[CheckpointSpec, Any, Any, tuple[float, ...]]] = [
        (spec, "provo", "low", low_grid),
        (spec, "provo", "high", high_grid),
    ]

    produced = modal_runner.run_modal_tail_scan(
        targets=targets,
        processed_root=processed_root,
        outputs_root=outputs_root,
        gpu="auto",
    )

    tail_dir = outputs_root / "temperature" / "tail_scans" / "olmo2_7b" / "sft"
    expected_low = tail_dir / "provo_low.parquet"
    expected_high = tail_dir / "provo_high.parquet"
    assert produced == [expected_low, expected_high]
    assert expected_low.is_file()
    assert expected_high.is_file()
    assert not (outputs_root / "inference").exists()

    # Single checkpoint job grouped both sides, with distinct remote directories and t_grids.
    assert fake_app.runs == 1
    assert len(remote_calls) == 1
    run_id = remote_calls[0]["run_id"]
    assert run_id.startswith("tail_")
    steps = remote_calls[0]["steps"]
    assert len(steps) == 2
    assert steps[0]["remote_rel_output_dir"] == f"{run_id}/tail_scans/olmo2_7b/sft/low"
    assert steps[1]["remote_rel_output_dir"] == f"{run_id}/tail_scans/olmo2_7b/sft/high"
    assert steps[0]["t_grid"] == [0.2, 0.3, 0.4]
    assert steps[1]["t_grid"] == [2.6, 2.7, 2.8]

    # Only required corpus inputs (provo, NOT geco) were uploaded.
    assert sorted(uploaded_paths) == [
        f"{run_id}/inputs/provo_passages.parquet",
        f"{run_id}/inputs/provo_texts.parquet",
    ]

    # Cached valid tail scans are skipped when re-run with matching t_grid.
    remote_calls.clear()
    skipped = modal_runner.run_modal_tail_scan(
        targets=targets,
        processed_root=processed_root,
        outputs_root=outputs_root,
        gpu="auto",
    )
    assert skipped == []
    assert fake_app.runs == 1
    assert remote_calls == []

    # Different expected t_grid invalidates cache and triggers a targeted re-run.
    re_run = modal_runner.run_modal_tail_scan(
        targets=[(spec, "provo", "high", (2.6, 2.7, 2.8, 2.9))],
        processed_root=processed_root,
        outputs_root=outputs_root,
        gpu="auto",
    )
    assert re_run == [expected_high]
    assert fake_app.runs == 2
    assert len(remote_calls) == 1


def test_execute_checkpoint_steps_on_volume_forwards_t_grid(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    from posttrain_rt import modal_runner

    class _NoopVol:
        def reload(self) -> None:
            pass

        def commit(self) -> None:
            pass

    monkeypatch.setattr(modal_runner, "WORK_VOLUME", _NoopVol())
    monkeypatch.setattr(modal_runner, "MODAL_VOL_ROOT", str(tmp_path / "vol"))

    seen: list[dict[str, Any]] = []

    def _fake_run_worker(**kwargs: Any) -> list[Path]:
        seen.append(kwargs)
        return []

    monkeypatch.setattr(modal_runner, "run_worker", _fake_run_worker)

    steps = [
        {
            "prompt_mode": "raw",
            "corpus": "provo",
            "extract_val_logits": False,
            "remote_rel_output_dir": "tail_abc/tail_scans/olmo2_7b/sft/high",
            "remote_rel_val_dir": None,
            "t_grid": [2.6, 2.7],
        }
    ]
    modal_runner._execute_checkpoint_steps_on_volume("olmo2_7b", "sft", steps, "tail_abc")
    assert len(seen) == 1
    assert seen[0]["t_grid"] == (2.6, 2.7)






def test_colab_worker_parser_accepts_tulu3_family() -> None:
    args = colab_worker._build_parser().parse_args(
        ["--family", "tulu3_8b", "--stage", "base", "--prompt-mode", "raw"]
    )
    assert args.family == "tulu3_8b"
