"""Stateless Google Colab orchestrator (`google-colab-cli`) with resume and VM stop guards."""

from __future__ import annotations

import hashlib
import json
import logging
import os
import re
import signal
import subprocess
import tarfile
import tempfile
import threading
import time
import uuid
from collections.abc import Sequence
from pathlib import Path
from types import FrameType
from typing import Any, Literal

import numpy as np
import pyarrow.parquet as pq

from posttrain_rt.config import (
    CheckpointSpec,
    CorpusName,
    PromptMode,
)

logger = logging.getLogger(__name__)

DEFAULT_COLAB_BIN: str = "/home/ersoy/code/global_venv/bin/colab"
REMOTE_WORK_ROOT: str = "/content/f1_work"
REMOTE_CODE_DIR: str = f"{REMOTE_WORK_ROOT}/code"
REMOTE_INPUTS_DIR: str = f"{REMOTE_WORK_ROOT}/inputs"
REMOTE_OUTPUTS_DIR: str = f"{REMOTE_WORK_ROOT}/outputs"

_SESSION_LINE_RE = re.compile(r"^\s*\[(?!colab\])[^\]]+\]\s+\S+.*\|\s*Hardware:")
_SHA256_HEX_LEN: int = 64
_TRANSFER_RETRIES: int = 2
_TRANSFER_RETRY_DELAY_SEC: float = 2.0


def sha256_file(path: Path) -> str:
    """Compute lowercase hexadecimal SHA-256 digest for ``path``."""
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _to_colab_contents_path(remote_path: str) -> str:
    """Normalize a VM path into a Jupyter Contents API relative path."""
    return remote_path.lstrip("/")


def is_valid_manifest_output(
    artifact_path: Path,
    manifest_path: Path,
    expected_prompt_mode: PromptMode,
    *,
    expected_family: str | None = None,
    expected_stage: str | None = None,
    expected_corpus: str | None = None,
) -> bool:
    """Return ``True`` iff artifact and manifest exist and pass integrity checks."""
    if not artifact_path.is_file() or not manifest_path.is_file():
        return False

    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError):
        return False

    if not isinstance(manifest, dict):
        return False
    if manifest.get("prompt_mode") != expected_prompt_mode:
        return False
    if expected_family is not None and manifest.get("family") != expected_family:
        return False
    if expected_stage is not None and manifest.get("stage") != expected_stage:
        return False
    if expected_corpus is not None and manifest.get("corpus") != expected_corpus:
        return False

    expected_sha = manifest.get("sha256")
    if not isinstance(expected_sha, str) or len(expected_sha) != _SHA256_HEX_LEN:
        return False

    try:
        actual_sha = sha256_file(artifact_path)
    except OSError:
        return False
    if actual_sha != expected_sha:
        return False

    if artifact_path.suffix == ".parquet":
        expected_rows = manifest.get("n_rows")
        if (
            not isinstance(expected_rows, int)
            or isinstance(expected_rows, bool)
            or expected_rows < 0
        ):
            return False
        try:
            actual_rows = int(pq.read_metadata(artifact_path).num_rows)
        except Exception:
            return False
        return actual_rows == expected_rows

    if artifact_path.suffix == ".npz":
        expected_tokens = manifest.get("n_val_tokens")
        if (
            not isinstance(expected_tokens, int)
            or isinstance(expected_tokens, bool)
            or expected_tokens < 0
        ):
            return False
        try:
            with np.load(artifact_path, allow_pickle=False) as npz:
                if "target_ids" not in npz or "logits_f16" not in npz:
                    return False
                actual_tokens = int(npz["target_ids"].shape[0])
        except Exception:
            return False
        return actual_tokens == expected_tokens

    return True


class ColabSession:
    """Context manager wrapping ``colab`` CLI with orphan detection and stop-on-exit guards."""

    def __init__(
        self,
        gpu: Literal["L4", "A100"] = "L4",
        session_name: str | None = None,
        colab_bin: str = DEFAULT_COLAB_BIN,
    ) -> None:
        if gpu not in ("L4", "A100"):
            raise ValueError(f"Unsupported Colab GPU type: {gpu!r}")
        self.gpu: Literal["L4", "A100"] = gpu
        self.session_name: str = session_name or f"f1-{gpu.lower()}-{uuid.uuid4().hex[:6]}"
        self.colab_bin: str = colab_bin
        self._started: bool = False
        self._stopped: bool = False
        self._prev_sigint: Any = None
        self._prev_sigterm: Any = None
        self._signals_installed: bool = False

    def _run_colab(
        self,
        args: Sequence[str],
        *,
        check: bool = True,
        stdin_text: str | None = None,
    ) -> subprocess.CompletedProcess[str]:
        cmd = [self.colab_bin, *args]
        try:
            return subprocess.run(
                cmd,
                input=stdin_text,
                text=True,
                capture_output=True,
                check=check,
            )
        except subprocess.CalledProcessError as exc:
            if exc.stdout:
                logger.error("colab %s stdout:\n%s", args[0], exc.stdout)
            if exc.stderr:
                logger.error("colab %s stderr:\n%s", args[0], exc.stderr)
            raise

    def _check_orphan_sessions(self) -> None:
        res = self._run_colab(["sessions"], check=False)
        if res.returncode != 0:
            logger.warning("Failed to list active Colab sessions (rc=%s).", res.returncode)
            return
        lines = [line.strip() for line in (res.stdout or "").splitlines() if line.strip()]
        active_lines = [line for line in lines if _SESSION_LINE_RE.match(line)]
        if active_lines:
            logger.warning(
                "Orphan Colab session(s) detected before startup:\n%s",
                "\n".join(active_lines),
            )

    def _install_signal_handlers(self) -> None:
        if threading.current_thread() is not threading.main_thread():
            return
        self._prev_sigint = signal.getsignal(signal.SIGINT)
        self._prev_sigterm = signal.getsignal(signal.SIGTERM)

        def _handle_signal(signum: int, frame: FrameType | None) -> None:
            self._restore_signal_handlers()
            try:
                if self._started and not self._stopped:
                    self.stop()
            except Exception:
                logger.exception(
                    "Failed stopping Colab session %s inside signal handler.",
                    self.session_name,
                )

            if signum == signal.SIGINT:
                if callable(self._prev_sigint):
                    self._prev_sigint(signum, frame)
                raise KeyboardInterrupt
            if callable(self._prev_sigterm):
                self._prev_sigterm(signum, frame)
            raise SystemExit(128 + signum)

        signal.signal(signal.SIGINT, _handle_signal)
        signal.signal(signal.SIGTERM, _handle_signal)
        self._signals_installed = True

    def _restore_signal_handlers(self) -> None:
        if not self._signals_installed:
            return
        if threading.current_thread() is not threading.main_thread():
            return
        try:
            if self._prev_sigint is not None:
                signal.signal(signal.SIGINT, self._prev_sigint)
            if self._prev_sigterm is not None:
                signal.signal(signal.SIGTERM, self._prev_sigterm)
        finally:
            self._signals_installed = False

    def __enter__(self) -> ColabSession:
        self._check_orphan_sessions()
        self._install_signal_handlers()
        try:
            self._run_colab(["new", "-s", self.session_name, "--gpu", self.gpu])
        except BaseException:
            self._restore_signal_handlers()
            raise
        self._started = True
        self._stopped = False
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        del exc_type, exc_val, exc_tb
        try:
            if self._started and not self._stopped:
                self.stop()
        finally:
            self._restore_signal_handlers()

    def stop(self) -> None:
        """Terminate the active Colab VM session."""
        if self._stopped:
            return
        self._stopped = True
        self._run_colab(["stop", "-s", self.session_name])

    def exec_code(
        self,
        code: str,
        timeout: float = 0.0,
        env: dict[str, str] | None = None,
    ) -> subprocess.CompletedProcess[str]:
        """Execute Python source inside the persistent Colab Jupyter kernel."""
        args = ["exec", "-s", self.session_name, "--timeout", str(timeout)]
        if env:
            for key, value in env.items():
                args.extend(["--env", f"{key}={value}"])
        return self._run_colab(args, stdin_text=code)

    def ensure_olmo3_support(self) -> None:
        """Verify ``Olmo3ForCausalLM`` + runtime deps on the VM, installing only if missing."""
        check_code = (
            "import subprocess, sys\n"
            "subprocess.check_call([sys.executable, '-c', "
            "'from transformers.models.olmo3 import Olmo3ForCausalLM; "
            "import accelerate, pyarrow'])\n"
        )
        try:
            self.exec_code(check_code, timeout=60.0)
            return
        except subprocess.CalledProcessError:
            logger.info(
                "Colab VM missing Olmo-3 or runtime deps; installing transformers>=5.0.0,<6."
            )

        self._run_colab(
            [
                "install",
                "-s",
                self.session_name,
                "transformers>=5.0.0,<6",
                "accelerate",
                "pyarrow",
            ]
        )
        self.exec_code(check_code, timeout=60.0)

    def _upload_file_with_retry(self, local_file: Path, remote_path: str) -> None:
        remote_api_path = _to_colab_contents_path(remote_path)
        for attempt in range(_TRANSFER_RETRIES + 1):
            try:
                self._run_colab(
                    ["upload", "-s", self.session_name, str(local_file), remote_api_path]
                )
                return
            except subprocess.CalledProcessError:
                if attempt >= _TRANSFER_RETRIES:
                    raise
                time.sleep(_TRANSFER_RETRY_DELAY_SEC)

    def upload(self, local_path: Path, remote_path: str) -> None:
        """Upload a file, or tar and extract a directory to ``remote_path`` on the VM."""
        if not local_path.exists():
            raise FileNotFoundError(f"Local upload path not found: {local_path}")

        if local_path.is_file():
            self._upload_file_with_retry(local_path, remote_path)
            return

        if not local_path.is_dir():
            raise ValueError(f"Unsupported path type for upload: {local_path}")

        with tempfile.TemporaryDirectory() as tmp_dir:
            tar_name = f"{local_path.name}_{uuid.uuid4().hex[:8]}.tar.gz"
            tar_path = Path(tmp_dir) / tar_name

            def _filter(info: tarfile.TarInfo) -> tarfile.TarInfo | None:
                parts = Path(info.name).parts
                if "__pycache__" in parts or info.name.endswith((".pyc", ".pyo")):
                    return None
                return info

            with tarfile.open(tar_path, "w:gz") as tf:
                tf.add(local_path, arcname=local_path.name, filter=_filter)

            remote_tar = f"content/{tar_name}"
            self._upload_file_with_retry(tar_path, remote_tar)

        remote_target_dir = "/" + remote_path.lstrip("/")
        extract_code = (
            "import os, shutil, sys, tarfile\n"
            f"target_dir = {remote_target_dir!r}\n"
            f"archive_path = '/content/' + {tar_name!r}\n"
            "os.makedirs(target_dir, exist_ok=True)\n"
            f"pkg_dst = os.path.join(target_dir, {local_path.name!r})\n"
            "if os.path.exists(pkg_dst):\n"
            "    shutil.rmtree(pkg_dst)\n"
            "extract_kw = {'filter': 'data'} if hasattr(tarfile, 'data_filter') else {}\n"
            "with tarfile.open(archive_path, 'r:gz') as tf:\n"
            "    tf.extractall(target_dir, **extract_kw)\n"
            "os.remove(archive_path)\n"
            "if target_dir not in sys.path:\n"
            "    sys.path.insert(0, target_dir)\n"
            "prev_pp = os.environ.get('PYTHONPATH', '')\n"
            "if target_dir not in prev_pp.split(os.pathsep):\n"
            "    os.environ['PYTHONPATH'] = "
            "f'{target_dir}{os.pathsep}{prev_pp}' if prev_pp else target_dir\n"
        )
        self.exec_code(extract_code, timeout=60.0)

    def download(self, remote_path: str, local_path: Path) -> None:
        """Atomically download ``remote_path`` from the VM into ``local_path``."""
        remote_api_path = _to_colab_contents_path(remote_path)
        local_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_local = local_path.with_name(local_path.name + ".tmp")

        for attempt in range(_TRANSFER_RETRIES + 1):
            tmp_local.unlink(missing_ok=True)
            try:
                self._run_colab(
                    ["download", "-s", self.session_name, remote_api_path, str(tmp_local)]
                )
                os.replace(tmp_local, local_path)
                return
            except subprocess.CalledProcessError:
                tmp_local.unlink(missing_ok=True)
                if attempt >= _TRANSFER_RETRIES:
                    raise
                time.sleep(_TRANSFER_RETRY_DELAY_SEC)
            except BaseException:
                tmp_local.unlink(missing_ok=True)
                raise


def _build_worker_exec_code(argv: Sequence[str], remote_code_dir: str = REMOTE_CODE_DIR) -> str:
    argv_repr = repr(list(argv))
    return (
        "import os, sys\n"
        f"code_dir = {remote_code_dir!r}\n"
        "if code_dir not in sys.path:\n"
        "    sys.path.insert(0, code_dir)\n"
        "prev_pp = os.environ.get('PYTHONPATH', '')\n"
        "if code_dir not in prev_pp.split(os.pathsep):\n"
        "    os.environ['PYTHONPATH'] = "
        "f'{code_dir}{os.pathsep}{prev_pp}' if prev_pp else code_dir\n"
        "from posttrain_rt.colab_worker import main as _worker_main\n"
        f"rc = _worker_main({argv_repr})\n"
        "if rc:\n"
        "    raise SystemExit(rc)\n"
    )


def _download_and_verify(
    session: ColabSession,
    remote_artifact: str,
    remote_manifest: str,
    local_artifact: Path,
    local_manifest: Path,
    prompt_mode: PromptMode,
    *,
    expected_family: str,
    expected_stage: str,
    expected_corpus: str | None = None,
) -> None:
    session.download(remote_artifact, local_artifact)
    session.download(remote_manifest, local_manifest)
    if not is_valid_manifest_output(
        local_artifact,
        local_manifest,
        prompt_mode,
        expected_family=expected_family,
        expected_stage=expected_stage,
        expected_corpus=expected_corpus,
    ):
        raise RuntimeError(
            f"Downloaded artifact failed integrity check: {local_artifact} / {local_manifest}"
        )


def run_remote_inference(
    specs: Sequence[CheckpointSpec],
    corpora: Sequence[CorpusName],
    prompt_mode: PromptMode,
    processed_root: Path,
    outputs_root: Path,
    project_root: Path,
    gpu: Literal["L4", "A100"] = "L4",
    force: bool = False,
    extract_val_logits: bool = True,
    colab_bin: str = DEFAULT_COLAB_BIN,
) -> list[Path]:
    """Run checkpoint x corpus inference and val-logit extraction on Colab with resume."""
    work_plan: list[tuple[CheckpointSpec, list[CorpusName], bool]] = []
    needed_corpora: list[CorpusName] = []
    any_val_needed = False

    for spec in specs:
        pending_corpora: list[CorpusName] = []
        inf_dir = outputs_root / "inference" / spec.family / spec.stage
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
            pending_corpora.append(corpus)
            if corpus not in needed_corpora:
                needed_corpora.append(corpus)

        pending_val = False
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
                pending_val = True
                any_val_needed = True

        if pending_corpora or pending_val:
            work_plan.append((spec, pending_corpora, pending_val))

    if not work_plan:
        logger.info("All requested artifacts are already valid locally; skipping Colab session.")
        return []

    required_inputs: list[Path] = []
    for corpus in needed_corpora:
        required_inputs.append(processed_root / f"{corpus}_texts.parquet")
        required_inputs.append(processed_root / f"{corpus}_passages.parquet")
    if any_val_needed:
        required_inputs.append(processed_root / "validation_subset.parquet")
        required_inputs.append(processed_root / "validation_passages.parquet")

    for req_path in required_inputs:
        if not req_path.is_file():
            raise FileNotFoundError(f"Required processed input missing: {req_path}")

    pkg_dir = project_root / "src" / "posttrain_rt"
    produced_paths: list[Path] = []

    with ColabSession(gpu=gpu, colab_bin=colab_bin) as session:
        session.ensure_olmo3_support()
        session.exec_code(
            "import os\n"
            f"for d in ({REMOTE_CODE_DIR!r}, {REMOTE_INPUTS_DIR!r}, {REMOTE_OUTPUTS_DIR!r}):\n"
            "    os.makedirs(d, exist_ok=True)\n",
            timeout=30.0,
        )
        session.upload(pkg_dir, REMOTE_CODE_DIR)
        for input_path in required_inputs:
            session.upload(input_path, f"{REMOTE_INPUTS_DIR}/{input_path.name}")

        for spec, pending_corpora, pending_val in work_plan:
            remote_inf_dir = f"{REMOTE_OUTPUTS_DIR}/inference/{spec.family}/{spec.stage}"
            remote_val_dir = f"{REMOTE_OUTPUTS_DIR}/validation_logits/{spec.family}/{spec.stage}"
            local_inf_dir = outputs_root / "inference" / spec.family / spec.stage
            local_val_dir = outputs_root / "validation_logits" / spec.family / spec.stage

            steps: list[tuple[CorpusName | None, bool]] = [
                (corpus, False) for corpus in pending_corpora
            ]
            if pending_val:
                steps.append((None, True))

            for idx, (step_corpus, do_val) in enumerate(steps):
                is_final_step = idx == len(steps) - 1
                argv: list[str] = [
                    "--family",
                    spec.family,
                    "--stage",
                    spec.stage,
                    "--prompt-mode",
                    prompt_mode,
                    "--input-dir",
                    REMOTE_INPUTS_DIR,
                    "--output-dir",
                    remote_inf_dir,
                    "--reuse-model-cache",
                ]
                if step_corpus is not None:
                    argv.extend(["--corpus", step_corpus])
                if do_val:
                    argv.extend(
                        [
                            "--extract-val-logits",
                            "--val-texts",
                            f"{REMOTE_INPUTS_DIR}/validation_subset.parquet",
                            "--val-passages",
                            f"{REMOTE_INPUTS_DIR}/validation_passages.parquet",
                            "--val-output-dir",
                            remote_val_dir,
                        ]
                    )
                if is_final_step:
                    argv.append("--purge-hf-cache")

                session.exec_code(_build_worker_exec_code(argv), timeout=0.0)

                if step_corpus is not None:
                    local_pq = local_inf_dir / f"{step_corpus}.parquet"
                    local_mf = local_inf_dir / f"{step_corpus}.manifest.json"
                    _download_and_verify(
                        session,
                        f"{remote_inf_dir}/{step_corpus}.parquet",
                        f"{remote_inf_dir}/{step_corpus}.manifest.json",
                        local_pq,
                        local_mf,
                        prompt_mode,
                        expected_family=spec.family,
                        expected_stage=spec.stage,
                        expected_corpus=step_corpus,
                    )
                    produced_paths.append(local_pq)

                if do_val:
                    local_npz = local_val_dir / "val_logits.npz"
                    local_val_mf = local_val_dir / "val_logits.manifest.json"
                    _download_and_verify(
                        session,
                        f"{remote_val_dir}/val_logits.npz",
                        f"{remote_val_dir}/val_logits.manifest.json",
                        local_npz,
                        local_val_mf,
                        prompt_mode,
                        expected_family=spec.family,
                        expected_stage=spec.stage,
                    )
                    produced_paths.append(local_npz)

    return produced_paths
