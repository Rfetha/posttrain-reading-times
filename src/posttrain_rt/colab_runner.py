"""Stateless Google Colab orchestrator (`google-colab-cli`) with resume and VM stop guards."""

from __future__ import annotations

import hashlib
import json
import logging
import math
import os
import re
import signal
import subprocess
import sys
import tarfile
import tempfile
import threading
import time
import uuid
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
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

# Why: resolved from the running venv so no home path is hard-coded (double-blind).
DEFAULT_COLAB_BIN: str = str(Path(sys.prefix) / "bin" / "colab")
REMOTE_WORK_ROOT: str = "/content/f1_work"
REMOTE_CODE_DIR: str = f"{REMOTE_WORK_ROOT}/code"
REMOTE_INPUTS_DIR: str = f"{REMOTE_WORK_ROOT}/inputs"
REMOTE_OUTPUTS_DIR: str = f"{REMOTE_WORK_ROOT}/outputs"

_SESSION_LINE_RE = re.compile(r"^\s*\[(?!colab\])[^\]]+\]\s+\S+.*\|\s*Hardware:")
_SHA256_HEX_LEN: int = 64
_TRANSFER_RETRIES: int = 5
_TRANSFER_RETRY_DELAY_SEC: float = 2.0
_TRANSFER_RETRY_MAX_DELAY_SEC: float = 30.0
_WORKER_EXEC_TIMEOUT_SEC: float = 1200.0
DEFAULT_DOWNLOAD_CHUNK_SIZE_BYTES: int = 24 * 1024 * 1024
_CHUNK_MARKER: str = "F1_CHUNKS_JSON:"
_REQUIRED_VAL_NPZ_KEYS: tuple[str, ...] = (
    "target_ids",
    "logits_f16",
    "target_log_prob_f32",
    "corpus_idx",
    "text_id_idx",
    "word_id",
)
_VAL_ERR_BITS_THRESHOLD: float = 2e-2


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
    expected_t_grid: Sequence[float] | None = None,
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
    if expected_t_grid is not None:
        actual_t_grid = manifest.get("t_grid")
        if not isinstance(actual_t_grid, list) or any(
            isinstance(x, bool)
            or not isinstance(x, (int, float))
            or not math.isfinite(float(x))
            for x in actual_t_grid
        ):
            return False
        if [round(float(x), 6) for x in actual_t_grid] != [
            round(float(x), 6) for x in expected_t_grid
        ]:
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
        if "max_abs_err_bits" in manifest:
            max_err = manifest["max_abs_err_bits"]
            if (
                isinstance(max_err, bool)
                or not isinstance(max_err, (int, float))
                or not math.isfinite(float(max_err))
                or float(max_err) >= _VAL_ERR_BITS_THRESHOLD
            ):
                return False
        try:
            with np.load(artifact_path, allow_pickle=False) as npz:
                for key in _REQUIRED_VAL_NPZ_KEYS:
                    if key not in npz:
                        return False
                    arr = npz[key]
                    if arr.ndim < 1 or int(arr.shape[0]) != expected_tokens:
                        return False
        except Exception:
            return False
        return True

    return True


def _redact_cmd(cmd: Sequence[str]) -> list[str]:
    redacted: list[str] = []
    redact_next = False
    for part in cmd:
        if redact_next:
            key = part.split("=", 1)[0] if "=" in part else part
            redacted.append(f"{key}=***")
            redact_next = False
        elif part == "--env":
            redacted.append(part)
            redact_next = True
        elif part.startswith("--env="):
            inner = part[len("--env=") :]
            key = inner.split("=", 1)[0] if "=" in inner else inner
            redacted.append(f"--env={key}=***")
        else:
            redacted.append(part)
    return redacted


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
            raise subprocess.CalledProcessError(
                exc.returncode,
                _redact_cmd(cmd),
                output=exc.output,
                stderr=exc.stderr,
            ) from None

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
        self._started = True
        self._stopped = False
        try:
            self._run_colab(["new", "-s", self.session_name, "--gpu", self.gpu])
        except BaseException:
            try:
                self.stop()
            except subprocess.CalledProcessError:
                logger.debug(
                    "Best-effort stop after failed startup for %s returned non-zero.",
                    self.session_name,
                )
            finally:
                self._restore_signal_handlers()
            raise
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
                delay = min(_TRANSFER_RETRY_MAX_DELAY_SEC, _TRANSFER_RETRY_DELAY_SEC * (2**attempt))
                time.sleep(delay)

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

    def _download_single_with_retry(self, remote_path: str, dest_path: Path) -> None:
        remote_api_path = _to_colab_contents_path(remote_path)
        for attempt in range(_TRANSFER_RETRIES + 1):
            dest_path.unlink(missing_ok=True)
            try:
                self._run_colab(
                    ["download", "-s", self.session_name, remote_api_path, str(dest_path)]
                )
                return
            except subprocess.CalledProcessError:
                dest_path.unlink(missing_ok=True)
                if attempt >= _TRANSFER_RETRIES:
                    raise
                delay = min(_TRANSFER_RETRY_MAX_DELAY_SEC, _TRANSFER_RETRY_DELAY_SEC * (2**attempt))
                time.sleep(delay)
            except BaseException:
                dest_path.unlink(missing_ok=True)
                raise

    @staticmethod
    def _parse_chunk_manifest(stdout: str) -> dict[str, Any]:
        lines = [line.strip() for line in stdout.splitlines() if line.strip()]
        for line in reversed(lines):
            if line.startswith(_CHUNK_MARKER):
                payload = json.loads(line[len(_CHUNK_MARKER) :])
                if isinstance(payload, dict):
                    return payload
        for line in reversed(lines):
            if line.startswith("{"):
                payload = json.loads(line)
                if isinstance(payload, dict):
                    return payload
        raise RuntimeError(f"Failed to parse remote chunk manifest from stdout: {stdout!r}")

    def _download_chunked(
        self,
        remote_path: str,
        local_path: Path,
        tmp_local: Path,
        chunk_size_bytes: int,
    ) -> None:
        remote_abs_path = "/" + remote_path.lstrip("/")
        chunk_dir = f"/content/_f1_dl_chunks_{uuid.uuid4().hex[:8]}"
        split_code = (
            "import hashlib, json, os\n"
            f"src_path = {remote_abs_path!r}\n"
            f"chunk_dir = {chunk_dir!r}\n"
            f"chunk_size = {int(chunk_size_bytes)!r}\n"
            "total_size = os.path.getsize(src_path)\n"
            "os.makedirs(chunk_dir, exist_ok=True)\n"
            "total_digest = hashlib.sha256()\n"
            "chunks = []\n"
            "with open(src_path, 'rb') as fh:\n"
            "    idx = 0\n"
            "    while True:\n"
            "        remaining = chunk_size\n"
            "        part_path = f'{chunk_dir}/part_{idx:04d}'\n"
            "        part_digest = hashlib.sha256()\n"
            "        part_size = 0\n"
            "        first = fh.read(min(1 << 20, remaining))\n"
            "        if not first:\n"
            "            break\n"
            "        with open(part_path, 'wb') as out:\n"
            "            buf = first\n"
            "            while buf:\n"
            "                out.write(buf)\n"
            "                part_digest.update(buf)\n"
            "                total_digest.update(buf)\n"
            "                part_size += len(buf)\n"
            "                remaining -= len(buf)\n"
            "                if remaining <= 0:\n"
            "                    break\n"
            "                buf = fh.read(min(1 << 20, remaining))\n"
            "        chunks.append({\n"
            "            'path': part_path,\n"
            "            'sha256': part_digest.hexdigest(),\n"
            "            'size': part_size,\n"
            "        })\n"
            "        idx += 1\n"
            "meta = {\n"
            "    'chunk_dir': chunk_dir,\n"
            "    'total_size': total_size,\n"
            "    'total_sha256': total_digest.hexdigest(),\n"
            "    'chunks': chunks,\n"
            "}\n"
            f"print({_CHUNK_MARKER!r} + json.dumps(meta))\n"
        )
        chunk_tmp_files: list[Path] = []
        try:
            proc = self.exec_code(split_code, timeout=0.0)
            meta = self._parse_chunk_manifest(proc.stdout or "")
            chunks = meta.get("chunks")
            if not isinstance(chunks, list):
                raise RuntimeError(f"Invalid remote chunk manifest: {meta!r}")

            expected_total_size = meta.get("total_size")
            expected_total_sha = meta.get("total_sha256")
            assembled_digest = hashlib.sha256()
            assembled_size = 0

            with tmp_local.open("wb") as out_fh:
                for idx, entry in enumerate(chunks):
                    if isinstance(entry, dict):
                        chunk_remote = str(entry["path"])
                        chunk_sha = entry.get("sha256")
                        chunk_size = entry.get("size")
                    elif isinstance(entry, (list, tuple)) and len(entry) >= 2:
                        chunk_remote = str(entry[0])
                        chunk_sha = entry[1]
                        chunk_size = entry[2] if len(entry) > 2 else None
                    else:
                        raise RuntimeError(f"Invalid chunk entry in manifest: {entry!r}")

                    chunk_local = local_path.with_name(f"{local_path.name}.part_{idx:04d}.tmp")
                    chunk_tmp_files.append(chunk_local)
                    self._download_single_with_retry(chunk_remote, chunk_local)

                    actual_chunk_size = chunk_local.stat().st_size
                    if chunk_size is not None and actual_chunk_size != int(chunk_size):
                        raise RuntimeError(
                            f"Chunk size mismatch for {chunk_remote}: "
                            f"{actual_chunk_size} != {chunk_size}"
                        )
                    if isinstance(chunk_sha, str) and sha256_file(chunk_local) != chunk_sha:
                        raise RuntimeError(f"Chunk SHA-256 mismatch for {chunk_remote}")

                    with chunk_local.open("rb") as ch_fh:
                        for block in iter(lambda: ch_fh.read(1 << 20), b""):
                            out_fh.write(block)
                            assembled_digest.update(block)
                            assembled_size += len(block)
                    chunk_local.unlink(missing_ok=True)

            if expected_total_size is not None and assembled_size != int(expected_total_size):
                raise RuntimeError(
                    f"Reassembled size mismatch for {remote_abs_path}: "
                    f"{assembled_size} != {expected_total_size}"
                )
            if (
                isinstance(expected_total_sha, str)
                and assembled_digest.hexdigest() != expected_total_sha
            ):
                raise RuntimeError(f"Reassembled SHA-256 mismatch for {remote_abs_path}")

            os.replace(tmp_local, local_path)
        finally:
            tmp_local.unlink(missing_ok=True)
            for chunk_local in chunk_tmp_files:
                chunk_local.unlink(missing_ok=True)
            cleanup_code = (
                "import shutil\n"
                f"shutil.rmtree({chunk_dir!r}, ignore_errors=True)\n"
            )
            try:
                self.exec_code(cleanup_code, timeout=60.0)
            except Exception:
                logger.warning("Failed to clean up remote chunk dir %s.", chunk_dir)

    def download(
        self,
        remote_path: str,
        local_path: Path,
        *,
        chunked: bool = False,
        chunk_size_bytes: int = DEFAULT_DOWNLOAD_CHUNK_SIZE_BYTES,
    ) -> None:
        """Atomically download ``remote_path`` from the VM into ``local_path``."""
        if chunk_size_bytes <= 0:
            raise ValueError(f"chunk_size_bytes must be positive, got {chunk_size_bytes}")
        local_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_local = local_path.with_name(local_path.name + ".tmp")

        if not chunked:
            try:
                self._download_single_with_retry(remote_path, tmp_local)
                os.replace(tmp_local, local_path)
            finally:
                tmp_local.unlink(missing_ok=True)
            return

        self._download_chunked(remote_path, local_path, tmp_local, chunk_size_bytes)


def _resolve_local_hf_token() -> str | None:
    """Return local HF token from ``HF_TOKEN`` env or HF token file, without logging it."""
    env_tok = os.environ.get("HF_TOKEN", "").strip()
    if env_tok:
        return env_tok
    token_path = Path.home() / ".cache" / "huggingface" / "token"
    try:
        if token_path.is_file():
            file_tok = token_path.read_text(encoding="utf-8").strip()
            if file_tok:
                return file_tok
    except OSError:
        return None
    return None


def _build_worker_exec_code(argv: Sequence[str], remote_code_dir: str = REMOTE_CODE_DIR) -> str:
    argv_repr = repr(list(argv))
    return (
        "import os, sys\n"
        "if not os.environ.get('HF_TOKEN'):\n"
        "    os.environ.setdefault('HF_HUB_DISABLE_IMPLICIT_TOKEN', '1')\n"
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


def _log_remote_exec_output(
    proc: subprocess.CompletedProcess[str] | None,
    step_label: str,
) -> None:
    if proc is None:
        return
    for raw_line in (proc.stdout or "").splitlines():
        line = raw_line.strip()
        if not line:
            continue
        upper = line.upper()
        if "WARNING" in upper or "ERROR" in upper or "CRITICAL" in upper:
            logger.warning("[remote %s] %s", step_label, line)
    for raw_line in (proc.stderr or "").splitlines():
        line = raw_line.strip()
        if not line:
            continue
        upper = line.upper()
        if line.startswith("INFO ") and "WARNING" not in upper and "ERROR" not in upper:
            logger.info("[remote %s] %s", step_label, line)
        else:
            logger.warning("[remote %s] %s", step_label, line)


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
    chunked_artifact: bool = False,
) -> None:
    if chunked_artifact:
        session.download(remote_artifact, local_artifact, chunked=True)
    else:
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


@contextmanager
def _open_colab_session(
    gpu: Literal["L4", "A100"],
    *,
    fallback_gpus: Sequence[Literal["L4", "A100"]] = (),
    colab_bin: str = DEFAULT_COLAB_BIN,
) -> Iterator[ColabSession]:
    """Open a ``ColabSession``, falling back across ``fallback_gpus`` if provisioning fails."""
    candidates: list[Literal["L4", "A100"]] = [gpu]
    for fb in fallback_gpus:
        if fb not in candidates:
            candidates.append(fb)

    last_exc: subprocess.CalledProcessError | None = None
    session: ColabSession | None = None
    for idx, candidate in enumerate(candidates):
        attempt_session = ColabSession(gpu=candidate, colab_bin=colab_bin)
        try:
            session = attempt_session.__enter__()
            break
        except subprocess.CalledProcessError as exc:
            last_exc = exc
            if idx + 1 < len(candidates):
                logger.warning(
                    "Colab provisioning failed for GPU %s; falling back to %s.",
                    candidate,
                    candidates[idx + 1],
                )
                continue
            raise

    assert session is not None or last_exc is not None
    if session is None:
        assert last_exc is not None
        raise last_exc

    try:
        yield session
    except BaseException as exc:
        session.__exit__(type(exc), exc, exc.__traceback__)
        raise
    else:
        session.__exit__(None, None, None)


def run_remote_multi_mode_inference(
    specs: Sequence[CheckpointSpec],
    corpora: Sequence[CorpusName],
    mode_outputs: Sequence[tuple[PromptMode, Path]],
    *,
    processed_root: Path,
    project_root: Path,
    gpu: Literal["L4", "A100"] = "L4",
    fallback_gpus: Sequence[Literal["L4", "A100"]] = (),
    force: bool = False,
    colab_bin: str = DEFAULT_COLAB_BIN,
) -> list[Path]:
    """Run multiple ``prompt_mode`` passes per checkpoint in one Colab session, reusing GPU VRAM."""
    work_plan: list[tuple[CheckpointSpec, list[tuple[PromptMode, Path, CorpusName]]]] = []
    needed_corpora: list[CorpusName] = []

    for spec in specs:
        pending_steps: list[tuple[PromptMode, Path, CorpusName]] = []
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
                pending_steps.append((prompt_mode, mode_out_root, corpus))
                if corpus not in needed_corpora:
                    needed_corpora.append(corpus)
        if pending_steps:
            work_plan.append((spec, pending_steps))

    if not work_plan:
        logger.info("All requested multi-mode artifacts are valid locally; skipping Colab session.")
        return []

    required_inputs: list[Path] = []
    for corpus in needed_corpora:
        required_inputs.append(processed_root / f"{corpus}_texts.parquet")
        required_inputs.append(processed_root / f"{corpus}_passages.parquet")
    for req_path in required_inputs:
        if not req_path.is_file():
            raise FileNotFoundError(f"Required processed input missing: {req_path}")

    pkg_dir = project_root / "src" / "posttrain_rt"
    produced_paths: list[Path] = []

    with _open_colab_session(
        gpu=gpu, fallback_gpus=fallback_gpus, colab_bin=colab_bin
    ) as session:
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

        hf_token = _resolve_local_hf_token()
        for spec, pending_steps in work_plan:
            for idx, (prompt_mode, mode_out_root, step_corpus) in enumerate(pending_steps):
                is_final_step = idx == len(pending_steps) - 1
                remote_inf_dir = (
                    f"{REMOTE_OUTPUTS_DIR}/inference/{prompt_mode}/{spec.family}/{spec.stage}"
                )
                local_inf_dir = mode_out_root / "inference" / spec.family / spec.stage
                argv: list[str] = [
                    "--family",
                    spec.family,
                    "--stage",
                    spec.stage,
                    "--prompt-mode",
                    prompt_mode,
                    "--corpus",
                    step_corpus,
                    "--input-dir",
                    REMOTE_INPUTS_DIR,
                    "--output-dir",
                    remote_inf_dir,
                    "--reuse-model-cache",
                ]
                if is_final_step:
                    argv.append("--purge-hf-cache")

                step_label = f"{spec.family}/{spec.stage}/{step_corpus}/{prompt_mode}"
                logger.info("Executing remote worker step: %s", step_label)
                if hf_token:
                    proc = session.exec_code(
                        _build_worker_exec_code(argv),
                        timeout=_WORKER_EXEC_TIMEOUT_SEC,
                        env={"HF_TOKEN": hf_token},
                    )
                else:
                    proc = session.exec_code(
                        _build_worker_exec_code(argv),
                        timeout=_WORKER_EXEC_TIMEOUT_SEC,
                    )
                _log_remote_exec_output(proc, step_label)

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
                logger.info("Verified local artifact for %s: %s", step_label, local_pq.name)
                produced_paths.append(local_pq)

    return produced_paths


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
    *,
    fallback_gpus: Sequence[Literal["L4", "A100"]] = (),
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

    with _open_colab_session(
        gpu=gpu, fallback_gpus=fallback_gpus, colab_bin=colab_bin
    ) as session:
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

                step_label = (
                    f"{spec.family}/{spec.stage}/{step_corpus}"
                    if step_corpus is not None
                    else f"{spec.family}/{spec.stage}/val_logits"
                )
                logger.info("Executing remote worker step: %s", step_label)
                hf_token = _resolve_local_hf_token()
                if hf_token:
                    proc = session.exec_code(
                        _build_worker_exec_code(argv),
                        timeout=_WORKER_EXEC_TIMEOUT_SEC,
                        env={"HF_TOKEN": hf_token},
                    )
                else:
                    proc = session.exec_code(
                        _build_worker_exec_code(argv),
                        timeout=_WORKER_EXEC_TIMEOUT_SEC,
                    )
                _log_remote_exec_output(proc, step_label)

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
                    logger.info("Verified local artifact for %s: %s", step_label, local_pq.name)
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
                        chunked_artifact=True,
                    )
                    logger.info("Verified local artifact for %s: %s", step_label, local_npz.name)
                    produced_paths.append(local_npz)

    return produced_paths
