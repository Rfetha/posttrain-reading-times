from __future__ import annotations

import json
import math
import subprocess
import sys
import warnings
from pathlib import Path
from typing import Any

import pandas as pd
import pytest

from posttrain_rt.config import get_checkpoint


def _make_scored_df(
    rows: list[tuple[str, str, int, str, int, float]],
) -> pd.DataFrame:
    return pd.DataFrame(
        rows,
        columns=["corpus", "text_id", "word_id", "word", "n_subtokens", "surprisal_t1_00"],
    )


def _write_synthetic_provo_output(
    outputs_root: Path,
    family: str,
    stage: str,
    prompt_mode: str,
    df: pd.DataFrame,
    *,
    elapsed_sec: float = 2.5,
    peak_vram_gb: float = 15.25,
    gpu_name: str = "NVIDIA L4",
) -> Path:
    inf_dir = outputs_root / "inference" / family / stage
    inf_dir.mkdir(parents=True, exist_ok=True)
    pq_path = inf_dir / "provo.parquet"
    mf_path = inf_dir / "provo.manifest.json"
    df.to_parquet(pq_path, index=False)
    spec = get_checkpoint(family, stage)  # type: ignore[arg-type]
    manifest = {
        "family": family,
        "stage": stage,
        "repo_id": spec.repo_id,
        "corpus": "provo",
        "prompt_mode": prompt_mode,
        "n_rows": int(len(df)),
        "elapsed_sec": elapsed_sec,
        "peak_vram_gb": peak_vram_gb,
        "gpu_name": gpu_name,
        "torch_version": "2.6.0",
        "transformers_version": "5.0.0",
        "sha256": "0" * 64,
    }
    mf_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return pq_path


def test_compare_prompt_modes_exact_metrics_and_filtering() -> None:
    from posttrain_rt.pilot import compare_prompt_modes

    raw_df = _make_scored_df(
        [
            ("provo", "p1", 0, "The", 1, 1.0),
            ("provo", "p1", 1, "quick", 1, 2.0),
            ("provo", "p1", 2, "brown", 2, 3.0),
            ("provo", "p1", 3, "fox", 1, 4.0),
            ("provo", "p1", 4, "jumps", 2, 5.0),
            ("provo", "p1", 5, "high", 3, 6.0),
            ("provo", "p1", 6, "nan_row", 1, float("nan")),
            ("provo", "p1", 7, "zero_sub", 0, 2.0),
            ("provo", "p1", 8, "raw_only", 1, 2.0),
        ]
    )
    chat_df = _make_scored_df(
        [
            ("provo", "p1", 0, "The", 1, 1.5),
            ("provo", "p1", 1, "quick", 1, 2.5),
            ("provo", "p1", 2, "brown", 2, 3.5),
            ("provo", "p1", 3, "fox", 1, 4.5),
            ("provo", "p1", 4, "jumps", 2, 5.5),
            ("provo", "p1", 5, "high", 3, 6.5),
            ("provo", "p1", 6, "nan_row", 1, 1.0),
            ("provo", "p1", 7, "zero_sub", 1, 2.5),
            ("provo", "p1", 9, "chat_only", 1, 2.5),
        ]
    )

    metrics = compare_prompt_modes(raw_df, chat_df)

    assert metrics["n_words"] == pytest.approx(6.0)
    assert metrics["ppl_word_raw"] == pytest.approx(2.0**3.5)
    assert metrics["ppl_word_chat"] == pytest.approx(2.0**4.0)
    assert metrics["ppl_token_raw"] == pytest.approx(2.0 ** (21.0 / 10.0))
    assert metrics["ppl_token_chat"] == pytest.approx(2.0 ** (24.0 / 10.0))
    assert metrics["pearson_r"] == pytest.approx(1.0)
    assert metrics["spearman_r"] == pytest.approx(1.0)
    assert metrics["mean_surprisal_diff_bits"] == pytest.approx(0.5)
    assert metrics["first5_mean_diff_bits"] == pytest.approx(0.5)


def test_compare_prompt_modes_first5_subset_diff() -> None:
    from posttrain_rt.pilot import compare_prompt_modes

    raw_df = _make_scored_df(
        [
            ("provo", "p1", 0, "a", 1, 2.0),
            ("provo", "p1", 4, "b", 1, 4.0),
            ("provo", "p1", 5, "c", 2, 6.0),
            ("provo", "p1", 6, "d", 2, 8.0),
        ]
    )
    chat_df = _make_scored_df(
        [
            ("provo", "p1", 0, "a", 1, 3.0),
            ("provo", "p1", 4, "b", 1, 5.0),
            ("provo", "p1", 5, "c", 2, 6.0),
            ("provo", "p1", 6, "d", 2, 8.0),
        ]
    )

    metrics = compare_prompt_modes(raw_df, chat_df)

    assert metrics["n_words"] == pytest.approx(4.0)
    assert metrics["mean_surprisal_diff_bits"] == pytest.approx(0.5)
    assert metrics["first5_mean_diff_bits"] == pytest.approx(1.0)


def test_compare_prompt_modes_edge_cases() -> None:
    from posttrain_rt.pilot import compare_prompt_modes

    raw_const = _make_scored_df(
        [
            ("provo", "p1", 5, "x", 1, 2.0),
            ("provo", "p1", 6, "y", 1, 2.0),
        ]
    )
    chat_const = _make_scored_df(
        [
            ("provo", "p1", 5, "x", 1, 2.5),
            ("provo", "p1", 6, "y", 1, 2.5),
        ]
    )

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        metrics = compare_prompt_modes(raw_const, chat_const)
    assert not caught
    assert math.isnan(metrics["pearson_r"])
    assert math.isnan(metrics["spearman_r"])
    assert math.isnan(metrics["first5_mean_diff_bits"])
    assert metrics["mean_surprisal_diff_bits"] == pytest.approx(0.5)

    with pytest.raises(ValueError):
        compare_prompt_modes(
            _make_scored_df([("provo", "p1", 0, "a", 0, 1.0)]),
            _make_scored_df([("provo", "p1", 0, "a", 1, 1.0)]),
        )


def test_render_chat_pilot_markdown_double_blind_table() -> None:
    from posttrain_rt.pilot import render_chat_pilot_markdown

    sample_row = {
        "n_words": 2689.0,
        "ppl_word_raw": 42.1,
        "ppl_word_chat": 42.1,
        "ppl_token_raw": 18.2,
        "ppl_token_chat": 18.2,
        "pearson_r": 1.0,
        "spearman_r": 1.0,
        "mean_surprisal_diff_bits": 0.0,
        "first5_mean_diff_bits": 0.0,
    }
    rlvr_row = {
        **sample_row,
        "ppl_word_chat": 45.3,
        "ppl_token_chat": 19.4,
        "pearson_r": 0.9621,
        "spearman_r": 0.9588,
        "mean_surprisal_diff_bits": 0.1057,
        "first5_mean_diff_bits": 0.412,
    }
    results = {
        "olmo2_7b/base": dict(sample_row),
        "olmo2_7b/rlvr": dict(rlvr_row),
        "olmo3_7b/base": dict(sample_row),
        "olmo3_7b/rlvr": dict(rlvr_row),
    }

    md = render_chat_pilot_markdown(results)

    assert "|" in md
    assert "---" in md
    for key in ("olmo2_7b/base", "olmo2_7b/rlvr", "olmo3_7b/base", "olmo3_7b/rlvr"):
        assert key in md
    assert "--prompt-mode" in md
    assert "/home/" not in md
    assert Path.home().name.lower() not in md.lower()


def test_run_pilot_cli_skip_chat_pilot(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import posttrain_rt.pilot as pilot_mod

    project_root = tmp_path / "repo"
    processed_root = project_root / "data" / "processed"
    outputs_root = project_root / "outputs"
    processed_root.mkdir(parents=True)

    calls: list[dict[str, Any]] = []

    def _fake_remote_inference(
        *,
        specs: Any,
        corpora: Any,
        prompt_mode: str,
        processed_root: Path,
        outputs_root: Path,
        project_root: Path,
        gpu: str,
        force: bool,
        extract_val_logits: bool,
        colab_bin: str,
    ) -> list[Path]:
        calls.append(
            {
                "specs": [(s.family, s.stage) for s in specs],
                "corpora": list(corpora),
                "prompt_mode": prompt_mode,
                "outputs_root": outputs_root,
                "gpu": gpu,
                "force": force,
                "extract_val_logits": extract_val_logits,
                "colab_bin": colab_bin,
            }
        )
        df = _make_scored_df(
            [
                ("provo", "p1", 0, "The", 1, 1.0),
                ("provo", "p1", 1, "cat", 1, 2.0),
                ("provo", "p1", 2, "sat", 1, 3.0),
            ]
        )
        written = _write_synthetic_provo_output(
            outputs_root,
            "olmo2_7b",
            "base",
            prompt_mode,
            df,
            elapsed_sec=1.5,
            peak_vram_gb=14.8,
            gpu_name="NVIDIA L4",
        )
        return [written]

    monkeypatch.setattr(pilot_mod, "run_remote_inference", _fake_remote_inference)

    script_path = Path(__file__).resolve().parents[1] / "scripts" / "run_pilot.py"
    assert script_path.is_file()

    # Load script module dynamically and call main() in-process to verify CLI wiring.
    import importlib.util

    spec = importlib.util.spec_from_file_location("run_pilot", script_path)
    assert spec is not None and spec.loader is not None
    run_pilot_mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(run_pilot_mod)

    rc = run_pilot_mod.main(
        [
            "--gpu",
            "L4",
            "--skip-chat-pilot",
            "--project-root",
            str(project_root),
            "--processed-dir",
            str(processed_root),
            "--outputs-dir",
            str(outputs_root),
        ]
    )
    assert rc == 0
    assert len(calls) == 1
    assert calls[0]["specs"] == [("olmo2_7b", "base")]
    assert calls[0]["corpora"] == ["provo"]
    assert calls[0]["prompt_mode"] == "raw"
    assert calls[0]["extract_val_logits"] is False
    assert calls[0]["outputs_root"] == outputs_root / "pilot" / "runs" / "raw"

    tp_path = outputs_root / "pilot" / "throughput_pilot.json"
    assert tp_path.is_file()
    tp_text = tp_path.read_text(encoding="utf-8")
    assert Path.home().name.lower() not in tp_text.lower()
    assert str(tmp_path) not in tp_text
    tp_data = json.loads(tp_text)
    assert tp_data["n_runs"] == 1
    assert tp_data["runs"][0]["elapsed_sec"] == pytest.approx(1.5)
    assert tp_data["runs"][0]["peak_vram_gb"] == pytest.approx(14.8)
    assert tp_data["runs"][0]["gpu_name"] == "NVIDIA L4"
    assert tp_data["runs"][0]["n_rows"] == 3
    assert tp_data["runs"][0]["words_per_sec"] == pytest.approx(2.0)

    assert not (outputs_root / "pilot" / "chat_template_pilot.json").exists()
    assert not (outputs_root / "pilot" / "chat_template_pilot.md").exists()


def test_run_pilot_cli_full_chat_pilot(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import importlib.util

    import posttrain_rt.pilot as pilot_mod

    project_root = tmp_path / "repo"
    processed_root = project_root / "data" / "processed"
    outputs_root = project_root / "outputs"
    processed_root.mkdir(parents=True)

    calls: list[dict[str, Any]] = []

    def _fake_remote_multi_mode_inference(
        *,
        specs: Any,
        corpora: Any,
        mode_outputs: Any,
        processed_root: Path,
        project_root: Path,
        gpu: str,
        fallback_gpus: Any,
        force: bool,
        colab_bin: str,
    ) -> list[Path]:
        del processed_root, project_root, force, colab_bin
        calls.append(
            {
                "specs": [(s.family, s.stage) for s in specs],
                "corpora": list(corpora),
                "mode_outputs": list(mode_outputs),
                "gpu": gpu,
                "fallback_gpus": tuple(fallback_gpus),
            }
        )
        written: list[Path] = []
        for prompt_mode, mode_out_root in mode_outputs:
            for s in specs:
                shift = 0.5 if (prompt_mode == "minimal_chat" and s.stage == "rlvr") else 0.0
                df = _make_scored_df(
                    [
                        ("provo", "p1", 0, "The", 1, 1.0 + shift),
                        ("provo", "p1", 1, "quick", 1, 2.0 + shift),
                        ("provo", "p1", 2, "brown", 2, 3.0 + shift),
                        ("provo", "p1", 5, "fox", 1, 4.0 + shift),
                    ]
                )
                written.append(
                    _write_synthetic_provo_output(
                        mode_out_root,
                        s.family,
                        s.stage,
                        prompt_mode,
                        df,
                        elapsed_sec=2.0,
                        peak_vram_gb=15.0,
                        gpu_name="NVIDIA A100",
                    )
                )
        return written

    monkeypatch.setattr(
        pilot_mod, "run_remote_multi_mode_inference", _fake_remote_multi_mode_inference
    )

    script_path = Path(__file__).resolve().parents[1] / "scripts" / "run_pilot.py"
    spec = importlib.util.spec_from_file_location("run_pilot", script_path)
    assert spec is not None and spec.loader is not None
    run_pilot_mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(run_pilot_mod)

    rc = run_pilot_mod.main(
        [
            "--gpu",
            "auto",
            "--project-root",
            str(project_root),
            "--processed-dir",
            str(processed_root),
            "--outputs-dir",
            str(outputs_root),
        ]
    )
    assert rc == 0
    assert len(calls) == 1

    expected_specs = [
        ("olmo2_7b", "base"),
        ("olmo2_7b", "rlvr"),
        ("olmo3_7b", "base"),
        ("olmo3_7b", "rlvr"),
    ]
    assert calls[0]["specs"] == expected_specs
    assert calls[0]["corpora"] == ["provo"]
    assert calls[0]["gpu"] == "L4"
    assert calls[0]["fallback_gpus"] == ("A100",)
    assert calls[0]["mode_outputs"] == [
        ("raw", outputs_root / "pilot" / "runs" / "raw"),
        ("minimal_chat", outputs_root / "pilot" / "runs" / "minimal_chat"),
    ]

    tp_path = outputs_root / "pilot" / "throughput_pilot.json"
    chat_json_path = outputs_root / "pilot" / "chat_template_pilot.json"
    chat_md_path = outputs_root / "pilot" / "chat_template_pilot.md"
    assert tp_path.is_file()
    assert chat_json_path.is_file()
    assert chat_md_path.is_file()

    tp_data = json.loads(tp_path.read_text(encoding="utf-8"))
    assert tp_data["n_runs"] == 8
    assert tp_data["total_rows"] == 32
    assert tp_data["total_elapsed_sec"] == pytest.approx(16.0)
    assert tp_data["max_peak_vram_gb"] == pytest.approx(15.0)
    assert tp_data["words_per_sec"] == pytest.approx(2.0)

    chat_data = json.loads(chat_json_path.read_text(encoding="utf-8"))
    results = chat_data["results"]
    assert set(results.keys()) == {
        "olmo2_7b/base",
        "olmo2_7b/rlvr",
        "olmo3_7b/base",
        "olmo3_7b/rlvr",
    }
    assert results["olmo2_7b/base"]["mean_surprisal_diff_bits"] == pytest.approx(0.0)
    assert results["olmo3_7b/base"]["mean_surprisal_diff_bits"] == pytest.approx(0.0)
    assert results["olmo2_7b/rlvr"]["mean_surprisal_diff_bits"] == pytest.approx(0.5)
    assert results["olmo3_7b/rlvr"]["mean_surprisal_diff_bits"] == pytest.approx(0.5)

    md_text = chat_md_path.read_text(encoding="utf-8")
    assert "olmo2_7b/rlvr" in md_text
    assert Path.home().name.lower() not in md_text.lower()
    assert str(tmp_path) not in md_text


def test_run_pilot_cli_help() -> None:
    script_path = Path(__file__).resolve().parents[1] / "scripts" / "run_pilot.py"
    res = subprocess.run(
        [sys.executable, str(script_path), "--help"],
        capture_output=True,
        text=True,
        check=True,
    )
    assert "--gpu" in res.stdout
    assert "--skip-chat-pilot" in res.stdout


def test_compare_prompt_modes_rejects_duplicate_keys() -> None:
    from posttrain_rt.pilot import compare_prompt_modes

    raw_dup = _make_scored_df(
        [
            ("provo", "p1", 0, "The", 1, 1.0),
            ("provo", "p1", 0, "The", 1, 1.2),
        ]
    )
    chat_ok = _make_scored_df([("provo", "p1", 0, "The", 1, 1.5)])

    with pytest.raises(pd.errors.MergeError):
        compare_prompt_modes(raw_dup, chat_ok)

    with pytest.raises(ValueError):
        compare_prompt_modes(chat_ok, raw_dup)


def test_pilot_json_sanitizes_nan_and_inf_to_null(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    import importlib.util

    import posttrain_rt.pilot as pilot_mod
    from posttrain_rt.pilot import dumps_strict_json

    raw_text = dumps_strict_json(
        {"a": float("nan"), "b": [1.0, float("inf"), float("-inf")], "c": {"d": 2.5}}
    )
    assert "NaN" not in raw_text and "Infinity" not in raw_text
    assert json.loads(raw_text) == {"a": None, "b": [1.0, None, None], "c": {"d": 2.5}}

    project_root = tmp_path / "repo"
    processed_root = project_root / "data" / "processed"
    outputs_root = project_root / "outputs"
    processed_root.mkdir(parents=True)

    def _fake_remote_multi_mode(
        *,
        specs: Any,
        corpora: Any,
        mode_outputs: Any,
        processed_root: Path,
        project_root: Path,
        gpu: str,
        fallback_gpus: Any,
        force: bool,
        colab_bin: str,
    ) -> list[Path]:
        del corpora, processed_root, project_root, gpu, fallback_gpus, force, colab_bin
        written: list[Path] = []
        for prompt_mode, mode_out_root in mode_outputs:
            for s in specs:
                # Constant surprisal + word_id >= 5 yield NaN correlations & first5_mean_diff.
                df = _make_scored_df(
                    [
                        ("provo", "p1", 5, "x", 1, 2.0),
                        ("provo", "p1", 6, "y", 1, 2.0),
                    ]
                )
                written.append(
                    _write_synthetic_provo_output(
                        mode_out_root,
                        s.family,
                        s.stage,
                        prompt_mode,
                        df,
                        elapsed_sec=2.0,
                        peak_vram_gb=float("nan"),
                    )
                )
        return written

    monkeypatch.setattr(pilot_mod, "run_remote_multi_mode_inference", _fake_remote_multi_mode)

    script_path = Path(__file__).resolve().parents[1] / "scripts" / "run_pilot.py"
    spec = importlib.util.spec_from_file_location("run_pilot_strict_json", script_path)
    assert spec is not None and spec.loader is not None
    run_pilot_mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(run_pilot_mod)

    rc = run_pilot_mod.main(
        [
            "--project-root",
            str(project_root),
            "--processed-dir",
            str(processed_root),
            "--outputs-dir",
            str(outputs_root),
        ]
    )
    assert rc == 0

    stdout_text = capsys.readouterr().out
    tp_text = (outputs_root / "pilot" / "throughput_pilot.json").read_text(encoding="utf-8")
    chat_text = (outputs_root / "pilot" / "chat_template_pilot.json").read_text(encoding="utf-8")

    for text in (stdout_text, tp_text, chat_text):
        assert "NaN" not in text
        assert "Infinity" not in text

    tp_data = json.loads(tp_text)
    assert tp_data["runs"][0]["peak_vram_gb"] is None
    assert tp_data["max_peak_vram_gb"] is None

    chat_data = json.loads(chat_text)
    base_metrics = chat_data["results"]["olmo2_7b/base"]
    assert base_metrics["pearson_r"] is None
    assert base_metrics["spearman_r"] is None
    assert base_metrics["first5_mean_diff_bits"] is None

    stdout_data = json.loads(stdout_text)
    assert stdout_data["chat_results"]["olmo2_7b/base"]["pearson_r"] is None


def test_run_pilot_cli_modal_backend(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    import importlib.util

    import posttrain_rt.modal_runner as modal_mod

    project_root = tmp_path / "repo"
    processed_root = project_root / "data" / "processed"
    outputs_root = project_root / "outputs"
    processed_root.mkdir(parents=True)

    multi_calls: list[dict[str, Any]] = []
    single_calls: list[dict[str, Any]] = []

    def _fake_modal_multi(
        *,
        specs: Any,
        corpora: Any,
        mode_outputs: Any,
        processed_root: Path,
        project_root: Path,
        gpu: str,
        force: bool,
    ) -> list[Path]:
        del processed_root, project_root, force
        multi_calls.append({"gpu": gpu, "corpora": list(corpora), "n_specs": len(specs)})
        written: list[Path] = []
        for prompt_mode, mode_out_root in mode_outputs:
            for s in specs:
                shift = 0.25 if (prompt_mode == "minimal_chat" and s.stage == "rlvr") else 0.0
                df = _make_scored_df(
                    [
                        ("provo", "p1", 0, "The", 1, 1.0 + shift),
                        ("provo", "p1", 1, "cat", 1, 2.0 + shift),
                    ]
                )
                written.append(
                    _write_synthetic_provo_output(
                        mode_out_root,
                        s.family,
                        s.stage,
                        prompt_mode,
                        df,
                        elapsed_sec=1.0,
                        peak_vram_gb=14.9,
                        gpu_name="NVIDIA L4",
                    )
                )
        return written

    def _fake_modal_single(
        *,
        specs: Any,
        corpora: Any,
        prompt_mode: str,
        processed_root: Path,
        outputs_root: Path,
        project_root: Path,
        gpu: str,
        force: bool,
        extract_val_logits: bool,
    ) -> list[Path]:
        del processed_root, project_root, force
        single_calls.append(
            {
                "gpu": gpu,
                "corpora": list(corpora),
                "prompt_mode": prompt_mode,
                "extract_val_logits": extract_val_logits,
            }
        )
        df = _make_scored_df([("provo", "p1", 0, "The", 1, 1.0)])
        return [
            _write_synthetic_provo_output(
                outputs_root,
                specs[0].family,
                specs[0].stage,
                prompt_mode,
                df,
                elapsed_sec=0.5,
                peak_vram_gb=14.7,
                gpu_name="NVIDIA A100-SXM4-40GB",
            )
        ]

    monkeypatch.setattr(modal_mod, "run_modal_multi_mode_inference", _fake_modal_multi)
    monkeypatch.setattr(modal_mod, "run_modal_inference", _fake_modal_single)

    script_path = Path(__file__).resolve().parents[1] / "scripts" / "run_pilot.py"
    spec = importlib.util.spec_from_file_location("run_pilot_modal_cli", script_path)
    assert spec is not None and spec.loader is not None
    run_pilot_mod = importlib.util.module_from_spec(spec)
    sys.modules["run_pilot_modal_cli"] = run_pilot_mod
    spec.loader.exec_module(run_pilot_mod)

    rc = run_pilot_mod.main(
        [
            "--backend",
            "modal",
            "--gpu",
            "auto",
            "--project-root",
            str(project_root),
            "--processed-dir",
            str(processed_root),
            "--outputs-dir",
            str(outputs_root),
        ]
    )
    assert rc == 0
    assert len(multi_calls) == 1
    assert multi_calls[0] == {"gpu": "auto", "corpora": ["provo"], "n_specs": 4}
    full_summary = json.loads(capsys.readouterr().out)
    assert full_summary["backend"] == "modal"
    assert full_summary["gpu"] == "auto"

    md_text = (outputs_root / "pilot" / "chat_template_pilot.md").read_text(encoding="utf-8")
    assert "rfetha" not in md_text.lower()
    assert Path.home().name.lower() not in md_text.lower()
    assert str(tmp_path) not in md_text

    outputs_skip = tmp_path / "outputs_skip"
    rc_skip = run_pilot_mod.main(
        [
            "--backend",
            "modal",
            "--gpu",
            "A100",
            "--skip-chat-pilot",
            "--project-root",
            str(project_root),
            "--processed-dir",
            str(processed_root),
            "--outputs-dir",
            str(outputs_skip),
        ]
    )
    assert rc_skip == 0
    assert single_calls == [
        {"gpu": "A100", "corpora": ["provo"], "prompt_mode": "raw", "extract_val_logits": False}
    ]
    skip_summary = json.loads(capsys.readouterr().out)
    assert skip_summary["backend"] == "modal"
    assert skip_summary["skip_chat_pilot"] is True
