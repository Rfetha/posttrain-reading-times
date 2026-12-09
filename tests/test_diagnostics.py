"""Tests for WP2.2 diagnostics/plots and WP2.3 spike/cleaning audit exports."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import matplotlib
import pandas as pd
import pytest

from posttrain_rt.config import CleaningConfig
from posttrain_rt.diagnostics import (
    build_cleaning_audit,
    build_spike_audit,
    compute_stage_summaries,
    plot_entropy_by_stage,
    plot_ppl_by_stage,
)


def _make_inference_df(
    corpus: str,
    text_id: str,
    words: list[str],
    n_subtokens: list[int],
    surprisals: list[float],
    entropy_first: list[float],
    entropy_mean: list[float],
    punctuation_merged: list[bool] | None = None,
    window_boundary: list[bool] | None = None,
) -> pd.DataFrame:
    n = len(words)
    return pd.DataFrame(
        {
            "corpus": pd.Series([corpus] * n, dtype="string"),
            "text_id": pd.Series([text_id] * n, dtype="string"),
            "word_id": pd.Series(list(range(n)), dtype="int32"),
            "word": pd.Series(words, dtype="string"),
            "n_subtokens": pd.Series(n_subtokens, dtype="int16"),
            "punctuation_merged": pd.Series(
                punctuation_merged if punctuation_merged is not None else [False] * n,
                dtype="bool",
            ),
            "window_boundary": pd.Series(
                window_boundary if window_boundary is not None else [False] * n,
                dtype="bool",
            ),
            "surprisal_t1_00": pd.Series(surprisals, dtype="float32"),
            "entropy_first_t1_00": pd.Series(entropy_first, dtype="float32"),
            "entropy_mean_t1_00": pd.Series(entropy_mean, dtype="float32"),
        }
    )


def _write_inference_parquet(
    inference_root: Path,
    family: str,
    stage: str,
    corpus: str,
    df: pd.DataFrame,
) -> Path:
    path = inference_root / family / stage / f"{corpus}.parquet"
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(path, index=False)
    return path


def _make_rt_df(
    corpus: str,
    rows: list[dict[str, object]],
) -> pd.DataFrame:
    records: list[dict[str, object]] = []
    for idx, row in enumerate(rows):
        records.append(
            {
                "corpus": corpus,
                "modality": "et",
                "subject_id": str(row.get("subject_id", f"s{idx % 3}")),
                "text_id": str(row.get("text_id", "t1")),
                "word_id": int(row.get("word_id", idx)),  # type: ignore[arg-type]
                "word": str(row.get("word", f"w{idx}")),
                "word_clean": str(row.get("word_clean", f"w{idx}")),
                "RT": row.get("RT", 250.0),
                "rt_first_pass": row.get("RT", 250.0),
                "rt_go_past": row.get("RT", 250.0),
                "rt_total": row.get("RT", 250.0),
                "skipped": bool(row.get("skipped", False)),
                "word_len": len(str(row.get("word_clean", f"w{idx}"))),
                "log_freq": float(row.get("log_freq", 4.5)),  # type: ignore[arg-type]
                "is_oov_freq": bool(row.get("is_oov_freq", False)),
                "position_in_text": int(row.get("word_id", idx)),  # type: ignore[arg-type]
                "position_in_line": int(row.get("word_id", idx)),  # type: ignore[arg-type]
                "is_line_initial": False,
                "is_line_final": False,
                "is_passage_initial_2": False,
                "has_non_alpha": bool(row.get("has_non_alpha", False)),
                "has_attached_punct": bool(row.get("has_attached_punct", False)),
            }
        )
    return pd.DataFrame(records)


def test_compute_stage_summaries_exact_ppl_and_canonical_order(tmp_path: Path) -> None:
    inf_root = tmp_path / "inference"

    # olmo2_7b/base: multi-subtoken words + one n_subtokens=0 NaN row + one +inf row
    # Valid words: (n_sub=1, s=2.0), (n_sub=3, s=6.0)
    # mean(s) = 4.0 -> ppl_word = 2**4 = 16.0
    # sum(s)/sum(n_sub) = 8.0/4 = 2.0 -> ppl_token = 2**2 = 4.0
    base_df = _make_inference_df(
        corpus="provo",
        text_id="t1",
        words=["the", "unbelievable", "", "bad"],
        n_subtokens=[1, 3, 0, 2],
        surprisals=[2.0, 6.0, float("nan"), float("inf")],
        entropy_first=[1.5, 2.5, float("nan"), 3.0],
        entropy_mean=[1.5, 3.5, float("nan"), 4.0],
    )
    _write_inference_parquet(inf_root, "olmo2_7b", "rlvr", "provo", base_df)
    _write_inference_parquet(inf_root, "olmo2_7b", "base", "provo", base_df)
    _write_inference_parquet(inf_root, "olmo2_7b", "dpo", "provo", base_df)
    _write_inference_parquet(inf_root, "olmo2_7b", "sft", "provo", base_df)

    # Also add olmo3_7b/base on geco with different values
    geco_df = _make_inference_df(
        corpus="geco",
        text_id="t1",
        words=["hello", "world"],
        n_subtokens=[1, 2],
        surprisals=[3.0, 3.0],
        entropy_first=[2.0, 4.0],
        entropy_mean=[2.0, 3.0],
    )
    _write_inference_parquet(inf_root, "olmo3_7b", "base", "geco", geco_df)

    summary = compute_stage_summaries(inf_root)

    expected_cols = [
        "family",
        "stage",
        "corpus",
        "n_words",
        "n_subtokens_total",
        "ppl_word",
        "ppl_token",
        "mean_entropy_first",
        "mean_entropy_mean",
    ]
    assert list(summary.columns) == expected_cols

    olmo2_provo = summary[(summary["family"] == "olmo2_7b") & (summary["corpus"] == "provo")]
    assert olmo2_provo["stage"].tolist() == ["base", "sft", "dpo", "rlvr"]

    row = olmo2_provo.iloc[0]
    assert int(row["n_words"]) == 2
    assert int(row["n_subtokens_total"]) == 4
    assert row["ppl_word"] == pytest.approx(16.0, rel=1e-6)
    assert row["ppl_token"] == pytest.approx(4.0, rel=1e-6)
    assert row["ppl_word"] != pytest.approx(row["ppl_token"])
    assert row["mean_entropy_first"] == pytest.approx(2.0, rel=1e-6)
    assert row["mean_entropy_mean"] == pytest.approx(2.5, rel=1e-6)

    olmo3_geco = summary[(summary["family"] == "olmo3_7b") & (summary["corpus"] == "geco")]
    assert len(olmo3_geco) == 1
    assert olmo3_geco.iloc[0]["ppl_word"] == pytest.approx(8.0, rel=1e-6)
    assert olmo3_geco.iloc[0]["ppl_token"] == pytest.approx(4.0, rel=1e-6)


def test_compute_stage_summaries_empty_root(tmp_path: Path) -> None:
    summary = compute_stage_summaries(tmp_path / "missing_inference")
    assert summary.empty
    assert "ppl_word" in summary.columns
    assert "ppl_token" in summary.columns


def test_plot_ppl_and_entropy_by_stage_creates_300dpi_png(tmp_path: Path) -> None:
    import matplotlib.image as mpimg
    import matplotlib.pyplot as plt

    summary_df = pd.DataFrame(
        [
            {
                "family": fam,
                "stage": stg,
                "corpus": corp,
                "n_words": 100,
                "n_subtokens_total": 140,
                "ppl_word": 12.0 + idx * 1.5 + f_idx,
                "ppl_token": 8.0 + idx * 0.9 + f_idx,
                "mean_entropy_first": 3.5 - idx * 0.2,
                "mean_entropy_mean": 3.2 - idx * 0.15,
            }
            for f_idx, fam in enumerate(["olmo2_7b", "olmo3_7b"])
            for corp in ["provo", "geco"]
            for idx, stg in enumerate(["base", "sft", "dpo", "rlvr"])
        ]
    )

    ppl_path = tmp_path / "diagnostics" / "ppl_by_stage.png"
    ent_path = tmp_path / "diagnostics" / "entropy_by_stage.png"

    ret_ppl = plot_ppl_by_stage(summary_df, ppl_path)
    ret_ent = plot_entropy_by_stage(summary_df, ent_path)

    assert ret_ppl == ppl_path
    assert ret_ent == ent_path
    assert matplotlib.get_backend().lower() == "agg"
    assert plt.get_fignums() == []

    for png_path in (ppl_path, ent_path):
        assert png_path.is_file()
        raw_bytes = png_path.read_bytes()
        assert len(raw_bytes) > 1000
        assert raw_bytes.startswith(b"\x89PNG\r\n\x1a\n")
        assert b"/home/" not in raw_bytes
        img = mpimg.imread(png_path)
        assert img.shape[1] >= 2500  # 300 DPI on 12-inch wide figure

    # Empty summary should still render cleanly without crashing
    empty_ppl = tmp_path / "diagnostics" / "empty_ppl.png"
    empty_ent = tmp_path / "diagnostics" / "empty_ent.png"
    plot_ppl_by_stage(summary_df.iloc[0:0], empty_ppl)
    plot_entropy_by_stage(summary_df.iloc[0:0], empty_ent)
    assert empty_ppl.is_file() and empty_ppl.read_bytes().startswith(b"\x89PNG\r\n\x1a\n")
    assert empty_ent.is_file() and empty_ent.read_bytes().startswith(b"\x89PNG\r\n\x1a\n")
    assert plt.get_fignums() == []


def test_build_spike_audit_flags_zero_subtokens_p999_and_window_boundary_spike(
    tmp_path: Path,
) -> None:
    inf_root = tmp_path / "inference"
    # Create 40 words in passage t1 so sample statistics remain stable even with a +5 sigma spike.
    n_words = 40
    words = [f"w{i}" for i in range(n_words)]
    n_sub = [1] * n_words
    # Alternating baseline [2.0, 3.0] -> mean=2.5, std=0.5
    surprisals = [2.0 if i % 2 == 0 else 3.0 for i in range(n_words)]
    window_boundary = [False] * n_words

    # Row 5: n_subtokens == 0
    n_sub[5] = 0
    surprisals[5] = float("nan")

    # Row 12: window_boundary=True but normal surprisal -> must NOT be flagged
    window_boundary[12] = True
    surprisals[12] = 2.6

    # Row 25: window_boundary=True with +5 sigma spike (mean=2.5, std=0.5 -> 5.5).
    # Passage t2 has an extreme non-boundary word so file-level p99.9 > 5.5,
    # keeping window_boundary_gt_3sd testable independently of p99.9.
    window_boundary[25] = True
    surprisals[25] = 5.5

    df_t1 = _make_inference_df(
        corpus="provo",
        text_id="t1",
        words=words,
        n_subtokens=n_sub,
        surprisals=surprisals,
        entropy_first=[1.5] * n_words,
        entropy_mean=[1.5] * n_words,
        window_boundary=window_boundary,
    )

    # Passage t2 has 1000 normal words [2.0, 3.0] and one non-boundary extreme word (25.0)
    # so file-level p99.9 is > 5.5, separating window-boundary spike from p99.9 spike!
    n_t2 = 1000
    s_t2 = [2.0 if i % 2 == 0 else 3.0 for i in range(n_t2)]
    s_t2[500] = 25.0
    s_t2[501] = 24.0
    df_t2 = _make_inference_df(
        corpus="provo",
        text_id="t2",
        words=[f"v{i}" for i in range(n_t2)],
        n_subtokens=[1] * n_t2,
        surprisals=s_t2,
        entropy_first=[1.5] * n_t2,
        entropy_mean=[1.5] * n_t2,
    )

    combined = pd.concat([df_t1, df_t2], ignore_index=True)
    _write_inference_parquet(inf_root, "olmo2_7b", "base", "provo", combined)

    out_csv = tmp_path / "diagnostics" / "spike_audit.csv"
    audit_df = build_spike_audit(inf_root, out_csv)

    assert out_csv.is_file()
    csv_text = out_csv.read_text(encoding="utf-8")
    assert "/home/" not in csv_text
    assert str(tmp_path) not in csv_text

    assert "spike_reason" in audit_df.columns
    # Row 5 (t1): zero_subtokens
    r5 = audit_df[(audit_df["text_id"] == "t1") & (audit_df["word_id"] == 5)]
    assert len(r5) == 1
    assert "zero_subtokens" in str(r5.iloc[0]["spike_reason"])

    # Row 12 (t1): window_boundary=True, normal surprisal -> NOT flagged
    r12 = audit_df[(audit_df["text_id"] == "t1") & (audit_df["word_id"] == 12)]
    assert len(r12) == 0

    # Row 25 (t1): window_boundary=True +5 sigma spike -> flagged
    r25 = audit_df[(audit_df["text_id"] == "t1") & (audit_df["word_id"] == 25)]
    assert len(r25) == 1
    assert "window_boundary" in str(r25.iloc[0]["spike_reason"])

    # Row 500 (t2): > p99.9 -> flagged
    r500 = audit_df[(audit_df["text_id"] == "t2") & (audit_df["word_id"] == 500)]
    assert len(r500) == 1
    assert "p99_9" in str(r500.iloc[0]["spike_reason"])


def test_build_cleaning_audit_joins_flags_caps_and_no_home_paths(tmp_path: Path) -> None:
    rows: list[dict[str, object]] = [
        # Clean row -> must NOT appear
        {"word_id": 0, "word": "hello", "word_clean": "hello", "RT": 250.0},
        # has_attached_punct
        {
            "word_id": 1,
            "word": "hello,",
            "word_clean": "hello",
            "RT": 250.0,
            "has_attached_punct": True,
        },
        # has_non_alpha
        {
            "word_id": 2,
            "word": "123",
            "word_clean": "123",
            "RT": 250.0,
            "has_non_alpha": True,
        },
        # is_oov_freq
        {
            "word_id": 3,
            "word": "zxqwert",
            "word_clean": "zxqwert",
            "RT": 250.0,
            "is_oov_freq": True,
        },
        # punctuation_merged via inf_df
        {"word_id": 4, "word": "world.", "word_clean": "world", "RT": 250.0},
        # RT < min_rt_ms (50.0)
        {"word_id": 5, "word": "fast", "word_clean": "fast", "RT": 25.0},
        # RT > max_rt_ms (3000.0)
        {"word_id": 6, "word": "slow", "word_clean": "slow", "RT": 4200.0},
        # NaN RT with no other flags -> must NOT appear
        {"word_id": 7, "word": "skip", "word_clean": "skip", "RT": float("nan")},
    ]
    rt_df = _make_rt_df("provo", rows)
    inf_df = _make_inference_df(
        corpus="provo",
        text_id="t1",
        words=[str(r["word"]) for r in rows],
        n_subtokens=[1] * len(rows),
        surprisals=[2.0] * len(rows),
        entropy_first=[1.0] * len(rows),
        entropy_mean=[1.0] * len(rows),
        punctuation_merged=[i == 4 for i in range(len(rows))],
    )

    out_csv = tmp_path / "diagnostics" / "cleaning_audit_provo.csv"
    audit_df = build_cleaning_audit(rt_df, inf_df, out_csv, cfg=CleaningConfig(), max_rows=500)

    assert out_csv.is_file()
    csv_text = out_csv.read_text(encoding="utf-8")
    assert "/home/" not in csv_text
    assert str(tmp_path) not in csv_text

    assert set(audit_df["word_id"].tolist()) == {1, 2, 3, 4, 5, 6}
    assert "audit_reason" in audit_df.columns
    reasons_by_id = dict(zip(audit_df["word_id"], audit_df["audit_reason"], strict=True))
    assert "has_attached_punct" in str(reasons_by_id[1])
    assert "has_non_alpha" in str(reasons_by_id[2])
    assert "is_oov_freq" in str(reasons_by_id[3])
    assert "punctuation_merged" in str(reasons_by_id[4])
    assert "rt" in str(reasons_by_id[5]).lower()
    assert "rt" in str(reasons_by_id[6]).lower()

    # Deterministic capping at max_rows
    many_rows = [
        {"word_id": i, "word": f"x{i}", "word_clean": f"x{i}", "RT": 20.0, "is_oov_freq": True}
        for i in range(25)
    ]
    many_rt = _make_rt_df("provo", many_rows)
    cap_csv_a = tmp_path / "diagnostics" / "cap_a.csv"
    cap_csv_b = tmp_path / "diagnostics" / "cap_b.csv"
    res_a = build_cleaning_audit(many_rt, None, cap_csv_a, max_rows=7)
    shuffled_rt = many_rt.sample(frac=1.0, random_state=99)
    res_b = build_cleaning_audit(shuffled_rt, None, cap_csv_b, max_rows=7)
    assert len(res_a) == 7
    assert res_a["word_id"].tolist() == res_b["word_id"].tolist()
    assert not res_a["punctuation_merged"].any()


def test_run_diagnostics_cli_end_to_end(tmp_path: Path) -> None:
    inf_dir = tmp_path / "outputs" / "inference"
    proc_dir = tmp_path / "data" / "processed"
    out_dir = tmp_path / "outputs" / "diagnostics"
    proc_dir.mkdir(parents=True, exist_ok=True)

    provo_inf = _make_inference_df(
        corpus="provo",
        text_id="t1",
        words=["alpha", "beta", "gamma"],
        n_subtokens=[1, 2, 0],
        surprisals=[2.0, 4.0, float("nan")],
        entropy_first=[1.0, 2.0, float("nan")],
        entropy_mean=[1.0, 2.5, float("nan")],
        punctuation_merged=[False, True, False],
    )
    _write_inference_parquet(inf_dir, "olmo2_7b", "base", "provo", provo_inf)
    _write_inference_parquet(inf_dir, "olmo2_7b", "sft", "provo", provo_inf)

    provo_rt = _make_rt_df(
        "provo",
        [
            {"word_id": 0, "word": "alpha", "word_clean": "alpha", "RT": 250.0},
            {"word_id": 1, "word": "beta", "word_clean": "beta", "RT": 250.0},
            {
                "word_id": 2,
                "word": "gamma!",
                "word_clean": "gamma",
                "RT": 20.0,
                "has_attached_punct": True,
            },
        ],
    )
    geco_rt = _make_rt_df(
        "geco",
        [
            {"word_id": 0, "word": "one", "word_clean": "one", "RT": 4000.0, "is_oov_freq": True},
        ],
    )
    provo_rt.to_parquet(proc_dir / "provo_rt.parquet", index=False)
    geco_rt.to_parquet(proc_dir / "geco_rt.parquet", index=False)

    script_path = Path(__file__).resolve().parents[1] / "scripts" / "run_diagnostics.py"
    spec = importlib.util.spec_from_file_location("run_diagnostics_script", script_path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    rc = module.main(
        [
            "--inference-dir",
            str(inf_dir),
            "--processed-dir",
            str(proc_dir),
            "--out-dir",
            str(out_dir),
        ]
    )
    assert rc == 0
    assert (out_dir / "ppl_by_stage.png").is_file()
    assert (out_dir / "entropy_by_stage.png").is_file()
    assert (out_dir / "spike_audit.csv").is_file()
    assert (out_dir / "cleaning_audit_provo.csv").is_file()
    assert (out_dir / "cleaning_audit_geco.csv").is_file()
