from __future__ import annotations

import hashlib
import importlib.util
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest

from posttrain_rt.config import CleaningConfig
from posttrain_rt.corpora import (
    PASSAGES_COLUMNS,
    RT_COLUMNS,
    TEXTS_COLUMNS,
    load_onestop,
    prepare_replication_corpus,
)
from posttrain_rt.lme_cv import ModelingConfig, build_cv_splits, prepare_modeling_frame

_WORDS = ["Alpha", "beta", "gamma", "delta", "epsilon"]


def _write_raw(raw_dir: Path) -> None:
    rows: list[dict[str, object]] = []

    def trial(
        subj: str,
        batch: int,
        art: int,
        par: int,
        lvl: str,
        words: list[str],
        practice: bool = False,
        repeated: bool = False,
    ) -> None:
        for i, w in enumerate(words, start=1):
            rows.append(
                {
                    "participant_id": subj,
                    "article_batch": batch,
                    "article_id": art,
                    "paragraph_id": par,
                    "difficulty_level": lvl,
                    "practice_trial": practice,
                    "repeated_reading_trial": repeated,
                    "question_preview": False,
                    "IA_ID": i,
                    "IA_LABEL": w,
                    "IA_TOP": 100 + 50 * (i // 3),
                    "IA_SKIP": 1 if i == 2 else 0,
                    "IA_FIRST_RUN_DWELL_TIME": "." if i == 2 else 200 + 10 * i,
                    "IA_REGRESSION_PATH_DURATION": "." if i == 2 else 300 + 10 * i,
                    "IA_DWELL_TIME": 0 if i == 2 else 400 + 10 * i,
                }
            )

    for subj in ("s1", "s2", "s3"):
        trial(subj, 1, 1, 1, "Adv", _WORDS)
        trial(subj, 1, 1, 2, "Ele", _WORDS)
        trial(subj, 2, 1, 1, "Ele", _WORDS)  # same article_id, other batch -> other article
    trial("s1", 1, 0, 1, "Adv", _WORDS, practice=True)
    trial("s1", 1, 1, 1, "Adv", _WORDS, repeated=True)
    trial("s4", 1, 1, 1, "Adv", [*_WORDS[:-1], "zeta"])  # deviating word sequence
    raw_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(raw_dir / "ia_Paragraph_ordinary.csv", index=False)


def test_load_onestop_filters_ordinary_first_reading(tmp_path: Path) -> None:
    _write_raw(tmp_path)
    rt, _, _ = load_onestop(tmp_path)
    assert set(rt["subject_id"]) == {"s1", "s2", "s3"}  # s4 deviates; practice/repeat dropped
    assert len(rt) == 3 * 3 * len(_WORDS)
    assert rt["skipped"].sum() == 9
    assert rt.attrs["n_dropped_nonmodal_trials"] == 1
    assert not rt.loc[rt["skipped"], "rt_first_pass"].notna().any()


def test_load_onestop_text_id_article_paragraph_level(tmp_path: Path) -> None:
    _write_raw(tmp_path)
    rt, texts, passages = load_onestop(tmp_path)
    assert set(rt["text_id"]) == {"b1a1__1__adv", "b1a1__2__ele", "b2a1__1__ele"}
    assert set(texts["text_id"]) == set(passages["text_id"]) == set(rt["text_id"])
    assert (rt["corpus"] == "onestop").all() and (rt["modality"] == "eye_tracking").all()


def test_load_onestop_schema_matches_rt_columns(tmp_path: Path) -> None:
    _write_raw(tmp_path)
    rt, texts, passages = load_onestop(tmp_path)
    assert tuple(rt.columns) == RT_COLUMNS
    assert tuple(texts.columns) == TEXTS_COLUMNS
    assert tuple(passages.columns) == PASSAGES_COLUMNS


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_prepare_replication_corpus_leaves_existing_processed_untouched(tmp_path: Path) -> None:
    raw_root = tmp_path / "raw"
    processed = tmp_path / "processed"
    _write_raw(raw_root / "onestop")
    processed.mkdir()
    (processed / "provo_rt.parquet").write_bytes(b"fake-parquet")
    (processed / "corpora_manifest.json").write_text('{"x": 1}\n', encoding="utf-8")
    before = {p.name: _sha(p) for p in processed.iterdir()}

    manifest = prepare_replication_corpus(
        "onestop", tmp_path, raw_root, processed, CleaningConfig()
    )

    assert {p.name: _sha(p) for p in processed.iterdir() if p.name in before} == before
    new = {p.name for p in processed.iterdir()} - set(before)
    assert new == {
        "onestop_rt.parquet",
        "onestop_texts.parquet",
        "onestop_passages.parquet",
        "replication_manifest.json",
    }
    on_disk = json.loads((processed / "replication_manifest.json").read_text(encoding="utf-8"))
    assert on_disk["corpora"]["onestop"]["n_articles"] == 2
    assert on_disk["corpora"] == manifest["corpora"]
    assert str(tmp_path) not in json.dumps(on_disk)


def _onestop_frame() -> pd.DataFrame:
    text_ids = ["b1a1__1__adv", "b1a1__2__ele", "b1a2__1__adv", "b1a2__1__ele"] * 3
    text_ids = sorted(set(text_ids))
    words = ["aa", "bb", "cc", "dd", "ee", "ff"]
    texts, inf, rt = [], [], []
    for tid in text_ids:
        for wid, w in enumerate(words):
            texts.append(
                {"corpus": "onestop", "text_id": tid, "word_id": wid, "word": w,
                 "word_clean": w, "char_start": 0, "char_end": 2, "core_start": 0, "core_end": 2,
                 "word_len": 2, "log_freq": 4.0 + wid, "has_non_alpha": False}
            )
            inf.append(
                {"corpus": "onestop", "text_id": tid, "word_id": wid, "word": w,
                 "n_subtokens": 1, "punctuation_merged": False, "window_boundary": False,
                 "surprisal_t1_00": 1.0 + wid}
            )
            for s in ("s1", "s2"):
                rt.append(
                    {"corpus": "onestop", "modality": "eye_tracking", "subject_id": s,
                     "text_id": tid, "word_id": wid, "word": w, "word_clean": w,
                     "RT": 200.0 + 5 * wid, "rt_first_pass": 200.0 + 5 * wid,
                     "rt_go_past": 250.0, "rt_total": 300.0, "skipped": False,
                     "word_len": 2, "log_freq": 4.0 + wid, "is_oov_freq": False,
                     "position_in_text": wid, "position_in_line": wid, "is_line_initial": False,
                     "is_line_final": False, "is_passage_initial_2": wid < 2,
                     "has_non_alpha": False, "has_attached_punct": False}
                )
    cfg = ModelingConfig(rt_metric="first_pass", exclude_prev_non_alpha=False)
    return prepare_modeling_frame(pd.DataFrame(rt), pd.DataFrame(inf), pd.DataFrame(texts), cfg)


def test_onestop_group_id_is_article_and_folds_never_split_article() -> None:
    frame = _onestop_frame()
    assert set(frame["group_id"]) == {"b1a1", "b1a2"}
    assert frame["is_advanced"].groupby(frame["text_id"]).all().sum() == 2
    for tr, te, _ in build_cv_splits(frame, cv_type="group", n_splits=2, seed=42):
        assert set(frame.iloc[tr]["group_id"]).isdisjoint(set(frame.iloc[te]["group_id"]))
        assert frame.iloc[te]["text_id"].str.split("__").str[0].nunique() == 1


def test_onestop_model_specs_include_is_advanced_only_for_onestop() -> None:
    path = Path(__file__).resolve().parents[1] / "scripts" / "run_lme_cv.py"
    spec = importlib.util.spec_from_file_location("run_lme_cv_onestop", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    onestop = _onestop_frame()
    other = onestop.drop(columns=["is_advanced"])
    for kind in ("linear", "skipped", "quadratic", "random_slopes"):
        for s in module._build_model_specs(onestop, "eye_tracking", kind):
            assert "is_advanced" in s["fixed_cols"]
        for s in module._build_model_specs(other, "eye_tracking", kind):
            assert "is_advanced" not in s["fixed_cols"]
    assert np.isfinite(onestop["y"]).all()


@pytest.mark.slow
def test_real_onestop_rt_has_180_readers_and_30_articles() -> None:
    path = Path(__file__).resolve().parents[1] / "data" / "processed" / "onestop_rt.parquet"
    if not path.is_file():
        pytest.skip("data/processed/onestop_rt.parquet not built")
    rt = pd.read_parquet(path, columns=["subject_id", "text_id"])
    assert rt["subject_id"].nunique() == 180
    assert rt["text_id"].astype(str).str.split("__").str[0].nunique() == 30


def _load_script(name: str) -> object:
    path = Path(__file__).resolve().parents[1] / "scripts" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(f"{name}_onestop_cli", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_cli_inference_accepts_onestop_and_keeps_defaults(tmp_path: Path) -> None:
    mod: Any = _load_script("run_inference")
    args = mod._build_parser(tmp_path).parse_args(
        ["--prompt-mode", "raw", "--corpora", "onestop"]
    )
    assert args.corpora == ["onestop"]
    (tmp_path / "corpora_manifest.json").write_text(
        json.dumps({"active_corpora": ["provo", "onestop"]}), encoding="utf-8"
    )
    assert mod._resolve_default_corpora(tmp_path) == ["provo", "onestop"]
    assert mod._resolve_default_corpora(tmp_path / "none") == [
        "provo", "geco", "meco_en", "natural_stories"
    ]


def test_cli_temperature_accepts_onestop(tmp_path: Path) -> None:
    mod: Any = _load_script("run_temperature")
    args = mod._build_parser(tmp_path).parse_args(["--corpora", "onestop"])
    assert args.corpora == ["onestop"]
    assert mod._build_parser(tmp_path).parse_args([]).corpora is None


def test_cli_colab_worker_accepts_onestop() -> None:
    from posttrain_rt import colab_worker

    args = colab_worker._build_parser().parse_args(
        ["--family", "tulu3_8b", "--stage", "base", "--corpus", "onestop", "--prompt-mode", "raw"]
    )
    assert args.corpus == "onestop"
