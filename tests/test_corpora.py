from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import openpyxl
import pandas as pd
import pytest
import rdata
import requests

from posttrain_rt.config import CleaningConfig
from posttrain_rt.corpora import (
    _clean_id_series,
    _compute_line_flags,
    _parse_bool_series,
    apply_cleaning_filters,
    build_validation_subset,
    download_corpus,
    finalize_corpus_tables,
    load_dundee,
    load_geco,
    load_meco_en,
    load_natural_stories,
    load_provo,
    prepare_all_corpora,
    reconstruct_passage_offsets,
    strip_edge_punct,
)


def test_strip_edge_punct_unicode_and_internal_marks() -> None:
    assert strip_edge_punct("(don't),") == ("don't", 1, 6)
    assert strip_edge_punct("“well-known”—") == ("well-known", 1, 11)
    assert strip_edge_punct("...") == ("", 0, 0)
    assert strip_edge_punct("") == ("", 0, 0)
    assert strip_edge_punct("Hello") == ("hello", 0, 5)
    assert strip_edge_punct("James'") == ("james", 0, 5)
    assert strip_edge_punct("«bonjour!»") == ("bonjour", 1, 8)


def test_reconstruct_passage_offsets_detached_punct() -> None:
    words = ["Hello", ",", "world", "!"]
    text_full, offsets = reconstruct_passage_offsets(words)
    assert text_full == "Hello, world!"
    assert offsets == [
        (0, 5, 0, 5),
        (5, 6, 5, 5),
        (7, 12, 7, 12),
        (12, 13, 12, 12),
    ]
    for w, (cs, ce, _, _) in zip(words, offsets, strict=True):
        assert text_full[cs:ce] == w

    mixed = ["(", "don't", ")", ",", "2026", "..."]
    mixed_text, mixed_offsets = reconstruct_passage_offsets(mixed)
    assert mixed_text == "( don't), 2026..."
    for w, (cs, ce, core_s, core_e) in zip(mixed, mixed_offsets, strict=True):
        assert mixed_text[cs:ce] == w
        clean, _, _ = strip_edge_punct(w)
        assert mixed_text[core_s:core_e].lower() == clean


def test_finalize_and_apply_cleaning_filters_canonical_skipped() -> None:
    raw_rt = pd.DataFrame(
        {
            "subject_id": ["S1"] * 11,
            "text_id": ["T1"] * 11,
            "word_id": list(range(11)),
            "word": [
                "The",
                "the",
                "zxqvblorp",
                "(don't),",
                "2026",
                "zero",
                "nanfp",
                "fast",
                "slow",
                "lineini",
                "linefin",
            ],
            "rt_first_pass": [
                200.0,
                180.0,
                240.0,
                210.0,
                220.0,
                0.0,
                float("nan"),
                49.0,
                3001.0,
                200.0,
                200.0,
            ],
            "rt_go_past": [
                220.0,
                180.0,
                260.0,
                210.0,
                220.0,
                150.0,
                190.0,
                49.0,
                3001.0,
                200.0,
                200.0,
            ],
            "rt_total": [
                250.0,
                180.0,
                300.0,
                210.0,
                220.0,
                150.0,
                190.0,
                49.0,
                3001.0,
                200.0,
                200.0,
            ],
            "skipped": [False] * 11,
            "position_in_line": [0, 1, 2, 3, 4, 5, 6, 7, 8, 0, 9],
            "is_line_initial": [
                False,
                False,
                False,
                False,
                False,
                False,
                False,
                False,
                False,
                True,
                False,
            ],
            "is_line_final": [
                False,
                False,
                False,
                False,
                False,
                False,
                False,
                False,
                False,
                False,
                True,
            ],
        }
    )

    rt_df, texts_df, passages_df = finalize_corpus_tables(raw_rt, "provo", "eye_tracking")

    expected_rt_cols = [
        "corpus",
        "modality",
        "subject_id",
        "text_id",
        "word_id",
        "word",
        "word_clean",
        "RT",
        "rt_first_pass",
        "rt_go_past",
        "rt_total",
        "skipped",
        "word_len",
        "log_freq",
        "is_oov_freq",
        "position_in_text",
        "position_in_line",
        "is_line_initial",
        "is_line_final",
        "is_passage_initial_2",
        "has_non_alpha",
        "has_attached_punct",
    ]
    assert list(rt_df.columns) == expected_rt_cols
    assert str(rt_df["corpus"].dtype) == "string"
    assert str(rt_df["word_id"].dtype) == "int32"
    assert str(rt_df["RT"].dtype) == "float32"
    assert str(rt_df["skipped"].dtype) == "bool"
    assert str(rt_df["word_len"].dtype) == "int16"
    assert str(rt_df["log_freq"].dtype) == "float32"
    assert str(rt_df["position_in_line"].dtype) == "int16"

    assert list(texts_df.columns) == [
        "corpus",
        "text_id",
        "word_id",
        "word",
        "word_clean",
        "char_start",
        "char_end",
        "core_start",
        "core_end",
    ]
    assert str(texts_df["char_start"].dtype) == "int32"
    assert list(passages_df.columns) == ["corpus", "text_id", "text_full"]
    assert len(passages_df) == 1

    # Canonical skipped rows: 0.0 and NaN in rt_first_pass become skipped=True and NaN in all RTs
    for idx in (5, 6):
        assert bool(rt_df.loc[idx, "skipped"]) is True
        for col in ("RT", "rt_first_pass", "rt_go_past", "rt_total"):
            assert np.isnan(rt_df.loc[idx, col])

    assert bool(rt_df.loc[1, "is_oov_freq"]) is False
    assert bool(rt_df.loc[2, "is_oov_freq"]) is True
    assert bool(rt_df.loc[3, "has_attached_punct"]) is True
    assert bool(rt_df.loc[3, "has_non_alpha"]) is False
    assert bool(rt_df.loc[4, "has_non_alpha"]) is True
    assert bool(rt_df.loc[0, "is_passage_initial_2"]) is True
    assert bool(rt_df.loc[1, "is_passage_initial_2"]) is True
    assert bool(rt_df.loc[2, "is_passage_initial_2"]) is False

    cleaned = apply_cleaning_filters(rt_df, CleaningConfig())
    assert list(cleaned["word_id"]) == [2, 3]

    cleaned_gopast = apply_cleaning_filters(rt_df, CleaningConfig(primary_rt_metric="go_past"))
    assert list(cleaned_gopast["word_id"]) == [2, 3]
    assert float(cleaned_gopast.loc[0, "RT"]) == pytest.approx(260.0)


def _write_synthetic_raw_tree(raw_root: Path) -> None:
    # 1) Provo CSV (Word_Number intentionally starts at 2 to verify 0-based normalization)
    provo_dir = raw_root / "provo"
    provo_dir.mkdir(parents=True, exist_ok=True)
    provo_rows = []
    words_provo = ["Alpha", "beta,", "gamma", "delta", "."]
    for subj in ("Sub01", "Sub02"):
        for idx, w in enumerate(words_provo, start=2):
            skip = 1 if (subj == "Sub01" and idx == 3) else 0
            provo_rows.append(
                {
                    "Participant_ID": subj,
                    "Text_ID": 1,
                    "Word_Number": idx,
                    "Word": w,
                    "IA_FIRST_RUN_DWELL_TIME": "NA" if skip else 210.0 + idx,
                    "IA_REGRESSION_PATH_DURATION": "NA" if skip else 230.0 + idx,
                    "IA_DWELL_TIME": "NA" if skip else 250.0 + idx,
                    "IA_SKIP": skip,
                    "Word_In_Sentence_Number": idx - 1,
                    "IA_TOP": 70 if idx < 5 else 150,
                }
            )
    pd.DataFrame(provo_rows).to_csv(
        provo_dir / "Provo_Corpus-Eyetracking_Data.csv", index=False
    )

    # 2) GECO .xlsx via openpyxl (includes 1-1-10 after 1-1-2 ordering check)
    geco_dir = raw_root / "geco"
    geco_dir.mkdir(parents=True, exist_ok=True)
    wb = openpyxl.Workbook()
    ws = wb.active
    assert ws is not None
    ws.append(
        [
            "PP_NR",
            "PART",
            "TRIAL",
            "WORD_ID",
            "WORD",
            "WORD_GAZE_DURATION",
            "WORD_GO_PAST_TIME",
            "WORD_TOTAL_READING_TIME",
            "WORD_SKIP",
            "WORD_LINE_NUMBER",
        ]
    )
    geco_words = [
        ("1-1-1", "One", 190, 190, 190, 0, 1),
        ("1-1-2", "two", 200, 210, 220, 0, 1),
        ("1-1-3", "three", 205, 205, 205, 0, 1),
        ("1-1-10", "ten.", 240, 260, 280, 0, 2),
    ]
    for pp in ("pp01", "pp02"):
        for wid, w, gz, gp, tot, sk, ln in geco_words:
            ws.append([pp, 1, 1, wid, w, gz, gp, tot, sk, ln])
    wb.save(geco_dir / "MonolingualReadingData.xlsx")

    mat_wb = openpyxl.Workbook()
    mat_ws = mat_wb.active
    assert mat_ws is not None
    mat_ws.title = "ALL"
    mat_ws.append(["WORD_ID", "PART", "TRIAL", "WORD"])
    for wid, w, *_ in geco_words:
        mat_ws.append([wid, 1, 1, w])
    mat_wb.save(geco_dir / "EnglishMaterial.xlsx")

    # 3) MECO-EN .rda (contains both "en" and "de"; "de" must be filtered out)
    meco_dir = raw_root / "meco_en"
    meco_dir.mkdir(parents=True, exist_ok=True)
    meco_df = pd.DataFrame(
        {
            "lang": pd.Series(["en", "en", "en", "en", "de", "de"], dtype=object),
            "uniform_id": pd.Series(
                ["en_1", "en_1", "en_1", "en_1", "de_1", "de_1"], dtype=object
            ),
            "trialid": np.array([1, 1, 1, 1, 1, 1], dtype=np.int32),
            "ianum": np.array([1, 2, 3, 4, 1, 2], dtype=np.int32),
            "ia": pd.Series(
                ["First", "second", "third", "fourth.", "Eins", "zwei"], dtype=object
            ),
            "firstrun.dur": np.array([170.0, 195.0, 0.0, 250.0, 180.0, 190.0]),
            "firstrun.gopast": np.array([170.0, 205.0, 100.0, 280.0, 180.0, 190.0]),
            "dur": np.array([170.0, 220.0, 100.0, 300.0, 180.0, 190.0]),
            "firstrun.skip": np.array([0, 0, 1, 0, 0, 0], dtype=np.int32),
        }
    )
    rdata.write_rda(meco_dir / "joint_data_trimmed.rda", {"joint.data": meco_df})

    # 4) Natural Stories .tsv + .tok
    ns_dir = raw_root / "natural_stories"
    ns_dir.mkdir(parents=True, exist_ok=True)
    ns_words = ["If", "you", "journey", "far", "away."]
    pd.DataFrame(
        {
            "word": ns_words,
            "zone": [1, 2, 3, 4, 5],
            "item": [1, 1, 1, 1, 1],
        }
    ).to_csv(ns_dir / "all_stories.tok", sep="\t", index=False)
    ns_rt_rows = []
    for worker in ("W1", "W2"):
        for z, w in enumerate(ns_words, start=1):
            ns_rt_rows.append(
                {
                    "WorkerId": worker,
                    "item": 1,
                    "zone": z,
                    "RT": 300 + z * 10,
                    "word": w,
                }
            )
    pd.DataFrame(ns_rt_rows).to_csv(ns_dir / "processed_RTs.tsv", sep="\t", index=False)

    # 5) Empty Dundee folder
    (raw_root / "dundee").mkdir(parents=True, exist_ok=True)


def test_synthetic_loaders_provo_geco_meco_natural_stories_and_dundee_fallback(
    tmp_path: Path,
) -> None:
    raw_root = tmp_path / "data" / "raw"
    _write_synthetic_raw_tree(raw_root)

    provo_rt, provo_texts, provo_passages = load_provo(raw_root / "provo")
    assert provo_passages["text_full"].iloc[0] == "Alpha beta, gamma delta."
    assert list(provo_texts["word_id"]) == [0, 1, 2, 3, 4]
    skipped_row = provo_rt[(provo_rt["subject_id"] == "Sub01") & (provo_rt["word_id"] == 1)]
    assert bool(skipped_row["skipped"].iloc[0]) is True
    assert np.isnan(skipped_row["RT"].iloc[0])

    geco_rt, geco_texts, geco_passages = load_geco(raw_root / "geco")
    assert list(geco_texts["word"]) == ["One", "two", "three", "ten."]
    assert geco_passages["text_full"].iloc[0] == "One two three ten."
    assert bool(geco_rt.loc[geco_rt["word"] == "three", "is_line_final"].iloc[0]) is True
    assert bool(geco_rt.loc[geco_rt["word"] == "ten.", "is_line_initial"].iloc[0]) is True

    meco_rt, meco_texts, _ = load_meco_en(raw_root / "meco_en")
    assert set(meco_rt["subject_id"].unique()) == {"en_1"}
    assert list(meco_texts["word"]) == ["First", "second", "third", "fourth."]

    ns_rt, ns_texts, ns_passages = load_natural_stories(raw_root / "natural_stories")
    assert set(ns_rt["modality"].unique()) == {"spr"}
    assert ns_rt["rt_first_pass"].isna().all()
    assert ns_rt["rt_go_past"].isna().all()
    assert (ns_rt["RT"] == ns_rt["rt_total"]).all()
    assert ns_passages["text_full"].iloc[0] == "If you journey far away."
    assert len(ns_texts) == 5

    # Dundee empty -> None; non-empty -> NotImplementedError
    assert load_dundee(raw_root / "dundee") is None
    assert load_dundee(tmp_path / "nonexistent_dundee") is None
    (raw_root / "dundee" / "tx01.dat").write_text("placeholder\n", encoding="utf-8")
    with pytest.raises(NotImplementedError):
        load_dundee(raw_root / "dundee")

    # Restore empty dundee and test prepare_all_corpora end-to-end
    (raw_root / "dundee" / "tx01.dat").unlink()
    processed_root = tmp_path / "data" / "processed"
    diagnostics_root = tmp_path / "outputs" / "diagnostics"
    manifest = prepare_all_corpora(
        raw_root=raw_root,
        processed_root=processed_root,
        diagnostics_root=diagnostics_root,
        project_root=tmp_path,
        download=False,
    )

    assert manifest["fourth_corpus_mode"] == "natural_stories_fallback"
    assert manifest["active_corpora"] == ["provo", "geco", "meco_en", "natural_stories"]
    manifest_text = (processed_root / "corpora_manifest.json").read_text(encoding="utf-8")
    loaded_manifest = json.loads(manifest_text)
    assert loaded_manifest["fourth_corpus_mode"] == "natural_stories_fallback"
    assert "/home/" not in manifest_text
    assert Path.home().name not in manifest_text
    assert (processed_root / "validation_subset.parquet").exists()
    assert (processed_root / "validation_passages.parquet").exists()
    assert (diagnostics_root / "corpora_summary.csv").exists()
    for c in ("provo", "geco", "meco_en", "natural_stories"):
        assert (processed_root / f"{c}_rt.parquet").exists()
        assert (processed_root / f"{c}_texts.parquet").exists()
        assert (processed_root / f"{c}_passages.parquet").exists()


def test_build_validation_subset_starts_at_word_zero_and_deterministic() -> None:
    texts_by_corpus: dict[str, pd.DataFrame] = {}
    passages_by_corpus: dict[str, pd.DataFrame] = {}

    for corpus in ("provo", "geco"):
        text_rows = []
        passage_rows = []
        for p_idx in range(1, 5):
            tid = f"t{p_idx}"
            words = [f"{corpus}_{p_idx}_w{k}" for k in range(15)]
            full_text, offsets = reconstruct_passage_offsets(words)
            passage_rows.append({"corpus": corpus, "text_id": tid, "text_full": full_text})
            for wid, (w, (cs, ce, core_s, core_e)) in enumerate(
                zip(words, offsets, strict=True)
            ):
                clean, _, _ = strip_edge_punct(w)
                text_rows.append(
                    {
                        "corpus": corpus,
                        "text_id": tid,
                        "word_id": wid,
                        "word": w,
                        "word_clean": clean,
                        "char_start": cs,
                        "char_end": ce,
                        "core_start": core_s,
                        "core_end": core_e,
                    }
                )
        texts_by_corpus[corpus] = pd.DataFrame(text_rows)
        passages_by_corpus[corpus] = pd.DataFrame(passage_rows)

    vt1, vp1 = build_validation_subset(
        texts_by_corpus, passages_by_corpus, seed=42, target_words_per_corpus=20
    )
    vt2, vp2 = build_validation_subset(
        texts_by_corpus, passages_by_corpus, seed=42, target_words_per_corpus=20
    )

    pd.testing.assert_frame_equal(vt1, vt2)
    pd.testing.assert_frame_equal(vp1, vp2)

    passage_lookup = {
        (row["corpus"], row["text_id"]): row["text_full"]
        for _, row in vp1.iterrows()
    }
    for corpus in ("provo", "geco"):
        sub = vt1[vt1["corpus"] == corpus]
        assert len(sub) == 20
        for tid, grp in sub.groupby("text_id", sort=False):
            wids = grp["word_id"].tolist()
            assert wids[0] == 0
            assert wids == list(range(len(wids)))
            full_slice = passage_lookup[(corpus, tid)]
            assert len(full_slice) == int(grp["char_end"].iloc[-1])
            for _, row in grp.iterrows():
                assert full_slice[row["char_start"] : row["char_end"]] == row["word"]


def test_download_corpus_cleans_part_file_on_network_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    class FailingResponse:
        status_code = 200

        def raise_for_status(self) -> None:
            return None

        def iter_content(self, chunk_size: int = 8192) -> Any:
            yield b"partial-bytes-before-drop"
            raise requests.ConnectionError("Simulated mid-stream drop")

        def __enter__(self) -> FailingResponse:
            return self

        def __exit__(self, *args: object) -> None:
            return None

    def fake_get(*args: object, **kwargs: object) -> FailingResponse:
        return FailingResponse()

    monkeypatch.setattr(requests, "get", fake_get)

    raw_dir = tmp_path / "natural_stories"
    with pytest.raises(requests.ConnectionError):
        download_corpus("natural_stories", raw_dir)

    assert not list(raw_dir.glob("*.part"))
    assert not (raw_dir / "processed_RTs.tsv").exists()


def test_download_corpus_osf_recursive_and_skip_cached(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls: list[str] = []

    class FakeResp:
        def __init__(self, payload: dict[str, Any] | None = None, content: bytes = b"") -> None:
            self._payload = payload
            self._content = content
            self.status_code = 200

        def raise_for_status(self) -> None:
            return None

        def json(self) -> dict[str, Any]:
            assert self._payload is not None
            return self._payload

        def iter_content(self, chunk_size: int = 8192) -> Any:
            if self._content:
                yield self._content

        def __enter__(self) -> FakeResp:
            return self

        def __exit__(self, *args: object) -> None:
            return None

    routes: dict[str, FakeResp] = {
        "https://api.osf.io/v2/nodes/3527a/files/osfstorage/": FakeResp(
            payload={
                "data": [
                    {
                        "attributes": {"kind": "folder", "name": "release 1.0"},
                        "links": {},
                        "relationships": {
                            "files": {
                                "links": {"related": {"href": "https://api.osf.io/v2/meco/r1/"}}
                            }
                        },
                    }
                ],
                "links": {"next": None},
            }
        ),
        "https://api.osf.io/v2/meco/r1/": FakeResp(
            payload={
                "data": [
                    {
                        "attributes": {"kind": "file", "name": "joint_data_trimmed.rda"},
                        "links": {"download": "https://osf.io/download/meco12/"},
                        "relationships": {},
                    }
                ],
                "links": {"next": None},
            }
        ),
        "https://osf.io/download/meco12/": FakeResp(content=b"FAKE_RDA_BYTES"),
    }

    def fake_get(url: str, *args: object, **kwargs: object) -> FakeResp:
        calls.append(url)
        return routes[url]

    monkeypatch.setattr(requests, "get", fake_get)

    meco_dir = tmp_path / "meco_en"
    out_dir = download_corpus("meco_en", meco_dir)
    assert out_dir == meco_dir
    assert (meco_dir / "joint_data_trimmed.rda").read_bytes() == b"FAKE_RDA_BYTES"
    assert not list(meco_dir.glob("*.part"))
    assert len(calls) == 3

    # Second call with force=False should skip network requests
    calls.clear()
    download_corpus("meco_en", meco_dir, force=False)
    assert calls == []


def test_prepare_corpora_cli_no_download(tmp_path: Path) -> None:
    import subprocess
    import sys

    raw_root = tmp_path / "data" / "raw"
    processed_root = tmp_path / "data" / "processed"
    diagnostics_root = tmp_path / "outputs" / "diagnostics"
    _write_synthetic_raw_tree(raw_root)

    script_path = Path(__file__).resolve().parents[1] / "scripts" / "prepare_corpora.py"
    proc = subprocess.run(
        [
            sys.executable,
            str(script_path),
            "--corpora",
            "provo",
            "natural_stories",
            "--rt-metric",
            "go_past",
            "--no-download",
            "--project-root",
            str(tmp_path),
            "--raw-dir",
            str(raw_root),
            "--processed-dir",
            str(processed_root),
            "--diagnostics-dir",
            str(diagnostics_root),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    provo_rt = pd.read_parquet(processed_root / "provo_rt.parquet")
    non_skipped = provo_rt[~provo_rt["skipped"]].iloc[0]
    assert float(non_skipped["RT"]) == pytest.approx(float(non_skipped["rt_go_past"]))
    assert (diagnostics_root / "corpora_summary.csv").exists()


def test_parse_bool_and_clean_id_handle_numpy_float32_nan_and_pd_na() -> None:
    bool_series = pd.Series(
        [np.float32("nan"), pd.NA, None, 0, 1, "1", "false"], dtype=object
    )
    parsed_bools = _parse_bool_series(bool_series)
    assert parsed_bools.tolist() == [False, False, False, False, True, True, False]

    id_series = pd.Series(
        [np.float32("nan"), pd.NA, None, 1, 2.0, "Sub01"], dtype=object
    )
    cleaned_ids = _clean_id_series(id_series)
    assert cleaned_ids.tolist() == ["", "", "", "1", "2", "Sub01"]


def test_compute_line_flags_handles_non_contiguous_index() -> None:
    df = pd.DataFrame(
        {
            "subject_id": ["S1", "S1", "S1", "S1"],
            "text_id": ["T1", "T1", "T1", "T1"],
            "word_id": [0, 1, 2, 3],
            "line": [1, 1, np.nan, 2],
        },
        index=[10, 25, 40, 99],
    )
    pos, init, final = _compute_line_flags(df, ["subject_id", "text_id"], "line")
    assert pos.index.tolist() == [10, 25, 40, 99]
    assert pos.tolist() == [0, 1, -1, 0]
    assert init.tolist() == [True, False, False, True]
    assert final.tolist() == [False, True, False, True]


def test_load_natural_stories_unescaped_quotes_and_fallback_notna(tmp_path: Path) -> None:
    ns_dir = tmp_path / "natural_stories"
    ns_dir.mkdir(parents=True)

    # Raw TSVs in Natural Stories contain unpaired opening/closing quotes on token rows.
    (ns_dir / "all_stories.tok").write_text(
        "item\tzone\tword\n"
        '1\t1\t"Hello\n'
        '1\t2\tworld"\n'
        "1\t3\tshe\n"
        "1\t4\tsaid.\n",
        encoding="utf-8",
    )
    (ns_dir / "processed_RTs.tsv").write_text(
        "WorkerId\titem\tzone\tRT\tword\n"
        'W1\t1\t1\t310\t"Hello\n'
        'W1\t1\t2\t320\tworld"\n'
        "W1\t1\t3\t290\tshe\n"
        "W1\t1\t4\t330\tsaid.\n",
        encoding="utf-8",
    )

    rt_df, texts_df, passages_df = load_natural_stories(ns_dir)
    assert list(texts_df["word"]) == ['"Hello', 'world"', "she", "said."]
    assert passages_df["text_full"].iloc[0] == '"Hello world" she said.'
    assert len(rt_df) == 4

    # Fallback branch without all_stories.tok: unpaired quotes + short row (NaN word) guarded.
    (ns_dir / "all_stories.tok").unlink()
    (ns_dir / "processed_RTs.tsv").write_text(
        "WorkerId\titem\tzone\tRT\tword\n"
        'W1\t1\t1\t310\t"Hello\n'
        'W1\t1\t2\t320\tworld"\n'
        "W1\t1\t3\t290\n"
        "W1\t1\t4\t330\tsaid.\n",
        encoding="utf-8",
    )

    fb_rt, fb_texts, fb_passages = load_natural_stories(ns_dir)
    assert list(fb_texts["word"]) == ['"Hello', 'world"', "said."]
    assert "nan" not in fb_texts["word"].tolist()
    assert fb_passages["text_full"].iloc[0] == '"Hello world" said.'
    assert len(fb_rt) == 3


def test_load_geco_legend_multisheet_material_fallback_and_required_rt(tmp_path: Path) -> None:
    # (a) MonolingualReadingData.xlsx has LEGEND first + split Part1 and Part2 sheets.
    geco_multi_dir = tmp_path / "geco_multi"
    geco_multi_dir.mkdir(parents=True)
    wb = openpyxl.Workbook()
    legend_ws = wb.active
    assert legend_ws is not None
    legend_ws.title = "LEGEND"
    legend_ws.append(["Column", "Description"])
    legend_ws.append(["PP_NR", "Participant ID"])
    legend_ws.append(["PART", "Reading part number"])

    p1_ws = wb.create_sheet("Part1")
    p1_ws.append(["PP_NR", "PART", "TRIAL", "WORD_ID", "WORD", "WORD_GAZE_DURATION", "WORD_LINE"])
    p1_ws.append(["pp01", 1, 1, "1-1-1", "First", 180, 1])
    p1_ws.append(["pp01", 1, 1, "1-1-2", "part.", 210, 1])

    p2_ws = wb.create_sheet("Part2")
    p2_ws.append(["PP_NR", "PART", "TRIAL", "WORD_ID", "WORD", "WORD_GAZE_DURATION", "WORD_LINE"])
    p2_ws.append(["pp01", 2, 1, "2-1-1", "Second", 190, 1])
    p2_ws.append(["pp01", 2, 1, "2-1-2", "part.", 220, 1])
    wb.save(geco_multi_dir / "MonolingualReadingData.xlsx")

    rt_multi, texts_multi, passages_multi = load_geco(geco_multi_dir)
    assert list(passages_multi["text_id"]) == ["1", "2"]
    assert list(passages_multi["text_full"]) == ["First part.", "Second part."]
    assert list(texts_multi["word"]) == ["First", "part.", "Second", "part."]
    assert len(rt_multi) == 4

    # (b) EnglishMaterial.xlsx fallback join when WORD is absent & raw_word_id has whitespace.
    geco_mat_dir = tmp_path / "geco_mat"
    geco_mat_dir.mkdir(parents=True)
    wb_no_word = openpyxl.Workbook()
    ws_no_word = wb_no_word.active
    assert ws_no_word is not None
    ws_no_word.title = "ReadingData"
    ws_no_word.append(["PP_NR", "PART", "TRIAL", "WORD_ID", "WORD_GAZE_DURATION"])
    ws_no_word.append(["pp01", 1, 1, " 1-1-1 ", 175])
    ws_no_word.append(["pp01", 1, 1, "1-1-2", 205])
    wb_no_word.save(geco_mat_dir / "MonolingualReadingData.xlsx")

    mat_wb = openpyxl.Workbook()
    mat_legend = mat_wb.active
    assert mat_legend is not None
    mat_legend.title = "README"
    mat_legend.append(["Info", "Value"])
    mat_legend.append(["Note", "GECO materials"])
    mat_all = mat_wb.create_sheet("ALL")
    mat_all.append(["WORD_ID", "WORD", "WORD_LINE_NUMBER"])
    mat_all.append(["1-1-1", "Alpha", 1])
    mat_all.append([" 1-1-2 ", "beta.", 2])
    mat_wb.save(geco_mat_dir / "EnglishMaterial.xlsx")

    rt_mat, texts_mat, passages_mat = load_geco(geco_mat_dir)
    assert list(texts_mat["word"]) == ["Alpha", "beta."]
    assert passages_mat["text_full"].iloc[0] == "Alpha beta."
    assert bool(rt_mat.loc[rt_mat["word"] == "beta.", "is_line_initial"].iloc[0]) is True

    # (c) Missing rt_first_pass column must raise KeyError.
    geco_missing_rt_dir = tmp_path / "geco_missing_rt"
    geco_missing_rt_dir.mkdir(parents=True)
    wb_no_rt = openpyxl.Workbook()
    ws_no_rt = wb_no_rt.active
    assert ws_no_rt is not None
    ws_no_rt.append(["PP_NR", "PART", "TRIAL", "WORD_ID", "WORD", "WORD_TOTAL_READING_TIME"])
    ws_no_rt.append(["pp01", 1, 1, "1-1-1", "Word", 250])
    wb_no_rt.save(geco_missing_rt_dir / "MonolingualReadingData.xlsx")

    with pytest.raises(KeyError, match="rt_first_pass"):
        load_geco(geco_missing_rt_dir)


def test_load_provo_recovers_word1_from_ia_label_and_fixes_punct_and_bool(tmp_path: Path) -> None:
    provo_dir = tmp_path / "provo"
    provo_dir.mkdir(parents=True)
    # Mirrors live Provo_Corpus-Eyetracking_Data.csv: IA_ID=1 has Word=NA, Word_Number=NA;
    # Excel mangled "true" -> "TRUE"; sentence-final period appears in IA_LABEL.
    (provo_dir / "Provo_Corpus-Eyetracking_Data.csv").write_text(
        "Participant_ID,Text_ID,Word_Number,IA_ID,Word,IA_LABEL,IA_TOP,IA_FIRST_RUN_DWELL_TIME,IA_SKIP\n"
        'sub1,1,NA,1,NA,"There ",100,169,0\n'
        'sub1,1,2,2,"are","are ",100,147,0\n'
        'sub1,1,3,3,"""three","three ",100,210,0\n'
        'sub1,1,4,4,"TRUE","true ",150,180,0\n'
        'sub1,1,5,5,"nationwide","nationwide. ",150,240,0\n',
        encoding="utf-8",
    )

    rt_df, texts_df, passages_df = load_provo(provo_dir)
    assert list(texts_df["word"]) == ["There", "are", '"three', "true", "nationwide."]
    assert passages_df["text_full"].iloc[0] == 'There are "three true nationwide.'
    assert len(rt_df) == 5
    assert rt_df["is_line_initial"].tolist() == [True, False, False, True, False]
    assert rt_df["is_line_final"].tolist() == [False, False, True, False, True]


def test_load_geco_joins_ia_top_from_english_material_for_line_flags(tmp_path: Path) -> None:
    geco_dir = tmp_path / "geco_iatop"
    geco_dir.mkdir(parents=True)

    wb = openpyxl.Workbook()
    ws = wb.active
    assert ws is not None
    ws.title = "DATA"
    ws.append(["PP_NR", "PART", "TRIAL", "WORD_ID", "WORD", "WORD_GAZE_DURATION", "WORD_SKIP"])
    ws.append(["pp01", 1, 5, "1-5-1", "The", 180, 0])
    ws.append(["pp01", 1, 5, "1-5-2", "cat", 190, 0])
    ws.append(["pp01", 1, 5, "1-5-3", "sat", 200, 0])
    ws.append(["pp01", 1, 5, "1-5-4", "down.", 220, 0])
    wb.save(geco_dir / "MonolingualReadingData.xlsx")

    mat_wb = openpyxl.Workbook()
    mat_ws = mat_wb.active
    assert mat_ws is not None
    mat_ws.title = "ALL"
    mat_ws.append(["WORD_ID", "WORD", "IA_TOP"])
    mat_ws.append(["1-5-1", "The", 93])
    mat_ws.append(["1-5-2", "cat", 93])
    mat_ws.append(["1-5-3", "sat", 142])
    mat_ws.append(["1-5-4", "down.", 142])
    mat_wb.save(geco_dir / "EnglishMaterial.xlsx")

    rt_df, _, _ = load_geco(geco_dir)
    assert rt_df["is_line_initial"].tolist() == [True, False, True, False]
    assert rt_df["is_line_final"].tolist() == [False, True, False, True]


def test_load_meco_en_prefers_skip_over_firstrun_skip(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    meco_dir = tmp_path / "meco_skip"
    meco_dir.mkdir(parents=True)
    (meco_dir / "joint_data_trimmed.rda").write_bytes(b"placeholder")

    # Mirrors live MECO L1 joint_data_trimmed.rda where firstrun.skip=1 even on fixated words
    # with valid firstrun.dur > 0, while `skip` matches firstrun.dur.isna() exactly.
    fake_df = pd.DataFrame(
        {
            "lang": ["en", "en", "en"],
            "uniform_id": ["en_1", "en_1", "en_1"],
            "trialid": [1, 1, 1],
            "ianum": [1, 2, 3],
            "ia": ["In", "ancient", "Rome."],
            "firstrun.dur": [154.0, np.nan, 274.0],
            "dur": [154.0, np.nan, 274.0],
            "skip": [0.0, 1.0, 0.0],
            "firstrun.skip": [1.0, 1.0, 1.0],
        }
    )
    monkeypatch.setattr("posttrain_rt.corpora.rdata.read_rda", lambda _p: {"joint.data": fake_df})

    rt_df, _, _ = load_meco_en(meco_dir)
    assert rt_df["skipped"].tolist() == [False, True, False]
    assert float(rt_df["RT"].iloc[0]) == pytest.approx(154.0)
    assert pd.isna(rt_df["RT"].iloc[1])
    assert float(rt_df["RT"].iloc[2]) == pytest.approx(274.0)
