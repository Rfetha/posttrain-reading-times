from dataclasses import FrozenInstanceError
from pathlib import Path

import pytest

from posttrain_rt.config import (
    BOS_TOKEN_ID,
    CHECKPOINTS,
    DISCOVERY_FAMILIES,
    LLAMA_BOS_TOKEN_ID,
    MAX_LEN,
    OPEN_CORPORA,
    STRIDE,
    T_GRID,
    CheckpointSpec,
    CleaningConfig,
    families_from_cli,
    get_checkpoint,
    iter_checkpoints,
    relpath_clean,
    temp_col_suffix,
)


def test_checkpoints_registry_matches_verified_hf_ids() -> None:
    assert len(CHECKPOINTS) == 12
    assert BOS_TOKEN_ID == 100257
    assert MAX_LEN == 2048
    assert STRIDE == 512
    assert OPEN_CORPORA == ("provo", "geco", "meco_en", "natural_stories")
    assert get_checkpoint("olmo2_7b", "base").repo_id == "allenai/OLMo-2-1124-7B"
    assert get_checkpoint("olmo2_7b", "sft").repo_id == "allenai/OLMo-2-1124-7B-SFT"
    assert get_checkpoint("olmo2_7b", "dpo").repo_id == "allenai/OLMo-2-1124-7B-DPO"
    assert get_checkpoint("olmo2_7b", "rlvr").repo_id == "allenai/OLMo-2-1124-7B-Instruct"
    assert get_checkpoint("olmo3_7b", "base").repo_id == "allenai/Olmo-3-1025-7B"
    assert get_checkpoint("olmo3_7b", "sft").repo_id == "allenai/Olmo-3-7B-Instruct-SFT"
    assert get_checkpoint("olmo3_7b", "dpo").repo_id == "allenai/Olmo-3-7B-Instruct-DPO"
    assert get_checkpoint("olmo3_7b", "rlvr").repo_id == "allenai/Olmo-3-7B-Instruct"
    assert all(cp.bos_token_id == 100257 for cp in CHECKPOINTS if cp.family != "tulu3_8b")
    assert [cp.stage for cp in iter_checkpoints(family="olmo3_7b")] == [
        "base",
        "sft",
        "dpo",
        "rlvr",
    ]


def test_checkpoint_metadata_and_iter_filters() -> None:
    olmo2_base = get_checkpoint("olmo2_7b", "base")
    assert olmo2_base.model_type == "olmo2"
    assert olmo2_base.max_position_embeddings == 4096
    assert olmo2_base.vocab_size == 100352
    assert olmo2_base.has_chat_template is False
    assert olmo2_base.chat_family == "none"

    olmo2_sft = get_checkpoint("olmo2_7b", "sft")
    assert olmo2_sft.has_chat_template is True
    assert olmo2_sft.chat_family == "tulu3"

    olmo3_base = get_checkpoint("olmo3_7b", "base")
    assert olmo3_base.model_type == "olmo3"
    assert olmo3_base.max_position_embeddings == 65536
    assert olmo3_base.vocab_size == 100278
    assert olmo3_base.has_chat_template is False
    assert olmo3_base.chat_family == "none"

    olmo3_rlvr = get_checkpoint("olmo3_7b", "rlvr")
    assert olmo3_rlvr.has_chat_template is True
    assert olmo3_rlvr.chat_family == "chatml"

    assert len(iter_checkpoints()) == 12
    assert [cp.family for cp in iter_checkpoints(stage="dpo")] == [
        "olmo2_7b",
        "olmo3_7b",
        "tulu3_8b",
    ]
    assert iter_checkpoints(family="olmo2_7b", stage="rlvr") == [get_checkpoint("olmo2_7b", "rlvr")]

    with pytest.raises(KeyError):
        get_checkpoint("unknown_family", "base")  # type: ignore[arg-type]

    with pytest.raises(FrozenInstanceError):
        olmo2_base.repo_id = "other"  # type: ignore[misc]


def test_t_grid_and_suffix_formatting() -> None:
    assert len(T_GRID) == 21
    assert T_GRID[0] == 0.50
    assert T_GRID[5] == 1.00
    assert T_GRID[-1] == 2.50
    assert temp_col_suffix(0.5) == "t0_50"
    assert temp_col_suffix(1.0) == "t1_00"
    assert temp_col_suffix(2.5) == "t2_50"
    assert all(isinstance(t, float) for t in T_GRID)
    assert isinstance(CheckpointSpec, type)


def test_cleaning_config_defaults_and_relpath_clean(tmp_path: Path) -> None:
    cfg = CleaningConfig()
    assert cfg.primary_rt_metric == "first_pass"
    assert cfg.exclude_skipped is True
    assert cfg.exclude_line_initial is True
    assert cfg.exclude_line_final is True
    assert cfg.exclude_passage_initial_2 is True
    assert cfg.exclude_non_alpha is True
    assert cfg.min_rt_ms == 50.0
    assert cfg.max_rt_ms == 3000.0
    with pytest.raises(FrozenInstanceError):
        cfg.min_rt_ms = 0.0  # type: ignore[misc]

    nested = tmp_path / "outputs" / "x.parquet"
    assert relpath_clean(nested, tmp_path) == "outputs/x.parquet"
    assert relpath_clean(tmp_path, tmp_path) == "."
    with pytest.raises(ValueError):
        relpath_clean(Path("/etc/hosts"), tmp_path)


def test_tulu3_registry_four_stages() -> None:
    specs = iter_checkpoints("tulu3_8b")
    assert [cp.stage for cp in specs] == ["base", "sft", "dpo", "rlvr"]
    assert LLAMA_BOS_TOKEN_ID == 128000
    assert all(cp.bos_token_id == 128000 for cp in specs)
    assert all(cp.model_type == "llama" for cp in specs)
    assert all(cp.max_position_embeddings == 131072 for cp in specs)
    assert [cp.vocab_size for cp in specs] == [128256, 128264, 128264, 128264]


def test_cli_all_family_is_discovery_only() -> None:
    assert families_from_cli("all") == DISCOVERY_FAMILIES == ("olmo2_7b", "olmo3_7b")
    assert families_from_cli("tulu3_8b") == ("tulu3_8b",)
