"""Core configuration, experimental invariants, and verified checkpoint registry."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Literal, get_args

FamilyName = Literal["olmo2_7b", "olmo3_7b", "tulu3_8b"]
StageName = Literal["base", "sft", "dpo", "rlvr"]
CorpusName = Literal["provo", "geco", "meco_en", "natural_stories", "dundee", "onestop"]
PromptMode = Literal["raw", "minimal_chat"]
RtMetricName = Literal["first_pass", "go_past", "total"]

BOS_TOKEN_ID: int = 100257
LLAMA_BOS_TOKEN_ID: int = 128000
DISCOVERY_FAMILIES: tuple[FamilyName, ...] = ("olmo2_7b", "olmo3_7b")
REPLICATION_FAMILIES: tuple[FamilyName, ...] = ("tulu3_8b",)
FAMILY_CLI_CHOICES: tuple[str, ...] = (*get_args(FamilyName), "all")
MAX_LEN: int = 2048
STRIDE: int = 512
T_GRID: tuple[float, ...] = tuple(round(0.5 + 0.1 * k, 2) for k in range(21))
OPEN_CORPORA: tuple[CorpusName, ...] = ("provo", "geco", "meco_en", "natural_stories")
REPLICATION_CORPORA: tuple[CorpusName, ...] = ("onestop",)


@dataclass(frozen=True)
class CheckpointSpec:
    """Verified HuggingFace model checkpoint specification."""

    family: FamilyName
    stage: StageName
    repo_id: str
    model_type: Literal["olmo2", "olmo3", "llama"]
    max_position_embeddings: int
    vocab_size: int
    bos_token_id: int
    has_chat_template: bool
    chat_family: Literal["none", "tulu3", "chatml"]


@dataclass(frozen=True)
class CleaningConfig:
    """Canonical reading-time filtering thresholds and inclusion flags."""

    primary_rt_metric: RtMetricName = "first_pass"
    exclude_skipped: bool = True
    exclude_line_initial: bool = True
    exclude_line_final: bool = True
    exclude_passage_initial_2: bool = True
    exclude_non_alpha: bool = True
    min_rt_ms: float = 50.0
    max_rt_ms: float = 3000.0


CHECKPOINTS: tuple[CheckpointSpec, ...] = (
    CheckpointSpec(
        family="olmo2_7b",
        stage="base",
        repo_id="allenai/OLMo-2-1124-7B",
        model_type="olmo2",
        max_position_embeddings=4096,
        vocab_size=100352,
        bos_token_id=BOS_TOKEN_ID,
        has_chat_template=False,
        chat_family="none",
    ),
    CheckpointSpec(
        family="olmo2_7b",
        stage="sft",
        repo_id="allenai/OLMo-2-1124-7B-SFT",
        model_type="olmo2",
        max_position_embeddings=4096,
        vocab_size=100352,
        bos_token_id=BOS_TOKEN_ID,
        has_chat_template=True,
        chat_family="tulu3",
    ),
    CheckpointSpec(
        family="olmo2_7b",
        stage="dpo",
        repo_id="allenai/OLMo-2-1124-7B-DPO",
        model_type="olmo2",
        max_position_embeddings=4096,
        vocab_size=100352,
        bos_token_id=BOS_TOKEN_ID,
        has_chat_template=True,
        chat_family="tulu3",
    ),
    CheckpointSpec(
        family="olmo2_7b",
        stage="rlvr",
        repo_id="allenai/OLMo-2-1124-7B-Instruct",
        model_type="olmo2",
        max_position_embeddings=4096,
        vocab_size=100352,
        bos_token_id=BOS_TOKEN_ID,
        has_chat_template=True,
        chat_family="tulu3",
    ),
    CheckpointSpec(
        family="olmo3_7b",
        stage="base",
        repo_id="allenai/Olmo-3-1025-7B",
        model_type="olmo3",
        max_position_embeddings=65536,
        vocab_size=100278,
        bos_token_id=BOS_TOKEN_ID,
        has_chat_template=False,
        chat_family="none",
    ),
    CheckpointSpec(
        family="olmo3_7b",
        stage="sft",
        repo_id="allenai/Olmo-3-7B-Instruct-SFT",
        model_type="olmo3",
        max_position_embeddings=65536,
        vocab_size=100278,
        bos_token_id=BOS_TOKEN_ID,
        has_chat_template=True,
        chat_family="chatml",
    ),
    CheckpointSpec(
        family="olmo3_7b",
        stage="dpo",
        repo_id="allenai/Olmo-3-7B-Instruct-DPO",
        model_type="olmo3",
        max_position_embeddings=65536,
        vocab_size=100278,
        bos_token_id=BOS_TOKEN_ID,
        has_chat_template=True,
        chat_family="chatml",
    ),
    CheckpointSpec(
        family="olmo3_7b",
        stage="rlvr",
        repo_id="allenai/Olmo-3-7B-Instruct",
        model_type="olmo3",
        max_position_embeddings=65536,
        vocab_size=100278,
        bos_token_id=BOS_TOKEN_ID,
        has_chat_template=True,
        chat_family="chatml",
    ),
    CheckpointSpec(
        family="tulu3_8b",
        stage="base",
        repo_id="meta-llama/Llama-3.1-8B",
        model_type="llama",
        max_position_embeddings=131072,
        vocab_size=128256,
        bos_token_id=LLAMA_BOS_TOKEN_ID,
        has_chat_template=False,
        chat_family="none",
    ),
    CheckpointSpec(
        family="tulu3_8b",
        stage="sft",
        repo_id="allenai/Llama-3.1-Tulu-3-8B-SFT",
        model_type="llama",
        max_position_embeddings=131072,
        vocab_size=128264,
        bos_token_id=LLAMA_BOS_TOKEN_ID,
        has_chat_template=True,
        chat_family="tulu3",
    ),
    CheckpointSpec(
        family="tulu3_8b",
        stage="dpo",
        repo_id="allenai/Llama-3.1-Tulu-3-8B-DPO",
        model_type="llama",
        max_position_embeddings=131072,
        vocab_size=128264,
        bos_token_id=LLAMA_BOS_TOKEN_ID,
        has_chat_template=True,
        chat_family="tulu3",
    ),
    CheckpointSpec(
        family="tulu3_8b",
        stage="rlvr",
        repo_id="allenai/Llama-3.1-Tulu-3-8B",
        model_type="llama",
        max_position_embeddings=131072,
        vocab_size=128264,
        bos_token_id=LLAMA_BOS_TOKEN_ID,
        has_chat_template=True,
        chat_family="tulu3",
    ),
)

_CHECKPOINT_INDEX: dict[tuple[FamilyName, StageName], CheckpointSpec] = {
    (cp.family, cp.stage): cp for cp in CHECKPOINTS
}


def get_checkpoint(family: FamilyName, stage: StageName) -> CheckpointSpec:
    """Return the verified checkpoint specification for a family and stage."""
    key = (family, stage)
    if key not in _CHECKPOINT_INDEX:
        raise KeyError(f"Unknown checkpoint: family={family!r}, stage={stage!r}")
    return _CHECKPOINT_INDEX[key]


def iter_checkpoints(
    family: FamilyName | None = None,
    stage: StageName | None = None,
) -> list[CheckpointSpec]:
    """Return checkpoints matching optional family and stage filters in canonical order."""
    return [
        cp
        for cp in CHECKPOINTS
        if (family is None or cp.family == family) and (stage is None or cp.stage == stage)
    ]


def families_from_cli(arg: str) -> tuple[FamilyName, ...]:
    """Resolve a ``--family`` value; ``all`` means the OLMo discovery families only."""
    return DISCOVERY_FAMILIES if arg == "all" else (arg,)  # type: ignore[return-value]


def temp_col_suffix(temp: float) -> str:
    """Format a temperature value as a column suffix (e.g. ``1.0 -> 't1_00'``)."""
    return f"t{temp:.2f}".replace(".", "_")


def relpath_clean(path: Path, root: Path) -> str:
    """Return a POSIX path relative to ``root``, rejecting paths outside ``root``."""
    return path.resolve().relative_to(root.resolve()).as_posix()
