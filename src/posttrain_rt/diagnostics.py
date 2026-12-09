"""WP2.2 stage-wise PPL/entropy diagnostics plots and WP2.3 spike/cleaning audits."""

from __future__ import annotations

import os
from collections.abc import Sequence
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from posttrain_rt.config import CHECKPOINTS, OPEN_CORPORA, CleaningConfig, StageName  # noqa: E402

STAGE_ORDER: tuple[StageName, ...] = ("base", "sft", "dpo", "rlvr")
_STAGE_LABELS: dict[str, str] = {
    "base": "Base",
    "sft": "SFT",
    "dpo": "DPO",
    "rlvr": "RLVR",
}
_FAMILY_ORDER: tuple[str, ...] = tuple(dict.fromkeys(cp.family for cp in CHECKPOINTS))
_CORPUS_ORDER: tuple[str, ...] = (*OPEN_CORPORA, "dundee")

SUMMARY_COLUMNS: tuple[str, ...] = (
    "family",
    "stage",
    "corpus",
    "n_words",
    "n_subtokens_total",
    "ppl_word",
    "ppl_token",
    "mean_entropy_first",
    "mean_entropy_mean",
)

SPIKE_AUDIT_COLUMNS: tuple[str, ...] = (
    "family",
    "stage",
    "corpus",
    "text_id",
    "word_id",
    "word",
    "n_subtokens",
    "punctuation_merged",
    "window_boundary",
    "surprisal_t1_00",
    "p99_9_threshold",
    "passage_mean",
    "passage_std",
    "spike_reason",
)

_SUMMARY_READ_COLS: tuple[str, ...] = (
    "n_subtokens",
    "surprisal_t1_00",
    "entropy_first_t1_00",
    "entropy_mean_t1_00",
)

_DEFAULT_CLEANING_CFG = CleaningConfig()
_CLEANING_REQUIRED_COLS: tuple[str, ...] = (
    "corpus",
    "text_id",
    "word_id",
    "RT",
    "has_attached_punct",
    "has_non_alpha",
    "is_oov_freq",
)


def _rank_order(value: str, canonical: Sequence[str]) -> tuple[int, str]:
    try:
        return (canonical.index(value), value)
    except ValueError:
        return (len(canonical), value)


def _discover_inference_files(inference_root: Path) -> list[tuple[str, str, str, Path]]:
    """Discover ``{family}/{stage}/{corpus}.parquet`` files in canonical order."""
    if not inference_root.exists() or not inference_root.is_dir():
        return []

    found: list[tuple[str, str, str, Path]] = []
    for path in inference_root.glob("*/*/*.parquet"):
        if not path.is_file():
            continue
        rel_parts = path.relative_to(inference_root).parts
        if len(rel_parts) != 3 or any(part.startswith(".") for part in rel_parts):
            continue
        family, stage, _ = rel_parts
        corpus = path.stem
        found.append((family, stage, corpus, path))

    found.sort(
        key=lambda item: (
            _rank_order(item[0], _FAMILY_ORDER),
            _rank_order(item[1], STAGE_ORDER),
            _rank_order(item[2], _CORPUS_ORDER),
        )
    )
    return found


def _write_csv_atomic(df: pd.DataFrame, out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_name(out_path.name + ".tmp")
    tmp_path.unlink(missing_ok=True)
    try:
        df.to_csv(tmp_path, index=False)
        os.replace(tmp_path, out_path)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise


def _save_figure_atomic(fig: plt.Figure, out_path: Path, dpi: int = 300) -> Path:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_name(out_path.name + ".tmp")
    tmp_path.unlink(missing_ok=True)
    try:
        fig.savefig(
            tmp_path,
            format="png",
            dpi=dpi,
            bbox_inches="tight",
            metadata={"Title": "", "Author": ""},
        )
        os.replace(tmp_path, out_path)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise
    return out_path


def compute_stage_summaries(inference_root: Path) -> pd.DataFrame:
    """Summarize word/token perplexity and next-token entropy per family, stage, and corpus."""
    files = _discover_inference_files(inference_root)
    rows: list[dict[str, object]] = []

    for family, stage, corpus, path in files:
        df = pd.read_parquet(path, columns=list(_SUMMARY_READ_COLS))
        n_sub = pd.to_numeric(df["n_subtokens"], errors="coerce").to_numpy(dtype=np.float64)
        surprisal = pd.to_numeric(df["surprisal_t1_00"], errors="coerce").to_numpy(
            dtype=np.float64
        )
        ent_first = pd.to_numeric(df["entropy_first_t1_00"], errors="coerce").to_numpy(
            dtype=np.float64
        )
        ent_mean = pd.to_numeric(df["entropy_mean_t1_00"], errors="coerce").to_numpy(
            dtype=np.float64
        )

        valid = np.isfinite(surprisal) & np.isfinite(n_sub) & (n_sub > 0.0)
        n_words = int(np.count_nonzero(valid))
        if n_words == 0:
            rows.append(
                {
                    "family": family,
                    "stage": stage,
                    "corpus": corpus,
                    "n_words": 0,
                    "n_subtokens_total": 0,
                    "ppl_word": float("nan"),
                    "ppl_token": float("nan"),
                    "mean_entropy_first": float("nan"),
                    "mean_entropy_mean": float("nan"),
                }
            )
            continue

        s_valid = surprisal[valid]
        n_valid = n_sub[valid]
        n_subtokens_total = int(np.sum(n_valid))
        mean_s_word = float(np.mean(s_valid))
        mean_s_token = float(np.sum(s_valid) / np.sum(n_valid))

        ef_valid = ent_first[valid & np.isfinite(ent_first)]
        em_valid = ent_mean[valid & np.isfinite(ent_mean)]

        rows.append(
            {
                "family": family,
                "stage": stage,
                "corpus": corpus,
                "n_words": n_words,
                "n_subtokens_total": n_subtokens_total,
                "ppl_word": float(np.exp2(mean_s_word)),
                "ppl_token": float(np.exp2(mean_s_token)),
                "mean_entropy_first": float(np.mean(ef_valid)) if ef_valid.size else float("nan"),
                "mean_entropy_mean": float(np.mean(em_valid)) if em_valid.size else float("nan"),
            }
        )

    if not rows:
        return pd.DataFrame(
            {
                "family": pd.Series(dtype="string"),
                "stage": pd.Series(dtype="string"),
                "corpus": pd.Series(dtype="string"),
                "n_words": pd.Series(dtype="int64"),
                "n_subtokens_total": pd.Series(dtype="int64"),
                "ppl_word": pd.Series(dtype="float64"),
                "ppl_token": pd.Series(dtype="float64"),
                "mean_entropy_first": pd.Series(dtype="float64"),
                "mean_entropy_mean": pd.Series(dtype="float64"),
            }
        )

    summary_df = pd.DataFrame(rows, columns=list(SUMMARY_COLUMNS))
    summary_df["n_words"] = summary_df["n_words"].astype("int64")
    summary_df["n_subtokens_total"] = summary_df["n_subtokens_total"].astype("int64")
    return summary_df


def _plot_two_panel_stage_metric(
    summary_df: pd.DataFrame,
    out_path: Path,
    panels: tuple[tuple[str, str, str], tuple[str, str, str]],
    suptitle: str,
    sharey: bool,
) -> Path:
    fig, axes = plt.subplots(1, 2, figsize=(12.0, 5.0), sharex=True, sharey=sharey)
    try:
        stage_pos = {stage: idx for idx, stage in enumerate(STAGE_ORDER)}
        x_ticks = list(range(len(STAGE_ORDER)))
        x_labels = [_STAGE_LABELS.get(stage, stage) for stage in STAGE_ORDER]

        if summary_df.empty:
            for ax, (_, title, ylabel) in zip(axes, panels, strict=True):
                ax.set_title(title)
                ax.set_ylabel(ylabel)
                ax.set_xticks(x_ticks, x_labels)
                ax.text(
                    0.5,
                    0.5,
                    "No data available",
                    ha="center",
                    va="center",
                    transform=ax.transAxes,
                )
            fig.suptitle(suptitle)
            return _save_figure_atomic(fig, out_path, dpi=300)

        work = summary_df.copy()
        work["_stage_idx"] = work["stage"].map(stage_pos)
        work = work.dropna(subset=["_stage_idx"])

        families = sorted(
            work["family"].astype(str).unique().tolist(),
            key=lambda f: _rank_order(f, _FAMILY_ORDER),
        )
        corpora = sorted(
            work["corpus"].astype(str).unique().tolist(),
            key=lambda c: _rank_order(c, _CORPUS_ORDER),
        )

        cmap = plt.get_cmap("tab10")
        corpus_colors = {corp: cmap(idx % 10) for idx, corp in enumerate(corpora)}
        family_styles = {
            "olmo2_7b": ("-", "o"),
            "olmo3_7b": ("--", "s"),
        }
        fallback_styles = [("-.", "^"), (":", "D")]

        for ax, (col, title, ylabel) in zip(axes, panels, strict=True):
            for f_idx, fam in enumerate(families):
                linestyle, marker = family_styles.get(
                    fam, fallback_styles[f_idx % len(fallback_styles)]
                )
                for corp in corpora:
                    sub = work[
                        (work["family"].astype(str) == fam) & (work["corpus"].astype(str) == corp)
                    ].sort_values("_stage_idx")
                    if sub.empty:
                        continue
                    ax.plot(
                        sub["_stage_idx"].to_numpy(dtype=float),
                        sub[col].to_numpy(dtype=float),
                        color=corpus_colors[corp],
                        linestyle=linestyle,
                        marker=marker,
                        linewidth=1.8,
                        markersize=5.5,
                        label=f"{fam} / {corp}",
                    )

            ax.set_title(title)
            ax.set_xlabel("Post-Training Stage")
            ax.set_ylabel(ylabel)
            ax.set_xticks(x_ticks, x_labels)
            ax.grid(True, linestyle=":", alpha=0.35)
            ax.spines["top"].set_visible(False)
            ax.spines["right"].set_visible(False)

        handles, labels = axes[0].get_legend_handles_labels()
        if handles:
            ncol = min(4, max(1, len(labels)))
            fig.legend(
                handles,
                labels,
                loc="lower center",
                bbox_to_anchor=(0.5, -0.06),
                ncol=ncol,
                frameon=False,
                fontsize=8.5,
            )

        fig.suptitle(suptitle)
        fig.tight_layout(rect=(0.0, 0.08, 1.0, 0.94))
        return _save_figure_atomic(fig, out_path, dpi=300)
    finally:
        plt.close(fig)


def plot_ppl_by_stage(summary_df: pd.DataFrame, out_path: Path) -> Path:
    """Save a 300 DPI double-blind PNG of word-level and token-level PPL across stages."""
    return _plot_two_panel_stage_metric(
        summary_df=summary_df,
        out_path=out_path,
        panels=(
            ("ppl_word", "Word-Level Perplexity", "Perplexity (2^mean word surprisal)"),
            ("ppl_token", "Token-Level Perplexity", "Perplexity (2^mean token surprisal)"),
        ),
        suptitle="Perplexity Across Post-Training Stages",
        sharey=False,
    )


def plot_entropy_by_stage(summary_df: pd.DataFrame, out_path: Path) -> Path:
    """Save a 300 DPI double-blind PNG comparing first-subtoken and mean next-token entropy."""
    return _plot_two_panel_stage_metric(
        summary_df=summary_df,
        out_path=out_path,
        panels=(
            ("mean_entropy_first", "Next-Token Entropy (First Subtoken)", "Entropy (bits)"),
            ("mean_entropy_mean", "Next-Token Entropy (Mean Subtokens)", "Entropy (bits)"),
        ),
        suptitle="Next-Token Entropy Across Post-Training Stages",
        sharey=True,
    )


def _join_reason_flags(flag_arrays: Sequence[tuple[str, np.ndarray]], n_rows: int) -> list[str]:
    reasons: list[str] = []
    for idx in range(n_rows):
        row_tags = [tag for tag, mask in flag_arrays if bool(mask[idx])]
        reasons.append(";".join(row_tags))
    return reasons


def build_spike_audit(inference_root: Path, out_path: Path) -> pd.DataFrame:
    """Audit inference outputs for >p99.9 surprisal, zero subtokens, and window-boundary spikes."""
    files = _discover_inference_files(inference_root)
    frames: list[pd.DataFrame] = []

    for family, stage, corpus, path in files:
        df = pd.read_parquet(path)
        if df.empty:
            continue

        surprisal = pd.to_numeric(df["surprisal_t1_00"], errors="coerce").to_numpy(
            dtype=np.float64
        )
        n_sub = pd.to_numeric(df["n_subtokens"], errors="coerce").to_numpy(dtype=np.float64)
        win_bound = df["window_boundary"].fillna(False).to_numpy(dtype=bool)
        punct_merged = (
            df["punctuation_merged"].fillna(False).to_numpy(dtype=bool)
            if "punctuation_merged" in df.columns
            else np.zeros(len(df), dtype=bool)
        )

        finite_mask = np.isfinite(surprisal)
        p99_9 = (
            float(np.percentile(surprisal[finite_mask], 99.9)) if np.any(finite_mask) else np.nan
        )

        passage_df = pd.DataFrame(
            {
                "text_id": df["text_id"].astype(str),
                "s": np.where(finite_mask, surprisal, np.nan),
            }
        )
        grp = passage_df.groupby("text_id", sort=False)["s"]
        p_mean = grp.transform("mean").to_numpy(dtype=np.float64)
        p_std = grp.transform("std", ddof=0).to_numpy(dtype=np.float64)

        flag_p999 = np.isfinite(p99_9) & ((surprisal > p99_9) | np.isposinf(surprisal))
        flag_zero = np.isfinite(n_sub) & (n_sub == 0.0)
        flag_win = (
            win_bound
            & np.isfinite(surprisal)
            & np.isfinite(p_std)
            & (p_std > 0.0)
            & (surprisal > (p_mean + 3.0 * p_std))
        )

        any_flag = flag_p999 | flag_zero | flag_win
        if not np.any(any_flag):
            continue

        flagged_idx = np.flatnonzero(any_flag)
        reasons = _join_reason_flags(
            [
                ("surprisal_gt_p99_9", flag_p999[flagged_idx]),
                ("zero_subtokens", flag_zero[flagged_idx]),
                ("window_boundary_gt_3sd", flag_win[flagged_idx]),
            ],
            len(flagged_idx),
        )

        sub = df.iloc[flagged_idx]
        corpus_series = (
            sub["corpus"].astype(str).tolist()
            if "corpus" in sub.columns
            else [corpus] * len(flagged_idx)
        )
        frames.append(
            pd.DataFrame(
                {
                    "family": [family] * len(flagged_idx),
                    "stage": [stage] * len(flagged_idx),
                    "corpus": corpus_series,
                    "text_id": sub["text_id"].astype(str).tolist(),
                    "word_id": pd.to_numeric(sub["word_id"], errors="coerce").tolist(),
                    "word": sub["word"].fillna("").astype(str).tolist(),
                    "n_subtokens": pd.to_numeric(sub["n_subtokens"], errors="coerce").tolist(),
                    "punctuation_merged": punct_merged[flagged_idx].tolist(),
                    "window_boundary": win_bound[flagged_idx].tolist(),
                    "surprisal_t1_00": surprisal[flagged_idx].tolist(),
                    "p99_9_threshold": [p99_9] * len(flagged_idx),
                    "passage_mean": p_mean[flagged_idx].tolist(),
                    "passage_std": p_std[flagged_idx].tolist(),
                    "spike_reason": reasons,
                }
            )
        )

    audit_df = (
        pd.concat(frames, ignore_index=True)
        if frames
        else pd.DataFrame(columns=list(SPIKE_AUDIT_COLUMNS))
    )
    _write_csv_atomic(audit_df, out_path)
    return audit_df


def build_cleaning_audit(
    rt_df: pd.DataFrame,
    inf_df: pd.DataFrame | None,
    out_path: Path,
    cfg: CleaningConfig = _DEFAULT_CLEANING_CFG,
    max_rows: int = 500,
) -> pd.DataFrame:
    """Select suspicious reading-time rows, attach ``audit_reason``, cap, and export CSV."""
    if max_rows < 0:
        raise ValueError(f"max_rows must be >= 0, got {max_rows}")

    missing = [col for col in _CLEANING_REQUIRED_COLS if col not in rt_df.columns]
    if missing:
        raise ValueError(f"rt_df missing required columns: {missing}")

    work = rt_df.copy()
    if "punctuation_merged" in work.columns:
        work = work.drop(columns=["punctuation_merged"])

    if inf_df is not None:
        inf_required = ("corpus", "text_id", "word_id", "punctuation_merged")
        inf_missing = [col for col in inf_required if col not in inf_df.columns]
        if inf_missing:
            raise ValueError(f"inf_df missing required columns: {inf_missing}")

        if inf_df.empty:
            work["punctuation_merged"] = False
        else:
            inf_keys = inf_df[list(inf_required)].copy()
            inf_keys["_k_corpus"] = inf_keys["corpus"].astype(str)
            inf_keys["_k_text_id"] = inf_keys["text_id"].astype(str)
            inf_keys["_k_word_id"] = pd.to_numeric(inf_keys["word_id"], errors="coerce")
            inf_keys["punctuation_merged"] = (
                inf_keys["punctuation_merged"].fillna(False).astype(bool)
            )
            inf_dedup = (
                inf_keys.dropna(subset=["_k_word_id"])
                .groupby(["_k_corpus", "_k_text_id", "_k_word_id"], as_index=False, sort=False)[
                    "punctuation_merged"
                ]
                .any()
            )

            work["_k_corpus"] = work["corpus"].astype(str)
            work["_k_text_id"] = work["text_id"].astype(str)
            work["_k_word_id"] = pd.to_numeric(work["word_id"], errors="coerce")
            work = work.merge(
                inf_dedup,
                on=["_k_corpus", "_k_text_id", "_k_word_id"],
                how="left",
                sort=False,
            )
            work = work.drop(columns=["_k_corpus", "_k_text_id", "_k_word_id"])
            work["punctuation_merged"] = work["punctuation_merged"].fillna(False).astype(bool)
    else:
        work["punctuation_merged"] = False

    f_punct = work["has_attached_punct"].fillna(False).to_numpy(dtype=bool)
    f_non_alpha = work["has_non_alpha"].fillna(False).to_numpy(dtype=bool)
    f_oov = work["is_oov_freq"].fillna(False).to_numpy(dtype=bool)
    f_merged = work["punctuation_merged"].fillna(False).to_numpy(dtype=bool)
    rt_num = pd.to_numeric(work["RT"], errors="coerce").to_numpy(dtype=np.float64)
    f_rt_low = np.isfinite(rt_num) & (rt_num < cfg.min_rt_ms)
    f_rt_high = np.isfinite(rt_num) & (rt_num > cfg.max_rt_ms)

    any_flag = f_punct | f_non_alpha | f_oov | f_merged | f_rt_low | f_rt_high
    flagged_idx = np.flatnonzero(any_flag)

    if flagged_idx.size == 0:
        flagged = work.iloc[0:0].copy()
        flagged["audit_reason"] = pd.Series(dtype="string")
    else:
        flagged = work.iloc[flagged_idx].copy()
        flagged["audit_reason"] = _join_reason_flags(
            [
                ("has_attached_punct", f_punct[flagged_idx]),
                ("has_non_alpha", f_non_alpha[flagged_idx]),
                ("is_oov_freq", f_oov[flagged_idx]),
                ("punctuation_merged", f_merged[flagged_idx]),
                ("rt_below_min", f_rt_low[flagged_idx]),
                ("rt_above_max", f_rt_high[flagged_idx]),
            ],
            len(flagged_idx),
        )
        sort_cols = [
            col
            for col in ("corpus", "text_id", "word_id", "subject_id", "word")
            if col in flagged.columns
        ]
        if sort_cols:
            flagged = flagged.sort_values(sort_cols, kind="mergesort")
        flagged = flagged.head(max_rows).reset_index(drop=True)

    _write_csv_atomic(flagged, out_path)
    return flagged
