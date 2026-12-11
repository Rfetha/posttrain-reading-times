"""Token-level rank diagnostics: Base vs post-trained next-token logits.

Rank statistics are invariant to a monotone global temperature rescale, so they isolate
non-temperature (structural re-ranking) differences between checkpoints.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray
from scipy.stats import kendalltau, rankdata

TOPK_VALUES: tuple[int, ...] = (1, 5, 10, 50, 100)
KENDALL_TOP_N = 1000  # Why: full-vocab Kendall is O(V log V) per position x 1636; Base top-N only.

POSITION_COLUMNS: tuple[str, ...] = (
    "spearman",
    "kendall_top1000",
    *(f"overlap_top{k}" for k in TOPK_VALUES),
    "base_target_rank",
    "stage_target_rank",
    "abs_target_rank_change",
    "top1_changed",
)


def _top_indices(logits: NDArray[np.float32], k: int) -> NDArray[np.intp]:
    """Top-k vocabulary ids by descending logit; stable tie-break by id (rescale-invariant)."""
    return np.argsort(-logits, kind="stable")[:k]


def entropy_nats(logits: NDArray[np.float32]) -> float:
    x = logits.astype(np.float64)
    x -= x.max()
    p = np.exp(x)
    p /= p.sum()
    return float(-(p * np.log(np.clip(p, 1e-300, None))).sum())


def position_rank_stats(
    base: NDArray[np.floating], stage: NDArray[np.floating], target_id: int
) -> dict[str, float]:
    """Rank statistics of one position (full-vocab logits of Base vs stage)."""
    b = np.asarray(base, dtype=np.float32)
    s = np.asarray(stage, dtype=np.float32)
    # Average ranks for ties (float16 logits tie often); Spearman = Pearson of ranks.
    rb, rs = rankdata(b), rankdata(s)
    rb -= rb.mean()
    rs -= rs.mean()
    denom = float(np.sqrt((rb @ rb) * (rs @ rs)))
    out: dict[str, float] = {"spearman": float(rb @ rs) / denom if denom > 0 else float("nan")}
    top_b = _top_indices(b, KENDALL_TOP_N)
    top_s = _top_indices(s, max(TOPK_VALUES))
    out["kendall_top1000"] = float(kendalltau(b[top_b], s[top_b])[0])
    for k in TOPK_VALUES:
        out[f"overlap_top{k}"] = len(set(top_b[:k]) & set(top_s[:k])) / k
    rank_b = 1 + int((b > b[target_id]).sum())
    rank_s = 1 + int((s > s[target_id]).sum())
    out["base_target_rank"] = float(rank_b)
    out["stage_target_rank"] = float(rank_s)
    out["abs_target_rank_change"] = float(abs(rank_s - rank_b))
    out["top1_changed"] = float(top_b[0] != top_s[0])
    return out
