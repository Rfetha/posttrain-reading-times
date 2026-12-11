import numpy as np
import pytest

from posttrain_rt.rank_diagnostics import entropy_nats, position_rank_stats


def _logits(seed: int = 0, v: int = 2000) -> np.ndarray:
    return np.random.default_rng(seed).normal(size=v).astype(np.float32)


def test_rank_stats_identity_is_one() -> None:
    x = _logits()
    s = position_rank_stats(x, x, target_id=5)
    assert s["spearman"] == pytest.approx(1.0)
    assert s["kendall_top1000"] == pytest.approx(1.0)
    assert all(s[f"overlap_top{k}"] == 1.0 for k in (1, 5, 10, 50, 100))
    assert s["abs_target_rank_change"] == 0 and s["top1_changed"] == 0


@pytest.mark.parametrize("temp", [0.7, 1.2, 3.0])
def test_rank_stats_temperature_rescale_is_invariant(temp: float) -> None:
    x = _logits(1)
    s = position_rank_stats(x, x / temp, target_id=17)
    assert s["spearman"] == pytest.approx(1.0)
    assert s["kendall_top1000"] == pytest.approx(1.0)
    assert all(s[f"overlap_top{k}"] == 1.0 for k in (1, 5, 10, 50, 100))
    assert s["abs_target_rank_change"] == 0 and s["top1_changed"] == 0


def test_rank_stats_swapped_top_two_known_values() -> None:
    x = np.arange(100, dtype=np.float32)  # ids 99 > 98 > ...
    y = x.copy()
    y[99], y[98] = 98.0, 99.0
    s = position_rank_stats(x, y, target_id=99)
    assert s["top1_changed"] == 1.0
    assert s["overlap_top1"] == 0.0
    assert s["overlap_top5"] == 1.0
    assert s["base_target_rank"] == 1 and s["stage_target_rank"] == 2
    assert s["abs_target_rank_change"] == 1
    # One discordant pair of C(100,2)=4950 -> tau = 1 - 2/4950 ; spearman = 1 - 6*2/(100*(100^2-1))
    assert s["kendall_top1000"] == pytest.approx(1 - 2 / 4950)
    assert s["spearman"] == pytest.approx(1 - 12 / (100 * 9999))


def test_entropy_uniform_is_log_v() -> None:
    assert entropy_nats(np.zeros(64, dtype=np.float32)) == pytest.approx(np.log(64))
