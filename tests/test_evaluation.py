"""Checks for calibration metrics, temperature fitting and bootstrap intervals."""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from final_eval import bootstrap_ci, paired_bootstrap  # noqa: E402
from limitations import calib_stats, ece, fit_temperature  # noqa: E402

RNG = np.random.default_rng(0)


def test_ece_is_zero_for_perfect_confident_predictions():
    y = RNG.integers(0, 10, 500)
    probs = np.eye(10)[y]
    assert ece(probs, y) == 0.0


def test_ece_detects_overconfidence():
    y = np.zeros(1000, dtype=int)
    probs = np.full((1000, 10), 0.01)
    probs[:, 0] = 0.91                      # 91% confident ...
    probs[500:, 0], probs[500:, 1] = 0.01, 0.91   # ... but only 50% right
    assert abs(ece(probs, y) - 0.41) < 1e-6


def test_temperature_softens_overconfident_logits():
    rng = np.random.default_rng(1)          # own generator: independent of test order
    y = rng.integers(0, 10, 2000)
    logits = rng.normal(0, 1, (2000, 10))
    logits[np.arange(2000), y] += 2.0       # informative but noisy
    sharp = logits * 4                       # same ranking, far too confident
    t = fit_temperature(sharp, y)
    assert t > 2
    assert calib_stats(sharp, y, t)["ece"] < calib_stats(sharp, y)["ece"]


def test_bootstrap_intervals_contain_the_estimate():
    correct = RNG.random(10_000) < 0.7
    lo, hi = bootstrap_ci(correct)
    assert lo < correct.mean() < hi and hi - lo < 0.03
    other = RNG.random(10_000) < 0.6
    p = paired_bootstrap(correct, other)
    assert p["ci_low"] < p["diff"] < p["ci_high"]
    assert abs(p["diff"] - (correct.mean() - other.mean())) < 1e-12
