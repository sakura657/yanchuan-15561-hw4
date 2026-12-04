"""Checks for the hand-written rule baseline and the non-AI comparison."""

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from config import CLASS_NAMES, DATA_DIR  # noqa: E402
from non_ai_comparison import human_estimates  # noqa: E402
from rule_baseline import RULES, classify, image_stats  # noqa: E402


def _image(top_rgb, bottom_rgb):
    """A 32x32 image with one color in the top half and another in the bottom half."""
    x = np.zeros((1, 32, 32, 3), dtype=np.uint8)
    x[:, :16], x[:, 16:] = top_rgb, bottom_rgb
    return x


def test_sky_over_water_is_ship_and_sky_over_land_is_airplane():
    ship, _ = classify(_image((90, 140, 220), (40, 80, 160)))
    plane, _ = classify(_image((90, 140, 220), (120, 100, 60)))
    assert CLASS_NAMES[ship[0]] == "ship"
    assert CLASS_NAMES[plane[0]] == "airplane"


def test_first_matching_rule_wins():
    x = _image((90, 140, 220), (40, 80, 160))     # matches both of the first two rules
    _, fired = classify(x)
    assert fired[0] == 0


def test_every_image_gets_exactly_one_valid_label():
    x = np.random.default_rng(0).integers(0, 256, (200, 32, 32, 3), dtype=np.uint8)
    labels, fired = classify(x)
    assert labels.shape == (200,) and set(labels) <= set(range(10))
    assert ((0 <= fired) & (fired <= len(RULES))).all()
    assert not image_stats(x).isna().any().any()


def test_human_estimates_follow_from_the_cited_figures():
    h = json.loads((DATA_DIR / "human_benchmarks.json").read_text())
    est = human_estimates(h)
    assert abs(est["seconds_per_image"] - 15 * 60 / 200) < 1e-9
    assert abs(est["usd_for_10k"] - 1.50 / 200 * 10_000) < 1e-9
    assert abs(est["hours_for_10k"] - 4.5 * 10_000 / 3600) < 1e-9
