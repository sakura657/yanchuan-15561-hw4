"""Checks that corruptions are deterministic, shape-preserving and behave as described."""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from corruptions import CORRUPTIONS, all_conditions, corrupt  # noqa: E402

RNG = np.random.default_rng(0)
X = RNG.integers(0, 256, size=(40, 32, 32, 3), dtype=np.uint8)


def test_every_condition_is_deterministic_and_keeps_format():
    assert len(all_conditions()) == 3 * len(CORRUPTIONS)
    for name, level in all_conditions():
        a, b = corrupt(X, name, level), corrupt(X, name, level)
        assert a.shape == X.shape and a.dtype == np.uint8
        assert np.array_equal(a, b), name
        assert not np.array_equal(a, X), name


def test_level_zero_is_identity():
    assert np.array_equal(corrupt(X, "gaussian_noise", 0), X)


def test_severity_increases_distortion():
    for name in ["gaussian_noise", "gaussian_blur", "low_contrast", "brightness"]:
        d = [np.abs(corrupt(X, name, lvl).astype(int) - X).mean() for lvl in (1, 2, 3)]
        assert d[0] < d[1] < d[2], name


def test_translation_moves_content():
    img = np.zeros((1, 32, 32, 3), dtype=np.uint8)
    img[0, 16, 16] = 255
    out = corrupt(img, "translation", 1)  # 2 px in some direction
    ys, xs = np.nonzero(out[0, :, :, 0])
    assert len(ys) == 1 and max(abs(ys[0] - 16), abs(xs[0] - 16)) == 2


def test_occlusion_square_size():
    out = corrupt(np.zeros((5, 32, 32, 3), dtype=np.uint8), "occlusion", 2)  # 10 px
    assert np.all((out[..., 0] == 128).sum(axis=(1, 2)) == 100)
