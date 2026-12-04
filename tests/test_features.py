"""Checks for the hand-designed feature extractors and the feature pipeline."""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from features import (  # noqa: E402
    FeaturePipeline, color_histogram, hog_features, raw_pixels, to_grayscale_rgb,
)

RNG = np.random.default_rng(0)
IMAGES = RNG.integers(0, 256, size=(300, 32, 32, 3), dtype=np.uint8)


def test_feature_shapes():
    assert raw_pixels(IMAGES).shape == (300, 3072)
    assert hog_features(IMAGES[:20], n_jobs=1).shape == (20, 1764)
    assert color_histogram(IMAGES).shape == (300, 128)


def test_color_histogram_is_normalized():
    np.testing.assert_allclose(color_histogram(IMAGES).sum(axis=1), 1.0, rtol=1e-6)


def test_grayscale_removes_color_but_keeps_hog():
    gray = to_grayscale_rgb(IMAGES[:20])
    assert np.all(gray[..., 0] == gray[..., 1]) and np.all(gray[..., 1] == gray[..., 2])
    # HOG already works on luminance, so removing color changes it only through
    # uint8 rounding of the gray values.
    diff = np.abs(hog_features(gray, n_jobs=1) - hog_features(IMAGES[:20], n_jobs=1))
    assert diff.mean() < 0.01


def test_pipeline_is_deterministic_and_fit_on_train_only():
    train, other = IMAGES[:200], IMAGES[200:]
    a = FeaturePipeline("raw")
    b = FeaturePipeline("raw")
    np.testing.assert_allclose(a.fit_transform(train), b.fit_transform(train), atol=1e-4)
    # Transforming new images must not refit: training output stays unchanged.
    before = a.transform(train)
    a.transform(other)
    np.testing.assert_allclose(a.transform(train), before)
    assert a.transform(other).shape == (100, 100)
