"""Checks for the CNN model, GPU augmentation and nested stratified subsets."""

import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from cnn_model import PAD, NarrowResNet, augment, count_parameters, crop_and_flip  # noqa: E402
from config import NUM_CLASSES  # noqa: E402
from data import stratified_subset  # noqa: E402

X = torch.randn(6, 3, 32, 32)


def test_model_shapes_and_size():
    model = NarrowResNet().eval()
    assert model(X).shape == (6, NUM_CLASSES)
    feats = model.stage_features(X)
    assert [f.shape[1] for f in feats] == [32, 64, 128, 256]
    assert 2.7e6 < count_parameters(model) < 2.9e6


def test_center_crop_without_flip_is_identity():
    b = len(X)
    out = crop_and_flip(X, torch.full((b,), PAD), torch.full((b,), PAD), torch.zeros(b, dtype=torch.bool))
    assert torch.equal(out, X)


def test_crop_shifts_and_flip():
    b = len(X)
    # Offset 0 moves the image down/right by PAD pixels; the top rows become zero padding.
    out = crop_and_flip(X, torch.zeros(b, dtype=torch.long), torch.full((b,), PAD),
                        torch.zeros(b, dtype=torch.bool))
    assert torch.equal(out[:, :, PAD:, :], X[:, :, :-PAD, :])
    assert torch.all(out[:, :, :PAD, :] == 0)
    flipped = crop_and_flip(X, torch.full((b,), PAD), torch.full((b,), PAD), torch.ones(b, dtype=torch.bool))
    assert torch.equal(flipped, X.flip(3))


def test_augment_is_reproducible_with_seed():
    a = augment(X, torch.Generator().manual_seed(1))
    b = augment(X, torch.Generator().manual_seed(1))
    c = augment(X, torch.Generator().manual_seed(2))
    assert torch.equal(a, b) and not torch.equal(a, c)


def test_stratified_subsets_are_balanced_and_nested():
    y = np.repeat(np.arange(NUM_CLASSES), 4_500)
    s1, s5, s15 = (stratified_subset(y, n) for n in (1_000, 5_000, 15_000))
    assert np.all(np.bincount(y[s1], minlength=NUM_CLASSES) == 100)
    assert np.all(np.bincount(y[s15], minlength=NUM_CLASSES) == 1_500)
    assert set(s1) <= set(s5) <= set(s15)
