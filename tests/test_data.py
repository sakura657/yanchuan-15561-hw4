"""Checks that the split is reproducible, stratified, and leaves the test set alone.

Fast tests use synthetic labels. Tests marked ``needs_data`` use the real
CIFAR-10 files and are skipped if ``src/prepare_data.py`` has not been run.
"""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from config import NUM_CLASSES, RAW_DIR, SEED, SPLIT_FILE, SPLIT_SUMMARY  # noqa: E402
from data import indices_digest, make_split, validate_split  # noqa: E402

SYNTH_LABELS = np.repeat(np.arange(NUM_CLASSES), 5_000)
np.random.default_rng(0).shuffle(SYNTH_LABELS)

needs_data = pytest.mark.skipif(
    not (SPLIT_FILE.exists() and (RAW_DIR / "cifar-10-batches-py").exists()),
    reason="run src/prepare_data.py first",
)


def test_same_seed_gives_identical_split():
    a = make_split(SYNTH_LABELS, seed=SEED)
    b = make_split(SYNTH_LABELS, seed=SEED)
    assert indices_digest(*a) == indices_digest(*b)


def test_different_seed_gives_different_split():
    a = make_split(SYNTH_LABELS, seed=SEED)
    b = make_split(SYNTH_LABELS, seed=SEED + 1)
    assert indices_digest(*a) != indices_digest(*b)


def test_split_is_exactly_stratified_and_disjoint():
    train_idx, val_idx = make_split(SYNTH_LABELS, seed=SEED)
    validate_split(train_idx, val_idx, SYNTH_LABELS)  # raises on failure
    assert np.all(np.bincount(SYNTH_LABELS[train_idx], minlength=NUM_CLASSES) == 4_500)


def test_validate_split_rejects_overlap():
    train_idx, val_idx = make_split(SYNTH_LABELS, seed=SEED)
    leaked = train_idx.copy()
    leaked[0] = val_idx[0]  # same sizes, but one validation image leaks into train
    with pytest.raises(ValueError, match="overlap"):
        validate_split(leaked, val_idx, SYNTH_LABELS)


@needs_data
def test_saved_split_matches_seed_and_digest():
    from data import load_cifar10, load_split

    _, y_train, _, y_test = load_cifar10()
    saved = load_split(SPLIT_FILE, SPLIT_SUMMARY)  # also checks the stored digest
    fresh = make_split(y_train, seed=SEED)
    assert indices_digest(*saved) == indices_digest(*fresh)
    assert len(y_test) == 10_000


@needs_data
def test_get_datasets_shapes():
    from data import get_datasets

    d = get_datasets()
    assert d["train"][0].shape == (45_000, 32, 32, 3)
    assert d["val"][0].shape == (5_000, 32, 32, 3)
    assert d["test"][0].shape == (10_000, 32, 32, 3)
    assert d["train"][0].dtype == np.uint8
