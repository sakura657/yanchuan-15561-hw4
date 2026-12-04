"""Reproducible CIFAR-10 loading and train/validation splitting.

The official 50,000-image training set is split into 45,000 train and 5,000
validation images with a stratified split. The official 10,000-image test set is
loaded separately and never touched by the split or by any statistic computed here.
"""

import hashlib
import json
import os
import random

import numpy as np
from sklearn.model_selection import train_test_split

from config import (
    CLASS_NAMES, EXPECTED_TEST, EXPECTED_TRAIN, IMAGE_SHAPE, NUM_CLASSES,
    RAW_DIR, SEED, SPLIT_FILE, SPLIT_SUMMARY, VAL_SIZE,
)


def set_seed(seed=SEED):
    """Seed Python, NumPy and (if installed) PyTorch random number generators.

    Args:
        seed: Integer seed applied to every library.
    """
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch
    except ImportError:
        return
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_cifar10(root=RAW_DIR):
    """Load the official CIFAR-10 train and test sets as NumPy arrays.

    Downloads the dataset into ``root`` on first use. torchvision verifies the
    archive's MD5 checksum before extracting it.

    Args:
        root: Directory that holds (or will hold) ``cifar-10-batches-py``.

    Returns:
        Tuple ``(x_train, y_train, x_test, y_test)``. Images are ``uint8`` arrays of
        shape ``(N, 32, 32, 3)``; labels are ``int64`` arrays of shape ``(N,)``.

    Raises:
        ValueError: If the loaded arrays don't match the official CIFAR-10 sizes.
    """
    from torchvision.datasets import CIFAR10

    root.mkdir(parents=True, exist_ok=True)
    train = CIFAR10(root=str(root), train=True, download=True)
    test = CIFAR10(root=str(root), train=False, download=True)

    x_train = np.asarray(train.data, dtype=np.uint8)
    y_train = np.asarray(train.targets, dtype=np.int64)
    x_test = np.asarray(test.data, dtype=np.uint8)
    y_test = np.asarray(test.targets, dtype=np.int64)

    _check(x_train.shape == (EXPECTED_TRAIN, *IMAGE_SHAPE), f"train shape {x_train.shape}")
    _check(x_test.shape == (EXPECTED_TEST, *IMAGE_SHAPE), f"test shape {x_test.shape}")
    _check(list(train.classes) == CLASS_NAMES, f"class names {train.classes}")
    _check(np.all(np.bincount(y_train, minlength=NUM_CLASSES) == EXPECTED_TRAIN // NUM_CLASSES),
           "official train set is not 5,000 images per class")
    _check(np.all(np.bincount(y_test, minlength=NUM_CLASSES) == EXPECTED_TEST // NUM_CLASSES),
           "official test set is not 1,000 images per class")
    return x_train, y_train, x_test, y_test


def make_split(y_train, val_size=VAL_SIZE, seed=SEED):
    """Create a stratified train/validation split of the official training set.

    Args:
        y_train: Labels of the 50,000 official training images.
        val_size: Number of images to hold out for validation.
        seed: Seed for the shuffle inside ``train_test_split``.

    Returns:
        Tuple ``(train_idx, val_idx)`` of sorted ``int64`` index arrays into the
        official training set.
    """
    all_idx = np.arange(len(y_train))
    train_idx, val_idx = train_test_split(
        all_idx, test_size=val_size, stratify=y_train, random_state=seed, shuffle=True,
    )
    return np.sort(train_idx).astype(np.int64), np.sort(val_idx).astype(np.int64)


def indices_digest(train_idx, val_idx):
    """Return a SHA-256 fingerprint of a split, used to confirm it is unchanged.

    Args:
        train_idx: Training indices.
        val_idx: Validation indices.

    Returns:
        Hex digest string.
    """
    h = hashlib.sha256()
    h.update(np.ascontiguousarray(train_idx, dtype=np.int64).tobytes())
    h.update(np.ascontiguousarray(val_idx, dtype=np.int64).tobytes())
    return h.hexdigest()


def validate_split(train_idx, val_idx, y_train, val_size=VAL_SIZE):
    """Fail loudly unless the split is complete, disjoint and exactly stratified.

    Args:
        train_idx: Training indices into the official training set.
        val_idx: Validation indices into the official training set.
        y_train: Labels of the official training set.
        val_size: Expected validation size.

    Raises:
        ValueError: If any check fails.
    """
    n = len(y_train)
    _check(len(val_idx) == val_size, f"validation size {len(val_idx)} != {val_size}")
    _check(len(train_idx) == n - val_size, f"train size {len(train_idx)} != {n - val_size}")
    _check(len(np.intersect1d(train_idx, val_idx)) == 0, "train and validation overlap")
    _check(np.array_equal(np.union1d(train_idx, val_idx), np.arange(n)),
           "train + validation does not cover the official training set")
    per_class_val = val_size // NUM_CLASSES
    _check(np.all(np.bincount(y_train[val_idx], minlength=NUM_CLASSES) == per_class_val),
           f"validation set is not {per_class_val} images per class")


def channel_stats(x):
    """Per-channel mean and standard deviation of images scaled to [0, 1].

    Computed in float64, one channel at a time, to keep memory use low.

    Args:
        x: ``uint8`` array of shape ``(N, H, W, 3)``.

    Returns:
        Tuple ``(mean, std)`` of length-3 lists (RGB order).
    """
    means, stds = [], []
    for c in range(x.shape[-1]):
        ch = x[..., c].astype(np.float64) / 255.0
        means.append(float(ch.mean()))
        stds.append(float(ch.std()))
    return means, stds


def save_split(train_idx, val_idx, summary, split_file=SPLIT_FILE, summary_file=SPLIT_SUMMARY):
    """Write split indices (``.npz``) and a human-readable summary (``.json``).

    Args:
        train_idx: Training indices.
        val_idx: Validation indices.
        summary: Dict of metadata to store as JSON.
        split_file: Output path for the indices.
        summary_file: Output path for the summary.
    """
    split_file.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(split_file, train_idx=train_idx, val_idx=val_idx)
    summary_file.write_text(json.dumps(summary, indent=2) + "\n")


def load_split(split_file=SPLIT_FILE, summary_file=SPLIT_SUMMARY):
    """Load saved split indices and check them against the stored fingerprint.

    Args:
        split_file: Path to the ``.npz`` written by ``save_split``.
        summary_file: Path to the matching JSON summary.

    Returns:
        Tuple ``(train_idx, val_idx)``.

    Raises:
        ValueError: If the indices don't match the recorded SHA-256 digest.
    """
    with np.load(split_file) as f:
        train_idx, val_idx = f["train_idx"], f["val_idx"]
    expected = json.loads(summary_file.read_text())["sha256"]
    _check(indices_digest(train_idx, val_idx) == expected,
           f"{split_file.name} does not match the digest in {summary_file.name}")
    return train_idx, val_idx


def get_datasets():
    """Load CIFAR-10 and apply the saved split.

    This is the entry point model code should use. Run ``src/prepare_data.py``
    once first to create the split files.

    Returns:
        Dict with keys ``train``, ``val`` and ``test``; each value is a tuple
        ``(images_uint8, labels)``.
    """
    x_train, y_train, x_test, y_test = load_cifar10()
    train_idx, val_idx = load_split()
    validate_split(train_idx, val_idx, y_train)
    return {
        "train": (x_train[train_idx], y_train[train_idx]),
        "val": (x_train[val_idx], y_train[val_idx]),
        "test": (x_test, y_test),
    }


def stratified_subset(y, n, seed=SEED):
    """Pick ``n`` indices with an equal number per class; smaller sizes are nested.

    Each class's indices are shuffled once with ``seed`` and the first
    ``n / num_classes`` are taken, so the 1k subset is contained in the 5k
    subset, which is contained in the 15k subset.

    Args:
        y: Labels of the pool to draw from.
        n: Subset size; must be a multiple of the number of classes.
        seed: Seed for the per-class shuffle.

    Returns:
        Sorted ``int64`` array of indices into ``y``.
    """
    _check(n % NUM_CLASSES == 0, f"subset size {n} is not a multiple of {NUM_CLASSES}")
    rng = np.random.default_rng(seed)
    per_class = n // NUM_CLASSES
    picked = []
    for k in range(NUM_CLASSES):
        idx = np.flatnonzero(y == k)
        _check(len(idx) >= per_class, f"class {k} has fewer than {per_class} images")
        picked.append(rng.permutation(idx)[:per_class])
    return np.sort(np.concatenate(picked)).astype(np.int64)


def _check(condition, message):
    if not condition:
        raise ValueError(f"Data check failed: {message}")
