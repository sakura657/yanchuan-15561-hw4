"""Download CIFAR-10, build the stratified 45k/5k split, and save it.

Run with ``python src/prepare_data.py``. Running it again re-derives the split
from the seed and fails if it differs from the saved one.
"""

import platform
import sys

import numpy as np
import sklearn

from config import CLASS_NAMES, NUM_CLASSES, SEED, SPLIT_FILE, SPLIT_SUMMARY, VAL_SIZE
from data import (
    channel_stats, indices_digest, load_cifar10, make_split, save_split, set_seed,
    validate_split,
)


def main():
    """Create (or re-verify) the split files and print a short summary."""
    set_seed(SEED)
    x_train, y_train, x_test, y_test = load_cifar10()
    train_idx, val_idx = make_split(y_train, val_size=VAL_SIZE, seed=SEED)
    validate_split(train_idx, val_idx, y_train)
    digest = indices_digest(train_idx, val_idx)

    if SPLIT_SUMMARY.exists():
        import json
        saved = json.loads(SPLIT_SUMMARY.read_text())["sha256"]
        if saved != digest:
            sys.exit(f"Split differs from the saved one ({saved[:12]} vs {digest[:12]}). "
                     f"Delete {SPLIT_FILE.name} and {SPLIT_SUMMARY.name} to rebuild on purpose.")
        print(f"Saved split re-derived exactly from seed {SEED} (sha256 {digest[:12]}...).")

    # Normalization statistics use the 45k training images only, so neither the
    # validation set nor the test set leaks into preprocessing.
    mean, std = channel_stats(x_train[train_idx])

    summary = {
        "dataset": "CIFAR-10 (official torchvision release, MD5-verified)",
        "seed": SEED,
        "method": "sklearn.model_selection.train_test_split(stratify=labels, shuffle=True)",
        "sizes": {"train": int(len(train_idx)), "val": int(len(val_idx)), "test": int(len(y_test))},
        "per_class": {
            name: {
                "train": int((y_train[train_idx] == k).sum()),
                "val": int((y_train[val_idx] == k).sum()),
                "test": int((y_test == k).sum()),
            }
            for k, name in enumerate(CLASS_NAMES)
        },
        "train_channel_mean_rgb": mean,
        "train_channel_std_rgb": std,
        "sha256": digest,
        "versions": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "scikit-learn": sklearn.__version__,
        },
    }
    save_split(train_idx, val_idx, summary)

    print(f"train={len(train_idx):,}  val={len(val_idx):,}  test={len(y_test):,}  "
          f"({len(val_idx) // NUM_CLASSES} val images per class)")
    print("train channel mean (RGB):", [round(m, 4) for m in mean])
    print("train channel std  (RGB):", [round(s, 4) for s in std])
    print(f"Wrote {SPLIT_FILE.relative_to(SPLIT_FILE.parents[2])} and "
          f"{SPLIT_SUMMARY.relative_to(SPLIT_SUMMARY.parents[2])}")


if __name__ == "__main__":
    main()
