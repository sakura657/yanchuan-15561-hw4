"""Inspect CIFAR-10 before training: class balance, sample images, per-class means.

Run with ``python src/inspect_data.py`` after ``src/prepare_data.py``.

Outputs:
    output/tables/class_distribution.csv   counts and shares per class and split
    output/tables/class_distribution.md    the same table in Markdown
    output/tables/class_color_stats.csv    mean RGB / brightness per class (train)
    output/figures/class_distribution.png  grouped bar chart of class counts
    output/figures/samples_per_class.png   10 seeded random training images per class
    output/figures/class_mean_images.png   average training image of each class
"""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from config import CLASS_NAMES, FIG_DIR, NUM_CLASSES, SEED, TABLE_DIR
from data import get_datasets, set_seed

SPLITS = ["train", "val", "test"]
SPLIT_COLORS = {"train": "#2a6f97", "val": "#e09f3e", "test": "#6c757d"}
SAMPLES_PER_CLASS = 10


def class_distribution(datasets):
    """Count images per class in each split.

    Args:
        datasets: Output of ``data.get_datasets``.

    Returns:
        DataFrame indexed by class name with a count and a percentage column per
        split, plus a ``Total`` row.
    """
    table = pd.DataFrame(index=CLASS_NAMES)
    for split in SPLITS:
        counts = np.bincount(datasets[split][1], minlength=NUM_CLASSES)
        table[f"{split}_n"] = counts
        table[f"{split}_pct"] = (100 * counts / counts.sum()).round(2)
    table.loc["Total"] = [
        table[c].sum() if c.endswith("_n") else 100.0 for c in table.columns
    ]
    table[[f"{s}_n" for s in SPLITS]] = table[[f"{s}_n" for s in SPLITS]].astype(int)
    table.index.name = "class"
    return table


def plot_distribution(table, path):
    """Grouped bar chart of per-class counts for train, validation and test.

    Args:
        table: Output of ``class_distribution``.
        path: PNG output path.
    """
    counts = table.drop(index="Total")
    x = np.arange(NUM_CLASSES)
    width = 0.27
    fig, ax = plt.subplots(figsize=(11, 4.5))
    for i, split in enumerate(SPLITS):
        bars = ax.bar(x + (i - 1) * width, counts[f"{split}_n"], width,
                      label=f"{split} (n={table.loc['Total', f'{split}_n']:,})",
                      color=SPLIT_COLORS[split])
        ax.bar_label(bars, fmt="{:,.0f}", fontsize=7, padding=2)
    ax.set_xticks(x, CLASS_NAMES, rotation=30, ha="right")
    ax.set_ylabel("Number of images")
    ax.set_title("CIFAR-10 class distribution by split (stratified 45k / 5k / official 10k test)")
    ax.legend(frameon=False, ncol=3, loc="upper center")
    ax.spines[["top", "right"]].set_visible(False)
    ax.set_ylim(0, counts["train_n"].max() * 1.25)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_samples(x, y, path, per_class=SAMPLES_PER_CLASS, seed=SEED):
    """Grid of randomly drawn training images, one row per class.

    Images are drawn uniformly at random (with a fixed seed) rather than hand-picked,
    so the grid shows typical images, including hard or unusual ones.

    Args:
        x: ``uint8`` images of shape ``(N, 32, 32, 3)``.
        y: Labels of shape ``(N,)``.
        path: PNG output path.
        per_class: Number of images per class (columns).
        seed: Seed for the draw.
    """
    rng = np.random.default_rng(seed)
    fig, axes = plt.subplots(NUM_CLASSES, per_class, figsize=(per_class * 1.05, NUM_CLASSES * 1.1))
    for k, name in enumerate(CLASS_NAMES):
        chosen = rng.choice(np.flatnonzero(y == k), size=per_class, replace=False)
        for j, idx in enumerate(chosen):
            ax = axes[k, j]
            ax.imshow(x[idx], interpolation="nearest")
            ax.set_xticks([])
            ax.set_yticks([])
            for spine in ax.spines.values():
                spine.set_visible(False)
        axes[k, 0].set_ylabel(name, rotation=0, ha="right", va="center", fontsize=10)
    fig.suptitle(f"Random training images per class (seed {seed}, 32x32 px, shown unsmoothed)",
                 fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    fig.savefig(path, dpi=150)
    plt.close(fig)


def class_color_stats(x, y):
    """Mean RGB, brightness and pixel std of each class's training images.

    Large color differences between classes hint at shortcuts a raw-pixel model
    (such as an SVM on flattened pixels) can exploit without learning shape.

    Args:
        x: ``uint8`` images.
        y: Labels.

    Returns:
        Tuple ``(stats_df, mean_images)`` where ``mean_images`` has shape
        ``(10, 32, 32, 3)`` in [0, 1].
    """
    rows, mean_images = [], []
    for k, name in enumerate(CLASS_NAMES):
        xk = x[y == k].astype(np.float32) / 255.0
        mean_img = xk.mean(axis=0)
        mean_images.append(mean_img)
        r, g, b = mean_img.reshape(-1, 3).mean(axis=0)
        rows.append({
            "class": name,
            "mean_R": round(float(r), 4),
            "mean_G": round(float(g), 4),
            "mean_B": round(float(b), 4),
            "brightness": round(float(xk.mean()), 4),
            "blue_minus_red": round(float(b - r), 4),
            "pixel_std": round(float(xk.std()), 4),
        })
    return pd.DataFrame(rows).set_index("class"), np.stack(mean_images)


def plot_mean_images(mean_images, path):
    """Show the average training image of each class.

    Args:
        mean_images: Array of shape ``(10, 32, 32, 3)`` in [0, 1].
        path: PNG output path.
    """
    fig, axes = plt.subplots(1, NUM_CLASSES, figsize=(NUM_CLASSES * 1.3, 1.9))
    for k, ax in enumerate(axes):
        ax.imshow(mean_images[k], interpolation="nearest")
        ax.set_title(CLASS_NAMES[k], fontsize=9)
        ax.axis("off")
    fig.suptitle("Per-class mean training image (what a pure color/position model can see)",
                 fontsize=10)
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main():
    """Build all inspection tables and figures."""
    set_seed(SEED)
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    TABLE_DIR.mkdir(parents=True, exist_ok=True)
    datasets = get_datasets()
    x_train, y_train = datasets["train"]

    dist = class_distribution(datasets)
    dist.to_csv(TABLE_DIR / "class_distribution.csv")
    (TABLE_DIR / "class_distribution.md").write_text(dist.to_markdown() + "\n")
    plot_distribution(dist, FIG_DIR / "class_distribution.png")

    plot_samples(x_train, y_train, FIG_DIR / "samples_per_class.png")

    color_stats, mean_images = class_color_stats(x_train, y_train)
    color_stats.to_csv(TABLE_DIR / "class_color_stats.csv")
    plot_mean_images(mean_images, FIG_DIR / "class_mean_images.png")

    pd.set_option("display.width", 120)
    print("Class distribution:\n", dist, "\n", sep="")
    print("Per-class color statistics (train):\n", color_stats, sep="")


if __name__ == "__main__":
    main()
