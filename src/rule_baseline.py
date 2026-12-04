"""A non-AI baseline: a short decision list of hand-written color and layout rules.

Nothing here is learned. Each rule uses one or two simple image statistics, with round-number
thresholds set by hand from the per-class medians of those statistics on the 45,000 training
images (printed by ``--stats``). No threshold was searched or optimized; that would make it a
decision tree, i.e. machine learning. The rules were written once, then checked on validation.

Usage:
    python src/rule_baseline.py --stats   # per-class medians on training images (design aid)
    python src/rule_baseline.py           # accuracy on training and validation
    python src/rule_baseline.py --test    # one-time test score; refuses if the rules are not
                                          # committed, or if a test score exists (use --rerun)
"""

import argparse
import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

from config import CLASS_NAMES, OUTPUT_DIR, ROOT  # noqa: E402
from data import get_datasets  # noqa: E402

OUT_DIR = OUTPUT_DIR / "rules"
TEST_FILE = OUTPUT_DIR / "final" / "rule_baseline_test.json"
DEFAULT_CLASS = "cat"

# Ordered decision list: the first rule whose condition holds gives the label.
# (plain-English description, condition on the statistics, predicted class)
RULES = [
    ("Blue upper third and blue lower third (sky over water)",
     lambda s: (s.top_blue > 0.05) & (s.bottom_blue > 0.02), "ship"),
    ("Blue upper third, lower third not blue (sky over land or plane body)",
     lambda s: s.top_blue > 0.05, "airplane"),
    ("Many sharp edges, dull colors, bright upper third",
     lambda s: (s.edges > 0.063) & (s.saturation < 0.25) & (s.top_brightness > 0.55), "truck"),
    ("Many sharp edges, dull colors",
     lambda s: (s.edges > 0.063) & (s.saturation < 0.25), "automobile"),
    ("Strong colors, dark upper third, fairly busy texture",
     lambda s: (s.saturation > 0.30) & (s.top_brightness < 0.45) & (s.edges > 0.055), "frog"),
    ("Greenish, smooth, brown/green ground",
     lambda s: (s.greenness > 0.02) & (s.edges < 0.05) & (s.bottom_blue < -0.09), "deer"),
    ("Greenish and smooth",
     lambda s: (s.greenness > 0.02) & (s.edges < 0.05), "bird"),
    ("Brown/green ground and an object that stands out from the border",
     lambda s: (s.bottom_blue < -0.10) & (s.center_contrast > 0.13), "horse"),
    ("Bright upper third (light background)",
     lambda s: s.top_brightness > 0.50, "dog"),
]


def image_stats(x):
    """Simple per-image statistics a person can read off a photo.

    Args:
        x: ``uint8`` images, shape ``(N, 32, 32, 3)``.

    Returns:
        DataFrame with one row per image. Colors are in [0, 1]. ``top``/``bottom`` are the
        upper and lower 10 rows; ``edges`` is the mean absolute difference between neighboring
        gray pixels; ``center_contrast`` is the brightness gap between the central 16x16 square
        and the top and bottom 4-row borders.
    """
    x = x.astype(np.float32) / 255
    r, g, b = x[..., 0], x[..., 1], x[..., 2]
    gray = x.mean(-1)
    mx, mn = x.max(-1), x.min(-1)
    sat = (mx - mn) / np.maximum(mx, 1e-6)
    n = len(x)
    border = np.concatenate([gray[:, :4].reshape(n, -1), gray[:, 28:].reshape(n, -1)], axis=1)
    return pd.DataFrame({
        "top_blue": (b - r)[:, :10].mean((1, 2)),
        "bottom_blue": (b - r)[:, 22:].mean((1, 2)),
        "top_brightness": gray[:, :10].mean((1, 2)),
        "greenness": (g - (r + b) / 2).mean((1, 2)),
        "saturation": sat.mean((1, 2)),
        "edges": (np.abs(np.diff(gray, axis=1)).mean((1, 2))
                  + np.abs(np.diff(gray, axis=2)).mean((1, 2))) / 2,
        "center_contrast": np.abs(gray[:, 8:24, 8:24].mean((1, 2)) - border.mean(1)),
    })


def classify(x):
    """Apply the decision list to images.

    Returns:
        (labels, rule_index): predicted class indices, and which rule fired
        (``len(RULES)`` means the default class).
    """
    s = image_stats(x)
    labels = np.full(len(x), CLASS_NAMES.index(DEFAULT_CLASS))
    fired = np.full(len(x), len(RULES))
    for i, (_, cond, cls) in reversed(list(enumerate(RULES))):
        hit = np.asarray(cond(s), dtype=bool)
        labels[hit], fired[hit] = CLASS_NAMES.index(cls), i
    return labels, fired


def evaluate(x, y):
    """Accuracy, per-class accuracy, and how often and how well each rule fires."""
    pred, fired = classify(x)
    per_class = {c: float((pred[y == k] == k).mean()) for k, c in enumerate(CLASS_NAMES)}
    rules = []
    for i in range(len(RULES) + 1):
        m = fired == i
        desc, cls = (RULES[i][0], RULES[i][2]) if i < len(RULES) else ("Otherwise", DEFAULT_CLASS)
        rules.append({"rule": desc, "predicts": cls, "share": float(m.mean()),
                      "precision": float((pred[m] == y[m]).mean()) if m.any() else None})
    return {"n": int(len(y)), "acc": float((pred == y).mean()), "per_class": per_class,
            "rules": rules, "predicted_counts": np.bincount(pred, minlength=10).tolist()}


def rules_committed():
    """True if this file has no uncommitted changes, so the test score matches a commit."""
    rel = Path(__file__).resolve().relative_to(ROOT)
    tracked = subprocess.run(["git", "ls-files", "--error-unmatch", str(rel)], cwd=ROOT,
                             capture_output=True).returncode == 0
    clean = subprocess.run(["git", "diff", "--quiet", "HEAD", "--", str(rel)], cwd=ROOT).returncode == 0
    return tracked and clean


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--stats", action="store_true", help="print per-class medians on training")
    ap.add_argument("--test", action="store_true", help="score the frozen rules on the test set")
    ap.add_argument("--rerun", action="store_true", help="allow overwriting an existing test score")
    args = ap.parse_args()
    data = get_datasets()

    if args.stats:
        x, y = data["train"]
        s = image_stats(x).assign(cls=[CLASS_NAMES[k] for k in y])
        with pd.option_context("display.width", 200, "display.max_columns", 20):
            print(s.groupby("cls").median().round(3))
        return

    if args.test:
        if not rules_committed():
            raise SystemExit("Commit src/rule_baseline.py before scoring it on the test set.")
        if TEST_FILE.exists() and not args.rerun:
            raise SystemExit(f"{TEST_FILE} exists; the test set is scored once. Use --rerun.")
        commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True,
                                text=True).stdout.strip()
        res = evaluate(*data["test"])
        res.update(git_commit=commit, scored_at=datetime.now(timezone.utc).isoformat(timespec="seconds"))
        TEST_FILE.parent.mkdir(parents=True, exist_ok=True)
        TEST_FILE.write_text(json.dumps(res, indent=2))
        print(f"test accuracy {res['acc']:.4f} -> {TEST_FILE.relative_to(ROOT)}")
        return

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out = {"design": {"default_class": DEFAULT_CLASS, "n_rules": len(RULES),
                      "rules": [{"rule": d, "predicts": c} for d, _, c in RULES]},
           "train": evaluate(*data["train"]), "val": evaluate(*data["val"])}
    (OUT_DIR / "results.json").write_text(json.dumps(out, indent=2))
    for split in ("train", "val"):
        print(f"{split}: accuracy {out[split]['acc']:.4f}")
    print(pd.DataFrame(out["val"]["rules"]).round(3).to_string())
    print("per-class (val):", {k: round(v, 3) for k, v in out["val"]["per_class"].items()})


if __name__ == "__main__":
    main()
