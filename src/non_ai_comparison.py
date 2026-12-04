"""Compare the models with non-AI approaches: hand-written rules and people labeling by hand.

Inputs: the cited human results in ``data/human_benchmarks.json``, the test scores from
``final_eval.py`` and ``rule_baseline.py --test``, and the timings from ``time_models.py``.
Derived human numbers (seconds per image, hours and cost for 10,000 images) are computed here.

Usage: python src/non_ai_comparison.py
Writes ``output/final/non_ai_comparison.json``, ``output/tables/non_ai_comparison.csv`` and
``output/figures/non_ai_comparison.png``.
"""

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))

from cnn_analysis import COLORS, GRID, INK, MUTED, style  # noqa: E402
from config import DATA_DIR, FIG_DIR, OUTPUT_DIR, ROOT, SEED, TABLE_DIR  # noqa: E402

N_IMAGES = 10_000
CHANCE = 0.10


def load(path):
    """Read a JSON file, stopping with a clear message if it is missing."""
    if not path.exists():
        raise SystemExit(f"{path} not found. Run: python run_all.py")
    return json.loads(path.read_text())


def human_estimates(h):
    """Speed and cost of labeling by hand, derived from the CIFAR-10H session figures.

    15 minutes per 200 images also covers practice and attention checks, so these are upper
    bounds on time and cost per image.
    """
    c = h["cifar10h_2019"]
    sec = c["mean_session_minutes"] * 60 / c["images_per_participant"]
    usd = c["pay_usd_per_participant"] / c["images_per_participant"]
    return {"seconds_per_image": sec, "hours_for_10k": sec * N_IMAGES / 3600,
            "usd_per_image": usd, "usd_for_10k": usd * N_IMAGES}


def gather():
    """Assemble one row per approach: test accuracy and time to classify 10,000 images."""
    h = load(DATA_DIR / "human_benchmarks.json")
    t = load(OUTPUT_DIR / "final" / "test_results.json")
    rules = load(OUTPUT_DIR / "final" / "rule_baseline_test.json")
    timing = load(OUTPUT_DIR / "final" / "timing.json")
    tm = timing["models"]
    best_svm = next(m for m in t["models"] if m["model"] == "svm_hog_color")
    est = human_estimates(h)
    hp = h["ho_phuoc_2018"]

    rows = [
        {"key": "chance", "approach": "Random guessing", "kind": "non-AI",
         "acc": CHANCE, "acc_sd": None, "seconds_10k": None, "source": "10 balanced classes"},
        {"key": "rules", "approach": "Hand-written rules", "kind": "non-AI",
         "acc": rules["acc"], "acc_sd": None, "seconds_10k": tm["rules"]["seconds"],
         "source": "this project (rule_baseline.py), " + tm["rules"]["device"]},
        {"key": "people", "approach": "People labeling by hand", "kind": "non-AI",
         "acc": hp["accuracy_pct"] / 100, "acc_sd": hp["accuracy_sd_pct"] / 100,
         "seconds_10k": est["seconds_per_image"] * N_IMAGES,
         "source": "accuracy: Ho-Phuoc (2018); time: derived from CIFAR-10H (2019)"},
        {"key": "svm", "approach": "SVM, HOG + color features", "kind": "ML",
         "acc": best_svm["test_acc"], "acc_sd": None, "seconds_10k": tm["svm_hog_color"]["seconds"],
         "source": "this project, " + tm["svm_hog_color"]["device"] + ", with feature extraction"},
        {"key": "cnn", "approach": "CNN (learned features)", "kind": "ML",
         "acc": t["cnn_main_test_acc_mean"], "acc_sd": t["cnn_main_test_acc_std"],
         "seconds_10k": tm[f"cnn_main_seed{SEED}"]["seconds"],
         "source": "this project; accuracy: mean of 3 seeds; time: seed "
                   f"{SEED} on {tm[f'cnn_main_seed{SEED}']['device']}"},
    ]
    return rows, est, timing


def plot(rows, path):
    """Accuracy against time to classify 10,000 images (log scale), one labeled dot each."""
    style_map = {  # people and rules stay neutral: they are references, not model series
        "rules": (MUTED, "s"), "people": (INK, "D"),
        "svm": (COLORS["hog_color"], "^"), "cnn": (COLORS["cnn"], "o"),
    }
    fig, ax = plt.subplots(figsize=(8, 4.6))
    for r in rows:
        if r["seconds_10k"] is None:
            continue
        color, marker = style_map[r["key"]]
        x, y = r["seconds_10k"], r["acc"] * 100
        if r["acc_sd"]:
            ax.errorbar(x, y, yerr=r["acc_sd"] * 100, color=color, capsize=3, lw=1.2, zorder=2)
        ax.scatter(x, y, s=90, color=color, marker=marker, edgecolor="white", linewidth=2, zorder=3)
        ax.annotate(f"{r['approach']}\n{y:.1f}%", (x, y), textcoords="offset points",
                    xytext=(0, 12) if r["key"] != "people" else (-10, 12),
                    ha="center" if r["key"] != "people" else "right", fontsize=9, color=INK)
    ax.axhline(CHANCE * 100, color=MUTED, lw=1.2, ls="--")
    ax.text(0.12, CHANCE * 100 + 1.5, "random guessing 10%", fontsize=8, color=MUTED)
    ax.set_xscale("log")
    ax.set_xlim(0.08, 3e5)
    ax.set_ylim(0, 108)
    ticks = [0.1, 1, 10, 60, 600, 3600, 36000]
    ax.set_xticks(ticks, ["0.1 s", "1 s", "10 s", "1 min", "10 min", "1 h", "10 h"])
    ax.minorticks_off()
    ax.set(xlabel="Time to classify 10,000 test images (log scale)", ylabel="Test accuracy (%)",
           title="Accuracy vs speed: non-AI approaches and trained models")
    style(ax)
    ax.grid(axis="x", color=GRID, linewidth=0.6)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main():
    rows, est, timing = gather()
    out = {"n_images": N_IMAGES, "human_estimates": est, "cpu": timing["cpu"], "rows": rows}
    (OUTPUT_DIR / "final" / "non_ai_comparison.json").write_text(json.dumps(out, indent=2))
    pd.DataFrame(rows).drop(columns="key").to_csv(TABLE_DIR / "non_ai_comparison.csv", index=False)
    plot(rows, FIG_DIR / "non_ai_comparison.png")
    for r in rows:
        s = "" if r["seconds_10k"] is None else f"{r['seconds_10k']:>10.1f} s"
        print(f"{r['approach']:<28} {r['acc']:.4f} {s}")
    print(f"people: {est['seconds_per_image']:.1f} s/image, {est['hours_for_10k']:.1f} h and "
          f"${est['usd_for_10k']:.0f} for 10,000 images")
    print(f"-> output/final/non_ai_comparison.json, {(FIG_DIR / 'non_ai_comparison.png').relative_to(ROOT)}")


if __name__ == "__main__":
    main()
