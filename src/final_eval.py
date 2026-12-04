"""Stage 4, part 2: the one-time evaluation of every frozen model on the official test set.

Run with ``python src/final_eval.py`` (about 20 minutes) after ``src/freeze_models.py``.

This is the only script that uses the 10,000 test images. It first checks that
every model file still matches ``output/final/frozen_manifest.json``, and it
refuses to run again once ``output/final/test_results.json`` exists (pass
``--rerun`` to recompute; the numbers should come out the same).

Reported on test (validation shown alongside):
    * accuracy with a 95% bootstrap interval, and macro-F1, for every model
    * paired bootstrap of the CNN - HOG + color SVM accuracy difference
    * per-class accuracy and confusion matrices
    * CNN calibration before and after the temperature fitted on validation
    * the corruption suite from stage 4 part 1
    * the data-efficiency curve (models trained on 1k / 5k / 15k / 45k images)
"""

import argparse
import json
import sys

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.special import softmax
from sklearn.metrics import confusion_matrix, f1_score

from cnn_experiments import MAIN_SEEDS, SUBSET_SIZES
from config import CLASS_NAMES, FIG_DIR, NUM_CLASSES, ROOT, SEED, TABLE_DIR
from corruptions import all_conditions, corrupt
from data import get_datasets, set_seed
from freeze_models import FINAL_DIR, verify_manifest
from limitations import (SERIES, calib_stats, cnn_logits, load_cnn, load_svm, plot_reliability,
                         plot_robustness, reliability_bins, style, svm_labels)
from svm_baseline import per_class_accuracy
from train_cnn import get_device

RESULTS = FINAL_DIR / "test_results.json"
N_BOOT = 2_000
MAIN = [f"cnn_main_seed{s}" for s in MAIN_SEEDS]
MODELS = {
    "svm_raw": "RBF SVM, raw pixels",
    "svm_hog": "RBF SVM, HOG",
    "svm_hog_color": "RBF SVM, HOG + color",
    "svm_raw_linear": "Linear SVM, raw pixels",
    "svm_hog_linear": "Linear SVM, HOG",
    "svm_hog_color_linear": "Linear SVM, HOG + color",
    **{m: f"CNN seed {s}" for m, s in zip(MAIN, MAIN_SEEDS)},
    f"cnn_noaug_seed{SEED}": "CNN, no augmentation",
    **{f"cnn_subset{n}_seed{SEED}": f"CNN, {n:,} training images" for n in SUBSET_SIZES},
    **{f"svm_hog_color_subset{n}": f"RBF SVM, HOG + color, {n:,} training images" for n in SUBSET_SIZES},
}
ROBUST_MODELS = ["svm_raw", "svm_hog", "svm_hog_color", *MAIN, f"cnn_noaug_seed{SEED}"]
CALIB_MODELS = [*MAIN, f"cnn_noaug_seed{SEED}", f"cnn_subset1000_seed{SEED}"]


def bootstrap_ci(correct, n_boot=N_BOOT, seed=SEED):
    """95% percentile bootstrap interval for accuracy.

    Args:
        correct: Boolean array, one entry per test image.

    Returns:
        Tuple ``(low, high)``.
    """
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(correct), size=(n_boot, len(correct)))
    accs = correct[idx].mean(axis=1)
    return float(np.percentile(accs, 2.5)), float(np.percentile(accs, 97.5))


def paired_bootstrap(correct_a, correct_b, n_boot=N_BOOT, seed=SEED):
    """Accuracy difference a - b with a 95% paired bootstrap interval (same resampled images)."""
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(correct_a), size=(n_boot, len(correct_a)))
    diffs = correct_a[idx].mean(axis=1) - correct_b[idx].mean(axis=1)
    return {"diff": float(correct_a.mean() - correct_b.mean()),
            "ci_low": float(np.percentile(diffs, 2.5)), "ci_high": float(np.percentile(diffs, 97.5))}


def predict(key, x, device, cache):
    """Labels (and logits for CNNs) for model ``key``; models are loaded once and cached."""
    if key not in cache:
        cache[key] = load_cnn(key, device) if key.startswith("cnn") else load_svm(key)
    model = cache[key]
    if key.startswith("cnn"):
        logits = cnn_logits(model, x, device)
        return logits.argmax(1), logits
    return svm_labels(model, x), None


def plot_test_accuracy(summary, path):
    """Dot plot: test accuracy with 95% bootstrap interval, validation accuracy as a hollow marker."""
    s = summary.iloc[::-1]
    fig, ax = plt.subplots(figsize=(9, 0.42 * len(s) + 1.4))
    y = np.arange(len(s))
    ax.errorbar(s.test_acc * 100, y, xerr=[(s.test_acc - s.ci_low) * 100, (s.ci_high - s.test_acc) * 100],
                fmt="o", ms=7, color="#2a78d6", ecolor="#2a78d6", elinewidth=1.5, capsize=3,
                label="test accuracy (95% bootstrap interval)")
    ax.scatter(s.val_acc * 100, y, s=45, facecolors="none", edgecolors="#eb6834", linewidths=1.5,
               zorder=3, label="validation accuracy")
    ax.set_yticks(y, s.label, fontsize=9)
    ax.set_xlabel("Accuracy (%)")
    ax.set_title("Final evaluation on the 10,000 official test images", fontsize=11)
    ax.legend(frameon=False, loc="center", fontsize=8)
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="x", color="#e6e5e0", linewidth=0.6)
    ax.set_axisbelow(True)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_confusions_test(y, preds, titles, path):
    """Row-normalized test confusion matrices side by side."""
    fig, axes = plt.subplots(1, len(preds), figsize=(6 * len(preds), 5.6))
    for ax, pred, title in zip(axes, preds, titles):
        cm = confusion_matrix(y, pred, normalize="true")
        ax.imshow(cm, cmap="Blues", vmin=0, vmax=1)
        for i in range(NUM_CLASSES):
            for j in range(NUM_CLASSES):
                if cm[i, j] >= 0.05:
                    ax.text(j, i, f"{cm[i, j] * 100:.0f}", ha="center", va="center", fontsize=7,
                            color="white" if cm[i, j] > 0.5 else "#0b0b0b")
        ax.set_xticks(range(NUM_CLASSES), CLASS_NAMES, rotation=60, ha="right", fontsize=8)
        ax.set_yticks(range(NUM_CLASSES), CLASS_NAMES, fontsize=8)
        ax.set(xlabel="Predicted class", title=title)
    axes[0].set_ylabel("True class")
    fig.suptitle("Test confusion matrices (% of each true class; cells under 5% blank)", fontsize=11)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_efficiency_test(eff, path):
    """Accuracy vs training-set size: test (solid) and validation (dashed) for both models."""
    fig, ax = plt.subplots(figsize=(8, 4.6))
    sizes = eff.train_images.values
    for model, label, color, marker in [("cnn", "CNN", "#eda100", "D"), ("svm", "HOG + color SVM", "#1baf7a", "^")]:
        ax.plot(sizes, eff[f"{model}_test"] * 100, color=color, marker=marker, ms=7, lw=2, label=f"{label}, test")
        ax.plot(sizes, eff[f"{model}_val"] * 100, color=color, marker=marker, ms=6, lw=1.2, ls="--",
                mfc="none", label=f"{label}, validation")
        for s_, a in zip(sizes, eff[f"{model}_test"]):
            ax.annotate(f"{a:.1%}", (s_, a * 100), textcoords="offset points", xytext=(0, 9),
                        ha="center", fontsize=8)
    ax.set_xscale("log")
    ax.set_xticks(sizes, [f"{s_:,}" for s_ in sizes])
    ax.minorticks_off()
    ax.set(xlabel="Training images (log scale)", ylabel="Accuracy (%)",
           title="Data efficiency on the test set")
    ax.legend(frameon=False, fontsize=8, loc="lower right")
    style(ax)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main():
    """Verify the freeze, then evaluate every model on the test set once."""
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--rerun", action="store_true", help="recompute even if test results exist")
    args = p.parse_args()
    manifest = verify_manifest()
    if RESULTS.exists() and not args.rerun:
        sys.exit(f"{RESULTS.relative_to(ROOT)} exists: the test set was already evaluated. "
                 "Use --rerun to recompute.")
    set_seed(SEED)
    device = get_device()
    data = get_datasets()
    (x_va, y_va), (x_te, y_te) = data["val"], data["test"]
    temps = json.loads((ROOT / manifest["temperatures_source"]).read_text())
    cache, preds_te, logits_te, rows = {}, {}, {}, []

    # Clean accuracy on validation and test for every model.
    for key, label in MODELS.items():
        pv, _ = predict(key, x_va, device, cache)
        pt, lt = predict(key, x_te, device, cache)
        preds_te[key], logits_te[key] = pt, lt
        correct = pt == y_te
        lo, hi = bootstrap_ci(correct)
        rows.append({"model": key, "label": label, "val_acc": float((pv == y_va).mean()),
                     "test_acc": float(correct.mean()), "ci_low": lo, "ci_high": hi,
                     "test_macro_f1": float(f1_score(y_te, pt, average="macro"))})
        print(f"{label:45s} val {rows[-1]['val_acc']:.4f}  test {rows[-1]['test_acc']:.4f} "
              f"[{lo:.4f}, {hi:.4f}]", flush=True)
    summary = pd.DataFrame(rows)
    summary["test_minus_val_pp"] = (summary.test_acc - summary.val_acc) * 100
    summary.round(4).to_csv(TABLE_DIR / "test_summary.csv", index=False)
    (TABLE_DIR / "test_summary.md").write_text(summary.drop(columns="model").round(4).to_markdown(index=False) + "\n")
    headline = summary[summary.model.isin(["svm_raw", "svm_hog", "svm_hog_color", "svm_hog_color_linear",
                                           *MAIN, f"cnn_noaug_seed{SEED}"])]
    plot_test_accuracy(headline, FIG_DIR / "test_accuracy.png")

    # CNN minus the best SVM, paired on the same test images.
    svm_ok = preds_te["svm_hog_color"] == y_te
    paired = {key: paired_bootstrap(preds_te[key] == y_te, svm_ok) for key in MAIN}
    main_mean_ok = np.mean([preds_te[k] == y_te for k in MAIN], axis=0)  # per-image share of seeds right
    paired["cnn_mean_of_seeds"] = paired_bootstrap(main_mean_ok, svm_ok.astype(float))
    cnn_accs = summary.set_index("model").loc[MAIN].test_acc
    print(f"CNN 3 seeds: {cnn_accs.mean():.4f} +/- {cnn_accs.std(ddof=1):.4f}; "
          f"minus HOG+color SVM: {paired['cnn_mean_of_seeds']}", flush=True)

    # Per-class accuracy and confusion matrices.
    pc = pd.DataFrame({"class": CLASS_NAMES,
                       "svm_raw": per_class_accuracy(y_te, preds_te["svm_raw"]),
                       "svm_hog_color": per_class_accuracy(y_te, preds_te["svm_hog_color"]),
                       "cnn_mean_of_seeds": np.mean([per_class_accuracy(y_te, preds_te[k]) for k in MAIN], axis=0)})
    pc.round(4).to_csv(TABLE_DIR / "test_per_class_accuracy.csv", index=False)
    plot_confusions_test(y_te, [preds_te["svm_hog_color"], preds_te[f"cnn_main_seed{SEED}"]],
                         [f"HOG + color SVM (test acc {svm_ok.mean():.1%})",
                          f"CNN seed {SEED} (test acc {(preds_te[f'cnn_main_seed{SEED}'] == y_te).mean():.1%})"],
                         FIG_DIR / "test_confusion_matrices.png")

    # Calibration with the temperatures fitted on validation.
    calib_rows = []
    for key in CALIB_MODELS:
        for temp_label, t in [("none", 1.0), ("fitted on val", temps[key])]:
            calib_rows.append({"model": key, "temperature": temp_label, "T": round(t, 4),
                               **calib_stats(logits_te[key], y_te, t)})
    calib = pd.DataFrame(calib_rows)
    calib.round(4).to_csv(TABLE_DIR / "calibration_test.csv", index=False)
    print(calib.round(4).to_string(index=False), flush=True)
    key = f"cnn_main_seed{SEED}"
    t = temps[key]
    plot_reliability(
        {f"CNN seed {SEED}, raw softmax": reliability_bins(softmax(logits_te[key], axis=1), y_te),
         f"CNN seed {SEED}, temperature {t:.2f}": reliability_bins(softmax(logits_te[key] / t, axis=1), y_te),
         "CNN, 1,000 training images": reliability_bins(softmax(logits_te[f"cnn_subset1000_seed{SEED}"], axis=1), y_te)},
        {f"CNN seed {SEED}, raw softmax": calib_stats(logits_te[key], y_te),
         f"CNN seed {SEED}, temperature {t:.2f}": calib_stats(logits_te[key], y_te, t),
         "CNN, 1,000 training images": calib_stats(logits_te[f"cnn_subset1000_seed{SEED}"], y_te)},
        FIG_DIR / "reliability_test.png", split="test")

    # Corruption suite on test.
    rob_rows = [{"model": k, "corruption": "clean", "level": 0, "acc": float((preds_te[k] == y_te).mean())}
                for k in ROBUST_MODELS]
    for name, level in all_conditions():
        xc = corrupt(x_te, name, level)
        for k in ROBUST_MODELS:
            pred, _ = predict(k, xc, device, cache)
            rob_rows.append({"model": k, "corruption": name, "level": level, "acc": float((pred == y_te).mean())})
        print(f"test {name} {level}: " + "  ".join(f"{r['model']}={r['acc']:.3f}" for r in rob_rows[-len(ROBUST_MODELS):]),
              flush=True)
    rob = pd.DataFrame(rob_rows)
    clean = rob[rob.level == 0].set_index("model").acc
    rob["retention"] = rob.acc / rob.model.map(clean)
    rob.round(4).to_csv(TABLE_DIR / "robustness_test.csv", index=False)
    ser = rob.copy()
    ser["series"] = ser.model.where(~ser.model.str.startswith("cnn_main"), "cnn_main")
    ser = ser.groupby(["series", "corruption", "level"], as_index=False)[["acc", "retention"]].mean()
    plot_robustness(ser, "retention", "Accuracy retained (% of clean)",
                    "Robustness on the test set: share of clean accuracy kept under corruption",
                    FIG_DIR / "robustness_retention_test.png")
    plot_robustness(ser, "acc", "Test accuracy (%)", "Accuracy under corruption (test set)",
                    FIG_DIR / "robustness_accuracy_test.png")
    rob_summary = (ser[ser.level > 0].groupby(["series", "level"]).retention.mean().unstack()
                   .rename(columns=lambda c: f"mean_retention_level{c}"))
    rob_summary.round(4).to_csv(TABLE_DIR / "robustness_summary_test.csv")

    # Data efficiency on test.
    s = summary.set_index("model")
    sizes = SUBSET_SIZES + [45_000]
    cnn_keys = [f"cnn_subset{n}_seed{SEED}" for n in SUBSET_SIZES] + [f"cnn_main_seed{SEED}"]
    svm_keys = [f"svm_hog_color_subset{n}" for n in SUBSET_SIZES] + ["svm_hog_color"]
    eff = pd.DataFrame({"train_images": sizes,
                        "cnn_val": s.loc[cnn_keys].val_acc.values, "cnn_test": s.loc[cnn_keys].test_acc.values,
                        "svm_val": s.loc[svm_keys].val_acc.values, "svm_test": s.loc[svm_keys].test_acc.values})
    eff.round(4).to_csv(TABLE_DIR / "data_efficiency_test.csv", index=False)
    plot_efficiency_test(eff, FIG_DIR / "data_efficiency_test.png")

    RESULTS.write_text(json.dumps({
        "manifest_frozen_at": manifest["frozen_at"],
        "n_test": int(len(y_te)),
        "models": summary.drop(columns="label").round(4).to_dict(orient="records"),
        "cnn_main_test_acc_mean": float(cnn_accs.mean()),
        "cnn_main_test_acc_std": float(cnn_accs.std(ddof=1)),
        "paired_cnn_minus_svm_hog_color": paired,
        "robustness_mean_retention": rob_summary.round(4).to_dict(orient="index"),
    }, indent=2) + "\n")
    print(f"Wrote {RESULTS.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
