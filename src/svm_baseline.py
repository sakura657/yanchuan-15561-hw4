"""SVM baseline on three hand-designed feature sets, tuned on the validation set.

Run with ``python src/svm_baseline.py`` (about 30 minutes on an M1 Pro).

Protocol, for each feature set (raw pixels, HOG, HOG + color histogram):

1. Fit the feature pipeline (standardize + PCA) on the 45k training images.
2. Coarse grid over C x gamma for an RBF SVM, trained on a stratified 10k
   subset of the training set and scored on the 5k validation set.
3. Retrain the top 3 settings on all 45k training images, one at a time (so
   the timings are clean), and keep the best by validation accuracy.
4. Fit a linear SVM on the same features as a reference (C tuned on validation).
5. Color-shortcut check: score the chosen model on grayscale validation images.

The official test set is not loaded here. All models are scored on it once, in
the final evaluation stage.
"""

import json
import time

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from sklearn.model_selection import train_test_split
from sklearn.svm import SVC, LinearSVC

from config import CLASS_NAMES, FIG_DIR, NUM_CLASSES, OUTPUT_DIR, ROOT, SEED, TABLE_DIR
from data import get_datasets, set_seed
from features import FeaturePipeline, to_grayscale_rgb

SVM_DIR = OUTPUT_DIR / "svm"
MODEL_DIR = ROOT / "models"

FEATURE_SETS = ["raw", "hog", "hog_color"]
LABELS = {"raw": "Raw pixels", "hog": "HOG", "hog_color": "HOG + color"}
COLORS = {"raw": "#2a78d6", "hog": "#eb6834", "hog_color": "#1baf7a"}  # validated palette

TUNE_SUBSET = 10_000
C_GRID = [1, 3, 10, 30]
GAMMA_MULTS = [0.25, 0.5, 1, 2, 4]   # multiples of sklearn's gamma="scale"; x4 confirms x2 is not an edge optimum
TOP_K = 3
LINEAR_C_GRID = [0.001, 0.01, 0.1, 1]
N_JOBS = 8


def gamma_scale(x):
    """sklearn's ``gamma="scale"`` value, 1 / (n_features * Var(X)).

    Computed once on the full training features so a gamma multiple means the
    same thing on the 10k subset and on all 45k images.

    Args:
        x: Training feature matrix.

    Returns:
        Float gamma.
    """
    return float(1.0 / (x.shape[1] * x.var(dtype=np.float64)))


def svm_predict(model, x, n_jobs=1):
    """Predicted classes as the argmax of the one-vs-rest decision scores.

    This is the prediction rule behind every reported SVM metric. It equals
    ``SVC(break_ties=True).predict``; sklearn's default ``predict`` instead uses
    one-vs-one votes and resolves tied votes by class order, which changes about
    2% of predictions. (The tuning grid in this file ranks settings with the
    default ``predict``; reported accuracies all use this rule.)

    Args:
        model: Fitted ``SVC`` or ``LinearSVC``.
        x: Feature matrix.
        n_jobs: Split ``x`` into chunks scored in parallel processes.

    Returns:
        Array of predicted labels.
    """
    if n_jobs == 1 or len(x) < 2_000:
        scores = model.decision_function(x)
    else:
        chunks = np.array_split(x, n_jobs * 2)
        scores = np.vstack(Parallel(n_jobs=n_jobs)(delayed(model.decision_function)(c) for c in chunks))
    return model.classes_[scores.argmax(axis=1)]


def _fit_score(x_fit, y_fit, x_val, y_val, C, gamma):
    t0 = time.perf_counter()
    model = SVC(C=C, gamma=gamma, kernel="rbf").fit(x_fit, y_fit)
    fit_s = time.perf_counter() - t0
    return model, fit_s, accuracy_score(y_val, model.predict(x_val))


def tune_rbf(x_train, y_train, x_val, y_val, g_scale):
    """Coarse C x gamma grid on a stratified 10k subset (run in parallel).

    Args:
        x_train: Training features (45k).
        y_train: Training labels.
        x_val: Validation features.
        y_val: Validation labels.
        g_scale: Base gamma from ``gamma_scale``.

    Returns:
        DataFrame with one row per grid point: ``C``, ``gamma_mult``, ``gamma``,
        ``val_acc``, ``fit_s`` (fit times overlap, since fits run in parallel).
    """
    sub, _ = train_test_split(np.arange(len(y_train)), train_size=TUNE_SUBSET,
                              stratify=y_train, random_state=SEED)
    grid = [(C, m) for C in C_GRID for m in GAMMA_MULTS]
    out = Parallel(n_jobs=N_JOBS)(
        delayed(_fit_score)(x_train[sub], y_train[sub], x_val, y_val, C, m * g_scale)
        for C, m in grid
    )
    return pd.DataFrame([
        {"C": C, "gamma_mult": m, "gamma": m * g_scale, "val_acc": acc, "fit_s": fit_s}
        for (C, m), (_, fit_s, acc) in zip(grid, out)
    ])


def evaluate(model, x_val, y_val):
    """Validation metrics, predictions and timing for a fitted classifier.

    Args:
        model: Fitted SVC or LinearSVC.
        x_val: Validation features.
        y_val: Validation labels.

    Returns:
        Tuple ``(metrics_dict, predictions, decision_scores)``.
    """
    t0 = time.perf_counter()
    scores = model.decision_function(x_val)
    pred = model.classes_[scores.argmax(axis=1)]
    predict_s = time.perf_counter() - t0
    metrics = {
        "val_acc": float(accuracy_score(y_val, pred)),
        "val_macro_f1": float(f1_score(y_val, pred, average="macro")),
        "predict_s_5k": round(predict_s, 2),
    }
    return metrics, pred, scores


def fit_linear(x_train, y_train, x_val, y_val):
    """Linear SVM reference on the same features, C chosen on validation.

    Args:
        x_train: Training features.
        y_train: Training labels.
        x_val: Validation features.
        y_val: Validation labels.

    Returns:
        Dict with the chosen C, fit time and validation metrics.
    """
    best = None
    for C in LINEAR_C_GRID:
        t0 = time.perf_counter()
        model = LinearSVC(C=C, dual=False, max_iter=5_000, random_state=SEED).fit(x_train, y_train)
        fit_s = time.perf_counter() - t0
        metrics, _, _ = evaluate(model, x_val, y_val)
        if best is None or metrics["val_acc"] > best["val_acc"]:
            best = {"C": C, "fit_s": round(fit_s, 1), **metrics}
    return best


def run_feature_set(name, data, x_val_gray):
    """Tune, retrain and evaluate the RBF and linear SVMs for one feature set.

    Args:
        name: Key of ``FEATURE_SETS``.
        data: Output of ``data.get_datasets``.
        x_val_gray: Grayscale copies of the validation images.

    Returns:
        Dict with the grid, the top-K retrain results, the chosen model's
        metrics, the linear reference, and the validation predictions.
    """
    (x_tr_img, y_tr), (x_va_img, y_va) = data["train"], data["val"]
    pipe = FeaturePipeline(name)
    x_tr = pipe.fit_transform(x_tr_img, cache_name="train")
    x_va = pipe.transform(x_va_img, cache_name="val")
    x_va_gray = pipe.transform(x_val_gray, cache_name="val_gray")
    g_scale = gamma_scale(x_tr)
    print(f"[{name}] {x_tr.shape[1]} dims, PCA variance kept {pipe.explained_variance()}", flush=True)

    grid = tune_rbf(x_tr, y_tr, x_va, y_va, g_scale)
    grid.insert(0, "feature_set", name)
    print(grid.sort_values("val_acc", ascending=False).head(TOP_K).to_string(index=False), flush=True)

    retrained, best = [], None
    for row in grid.nlargest(TOP_K, "val_acc").itertuples():
        model, fit_s, _ = _fit_score(x_tr, y_tr, x_va, y_va, row.C, row.gamma)
        metrics, pred, scores = evaluate(model, x_va, y_va)
        result = {"C": row.C, "gamma_mult": row.gamma_mult, "gamma": row.gamma,
                  "fit_s": round(fit_s, 1), "n_support_vectors": int(model.n_support_.sum()),
                  **metrics}
        retrained.append(result)
        print(f"[{name}] 45k  C={row.C:<3} gamma x{row.gamma_mult:<4} "
              f"val_acc={metrics['val_acc']:.4f} fit={fit_s:.0f}s", flush=True)
        if best is None or result["val_acc"] > best[0]["val_acc"]:
            best = (result, model, pred, scores)

    chosen, model, pred, scores = best
    _, gray_pred, _ = evaluate(model, x_va_gray, y_va)
    chosen["val_acc_grayscale"] = float(accuracy_score(y_va, gray_pred))
    linear = fit_linear(x_tr, y_tr, x_va, y_va)
    print(f"[{name}] chosen RBF val_acc={chosen['val_acc']:.4f}  grayscale={chosen['val_acc_grayscale']:.4f}"
          f"  linear val_acc={linear['val_acc']:.4f}", flush=True)

    MODEL_DIR.mkdir(exist_ok=True)
    joblib.dump({"pipeline": pipe, "model": model}, MODEL_DIR / f"svm_{name}.joblib")
    np.savez_compressed(SVM_DIR / f"val_predictions_{name}.npz", y_true=y_va, y_pred=pred,
                        decision_scores=scores.astype(np.float32), y_pred_grayscale=gray_pred)
    return {"feature_set": name, "n_dims": int(x_tr.shape[1]),
            "pca_variance_kept": pipe.explained_variance(), "gamma_scale": g_scale,
            "grid": grid, "retrained": retrained, "chosen": chosen, "linear": linear,
            "pred": pred, "gray_pred": gray_pred}


def per_class_accuracy(y_true, y_pred):
    """Accuracy within each true class.

    Args:
        y_true: True labels.
        y_pred: Predicted labels.

    Returns:
        Array of length 10.
    """
    return np.array([(y_pred[y_true == k] == k).mean() for k in range(NUM_CLASSES)])


def plot_grids(grid, path):
    """Heatmaps of 10k-subset validation accuracy over C x gamma, one per feature set."""
    fig, axes = plt.subplots(1, len(FEATURE_SETS), figsize=(15, 3.8), sharey=True)
    vmin, vmax = grid["val_acc"].min(), grid["val_acc"].max()
    for ax, name in zip(axes, FEATURE_SETS):
        table = grid[grid.feature_set == name].pivot(index="C", columns="gamma_mult", values="val_acc")
        im = ax.imshow(table.values, cmap="Blues", vmin=vmin, vmax=vmax, aspect="auto")
        for i in range(table.shape[0]):
            for j in range(table.shape[1]):
                v = table.values[i, j]
                ax.text(j, i, f"{v:.1%}", ha="center", va="center", fontsize=8,
                        color="white" if v > vmin + 0.6 * (vmax - vmin) else "#0b0b0b")
        ax.set_xticks(range(table.shape[1]), [f"x{m:g}" for m in table.columns])
        ax.set_yticks(range(table.shape[0]), table.index)
        ax.set_xlabel("gamma (multiple of 1 / (d * Var X))")
        ax.set_title(LABELS[name], fontsize=10)
    axes[0].set_ylabel("C")
    fig.colorbar(im, ax=axes, shrink=0.85, label="Validation accuracy")
    fig.suptitle(f"RBF SVM grid search (trained on a stratified {TUNE_SUBSET:,} subset, "
                 "scored on the 5,000 validation images)", fontsize=11)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_confusions(results, y_val, path):
    """Row-normalized validation confusion matrices of the chosen RBF models."""
    fig, axes = plt.subplots(1, len(results), figsize=(16, 5.2))
    for ax, r in zip(axes, results):
        cm = confusion_matrix(y_val, r["pred"], normalize="true")
        ax.imshow(cm, cmap="Blues", vmin=0, vmax=1)
        for i in range(NUM_CLASSES):
            for j in range(NUM_CLASSES):
                if cm[i, j] >= 0.05:
                    ax.text(j, i, f"{cm[i, j] * 100:.0f}", ha="center", va="center", fontsize=7,
                            color="white" if cm[i, j] > 0.5 else "#0b0b0b")
        ax.set_xticks(range(NUM_CLASSES), CLASS_NAMES, rotation=60, ha="right", fontsize=8)
        ax.set_yticks(range(NUM_CLASSES), CLASS_NAMES, fontsize=8)
        ax.set_xlabel("Predicted class")
        ax.set_title(f"{LABELS[r['feature_set']]} (val acc {r['chosen']['val_acc']:.1%})", fontsize=10)
    axes[0].set_ylabel("True class")
    fig.suptitle("RBF SVM validation confusion matrices (% of each true class; cells under 5% blank)",
                 fontsize=11)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_grouped_bars(values, ylabel, title, path, zero_line=False):
    """Grouped bars: one group per class, one bar per feature set.

    Args:
        values: Dict mapping feature set name to a length-10 array.
        ylabel: Y-axis label.
        title: Figure title.
        path: PNG output path.
        zero_line: Draw a reference line at 0 (for signed values).
    """
    x = np.arange(NUM_CLASSES)
    width = 0.26
    fig, ax = plt.subplots(figsize=(11, 4.3))
    for i, name in enumerate(FEATURE_SETS):
        ax.bar(x + (i - 1) * width, values[name] * 100, width * 0.92, label=LABELS[name],
               color=COLORS[name])
    if zero_line:
        ax.axhline(0, color="#52514e", linewidth=0.8)
    ax.set_xticks(x, CLASS_NAMES, rotation=30, ha="right")
    ax.set_ylabel(ylabel)
    ax.set_title(title, fontsize=11)
    ax.legend(frameon=False, ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.2))
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", color="#e6e5e0", linewidth=0.6)
    ax.set_axisbelow(True)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main():
    """Run the full SVM baseline and write tables, figures and JSON results."""
    set_seed(SEED)
    for d in (SVM_DIR, FIG_DIR, TABLE_DIR):
        d.mkdir(parents=True, exist_ok=True)
    data = get_datasets()
    y_val = data["val"][1]
    x_val_gray = to_grayscale_rgb(data["val"][0])

    results = []
    for name in FEATURE_SETS:
        t0 = time.perf_counter()
        results.append(run_feature_set(name, data, x_val_gray))
        print(f"[{name}] done in {time.perf_counter() - t0:.0f}s\n", flush=True)

    grid = pd.concat([r["grid"] for r in results], ignore_index=True)
    grid.round(5).to_csv(TABLE_DIR / "svm_grid_search.csv", index=False)

    summary = pd.DataFrame([{
        "feature_set": LABELS[r["feature_set"]],
        "dims": r["n_dims"],
        "rbf_C": r["chosen"]["C"],
        "rbf_gamma_mult": r["chosen"]["gamma_mult"],
        "rbf_val_acc": r["chosen"]["val_acc"],
        "rbf_val_macro_f1": r["chosen"]["val_macro_f1"],
        "rbf_val_acc_grayscale": r["chosen"]["val_acc_grayscale"],
        "rbf_fit_s": r["chosen"]["fit_s"],
        "rbf_predict_s_5k": r["chosen"]["predict_s_5k"],
        "rbf_support_vectors": r["chosen"]["n_support_vectors"],
        "linear_C": r["linear"]["C"],
        "linear_val_acc": r["linear"]["val_acc"],
        "linear_fit_s": r["linear"]["fit_s"],
    } for r in results])
    summary.round(4).to_csv(TABLE_DIR / "svm_summary.csv", index=False)
    (TABLE_DIR / "svm_summary.md").write_text(summary.round(4).to_markdown(index=False) + "\n")

    acc = {r["feature_set"]: per_class_accuracy(y_val, r["pred"]) for r in results}
    gray = {r["feature_set"]: per_class_accuracy(y_val, r["gray_pred"]) for r in results}
    per_class = pd.DataFrame({"class": CLASS_NAMES})
    for name in FEATURE_SETS:
        per_class[f"{name}_acc"] = acc[name].round(4)
        per_class[f"{name}_acc_gray"] = gray[name].round(4)
    per_class.to_csv(TABLE_DIR / "svm_per_class_accuracy.csv", index=False)

    plot_grids(grid, FIG_DIR / "svm_grid_search.png")
    plot_confusions(results, y_val, FIG_DIR / "svm_confusion_matrices.png")
    plot_grouped_bars(acc, "Validation accuracy (%)",
                      "RBF SVM per-class validation accuracy by feature set",
                      FIG_DIR / "svm_per_class_accuracy.png")
    plot_grouped_bars({n: acc[n] - gray[n] for n in FEATURE_SETS},
                      "Accuracy lost on grayscale images (pp)",
                      "Color-shortcut check: accuracy drop when validation images lose their color",
                      FIG_DIR / "svm_grayscale_drop.png", zero_line=True)

    (SVM_DIR / "results.json").write_text(json.dumps({
        "protocol": {"tune_subset": TUNE_SUBSET, "C_grid": C_GRID, "gamma_mults": GAMMA_MULTS,
                     "top_k_retrained_on_45k": TOP_K, "linear_C_grid": LINEAR_C_GRID,
                     "seed": SEED, "test_set_used": False},
        "feature_sets": [{k: v for k, v in r.items() if k not in ("grid", "pred", "gray_pred")}
                         for r in results],
    }, indent=2) + "\n")
    print(summary.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
