"""Analyze the trained CNNs and compare them with the SVM baseline (validation set only).

Run with ``python src/cnn_analysis.py`` after ``src/cnn_experiments.py`` and
``src/svm_baseline.py``. Takes a few minutes.

Experiments covered here (A, B, C summarize finished training runs):
    A  main CNN over 3 seeds: accuracy, learning curves, per-class, confusion matrix
    B  no-augmentation run: clean train vs validation accuracy (overfitting)
    C  data efficiency: CNN vs HOG+color SVM on 1k / 5k / 15k / 45k images
    D  linear probes on the pooled output of every ResNet stage
    E  grayscale check, compared with the raw-pixel and HOG+color SVMs
    F  t-SNE maps of CNN features and HOG+color features
"""

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.manifold import TSNE
from sklearn.metrics import confusion_matrix
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC, LinearSVC

from cnn_experiments import MAIN_SEEDS, SUBSET_SIZES
from cnn_model import NarrowResNet
from config import CLASS_NAMES, FIG_DIR, NUM_CLASSES, SEED, TABLE_DIR
from data import get_datasets, set_seed, stratified_subset
from features import FeaturePipeline, to_grayscale_rgb
from svm_baseline import gamma_scale, per_class_accuracy, svm_predict
from train_cnn import CNN_DIR, MODEL_DIR, RUN_DIR, get_device, predict_logits, to_tensor

# Fixed categorical order, validated with the dataviz palette checker.
COLORS = {"raw": "#2a78d6", "hog": "#eb6834", "hog_color": "#1baf7a", "cnn": "#eda100"}
INK, MUTED, GRID = "#0b0b0b", "#52514e", "#e6e5e0"
SVM_SUBSET_FILE = CNN_DIR / "svm_hog_color_subsets.json"
# Stage 2 linear grid plus 1e-4: CNN features are separable enough that the
# strongest regularization in the stage 2 grid was the edge of the grid.
PROBE_C_GRID = [0.0001, 0.001, 0.01, 0.1, 1]


def load_run(name):
    """Read a run record written by ``train_cnn.train_run``."""
    return json.loads((RUN_DIR / f"{name}.json").read_text())


def load_model(name, device):
    """Load final-epoch weights of a run into a NarrowResNet in eval mode."""
    model = NarrowResNet().to(device)
    model.load_state_dict(torch.load(MODEL_DIR / f"cnn_{name}.pt", map_location=device))
    return model.eval()


@torch.no_grad()
def stage_features(model, x, batch=1000):
    """Pooled features of every stage for a tensor of normalized images.

    Returns:
        List of four NumPy arrays, one per stage.
    """
    out = [[] for _ in range(4)]
    for i in range(0, len(x), batch):
        for k, f in enumerate(model.stage_features(x[i:i + batch])):
            out[k].append(f.float().cpu().numpy())
    return [np.concatenate(o) for o in out]


def linear_probe(f_train, y_train, f_val, y_val):
    """Linear SVM on standardized features; C chosen on validation (``PROBE_C_GRID``).

    Returns:
        Dict with the chosen C and validation accuracy.
    """
    sc = StandardScaler().fit(f_train)
    a, b = sc.transform(f_train), sc.transform(f_val)
    best = None
    for C in PROBE_C_GRID:
        m = LinearSVC(C=C, dual=False, max_iter=5_000, random_state=SEED).fit(a, y_train)
        acc = float((m.predict(b) == y_val).mean())
        if best is None or acc > best["val_acc"]:
            best = {"C": C, "val_acc": acc}
    return best


def svm_subset_curve(data, svm_row):
    """HOG+color RBF SVM trained on the same nested subsets as the CNN.

    The feature pipeline (scaling + PCA) is fitted on each subset alone, and the
    SVM uses the stage 2 settings (C and gamma multiple) without re-tuning.
    Results are cached in ``SVM_SUBSET_FILE``.

    Returns:
        Dict mapping subset size to validation accuracy.
    """
    if SVM_SUBSET_FILE.exists():
        return {int(k): v for k, v in json.loads(SVM_SUBSET_FILE.read_text()).items()}
    (x_tr, y_tr), (x_va, y_va) = data["train"], data["val"]
    out = {}
    for n in SUBSET_SIZES:
        idx = stratified_subset(y_tr, n, seed=SEED)
        pipe = FeaturePipeline("hog_color")
        f_tr = pipe.fit_transform(x_tr[idx])          # no cache: subset-only features
        f_va = pipe.transform(x_va)
        m = SVC(C=svm_row["rbf_C"], gamma=svm_row["rbf_gamma_mult"] * gamma_scale(f_tr)).fit(f_tr, y_tr[idx])
        out[n] = float((svm_predict(m, f_va) == y_va).mean())
        print(f"SVM HOG+color on {n:,} images: val_acc {out[n]:.4f}", flush=True)
    SVM_SUBSET_FILE.parent.mkdir(parents=True, exist_ok=True)
    SVM_SUBSET_FILE.write_text(json.dumps(out, indent=2) + "\n")
    return out


def style(ax):
    """Recessive axes: no top/right spines, light horizontal grid."""
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)


def plot_learning_curves(runs, path):
    """Train/validation accuracy and validation loss per epoch: main seeds vs no augmentation."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.2))
    for name, rec in runs.items():
        h = pd.DataFrame(rec["history"])
        is_main = name.startswith("main")
        color = COLORS["cnn"] if is_main else COLORS["raw"]
        label_main = name == f"main_seed{SEED}"
        lab = ("with augmentation" if label_main else None) if is_main else "no augmentation"
        ax1.plot(h.epoch, h.val_acc * 100, color=color, lw=2, label=f"val, {lab}" if lab else None)
        ax1.plot(h.epoch, h.train_acc * 100, color=color, lw=1.2, ls="--",
                 label=f"train (on training batches), {lab}" if lab else None)
        ax2.plot(h.epoch, h.val_loss, color=color, lw=2, label=lab)
    ax1.set(xlabel="Epoch", ylabel="Accuracy (%)", ylim=(40, 101),
            title="Accuracy per epoch (3 seeds with augmentation)")
    ax2.set(xlabel="Epoch", ylabel="Validation cross-entropy loss", title="Validation loss per epoch")
    for ax in (ax1, ax2):
        style(ax)
        ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_confusion(y_true, y_pred, title, path):
    """Row-normalized confusion matrix (cells under 5% left blank)."""
    cm = confusion_matrix(y_true, y_pred, normalize="true")
    fig, ax = plt.subplots(figsize=(6.2, 5.6))
    ax.imshow(cm, cmap="Blues", vmin=0, vmax=1)
    for i in range(NUM_CLASSES):
        for j in range(NUM_CLASSES):
            if cm[i, j] >= 0.05:
                ax.text(j, i, f"{cm[i, j] * 100:.0f}", ha="center", va="center", fontsize=7,
                        color="white" if cm[i, j] > 0.5 else INK)
    ax.set_xticks(range(NUM_CLASSES), CLASS_NAMES, rotation=60, ha="right", fontsize=8)
    ax.set_yticks(range(NUM_CLASSES), CLASS_NAMES, fontsize=8)
    ax.set(xlabel="Predicted class", ylabel="True class", title=title)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_grouped(series, ylabel, title, path, zero_line=False):
    """Grouped bars per class. ``series`` maps label -> (color, length-10 array in [0, 1])."""
    x = np.arange(NUM_CLASSES)
    width = 0.8 / len(series)
    fig, ax = plt.subplots(figsize=(11, 4.3))
    for i, (label, (color, values)) in enumerate(series.items()):
        ax.bar(x + (i - (len(series) - 1) / 2) * width, np.asarray(values) * 100, width * 0.92,
               label=label, color=color)
    if zero_line:
        ax.axhline(0, color=MUTED, linewidth=0.8)
    ax.set_xticks(x, CLASS_NAMES, rotation=30, ha="right")
    ax.set(ylabel=ylabel, title=title)
    ax.legend(frameon=False, ncol=len(series), loc="upper center", bbox_to_anchor=(0.5, -0.2))
    style(ax)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_probes(probe_accs, dims, refs, path):
    """Linear-probe accuracy by ResNet stage, with SVM reference lines."""
    fig, ax = plt.subplots(figsize=(8, 4.3))
    xs = np.arange(1, len(probe_accs) + 1)
    ax.plot(xs, np.array(probe_accs) * 100, marker="o", ms=8, lw=2, color=COLORS["cnn"],
            label="Linear SVM on pooled CNN stage features")
    for x, a in zip(xs, probe_accs):
        ax.annotate(f"{a:.1%}", (x, a * 100), textcoords="offset points", xytext=(0, 9),
                    ha="center", fontsize=9, color=INK)
    for label, (color, acc) in refs.items():
        ax.axhline(acc * 100, color=color, lw=1.5, ls="--")
        ax.text(len(xs) + 1.55, acc * 100 + 0.8, f"{label} {acc:.1%}", ha="right", va="bottom",
                fontsize=8, color=INK)
    ax.set_xticks(xs, [f"stage {i}\n({d} dims)" for i, d in zip(xs, dims)])
    ax.set_xlim(0.6, len(xs) + 1.6)
    lows = [a * 100 for a in probe_accs] + [acc * 100 for _, acc in refs.values()]
    ax.set_ylim(min(lows) - 5, max(a * 100 for a in probe_accs) + 8)
    ax.set(ylabel="Validation accuracy (%)",
           title="Linear probes: how linearly separable each representation is")
    style(ax)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_data_efficiency(sizes, cnn_acc, svm_acc, path):
    """Validation accuracy vs number of training images (log x), CNN and HOG+color SVM."""
    fig, ax = plt.subplots(figsize=(8, 4.5))
    for label, color, acc in [("CNN (narrow ResNet)", COLORS["cnn"], cnn_acc),
                              ("SVM on HOG + color", COLORS["hog_color"], svm_acc)]:
        ax.plot(sizes, np.array(acc) * 100, marker="o", ms=8, lw=2, color=color, label=label)
        for s, a in zip(sizes, acc):
            ax.annotate(f"{a:.1%}", (s, a * 100), textcoords="offset points", xytext=(0, 9),
                        ha="center", fontsize=8, color=INK)
    ax.set_xscale("log")
    ax.set_xticks(sizes, [f"{s:,}" for s in sizes])
    ax.minorticks_off()
    ax.set(xlabel="Training images (stratified, nested subsets; log scale)",
           ylabel="Validation accuracy (%)", title="Data efficiency: learned vs hand-designed features")
    ax.legend(frameon=False, loc="lower right")
    style(ax)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_tsne(embeddings, y, path):
    """Small multiples: one row per representation, one panel per highlighted class."""
    fig, axes = plt.subplots(len(embeddings), NUM_CLASSES, figsize=(20, 2.3 * len(embeddings) + 0.6))
    for r, (label, emb) in enumerate(embeddings.items()):
        for k in range(NUM_CLASSES):
            ax = axes[r, k]
            ax.scatter(emb[:, 0], emb[:, 1], s=1, color="#d6d5cf", linewidths=0, rasterized=True)
            m = y == k
            ax.scatter(emb[m, 0], emb[m, 1], s=2, color=COLORS["raw"], linewidths=0, rasterized=True)
            ax.set_xticks([])
            ax.set_yticks([])
            for s in ax.spines.values():
                s.set_color(GRID)
            if r == 0:
                ax.set_title(CLASS_NAMES[k], fontsize=10)
        axes[r, 0].set_ylabel(label, fontsize=10)
    fig.suptitle("t-SNE of the 5,000 validation images: each panel highlights one class (blue) "
                 "against all others (gray)", fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main():
    """Compute every CNN analysis table and figure."""
    set_seed(SEED)
    device = get_device()
    data = get_datasets()
    (x_tr, y_tr), (x_va, y_va) = data["train"], data["val"]
    svm = pd.read_csv(TABLE_DIR / "svm_summary.csv").set_index("feature_set")
    svm_pc = pd.read_csv(TABLE_DIR / "svm_per_class_accuracy.csv")
    xt, xv = to_tensor(x_tr, device), to_tensor(x_va, device)
    xv_gray = to_tensor(to_grayscale_rgb(x_va), device)
    results = {}

    # A + B: summary of training runs, with clean (non-augmented) train accuracy.
    main_names = [f"main_seed{s}" for s in MAIN_SEEDS]
    noaug = f"noaug_seed{SEED}"
    runs = {n: load_run(n) for n in main_names + [noaug]}
    rows, preds, gray_preds = [], {}, {}
    for name, rec in runs.items():
        model = load_model(name, device)
        train_acc = float((predict_logits(model, xt).argmax(1) == y_tr).mean())
        preds[name] = predict_logits(model, xv).argmax(1)
        gray_preds[name] = predict_logits(model, xv_gray).argmax(1)
        rows.append({"run": name, "augment": rec["config"]["augment"], "seed": rec["config"]["seed"],
                     "val_acc": rec["final"]["val_acc"], "train_acc_clean": train_acc,
                     "gap_pp": (train_acc - rec["final"]["val_acc"]) * 100,
                     "val_acc_grayscale": float((gray_preds[name] == y_va).mean()),
                     "val_loss": rec["final"]["val_loss"],
                     "train_minutes": rec["final"]["wall_time_s"] / 60})
        assert abs(float((preds[name] == y_va).mean()) - rec["final"]["val_acc"]) < 1e-9
    summary = pd.DataFrame(rows)
    summary.round(4).to_csv(TABLE_DIR / "cnn_runs.csv", index=False)
    (TABLE_DIR / "cnn_runs.md").write_text(summary.round(4).to_markdown(index=False) + "\n")
    main_rows = summary[summary.run.isin(main_names)]
    results["main"] = {
        "val_acc_mean": float(main_rows.val_acc.mean()), "val_acc_std": float(main_rows.val_acc.std(ddof=1)),
        "val_acc_grayscale_mean": float(main_rows.val_acc_grayscale.mean()),
        "train_acc_clean_mean": float(main_rows.train_acc_clean.mean()),
        "lr": runs[main_names[0]]["config"]["lr"], "wd": runs[main_names[0]]["config"]["wd"],
        "params": runs[main_names[0]]["config"]["params"],
    }
    results["noaug"] = summary[summary.run == noaug].iloc[0].drop(["run"]).to_dict()
    print(summary.round(4).to_string(index=False), flush=True)
    plot_learning_curves(runs, FIG_DIR / "cnn_learning_curves.png")

    # A: per-class accuracy and confusion matrix.
    cnn_pc = np.mean([per_class_accuracy(y_va, preds[n]) for n in main_names], axis=0)
    cnn_pc_gray = np.mean([per_class_accuracy(y_va, gray_preds[n]) for n in main_names], axis=0)
    pc = pd.DataFrame({"class": CLASS_NAMES, "cnn_acc": cnn_pc.round(4),
                       "cnn_acc_gray": cnn_pc_gray.round(4),
                       "svm_hog_color_acc": svm_pc.hog_color_acc, "svm_raw_acc": svm_pc.raw_acc})
    pc.to_csv(TABLE_DIR / "cnn_per_class_accuracy.csv", index=False)
    plot_grouped({"Raw-pixel SVM": (COLORS["raw"], svm_pc.raw_acc),
                  "HOG + color SVM": (COLORS["hog_color"], svm_pc.hog_color_acc),
                  "CNN (mean of 3 seeds)": (COLORS["cnn"], cnn_pc)},
                 "Validation accuracy (%)", "Per-class validation accuracy: SVM baselines vs CNN",
                 FIG_DIR / "cnn_vs_svm_per_class.png")
    seed_acc = runs[f"main_seed{SEED}"]["final"]["val_acc"]
    plot_confusion(y_va, preds[f"main_seed{SEED}"],
                   f"CNN validation confusion matrix (seed {SEED}, val acc {seed_acc:.1%})",
                   FIG_DIR / "cnn_confusion_matrix.png")

    # E: grayscale check against the SVMs.
    plot_grouped({"Raw-pixel SVM": (COLORS["raw"], svm_pc.raw_acc - svm_pc.raw_acc_gray),
                  "HOG + color SVM": (COLORS["hog_color"], svm_pc.hog_color_acc - svm_pc.hog_color_acc_gray),
                  "CNN (mean of 3 seeds)": (COLORS["cnn"], cnn_pc - cnn_pc_gray)},
                 "Accuracy lost on grayscale images (pp)",
                 "Color reliance: accuracy drop when validation images lose their color",
                 FIG_DIR / "cnn_grayscale_drop.png", zero_line=True)
    counts = {n: np.bincount(gray_preds[n], minlength=NUM_CLASSES).tolist() for n in main_names}
    results["grayscale_predicted_class_counts"] = {"classes": CLASS_NAMES, **counts}

    # D: linear probes on every stage of the seed-561 model.
    model = load_model(f"main_seed{SEED}", device)
    f_tr, f_va = stage_features(model, xt), stage_features(model, xv)
    probes = []
    for k in range(4):
        p = linear_probe(f_tr[k], y_tr, f_va[k], y_va)
        probes.append({"stage": k + 1, "dims": int(f_tr[k].shape[1]), **p})
        print(f"probe stage {k + 1}: {p}", flush=True)
    pd.DataFrame(probes).to_csv(TABLE_DIR / "cnn_linear_probes.csv", index=False)
    results["linear_probes"] = probes
    plot_probes([p["val_acc"] for p in probes], [p["dims"] for p in probes],
                {"linear SVM, HOG + color": (COLORS["hog_color"], svm.loc["HOG + color", "linear_val_acc"]),
                 "linear SVM, raw pixels": (COLORS["raw"], svm.loc["Raw pixels", "linear_val_acc"])},
                FIG_DIR / "cnn_linear_probes.png")

    # C: data efficiency.
    svm_sub = svm_subset_curve(data, svm.loc["HOG + color"])
    sizes = SUBSET_SIZES + [45_000]
    cnn_curve = [load_run(f"subset{n}_seed{SEED}")["final"]["val_acc"] for n in SUBSET_SIZES] + [seed_acc]
    svm_curve = [svm_sub[n] for n in SUBSET_SIZES] + [float(svm.loc["HOG + color", "rbf_val_acc"])]
    eff = pd.DataFrame({"train_images": sizes, "cnn_val_acc": cnn_curve, "svm_hog_color_val_acc": svm_curve})
    eff.round(4).to_csv(TABLE_DIR / "data_efficiency.csv", index=False)
    results["data_efficiency"] = eff.to_dict(orient="list")
    plot_data_efficiency(sizes, cnn_curve, svm_curve, FIG_DIR / "data_efficiency.png")
    print(eff.round(4).to_string(index=False), flush=True)

    # F: t-SNE of CNN penultimate features vs HOG+color features.
    pipe = FeaturePipeline("hog_color")
    pipe.fit_transform(x_tr, cache_name="train")
    hog_color_va = pipe.transform(x_va, cache_name="val")
    emb = {}
    for label, feats in [("HOG + color\n(328 dims)", hog_color_va),
                         ("CNN stage 4\n(256 dims)", f_va[3])]:
        z = StandardScaler().fit_transform(feats)
        emb[label] = TSNE(n_components=2, perplexity=30, init="pca", random_state=SEED).fit_transform(z)
    plot_tsne(emb, y_va, FIG_DIR / "tsne_features.png")

    (CNN_DIR / "analysis.json").write_text(json.dumps(results, indent=2, default=float) + "\n")
    print(json.dumps(results["main"], indent=2))


if __name__ == "__main__":
    main()
