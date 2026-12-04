"""Stage 4, part 1: where the models break (validation set only).

Run with ``python src/limitations.py`` (about 15 minutes) after stages 2 and 3.

1. Robustness: 7 corruptions x 3 severities, every model sees the same images.
2. Calibration (CNN): ECE, reliability diagrams, temperature scaling fitted on
   validation (applied to the test set in ``final_eval.py``), and confidence on
   corrupted images.
3. Failure cases: Grad-CAM, the most confident mistakes, and images the SVM gets
   right but the CNN gets wrong.
"""

import json

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from scipy.optimize import minimize_scalar
from scipy.special import log_softmax, softmax

from cnn_experiments import MAIN_SEEDS
from cnn_model import NarrowResNet
from config import CLASS_NAMES, FIG_DIR, OUTPUT_DIR, ROOT, SEED, TABLE_DIR
from corruptions import CORRUPTIONS, LABELS, LEVELS, all_conditions, corrupt
from data import get_datasets, set_seed
from svm_baseline import svm_predict
from train_cnn import get_device, predict_logits, to_tensor

LIM_DIR = OUTPUT_DIR / "limitations"
MODEL_DIR = ROOT / "models"
N_BINS = 15
N_JOBS = 8

SVMS = {"svm_raw": "Raw-pixel SVM", "svm_hog": "HOG SVM", "svm_hog_color": "HOG + color SVM"}
CNNS = {f"cnn_main_seed{s}": f"CNN seed {s}" for s in MAIN_SEEDS}
CNNS["cnn_noaug_seed561"] = "CNN, no augmentation"
CALIB_CNNS = {"cnn_main_seed561": "CNN (seed 561)", "cnn_noaug_seed561": "CNN, no augmentation",
              "cnn_subset1000_seed561": "CNN, 1,000 training images"}

# Plot series: SVMs, CNN mean over seeds, CNN without augmentation.
SERIES = {
    "svm_raw": ("Raw-pixel SVM", "#2a78d6", "o", "-"),
    "svm_hog": ("HOG SVM", "#eb6834", "s", "-"),
    "svm_hog_color": ("HOG + color SVM", "#1baf7a", "^", "-"),
    "cnn_main": ("CNN (mean of 3 seeds)", "#eda100", "D", "-"),
    "cnn_noaug_seed561": ("CNN, no augmentation", "#e87ba4", "v", "--"),
}
INK, MUTED, GRID = "#0b0b0b", "#52514e", "#e6e5e0"


# ---------------------------------------------------------------- models ---

def load_svm(name):
    """Load a saved ``{"pipeline", "model"}`` SVM bundle (``models/<name>.joblib``)."""
    return joblib.load(MODEL_DIR / f"{name}.joblib")


def load_cnn(name, device):
    """Load final-epoch CNN weights (``models/<name>.pt``) in eval mode."""
    model = NarrowResNet().to(device)
    model.load_state_dict(torch.load(MODEL_DIR / f"{name}.pt", map_location=device))
    return model.eval()


def svm_labels(bundle, x):
    """SVM predictions for ``uint8`` images (features computed fresh, never cached)."""
    return svm_predict(bundle["model"], bundle["pipeline"].transform(x), n_jobs=N_JOBS)


def cnn_logits(model, x, device):
    """CNN logits for ``uint8`` images."""
    return predict_logits(model, to_tensor(x, device))


# ----------------------------------------------------------- calibration ---

def ece(probs, y, n_bins=N_BINS):
    """Expected calibration error with equal-width confidence bins.

    Args:
        probs: Softmax probabilities, shape ``(N, 10)``.
        y: True labels.
        n_bins: Number of bins over [0, 1].

    Returns:
        ECE as a fraction (0 = perfectly calibrated).
    """
    conf, pred = probs.max(1), probs.argmax(1)
    correct = pred == y
    edges = np.linspace(0, 1, n_bins + 1)
    total = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            total += m.mean() * abs(correct[m].mean() - conf[m].mean())
    return float(total)


def reliability_bins(probs, y, n_bins=N_BINS):
    """Per-bin mean confidence, accuracy and count, for reliability diagrams."""
    conf, correct = probs.max(1), probs.argmax(1) == y
    edges = np.linspace(0, 1, n_bins + 1)
    rows = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi)
        rows.append({"lo": lo, "hi": hi, "count": int(m.sum()),
                     "confidence": float(conf[m].mean()) if m.any() else np.nan,
                     "accuracy": float(correct[m].mean()) if m.any() else np.nan})
    return pd.DataFrame(rows)


def fit_temperature(logits, y):
    """Temperature T > 0 minimizing the validation negative log-likelihood of ``softmax(logits / T)``."""
    def nll(log_t):
        return -log_softmax(logits / np.exp(log_t), axis=1)[np.arange(len(y)), y].mean()
    res = minimize_scalar(nll, bounds=(np.log(0.05), np.log(20)), method="bounded")
    return float(np.exp(res.x))


def calib_stats(logits, y, temperature=1.0):
    """Accuracy, mean confidence, ECE and NLL for logits at a given temperature."""
    probs = softmax(logits / temperature, axis=1)
    nll = -log_softmax(logits / temperature, axis=1)[np.arange(len(y)), y].mean()
    return {"acc": float((probs.argmax(1) == y).mean()), "mean_conf": float(probs.max(1).mean()),
            "ece": ece(probs, y), "nll": float(nll)}


# -------------------------------------------------------------- grad-cam ---

def grad_cam(model, x_norm, classes, stage=2):
    """Grad-CAM heatmaps from the output of ResNet stage ``stage`` (0-based; 2 = 8x8 maps).

    Args:
        model: CNN in eval mode.
        x_norm: Normalized images on the model's device, ``(B, 3, 32, 32)``.
        classes: Class index to explain for each image.
        stage: Which stage's activations to use.

    Returns:
        ``(B, 32, 32)`` NumPy array of heatmaps scaled to [0, 1] per image.
    """
    store = {}

    def hook(_module, _inputs, output):
        output.retain_grad()
        store["act"] = output

    handle = model.stages[stage].register_forward_hook(hook)
    model.zero_grad(set_to_none=True)
    logits = model(x_norm)
    logits.gather(1, torch.as_tensor(classes, device=x_norm.device)[:, None]).sum().backward()
    handle.remove()
    act, grad = store["act"], store["act"].grad
    cam = F.relu((grad.mean(dim=(2, 3), keepdim=True) * act).sum(1, keepdim=True))
    cam = F.interpolate(cam, size=x_norm.shape[-2:], mode="bilinear", align_corners=False)[:, 0]
    cam = cam - cam.amin(dim=(1, 2), keepdim=True)
    cam = cam / cam.amax(dim=(1, 2), keepdim=True).clamp_min(1e-8)
    return cam.detach().float().cpu().numpy()


# ----------------------------------------------------------------- plots ---

def style(ax):
    """Recessive axes."""
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)


def plot_robustness(table, value, ylabel, title, path):
    """Small multiples, one panel per corruption: ``value`` vs severity for every series."""
    names = list(CORRUPTIONS)
    fig, axes = plt.subplots(2, 4, figsize=(16, 7.2), sharey=True)
    for ax, name in zip(axes.flat, names):
        for key, (label, color, marker, ls) in SERIES.items():
            rows = table[(table.series == key) & (table.corruption.isin([name, "clean"]))]
            rows = rows.sort_values("level")
            ax.plot(rows.level, rows[value] * 100, color=color, marker=marker, ms=6, lw=2, ls=ls,
                    label=label)
        sev = CORRUPTIONS[name][0]
        ax.set_xticks([0, 1, 2, 3], ["clean"] + [f"{s:g}" for s in sev])
        ax.set_title(LABELS[name], fontsize=10)
        ax.set_xlabel(CORRUPTIONS[name][1], fontsize=8, color=MUTED)
        style(ax)
    for ax in axes[:, 0]:
        ax.set_ylabel(ylabel)
    legend_ax = axes.flat[-1]
    legend_ax.axis("off")
    handles, labels = axes.flat[0].get_legend_handles_labels()
    legend_ax.legend(handles, labels, loc="center", frameon=False, fontsize=10)
    fig.suptitle(title, fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_corruption_examples(img, path):
    """One validation image under every corruption and severity."""
    names = list(CORRUPTIONS)
    fig, axes = plt.subplots(len(names), 4, figsize=(5.2, 1.35 * len(names)))
    for r, name in enumerate(names):
        for c, level in enumerate([0] + LEVELS):
            ax = axes[r, c]
            ax.imshow(corrupt(img[None], name, level)[0], interpolation="nearest")
            ax.set_xticks([])
            ax.set_yticks([])
            if r == 0:
                ax.set_title("clean" if level == 0 else f"level {level}", fontsize=9)
        axes[r, 0].set_ylabel(LABELS[name], rotation=0, ha="right", va="center", fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_reliability(bins_by_model, stats_by_model, path, split="validation"):
    """Reliability diagrams: accuracy vs confidence per bin, one panel per model."""
    fig, axes = plt.subplots(1, len(bins_by_model), figsize=(5 * len(bins_by_model), 4.6))
    for ax, (label, bins) in zip(axes, bins_by_model.items()):
        st = stats_by_model[label]
        width = 1 / N_BINS
        b = bins[bins["count"] > 0]
        ax.bar(b.lo + width / 2, b.accuracy, width * 0.9, color="#2a78d6", label="accuracy in bin")
        ax.plot([0, 1], [0, 1], color=MUTED, ls="--", lw=1, label="perfect calibration")
        ax.set(xlim=(0, 1), ylim=(0, 1), xlabel="Confidence (max softmax probability)",
               title=f"{label}\nacc {st['acc']:.1%}, mean conf {st['mean_conf']:.1%}, ECE {st['ece']:.1%}")
        ax.title.set_fontsize(10)
        style(ax)
    axes[0].set_ylabel("Accuracy")
    axes[0].legend(frameon=False, loc="upper left", fontsize=8)
    fig.suptitle(f"Reliability diagrams on the {split} set (bars below the diagonal = overconfident)",
                 fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_conf_vs_acc(df, path):
    """Mean confidence vs accuracy for the CNN on every corruption condition."""
    fig, ax = plt.subplots(figsize=(6.6, 6))
    ax.plot([0, 100], [0, 100], color=MUTED, ls="--", lw=1)
    ax.scatter(df.mean_conf * 100, df.acc * 100, s=40, color="#eda100", edgecolor="white", zorder=3)
    gap = df.mean_conf - df.acc
    for _, r in df.loc[gap.nlargest(5).index].iterrows():
        ax.annotate(r.condition, (r.mean_conf * 100, r.acc * 100), textcoords="offset points",
                    xytext=(-6, 0), ha="right", va="center", fontsize=8, color=INK)
    clean = df[df.condition == "clean"].iloc[0]
    ax.annotate("clean", (clean.mean_conf * 100, clean.acc * 100), textcoords="offset points",
                xytext=(-6, 0), ha="right", va="center", fontsize=8, color=INK)
    lo = min(df.acc.min(), df.mean_conf.min()) * 100 - 5
    ax.set(xlim=(lo, 100), ylim=(lo, 100), xlabel="Mean confidence (%)", ylabel="Accuracy (%)",
           title="CNN (seed 561) on 22 validation conditions:\npoints below the diagonal are overconfident")
    style(ax)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_gallery(images, cams, titles, path, suptitle, per_row=10):
    """Rows of images, each followed by a row of the same images with a Grad-CAM overlay."""
    n = len(images)
    n_rows = int(np.ceil(n / per_row))
    fig, axes = plt.subplots(2 * n_rows, per_row, figsize=(per_row * 1.6, n_rows * 3.6))
    axes = np.atleast_2d(axes)
    for ax in axes.flat:
        ax.axis("off")
    for i in range(n):
        r, c = divmod(i, per_row)
        ax_img, ax_cam = axes[2 * r, c], axes[2 * r + 1, c]
        ax_img.imshow(images[i], interpolation="nearest")
        ax_img.set_title(titles[i], fontsize=7)
        gray = images[i].mean(axis=2)
        ax_cam.imshow(gray, cmap="gray", interpolation="nearest")
        ax_cam.imshow(cams[i], cmap="Reds", alpha=0.55, interpolation="bilinear", vmin=0, vmax=1)
    fig.suptitle(suptitle, fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(path, dpi=150)
    plt.close(fig)


# ------------------------------------------------------------------ main ---

def main():
    """Run the robustness, calibration and failure-case analyses on validation."""
    set_seed(SEED)
    device = get_device()
    for d in (LIM_DIR, FIG_DIR, TABLE_DIR):
        d.mkdir(parents=True, exist_ok=True)
    x_va, y_va = get_datasets()["val"]
    svms = {k: load_svm(k) for k in SVMS}
    cnns = {k: load_cnn(k, device) for k in CNNS}

    # 1. Robustness.
    rows, conf_rows = [], []
    for name, level in [("clean", 0)] + all_conditions():
        xc = x_va if level == 0 else corrupt(x_va, name, level)
        for key, bundle in svms.items():
            rows.append({"model": key, "corruption": name, "level": level,
                         "acc": float((svm_labels(bundle, xc) == y_va).mean())})
        for key, model in cnns.items():
            logits = cnn_logits(model, xc, device)
            st = calib_stats(logits, y_va)
            rows.append({"model": key, "corruption": name, "level": level, "acc": st["acc"]})
            if key == f"cnn_main_seed{SEED}":
                cond = "clean" if level == 0 else f"{LABELS[name].lower()} {level}"
                conf_rows.append({"condition": cond, "corruption": name, "level": level, **st})
        print(f"{name} {level}: " + "  ".join(f"{r['model']}={r['acc']:.3f}" for r in rows[-7:]),
              flush=True)
    rob = pd.DataFrame(rows)
    clean = rob[rob.level == 0].set_index("model").acc
    rob["retention"] = rob.acc / rob.model.map(clean)
    rob.round(4).to_csv(TABLE_DIR / "robustness_val.csv", index=False)

    # Series for plots: CNN seeds averaged; clean rows repeated for every corruption panel.
    ser = rob.copy()
    ser["series"] = ser.model.where(~ser.model.str.startswith("cnn_main"), "cnn_main")
    ser = ser.groupby(["series", "corruption", "level"], as_index=False)[["acc", "retention"]].mean()
    plot_robustness(ser, "acc", "Validation accuracy (%)",
                    "Accuracy under corruption (validation set)", FIG_DIR / "robustness_accuracy_val.png")
    plot_robustness(ser, "retention", "Accuracy retained (% of clean)",
                    "Robustness: share of clean accuracy kept under corruption (validation set)",
                    FIG_DIR / "robustness_retention_val.png")
    summary = (ser[ser.level > 0].groupby(["series", "level"]).retention.mean().unstack()
               .rename(columns=lambda c: f"mean_retention_level{c}"))
    summary.round(4).to_csv(TABLE_DIR / "robustness_summary_val.csv")
    print(summary.round(3), flush=True)
    horse = int(np.flatnonzero(y_va == CLASS_NAMES.index("horse"))[0])
    plot_corruption_examples(x_va[horse], FIG_DIR / "corruption_examples.png")

    # 2. Calibration.
    logits = {k: cnn_logits(load_cnn(k, device), x_va, device)
              for k in list(CNNS) + ["cnn_subset1000_seed561"]}
    temps, calib_rows = {}, []
    for key, lg in logits.items():
        t = fit_temperature(lg, y_va)
        temps[key] = t
        for temp_label, temp in [("none", 1.0), ("fitted on val", t)]:
            calib_rows.append({"model": key, "temperature": temp_label, "T": round(temp, 4),
                               **calib_stats(lg, y_va, temp)})
    calib = pd.DataFrame(calib_rows)
    calib.round(4).to_csv(TABLE_DIR / "calibration_val.csv", index=False)
    (LIM_DIR / "temperatures.json").write_text(json.dumps(temps, indent=2) + "\n")
    print(calib.round(4).to_string(index=False), flush=True)
    bins = {lab: reliability_bins(softmax(logits[k], axis=1), y_va) for k, lab in CALIB_CNNS.items()}
    stats = {lab: calib_stats(logits[k], y_va) for k, lab in CALIB_CNNS.items()}
    plot_reliability(bins, stats, FIG_DIR / "reliability_val.png")
    conf_df = pd.DataFrame(conf_rows)
    conf_df.round(4).to_csv(TABLE_DIR / "cnn_confidence_under_corruption_val.csv", index=False)
    plot_conf_vs_acc(conf_df, FIG_DIR / "cnn_confidence_vs_accuracy_val.png")

    # 3. Failure cases and Grad-CAM (seed-561 CNN vs HOG + color SVM).
    main = cnns[f"cnn_main_seed{SEED}"]
    probs = softmax(logits[f"cnn_main_seed{SEED}"], axis=1)
    cnn_pred, cnn_conf = probs.argmax(1), probs.max(1)
    svm_pred = svm_labels(svms["svm_hog_color"], x_va)
    cnn_ok, svm_ok = cnn_pred == y_va, svm_pred == y_va
    agree = pd.DataFrame({"svm_right": [int((cnn_ok & svm_ok).sum()), int((~cnn_ok & svm_ok).sum())],
                          "svm_wrong": [int((cnn_ok & ~svm_ok).sum()), int((~cnn_ok & ~svm_ok).sum())]},
                         index=["cnn_right", "cnn_wrong"])
    agree.to_csv(TABLE_DIR / "agreement_cnn_vs_svm_val.csv")
    print(agree, flush=True)

    def cams_for(idx, classes):
        return grad_cam(main, to_tensor(x_va[idx], device), classes)

    wrong = np.flatnonzero(~cnn_ok)
    top = wrong[np.argsort(-cnn_conf[wrong])][:20]
    plot_gallery(x_va[top], cams_for(top, cnn_pred[top]),
                 [f"{CLASS_NAMES[y_va[i]]} → {CLASS_NAMES[cnn_pred[i]]}\n{cnn_conf[i]:.0%}" for i in top],
                 FIG_DIR / "cnn_most_confident_errors.png",
                 "The CNN's 20 most confident mistakes (true → predicted, confidence); "
                 "red = Grad-CAM evidence for the predicted class")
    rng = np.random.default_rng(SEED)
    correct = np.array([rng.choice(np.flatnonzero(cnn_ok & (y_va == k))) for k in range(10)])
    plot_gallery(x_va[correct], cams_for(correct, cnn_pred[correct]),
                 [f"{CLASS_NAMES[y_va[i]]}\n{cnn_conf[i]:.0%}" for i in correct],
                 FIG_DIR / "cnn_gradcam_correct.png",
                 "Grad-CAM for one random correctly classified validation image per class")
    only_svm = np.flatnonzero(~cnn_ok & svm_ok)
    pick = rng.choice(only_svm, size=min(10, len(only_svm)), replace=False)
    plot_gallery(x_va[pick], cams_for(pick, cnn_pred[pick]),
                 [f"true {CLASS_NAMES[y_va[i]]}\nCNN: {CLASS_NAMES[cnn_pred[i]]}" for i in pick],
                 FIG_DIR / "svm_right_cnn_wrong.png",
                 "Random images the HOG + color SVM gets right but the CNN gets wrong")
    pairs = pd.Series([f"{CLASS_NAMES[a]} → {CLASS_NAMES[b]}" for a, b in zip(y_va[wrong], cnn_pred[wrong])])
    top_conf = pd.Series([f"{CLASS_NAMES[y_va[i]]} → {CLASS_NAMES[cnn_pred[i]]}" for i in top])

    (LIM_DIR / "limitations_val.json").write_text(json.dumps({
        "robustness_mean_retention": summary.round(4).to_dict(orient="index"),
        "temperatures": temps,
        "agreement_cnn_seed561_vs_svm_hog_color": agree.to_dict(),
        "cnn_error_pairs_top10": pairs.value_counts().head(10).to_dict(),
        "most_confident_error_pairs": top_conf.value_counts().to_dict(),
        "most_confident_errors_min_conf": float(cnn_conf[top].min()),
    }, indent=2) + "\n")


if __name__ == "__main__":
    main()
