"""Train one NarrowResNet run on CIFAR-10 and save its history, predictions and weights.

Single run from the command line, for example::

    python src/train_cnn.py --name main_seed561 --epochs 40 --lr 0.1 --wd 5e-4

``src/cnn_experiments.py`` calls ``train_run`` for every planned run.

Outputs per run (``<name>``):
    output/cnn/runs/<name>.json             config, per-epoch history, final metrics
    output/cnn/val_predictions_<name>.npz   validation logits and predictions
    models/cnn_<name>.pt                    final-epoch weights (git-ignored)

The reported model is always the final-epoch model: the validation set is
used for reporting and for the small lr/wd sweep, never to pick an epoch.
"""

import argparse
import json
import math
import time

import numpy as np
import torch
import torch.nn.functional as F

from cnn_model import NarrowResNet, augment, count_parameters
from config import OUTPUT_DIR, ROOT, SEED, SPLIT_SUMMARY
from data import get_datasets, set_seed, stratified_subset

CNN_DIR = OUTPUT_DIR / "cnn"
RUN_DIR = CNN_DIR / "runs"
MODEL_DIR = ROOT / "models"

BATCH_SIZE = 128
MOMENTUM = 0.9
EVAL_BATCH = 1000
N_EVALS = 40          # at most this many validation passes per run


def get_device():
    """Apple GPU (MPS) when available, else CUDA, else CPU."""
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def train_stats():
    """Per-channel mean/std of the 45k training images, saved by prepare_data.py."""
    summary = json.loads(SPLIT_SUMMARY.read_text())
    return summary["train_channel_mean_rgb"], summary["train_channel_std_rgb"]


def to_tensor(x_uint8, device):
    """Convert ``(N, 32, 32, 3)`` uint8 images to normalized ``(N, 3, 32, 32)`` float32.

    Args:
        x_uint8: NumPy image array.
        device: Target device.

    Returns:
        Normalized tensor on ``device``.
    """
    mean, std = train_stats()
    x = torch.from_numpy(x_uint8).to(device).permute(0, 3, 1, 2).float().div_(255.0)
    mean_t = torch.tensor(mean, device=device).view(1, 3, 1, 1)
    std_t = torch.tensor(std, device=device).view(1, 3, 1, 1)
    return ((x - mean_t) / std_t).contiguous()


@torch.no_grad()
def predict_logits(model, x):
    """Logits for a tensor of normalized images, in eval mode.

    Args:
        model: The network.
        x: Normalized images on the model's device.

    Returns:
        ``float32`` NumPy array of shape ``(N, 10)``.
    """
    model.eval()
    out = [model(x[i:i + EVAL_BATCH]).float().cpu() for i in range(0, len(x), EVAL_BATCH)]
    return torch.cat(out).numpy()


def train_run(name, epochs=40, lr=0.1, wd=5e-4, seed=SEED, augment_data=True,
              subset=None, total_steps=None, data=None, save=True):
    """Train one model with SGD + one-cycle learning rate and return its record.

    Args:
        name: Run name, used for output file names.
        epochs: Number of epochs (ignored when ``total_steps`` is given).
        lr: Peak learning rate of the one-cycle schedule.
        wd: Weight decay.
        seed: Seed for weights, data order and augmentation.
        augment_data: Apply random crop + flip during training.
        subset: Train on a stratified subset of this many images (``None`` = all 45k).
        total_steps: Train for this many optimizer steps instead of ``epochs``;
            used so that small subsets get the same amount of training.
        data: Optional preloaded output of ``data.get_datasets``.
        save: Write the run files to disk.

    Returns:
        Dict with the config, per-epoch history and final validation metrics.
    """
    set_seed(seed)
    device = get_device()
    data = data or get_datasets()
    (x_tr, y_tr), (x_va, y_va) = data["train"], data["val"]
    if subset is not None:
        idx = stratified_subset(y_tr, subset, seed=SEED)  # same subsets for every seed
        x_tr, y_tr = x_tr[idx], y_tr[idx]

    xt, yt = to_tensor(x_tr, device), torch.from_numpy(y_tr).to(device)
    xv = to_tensor(x_va, device)
    n = len(yt)
    steps_per_epoch = math.ceil(n / BATCH_SIZE)
    if total_steps is not None:
        epochs = math.ceil(total_steps / steps_per_epoch)
    total = epochs * steps_per_epoch
    eval_every = max(1, epochs // N_EVALS)

    gen = torch.Generator().manual_seed(seed)
    model = NarrowResNet().to(device)
    opt = torch.optim.SGD(model.parameters(), lr=lr, momentum=MOMENTUM, weight_decay=wd,
                          nesterov=True)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=total,
                                                pct_start=0.25, anneal_strategy="cos")

    history, t0 = [], time.perf_counter()
    for epoch in range(1, epochs + 1):
        model.train()
        order = torch.randperm(n, generator=gen).to(device)
        loss_sum = correct = 0.0
        for i in range(0, n, BATCH_SIZE):
            batch = order[i:i + BATCH_SIZE]
            xb, yb = xt[batch], yt[batch]
            if augment_data:
                xb = augment(xb, gen)
            logits = model(xb)
            loss = F.cross_entropy(logits, yb)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
            loss_sum += loss.detach() * len(batch)
            correct += (logits.argmax(1) == yb).sum()
        if epoch % eval_every == 0 or epoch == epochs:
            logits_v = predict_logits(model, xv)
            val_loss = float(F.cross_entropy(torch.from_numpy(logits_v), torch.from_numpy(y_va)))
            history.append({
                "epoch": epoch,
                "lr": opt.param_groups[0]["lr"],
                "train_loss": float(loss_sum) / n,
                "train_acc": float(correct) / n,
                "val_loss": val_loss,
                "val_acc": float((logits_v.argmax(1) == y_va).mean()),
                "elapsed_s": round(time.perf_counter() - t0, 1),
            })
            h = history[-1]
            print(f"[{name}] epoch {epoch:>4}/{epochs}  train_acc {h['train_acc']:.4f}  "
                  f"val_acc {h['val_acc']:.4f}  val_loss {h['val_loss']:.3f}  "
                  f"{h['elapsed_s']:.0f}s", flush=True)

    logits_v = predict_logits(model, xv)
    pred = logits_v.argmax(1)
    record = {
        "name": name,
        "config": {"epochs": epochs, "steps": total, "lr": lr, "wd": wd, "seed": seed,
                   "augment": augment_data, "train_size": n, "batch_size": BATCH_SIZE,
                   "momentum": MOMENTUM, "schedule": "one-cycle (pct_start 0.25, cosine)",
                   "params": count_parameters(model), "device": device.type},
        "history": history,
        "final": {"val_acc": float((pred == y_va).mean()),
                  "val_loss": history[-1]["val_loss"],
                  "train_acc_last_epoch": history[-1]["train_acc"],
                  "wall_time_s": round(time.perf_counter() - t0, 1)},
    }
    if save:
        RUN_DIR.mkdir(parents=True, exist_ok=True)
        MODEL_DIR.mkdir(exist_ok=True)
        torch.save(model.state_dict(), MODEL_DIR / f"cnn_{name}.pt")
        np.savez_compressed(CNN_DIR / f"val_predictions_{name}.npz", y_true=y_va, y_pred=pred,
                            logits=logits_v.astype(np.float32))
        (RUN_DIR / f"{name}.json").write_text(json.dumps(record, indent=2) + "\n")
    return record


def main():
    """Command-line entry point for a single run."""
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--name", required=True)
    p.add_argument("--epochs", type=int, default=40)
    p.add_argument("--lr", type=float, default=0.1)
    p.add_argument("--wd", type=float, default=5e-4)
    p.add_argument("--seed", type=int, default=SEED)
    p.add_argument("--no-aug", action="store_true")
    p.add_argument("--subset", type=int, default=None)
    p.add_argument("--total-steps", type=int, default=None)
    a = p.parse_args()
    rec = train_run(a.name, a.epochs, a.lr, a.wd, a.seed, not a.no_aug, a.subset, a.total_steps)
    print(json.dumps(rec["final"], indent=2))


if __name__ == "__main__":
    main()
