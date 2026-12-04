"""Run every planned CNN training run (about 2.5 hours on an M1 Pro).

Run with ``python src/cnn_experiments.py``. A run whose result file already
exists in ``output/cnn/runs/`` is skipped, so the script can be stopped and
restarted without losing finished work. Delete a run's JSON to redo it.

Runs:
    1. lr/wd sweep: 3 x 2 grid, 15 epochs each, seed 561, scored on validation
    2. main model: best lr/wd, 40 epochs, seeds 561, 562, 563     (experiment A)
    3. no augmentation: best lr/wd, 40 epochs, seed 561           (experiment B)
    4. data efficiency: 1k / 5k / 15k stratified training subsets, same number
       of optimizer steps as a 40-epoch run on 45k images         (experiment C)
"""

import json
import math

import pandas as pd

from config import SEED, TABLE_DIR
from data import get_datasets
from train_cnn import BATCH_SIZE, RUN_DIR, train_run

SWEEP_LRS = [0.05, 0.1, 0.2]
SWEEP_WDS = [5e-4, 1e-3]
SWEEP_EPOCHS = 15
MAIN_EPOCHS = 40
MAIN_SEEDS = [SEED, SEED + 1, SEED + 2]
SUBSET_SIZES = [1_000, 5_000, 15_000]
FULL_TRAIN = 45_000
MAIN_STEPS = MAIN_EPOCHS * math.ceil(FULL_TRAIN / BATCH_SIZE)


def run_once(name, data, **kwargs):
    """Train a run unless its result file exists; return its record either way.

    Args:
        name: Run name.
        data: Preloaded datasets.
        **kwargs: Passed to ``train_run``.

    Returns:
        The run's record dict.
    """
    path = RUN_DIR / f"{name}.json"
    if path.exists():
        print(f"[{name}] already done, skipping", flush=True)
        return json.loads(path.read_text())
    return train_run(name, data=data, **kwargs)


def sweep_name(lr, wd):
    """File-safe name of a sweep run."""
    return f"sweep_lr{lr:g}_wd{wd:g}"


def main():
    """Run the sweep, pick lr/wd, then all remaining runs."""
    data = get_datasets()

    rows = []
    for lr in SWEEP_LRS:
        for wd in SWEEP_WDS:
            rec = run_once(sweep_name(lr, wd), data, epochs=SWEEP_EPOCHS, lr=lr, wd=wd, seed=SEED)
            rows.append({"lr": lr, "wd": wd, "val_acc": rec["final"]["val_acc"],
                         "val_loss": rec["final"]["val_loss"],
                         "wall_time_s": rec["final"]["wall_time_s"]})
    sweep = pd.DataFrame(rows)
    TABLE_DIR.mkdir(parents=True, exist_ok=True)
    sweep.round(4).to_csv(TABLE_DIR / "cnn_sweep.csv", index=False)
    best = sweep.loc[sweep["val_acc"].idxmax()]
    lr, wd = float(best["lr"]), float(best["wd"])
    print(f"Chosen from sweep: lr={lr:g}, wd={wd:g} (val_acc {best['val_acc']:.4f})", flush=True)

    for s in MAIN_SEEDS:
        run_once(f"main_seed{s}", data, epochs=MAIN_EPOCHS, lr=lr, wd=wd, seed=s)
    run_once(f"noaug_seed{SEED}", data, epochs=MAIN_EPOCHS, lr=lr, wd=wd, seed=SEED,
             augment_data=False)
    for n in SUBSET_SIZES:
        run_once(f"subset{n}_seed{SEED}", data, lr=lr, wd=wd, seed=SEED, subset=n,
                 total_steps=MAIN_STEPS)


if __name__ == "__main__":
    main()
