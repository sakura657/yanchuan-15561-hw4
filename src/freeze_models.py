"""Freeze every model before the one-time test evaluation.

Run with ``python src/freeze_models.py`` (about 5 minutes) after stages 2-4 part 1.

1. Refits the models that earlier stages scored but did not save: the three
   linear SVMs (stage 2) and the HOG + color SVMs on the 1k / 5k / 15k subsets
   (stage 3). Each refit must reproduce its recorded validation accuracy
   exactly, or the script stops.
2. Writes ``output/final/frozen_manifest.json``: the SHA-256 of every model file
   and of the temperatures fitted on validation. ``final_eval.py`` refuses to run
   if any file no longer matches.

The test set is not touched here.
"""

import argparse
import hashlib
import json
import subprocess
import sys
from datetime import datetime, timezone

import joblib
import numpy as np
import pandas as pd
from sklearn.svm import SVC, LinearSVC

from cnn_analysis import SVM_SUBSET_FILE
from cnn_experiments import MAIN_SEEDS, SUBSET_SIZES
from config import OUTPUT_DIR, ROOT, SEED, TABLE_DIR
from data import get_datasets, set_seed, stratified_subset
from features import FeaturePipeline
from limitations import LIM_DIR, MODEL_DIR
from svm_baseline import gamma_scale, svm_predict

FINAL_DIR = OUTPUT_DIR / "final"
MANIFEST = FINAL_DIR / "frozen_manifest.json"
FEATURE_SETS = {"raw": "Raw pixels", "hog": "HOG", "hog_color": "HOG + color"}


def frozen_files():
    """Every file the final evaluation depends on, relative to the repo root."""
    files = [f"models/svm_{fs}.joblib" for fs in FEATURE_SETS]
    files += [f"models/svm_{fs}_linear.joblib" for fs in FEATURE_SETS]
    files += [f"models/svm_hog_color_subset{n}.joblib" for n in SUBSET_SIZES]
    files += [f"models/cnn_main_seed{s}.pt" for s in MAIN_SEEDS]
    files += [f"models/cnn_noaug_seed{SEED}.pt"]
    files += [f"models/cnn_subset{n}_seed{SEED}.pt" for n in SUBSET_SIZES]
    files += ["output/limitations/temperatures.json"]
    return files


def sha256(path):
    """SHA-256 hex digest of a file."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_manifest():
    """Stop the program unless every frozen file matches the manifest.

    Returns:
        The manifest dict.
    """
    if not MANIFEST.exists():
        sys.exit("No frozen manifest. Run src/freeze_models.py first.")
    manifest = json.loads(MANIFEST.read_text())
    bad = [f for f, digest in manifest["files"].items() if sha256(ROOT / f) != digest]
    if bad:
        sys.exit(f"Frozen files changed since {manifest['frozen_at']}: {bad}")
    return manifest


def _check(actual, expected, what):
    if round(actual, 4) != round(expected, 4):
        sys.exit(f"Refit of {what} gives val acc {actual:.4f}, recorded {expected:.4f}. Not freezing.")
    print(f"{what}: val acc {actual:.4f} matches the recorded value", flush=True)


def refit_linear(data, svm_summary):
    """Refit and save the three stage 2 linear SVMs with their chosen C."""
    (x_tr, y_tr), (x_va, y_va) = data["train"], data["val"]
    for fs, label in FEATURE_SETS.items():
        path = MODEL_DIR / f"svm_{fs}_linear.joblib"
        row = svm_summary.loc[label]
        pipe = joblib.load(MODEL_DIR / f"svm_{fs}.joblib")["pipeline"]
        model = LinearSVC(C=row.linear_C, dual=False, max_iter=5_000, random_state=SEED)
        model.fit(pipe.transform(x_tr, cache_name="train"), y_tr)
        acc = float((svm_predict(model, pipe.transform(x_va, cache_name="val")) == y_va).mean())
        _check(acc, row.linear_val_acc, f"linear SVM ({label})")
        joblib.dump({"pipeline": pipe, "model": model}, path)


def refit_subsets(data, svm_summary):
    """Refit and save the HOG + color SVMs trained on the stage 3 subsets."""
    (x_tr, y_tr), (x_va, y_va) = data["train"], data["val"]
    recorded = {int(k): v for k, v in json.loads(SVM_SUBSET_FILE.read_text()).items()}
    row = svm_summary.loc["HOG + color"]
    for n in SUBSET_SIZES:
        idx = stratified_subset(y_tr, n, seed=SEED)
        pipe = FeaturePipeline("hog_color")
        f_tr = pipe.fit_transform(x_tr[idx])
        model = SVC(C=row.rbf_C, gamma=row.rbf_gamma_mult * gamma_scale(f_tr)).fit(f_tr, y_tr[idx])
        acc = float((svm_predict(model, pipe.transform(x_va)) == y_va).mean())
        _check(acc, recorded[n], f"HOG + color SVM on {n:,} images")
        joblib.dump({"pipeline": pipe, "model": model}, MODEL_DIR / f"svm_hog_color_subset{n}.joblib")


def main():
    """Refit the unsaved models, then hash everything into the manifest."""
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--force", action="store_true", help="overwrite an existing manifest")
    args = p.parse_args()
    if MANIFEST.exists() and not args.force:
        sys.exit(f"{MANIFEST.relative_to(ROOT)} already exists; models are frozen. Use --force to re-freeze.")
    set_seed(SEED)
    data = get_datasets()
    svm_summary = pd.read_csv(TABLE_DIR / "svm_summary.csv").set_index("feature_set")
    refit_linear(data, svm_summary)
    refit_subsets(data, svm_summary)

    files = frozen_files()
    missing = [f for f in files if not (ROOT / f).exists()]
    if missing:
        sys.exit(f"Missing files: {missing}")
    commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    FINAL_DIR.mkdir(parents=True, exist_ok=True)
    MANIFEST.write_text(json.dumps({
        "frozen_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "git_commit": commit,
        "temperatures_source": str((LIM_DIR / "temperatures.json").relative_to(ROOT)),
        "files": {f: sha256(ROOT / f) for f in files},
    }, indent=2) + "\n")
    print(f"Froze {len(files)} files into {MANIFEST.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
