"""Time how long each approach takes to classify the 10,000 test images on this laptop.

This only measures speed. As a check that the timed models are the frozen ones, each model's
accuracy must match the score recorded by ``final_eval.py`` (or ``rule_baseline.py --test``).

Usage: python src/time_models.py      (about 2 minutes)
Writes ``output/final/timing.json``.
"""

import json
import platform
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))

from config import OUTPUT_DIR, ROOT, SEED  # noqa: E402
from data import get_datasets  # noqa: E402
from features import N_JOBS  # noqa: E402
from limitations import cnn_logits, load_cnn, load_svm, svm_labels  # noqa: E402
from rule_baseline import TEST_FILE as RULE_TEST_FILE, classify  # noqa: E402
from train_cnn import get_device  # noqa: E402

OUT = OUTPUT_DIR / "final" / "timing.json"
REPEATS = 3
CNN_NAME = f"cnn_main_seed{SEED}"
SVM_NAME = "svm_hog_color"


def timed(fn, repeats, sync=None):
    """Run ``fn`` ``repeats`` times; return its last output and the median seconds."""
    times, out = [], None
    for _ in range(repeats):
        if sync:
            sync()
        t0 = time.perf_counter()
        out = fn()
        if sync:
            sync()
        times.append(time.perf_counter() - t0)
    return out, float(np.median(times))


def cpu_name():
    """CPU brand string (e.g. 'Apple M1 Pro'), or the platform's processor name."""
    try:
        return subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True,
                              text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return platform.processor()


def main():
    x, y = get_datasets()["test"]
    recorded = {m["model"]: m["test_acc"]
                for m in json.loads((OUTPUT_DIR / "final" / "test_results.json").read_text())["models"]}
    recorded["rules"] = json.loads(RULE_TEST_FILE.read_text())["acc"]
    res = {}

    pred, s = timed(lambda: classify(x)[0], REPEATS)
    res["rules"] = {"seconds": s, "acc": float((pred == y).mean()), "device": "CPU, 1 core"}

    bundle = load_svm(SVM_NAME)
    pred, s = timed(lambda: svm_labels(bundle, x), 1)
    res[SVM_NAME] = {"seconds": s, "acc": float((pred == y).mean()),
                     "device": f"CPU, {N_JOBS} parallel jobs",
                     "note": "includes HOG and color feature extraction"}

    device = get_device()
    model = load_cnn(CNN_NAME, device)
    sync = torch.mps.synchronize if device.type == "mps" else None
    cnn_logits(model, x[:512], device)                  # warm-up
    with torch.no_grad():
        logits, s = timed(lambda: cnn_logits(model, x, device), REPEATS, sync)
    res[CNN_NAME] = {"seconds": s, "acc": float((logits.argmax(1) == y).mean()),
                     "device": f"{device.type.upper()} (Apple GPU)" if device.type == "mps" else device.type}

    for name, r in res.items():
        if abs(r["acc"] - recorded[name]) > 1e-9:
            raise SystemExit(f"{name}: accuracy {r['acc']:.4f} != recorded {recorded[name]:.4f}")
        r["images_per_second"] = len(y) / r["seconds"]
        print(f"{name:<20} {r['seconds']:8.2f} s  ({r['images_per_second']:,.0f} img/s)  acc {r['acc']:.4f}")

    OUT.write_text(json.dumps({"n_images": int(len(y)), "cpu": cpu_name(),
                               "torch": torch.__version__, "repeats": REPEATS,
                               "models": res}, indent=2))
    print(f"-> {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
