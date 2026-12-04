"""Reproduce every result in the repository with one command: ``python run_all.py``."""

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
STEPS = [
    "src/prepare_data.py",   # download CIFAR-10, build and verify the 45k/5k split
    "src/inspect_data.py",   # class distribution, sample grid, per-class color stats
    "src/svm_baseline.py",   # SVM on raw / HOG / HOG+color features (~75 min)
    "src/cnn_experiments.py",  # CNN sweep, 3 seeds, no-aug, data-efficiency runs (~2.5 h, resumable)
    "src/cnn_analysis.py",   # probes, grayscale check, t-SNE, CNN vs SVM figures
    "src/limitations.py",    # robustness, calibration, Grad-CAM on validation (~15 min)
    # A from-scratch rerun retrains the models, so re-freeze and re-evaluate explicitly.
    ("src/freeze_models.py", "--force"),
    ("src/final_eval.py", "--rerun"),   # the test set (~15 min)
    "src/rule_baseline.py",  # non-AI baseline: hand-written rules on train/validation
    ("src/rule_baseline.py", "--test", "--rerun"),  # the frozen rules on the test set
    "src/time_models.py",    # time to classify the 10,000 test images (~1 min)
    "src/non_ai_comparison.py",  # rules and published human results vs the models
    "src/build_site.py",     # docs/index.html, the GitHub Pages site
]

for step in STEPS:
    script, *args = (step,) if isinstance(step, str) else step
    print(f"\n=== {script} {' '.join(args)} ===", flush=True)
    subprocess.run([sys.executable, str(ROOT / script), *args], check=True, cwd=ROOT)
