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
]

for step in STEPS:
    print(f"\n=== {step} ===", flush=True)
    subprocess.run([sys.executable, str(ROOT / step)], check=True, cwd=ROOT)
