"""Reproduce every result in the repository with one command: ``python run_all.py``."""

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
STEPS = [
    "src/prepare_data.py",   # download CIFAR-10, build and verify the 45k/5k split
    "src/inspect_data.py",   # class distribution, sample grid, per-class color stats
]

for step in STEPS:
    print(f"\n=== {step} ===", flush=True)
    subprocess.run([sys.executable, str(ROOT / step)], check=True, cwd=ROOT)
