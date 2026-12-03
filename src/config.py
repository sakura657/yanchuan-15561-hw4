"""Shared paths and constants for the CIFAR-10 project."""

from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
RAW_DIR = DATA_DIR / "raw"          # torchvision download target (git-ignored)
SPLIT_DIR = DATA_DIR / "splits"     # committed split indices
OUTPUT_DIR = ROOT / "output"
FIG_DIR = OUTPUT_DIR / "figures"
TABLE_DIR = OUTPUT_DIR / "tables"

SEED = 561
VAL_SIZE = 5_000

CLASS_NAMES = [
    "airplane", "automobile", "bird", "cat", "deer",
    "dog", "frog", "horse", "ship", "truck",
]
NUM_CLASSES = len(CLASS_NAMES)

# Sizes of the official CIFAR-10 release; prepare_data.py fails if these don't hold.
EXPECTED_TRAIN = 50_000
EXPECTED_TEST = 10_000
IMAGE_SHAPE = (32, 32, 3)

SPLIT_FILE = SPLIT_DIR / f"cifar10_split_seed{SEED}.npz"
SPLIT_SUMMARY = SPLIT_DIR / f"cifar10_split_seed{SEED}.json"
