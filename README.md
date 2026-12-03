# CIFAR-10: hand-built features vs. learned representations (15.561 HW4)

This project compares a traditional machine learning baseline (an SVM) with a convolutional
neural network (CNN) on CIFAR-10. Accuracy is only part of the comparison. The main question is
what learned visual representations add over fixed features, and where they still fail.

**Status:** stage 1, data preparation and dataset inspection. Models come next.

## Data

| Split | Images | Per class | Source |
|---|---|---|---|
| train | 45,000 | 4,500 | official training set, stratified split |
| val | 5,000 | 500 | official training set, stratified split |
| test | 10,000 | 1,000 | official test set, used only for final evaluation |

- CIFAR-10 is downloaded with `torchvision.datasets.CIFAR10`, which checks the archive's MD5
  before extracting it. The raw files go to `data/raw/` and are not committed.
- The 45k/5k split uses `sklearn.model_selection.train_test_split(stratify=labels)` with seed
  **561** (`src/config.py`). Each class gets exactly 500 validation images.
- The split indices are committed in `data/splits/cifar10_split_seed561.npz`. The matching
  `.json` file records the per-class counts, the package versions, and a SHA-256 digest of the
  indices. `load_split()` refuses to load indices that don't match that digest.
- `prepare_data.py` rebuilds the split from the seed on every run and stops if it differs from
  the saved one.
- Per-channel normalization statistics are computed on the 45k training images only, so neither
  validation nor test data leaks into preprocessing.
- Model code loads data through `data.get_datasets()`, which returns the `train`, `val` and
  `test` arrays with the saved split applied.

## Reproduce

Tested with Python 3.11.16 on an Apple M1 Pro (macOS). Package versions are pinned in
`requirements.txt`.

```bash
git clone https://github.com/sakura657/yanchuan-15561-hw4.git
cd yanchuan-15561-hw4
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python run_all.py          # downloads CIFAR-10 (~170 MB) on the first run
python -m pytest tests     # split reproducibility and leakage checks
```

## Outputs

| File | Content |
|---|---|
| `output/tables/class_distribution.{csv,md}` | image counts and shares per class for each split |
| `output/figures/class_distribution.png` | grouped bar chart of the same counts |
| `output/figures/samples_per_class.png` | 10 randomly drawn (seeded) training images per class |
| `output/tables/class_color_stats.csv` | mean RGB, brightness and blue-minus-red per class |
| `output/figures/class_mean_images.png` | the average training image of each class |

The sample grid uses a seeded random draw, not hand-picked images, so it shows typical images,
including hard and unusual ones. The per-class mean images and color statistics show how much a
model could get from color and position alone. That matters for the SVM on raw pixels.

## Layout

```
src/config.py        paths, seed, class names, expected dataset sizes
src/data.py          loading, stratified split, validation, normalization stats
src/prepare_data.py  builds and verifies the split files
src/inspect_data.py  class distribution, sample grid, per-class color statistics
tests/test_data.py   reproducibility, stratification and leakage tests
run_all.py           runs every step in order
```
