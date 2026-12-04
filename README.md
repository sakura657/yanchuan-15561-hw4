# CIFAR-10: hand-built features vs. learned representations (15.561 HW4)

This project compares a traditional machine learning baseline (an SVM) with a convolutional
neural network (CNN) on CIFAR-10. Accuracy is only part of the comparison. The main question is
what learned visual representations add over fixed features, and where they still fail.

**Status:** stage 1 (data) and stage 2 (SVM baseline) are done. The CNN comes next. The test set
has not been used yet; every number below is on the 5,000-image validation set.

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

## Stage 2: SVM baseline

The SVM is trained on three fixed, hand-designed feature sets (`src/features.py`):

| Feature set | What it encodes | Dimensions fed to the SVM |
|---|---|---|
| Raw pixels | RGB values; nothing about images | 3,072 → PCA 100 (keeps 89.8% of variance) |
| HOG | edge orientations on the grayscale image (4×4-pixel cells, 2×2 blocks) | 1,764 → PCA 200 |
| HOG + color | HOG plus a joint HSV color histogram (8×4×4 bins, no position) | 200 + 128 |

Each block is standardized, and PCA is fitted on the 45k training images only. HOG is reduced to
200 dimensions because that matched the full 1,764-dimensional HOG on a 10k subset (57.3% vs 55.6%)
and trains 13× faster.

**Tuning (`src/svm_baseline.py`).** For each feature set, an RBF SVM is tuned over C ∈ {1, 3, 10, 30}
× gamma ∈ {0.25, 0.5, 1, 2, 4} × sklearn's `gamma="scale"`. Each setting is trained on a stratified
10k subset and scored on validation. The top 3 settings are retrained on all 45k images and the best
is kept. A linear SVM on the same features is the reference. The ×4 gamma column checks that the
best gamma (×2 for raw pixels and HOG) is a real peak and not the edge of the grid.

### Results (validation set)

| Feature set | RBF SVM accuracy | Linear SVM accuracy | Accuracy on grayscale images | Support vectors (of 45,000) | Fit time |
|---|---|---|---|---|---|
| Raw pixels | 56.8% | 38.9% | 44.8% | 41,366 | 2.6 min |
| HOG | 63.7% | 51.3% | 63.9% | 42,463 | 7.9 min |
| HOG + color | **67.1%** | 55.9% | 57.6% | 39,708 | 8.2 min |

Source: `output/tables/svm_summary.csv` (written by the script; macro-F1 is within 0.1 points of
accuracy in every row).

What this shows about fixed features:

- **Hand-designed shape features help a lot.** HOG beats raw pixels by 7 points, and adding color
  gives another 3.5. On raw pixels, the kernel adds 18 points over a linear SVM, so the raw pixel
  space is far from linearly separable.
- **Raw pixels lean on color.** Without color, raw-pixel accuracy drops 12 points. The biggest drops
  are frog (−30), deer (−22), horse (−19) and airplane (−15), the classes whose average images in
  stage 1 had distinctive green, brown or blue backgrounds. HOG ignores color by construction and
  doesn't change.
- **A color histogram creates a bias, too.** On grayscale images the HOG + color model predicts
  "cat" 1,373 times out of 5,000, because a colorless histogram looks most like the low-saturation
  cat class. That is why cat accuracy appears to *rise* by 20 points in
  `output/figures/svm_grayscale_drop.png`. Grayscale images are out of distribution for the color
  histogram, so this check measures reliance on color, not general robustness.
- **The hard classes stay hard.** Every feature set confuses cat ↔ dog (about 20% of dogs are
  called cats) and bird ↔ deer. These classes differ in shape details, not in color or edge layout.
- **The SVM memorizes rather than compresses.** 88–94% of the training images end up as support
  vectors, so prediction must compare each new image with about 40k stored images. The model gets
  no compact description of the classes from these features.

Caveat: the linear raw-pixel SVM picked the smallest C in its grid (0.001). It is only a reference
row, and its accuracy (38.9%) is close to the ~39% often reported for linear classifiers on raw
CIFAR-10 pixels.

## Reproduce

Tested with Python 3.11.16 on an Apple M1 Pro (macOS). Package versions are pinned in
`requirements.txt`.

```bash
git clone https://github.com/sakura657/yanchuan-15561-hw4.git
cd yanchuan-15561-hw4
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python run_all.py          # downloads CIFAR-10 (~170 MB) on the first run; ~80 min in all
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
| `output/tables/svm_summary.{csv,md}` | chosen SVM settings, validation metrics, timings |
| `output/tables/svm_grid_search.csv` and `output/figures/svm_grid_search.png` | the full C × gamma grid |
| `output/tables/svm_per_class_accuracy.csv` and `output/figures/svm_per_class_accuracy.png` | per-class accuracy, color and grayscale |
| `output/figures/svm_confusion_matrices.png` | validation confusion matrices |
| `output/figures/svm_grayscale_drop.png` | accuracy lost per class when color is removed |
| `output/svm/results.json`, `output/svm/val_predictions_*.npz` | all retrain results; validation predictions and decision scores for later comparison with the CNN |

The sample grid uses a seeded random draw, not hand-picked images, so it shows typical images,
including hard and unusual ones. The per-class mean images and color statistics show how much a
model could get from color and position alone. That matters for the SVM on raw pixels.

## Layout

```
src/config.py        paths, seed, class names, expected dataset sizes
src/data.py          loading, stratified split, validation, normalization stats
src/prepare_data.py  builds and verifies the split files
src/inspect_data.py  class distribution, sample grid, per-class color statistics
src/features.py      raw-pixel, HOG and color-histogram features; per-block scaling + PCA
src/svm_baseline.py  RBF/linear SVM tuning on validation, grayscale check, figures
tests/               split reproducibility/leakage tests and feature tests
run_all.py           runs every step in order
```
