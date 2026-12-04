# CIFAR-10: hand-built features vs. learned representations (15.561 HW4)

This project compares a traditional machine learning baseline (an SVM) with a convolutional
neural network (CNN) on CIFAR-10. Accuracy is only part of the comparison. The main question is
what learned visual representations add over fixed features, and where they still fail.

**Status:** stages 1–3 (data, SVM baseline, CNN) are done. Stage 4 (limitations: robustness,
calibration, failure cases; then the one final test-set evaluation) is next. The test set has not
been used yet; every number below is on the 5,000-image validation set.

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

Prediction rule: every reported SVM metric predicts the class with the highest one-vs-rest decision
score (`svm_predict` in `src/svm_baseline.py`, the same as `SVC(break_ties=True)`). sklearn's default
`predict` uses one-vs-one votes and resolves tied votes by class order, which changes about 2% of
predictions and accuracy by up to 0.4 points. The tuning grid ranked settings with the default
`predict`, which can only affect which of near-equal settings was chosen.

Caveat: the linear raw-pixel SVM picked the smallest C in its grid (0.001). It is only a reference
row, and its accuracy (38.9%) is close to the ~39% often reported for linear classifiers on raw
CIFAR-10 pixels.

## Stage 3: CNN and learned representations

**Model (`src/cnn_model.py`).** A narrow ResNet: a 3×3 stem, then four stages of two residual
blocks (32 → 64 → 128 → 256 channels, 32×32 → 4×4 pixels), global average pooling and a linear
classifier. 2.80M parameters.

**Training (`src/train_cnn.py`, `src/cnn_experiments.py`).** SGD with Nesterov momentum 0.9,
batch 128, one-cycle learning rate, 40 epochs, random-crop (4-pixel padding) and horizontal-flip
augmentation done on the GPU. Inputs are normalized with the stage 1 training-set statistics.
No label smoothing, so stage 4 can measure calibration honestly. A 3 × 2 sweep of learning rate
{0.05, 0.1, 0.2} × weight decay {5e-4, 1e-3} (15 epochs each) picked lr 0.1, wd 5e-4. All six
settings landed between 90.6% and 91.4%, so the recipe isn't sensitive to them
(`output/tables/cnn_sweep.csv`). The reported model is always the final epoch; validation never
picks an epoch. One run takes about 14 minutes on the M1 Pro's GPU (MPS).

MPS training isn't bit-for-bit deterministic, so the main model was trained with 3 seeds
(561, 562, 563).

### Results (validation set)

| Model | Val accuracy | Clean train accuracy | Train − val gap | On grayscale images |
|---|---|---|---|---|
| CNN, 3 seeds (mean ± sd) | **93.2% ± 0.1** | 99.3% | 6.1 pp | 87.7% |
| CNN without augmentation (seed 561) | 88.0% | 100.0% | 12.0 pp | 83.1% |
| Best SVM (HOG + color), for reference | 67.1% | — | — | 57.6% |

Source: `output/tables/cnn_runs.csv`. "Clean train accuracy" is measured on the 45k training images
without augmentation.

**Linear probes (experiment D).** A linear SVM trained on the pooled output of each ResNet stage
(seed 561 model; same protocol as the stage 2 linear SVMs, C chosen on validation):

| Representation | Dims | Linear SVM accuracy |
|---|---|---|
| Raw pixels (stage 2) | 3,072 → 100 | 38.9% |
| HOG + color (stage 2) | 328 | 55.9% |
| CNN stage 1 | 32 | 51.0% |
| CNN stage 2 | 64 | 68.8% |
| CNN stage 3 | 128 | 88.4% |
| CNN stage 4 (penultimate) | 256 | 93.2% |

Stage 4 probe accuracy stays between 93.1% and 93.2% for every C from 1e-4 to 10, so the choice of
C doesn't matter (`output/tables/cnn_linear_probes.csv`).

**Data efficiency (experiment C).** The same nested, stratified subsets for both models. Each CNN
run gets the same number of optimizer steps as a 40-epoch run on 45k images. The SVM's feature
pipeline is fitted on the subset alone, and it reuses the stage 2 settings without re-tuning.

| Training images | 1,000 | 5,000 | 15,000 | 45,000 |
|---|---|---|---|---|
| CNN | 54.9% | 80.5% | 89.9% | 93.1% |
| SVM on HOG + color | 45.2% | 55.2% | 62.0% | 67.1% |

Source: `output/tables/data_efficiency.csv`.

What this shows about learned representations:

- **Benefit: features that make classes separable.** The 64-dimensional output of stage 2, halfway
  through the network, already supports a *linear* classifier at 68.8%. That beats the best
  *kernel* SVM on hand-designed features (67.1%). By the last stage a linear classifier reaches
  93.2%, the same as the network's own head, so the CNN's advantage lies in the representation, not
  in a stronger classifier. The t-SNE maps (`output/figures/tsne_features.png`) show the same thing:
  HOG + color scatters every class across the map, while the CNN features form 10 compact clusters.
- **Benefit: less reliance on color.** Removing color costs the CNN 5.5 points, compared with 12.0
  for raw pixels and 9.5 for HOG + color. Its biggest drops are deer (−12.7), frog (−11.6) and bird
  (−9.3), the classes whose backgrounds are most distinctive in color. On grayscale images the CNN
  predicts "cat" 625–650 times out of 5,000 (vs 1,373 for the HOG + color SVM), so it shows the same
  color bias, only much weaker.
- **Benefit: the CNN wins even with little data.** The stage 3 plan expected the hand-designed SVM to beat the CNN
  on small training sets. It doesn't: the CNN is ahead at every size, and with 5,000 images it beats
  the SVM trained on all 45,000 (80.5% vs 67.1%). The augmentation and many passes over the data are
  part of this, so the result applies to this training recipe.
- **Limitation: it memorizes when it can.** Without augmentation the CNN fits every training image
  (100%) and loses 5 points on validation, and its validation loss nearly doubles (0.41 vs 0.22). The
  1k-image CNN also reaches 100% training accuracy, and its validation loss is 1.75 while its
  accuracy is only 54.9%: it is confidently wrong on many images. Stage 4 will measure this
  calibration problem directly.
- **Limitation: the same hard pair.** Cat (86.7%) and dog (87.4%) are still the weakest classes, and
  cat ↔ dog is still the largest confusion (7% each way for seed 561, down from about 20% for the
  SVMs). Their clusters touch in the t-SNE map.
- **Cost.** Each CNN run needs a GPU and about 14 minutes; the best SVM fits in about 8 minutes on
  the CPU. The CNN is the slower model to train here, but it predicts without comparing each image
  to ~40k stored support vectors.

## Reproduce

Tested with Python 3.11.16 on an Apple M1 Pro (macOS). Package versions are pinned in
`requirements.txt`.

```bash
git clone https://github.com/sakura657/yanchuan-15561-hw4.git
cd yanchuan-15561-hw4
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python run_all.py          # downloads CIFAR-10 (~170 MB) on the first run; ~4 h in all
python -m pytest tests     # split, feature and CNN checks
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
| `output/tables/cnn_sweep.csv` | CNN learning-rate × weight-decay sweep |
| `output/tables/cnn_runs.{csv,md}` | main seeds and no-augmentation run: accuracy, clean train accuracy, gap, grayscale |
| `output/figures/cnn_learning_curves.png` | accuracy and validation loss per epoch, with and without augmentation |
| `output/tables/cnn_per_class_accuracy.csv`, `output/figures/cnn_vs_svm_per_class.png` | per-class accuracy, CNN vs SVMs |
| `output/figures/cnn_confusion_matrix.png` | CNN validation confusion matrix |
| `output/figures/cnn_grayscale_drop.png` | color reliance, CNN vs SVMs |
| `output/tables/cnn_linear_probes.csv`, `output/figures/cnn_linear_probes.png` | linear probes by ResNet stage |
| `output/tables/data_efficiency.csv`, `output/figures/data_efficiency.png` | accuracy vs training-set size |
| `output/figures/tsne_features.png` | t-SNE of HOG + color vs CNN features |
| `output/cnn/runs/*.json`, `output/cnn/val_predictions_*.npz` | every CNN run's config and per-epoch history; validation logits |
| `output/cnn/analysis.json` | summary numbers from the analysis script |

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
src/cnn_model.py     narrow ResNet and GPU-side crop/flip augmentation
src/train_cnn.py     one training run (also usable from the command line)
src/cnn_experiments.py  sweep, 3 seeds, no-augmentation and data-efficiency runs (resumable)
src/cnn_analysis.py  linear probes, grayscale check, t-SNE, data-efficiency and comparison figures
tests/               split, feature and CNN/augmentation tests
run_all.py           runs every step in order
```
