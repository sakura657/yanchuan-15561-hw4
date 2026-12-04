# CIFAR-10: hand-built features vs. learned representations (15.561 HW4)

This project compares a traditional machine learning baseline (an SVM) with a convolutional
neural network (CNN) on CIFAR-10. Accuracy is only part of the comparison. The main question is
what learned visual representations add over fixed features, and where they still fail.

**Status:** all four stages are done. Stages 1–3 and stage 4 part 1 use only the 5,000-image
validation set. The 10,000 test images were used once, at the end, on frozen models (stage 4
part 2).

**Webpage:** https://sakura657.github.io/yanchuan-15561-hw4/ presents the results as four
questions: whether machine learning is needed at all (compared with non-AI approaches), how much
better the CNN is than the SVM, what it learns that hand-designed features don't, and where it
fails. `src/build_site.py` generates it (`docs/index.html`) from the files in `output/`.
Every number on the page is read from those files; none is typed by hand. To rebuild only the
page: `python src/build_site.py`.

## Final results (official test set)

| Model | Validation | Test [95% bootstrap CI] |
|---|---|---|
| Linear SVM, raw pixels | 38.9% | 39.5% [38.5, 40.5] |
| Linear SVM, HOG + color | 55.9% | 54.8% [53.7, 55.7] |
| RBF SVM, raw pixels | 56.8% | 56.1% [55.1, 57.1] |
| RBF SVM, HOG | 63.7% | 63.6% [62.6, 64.6] |
| RBF SVM, HOG + color (best SVM) | 67.1% | 66.9% [66.0, 67.8] |
| CNN without augmentation | 88.0% | 86.4% [85.7, 87.1] |
| **CNN, 3 seeds** | 93.2% ± 0.1 | **92.8% ± 0.2** (92.6, 92.8, 93.0) |

The CNN beats the best SVM by **25.9 points** on the same test images (paired bootstrap 95% CI
25.0 to 26.7). Every model's test accuracy is within 2 points of its validation accuracy, so the
validation results in the sections below carry over. Source: `output/tables/test_summary.csv`,
`output/final/test_results.json`.

In one sentence: learned features are far more accurate and more invariant to shifts, rotations,
occlusion and lighting, but on CIFAR-10 they are *less* robust than raw pixels to noise and blur,
and they stay confident while they fail.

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

## Stage 4: limitations and final evaluation

### Part 1: where the models break (validation set, `src/limitations.py`)

**Robustness.** Seven corruptions at three severities (`src/corruptions.py`), seeded so every
model sees exactly the same images. Levels 1–2 are roughly in the range of the common CIFAR-10-C
benchmark, and level 3 goes beyond it. Accuracy at the strongest level, **on the test set**
(validation gives the same picture within about 1.5 points):

| Corruption (level 3) | CNN (3 seeds) | CNN, no aug. | HOG + color SVM | HOG SVM | Raw-pixel SVM |
|---|---|---|---|---|---|
| none (clean) | 92.8% | 86.4% | 66.9% | 63.6% | 56.1% |
| Gaussian noise σ = 0.16 | 13.7% | 20.0% | 18.8% | 15.4% | **55.3%** |
| Gaussian blur σ = 1.5 px | 20.8% | 28.9% | 40.7% | 34.6% | **53.4%** |
| Contrast × 0.3 | **73.4%** | 65.9% | 62.2% | 63.7% | 24.3% |
| Brightness + 0.3 | **88.0%** | 81.4% | 59.5% | 60.1% | 29.7% |
| Shift 6 px | **86.0%** | 70.3% | 35.4% | 29.1% | 34.9% |
| Rotation 30° | **60.6%** | 52.8% | 33.4% | 28.7% | 40.8% |
| 14-px gray occluder | **70.3%** | 60.8% | 44.7% | 40.2% | 47.0% |

Source: `output/tables/robustness_test.csv` and `robustness_val.csv`; figures
`output/figures/robustness_{accuracy,retention}_{val,test}.png` and `corruption_examples.png`.

- **Geometric and lighting changes: the CNN wins clearly.** A 6-pixel shift costs the CNN 7 points
  and the SVMs 21–35. Augmentation is part of that: the CNN trained without it loses 16 points on
  the same shift. Rotation was never in the augmentation, and the CNN loses 32 points at 30°, but
  it still stays above every SVM.
- **Contrast and brightness: hand-designed normalization works too.** HOG normalizes local
  contrast by construction and barely moves (63.6% → 63.7%). The raw-pixel SVM collapses (56.1% →
  24.3%), because its features are the pixel values themselves.
- **Noise and blur: the learned features break first.** The CNN falls from 91.2% to 39.5% when
  blur goes from σ = 0.5 to 1 px, and to 13.7% (near chance) under strong noise. The raw-pixel
  SVM hardly changes, because its PCA keeps only smooth, large-scale components and so filters
  out pixel noise and fine detail. HOG, built on fine edges, fails like the CNN. So the CNN's
  accuracy depends on high-frequency detail that noise destroys and blur removes.
- **Augmentation trades one robustness for another.** The CNN trained *without* augmentation is
  worse almost everywhere, but more robust to noise (50.7% vs 34.4% at σ = 0.08 on test) and
  blur. Crop-and-flip training raised shift invariance and, apparently, reliance on fine detail.
- **Averaged over all corruptions at level 3,** the raw-pixel SVM keeps the largest share of its
  clean accuracy (73% vs 64% for the CNN, test), but the CNN still has the highest accuracy under
  5 of the 7 corruptions.

**Calibration (CNN).** On clean images the CNN is mildly overconfident: 96.1% mean confidence at
92.6% accuracy (seed 561, test; ECE 3.5%). Dividing the logits by a temperature fitted on
validation (T = 1.40) brings test ECE down to 1.0% (all three seeds: 0.8–1.1%) without changing
any prediction. The 1k-image CNN is badly overconfident: 80.4% confidence at 54.5% accuracy
(test ECE 25.9%, 4.2% after its own temperature T = 2.04). Under corruption the problem grows. With
strong noise the CNN is right 13.5% of the time and still reports 79% average confidence
(validation, `output/figures/cnn_confidence_vs_accuracy_val.png`). A temperature fitted on clean
data doesn't fix that. Source: `output/tables/calibration_{val,test}.csv`,
`output/figures/reliability_{val,test}.png`.

**Failure cases (seed-561 CNN vs HOG + color SVM, validation).**

| | SVM right | SVM wrong |
|---|---|---|
| CNN right | 3,257 | 1,400 |
| CNN wrong | 100 | 243 |

The CNN fixes 1,400 of the SVM's errors and adds only 100 of its own. Its most common mistakes are
dog → cat (37) and cat → dog (33), then bird → airplane (14). Its 20 most confident mistakes all
have at least 99.5% confidence. Some are understandable (a cat on a pink blanket called a dog), and
some are not (a spotted horse called a dog, at near-certainty). Grad-CAM, computed from the 8×8
stage 3 maps, is coarse and mixed. For some correct predictions it covers the object (the car, the
horse, the cat). For others it lands on part of the object or on nearby background (the ship's sky
and water). In several images the SVM gets right but the CNN gets wrong, the evidence is context:
a ship called "airplane" lights up sky, and an airplane called "truck" lights up the striped ground.
Treat this as a qualitative illustration, not proof of what the network "looks at". See
`output/figures/cnn_most_confident_errors.png`, `cnn_gradcam_correct.png` and
`svm_right_cnn_wrong.png`.

### Part 2: one-time test evaluation (`src/freeze_models.py`, `src/final_eval.py`)

1. `freeze_models.py` refits the models earlier stages scored but did not save (the three linear
   SVMs and the 1k/5k/15k SVMs). It checks that each reproduces its recorded validation accuracy
   exactly, then writes `output/final/frozen_manifest.json`, the SHA-256 of all 17 model files plus
   the temperatures. The freeze was committed (484b85c) before any test result existed.
2. `final_eval.py` is the only script that reads the test images. It stops if any model file no
   longer matches the manifest, and it refuses to run a second time unless given `--rerun`. A
   `--rerun` was made once, only to fix two figure labels, and reproduced every test number
   exactly.

The data-efficiency gap also holds on test (`output/figures/data_efficiency_test.png`):

| Training images | 1,000 | 5,000 | 15,000 | 45,000 |
|---|---|---|---|---|
| CNN | 54.5% | 80.1% | 89.0% | 92.6% |
| SVM on HOG + color | 44.4% | 55.2% | 62.2% | 66.9% |

Per-class test accuracy (`output/tables/test_per_class_accuracy.csv`): the CNN's weakest classes are
cat (83.9%) and dog (87.8%); the best SVM's are cat (48.1%) and bird (53.0%).

Model files are not committed (`models/` is git-ignored), so the manifest certifies this machine's
run. A full rerun from scratch retrains the CNNs, which isn't bit-for-bit deterministic on MPS, so
`run_all.py` re-freezes (`--force`) and re-evaluates (`--rerun`). Expect CNN numbers within a few
tenths of a point of the ones above.

## Comparison with non-AI approaches

Added after the main test evaluation, to compare the trained models with doing the job without AI.

1. **Hand-written rules** (`src/rule_baseline.py`). Nine if-then rules on seven simple image
   statistics (blueness of the top and bottom thirds, brightness, greenness, saturation, edge
   density, center-vs-border contrast), with round-number thresholds set by hand from the
   per-class medians on the training images (`--stats` prints them). Nothing is searched or
   fitted. The rules were written once: 22.4% on training, 21.7%
   on validation. They were committed (`5bb7327`) before the one-time test run, which refuses to
   run on uncommitted rules or to overwrite its result without `--rerun`.
2. **People labeling by hand**: published results on the same 10,000 test images, recorded with
   citations in `data/human_benchmarks.json`. Ho-Phuoc (2018) reports 93.91% ± 1.52 (60 students,
   6 per image, no time limit). CIFAR-10H (Peterson et al., 2019) reports 15-minute sessions of
   200 images paid $1.50; neither study reports time per image, so `src/non_ai_comparison.py`
   derives an upper bound of 4.5 s per image, about 12.5 hours and $75 for 10,000 images.
3. **Timing** (`src/time_models.py`): each approach classifies the 10,000 test images on this
   laptop; the script stops if any model's accuracy differs from its recorded test score.

| Approach | Test accuracy | Time for 10,000 images |
|---|---|---|
| Random guessing | 10.0% | |
| Hand-written rules | 22.0% | 0.2 s |
| SVM, HOG + color | 66.9% | 15 s (with feature extraction) |
| CNN (3 seeds) | 92.8% | 1.1 s (Apple GPU) |
| People (published) | 93.9% ± 1.5 | about 12.5 h (estimate) |

## Reproduce

Tested with Python 3.11.16 on an Apple M1 Pro (macOS). Package versions are pinned in
`requirements.txt`.

```bash
git clone https://github.com/sakura657/yanchuan-15561-hw4.git
cd yanchuan-15561-hw4
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python run_all.py          # downloads CIFAR-10 (~170 MB) on the first run; ~5 h in all
python -m pytest tests     # split, feature, CNN, corruption, evaluation and webpage checks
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
| `output/tables/robustness_{val,test}.csv`, `robustness_summary_{val,test}.csv` | accuracy and retention for every model × corruption × severity |
| `output/figures/robustness_{accuracy,retention}_{val,test}.png`, `corruption_examples.png` | robustness small multiples; what each corruption looks like |
| `output/tables/calibration_{val,test}.csv`, `output/figures/reliability_{val,test}.png` | ECE, NLL, confidence before/after temperature scaling |
| `output/tables/cnn_confidence_under_corruption_val.csv`, `output/figures/cnn_confidence_vs_accuracy_val.png` | CNN confidence vs accuracy under corruption |
| `output/tables/agreement_cnn_vs_svm_val.csv`, `output/figures/cnn_most_confident_errors.png`, `cnn_gradcam_correct.png`, `svm_right_cnn_wrong.png` | failure cases with Grad-CAM |
| `output/limitations/` | temperatures fitted on validation, part 1 summary |
| `output/final/frozen_manifest.json` | SHA-256 of every frozen model file |
| `output/final/test_results.json`, `output/tables/test_*.csv`, `data_efficiency_test.csv` | the one-time test evaluation |
| `output/figures/test_accuracy.png`, `test_confusion_matrices.png`, `data_efficiency_test.png` | test-set figures |
| `output/rules/results.json`, `output/final/rule_baseline_test.json` | rule baseline: accuracy, per-class accuracy, how often and how well each rule fires |
| `output/final/timing.json` | time for each approach to classify the 10,000 test images |
| `output/final/non_ai_comparison.json`, `output/tables/non_ai_comparison.csv`, `output/figures/non_ai_comparison.png` | rules and people vs the models |
| `docs/index.html`, `docs/figures/` | the webpage and the 12 figures it shows (copied from `output/figures/`) |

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
src/corruptions.py   seeded corruption suite (7 types × 3 severities)
src/limitations.py   robustness, calibration, Grad-CAM and failure cases on validation
src/freeze_models.py refits unsaved models, writes the SHA-256 manifest
src/final_eval.py    the one-time test-set evaluation (checks the manifest first)
src/rule_baseline.py hand-written rule classifier (non-AI baseline)
src/time_models.py   times each approach on the 10,000 test images
src/non_ai_comparison.py  rules and published human results vs the models
src/build_site.py    generates the webpage in docs/ from the saved results
docs/                the webpage served by GitHub Pages
tests/               split, feature, CNN, corruption, evaluation, rule and webpage tests
data/human_benchmarks.json  cited human labeling results
run_all.py           runs every step in order
```
