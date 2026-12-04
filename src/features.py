"""Hand-designed image features for the SVM baseline.

Three feature sets, each a fixed (not learned) function of the image:

* ``raw``       flattened RGB pixels
* ``hog``       histograms of oriented gradients on the grayscale image (shape)
* ``hog_color`` HOG plus a joint HSV color histogram (shape + color)

Each set is then reduced by ``FeaturePipeline``: standardize, then PCA. Both
steps are fitted on the 45k training images only. Extracted features are cached
in ``data/features/`` (git-ignored) because HOG takes about a minute to compute.
"""

import numpy as np
from joblib import Parallel, delayed
from skimage.color import rgb2gray, rgb2hsv
from skimage.feature import hog
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

from config import DATA_DIR, SEED

FEATURE_DIR = DATA_DIR / "features"

HOG_PARAMS = {
    "orientations": 9,
    "pixels_per_cell": (4, 4),   # 8x8 cells on a 32x32 image
    "cells_per_block": (2, 2),
    "block_norm": "L2-Hys",
}
HSV_BINS = (8, 4, 4)             # hue, saturation, value
PCA_DIMS = {"raw": 100, "hog": 200, "color": None}
N_JOBS = 8


def to_grayscale_rgb(x):
    """Remove color but keep the 3-channel uint8 format.

    Used for the color-shortcut check: every feature extractor still runs
    unchanged, but no hue or saturation information remains.

    Args:
        x: ``uint8`` images of shape ``(N, 32, 32, 3)``.

    Returns:
        ``uint8`` images of the same shape with R = G = B = luminance.
    """
    gray = np.round(rgb2gray(x) * 255).astype(np.uint8)
    return np.repeat(gray[..., None], 3, axis=-1)


def raw_pixels(x):
    """Flatten images to ``(N, 3072)`` floats in [0, 1].

    Args:
        x: ``uint8`` images of shape ``(N, 32, 32, 3)``.

    Returns:
        ``float32`` array of shape ``(N, 3072)``.
    """
    return x.reshape(len(x), -1).astype(np.float32) / 255.0


def _hog_one(img):
    return hog(rgb2gray(img), feature_vector=True, **HOG_PARAMS).astype(np.float32)


def hog_features(x, n_jobs=N_JOBS):
    """HOG descriptor of each image's grayscale version.

    With 4x4-pixel cells and 2x2-cell blocks a 32x32 image gives 7 x 7 blocks
    x 4 cells x 9 orientations = 1,764 values.

    Args:
        x: ``uint8`` images of shape ``(N, 32, 32, 3)``.
        n_jobs: Parallel workers.

    Returns:
        ``float32`` array of shape ``(N, 1764)``.
    """
    rows = Parallel(n_jobs=n_jobs, batch_size=512)(delayed(_hog_one)(img) for img in x)
    return np.stack(rows)


def color_histogram(x):
    """Normalized joint HSV histogram of each image (no spatial information).

    Args:
        x: ``uint8`` images of shape ``(N, 32, 32, 3)``.

    Returns:
        ``float32`` array of shape ``(N, 8 * 4 * 4)``; each row sums to 1.
    """
    hsv = rgb2hsv(x)  # floats in [0, 1]
    bins = np.array(HSV_BINS)
    idx = np.minimum((hsv * bins).astype(np.int64), bins - 1)
    flat = (idx[..., 0] * bins[1] + idx[..., 1]) * bins[2] + idx[..., 2]
    flat = flat.reshape(len(x), -1)
    n_bins = int(np.prod(bins))
    hist = np.stack([np.bincount(row, minlength=n_bins) for row in flat]).astype(np.float32)
    return hist / flat.shape[1]


EXTRACTORS = {"raw": raw_pixels, "hog": hog_features, "color": color_histogram}
FEATURE_SETS = {"raw": ["raw"], "hog": ["hog"], "hog_color": ["hog", "color"]}


def extract(block, x, cache_name=None):
    """Compute one feature block, using the on-disk cache when available.

    Args:
        block: One of ``EXTRACTORS``.
        x: ``uint8`` images.
        cache_name: File stem for the cache (e.g. ``"train"``), or ``None`` to skip caching.

    Returns:
        ``float32`` feature array.
    """
    if cache_name is None:
        return EXTRACTORS[block](x)
    path = FEATURE_DIR / f"{block}_{cache_name}.npy"
    if path.exists():
        feats = np.load(path)
        if len(feats) == len(x):
            return feats
    FEATURE_DIR.mkdir(parents=True, exist_ok=True)
    feats = EXTRACTORS[block](x)
    np.save(path, feats)
    return feats


class FeaturePipeline:
    """Standardize and PCA-reduce each feature block, then concatenate.

    Each block gets its own scaler and PCA, so the 128 color bins are not
    swamped by the 1,764 HOG values when both are combined. All statistics come
    from the data passed to ``fit`` (the 45k training images).

    Args:
        feature_set: Key of ``FEATURE_SETS``.
        seed: Random state for PCA.
    """

    def __init__(self, feature_set, seed=SEED):
        self.feature_set = feature_set
        self.blocks = FEATURE_SETS[feature_set]
        self.seed = seed
        self.steps = {}

    def fit_transform(self, x, cache_name=None):
        """Fit the scaler/PCA of every block on ``x`` and return the features.

        Args:
            x: ``uint8`` training images.
            cache_name: Cache file stem for the raw block features.

        Returns:
            ``float32`` array of shape ``(N, n_dims)``.
        """
        parts = []
        for block in self.blocks:
            feats = extract(block, x, cache_name)
            scaler = StandardScaler().fit(feats)
            z = scaler.transform(feats)
            pca = None
            if PCA_DIMS[block]:
                pca = PCA(PCA_DIMS[block], svd_solver="randomized", random_state=self.seed).fit(z)
                z = pca.transform(z)
            self.steps[block] = (scaler, pca)
            parts.append(z.astype(np.float32))
        return np.hstack(parts)

    def transform(self, x, cache_name=None):
        """Apply the fitted transforms to new images.

        Args:
            x: ``uint8`` images.
            cache_name: Cache file stem for the raw block features.

        Returns:
            ``float32`` array of shape ``(N, n_dims)``.
        """
        parts = []
        for block in self.blocks:
            scaler, pca = self.steps[block]
            z = scaler.transform(extract(block, x, cache_name))
            if pca is not None:
                z = pca.transform(z)
            parts.append(z.astype(np.float32))
        return np.hstack(parts)

    def explained_variance(self):
        """Share of standardized variance kept by each block's PCA.

        Returns:
            Dict mapping block name to a float in [0, 1], or ``None`` without PCA.
        """
        return {
            block: (float(pca.explained_variance_ratio_.sum()) if pca is not None else None)
            for block, (_, pca) in self.steps.items()
        }
