"""Seeded image corruptions for the robustness study (stage 4).

Every function takes and returns ``uint8`` images of shape ``(N, 32, 32, 3)``.
``corrupt(x, name, level)`` applies corruption ``name`` at severity ``level``
(1-3; level 0 returns the images unchanged). Random choices (noise, shift
direction, rotation sign, occluder position) come from a generator seeded by
``(seed, corruption, level)``, so every model sees exactly the same images and
re-running gives identical results.
"""

import numpy as np
from scipy import ndimage

from config import SEED

CORRUPTIONS = {
    # name: (severities for levels 1, 2, 3, unit shown in figures)
    "gaussian_noise": ([0.04, 0.08, 0.16], "sigma"),
    "gaussian_blur": ([0.5, 1.0, 1.5], "sigma px"),
    "low_contrast": ([0.7, 0.5, 0.3], "contrast factor"),
    "brightness": ([0.1, 0.2, 0.3], "added brightness"),
    "translation": ([2, 4, 6], "px shift"),
    "rotation": ([10, 20, 30], "degrees"),
    "occlusion": ([6, 10, 14], "px square"),
}
LABELS = {
    "gaussian_noise": "Gaussian noise", "gaussian_blur": "Gaussian blur",
    "low_contrast": "Low contrast", "brightness": "Brightness", "translation": "Translation",
    "rotation": "Rotation", "occlusion": "Occlusion",
}
LEVELS = [1, 2, 3]


def _to_float(x):
    return x.astype(np.float32) / 255.0


def _to_uint8(x):
    return np.round(np.clip(x, 0.0, 1.0) * 255.0).astype(np.uint8)


def gaussian_noise(x, sigma, rng):
    """Add independent Gaussian noise (in [0, 1] units) to every pixel and channel."""
    return _to_uint8(_to_float(x) + rng.normal(0.0, sigma, size=x.shape).astype(np.float32))


def gaussian_blur(x, sigma, rng=None):
    """Blur each image spatially (not across images or channels)."""
    return _to_uint8(ndimage.gaussian_filter(_to_float(x), sigma=(0, sigma, sigma, 0)))


def low_contrast(x, factor, rng=None):
    """Pull every pixel toward the image's own mean color: ``mean + factor * (x - mean)``."""
    f = _to_float(x)
    mean = f.mean(axis=(1, 2, 3), keepdims=True)
    return _to_uint8(mean + factor * (f - mean))


def brightness(x, delta, rng=None):
    """Add a constant to every pixel (clipped at white)."""
    return _to_uint8(_to_float(x) + delta)


def translation(x, px, rng):
    """Shift each image ``px`` pixels in a random one of 8 directions; edges are replicated."""
    dirs = np.array([(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)])
    choice = dirs[rng.integers(0, len(dirs), size=len(x))] * px
    padded = np.pad(x, ((0, 0), (px, px), (px, px), (0, 0)), mode="edge")
    out = np.empty_like(x)
    h, w = x.shape[1:3]
    for i, (dy, dx) in enumerate(choice):
        out[i] = padded[i, px - dy:px - dy + h, px - dx:px - dx + w]
    return out


def rotation(x, degrees, rng):
    """Rotate each image by +/- ``degrees`` (random sign) about its center; edges replicated."""
    sign = rng.choice([-1, 1], size=len(x))
    out = np.empty_like(x)
    for s in (-1, 1):
        m = sign == s
        if m.any():
            rot = ndimage.rotate(x[m].astype(np.float32), s * degrees, axes=(2, 1),
                                 reshape=False, order=1, mode="nearest")
            out[m] = np.round(np.clip(rot, 0, 255)).astype(np.uint8)
    return out


def occlusion(x, size, rng):
    """Paint a mid-gray square of side ``size`` at a random position inside each image."""
    out = x.copy()
    h, w = x.shape[1:3]
    ys = rng.integers(0, h - size + 1, size=len(x))
    xs = rng.integers(0, w - size + 1, size=len(x))
    for i, (y0, x0) in enumerate(zip(ys, xs)):
        out[i, y0:y0 + size, x0:x0 + size] = 128
    return out


FUNCS = {
    "gaussian_noise": gaussian_noise, "gaussian_blur": gaussian_blur,
    "low_contrast": low_contrast, "brightness": brightness, "translation": translation,
    "rotation": rotation, "occlusion": occlusion,
}


def corrupt(x, name, level, seed=SEED):
    """Apply corruption ``name`` at severity ``level`` (0 = no change).

    Args:
        x: ``uint8`` images of shape ``(N, 32, 32, 3)``.
        name: Key of ``CORRUPTIONS``.
        level: 0, 1, 2 or 3.
        seed: Base seed; combined with the corruption and level.

    Returns:
        Corrupted ``uint8`` images of the same shape.
    """
    if level == 0:
        return x.copy()
    severity = CORRUPTIONS[name][0][level - 1]
    rng = np.random.default_rng([seed, list(CORRUPTIONS).index(name), level])
    return FUNCS[name](x, severity, rng)


def all_conditions():
    """List of ``(name, level)`` pairs: every corruption at levels 1-3."""
    return [(name, level) for name in CORRUPTIONS for level in LEVELS]
