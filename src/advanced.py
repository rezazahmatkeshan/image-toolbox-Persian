from __future__ import annotations

import numpy as np


def gamma_correction(img: np.ndarray, gamma: float = 1.0) -> np.ndarray:
    """Non-linear brightness adjustment:

        out = 255 * (in / 255) ** gamma

    gamma < 1 : brightens midtones
    gamma > 1 : darkens midtones
    gamma = 1 : no change
    """
    if gamma <= 0:
        raise ValueError("gamma must be > 0")
    x = img.astype(np.float64) / 255.0
    y = np.power(x, gamma) * 255.0
    return np.clip(np.round(y), 0, 255).astype(img.dtype)


def histogram_equalization(gray: np.ndarray) -> np.ndarray:
    """Global histogram equalization from scratch (grayscale only).

        cdf = cumulative sum of histogram
        cdf_min = first non-zero cdf value
        new_val = round( (cdf - cdf_min) / (N - cdf_min) * 255 )
    """
    if gray.ndim != 2:
        raise ValueError("histogram_equalization expects a grayscale (H,W) image")

    hist = np.bincount(gray.ravel(), minlength=256).astype(np.float64)
    cdf = np.cumsum(hist)
    cdf_min = cdf[cdf > 0].min()
    N = gray.size

    if N == cdf_min:
        # flat image; nothing to equalize
        return gray.copy()

    lut = np.round((cdf - cdf_min) / (N - cdf_min) * 255.0)
    lut = np.clip(lut, 0, 255).astype(np.uint8)
    return lut[gray]


def median_filter(img: np.ndarray) -> np.ndarray:
    """3x3 median filter from scratch (replicate padding).

    Good for removing salt-and-pepper noise while preserving edges.
    Works for grayscale (H,W) or color (H,W,C).
    """
    def _median_gray(g: np.ndarray) -> np.ndarray:
        p = np.pad(g, 1, mode="edge")
        H, W = g.shape
        # stack 9 shifted views -> shape (9, H, W)
        stack = np.stack([
            p[0:H,     0:W],     p[0:H,     1:W + 1], p[0:H,     2:W + 2],
            p[1:H + 1, 0:W],     p[1:H + 1, 1:W + 1], p[1:H + 1, 2:W + 2],
            p[2:H + 2, 0:W],     p[2:H + 2, 1:W + 1], p[2:H + 2, 2:W + 2],
        ], axis=0)
        return np.median(stack, axis=0).astype(g.dtype)

    if img.ndim == 3:
        chans = [_median_gray(img[..., c]) for c in range(img.shape[2])]
        return np.stack(chans, axis=-1)
    return _median_gray(img)