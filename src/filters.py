"""Simple filters from scratch: 3x3 mean and Sobel.

Convolution is implemented by explicit index shifting, not cv2.filter2D.
"""
from __future__ import annotations

import numpy as np


# --- kernel definitions ---

MEAN_3X3 = np.array([
    [1, 1, 1],
    [1, 1, 1],
    [1, 1, 1],
], dtype=np.float64) / 9.0

SOBEL_X = np.array([
    [-1, 0, 1],
    [-2, 0, 2],
    [-1, 0, 1],
], dtype=np.float64)

SOBEL_Y = np.array([
    [-1, -2, -1],
    [ 0,  0,  0],
    [ 1,  2,  1],
], dtype=np.float64)


# --- helpers ---

def _pad_replicate(img: np.ndarray, pad: int = 1) -> np.ndarray:
    """Replicate-padding for a 2D array (edge pixels duplicated)."""
    return np.pad(img, pad_width=pad, mode="edge")


def _convolve2d_gray(img: np.ndarray, kernel: np.ndarray) -> np.ndarray:
    """2D convolution on a grayscale image with replicate padding.

    out[y, x] = sum_{i,j} kernel[i, j] * img_pad[y+i, x+j]
    Using direct summation over the 3x3 window (unrolled) for clarity
    and vectorization speed.
    """
    kh, kw = kernel.shape
    assert kh == kw == 3
    p = _pad_replicate(img.astype(np.float64), 1)
    H, W = img.shape

    # 9 shifted views, each of shape (H, W)
    out = (
        kernel[0, 0] * p[0:H,     0:W]     +
        kernel[0, 1] * p[0:H,     1:W + 1] +
        kernel[0, 2] * p[0:H,     2:W + 2] +
        kernel[1, 0] * p[1:H + 1, 0:W]     +
        kernel[1, 1] * p[1:H + 1, 1:W + 1] +
        kernel[1, 2] * p[1:H + 1, 2:W + 2] +
        kernel[2, 0] * p[2:H + 2, 0:W]     +
        kernel[2, 1] * p[2:H + 2, 1:W + 1] +
        kernel[2, 2] * p[2:H + 2, 2:W + 2]
    )
    return out


def _convolve2d_color(img: np.ndarray, kernel: np.ndarray) -> np.ndarray:
    """Apply 2D convolution to each channel of a color image."""
    channels = [
        _convolve2d_gray(img[..., c], kernel) for c in range(img.shape[2])
    ]
    return np.stack(channels, axis=-1)


# --- public filters ---

def mean_filter(img: np.ndarray) -> np.ndarray:
    """3x3 mean (box) filter. Works on gray or color.

    Output dtype matches input; clipped to valid range.
    """
    if img.ndim == 3:
        out = _convolve2d_color(img, MEAN_3X3)
    else:
        out = _convolve2d_gray(img, MEAN_3X3)

    if img.dtype == np.uint8:
        return np.clip(np.round(out), 0, 255).astype(np.uint8)
    return out.astype(img.dtype)


def sobel_gradients(img: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return (Gx, Gy) for a grayscale image. Values are float64.

    For color input, the image is first converted to grayscale.
    """
    if img.ndim == 3:
        from src.color_space import bgr_to_gray
        img = bgr_to_gray(img)
    gx = _convolve2d_gray(img, SOBEL_X)
    gy = _convolve2d_gray(img, SOBEL_Y)
    return gx, gy


def sobel_magnitude(img: np.ndarray, normalize: bool = True) -> np.ndarray:
    """Sobel gradient magnitude:

        mag = sqrt(Gx^2 + Gy^2)

    If normalize=True, scale to 0..255 as uint8 for visualization.
    Otherwise return float64 raw magnitude.
    """
    gx, gy = sobel_gradients(img)
    mag = np.sqrt(gx ** 2 + gy ** 2)
    if not normalize:
        return mag
    # Normalize using max; if image is flat (max=0), return zeros
    m = mag.max()
    if m == 0:
        return np.zeros_like(mag, dtype=np.uint8)
    scaled = mag / m * 255.0
    return np.clip(np.round(scaled), 0, 255).astype(np.uint8)


def sobel_x_vis(img: np.ndarray) -> np.ndarray:
    """Gx as uint8 visualization (shift+scale to 0..255)."""
    gx, _ = sobel_gradients(img)
    return _signed_to_uint8(gx)


def sobel_y_vis(img: np.ndarray) -> np.ndarray:
    """Gy as uint8 visualization."""
    _, gy = sobel_gradients(img)
    return _signed_to_uint8(gy)


def _signed_to_uint8(arr: np.ndarray) -> np.ndarray:
    """Map a signed array (about -1020..1020) into 0..255 by linear rescale."""
    m = np.max(np.abs(arr))
    if m == 0:
        return np.zeros_like(arr, dtype=np.uint8)
    scaled = (arr / m) * 127.5 + 127.5
    return np.clip(np.round(scaled), 0, 255).astype(np.uint8)