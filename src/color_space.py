"""Color space conversions from scratch: RGB->Gray (weighted) and RGB->HSV.

Input images are assumed in BGR order (as loaded by OpenCV).
"""

from __future__ import annotations
import numpy as np


def bgr_to_rgb(img: np.ndarray) -> np.ndarray:
    """Convert BGR to RGB by reversing channels."""
    if img.ndim != 3 or img.shape[2] != 3:
        raise ValueError("Expected 3-channel BGR image")
    return img[..., ::-1].copy()


def rgb_to_gray(rgb: np.ndarray) -> np.ndarray:
    """Standard weighted grayscale conversion.

        Y = 0.299*R + 0.587*G + 0.114*B

    Input: (H,W,3) RGB (uint8 or float)
    Output: (H,W) uint8 (if input uint8) or float64 otherwise
    """
    if rgb.ndim != 3 or rgb.shape[2] != 3:
        raise ValueError("Expected 3-channel RGB image")
    r = rgb[..., 0].astype(np.float64)
    g = rgb[..., 1].astype(np.float64)
    b = rgb[..., 2].astype(np.float64)
    y = 0.299 * r + 0.587 * g + 0.114 * b
    if rgb.dtype == np.uint8:
        return np.clip(np.round(y), 0, 255).astype(np.uint8)
    return y


def bgr_to_gray(img: np.ndarray) -> np.ndarray:
    """Convenience: BGR -> Gray using the weighted formula."""
    return rgb_to_gray(bgr_to_rgb(img))


def rgb_to_hsv(rgb: np.ndarray) -> np.ndarray:
    """RGB -> HSV from scratch.

    Standard formulas (H in degrees 0..360, S and V in 0..1):
        V = max(R,G,B)
        S = 0 if V == 0 else (V - min)/V
        H:
          if V == R:  H = 60 * ((G - B) / (V - min))
          if V == G:  H = 60 * ((B - R) / (V - min)) + 120
          if V == B:  H = 60 * ((R - G) / (V - min)) + 240
        if H < 0: H += 360
        If max == min: H = 0, S = 0

    Returns float32 array (H,W,3) with H in [0,360), S,V in [0,1].
    Note: OpenCV's HSV uses H in [0,179] and S,V in [0,255] for uint8;
    we return the mathematically standard ranges and provide a helper
    to compare with OpenCV after rescaling.
    """
    if rgb.ndim != 3 or rgb.shape[2] != 3:
        raise ValueError("Expected 3-channel RGB image")

    rgb_f = rgb.astype(np.float64) / 255.0 if rgb.dtype == np.uint8 else rgb.astype(np.float64)

    r = rgb_f[..., 0]
    g = rgb_f[..., 1]
    b = rgb_f[..., 2]

    v = np.maximum(np.maximum(r, g), b)
    mn = np.minimum(np.minimum(r, g), b)
    diff = v - mn

    s = np.where(v == 0, 0.0, diff / np.where(v == 0, 1.0, v))

    h = np.zeros_like(v)
    nonzero = diff > 0
    # mask for each dominant channel
    mask_r = nonzero & (v == r)
    mask_g = nonzero & (v == g) & ~mask_r
    mask_b = nonzero & (v == b) & ~mask_r & ~mask_g

    # R dominant
    h[mask_r] = 60.0 * ((g[mask_r] - b[mask_r]) / diff[mask_r])
    # G dominant
    h[mask_g] = 60.0 * ((b[mask_g] - r[mask_g]) / diff[mask_g]) + 120.0
    # B dominant
    h[mask_b] = 60.0 * ((r[mask_b] - g[mask_b]) / diff[mask_b]) + 240.0

    h = np.mod(h, 360.0)

    hsv = np.stack([h, s, v], axis=-1).astype(np.float32)
    return hsv


def bgr_to_hsv(img: np.ndarray) -> np.ndarray:
    """Convenience: BGR -> HSV (H in [0,360), S,V in [0,1])."""
    return rgb_to_hsv(bgr_to_rgb(img))


def split_channels(img: np.ndarray, order: str = "bgr") -> dict:
    """Split a 3-channel image into named single-channel arrays."""
    if img.ndim != 3 or img.shape[2] != 3:
        raise ValueError("Expected 3-channel image")
    if order.lower() == "bgr":
        b, g, r = img[..., 0], img[..., 1], img[..., 2]
        return {"B": b, "G": g, "R": r}
    elif order.lower() == "rgb":
        r, g, b = img[..., 0], img[..., 1], img[..., 2]
        return {"R": r, "G": g, "B": b}
    else:
        raise ValueError("order must be 'bgr' or 'rgb'")