"""Resize from scratch: Nearest Neighbor and Bilinear interpolation.

All interpolation is implemented with NumPy only.
A helper is provided to compare against cv2.resize.
"""
from __future__ import annotations

import numpy as np


def _output_shape(h: int, w: int, new_w: int | None, new_h: int | None) -> tuple[int, int]:
    """Compute output (H, W). If one of new_w/new_h is None, keep aspect ratio."""
    if new_w is None and new_h is None:
        raise ValueError("At least one of new_w or new_h must be provided")
    if new_w is None:
        new_w = int(round(w * new_h / h))
    if new_h is None:
        new_h = int(round(h * new_w / w))
    if new_w <= 0 or new_h <= 0:
        raise ValueError(f"Invalid output size: {new_w}x{new_h}")
    return new_h, new_w


def resize_nearest(img: np.ndarray, new_w: int | None = None, new_h: int | None = None) -> np.ndarray:
    """Nearest-neighbor resize from scratch.

    For each output pixel (y, x), map back to source coordinates:
        src_x = floor(x * (w_src / w_dst))
        src_y = floor(y * (h_src / h_dst))
    """
    h, w = img.shape[:2]
    new_h, new_w = _output_shape(h, w, new_w, new_h)

    # Source index arrays (float then floor)
    xs = np.floor(np.arange(new_w) * (w / new_w)).astype(np.int64)
    ys = np.floor(np.arange(new_h) * (h / new_h)).astype(np.int64)

    # Clamp to be safe
    xs = np.clip(xs, 0, w - 1)
    ys = np.clip(ys, 0, h - 1)

    return img[ys][:, xs].copy()


def resize_bilinear(img: np.ndarray, new_w: int | None = None, new_h: int | None = None) -> np.ndarray:
    """Bilinear interpolation resize from scratch.

    Uses the standard "align corners" mapping:
        src_x = x * (w_src - 1) / (w_dst - 1)   (if w_dst > 1 else 0)
        src_y = y * (h_src - 1) / (h_dst - 1)   (if h_dst > 1 else 0)

    Then for each output pixel:
        x0 = floor(src_x), x1 = min(x0+1, w_src-1)
        y0 = floor(src_y), y1 = min(y0+1, h_src-1)
        dx = src_x - x0, dy = src_y - y0
        value = (1-dx)(1-dy) * I[y0,x0]
              + (  dx)(1-dy) * I[y0,x1]
              + (1-dx)(  dy) * I[y1,x0]
              + (  dx)(  dy) * I[y1,x1]
    Works for gray (H,W) or color (H,W,C).
    """
    h, w = img.shape[:2]
    new_h, new_w = _output_shape(h, w, new_w, new_h)

    # Map output coordinates to source coordinates
    if new_w > 1:
        src_x = np.arange(new_w) * ((w - 1) / (new_w - 1))
    else:
        src_x = np.zeros(1)
    if new_h > 1:
        src_y = np.arange(new_h) * ((h - 1) / (new_h - 1))
    else:
        src_y = np.zeros(1)

    x0 = np.floor(src_x).astype(np.int64)
    y0 = np.floor(src_y).astype(np.int64)
    x1 = np.minimum(x0 + 1, w - 1)
    y1 = np.minimum(y0 + 1, h - 1)

    dx = (src_x - x0).astype(np.float64)
    dy = (src_y - y0).astype(np.float64)

    # Broadcast dx/dy to 2D grids
    dx2 = dx[None, :]          # (1, new_w)
    dy2 = dy[:, None]          # (new_h, 1)

    # Gather the 4 corners (works for color too)
    img_f = img.astype(np.float64)
    # If color, we need broadcasting over channel dim
    if img_f.ndim == 3:
        dx2 = dx2[..., None]
        dy2 = dy2[..., None]

    tl = img_f[y0[:, None], x0[None, :]]
    tr = img_f[y0[:, None], x1[None, :]]
    bl = img_f[y1[:, None], x0[None, :]]
    br = img_f[y1[:, None], x1[None, :]]

    top = tl * (1 - dx2) + tr * dx2
    bottom = bl * (1 - dx2) + br * dx2
    out = top * (1 - dy2) + bottom * dy2

    # Cast back to original dtype, clipping to valid range
    if img.dtype == np.uint8:
        out = np.clip(np.round(out), 0, 255).astype(np.uint8)
    else:
        out = out.astype(img.dtype)
    return out


def compare_with_opencv(img: np.ndarray, new_w: int, new_h: int,
                        method: str = "bilinear") -> dict:
    """Run our method and cv2.resize with the same intent, return both + diff stats.

    method: 'nearest' or 'bilinear'
    Note: cv2.resize uses the "half-pixel" mapping by default, while our bilinear
    uses "align corners". Differences are expected at edges; the goal here is a
    sanity check, not exact equality.
    """
    import cv2

    if method == "nearest":
        ours = resize_nearest(img, new_w=new_w, new_h=new_h)
        cv_method = cv2.INTER_NEAREST
    elif method == "bilinear":
        ours = resize_bilinear(img, new_w=new_w, new_h=new_h)
        cv_method = cv2.INTER_LINEAR
    else:
        raise ValueError("method must be 'nearest' or 'bilinear'")

    ref = cv2.resize(img, (new_w, new_h), interpolation=cv_method)

    diff = np.abs(ours.astype(np.int16) - ref.astype(np.int16))
    return {
        "ours": ours,
        "opencv": ref,
        "mean_abs_diff": float(diff.mean()),
        "max_abs_diff": int(diff.max()),
    }