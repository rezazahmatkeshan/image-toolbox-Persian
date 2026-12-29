"""Cropping: rectangular crop with user-supplied coordinates."""
from __future__ import annotations

import numpy as np


def crop(img: np.ndarray, x1: int, y1: int, x2: int, y2: int) -> np.ndarray:
    """Crop rectangular region [y1:y2, x1:x2].

    Coordinates are pixel indices; x2 and y2 are exclusive.
    - Order of corners is normalized (x1<x2, y1<y2).
    - Out-of-bounds values are clamped to image bounds.
    - Returns a copy so the original image is untouched.
    """
    h, w = img.shape[:2]

    # Normalize so x1 < x2 and y1 < y2
    if x1 > x2:
        x1, x2 = x2, x1
    if y1 > y2:
        y1, y2 = y2, y1

    # Clamp to image bounds
    x1 = max(0, x1)
    y1 = max(0, y1)
    x2 = min(w, x2)
    y2 = min(h, y2)

    if x1 >= x2 or y1 >= y2:
        raise ValueError(
            f"Invalid crop region after clamping: "
            f"x1={x1}, y1={y1}, x2={x2}, y2={y2} for image {w}x{h}"
        )

    return img[y1:y2, x1:x2].copy()