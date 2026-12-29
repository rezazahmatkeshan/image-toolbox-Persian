"""I/O utilities: load/save image and report metadata.

OpenCV reads images in BGR order and returns a numpy array.
We use OpenCV only for decoding/encoding files; all processing
algorithms in this project are implemented from scratch with NumPy.
"""
from __future__ import annotations

import os
import cv2
import numpy as np


def load_image(path: str) -> np.ndarray:
    """Load PNG or JPEG image as a numpy array (BGR if color).

    Uses IMREAD_UNCHANGED so alpha channels and bit depth are preserved.
    """
    if not os.path.exists(path):
        raise FileNotFoundError(f"Image not found: {path}")
    img = cv2.imread(path, cv2.IMREAD_UNCHANGED)
    if img is None:
        raise ValueError(f"Could not decode image: {path}")
    return img


def save_image(path: str, img: np.ndarray) -> None:
    """Save image to disk, creating parent directories if needed."""
    parent = os.path.dirname(path)
    if parent and not os.path.exists(parent):
        os.makedirs(parent, exist_ok=True)
    if not cv2.imwrite(path, img):
        raise IOError(f"Failed to write image: {path}")


def image_info(img: np.ndarray) -> dict:
    """Return metadata: width, height, channels, dtype, shape."""
    if img.ndim == 2:
        h, w = img.shape
        channels = 1
    else:
        h, w, channels = img.shape
    return {
        "width": int(w),
        "height": int(h),
        "channels": int(channels),
        "dtype": str(img.dtype),
        "shape": tuple(int(s) for s in img.shape),
    }


def print_info(path: str, img: np.ndarray) -> None:
    """Pretty-print image metadata."""
    info = image_info(img)
    print(f"Image: {path}")
    print(f"  Size (W x H): {info['width']} x {info['height']}")
    print(f"  Channels:     {info['channels']}")
    print(f"  Dtype:        {info['dtype']}")
    print(f"  Shape:        {info['shape']}")