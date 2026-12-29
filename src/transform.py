"""Rotation (90/180/270) and mirroring (horizontal/vertical) from scratch.

We deliberately avoid np.rot90, np.flip, cv2.rotate, cv2.flip.
The trick is index reversal + transpose of ONLY the first two axes,
which are pure array indexing.

IMPORTANT NOTE on multi-channel images:
    img.T (i.e. np.transpose with no args) reverses ALL axes.
    For a (H, W, C) array it produces (C, W, H), which corrupts the
    channel axis and causes cv2.imwrite to fail with
    "invalid count (H, must be in [1, 128])".
    Therefore we use an explicit transpose(1, 0, 2) to swap only H and W.
"""
from __future__ import annotations

import numpy as np


def _swap_hw(img: np.ndarray) -> np.ndarray:
    """Swap only the first two axes (H <-> W), preserving the channel axis.

    - (H, W)    -> (W, H)
    - (H, W, C) -> (W, H, C)
    """
    if img.ndim == 3:
        return img.transpose(1, 0, 2)
    return img.transpose(1, 0)


def rotate_90(img: np.ndarray, k: int = 1) -> np.ndarray:
    """Rotate image counter-clockwise by 90*k degrees.

    Parameters
    ----------
    img : np.ndarray
        Image of shape (H, W) or (H, W, C).
    k : int
        1 -> 90 deg CCW   (equivalent to 270 deg CW)
        2 -> 180 deg
        3 -> 270 deg CCW  (equivalent to 90 deg CW)

    Implementation (pure indexing, no library rotate functions):
        90 CCW  : swap H<->W, then reverse rows
                  out[y, x] = in[x, W-1-y]
        180     : reverse both axes
                  out[y, x] = in[H-1-y, W-1-x]
        270 CCW : swap H<->W, then reverse columns
                  out[y, x] = in[H-1-x, y]

    Returns a copy; the original image is not modified.
    """
    if k not in (1, 2, 3):
        raise ValueError("k must be 1, 2, or 3 (90, 180, 270 degrees)")

    if k == 1:
        # 90 CCW: transpose H<->W, then reverse rows
        return _swap_hw(img)[::-1, ...].copy()
    elif k == 2:
        # 180: reverse both spatial axes
        return img[::-1, ::-1, ...].copy()
    else:  # k == 3
        # 270 CCW = 90 CW: transpose H<->W, then reverse columns
        return _swap_hw(img)[:, ::-1, ...].copy()


def flip_horizontal(img: np.ndarray) -> np.ndarray:
    """Mirror left-right: out[y, x] = in[y, W-1-x].

    Works for (H, W) and (H, W, C).
    """
    return img[:, ::-1, ...].copy()


def flip_vertical(img: np.ndarray) -> np.ndarray:
    """Mirror top-bottom: out[y, x] = in[H-1-y, x].

    Works for (H, W) and (H, W, C).
    """
    return img[::-1, :, ...].copy()