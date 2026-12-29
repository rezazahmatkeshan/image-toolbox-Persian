"""Brightness/contrast (linear) and histogram from scratch."""
from __future__ import annotations

import numpy as np


def adjust_brightness_contrast(img: np.ndarray,
                               alpha: float = 1.0,
                               beta: float = 0.0) -> np.ndarray:
    """Linear formula:

        out = clip(alpha * in + beta, 0, 255)

    - alpha: contrast multiplier (1.0 = no change, >1 more contrast, <1 less)
    - beta : brightness offset    (0 = no change, >0 brighter, <0 darker)

    Works for grayscale (H,W) or color (H,W,C).
    """
    out = img.astype(np.float64) * alpha + beta
    return np.clip(np.round(out), 0, 255).astype(img.dtype)


# ---------- histograms (no cv2.calcHist) ----------

def histogram_gray(gray: np.ndarray) -> np.ndarray:
    """256-bin histogram for grayscale image. Sum == number of pixels."""
    return np.bincount(gray.ravel(), minlength=256).astype(np.int64)


def histogram_color(bgr: np.ndarray) -> dict[str, np.ndarray]:
    """Per-channel histograms for BGR image."""
    return {
        name: np.bincount(bgr[..., i].ravel(), minlength=256).astype(np.int64)
        for i, name in enumerate(("B", "G", "R"))
    }


def histogram_stats(hist: np.ndarray) -> dict[str, float]:
    """Compute mean, std, min, max intensity from a 256-bin histogram."""
    total = int(hist.sum())
    if total == 0:
        return {"mean": 0.0, "std": 0.0, "min": 0, "max": 0}
    vals = np.arange(256, dtype=np.float64)
    mean = float((vals * hist).sum() / total)
    var = float(((vals - mean) ** 2 * hist).sum() / total)
    nz = np.nonzero(hist)[0]
    return {
        "mean": mean,
        "std": float(np.sqrt(var)),
        "min": int(nz.min()) if nz.size else 0,
        "max": int(nz.max()) if nz.size else 0,
    }


# ---------- plotting ----------

def plot_histogram(before: np.ndarray, after: np.ndarray | None,
                   output_path: str, mode: str = "gray") -> None:
    """Save before/after histogram comparison plot.

    mode: 'gray' (single channel) or 'bgr' (per-channel)
    before / after can be grayscale (H,W) or color (H,W,3).
    If after is None, plot only before.
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    n_cols = 1 if after is None else 2
    fig, axes = plt.subplots(1, n_cols, figsize=(6 * n_cols, 4))
    if n_cols == 1:
        axes = [axes]

    if mode == "gray":
        if before.ndim == 3:
            from src.color_space import bgr_to_gray
            before = bgr_to_gray(before)
        axes[0].bar(np.arange(256), histogram_gray(before), width=1.0, color="gray")
        axes[0].set_title("Before")
        if after is not None:
            if after.ndim == 3:
                from src.color_space import bgr_to_gray
                after = bgr_to_gray(after)
            axes[1].bar(np.arange(256), histogram_gray(after), width=1.0, color="gray")
            axes[1].set_title("After")
    else:  # bgr
        hb = histogram_color(before)
        for name, c in (("B", "blue"), ("G", "green"), ("R", "red")):
            axes[0].plot(hb[name], color=c, label=name)
        axes[0].legend()
        axes[0].set_title("Before")
        if after is not None:
            ha = histogram_color(after)
            for name, c in (("B", "blue"), ("G", "green"), ("R", "red")):
                axes[1].plot(ha[name], color=c, label=name)
            axes[1].legend()
            axes[1].set_title("After")

    for ax in axes:
        ax.set_xlabel("Intensity")
        ax.set_ylabel("Count")
        ax.set_xlim(0, 255)

    fig.tight_layout()
    fig.savefig(output_path, dpi=120)
    plt.close(fig)