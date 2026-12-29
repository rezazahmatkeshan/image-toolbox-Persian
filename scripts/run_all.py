"""Run every operation on assets/sample.png and produce all outputs."""
from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import numpy as np

from src.io_utils import load_image, save_image, print_info
from src.crop import crop
from src.resize import resize_nearest, resize_bilinear, compare_with_opencv
from src.color_space import bgr_to_gray, bgr_to_hsv, split_channels
from src.brightness import (
    adjust_brightness_contrast, histogram_gray, histogram_stats, plot_histogram,
)
from src.color_adjust import apply_color_effect, adjust_all_add
from src.transform import rotate_90, flip_horizontal, flip_vertical
from src.filters import mean_filter, sobel_magnitude, sobel_x_vis, sobel_y_vis
from src.advanced import gamma_correction, histogram_equalization, median_filter


INPUT = "assets/sample.png"
OUT = "outputs"


def main():
    os.makedirs(OUT, exist_ok=True)
    img = load_image(INPUT)
    print_info(INPUT, img)
    print("-" * 60)

    # --- crop ---
    save_image(f"{OUT}/crop.png", crop(img, 100, 50, 400, 300))

    # --- resize ---
    save_image(f"{OUT}/resized_nearest.png", resize_nearest(img, 300, 200))
    save_image(f"{OUT}/resized_bilinear.png", resize_bilinear(img, 300, 200))

    for m in ("nearest", "bilinear"):
        r = compare_with_opencv(img, 300, 200, method=m)
        save_image(f"{OUT}/cmp_{m}_ours.png", r["ours"])
        save_image(f"{OUT}/cmp_{m}_cv2.png", r["opencv"])
        print(f"[resize {m}] mean_abs_diff={r['mean_abs_diff']:.3f}, "
              f"max_abs_diff={r['max_abs_diff']}")

    # --- color space ---
    save_image(f"{OUT}/gray.png", bgr_to_gray(img))

    hsv = bgr_to_hsv(img)
    os.makedirs(f"{OUT}/hsv", exist_ok=True)
    save_image(f"{OUT}/hsv/hue.png",
               np.clip(np.round(hsv[..., 0] / 360 * 255), 0, 255).astype(np.uint8))
    save_image(f"{OUT}/hsv/saturation.png",
               np.clip(np.round(hsv[..., 1] * 255), 0, 255).astype(np.uint8))
    save_image(f"{OUT}/hsv/value.png",
               np.clip(np.round(hsv[..., 2] * 255), 0, 255).astype(np.uint8))

    chans = split_channels(img, order="bgr")
    os.makedirs(f"{OUT}/channels", exist_ok=True)
    for name, arr in chans.items():
        save_image(f"{OUT}/channels/{name}.png", arr)

    # --- brightness / contrast + histograms ---
    bright = adjust_brightness_contrast(img, alpha=1.0, beta=40)
    contrast = adjust_brightness_contrast(img, alpha=1.5, beta=0)
    lowcont = adjust_brightness_contrast(img, alpha=0.5, beta=0)

    save_image(f"{OUT}/bright.png", bright)
    save_image(f"{OUT}/contrast.png", contrast)
    save_image(f"{OUT}/lowcontrast.png", lowcont)

    g_before = bgr_to_gray(img)
    s0 = histogram_stats(histogram_gray(g_before))
    for name, im in (("bright", bright), ("contrast", contrast), ("lowcontrast", lowcont)):
        s = histogram_stats(histogram_gray(bgr_to_gray(im)))
        print(f"[histogram {name}] mean={s['mean']:.2f}, std={s['std']:.2f}, "
              f"min={s['min']}, max={s['max']}")
    print(f"[histogram original] mean={s0['mean']:.2f}, std={s0['std']:.2f}, "
          f"min={s0['min']}, max={s0['max']}")

    plot_histogram(g_before, bgr_to_gray(bright), f"{OUT}/hist_bright.png", "gray")
    plot_histogram(g_before, bgr_to_gray(contrast), f"{OUT}/hist_contrast.png", "gray")
    plot_histogram(g_before, bgr_to_gray(lowcont), f"{OUT}/hist_lowcontrast.png", "gray")
    plot_histogram(g_before, None, f"{OUT}/hist_gray.png", "gray")
    plot_histogram(img, None, f"{OUT}/hist_bgr.png", "bgr")

    # --- color adjust ---
    save_image(f"{OUT}/red_boost.png", adjust_all_add(img, 0, 0, 50))
    save_image(f"{OUT}/cool.png", adjust_all_add(img, 30, 0, -20))
    for effect in ("warm", "cool", "sepia", "red_tint"):
        save_image(f"{OUT}/effect_{effect}.png", apply_color_effect(img, effect))

    # --- geometry ---
    save_image(f"{OUT}/rot90.png", rotate_90(img, 1))
    save_image(f"{OUT}/rot180.png", rotate_90(img, 2))
    save_image(f"{OUT}/rot270.png", rotate_90(img, 3))
    save_image(f"{OUT}/flip_h.png", flip_horizontal(img))
    save_image(f"{OUT}/flip_v.png", flip_vertical(img))

    # --- filters ---
    save_image(f"{OUT}/mean3x3.png", mean_filter(img))
    save_image(f"{OUT}/median3x3.png", median_filter(img))
    os.makedirs(f"{OUT}/sobel", exist_ok=True)
    save_image(f"{OUT}/sobel/sobel_magnitude.png", sobel_magnitude(img))
    save_image(f"{OUT}/sobel/sobel_gx.png", sobel_x_vis(img))
    save_image(f"{OUT}/sobel/sobel_gy.png", sobel_y_vis(img))

    # --- bonus: gamma & histogram equalization ---
    save_image(f"{OUT}/gamma_0.5.png", gamma_correction(img, 0.5))
    save_image(f"{OUT}/gamma_2.0.png", gamma_correction(img, 2.0))
    eq = histogram_equalization(g_before)
    save_image(f"{OUT}/equalized.png", eq)
    plot_histogram(g_before, eq, f"{OUT}/hist_equalized.png", "gray")

    # stats before/after equalize
    s_eq = histogram_stats(histogram_gray(eq))
    print(f"[equalize] before mean={s0['mean']:.2f} std={s0['std']:.2f} | "
          f"after mean={s_eq['mean']:.2f} std={s_eq['std']:.2f}")

    print("-" * 60)
    print("All outputs generated in", OUT)


if __name__ == "__main__":
    main()