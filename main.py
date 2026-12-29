"""CLI entry point for the image processing toolbox (Project 1)."""
from __future__ import annotations

from src.brightness import (
    adjust_brightness_contrast, histogram_gray, histogram_color,
    histogram_stats, plot_histogram,
)
from src.color_adjust import (
    adjust_all_add, adjust_all_scale, apply_color_effect, COLOR_EFFECTS,
)

from src.advanced import gamma_correction, histogram_equalization, median_filter

import argparse
import os
import sys

import numpy as np

from src.io_utils import load_image, save_image, print_info
from src.crop import crop
from src.resize import resize_nearest, resize_bilinear, compare_with_opencv
from src.color_space import (
    bgr_to_rgb, bgr_to_gray, bgr_to_hsv, split_channels,
)

from src.transform import rotate_90, flip_horizontal, flip_vertical
from src.filters import (
    mean_filter, sobel_magnitude, sobel_x_vis, sobel_y_vis,
)

# ---------- commands ----------

def cmd_info(args: argparse.Namespace) -> None:
    img = load_image(args.input)
    print_info(args.input, img)


def cmd_crop(args: argparse.Namespace) -> None:
    img = load_image(args.input)
    out = crop(img, args.x1, args.y1, args.x2, args.y2)
    save_image(args.output, out)
    print(f"Saved: {args.output}")
    print_info(args.output, out)


def cmd_resize(args: argparse.Namespace) -> None:
    img = load_image(args.input)
    h, w = img.shape[:2]
    new_w = args.width if args.width else None
    new_h = args.height if args.height else None

    if args.method == "nearest":
        out = resize_nearest(img, new_w=new_w, new_h=new_h)
    elif args.method == "bilinear":
        out = resize_bilinear(img, new_w=new_w, new_h=new_h)
    elif args.method == "opencv":
        import cv2
        if new_w is None:
            new_w = int(round(w * new_h / h))
        if new_h is None:
            new_h = int(round(h * new_w / w))
        interp = cv2.INTER_LINEAR if args.interp == "linear" else cv2.INTER_NEAREST
        out = cv2.resize(img, (new_w, new_h), interpolation=interp)
    else:
        raise ValueError(f"Unknown method: {args.method}")

    save_image(args.output, out)
    print(f"Saved: {args.output}")
    print(f"Source size: {w}x{h} -> Output size: {out.shape[1]}x{out.shape[0]}")


def cmd_resize_compare(args: argparse.Namespace) -> None:
    img = load_image(args.input)
    new_w = args.width if args.width else int(round(img.shape[1] * args.height / img.shape[0]))
    new_h = args.height if args.height else int(round(img.shape[0] * args.width / img.shape[1]))

    for method in ("nearest", "bilinear"):
        res = compare_with_opencv(img, new_w, new_h, method=method)
        save_image(args.output_prefix + f"_{method}_ours.png", res["ours"])
        save_image(args.output_prefix + f"_{method}_cv2.png", res["opencv"])
        print(f"[{method}] ours vs cv2: mean_abs_diff={res['mean_abs_diff']:.3f}, "
              f"max_abs_diff={res['max_abs_diff']}")


def cmd_gray(args: argparse.Namespace) -> None:
    img = load_image(args.input)
    gray = bgr_to_gray(img)
    save_image(args.output, gray)
    print(f"Saved grayscale: {args.output}")
    print_info(args.output, gray)


def cmd_hsv(args: argparse.Namespace) -> None:
    img = load_image(args.input)
    hsv = bgr_to_hsv(img)  # H in [0,360), S,V in [0,1]
    print("HSV shape:", hsv.shape, "dtype:", hsv.dtype)
    print("H range:", float(hsv[..., 0].min()), "..", float(hsv[..., 0].max()))
    print("S range:", float(hsv[..., 1].min()), "..", float(hsv[..., 1].max()))
    print("V range:", float(hsv[..., 2].min()), "..", float(hsv[..., 2].max()))

    out_dir = args.output_dir
    os.makedirs(out_dir, exist_ok=True)

    # Save H, S, V as 8-bit images for visualization
    # H: scale 0..360 -> 0..255
    h8 = np.clip(np.round(hsv[..., 0] / 360.0 * 255.0), 0, 255).astype(np.uint8)
    s8 = np.clip(np.round(hsv[..., 1] * 255.0), 0, 255).astype(np.uint8)
    v8 = np.clip(np.round(hsv[..., 2] * 255.0), 0, 255).astype(np.uint8)

    save_image(os.path.join(out_dir, "hue.png"), h8)
    save_image(os.path.join(out_dir, "saturation.png"), s8)
    save_image(os.path.join(out_dir, "value.png"), v8)
    print(f"Saved H/S/V channels to {out_dir}")


def cmd_split(args: argparse.Namespace) -> None:
    img = load_image(args.input)
    order = args.order  # 'bgr' or 'rgb'
    chans = split_channels(img, order=order)
    os.makedirs(args.output_dir, exist_ok=True)
    for name, arr in chans.items():
        path = os.path.join(args.output_dir, f"{name}.png")
        save_image(path, arr)
        print(f"Saved {name} -> {path}")

def cmd_brightness(args: argparse.Namespace) -> None:
    img = load_image(args.input)
    out = adjust_brightness_contrast(img, alpha=args.alpha, beta=args.beta)
    save_image(args.output, out)
    print(f"Saved: {args.output}")
    print(f"alpha={args.alpha} (contrast), beta={args.beta} (brightness)")

    # stats on grayscale version of both
    from src.color_space import bgr_to_gray
    g_before = bgr_to_gray(img) if img.ndim == 3 else img
    g_after = bgr_to_gray(out) if out.ndim == 3 else out
    s1 = histogram_stats(histogram_gray(g_before))
    s2 = histogram_stats(histogram_gray(g_after))
    print(f"Before: mean={s1['mean']:.2f}, std={s1['std']:.2f}, "
          f"min={s1['min']}, max={s1['max']}")
    print(f"After : mean={s2['mean']:.2f}, std={s2['std']:.2f}, "
          f"min={s2['min']}, max={s2['max']}")

    if args.hist:
        plot_histogram(g_before, g_after, args.hist, mode="gray")
        print(f"Saved histogram plot: {args.hist}")


def cmd_histogram(args: argparse.Namespace) -> None:
    img = load_image(args.input)

    if args.channel == "gray":
        from src.color_space import bgr_to_gray
        g = img if img.ndim == 2 else bgr_to_gray(img)
        s = histogram_stats(histogram_gray(g))
        print(f"Gray: mean={s['mean']:.2f}, std={s['std']:.2f}, "
              f"min={s['min']}, max={s['max']}")
    else:  # bgr
        hc = histogram_color(img)
        for name in ("B", "G", "R"):
            s = histogram_stats(hc[name])
            print(f"{name}: mean={s['mean']:.2f}, std={s['std']:.2f}, "
                  f"min={s['min']}, max={s['max']}")

    if args.plot:
        plot_histogram(img, None, args.plot, mode=args.channel)
        print(f"Saved histogram plot: {args.plot}")


def cmd_color_adjust(args: argparse.Namespace) -> None:
    img = load_image(args.input)

    if args.effect:
        out = apply_color_effect(img, args.effect)
        print(f"Applied effect: {args.effect}")
    else:
        if args.mode == "add":
            out = adjust_all_add(img, args.b, args.g, args.r)
            print(f"Add mode: dB={args.b}, dG={args.g}, dR={args.r}")
        else:  # scale
            out = adjust_all_scale(img, args.b, args.g, args.r)
            print(f"Scale mode: fB={args.b}, fG={args.g}, fR={args.r}")

    save_image(args.output, out)
    print(f"Saved: {args.output}")

def cmd_rotate(args: argparse.Namespace) -> None:
    img = load_image(args.input)
    out = rotate_90(img, k=args.k)
    save_image(args.output, out)
    print(f"Rotated {args.k * 90} deg CCW")
    print(f"Saved: {args.output}")
    print(f"Shape: {img.shape} -> {out.shape}")


def cmd_flip(args: argparse.Namespace) -> None:
    img = load_image(args.input)
    if args.direction == "h":
        out = flip_horizontal(img)
        print("Horizontal flip (left-right)")
    else:
        out = flip_vertical(img)
        print("Vertical flip (top-bottom)")
    save_image(args.output, out)
    print(f"Saved: {args.output}")


def cmd_mean_filter(args: argparse.Namespace) -> None:
    img = load_image(args.input)
    out = mean_filter(img)
    save_image(args.output, out)
    print(f"Applied 3x3 mean filter")
    print(f"Saved: {args.output}")


def cmd_sobel(args: argparse.Namespace) -> None:
    img = load_image(args.input)
    os.makedirs(args.output_dir, exist_ok=True)

    mag = sobel_magnitude(img, normalize=True)
    gx_vis = sobel_x_vis(img)
    gy_vis = sobel_y_vis(img)

    save_image(os.path.join(args.output_dir, "sobel_magnitude.png"), mag)
    save_image(os.path.join(args.output_dir, "sobel_gx.png"), gx_vis)
    save_image(os.path.join(args.output_dir, "sobel_gy.png"), gy_vis)
    print(f"Saved Sobel outputs to {args.output_dir}")

def cmd_gamma(args: argparse.Namespace) -> None:
    img = load_image(args.input)
    out = gamma_correction(img, gamma=args.gamma)
    save_image(args.output, out)
    print(f"Gamma correction: gamma={args.gamma} -> {args.output}")


def cmd_equalize(args: argparse.Namespace) -> None:
    img = load_image(args.input)
    from src.color_space import bgr_to_gray
    g = img if img.ndim == 2 else bgr_to_gray(img)
    out = histogram_equalization(g)
    save_image(args.output, out)
    print(f"Histogram equalization -> {args.output}")


def cmd_median(args: argparse.Namespace) -> None:
    img = load_image(args.input)
    out = median_filter(img)
    save_image(args.output, out)
    print(f"3x3 median filter -> {args.output}")

# ---------- parser ----------

def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="image-toolbox",
        description="Image processing toolbox CLI (Project 1)",
    )
    sub = p.add_subparsers(dest="command", required=True)

    # info
    sp = sub.add_parser("info", help="Show image metadata")
    sp.add_argument("input")
    sp.set_defaults(func=cmd_info)

    # crop
    sp = sub.add_parser("crop", help="Crop a rectangular region")
    sp.add_argument("input")
    sp.add_argument("output")
    sp.add_argument("--x1", type=int, required=True)
    sp.add_argument("--y1", type=int, required=True)
    sp.add_argument("--x2", type=int, required=True)
    sp.add_argument("--y2", type=int, required=True)
    sp.set_defaults(func=cmd_crop)

    # resize
    sp = sub.add_parser("resize", help="Resize with nearest/bilinear/opencv")
    sp.add_argument("input")
    sp.add_argument("output")
    sp.add_argument("--width", type=int, default=None)
    sp.add_argument("--height", type=int, default=None)
    sp.add_argument("--method", choices=["nearest", "bilinear", "opencv"], default="bilinear")
    sp.add_argument("--interp", choices=["linear", "nearest"], default="linear",
                    help="Only used when --method opencv")
    sp.set_defaults(func=cmd_resize)

    # resize compare
    sp = sub.add_parser("resize-compare",
                        help="Compare our resize with cv2.resize")
    sp.add_argument("input")
    sp.add_argument("output_prefix")
    sp.add_argument("--width", type=int, default=None)
    sp.add_argument("--height", type=int, default=None)
    sp.set_defaults(func=cmd_resize_compare)

    # gray
    sp = sub.add_parser("gray", help="Convert BGR image to grayscale (weighted)")
    sp.add_argument("input")
    sp.add_argument("output")
    sp.set_defaults(func=cmd_gray)

    # hsv
    sp = sub.add_parser("hsv", help="Convert to HSV and save H/S/V channels")
    sp.add_argument("input")
    sp.add_argument("output_dir")
    sp.set_defaults(func=cmd_hsv)

    # split
    sp = sub.add_parser("split", help="Split image into B/G/R or R/G/B channels")
    sp.add_argument("input")
    sp.add_argument("output_dir")
    sp.add_argument("--order", choices=["bgr", "rgb"], default="bgr")
    sp.set_defaults(func=cmd_split)

    # brightness
    sp = sub.add_parser("brightness", help="Linear brightness/contrast adjust")
    sp.add_argument("input")
    sp.add_argument("output")
    sp.add_argument("--alpha", type=float, default=1.0,
                    help="Contrast multiplier (default 1.0)")
    sp.add_argument("--beta", type=float, default=0.0,
                    help="Brightness offset (default 0.0)")
    sp.add_argument("--hist", default=None,
                    help="Path to save before/after histogram plot")
    sp.set_defaults(func=cmd_brightness)

    # histogram
    sp = sub.add_parser("histogram", help="Print histogram stats")
    sp.add_argument("input")
    sp.add_argument("--channel", choices=["gray", "bgr"], default="gray")
    sp.add_argument("--plot", default=None, help="Path to save histogram plot")
    sp.set_defaults(func=cmd_histogram)

    # color-adjust
    sp = sub.add_parser("color-adjust", help="Adjust B/G/R channels independently")
    sp.add_argument("input")
    sp.add_argument("output")
    sp.add_argument("--mode", choices=["add", "scale"], default="add")
    sp.add_argument("--b", type=float, default=0)
    sp.add_argument("--g", type=float, default=0)
    sp.add_argument("--r", type=float, default=0)
    sp.add_argument("--effect", default=None,
                    help=f"Preset: {', '.join(sorted(COLOR_EFFECTS))}")
    sp.set_defaults(func=cmd_color_adjust)

    # rotate
    sp = sub.add_parser("rotate", help="Rotate 90/180/270 degrees CCW")
    sp.add_argument("input")
    sp.add_argument("output")
    sp.add_argument("--k", type=int, choices=[1, 2, 3], default=1,
                    help="1=90, 2=180, 3=270 CCW")
    sp.set_defaults(func=cmd_rotate)

    # flip
    sp = sub.add_parser("flip", help="Mirror horizontally or vertically")
    sp.add_argument("input")
    sp.add_argument("output")
    sp.add_argument("--direction", choices=["h", "v"], default="h",
                    help="h = left-right, v = top-bottom")
    sp.set_defaults(func=cmd_flip)

    # mean-filter
    sp = sub.add_parser("mean-filter", help="3x3 mean filter")
    sp.add_argument("input")
    sp.add_argument("output")
    sp.set_defaults(func=cmd_mean_filter)

    # sobel
    sp = sub.add_parser("sobel", help="Sobel edge detection (magnitude, Gx, Gy)")
    sp.add_argument("input")
    sp.add_argument("output_dir")
    sp.set_defaults(func=cmd_sobel)

    sp = sub.add_parser("gamma", help="Gamma correction")
    sp.add_argument("input")
    sp.add_argument("output")
    sp.add_argument("--gamma", type=float, default=1.0)
    sp.set_defaults(func=cmd_gamma)

    sp = sub.add_parser("equalize", help="Histogram equalization (grayscale)")
    sp.add_argument("input")
    sp.add_argument("output")
    sp.set_defaults(func=cmd_equalize)

    sp = sub.add_parser("median", help="3x3 median filter")
    sp.add_argument("input")
    sp.add_argument("output")
    sp.set_defaults(func=cmd_median)

    return p


def main(argv: list[str] | None = None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        args.func(args)
    except Exception as e:
        print(f"Error: {e}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()