"""Simple GUI for Image Processing Toolbox (Project 1).

Run:
    python gui.py

Requires: pillow (usually installed with matplotlib)
    pip install pillow

Includes all CLI operations plus bonus operations:
    gamma correction, histogram equalization, 3x3 median filter.
"""
from __future__ import annotations

import os
import tkinter as tk
from tkinter import ttk, filedialog, messagebox

import numpy as np
from PIL import Image, ImageTk
import matplotlib
matplotlib.use("TkAgg")
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.figure import Figure

from src.io_utils import load_image, save_image, image_info
from src.crop import crop
from src.resize import resize_nearest, resize_bilinear, compare_with_opencv
from src.color_space import bgr_to_gray, bgr_to_hsv, split_channels
from src.brightness import (
    adjust_brightness_contrast, histogram_gray,
)
from src.color_adjust import adjust_all_add, apply_color_effect, COLOR_EFFECTS
from src.transform import rotate_90, flip_horizontal, flip_vertical
from src.filters import mean_filter, sobel_magnitude, sobel_x_vis, sobel_y_vis
from src.advanced import gamma_correction, histogram_equalization, median_filter


MAX_CANVAS = 420


# ---------------- helpers ----------------

def np_to_pil(img: np.ndarray) -> Image.Image:
    """Convert numpy image (BGR/gray, any numeric dtype) to PIL Image for display."""
    arr = img
    if arr.dtype != np.uint8:
        if np.issubdtype(arr.dtype, np.floating):
            if arr.max() <= 1.0 and arr.min() >= 0.0:
                arr = arr * 255.0
            arr = np.clip(np.round(arr), 0, 255).astype(np.uint8)
        else:
            arr = np.clip(arr, 0, 255).astype(np.uint8)

    if arr.ndim == 2:
        return Image.fromarray(arr, mode="L")
    if arr.ndim == 3:
        c = arr.shape[2]
        if c == 1:
            return Image.fromarray(arr[..., 0], mode="L")
        if c == 3:
            rgb = arr[..., ::-1]
            return Image.fromarray(rgb, mode="RGB")
        if c == 4:
            rgba = np.stack(
                [arr[..., 2], arr[..., 1], arr[..., 0], arr[..., 3]], axis=-1
            )
            return Image.fromarray(rgba, mode="RGBA").convert("RGB")
    raise ValueError(f"Unsupported image shape for display: {arr.shape}")


class ImageToolboxGUI:
    def __init__(self, root: tk.Tk):
        self.root = root
        self.root.title("جعبه‌ابزار پردازش تصویر — پروژه ۱")
        self.root.geometry("1200x780")

        self.orig_img: np.ndarray | None = None
        self.out_img: np.ndarray | None = None
        self.current_path: str | None = None

        self._photo_orig = None
        self._photo_out = None

        self._build_ui()

    # ---------------- UI ----------------
    def _build_ui(self):
        # Top bar
        top = ttk.Frame(self.root, padding=8)
        top.pack(side=tk.TOP, fill=tk.X)

        ttk.Button(top, text="بارگذاری تصویر (PNG/JPEG)",
                   command=self.load_image_dialog).pack(side=tk.LEFT)
        ttk.Button(top, text="ذخیره خروجی",
                   command=self.save_output_dialog).pack(side=tk.LEFT, padx=6)
        ttk.Button(top, text="بازنشانی خروجی",
                   command=self.reset_output).pack(side=tk.LEFT)

        self.info_var = tk.StringVar(value="تصویری بارگذاری نشده است.")
        ttk.Label(top, textvariable=self.info_var).pack(side=tk.RIGHT)

        # Main area
        main = ttk.Panedwindow(self.root, orient=tk.HORIZONTAL)
        main.pack(fill=tk.BOTH, expand=True, padx=8, pady=4)

        # Left: Notebook
        left = ttk.Frame(main, width=360)
        main.add(left, weight=0)

        self.notebook = ttk.Notebook(left)
        self.notebook.pack(fill=tk.BOTH, expand=True)

        self._build_tab_crop()
        self._build_tab_resize()
        self._build_tab_colorspace()
        self._build_tab_brightness()
        self._build_tab_coloradjust()
        self._build_tab_transform()
        self._build_tab_filters()

        # Right: previews + histogram
        right = ttk.Frame(main)
        main.add(right, weight=1)

        img_frame = ttk.Frame(right)
        img_frame.pack(fill=tk.BOTH, expand=True)

        orig_box = ttk.LabelFrame(img_frame, text="تصویر ورودی")
        orig_box.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=4, pady=4)
        self.lbl_orig = ttk.Label(orig_box, text="(خالی)", anchor="center")
        self.lbl_orig.pack(fill=tk.BOTH, expand=True)

        out_box = ttk.LabelFrame(img_frame, text="تصویر خروجی")
        out_box.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=4, pady=4)
        self.lbl_out = ttk.Label(out_box, text="(خالی)", anchor="center")
        self.lbl_out.pack(fill=tk.BOTH, expand=True)

        hist_box = ttk.LabelFrame(right, text="هیستوگرام (قبل / بعد — خاکستری)")
        hist_box.pack(fill=tk.X, padx=4, pady=4)

        self.fig = Figure(figsize=(8, 2.3), dpi=100)
        self.ax1 = self.fig.add_subplot(1, 2, 1)
        self.ax2 = self.fig.add_subplot(1, 2, 2)
        self.ax1.set_title("Before")
        self.ax2.set_title("After")
        for ax in (self.ax1, self.ax2):
            ax.set_xlim(0, 255)
            ax.set_xlabel("Intensity")
            ax.set_ylabel("Count")
        self.fig.tight_layout()

        self.hist_canvas = FigureCanvasTkAgg(self.fig, master=hist_box)
        self.hist_canvas.get_tk_widget().pack(fill=tk.X, expand=True)

        # Status bar
        self.status_var = tk.StringVar(value="آماده")
        ttk.Label(self.root, textvariable=self.status_var,
                  relief=tk.SUNKEN, anchor=tk.W).pack(side=tk.BOTTOM, fill=tk.X)

    # ---------------- Tabs ----------------
    def _build_tab_crop(self):
        tab = ttk.Frame(self.notebook, padding=10)
        self.notebook.add(tab, text="کراپ")
        ttk.Label(tab, text="مختصات برش (پیکسل):").grid(
            row=0, column=0, columnspan=4, sticky="w")

        self.crop_x1 = tk.IntVar(value=0)
        self.crop_y1 = tk.IntVar(value=0)
        self.crop_x2 = tk.IntVar(value=200)
        self.crop_y2 = tk.IntVar(value=200)

        for i, (lbl, var) in enumerate([
            ("x1", self.crop_x1), ("y1", self.crop_y1),
            ("x2", self.crop_x2), ("y2", self.crop_y2),
        ]):
            ttk.Label(tab, text=lbl).grid(
                row=1 + i // 2, column=(i % 2) * 2, sticky="e", padx=4, pady=4)
            ttk.Entry(tab, textvariable=var, width=8).grid(
                row=1 + i // 2, column=(i % 2) * 2 + 1, sticky="w")

        ttk.Button(tab, text="اعمال کراپ", command=self.apply_crop).grid(
            row=4, column=0, columnspan=4, pady=10, sticky="ew")

    def _build_tab_resize(self):
        tab = ttk.Frame(self.notebook, padding=10)
        self.notebook.add(tab, text="تغییر اندازه")

        ttk.Label(tab, text="عرض جدید (خالی=خودکار):").grid(
            row=0, column=0, sticky="e", pady=4)
        self.rs_w = tk.StringVar(value="300")
        ttk.Entry(tab, textvariable=self.rs_w, width=8).grid(
            row=0, column=1, sticky="w")

        ttk.Label(tab, text="ارتفاع جدید (خالی=خودکار):").grid(
            row=1, column=0, sticky="e", pady=4)
        self.rs_h = tk.StringVar(value="200")
        ttk.Entry(tab, textvariable=self.rs_h, width=8).grid(
            row=1, column=1, sticky="w")

        ttk.Label(tab, text="روش:").grid(row=2, column=0, sticky="e", pady=4)
        self.rs_method = tk.StringVar(value="bilinear")
        ttk.Combobox(
            tab, textvariable=self.rs_method,
            values=["nearest", "bilinear", "opencv"],
            state="readonly", width=12
        ).grid(row=2, column=1, sticky="w")

        self.rs_compare = tk.BooleanVar(value=True)
        ttk.Checkbutton(tab, text="مقایسه با OpenCV (نمایش diff)",
                        variable=self.rs_compare).grid(
            row=3, column=0, columnspan=2, sticky="w", pady=4)

        ttk.Button(tab, text="اعمال تغییر اندازه",
                   command=self.apply_resize).grid(
            row=4, column=0, columnspan=2, pady=10, sticky="ew")

    def _build_tab_colorspace(self):
        tab = ttk.Frame(self.notebook, padding=10)
        self.notebook.add(tab, text="فضای رنگ")

        ttk.Label(tab, text="عملیات:").grid(row=0, column=0, sticky="e", pady=4)
        self.cs_op = tk.StringVar(value="gray")
        ttk.Combobox(
            tab, textvariable=self.cs_op,
            values=["gray", "hue", "saturation", "value",
                    "channel_B", "channel_G", "channel_R"],
            state="readonly", width=18
        ).grid(row=0, column=1, sticky="w")

        ttk.Button(tab, text="اعمال تبدیل رنگ",
                   command=self.apply_colorspace).grid(
            row=1, column=0, columnspan=2, pady=10, sticky="ew")

    def _build_tab_brightness(self):
        tab = ttk.Frame(self.notebook, padding=10)
        self.notebook.add(tab, text="روشنایی/کنتراست")

        ttk.Label(tab, text="آلفا (کنتراست):").grid(
            row=0, column=0, sticky="e", pady=4)
        self.br_alpha = tk.DoubleVar(value=1.0)
        ttk.Entry(tab, textvariable=self.br_alpha, width=8).grid(
            row=0, column=1, sticky="w")

        ttk.Label(tab, text="بتا (روشنایی):").grid(
            row=1, column=0, sticky="e", pady=4)
        self.br_beta = tk.DoubleVar(value=0.0)
        ttk.Entry(tab, textvariable=self.br_beta, width=8).grid(
            row=1, column=1, sticky="w")

        ttk.Button(tab, text="اعمال روشنایی/کنتراست",
                   command=self.apply_brightness).grid(
            row=2, column=0, columnspan=2, pady=10, sticky="ew")

    def _build_tab_coloradjust(self):
        tab = ttk.Frame(self.notebook, padding=10)
        self.notebook.add(tab, text="تنظیم رنگ")

        ttk.Label(tab, text="مقدار B:").grid(row=0, column=0, sticky="e", pady=2)
        self.ca_b = tk.DoubleVar(value=0)
        ttk.Entry(tab, textvariable=self.ca_b, width=8).grid(
            row=0, column=1, sticky="w")

        ttk.Label(tab, text="مقدار G:").grid(row=1, column=0, sticky="e", pady=2)
        self.ca_g = tk.DoubleVar(value=0)
        ttk.Entry(tab, textvariable=self.ca_g, width=8).grid(
            row=1, column=1, sticky="w")

        ttk.Label(tab, text="مقدار R:").grid(row=2, column=0, sticky="e", pady=2)
        self.ca_r = tk.DoubleVar(value=0)
        ttk.Entry(tab, textvariable=self.ca_r, width=8).grid(
            row=2, column=1, sticky="w")

        ttk.Button(tab, text="اعمال افزایشی (Add)",
                   command=self.apply_color_add).grid(
            row=3, column=0, columnspan=2, pady=6, sticky="ew")

        ttk.Label(tab, text="افکت آماده:").grid(row=4, column=0, sticky="e", pady=4)
        self.ca_effect = tk.StringVar(value="warm")
        ttk.Combobox(
            tab, textvariable=self.ca_effect,
            values=sorted(COLOR_EFFECTS.keys()),
            state="readonly", width=12
        ).grid(row=4, column=1, sticky="w")

        ttk.Button(tab, text="اعمال افکت",
                   command=self.apply_color_effect).grid(
            row=5, column=0, columnspan=2, pady=6, sticky="ew")

    def _build_tab_transform(self):
        tab = ttk.Frame(self.notebook, padding=10)
        self.notebook.add(tab, text="چرخش و آینه")

        ttk.Button(tab, text="چرخش ۹۰ درجه پادساعتگرد",
                   command=lambda: self.apply_rotate(1)).grid(
            row=0, column=0, sticky="ew", pady=3)
        ttk.Button(tab, text="چرخش ۱۸۰ درجه",
                   command=lambda: self.apply_rotate(2)).grid(
            row=1, column=0, sticky="ew", pady=3)
        ttk.Button(tab, text="چرخش ۲۷۰ درجه پادساعتگرد",
                   command=lambda: self.apply_rotate(3)).grid(
            row=2, column=0, sticky="ew", pady=3)
        ttk.Separator(tab, orient="horizontal").grid(
            row=3, column=0, sticky="ew", pady=6)
        ttk.Button(tab, text="آینه افقی (چپ-راست)",
                   command=lambda: self.apply_flip("h")).grid(
            row=4, column=0, sticky="ew", pady=3)
        ttk.Button(tab, text="آینه عمودی (بالا-پایین)",
                   command=lambda: self.apply_flip("v")).grid(
            row=5, column=0, sticky="ew", pady=3)

    def _build_tab_filters(self):
        tab = ttk.Frame(self.notebook, padding=10)
        self.notebook.add(tab, text="فیلترها")

        ttk.Label(tab, text="نوع فیلتر:").grid(row=0, column=0, sticky="e", pady=4)
        self.flt_op = tk.StringVar(value="mean")
        ttk.Combobox(
            tab, textvariable=self.flt_op,
            values=[
                "mean", "median",
                "sobel_magnitude", "sobel_gx", "sobel_gy",
                "equalize", "gamma",
            ],
            state="readonly", width=18
        ).grid(row=0, column=1, sticky="w")

        ttk.Label(tab, text="گاما (برای Gamma):").grid(
            row=1, column=0, sticky="e", pady=4)
        self.gamma_val = tk.DoubleVar(value=1.0)
        ttk.Entry(tab, textvariable=self.gamma_val, width=8).grid(
            row=1, column=1, sticky="w")

        ttk.Button(tab, text="اعمال فیلتر",
                   command=self.apply_filter).grid(
            row=2, column=0, columnspan=2, pady=10, sticky="ew")

        note = ttk.Label(
            tab,
            text="نکته: گاما با γ<1 روشن‌تر و با γ>1 تیره‌تر می‌کند.\n"
                 "یکسان‌سازی هیستوگرام روی نسخه خاکستری اعمال می‌شود.",
            foreground="#555", justify="right"
        )
        note.grid(row=3, column=0, columnspan=2, sticky="w", pady=6)

    # ---------------- Helpers ----------------
    def _require_orig(self) -> bool:
        if self.orig_img is None:
            messagebox.showwarning("هشدار", "ابتدا یک تصویر بارگذاری کنید.")
            return False
        return True

    def _show_pil(self, label: ttk.Label, pil_img: Image.Image) -> Image.Image:
        disp = pil_img.copy()
        disp.thumbnail((MAX_CANVAS, MAX_CANVAS), Image.LANCZOS)
        photo = ImageTk.PhotoImage(disp)
        label.configure(image=photo, text="")
        label.image = photo  # keep reference
        return photo

    def _set_output(self, img: np.ndarray, msg: str = "انجام شد"):
        self.out_img = img
        pil = np_to_pil(img)
        self._photo_out = self._show_pil(self.lbl_out, pil)
        self._update_histogram(self.orig_img, img)
        info = image_info(img)
        self.status_var.set(
            f"{msg} | خروجی: {info['width']}x{info['height']} | "
            f"کانال={info['channels']} | dtype={info['dtype']}"
        )

    def _update_histogram(self, before: np.ndarray, after: np.ndarray):
        g1 = before if before.ndim == 2 else bgr_to_gray(before)
        g2 = after if after.ndim == 2 else bgr_to_gray(after)

        self.ax1.clear()
        self.ax2.clear()
        self.ax1.bar(np.arange(256), histogram_gray(g1),
                     width=1.0, color="gray")
        self.ax2.bar(np.arange(256), histogram_gray(g2),
                     width=1.0, color="steelblue")
        self.ax1.set_title("Before")
        self.ax2.set_title("After")
        for ax in (self.ax1, self.ax2):
            ax.set_xlim(0, 255)
            ax.set_xlabel("Intensity")
            ax.set_ylabel("Count")
        self.fig.tight_layout()
        self.hist_canvas.draw()

    # ---------------- Actions ----------------
    def load_image_dialog(self):
        path = filedialog.askopenfilename(
            title="انتخاب تصویر",
            filetypes=[("Images", "*.png *.jpg *.jpeg *.bmp"),
                       ("All files", "*.*")]
        )
        if not path:
            return
        try:
            img = load_image(path)
        except Exception as e:
            messagebox.showerror("خطا", f"بارگذاری ناموفق بود:\n{e}")
            return

        self.current_path = path
        self.orig_img = img
        self.out_img = None

        pil = np_to_pil(img)
        self._photo_orig = self._show_pil(self.lbl_orig, pil)

        self.lbl_out.configure(image="", text="(خالی)")
        self.lbl_out.image = None

        info = image_info(img)
        self.info_var.set(
            f"ابعاد: {info['width']}x{info['height']} | "
            f"کانال: {info['channels']} | نوع: {info['dtype']}"
        )
        self.status_var.set(f"بارگذاری شد: {os.path.basename(path)}")
        self._update_histogram(img, img)

        self.crop_x1.set(0)
        self.crop_y1.set(0)
        self.crop_x2.set(info["width"])
        self.crop_y2.set(info["height"])

    def save_output_dialog(self):
        if self.out_img is None:
            messagebox.showwarning("هشدار", "هنوز خروجی‌ای تولید نشده است.")
            return
        path = filedialog.asksaveasfilename(
            title="ذخیره تصویر خروجی",
            defaultextension=".png",
            filetypes=[("PNG", "*.png"), ("JPEG", "*.jpg *.jpeg")]
        )
        if not path:
            return
        try:
            save_image(path, self.out_img)
            self.status_var.set(f"ذخیره شد: {path}")
        except Exception as e:
            messagebox.showerror("خطا", f"ذخیره ناموفق بود:\n{e}")

    def reset_output(self):
        if self.orig_img is None:
            return
        self.out_img = None
        self.lbl_out.configure(image="", text="(خالی)")
        self.lbl_out.image = None
        self._update_histogram(self.orig_img, self.orig_img)
        self.status_var.set("خروجی بازنشانی شد.")

    def apply_crop(self):
        if not self._require_orig():
            return
        try:
            out = crop(
                self.orig_img,
                self.crop_x1.get(), self.crop_y1.get(),
                self.crop_x2.get(), self.crop_y2.get(),
            )
            self._set_output(out, "کراپ اعمال شد")
        except Exception as e:
            messagebox.showerror("خطا در کراپ", str(e))

    def apply_resize(self):
        if not self._require_orig():
            return
        try:
            w = int(self.rs_w.get()) if self.rs_w.get().strip() else None
            h = int(self.rs_h.get()) if self.rs_h.get().strip() else None
        except ValueError:
            messagebox.showerror("خطا", "عرض/ارتفاع باید عدد صحیح باشند.")
            return

        try:
            m = self.rs_method.get()
            if m == "nearest":
                out = resize_nearest(self.orig_img, new_w=w, new_h=h)
                msg = "Resize Nearest"
            elif m == "bilinear":
                out = resize_bilinear(self.orig_img, new_w=w, new_h=h)
                msg = "Resize Bilinear"
            else:
                import cv2
                H, W = self.orig_img.shape[:2]
                if w is None:
                    w = int(round(W * h / H))
                if h is None:
                    h = int(round(H * w / W))
                out = cv2.resize(self.orig_img, (w, h),
                                 interpolation=cv2.INTER_LINEAR)
                msg = "Resize OpenCV"

            if self.rs_compare.get() and m in ("nearest", "bilinear"):
                H, W = self.orig_img.shape[:2]
                ww = w if w is not None else int(round(W * h / H))
                hh = h if h is not None else int(round(H * w / W))
                res = compare_with_opencv(self.orig_img, ww, hh, method=m)
                self._set_output(
                    out,
                    f"{msg} | mean_diff={res['mean_abs_diff']:.2f}, "
                    f"max={res['max_abs_diff']}"
                )
            else:
                self._set_output(out, msg)
        except Exception as e:
            messagebox.showerror("خطا در تغییر اندازه", str(e))

    def apply_colorspace(self):
        if not self._require_orig():
            return
        try:
            op = self.cs_op.get()
            img = self.orig_img
            if op == "gray":
                out = bgr_to_gray(img)
                msg = "RGB→Gray (وزنی)"
            elif op in ("hue", "saturation", "value"):
                hsv = bgr_to_hsv(img)
                idx = {"hue": 0, "saturation": 1, "value": 2}[op]
                ch = hsv[..., idx]
                if op == "hue":
                    ch = ch / 360.0
                out = np.clip(np.round(ch * 255.0), 0, 255).astype(np.uint8)
                msg = f"کانال {op}"
            elif op.startswith("channel_"):
                name = op.split("_")[1]
                if img.ndim != 3:
                    raise ValueError("تصویر تک‌کاناله است.")
                out = split_channels(img, order="bgr")[name]
                msg = f"کانال {name}"
            else:
                raise ValueError("عملیات نامعتبر")
            self._set_output(out, msg)
        except Exception as e:
            messagebox.showerror("خطا در فضای رنگ", str(e))

    def apply_brightness(self):
        if not self._require_orig():
            return
        try:
            alpha = float(self.br_alpha.get())
            beta = float(self.br_beta.get())
            out = adjust_brightness_contrast(
                self.orig_img, alpha=alpha, beta=beta)
            self._set_output(out, f"روشنایی/کنتراست (α={alpha}, β={beta})")
        except Exception as e:
            messagebox.showerror("خطا در روشنایی/کنتراست", str(e))

    def apply_color_add(self):
        if not self._require_orig():
            return
        try:
            if self.orig_img.ndim != 3 or self.orig_img.shape[2] != 3:
                raise ValueError("تنظیم رنگ فقط برای تصاویر رنگی (3 کاناله) است.")
            out = adjust_all_add(
                self.orig_img,
                b_delta=float(self.ca_b.get()),
                g_delta=float(self.ca_g.get()),
                r_delta=float(self.ca_r.get()),
            )
            self._set_output(out, "تنظیم رنگ افزایشی")
        except Exception as e:
            messagebox.showerror("خطا در تنظیم رنگ", str(e))

    def apply_color_effect(self):
        if not self._require_orig():
            return
        try:
            if self.orig_img.ndim != 3 or self.orig_img.shape[2] != 3:
                raise ValueError("افکت رنگی فقط برای تصاویر رنگی است.")
            eff = self.ca_effect.get()
            out = apply_color_effect(self.orig_img, eff)
            self._set_output(out, f"افکت {eff}")
        except Exception as e:
            messagebox.showerror("خطا در افکت رنگ", str(e))

    def apply_rotate(self, k: int):
        if not self._require_orig():
            return
        try:
            out = rotate_90(self.orig_img, k=k)
            self._set_output(out, f"چرخش {k * 90} درجه")
        except Exception as e:
            messagebox.showerror("خطا در چرخش", str(e))

    def apply_flip(self, direction: str):
        if not self._require_orig():
            return
        try:
            out = (flip_horizontal(self.orig_img) if direction == "h"
                   else flip_vertical(self.orig_img))
            self._set_output(out, "آینه افقی" if direction == "h"
                             else "آینه عمودی")
        except Exception as e:
            messagebox.showerror("خطا در آینه", str(e))

    def apply_filter(self):
        if not self._require_orig():
            return
        try:
            op = self.flt_op.get()
            if op == "mean":
                out = mean_filter(self.orig_img)
                msg = "فیلتر میانگین ۳×۳"
            elif op == "median":
                out = median_filter(self.orig_img)
                msg = "فیلتر میانه ۳×۳"
            elif op == "sobel_magnitude":
                out = sobel_magnitude(self.orig_img)
                msg = "سوبل — شدت"
            elif op == "sobel_gx":
                out = sobel_x_vis(self.orig_img)
                msg = "سوبل Gx"
            elif op == "sobel_gy":
                out = sobel_y_vis(self.orig_img)
                msg = "سوبل Gy"
            elif op == "equalize":
                g = (self.orig_img if self.orig_img.ndim == 2
                     else bgr_to_gray(self.orig_img))
                out = histogram_equalization(g)
                msg = "یکسان‌سازی هیستوگرام"
            elif op == "gamma":
                gv = float(self.gamma_val.get())
                out = gamma_correction(self.orig_img, gamma=gv)
                msg = f"Gamma Correction (γ={gv})"
            else:
                raise ValueError("فیلتر نامعتبر")
            self._set_output(out, msg)
        except Exception as e:
            messagebox.showerror("خطا در فیلتر", str(e))


def main():
    root = tk.Tk()
    ImageToolboxGUI(root)
    root.mainloop()


if __name__ == "__main__":
    main()