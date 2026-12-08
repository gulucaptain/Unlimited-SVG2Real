"""Input preparation that matches the official Unlimited-SVG inference scripts.

The official scripts (github.com/baidu/Unlimited-SVG, commit 7dca319) do:
  1. EXIF transpose
  2. composite alpha onto white
  3. ImageOps.pad to 2048x2048, bicubic, gray (127,127,127) border, centered

We reproduce that exactly and additionally return the pad geometry and the
original alpha mask, so the SVG can later be cropped back to the original
frame and (optionally) made transparent again.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np
from PIL import Image, ImageOps

CANVAS = 2048
PAD_COLOR = (127, 127, 127)


@dataclass
class PadInfo:
    """Where the original image sits inside the square model canvas."""

    orig_w: int
    orig_h: int
    canvas: int  # side length of the square canvas fed to the model
    x0: int  # left offset of the resized image inside the canvas
    y0: int
    w: int  # resized width inside the canvas
    h: int

    def as_dict(self) -> dict:
        return dict(self.__dict__)


@dataclass
class Prepared:
    image: Image.Image  # RGB, canvas x canvas, ready for the model
    pad: PadInfo
    alpha: Optional[np.ndarray]  # HxW uint8 alpha of the ORIGINAL image, or None


def has_alpha(image: Image.Image) -> bool:
    return image.mode in ("RGBA", "LA", "PA") or "transparency" in image.info


def flatten_alpha(image: Image.Image) -> Image.Image:
    """Composite transparent pixels onto white (same as the official scripts)."""
    if not has_alpha(image):
        return image.convert("RGB")
    rgba = image.convert("RGBA")
    white = Image.new("RGB", rgba.size, (255, 255, 255))
    white.paste(rgba, mask=rgba.getchannel("A"))
    return white


def pad_geometry(w: int, h: int, canvas: int = CANVAS) -> PadInfo:
    """Replicates PIL.ImageOps.pad(centering=(0.5, 0.5)) placement."""
    im_ratio = w / h
    if im_ratio > 1:  # wider than tall -> fit width
        nw, nh = canvas, round(canvas / im_ratio)
        x0, y0 = 0, round((canvas - nh) * 0.5)
    elif im_ratio < 1:
        nw, nh = round(canvas * im_ratio), canvas
        x0, y0 = round((canvas - nw) * 0.5), 0
    else:
        nw, nh, x0, y0 = canvas, canvas, 0, 0
    return PadInfo(orig_w=w, orig_h=h, canvas=canvas, x0=x0, y0=y0, w=nw, h=nh)


def prepare(image: Image.Image, canvas: int = CANVAS) -> Prepared:
    image = ImageOps.exif_transpose(image)
    alpha = np.array(image.convert("RGBA").getchannel("A")) if has_alpha(image) else None
    if alpha is not None and alpha.min() == 255:
        alpha = None  # RGBA but fully opaque: treat as opaque, keep its background
    rgb = flatten_alpha(image)
    padded = ImageOps.pad(rgb, (canvas, canvas), method=Image.Resampling.BICUBIC, color=PAD_COLOR)
    return Prepared(image=padded, pad=pad_geometry(rgb.width, rgb.height, canvas), alpha=alpha)
