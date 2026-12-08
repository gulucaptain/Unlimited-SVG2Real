"""SVG rasterisation. resvg (via resvg-py) is preferred; cairosvg is a fallback."""
from __future__ import annotations

import io
import os
import subprocess
from functools import lru_cache
from typing import Optional

import numpy as np
from PIL import Image


@lru_cache(maxsize=1)
def _sans_family() -> Optional[str]:
    """A sans-serif family that is actually installed.

    The model writes ``font-family="Arial, Helvetica, sans-serif"``. resvg maps the generic
    ``sans-serif`` to Arial by default, so on machines without Arial (e.g. Linux servers)
    every <text> silently disappears from previews. Override with $USVG_SANS_FONT.
    """
    env = os.environ.get("USVG_SANS_FONT")
    if env:
        return env
    try:
        out = subprocess.run(["fc-match", "-f", "%{family[0]}", "sans-serif"], capture_output=True,
                             text=True, timeout=5)
        fam = out.stdout.strip()
        return fam or None
    except (OSError, subprocess.SubprocessError):
        return None  # macOS without fontconfig: resvg's Arial default exists there


def render_rgba(
    svg: str,
    width: Optional[int] = None,
    height: Optional[int] = None,
    background: Optional[str] = None,
    crisp: bool = False,
) -> np.ndarray:
    """Render ``svg`` to an HxWx4 uint8 array.

    ``crisp=True`` disables anti-aliasing (used for element-id label maps).
    """
    png: bytes
    try:
        import resvg_py

        sans = _sans_family()
        kwargs = dict(svg_string=svg, width=width, height=height, background=background,
                      sans_serif_family=sans, font_family=sans)
        if crisp:
            kwargs.update(shape_rendering="crisp_edges", text_rendering="optimize_speed",
                          image_rendering="optimize_speed")
        png = bytes(resvg_py.svg_to_bytes(**{k: v for k, v in kwargs.items() if v is not None}))
    except ImportError:  # pragma: no cover - fallback path
        import cairosvg

        png = cairosvg.svg2png(bytestring=svg.encode("utf-8"), output_width=width,
                               output_height=height, background_color=background)
    img = Image.open(io.BytesIO(png)).convert("RGBA")
    if width and height and img.size != (width, height):
        img = img.resize((width, height), Image.Resampling.NEAREST if crisp else Image.Resampling.BICUBIC)
    return np.array(img)


def render_rgb(svg: str, width: Optional[int] = None, height: Optional[int] = None,
               background: str = "#ffffff") -> np.ndarray:
    return render_rgba(svg, width, height, background=background)[..., :3]


def to_pil(arr: np.ndarray) -> Image.Image:
    return Image.fromarray(arr)
