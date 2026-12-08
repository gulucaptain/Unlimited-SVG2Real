from __future__ import annotations

import hashlib
import os
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np

DS = Path(os.environ.get("SVG2REAL_DATA", "data"))

LEVELS = ("L0", "L1", "L2", "L3")
INSTRUCTION = "Turn this flat vector illustration into a realistic photograph, keep the layout, shapes and colors."

# ~1 MP buckets (w, h), sides multiple of 16 (VAE x8, patchify x2). Scale 0.5 gives the 512-level set.
BUCKETS_1024 = [(1024, 1024), (896, 1184), (1184, 896), (832, 1248), (1248, 832),
                (768, 1344), (1344, 768), (704, 1408), (1408, 704)]


def buckets(res: int) -> list[tuple[int, int]]:
    s = res / 1024
    return [(int(round(w * s / 16)) * 16, int(round(h * s / 16)) * 16) for w, h in BUCKETS_1024]


def nearest_bucket(w: int, h: int, res: int) -> tuple[int, int]:
    ar = np.log(w / h)
    return min(buckets(res), key=lambda b: abs(np.log(b[0] / b[1]) - ar))


def shard_dir(root: Path, pid: str) -> Path:
    return root / hashlib.sha1(pid.encode()).hexdigest()[:2]


def photo_path(pid: str, source: str = "pexels") -> Path:
    return shard_dir(DS / "images" / source, pid) / f"{pid}.jpg"


def svg_path(pid: str, level: str = "L0", source: str = "pexels") -> Path:
    suffix = ".svg" if level == "L0" else f".{level}.svg"
    return shard_dir(DS / "svg" / source, pid) / f"{pid}{suffix}"


def split_of(pid: str) -> str:
    """Hash split train / val / test = 98 / 1 / 1 (the plan's protocol)."""
    h = int(hashlib.sha1(("split:" + pid).encode()).hexdigest()[:8], 16) % 100
    return "val" if h == 98 else "test" if h == 99 else "train"


@dataclass
class Crop:
    """Cover-resize of a (W, H) image to (cw, ch), then the window (x, y, bw, bh) is the bucket."""
    cw: int
    ch: int
    x: int
    y: int
    bw: int
    bh: int


def plan_crop(w: int, h: int, bw: int, bh: int, rng: np.random.Generator | None = None) -> Crop:
    s = max(bw / w, bh / h)
    cw, ch = max(bw, int(np.ceil(w * s))), max(bh, int(np.ceil(h * s)))
    if rng is None:
        x, y = (cw - bw) // 2, (ch - bh) // 2
    else:
        x, y = int(rng.integers(0, cw - bw + 1)), int(rng.integers(0, ch - bh + 1))
    return Crop(cw, ch, x, y, bw, bh)


def apply_crop(arr: np.ndarray, c: Crop) -> np.ndarray:
    return arr[c.y:c.y + c.bh, c.x:c.x + c.bw]


def render_condition(svg: str, c: Crop, gbuf: bool):
    """Flat RGB render (and G-buffer) of the SVG at the cover size, cropped to the bucket.

    Returns rgb uint8 (h, w, 3) and, if gbuf, ids int32 (h, w) path-id map (-1 = none,
    translucent overlays skipped), order float32 (h, w) in (0, 1], edge uint8 (h, w).
    """
    from usvg_studio.render import render_rgb

    rgb = apply_crop(render_rgb(svg, c.cw, c.ch), c)
    if not gbuf:
        return rgb, None
    from usvg_studio.labelmap import label_map, translucent_elements

    skip = translucent_elements(svg, size=256)
    ids, n = label_map(svg, c.cw, c.ch, skip=skip)
    ids = apply_crop(ids, c).astype(np.int32)
    order = np.where(ids >= 0, (ids + 1) / max(n, 1), 0).astype(np.float32)
    e = np.zeros(ids.shape, bool)
    e[:, 1:] |= ids[:, 1:] != ids[:, :-1]
    e[1:, :] |= ids[1:, :] != ids[:-1, :]
    return rgb, dict(ids=ids, order=order, edge=e.astype(np.uint8))
