"""Element-id label maps: which SVG element is visible at each pixel.

Every drawable element is recoloured with a unique opaque colour (its index+1
encoded as 24-bit RGB) and the document is rendered without anti-aliasing.
This gives, per pixel, the top-most visible element. It is the basis for
background detection, transparency restore and motion tracking.
"""
from __future__ import annotations

import copy
import re
from typing import Dict, List, Sequence, Tuple

import numpy as np
from lxml import etree

from .render import render_rgba
from .svgio import SVG_NS, XLINK_NS, clone, iter_drawables, local, parse, tostring

_PAINT_KEYS = ("fill", "stroke")


def _style_dict(style: str) -> Dict[str, str]:
    out: Dict[str, str] = {}
    for decl in style.split(";"):
        if ":" in decl:
            k, v = decl.split(":", 1)
            out[k.strip()] = v.strip()
    return out


def _style_str(d: Dict[str, str]) -> str:
    return ";".join(f"{k}:{v}" for k, v in d.items())


def _effective(el, key: str):
    """Nearest declared value of a presentation property (attr or inline style)."""
    node = el
    while node is not None and isinstance(node.tag, str):
        st = _style_dict(node.get("style", ""))
        if key in st:
            return st[key]
        if node.get(key) is not None:
            return node.get(key)
        node = node.getparent()
    return None


def _id_color(i: int) -> str:
    v = i + 1
    return f"#{(v >> 16) & 255:02x}{(v >> 8) & 255:02x}{v & 255:02x}"


def _recolor_descendants(node, color: str) -> None:
    """Paint every descendant that declares its own fill/stroke (tspan, shapes of an
    expanded <use>) with ``color``; 'none' stays 'none'."""
    for d in node.iter():
        if d is node or not isinstance(d.tag, str):
            continue
        st = _style_dict(d.get("style", ""))
        for k in _PAINT_KEYS:
            v = st.get(k, d.get(k))
            if v is not None:
                st[k] = "none" if v.strip() == "none" else color
            d.attrib.pop(k, None)
        if st:
            d.set("style", _style_str(st))


def _expand_use(root, el, depth: int = 0):
    """Replace ``<use>`` by a <g> holding a copy of what it references, so labels can
    recolour the referenced shapes (their own fill/stroke would otherwise win over the
    colour set on <use>, and the element would get no or a wrong label). Returns the
    replacement element (or ``el`` itself when the reference cannot be resolved)."""
    href = el.get("href") or el.get(f"{{{XLINK_NS}}}href") or ""
    if not href.startswith("#") or depth > 4:
        return el
    target = next((t for t in root.iter() if isinstance(t.tag, str) and t.get("id") == href[1:]), None)
    if target is None or target is el:
        return el
    g = etree.Element(f"{{{SVG_NS}}}g")
    tf = (el.get("transform") or "").strip()
    x, y = el.get("x", "0"), el.get("y", "0")
    g.set("transform", f"{tf} translate({x},{y})".strip())
    for k in ("style", "fill", "stroke", "stroke-width", "clip-path"):
        if el.get(k) is not None:
            g.set(k, el.get(k))
    body = copy.deepcopy(target)
    if local(body.tag) in ("symbol", "svg"):  # approximate: drop the nested viewport
        body.tag = f"{{{SVG_NS}}}g"
        for k in ("viewBox", "x", "y", "width", "height", "preserveAspectRatio"):
            body.attrib.pop(k, None)
    for d in body.iter():
        if isinstance(d.tag, str):
            d.attrib.pop("id", None)
    g.append(body)
    for inner in [u for u in body.iter() if isinstance(u.tag, str) and local(u.tag) == "use"]:
        _expand_use(root, inner, depth + 1)
    el.getparent().replace(el, g)
    return g


def label_svg(svg: str, skip: Sequence[int] = ()) -> Tuple[str, int]:
    """Return a recoloured copy of ``svg`` and the number of labelled elements.
    Drawables in ``skip`` (iter_drawables indices) are made non-painting, so the
    element beneath them owns those pixels."""
    skip = set(skip)
    root = clone(parse(svg))
    # neutralise anything that blends colours
    for el in root.iter():
        if not isinstance(el.tag, str):
            continue
        for attr in ("opacity", "fill-opacity", "stroke-opacity", "filter", "mask"):
            el.attrib.pop(attr, None)
        if "style" in el.attrib:
            st = _style_dict(el.get("style"))
            for k in ("opacity", "fill-opacity", "stroke-opacity", "filter", "mask", "mix-blend-mode"):
                st.pop(k, None)
            el.set("style", _style_str(st))
    els = list(iter_drawables(root))
    for i, el in enumerate(els):
        color = "none" if i in skip else _id_color(i)
        fill = _effective(el, "fill")
        stroke = _effective(el, "stroke")
        tag = local(el.tag)
        has_fill = tag not in ("line",) and (fill is None or fill.strip() != "none")
        has_stroke = stroke is not None and stroke.strip() != "none"
        st = _style_dict(el.get("style", ""))
        if i in skip:
            has_fill = has_stroke = False
        st["fill"] = color if has_fill else "none"
        st["stroke"] = color if has_stroke else "none"
        st["opacity"] = "1"
        el.set("style", _style_str(st))
        for k in _PAINT_KEYS:
            el.attrib.pop(k, None)
        if tag == "use":
            el = _expand_use(root, el)
        _recolor_descendants(el, color)
    # drop <style> blocks so class rules cannot recolour labels
    for st_el in [e for e in root.iter() if local(e.tag) == "style"]:
        st_el.getparent().remove(st_el)
    return tostring(root), len(els)


def label_map(svg: str, width: int, height: int, skip: Sequence[int] = ()) -> Tuple[np.ndarray, int]:
    """HxW int32 map: -1 background, otherwise index into iter_drawables order.
    ``skip``: drawables to leave out (see ``translucent_elements``)."""
    lsvg, n = label_svg(svg, skip)
    rgba = render_rgba(lsvg, width, height, crisp=True).astype(np.int64)
    ids = (rgba[..., 0] << 16) + (rgba[..., 1] << 8) + rgba[..., 2] - 1
    ids[rgba[..., 3] < 128] = -1
    ids[ids >= n] = -1  # stray colours from any residual blending
    return ids.astype(np.int32), n


def translucent_elements(svg: str, size: int = 256, alpha: int = 128, share: float = 0.5) -> List[int]:
    """Drawables that are mostly see-through: rendered on their own, more than
    ``share`` of their geometric footprint has alpha < ``alpha``. Photo-style
    SVGs often end with full-canvas vignettes / light overlays (a radial gradient
    with near-transparent stops, low opacity); the opaque label render would make
    them own every pixel. Pass the result as ``label_map(..., skip=...)``."""
    root0 = parse(svg)
    from .svgio import viewbox
    vx, vy, vw, vh = viewbox(root0)
    s = size / max(vw, vh)
    W, H = max(8, round(vw * s)), max(8, round(vh * s))
    n = len(list(iter_drawables(root0)))
    out = []
    for k in range(n):
        root = clone(root0)
        for j, el in enumerate(list(iter_drawables(root))):
            if j != k:
                el.getparent().remove(el)
        solo = tostring(root)
        geo = render_rgba(label_svg(solo)[0], W, H, crisp=True)[..., 3] >= 128
        if not geo.any():
            continue
        a = render_rgba(solo, W, H)[..., 3]
        if (a[geo] < alpha).mean() > share:
            out.append(k)
    return out


def coverage(ids: np.ndarray, n: int) -> np.ndarray:
    """Visible pixel count per element."""
    valid = ids[ids >= 0]
    return np.bincount(valid, minlength=n)[:n]


def _parse_color(c: str):
    if not c:
        return None
    c = c.strip().lower()
    named = {"white": (255, 255, 255), "black": (0, 0, 0), "gray": (128, 128, 128), "grey": (128, 128, 128)}
    if c in named:
        return named[c]
    m = re.fullmatch(r"#([0-9a-f]{6})", c)
    if m:
        v = int(m.group(1), 16)
        return (v >> 16 & 255, v >> 8 & 255, v & 255)
    m = re.fullmatch(r"#([0-9a-f]{3})", c)
    if m:
        return tuple(int(ch * 2, 16) for ch in m.group(1))
    m = re.fullmatch(r"rgb\(\s*(\d+)\s*,\s*(\d+)\s*,\s*(\d+)\s*\)", c)
    if m:
        return tuple(int(x) for x in m.groups())
    return None


def find_background(svg: str, width: int, height: int, max_lookahead: int = 4,
                    min_extent: float = 0.95) -> List[int]:
    """Indices of leading elements that act as a full-canvas backdrop.

    An element qualifies if it is among the first ``max_lookahead`` drawables,
    would cover >= ``min_extent`` of the canvas on its own, and has a flat fill.
    """
    root = parse(svg)
    els = list(iter_drawables(root))
    out: List[int] = []
    for i, el in enumerate(els[:max_lookahead]):
        fill = _effective(el, "fill")
        if fill is None or _parse_color(fill) is None:
            continue
        # render the element alone to measure its footprint
        solo = clone(root)
        solo_els = list(iter_drawables(solo))
        for j, other in enumerate(solo_els):
            if j != i:
                other.getparent().remove(other)
        sid, _ = label_map(tostring(solo), max(32, width // 4), max(32, height // 4))
        if (sid >= 0).mean() >= min_extent:
            out.append(i)
    return out


def remove_elements(svg: str, indices: List[int]) -> str:
    root = parse(svg)
    els = list(iter_drawables(root))
    for i in sorted(set(indices), reverse=True):
        if 0 <= i < len(els):
            els[i].getparent().remove(els[i])
    return tostring(root)


def restore_transparency(svg: str, alpha: np.ndarray, min_transparent_share: float = 0.9) -> Tuple[str, int]:
    """Make the SVG transparent where the source PNG was transparent.

    1. remove full-canvas backdrop elements;
    2. remove elements whose visible pixels lie >= ``min_transparent_share``
       inside the source's fully transparent region (the white fill the model
       drew where alpha was 0).
    """
    h, w = alpha.shape
    bg = find_background(svg, w, h)
    svg = remove_elements(svg, bg)
    ids, n = label_map(svg, w, h)
    transparent = alpha < 16
    total = coverage(ids, n)
    inside = np.bincount(ids[(ids >= 0) & transparent], minlength=n)[:n]
    drop = [i for i in range(n) if total[i] > 0 and inside[i] / total[i] >= min_transparent_share]
    return remove_elements(svg, drop), len(bg) + len(drop)
