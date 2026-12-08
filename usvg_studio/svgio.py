"""Parsing, repair and clean-up of raw Unlimited-SVG output."""
from __future__ import annotations

import copy
import re
from dataclasses import dataclass, field
from typing import Iterator, List, Optional, Tuple

from lxml import etree

from .preprocess import PadInfo

SVG_NS = "http://www.w3.org/2000/svg"
XLINK_NS = "http://www.w3.org/1999/xlink"
DRAWABLE = {"path", "rect", "circle", "ellipse", "line", "polyline", "polygon", "text", "image", "use"}
NON_RENDERED = {"defs", "clipPath", "mask", "pattern", "symbol", "marker", "linearGradient",
                "radialGradient", "filter", "style", "title", "desc", "metadata"}

_TAG_END = re.compile(r"/>|</[A-Za-z][^<>]*>")


def local(tag) -> str:
    if not isinstance(tag, str):
        return ""
    return tag.rsplit("}", 1)[-1]


@dataclass
class Extracted:
    svg: str
    truncated: bool  # model stopped before </svg>
    repaired: bool  # we had to drop / close something
    notes: List[str] = field(default_factory=list)


def extract_svg(raw: str) -> Extracted:
    """Pull the <svg>...</svg> block out of raw model text, repairing truncation.

    Truncated output (no ``</svg>``) is cut back to the last complete element
    and closed with lxml's recovering parser.
    """
    notes: List[str] = []
    start = raw.find("<svg")
    if start < 0:
        raise ValueError("no <svg> found in model output")
    m = re.search(r"</svg\s*>", raw[start:])
    if m:
        body = raw[start:start + m.end()]
        truncated = False
    else:
        truncated = True
        body = raw[start:]
        last = None
        for last in _TAG_END.finditer(body):
            pass
        if last is None:
            raise ValueError("truncated output contains no complete element")
        body = body[: last.end()]
        notes.append(f"truncated: kept {len(body)}/{len(raw) - start} chars")
    body = _ensure_namespaces(body)
    parser = etree.XMLParser(recover=True, huge_tree=True, remove_blank_text=False)
    root = etree.fromstring(body.encode("utf-8"), parser)
    if root is None or local(root.tag) != "svg":
        raise ValueError("could not parse an <svg> root")
    repaired = truncated or bool(parser.error_log)
    if parser.error_log:
        notes.append(f"parser recovered from {len(parser.error_log)} error(s)")
    return Extracted(svg=tostring(root), truncated=truncated, repaired=repaired, notes=notes)


def _ensure_namespaces(body: str) -> str:
    """Add the SVG / xlink namespace declarations if the model left them out."""
    m = re.match(r"<svg\b[^>]*>", body)
    if not m:
        return body
    head = m.group(0)
    add = ""
    if "xmlns=" not in head:
        add += f' xmlns="{SVG_NS}"'
    if "xlink:" in body and "xmlns:xlink" not in head:
        add += f' xmlns:xlink="{XLINK_NS}"'
    if not add:
        return body
    return head[:4] + add + head[4:] + body[len(head):]


def parse(svg: str) -> etree._Element:
    parser = etree.XMLParser(recover=True, huge_tree=True)
    return etree.fromstring(svg.encode("utf-8"), parser)


def tostring(root: etree._Element) -> str:
    return etree.tostring(root, encoding="unicode")


def _num(v: Optional[str]) -> Optional[float]:
    if v is None:
        return None
    m = re.match(r"\s*([-+]?\d*\.?\d+(?:[eE][-+]?\d+)?)", v)
    return float(m.group(1)) if m else None


def viewbox(root: etree._Element) -> Tuple[float, float, float, float]:
    vb = root.get("viewBox")
    if vb:
        parts = [float(p) for p in re.split(r"[\s,]+", vb.strip()) if p]
        if len(parts) == 4 and parts[2] > 0 and parts[3] > 0:
            return tuple(parts)  # type: ignore[return-value]
    w, h = _num(root.get("width")), _num(root.get("height"))
    if w and h:
        return (0.0, 0.0, w, h)
    raise ValueError("SVG has neither a usable viewBox nor width/height")


def iter_drawables(root: etree._Element) -> Iterator[etree._Element]:
    """Drawable leaf elements in paint order, skipping defs/clipPath/mask/... subtrees."""

    def walk(el):
        for child in el:
            name = local(child.tag)
            if not name or name in NON_RENDERED:
                continue
            if name in DRAWABLE:
                yield child
            elif name in ("g", "a", "switch", "svg"):
                yield from walk(child)

    yield from walk(root)


def unpad(svg: str, pad: PadInfo) -> str:
    """Crop the SVG back to the original image frame (drops the gray padding).

    The model sees a ``pad.canvas``-pixel square. Whatever coordinate system its
    SVG uses, we map canvas pixels to that system linearly through the viewBox.
    """
    root = parse(svg)
    mx, my, vw, vh = viewbox(root)
    kx, ky = vw / pad.canvas, vh / pad.canvas
    root.set("viewBox", f"{mx + pad.x0 * kx:.3f} {my + pad.y0 * ky:.3f} {pad.w * kx:.3f} {pad.h * ky:.3f}")
    root.set("width", str(pad.orig_w))
    root.set("height", str(pad.orig_h))
    root.attrib.pop("preserveAspectRatio", None)
    return tostring(root)


def dedupe_ids(svg: str) -> Tuple[str, int]:
    """Rename later duplicates of an ``id`` so every reference resolves like in a browser.

    The model sometimes reuses an id, e.g. ``<radialGradient id="plate">`` in <defs> and a
    ``<g id="plate">`` wrapper later. Browsers resolve ``url(#plate)`` to the first element
    in document order (the gradient); resvg does not, and the fill silently disappears.
    Keeping the first occurrence and renaming the rest makes every renderer agree.
    """
    root = parse(svg)
    seen: dict = {}
    renamed = 0
    for el in root.iter():
        if not isinstance(el.tag, str):
            continue
        i = el.get("id")
        if i is None:
            continue
        if i in seen:
            seen[i] += 1
            el.set("id", f"{i}__dup{seen[i]}")
            renamed += 1
        else:
            seen[i] = 1
    return (tostring(root), renamed) if renamed else (svg, 0)


def dedupe_repeats(svg: str, max_repeat: int = 2) -> Tuple[str, int]:
    """Drop runs of byte-identical consecutive siblings (degenerate decoding loops)."""
    root = parse(svg)
    removed = 0
    for parent in root.iter():
        prev, run = None, 0
        for child in list(parent):
            s = etree.tostring(child)
            if s == prev:
                run += 1
                if run >= max_repeat:
                    parent.remove(child)
                    removed += 1
                    continue
            else:
                prev, run = s, 0
    return tostring(root), removed


def round_numbers(svg: str, decimals: int = 2) -> str:
    """Shorten long float literals in attributes (lossless at screen scale)."""
    pat = re.compile(r"(-?\d+\.\d{%d})\d+" % decimals)
    root = parse(svg)
    for el in root.iter():
        for k, v in list(el.attrib.items()):
            if k in ("d", "points", "transform", "x", "y", "x1", "y1", "x2", "y2", "cx", "cy", "r",
                     "rx", "ry", "width", "height", "stroke-width", "viewBox"):
                el.set(k, pat.sub(r"\1", v))
    return tostring(root)


@dataclass
class SvgStats:
    bytes: int
    n_drawables: int
    n_paths: int
    n_primitives: int
    n_text: int
    n_groups: int
    tags: dict


def stats(svg: str) -> SvgStats:
    root = parse(svg)
    tags: dict = {}
    for el in iter_drawables(root):
        tags[local(el.tag)] = tags.get(local(el.tag), 0) + 1
    n_groups = sum(1 for el in root.iter() if local(el.tag) == "g")
    prim = sum(tags.get(t, 0) for t in ("rect", "circle", "ellipse", "line", "polyline", "polygon"))
    return SvgStats(bytes=len(svg.encode("utf-8")), n_drawables=sum(tags.values()), n_paths=tags.get("path", 0),
                    n_primitives=prim, n_text=tags.get("text", 0), n_groups=n_groups, tags=tags)


def clone(root: etree._Element) -> etree._Element:
    return copy.deepcopy(root)


_TF = re.compile(r"(matrix|translate|scale|rotate|skewX|skewY)\s*\(([^)]*)\)")


def parse_transform(s: Optional[str]):
    """SVG transform attribute -> 3x3 numpy matrix."""
    import math

    import numpy as np

    M = np.eye(3)
    if not s:
        return M
    for name, args in _TF.findall(s):
        v = [float(x) for x in re.split(r"[\s,]+", args.strip()) if x]
        if name == "matrix" and len(v) == 6:
            T = np.array([[v[0], v[2], v[4]], [v[1], v[3], v[5]], [0, 0, 1]])
        elif name == "translate":
            T = np.array([[1, 0, v[0]], [0, 1, v[1] if len(v) > 1 else 0], [0, 0, 1]])
        elif name == "scale":
            sx = v[0]
            sy = v[1] if len(v) > 1 else sx
            T = np.diag([sx, sy, 1.0])
        elif name == "rotate":
            a = math.radians(v[0])
            R = np.array([[math.cos(a), -math.sin(a), 0], [math.sin(a), math.cos(a), 0], [0, 0, 1]])
            if len(v) == 3:
                cx, cy = v[1], v[2]
                T = np.array([[1, 0, cx], [0, 1, cy], [0, 0, 1]]) @ R @ np.array([[1, 0, -cx], [0, 1, -cy], [0, 0, 1]])
            else:
                T = R
        elif name == "skewX":
            T = np.array([[1, math.tan(math.radians(v[0])), 0], [0, 1, 0], [0, 0, 1]])
        elif name == "skewY":
            T = np.array([[1, 0, 0], [math.tan(math.radians(v[0])), 1, 0], [0, 0, 1]])
        else:
            continue
        M = M @ T
    return M


def ctm(el) -> "np.ndarray":
    """Accumulated transform from ``el``'s coordinate system to root user space
    (includes ``el``'s own transform; nested <svg> viewports are ignored)."""
    import numpy as np

    chain = []
    node = el
    while node is not None and isinstance(node.tag, str) and local(node.tag) != "svg":
        chain.append(node.get("transform"))
        node = node.getparent()
    M = np.eye(3)
    for s in reversed(chain):
        M = M @ parse_transform(s)
    return M
