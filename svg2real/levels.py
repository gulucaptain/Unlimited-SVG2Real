from __future__ import annotations

import re
from typing import Dict, List, Tuple

import cv2
import numpy as np
from lxml import etree


from usvg_studio.labelmap import label_map, translucent_elements
from usvg_studio.render import render_rgb
from usvg_studio.svgio import iter_drawables, local, parse, tostring, viewbox

# ---------------------------------------------------------------- colour helpers
_HEX = re.compile(r"#([0-9a-fA-F]{6}|[0-9a-fA-F]{3})\b")
_RGBF = re.compile(r"rgb\(\s*([\d.]+%?)\s*,\s*([\d.]+%?)\s*,\s*([\d.]+%?)\s*\)")
_COLOR_KEYS = ("fill", "stroke", "stop-color", "flood-color", "lighting-color", "color")


def _hex_to_rgb(h: str) -> Tuple[int, int, int]:
    h = h.lstrip("#")
    if len(h) == 3:
        h = "".join(c * 2 for c in h)
    return int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)


def _rgb_to_hex(c) -> str:
    return "#%02x%02x%02x" % tuple(int(np.clip(round(v), 0, 255)) for v in c)


def rgb2lab(rgb: np.ndarray) -> np.ndarray:
    a = np.asarray(rgb, np.float32).reshape(-1, 1, 3) / 255.0
    return cv2.cvtColor(a, cv2.COLOR_RGB2Lab).reshape(-1, 3)


def lab2rgb(lab: np.ndarray) -> np.ndarray:
    a = np.asarray(lab, np.float32).reshape(-1, 1, 3)
    return np.clip(cv2.cvtColor(a, cv2.COLOR_Lab2RGB).reshape(-1, 3) * 255.0, 0, 255)


def kmeans_palette(colors: np.ndarray, weights: np.ndarray, k: int, seed: int = 0) -> np.ndarray:
    """Weighted k-means in Lab. Returns (<=k, 3) RGB palette."""
    uniq, inv = np.unique(np.round(colors).astype(np.int32), axis=0, return_inverse=True)
    w = np.bincount(inv.ravel(), weights=weights, minlength=len(uniq)).astype(np.float64)
    if len(uniq) <= k:
        return uniq.astype(np.float32)
    lab = rgb2lab(uniq).astype(np.float64)
    rng = np.random.default_rng(seed)
    # k-means++ init (weighted)
    cent = [lab[rng.choice(len(lab), p=w / w.sum())]]
    for _ in range(k - 1):
        d = np.min(((lab[:, None] - np.array(cent)[None]) ** 2).sum(-1), axis=1) * w
        cent.append(lab[rng.choice(len(lab), p=d / d.sum())] if d.sum() > 0 else lab[rng.integers(len(lab))])
    cent = np.array(cent)
    for _ in range(30):
        lbl = np.argmin(((lab[:, None] - cent[None]) ** 2).sum(-1), axis=1)
        new = cent.copy()
        for j in range(k):
            m = lbl == j
            if w[m].sum() > 0:
                new[j] = (lab[m] * w[m, None]).sum(0) / w[m].sum()
        if np.allclose(new, cent, atol=1e-3):
            break
        cent = new
    return lab2rgb(cent)


def nearest(colors: np.ndarray, palette: np.ndarray) -> np.ndarray:
    a, b = rgb2lab(colors), rgb2lab(palette)
    return np.argmin(((a[:, None] - b[None]) ** 2).sum(-1), axis=1)


# ---------------------------------------------------------------- analysis
def analyze(svg: str, size: int = 512):
    root = parse(svg)
    _, _, vw, vh = viewbox(root)
    s = size / max(vw, vh)
    W, H = max(8, round(vw * s)), max(8, round(vh * s))
    skip = translucent_elements(svg, size=256)
    ids, n = label_map(svg, W, H, skip=skip)
    rgb = render_rgb(svg, W, H)
    return ids, n, rgb, skip


# ---------------------------------------------------------------- L1
def make_l1(svg: str, min_area: float = 0.0005, k: int = 64) -> Tuple[str, Dict]:
    ids, n, rgb, skip = analyze(svg)
    area = np.bincount(ids[ids >= 0].ravel(), minlength=n) / ids.size
    root = parse(svg)
    els = list(iter_drawables(root))
    drop = [i for i in range(n) if area[i] < min_area and i not in skip]
    for i in sorted(drop, reverse=True):
        el = els[i]
        if el.getparent() is not None:
            el.getparent().remove(el)
    # palette from literal colours, weighted by the visible area of the element using them
    lits: List[Tuple[np.ndarray, float]] = []
    kept = [e for i, e in enumerate(els) if i not in set(drop)]
    area_of = {id(e): area[i] for i, e in enumerate(els)}

    def literal_colors(val: str):
        out = [_hex_to_rgb(m.group(0)) for m in _HEX.finditer(val)]
        for m in _RGBF.finditer(val):
            out.append(tuple(float(x[:-1]) * 2.55 if x.endswith("%") else float(x) for x in m.groups()))
        return out

    for el in root.iter():
        if not isinstance(el.tag, str):
            continue
        wgt = max(area_of.get(id(el), 0.0), 1e-4)
        for key in _COLOR_KEYS + ("style",):
            v = el.get(key)
            if v:
                for c in literal_colors(v):
                    lits.append((np.array(c, np.float32), wgt))
    if not lits:
        return tostring(root), dict(n_in=n, n_out=len(kept), dropped=len(drop), colors=0)
    cols = np.stack([c for c, _ in lits])
    wts = np.array([w for _, w in lits])
    pal = kmeans_palette(cols, wts, k)
    pal_hex = [_rgb_to_hex(p) for p in pal]

    def q(m) -> str:
        c = np.array([_hex_to_rgb(m.group(0))], np.float32)
        return pal_hex[int(nearest(c, pal)[0])]

    def q_rgb(m) -> str:
        c = np.array([[float(x[:-1]) * 2.55 if x.endswith("%") else float(x) for x in m.groups()]], np.float32)
        return pal_hex[int(nearest(c, pal)[0])]

    for el in root.iter():
        if not isinstance(el.tag, str):
            continue
        for key in _COLOR_KEYS + ("style",):
            v = el.get(key)
            if v:
                el.set(key, _RGBF.sub(q_rgb, _HEX.sub(q, v)))
    out = tostring(root)
    return out, dict(n_in=n, n_out=len(list(iter_drawables(parse(out)))), dropped=len(drop), colors=len(pal_hex))


# ---------------------------------------------------------------- L2 / L3
def _components(cmap: np.ndarray):
    """4-connected components of a colour-index map -> (labels HxW, colour per label)."""
    lab = np.zeros(cmap.shape, np.int32)
    col = []
    nxt = 0
    for c in np.unique(cmap):
        m = (cmap == c).astype(np.uint8)
        k, cc = cv2.connectedComponents(m, connectivity=4)
        sel = cc > 0
        lab[sel] = cc[sel] + nxt - 1
        col += [c] * (k - 1)
        nxt += k - 1
    return lab, np.array(col, np.int32)


def _merge_small(lab: np.ndarray, col: np.ndarray, max_regions: int, min_px: int):
    """Merge the smallest regions into their most-bordering neighbour."""
    n = len(col)
    area = np.bincount(lab.ravel(), minlength=n).astype(np.int64)
    alive = area > 0
    parent = np.arange(n)
    # boundary pairs (4-neighbourhood), counted once
    pairs = []
    for a, b in ((lab[:, :-1], lab[:, 1:]), (lab[:-1, :], lab[1:, :])):
        m = a != b
        pairs.append(np.stack([a[m], b[m]], 1))
    pairs = np.concatenate(pairs)
    pairs = np.sort(pairs, axis=1)
    key, cnt = np.unique(pairs[:, 0].astype(np.int64) * n + pairs[:, 1], return_counts=True)
    nb: List[Dict[int, int]] = [dict() for _ in range(n)]
    for kk, c in zip(key, cnt):
        i, j = int(kk // n), int(kk % n)
        nb[i][j] = nb[i].get(j, 0) + int(c)
        nb[j][i] = nb[j].get(i, 0) + int(c)
    import heapq

    heap = [(int(area[i]), i) for i in range(n) if alive[i]]
    heapq.heapify(heap)
    count = int(alive.sum())
    while heap:
        a, i = heapq.heappop(heap)
        if not alive[i] or a != area[i]:
            continue
        if count <= max_regions and a >= min_px:
            break
        if not nb[i]:
            continue
        j = max(nb[i].items(), key=lambda kv: kv[1])[0]
        # merge i into j
        parent[i] = j
        alive[i] = False
        area[j] += area[i]
        for k2, c in nb[i].items():
            if k2 == j:
                continue
            nb[k2].pop(i, None)
            nb[k2][j] = nb[k2].get(j, 0) + c
            nb[j][k2] = nb[j].get(k2, 0) + c
        nb[j].pop(i, None)
        nb[i] = {}
        count -= 1
        heapq.heappush(heap, (int(area[j]), j))
    # resolve parents
    root_of = np.arange(n)
    for i in range(n):
        r = i
        while parent[r] != r:
            r = parent[r]
        root_of[i] = r
    lab2 = root_of[lab]
    # adjacent regions of the same colour that became neighbours stay separate paths only if
    # they are not touching; merge touching same-colour regions now
    return lab2, col


def _merge_same_color(lab: np.ndarray, col: np.ndarray):
    n = len(col)
    parent = np.arange(n)

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for a, b in ((lab[:, :-1], lab[:, 1:]), (lab[:-1, :], lab[1:, :])):
        m = (a != b) & (col[a] == col[b])
        for i, j in np.unique(np.stack([a[m], b[m]], 1), axis=0):
            ri, rj = find(int(i)), find(int(j))
            if ri != rj:
                parent[ri] = rj
    roots = np.array([find(i) for i in range(n)])
    return roots[lab]


def _smooth_d(pts: np.ndarray) -> str:
    """Closed midpoint-quadratic B-spline through polygon vertices."""
    if len(pts) < 3:
        return ""
    m = (pts + np.roll(pts, -1, axis=0)) / 2
    d = [f"M{m[-1][0]:.1f} {m[-1][1]:.1f}"]
    for p, q in zip(pts, m):
        d.append(f"Q{p[0]:.1f} {p[1]:.1f} {q[0]:.1f} {q[1]:.1f}")
    return "".join(d) + "Z"


def _poly_d(pts: np.ndarray) -> str:
    if len(pts) < 3:
        return ""
    return "M" + "L".join(f"{x:.1f} {y:.1f}" for x, y in pts) + "Z"


def make_region_level(svg: str, k: int, max_regions: int, eps: float, smooth: bool, mode_filter: int,
                      size: int = 1024, min_frac: float = 0.0) -> Tuple[str, Dict]:
    root = parse(svg)
    mx, my, vw, vh = viewbox(root)
    s = size / max(vw, vh)
    W, H = max(8, round(vw * s)), max(8, round(vh * s))
    skip = translucent_elements(svg, size=256)
    ids, n = label_map(svg, W, H, skip=skip)
    rgb = render_rgb(svg, W, H).astype(np.float32)
    ids = ids.copy()
    ids[ids < 0] = n  # background bucket
    cnt = np.bincount(ids.ravel(), minlength=n + 1)
    sums = np.stack([np.bincount(ids.ravel(), weights=rgb[..., c].ravel(), minlength=n + 1) for c in range(3)], 1)
    mean = sums / np.maximum(cnt, 1)[:, None]
    present = np.nonzero(cnt)[0]
    pal = kmeans_palette(mean[present], cnt[present].astype(np.float64), k)
    elem_col = np.zeros(n + 1, np.int32)
    elem_col[present] = nearest(mean[present], pal)
    cmap = elem_col[ids]
    if mode_filter > 1:  # majority filter on the colour map: rounds off thin slivers
        oh = np.stack([(cmap == c).astype(np.float32) for c in range(len(pal))], 0)
        oh = np.stack([cv2.boxFilter(o, -1, (mode_filter, mode_filter)) for o in oh], 0)
        cmap = oh.argmax(0).astype(np.int32)
    lab, col = _components(cmap)
    min_px = int(min_frac * W * H)
    lab, col = _merge_small(lab, col, max_regions, min_px)
    lab = _merge_same_color(lab, col)
    regs = np.unique(lab)
    # trace
    shapes = []
    for r in regs:
        m = (lab == r).astype(np.uint8)
        # all boundaries (outer + holes), drawn with fill-rule evenodd: each region is exact,
        # independent of paint order (an earlier version used outer contours only and let
        # later regions fill holes, which breaks when the hole belongs to a larger region)
        cs, _ = cv2.findContours(m, cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)
        parts, area = [], float(m.sum())
        for c in cs:
            c = cv2.approxPolyDP(c, eps, True).reshape(-1, 2).astype(np.float64)
            if len(c) < 3:
                continue
            a = abs(cv2.contourArea(c.astype(np.float32)))
            if a < 1.0:
                continue
            c = c + 0.5  # pixel centres -> pixel corners roughly
            parts.append(_smooth_d(c) if smooth else _poly_d(c))
        if parts:
            shapes.append((area, _rgb_to_hex(pal[col[r]]), "".join(parts)))
    shapes.sort(key=lambda t: -t[0])
    # SVG in the original viewBox coordinates
    sx, sy = vw / W, vh / H
    body = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{root.get("width", W)}" height="{root.get("height", H)}" '
            f'viewBox="{mx:.3f} {my:.3f} {vw:.3f} {vh:.3f}">',
            f'<g transform="matrix({sx:.6f} 0 0 {sy:.6f} {mx:.4f} {my:.4f})">']
    bg = shapes[0][1] if shapes else "#808080"
    body.append(f'<rect x="0" y="0" width="{W}" height="{H}" fill="{bg}"/>')
    for i, (_, c, d) in enumerate(shapes):  # thin same-colour stroke hides anti-aliasing seams
        body.append(f'<path id="p{i}" fill="{c}" fill-rule="evenodd" stroke="{c}" stroke-width="1.2" '
                    f'stroke-linejoin="round" d="{d}"/>')
    body.append("</g></svg>")
    return "\n".join(body), dict(n_in=n, n_out=len(shapes) + 1, colors=len(pal))


def make_l2(svg: str):
    return make_region_level(svg, k=16, max_regions=255, eps=1.0, smooth=False, mode_filter=0)


def make_l3(svg: str):
    return make_region_level(svg, k=8, max_regions=63, eps=5.0, smooth=True, mode_filter=9, min_frac=0.0005)
