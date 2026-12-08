"""Validation on paired photographs and vector renders."""
from functools import lru_cache
import cv2
import numpy as np
import torch


@lru_cache(maxsize=1)
def lpips_model():
    from lpips import LPIPS
    return LPIPS(net="vgg").cuda().eval()


def to_t(img: np.ndarray) -> torch.Tensor:
    return torch.from_numpy(img).permute(2, 0, 1)[None].float().cuda() / 255.0


@torch.inference_mode()
def lpips(a: np.ndarray, b: np.ndarray, size: int = 512) -> float:
    ta = torch.nn.functional.interpolate(to_t(a), size=(size, size), mode="area") * 2 - 1
    tb = torch.nn.functional.interpolate(to_t(b), size=(size, size), mode="area") * 2 - 1
    return float(lpips_model()(ta, tb).mean())


def lab(img: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(img.astype(np.float32) / 255.0, cv2.COLOR_RGB2Lab)


def ciede2000(l1: np.ndarray, l2: np.ndarray) -> np.ndarray:
    from skimage.color import deltaE_ciede2000

    return deltaE_ciede2000(l1, l2)


def region_de(out: np.ndarray, raster: np.ndarray, ids: np.ndarray, min_px: int = 64):
    """Area-weighted CIEDE2000 between region means (output vs SVG raster)."""
    lo, lr = lab(out).reshape(-1, 3), lab(raster).reshape(-1, 3)
    f = ids.ravel()
    ok = f >= 0
    f = f[ok]
    n = int(f.max()) + 1 if f.size else 0
    if n == 0:
        return float("nan")
    cnt = np.bincount(f, minlength=n)
    keep = cnt >= min_px
    mo = np.stack([np.bincount(f, weights=lo[ok, c], minlength=n) for c in range(3)], 1) / np.maximum(cnt, 1)[:, None]
    mr = np.stack([np.bincount(f, weights=lr[ok, c], minlength=n) for c in range(3)], 1) / np.maximum(cnt, 1)[:, None]
    de = ciede2000(mo[keep], mr[keep])
    return float((de * cnt[keep]).sum() / cnt[keep].sum())


def canny(img: np.ndarray, size: int = 512) -> np.ndarray:
    g = cv2.cvtColor(cv2.resize(img, (size, size), interpolation=cv2.INTER_AREA), cv2.COLOR_RGB2GRAY)
    g = cv2.GaussianBlur(g, (0, 0), 1.5)
    v = np.median(g)
    return cv2.Canny(g, int(max(0, 0.66 * v)), int(min(255, 1.33 * v)) + 20) > 0


def edge_f1(pred: np.ndarray, gt: np.ndarray, tol: int = 3):
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * tol + 1, 2 * tol + 1))
    gt_d = cv2.dilate(gt.astype(np.uint8), k) > 0
    pr_d = cv2.dilate(pred.astype(np.uint8), k) > 0
    p = (pred & gt_d).sum() / max(pred.sum(), 1)
    r = (gt & pr_d).sum() / max(gt.sum(), 1)
    return float(2 * p * r / max(p + r, 1e-9)), float(p), float(r)


