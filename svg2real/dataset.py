"""(photo, SVG level) pairs with aspect-ratio buckets, rendered on the fly.

Every item: a level drawn uniformly from L0-L3, the photo cover-resized and cropped to its bucket,
the SVG rendered at exactly the same cover size and cropped with the same window (pixel-aligned,
no resampling of a pre-rendered image). With probability p_crop the item goes to a square / 3:4 / 4:3
bucket with a random window instead (the training photos are 83 % 2:3 or 3:2, the SVGs users bring
are mostly square). Prompt = fixed instruction + CogVLM caption (kept with p_caption), or "" with p_empty.
"""
from __future__ import annotations

import faulthandler
from collections import deque
import os
import random
import signal
import sys

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import Dataset, Sampler

from svg2real.common import (DS, INSTRUCTION, LEVELS, apply_crop, buckets, nearest_bucket, photo_path, plan_crop,
                             render_condition, svg_path)


ITEM_TIMEOUT = int(os.environ.get("ITEM_TIMEOUT", 120))  # s per training item; a few SVGs make rendering hang


def _alarm(*_):
    raise TimeoutError(f"item took > {ITEM_TIMEOUT} s")


def to_tensor(a: np.ndarray) -> torch.Tensor:
    return torch.from_numpy(np.ascontiguousarray(a)).permute(2, 0, 1).float() / 127.5 - 1


class PairDataset(Dataset):
    def __init__(self, split: str = "train", res: int = 512, gbuf: bool = False, p_caption: float = 0.7,
                 p_empty: float = 0.1, index: str | None = None, limit: int = 0):
        df = pd.read_parquet(index or DS / "train" / "index.parquet")
        df = df[df.split == split].reset_index(drop=True)
        if limit:
            df = df.iloc[:limit]
        self.df, self.res, self.gbuf = df, res, gbuf
        self.p_caption, self.p_empty = p_caption, p_empty

    def __len__(self):
        return len(self.df)

    def __getitem__(self, key):
        i, bw, bh, crop_seed = key
        r = self.df.iloc[i]
        rng = np.random.default_rng(crop_seed)
        level = int(rng.integers(0, 4))
        # A slow item is skipped (SIGALRM, Python code) or, if stuck inside native code where the alarm
        # cannot fire, the worker dumps its stack and exits after 3x the timeout (the run then resumes).
        signal.signal(signal.SIGALRM, _alarm)
        signal.alarm(ITEM_TIMEOUT)
        faulthandler.dump_traceback_later(3 * ITEM_TIMEOUT, exit=True, file=sys.stderr)
        try:
            ph = Image.open(photo_path(r.id)).convert("RGB")
            c = plan_crop(ph.width, ph.height, bw, bh, rng)
            ph = apply_crop(np.array(ph.resize((c.cw, c.ch), Image.Resampling.LANCZOS)), c)
            cond, gb = render_condition(svg_path(r.id, LEVELS[level]).read_text(), c, self.gbuf)
        except Exception as e:  # noqa: BLE001  (broken SVG / file / timeout): dropped by collate
            print(f"skip {r.id} {LEVELS[level]} {bw}x{bh}: {type(e).__name__}: {e}", flush=True)
            return None
        finally:
            signal.alarm(0)
            faulthandler.cancel_dump_traceback_later()
        u = rng.random()
        if u < self.p_empty:
            prompt = ""
        elif u < self.p_empty + (1 - self.p_empty) * self.p_caption and r.caption:
            prompt = f"{INSTRUCTION} {r.caption}"
        else:
            prompt = INSTRUCTION
        item = dict(id=r.id, photo=to_tensor(ph), cond=to_tensor(cond), level=level, prompt=prompt)
        if gb is not None:
            item["gbuf"] = {k: torch.from_numpy(v) for k, v in gb.items()}
        return item


def collate(items):
    items = [x for x in items if x is not None]
    if not items:
        return None
    out = dict(id=[x["id"] for x in items], prompt=[x["prompt"] for x in items],
               photo=torch.stack([x["photo"] for x in items]), cond=torch.stack([x["cond"] for x in items]),
               level=torch.tensor([x["level"] for x in items]))
    if "gbuf" in items[0]:
        out["gbuf"] = {k: torch.stack([x["gbuf"][k] for x in items]) for k in items[0]["gbuf"]}
    return out


class BucketBatchSampler(Sampler):
    """Infinite, per-rank batches of (index, bucket_w, bucket_h, crop_seed) sharing one bucket."""

    def __init__(self, df: pd.DataFrame, res: int, batch: int, rank: int = 0, world: int = 1, seed: int = 0,
                 p_crop: float = 0.2, start_epoch: int = 0, start_batch: int = 0):
        self.wh = list(zip(df.w.astype(int), df.h.astype(int)))
        self.res, self.batch, self.rank, self.world = res, batch, rank, world
        self.seed, self.p_crop = seed, p_crop
        self.cursor = (start_epoch, start_batch)
        self.pending = deque()
        self.extra = [b for b in buckets(res) if 0.7 <= b[0] / b[1] <= 1.4]  # 1:1, 3:4, 4:3

    def batches_per_epoch(self):
        return len(self.wh) // (self.batch * self.world)

    def __iter__(self):
        epoch, offset = self.cursor
        while True:
            rng = random.Random(self.seed * 100003 + epoch)
            groups: dict = {}
            for i, (w, h) in enumerate(self.wh):
                b = rng.choice(self.extra) if rng.random() < self.p_crop else nearest_bucket(w, h, self.res)
                groups.setdefault(b, []).append(i)
            batches = []
            for b, idx in groups.items():
                rng.shuffle(idx)
                for k in range(0, len(idx) - self.batch + 1, self.batch):
                    batches.append([(i, b[0], b[1], rng.getrandbits(32)) for i in idx[k:k + self.batch]])
            rng.shuffle(batches)
            n = len(batches) // self.world * self.world
            if n == 0:
                raise ValueError(f"Epoch {epoch} produced {len(batches)} full batches for {self.world} ranks "
                                 f"from {len(self.wh)} samples. Reduce --batch or GPU count, or add samples.")
            per_rank = n // self.world
            if not 0 <= offset < per_rank:
                raise ValueError("Saved batch offset is outside this epoch. Check the dataset and sampler settings.")
            for j in range(offset, per_rank):
                # Workers may prefetch several batches ahead of the training loop.
                self.pending.append((epoch, j + 1) if j + 1 < per_rank else (epoch + 1, 0))
                yield batches[self.rank + j * self.world]
            epoch += 1
            offset = 0

    def mark_consumed(self):
        self.cursor = self.pending.popleft()


class IndexVal(Dataset):
    """In-distribution check: the first n photos of the index's val split (hash split, never trained on),
    natural aspect bucket, centre crop, no caption. Items of different sizes: validate() groups by shape."""

    def __init__(self, levels=("L0", "L2", "L3"), n: int = 8, res: int = 512, gbuf: bool = False,
                 index: str | None = None):
        df = pd.read_parquet(index or DS / "train" / "index.parquet")
        df = df[df.split == "val"].sort_values("id").head(n)
        self.items = [(r, lv) for r in df.itertuples() for lv in levels]
        self.res, self.gbuf = res, gbuf

    def __len__(self):
        return len(self.items)

    def __getitem__(self, k):
        r, lv = self.items[k]
        bw, bh = nearest_bucket(r.w, r.h, self.res)
        ph = Image.open(photo_path(r.id)).convert("RGB")
        c = plan_crop(ph.width, ph.height, bw, bh)
        ph = apply_crop(np.array(ph.resize((c.cw, c.ch), Image.Resampling.LANCZOS)), c)
        cond, gb = render_condition(svg_path(r.id, lv).read_text(), c, self.gbuf)
        item = dict(id=f"{r.id}|{lv}", photo=to_tensor(ph), cond=to_tensor(cond), level=LEVELS.index(lv),
                    prompt=INSTRUCTION)
        if gb is not None:
            item["gbuf"] = {k2: torch.from_numpy(v) for k2, v in gb.items()}
        return item
