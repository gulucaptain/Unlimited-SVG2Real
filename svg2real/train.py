from __future__ import annotations

import argparse
import contextlib
import csv
import datetime
import faulthandler
import json
import os
import signal
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
from torch.utils.data import DataLoader

from svg2real.dataset import BucketBatchSampler, IndexVal, PairDataset, collate
from svg2real.model import SVG2Real


def _worker_init(_):
    faulthandler.register(signal.SIGUSR1, all_threads=True)  # kill -USR1 <pid> prints the stack (no ptrace needed)


def to_dev(batch, dev):
    out = {k: (v.to(dev, non_blocking=True) if torch.is_tensor(v) else v) for k, v in batch.items() if k != "gbuf"}
    if "gbuf" in batch:
        out["gbuf"] = {k: v.to(dev, non_blocking=True) for k, v in batch["gbuf"].items()}
    return out


@torch.no_grad()
def validate(net: SVG2Real, sets: dict, step: int, out: Path, steps: int | None, cfg: float | None):
    """Sample every validation set with a fixed seed; log metrics, write one grid per set
    (rows: SVG render | output | photo) to <out>/val/<step>_<set>.jpg and <out>/val/latest_<set>.jpg."""
    import shutil

    from PIL import Image

    from svg2real import metrics as M

    net.eval()
    dev = net.device_
    (out / "val").mkdir(exist_ok=True)
    rows, summ = [], {}
    t0 = time.time()
    for name, ds in sets.items():
        items = [ds[i] for i in range(len(ds))]
        if not items:
            continue
        groups: dict = {}
        for it in items:
            groups.setdefault(tuple(it["cond"].shape), []).append(it)
        tiles = {}
        for grp in groups.values():
            for k in range(0, len(grp), 8):
                b = to_dev(collate(grp[k:k + 8]), dev)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    imgs = net.sample(b["cond"], b["level"], b["prompt"], b.get("gbuf"), steps=steps, cfg=cfg, seed=0)
                for j, im in enumerate(imgs):
                    o = np.array(im)
                    ph = ((b["photo"][j].permute(1, 2, 0).cpu().numpy() + 1) * 127.5).clip(0, 255).astype(np.uint8)
                    cd = ((b["cond"][j].permute(1, 2, 0).cpu().numpy() + 1) * 127.5).clip(0, 255).astype(np.uint8)
                    pid, lv = b["id"][j].split("|")
                    r = dict(step=step, set=name, id=pid, level=lv, lpips=M.lpips(o, ph),
                             edge_f1=M.edge_f1(M.canny(o), M.canny(cd))[0])
                    if "gbuf" in b:
                        r["dE00"] = M.region_de(o, cd, b["gbuf"]["ids"][j].cpu().numpy())
                    rows.append(r)
                    t = Image.fromarray(np.concatenate([cd, o, ph], 1))
                    tiles[b["id"][j]] = t.resize((round(t.width * 384 / t.height), 384))
        order = [it["id"] for it in items]  # same order as the set: photo-major, levels inside
        W = max(t.width for t in tiles.values())
        grid = Image.new("RGB", (W, 384 * len(order)), "white")
        for k, key in enumerate(order):
            grid.paste(tiles[key], (0, 384 * k))
        grid.save(out / "val" / f"{step:06d}_{name}.jpg", quality=85)
        shutil.copyfile(out / "val" / f"{step:06d}_{name}.jpg", out / "val" / f"latest_{name}.jpg")
        for lv in sorted({r["level"] for r in rows if r["set"] == name}):
            rr = [r for r in rows if r["set"] == name and r["level"] == lv]
            summ[f"{name}/{lv}"] = {m: round(float(np.nanmean([r.get(m, np.nan) for r in rr])), 3)
                                    for m in ("lpips", "edge_f1", "dE00")}
    f = out / "val_log.csv"
    new = not f.exists()
    with open(f, "a", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["step", "set", "id", "level", "lpips", "edge_f1", "dE00"])
        if new:
            w.writeheader()
        w.writerows(rows)
    print(f"[val {step}] {time.time() - t0:.0f} s {json.dumps(summ)}", flush=True)
    net.train()


def main():
    faulthandler.register(signal.SIGUSR1, all_threads=True)  # kill -USR1 <pid>: print every thread's stack
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--base", default="black-forest-labs/FLUX.2-klein-4B")
    ap.add_argument("--transformer", default="black-forest-labs/FLUX.2-klein-base-4B",
                    help="undistilled base (default, user's choice 2026-12-07); 'none' = the distilled klein-4B")
    ap.add_argument("--variant", choices=["A", "B"], default="B")
    ap.add_argument("--lora-rank", type=int, default=64)
    ap.add_argument("--res", type=int, default=512)
    ap.add_argument("--batch", type=int, default=8, help="per GPU")
    ap.add_argument("--accum", type=int, default=1)
    ap.add_argument("--steps", type=int, default=300000, help="deliberately large: LR is constant after warmup, stop any time")
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--lr-new", type=float, default=3e-4, help="G-buffer encoder / level embedding")
    ap.add_argument("--warmup", type=int, default=500)
    ap.add_argument("--p-crop", type=float, default=0.2)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--save-every", type=int, default=500, help="overwrite last.pt (resume point)")
    ap.add_argument("--keep-every", type=int, default=5000, help="keep ckpt_<step>.pt")
    ap.add_argument("--val-every", type=int, default=1000)
    ap.add_argument("--val-first", type=int, default=200, help="also validate early, at this step")
    ap.add_argument("--val-n-idx", type=int, default=6, help="Pexels val-split photos (x L0/L2/L3)")
    ap.add_argument("--val-steps", type=int, default=None)
    ap.add_argument("--val-cfg", type=float, default=None)
    ap.add_argument("--index", default=None)
    ap.add_argument("--stall-timeout", type=int, default=1800,
                    help="s; a step (incl. validation) taking longer dumps all stacks and exits, run_e2.sh resumes")
    ap.add_argument("--limit", type=int, default=0, help="debug: use the first N training rows")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    ddp = "RANK" in os.environ
    if ddp:
        dist.init_process_group("nccl", timeout=datetime.timedelta(minutes=60))
        rank, world, local = dist.get_rank(), dist.get_world_size(), int(os.environ["LOCAL_RANK"])
    else:
        rank, world, local = 0, 1, 0
    torch.cuda.set_device(local)
    dev = torch.device("cuda", local)
    torch.manual_seed(a.seed * 1000 + rank)
    out = Path(a.out)
    if rank == 0:
        out.mkdir(parents=True, exist_ok=True)
        (out / "args.json").write_text(json.dumps(vars(a), indent=1))

    if a.transformer and a.transformer.lower() == "none":
        a.transformer = None
    net = SVG2Real(base=a.base, transformer=a.transformer, variant=a.variant, lora_rank=a.lora_rank,
                   init_a2r=0.0, device=dev)
    lora = [p for n, p in net.named_parameters() if p.requires_grad and "lora" in n]
    new = [p for n, p in net.named_parameters() if p.requires_grad and "lora" not in n]
    opt = torch.optim.AdamW([{"params": lora, "lr": a.lr}, {"params": new, "lr": a.lr_new}], weight_decay=0.0)
    if rank == 0:
        print(f"trainable: LoRA {sum(p.numel() for p in lora) / 1e6:.1f} M, new {sum(p.numel() for p in new) / 1e6:.2f} M",
              flush=True)
    step, epoch, offset = 0, 0, 0
    resume_state = None
    if a.resume and (out / "last.pt").exists():
        st = torch.load(out / "last.pt", map_location="cpu", weights_only=False)
        net.load(st)
        opt.load_state_dict(st["opt"])
        step = st["step"]
        if "rank_states" in st:
            if len(st["rank_states"]) != world:
                raise ValueError("Resume requires the same GPU count as the saved sampler.")
            for key in ("batch", "res", "seed", "p_crop", "limit"):
                if st["args"][key] != getattr(a, key):
                    raise ValueError(f"Resume requires the saved --{key.replace('_', '-')} value.")
            resume_state = st["rank_states"][rank]
            epoch, offset = resume_state["cursor"]
        else:
            epoch = st["epoch"] + 1
            if rank == 0:
                print("Legacy checkpoint: resuming at the next epoch without saved RNG state.", flush=True)
        del st
        if rank == 0:
            print(f"resumed at step {step}", flush=True)
    model = torch.nn.parallel.DistributedDataParallel(net, device_ids=[local]) if ddp else net

    ds = PairDataset("train", a.res, gbuf=a.variant == "B", index=a.index, limit=a.limit)
    sampler = BucketBatchSampler(ds.df, a.res, a.batch, rank, world, a.seed, a.p_crop, start_epoch=epoch, start_batch=offset)
    dl = DataLoader(ds, batch_sampler=sampler, num_workers=a.workers, collate_fn=collate, pin_memory=True,
                    persistent_workers=a.workers > 0, prefetch_factor=4 if a.workers else None,
                    worker_init_fn=_worker_init)
    val = None
    if rank == 0:
        val = {"validation": IndexVal(n=a.val_n_idx, res=a.res, gbuf=a.variant == "B", index=a.index)}
    if rank == 0:
        print(f"{len(ds)} training pairs, {sampler.batches_per_epoch()} batches/epoch/GPU, world {world}", flush=True)

    def lr_scale(s):
        return min(1.0, (s + 1) / a.warmup)

    def save(tag, rank_states):
        st = net.state()
        st.update(opt=opt.state_dict(), step=step, rank_states=rank_states, args=vars(a))
        torch.save(st, out / f"{tag}.tmp")
        os.replace(out / f"{tag}.tmp", out / f"{tag}.pt")

    log = None
    if rank == 0:
        new_log = not (out / "train_log.csv").exists()
        log = open(out / "train_log.csv", "a", newline="")
        if new_log:
            log.write("step,loss,grad_norm,img_per_s,max_mem_gib\n")
    t0, losses, nimg = time.time(), [], 0
    it = iter(dl)
    if resume_state is not None:
        torch.set_rng_state(resume_state["cpu_rng"])
        torch.cuda.set_rng_state(resume_state["cuda_rng"], dev)
    model.train()
    while step < a.steps:
        faulthandler.dump_traceback_later(a.stall_timeout, exit=True, file=sys.stderr)  # re-armed every step
        for g in opt.param_groups:
            g["lr"] = (a.lr if g is opt.param_groups[0] else a.lr_new) * lr_scale(step)
        for micro in range(a.accum):
            while True:
                batch = next(it)
                sampler.mark_consumed()
                if batch is not None:
                    break
            b = to_dev(batch, dev)
            ctx = model.no_sync() if ddp and micro < a.accum - 1 else contextlib.nullcontext()
            with ctx, torch.autocast("cuda", dtype=torch.bfloat16):
                loss = model(b["photo"], b["cond"], b["level"], b["prompt"], b.get("gbuf")) / a.accum
            loss.backward()
            losses.append(loss.item() * a.accum)
            nimg += len(b["id"])
        gn = torch.nn.utils.clip_grad_norm_(net.trainable_parameters(), 1.0)
        opt.step()
        opt.zero_grad(set_to_none=True)
        step += 1
        if rank == 0 and step % 50 == 0:
            el = time.time() - t0
            mem = torch.cuda.max_memory_allocated(dev) / 2 ** 30
            print(f"[{time.strftime('%m-%d %H:%M:%S')}] step {step} loss {np.mean(losses):.4f} gn {gn:.3f} "
                  f"{nimg * world / el:.1f} img/s mem {mem:.1f} GiB", flush=True)
            log.write(f"{step},{np.mean(losses):.5f},{float(gn):.4f},{nimg * world / el:.2f},{mem:.1f}\n")
            log.flush()
            t0, losses, nimg = time.time(), [], 0
        if step % a.save_every == 0 or step == a.steps:
            local_state = dict(cursor=sampler.cursor, cpu_rng=torch.get_rng_state(),
                               cuda_rng=torch.cuda.get_rng_state(dev))
            rank_states = [None] * world if rank == 0 else None
            if ddp:
                dist.gather_object(local_state, rank_states, dst=0)
            else:
                rank_states = [local_state]
            if rank == 0:
                save("last", rank_states)
            if rank == 0 and step % a.keep_every == 0:
                save(f"ckpt_{step:06d}", rank_states)
        if step % a.val_every == 0 or step == a.steps or step == a.val_first:
            if rank == 0:
                with torch.random.fork_rng(devices=[local]):
                    validate(net, val, step, out, a.val_steps, a.val_cfg)
            if ddp:
                dist.barrier()
            t0, nimg = time.time(), 0  # keep validation time out of the img/s figure
    faulthandler.cancel_dump_traceback_later()
    if ddp:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
