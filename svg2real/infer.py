"""Render a photograph from an SVG and an optional scene description."""
import argparse
from pathlib import Path

LEVEL_NAMES = ("original-trace", "pruned-trace", "merged-regions", "sparse-silhouettes")


PAPER_REPO = "gulucaptain/Unlimited-SVG2Image"
PAPER_REVISION = "e50c48dbd21ddf397ccdda724808b520f2cc38e1"
PAPER_FILENAME = "B512/ckpt_003000.pt"
LOCAL_CHECKPOINT = Path("models/unlimited-svg2real.pt")


def resolve_checkpoint(source):
    if source is None:
        source = LOCAL_CHECKPOINT if LOCAL_CHECKPOINT.is_file() else PAPER_REPO
    if source == PAPER_REPO:
        from huggingface_hub import hf_hub_download

        return Path(hf_hub_download(repo_id=PAPER_REPO, filename=PAPER_FILENAME, revision=PAPER_REVISION))
    path = Path(source).expanduser()
    if not path.is_file():
        raise FileNotFoundError(f"Checkpoint does not exist: {path}")
    return path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("svg", type=Path)
    parser.add_argument("--checkpoint", help=f"Local .pt file or {PAPER_REPO} (default: local export, then Hub)")
    parser.add_argument("--output", type=Path, default=Path("output.png"))
    parser.add_argument("--level", choices=LEVEL_NAMES, default="pruned-trace")
    parser.add_argument("--caption", default="")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    if not args.svg.is_file():
        parser.error(f"SVG does not exist: {args.svg}")

    import torch
    from svg2real.common import INSTRUCTION, nearest_bucket, plan_crop, render_condition
    from svg2real.model import SVG2Real
    from usvg_studio.svgio import parse, viewbox

    svg = args.svg.read_text(encoding="utf-8")
    _, _, width, height = viewbox(parse(svg))
    w, h = nearest_bucket(width, height, 512)
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        parser.error("Inference requires a CUDA device with BF16 support.")
    model = SVG2Real.from_checkpoint(str(resolve_checkpoint(args.checkpoint)))
    rgb, geometry = render_condition(svg, plan_crop(width, height, w, h), True)
    raster = torch.tensor(rgb, device="cuda").permute(2, 0, 1).float()[None] / 127.5 - 1
    buffer = {k: torch.tensor(v, device="cuda")[None] for k, v in geometry.items()}
    level = torch.tensor([LEVEL_NAMES.index(args.level)], device="cuda")
    prompt = (INSTRUCTION + " " + args.caption).strip()
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
        image = model.sample(raster, level, [prompt], buffer, steps=28, cfg=4, seed=args.seed)[0]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    image.save(args.output)
    print(args.output)


if __name__ == "__main__":
    main()
