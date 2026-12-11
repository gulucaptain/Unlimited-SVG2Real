<h1 align="center">Unlimited-SVG2Real: Path-Conditioned Flow Matching for Photo Synthesis</h1>

<p align="center">
  <a href="README.md"><img alt="English" src="https://img.shields.io/badge/lang-English-blue"></a>
  <a href="README_zh.md"><img alt="简体中文" src="https://img.shields.io/badge/lang-%E7%AE%80%E4%BD%93%E4%B8%AD%E6%96%87-lightgrey"></a>
  &nbsp;
  <a href="assets/Unlimited-SVG2Real.pdf"><img alt="Paper PDF" src="https://img.shields.io/badge/paper-PDF-b31b1b"></a>
  <a href="https://huggingface.co/gulucaptain/Unlimited-SVG2Real"><img alt="Hugging Face · gulucaptain/Unlimited-SVG2Real" src="https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-gulucaptain%2FUnlimited--SVG2Real-yellow"></a>
</p>

<p align="center"><b>Turn an SVG drawing into a photograph while keeping its composition.</b><br>
Visible paths guide shape and occlusion. An optional caption guides materials and lighting.</p>

<p align="center"><a href="assets/hero-row.png"><img src="assets/hero-row.png" width="840" alt="SVG and generated photograph pairs: macaws, mountain stream, snowy cabin"></a></p>

<p align="center"><a href="assets/hero-row-sparse.png"><img src="assets/hero-row-sparse.png" width="840" alt="Eight-color SVG and generated photograph pairs: coastal lighthouse, propeller aircraft, window with flowers"></a></p>

<p align="center"><a href="assets/hero-row-captioned.png"><img src="assets/hero-row-captioned.png" width="840" alt="SVG and caption-guided photograph pairs: living room, fruit still life, city skyline at night"></a></p>

<p align="center"><sub>Each pair shows the input SVG on the left and the generated image on the right. The macaws, stream and middle row use eight-color traces. The cabin and bottom row use scene captions. View the <a href="assets/">examples from the 512 setting</a>.</sub></p>

## News

- **2026-12-11**: Released **B1024**, a high-resolution checkpoint that generates images of about 1024² pixels. It continues B512's training for 5,000 steps, with 70% of training images at about 1024² and 30% at about 512². Download [`B1024/ckpt_005000.pt`](https://huggingface.co/gulucaptain/Unlimited-SVG2Real/blob/main/B1024/ckpt_005000.pt) and see [Generate at about 1024²](#generate-at-about-1024²).
- **2026-12-08**: Released **B512**, the 512² checkpoint used in the technical report.

## What the model can do

- **Path-guided synthesis.** Visible path colors, areas, draw order and boundaries guide where the model adds photographic detail.
- **Four abstraction levels.** Choose the representation that best describes your input, from an original trace to a sparse silhouette.
- **Caption-guided appearance.** Keep the SVG fixed and add a scene description to guide materials and lighting.

## TODO

- [x] Release the training and inference code
- [x] Release the [model weights](models/README.md)
- [x] Publish the [technical report](assets/Unlimited-SVG2Real.pdf)
- [x] Train the 512-resolution model
- [ ] Scale up the training dataset
- [x] Release a higher-resolution model ([B1024](https://huggingface.co/gulucaptain/Unlimited-SVG2Real/blob/main/B1024/ckpt_005000.pt), about 1024²)
- [ ] Release a dedicated path-conditioned variant

## Quick start

From the repository root on Linux with a BF16-capable NVIDIA GPU:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install torch==2.14.0 torchvision==0.29.0 --index-url https://download.pytorch.org/whl/cu126
pip install -r requirements.txt
```

### Download the FLUX.2 weights

Before running inference, cache the pipeline components from [FLUX.2 Klein 4B](https://huggingface.co/black-forest-labs/FLUX.2-klein-4B) and the transformer from [FLUX.2 Klein Base 4B](https://huggingface.co/black-forest-labs/FLUX.2-klein-base-4B).

```bash
python - <<'PY'
from huggingface_hub import snapshot_download

snapshot_download(
    "black-forest-labs/FLUX.2-klein-4B",
    allow_patterns=["model_index.json", "scheduler/*", "text_encoder/*", "tokenizer/*", "vae/*"],
)
snapshot_download("black-forest-labs/FLUX.2-klein-base-4B", allow_patterns="transformer/*")
PY
```

Diffusers reads these files from the Hugging Face Hub cache, typically `~/.cache/huggingface/hub`. If you set `HF_HUB_CACHE` to a custom directory, use the same value when downloading and running inference.

### Run inference

The CLI loads the separate [Unlimited-SVG2Real checkpoint](https://huggingface.co/gulucaptain/Unlimited-SVG2Real) from `models/unlimited-svg2real.pt` if present, or downloads it from the Hub on first use. The command below renders the included [cabin SVG](examples/snowy_cabin_flat.svg). See the [model notes](models/README.md) for checkpoint details.

```bash
python -m svg2real.infer examples/snowy_cabin_flat.svg \
  --level pruned-trace --seed 0 \
  --caption "a wooden cabin in the snow at dusk with warm lit windows and pine trees" \
  --output outputs/cabin.png
```

Use `--checkpoint PATH` for a different checkpoint location. Omitting `--caption` uses the fixed photographic instruction. Output dimensions use the nearest trained aspect-ratio bucket. On the paper’s 24-image complexity probe, generation took a median of 7.2 s per image with peak allocated memory of 16.3 GiB on a shared H200.

### Generate at about 1024²

The CLI uses the B512 checkpoint and renders at about 512². For about 1024², download B1024 and run the same steps from Python with a 1024 size bucket:

```bash
python - <<'PY'
from pathlib import Path

import torch
from huggingface_hub import hf_hub_download

from svg2real.common import INSTRUCTION, nearest_bucket, plan_crop, render_condition
from svg2real.infer import LEVEL_NAMES
from svg2real.model import SVG2Real
from usvg_studio.svgio import parse, viewbox

checkpoint = hf_hub_download("gulucaptain/Unlimited-SVG2Real", "B1024/ckpt_005000.pt")
svg = Path("examples/snowy_cabin_flat.svg").read_text(encoding="utf-8")
caption = "a wooden cabin in the snow at dusk with warm lit windows and pine trees"

_, _, width, height = viewbox(parse(svg))
w, h = nearest_bucket(width, height, 1024)
model = SVG2Real.from_checkpoint(checkpoint)
rgb, geometry = render_condition(svg, plan_crop(width, height, w, h), True)
raster = torch.tensor(rgb, device="cuda").permute(2, 0, 1).float()[None] / 127.5 - 1
buffer = {k: torch.tensor(v, device="cuda")[None] for k, v in geometry.items()}
level = torch.tensor([LEVEL_NAMES.index("pruned-trace")], device="cuda")
with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
    image = model.sample(raster, level, [f"{INSTRUCTION} {caption}"], buffer, steps=28, cfg=4, seed=0)[0]
Path("outputs").mkdir(exist_ok=True)
image.save("outputs/cabin_1024.png")
PY
```

On an otherwise idle H200, B1024 at about 1024² took about 13 s per image and about 19 GiB of GPU memory. To use B1024 at about 512² instead, pass it to the CLI with `--checkpoint`.

Compared with B512 on 128 held-out photographs, B1024 is as good or slightly better at about 512² and much less over-saturated. At about 1024² it is far sharper than B512, but it follows the drawing's edges and colors less closely and can add content that is not in the SVG. The [model card](https://huggingface.co/gulucaptain/Unlimited-SVG2Real) has the details.

## Choosing a drawing level

The level selects a learned embedding. It leaves the input SVG intact.

| CLI value | Input represented during training |
| --- | --- |
| `original-trace` | Original Unlimited-SVG trace of a photograph |
| `pruned-trace` | Small paths removed, 64-color palette budget. Used for the cabin example. |
| `merged-regions` | Adjacent regions merged and retraced, 16-color palette |
| `sparse-silhouettes` | Smoothed silhouettes, eight-color palette |

## How it works

A frozen VAE encodes the rendered drawing. A second encoder assigns each visible path a descriptor based on its mean color, visible area and draw order. It combines these descriptors with RGB, boundaries and layer order, then adds its features to the raster reference grid. A LoRA-adapted FLUX.2 Klein Base transformer predicts the flow of noisy photograph tokens while attending to this clean reference.

Photo-derived drawings often preserve large shapes while leaving feather patterns, stone textures and lighting open to interpretation. A caption can guide materials and lighting in flat illustrations. Small faces and lettering can drift, and logos sometimes retain their illustration style.

## Train on your own pairs

Install the additional dependencies with `pip install -r requirements-train.txt`. Place aligned `NAME.jpg` and `NAME.svg` files in one directory, with an optional `NAME.txt` caption. Each SVG must share its photograph’s coordinate frame. The preparation command builds the three simplified drawings and a deterministic photo-level train/validation/test index.

```bash
export SVG2REAL_DATA="$PWD/data"
python -m svg2real.prepare /path/to/aligned-pairs
torchrun --nproc_per_node=4 -m svg2real.train --out runs/path-conditioned \
  --batch 48 --res 512 --steps 3000 --lr 2e-4 --lr-new 5e-4 --keep-every 3000
```

The command uses the paper’s global batch of 192. Adjust per-GPU batch size and `--accum` to fit your hardware. The trainer writes `last.pt` for resuming with `--resume` and validates on available held-out pairs. The paper reports separate monitoring on 12 fixed photographs. The training image collection is not bundled.

## Citation

```bibtex
@misc{unlimitedsvg2real2026,
  title  = {Unlimited-SVG2Real: Path-Conditioned Flow Matching for Photo Synthesis},
  author = {{Unlimited-SVG2Real Team}},
  year   = {2026}
}
```

The photo-to-vector stage uses [Baidu Unlimited-SVG](https://github.com/baidu/Unlimited-SVG). For image-to-SVG workflows in ComfyUI, see [ComfyUI-Unlimited-SVG](https://github.com/gulucaptain/ComfyUI-Unlimited-SVG).
