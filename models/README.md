# Unlimited-SVG2Real checkpoint

Project model repository: [gulucaptain/Unlimited-SVG2Real](https://huggingface.co/gulucaptain/Unlimited-SVG2Real). It holds two checkpoints: `B512/ckpt_003000.pt` for about 512² output and [`B1024/ckpt_005000.pt`](https://huggingface.co/gulucaptain/Unlimited-SVG2Real/blob/main/B1024/ckpt_005000.pt) (1.58 GB) for about 1024² output. The CLI fetches `B512/ckpt_003000.pt` (1.18 GB) from revision `e50c48dbd21ddf397ccdda724808b520f2cc38e1`. Its SHA-256 is `d04eaefb2209bbe4c49b5e9f38b4c3b6ebfdec65e47fd7738ddab3ac193a95b3`. The published training checkpoint can be loaded directly. To use a compatible checkpoint locally, place it at `models/unlimited-svg2real.pt` or pass its local path with `--checkpoint`.

| Component | Configuration |
| --- | --- |
| Base pipeline | [FLUX.2 Klein 4B](https://huggingface.co/black-forest-labs/FLUX.2-klein-4B) |
| Training backbone | [FLUX.2 Klein Base 4B transformer](https://huggingface.co/black-forest-labs/FLUX.2-klein-base-4B) |
| Learned tensors | Rank-64 LoRA, visible-path encoder, four abstraction embeddings |
| Paper checkpoint | Step 3,000, trained in aspect-ratio buckets of approximately 512² pixels |
| Sampling | 28 Euler steps, guidance 4, seed 0 for the displayed examples |

The inference loader reads a PyTorch dictionary containing `config`, `lora`, `gbuf_enc` and `level_emb`. Diffusers loads the FLUX.2 components from the Hugging Face Hub cache. Follow the [FLUX.2 download instructions](../README.md#download-the-flux2-weights) to populate the cache before inference.

To export the learned tensors from a trusted training checkpoint, run this from the repository root:

```bash
python scripts/export_checkpoint.py runs/ckpt_003000.pt models/unlimited-svg2real.pt
```
