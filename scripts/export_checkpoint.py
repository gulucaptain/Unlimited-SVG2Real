"""Export portable inference weights from a trusted training checkpoint."""
import argparse
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    import torch

    state = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    if state["config"]["variant"] != "B":
        parser.error("Expected a checkpoint with the visible-path encoder")
    release = {key: state[key] for key in ("config", "lora", "level_emb", "gbuf_enc")}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if args.output.exists():
        parser.error(f"Output already exists: {args.output}")
    torch.save(release, args.output)


if __name__ == "__main__":
    main()
