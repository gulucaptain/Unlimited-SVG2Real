"""Prepare aligned JPG/SVG pairs in the layout consumed by the training loader."""
import argparse
from pathlib import Path
import shutil


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pairs", type=Path, help="Folder of matching NAME.jpg and NAME.svg files")
    args = parser.parse_args()
    import pandas as pd
    from PIL import Image
    from .common import DS, photo_path, svg_path, split_of
    from .levels import make_l1, make_l2, make_l3

    rows = []
    for photo in sorted(args.pairs.glob("*.jpg")):
        name = photo.stem
        drawing = photo.with_suffix(".svg").read_text(encoding="utf-8")
        with Image.open(photo) as image:
            w, h = image.size
        target = photo_path(name)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(photo, target)
        trace = svg_path(name)
        trace.parent.mkdir(parents=True, exist_ok=True)
        trace.write_text(drawing, encoding="utf-8")
        for level, simplify in enumerate((make_l1, make_l2, make_l3), 1):
            simplified, _ = simplify(drawing)
            svg_path(name, f"L{level}").write_text(simplified, encoding="utf-8")
        caption = photo.with_suffix(".txt")
        rows.append(dict(id=name, w=w, h=h, split=split_of(name),
                         caption=caption.read_text().strip() if caption.exists() else ""))
    if not rows:
        parser.error("No JPG/SVG pairs found")
    idx = DS / "train" / "index.parquet"
    idx.parent.mkdir(parents=True, exist_ok=True)
    tmp = idx.with_suffix(".tmp")
    pd.DataFrame(rows).to_parquet(tmp, index=False)
    tmp.replace(idx)
    print(f"Prepared {len(rows)} photographs in {DS}")


if __name__ == "__main__":
    main()
