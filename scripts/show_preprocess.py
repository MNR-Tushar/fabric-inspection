"""Save a before/after figure with histograms for one image (requirement F1)."""
import argparse
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import yaml

from src.preprocess import preprocess
from src.tiling import split_tiles


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--image", required=True)
    parser.add_argument("--config", default="configs/preprocess.yaml")
    parser.add_argument("--out", default="outputs/preprocess.png")
    args = parser.parse_args()
    cfg = yaml.safe_load(Path(args.config).read_text())

    img = cv2.imread(args.image, cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise SystemExit(f"Cannot read image: {args.image}")
    out, mask = preprocess(img, cfg)

    wide = img.shape[1] > 2 * img.shape[0]
    fig, axes = plt.subplots(4, 1, figsize=(16, 10) if wide else (6, 18))
    for ax, data, title in ((axes[0], img, "Before"), (axes[1], out, "After")):
        ax.imshow(data, cmap="gray", vmin=0, vmax=255)
        ax.set_title(title)
        ax.axis("off")
    for ax, data, title in ((axes[2], img, "Histogram before (fabric only)"),
                            (axes[3], out, "Histogram after (fabric only)")):
        ax.hist(data[mask], bins=256, range=(0, 256))
        ax.set_title(title)
    fig.tight_layout()
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, dpi=150)

    tiles, _ = split_tiles(out, cfg["tile_size"], cfg["tile_stride"])
    print(f"image {img.shape[1]}x{img.shape[0]}, tiles {len(tiles)}, "
          f"valid columns {mask[0].sum()}, saved {args.out}")


if __name__ == "__main__":
    main()
