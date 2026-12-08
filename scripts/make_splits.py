"""Create fixed split lists for AITEX and MVTec AD, plus their SHA-256 hashes."""
import argparse
import hashlib
import random
import re
from collections import defaultdict
from pathlib import Path

import yaml

# AITEX file name: nnnn_ddd_ff.png (image number, defect code, fabric code)
AITEX_NAME = re.compile(r"^\d+_(\d{3})_(\d{2})\.png$")
TEXTURES = ["carpet", "grid", "leather", "tile", "wood"]


def cut(items, ratio, rng):
    """Shuffle, then cut into two parts: (first `ratio` share, rest)."""
    items = sorted(items)          # sort first so the result never depends on the OS
    rng.shuffle(items)
    n = round(len(items) * ratio)
    return items[:n], items[n:]


def split_aitex(root, seed, fit_ratio, val_ratio):
    good, bad = defaultdict(list), defaultdict(list)
    for path in root.rglob("*.png"):
        match = AITEX_NAME.match(path.name)   # mask files do not match
        if not match:
            continue
        defect, fabric = match.groups()
        group = good if defect == "000" else bad
        group[fabric].append(path.relative_to(root).as_posix())

    splits = {"fit": [], "val": [], "test": []}
    for fabric in sorted(set(good) | set(bad)):
        rng = random.Random(f"{seed}-{fabric}")
        fit, rest = cut(good[fabric], fit_ratio, rng)
        splits["fit"] += fit
        # good and defective are cut separately so both appear in val and test
        for group in (rest, bad[fabric]):
            val, test = cut(group, val_ratio, rng)
            splits["val"] += val
            splits["test"] += test
        print(f"fabric {fabric}: good={len(good[fabric])} defective={len(bad[fabric])}")
        if not good[fabric]:
            print(f"  WARNING: fabric {fabric} has no defect-free image to fit on")
    return splits


def split_mvtec(root):
    """Official MVTec AD split: train/ is for fitting, test/ is for testing."""
    splits = {"fit": [], "test": []}
    for category in TEXTURES:
        for name, folder in (("fit", "train"), ("test", "test")):
            files = (root / category / folder).rglob("*.png")
            found = [p.relative_to(root).as_posix() for p in files]
            print(f"{category} {name}: {len(found)}")
            splits[name] += found
    return splits


def save(splits, prefix, out_dir):
    for name, files in splits.items():
        if not files:
            raise SystemExit(f"{prefix} {name} is empty. Check the dataset path.")
        data = ("\n".join(sorted(files)) + "\n").encode()
        path = out_dir / f"{prefix}_{name}.txt"
        if path.exists() and path.read_bytes() != data:
            raise SystemExit(f"{path} already exists and differs. Splits must stay fixed.")
        path.write_bytes(data)
        digest = hashlib.sha256(data).hexdigest()
        (out_dir / f"{path.name}.sha256").write_bytes(f"{digest}  {path.name}\n".encode())
        print(f"saved {path.name}: {len(files)} files, sha256 {digest[:12]}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/data.yaml")
    cfg = yaml.safe_load(Path(parser.parse_args().config).read_text())
    out_dir = Path(cfg["split_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)

    aitex = split_aitex(Path(cfg["aitex_root"]), cfg["seed"],
                        cfg["aitex_fit_ratio"], cfg["aitex_val_ratio"])
    save(aitex, "aitex", out_dir)
    save(split_mvtec(Path(cfg["mvtec_root"])), "mvtec", out_dir)


if __name__ == "__main__":
    main()
