"""Evaluate a method per fabric/category: image-level and pixel-level AUROC."""
import argparse
import hashlib
import json
import re
import time
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
import yaml

from src.baseline import GaborBaseline
from src.metrics import auroc
from src.preprocess import preprocess

AITEX_NAME = re.compile(r"^\d+_(\d{3})_(\d{2})\.png$")
METHODS = {"gabor": GaborBaseline}


def read_split(split_dir, dataset, split):
    path = Path(split_dir) / f"{dataset}_{split}.txt"
    data = path.read_bytes()
    expected = (Path(split_dir) / f"{path.name}.sha256").read_text().split()[0]
    if hashlib.sha256(data).hexdigest() != expected:
        raise SystemExit(f"{path.name} does not match its SHA-256. The split was changed.")
    return data.decode().split()


def group_of(dataset, rel):
    if dataset == "aitex":
        return AITEX_NAME.match(Path(rel).name).group(2)       # fabric code
    return rel.split("/")[0]                                    # MVTec category


def is_defective(dataset, rel):
    if dataset == "aitex":
        return AITEX_NAME.match(Path(rel).name).group(1) != "000"
    return Path(rel).parent.name != "good"


def find_gt(dataset, root, rel, aitex_masks):
    """Path of the ground-truth mask of a defective image (or None)."""
    stem = Path(rel).stem
    if dataset == "aitex":
        return aitex_masks.get(stem)
    parts = Path(rel).parts                   # category/test/defect/name.png
    path = root / parts[0] / "ground_truth" / parts[2] / f"{stem}_mask.png"
    return path if path.exists() else None


def load_gray(path):
    img = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise SystemExit(f"Cannot read image: {path}")
    return img


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--method", default="gabor", choices=list(METHODS))
    parser.add_argument("--dataset", required=True, choices=["aitex", "mvtec"])
    parser.add_argument("--data-config", default="configs/data.yaml")
    parser.add_argument("--pre-config", default="configs/preprocess.yaml")
    parser.add_argument("--config", default="configs/baseline.yaml")
    parser.add_argument("--out", default=None)
    args = parser.parse_args()

    data_cfg = yaml.safe_load(Path(args.data_config).read_text())
    pre_cfg = yaml.safe_load(Path(args.pre_config).read_text())
    cfg = yaml.safe_load(Path(args.config).read_text())
    root = Path(data_cfg[f"{args.dataset}_root"])
    if args.dataset == "mvtec":
        pre_cfg = dict(pre_cfg, background_level=256)   # MVTec has no blank sides to trim
    eval_splits = ["val", "test"] if args.dataset == "aitex" else ["test"]
    scale = cfg["eval"]["pixel_downscale"]

    aitex_masks = {}
    if args.dataset == "aitex":
        aitex_masks = {p.name[:-len("_mask.png")]: p for p in root.rglob("*_mask.png")}

    files = {s: read_split(data_cfg["split_dir"], args.dataset, s)
             for s in ["fit"] + eval_splits}
    by_group = {s: defaultdict(list) for s in files}
    for s, lst in files.items():
        for rel in lst:
            by_group[s][group_of(args.dataset, rel)].append(rel)

    def prepare(rel):
        return preprocess(load_gray(root / rel), pre_cfg)

    results = {}
    for key in sorted(by_group["fit"]):
        model = METHODS[args.method](cfg)
        model.fit(prepare(rel) for rel in by_group["fit"][key])
        results[key] = {}
        for split in eval_splits:
            labels, scores, px_y, px_s = [], [], [], []
            n_missing, times = 0, []
            for rel in by_group[split].get(key, []):
                t0 = time.perf_counter()
                img, valid = prepare(rel)
                amap = model.score_map(img, valid)
                times.append(time.perf_counter() - t0)
                bad = is_defective(args.dataset, rel)
                labels.append(bad)
                scores.append(float(amap[valid].max()))

                gt = np.zeros(amap.shape, np.uint8)
                if bad:
                    gt_path = find_gt(args.dataset, root, rel, aitex_masks)
                    if gt_path is None:
                        n_missing += 1
                        continue
                    gt = load_gray(gt_path)
                    if gt.shape != amap.shape:
                        gt = cv2.resize(gt, amap.shape[::-1], interpolation=cv2.INTER_NEAREST)
                small = (amap.shape[1] // scale, amap.shape[0] // scale)
                s_small = cv2.resize(amap, small, interpolation=cv2.INTER_AREA)
                g_small = cv2.resize((gt > 0).astype(np.uint8), small,
                                     interpolation=cv2.INTER_AREA) > 0
                v_small = cv2.resize(valid.astype(np.uint8), small,
                                     interpolation=cv2.INTER_NEAREST) > 0
                px_y.append(g_small[v_small])
                px_s.append(s_small[v_small])
            res = {"n_good": int(labels.count(False)), "n_defective": int(sum(labels)),
                   "image_auroc": auroc(labels, scores),
                   "pixel_auroc": auroc(np.concatenate(px_y), np.concatenate(px_s))
                   if px_y else float("nan"),
                   "sec_per_image": float(np.mean(times)) if times else float("nan"),
                   "masks_missing": n_missing}
            results[key][split] = res
            if n_missing:
                print(f"WARNING: {key} {split}: {n_missing} defective images have no mask")

    # ---- table ----
    print(f"\nmethod={args.method} dataset={args.dataset}")
    print(f"{'group':8} {'split':5} {'good':>5} {'bad':>5} {'img AUROC':>10} {'pix AUROC':>10} {'s/img':>6}")
    for key, per in results.items():
        for split, r in per.items():
            print(f"{key:8} {split:5} {r['n_good']:5d} {r['n_defective']:5d} "
                  f"{r['image_auroc']:10.3f} {r['pixel_auroc']:10.3f} {r['sec_per_image']:6.2f}")
    summary = {}
    for split in eval_splits:
        img_vals = [per[split]["image_auroc"] for per in results.values()]
        pix_vals = [per[split]["pixel_auroc"] for per in results.values()]
        summary[split] = {"image_auroc": float(np.nanmean(img_vals)),
                          "pixel_auroc": float(np.nanmean(pix_vals)),
                          "groups_used": int(np.sum(~np.isnan(img_vals)))}
        print(f"AVERAGE {split}: image {summary[split]['image_auroc']:.3f}, "
              f"pixel {summary[split]['pixel_auroc']:.3f} "
              f"({summary[split]['groups_used']} groups with both classes)")

    out = Path(args.out or f"outputs/{args.method}_{args.dataset}.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"results": results, "summary": summary}, indent=2))
    print(f"saved {out}")


if __name__ == "__main__":
    main()
