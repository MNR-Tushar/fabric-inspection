"""Choose image and pixel thresholds per AITEX fabric from the validation split."""
import argparse
import json
from pathlib import Path

import numpy as np
import yaml

from evaluate import (group_of, is_defective, load_gray, load_gt, pixel_samples,
                      read_split)
from src.baseline import GaborBaseline
from src.data import Resolver
from src.patchcore import PatchCore
from src.pipeline import map_baseline
from src.postprocess import make_mask
from src.preprocess import preprocess

FRACTIONS = [0.0, 0.4, 0.5, 0.6, 0.7, 0.8]     # mask threshold >= fraction x peak score
BASELINE_K = [0.0, 3.0, 5.0]                    # ... and >= median + k x spread of the map


def dice(pred, gt):
    return 2.0 * (pred & gt).sum() / max(pred.sum() + gt.sum(), 1)


def pick_image_threshold(labels, scores, margin):
    y, s = np.asarray(labels, bool), np.asarray(scores, float)
    good, bad = s[~y], s[y]
    if len(good) == 0:
        raise SystemExit("no defect-free validation image for this fabric")
    if len(bad) == 0:
        return float(good.max() * margin), f"no defective val image: max good score x {margin}"
    u = np.unique(s)
    cands = np.concatenate([[u[0] - 1e-6], (u[:-1] + u[1:]) / 2, [u[-1] + 1e-6]])
    youden = np.array([(bad > t).mean() - (good > t).mean() for t in cands])
    return float(np.median(cands[youden == youden.max()])), "best TPR - FPR on validation"


def pick_pixel_threshold(pix_y, pix_s):
    """Threshold with the best pixel F1 on pooled validation pixels (None if no defect pixel)."""
    y, s = np.concatenate(pix_y), np.concatenate(pix_s)
    if y.sum() == 0:
        return None
    best_t, best_f1 = None, -1.0
    for t in np.quantile(s, 1 - np.geomspace(0.0005, 0.2, 200)):
        pred = s > t
        tp = (pred & y).sum()
        f1 = 2 * tp / max(pred.sum() + y.sum(), 1)
        if f1 > best_f1:
            best_t, best_f1 = float(t), float(f1)
    return best_t


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--method", default="patchcore", choices=["patchcore", "gabor"])
    parser.add_argument("--config", default=None, help="default: configs/aitex.yaml or configs/baseline.yaml")
    parser.add_argument("--data-config", default="configs/data.yaml")
    parser.add_argument("--pre-config", default="configs/preprocess.yaml")
    parser.add_argument("--grading", default="configs/grading.yaml")
    parser.add_argument("--banks-dir", default="outputs/banks")
    parser.add_argument("--data-root")
    parser.add_argument("--margin", type=float, default=1.15,
                        help="used only for a fabric with no defective validation image")
    parser.add_argument("--out", default=None, help="default: outputs/thresholds_aitex[_gabor].json")
    args = parser.parse_args()

    suffix = "" if args.method == "patchcore" else "_gabor"
    args.out = args.out or f"outputs/thresholds_aitex{suffix}.json"
    cfg = yaml.safe_load(Path(args.config or ("configs/aitex.yaml" if args.method == "patchcore"
                                              else "configs/baseline.yaml")).read_text())
    data_cfg = yaml.safe_load(Path(args.data_config).read_text())
    pre_cfg = {**yaml.safe_load(Path(args.pre_config).read_text()), **cfg.get("preprocess", {})}
    grade_cfg = yaml.safe_load(Path(args.grading).read_text())
    root = Path(args.data_root or data_cfg["aitex_root"])
    resolver = Resolver(root, "aitex")
    masks = {p.name[:-len("_mask.png")]: p for p in root.rglob("*_mask.png")}
    scale = cfg["eval"]["pixel_downscale"]

    groups, fit_groups = {}, {}
    for rel in read_split(data_cfg["split_dir"], "aitex", "val"):
        groups.setdefault(group_of("aitex", rel), []).append(rel)
    for rel in read_split(data_cfg["split_dir"], "aitex", "fit"):
        fit_groups.setdefault(group_of("aitex", rel), []).append(rel)

    out, dice_all = {}, {(f, k): [] for f in FRACTIONS for k in BASELINE_K}
    for key, files in sorted(groups.items()):
        if args.method == "patchcore":
            bank = Path(args.banks_dir) / "aitex" / key / "bank.pt"
            if not bank.exists():
                print(f"fabric {key}: skipped (no memory bank, no defect-free image to fit on)")
                continue
            model = PatchCore.load(bank, cfg)
        else:
            if key not in fit_groups:
                print(f"fabric {key}: skipped (no defect-free image to fit on)")
                continue
            model = GaborBaseline(cfg)
            model.fit(preprocess(load_gray(resolver.path(r)), pre_cfg) for r in fit_groups[key])
        labels, scores, px_y, px_s, kept = [], [], [], [], []
        for rel in files:
            img, valid = preprocess(load_gray(resolver.path(rel)), pre_cfg)
            amap = model.score_map(img, valid)
            bad = is_defective("aitex", rel)
            labels.append(bad)
            scores.append(float(amap[valid].max()))
            gt = load_gt("aitex", root, rel, masks, amap.shape, bad)
            if gt is not None:
                if bad:
                    kept.append((amap, gt > 0, valid))
                y, s = pixel_samples(amap, gt, valid, scale)
                px_y.append(y)
                px_s.append(s)
        t_img, rule = pick_image_threshold(labels, scores, args.margin)
        t_pix = pick_pixel_threshold(px_y, px_s)
        for amap, gt, valid in kept:                 # mask quality for each setting
            peak, (med, spread) = float(amap[valid].max()), map_baseline(amap, valid)
            for f in FRACTIONS:
                for k in BASELINE_K:
                    thr = max(min(t_pix or t_img, t_img), f * peak, med + k * spread)
                    pred, _ = make_mask(amap, valid, thr, grade_cfg["close_kernel"],
                                        grade_cfg["min_area_px"])
                    dice_all[(f, k)].append(dice(pred > 0, gt))
        n_bad, n_good = int(sum(labels)), int(len(labels) - sum(labels))
        out[key] = {"image_threshold": t_img, "pixel_threshold": t_pix if t_pix else t_img,
                    "rule": rule, "n_val_good": n_good, "n_val_defective": n_bad,
                    "reliable": n_good >= 5 and n_bad >= 5}
        flag = "" if out[key]["reliable"] else "   (few validation images, treat as rough)"
        print(f"fabric {key}: val good={n_good} defective={n_bad}  "
              f"image thr {t_img:.3f}, pixel thr {out[key]['pixel_threshold']:.3f}{flag}")
    mean_dice = {fk: float(np.mean(v)) if v else float("nan") for fk, v in dice_all.items()}
    best_f, best_k = max(mean_dice, key=lambda fk: -1 if np.isnan(mean_dice[fk]) else mean_dice[fk])
    print("\nmean mask Dice on validation (rows: k, columns: peak fraction)")
    print("      " + "".join(f"{f:>7}" for f in FRACTIONS))
    for k in BASELINE_K:
        print(f"k={k:<4}" + "".join(f"{mean_dice[(f, k)]:7.3f}" for f in FRACTIONS))
    print(f"-> using peak fraction {best_f}, k {best_k}")
    for entry in out.values():
        entry["mask_peak_fraction"], entry["mask_baseline_k"] = best_f, best_k
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out, indent=2))
    print(f"saved {args.out}")


if __name__ == "__main__":
    main()
