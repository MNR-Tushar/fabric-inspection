"""Choose image and pixel thresholds per AITEX fabric from the validation split."""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import torch
import yaml

from evaluate import (group_of, is_defective, load_gray, load_gt, pixel_samples,
                      read_split)
from src.baseline import GaborBaseline
from src.data import Resolver
from src.patchcore import PatchCore, greedy_coreset
from src.pipeline import map_baseline
from src.postprocess import make_mask
from src.preprocess import preprocess

FRACTIONS = [0.0, 0.4, 0.5, 0.6, 0.7, 0.8]     # mask threshold >= fraction x peak score
BASELINE_K = [0.0, 3.0, 5.0]                    # ... and >= median + k x spread of the map


def dice(pred, gt):
    return 2.0 * (pred & gt).sum() / max(pred.sum() + gt.sum(), 1)


def cv_good_scores(model, fit_rels, resolver, pre_cfg, cfg, folds=3):
    """Out-of-sample good image scores via k-fold CV on the fit split (zero test data)."""
    if len(fit_rels) < 6:
        return []
    img_feats = []
    for rel in sorted(fit_rels):
        pre, valid = preprocess(load_gray(resolver.path(rel)), pre_cfg)
        tiles, vtiles, _ = model._tiles(pre, valid)
        feats = model.embed_batches(tiles)
        h, w = feats.shape[1:3]
        keep = torch.from_numpy(np.stack(
            [cv2.resize(v.astype(np.float32), (w, h), interpolation=cv2.INTER_AREA) > 0.5
             for v in vtiles]))
        img_feats.append((pre, valid, feats[keep].cpu()))
    scores = []
    for fold in range(folds):
        hold = set(range(fold, len(img_feats), folds))
        feats_tr = torch.cat([img_feats[i][2] for i in range(len(img_feats)) if i not in hold])
        n = max(1, int(len(feats_tr) * cfg["coreset_ratio"]))
        idx = greedy_coreset(feats_tr, n, cfg.get("coreset_proj_dim", 128), cfg.get("seed", 0))
        m_cv = PatchCore(cfg, pretrained=False)
        m_cv.net = model.net
        m_cv.bank = feats_tr[idx].to(model.device).contiguous()
        for idx_i in sorted(hold):
            pre, valid, _ = img_feats[idx_i]
            amap = m_cv.score_map(pre, valid)
            scores.append(float(amap[valid].max()))
    return scores


def pick_image_threshold(labels, scores, margin, extra_good=()):
    y, s = np.asarray(labels, bool), np.asarray(scores, float)
    good = np.concatenate([s[~y], np.asarray(extra_good, float)])
    bad = s[y]
    if len(good) == 0:
        raise SystemExit("no defect-free validation image for this fabric")
    if len(bad) == 0:
        return float(good.max() * margin), f"no defective val image: max good score x {margin}"
    all_s = np.unique(np.concatenate([good, bad]))
    cands = np.concatenate([[all_s[0] - 1e-6], (all_s[:-1] + all_s[1:]) / 2, [all_s[-1] + 1e-6]])
    objs = []
    for t in cands:
        tpr = (bad > t).mean()
        fpr = (good > t).mean()
        objs.append(tpr - fpr if fpr <= 0.15 else tpr - 2.0 * fpr - 1.0)
    objs = np.array(objs)
    best_idx = np.flatnonzero(objs >= objs.max() - 1e-9)
    t_mid = float(np.median(cands[best_idx]))
    # Keep threshold near the lower edge of a wide gap so mild defects are still caught
    lo_vals = all_s[all_s < t_mid]
    hi_vals = all_s[all_s > t_mid]
    if len(lo_vals) and len(hi_vals):
        lo, hi = float(lo_vals[-1]), float(hi_vals[0])
        if hi - lo > 0.25:
            return lo + 0.15 * (hi - lo), "best TPR - FPR (FPR <= 15%) on CV fit + val"
    return t_mid, "best TPR - FPR (FPR <= 15%) on CV fit + val"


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
        extra_good = cv_good_scores(model, fit_groups.get(key, []), resolver, pre_cfg, cfg) if args.method == "patchcore" else []
        t_img, rule = pick_image_threshold(labels, scores, args.margin, extra_good=extra_good)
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
