"""Run the full inspection pipeline on the AITEX test split: decision, mask, length, latency."""
import argparse
import csv
import json
import os
import platform
import time
from pathlib import Path

import numpy as np
import torch
import yaml

from evaluate import group_of, is_defective, load_gray, load_gt, read_split
from src.baseline import GaborBaseline
from src.data import Resolver
from src.patchcore import PatchCore
from src.pipeline import Inspector
from src.preprocess import preprocess
from src.postprocess import make_mask


def longest_gt_length(gt):
    _, comps = make_mask(gt.astype(np.float32), np.ones(gt.shape, bool), 0.5, 1, 1)
    return comps[0]["length_px"] if comps else 0.0


def ratio(a, b):
    return float(a / b) if b else float("nan")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", default="test", choices=["val", "test"])
    parser.add_argument("--method", default="patchcore", choices=["patchcore", "gabor"])
    parser.add_argument("--config", default=None)
    parser.add_argument("--data-config", default="configs/data.yaml")
    parser.add_argument("--pre-config", default="configs/preprocess.yaml")
    parser.add_argument("--grading", default="configs/grading.yaml")
    parser.add_argument("--banks-dir", default="outputs/banks")
    parser.add_argument("--thresholds", default=None)
    parser.add_argument("--data-root")
    parser.add_argument("--device", default=None, help="cpu or cuda (default: from config)")
    parser.add_argument("--max-images", type=int, help="quick run on the first N images")
    parser.add_argument("--out-dir", default="outputs")
    args = parser.parse_args()

    suffix = "" if args.method == "patchcore" else "_gabor"
    args.thresholds = args.thresholds or f"outputs/thresholds_aitex{suffix}.json"
    cfg = yaml.safe_load(Path(args.config or ("configs/aitex.yaml" if args.method == "patchcore"
                                              else "configs/baseline.yaml")).read_text())
    if args.device:
        cfg["device"] = args.device
    data_cfg = yaml.safe_load(Path(args.data_config).read_text())
    pre_cfg = {**yaml.safe_load(Path(args.pre_config).read_text()), **cfg.get("preprocess", {})}
    grade_cfg = yaml.safe_load(Path(args.grading).read_text())
    thresholds = json.loads(Path(args.thresholds).read_text())
    root = Path(args.data_root or data_cfg["aitex_root"])
    resolver = Resolver(root, "aitex")
    masks = {p.name[:-len("_mask.png")]: p for p in root.rglob("*_mask.png")}

    files = read_split(data_cfg["split_dir"], "aitex", args.split)
    if args.max_images:
        files = files[:args.max_images]
    groups, fit_groups = {}, {}
    for rel in files:
        groups.setdefault(group_of("aitex", rel), []).append(rel)
    for rel in read_split(data_cfg["split_dir"], "aitex", "fit"):
        fit_groups.setdefault(group_of("aitex", rel), []).append(rel)

    rows, latencies, warmed = [], [], False
    for key, rels in sorted(groups.items()):
        bank = Path(args.banks_dir) / "aitex" / key / "bank.pt"
        has_model = bank.exists() if args.method == "patchcore" else key in fit_groups
        if key not in thresholds or not has_model:
            print(f"NOTE: fabric {key}: {len(rels)} {args.split} images skipped "
                  f"(no defect-free image to fit a model on)")
            groups[key] = []
            continue
        th = thresholds[key]
        if args.method == "patchcore":
            model = PatchCore.load(bank, cfg)
        else:
            model = GaborBaseline(cfg)
            model.fit(preprocess(load_gray(resolver.path(r)), pre_cfg) for r in fit_groups[key])
        insp = Inspector(model, pre_cfg, grade_cfg, th["image_threshold"], th["pixel_threshold"],
                         th.get("mask_peak_fraction", 0.0), th.get("mask_baseline_k", 0.0))
        for rel in rels:
            img = load_gray(resolver.path(rel))
            if not warmed:                         # first call is slow (allocation), not timed
                insp.run(img)
                warmed = True
            res, mask = insp.run(img)
            latencies.append(res["latency_ms"])
            bad = is_defective("aitex", rel)
            row = {"image": Path(rel).name, "fabric": key, "defective": bad,
                   "decision": res["decision"], "score": res["image_score"],
                   "threshold": res["image_threshold"], "map_median": res["map_median"], "n_defects": len(res["defects"]),
                   "total_points": res["total_points"], "latency_ms": res["latency_ms"],
                   "dice": None, "iou": None, "localized": None,
                   "len_pred_mm": None, "len_gt_mm": None}
            gt = load_gt("aitex", root, rel, masks, img.shape, bad)
            if bad and gt is not None:
                pred, g = mask > 0, gt > 0
                inter = (pred & g).sum()
                row.update(dice=float(2 * inter / max(pred.sum() + g.sum(), 1)),
                           iou=float(inter / max((pred | g).sum(), 1)),
                           localized=bool(inter > 0))
                mm = grade_cfg.get("mm_per_px")
                if mm:
                    row["len_gt_mm"] = round(longest_gt_length(g) * mm, 1)
                    row["len_pred_mm"] = res["defects"][0]["length_mm"] if res["defects"] else 0.0
            elif bad:
                print(f"WARNING: no mask for {Path(rel).name}")
            rows.append(row)
        print(f"fabric {key}: {len(rels)} images done")

    # ---- decision table ----
    def counts(sub):
        tp = sum(r["defective"] and r["decision"] == "reject" for r in sub)
        fn = sum(r["defective"] and r["decision"] == "accept" for r in sub)
        fp = sum((not r["defective"]) and r["decision"] == "reject" for r in sub)
        tn = sum((not r["defective"]) and r["decision"] == "accept" for r in sub)
        prec, rec = ratio(tp, tp + fp), ratio(tp, tp + fn)
        f1 = ratio(2 * tp, 2 * tp + fp + fn)
        return {"tp": tp, "fn": fn, "fp": fp, "tn": tn, "precision": prec, "recall": rec,
                "f1": f1, "accuracy": ratio(tp + tn, len(sub))}

    print(f"\nsplit={args.split}   decision = final accept/reject of the pipeline")
    print(f"{'fabric':7} {'TP':>3} {'FN':>3} {'FP':>3} {'TN':>3} {'prec':>6} {'recall':>6} {'F1':>6}")
    per_fabric = {}
    done = [k for k in sorted(groups) if groups[k]]
    for key in done:
        c = per_fabric[key] = counts([r for r in rows if r["fabric"] == key])
        print(f"{key:7} {c['tp']:3d} {c['fn']:3d} {c['fp']:3d} {c['tn']:3d} "
              f"{c['precision']:6.2f} {c['recall']:6.2f} {c['f1']:6.2f}")
    total = counts(rows)
    print(f"{'ALL':7} {total['tp']:3d} {total['fn']:3d} {total['fp']:3d} {total['tn']:3d} "
          f"{total['precision']:6.2f} {total['recall']:6.2f} {total['f1']:6.2f}   "
          f"accuracy {total['accuracy']:.3f}")

    # ---- baseline level of the anomaly map: good vs defective images ----
    print("\nmedian anomaly score over the fabric (good / defective images; a big gap means the "
          "whole image looks different, not just the defect)")
    for key in done:
        g = [r["map_median"] for r in rows if r["fabric"] == key and not r["defective"]]
        d = [r["map_median"] for r in rows if r["fabric"] == key and r["defective"]]
        if g and d:
            print(f"  fabric {key}: good {np.mean(g):.2f}   defective {np.mean(d):.2f}")

    # ---- mask and length ----
    seg = [r for r in rows if r["dice"] is not None]
    summary = {"decision": total, "per_fabric": per_fabric}

    def mask_report(label, sub, key):
        if not sub:
            return
        located = [r for r in sub if r["localized"]]
        err = [abs(r["len_pred_mm"] - r["len_gt_mm"]) for r in located if r["len_pred_mm"] is not None]
        summary[key] = {"n": len(sub), "mean_dice": float(np.mean([r["dice"] for r in sub])),
                        "mean_iou": float(np.mean([r["iou"] for r in sub])),
                        "localized_rate": len(located) / len(sub),
                        "length_error_mm_median": float(np.median(err)) if err else None,
                        "length_error_mm_mean": float(np.mean(err)) if err else None,
                        "length_error_n": len(err)}
        m = summary[key]
        text = (f"\nmask, {label} ({m['n']} images): Dice {m['mean_dice']:.3f}, IoU {m['mean_iou']:.3f}, "
                f"mask touches the ground truth in {m['localized_rate']:.0%}")
        if err:
            text += (f"\n  longest-defect length error on the {len(err)} located ones: "
                     f"median {m['length_error_mm_median']:.1f} mm, mean {m['length_error_mm_mean']:.1f} mm")
        print(text)

    mask_report("all defective images (a missed defect counts as an empty mask)", seg, "mask")
    mask_report("only the defective images the pipeline rejected",
                [r for r in seg if r["decision"] == "reject"], "mask_detected")

    # ---- latency ----
    lat = np.array(latencies, float)
    summary["latency_ms"] = {"mean": float(lat.mean()), "median": float(np.median(lat)),
                             "p95": float(np.percentile(lat, 95)), "max": float(lat.max()),
                             "device": getattr(model, "device", "cpu"), "cpu": platform.processor(),
                             "cores": os.cpu_count(), "os": platform.platform(),
                             "python": platform.python_version(), "torch": torch.__version__,
                             "torch_threads": torch.get_num_threads(), "n_runs": int(len(lat))}
    print(f"\nlatency per image over {len(lat)} runs, first image excluded as warm-up "
          f"({getattr(model, 'device', 'cpu')}, {torch.get_num_threads()} threads, "
          f"preprocess + score + mask + grading): mean {lat.mean():.0f} ms, "
          f"median {np.median(lat):.0f} ms, p95 {np.percentile(lat, 95):.0f} ms")

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / f"pipeline{suffix}_{args.split}.json").write_text(json.dumps({"summary": summary, "rows": rows}, indent=2))
    fails = ([dict(r, why="missed defect") for r in rows if r["defective"] and r["decision"] == "accept"] +
             [dict(r, why="false alarm") for r in rows if not r["defective"] and r["decision"] == "reject"] +
             [dict(r, why="poor mask") for r in seg if r["localized"] and r["dice"] < 0.2])
    with open(out / f"failures{suffix}_{args.split}.csv", "w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=["why"] + list(rows[0]))
        writer.writeheader()
        writer.writerows(fails)
    print(f"saved {out / ('pipeline' + suffix + '_' + args.split + '.json')} and failures{suffix}_{args.split}.csv "
          f"({len(fails)} failure rows, pick the 10 failure cases from here)")


if __name__ == "__main__":
    main()
