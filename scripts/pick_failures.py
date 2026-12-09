"""Pick failure cases from the pipeline test results, draw pictures, write a report table."""
import argparse
import json
from pathlib import Path

import cv2

from evaluate import load_gray
from src.data import Resolver
from src.service import InspectionService
import yaml


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--results", default="outputs/pipeline_test.json")
    parser.add_argument("--n", type=int, default=10)
    parser.add_argument("--banks-dir", default="outputs/banks")
    parser.add_argument("--thresholds", default="outputs/thresholds_aitex.json")
    parser.add_argument("--data-config", default="configs/data.yaml")
    parser.add_argument("--data-root")
    parser.add_argument("--out-dir", default="outputs/failures")
    parser.add_argument("--report", default="report/failure_cases.md")
    args = parser.parse_args()

    rows = json.loads(Path(args.results).read_text())["rows"]
    ratio = lambda r: r["score"] / r["threshold"]
    seg = [r for r in rows if r["dice"] is not None and r["decision"] == "reject"]
    pools = [
        ("missed defect", sorted([r for r in rows if r["defective"] and r["decision"] == "accept"], key=ratio), 4),
        ("false alarm", sorted([r for r in rows if not r["defective"] and r["decision"] == "reject"], key=lambda r: -ratio(r)), 3),
        ("mask misses the defect", sorted([r for r in seg if not r["localized"]], key=lambda r: -r["score"]), 3),
        ("weak mask (lowest Dice)", sorted([r for r in seg if r["localized"]], key=lambda r: r["dice"]), args.n),
    ]
    chosen, seen = [], set()

    def take(why, pool, limit):
        for r in pool:
            if len([c for c in chosen if c[0] == why]) >= limit or len(chosen) >= args.n:
                break
            if r["image"] not in seen:
                seen.add(r["image"])
                chosen.append((why, r))

    for why, pool, quota in pools:               # first the quotas ...
        take(why, pool, quota)
    for why, pool, _ in pools:                   # ... then fill up to n
        take(why, pool, args.n)
    print(f"{len(chosen)} cases chosen (failures found: "
          f"{sum(len(p) for _, p, _ in pools[:3])} missed / false alarm / mask misses)")

    data_cfg = yaml.safe_load(Path(args.data_config).read_text())
    root = Path(args.data_root or data_cfg["aitex_root"])
    resolver = Resolver(root, "aitex")
    masks = {p.name[:-len("_mask.png")]: p for p in root.rglob("*_mask.png")}
    svc = InspectionService(banks_dir=args.banks_dir, thresholds=args.thresholds)
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    lines = ["# Failure cases", "",
             "Red outline = predicted defect, green outline = ground truth. "
             "Fill the last column after looking at each picture. "
             "Things to check: fabric edge or blank-side border, lighting change "
             "(`map_median` far from the other images), very thin or very small defect, "
             "ground-truth mask that looks wrong, a pattern the fit images never showed.", "",
             "| # | Image | Fabric | Type | Score / threshold | Dice | Length pred / GT (mm) | Picture | Cause (write after looking) |",
             "|---|---|---|---|---|---|---|---|---|"]
    for i, (why, r) in enumerate(chosen, 1):
        img = load_gray(resolver.path(r["image"]))
        result, mask, vis = svc.inspect(img, r["fabric"])
        gt_path = masks.get(Path(r["image"]).stem)
        if gt_path is not None:
            gt = (load_gray(gt_path) > 0).astype("uint8")
            contours, _ = cv2.findContours(gt, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(vis[:img.shape[0]], contours, -1, (0, 255, 0), 2)   # top panel
        pic = out / f"{i:02d}_{why.split()[0]}_{Path(r['image']).stem}.png"
        cv2.imwrite(str(pic), vis)
        dice = f"{r['dice']:.2f}" if r["dice"] is not None else "-"
        length = f"{r['len_pred_mm']} / {r['len_gt_mm']}" if r["len_gt_mm"] is not None else "-"
        lines.append(f"| {i} | {r['image']} | {r['fabric']} | {why} | "
                     f"{r['score']:.2f} / {r['threshold']:.2f} (map median {r['map_median']:.2f}) | "
                     f"{dice} | {length} | {pic.as_posix()} | |")
        print(f"{i:2d}. {why:25s} {r['image']}  -> {pic}")
    Path(args.report).parent.mkdir(parents=True, exist_ok=True)
    Path(args.report).write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"saved {args.report}")


if __name__ == "__main__":
    main()
