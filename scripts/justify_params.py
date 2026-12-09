"""Justify min_area_px (F4) and reject_points (F5) on the VALIDATION split only."""
import argparse
import json
from pathlib import Path

import numpy as np
import yaml

from evaluate import group_of, is_defective, load_gray, load_gt
from src.data import Resolver
from src.grading import grade
from src.pipeline import map_baseline
from src.postprocess import make_mask
from src.service import InspectionService
from evaluate import read_split

MIN_AREAS = [0, 9, 25, 50, 100, 200, 400]
REJECT_POINTS = [1, 2, 3, 4]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--banks-dir", default="outputs/banks")
    parser.add_argument("--thresholds", default="outputs/thresholds_aitex.json")
    parser.add_argument("--data-config", default="configs/data.yaml")
    parser.add_argument("--data-root")
    parser.add_argument("--out", default="outputs/justify_params.md")
    args = parser.parse_args()

    svc = InspectionService(banks_dir=args.banks_dir, thresholds=args.thresholds)
    data_cfg = yaml.safe_load(Path(args.data_config).read_text())
    root = Path(args.data_root or data_cfg["aitex_root"])
    resolver = Resolver(root, "aitex")
    masks = {p.name[:-len("_mask.png")]: p for p in root.rglob("*_mask.png")}
    files = [r for r in read_split(data_cfg["split_dir"], "aitex", "val")
             if group_of("aitex", r) in svc.codes()]

    cache = []                                    # one anomaly map per validation image
    for rel in files:
        insp = svc.inspector(group_of("aitex", rel))
        img = load_gray(resolver.path(rel))
        result, _ = insp.run(img)
        from src.preprocess import preprocess
        _, valid = preprocess(img, svc.pre_cfg)
        bad = is_defective("aitex", rel)
        gt = load_gt("aitex", root, rel, masks, img.shape, bad)
        cache.append((insp, insp.last_map, valid, bad, None if gt is None else gt > 0, result["flagged"]))
    n_bad = sum(c[3] for c in cache)
    n_good = len(cache) - n_bad

    def run(min_area, reject_points):
        cfg = dict(svc.grade_cfg, min_area_px=min_area, reject_points=reject_points)
        tp = fp = 0
        dices, comps_good = [], 0
        for insp, amap, valid, bad, gt, flagged in cache:
            comps = []
            if flagged:
                score = float(amap[valid].max())
                med, spread = map_baseline(amap, valid)
                thr = max(insp.t_pix, insp.peak_fraction * score, med + insp.baseline_k * spread)
                mask, comps = make_mask(amap, valid, thr, cfg["close_kernel"], min_area)
            reject = grade(comps, cfg)["decision"] == "reject"
            tp += bad and reject
            fp += (not bad) and reject
            comps_good += (not bad) and len(comps)
            if bad and gt is not None and flagged:
                dices.append(2 * (mask > 0)[gt].sum() / max((mask > 0).sum() + gt.sum(), 1))
        return tp / max(n_bad, 1), fp / max(n_good, 1), comps_good, float(np.mean(dices)) if dices else float("nan")

    lines = [f"Validation split only: {n_bad} defective, {n_good} defect-free images "
             "(2 defect-free per fabric, so rates are coarse).", "",
             "## F4: minimum defect size (reject_points = current setting)", "",
             "| min_area_px | recall | false reject | components in good images | mean Dice (flagged defective) |",
             "|---|---|---|---|---|"]
    for a in MIN_AREAS:
        r, f, c, d = run(a, svc.grade_cfg["reject_points"])
        lines.append(f"| {a} | {r:.0%} | {f:.0%} | {c} | {d:.3f} |")
    lines += ["", "## F5: reject rule on total points (min_area_px = current setting)", "",
              "| reject if points >= | recall | false reject |", "|---|---|---|"]
    for k in REJECT_POINTS:
        r, f, _, _ = run(svc.grade_cfg["min_area_px"], k)
        lines.append(f"| {k} | {r:.0%} | {f:.0%} |")
    text = "\n".join(lines) + "\n"
    print(text)
    Path(args.out).write_text(text, encoding="utf-8")


if __name__ == "__main__":
    main()
