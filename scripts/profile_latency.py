"""Where do the milliseconds go? Stage timings per image on this machine (run it on the laptop CPU)."""
import argparse
import time
from pathlib import Path

import numpy as np
import torch
import yaml

from evaluate import group_of, load_gray, read_split
from src.data import Resolver
from src.grading import grade
from src.pipeline import map_baseline
from src.postprocess import make_mask
from src.preprocess import preprocess
from src.service import InspectionService


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--n", type=int, default=30)
    parser.add_argument("--split", default="test")
    parser.add_argument("--banks-dir", default="outputs/banks")
    parser.add_argument("--thresholds", default="outputs/thresholds_aitex.json")
    parser.add_argument("--data-config", default="configs/data.yaml")
    parser.add_argument("--data-root")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--threads", type=int, help="torch threads (default: torch's choice)")
    parser.add_argument("--config", default="configs/aitex.yaml")
    args = parser.parse_args()
    if args.threads:
        torch.set_num_threads(args.threads)

    svc = InspectionService(config=args.config, banks_dir=args.banks_dir, thresholds=args.thresholds)
    svc.cfg["device"] = args.device
    data_cfg = yaml.safe_load(Path(args.data_config).read_text())
    resolver = Resolver(args.data_root or data_cfg["aitex_root"], "aitex")
    rels = [r for r in read_split(data_cfg["split_dir"], "aitex", args.split)
            if group_of("aitex", r) in svc.codes()]
    rels = rels[::max(1, len(rels) // args.n)][:args.n]          # spread over the split

    totals = {"read": 0.0, "preprocess": 0.0, "features": 0.0, "nearest_neighbour": 0.0,
              "stitch_blur": 0.0, "mask_grade": 0.0}
    sizes, warmed = [], False
    for rel in rels:
        code = group_of("aitex", rel)
        insp = svc.inspector(code)
        t = time.perf_counter()
        img = load_gray(resolver.path(rel))
        t_read = time.perf_counter() - t
        for run in range(2 if not warmed else 1):             # first image is run twice: warm-up
            timings = {}
            t = time.perf_counter()
            pre, valid = preprocess(img, svc.pre_cfg)
            t_pre = time.perf_counter() - t
            amap = insp.model.score_map(pre, valid, timings)
            t = time.perf_counter()
            med, spread = map_baseline(amap, valid)
            thr = max(insp.t_pix, insp.peak_fraction * float(amap[valid].max()), med + insp.baseline_k * spread)
            _, comps = make_mask(amap, valid, thr, svc.grade_cfg["close_kernel"], svc.grade_cfg["min_area_px"])
            grade(comps, svc.grade_cfg)
            t_post = time.perf_counter() - t
        warmed = True
        sizes.append(valid.mean())
        for k, v in (("read", t_read), ("preprocess", t_pre), ("mask_grade", t_post), *timings.items()):
            totals[k] += v
    n = len(rels)
    whole = sum(v for k, v in totals.items() if k != "read")
    print(f"{n} images, device {args.device}, {torch.get_num_threads()} threads, "
          f"mean fabric share of the image {np.mean(sizes):.0%}")
    print(f"{'stage':20} {'mean ms':>8} {'share':>7}")
    for k, v in totals.items():
        tag = "  (not counted in latency)" if k == "read" else ""
        print(f"{k:20} {1000 * v / n:8.0f} {'' if k == 'read' else format(v / whole, '7.0%')}{tag}")
    print(f"{'total (no read)':20} {1000 * whole / n:8.0f}")


if __name__ == "__main__":
    main()
