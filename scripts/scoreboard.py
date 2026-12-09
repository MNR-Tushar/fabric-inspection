"""Acceptance criteria A1-A5 on the test split, with PASS / FAIL and the numbers behind them."""
import argparse
import json
from pathlib import Path

import numpy as np


def mark(ok):
    return "PASS" if ok else "FAIL"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mvtec", default="outputs/patchcore_mvtec.json")
    parser.add_argument("--aitex", default="outputs/patchcore_aitex.json")
    parser.add_argument("--pipeline", default="outputs/pipeline_test.json")
    parser.add_argument("--out", default="outputs/scoreboard.md")
    args = parser.parse_args()
    lines = ["| Criterion | Target | Measured on test | Result |", "|---|---|---|---|"]

    if Path(args.mvtec).exists():
        s = json.loads(Path(args.mvtec).read_text())["summary"]["test"]
        ok = s["image_auroc"] >= 0.95 and s["pixel_auroc"] >= 0.93
        lines.append(f"| A1 MVTec textures | image AUROC >= 0.95, pixel >= 0.93 | "
                     f"image {s['image_auroc']:.3f}, pixel {s['pixel_auroc']:.3f} | {mark(ok)} |")
    if Path(args.aitex).exists():
        s = json.loads(Path(args.aitex).read_text())["summary"]["test"]
        ok = s["image_auroc"] >= 0.80 and s["pixel_auroc"] >= 0.85
        lines.append(f"| A2 AITEX | image AUROC >= 0.80, pixel >= 0.85 | "
                     f"image {s['image_auroc']:.3f}, pixel {s['pixel_auroc']:.3f} "
                     f"({s['groups_used']} fabrics) | {mark(ok)} |")

    data = json.loads(Path(args.pipeline).read_text())
    rows, summary = data["rows"], data["summary"]
    bad = [r for r in rows if r["defective"]]
    good = [r for r in rows if not r["defective"]]
    flag = lambda r: r["score"] > r["threshold"]
    for name, fn in (("anomaly flag (score > validation threshold)", flag),
                     ("final reject (after mask and points rule)", lambda r: r["decision"] == "reject")):
        recall = np.mean([fn(r) for r in bad])
        frr = np.mean([fn(r) for r in good])
        lines.append(f"| A3 recall / false reject, {name} | recall >= 85%, false reject <= 15% | "
                     f"recall {recall:.1%} ({sum(fn(r) for r in bad)}/{len(bad)}), "
                     f"false reject {frr:.1%} ({sum(fn(r) for r in good)}/{len(good)}) | "
                     f"{mark(recall >= 0.85 and frr <= 0.15)} |")

    seen = [r for r in bad if flag(r) and r["localized"] and r["len_gt_mm"]]
    if seen:
        rel = np.array([abs(r["len_pred_mm"] - r["len_gt_mm"]) / r["len_gt_mm"] for r in seen])
        lines.append(f"| A4 length error | within 10% of ground truth | "
                     f"median error {np.median(rel):.0%}, {np.mean(rel <= 0.10):.0%} of {len(seen)} "
                     f"detected defects within 10% | {mark(np.median(rel) <= 0.10)} |")
    breakdown = []
    if seen:
        gt = np.array([r["len_gt_mm"] for r in seen])
        for name, lo, hi in (("under 5 mm", 0, 5), ("5-20 mm", 5, 20), ("20-100 mm", 20, 100),
                             ("over 100 mm", 100, 1e9)):
            pick = (gt >= lo) & (gt < hi)
            if pick.any():
                breakdown.append(f"| {name} | {int(pick.sum())} | {np.median(rel[pick]):.0%} | "
                                 f"{np.mean(rel[pick] <= 0.10):.0%} |")
    lat = summary["latency_ms"]
    lines.append(f"| A5 latency | <= 2 s per image on laptop CPU | mean {lat['mean']/1000:.2f} s, "
                 f"p95 {lat['p95']/1000:.2f} s ({lat.get('n_runs', len(rows))} runs, "
                 f"{lat['device']}, {lat.get('torch_threads')} threads) | {mark(lat['mean'] <= 2000)} |")
    if breakdown:
        lines += ["", "A4 by ground-truth length of the longest defect:", "",
                  "| GT length | n | median relative error | within 10% |", "|---|---|---|---|"] + breakdown
    lines += ["", "A4 uses the longest predicted defect against the longest ground-truth defect, "
              "for images that were flagged and whose mask touches the ground truth; PASS means "
              "the median relative error is at most 10%. State this definition in the report.",
              f"Images evaluated: {len(rows)} ({len(bad)} defective, {len(good)} defect-free); "
              "fabric 08 is excluded because it has no defect-free image to fit on."]
    text = "\n".join(lines) + "\n"
    print(text)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(text, encoding="utf-8")


if __name__ == "__main__":
    main()
