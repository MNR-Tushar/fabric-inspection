"""Inspect one fabric image: decision, defect length/points, JSON and overlay."""
import argparse
import json
import re
from pathlib import Path

import cv2
import yaml

from evaluate import load_gray
from src.patchcore import PatchCore
from src.pipeline import Inspector, draw_overlay


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--image", required=True)
    parser.add_argument("--fabric-code", help="default: read from the AITEX file name")
    parser.add_argument("--config", default="configs/aitex.yaml")
    parser.add_argument("--pre-config", default="configs/preprocess.yaml")
    parser.add_argument("--grading", default="configs/grading.yaml")
    parser.add_argument("--banks-dir", default="outputs/banks")
    parser.add_argument("--thresholds", default="outputs/thresholds_aitex.json")
    parser.add_argument("--out-dir", default="outputs/inspect")
    args = parser.parse_args()

    code = args.fabric_code
    if code is None:
        match = re.match(r"^\d+_\d{3}_(\d{2})\.png$", Path(args.image).name)
        if not match:
            raise SystemExit("Cannot read the fabric code from the file name. Use --fabric-code.")
        code = match.group(1)

    cfg = yaml.safe_load(Path(args.config).read_text())
    pre_cfg = {**yaml.safe_load(Path(args.pre_config).read_text()), **cfg.get("preprocess", {})}
    grade_cfg = yaml.safe_load(Path(args.grading).read_text())
    thresholds = json.loads(Path(args.thresholds).read_text())[code]
    model = PatchCore.load(Path(args.banks_dir) / "aitex" / code / "bank.pt", cfg)
    inspector = Inspector(model, pre_cfg, grade_cfg,
                          thresholds["image_threshold"], thresholds["pixel_threshold"],
                          thresholds.get("mask_peak_fraction", 0.0),
                          thresholds.get("mask_baseline_k", 0.0))

    img = load_gray(args.image)
    result, mask = inspector.run(img)
    result = {"image": Path(args.image).name, "fabric_code": code, **result}

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    stem = Path(args.image).stem
    (out / f"{stem}.json").write_text(json.dumps(result, indent=2))
    cv2.imwrite(str(out / f"{stem}.png"), draw_overlay(img, mask, result, inspector.last_map))
    print(json.dumps(result, indent=2))
    print(f"saved {out / (stem + '.json')} and {out / (stem + '.png')}")


if __name__ == "__main__":
    main()
