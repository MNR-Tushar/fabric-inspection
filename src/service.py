"""Everything needed to inspect an AITEX image. Shared by demo.py and the failure pictures."""
import json
import re
from pathlib import Path

import yaml

from src.patchcore import PatchCore
from src.pipeline import Inspector, draw_overlay

NAME = re.compile(r"^\d+_\d{3}_(\d{2})\.png$")


def fabric_code_from_name(name):
    match = NAME.match(Path(name).name)
    return match.group(1) if match else None


class InspectionService:
    def __init__(self, config="configs/aitex.yaml", pre_config="configs/preprocess.yaml",
                 grading="configs/grading.yaml", banks_dir="outputs/banks",
                 thresholds="outputs/thresholds_aitex.json"):
        self.cfg = yaml.safe_load(Path(config).read_text())
        self.pre_cfg = {**yaml.safe_load(Path(pre_config).read_text()),
                        **self.cfg.get("preprocess", {})}
        self.grade_cfg = yaml.safe_load(Path(grading).read_text())
        self.banks_dir = Path(banks_dir)
        self.thresholds = json.loads(Path(thresholds).read_text())
        self.cache = {}

    def codes(self):
        """Fabric codes that have both a threshold and a memory bank."""
        return sorted(k for k in self.thresholds
                      if (self.banks_dir / "aitex" / k / "bank.pt").exists())

    def inspector(self, code):
        if code not in self.cache:
            if code not in self.codes():
                raise ValueError(f"No memory bank and threshold for fabric {code}. "
                                 f"Available: {', '.join(self.codes())}")
            th = self.thresholds[code]
            model = PatchCore.load(self.banks_dir / "aitex" / code / "bank.pt", self.cfg)
            self.cache[code] = Inspector(model, self.pre_cfg, self.grade_cfg,
                                         th["image_threshold"], th["pixel_threshold"],
                                         th.get("mask_peak_fraction", 0.0),
                                         th.get("mask_baseline_k", 0.0))
        return self.cache[code]

    def inspect(self, img, code):
        """img: 2-D uint8. Returns (result dict, mask, overlay in BGR)."""
        insp = self.inspector(code)
        result, mask = insp.run(img)
        return result, mask, draw_overlay(img, mask, result, insp.last_map)


def summary_text(result):
    lines = [f"Decision: {result['decision'].upper()}   "
             f"(score {result['image_score']}, threshold {result['image_threshold']})",
             f"Defects found: {len(result['defects'])}   Total points: {result['total_points']}   "
             f"Time: {result['latency_ms']} ms"]
    for i, d in enumerate(result["defects"], 1):
        length = f"{d['length_mm']} mm" if d["length_mm"] is not None else f"{d['length_px']} px"
        lines.append(f"  #{i}: length {length}, points {d['points']}, "
                     f"at x={d['center'][0]:.0f} y={d['center'][1]:.0f}")
    return "\n".join(lines)
