"""One image in, JSON result and overlay picture out."""
import time

import cv2
import numpy as np

from src.grading import grade
from src.postprocess import make_mask
from src.preprocess import preprocess


def map_baseline(amap, valid):
    """(median, robust spread) of the anomaly map over the fabric area."""
    vals = amap[valid]
    med = float(np.median(vals))
    return med, 1.4826 * float(np.median(np.abs(vals - med)))


class Inspector:
    def __init__(self, model, pre_cfg, grade_cfg, image_threshold, pixel_threshold,
                 mask_peak_fraction=0.0, mask_baseline_k=0.0):
        self.model, self.pre_cfg, self.grade_cfg = model, pre_cfg, grade_cfg
        self.t_img = image_threshold
        self.t_pix = min(pixel_threshold, image_threshold)
        self.peak_fraction = mask_peak_fraction   # mask threshold is at least this x the peak score
        self.baseline_k = mask_baseline_k         # ... and at least median + k x spread of the map

    def run(self, img):
        """img: 2-D uint8 grayscale. Returns (result dict, mask)."""
        start = time.perf_counter()
        pre, valid = preprocess(img, self.pre_cfg)
        amap = self.model.score_map(pre, valid)
        self.last_map = amap                        # for the overlay picture
        score = float(amap[valid].max())
        flagged = score > self.t_img
        mask, comps = np.zeros(img.shape, np.uint8), []
        base = map_baseline(amap, valid)            # also logged for good images (diagnosis)
        if flagged:
            thr = max(self.t_pix, self.peak_fraction * score, base[0] + self.baseline_k * base[1])
            mask, comps = make_mask(amap, valid, thr, self.grade_cfg["close_kernel"],
                                    self.grade_cfg["min_area_px"])
        verdict = grade(comps, self.grade_cfg)
        result = {"image_score": round(score, 4), "image_threshold": round(self.t_img, 4),
                  "pixel_threshold": round(self.t_pix, 4),
                  "mask_peak_fraction": self.peak_fraction, "mask_baseline_k": self.baseline_k,
                  "map_median": round(base[0], 4), "map_spread": round(base[1], 4),
                  "flagged": flagged,
                  "decision": verdict["decision"], "total_points": verdict["total_points"],
                  "defects": comps,
                  "latency_ms": round((time.perf_counter() - start) * 1000)}
        return result, mask


def draw_overlay(img, mask, result, amap=None):
    """Top: image with defect contours, boxes and labels. Bottom (if amap is given): heat-map."""
    vis = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(vis, contours, -1, (0, 0, 255), 2)
    for i, comp in enumerate(result["defects"], 1):
        x, y, w, h = comp["bbox"]
        cv2.rectangle(vis, (x, y), (x + w, y + h), (0, 255, 255), 1)
        length = f"{comp['length_mm']} mm" if comp["length_mm"] is not None else f"{comp['length_px']} px"
        pts = f", {comp['points']} pt" if comp["points"] is not None else ""
        cv2.putText(vis, f"#{i} {length}{pts}", (x, max(18, y - 6)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
    cv2.putText(vis, f"{result['decision'].upper()}  score {result['image_score']}",
                (8, vis.shape[0] - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
    if amap is None:
        return vis
    low, high = result["map_median"], max(result["image_score"], result["map_median"] + 1e-6)
    heat = cv2.applyColorMap((np.clip((amap - low) / (high - low), 0, 1) * 255).astype(np.uint8),
                             cv2.COLORMAP_JET)
    blend = cv2.addWeighted(cv2.cvtColor(img, cv2.COLOR_GRAY2BGR), 0.4, heat, 0.6, 0)
    cv2.drawContours(blend, contours, -1, (255, 255, 255), 1)
    return np.vstack([vis, blend])
