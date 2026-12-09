"""Anomaly map -> binary mask -> defect components with length and position."""
import cv2
import numpy as np


def feret_length(points_xy):
    """Longest distance between two points of a region, in px (max Feret diameter)."""
    hull = cv2.convexHull(points_xy.astype(np.int32)).reshape(-1, 2).astype(np.float64)
    dist = np.sqrt(((hull[:, None, :] - hull[None, :, :]) ** 2).sum(-1))
    return float(dist.max()) + 1.0


def make_mask(amap, valid, threshold, close_kernel, min_area):
    """Returns (uint8 mask of kept regions, list of component dicts)."""
    mask = ((amap > threshold) & valid).astype(np.uint8)
    if close_kernel > 1:
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (close_kernel, close_kernel))
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    count, labels, stats, centers = cv2.connectedComponentsWithStats(mask, connectivity=8)
    kept = np.zeros_like(mask)
    comps = []
    for i in range(1, count):
        x, y, w, h, area = (int(v) for v in stats[i])
        if area < min_area:
            continue
        sub = labels[y:y + h, x:x + w] == i
        ys, xs = np.nonzero(sub)
        kept[y:y + h, x:x + w][sub] = 1
        comp_score = round(float(amap[y:y + h, x:x + w][sub].max()), 4)
        comps.append({"bbox": [x, y, w, h],
                      "center": [round(float(centers[i][0]), 1), round(float(centers[i][1]), 1)],
                      "area_px": area,
                      "length_px": round(feret_length(np.column_stack([xs + x, ys + y])), 1),
                      "score": comp_score,
                      "score_max": comp_score})
    comps.sort(key=lambda c: -c["length_px"])
    return kept, comps
