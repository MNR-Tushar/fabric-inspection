"""Defect length -> points -> accept / reject."""


def points_for(length_mm, table):
    for upper, points in table:
        if length_mm <= upper:
            return points
    return table[-1][1]


def grade(components, cfg):
    """Adds length_mm and points to every component; returns the overall verdict."""
    mm = cfg.get("mm_per_px")
    total = 0
    for comp in components:
        comp["length_mm"] = round(comp["length_px"] * mm, 1) if mm else None
        comp["points"] = points_for(comp["length_mm"], cfg["point_table_mm"]) if mm else None
        total += comp["points"] or 0
    if mm:
        reject = total >= cfg["reject_points"]
    else:
        reject = len(components) > 0
    return {"total_points": total if mm else None,
            "decision": "reject" if reject else "accept"}
