def iou(a: tuple, b: tuple) -> float:
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    ax2, ay2, bx2, by2 = ax + aw, ay + ah, bx + bw, by + bh
    ix1, iy1 = max(ax, bx), max(ay, by)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw, ih = max(0, ix2 - ix1), max(0, iy2 - iy1)
    inter = iw * ih
    if inter == 0:
        return 0.0
    union = aw * ah + bw * bh - inter
    return inter / union if union > 0 else 0.0


def non_max_suppression(candidates: list[tuple], iou_threshold: float) -> list[tuple]:
    """candidates: list of (box, score) với box=(x,y,w,h). Trả list đã lọc, sắp theo score giảm dần."""
    if not candidates:
        return []
    ordered = sorted(candidates, key=lambda c: c[1], reverse=True)
    kept = []
    for box, score in ordered:
        if all(iou(box, kb) <= iou_threshold for kb, _ in kept):
            kept.append((box, score))
    return kept
