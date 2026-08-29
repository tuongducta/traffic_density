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


def intersection_over_min_area(a: tuple, b: tuple) -> float:
    """Intersection chia diện tích box nhỏ hơn, hữu ích cho hai box lồng nhau."""
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    iw = max(0, min(ax + aw, bx + bw) - max(ax, bx))
    ih = max(0, min(ay + ah, by + bh) - max(ay, by))
    smaller = min(aw * ah, bw * bh)
    return (iw * ih) / smaller if smaller > 0 else 0.0


def normalized_center_distance(a: tuple, b: tuple) -> float:
    """Khoảng cách tâm chuẩn hoá theo cạnh nhỏ nhất của hai box."""
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    acx, acy = ax + aw / 2, ay + ah / 2
    bcx, bcy = bx + bw / 2, by + bh / 2
    scale = max(1.0, min(aw, ah, bw, bh))
    return ((acx - bcx) ** 2 + (acy - bcy) ** 2) ** 0.5 / scale


def non_max_suppression(
    candidates: list[tuple],
    iou_threshold: float,
    iom_threshold: float = 1.0,
    center_distance_ratio: float = 0.0,
) -> list[tuple]:
    """Lọc box trùng theo IoU, box lồng nhau và khoảng cách tâm.

    ``center_distance_ratio=0`` giữ tương thích hành vi NMS cũ.
    """
    if not candidates:
        return []
    ordered = sorted(candidates, key=lambda c: c[1], reverse=True)
    kept = []
    for box, score in ordered:
        duplicate = any(
            iou(box, kept_box) > iou_threshold
            or intersection_over_min_area(box, kept_box) > iom_threshold
            or (
                center_distance_ratio > 0
                and normalized_center_distance(box, kept_box) < center_distance_ratio
            )
            for kept_box, _ in kept
        )
        if not duplicate:
            kept.append((box, score))
    return kept
