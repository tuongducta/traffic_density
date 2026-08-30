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


def containment_ratio(a: tuple, b: tuple) -> float:
    """Phần diện tích giao nhau / diện tích khung NHỎ HƠN trong 2 khung. Khác IoU (chia
    cho diện tích HỢP), nên vẫn ra giá trị cao khi 1 khung nhỏ nằm gọn/gần gọn bên trong
    khung to (IoU lúc đó thấp vì diện tích 2 khung chênh lệch nhiều, dù về bản chất là
    1 khung bị khung kia "chèn" vào — chính là trường hợp WINDOW_SIZES nhiều tỉ lệ khác
    nhau cùng bắt trúng 1 xe)."""
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    ax2, ay2, bx2, by2 = ax + aw, ay + ah, bx + bw, by + bh
    ix1, iy1 = max(ax, bx), max(ay, by)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw, ih = max(0, ix2 - ix1), max(0, iy2 - iy1)
    inter = iw * ih
    if inter == 0:
        return 0.0
    min_area = min(aw * ah, bw * bh)
    return inter / min_area if min_area > 0 else 0.0


def non_max_suppression(
    candidates: list[tuple], iou_threshold: float, containment_threshold: float = 1.0
) -> list[tuple]:
    """candidates: list of (box, score) với box=(x,y,w,h). Trả list đã lọc, sắp theo score
    giảm dần. Loại 1 khung nếu nó CHỒNG LẤN THÔNG THƯỜNG (IoU > iou_threshold) HOẶC bị
    "chèn" (containment_ratio > containment_threshold) với 1 khung điểm cao hơn đã giữ —
    containment_threshold=1.0 (mặc định) tắt hẳn kiểm tra containment, giữ hành vi cũ."""
    if not candidates:
        return []
    ordered = sorted(candidates, key=lambda c: c[1], reverse=True)
    kept = []
    for box, score in ordered:
        overlaps_kept = any(
            iou(box, kb) > iou_threshold or containment_ratio(box, kb) > containment_threshold
            for kb, _ in kept
        )
        if not overlaps_kept:
            kept.append((box, score))
    return kept
