"""ROI (Region of Interest) — vùng đa giác giới hạn khu vực cần nhận diện xe/mật độ
trên mỗi location (vd chỉ mặt đường, bỏ vỉa hè/biển hiệu/nhà cửa xung quanh), cộng thêm
các "vùng loại trừ" (exclude zone) bên TRONG ROI — vd vạch kẻ đường, mũi tên sơn trên
mặt đường — hay bị nhận nhầm thành xe. Vẽ 1 lần cho cả location qua image_browser.py
("Vẽ ROI" cho vùng bao ngoài, "Vẽ vùng loại trừ" cho từng vùng loại trừ bên trong — có
thể vẽ nhiều vùng loại trừ), lưu data/area_/area_lane.json, dùng chung cho train
(features.py, density_features.py) và detect (detect.py).

Chưa vẽ gì cho 1 location thì mọi hàm ở đây coi như KHÔNG giới hạn (dùng cả ảnh), để
không phá pipeline của các location chưa có ROI.
"""

import json

import cv2
import numpy as np

from src.config import roi_path

MIN_POLYGON_POINTS = 3


def load_roi(location: str) -> dict:
    """Trả {"include": list[(x,y),...]|None, "exclude": [list[(x,y),...], ...]}.
    include=None nghĩa là chưa vẽ ROI bao ngoài (không giới hạn, dùng cả ảnh). Đọc
    được cả file định dạng cũ (chỉ có "points") để tương thích ngược."""
    path = roi_path(location)
    if not path.exists():
        return {"include": None, "exclude": []}
    data = json.loads(path.read_text(encoding="utf-8"))

    raw_include = data.get("include", data.get("points")) or []
    include = [tuple(p) for p in raw_include] if len(raw_include) >= MIN_POLYGON_POINTS else None

    exclude = [
        [tuple(p) for p in poly]
        for poly in (data.get("exclude") or [])
        if len(poly) >= MIN_POLYGON_POINTS
    ]
    return {"include": include, "exclude": exclude}


def save_roi(location: str, include: list, exclude: list | None = None) -> None:
    path = roi_path(location)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(
            {
                "include": [list(p) for p in include],
                "exclude": [[list(p) for p in poly] for poly in (exclude or [])],
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )


def delete_roi(location: str) -> None:
    path = roi_path(location)
    if path.exists():
        path.unlink()


def _fill_polygon(mask: np.ndarray, polygon: list, value: int) -> None:
    cv2.fillPoly(mask, [np.array(polygon, dtype=np.int32)], value)


def roi_mask(shape_hw: tuple, roi: dict | None) -> np.ndarray:
    """Mask nhị phân cùng kích thước ảnh: 255 trong ROI (đã trừ vùng loại trừ), 0 ngoài.
    roi=None hoặc chưa vẽ ROI bao ngoài -> bắt đầu từ toàn ảnh 255 (vẫn trừ vùng loại
    trừ nếu có)."""
    h, w = shape_hw
    roi = roi or {}
    include = roi.get("include")
    mask = np.zeros((h, w), dtype=np.uint8) if include else np.full((h, w), 255, dtype=np.uint8)
    if include:
        _fill_polygon(mask, include, 255)
    for poly in roi.get("exclude") or []:
        _fill_polygon(mask, poly, 0)
    return mask


def roi_bounding_box(shape_hw: tuple, roi: dict | None) -> tuple:
    """Trả (x, y, w, h) bao quanh vùng include, hoặc cả ảnh nếu chưa vẽ ROI bao ngoài."""
    h, w = shape_hw
    include = (roi or {}).get("include")
    if not include:
        return 0, 0, w, h
    xs = [p[0] for p in include]
    ys = [p[1] for p in include]
    x0, x1 = max(0, min(xs)), min(w, max(xs))
    y0, y1 = max(0, min(ys)), min(h, max(ys))
    return int(x0), int(y0), int(max(1, x1 - x0)), int(max(1, y1 - y0))


def _point_in_polygon(point: tuple, polygon: list) -> bool:
    pts = np.array(polygon, dtype=np.int32)
    return cv2.pointPolygonTest(pts, (float(point[0]), float(point[1])), False) >= 0


def box_in_roi(box: tuple, roi: dict | None) -> bool:
    """True nếu tâm box nằm trong vùng include (hoặc chưa vẽ ROI bao ngoài) VÀ không
    nằm trong bất kỳ vùng loại trừ nào (vạch kẻ đường, mũi tên...)."""
    roi = roi or {}
    x, y, w, h = box
    center = (x + w / 2, y + h / 2)
    include = roi.get("include")
    if include and not _point_in_polygon(center, include):
        return False
    for poly in roi.get("exclude") or []:
        if _point_in_polygon(center, poly):
            return False
    return True


def has_roi(roi: dict | None) -> bool:
    """True nếu location đã vẽ ROI bao ngoài HOẶC ít nhất 1 vùng loại trừ."""
    roi = roi or {}
    return bool(roi.get("include")) or bool(roi.get("exclude"))
