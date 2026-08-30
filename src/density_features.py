"""[Stage 5] Đặc trưng cho phân loại mật độ cả frame (bình thường/đông xe/kẹt xe):
với mỗi frame, vẽ toàn bộ box xe (đã gán nhãn) thành mask nhị phân (nền đen, box
tô trắng) cùng kích thước ảnh gốc, resize mask về DENSITY_MASK_GRID (chính là
gộp trung bình theo ô lưới nhờ cv2.INTER_AREA) rồi thêm tỉ lệ diện tích bị che
làm đặc trưng.

Nếu location đã vẽ ROI (xem src/roi.py): mask bị cắt về đúng vùng ROI trước khi
resize + tỉ lệ diện tích bị che tính trên diện tích ROI (không phải cả ảnh) — để
không bị pha loãng/nhiễu bởi vùng ngoài ROI (vỉa hè, biển hiệu, nhà cửa...).
"""

import json
import logging

import cv2
import numpy as np
import pandas as pd

from src.config import (
    DENSITY_MASK_GRID,
    boxes_csv_path,
    density_labels_path,
    images_dir,
)
from src.roi import has_roi, load_roi, roi_bounding_box, roi_mask

logger = logging.getLogger(__name__)


def load_density_labels(location: str) -> dict:
    """Đọc data/mat_do/mat_do_xe.json ({frame: label_id}), nhãn lấy từ
    cột label_id trong file DataSet - <ngày>.csv qua src/import_dataset.py."""
    path = density_labels_path(location)
    if not path.exists():
        raise FileNotFoundError(
            f"Chưa có {path}. Chạy `python -m src.import_dataset --location {location}` "
            f"để nhập nhãn mật độ từ file DataSet trước."
        )
    with open(path, "r", encoding="utf-8") as f:
        labels = json.load(f)
    logger.info("Đọc %d nhãn mật độ từ %s", len(labels), path)
    return labels


def build_occupancy_mask(shape_hw: tuple, boxes: list) -> np.ndarray:
    h, w = shape_hw
    mask = np.zeros((h, w), dtype=np.uint8)
    for x, y, bw, bh in boxes:
        mask[max(0, y):y + bh, max(0, x):x + bw] = 255
    return mask


def mask_features(mask: np.ndarray, roi: dict | None = None) -> np.ndarray:
    """roi: {"include": [...], "exclude": [[...], ...]} (xem src/roi.py). Nếu có vẽ
    ROI, cắt mask về đúng bounding box của vùng include trước khi resize, và tính tỉ
    lệ diện tích bị che trên diện tích ROI thật (đã trừ vùng loại trừ) — không phải
    cả ảnh."""
    grid_w, grid_h = DENSITY_MASK_GRID
    if has_roi(roi):
        roi_m = roi_mask(mask.shape, roi)
        masked = cv2.bitwise_and(mask, roi_m)
        x, y, w, h = roi_bounding_box(mask.shape, roi)
        crop = masked[y:y + h, x:x + w]
        roi_crop = roi_m[y:y + h, x:x + w]
        roi_area = max(1, int((roi_crop > 0).sum()))
        occupancy_ratio = float((crop > 0).sum()) / roi_area
        small = cv2.resize(crop, (grid_w, grid_h), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
    else:
        small = cv2.resize(mask, (grid_w, grid_h), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
        occupancy_ratio = float((mask > 0).mean())
    return np.concatenate([small.flatten(), [occupancy_ratio]])


def occupancy_ratio(mask: np.ndarray, roi: dict | None = None) -> float:
    """Chỉ số mật độ dạng số: tỉ lệ diện tích bị che bởi box xe (0..1) — chính là
    đặc trưng cuối của mask_features(), tách riêng ra để ghi log/hiển thị mà không
    cần quan tâm phần grid đặc trưng."""
    return float(mask_features(mask, roi)[-1])


def classify_mask(mask: np.ndarray, bundle: dict, roi: dict | None = None) -> tuple:
    """Dùng bundle model đã train (train_density.py, joblib.load) để phân loại 1 mask
    nhị phân. Trả (label_id, label_name)."""
    feat = mask_features(mask, roi)[None, :]
    feat_pca = bundle["pca"].transform(bundle["scaler"].transform(feat))
    label_id = int(bundle["svm"].predict(feat_pca)[0])
    label_name = bundle["label_names"].get(label_id, str(label_id))
    logger.debug("classify_mask: occupancy_ratio=%.4f -> %s", feat[0, -1], label_name)
    return label_id, label_name


def build_dataset(location: str):
    """Trả (X, y, frames): X là ma trận đặc trưng mask thô (chưa scale/PCA), y là
    label_id mật độ (0/1/2), frames là tên frame tương ứng từng dòng của X."""
    labels = load_density_labels(location)
    if not labels:
        raise ValueError(
            "Chưa có frame nào có nhãn mật độ. Hãy nhập file DataSet - <ngày>.csv "
            "qua `python -m src.import_dataset --location " + location + "` trước."
        )
    boxes_df = pd.read_csv(boxes_csv_path(location))
    roi = load_roi(location)

    features, y, frames = [], [], []
    n_missing_image = 0
    for frame, label_id in labels.items():
        img_path = images_dir(location) / frame
        if not img_path.exists():
            n_missing_image += 1
            logger.warning("%s: thiếu ảnh gốc %s — bỏ qua frame này.", frame, img_path)
            continue
        frame_boxes = list(
            boxes_df.loc[boxes_df["frame"] == frame, ["x", "y", "w", "h"]].itertuples(
                index=False, name=None
            )
        )
        img = cv2.imread(str(img_path))
        if img is None:
            n_missing_image += 1
            logger.warning("%s: không đọc được ảnh %s (file lỗi) — bỏ qua frame này.", frame, img_path)
            continue
        mask = build_occupancy_mask(img.shape[:2], frame_boxes)
        feat = mask_features(mask, roi)
        logger.debug("%s: label_id=%s, occupancy_ratio=%.4f", frame, label_id, feat[-1])
        features.append(feat)
        y.append(int(label_id))
        frames.append(frame)

    if n_missing_image:
        logger.warning(
            "%d frame bị bỏ qua vì thiếu/lỗi ảnh gốc trong %s — dữ liệu train nhỏ hơn dự kiến.",
            n_missing_image, images_dir(location),
        )
    if not frames:
        raise ValueError("Không còn frame nào có ảnh hợp lệ để xây dataset mật độ.")

    logger.info("Xây xong dataset mật độ: %d frame", len(frames))
    return np.stack(features), np.array(y), frames
