import json
import logging

import cv2
import numpy as np
import pandas as pd
from skimage.feature import hog

from src.config import (
    HOG_PARAMS,
    NEG_MAX_IOU,
    NEG_PER_POS,
    NEG_SIZE_JITTER,
    PATCH_SIZE,
    RANDOM_STATE,
    boxes_csv_path,
    images_dir,
    label_status_path,
)
from src.geometry import iou
from src.roi import box_in_roi, load_roi

logger = logging.getLogger(__name__)


def load_labeled_boxes(location: str) -> pd.DataFrame:
    """Đọc data/vehicle_boxes/label_xe.csv, chỉ giữ box của các frame đã Xác nhận
    (data/images_status/images_check_done.json = True)."""
    csv_path = boxes_csv_path(location)
    if not csv_path.exists():
        raise FileNotFoundError(
            f"Chưa có {csv_path}. Vẽ box xe rồi bấm 'Xác nhận lưu label (CSV)' trong "
            f"image_browser.py trước."
        )
    df = pd.read_csv(csv_path)
    logger.info("Đọc %d dòng box từ %s", len(df), csv_path)

    status_p = label_status_path(location)
    if not status_p.exists():
        raise FileNotFoundError(
            f"Chưa có {status_p}. Cần bấm 'Xác nhận' ít nhất 1 ảnh trong image_browser.py trước."
        )
    with open(status_p, "r", encoding="utf-8") as f:
        status = json.load(f)
    confirmed = {name for name, done in status.items() if done}

    df = df[df["frame"].isin(confirmed)].reset_index(drop=True)
    if df.empty:
        raise ValueError("Không có frame nào đã Xác nhận. Hãy Xác nhận ít nhất 1 ảnh rồi thử lại.")
    logger.info("Còn %d dòng box sau khi lọc theo %d frame đã Xác nhận", len(df), len(confirmed))
    return df


def _to_gray(image_path) -> np.ndarray:
    img = cv2.imread(str(image_path))
    if img is None:
        raise FileNotFoundError(f"Không đọc được ảnh: {image_path}")
    return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)


def _crop_resize(gray: np.ndarray, box: tuple) -> np.ndarray:
    x, y, w, h = box
    patch = gray[y:y + h, x:x + w]
    return cv2.resize(patch, PATCH_SIZE, interpolation=cv2.INTER_AREA)


def _sample_negative_boxes(pos_boxes: list, img_w: int, img_h: int, n_needed: int, rng, roi=None) -> list:
    """Sinh tối đa n_needed box nền ngẫu nhiên trong 1 frame, không chồng lấn nhiều
    (IoU <= NEG_MAX_IOU) với bất kỳ box xe nào của frame đó. Nếu location đã vẽ ROI
    (xem src/roi.py), chỉ sinh box nền có tâm nằm trong ROI — tránh học nhầm nền là
    vỉa hè/biển hiệu/nhà cửa ngoài khu vực cần nhận diện."""
    negatives = []
    if not pos_boxes or n_needed <= 0:
        return negatives

    sizes = [(w, h) for _, _, w, h in pos_boxes]
    max_attempts = n_needed * 50
    attempts = 0
    while len(negatives) < n_needed and attempts < max_attempts:
        attempts += 1
        base_w, base_h = sizes[rng.integers(0, len(sizes))]
        scale = rng.uniform(*NEG_SIZE_JITTER)
        w = max(8, int(round(base_w * scale)))
        h = max(8, int(round(base_h * scale)))
        if w >= img_w or h >= img_h:
            continue
        x = int(rng.integers(0, img_w - w))
        y = int(rng.integers(0, img_h - h))
        candidate = (x, y, w, h)
        if not box_in_roi(candidate, roi):
            continue
        if all(iou(candidate, pb) <= NEG_MAX_IOU for pb in pos_boxes):
            negatives.append(candidate)
    return negatives


def compute_hog(patch_gray: np.ndarray) -> np.ndarray:
    return hog(patch_gray, feature_vector=True, **HOG_PARAMS)


def build_dataset(location: str):
    """Trả (X, y, meta): X là ma trận đặc trưng HOG thô (chưa scale/PCA), y là
    nhãn 0=nền/1=xe, meta là list[(frame, box, label)] để truy vết từng patch."""
    df = load_labeled_boxes(location)
    rng = np.random.default_rng(RANDOM_STATE)
    roi = load_roi(location)
    n_out_of_roi = 0

    features, labels, meta = [], [], []
    for frame_name, group in df.groupby("frame"):
        gray = _to_gray(images_dir(location) / frame_name)
        img_h, img_w = gray.shape
        pos_boxes = list(group[["x", "y", "w", "h"]].itertuples(index=False, name=None))

        for box in pos_boxes:
            if not box_in_roi(box, roi):
                n_out_of_roi += 1
            features.append(compute_hog(_crop_resize(gray, box)))
            labels.append(1)
            meta.append((frame_name, box, 1))

        n_neg = max(1, round(len(pos_boxes) * NEG_PER_POS))
        neg_boxes = _sample_negative_boxes(pos_boxes, img_w, img_h, n_neg, rng, roi)
        for box in neg_boxes:
            features.append(compute_hog(_crop_resize(gray, box)))
            labels.append(0)
            meta.append((frame_name, box, 0))
        logger.debug(
            "%s: %d box xe, %d box nền tự sinh (cần %d)",
            frame_name, len(pos_boxes), len(neg_boxes), n_neg,
        )

    if n_out_of_roi:
        logger.warning(
            "%d box xe đã gán nhãn có tâm nằm NGOÀI vùng ROI của '%s' — kiểm tra lại "
            "nhãn hoặc vùng ROI đã vẽ.",
            n_out_of_roi, location,
        )

    n_pos = int(np.sum(np.array(labels) == 1))
    n_neg = int(np.sum(np.array(labels) == 0))
    logger.info(
        "Xây xong dataset xe/nền: %d patch (%d xe, %d nền) từ %d frame",
        len(labels), n_pos, n_neg, df["frame"].nunique(),
    )
    return np.stack(features), np.array(labels), meta


def fit_scaler_pca(X: np.ndarray, n_components: int):
    """Fit StandardScaler rồi PCA trên ma trận đặc trưng HOG thô. Trả (scaler, pca, X_pca)."""
    from sklearn.decomposition import PCA
    from sklearn.preprocessing import StandardScaler

    n_samples, n_features = X.shape
    max_components = min(n_samples, n_features)
    effective_n = min(n_components, max_components)
    if effective_n < n_components:
        logger.warning(
            "Số mẫu/đặc trưng không đủ cho PCA(n_components=%d), giảm xuống %d.",
            n_components, effective_n,
        )

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    pca = PCA(n_components=effective_n, random_state=RANDOM_STATE)
    X_pca = pca.fit_transform(X_scaled)
    logger.info("Đã fit StandardScaler + PCA (%d chiều) trên %d mẫu", effective_n, n_samples)
    return scaler, pca, X_pca


def transform_scaler_pca(X: np.ndarray, scaler, pca) -> np.ndarray:
    return pca.transform(scaler.transform(X))
