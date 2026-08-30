"""[Stage 4] Quét sliding-window trên cả khung hình bằng model đã train
(HOG -> StandardScaler -> PCA -> SVM), dùng để TEST model trên ảnh chưa từng
dùng để train (vd test_images/DiaChi1/, gồm các frame chưa Xác nhận nhãn).

Mỗi frame test cũng được vẽ thành mask nhị phân (nền đen, box xe phát hiện được
tô trắng) và phân loại mật độ (nếu đã có model từ `src.train_density`) — xem
[Stage 5] trong src/density_features.py. Lưu 3 loại ảnh output:
- outputs/detect_test/<location>/       ảnh gốc + box xe + số xe phát hiện
- outputs/density_masks/<location>/     mask đen/trắng + nhãn mật độ
- outputs/detect_density/<location>/    ảnh gốc + box xe + nhãn mật độ (gộp)

Chạy:
    python -m src.detect --location DiaChi1
"""

import argparse
import csv
import logging
import multiprocessing
import os
import shutil
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import cv2
import joblib
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from skimage.feature import hog

from src.config import (
    DETECT_OUTPUT_DIR,
    HOG_PARAMS,
    LABEL_FONT_CANDIDATES,
    NMS_CENTER_DISTANCE_RATIO,
    NMS_IOM_THRESHOLD,
    NMS_IOU_THRESHOLD,
    PATCH_SIZE,
    SVM_SCORE_THRESHOLD,
    WINDOW_SIZES,
    WINDOW_STRIDE_RATIO,
    density_mask_output_dir,
    density_model_path,
    detect_density_output_dir,
    detect_output_dir,
    model_path,
    test_images_dir,
    test_images_processed_dir,
)
from src.density_features import build_occupancy_mask, classify_mask, occupancy_ratio
from src.geometry import non_max_suppression
from src.logger import setup_logger
from src.roi import box_in_roi, has_roi, load_roi

BOX_COLOR = (0, 0, 255)
ROI_COLOR = (0, 200, 0)  # xanh lá — viền vùng ROI (include)
ROI_EXCLUDE_COLOR = (0, 140, 255)  # cam — viền vùng loại trừ (vạch kẻ đường, mũi tên...)
LABEL_TEXT_COLOR = (255, 0, 0)  # xanh dương (BGR)
LABEL_BG_COLOR = (255, 255, 255)  # nền trắng
LABEL_FONT_SIZE = 16
LABEL_MARGIN = 5
NO_DENSITY_MODEL_LABEL = "chưa có model mật độ"

logger = logging.getLogger(__name__)


def _load_label_font() -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    """Load font Unicode từ project, hệ điều hành hoặc bundle của matplotlib."""
    for path in LABEL_FONT_CANDIDATES:
        if path.is_file():
            return ImageFont.truetype(str(path), LABEL_FONT_SIZE)

    # Matplotlib là dependency sẵn có của project và đóng gói kèm DejaVu Sans,
    # nên đây là fallback ổn định cho các runtime Colab tối giản không cài font
    # hệ thống tại /usr/share/fonts.
    try:
        import matplotlib

        path = matplotlib.get_data_path() / Path("fonts/ttf/DejaVuSans.ttf")
        if path.is_file():
            return ImageFont.truetype(str(path), LABEL_FONT_SIZE)
    except (ImportError, OSError):
        pass

    logger.warning("Không tìm thấy font Unicode; nhãn tiếng Việt có thể hiển thị sai.")
    return ImageFont.load_default()


def load_bundle(location: str) -> dict:
    path = model_path(location)
    if not path.exists():
        raise FileNotFoundError(f"Chưa có model {path}. Chạy `python -m src.train_svm --location {location}` trước.")
    logger.info("Đã load model xe/nền: %s", path)
    return joblib.load(path)


def load_density_bundle(location: str) -> dict | None:
    """Trả None nếu chưa train model mật độ (`python -m src.train_density`) — vẫn vẽ
    được mask, chỉ là không phân loại được."""
    path = density_model_path(location)
    if not path.exists():
        logger.info("Chưa có model mật độ tại %s", path)
        return None
    logger.info("Đã load model mật độ: %s", path)
    return joblib.load(path)


def _sliding_windows(img_w: int, img_h: int, roi=None, perspective_windows=None):
    """roi: {"include": [...], "exclude": [[...], ...]} (xem src/roi.py). Nếu có, chỉ
    sinh cửa sổ có tâm nằm trong vùng include và KHÔNG nằm trong vùng loại trừ nào —
    tránh quét/nhận nhầm vùng ngoài khu vực cần nhận diện (vỉa hè, biển hiệu, nhà cửa)
    lẫn vạch kẻ đường/mũi tên sơn trên mặt đường."""
    profiles = perspective_windows or []
    sizes = WINDOW_SIZES
    if profiles:
        sizes = list(dict.fromkeys(tuple(size) for profile in profiles for size in profile["sizes"]))
    for ww, wh in sizes:
        if ww >= img_w or wh >= img_h:
            continue
        stride = max(8, int(ww * WINDOW_STRIDE_RATIO))
        for y in range(0, img_h - wh, stride):
            for x in range(0, img_w - ww, stride):
                center_y_ratio = (y + wh / 2) / max(img_h, 1)
                valid_perspective = not profiles or any(
                    profile["y_min"] <= center_y_ratio < profile["y_max"]
                    and (ww, wh) in [tuple(size) for size in profile["sizes"]]
                    for profile in profiles
                )
                if valid_perspective and box_in_roi((x, y, ww, wh), roi):
                    yield x, y, ww, wh


def detect_image(
    image_path: str,
    bundle: dict,
    roi=None,
    score_threshold: float | None = None,
    nms_iou_threshold: float | None = None,
) -> list[tuple[tuple, float]]:
    """Trả list [(box, score), ...] sau NMS — box=(x,y,w,h) trên ảnh gốc."""
    img = cv2.imread(image_path)
    if img is None:
        raise FileNotFoundError(f"Không đọc được ảnh: {image_path}")
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    img_h, img_w = gray.shape

    boxes = list(
        _sliding_windows(img_w, img_h, roi, bundle.get("perspective_windows"))
    )
    logger.debug("%s: sinh %d cửa sổ sliding-window (đã lọc theo ROI)", image_path, len(boxes))
    if not boxes:
        logger.debug("%s: không có cửa sổ nào trong ROI, bỏ qua", image_path)
        return []

    feats = []
    for x, y, w, h in boxes:
        patch = gray[y:y + h, x:x + w]
        patch = cv2.resize(patch, PATCH_SIZE, interpolation=cv2.INTER_AREA)
        feats.append(hog(patch, feature_vector=True, **HOG_PARAMS))

    X = np.stack(feats)
    X_pca = bundle["pca"].transform(bundle["scaler"].transform(X))
    scores = bundle["svm"].decision_function(X_pca)

    score_threshold = (
        bundle.get("score_threshold", SVM_SCORE_THRESHOLD)
        if score_threshold is None else score_threshold
    )
    nms_iou_threshold = (
        bundle.get("nms_iou_threshold", NMS_IOU_THRESHOLD)
        if nms_iou_threshold is None else nms_iou_threshold
    )
    candidates = [
        (box, float(score))
        for box, score in zip(boxes, scores)
        if score > score_threshold
    ]
    detections = non_max_suppression(
        candidates,
        nms_iou_threshold,
        bundle.get("nms_iom_threshold", NMS_IOM_THRESHOLD),
        bundle.get("nms_center_distance_ratio", NMS_CENTER_DISTANCE_RATIO),
    )
    logger.debug(
        "%s: %d cửa sổ qua ngưỡng SVM (%.2f), còn %d sau NMS",
        image_path, len(candidates), score_threshold, len(detections),
    )
    return detections


def _draw_boxes(img, detections: list[tuple[tuple, float]], roi=None):
    out = img.copy()
    roi = roi or {}
    if roi.get("include"):
        cv2.polylines(out, [np.array(roi["include"], dtype=np.int32)], True, ROI_COLOR, 2)
    for poly in roi.get("exclude") or []:
        cv2.polylines(out, [np.array(poly, dtype=np.int32)], True, ROI_EXCLUDE_COLOR, 2)
    for (x, y, w, h), score in detections:
        cv2.rectangle(out, (x, y), (x + w, y + h), BOX_COLOR, 1)
    return out


def _draw_label_lines(img, lines: list[str]):
    """Vẽ từng dòng chữ (nền trắng, chữ xanh dương) neo góc trên PHẢI ảnh, tránh đè
    lên timestamp gốc của camera (thường nằm góc trên trái). Pillow được dùng thay
    cho cv2.putText vì font Hershey của OpenCV không hỗ trợ dấu tiếng Việt."""
    _, img_w = img.shape[:2]
    pil_image = Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    draw = ImageDraw.Draw(pil_image)
    font = _load_label_font()
    text_color = tuple(reversed(LABEL_TEXT_COLOR))
    bg_color = tuple(reversed(LABEL_BG_COLOR))
    y = LABEL_MARGIN
    for text in lines:
        left, top, right, bottom = draw.textbbox((0, 0), text, font=font)
        tw, th = right - left, bottom - top
        x = img_w - LABEL_MARGIN - tw
        draw.rectangle((x - 2, y, x + tw + 2, y + th + 2), fill=bg_color)
        draw.text((x - left, y - top), text, font=font, fill=text_color)
        y += th + 6
    img[:] = cv2.cvtColor(np.asarray(pil_image), cv2.COLOR_RGB2BGR)
    return img


def draw_detections(img, detections: list[tuple[tuple, float]], roi=None):
    out = _draw_boxes(img, detections, roi)
    return _draw_label_lines(out, [f"xe phat hien: {len(detections)}"])


def draw_detections_with_density(img, detections: list[tuple[tuple, float]], density_label: str, roi=None):
    """Giống draw_detections nhưng thêm dòng chữ mật độ — ảnh gốc + box xe + nhãn
    mật độ trên cùng 1 ảnh (khác với draw_density_mask vẽ trên mask đen/trắng)."""
    out = _draw_boxes(img, detections, roi)
    return _draw_label_lines(out, [f"Mật độ: {density_label}"])


def draw_density_mask(mask: np.ndarray, density_label: str):
    out = cv2.cvtColor(mask, cv2.COLOR_GRAY2BGR)
    return _draw_label_lines(out, [density_label])


# ---- Biến toàn cục riêng của mỗi worker process (multiprocessing --workers).
# Được set 1 LẦN/process trong _init_worker (load model 1 lần, không phải mỗi
# frame) rồi tái sử dụng cho mọi frame process đó xử lý. ----
_worker_bundle: dict | None = None
_worker_density_bundle: dict | None = None
_worker_roi: dict | None = None
_worker_out_dir: Path | None = None
_worker_mask_dir: Path | None = None
_worker_density_photo_dir: Path | None = None
_worker_processed_dir: Path | None = None


def _init_worker(location: str, processed_dir: Path | None) -> None:
    global _worker_bundle, _worker_density_bundle, _worker_roi
    global _worker_out_dir, _worker_mask_dir, _worker_density_photo_dir, _worker_processed_dir
    _worker_bundle = load_bundle(location)
    _worker_density_bundle = load_density_bundle(location)
    _worker_roi = load_roi(location)
    _worker_out_dir = detect_output_dir(location)
    _worker_mask_dir = density_mask_output_dir(location)
    _worker_density_photo_dir = detect_density_output_dir(location)
    _worker_processed_dir = processed_dir


def _detect_one_frame(frame_path_str: str) -> tuple[str, int, str, float]:
    """Chạy trong worker process: xử lý 1 frame độc lập (không chia sẻ state với
    frame khác) nên chạy song song an toàn — dùng các biến _worker_* đã load sẵn
    trong _init_worker thay vì load lại model mỗi frame."""
    frame_path = Path(frame_path_str)
    img = cv2.imread(str(frame_path))
    detections = detect_image(str(frame_path), _worker_bundle, _worker_roi)
    annotated = draw_detections(img, detections, _worker_roi)
    cv2.imwrite(str(_worker_out_dir / frame_path.name), annotated)

    mask = build_occupancy_mask(img.shape[:2], [box for box, _ in detections])
    ratio = occupancy_ratio(mask, _worker_roi)
    if _worker_density_bundle is not None:
        _, density_label = classify_mask(mask, _worker_density_bundle, _worker_roi)
    else:
        density_label = NO_DENSITY_MODEL_LABEL
    # PNG (không mất dữ liệu) để mask giữ đúng 2 màu đen/trắng, JPEG sẽ làm
    # nhoè viền do nén có mất mát.
    cv2.imwrite(str(_worker_mask_dir / f"{frame_path.stem}.png"), draw_density_mask(mask, density_label))
    cv2.imwrite(
        str(_worker_density_photo_dir / frame_path.name),
        draw_detections_with_density(img, detections, density_label, _worker_roi),
    )
    if _worker_processed_dir is not None:
        shutil.move(str(frame_path), str(_worker_processed_dir / frame_path.name))
    return frame_path.name, len(detections), density_label, ratio


def run(location: str, workers: int = 1, move_processed: bool = False):
    setup_logger("detect", location)
    logger.info("Bắt đầu detect cho location '%s'", location)

    bundle = load_bundle(location)
    density_bundle = load_density_bundle(location)
    if density_bundle is None:
        logger.warning(
            "Chưa có model mật độ — chỉ vẽ mask, không phân loại. "
            "Chạy `python -m src.train_density --location %s` để có phân loại.", location,
        )

    roi = load_roi(location)
    if not has_roi(roi):
        logger.warning(
            "Chưa vẽ ROI cho '%s' — quét toàn bộ khung hình, dễ nhiễu bởi vùng "
            "không liên quan. Vẽ ROI trong image_browser.py để giới hạn vùng quét.",
            location,
        )

    test_dir = test_images_dir(location)
    frames = sorted(test_dir.glob("*.jpg"))
    if not frames:
        raise FileNotFoundError(f"Không có ảnh .jpg trong {test_dir}")
    logger.info("Tìm thấy %d ảnh test trong %s", len(frames), test_dir)

    out_dir = detect_output_dir(location)
    out_dir.mkdir(parents=True, exist_ok=True)
    mask_dir = density_mask_output_dir(location)
    mask_dir.mkdir(parents=True, exist_ok=True)
    density_photo_dir = detect_density_output_dir(location)
    density_photo_dir.mkdir(parents=True, exist_ok=True)

    processed_dir = None
    if move_processed:
        processed_dir = test_images_processed_dir(location)
        processed_dir.mkdir(parents=True, exist_ok=True)
        logger.info(
            "Ảnh input sẽ được CHUYỂN sang %s sau khi detect xong (chạy lại sẽ không quét trùng)",
            processed_dir,
        )

    summary_path = DETECT_OUTPUT_DIR / f"{location}_summary.csv"

    # workers <= 1: giữ nguyên vòng lặp tuần tự cũ (dễ debug, log chi tiết từng bước).
    # workers > 1 (hoặc <= 0 = dùng hết os.cpu_count()): mỗi frame độc lập với frame
    # khác nên xử lý song song bằng process pool là an toàn — bottleneck của detect.py
    # là trích đặc trưng HOG cho từng cửa sổ trượt (vòng lặp Python thuần trên CPU),
    # không phải phần PCA/SVM nên GPU (--gpu/cuML) gần như không giúp được bước này;
    # chạy nhiều process mới thực sự tận dụng được nhiều CPU core của máy Colab.
    if workers <= 1:
        with open(summary_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(["frame", "n_detected", "density_label", "occupancy_ratio"])

            for i, frame_path in enumerate(frames):
                img = cv2.imread(str(frame_path))
                detections = detect_image(str(frame_path), bundle, roi)
                annotated = draw_detections(img, detections, roi)
                cv2.imwrite(str(out_dir / frame_path.name), annotated)

                mask = build_occupancy_mask(img.shape[:2], [box for box, _ in detections])
                ratio = occupancy_ratio(mask, roi)
                if density_bundle is not None:
                    _, density_label = classify_mask(mask, density_bundle, roi)
                else:
                    density_label = NO_DENSITY_MODEL_LABEL
                cv2.imwrite(str(mask_dir / f"{frame_path.stem}.png"), draw_density_mask(mask, density_label))
                cv2.imwrite(
                    str(density_photo_dir / frame_path.name),
                    draw_detections_with_density(img, detections, density_label, roi),
                )

                if processed_dir is not None:
                    shutil.move(str(frame_path), str(processed_dir / frame_path.name))

                writer.writerow([frame_path.name, len(detections), density_label, f"{ratio:.4f}"])
                logger.info(
                    "[%d/%d] %s: %d xe, mật độ: %s, chỉ số mật độ (occupancy): %.4f",
                    i + 1, len(frames), frame_path.name, len(detections), density_label, ratio,
                )
    else:
        workers = os.cpu_count() or 1 if workers <= 0 else workers
        logger.info("Chạy song song %d process (mỗi process xử lý riêng từng frame)", workers)
        results: list[tuple[str, int, str, float] | None] = [None] * len(frames)
        # spawn (không phải fork mặc định trên Linux/Colab) để tránh worker kế
        # thừa CUDA context của process cha khi script chạy dưới --gpu/cuml.accel —
        # CUDA không an toàn khi fork().
        mp_context = multiprocessing.get_context("spawn")
        with ProcessPoolExecutor(
            max_workers=workers, mp_context=mp_context,
            initializer=_init_worker, initargs=(location, processed_dir),
        ) as executor:
            future_to_index = {
                executor.submit(_detect_one_frame, str(frame_path)): i
                for i, frame_path in enumerate(frames)
            }
            done = 0
            for future in as_completed(future_to_index):
                i = future_to_index[future]
                results[i] = future.result()
                done += 1
                name, n_detected, density_label, ratio = results[i]
                logger.info(
                    "[%d/%d] %s: %d xe, mật độ: %s, chỉ số mật độ (occupancy): %.4f",
                    done, len(frames), name, n_detected, density_label, ratio,
                )

        with open(summary_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(["frame", "n_detected", "density_label", "occupancy_ratio"])
            for name, n_detected, density_label, ratio in results:
                writer.writerow([name, n_detected, density_label, f"{ratio:.4f}"])

    logger.info("Đã lưu ảnh minh hoạ vào %s", out_dir)
    logger.info("Đã lưu ảnh mask mật độ vào %s", mask_dir)
    logger.info("Đã lưu ảnh box xe + nhãn mật độ vào %s", density_photo_dir)
    logger.info("Đã lưu bảng tổng hợp: %s", summary_path)


def main():
    parser = argparse.ArgumentParser(description="Quét sliding-window để test model trên ảnh chưa train.")
    parser.add_argument("--location", default="DiaChi1")
    parser.add_argument(
        "--workers",
        type=int,
        default=1,
        help=(
            "Số process chạy song song, mỗi process xử lý riêng từng frame "
            "(mặc định 1 = chạy tuần tự như cũ). <= 0 = dùng toàn bộ os.cpu_count()."
        ),
    )
    parser.add_argument(
        "--move-processed",
        action="store_true",
        help=(
            "Sau khi detect xong 1 ảnh, CHUYỂN ảnh gốc từ test_images/<location>/ sang "
            "test_images/<location>_processed/ để chạy lại lệnh này không quét trùng ảnh "
            "đã xử lý. Mặc định tắt (giữ nguyên ảnh gốc)."
        ),
    )
    args = parser.parse_args()
    run(args.location, args.workers, args.move_processed)


if __name__ == "__main__":
    main()
