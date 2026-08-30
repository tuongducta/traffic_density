import hashlib
import json
import logging
import multiprocessing
import os
from concurrent.futures import ProcessPoolExecutor

import cv2
import numpy as np
import pandas as pd
from skimage.feature import hog

from src.config import (
    BACKGROUND_NEGATIVES_PER_FRAME,
    HOG_PARAMS,
    MIN_ANNOTATION_SIZE,
    NEG_MAX_IOU,
    NEG_PER_POS,
    NEG_SIZE_JITTER,
    PATCH_SIZE,
    POS_AUGMENTATION_RATE,
    POS_AUGMENTATIONS_PER_PATCH,
    RANDOM_STATE,
    background_frames_csv_path,
    boxes_csv_path,
    hard_negative_csv_path,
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
    invalid = (df["w"] < MIN_ANNOTATION_SIZE) | (df["h"] < MIN_ANNOTATION_SIZE)
    if invalid.any():
        logger.warning(
            "Bỏ %d box nhỏ hơn %dx%d vì HOG không đủ thông tin ổn định.",
            int(invalid.sum()), MIN_ANNOTATION_SIZE, MIN_ANNOTATION_SIZE,
        )
        df = df[~invalid].reset_index(drop=True)
    if df.empty:
        raise ValueError("Không có frame nào đã Xác nhận. Hãy Xác nhận ít nhất 1 ảnh rồi thử lại.")
    logger.info("Còn %d dòng box sau khi lọc theo %d frame đã Xác nhận", len(df), len(confirmed))
    return df


def load_hard_negative_boxes(location: str) -> dict:
    """Đọc data/vehicle_boxes/nen_cung.csv ({frame: [box, ...]}) — patch nền
    CHỦ ĐỘNG khoanh tay qua image_browser.py (nút "Vẽ patch nền"), vd vệt phản
    chiếu ánh đèn/quầng sáng hay bị nhận nhầm thành xe. Trả {} nếu chưa có file
    (tính năng tuỳ chọn, không bắt buộc phải có)."""
    path = hard_negative_csv_path(location)
    if not path.exists():
        return {}
    hn_df = pd.read_csv(path)
    result: dict = {}
    for frame, group in hn_df.groupby("frame"):
        result[frame] = list(group[["x", "y", "w", "h"]].itertuples(index=False, name=None))
    return result


def load_background_frames(location: str) -> list[str]:
    """Frame đã xác nhận không có phương tiện; không tự coi frame chưa label là nền."""
    path = background_frames_csv_path(location)
    if not path.exists():
        return []
    data = pd.read_csv(path)
    if "frame" not in data.columns:
        raise ValueError(f"{path} phải có cột frame")
    return sorted(set(data["frame"].dropna().astype(str)))


def _to_gray(image_path) -> np.ndarray:
    img = cv2.imread(str(image_path))
    if img is None:
        raise FileNotFoundError(f"Không đọc được ảnh: {image_path}")
    return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)


def _crop_resize(gray: np.ndarray, box: tuple) -> np.ndarray | None:
    """Cắt patch theo box, CLIP về trong biên ảnh trước khi cắt — phòng box có toạ
    độ âm/vượt biên (vd xe bị cắt ở rìa khung hình, lấy từ DataSet CSV không qua
    kiểm tra biên). Trả None nếu box không còn phần nào nằm trong ảnh sau khi clip
    (khi đó dùng slice Python thô như trước sẽ ra mảng rỗng và cv2.resize crash)."""
    img_h, img_w = gray.shape
    x, y, w, h = box
    x0, y0 = max(0, x), max(0, y)
    x1, y1 = min(img_w, x + w), min(img_h, y + h)
    if x1 <= x0 or y1 <= y0:
        return None
    patch = gray[y0:y1, x0:x1]
    return cv2.resize(patch, PATCH_SIZE, interpolation=cv2.INTER_AREA)


def _sample_negative_boxes(
    pos_boxes: list,
    img_w: int,
    img_h: int,
    n_needed: int,
    rng,
    roi=None,
    size_pool: list | None = None,
) -> list:
    """Sinh tối đa n_needed box nền ngẫu nhiên trong 1 frame, không chồng lấn nhiều
    (IoU <= NEG_MAX_IOU) với bất kỳ box xe nào của frame đó. Nếu location đã vẽ ROI
    (xem src/roi.py), chỉ sinh box nền có tâm nằm trong ROI — tránh học nhầm nền là
    vỉa hè/biển hiệu/nhà cửa ngoài khu vực cần nhận diện."""
    negatives = []
    if (not pos_boxes and not size_pool) or n_needed <= 0:
        return negatives

    sizes = size_pool or [(w, h) for _, _, w, h in pos_boxes]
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


def augment_positive_patch(patch: np.ndarray, rng) -> np.ndarray:
    """Augment nhẹ, deterministic theo RNG; chỉ gọi cho positive patch train.

    Brightness/gamma giúp phủ ngày-đêm, blur/noise mô phỏng camera nén và chuyển động.
    """
    image = patch.astype(np.float32) / 255.0
    gamma = float(rng.uniform(0.65, 1.45))
    contrast = float(rng.uniform(0.8, 1.2))
    brightness = float(rng.uniform(-0.12, 0.12))
    image = np.clip((image ** gamma) * contrast + brightness, 0.0, 1.0)
    if rng.random() < 0.5:
        image = cv2.GaussianBlur(image, (3, 3), 0)
    if rng.random() < 0.5:
        image = np.clip(image + rng.normal(0, 0.02, image.shape), 0.0, 1.0)
    return np.asarray(image * 255.0, dtype=np.uint8)


def _frame_seed_sequence(frame_name: str) -> np.random.SeedSequence:
    """Seed xác định (không phụ thuộc thứ tự chạy) cho RNG của 1 frame khi dựng
    dataset song song — dùng md5(frame_name) thay vì hash() built-in vì hash()
    của Python bị random hoá ngẫu nhiên giữa các lần chạy process (PYTHONHASHSEED)."""
    digest = hashlib.md5(frame_name.encode("utf-8")).digest()
    entropy = int.from_bytes(digest[:8], "big")
    return np.random.SeedSequence([RANDOM_STATE, entropy & 0xFFFFFFFF, (entropy >> 32) & 0xFFFFFFFF])


def _build_labeled_frame(
    location: str, frame_name: str, pos_boxes: list, hard_neg_boxes: list, do_augment: bool
) -> dict:
    """Sinh toàn bộ patch (xe + nền tự sinh + nền khoanh tay) của MỘT frame đã gán
    nhãn box xe — chạy trong worker process khi build_dataset(workers != 1). Mỗi
    frame độc lập hoàn toàn với frame khác (đọc ảnh riêng, RNG seed riêng) nên an
    toàn khi chạy song song."""
    result = {
        "features": [], "labels": [], "meta": [],
        "missing_image": False, "out_of_roi": 0, "n_hard_neg": 0, "dropped_patches": 0,
    }
    img_path = images_dir(location) / frame_name
    if not img_path.exists():
        result["missing_image"] = True
        return result

    rng = np.random.default_rng(_frame_seed_sequence(frame_name))
    roi = load_roi(location)
    gray = _to_gray(img_path)
    img_h, img_w = gray.shape

    for box in pos_boxes:
        if not box_in_roi(box, roi):
            result["out_of_roi"] += 1
        patch = _crop_resize(gray, box)
        if patch is None:
            result["dropped_patches"] += 1
            continue
        result["features"].append(compute_hog(patch))
        result["labels"].append(1)
        result["meta"].append((frame_name, box, 1))
        if do_augment and rng.random() < POS_AUGMENTATION_RATE:
            for _ in range(POS_AUGMENTATIONS_PER_PATCH):
                augmented = augment_positive_patch(patch, rng)
                result["features"].append(compute_hog(augmented))
                result["labels"].append(1)
                result["meta"].append((frame_name, box, 1))

    n_neg = max(1, round(len(pos_boxes) * NEG_PER_POS))
    neg_boxes = _sample_negative_boxes(pos_boxes, img_w, img_h, n_neg, rng, roi)
    for box in neg_boxes:
        patch = _crop_resize(gray, box)
        if patch is None:
            continue
        result["features"].append(compute_hog(patch))
        result["labels"].append(0)
        result["meta"].append((frame_name, box, 0))

    for box in hard_neg_boxes:
        patch = _crop_resize(gray, box)
        if patch is None:
            result["dropped_patches"] += 1
            continue
        result["features"].append(compute_hog(patch))
        result["labels"].append(0)
        result["meta"].append((frame_name, box, 0))
        result["n_hard_neg"] += 1

    return result


def _build_hard_neg_only_frame(location: str, frame_name: str, hard_neg_boxes: list) -> dict:
    """Frame chỉ có patch nền khoanh tay, chưa có box xe nào."""
    result = {
        "features": [], "labels": [], "meta": [],
        "missing_image": False, "out_of_roi": 0, "n_hard_neg": 0, "dropped_patches": 0,
    }
    img_path = images_dir(location) / frame_name
    if not img_path.exists():
        result["missing_image"] = True
        return result

    gray = _to_gray(img_path)
    for box in hard_neg_boxes:
        patch = _crop_resize(gray, box)
        if patch is None:
            result["dropped_patches"] += 1
            continue
        result["features"].append(compute_hog(patch))
        result["labels"].append(0)
        result["meta"].append((frame_name, box, 0))
        result["n_hard_neg"] += 1
    return result


def _build_background_frame(location: str, frame_name: str, size_pool: list) -> dict:
    """Frame đã xác nhận không có phương tiện (data/vehicle_boxes/background_frames.csv)."""
    result = {
        "features": [], "labels": [], "meta": [],
        "missing_image": False, "out_of_roi": 0, "n_hard_neg": 0, "dropped_patches": 0,
    }
    img_path = images_dir(location) / frame_name
    if not img_path.exists():
        result["missing_image"] = True
        return result

    rng = np.random.default_rng(_frame_seed_sequence(frame_name))
    roi = load_roi(location)
    gray = _to_gray(img_path)
    img_h, img_w = gray.shape
    boxes = _sample_negative_boxes([], img_w, img_h, BACKGROUND_NEGATIVES_PER_FRAME, rng, roi, size_pool)
    for box in boxes:
        result["features"].append(compute_hog(_crop_resize(gray, box)))
        result["labels"].append(0)
        result["meta"].append((frame_name, box, 0))
    return result


def _run_frame_task(task: tuple) -> dict:
    """Điểm vào duy nhất cho ProcessPoolExecutor — nhận 1 tuple picklable, gọi
    đúng hàm dựng patch theo loại frame (kind ở phần tử đầu)."""
    kind = task[0]
    if kind == "labeled":
        _, location, frame_name, pos_boxes, hard_neg_boxes, do_augment = task
        return _build_labeled_frame(location, frame_name, pos_boxes, hard_neg_boxes, do_augment)
    if kind == "hard_neg_only":
        _, location, frame_name, hard_neg_boxes = task
        return _build_hard_neg_only_frame(location, frame_name, hard_neg_boxes)
    _, location, frame_name, size_pool = task
    return _build_background_frame(location, frame_name, size_pool)


def _build_dataset_parallel(
    location: str,
    df: pd.DataFrame,
    hard_neg: dict,
    background_frames: list,
    augment_frames: set[str] | None,
    workers: int,
) -> tuple:
    workers = (os.cpu_count() or 1) if workers <= 0 else workers
    processed_frames = set()
    tasks = []
    for frame_name, group in df.groupby("frame"):
        processed_frames.add(frame_name)
        pos_boxes = list(group[["x", "y", "w", "h"]].itertuples(index=False, name=None))
        do_augment = bool(augment_frames and frame_name in augment_frames)
        tasks.append(("labeled", location, frame_name, pos_boxes, hard_neg.get(frame_name, []), do_augment))

    for frame_name in set(hard_neg) - processed_frames:
        tasks.append(("hard_neg_only", location, frame_name, hard_neg[frame_name]))

    n_background_overlap = 0
    size_pool = list(df[["w", "h"]].itertuples(index=False, name=None))
    for frame_name in background_frames:
        if frame_name in processed_frames:
            n_background_overlap += 1
            continue
        tasks.append(("background", location, frame_name, size_pool))
    if n_background_overlap:
        logger.warning(
            "%d frame vừa có box xe vừa nằm trong background_frames.csv — bỏ nhãn nền.",
            n_background_overlap,
        )

    logger.info("Dựng dataset song song với %d worker process trên %d frame...", workers, len(tasks))
    features, labels, meta = [], [], []
    n_missing_image = n_out_of_roi = n_hard_neg = n_dropped_patches = 0
    # spawn (không phải fork mặc định trên Linux/Colab) để tránh worker kế thừa
    # CUDA context của process cha khi script chạy dưới --gpu/cuml.accel — CUDA
    # không an toàn khi fork().
    mp_context = multiprocessing.get_context("spawn")
    with ProcessPoolExecutor(max_workers=workers, mp_context=mp_context) as executor:
        for result in executor.map(_run_frame_task, tasks):
            if result["missing_image"]:
                n_missing_image += 1
                continue
            features.extend(result["features"])
            labels.extend(result["labels"])
            meta.extend(result["meta"])
            n_out_of_roi += result["out_of_roi"]
            n_hard_neg += result["n_hard_neg"]
            n_dropped_patches += result["dropped_patches"]

    if n_dropped_patches:
        logger.warning(
            "%d patch (xe/nền khoanh tay) nằm hoàn toàn ngoài ảnh đã bị bỏ qua — "
            "chạy lại với workers=1 để xem log chi tiết từng box.",
            n_dropped_patches,
        )
    return features, labels, meta, n_missing_image, n_out_of_roi, n_hard_neg


def build_dataset(location: str, augment_frames: set[str] | None = None, workers: int = 1):
    """Trả (X, y, meta): X là ma trận đặc trưng HOG thô (chưa scale/PCA), y là
    nhãn 0=nền/1=xe, meta là list[(frame, box, label)] để truy vết từng patch.

    workers=1 (mặc định): vòng lặp tuần tự như cũ, bit-for-bit giống các phiên
    bản trước (dễ debug, log chi tiết từng box bị bỏ qua). workers>1 (hoặc <=0
    = dùng hết os.cpu_count()): mỗi frame độc lập với frame khác (đọc ảnh + trích
    HOG riêng) nên dựng song song bằng process pool — đây là bước CHẬM NHẤT khi
    train (HOG là vòng lặp Python/CPU thuần, GPU/--gpu không giúp được), phù hợp
    tận dụng nhiều CPU core của máy Colab. RNG khi workers>1 seed theo hash tên
    frame (không theo thứ tự), nên KHÔNG sinh đúng cùng box nền/augmentation với
    nhánh tuần tự — hai nhánh cho kết quả tương đương về thống kê, không giống
    tuyệt đối từng mẫu."""
    df = load_labeled_boxes(location)
    roi = load_roi(location)
    hard_neg = load_hard_negative_boxes(location)
    background_frames = load_background_frames(location)

    if workers != 1:
        features, labels, meta, n_missing_image, n_out_of_roi, n_hard_neg = _build_dataset_parallel(
            location, df, hard_neg, background_frames, augment_frames, workers
        )
        return _finish_build_dataset(
            location, df, features, labels, meta, n_missing_image, n_out_of_roi, n_hard_neg
        )

    rng = np.random.default_rng(RANDOM_STATE)
    n_out_of_roi = 0
    n_hard_neg = 0

    def _add_hard_neg(frame_name: str, gray: np.ndarray):
        nonlocal n_hard_neg
        for box in hard_neg.get(frame_name, []):
            patch = _crop_resize(gray, box)
            if patch is None:
                logger.warning(
                    "%s: patch nền khoanh tay %s nằm hoàn toàn ngoài ảnh — bỏ qua.",
                    frame_name, box,
                )
                continue
            features.append(compute_hog(patch))
            labels.append(0)
            meta.append((frame_name, box, 0))
            n_hard_neg += 1

    features, labels, meta = [], [], []
    processed_frames = set()
    n_missing_image = 0
    for frame_name, group in df.groupby("frame"):
        processed_frames.add(frame_name)
        img_path = images_dir(location) / frame_name
        if not img_path.exists():
            n_missing_image += 1
            logger.warning("%s: thiếu ảnh gốc %s — bỏ qua frame này.", frame_name, img_path)
            continue
        gray = _to_gray(img_path)
        img_h, img_w = gray.shape
        pos_boxes = list(group[["x", "y", "w", "h"]].itertuples(index=False, name=None))

        for box in pos_boxes:
            if not box_in_roi(box, roi):
                n_out_of_roi += 1
            patch = _crop_resize(gray, box)
            if patch is None:
                logger.warning(
                    "%s: box xe %s nằm hoàn toàn ngoài ảnh (kiểm tra lại nhãn) — bỏ qua patch này.",
                    frame_name, box,
                )
                continue
            features.append(compute_hog(patch))
            labels.append(1)
            meta.append((frame_name, box, 1))
            if (
                augment_frames
                and frame_name in augment_frames
                and rng.random() < POS_AUGMENTATION_RATE
            ):
                for _ in range(POS_AUGMENTATIONS_PER_PATCH):
                    augmented = augment_positive_patch(patch, rng)
                    features.append(compute_hog(augmented))
                    labels.append(1)
                    meta.append((frame_name, box, 1))

        n_neg = max(1, round(len(pos_boxes) * NEG_PER_POS))
        neg_boxes = _sample_negative_boxes(pos_boxes, img_w, img_h, n_neg, rng, roi)
        for box in neg_boxes:
            patch = _crop_resize(gray, box)
            if patch is None:
                continue
            features.append(compute_hog(patch))
            labels.append(0)
            meta.append((frame_name, box, 0))

        _add_hard_neg(frame_name, gray)
        logger.debug(
            "%s: %d box xe, %d box nền tự sinh (cần %d)",
            frame_name, len(pos_boxes), len(neg_boxes), n_neg,
        )

    # Frame chỉ có patch nền khoanh tay, chưa có box xe nào (không thuộc df ở trên)
    # — vẫn phải đưa vào, không thì dữ liệu đã khoanh sẽ bị bỏ sót âm thầm.
    for frame_name in set(hard_neg) - processed_frames:
        img_path = images_dir(location) / frame_name
        if not img_path.exists():
            n_missing_image += 1
            logger.warning("%s: thiếu ảnh gốc %s — bỏ qua frame này.", frame_name, img_path)
            continue
        gray = _to_gray(img_path)
        _add_hard_neg(frame_name, gray)

    # Chỉ dùng frame được liệt kê tường minh là không có xe. Không lấy frame chưa
    # gán nhãn làm nền vì có thể biến phương tiện thật thành negative sai.
    size_pool = list(df[["w", "h"]].itertuples(index=False, name=None))
    for frame_name in background_frames:
        if frame_name in processed_frames:
            logger.warning("%s vừa có box xe vừa nằm trong background_frames.csv — bỏ nhãn nền.", frame_name)
            continue
        img_path = images_dir(location) / frame_name
        if not img_path.exists():
            n_missing_image += 1
            logger.warning("%s: thiếu ảnh nền %s — bỏ qua.", frame_name, img_path)
            continue
        gray = _to_gray(img_path)
        img_h, img_w = gray.shape
        boxes = _sample_negative_boxes(
            [], img_w, img_h, BACKGROUND_NEGATIVES_PER_FRAME, rng, roi, size_pool
        )
        for box in boxes:
            features.append(compute_hog(_crop_resize(gray, box)))
            labels.append(0)
            meta.append((frame_name, box, 0))

    return _finish_build_dataset(location, df, features, labels, meta, n_missing_image, n_out_of_roi, n_hard_neg)


def _finish_build_dataset(
    location: str, df: pd.DataFrame, features: list, labels: list, meta: list,
    n_missing_image: int, n_out_of_roi: int, n_hard_neg: int,
) -> tuple:
    if n_missing_image:
        logger.warning(
            "%d frame bị bỏ qua vì thiếu ảnh gốc trong %s — dữ liệu train nhỏ hơn dự kiến.",
            n_missing_image, images_dir(location),
        )

    if n_out_of_roi:
        logger.warning(
            "%d box xe đã gán nhãn có tâm nằm NGOÀI vùng ROI của '%s' — kiểm tra lại "
            "nhãn hoặc vùng ROI đã vẽ.",
            n_out_of_roi, location,
        )
    if n_hard_neg:
        logger.info("Đã thêm %d patch nền khoanh tay (chủ động, không random)", n_hard_neg)

    n_pos = int(np.sum(np.array(labels) == 1))
    n_neg = int(np.sum(np.array(labels) == 0))
    logger.info(
        "Xây xong dataset xe/nền: %d patch (%d xe gồm augmentation, %d nền) từ %d frame",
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
    background_frames_csv_path,
