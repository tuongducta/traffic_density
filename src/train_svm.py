import argparse
import json
import logging

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import GridSearchCV, GroupKFold, GroupShuffleSplit
from sklearn.svm import SVC

from src.config import (
    HOG_PARAMS,
    GROUP_HOLDOUT_SIZE,
    NMS_CENTER_DISTANCE_RATIO,
    NMS_IOM_THRESHOLD,
    NMS_IOU_THRESHOLD,
    NEG_PER_POS,
    PATCH_SIZE,
    POS_AUGMENTATION_RATE,
    PCA_N_COMPONENTS,
    RANDOM_STATE,
    SVM_GRID_SEARCH_CV,
    SVM_GRID_SEARCH_SUBSAMPLE,
    SVM_SCORE_THRESHOLD,
    confusion_matrix_path,
    model_path,
    training_report_path,
)
from src.features import (
    build_dataset,
    fit_scaler_pca,
    load_hard_negative_boxes,
    load_labeled_boxes,
    transform_scaler_pca,
)
from src.logger import setup_logger

logger = logging.getLogger(__name__)


def split_frames(frame_names: list[str]) -> tuple[set[str], set[str]]:
    """Chia theo frame để mọi patch/augmentation của một frame ở cùng một tập."""
    unique = sorted(set(frame_names))
    splitter = GroupShuffleSplit(
        n_splits=1, test_size=GROUP_HOLDOUT_SIZE, random_state=RANDOM_STATE
    )
    indexes = list(range(len(unique)))
    train_idx, test_idx = next(splitter.split(indexes, groups=unique))
    return {unique[i] for i in train_idx}, {unique[i] for i in test_idx}


def derive_perspective_windows(boxes_df) -> list[dict]:
    """Tạo ba profile kích thước theo vị trí dọc của tâm box trên camera cố định."""
    centers = boxes_df["y"] + boxes_df["h"] / 2
    max_center = max(float(centers.max()), 1.0)
    bands = [(0.0, 0.45), (0.45, 0.72), (0.72, 1.01)]
    profiles = []
    for y_min, y_max in bands:
        group = boxes_df[(centers / max_center >= y_min) & (centers / max_center < y_max)]
        if group.empty:
            continue
        sizes = []
        for quantile in (0.2, 0.5, 0.8):
            size = (max(8, int(group["w"].quantile(quantile))), max(8, int(group["h"].quantile(quantile))))
            if size not in sizes:
                sizes.append(size)
        profiles.append({"y_min": y_min, "y_max": y_max, "sizes": sizes})
    return profiles


def search_subset(X, y, groups):
    """Giới hạn grid-search theo nguyên frame, không cắt rời patch cùng frame."""
    if len(y) <= SVM_GRID_SEARCH_SUBSAMPLE:
        return X, y, groups
    rng = np.random.default_rng(RANDOM_STATE)
    selected = []
    count = 0
    for frame in rng.permutation(sorted(set(groups))):
        frame_indexes = [i for i, value in enumerate(groups) if value == frame]
        if selected and count + len(frame_indexes) > SVM_GRID_SEARCH_SUBSAMPLE:
            break
        selected.extend(frame_indexes)
        count += len(frame_indexes)
    return X[selected], y[selected], [groups[i] for i in selected]


def train(location: str, workers: int = 1):
    setup_logger("train_svm", location)
    boxes_df = load_labeled_boxes(location)
    train_frames, holdout_frames = split_frames(boxes_df["frame"].tolist())
    logger.info("Đang xây dataset patch xe/nền từ box đã Xác nhận cho '%s'...", location)
    X, y, meta = build_dataset(location, augment_frames=train_frames, workers=workers)
    n_pos, n_neg = int((y == 1).sum()), int((y == 0).sum())
    n_frames = len({frame for frame, _, _ in meta})
    hard_negative_count = sum(len(value) for value in load_hard_negative_boxes(location).values())
    groups = [frame for frame, _, _ in meta]
    train_mask = np.array([frame in train_frames for frame in groups])
    test_mask = ~train_mask
    X_train, X_test = X[train_mask], X[test_mask]
    y_train, y_test = y[train_mask], y[test_mask]
    train_groups = [frame for frame, keep in zip(groups, train_mask) if keep]
    logger.info(
        "Grouped split: %d frame/%d patch train, %d frame/%d patch holdout",
        len(train_frames), len(y_train), len(holdout_frames), len(y_test),
    )

    scaler, pca, X_train_pca = fit_scaler_pca(X_train, PCA_N_COMPONENTS)
    X_test_pca = transform_scaler_pca(X_test, scaler, pca)

    # Dò tham số (C, gamma) trên 1 mẫu con để nhanh hơn nếu dataset lớn — model CUỐI
    # vẫn train lại trên toàn bộ X_train_pca/y_train bên dưới, không mất dữ liệu.
    X_search, y_search, groups_search = search_subset(X_train_pca, y_train, train_groups)

    param_grid = {"C": [1, 10, 100], "gamma": ["scale", 0.01, 0.001]}
    cv_folds = min(SVM_GRID_SEARCH_CV, len(set(groups_search)))
    grid = GridSearchCV(
        SVC(kernel="rbf", class_weight="balanced"),
        param_grid,
        cv=GroupKFold(n_splits=max(cv_folds, 2)),
        n_jobs=-1,
    )
    logger.info("Chạy GridSearchCV (cv=%d) trên param_grid=%s", max(cv_folds, 2), param_grid)
    grid.fit(X_search, y_search, groups=groups_search)
    logger.info("Best params (dò trên mẫu con): %s", grid.best_params_)

    logger.info("Train lại SVM với best params trên toàn bộ %d mẫu train...", len(y_train))
    svm = SVC(kernel="rbf", class_weight="balanced", **grid.best_params_)
    svm.fit(X_train_pca, y_train)

    y_pred = svm.predict(X_test_pca)
    report = {
        "accuracy": accuracy_score(y_test, y_pred),
        "precision": precision_score(y_test, y_pred, zero_division=0),
        "recall": recall_score(y_test, y_pred, zero_division=0),
        "f1": f1_score(y_test, y_pred, zero_division=0),
        "n_train": len(y_train),
        "n_test": len(y_test),
        "n_positive_total": n_pos,
        "n_negative_total": n_neg,
        "n_frames": n_frames,
        "n_augmented_positive": int(
            sum(label == 1 and frame in train_frames for frame, _, label in meta)
            - len(boxes_df[boxes_df["frame"].isin(train_frames)])
        ),
        "n_hard_negative": hard_negative_count,
        "split_type": "grouped_by_frame",
        "n_train_frames": len(train_frames),
        "n_holdout_frames": len(holdout_frames),
        "train_holdout_overlap": len(train_frames & holdout_frames),
        "patch_metrics_are_diagnostic_only": True,
        "pca_n_components": int(pca.n_components_),
        "best_params": grid.best_params_,
        "hog_params": HOG_PARAMS,
        "negative_per_positive": NEG_PER_POS,
        "positive_augmentation_rate": POS_AUGMENTATION_RATE,
    }
    logger.info("Kết quả đánh giá:\n%s", json.dumps(report, ensure_ascii=False, indent=2))

    cm = confusion_matrix(y_test, y_pred, labels=[0, 1])
    ConfusionMatrixDisplay(cm, display_labels=["nền", "xe"]).plot()
    plt.tight_layout()
    plt.savefig(confusion_matrix_path(location))
    plt.close()

    # Model phát hành fit lại trên toàn bộ frame sau khi đã chọn tham số. Holdout
    # phía trên chỉ dùng báo cáo chẩn đoán; benchmark detection độc lập mới là kết quả chính.
    final_scaler, final_pca, X_all_pca = fit_scaler_pca(X, PCA_N_COMPONENTS)
    final_svm = SVC(kernel="rbf", class_weight="balanced", **grid.best_params_)
    final_svm.fit(X_all_pca, y)
    bundle = {
        "scaler": final_scaler,
        "pca": final_pca,
        "svm": final_svm,
        "patch_size": PATCH_SIZE,
        "hog_params": HOG_PARAMS,
        "score_threshold": SVM_SCORE_THRESHOLD,
        "nms_iou_threshold": NMS_IOU_THRESHOLD,
        "nms_iom_threshold": NMS_IOM_THRESHOLD,
        "nms_center_distance_ratio": NMS_CENTER_DISTANCE_RATIO,
        "perspective_windows": derive_perspective_windows(boxes_df),
    }
    joblib.dump(bundle, model_path(location))
    with open(training_report_path(location), "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)

    logger.info("Đã lưu model: %s", model_path(location))
    logger.info("Đã lưu confusion matrix: %s", confusion_matrix_path(location))
    logger.info("Đã lưu training report: %s", training_report_path(location))


def main():
    parser = argparse.ArgumentParser(description="Train SVM nhận diện xe từ box đã gán nhãn.")
    parser.add_argument("--location", default="DiaChi1")
    parser.add_argument(
        "--workers",
        type=int,
        default=1,
        help=(
            "Số process chạy song song khi trích đặc trưng HOG (bước dựng dataset), "
            "mỗi process xử lý riêng từng frame (mặc định 1 = chạy tuần tự như cũ). "
            "<= 0 = dùng toàn bộ os.cpu_count()."
        ),
    )
    args = parser.parse_args()
    train(args.location, args.workers)


if __name__ == "__main__":
    main()
