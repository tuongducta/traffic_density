"""[Stage 5] Train SVM phân loại mật độ giao thông cả frame (bình thường/đông xe/
kẹt xe) từ mask nhị phân (nền đen, box xe tô trắng) -> StandardScaler -> PCA ->
SVM (grid-search rbf). Nhãn lấy từ data/density_labels/<location>.json, do
`python -m src.import_dataset --location <location>` sinh ra từ cột label_id của
file DataSet - <ngày>.csv.

Chạy:
    python -m src.train_density --location DiaChi1
"""

import argparse
import json
import logging
from collections import Counter

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import GridSearchCV, train_test_split
from sklearn.svm import SVC

from src.config import (
    DENSITY_LABEL_NAMES,
    DENSITY_PCA_N_COMPONENTS,
    RANDOM_STATE,
    density_confusion_matrix_path,
    density_model_path,
    density_training_report_path,
)
from src.density_features import build_dataset
from src.features import fit_scaler_pca, transform_scaler_pca
from src.logger import setup_logger

logger = logging.getLogger(__name__)

MIN_SAMPLES_PER_CLASS = 3  # 1 mẫu test + tối thiểu 2 mẫu train (đủ cho GridSearchCV cv=2)


def train(location: str):
    setup_logger("train_density", location)
    logger.info("Đang xây dataset mật độ (mask box xe) cho '%s'...", location)
    X, y, frames = build_dataset(location)
    counts = Counter(int(v) for v in y)
    counts_named = {DENSITY_LABEL_NAMES.get(k, k): v for k, v in sorted(counts.items())}
    logger.info("Tổng %d frame có nhãn mật độ: %s", len(y), counts_named)

    too_few = {DENSITY_LABEL_NAMES.get(k, k): v for k, v in counts.items() if v < MIN_SAMPLES_PER_CLASS}
    if len(counts) < 2 or too_few:
        raise ValueError(
            "Chưa đủ dữ liệu để train/đánh giá: cần ít nhất 2 lớp mật độ, mỗi lớp "
            f"tối thiểu {MIN_SAMPLES_PER_CLASS} frame. Hiện tại: {counts_named}. "
            "Hãy gán/nhập thêm frame (nhất là các lớp thiếu) rồi chạy lại "
            "`python -m src.import_dataset --location " + location + "`."
        )

    # test_size cố định = số lớp (≈1 mẫu/lớp cho test) khi dữ liệu còn ít, để
    # train_test_split(stratify=...) luôn có đủ mẫu test cho mọi lớp — tỉ lệ 20%
    # cố định sẽ vỡ khi số lớp gần bằng 20% tổng số mẫu.
    test_size = max(len(counts), round(0.2 * len(y)))
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=RANDOM_STATE, stratify=y
    )
    logger.info("Chia train/test: %d train, %d test", len(y_train), len(y_test))

    scaler, pca, X_train_pca = fit_scaler_pca(X_train, DENSITY_PCA_N_COMPONENTS)
    X_test_pca = transform_scaler_pca(X_test, scaler, pca)

    param_grid = {"C": [1, 10, 100], "gamma": ["scale", 0.01, 0.001]}
    cv_folds = min(3, min(Counter(y_train).values()))
    grid = GridSearchCV(
        SVC(kernel="rbf", class_weight="balanced"), param_grid, cv=max(cv_folds, 2), n_jobs=-1
    )
    logger.info("Chạy GridSearchCV (cv=%d) trên param_grid=%s", max(cv_folds, 2), param_grid)
    grid.fit(X_train_pca, y_train)
    svm = grid.best_estimator_
    logger.info("Best params: %s", grid.best_params_)

    y_pred = svm.predict(X_test_pca)
    labels_sorted = sorted(DENSITY_LABEL_NAMES)
    report = {
        "accuracy": accuracy_score(y_test, y_pred),
        "precision_macro": precision_score(y_test, y_pred, average="macro", zero_division=0),
        "recall_macro": recall_score(y_test, y_pred, average="macro", zero_division=0),
        "f1_macro": f1_score(y_test, y_pred, average="macro", zero_division=0),
        "n_train": len(y_train),
        "n_test": len(y_test),
        "class_counts": counts_named,
        "pca_n_components": int(pca.n_components_),
        "best_params": grid.best_params_,
    }
    logger.info("Kết quả đánh giá:\n%s", json.dumps(report, ensure_ascii=False, indent=2))

    cm = confusion_matrix(y_test, y_pred, labels=labels_sorted)
    display_labels = [DENSITY_LABEL_NAMES[k] for k in labels_sorted]
    ConfusionMatrixDisplay(cm, display_labels=display_labels).plot(xticks_rotation=30)
    plt.tight_layout()
    plt.savefig(density_confusion_matrix_path(location))
    plt.close()

    bundle = {
        "scaler": scaler,
        "pca": pca,
        "svm": svm,
        "label_names": DENSITY_LABEL_NAMES,
    }
    joblib.dump(bundle, density_model_path(location))
    with open(density_training_report_path(location), "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)

    logger.info("Đã lưu model: %s", density_model_path(location))
    logger.info("Đã lưu confusion matrix: %s", density_confusion_matrix_path(location))
    logger.info("Đã lưu training report: %s", density_training_report_path(location))


def main():
    parser = argparse.ArgumentParser(description="Train SVM phân loại mật độ giao thông cả frame.")
    parser.add_argument("--location", default="DiaChi1")
    args = parser.parse_args()
    train(args.location)


if __name__ == "__main__":
    main()
