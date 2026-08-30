import argparse
import json
import logging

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
    HARD_NEG_SAMPLE_WEIGHT,
    HOG_PARAMS,
    PATCH_SIZE,
    PCA_N_COMPONENTS,
    RANDOM_STATE,
    SVM_GRID_SEARCH_CV,
    SVM_GRID_SEARCH_SUBSAMPLE,
    confusion_matrix_path,
    model_path,
    training_report_path,
)
from src.features import build_dataset, fit_scaler_pca, transform_scaler_pca
from src.logger import setup_logger

logger = logging.getLogger(__name__)


def train(location: str):
    setup_logger("train_svm", location)
    logger.info("Đang xây dataset patch xe/nền từ box đã Xác nhận cho '%s'...", location)
    X, y, meta, sample_weight = build_dataset(location)
    n_pos, n_neg = int((y == 1).sum()), int((y == 0).sum())
    n_frames = len({frame for frame, _, _ in meta})
    n_hard_neg = int((sample_weight != 1.0).sum())

    X_train, X_test, y_train, y_test, w_train, _w_test = train_test_split(
        X, y, sample_weight, test_size=0.2, random_state=RANDOM_STATE, stratify=y
    )
    logger.info("Chia train/test: %d train, %d test", len(y_train), len(y_test))

    scaler, pca, X_train_pca = fit_scaler_pca(X_train, PCA_N_COMPONENTS)
    X_test_pca = transform_scaler_pca(X_test, scaler, pca)

    # Dò tham số (C, gamma) trên 1 mẫu con để nhanh hơn nếu dataset lớn — model CUỐI
    # vẫn train lại trên toàn bộ X_train_pca/y_train bên dưới, không mất dữ liệu.
    if len(y_train) > SVM_GRID_SEARCH_SUBSAMPLE:
        X_search, _, y_search, _, w_search, _ = train_test_split(
            X_train_pca, y_train, w_train,
            train_size=SVM_GRID_SEARCH_SUBSAMPLE, random_state=RANDOM_STATE, stratify=y_train,
        )
        logger.info(
            "Dataset lớn (%d mẫu train) — dò tham số trên mẫu con %d dòng để nhanh hơn",
            len(y_train), len(y_search),
        )
    else:
        X_search, y_search, w_search = X_train_pca, y_train, w_train

    param_grid = {"C": [1, 10, 100], "gamma": ["scale", 0.01, 0.001]}
    cv_folds = min(SVM_GRID_SEARCH_CV, min((y_search == c).sum() for c in (0, 1)))
    grid = GridSearchCV(
        SVC(kernel="rbf", class_weight="balanced"), param_grid, cv=max(cv_folds, 2), n_jobs=-1
    )
    logger.info("Chạy GridSearchCV (cv=%d) trên param_grid=%s", max(cv_folds, 2), param_grid)
    grid.fit(X_search, y_search, sample_weight=w_search)
    logger.info("Best params (dò trên mẫu con): %s", grid.best_params_)

    logger.info("Train lại SVM với best params trên toàn bộ %d mẫu train...", len(y_train))
    svm = SVC(kernel="rbf", class_weight="balanced", **grid.best_params_)
    svm.fit(X_train_pca, y_train, sample_weight=w_train)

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
        "pca_n_components": int(pca.n_components_),
        "best_params": grid.best_params_,
        "n_hard_neg": n_hard_neg,
        "hard_neg_sample_weight": HARD_NEG_SAMPLE_WEIGHT,
    }
    logger.info("Kết quả đánh giá:\n%s", json.dumps(report, ensure_ascii=False, indent=2))

    cm = confusion_matrix(y_test, y_pred, labels=[0, 1])
    ConfusionMatrixDisplay(cm, display_labels=["nền", "xe"]).plot()
    plt.tight_layout()
    plt.savefig(confusion_matrix_path(location))
    plt.close()

    bundle = {
        "scaler": scaler,
        "pca": pca,
        "svm": svm,
        "patch_size": PATCH_SIZE,
        "hog_params": HOG_PARAMS,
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
    args = parser.parse_args()
    train(args.location)


if __name__ == "__main__":
    main()
