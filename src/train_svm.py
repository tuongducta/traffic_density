import argparse
import json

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
    HOG_PARAMS,
    PATCH_SIZE,
    PCA_N_COMPONENTS,
    RANDOM_STATE,
    confusion_matrix_path,
    model_path,
    training_report_path,
)
from src.features import build_dataset, fit_scaler_pca, transform_scaler_pca


def train(location: str):
    print(f"Đang xây dataset patch xe/nền từ box đã Xác nhận cho '{location}'...")
    X, y, meta = build_dataset(location)
    n_pos, n_neg = int((y == 1).sum()), int((y == 0).sum())
    n_frames = len({frame for frame, _, _ in meta})
    print(f"Tổng {len(y)} patch ({n_pos} xe, {n_neg} nền) từ {n_frames} frame đã Xác nhận.")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=RANDOM_STATE, stratify=y
    )

    scaler, pca, X_train_pca = fit_scaler_pca(X_train, PCA_N_COMPONENTS)
    X_test_pca = transform_scaler_pca(X_test, scaler, pca)

    param_grid = {"C": [1, 10, 100], "gamma": ["scale", 0.01, 0.001]}
    cv_folds = min(3, min((y_train == c).sum() for c in (0, 1)))
    grid = GridSearchCV(
        SVC(kernel="rbf", class_weight="balanced"), param_grid, cv=max(cv_folds, 2), n_jobs=-1
    )
    grid.fit(X_train_pca, y_train)
    svm = grid.best_estimator_
    print(f"Best params: {grid.best_params_}")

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
    }
    print(json.dumps(report, ensure_ascii=False, indent=2))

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

    print(f"Đã lưu model: {model_path(location)}")
    print(f"Đã lưu confusion matrix: {confusion_matrix_path(location)}")
    print(f"Đã lưu training report: {training_report_path(location)}")


def main():
    parser = argparse.ArgumentParser(description="Train SVM nhận diện xe từ box đã gán nhãn.")
    parser.add_argument("--location", default="DiaChi1")
    args = parser.parse_args()
    train(args.location)


if __name__ == "__main__":
    main()
