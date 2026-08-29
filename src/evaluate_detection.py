"""Independent frame-level evaluation for the vehicle detector."""

import argparse
import json
from pathlib import Path

import cv2
import joblib
import numpy as np
import pandas as pd

from src.config import evaluation_output_dir, model_path
from src.detect import detect_image, load_bundle
from src.features import load_labeled_boxes
from src.geometry import iou
from src.roi import load_roi

REQUIRED_COLUMNS = {"frame", "x", "y", "w", "h", "condition", "split"}
DEFAULT_THRESHOLDS = (-0.5, 0.0, 0.3, 0.6, 0.9, 1.2, 1.5)
DEFAULT_NMS_IOU_THRESHOLDS = (0.2, 0.3, 0.4)


def load_benchmark(path: Path, images_dir: Path) -> pd.DataFrame:
    data = pd.read_csv(path)
    missing = REQUIRED_COLUMNS - set(data.columns)
    if missing:
        raise ValueError(f"Benchmark thiếu cột: {sorted(missing)}")
    if data[["frame", "condition", "split"]].isna().any().any():
        raise ValueError("frame, condition và split không được để trống.")
    invalid_split = set(data["split"].dropna()) - {"validation", "test"}
    invalid_condition = set(data["condition"].dropna()) - {"day", "night"}
    if invalid_split or invalid_condition:
        raise ValueError(
            f"split không hợp lệ={sorted(invalid_split)}, condition không hợp lệ={sorted(invalid_condition)}"
        )
    if (data.groupby("frame")["split"].nunique() > 1).any():
        raise ValueError("Một frame benchmark không được xuất hiện ở cả validation và test.")
    if (data.groupby("frame")["condition"].nunique() > 1).any():
        raise ValueError("Một frame benchmark chỉ được có một condition day/night.")
    box_rows = data[["x", "y", "w", "h"]].notna().any(axis=1)
    partial_boxes = data.loc[box_rows, ["x", "y", "w", "h"]].isna().any(axis=1)
    if partial_boxes.any():
        raise ValueError("Box phải có đủ x,y,w,h hoặc để trống cả bốn cột.")
    if ((data.loc[box_rows, "w"] <= 0) | (data.loc[box_rows, "h"] <= 0)).any():
        raise ValueError("w,h của benchmark phải lớn hơn 0.")
    missing_images = sorted(frame for frame in data["frame"].unique() if not (images_dir / frame).exists())
    if missing_images:
        raise FileNotFoundError(f"Thiếu {len(missing_images)} ảnh benchmark, ví dụ: {missing_images[:5]}")
    return data


def ground_truth_by_frame(data: pd.DataFrame) -> dict[str, list[tuple]]:
    result = {}
    for frame, group in data.groupby("frame"):
        boxes = []
        for row in group.itertuples(index=False):
            values = (row.x, row.y, row.w, row.h)
            if not any(pd.isna(value) for value in values):
                boxes.append(tuple(int(value) for value in values))
        result[frame] = boxes
    return result


def match_frame(predictions: list[tuple], truths: list[tuple], iou_threshold: float = 0.5):
    matched_truth = set()
    matches = []
    for box, score in sorted(predictions, key=lambda item: item[1], reverse=True):
        best_index, best_iou = None, 0.0
        for index, truth in enumerate(truths):
            overlap = iou(box, truth)
            if index not in matched_truth and overlap > best_iou:
                best_index, best_iou = index, overlap
        is_true_positive = best_index is not None and best_iou >= iou_threshold
        if is_true_positive:
            matched_truth.add(best_index)
        matches.append((float(score), is_true_positive, box, best_iou))
    return matches, len(truths) - len(matched_truth)


def average_precision(matches: list[tuple], total_truth: int) -> float:
    if total_truth == 0 or not matches:
        return 0.0
    ordered = sorted(matches, key=lambda item: item[0], reverse=True)
    tp = np.cumsum([int(item[1]) for item in ordered])
    fp = np.cumsum([int(not item[1]) for item in ordered])
    recall = tp / total_truth
    precision = tp / np.maximum(tp + fp, 1)
    recall = np.concatenate(([0.0], recall, [1.0]))
    precision = np.concatenate(([1.0], precision, [0.0]))
    precision = np.maximum.accumulate(precision[::-1])[::-1]
    changed = np.where(recall[1:] != recall[:-1])[0]
    return float(np.sum((recall[changed + 1] - recall[changed]) * precision[changed + 1]))


def calculate_metrics(predictions: dict, truths: dict) -> dict:
    all_matches, false_negatives = [], 0
    count_errors = []
    for frame, frame_truths in truths.items():
        frame_predictions = predictions.get(frame, [])
        matches, missed = match_frame(frame_predictions, frame_truths)
        all_matches.extend(matches)
        false_negatives += missed
        count_errors.append(abs(len(frame_predictions) - len(frame_truths)))
    true_positive = sum(int(item[1]) for item in all_matches)
    false_positive = len(all_matches) - true_positive
    precision = true_positive / max(true_positive + false_positive, 1)
    recall = true_positive / max(true_positive + false_negatives, 1)
    f1 = 2 * precision * recall / max(precision + recall, 1e-12)
    return {
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "ap50": average_precision(all_matches, sum(len(value) for value in truths.values())),
        "count_mae": float(np.mean(count_errors)) if count_errors else 0.0,
        "tp": true_positive,
        "fp": false_positive,
        "fn": false_negatives,
        "n_frames": len(truths),
    }


def render_failure_gallery(images_dir: Path, output_dir: Path, truths: dict, predictions: dict):
    output_dir.mkdir(parents=True, exist_ok=True)
    ranked = []
    for frame, frame_truths in truths.items():
        matches, missed = match_frame(predictions.get(frame, []), frame_truths)
        false_positive = sum(int(not item[1]) for item in matches)
        ranked.append((false_positive + missed, frame, matches, missed))
    for _, frame, matches, missed in sorted(ranked, reverse=True)[:20]:
        image = cv2.imread(str(images_dir / frame))
        for truth in truths[frame]:
            x, y, w, h = truth
            cv2.rectangle(image, (x, y), (x + w, y + h), (0, 255, 0), 1)
        for _, is_tp, box, _ in matches:
            if not is_tp:
                x, y, w, h = box
                cv2.rectangle(image, (x, y), (x + w, y + h), (0, 0, 255), 2)
        cv2.putText(image, f"FN={missed}", (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2)
        cv2.imwrite(str(output_dir / frame), image)


def evaluate(location: str, images_dir: Path, annotations: Path, split: str, tune: bool):
    data = load_benchmark(annotations, images_dir)
    overlap = set(data["frame"]) & set(load_labeled_boxes(location)["frame"])
    if overlap:
        raise ValueError(
            f"Benchmark trùng {len(overlap)} frame train, ví dụ: {sorted(overlap)[:5]}"
        )
    selected = data[data["split"] == split]
    if selected.empty:
        raise ValueError(f"Benchmark không có frame split={split}")
    truths = ground_truth_by_frame(selected)
    bundle = load_bundle(location)
    roi = load_roi(location)
    minimum_threshold = min(DEFAULT_THRESHOLDS) if tune else bundle.get("score_threshold", 0.6)
    nms_values = DEFAULT_NMS_IOU_THRESHOLDS if tune else (bundle.get("nms_iou_threshold", 0.3),)
    raw_by_nms = {
        nms_value: {
            frame: detect_image(
                str(images_dir / frame),
                bundle,
                roi,
                score_threshold=minimum_threshold,
                nms_iou_threshold=nms_value,
            )
            for frame in truths
        }
        for nms_value in nms_values
    }
    thresholds = DEFAULT_THRESHOLDS if tune else (bundle.get("score_threshold", 0.6),)
    candidates = []
    for nms_value, raw_predictions in raw_by_nms.items():
        for threshold in thresholds:
            filtered = {
                frame: [(box, score) for box, score in values if score > threshold]
                for frame, values in raw_predictions.items()
            }
            candidates.append(
                (threshold, nms_value, calculate_metrics(filtered, truths), filtered, raw_predictions)
            )
    threshold, nms_value, metrics, predictions, raw_predictions = max(
        candidates, key=lambda item: (item[2]["f1"], -item[2]["count_mae"])
    )
    metrics["ap50"] = calculate_metrics(raw_predictions, truths)["ap50"]
    if tune:
        bundle["score_threshold"] = float(threshold)
        bundle["nms_iou_threshold"] = float(nms_value)
        joblib.dump(bundle, model_path(location))
    metrics["threshold"] = threshold
    metrics["nms_iou_threshold"] = nms_value
    metrics["split"] = split
    metrics["condition"] = "all"

    rows = [metrics]
    frame_condition = selected.groupby("frame")["condition"].first().to_dict()
    for condition in ("day", "night"):
        condition_truths = {frame: value for frame, value in truths.items() if frame_condition[frame] == condition}
        condition_predictions = {frame: predictions[frame] for frame in condition_truths}
        condition_metrics = calculate_metrics(condition_predictions, condition_truths)
        condition_raw = {frame: raw_predictions[frame] for frame in condition_truths}
        condition_metrics["ap50"] = calculate_metrics(condition_raw, condition_truths)["ap50"]
        condition_metrics.update({
            "threshold": threshold,
            "nms_iou_threshold": nms_value,
            "split": split,
            "condition": condition,
        })
        rows.append(condition_metrics)

    out_dir = evaluation_output_dir(location) / split
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "detection_report.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")
    pd.DataFrame(rows).to_csv(out_dir / "detection_report.csv", index=False)
    prediction_rows = [
        {"frame": frame, "x": box[0], "y": box[1], "w": box[2], "h": box[3], "score": score}
        for frame, values in predictions.items() for box, score in values
    ]
    pd.DataFrame(
        prediction_rows, columns=["frame", "x", "y", "w", "h", "score"]
    ).to_csv(out_dir / "predictions.csv", index=False)
    render_failure_gallery(images_dir, out_dir / "failure_gallery", truths, predictions)
    print(json.dumps(metrics, ensure_ascii=False, indent=2))
    return metrics


def main():
    parser = argparse.ArgumentParser(description="Đánh giá detection trên benchmark độc lập.")
    parser.add_argument("--location", default="DiaChi1")
    parser.add_argument("--images-dir", type=Path, required=True)
    parser.add_argument("--annotations", type=Path, required=True)
    parser.add_argument("--split", choices=["validation", "test"], required=True)
    parser.add_argument("--tune", action="store_true", help="Tune threshold; chỉ dùng cho validation.")
    args = parser.parse_args()
    if args.tune and args.split != "validation":
        parser.error("--tune chỉ được dùng với --split validation")
    evaluate(args.location, args.images_dir, args.annotations, args.split, args.tune)


if __name__ == "__main__":
    main()
