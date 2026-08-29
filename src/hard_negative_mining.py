"""Mine false-positive sliding windows from labeled training frames."""

import argparse
import logging

import pandas as pd

from src.config import (
    HARD_NEGATIVE_MAX_FRAMES,
    HARD_NEGATIVE_PER_FRAME,
    HARD_NEGATIVE_SCORE_THRESHOLD,
    hard_negative_csv_path,
    images_dir,
)
from src.detect import detect_image, load_bundle
from src.features import load_labeled_boxes
from src.geometry import iou
from src.logger import setup_logger
from src.roi import load_roi

logger = logging.getLogger(__name__)


def mine(location: str, max_frames: int = HARD_NEGATIVE_MAX_FRAMES) -> int:
    setup_logger("mine_hard_negatives", location)
    annotations = load_labeled_boxes(location)
    frame_names = sorted(annotations["frame"].unique())
    if len(frame_names) > max_frames:
        step = len(frame_names) / max_frames
        frame_names = [frame_names[int(i * step)] for i in range(max_frames)]

    bundle = load_bundle(location)
    roi = load_roi(location)
    rows = []
    for index, frame in enumerate(frame_names, 1):
        ground_truth = list(
            annotations.loc[annotations["frame"] == frame, ["x", "y", "w", "h"]]
            .itertuples(index=False, name=None)
        )
        detections = detect_image(
            str(images_dir(location) / frame),
            bundle,
            roi,
            score_threshold=HARD_NEGATIVE_SCORE_THRESHOLD,
        )
        false_positives = [
            (box, score)
            for box, score in detections
            if all(iou(box, truth) < 0.1 for truth in ground_truth)
        ][:HARD_NEGATIVE_PER_FRAME]
        rows.extend(
            {"frame": frame, "x": box[0], "y": box[1], "w": box[2], "h": box[3]}
            for box, _ in false_positives
        )
        logger.info("[%d/%d] %s: %d hard-negative", index, len(frame_names), frame, len(false_positives))

    path = hard_negative_csv_path(location)
    previous = pd.read_csv(path) if path.exists() else pd.DataFrame(columns=["frame", "x", "y", "w", "h"])
    combined = pd.concat([previous, pd.DataFrame(rows)], ignore_index=True)
    combined = combined.drop_duplicates(subset=["frame", "x", "y", "w", "h"])
    path.parent.mkdir(parents=True, exist_ok=True)
    combined.to_csv(path, index=False)
    added = len(combined) - len(previous)
    logger.info("Đã thêm %d hard-negative mới vào %s", added, path)
    return added


def main():
    parser = argparse.ArgumentParser(description="Mine false-positive để retrain HOG-SVM.")
    parser.add_argument("--location", default="DiaChi1")
    parser.add_argument("--max-frames", type=int, default=HARD_NEGATIVE_MAX_FRAMES)
    args = parser.parse_args()
    mine(args.location, args.max_frames)


if __name__ == "__main__":
    main()
