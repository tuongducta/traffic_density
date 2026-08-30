"""Mine false-positive sliding windows from labeled training frames."""

import argparse
import logging
import multiprocessing
import os
from concurrent.futures import ProcessPoolExecutor, as_completed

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

# ---- Biến toàn cục riêng của mỗi worker process (multiprocessing --workers),
# set 1 LẦN trong _init_worker (load model 1 lần) rồi tái dùng cho mọi frame
# process đó xử lý — cùng ý tưởng với src/detect.py. ----
_worker_bundle: dict | None = None
_worker_roi: dict | None = None


def _init_worker(location: str) -> None:
    global _worker_bundle, _worker_roi
    _worker_bundle = load_bundle(location)
    _worker_roi = load_roi(location)


def _mine_one_frame(args: tuple) -> tuple[str, list]:
    """Chạy trong worker process: detect 1 frame độc lập rồi lọc false-positive
    so với ground-truth của chính frame đó — không chia sẻ state với frame khác
    nên chạy song song an toàn."""
    location, frame, ground_truth = args
    detections = detect_image(
        str(images_dir(location) / frame),
        _worker_bundle,
        _worker_roi,
        score_threshold=HARD_NEGATIVE_SCORE_THRESHOLD,
    )
    false_positives = [
        (box, score)
        for box, score in detections
        if all(iou(box, truth) < 0.1 for truth in ground_truth)
    ][:HARD_NEGATIVE_PER_FRAME]
    rows = [
        {"frame": frame, "x": box[0], "y": box[1], "w": box[2], "h": box[3]}
        for box, _ in false_positives
    ]
    return frame, rows


def mine(location: str, max_frames: int = HARD_NEGATIVE_MAX_FRAMES, workers: int = 1) -> int:
    setup_logger("mine_hard_negatives", location)
    annotations = load_labeled_boxes(location)
    frame_names = sorted(annotations["frame"].unique())
    if len(frame_names) > max_frames:
        step = len(frame_names) / max_frames
        frame_names = [frame_names[int(i * step)] for i in range(max_frames)]

    ground_truth_by_frame = {
        frame: list(
            annotations.loc[annotations["frame"] == frame, ["x", "y", "w", "h"]]
            .itertuples(index=False, name=None)
        )
        for frame in frame_names
    }

    rows = []
    # workers <= 1: giữ nguyên vòng lặp tuần tự cũ. workers > 1 (hoặc <= 0 = dùng
    # hết os.cpu_count()): mỗi frame quét sliding-window độc lập với frame khác
    # nên chạy song song bằng process pool là an toàn — bottleneck ở đây giống
    # detect.py là trích HOG cho từng cửa sổ trượt (CPU thuần), không phải
    # PCA/SVM nên GPU (--gpu/cuML) không giúp được bước này.
    if workers <= 1:
        _init_worker(location)
        for index, frame in enumerate(frame_names, 1):
            _, frame_rows = _mine_one_frame((location, frame, ground_truth_by_frame[frame]))
            rows.extend(frame_rows)
            logger.info("[%d/%d] %s: %d hard-negative", index, len(frame_names), frame, len(frame_rows))
    else:
        workers = os.cpu_count() or 1 if workers <= 0 else workers
        logger.info("Chạy song song %d process (mỗi process xử lý riêng từng frame)", workers)
        # spawn (không phải fork mặc định trên Linux/Colab) để tránh worker kế
        # thừa CUDA context của process cha khi script chạy dưới --gpu/cuml.accel.
        mp_context = multiprocessing.get_context("spawn")
        done = 0
        with ProcessPoolExecutor(
            max_workers=workers, mp_context=mp_context, initializer=_init_worker, initargs=(location,)
        ) as executor:
            futures = {
                executor.submit(_mine_one_frame, (location, frame, ground_truth_by_frame[frame])): frame
                for frame in frame_names
            }
            for future in as_completed(futures):
                frame, frame_rows = future.result()
                rows.extend(frame_rows)
                done += 1
                logger.info("[%d/%d] %s: %d hard-negative", done, len(frame_names), frame, len(frame_rows))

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
    parser.add_argument(
        "--workers",
        type=int,
        default=1,
        help=(
            "Số process chạy song song, mỗi process detect riêng từng frame "
            "(mặc định 1 = chạy tuần tự như cũ). <= 0 = dùng toàn bộ os.cpu_count()."
        ),
    )
    args = parser.parse_args()
    mine(args.location, args.max_frames, args.workers)


if __name__ == "__main__":
    main()
