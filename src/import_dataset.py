"""Nhập nhãn từ file export dạng "DataSet - <ngày>.csv" (cột filename, box_confirmed,
boxes multi-line "x=.., y=.., w=.., h=.." — phân cách giữa các trường bằng dấu "," hoặc
";" đều đọc được, label_id mật độ) vào định dạng chuẩn của pipeline train:
- data/vehicle_boxes/label_xe.csv (frame,x,y,w,h) + data/images_status/images_check_done.json
  — dùng cho src/train_svm.py (patch xe/nền).
- data/mat_do/mat_do_xe.json ({frame: label_id}) — dùng cho
  src/train_density.py (mật độ cả frame: 0=Bình thường, 1=Đông xe, 2=Kẹt xe,
  xem DENSITY_LABEL_NAMES trong src/config.py).

Chỉ nhập các dòng có box_confirmed=TRUE. Frame đã có trong các file trên sẽ bị
GHI ĐÈ bằng dữ liệu từ file DataSet (coi đây là nguồn label mới nhất cho frame đó).

Chạy:
    python -m src.import_dataset --location DiaChi1
"""

import argparse
import csv
import json
import logging
import re

from src.config import (
    VEHICLE_BOXES_DIR,
    boxes_csv_path,
    density_labels_path,
    images_dir,
    label_status_path,
)
from src.logger import setup_logger

logger = logging.getLogger(__name__)

BOX_RE = re.compile(r"x\s*=\s*(-?\d+)\s*[,;]\s*y\s*=\s*(-?\d+)\s*[,;]\s*w\s*=\s*(\d+)\s*[,;]\s*h\s*=\s*(\d+)")


def parse_boxes(cell: str) -> list[tuple[int, int, int, int]]:
    return [tuple(int(v) for v in m.groups()) for m in BOX_RE.finditer(cell or "")]


def load_dataset_csv(path) -> dict[str, dict]:
    """Đọc 1 file DataSet - <ngày>.csv, trả {frame: {"boxes": [...], "label_id": int|None}}
    chỉ cho dòng box_confirmed=TRUE."""
    frames: dict[str, dict] = {}
    with open(path, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if (row.get("box_confirmed") or "").strip().upper() != "TRUE":
                continue
            frame = (row.get("filename") or "").strip()
            boxes = parse_boxes(row.get("boxes") or "")
            if not frame or not boxes:
                continue
            label_id_raw = (row.get("label_id") or "").strip()
            label_id = int(label_id_raw) if label_id_raw.lstrip("-").isdigit() else None
            frames[frame] = {"boxes": boxes, "label_id": label_id}
    return frames


def load_existing_boxes_csv(path) -> dict[str, list[tuple[int, int, int, int]]]:
    if not path.exists():
        return {}
    frames: dict[str, list[tuple[int, int, int, int]]] = {}
    with open(path, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            frames.setdefault(row["frame"], []).append(
                (int(row["x"]), int(row["y"]), int(row["w"]), int(row["h"]))
            )
    return frames


def write_boxes_csv(path, frames: dict[str, list[tuple[int, int, int, int]]]):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["frame", "x", "y", "w", "h"])
        for frame, boxes in frames.items():
            for x, y, w, h in boxes:
                writer.writerow([frame, x, y, w, h])


def import_location(location: str):
    setup_logger("import_dataset", location)
    dataset_files = sorted(VEHICLE_BOXES_DIR.glob("DataSet*.csv"))
    if not dataset_files:
        logger.warning("Không tìm thấy file DataSet*.csv nào trong %s", VEHICLE_BOXES_DIR)
        return
    logger.info("Tìm thấy %d file DataSet*.csv: %s", len(dataset_files), [p.name for p in dataset_files])

    existing = load_existing_boxes_csv(boxes_csv_path(location))
    status_p = label_status_path(location)
    status = json.loads(status_p.read_text(encoding="utf-8")) if status_p.exists() else {}
    density_p = density_labels_path(location)
    density = json.loads(density_p.read_text(encoding="utf-8")) if density_p.exists() else {}

    img_dir = images_dir(location)
    total_imported_frames = 0
    total_skipped = 0
    total_density = 0
    for dataset_path in dataset_files:
        parsed = load_dataset_csv(dataset_path)
        logger.info("%s: %d frame box_confirmed=TRUE", dataset_path.name, len(parsed))
        for frame, entry in parsed.items():
            if not (img_dir / frame).exists():
                logger.info(
                    "[bỏ qua] Thiếu ảnh gốc %s — thêm ảnh vào đó rồi chạy lại import để nhập frame này.",
                    img_dir / frame,
                )
                total_skipped += 1
                continue
            existing[frame] = entry["boxes"]
            status[frame] = True
            total_imported_frames += 1
            if entry["label_id"] is not None:
                density[frame] = entry["label_id"]
                total_density += 1

    if total_skipped:
        logger.warning("Đã bỏ qua %d frame vì thiếu ảnh gốc.", total_skipped)

    write_boxes_csv(boxes_csv_path(location), existing)
    status_p.parent.mkdir(parents=True, exist_ok=True)
    status_p.write_text(json.dumps(status, ensure_ascii=False, indent=2), encoding="utf-8")
    density_p.parent.mkdir(parents=True, exist_ok=True)
    density_p.write_text(json.dumps(density, ensure_ascii=False, indent=2), encoding="utf-8")

    logger.info(
        "Đã gộp %d frame vào %s và đánh dấu Xác nhận trong %s",
        total_imported_frames, boxes_csv_path(location), status_p,
    )
    logger.info("Đã gộp %d nhãn mật độ vào %s", total_density, density_p)


def main():
    parser = argparse.ArgumentParser(description="Nhập nhãn từ file DataSet - <ngày>.csv vào pipeline train.")
    parser.add_argument("--location", default="DiaChi1")
    args = parser.parse_args()
    import_location(args.location)


if __name__ == "__main__":
    main()
