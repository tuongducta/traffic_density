"""Dọn dẹp output do detect.py sinh ra cho 1 location (ảnh box xe, mask mật độ,
ảnh gộp box+mật độ, bảng tổng hợp) — dùng khi muốn chạy test lại với bộ ảnh
test_images/<location>/ mới mà không phải tự vào từng thư mục outputs/ xoá tay.
KHÔNG đụng tới outputs/logs/app.log.txt — file log này dùng chung cho mọi script.

Chạy:
    python clean_outputs.py --location DiaChi1
"""

import argparse
import logging
import shutil

from src.config import (
    DETECT_OUTPUT_DIR,
    density_mask_output_dir,
    detect_density_output_dir,
    detect_output_dir,
)
from src.logger import setup_logger

logger = logging.getLogger(__name__)


class DetectOutputCleaner:
    """Xoá các thư mục/file output mà detect.py sinh ra cho 1 location."""

    def __init__(self, location: str):
        self.location = location

    def _targets(self) -> dict:
        return {
            "ảnh box xe": detect_output_dir(self.location),
            "mask mật độ": density_mask_output_dir(self.location),
            "ảnh box xe + mật độ": detect_density_output_dir(self.location),
            "bảng tổng hợp": DETECT_OUTPUT_DIR / f"{self.location}_summary.csv",
            # KHÔNG xoá log ở đây: từ khi log dùng chung 1 file cho mọi script
            # (xem src/logger.py), xoá nó ở đây sẽ xoá luôn lịch sử log của
            # train_svm/train_density/import_dataset chứ không chỉ của detect.py.
        }

    def clean(self) -> list[str]:
        """Xoá các mục còn tồn tại, trả về danh sách mô tả những gì đã xoá."""
        removed = []
        for label, path in self._targets().items():
            if path.is_dir():
                shutil.rmtree(path)
                removed.append(f"{label}: {path}")
                logger.debug("Đã xoá thư mục %s (%s)", path, label)
            elif path.is_file():
                path.unlink()
                removed.append(f"{label}: {path}")
                logger.debug("Đã xoá file %s (%s)", path, label)
        return removed


def main():
    parser = argparse.ArgumentParser(description="Xoá output cũ của detect.py cho 1 location.")
    parser.add_argument("--location", default="DiaChi1")
    args = parser.parse_args()

    setup_logger("clean_outputs", args.location)
    removed = DetectOutputCleaner(args.location).clean()
    if not removed:
        logger.info("Không có output nào để xoá cho location '%s'.", args.location)
        return

    logger.info("Đã xoá %d mục:", len(removed))
    for item in removed:
        logger.info("  - %s", item)


if __name__ == "__main__":
    main()
