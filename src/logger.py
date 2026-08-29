"""Logging dùng chung cho các script CLI của project — TẤT CẢ script (detect,
train_svm, train_density, import_dataset, clean_outputs, ...) ghi chung vào 1 file
duy nhất outputs/logs/app.log.txt (nối tiếp, không tách riêng theo tên script hay
địa điểm), đồng thời in ra console, format:
"[dd/mm/YYYY HH:MM:SS][name][LEVEL]: message".

setup_logger() cấu hình ROOT logger (không phải 1 logger tên riêng) — nhờ vậy MỌI
module chỉ cần khai báo `logger = logging.getLogger(__name__)` ở đầu file là tự
động ghi chung vào cùng file/console này (cơ chế propagate mặc định của logging),
không cần mỗi module tự setup handler riêng. %(name)s trong log sẽ hiện đúng tên
module (vd "src.detect", "src.features") — dễ trace log xuất phát từ script/hàm nào
dù tất cả cùng nằm trong 1 file.

Dùng:
    # ở CLI entry point (main()/run()/train()), gọi 1 LẦN đầu tiên:
    from src.logger import setup_logger
    setup_logger("detect", location)

    # ở MỌI module khác (kể cả các hàm được gọi từ module đó), chỉ cần:
    import logging
    logger = logging.getLogger(__name__)
    logger.info("...")
"""

import logging

from src.config import log_path

# Thư viện ngoài rất ồn ở mức DEBUG (vd matplotlib quét font lúc import) — hạ về
# WARNING để không spam file log, chỉ log chi tiết (DEBUG) cho code của project (src.*).
_NOISY_THIRD_PARTY_LOGGERS = ["matplotlib", "PIL"]


def setup_logger(name: str, location: str) -> logging.Logger:
    """Cấu hình root logger: FILE ghi mức DEBUG (đầy đủ, kể cả log chi tiết trong các
    hàm con — để trace được hết khi cần), CONSOLE chỉ hiện mức INFO (gọn, không spam
    màn hình). FILE là 1 file DUY NHẤT dùng chung cho mọi script (outputs/logs/app.log.txt),
    mở ở chế độ append nên chạy script nào cũng chỉ NỐI thêm log vào cuối file, không
    ghi đè. Gọi 1 lần ở đầu mỗi script CLI (name = tên script, vd "detect", "train_svm"
    — chỉ còn dùng để trả về logger tên đó, không ảnh hưởng tên file). Gọi lại nhiều
    lần không bị nhân đôi dòng log."""
    path = log_path(name, location)
    path.parent.mkdir(parents=True, exist_ok=True)

    formatter = logging.Formatter(
        fmt="[%(asctime)s][%(name)s][%(levelname)s]: %(message)s",
        datefmt="%d/%m/%Y %H:%M:%S",
    )

    root = logging.getLogger()
    root.setLevel(logging.DEBUG)
    root.handlers.clear()  # tránh nhân đôi handler nếu gọi lại nhiều lần trong 1 process

    file_handler = logging.FileHandler(path, encoding="utf-8")
    file_handler.setLevel(logging.DEBUG)
    file_handler.setFormatter(formatter)
    root.addHandler(file_handler)

    console_handler = logging.StreamHandler()
    console_handler.setLevel(logging.INFO)
    console_handler.setFormatter(formatter)
    root.addHandler(console_handler)

    for noisy_name in _NOISY_THIRD_PARTY_LOGGERS:
        logging.getLogger(noisy_name).setLevel(logging.WARNING)

    return logging.getLogger(name)
