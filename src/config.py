from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent

# Pillow dùng font Unicode để vẽ nhãn tiếng Việt lên ảnh detect. Ưu tiên font
# đặt trong project nếu sau này cần đóng gói, rồi mới dùng font hệ thống phổ biến
# trên Google Colab/Linux và macOS.
LABEL_FONT_CANDIDATES = (
    PROJECT_ROOT / "assets" / "fonts" / "DejaVuSans.ttf",
    Path("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"),
    Path("/System/Library/Fonts/Supplemental/Arial Unicode.ttf"),
    Path("/System/Library/Fonts/Supplemental/Arial.ttf"),
)

DATA_IMAGES_DIR = PROJECT_ROOT / "DataImages"
TEST_IMAGES_DIR = PROJECT_ROOT / "test_images"
DATA_DIR = PROJECT_ROOT / "data"
IMAGES_STATUS_DIR = DATA_DIR / "images_status"
VEHICLE_BOXES_DIR = DATA_DIR / "vehicle_boxes"
MAT_DO_DIR = DATA_DIR / "mat_do"
AREA_DIR = DATA_DIR / "area_"
MODELS_DIR = PROJECT_ROOT / "models"
OUTPUTS_DIR = PROJECT_ROOT / "outputs"
EVALUATION_OUTPUT_DIR = OUTPUTS_DIR / "evaluation"
DETECT_OUTPUT_DIR = OUTPUTS_DIR / "detect_test"
DENSITY_MASK_OUTPUT_DIR = OUTPUTS_DIR / "density_masks"
DETECT_DENSITY_OUTPUT_DIR = OUTPUTS_DIR / "detect_density"
LOG_DIR = OUTPUTS_DIR / "logs"

DEFAULT_LOCATION = "DiaChi1"

MODELS_DIR.mkdir(parents=True, exist_ok=True)


def images_dir(location: str = DEFAULT_LOCATION) -> Path:
    return DATA_IMAGES_DIR / location


def test_images_dir(location: str = DEFAULT_LOCATION) -> Path:
    return TEST_IMAGES_DIR / location


def test_images_processed_dir(location: str = DEFAULT_LOCATION) -> Path:
    # Ảnh input đã detect xong được chuyển vào đây (xem detect.py --move-processed)
    # để chạy lại detect.py không bị quét trùng ảnh đã xử lý.
    return TEST_IMAGES_DIR / f"{location}_processed"


def detect_output_dir(location: str = DEFAULT_LOCATION) -> Path:
    return DETECT_OUTPUT_DIR / location


def density_mask_output_dir(location: str = DEFAULT_LOCATION) -> Path:
    return DENSITY_MASK_OUTPUT_DIR / location


def detect_density_output_dir(location: str = DEFAULT_LOCATION) -> Path:
    return DETECT_DENSITY_OUTPUT_DIR / location


def log_path(name: str = "", location: str = DEFAULT_LOCATION) -> Path:
    # name/location giữ lại trong chữ ký hàm để không phải sửa mọi nơi gọi hàm này,
    # nhưng KHÔNG dùng để đặt tên file nữa — mọi script CLI ghi chung 1 file log.
    return LOG_DIR / "app.log.txt"


def label_status_path(location: str = DEFAULT_LOCATION) -> Path:
    # location giữ lại trong chữ ký hàm để không phải sửa mọi nơi gọi hàm này,
    # nhưng KHÔNG dùng để đặt tên file nữa — dự án chỉ có 1 bộ file cố định.
    return IMAGES_STATUS_DIR / "images_check_done.json"


def boxes_csv_path(location: str = DEFAULT_LOCATION) -> Path:
    return VEHICLE_BOXES_DIR / "label_xe.csv"


def boxes_json_path(location: str = DEFAULT_LOCATION) -> Path:
    return VEHICLE_BOXES_DIR / "label_xe.json"


def hard_negative_json_path(location: str = DEFAULT_LOCATION) -> Path:
    return VEHICLE_BOXES_DIR / "nen_cung.json"


def hard_negative_csv_path(location: str = DEFAULT_LOCATION) -> Path:
    return VEHICLE_BOXES_DIR / "nen_cung.csv"


def background_frames_csv_path(location: str = DEFAULT_LOCATION) -> Path:
    return VEHICLE_BOXES_DIR / "background_frames.csv"


def density_labels_path(location: str = DEFAULT_LOCATION) -> Path:
    return MAT_DO_DIR / "mat_do_xe.json"


def roi_path(location: str = DEFAULT_LOCATION) -> Path:
    return AREA_DIR / "area_lane.json"


def density_model_path(location: str = DEFAULT_LOCATION) -> Path:
    return MODELS_DIR / f"density_svm_{location}.joblib"


def density_training_report_path(location: str = DEFAULT_LOCATION) -> Path:
    return MODELS_DIR / f"density_training_report_{location}.json"


def density_confusion_matrix_path(location: str = DEFAULT_LOCATION) -> Path:
    return MODELS_DIR / f"density_confusion_matrix_{location}.png"


def model_path(location: str = DEFAULT_LOCATION) -> Path:
    return MODELS_DIR / f"vehicle_svm_{location}.joblib"


def training_report_path(location: str = DEFAULT_LOCATION) -> Path:
    return MODELS_DIR / f"training_report_{location}.json"


def confusion_matrix_path(location: str = DEFAULT_LOCATION) -> Path:
    return MODELS_DIR / f"confusion_matrix_{location}.png"


def evaluation_output_dir(location: str = DEFAULT_LOCATION) -> Path:
    return EVALUATION_OUTPUT_DIR / location


# ---- Trích đặc trưng: HOG trên từng patch (xe hoặc nền), đã resize về PATCH_SIZE ----
PATCH_SIZE = (64, 64)  # (width, height)
HOG_PARAMS = dict(
    orientations=9,
    pixels_per_cell=(8, 8),
    cells_per_block=(2, 2),
    block_norm="L2-Hys",
)
PCA_N_COMPONENTS = 128  # đổi từ 256 (2026-08-27): accuracy giảm ~0.3% (0.955->0.952)
# nhưng train nhanh gấp ~2.1 lần (đo trên 63763 mẫu: 1354s -> 639s) — đánh đổi hợp lý.

# ---- GridSearchCV (train_svm.py) trên dataset lớn rất chậm (RBF-SVM ~O(n^2)-O(n^3)
# theo số mẫu). Chỉ dò tham số (C, gamma) trên 1 mẫu con ngẫu nhiên tối đa
# SVM_GRID_SEARCH_SUBSAMPLE dòng (giữ tỉ lệ xe/nền), với SVM_GRID_SEARCH_CV fold —
# model CUỐI vẫn train lại 1 lần trên TOÀN BỘ dữ liệu train với tham số tốt nhất tìm
# được, nên không mất dữ liệu, chỉ đỡ tốn thời gian ở bước dò tham số. ----
SVM_GRID_SEARCH_SUBSAMPLE = 12000
SVM_GRID_SEARCH_CV = 2

# ---- Sinh patch nền (negative) tự động quanh các box xe đã gán nhãn ----
NEG_PER_POS = 2.0  # nhiều nền hơn để giảm false-positive khi quét sliding-window
NEG_MAX_IOU = 0.1  # patch nền bị loại nếu chồng lấn (IoU) với bất kỳ box xe nào > ngưỡng này
NEG_SIZE_JITTER = (0.85, 1.15)  # co giãn ngẫu nhiên kích thước box nền quanh box xe cùng frame
POS_AUGMENTATIONS_PER_PATCH = 1
POS_AUGMENTATION_RATE = 0.25  # tránh làm dataset RBF-SVM phình gấp đôi
MIN_ANNOTATION_SIZE = 5
GROUP_HOLDOUT_SIZE = 0.2
HARD_NEGATIVE_ROUNDS = 2
HARD_NEGATIVE_MAX_FRAMES = 250
HARD_NEGATIVE_PER_FRAME = 5
HARD_NEGATIVE_SCORE_THRESHOLD = 0.0
BACKGROUND_NEGATIVES_PER_FRAME = 20

RANDOM_STATE = 42

# ---- Stage 5: phân loại mật độ (bình thường/đông xe/kẹt xe) từ mask nhị phân
# (nền đen, box xe tô trắng) của cả frame, nhãn lấy từ cột label_id của file
# DataSet - <ngày>.csv (xem src/import_dataset.py). ----
DENSITY_LABEL_NAMES = {0: "Bình thường", 1: "Đông xe", 2: "Kẹt xe"}
DENSITY_MASK_GRID = (16, 16)  # kích thước mask sau khi resize, dùng làm đặc trưng
DENSITY_PCA_N_COMPONENTS = 32

# ---- Stage 4: quét sliding-window để tự phát hiện xe trên cả khung hình ----
# Kích thước cửa sổ (w, h) lấy theo percentile 10/25/50/75/90/99 (trong ROI), tính
# từ phân bố box xe thật trong data/vehicle_boxes/DiaChi1.csv — cập nhật 2026-08-23
# sau khi dữ liệu tăng lên 574 box trong ROI (trước đó chỉ tính từ 3 box, quá cũ:
# cỡ lớn nhất chỉ 100x65 trong khi xe/xe máy gần camera thực tế cao tới 184px và
# CAO hơn RỘNG — bỏ sót gần hết xe lớn/gần camera vì không cửa sổ nào đủ lớn/đúng
# tỉ lệ để bắt được). Cần tính lại theo chu kỳ khi label thêm nhiều dữ liệu mới
# (xem hướng dẫn trong README.md).
WINDOW_SIZES = [(9, 16), (13, 22), (19, 31), (27, 42), (46, 54), (82, 94)]
WINDOW_STRIDE_RATIO = 0.5  # bước trượt = tỉ lệ này * chiều rộng cửa sổ (tối thiểu 8px)
SVM_SCORE_THRESHOLD = 0.6  # decision_function > ngưỡng này mới coi là "xe" (0 = biên phân loại)
NMS_IOU_THRESHOLD = 0.3  # gộp các box trùng nhau nhiều (IoU > ngưỡng) về 1 box điểm cao nhất
NMS_IOM_THRESHOLD = 0.7  # intersection / diện tích box nhỏ hơn — bắt box lồng nhau khác scale
NMS_CENTER_DISTANCE_RATIO = 0.35  # tâm gần nhau so với cạnh nhỏ nhất -> cùng một phương tiện
