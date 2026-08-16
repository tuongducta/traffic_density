from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATA_IMAGES_DIR = PROJECT_ROOT / "DataImages"
DATA_DIR = PROJECT_ROOT / "data"
LABEL_STATUS_DIR = DATA_DIR / "label_status"
VEHICLE_BOXES_DIR = DATA_DIR / "vehicle_boxes"
MODELS_DIR = PROJECT_ROOT / "models"

DEFAULT_LOCATION = "DiaChi1"

MODELS_DIR.mkdir(parents=True, exist_ok=True)


def images_dir(location: str = DEFAULT_LOCATION) -> Path:
    return DATA_IMAGES_DIR / location


def label_status_path(location: str = DEFAULT_LOCATION) -> Path:
    return LABEL_STATUS_DIR / f"{location}.json"


def boxes_csv_path(location: str = DEFAULT_LOCATION) -> Path:
    return VEHICLE_BOXES_DIR / f"{location}.csv"


def model_path(location: str = DEFAULT_LOCATION) -> Path:
    return MODELS_DIR / f"vehicle_svm_{location}.joblib"


def training_report_path(location: str = DEFAULT_LOCATION) -> Path:
    return MODELS_DIR / f"training_report_{location}.json"


def confusion_matrix_path(location: str = DEFAULT_LOCATION) -> Path:
    return MODELS_DIR / f"confusion_matrix_{location}.png"


# ---- Trích đặc trưng: HOG trên từng patch (xe hoặc nền), đã resize về PATCH_SIZE ----
PATCH_SIZE = (64, 64)  # (width, height)
HOG_PARAMS = dict(
    orientations=9,
    pixels_per_cell=(8, 8),
    cells_per_block=(2, 2),
    block_norm="L2-Hys",
)
PCA_N_COMPONENTS = 256

# ---- Sinh patch nền (negative) tự động quanh các box xe đã gán nhãn ----
NEG_PER_POS = 1.0  # tỉ lệ số patch nền / số patch xe, tính riêng theo từng frame
NEG_MAX_IOU = 0.1  # patch nền bị loại nếu chồng lấn (IoU) với bất kỳ box xe nào > ngưỡng này
NEG_SIZE_JITTER = (0.85, 1.15)  # co giãn ngẫu nhiên kích thước box nền quanh box xe cùng frame

RANDOM_STATE = 42
