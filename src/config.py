from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATA_IMAGES_DIR = PROJECT_ROOT / "DataImages"
TEST_IMAGES_DIR = PROJECT_ROOT / "test_images"
DATA_DIR = PROJECT_ROOT / "data"
IMAGES_STATUS_DIR = DATA_DIR / "images_status"
VEHICLE_BOXES_DIR = DATA_DIR / "vehicle_boxes"
MAT_DO_DIR = DATA_DIR / "mat_do"
AREA_DIR = DATA_DIR / "area_"
MODELS_DIR = PROJECT_ROOT / "models"
OUTPUTS_DIR = PROJECT_ROOT / "outputs"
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
NEG_PER_POS = 1.0  # tỉ lệ số patch nền / số patch xe, tính riêng theo từng frame
NEG_MAX_IOU = 0.1  # patch nền bị loại nếu chồng lấn (IoU) với bất kỳ box xe nào > ngưỡng này
NEG_SIZE_JITTER = (0.85, 1.15)  # co giãn ngẫu nhiên kích thước box nền quanh box xe cùng frame

# Patch nền khoanh tay (nen_cung.csv, xem image_browser.py) chỉ chiếm ~0.1% tổng số
# patch train (vd 100/98000) nên bị pha loãng gần như vô nghĩa nếu SVC coi mọi patch
# nền như nhau — trọng số này nhân thêm vào riêng các patch đó lúc fit() để SVM phạt
# nặng hơn nếu phân loại sai chúng, thử nghiệm 2026-08-29 sau khi thấy patch nền
# ngẫu nhiên + class_weight="balanced" không đủ sửa lỗi nhận nhầm quầng sáng đèn pha
# ban đêm (xem project memory). Tăng/giảm giá trị này để dò xem ảnh hưởng thế nào.
HARD_NEG_SAMPLE_WEIGHT = 30.0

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
NMS_IOU_THRESHOLD = 0.2  # gộp các box trùng nhau nhiều (IoU > ngưỡng) về 1 box điểm cao nhất
# WINDOW_SIZES quét nhiều tỉ lệ khác nhau nên 1 khung nhỏ có thể nằm gần trọn bên trong 1
# khung to hơn của CÙNG 1 xe mà IoU vẫn thấp (vì diện tích 2 khung chênh lệch nhiều) — NMS
# theo IoU thuần không loại được, gây "khung bị chèn vào khung đã nhận diện" (2 box cho 1
# xe). Thêm điều kiện containment: loại khung nếu phần giao / diện tích khung NHỎ HƠN vượt
# ngưỡng này, dù IoU thấp (xem containment_ratio trong src/geometry.py).
# NMS_IOU_THRESHOLD hạ từ 0.3 xuống 0.2 và NMS_CONTAINMENT_THRESHOLD từ 0.7 xuống 0.55
# (2026-08-29) sau khi thấy nhiều cặp box của CÙNG 1 xe (do quét nhiều tỉ lệ/vị trí cửa sổ
# khác nhau) có IoU/containment nằm sát dưới ngưỡng cũ (vd IoU=0.278, containment=0.637)
# nên không bị gộp — kiểm chứng trên nhiều ảnh: box trùng giảm rõ (vd 27->24, 21->18) mà
# không làm mất xe ở ảnh kẹt xe có nhiều xe sát nhau thật (23->23, không đổi).
NMS_CONTAINMENT_THRESHOLD = 0.55
