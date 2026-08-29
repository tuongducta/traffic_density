# Mật độ phương tiện giao thông

## Hình minh hoạ sau khi test (cập nhật 2026-08-27)

Model xe/nền: accuracy 0.955 (1656 frame, ~80.000 patch). Model mật độ:
accuracy 0.795, f1-macro 0.782 (1661 frame: 808 Bình thường / 524 Đông xe /
329 Kẹt xe). Vẫn còn 1 điểm yếu đã biết: false-positive trên vệt phản chiếu
ánh đèn xe ban đêm (xem ảnh dưới, cụm box quanh vùng sáng) — nguyên nhân và
hướng khắc phục (patch nền khoanh tay / sample_weight) đã tìm hiểu nhưng
chưa áp dụng triệt để vì số lượng ví dụ hiện có còn quá ít so với toàn bộ
dataset để tạo khác biệt.

Kết quả chạy `python detect.py --location DiaChi1` trên ảnh test đầu tiên
(`frame_20260801_031601_132.jpg`):

**Ảnh gốc + box xe phát hiện được + nhãn mật độ** (`outputs/detect_density/`):

![Kết quả detect + mật độ](outputs/detect_density/DiaChi1/frame_20260801_031601_132.jpg)

**Mask nhị phân dùng làm đặc trưng phân loại mật độ** (`outputs/density_masks/`):

![Mask mật độ](outputs/density_masks/DiaChi1/frame_20260801_031601_132.png)

**Confusion matrix của model xe/nền** (`models/confusion_matrix_DiaChi1.png`):

![Confusion matrix xe/nền](models/confusion_matrix_DiaChi1.png)

**Confusion matrix của model mật độ** (`models/density_confusion_matrix_DiaChi1.png`):

![Confusion matrix mật độ](models/density_confusion_matrix_DiaChi1.png)

## Diễn giải thư mục project

```
DataImages/DiaChi1/          ảnh gốc từ camera, tên file = <ngày><giờ>.jpg
                              (vd: 20260728_142103.jpg = 28/07/2026 14:21:03).
                              Đây là dữ liệu THÔ, chưa gán nhãn.

data/                         LƯU Ý (2026-08-24): các file dưới đây đã đổi
                              sang TÊN CỐ ĐỊNH, không còn theo <location> nữa
                              — dự án chỉ dùng 1 location (DiaChi1) nên bỏ hẳn
                              cách đặt tên đa-location cũ. Tham số --location
                              vẫn còn trong các CLI (để không phải sửa lại mọi
                              lệnh gọi hàm) nhưng KHÔNG ảnh hưởng tên file nữa.
  images_status/
    images_check_done.json   (trước: label_status/<location>.json) trạng thái
                              "đã gán nhãn xong" của từng frame — {tên_file:
                              true/false}. true = đã bấm "Xác nhận" trong
                              image_browser.py, khoá không cho sửa box nữa
                              (phải bấm "Đánh label lại" mới mở khoá).
  vehicle_boxes/
    label_xe.json             (trước: vehicle_boxes/<location>.json) working
                              data — {tên_file: [[x, y, w, h], ...]}, toạ độ
                              box xe theo ảnh GỐC (chưa resize), tự lưu ngay
                              mỗi lần vẽ/xoá box trong GUI.
    label_xe.csv               (trước: vehicle_boxes/<location>.csv) bản xuất
                              phẳng của file .json ở trên (cột frame,x,y,w,h,
                              1 dòng/box), sinh ra khi bấm nút "Xác nhận lưu
                              label (CSV)" — đây là input để train_svm.py xây
                              dataset.
    nen_cung.json/.csv        patch nền (label=0) khoanh TAY qua nút "Vẽ patch
                              nền" trong image_browser.py — dùng cho các vùng
                              hay bị nhận nhầm thành xe (vd vệt phản chiếu ánh
                              đèn dưới xe, quầng sáng) mà patch nền tự sinh
                              ngẫu nhiên khó rơi trúng. Không bị khoá bởi trạng
                              thái Xác nhận của frame. Cùng cấu trúc/quy trình
                              xuất CSV như label_xe (nút "Xác nhận lưu label
                              (CSV)" xuất cả 2 file cùng lúc) — train_svm.py
                              LUÔN đưa các patch này vào (không random).
  mat_do/
    mat_do_xe.json             (trước: density_labels/<location>.json) nhãn
                              mật độ cả frame — {tên_file: label_id}, label_id:
                              0=Bình thường, 1=Đông xe, 2=Kẹt xe (xem
                              DENSITY_LABEL_NAMES trong src/config.py). Sinh ra
                              từ cột label_id của file DataSet - <ngày>.csv qua
                              src/import_dataset.py — đây là input để
                              train_density.py xây dataset.
  area_/
    area_lane.json             (trước: roi/<location>.json) vùng ROI (đa giác,
                              toạ độ ảnh gốc) giới hạn khu vực cần nhận diện
                              xe/mật độ (vd chỉ mặt đường, bỏ vỉa hè/biển
                              hiệu/nhà cửa xung quanh), cộng thêm các "vùng
                              loại trừ" BÊN TRONG ROI (vd vạch kẻ đường, mũi
                              tên sơn trên mặt đường hay bị nhận nhầm thành xe)
                              — {"include": [[x,y], ...]|null, "exclude":
                              [[[x,y], ...], ...]} (0 hoặc nhiều vùng loại
                              trừ). Vẽ 1 LẦN (dùng chung mọi frame, không phải
                              vẽ lại từng ảnh) bằng nút "Vẽ ROI"/"Vẽ vùng loại
                              trừ" trong image_browser.py. Chưa vẽ gì thì mọi
                              nơi coi như không giới hạn (dùng cả ảnh). Đọc
                              được cả file cũ chỉ có "points" (từ trước khi có
                              vùng loại trừ).

models/
  vehicle_svm_DiaChi1.joblib bundle model đã train: {"scaler", "pca", "svm",
                              "patch_size", "hog_params"} — nạp bằng
                              joblib.load() để dùng lại cho suy luận.
  training_report_DiaChi1.json  accuracy/precision/recall/f1 + tham số train
                              tốt nhất của lần train gần nhất.
  confusion_matrix_DiaChi1.png  ảnh confusion matrix (nền/xe) trên tập test.
  density_svm_DiaChi1.joblib bundle model phân loại mật độ đã train: {"scaler",
                              "pca", "svm", "label_names"}.
  density_training_report_DiaChi1.json  accuracy/precision/recall/f1 (macro) +
                              tham số train tốt nhất của lần train mật độ gần nhất.
  density_confusion_matrix_DiaChi1.png  ảnh confusion matrix (bình thường/đông
                              xe/kẹt xe) trên tập test.

src/
  config.py                  đường dẫn + tham số dùng chung: kích thước patch
                              (PATCH_SIZE), tham số HOG (HOG_PARAMS), số chiều
                              PCA (PCA_N_COMPONENTS=256), tỉ lệ sinh patch nền
                              (NEG_PER_POS), ngưỡng IoU loại patch nền chồng
                              lấn box xe (NEG_MAX_IOU).
  geometry.py                hàm iou() — tính IoU giữa 2 box (x, y, w, h),
                              dùng để loại patch nền vẽ đè lên box xe.
  image_browser.py           GUI Tkinter: duyệt list ảnh, chọn ảnh làm trung
                              tâm, next/back, vẽ/xoá box xe bằng chuột, bảng
                              hiển thị toạ độ box đã vẽ, nút Xác nhận/Đánh
                              label lại, nút xuất CSV. Nguồn thật của mọi
                              file trong data/. Có thêm 2 hàng nút: "Vẽ ROI"/
                              "Xong ROI"/"Xoá ROI" (vùng bao ngoài, đa giác
                              xanh lá) và "Vẽ vùng loại trừ"/"Xong vùng loại
                              trừ"/"Xoá vùng loại trừ" (vùng cấm BÊN TRONG ROI,
                              đa giác cam, vẽ được nhiều vùng — dùng để khoanh
                              vạch kẻ đường/mũi tên hay bị nhận nhầm thành xe).
                              Click từng điểm trên canvas để vẽ đa giác (≥3
                              điểm), chuột phải xoá điểm cuối đang vẽ dở — vẽ 1
                              lần, áp dụng cho MỌI frame của location đó, lưu
                              area_/area_lane.json. Có thêm nút "Vẽ patch nền"
                              (màu xanh cyan): kéo chuột khoanh CHỦ ĐỘNG 1 vùng
                              KHÔNG phải xe nhưng dễ bị nhận nhầm (vd vệt phản
                              chiếu ánh đèn dưới xe ban đêm) — khác auto-gen
                              ngẫu nhiên, vùng này LUÔN được đưa vào train làm
                              nền (label=0). Không bị khoá bởi trạng thái Xác
                              nhận của frame, chuột phải xoá. Lưu
                              vehicle_boxes/nen_cung.json, xuất CSV cùng lúc với
                              nút "Xác nhận lưu label (CSV)".
  roi.py                     I/O + hình học cho ROI (vùng bao ngoài + vùng
                              loại trừ): load_roi/save_roi/delete_roi (đọc/ghi
                              area_/area_lane.json, dạng {"include":...,
                              "exclude":[...]}), roi_mask (mask nhị phân —
                              trong vùng include VÀ không trong bất kỳ vùng
                              exclude nào), roi_bounding_box (bao quanh vùng
                              include), box_in_roi (box có tâm thoả điều kiện
                              trên không), has_roi — dùng chung bởi
                              image_browser.py, features.py,
                              density_features.py, detect.py.
  logger.py                   setup_logger(name, location): cấu hình ROOT
                              logger, ghi ra 1 file DUY NHẤT dùng chung cho
                              MỌI script — outputs/logs/app.log.txt (mở append,
                              chạy script nào cũng chỉ nối thêm log vào cuối
                              file, không tách riêng theo tên script/location
                              nữa) + console, format "[dd/mm/YYYY HH:MM:SS]
                              [name][LEVEL]: message". FILE ghi mức DEBUG (đầy
                              đủ, kể cả log chi tiết trong từng hàm con — dễ
                              trace), CONSOLE chỉ hiện mức INFO (gọn, không
                              spam màn hình). Hạ mức log của thư viện ngoài ồn
                              (matplotlib, PIL) về WARNING để không lẫn vào
                              file. Mọi module trong src/ chỉ cần khai báo
                              `logger = logging.getLogger(__name__)` là tự
                              động ghi chung vào file/console này (nhờ cơ chế
                              propagate của logging) — %(name)s trong log hiện
                              đúng tên module (vd "src.features") nên biết
                              ngay dòng log xuất phát từ script/hàm nào dù tất
                              cả cùng nằm trong 1 file. Mỗi CLI script
                              (detect.py, train_svm.py, train_density.py,
                              import_dataset.py, clean_outputs.py) gọi
                              setup_logger("<tên script>", location) 1 lần ở
                              đầu hàm chính (tham số chỉ còn ảnh hưởng tên
                              logger trả về, không ảnh hưởng tên file nữa).
  features.py                đọc vehicle_boxes/label_xe.csv (chỉ lấy frame
                              đã Xác nhận), cắt patch xe từ mỗi box (label=1),
                              TỰ SINH patch nền ngẫu nhiên không đè lên box xe
                              (label=0) vì người dùng chỉ vẽ box xe chứ không
                              gán nhãn nền, trích đặc trưng HOG cho từng patch,
                              fit StandardScaler + PCA. Patch nền chỉ sinh
                              trong vùng ROI nếu location đã vẽ ROI (tránh học
                              nhầm nền là vỉa hè/biển hiệu); cảnh báo nếu có
                              box xe đã gán nhãn nằm ngoài ROI. Còn đọc thêm
                              vehicle_boxes/nen_cung.csv (patch nền khoanh tay,
                              xem image_browser.py) — LUÔN đưa vào (không
                              random) cho cả frame đã có box xe lẫn frame chỉ
                              có patch nền khoanh tay (không có box xe nào).
  train_svm.py                CLI train: gọi features.py xây dataset, train/
                              test split. Dataset lớn (>SVM_GRID_SEARCH_SUBSAMPLE
                              mẫu, mặc định 12000): dò tham số (C, gamma) qua
                              GridSearchCV trên 1 mẫu con ngẫu nhiên (cv=
                              SVM_GRID_SEARCH_CV, mặc định 2) cho nhanh, rồi
                              train lại model CUỐI 1 lần trên toàn bộ dữ liệu
                              với tham số tốt nhất tìm được — không mất dữ
                              liệu, chỉ đỡ tốn thời gian dò tham số (xem
                              src/config.py). Lưu model + report + confusion
                              matrix vào models/.
  import_dataset.py           CLI nhập nhãn từ file export ngoài dạng
                              "DataSet - <ngày>.csv" (cột filename, box_confirmed,
                              boxes multi-line "x=.., y=.., w=.., h=.." — nhận cả
                              dấu "," lẫn ";" giữa các trường, label_id
                              mật độ, ví dụ vehicle_boxes/DataSet - 2026-07-31.csv)
                              — gộp các dòng box_confirmed=TRUE vào
                              vehicle_boxes/label_xe.csv (ghi đè box của frame
                              trùng tên), đánh dấu Xác nhận trong
                              images_status/images_check_done.json, và gộp
                              label_id vào mat_do/mat_do_xe.json. Frame nào
                              chưa có ảnh gốc trong DataImages/<location>/ thì bị bỏ qua
                              hoàn toàn (in cảnh báo) — chạy lại lệnh này sau khi
                              bổ sung ảnh để nhập nốt.
  density_features.py         [Stage 5] với mỗi frame có nhãn mật độ: vẽ toàn bộ
                              box xe thành mask nhị phân (nền đen, box tô trắng)
                              cùng kích thước ảnh gốc, resize mask về
                              DENSITY_MASK_GRID (=gộp trung bình theo ô lưới nhờ
                              cv2.INTER_AREA) rồi thêm tỉ lệ diện tích bị che làm
                              đặc trưng — dùng chung StandardScaler/PCA với
                              features.py (fit_scaler_pca/transform_scaler_pca).
                              Nếu location đã vẽ ROI: mask bị cắt về đúng
                              bounding box của ROI trước khi resize, và tỉ lệ
                              diện tích bị che tính trên diện tích ROI (không
                              phải cả ảnh) — tránh bị pha loãng bởi vùng ngoài.
  train_density.py            CLI train: gọi density_features.py xây dataset,
                              train/test split (test_size = số lớp khi dữ liệu
                              còn ít, để stratify không vỡ), GridSearchCV SVM
                              (kernel rbf, 3 lớp: Bình thường/Đông xe/Kẹt xe),
                              lưu model + report + confusion matrix vào models/.
                              Báo lỗi rõ ràng nếu thiếu ≥3 frame/lớp mật độ.
  detect.py                   CLI test: quét sliding-window trên ảnh chưa từng
                              train (test_images/<location>/) bằng model
                              vehicle_svm — chỉ quét trong vùng ROI, bỏ qua cả
                              vùng loại trừ nếu có (tránh nhận nhầm vỉa hè/biển
                              hiệu/nhà cửa NGOÀI ROI lẫn vạch kẻ đường/mũi tên
                              BÊN TRONG ROI), vẽ viền ROI (xanh lá) + viền vùng
                              loại trừ (cam) lên ảnh output để kiểm tra trực
                              quan. Ghi thêm chỉ số mật độ dạng số (occupancy
                              ratio, 0..1) vào log và cột occupancy_ratio của
                              bảng tổng hợp, không chỉ nhãn phân loại — vẽ box
                              phát hiện được lên ảnh (lưu
                              outputs/detect_test/<location>/). Đồng thời vẽ
                              mask nhị phân từ các box đó (giống hệt
                              density_features.build_occupancy_mask) và phân
                              loại mật độ bằng model density_svm nếu đã có (lưu
                              outputs/density_masks/<location>/*.png, in kèm
                              nhãn mật độ trên ảnh); nếu chưa train model mật độ
                              thì vẫn vẽ mask nhưng ghi "chưa có model mật độ".
                              Còn lưu thêm outputs/detect_density/<location>/ —
                              ảnh gốc có cả box xe LẪN dòng chữ mật độ trên cùng
                              1 ảnh (khác 2 loại ảnh trên: box riêng, mask riêng).
                              Mọi dòng chữ nhãn (số xe, mật độ) vẽ nền trắng chữ
                              xanh dương, neo góc trên PHẢI ảnh để không đè lên
                              timestamp gốc của camera (thường ở góc trên trái).
                              Lưu bảng tổng hợp (frame, n_detected,
                              density_label) vào
                              outputs/detect_test/<location>_summary.csv. Ghi
                              log ra outputs/logs/app.log.txt (file DÙNG CHUNG
                              cho mọi script, đồng thời in console) — format
                              "[dd/mm/YYYY HH:MM:SS][src.detect][LEVEL]: message".
  clean_outputs.py             class DetectOutputCleaner: xoá toàn bộ output
                              detect.py sinh ra cho 1 location (2 loại ảnh, ảnh
                              gộp, bảng tổng hợp) chỉ bằng 1 lệnh — khỏi phải tự
                              vào từng thư mục outputs/ xoá tay. KHÔNG đụng tới
                              outputs/logs/app.log.txt (file log dùng chung cho
                              mọi script, xoá ở đây sẽ mất lịch sử log của cả
                              train_svm/train_density/import_dataset). Chạy lại
                              nhiều lần không lỗi (bỏ qua mục đã xoá).

outputs/
  detect_test/<location>/     ảnh test đã vẽ box xe phát hiện được (từ detect.py).
  density_masks/<location>/   ảnh mask nhị phân (nền đen, box xe tô trắng) +
                              nhãn mật độ, PNG (không nén mất dữ liệu để mask
                              giữ đúng 2 màu, JPEG sẽ làm nhoè viền) — từ
                              detect.py.
  detect_density/<location>/  ảnh gốc + box xe + dòng chữ mật độ gộp chung 1
                              ảnh — từ detect.py.
  logs/                       app.log.txt — 1 file DUY NHẤT dùng chung cho MỌI
                              script CLI (detect.py, train_svm.py,
                              train_density.py, import_dataset.py,
                              clean_outputs.py), xem src/logger.py. Mỗi lần
                              chạy script chỉ nối thêm log vào cuối file, phân
                              biệt nguồn gốc dòng log bằng %(name)s (vd
                              "src.detect", "src.train_svm").

image_browser.py, detect.py,
train_svm.py, train_density.py,
import_dataset.py, clean_outputs.py
(ở gốc)                      launcher ngắn gọn — mỗi file chỉ gọi main() của
                              module cùng tên trong src/, để chạy được bằng vd
                              `python train_svm.py --location DiaChi1` thay vì
                              `python -m src.train_svm --location DiaChi1`.

.venv/                       môi trường Python đã cài sẵn (cv2, numpy, pandas,
                              scikit-learn, scikit-image, joblib, matplotlib,
                              Pillow) — không commit vào git.
```

### 1. Đánh label phương tiện

```bash
python image_browser.py --location DiaChi1
```

Nên vẽ **ROI** trước (nút "Vẽ ROI" — click từng điểm quanh khu vực đường thật,
bấm "Xong ROI" khi đủ ≥3 điểm, chuột phải xoá điểm cuối nếu vẽ nhầm). Nếu bên
trong ROI còn vạch kẻ đường/mũi tên sơn trên mặt đường hay bị nhận nhầm thành
xe, khoanh thêm **vùng loại trừ** (nút "Vẽ vùng loại trừ" — vẽ tương tự, có
thể vẽ nhiều vùng cho từng vạch/mũi tên riêng biệt). Chỉ cần vẽ 1 lần cho cả
location, áp dụng cho mọi frame — giúp train + detect không bị nhiễu bởi vỉa
hè/biển hiệu/nhà cửa ngoài ROI lẫn vạch kẻ/mũi tên bên trong ROI.

Nếu thấy `detect.py` nhận nhầm 1 vùng cụ thể nào đó thành xe (vd vệt phản
chiếu ánh đèn dưới xe ban đêm) mà không phải do vạch kẻ/mũi tên cố định (nên
không dùng "vùng loại trừ" được), dùng nút **"Vẽ patch nền"** (màu cyan) —
kéo chuột khoanh đúng vùng đó trên (các) frame liên quan, đánh dấu label=0
chủ động. Lưu ý: cần khoanh **nhiều ví dụ** (thử nghiệm với 16 patch/11 frame
cho thấy chưa đủ để thay đổi kết quả — số lượng nhỏ bị pha loãng giữa hàng
chục nghìn patch nền tự sinh khác) mới có tác dụng rõ rệt.

### 2. Nhập nhãn từ file DataSet export ngoài (tuỳ chọn)

```bash
python import_dataset.py --location DiaChi1
```

Quét mọi file `data/vehicle_boxes/DataSet*.csv`, gộp các frame box_confirmed=TRUE
vào `vehicle_boxes/label_xe.csv` + đánh dấu Xác nhận trong
`images_status/images_check_done.json`, đồng thời gộp nhãn mật độ (cột `label_id`)
vào `mat_do/mat_do_xe.json`. Frame chưa có ảnh gốc trong `DataImages/DiaChi1/`
sẽ bị bỏ qua hoàn toàn kèm cảnh báo.

### 3. Train model phân loại xe/nền (patch)

```bash
python train_svm.py --location DiaChi1
```

Để chạy đầy đủ baseline → 2 vòng hard-negative mining → retrain cuối:

```bash
python improve_vehicle_model.py --location DiaChi1 --rounds 2
```

Training dùng **grouped split theo frame** nên patch cùng một frame không còn rơi
vào cả train và holdout. Metric patch trong `training_report_*.json` chỉ dùng để
chẩn đoán; không thay thế metric detection trên ảnh độc lập.

Nếu có frame đã xác nhận hoàn toàn không chứa xe, tạo
`data/vehicle_boxes/background_frames.csv` theo mẫu cùng tên `_template.csv`.
Không tự đưa frame chưa gán nhãn vào danh sách này.

Trên máy Linux/Google Colab có NVIDIA GPU và đã cài RAPIDS cuML, thêm `--gpu`
để tăng tốc StandardScaler, PCA, GridSearchCV và SVM bằng `cuml.accel`:

```bash
python train_svm.py --location DiaChi1 --gpu
python train_density.py --location DiaChi1 --gpu
python detect.py --location DiaChi1 --gpu
```

HOG và thao tác đọc/resize ảnh của OpenCV vẫn chạy trên CPU, nên GPU có thể
nhàn trong giai đoạn dựng dataset. Không thêm `--gpu` thì toàn bộ pipeline giữ
nguyên backend scikit-learn CPU.

### Benchmark detection độc lập

Chuẩn bị 100–200 ảnh mới trong `benchmark_images/<location>/` và tạo
`data/evaluation/benchmark.csv` theo mẫu `data/evaluation/benchmark_template.csv`:

```csv
frame,x,y,w,h,condition,split
frame_day_001.jpg,120,80,30,42,day,validation
frame_night_001.jpg,200,100,35,48,night,test
```

Mỗi box là một dòng. Với frame không có xe, vẫn tạo một dòng có `frame`,
`condition`, `split` và để trống `x,y,w,h`. Ảnh benchmark không được chép vào
`DataImages/` hoặc dùng để hard-negative mining.

```bash
python evaluate_detection.py --location DiaChi1 \
  --images-dir benchmark_images/DiaChi1 \
  --annotations data/evaluation/benchmark.csv \
  --split validation --tune

python evaluate_detection.py --location DiaChi1 \
  --images-dir benchmark_images/DiaChi1 \
  --annotations data/evaluation/benchmark.csv \
  --split test
```

Validation chọn threshold cân bằng F1 và ghi threshold vào model bundle. Test
không tune lại. Kết quả gồm Precision, Recall, F1, AP@IoU=0.5, count MAE, báo
cáo riêng ngày/đêm, predictions CSV và failure gallery trong
`outputs/evaluation/<location>/<split>/`.
Chạy xong thì nó lưu model vào thư mục này:  `models/vehicle_svm_DiaChi1.joblib`.

### 4. Train model phân loại mật độ (bình thường/đông xe/kẹt xe)

```bash
python train_density.py --location DiaChi1
```

Cần mỗi lớp mật độ (Bình thường/Đông xe/Kẹt xe) có ít nhất 3 frame đã nhập qua
bước 2, nếu không sẽ báo lỗi rõ ràng thiếu bao nhiêu. Chạy xong lưu model vào
`models/density_svm_DiaChi1.joblib`.

### 5. Test/detect: vẽ box xe + mask mật độ trên ảnh chưa train

```bash
python detect.py --location DiaChi1
```

Quét `test_images/DiaChi1/`, vẽ box xe phát hiện được vào
`outputs/detect_test/DiaChi1/`, vẽ mask trắng/đen của các box đó và phân loại
mật độ (nếu đã train ở bước 4) vào `outputs/density_masks/DiaChi1/`, và vẽ ảnh
gộp (box xe + chữ mật độ trên cùng 1 ảnh) vào `outputs/detect_density/DiaChi1/`.
Bảng tổng hợp `outputs/detect_test/DiaChi1_summary.csv` có thêm cột
`occupancy_ratio` (chỉ số mật độ dạng số 0..1, không chỉ nhãn phân loại). Log
ghi vào `outputs/logs/app.log.txt` (dùng chung cho mọi script CLI).

### 6. Dọn output test cũ trước khi test lại (tuỳ chọn)

```bash
python clean_outputs.py --location DiaChi1
```

Xoá sạch output của bước 5 cho location đó (2 loại ảnh, ảnh gộp, bảng tổng
hợp, log) — dùng khi thay bộ ảnh mới vào `test_images/DiaChi1/` và muốn chạy
lại bước 5 từ đầu, không lẫn output cũ.
