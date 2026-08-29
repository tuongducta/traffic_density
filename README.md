# Mật độ phương tiện giao thông

## Khởi chạy nhanh

### 1. Chuẩn bị môi trường Python

Trên macOS nên dùng Python 3.11 của Homebrew cùng Tk 8.6. Không dùng Python
3.9 đi kèm Xcode vì Tk 8.5 có thể làm giao diện `image_browser.py` bị crash.

```bash
brew install python@3.11 python-tk@3.11

cd /Users/thangtran/Workplace/master_s_degree/traffic_density
/opt/homebrew/bin/python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Kiểm tra môi trường:

```bash
python --version
python -c "import tkinter as tk; print('Tk:', tk.TkVersion)"
python -m compileall src image_browser.py import_dataset.py train_svm.py train_density.py detect.py clean_outputs.py
```

Mỗi lần mở Terminal mới, cần vào project và kích hoạt lại môi trường:

```bash
cd /Users/thangtran/Workplace/master_s_degree/traffic_density
source .venv/bin/activate
```

## Chép dữ liệu vào project

Dự án hiện chỉ đọc ảnh có phần mở rộng **`.jpg`**. Tên ảnh phải là duy nhất vì
tên file được dùng làm khoá liên kết ảnh với box, trạng thái xác nhận và nhãn
mật độ.

> **Quan trọng:** Git không lưu các file JPG (`.gitignore` có `*.jpg`). Sau khi
> clone/pull code, `DataImages/DiaChi1/` chỉ có thể chứa file giữ chỗ `text`;
> phải chép lại ảnh từ nguồn dữ liệu ngoài nếu muốn import nhãn hoặc train lại.
> Các file label và model `.joblib` vẫn có trong repository.

Có hai cách chạy:

- **Chỉ dùng model có sẵn để detect:** không cần ảnh train; chỉ cần chép ảnh mới
  vào `test_images/DiaChi1/` rồi chạy `detect.py`.
- **Train lại model:** phải chép ảnh gốc vào `DataImages/DiaChi1/`; tên ảnh phải
  khớp chính xác với `filename` trong các file `DataSet*.csv`/label.

### Ảnh dùng để gán nhãn và train

Chép ảnh train vào:

```text
DataImages/DiaChi1/
```

Ví dụ chép toàn bộ JPG từ một thư mục ngoài project:

```bash
mkdir -p DataImages/DiaChi1
cp -n /duong-dan-den-du-lieu-train/*.jpg DataImages/DiaChi1/
```

Có thể chép thêm ảnh vào thư mục này rồi mở lại GUI. Không xoá hoặc đổi tên ảnh
đã gán nhãn, nếu không các bản ghi trong `data/` sẽ không còn khớp với ảnh.

Kiểm tra đã chép được bao nhiêu ảnh:

```bash
find DataImages/DiaChi1 -maxdepth 1 -type f -name '*.jpg' | wc -l
```

Nếu kết quả là `0`, chưa thể import label hoặc train lại model.

Sau khi chép ảnh, mở giao diện:

```bash
python image_browser.py --location DiaChi1
```

Trong GUI:

1. Vẽ ROI dùng chung cho camera nếu chưa có.
2. Vẽ box quanh từng xe; có thể dùng **Vẽ patch nền** cho vùng thường bị nhận
   nhầm là xe.
3. Bấm **Xác nhận** cho từng frame hoàn tất.
4. Bấm **Xác nhận lưu label (CSV)** trước khi train.

### Nhập ảnh và nhãn từ file DataSet export

Nếu đã có file `DataSet - <ngày>.csv`, cần chép **cả ảnh gốc lẫn CSV**:

```bash
mkdir -p DataImages/DiaChi1 data/vehicle_boxes
cp -n /duong-dan-den-anh/*.jpg DataImages/DiaChi1/
cp "/duong-dan-den-csv/DataSet - 2026-08-01.csv" data/vehicle_boxes/
python import_dataset.py --location DiaChi1
```

CSV cần có các cột chính:

```text
filename,box_confirmed,boxes,label_id
```

- Chỉ dòng có `box_confirmed=TRUE` được nhập.
- `filename` phải trùng chính xác với tên ảnh trong `DataImages/DiaChi1/`.
- `boxes` chứa một hoặc nhiều dòng dạng `x=231; y=167; w=41; h=55` (dấu
  phẩy cũng được hỗ trợ).
- `label_id`: `0=Bình thường`, `1=Đông xe`, `2=Kẹt xe`.
- Frame thiếu ảnh gốc sẽ bị bỏ qua; chép ảnh còn thiếu rồi chạy lại lệnh import.
- Nếu frame đã tồn tại, box và nhãn của frame đó được cập nhật theo CSV mới;
  các frame khác được giữ nguyên.
- Lệnh import quét **tất cả** file khớp `data/vehicle_boxes/DataSet*.csv`, không
  chỉ file vừa chép vào.

Sau import, nên mở GUI để kiểm tra trực quan box/ROI trước khi train.

### Ảnh chỉ dùng để test/detect

Chép ảnh chưa từng dùng để train vào thư mục riêng:

```bash
mkdir -p test_images/DiaChi1
cp -n /duong-dan-den-du-lieu-test/*.jpg test_images/DiaChi1/
```

Không chép cùng một frame vào cả `DataImages/DiaChi1/` và
`test_images/DiaChi1/`; nếu trùng dữ liệu, kết quả test sẽ không phản ánh khả
năng tổng quát hoá của model.

Kiểm tra số ảnh test:

```bash
find test_images/DiaChi1 -maxdepth 1 -type f -name '*.jpg' | wc -l
```

### Luồng A — dùng model có sẵn để detect ngay

Repository đã có `models/vehicle_svm_DiaChi1.joblib` và
`models/density_svm_DiaChi1.joblib`. Sau khi chép ảnh test, chạy:

```bash
python clean_outputs.py --location DiaChi1
python detect.py --location DiaChi1
```

Luồng này không cần chạy `import_dataset.py`, `image_browser.py`,
`train_svm.py` hoặc `train_density.py`.

### Luồng B — nhập/gán nhãn và train lại

Thứ tự đầy đủ:

1. Chép đủ ảnh gốc vào `DataImages/DiaChi1/`.
2. Chép `DataSet*.csv` rồi chạy `import_dataset.py`, hoặc tự gán box trong GUI.
3. Mở GUI kiểm tra box, ROI, vùng loại trừ và patch nền; xuất CSV nếu có chỉnh
   sửa trong GUI.
4. Train model xe/nền.
5. Train model mật độ nếu dữ liệu có nhãn mật độ.
6. Chép ảnh chưa từng train vào `test_images/DiaChi1/` và chạy detect.

## Chạy toàn bộ pipeline

```bash
# 1. Train model nhận diện patch xe/nền
python train_svm.py --location DiaChi1

# 2. Train model mật độ
python train_density.py --location DiaChi1

# 3. Xoá output detect cũ nếu đang thay bộ ảnh test
python clean_outputs.py --location DiaChi1

# 4. Detect ảnh test, áp dụng ROI + sliding window + SVM + NMS
python detect.py --location DiaChi1
```

Kết quả chính:

```text
models/vehicle_svm_DiaChi1.joblib
models/density_svm_DiaChi1.joblib
models/training_report_DiaChi1.json
models/density_training_report_DiaChi1.json
outputs/detect_test/DiaChi1/
outputs/density_masks/DiaChi1/
outputs/detect_density/DiaChi1/
outputs/detect_test/DiaChi1_summary.csv
outputs/logs/
```

Nếu chỉ cần nhận diện xe mà chưa đủ nhãn mật độ, có thể bỏ qua
`train_density.py`. `detect.py` vẫn tạo box và mask, nhưng không phân loại được
ba mức mật độ.

Code yêu cầu tối thiểu 2 lớp mật độ và mỗi lớp xuất hiện phải có ít nhất 3
frame. Để model đủ cả ba kết quả `Bình thường`, `Đông xe`, `Kẹt xe`, nên có ít
nhất 3 frame cho **mỗi** label `0`, `1`, `2`; số lượng thực tế nên lớn hơn nhiều.

## Hình minh họa sau khi đã test, tỷ lệ trúng còn ít vì chưa có nhiều frame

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
DataImages/DiaChi1/          ảnh JPG gốc từ camera. Tên file phải duy nhất và
                              khớp chính xác với filename trong CSV/label (vd:
                              frame_20260801_031601_132.jpg). Đây là dữ liệu
                              THÔ, chưa gán nhãn.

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
                              logger, ghi ra outputs/logs/<name>_<location>.
                              log.txt + console, format "[dd/mm/YYYY HH:MM:SS]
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
                              ngay dòng log xuất phát từ đâu. Mỗi CLI script
                              (detect.py, train_svm.py, train_density.py,
                              import_dataset.py, clean_outputs.py) gọi
                              setup_logger("<tên script>", location) 1 lần ở
                              đầu hàm chính.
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
                              Cần ít nhất 2 lớp; mỗi lớp xuất hiện cần ≥3 frame.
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
                              log ra outputs/logs/detect_<location>.log.txt
                              (đồng thời in console) — format
                              "[dd/mm/YYYY HH:MM:SS][detect][LEVEL]: message".
  clean_outputs.py             class DetectOutputCleaner: xoá toàn bộ output
                              detect.py sinh ra cho 1 location (2 loại ảnh, ảnh
                              gộp, bảng tổng hợp, log) chỉ bằng 1 lệnh — khỏi
                              phải tự vào từng thư mục outputs/ xoá tay. Chạy
                              lại nhiều lần không lỗi (bỏ qua mục đã xoá).

outputs/
  detect_test/<location>/     ảnh test đã vẽ box xe phát hiện được (từ detect.py).
  density_masks/<location>/   ảnh mask nhị phân (nền đen, box xe tô trắng) +
                              nhãn mật độ, PNG (không nén mất dữ liệu để mask
                              giữ đúng 2 màu, JPEG sẽ làm nhoè viền) — từ
                              detect.py.
  detect_density/<location>/  ảnh gốc + box xe + dòng chữ mật độ gộp chung 1
                              ảnh — từ detect.py.
  logs/                       file log .txt của từng script CLI, xem
                              src/logger.py — detect_<location>.log.txt,
                              train_svm_<location>.log.txt,
                              train_density_<location>.log.txt,
                              import_dataset_<location>.log.txt,
                              clean_outputs_<location>.log.txt.

image_browser.py, detect.py,
train_svm.py, train_density.py,
import_dataset.py, clean_outputs.py
(ở gốc)                      launcher ngắn gọn — mỗi file chỉ gọi main() của
                              module cùng tên trong src/, để chạy được bằng vd
                              `python train_svm.py --location DiaChi1` thay vì
                              `python -m src.train_svm --location DiaChi1`.

.venv/                       môi trường Python cục bộ, tạo theo mục "Khởi chạy
                              nhanh" và không commit vào git.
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
Chạy xong thì nó lưu model vào thư mục này:  `models/vehicle_svm_DiaChi1.joblib`.

### 4. Train model phân loại mật độ (bình thường/đông xe/kẹt xe)

```bash
python train_density.py --location DiaChi1
```

Cần ít nhất 2 lớp mật độ, mỗi lớp xuất hiện có ít nhất 3 frame đã nhập qua bước
2. Để phân loại đủ Bình thường/Đông xe/Kẹt xe thì cần dữ liệu cho cả ba lớp.
Chạy xong lưu model vào `models/density_svm_DiaChi1.joblib`.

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
ghi ra `outputs/logs/detect_DiaChi1.log.txt`.

### 6. Dọn output test cũ trước khi test lại (tuỳ chọn)

```bash
python clean_outputs.py --location DiaChi1
```

Xoá sạch output của bước 5 cho location đó (2 loại ảnh, ảnh gộp, bảng tổng
hợp, log) — dùng khi thay bộ ảnh mới vào `test_images/DiaChi1/` và muốn chạy
lại bước 5 từ đầu, không lẫn output cũ.
