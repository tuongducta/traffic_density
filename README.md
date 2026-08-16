# Mật độ phương tiện giao thông

## Diễn giải thư mục project

```
DataImages/DiaChi1/          ảnh gốc từ camera, tên file = <ngày><giờ>.jpg
                              (vd: 20260728_142103.jpg = 28/07/2026 14:21:03).
                              Đây là dữ liệu THÔ, chưa gán nhãn.

data/
  label_status/DiaChi1.json  trạng thái "đã gán nhãn xong" của từng frame —
                              {tên_file: true/false}. true = đã bấm "Xác nhận"
                              trong image_browser.py, khoá không cho sửa box
                              nữa (phải bấm "Đánh label lại" mới mở khoá).
  vehicle_boxes/DiaChi1.json working data — {tên_file: [[x, y, w, h], ...]},
                              toạ độ box xe theo ảnh GỐC (chưa resize), tự
                              lưu ngay mỗi lần vẽ/xoá box trong GUI.
  vehicle_boxes/DiaChi1.csv  bản xuất phẳng của file .json ở trên (cột
                              frame,x,y,w,h, 1 dòng/box), sinh ra khi bấm nút
                              "Xác nhận lưu label (CSV)" — đây là input để
                              train_svm.py xây dataset.

models/
  vehicle_svm_DiaChi1.joblib bundle model đã train: {"scaler", "pca", "svm",
                              "patch_size", "hog_params"} — nạp bằng
                              joblib.load() để dùng lại cho suy luận.
  training_report_DiaChi1.json  accuracy/precision/recall/f1 + tham số train
                              tốt nhất của lần train gần nhất.
  confusion_matrix_DiaChi1.png  ảnh confusion matrix (nền/xe) trên tập test.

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
                              file trong data/.
  features.py                đọc vehicle_boxes/<location>.csv (chỉ lấy frame
                              đã Xác nhận), cắt patch xe từ mỗi box (label=1),
                              TỰ SINH patch nền ngẫu nhiên không đè lên box xe
                              (label=0) vì người dùng chỉ vẽ box xe chứ không
                              gán nhãn nền, trích đặc trưng HOG cho từng patch,
                              fit StandardScaler + PCA.
  train_svm.py                CLI train: gọi features.py xây dataset, train/
                              test split, GridSearchCV SVM (kernel rbf), lưu
                              model + report + confusion matrix vào models/.

image_browser.py (ở gốc)     launcher ngắn gọn — chỉ gọi src/image_browser.py,
                              để chạy được bằng `python image_browser.py` thay
                              vì `python -m src.image_browser`.

.venv/                       môi trường Python đã cài sẵn (cv2, numpy, pandas,
                              scikit-learn, scikit-image, joblib, matplotlib,
                              Pillow) — không commit vào git.
```

### 1. Đánh label phương tiện

```bash
python image_browser.py --location DiaChi1
```

### 2. Run Training model

```bash
python -m src.train_svm --location DiaChi1
```
Chạy xong thì nó lưu model vào thư mục này:  `models/vehicle_svm_DiaChi1.joblib`.
