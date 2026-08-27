import argparse
import csv
import json
import tkinter as tk
from pathlib import Path
from tkinter import ttk

from PIL import Image, ImageTk

from src.config import (
    boxes_csv_path,
    boxes_json_path as boxes_path,
    hard_negative_csv_path,
    hard_negative_json_path as hard_neg_path,
    label_status_path as status_path,
)
from src.roi import delete_roi, load_roi, save_roi

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_IMAGES_DIR = PROJECT_ROOT / "DataImages"
VEHICLE_BOXES_DIR = PROJECT_ROOT / "data" / "vehicle_boxes"

DISPLAY_MAX_SIZE = (900, 560)
MIN_BOX_SIZE = 6  # px trên màn hình - box nhỏ hơn coi như click nhầm, bỏ qua
MIN_ROI_POINTS = 3

DONE_MARK = "✓"  # ✓
TODO_MARK = "○"  # ○
DONE_COLOR = "#1a7f37"
TODO_COLOR = "#000000"
BOX_COLOR = "#ff3b30"
DRAFT_BOX_COLOR = "#ffcc00"
ROI_COLOR = "#00b050"
ROI_DRAFT_COLOR = "#2e8b57"
ROI_EXCLUDE_COLOR = "#ff8c00"
ROI_EXCLUDE_DRAFT_COLOR = "#cc7000"
HARD_NEG_COLOR = "#00bcd4"


def images_dir(location: str) -> Path:
    return DATA_IMAGES_DIR / location


def list_frames(location: str) -> list[Path]:
    return sorted(images_dir(location).glob("*.jpg"))


def load_status(location: str) -> dict:
    """Trả {tên_file: True/False}. File chưa có trong dict coi như chưa gán nhãn."""
    path = status_path(location)
    if not path.exists():
        return {}
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def save_status(location: str, status: dict) -> None:
    path = status_path(location)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(status, f, ensure_ascii=False, indent=2)


def load_boxes(location: str) -> dict:
    """Trả {tên_file: [[x, y, w, h], ...]} theo toạ độ ảnh gốc (chưa resize)."""
    path = boxes_path(location)
    if not path.exists():
        return {}
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def save_boxes(location: str, boxes: dict) -> None:
    VEHICLE_BOXES_DIR.mkdir(parents=True, exist_ok=True)
    with open(boxes_path(location), "w", encoding="utf-8") as f:
        json.dump(boxes, f, ensure_ascii=False, indent=2)


def export_boxes_csv(location: str, boxes: dict) -> tuple[Path, int]:
    """Xuất toàn bộ box (mọi frame) ra 1 file CSV: frame,x,y,w,h. Trả (đường dẫn, số dòng)."""
    VEHICLE_BOXES_DIR.mkdir(parents=True, exist_ok=True)
    path = boxes_csv_path(location)
    n_rows = 0
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["frame", "x", "y", "w", "h"])
        for frame_name in sorted(boxes):
            for x, y, w, h in boxes[frame_name]:
                writer.writerow([frame_name, x, y, w, h])
                n_rows += 1
    return path, n_rows


def load_hard_neg(location: str) -> dict:
    """Trả {tên_file: [[x, y, w, h], ...]} — patch nền CHỦ ĐỘNG khoanh tay (vd vệt
    phản chiếu ánh đèn, quầng sáng hay bị nhận nhầm thành xe), khác với patch nền
    tự sinh ngẫu nhiên trong features.py."""
    path = hard_neg_path(location)
    if not path.exists():
        return {}
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def save_hard_neg(location: str, boxes: dict) -> None:
    path = hard_neg_path(location)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(boxes, f, ensure_ascii=False, indent=2)


def export_hard_neg_csv(location: str, boxes: dict) -> tuple[Path, int]:
    path = hard_negative_csv_path(location)
    path.parent.mkdir(parents=True, exist_ok=True)
    n_rows = 0
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["frame", "x", "y", "w", "h"])
        for frame_name in sorted(boxes):
            for x, y, w, h in boxes[frame_name]:
                writer.writerow([frame_name, x, y, w, h])
                n_rows += 1
    return path, n_rows


class ImageBrowser(tk.Tk):
    def __init__(self, location: str):
        super().__init__()
        self.location = location
        self.frames = list_frames(location)
        if not self.frames:
            raise FileNotFoundError(f"Không tìm thấy ảnh .jpg nào trong {images_dir(location)}")
        self.index = 0
        self.tk_image = None  # giữ reference tránh bị garbage-collected
        self.status = load_status(location)  # {tên_file: True/False}
        self.boxes = load_boxes(location)  # {tên_file: [[x, y, w, h], ...]} toạ độ ảnh gốc
        self.hard_neg = load_hard_neg(location)  # {tên_file: [[x, y, w, h], ...]} patch nền khoanh tay
        self.hard_neg_mode = False
        self.scale = (1.0, 1.0)  # tỉ lệ ảnh hiển thị / ảnh gốc, cập nhật mỗi lần load ảnh
        self._draw_start = None
        self._draft_rect_id = None

        # {"include": [(x,y),...]|None, "exclude": [[(x,y),...], ...]} toạ độ ảnh gốc, dùng chung mọi frame
        self.roi_data = load_roi(location)
        self.roi_draw_mode: str | None = None  # None | "include" | "exclude"
        self.roi_draft: list[tuple[int, int]] = []

        self.title(f"Duyệt ảnh train - {location}")
        self.geometry("1200x640")
        self._build_ui()
        self._show_index(0)

    def _build_ui(self):
        root = ttk.Frame(self, padding=8)
        root.pack(fill=tk.BOTH, expand=True)

        # --- Cột trái: danh sách ảnh ---
        left = ttk.Frame(root)
        left.pack(side=tk.LEFT, fill=tk.Y, padx=(0, 8))

        ttk.Label(left, text=f"Danh sách ảnh ({len(self.frames)})").pack(anchor=tk.W)

        list_container = ttk.Frame(left)
        list_container.pack(fill=tk.BOTH, expand=True)

        scrollbar = ttk.Scrollbar(list_container, orient=tk.VERTICAL)
        self.listbox = tk.Listbox(
            list_container, width=28, yscrollcommand=scrollbar.set, exportselection=False
        )
        scrollbar.config(command=self.listbox.yview)
        self.listbox.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        scrollbar.pack(side=tk.RIGHT, fill=tk.Y)

        for p in self.frames:
            self.listbox.insert(tk.END, p.name)
        self._refresh_all_list_items()

        legend = ttk.Label(
            left, text=f"{DONE_MARK} đã gán nhãn   {TODO_MARK} chưa gán nhãn", foreground="#555555"
        )
        legend.pack(anchor=tk.W, pady=(4, 0))

        self.listbox.bind("<<ListboxSelect>>", self._on_list_select)

        # --- Cột phải: ảnh trung tâm + điều hướng ---
        right = ttk.Frame(root)
        right.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)

        header = ttk.Frame(right)
        header.pack(fill=tk.X, pady=(0, 4))
        self.caption_var = tk.StringVar()
        ttk.Label(header, textvariable=self.caption_var, font=("TkDefaultFont", 11, "bold")).pack(
            side=tk.LEFT
        )
        self.status_var = tk.StringVar()
        ttk.Label(header, textvariable=self.status_var, font=("TkDefaultFont", 11, "bold")).pack(
            side=tk.RIGHT
        )

        canvas_holder = ttk.Frame(right)
        canvas_holder.pack(fill=tk.BOTH, expand=True)
        self.canvas = tk.Canvas(canvas_holder, background="#222", highlightthickness=0)
        self.canvas.pack(anchor=tk.CENTER)
        self.canvas.bind("<ButtonPress-1>", self._on_canvas_press)
        self.canvas.bind("<B1-Motion>", self._on_canvas_drag)
        self.canvas.bind("<ButtonRelease-1>", self._on_canvas_release)
        self.canvas.bind("<ButtonPress-2>", self._on_canvas_right_click)
        self.canvas.bind("<ButtonPress-3>", self._on_canvas_right_click)

        ttk.Label(
            right,
            text="Kéo chuột trái để vẽ khung xe · Chuột phải vào khung để xoá",
            foreground="#555555",
        ).pack(anchor=tk.W, pady=(4, 0))

        # --- Vùng ROI (khu vực cần nhận diện xe/mật độ, dùng chung mọi frame) ---
        roi_bar = ttk.Frame(right)
        roi_bar.pack(fill=tk.X, pady=(4, 0))
        self.roi_btn = ttk.Button(roi_bar, text="Vẽ ROI", command=self._toggle_roi_include_mode)
        self.roi_btn.pack(side=tk.LEFT)
        self.roi_finish_btn = ttk.Button(roi_bar, text="Xong ROI", command=self._finish_roi_include)
        self.roi_finish_btn.pack(side=tk.LEFT, padx=(8, 0))
        self.roi_clear_btn = ttk.Button(roi_bar, text="Xoá ROI", command=self._clear_roi_include)
        self.roi_clear_btn.pack(side=tk.LEFT, padx=(8, 0))

        # --- Vùng loại trừ bên trong ROI (vd vạch kẻ đường, mũi tên sơn trên mặt
        # đường hay bị nhận nhầm thành xe) — có thể vẽ nhiều vùng ---
        exclude_bar = ttk.Frame(right)
        exclude_bar.pack(fill=tk.X, pady=(4, 0))
        self.exclude_btn = ttk.Button(
            exclude_bar, text="Vẽ vùng loại trừ", command=self._toggle_roi_exclude_mode
        )
        self.exclude_btn.pack(side=tk.LEFT)
        self.exclude_finish_btn = ttk.Button(
            exclude_bar, text="Xong vùng loại trừ", command=self._finish_roi_exclude
        )
        self.exclude_finish_btn.pack(side=tk.LEFT, padx=(8, 0))
        self.exclude_clear_btn = ttk.Button(
            exclude_bar, text="Xoá vùng loại trừ", command=self._clear_roi_exclude
        )
        self.exclude_clear_btn.pack(side=tk.LEFT, padx=(8, 0))

        self.roi_status_var = tk.StringVar()
        ttk.Label(right, textvariable=self.roi_status_var, foreground="#555555").pack(
            anchor=tk.W, pady=(2, 0)
        )

        # --- Patch nền khoanh tay (vd vệt phản chiếu ánh đèn, quầng sáng hay bị
        # nhận nhầm thành xe) — chủ động đánh dấu label=0 thay vì để tự sinh ngẫu
        # nhiên. Không bị khoá bởi trạng thái "Xác nhận" của frame. ---
        hard_neg_bar = ttk.Frame(right)
        hard_neg_bar.pack(fill=tk.X, pady=(4, 0))
        self.hard_neg_btn = ttk.Button(
            hard_neg_bar, text="Vẽ patch nền", command=self._toggle_hard_neg_mode
        )
        self.hard_neg_btn.pack(side=tk.LEFT)
        self.hard_neg_status_var = tk.StringVar()
        ttk.Label(hard_neg_bar, textvariable=self.hard_neg_status_var, foreground="#555555").pack(
            side=tk.LEFT, padx=(12, 0)
        )

        # --- Bảng thông tin box đã vẽ (dạng CSV: x, y, w, h) ---
        info_row = ttk.Frame(right)
        info_row.pack(fill=tk.X, pady=(6, 0))

        tree_frame = ttk.Frame(info_row)
        tree_frame.pack(side=tk.LEFT, fill=tk.X, expand=True)
        columns = ("stt", "x", "y", "w", "h")
        self.box_tree = ttk.Treeview(
            tree_frame, columns=columns, show="headings", height=5, selectmode="browse"
        )
        for col, text, width in (
            ("stt", "STT", 40),
            ("x", "x", 60),
            ("y", "y", 60),
            ("w", "w", 60),
            ("h", "h", 60),
        ):
            self.box_tree.heading(col, text=text)
            self.box_tree.column(col, width=width, anchor=tk.CENTER)
        tree_scroll = ttk.Scrollbar(tree_frame, orient=tk.VERTICAL, command=self.box_tree.yview)
        self.box_tree.configure(yscrollcommand=tree_scroll.set)
        self.box_tree.pack(side=tk.LEFT, fill=tk.X, expand=True)
        tree_scroll.pack(side=tk.LEFT, fill=tk.Y)

        tree_btns = ttk.Frame(info_row)
        tree_btns.pack(side=tk.LEFT, padx=(8, 0), anchor=tk.N)
        self.delete_box_btn = ttk.Button(
            tree_btns, text="Xoá box đã chọn", command=self._delete_selected_box
        )
        self.delete_box_btn.pack(fill=tk.X)

        status_bar = ttk.Frame(right)
        status_bar.pack(fill=tk.X, pady=(8, 0))
        self.confirm_btn = ttk.Button(status_bar, text="Xác nhận", command=self.confirm_label)
        self.confirm_btn.pack(side=tk.LEFT)
        self.relabel_btn = ttk.Button(status_bar, text="Đánh label lại", command=self.relabel)
        self.relabel_btn.pack(side=tk.LEFT, padx=(8, 0))
        self.save_csv_btn = ttk.Button(
            status_bar, text="Xác nhận lưu label (CSV)", command=self._save_labels_csv
        )
        self.save_csv_btn.pack(side=tk.LEFT, padx=(8, 0))
        self.box_count_var = tk.StringVar()
        ttk.Label(status_bar, textvariable=self.box_count_var).pack(side=tk.LEFT, padx=(16, 0))

        self.save_msg_var = tk.StringVar()
        ttk.Label(right, textvariable=self.save_msg_var, foreground="#1a7f37").pack(
            anchor=tk.W, pady=(2, 0)
        )

        nav = ttk.Frame(right)
        nav.pack(fill=tk.X, pady=(8, 0))
        self.back_btn = ttk.Button(nav, text="<< Back", command=self.show_prev)
        self.back_btn.pack(side=tk.LEFT)
        self.next_btn = ttk.Button(nav, text="Next >>", command=self.show_next)
        self.next_btn.pack(side=tk.RIGHT)

        self.bind("<Left>", lambda e: self.show_prev())
        self.bind("<Right>", lambda e: self.show_next())

    def _on_list_select(self, _event):
        selection = self.listbox.curselection()
        if selection:
            self._show_index(selection[0])

    def _is_labeled(self, idx: int) -> bool:
        return bool(self.status.get(self.frames[idx].name, False))

    def _refresh_list_item(self, idx: int):
        name = self.frames[idx].name
        labeled = self._is_labeled(idx)
        mark = DONE_MARK if labeled else TODO_MARK
        self.listbox.delete(idx)
        self.listbox.insert(idx, f"{mark} {name}")
        self.listbox.itemconfig(idx, fg=DONE_COLOR if labeled else TODO_COLOR)
        self.listbox.selection_set(idx)

    def _refresh_all_list_items(self):
        for idx in range(len(self.frames)):
            self._refresh_list_item(idx)

    def _refresh_status_ui(self):
        labeled = self._is_labeled(self.index)
        name = self.frames[self.index].name
        n_boxes = len(self.boxes.get(name, []))
        status_text = "Đã gán nhãn" if labeled else "Chưa gán nhãn"
        if labeled:
            status_text += " (khoá - bấm 'Đánh label lại' để sửa)"
        self.status_var.set(status_text)
        self.box_count_var.set(f"Đã vẽ {n_boxes} xe")
        self.confirm_btn.state(["disabled"] if labeled else ["!disabled"])
        self.relabel_btn.state(["!disabled"] if labeled else ["disabled"])
        self.delete_box_btn.state(["disabled"] if labeled else ["!disabled"])

    def confirm_label(self):
        name = self.frames[self.index].name
        self.status[name] = True
        save_status(self.location, self.status)
        self._refresh_list_item(self.index)
        self._refresh_status_ui()

    def relabel(self):
        name = self.frames[self.index].name
        self.status[name] = False
        save_status(self.location, self.status)
        self._refresh_list_item(self.index)
        self._refresh_status_ui()

    # --- Vẽ khung xe trên canvas ---

    def _redraw_boxes(self):
        self.canvas.delete("box")
        name = self.frames[self.index].name
        sx, sy = self.scale
        for x, y, w, h in self.boxes.get(name, []):
            x1, y1, x2, y2 = x * sx, y * sy, (x + w) * sx, (y + h) * sy
            self.canvas.create_rectangle(x1, y1, x2, y2, outline=BOX_COLOR, width=2, tags="box")
        self._refresh_box_tree()

    # --- Patch nền khoanh tay (label=0 chủ động, xem features.py) ---

    def _toggle_hard_neg_mode(self):
        self.hard_neg_mode = not self.hard_neg_mode
        self.hard_neg_btn.config(text="Tắt vẽ patch nền" if self.hard_neg_mode else "Vẽ patch nền")
        if self.hard_neg_mode and self.roi_draw_mode:
            self.roi_draw_mode = None
            self.roi_draft = []
            self.roi_btn.config(text="Vẽ ROI")
            self.exclude_btn.config(text="Vẽ vùng loại trừ")
            self._redraw_roi()
            self._update_roi_status()
        self._update_hard_neg_status()

    def _update_hard_neg_status(self):
        name = self.frames[self.index].name
        n = len(self.hard_neg.get(name, []))
        mode_text = "ĐANG BẬT — kéo chuột vẽ patch nền, chuột phải xoá" if self.hard_neg_mode else "tắt"
        self.hard_neg_status_var.set(f"Patch nền frame này: {n} · Chế độ vẽ: {mode_text}")

    def _redraw_hard_neg(self):
        self.canvas.delete("hard_neg")
        name = self.frames[self.index].name
        sx, sy = self.scale
        for x, y, w, h in self.hard_neg.get(name, []):
            x1, y1, x2, y2 = x * sx, y * sy, (x + w) * sx, (y + h) * sy
            self.canvas.create_rectangle(x1, y1, x2, y2, outline=HARD_NEG_COLOR, width=2, tags="hard_neg")
        self._update_hard_neg_status()

    # --- Vẽ vùng ROI + vùng loại trừ (dùng chung mọi frame của location) ---

    def _toggle_roi_include_mode(self):
        self.roi_draw_mode = None if self.roi_draw_mode == "include" else "include"
        self.roi_draft = []
        self.roi_btn.config(text="Huỷ vẽ ROI" if self.roi_draw_mode == "include" else "Vẽ ROI")
        self.exclude_btn.config(text="Vẽ vùng loại trừ")
        if self.roi_draw_mode:
            self.hard_neg_mode = False
            self.hard_neg_btn.config(text="Vẽ patch nền")
            self._update_hard_neg_status()
        self._redraw_roi()
        self._update_roi_status()

    def _toggle_roi_exclude_mode(self):
        self.roi_draw_mode = None if self.roi_draw_mode == "exclude" else "exclude"
        self.roi_draft = []
        self.exclude_btn.config(
            text="Huỷ vẽ vùng loại trừ" if self.roi_draw_mode == "exclude" else "Vẽ vùng loại trừ"
        )
        self.roi_btn.config(text="Vẽ ROI")
        if self.roi_draw_mode:
            self.hard_neg_mode = False
            self.hard_neg_btn.config(text="Vẽ patch nền")
            self._update_hard_neg_status()
        self._redraw_roi()
        self._update_roi_status()

    def _finish_roi_include(self):
        if self.roi_draw_mode != "include" or len(self.roi_draft) < MIN_ROI_POINTS:
            return
        self.roi_data["include"] = list(self.roi_draft)
        save_roi(self.location, self.roi_data["include"], self.roi_data["exclude"])
        self.roi_draw_mode = None
        self.roi_draft = []
        self.roi_btn.config(text="Vẽ ROI")
        self._redraw_roi()
        self._update_roi_status()

    def _finish_roi_exclude(self):
        if self.roi_draw_mode != "exclude" or len(self.roi_draft) < MIN_ROI_POINTS:
            return
        self.roi_data["exclude"].append(list(self.roi_draft))
        save_roi(self.location, self.roi_data["include"] or [], self.roi_data["exclude"])
        self.roi_draw_mode = None
        self.roi_draft = []
        self.exclude_btn.config(text="Vẽ vùng loại trừ")
        self._redraw_roi()
        self._update_roi_status()

    def _clear_roi_include(self):
        self.roi_data["include"] = None
        if self.roi_draw_mode == "include":
            self.roi_draw_mode = None
            self.roi_draft = []
        self.roi_btn.config(text="Vẽ ROI")
        save_roi(self.location, [], self.roi_data["exclude"])
        self._redraw_roi()
        self._update_roi_status()

    def _clear_roi_exclude(self):
        self.roi_data["exclude"] = []
        if self.roi_draw_mode == "exclude":
            self.roi_draw_mode = None
            self.roi_draft = []
        self.exclude_btn.config(text="Vẽ vùng loại trừ")
        save_roi(self.location, self.roi_data["include"] or [], [])
        self._redraw_roi()
        self._update_roi_status()

    def _update_roi_status(self):
        if self.roi_draw_mode == "include":
            text = f"Đang vẽ ROI ({len(self.roi_draft)} điểm) — click thêm điểm, chuột phải xoá điểm cuối"
        elif self.roi_draw_mode == "exclude":
            text = (
                f"Đang vẽ vùng loại trừ ({len(self.roi_draft)} điểm) — click thêm điểm, "
                f"chuột phải xoá điểm cuối"
            )
        else:
            include = self.roi_data.get("include")
            n_exclude = len(self.roi_data.get("exclude") or [])
            roi_text = f"đã vẽ ({len(include)} điểm)" if include else "chưa vẽ (dùng cả ảnh)"
            text = f"ROI: {roi_text} · Vùng loại trừ: {n_exclude} vùng"
        self.roi_status_var.set(text)

        can_finish_include = self.roi_draw_mode == "include" and len(self.roi_draft) >= MIN_ROI_POINTS
        self.roi_finish_btn.state(["!disabled"] if can_finish_include else ["disabled"])
        self.roi_clear_btn.state(["!disabled"] if self.roi_data.get("include") else ["disabled"])

        can_finish_exclude = self.roi_draw_mode == "exclude" and len(self.roi_draft) >= MIN_ROI_POINTS
        self.exclude_finish_btn.state(["!disabled"] if can_finish_exclude else ["disabled"])
        self.exclude_clear_btn.state(["!disabled"] if self.roi_data.get("exclude") else ["disabled"])

    def _draw_polygon(self, points, color, closed):
        if not points:
            return
        sx, sy = self.scale
        disp = [(x * sx, y * sy) for x, y in points]
        for (x1, y1), (x2, y2) in zip(disp, disp[1:]):
            self.canvas.create_line(x1, y1, x2, y2, fill=color, width=2, tags="roi")
        if closed and len(disp) >= 2:
            x1, y1 = disp[-1]
            x2, y2 = disp[0]
            self.canvas.create_line(x1, y1, x2, y2, fill=color, width=2, tags="roi")
        r = 3
        for x, y in disp:
            self.canvas.create_oval(x - r, y - r, x + r, y + r, fill=color, outline=color, tags="roi")

    def _redraw_roi(self):
        self.canvas.delete("roi")
        for poly in self.roi_data.get("exclude") or []:
            self._draw_polygon(poly, ROI_EXCLUDE_COLOR, closed=True)
        if self.roi_data.get("include"):
            self._draw_polygon(self.roi_data["include"], ROI_COLOR, closed=True)

        if self.roi_draw_mode == "include":
            self._draw_polygon(self.roi_draft, ROI_DRAFT_COLOR, closed=False)
        elif self.roi_draw_mode == "exclude":
            self._draw_polygon(self.roi_draft, ROI_EXCLUDE_DRAFT_COLOR, closed=False)

    def _refresh_box_tree(self):
        self.box_tree.delete(*self.box_tree.get_children())
        name = self.frames[self.index].name
        for i, (x, y, w, h) in enumerate(self.boxes.get(name, []), start=1):
            self.box_tree.insert("", tk.END, iid=str(i - 1), values=(i, x, y, w, h))

    def _delete_selected_box(self):
        if self._is_labeled(self.index):
            return
        selection = self.box_tree.selection()
        if not selection:
            return
        self._remove_box_at(int(selection[0]))

    def _remove_box_at(self, i: int):
        name = self.frames[self.index].name
        box_list = self.boxes.get(name, [])
        if 0 <= i < len(box_list):
            del box_list[i]
            save_boxes(self.location, self.boxes)
            self._redraw_boxes()
            self._refresh_status_ui()

    def _save_labels_csv(self):
        path, n_rows = export_boxes_csv(self.location, self.boxes)
        hn_path, hn_rows = export_hard_neg_csv(self.location, self.hard_neg)
        try:
            shown_path = path.relative_to(PROJECT_ROOT)
        except ValueError:
            shown_path = path
        self.save_msg_var.set(
            f"Đã lưu {n_rows} dòng nhãn xe vào {shown_path}, {hn_rows} dòng patch nền vào {hn_path.name}"
        )

    def _on_canvas_press(self, event):
        if self.roi_draw_mode:
            sx, sy = self.scale
            self.roi_draft.append((round(event.x / sx), round(event.y / sy)))
            self._redraw_roi()
            self._update_roi_status()
            return
        if self.hard_neg_mode:
            self._draw_start = (event.x, event.y)
            self._draft_rect_id = self.canvas.create_rectangle(
                event.x, event.y, event.x, event.y, outline=HARD_NEG_COLOR, width=2, dash=(4, 2)
            )
            return
        if self._is_labeled(self.index):
            return
        self._draw_start = (event.x, event.y)
        self._draft_rect_id = self.canvas.create_rectangle(
            event.x, event.y, event.x, event.y, outline=DRAFT_BOX_COLOR, width=2, dash=(4, 2)
        )

    def _on_canvas_drag(self, event):
        if self.roi_draw_mode:
            return
        if self._draft_rect_id is None:
            return
        x0, y0 = self._draw_start
        self.canvas.coords(self._draft_rect_id, x0, y0, event.x, event.y)

    def _on_canvas_release(self, event):
        if self.roi_draw_mode:
            return
        if self._draft_rect_id is None:
            return
        self.canvas.delete(self._draft_rect_id)
        self._draft_rect_id = None
        x0, y0 = self._draw_start
        x1, x2 = sorted((x0, event.x))
        y1, y2 = sorted((y0, event.y))
        if (x2 - x1) < MIN_BOX_SIZE or (y2 - y1) < MIN_BOX_SIZE:
            return  # kéo quá nhỏ / click nhầm - bỏ qua

        sx, sy = self.scale
        box = [round(x1 / sx), round(y1 / sy), round((x2 - x1) / sx), round((y2 - y1) / sy)]
        name = self.frames[self.index].name

        if self.hard_neg_mode:
            self.hard_neg.setdefault(name, []).append(box)
            save_hard_neg(self.location, self.hard_neg)
            self._redraw_hard_neg()
            return

        self.boxes.setdefault(name, []).append(box)
        save_boxes(self.location, self.boxes)
        self._redraw_boxes()
        self._refresh_status_ui()

    def _on_canvas_right_click(self, event):
        if self.roi_draw_mode:
            if self.roi_draft:
                self.roi_draft.pop()
                self._redraw_roi()
                self._update_roi_status()
            return
        name = self.frames[self.index].name
        if self.hard_neg_mode:
            box_list = self.hard_neg.get(name, [])
            if not box_list:
                return
            sx, sy = self.scale
            ox, oy = event.x / sx, event.y / sy
            for i in range(len(box_list) - 1, -1, -1):
                x, y, w, h = box_list[i]
                if x <= ox <= x + w and y <= oy <= y + h:
                    del box_list[i]
                    save_hard_neg(self.location, self.hard_neg)
                    self._redraw_hard_neg()
                    return
            return
        if self._is_labeled(self.index):
            return
        box_list = self.boxes.get(name, [])
        if not box_list:
            return
        sx, sy = self.scale
        ox, oy = event.x / sx, event.y / sy
        for i in range(len(box_list) - 1, -1, -1):  # ưu tiên box vẽ sau cùng nếu chồng nhau
            x, y, w, h = box_list[i]
            if x <= ox <= x + w and y <= oy <= y + h:
                self._remove_box_at(i)
                return

    def show_prev(self):
        if self.index > 0:
            self._show_index(self.index - 1)

    def show_next(self):
        if self.index < len(self.frames) - 1:
            self._show_index(self.index + 1)

    def _show_index(self, idx: int):
        self.index = idx
        path = self.frames[idx]

        self.listbox.selection_clear(0, tk.END)
        self.listbox.selection_set(idx)
        self.listbox.see(idx)

        img = Image.open(path)
        orig_w, orig_h = img.size
        img.thumbnail(DISPLAY_MAX_SIZE, Image.LANCZOS)
        disp_w, disp_h = img.size
        self.scale = (disp_w / orig_w, disp_h / orig_h)

        self.tk_image = ImageTk.PhotoImage(img)
        self.canvas.config(width=disp_w, height=disp_h)
        self.canvas.delete("all")
        self.canvas.create_image(0, 0, anchor=tk.NW, image=self.tk_image)
        self._redraw_boxes()
        self._redraw_roi()
        self._update_roi_status()
        self._redraw_hard_neg()

        self.caption_var.set(f"[{idx + 1}/{len(self.frames)}] {path.name}")
        self.back_btn.state(["disabled"] if idx == 0 else ["!disabled"])
        self.next_btn.state(["disabled"] if idx == len(self.frames) - 1 else ["!disabled"])
        self.save_msg_var.set("")
        self._refresh_status_ui()


def main():
    parser = argparse.ArgumentParser(description="GUI duyệt ảnh train theo địa chỉ camera.")
    parser.add_argument("--location", default="DiaChi1")
    args = parser.parse_args()

    app = ImageBrowser(args.location)
    app.mainloop()


if __name__ == "__main__":
    main()
