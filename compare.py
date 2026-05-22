import tkinter as tk
from tkinter import filedialog, ttk, messagebox
import zipfile
import xml.etree.ElementTree as ET
import cv2
from PIL import Image, ImageTk
import os
import io
from typing import Dict, List


# ==========================
# ANALYZER ENGINE
# ==========================

class VideoTrackAnalyzer:
    def __init__(self, xml_content, frame_range=None):
        self.root = ET.fromstring(xml_content)
        self.frame_range = frame_range

    def get_total_frames(self):
        size_tag = self.root.find(".//size")
        if size_tag is not None:
            return int(size_tag.text)
        return None

    def parse(self):
        frames = {}
        track_movements = {}
        total_boxes = 0

        for track in self.root.findall("track"):
            track_id = track.get("id")
            track_boxes = []

            for box in track.findall("box"):
                if box.get("outside") == "1":
                    continue
                frame = int(box.get("frame"))
                if self.frame_range:
                    start, end = self.frame_range
                    if not (start <= frame <= end):
                        continue
                xtl = float(box.get("xtl"))
                ytl = float(box.get("ytl"))
                xbr = float(box.get("xbr"))
                ybr = float(box.get("ybr"))
                cx = (xtl + xbr) / 2
                cy = (ytl + ybr) / 2
                frames.setdefault(frame, []).append((xtl, ytl, xbr, ybr))
                track_boxes.append((frame, cx, cy))
                total_boxes += 1

            if len(track_boxes) > 1:
                track_boxes.sort()
                move_count = sum(
                    1 for i in range(1, len(track_boxes))
                    if track_boxes[i][1] != track_boxes[i-1][1] or track_boxes[i][2] != track_boxes[i-1][2]
                )
                track_movements[track_id] = round((move_count / (len(track_boxes) - 1)) * 100, 2)
            else:
                track_movements[track_id] = 0

        overlap_count = 0
        crowd_frames = 0
        for frame, boxes in frames.items():
            overlaps_in_frame = sum(
                1 for i in range(len(boxes)) for j in range(i+1, len(boxes))
                if self.is_overlap(boxes[i], boxes[j])
            )
            overlap_count += overlaps_in_frame
            if overlaps_in_frame >= 5:
                crowd_frames += 1

        avg_movement = round(sum(track_movements.values()) / len(track_movements), 2) if track_movements else 0

        if self.frame_range:
            return self.frame_range, total_boxes, overlap_count, crowd_frames, avg_movement
        else:
            if frames:
                return (min(frames.keys()), max(frames.keys())), total_boxes, overlap_count, crowd_frames, avg_movement
            else:
                return (0, 0), 0, 0, 0, 0

    def is_overlap(self, b1, b2):
        return not (b1[2] < b2[0] or b1[0] > b2[2] or b1[3] < b2[1] or b1[1] > b2[3])


# ==========================
# QC COMPARISON ENGINE
# ==========================

def load_xml_root_from_zip_obj(zip_path: str) -> ET.Element:
    """Load XML root from a ZIP file (supports nested ZIPs)."""
    def extract_xml_from_zipfile(zf: zipfile.ZipFile) -> ET.Element:
        xml_files = [f for f in zf.namelist() if f.lower().endswith(".xml")]
        if xml_files:
            with zf.open(xml_files[0]) as f:
                tree = ET.parse(f)
                return tree.getroot()
        for name in zf.namelist():
            if name.lower().endswith(".zip"):
                with zf.open(name) as nested_file:
                    nested_bytes = io.BytesIO(nested_file.read())
                    with zipfile.ZipFile(nested_bytes) as nested_zf:
                        result = extract_xml_from_zipfile(nested_zf)
                        if result is not None:
                            return result
        return None

    with zipfile.ZipFile(zip_path, 'r') as z:
        root = extract_xml_from_zipfile(z)
        if root is None:
            raise ValueError(f"No XML found in {zip_path}")
        return root


def parse_cvat_xml_for_qc(root: ET.Element) -> Dict:
    """Parse CVAT XML grouped by Global User Id → label → frame."""
    data = {}
    for track in root.findall(".//track"):
        label = track.get("label")
        for box in track.findall("box"):
            if box.get("outside") == "1":
                continue
            attrs = {a.get("name"): a.text for a in box.findall("attribute")}
            user_id = attrs.get("Global User Id", "unknown")
            frame = int(box.get("frame"))
            entry = {
                "frame": frame,
                "xtl": float(box.get("xtl")),
                "ytl": float(box.get("ytl")),
                "xbr": float(box.get("xbr")),
                "ybr": float(box.get("ybr")),
                "attributes": attrs
            }
            data.setdefault(user_id, {}).setdefault(label, {}).setdefault(frame, []).append(entry)
    return data


def compare_boxes_qc(box_qc, box_an, threshold=2.0):
    coord_diff = sum(
        1 for key in ["xtl", "ytl", "xbr", "ybr"]
        if abs(box_qc[key] - box_an[key]) > threshold
    )
    qc_attrs = box_qc.get("attributes", {})
    an_attrs = box_an.get("attributes", {})
    all_keys = set(qc_attrs.keys()).union(set(an_attrs.keys()))
    print(all_keys)
    attr_diff = 0
    attr_details = []
    for key in all_keys:
        if qc_attrs.get(key) != an_attrs.get(key):
            attr_diff += 1
            attr_details.append((key, qc_attrs.get(key), an_attrs.get(key)))
    return coord_diff, attr_diff, attr_details


def run_qc_comparison(data_QC: Dict, data_AN: Dict) -> dict:
    """
    Compare QC vs AN data.
    Returns a dict with summary stats and a list of detail rows for display.
    """
    total_frames = 0
    missing_frames = 0
    total_boxes = 0
    missing_boxes = 0
    modified_boxes = 0
    total_attr_diff = 0
    detail_rows = []   # (user_id, label, frame, status, coord_diff, attr_diff, attr_details_str)

    for user_id, labels in data_QC.items():
        for label, frames in labels.items():
            for frame_no, qc_boxes in frames.items():
                total_frames += 1
                an_boxes = data_AN.get(user_id, {}).get(label, {}).get(frame_no)

                if an_boxes is None:
                    missing_frames += 1
                    missing_boxes += len(qc_boxes)
                    detail_rows.append((user_id, label, frame_no,
                                        "❌ Missing Frame", 0, 0, ""))
                    continue

                total_boxes += len(qc_boxes)

                for i, qc_box in enumerate(qc_boxes):
                    if i >= len(an_boxes):
                        missing_boxes += 1
                        detail_rows.append((user_id, label, frame_no,
                                            f"❌ Missing Box #{i}", 0, 0, ""))
                        continue

                    an_box = an_boxes[i]
                    coord_diff, attr_diff, attr_details = compare_boxes_qc(qc_box, an_box)

                    if coord_diff > 0 or attr_diff > 0:
                        modified_boxes += 1
                        total_attr_diff += attr_diff
                        details_str = "; ".join(
                            f"{k}: QC={qv} → AN={av}" for k, qv, av in attr_details
                        )
                        detail_rows.append((user_id, label, frame_no,
                                            f"🔁 Modified Box #{i}",
                                            coord_diff, attr_diff, details_str))
                    else:
                        detail_rows.append((user_id, label, frame_no,
                                            f"✅ OK Box #{i}", 0, 0, ""))

    total_errors = missing_boxes + modified_boxes
    error_pct = round((total_errors / total_boxes * 100), 2) if total_boxes > 0 else 0.0
    accuracy   = round(100 - error_pct, 2) if total_boxes > 0 else 0.0

    return {
        "total_frames":   total_frames,
        "missing_frames": missing_frames,
        "total_boxes":    total_boxes,
        "missing_boxes":  missing_boxes,
        "modified_boxes": modified_boxes,
        "total_attr_diff": total_attr_diff,
        "total_errors":   total_errors,
        "error_pct":      error_pct,
        "accuracy":       accuracy,
        "detail_rows":    detail_rows,
    }


# ==========================
# MAIN APP
# ==========================

class CVATAllInOne:
    def __init__(self, root):
        self.root = root
        self.root.title("CVAT All-In-One | skrohinahmed@gmail.com")

        try:
            root.iconbitmap("E:\PythonProject\LOGO1.ico")
            icon_img = tk.PhotoImage(file="E:\PythonProject\LOGO.png")
            root.iconphoto(True, icon_img)
        except Exception:
            pass

        self.root.geometry("1700x1000")
        self.root.configure(bg="#1a1a2e")

        # Viewer state
        self.video = None
        self.total_frames = 0
        self.current_frame = 0
        self.zoom_scale = 1.0
        self.pan_x = 0.0
        self.pan_y = 0.0
        self.last_drag_x = 0
        self.last_drag_y = 0
        self.tracks = {}
        self.current_image = None
        self.xml_root = None
        self.xml_content = None
        self.loaded_zip_path = None
        self._cached_frame_index = -1
        self._cached_annotated_rgb = None

        # Analyzer state
        self.analyzer_zip_files = []
        self.analyzer_range_entries = {}

        # QC Comparison state
        self.qc_zip_path = None
        self.an_zip_path = None

        self.setup_styles()
        self.build_ui()

    def setup_styles(self):
        style = ttk.Style()
        style.theme_use('clam')
        style.configure('TNotebook', background='#1a1a2e', borderwidth=0)
        style.configure('TNotebook.Tab', background='#16213e', foreground='#a0a8c0',
                        font=('Segoe UI', 11, 'bold'), padding=[20, 8])
        style.map('TNotebook.Tab',
                  background=[('selected', '#0f3460'), ('active', '#1a3a6e')],
                  foreground=[('selected', '#e94560'), ('active', '#ffffff')])
        style.configure('Treeview', background='#16213e', foreground='#e0e0e0',
                        rowheight=28, fieldbackground='#16213e', font=('Segoe UI', 9))
        style.configure('Treeview.Heading', background='#0f3460', foreground='#e94560',
                        font=('Segoe UI', 9, 'bold'))
        style.map('Treeview', background=[('selected', '#0f3460')])
        style.configure('TScrollbar', background='#16213e', troughcolor='#1a1a2e')

    def build_ui(self):
        top_bar = tk.Frame(self.root, bg="#0f3460", height=56)
        top_bar.pack(fill="x")
        top_bar.pack_propagate(False)
        tk.Label(top_bar, text="🎬  CVAT All-In-One", font=('Segoe UI', 18, 'bold'),
                 fg="#e94560", bg="#0f3460").pack(side="left", padx=20, pady=10)
        tk.Label(top_bar, text="Viewer · Annotator · Analyzer · QC Comparator",
                 font=('Segoe UI', 11), fg="#a0b0d0", bg="#0f3460").pack(side="left", padx=5, pady=10)

        self.notebook = ttk.Notebook(self.root)
        self.notebook.pack(fill="both", expand=True, padx=0, pady=0)

        viewer_tab   = tk.Frame(self.notebook, bg="#1a1a2e")
        analyzer_tab = tk.Frame(self.notebook, bg="#1a1a2e")
        qc_tab       = tk.Frame(self.notebook, bg="#1a1a2e")

        self.notebook.add(viewer_tab,   text="  📺  Viewer & Annotator  ")
        self.notebook.add(analyzer_tab, text="  📊  Analytics Dashboard  ")
        self.notebook.add(qc_tab,       text="  🔍  QC Comparator  ")

        self.build_viewer_tab(viewer_tab)
        self.build_analyzer_tab(analyzer_tab)
        self.build_qc_tab(qc_tab)
        self.bind_canvas_events()

    # ==============================
    # VIEWER TAB
    # ==============================

    def build_viewer_tab(self, parent):
        left_shell = tk.Frame(parent, bg="#16213e", relief="flat")
        left_shell.pack(side="left", fill="both", padx=(12, 0), pady=12, expand=True)
        left_shell.pack_propagate(False)

        right = tk.Frame(parent, bg="#1a1a2e")
        right.pack(side="right", fill="both", expand=True, padx=12, pady=12)

        self._left_canvas = tk.Canvas(left_shell, bg="#16213e", highlightthickness=0, borderwidth=0)
        left_vsb = tk.Scrollbar(left_shell, orient="vertical", command=self._left_canvas.yview)
        self._left_canvas.configure(yscrollcommand=left_vsb.set)

        left_vsb.pack(side="right", fill="y")
        self._left_canvas.pack(side="left", fill="both", expand=True)

        self._left_inner = tk.Frame(self._left_canvas, bg="#16213e")
        self._left_canvas_window = self._left_canvas.create_window(
            (0, 0), window=self._left_inner, anchor="nw"
        )

        def _on_inner_configure(event):
            self._left_canvas.configure(scrollregion=self._left_canvas.bbox("all"))

        def _on_canvas_resize(event):
            self._left_canvas.itemconfig(self._left_canvas_window, width=event.width)

        self._left_inner.bind("<Configure>", _on_inner_configure)
        self._left_canvas.bind("<Configure>", _on_canvas_resize)

        def _on_mousewheel_panel(event):
            if event.num == 4:
                self._left_canvas.yview_scroll(-1, "units")
            elif event.num == 5:
                self._left_canvas.yview_scroll(1, "units")
            else:
                self._left_canvas.yview_scroll(int(-1 * (event.delta / 120)), "units")

        self._left_canvas.bind("<MouseWheel>", _on_mousewheel_panel)
        self._left_canvas.bind("<Button-4>", _on_mousewheel_panel)
        self._left_canvas.bind("<Button-5>", _on_mousewheel_panel)
        self._left_inner.bind("<MouseWheel>", _on_mousewheel_panel)
        self._left_inner.bind("<Button-4>", _on_mousewheel_panel)
        self._left_inner.bind("<Button-5>", _on_mousewheel_panel)

        self.build_viewer_left(self._left_inner)
        self.build_viewer_right(right)

    def build_viewer_left(self, parent):
        BG = "#16213e"

        self._section(parent, "📁  File Operations", [
            ("📦  Load CVAT ZIP",    self.load_zip,            "#e94560"),
            ("🎥  Load Video",       self.load_video,          "#4a90e2"),
            ("💾  Save Updated ZIP", self.save_updated_zip,    "#27ae60"),
        ])

        fc = self._lframe(parent, "⏯️  Frame Control")
        row = tk.Frame(fc, bg=BG)
        row.pack(fill="x", padx=6, pady=(4, 0))
        tk.Label(row, text="Go to Frame:", fg="#a0b0d0", bg=BG,
                 font=('Segoe UI', 9)).pack(side="left")
        self.frame_entry = tk.Entry(row, width=7, bg="#0f3460", fg="white",
                                    insertbackground="white", relief="flat",
                                    font=('Segoe UI', 9))
        self.frame_entry.pack(side="left", padx=6)
        self._btn(row, "⏩", self.jump_to_frame, "#4a90e2", width=3).pack(side="left")

        self.slider = tk.Scale(fc, from_=0, to=0, orient="horizontal",
                               bg=BG, fg="#e94560", highlightthickness=0,
                               troughcolor="#0f3460", activebackground="#e94560",
                               borderwidth=0, font=('Segoe UI', 8),
                               command=self.slider_move)
        self.slider.pack(fill="x", padx=6, pady=6)

        self.frame_label = tk.Label(fc, text="Frame: 0 / 0", fg="#a0b0d0",
                                    bg=BG, font=('Segoe UI', 9))
        self.frame_label.pack(pady=(0, 4))

        nf = self._lframe(parent, "⏮️  Navigation")
        nav_row = tk.Frame(nf, bg=BG)
        nav_row.pack(fill="x", padx=6, pady=4)
        self._btn(nav_row, "◀◀ -10",  lambda: self._step_frame(-10),  "#334", width=8).pack(side="left", padx=2)
        self._btn(nav_row, "◀ -1",    lambda: self._step_frame(-1),   "#334", width=6).pack(side="left", padx=2)
        self._btn(nav_row, "+1 ▶",    lambda: self._step_frame(1),    "#334", width=6).pack(side="left", padx=2)
        self._btn(nav_row, "+10 ▶▶",  lambda: self._step_frame(10),   "#334", width=8).pack(side="left", padx=2)

        zc = self._lframe(parent, "🔍  Zoom Controls")
        zrow = tk.Frame(zc, bg=BG)
        zrow.pack(pady=(4, 2))
        self._btn(zrow, "  −  ", lambda: self.manual_zoom(0.8), "#334455", width=4).pack(side="left", padx=4)
        self.zoom_label = tk.Label(zrow, text="100%", fg="#e0e0e0", bg=BG,
                                   font=('Segoe UI', 10, 'bold'), width=7)
        self.zoom_label.pack(side="left")
        self._btn(zrow, "  +  ", lambda: self.manual_zoom(1.2), "#334455", width=4).pack(side="left", padx=4)

        zoom_presets = tk.Frame(zc, bg=BG)
        zoom_presets.pack(fill="x", padx=6, pady=(4, 2))
        for pct, factor in [("25%", 0.25), ("50%", 0.5), ("100%", 1.0), ("150%", 1.5), ("200%", 2.0)]:
            self._btn(zoom_presets, pct, lambda f=factor: self._set_zoom(f), "#223", width=4).pack(side="left", padx=1)

        self._btn(zc, "⟲  Reset View", self.reset_view, "#445566").pack(fill="x", padx=6, pady=(4, 6))

        ta = self._lframe(parent, "✏️  Track Attributes")

        tk.Label(ta, text="Track ID:", fg="#a0b0d0", bg=BG,
                 font=('Segoe UI', 9, 'bold')).pack(anchor="w", padx=6)
        self.track_dropdown = ttk.Combobox(ta, state="readonly", font=('Segoe UI', 9))
        self.track_dropdown.pack(fill="x", padx=6, pady=(2, 8))
        self.track_dropdown.bind("<<ComboboxSelected>>", self.load_attributes)

        tk.Label(ta, text="Attribute:", fg="#a0b0d0", bg=BG,
                 font=('Segoe UI', 9, 'bold')).pack(anchor="w", padx=6)
        self.attr_dropdown = ttk.Combobox(ta, state="readonly", font=('Segoe UI', 9))
        self.attr_dropdown.pack(fill="x", padx=6, pady=(2, 8))
        self.attr_dropdown.bind("<<ComboboxSelected>>", self.load_attr_value)

        tk.Label(ta, text="Value:", fg="#a0b0d0", bg=BG,
                 font=('Segoe UI', 9, 'bold')).pack(anchor="w", padx=6)
        self.attr_value_entry = tk.Entry(ta, bg="#0f3460", fg="white",
                                         insertbackground="white", relief="flat",
                                         font=('Segoe UI', 9))
        self.attr_value_entry.pack(fill="x", padx=6, pady=(2, 8))

        tk.Label(ta, text="Frame Range (e.g. 100-150,200):", fg="#a0b0d0", bg=BG,
                 font=('Segoe UI', 9, 'bold')).pack(anchor="w", padx=6)
        self.range_entry = tk.Entry(ta, bg="#0f3460", fg="white",
                                    insertbackground="white", relief="flat",
                                    font=('Segoe UI', 9))
        self.range_entry.pack(fill="x", padx=6, pady=(2, 8))

        self._btn(ta, "✅  Update Attribute", self.update_attribute,
                  "#e94560").pack(fill="x", padx=6, pady=(0, 4))
        self._btn(ta, "🔄  Reload Track List", self._reload_track_list,
                  "#4a90e2").pack(fill="x", padx=6, pady=(0, 8))

    def build_viewer_right(self, parent):
        info_bar = tk.Frame(parent, bg="#16213e", height=36)
        info_bar.pack(fill="x", pady=(0, 8))
        info_bar.pack_propagate(False)
        tk.Label(info_bar, text="🖱️ Scroll = Zoom at Cursor  |  Drag = Pan",
                 fg="#a0b0d0", bg="#16213e", font=('Segoe UI', 9)).pack(side="left", padx=12, pady=6)
        self.status_label = tk.Label(info_bar, text="No video loaded", fg="#e94560",
                                     bg="#16213e", font=('Segoe UI', 9, 'bold'))
        self.status_label.pack(side="right", padx=12)

        main_row = tk.Frame(parent, bg="#1a1a2e")
        main_row.pack(fill="both", expand=True)

        canvas_frame = tk.Frame(main_row, bg="#000000", relief="flat", bd=1)
        canvas_frame.pack(side="left", fill="both", expand=True)
        self.canvas = tk.Canvas(canvas_frame, bg="#0a0a0a", highlightthickness=0)
        self.canvas.pack(fill="both", expand=True)

        attr_panel = tk.Frame(main_row, bg="#16213e", width=260)
        attr_panel.pack(side="right", fill="y", padx=(6, 0))
        attr_panel.pack_propagate(False)

        tk.Label(attr_panel, text="📋 Live Attributes", fg="#e94560", bg="#16213e",
                 font=('Segoe UI', 10, 'bold')).pack(pady=(10, 4), padx=8, anchor="w")
        tk.Label(attr_panel, text="All tracks on current frame", fg="#667788",
                 bg="#16213e", font=('Segoe UI', 8)).pack(padx=8, anchor="w", pady=(0, 6))

        style = ttk.Style()
        style.configure("Attr.Treeview", background="#0f1e38", foreground="#dce8f8",
                        fieldbackground="#0f1e38", rowheight=22, font=('Segoe UI', 8))
        style.configure("Attr.Treeview.Heading", background="#0f3460", foreground="#e94560",
                        font=('Segoe UI', 8, 'bold'))
        style.map("Attr.Treeview", background=[('selected', '#1a4a80')])

        tree_frame = tk.Frame(attr_panel, bg="#16213e")
        tree_frame.pack(fill="both", expand=True, padx=6, pady=(0, 8))

        attr_ysb = ttk.Scrollbar(tree_frame, orient="vertical")
        self.attr_tree = ttk.Treeview(
            tree_frame,
            columns=("Track", "Label", "Attribute", "Value"),
            show="headings",
            style="Attr.Treeview",
            yscrollcommand=attr_ysb.set
        )
        attr_ysb.config(command=self.attr_tree.yview)
        attr_ysb.pack(side="right", fill="y")
        self.attr_tree.pack(fill="both", expand=True)

        for col, w in [("Track", 44), ("Label", 54), ("Attribute", 90), ("Value", 68)]:
            self.attr_tree.heading(col, text=col)
            self.attr_tree.column(col, anchor="w", width=w, stretch=True)

        self.attr_tree.tag_configure("even", background="#0f1e38")
        self.attr_tree.tag_configure("odd",  background="#132540")
        self.attr_tree.tag_configure("header", background="#1a3a60", foreground="#7fc8ff")

    def bind_canvas_events(self):
        self.canvas.bind("<Button-1>", self.on_drag_start)
        self.canvas.bind("<B1-Motion>", self.on_drag_motion)
        self.canvas.bind("<ButtonRelease-1>", self.on_drag_end)
        self.canvas.bind("<MouseWheel>", self.on_zoom)
        self.canvas.bind("<Button-4>", self.on_zoom)
        self.canvas.bind("<Button-5>", self.on_zoom)

    def on_drag_start(self, event):
        self.last_drag_x = event.x
        self.last_drag_y = event.y
        self.canvas.config(cursor="fleur")

    def on_drag_motion(self, event):
        if not self.video:
            return
        self.pan_x += (event.x - self.last_drag_x) / self.zoom_scale
        self.pan_y += (event.y - self.last_drag_y) / self.zoom_scale
        self.last_drag_x = event.x
        self.last_drag_y = event.y
        self._display_cached()

    def on_drag_end(self, event):
        self.canvas.config(cursor="")

    def on_zoom(self, event):
        if not self.video:
            return
        mx, my = event.x, event.y
        wx = (mx - self.pan_x) / self.zoom_scale
        wy = (my - self.pan_y) / self.zoom_scale
        factor = 1.2 if (event.delta > 0 or event.num == 4) else 1 / 1.2
        self.zoom_scale = max(0.05, min(self.zoom_scale * factor, 20.0))
        self.pan_x = mx - wx * self.zoom_scale
        self.pan_y = my - wy * self.zoom_scale
        self.zoom_label.config(text=f"{int(self.zoom_scale*100)}%")
        self._display_cached()

    def manual_zoom(self, factor):
        if not self.video:
            return
        cx = self.canvas.winfo_width() / 2
        cy = self.canvas.winfo_height() / 2
        wx = (cx - self.pan_x) / self.zoom_scale
        wy = (cy - self.pan_y) / self.zoom_scale
        self.zoom_scale = max(0.05, min(self.zoom_scale * factor, 20.0))
        self.pan_x = cx - wx * self.zoom_scale
        self.pan_y = cy - wy * self.zoom_scale
        self.zoom_label.config(text=f"{int(self.zoom_scale*100)}%")
        self._display_cached()

    def reset_view(self):
        self.zoom_scale = 1.0
        self.pan_x = 0.0
        self.pan_y = 0.0
        self.zoom_label.config(text="100%")
        self._display_cached()

    def _sync_tracks_from_xml(self):
        self.tracks = {}
        if not self.xml_root:
            return
        for track in self.xml_root.findall(".//track"):
            tid = int(track.get("id"))
            label = track.get("label", "")
            for box in track.findall("box"):
                if box.get("outside") == "1":
                    continue
                frame = int(box.get("frame"))
                self.tracks.setdefault(frame, []).append({
                    "track_id": tid,
                    "label": label,
                    "xtl": int(float(box.get("xtl"))),
                    "ytl": int(float(box.get("ytl"))),
                    "xbr": int(float(box.get("xbr"))),
                    "ybr": int(float(box.get("ybr"))),
                    "attributes": {a.get("name"): a.text for a in box.findall("attribute")}
                })

    def render_frame(self):
        if not self.video:
            self.canvas.delete("all")
            w, h = self.canvas.winfo_width(), self.canvas.winfo_height()
            self.canvas.create_text(w/2, h/2, text="Load a video to begin",
                                    fill="#333355", font=('Segoe UI', 18))
            return

        if self._cached_frame_index != self.current_frame:
            self.video.set(cv2.CAP_PROP_POS_FRAMES, self.current_frame)
            ret, frame = self.video.read()
            if not ret:
                return

            if self.current_frame in self.tracks:
                for obj in self.tracks[self.current_frame]:
                    tid  = obj["track_id"]
                    xtl, ytl, xbr, ybr = obj["xtl"], obj["ytl"], obj["xbr"], obj["ybr"]
                    color = (
                        (tid * 60 + 80)  % 256,
                        (tid * 100 + 40) % 256,
                        (tid * 140 + 20) % 256,
                    )
                    cv2.rectangle(frame, (xtl, ytl), (xbr, ybr), color, 2)

                    lines = [f"{obj.get('label', '?')}  #ID:{tid}"]
                    for k, v in obj.get("attributes", {}).items():
                        lines.append(f"  {k}: {v if v is not None else ''}")

                    font       = cv2.FONT_HERSHEY_SIMPLEX
                    font_scale = 0.48
                    font_thick = 1
                    line_h     = 16
                    pad        = 3

                    max_w = max(cv2.getTextSize(l, font, font_scale, font_thick)[0][0] for l in lines)
                    bg_h  = len(lines) * line_h + pad * 2
                    bg_y1 = max(ytl - bg_h - 2, 0)
                    bg_y2 = bg_y1 + bg_h
                    bg_x1 = xtl
                    bg_x2 = min(xtl + max_w + pad * 2, frame.shape[1] - 1)

                    overlay = frame.copy()
                    cv2.rectangle(overlay, (bg_x1, bg_y1), (bg_x2, bg_y2), (20, 20, 20), -1)
                    cv2.addWeighted(overlay, 0.55, frame, 0.45, 0, frame)

                    for i, line in enumerate(lines):
                        ty = bg_y1 + pad + (i + 1) * line_h - 3
                        cv2.putText(frame, line, (bg_x1 + pad + 1, ty + 1),
                                    font, font_scale, (0, 0, 0), font_thick + 1, cv2.LINE_AA)
                        txt_color = (255, 255, 255) if i == 0 else (200, 230, 255)
                        cv2.putText(frame, line, (bg_x1 + pad, ty),
                                    font, font_scale, txt_color, font_thick, cv2.LINE_AA)

            self._cached_annotated_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            self._cached_frame_index   = self.current_frame

        self._refresh_attr_table()
        self._display_cached()
        self.frame_label.config(text=f"Frame: {self.current_frame} / {self.total_frames - 1}")

    def _display_cached(self):
        if self._cached_annotated_rgb is None:
            return
        src = self._cached_annotated_rgb
        h_f, w_f = src.shape[:2]
        sw = max(1, int(w_f * self.zoom_scale))
        sh = max(1, int(h_f * self.zoom_scale))
        scaled = cv2.resize(src, (sw, sh), interpolation=cv2.INTER_LINEAR)
        img = Image.fromarray(scaled)
        self.current_image = ImageTk.PhotoImage(img)
        self.canvas.delete("all")
        self.canvas.create_image(int(self.pan_x), int(self.pan_y), anchor="nw", image=self.current_image)

    def load_zip(self):
        path = filedialog.askopenfilename(filetypes=[("ZIP files", "*.zip")])
        if not path:
            return
        with zipfile.ZipFile(path, 'r') as z:
            xml_file = next((f for f in z.namelist() if f.endswith(".xml")), None)
            if not xml_file:
                messagebox.showerror("Error", "No XML found in ZIP")
                return
            self.xml_content = z.read(xml_file)

        self.loaded_zip_path = path
        self.xml_root = ET.fromstring(self.xml_content)
        self._sync_tracks_from_xml()
        self._cached_frame_index = -1
        self._cached_annotated_rgb = None

        ids = sorted({obj["track_id"] for f in self.tracks for obj in self.tracks[f]})
        self.track_dropdown["values"] = ids
        self.status_label.config(text=f"ZIP: {os.path.basename(path)}")

        if self.video:
            self.render_frame()

        messagebox.showinfo("Loaded", f"CVAT ZIP loaded\n{len(ids)} tracks found")

    def load_video(self):
        path = filedialog.askopenfilename(filetypes=[("Video files", "*.mp4 *.avi *.mov")])
        if not path:
            return
        self.video = cv2.VideoCapture(path)
        self.total_frames = int(self.video.get(cv2.CAP_PROP_FRAME_COUNT))
        self.slider.config(to=max(0, self.total_frames - 1))
        self.current_frame = 0
        self.zoom_scale = 1.0
        self.pan_x, self.pan_y = 0.0, 0.0
        self._cached_frame_index = -1
        self._cached_annotated_rgb = None
        self.zoom_label.config(text="100%")
        self.status_label.config(text=f"Video: {os.path.basename(path)}  ({self.total_frames} frames)")
        self.render_frame()

    def slider_move(self, value):
        self.current_frame = int(float(value))
        self.render_frame()

    def jump_to_frame(self):
        try:
            f = int(self.frame_entry.get())
            if 0 <= f < self.total_frames:
                self.slider.set(f)
                self.current_frame = f
                self.render_frame()
        except:
            pass

    def load_attributes(self, event=None):
        if not self.xml_root:
            return
        tid = int(self.track_dropdown.get())
        names = set()
        for track in self.xml_root.findall(".//track"):
            if int(track.get("id")) == tid:
                for box in track.findall("box"):
                    for attr in box.findall("attribute"):
                        names.add(attr.get("name"))
        self.attr_dropdown["values"] = list(names)

    def load_attr_value(self, event=None):
        if not self.xml_root:
            return
        tid = int(self.track_dropdown.get())
        aname = self.attr_dropdown.get()
        for track in self.xml_root.findall(".//track"):
            if int(track.get("id")) == tid:
                for box in track.findall("box"):
                    for attr in box.findall("attribute"):
                        if attr.get("name") == aname:
                            self.attr_value_entry.delete(0, tk.END)
                            self.attr_value_entry.insert(0, attr.text or "")
                            return

    def _parse_ranges(self, text):
        ranges = []
        for part in text.split(","):
            part = part.strip()
            if "-" in part:
                a, b = map(int, part.split("-"))
                ranges.append((a, b))
            else:
                n = int(part)
                ranges.append((n, n))
        return ranges

    def update_attribute(self):
        try:
            tid = int(self.track_dropdown.get())
            aname = self.attr_dropdown.get()
            aval = self.attr_value_entry.get()
            range_text = self.range_entry.get().strip()
            ranges = self._parse_ranges(range_text) if range_text else None

            for track in self.xml_root.findall(".//track"):
                if int(track.get("id")) != tid:
                    continue
                for box in track.findall("box"):
                    fn = int(box.get("frame"))
                    if ranges and not any(s <= fn <= e for s, e in ranges):
                        continue
                    found = False
                    for attr in box.findall("attribute"):
                        if attr.get("name") == aname:
                            attr.text = aval
                            found = True
                    if not found:
                        na = ET.SubElement(box, "attribute")
                        na.set("name", aname)
                        na.text = aval

            self._sync_tracks_from_xml()
            self._cached_frame_index = -1
            self._cached_annotated_rgb = None
            self.render_frame()
            messagebox.showinfo("Updated", "Attribute updated successfully")

        except Exception as e:
            messagebox.showerror("Error", f"Update failed:\n{e}")

    def save_updated_zip(self):
        if not self.xml_root:
            messagebox.showerror("Error", "No CVAT ZIP loaded")
            return
        save_path = filedialog.asksaveasfilename(defaultextension=".zip", filetypes=[("ZIP files", "*.zip")])
        if not save_path:
            return
        updated = ET.tostring(self.xml_root, encoding="utf-8")
        with zipfile.ZipFile(self.loaded_zip_path, 'r') as orig:
            with zipfile.ZipFile(save_path, 'w') as new_z:
                for item in orig.infolist():
                    if item.filename.endswith(".xml"):
                        new_z.writestr(item.filename, updated)
                    else:
                        new_z.writestr(item, orig.read(item.filename))
        messagebox.showinfo("Saved", "Updated ZIP saved successfully")

    # ==============================
    # ANALYZER TAB
    # ==============================

    def build_analyzer_tab(self, parent):
        top = tk.Frame(parent, bg="#1a1a2e")
        top.pack(fill="x", padx=16, pady=12)

        self._btn(top, "📂  Add ZIP Files", self.analyzer_upload_zip, "#4a90e2").pack(side="left", padx=(0, 10))
        self._btn(top, "🔍  Run Analysis", self.run_analysis, "#e94560").pack(side="left", padx=(0, 10))
        self._btn(top, "🗑  Clear All", self.clear_analyzer, "#555").pack(side="left")

        self.analyzer_file_frame = tk.Frame(parent, bg="#16213e")
        self.analyzer_file_frame.pack(fill="x", padx=16, pady=(0, 10))

        hdr = tk.Frame(self.analyzer_file_frame, bg="#0f3460")
        hdr.pack(fill="x")
        tk.Label(hdr, text="File", fg="#e94560", bg="#0f3460",
                 font=('Segoe UI', 9, 'bold'), width=48, anchor="w").pack(side="left", padx=8, pady=4)
        tk.Label(hdr, text="Frame Range (e.g. 0-99,200-300  or leave blank for all)",
                 fg="#e94560", bg="#0f3460", font=('Segoe UI', 9, 'bold')).pack(side="left", padx=8)

        self.analyzer_scroll_frame = tk.Frame(self.analyzer_file_frame, bg="#16213e")
        self.analyzer_scroll_frame.pack(fill="x")

        table_wrap = tk.Frame(parent, bg="#1a1a2e")
        table_wrap.pack(fill="both", expand=True, padx=16, pady=(0, 10))

        ys = ttk.Scrollbar(table_wrap, orient="vertical")
        xs = ttk.Scrollbar(table_wrap, orient="horizontal")
        self.tree = ttk.Treeview(
            table_wrap,
            columns=("File", "Start", "End", "Boxes", "Overlaps", "CrowdFrames", "AvgMovement%"),
            show="headings",
            yscrollcommand=ys.set,
            xscrollcommand=xs.set
        )
        ys.config(command=self.tree.yview)
        xs.config(command=self.tree.xview)
        ys.pack(side="right", fill="y")
        xs.pack(side="bottom", fill="x")
        self.tree.pack(fill="both", expand=True)

        cols = {
            "File": 260, "Start": 80, "End": 80, "Boxes": 90,
            "Overlaps": 100, "CrowdFrames": 110, "AvgMovement%": 120
        }
        for col, w in cols.items():
            self.tree.heading(col, text=col)
            self.tree.column(col, anchor="center", width=w)

        self.tree.tag_configure("alt", background="#1c2c4a")

        footer = tk.Frame(parent, bg="#0f3460", height=42)
        footer.pack(fill="x")
        footer.pack_propagate(False)
        self.grand_total_label = tk.Label(footer, text="Grand Total Boxes: —",
                                          fg="#e94560", bg="#0f3460",
                                          font=('Segoe UI', 13, 'bold'))
        self.grand_total_label.pack(side="left", padx=20, pady=8)
        self.row_count_label = tk.Label(footer, text="", fg="#a0b0d0",
                                        bg="#0f3460", font=('Segoe UI', 10))
        self.row_count_label.pack(side="right", padx=20)

    def analyzer_upload_zip(self):
        files = filedialog.askopenfilenames(filetypes=[("ZIP Files", "*.zip")])
        for f in files:
            if f not in self.analyzer_zip_files:
                self.analyzer_zip_files.append(f)
                row = tk.Frame(self.analyzer_scroll_frame, bg="#16213e")
                row.pack(fill="x", pady=2)
                tk.Label(row, text=os.path.basename(f), fg="#e0e0e0", bg="#16213e",
                         font=('Segoe UI', 9), width=48, anchor="w").pack(side="left", padx=8)
                entry = tk.Entry(row, width=30, bg="#0f3460", fg="white",
                                 insertbackground="white", relief="flat", font=('Segoe UI', 9))
                entry.pack(side="left", padx=8)
                tk.Label(row, text="(blank = all frames)", fg="#666688",
                         bg="#16213e", font=('Segoe UI', 8)).pack(side="left")
                self.analyzer_range_entries[f] = entry

    def analyzer_parse_ranges(self, text, max_frame=None):
        if not text.strip():
            return None
        ranges = []
        for part in text.split(","):
            part = part.strip()
            if "-" not in part:
                messagebox.showerror("Invalid Range", f"Bad format: '{part}'\nUse e.g. 0-99")
                return "INVALID"
            try:
                a, b = map(int, part.split("-"))
                if a > b:
                    a, b = b, a
                if max_frame is not None and (a < 0 or b > max_frame):
                    messagebox.showerror("Out of Range", f"Range {a}-{b} exceeds valid 0-{max_frame}")
                    return "INVALID"
                ranges.append((a, b))
            except:
                messagebox.showerror("Invalid Range", f"Bad value: '{part}'")
                return "INVALID"
        return ranges

    def run_analysis(self):
        for row in self.tree.get_children():
            self.tree.delete(row)

        if not self.analyzer_zip_files:
            messagebox.showwarning("No Files", "Add ZIP files first")
            return

        total_all = 0
        row_idx = 0

        for zip_path in self.analyzer_zip_files:
            try:
                with zipfile.ZipFile(zip_path, 'r') as z:
                    xml_files = [f for f in z.namelist() if f.endswith(".xml")]
                    if not xml_files:
                        messagebox.showerror("Error", f"No XML in {os.path.basename(zip_path)}")
                        return
                    xml_content = z.read(xml_files[0]).decode("utf-8")
            except Exception as e:
                messagebox.showerror("Error", f"Failed to read ZIP:\n{e}")
                return

            temp = VideoTrackAnalyzer(xml_content)
            total_frames = temp.get_total_frames()
            max_frame = (total_frames - 1) if total_frames else None

            fname = os.path.basename(zip_path)
            range_text = self.analyzer_range_entries.get(zip_path, None)
            range_text = range_text.get() if range_text else ""

            frame_ranges = self.analyzer_parse_ranges(range_text, max_frame)
            if frame_ranges == "INVALID":
                return

            if frame_ranges:
                for r in frame_ranges:
                    analyzer = VideoTrackAnalyzer(xml_content, r)
                    detected_range, total, overlaps, crowd, movement = analyzer.parse()
                    s, e = detected_range
                    total_all += total
                    tag = "alt" if row_idx % 2 == 1 else ""
                    self.tree.insert("", "end", values=(fname, s, e, total, overlaps, crowd, f"{movement}%"), tags=(tag,))
                    row_idx += 1
            else:
                analyzer = VideoTrackAnalyzer(xml_content)
                detected_range, total, overlaps, crowd, movement = analyzer.parse()
                s, e = detected_range
                total_all += total
                tag = "alt" if row_idx % 2 == 1 else ""
                self.tree.insert("", "end", values=(fname, s, e, total, overlaps, crowd, f"{movement}%"), tags=(tag,))
                row_idx += 1

        self.grand_total_label.config(text=f"Grand Total Boxes: {total_all:,}")
        self.row_count_label.config(text=f"{row_idx} result row(s)")

    def clear_analyzer(self):
        for w in self.analyzer_scroll_frame.winfo_children():
            w.destroy()
        for row in self.tree.get_children():
            self.tree.delete(row)
        self.analyzer_zip_files.clear()
        self.analyzer_range_entries.clear()
        self.grand_total_label.config(text="Grand Total Boxes: —")
        self.row_count_label.config(text="")

    # ==============================
    # QC COMPARATOR TAB
    # ==============================

    def build_qc_tab(self, parent):
        BG = "#1a1a2e"
        PANEL = "#16213e"
        ACCENT = "#e94560"
        BLUE = "#4a90e2"
        DARK = "#0f3460"

        # ── Top: file selection ──
        file_panel = tk.Frame(parent, bg=PANEL)
        file_panel.pack(fill="x", padx=16, pady=(12, 6))

        tk.Label(file_panel, text="📂  File Selection", fg=ACCENT, bg=PANEL,
                 font=('Segoe UI', 10, 'bold')).grid(row=0, column=0, columnspan=4,
                                                      sticky="w", padx=10, pady=(8, 4))

        # AN row
        tk.Label(file_panel, text="Annotator (AN) ZIP:", fg="#a0b0d0", bg=PANEL,
                 font=('Segoe UI', 9, 'bold')).grid(row=1, column=0, sticky="w", padx=10, pady=4)
        self.qc_an_label = tk.Label(file_panel, text="No file selected",
                                    fg="#667788", bg=PANEL, font=('Segoe UI', 9),
                                    width=60, anchor="w")
        self.qc_an_label.grid(row=1, column=1, padx=6)
        self._btn(file_panel, "Browse…", self._qc_browse_an, BLUE, width=10).grid(row=1, column=2, padx=6)
        self._btn(file_panel, "⇅ Swap", self._qc_swap_files, "#556677", width=8).grid(row=1, column=3, rowspan=2, padx=10)

        # QC row
        tk.Label(file_panel, text="QC ZIP:", fg="#a0b0d0", bg=PANEL,
                 font=('Segoe UI', 9, 'bold')).grid(row=2, column=0, sticky="w", padx=10, pady=4)
        self.qc_qc_label = tk.Label(file_panel, text="No file selected",
                                    fg="#667788", bg=PANEL, font=('Segoe UI', 9),
                                    width=60, anchor="w")
        self.qc_qc_label.grid(row=2, column=1, padx=6)
        self._btn(file_panel, "Browse…", self._qc_browse_qc, BLUE, width=10).grid(row=2, column=2, padx=6)

        # Threshold row
        tk.Label(file_panel, text="Coord Threshold (px):", fg="#a0b0d0", bg=PANEL,
                 font=('Segoe UI', 9, 'bold')).grid(row=3, column=0, sticky="w", padx=10, pady=4)
        self.qc_threshold_entry = tk.Entry(file_panel, width=8, bg=DARK, fg="white",
                                           insertbackground="white", relief="flat",
                                           font=('Segoe UI', 9))
        self.qc_threshold_entry.insert(0, "2.0")
        self.qc_threshold_entry.grid(row=3, column=1, sticky="w", padx=6)

        # Buttons
        btn_row = tk.Frame(file_panel, bg=PANEL)
        btn_row.grid(row=4, column=0, columnspan=4, sticky="w", padx=8, pady=(6, 10))
        self._btn(btn_row, "▶  Run QC Comparison", self._run_qc_comparison, ACCENT).pack(side="left", padx=(0, 10))
        self._btn(btn_row, "🗑  Clear", self._clear_qc, "#555").pack(side="left")

        # ── Middle: summary cards ──
        self.qc_summary_frame = tk.Frame(parent, bg=BG)
        self.qc_summary_frame.pack(fill="x", padx=16, pady=(0, 8))

        # ── Bottom: detail table ──
        table_outer = tk.Frame(parent, bg=BG)
        table_outer.pack(fill="both", expand=True, padx=16, pady=(0, 8))

        # Filter bar above table
        filter_bar = tk.Frame(table_outer, bg=BG)
        filter_bar.pack(fill="x", pady=(0, 4))

        tk.Label(filter_bar, text="Filter:", fg="#a0b0d0", bg=BG,
                 font=('Segoe UI', 9)).pack(side="left", padx=(0, 6))
        self.qc_filter_var = tk.StringVar(value="All")
        for opt in ["All", "✅ OK", "🔁 Modified", "❌ Missing"]:
            tk.Radiobutton(filter_bar, text=opt, variable=self.qc_filter_var,
                           value=opt, bg=BG, fg="#a0b0d0", selectcolor=DARK,
                           activebackground=BG, activeforeground="white",
                           font=('Segoe UI', 9),
                           command=self._apply_qc_filter).pack(side="left", padx=4)

        tk.Label(filter_bar, text="  Search User/Label/Frame:",
                 fg="#a0b0d0", bg=BG, font=('Segoe UI', 9)).pack(side="left", padx=(12, 4))
        self.qc_search_var = tk.StringVar()
        self.qc_search_var.trace_add("write", lambda *a: self._apply_qc_filter())
        qc_search_entry = tk.Entry(filter_bar, textvariable=self.qc_search_var,
                                   width=20, bg=DARK, fg="white",
                                   insertbackground="white", relief="flat",
                                   font=('Segoe UI', 9))
        qc_search_entry.pack(side="left")

        # Table
        ys = ttk.Scrollbar(table_outer, orient="vertical")
        xs = ttk.Scrollbar(table_outer, orient="horizontal")

        self.qc_tree = ttk.Treeview(
            table_outer,
            columns=("UserID", "Label", "Frame", "Status", "CoordDiff", "AttrDiff", "AttrDetails"),
            show="headings",
            yscrollcommand=ys.set,
            xscrollcommand=xs.set
        )
        ys.config(command=self.qc_tree.yview)
        xs.config(command=self.qc_tree.xview)
        ys.pack(side="right", fill="y")
        xs.pack(side="bottom", fill="x")
        self.qc_tree.pack(fill="both", expand=True)

        col_widths = {
            "UserID": 130, "Label": 110, "Frame": 70,
            "Status": 140, "CoordDiff": 80, "AttrDiff": 80, "AttrDetails": 420
        }
        for col, w in col_widths.items():
            self.qc_tree.heading(col, text=col)
            self.qc_tree.column(col, anchor="w", width=w)

        self.qc_tree.tag_configure("ok",       background="#0d2b1a", foreground="#5ddc8a")
        self.qc_tree.tag_configure("modified", background="#2b1f0a", foreground="#f0c060")
        self.qc_tree.tag_configure("missing",  background="#2b0a0a", foreground="#f06060")
        self.qc_tree.tag_configure("alt_ok",   background="#0a2015", foreground="#5ddc8a")
        self.qc_tree.tag_configure("alt_mod",  background="#211800", foreground="#f0c060")
        self.qc_tree.tag_configure("alt_miss", background="#200808", foreground="#f06060")

        # Footer
        qc_footer = tk.Frame(parent, bg=DARK, height=36)
        qc_footer.pack(fill="x")
        qc_footer.pack_propagate(False)
        self.qc_row_count_label = tk.Label(qc_footer, text="No results yet",
                                           fg="#a0b0d0", bg=DARK,
                                           font=('Segoe UI', 9))
        self.qc_row_count_label.pack(side="left", padx=16, pady=8)
        self.qc_accuracy_footer = tk.Label(qc_footer, text="",
                                           fg=ACCENT, bg=DARK,
                                           font=('Segoe UI', 11, 'bold'))
        self.qc_accuracy_footer.pack(side="right", padx=16)

        # Internal store for all rows (before filtering)
        self._qc_all_rows = []

    def _qc_browse_an(self):
        path = filedialog.askopenfilename(filetypes=[("ZIP Files", "*.zip")])
        if path:
            self.an_zip_path = path
            self.qc_an_label.config(text=os.path.basename(path), fg="#e0e0e0")

    def _qc_browse_qc(self):
        path = filedialog.askopenfilename(filetypes=[("ZIP Files", "*.zip")])
        if path:
            self.qc_zip_path = path
            self.qc_qc_label.config(text=os.path.basename(path), fg="#e0e0e0")

    def _qc_swap_files(self):
        """Swap AN and QC file paths and labels."""
        self.an_zip_path, self.qc_zip_path = self.qc_zip_path, self.an_zip_path
        an_text = self.qc_an_label.cget("text")
        qc_text = self.qc_qc_label.cget("text")
        an_fg   = self.qc_an_label.cget("fg")
        qc_fg   = self.qc_qc_label.cget("fg")
        self.qc_an_label.config(text=qc_text, fg=qc_fg)
        self.qc_qc_label.config(text=an_text, fg=an_fg)

    def _run_qc_comparison(self):
        if not self.qc_zip_path or not self.an_zip_path:
            messagebox.showwarning("Missing Files", "Please select both AN and QC ZIP files.")
            return

        try:
            threshold = float(self.qc_threshold_entry.get())
        except ValueError:
            messagebox.showerror("Invalid Threshold", "Threshold must be a number (e.g. 2.0)")
            return

        try:
            root_AN = load_xml_root_from_zip_obj(self.an_zip_path)
            root_QC = load_xml_root_from_zip_obj(self.qc_zip_path)
        except Exception as e:
            messagebox.showerror("Load Error", str(e))
            return

        # Parse both — QC is the reference (truth), AN is what annotator produced
        data_QC = parse_cvat_xml_for_qc(root_QC)
        data_AN = parse_cvat_xml_for_qc(root_AN)

        # Pass file basenames for labeled AttrDetails output
        qc_name = os.path.basename(self.qc_zip_path)
        an_name = os.path.basename(self.an_zip_path)

        results = self._run_comparison_with_threshold(data_QC, data_AN, threshold, qc_name, an_name)

        # Store all rows
        self._qc_all_rows = results["detail_rows"]

        # Refresh summary cards
        self._render_qc_summary(results)

        # Populate table
        self._apply_qc_filter()

        # Footer
        self.qc_accuracy_footer.config(
            text=f"Accuracy: {results['accuracy']}%   |   Error: {results['error_pct']}%"
        )

    def _run_comparison_with_threshold(self, data_QC: Dict, data_AN: Dict,
                                       threshold: float,
                                       qc_name: str = "QC", an_name: str = "AN") -> dict:
        """Compare data_QC (reference) vs data_AN (annotator). Labels diffs with actual filenames."""
        total_frames = 0
        missing_frames = 0
        total_boxes = 0
        missing_boxes = 0
        modified_boxes = 0
        total_attr_diff = 0
        detail_rows = []

        for user_id, labels in data_QC.items():
            for label, frames in labels.items():
                for frame_no, qc_boxes in frames.items():
                    total_frames += 1
                    an_boxes = data_AN.get(user_id, {}).get(label, {}).get(frame_no)

                    if an_boxes is None:
                        missing_frames += 1
                        missing_boxes += len(qc_boxes)
                        detail_rows.append((user_id, label, frame_no,
                                            "❌ Missing Frame", 0, 0,
                                            f"Frame exists in {qc_name} but not in {an_name}"))
                        continue

                    total_boxes += len(qc_boxes)

                    for i, qc_box in enumerate(qc_boxes):
                        if i >= len(an_boxes):
                            missing_boxes += 1
                            detail_rows.append((user_id, label, frame_no,
                                                f"❌ Missing Box #{i}", 0, 0,
                                                f"Box #{i} in {qc_name} has no match in {an_name}"))
                            continue

                        an_box = an_boxes[i]
                        coord_diff, attr_diff, attr_details = compare_boxes_qc(qc_box, an_box, threshold)

                        if coord_diff > 0 or attr_diff > 0:
                            modified_boxes += 1
                            total_attr_diff += attr_diff
                            # Label diffs with actual file names so swapping is visible
                            details_str = "; ".join(
                                f"{k}: {qc_name}={qv} → {an_name}={av}"
                                for k, qv, av in attr_details
                            )
                            detail_rows.append((user_id, label, frame_no,
                                                f"🔁 Modified Box #{i}",
                                                coord_diff, attr_diff, details_str))
                        else:
                            detail_rows.append((user_id, label, frame_no,
                                                f"✅ OK Box #{i}", 0, 0, ""))

        total_errors = missing_boxes + modified_boxes
        error_pct = round((total_errors / total_boxes * 100), 2) if total_boxes > 0 else 0.0
        accuracy  = round(100 - error_pct, 2) if total_boxes > 0 else 0.0

        return {
            "total_frames":    total_frames,
            "missing_frames":  missing_frames,
            "total_boxes":     total_boxes,
            "missing_boxes":   missing_boxes,
            "modified_boxes":  modified_boxes,
            "total_attr_diff": total_attr_diff,
            "total_errors":    total_errors,
            "error_pct":       error_pct,
            "accuracy":        accuracy,
            "detail_rows":     detail_rows,
        }

    def _render_qc_summary(self, results: dict):
        """Draw metric cards in the summary frame."""
        for w in self.qc_summary_frame.winfo_children():
            w.destroy()

        BG    = "#1a1a2e"
        PANEL = "#16213e"
        DARK  = "#0f3460"

        cards = [
            ("📦 Total Boxes",    str(results["total_boxes"]),    "#4a90e2"),
            ("❌ Missing Boxes",  str(results["missing_boxes"]),  "#e94560"),
            ("🔁 Modified Boxes", str(results["modified_boxes"]), "#f0a030"),
            ("⚠ Attr Diffs",     str(results["total_attr_diff"]), "#c070f0"),
            ("🎯 Accuracy",       f"{results['accuracy']}%",      "#27ae60"),
            ("💥 Error %",        f"{results['error_pct']}%",     "#e94560"),
        ]

        for title, value, color in cards:
            card = tk.Frame(self.qc_summary_frame, bg=PANEL, relief="flat", bd=1)
            card.pack(side="left", padx=6, pady=6, ipadx=12, ipady=8)
            tk.Label(card, text=value, fg=color, bg=PANEL,
                     font=('Segoe UI', 18, 'bold')).pack()
            tk.Label(card, text=title, fg="#a0b0d0", bg=PANEL,
                     font=('Segoe UI', 8)).pack()

    def _apply_qc_filter(self):
        """Filter and re-populate the QC detail table."""
        for row in self.qc_tree.get_children():
            self.qc_tree.delete(row)

        filter_val = self.qc_filter_var.get()
        search_val = self.qc_search_var.get().strip().lower()

        shown = 0
        for idx, row in enumerate(self._qc_all_rows):
            user_id, label, frame_no, status, coord_diff, attr_diff, details = row

            # Status filter
            if filter_val == "✅ OK" and "✅" not in status:
                continue
            if filter_val == "🔁 Modified" and "🔁" not in status:
                continue
            if filter_val == "❌ Missing" and "❌" not in status:
                continue

            # Search filter
            if search_val:
                haystack = f"{user_id} {label} {frame_no} {status} {details}".lower()
                if search_val not in haystack:
                    continue

            # Pick row color tag
            if "✅" in status:
                tag = "ok" if idx % 2 == 0 else "alt_ok"
            elif "🔁" in status:
                tag = "modified" if idx % 2 == 0 else "alt_mod"
            else:
                tag = "missing" if idx % 2 == 0 else "alt_miss"

            self.qc_tree.insert("", "end",
                values=(user_id, label, frame_no, status,
                        coord_diff if coord_diff else "",
                        attr_diff  if attr_diff  else "",
                        details),
                tags=(tag,))
            shown += 1

        total = len(self._qc_all_rows)
        self.qc_row_count_label.config(
            text=f"Showing {shown} of {total} rows"
        )

    def _clear_qc(self):
        self.qc_zip_path = None
        self.an_zip_path = None
        self.qc_an_label.config(text="No file selected", fg="#667788")
        self.qc_qc_label.config(text="No file selected", fg="#667788")
        self.qc_threshold_entry.delete(0, tk.END)
        self.qc_threshold_entry.insert(0, "2.0")
        self._qc_all_rows = []
        for row in self.qc_tree.get_children():
            self.qc_tree.delete(row)
        for w in self.qc_summary_frame.winfo_children():
            w.destroy()
        self.qc_row_count_label.config(text="No results yet")
        self.qc_accuracy_footer.config(text="")
        self.qc_filter_var.set("All")
        self.qc_search_var.set("")

    # ==============================
    # HELPERS
    # ==============================

    def _refresh_attr_table(self):
        if not hasattr(self, 'attr_tree'):
            return
        self.attr_tree.delete(*self.attr_tree.get_children())

        objs = self.tracks.get(self.current_frame, [])
        row_idx = 0
        for obj in objs:
            tid   = obj["track_id"]
            label = obj.get("label", "?")
            attrs = obj.get("attributes", {})

            if not attrs:
                tag = "even" if row_idx % 2 == 0 else "odd"
                self.attr_tree.insert("", "end", values=(f"#{tid}", label, "—", "—"), tags=(tag,))
                row_idx += 1
            else:
                for i, (k, v) in enumerate(attrs.items()):
                    tag = "even" if row_idx % 2 == 0 else "odd"
                    t_display = f"#{tid}" if i == 0 else ""
                    l_display = label    if i == 0 else ""
                    self.attr_tree.insert("", "end",
                        values=(t_display, l_display, k, v if v is not None else ""),
                        tags=(tag,))
                    row_idx += 1

    def _step_frame(self, delta):
        if not self.video:
            return
        new_frame = max(0, min(self.current_frame + delta, self.total_frames - 1))
        self.current_frame = new_frame
        self.slider.set(new_frame)
        self.render_frame()

    def _set_zoom(self, factor):
        if not self.video:
            return
        cx = self.canvas.winfo_width() / 2
        cy = self.canvas.winfo_height() / 2
        wx = (cx - self.pan_x) / self.zoom_scale
        wy = (cy - self.pan_y) / self.zoom_scale
        self.zoom_scale = factor
        self.pan_x = cx - wx * self.zoom_scale
        self.pan_y = cy - wy * self.zoom_scale
        self.zoom_label.config(text=f"{int(self.zoom_scale*100)}%")
        self.render_frame()

    def _reload_track_list(self):
        if not self.xml_root:
            return
        ids = sorted({obj["track_id"] for f in self.tracks for obj in self.tracks[f]})
        self.track_dropdown["values"] = ids
        messagebox.showinfo("Reloaded", f"{len(ids)} tracks available")

    def _btn(self, parent, text, cmd, color, width=None):
        kw = dict(text=text, command=cmd, bg=color, fg="white",
                  font=('Segoe UI', 9, 'bold'), relief="flat", padx=12, pady=6,
                  cursor="hand2", activebackground=color, activeforeground="white")
        if width:
            kw["width"] = width
        return tk.Button(parent, **kw)

    def _lframe(self, parent, title, expand=False):
        lf = tk.LabelFrame(parent, text=title, fg="#e94560", bg="#16213e",
                           font=('Segoe UI', 9, 'bold'), relief="flat", bd=1, pady=6)
        lf.pack(fill="x", padx=10, pady=(0, 10))
        return lf

    def _section(self, parent, title, buttons):
        lf = self._lframe(parent, title)
        for label, cmd, color in buttons:
            self._btn(lf, label, cmd, color).pack(fill="x", padx=8, pady=3)


if __name__ == "__main__":
    root = tk.Tk()
    app = CVATAllInOne(root)
    root.mainloop()
