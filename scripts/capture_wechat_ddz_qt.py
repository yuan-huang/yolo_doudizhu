from __future__ import annotations

import sys
from datetime import datetime
from pathlib import Path
from typing import Any, Callable

import cv2
from PySide6.QtCore import QPointF, QRectF, QTimer, Qt
from PySide6.QtGui import (
    QCloseEvent,
    QColor,
    QFont,
    QImage,
    QPainter,
    QPen,
    QPixmap,
)
from PySide6.QtWidgets import (
    QApplication,
    QCheckBox,
    QComboBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMainWindow,
    QPlainTextEdit,
    QPushButton,
    QSplitter,
    QTabWidget,
    QTreeWidget,
    QTreeWidgetItem,
    QVBoxLayout,
    QWidget,
)

from scripts.capture_wechat_ddz import (
    WINDOW_MIN_WH,
    WINDOW_STRIDE_PX,
    _filter_windows,
    _grab_window_content_bgr,
    _move_resize_window,
    _open_folder,
    _parse_region_xyxy,
    _snap_wh_to_stride32,
    _window_client_rect,
    _window_rect,
    _window_wh_stride32_ok,
    _yolo_stride32_hint,
    discover_runs_detect_weights,
    pad_bgr_to_stride32_bottom_right,
    user32,
)
from src.window_opencv_match import (
    batch_match_raw_directory,
    default_rois,
    draw_matches,
    format_batch_summary,
    format_match_line,
    load_templates,
    match_frame,
)


def _import_yinfer():
    root = Path(__file__).resolve().parents[1]
    src = root / "src"
    if str(src) not in sys.path:
        sys.path.insert(0, str(src))
    import window_yolo_infer as yinfer

    return yinfer


def _to_qpixmap(bgr: Any) -> QPixmap:
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    h, w = rgb.shape[:2]
    img = QImage(rgb.data, w, h, 3 * w, QImage.Format.Format_RGB888)
    return QPixmap.fromImage(img.copy())


def _set_label_bgr_scaled(label: QLabel, bgr: Any) -> None:
    pm = _to_qpixmap(bgr).scaled(
        label.size(),
        Qt.AspectRatioMode.KeepAspectRatio,
        Qt.TransformationMode.SmoothTransformation,
    )
    label.setPixmap(pm)


def _yolo_overlay_label(model: Any, cls_id: int, conf: float) -> str:
    names = getattr(model, "names", None)
    cls_name = str(cls_id)
    try:
        if isinstance(names, dict):
            cls_name = str(names.get(cls_id, cls_id))
        elif isinstance(names, (list, tuple)) and 0 <= cls_id < len(names):
            cls_name = str(names[cls_id])
    except Exception:
        pass
    return f"{cls_name} {conf:.2f}"


class YoloOverlayWindow(QWidget):
    """透明置顶窗口，叠在目标游戏客户区上绘制检测框（与 tk 版「透明层叠框」一致）。"""

    def __init__(self) -> None:
        super().__init__(
            None,
            Qt.WindowType.FramelessWindowHint
            | Qt.WindowType.WindowStaysOnTopHint
            | Qt.WindowType.Tool,
        )
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, True)
        self.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents, True)
        self.setAttribute(Qt.WidgetAttribute.WA_ShowWithoutActivating, True)
        self._boxes: list[tuple[float, float, float, float, str]] = []
        self._regions: list[tuple[float, float, float, float, str, tuple[int, int, int]]] = []

    def set_overlay_geometry_and_data(
        self,
        screen_left: int,
        screen_top: int,
        client_w: int,
        client_h: int,
        logic_w: int,
        logic_h: int,
        boxes: list[tuple[float, float, float, float, str]],
        region_specs: list[dict],
    ) -> None:
        sx = client_w / float(max(1, logic_w))
        sy = client_h / float(max(1, logic_h))
        self.setGeometry(int(screen_left), int(screen_top), int(client_w), int(client_h))
        self._boxes = [
            (x1 * sx, y1 * sy, x2 * sx, y2 * sy, lab) for x1, y1, x2, y2, lab in boxes
        ]
        self._regions = []
        for it in region_specs:
            rx1, ry1, rx2, ry2 = it["rect"]
            self._regions.append(
                (rx1 * sx, ry1 * sy, rx2 * sx, ry2 * sy, str(it["name"]), it["bgr"])
            )
        self.show()
        self.raise_()
        self.update()

    def paintEvent(self, event) -> None:
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        p.fillRect(self.rect(), QColor(0, 0, 0, 0))
        p.setFont(QFont("Microsoft YaHei UI", 8))
        for x1, y1, x2, y2, lab in self._boxes:
            p.setPen(QPen(QColor(0, 255, 102), 2))
            p.setBrush(Qt.BrushStyle.NoBrush)
            p.drawRect(QRectF(x1, y1, x2 - x1, y2 - y1))
            p.setPen(QColor(240, 255, 240))
            p.drawText(QPointF(x1 + 2, max(11.0, y1 - 2)), lab)
        for x1, y1, x2, y2, name, bgr in self._regions:
            b, g, r = bgr
            p.setPen(QPen(QColor(int(r), int(g), int(b)), 2))
            p.setBrush(Qt.BrushStyle.NoBrush)
            p.drawRect(QRectF(x1, y1, x2 - x1, y2 - y1))
            p.drawText(QPointF(x1 + 3, max(13.0, y1 - 3)), name)


def _draw_region_specs_bgr(image_bgr: Any, specs: list[dict]) -> Any:
    vis = image_bgr.copy()
    for it in specs:
        x1, y1, x2, y2 = it["rect"]
        color = it["bgr"]
        name = it["name"]
        cv2.rectangle(vis, (x1, y1), (x2, y2), color, 2)
        cv2.putText(
            vis,
            name,
            (x1 + 4, max(18, y1 - 6)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            color,
            2,
            cv2.LINE_AA,
        )
    return vis


def _collect_region_specs(
    frame_w: int,
    frame_h: int,
    rows: list[tuple[str, str, tuple[int, int, int]]],
    on_error: Callable[[str], None] | None,
) -> list[dict]:
    specs: list[dict] = []
    for name, raw, bgr in rows:
        s = raw.strip()
        if not s:
            continue
        try:
            rect = _parse_region_xyxy(s, frame_w, frame_h)
        except ValueError as e:
            if on_error:
                on_error(f"{name} 配置错误：{e}")
            continue
        if rect is None:
            continue
        specs.append({"name": name, "rect": rect, "bgr": bgr})
    return specs


def _log_detect_brief(
    model: Any, result_obj: Any, append_fn: Callable[[str], None], *, prefix: str
) -> None:
    boxes = getattr(result_obj, "boxes", None)
    if boxes is None:
        append_fn(f"{prefix}：无可读检测框信息")
        return
    n = len(boxes)
    append_fn(f"{prefix}：检测到 {n} 个目标")
    if n <= 0:
        return
    for i, box in enumerate(boxes, start=1):
        try:
            x1, y1, x2, y2 = box.xyxy[0].tolist()
            cls_id = int(box.cls[0].item()) if hasattr(box, "cls") else -1
            conf = float(box.conf[0].item()) if hasattr(box, "conf") else 0.0
            label = _yolo_overlay_label(model, cls_id, conf)
            append_fn(
                f"  #{i} {label} box=({int(x1)},{int(y1)})-({int(x2)},{int(y2)})"
            )
        except Exception:
            append_fn(f"  #{i} 结果解析失败")


def _log_region_hits(
    model: Any,
    result_obj: Any,
    specs: list[dict],
    append_fn: Callable[[str], None],
    *,
    prefix: str,
) -> None:
    if not specs:
        return
    boxes = getattr(result_obj, "boxes", None)
    if boxes is None:
        append_fn(f"{prefix}：区域统计不可用（无 boxes）")
        return
    hits: dict[str, list[str]] = {it["name"]: [] for it in specs}
    for box in boxes:
        try:
            x1, y1, x2, y2 = box.xyxy[0].tolist()
            cx = 0.5 * (x1 + x2)
            cy = 0.5 * (y1 + y2)
            cls_id = int(box.cls[0].item()) if hasattr(box, "cls") else -1
            conf = float(box.conf[0].item()) if hasattr(box, "conf") else 0.0
            label = _yolo_overlay_label(model, cls_id, conf)
        except Exception:
            continue
        for it in specs:
            rx1, ry1, rx2, ry2 = it["rect"]
            if rx1 <= cx <= rx2 and ry1 <= cy <= ry2:
                hits[it["name"]].append(label)
                break
    append_fn(f"{prefix}：区域命中统计")
    for it in specs:
        nm = it["name"]
        arr = hits.get(nm, [])
        if not arr:
            append_fn(f"  - {nm}: 0")
        else:
            append_fn(f"  - {nm}: {len(arr)} -> {', '.join(arr)}")


class CaptureWechatDdzWindow(QMainWindow):
    def __init__(self) -> None:
        super().__init__()
        self.project_root = Path(__file__).resolve().parents[1]
        self.capture_dir = self.project_root / "captures" / "raw"
        self.template_dir = self.project_root / "captures" / "qp"
        self.capture_dir.mkdir(parents=True, exist_ok=True)
        self.template_dir.mkdir(parents=True, exist_ok=True)

        self.windows: list[tuple[int, str, int]] = []
        self.picked_hwnd: int | None = None
        self.templates: list = []
        self.cv_timer = QTimer(self)
        self.cv_timer.setSingleShot(True)
        self.cv_timer.timeout.connect(self._opencv_tick)
        self._opencv_live = False

        self.capture_auto_timer = QTimer(self)
        self.capture_auto_timer.setSingleShot(True)
        self.capture_auto_timer.timeout.connect(self._capture_auto_tick)
        self._capture_auto_live = False

        self.yolo_timer = QTimer(self)
        self.yolo_timer.setSingleShot(True)
        self.yolo_timer.timeout.connect(self._yolo_tick)
        self.yolo_model: Any = None
        self.infer_weights_key: str | None = None
        self.yolo_infer_running = False
        self.yolo_stride32_logged = False
        self._yolo_delay_ms = 200
        self.weight_paths_by_label: dict[str, Path] = {}
        self._yolo_overlay_win: YoloOverlayWindow | None = None

        self.setWindowTitle("窗口截图采集 · 欢乐斗地主 / 微信")
        self.resize(1120, 900)
        self._build_ui()
        self._bind_events()
        self._rebuild_weights_combo(preserve=False)
        self._set_status("就绪")

    def _build_ui(self) -> None:
        root = QWidget(self)
        self.setCentralWidget(root)
        main_layout = QVBoxLayout(root)

        self._build_common_window_bar(main_layout)

        self.tabs = QTabWidget()
        main_layout.addWidget(self.tabs, 1)

        self.tab_capture = self._build_capture_tab()
        self.tab_yolo = self._build_yolo_tab()
        self.tab_opencv = self._build_opencv_tab()
        self.tabs.addTab(self.tab_capture, "窗口素材采集")
        self.tabs.addTab(self.tab_yolo, "yolo实时监测")
        self.tabs.addTab(self.tab_opencv, "opencv实时监测")

        self.lbl_status = QLabel("就绪")
        self.lbl_status.setStyleSheet("color: #333;")
        main_layout.addWidget(self.lbl_status)

    def _build_common_window_bar(self, main_layout: QVBoxLayout) -> None:
        """各标签页共用的目标窗口：按标题（或 PID）筛选进程并单选。"""
        lbl_hint = QLabel(
            "公共 · 目标窗口：在「标题关键词」中输入子串，点「搜索窗口」列出匹配项；"
            "单击某行将其设为当前目标（YOLO / OpenCV / 截屏均使用该窗口）。"
        )
        lbl_hint.setWordWrap(True)
        lbl_hint.setStyleSheet("color:#666;font-size:12px;")
        main_layout.addWidget(lbl_hint)

        row_kw = QHBoxLayout()
        row_kw.addWidget(QLabel("标题关键词"))
        self.edit_keyword = QLineEdit("腾讯欢乐斗地主")
        row_kw.addWidget(self.edit_keyword, 1)
        self.btn_search_window = QPushButton("搜索窗口")
        row_kw.addWidget(self.btn_search_window)
        main_layout.addLayout(row_kw)

        self.tree_windows = QTreeWidget()
        self.tree_windows.setColumnCount(3)
        self.tree_windows.setHeaderLabels(["选中", "PID", "窗口标题"])
        self.tree_windows.setUniformRowHeights(True)
        self.tree_windows.setRootIsDecorated(False)
        self.tree_windows.setVerticalScrollBarPolicy(
            Qt.ScrollBarPolicy.ScrollBarAsNeeded
        )
        # 约 5 行数据 + 表头（再略留边线像素）
        _rows_visible = 5
        _row_px = self.tree_windows.fontMetrics().height() + 4
        _hdr_px = max(
            22, self.tree_windows.header().minimumSizeHint().height()
        )
        self.tree_windows.setFixedHeight(_hdr_px + _rows_visible * _row_px + 6)
        main_layout.addWidget(self.tree_windows)

    def _build_capture_tab(self) -> QWidget:
        page = QWidget()
        layout = QVBoxLayout(page)

        row_out = QHBoxLayout()
        row_out.addWidget(QLabel("保存目录"))
        self.edit_output_dir = QLineEdit(str(self.capture_dir))
        row_out.addWidget(self.edit_output_dir, 1)
        self.btn_open_output_dir = QPushButton("打开目录")
        row_out.addWidget(self.btn_open_output_dir)
        self.btn_capture_one = QPushButton("截一张")
        row_out.addWidget(self.btn_capture_one)
        layout.addLayout(row_out)

        row_win = QHBoxLayout()
        row_win.addWidget(QLabel("外框宽"))
        self.edit_fix_w = QLineEdit("1280")
        self.edit_fix_w.setMaximumWidth(80)
        row_win.addWidget(self.edit_fix_w)
        row_win.addWidget(QLabel("外框高"))
        self.edit_fix_h = QLineEdit("640")
        self.edit_fix_h.setMaximumWidth(80)
        row_win.addWidget(self.edit_fix_h)
        self.btn_resize_window = QPushButton("调整窗口")
        row_win.addWidget(self.btn_resize_window)
        self.btn_get_window_size = QPushButton("获取窗口尺寸")
        row_win.addWidget(self.btn_get_window_size)
        row_win.addStretch(1)
        layout.addLayout(row_win)
        hint_win = QLabel(
            "「调整窗口」按外框宽高改变目标窗口（左上角不动），宽、高须为 32 的倍数。"
            "「获取窗口尺寸」读取当前外框并四舍五入到 32 倍数填入。"
        )
        hint_win.setWordWrap(True)
        hint_win.setStyleSheet("color:#666;font-size:12px;")
        layout.addWidget(hint_win)

        row_iv = QHBoxLayout()
        row_iv.addWidget(QLabel("定时间隔(秒)"))
        self.edit_capture_interval_sec = QLineEdit("2")
        self.edit_capture_interval_sec.setMaximumWidth(72)
        row_iv.addWidget(self.edit_capture_interval_sec)
        hint_iv = QLabel("（≥0.5，开始后按该间隔连拍至停止）")
        hint_iv.setStyleSheet("color:#666;")
        row_iv.addWidget(hint_iv)
        self.btn_toggle_capture_auto = QPushButton("开始定时截屏")
        row_iv.addWidget(self.btn_toggle_capture_auto)
        row_iv.addStretch(1)
        layout.addLayout(row_iv)

        layout.addWidget(QLabel("采集日志"))
        self.text_capture_log = QPlainTextEdit()
        self.text_capture_log.setReadOnly(True)
        self.text_capture_log.setMinimumHeight(140)
        layout.addWidget(self.text_capture_log, 1)
        return page

    def _build_yolo_tab(self) -> QWidget:
        page = QWidget()
        layout = QVBoxLayout(page)
        layout.addWidget(
            QLabel(
                "识别输入：当前勾选窗口客户区截图；非 32 倍数时底/右补黑后再推理（与原版一致）。"
            )
        )

        row_w = QHBoxLayout()
        row_w.addWidget(QLabel("模型权重"))
        self.combo_weights = QComboBox()
        self.combo_weights.setMinimumWidth(420)
        row_w.addWidget(self.combo_weights, 1)
        self.btn_refresh_weights = QPushButton("刷新")
        row_w.addWidget(self.btn_refresh_weights)
        layout.addLayout(row_w)

        row_p = QHBoxLayout()
        row_p.addWidget(QLabel("延迟(ms)"))
        self.edit_infer_delay_ms = QLineEdit("200")
        self.edit_infer_delay_ms.setMaximumWidth(72)
        row_p.addWidget(self.edit_infer_delay_ms)
        row_p.addWidget(QLabel("imgsz"))
        self.edit_infer_sz = QLineEdit("640")
        self.edit_infer_sz.setMaximumWidth(56)
        row_p.addWidget(self.edit_infer_sz)
        row_p.addWidget(QLabel("conf"))
        self.edit_infer_conf = QLineEdit("0.25")
        self.edit_infer_conf.setMaximumWidth(56)
        row_p.addWidget(self.edit_infer_conf)
        row_p.addWidget(QLabel("device"))
        self.edit_infer_dev = QLineEdit("cuda")
        self.edit_infer_dev.setMaximumWidth(80)
        row_p.addWidget(self.edit_infer_dev)
        row_p.addStretch(1)
        layout.addLayout(row_p)

        grp = QWidget()
        gl = QVBoxLayout(grp)
        gl.addWidget(QLabel("多区域（比例或像素 x1,y1,x2,y2）"))
        self.edit_region_me = QLineEdit("0.0000,0.6,1.0,0.92")
        self.edit_region_my_play = QLineEdit("0.00,0.45,1,0.6")
        self.edit_region_up = QLineEdit("0.0,0.2,0.5,0.45")
        self.edit_region_down = QLineEdit("0.5,0.2,1,0.45")
        for lab, w in (
            ("我的手牌", self.edit_region_me),
            ("我的出牌", self.edit_region_my_play),
            ("上家区间", self.edit_region_up),
            ("下家区间", self.edit_region_down),
        ):
            r = QHBoxLayout()
            r.addWidget(QLabel(lab))
            r.addWidget(w, 1)
            gl.addLayout(r)
        layout.addWidget(grp)

        row_b = QHBoxLayout()
        self.btn_load_model = QPushButton("加载模型")
        self.btn_unload_model = QPushButton("卸载模型")
        self.btn_toggle_infer = QPushButton("开始识别")
        self.btn_infer_one = QPushButton("测试一张识别")
        self.btn_preview_yolo = QPushButton("预览一帧")
        row_b.addWidget(self.btn_load_model)
        row_b.addWidget(self.btn_unload_model)
        row_b.addWidget(self.btn_toggle_infer)
        row_b.addWidget(self.btn_infer_one)
        row_b.addWidget(self.btn_preview_yolo)
        layout.addLayout(row_b)
        row_ov = QHBoxLayout()
        self.chk_yolo_game_overlay = QCheckBox("游戏窗口上叠框（透明置顶，与识别同步）")
        self.chk_yolo_game_overlay.setChecked(True)
        row_ov.addWidget(self.chk_yolo_game_overlay)
        row_ov.addStretch(1)
        layout.addLayout(row_ov)
        hint_ov = QLabel(
            "右侧为应用内缩略预览；勾选后会在「目标窗口」客户区上再叠一层检测框。"
            "若全屏游戏被挡，可取消勾选或退出全屏。"
        )
        hint_ov.setWordWrap(True)
        hint_ov.setStyleSheet("color:#666;font-size:12px;")
        layout.addWidget(hint_ov)

        split = QSplitter(Qt.Orientation.Horizontal)
        self.text_yolo = QPlainTextEdit()
        self.text_yolo.setReadOnly(True)
        split.addWidget(self.text_yolo)
        self.lbl_yolo_preview = QLabel("尚未生成预览")
        self.lbl_yolo_preview.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.lbl_yolo_preview.setMinimumWidth(360)
        self.lbl_yolo_preview.setStyleSheet(
            "background:#111;color:#ddd;border:1px solid #444;min-height:280px;"
        )
        split.addWidget(self.lbl_yolo_preview)
        split.setSizes([420, 560])
        layout.addWidget(split, 1)
        return page

    def _build_opencv_tab(self) -> QWidget:
        page = QWidget()
        layout = QVBoxLayout(page)

        row_tpl = QHBoxLayout()
        row_tpl.addWidget(QLabel("模板目录"))
        self.edit_template_dir = QLineEdit(str(self.template_dir))
        row_tpl.addWidget(self.edit_template_dir, 1)
        self.btn_reload_tpl = QPushButton("加载模板")
        row_tpl.addWidget(self.btn_reload_tpl)
        layout.addLayout(row_tpl)

        row_raw = QHBoxLayout()
        row_raw.addWidget(QLabel("raw 目录"))
        self.edit_raw_batch_dir = QLineEdit(str(self.capture_dir))
        row_raw.addWidget(self.edit_raw_batch_dir, 1)
        row_raw.addWidget(QLabel("叠框输出"))
        self.edit_cv_batch_out = QLineEdit(str(self.capture_dir / "qp_match_out"))
        row_raw.addWidget(self.edit_cv_batch_out, 1)
        self.btn_cv_batch = QPushButton("批量匹配 raw")
        row_raw.addWidget(self.btn_cv_batch)
        layout.addLayout(row_raw)

        row_cfg = QHBoxLayout()
        row_cfg.addWidget(QLabel("阈值"))
        self.edit_score = QLineEdit("0.78")
        self.edit_score.setMaximumWidth(80)
        row_cfg.addWidget(self.edit_score)
        row_cfg.addWidget(QLabel("间隔秒"))
        self.edit_interval = QLineEdit("0.4")
        self.edit_interval.setMaximumWidth(80)
        row_cfg.addWidget(self.edit_interval)
        self.btn_opencv_one = QPushButton("测试一帧")
        row_cfg.addWidget(self.btn_opencv_one)
        self.btn_toggle_opencv = QPushButton("开始实时匹配")
        row_cfg.addWidget(self.btn_toggle_opencv)
        row_cfg.addStretch(1)
        layout.addLayout(row_cfg)

        row_prev = QHBoxLayout()
        self.chk_opencv_live_overlay = QCheckBox("画面上实时展示匹配结果（叠框）")
        self.chk_opencv_live_overlay.setChecked(True)
        row_prev.addWidget(self.chk_opencv_live_overlay)
        row_prev.addStretch(1)
        layout.addLayout(row_prev)

        self.lbl_cv_preview = QLabel("尚未生成预览")
        self.lbl_cv_preview.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.lbl_cv_preview.setStyleSheet(
            "background:#f3f3f3;border:1px solid #ccc;min-height:360px;"
        )
        layout.addWidget(self.lbl_cv_preview, 1)

        self.text_opencv = QPlainTextEdit()
        self.text_opencv.setReadOnly(True)
        layout.addWidget(self.text_opencv, 1)
        return page

    def _bind_events(self) -> None:
        self.btn_search_window.clicked.connect(self._search_windows)
        self.tree_windows.itemClicked.connect(self._pick_window)
        self.btn_capture_one.clicked.connect(self._capture_one)
        self.btn_open_output_dir.clicked.connect(self._open_output_dir_clicked)
        self.btn_toggle_capture_auto.clicked.connect(self._toggle_capture_auto)
        self.btn_resize_window.clicked.connect(self._resize_window_clicked)
        self.btn_get_window_size.clicked.connect(self._fetch_window_dims_clicked)
        self.btn_reload_tpl.clicked.connect(self._reload_templates)
        self.btn_opencv_one.clicked.connect(self._opencv_one)
        self.btn_toggle_opencv.clicked.connect(self._toggle_opencv)
        self.btn_cv_batch.clicked.connect(self._opencv_batch_raw)

        self.btn_refresh_weights.clicked.connect(
            lambda: self._rebuild_weights_combo(preserve=True)
        )
        self.btn_load_model.clicked.connect(self._yolo_load_model)
        self.btn_unload_model.clicked.connect(self._yolo_unload_model)
        self.btn_toggle_infer.clicked.connect(self._yolo_toggle_infer)
        self.btn_infer_one.clicked.connect(self._yolo_test_one)
        self.btn_preview_yolo.clicked.connect(self._yolo_preview_once)
        self.chk_yolo_game_overlay.toggled.connect(self._on_yolo_game_overlay_toggled)

    def closeEvent(self, event: QCloseEvent) -> None:
        self._capture_auto_live = False
        self.capture_auto_timer.stop()
        self._opencv_live = False
        self.cv_timer.stop()
        self.yolo_infer_running = False
        self.yolo_timer.stop()
        self._hide_yolo_game_overlay()
        super().closeEvent(event)

    def _set_status(self, text: str) -> None:
        self.lbl_status.setText(text)

    def _ensure_yolo_overlay_win(self) -> YoloOverlayWindow:
        if self._yolo_overlay_win is None:
            self._yolo_overlay_win = YoloOverlayWindow()
        return self._yolo_overlay_win

    def _hide_yolo_game_overlay(self) -> None:
        if self._yolo_overlay_win is not None:
            self._yolo_overlay_win.hide()

    def _on_yolo_game_overlay_toggled(self, checked: bool) -> None:
        if not checked:
            self._hide_yolo_game_overlay()

    def _apply_yolo_game_overlay(
        self,
        r: Any,
        model: Any,
        hwnd: int,
        win_w: int,
        win_h: int,
        region_specs: list[dict],
    ) -> None:
        if not self.chk_yolo_game_overlay.isChecked():
            self._hide_yolo_game_overlay()
            return
        if user32.IsIconic(hwnd):
            self._hide_yolo_game_overlay()
            return
        geom = _window_client_rect(hwnd)
        if not geom:
            self._hide_yolo_game_overlay()
            return
        left, top, cw, ch = geom
        if cw <= 0 or ch <= 0:
            self._hide_yolo_game_overlay()
            return
        boxes: list[tuple[float, float, float, float, str]] = []
        boxes_obj = getattr(r, "boxes", None)
        if boxes_obj is not None and len(boxes_obj) > 0:
            for box in boxes_obj:
                try:
                    x1, y1, x2, y2 = box.xyxy[0].tolist()
                    ci = int(box.cls[0].item())
                    cf = float(box.conf[0].item())
                    lab = _yolo_overlay_label(model, ci, cf)
                except Exception:
                    continue
                x1 = max(0.0, min(float(win_w), float(x1)))
                y1 = max(0.0, min(float(win_h), float(y1)))
                x2 = max(0.0, min(float(win_w), float(x2)))
                y2 = max(0.0, min(float(win_h), float(y2)))
                if x2 - x1 < 2 or y2 - y1 < 2:
                    continue
                boxes.append((x1, y1, x2, y2, lab))
        ow = self._ensure_yolo_overlay_win()
        ow.set_overlay_geometry_and_data(
            left, top, cw, ch, win_w, win_h, boxes, region_specs
        )

    def _append_capture_log(self, text: str) -> None:
        ts = datetime.now().strftime("%H:%M:%S")
        self.text_capture_log.appendPlainText(f"[{ts}] {text}")
        if self.text_capture_log.document().blockCount() > 400:
            lines = self.text_capture_log.toPlainText().splitlines()
            self.text_capture_log.setPlainText("\n".join(lines[-300:]))

    def _open_output_dir_clicked(self) -> None:
        p = Path(self.edit_output_dir.text().strip() or str(self.capture_dir))
        _open_folder(p)
        self._append_capture_log(f"打开目录 → {p.resolve()}")

    def _append_cv_log(self, text: str) -> None:
        ts = datetime.now().strftime("%H:%M:%S")
        self.text_opencv.appendPlainText(f"[{ts}] {text}")

    def _append_yolo_log(self, text: str) -> None:
        ts = datetime.now().strftime("%H:%M:%S")
        self.text_yolo.appendPlainText(f"[{ts}] {text}")
        if self.text_yolo.document().blockCount() > 520:
            lines = self.text_yolo.toPlainText().splitlines()
            self.text_yolo.setPlainText("\n".join(lines[-400:]))

    def _append_yolo_block(self, text: str) -> None:
        for ln in text.splitlines():
            self._append_yolo_log(ln)

    def _rebuild_weights_combo(self, *, preserve: bool) -> None:
        prev = self.combo_weights.currentText().strip() if preserve else ""
        pairs = discover_runs_detect_weights(self.project_root)
        self.weight_paths_by_label.clear()
        self.combo_weights.clear()
        for lab, p in pairs:
            self.weight_paths_by_label[lab] = p
            self.combo_weights.addItem(lab)
        if self.combo_weights.count() == 0:
            self._append_yolo_log("未在 runs/detect 下找到 .pt 权重")
            self._set_status("无可用权重")
            return
        if preserve and prev in self.weight_paths_by_label:
            idx = self.combo_weights.findText(prev)
            if idx >= 0:
                self.combo_weights.setCurrentIndex(idx)
        else:
            prefer = "game_retrain_20260419"
            pick = 0
            for i in range(self.combo_weights.count()):
                if prefer in self.combo_weights.itemText(i):
                    pick = i
                    break
            self.combo_weights.setCurrentIndex(pick)
        self._append_yolo_log(f"权重列表已刷新，共 {self.combo_weights.count()} 项")

    def _weights_path(self) -> Path:
        lab = self.combo_weights.currentText().strip()
        return self.weight_paths_by_label.get(lab, Path())

    def _infer_device(self) -> str:
        s = self.edit_infer_dev.text().strip()
        return s if s else "cuda"

    def _region_rows(self) -> list[tuple[str, str, tuple[int, int, int]]]:
        return [
            ("我的手牌", self.edit_region_me.text(), (0, 220, 80)),
            ("我的出牌", self.edit_region_my_play.text(), (220, 40, 220)),
            ("上家区间", self.edit_region_up.text(), (0, 160, 255)),
            ("下家区间", self.edit_region_down.text(), (255, 128, 0)),
        ]

    def _on_region_parse_error(self, msg: str) -> None:
        self._append_yolo_log(msg)
        self._set_status(msg)

    def _yolo_collect_specs(self, win_w: int, win_h: int) -> list[dict]:
        return _collect_region_specs(
            win_w,
            win_h,
            self._region_rows(),
            on_error=self._on_region_parse_error,
        )

    def _search_windows(self) -> None:
        kw = self.edit_keyword.text().strip()
        self.windows = _filter_windows(kw)
        cur_ids = {h for h, _, _ in self.windows}
        if len(self.windows) == 1:
            self.picked_hwnd = int(self.windows[0][0])
        elif self.picked_hwnd not in cur_ids:
            self.picked_hwnd = None

        self.tree_windows.clear()
        for hwnd, title, pid in self.windows:
            mark = "☑" if hwnd == self.picked_hwnd else "☐"
            item = QTreeWidgetItem([mark, str(pid), title])
            item.setData(0, Qt.ItemDataRole.UserRole, hwnd)
            self.tree_windows.addTopLevelItem(item)

        if len(self.windows) == 1:
            first = self.tree_windows.topLevelItem(0)
            self.tree_windows.setCurrentItem(first)
            first.setSelected(True)
            self.tree_windows.scrollToItem(first)
            self._set_status("找到 1 个窗口，已自动勾选为目标")
        elif not self.windows:
            self._set_status("未找到匹配的窗口，请修改关键词")
        else:
            self._set_status(f"找到 {len(self.windows)} 个窗口，请单击一行作为目标")

    def _pick_window(self, item: QTreeWidgetItem, _col: int) -> None:
        hwnd = int(item.data(0, Qt.ItemDataRole.UserRole))
        self.picked_hwnd = hwnd
        for i in range(self.tree_windows.topLevelItemCount()):
            it = self.tree_windows.topLevelItem(i)
            ih = int(it.data(0, Qt.ItemDataRole.UserRole))
            it.setText(0, "☑" if ih == hwnd else "☐")
        self._set_status(f"已选择窗口 hwnd={hwnd}")

    def _fetch_window_dims_clicked(self) -> None:
        if not self.picked_hwnd:
            self._set_status("请先选择目标窗口")
            return
        hwnd = self.picked_hwnd
        if user32.IsIconic(hwnd):
            self._set_status("窗口已最小化，请先还原再获取尺寸")
            return
        geom = _window_rect(hwnd)
        if not geom:
            self._set_status("无法读取窗口外框")
            return
        _left, _top, w0, h0 = geom
        w, h = _snap_wh_to_stride32(w0, h0)
        self.edit_fix_w.setText(str(w))
        self.edit_fix_h.setText(str(h))
        if (w, h) != (w0, h0):
            self._set_status(f"已填入 32 倍数：{w}×{h}（外框原为 {w0}×{h0}）")
        else:
            self._set_status(f"已填入当前外框：{w}×{h}（已为 32 倍数）")
        self._append_capture_log(f"获取窗口尺寸 → 外框 {w0}×{h0}，填入 {w}×{h}")

    def _resize_window_clicked(self) -> None:
        if not self.picked_hwnd:
            self._set_status("请先选择目标窗口")
            return
        hwnd = self.picked_hwnd
        try:
            ww = int(self.edit_fix_w.text().strip())
            hh = int(self.edit_fix_h.text().strip())
        except ValueError:
            self._set_status("宽、高须为整数")
            return
        if ww < WINDOW_MIN_WH or hh < WINDOW_MIN_WH:
            self._set_status(f"宽、高过小（至少 {WINDOW_MIN_WH}）")
            return
        if ww % WINDOW_STRIDE_PX != 0 or hh % WINDOW_STRIDE_PX != 0:
            self._set_status(
                f"宽、高须为 {WINDOW_STRIDE_PX} 的倍数（当前 {ww}×{hh}）"
            )
            return
        geom = _window_rect(hwnd)
        if not geom:
            self._set_status("无法读取窗口外框")
            return
        left, top, _w0, _h0 = geom
        if not _move_resize_window(hwnd, left, top, ww, hh):
            self._set_status("调整窗口失败（部分窗口受保护或拒绝改尺寸）")
            return
        g = _window_rect(hwnd)
        if g:
            gw, gh = g[2], g[3]
            warn = ""
            if not _window_wh_stride32_ok(gw, gh):
                warn = "（注意：实际外框非 32 倍数）"
            extra = ""
            if abs(gw - ww) > 8 or abs(gh - hh) > 8:
                extra = "（若与请求不一致，多为程序最小尺寸限制）"
            msg = (
                f"已调整：请求 {ww}×{hh}，实际外框 {gw}×{gh}，左上({g[0]},{g[1]})"
                + extra
                + _yolo_stride32_hint(gw, gh)
                + warn
            )
            self._set_status(msg)
            self._append_capture_log(
                f"调整窗口 → 请求 {ww}×{hh}，实际外框 {gw}×{gh}"
            )
        else:
            self._set_status("已发送调整窗口，但未能再次读取外框")

    def _do_capture_save(self) -> str | None:
        """保存一帧到「保存目录」。成功返回绝对路径，失败返回 None。"""
        if not self.picked_hwnd:
            self._set_status("请先搜索并选择目标窗口")
            return None
        hwnd = self.picked_hwnd
        if not user32.IsWindow(hwnd):
            self._set_status("目标窗口已无效，请重新搜索并勾选")
            self.picked_hwnd = None
            return None
        if user32.IsIconic(hwnd):
            self._set_status("窗口已最小化，请先还原再截图")
            return None
        geom = _window_client_rect(hwnd)
        if not geom:
            self._set_status("无法读取窗口客户区")
            return None
        _l, _t, w, h = geom
        try:
            bgr = _grab_window_content_bgr(hwnd)
        except Exception as e:
            self._set_status(f"截屏失败: {e}")
            return None
        out_dir = Path(self.edit_output_dir.text().strip() or str(self.capture_dir))
        out_dir.mkdir(parents=True, exist_ok=True)
        out = out_dir / f"raw_{datetime.now().strftime('%Y%m%d_%H%M%S_%f')}.png"
        if not cv2.imwrite(str(out), bgr):
            self._set_status("写入文件失败")
            return None
        self._set_status(f"已保存: {out.name}  ({w}×{h})")
        return str(out.resolve())

    def _capture_one(self) -> None:
        path = self._do_capture_save()
        if path:
            self._append_capture_log(f"截一张 → {path}")

    def _toggle_capture_auto(self) -> None:
        if self._capture_auto_live:
            self._capture_auto_live = False
            self.capture_auto_timer.stop()
            self.btn_toggle_capture_auto.setText("开始定时截屏")
            self._set_status("已停止定时截屏")
            self._append_capture_log("已停止定时截屏")
            return
        if not self.picked_hwnd:
            self._set_status("请先选择目标窗口")
            return
        try:
            sec = float(
                self.edit_capture_interval_sec.text().strip().replace(",", ".")
            )
        except ValueError:
            self._set_status("定时间隔秒数格式不对")
            return
        if sec < 0.5:
            self._set_status("定时间隔请 ≥ 0.5 秒")
            return
        self._capture_auto_live = True
        self.btn_toggle_capture_auto.setText("停止定时截屏")
        self._set_status(f"定时截屏中，每 {sec:g} 秒一张")
        self._append_capture_log(f"开始定时截屏，间隔 {sec:g} 秒")
        self._capture_auto_tick()

    def _capture_auto_tick(self) -> None:
        if not self._capture_auto_live:
            return
        path = self._do_capture_save()
        if path:
            self._append_capture_log(f"定时 → {path}")
        try:
            sec = float(
                self.edit_capture_interval_sec.text().strip().replace(",", ".")
            )
        except ValueError:
            sec = 2.0
        sec = max(0.5, sec)
        self.capture_auto_timer.start(int(sec * 1000))

    def _reload_templates(self) -> None:
        tdir = Path(self.edit_template_dir.text().strip() or str(self.template_dir))
        self.templates = load_templates(tdir)
        self._set_status(f"模板加载完成: {len(self.templates)} 个")
        self._append_cv_log(f"模板目录: {tdir}，已加载 {len(self.templates)} 个")

    def _get_score(self) -> float:
        try:
            return max(0.1, min(0.99, float(self.edit_score.text().strip())))
        except Exception:
            return 0.78

    def _opencv_run_on_bgr(self, bgr: Any, *, log_prefix: str = "") -> None:
        h, w = bgr.shape[:2]
        r = match_frame(
            bgr,
            self.templates,
            score_thres=self._get_score(),
            rois=default_rois(w, h),
        )
        if self.chk_opencv_live_overlay.isChecked():
            vis = draw_matches(bgr, r.matches)
            _set_label_bgr_scaled(self.lbl_cv_preview, vis)
        line = format_match_line(r, w, h)
        if log_prefix:
            self._append_cv_log(f"{log_prefix}{line}")
        else:
            self._append_cv_log(line)

    def _opencv_one(self) -> None:
        if not self.picked_hwnd:
            self._set_status("请先选择窗口")
            return
        if not self.templates:
            self._reload_templates()
            if not self.templates:
                self._set_status("模板为空，请检查模板目录")
                return
        try:
            bgr = _grab_window_content_bgr(self.picked_hwnd)
        except Exception as e:
            self._set_status(f"抓帧失败: {e}")
            return
        self._opencv_run_on_bgr(bgr)
        self._set_status("OpenCV 测试完成")

    def _opencv_batch_raw(self) -> None:
        if not self.templates:
            self._reload_templates()
            if not self.templates:
                self._set_status("模板为空")
                return
        raw_dir = Path(self.edit_raw_batch_dir.text().strip() or str(self.capture_dir))
        out_s = self.edit_cv_batch_out.text().strip()
        out_dir = Path(out_s) if out_s else (raw_dir / "qp_match_out")
        summary = batch_match_raw_directory(
            raw_dir,
            self.templates,
            write_vis_dir=out_dir,
            score_thres=self._get_score(),
            rois=None,
        )
        self._append_cv_log(format_batch_summary(summary))
        self._set_status(
            f"批量匹配完成 {len(summary.files)} 张"
            + (f"，输出 {out_dir}" if summary.files else "")
        )
        if summary.files:
            last = summary.files[-1]
            bgr = cv2.imread(str(last.path), cv2.IMREAD_COLOR)
            if bgr is not None:
                self._opencv_run_on_bgr(bgr, log_prefix="[末张] ")

    def _toggle_opencv(self) -> None:
        if self._opencv_live:
            self._opencv_live = False
            self.cv_timer.stop()
            self.btn_toggle_opencv.setText("开始实时匹配")
            self._set_status("OpenCV 实时匹配已停止")
            return
        self._opencv_live = True
        self.btn_toggle_opencv.setText("停止实时匹配")
        self._set_status("OpenCV 实时匹配已启动")
        self._opencv_tick()

    def _opencv_tick(self) -> None:
        if not self._opencv_live:
            return
        self._opencv_one()
        if not self._opencv_live:
            return
        try:
            sec = max(0.1, float(self.edit_interval.text().strip()))
        except Exception:
            sec = 0.4
        self.cv_timer.start(int(sec * 1000))

    def _yolo_clear_model_from_memory(self) -> None:
        """去掉上一轮模型引用并尽量释放 GPU 显存（不校验「识别进行中」，由调用方负责）。"""
        self.yolo_model = None
        self.infer_weights_key = None
        try:
            import gc

            gc.collect()
        except Exception:
            pass
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass

    def _yolo_load_model(self) -> None:
        if self.yolo_infer_running:
            self._append_yolo_log("请先停止识别再加载模型")
            return
        yinfer = _import_yinfer()
        wp = self._weights_path()
        if not wp.is_file():
            self._append_yolo_log(f"错误：找不到权重 {wp}")
            return
        try:
            imgsz = int(self.edit_infer_sz.text().strip())
        except ValueError:
            self._append_yolo_log("错误：imgsz 需为整数")
            return
        dev = self._infer_device()
        wkey = str(wp.resolve())
        if self.yolo_model is not None:
            same = self.infer_weights_key == wkey
            self._append_yolo_log(
                "先释放已有模型再加载…"
                + ("（同权重重新加载）" if same else "")
            )
            self._yolo_clear_model_from_memory()
        self._append_yolo_log(f"正在加载模型 {wp.name} → device={dev!r} …")
        QApplication.processEvents()
        try:
            self.yolo_model = yinfer.load_yolo_to_device(wp, device=dev)
            self.infer_weights_key = wkey
        except Exception as e:
            self.yolo_model = None
            self.infer_weights_key = None
            self._append_yolo_log(f"加载失败: {e}")
            return
        try:
            warm = yinfer.warmup_gpu(self.yolo_model, imgsz=imgsz, device=dev)
            self._append_yolo_log(f"预热约 {warm.dt_ms:.0f}ms")
        except Exception as e:
            self._append_yolo_log(f"预热失败（模型已加载）: {e}")
        self._set_status("模型已加载")

    def _yolo_unload_model(self) -> None:
        if self.yolo_infer_running:
            self._append_yolo_log("请先停止识别再卸载")
            return
        if self.yolo_model is None:
            self._append_yolo_log("当前没有已加载的模型")
            return
        self._yolo_clear_model_from_memory()
        self._append_yolo_log("已卸载模型")
        self._set_status("已卸载")

    def _ensure_yolo_for_weights(self, wp: Path) -> bool:
        yinfer = _import_yinfer()
        dev = self._infer_device()
        wkey = str(wp.resolve())
        if self.infer_weights_key == wkey and self.yolo_model is not None:
            return True
        if self.yolo_model is not None:
            self._yolo_clear_model_from_memory()
        try:
            self.yolo_model = yinfer.load_yolo_to_device(wp, device=dev)
            self.infer_weights_key = wkey
            return True
        except Exception as e:
            self._append_yolo_log(f"加载模型失败: {e}")
            self.yolo_model = None
            self.infer_weights_key = None
            return False

    def _yolo_grab_and_infer(self) -> tuple[Any, Any, Any, int, int, int, int] | None:
        if not self.picked_hwnd:
            self._append_yolo_log("请先选择目标窗口")
            return None
        hwnd = self.picked_hwnd
        if user32.IsIconic(hwnd):
            self._append_yolo_log("窗口已最小化，请先还原")
            return None
        try:
            imgsz = int(self.edit_infer_sz.text().strip())
            conf = float(self.edit_infer_conf.text().strip().replace(",", "."))
        except ValueError:
            self._append_yolo_log("imgsz / conf 格式不对")
            return None
        wp = self._weights_path()
        if not wp.is_file():
            self._append_yolo_log(f"找不到权重 {wp}")
            return None
        if not self._ensure_yolo_for_weights(wp):
            return None
        try:
            bgr = _grab_window_content_bgr(hwnd)
        except Exception as e:
            self._append_yolo_log(f"截图失败: {e}")
            return None
        bgr_infer, win_w, win_h, pad_w, pad_h = pad_bgr_to_stride32_bottom_right(bgr)
        if (pad_w != win_w or pad_h != win_h) and not self.yolo_stride32_logged:
            self._append_yolo_log(
                f"外框 {win_w}×{win_h} 已补黑至 {pad_w}×{pad_h} 再推理（本条仅提示一次）"
            )
            self.yolo_stride32_logged = True
        yinfer = _import_yinfer()
        dev = self._infer_device()
        try:
            det, r = yinfer.predict_bgr_full(
                self.yolo_model, bgr_infer, imgsz=imgsz, conf=conf, device=dev
            )
        except Exception as e:
            self._append_yolo_log(f"推理失败: {e}")
            return None
        return bgr, bgr_infer, r, det, win_w, win_h, pad_w, pad_h

    def _yolo_preview_once(self) -> None:
        out = self._yolo_grab_and_infer()
        if out is None:
            self._hide_yolo_game_overlay()
            return
        bgr, _infer_bgr, r, det, win_w, win_h, pad_w, pad_h = out
        specs = self._yolo_collect_specs(win_w, win_h)
        vis = _draw_region_specs_bgr(r.plot(), specs)
        _set_label_bgr_scaled(self.lbl_yolo_preview, vis)
        yinfer = _import_yinfer()
        self._append_yolo_block(
            yinfer.format_detect_zones_report(
                self.yolo_model, r, frame_w=pad_w, frame_h=pad_h, dt_ms=det.dt_ms
            )
        )
        _log_detect_brief(self.yolo_model, r, self._append_yolo_log, prefix="预览")
        _log_region_hits(self.yolo_model, r, specs, self._append_yolo_log, prefix="预览")
        if self.picked_hwnd is not None:
            self._apply_yolo_game_overlay(
                r, self.yolo_model, self.picked_hwnd, win_w, win_h, specs
            )
        self._set_status("YOLO 预览已刷新")

    def _yolo_test_one(self) -> None:
        out = self._yolo_grab_and_infer()
        if out is None:
            self._hide_yolo_game_overlay()
            return
        bgr, _infer_bgr, r, det, win_w, win_h, pad_w, pad_h = out
        yinfer = _import_yinfer()
        try:
            imgsz = int(self.edit_infer_sz.text().strip())
            conf = float(self.edit_infer_conf.text().strip().replace(",", "."))
        except ValueError:
            return
        dev = self._infer_device()
        wp = self._weights_path()

        out_base = Path(self.edit_output_dir.text().strip() or str(self.capture_dir))
        det_dir = out_base.resolve().parent / "yoyo_detect_test"
        det_dir.mkdir(parents=True, exist_ok=True)
        stem = datetime.now().strftime("yoyo_%Y%m%d_%H%M%S_%f")[:-3]

        raw_p = det_dir / f"{stem}_raw.png"
        vis_p = det_dir / f"{stem}_vis.jpg"
        lab_p = det_dir / f"{stem}.txt"
        rep_p = det_dir / f"{stem}_report.txt"
        cv2.imwrite(str(raw_p), bgr)
        vis = r.plot()
        cv2.imwrite(str(vis_p), vis)
        if lab_p.exists():
            lab_p.unlink()
        r.save_txt(lab_p, save_conf=True)
        with open(rep_p, "w", encoding="utf-8") as rf:
            rf.write(
                yinfer.format_detect_zones_report(
                    self.yolo_model,
                    r,
                    frame_w=pad_w,
                    frame_h=pad_h,
                    dt_ms=det.dt_ms,
                )
                + "\n"
            )
            rf.write(f"权重: {wp}\n")
            rf.write(
                f"窗口截图: {win_w}×{win_h}  推理画布: {pad_w}×{pad_h}  "
                f"conf={conf} imgsz={imgsz} device={dev!r}\n"
            )

        specs = self._yolo_collect_specs(win_w, win_h)
        vis2 = _draw_region_specs_bgr(vis, specs)
        _set_label_bgr_scaled(self.lbl_yolo_preview, vis2)
        self._append_yolo_block(
            yinfer.format_detect_zones_report(
                self.yolo_model, r, frame_w=pad_w, frame_h=pad_h, dt_ms=det.dt_ms
            )
        )
        _log_detect_brief(self.yolo_model, r, self._append_yolo_log, prefix="单次识别")
        _log_region_hits(self.yolo_model, r, specs, self._append_yolo_log, prefix="单次识别")
        self._append_yolo_log(f"已保存 → {det_dir}（{stem}_*）")
        if self.picked_hwnd is not None:
            self._apply_yolo_game_overlay(
                r, self.yolo_model, self.picked_hwnd, win_w, win_h, specs
            )
        self._set_status("单次识别已写入 yoyo_detect_test")

    def _yolo_toggle_infer(self) -> None:
        if self.yolo_infer_running:
            self.yolo_infer_running = False
            self.yolo_timer.stop()
            self.btn_toggle_infer.setText("开始识别")
            self._hide_yolo_game_overlay()
            self._append_yolo_log("已停止识别")
            self._set_status("YOLO 已停止")
            return
        if not self.picked_hwnd:
            self._append_yolo_log("请先选择窗口")
            return
        wp = self._weights_path()
        if not wp.is_file():
            self._append_yolo_log("权重路径无效")
            return
        try:
            delay_ms = float(self.edit_infer_delay_ms.text().strip().replace(",", "."))
        except ValueError:
            self._append_yolo_log("延迟(ms) 格式不对")
            return
        if delay_ms < 0:
            return
        self.yolo_infer_running = True
        self.yolo_stride32_logged = False
        self.btn_toggle_infer.setText("停止识别")
        self._append_yolo_log(
            f"启动识别 延迟={int(delay_ms)}ms 权重={wp.name}"
        )
        self._yolo_delay_ms = max(1, int(delay_ms))
        self._yolo_tick()

    def _yolo_tick(self) -> None:
        import time as time_mod

        loop_start = time_mod.perf_counter()
        if not self.yolo_infer_running:
            return
        delay_ms = self._yolo_delay_ms
        out = self._yolo_grab_and_infer()
        if out is None:
            self._hide_yolo_game_overlay()
            elapsed_ms = int((time_mod.perf_counter() - loop_start) * 1000)
            if self.yolo_infer_running:
                self.yolo_timer.start(max(1, delay_ms - max(0, elapsed_ms)))
            return
        _bgr, _infer_bgr, r, det, win_w, win_h, pad_w, pad_h = out
        yinfer = _import_yinfer()
        self._append_yolo_block(
            yinfer.format_detect_zones_report(
                self.yolo_model, r, frame_w=pad_w, frame_h=pad_h, dt_ms=det.dt_ms
            )
        )
        if det.n_boxes == 0:
            self._append_yolo_log("0 框时可试降低 conf")
        specs = self._yolo_collect_specs(win_w, win_h)
        vis = _draw_region_specs_bgr(r.plot(), specs)
        _set_label_bgr_scaled(self.lbl_yolo_preview, vis)
        _log_region_hits(self.yolo_model, r, specs, self._append_yolo_log, prefix="连续识别")
        if self.picked_hwnd is not None:
            self._apply_yolo_game_overlay(
                r, self.yolo_model, self.picked_hwnd, win_w, win_h, specs
            )
        elapsed_ms = int((time_mod.perf_counter() - loop_start) * 1000)
        wait_ms = max(1, delay_ms - max(0, elapsed_ms))
        if self.yolo_infer_running:
            self.yolo_timer.start(wait_ms)


def capture_wechat_ddz_main() -> None:
    app = QApplication(sys.argv)
    win = CaptureWechatDdzWindow()
    win.show()
    sys.exit(app.exec())


def main() -> None:
    capture_wechat_ddz_main()


if __name__ == "__main__":
    main()
