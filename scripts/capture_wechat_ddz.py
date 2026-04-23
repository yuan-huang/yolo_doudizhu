"""
针对 Windows 桌面窗口截图采集（默认用于「腾讯欢乐斗地主」微信小程序等）。

功能：
  - 标题关键词右侧「搜索窗口」：按关键词筛选可见顶层窗口（标题或 PID 子串）；列表三列「选中 / PID / 窗口标题」，单选打勾其一作为目标
  - 「截一张」：按当前窗口内容区截图保存 PNG（任意合法尺寸）
  - 「开始定时」：同上；任意合法尺寸可启动
  - 「调整窗口」：按上方输入的宽、高改变当前勾选窗口外框（左上角位置不变）
  - 「获取窗口尺寸」：读取外框尺寸并填入宽、高（四舍五入到 32 像素倍数，便于再点「调整窗口」）
  - 「开始/停止识别」：按间隔截窗口图；若外框非 32 像素倍数，会在推理前对截图底/右自动补黑边对齐（不必强行改窗口）
  - 「测试一张识别」：同上补边后推理并写入 yoyo_detect_test

用法（项目根目录）:
  uv run python main.py

说明：
  - 小程序若嵌在微信主窗口内，标题里可能没有「斗地主」；可改关键词为「微信」再在列表里选对窗口。
  - 窗口最小化时无法截图，请先还原窗口。
  - 截一张 / 定时截屏：任意合法尺寸均可。
  - 识别（开始识别 / 测试一张）：外框任意合法尺寸均可；非 32 倍数时对当帧截图底/右补黑后再送 YOLO，分区报告按补边后的画布尺寸计算。
  - 此处「识别」的输入始终是当前勾选窗口的截图内容（外框矩形内的整幅图像），不是整屏或其它区域。模型权重从「runs/detect」下拉选择，「加载到CUDA」/「卸载CUDA」管理显存。
"""
from __future__ import annotations

import ctypes
import base64
import sys
import time
import tkinter as tk
from tkinter import ttk
from ctypes import wintypes
from datetime import datetime
from pathlib import Path

import tkinter.scrolledtext as scrolledtext

import cv2
import mss
import numpy as np


def _ensure_win32_dpi_awareness() -> None:
    """与 mss 坐标一致：按物理像素枚举/截图（多显示器缩放场景更稳）。

    仅在启动 **tkinter 版** ``main()`` 时调用；Qt 客户端会自行设置 DPI 上下文，
    若在 import 阶段抢先调用本函数，会导致 Qt 6 报 ``SetProcessDpiAwarenessContext`` 失败。
    """
    try:
        ctypes.windll.shcore.SetProcessDpiAwareness(2)  # PROCESS_PER_MONITOR_DPI_AWARE
    except Exception:
        try:
            ctypes.windll.user32.SetProcessDPIAware()
        except Exception:
            pass


user32 = ctypes.windll.user32
SW_RESTORE = 9


class RECT(ctypes.Structure):
    _fields_ = [
        ("left", wintypes.LONG),
        ("top", wintypes.LONG),
        ("right", wintypes.LONG),
        ("bottom", wintypes.LONG),
    ]


class POINT(ctypes.Structure):
    _fields_ = [
        ("x", wintypes.LONG),
        ("y", wintypes.LONG),
    ]


class BITMAPINFOHEADER(ctypes.Structure):
    _fields_ = [
        ("biSize", wintypes.DWORD),
        ("biWidth", wintypes.LONG),
        ("biHeight", wintypes.LONG),
        ("biPlanes", wintypes.WORD),
        ("biBitCount", wintypes.WORD),
        ("biCompression", wintypes.DWORD),
        ("biSizeImage", wintypes.DWORD),
        ("biXPelsPerMeter", wintypes.LONG),
        ("biYPelsPerMeter", wintypes.LONG),
        ("biClrUsed", wintypes.DWORD),
        ("biClrImportant", wintypes.DWORD),
    ]


class RGBQUAD(ctypes.Structure):
    _fields_ = [
        ("rgbBlue", ctypes.c_ubyte),
        ("rgbGreen", ctypes.c_ubyte),
        ("rgbRed", ctypes.c_ubyte),
        ("rgbReserved", ctypes.c_ubyte),
    ]


class BITMAPINFO(ctypes.Structure):
    _fields_ = [
        ("bmiHeader", BITMAPINFOHEADER),
        ("bmiColors", RGBQUAD * 1),
    ]


def _window_pid(hwnd: int) -> int:
    """窗口所属进程 PID。"""
    pid = wintypes.DWORD()
    user32.GetWindowThreadProcessId(hwnd, ctypes.byref(pid))
    return int(pid.value)


def _enum_top_level_windows() -> list[tuple[int, str, int]]:
    """返回 (hwnd, title, pid)，仅包含有标题的可见顶层窗口。"""
    acc: list[tuple[int, str, int]] = []

    @ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HWND, wintypes.LPARAM)
    def callback(hwnd: int, _lparam: int) -> bool:
        if not user32.IsWindowVisible(hwnd):
            return True
        length = user32.GetWindowTextLengthW(hwnd)
        if length <= 0:
            return True
        buf = ctypes.create_unicode_buffer(length + 1)
        user32.GetWindowTextW(hwnd, buf, length + 1)
        title = buf.value.strip()
        if title:
            acc.append((int(hwnd), title, _window_pid(int(hwnd))))
        return True

    user32.EnumWindows(callback, 0)
    return acc


def _filter_windows(keyword: str) -> list[tuple[int, str, int]]:
    """关键词匹配窗口标题，或匹配 PID 字符串（便于按进程号查找）。"""
    kw = keyword.strip()
    all_w = _enum_top_level_windows()
    if not kw:
        return all_w
    return [
        row
        for row in all_w
        if kw in row[1] or kw in str(row[2])
    ]


def _window_rect(hwnd: int) -> tuple[int, int, int, int] | None:
    """返回 left, top, width, height；失败返回 None。"""
    rect = RECT()
    if not user32.GetWindowRect(hwnd, ctypes.byref(rect)):
        return None
    w = rect.right - rect.left
    h = rect.bottom - rect.top
    if w <= 0 or h <= 0:
        return None
    return rect.left, rect.top, w, h


def _window_client_rect(hwnd: int) -> tuple[int, int, int, int] | None:
    """返回窗口客户区 left, top, width, height（屏幕坐标，物理像素）。"""
    rect = RECT()
    if not user32.GetClientRect(hwnd, ctypes.byref(rect)):
        return None
    w = rect.right - rect.left
    h = rect.bottom - rect.top
    if w <= 0 or h <= 0:
        return None
    p = POINT(rect.left, rect.top)
    if not user32.ClientToScreen(hwnd, ctypes.byref(p)):
        return None
    return int(p.x), int(p.y), int(w), int(h)


WINDOW_STRIDE_PX = 32
WINDOW_MIN_WH = 32  # 单边至少 1 个 stride，且须为 stride 的倍数


def _window_wh_stride32_ok(w: int, h: int) -> bool:
    """窗口外框宽高均为 stride 倍数且不小于最小边长。"""
    return (
        w >= WINDOW_MIN_WH
        and h >= WINDOW_MIN_WH
        and w % WINDOW_STRIDE_PX == 0
        and h % WINDOW_STRIDE_PX == 0
    )


def _snap_wh_to_stride32(w: int, h: int) -> tuple[int, int]:
    """将外框宽高各自四舍五入到最近 stride 倍数，且不低于 WINDOW_MIN_WH。"""
    rw = max(WINDOW_MIN_WH, int(round(w / float(WINDOW_STRIDE_PX))) * WINDOW_STRIDE_PX)
    rh = max(WINDOW_MIN_WH, int(round(h / float(WINDOW_STRIDE_PX))) * WINDOW_STRIDE_PX)
    return rw, rh


def pad_bgr_to_stride32_bottom_right(
    bgr: np.ndarray,
) -> tuple[np.ndarray, int, int, int, int]:
    """外框截图非 32 倍数时，在下方、右侧用黑边补到 stride 倍数，供 YOLO 推理。

    返回 ``(画布BGR, 原始宽, 原始高, 画布宽, 画布高)``；无需补边时画布即原图，宽高不变。
    """
    oh, ow = bgr.shape[:2]
    w32 = (ow + WINDOW_STRIDE_PX - 1) // WINDOW_STRIDE_PX * WINDOW_STRIDE_PX
    h32 = (oh + WINDOW_STRIDE_PX - 1) // WINDOW_STRIDE_PX * WINDOW_STRIDE_PX
    if w32 == ow and h32 == oh:
        return bgr, ow, oh, ow, oh
    canvas = cv2.copyMakeBorder(
        bgr, 0, h32 - oh, 0, w32 - ow, cv2.BORDER_CONSTANT, value=(0, 0, 0)
    )
    return canvas, ow, oh, w32, h32


def _yolo_stride32_hint(w: int, h: int) -> str:
    """窗口外框是否已按 stride 对齐的简短提示。"""
    if w <= 0 or h <= 0:
        return ""
    if _window_wh_stride32_ok(w, h):
        return " · 外框宽高均为32的倍数"
    return " · 外框宽高须均为32的倍数"


def _move_resize_window(hwnd: int, x: int, y: int, width: int, height: int) -> bool:
    """移动并改变外层窗口矩形（含标题栏）。成功返回 True。"""
    if user32.IsIconic(hwnd):
        user32.ShowWindow(hwnd, SW_RESTORE)
    return bool(user32.MoveWindow(hwnd, int(x), int(y), int(width), int(height), True))


def _parse_region_xyxy(text: str, frame_w: int, frame_h: int) -> tuple[int, int, int, int] | None:
    """解析区域字符串 x1,y1,x2,y2；支持比例(0~1)或像素；为空则返回 None。"""
    s = text.strip()
    if not s:
        return None
    parts = [p.strip() for p in s.replace("，", ",").split(",")]
    if len(parts) != 4:
        raise ValueError("坐标格式应为 x1,y1,x2,y2")
    vals = [float(x) for x in parts]
    # 四个值都在 0~1 之间时按比例解释，否则按像素解释。
    as_ratio = all(0.0 <= v <= 1.0 for v in vals)
    if as_ratio:
        x1f, y1f, x2f, y2f = vals
        x1 = int(round(x1f * frame_w))
        x2 = int(round(x2f * frame_w))
        y1 = int(round(y1f * frame_h))
        y2 = int(round(y2f * frame_h))
    else:
        x1, y1, x2, y2 = [int(round(v)) for v in vals]
    x1 = max(0, min(frame_w, x1))
    x2 = max(0, min(frame_w, x2))
    y1 = max(0, min(frame_h, y1))
    y2 = max(0, min(frame_h, y2))
    if x2 <= x1 or y2 <= y1:
        raise ValueError("区域坐标无效（需满足 x2>x1 且 y2>y1）")
    return x1, y1, x2, y2


def discover_runs_detect_weights(project_root: Path) -> list[tuple[str, Path]]:
    """扫描 ``runs/detect/*/weights/*.pt``，返回 ``(相对项目根路径, 绝对 Path)``，按权重文件修改时间从新到旧。"""
    detect_root = (project_root / "runs" / "detect").resolve()
    root_r = project_root.resolve()
    acc: list[tuple[str, Path, float]] = []
    if not detect_root.is_dir():
        return []
    for exp_dir in detect_root.iterdir():
        if not exp_dir.is_dir():
            continue
        wdir = exp_dir / "weights"
        if not wdir.is_dir():
            continue
        for pt in sorted(wdir.glob("*.pt")):
            if not pt.is_file():
                continue
            try:
                mt = pt.stat().st_mtime
            except OSError:
                mt = 0.0
            try:
                rel = pt.resolve().relative_to(root_r)
            except ValueError:
                continue
            acc.append((rel.as_posix(), pt.resolve(), mt))
    acc.sort(key=lambda x: -x[2])
    return [(a, b) for a, b, _ in acc]


def _grab_region_bgr(left: int, top: int, width: int, height: int) -> np.ndarray:
    bbox = {"left": left, "top": top, "width": width, "height": height}
    with mss.mss() as sct:
        shot = np.array(sct.grab(bbox))[:, :, :3]
    # mss BGR
    return cv2.cvtColor(shot, cv2.COLOR_BGRA2BGR) if shot.shape[2] == 4 else shot


def _grab_window_content_bgr(hwnd: int) -> np.ndarray:
    """按窗口句柄抓取客户区内容（优先 PrintWindow，失败回退到客户区屏幕抓取）。"""
    client = _window_client_rect(hwnd)
    if not client:
        raise RuntimeError("无法读取窗口客户区")
    _left, _top, width, height = client

    gdi32 = ctypes.windll.gdi32
    PW_CLIENTONLY = 0x00000001
    PW_RENDERFULLCONTENT = 0x00000002
    BI_RGB = 0
    DIB_RGB_COLORS = 0
    SRCCOPY = 0x00CC0020

    hwnd_dc = user32.GetWindowDC(hwnd)
    if not hwnd_dc:
        raise RuntimeError("GetWindowDC 失败")
    mem_dc = gdi32.CreateCompatibleDC(hwnd_dc)
    if not mem_dc:
        user32.ReleaseDC(hwnd, hwnd_dc)
        raise RuntimeError("CreateCompatibleDC 失败")
    bmp = gdi32.CreateCompatibleBitmap(hwnd_dc, width, height)
    if not bmp:
        gdi32.DeleteDC(mem_dc)
        user32.ReleaseDC(hwnd, hwnd_dc)
        raise RuntimeError("CreateCompatibleBitmap 失败")

    old_obj = gdi32.SelectObject(mem_dc, bmp)
    ok = False
    try:
        # 优先直接抓客户区内容；部分窗口不支持时再回退。
        ok = bool(user32.PrintWindow(hwnd, mem_dc, PW_CLIENTONLY | PW_RENDERFULLCONTENT))
        if not ok:
            ok = bool(user32.PrintWindow(hwnd, mem_dc, PW_CLIENTONLY))
        if not ok:
            ok = bool(gdi32.BitBlt(mem_dc, 0, 0, width, height, hwnd_dc, 0, 0, SRCCOPY))
        if not ok:
            raise RuntimeError("PrintWindow/BitBlt 失败")

        bmi = BITMAPINFO()
        bmi.bmiHeader.biSize = ctypes.sizeof(BITMAPINFOHEADER)
        bmi.bmiHeader.biWidth = width
        bmi.bmiHeader.biHeight = -height  # top-down
        bmi.bmiHeader.biPlanes = 1
        bmi.bmiHeader.biBitCount = 32
        bmi.bmiHeader.biCompression = BI_RGB

        buf = ctypes.create_string_buffer(width * height * 4)
        got = gdi32.GetDIBits(
            mem_dc,
            bmp,
            0,
            height,
            buf,
            ctypes.byref(bmi),
            DIB_RGB_COLORS,
        )
        if got != height:
            raise RuntimeError("GetDIBits 失败")

        arr = np.frombuffer(buf, dtype=np.uint8).reshape((height, width, 4))
        return arr[:, :, :3].copy()
    finally:
        if old_obj:
            gdi32.SelectObject(mem_dc, old_obj)
        gdi32.DeleteObject(bmp)
        gdi32.DeleteDC(mem_dc)
        user32.ReleaseDC(hwnd, hwnd_dc)


def main() -> None:
    _ensure_win32_dpi_awareness()
    root = tk.Tk()
    root.title("窗口截图采集 · 欢乐斗地主 / 微信")
    root.geometry("820x860")

    project_root = Path(__file__).resolve().parents[1]
    _src = project_root / "src"
    if str(_src) not in sys.path:
        sys.path.insert(0, str(_src))
    import window_yolo_infer as yinfer

    default_out = project_root / "captures" / "raw"
    default_out.mkdir(parents=True, exist_ok=True)

    state: dict = {
        "windows": [],
        "auto_job": None,
        "running": False,
        "infer_running": False,
        "infer_job": None,
        "yolo": None,
        "infer_hwnd": None,
        "picked_hwnd": None,
        "preview_photo": None,
        "preview_last_bgr": None,
        "preview_last_meta": None,
        "overlay_win": None,
        "overlay_canvas": None,
        "opencv_preview_window": "YOLO实时预览(OpenCV)",
        "region_parse_error_last": "",
        "preview_disp_size": None,
        "preview_scale": 1.0,
        "preview_pick_points": [],
        "preview_pick_target": "",
    }

    # --- UI ---
    frm_kw = tk.Frame(root)
    frm_kw.pack(fill=tk.X, padx=8, pady=6)
    tk.Label(frm_kw, text="标题关键词").pack(side=tk.LEFT)
    ent_keyword = tk.Entry(frm_kw)
    ent_keyword.insert(0, "腾讯欢乐斗地主")
    ent_keyword.pack(side=tk.LEFT, padx=6, fill=tk.X, expand=True)
    btn_search = tk.Button(frm_kw, text="搜索窗口", width=12)
    btn_search.pack(side=tk.LEFT, padx=4)

    lst_frame = tk.Frame(root)
    lst_frame.pack(fill=tk.BOTH, expand=True, padx=8, pady=(0, 4))
    tk.Label(
        lst_frame,
        text="点击一行即可打勾选中（单选）；「选中」列 ☑ 表示当前目标窗口。关键词可匹配标题或 PID。",
        anchor="w",
        fg="gray",
        font=("Microsoft YaHei UI", 8),
    ).pack(fill=tk.X)
    lst_row = tk.Frame(lst_frame)
    lst_row.pack(fill=tk.BOTH, expand=True)
    scroll = tk.Scrollbar(lst_row)
    scroll.pack(side=tk.RIGHT, fill=tk.Y)
    tree = ttk.Treeview(
        lst_row,
        columns=("pick", "pid", "title"),
        show="headings",
        height=5,
        selectmode="browse",
        yscrollcommand=scroll.set,
    )
    tree.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
    scroll.config(command=tree.yview)
    tree.heading("pick", text="选中")
    tree.heading("pid", text="PID")
    tree.heading("title", text="窗口标题")
    tree.column("pick", width=44, stretch=False, anchor=tk.CENTER)
    tree.column("pid", width=72, stretch=False, anchor=tk.E)
    tree.column("title", width=560, stretch=True)

    frm_out = tk.Frame(root)
    frm_out.pack(fill=tk.X, padx=8, pady=4)
    tk.Label(frm_out, text="保存目录").pack(side=tk.LEFT)
    ent_out = tk.Entry(frm_out, width=50)
    ent_out.insert(0, str(default_out))
    ent_out.pack(side=tk.LEFT, padx=6, fill=tk.X, expand=True)

    frm_iv = tk.Frame(root)
    frm_iv.pack(fill=tk.X, padx=8, pady=4)
    tk.Label(frm_iv, text="定时秒数").pack(side=tk.LEFT)
    ent_interval = tk.Entry(frm_iv, width=8)
    ent_interval.insert(0, "2")
    ent_interval.pack(side=tk.LEFT, padx=6)
    tk.Label(frm_iv, text="（≥0.5，开始定时后按此间隔连拍）", fg="gray").pack(side=tk.LEFT)

    frm_fix = tk.Frame(root)
    frm_fix.pack(fill=tk.X, padx=8, pady=2)
    row_dims = tk.Frame(frm_fix)
    row_dims.pack(fill=tk.X)
    tk.Label(row_dims, text="宽").pack(side=tk.LEFT)
    ent_fix_w = tk.Entry(row_dims, width=7)
    ent_fix_w.insert(0, "1280")
    ent_fix_w.pack(side=tk.LEFT, padx=4)
    tk.Label(row_dims, text="高").pack(side=tk.LEFT)
    ent_fix_h = tk.Entry(row_dims, width=7)
    ent_fix_h.insert(0, "640")
    ent_fix_h.pack(side=tk.LEFT, padx=4)
    btn_resize_window = tk.Button(row_dims, text="调整窗口", width=10)
    btn_resize_window.pack(side=tk.LEFT, padx=(8, 4))
    btn_get_window_size = tk.Button(row_dims, text="获取窗口尺寸", width=14)
    btn_get_window_size.pack(side=tk.LEFT, padx=4)
    tk.Label(
        frm_fix,
        text=(
            "截一张 / 定时截屏：窗口内容区任意合法尺寸均可。"
            "「获取窗口尺寸」会填入四舍五入到 32 倍的建议值；「调整窗口」仍仅接受 32 倍数（左上角不动）。"
            "识别：窗口内容区可任意，程序会在推理前对截图底/右自动补黑对齐到 32 倍数。"
        ),
        fg="gray",
        wraplength=600,
        justify=tk.LEFT,
    ).pack(fill=tk.X, anchor="w", pady=(4, 0))

    frm_btn = tk.Frame(root)
    frm_btn.pack(fill=tk.X, padx=8, pady=8)
    status = tk.Label(root, text="就绪", anchor="w", fg="#333")
    status.pack(fill=tk.X, padx=10, pady=(0, 8))

    def set_status(text: str) -> None:
        status.config(text=text)
        root.update_idletasks()

    def _reload_window_list() -> None:
        for iid in tree.get_children():
            tree.delete(iid)
        kw = ent_keyword.get()
        state["windows"] = _filter_windows(kw)
        cur_ids = {h for h, _, _ in state["windows"]}
        if state.get("picked_hwnd") not in cur_ids:
            state["picked_hwnd"] = None
        for hwnd, title, pid in state["windows"]:
            mark = "☑" if hwnd == state.get("picked_hwnd") else "☐"
            tree.insert("", tk.END, iid=str(hwnd), values=(mark, pid, title))

    def refresh_list() -> None:
        _reload_window_list()
        if len(state["windows"]) == 1:
            only_hwnd = int(state["windows"][0][0])
            state["picked_hwnd"] = only_hwnd
            _apply_pick_marks()
            try:
                tree.selection_set(str(only_hwnd))
                tree.focus(str(only_hwnd))
                tree.see(str(only_hwnd))
            except tk.TclError:
                pass
            set_status("找到 1 个窗口，已自动勾选为目标")
            return
        set_status(f"找到 {len(state['windows'])} 个窗口，请勾选一行作为目标")

    def _apply_pick_marks() -> None:
        pick = state.get("picked_hwnd")
        for iid in tree.get_children():
            h = int(iid)
            vals = list(tree.item(iid, "values"))
            if len(vals) >= 3:
                vals[0] = "☑" if h == pick else "☐"
                tree.item(iid, values=vals)

    def on_tree_pick(event: tk.Event) -> None:
        if tree.identify_region(event.x, event.y) == "heading":
            return
        row = tree.identify_row(event.y)
        if not row:
            return
        hwnd = int(row)
        state["picked_hwnd"] = hwnd
        _apply_pick_marks()
        tree.selection_set(row)
        try:
            tree.focus(row)
        except tk.TclError:
            pass
        tree.see(row)

    tree.bind("<Button-1>", on_tree_pick)

    btn_search.config(command=refresh_list)
    ent_keyword.bind("<Return>", lambda _e: refresh_list())

    def selected_hwnd() -> int | None:
        h = state.get("picked_hwnd")
        if h is None:
            set_status("请先在列表中勾选一行（「选中」列为 ☑）")
            return None
        if not user32.IsWindow(h):
            set_status("先前勾选的窗口已关闭，请重新搜索并勾选")
            state["picked_hwnd"] = None
            _apply_pick_marks()
            return None
        return h

    def capture_once() -> bool:
        hwnd = selected_hwnd()
        if hwnd is None:
            return False
        if user32.IsIconic(hwnd):
            set_status("窗口已最小化，请先还原再截图")
            return False
        geom = _window_client_rect(hwnd)
        if not geom:
            set_status("无法读取窗口区域")
            return False
        _left, _top, w, h = geom
        try:
            bgr = _grab_window_content_bgr(hwnd)
        except Exception as e:
            set_status(f"截图失败: {e}")
            return False

        out_dir = Path(ent_out.get().strip() or str(default_out))
        out_dir.mkdir(parents=True, exist_ok=True)
        name = datetime.now().strftime("cap_%Y%m%d_%H%M%S_%f")[:-3] + ".png"
        path = out_dir / name
        if not cv2.imwrite(str(path), bgr):
            set_status("写入文件失败")
            return False
        set_status(f"已保存: {path}  ({w}×{h}){_yolo_stride32_hint(w, h)}")
        return True

    def toggle_auto() -> None:
        if state["running"]:
            state["running"] = False
            if state["auto_job"] is not None:
                root.after_cancel(state["auto_job"])
                state["auto_job"] = None
            btn_auto.config(text="开始定时截屏")
            set_status("已停止定时")
            return

        hwnd = selected_hwnd()
        if hwnd is None:
            return
        try:
            sec = float(ent_interval.get().strip().replace(",", "."))
        except ValueError:
            set_status("定时秒数格式不对")
            return
        if sec < 0.5:
            set_status("定时秒数请 ≥ 0.5")
            return

        state["running"] = True
        btn_auto.config(text="停止定时截屏")
        set_status(f"定时截屏中，每 {sec:g} 秒一张，点「停止」结束")

        def tick() -> None:
            if not state["running"]:
                return
            capture_once()
            if state["running"]:
                state["auto_job"] = root.after(int(sec * 1000), tick)

        tick()

    btn_cap = tk.Button(frm_btn, text="截一张", command=capture_once, width=12)
    btn_cap.pack(side=tk.LEFT, padx=4)
    btn_auto = tk.Button(frm_btn, text="开始定时截屏", command=toggle_auto, width=14)
    btn_auto.pack(side=tk.LEFT, padx=4)
    tk.Button(frm_btn, text="打开保存目录", command=lambda: _open_folder(Path(ent_out.get().strip() or default_out))).pack(
        side=tk.LEFT, padx=4
    )

    def fetch_window_dims_clicked() -> None:
        hwnd = selected_hwnd()
        if hwnd is None:
            return
        if user32.IsIconic(hwnd):
            set_status("窗口已最小化，请先还原再获取尺寸")
            return
        geom = _window_rect(hwnd)
        if not geom:
            set_status("无法读取窗口区域")
            return
        _left, _top, w0, h0 = geom
        w, h = _snap_wh_to_stride32(w0, h0)
        ent_fix_w.delete(0, tk.END)
        ent_fix_w.insert(0, str(w))
        ent_fix_h.delete(0, tk.END)
        ent_fix_h.insert(0, str(h))
        if (w, h) != (w0, h0):
            set_status(f"已填入32倍数：{w}×{h}（由外框 {w0}×{h0} 四舍五入）")
        else:
            set_status(f"已填入当前窗口外框：{w}×{h}（已为32倍数）")

    def resize_window_clicked() -> None:
        hwnd = selected_hwnd()
        if hwnd is None:
            return
        try:
            ww = int(ent_fix_w.get().strip())
            hh = int(ent_fix_h.get().strip())
        except ValueError:
            set_status("宽、高需为整数")
            return
        if ww < WINDOW_MIN_WH or hh < WINDOW_MIN_WH:
            set_status(f"宽、高过小（至少 {WINDOW_MIN_WH}）")
            return
        if ww % WINDOW_STRIDE_PX != 0 or hh % WINDOW_STRIDE_PX != 0:
            set_status(f"宽、高须为32的倍数（当前 {ww}×{hh}）")
            return
        geom = _window_rect(hwnd)
        if not geom:
            set_status("无法读取窗口区域")
            return
        left, top, _w0, _h0 = geom
        if not _move_resize_window(hwnd, left, top, ww, hh):
            set_status("调整窗口失败（部分窗口受保护或拒绝改尺寸）")
            return
        g = _window_rect(hwnd)
        if g:
            gw, gh = g[2], g[3]
            warn = ""
            if not _window_wh_stride32_ok(gw, gh):
                warn = "（注意：实际外框非32倍数，截屏/识别会被拒绝，请再调尺寸或换可精确缩放的窗口）"
            set_status(
                f"已调整窗口：请求 {ww}×{hh}，实际外框 {gw}×{gh}，左上({g[0]},{g[1]})"
                + ("（若与请求不一致，多为程序最小尺寸限制）" if abs(gw - ww) > 8 or abs(gh - hh) > 8 else "")
                + _yolo_stride32_hint(gw, gh)
                + warn
            )

    btn_resize_window.config(command=resize_window_clicked)
    btn_get_window_size.config(command=fetch_window_dims_clicked)

    # --- YOLO 识别（对当前窗口截图画面定时推理 + 日志）---
    frm_infer = tk.LabelFrame(root, text="YOLO 识别（窗口截图画面）", padx=6, pady=4)
    frm_infer.pack(fill=tk.X, padx=8, pady=4)
    tk.Label(
        frm_infer,
        text="识别输入：当前勾选窗口外框内的整幅截图（与「截一张」同源）；非 32 倍数时自动底/右补黑边后再推理。",
        fg="gray",
        font=("Microsoft YaHei UI", 8),
        wraplength=760,
        justify=tk.LEFT,
        anchor="w",
    ).pack(fill=tk.X, anchor="w", padx=2, pady=(0, 4))
    weight_paths_by_label: dict[str, Path] = {}

    row_w = tk.Frame(frm_infer)
    row_w.pack(fill=tk.X, pady=2)
    tk.Label(row_w, text="模型权重").pack(side=tk.LEFT)
    combo_weights = ttk.Combobox(row_w, values=[], state="readonly", width=52)
    combo_weights.pack(side=tk.LEFT, padx=6, fill=tk.X, expand=True)
    btn_refresh_weights = tk.Button(row_w, text="刷新", width=6)
    btn_refresh_weights.pack(side=tk.LEFT, padx=2)

    def rebuild_weight_dropdown(
        *,
        prefer_substr: str | None = "game_retrain_20260419",
        preserve: bool = False,
    ) -> None:
        prev = combo_weights.get().strip() if preserve else ""
        pairs = discover_runs_detect_weights(project_root)
        weight_paths_by_label.clear()
        for lab, p in pairs:
            weight_paths_by_label[lab] = p
        vals = [x[0] for x in pairs]
        combo_weights["values"] = vals
        if not vals:
            combo_weights.set("")
            return
        if preserve and prev in weight_paths_by_label:
            combo_weights.set(prev)
            return
        pick = vals[0]
        if prefer_substr:
            for v in vals:
                if prefer_substr in v:
                    pick = v
                    break
        combo_weights.set(pick)

    def selected_weights_path() -> Path:
        lab = combo_weights.get().strip()
        return weight_paths_by_label.get(lab, Path())

    def refresh_weights_clicked() -> None:
        rebuild_weight_dropdown(preserve=True)
        n = len(combo_weights["values"])
        append_infer_log(f"已刷新权重列表（runs/detect），共 {n} 项")
        set_status(f"权重列表已刷新，共 {n} 个 .pt")

    btn_refresh_weights.config(command=refresh_weights_clicked)
    rebuild_weight_dropdown(preserve=False)

    row_p = tk.Frame(frm_infer)
    row_p.pack(fill=tk.X, pady=2)
    tk.Label(row_p, text="延迟(ms)").pack(side=tk.LEFT)
    ent_infer_delay_ms = tk.Entry(row_p, width=8)
    ent_infer_delay_ms.insert(0, "200")
    ent_infer_delay_ms.pack(side=tk.LEFT, padx=4)
    tk.Label(row_p, text="imgsz").pack(side=tk.LEFT, padx=(12, 0))
    ent_infer_sz = tk.Entry(row_p, width=6)
    ent_infer_sz.insert(0, "640")
    ent_infer_sz.pack(side=tk.LEFT, padx=4)
    tk.Label(row_p, text="conf").pack(side=tk.LEFT, padx=(8, 0))
    ent_infer_conf = tk.Entry(row_p, width=6)
    ent_infer_conf.insert(0, "0.25")
    ent_infer_conf.pack(side=tk.LEFT, padx=4)
    tk.Label(row_p, text="device").pack(side=tk.LEFT, padx=(8, 0))
    ent_infer_dev = tk.Entry(row_p, width=8)
    ent_infer_dev.insert(0, "cuda")
    ent_infer_dev.pack(side=tk.LEFT, padx=4)
    tk.Label(row_p, text="默认 cuda；填 0/1 指定 GPU；填 cpu 用 CPU", fg="gray").pack(
        side=tk.LEFT, padx=(4, 0)
    )

    frm_regions = tk.LabelFrame(frm_infer, text="多区域标注（窗口坐标）", padx=6, pady=4)
    frm_regions.pack(fill=tk.X, pady=(2, 4))
    tk.Label(
        frm_regions,
        text="格式：x1,y1,x2,y2（支持比例0~1或像素；留空表示不启用该区域）",
        fg="gray",
        font=("Microsoft YaHei UI", 8),
    ).pack(fill=tk.X, anchor="w")
    row_region1 = tk.Frame(frm_regions)
    row_region1.pack(fill=tk.X, pady=2)
    tk.Label(row_region1, text="我的手牌").pack(side=tk.LEFT)
    ent_region_me = tk.Entry(row_region1, width=36)
    ent_region_me.insert(0, "0.0000,0.6,1.0,0.92")
    ent_region_me.pack(side=tk.LEFT, padx=6)
    btn_pick_me = tk.Button(row_region1, text="点我填充", width=10)
    btn_pick_me.pack(side=tk.LEFT, padx=(2, 6))
    tk.Label(row_region1, text="（绿）", fg="#00aa44").pack(side=tk.LEFT)

    row_region2 = tk.Frame(frm_regions)
    row_region2.pack(fill=tk.X, pady=2)
    tk.Label(row_region2, text="我的出牌").pack(side=tk.LEFT)
    ent_region_my_play = tk.Entry(row_region2, width=36)
    ent_region_my_play.insert(0, "0.00,0.45,1,0.6")
    ent_region_my_play.pack(side=tk.LEFT, padx=6)
    btn_pick_my_play = tk.Button(row_region2, text="点我填充", width=10)
    btn_pick_my_play.pack(side=tk.LEFT, padx=(2, 6))
    tk.Label(row_region2, text="（紫）", fg="#8a2be2").pack(side=tk.LEFT)

    row_region3 = tk.Frame(frm_regions)
    row_region3.pack(fill=tk.X, pady=2)
    tk.Label(row_region3, text="上家区间").pack(side=tk.LEFT)
    ent_region_up = tk.Entry(row_region3, width=36)
    ent_region_up.insert(0, "0.0,0.2,0.5,0.45")
    ent_region_up.pack(side=tk.LEFT, padx=6)
    btn_pick_up = tk.Button(row_region3, text="点我填充", width=10)
    btn_pick_up.pack(side=tk.LEFT, padx=(2, 6))
    tk.Label(row_region3, text="（橙）", fg="#cc7a00").pack(side=tk.LEFT)

    row_region4 = tk.Frame(frm_regions)
    row_region4.pack(fill=tk.X, pady=2)
    tk.Label(row_region4, text="下家区间").pack(side=tk.LEFT)
    ent_region_down = tk.Entry(row_region4, width=36)
    ent_region_down.insert(0, "0.5,0.2,1,0.45")
    ent_region_down.pack(side=tk.LEFT, padx=6)
    btn_pick_down = tk.Button(row_region4, text="点我填充", width=10)
    btn_pick_down.pack(side=tk.LEFT, padx=(2, 6))
    tk.Label(row_region4, text="（蓝）", fg="#1f6ed4").pack(side=tk.LEFT)

    row_region_pick = tk.Frame(frm_regions)
    row_region_pick.pack(fill=tk.X, pady=(4, 0))
    btn_clear_regions = tk.Button(row_region_pick, text="一键清空四块区域", width=16)
    btn_clear_regions.pack(side=tk.LEFT, padx=(4, 8))
    tk.Label(
        row_region_pick,
        text="点击某行「点我填充」后，在右侧预览图依次点击两个点（左上、右下）自动回填比例坐标",
        fg="gray",
        font=("Microsoft YaHei UI", 8),
    ).pack(side=tk.LEFT, padx=(4, 0))

    row_b = tk.Frame(frm_infer)
    row_b.pack(fill=tk.X, pady=4)
    btn_load_model = tk.Button(row_b, text="加载到CUDA", width=14)
    btn_load_model.pack(side=tk.LEFT, padx=2)
    btn_unload_model = tk.Button(row_b, text="卸载CUDA", width=12)
    btn_unload_model.pack(side=tk.LEFT, padx=2)
    btn_infer = tk.Button(row_b, text="开始识别", width=12)
    btn_infer.pack(side=tk.LEFT, padx=2)
    btn_one_detect = tk.Button(row_b, text="测试一张识别", width=14)
    btn_one_detect.pack(side=tk.LEFT, padx=2)
    btn_preview_right = tk.Button(row_b, text="右侧预览一帧", width=14)
    btn_preview_right.pack(side=tk.LEFT, padx=2)
    var_overlay = tk.BooleanVar(value=True)
    chk_overlay = tk.Checkbutton(row_b, text="透明层叠框", variable=var_overlay)
    chk_overlay.pack(side=tk.LEFT, padx=(8, 2))
    var_cv_preview = tk.BooleanVar(value=False)
    chk_cv_preview = tk.Checkbutton(row_b, text="OpenCV弹窗", variable=var_cv_preview)
    chk_cv_preview.pack(side=tk.LEFT, padx=(6, 2))

    bottom_pane = tk.Frame(root)
    bottom_pane.pack(fill=tk.BOTH, expand=True, padx=8, pady=(0, 4))

    log_fr = tk.Frame(bottom_pane)
    log_fr.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
    tk.Label(log_fr, text="实时检测日志", anchor="w").pack(fill=tk.X)
    log_box = scrolledtext.ScrolledText(
        log_fr,
        height=12,
        font=("Consolas", 9),
        wrap=tk.WORD,
        state=tk.NORMAL,
    )
    log_box.pack(fill=tk.BOTH, expand=True)

    preview_fr = tk.LabelFrame(bottom_pane, text="右侧预览（叠框图）", padx=6, pady=6)
    preview_fr.pack(side=tk.LEFT, fill=tk.BOTH, padx=(8, 0))
    preview_tip = tk.Label(
        preview_fr,
        text="点击「右侧预览一帧」或启动识别后自动刷新",
        fg="gray",
        anchor="w",
        justify=tk.LEFT,
    )
    preview_tip.pack(fill=tk.X, pady=(0, 6))
    lbl_preview = tk.Label(
        preview_fr,
        text="暂无预览",
        width=56,
        height=26,
        bg="#111",
        fg="#ddd",
        relief=tk.SUNKEN,
        bd=1,
    )
    lbl_preview.pack(fill=tk.BOTH, expand=True)

    def append_infer_log(line: str) -> None:
        ts = datetime.now().strftime("%H:%M:%S")
        log_box.insert(tk.END, f"[{ts}] {line}\n")
        log_box.see(tk.END)
        # 控制长度，避免占满内存
        total_lines = int(float(log_box.index("end-1c").split(".")[0]))
        if total_lines > 500:
            log_box.delete("1.0", "100.0")

    def append_infer_log_block(text: str) -> None:
        for ln in text.splitlines():
            append_infer_log(ln)

    def clear_right_preview() -> None:
        state["preview_photo"] = None
        state["preview_last_bgr"] = None
        state["preview_last_meta"] = None
        state["preview_disp_size"] = None
        state["preview_scale"] = 1.0
        lbl_preview.config(image="", text="暂无预览")

    def update_right_preview(image_bgr: np.ndarray, win_w: int, win_h: int, pad_w: int, pad_h: int) -> None:
        """把叠框图显示到界面右侧。"""
        try:
            state["preview_last_bgr"] = image_bgr.copy()
            state["preview_last_meta"] = (win_w, win_h, pad_w, pad_h)
            vis = image_bgr.copy()
            cv2.putText(
                vis,
                f"window={win_w}x{win_h} infer={pad_w}x{pad_h}",
                (12, 24),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (50, 220, 50),
                2,
                cv2.LINE_AA,
            )
            # 自适应右侧预览控件尺寸（保留少量边距）
            max_w = max(200, int(lbl_preview.winfo_width()) - 8)
            max_h = max(150, int(lbl_preview.winfo_height()) - 8)
            h, w = vis.shape[:2]
            scale = min(max_w / float(w), max_h / float(h), 1.0)
            if scale < 1.0:
                vis = cv2.resize(vis, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)
            disp_h, disp_w = vis.shape[:2]
            state["preview_disp_size"] = (disp_w, disp_h)
            state["preview_scale"] = float(scale)
            rgb = cv2.cvtColor(vis, cv2.COLOR_BGR2RGB)
            ok, png = cv2.imencode(".png", rgb)
            if not ok:
                return
            b64 = base64.b64encode(png.tobytes())
            photo = tk.PhotoImage(data=b64)
            state["preview_photo"] = photo
            lbl_preview.config(image=photo, text="")
        except Exception:
            pass

    def refresh_right_preview_from_cache(_event: tk.Event | None = None) -> None:
        img = state.get("preview_last_bgr")
        meta = state.get("preview_last_meta")
        if img is None or meta is None:
            return
        ww, wh, pw, ph = meta
        update_right_preview(img, win_w=ww, win_h=wh, pad_w=pw, pad_h=ph)

    lbl_preview.bind("<Configure>", refresh_right_preview_from_cache)

    def _pick_target_map() -> dict[str, tk.Entry]:
        return {
            "我的手牌": ent_region_me,
            "我的出牌": ent_region_my_play,
            "上家区间": ent_region_up,
            "下家区间": ent_region_down,
        }

    def arm_pick_target(name: str) -> None:
        state["preview_pick_target"] = name
        state["preview_pick_points"] = []
        set_status(f"已选择「{name}」点选填充，请在右侧预览图点击两点")

    def on_preview_click_pick_region(event: tk.Event) -> None:
        img = state.get("preview_last_bgr")
        meta = state.get("preview_last_meta")
        disp = state.get("preview_disp_size")
        scale = float(state.get("preview_scale", 1.0))
        if img is None or meta is None or disp is None or scale <= 0:
            set_status("请先生成右侧预览图，再进行点选")
            return
        pick_target = str(state.get("preview_pick_target", "")).strip()
        if not pick_target:
            set_status("请先点击某个输入框右侧的「点我填充」")
            return
        win_w, win_h, _pad_w, _pad_h = meta
        disp_w, disp_h = disp
        lw = max(1, int(lbl_preview.winfo_width()))
        lh = max(1, int(lbl_preview.winfo_height()))
        ox = (lw - int(disp_w)) // 2
        oy = (lh - int(disp_h)) // 2
        if event.x < ox or event.y < oy or event.x >= ox + disp_w or event.y >= oy + disp_h:
            return
        ix = int((event.x - ox) / scale)
        iy = int((event.y - oy) / scale)
        ix = max(0, min(int(win_w) - 1, ix))
        iy = max(0, min(int(win_h) - 1, iy))
        pts = state.get("preview_pick_points") or []
        pts.append((ix, iy))
        state["preview_pick_points"] = pts
        if len(pts) == 1:
            set_status(f"已记录第1点: ({ix},{iy})，请点击第2点")
            return
        p1, p2 = pts[0], pts[1]
        x1, x2 = sorted([p1[0], p2[0]])
        y1, y2 = sorted([p1[1], p2[1]])
        if x2 == x1:
            x2 = min(int(win_w), x1 + 1)
        if y2 == y1:
            y2 = min(int(win_h), y1 + 1)
        entry = _pick_target_map().get(pick_target, ent_region_me)
        # 点选回填默认写成比例，窗口缩放后仍可复用。
        rx1 = x1 / float(max(1, int(win_w)))
        ry1 = y1 / float(max(1, int(win_h)))
        rx2 = x2 / float(max(1, int(win_w)))
        ry2 = y2 / float(max(1, int(win_h)))
        val = f"{rx1:.4f},{ry1:.4f},{rx2:.4f},{ry2:.4f}"
        entry.delete(0, tk.END)
        entry.insert(0, val)
        state["preview_pick_points"] = []
        set_status(f"已回填 {pick_target} 比例坐标: {val}")
        append_infer_log(f"点选回填 {pick_target}(比例) -> {val}")
        state["preview_pick_target"] = ""

    lbl_preview.bind("<Button-1>", on_preview_click_pick_region)

    def clear_all_regions_clicked() -> None:
        for ent in (ent_region_me, ent_region_my_play, ent_region_up, ent_region_down):
            ent.delete(0, tk.END)
        state["preview_pick_points"] = []
        state["preview_pick_target"] = ""
        state["region_parse_error_last"] = ""
        set_status("已清空四块区域坐标")
        append_infer_log("已执行一键清空四块区域")

    btn_clear_regions.config(command=clear_all_regions_clicked)
    btn_pick_me.config(command=lambda: arm_pick_target("我的手牌"))
    btn_pick_my_play.config(command=lambda: arm_pick_target("我的出牌"))
    btn_pick_up.config(command=lambda: arm_pick_target("上家区间"))
    btn_pick_down.config(command=lambda: arm_pick_target("下家区间"))

    def _hide_overlay() -> None:
        ow = state.get("overlay_win")
        if ow is not None:
            try:
                ow.withdraw()
            except Exception:
                pass

    def _ensure_overlay() -> tuple[tk.Toplevel, tk.Canvas]:
        ow = state.get("overlay_win")
        cv = state.get("overlay_canvas")
        if ow is not None and cv is not None:
            return ow, cv
        ow = tk.Toplevel(root)
        ow.withdraw()
        ow.overrideredirect(True)
        ow.attributes("-topmost", True)
        ow.configure(bg="#ff00ff")
        try:
            ow.wm_attributes("-transparentcolor", "#ff00ff")
        except Exception:
            pass
        try:
            ow.attributes("-disabled", True)
        except Exception:
            pass
        cv = tk.Canvas(ow, bg="#ff00ff", highlightthickness=0, bd=0)
        cv.pack(fill=tk.BOTH, expand=True)
        state["overlay_win"] = ow
        state["overlay_canvas"] = cv
        return ow, cv

    def _overlay_label(model, cls_id: int, conf: float) -> str:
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

    def log_detect_brief(model, result_obj, *, prefix: str) -> None:
        """把单帧检测结果按框明细写入日志。"""
        boxes = getattr(result_obj, "boxes", None)
        if boxes is None:
            append_infer_log(f"{prefix}：无可读检测框信息")
            return
        n = len(boxes)
        append_infer_log(f"{prefix}：检测到 {n} 个目标")
        if n <= 0:
            return
        for i, box in enumerate(boxes, start=1):
            try:
                x1, y1, x2, y2 = box.xyxy[0].tolist()
                cls_id = int(box.cls[0].item()) if hasattr(box, "cls") else -1
                conf = float(box.conf[0].item()) if hasattr(box, "conf") else 0.0
                label = _overlay_label(model, cls_id, conf)
                append_infer_log(
                    f"  #{i} {label} box=({int(x1)},{int(y1)})-({int(x2)},{int(y2)})"
                )
            except Exception:
                append_infer_log(f"  #{i} 结果解析失败")

    def collect_region_specs(frame_w: int, frame_h: int) -> list[dict]:
        specs: list[dict] = []
        raw_rows = [
            ("我的手牌", ent_region_me.get().strip(), (0, 220, 80), "#00ff66"),
            ("我的出牌", ent_region_my_play.get().strip(), (220, 40, 220), "#cc66ff"),
            ("上家区间", ent_region_up.get().strip(), (0, 160, 255), "#ffa500"),
            ("下家区间", ent_region_down.get().strip(), (255, 128, 0), "#3fa0ff"),
        ]
        for name, raw, bgr, tk_color in raw_rows:
            if not raw:
                continue
            try:
                rect = _parse_region_xyxy(raw, frame_w, frame_h)
            except ValueError as e:
                msg = f"{name} 配置错误：{e}"
                if state.get("region_parse_error_last") != msg:
                    state["region_parse_error_last"] = msg
                    append_infer_log(msg)
                    set_status(msg)
                continue
            if rect is None:
                continue
            specs.append({"name": name, "rect": rect, "bgr": bgr, "tk": tk_color})
        if specs:
            state["region_parse_error_last"] = ""
        return specs

    def draw_region_specs_bgr(image_bgr: np.ndarray, specs: list[dict]) -> np.ndarray:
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

    def log_region_hits(model, result_obj, specs: list[dict], *, prefix: str) -> None:
        if not specs:
            return
        boxes = getattr(result_obj, "boxes", None)
        if boxes is None:
            append_infer_log(f"{prefix}：区域统计不可用（无 boxes）")
            return
        hits: dict[str, list[str]] = {it["name"]: [] for it in specs}
        for box in boxes:
            try:
                x1, y1, x2, y2 = box.xyxy[0].tolist()
                cx = 0.5 * (x1 + x2)
                cy = 0.5 * (y1 + y2)
                cls_id = int(box.cls[0].item()) if hasattr(box, "cls") else -1
                conf = float(box.conf[0].item()) if hasattr(box, "conf") else 0.0
                label = _overlay_label(model, cls_id, conf)
            except Exception:
                continue
            for it in specs:
                rx1, ry1, rx2, ry2 = it["rect"]
                if rx1 <= cx <= rx2 and ry1 <= cy <= ry2:
                    hits[it["name"]].append(label)
                    break
        append_infer_log(f"{prefix}：区域命中统计")
        for it in specs:
            nm = it["name"]
            arr = hits.get(nm, [])
            if not arr:
                append_infer_log(f"  - {nm}: 0")
            else:
                append_infer_log(f"  - {nm}: {len(arr)} -> {', '.join(arr)}")

    def update_overlay_boxes(result_obj, model, hwnd: int, win_w: int, win_h: int, region_specs: list[dict] | None = None) -> None:
        if not var_overlay.get():
            _hide_overlay()
            return
        if user32.IsIconic(hwnd):
            _hide_overlay()
            return
        geom = _window_client_rect(hwnd)
        if not geom:
            _hide_overlay()
            return
        left, top, gw, gh = geom
        if gw <= 0 or gh <= 0:
            _hide_overlay()
            return
        ow, cv = _ensure_overlay()
        try:
            ow.geometry(f"{gw}x{gh}+{left}+{top}")
            cv.config(width=gw, height=gh)
            cv.delete("all")
            boxes = getattr(result_obj, "boxes", None)
            if boxes is not None:
                for box in boxes:
                    try:
                        x1, y1, x2, y2 = box.xyxy[0].tolist()
                        cls_id = int(box.cls[0].item()) if hasattr(box, "cls") else -1
                        conf = float(box.conf[0].item()) if hasattr(box, "conf") else 0.0
                    except Exception:
                        continue
                    x1 = max(0.0, min(float(win_w), float(x1)))
                    y1 = max(0.0, min(float(win_h), float(y1)))
                    x2 = max(0.0, min(float(win_w), float(x2)))
                    y2 = max(0.0, min(float(win_h), float(y2)))
                    if x2 - x1 < 2 or y2 - y1 < 2:
                        continue
                    cv.create_rectangle(x1, y1, x2, y2, outline="#00ff66", width=2)
                    label = _overlay_label(model, cls_id, conf)
                    tx, ty = x1 + 3, max(0.0, y1 - 18)
                    tw = max(56, len(label) * 8)
                    cv.create_rectangle(tx - 2, ty - 1, tx + tw, ty + 16, fill="#00ff66", outline="#00ff66")
                    cv.create_text(tx, ty, text=label, fill="black", anchor="nw", font=("Consolas", 9, "bold"))
            if region_specs:
                for it in region_specs:
                    x1, y1, x2, y2 = it["rect"]
                    color = it["tk"]
                    name = it["name"]
                    cv.create_rectangle(x1, y1, x2, y2, outline=color, width=2)
                    cv.create_text(x1 + 4, max(10, y1 - 10), text=name, fill=color, anchor="nw", font=("Consolas", 10, "bold"))
            ow.deiconify()
            ow.lift()
            ow.update_idletasks()
        except Exception:
            _hide_overlay()

    def _close_opencv_preview() -> None:
        win_name = str(state.get("opencv_preview_window", "YOLO实时预览(OpenCV)"))
        try:
            cv2.destroyWindow(win_name)
            cv2.waitKey(1)
        except Exception:
            pass

    def update_opencv_preview(image_bgr: np.ndarray, win_w: int, win_h: int, pad_w: int, pad_h: int) -> None:
        if not var_cv_preview.get():
            _close_opencv_preview()
            return
        win_name = str(state.get("opencv_preview_window", "YOLO实时预览(OpenCV)"))
        try:
            vis = image_bgr.copy()
            cv2.putText(
                vis,
                f"window={win_w}x{win_h} infer={pad_w}x{pad_h}",
                (12, 24),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (50, 220, 50),
                2,
                cv2.LINE_AA,
            )
            cv2.imshow(win_name, vis)
            cv2.waitKey(1)
        except Exception:
            pass

    def _infer_device() -> str:
        """留空视为 cuda（与界面默认一致）。"""
        s = ent_infer_dev.get().strip()
        return s if s else "cuda"

    def load_model_clicked() -> None:
        if state["infer_running"]:
            append_infer_log("请先停止「识别」再加载模型")
            set_status("识别进行中，无法重复加载")
            return
        wp = selected_weights_path()
        if not wp.is_file():
            append_infer_log(f"错误：找不到权重文件 {wp}")
            set_status("加载模型：权重路径无效")
            return
        try:
            imgsz = int(ent_infer_sz.get().strip())
        except ValueError:
            append_infer_log("错误：imgsz 需为整数")
            return
        dev = "cuda"
        wkey = str(wp.resolve())
        append_infer_log(f"正在加载模型 → CUDA（权重 {wp.name}）…")
        root.update_idletasks()
        try:
            state["yolo"] = yinfer.load_yolo_to_device(wp, device=dev)
            state["infer_weights_loaded"] = wkey
        except Exception as e:
            state["yolo"] = None
            state["infer_weights_loaded"] = None
            append_infer_log(f"加载失败: {e}")
            set_status("加载模型失败")
            return
        try:
            md = state["yolo"]
            append_infer_log(f"已加载 nc={len(md.names)}，权重驻留设备: {md.device}")
            warm = yinfer.warmup_gpu(md, imgsz=imgsz, device=dev)
            append_infer_log(f"GPU/设备预热约 {warm.dt_ms:.0f}ms")
        except Exception as e:
            append_infer_log(f"预热失败（模型已加载）: {e}")
        set_status("模型已加载到 CUDA，可开始识别")

    def unload_model_clicked() -> None:
        if state["infer_running"]:
            append_infer_log("请先停止「识别」再卸载模型")
            set_status("识别进行中，无法卸载")
            return
        if state.get("yolo") is None:
            append_infer_log("当前没有已加载的模型")
            set_status("当前无已加载模型，无需卸载 CUDA")
            return
        state["yolo"] = None
        state["infer_weights_loaded"] = None
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception as e:
            append_infer_log(f"释放 CUDA 缓存时提示: {e}")
        append_infer_log("已从内存卸载模型（并尝试 empty_cache）")
        set_status("已卸载 CUDA 上的模型")

    btn_load_model.config(command=load_model_clicked)
    btn_unload_model.config(command=unload_model_clicked)

    def preview_once_clicked() -> None:
        hwnd = selected_hwnd()
        if hwnd is None:
            return
        if user32.IsIconic(hwnd):
            append_infer_log("右侧预览：窗口已最小化，请先还原")
            set_status("窗口已最小化")
            return
        try:
            imgsz = int(ent_infer_sz.get().strip())
            conf = float(ent_infer_conf.get().strip().replace(",", "."))
        except ValueError:
            append_infer_log("右侧预览：imgsz / conf 格式不对")
            return
        wp = selected_weights_path()
        if not wp.is_file():
            append_infer_log(f"右侧预览：找不到权重 {wp}")
            set_status("权重路径无效")
            return
        try:
            bgr = _grab_window_content_bgr(hwnd)
        except Exception as e:
            append_infer_log(f"右侧预览：截图失败 {e}")
            return
        bgr_infer, win_w, win_h, pad_w, pad_h = pad_bgr_to_stride32_bottom_right(bgr)
        dev = _infer_device()
        wkey = str(wp.resolve())
        if state.get("infer_weights_loaded") != wkey or state.get("yolo") is None:
            try:
                state["yolo"] = yinfer.load_yolo_to_device(wp, device=dev)
                state["infer_weights_loaded"] = wkey
            except Exception as e:
                state["yolo"] = None
                state["infer_weights_loaded"] = None
                append_infer_log(f"右侧预览：加载模型失败 {e}")
                return
        try:
            _det, r = yinfer.predict_bgr_full(
                state["yolo"], bgr_infer, imgsz=imgsz, conf=conf, device=dev
            )
        except Exception as e:
            append_infer_log(f"右侧预览：推理失败 {e}")
            return
        region_specs = collect_region_specs(win_w, win_h)
        vis_marked = draw_region_specs_bgr(r.plot(), region_specs)
        update_right_preview(vis_marked, win_w=win_w, win_h=win_h, pad_w=pad_w, pad_h=pad_h)
        update_overlay_boxes(
            r, state["yolo"], hwnd=hwnd, win_w=win_w, win_h=win_h, region_specs=region_specs
        )
        update_opencv_preview(vis_marked, win_w=win_w, win_h=win_h, pad_w=pad_w, pad_h=pad_h)
        log_region_hits(state["yolo"], r, region_specs, prefix="右侧预览")
        set_status("右侧预览已刷新")

    btn_preview_right.config(command=preview_once_clicked)

    def on_overlay_toggle() -> None:
        if not var_overlay.get():
            _hide_overlay()
            return
        append_infer_log("已启用透明层叠框（识别时实时更新）")

    chk_overlay.config(command=on_overlay_toggle)

    def on_cv_preview_toggle() -> None:
        if not var_cv_preview.get():
            _close_opencv_preview()
            return
        append_infer_log("已启用 OpenCV 弹窗预览（识别时实时更新）")

    chk_cv_preview.config(command=on_cv_preview_toggle)

    def test_one_detect_clicked() -> None:
        hwnd = selected_hwnd()
        if hwnd is None:
            return
        if user32.IsIconic(hwnd):
            append_infer_log("单次识别：窗口已最小化，请先还原")
            set_status("窗口已最小化")
            return
        geom = _window_client_rect(hwnd)
        if not geom:
            append_infer_log("单次识别：无法读取窗口区域")
            return
        _left, _top, w, h = geom
        try:
            bgr = _grab_window_content_bgr(hwnd)
        except Exception as e:
            append_infer_log(f"单次识别：截图失败 {e}")
            return

        bgr_infer, win_w, win_h, pad_w, pad_h = pad_bgr_to_stride32_bottom_right(bgr)
        if pad_w != win_w or pad_h != win_h:
            append_infer_log(
                f"单次识别：外框截图 {win_w}×{win_h}，已底/右补黑至 {pad_w}×{pad_h} 再推理"
            )

        wp = selected_weights_path()
        if not wp.is_file():
            append_infer_log(f"错误：找不到权重 {wp}")
            set_status("权重路径无效")
            return
        try:
            imgsz = int(ent_infer_sz.get().strip())
            conf = float(ent_infer_conf.get().strip().replace(",", "."))
        except ValueError:
            append_infer_log("错误：imgsz / conf 格式不对")
            return

        dev = _infer_device()
        wkey = str(wp.resolve())
        if state.get("infer_weights_loaded") != wkey or state.get("yolo") is None:
            append_infer_log("单次识别：正在加载模型…")
            root.update_idletasks()
            try:
                state["yolo"] = yinfer.load_yolo_to_device(wp, device=dev)
                state["infer_weights_loaded"] = wkey
            except Exception as e:
                state["yolo"] = None
                state["infer_weights_loaded"] = None
                append_infer_log(f"加载失败: {e}")
                set_status("单次识别：加载模型失败")
                return

        model = state["yolo"]
        try:
            det, r = yinfer.predict_bgr_full(
                model, bgr_infer, imgsz=imgsz, conf=conf, device=dev
            )
        except Exception as e:
            append_infer_log(f"单次识别：推理失败 {e}")
            set_status("单次识别失败")
            return

        out_base = Path(ent_out.get().strip() or str(default_out))
        det_dir = (out_base.resolve().parent / "yoyo_detect_test")
        det_dir.mkdir(parents=True, exist_ok=True)
        stem = datetime.now().strftime("yoyo_%Y%m%d_%H%M%S_%f")[:-3]

        raw_p = det_dir / f"{stem}_raw.png"
        vis_p = det_dir / f"{stem}_vis.jpg"
        lab_p = det_dir / f"{stem}.txt"
        rep_p = det_dir / f"{stem}_report.txt"

        if not cv2.imwrite(str(raw_p), bgr):
            append_infer_log(f"写入失败: {raw_p}")
            return
        try:
            vis = r.plot()
            if not cv2.imwrite(str(vis_p), vis):
                append_infer_log(f"写入失败: {vis_p}")
        except Exception as e:
            append_infer_log(f"可视化保存异常: {e}")

        try:
            if lab_p.exists():
                lab_p.unlink()
            r.save_txt(lab_p, save_conf=True)
        except Exception as e:
            append_infer_log(f"标签保存异常: {e}")

        try:
            with open(rep_p, "w", encoding="utf-8") as rf:
                rf.write(
                    yinfer.format_detect_zones_report(
                        model,
                        r,
                        frame_w=pad_w,
                        frame_h=pad_h,
                        dt_ms=det.dt_ms,
                    )
                    + "\n"
                )
                rf.write(f"权重: {wp}\n")
                rf.write(
                    f"窗口截图: {win_w}×{win_h}  推理画布(含补边): {pad_w}×{pad_h}  "
                    f"conf={conf} imgsz={imgsz} device={dev!r}\n"
                )
        except OSError as e:
            append_infer_log(f"摘要写入失败: {e}")

        append_infer_log_block(
            yinfer.format_detect_zones_report(
                model, r, frame_w=pad_w, frame_h=pad_h, dt_ms=det.dt_ms
            )
        )
        log_detect_brief(model, r, prefix="单次识别结果")
        region_specs = collect_region_specs(win_w, win_h)
        log_region_hits(model, r, region_specs, prefix="单次识别结果")
        append_infer_log(
            f"单次识别已保存 → {det_dir} （{stem}_raw.png / _vis.jpg / .txt / _report.txt）"
        )
        set_status(
            f"单次识别已写入 {det_dir}{_yolo_stride32_hint(win_w, win_h)}"
            + ("（已补边推理）" if pad_w != win_w or pad_h != win_h else "")
        )
        try:
            vis_marked = draw_region_specs_bgr(vis, region_specs)
            update_right_preview(vis_marked, win_w=win_w, win_h=win_h, pad_w=pad_w, pad_h=pad_h)
            update_overlay_boxes(
                r, model, hwnd=hwnd, win_w=win_w, win_h=win_h, region_specs=region_specs
            )
            update_opencv_preview(vis_marked, win_w=win_w, win_h=win_h, pad_w=pad_w, pad_h=pad_h)
        except Exception:
            pass

    btn_one_detect.config(command=test_one_detect_clicked)

    def toggle_infer_test() -> None:
        if state["infer_running"]:
            state["infer_running"] = False
            state["infer_hwnd"] = None
            if state["infer_job"] is not None:
                root.after_cancel(state["infer_job"])
                state["infer_job"] = None
            _hide_overlay()
            _close_opencv_preview()
            btn_infer.config(text="开始识别")
            append_infer_log("已停止识别")
            return

        hwnd = selected_hwnd()
        if hwnd is None:
            return
        wp = selected_weights_path()
        if not wp.is_file():
            append_infer_log(f"错误：找不到权重文件 {wp}")
            set_status("识别：权重路径无效")
            return
        try:
            delay_ms = float(ent_infer_delay_ms.get().strip().replace(",", "."))
        except ValueError:
            append_infer_log("错误：延迟时间格式不对（毫秒）")
            return
        if delay_ms < 0:
            append_infer_log("错误：延迟时间请 ≥ 0 ms")
            return
        try:
            imgsz = int(ent_infer_sz.get().strip())
        except ValueError:
            append_infer_log("错误：imgsz 需为整数")
            return
        try:
            conf = float(ent_infer_conf.get().strip().replace(",", "."))
        except ValueError:
            append_infer_log("错误：conf 格式不对")
            return

        wkey = str(wp.resolve())
        if state.get("infer_weights_loaded") != wkey:
            state["yolo"] = None
        state["infer_hwnd"] = int(hwnd)
        state["infer_running"] = True
        state["infer_stride32_pad_logged"] = False
        btn_infer.config(text="停止识别")
        append_infer_log(
            f"启动识别（对窗口截图画面）权重={wp.name} 延迟={int(delay_ms)}ms imgsz={imgsz} conf={conf} "
            "（每轮识别完成后再进入下一轮）"
        )
        append_infer_log("识别中将自动刷新右侧叠框预览")
        g0 = _window_rect(int(hwnd))
        if g0:
            ow, oh = g0[2], g0[3]
            append_infer_log(
                f"每帧截图 = 窗口外框 {ow}×{oh} 像素；若非32倍数将自动底/右补黑边后再推理"
            )

        def infer_tick() -> None:
            loop_start = time.perf_counter()
            if not state["infer_running"]:
                return
            hwnd2 = state.get("infer_hwnd")
            if hwnd2 is None or not user32.IsWindow(hwnd2):
                state["infer_running"] = False
                state["infer_hwnd"] = None
                _hide_overlay()
                _close_opencv_preview()
                btn_infer.config(text="开始识别")
                append_infer_log("已停止：目标窗口已关闭或无效")
                return

            if user32.IsIconic(hwnd2):
                append_infer_log("跳过：窗口已最小化")
                state["infer_job"] = root.after(int(delay_ms), infer_tick)
                return

            geom = _window_client_rect(hwnd2)
            if not geom:
                append_infer_log("跳过：无法读取窗口区域")
                state["infer_job"] = root.after(int(delay_ms), infer_tick)
                return

            _left, _top, w, h = geom
            try:
                bgr = _grab_window_content_bgr(hwnd2)
            except Exception as e:
                append_infer_log(f"截图失败: {e}")
                state["infer_job"] = root.after(int(delay_ms), infer_tick)
                return

            bgr_infer, win_w, win_h, pad_w, pad_h = pad_bgr_to_stride32_bottom_right(bgr)
            if (pad_w != win_w or pad_h != win_h) and not state.get(
                "infer_stride32_pad_logged"
            ):
                append_infer_log(
                    f"外框截图 {win_w}×{win_h} 非32倍数，已底/右补黑至 {pad_w}×{pad_h} 再推理（本条仅提示一次）"
                )
                state["infer_stride32_pad_logged"] = True

            dev = _infer_device()
            if state["yolo"] is None:
                try:
                    state["yolo"] = yinfer.load_yolo_to_device(wp, device=dev)
                    state["infer_weights_loaded"] = wkey
                    append_infer_log(
                        f"模型已加载 nc={len(state['yolo'].names)} 设备={state['yolo'].device}"
                    )
                    warm = yinfer.warmup_gpu(state["yolo"], imgsz=imgsz, device=dev)
                    append_infer_log(
                        f"设备预热约 {warm.dt_ms:.0f}ms（首帧真实画面不应再出现数秒延迟）"
                    )
                except Exception as e:
                    append_infer_log(f"加载模型失败: {e}")
                    state["infer_running"] = False
                    state["infer_hwnd"] = None
                    _hide_overlay()
                    _close_opencv_preview()
                    btn_infer.config(text="开始识别")
                    return

            model = state["yolo"]
            try:
                det, r = yinfer.predict_bgr_full(
                    model,
                    bgr_infer,
                    imgsz=imgsz,
                    conf=conf,
                    device=dev,
                )
            except Exception as e:
                append_infer_log(f"推理失败: {e}")
                state["infer_job"] = root.after(int(delay_ms), infer_tick)
                return

            append_infer_log_block(
                yinfer.format_detect_zones_report(
                    model, r, frame_w=pad_w, frame_h=pad_h, dt_ms=det.dt_ms
                )
            )
            if det.n_boxes == 0:
                append_infer_log(
                    "若画面里明显有牌/按钮，可试 conf=0.1 或与训练截图对比光照、窗口尺寸"
                )
            region_specs = collect_region_specs(win_w, win_h)
            vis_marked = draw_region_specs_bgr(r.plot(), region_specs)
            update_right_preview(vis_marked, win_w=win_w, win_h=win_h, pad_w=pad_w, pad_h=pad_h)
            update_overlay_boxes(
                r, model, hwnd=hwnd2, win_w=win_w, win_h=win_h, region_specs=region_specs
            )
            update_opencv_preview(vis_marked, win_w=win_w, win_h=win_h, pad_w=pad_w, pad_h=pad_h)
            log_region_hits(model, r, region_specs, prefix="连续识别")

            if state["infer_running"]:
                elapsed_ms = int((time.perf_counter() - loop_start) * 1000)
                wait_ms = max(0, int(delay_ms) - elapsed_ms)
                state["infer_job"] = root.after(wait_ms, infer_tick)

        infer_tick()

    btn_infer.config(command=toggle_infer_test)

    refresh_list()
    root.protocol("WM_DELETE_WINDOW", lambda: (_hide_overlay(), _close_opencv_preview(), root.destroy()))
    root.mainloop()


def _open_folder(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)
    try:
        os_result = ctypes.windll.shell32.ShellExecuteW(None, "open", str(path.resolve()), None, None, 1)
        if os_result <= 32:
            raise OSError(os_result)
    except Exception:
        import subprocess

        subprocess.Popen(["explorer", str(path.resolve())], shell=False)


if __name__ == "__main__":
    main()
