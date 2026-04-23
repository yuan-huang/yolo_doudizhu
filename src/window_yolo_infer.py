"""
对单帧 BGR 图像做 YOLO 检测（供截屏工具、其它脚本复用）。

用法示例:
  from window_yolo_infer import (
      load_yolo_to_device,
      warmup_gpu,
      predict_bgr_full,
      format_detect_zones_report,
  )
  model = load_yolo_to_device("runs/detect/.../best.pt", device="0")
  det, r = predict_bgr_full(model, frame, imgsz=640, conf=0.25, device="0")
  h, w = frame.shape[:2]
  print(format_detect_zones_report(model, r, frame_w=w, frame_h=h, dt_ms=det.dt_ms))  # 三行：上家/下家/手牌
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np


def normalize_yolo_device(device: str | int | None) -> str | int:
    """供 ``model.to`` / ``predict(device=...)`` 使用：纯数字字符串转为 ``int``，避免部分环境下 ``\"0\"`` 报错。"""
    if device is None:
        return 0
    if isinstance(device, int):
        return device
    s = str(device).strip()
    if not s:
        return 0
    low = s.lower()
    if low == "cpu":
        return "cpu"
    if low == "cuda":
        return "cuda"
    if s.isdigit():
        return int(s)
    return s


@dataclass(frozen=True)
class BgrDetectResult:
    """单帧检测结果（不含图像）。"""

    n_boxes: int
    dt_ms: float
    summary: str
    detail: str


@dataclass(frozen=True)
class DetectionBox:
    """单个检测框（像素坐标，与 Ultralytics 原图尺度一致）。"""

    cls_id: int
    name: str
    conf: float
    x1: float
    y1: float
    x2: float
    y2: float

    @property
    def cx(self) -> float:
        return (self.x1 + self.x2) * 0.5

    @property
    def cy(self) -> float:
        return (self.y1 + self.y2) * 0.5


def detection_boxes_from_result(model: Any, r: Any) -> list[DetectionBox]:
    """从 ``ultralytics.engine.results.Results`` 解析出带类别名与坐标的框列表。"""
    boxes = getattr(r, "boxes", None)
    if boxes is None or len(boxes) == 0:
        return []
    out: list[DetectionBox] = []
    for b in boxes:
        xy = b.xyxy[0].detach().cpu().numpy().tolist()
        x1, y1, x2, y2 = float(xy[0]), float(xy[1]), float(xy[2]), float(xy[3])
        ci = int(b.cls[0])
        cf = float(b.conf[0])
        lab = class_name_for(model, ci)
        out.append(
            DetectionBox(
                cls_id=ci,
                name=lab,
                conf=cf,
                x1=x1,
                y1=y1,
                x2=x2,
                y2=y2,
            )
        )
    return out


CLS_LANDLORD_SELF = 20


def _fmt_names_left_to_right(boxes: list[DetectionBox]) -> str:
    if not boxes:
        return "(无)"
    boxes = sorted(boxes, key=lambda b: b.cx)
    return " ".join(b.name for b in boxes)


def format_detect_zones_report(
    model: Any,
    r: Any,
    *,
    frame_w: int,
    frame_h: int,
    dt_ms: float,
) -> str:
    """三行输出：上家出牌（cx<0.5 且 cy<0.5）、下家出牌（cx≥0.5 且 cy<0.5）、手牌（cy≥0.5，不含 cls=20）。cls=20 仅在第三行末标 (标记成地主)。"""
    fw = max(int(frame_w), 1)
    fh = max(int(frame_h), 1)
    boxes = detection_boxes_from_result(model, r)
    if not boxes:
        return (
            f"上家出牌: (无)  |  {frame_w}×{frame_h} {dt_ms:.0f}ms\n"
            "下家出牌: (无)\n"
            "我的手牌: (无)"
        )

    upper: list[DetectionBox] = []
    lower: list[DetectionBox] = []
    hand: list[DetectionBox] = []
    landlord = False

    for b in boxes:
        if b.cls_id == CLS_LANDLORD_SELF:
            landlord = True
            continue
        nx = b.cx / fw
        ny = b.cy / fh
        if ny >= 0.5:
            hand.append(b)
        elif ny < 0.5 and nx < 0.5:
            upper.append(b)
        else:
            lower.append(b)

    line1 = f"上家出牌: {_fmt_names_left_to_right(upper)}  |  {frame_w}×{frame_h} {dt_ms:.0f}ms"
    line2 = f"下家出牌: {_fmt_names_left_to_right(lower)}"
    hand_str = _fmt_names_left_to_right(hand)
    if landlord:
        if hand:
            line3 = f"我的手牌: {hand_str} (标记成地主)"
        else:
            line3 = "我的手牌: (标记成地主)"
    else:
        line3 = f"我的手牌: {hand_str}"
    return "\n".join((line1, line2, line3))


def load_yolo(weights: Path | str) -> Any:
    from ultralytics import YOLO

    return YOLO(str(weights))


def load_yolo_to_device(weights: Path | str, device: str | int | None = "0") -> Any:
    """加载权重并把 `nn.Module` 放到指定设备（``0``/``1`` 或 ``\"0\"``/``\"1\"`` 均会规范为整型 GPU 序号）。"""
    from ultralytics import YOLO

    dev = normalize_yolo_device(device)
    model = YOLO(str(weights))
    model.to(dev)
    return model


def warmup_gpu(model: Any, *, imgsz: int = 640, device: str | int = "") -> BgrDetectResult:
    """对全黑图做一次推理，摊平 CUDA/cudnn 首次开销（避免真实首帧耗时数秒）。"""
    dummy = np.zeros((imgsz, imgsz, 3), dtype=np.uint8)
    return predict_bgr(model, dummy, imgsz=imgsz, conf=0.99, device=device)


def class_name_for(model: Any, cls_id: int) -> str:
    names = getattr(model, "names", None) or {}
    if isinstance(names, dict):
        return str(names.get(cls_id, names.get(str(cls_id), str(cls_id))))
    if isinstance(names, (list, tuple)) and 0 <= cls_id < len(names):
        return str(names[cls_id])
    return str(cls_id)


def predict_bgr_full(
    model: Any,
    bgr: np.ndarray,
    *,
    imgsz: int = 640,
    conf: float = 0.25,
    device: str | int = "",
    max_detail_boxes: int = 24,
) -> tuple[BgrDetectResult, Any]:
    """推理并返回 ``(BgrDetectResult, ultralytics Results)``，便于 ``plot()`` / ``save_txt()``。"""
    t0 = time.perf_counter()
    kw: dict[str, Any] = dict(
        source=bgr,
        imgsz=imgsz,
        conf=conf,
        verbose=False,
    )
    if device is not None and not (isinstance(device, str) and not device.strip()):
        kw["device"] = normalize_yolo_device(device)
    results = model.predict(**kw)
    r = results[0]
    dt_ms = (time.perf_counter() - t0) * 1000

    boxes = r.boxes
    if boxes is None or len(boxes) == 0:
        det = BgrDetectResult(
            n_boxes=0,
            dt_ms=dt_ms,
            summary="(无检测)",
            detail="",
        )
        return det, r

    counts: dict[str, int] = {}
    parts: list[str] = []
    for b in boxes:
        ci = int(b.cls[0])
        cf = float(b.conf[0])
        lab = class_name_for(model, ci)
        counts[lab] = counts.get(lab, 0) + 1
        parts.append(f"{lab}:{cf:.2f}")
    summary = " ".join(f"{k}×{v}" for k, v in sorted(counts.items()))
    detail = " | ".join(parts[:max_detail_boxes])
    if len(parts) > max_detail_boxes:
        detail += f" | …共{len(parts)}框"
    det = BgrDetectResult(
        n_boxes=len(boxes),
        dt_ms=dt_ms,
        summary=summary,
        detail=detail,
    )
    return det, r


def predict_bgr(
    model: Any,
    bgr: np.ndarray,
    *,
    imgsz: int = 640,
    conf: float = 0.25,
    device: str | int = "",
    max_detail_boxes: int = 24,
) -> BgrDetectResult:
    """对一帧 BGR 图推理，返回结构化结果与耗时。"""
    det, _r = predict_bgr_full(
        model,
        bgr,
        imgsz=imgsz,
        conf=conf,
        device=device,
        max_detail_boxes=max_detail_boxes,
    )
    return det


def format_detect_log_line(result: BgrDetectResult, frame_w: int, frame_h: int) -> str:
    """格式化为截屏工具日志里的一行文本。"""
    if result.n_boxes == 0:
        return f"0 框 | {result.summary} | {result.dt_ms:.0f}ms | 画面 {frame_w}×{frame_h}"
    return f"{result.n_boxes} 框 | {result.summary} | {result.dt_ms:.0f}ms | {result.detail}"
