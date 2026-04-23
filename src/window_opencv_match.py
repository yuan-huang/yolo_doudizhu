from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np


@dataclass(frozen=True)
class TemplateItem:
    label: str
    path: Path
    image_gray: np.ndarray
    width: int
    height: int


@dataclass(frozen=True)
class MatchBox:
    label: str
    score: float
    x1: int
    y1: int
    x2: int
    y2: int
    roi_name: str


@dataclass(frozen=True)
class MatchResult:
    elapsed_ms: float
    matches: list[MatchBox]


def load_templates(template_dir: Path) -> list[TemplateItem]:
    items: list[TemplateItem] = []
    if not template_dir.is_dir():
        return items
    for p in sorted(template_dir.rglob("*")):
        if p.suffix.lower() not in {".png", ".jpg", ".jpeg", ".bmp", ".webp"}:
            continue
        img = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
        if img is None or img.size == 0:
            continue
        h, w = img.shape[:2]
        if w < 8 or h < 8:
            continue
        items.append(
            TemplateItem(
                label=p.stem,
                path=p,
                image_gray=img,
                width=w,
                height=h,
            )
        )
    return items


def _iou(a: MatchBox, b: MatchBox) -> float:
    x1 = max(a.x1, b.x1)
    y1 = max(a.y1, b.y1)
    x2 = min(a.x2, b.x2)
    y2 = min(a.y2, b.y2)
    iw = max(0, x2 - x1)
    ih = max(0, y2 - y1)
    inter = float(iw * ih)
    if inter <= 0:
        return 0.0
    area_a = float(max(0, a.x2 - a.x1) * max(0, a.y2 - a.y1))
    area_b = float(max(0, b.x2 - b.x1) * max(0, b.y2 - b.y1))
    den = area_a + area_b - inter
    return inter / den if den > 0 else 0.0


def _nms(matches: list[MatchBox], iou_thres: float) -> list[MatchBox]:
    sorted_boxes = sorted(matches, key=lambda x: x.score, reverse=True)
    out: list[MatchBox] = []
    for cur in sorted_boxes:
        if all(_iou(cur, kept) <= iou_thres for kept in out):
            out.append(cur)
    return out


def default_rois(frame_w: int, frame_h: int) -> list[tuple[str, tuple[int, int, int, int]]]:
    return [
        ("上家区", (0, 0, frame_w // 2, frame_h // 2)),
        ("下家区", (frame_w // 2, 0, frame_w, frame_h // 2)),
        ("手牌区", (0, frame_h // 2, frame_w, frame_h)),
    ]


def _safe_clip_roi(
    roi: tuple[int, int, int, int], frame_w: int, frame_h: int
) -> tuple[int, int, int, int] | None:
    x1, y1, x2, y2 = roi
    x1 = max(0, min(frame_w, int(x1)))
    x2 = max(0, min(frame_w, int(x2)))
    y1 = max(0, min(frame_h, int(y1)))
    y2 = max(0, min(frame_h, int(y2)))
    if x2 <= x1 or y2 <= y1:
        return None
    return x1, y1, x2, y2


def match_frame(
    frame_bgr: np.ndarray,
    templates: list[TemplateItem],
    *,
    score_thres: float = 0.78,
    iou_thres: float = 0.35,
    topk_per_template: int = 5,
    rois: list[tuple[str, tuple[int, int, int, int]]] | None = None,
) -> MatchResult:
    t0 = perf_counter()
    if frame_bgr.size == 0 or not templates:
        return MatchResult(elapsed_ms=0.0, matches=[])
    gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
    h, w = gray.shape[:2]
    use_rois = rois if rois else default_rois(w, h)
    all_boxes: list[MatchBox] = []

    for roi_name, roi in use_rois:
        clipped = _safe_clip_roi(roi, w, h)
        if clipped is None:
            continue
        rx1, ry1, rx2, ry2 = clipped
        roi_gray = gray[ry1:ry2, rx1:rx2]
        rh, rw = roi_gray.shape[:2]
        if rh < 8 or rw < 8:
            continue
        for t in templates:
            if t.width > rw or t.height > rh:
                continue
            res = cv2.matchTemplate(roi_gray, t.image_gray, cv2.TM_CCOEFF_NORMED)
            ys, xs = np.where(res >= score_thres)
            if ys.size == 0:
                continue
            cand = sorted(
                ((float(res[y, x]), int(x), int(y)) for y, x in zip(ys, xs)),
                key=lambda x: x[0],
                reverse=True,
            )[: max(1, int(topk_per_template))]
            for score, x, y in cand:
                all_boxes.append(
                    MatchBox(
                        label=t.label,
                        score=score,
                        x1=rx1 + x,
                        y1=ry1 + y,
                        x2=rx1 + x + t.width,
                        y2=ry1 + y + t.height,
                        roi_name=roi_name,
                    )
                )
    kept = _nms(all_boxes, iou_thres=iou_thres)
    return MatchResult(elapsed_ms=(perf_counter() - t0) * 1000.0, matches=kept)


def draw_matches(frame_bgr: np.ndarray, matches: list[MatchBox]) -> np.ndarray:
    vis = frame_bgr.copy()
    for m in matches:
        cv2.rectangle(vis, (m.x1, m.y1), (m.x2, m.y2), (30, 220, 80), 2)
        text = f"{m.label}:{m.score:.2f}"
        cv2.putText(
            vis,
            text,
            (m.x1, max(12, m.y1 - 6)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            (40, 40, 220),
            1,
            cv2.LINE_AA,
        )
    return vis


def format_match_line(result: MatchResult, frame_w: int, frame_h: int) -> str:
    if not result.matches:
        return f"0 命中 | {result.elapsed_ms:.0f}ms | 画面 {frame_w}x{frame_h}"
    counts: dict[str, int] = {}
    for m in result.matches:
        counts[m.label] = counts.get(m.label, 0) + 1
    summary = " ".join(f"{k}x{v}" for k, v in sorted(counts.items()))
    return f"{len(result.matches)} 命中 | {result.elapsed_ms:.0f}ms | {summary}"


_RAW_IMAGE_SUFFIX = {".png", ".jpg", ".jpeg", ".bmp", ".webp"}


@dataclass(frozen=True)
class RawBatchFileResult:
    path: Path
    match_result: MatchResult
    frame_w: int
    frame_h: int


@dataclass(frozen=True)
class RawBatchSummary:
    """对目录内截图逐张做模板匹配后的汇总。"""

    files: list[RawBatchFileResult]
    total_wall_ms: float
    written_dir: Path | None


def batch_match_raw_directory(
    raw_dir: Path,
    templates: list[TemplateItem],
    *,
    write_vis_dir: Path | None = None,
    score_thres: float = 0.78,
    iou_thres: float = 0.35,
    topk_per_template: int = 5,
    rois: list[tuple[str, tuple[int, int, int, int]]] | None = None,
) -> RawBatchSummary:
    """遍历 ``raw_dir`` 下常见图片，对每张做 ``match_frame``；若给定 ``write_vis_dir`` 则写入叠框图。"""
    t0 = perf_counter()
    results: list[RawBatchFileResult] = []
    if not raw_dir.is_dir():
        return RawBatchSummary(files=[], total_wall_ms=0.0, written_dir=None)
    if write_vis_dir is not None:
        write_vis_dir.mkdir(parents=True, exist_ok=True)

    paths = sorted(
        p
        for p in raw_dir.iterdir()
        if p.is_file() and p.suffix.lower() in _RAW_IMAGE_SUFFIX
    )
    for p in paths:
        bgr = cv2.imread(str(p), cv2.IMREAD_COLOR)
        if bgr is None or bgr.size == 0:
            continue
        h, w = bgr.shape[:2]
        use_rois = rois if rois is not None else default_rois(w, h)
        mr = match_frame(
            bgr,
            templates,
            score_thres=score_thres,
            iou_thres=iou_thres,
            topk_per_template=topk_per_template,
            rois=use_rois,
        )
        results.append(RawBatchFileResult(path=p, match_result=mr, frame_w=w, frame_h=h))
        if write_vis_dir is not None:
            vis = draw_matches(bgr, mr.matches)
            out_p = write_vis_dir / f"{p.stem}_match{p.suffix.lower() if p.suffix else '.png'}"
            cv2.imwrite(str(out_p), vis)

    wall_ms = (perf_counter() - t0) * 1000.0
    return RawBatchSummary(
        files=results,
        total_wall_ms=wall_ms,
        written_dir=write_vis_dir,
    )


def format_batch_summary(summary: RawBatchSummary) -> str:
    if not summary.files:
        return "批量匹配：未找到可读的图片文件"
    n = len(summary.files)
    hits = sum(len(fr.match_result.matches) for fr in summary.files)
    t_infer = sum(fr.match_result.elapsed_ms for fr in summary.files)
    lines = [
        f"批量匹配完成：{n} 张图，共 {hits} 个命中，匹配累计约 {t_infer:.0f}ms，总耗时约 {summary.total_wall_ms:.0f}ms",
    ]
    if summary.written_dir is not None:
        lines.append(f"叠框图输出目录: {summary.written_dir}")
    for fr in summary.files[:50]:
        lines.append(
            f"  {fr.path.name} | {format_match_line(fr.match_result, fr.frame_w, fr.frame_h)}"
        )
    if n > 50:
        lines.append(f"  … 其余 {n - 50} 条略")
    return "\n".join(lines)
