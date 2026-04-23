"""用 YOLO 权重对目录内图片预打标，导出 Label Studio 可导入的 JSON（含 predictions）。

在项目根目录执行示例:
  uv run python scripts\\\\yolo_prelabel_label_studio.py ^
    --images captures/raw_2026_04_22 ^
    --weights runs/detect/game_1280_640_yolo26m/weights/best.pt ^
    --out captures/prelabel_raw_2026_04_22/tasks.json

导入 Label Studio:
  1) 用 scripts/start_label_studio.py 启动（已启用本地文件，DOCUMENT_ROOT=项目根）
  2) 新建项目，标注界面粘贴 tools/label_studio_detect.xml
  3) 项目页 Import → 选择生成的 tasks.json

图片字段使用 ``/data/local-files/?d=相对项目根的路径``（POSIX 斜杠），与现有配置一致。
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import uuid
from pathlib import Path
from urllib.parse import quote

import cv2


def _ensure_src_on_path() -> Path:
    root = Path(__file__).resolve().parents[1]
    src = root / "src"
    if str(src) not in sys.path:
        sys.path.insert(0, str(src))
    return root


def _local_files_image_url(root: Path, image_path: Path) -> str:
    rel = image_path.resolve().relative_to(root.resolve()).as_posix()
    return "/data/local-files/?d=" + quote(rel, safe="/")


def _box_to_ls_result(
    *,
    w: int,
    h: int,
    x1: float,
    y1: float,
    x2: float,
    y2: float,
    label: str,
    score: float,
) -> dict:
    fw = max(w, 1)
    fh = max(h, 1)
    return {
        "id": uuid.uuid4().hex[:12],
        "from_name": "label",
        "to_name": "image",
        "type": "rectanglelabels",
        "origin": "prediction",
        "score": score,
        "original_width": w,
        "original_height": h,
        "image_rotation": 0,
        "value": {
            "x": 100.0 * x1 / fw,
            "y": 100.0 * y1 / fh,
            "width": 100.0 * (x2 - x1) / fw,
            "height": 100.0 * (y2 - y1) / fh,
            "rotation": 0,
            "rectanglelabels": [label],
        },
    }


def main() -> None:
    root = _ensure_src_on_path()
    import window_yolo_infer as yinfer

    ap = argparse.ArgumentParser(description="YOLO 预打标 → Label Studio tasks.json")
    ap.add_argument("--images", type=Path, required=True, help="图片目录")
    ap.add_argument(
        "--weights",
        type=Path,
        default=root / "runs/detect/game_1280_640_yolo26m/weights/best.pt",
        help="YOLO 权重 .pt",
    )
    ap.add_argument(
        "--out",
        type=Path,
        default=None,
        help="输出 JSON 路径；默认 captures/prelabel_<图片目录名>/tasks.json",
    )
    ap.add_argument("--imgsz", type=int, default=1280, help="推理 imgsz（与训练一致为佳）")
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--iou", type=float, default=0.45)
    ap.add_argument("--device", type=str, default="", help="留空则交给 Ultralytics；可填 0 / cpu / cuda")
    ap.add_argument("--no-warmup", action="store_true", help="跳过 GPU 预热")
    args = ap.parse_args()

    img_dir = args.images.resolve()
    if not img_dir.is_dir():
        raise SystemExit(f"不是目录: {img_dir}")

    wp = args.weights.resolve()
    if not wp.is_file():
        raise SystemExit(f"找不到权重: {wp}")

    exts = {".png", ".jpg", ".jpeg", ".webp", ".bmp"}
    files = sorted(p for p in img_dir.iterdir() if p.is_file() and p.suffix.lower() in exts)
    if not files:
        raise SystemExit(f"目录下没有支持的图片: {img_dir}")

    out = args.out
    if out is None:
        out = root / "captures" / f"prelabel_{img_dir.name}" / "tasks.json"
    out = out.resolve()
    out.parent.mkdir(parents=True, exist_ok=True)

    dev = yinfer.normalize_yolo_device(args.device) if args.device.strip() else ""
    model = yinfer.load_yolo_to_device(wp, device=dev if args.device.strip() else "0")
    if not args.no_warmup:
        warm = yinfer.warmup_gpu(model, imgsz=min(args.imgsz, 640), device=dev)
        print(f"预热完成 ~{warm.dt_ms:.0f}ms")

    tasks: list[dict] = []
    t0 = time.perf_counter()
    for i, fp in enumerate(files, 1):
        bgr = cv2.imread(str(fp))
        if bgr is None:
            print(f"[跳过] 无法读取: {fp.name}")
            continue
        h, w = bgr.shape[:2]
        kw: dict = dict(
            source=bgr,
            imgsz=args.imgsz,
            conf=args.conf,
            iou=args.iou,
            verbose=False,
        )
        if args.device.strip():
            kw["device"] = dev
        results = model.predict(**kw)
        r = results[0]
        boxes = yinfer.detection_boxes_from_result(model, r)
        image_url = _local_files_image_url(root, fp)
        task: dict = {"data": {"image": image_url}}
        if boxes:
            result = [
                _box_to_ls_result(
                    w=w,
                    h=h,
                    x1=b.x1,
                    y1=b.y1,
                    x2=b.x2,
                    y2=b.y2,
                    label=b.name,
                    score=b.conf,
                )
                for b in boxes
            ]
            mean_score = sum(b.conf for b in boxes) / len(boxes)
            task["predictions"] = [
                {
                    "model_version": str(wp.name),
                    "score": mean_score,
                    "result": result,
                }
            ]
        tasks.append(task)
        if i % 10 == 0 or i == len(files):
            elapsed = time.perf_counter() - t0
            print(f"进度 {i}/{len(files)}  已写入准备中… {elapsed:.1f}s")

    out.write_text(json.dumps(tasks, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"完成: {len(tasks)} 条任务 -> {out}")
    print("Label Studio: Import 选择该 JSON；界面 XML 使用 tools/label_studio_detect.xml")


if __name__ == "__main__":
    main()
