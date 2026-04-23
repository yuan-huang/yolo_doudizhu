"""
桌面/窗口区域实时推理（适合 PC 微信小游戏等全屏或固定区域）。
默认抓取主显示器；可用 --region 指定截图矩形（相对该显示器左上角）。

在项目根目录执行:
  uv run python scripts\\predict_screen.py --weights runs/detect/game_yolo26n/weights/best.pt
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import cv2
import mss
import numpy as np


def parse_region(s: str | None) -> dict[str, int] | None:
    if not s:
        return None
    parts = [int(x.strip()) for x in s.replace("x", ",").split(",")]
    if len(parts) != 4:
        raise ValueError("region 需 4 个整数: left,top,width,height")
    left, top, w, h = parts
    return {"left": left, "top": top, "width": w, "height": h}


def grab_bgr(monitor_index: int, region: dict[str, int] | None) -> np.ndarray:
    with mss.mss() as sct:
        mon = sct.monitors[monitor_index]
        if region is None:
            bbox = mon
        else:
            bbox = {
                "left": mon["left"] + region["left"],
                "top": mon["top"] + region["top"],
                "width": region["width"],
                "height": region["height"],
            }
        shot = np.array(sct.grab(bbox))[:, :, :3]
    return cv2.cvtColor(shot, cv2.COLOR_BGRA2BGR)


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    p = argparse.ArgumentParser(description="屏幕区域实时 YOLO 检测")
    p.add_argument(
        "--weights",
        type=Path,
        default=root / "runs" / "detect" / "game_yolo26n" / "weights" / "best.pt",
        help="训练得到的 best.pt 或 yolo26n.pt 做演示",
    )
    p.add_argument("--monitor", type=int, default=1, help="mss 显示器索引，1 为主屏")
    p.add_argument("--region", default="", help="截图区域 left,top,width,height（相对主屏左上）")
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--conf", type=float, default=0.25)
    p.add_argument("--show-fps", action="store_true", help="在画面上显示 FPS")
    args = p.parse_args()

    if not args.weights.is_file():
        raise SystemExit(
            f"找不到权重: {args.weights}\n"
            "请先训练生成 best.pt，或传入 --weights yolo26n.pt 做 COCO 演示。"
        )

    region = parse_region(args.region.strip() or None)

    from ultralytics import YOLO

    model = YOLO(str(args.weights))

    win = "YOLO screen (q 退出)"
    cv2.namedWindow(win, cv2.WINDOW_NORMAL)

    t0 = time.perf_counter()
    n = 0
    while True:
        loop_start = time.perf_counter()
        frame = grab_bgr(args.monitor, region)
        results = model.predict(
            source=frame,
            imgsz=args.imgsz,
            conf=args.conf,
            verbose=False,
        )
        vis = results[0].plot()
        n += 1
        if args.show_fps:
            dt = time.perf_counter() - t0
            fps = n / dt if dt > 0 else 0.0
            cv2.putText(
                vis,
                f"FPS ~ {fps:.1f}",
                (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                1.0,
                (0, 255, 0),
                2,
                cv2.LINE_AA,
            )
        cv2.imshow(win, vis)
        key = cv2.waitKey(1) & 0xFF
        if key in (ord("q"), ord("Q"), 27):
            break
        # 避免占满 CPU：无 GPU 时适当让出时间片
        spare = 0.001 - (time.perf_counter() - loop_start)
        if spare > 0:
            time.sleep(spare)

    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
