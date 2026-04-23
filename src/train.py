"""
使用最小检测模型 yolo26n 在本地训练。

用法（在项目根目录执行）:
  uv run python scripts\\download_weights.py
  uv run python src\\train.py --epochs 100 --batch 16 --device 0
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path


def main() -> None:
    root = Path(__file__).resolve().parent.parent
    os.chdir(root)
    default_data = root / "data" / "game.yaml"
    default_model = root / "weights" / "yolo26n.pt"

    p = argparse.ArgumentParser(description="YOLO26n 本地训练（最小模型）")
    p.add_argument("--data", type=Path, default=default_data, help="数据集 yaml")
    p.add_argument(
        "--model",
        default=str(default_model),
        help="预训练权重路径或 Ultralytics 模型名（默认 weights/yolo26n.pt，需先 download_weights）",
    )
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--batch", type=int, default=16, help="显存不足时改小，如 8 或 4")
    p.add_argument(
        "--device", default="", help="留空自动；0 为第一块 GPU；cpu 强制 CPU"
    )
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--project", default="runs/detect", help="Ultralytics 输出目录前缀")
    p.add_argument("--name", default="game_yolo26n", help="本次实验名")
    p.add_argument(
        "--aug-strong",
        action="store_true",
        help="更强检测数据增强（mixup/cutmix/略旋转等，适合小样本续训）",
    )
    args = p.parse_args()

    if not args.data.is_file():
        raise SystemExit(f"找不到数据配置: {args.data}")

    if args.model == str(default_model) and not default_model.is_file():
        raise SystemExit(
            "未找到默认权重，请先下载:\n"
            "  uv run python scripts\\download_weights.py"
        )

    from ultralytics import YOLO

    model = YOLO(args.model)
    train_kw = dict(
        data=str(args.data),
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        workers=args.workers,
        project=str(root / args.project),
        name=args.name,
        exist_ok=True,
    )
    if args.device:
        train_kw["device"] = args.device

    if args.aug_strong:
        train_kw.update(
            {
                "mixup": 0.1,
                "cutmix": 0.05,
                "degrees": 3.0,
                "hsv_h": 0.02,
                "scale": 0.55,
            }
        )

    model.train(**train_kw)


if __name__ == "__main__":
    main()
