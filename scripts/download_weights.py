"""
预下载 Ultralytics 检测权重到项目 weights/ 目录（*.pt 在 .gitignore 中，需本地拉取）。

用法（在项目根）:
  uv run python scripts\\download_weights.py
  uv run python scripts\\download_weights.py --model yolo26s.pt
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path


def main() -> None:
    root = Path(__file__).resolve().parent.parent
    p = argparse.ArgumentParser(description="下载 YOLO 预训练权重到 weights/")
    p.add_argument(
        "--model",
        default="yolo26n.pt",
        help="Ultralytics 模型名或 URL（默认最小 yolo26n）",
    )
    args = p.parse_args()

    wdir = root / "weights"
    wdir.mkdir(parents=True, exist_ok=True)
    os.chdir(wdir)

    from ultralytics import YOLO

    YOLO(args.model)
    print(f"已就绪: {wdir / Path(args.model).name}")


if __name__ == "__main__":
    main()
