"""
将 datasets/game/images/train 中部分图片（及对应 labels）划分到 val。
默认随机取约 20% 作为验证集。

用法:
  uv run python scripts\\split_train_val.py --ratio 0.2
"""
from __future__ import annotations

import argparse
import random
import shutil
from pathlib import Path


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ratio", type=float, default=0.2, help="验证集占比")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    root = Path(__file__).resolve().parents[1]
    img_train = root / "datasets" / "game" / "images" / "train"
    lab_train = root / "datasets" / "game" / "labels" / "train"
    img_val = root / "datasets" / "game" / "images" / "val"
    lab_val = root / "datasets" / "game" / "labels" / "val"
    for d in (img_val, lab_val):
        d.mkdir(parents=True, exist_ok=True)

    exts = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
    images = [
        p
        for p in img_train.iterdir()
        if p.suffix.lower() in exts and (lab_train / f"{p.stem}.txt").is_file()
    ]
    if not images:
        raise SystemExit(f"未找到成对的 图+标签: {img_train} 与 {lab_train}")

    random.seed(args.seed)
    random.shuffle(images)
    n_val = max(1, int(len(images) * args.ratio))
    val_set = set(images[:n_val])

    moved = 0
    for img in val_set:
        stem = img.stem
        lbl = lab_train / f"{stem}.txt"
        shutil.move(str(img), str(img_val / img.name))
        if lbl.is_file():
            shutil.move(str(lbl), str(lab_val / lbl.name))
        moved += 1
    print(f"已移动 {moved} 组到 val，train 剩余 {len(images) - moved} 组。")


if __name__ == "__main__":
    main()
