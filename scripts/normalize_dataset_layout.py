"""
将 datasets/game 整理为与 data/game.yaml 一致的 YOLO 目录：
  - labels/*.txt（合法 cap_*） -> labels/train/
  - 删除 Label Studio 异常文件名（含 __ 与 %5C 等）
  - 从 captures/raw 按同名 stem 复制图片到 images/train/（若存在）

用法（项目根目录）:
  uv run python scripts\\normalize_dataset_layout.py
"""
from __future__ import annotations

import shutil
from pathlib import Path


IMG_EXT = (".png", ".jpg", ".jpeg", ".webp", ".bmp")


def _is_junk_label(name: str) -> bool:
    n = name.lower()
    if "__" in n and "captures" in n:
        return True
    if "%5c" in n or "%5C" in name:
        return True
    if "?" in name or "*" in name:
        return True
    return False


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    game = root / "datasets" / "game"
    labels_root = game / "labels"
    train_l = game / "labels" / "train"
    train_i = game / "images" / "train"
    val_l = game / "labels" / "val"
    val_i = game / "images" / "val"
    captures = root / "captures" / "raw"
    # 若曾导出「YOLO with Images」，图可能在 datasets/game/images 根目录
    img_fallback_dirs = [captures, game / "images"]

    for d in (train_l, train_i, val_l, val_i):
        d.mkdir(parents=True, exist_ok=True)

    removed = 0
    moved = 0
    copied = 0
    missing_img = 0

    if labels_root.is_dir():
        for p in list(labels_root.glob("*.txt")):
            if _is_junk_label(p.name):
                p.unlink(missing_ok=True)
                removed += 1
                continue
            dest = train_l / p.name
            if p.resolve() == dest.resolve():
                continue
            if dest.exists():
                p.unlink(missing_ok=True)
                removed += 1
                continue
            shutil.move(str(p), str(dest))
            moved += 1

    for lab in train_l.glob("*.txt"):
        stem = lab.stem
        if any((train_i / f"{stem}{e}").is_file() for e in IMG_EXT):
            continue
        src = None
        for folder in img_fallback_dirs:
            if not folder.is_dir():
                continue
            for e in IMG_EXT:
                c = folder / f"{stem}{e}"
                if c.is_file():
                    src = c
                    break
            if src is not None:
                break
        if src is None:
            missing_img += 1
            continue
        shutil.copy2(src, train_i / src.name)
        copied += 1

    print(f"删除异常标签: {removed}  移入 labels/train: {moved}")
    print(f"从 captures/raw 复制到 images/train: {copied}  张；缺图（仅有 txt）: {missing_img} 条")
    if missing_img:
        print("提示: 缺图多为图片不在 captures/raw 或扩展名不一致，请手动拷到 datasets/game/images/train/")


if __name__ == "__main__":
    main()
