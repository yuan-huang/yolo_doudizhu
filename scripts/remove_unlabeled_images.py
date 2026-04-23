"""
删除「没有对应 YOLO 标签 .txt」的图片，避免训练目录混杂未标注数据。

检查范围：
  - datasets/game/images/train  ↔  datasets/game/labels/train
  - datasets/game/images/val      ↔  datasets/game/labels/val
  - captures/raw                  ↔  datasets/game/labels/train（与 val）

误放在 labels/train 下的图片（.png/.jpg…）：若有同名 .txt 则移到 images/train；否则删除。

用法:
  uv run python scripts\\remove_unlabeled_images.py
"""
from __future__ import annotations

import shutil
from pathlib import Path

IMG_EXT = {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".gif"}


def _remove_unlabeled_pair(img_dir: Path, lbl_dir: Path) -> int:
    if not img_dir.is_dir():
        return 0
    lbl_dir.mkdir(parents=True, exist_ok=True)
    removed = 0
    for p in list(img_dir.iterdir()):
        if not p.is_file() or p.suffix.lower() not in IMG_EXT:
            continue
        stem = p.stem
        if not (lbl_dir / f"{stem}.txt").is_file():
            p.unlink(missing_ok=True)
            removed += 1
    return removed


def _fix_misplaced_images_in_labels_train(lbl_train: Path, img_train: Path) -> tuple[int, int]:
    """labels/train 里不应有图片；有则移到 images/train 或删。"""
    if not lbl_train.is_dir():
        return 0, 0
    img_train.mkdir(parents=True, exist_ok=True)
    moved = 0
    deleted = 0
    for p in list(lbl_train.iterdir()):
        if not p.is_file() or p.suffix.lower() not in IMG_EXT:
            continue
        stem = p.stem
        dest = img_train / p.name
        has_lbl = (lbl_train / f"{stem}.txt").is_file()
        if not has_lbl:
            p.unlink(missing_ok=True)
            deleted += 1
            continue
        if dest.is_file():
            p.unlink(missing_ok=True)
            deleted += 1
            continue
        shutil.move(str(p), str(dest))
        moved += 1
    return moved, deleted


def _remove_unlabeled_in_captures(captures: Path, lbl_train: Path, lbl_val: Path) -> int:
    if not captures.is_dir():
        return 0
    removed = 0
    for p in list(captures.iterdir()):
        if not p.is_file() or p.suffix.lower() not in IMG_EXT:
            continue
        stem = p.stem
        if (lbl_train / f"{stem}.txt").is_file() or (lbl_val / f"{stem}.txt").is_file():
            continue
        p.unlink(missing_ok=True)
        removed += 1
    return removed


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    game = root / "datasets" / "game"
    img_tr = game / "images" / "train"
    lbl_tr = game / "labels" / "train"
    img_va = game / "images" / "val"
    lbl_va = game / "labels" / "val"
    captures = root / "captures" / "raw"

    m1 = _fix_misplaced_images_in_labels_train(lbl_tr, img_tr)
    n_tr = _remove_unlabeled_pair(img_tr, lbl_tr)
    n_va = _remove_unlabeled_pair(img_va, lbl_va)
    n_cap = _remove_unlabeled_in_captures(captures, lbl_tr, lbl_va)

    print(
        f"labels/train 误放图片: 移入 images/train {m1[0]} 个，删除 {m1[1]} 个\n"
        f"删除无标签图: images/train {n_tr} 张, images/val {n_va} 张, captures/raw {n_cap} 张"
    )


if __name__ == "__main__":
    main()
