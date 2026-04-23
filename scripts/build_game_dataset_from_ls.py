"""从 Label Studio YOLO 导出构建 ``datasets/game``（与 ``data/game.yaml`` 配套）。

与 ``build_1280_640_dataset.py`` 不同：本脚本按 **标注文件名 stem** 直接找图
（``labels/raw_xxx.txt`` → ``--images/raw_xxx.png``），适用于
``captures/raw_2026_04_22`` 等目录。

用法（项目根）:
  uv run python scripts\\\\build_game_dataset_from_ls.py ^
    --project datasets\\\\game\\\\project-5-at-2026-04-22-02-59-bd0b7cb6 ^
    --images captures\\\\raw_2026_04_22
"""

from __future__ import annotations

import argparse
import random
import shutil
from pathlib import Path


def find_image(img_dir: Path, stem: str) -> Path | None:
    for ext in (".png", ".jpg", ".jpeg", ".webp", ".bmp"):
        cand = img_dir / f"{stem}{ext}"
        if cand.is_file():
            return cand
    return None


def main() -> None:
    p = argparse.ArgumentParser(description="Label Studio 导出 → datasets/game")
    p.add_argument(
        "--project",
        type=Path,
        required=True,
        help="导出根目录（含 labels/*.txt、classes.txt）",
    )
    p.add_argument(
        "--images",
        type=Path,
        default=Path("captures/raw_2026_04_22"),
        help="原始截图目录，文件名 stem 与 labels 一致",
    )
    p.add_argument("--out", type=Path, default=Path("datasets/game"))
    p.add_argument("--val-ratio", type=float, default=0.2)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    root = Path(__file__).resolve().parents[1]
    proj = (root / args.project).resolve()
    src_labels = proj / "labels"
    src_classes = proj / "classes.txt"
    img_dir = (root / args.images).resolve()
    out = (root / args.out).resolve()

    if not src_labels.is_dir():
        raise SystemExit(f"找不到标注目录: {src_labels}")
    if not src_classes.is_file():
        raise SystemExit(f"找不到 classes.txt: {src_classes}")
    if not img_dir.is_dir():
        raise SystemExit(f"找不到图片目录: {img_dir}")

    for sub in ("images/train", "images/val", "labels/train", "labels/val"):
        d = out / sub
        d.mkdir(parents=True, exist_ok=True)
        for f in d.iterdir():
            f.unlink()

    pairs: list[tuple[Path, Path]] = []
    missing: list[str] = []
    for lf in sorted(src_labels.glob("*.txt")):
        stem = lf.stem
        img = find_image(img_dir, stem)
        if img is None:
            missing.append(stem)
        else:
            pairs.append((img, lf))

    print(f"matched: {len(pairs)}, missing image: {len(missing)}")
    if missing:
        print("missing stems (sample):", missing[:15])
    if not pairs:
        raise SystemExit("没有可用的 图+标注 对，请检查 --images 与导出 stem")

    rng = random.Random(args.seed)
    rng.shuffle(pairs)
    n_val = max(1, round(len(pairs) * args.val_ratio)) if len(pairs) > 1 else 1
    if len(pairs) <= 3:
        n_val = 1
    val_pairs = pairs[:n_val]
    train_pairs = pairs[n_val:]

    def copy_split(split: str, plist: list[tuple[Path, Path]]) -> None:
        idir = out / "images" / split
        ldir = out / "labels" / split
        for img, lf in plist:
            shutil.copy2(img, idir / img.name)
            shutil.copy2(lf, ldir / f"{img.stem}.txt")

    copy_split("val", val_pairs)
    copy_split("train", train_pairs)
    shutil.copy2(src_classes, out / "classes.txt")
    print(f"train: {len(train_pairs)}, val: {len(val_pairs)} -> {out}")


if __name__ == "__main__":
    main()
