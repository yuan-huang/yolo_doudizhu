"""从 Label Studio 导出目录与 captures/raw_1280_640 构建 YOLO 数据集到 datasets/1280_640。"""

from __future__ import annotations

import argparse
import random
import shutil
from pathlib import Path


def parse_stem_from_label_filename(name: str) -> str | None:
    token = "%5Craw_1280_640%5C"
    if token not in name:
        return None
    stem = name.rsplit(token, 1)[-1]
    if stem.endswith(".txt"):
        stem = stem[:-4]
    return stem


def find_image(img_dir: Path, stem: str) -> Path | None:
    for ext in (".png", ".jpg", ".jpeg", ".webp", ".bmp"):
        cand = img_dir / f"{stem}{ext}"
        if cand.is_file():
            return cand
    return None


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument(
        "--project",
        type=Path,
        default=Path("datasets/game/project-3-at-2026-04-20-02-05-f35b3d90"),
        help="Label Studio 导出目录（含 labels/ 与 classes.txt）",
    )
    p.add_argument(
        "--images",
        type=Path,
        default=Path("captures/raw_1280_640"),
        help="与标注对应的原始截图目录",
    )
    p.add_argument("--out", type=Path, default=Path("datasets/1280_640"))
    p.add_argument("--val-ratio", type=float, default=0.2)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    root = Path(__file__).resolve().parent.parent
    src_labels = root / args.project / "labels"
    src_classes = root / args.project / "classes.txt"
    img_dir = root / args.images
    out = root / args.out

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
        stem = parse_stem_from_label_filename(lf.name)
        if stem is None:
            continue
        img = find_image(img_dir, stem)
        if img is None:
            missing.append(stem)
        else:
            pairs.append((img, lf))

    print(f"matched: {len(pairs)}, missing image: {len(missing)}")
    if missing:
        print("missing stems (sample):", missing[:10])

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
