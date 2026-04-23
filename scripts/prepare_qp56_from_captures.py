"""
从 captures/qp/images 生成 YOLO 检测数据集 datasets/qp56。

训练集：56 张单牌模板，每张全图框 (0.5 0.5 1 1)，类别与 datasets/test/classes.txt
一致（54）+ Landlord + timer。

验证集（按优先级，命中即停）：
  1) --val-ls-export DIR：Label Studio YOLO 导出目录，需含 classes.txt、labels/*.txt、images/*；
     标签内 class_id 按导出 classes.txt 解释，会按类名重映射为 qp56 顺序（与 datasets/qp56/classes.txt 一致）。
  2) 目录 captures/qp/val/ 下任意 *.png/*.jpg，若存在同名 .txt 则作为验证对（可多张）；
  3) 命令行 --val-image / --val-label（单张）；
  4) 若皆无且未指定 --no-synth-val，则自动生成合成拼图 merged.png + merged.txt 作为占位。
"""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path

from PIL import Image


def load_base54_order(root: Path) -> list[str]:
    p = root / "datasets" / "test" / "classes.txt"
    lines = [ln.strip() for ln in p.read_text(encoding="utf-8").splitlines() if ln.strip()]
    if len(lines) != 54:
        raise SystemExit(f"期望 datasets/test/classes.txt 为 54 行，实际 {len(lines)} 行: {p}")
    return lines


def write_classes_txt(path: Path, names: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(names) + "\n", encoding="utf-8")


def write_data_yaml(path: Path, names: list[str], dataset_rel: str) -> None:
    lines = [
        "# 由 scripts/prepare_qp56_from_captures.py 生成或更新",
        f"path: {dataset_rel}",
        "train: images/train",
        "val: images/val",
        "",
        f"nc: {len(names)}",
        "names:",
    ]
    for i, n in enumerate(names):
        lines.append(f"  {i}: {n}")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def empty_split(out_root: Path, split: str) -> None:
    for sub in ("images", "labels"):
        d = out_root / sub / split
        d.mkdir(parents=True, exist_ok=True)
        for f in d.iterdir():
            if f.is_file():
                f.unlink()


def read_class_names(path: Path) -> list[str]:
    return [ln.strip() for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]


def remap_yolo_label_text(src_names: list[str], dst_names: list[str], txt_path: Path) -> str:
    dst_id = {n: i for i, n in enumerate(dst_names)}
    out_lines: list[str] = []
    for raw in txt_path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line:
            continue
        parts = line.split()
        if len(parts) < 5:
            raise SystemExit(f"{txt_path}: 非法行: {raw!r}")
        old_id = int(parts[0])
        if old_id < 0 or old_id >= len(src_names):
            raise SystemExit(f"{txt_path}: class_id {old_id} 超出源 classes 范围 0..{len(src_names) - 1}")
        name = src_names[old_id]
        if name not in dst_id:
            raise SystemExit(f"{txt_path}: 类名 {name!r} 不在 qp56 类别表中")
        new_id = dst_id[name]
        out_lines.append(f"{new_id} {' '.join(parts[1:])}")
    return "\n".join(out_lines) + ("\n" if out_lines else "")


def apply_val_ls_export(export_dir: Path, dst_names: list[str], img_va: Path, lbl_va: Path) -> int:
    """将 Label Studio 导出整包写入 val；返回写入的样本数。"""
    src_cls = export_dir / "classes.txt"
    src_lbl = export_dir / "labels"
    src_img = export_dir / "images"
    if not src_cls.is_file():
        raise SystemExit(f"--val-ls-export 下缺少 classes.txt: {src_cls}")
    if not src_lbl.is_dir():
        raise SystemExit(f"--val-ls-export 下缺少 labels/: {src_lbl}")
    if not src_img.is_dir():
        raise SystemExit(f"--val-ls-export 下缺少 images/: {src_img}")

    src_names = read_class_names(src_cls)
    n_out = 0
    for txt in sorted(src_lbl.glob("*.txt")):
        stem = txt.stem
        img_src: Path | None = None
        for ext in (".png", ".jpg", ".jpeg", ".webp", ".bmp"):
            cand = src_img / f"{stem}{ext}"
            if cand.is_file():
                img_src = cand
                break
        if img_src is None:
            raise SystemExit(f"找不到与 {txt.name} 同主名的图片于 {src_img}")
        body = remap_yolo_label_text(src_names, dst_names, txt)
        shutil.copy2(img_src, img_va / img_src.name)
        (lbl_va / f"{stem}.txt").write_text(body, encoding="utf-8")
        n_out += 1
    if n_out == 0:
        raise SystemExit(f"{src_lbl} 下没有 .txt 标签")
    return n_out


def find_val_pair_in_captures(root: Path) -> tuple[Path, Path] | None:
    val_dir = root / "captures" / "qp" / "val"
    if not val_dir.is_dir():
        return None
    for pat in ("*.png", "*.jpg", "*.jpeg", "*.webp"):
        for img in sorted(val_dir.glob(pat)):
            lbl = img.with_suffix(".txt")
            if lbl.is_file():
                return img, lbl
    return None


def write_synth_merged_val(
    out_root: Path,
    src_dir: Path,
    names: list[str],
    cols: int = 8,
    stem: str = "merged",
) -> None:
    """按 class id 0..55 行优先网格拼一张图，每格拉伸铺满，标签为格子的归一化框。"""
    rows = (len(names) + cols - 1) // cols
    cell_w, cell_h = 120, 120
    w, h = cols * cell_w, rows * cell_h
    canvas = Image.new("RGB", (w, h), (240, 240, 240))
    lines: list[str] = []

    for cid, stem_name in enumerate(names):
        fp = src_dir / f"{stem_name}.png"
        if not fp.is_file():
            raise SystemExit(f"合成 val 缺少模板: {fp}")
        im = Image.open(fp).convert("RGB")
        im = im.resize((cell_w, cell_h), Image.Resampling.LANCZOS)
        col = cid % cols
        row = cid // cols
        x0, y0 = col * cell_w, row * cell_h
        canvas.paste(im, (x0, y0))
        cx = (x0 + cell_w / 2) / w
        cy = (y0 + cell_h / 2) / h
        bw = cell_w / w
        bh = cell_h / h
        lines.append(f"{cid} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}")

    img_out = out_root / "images" / "val" / f"{stem}.png"
    lbl_out = out_root / "labels" / "val" / f"{stem}.txt"
    canvas.save(img_out, format="PNG")
    lbl_out.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    root = Path(__file__).resolve().parent.parent
    p = argparse.ArgumentParser(description="准备 qp56：train=56 单牌，val=Label Studio 导出或单图等")
    p.add_argument(
        "--val-ls-export",
        type=Path,
        default=None,
        help="Label Studio YOLO 导出目录（classes.txt + labels/ + images/），验证集可多张",
    )
    p.add_argument("--val-image", type=Path, default=None, help="验证用单张图路径")
    p.add_argument("--val-label", type=Path, default=None, help="验证用单张 YOLO 标签 .txt")
    p.add_argument(
        "--no-synth-val",
        action="store_true",
        help="未提供验证图+标签时不生成合成 val，直接退出",
    )
    args = p.parse_args()

    src_dir = root / "captures" / "qp" / "images"
    if not src_dir.is_dir():
        raise SystemExit(f"找不到素材目录: {src_dir}")

    names = load_base54_order(root) + ["Landlord", "timer"]
    stem_to_id = {n: i for i, n in enumerate(names)}

    out_root = root / "datasets" / "qp56"
    out_root.mkdir(parents=True, exist_ok=True)

    pngs = sorted(src_dir.glob("*.png"))
    if not pngs:
        raise SystemExit(f"{src_dir} 下没有 png")

    missing_map: list[str] = []
    for f in pngs:
        stem = f.stem
        if stem not in stem_to_id:
            missing_map.append(stem)

    if missing_map:
        raise SystemExit(f"以下文件名无法映射到 56 类（请改文件名或改脚本中的 names）: {missing_map}")

    empty_split(out_root, "train")
    empty_split(out_root, "val")

    img_tr = out_root / "images" / "train"
    lbl_tr = out_root / "labels" / "train"
    for f in pngs:
        stem = f.stem
        cid = stem_to_id[stem]
        shutil.copy2(f, img_tr / f.name)
        (lbl_tr / f"{stem}.txt").write_text(f"{cid} 0.5 0.5 1 1\n", encoding="utf-8")

    val_pair: tuple[Path, Path] | None = None
    if args.val_image or args.val_label:
        if not args.val_image or not args.val_label:
            raise SystemExit("--val-image 与 --val-label 必须同时指定")
        if not args.val_image.is_file():
            raise SystemExit(f"找不到验证图: {args.val_image}")
        if not args.val_label.is_file():
            raise SystemExit(f"找不到验证标签: {args.val_label}")
        val_pair = (args.val_image.resolve(), args.val_label.resolve())
    elif not args.val_ls_export:
        val_pair = find_val_pair_in_captures(root)

    img_va = out_root / "images" / "val"
    lbl_va = out_root / "labels" / "val"

    if args.val_ls_export:
        exp = args.val_ls_export.resolve()
        if not exp.is_dir():
            raise SystemExit(f"--val-ls-export 不是目录: {exp}")
        n_val = apply_val_ls_export(exp, names, img_va, lbl_va)
        print(f"验证集: Label Studio 导出 {exp}，已写入 {n_val} 张（标签已按类名映射到 qp56）")
    elif val_pair:
        v_img, v_lbl = val_pair
        dst_stem = v_img.stem
        ext = v_img.suffix.lower()
        if ext not in {".png", ".jpg", ".jpeg", ".webp", ".bmp"}:
            raise SystemExit(f"不支持的验证图扩展名: {ext}")
        shutil.copy2(v_img, img_va / f"{dst_stem}{ext}")
        shutil.copy2(v_lbl, lbl_va / f"{dst_stem}.txt")
        print(f"验证集: 已复制 {v_img.name} + {v_lbl.name} -> images/val & labels/val")
    elif args.no_synth_val:
        raise SystemExit(
            "未找到验证合并图与标签。请在 captures/qp/val/ 放置成对 foo.png + foo.txt，"
            "或使用 --val-image / --val-label；去掉 --no-synth-val 可自动生成合成 val。"
        )
    else:
        write_synth_merged_val(out_root, src_dir, names)
        print(
            "未在 captures/qp/val/ 找到验证图+txt，也未传 --val-image/--val-label；"
            "已生成合成占位 merged.png（可替换为真实合并图与 labels/val/merged.txt 后重跑本脚本）。"
        )

    write_classes_txt(out_root / "classes.txt", names)
    write_data_yaml(root / "data" / "qp56.yaml", names, "datasets/qp56")

    print(f"类别数: {len(names)}")
    print(f"训练集: {len(pngs)} 张 -> {out_root / 'images' / 'train'}")
    print(f"已写入: {out_root}")
    print(f"已写入: {root / 'data' / 'qp56.yaml'}")
    print("训练示例:")
    print(r"  uv run python src\train.py --data data\qp56.yaml --model weights\yolo26n.pt --epochs 100 --batch 16")


if __name__ == "__main__":
    main()
