"""
将「任意顺序」的 YOLO classes.txt + labels/*.txt 重映射为 datasets/qp56/classes.txt 的类别编号。

Label Studio 导出的 classes.txt 常为字母序，与 qp56 的牌序不同；直接复制 labels 会导致 val 上类别全错。
本脚本按「类名字符串」对齐，只改每行第一个整数 class_id，坐标不变。
"""

from __future__ import annotations

import argparse
from pathlib import Path


def read_classes(path: Path) -> list[str]:
    return [ln.strip() for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]


def main() -> None:
    root = Path(__file__).resolve().parent.parent
    p = argparse.ArgumentParser(description="YOLO 标签 class_id 按类名重映射到 qp56 顺序")
    p.add_argument(
        "--src-dir",
        type=Path,
        required=True,
        help="含 classes.txt 与 labels/*.txt 的目录（如 Label Studio 导出文件夹）",
    )
    p.add_argument(
        "--dst-labels",
        type=Path,
        default=None,
        help="输出 labels 目录；默认 datasets/qp56/labels/val_remapped",
    )
    args = p.parse_args()

    src_dir = args.src_dir.resolve()
    src_cls_path = src_dir / "classes.txt"
    src_lbl_dir = src_dir / "labels"
    if not src_cls_path.is_file():
        raise SystemExit(f"找不到 {src_cls_path}")
    if not src_lbl_dir.is_dir():
        raise SystemExit(f"找不到 {src_lbl_dir}")

    qp_cls_path = root / "datasets" / "qp56" / "classes.txt"
    if not qp_cls_path.is_file():
        raise SystemExit(f"找不到 {qp_cls_path}")

    src_names = read_classes(src_cls_path)
    qp_names = read_classes(qp_cls_path)
    qp_id = {n: i for i, n in enumerate(qp_names)}

    dst_labels = args.dst_labels
    if dst_labels is None:
        dst_labels = root / "datasets" / "qp56" / "labels" / "val_remapped"
    dst_labels = dst_labels.resolve()
    dst_labels.mkdir(parents=True, exist_ok=True)

    for f in sorted(src_lbl_dir.glob("*.txt")):
        out_lines: list[str] = []
        for raw in f.read_text(encoding="utf-8").splitlines():
            line = raw.strip()
            if not line:
                continue
            parts = line.split()
            if len(parts) < 5:
                raise SystemExit(f"{f}: 非法行: {raw!r}")
            old_id = int(parts[0])
            if old_id < 0 or old_id >= len(src_names):
                raise SystemExit(f"{f}: class_id {old_id} 超出源 classes 范围 0..{len(src_names)-1}")
            name = src_names[old_id]
            if name not in qp_id:
                raise SystemExit(f"{f}: 类名 {name!r} 不在 qp56/classes.txt 中")
            new_id = qp_id[name]
            out_lines.append(f"{new_id} {' '.join(parts[1:])}")
        (dst_labels / f.name).write_text("\n".join(out_lines) + ("\n" if out_lines else ""), encoding="utf-8")

    print(f"源 classes 行数: {len(src_names)}")
    print(f"qp56 classes 行数: {len(qp_names)}")
    print(f"已写入: {dst_labels}")
    print("请将对应验证图片复制到 datasets/qp56/images/val/ ，主文件名与 labels 一致；")
    print("或把重映射后的 txt 覆盖到 labels/val/ 后运行 prepare 或手动对齐。")


if __name__ == "__main__":
    main()
