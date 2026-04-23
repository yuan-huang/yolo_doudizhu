import argparse
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont


def load_classes(classes_path: Path) -> list[str]:
    if not classes_path.exists():
        return []
    return [
        line.strip()
        for line in classes_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def yolo_to_xyxy(xc: float, yc: float, w: float, h: float, img_w: int, img_h: int) -> tuple[int, int, int, int]:
    x1 = int((xc - w / 2) * img_w)
    y1 = int((yc - h / 2) * img_h)
    x2 = int((xc + w / 2) * img_w)
    y2 = int((yc + h / 2) * img_h)
    return x1, y1, x2, y2


def clamp_box(x1: int, y1: int, x2: int, y2: int, img_w: int, img_h: int) -> tuple[int, int, int, int]:
    x1 = max(0, min(x1, img_w - 1))
    y1 = max(0, min(y1, img_h - 1))
    x2 = max(0, min(x2, img_w - 1))
    y2 = max(0, min(y2, img_h - 1))
    return x1, y1, x2, y2


def draw_labels(image_file: Path, label_file: Path, classes_file: Path, output_file: Path) -> None:
    if not image_file.exists():
        raise FileNotFoundError(f"无法读取图片: {image_file}")

    image = Image.open(image_file).convert("RGB")
    draw = ImageDraw.Draw(image)
    img_w, img_h = image.size
    classes = load_classes(classes_file)

    if not label_file.exists():
        raise FileNotFoundError(f"找不到标注文件: {label_file}")

    font = ImageFont.load_default()
    lines = label_file.read_text(encoding="utf-8").splitlines()
    for i, raw_line in enumerate(lines, start=1):
        line = raw_line.strip()
        if not line:
            continue

        parts = line.split()
        if len(parts) != 5:
            print(f"[警告] 第 {i} 行格式不正确，已跳过: {line}")
            continue

        cls_id, xc, yc, bw, bh = parts
        cls_id_i = int(cls_id)
        xc_f, yc_f, bw_f, bh_f = map(float, (xc, yc, bw, bh))

        x1, y1, x2, y2 = yolo_to_xyxy(xc_f, yc_f, bw_f, bh_f, img_w, img_h)
        x1, y1, x2, y2 = clamp_box(x1, y1, x2, y2, img_w, img_h)

        cls_name = str(cls_id_i)
        if 0 <= cls_id_i < len(classes):
            cls_name = classes[cls_id_i]

        color = (0, 255, 0)
        draw.rectangle([(x1, y1), (x2, y2)], outline=color, width=2)

        label_text = f"{cls_id_i}:{cls_name}"
        tx1, ty1, tx2, ty2 = draw.textbbox((x1, y1), label_text, font=font)
        bg_x1 = x1
        bg_y1 = max(0, y1 - (ty2 - ty1) - 6)
        bg_x2 = bg_x1 + (tx2 - tx1) + 6
        bg_y2 = bg_y1 + (ty2 - ty1) + 6
        draw.rectangle([(bg_x1, bg_y1), (bg_x2, bg_y2)], fill=color)
        draw.text((bg_x1 + 3, bg_y1 + 3), label_text, fill=(0, 0, 0), font=font)

    output_file.parent.mkdir(parents=True, exist_ok=True)
    image.save(output_file)
    print(f"已保存可视化结果: {output_file}")


if __name__ == "__main__":
    base_dir = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description="将 YOLO 标注框绘制到图片上")
    parser.add_argument("--image", type=Path, default=base_dir / "image.png", help="图片路径")
    parser.add_argument("--label", type=Path, default=base_dir / "image.txt", help="YOLO 标注 txt 路径")
    parser.add_argument("--classes", type=Path, default=base_dir / "classes.txt", help="类别文件路径")
    parser.add_argument(
        "--output",
        type=Path,
        default=base_dir / "output" / "image_annotated.png",
        help="输出图片路径",
    )
    args = parser.parse_args()

    draw_labels(args.image, args.label, args.classes, args.output)
