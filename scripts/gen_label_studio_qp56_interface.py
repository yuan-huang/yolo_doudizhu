"""从 datasets/qp56/classes.txt 生成 Label Studio 标注界面 XML。"""
from __future__ import annotations

from pathlib import Path


def main() -> None:
    root = Path(__file__).resolve().parent.parent
    classes_path = root / "datasets" / "qp56" / "classes.txt"
    out_path = root / "datasets" / "qp56" / "label_studio_interface.xml"

    lines = [
        ln.strip()
        for ln in classes_path.read_text(encoding="utf-8").splitlines()
        if ln.strip()
    ]
    palette = [
        "#e6194b",
        "#3cb44b",
        "#ffe119",
        "#4363d8",
        "#f58231",
        "#911eb4",
        "#46f0f0",
        "#f032e6",
        "#bcf60c",
        "#fabebe",
        "#008080",
        "#e6beff",
        "#9a6324",
        "#fffac8",
        "#800000",
        "#aaffc3",
        "#808000",
        "#ffd8b1",
        "#000075",
        "#808080",
    ]

    def esc_xml(s: str) -> str:
        return (
            s.replace("&", "&amp;")
            .replace('"', "&quot;")
            .replace("<", "&lt;")
            .replace(">", "&gt;")
        )

    label_rows = []
    for i, name in enumerate(lines):
        bg = palette[i % len(palette)]
        label_rows.append(f'    <Label value="{esc_xml(name)}" background="{bg}"/>')

    body = "\n".join(
        [
            "<View>",
            '  <Image name="image" value="$image"/>',
            '  <RectangleLabels name="label" toName="image">',
            *label_rows,
            "  </RectangleLabels>",
            "</View>",
            "",
        ]
    )
    out_path.write_text(body, encoding="utf-8")
    print(f"已写入: {out_path} ({len(lines)} 个 Label)")


if __name__ == "__main__":
    main()
