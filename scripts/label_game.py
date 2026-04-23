"""
启动 labelImg，打开训练集图片目录并保存 YOLO 格式标签到 labels/train。
请先编辑 datasets/game/classes.txt 与 data/game.yaml 中的类别，保持一致顺序。

用法（项目根目录）:
  uv run python scripts\\label_game.py

缩放：Ctrl + 滚轮、或窗口底部缩放条。新版 PyQt5 对 int 更严格，labelImg 1.8.6
在缩放、画十字辅助线等处会崩；启动前会自动修补 site-packages 内
labelImg/labelImg.py 与 libs/canvas.py。

更稳的网页打标见：uv sync --extra labelstudio 后运行 scripts\\start_label_studio.py
"""
from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path


def _patch_labelimg_pyqt5_int() -> None:
    """修复 labelImg + PyQt5：setValue 传入 float 导致 TypeError，无法缩放。"""
    try:
        import labelImg as li_pkg
    except ImportError:
        return
    path = Path(li_pkg.__file__).resolve().parent / "labelImg.py"
    if not path.is_file():
        return
    text = path.read_text(encoding="utf-8")
    if "setValue(int(round(value)))" in text:
        return
    old = text
    pairs = [
        (
            "        self.zoom_widget.setValue(value)\n",
            "        self.zoom_widget.setValue(int(round(value)))\n",
        ),
        (
            "        bar.setValue(bar.value() + bar.singleStep() * units)\n",
            "        bar.setValue(int(round(bar.value() + bar.singleStep() * units)))\n",
        ),
        (
            "        h_bar.setValue(new_h_bar_value)\n",
            "        h_bar.setValue(int(round(new_h_bar_value)))\n",
        ),
        (
            "        v_bar.setValue(new_v_bar_value)\n",
            "        v_bar.setValue(int(round(new_v_bar_value)))\n",
        ),
    ]
    for a, b in pairs:
        if a in text:
            text = text.replace(a, b, 1)
    if text != old:
        path.write_text(text, encoding="utf-8")


def _patch_libs_canvas_pyqt5_draw() -> None:
    """修复 libs/canvas.py：QPointF 坐标为 float，PyQt5 drawLine/drawRect 需 int。"""
    try:
        import libs.canvas as lc
    except ImportError:
        return
    path = Path(lc.__file__).resolve()
    if not path.is_file():
        return
    text = path.read_text(encoding="utf-8")
    if "int(self.prev_point.x())" in text:
        return
    old = text
    pairs = [
        (
            "            p.drawRect(left_top.x(), left_top.y(), rect_width, rect_height)\n",
            "            p.drawRect(int(round(left_top.x())), int(round(left_top.y())), "
            "int(round(rect_width)), int(round(rect_height)))\n",
        ),
        (
            "            p.drawLine(self.prev_point.x(), 0, self.prev_point.x(), self.pixmap.height())\n",
            "            p.drawLine(int(self.prev_point.x()), 0, int(self.prev_point.x()), int(self.pixmap.height()))\n",
        ),
        (
            "            p.drawLine(0, self.prev_point.y(), self.pixmap.width(), self.prev_point.y())\n",
            "            p.drawLine(0, int(self.prev_point.y()), int(self.pixmap.width()), int(self.prev_point.y()))\n",
        ),
    ]
    for a, b in pairs:
        if a in text:
            text = text.replace(a, b, 1)
    if text != old:
        path.write_text(text, encoding="utf-8")


def _patch_labelimg_for_pyqt5() -> None:
    _patch_labelimg_pyqt5_int()
    _patch_libs_canvas_pyqt5_draw()


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    img_dir = root / "datasets" / "game" / "images" / "train"
    cls_file = root / "datasets" / "game" / "classes.txt"
    save_dir = root / "datasets" / "game" / "labels" / "train"
    img_dir.mkdir(parents=True, exist_ok=True)
    save_dir.mkdir(parents=True, exist_ok=True)
    cls_file.parent.mkdir(parents=True, exist_ok=True)
    if not cls_file.is_file():
        cls_file.write_text("card\nbutton\nchip\n", encoding="utf-8")

    label_img = shutil.which("labelImg")
    if not label_img and sys.platform == "win32":
        cand = Path(sys.executable).parent / "labelImg.exe"
        if cand.is_file():
            label_img = str(cand)
    if not label_img:
        raise SystemExit("未找到 labelImg，请先 uv sync")

    _patch_labelimg_for_pyqt5()

    # labelImg: image_dir [class_file] [save_dir]
    subprocess.run([label_img, str(img_dir), str(cls_file), str(save_dir)], check=False)


if __name__ == "__main__":
    main()
