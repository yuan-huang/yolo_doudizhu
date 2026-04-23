"""
本机浏览器打标（Label Studio），比 labelImg + 新版 PyQt5 稳定得多。

安装（只需一次）:
  uv sync --extra labelstudio

启动（会自动尝试打开浏览器）:
  uv run python scripts\\start_label_studio.py

浏览器打开后（默认端口 8080）:
  1. 按提示注册本地账号（数据在项目目录 .label-studio/，含 .env 与数据库，可备份）
  2. Create Project；若启动时已带 -l，会载入检测框模板，否则在 Labeling Setup → Code
     粘贴 tools\\label_studio_detect.xml 全文 → Save
  3. Data Import → 上传图片或 zip（可把 datasets\\game\\images\\train 打成 zip）
  4. 标完后 Export → 选可用格式（含 YOLO 时可直接用；否则导出 JSON 再按官方文档转换）

零依赖备选（纯浏览器、离线 zip）: MakeSense，可导出 YOLO
  https://github.com/SkalskiP/make_sense/releases
"""
from __future__ import annotations

import os
import secrets
import shutil
import subprocess
import sys
from argparse import ArgumentParser
from pathlib import Path
from textwrap import dedent


def _label_studio_exe() -> str:
    exe = shutil.which("label-studio")
    if exe:
        return exe
    cand = Path(sys.executable).parent / "label-studio.exe"
    if cand.is_file():
        return str(cand)
    raise SystemExit("未找到 label-studio，请先执行: uv sync --extra labelstudio")


def _ensure_label_studio_data_dir(project_root: Path) -> Path:
    """在项目下创建 .label-studio，并写入 .env（SECRET_KEY），避免缺省警告。"""
    data_dir = project_root / ".label-studio"
    data_dir.mkdir(parents=True, exist_ok=True)
    env_path = data_dir / ".env"
    if not env_path.is_file():
        key = secrets.token_urlsafe(48)
        env_path.write_text(
            "# 本机 Label Studio 用，勿提交到公开仓库\n"
            f"SECRET_KEY={key}\n"
            "COLLECT_ANALYTICS=0\n"
            "# 首次自动创建管理员（须带 LABEL_STUDIO_ 前缀，勿只写 USERNAME，会与 Windows 系统变量冲突）\n"
            "# LABEL_STUDIO_USERNAME=you@example.com\n"
            "# LABEL_STUDIO_PASSWORD=your_password\n"
            "LABEL_STUDIO_DATA_UPLOAD_MAX_NUMBER_FILES=10000\n",
            encoding="utf-8",
        )
    else:
        text0 = env_path.read_text(encoding="utf-8")
        if "SECRET_KEY=" not in text0:
            key = secrets.token_urlsafe(48)
            with env_path.open("a", encoding="utf-8") as f:
                f.write(f"\nSECRET_KEY={key}\n")
    text = env_path.read_text(encoding="utf-8")
    for line in text.splitlines():
        s = line.strip()
        if s.startswith("SECRET_KEY=") and not s.startswith("SECRET_KEY=#"):
            val = s.split("=", 1)[1].strip().strip("'\"")
            if val:
                os.environ["SECRET_KEY"] = val
                break
    return data_dir


def _ls_sdk_yolo_stem_fn_source() -> str:
    """写入 label_studio_sdk 的补丁源码（与 venv 内已验证版本一致）。"""
    return dedent(
        r'''
def _yolo_label_stem_from_image_path(image_path: str) -> str:
    """Local-files URLs (?d=path) are not valid as Windows filenames; derive real basename."""
    if not image_path:
        return "image"
    from urllib.parse import unquote

    s = str(image_path).replace("\\", "/")
    marker = "?d="
    if marker in s:
        try:
            tail = s.split(marker, 1)[1]
            tail = tail.split("&", 1)[0].split("?", 1)[0]
            tail = unquote(tail)
            stem = os.path.splitext(os.path.basename(tail.replace("\\", "/")))[0]
        except Exception:
            stem = ""
        if stem:
            for c in '<>:"/\\|?*':
                stem = stem.replace(c, "_")
            return stem[:251] or "image"
    stem = os.path.splitext(os.path.basename(s))[0]
    for c in '<>:"/\\|?*':
        stem = stem.replace(c, "_")
    return stem[:251] or "image"
'''
    ).strip()


def _patch_label_studio_sdk_yolo_export() -> None:
    """修复 Windows 下 YOLO 导出：local-files 的 ?d= URL 不能当文件名（Errno 22）。uv sync 重装 SDK 后会再自动打补丁。"""
    try:
        import label_studio_sdk.converter.converter as conv
    except ImportError:
        return
    path = Path(conv.__file__).resolve()
    text = path.read_text(encoding="utf-8")
    if "_yolo_label_stem_from_image_path" in text:
        return
    anchor = (
        "from label_studio_sdk.converter.exports.yolo import process_and_save_yolo_annotations\n\n"
        "logger = logging.getLogger(__name__)\n"
    )
    if anchor not in text:
        return
    fn = _ls_sdk_yolo_stem_fn_source()
    text = text.replace(anchor, f"from label_studio_sdk.converter.exports.yolo import process_and_save_yolo_annotations\n\n{fn}\n\nlogger = logging.getLogger(__name__)\n", 1)
    old = (
        "            # identify label file path\n"
        "            filename = os.path.splitext(os.path.basename(image_path))[0]\n"
        "            filename = filename[\n"
        "                0 : 255 - 4\n"
        "            ]  # urls might be too long, use 255 bytes (-4 for .txt) limit for filenames\n"
        "            label_path = os.path.join(\n"
    )
    new = (
        "            # identify label file path (local-files ?d= URLs need sanitizing on Windows)\n"
        "            filename = _yolo_label_stem_from_image_path(image_path)\n"
        "            label_path = os.path.join(\n"
    )
    if old in text:
        text = text.replace(old, new, 1)
    path.write_text(text, encoding="utf-8")


def _apply_label_studio_prefixed_from_dotenv(env_path: Path) -> None:
    """把 .label-studio/.env 里所有 LABEL_STUDIO_*= 写入环境（上传数量上限、登录等）。"""
    if not env_path.is_file():
        return
    for raw in env_path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, val = line.split("=", 1)
        key, val = key.strip(), val.strip().strip("'\"")
        if key.startswith("LABEL_STUDIO_") and val:
            os.environ[key] = val


def main() -> None:
    ap = ArgumentParser()
    ap.add_argument("--port", "-p", type=int, default=8080)
    ap.add_argument("--no-browser", "-b", action="store_true", help="不自动打开浏览器（传给 label-studio -b）")
    args = ap.parse_args()

    root = Path(__file__).resolve().parents[1]
    ls_data = _ensure_label_studio_data_dir(root)
    _apply_label_studio_prefixed_from_dotenv(ls_data / ".env")
    os.environ.setdefault("LABEL_STUDIO_LOCAL_FILES_SERVING_ENABLED", "true")
    os.environ.setdefault("LABEL_STUDIO_LOCAL_FILES_DOCUMENT_ROOT", str(root))

    xml = root / "tools" / "label_studio_detect.xml"
    exe = _label_studio_exe()
    cmd = [exe]
    if args.no_browser:
        cmd.append("-b")
    cmd.extend(
        [
            "--data-dir",
            str(ls_data),
            "start",
            "-p",
            str(args.port),
            "--internal-host",
            "127.0.0.1",
        ]
    )
    if xml.is_file():
        cmd.extend(["-l", str(xml)])

    _patch_label_studio_sdk_yolo_export()

    print("启动 Label Studio（首次会较慢）…")
    print(f"  数据目录: {ls_data}")
    print(f"  标注模板: {xml}")
    print(f"  地址: http://127.0.0.1:{args.port}/")
    raise SystemExit(subprocess.call(cmd))


if __name__ == "__main__":
    main()
