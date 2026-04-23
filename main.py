"""项目主入口。"""

try:
    from scripts.capture_wechat_ddz_qt import capture_wechat_ddz_main
except ModuleNotFoundError as exc:
    # 允许在未安装 PySide6 的环境自动回退到 tkinter 版本。
    if exc.name != "PySide6":
        raise
    from scripts.capture_wechat_ddz import main as capture_wechat_ddz_main


def main() -> None:
    capture_wechat_ddz_main()


if __name__ == "__main__":
    main()
