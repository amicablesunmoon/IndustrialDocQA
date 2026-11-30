# 应用启动层：创建日志目录和异常兜底，再进入 ui.py 的 Qt 主循环。
# 源码运行与 PyInstaller windowed EXE 都从这里启动。
# 不承载业务逻辑，只处理“程序怎么安全地开始运行”。

from __future__ import annotations

import ctypes
import datetime
import sys
import traceback
from pathlib import Path


def _program_dir() -> Path:
    """返回源码目录或打包后 EXE 所在目录，供崩溃日志定位。"""

    if getattr(sys, "frozen", False):
        return Path(sys.executable).resolve().parent
    return Path(__file__).resolve().parent


def _write_crash_log(detail: str) -> Path:
    """把未处理异常追加到 data/error.log，方便 windowed EXE 排查。"""

    data_dir = _program_dir() / "data"
    data_dir.mkdir(parents=True, exist_ok=True)
    log_path = data_dir / "error.log"
    timestamp = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    with log_path.open("a", encoding="utf-8") as log_file:
        log_file.write(f"\n[{timestamp}]\n{detail}\n")
    return log_path


def _show_crash_message(message: str, log_path: Path) -> None:
    """在 Windows 上显示最小错误框；其他平台退回控制台输出。"""

    full_message = f"{message}\n\n详细日志：{log_path}"
    if sys.platform == "win32":
        ctypes.windll.user32.MessageBoxW(0, full_message, "程序启动失败", 0x10)
    else:
        print(full_message, file=sys.stderr)


def _handle_unhandled_exception(
    exc_type: type[BaseException],
    exc_value: BaseException,
    exc_traceback: object,
) -> None:
    """捕获主线程未处理异常并写入日志，避免双击后只闪退无信息。"""

    detail = "".join(
        traceback.format_exception(exc_type, exc_value, exc_traceback)
    )
    log_path = _write_crash_log(detail)
    _show_crash_message(f"发生未处理异常：{exc_value}", log_path)


def main() -> int:
    """安装异常钩子并启动桌面应用，返回 Qt 进程退出码。"""

    sys.excepthook = _handle_unhandled_exception
    from ui import run_app

    return run_app()


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as startup_error:
        crash_detail = traceback.format_exc()
        crash_log = _write_crash_log(crash_detail)
        _show_crash_message(f"程序无法启动：{startup_error}", crash_log)
        raise SystemExit(1) from startup_error
