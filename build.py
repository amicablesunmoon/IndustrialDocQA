# 打包辅助层：用参数数组调用 PyInstaller，避免 Windows 批处理长命令截断。
# 负责临时短盘符、VC++ 运行库修复、数据库备份恢复和构建报告。
# 不修改应用业务逻辑，也不把 HuggingFace 模型打入 dist。

from __future__ import annotations

import os
import shutil
import subprocess
import tempfile
import time
import traceback
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parent
APP_NAME = "IndustrialDocQA"
RUNTIME_DLLS = (
    "msvcp140.dll",
    "msvcp140_1.dll",
    "msvcp140_2.dll",
    "vcruntime140.dll",
    "vcruntime140_1.dll",
    "concrt140.dll",
)


def map_short_drive() -> tuple[Path, str]:
    """把项目目录临时映射为 Q: 到 Z: 的空闲盘符。

    PyInstaller 会复制 Torch 深层许可文件，短路径可绕过 Windows 默认
    260 字符限制；结束后会解除映射，不改变项目实际位置。
    """

    for letter in "QRSTUVWXYZ":
        drive = f"{letter}:"
        if Path(drive + "\\").exists():
            continue
        result = subprocess.run(
            ["subst", drive, str(PROJECT_ROOT)],
            capture_output=True,
            text=True,
            check=False,
        )
        if result.returncode == 0:
            return Path(drive + "\\"), drive

    raise RuntimeError(
        "没有可用的短盘符。请释放 Q: 到 Z: 中至少一个盘符后重试。"
    )


def remove_short_drive(drive: str | None) -> None:
    """解除构建使用的临时盘符，避免残留系统映射。"""

    if drive:
        subprocess.run(
            ["subst", drive, "/D"],
            capture_output=True,
            text=True,
            check=False,
        )


def repair_qt_runtime(short_root: Path) -> None:
    """用 Windows 新版 VC++ 运行库修复 PyQt5 自带的旧 DLL。

    当前机器上旧版 MSVCP140.dll 会触发 0xc0000005，因此源码运行和
    onedir 打包都必须使用系统新版运行库。
    """

    qt_bin = short_root / ".venv" / "Lib" / "site-packages" / "PyQt5" / "Qt5" / "bin"
    system32 = Path(os.environ["SystemRoot"]) / "System32"
    if not qt_bin.is_dir():
        return

    print("Repairing PyQt5 VC runtime DLLs...")
    for name in RUNTIME_DLLS:
        source = system32 / name
        if source.is_file():
            shutil.copy2(source, qt_bin / name)


def backup_database() -> Path | None:
    """备份 dist 中已有的 ChromaDB，防止重新打包时丢失演示数据。"""

    source = PROJECT_ROOT / "dist" / APP_NAME / "data" / "chroma_db"
    if not source.is_dir():
        return None

    temp_dir = Path(tempfile.mkdtemp(prefix="IndustrialDocQA_db_"))
    backup = temp_dir / "chroma_db"
    shutil.copytree(source, backup)
    print("Existing ChromaDB data backed up.")
    return backup


def restore_database(backup: Path | None) -> None:
    """把打包前的 ChromaDB 恢复到新 dist 目录。"""

    if backup is None or not backup.is_dir():
        return
    target = PROJECT_ROOT / "dist" / APP_NAME / "data" / "chroma_db"
    target.mkdir(parents=True, exist_ok=True)
    shutil.copytree(backup, target, dirs_exist_ok=True)
    shutil.rmtree(backup.parent, ignore_errors=True)


def build_command(short_root: Path) -> list[str]:
    """组装 PyInstaller 参数数组，逐项传递且不受批处理续行影响。"""

    python_exe = short_root / ".venv" / "Scripts" / "python.exe"
    return [
        str(python_exe),
        "-m",
        "PyInstaller",
        "--noconfirm",
        "--clean",
        "--noconsole",
        "--onedir",
        "--contents-directory",
        ".",
        "--name",
        APP_NAME,
        "--icon",
        str(short_root / "app.ico"),
        "--version-file",
        str(short_root / "version_info.txt"),
        "--add-data",
        f"{short_root / 'app.ico'};.",
        "--distpath",
        "dist",
        "--workpath",
        "build",
        "--specpath",
        "build",
        "--paths",
        str(short_root),
        "--collect-all",
        "chromadb",
        "--collect-all",
        "langchain_chroma",
        "--collect-all",
        "langchain_huggingface",
        "--collect-all",
        "langchain_text_splitters",
        "--collect-all",
        "sentence_transformers",
        "--collect-all",
        "transformers",
        "--collect-all",
        "tokenizers",
        "--collect-all",
        "huggingface_hub",
        "--collect-all",
        "onnxruntime",
        "--collect-all",
        "backports",
        "--hidden-import",
        "backports",
        "--hidden-import",
        "backports.tarfile",
        "--collect-submodules",
        "langchain",
        "--collect-submodules",
        "langchain_core",
        "--collect-data",
        "torch",
        "--collect-submodules",
        "torch",
        "--exclude-module",
        "PyQt5.QtWebEngine",
        "--exclude-module",
        "PyQt5.QtWebEngineCore",
        "--exclude-module",
        "PyQt5.QtWebEngineWidgets",
        "--exclude-module",
        "PyQt5.QtQml",
        "--exclude-module",
        "PyQt5.QtQuick",
        "--exclude-module",
        "PyQt5.QtQuickWidgets",
        "--exclude-module",
        "PyQt5.QtMultimedia",
        "--exclude-module",
        "PyQt5.QtMultimediaWidgets",
        "--exclude-module",
        "PyQt5.QtBluetooth",
        "--exclude-module",
        "PyQt5.QtNfc",
        "--exclude-module",
        "PyQt5.QtPositioning",
        "--exclude-module",
        "PyQt5.QtLocation",
        "--exclude-module",
        "PyQt5.QtSerialPort",
        "--exclude-module",
        "PyQt5.QtSensors",
        "--exclude-module",
        "PyQt5.QtSql",
        "--exclude-module",
        "PyQt5.QtTest",
        "--exclude-module",
        "PyQt5.QtDesigner",
        "--exclude-module",
        "PyQt5.QtHelp",
        "--exclude-module",
        "torchvision",
        "--exclude-module",
        "torchaudio",
        "--exclude-module",
        "matplotlib",
        "--exclude-module",
        "pandas",
        "--exclude-module",
        "IPython",
        "--exclude-module",
        "notebook",
        str(short_root / "main.py"),
    ]


def copy_runtime_files(short_root: Path) -> None:
    """把环境模板和说明文档放到最终 onedir 目录。"""

    dist_dir = short_root / "dist" / APP_NAME
    dist_dir.mkdir(parents=True, exist_ok=True)
    (dist_dir / "data" / "chroma_db").mkdir(parents=True, exist_ok=True)
    source_env = short_root / ".env"
    if source_env.is_file():
        shutil.copy2(source_env, dist_dir / ".env")
    else:
        shutil.copy2(short_root / ".env.example", dist_dir / ".env")
    shutil.copy2(short_root / ".env.example", dist_dir / ".env.example")
    shutil.copy2(short_root / "README.md", dist_dir / "README.md")


def format_size(total_bytes: int) -> str:
    """把字节数转换成易读的 MB/GB 单位。"""

    if total_bytes >= 1024**3:
        return f"{total_bytes / 1024**3:.2f} GB"
    return f"{total_bytes / 1024**2:.1f} MB"


def main() -> int:
    """执行完整 onedir 构建并打印真实耗时和目录体积。"""

    required = (
        PROJECT_ROOT / "main.py",
        PROJECT_ROOT / "app.ico",
        PROJECT_ROOT / "version_info.txt",
        PROJECT_ROOT / ".venv" / "Scripts" / "python.exe",
    )
    missing = [str(path) for path in required if not path.exists()]
    if missing:
        print("ERROR: Missing build files:")
        for path in missing:
            print(f"  {path}")
        return 1

    started = time.perf_counter()
    short_root: Path | None = None
    drive: str | None = None
    database_backup: Path | None = None
    restored = False

    try:
        short_root, drive = map_short_drive()
        print(f"Project mapped to {drive} for short-path build.")
        repair_qt_runtime(short_root)
        database_backup = backup_database()

        command = build_command(short_root)
        print("Running PyInstaller...")
        subprocess.run(command, cwd=short_root, check=True)

        restore_database(database_backup)
        restored = True
        copy_runtime_files(short_root)

        elapsed = time.perf_counter() - started
        dist_dir = PROJECT_ROOT / "dist" / APP_NAME
        total_bytes = sum(
            path.stat().st_size
            for path in dist_dir.rglob("*")
            if path.is_file()
        )
        exe_path = dist_dir / f"{APP_NAME}.exe"
        print("")
        print(f"Build completed: {exe_path}")
        print(f"Build time: {elapsed:.1f} seconds")
        print(f"Current dist size: {format_size(total_bytes)}")
        print("The HuggingFace model is not bundled and downloads on first use.")
        return 0
    except subprocess.CalledProcessError as exc:
        if not restored:
            restore_database(database_backup)
            restored = True
        print(f"ERROR: PyInstaller exited with code {exc.returncode}.")
        return 1
    except Exception:
        if not restored:
            restore_database(database_backup)
            restored = True
        traceback.print_exc()
        return 1
    finally:
        if database_backup is not None and not restored:
            restore_database(database_backup)
        remove_short_drive(drive)


if __name__ == "__main__":
    raise SystemExit(main())
