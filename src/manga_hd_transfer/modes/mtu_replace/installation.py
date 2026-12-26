from __future__ import annotations

from pathlib import Path
import os


def installation_root(config: dict) -> Path:
    configured = str(config.get("installation_dir") or "").strip()
    root = Path(configured).expanduser() if configured else Path.home() / "Desktop" / "MTU" / "mtu"
    return root.resolve()


def installation_paths(config: dict) -> tuple[Path, Path, Path]:
    root = installation_root(config)
    if os.name == "nt":
        python = root / ".venv" / "Scripts" / "python.exe"
    else:
        python = root / ".venv" / "bin" / "python"
    return root, python, root / "config" / "config.json"


def require_installation(config: dict) -> tuple[Path, Path, Path]:
    root, python, profile = installation_paths(config)
    entry = root / "manga_translator" / "utils" / "replace_translation.py"
    if not all(path.is_file() for path in (python, profile, entry)):
        raise RuntimeError(f"未找到可用的 MTU 安装：{root}。请在 MTU 替换翻译设置中选择已安装的 MTU 目录。")
    return root, python, profile


def installation_fingerprint(config: dict) -> dict:
    root, python, profile = installation_paths(config)
    paths = [
        python, profile, root / "manga_translator" / "utils" / "replace_translation.py",
        root / "manga_translator" / "manga_translator.py",
        root / "manga_translator" / "rendering" / "__init__.py",
    ]
    result = {"root": str(root)}
    for path in paths:
        try:
            st = path.stat()
            result[path.relative_to(root).as_posix()] = [st.st_size, st.st_mtime_ns]
        except OSError:
            result[path.relative_to(root).as_posix()] = None
    return result
