"""Series folders within each project category."""
from pathlib import Path

from .project_workspace import _safe_component
from .io_utils import save_json

MARKER = ".folirina-series.json"


def folders(group: Path) -> list[Path]:
    if not group.is_dir() or group.is_symlink():
        return []
    return sorted((p for p in group.iterdir()
                   if p.is_dir() and not p.is_symlink() and (p / MARKER).is_file()),
                  key=lambda p: p.name.casefold())


def create(group: Path, name: str) -> Path:
    if not name.strip():
        raise ValueError("请输入系列名称。")
    group.mkdir(parents=True, exist_ok=True)
    path = group / _safe_component(name)
    path.mkdir()
    save_json(path / MARKER, {"name": name.strip()})
    return path


def rename(group: Path, path: Path, name: str) -> Path:
    if path not in folders(group) or not name.strip():
        raise ValueError("请选择系列并输入名称。")
    target = group / _safe_component(name)
    if target == path:
        return path
    if target.exists():
        raise ValueError("同名目录已存在。")
    path.rename(target)
    save_json(target / MARKER, {"name": name.strip()})
    return target
