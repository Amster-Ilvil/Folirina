"""Reversible local project lifecycle operations, never following input links."""
from pathlib import Path
from shutil import copy2
from uuid import uuid4


def _backup_slot(project: Path, operation: str, *, recovery_parent=None) -> Path:
    trash = (recovery_parent or project.parent) / ".folirina-recovery"
    if trash.is_symlink():
        raise ValueError("项目恢复目录是链接，不能安全操作。")
    trash.mkdir(exist_ok=True)
    return trash / f"{project.name}-{operation}-{uuid4().hex[:12]}"


def retire(project: Path, *, recovery_parent=None) -> Path:
    """Atomically remove a validated project from its visible location."""
    backup = _backup_slot(project, "删除", recovery_parent=recovery_parent)
    project.rename(backup)
    return backup


def reset_sections(project: Path, sections, recreate, after=None, *, metadata_files=(), recovery_parent=None) -> Path:
    """Park known project-owned outputs; roll back if re-creation fails."""
    names = tuple(sections)
    for name in names:
        candidate = project / name
        if candidate.is_symlink() or (candidate.exists() and not candidate.is_dir()):
            raise ValueError(f"无法安全重置项目目录：{name}")
    backup = _backup_slot(project, "重置", recovery_parent=recovery_parent)
    backup.mkdir()
    moved, created, copied = [], [], []
    try:
        for name in metadata_files:
            candidate = project / name
            if candidate.is_file():
                target = backup / name
                copied.append(target)
                copy2(candidate, target)
        for name in names:
            candidate = project / name
            if candidate.exists():
                candidate.rename(backup / name)
                moved.append(name)
        for rel in recreate:
            rel = Path(rel)
            for item in (*reversed(rel.parents), rel):
                path = project / item
                if path != project and not path.exists():
                    path.mkdir()
                    created.append(path)
        if after is not None:
            after()
    except BaseException:
        for folder in reversed(created):
            folder.rmdir()
        for name in reversed(moved):
            (backup / name).rename(project / name)
        for snapshot in copied:
            snapshot.unlink(missing_ok=True)
        backup.rmdir()
        raise
    return backup
