"""Desk projects for extracts, independent of the CN/JP replacement state.

Only relative source basenames are recorded. Workspace discovery and opening
require the split layout; they never convert, move, or delete existing files.
"""
from __future__ import annotations

from pathlib import Path
import tempfile
import unicodedata

from .io_utils import IMAGE_EXTENSIONS, load_json, save_json
from .project_workspace import PROJECT_FILE, _now_iso, _safe_component
from .workspace_lifecycle import reset_sections, retire

GROUP = "提取与回贴"
MARKER = ".folirina-roundtrip.json"
FORMAT = "folirina-roundtrip"
SECTIONS = ("00_原图", "01_透明导出", "02_导入回传", "02_配准预览", "03_回贴成品",
            "04_一键预览", "05_单框预览", "06_透明字层", "07_清底预览", "08_手动清底图", "09_白底翻译图", "复核记录", "检测草稿")


IMAGE_DIR, RECORD_DIR = "图片", "记录"
STORAGE_ROOTS = (IMAGE_DIR, RECORD_DIR)
_REQUIRED_DIRS = (SECTIONS[0], *STORAGE_ROOTS)
NEW_PROJECT_REQUIRED = "只支持新版「提取与回贴」工作区，请新建工作区后导入原图。原文件不会改动。"
RECORD_EXTENSIONS = {".json", ".txt", ".npz"}


def artifact_relative(root: Path, relative: Path) -> Path:
    """Split named project artifacts; standalone and paired utilities stay unchanged."""
    marker = root / MARKER
    if marker.is_symlink():
        raise ValueError("工作区清单不能使用符号链接。")
    if not marker.exists():
        return relative
    _require_layout(root)
    if len(relative.parts) >= 2 and relative.parts[0] in SECTIONS[1:]:
        return _split_artifact(relative)
    if len(relative.parts) >= 3 and relative.parts[0] in STORAGE_ROOTS:
        if (relative.suffix.casefold() in RECORD_EXTENSIONS) != (relative.parts[0] == RECORD_DIR):
            raise ValueError("图片和记录必须放在各自的工作区目录。")
    return relative


def _split_artifact(relative: Path) -> Path:
    records = relative.suffix.casefold() in RECORD_EXTENSIONS
    return Path(RECORD_DIR if records else IMAGE_DIR, *relative.parts)


def artifact_directory(root: Path, section: str, *, records: bool = False) -> Path:
    root = Path(root).resolve()
    probe = Path(section) / ("file.json" if records else "file.png")
    from .roundtrip_service import workspace_path
    # Use the preferred directory even before its first output.
    return workspace_path(root, probe).parent


def stem_key(path: Path) -> str:
    return unicodedata.normalize("NFC", path.stem).casefold()


def _check_directories(root: Path) -> None:
    if (root / PROJECT_FILE).exists() or any((p / PROJECT_FILE).is_file() for p in root.parents):
        raise ValueError("这是中日替换项目，请从工作区的「中日替换」打开。")
    for section in (*_REQUIRED_DIRS, MARKER):
        item = root / section
        if item.is_symlink():
            raise ValueError(f"工作区不能用链接代替 {section}。")
        if section == MARKER and item.exists() and not item.is_file():
            raise ValueError("工作区清单不是普通文件。")
        if section != MARKER and item.exists() and not item.is_dir():
            raise ValueError(f"工作区目录被同名文件占用：{section}")


def _require_layout(root: Path) -> None:
    if any((root / name).is_symlink() or not (root / name).is_dir() for name in _REQUIRED_DIRS):
        raise ValueError(NEW_PROJECT_REQUIRED)


def read_manifest(path: Path) -> dict | None:
    root = Path(path).resolve()
    _check_directories(root)
    if not (root / MARKER).is_file():
        return None
    _require_layout(root)
    data = load_json(root / MARKER)
    if (not isinstance(data, dict) or data.get("format") != FORMAT
            or data.get("schema_version") != 1 or not isinstance(data.get("pages"), list)):
        raise ValueError("提取与回贴工作区清单不受支持。")
    return data


def require_manifest(path: Path) -> dict:
    data = read_manifest(path)
    if data is None:
        raise ValueError(NEW_PROJECT_REQUIRED)
    return data



def resolve_project_folder(path: Path) -> Path:
    """Accept the workspace itself or one of its known storage folders only."""
    selected = Path(path).expanduser().resolve()
    for candidate in (selected, *selected.parents):
        marker = candidate / MARKER
        if not marker.exists() and not marker.is_symlink():
            continue
        relative = selected.relative_to(candidate)
        allowed = not relative.parts or (
            len(relative.parts) == 1 and relative.parts[0] in _REQUIRED_DIRS
        ) or (
            len(relative.parts) == 2 and relative.parts[0] in STORAGE_ROOTS
            and relative.parts[1] in SECTIONS[1:]
        )
        if not allowed:
            break
        require_manifest(candidate)
        return candidate
    # Keep the specific errors for malformed projects or the wrong workflow.
    require_manifest(selected)
    return selected

def write_queue(root: Path, originals) -> None:
    root = Path(root).resolve()
    data = require_manifest(root)
    names = []
    seen = set()
    for p in originals:
        p = Path(p)
        if (p.parent.resolve() != root / SECTIONS[0] or p.is_symlink() or not p.is_file()
                or p.suffix.casefold() not in IMAGE_EXTENSIONS or stem_key(p) in seen):
            raise ValueError(f"不是工作区中的唯一原图：{p.name}")
        names.append(p.name)
        seen.add(stem_key(p))
    data.update(pages=names, updated_at=_now_iso())
    save_json(root / MARKER, data)


def resume_index(path: Path, originals: list[Path]) -> int:
    """Restore by original filename, not a potentially reordered row number."""
    if not originals:
        return -1
    data = require_manifest(path)
    name = data.get("last_page")
    if isinstance(name, str):
        for i, source in enumerate(originals):
            if source.name == name:
                return i
    index = data.get("last_page_index", 0)
    if type(index) is not int:
        index = 0
    return max(0, min(index, len(originals) - 1))


def remember_page(path: Path, source: Path) -> None:
    """Write only the project cursor, preserving its queue and other fields."""
    root = Path(path).resolve()
    data = require_manifest(root)
    source = Path(source)
    if source.parent.resolve() != root / SECTIONS[0] or source.name not in data["pages"]:
        return
    index = data["pages"].index(source.name)
    if data.get("last_page") == source.name and data.get("last_page_index") == index:
        return
    data.update(last_page=source.name, last_page_index=index)
    save_json(root / MARKER, data)


def read_queue(path: Path, *, skip_missing: bool = False) -> list[Path]:
    root = Path(path).resolve()
    data = require_manifest(root)
    folder = root / SECTIONS[0]
    files = []
    for name in data["pages"]:
        if (not isinstance(name, str) or Path(name).name != name or "\\" in name
                or Path(name).suffix.casefold() not in IMAGE_EXTENSIONS):
            raise ValueError("工作区清单包含不安全的原图路径。")
        p = folder / name
        if p.is_symlink() or (p.exists() and not p.is_file()):
            raise ValueError(f"工作区原图路径不是普通文件：{name}")
        if not p.is_file():
            if skip_missing:
                continue
            raise ValueError(f"工作区缺少原图：{name}")
        files.append(p)
    if len({stem_key(p) for p in files}) != len(files):
        raise ValueError("多张原图同名，无法安全恢复配对。请先检查 00_原图 中的文件。")
    return files


def create(workspace_root: Path, name: str) -> Path:
    group = Path(workspace_root).expanduser().resolve() / GROUP
    if group.is_symlink() or (group / PROJECT_FILE).is_file() or (group / MARKER).is_file():
        raise ValueError("工作区下的「提取与回贴」被其他项目或链接占用，请更换工作区位置。")
    _check_directories(group)
    group.mkdir(parents=True, exist_ok=True)
    base = _safe_component(name, "未命名")
    # A fully formed, empty project is visible even before the first import.
    with tempfile.TemporaryDirectory(prefix=".building-", dir=group) as staging:
        new = Path(staging) / "new"
        for section in (SECTIONS[0], *STORAGE_ROOTS):
            (new / section).mkdir(parents=True)
        dest = group / base
        number = 1
        while dest.exists() or dest.is_symlink():
            number += 1
            dest = group / f"{base} {number}"
        now = _now_iso()
        save_json(new / MARKER, dict(format=FORMAT, schema_version=1, name=dest.name,
                                     created_at=now, updated_at=now, pages=[]))
        new.rename(dest)
        return dest


def list_projects(root: Path, extra=()) -> list[Path]:
    """Discover only recognized split workspaces."""
    root = Path(root).expanduser().resolve()
    results = {}
    candidates = [Path(p) for p in extra if p]
    from .workspace_series import folders
    for container in [root / GROUP, root, *folders(root / GROUP)]:
        if container.is_dir() and not container.is_symlink():
            try:
                candidates.extend(container.iterdir())
            except OSError:
                pass
    for path in candidates:
        try:
            if (path.is_symlink() or not path.is_dir() or (path / PROJECT_FILE).exists()
                    or ".folirina-recovery" in path.resolve().parts):
                continue
            tag = path / MARKER
            if tag.is_symlink() or not tag.is_file() or read_manifest(path) is None:
                continue
            results[path.resolve()] = tag.stat().st_mtime_ns
        except (OSError, ValueError):
            pass
    return sorted(results, key=lambda p: (results[p], p.name.casefold()), reverse=True)


def rename_project(workspace_root: Path,path: Path,name: str) -> Path:
    from .workspace_rename import rename_workspace
    original=Path(path).expanduser()
    group=Path(workspace_root).expanduser().resolve()/GROUP
    if original.is_symlink() or group.is_symlink():
        raise ValueError("不能改名链接指向的项目。")
    project=original.resolve()
    if project==group or group.is_relative_to(project):
        raise ValueError("这是工作区容器，不是独立项目。")
    require_manifest(project)
    return rename_workspace(project,name,marker=MARKER,sections=(RECORD_DIR,),reserved=(GROUP,'projects','中日替换'))


def reset_processing(path: Path, workspace_root: Path | None = None) -> Path:
    original = Path(path).expanduser()
    if original.is_symlink():
        raise ValueError("不能重置链接指向的工作区。")
    root = original.resolve()
    manifest = require_manifest(root)
    sources = read_queue(root, skip_missing=True)
    updated = manifest["pages"] != [p.name for p in sources]
    return reset_sections(root, STORAGE_ROOTS, STORAGE_ROOTS,
                          after=(lambda: write_queue(root, sources)) if updated else None,
                          metadata_files=(MARKER,) if updated else (),
                          recovery_parent=(Path(workspace_root).resolve() / GROUP) if workspace_root else None)


def delete_project(workspace_root: Path, path: Path) -> Path:
    original = Path(path).expanduser()
    group = Path(workspace_root).expanduser().resolve() / GROUP
    if original.is_symlink() or group.is_symlink():
        raise ValueError("不能删除链接指向的项目。")
    root = original.resolve()
    if root == group or group.is_relative_to(root):
        raise ValueError("这是工作区容器，不是独立项目。")
    require_manifest(root)
    # Moving a verified project is safe even if an original page is offline or
    # has been removed. Opening it and deleting it need not have identical requirements.
    from .workspace_series import folders
    if root.parent not in (group, *folders(group)):
        # Portable projects can be managed too, but a folder
        # containing unrelated top-level data must never be retired wholesale.
        unknown = [item.name for item in root.iterdir()
                   if item.name not in {*_REQUIRED_DIRS, MARKER}
                   and not (item.name == ".DS_Store" and not item.is_symlink() and item.is_file())]
        if unknown:
            raise ValueError("此搬移工作区含其他文件，请先移走它们；项目未删除。")
    group.mkdir(parents=True, exist_ok=True)
    return retire(root, recovery_parent=group)


# Generated file stems are parsed by section rather than using a prefix glob:
# resetting 40 must not take 400.png, 40-extra.png or another page's result.
_PAGE_RESET_MARKER = "单页重置记录.json"


def _page_file_owners(relative: Path) -> set[str]:
    import re
    parts = relative.parts
    if len(parts) != 3 or parts[0] not in STORAGE_ROOTS:
        return set()
    if (Path(parts[-1]).suffix.casefold() in RECORD_EXTENSIONS) != (parts[0] == RECORD_DIR):
        return set()
    _, section, name = parts
    p = Path(name)
    stem, ext = stem_key(p), p.suffix.casefold()
    plain = {
        "01_透明导出": {".png", ".json"}, "02_导入回传": IMAGE_EXTENSIONS,
        "02_配准预览": {".png"}, "03_回贴成品": {".png", ".json"},
        "04_一键预览": {".png", ".json"}, "07_清底预览": {".png"},
        "08_手动清底图": {".json"}, "09_白底翻译图": {".png"},
        "复核记录": {".json"}, "检测草稿": {".json"},
    }
    owners = {stem} if ext in plain.get(section, ()) else set()
    lengths = {"02_导入回传": 16, "05_单框预览": 12,
               "06_透明字层": 16, "08_手动清底图": 64}
    allowed = IMAGE_EXTENSIONS if section == "02_导入回传" else (
        {".png"} if section == "08_手动清底图" else {".png", ".json"})
    if section in lengths and ext in allowed:
        match = re.fullmatch(r"(.+)-[0-9a-f]{%s}" % lengths[section], stem)
        if match:
            owners.add(match[1])
    suffixes = {
        ("03_回贴成品", ".png"): ("-直接回贴",),
        ("03_回贴成品", ".json"): ("-直接回贴",),
        ("03_回贴成品", ".npz"): ("-直接回贴",),
        ("07_清底预览", ".png"): ("-直接", "-检测清底", "-检测清底-范围"),
        ("07_清底预览", ".json"): ("-检测清底",),
        ("09_白底翻译图", ".txt"): ("-翻译说明",),
    }
    for tail in suffixes.get((section, ext), ()):
        if stem.endswith(tail) and len(stem) > len(tail):
            owners.add(stem[:-len(tail)])
    return owners


def _page_identity(project, source):
    project, source = Path(project), Path(source)
    if project.is_symlink() or source.is_symlink():
        raise ValueError("不能重置链接指向的项目或原图。")
    root = project.resolve()
    require_manifest(root)
    src = source.resolve()
    queue = read_queue(root, skip_missing=True)
    if src not in queue:
        raise ValueError("只能重置工作区队列里的原图。")
    known = {stem_key(p) for p in (root / SECTIONS[0]).iterdir()
             if p.suffix.casefold() in IMAGE_EXTENSIONS}
    return root, src, known


def _safe_page_artifacts(root, src, known):
    key = stem_key(src)
    wanted = []
    stages = [Path(group) / section for group in STORAGE_ROOTS for section in SECTIONS[1:]]
    for section in stages:
        folder = root / section
        if not folder.is_dir():
            continue
        if folder.is_symlink():
            raise ValueError(f"本页文件目录不能是符号链接：{section}")
        for entry in folder.iterdir():
            rel = section / entry.name
            owners = _page_file_owners(rel)
            if key not in owners:
                continue
            if entry.is_symlink() or not entry.is_file():
                raise ValueError(f"本页文件不是普通文件，未重置：{entry.name}")
            if (owners & known) - {key}:
                raise ValueError(f"文件名同时对应其他页，未重置：{entry.name}")
            wanted.append(rel)
    if not wanted:
        return []
    # Portable projects may explicitly reference one another's return copies.
    # Do not remove any path referenced by another page's valid review record.
    shared = set(wanted)
    review_folders = (root / RECORD_DIR / "复核记录",)
    for review_dir in review_folders:
        if not review_dir.is_dir():
            continue
        for review in review_dir.iterdir():
            if (stem_key(review) == key or review.suffix.casefold() != ".json"
                    or review.is_symlink() or not review.is_file() or review.stat().st_size > 8_000_000):
                continue
            try:
                record = load_json(review)
            except (OSError, ValueError):
                continue
            if not isinstance(record, dict):
                continue
            for field in ("return_rel", "output_rel", "direct_output_rel", "return_path"):
                value = record.get(field)
                if not isinstance(value, str):
                    continue
                path = Path(value)
                if path.is_absolute() and path.is_relative_to(root):
                    path = path.relative_to(root)
                if path in shared:
                    raise ValueError(f"其他页还在引用 {path.name}，未重置。")
    return sorted(wanted)


def reset_page(project: Path, source: Path) -> Path | None:
    """Move one page's generated files to a recovery slot, never its original."""
    from .workspace_lifecycle import _backup_slot
    from .roundtrip_service import sha
    root, src, known = _page_identity(project, source)
    files = _safe_page_artifacts(root, src, known)
    if not files:
        return None
    slot = _backup_slot(root, "单页重置")
    slot.mkdir()
    moved = []
    marker = slot / _PAGE_RESET_MARKER
    try:
        save_json(marker, dict(version=1, project=root.name, page=src.name,
                               original_sha256=sha(src), files=[p.as_posix() for p in files]))
        for rel in files:
            dst = slot / rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            source_file = root / rel
            if source_file.is_symlink() or not source_file.is_file():
                raise ValueError(f"重置时文件已变化：{rel.name}")
            source_file.rename(dst)
            moved.append(rel)
    except BaseException:
        for rel in reversed(moved):
            (slot / rel).rename(root / rel)
        marker.unlink(missing_ok=True)
        for folder in sorted((p for p in slot.rglob("*") if p.is_dir()), key=lambda p: -len(p.parts)):
            folder.rmdir()
        slot.rmdir()
        raise
    return slot


def undo_page_reset(project: Path, source: Path, backup: Path) -> None:
    """Recovery does not overwrite any later processing or follow links."""
    from .roundtrip_service import sha
    root, src, known = _page_identity(project, source)
    recovery = root.parent / ".folirina-recovery"
    slot = Path(backup)
    if (recovery.is_symlink() or slot.is_symlink() or slot.resolve().parent != recovery
            or not slot.name.startswith(root.name+"-单页重置-")):
        raise ValueError("不是此项目的单页重置备份。")
    marker = slot / _PAGE_RESET_MARKER
    if marker.is_symlink() or not marker.is_file() or marker.stat().st_size > 2_000_000:
        raise ValueError("找不到有效的重置备份记录。")
    record = load_json(marker)
    if (not isinstance(record, dict) or record.get("version") != 1
            or record.get("project") != root.name or record.get("page") != src.name
            or record.get("original_sha256") != sha(src) or not isinstance(record.get("files"), list)
            or not record["files"] or not all(isinstance(p, str) for p in record["files"])):
        raise ValueError("重置备份与当前页不匹配。")
    if _safe_page_artifacts(root, src, known):
        raise ValueError("此页已有新处理记录，撤销不会覆盖它。")
    paths = [Path(p) for p in record["files"]]
    if len(paths) != len(set(paths)):
        raise ValueError("备份记录重复。")
    key = stem_key(src)
    for rel in paths:
        owners = _page_file_owners(rel)
        if (rel.is_absolute() or ".." in rel.parts or key not in owners or (owners & known)-{key}
                or any((slot / parent).is_symlink() or (root / parent).is_symlink() for parent in rel.parents)
                or (slot / rel).is_symlink()
                or not (slot / rel).is_file() or (root / rel).exists()
                or (root / rel).is_symlink()):
            raise ValueError("存在不安全或冲突的备份文件，未撤销。")
    restored = []
    try:
        for rel in paths:
            (root / rel.parent).mkdir(parents=True, exist_ok=True)
            (slot / rel).rename(root / rel)
            restored.append(rel)
    except BaseException:
        for rel in reversed(restored):
            (root / rel).rename(slot / rel)
        raise
    # Keep the recovery record as a receipt; it cannot be reused once empty.


# Purely rebuildable preview/cache sections. Clean previews (07_清底预览) can
# contain manual repair strokes and must be treated as user work, not cache.
# Originals (00_原图), active returns (02_导入回传), final outputs
# (03_回贴成品), manual clean plates (08_手动清底图),
# review records (复核记录), drafts (检测草稿), export proofs (01_透明导出),
# active alignment previews (02_配准预览), and translation guides (09_白底翻译图)
# are never included here.
CLEANUP_PREVIEW_SECTIONS = ("04_一键预览", "05_单框预览", "06_透明字层")


def _cleanup_target_sections(sections=None) -> tuple[str, ...]:
    if sections is None:
        return CLEANUP_PREVIEW_SECTIONS
    selected = tuple(dict.fromkeys(sections))
    invalid = [name for name in selected if name not in CLEANUP_PREVIEW_SECTIONS]
    if invalid:
        raise ValueError(f"不允许通过预览缓存清理删除受保护目录：{'、'.join(invalid)}")
    return selected


def scan_rebuildable_cache(project: Path, *, sections=None) -> dict:
    """Inspect rebuildable preview/cache files without deleting anything."""
    original = Path(project).expanduser()
    if original.is_symlink():
        raise ValueError("不能扫描链接指向的工作区。")
    root = original.resolve()
    require_manifest(root)
    targets = _cleanup_target_sections(sections)
    details = {}
    total_files = 0
    total_bytes = 0
    for section in targets:
        files = []
        size = 0
        for group in STORAGE_ROOTS:
            folder = root / group / section
            if not folder.exists():
                continue
            if folder.is_symlink():
                raise ValueError(f"缓存目录不能是符号链接：{group}/{section}")
            if not folder.is_dir():
                continue
            for entry in sorted(folder.rglob("*")):
                if entry.is_symlink():
                    raise ValueError(f"缓存目录包含符号链接，已中止：{entry.name}")
                if entry.is_file():
                    file_size = entry.stat().st_size
                    files.append(entry.relative_to(root))
                    size += file_size
        details[section] = {"files": files, "count": len(files), "bytes": size}
        total_files += len(files)
        total_bytes += size
    return {
        "root": root,
        "sections": details,
        "total_files": total_files,
        "total_bytes": total_bytes,
    }


def clean_rebuildable_cache(project: Path, *, sections=None) -> dict:
    """Explicitly delete only rebuildable preview/cache files inside the workspace."""
    report = scan_rebuildable_cache(project, sections=sections)
    root = report["root"]
    removed_files = 0
    freed_bytes = 0
    removed_sections = {}
    for section, info in report["sections"].items():
        count = 0
        section_bytes = 0
        for rel in info["files"]:
            target = root / rel
            if target.is_symlink() or not target.is_file():
                continue
            if not target.resolve().is_relative_to(root):
                raise ValueError(f"缓存文件路径超出工作区：{rel}")
            size = target.stat().st_size
            target.unlink()
            count += 1
            section_bytes += size
        for group in STORAGE_ROOTS:
            folder = root / group / section
            if folder.is_dir() and not folder.is_symlink():
                for sub in sorted((p for p in folder.rglob("*") if p.is_dir()), key=lambda p: -len(p.parts)):
                    if not sub.is_symlink() and not any(sub.iterdir()):
                        sub.rmdir()
                if not any(folder.iterdir()):
                    folder.rmdir()
        removed_sections[section] = {"count": count, "bytes": section_bytes}
        removed_files += count
        freed_bytes += section_bytes
    return {
        "removed_files": removed_files,
        "freed_bytes": freed_bytes,
        "sections": removed_sections,
    }
