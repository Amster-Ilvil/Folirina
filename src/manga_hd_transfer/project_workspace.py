from __future__ import annotations

"""Persistent Folirina project workspace.

This module intentionally contains no Qt imports.  A project folder is portable:
all paths owned by the project are stored relative to the project root, while
legacy/external paths remain explicit and are never silently copied on restore.
"""

from dataclasses import dataclass, asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable
import os
import re
import shutil
import tempfile
import uuid
import zipfile

from .io_utils import IMAGE_EXTENSIONS, load_json, save_json
from .models import PagePair

SCHEMA_VERSION = 1
PROJECT_FORMAT = "folirina-project"
PROJECT_FILE = ".folirina-project.json"
SESSION_FILE = "metadata/session.json"
REPLACE_GROUP = "中日替换"


def _now_iso() -> str:
    return datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds")


def _safe_component(value: str, fallback: str = "project") -> str:
    text = re.sub(r'[\\/:*?"<>|\x00-\x1f]+', "_", str(value or "")).strip(" .")
    text = re.sub(r"\s+", " ", text).strip()
    return text[:120] or fallback


@dataclass(frozen=True)
class FolirinaProjectInfo:
    project_id: str
    name: str
    path: str
    created_at: str = ""
    updated_at: str = ""


class ProjectWorkspaceManager:
    """Own one workspace root and at most one active Folirina project."""

    LAYOUT = (
        "inputs/source",
        "inputs/target",
        "output/pages",
        "output/final",
        "exports",
        "metadata",
        "logs",
        "cache",
    )

    def __init__(self, workspace_root: str | Path | None = None):
        default = Path.home() / "Documents" / "Folirina Workspace"
        self.workspace_root = Path(workspace_root).expanduser() if workspace_root else default
        self.active_project: Path | None = None

    @property
    def projects_root(self) -> Path:
        # New projects live in <workspace>/中日替换.
        # Legacy projects directly in the workspace directory and legacy
        # <workspace>/projects/<name> projects remain discoverable in place.
        return self.workspace_root

    @property
    def replace_root(self) -> Path:
        return self.workspace_root / REPLACE_GROUP

    def ensure_replace_root(self) -> Path:
        group = self.replace_root
        if group.is_symlink() or (group.exists() and not group.is_dir()):
            raise ValueError("工作区下的「中日替换」被其他文件或链接占用，请更换工作区位置。")
        if (group / PROJECT_FILE).is_file():
            raise ValueError("工作区下的「中日替换」是一个项目目录，请先将其改名。")
        self.workspace_root.mkdir(parents=True, exist_ok=True)
        group.mkdir(exist_ok=True)
        return group

    def ensure_category_folders(self) -> None:
        """Create the two category folders; never move or delete anything."""
        from .roundtrip_workspace import GROUP as EXTRACT_GROUP
        try:
            self.ensure_replace_root()
        except (ValueError, OSError):
            pass
        extract = self.workspace_root / EXTRACT_GROUP
        try:
            if not extract.is_symlink() and not (extract / PROJECT_FILE).is_file() \
                    and not (extract.exists() and not extract.is_dir()):
                self.workspace_root.mkdir(parents=True, exist_ok=True)
                extract.mkdir(exist_ok=True)
        except OSError:
            pass

    def legacy_replace_projects(self) -> list[Path]:
        """Replace projects still stored in the legacy root or <root>/projects."""
        root = self.workspace_root
        found: list[Path] = []
        for parent in (root, root / "projects"):
            if parent.is_symlink() or not parent.is_dir():
                continue
            try:
                children = sorted(parent.iterdir(), key=lambda p: p.name.casefold())
            except OSError:
                continue
            for folder in children:
                if folder.is_symlink() or not folder.is_dir() or folder.name.startswith("."):
                    continue
                if parent == root and folder.name in {REPLACE_GROUP, "projects", "提取与回贴"}:
                    continue
                if self._read_info(folder) is not None:
                    found.append(folder)
        return found

    def organize_legacy_replace_projects(self, paths: Iterable[str | Path]) -> list[tuple[Path, Path]]:
        """Move confirmed legacy replace projects into <workspace>/中日替换.

        Only folders returned by :meth:`legacy_replace_projects` are eligible.
        Every candidate is validated (ownership, links, processing locks) before
        anything moves; each move is a same-volume rename, so project contents
        and relative paths inside the project stay untouched.
        """
        legacy = {p.resolve() for p in self.legacy_replace_projects()}
        planned: list[Path] = []
        for value in paths:
            candidate = Path(value).expanduser()
            if candidate.is_symlink():
                raise ValueError(f"不能整理链接指向的项目：{candidate}")
            project = candidate.resolve()
            if project not in legacy:
                raise ValueError(f"不是旧位置的中日替换项目：{candidate}")
            owned = self._owned_lifecycle_project(candidate)
            if owned not in planned:
                planned.append(owned)
        if not planned:
            return []
        group = self.ensure_replace_root()
        if group.stat().st_dev != self.workspace_root.stat().st_dev:
            raise ValueError("「中日替换」与工作区不在同一磁盘，未移动任何项目。")
        moved: list[tuple[Path, Path]] = []
        active = self.active_project.resolve() if self.active_project is not None else None
        for project in planned:
            if project.stat().st_dev != group.stat().st_dev:
                raise ValueError(f"项目与「中日替换」不在同一磁盘，未移动：{project.name}")
        for project in planned:
            target = self._unique_project_dir(project.name, ignore=project)
            project.rename(target)
            if active is not None and active == project:
                self.active_project = target
            moved.append((project, target))
        return moved

    def set_workspace_root(self, path: str | Path, *, create: bool = True) -> Path:
        root = Path(path).expanduser().resolve()
        if create:
            root.mkdir(parents=True, exist_ok=True)
        self.workspace_root = root
        if create:
            self.ensure_category_folders()
        if self.active_project is not None:
            try:
                self.active_project.resolve().relative_to(root)
            except (ValueError, OSError):
                self.active_project = None
        return root

    def list_projects(self) -> list[FolirinaProjectInfo]:
        if not self.projects_root.exists():
            return []
        rows: list[FolirinaProjectInfo] = []
        from .workspace_series import folders
        roots = (self.replace_root, self.projects_root, self.projects_root / "projects",
                 *folders(self.replace_root))
        for root in roots:
            if not root.is_dir():
                continue
            for folder in root.iterdir():
                if (folder.is_symlink() or not folder.is_dir()
                        or ".folirina-recovery" in folder.resolve().parts):
                    continue
                info = self._read_info(folder)
                if info is not None:
                    rows.append(info)
        rows.sort(key=lambda row: (row.updated_at, row.name.casefold()), reverse=True)
        return rows

    def create_project(self, name: str) -> FolirinaProjectInfo:
        self.ensure_replace_root()
        display = str(name or "").strip() or "未命名项目"
        target = self._unique_project_dir(display)
        target.mkdir(parents=True)
        self._ensure_layout(target)
        now = _now_iso()
        payload = {
            "schema_version": SCHEMA_VERSION,
            "format": PROJECT_FORMAT,
            "workspace_kind": "replace",
            "project_id": uuid.uuid4().hex,
            "name": display,
            "created_at": now,
            "updated_at": now,
            "active_stage": "workspace",
            "inputs": {"source": "inputs/source", "target": "inputs/target"},
            "output": "output",
        }
        save_json(target / PROJECT_FILE, payload)
        self.active_project = target
        return self._info_from_payload(target, payload)

    def open_project(self, path: str | Path) -> FolirinaProjectInfo:
        project = Path(path).expanduser().resolve()
        info = self._read_info(project)
        if info is None:
            raise ValueError(f"不是有效的 Folirina 项目：{project}")
        self._ensure_layout(project)
        self.active_project = project
        return info

    def import_project_folder(self, path: str | Path, *, copy_into_workspace: bool = True) -> FolirinaProjectInfo:
        source = Path(path).expanduser().resolve()
        info = self._read_info(source)
        if info is None:
            raise ValueError(f"不是有效的 Folirina 项目：{source}")
        if not copy_into_workspace:
            return self.open_project(source)
        try:
            relative = source.relative_to(self.projects_root.resolve())
            if (len(relative.parts) == 1 or (len(relative.parts) == 2
                    and relative.parts[0] in ("projects", REPLACE_GROUP))):
                return self.open_project(source)
        except (ValueError, OSError):
            pass
        try:
            self.projects_root.resolve().relative_to(source)
        except ValueError:
            pass
        else:
            raise ValueError("工作区不能位于待导入项目内部，请选择项目之外的工作区目录。")
        group = self.ensure_replace_root()
        target = self._unique_project_dir(info.name)
        with tempfile.TemporaryDirectory(prefix=".project-import-", dir=group) as td:
            staged = Path(td) / "project"
            shutil.copytree(source, staged, copy_function=shutil.copy2)
            payload = self._project_payload(staged)
            payload["project_id"] = uuid.uuid4().hex
            payload["imported_from_project_id"] = info.project_id
            payload["created_at"] = _now_iso()
            payload["updated_at"] = payload["created_at"]
            save_json(staged / PROJECT_FILE, payload)
            staged.rename(target)
        return self.open_project(target)

    def _owned_lifecycle_project(self, path: str | Path) -> Path:
        candidate = Path(path).expanduser()
        root = self.projects_root.resolve()
        project = candidate.resolve()
        replace_root = root / REPLACE_GROUP
        if candidate.is_symlink() or ((root / "projects").is_symlink() and project.parent == (root / "projects").resolve()) \
                or (replace_root.is_symlink() and project.parent == replace_root.resolve()):
            raise ValueError("不能操作链接指向的项目")
        from .workspace_series import folders
        series = folders(replace_root)
        if project.parent not in (root, root / "projects", replace_root, *series):
            raise ValueError("只能操作当前工作区中的命名项目目录")
        if project in (replace_root, root / "projects"):
            raise ValueError("这是工作区分类目录，不是独立项目")
        if (project / PROJECT_FILE).is_symlink() or self._read_info(project) is None:
            raise ValueError("目标目录不是有效 Folirina 项目")
        from .workspace_guard import _is_stale, _load_lock, _DEFAULT_STALE_SECONDS
        output = project / "output"
        pages = output / "pages"
        if output.is_symlink() or pages.is_symlink():
            raise ValueError("项目输出目录是链接，不能安全操作")
        for folder in pages.iterdir() if pages.is_dir() else ():
            if not folder.is_symlink() and folder.is_dir():
                lock = folder / ".page_processing.lock"
                if lock.is_symlink() or (lock.exists() and not _is_stale(lock, _load_lock(lock), _DEFAULT_STALE_SECONDS)):
                    raise ValueError("项目正在处理页面，请等待任务结束")
        return project

    def rename_project(self,path: str | Path,name: str) -> FolirinaProjectInfo:
        from .workspace_rename import rename_workspace
        project=self._owned_lifecycle_project(path)
        active=self.active_project is not None and self.active_project.resolve()==project
        renamed=rename_workspace(project,name,marker=PROJECT_FILE,
                                 sections=('metadata','output','exports','cache'),
                                 reserved=('projects','提取与回贴',REPLACE_GROUP))
        if active:self.active_project=renamed
        return self._info_from_payload(renamed,self._project_payload(renamed))

    def delete_project(self, path: str | Path) -> Path:
        from .workspace_lifecycle import retire
        project = self._owned_lifecycle_project(path)
        backup = retire(project, recovery_parent=self.ensure_replace_root())
        if self.active_project is not None and self.active_project.resolve() == project:
            self.active_project = None
        return backup

    def reset_processing(self, path: str | Path) -> Path:
        from .workspace_lifecycle import reset_sections
        project = self._owned_lifecycle_project(path)
        cleanup = ("output", "exports", "metadata", "logs", "cache")
        payload = self._project_payload(project)
        payload.update(active_stage="workspace", updated_at=_now_iso())
        return reset_sections(project, cleanup, tuple(p for p in self.LAYOUT if p.split("/")[0] in cleanup),
                              after=lambda: save_json(project / PROJECT_FILE, payload),
                              recovery_parent=self.ensure_replace_root())

    def lossless_copy_default(self, project: str | Path) -> Path:
        """Default destination for a lossless copy: inside the 中日替换 category folder."""
        project = Path(project)
        group = self.ensure_replace_root()
        base = group / f"{project.name}_无损瘦身副本"
        candidate, serial = base, 2
        while candidate.exists() or candidate.is_symlink():
            candidate = group / f"{base.name} {serial}"
            serial += 1
        return candidate

    def export_project_backup(self, destination: str | Path, *, include_cache: bool = False) -> Path:
        """Create a portable project ZIP. Cache is excluded by default."""
        project = self._require_project().resolve()
        target = Path(destination).expanduser()
        if target.suffix.lower() != ".zip":
            target = target.with_suffix(".zip")
        target = target.resolve()
        try:
            target.relative_to(project)
        except ValueError:
            pass
        else:
            raise ValueError("项目备份不能写入项目目录内部")
        target.parent.mkdir(parents=True, exist_ok=True)
        temp = target.with_name(f".{target.name}.tmp-{uuid.uuid4().hex[:8]}")
        if temp.exists():
            temp.unlink()
        try:
            with zipfile.ZipFile(temp, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as archive:
                for path in sorted(project.rglob("*")):
                    if not path.is_file():
                        continue
                    rel = path.relative_to(project)
                    if not include_cache and rel.parts and rel.parts[0] == "cache":
                        continue
                    if any(part.startswith(".output.import-") or part.startswith(".output.old-") for part in rel.parts):
                        continue
                    archive.write(path, arcname=str(Path(project.name) / rel))
            os.replace(temp, target)
        except Exception:
            if temp.exists():
                temp.unlink(missing_ok=True)
            raise
        return target

    def import_project_archive(self, archive_path: str | Path) -> FolirinaProjectInfo:
        """Safely import a Folirina project backup ZIP into the workspace."""
        source = Path(archive_path).expanduser().resolve()
        if not source.is_file():
            raise FileNotFoundError(str(source))
        self.workspace_root.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix="folirina-import-", dir=str(self.workspace_root)) as td:
            temp_root = Path(td)
            with zipfile.ZipFile(source, "r") as archive:
                for info in archive.infolist():
                    name = str(info.filename or "").replace("\\", "/")
                    candidate = (temp_root / name).resolve()
                    try:
                        candidate.relative_to(temp_root.resolve())
                    except ValueError as exc:
                        raise ValueError(f"备份包含不安全路径：{info.filename}") from exc
                archive.extractall(temp_root)
            manifests = list(temp_root.rglob(PROJECT_FILE))
            if len(manifests) != 1:
                raise ValueError("备份中必须且只能包含一个 Folirina 项目")
            project_root = manifests[0].parent
            return self.import_project_folder(project_root, copy_into_workspace=True)

    def audit_project(self) -> dict[str, Any]:
        """Return a lightweight integrity report without loading image pixels."""
        project = self._require_project()
        issues: list[str] = []
        info = self._read_info(project)
        if info is None:
            issues.append("项目清单无效")
        for rel in self.LAYOUT:
            if not (project / rel).exists():
                issues.append(f"缺少目录：{rel}")
        pair_count = 0
        missing_pair_files = 0
        try:
            session = self.load_session()
            pairs = list(session.get("pairs") or [])
            pair_count = len(pairs)
            for pair in pairs:
                for value in (getattr(pair, "source_path", ""), getattr(pair, "target_path", "")):
                    if value and not Path(value).exists():
                        missing_pair_files += 1
            if missing_pair_files:
                issues.append(f"配对记录中有 {missing_pair_files} 个文件路径不存在")
        except Exception as exc:
            issues.append(f"session 读取失败：{exc}")
        output_pages = 0
        page_root = project / "output" / "pages"
        if page_root.exists():
            try:
                output_pages = sum(1 for item in page_root.iterdir() if item.is_dir())
            except OSError as exc:
                issues.append(f"输出目录读取失败：{exc}")
        return {
            "ok": not issues,
            "issues": issues,
            "project": str(project),
            "pair_count": pair_count,
            "output_pages": output_pages,
            "active_stage": self.active_stage(),
        }

    def project_context(self) -> dict[str, str]:
        if self.active_project is None:
            return {}
        info = self._read_info(self.active_project)
        return asdict(info) if info is not None else {}

    def active_stage(self) -> str:
        if self.active_project is None:
            return ""
        try:
            payload = self._project_payload(self.active_project)
        except Exception:
            return ""
        return str(payload.get("active_stage") or "").strip()

    @property
    def source_dir(self) -> Path | None:
        return None if self.active_project is None else self.active_project / "inputs" / "source"

    @property
    def target_dir(self) -> Path | None:
        return None if self.active_project is None else self.active_project / "inputs" / "target"

    @property
    def output_dir(self) -> Path | None:
        return None if self.active_project is None else self.active_project / "output"

    @property
    def export_dir(self) -> Path | None:
        return None if self.active_project is None else self.active_project / "exports"

    def append_input_files(self, kind: str, files) -> tuple[Path, int, list[str]]:
        """Append without replacing existing inputs, preserving published results.

        SOURCE/TARGET identification and all derived caches use page stems.
        Never rename a conflicting page behind the user's back: that could bind
        it to the wrong language counterpart. Staging precedes publication.
        """
        from .roundtrip_workspace import stem_key
        from .roundtrip_detect import sha
        if kind not in {"source", "target"}:
            raise ValueError("输入类型错误。")
        project = self._require_project().resolve()
        destination = project / "inputs" / kind
        if destination.resolve() != destination:
            raise ValueError("项目输入目录不能是指向其他目录的链接。")
        destination.mkdir(parents=True, exist_ok=True)
        existing = {stem_key(p): p for p in destination.iterdir() if p.suffix.casefold() in IMAGE_EXTENSIONS}
        added, skipped = [], []
        with tempfile.TemporaryDirectory(prefix=".images-", dir=destination.parent) as td:
            for source in files:
                source = Path(source).expanduser()
                if (not source.is_file() or source.is_symlink() or source.suffix.casefold() not in IMAGE_EXTENSIONS
                        or source.name.startswith("._")):
                    continue
                key = stem_key(source)
                prior = existing.get(key)
                if prior is not None:
                    if prior.is_symlink() or not prior.is_file() or sha(prior) != sha(source):
                        skipped.append(source.name)
                    continue
                temp = Path(td) / source.name
                shutil.copyfile(source, temp)
                existing[key] = temp
            try:
                for temp in Path(td).iterdir():
                    target = destination / temp.name
                    # Exclusive create: a concurrent writer must never be overwritten.
                    with temp.open("rb") as reader, target.open("xb") as writer:
                        added.append(target)
                        shutil.copyfileobj(reader, writer, 1024 * 1024)
                if added:
                    self.touch(active_stage="pages")
            except Exception:
                for target in added:
                    target.unlink(missing_ok=True)
                raise
        return destination, len(added), skipped

    def import_input_directory(self, kind: str, source_dir: str | Path) -> Path:
        """Copy an input tree into the active portable project.

        The copy is replaced transactionally at directory granularity: data is
        copied to a sibling staging directory first, then swapped in.  Existing
        project input survives if copying fails midway.
        """
        if kind not in {"source", "target"}:
            raise ValueError(f"unsupported input kind: {kind}")
        project = self._require_project()
        source = Path(source_dir).expanduser().resolve()
        if not source.is_dir():
            raise NotADirectoryError(str(source))
        destination = project / "inputs" / kind
        staging = destination.with_name(f".{destination.name}.import-{uuid.uuid4().hex[:8]}")
        backup = destination.with_name(f".{destination.name}.old-{uuid.uuid4().hex[:8]}")
        if staging.exists():
            shutil.rmtree(staging)
        try:
            shutil.copytree(source, staging, copy_function=shutil.copy2)
            if destination.exists():
                os.replace(destination, backup)
            os.replace(staging, destination)
            if backup.exists():
                shutil.rmtree(backup)
        except Exception:
            if staging.exists():
                shutil.rmtree(staging, ignore_errors=True)
            if backup.exists() and not destination.exists():
                os.replace(backup, destination)
            raise
        self.touch(active_stage="pages")
        return destination

    def bind_existing_output(self, source_output: str | Path) -> Path:
        """Copy an existing Folirina output tree into the active project output."""
        project = self._require_project()
        source = Path(source_output).expanduser().resolve()
        if not source.is_dir():
            raise NotADirectoryError(str(source))
        destination = project / "output"
        staging = project / f".output.import-{uuid.uuid4().hex[:8]}"
        backup = project / f".output.old-{uuid.uuid4().hex[:8]}"
        try:
            shutil.copytree(source, staging, copy_function=shutil.copy2)
            if destination.exists():
                os.replace(destination, backup)
            os.replace(staging, destination)
            if backup.exists():
                shutil.rmtree(backup)
        except Exception:
            if staging.exists():
                shutil.rmtree(staging, ignore_errors=True)
            if backup.exists() and not destination.exists():
                os.replace(backup, destination)
            raise
        self._ensure_layout(project)
        self.touch(active_stage="pages")
        return destination

    def save_session(
        self,
        *,
        source_dir: str = "",
        target_dir: str = "",
        output_dir: str = "",
        pairs: Iterable[PagePair] = (),
        selected_index: int = 0,
        page_marks: dict[str, Any] | None = None,
        book_pairing_ready: bool = False,
        restored_processed_only: bool = False,
        config: dict[str, Any] | None = None,
        studio_transfer_route: str = "",
        active_stage: str | None = None,
    ) -> None:
        project = self._require_project()
        pairs = list(pairs)
        index = max(0, min(int(selected_index or 0), max(0,len(pairs)-1)))
        payload = {
            "schema_version": SCHEMA_VERSION,
            "source_dir": self._encode_path(source_dir),
            "target_dir": self._encode_path(target_dir),
            # The project owns its output. A stale caller/legacy session may
            # still point to a free-standing Folirina_Output directory; never
            # persist that path as the destination of a managed project.
            "output_dir": self._encode_path(str(self.output_dir or "")),
            "selected_index": index,
            "selected_target": self._encode_path(pairs[index].target_path) if pairs else {},
            "book_pairing_ready": bool(book_pairing_ready),
            "restored_processed_only": bool(restored_processed_only),
            "page_marks": dict(page_marks or {}),
            "config": dict(config or {}),
            "studio_transfer_route": str(studio_transfer_route or ""),
            "pairs": [self._pair_to_dict(pair) for pair in pairs],
            "saved_at": _now_iso(),
        }
        save_json(project / SESSION_FILE, payload)
        self.touch(active_stage=active_stage)

    def remember_selected_page(self, index: int, pair: PagePair) -> None:
        """Atomically update the cursor, without serializing unrelated GUI state."""
        path = self._require_project() / SESSION_FILE
        if not path.is_file():
            return  # A new project's full session will be written by its owner.
        raw = load_json(path)
        if not isinstance(raw,dict) or raw.get("schema_version") != SCHEMA_VERSION:
            return
        target = self._encode_path(pair.target_path)
        if raw.get("selected_index")==index and raw.get("selected_target")==target:
            return
        if not any(isinstance(entry,dict) and entry.get("target_path")==target
                   for entry in raw.get("pairs",[])):
            return  # Do not attach an unsaved pair to the old session.
        raw.update(selected_index=index, selected_target=target)
        save_json(path,raw)

    def load_session(self) -> dict[str, Any]:
        project = self._require_project()
        path = project / SESSION_FILE
        if not path.exists():
            def populated_dir(value: Path | None) -> str:
                if value is None or not value.is_dir():
                    return ""
                try:
                    return str(value) if any(item.is_file() for item in value.rglob("*")) else ""
                except OSError:
                    return ""

            return {
                "source_dir": populated_dir(self.source_dir),
                "target_dir": populated_dir(self.target_dir),
                "output_dir": str(self.output_dir or ""),
                "pairs": [],
                "selected_index": 0,
                "page_marks": {},
                "config": {},
                "studio_transfer_route": "",
                "book_pairing_ready": False,
                "restored_processed_only": False,
            }
        raw = load_json(path)
        if not isinstance(raw, dict) or int(raw.get("schema_version") or 0) != SCHEMA_VERSION:
            raise ValueError("项目 session.json 版本不受支持")
        old_output = self._decode_path(raw.get("output_dir"))
        managed_output = str(self.output_dir or "")
        pairs = [self._pair_from_dict(row) for row in list(raw.get("pairs") or []) if isinstance(row, dict)]
        index = raw.get("selected_index",0)
        if type(index) is not int:
            index=0
        index=max(0,min(index,max(0,len(pairs)-1)))
        selected_target=self._decode_path(raw.get("selected_target"))
        if selected_target:
            index=next((i for i,pair in enumerate(pairs) if pair.target_path==selected_target),index)
        return {
            "source_dir": self._decode_path(raw.get("source_dir")),
            "target_dir": self._decode_path(raw.get("target_dir")),
            "output_dir": managed_output,
            # Keep a breadcrumb for opt-in migration; NEVER move, overwrite or
            # silently delete pre-existing legacy outputs on project restore.
            "legacy_output_dir": old_output if old_output and Path(old_output).resolve() != Path(managed_output).resolve() else "",
            "pairs": pairs,
            "selected_index": index,
            "page_marks": dict(raw.get("page_marks") or {}),
            "config": dict(raw.get("config") or {}),
            "studio_transfer_route": str(raw.get("studio_transfer_route") or ""),
            "book_pairing_ready": bool(raw.get("book_pairing_ready")),
            "restored_processed_only": bool(raw.get("restored_processed_only")),
        }

    def touch(self, *, active_stage: str | None = None) -> None:
        project = self._require_project()
        payload = self._project_payload(project)
        payload["updated_at"] = _now_iso()
        if active_stage is not None:
            payload["active_stage"] = str(active_stage)
        save_json(project / PROJECT_FILE, payload)

    def project_size_bytes(self) -> int:
        project = self._require_project()
        total = 0
        for path in project.rglob("*"):
            try:
                if path.is_file():
                    total += path.stat().st_size
            except OSError:
                pass
        return total

    def retain_registration_only(self) -> dict:
        from .workspace_cleanup import retain_project_registration
        result = retain_project_registration(self._require_project())
        self._ensure_layout(self._require_project())
        self.touch(active_stage="pages")
        return result

    def storage_report(self) -> dict:
        from .workspace_storage import storage_report
        return storage_report(self._require_project())

    def cache_preview(self) -> dict:
        from .workspace_storage import cache_preview
        return cache_preview(self._require_project())

    def create_lossless_workspace_copy(self, destination: str | Path, *,
                                      deep: bool = False, progress=None, cancel=None) -> dict:
        """Create a validated smaller copy; never edit the active project."""
        from .workspace_lossless_pack import pack_workspace_copy
        return pack_workspace_copy(self._require_project(), destination,
                                   levels=(3, 6) if deep else (3,),
                                   progress=progress, cancel=cancel)

    def clear_project_cache(self) -> int:
        from .workspace_storage import clear_project_cache
        result = clear_project_cache(self._require_project(), dry_run=False)
        self.touch()
        return int(result['bytes_freed'])

    def _require_project(self) -> Path:
        if self.active_project is None:
            raise RuntimeError("当前没有活动工作区项目")
        return self.active_project

    def _project_payload(self, project: Path) -> dict[str, Any]:
        raw = load_json(project / PROJECT_FILE)
        if not isinstance(raw, dict):
            raise ValueError("项目元数据损坏")
        if raw.get("workspace_kind", "replace") != "replace":
            raise ValueError("不能将提取与回贴工作区作为中日替换项目打开。")
        if raw.get("format") != PROJECT_FORMAT or int(raw.get("schema_version") or 0) != SCHEMA_VERSION:
            raise ValueError("项目格式或版本不受支持")
        return dict(raw)

    def _read_info(self, project: Path) -> FolirinaProjectInfo | None:
        try:
            if not project.is_dir() or not (project / PROJECT_FILE).is_file():
                return None
            payload = self._project_payload(project)
            return self._info_from_payload(project, payload)
        except Exception:
            return None

    @staticmethod
    def _info_from_payload(project: Path, payload: dict[str, Any]) -> FolirinaProjectInfo:
        return FolirinaProjectInfo(
            project_id=str(payload.get("project_id") or ""),
            name=str(payload.get("name") or project.name),
            path=str(project),
            created_at=str(payload.get("created_at") or ""),
            updated_at=str(payload.get("updated_at") or ""),
        )

    def _ensure_layout(self, project: Path) -> None:
        for rel in self.LAYOUT:
            (project / rel).mkdir(parents=True, exist_ok=True)

    def _unique_project_dir(self, name: str, *, ignore: Path | None = None) -> Path:
        base = _safe_component(name)
        group = self.replace_root
        ignored = ignore.resolve() if ignore is not None else None
        legacy_root = self.projects_root / "projects"
        reserved = {"提取与回贴", REPLACE_GROUP, "projects"}

        def taken(folder_name: str) -> bool:
            if folder_name in reserved:
                return True
            for parent in (group, self.projects_root, legacy_root):
                candidate = parent / folder_name
                if ignored is not None and candidate == ignored:
                    continue
                if candidate.exists() or candidate.is_symlink():
                    return True
            return False

        target = group / base
        serial = 2
        while taken(target.name):
            target = group / f"{base} {serial}"
            serial += 1
        return target

    def _encode_path(self, value: str | Path | None) -> dict[str, str]:
        text = str(value or "").strip()
        if not text:
            return {}
        path = Path(text).expanduser()
        project = self._require_project()
        try:
            rel = path.resolve().relative_to(project.resolve())
            return {"relative": rel.as_posix()}
        except (OSError, ValueError):
            return {"external": str(path)}

    def _decode_path(self, value: Any) -> str:
        if not isinstance(value, dict):
            return ""
        project = self._require_project()
        relative = str(value.get("relative") or "").strip()
        if relative:
            return str((project / relative).resolve())
        return str(value.get("external") or "")

    def _pair_to_dict(self, pair: PagePair) -> dict[str, Any]:
        return {
            "source_path": self._encode_path(pair.source_path),
            "target_path": self._encode_path(pair.target_path),
            "source_index": int(pair.source_index),
            "target_index": int(pair.target_index),
            "confidence": float(pair.confidence),
            "score": float(pair.score),
            "reasons": list(pair.reasons or []),
        }

    def _pair_from_dict(self, row: dict[str, Any]) -> PagePair:
        return PagePair(
            source_path=self._decode_path(row.get("source_path")),
            target_path=self._decode_path(row.get("target_path")),
            source_index=int(row.get("source_index") or 0),
            target_index=int(row.get("target_index") or 0),
            confidence=float(row.get("confidence") or 0.0),
            score=float(row.get("score") or 0.0),
            reasons=list(row.get("reasons") or []),
        )


__all__ = [
    "SCHEMA_VERSION", "PROJECT_FORMAT", "PROJECT_FILE", "SESSION_FILE",
    "FolirinaProjectInfo", "ProjectWorkspaceManager",
]
