from __future__ import annotations

"""Independent project/workspace home for Folirina Studio."""

from pathlib import Path
import time

from PySide6.QtCore import Qt, QTimer, QObject, Signal, QRunnable, QThreadPool, QSettings
from PySide6.QtGui import QDesktopServices
from PySide6.QtCore import QUrl
from PySide6.QtWidgets import (
    QWidget, QLabel, QPushButton, QVBoxLayout, QHBoxLayout, QGridLayout, QButtonGroup, QStackedWidget,
    QListWidget, QListWidgetItem, QLineEdit, QFileDialog, QMessageBox, QInputDialog,
    QComboBox, QCheckBox,
)

from .gui_components import Card
from .gui_dialogs import confirm_action
from .studio_state import TEXT_LAYER_REPLACE
from . import roundtrip_workspace as ws
from .project_workspace import REPLACE_GROUP
from . import workspace_series as series

SORT_RECENT = "最近更新"
SORT_NAME = "名称"
LEGACY_ROOT_TAG = "旧位置（工作区根目录）"
LEGACY_PROJECTS_TAG = "旧位置（projects）"


def _stamp_from_mtime(path: Path) -> str:
    try:
        return time.strftime("%Y-%m-%d %H:%M", time.localtime(path.stat().st_mtime))
    except OSError:
        return ""


def project_location_tag(path: Path, workspace_root: Path, *, extract: bool) -> str:
    """Short storage-location tag shared by both workspace tabs."""
    path = Path(path)
    root = Path(workspace_root)
    parent = path.parent
    group = ws.GROUP if extract else REPLACE_GROUP
    if parent == root / group:
        return f"{group}/"
    if parent.parent == root / group and (parent / series.MARKER).is_file():
        return f"{group}/{parent.name}/"
    if parent == root:
        return LEGACY_ROOT_TAG
    if not extract and parent == root / "projects":
        return LEGACY_PROJECTS_TAG
    return f"外部位置：{parent}"


def format_project_row(name: str, stamp: str, location: str, *, active: bool = False) -> str:
    """Two-line row: project name, then updated time and location tag."""
    marker = "● " if active else ""
    detail = " · ".join(part for part in (stamp, location) if part)
    return f"{marker}{name}\n{detail}" if detail else f"{marker}{name}"


def filter_and_sort_rows(rows: list[dict], query: str, sort_mode: str) -> list[dict]:
    """rows: dicts with name, stamp (sortable string) and order (original index)."""
    text = str(query or "").strip().casefold()
    kept = [row for row in rows if not text or text in str(row["name"]).casefold()]
    if sort_mode == SORT_NAME:
        kept.sort(key=lambda row: str(row["name"]).casefold())
    else:
        kept.sort(key=lambda row: (str(row["stamp"]), -row["order"]), reverse=True)
    return kept


_IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tif", ".tiff"}


def _human_bytes(value: int) -> str:
    size = float(max(0, int(value)))
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if size < 1024.0 or unit == "TB":
            return f"{size:.0f} {unit}" if unit == "B" else f"{size:.1f} {unit}"
        size /= 1024.0
    return f"{size:.1f} TB"


def _count_images(root: Path | None) -> int:
    if root is None or not root.exists():
        return 0
    count = 0
    try:
        for path in root.rglob("*"):
            if path.is_file() and path.suffix.lower() in _IMAGE_EXTS:
                count += 1
    except OSError:
        pass
    return count


class _StatsSignals(QObject):
    ready = Signal(object)


class _StatsTask(QRunnable):
    """Snapshot paths only; never access a QWidget or mutable manager in a worker."""

    def __init__(self, key, source, target, output, include_size):
        super().__init__()
        self.key, self.source, self.target = key, source, target
        self.output, self.include_size = output, include_size
        self.signals = _StatsSignals()

    def run(self):
        result = {"key": self.key, "source": _count_images(self.source),
                  "target": _count_images(self.target), "pages": 0}
        try:
            pages = self.output / "pages" if self.output else None
            if pages is not None and pages.exists():
                result["pages"] = sum(p.is_dir() for p in pages.iterdir())
            if self.include_size:
                result["size"] = _human_bytes(sum(
                    p.stat().st_size for p in Path(self.key).rglob("*") if p.is_file()))
        except OSError:
            result["size"] = "—"
        self.signals.ready.emit(result)


class WorkspacePage(QWidget):
    """Project-oriented entry surface inspired by Novel Formatter's workspace.

    It owns no processing state.  The window/controller remains the composition
    root, while the non-Qt ProjectWorkspaceManager owns durable project folders.
    """

    def __init__(self, window: "StudioWindow"):
        super().__init__()
        self.window = window
        self._size_cache: dict[str, str] = {}
        self._stats_cache = {}
        self._stats_tasks = {}
        self._stats_size_pending = set()
        self._refresh_include_size = False
        self._selected_paths: dict[bool, Path | None] = {False: None, True: None}
        self._refresh_timer = QTimer(self)
        self._refresh_timer.setSingleShot(True)
        self._refresh_timer.setInterval(120)
        self._refresh_timer.timeout.connect(self._refresh_now)
        root = QVBoxLayout(self)
        root.setContentsMargins(18, 18, 18, 18)
        root.setSpacing(12)

        hero = Card("工作区", "选择项目类型，双击项目继续工作。")
        root_row = QHBoxLayout(); root_row.setSpacing(8)
        self.root_edit = QLineEdit(); self.root_edit.setReadOnly(True)
        self.root_edit.setPlaceholderText("Folirina Workspace")
        self.root_pick = QPushButton("选择位置…"); self.root_pick.setObjectName("softPrimary")
        self.root_open = QPushButton("打开存放位置")
        root_row.addWidget(QLabel("存放位置")); root_row.addWidget(self.root_edit, 1); root_row.addWidget(self.root_pick); root_row.addWidget(self.root_open)
        hero.layout.addLayout(root_row)
        self.root_pick.clicked.connect(self.window.workspace_choose_root)
        self.root_open.clicked.connect(self._open_workspace_root)
        kind_row = QHBoxLayout()
        self.kind_group = QButtonGroup(self)
        for index, caption in enumerate(("中日替换", "提取与回贴")):
            button = QPushButton(caption)
            button.setCheckable(True)
            self.kind_group.addButton(button, index)
            kind_row.addWidget(button)
        kind_row.addStretch(1)
        self.remember_last_chk = QCheckBox("记忆上次打开的项目")
        self.remember_last_chk.setToolTip("开启后，下次启动会自动恢复上次打开的项目，可直接进入替换工作台或提取与回贴继续操作。")
        self.remember_last_chk.setChecked(bool(self.window.workspace_remember_last()))
        self.remember_last_chk.toggled.connect(self.window.workspace_set_remember_last)
        kind_row.addWidget(self.remember_last_chk)
        hero.layout.addLayout(kind_row)
        root.addWidget(hero)
        self.project_stack = QStackedWidget()
        root.addWidget(self.project_stack, 1)
        restored_extract = getattr(self.window, "_last_restored_extract_project", None)
        if restored_extract is not None:
            self._extract_path = restored_extract
            self._selected_paths[True] = restored_extract
            btn = self.kind_group.button(1)
            if btn is not None:
                btn.setChecked(True)
            self.project_stack.setCurrentIndex(1)
        replace_tab = QWidget()
        self.project_stack.addWidget(replace_tab)
        root = QVBoxLayout(replace_tab)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(12)

        upper = QHBoxLayout(); upper.setSpacing(12)

        projects = Card("中日替换项目", "双击项目打开。")
        action = QHBoxLayout(); action.setSpacing(8)
        self.create_btn = QPushButton("新建项目"); self.create_btn.setObjectName("primary")
        self.refresh_btn = QPushButton("刷新")
        self.rename_btn = QPushButton("项目改名并适配…")
        self.rename_btn.setToolTip("修改项目名称和目录，同步更新复核记录与本机项目路径。")
        action.addWidget(self.create_btn); action.addStretch(1)
        projects.layout.addLayout(action)
        projects.layout.addLayout(self._build_filter_row(False))
        self.project_list = QListWidget(); self.project_list.setMinimumHeight(210)
        projects.layout.addWidget(self.project_list, 1)
        self.create_btn.clicked.connect(self.window.workspace_create_project)
        self.refresh_btn.clicked.connect(lambda: self.refresh(include_size=True))
        self.rename_btn.clicked.connect(lambda: self._rename_selected(False))
        self.project_list.itemDoubleClicked.connect(self._open_selected_project)
        upper.addWidget(projects, 3)

        current = Card("当前项目")
        self.project_name = QLabel("未选择项目"); self.project_name.setObjectName("sectionTitle")
        self.project_path = QLabel("创建或打开项目后，输入和输出会固定在项目目录中。")
        self.project_path.setObjectName("quiet"); self.project_path.setWordWrap(True); self.project_path.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        self.project_stats = QLabel(""); self.project_stats.setObjectName("quiet"); self.project_stats.setWordWrap(True)
        self.resume_btn = QPushButton("继续上次工作")
        self.resume_btn.setObjectName("primary")
        current.layout.addWidget(self.project_name); current.layout.addWidget(self.project_path); current.layout.addWidget(self.project_stats); current.layout.addWidget(self.resume_btn)
        tool_grid = QGridLayout(); tool_grid.setHorizontalSpacing(8); tool_grid.setVerticalSpacing(8)
        self.open_project_btn = QPushButton("项目目录")
        self.backup_btn = QPushButton("备份项目…")
        self.audit_btn = QPushButton("检查项目")
        self.storage_btn = QPushButton("空间占用分析")
        self.compact_btn = QPushButton("就地合并重复产物")
        self.compact_btn.setToolTip("让内容完全相同的逐页成品、镜像和历史备份共享磁盘空间，原路径和内容照常可用。")
        self.lossless_pack_btn = QPushButton("创建无损瘦身副本…")
        self.lossless_pack_btn.setToolTip("原项目不变；全目录 PNG 无损重压缩、复核校验后创建独立项目。需额外磁盘空间。")
        self.clear_cache_btn = QPushButton("清理项目缓存")
        self.registration_only_btn = QPushButton("仅保留配准图片")
        self.registration_only_btn.setToolTip("保留中日输入图片、配对和配准信息；删除处理结果、人工修改、检测缓存、导出和历史备份。")
        self.reset_btn = QPushButton("恢复未处理")
        self.delete_btn = QPushButton("删除项目")
        self.delete_btn.setObjectName("danger")
        for index, button in enumerate((self.open_project_btn, self.rename_btn, self.refresh_btn,
                                        self.backup_btn, self.audit_btn, self.storage_btn)):
            tool_grid.addWidget(button, index // 2, index % 2)
        current.layout.addWidget(QLabel("项目操作"))
        current.layout.addLayout(tool_grid)
        self.readapt_btn = QPushButton("重新适配项目路径")
        self.readapt_btn.clicked.connect(lambda: self._rename_selected(False, readapt_only=True))
        current.layout.addWidget(self.readapt_btn)
        storage_label = QLabel("空间管理"); storage_label.setObjectName("quiet")
        current.layout.addWidget(storage_label)
        storage_grid = QGridLayout(); storage_grid.setSpacing(8)
        for index, button in enumerate((self.lossless_pack_btn, self.compact_btn,
                                        self.clear_cache_btn, self.registration_only_btn)):
            storage_grid.addWidget(button, index // 2, index % 2)
        current.layout.addLayout(storage_grid)
        self._style_action_buttons((self.open_project_btn, self.rename_btn, self.refresh_btn,
                                    self.backup_btn, self.audit_btn, self.storage_btn,
                                    self.lossless_pack_btn, self.compact_btn, self.clear_cache_btn,
                                    self.registration_only_btn))
        lifecycle = QHBoxLayout(); lifecycle.setSpacing(8)
        lifecycle_label = QLabel("恢复与删除"); lifecycle_label.setObjectName("quiet")
        lifecycle.addWidget(lifecycle_label); lifecycle.addStretch(1)
        lifecycle.addWidget(self.reset_btn); lifecycle.addWidget(self.delete_btn)
        current.layout.addSpacing(6)
        current.layout.addLayout(lifecycle)
        self.resume_btn.clicked.connect(self._resume_active_stage)
        self.open_project_btn.clicked.connect(self._open_active_project)
        self.backup_btn.clicked.connect(self.window.workspace_export_backup)
        self.audit_btn.clicked.connect(self.window.workspace_audit_active)
        self.storage_btn.clicked.connect(self.window.workspace_analyze_storage)
        self.compact_btn.clicked.connect(self.window.workspace_compact_artifacts)
        self.lossless_pack_btn.clicked.connect(self.window.workspace_pack_lossless)
        self.clear_cache_btn.clicked.connect(self.window.workspace_clear_cache)
        self.registration_only_btn.clicked.connect(self.window.workspace_retain_registration)
        self.delete_btn.clicked.connect(lambda: self.window.workspace_delete_active(self._lifecycle_path(False)))
        self.reset_btn.clicked.connect(lambda: self.window.workspace_reset_processing(self._lifecycle_path(False)))
        self.project_list.currentItemChanged.connect(lambda current, *_: (self._remember_selection(False, current), self._set_lifecycle_buttons()))
        upper.addWidget(current, 2)
        root.addLayout(upper, 1)

        flow = Card("项目流程", "工作区只负责项目生命周期；页面配对、模型设置、替换算法和出版输出仍保持原有独立功能页。")
        flow_grid = QGridLayout(); flow_grid.setHorizontalSpacing(8); flow_grid.setVerticalSpacing(8)
        self.source_status = QLabel("旧中文版：未导入"); self.source_status.setObjectName("quiet")
        self.target_status = QLabel("高清日文版：未导入"); self.target_status.setObjectName("quiet")
        self.output_status = QLabel("处理结果：0 页"); self.output_status.setObjectName("quiet")
        self.import_source_btn = QPushButton("中文文件夹…")
        self.import_target_btn = QPushButton("日文文件夹…")
        self.pages_btn = QPushButton("进入页面管理 →"); self.pages_btn.setObjectName("softPrimary")
        self.workbench_btn = QPushButton("进入替换工作台 →")
        self.export_btn = QPushButton("进入出版输出 →")
        self.text_layer_btn = QPushButton("中日文字图层替换 →")
        self.text_layer_btn.setToolTip("复用当前项目的已配准页面；无需重新选择或上传两套图。")
        flow_grid.addWidget(self.source_status, 0, 0); flow_grid.addWidget(self.import_source_btn, 0, 1)
        flow_grid.addWidget(self.target_status, 1, 0); flow_grid.addWidget(self.import_target_btn, 1, 1)
        flow_grid.addWidget(self.output_status, 2, 0)
        self.next_step_label = QLabel("下一步"); self.next_step_label.setObjectName("quiet")
        flow_grid.addWidget(self.next_step_label, 3, 0)
        flow_grid.addWidget(self.pages_btn, 3, 1, 1, 2)
        other_steps = QHBoxLayout(); other_steps.setSpacing(8)
        other_label = QLabel("其他步骤"); other_label.setObjectName("quiet")
        other_steps.addWidget(other_label)
        for button in (self.workbench_btn, self.export_btn, self.text_layer_btn):
            other_steps.addWidget(button, 1)
        flow_grid.addLayout(other_steps, 4, 0, 1, 3)
        self._stage_buttons = {"project": self.pages_btn, "workbench": self.workbench_btn,
                               "export": self.export_btn, TEXT_LAYER_REPLACE: self.text_layer_btn}
        self.source_file_btn = QPushButton("中文单张…")
        self.target_file_btn = QPushButton("日文单张…")
        self.source_file_btn.clicked.connect(lambda: self.window.workspace_import_input("source", single=True))
        self.target_file_btn.clicked.connect(lambda: self.window.workspace_import_input("target", single=True))
        flow_grid.addWidget(self.source_file_btn, 0, 2)
        flow_grid.addWidget(self.target_file_btn, 1, 2)
        flow_grid.setColumnStretch(0, 1); flow_grid.setColumnStretch(1, 1)
        flow.layout.addLayout(flow_grid)
        self.import_source_btn.clicked.connect(lambda: self.window.workspace_import_input("source"))
        self.import_target_btn.clicked.connect(lambda: self.window.workspace_import_input("target"))
        self.pages_btn.clicked.connect(lambda: self.window.show_page_key("project"))
        self.workbench_btn.clicked.connect(lambda: self.window.show_page_key("workbench"))
        self.export_btn.clicked.connect(lambda: self.window.show_page_key("export"))
        self.text_layer_btn.clicked.connect(lambda: self.window.open_text_layer_replace(whole_book=True))
        root.addWidget(flow)
        flow.hide()
        self.next_btn = QPushButton("进入下一步")
        self.next_btn.setObjectName("softPrimary")
        self.next_btn.clicked.connect(lambda: flow.setVisible(not flow.isVisible()))
        current.layout.addWidget(self.next_btn)
        root.addStretch(0)
        self._build_extract_tab()
        self.kind_group.idClicked.connect(self.set_kind)
        self.set_kind(0)

    def set_kind(self, index):
        self.kind_group.button(index).setChecked(True)
        self.project_stack.setCurrentIndex(index)
        for i, button in enumerate(self.kind_group.buttons()):
            button.setObjectName("primary" if index == i else "softPrimary")
            button.style().unpolish(button)
            button.style().polish(button)
        self.refresh()

    def _build_extract_tab(self):
        page = QWidget()
        self.project_stack.addWidget(page)
        layout = QHBoxLayout(page)
        layout.setContentsMargins(0, 0, 0, 0)
        projects = Card("提取与回贴项目", "双击项目继续工作。")
        actions = QHBoxLayout()
        self.rt_new_btn = QPushButton("新建项目")
        self.rt_new_btn.setObjectName("primary")
        self.rt_refresh_btn = QPushButton("刷新")
        self.rt_rename_btn = QPushButton("项目改名并适配…")
        self.rt_rename_btn.setToolTip("修改所选项目的名称及目录，不丢失已处理页面。")
        actions.addWidget(self.rt_new_btn)
        actions.addStretch(1)
        projects.layout.addLayout(actions)
        projects.layout.addLayout(self._build_filter_row(True))
        self.rt_list = QListWidget()
        projects.layout.addWidget(self.rt_list, 1)
        layout.addWidget(projects, 3)
        current = Card("提取与回贴 · 当前项目")
        self.rt_name = QLabel()
        self.rt_name.setObjectName("sectionTitle")
        self.rt_name.setWordWrap(True)
        current.layout.addWidget(self.rt_name)
        self.rt_path = QLabel()
        self.rt_path.setObjectName("quiet")
        self.rt_path.setWordWrap(True)
        self.rt_path.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        current.layout.addWidget(self.rt_path)
        self.rt_stats = QLabel()
        self.rt_stats.setWordWrap(True)
        current.layout.addWidget(self.rt_stats)
        self.rt_enter_btn = QPushButton("继续上次工作")
        self.rt_enter_btn.setObjectName("primary")
        current.layout.addWidget(self.rt_enter_btn)
        self.rt_next_btn = QPushButton("进入下一步")
        self.rt_next_btn.setObjectName("softPrimary")
        current.layout.addWidget(self.rt_next_btn)
        self.rt_dir_btn = QPushButton("打开项目目录")
        current.layout.addWidget(QLabel("项目操作"))
        rt_tools = QGridLayout(); rt_tools.setSpacing(8)
        for index, button in enumerate((self.rt_dir_btn, self.rt_rename_btn, self.rt_refresh_btn)):
            rt_tools.addWidget(button, index // 2, index % 2)
        current.layout.addLayout(rt_tools)
        self.rt_readapt_btn = QPushButton("重新适配项目路径")
        self.rt_readapt_btn.clicked.connect(lambda: self._rename_selected(True, readapt_only=True))
        current.layout.addWidget(self.rt_readapt_btn)
        manage = QHBoxLayout()
        current.layout.addWidget(QLabel("恢复与删除"))
        self.rt_reset_btn = QPushButton("恢复未处理")
        self.rt_cache_btn = QPushButton("清理预览与缓存…")
        rt_tools.addWidget(self.rt_cache_btn, 1, 1)
        self._style_action_buttons((self.rt_dir_btn, self.rt_rename_btn,
                                    self.rt_refresh_btn, self.rt_cache_btn))
        self.rt_cache_btn.clicked.connect(self._clean_extract_cache)
        self.rt_delete_btn = QPushButton("删除项目")
        self.rt_delete_btn.setObjectName("danger")
        manage.addWidget(self.rt_reset_btn); manage.addWidget(self.rt_delete_btn)
        current.layout.addLayout(manage)
        self.rt_reset_btn.clicked.connect(lambda: self._manage_extract(False))
        self.rt_delete_btn.clicked.connect(lambda: self._manage_extract(True))
        self.rt_list.currentItemChanged.connect(lambda current, *_: (self._remember_selection(True, current), self._extract_selection_changed()))
        current.layout.addStretch(1)
        layout.addWidget(current, 2)
        self.rt_enter_btn.clicked.connect(
            lambda: self._extract_action("open_portable_workspace", self._lifecycle_path(True)))
        self.rt_next_btn.clicked.connect(
            lambda: self._extract_action("open_portable_workspace", self._lifecycle_path(True)))
        self.rt_new_btn.clicked.connect(lambda: self._extract_action("new_workspace"))
        self.rt_dir_btn.clicked.connect(self._open_extract_folder)
        self.rt_refresh_btn.clicked.connect(lambda: self.refresh())
        self.rt_rename_btn.clicked.connect(lambda: self._rename_selected(True))
        self.rt_list.itemDoubleClicked.connect(
            lambda item: self._extract_action("open_portable_workspace", item.data(Qt.ItemDataRole.UserRole)))

    @staticmethod
    def _style_action_buttons(buttons):
        for button in buttons:
            button.setMinimumHeight(34)
            button.setObjectName("compactAction")

    def _lifecycle_path(self, extract):
        widget = self.rt_list if extract else self.project_list
        item = widget.currentItem()
        if item and item.data(Qt.ItemDataRole.UserRole):
            return Path(item.data(Qt.ItemDataRole.UserRole))
        remembered = self._selected_paths.get(bool(extract))
        if remembered is not None and remembered.exists():
            # A search filter may hide the selected row; keep acting on it only
            # while it is still listed.
            return remembered if self._is_listed(extract, remembered) else None
        return getattr(self, "_extract_path", None) if extract else self.window.project_workspace_manager.active_project

    def _is_listed(self, extract, path):
        widget = self.rt_list if extract else self.project_list
        for i in range(widget.count()):
            value = widget.item(i).data(Qt.ItemDataRole.UserRole)
            if value and Path(value) == Path(path):
                return True
        # Hidden by the current filter: it is still a known project if it matches the query-less list.
        return Path(path).exists() and self._matches_filter(extract, Path(path).name) is False

    def _matches_filter(self, extract, name):
        edit = self.rt_search_edit if extract else self.search_edit
        text = edit.text().strip().casefold()
        return not text or text in str(name).casefold()

    def _remember_selection(self, extract, current):
        if current is not None and current.data(Qt.ItemDataRole.UserRole):
            self._selected_paths[bool(extract)] = Path(current.data(Qt.ItemDataRole.UserRole))

    def _build_filter_row(self, extract):
        layout = QVBoxLayout()
        layout.setSpacing(8)
        row = QHBoxLayout(); row.setSpacing(8)
        search = QLineEdit()
        search.setPlaceholderText("搜索项目名称…")
        search.setClearButtonEnabled(True)
        sort = QComboBox()
        sort.addItems([SORT_RECENT, SORT_NAME])
        sort.setToolTip("项目排序")
        row.addWidget(search, 1); row.addWidget(sort)
        layout.addLayout(row)
        series_row = QHBoxLayout(); series_row.setSpacing(8)
        series_row.addWidget(QLabel("系列"))
        series_box = QComboBox()
        series_box.setMinimumWidth(110)
        series_box.addItem("全部系列", "")
        series_row.addWidget(series_box, 1)
        for caption, operation in (("新建系列", "create"), ("系列改名", "rename"), ("移入系列", "move")):
            button = QPushButton(caption)
            button.clicked.connect(lambda _=False, e=extract, op=operation: self._manage_series(e, op))
            series_row.addWidget(button)
        layout.addLayout(series_row)
        if extract:
            self.rt_search_edit, self.rt_sort_combo = search, sort
            self.rt_series_box = series_box
        else:
            self.search_edit, self.sort_combo = search, sort
            self.series_box = series_box
        series_box.currentIndexChanged.connect(lambda *_: self.refresh())
        search.textChanged.connect(lambda *_: self.refresh())
        sort.currentIndexChanged.connect(lambda *_: self.refresh())
        return layout

    def _series_group(self, extract):
        manager = self.window.project_workspace_manager
        return manager.workspace_root / (ws.GROUP if extract else REPLACE_GROUP)

    def _refresh_series_box(self, extract):
        box = self.rt_series_box if extract else self.series_box
        previous = box.currentData() or ""
        box.blockSignals(True)
        box.clear()
        box.addItem("全部系列", "")
        for folder in series.folders(self._series_group(extract)):
            box.addItem(folder.name, str(folder))
        index = box.findData(previous)
        box.setCurrentIndex(max(0, index))
        box.blockSignals(False)

    def _series_visible(self, extract, path):
        box = self.rt_series_box if extract else self.series_box
        selected = box.currentData()
        return not selected or Path(path).parent == Path(selected)

    def _manage_series(self, extract, operation):
        if self.window._busy_running():
            self.window.statusBar().showMessage("请等待当前任务完成。", 5000)
            return
        group = self._series_group(extract)
        box = self.rt_series_box if extract else self.series_box
        pane = self.window.loaded_page("roundtrip")
        if pane and (pane.clean_repair_active() or not pane._can_navigate_pages()):
            self.window.statusBar().showMessage("请先完成当前编辑。", 5000)
            return
        try:
            if operation == "create":
                name, ok = QInputDialog.getText(self, "新建系列", "系列名称")
                if not ok or not name.strip():
                    return
                folder = series.create(group, name)
                self._refresh_series_box(extract)
                box.setCurrentIndex(box.findData(str(folder)))
                self.refresh()
                return
            folders = series.folders(group)
            if not folders:
                self.window.statusBar().showMessage("请先新建系列。", 5000)
                return
            if operation == "rename":
                folder = Path(box.currentData()) if box.currentData() else None
                if folder is None:
                    name, ok = QInputDialog.getItem(self, "系列改名", "选择系列", [p.name for p in folders], editable=False)
                    if not ok:
                        return
                    folder = next(p for p in folders if p.name == name)
                name, ok = QInputDialog.getText(self, "系列改名", "新名称", text=folder.name)
                if not ok or not name.strip():
                    return
                affected = ([p for p in ws.list_projects(self.window.project_workspace_manager.workspace_root)
                             if p.parent == folder] if extract else
                            [Path(info.path) for info in self.window.project_workspace_manager.list_projects()
                             if Path(info.path).parent == folder])
                target = group / series._safe_component(name)
                moves = [(p, target / p.name) for p in affected]
                action = lambda: series.rename(group, folder, name)
            else:
                listing = self.rt_list if extract else self.project_list
                item = listing.currentItem()
                value = item.data(Qt.ItemDataRole.UserRole) if item else None
                if not value:
                    self.window.statusBar().showMessage("请先选择要移入系列的项目。", 5000)
                    return
                project = Path(value)
                name, ok = QInputDialog.getItem(self, "移入系列", "目标系列", [p.name for p in folders], editable=False)
                if not ok:
                    return
                folder = next(p for p in folders if p.name == name)
                project = project.resolve()
                if project.parent == folder:
                    return
                target = folder / project.name
                if target.exists():
                    raise ValueError("系列内已有同名项目。")
                if extract:
                    ws.require_manifest(project)
                    if project.parent not in (group, self.window.project_workspace_manager.workspace_root, *folders):
                        raise ValueError("请选择工作区内的项目。")
                else:
                    self.window.project_workspace_manager._owned_lifecycle_project(project)
                moves = [(project, target)]
                action = lambda: project.rename(target)
            manager = self.window.project_workspace_manager
            active = manager.active_project
            remap = {old.resolve(): new for old, new in moves}
            parked = pane._standalone[0] if pane and pane._standalone else None
            if parked and Path(parked).resolve() in remap:
                raise ValueError("请先打开该提取与回贴项目，再整理系列。")
            direct_path = (pane.dest.resolve() if pane and pane._project_context is None and pane.dest else None)
            direct = direct_path in remap
            if active and active.resolve() in remap:
                self.window._save_workspace_session(strict=True)
            if direct:
                pane._remember_current_page()
                pane.reset_standalone()
            try:
                action()
            except Exception:
                if direct:
                    pane.open_portable_workspace(direct_path)
                raise
            for old, new in moves:
                self._rename_recent(old, new)
            if active and active.resolve() in remap:
                manager.active_project = remap[active.resolve()]
                self.window._workspace_settings().setValue("workspace/active_project", str(manager.active_project))
                self.window._apply_workspace_session(manager.load_session())
            if direct:
                pane.open_portable_workspace(remap[direct_path])
            self._refresh_series_box(extract)
            self.refresh()
        except (OSError, ValueError, RuntimeError) as exc:
            QMessageBox.warning(self, "系列操作失败", str(exc))

    def _highlight_next_step(self, stage: str, enabled: bool):
        key = {
            "": "project", "workspace": "project", "pages": "project", "project": "project",
            "models": "project", "workbench": "workbench", "export": "export", "settings": "project",
            TEXT_LAYER_REPLACE: TEXT_LAYER_REPLACE,
        }.get(stage, "project")
        target = self._stage_buttons.get(key, self.pages_btn)
        for button in self._stage_buttons.values():
            name = "primary" if (enabled and button is target) else "softPrimary"
            if button.objectName() != name:
                button.setObjectName(name)
                button.style().unpolish(button)
                button.style().polish(button)
        labels = {"project": "页面管理", "workbench": "替换工作台", "export": "出版输出",
                  TEXT_LAYER_REPLACE: "中日文字图层替换"}
        self.next_step_label.setText(f"下一步 · {labels.get(key, '页面管理')}" if enabled else "下一步")

    def _set_lifecycle_buttons(self):
        if not hasattr(self, "rt_reset_btn"):
            return
        for extract, buttons in ((True, (self.rt_reset_btn, self.rt_delete_btn, self.rt_cache_btn,self.rt_rename_btn)),
                                 (False, (self.reset_btn, self.delete_btn,self.rename_btn))):
            path = self._lifecycle_path(extract)
            for button in buttons:
                button.setEnabled(bool(path))

    @staticmethod
    def _rename_recent(old,new):
        """Adjust both durable lists, including a closed portable project."""
        settings=QSettings("Folirina","TextRoundtrip")
        def remap(value):
            if not isinstance(value,str) or not value:return value
            return str(new) if Path(value).expanduser().resolve()==old or Path(value).expanduser()==old else value
        previous=str(settings.value("destination","") or "")
        if previous:settings.setValue("destination",remap(previous))
        recent=settings.value("recent_workspaces",[],type=list)
        settings.setValue("recent_workspaces",list(dict.fromkeys(remap(v) for v in recent if isinstance(v,str) and v))[:20])
        settings.sync()
        settings=QSettings("Folirina","Folirina")
        previous=str(settings.value("workspace/active_project","") or "")
        if previous:settings.setValue("workspace/active_project",remap(previous))
        settings.sync()

    def _rename_selected(self,extract, *, readapt_only=False):
        path=self._lifecycle_path(extract)
        if not path:return
        manager=self.window.project_workspace_manager
        pane=self.window.loaded_page("roundtrip")
        def ready():
            if (self.window._busy_running() or
                    (pane is not None and (pane.clean_repair_active() or not pane._can_navigate_pages()))):
                self.window.statusBar().showMessage("等待当前保存或处理完成后再改名。",5000)
                return False
            return True
        if not ready():return
        try:
            old=Path(path).resolve()
            from .project_workspace import PROJECT_FILE
            from .io_utils import load_json
            name=str(load_json(old/(ws.MARKER if extract else PROJECT_FILE)).get("name") or old.name)
        except (OSError,ValueError,AttributeError) as exc:
            QMessageBox.warning(self,"项目改名失败",str(exc));return
        if readapt_only:
            new_name,ok=path.name,True
        else:
            new_name,ok=QInputDialog.getText(self,"项目改名并适配","新名称（同步更新目录和项目记录）",text=name)
        if not ok or not ready():return
        try:
            if extract:
                direct=pane is not None and pane._project_context is None and pane.dest==old
                parked=pane is not None and pane._project_context is not None and bool(pane._standalone and pane._standalone[0]==old)
                if direct:pane._remember_current_page()
                new=ws.rename_project(manager.workspace_root,path,new_name)
                self._rename_recent(old,new)
                if direct and str(old)!=str(new):
                    pane.open_portable_workspace(new)
                elif parked and str(old)!=str(new):
                    # This stand-alone project is cached while paired review is
                    # active. Rebase the parked rows, not the current paired view.
                    from .workspace_rename import rebase
                    from .roundtrip_clean_preview import ui_signature
                    _,rows,index=pane._standalone
                    drop={"clean_state","clean_signature","_translation_brush_preview",
                          "_styled_ink_preview","_visible_layout_boxes"}
                    updated=rebase({k:{field:value for field,value in row.items() if field not in drop}
                                    for k,row in rows.items()},old,new,existing_only=False)
                    for key,row in updated.items():
                        # A parked project may have edits whose result hasn't
                        # been applied yet. Do not mark an older PNG current.
                        old_row=rows[key]
                        if (row.get("direct_output")
                                and old_row.get("direct_output_signature")==ui_signature(old_row)):
                            row["direct_output_signature"]=ui_signature(row)
                    pane._standalone=(new,updated,index)
            else:
                active=manager.active_project is not None and manager.active_project.resolve()==old
                if active:self.window._save_workspace_session(strict=True)
                info=manager.rename_project(path,new_name)
                new=Path(info.path)
                self._rename_recent(old,new)
                if active:
                    self.window._workspace_settings().setValue("workspace/active_project",str(new))
                    self.window._apply_workspace_session(manager.load_session())
                    self.window._refresh_after_project_switch()
            self._size_cache.pop(str(old),None)
            self._stats_cache.pop(str(old),None)
            self.refresh()
            widget=self.rt_list if extract else self.project_list
            for i in range(widget.count()):
                item=widget.item(i)
                if item.data(Qt.ItemDataRole.UserRole)==str(new):
                    widget.setCurrentItem(item)
                    widget.scrollToItem(item)
                    break
            self.window.statusBar().showMessage(f"项目已改名：{new.name}。双击可继续工作。",6000)
        except (ValueError,OSError,RuntimeError,KeyError,TypeError) as exc:
            self.refresh()
            QMessageBox.warning(self,"项目改名失败",str(exc))

    def _manage_extract(self, delete, *, path=None, parent=None):
        path = Path(path) if path is not None else self._lifecycle_path(True)
        if not path:
            return
        parent = parent or self
        pane = self.window.loaded_page("roundtrip")
        def ready():
            if pane is not None and pane.clean_repair_active():
                self.window.statusBar().showMessage("请先点「确认修复」，再管理工作区。", 5000)
                return False
            if self.window._busy_running():
                self.window.statusBar().showMessage("请先等待当前任务完成。", 4000)
                return False
            return True
        if not ready():
            return
        label = "删除项目" if delete else "恢复未处理"
        action = ("从项目列表移除，项目内容移到项目恢复目录；外部原文件不变。"
                  if delete else "保留现有原图，检测框、清底、回传、复核和成品移到项目恢复目录。")
        if not confirm_action(parent, label, f"{path.name}：{action}\n{path}", confirm_text=label,
                              cancel_text="取消", destructive=True) or not ready():
            return
        try:
            target = path.resolve()
            direct = pane is not None and pane._project_context is None and pane.dest == target
            parked = pane is not None and pane._project_context is not None and bool(
                pane._standalone and pane._standalone[0] == target)
            if delete:
                backup = ws.delete_project(self.window.project_workspace_manager.workspace_root, path)
                settings = QSettings("Folirina", "TextRoundtrip")
                recent = str(settings.value("destination", "") or "")
                if recent and Path(recent).resolve() == target:
                    settings.remove("destination")
                    settings.sync()
                if direct:
                    pane.reset_standalone()
                if parked:
                    pane._standalone = None
            else:
                backup = ws.reset_processing(path, self.window.project_workspace_manager.workspace_root)
                if direct:
                    pane.open_portable_workspace(path)
                if parked:
                    pane._standalone = (target, {
                        p.stem.casefold(): {"source": p, "edits": [], "message": "待检测"}
                        for p in ws.read_queue(path)
                    }, 0)
            self.refresh()
            message = f"已{label} · 原数据可从 {backup} 找回。"
            self.window.statusBar().showMessage(message, 8000)
            if parent is pane:
                pane.say(message)
        except (ValueError, OSError) as exc:
            QMessageBox.warning(parent, label + "失败", str(exc))

    def _extract_action(self, action="", path=None):
        pane = self.window.loaded_page("roundtrip")
        opening = action in {"open_portable_workspace", "pick_portable_workspace"}
        reason = pane._workspace_switch_barrier() if opening and pane else ""
        if reason or (self.window._busy_running() and not (opening and pane)):
            self.window.statusBar().showMessage(reason or "请先等待当前任务完成。", 6000)
            return
        # On a loaded page, validate and accept a switch before leaving the
        # workspace list. A double-click is already the user's confirmation.
        if action == "open_portable_workspace" and not path:
            return
        if pane is None or not opening:
            self.window.show_page_key("roundtrip")
            if self.window.stack.currentIndex() != self.window.page_index("roundtrip"):
                return
            pane = self.window.loaded_page("roundtrip")
        try:
            if action == "open_portable_workspace":
                target = ws.resolve_project_folder(Path(path))
                same = (pane._project_context is None and target == pane.dest
                        and pane._queued_workspace is None)
                if same or pane.open_portable_workspace(target):
                    self.window.show_page_key("roundtrip")
            elif action == "pick_portable_workspace":
                if pane.pick_portable_workspace():
                    self.window.show_page_key("roundtrip")
            elif pane.detach_project_pairs() and action:
                getattr(pane, action)()
        except (ValueError, OSError) as exc:
            if self.window.stack.currentIndex() == self.window.page_index("roundtrip"):
                pane.say(str(exc))
            self.window.statusBar().showMessage(str(exc), 6000)

    def _clean_extract_cache(self):
        path = self._lifecycle_path(True)
        pane = self.window.loaded_page("roundtrip")
        def ready():
            return (not self.window._busy_running()
                    and not (pane and pane.clean_repair_active()))
        if not path or not ready():
            self.window.statusBar().showMessage("请先完成当前任务或清底修复。", 4000)
            return
        try:
            report = ws.scan_rebuildable_cache(path)
            if not report["total_files"]:
                self.window.statusBar().showMessage("所选项目没有可清理的预览或缓存。", 4000)
                return
            message = (f"{path.name}：永久清理 {report['total_files']} 个可重建的预览及缓存文件"
                       f"（{_human_bytes(report['total_bytes'])}）。"
                       "不会删除原图、译图、成品、清底图、复核记录和项目文件。")
            if not confirm_action(self, "清理预览与缓存", message, confirm_text="确认清理") or not ready():
                return
            result = ws.clean_rebuildable_cache(path)
            if pane is not None and pane.dest == path.resolve():
                pane.canvas._preview_cache.clear()
            self.window.statusBar().showMessage(f"已清理 {result['removed_files']} 个预览及缓存文件。", 6000)
        except (ValueError, OSError) as exc:
            QMessageBox.warning(self, "清理缓存失败", str(exc))

    def _open_extract_folder(self):
        path = self._lifecycle_path(True)
        if path and path.is_dir():
            QDesktopServices.openUrl(QUrl.fromLocalFile(str(path)))

    def _extract_selection_changed(self, *_):
        self._set_lifecycle_buttons()
        path = self._lifecycle_path(True)
        self.rt_dir_btn.setEnabled(bool(path))
        self.rt_enter_btn.setEnabled(bool(path))
        self.rt_next_btn.setEnabled(bool(path))
        active, pages = getattr(self, "_extract_active_pages", (None, {}))
        self.rt_name.setText(path.name if path else "尚未选择工作区")
        self.rt_path.setText(str(path) if path else "首次导入自动创建。上次工作的项目不会被自动改写。")
        if path and path == active:
            exported = sum(bool(row.get("export")) for row in pages.values())
            aligned = sum(bool(row.get("registered")) for row in pages.values())
            finished = sum(bool(row.get("output")) for row in pages.values())
            self.rt_stats.setText(f"原图 {len(pages)} 页 · 已导出 {exported} · 已配准 {aligned} · 已合成 {finished}")
        else:
            self.rt_stats.setText("选中项目 · 尚未打开" if path else "")

    def _refresh_extract(self, manager):
        self._refresh_series_box(True)
        pane = self.window.loaded_page("roundtrip")
        active, pages = None, {}
        if pane is not None:
            if pane._project_context is None:
                active, pages = pane.dest, pane.pages
            elif pane._standalone:
                active, pages, _ = pane._standalone
        self._extract_path = active
        if active is not None:
            self.window.workspace_remember_extract(active)
        self._extract_active_pages = (active, pages)
        settings = QSettings("Folirina", "TextRoundtrip")
        last = settings.value("destination", "")
        recent = settings.value("recent_workspaces", [], type=list)
        selected = self._lifecycle_path(True)
        if selected is None:
            selected = self._selected_paths.get(True)
        rows = []
        for order, path in enumerate(ws.list_projects(manager.workspace_root, extra=(active, last, *recent))):
            if not self._series_visible(True, path):
                continue
            marker_file = path / ws.MARKER
            stamp = ""
            try:
                data = ws.read_manifest(path) or {}
                stamp = str(data.get("updated_at") or "").replace("T", " ")[:16]
            except (OSError, ValueError):
                stamp = ""
            rows.append({"name": path.name, "stamp": stamp or _stamp_from_mtime(marker_file),
                         "order": order, "path": path, "active": path == active})
        total = len(rows)
        rows = filter_and_sort_rows(rows, self.rt_search_edit.text(), self.rt_sort_combo.currentText())
        self.rt_list.blockSignals(True)
        self.rt_list.clear()
        for row in rows:
            path = row["path"]
            location = project_location_tag(path, manager.workspace_root, extract=True)
            item = QListWidgetItem(format_project_row(row["name"], row["stamp"], location, active=row["active"]))
            item.setData(Qt.ItemDataRole.UserRole, str(path))
            item.setData(Qt.ItemDataRole.AccessibleDescriptionRole, str(path))
            item.setToolTip(str(path))
            self.rt_list.addItem(item)
            if selected is not None and selected == path:
                self.rt_list.setCurrentItem(item)
        self.rt_list.blockSignals(False)
        self._set_lifecycle_buttons()
        if self.rt_list.count() == 0:
            item = QListWidgetItem("没有匹配的项目" if total else "暂无提取与回贴项目")
            item.setFlags(item.flags() & ~Qt.ItemFlag.ItemIsEnabled)
            self.rt_list.addItem(item)
        self._extract_selection_changed()

    def set_workspace_active(self, active: bool) -> None:
        if active:
            self.request_refresh(immediate=True)

    def request_refresh(self, *, immediate: bool = False, include_size: bool = False) -> None:
        self._refresh_include_size = self._refresh_include_size or bool(include_size)
        if not self.isVisible() and not immediate:
            return
        if immediate:
            self._refresh_timer.stop()
            self._refresh_now()
            return
        if not self._refresh_timer.isActive():
            self._refresh_timer.start()

    def refresh(self, *, include_size: bool = False) -> None:
        self._refresh_include_size = self._refresh_include_size or bool(include_size)
        self._refresh_timer.stop()
        self._refresh_now()

    def _refresh_now(self) -> None:
        include_size = bool(self._refresh_include_size)
        self._refresh_include_size = False
        manager = self.window.project_workspace_manager
        self.root_edit.setText(str(manager.workspace_root))
        if self.project_stack.currentIndex() == 1:
            self._refresh_extract(manager)
            return
        self._refresh_series_box(False)
        active = manager.active_project
        active_text = str(active.resolve()) if active is not None else ""

        selected = self._lifecycle_path(False)
        if selected is None:
            selected = self._selected_paths.get(False)
        rows = []
        for order, info in enumerate(manager.list_projects()):
            path = Path(info.path)
            if not self._series_visible(False, path):
                continue
            stamp = str(info.updated_at or "").replace("T", " ")[:16]
            rows.append({"name": info.name, "stamp": stamp, "order": order, "path": path,
                         "active": bool(active_text and str(path.resolve()) == active_text)})
        total = len(rows)
        rows = filter_and_sort_rows(rows, self.search_edit.text(), self.sort_combo.currentText())
        self.project_list.blockSignals(True)
        self.project_list.clear()
        for row in rows:
            location = project_location_tag(row["path"], manager.workspace_root, extract=False)
            item = QListWidgetItem(format_project_row(row["name"], row["stamp"], location, active=row["active"]))
            item.setData(Qt.ItemDataRole.UserRole, str(row["path"]))
            item.setToolTip(str(row["path"]))
            self.project_list.addItem(item)
            if selected is not None and selected == row["path"]:
                self.project_list.setCurrentItem(item)
        self.project_list.blockSignals(False)
        self._set_lifecycle_buttons()
        if self.project_list.count() == 0:
            item = QListWidgetItem("没有匹配的项目" if total else "暂无项目")
            item.setFlags(item.flags() & ~Qt.ItemFlag.ItemIsEnabled)
            self.project_list.addItem(item)

        enabled = active is not None
        self.next_btn.setEnabled(enabled)
        self.next_btn.setText("进入下一步")
        for button in (
            self.resume_btn, self.open_project_btn, self.backup_btn, self.audit_btn, self.clear_cache_btn, self.registration_only_btn, self.storage_btn, self.lossless_pack_btn, self.compact_btn,
            self.pages_btn,
            self.workbench_btn, self.export_btn,
        ):
            button.setEnabled(enabled)
        self.text_layer_btn.setEnabled(enabled and bool(self.window.state.pairs))

        if not enabled:
            self.resume_btn.setText("双击左侧项目即可继续")
            self.project_name.setText("未选择项目")
            self.project_path.setText("下方导入单张或文件夹会自动新建项目；已有项目请双击左侧列表。")
            self.project_stats.setText("")
            self.source_status.setText("旧中文版：未导入")
            self.target_status.setText("高清日文版：未导入")
            self.output_status.setText("处理结果：0 页")
            self._highlight_next_step("", False)
            return

        context = manager.project_context()
        self.project_name.setText(context.get("name") or active.name)
        self.project_path.setText(str(active))
        cache_key = str(active.resolve())
        cached = self._stats_cache.get(cache_key, {})
        source_count = cached.get("source", "统计中…")
        target_count = cached.get("target", "统计中…")
        output_pages = cached.get("pages", "统计中…")
        size_text = self._size_cache.get(cache_key, "未统计")
        if include_size or time.monotonic() - cached.get("at", 0) > 5:
            if cache_key not in self._stats_tasks:
                task = _StatsTask(cache_key, manager.source_dir, manager.target_dir,
                                  manager.output_dir, include_size)
                task.signals.ready.connect(self._stats_ready)
                self._stats_tasks[cache_key] = task
                QThreadPool.globalInstance().start(task)
            elif include_size:
                self._stats_size_pending.add(cache_key)
        stage = manager.active_stage()
        stage_labels = {
            "project": "页面管理", "pages": "页面管理", "models": "识别与配准",
            "workbench": "替换工作台", "export": "出版输出", "settings": "设置",
            "workspace": "页面管理", TEXT_LAYER_REPLACE: "中日文字图层替换",
        }
        stage_label = stage_labels.get(stage, "页面管理")
        self._highlight_next_step(stage, True)
        self.resume_btn.setText(f"继续上次工作 · {stage_label}")
        self.project_stats.setText(
            f"项目大小 {size_text} · 已配对 {len(self.window.state.pairs)} 页 · "
            f"当前第 {self.window.state.selected_index + 1 if self.window.state.pairs else 0} 页"
        )
        self.source_status.setText(f"旧中文版：{source_count} 张")
        self.target_status.setText(f"高清日文版：{target_count} 张")
        self.output_status.setText(f"处理结果：{output_pages} 个页面工作区")

    def _stats_ready(self, result) -> None:
        key = result["key"]
        self._stats_tasks.pop(key, None)
        self._stats_cache[key] = dict(result, at=time.monotonic())
        if "size" in result:
            self._size_cache[key] = result["size"]
        pending = key in self._stats_size_pending
        self._stats_size_pending.discard(key)
        active = self.window.project_workspace_manager.active_project
        if active is not None and str(active.resolve()) == key:
            self.request_refresh(immediate=True, include_size=pending)


    def _resume_active_stage(self) -> None:
        stage = self.window.project_workspace_manager.active_stage()
        if stage == TEXT_LAYER_REPLACE:
            self.window.open_text_layer_replace()
            return
        route = {
            "": "project", "workspace": "project", "pages": "project", "project": "project",
            "models": "models", "workbench": "workbench", "export": "export", "settings": "settings",
        }.get(stage, "project")
        self.window.show_page_key(route)

    def _open_selected_project(self, item: QListWidgetItem) -> None:
        path = str(item.data(Qt.ItemDataRole.UserRole) or "")
        if path:
            self.window.workspace_activate_project(path)

    def _category_folder(self) -> Path:
        """Storage folder of the currently shown tab (created on demand, nothing moved)."""
        manager = self.window.project_workspace_manager
        manager.ensure_category_folders()
        if self.project_stack.currentIndex() == 1:
            path = manager.workspace_root / ws.GROUP
        else:
            path = manager.replace_root
        if path.is_symlink() or (path.exists() and not path.is_dir()):
            return manager.workspace_root
        path.mkdir(parents=True, exist_ok=True)
        return path

    def _open_workspace_root(self) -> None:
        path = self._category_folder()
        if not QDesktopServices.openUrl(QUrl.fromLocalFile(str(path))):
            QMessageBox.information(self, "工作区目录", str(path))

    def _open_active_project(self) -> None:
        project = self.window.project_workspace_manager.active_project
        if project is None:
            return
        if not QDesktopServices.openUrl(QUrl.fromLocalFile(str(project))):
            QMessageBox.information(self, "项目目录", str(project))


__all__ = ["WorkspacePage"]
