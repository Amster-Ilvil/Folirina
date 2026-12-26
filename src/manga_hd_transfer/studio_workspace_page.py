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
)

from .gui_components import Card
from .gui_dialogs import confirm_action
from .studio_state import TEXT_LAYER_REPLACE
from . import roundtrip_workspace as ws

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
        self._refresh_timer = QTimer(self)
        self._refresh_timer.setSingleShot(True)
        self._refresh_timer.setInterval(120)
        self._refresh_timer.timeout.connect(self._refresh_now)
        root = QVBoxLayout(self)
        root.setContentsMargins(18, 18, 18, 18)
        root.setSpacing(12)

        hero = Card("工作区", "两类项目独立保存。首次导入自动新建，之后的图片追加到当前项目。继续旧项目请双击列表。")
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
        hero.layout.addLayout(kind_row)
        root.addWidget(hero)
        self.project_stack = QStackedWidget()
        root.addWidget(self.project_stack, 1)
        replace_tab = QWidget()
        self.project_stack.addWidget(replace_tab)
        root = QVBoxLayout(replace_tab)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(12)

        upper = QHBoxLayout(); upper.setSpacing(12)

        projects = Card("中日替换项目", "首次导入中文或日文图片时自动新建。双击项目继续之前的配对和替换工作。")
        action = QHBoxLayout(); action.setSpacing(8)
        self.create_btn = QPushButton("新建工作区"); self.create_btn.setObjectName("primary")
        self.import_btn = QPushButton("导入项目文件夹…")
        self.import_backup_btn = QPushButton("导入备份 ZIP…")
        self.refresh_btn = QPushButton("刷新")
        self.rename_btn = QPushButton("项目改名…")
        self.rename_btn.setToolTip("修改选中项目的名称及目录；保留所有输入、成品、编辑记录和进度。")
        action.addWidget(self.create_btn); action.addWidget(self.import_btn); action.addWidget(self.import_backup_btn); action.addWidget(self.rename_btn); action.addWidget(self.refresh_btn); action.addStretch(1)
        projects.layout.addLayout(action)
        self.project_list = QListWidget(); self.project_list.setMinimumHeight(210)
        projects.layout.addWidget(self.project_list, 1)
        self.create_btn.clicked.connect(self.window.workspace_create_project)
        self.import_btn.clicked.connect(self.window.workspace_import_project)
        self.import_backup_btn.clicked.connect(self.window.workspace_import_backup)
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
        tool_grid.addWidget(self.open_project_btn, 0, 0); tool_grid.addWidget(self.backup_btn, 0, 1)
        tool_grid.addWidget(self.audit_btn, 1, 0); tool_grid.addWidget(self.storage_btn, 1, 1)
        tool_grid.addWidget(self.lossless_pack_btn, 2, 0, 1, 2)
        tool_grid.addWidget(self.compact_btn, 3, 0)
        tool_grid.addWidget(self.clear_cache_btn, 3, 1)
        tool_grid.addWidget(self.registration_only_btn, 4, 0, 1, 2)
        tool_grid.addWidget(self.reset_btn, 5, 0)
        tool_grid.addWidget(self.delete_btn, 5, 1)
        current.layout.addLayout(tool_grid)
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
        self.project_list.currentItemChanged.connect(lambda *_: self._set_lifecycle_buttons())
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
        flow_grid.addWidget(self.output_status, 2, 0); flow_grid.addWidget(self.pages_btn, 2, 1)
        flow_grid.addWidget(self.workbench_btn, 3, 0); flow_grid.addWidget(self.export_btn, 3, 1)
        flow_grid.addWidget(self.text_layer_btn, 4, 0, 1, 2)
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
        projects = Card("提取与回贴项目", "双击项目以打开或直接切换；搬移过的项目可用「打开工作区…」添加。原图、导出、回传、配准预览和成品在同一个项目内。")
        actions = QHBoxLayout()
        self.rt_new_btn = QPushButton("新建工作区")
        self.rt_new_btn.setObjectName("primary")
        self.rt_open_btn = QPushButton("打开工作区…")
        self.rt_refresh_btn = QPushButton("刷新")
        self.rt_rename_btn = QPushButton("项目改名…")
        self.rt_rename_btn.setToolTip("修改所选项目的名称及目录，不丢失已处理页面。")
        actions.addWidget(self.rt_new_btn)
        actions.addWidget(self.rt_open_btn)
        actions.addWidget(self.rt_rename_btn)
        actions.addWidget(self.rt_refresh_btn)
        actions.addStretch(1)
        projects.layout.addLayout(actions)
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
        self.rt_enter_btn = QPushButton("打开所选提取与回贴项目 →")
        self.rt_enter_btn.setObjectName("primary")
        current.layout.addWidget(self.rt_enter_btn)
        row = QHBoxLayout()
        self.rt_single_btn = QPushButton("导入单张图片")
        self.rt_folder_btn = QPushButton("批量添加文件夹")
        row.addWidget(self.rt_single_btn)
        row.addWidget(self.rt_folder_btn)
        current.layout.addLayout(row)
        self.rt_dir_btn = QPushButton("打开项目目录")
        current.layout.addWidget(self.rt_dir_btn)
        manage = QHBoxLayout()
        self.rt_reset_btn = QPushButton("恢复未处理")
        self.rt_cache_btn = QPushButton("清理预览与缓存…")
        current.layout.addWidget(self.rt_cache_btn)
        self.rt_cache_btn.clicked.connect(self._clean_extract_cache)
        self.rt_delete_btn = QPushButton("删除项目")
        self.rt_delete_btn.setObjectName("danger")
        manage.addWidget(self.rt_reset_btn); manage.addWidget(self.rt_delete_btn)
        current.layout.addLayout(manage)
        self.rt_reset_btn.clicked.connect(lambda: self._manage_extract(False))
        self.rt_delete_btn.clicked.connect(lambda: self._manage_extract(True))
        self.rt_list.currentItemChanged.connect(self._extract_selection_changed)
        current.layout.addStretch(1)
        layout.addWidget(current, 2)
        self.rt_enter_btn.clicked.connect(
            lambda: self._extract_action("open_portable_workspace", self._lifecycle_path(True)))
        self.rt_new_btn.clicked.connect(lambda: self._extract_action("new_workspace"))
        self.rt_open_btn.clicked.connect(lambda: self._extract_action("pick_portable_workspace"))
        self.rt_single_btn.clicked.connect(lambda: self._extract_action("pick_originals"))
        self.rt_folder_btn.clicked.connect(lambda: self._extract_action("pick_folder"))
        self.rt_dir_btn.clicked.connect(self._open_extract_folder)
        self.rt_refresh_btn.clicked.connect(lambda: self.refresh())
        self.rt_rename_btn.clicked.connect(lambda: self._rename_selected(True))
        self.rt_list.itemDoubleClicked.connect(
            lambda item: self._extract_action("open_portable_workspace", item.data(Qt.ItemDataRole.UserRole)))

    def _lifecycle_path(self, extract):
        widget = self.rt_list if extract else self.project_list
        item = widget.currentItem()
        if item and item.data(Qt.ItemDataRole.UserRole):
            return Path(item.data(Qt.ItemDataRole.UserRole))
        return getattr(self, "_extract_path", None) if extract else self.window.project_workspace_manager.active_project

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

    def _rename_selected(self,extract):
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
        new_name,ok=QInputDialog.getText(self,"项目改名","新名称（同时修改项目目录名）",text=name)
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
                backup = ws.reset_processing(path)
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
        pane = self.window.loaded_page("roundtrip")
        active, pages = None, {}
        if pane is not None:
            if pane._project_context is None:
                active, pages = pane.dest, pane.pages
            elif pane._standalone:
                active, pages, _ = pane._standalone
        self._extract_path = active
        self._extract_active_pages = (active, pages)
        settings = QSettings("Folirina", "TextRoundtrip")
        last = settings.value("destination", "")
        recent = settings.value("recent_workspaces", [], type=list)
        selected = self._lifecycle_path(True)
        self.rt_list.clear()
        for path in ws.list_projects(manager.workspace_root, extra=(active, last, *recent)):
            marker = "● " if path == active else ""
            item = QListWidgetItem(f"{marker}{path.name}\n{path.parent}")
            item.setData(Qt.ItemDataRole.UserRole, str(path))
            item.setData(Qt.ItemDataRole.AccessibleDescriptionRole, str(path))
            self.rt_list.addItem(item)
            if selected == path:
                self.rt_list.setCurrentItem(item)
        self._set_lifecycle_buttons()
        if self.rt_list.count() == 0:
            item = QListWidgetItem("暂无提取与回贴项目")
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
        active = manager.active_project
        active_text = str(active.resolve()) if active is not None else ""

        selected = self._lifecycle_path(False)
        self.project_list.clear()
        for info in manager.list_projects():
            marker = "● " if active_text and str(Path(info.path).resolve()) == active_text else ""
            stamp = str(info.updated_at or "").replace("T", " ")[:16]
            item = QListWidgetItem(f"{marker}{info.name}\n{stamp or info.path}")
            item.setData(Qt.ItemDataRole.UserRole, info.path)
            item.setToolTip(info.path)
            self.project_list.addItem(item)
            if selected == Path(info.path):
                self.project_list.setCurrentItem(item)
        self._set_lifecycle_buttons()
        if self.project_list.count() == 0:
            item = QListWidgetItem("暂无项目")
            item.setFlags(item.flags() & ~Qt.ItemFlag.ItemIsEnabled)
            self.project_list.addItem(item)

        enabled = active is not None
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

    def _open_workspace_root(self) -> None:
        path = Path(self.window.project_workspace_manager.workspace_root)
        path.mkdir(parents=True, exist_ok=True)
        if not QDesktopServices.openUrl(QUrl.fromLocalFile(str(path))):
            QMessageBox.information(self, "工作区目录", str(path))

    def _open_active_project(self) -> None:
        project = self.window.project_workspace_manager.active_project
        if project is None:
            return
        if not QDesktopServices.openUrl(QUrl.fromLocalFile(str(project))):
            QMessageBox.information(self, "项目目录", str(project))


__all__ = ["WorkspacePage"]
