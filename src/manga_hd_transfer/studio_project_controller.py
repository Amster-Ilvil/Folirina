from __future__ import annotations

"""Project/page/workspace controller mixin for StudioWindow.

This is deliberately Qt-light and contains no widget construction.  It owns the
state transitions that were previously embedded in the 5k-line gui_qt.py while
preserving ProjectPage's public call surface.
"""

from pathlib import Path

from PySide6.QtCore import Qt, QSettings, QThreadPool
from PySide6.QtWidgets import QApplication, QFileDialog, QMessageBox, QInputDialog, QProgressDialog

from .gui_toast import notify
from .io_utils import load_json, save_json
from .gui_dialogs import confirm_action
from .page_management import (
    PageMark, manual_mark, marks_from_json, marks_to_json, page_mark_key,
    page_type_label, resolve_mark,
)
from .pairing import pair_directories, pairing_method
from .project_workspace import ProjectWorkspaceManager
from .studio_state import studio_default_config, TEXT_LAYER_REPLACE
from .session_restore import scan_existing_results


_WORKSPACE_ROOT_KEY = "workspace/root"
_WORKSPACE_ACTIVE_KEY = "workspace/active_project"
_WORKSPACE_REMEMBER_LAST_KEY = "workspace/remember_last_project"
_WORKSPACE_LAST_KIND_KEY = "workspace/last_kind"
_WORKSPACE_LAST_EXTRACT_KEY = "workspace/last_extract_project"


class StudioProjectControllerMixin:
    """Stateful project/workspace operations mixed into StudioWindow."""

    # ---------- Durable project workspace ----------
    @staticmethod
    def _workspace_settings() -> QSettings:
        return QSettings("Folirina", "Folirina")

    def workspace_remember_last(self) -> bool:
        return bool(self._workspace_settings().value(_WORKSPACE_REMEMBER_LAST_KEY, True, type=bool))

    def workspace_set_remember_last(self, enabled: bool) -> None:
        settings = self._workspace_settings()
        settings.setValue(_WORKSPACE_REMEMBER_LAST_KEY, bool(enabled))
        if not enabled:
            settings.remove(_WORKSPACE_ACTIVE_KEY)
            settings.remove(_WORKSPACE_LAST_EXTRACT_KEY)
            settings.remove(_WORKSPACE_LAST_KIND_KEY)

    def workspace_remember_extract(self, path: str | Path | None) -> None:
        if not self.workspace_remember_last() or not path:
            return
        settings = self._workspace_settings()
        settings.setValue(_WORKSPACE_LAST_KIND_KEY, "extract")
        settings.setValue(_WORKSPACE_LAST_EXTRACT_KEY, str(path))

    def _restore_last_workspace_project(self) -> None:
        self._last_restored_extract_project = None
        if not self.workspace_remember_last():
            return
        settings = self._workspace_settings()
        last_kind = str(settings.value(_WORKSPACE_LAST_KIND_KEY, "replace") or "replace").strip()
        if last_kind == "extract":
            stored_extract = str(settings.value(_WORKSPACE_LAST_EXTRACT_KEY, "") or "").strip()
            if stored_extract and Path(stored_extract).exists():
                self._last_restored_extract_project = Path(stored_extract)
            return
        stored = str(settings.value(_WORKSPACE_ACTIVE_KEY, "") or "").strip()
        if not stored:
            return
        target = Path(stored)
        if not target.exists():
            return
        try:
            self.project_workspace_manager.open_project(target)
            self._apply_workspace_session(self.project_workspace_manager.load_session())
        except Exception:
            # Never block startup if a moved/corrupted project cannot be reopened.
            self.project_workspace_manager.active_project = None

    def _save_workspace_session(self, *, active_stage: str | None = None, strict: bool = False) -> None:
        manager: ProjectWorkspaceManager = self.project_workspace_manager
        if manager.active_project is None:
            return
        try:
            manager.save_session(
                source_dir=self.state.source_dir,
                target_dir=self.state.target_dir,
                output_dir=self.state.output_dir,
                pairs=self.state.pairs,
                selected_index=self.state.selected_index,
                page_marks=self.state.page_marks,
                book_pairing_ready=self.state.book_pairing_ready,
                restored_processed_only=self.state.restored_processed_only,
                config=self.state.config.model_dump(mode="json") if hasattr(self.state.config, "model_dump") else {},
                studio_transfer_route=self.state.studio_transfer_route,
                active_stage=active_stage,
            )
            settings = self._workspace_settings()
            settings.setValue(_WORKSPACE_ACTIVE_KEY, str(manager.active_project))
            settings.setValue(_WORKSPACE_LAST_KIND_KEY, "replace")
        except Exception as exc:
            self.statusBar().showMessage(f"工作区状态保存失败：{exc}", 5000)
            if strict:raise

    def _clear_project_runtime_state(self) -> None:
        roundtrip = self.loaded_page("roundtrip") if hasattr(self, "_lazy_pages") else None
        detach = getattr(roundtrip, "detach_project_pairs", None)
        if callable(detach):
            detach()
        self.state.studio_transfer_route = ""
        self.state.pairs = []
        self.state.selected_index = 0
        self.state.last_project = None
        self.state.last_result_path = ""
        self.state.projects_by_page.clear()
        self.state.batch_status.clear()
        self.state.page_marks.clear()
        self.state.unmatched_source.clear()
        self.state.unmatched_target.clear()
        self.state.restored_page_roots.clear()
        self.state.restored_page_origin.clear()
        self.state.book_pairing_ready = False
        self.state.restored_processed_only = False

    def _apply_workspace_session(self, session: dict) -> None:
        self._clear_project_runtime_state()
        self.state.source_dir = str(session.get("source_dir") or "")
        self.state.target_dir = str(session.get("target_dir") or "")
        # A restored project must not silently reuse an external legacy output
        # path even when session.json was written by an older Folirina version.
        manager = self.project_workspace_manager
        self.state.output_dir = (
            str(manager.output_dir)
            if manager.active_project is not None and manager.output_dir is not None
            else str(session.get("output_dir") or "")
        )
        self.state.pairs = list(session.get("pairs") or [])
        if any("pairing=unordered" in pair.reasons for pair in self.state.pairs):
            from .io_utils import list_images
            for direction in ("source","target"):
                directory=getattr(self.state,f"{direction}_dir")
                present={getattr(pair,f"{direction}_path") for pair in self.state.pairs}
                if directory:
                    try:
                        missing=[str(p) for p in list_images(directory) if str(p) not in present]
                        setattr(self.state,f"unmatched_{direction}",missing)
                    except OSError:
                        pass

        self.state.selected_index = min(
            max(0, int(session.get("selected_index") or 0)),
            max(0, len(self.state.pairs) - 1),
        )
        self.state.page_marks = dict(session.get("page_marks") or {})
        # The last project's in-memory settings must never leak into a newly
        # created/legacy project whose session has no config.  In particular,
        # UI controls on an already-loaded workbench would otherwise display
        # values from one project and silently overwrite the next on editing.
        self.state.config = studio_default_config()
        config_payload = session.get("config")
        if isinstance(config_payload, dict) and config_payload:
            try:
                self.state.config = self.state.config.__class__.model_validate(config_payload)
            except Exception:
                # Malformed old config: prefer safe defaults over foreign state.
                pass
        if session.get("studio_transfer_route") == TEXT_LAYER_REPLACE:
            self.state.studio_transfer_route = TEXT_LAYER_REPLACE
        self.state.book_pairing_ready = bool(session.get("book_pairing_ready"))
        self.state.restored_processed_only = bool(session.get("restored_processed_only"))
        # page_management.json remains the page-manager authority when present;
        # session metadata is a portable fallback for newly moved projects.
        self.load_page_marks()
        if hasattr(self, "project"):
            self.project._table_signature = None
            self.project._thumb_signature = None

    def workspace_restore_startup(self) -> None:
        # Recent work remains one click away, but opening the program must
        # never silently direct a new book into the last session's project.
        self.statusBar().showMessage("首次导入自动新建工作区；继续旧项目请在工作区双击打开。", 6500)

    def workspace_choose_root(self) -> None:
        if self._busy_running():
            notify(self, "请先停止或等待当前任务完成，再切换工作区。", "warning")
            return
        manager: ProjectWorkspaceManager = self.project_workspace_manager
        path = QFileDialog.getExistingDirectory(self, "选择 Folirina 工作区", str(manager.workspace_root))
        if not path:
            return
        self._save_workspace_session()
        if Path(path).resolve() == manager.workspace_root.resolve():
            return
        from .roundtrip_workspace import MARKER
        from .project_workspace import PROJECT_FILE
        candidate = Path(path).resolve()
        if any((p / tag).exists() for p in (candidate, *candidate.parents) for tag in (MARKER, PROJECT_FILE)):
            QMessageBox.warning(self, "不能嵌套项目", "请选择项目外的工作区父目录，不要选择某个已有项目。")
            return
        manager.set_workspace_root(path, create=True)
        manager.ensure_category_folders()
        manager.active_project = None
        pane = self.loaded_page("roundtrip")
        if pane is not None:
            pane.detach_project_pairs()
            pane.reset_standalone()
        settings = self._workspace_settings()
        settings.setValue(_WORKSPACE_ROOT_KEY, str(manager.workspace_root))
        settings.remove(_WORKSPACE_ACTIVE_KEY)
        self._clear_project_runtime_state()
        self.state.source_dir = ""; self.state.target_dir = ""; self.state.output_dir = ""
        self._refresh_after_project_switch()
        self.statusBar().showMessage(f"工作区已切换：{manager.workspace_root}", 4000)

    def workspace_create_project(self) -> None:
        if self._busy_running():
            notify(self, "请先停止或等待当前任务完成，再创建项目。", "warning")
            return
        name, ok = QInputDialog.getText(self, "新建项目 · 中日替换", "项目名称")
        if not ok or not str(name).strip():
            return
        self._save_workspace_session()
        try:
            info = self.project_workspace_manager.create_project(str(name).strip())
        except (ValueError, OSError) as exc:
            QMessageBox.critical(self, "新建工作区失败", str(exc))
            return
        self._workspace_settings().setValue(_WORKSPACE_ACTIVE_KEY, info.path)
        self._apply_workspace_session(self.project_workspace_manager.load_session())
        # A new project always owns its output tree immediately.
        self.state.output_dir = str(self.project_workspace_manager.output_dir or "")
        self._save_workspace_session(active_stage="workspace")
        self._refresh_after_project_switch()
        self.statusBar().showMessage(f"已创建项目 · {info.name}", 3500)

    def workspace_import_project(self) -> None:
        if self._busy_running():
            notify(self, "请先停止或等待当前任务完成，再导入项目。", "warning")
            return
        folder = QFileDialog.getExistingDirectory(self, "导入 Folirina 项目文件夹", str(self.project_workspace_manager.workspace_root))
        if not folder:
            return
        QApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
        try:
            self._save_workspace_session()
            info = self.project_workspace_manager.import_project_folder(folder, copy_into_workspace=True)
            self._workspace_settings().setValue(_WORKSPACE_ACTIVE_KEY, info.path)
            self._apply_workspace_session(self.project_workspace_manager.load_session())
            self._refresh_after_project_switch()
            self.statusBar().showMessage(f"已导入项目 · {info.name}", 4500)
        except Exception as exc:
            QMessageBox.critical(self, "导入项目失败", str(exc))
        finally:
            QApplication.restoreOverrideCursor()

    def workspace_activate_project(self, path: str) -> None:
        if self._busy_running():
            notify(self, "请先停止或等待当前任务完成，再切换项目。", "warning")
            return
        try:
            self._save_workspace_session()
            info = self.project_workspace_manager.open_project(path)
            self._workspace_settings().setValue(_WORKSPACE_ACTIVE_KEY, info.path)
            self._apply_workspace_session(self.project_workspace_manager.load_session())
            self._refresh_after_project_switch()
            self.statusBar().showMessage(f"已打开项目 · {info.name}", 3500)
        except Exception as exc:
            QMessageBox.critical(self, "打开项目失败", str(exc))

    def workspace_export_backup(self) -> None:
        manager: ProjectWorkspaceManager = self.project_workspace_manager
        if manager.active_project is None:
            notify(self, "请先创建或打开项目。", "warning")
            return
        if self._busy_running():
            notify(self, "请先停止或等待当前任务完成，再备份项目。", "warning")
            return
        self._save_workspace_session()
        name = manager.project_context().get("name") or manager.active_project.name
        default = str(manager.workspace_root / f"{name}.folirina.zip")
        path, _ = QFileDialog.getSaveFileName(self, "备份 Folirina 项目", default, "Folirina 项目备份 (*.zip)")
        if not path:
            return
        QApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
        try:
            target = manager.export_project_backup(path, include_cache=False)
            self.statusBar().showMessage(f"项目备份完成：{target}", 6000)
        except Exception as exc:
            QMessageBox.critical(self, "项目备份失败", str(exc))
        finally:
            QApplication.restoreOverrideCursor()

    def workspace_import_backup(self) -> None:
        if self._busy_running():
            notify(self, "请先停止或等待当前任务完成，再导入项目备份。", "warning")
            return
        path, _ = QFileDialog.getOpenFileName(
            self, "导入 Folirina 项目备份", str(self.project_workspace_manager.workspace_root), "Folirina 项目备份 (*.zip)"
        )
        if not path:
            return
        QApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
        try:
            self._save_workspace_session()
            info = self.project_workspace_manager.import_project_archive(path)
            self._workspace_settings().setValue(_WORKSPACE_ACTIVE_KEY, info.path)
            self._apply_workspace_session(self.project_workspace_manager.load_session())
            self._refresh_after_project_switch()
            self.statusBar().showMessage(f"已导入项目备份 · {info.name}", 5000)
        except Exception as exc:
            QMessageBox.critical(self, "导入项目备份失败", str(exc))
        finally:
            QApplication.restoreOverrideCursor()

    def workspace_audit_active(self) -> None:
        manager: ProjectWorkspaceManager = self.project_workspace_manager
        if manager.active_project is None:
            notify(self, "请先创建或打开项目。", "warning")
            return
        try:
            report = manager.audit_project()
        except Exception as exc:
            QMessageBox.warning(self, "项目检查失败", str(exc))
            return
        if report.get("ok"):
            QMessageBox.information(
                self, "项目检查通过",
                f"项目结构正常。\n配对：{report.get('pair_count', 0)} 页\n处理结果：{report.get('output_pages', 0)} 页",
            )
        else:
            issues = "\n".join(f"• {item}" for item in report.get("issues", []))
            QMessageBox.warning(self, "项目检查发现问题", issues or "发现未知问题")

    def workspace_retain_registration(self) -> None:
        manager = self.project_workspace_manager
        if manager.active_project is None or self._busy_running():
            notify(self, "请先选择项目并等待当前任务结束。", "warning")
            return
        if not confirm_action(self, "仅保留配准图片",
                "将删除当前项目的替换结果、人工修改、检测缓存、导出和历史备份。保留中日输入图片、配对及配准信息，之后可以重新处理。",
                confirm_text="清理项目", cancel_text="取消", destructive=True):
            return
        if self._busy_running():
            return
        QApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
        try:
            self._save_workspace_session()
            result = manager.retain_registration_only()
            self._apply_workspace_session(manager.load_session())
            self._refresh_after_project_switch()
            self.statusBar().showMessage(f"已保留配准图片，释放 {result['bytes_freed'] / 1024**3:.2f} GB", 8000)
        except Exception as exc:
            QMessageBox.warning(self, "清理失败", str(exc))
        finally:
            QApplication.restoreOverrideCursor()

    def workspace_reset_processing(self, path: str | Path | None = None) -> None:
        manager = self.project_workspace_manager
        project = Path(path) if path else manager.active_project
        if project is None or self._busy_running():
            return
        if not confirm_action(
            self, "恢复未处理", f"恢复“{project.name}”的初始处理状态？保留项目和已导入的中日原图副本，"
            "配对、配准、处理结果、手工修改及导出将移到项目恢复目录。",
            confirm_text="恢复未处理", cancel_text="取消", destructive=True,
        ) or self._busy_running():
            return
        try:
            backup = manager.reset_processing(project)
            if manager.active_project == project.resolve():
                self._apply_workspace_session(manager.load_session())
            self._refresh_after_project_switch()
            self.statusBar().showMessage(f"已恢复未处理。原数据可从 {backup} 找回。", 8000)
        except (OSError, ValueError) as exc:
            QMessageBox.warning(self, "恢复失败", str(exc))

    def workspace_organize_legacy(self) -> None:
        """Explicitly move confirmed legacy root/projects replace projects into 中日替换."""
        manager: ProjectWorkspaceManager = self.project_workspace_manager
        if self._busy_running():
            notify(self, "请先停止或等待当前任务完成，再整理旧项目。", "warning")
            return
        legacy = manager.legacy_replace_projects()
        if not legacy:
            QMessageBox.information(self, "整理旧项目", "没有位于旧位置（工作区根目录或 projects）的中日替换项目。")
            return
        from PySide6.QtWidgets import QDialog, QDialogButtonBox, QListWidget, QListWidgetItem, QVBoxLayout, QLabel
        dialog = QDialog(self)
        dialog.setWindowTitle("整理旧项目到「中日替换」")
        layout = QVBoxLayout(dialog)
        hint = QLabel("勾选要移入「中日替换」文件夹的旧项目。只移动下列带项目清单的中日替换项目，"
                      "其他文件和文件夹不会改动；项目内容保持不变。")
        hint.setWordWrap(True)
        layout.addWidget(hint)
        listing = QListWidget()
        for folder in legacy:
            item = QListWidgetItem(f"{folder.name}\n{folder.parent}")
            item.setFlags(item.flags() | Qt.ItemFlag.ItemIsUserCheckable)
            item.setCheckState(Qt.CheckState.Checked)
            item.setData(Qt.ItemDataRole.UserRole, str(folder))
            listing.addItem(item)
        layout.addWidget(listing)
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
        buttons.button(QDialogButtonBox.StandardButton.Ok).setText("移动到「中日替换」")
        buttons.button(QDialogButtonBox.StandardButton.Cancel).setText("取消")
        buttons.accepted.connect(dialog.accept)
        buttons.rejected.connect(dialog.reject)
        layout.addWidget(buttons)
        if dialog.exec() != QDialog.DialogCode.Accepted:
            return
        chosen = [listing.item(i).data(Qt.ItemDataRole.UserRole) for i in range(listing.count())
                  if listing.item(i).checkState() == Qt.CheckState.Checked]
        if not chosen or self._busy_running():
            return
        self._save_workspace_session()
        try:
            moved = manager.organize_legacy_replace_projects(chosen)
        except (OSError, ValueError, RuntimeError) as exc:
            QMessageBox.warning(self, "整理旧项目失败", str(exc))
            self._refresh_after_project_switch()
            return
        remap = {old.resolve(): new for old, new in moved}
        settings = self._workspace_settings()
        stored = str(settings.value(_WORKSPACE_ACTIVE_KEY, "") or "")
        if stored:
            try:
                replacement = remap.get(Path(stored).expanduser().resolve())
            except OSError:
                replacement = None
            if replacement is not None:
                settings.setValue(_WORKSPACE_ACTIVE_KEY, str(replacement))
        roundtrip = QSettings("Folirina", "TextRoundtrip")
        def mapped(value):
            if not isinstance(value, str) or not value:
                return value
            try:
                replacement = remap.get(Path(value).expanduser().resolve())
            except OSError:
                replacement = None
            return str(replacement) if replacement is not None else value
        destination = str(roundtrip.value("destination", "") or "")
        if destination and mapped(destination) != destination:
            roundtrip.setValue("destination", mapped(destination))
        recent = roundtrip.value("recent_workspaces", [], type=list)
        if recent:
            roundtrip.setValue("recent_workspaces", [mapped(v) for v in recent])
        if manager.active_project is not None and manager.active_project in remap.values():
            self._apply_workspace_session(manager.load_session())
            self._refresh_after_project_switch()
        workspace = getattr(self, "workspace", None)
        if workspace is not None:
            workspace.refresh()
        self.statusBar().showMessage(f"已整理 {len(moved)} 个旧项目到「中日替换」。", 6000)

    def workspace_delete_active(self, path: str | Path | None = None) -> None:
        manager: ProjectWorkspaceManager = self.project_workspace_manager
        project = Path(path) if path else manager.active_project
        if project is None:
            return
        if self._busy_running():
            notify(self, "请先停止或等待当前任务完成，再删除项目。", "warning")
            return
        name = project.name
        if not confirm_action(
            self, "删除项目",
            f"把“{name}”从项目列表移除，并移到同一工作区的项目恢复目录？外部原文件不会被移除。\n\n{project}",
            confirm_text="删除项目", cancel_text="取消", destructive=True,
        ) or self._busy_running():
            return
        try:
            was_active = manager.active_project == project.resolve()
            backup = manager.delete_project(project)
            settings = self._workspace_settings()
            recent = str(settings.value(_WORKSPACE_ACTIVE_KEY, "") or "")
            if recent and Path(recent).resolve() == project.resolve():
                settings.remove(_WORKSPACE_ACTIVE_KEY)
            if was_active:
                self._clear_project_runtime_state()
                self.state.source_dir = ""; self.state.target_dir = ""; self.state.output_dir = ""
            self._refresh_after_project_switch()
            self.statusBar().showMessage(f"已删除项目 · {name}；可从 {backup} 找回。", 8000)
        except (OSError, ValueError) as exc:
            QMessageBox.warning(self, "删除项目失败", str(exc))

    def workspace_import_input(self, kind: str, *, single: bool = False) -> None:
        from .io_utils import list_images
        if self._busy_running():
            notify(self, "请先停止或等待当前任务完成。", "warning")
            return
        label = "旧中文版" if kind == "source" else "高清日文版"
        settings = self._workspace_settings()
        location_key = "workspace/last_input_" + kind
        start = str(settings.value(location_key, str(Path.home())))
        if single:
            name, _ = QFileDialog.getOpenFileName(self, f"导入{label}图片", start,
                                                  "图片 (*.png *.jpg *.jpeg *.webp *.bmp *.tif *.tiff)")
        else:
            name = QFileDialog.getExistingDirectory(self, f"导入{label}文件夹", start)
        if not name:
            return
        source = Path(name).resolve()
        settings.setValue(location_key, str(source.parent))
        QApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
        try:
            files = [p for p in ([source] if single else list_images(source))
                     if p.is_file() and not p.is_symlink() and not p.name.startswith("._")]
            if not files:
                notify(self, "所选位置没有可导入的漫画图片。", "warning")
                return
            manager = self.project_workspace_manager
            if manager.active_project is None:
                manager.create_project(source.stem if single else source.name)
                self._apply_workspace_session(manager.load_session())
                self._save_workspace_session(active_stage="pages")
            destination, count, conflicts = manager.append_input_files(kind, files)
            if count:
                setattr(self.state, f"{kind}_dir", str(destination))
                self.state.output_dir = str(manager.output_dir or "")
                self._clear_project_runtime_state()
                self._save_workspace_session(active_stage="pages")
                self._refresh_after_project_switch()
            message = (f"中日替换 · {manager.active_project.name} · {label}新增 {count} 张"
                       if count else "没有新图片；相同文件已跳过，原配对与结果不变。")
            if conflicts:
                message += f" · 跳过 {len(conflicts)} 个同名冲突，请改名后导入：" + "、".join(conflicts[:4])
                notify(self, message, "warning")
            self.statusBar().showMessage(message, 7500)
        except Exception as exc:
            QMessageBox.critical(self, "导入输入失败", str(exc))
        finally:
            QApplication.restoreOverrideCursor()

    def workspace_analyze_storage(self) -> None:
        manager = self.project_workspace_manager
        if manager.active_project is None or self._busy_running():
            notify(self, "请先打开项目并等待当前处理完成。", "warning")
            return
        QApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
        try:
            report = manager.storage_report()
            preview = manager.cache_preview()
        except Exception as exc:
            QMessageBox.warning(self, "空间分析失败", str(exc))
            return
        finally:
            QApplication.restoreOverrideCursor()
        def unit(n):
            return f"{int(n) / 1024**2:,.1f} MiB"
        rows = ["项目总占用（逻辑大小）：" + unit(report['total_bytes']),
                f"文件总数：{report['file_count']}，PNG：{report['png_files']} 个 / {unit(report['png_bytes'])}",
                "", "主要目录："]
        for key, row in report['categories'].items():
            if row['files']:
                rows.append(f"  {row['label']}：{unit(row['bytes'])}（{row['files']} 文件）")
        rows.extend(["", f"可显式清理的项目缓存：{unit(preview['bytes'])}（{preview['files']} 文件）",
                     "PNG 体积不是可节省量；须运行无损压缩后才能知道实际节省多少。",
                     "原始图、MTU 清字图、手工蒙版、图层、复核记录及逐页缓存不自动删除。"])
        if report.get('largest_files'):
            rows.extend(['', '占用最大的文件（仅报告，不自动删除）：'])
            for item in report['largest_files'][:5]:
                rows.append(f"  {unit(item['bytes'])} · {item['path']}")
        if report.get('possible_interrupted_staging'):
            rows.extend(['', f"发现 {len(report['possible_interrupted_staging'])} 个可能的中断暂存文件；"
                         '可能是恢复数据，须人工核实后处理。'])
        QMessageBox.information(self, "Folirina 工作区空间分析", "\n".join(rows))

    def workspace_compact_artifacts(self) -> None:
        from .studio_workspace_pack_task import CompactArtifactsTask

        project = self.project_workspace_manager.active_project
        if project is None or self._busy_running() or getattr(self, '_workspace_pack_task', None) is not None:
            notify(self, "请先选择项目，并等待其他任务结束。", "warning")
            return
        task = CompactArtifactsTask(project)
        dialog = QProgressDialog('正在核对重复的页面产物…', '取消', 0, 0, self)
        dialog.setMinimumDuration(0)
        dialog.setWindowModality(Qt.WindowModality.WindowModal)
        dialog.setAutoClose(False)
        dialog.setAutoReset(False)
        dialog.canceled.connect(task.cancelled.set)
        self._workspace_pack_task = task
        self._set_busy(True)

        def progress(done, total, name):
            dialog.setMaximum(max(1, total))
            dialog.setValue(done)
            dialog.setLabelText(f'正在合并重复产物  {done}/{total}\n{name}')

        def cleanup():
            dialog.close()
            dialog.deleteLater()
            self._workspace_pack_task = None
            self._set_busy(None)
            self.workspace.refresh(include_size=True)

        def finished(report):
            cleanup()
            title = '已停止合并' if report['cancelled'] else '重复产物检查完成'
            if report['shared_files']:
                size = report['shared_bytes'] / 1024**2
                message = f"{report['shared_files']} 个文件已共享磁盘数据，涉及 {size:,.1f} MiB。文件逻辑大小不变。"
            elif report['candidates']:
                message = '找到了重复文件，但当前磁盘未能共享它们的数据块。'
            else:
                message = '没有发现可合并的新重复产物。'
            QMessageBox.information(self, title, message)

        def failed(message):
            cleanup()
            QMessageBox.warning(self, '未能完成合并', message)

        task.signals.progress.connect(progress)
        task.signals.completed.connect(finished)
        task.signals.failed.connect(failed)
        dialog.show()
        QThreadPool.globalInstance().start(task)

    def workspace_pack_lossless(self) -> None:
        manager = self.project_workspace_manager
        project = manager.active_project
        if project is None or self._busy_running() or getattr(self, '_workspace_pack_task', None) is not None:
            notify(self, "请先选择项目，并等待其他任务结束。", "warning")
            return
        default = str(manager.lossless_copy_default(project))
        path, ok = QInputDialog.getText(self, '创建完整工作区无损瘦身副本',
                                       '输入新项目的完整文件夹路径（必须不存在）：', text=default)
        if not ok or not str(path).strip():
            return
        dest = Path(path).expanduser()
        if dest.exists():
            QMessageBox.warning(self, '路径已存在', '为保护原工程，只能选择不存在的新文件夹。')
            return
        if not confirm_action(
            self, '确认创建无损副本',
            '会把原项目的所有文件复制到新目录，只有可安全重压缩的 PNG 数据流会改变。\n'
            '原项目不删除；最终结果、MTU 清字图、图层和人工编辑文件保留。\n'
            '需要额外磁盘空间，处理期间不要修改原项目。是否继续？',
            confirm_text='创建无损副本', cancel_text='取消'):
            return
        from .studio_workspace_pack_task import PackTask
        task = PackTask(project.resolve(), dest.absolute(), False)
        dialog = QProgressDialog('正在核验并创建完整项目副本…', '取消', 0, 100, self)
        dialog.setMinimumDuration(0)
        dialog.setWindowModality(Qt.WindowModality.WindowModal)
        dialog.setAutoClose(False)
        dialog.setAutoReset(False)
        dialog.canceled.connect(task.cancelled.set)
        self._workspace_pack_task = task
        self._workspace_pack_dialog = dialog
        self._set_busy(True)
        def progress(done, total, name):
            dialog.setMaximum(max(1, total))
            dialog.setValue(done)
            dialog.setLabelText(f'无损复制/压缩：{done}/{total} 文件\n{name[-70:]}')
        def cleanup():
            dialog.close()
            dialog.deleteLater()
            self._workspace_pack_task = None
            self._workspace_pack_dialog = None
            self._set_busy(None)
            if hasattr(self, 'workspace'):
                self.workspace.refresh(include_size=True)
        def finished(report):
            cleanup()
            QMessageBox.information(
                self, '无损副本创建成功',
                f"已验证 {report['files']} 个源文件，重新压缩 {report['pngs_reencoded']} 个 PNG。\n"
                f"纯 PNG 数据流节省 {report['png_bytes_saved'] / 1024**2:,.1f} MiB。\n"
                f"新项目：{report['destination']}\n原项目未修改。\n"
                '请先在新项目内检查复核/编辑和整册导出，再决定是否处理原项目。')
        def failed(message):
            cleanup()
            QMessageBox.warning(self, '无损瘦身未完成',
                                '原项目保持不变，未发布不完整的新项目。\n' + message)
        task.signals.progress.connect(progress)
        task.signals.completed.connect(finished)
        task.signals.failed.connect(failed)
        dialog.show()
        QThreadPool.globalInstance().start(task)

    def workspace_clear_cache(self) -> None:
        manager: ProjectWorkspaceManager = self.project_workspace_manager
        if manager.active_project is None or self._busy_running():
            notify(self, '请先选择项目并等待其他任务完成。', 'warning')
            return
        try:
            preview = manager.cache_preview()
        except Exception as exc:
            QMessageBox.warning(self, '缓存安全检查失败', str(exc))
            return
        if not preview['files']:
            notify(self, '项目级缓存已为空。逐页复核缓存不会自动删除。')
            return
        if not confirm_action(
            self, '仅清理项目级可再生缓存',
            f"确认删除 project/cache 下的 {preview['files']} 个文件，"
            f"预计释放 {preview['bytes'] / 1024**2:.1f} MiB 吗？\n"
            '不会删除逐页 .cache、MTU 清字底图、手工补漏、蒙版、原图或最终成品。'
            '该缓存清理不可撤销，必要时可以先备份项目。',
            confirm_text='清理项目缓存', cancel_text='取消', destructive=True):
            return
        try:
            removed = manager.clear_project_cache()
            self.statusBar().showMessage(f'已清理项目缓存 · {removed / (1024 * 1024):.1f} MiB', 5000)
            if hasattr(self, 'workspace'):
                self.workspace.refresh(include_size=True)
        except Exception as exc:
            QMessageBox.warning(self, '清理缓存失败', str(exc))

    def _refresh_after_project_switch(self) -> None:
        if hasattr(self, "project"):
            self.project._table_signature = None
            self.project._thumb_signature = None
        self.refresh_current_page()
        if hasattr(self, "workspace"):
            self.workspace.refresh()

    # ---------- Page Manager persistence / marking ----------
    def _page_management_path(self) -> Path | None:
        if not self.state.output_dir:
            return None
        return Path(self.state.output_dir) / "page_management.json"

    def save_page_marks(self):
        path = self._page_management_path()
        if path is None:
            return
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            save_json(path, marks_to_json(self.state.page_marks))
            self._save_workspace_session(active_stage="pages")
        except Exception as exc:
            self.statusBar().showMessage(f"页面标记保存失败：{exc}", 5000)

    def load_page_marks(self):
        path = self._page_management_path()
        if path is None or not path.exists():
            return
        try:
            loaded = marks_from_json(load_json(path))
        except Exception as exc:
            self.statusBar().showMessage(f"页面标记读取失败：{exc}", 5000)
            return
        if not self.state.pairs:
            self.state.page_marks.update(loaded)
            return
        valid_keys = {page_mark_key(p) for p in self.state.pairs}
        valid_names = {Path(p.target_path).name for p in self.state.pairs}
        for key, value in loaded.items():
            mark = PageMark.from_dict(value)
            if key in valid_keys or mark.target_name in valid_names:
                self.state.page_marks[key] = mark.to_dict()

    def page_mark_for_pair(self, pair):
        return resolve_mark(self.state.page_marks, pair)

    def mark_page_rows(self, rows: list[int], page_type: str):
        if self._busy_running():
            notify(self, "请先停止或等待当前任务完成，再修改页面类型。", "warning")
            return
        changed = 0
        for row in sorted(set(rows)):
            if 0 <= row < len(self.state.pairs):
                pair = self.state.pairs[row]
                self.state.page_marks[page_mark_key(pair)] = manual_mark(pair, page_type).to_dict()
                changed += 1
        if changed:
            self.save_page_marks(); self.project._table_signature = None; self.project._thumb_signature = None; self.project.refresh()
            self.statusBar().showMessage(f"已手动标记 {changed} 页为“{page_type_label(page_type)}”", 3500)

    def reset_page_rows(self, rows: list[int]):
        if self._busy_running():
            notify(self, "请先停止或等待当前任务完成，再修改页面类型。", "warning")
            return
        selected = []
        for row in sorted(set(rows)):
            if 0 <= row < len(self.state.pairs):
                pair = self.state.pairs[row]
                self.state.page_marks.pop(page_mark_key(pair), None)
                selected.append(row)
        if not selected:
            return
        self.save_page_marks(); self.project._table_signature = None; self.project._thumb_signature = None; self.project.refresh()
        self.statusBar().showMessage(f"已恢复 {len(selected)} 页为默认正文", 3000)

    # ---------- Project selection / pairing ----------
    def choose_directory(self, kind: str):
        if kind in {"source", "target"}:
            self.workspace_import_input(kind)
            return
        if kind == "output" and self.project_workspace_manager.active_project is not None:
            self.state.output_dir = str(self.project_workspace_manager.output_dir or "")
            self._save_workspace_session(active_stage="pages")
            self.project.refresh()
            self.statusBar().showMessage("工作区项目的处理结果固定保存在项目 output 目录。", 4000)
            return

        if kind == "output" and self.project_workspace_manager.active_project is None and not self.state.restored_processed_only:
            suggested=(Path(self.state.target_dir or self.state.source_dir).name if (self.state.target_dir or self.state.source_dir) else "未命名项目")
            name,ok=QInputDialog.getText(self,"创建命名项目","项目名称（将作为输出目录的父文件夹）",text=suggested)
            if not ok or not str(name).strip():
                return
            info=self.project_workspace_manager.create_project(str(name).strip())
            self._workspace_settings().setValue(_WORKSPACE_ACTIVE_KEY,info.path)
            self._apply_workspace_session(self.project_workspace_manager.load_session())
            self.state.output_dir=str(self.project_workspace_manager.output_dir)
            self._save_workspace_session(active_stage="pages")
            self._refresh_after_project_switch()
            self.statusBar().showMessage(f"输出将统一保存至：{self.state.output_dir}",5000)
            return
        title = {"source":"选择旧中文版目录", "target":"选择高清日文版目录", "output":"选择输出目录"}[kind]
        start = getattr(self.state, f"{kind}_dir", "") or str(Path.home())
        path = QFileDialog.getExistingDirectory(self, title, start)
        if not path:
            return
        in_session_marks = dict(self.state.page_marks) if kind == "output" else {}
        setattr(self.state, f"{kind}_dir", path)
        if kind in {"source", "target"}:
            self.state.pairs = []; self.state.selected_index = 0; self.state.batch_status.clear()
            self.state.page_marks.clear(); self.state.unmatched_source.clear(); self.state.unmatched_target.clear()
            self.state.book_pairing_ready = False
            self.state.restored_processed_only = False
        if kind in {"source", "target", "output"}:
            self.state.last_project = None; self.state.last_result_path = ""; self.state.projects_by_page.clear()
            self.state.restored_page_roots.clear(); self.state.restored_page_origin.clear()
        if kind == "output":
            self.load_page_marks()
            self.state.page_marks.update(in_session_marks)
            if self.state.page_marks:
                self.save_page_marks()
        self.project._table_signature = None; self.project._thumb_signature = None
        self.refresh_all()

    def restore_existing_results(self):
        if self._busy_running():
            notify(self, "请先停止或等待当前任务完成。", "warning")
            return
        start = self.state.output_dir or str(Path.home())
        path = QFileDialog.getExistingDirectory(self, "读取已有运行结果（请选择输出目录 / pages / 单页目录）", start)
        if not path:
            return
        QApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
        try:
            scan_path = path
            manager = self.project_workspace_manager
            if manager.active_project is not None:
                # Durable projects own their result tree. Importing an external
                # result therefore makes a real project-local copy first.
                scan_path = str(manager.bind_existing_output(path))
            session = scan_existing_results(scan_path, processed_only=True)
            self.state.output_dir = str(session.output_root)
            self.state.source_dir = session.source_dir
            self.state.target_dir = session.target_dir
            self.state.pairs = [row.pair for row in session.pages]
            self.state.selected_index = 0
            self.state.projects_by_page.clear(); self.state.batch_status.clear()
            self.state.restored_page_roots = {row.page_id: str(row.page_root) for row in session.pages}
            self.state.restored_page_origin = {row.page_id: "命令行/Codex 已有结果" for row in session.pages}
            self.state.unmatched_source = []; self.state.unmatched_target = []
            self.state.book_pairing_ready = False
            self.state.restored_processed_only = True
            self.project._table_signature = None; self.project._thumb_signature = None
            self.load_page_marks()
            self._save_workspace_session(active_stage="pages")
            warning = f" · 跳过/警告 {len(session.warnings)}" if session.warnings else ""
            msg = (
                f"已读取 {len(session.pages)} 页已处理结果{warning}。当前未执行智能配对；"
                "可直接检查/补漏，处理整本前请点击“智能配对”。"
            )
            self.statusBar().showMessage(msg, 8000)
            self.refresh_all()
        except Exception as exc:
            QMessageBox.critical(self, "读取已有结果失败", str(exc))
        finally:
            QApplication.restoreOverrideCursor()

    def _pair_now(self) -> tuple[int, int]:
        s = self.state
        pairs, us, ut = pair_directories(s.source_dir, s.target_dir, s.config.pairing)
        s.pairs = pairs; s.unmatched_source = list(us); s.unmatched_target = list(ut); s.selected_index = 0
        s.book_pairing_ready = True
        s.restored_processed_only = False
        self.load_page_marks()
        self.project._table_signature = None; self.project._thumb_signature = None
        self._save_workspace_session(active_stage="pages")
        return len(us), len(ut)

    def auto_pair(self):
        s = self.state
        if not s.source_dir or not s.target_dir:
            QMessageBox.warning(self, "缺少输入", "请先选择旧中文版和高清日文版目录。")
            return
        if self._busy_running():
            notify(self, "请先停止或等待当前任务完成。", "warning")
            return
        QApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
        try:
            us_count, ut_count = self._pair_now()
            counts = {"name":0, "order":0, "smart":0}
            for pair in s.pairs:
                method = pairing_method(pair); counts[method] = counts.get(method, 0) + 1
            self.statusBar().showMessage(
                f"页面配对完成 · {len(s.pairs)} 对（名称 {counts.get('name',0)} / 顺序 {counts.get('order',0)} / 智能 {counts.get('smart',0)}）· 未匹配 {us_count+ut_count}", 5000
            )
            self.project._set_project_files_expanded(False)
        except Exception as exc:
            QMessageBox.critical(self, "配对失败", str(exc)); return
        finally:
            QApplication.restoreOverrideCursor(); self.project.refresh()
        if hasattr(self, "workspace"):
            self.workspace.refresh()

    def auto_pair_unordered(self):
        """Match outside filename-order intervals, with an apply/cancel preview."""
        s = self.state
        if not s.source_dir or not s.target_dir:
            QMessageBox.warning(self, "缺少输入", "请先选择旧中文版和高清日文版目录。")
            return
        if self._busy_running():
            notify(self, "请先停止或等待当前任务完成。", "warning")
            return
        from .unordered_pairing_gui import search, preview
        from .unordered_pairing import folder_snapshot
        from .workspace import resolve_page_workspace
        inputs=(s.source_dir,s.target_dir)
        active=self.project_workspace_manager.active_project
        try:
            witness=folder_snapshot(*inputs)
            result=search(self,*inputs)
        except (ValueError, OSError, RuntimeError) as exc:
            QMessageBox.warning(self, "乱序配对失败", str(exc))
            return
        if result is None:
            self.statusBar().showMessage("已取消乱序配对，原配对不变。",4500)
            return
        pairs,us,ut=result
        previous={q.target_path:q.source_path for q in s.pairs}
        current={q.target_path:q.source_path for q in pairs}
        changed={p for p in previous.keys()|current.keys() if previous.get(p)!=current.get(p)}
        affected=[q for q in [*pairs,*s.pairs] if q.target_path in changed]
        protected=bool(affected and any(
            q.target_path in s.restored_page_roots or
            resolve_page_workspace(s.output_dir or None,q).processed
            for q in affected))
        if not preview(self,pairs,us,ut,prior=len(previous),changes=len(changed),protected=protected):
            return
        try:
            unchanged=folder_snapshot(*inputs)==witness
        except OSError:
            unchanged=False
        if (not unchanged or inputs!=(s.source_dir,s.target_dir)
                or active!=self.project_workspace_manager.active_project):
            QMessageBox.warning(self, "输入已变化", "没有应用配对；请用当前目录重新运行。")
            return
        old=self.current_pair()
        wanted=old.target_path if old else None
        s.pairs=pairs; s.unmatched_source=list(us); s.unmatched_target=list(ut)
        s.selected_index=next((i for i,p in enumerate(pairs) if p.target_path==wanted),0)
        s.book_pairing_ready=True; s.restored_processed_only=False
        for p in changed:s.batch_status.pop(Path(p).name,None)
        self.load_page_marks()
        self.project._table_signature=None; self.project._thumb_signature=None
        self._save_workspace_session(active_stage="pages")
        self.project.refresh()
        self.statusBar().showMessage(f"图像核验通过 {len(pairs)} 对；未配中文 {len(us)} / 日文 {len(ut)}。",7500)
        if hasattr(self,"workspace"):self.workspace.refresh()

    def remember_selected_page(self,index: int) -> None:
        """Update the project cursor without refreshing hidden editor widgets."""
        if not self.state.pairs:
            return
        idx=max(0,min(int(index),len(self.state.pairs)-1))
        if idx==self.state.selected_index:
            return
        self.state.selected_index=idx
        manager=self.project_workspace_manager
        if manager.active_project is not None:
            try:
                manager.remember_selected_page(idx,self.state.pairs[idx])
            except (OSError,ValueError,TypeError) as exc:
                self.statusBar().showMessage(f"上次所在页保存失败：{exc}",5000)

    def set_selected_page(self, index: int, *, sync_table: bool = True):
        if not self.state.pairs:
            self.state.selected_index = 0; return
        idx = max(0, min(int(index), len(self.state.pairs)-1))
        self.remember_selected_page(idx)
        if hasattr(self, "project"):
            self.project.set_current_page(idx, sync_table=sync_table)
        self.refresh_preview()

    def current_pair(self):
        if not self.state.pairs:
            return None
        return self.state.pairs[max(0, min(self.state.selected_index, len(self.state.pairs)-1))]

    def _default_output(self):
        manager = self.project_workspace_manager
        if manager.active_project is not None:
            self.state.output_dir = str(manager.output_dir or "")
            Path(self.state.output_dir).mkdir(parents=True, exist_ok=True)
            return self.state.output_dir
        if not self.state.output_dir:
            # Headless/shortcut execution can reach here before the user
            # visits Workspace. Never scatter generated files in a generic
            # Folirina_Output folder alongside source books.
            source = self.state.target_dir or self.state.source_dir
            name = Path(source).name if source else '未命名项目'
            info = manager.create_project(name)
            self._workspace_settings().setValue(_WORKSPACE_ACTIVE_KEY, info.path)
            # Retain the current book selection; do NOT reset runtime state
            # by calling _apply_workspace_session during an active workflow.
            self.state.output_dir = str(manager.output_dir)
            self._save_workspace_session(active_stage='pages')
        # An explicit old-style output path remains readable for migration.
        return self.state.output_dir


__all__ = ["StudioProjectControllerMixin"]
