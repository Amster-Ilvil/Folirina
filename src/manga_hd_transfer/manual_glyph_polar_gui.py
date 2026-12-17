"""Qt dialog for independent glyph transfer + polarity-adaptive target cleanup."""
from __future__ import annotations

import logging
import numpy as np
from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QDialog, QVBoxLayout, QHBoxLayout, QLabel, QComboBox, QSpinBox,
    QPushButton, QCheckBox, QDialogButtonBox,
)
from .manual_raster import selection_mask, bitmap_selection, apply_action
from .manual_glyph_polar import (
    build_target_erase_mask,
    extract_source_glyph_planes,
    make_glyph_polar_action,
)
from .manual_ink_transfer import exclusion_mask


logger=logging.getLogger(__name__)
from .manual_review_window import ReviewDialog
from .gui_components import StableComboBox as QComboBox, StableSpinBox as QSpinBox

class GlyphPolarDialog(ReviewDialog):
    def __init__(self, book, authorization, parent=None):
        super().__init__(parent)
        from .quick_review_gui import Canvas

        self.book = book
        self.authorization = authorization
        self.before = book.render()
        self.action = None

        scope = selection_mask(self.before.shape, authorization)
        ys, xs = np.where(scope)
        self.box = (int(xs.min()), int(ys.min()), int(xs.max() + 1), int(ys.max() + 1))
        x, y, u, v = self.box
        if (u - x) * (v - y) > 1_000_000:
            raise ValueError("请缩小授权区（最大 100 万像素）")

        self.sl = np.s_[y:v, x:u]
        self.scope = scope
        self.crops = {r: book.images[r][self.sl].copy() for r in ("source", "target")}
        self.strokes = {"source": [], "target": [], "exclude": [], "anchor": [], "flat": []}
        self.preview_layers = {}
        self.preview_result = None
        self._subtract_history = []

        self.resize(1120, 760)
        self.setWindowTitle("字形迁移 + 极性自适应清底（独立复核）")
        root = QVBoxLayout(self)
        root.addWidget(
            QLabel(
                "左：圈选中文，自动过滤背景；中：圈选日文，自动提取旧字；需要精确手绘时可在“背景与重建”关闭对应保护。右：核对清底、前景及合成。"
            )
        )

        row1 = QHBoxLayout()
        root.addLayout(row1)
        self.tool = QComboBox()
        for label, key in [("矩形", "rect"), ("画笔", "brush"), ("套索", "polygon")]:
            self.tool.addItem(label, key)
        row1.addWidget(self.tool)
        self.radius = QSpinBox()
        self.radius.setRange(1, 150)
        self.radius.setValue(12)
        self.radius.setPrefix("画笔 ")
        row1.addWidget(self.radius)
        self.subtract = QCheckBox("减笔")
        row1.addWidget(self.subtract)
        self.exclude_mode = QCheckBox("SOURCE 排除（头发 / 水印 / 假笔画）")
        row1.addWidget(self.exclude_mode)
        tools_row = row1
        row1 = QHBoxLayout(); root.addLayout(row1)
        self.anchor_mode = QCheckBox("字芯点选（仅保留点中的笔画）")
        row1.addWidget(self.anchor_mode)
        self.anchor_group = QCheckBox("成组选择字芯")
        self.anchor_group.setToolTip("开启字芯点选后，允许用当前工具一次选择多个连通笔画；请核对前景，避免圈入排线。")
        row1.addWidget(self.anchor_group)
        self.protect_lines = QCheckBox("擦除时保护分镜线（合成允许跨框）")
        self.protect_lines.setChecked(True)
        row1.addWidget(self.protect_lines)
        self.flat_mode = QCheckBox("日文纯色直填（手绘独立区域）")
        row1.addWidget(self.flat_mode)
        self.flat_pick = QCheckBox("点选气泡白底")
        self.flat_pick.setToolTip("先标记日文旧字，再点击气泡白底；仅建议旧字与封闭白底交集。关闭后可加笔/减笔。")
        row1.addWidget(self.flat_pick)
        row1.addStretch()
        guard_row = QHBoxLayout(); root.addLayout(guard_row)
        self.source_guard = QCheckBox("中文背景保护（自动筛字芯）"); self.source_guard.setChecked(True)
        self.target_guard = QCheckBox("日文框选自动提取旧字"); self.target_guard.setChecked(True)
        self.restore_master = QCheckBox("重建授权区（恢复日文母版）")
        self.restore_master.setToolTip("会恢复授权区内旧编辑；仅在 Direct 背景损坏时开启。请核对预览。")
        for w in (self.source_guard,self.target_guard,self.restore_master):guard_row.addWidget(w)
        self.flat_black = QCheckBox("手绘纯色区用黑色（就近取样）")
        self.flat_black.setToolTip("仅影响独立手绘纯色蒙版；黑色请避开头发和分镜线。")
        guard_row.addWidget(self.flat_black)
        guard_row.addStretch()

        row2 = QHBoxLayout()
        root.addLayout(row2)
        self.polarity = QComboBox()
        for label, key in [("极性：自动", "auto"), ("深色字芯", "dark"), ("浅色字芯", "light")]:
            self.polarity.addItem(label, key)
        row2.addWidget(self.polarity)
        self.high = QSpinBox()
        self.high.setRange(60, 250)
        self.high.setValue(195)
        self.high.setPrefix("字芯阈 ")
        row2.addWidget(self.high)
        self.halo = QSpinBox()
        self.halo.setRange(-1, 10)
        self.halo.setValue(-1)
        self.halo.setPrefix("白边 ")
        self.halo.setSpecialValueText("白边 自动")
        row2.addWidget(self.halo)
        self.source_halo = QCheckBox("参考原白边（实验）")
        self.source_halo.setToolTip("仅保留贴近选中字芯的亮色证据；白边数值为最大半径，不复制中文背景。")
        row2.addWidget(self.source_halo)
        self.white_paper_ink = QCheckBox("白底细字（无描边）")
        row2.addWidget(self.white_paper_ink)
        self.rim = QSpinBox()
        self.rim.setRange(2, 18)
        self.rim.setValue(10)
        self.rim.setPrefix("日文白边上限 ")
        row2.addWidget(self.rim)
        self.preview_mode = QComboBox()
        for label,key in [("合成结果", "result"),("只看清底", "cleaned"),("只看中文前景", "foreground")]: self.preview_mode.addItem(label,key)
        row2.addWidget(self.preview_mode)
        self.preview_mode.currentIndexChanged.connect(self.show_preview)
        row2.addStretch()

        self.views = {}
        panel = QHBoxLayout()
        root.addLayout(panel, 1)
        for role, label in [
            ("source", "配准中文 · 字形 / 排除蒙版"),
            ("target", "高清日文 · 极性自适应清底"),
            ("result", "候选预览"),
        ]:
            col = QVBoxLayout()
            panel.addLayout(col, 1)
            col.addWidget(QLabel(label))
            canvas = Canvas(role != "result")
            self.views[role] = canvas
            col.addWidget(canvas, 1)
            canvas.display(self.before[self.sl] if role == "result" else self.crops[role])
            canvas.locate()
            if role != "result":
                canvas.drawn.connect(lambda a, r=role: self._add_stroke(r, a))
                b_undo = QPushButton("撤销一笔")
                b_undo.clicked.connect(lambda _, r=role: self._undo_stroke(r))
                col.addWidget(b_undo)
                b_clr = QPushButton("清空此层")
                b_clr.clicked.connect(lambda _, r=role: self._clear_strokes(r))
                col.addWidget(b_clr)
            else:
                self.result_subtract=QCheckBox("候选减笔（恢复清底层）")
                self.result_subtract.setEnabled(False)
                self.result_subtract.toggled.connect(self._sync_tool)
                col.addWidget(self.result_subtract)
                self.result_undo=QPushButton("撤销候选减笔")
                self.result_undo.setEnabled(False)
                self.result_undo.clicked.connect(self.undo_preview_subtract)
                col.addWidget(self.result_undo)
                canvas.drawn.connect(self.subtract_candidate)

        self.status = QLabel("请分别标记中文正文与需清除的日文旧字。")
        self.status.setWordWrap(True)
        root.addWidget(self.status)

        buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Apply | QDialogButtonBox.StandardButton.Cancel
        )
        root.addWidget(buttons)
        self.commit = buttons.button(QDialogButtonBox.StandardButton.Apply)
        self.commit.setText("确认应用")
        self.commit.setEnabled(False)
        self.commit.clicked.connect(self.accept)
        buttons.rejected.connect(self.reject)
        self.generate = buttons.addButton("生成真实 LaMa 预览", QDialogButtonBox.ButtonRole.ActionRole)
        self.generate.clicked.connect(self.preview)

        self.tool.currentIndexChanged.connect(self._sync_tool)
        self.radius.valueChanged.connect(self._sync_tool)
        self.anchor_mode.toggled.connect(self._sync_tool)
        self.anchor_group.toggled.connect(self._sync_tool)
        self.flat_pick.toggled.connect(self._sync_tool)
        self.flat_pick.toggled.connect(self.refresh)
        self.flat_mode.toggled.connect(self._sync_tool)
        for w in (self.exclude_mode, self.protect_lines, self.anchor_mode, self.source_halo, self.flat_mode, self.white_paper_ink,self.source_guard,self.target_guard,self.restore_master,self.flat_black):
            w.toggled.connect(self.refresh)
        self.polarity.currentIndexChanged.connect(self.refresh)
        for w in (self.high, self.halo, self.rim):
            w.valueChanged.connect(self.refresh)
        from .manual_review_window import configure_review_window
        configure_review_window(self, root, [("选区与字芯", [tools_row, row1]), ("背景与重建", [guard_row]), ("极性与预览", [row2])], panel)
        self._sync_tool()
        self.refresh()

    def _sync_tool(self, *_):
        if hasattr(self,'result_subtract'):
            c=self.views['result'];c.editable=self.result_subtract.isChecked() and self.preview_result is not None
            c.tool=self.tool.currentData();c.radius=self.radius.value()
        for r in ("source", "target"):
            self.views[r].tool = self.tool.currentData()
            self.views[r].radius = self.radius.value()
        if self.flat_mode.isChecked() and self.flat_pick.isChecked():
            self.views["target"].tool = "brush"
            self.views["target"].radius = 1
        if self.anchor_mode.isChecked() and not self.exclude_mode.isChecked() and not self.anchor_group.isChecked():
            self.views["source"].tool = "brush"
            self.views["source"].radius = 1

    def _target_role(self, role: str) -> str:
        if role == "source":
            if self.exclude_mode.isChecked(): return "exclude"
            if self.anchor_mode.isChecked(): return "anchor"
        if role == "target" and self.flat_mode.isChecked(): return "flat"
        return role

    def _add_stroke(self, role: str, sel: dict):
        key = self._target_role(role)
        if len(self.strokes[key]) >= 128:
            self.status.setText("单层最多 128 笔，请先撤销或清空。")
            return
        if key == "flat" and self.flat_pick.isChecked():
            try:
                from .manual_bubble_scope import suggest_white_paper
                tgt = self._full_selection("target")
                if self.flat_black.isChecked(): raise ValueError("黑底请使用手绘纯色区，不能使用白底吸附")
                if tgt is None: raise ValueError("请先标记需要清除的日文旧字")
                erase, _ = build_target_erase_mask(
                    self.book.images["target"], selection_mask(self.before.shape, tgt), self.scope,
                    max_rim_px=self.rim.value(), protect_panel_lines=self.protect_lines.isChecked(), protect_background=self.target_guard.isChecked())
                pts=sel.get("points", [])
                if not pts: raise ValueError("请点击气泡内白底")
                candidate=suggest_white_paper(self.crops["target"], self.scope[self.sl], erase[self.sl], tuple(pts[0]))
                sel=bitmap_selection(candidate)
            except ValueError as e:
                self.status.setText(str(e)); return
        self.strokes[key].append((sel, self.subtract.isChecked()))
        self.refresh()

    def _undo_stroke(self, role: str):
        key = self._target_role(role)
        if self.strokes[key]:
            self.strokes[key].pop()
        self.refresh()

    def _clear_strokes(self, role: str):
        self.strokes[self._target_role(role)].clear()
        self.refresh()

    def _local_mask(self, key: str) -> np.ndarray:
        shape = self.crops["source"].shape[:2]
        m = np.zeros(shape, bool)
        for sel, sub in self.strokes[key]:
            m[selection_mask(shape, sel)] = not sub
        return m

    def _full_selection(self, key: str) -> dict | None:
        loc = self._local_mask(key)
        if not loc.any():
            return None
        full = np.zeros(self.scope.shape, bool)
        full[self.sl] = loc
        return bitmap_selection(full)

    def refresh(self, *_):
        self._subtract_history.clear()
        self.result_subtract.setChecked(False);self.result_subtract.setEnabled(False);self.result_undo.setEnabled(False)
        self.action = None
        self.preview_result = None
        self.preview_layers = {}
        self.commit.setEnabled(False)
        self.views["result"].display(self.before[self.sl])
        self.views["result"].preview_mask()
        src_sel = self._full_selection("source")
        tgt_sel = self._full_selection("target")
        ex_sel = self._full_selection("exclude")

        self._sync_tool()
        src_vis = self._local_mask(self._target_role("source"))
        self.views["source"].preview_mask(src_vis.astype(np.uint8) * 255)

        try:
            excluded = exclusion_mask(self.before.shape, self.authorization, ex_sel)
            tgt_seed = selection_mask(self.before.shape, tgt_sel) if tgt_sel else np.zeros(self.scope.shape, bool)
            erase, _ = build_target_erase_mask(
                self.book.images["target"],
                tgt_seed,
                self.scope,
                max_rim_px=self.rim.value(),
                protect_panel_lines=self.protect_lines.isChecked(),
                protect_background=self.target_guard.isChecked(),
            )
            flat_sel = self._full_selection("flat")
            flat = selection_mask(self.before.shape, flat_sel) & self.scope if flat_sel else np.zeros(self.scope.shape,bool)
            self.views["target"].preview_mask((flat if self.flat_mode.isChecked() else erase)[self.sl].astype(np.uint8) * 255)
            if src_sel is None:
                self.generate.setEnabled(False)
                self.status.setText(f"日文清除 {int(erase.sum())} px；请圈选中文正文。")
                return
            src_seed = selection_mask(self.before.shape, src_sel)
            anchor_sel = self._full_selection("anchor")
            if self.anchor_mode.isChecked() and anchor_sel is None:
                raise ValueError("请点击中文笔画内部；可取消点选模式恢复普通选区")
            ink, halo, meta = extract_source_glyph_planes(
                self.book.images["source"],
                self.book.images["target"],
                src_seed,
                self.scope,
                valid=self.book.valid,
                excluded=excluded,
                polarity=self.polarity.currentData(),
                high=self.high.value(),
                halo_radius=self.halo.value(),
                halo_mode="source" if self.source_halo.isChecked() else "procedural",
                white_paper_ink=self.white_paper_ink.isChecked(),
                source_anchors=selection_mask(self.before.shape, anchor_sel) if self.anchor_mode.isChecked() else None,
                protect_background=self.source_guard.isChecked(),
            )
            self.views["result"].preview_mask(np.maximum(ink, halo)[self.sl])
            self.status.setText(
                f"中文芯 {int((ink > 0).sum())} px · 描边 {meta['effective_halo_radius']}px · "
                f"连通域 {meta['selected_components']}/{meta['candidate_components']} · 日文清除 {int(erase.sum())} px · 纯色 {int(flat.sum())} px · 极性冲突={'是' if meta['polarity_conflict'] else '否'}。"
            )
            self.generate.setEnabled(True)
        except Exception as e:
            self.generate.setEnabled(False)
            self.status.setText(str(e) + "；如自动提取遗漏，可关闭相应背景保护并精确手绘或点选。")

    def preview(self):
        self._subtract_history.clear()
        self.result_subtract.setChecked(False);self.result_subtract.setEnabled(False);self.result_undo.setEnabled(False)
        self.action = None
        self.commit.setEnabled(False)
        self.generate.setEnabled(False)
        self.status.setText("正在运行真实 LaMa 清底并合成字形…")
        self.repaint()
        try:
            self.preview_layers = {}
            a = make_glyph_polar_action(
                self.before,
                self.book.images["source"],
                self.book.images["target"],
                self.authorization,
                self._full_selection("source"),
                self._full_selection("target"),
                valid=self.book.valid,
                source_exclusion=self._full_selection("exclude"),
                source_anchor_selection=self._full_selection("anchor") if self.anchor_mode.isChecked() else None,
                polarity=self.polarity.currentData(),
                high=self.high.value(),
                halo_radius=self.halo.value(),
                halo_mode="source" if self.source_halo.isChecked() else "procedural",
                white_paper_ink=self.white_paper_ink.isChecked(),
                max_rim_px=self.rim.value(),
                protect_panel_lines=self.protect_lines.isChecked(),
                flat_selection=self._full_selection("flat"),
                preview_layers=self.preview_layers,
                protect_source_background=self.source_guard.isChecked(),
                protect_target_background=self.target_guard.isChecked(),
                restore_master=self.restore_master.isChecked(),
                flat_value=0 if self.flat_black.isChecked() else 255,
            )
            out = apply_action(self.before, a)
            self.preview_result = out
            self.show_preview()
            self.action = a
            self.commit.setEnabled(True)
            self.result_subtract.setEnabled(True)
            d = a["glyph_polar_diagnostics"]
            self.status.setText(
                f"预览就绪：写入 {d['write_pixels']} px（纯色 {d['flat_fill_pixels']} / AI {d['ai_pixels']} / 字芯 {d['ink_pixels']}）。请切换清底与前景核对。"
            )
        except Exception as e:
            logger.exception('Glyph polar preview failed')
            self.status.setText(str(e))
        finally:
            self.generate.setEnabled(True)


    def subtract_candidate(self, sel):
        if not self.result_subtract.isChecked() or self.action is None or self.preview_result is None:return
        if len(self._subtract_history)>=16:self.status.setText('最多16次候选减笔，请确认或撤销');return
        if self.preview_mode.currentData()=='cleaned':self.status.setText('请在合成结果或中文前景视图中减笔');return
        try:
            from .manual_glyph_polar import subtract_preview_glyph
            local=selection_mask(self.crops['source'].shape,sel);full=np.zeros_like(self.scope);full[self.sl]=local
            old=(self.action,self.preview_result,self.preview_layers)
            a,out,layers=subtract_preview_glyph(self.before,self.action,self.preview_result,self.preview_layers,bitmap_selection(full))
            self._subtract_history.append(old);self.action=a;self.preview_result=out;self.preview_layers=layers
            self.result_undo.setEnabled(True);self.show_preview();self.status.setText('已仅减去圈选的迁移字形及描边，恢复本次清底层；无须重新运行 LaMa。')
        except Exception as exc:self.status.setText(str(exc))

    def undo_preview_subtract(self):
        if not self._subtract_history:return
        self.action,self.preview_result,self.preview_layers=self._subtract_history.pop()
        self.result_undo.setEnabled(bool(self._subtract_history));self.show_preview();self.status.setText('已撤销上一次候选减笔。')

    def show_preview(self, *_):
        if self.preview_result is None:
            return
        mode = self.preview_mode.currentData()
        if mode == 'cleaned':
            out = self.preview_layers['cleaned'][self.sl]
        elif mode == 'foreground':
            a = self.preview_layers['ink'][self.sl].astype(np.uint32)[:,:,None]
            h = self.preview_layers['halo'][self.sl].astype(np.uint32)[:,:,None]
            base = np.full(self.crops['source'].shape, 128, np.uint32)
            bg = (base*(255-h)+252*h+127)//255
            out = ((bg*(255-a)+15*a+127)//255).astype(np.uint8)
        else:
            out = self.preview_result[self.sl]
        self.views['result'].display(out)
        self.views['result'].preview_mask()
