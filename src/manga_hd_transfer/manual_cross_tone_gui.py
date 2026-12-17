"""Simple rectangle-first frontend to the existing mask-only LaMa transaction."""
from __future__ import annotations

import logging
import cv2
import numpy as np
from PySide6.QtCore import QObject, QRunnable, QThreadPool, Signal
from PySide6.QtWidgets import (
    QCheckBox, QDialogButtonBox, QHBoxLayout, QLabel, QPushButton, QVBoxLayout
)

from .gui_components import StableComboBox, StableSpinBox
from .manual_cross_tone import compose, propose_masks
from .manual_raster import apply_action, selection_mask
from .manual_review_window import ReviewDialog, configure_review_window

logger = logging.getLogger(__name__)


class _PreviewSignals(QObject):
    done = Signal(object, object)
    error = Signal(str)
    finished = Signal()


class _Preview(QRunnable):
    def __init__(self, before, inputs):
        super().__init__()
        self.before, self.inputs = before, inputs
        self.signals = _PreviewSignals()

    def run(self):
        try:
            act = compose(self.before, *self.inputs)
            self.signals.done.emit(act, apply_action(self.before, act))
        except Exception as error:
            logger.exception("Cross-tone preview failed")
            self.signals.error.emit(str(error))
        finally:
            self.signals.finished.emit()


class CrossToneDialog(ReviewDialog):
    def __init__(self, book, authorization, parent=None):
        super().__init__(parent)
        from .quick_review_gui import Canvas
        self.book, self.authorization = book, authorization
        self.before = book.render()
        mask = selection_mask(self.before.shape, authorization)
        x, y, w, h = cv2.boundingRect(mask.astype(np.uint8))
        if w*h > 1_000_000 or min(w,h) < 12:
            raise ValueError("请框住一个完整文字区域，避开其他分镜或整页")
        self.sl = np.s_[y:y+h, x:x+w]
        self.local = mask[self.sl].copy()
        self.crops = {r: book.images[r][self.sl] for r in ("source","target")}
        self.limits = {"source": self.local & book.valid[self.sl], "target": self.local}
        self.action = self.candidate = self.worker = None
        self.drafts = {r: np.zeros_like(self.local) for r in self.crops}
        self.undo_stack = {r: [] for r in self.crops}
        self.black = np.zeros_like(self.local)
        self.views = {}
        self.setWindowTitle("跨底保字")
        self.resize(1150, 780)
        root = QVBoxLayout(self)
        root.addWidget(QLabel("左栏保留中文原字，中栏标记要清除的日文。先看自动草稿，不准就用加笔或减笔。"))
        controls = QHBoxLayout()
        root.addLayout(controls)
        self.suggest = QPushButton("重新建议")
        self.suggest.clicked.connect(self.reset_suggestion)
        self.mode = StableComboBox()
        for label, key in (("加笔", "add"), ("减笔", "subtract"), ("恢复建议笔画", "snap"), ("限定纯黑底", "black")):
            self.mode.addItem(label, key)
        self.mode.setToolTip("加笔/减笔只改当前栏。限定纯黑底：在中栏圈纯黑背景，只影响旧字清除蒙版。")
        self.shape_picker = StableComboBox()
        for label, key in (("画笔", "brush"), ("套索", "polygon"), ("框选", "rect")):
            self.shape_picker.addItem(label,key)
        self.radius = StableSpinBox()
        self.radius.setRange(1, 70)
        self.radius.setValue(8)
        self.radius.setPrefix("笔刷 ")
        self.original = QCheckBox("对照原结果")
        self.original.setToolTip("在生成预览后，切回修改前的成品")
        self.original.toggled.connect(self.show_result)
        self.only_mask = QCheckBox("只看蒙版")
        self.only_mask.toggled.connect(self.show_masks)
        for widget in (self.mode, self.shape_picker, self.radius, self.only_mask, self.original, self.suggest):
            controls.addWidget(widget)
        pane_row = QHBoxLayout()
        root.addLayout(pane_row, 1)
        self.edit_controls = []
        for role, label in (("source","1 中文 · 要保留"), ("target","2 日文 · 要清除"), ("result","3 结果 · 确认前不保存")):
            col = QVBoxLayout()
            pane_row.addLayout(col, 1)
            col.addWidget(QLabel(label))
            view = Canvas(role != "result")
            self.views[role] = view
            col.addWidget(view,1)
            view.display(self.crops.get(role, self.before[self.sl]))
            view.locate()
            if role != "result":
                view.drawn.connect(lambda spec, r=role: self.edit_mask(r,spec))
                undo = QPushButton("撤销此栏一笔")
                undo.clicked.connect(lambda _=False, r=role: self.undo(r))
                clear = QPushButton("清空此栏")
                clear.clicked.connect(lambda _=False, r=role: self.clear(r))
                col.addWidget(undo)
                col.addWidget(clear)
                self.edit_controls.extend((undo,clear))
        self.status = QLabel()
        self.status.setWordWrap(True)
        root.addWidget(self.status)
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Cancel | QDialogButtonBox.StandardButton.Apply)
        root.addWidget(buttons)
        self.cancel = buttons.button(QDialogButtonBox.StandardButton.Cancel)
        self.commit = buttons.button(QDialogButtonBox.StandardButton.Apply)
        self.commit.setText("应用清字与贴字")
        self.generate = buttons.addButton("预览修复", QDialogButtonBox.ButtonRole.ActionRole)
        self.generate.clicked.connect(self.preview)
        self.commit.clicked.connect(self.accept)
        buttons.rejected.connect(self.reject)
        self.radius.valueChanged.connect(self.set_tool)
        self.shape_picker.currentIndexChanged.connect(self.set_tool)
        configure_review_window(self, root, [("手动调整", [controls])], pane_row)
        # Fit the controls above the canvases, even in the embedded workbench.
        self.review_parameters.setFixedHeight(95)
        self.set_tool()
        self.suggested = {r: np.zeros_like(self.local) for r in self.crops}
        self.reset_suggestion(initial=True)

    def reset_suggestion(self, checked=False, *, initial=False):
        if self.worker is not None:
            return
        try:
            masks = propose_masks(self.crops["source"], self.crops["target"], self.local)
            for role, mask in zip(self.drafts, masks):
                if not initial:
                    self.push_undo(role)
                self.suggested[role] = mask & self.limits[role]
                self.drafts[role] = self.suggested[role].copy()
            self.black[:] = False
            self.changed("自动草稿未确认，放大看漏笔、白底和排线；重新建议可撤销。")
        except ValueError as exc:
            self.changed(f"{exc}；可用加笔手动圈字。")

    def set_tool(self,*_):
        for r in self.crops:
            self.views[r].tool = self.shape_picker.currentData()
            self.views[r].radius = self.radius.value()

    def push_undo(self, role):
        history = self.undo_stack[role]
        history.append((np.packbits(self.drafts[role], axis=None),
                        np.packbits(self.black, axis=None) if role == "target" else None))
        if len(history) > 30:
            del history[0]

    def edit_mask(self, role, spec):
        if self.worker is not None:
            return
        hit = selection_mask(self.local.shape, spec) & self.limits[role]
        mode = self.mode.currentData()
        if mode == "black":
            if role != "target":
                self.status.setText("纯黑底限定只在中栏（日文）画，不会改变中文原字。")
                return
            if not (hit & self.drafts["target"]).any():
                self.status.setText("这笔没有覆盖到日文清除蒙版。")
                return
            self.push_undo(role)
            self.black[hit] = True
            self.changed("橙色是纯黑取样区；只在红色清除蒙版内生效。不要圈到头发或灰网点。")
            return
        if mode == "snap":
            # Only keep suggested ink *inside* this gesture; leave similar
            # neighbouring strokes and the other pane untouched.
            hit &= self.suggested[role]
        if not hit.any():
            self.status.setText("这笔没有命中可用像素；可改用加笔直接补上。")
            return
        self.push_undo(role)
        self.drafts[role][hit] = mode != "subtract"
        if role == "target" and mode == "subtract":
            self.black[hit] = False
        self.changed()

    def undo(self, role):
        if self.worker is None and self.undo_stack[role]:
            draft,black = self.undo_stack[role].pop()
            mask = np.unpackbits(draft, count=self.local.size)
            if black is not None:
                self.black = np.unpackbits(black,count=self.local.size).reshape(self.local.shape).astype(bool)
            self.drafts[role] = mask.reshape(self.local.shape).astype(bool)
            self.changed("已撤销此栏最后一次操作。")

    def clear(self, role):
        if self.worker is None and self.drafts[role].any():
            self.push_undo(role)
            self.drafts[role][:] = False
            if role == "target":
                self.black[:] = False
            self.changed()

    def show_masks(self,*_):
        only = self.only_mask.isChecked()
        for role, rgb in zip(self.crops, ((57,201,109),(255,105,98))):
            view = self.views[role]
            m = self.drafts[role]
            black = (self.black & m) if role == "target" else np.zeros_like(m)
            if only:
                img = np.full_like(self.crops[role], 33)
                img[m] = rgb[::-1]
                img[black] = (40,163,253)
                view.display(img)
                view.preview_mask()
            else:
                img = self.crops[role].copy() if black.any() else self.crops[role]
                if black.any():
                    img[black] = np.rint(.55 * img[black] + .45 * np.array([40,163,253])).astype(np.uint8)
                view.display(img)
                view.preview_mask((m & ~black).astype(np.uint8)*255, color=rgb)

    def show_result(self,*_):
        image = self.before if self.candidate is None or self.original.isChecked() else self.candidate
        self.views["result"].display(image[self.sl])

    def changed(self, detail=""):
        self.action = self.candidate = None
        self.commit.setEnabled(False)
        self.original.setEnabled(False)
        ready = all(m.any() for m in self.drafts.values())
        self.generate.setEnabled(ready)
        self.show_masks()
        self.show_result()
        if not ready:
            detail = (detail + " 请用加笔补齐空白栏。").strip()
        self.status.setText(detail or "草稿已调整。检查两侧蒙版后点「预览修复」。")

    def preview(self):
        if self.worker is not None or not all(m.any() for m in self.drafts.values()):
            return
        self.action = self.candidate = None
        self.original.setChecked(False)
        self.show_result()
        masks = []
        for m in (*self.drafts.values(), self.black & self.drafts["target"]):
            full = np.zeros(self.before.shape[:2], bool)
            full[self.sl] = m
            masks.append(full)
        self.commit.setEnabled(False)
        self.original.setEnabled(False)
        self.generate.setEnabled(False)
        self.suggest.setEnabled(False)
        for item in self.edit_controls:
            item.setEnabled(False)
        self.cancel.setEnabled(False)
        for role in self.crops:
            self.views[role].editable = False
        self.status.setText("正在用 LaMa 清除标出的旧字。预览完成前不会保存。")
        self.worker = _Preview(
            self.before, (self.book.images["source"], self.book.images["target"],
                          self.book.valid, self.authorization, *masks),
        )
        self.worker.signals.done.connect(self.preview_ready)
        self.worker.signals.error.connect(self.preview_failed)
        self.worker.signals.finished.connect(self.preview_finished)
        QThreadPool.globalInstance().start(self.worker)

    def preview_ready(self, action, image):
        self.action, self.candidate = action, image
        self.show_result()
        self.status.setText("请对照原结果，检查是否有残字、白点或漏笔。确认后一次保存两项修改。")

    def preview_failed(self, message):
        self.status.setText("预览失败，原图未改：" + message)

    def preview_finished(self):
        # Workbench only accepts a completed action, never a stale preview.
        self.worker = None
        self.suggest.setEnabled(True)
        self.cancel.setEnabled(True)
        for item in self.edit_controls:
            item.setEnabled(True)
        for role in self.crops:
            self.views[role].editable = True
        self.generate.setEnabled(True)
        self.commit.setEnabled(self.action is not None)
        self.original.setEnabled(self.action is not None)

    def done(self, result):
        if self.worker is None:
            super().done(result)

    def closeEvent(self, event):
        if self.worker is not None:
            event.ignore()
        else:
            super().closeEvent(event)
