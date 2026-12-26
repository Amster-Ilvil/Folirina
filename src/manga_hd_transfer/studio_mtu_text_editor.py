from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import QPointF, Qt, Signal, QRectF
from PySide6.QtGui import (QBrush, QColor, QCursor, QPen, QPolygonF, QTransform,
                           QPixmap, QPainter, QPainterPath, QFont, QFontMetricsF,
                           QImage)
from PySide6.QtWidgets import (
    QFormLayout, QGraphicsItem, QGraphicsRectItem,
    QHBoxLayout, QLabel, QListWidget, QMessageBox, QPlainTextEdit, QPushButton,
    QScrollArea, QSizePolicy, QVBoxLayout, QWidget, 
    QColorDialog, QLineEdit, QComboBox, QCheckBox,
)
from .gui_components import StableSpinBox as QSpinBox, StableDoubleSpinBox as QDoubleSpinBox

from .gui_components import Card, ImageView
from .gui_dialogs import confirm_action
from .gui_workers import PageActionWorker
from .modes.mtu_replace.text_review import TextBoxEdit, box_text, load_text_boxes, save_text_boxes
from .modes.mtu_replace.layout_safety import analyze_layout
from .reference_hover_preview import ReferenceHoverPreview
from .studio_review_views import RegionSelectView


class TextBoxCanvas(ImageView):
    box_clicked = Signal(int)
    box_dragged = Signal(QPointF)
    resize_started = Signal(int, int)
    box_resized = Signal(QPointF)
    _drag_point = None
    _resizing = False

    def mousePressEvent(self, event):
        if event.button() == Qt.MouseButton.LeftButton:
            item = self.itemAt(event.position().toPoint())
            index = item.data(0) if item is not None else None
            if isinstance(index, int):
                self.box_clicked.emit(index)
                self._drag_point = self.mapToScene(event.position().toPoint())
                corner = item.data(1)
                self._resizing = isinstance(corner, int)
                if self._resizing:
                    self.resize_started.emit(index, corner)
                event.accept()
                return
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event):
        if self._drag_point is not None and event.buttons() & Qt.MouseButton.LeftButton:
            point = self.mapToScene(event.position().toPoint())
            delta = point - self._drag_point
            if self._resizing:
                self.box_resized.emit(delta)
            else:
                self.box_dragged.emit(delta)
                self._drag_point = point
            event.accept()
            return
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event):
        if self._drag_point is not None and event.button() == Qt.MouseButton.LeftButton:
            self._drag_point = None
            self._resizing = False
            event.accept()
            return
        super().mouseReleaseEvent(event)


class MTUTextEditor(QWidget):
    saved = Signal(object)
    finished = Signal()

    def __init__(self, parent, page: Path, config):
        super().__init__(parent)
        self.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Ignored)
        self.page = page
        self.config = config
        self.snapshot = load_text_boxes(page)
        self.changes: dict[int, TextBoxEdit] = {}
        self._undo: list[dict[int, TextBoxEdit]] = []
        self._redo: list[dict[int, TextBoxEdit]] = []
        self._current_color = (0, 0, 0)
        self._copied_style = None
        self.worker = None
        self._resize_start = None
        self._background_preview = QImage(str(page / "mtu_inpainted.png"))
        self._last_preflight = {"warnings": [], "blocking": []}
        root = QVBoxLayout(self)
        root.setContentsMargins(10, 10, 10, 10)
        root.setSpacing(7)
        layout = QHBoxLayout()
        root.addLayout(layout, 1)

        self.references = QWidget()
        self.references.setFixedWidth(180)
        reference_layout = QVBoxLayout(self.references)
        reference_layout.setContentsMargins(0, 0, 0, 0)
        for title, filename in (("高清日文原图", "target_original.png"), ("旧版中文参考", "source_original.png")):
            path = page / filename
            if not path.is_file():
                continue
            card = Card(title)
            card.layout.setContentsMargins(6, 6, 6, 6)
            view = RegionSelectView(path, editable=False, parent=card)
            view.setMinimumSize(0, 96)
            card.layout.addWidget(view, 1)
            ReferenceHoverPreview(view, title)
            reference_layout.addWidget(card, 1)
        self._has_references = bool(reference_layout.count())
        self.references.setVisible(self._has_references)
        layout.addWidget(self.references)

        canvas_card = Card()
        canvas_card.layout.setContentsMargins(6, 6, 6, 6)
        canvas_card.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self.canvas = TextBoxCanvas(zoomable=True)
        toolbar = QHBoxLayout()
        title = QLabel("MTU 文本编辑 · 当前结果")
        title.setObjectName("sectionTitle")
        title.setWordWrap(True)
        title.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        toolbar.addWidget(title, 1)
        for label, action in (
            ("−", lambda: self.canvas.zoom_by(0.8)),
            ("100%", self.canvas.actual_size),
            ("＋", lambda: self.canvas.zoom_by(1.25)),
            ("适应窗口", self.canvas.fit_to_window),
        ):
            button = QPushButton(label)
            button.clicked.connect(lambda _checked=False, action=action: action())
            toolbar.addWidget(button)
        canvas_card.layout.addLayout(toolbar)
        canvas_card.layout.addWidget(self.canvas, 1)
        layout.addWidget(canvas_card, 1)

        inspector = QScrollArea()
        inspector.setFixedWidth(282)
        inspector.setWidgetResizable(True)
        inspector.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        side_card = Card("文本框")
        inspector.setWidget(side_card)
        layout.addWidget(inspector)
        side = side_card.layout
        hint = QLabel("拖动移动，拖动四角缩放。下方为 Qt 近似草稿预览，最终仍以 MTU 排版为准。")
        hint.setWordWrap(True)
        side.addWidget(hint)
        self.boxes = QListWidget()
        self.boxes.setMaximumHeight(138)
        side.addWidget(self.boxes)
        self.text = QPlainTextEdit()
        self.text.setPlaceholderText("修改文字，回车分行")
        self.text.setMaximumHeight(115)
        side.addWidget(self.text)
        fields = QFormLayout()
        self.font_size = QSpinBox()
        self.font_size.setRange(1, 2048)
        self.font_size.setSuffix(" px")
        self.stroke_width = QDoubleSpinBox()
        self.stroke_width.setDecimals(3)
        self.stroke_width.setSingleStep(0.01)
        self.stroke_width.setRange(0.0, 2.0)
        self.stroke_width.setToolTip("MTU 描边宽度相对字高的比例；0 表示无描边。")
        self.angle = QDoubleSpinBox()
        self.angle.setRange(-180, 180)
        self.angle.setDecimals(1)
        self.angle.setSuffix("°")
        self.angle.setToolTip("0° 为正向；正数顺时针，负数逆时针。文字方向在上方单独选择。")
        self.straighten_button = QPushButton("转正")
        self.straighten_button.setToolTip("把当前文字框的旋转角设为 0°。")
        self.straighten_button.clicked.connect(lambda: self.angle.setValue(0))
        angle_row = QHBoxLayout()
        angle_row.addWidget(self.angle, 1)
        angle_row.addWidget(self.straighten_button)
        self.line_spacing = QDoubleSpinBox()
        self.line_spacing.setRange(0.5, 3.0)
        self.line_spacing.setDecimals(2)
        self.line_spacing.setSingleStep(0.05)
        self.line_spacing.setToolTip("真实 MTU 行间距倍率；1.0 表示原始间距。")
        self.letter_spacing = QDoubleSpinBox()
        self.letter_spacing.setRange(0.5, 3.0)
        self.letter_spacing.setDecimals(2)
        self.letter_spacing.setSingleStep(0.05)
        self.letter_spacing.setToolTip("真实 MTU 字间距倍率；1.0 表示原始间距。")
        self.direction = QComboBox()
        for title, value in (("竖排", "v"), ("横排", "h"), ("自动", "auto")):
            self.direction.addItem(title, value)
        self.alignment = QComboBox()
        for title, value in (("居中", "center"), ("左对齐", "left"), ("右对齐", "right"), ("自动", "auto")):
            self.alignment.addItem(title, value)
        self.font_family = QLineEdit()
        self.font_family.setPlaceholderText("保留原区域字体")
        self.font_family.setToolTip("MTU 字体名称或已安装字体的路径；不会安装或下载字体。")
        self.color_button = QPushButton("选择字色…")
        self.color_button.setToolTip("设置 MTU 实际渲染的文字颜色。")
        self.color_button.clicked.connect(self._choose_color)
        self.center_x = QDoubleSpinBox()
        self.center_y = QDoubleSpinBox()
        for field in (self.center_x, self.center_y):
            field.setDecimals(2)
            field.setSuffix(" px")
        fields.addRow("字号", self.font_size)
        fields.addRow("描边比例", self.stroke_width)
        fields.addRow("行距倍率", self.line_spacing)
        fields.addRow("字距倍率", self.letter_spacing)
        fields.addRow("文字方向", self.direction)
        fields.addRow("排版对齐", self.alignment)
        fields.addRow("文字旋转", angle_row)
        fields.addRow("字体", self.font_family)
        fields.addRow("文字颜色", self.color_button)
        fields.addRow("中心 X", self.center_x)
        fields.addRow("中心 Y", self.center_y)
        side.addLayout(fields)
        self.edit_fields = (self.text, self.font_size, self.stroke_width, self.angle,
                            self.font_family, self.center_x, self.center_y,
                            self.line_spacing, self.letter_spacing, self.direction,
                            self.alignment)
        tools = QHBoxLayout()
        self.fit_button = QPushButton("保守缩字号")
        self.fit_button.setToolTip("根据文字框尺寸建议缩小字号，避免顶出边界；仍需用 MTU 校对。")
        self.fit_button.clicked.connect(self._fit_font_size)
        self.reset_box_button = QPushButton("恢复本框")
        self.reset_box_button.clicked.connect(self._reset_box)
        tools.addWidget(self.fit_button)
        tools.addWidget(self.reset_box_button)
        side.addLayout(tools)
        style_tools = QHBoxLayout()
        self.copy_style_button = QPushButton("复制本框样式")
        self.paste_style_button = QPushButton("应用已复制样式")
        self.paste_style_button.setEnabled(False)
        self.copy_style_button.clicked.connect(self._copy_style)
        self.paste_style_button.clicked.connect(self._paste_style)
        style_tools.addWidget(self.copy_style_button)
        style_tools.addWidget(self.paste_style_button)
        side.addLayout(style_tools)
        self.preview_title = QLabel("局部预览 · Qt 近似（非 MTU 最终渲染）")
        self.preview_title.setWordWrap(True)
        side.addWidget(self.preview_title)
        self.local_preview = QLabel()
        self.local_preview.setMinimumHeight(175)
        self.local_preview.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.local_preview.setToolTip("只用于预判行距、字号、颜色及文字框位置；结果以真实 MTU 渲染为准。")
        side.addWidget(self.local_preview)
        # Put the approximate preview beside the translation text, not below
        # a long controls panel where it is invisible without scrolling.
        side.removeWidget(self.preview_title)
        side.removeWidget(self.local_preview)
        position=side.indexOf(self.text)+1
        side.insertWidget(position,self.preview_title)
        side.insertWidget(position+1,self.local_preview)
        self.layout_warning = QLabel()
        self.layout_warning.setWordWrap(True)
        self.layout_warning.setToolTip("相邻框重叠或越界时，保存会阻止危险覆盖。")
        side.addWidget(self.layout_warning)
        self.status = QLabel()
        self.status.setWordWrap(True)
        buttons = QHBoxLayout()
        root.addLayout(buttons)
        buttons.addWidget(self.status, 1)
        self.undo_button = QPushButton("撤销")
        self.redo_button = QPushButton("重做")
        buttons.addWidget(self.undo_button)
        buttons.addWidget(self.redo_button)
        self.undo_button.clicked.connect(self._undo_change)
        self.redo_button.clicked.connect(self._redo_change)
        self.apply_button = QPushButton("保存并重新排版")
        self.apply_button.setObjectName("primary")
        self.close_button = QPushButton("完成")
        buttons.addWidget(self.apply_button)
        self.hybrid_button=QPushButton("生成 MTU 混合候选")
        self.hybrid_button.clicked.connect(self._open_hybrid)
        buttons.addWidget(self.hybrid_button)
        buttons.addWidget(self.close_button)
        self.boxes.currentRowChanged.connect(self._select)
        self.canvas.box_clicked.connect(self.boxes.setCurrentRow)
        self.canvas.box_dragged.connect(self._move_box)
        self.canvas.resize_started.connect(self._start_resize)
        self.canvas.box_resized.connect(self._resize_box)
        self.text.textChanged.connect(self._edit)
        for field in (self.font_size, self.stroke_width, self.angle, self.center_x, self.center_y):
            field.valueChanged.connect(self._edit)
        self.font_family.textChanged.connect(self._edit)
        self.line_spacing.valueChanged.connect(self._edit)
        self.letter_spacing.valueChanged.connect(self._edit)
        self.direction.currentIndexChanged.connect(self._edit)
        self.alignment.currentIndexChanged.connect(self._edit)
        self.apply_button.clicked.connect(self._apply)
        self.close_button.clicked.connect(self.request_close)
        self._reload_view(0)

    def _open_hybrid(self):
        if self.worker is not None or self.changes:
            QMessageBox.information(self,"MTU 混合候选","请先保存或撤销当前未保存的编辑，再打开候选。")
            return
        from .structured_mtu_gui import StructuredMTUDialog
        dialog=StructuredMTUDialog(self.config,self.page,self.page/'source_original.png',self.page/'target_original.png',self)
        dialog.mode.setCurrentIndex(dialog.mode.findData('mask'))
        dialog.load_mtu_workspace()
        dialog.exec()

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self.references.setVisible(self._has_references and event.size().width() >= 840)

    def _reload_view(self, selected: int):
        rows, saved, _, _ = self.snapshot
        if not self.canvas.set_image(self.page / "final.png"):
            raise ValueError("无法读取本页最终结果。")
        bounds = self.canvas.sceneRect()
        self.center_x.setRange(0, max(0, bounds.width() - 1))
        self.center_y.setRange(0, max(0, bounds.height() - 1))
        self.outlines = {}
        self.resize_handles = {}
        self.boxes.blockSignals(True)
        self.boxes.clear()
        for index, original in enumerate(rows):
            row = saved.get(str(index), {}).get("region", original)
            self.boxes.addItem(self._label(index, box_text(index, original, saved)))
            entry = self.boxes.item(index)
            if "render_box_rect_local" not in row:
                entry.setFlags(entry.flags() & ~Qt.ItemFlag.ItemIsEnabled)
                entry.setToolTip("此框缺少 MTU 排版坐标，请重新处理该页。")
                continue
            x0, y0, x1, y1 = row["render_box_rect_local"]
            cx, cy = row["center"]
            transform = QTransform().translate(cx, cy).rotate(float(row.get("angle", 0)))
            polygon = QPolygonF([transform.map(QPointF(x, y))
                                 for x, y in ((x0, y0), (x1, y0), (x1, y1), (x0, y1))])
            item = self.canvas.scene().addPolygon(polygon)
            item.setBrush(QBrush(QColor(0, 0, 0, 1)))
            item.setData(0, index)
            item.setCursor(QCursor(Qt.CursorShape.SizeAllCursor))
            item.setTransformOriginPoint(cx, cy)
            self.outlines[index] = item
            handles = []
            for corner, point in enumerate(polygon):
                handle = QGraphicsRectItem(-5, -5, 10, 10, item)
                handle.setFlag(QGraphicsItem.GraphicsItemFlag.ItemIgnoresTransformations)
                handle.setPos(point)
                handle.setBrush(QBrush(QColor("white")))
                handle.setPen(QPen(QColor("#1680d6")))
                handle.setData(0, index)
                handle.setData(1, corner)
                cursor = Qt.CursorShape.SizeFDiagCursor if corner % 2 == 0 else Qt.CursorShape.SizeBDiagCursor
                handle.setCursor(QCursor(cursor))
                handles.append(handle)
            self.resize_handles[index] = handles
        self.boxes.blockSignals(False)
        selected = selected if selected in self.outlines else next(iter(self.outlines), -1)
        self.boxes.setCurrentRow(selected)
        self._select(selected)

    @staticmethod
    def _label(index: int, text: str) -> str:
        return f"{index + 1}. {' '.join(text.split())[:45]}"

    def _select(self, index: int):
        valid = index in self.outlines
        for field in self.edit_fields:
            field.blockSignals(True)
        if valid:
            change = self.changes.get(index) or self._original_edit(index)
            self.text.setPlainText(change.text)
            self.font_size.setValue(change.font_size)
            self.center_x.setValue(change.center[0])
            self.center_y.setValue(change.center[1])
            self.stroke_width.setValue(float(change.stroke_width or 0))
            self.angle.setValue(float(change.angle or 0))
            self.font_family.setText(change.font_family or "")
            self.line_spacing.setValue(float(change.line_spacing if change.line_spacing is not None else 1.0))
            self.letter_spacing.setValue(float(change.letter_spacing if change.letter_spacing is not None else 1.0))
            self.direction.setCurrentIndex(max(0,self.direction.findData(change.direction or "auto")))
            self.alignment.setCurrentIndex(max(0,self.alignment.findData(change.alignment or "auto")))
            self._current_color = tuple(change.fg_color or (0, 0, 0))
        else:
            self.text.clear()
        for field in self.edit_fields:
            field.blockSignals(False)
            field.setEnabled(valid and self.worker is None)
        self.color_button.setEnabled(valid and self.worker is None)
        self.fit_button.setEnabled(valid and self.worker is None)
        self.straighten_button.setEnabled(valid and self.worker is None)
        self.reset_box_button.setEnabled(valid and self.worker is None)
        self.copy_style_button.setEnabled(valid and self.worker is None)
        self.paste_style_button.setEnabled(valid and self.worker is None and self._copied_style is not None)
        self._update_color_button()
        for i, item in self.outlines.items():
            pen = QPen(QColor("#1680d6" if i == index else "#13a086"))
            pen.setCosmetic(True)
            pen.setWidth(3 if i == index else 1)
            item.setPen(pen)
            item.setZValue(2 if i == index else 1)
            for handle in self.resize_handles[i]:
                handle.setVisible(i == index)
        self._update_buttons()
        self._refresh_preflight()
        self._preview_selected()

    def _original_edit(self, index: int) -> TextBoxEdit:
        rows, saved, _, _ = self.snapshot
        row = saved.get(str(index), {}).get("region", rows[index])
        x, y = row["center"]
        color = row.get("fg_colors", (0, 0, 0))
        return TextBoxEdit(
            box_text(index, rows[index], saved), int(row["font_size"]),
            (round(x, 2), round(y, 2)),
            float(row.get("stroke_width", 0.2)), float(row.get("angle", 0)),
            tuple(int(c) for c in color), str(row.get("font_family") or ""),
            float(row.get("line_spacing") or 1.0),
            float(row.get("letter_spacing") or 1.0),
            {"vertical": "v", "horizontal": "h"}.get(str(row.get("direction") or "auto"),str(row.get("direction") or "auto")),
            str(row.get("alignment") or "auto"),
        )

    def _move_box(self, delta: QPointF):
        if self.worker is not None or self.boxes.currentRow() not in self.outlines:
            return
        center = QPointF(self.center_x.value(), self.center_y.value()) + delta
        self._set_geometry(center, self.font_size.value())

    def _start_resize(self, index: int, corner: int):
        item = self.outlines[index]
        polygon = item.polygon()
        anchor = item.mapToScene(polygon[(corner + 2) % 4])
        diagonal = item.mapToScene(polygon[corner]) - anchor
        center = QPointF(self.center_x.value(), self.center_y.value())
        self._resize_start = (anchor, diagonal, center, self.font_size.value())

    def _resize_box(self, delta: QPointF):
        if self.worker is not None or self._resize_start is None:
            return
        anchor, diagonal, center, size = self._resize_start
        length_squared = QPointF.dotProduct(diagonal, diagonal)
        if length_squared <= 0:
            return
        scale = 1.0 + QPointF.dotProduct(delta, diagonal) / length_squared
        new_size = min(self.font_size.maximum(), max(self.font_size.minimum(), round(size * scale)))
        self._set_geometry(anchor + (center - anchor) * (new_size / size), new_size)

    def _set_geometry(self, center: QPointF, size: int):
        for field in self.edit_fields[1:]:
            field.blockSignals(True)
        self.font_size.setValue(size)
        self.center_x.setValue(center.x())
        self.center_y.setValue(center.y())
        for field in self.edit_fields[1:]:
            field.blockSignals(False)
        self._edit()

    def _update_color_button(self):
        r, g, b = self._current_color
        fg = "#ffffff" if (r * 299 + g * 587 + b * 114) < 130000 else "#000000"
        self.color_button.setText(f"#{r:02X}{g:02X}{b:02X} · 选择字色")
        self.color_button.setStyleSheet(
            f"background-color: rgb({r},{g},{b}); color: {fg};"
        )

    def _choose_color(self):
        if self.worker is not None or self.boxes.currentRow() not in self.outlines:
            return
        selected = QColorDialog.getColor(QColor(*self._current_color), self, "选择 MTU 文字颜色")
        if selected.isValid():
            self._current_color = (selected.red(), selected.green(), selected.blue())
            self._update_color_button()
            self._edit()

    def _show_changed_geometry(self, index: int, change: TextBoxEdit):
        original = self._original_edit(index)
        outline = self.outlines[index]
        # Polygon vertices are already in scene/image coordinates.  Without
        # setting a center origin, setScale() grows the box from page (0,0).
        outline.setTransformOriginPoint(QPointF(*original.center))
        outline.setScale(change.font_size / max(1, original.font_size))
        outline.setPos(change.center[0] - original.center[0],
                       change.center[1] - original.center[1])
        rotation = (change.angle or 0) - (original.angle or 0)
        outline.setRotation(rotation)
        self.boxes.item(index).setText(self._label(index, change.text))

    def _edit(self):
        index = self.boxes.currentRow()
        if index not in self.outlines or self.worker is not None:
            return
        original = self._original_edit(index)
        change = TextBoxEdit(
            self.text.toPlainText(), self.font_size.value(),
            (self.center_x.value(), self.center_y.value()),
            self.stroke_width.value(), self.angle.value(), self._current_color,
            self.font_family.text().strip(),
            self.line_spacing.value(), self.letter_spacing.value(),
            str(self.direction.currentData()), str(self.alignment.currentData()),
        )
        previous = self.changes.get(index, original)
        if change == previous:
            return
        self._undo.append(dict(self.changes))
        if len(self._undo) > 120:
            self._undo.pop(0)
        self._redo.clear()
        if change == original:
            self.changes.pop(index, None)
        else:
            self.changes[index] = change
        self._show_changed_geometry(index, change)
        self.status.setText("文字框不能为空。" if not change.text.strip() else "有未保存的修改")
        self._update_buttons()
        self._refresh_preflight()
        self._preview_selected()

    def _restore_history(self, state: dict[int, TextBoxEdit]):
        self.changes = dict(state)
        for index in self.outlines:
            self._show_changed_geometry(index, self.changes.get(index) or self._original_edit(index))
        self._select(self.boxes.currentRow())
        self.status.setText("有未保存的修改" if self.changes else "修改已恢复")
        self._update_buttons()
        self._refresh_preflight()
        self._preview_selected()

    def _undo_change(self):
        if self.worker is not None or not self._undo:
            return
        self._redo.append(dict(self.changes))
        self._restore_history(self._undo.pop())

    def _redo_change(self):
        if self.worker is not None or not self._redo:
            return
        self._undo.append(dict(self.changes))
        self._restore_history(self._redo.pop())

    def _update_buttons(self):
        self.apply_button.setEnabled(
            self.worker is None and bool(self.changes)
            and all(change.text.strip() for change in self.changes.values())
            and not self._last_preflight.get("blocking")
        )
        self.undo_button.setEnabled(self.worker is None and bool(self._undo))
        self.redo_button.setEnabled(self.worker is None and bool(self._redo))

    def _apply(self):
        selected = self.boxes.currentRow()
        if not self.changes or any(not edit.text.strip() for edit in self.changes.values()):
            return
        changes, snapshot = dict(self.changes), self.snapshot
        self.worker = PageActionWorker(
            "MTU 文本框重新排版",
            lambda: save_text_boxes(self.config, self.page, snapshot, changes),
            self,
        )
        self.apply_button.setEnabled(False)
        self.close_button.setEnabled(False)
        self.canvas.setEnabled(False)
        self.boxes.setEnabled(False)
        for field in self.edit_fields:
            field.setEnabled(False)
        self.color_button.setEnabled(False)
        self.fit_button.setEnabled(False)
        self.straighten_button.setEnabled(False)
        self.reset_box_button.setEnabled(False)
        self.copy_style_button.setEnabled(False)
        self.paste_style_button.setEnabled(False)
        self.undo_button.setEnabled(False)
        self.redo_button.setEnabled(False)
        self.status.setText("正在重新排版…")
        self.worker.done.connect(self._after_save)
        self.worker.failed.connect(self._save_failed)
        self.worker.finished.connect(self._worker_finished)
        self.worker.finished.connect(self.worker.deleteLater)
        self._selected_on_save = selected
        self.worker.start()

    def _after_save(self, path: Path):
        self.changes.clear()
        self._undo.clear()
        self._redo.clear()
        self.snapshot = load_text_boxes(self.page)
        self.canvas.clear_cache()
        self._reload_view(self._selected_on_save)
        self.status.setText("已保存。")
        self.saved.emit(path)

    def _save_failed(self, details: str):
        self.status.setText("排版失败，修改仍在编辑器里。")
        QMessageBox.warning(self, "无法保存文本框", details.split("\n\nTraceback", 1)[0])

    def _worker_finished(self):
        self.worker = None
        self.close_button.setEnabled(True)
        self.canvas.setEnabled(True)
        self.boxes.setEnabled(True)
        for field in self.edit_fields:
            field.setEnabled(self.boxes.currentRow() in self.outlines)
        self.color_button.setEnabled(self.boxes.currentRow() in self.outlines)
        self.fit_button.setEnabled(self.boxes.currentRow() in self.outlines)
        self.straighten_button.setEnabled(self.boxes.currentRow() in self.outlines)
        self.reset_box_button.setEnabled(self.boxes.currentRow() in self.outlines)
        self.copy_style_button.setEnabled(self.boxes.currentRow() in self.outlines)
        self.paste_style_button.setEnabled(self.boxes.currentRow() in self.outlines and self._copied_style is not None)
        self._refresh_preflight()
        self._preview_selected()
        self._update_buttons()

    def _copy_style(self):
        index = self.boxes.currentRow()
        if self.worker is not None or index not in self.outlines:
            return
        edit = self.changes.get(index) or self._original_edit(index)
        self._copied_style = {
            "font_size": edit.font_size, "stroke_width": edit.stroke_width,
            "angle": edit.angle, "font_family": edit.font_family,
            "fg_color": edit.fg_color, "line_spacing": edit.line_spacing,
            "letter_spacing": edit.letter_spacing, "direction": edit.direction,
            "alignment": edit.alignment,
        }
        self.paste_style_button.setEnabled(True)
        self.status.setText("已复制样式，可选择其他文字框应用；不复制正文及坐标。")

    def _paste_style(self):
        if self.worker is not None or self._copied_style is None or self.boxes.currentRow() not in self.outlines:
            return
        vals=self._copied_style
        for field in self.edit_fields:
            field.blockSignals(True)
        try:
            self.font_size.setValue(vals["font_size"])
            self.stroke_width.setValue(vals["stroke_width"] or 0)
            self.angle.setValue(vals["angle"] or 0)
            self.font_family.setText(vals["font_family"] or "")
            self._current_color=tuple(vals["fg_color"] or (0,0,0))
            self.line_spacing.setValue(vals["line_spacing"] or 1.0)
            self.letter_spacing.setValue(vals["letter_spacing"] or 1.0)
            self.direction.setCurrentIndex(max(0,self.direction.findData(vals["direction"] or "auto")))
            self.alignment.setCurrentIndex(max(0,self.alignment.findData(vals["alignment"] or "auto")))
        finally:
            for field in self.edit_fields:
                field.blockSignals(False)
        self._update_color_button()
        self._edit()

    def _reset_box(self):
        index = self.boxes.currentRow()
        if self.worker is not None or index not in self.outlines:
            return
        # Explicitly use the saved region, not a guessed new default.
        if index not in self.changes:
            return
        self._undo.append(dict(self.changes))
        self._redo.clear()
        self.changes.pop(index, None)
        self._show_changed_geometry(index, self._original_edit(index))
        self._select(index)
        self.status.setText("已恢复当前文字框，尚未保存。")

    def _fit_font_size(self):
        index = self.boxes.currentRow()
        if self.worker is not None or index not in self.outlines:
            return
        rows,saved,_,_=self.snapshot
        row=saved.get(str(index),{}).get("region",rows[index])
        x0,y0,x1,y1=map(float,row["render_box_rect_local"])
        text=self.text.toPlainText().replace("[BR]","\n")
        lines=[line for line in text.splitlines() if line]
        if not lines:
            return
        height=max(1,y1-y0-10)
        width=max(1,x1-x0-10)
        ls=self.line_spacing.value()
        cs=self.letter_spacing.value()
        if self.direction.currentData()=="v":
            max_rows=max(map(len,lines))
            candidate=min(height/(max_rows*cs+0.8),width/(len(lines)*ls+0.8))
        else:
            max_cols=max(map(len,lines))
            candidate=min(width/(max_cols*cs+0.8),height/(len(lines)*ls+0.8))
        candidate=max(1,min(self.font_size.value(),int(candidate)))
        if candidate < self.font_size.value():
            self.font_size.setValue(candidate)
            self.status.setText(f"已建议缩小到 {candidate}px；这只是几何估计，请用 MTU 最终排版确认。")
        else:
            self.status.setText("估算无需缩小字号，仍请检查实际渲染。")

    def _refresh_preflight(self):
        if not hasattr(self,"outlines"):
            return
        rows,saved,_,_=self.snapshot
        bounds=self.canvas.sceneRect()
        try:
            self._last_preflight=analyze_layout(rows,saved,self.changes,(int(bounds.width()),int(bounds.height())))
        except (ValueError,TypeError,KeyError) as exc:
            self._last_preflight={"blocking":[str(exc)],"warnings":[]}
        blocking=self._last_preflight["blocking"]
        warnings=self._last_preflight["warnings"]
        self.layout_warning.setText("\n".join(("⚠ 保存前必须修复："+"；".join(blocking)) if blocking else
                             ("提示："+"；".join(warnings) if warnings else "无检测到的越界／文字框覆盖风险")))
        self.layout_warning.setStyleSheet("color: #b53d39;" if blocking else "color: #767676;")
        self._update_buttons()

    def _preview_selected(self):
        """Fast approximate local draft, not presented as a pixel-perfect MTU renderer."""
        index=self.boxes.currentRow()
        if index not in self.outlines or self.worker is not None:
            self.local_preview.clear()
            return
        edit=self.changes.get(index) or self._original_edit(index)
        rows,saved,_,_=self.snapshot
        row=saved.get(str(index),{}).get("region",rows[index])
        x0,y0,x1,y1=map(float,row["render_box_rect_local"])
        cx,cy=edit.center
        cropw=max(120,abs(x1-x0)*1.35)
        croph=max(120,abs(y1-y0)*1.28)
        out=QPixmap(248,174)
        out.fill(QColor("#f4f4f4"))
        painter=QPainter(out)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.setRenderHint(QPainter.RenderHint.TextAntialiasing)
        src=QRectF(cx-cropw/2,cy-croph/2,cropw,croph)
        if not self._background_preview.isNull():
            painter.drawImage(QRectF(0,0,out.width(),out.height()),self._background_preview,src)
        else:
            painter.fillRect(out.rect(),QColor("#f4f4f4"))
        painter.translate(out.width()/2,out.height()/2)
        painter.rotate(float(edit.angle or 0))
        sx=out.width()/cropw;sy=out.height()/croph
        painter.scale(sx,sy)
        font=QFont(edit.font_family or "Sans Serif")
        font.setPixelSize(max(1,int(edit.font_size)))
        font.setLetterSpacing(QFont.SpacingType.PercentageSpacing,100*float(edit.letter_spacing or 1.0))
        painter.setFont(font)
        metrics=QFontMetricsF(font)
        text=edit.text.replace("[BR]","\n")
        lines=text.split("\n")
        fill=QColor(*tuple(edit.fg_color or (0,0,0)))
        stroke=max(0.,float(edit.stroke_width or 0))*edit.font_size
        pen=QPen(QColor(255,255,255) if fill.lightness()<128 else QColor(0,0,0),stroke)
        pen.setJoinStyle(Qt.PenJoinStyle.RoundJoin)
        painter.setPen(pen)
        if edit.direction=="v":
            advance=edit.font_size*float(edit.letter_spacing or 1.)
            between=edit.font_size*float(edit.line_spacing or 1.)
            for col, txt in enumerate(lines):
                # MTU vertical lettering is right-to-left columns by default.
                x=(len(lines)-1)/2*between-col*between
                for j,char in enumerate(txt):
                    y=(j-(len(txt)-1)/2)*advance+metrics.ascent()*0.3
                    glyph=QPainterPath();glyph.addText(x-metrics.horizontalAdvance(char)/2,y,font,char)
                    if stroke > 0:
                        painter.strokePath(glyph,pen)
                    painter.fillPath(glyph,fill)
        else:
            between=edit.font_size*float(edit.line_spacing or 1.)
            for i,txt in enumerate(lines):
                glyph=QPainterPath()
                left=-metrics.horizontalAdvance(txt)/2
                glyph.addText(left,(i-(len(lines)-1)/2)*between+metrics.ascent()*0.3,font,txt)
                if stroke > 0:
                    painter.strokePath(glyph,pen)
                painter.fillPath(glyph,fill)
        painter.end()
        self.local_preview.setPixmap(out)

    def request_close(self):
        if self.worker is not None:
            return
        if self.changes and not confirm_action(
            self, "关闭文本框编辑", "放弃尚未保存的修改？", confirm_text="放弃修改",
        ):
            return
        self.finished.emit()
