"""Responsive secondary review window. Only presentation; no raster or commit changes."""
from shiboken6 import isValid
from PySide6.QtCore import Qt, QTimer
from PySide6.QtGui import QShortcut, QKeySequence
from .gui_components import StableComboBox
from PySide6.QtWidgets import (QApplication, QComboBox, QDialog, QDialogButtonBox, QGridLayout, QHBoxLayout,
    QLabel, QPushButton, QSizePolicy, QSplitter, QTabWidget, QScrollArea, QFrame,
    QVBoxLayout, QWidget)


class ResponsiveReviewPreview(QLabel):
    """Fit the unmodified preview crop to today's viewport, not the dialog's initial size."""
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._source_pixmap = None
        self.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Expanding)
        self.setMinimumSize(40, 60)

    def setPixmap(self, pixmap):
        self._source_pixmap = pixmap
        self._refit()

    def _refit(self):
        src = self._source_pixmap
        size = self.contentsRect().size()
        if src is not None and not src.isNull() and not size.isEmpty():
            super().setPixmap(src.scaled(size, Qt.AspectRatioMode.KeepAspectRatio,
                                         Qt.TransformationMode.FastTransformation))

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self._refit()

    def clear(self):
        self._source_pixmap = None
        super().clear()

    def setText(self, text):
        self._source_pixmap = None
        super().setText(text)


def configure_simple_review_dialog(dialog):
    """Keep Enter in a numeric control from submitting a retouch or accepting a mask."""
    dialog.setSizeGripEnabled(True)
    for box in dialog.findChildren(QDialogButtonBox):
        cancel = box.button(QDialogButtonBox.StandardButton.Cancel)
        if cancel is not None:
            cancel.setText('取消')
            cancel.setToolTip('放弃此窗口的预览，不提交修改')
        ok = box.button(QDialogButtonBox.StandardButton.Ok)
        if ok is not None and ok.text().replace('&','').lower() == 'ok':
            ok.setText('确认')
    for button in dialog.findChildren(QPushButton):
        button.setAutoDefault(False)
        button.setDefault(False)
    screen = dialog.screen()
    if screen is not None:
        size = screen.availableGeometry().size()
        dialog.resize(min(dialog.width(), max(1, size.width()-24)),
                      min(dialog.height(), max(1, size.height()-40)))


def rename_review_pane(dialog, canvas, title):
    """Keep the displayed reference and the focus selector in agreement."""
    for i, (holder, _, view) in enumerate(dialog.review_panes):
        if view is canvas:
            holder.layout().itemAt(0).widget().setText(title)
            dialog.review_panes[i] = (holder, title, view)
            dialog.review_focus.setItemText(i+1, title.split(' · ')[0] + ' · 单图')
            view.setAccessibleName(title)
            break


class ReviewDialog(QDialog):
    """A native standalone dialog, or a normal page inside Studio's editor stack.

    Embedded sessions never use native QDialog.exec()/done(): Qt's graphics
    proxy must not own a second window or its modal event loop.
    """
    def __init__(self, parent=None):
        super().__init__(parent, Qt.WindowType.Dialog | Qt.WindowType.WindowMinMaxButtonsHint | Qt.WindowType.WindowCloseButtonHint)
        self._review_embedded = False
        self._review_finished = False

    def embed_in(self, stack):
        self._review_embedded = True
        self.setParent(stack, Qt.WindowType.Widget)
        self.setSizeGripEnabled(False)
        self.setMinimumSize(0, 0)
        self.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Ignored)
        self.review_maximize.setText('全画布 / 还原')
        for box in self.findChildren(QDialogButtonBox):
            cancel = box.button(QDialogButtonBox.StandardButton.Cancel)
            if cancel is not None: cancel.setText('取消并返回')
        stack.addWidget(self)
        stack.setCurrentWidget(self)
        # Use actual editor geometry, not the desktop's physical screen height.
        self.review_collapse.setChecked(stack.height()<640)
        self.show()

    def done(self, result):
        if not isValid(self) or self._review_finished:
            return
        if int(result)==int(QDialog.DialogCode.Accepted) and getattr(self,'action',None) is None:
            return
        self._review_finished = True
        for combo in self.findChildren(StableComboBox):
            if isValid(combo): combo.hidePopup()
            if not isValid(self): return
        if self._review_embedded:
            self.setResult(int(result))
            self.hide()
            if not isValid(self): return
            # No QDialog.done() on a proxied QWidget. Emit exactly once.
            self.finished.emit(int(result))
        else:
            super().done(result)

    def closeEvent(self, event):
        if self._review_embedded:
            self.done(QDialog.DialogCode.Rejected)
            event.accept()
        else:
            super().closeEvent(event)

    def native_dialog_parent(self):
        # Secondary OS dialogs (file/color/message) must not be parented into
        # a QGraphicsProxyWidget, where native popups can be clipped or destroyed.
        if self._review_embedded:
            proxy = self.graphicsProxyWidget()
            widget = self
            while proxy is None and widget.parentWidget() is not None:
                widget = widget.parentWidget()
                proxy = widget.graphicsProxyWidget()
            if proxy is not None and proxy.scene() is not None and proxy.scene().views():
                return proxy.scene().views()[0].window()
            return self.window()
        return self

    def toggle_review_maximize(self):
        if self._review_embedded:
            self.review_collapse.setChecked(not self.review_collapse.isChecked())
        elif self.isMaximized():
            self.showNormal()
        else:
            self.showMaximized()


def _button(label, handler):
    b = QPushButton(label)
    b.setAutoDefault(False)
    b.clicked.connect(handler)
    return b


def _take_widgets(layout):
    widgets = []
    while layout.count():
        item = layout.takeAt(0)
        if item.widget() is not None:
            widgets.append(item.widget())
    return widgets


def configure_review_window(dialog, root, groups, panes, *, single_preview=False):
    """Rehouse existing controls in compact tabs; preserve every signal and widget."""
    dialog.setSizeGripEnabled(True)
    dialog.setWindowTitle('Folirina · 专项复核 | ' + dialog.windowTitle())
    root.setContentsMargins(12, 10, 12, 10)
    root.setSpacing(6)
    desc = root.itemAt(0).widget()
    if isinstance(desc, QLabel):
        desc.setWordWrap(True)
        desc.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Maximum)
    tabs = QTabWidget()
    tabs.setObjectName('reviewParameterTabs')
    tabs.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
    for name, layouts in groups:
        controls = []
        for layout in layouts:
            root.removeItem(layout)
            controls.extend(_take_widgets(layout))
        page = QWidget()
        grid = QGridLayout(page)
        grid.setContentsMargins(8, 5, 8, 5)
        grid.setHorizontalSpacing(10)
        grid.setVerticalSpacing(4)
        n = 0
        for w in controls:
            if isinstance(w, QLabel):
                w.setWordWrap(True)
                if len(w.text()) > 24:
                    n = ((n + 2) // 3) * 3
                    grid.addWidget(w, n // 3, 0, 1, 3)
                    n += 3
                    continue
            if isinstance(w, QComboBox):
                w.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
                w.setMinimumContentsLength(10)
            grid.addWidget(w, n // 3, n % 3)
            n += 1
        for c in range(3): grid.setColumnStretch(c, 1)
        scroll = QScrollArea(); scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        scroll.setWidget(page)
        scroll.setMinimumHeight(0)
        tabs.addTab(scroll, name)
    # Bound the parameter panel; lengthy tabs scroll instead of enlarging the window.
    tabs.setFixedHeight(142)
    root.insertWidget(1, tabs)
    dialog.review_parameters = tabs
    header=QLabel(dialog.windowTitle())
    header.setObjectName('sectionTitle'); header.setWordWrap(True)
    root.insertWidget(0,header)
    for box in dialog.findChildren(QDialogButtonBox):
        cancel = box.button(QDialogButtonBox.StandardButton.Cancel)
        if cancel is not None: cancel.setText('取消')
    for action_name in ('commit', 'apply'):
        action = getattr(dialog, action_name, None)
        if isinstance(action, QPushButton): action.setObjectName('primary')

    # Every canvas lives in a resizable splitter pane; title/footer stay compact.
    index = root.indexOf(panes)
    root.removeItem(panes)
    splitter = QSplitter(Qt.Orientation.Horizontal)
    splitter.setObjectName('reviewCanvasSplitter')
    splitter.setChildrenCollapsible(False)
    splitter.setHandleWidth(7)
    holders = []
    while panes.count():
        item = panes.takeAt(0)
        col = item.layout()
        if col is None: continue
        widgets = _take_widgets(col)
        if len(widgets) < 2: continue
        label, canvas, *actions = widgets
        canvas.setAccessibleName(label.text())
        holder = QWidget(); holder.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding); lay = QVBoxLayout(holder)
        lay.setContentsMargins(0, 0, 0, 0); lay.setSpacing(4)
        label.setWordWrap(True)
        lay.addWidget(label)
        canvas.setMinimumSize(100, 100)
        canvas.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        lay.addWidget(canvas, 1)
        footer = QHBoxLayout(); footer.setContentsMargins(0, 0, 0, 0)
        for b in actions:
            if isinstance(b, QPushButton): b.setAutoDefault(False)
            footer.addWidget(b)
        if not actions:
            note = QLabel('可编辑 · 在图中框选或画笔操作' if getattr(canvas,'editable',False) else '只读预览'); note.setAlignment(Qt.AlignmentFlag.AlignCenter); note.setMinimumHeight(QPushButton('撤销一笔').sizeHint().height())
            footer.addWidget(note)
        lay.addLayout(footer)
        splitter.addWidget(holder); holders.append((holder, label.text(), canvas))
        splitter.setStretchFactor(len(holders)-1, 1)
    root.insertWidget(index, splitter, 1)
    dialog.review_splitter = splitter
    dialog.review_panes = holders

    bar = QWidget(); tools = QHBoxLayout(bar); tools.setContentsMargins(0,0,0,0); tools.setSpacing(6)
    focus = StableComboBox(); focus.addItem('三栏对照', -1)
    for i, (_, label, _) in enumerate(holders): focus.addItem(label.split(' · ')[0] + ' · 单图', i)
    focus.setToolTip("切换三栏对照或只显示一幅图；不会清空笔画、蒙版或候选结果。")
    focus.setMinimumContentsLength(10)
    focus.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
    tools.addWidget(focus)
    def change_focus(*_):
        chosen = focus.currentData()
        for i,(holder, _, _) in enumerate(holders): holder.setVisible(chosen == -1 or chosen == i)
        if chosen == -1: splitter.setSizes([1000] * len(holders))
    focus.currentIndexChanged.connect(change_focus)
    dialog.review_focus = focus
    zoom_label = QLabel('适配 ×1.00')
    zoom_label.setAccessibleName('相对适合窗口的缩放比例')
    zoom_label.setToolTip('相对于适合窗口的倍率，不是原图像素比例。Ctrl + 滚轮：三图同步缩放；中键切换平移，再用左键拖动。')
    dialog.review_zoom_label = zoom_label

    def set_zoom(factor):
        for _, _, canvas in holders:
            canvas.set_zoom(factor)
        zoom_label.setText(f'适配 ×{holders[0][2].zoom_factor:.2f}')

    def fit():
        for _, _, canvas in holders:
            canvas.locate()
        zoom_label.setText('适配 ×1.00')

    def pan(center):
        for _, _, canvas in holders:
            canvas.centerOn(center)

    def sync_tool(enabled):
        for _, _, canvas in holders:
            if canvas.pan_mode != enabled:
                canvas.set_pan_mode(enabled)

    for _, _, canvas in holders:
        canvas.zoom_requested.connect(set_zoom)
        canvas.pan_requested.connect(pan)
        canvas.pan_mode_changed.connect(sync_tool)
    tools.addWidget(_button('适合窗口', fit))
    tools.addWidget(_button('放大 +', lambda: set_zoom(holders[0][2].zoom_factor*1.25)))
    tools.addWidget(_button('缩小 −', lambda: set_zoom(holders[0][2].zoom_factor*.8)))
    tools.addWidget(zoom_label)
    focus.setAccessibleName('对照画布布局')
    shortcuts = [('Ctrl+0', fit)]
    for idx in range(len(holders)+1):
        shortcuts.append((f'Alt+{idx}', lambda index=idx: focus.setCurrentIndex(index)))
    for key, callback in shortcuts:
        shortcut = QShortcut(QKeySequence(key), dialog)
        shortcut.setContext(Qt.ShortcutContext.WidgetWithChildrenShortcut)
        shortcut.activated.connect(callback)
    focus.setToolTip('Alt+0 三栏对照；Alt+1/2/3 单栏；Ctrl+0 适合窗口。切换不会清除笔画或蒙版。')
    toggle = QPushButton('收起参数'); toggle.setCheckable(True); toggle.setAutoDefault(False)
    def collapse(checked):
        tabs.setVisible(not checked)
        if isinstance(desc,QLabel): desc.setVisible(not checked)
        toggle.setText('展开参数' if checked else '收起参数')
    toggle.setToolTip("收起参数面板，为画布腾出更多高度。")
    toggle.toggled.connect(collapse); tools.addWidget(toggle)
    dialog.review_collapse = toggle
    tools.addStretch(1)
    dialog.review_maximize = _button('最大化 / 还原', dialog.toggle_review_maximize)
    tools.addWidget(dialog.review_maximize)
    root.insertWidget(root.indexOf(splitter), bar)
    # Prefer a tall normal window that fits the actual monitor, never a fixed giant width.
    screen = dialog.parentWidget().screen() if dialog.parentWidget() else QApplication.primaryScreen()
    if screen is not None:
        a = screen.availableGeometry()
        dialog.resize(min(1320, a.width()-30), min(900, a.height()-60))
        if a.height() < 750: toggle.setChecked(True)
    # Keep native dialog defaults from accidentally confirming on Enter in a spinbox.
    for button in dialog.findChildren(QPushButton):
        button.setAutoDefault(False); button.setDefault(False)
    dialog.review_escape = QShortcut(QKeySequence('Escape'), dialog)
    dialog.review_escape.setContext(Qt.ShortcutContext.WidgetWithChildrenShortcut)
    dialog.review_escape.activated.connect(dialog.reject)
    splitter.setSizes([1000]*len(holders))
    QTimer.singleShot(0, dialog, lambda: splitter.setSizes([1000]*len(holders)) if focus.currentData() == -1 else None)
