from __future__ import annotations

"""Full-resolution single-page and three-column project reader."""

from dataclasses import dataclass
from pathlib import Path
from typing import Callable

from PySide6.QtCore import QEvent, Qt, Signal
from PySide6.QtGui import QColor
from PySide6.QtWidgets import (
    QDialog, QVBoxLayout, QHBoxLayout, QLabel, QPushButton, QWidget,
    QStackedWidget,
)

from .gui_components import ImageView, PageNumberControl, StableComboBox
from .reader_navigation import ReaderWheel


@dataclass(frozen=True)
class ReadingPage:
    source: str
    target: str
    result: str


def _key_action(event):
    modifiers = event.modifiers()
    if modifiers & (Qt.KeyboardModifier.ControlModifier | Qt.KeyboardModifier.AltModifier | Qt.KeyboardModifier.MetaModifier):
        return None
    key = event.key()
    if key == Qt.Key.Key_Space:
        return 'previous' if modifiers & Qt.KeyboardModifier.ShiftModifier else 'next'
    return {
        Qt.Key.Key_Right: 'next', Qt.Key.Key_Down: 'next', Qt.Key.Key_PageDown: 'next',
        Qt.Key.Key_Left: 'previous', Qt.Key.Key_Up: 'previous', Qt.Key.Key_PageUp: 'previous',
        Qt.Key.Key_Home: 'first', Qt.Key.Key_End: 'last',
        Qt.Key.Key_Escape: 'close', Qt.Key.Key_C: 'compare',
    }.get(key)


class ReaderImageView(ImageView):
    actionRequested = Signal(str)

    def __init__(self, parent=None, *, wheel=None):
        super().__init__(parent, zoomable=True)
        self.setStyleSheet('QGraphicsView { background:#101318; border:0; }')
        self.setBackgroundBrush(QColor('#101318'))
        self._pixmap_cache_limit = 2
        self._press = None
        self._reader_wheel = wheel or ReaderWheel()
        self.setToolTip('左键下一页 · 右键上一页 · 滚轮翻页 · Ctrl+滚轮缩放 · 方向键 / PageUp / PageDown 翻页 · Esc 退出')

    def mousePressEvent(self, event):
        self._press = (event.position(), event.button())
        super().mousePressEvent(event)

    def mouseReleaseEvent(self, event):
        press, self._press = self._press, None
        super().mouseReleaseEvent(event)
        if press is None or press[1] != event.button():
            return
        if (press[0] - event.position()).manhattanLength() > 5:
            return
        if event.button() == Qt.MouseButton.LeftButton:
            self.actionRequested.emit('next')
        elif event.button() == Qt.MouseButton.RightButton:
            self.actionRequested.emit('previous')

    def wheelEvent(self, event):
        if not self._reader_wheel.handle(event, lambda step: self.actionRequested.emit('next' if step > 0 else 'previous')):
            super().wheelEvent(event)

    def keyPressEvent(self, event):
        action = _key_action(event)
        if action:
            self.actionRequested.emit(action)
            event.accept()
        else:
            super().keyPressEvent(event)


class MangaReaderDialog(QDialog):
    pageChanged = Signal(int)

    def __init__(self, page_count: int, initial_index: int,
                 resolve_page: Callable[[int], ReadingPage], parent=None):
        super().__init__(parent, Qt.WindowType.Window)
        self.setWindowTitle('Folirina · 阅读模式')
        self.page_count = max(0, int(page_count))
        self.page_index = max(0, min(self.page_count - 1, int(initial_index)))
        self._resolve_page = resolve_page
        self._reader_wheel = ReaderWheel()
        self.setStyleSheet('MangaReaderDialog { background:#101318; color:#edf1f7; }')
        root = QVBoxLayout(self)
        root.setContentsMargins(10, 8, 10, 8)
        bar = QHBoxLayout()
        title = QLabel('阅读模式'); title.setStyleSheet('color:#edf1f7')
        bar.addWidget(title)
        bar.addStretch(1)
        self.previous_button = self._button('← 上一页', lambda: self._action('previous'))
        self.next_button = self._button('下一页 →', lambda: self._action('next'))
        self.page_number = PageNumberControl()
        self.page_number.pageRequested.connect(self._jump)
        bar.addWidget(self.page_number)
        bar.addStretch(1)
        self.mode = StableComboBox()
        self.mode.addItem('处理后 · 单图', False)
        self.mode.addItem('中文 / 日文 / 处理后 · 三图并列', True)
        self.mode.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.mode.setToolTip('按 C 切换单图和三图并列')
        self.mode.currentIndexChanged.connect(self._render)
        bar.addWidget(self.mode)
        bar.addWidget(self._button('适应窗口', self._fit))
        bar.addWidget(self._button('退出阅读', self.reject))
        root.addLayout(bar)
        reader_row = QHBoxLayout()
        reader_row.setSpacing(8)
        for button, label in ((self.previous_button, '上一页'), (self.next_button, '下一页')):
            button.setMinimumSize(76, 48)
            button.setAccessibleName(label)
        reader_row.addWidget(self.previous_button, 0, Qt.AlignmentFlag.AlignVCenter)
        columns = QHBoxLayout()
        reader_row.addLayout(columns, 1)
        reader_row.addWidget(self.next_button, 0, Qt.AlignmentFlag.AlignVCenter)
        self.panels = {}
        for role, caption in [('source', '中文原图'), ('target', '日文原图'), ('result', '处理后')]:
            panel = QWidget(); layout = QVBoxLayout(panel); layout.setContentsMargins(0, 0, 0, 0)
            label = QLabel(caption); label.setAlignment(Qt.AlignmentFlag.AlignCenter)
            label.setStyleSheet('color:#edf1f7'); layout.addWidget(label)
            stack = QStackedWidget(); view = ReaderImageView(wheel=self._reader_wheel)
            missing = QLabel(); missing.setAlignment(Qt.AlignmentFlag.AlignCenter)
            missing.setStyleSheet('color:#cbd2dd')
            missing.installEventFilter(self)
            stack.addWidget(view); stack.addWidget(missing); layout.addWidget(stack, 1)
            view.actionRequested.connect(self._action)
            columns.addWidget(panel, 1)
            self.panels[role] = (panel, stack, view, missing)
        root.addLayout(reader_row, 1)
        self._render()

    def eventFilter(self, watched, event):
        # Missing pages display a label instead of a graphics view; they
        # must still support wheel navigation to the next available page.
        if event.type() == QEvent.Type.Wheel and self._reader_wheel.handle(
                event, lambda step: self._action('next' if step > 0 else 'previous')):
            return True
        return super().eventFilter(watched, event)

    def _button(self, text, callback):
        button = QPushButton(text)
        button.setAutoDefault(False)
        button.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        button.clicked.connect(lambda _checked=False: callback())
        return button

    def _render(self, *_args):
        page = self._resolve_page(self.page_index) if self.page_count else ReadingPage('', '', '')
        compare = bool(self.mode.currentData())
        for role, (panel, stack, view, missing) in self.panels.items():
            visible = compare or role == 'result'
            panel.setVisible(visible)
            if not visible:
                continue
            path = getattr(page, role)
            if path and Path(path).is_file() and view.set_image(path):
                stack.setCurrentWidget(view)
            else:
                view.set_image(None)
                missing.setText('本页尚无处理结果' if role == 'result' else '本页原图不可用')
                stack.setCurrentWidget(missing)
        self.page_number.set_page(self.page_index + 1, self.page_count)
        self.previous_button.setEnabled(self.page_count > 0 and self.page_index > 0)
        self.next_button.setEnabled(self.page_index + 1 < self.page_count)
        if self.panels['result'][2].isVisible():
            self.panels['result'][2].setFocus()
        else:
            self.setFocus()

    def _jump(self, page):
        if not self.page_count:
            return
        index = max(0, min(self.page_count - 1, int(page) - 1))
        changed = index != self.page_index
        self.page_index = index
        if changed:
            self._render()
            self.pageChanged.emit(index)
        else:
            self.page_number.set_page(index + 1, self.page_count)
        self.page_number.clearFocus()
        if self.panels['result'][2].isVisible():
            self.panels['result'][2].setFocus()
        else:
            self.setFocus()

    def _action(self, action):
        if action == 'close':
            self.reject()
        elif action == 'compare':
            self.mode.setCurrentIndex(1 - self.mode.currentIndex())
        elif action == 'first':
            self._jump(1)
        elif action == 'last':
            self._jump(self.page_count)
        elif action in ('next', 'previous'):
            self._jump(self.page_index + 1 + (1 if action == 'next' else -1))

    def _fit(self):
        for panel, _stack, view, _missing in self.panels.values():
            if not panel.isHidden():
                view.fit_to_window()

    def keyPressEvent(self, event):
        action = _key_action(event)
        if action:
            self._action(action); event.accept()
        else:
            super().keyPressEvent(event)
