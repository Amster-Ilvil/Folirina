from __future__ import annotations

"""Full-resolution single-page and three-column project reader."""

from dataclasses import dataclass
from pathlib import Path
from typing import Callable

from PySide6.QtCore import QEvent, QSettings, Qt, Signal
from PySide6.QtGui import QColor, QGuiApplication, QPalette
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


_BACKGROUND_KEY = 'reader/background'
_PALETTES = {
    'light': dict(bg='#ffffff', fg='#1d2430', muted='#5b6575', control='#f3f5f8', border='#cfd5de', hover='#e6eaf0'),
    'dark': dict(bg='#101318', fg='#edf1f7', muted='#cbd2dd', control='#1c2129', border='#3a4250', hover='#2a313c'),
}


def _reader_settings():
    return QSettings('Folirina', 'Folirina')


def _initial_background(parent):
    saved = str(_reader_settings().value(_BACKGROUND_KEY, '') or '')
    if saved in _PALETTES:
        return saved
    theme = getattr(parent, 'theme_name', None) or _reader_settings().value('ui/theme', 'light')
    return 'dark' if str(theme).lower() == 'dark' else 'light'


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
        Qt.Key.Key_Escape: 'close', Qt.Key.Key_C: 'compare', Qt.Key.Key_B: 'background',
    }.get(key)


class ReaderImageView(ImageView):
    actionRequested = Signal(str)

    def __init__(self, parent=None, *, wheel=None):
        super().__init__(parent, zoomable=True)
        self.setObjectName('readerImage')
        self.setFrameShape(ImageView.Shape.NoFrame)
        self._fitted_size = None
        self._pixmap_cache_limit = 2
        self._press = None
        self._reader_wheel = wheel or ReaderWheel()
        self.setToolTip('左键下一页 · 右键上一页 · 滚轮翻页 · Ctrl+滚轮缩放 · 方向键 / PageUp / PageDown 翻页 · Esc 退出')

    def set_background(self, color):
        self.setStyleSheet(f'QGraphicsView#readerImage {{ background:{color}; border:0; }}')
        self.setBackgroundBrush(QColor(color))
        self.viewport().setStyleSheet(f'background:{color};')

    def _apply_fit(self):
        super()._apply_fit()
        self._fitted_size = self.viewport().size()

    def resizeEvent(self, event):
        super().resizeEvent(event)
        # Fit in the same pass as the resize so no frame shows a stale scale.
        if self._auto_fit:
            self._apply_fit()

    def showEvent(self, event):
        super().showEvent(event)
        if self._auto_fit:
            self._apply_fit()

    def paintEvent(self, event):
        if self._auto_fit and self._item is not None and (self._fit_pending or self._fitted_size != self.viewport().size()):
            self._apply_fit()
        super().paintEvent(event)

    def fit_to_window(self):
        super().fit_to_window()
        self._apply_fit()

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
        if not getattr(self, 'wheel_paging_enabled', True):
            super().wheelEvent(event)
            return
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
        # Cover the host window in place. A separate top-level window is
        # resized and moved by the window manager after it appears.
        self._host = parent.window() if parent is not None else None
        flags = Qt.WindowType.Widget if self._host is not None else Qt.WindowType.Window | Qt.WindowType.FramelessWindowHint
        super().__init__(self._host, flags)
        if self._host is not None:
            self.setWindowFlags(Qt.WindowType.Widget)
        self.hide()
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.setAttribute(Qt.WidgetAttribute.WA_StyledBackground, True)
        self.setObjectName('mangaReader')
        self.setProperty('nfPolished', True)
        self.setAutoFillBackground(True)
        self.setWindowTitle('Folirina · 阅读模式')
        self._background = _initial_background(parent)
        self.page_count = max(0, int(page_count))
        self.page_index = max(0, min(self.page_count - 1, int(initial_index)))
        self._resolve_page = resolve_page
        self._reader_wheel = ReaderWheel()
        root = QVBoxLayout(self)
        root.setContentsMargins(10, 8, 10, 8)
        bar = QHBoxLayout()
        title = QLabel('阅读模式')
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
        self.wheel_button = self._button('滚轮翻页', self._toggle_wheel_paging)
        self.wheel_button.setCheckable(True)
        wheel_on = _reader_settings().value('wheel_paging', True, type=bool)
        self.wheel_button.setChecked(bool(wheel_on))
        self.wheel_button.setText('滚轮翻页' if wheel_on else '滚轮关闭')
        self.wheel_button.setToolTip('开启：鼠标滚轮翻页；关闭：禁用阅读器滚轮翻页。')
        bar.addWidget(self.wheel_button)
        self.background_button = self._button('', self.toggle_background)
        self.background_button.setToolTip('按 B 切换白底和黑底')
        bar.addWidget(self.background_button)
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
            layout.addWidget(label)
            stack = QStackedWidget(); view = ReaderImageView(wheel=self._reader_wheel)
            view.wheel_paging_enabled = bool(wheel_on)
            missing = QLabel(); missing.setAlignment(Qt.AlignmentFlag.AlignCenter)
            missing.setObjectName('readerMissing')
            missing.installEventFilter(self)
            stack.addWidget(view); stack.addWidget(missing); layout.addWidget(stack, 1)
            view.actionRequested.connect(self._action)
            columns.addWidget(panel, 1)
            self.panels[role] = (panel, stack, view, missing)
        root.addLayout(reader_row, 1)
        self._apply_background()
        if self._host is not None:
            self.setGeometry(self._host.rect())
            self._host.installEventFilter(self)
        else:
            screen = QGuiApplication.primaryScreen()
            if screen is not None:
                self.setGeometry(screen.availableGeometry())
        self._render()

    @property
    def background(self):
        return self._background

    def _toggle_wheel_paging(self):
        enabled = bool(self.wheel_button.isChecked())
        self.wheel_button.setText('滚轮翻页' if enabled else '滚轮关闭')
        _reader_settings().setValue('wheel_paging', enabled)
        for _, _, view, _ in self.panels.values():
            view.wheel_paging_enabled = enabled

    def toggle_background(self):
        self._background = 'dark' if self._background == 'light' else 'light'
        _reader_settings().setValue(_BACKGROUND_KEY, self._background)
        self._apply_background()

    def _apply_background(self):
        c = _PALETTES[self._background]
        palette = self.palette()
        palette.setColor(QPalette.ColorRole.Window, QColor(c['bg']))
        palette.setColor(QPalette.ColorRole.WindowText, QColor(c['fg']))
        self.setPalette(palette)
        self.setStyleSheet(f"""
            QDialog#mangaReader {{ background:{c['bg']}; color:{c['fg']}; }}
            QDialog#mangaReader QWidget {{ background:{c['bg']}; color:{c['fg']}; }}
            QDialog#mangaReader QLabel {{ background:transparent; color:{c['fg']}; }}
            QDialog#mangaReader QLabel#readerMissing {{ background:{c['bg']}; color:{c['muted']}; }}
            QDialog#mangaReader QPushButton, QDialog#mangaReader QComboBox, QDialog#mangaReader QSpinBox {{
                background:{c['control']}; color:{c['fg']}; border:1px solid {c['border']};
                border-radius:6px; padding:4px 10px; }}
            QDialog#mangaReader QSpinBox QLineEdit {{ background:transparent; color:{c['fg']}; border:0; }}
            QDialog#mangaReader QPushButton:hover, QDialog#mangaReader QComboBox:hover {{ background:{c['hover']}; }}
            QDialog#mangaReader QPushButton:disabled {{ color:{c['muted']}; background:{c['bg']}; }}
        """)
        for _panel, _stack, view, _missing in self.panels.values():
            view.set_background(c['bg'])
        self.background_button.setText('切换黑底' if self._background == 'light' else '切换白底')
        self.background_button.setAccessibleName('切换为黑底' if self._background == 'light' else '切换为白底')

    def open_reader(self):
        """Show the reader already laid out and fitted at its final size."""
        self._suspended = [s for s in getattr(self._host, '_nf_shortcuts', ()) if s.isEnabled()]
        for shortcut in self._suspended:
            shortcut.setEnabled(False)
        if self._host is not None:
            self.setGeometry(self._host.rect())
        else:
            self.setModal(True)
        self.ensurePolished()
        self.layout().activate()
        self.show()
        self.raise_()
        self._settle()
        if self._host is None:
            self.activateWindow()
        self._focus_page()

    def setVisible(self, visible):
        if self._host is None:
            return super().setVisible(visible)
        # QDialog.setVisible recenters the dialog as if it were a window.
        if visible:
            self.setGeometry(self._host.rect())
        QWidget.setVisible(self, visible)

    def showEvent(self, event):
        if self._host is None:
            return super().showEvent(event)
        QWidget.showEvent(self, event)

    def done(self, result):
        for shortcut in getattr(self, '_suspended', ()):
            shortcut.setEnabled(True)
        self._suspended = []
        if self._host is not None:
            self._host.removeEventFilter(self)
        super().done(result)

    def _settle(self):
        self.layout().activate()
        for panel, stack, view, _missing in self.panels.values():
            if panel.isHidden():
                continue
            panel.layout().activate()
            if stack.currentWidget() is view and view._auto_fit:
                view._apply_fit()

    def _focus_page(self):
        view = self.panels['result'][2]
        if view.isVisible():
            view.setFocus()
        else:
            self.setFocus()

    def eventFilter(self, watched, event):
        if watched is self._host:
            if event.type() == QEvent.Type.Resize:
                self.setGeometry(self._host.rect())
                self.raise_()
            elif event.type() == QEvent.Type.ChildPolished and self.isVisible():
                self.raise_()
            return False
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
        self._settle()
        self._focus_page()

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
        self._focus_page()

    def _action(self, action):
        if action == 'close':
            self.reject()
        elif action == 'background':
            self.toggle_background()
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
