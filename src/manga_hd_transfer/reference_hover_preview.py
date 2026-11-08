"""Non-activating, native-resolution magnifier for review references."""
from PySide6.QtCore import QObject, QEvent, QPoint, QTimer, Qt
from PySide6.QtWidgets import QFrame, QLabel, QVBoxLayout


class ReferenceHoverPreview(QObject):
    def __init__(self, view, title):
        super().__init__(view)
        self.view = view
        self._viewport = view.viewport()
        self._viewport.setMouseTracking(True)
        self.position = QPoint()
        self.popup = QFrame(view.window(), Qt.WindowType.ToolTip | Qt.WindowType.WindowDoesNotAcceptFocus
                            | Qt.WindowType.WindowTransparentForInput)
        self.popup.setAttribute(Qt.WidgetAttribute.WA_ShowWithoutActivating)
        self.popup.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
        layout = QVBoxLayout(self.popup)
        layout.setContentsMargins(6, 6, 6, 6)
        layout.addWidget(QLabel(f"{title} · 原图局部 100% · 移开关闭"))
        self.image = QLabel()
        self.image.setAlignment(Qt.AlignmentFlag.AlignCenter)
        layout.addWidget(self.image)
        self.delay = QTimer(self)
        self.delay.setSingleShot(True)
        self.delay.setInterval(250)
        self.delay.timeout.connect(self._show)
        self.frame = QTimer(self)
        self.frame.setSingleShot(True)
        self.frame.setInterval(24)
        self.frame.timeout.connect(self._render)
        view.viewport().installEventFilter(self)
        view.installEventFilter(self)

    def hide(self):
        self.delay.stop()
        self.frame.stop()
        self.popup.hide()

    def eventFilter(self, watched, event):
        # Qt may deliver final leave/hide events while Python wrappers are
        # already being torn down with their parent dialog.
        if getattr(self, "view", None) is None or not hasattr(self, "delay"):
            return False
        kind = event.type()
        if watched is self._viewport and kind == QEvent.Type.MouseMove:
            self.position = event.position().toPoint()
            if event.buttons() != Qt.MouseButton.NoButton:
                self.hide()
            elif self.popup.isVisible():
                if not self.frame.isActive():
                    self.frame.start()
            else:
                self.delay.start()
        elif kind in {QEvent.Type.Leave, QEvent.Type.Hide, QEvent.Type.MouseButtonPress,
                      QEvent.Type.Wheel, QEvent.Type.WindowDeactivate}:
            self.hide()
        return False

    def _show(self):
        if not self.view.isVisible():
            return
        self._render()

    def _render(self):
        view = self.view
        point = view.mapToScene(self.position)
        pix = view._pix
        if not (0 <= point.x() < pix.width() and 0 <= point.y() < pix.height()):
            self.hide()
            return
        screen = view.screen().availableGeometry()
        width = min(480, max(120, screen.width() - 32), pix.width())
        height = min(580, max(120, screen.height() - 100), pix.height())
        x = max(0, min(pix.width() - width, int(point.x()) - width // 2))
        y = max(0, min(pix.height() - height, int(point.y()) - height // 2))
        # Copy only the visible native-resolution crop; never resize/decode a
        # whole reference page on hover or repaint its selection overlay.
        self.image.setPixmap(pix.copy(x, y, width, height))
        self.popup.adjustSize()
        anchor = view.viewport().mapToGlobal(QPoint(view.viewport().width() + 10, 0))
        px = min(anchor.x(), screen.right() - self.popup.width() + 1)
        py = max(screen.top(), min(anchor.y(), screen.bottom() - self.popup.height() + 1))
        self.popup.move(max(screen.left(), px), py)
        self.popup.show()
