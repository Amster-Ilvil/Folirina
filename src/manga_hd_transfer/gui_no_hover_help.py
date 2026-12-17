"""Suppress desktop hover help without disabling click, focus or menu navigation."""
from PySide6.QtCore import QEvent, QObject
from PySide6.QtWidgets import QToolTip

_HOVER_HELP_EVENTS = frozenset({
    QEvent.Type.ToolTip, QEvent.Type.GraphicsSceneHelp, QEvent.Type.StatusTip,
})


class _NoHoverHelp(QObject):
    def eventFilter(self, _receiver, event):
        if event.type() in _HOVER_HELP_EVENTS:
            event.accept()
            return True
        return False


def install_no_hover_help(app):
    active = getattr(app, "_folirina_no_hover_help", None)
    if active is None:
        active = _NoHoverHelp(app)
        app._folirina_no_hover_help = active
        app.installEventFilter(active)
        QToolTip.hideText()
    return active
