"""Wheel navigation shared by both reading modes (not the editing canvas)."""
import time
from PySide6.QtCore import Qt

ZOOM_MODIFIERS = Qt.KeyboardModifier.ControlModifier | Qt.KeyboardModifier.MetaModifier


class ReaderWheel:
    """One page per mouse detent; accumulate small trackpad events.
    
    Ignore inertial momentum to prevent a single swipe running through a book.
    A signed delta is already in the OS's chosen scrolling direction.
    """
    def __init__(self):
        self.reset()

    def reset(self):
        self.units = 0.0
        self.kind = None
        self.last_event = 0.0

    def handle(self, event, turn):
        if event.modifiers() & ZOOM_MODIFIERS:
            self.reset()
            return False
        phase = event.phase()
        if phase in (Qt.ScrollPhase.ScrollMomentum, Qt.ScrollPhase.ScrollEnd):
            self.reset()
            event.accept()
            return True
        if phase == Qt.ScrollPhase.ScrollBegin:
            self.reset()
        pixel = event.pixelDelta().y()
        angle = event.angleDelta().y()
        kind = 'pixel' if pixel else 'angle'
        delta = float(pixel or angle)
        threshold = 60.0 if pixel else 120.0
        now = time.monotonic()
        if not delta:
            event.accept()
            return True
        if self.kind != kind or now - self.last_event > .35 or delta * self.units < 0:
            self.units = 0.0
        self.kind = kind
        self.last_event = now
        self.units += delta
        if abs(self.units) >= threshold:
            step = -1 if self.units > 0 else 1
            self.units = 0.0
            turn(step)
        event.accept()
        return True
