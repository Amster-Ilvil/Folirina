"""Qt adapter for cancellation-safe workspace copy; no QWidget in worker."""
from __future__ import annotations

from threading import Event
from pathlib import Path
from PySide6.QtCore import QObject, QRunnable, Signal


class PackSignals(QObject):
    progress = Signal(int, int, str)
    completed = Signal(object)
    failed = Signal(str)


class PackTask(QRunnable):
    def __init__(self, source: Path, destination: Path, deep: bool):
        super().__init__()
        self.source = Path(source)
        self.destination = Path(destination)
        self.deep = deep
        self.cancelled = Event()
        self.signals = PackSignals()

    def run(self):
        from .workspace_lossless_pack import pack_workspace_copy
        try:
            result = pack_workspace_copy(
                self.source, self.destination,
                levels=(3, 6) if self.deep else (3,),
                progress=lambda done, total, name: self.signals.progress.emit(done, total, name),
                cancel=self.cancelled.is_set,
            )
        except Exception as exc:
            self.signals.failed.emit(f'{type(exc).__name__}: {exc}')
        else:
            self.signals.completed.emit(result)


class CompactArtifactsTask(QRunnable):
    def __init__(self, project: Path):
        super().__init__()
        self.project = project
        self.cancelled = Event()
        self.signals = PackSignals()

    def run(self):
        from .workspace_storage import compact_duplicate_artifacts
        try:
            report = compact_duplicate_artifacts(
                self.project, dry_run=False,
                progress=self.signals.progress.emit, cancel=self.cancelled.is_set,
            )
        except Exception as exc:
            self.signals.failed.emit(str(exc))
        else:
            self.signals.completed.emit(report)
