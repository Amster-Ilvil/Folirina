import threading
import time
from types import SimpleNamespace

from PIL import Image
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication

from manga_hd_transfer import roundtrip_workspace as workspace
from manga_hd_transfer.roundtrip_restore import RestoreState
from manga_hd_transfer.studio_roundtrip_page import RoundtripPage


def test_cancelled_workspace_restore_resumes_and_clears_pending_flags(monkeypatch, tmp_path):
    app = QApplication.instance() or QApplication([])
    root = workspace.create(tmp_path, "restore-cancel")
    sources = []
    for index in range(3):
        source = root / "00_原图" / f"page_{index}.png"
        Image.new("RGB", (16, 16), (index * 30, 40, 50)).save(source)
        sources.append(source)
    workspace.write_queue(root, sources)
    studio = SimpleNamespace(
        state=SimpleNamespace(config=SimpleNamespace(
            bubbles=SimpleNamespace(model_copy=lambda **_: None))),
        _busy_running=lambda: False,
    )
    page = RoundtripPage(studio)
    original_restore = RestoreState.restore_page
    original_ended = page.ended
    ended_state = {}
    def capture_ended():
        ended_state.update(mode=page._mode,
                           interrupted=page._task.isInterruptionRequested(),
                           recorded_interruption=page._task.interrupted,
                           messages=[row["message"] for row in page.pages.values()])
        original_ended()
    page.ended = capture_ended
    first_restored = threading.Event()
    release_first = threading.Event()
    calls = 0

    def pause_after_first(self, key, row):
        nonlocal calls
        result = original_restore(self, key, row)
        calls += 1
        if calls == 1:
            first_restored.set()
            if not release_first.wait(10):
                raise TimeoutError("test did not release the first restored page")
        return result

    def pump_until(predicate):
        deadline = time.monotonic() + 20
        while not predicate() and time.monotonic() < deadline:
            app.processEvents()
            QTest.qWait(2)
        assert predicate()

    monkeypatch.setattr(RestoreState, "restore_page", pause_after_first)
    try:
        page.open_portable_workspace(root)
        pump_until(first_restored.is_set)
        page._task.requestInterruption()
        release_first.set()
        pump_until(lambda: page._task is None)

        rows = list(page.pages.values())
        assert rows[0]["message"] == "待检测"
        assert ended_state["recorded_interruption"] is True
        assert all(row["message"] == "读取已暂停 · 可重新读取" for row in rows[1:]), (
            [row["message"] for row in rows], ended_state)
        assert all(row.get("needs_restore") is True for row in rows[1:])

        resume_calls = []

        def track_resume(self, key, row):
            resume_calls.append(key)
            return original_restore(self, key, row)

        pending_keys = {row["source"].stem for row in rows[1:]}
        monkeypatch.setattr(RestoreState, "restore_page", track_resume)
        page.read_exports()
        pump_until(lambda: page._task is None)

        # read_exports() requeues every page after a pause; the pending pages
        # must be included, and a full reread is allowed to restore page_0 too.
        assert pending_keys <= set(resume_calls)
        assert page._restore_tally.get("ready") == 3
        assert all(row["message"] == "待检测" for row in page.pages.values())
        assert all("needs_restore" not in row for row in page.pages.values())
    finally:
        release_first.set()
        if page._task is not None:
            page._task.requestInterruption()
            pump_until(lambda: page._task is None)
        page.close()
        app.processEvents()
