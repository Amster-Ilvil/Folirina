"""Multi-original import + retouch-exit overlay restoration (source-level guards)."""
import inspect
from manga_hd_transfer import studio_roundtrip_page as page

def test_pick_originals_is_multi_select():
    src = inspect.getsource(page.RoundtripPage.pick_originals)
    assert "getOpenFileNames" in src
    assert "getOpenFileName(" not in src.replace("getOpenFileNames(", "")

def test_drop_accepts_many_files():
    assert hasattr(page.RoundtripPage, "dropEvent")
    assert hasattr(page.RoundtripPage, "dragEnterEvent")
    src = inspect.getsource(page.RoundtripPage.dropEvent)
    assert "add_paths" in src and "image_files" in src

def test_exit_retouch_restores_overlay():
    for name in ("exit_translation_brush", "_escape_brush", "cancel_canvas_gesture"):
        src = inspect.getsource(getattr(page.RoundtripPage, name))
        assert "overlay()" in src, name
    src = inspect.getsource(page.RoundtripPage._show_repair_section)
    assert "exit_translation_brush" in src

def test_task_interrupted_property():
    assert isinstance(inspect.getattr_static(page.RoundtripTask, "interrupted"), property)
