import json
import unicodedata

from PIL import Image
import pytest

from manga_hd_transfer import roundtrip_service as service
from manga_hd_transfer import roundtrip_workspace as workspace
from manga_hd_transfer.roundtrip_restore import RestoreState


def test_workspace_restore_indexes_empty_artifact_sections_once(monkeypatch, tmp_path):
    root = workspace.create(tmp_path, "restore-index")
    sources = []
    for index in range(100):
        source = root / "00_原图" / f"page_{index:04d}.png"
        Image.new("RGB", (16, 16), (index % 255, 32, 48)).save(source)
        sources.append(source)
    workspace.write_queue(root, sources)

    calls = 0
    original = service.workspace_path

    def counted_workspace_path(*args, **kwargs):
        nonlocal calls
        calls += 1
        return original(*args, **kwargs)

    monkeypatch.setattr(service, "workspace_path", counted_workspace_path)
    state = RestoreState(root, include_sfx=True)

    for source in sources:
        row = {"source": source, "edits": [], "message": "待检测"}
        assert state.restore_page(source.stem, row) == "ready"

    assert calls <= 6


def test_workspace_restore_index_still_rejects_symlink_artifacts(tmp_path):
    root = workspace.create(tmp_path, "restore-symlink")
    source = root / "00_原图" / "page.png"
    Image.new("RGB", (16, 16), "white").save(source)
    workspace.write_queue(root, [source])
    outside = tmp_path / "outside.png"
    Image.new("RGB", (16, 16), "black").save(outside)
    export_dir = root / "图片" / "01_透明导出"
    export_dir.mkdir(parents=True)
    link = export_dir / source.name
    try:
        link.symlink_to(outside)
    except (OSError, NotImplementedError):
        pytest.skip("symlink creation is unavailable")

    state = RestoreState(root, include_sfx=True)
    row = {"source": source, "edits": [], "message": "待检测"}
    assert state.restore_page(source.stem, row) == "invalid"


def test_borrowed_restore_helpers_fall_back_without_batch_index(tmp_path):
    root = workspace.create(tmp_path, "borrowed-restore")
    source = root / "00_原图" / "page.png"
    Image.new("RGB", (16, 16), "white").save(source)

    class Borrower:
        dest = root
        _project_context = None
        _restore_imported_clean = RestoreState._restore_imported_clean
        _restore_early_path = RestoreState._restore_early_path

    borrower = Borrower()
    row = {"source": source, "imported_clean": {"stale": True},
           "imported_clean_error": "stale"}
    borrower._restore_early_path(row)

    assert "imported_clean" not in row
    assert "imported_clean_error" not in row


def test_workspace_restore_matches_decomposed_unicode_artifact_names(monkeypatch, tmp_path):
    root = workspace.create(tmp_path, "restore-hfs-normalization")
    source = root / "00_原图" / "café.png"
    Image.new("RGB", (16, 16), "white").save(source)
    workspace.write_queue(root, [source])
    export_dir = root / "图片" / "01_透明导出"
    record_dir = root / "记录" / "01_透明导出"
    export_dir.mkdir(parents=True)
    record_dir.mkdir(parents=True)
    exported = export_dir / unicodedata.normalize("NFD", source.name)
    Image.new("RGBA", (16, 16), (255, 255, 255, 0)).save(exported)
    metadata = dict(width=16, height=16, regions=[],
                    source_sha256=service.sha(source), export_sha256=service.sha(exported))
    record = record_dir / unicodedata.normalize("NFD", f"{source.stem}.json")
    record.write_text(json.dumps(metadata), encoding="utf-8")

    original_workspace_path = service.workspace_path

    def hfs_workspace_path(path_root, relative):
        path = original_workspace_path(path_root, relative)
        if path.exists():
            return path
        decomposed = path.with_name(unicodedata.normalize("NFD", path.name))
        return decomposed if decomposed.exists() else path

    monkeypatch.setattr(service, "workspace_path", hfs_workspace_path)
    state = RestoreState(root, include_sfx=True)
    row = {"source": source, "edits": [], "message": "待检测"}

    assert state.restore_page(source.stem, row) == "found"
    # macOS filesystems may report an NFC spelling for an NFD-backed entry.
    assert unicodedata.normalize("NFC", row["export"].name) == unicodedata.normalize(
        "NFC", exported.name)
    assert service.sha(row["export"]) == service.sha(exported)
