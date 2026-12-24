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
