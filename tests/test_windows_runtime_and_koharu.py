from __future__ import annotations

import json
from pathlib import Path

from manga_hd_transfer.deep_registration_runtime import GENERAL_TORCH_SPECS, shared_torch_specs
from manga_hd_transfer.model_downloads import (
    ensure_koharu_runtime_files,
    import_builtin_model,
    koharu_download_variant,
    koharu_variant_for_model_dir,
    model_path_complete,
)


def test_windows_linux_torch_spec_stays_below_2_16():
    specs = shared_torch_specs()
    joined = " ".join(specs)
    if any(spec.startswith("torch==") for spec in specs):
        return
    assert "torch>=2.2,<2.16" in GENERAL_TORCH_SPECS
    assert "<2.16" in joined


def test_official_highres_snapshot_is_made_loadable(tmp_path: Path):
    model_dir = tmp_path / "koharu-layout-highres"
    model_dir.mkdir()
    (model_dir / "model.safetensors").write_bytes(b"fake-weights")
    (model_dir / "config.json").write_text(
        json.dumps({"architecture": "RFDETRSeg2XLarge", "resolution": 1920, "num_select": 160}),
        encoding="utf-8",
    )
    assert koharu_variant_for_model_dir(model_dir) == "highres"
    assert ensure_koharu_runtime_files(model_dir)
    assert (model_dir / "inference_config.json").is_file()
    loader = (model_dir / "load_model.py").read_text(encoding="utf-8")
    assert "resolution=1920" in loader
    assert model_path_complete("koharu_layout", model_dir)


def test_import_official_highres_snapshot_without_folirina_loader(tmp_path: Path, monkeypatch):
    source = tmp_path / "official-highres"
    source.mkdir()
    (source / "model.safetensors").write_bytes(b"fake-weights")
    (source / "config.json").write_text(
        json.dumps({"architecture": "RFDETRSeg2XLarge", "resolution": 1920, "num_select": 160}),
        encoding="utf-8",
    )
    home = tmp_path / "models"
    monkeypatch.setenv("FOLIRINA_MODEL_HOME", str(home))
    result = import_builtin_model("koharu_layout", source)
    installed = Path(result.path)
    assert installed.is_dir()
    assert (installed / "load_model.py").is_file()
    assert (installed / "inference_config.json").is_file()
    assert koharu_variant_for_model_dir(installed) == "highres"
    assert not (source / "load_model.py").exists()


def test_windows_default_font_resolves_when_fonts_exist():
    import sys
    from manga_hd_transfer.lettering import find_font_for_text

    if sys.platform != "win32":
        return
    path = find_font_for_text(None, "中文测试")
    assert Path(path).is_file()


def test_koharu_download_variant_follows_shape():
    class Bubbles:
        koharu_layout_model_path = None
        koharu_layout_shape = 1920

    class Config:
        bubbles = Bubbles()

    assert koharu_download_variant(Config()) == "highres"
    Config.bubbles.koharu_layout_shape = 1152
    assert koharu_download_variant(Config()) == "1152"
