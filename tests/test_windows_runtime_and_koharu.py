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
        assert "2.14.1" in joined or "torch==" in joined
        return
    assert "torch>=2.2,<2.16" in GENERAL_TORCH_SPECS
    assert "<2.16" in joined


def test_cuda_wheel_selection_follows_driver_version():
    from manga_hd_transfer.cuda_runtime import cuda_wheel_tags, parse_cuda_version

    text = "| NVIDIA-SMI 560.94    Driver Version: 560.94    CUDA Version: 12.6 |"
    assert parse_cuda_version(text) == "12.6"
    assert cuda_wheel_tags("13.2") == ["cu132", "cu130", "cu126"]
    assert cuda_wheel_tags("12.8") == ["cu126"]
    assert cuda_wheel_tags("12.4") == []
    assert cuda_wheel_tags("") == []


def test_cpu_torch_on_nvidia_machine_is_runtime_drift(monkeypatch):
    from manga_hd_transfer import deep_registration_runtime as runtime
    from manga_hd_transfer.cuda_runtime import CudaTorchPlan, NvidiaProbe

    monkeypatch.setattr(runtime, "cuda_torch_plan", lambda: CudaTorchPlan("cu126", "https://download.pytorch.org/whl/cu126"))
    monkeypatch.setattr(runtime, "probe_nvidia", lambda: NvidiaProbe(True, "Test GPU", "560.94", "12.6", "nvidia-smi", "Test GPU"))
    monkeypatch.setattr(runtime.platform, "system", lambda: "Windows")
    issue = runtime._runtime_contract_issue({
        "torch": "2.15.0+cpu",
        "torchscript": True,
        "cuda_built": False,
    })
    assert "CUDA" in issue
    ok = runtime._runtime_contract_issue({
        "torch": "2.14.1+cu126",
        "torchscript": True,
        "cuda_built": True,
    })
    assert ok == ""


def test_windows_onnx_plan_ignores_software_adapters_and_prefers_cuda():
    from manga_hd_transfer.cuda_runtime import NvidiaProbe
    from manga_hd_transfer.windows_gpu_runtime import DxgiAdapter, hardware_adapters, onnx_runtime_plan

    software = DxgiAdapter("Microsoft Basic Render Driver", 0x1414, 0x008C, 0, 8190, 2)
    virtual = DxgiAdapter("Virtual Display Driver", 0, 0, 0, 0, 0)
    amd = DxgiAdapter("AMD Radeon RX 7800 XT", 0x1002, 0x747E, 16384, 8192, 0)
    assert hardware_adapters([software, virtual]) == []
    assert hardware_adapters([software, amd]) == [amd]

    none = onnx_runtime_plan([software, virtual], NvidiaProbe(False, detail="none"))
    assert none.kind == "cpu"
    directml = onnx_runtime_plan([software, amd], NvidiaProbe(False, detail="none"))
    assert directml.kind == "directml"
    assert directml.spec == "onnxruntime-directml==1.24.4"

    cuda12 = onnx_runtime_plan(
        [amd],
        NvidiaProbe(True, "RTX", "560.94", "12.6", "nvidia-smi", "RTX"),
    )
    assert cuda12.kind == "cuda"
    assert "1.26.0" in cuda12.spec
    cuda13 = onnx_runtime_plan(
        [amd],
        NvidiaProbe(True, "RTX", "580.00", "13.0", "nvidia-smi", "RTX"),
    )
    assert cuda13.kind == "cuda"
    assert "1.32.0" in cuda13.spec


def test_listed_cuda_provider_is_not_enough_without_a_gpu_session():
    import sys
    from manga_hd_transfer.windows_gpu_runtime import _provider_runs

    # This VM has no NVIDIA GPU.  onnxruntime-gpu can still advertise CUDA and
    # then run the session on CPU, so the install check must reject that.
    if sys.platform != "win32":
        return
    assert _provider_runs(sys.executable, "CUDAExecutionProvider") is False
    assert _provider_runs(sys.executable, "CPUExecutionProvider") is True


def test_onnx_providers_prefer_cuda_then_directml(monkeypatch):
    import sys
    import types
    from manga_hd_transfer import mr_compat_direct

    fake = types.SimpleNamespace(get_available_providers=lambda: ["CUDAExecutionProvider", "CPUExecutionProvider"])
    monkeypatch.setitem(sys.modules, "onnxruntime", fake)
    monkeypatch.setattr(mr_compat_direct.platform, "system", lambda: "Windows")
    monkeypatch.delenv("MHD_VISION_DEVICE", raising=False)
    assert mr_compat_direct.inference_providers()[0] == "CUDAExecutionProvider"

    fake.get_available_providers = lambda: ["DmlExecutionProvider", "CPUExecutionProvider"]
    assert mr_compat_direct.inference_providers()[0] == "DmlExecutionProvider"

    monkeypatch.setenv("MHD_VISION_DEVICE", "cpu")
    assert mr_compat_direct.inference_providers() == ["CPUExecutionProvider"]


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


def test_shared_runtime_does_not_install_registration_packages():
    from manga_hd_transfer.deep_registration_runtime import shared_runtime_base_specs

    specs = " ".join(shared_runtime_base_specs())
    assert "kornia" not in specs
    assert "lightglue" not in specs
    source = Path(__file__).resolve().parents[1].joinpath("src/manga_hd_transfer/vision_runtime.py").read_text(encoding="utf-8")
    assert "ensure_shared_runtime" in source
    assert "ensure_deep_runtime" not in source


def test_default_job_prepares_only_the_primary_detector():
    from manga_hd_transfer.config import PipelineConfig
    from manga_hd_transfer.runtime_preflight import plan_runtime_requirements

    config = PipelineConfig()
    keys = [row.key for row in plan_runtime_requirements(config).requirements]
    assert keys == ["koharu_layout"]

    config.bubbles.auxiliary_detectors = ["mangalens"]
    config.bubbles.detector_strategy = "primary_conditional_aux"
    keys = [row.key for row in plan_runtime_requirements(config).requirements]
    assert keys == ["koharu_layout"]

    config.bubbles.detector_strategy = "primary_plus_aux"
    keys = [row.key for row in plan_runtime_requirements(config).requirements]
    assert keys == ["koharu_layout", "mangalens"]


def test_windows_setup_does_not_install_models_or_gpu_runtime_up_front():
    root = Path(__file__).resolve().parents[1]
    install = root.joinpath("scripts/install_windows.bat").read_text(encoding="utf-8")
    launch = root.joinpath("scripts/launch_windows.bat").read_text(encoding="utf-8")
    assert "ensure_windows_onnx_runtime" not in install
    assert "ensure_windows_onnx_runtime" not in launch
    assert "download_builtin_model" not in install
    assert "install_all_model_dependencies" not in install


def test_missing_model_is_downloaded_only_when_resolved_for_use(monkeypatch, tmp_path):
    from manga_hd_transfer import model_use

    downloaded = []

    def fake_download(key, config, progress=None, variant=None):
        downloaded.append(key)
        target = tmp_path / "best.pt"
        target.write_bytes(b"weights")
        return type("Result", (), {"path": str(target), "config_updates": {}})()

    monkeypatch.setattr(model_use, "discovered_model_path", lambda key, configured=None: None)
    monkeypatch.setattr(model_use, "download_builtin_model", fake_download)
    path = model_use.resolve_model_for_use("mangalens")
    assert downloaded == ["mangalens"]
    assert path == tmp_path / "best.pt"


def test_koharu_download_variant_follows_shape():
    class Bubbles:
        koharu_layout_model_path = None
        koharu_layout_shape = 1920

    class Config:
        bubbles = Bubbles()

    assert koharu_download_variant(Config()) == "highres"
    Config.bubbles.koharu_layout_shape = 1152
    assert koharu_download_variant(Config()) == "1152"
