from __future__ import annotations

"""NVIDIA GPU discovery and Windows/Linux CUDA Torch wheel selection.

BallonsTranslator, manga-image-translator, and Koharu all need a CUDA-enabled
Torch build before ``torch.cuda.is_available()`` can become true.  On Windows
the default PyPI wheel is CPU-only, so Folirina has to install the matching
PyTorch CUDA wheel when an NVIDIA driver is present.  Probe results are cached
because model-center refreshes and runtime repairs ask the same question.
"""

from dataclasses import dataclass
import functools
import os
from pathlib import Path
import re
import shutil
import subprocess


CUDA_TORCH_VERSION = "2.14.1"
CUDA_TORCHVISION_VERSION = "0.29.1"
# Newest wheel first.  A driver reports the highest CUDA runtime it can load;
# older wheels still run on a newer driver.
_CUDA_WHEELS = (
    ((13, 2), "cu132"),
    ((13, 0), "cu130"),
    ((12, 6), "cu126"),
)


@dataclass(frozen=True, slots=True)
class NvidiaProbe:
    present: bool
    name: str = ""
    driver_version: str = ""
    cuda_version: str = ""
    smi_path: str = ""
    detail: str = ""


@dataclass(frozen=True, slots=True)
class CudaTorchPlan:
    tag: str
    index_url: str
    torch_version: str = CUDA_TORCH_VERSION
    torchvision_version: str = CUDA_TORCHVISION_VERSION

    @property
    def specs(self) -> list[str]:
        return [f"torch=={self.torch_version}", f"torchvision=={self.torchvision_version}"]


def parse_cuda_version(text: str) -> str:
    match = re.search(r"CUDA Version:\s*(\d+)\.(\d+)", text or "")
    if not match:
        return ""
    return f"{int(match.group(1))}.{int(match.group(2))}"


def cuda_wheel_tags(cuda_version: str) -> list[str]:
    parts = str(cuda_version or "").strip().split(".")
    if len(parts) < 2 or not parts[0].isdigit() or not parts[1].isdigit():
        return []
    current = (int(parts[0]), int(parts[1]))
    return [tag for minimum, tag in _CUDA_WHEELS if current >= minimum]


def _nvidia_smi_candidates() -> list[str]:
    found: list[str] = []
    which = shutil.which("nvidia-smi")
    if which:
        found.append(which)
    extras = [
        Path(os.environ.get("SystemRoot", r"C:\Windows")) / "System32" / "nvidia-smi.exe",
        Path(r"C:\Program Files\NVIDIA Corporation\NVSMI\nvidia-smi.exe"),
        Path("/usr/bin/nvidia-smi"),
        Path("/usr/lib/wsl/lib/nvidia-smi"),
    ]
    for path in extras:
        text = str(path)
        if text not in found and path.is_file():
            found.append(text)
    return found


@functools.lru_cache(maxsize=1)
def probe_nvidia() -> NvidiaProbe:
    last_error = "未找到 nvidia-smi。"
    for smi in _nvidia_smi_candidates():
        try:
            proc = subprocess.run(
                [smi], capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=8,
            )
        except Exception as exc:
            last_error = f"{smi}: {exc}"
            continue
        output = (proc.stdout or "") + "\n" + (proc.stderr or "")
        if proc.returncode != 0 or ("NVIDIA" not in output.upper() and "CUDA Version" not in output):
            last_error = (output.strip() or f"nvidia-smi 退出码 {proc.returncode}")[-300:]
            continue
        cuda_version = parse_cuda_version(output)
        name = ""
        driver = ""
        try:
            query = subprocess.run(
                [smi, "--query-gpu=name,driver_version", "--format=csv,noheader"],
                capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=8,
            )
            line = (query.stdout or "").strip().splitlines()
            if line:
                parts = [item.strip() for item in line[0].split(",")]
                name = parts[0] if parts else ""
                driver = parts[1] if len(parts) > 1 else ""
        except Exception:
            pass
        if not cuda_version:
            return NvidiaProbe(True, name, driver, "", smi, "已发现 NVIDIA 驱动，但 nvidia-smi 没有报告 CUDA 版本。")
        tags = cuda_wheel_tags(cuda_version)
        detail = f"{name or 'NVIDIA GPU'} · 驱动 {driver or '未知'} · CUDA {cuda_version}"
        if not tags:
            detail += "；当前驱动低于 CUDA 12.6，Folirina 的 CUDA Torch 轮子无法加载。"
        return NvidiaProbe(True, name, driver, cuda_version, smi, detail)
    return NvidiaProbe(False, detail=last_error)


def cuda_torch_plan(probe: NvidiaProbe | None = None) -> CudaTorchPlan | None:
    info = probe if probe is not None else probe_nvidia()
    if not info.present:
        return None
    tags = cuda_wheel_tags(info.cuda_version)
    if not tags:
        return None
    tag = tags[0]
    return CudaTorchPlan(tag, f"https://download.pytorch.org/whl/{tag}")


def cuda_torch_plans(probe: NvidiaProbe | None = None) -> list[CudaTorchPlan]:
    info = probe if probe is not None else probe_nvidia()
    return [
        CudaTorchPlan(tag, f"https://download.pytorch.org/whl/{tag}")
        for tag in cuda_wheel_tags(info.cuda_version)
    ]
