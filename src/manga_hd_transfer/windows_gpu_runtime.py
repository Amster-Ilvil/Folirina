from __future__ import annotations

"""Windows GPU discovery and ONNX Runtime package selection.

PyTorch models use the isolated CUDA runtime when an NVIDIA driver is present.
The desktop ONNX path is separate: the default ``onnxruntime`` wheel exposes
only CPU, so a Windows GPU machine has to install either ``onnxruntime-gpu``
or ``onnxruntime-directml`` before Koharu ONNX and CTD can leave the CPU.

The package split follows the public install notes of comic-translate
(``onnxruntime-gpu`` on NVIDIA), manga-translator-ui (CUDA 12.6 vs CUDA 13
wheels), BallonsTranslator and the manga-translator-ui DirectML work
(``DmlExecutionProvider`` for AMD/Intel), and Koharu (pick the GPU runtime
from the driver, then download it).  ``torch-directml`` is not used: the
current wheel requires Torch 2.4.1, and Koharu's RF-DETR runtime needs a
newer Torch with ``torch.jit.script``.
"""

from dataclasses import dataclass
import ctypes
from ctypes import wintypes
import functools
import os
from pathlib import Path
import platform
import subprocess
import sys
import sysconfig

from .cuda_runtime import cuda_torch_plan, probe_nvidia


# DXGI_ADAPTER_FLAG_SOFTWARE.  Microsoft Basic Render Driver also shows up
# with this flag clear, so the name check stays as well.
_DXGI_ADAPTER_FLAG_SOFTWARE = 2
_SOFTWARE_MARKERS = (
    "microsoft basic render",
    "microsoft basic display",
    "virtual display",
    "remote display",
    "hyper-v",
    "vmware",
    "virtualbox",
    "qxl",
)
_ORT_DISTRIBUTIONS = ("onnxruntime", "onnxruntime-gpu", "onnxruntime-directml")
DIRECTML_SPEC = "onnxruntime-directml==1.24.4"
CPU_SPEC = "onnxruntime>=1.20,<2"
# Tiny Add model.  onnxruntime-gpu lists CUDAExecutionProvider even when the
# CUDA DLLs are missing, and DirectML does the same when no device matches.
# A real session is the only check that the provider actually ran.
_TINY_ADD_ONNX = (
    "CAg6VAoOCgFhCgFiEgFjIgNBZGQSA2FkZFoTCgFhEg4KDAgBEggKAggBCgIIBFoTCgFi"
    "Eg4KDAgBEggKAggBCgIIBGITCgFjEg4KDAgBEggKAggBCgIIBEIECgAQDQ=="
)


@dataclass(frozen=True, slots=True)
class DxgiAdapter:
    name: str
    vendor_id: int
    device_id: int
    dedicated_mb: int
    shared_mb: int
    flags: int

    @property
    def software(self) -> bool:
        if self.flags & _DXGI_ADAPTER_FLAG_SOFTWARE:
            return True
        lowered = self.name.casefold()
        return any(marker in lowered for marker in _SOFTWARE_MARKERS)


@dataclass(frozen=True, slots=True)
class OnnxRuntimePlan:
    kind: str
    spec: str
    provider: str
    detail: str

    @property
    def extras(self) -> list[str]:
        if self.kind == "cuda":
            return ["cuda", "cudnn"]
        return []


def _is_windows() -> bool:
    return platform.system() == "Windows"


@functools.lru_cache(maxsize=1)
def list_dxgi_adapters() -> tuple[DxgiAdapter, ...]:
    if not _is_windows():
        return ()
    try:
        return tuple(_enum_dxgi_adapters())
    except Exception:
        return ()


def hardware_adapters(adapters: tuple[DxgiAdapter, ...] | list[DxgiAdapter] | None = None) -> list[DxgiAdapter]:
    rows = list(list_dxgi_adapters() if adapters is None else adapters)
    return [row for row in rows if not row.software]


def onnx_runtime_plan(
    adapters: tuple[DxgiAdapter, ...] | list[DxgiAdapter] | None = None,
    nvidia=None,
) -> OnnxRuntimePlan:
    """Choose the ONNX Runtime wheel this Windows machine can actually use."""
    if not _is_windows() and adapters is None and nvidia is None:
        return OnnxRuntimePlan("cpu", CPU_SPEC, "CPUExecutionProvider", "非 Windows，保持 CPU ONNX Runtime。")
    gpu = probe_nvidia() if nvidia is None else nvidia
    plan = cuda_torch_plan(gpu) if gpu is not None else None
    hardware = hardware_adapters(adapters)
    if plan is not None:
        cuda = _cuda_tuple(getattr(gpu, "cuda_version", ""))
        if cuda >= (13, 0):
            spec = "onnxruntime-gpu[cuda,cudnn]==1.32.0"
            detail = f"NVIDIA 驱动 CUDA {gpu.cuda_version}，安装 CUDA 13 的 onnxruntime-gpu 1.32.0。"
        else:
            spec = "onnxruntime-gpu[cuda,cudnn]==1.26.0"
            detail = f"NVIDIA 驱动 CUDA {gpu.cuda_version}，安装 CUDA 12 的 onnxruntime-gpu 1.26.0。"
        return OnnxRuntimePlan("cuda", spec, "CUDAExecutionProvider", detail)
    if hardware:
        names = "、".join(row.name for row in hardware)
        return OnnxRuntimePlan(
            "directml",
            DIRECTML_SPEC,
            "DmlExecutionProvider",
            f"检测到 {names}，安装 onnxruntime-directml，供 AMD/Intel 以及没有 CUDA 的显卡使用。",
        )
    return OnnxRuntimePlan(
        "cpu",
        CPU_SPEC,
        "CPUExecutionProvider",
        "没有可用于计算的 Windows 显卡，ONNX 保持 CPU。",
    )


def installed_ort_distribution() -> str:
    try:
        from importlib.metadata import PackageNotFoundError, version
    except Exception:
        return ""
    for name in _ORT_DISTRIBUTIONS:
        try:
            version(name)
            return name
        except PackageNotFoundError:
            continue
        except Exception:
            continue
    return ""


_ORT_PREPARED = False


def prepare_onnx_runtime_before_import() -> None:
    """Install the Windows GPU ONNX wheel the first time an ONNX model runs.

    The replacement has to happen before this process imports onnxruntime.
    A later pip install cannot reload a CPU module that is already loaded.
    """
    global _ORT_PREPARED
    if _ORT_PREPARED or not _is_windows():
        return
    if "onnxruntime" in sys.modules:
        _ORT_PREPARED = True
        return
    ensure_windows_onnx_runtime()
    _ORT_PREPARED = True


def load_onnxruntime():
    prepare_onnx_runtime_before_import()
    import onnxruntime as ort
    return ort


def ensure_windows_onnx_runtime(python: str | Path | None = None) -> str:
    """Install the ONNX Runtime wheel selected for this Windows GPU.

    A failed GPU install restores the CPU wheel so the desktop app can still
    start.  The function is a no-op off Windows and when the planned package
    is already present.
    """
    if not _is_windows():
        return "skip"
    py = str(python or sys.executable)
    plan = onnx_runtime_plan()
    if plan.kind == "cpu":
        return plan.detail
    current = _distribution_for(py)
    wanted = plan.spec.split("[", 1)[0].split("=", 1)[0]
    if current == wanted and _provider_runs(py, plan.provider):
        return f"{plan.detail} 已安装。"
    try:
        _replace_ort(py, plan)
    except Exception as exc:
        _restore_cpu_ort(py)
        return f"GPU ONNX Runtime 安装失败，已回到 CPU：{exc}"
    if not _provider_runs(py, plan.provider):
        if plan.kind == "cuda":
            fallback = OnnxRuntimePlan(
                "directml", DIRECTML_SPEC, "DmlExecutionProvider",
                "CUDA ONNX Runtime 没有真正跑在 GPU 上，改用 DirectML。",
            )
            try:
                _replace_ort(py, fallback)
            except Exception as exc:
                _restore_cpu_ort(py)
                return f"CUDA 与 DirectML 都不可用，已回到 CPU：{exc}"
            if _provider_runs(py, fallback.provider):
                return fallback.detail
        _restore_cpu_ort(py)
        return "GPU ONNX Runtime 安装后会话仍落在 CPU，已回到 CPU 包。"
    return plan.detail


def preload_cuda_libraries() -> None:
    """Load CUDA/cuDNN DLLs before an ONNX CUDA session is created.

    onnxruntime-gpu can reuse the NVIDIA libraries shipped with the CUDA
    PyTorch wheel.  The desktop process usually has no Torch of its own, so
    the isolated runtime's ``torch/lib`` directory is added as well.
    """
    if not _is_windows():
        return
    for directory in _cuda_dll_directories():
        try:
            os.add_dll_directory(str(directory))
        except (AttributeError, OSError, FileNotFoundError):
            pass
    try:
        import onnxruntime as ort
    except Exception:
        return
    preload = getattr(ort, "preload_dlls", None)
    if callable(preload):
        try:
            preload()
        except Exception:
            pass


def _cuda_tuple(text: str) -> tuple[int, int]:
    parts = str(text or "").split(".")
    if len(parts) < 2 or not parts[0].isdigit() or not parts[1].isdigit():
        return (0, 0)
    return (int(parts[0]), int(parts[1]))


def _distribution_for(python: str) -> str:
    script = (
        "import importlib.metadata as m\n"
        "names=('onnxruntime-gpu','onnxruntime-directml','onnxruntime')\n"
        "found=''\n"
        "for name in names:\n"
        "    try:\n"
        "        m.version(name); found=name; break\n"
        "    except m.PackageNotFoundError:\n"
        "        pass\n"
        "print(found)\n"
    )
    try:
        proc = subprocess.run([python, "-c", script], capture_output=True, text=True, timeout=30)
    except Exception:
        return ""
    return (proc.stdout or "").strip().splitlines()[-1] if proc.returncode == 0 and proc.stdout.strip() else ""


def _provider_runs(python: str, provider: str) -> bool:
    script = (
        "import base64, tempfile, os\n"
        "from pathlib import Path\n"
        "import numpy as np\n"
        "import onnxruntime as ort\n"
        "from manga_hd_transfer.windows_gpu_runtime import preload_cuda_libraries\n"
        "preload_cuda_libraries()\n"
        f"raw = base64.b64decode({_TINY_ADD_ONNX!r})\n"
        "path = Path(tempfile.gettempdir()) / 'folirina-ort-gpu-probe.onnx'\n"
        "path.write_bytes(raw)\n"
        "options = ort.SessionOptions()\n"
        "options.enable_mem_pattern = False\n"
        f"session = ort.InferenceSession(str(path), sess_options=options, providers=[{provider!r}, 'CPUExecutionProvider'])\n"
        "used = session.get_providers()[0] if session.get_providers() else ''\n"
        "out = session.run(None, {'a': np.ones((1, 4), np.float32), 'b': np.full((1, 4), 2, np.float32)})\n"
        "print(used)\n"
        "print(float(out[0].sum()))\n"
    )
    try:
        proc = subprocess.run([python, "-c", script], capture_output=True, text=True, timeout=60)
    except Exception:
        return False
    lines = [line.strip() for line in (proc.stdout or "").splitlines() if line.strip()]
    return proc.returncode == 0 and len(lines) >= 2 and lines[-2] == provider and lines[-1] == "12.0"


def _replace_ort(python: str, plan: OnnxRuntimePlan) -> None:
    subprocess.run(
        [python, "-m", "pip", "uninstall", "-y", *_ORT_DISTRIBUTIONS],
        capture_output=True, text=True, timeout=180,
    )
    command = [python, "-m", "pip", "install", plan.spec]
    proc = subprocess.run(command, capture_output=True, text=True, timeout=600)
    if proc.returncode != 0:
        raise RuntimeError((proc.stderr or proc.stdout or "pip install failed")[-1500:])


def _restore_cpu_ort(python: str) -> None:
    subprocess.run(
        [python, "-m", "pip", "uninstall", "-y", "onnxruntime-gpu", "onnxruntime-directml"],
        capture_output=True, text=True, timeout=180,
    )
    subprocess.run(
        [python, "-m", "pip", "install", CPU_SPEC],
        capture_output=True, text=True, timeout=300,
    )


def _cuda_dll_directories() -> list[Path]:
    found: list[Path] = []
    roots = [Path(sysconfig.get_paths().get("purelib") or "")]
    try:
        from .deep_registration_runtime import venv_dir
        roots.append(venv_dir() / "Lib" / "site-packages")
    except Exception:
        pass
    for root in roots:
        if not root:
            continue
        torch_lib = root / "torch" / "lib"
        if torch_lib.is_dir():
            found.append(torch_lib)
        nvidia = root / "nvidia"
        if nvidia.is_dir():
            for child in nvidia.iterdir():
                for leaf in ("bin", "lib"):
                    folder = child / leaf
                    if folder.is_dir():
                        found.append(folder)
    # Preserve order while dropping duplicates.
    unique: list[Path] = []
    seen: set[str] = set()
    for path in found:
        key = str(path).casefold()
        if key not in seen:
            seen.add(key)
            unique.append(path)
    return unique


def _enum_dxgi_adapters() -> list[DxgiAdapter]:
    class GUID(ctypes.Structure):
        _fields_ = [
            ("Data1", wintypes.DWORD),
            ("Data2", wintypes.WORD),
            ("Data3", wintypes.WORD),
            ("Data4", ctypes.c_ubyte * 8),
        ]

    class LUID(ctypes.Structure):
        _fields_ = [("LowPart", wintypes.DWORD), ("HighPart", wintypes.LONG)]

    class DXGI_ADAPTER_DESC1(ctypes.Structure):
        _fields_ = [
            ("Description", ctypes.c_wchar * 128),
            ("VendorId", wintypes.UINT),
            ("DeviceId", wintypes.UINT),
            ("SubSysId", wintypes.UINT),
            ("Revision", wintypes.UINT),
            ("DedicatedVideoMemory", ctypes.c_size_t),
            ("DedicatedSystemMemory", ctypes.c_size_t),
            ("SharedSystemMemory", ctypes.c_size_t),
            ("AdapterLuid", LUID),
            ("Flags", wintypes.UINT),
        ]

    dxgi = ctypes.WinDLL("dxgi")
    create = dxgi.CreateDXGIFactory1
    create.argtypes = [ctypes.POINTER(GUID), ctypes.POINTER(ctypes.c_void_p)]
    create.restype = ctypes.c_long
    iid = GUID(0x770AAE78, 0xF26F, 0x4DBA, (ctypes.c_ubyte * 8)(0xA8, 0x29, 0x25, 0x3C, 0x83, 0xD1, 0xB3, 0x87))
    factory = ctypes.c_void_p()
    hr = create(ctypes.byref(iid), ctypes.byref(factory))
    if hr != 0 or not factory.value:
        return []
    vtbl = ctypes.cast(factory, ctypes.POINTER(ctypes.POINTER(ctypes.c_void_p))).contents
    enum_adapters = ctypes.WINFUNCTYPE(
        ctypes.c_long, ctypes.c_void_p, wintypes.UINT, ctypes.POINTER(ctypes.c_void_p)
    )(vtbl[12])
    rows: list[DxgiAdapter] = []
    index = 0
    while True:
        adapter = ctypes.c_void_p()
        if enum_adapters(factory, index, ctypes.byref(adapter)) != 0 or not adapter.value:
            break
        adapter_vtbl = ctypes.cast(adapter, ctypes.POINTER(ctypes.POINTER(ctypes.c_void_p))).contents
        # IDXGIAdapter1::GetDesc1 is slot 10.
        get_desc = ctypes.WINFUNCTYPE(
            ctypes.c_long, ctypes.c_void_p, ctypes.POINTER(DXGI_ADAPTER_DESC1)
        )(adapter_vtbl[10])
        desc = DXGI_ADAPTER_DESC1()
        if get_desc(adapter, ctypes.byref(desc)) == 0:
            rows.append(DxgiAdapter(
                str(desc.Description).strip(),
                int(desc.VendorId),
                int(desc.DeviceId),
                int(desc.DedicatedVideoMemory // (1024 * 1024)),
                int(desc.SharedSystemMemory // (1024 * 1024)),
                int(desc.Flags),
            ))
        index += 1
    return rows
