from __future__ import annotations

"""Isolated runtime for optional local vision/OCR processors.

The Qt application may run on Python 3.14 where a partially-compatible PyTorch
wheel can be importable but fail later in torch.distributed/RPC initialisation.
All optional vision models therefore run in the already isolated Python
3.10-3.13 Torch environment used by deep registration.  A persistent JSONL
worker keeps models cached across pages and prevents Torch/Ultralytics from ever
being imported into the GUI process.
"""

from dataclasses import dataclass
from contextlib import contextmanager
import functools
import atexit
import json
import os
import platform
from pathlib import Path
import queue
import subprocess
import sys
import tempfile
import time
import threading
from typing import Any, Callable

import numpy as np

from .deep_registration_runtime import (
    ensure_runtime as ensure_deep_runtime,
    require_runtime_python,
    venv_python as deep_venv_python,
    runtime_root as deep_runtime_root,
    _install_env as deep_install_env,
    _pip_install as deep_pip_install,
    _run as deep_run,
    shared_torch_specs,
)

ProgressFn = Callable[[str], None]


@dataclass(frozen=True, slots=True)
class VisionRuntimeStatus:
    key: str
    ready: bool
    python: str | None
    detail: str


def worker_script() -> Path:
    return Path(__file__).with_name("vision_model_worker.py")


def _emit(cb: ProgressFn | None, msg: str) -> None:
    if cb is not None:
        cb(str(msg))


def _feature_marker(py: Path, key: str) -> tuple[bool, str]:
    imports = {
        "mangalens": "import torch,torchvision,ultralytics",
        "ysg_obb": "import torch,torchvision,ultralytics",
        "rtdetr_v2": "import torch,torchvision,transformers,safetensors",
        "sam2": "import torch,torchvision,sam2",
        "koharu_layout": "import torch,torchvision,rfdetr,safetensors,PIL",
        "manga_ocr": "import torch,torchvision,transformers,safetensors,PIL",
        "baberu_ocr": "import onnxruntime,numpy,PIL",
        "ocr48px": "import torch,einops,numpy,PIL",
        "hayai_ocr": "import torch,numpy,PIL,hayai_ocr",
    }
    statement = imports.get(str(key))
    if not statement:
        return False, f"未知视觉运行时：{key}"
    script = statement + "; print('ready')"
    try:
        proc = subprocess.run(
            [str(py), "-c", script], capture_output=True, text=True,
            encoding="utf-8", errors="replace", timeout=120,
            env=deep_install_env(),
        )
    except Exception as exc:
        return False, str(exc)
    if proc.returncode != 0:
        return False, (proc.stderr or proc.stdout or "import failed").strip()[-4000:]
    return True, "ready"


def _vision_runtime_python() -> Path:
    """Use the shared Torch venv for vision even when LightGlue extras are absent.

    Vision models only require the shared interpreter/Torch stack; they must not be
    blocked by unrelated deep-registration extras such as LightGlue/Kornia.
    """
    try:
        return require_runtime_python()
    except Exception:
        py = deep_venv_python()
        if py.exists():
            return py
        raise


@functools.lru_cache(maxsize=16)
def runtime_status(key: str) -> VisionRuntimeStatus:
    """Probe an optional vision runtime once per process/key.

    The probe imports Torch/RF-DETR in a fresh subprocess and can take seconds
    or, under memory pressure, much longer. Re-running it before every layout
    request makes multi-page CPU batches stall even though the already-started
    worker is healthy. Installation/repair paths explicitly clear this cache.
    """
    key = str(key)
    try:
        py = _vision_runtime_python()
    except Exception as exc:
        return VisionRuntimeStatus(str(key), False, None, "共享独立 Torch 运行环境未就绪：" + str(exc))
    ok, detail = _feature_marker(py, str(key))
    label = {
        "mangalens":"MangaLens", "ysg_obb":"YSG YOLO OBB", "rtdetr_v2":"RT-DETR-v2", "sam2":"SAM 2.1",
        "koharu_layout":"Koharu Layout RF-DETR Seg 2XL", "manga_ocr":"Manga OCR",
        "baberu_ocr":"Baberu OCR", "ocr48px":"48px AR OCR", "hayai_ocr":"Hayai OCR 2.3 · v2.5-nova",
    }.get(str(key), str(key))
    if ok:
        return VisionRuntimeStatus(str(key), True, str(py), f"{label} 独立运行环境已就绪：{py}")
    return VisionRuntimeStatus(str(key), False, str(py), f"{label} 独立运行环境缺依赖：{detail}")


def _install_mangalens(py: Path, progress: ProgressFn | None) -> None:
    _emit(progress, "在独立 Torch venv 中安装 MangaLens / Ultralytics；不会修改 GUI Python 3.14。")
    deep_pip_install(py, [
        "filelock>=3.16.1", "matplotlib>=3.3", "pyyaml>=5.3.1", "requests>=2.23",
        "psutil>=5.8", "polars>=0.20", "ultralytics-thop>=2.1.6", "pillow>=9.4", "scipy>=1.10",
    ], progress)
    # The shared runtime already owns opencv-python-headless + torch.  Prevent
    # Ultralytics dependency resolution from adding opencv-python/Qt into it.
    deep_pip_install(py, ["ultralytics>=8.3"], progress, extra=["--no-deps"])


def _install_ysg_obb(py: Path, progress: ProgressFn | None) -> None:
    _emit(progress, "在独立 Torch venv 中安装 YSG YOLO OBB / Ultralytics；不会修改 GUI Python 3.14。")
    _install_mangalens(py, progress)


def _install_rtdetr(py: Path, progress: ProgressFn | None) -> None:
    _emit(progress, "在独立 Torch venv 中安装 RT-DETR-v2 运行依赖。")
    deep_pip_install(py, ["transformers>=4.48,<6", "safetensors>=0.4", "pillow>=9.4"], progress)


def _install_sam2(py: Path, progress: ProgressFn | None) -> None:
    _emit(progress, "在独立 Torch venv 中安装 SAM 2.1 运行依赖；macOS 禁用 CUDA 扩展。")
    deep_pip_install(py, [*shared_torch_specs(), "hydra-core>=1.3.2", "iopath>=0.1.10", "tqdm>=4.66.1", "pillow>=9.4"], progress)
    urls = [
        "https://github.com/facebookresearch/sam2/archive/refs/heads/main.zip",
        "https://codeload.github.com/facebookresearch/sam2/zip/refs/heads/main",
    ]
    failures: list[str] = []
    old_flag = os.environ.get("SAM2_BUILD_CUDA")
    os.environ["SAM2_BUILD_CUDA"] = "0"
    try:
        for url in urls:
            code, tail = deep_run(
                [str(py), "-m", "pip", "install", "--disable-pip-version-check", "--upgrade", "--no-deps", url],
                progress, timeout=3600,
            )
            if code == 0:
                return
            failures.append(tail[-2500:])
    finally:
        if old_flag is None:
            os.environ.pop("SAM2_BUILD_CUDA", None)
        else:
            os.environ["SAM2_BUILD_CUDA"] = old_flag
    raise RuntimeError("SAM 2.1 官方源码包安装失败。\n" + "\n".join(failures[-2:]))


def _install_koharu_layout(py: Path, progress: ProgressFn | None) -> None:
    _emit(progress, "安装 Koharu Layout RF-DETR Seg 2XL 运行依赖（固定兼容 RF-DETR 1.7.x）。")
    deep_pip_install(py, ["rfdetr>=1.7,<1.8", "safetensors>=0.4", "pillow>=9.4"], progress)


def _install_manga_ocr(py: Path, progress: ProgressFn | None) -> None:
    _emit(progress, "安装 Manga OCR 独立 Transformers 运行依赖。")
    deep_pip_install(py, ["transformers>=4.48,<5", "safetensors>=0.4", "pillow>=9.4", "fugashi>=1.3", "unidic-lite>=1.0"], progress)


def _install_baberu_ocr(py: Path, progress: ProgressFn | None) -> None:
    _emit(progress, "安装 Baberu OCR ONNX 运行依赖；Apple Silicon 使用当前 CoreML 可用的 ONNX Runtime。")
    machine = platform.machine().lower()
    ort_spec = "onnxruntime>=1.30,<1.31" if sys.platform == "darwin" and machine in {"arm64", "aarch64"} else "onnxruntime>=1.18"
    deep_pip_install(py, [ort_spec, "pillow>=9.4"], progress)


def _install_hayai_ocr(py: Path, progress: ProgressFn | None) -> None:
    _emit(progress, "安装 Hayai OCR 2.3（默认 v2.5-nova）；共享 Torch/MPS 运行环境，不在 GUI 进程加载模型。")
    deep_pip_install(py, ["hayai-ocr==2.3.0", "pillow>=9.4"], progress)


def _install_ocr48px(py: Path, progress: ProgressFn | None) -> None:
    _emit(progress, "安装 48px AR OCR 独立运行依赖；复用共享 Torch/MPS 环境。")
    deep_pip_install(py, ["einops>=0.8,<1", "pillow>=9.4"], progress)


def ensure_runtime(key: str, progress: ProgressFn | None = None) -> VisionRuntimeStatus:
    key = str(key)
    # Dependency installation can change importability inside this process.
    # Never let a stale positive/negative probe survive an explicit repair.
    runtime_status.cache_clear()
    if key not in {"mangalens", "ysg_obb", "rtdetr_v2", "sam2", "koharu_layout", "manga_ocr", "baberu_ocr", "ocr48px", "hayai_ocr"}:
        raise ValueError(key)
    # Reuse the isolated Torch venv. Vision readiness is intentionally independent
    # from optional LightGlue/Kornia registration extras.
    try:
        py = _vision_runtime_python()
    except Exception:
        ensure_deep_runtime(progress)
        py = _vision_runtime_python()
    status = runtime_status(key)
    if status.ready:
        _emit(progress, status.detail)
        return status
    if key == "mangalens":
        _install_mangalens(py, progress)
    elif key == "ysg_obb":
        _install_ysg_obb(py, progress)
    elif key == "rtdetr_v2":
        _install_rtdetr(py, progress)
    elif key == "sam2":
        _install_sam2(py, progress)
    elif key == "koharu_layout":
        _install_koharu_layout(py, progress)
    elif key == "manga_ocr":
        _install_manga_ocr(py, progress)
    elif key == "baberu_ocr":
        _install_baberu_ocr(py, progress)
    elif key == "hayai_ocr":
        _install_hayai_ocr(py, progress)
    else:
        _install_ocr48px(py, progress)
    ok, detail = _feature_marker(py, key)
    if not ok:
        raise RuntimeError(f"{key} 独立运行环境安装后仍无法导入。\n{detail}")
    runtime_status.cache_clear()
    status = runtime_status(key)
    _emit(progress, status.detail)
    return status


class _PersistentWorker:
    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._proc: subprocess.Popen[str] | None = None
        self._responses: queue.Queue[dict[str, Any]] = queue.Queue()
        self._stderr_tail: list[str] = []
        self._counter = 0

    def _start(self) -> None:
        if self._proc is not None and self._proc.poll() is None:
            return
        py = _vision_runtime_python()
        if not py.is_file():
            raise RuntimeError(f"视觉模型 Python 运行时不存在：{py}")
        script = worker_script()
        if not script.is_file():
            raise RuntimeError(
                f"视觉模型 Worker 脚本未随 Folirina 一起安装：{script}。"
                "请安装包含运行时 Worker 文件的新版程序。"
            )
        self._responses = queue.Queue(); self._stderr_tail = []
        self._proc = subprocess.Popen(
            [str(py), str(script)],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
            text=True, encoding="utf-8", errors="replace", bufsize=1,
            env=deep_install_env(),
        )
        assert self._proc.stdout is not None and self._proc.stderr is not None
        threading.Thread(target=self._read_stdout, args=(self._proc,), daemon=True).start()
        threading.Thread(target=self._read_stderr, args=(self._proc,), daemon=True).start()

    def _read_stdout(self, proc: subprocess.Popen[str]) -> None:
        assert proc.stdout is not None
        for line in proc.stdout:
            try:
                row = json.loads(line)
            except Exception:
                continue
            if isinstance(row, dict):
                self._responses.put(row)

    def _read_stderr(self, proc: subprocess.Popen[str]) -> None:
        assert proc.stderr is not None
        for line in proc.stderr:
            txt = line.rstrip()
            if txt:
                self._stderr_tail.append(txt)
                if len(self._stderr_tail) > 100:
                    del self._stderr_tail[:50]

    def request(self, payload: dict[str, Any], timeout: float = 600.0) -> dict[str, Any]:
        with self._lock:
            self._start()
            assert self._proc is not None and self._proc.stdin is not None
            self._counter += 1; rid = self._counter
            row = dict(payload); row["request_id"] = rid
            try:
                self._proc.stdin.write(json.dumps(row, ensure_ascii=False) + "\n"); self._proc.stdin.flush()
            except Exception:
                self.stop(); self._start()
                assert self._proc is not None and self._proc.stdin is not None
                self._proc.stdin.write(json.dumps(row, ensure_ascii=False) + "\n"); self._proc.stdin.flush()
            deadline = time.monotonic() + max(0.1, float(timeout))
            while True:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    detail = "\n".join(self._stderr_tail[-30:])
                    self.stop()
                    raise RuntimeError("视觉模型 Worker 超时。\n" + detail[-5000:])
                try:
                    result = self._responses.get(timeout=min(remaining, 0.25))
                except queue.Empty as exc:
                    proc = self._proc
                    if proc is not None and proc.poll() is not None:
                        detail = "\n".join(self._stderr_tail[-30:])
                        exit_code = proc.returncode
                        self.stop()
                        raise RuntimeError(
                            f"视觉模型 Worker 启动后立即退出（exit={exit_code}）。\n{detail[-5000:]}"
                        ) from exc
                    if time.monotonic() < deadline:
                        continue
                    detail = "\n".join(self._stderr_tail[-30:])
                    self.stop()
                    raise RuntimeError("视觉模型 Worker 超时。\n" + detail[-5000:]) from exc
                if int(result.get("request_id", -1)) != rid:
                    # A late response from a recycled request must not reset the
                    # timeout budget for the current request.
                    continue
                if not result.get("ok"):
                    raise RuntimeError(str(result.get("error") or "视觉模型 Worker 执行失败"))
                return result

    def trim_cache(self, *, unload_models: bool = False) -> dict[str, Any]:
        """Trim only an already-running worker; never start one just to clean it."""
        with self._lock:
            if self._proc is None or self._proc.poll() is not None:
                return {"trimmed": False, "reason": "worker_not_running"}
        return self.request({"op": "trim_cache", "unload_models": bool(unload_models)}, timeout=60.0)

    def stop(self) -> None:
        with self._lock:
            proc, self._proc = self._proc, None
            if proc is None:
                return
            try:
                if proc.stdin:
                    proc.stdin.write(json.dumps({"op":"shutdown","request_id":-1}) + "\n"); proc.stdin.flush()
            except Exception:
                pass
            try:
                proc.terminate(); proc.wait(timeout=3)
            except Exception:
                try:
                    proc.kill()
                    proc.wait(timeout=5)
                except Exception: pass


_WORKER = _PersistentWorker()
_KOHARU_CPU_REQUESTS = 0
# CPU RF-DETR can retain a large postprocess/model working set between calls.
# One Direct page normally performs exactly two Koharu requests (SOURCE + TARGET).
# Recycle after that pair by default: restarting after *every* request reloads the
# large RF-DETR model twice per page and was observed to wedge the second page in
# small cloud CPU containers (Vol.04 0081 -> 0082). Users may override this;
# GPU/MPS workers remain persistent.
_KOHARU_CPU_RESTART_EVERY = max(1, int(os.environ.get("MHD_KOHARU_CPU_RESTART_EVERY", "2") or 2))
atexit.register(_WORKER.stop)


def trim_runtime_cache(*, unload_models: bool = False) -> dict[str, Any]:
    """Trim the isolated vision worker; model unload is opt-in for pressure."""
    return _WORKER.trim_cache(unload_models=unload_models)


def recycle_runtime_worker() -> dict[str, Any]:
    """Hard-recycle the isolated vision process at a page boundary.

    A process exit is the only reliable way to return native Torch/RF-DETR CPU
    allocator state to the OS in very small cloud containers.  This is exposed
    separately from ``trim_runtime_cache`` so normal GPU/MPS/higher-memory runs
    can keep a hot worker.
    """
    global _KOHARU_CPU_REQUESTS
    _WORKER.stop()
    _KOHARU_CPU_REQUESTS = 0
    return {"recycled": True}


def _run_image_request(
    op: str, image: np.ndarray, payload: dict[str, Any], *,
    timeout: float = 600.0, retry_timeout_once: bool = False,
) -> dict[str, Any]:
    root = deep_runtime_root(); root.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="mhd-vision-", dir=str(root)) as td:
        p = Path(td) / "image.npy"
        np.save(p, np.asarray(image), allow_pickle=False)
        request = {"op": op, "image": str(p), **payload}
        try:
            return _WORKER.request(request, timeout=float(timeout))
        except RuntimeError as exc:
            # A wedged CPU RF-DETR process must not consume the whole GUI batch.
            # _PersistentWorker.request() already kills the timed-out worker; the
            # explicit stop below is idempotent and also covers alternate worker
            # implementations. Retry only once with the same immutable .npy input.
            if not retry_timeout_once or "Worker 超时" not in str(exc):
                raise
            _WORKER.stop()
            return _WORKER.request(request, timeout=float(timeout))

def _run_image_batch_request(op: str, images: list[np.ndarray], payload: dict[str, Any]) -> dict[str, Any]:
    root = deep_runtime_root(); root.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="mhd-vision-batch-", dir=str(root)) as td:
        paths=[]
        for i,image in enumerate(images):
            p=Path(td)/f"image-{i:04d}.npy"; np.save(p,np.asarray(image),allow_pickle=False); paths.append(str(p))
        return _WORKER.request({"op":op,"images":paths,"batch":True,**payload})

def run_mangalens(image: np.ndarray, *, model_path: str, confidence: float, imgsz: int, device: str) -> dict[str, Any]:
    status = runtime_status("mangalens")
    if not status.ready:
        raise RuntimeError("MangaLens 独立运行环境尚未就绪。请在模型中心点击 MangaLens → 安装依赖。\n" + status.detail)
    return _run_image_request("mangalens", image, {
        "model_path": str(model_path), "confidence": float(confidence), "imgsz": int(imgsz), "device": str(device),
    })


def run_rtdetr(image: np.ndarray, *, model_ref: str, local_only: bool, confidence: float, imgsz: int, device: str) -> dict[str, Any]:
    status = runtime_status("rtdetr_v2")
    if not status.ready:
        raise RuntimeError("RT-DETR-v2 独立运行环境尚未就绪。请在模型中心点击 RT-DETR-v2 → 安装依赖。\n" + status.detail)
    return _run_image_request("rtdetr_v2", image, {
        "model_ref": str(model_ref), "local_only": bool(local_only), "confidence": float(confidence), "imgsz": int(imgsz), "device": str(device),
    })


def run_sam2(image: np.ndarray, *, checkpoint: str | None, model_id: str, config_file: str, allow_download: bool, prompts: list[dict[str, Any]], device: str) -> dict[str, Any]:
    status = runtime_status("sam2")
    if not status.ready:
        raise RuntimeError("SAM 2.1 独立运行环境尚未就绪。请在模型中心点击 SAM 2.1 → 安装依赖。\n" + status.detail)
    return _run_image_request("sam2", image, {
        "checkpoint": checkpoint or "", "model_id": str(model_id), "config_file": str(config_file),
        "allow_download": bool(allow_download), "prompts": prompts, "device": str(device),
    })


def run_ysg_obb(
    image: np.ndarray, *, model_path: str | Path, confidence: float = .25,
    iou: float = .50, imgsz: int = 1600, device: str = "auto",
) -> dict[str, Any]:
    return _run_image_request("ysg_obb", image, {
        "model_path": str(model_path), "confidence": float(confidence),
        "iou": float(iou), "imgsz": int(imgsz), "device": str(device),
    })


def _small_linux_memory_limit() -> bool:
    """Use the cgroup limit, not host-wide RAM reported to containers."""
    if platform.system() != "Linux":
        return False
    for name in ("/sys/fs/cgroup/memory.max", "/sys/fs/cgroup/memory/memory.limit_in_bytes"):
        try:
            value = int(Path(name).read_text().strip())
            if 0 < value <= 6 * 1024**3:
                return True
        except (OSError, ValueError):
            continue
    return False


_KOHARU_LEASE_THREAD_LOCK = threading.RLock()


@contextmanager
def _koharu_memory_lease(device: str):
    """Serialize low-memory CPU inference across independent app processes.

    Release the worker before unlocking: serializing only forward() would leave
    each process's model resident. A new request may use the immutable input
    again, but no concurrent Koharu model is admitted in this runtime root.
    """
    limited = _small_linux_memory_limit() and str(device).lower() in {"cpu", "auto"}
    if not limited:
        yield False
        return
    import fcntl
    root = deep_runtime_root(); root.mkdir(parents=True, exist_ok=True)
    with _KOHARU_LEASE_THREAD_LOCK, (root / "koharu_cpu_memory.lock").open("a+") as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
        try:
            yield True
        finally:
            try:
                recycle_runtime_worker()
            finally:
                fcntl.flock(lock.fileno(), fcntl.LOCK_UN)


def run_koharu_layout(
    image: np.ndarray, *, model_dir: str, device: str,
    text_threshold: float = .25, sfx_threshold: float | None = None,
    bubble_threshold: float = .50, panel_threshold: float | None = None,
    shape: int = 1152, postprocess_max_side: int = 1152,
    postprocess_downscale_trigger_side: int = 2048,
    optimize_weights_fp16: bool = False, variant: str | None = None,
    mr_groups: bool = False,
) -> dict[str, Any]:
    if variant is None:
        try:
            cfg = json.loads((Path(model_dir) / "inference_config.json").read_text())
            variant = "highres" if int(cfg.get("resolution",1152)) == 1920 else "1152"
        except (OSError, ValueError, TypeError):
            variant = "1152"
    if variant not in {"1152", "highres"}:
        raise ValueError(f"Unknown Koharu variant: {variant}")
    if variant == "highres":
        # HighRes checkpoints have a fixed 1920x1920 network contract.  Ignore
        # the 1152/cloud compatibility shape passed by older callers.
        shape = 1920
    sfx_threshold = (.30 if variant == "highres" else .20) if sfx_threshold is None else sfx_threshold
    panel_threshold = (.40 if variant == "highres" else .50) if panel_threshold is None else panel_threshold
    with _koharu_memory_lease(device) as leased:
        status = runtime_status("koharu_layout")
        if not status.ready:
            raise RuntimeError("Koharu Layout 独立运行环境尚未就绪。请在模型中心安装依赖。\n" + status.detail)
        global _KOHARU_CPU_REQUESTS
        koharu_timeout = max(30.0, float(os.environ.get("MHD_KOHARU_REQUEST_TIMEOUT", "180") or 180))
        result = _run_image_request("koharu_layout", image, {
            "model_dir": str(model_dir), "device": str(device), "shape": int(shape), "variant": variant,
            "postprocess_max_side": int(postprocess_max_side),
            "postprocess_downscale_trigger_side": int(postprocess_downscale_trigger_side),
            "text_threshold": float(text_threshold), "sfx_threshold": float(sfx_threshold),
            "bubble_threshold": float(bubble_threshold), "panel_threshold": float(panel_threshold),
            "optimize_weights_fp16": bool(optimize_weights_fp16),
            "mr_groups": bool(mr_groups),
        }, timeout=koharu_timeout, retry_timeout_once=True)
        if leased:
            result["memory_lease"] = "serialized_cpu_recycle"
        elif str(result.get("device", "")).strip().lower() == "cpu":
            _KOHARU_CPU_REQUESTS += 1
            if _KOHARU_CPU_REQUESTS >= int(_KOHARU_CPU_RESTART_EVERY):
                _WORKER.stop()
                _KOHARU_CPU_REQUESTS = 0
        else:
            _KOHARU_CPU_REQUESTS = 0
        return result


def run_koharu_mr_groups(image: np.ndarray, *, model_dir: str, device: str = "auto") -> dict[str, Any]:
    """Return MR class masks from the already-installed local Koharu checkpoint."""
    return run_koharu_layout(
        image, model_dir=model_dir, device=device, mr_groups=True,
        text_threshold=.35, sfx_threshold=.40, bubble_threshold=.40, panel_threshold=.50,
        optimize_weights_fp16=False,
    )


def run_manga_ocr(image: np.ndarray, *, model_dir: str, device: str, max_new_tokens: int = 128) -> dict[str, Any]:
    status = runtime_status("manga_ocr")
    if not status.ready:
        raise RuntimeError("Manga OCR 独立运行环境尚未就绪。请在模型中心安装依赖。\n" + status.detail)
    return _run_image_request("manga_ocr", image, {
        "model_dir": str(model_dir), "device": str(device), "max_new_tokens": int(max_new_tokens),
    })


def run_manga_ocr_batch(images: list[np.ndarray], *, model_dir: str, device: str, max_new_tokens: int = 128) -> dict[str, Any]:
    status = runtime_status("manga_ocr")
    if not status.ready:
        raise RuntimeError("Manga OCR 独立运行环境尚未就绪。请在模型中心安装依赖。\n" + status.detail)
    return _run_image_batch_request("manga_ocr", images, {
        "model_dir": str(model_dir), "device": str(device), "max_new_tokens": int(max_new_tokens),
    })


def run_baberu_ocr_batch(images: list[np.ndarray], *, model_dir: str, max_new_tokens: int = 128, backend: str = "auto", coreml_cache_dir: str | None = None, coreml_profile: bool = False) -> dict[str, Any]:
    status = runtime_status("baberu_ocr")
    if not status.ready:
        raise RuntimeError("Baberu OCR ONNX 运行环境尚未就绪。请在模型中心安装依赖。\n" + status.detail)
    return _run_image_batch_request("baberu_ocr", images, {
        "model_dir": str(model_dir), "max_new_tokens": int(max_new_tokens),
        "backend": str(backend), "coreml_cache_dir": coreml_cache_dir, "coreml_profile": bool(coreml_profile),
    })


def run_baberu_ocr(image: np.ndarray, *, model_dir: str, max_new_tokens: int = 128, backend: str = "auto", coreml_cache_dir: str | None = None, coreml_profile: bool = False) -> dict[str, Any]:
    status = runtime_status("baberu_ocr")
    if not status.ready:
        raise RuntimeError("Baberu OCR ONNX 运行环境尚未就绪。请在模型中心安装依赖。\n" + status.detail)
    return _run_image_request("baberu_ocr", image, {
        "model_dir": str(model_dir), "max_new_tokens": int(max_new_tokens),
        "backend": str(backend), "coreml_cache_dir": coreml_cache_dir,
        "coreml_profile": bool(coreml_profile),
    })


def run_ocr48px(
    image: np.ndarray, *, model_dir: str, device: str = "auto",
    beams_k: int = 5, max_seq_length: int = 255,
) -> dict[str, Any]:
    status = runtime_status("ocr48px")
    if not status.ready:
        raise RuntimeError("48px AR OCR 独立运行环境尚未就绪。请在模型中心安装依赖。\n" + status.detail)
    return _run_image_request("ocr48px", image, {
        "model_dir": str(model_dir), "device": str(device),
        "beams_k": int(beams_k), "max_seq_length": int(max_seq_length),
    })

def run_ocr48px_batch(
    images: list[np.ndarray], *, model_dir: str, device: str = "auto",
    beams_k: int = 5, max_seq_length: int = 255,
) -> dict[str, Any]:
    status = runtime_status("ocr48px")
    if not status.ready:
        raise RuntimeError("48px AR OCR 独立运行环境尚未就绪。请在模型中心安装依赖。\n" + status.detail)
    return _run_image_batch_request("ocr48px", images, {
        "model_dir": str(model_dir), "device": str(device),
        "beams_k": int(beams_k), "max_seq_length": int(max_seq_length),
    })




def _hayai_request_payload(*, model_cache_dir: str | None, quantize: str, use_v2: bool, backend: str, max_num_patches: int, allow_download: bool) -> dict[str, Any]:
    from .hayai_support import normalize_hayai_patch_budget
    resolved_backend = str(backend or "auto")
    patches = normalize_hayai_patch_budget(max_num_patches, backend=resolved_backend)
    if not allow_download:
        if not model_cache_dir:
            raise RuntimeError("Hayai OCR 尚未在模型中心预热：缺少 Folirina 模型缓存目录。")
        from .hayai_support import hayai_ready_marker_matches
        ready, detail = hayai_ready_marker_matches(
            model_cache_dir, quantize=quantize, use_v2=use_v2, backend=resolved_backend, max_num_patches=patches,
        )
        if not ready:
            raise RuntimeError("Hayai OCR 模型缓存未就绪或设置已变化；请在模型中心重新安装/预热。\n" + detail)
    return {
        "model_cache_dir": model_cache_dir, "quantize": str(quantize),
        "use_v2": bool(use_v2), "backend": resolved_backend,
        "max_num_patches": int(patches), "allow_download": bool(allow_download),
    }


def run_hayai_ocr(
    image: np.ndarray, *, model_cache_dir: str | None = None,
    quantize: str = "none", use_v2: bool = False, backend: str = "auto",
    max_num_patches: int = 384, allow_download: bool = False,
) -> dict[str, Any]:
    from .novel_ocr_runtime import recognize_hayai_batch, use_shared_hayai
    if use_shared_hayai(backend):
        return recognize_hayai_batch([image], max_num_patches)["results"][0]
    status = runtime_status("hayai_ocr")
    if not status.ready:
        raise RuntimeError("Hayai OCR 独立运行环境尚未就绪。请在模型中心安装依赖。\n" + status.detail)
    return _run_image_request("hayai_ocr", image, _hayai_request_payload(
        model_cache_dir=model_cache_dir, quantize=quantize, use_v2=use_v2, backend=backend,
        max_num_patches=max_num_patches, allow_download=allow_download,
    ))


def run_hayai_ocr_batch(
    images: list[np.ndarray], *, model_cache_dir: str | None = None,
    quantize: str = "none", use_v2: bool = False, backend: str = "auto",
    max_num_patches: int = 384, allow_download: bool = False,
) -> dict[str, Any]:
    from .novel_ocr_runtime import recognize_hayai_batch, use_shared_hayai
    if use_shared_hayai(backend):
        return recognize_hayai_batch(images, max_num_patches)
    status = runtime_status("hayai_ocr")
    if not status.ready:
        raise RuntimeError("Hayai OCR 独立运行环境尚未就绪。请在模型中心安装依赖。\n" + status.detail)
    return _run_image_batch_request("hayai_ocr", images, _hayai_request_payload(
        model_cache_dir=model_cache_dir, quantize=quantize, use_v2=use_v2, backend=backend,
        max_num_patches=max_num_patches, allow_download=allow_download,
    ))
