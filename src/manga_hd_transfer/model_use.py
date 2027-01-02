from __future__ import annotations

"""Install one optional model at the moment that model is actually used.

Startup, the Windows installer and an unrelated detector must not pull in
LightGlue, Koharu, LaMa or any other weight.  Status probes stay side-effect
free; only an inference or an explicit model-center action may install.
"""

from pathlib import Path
import threading
from typing import Callable

from .config import PipelineConfig
from .model_downloads import (
    discovered_model_path,
    download_builtin_model,
    koharu_download_variant,
    koharu_variant_for_model_dir,
)

ProgressFn = Callable[[str], None]
_LOCK = threading.RLock()


def _emit(progress: ProgressFn | None, message: str) -> None:
    if progress is not None:
        progress(str(message))


def ensure_runtime_for_use(key: str, progress: ProgressFn | None = None) -> None:
    """Install the isolated runtime for one model key, and no other model."""
    key = str(key)
    if key in {"lightglue", "loftr"}:
        from .deep_registration_runtime import ensure_runtime, runtime_status
        if not runtime_status().ready:
            ensure_runtime(progress)
        return
    if key in {"mangalens", "ysg_obb", "rtdetr_v2", "sam2", "koharu_layout"}:
        from .vision_runtime import ensure_runtime, runtime_status
        if not runtime_status(key).ready:
            ensure_runtime(key, progress)
        return
    if key == "lama_manga":
        from .deep_registration_runtime import ensure_shared_runtime
        ensure_shared_runtime(progress)
        return
    raise KeyError(key)


def _koharu_variant(configured: str | Path | None, config: PipelineConfig | None) -> str:
    variant = koharu_variant_for_model_dir(configured)
    if variant:
        return variant
    return koharu_download_variant(config)


def resolve_model_for_use(
    key: str,
    configured: str | Path | None = None,
    *,
    config: PipelineConfig | None = None,
    variant: str | None = None,
    progress: ProgressFn | None = None,
) -> Path:
    """Return a local model path, downloading only this model when it is missing."""
    key = str(key)
    found = discovered_model_path(key, configured)
    if found is not None:
        return found
    with _LOCK:
        found = discovered_model_path(key, configured)
        if found is not None:
            return found
        cfg = config or PipelineConfig()
        chosen = variant
        if key == "koharu_layout" and not chosen:
            chosen = _koharu_variant(configured, cfg)
        _emit(progress, f"正在安装当前用到的模型：{key}")
        result = download_builtin_model(key, cfg, _download_progress(progress), variant=chosen)
        updates = getattr(result, "config_updates", {}) or {}
        if config is not None and updates:
            from .model_downloads import apply_config_updates
            apply_config_updates(config, updates)
        found = discovered_model_path(key, configured)
        if found is None:
            found = discovered_model_path(key, None)
        if found is None and getattr(result, "path", None):
            candidate = Path(str(result.path))
            if candidate.exists():
                found = candidate
        if found is None:
            raise RuntimeError(f"{key} 下载结束，但本地仍找不到可用模型。")
        return found


def _download_progress(progress: ProgressFn | None):
    if progress is None:
        return None

    def report(done: int, total: int | None, message: str) -> None:
        if total and total > 0:
            progress(f"{message} · {int(round(done * 100.0 / total))}%")
        else:
            progress(str(message))

    return report


def ensure_registration_model_for_use(kind: str, progress: ProgressFn | None = None) -> None:
    """Install LightGlue or LoFTR runtime and weights when that matcher runs."""
    kind = str(kind)
    if kind not in {"lightglue", "loftr"}:
        raise ValueError(kind)
    ensure_runtime_for_use(kind, progress)
    from .model_downloads import model_local_paths
    if not model_local_paths()[kind].is_file():
        resolve_model_for_use(kind, progress=progress)


def ensure_lama_for_use(model_path: str | Path | None = None, progress: ProgressFn | None = None) -> Path:
    """Install LaMa Manga only when an inpaint call actually needs it."""
    from .lama_manga_runtime import status
    current = status(model_path)
    if current.ready:
        return current.model_path
    if not current.model_path.is_file():
        resolve_model_for_use("lama_manga", model_path, progress=progress)
    ensure_runtime_for_use("lama_manga", progress)
    current = status(model_path)
    if not current.ready:
        raise RuntimeError("LaMa Manga 安装后仍未就绪：" + current.detail)
    return current.model_path
