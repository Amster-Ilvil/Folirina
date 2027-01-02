from __future__ import annotations

"""Explicit, user-triggered download support for built-in optional models.

Nothing in this module downloads at import/probe time.  The GUI must call
``download_builtin_model`` from a worker only after the user presses Download.
Weights are written atomically through ``.part`` files and known upstream hashes
are verified where the publisher exposes them.
"""

from dataclasses import dataclass, field
import hashlib
import importlib.util
import json
import logging
import os
from pathlib import Path
import platform
from typing import Any, Callable
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen, build_opener, ProxyHandler, HTTPSHandler
import ssl
import socket
import shutil
import subprocess

from .config import PipelineConfig
from .storage_paths import model_home, model_home_candidates

logger = logging.getLogger(__name__)

ProgressFn = Callable[[int, int | None, str], None]


@dataclass(frozen=True, slots=True)
class ModelDownloadResult:
    key: str
    label: str
    path: str | None
    message: str
    config_updates: dict[str, Any] = field(default_factory=dict)


MODEL_LABELS = {
    "lightglue": "LightGlue · SIFT",
    "loftr": "LoFTR · outdoor",
    "mangalens": "MangaLens · YOLO11n Bubble",
    "ysg_obb": "YSG YOLO · OBB/HBB Compatible (Bundled OBB)",
    "rtdetr_v2": "Comic Translate RT-DETR-v2",
    "sam2": "SAM 2.1 · Hiera Tiny",
    "koharu_layout": "Koharu Layout RF-DETR Seg 2XL",
    "lama_manga": "LaMa Manga",
    "aot_inpainting": "AOT Inpainting",
    "flux2_klein": "FLUX.2 Klein",
    "rorem_mixed": "RORem Mixed",
}

_MODEL_PROXY_OVERRIDE: str = ""


def _open_url(req: Request, *, timeout: float):
    proxy = str(_MODEL_PROXY_OVERRIDE or "").strip()
    ca_bundle = str(os.environ.get("MHD_CA_BUNDLE", "") or "").strip()
    context = None
    if ca_bundle and Path(ca_bundle).expanduser().is_file():
        # Keep verification enabled, but allow a user/admin supplied CA (for
        # example a campus/company HTTPS proxy certificate).
        context = ssl.create_default_context(cafile=str(Path(ca_bundle).expanduser()))
    handlers = []
    if proxy:
        handlers.append(ProxyHandler({"http": proxy, "https": proxy}))
    if context is not None:
        handlers.append(HTTPSHandler(context=context))
    if handlers:
        return build_opener(*handlers).open(req, timeout=timeout)
    # Default urllib opener respects the user's existing system/environment proxy.
    return urlopen(req, timeout=timeout)


def torch_checkpoint_dir() -> Path:
    root = Path(os.environ.get("TORCH_HOME", "~/.cache/torch")).expanduser()
    return root / "hub" / "checkpoints"


def model_local_paths() -> dict[str, Path]:
    root = model_home()
    return {
        "lightglue": torch_checkpoint_dir() / "sift_lightglue_v0-1_arxiv.pth",
        "loftr": torch_checkpoint_dir() / "loftr_outdoor.ckpt",
        "mangalens": root / "mangalens" / "best.pt",
        # Built-in default is the explicit OBB checkpoint. Legacy HBB checkpoints
        # remain accepted by the worker and are auto-normalized at inference.
        "ysg_obb": root / "ysg_obb" / "ysgyolo_yolo26OBB_2.0.pt",
        "rtdetr_v2": root / "rtdetr_v2" / "comic-text-and-bubble-detector",
        "sam2": root / "sam2" / "sam2.1_hiera_tiny.pt",
        "koharu_layout": root / "koharu_layout" / "koharu-layout-rfdetr-seg-2xl-1152",
        "koharu_layout_highres": root / "koharu_layout" / "koharu-layout-highres",
        "lama_manga": root / "inpainting" / "lama-manga.safetensors",
        "aot_inpainting": root / "inpainting" / "aot-inpainting",
        "flux2_klein": root / "inpainting" / "FLUX.2-klein-base-4B",
        "rorem_mixed": root / "inpainting" / "RORem-mixed-GGUF",
    }


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _configured_hf_endpoints() -> list[str]:
    """Ordered HF endpoints for explicit downloads.

    ``MHD_HF_SOURCE`` may be ``official``, ``mirror`` or ``auto``.  ``HF_ENDPOINT``
    is respected as a custom endpoint.  Auto tries the official endpoint first,
    then the commonly used mainland mirror, so a DNS failure does not end the
    download immediately.
    """
    custom = os.environ.get("HF_ENDPOINT", "").strip().rstrip("/")
    mode = os.environ.get("MHD_HF_SOURCE", "auto").strip().lower()
    official = "https://huggingface.co"
    mirror = "https://hf-mirror.com"
    if custom and custom not in {official, mirror}:
        return [custom, official, mirror]
    if mode == "mirror":
        return [mirror, official]
    if mode == "official":
        return [official]
    return [official, mirror]


def _hf_urls(repo: str, filename: str, revision: str = "main") -> list[str]:
    rev = str(revision or "main")
    return [f"{base}/{repo}/resolve/{rev}/{filename}?download=true" for base in _configured_hf_endpoints()]


def _hf_revision_fallback_urls(repo: str, filename: str, revision: str = "main") -> list[str]:
    """Try the verified/pinned revision first, then current main.

    Koharu's model repository can receive packaging fixes while Folirina keeps a
    tested revision pinned.  A stale/temporarily unavailable revision should not
    make the GUI downloader unusable.  SHA-256 is still enforced whenever the
    model spec provides one, so a main fallback cannot silently replace verified
    weights with different bytes.
    """
    rev = str(revision or "main")
    urls = _hf_urls(repo, filename, rev)
    if rev != "main":
        urls.extend(_hf_urls(repo, filename, "main"))
    return list(dict.fromkeys(urls))


def _download_file(
    url: str | list[str],
    destination: Path,
    *,
    sha256: str | None = None,
    progress: ProgressFn | None = None,
    label: str = "model",
    timeout: float = 60.0,
) -> Path:
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        if sha256 is None or _sha256(destination).lower() == sha256.lower():
            if progress:
                progress(destination.stat().st_size, destination.stat().st_size, f"{label} 已存在")
            return destination
        bad = destination.with_suffix(destination.suffix + ".invalid")
        try:
            if bad.exists():
                bad.unlink()
            destination.replace(bad)
        except OSError:
            destination.unlink(missing_ok=True)

    urls = [url] if isinstance(url, str) else list(url)
    if not urls:
        raise RuntimeError(f"{label} 没有可用下载源")
    errors: list[str] = []
    for source_index, current_url in enumerate(urls):
        part = destination.with_suffix(destination.suffix + ".part")
        existing = part.stat().st_size if part.exists() else 0
        headers = {"User-Agent": "Manga-HD-Translation-Transfer/model-downloader"}
        if existing > 0:
            headers["Range"] = f"bytes={existing}-"
        req = Request(current_url, headers=headers)
        try:
            if progress:
                progress(existing, None, f"{label} · 源 {source_index + 1}/{len(urls)}")
            try:
                resp = _open_url(req, timeout=timeout)
            except HTTPError as exc:
                if existing > 0 and exc.code in {400, 403, 416}:
                    part.unlink(missing_ok=True)
                    existing = 0
                    req = Request(current_url, headers={"User-Agent": headers["User-Agent"]})
                    resp = _open_url(req, timeout=timeout)
                else:
                    raise

            status = getattr(resp, "status", None) or getattr(resp, "code", 200)
            if existing > 0 and int(status) != 206:
                existing = 0
                mode = "wb"
            else:
                mode = "ab" if existing > 0 else "wb"
            length_raw = resp.headers.get("Content-Length")
            try:
                remaining = int(length_raw) if length_raw else None
            except (TypeError, ValueError):
                remaining = None
            total = (existing + remaining) if remaining is not None else None
            done = existing
            with part.open(mode) as f:
                while True:
                    chunk = resp.read(1024 * 512)
                    if not chunk:
                        break
                    f.write(chunk)
                    done += len(chunk)
                    if progress:
                        progress(done, total, label)
                f.flush()
                os.fsync(f.fileno())
            resp.close()
            if total is not None and part.stat().st_size != total:
                raise RuntimeError(f"{label} 下载不完整：{part.stat().st_size} / {total} bytes")
            if sha256:
                got = _sha256(part)
                if got.lower() != sha256.lower():
                    raise RuntimeError(f"{label} SHA-256 校验失败：{got}")
            os.replace(part, destination)
            logger.info(
                "model download ready label=%s source=%s destination=%s bytes=%s sha256_verified=%s",
                label, current_url, destination, destination.stat().st_size, bool(sha256),
            )
            return destination
        except Exception as exc:  # try the next source
            errors.append(f"{current_url}: {exc}")
            if "SHA-256 校验失败" in str(exc):
                part.unlink(missing_ok=True)
                existing = 0
            logger.exception(
                "model download source failed label=%s source=%s destination=%s partial_bytes=%s",
                label, current_url, destination, existing,
            )
            if progress:
                progress(existing, None, f"{label} 当前下载源失败，尝试备用源…")
            continue

    detail = "\n".join(errors[-6:])
    logger.error(
        "model download exhausted all sources label=%s destination=%s failures=%s",
        label, destination, detail,
    )
    raise RuntimeError(
        f"{label} 所有下载源均失败。若提示 DNS / nodename 错误，请在模型中心填写本机代理，或使用‘离线导入’。\n{detail}"
    )


def _hf(repo: str, filename: str) -> str:
    # Kept for compatibility with callers/tests; explicit downloads use
    # ``_hf_urls`` so official + mirror fallback is available.
    return f"https://huggingface.co/{repo}/resolve/main/{filename}?download=true"


def diagnose_download_network(timeout: float = 4.0) -> dict[str, dict[str, Any]]:
    """Small DNS/TCP diagnostic for the GUI; never downloads a model."""
    hosts = [
        "pypi.org",
        "pypi.tuna.tsinghua.edu.cn",
        "mirrors.aliyun.com",
        "repo.huaweicloud.com",
        "huggingface.co",
        "modelscope.cn",
        "aistudio.baidu.com",
        "hf-mirror.com",
        "github.com",
    ]
    out: dict[str, dict[str, Any]] = {}
    for host in hosts:
        try:
            rows = socket.getaddrinfo(host, 443, type=socket.SOCK_STREAM)
            addresses = sorted({str(row[4][0]) for row in rows})[:3]
            out[host] = {"dns": True, "addresses": addresses}
        except Exception as exc:
            out[host] = {"dns": False, "error": str(exc)}
    return out


def apply_download_network_settings(*, proxy: str = "", hf_source: str = "auto", ca_bundle: str = "") -> None:
    """Apply process-local model/dependency network settings."""
    global _MODEL_PROXY_OVERRIDE
    proxy = str(proxy or "").strip()
    hf_source = str(hf_source or "auto").strip().lower()
    ca_bundle = str(ca_bundle or "").strip()
    os.environ["MHD_HF_SOURCE"] = hf_source if hf_source in {"auto", "official", "mirror"} else "auto"
    _MODEL_PROXY_OVERRIDE = proxy
    if proxy:
        os.environ["MHD_MODEL_PROXY"] = proxy
    else:
        os.environ.pop("MHD_MODEL_PROXY", None)
    if ca_bundle:
        path = Path(ca_bundle).expanduser()
        if not path.is_file():
            raise ValueError(f"CA 证书文件不存在：{path}")
        os.environ["MHD_CA_BUNDLE"] = str(path.resolve())
    else:
        os.environ.pop("MHD_CA_BUNDLE", None)


def _copytree_replace(source: Path, destination: Path) -> Path:
    if destination.exists():
        shutil.rmtree(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    shutil.copytree(source, destination)
    return destination


KOHARU_HIGHRES_REPO = "mayocream/koharu-layout-highres"
KOHARU_HIGHRES_REVISION = "68077eb09401a46e548190ff2786bd405113ea8b"
KOHARU_HIGHRES_SHA256 = "03de2f77281974f5084cdd8652ace2b55dc15ac0378aed66654e62537cdda255"
KOHARU_CLASS_NAMES = ("text", "onomatopoeia", "bubble", "panel")


def _koharu_config_payload(model_dir: Path) -> dict[str, Any] | None:
    for name in ("inference_config.json", "config.json"):
        path = model_dir / name
        if not path.is_file():
            continue
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError, TypeError):
            continue
        if isinstance(payload, dict):
            return payload
    return None


def koharu_variant_for_model_dir(path: str | Path | None) -> str | None:
    """Read the declared Koharu network resolution without guessing by name."""
    if not path:
        return None
    payload = _koharu_config_payload(Path(path).expanduser())
    if payload is None:
        return None
    try:
        resolution = int(payload.get("resolution", 1152))
    except (TypeError, ValueError):
        return None
    if resolution == 1152:
        return "1152"
    if resolution == 1920:
        return "highres"
    return None


def _koharu_load_model_source(resolution: int) -> str:
    names = ", ".join(repr(name) for name in KOHARU_CLASS_NAMES)
    return (
        '"""SafeTensors-only loader for KoharuLayout RF-DETR Seg 2XL."""\n\n'
        "from __future__ import annotations\n\n"
        "from pathlib import Path\n"
        "import warnings\n\n"
        "from rfdetr import RFDETRSeg2XLarge\n"
        "from rfdetr.config import PretrainWeightsCompatibilityWarning\n"
        "from safetensors.torch import load_file\n\n\n"
        f"CLASS_NAMES = [{names}]\n\n\n"
        "def load_model(weights: str | Path) -> RFDETRSeg2XLarge:\n"
        "    with warnings.catch_warnings():\n"
        "        warnings.simplefilter(\"ignore\", PretrainWeightsCompatibilityWarning)\n"
        "        model = RFDETRSeg2XLarge(\n"
        "            pretrain_weights=None,\n"
        f"            resolution={int(resolution)},\n"
        "            num_select=160,\n"
        "            num_classes=len(CLASS_NAMES),\n"
        "        )\n"
        "    incompatible = model.model.model.load_state_dict(load_file(str(weights), device=\"cpu\"), strict=True)\n"
        "    if incompatible.missing_keys or incompatible.unexpected_keys:\n"
        "        raise RuntimeError(f\"Incompatible weights: {incompatible}\")\n"
        "    model.model.class_names = CLASS_NAMES.copy()\n"
        "    return model\n"
    )


def ensure_koharu_runtime_files(model_dir: str | Path) -> bool:
    """Make an official Koharu snapshot loadable by Folirina.

    The 1152 repository already ships ``inference_config.json`` and
    ``load_model.py``.  HighRes publishes ``config.json`` plus weights only, so
    Folirina writes the missing Folirina-facing files in place when the
    checkpoint and declared resolution are present.
    """
    root = Path(model_dir).expanduser()
    if not root.is_dir() or not (root / "model.safetensors").is_file():
        return False
    payload = _koharu_config_payload(root)
    if payload is None:
        return False
    try:
        resolution = int(payload.get("resolution", 1152))
    except (TypeError, ValueError):
        return False
    if resolution not in {1152, 1920}:
        return False
    inference = root / "inference_config.json"
    if not inference.is_file():
        try:
            inference.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        except OSError:
            return False
    loader = root / "load_model.py"
    if not loader.is_file():
        try:
            loader.write_text(_koharu_load_model_source(resolution), encoding="utf-8")
        except OSError:
            return False
    return all((root / name).is_file() for name in ("inference_config.json", "load_model.py", "model.safetensors"))


def koharu_download_variant(config: PipelineConfig | None = None) -> str:
    """Choose 1152 or HighRes from the active Folirina Koharu settings."""
    if config is None:
        return "1152"
    path = getattr(getattr(config, "bubbles", None), "koharu_layout_model_path", None)
    variant = koharu_variant_for_model_dir(path)
    if variant:
        return variant
    try:
        shape = int(getattr(getattr(config, "bubbles", None), "koharu_layout_shape", 1152) or 1152)
    except (TypeError, ValueError):
        shape = 1152
    return "highres" if shape == 1920 else "1152"


def koharu_model_dir_for_variant(variant: str, configured: str | Path | None = None) -> Path:
    """Return a variant-specific directory, preserving existing separate installs."""
    key = str(variant or "").strip().lower()
    if key not in {"1152", "highres"}:
        raise ValueError(f"Unknown Koharu variant: {variant}")
    root = model_home() / "koharu_layout"
    candidates = (
        [root / "koharu-layout-rfdetr-seg-2xl-1152"]
        if key == "1152"
        else [root / "koharu-layout-highres", root / "koharu-layout-rfdetr-seg-2xl-1920"]
    )
    if configured and koharu_variant_for_model_dir(configured) == key:
        candidate = Path(configured).expanduser().resolve()
        if ensure_koharu_runtime_files(candidate):
            return candidate
    for candidate in candidates:
        if koharu_variant_for_model_dir(candidate) == key and ensure_koharu_runtime_files(candidate):
            return candidate.resolve()
    return candidates[0]


def import_builtin_model(key: str, source: str | Path, config: PipelineConfig | None = None) -> ModelDownloadResult:
    """Import a model obtained on another machine into the app's local cache."""
    key = str(key)
    src = Path(source).expanduser().resolve()
    paths = model_local_paths()
    if key not in MODEL_LABELS:
        raise KeyError(f"unknown built-in model: {key}")
    if key == "rtdetr_v2":
        if not src.is_dir() or not all((src / n).is_file() for n in ("config.json", "preprocessor_config.json", "model.safetensors")):
            raise ValueError("RT-DETR-v2 离线目录必须包含 config.json、preprocessor_config.json、model.safetensors。")
        dst = _copytree_replace(src, paths[key])
        return ModelDownloadResult(key, MODEL_LABELS[key], str(dst), "RT-DETR-v2 已离线导入并自动配置。", {"bubbles.rtdetr_model_path": str(dst), "bubbles.rtdetr_allow_model_downloads": False})
    directory_models = {
        "koharu_layout": ("model.safetensors",),
        "aot_inpainting": ("config.json", "model.safetensors"),
        "rorem_mixed": ("rorem-mixed-unet-q4_K.gguf", "sdxl-version-marker.safetensors"),
    }
    if key in directory_models:
        if not src.is_dir() or not all((src / n).is_file() for n in directory_models[key]):
            required = "、".join(directory_models[key])
            raise ValueError(f"{MODEL_LABELS[key]} 离线目录缺少必要文件：{required}")
        if key == "koharu_layout":
            variant = koharu_variant_for_model_dir(src)
            if variant is None:
                raise ValueError(
                    "Koharu 模型目录需要 model.safetensors，以及 inference_config.json 或官方 HighRes 的 config.json（分辨率 1152 或 1920）。"
                )
            dst = koharu_model_dir_for_variant(variant)
            if src.resolve() != dst.resolve():
                dst = _copytree_replace(src, dst)
            if not ensure_koharu_runtime_files(dst):
                raise ValueError("Koharu 模型已复制，但未能补齐 load_model.py / inference_config.json。")
            resolution = 1920 if variant == "highres" else 1152
            updates = {
                "bubbles.koharu_layout_model_path": str(dst),
                "bubbles.koharu_layout_shape": resolution,
                "bubbles.koharu_layout_postprocess_max_side": resolution,
                "ocr.koharu_layout_model_path": str(dst),
                "ocr.koharu_layout_shape": resolution,
            }
            return ModelDownloadResult(
                key, MODEL_LABELS[key], str(dst),
                f"Koharu {variant} 已导入到独立目录；另一版本权重保持不变。", updates,
            )
        dst = _copytree_replace(src, paths[key])
        updates: dict[str, Any] = {}
        if key == "aot_inpainting":
            updates["inpainting.aot_model_path"] = str(dst)
        return ModelDownloadResult(key, MODEL_LABELS[key], str(dst), f"{MODEL_LABELS[key]} 已离线导入。", updates)

    if key == "flux2_klein":
        if not src.is_dir():
            raise ValueError(f"{MODEL_LABELS[key]} 体积较大，离线导入请选择完整模型目录。")
        dst = _copytree_replace(src, paths[key])
        field = "flux2_klein_model_path" if key == "flux2_klein" else "rorem_mixed_model_path"
        return ModelDownloadResult(
            key, MODEL_LABELS[key], str(dst), f"{MODEL_LABELS[key]} 完整目录已离线导入。",
            {f"inpainting.{field}": str(dst)},
        )

    if not src.is_file():
        raise ValueError(f"{MODEL_LABELS[key]} 离线导入需要选择模型文件。")
    if key == "ysg_obb":
        # Preserve the real variant in the filename. Renaming an HBB checkpoint
        # to an OBB-looking filename was the root cause of the old silent mismatch.
        digest = _sha256(src).lower()
        known_hbb = "889347d65c8636dd188a8ed4f312b29658543faaa69016b5958ddf0559980e22"
        known_obb = "a9c03afb069285fc9e0d3fffc3c9ead440b687570952a945391ba22cd843dc3f"
        if digest == known_hbb:
            dst = paths[key].parent / "ysgyolo_yolo26_2.0.pt"
        elif digest == known_obb:
            dst = paths[key]
        else:
            dst = paths[key].parent / src.name
    else:
        dst = paths[key]
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dst)
    updates: dict[str, Any] = {}
    if key == "mangalens":
        updates["bubbles.mangalens_model_path"] = str(dst)
    elif key == "ysg_obb":
        updates["bubbles.ysg_obb_model_path"] = str(dst)
    elif key == "sam2":
        updates.update({"bubbles.sam2_checkpoint": str(dst), "bubbles.sam2_allow_model_downloads": False})
    elif key == "lama_manga":
        updates["inpainting.lama_model_path"] = str(dst)
        from .lama_manga_runtime import command_template
        command = command_template()
        if command:
            updates["inpainting.lama_manga_command"] = command
    return ModelDownloadResult(key, MODEL_LABELS[key], str(dst), f"{MODEL_LABELS[key]} 已离线导入。", updates)

def download_builtin_model(
    key: str,
    config: PipelineConfig,
    progress: ProgressFn | None = None,
    *,
    variant: str | None = None,
) -> ModelDownloadResult:
    key = str(key)
    if key not in MODEL_LABELS:
        raise KeyError(f"unknown built-in model: {key}")
    label = MODEL_LABELS[key]
    paths = model_local_paths()

    if key == "lightglue":
        path = _download_file(
            "https://github.com/cvg/LightGlue/releases/download/v0.1_arxiv/sift_lightglue.pth",
            paths[key], progress=progress, label=label,
        )
        return ModelDownloadResult(key, label, str(path), "LightGlue SIFT 权重已下载到 Torch 原生缓存；Auto 配准可离线升级。")

    if key == "loftr":
        path = _download_file(
            _hf_urls("kornia/loftr", "loftr_outdoor.ckpt") + ["http://cmp.felk.cvut.cz/~mishkdmy/models/loftr_outdoor.ckpt"],
            paths[key], progress=progress, label=label,
        )
        return ModelDownloadResult(key, label, str(path), "LoFTR outdoor 权重已下载到 Torch 原生缓存；后续可离线使用。")

    if key == "mangalens":
        path = _download_file(
            _hf_urls("huyvux3005/manga109-segmentation-bubble", "best.pt") + [
                "https://www.modelscope.cn/models/hgmzhn/manga-translator-ui/resolve/master/mangalens.pt"
            ],
            paths[key],
            sha256="4028152940f7c910f40192f46ede3b3f6c7129e5c76849c324d3564f8ac50198",
            progress=progress, label=label,
        )
        return ModelDownloadResult(
            key, label, str(path), "MangaLens best.pt 已下载并自动配置。",
            {"bubbles.mangalens_model_path": str(path)},
        )

    if key == "ysg_obb":
        # The old manga-translator-ui master URL has changed over time and the
        # generic ysgyolo_yolo26_2.0.pt checkpoint is HBB-compatible. Folirina's
        # built-in OBB slot now downloads the explicitly named OBB artifact from
        # the stable mit_models mirror used by BallonsTranslator.
        path = _download_file(
            _hf_urls("dreMaz/mit_models", "ysgyolo_yolo26OBB_2.0.pt"),
            paths[key],
            sha256="a9c03afb069285fc9e0d3fffc3c9ead440b687570952a945391ba22cd843dc3f",
            progress=progress, label=label, timeout=180.0,
        )
        return ModelDownloadResult(
            key, label, str(path),
            "YSG OBB 专用权重已从稳定镜像下载并校验。旧 HBB 2.0 权重仍兼容，但会按 HBB 明确解析，不再伪装成 OBB。",
            {"bubbles.ysg_obb_model_path": str(path)},
        )

    if key == "rtdetr_v2":
        root = paths[key]
        root.mkdir(parents=True, exist_ok=True)
        files = [
            ("config.json", None),
            ("preprocessor_config.json", None),
            ("model.safetensors", "037930a861e67870eb345be01b28cc70d7e2b7956528e48ee0ebdb0c093df80d"),
        ]
        for i, (name, digest) in enumerate(files):
            def cb(done: int, total: int | None, msg: str, *, _i=i, _name=name):
                if progress:
                    prefix = f"{_i + 1}/{len(files)} {_name}"
                    progress(done, total, prefix)
            _download_file(_hf_urls("ogkalu/comic-text-and-bubble-detector", name), root / name, sha256=digest, progress=cb, label=name)
        return ModelDownloadResult(
            key, label, str(root), "RT-DETR-v2 本地模型目录已下载并自动配置；运行时不再需要联网。",
            {"bubbles.rtdetr_model_path": str(root), "bubbles.rtdetr_allow_model_downloads": False},
        )

    if key == "sam2":
        path = _download_file(
            _hf_urls("facebook/sam2.1-hiera-tiny", "sam2.1_hiera_tiny.pt"),
            paths[key],
            sha256="7402e0d864fa82708a20fbd15bc84245c2f26dff0eb43a4b5b93452deb34be69",
            progress=progress, label=label,
        )
        return ModelDownloadResult(
            key, label, str(path), "SAM 2.1 Hiera Tiny checkpoint 已下载并自动配置。",
            {"bubbles.sam2_checkpoint": str(path), "bubbles.sam2_allow_model_downloads": False},
        )

    chosen_koharu = str(variant or "").strip().lower() or koharu_download_variant(config)
    if key == "koharu_layout" and chosen_koharu == "highres":
        root = paths["koharu_layout_highres"]
        root.mkdir(parents=True, exist_ok=True)
        files = (
            ("config.json", None),
            ("model.safetensors", KOHARU_HIGHRES_SHA256),
        )
        for i, (name, digest) in enumerate(files):
            def cb(done: int, total: int | None, msg: str, *, _i=i, _name=name):
                if progress:
                    progress(done, total, f"{_i + 1}/{len(files)} {_name}")
            _download_file(
                _hf_revision_fallback_urls(KOHARU_HIGHRES_REPO, name, KOHARU_HIGHRES_REVISION),
                root / name,
                sha256=digest,
                progress=cb,
                label=name,
                timeout=180.0,
            )
        if not ensure_koharu_runtime_files(root):
            raise RuntimeError("Koharu HighRes 下载完成，但未能生成 Folirina 所需的 load_model.py / inference_config.json。")
        return ModelDownloadResult(
            key, "Koharu Layout HighRes 1920", str(root),
            "Koharu HighRes 1920 已下载并补齐 Folirina 加载文件；1152 权重保持不变。",
            {
                "bubbles.koharu_layout_model_path": str(root),
                "bubbles.koharu_layout_shape": 1920,
                "bubbles.koharu_layout_postprocess_max_side": 1920,
                "ocr.koharu_layout_model_path": str(root),
                "ocr.koharu_layout_shape": 1920,
            },
        )

    if key in {"koharu_layout", "aot_inpainting", "rorem_mixed"}:
        from .koharu_model_stack import model_spec
        spec = model_spec(key)
        root = paths[key]
        root.mkdir(parents=True, exist_ok=True)
        files = list(spec.files)
        for i, entry in enumerate(files):
            def cb(done: int, total: int | None, msg: str, *, _i=i, _name=entry.path):
                if progress:
                    progress(done, total, f"{_i + 1}/{len(files)} {_name}")
            urls = (
                _hf_revision_fallback_urls(str(spec.repo), entry.path, str(spec.revision or "main"))
                if key == "koharu_layout"
                else _hf_urls(str(spec.repo), entry.path, str(spec.revision or "main"))
            )
            _download_file(
                urls,
                root / entry.path,
                sha256=entry.sha256,
                progress=cb,
                label=entry.path,
                timeout=120.0,
            )
        updates: dict[str, Any] = {}
        if key == "koharu_layout":
            if not ensure_koharu_runtime_files(root):
                raise RuntimeError("Koharu 1152 下载完成，但模型目录仍不完整。")
            updates.update({
                "bubbles.koharu_layout_model_path": str(root),
                "bubbles.koharu_layout_shape": 1152,
                "bubbles.koharu_layout_postprocess_max_side": 1152,
                "ocr.koharu_layout_model_path": str(root),
                "ocr.koharu_layout_shape": 1152,
            })
        elif key == "aot_inpainting":
            updates["inpainting.aot_model_path"] = str(root)
        elif key == "rorem_mixed":
            updates["inpainting.rorem_mixed_model_path"] = str(root)
        return ModelDownloadResult(key, label, str(root), f"{label} 文件已下载并校验。", updates)

    if key == "lama_manga":
        from .koharu_model_stack import model_spec
        from .lama_manga_runtime import command_template
        spec = model_spec(key); entry = spec.files[0]
        path = _download_file(
            _hf_urls(str(spec.repo), entry.path, str(spec.revision or "main")),
            paths[key], sha256=entry.sha256, progress=progress, label=label, timeout=120.0,
        )
        runner_command = command_template()
        updates = {"inpainting.lama_model_path": str(path)}
        if runner_command:
            updates["inpainting.lama_manga_command"] = runner_command
        return ModelDownloadResult(
            key, label, str(path), "LaMa Manga checkpoint 已下载并自动连接本机隔离 runner。",
            updates,
        )

    if key == "flux2_klein":
        raise RuntimeError(
            f"{label} 属于超大/复合生成模型，Folirina 不会在普通‘下载/校验’中静默拉取数 GB～数十 GB。"
            "请使用模型中心‘离线导入’选择完整模型目录；导入后仍按需加载，不影响 Direct / Mask / Reletter。"
        )

    raise AssertionError(key)


def apply_config_updates(config: PipelineConfig, updates: dict[str, Any]) -> None:
    for dotted, value in (updates or {}).items():
        parts = str(dotted).split(".")
        obj: Any = config
        for name in parts[:-1]:
            obj = getattr(obj, name)
        setattr(obj, parts[-1], value)



DIRECTORY_MODEL_REQUIREMENTS = {
    "rtdetr_v2": ("config.json", "preprocessor_config.json", "model.safetensors"),
    "koharu_layout": ("inference_config.json", "load_model.py", "model.safetensors"),
    "aot_inpainting": ("config.json", "model.safetensors"),
    "rorem_mixed": ("rorem-mixed-unet-q4_K.gguf", "sdxl-version-marker.safetensors"),
}


def model_candidate_paths(key: str, configured: str | Path | None = None) -> list[Path]:
    """Every location discovery checks for ``key``, in priority order.

    Single source of truth shared by runtime discovery, the preflight
    readiness check and its diagnostics, so the three can never disagree
    about whether an installed model counts as ready.
    """
    key = str(key)
    candidates: list[Path] = []

    def add(path: Path) -> None:
        path = Path(path).expanduser()
        if path not in candidates:
            candidates.append(path)

    if configured:
        add(Path(str(configured)))
    if key == "koharu_layout":
        # Both network variants are valid installs; HighRes first to match
        # the runtime preference, then the downloaded 1152 directory.
        for root in model_home_candidates():
            add(root / "koharu_layout" / "koharu-layout-highres")
            add(root / "koharu_layout" / "koharu-layout-rfdetr-seg-2xl-1920")
            add(root / "koharu_layout" / "koharu-layout-rfdetr-seg-2xl-1152")
        return candidates
    local = model_local_paths().get(key)
    if local is not None:
        add(local)
        # Same relative layout under the legacy model root.
        try:
            relative = local.relative_to(model_home())
        except ValueError:
            relative = None
        if relative is not None:
            for root in model_home_candidates():
                add(root / relative)
    if key == "ysg_obb" and local is not None:
        add(local.parent / "ysgyolo_yolo26_2.0.pt")
    return candidates


def model_path_complete(key: str, path: Path) -> bool:
    if str(key) == "koharu_layout":
        return ensure_koharu_runtime_files(path)
    required = DIRECTORY_MODEL_REQUIREMENTS.get(str(key))
    if required:
        return path.is_dir() and all((path / name).is_file() for name in required)
    return path.is_file()


def discovered_model_path(key: str, configured: str | Path | None = None) -> Path | None:
    """Resolve a configured model first, then any known install location.

    A configured path that is missing/incomplete falls back to discovery
    (HighRes/1152 variants, preferred and legacy model roots) instead of
    reporting the model as absent while a complete install exists.
    """
    for candidate in model_candidate_paths(key, configured):
        if model_path_complete(key, candidate):
            return candidate
    return None
