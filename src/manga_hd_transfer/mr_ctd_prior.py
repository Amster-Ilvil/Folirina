"""Comic Text Detector prior for MR replacement, adapted from manga-remake-ui.

Source: KeeE-dor/manga-remake-ui crates/manga-core/src/segment.rs at commit 04946e6.
Copyright (c) 2026 KeeE-dor / manga-remake-ui contributors. MIT.
Permission notice: third_party/manga-remake-ui-MIT.txt.

Runs only when a local ctd.onnx is already installed. Nothing is downloaded.
"""
from __future__ import annotations

import functools
import hashlib
import os
from pathlib import Path

import numpy as np
from PIL import Image

from .storage_paths import model_home

CTD_SHA = "1a86ace74961413cbd650002e7bb4dcec4980ffa21b2f19b86933372071d718f"
CTD_SIZE = 94669756
SIDE = 1024


def _candidate_weights():
    for key in ("FOLIRINA_CTD_WEIGHTS", "MANGA_CTD_WEIGHTS"):
        value = os.environ.get(key, "").strip()
        if value:
            yield Path(value).expanduser()
    models_dir = os.environ.get("MANGA_MODELS_DIR", "").strip()
    if models_dir:
        yield Path(models_dir).expanduser() / "ctd.onnx"
    yield model_home() / "ctd.onnx"
    home = Path.home()
    yield home / ".config" / "manga-remake-ui" / "models" / "ctd.onnx"
    yield home / "manga-remake-ui" / "models" / "ctd.onnx"


def find_local_ctd_weights():
    for path in _candidate_weights():
        if path.is_file() and path.stat().st_size == CTD_SIZE:
            return path
    return None


@functools.lru_cache(maxsize=1)
def _session(path, mtime_ns):
    from .windows_gpu_runtime import load_onnxruntime
    ort = load_onnxruntime()
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1048576), b""):
            digest.update(chunk)
    if digest.hexdigest() != CTD_SHA:
        raise ValueError("ctd.onnx SHA-256 mismatch")
    options = ort.SessionOptions()
    options.intra_op_num_threads = max(2, min(int(os.cpu_count() or 2), 8))
    options.inter_op_num_threads = 1
    from .mr_compat_direct import inference_providers
    providers = inference_providers()
    if providers and providers[0] == "DmlExecutionProvider":
        # DirectML rejects the memory-pattern planner used by the CPU session.
        options.enable_mem_pattern = False
    provider_options = None
    if providers and providers[0] == "CoreMLExecutionProvider":
        # Apple GPU via CoreML with static shapes (merged from local source);
        # CUDA/DirectML/CPU selection above is unchanged.
        from .onnx_coreml import coreml_provider_options
        options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        provider_options = [coreml_provider_options(compute_units="gpu", static_shapes=True), {}]
    try:
        return ort.InferenceSession(path, sess_options=options, providers=providers,
                                    provider_options=provider_options)
    except Exception:
        if providers == ["CPUExecutionProvider"]:
            raise
        return ort.InferenceSession(path, sess_options=options, providers=["CPUExecutionProvider"])


def _round(value):
    return np.floor(np.asarray(value, np.float32) + np.float32(0.5))


def _resize(image, w, h):
    if image.shape[:2] == (h, w):
        return image
    return np.asarray(Image.fromarray(image).resize((w, h), Image.Resampling.BILINEAR))


def _detect(session, rgb):
    h, w = rgb.shape[:2]
    scale = np.float32(SIDE) / np.float32(max(w, h))
    rw = int(min(SIDE, max(1, _round(np.float32(w) * scale))))
    rh = int(min(SIDE, max(1, _round(np.float32(h) * scale))))
    batch = np.zeros((1, 3, SIDE, SIDE), np.float32)
    batch[0, :, :rh, :rw] = _resize(rgb, rw, rh).transpose(2, 0, 1).astype(np.float32) * np.float32(1.0 / 255.0)
    seg = session.run(["seg"], {session.get_inputs()[0].name: batch})[0]
    if tuple(seg.shape) != (1, 1, SIDE, SIDE) or not np.isfinite(seg).all():
        raise ValueError("CTD invalid segmentation output")
    prob = _round(np.clip(seg[0, 0, :rh, :rw], 0.0, 1.0) * np.float32(255.0)).astype(np.uint8)
    return np.array(_resize(prob, w, h), dtype=np.uint8)


def _starts(length, tile, stride):
    starts, pos = [], 0
    while True:
        start = max(0, length - tile) if pos + tile >= length else pos
        if not starts or starts[-1] != start:
            starts.append(start)
        if start + tile >= length:
            return starts
        pos += stride


def _ramp(size, overlap, before, after):
    index = np.arange(size, dtype=np.float32)
    weight = np.ones(size, np.float32)
    if size > 1 and overlap > 0:
        if before:
            weight = np.minimum(weight, (index + 1) / overlap)
        if after:
            weight = np.minimum(weight, (size - index) / overlap)
    return weight


def _tiled(session, rgb, tile_size=1024, tile_overlap=192):
    h, w = rgb.shape[:2]
    tw, th = min(max(tile_size, 64), w), min(max(tile_size, 64), h)
    overlap = min(tile_overlap, tw // 2, th // 2)
    total = np.zeros((h, w), np.float32)
    weights = np.zeros((h, w), np.float32)
    for y in _starts(h, th, max(1, th - overlap)):
        wy = _ramp(th, overlap, y > 0, y + th < h)
        for x in _starts(w, tw, max(1, tw - overlap)):
            wx = _ramp(tw, overlap, x > 0, x + tw < w)
            weight = np.maximum(wy[:, None] * wx[None, :], np.float32(1e-3))
            pred = _detect(session, np.ascontiguousarray(rgb[y:y + th, x:x + tw]))
            total[y:y + th, x:x + tw] += pred.astype(np.float32) * weight
            weights[y:y + th, x:x + tw] += weight
    return np.clip(_round(total / weights), 0, 255).astype(np.uint8)


def predict_prob_map(session, rgb):
    rgb = np.ascontiguousarray(rgb, dtype=np.uint8)
    prob = _detect(session, rgb)
    if max(rgb.shape[:2]) > SIDE:
        prob = np.maximum(prob, _tiled(session, rgb))
    return prob


def open_local_ctd():
    """Return (session, audit). session is None when CTD is unavailable."""
    path = find_local_ctd_weights()
    if path is None:
        return None, {"prior_source": "stroke_fallback", "ctd_reason": "local_ctd_missing"}
    try:
        session = _session(str(path), path.stat().st_mtime_ns)
    except Exception as exc:
        return None, {"prior_source": "stroke_fallback", "ctd_reason": f"local_ctd_failed:{type(exc).__name__}"}
    return session, {"prior_source": "ctd_dual", "ctd_weights": str(path)}
