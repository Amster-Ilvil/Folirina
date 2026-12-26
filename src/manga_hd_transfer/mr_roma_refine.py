"""Optional local RoMa V2 panel residual refine for MR replacement.

Runs only when both a local roma.pt and a local RoMa runtime are already on
this machine. Nothing is downloaded. Missing pieces skip refine and leave the
aligned donor unchanged.
"""
from __future__ import annotations

import os
from pathlib import Path

import cv2
import numpy as np

from .model_downloads import model_home

ROMA_SHA = "1557dec0d21b62366465f7ff4d5fdf228cc695d0582e196ad2b80e05230828b7"
ROMA_SIZE = 1095883548


def _candidate_weights():
    env_keys = ("FOLIRINA_ROMA_WEIGHTS", "MANGA_ROMA_WEIGHTS")
    for key in env_keys:
        value = os.environ.get(key, "").strip()
        if value:
            yield Path(value).expanduser()
    models_dir = os.environ.get("MANGA_MODELS_DIR", "").strip()
    if models_dir:
        yield Path(models_dir).expanduser() / "roma.pt"
    yield model_home() / "roma.pt"
    home = Path.home()
    yield home / ".config" / "manga-remake-ui" / "models" / "roma.pt"
    yield home / "manga-remake-ui" / "models" / "roma.pt"


def find_local_roma_weights():
    seen = set()
    for path in _candidate_weights():
        resolved = path.resolve() if path.exists() else path
        if resolved in seen:
            continue
        seen.add(resolved)
        if path.is_file() and path.stat().st_size == ROMA_SIZE:
            return path
    return None


def find_local_roma_root():
    env = os.environ.get("FOLIRINA_ROMA_ROOT", "").strip() or os.environ.get("MANGA_ROMA_ROOT", "").strip()
    candidates = []
    if env:
        candidates.append(Path(env).expanduser())
    home = Path.home()
    candidates.extend([
        home / "manga-remake-ui",
        Path("/tmp/manga-ui/manga-remake-ui-master"),
    ])
    for root in candidates:
        vision = root / "scripts" / "vision" if (root / "scripts" / "vision").is_dir() else root
        if (vision / "roma" / "src").is_dir() and (vision / "dino").is_dir():
            return vision
    return None


def _build_atomic_text_regions(raw, h, w):
    union = np.zeros((h, w), dtype=np.uint8)
    for kind in (2, 0, 1):
        for mask in raw[kind]:
            union[mask] = 1
    if not union.any():
        return []
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
    union = cv2.dilate(union, kernel)
    n_lbl, labels, stats, _ = cv2.connectedComponentsWithStats(union, connectivity=8)
    regions = []
    for i in range(1, n_lbl):
        area = int(stats[i, cv2.CC_STAT_AREA])
        if area < 32:
            continue
        x, y, rw, rh = (int(stats[i, cv2.CC_STAT_LEFT]), int(stats[i, cv2.CC_STAT_TOP]),
                        int(stats[i, cv2.CC_STAT_WIDTH]), int(stats[i, cv2.CC_STAT_HEIGHT]))
        regions.append((y, y + rh, x, x + rw, labels[y:y + rh, x:x + rw] == i, area))
    return regions


def _solidify_panel_mask(panel, atomic_regions):
    u8 = panel.astype(np.uint8)
    close_k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
    u8 = cv2.morphologyEx(u8, cv2.MORPH_CLOSE, close_k)
    contours, _ = cv2.findContours(u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    solid = np.zeros_like(u8)
    if contours:
        cv2.drawContours(solid, contours, -1, 1, thickness=cv2.FILLED)
    paste = solid > 0
    for y0, y1, x0, x1, sub_mask, area in atomic_regions:
        sub_paste = paste[y0:y1, x0:x1]
        overlap = int(np.count_nonzero(sub_paste & sub_mask))
        if overlap == 0:
            continue
        if overlap >= area * 0.55:
            sub_paste[sub_mask] = True
        else:
            sub_paste[sub_mask] = False
    return paste


def maybe_refine(base_rgb, top_rgb, raw_groups):
    weights = find_local_roma_weights()
    root = find_local_roma_root()
    if weights is None or root is None:
        return top_rgb, {"roma_used": False, "roma_reason": "local_roma_missing"}
    try:
        import hashlib
        import sys
        import torch
        from unittest.mock import patch
        digest = hashlib.sha256()
        with weights.open("rb") as handle:
            for chunk in iter(lambda: handle.read(1048576), b""):
                digest.update(chunk)
        if digest.hexdigest().lower() != ROMA_SHA:
            return top_rgb, {"roma_used": False, "roma_reason": "local_roma_hash_mismatch"}
        sys.path.insert(0, str(root / "roma" / "src"))
        from romav2 import RoMaV2
        hub_load = torch.hub.load

        def local_backbone(*args, **kw):
            return hub_load(str(root / "dino"), "dinov3_vitl16", source="local", pretrained=False)

        with patch.object(torch.hub, "load", local_backbone), patch.object(
            torch.hub, "load_state_dict_from_url",
            lambda *a, **kw: torch.load(weights, map_location="cpu", weights_only=True),
        ):
            model = RoMaV2(RoMaV2.Cfg(setting="base")).eval()
        torch.set_float32_matmul_precision("highest")
        with torch.inference_mode():
            pred = model.match(base_rgb.copy(), top_rgb.copy())
        warp = pred["warp_AB"].float().cpu().numpy().squeeze()
        confidence = pred["overlap_AB"].float().cpu().numpy().squeeze()
    except Exception as exc:
        return top_rgb, {"roma_used": False, "roma_reason": f"local_roma_failed:{type(exc).__name__}"}

    if warp.ndim != 3 or warp.shape[-1] != 2 or confidence.shape != warp.shape[:2]:
        return top_rgb, {"roma_used": False, "roma_reason": "unexpected_roma_shape"}
    h, w = base_rgb.shape[:2]
    ph, pw = confidence.shape
    y, x = np.mgrid[:ph, :pw]
    dx = ((warp[:, :, 0] + 1) * .5 - (x + .5) / pw) * w
    dy = ((warp[:, :, 1] + 1) * .5 - (y + .5) / ph) * h
    valid = (confidence > .65) & (np.hypot(dx, dy) < min(w, h) * .025)
    for glyph in list(raw_groups[0]) + list(raw_groups[1]):
        valid &= ~cv2.resize(glyph.astype(np.uint8), (pw, ph)).astype(bool)
    base_gray = cv2.cvtColor(base_rgb, cv2.COLOR_RGB2GRAY)
    top_gray = cv2.cvtColor(top_rgb, cv2.COLOR_RGB2GRAY)
    result = top_rgb.copy()
    panels = list(raw_groups[3])
    atomic = _build_atomic_text_regions(raw_groups, h, w) if panels else []
    applied = 0
    for panel in panels or [np.ones((h, w), bool)]:
        paste = _solidify_panel_mask(panel, atomic) if panels else panel
        sel = valid & (cv2.resize(paste.astype(np.uint8), (pw, ph)) > 0)
        if sel.sum() < 128:
            continue
        tx, ty = float(np.median(dx[sel])), float(np.median(dy[sel]))
        if np.hypot(tx, ty) < .4:
            continue
        matrix = np.float32([[1, 0, -tx], [0, 1, -ty]])
        candidate = cv2.warpAffine(top_rgb, matrix, (w, h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
        keep = paste & (cv2.resize(valid.astype(np.uint8), (w, h)) > 0)
        err = cv2.absdiff(base_gray, top_gray)[keep]
        alt = cv2.absdiff(base_gray, cv2.cvtColor(candidate, cv2.COLOR_RGB2GRAY))[keep]
        if err.size and alt.mean() + .25 < err.mean():
            result[paste] = candidate[paste]
            applied += 1
    return result, {"roma_used": True, "roma_panels_refined": applied, "roma_weights": str(weights)}
