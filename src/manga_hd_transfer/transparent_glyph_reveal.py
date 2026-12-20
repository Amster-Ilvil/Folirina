from __future__ import annotations

"""Shared SOURCE-glyph-only transparency for rectangle and brush review tools."""

from copy import deepcopy
from pathlib import Path
from typing import Any

import numpy as np


def build_cn_glyph_only_plan(
    source: np.ndarray,
    target: np.ndarray,
    project: dict[str, Any],
    cfg: Any,
    *,
    page_dir: str | Path | None,
    source_offset_x: int = 0,
    source_offset_y: int = 0,
):
    """Build the exact detector-backed plan used by the transparent page mode.

    When review evidence already exists for this page, reuse that saved Koharu
    result instead of running another detector pass. Missing evidence follows
    the normal local-model policy; this helper never downloads a model.
    """
    from .cache import PageStageCache, reuse_page_evidence
    from .models import RegistrationResult
    from .transparent_bubble_reveal import build_transparent_bubble_plan

    registration_data = deepcopy(project["registration"])
    matrix = np.asarray(registration_data["matrix"], np.float64)
    offset = np.eye(3, dtype=np.float64)
    offset[0, 2] = int(source_offset_x)
    offset[1, 2] = int(source_offset_y)
    registration_data["matrix"] = offset @ matrix
    registration = RegistrationResult(**registration_data)

    policy = cfg.transparent_bubble_reveal.model_copy(deep=True)
    policy.clear_mode = "cn_glyph_only"

    pair = dict(project.get("pair") or {})
    source_path = str(pair.get("source_path") or "") or None
    target_path = str(pair.get("target_path") or "") or None
    stage_cache = PageStageCache(page_dir, enabled=True) if page_dir is not None else None

    saved_source_evidence = False
    if page_dir is not None:
        root = Path(page_dir) / ".cache"
        saved_source_evidence = (root / "layout_source.json").is_file() and (root / "layout_source.npz").is_file()

    def build():
        return build_transparent_bubble_plan(
            source,
            target,
            registration,
            policy,
            bubble_config=cfg.bubbles,
            stage_cache=stage_cache,
            source_path=source_path,
            target_path=target_path,
        )

    if saved_source_evidence:
        with reuse_page_evidence(page_dir):
            plan = build()
    else:
        plan = build()
    return plan, policy


def clip_cn_glyph_plan(plan: Any, authority_mask: np.ndarray) -> int:
    """Constrain the plan to a brush stroke or a shape selection in TARGET space."""
    authority = np.asarray(authority_mask, np.uint8)
    if authority.ndim != 2 or authority.shape != plan.clear_mask.shape:
        raise ValueError("透明文字范围与页面尺寸不一致")
    plan.clear_mask[authority == 0] = 0
    for region in plan.regions:
        if region.clear_mask.shape == authority.shape:
            region.clear_mask[authority == 0] = 0
    pixels = int(np.count_nonzero(plan.clear_mask))
    if pixels <= 0:
        raise ValueError("当前笔迹/选区内没有可信的中文版文字前景；请检查配准或覆盖完整字形。")
    return pixels


def render_cn_glyph_only_patch(
    base_bgr: np.ndarray,
    aligned_source_bgr: np.ndarray,
    glyph_alpha: np.ndarray,
    *,
    hole_mask: np.ndarray | None = None,
    restore_mask: np.ndarray | None = None,
    target_bgr: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Return an exact sparse BGRA patch using the same glyph alpha as selection.

    Transparent brush strokes copy only detector-segmented Chinese glyph
    pixels. Explicit hole strokes retain their full SOURCE-reveal semantics;
    restore strokes return the original Japanese TARGET pixels.
    """
    import cv2

    if base_bgr.shape != aligned_source_bgr.shape or base_bgr.ndim != 3 or base_bgr.shape[2] != 3:
        raise ValueError("透明文字底图与配准 SOURCE 尺寸不一致")
    shape = base_bgr.shape[:2]
    if glyph_alpha.shape != shape:
        raise ValueError("中文版字形蒙版尺寸不一致")
    holes = np.zeros(shape, np.uint8) if hole_mask is None else np.asarray(hole_mask, np.uint8)
    restores = np.zeros(shape, np.uint8) if restore_mask is None else np.asarray(restore_mask, np.uint8)
    if holes.shape != shape or restores.shape != shape:
        raise ValueError("涂抹揭示范围与页面尺寸不一致")
    if np.any(restores) and (target_bgr is None or target_bgr.shape != base_bgr.shape):
        raise ValueError("恢复日文笔迹需要原始 TARGET 图")

    alpha = np.asarray(glyph_alpha, np.uint8).copy()
    alpha[holes > 0] = 255
    alpha[restores > 0] = 255
    replacement = aligned_source_bgr.copy()
    if np.any(restores):
        replacement[restores > 0] = target_bgr[restores > 0]
    if target_bgr is not None:
        if target_bgr.shape != base_bgr.shape:
            raise ValueError("原始 TARGET 尺寸不一致")
    a = alpha.astype(np.float32)[:, :, None] / 255.0
    preview = np.clip(np.rint(
        base_bgr.astype(np.float32) * (1.0 - a)
        + replacement.astype(np.float32) * a,
    ), 0, 255).astype(np.uint8)
    patch = np.dstack((replacement, alpha))
    return preview, patch

