"""Read-only review of saved TARGET detections against the published page."""

from collections import Counter
from dataclasses import dataclass
from math import ceil, isfinite
from pathlib import Path

import cv2
import numpy as np

from .io_utils import load_json
from .koharu_mask_codec import decode_mask
from .layout_evidence_models import normalize_layout_label
from .review_artifacts import safe_page_artifact_path
from .schema_compat import as_dict, as_dict_rows

STATUS_LABELS = {
    "transferred": "已替换",
    "unchanged": "未替换",
    "changed": "有变化·待确认",
    "pending": "待处理",
}
_TEXT_LABELS = {"text", "sfx"}
_MANUAL_TRANSFER_MODES = {
    "reveal_text", "region_direct_patch", "region_hole_reveal", "region_white_bubble",
    "region_precise_mask", "region_transparent", "region_ocr", "region_brush_reveal",
}


@dataclass(frozen=True)
class ReviewDetection:
    box: tuple[int, int, int, int]
    confidence: float | None
    status: str


def _json(path: Path) -> dict:
    try:
        return as_dict(load_json(path)) if path.is_file() else {}
    except (OSError, ValueError):
        return {}


def _box(values, width, height):
    if not isinstance(values, (list, tuple)) or len(values) != 4:
        return None
    try:
        x0, y0, x1, y1 = (round(float(value)) for value in values)
    except (ValueError, TypeError, OverflowError):
        return None
    x0, y0, x1, y1 = max(0, x0), max(0, y0), min(width, x1), min(height, y1)
    return (x0, y0, x1, y1) if x1 > x0 and y1 > y0 else None


def _text_box(row, width, height):
    box = _box(row.get("box"), width, height)
    foreground = as_dict(as_dict(row.get("meta")).get("foreground_mask"))
    if box is None or not foreground:
        return box
    try:
        mask_h, mask_w = map(int, foreground["canvas"])
        crop = _box(foreground["box"], mask_w, mask_h)
        if crop is None:
            return box
        mx0, my0, mx1, my1 = crop
        tight = _box(
            (ceil(mx0 * width / mask_w), ceil(my0 * height / mask_h),
             ceil(mx1 * width / mask_w), ceil(my1 * height / mask_h)),
            width, height,
        )
        if tight is None:
            return box
        x0, y0, x1, y1 = box
        if x0 <= tight[0] and y0 <= tight[1] and tight[2] <= x1 and tight[3] <= y1:
            return tight

        # Some instance masks also contain strokes from a neighboring detection.
        # Recompute bounds from actual foreground pixels inside this detection.
        mask = decode_mask(foreground, (height, width))
        dx, dy, w, h = cv2.boundingRect(mask[y0:y1, x0:x1])
        if w and h:
            return x0 + dx, y0 + dy, x0 + dx + w, y0 + dy + h
    except (KeyError, TypeError, ValueError, OverflowError, cv2.error):
        pass
    return box


def _read(path: Path, flags):
    return cv2.imread(str(path), flags) if path.is_file() else None


def _alpha(path, shape):
    image = _read(path, cv2.IMREAD_UNCHANGED)
    if image is not None and image.shape == (*shape, 4):
        return image[..., 3]
    return None


def _different(a, b, tolerance=10):
    return np.max(cv2.absdiff(a, b), axis=2) > tolerance


def _automatic_mask(root, project, shape):
    meta = as_dict(project.get("meta"))
    mode = str(meta.get("transfer_mode") or "")
    if mode == "aligned_overlay_reveal":
        mask = _read(root / "aligned_overlay_reveal_source_ink.png", cv2.IMREAD_GRAYSCALE)
        if mask is not None and mask.shape == shape:
            return mask > 0
    elif mode == "transparent_bubble_reveal":
        alpha = _alpha(root / "jp_layer_rgba.png", shape)
        if alpha is not None:
            return alpha < 250
    else:
        alpha = _alpha(root / "chinese_transfer_layer.png", shape)
        if alpha is not None:
            return alpha > 8
        legacy_layers = {
            "direct_patch": ("direct_patch_layer.png",),
            "mask_replace": ("mask_transfer_layer.png",),
            "hybrid": ("hybrid_transfer_layer.png", "hybrid_text_layer.png"),
            "reletter": ("reletter_text_layer.png", "text_layer.png"),
        }
        mask = np.zeros(shape, dtype=bool)
        for name in legacy_layers.get(mode, ()):
            alpha = _alpha(root / name, shape)
            if alpha is not None:
                mask |= alpha > 8
        return mask
    return np.zeros(shape, dtype=bool)


def _transfer_evidence(root, target, result, project):
    shape = target.shape[:2]
    mask = _automatic_mask(root, project, shape)
    # A through-layer or patch from the automatic result can subsequently be
    # removed by review. Only use the auto evidence where those pixels survive.
    auto = _read(root / "final_auto.png", cv2.IMREAD_COLOR)
    if auto is not None and auto.shape == result.shape:
        mask &= ~_different(result, auto)
    overrides = _json(root / "review_overrides.json")
    audit = _json(root / "review_applied.json")
    success = {row.get("id") for row in as_dict_rows(audit.get("manual_effect_applied"))
               if isinstance(row.get("id"), str) and row.get("success") is True}
    manual_alpha = _alpha(root / "manual_effect_transfer_layer.png", shape)
    for row in as_dict_rows(overrides.get("manual_effect_regions")):
        if (not isinstance(row.get("id"), str) or row["id"] not in success
                or row.get("enabled") is False or str(row.get("mode")) not in _MANUAL_TRANSFER_MODES):
            continue
        box = _box(row.get("reveal_patch_bbox") or row.get("target_bbox"), shape[1], shape[0])
        if box is None:
            continue
        x0, y0, x1, y1 = box
        roi = np.s_[y0:y1, x0:x1]
        patch_path = safe_page_artifact_path(root, row.get("reveal_patch_file"))
        if patch_path is not None:
            patch = _read(patch_path, cv2.IMREAD_UNCHANGED)
            if patch is not None and patch.shape == (y1-y0, x1-x0, 4):
                mask[roi] |= (patch[..., 3] > 8) & ~_different(result[roi], patch[..., :3])
        elif manual_alpha is not None and row.get("mode") != "region_brush_reveal":
            mask[roi] |= manual_alpha[roi] > 8
    return mask


def load_koharu_review(root: Path | None, target_path: str, result_path: str):
    """Return display rows in TARGET pixel coordinates and a summary string."""
    if root is None:
        return [], "本页没有 Koharu 检测记录"
    payload = as_dict(_json(root / ".cache" / "layout_target.json").get("payload"))
    if payload.get("backend") != "koharu_layout" or not payload.get("available"):
        return [], "本页没有可用的 Koharu 日文检测记录"

    target = _read(Path(target_path), cv2.IMREAD_COLOR) if target_path else None
    if target is None:
        return [], "无法读取日文原图"
    height, width = target.shape[:2]
    diag = as_dict(payload.get("diagnostics"))
    saved_shape = diag.get("original_shape") or diag.get("shape")
    if saved_shape and saved_shape != [height, width]:
        return [], "Koharu 检测记录与当前原图尺寸不一致"

    result = _read(Path(result_path), cv2.IMREAD_COLOR) if result_path else None
    if result is not None and result.shape != target.shape:
        return [], "最终图与日文原图尺寸不一致，无法叠加检测框"
    if result is None:
        changed = np.zeros((height, width), dtype=bool)
        replacement = np.zeros((height, width), dtype=bool)
    else:
        changed = _different(result, target)
        project = _json(root / "project.json")
        replacement = _transfer_evidence(root, target, result, project) & changed
    rows = []
    displayed = set()
    for row in as_dict_rows(payload.get("items")):
        if normalize_layout_label(str(row.get("label") or "")) not in _TEXT_LABELS:
            continue
        box = _text_box(row, width, height)
        if box is None:
            continue
        x0, y0, x1, y1 = box
        roi = np.s_[y0:y1, x0:x1]
        minimum = min(64, max(6, ((x1-x0)*(y1-y0)) // 400))
        if result is None:
            status = "pending"
        elif np.count_nonzero(replacement[roi]) >= minimum:
            status = "transferred"
        elif np.count_nonzero(changed[roi]) < minimum:
            status = "unchanged"
        else:
            # Keep every Koharu text/SFX region visible. A page-local change
            # without matching transfer-layer evidence is ambiguous (for
            # example cleanup, manual edits or a stale artifact), not a reason
            # to hide the detector box or claim it was replaced.
            status = "changed"
        if (status, box) in displayed:
            continue
        displayed.add((status, box))
        try:
            confidence = float(row.get("confidence"))
            confidence = confidence if isfinite(confidence) else None
        except (ValueError, TypeError):
            confidence = None
        rows.append(ReviewDetection(box, confidence, status))

    counts = Counter(row.status for row in rows)
    if not rows:
        return [], "Koharu 已运行，但没有检测到文字或拟声词区域"
    summary = " · ".join(f"{label} {counts[key]}" for key, label in STATUS_LABELS.items())
    return rows, summary
