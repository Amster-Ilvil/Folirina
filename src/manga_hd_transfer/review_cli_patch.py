"""Preview and commit a selected raster correction through the review journal."""
from __future__ import annotations

import hashlib
from pathlib import Path

import cv2
import numpy as np

from .config import PipelineConfig
from .io_utils import load_json, save_json, write_image
from .manual_review_service import commit_manual_effect


def _digest(image: np.ndarray) -> str:
    return hashlib.sha256(image.tobytes()).hexdigest()


def _read(path: Path, flags: int) -> np.ndarray:
    image = cv2.imread(str(path), flags)
    if image is None:
        raise ValueError(f"无法读取：{path}")
    return image


def _prepare(page: Path, candidate_path: Path, mask_path: Path):
    reviewed = page / "final_reviewed.png"
    before = _read(reviewed if reviewed.is_file() else page / "final.png", cv2.IMREAD_COLOR)
    candidate = _read(candidate_path, cv2.IMREAD_COLOR)
    mask = _read(mask_path, cv2.IMREAD_UNCHANGED)
    if candidate.shape != before.shape or mask.shape != before.shape[:2]:
        raise ValueError("候选图和灰度蒙版必须与成品尺寸一致")
    if mask.dtype != np.uint8 or np.any((mask != 0) & (mask != 255)):
        raise ValueError("蒙版必须是单通道 8 位二值 PNG（0 或 255）")
    changed = (mask == 255) & np.any(before != candidate, axis=2)
    rows, cols = np.where(changed)
    if not cols.size:
        raise ValueError("选区内没有像素变化")
    box = [int(cols.min()), int(rows.min()), int(cols.max()) + 1, int(rows.max()) + 1]
    x, y, right, bottom = box
    after = before.copy()
    after[changed] = candidate[changed]
    alpha = changed[y:bottom, x:right].astype(np.uint8) * 255
    patch = np.dstack((after[y:bottom, x:right], alpha))
    receipt = {
        "schema": "folirina.review_cli_patch.v1",
        "page": str(page.resolve()),
        "before_sha256": _digest(before),
        "after_sha256": _digest(after),
        "bbox": box,
        "changed_pixels": int(cols.size),
    }
    return before, after, alpha, patch, receipt


def preview_patch(page: Path, candidate: Path, mask: Path, output: Path) -> Path:
    before, after, _, _, receipt = _prepare(page, candidate, mask)
    output.mkdir(parents=True, exist_ok=False)
    write_image(output / "preview.png", after)
    height, width = before.shape[:2]
    x, y, right, bottom = receipt["bbox"]
    crop = np.s_[max(0, y - 24):min(height, bottom + 24),
                 max(0, x - 24):min(width, right + 24)]
    write_image(output / "before_after.png", np.hstack((before[crop], after[crop])))
    path = output / "preview.json"
    save_json(path, receipt)
    return path


def apply_patch(
    page: Path, candidate: Path, mask: Path, receipt_path: Path, config: PipelineConfig
):
    _, _, alpha, patch, receipt = _prepare(page, candidate, mask)
    if load_json(receipt_path) != receipt:
        raise ValueError("成品、选区或候选与预览不一致，请重新预览")
    project = load_json(page / "project.json")
    mode = project.get("meta", {}).get("transfer_mode", "")
    row = {
        "id": f'cli-patch-{receipt["after_sha256"][:20]}',
        "enabled": True,
        "mode": "region_brush_reveal",
        "tool_kind": "cli_raster_patch",
        "owner_transfer_mode": mode,
        "target_bbox": receipt["bbox"],
        "reveal_patch_bbox": receipt["bbox"],
        "studio_preview_before_sha256": receipt["before_sha256"],
        "studio_preview_after_sha256": receipt["after_sha256"],
    }
    return commit_manual_effect(page, row, alpha, patch, config)
