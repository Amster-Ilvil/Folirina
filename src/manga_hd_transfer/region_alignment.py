from __future__ import annotations
"""Lightweight SOURCE->TARGET ROI alignment used by both review preview and commit.

Keeping the shared alignment separate from region_composite prevents the FIRST
brush stroke from cold-importing every Precise/Hybrid rendering backend.
"""
from typing import Any
import cv2
import numpy as np
from .registration_geometry import registration_homography

def _source_roi_transform(
    source_shape: tuple[int, int],
    target_shape: tuple[int, int],
    project: dict[str, Any],
    roi: tuple[int, int, int, int],
    source_offset_x: int,
    source_offset_y: int,
) -> tuple[np.ndarray, bool]:
    th, tw = target_shape
    xa, ya, xb, yb = roi
    if not (0 <= xa < xb <= tw and 0 <= ya < yb <= th):
        raise ValueError("SOURCE 对齐 ROI 为空或超出 TARGET 画布")
    matrix = registration_homography(project)
    identity = bool(
        source_shape == target_shape and not source_offset_x and not source_offset_y
        and np.max(np.abs(matrix - np.eye(3))) <= 1e-7
    )
    if source_offset_x or source_offset_y:
        offset = np.array([[1.0, 0.0, float(source_offset_x)], [0.0, 1.0, float(source_offset_y)], [0.0, 0.0, 1.0]])
        matrix = offset @ matrix
    crop_origin = np.array([[1.0, 0.0, -float(xa)], [0.0, 1.0, -float(ya)], [0.0, 0.0, 1.0]])
    return crop_origin @ matrix, identity


def aligned_source_roi(source: np.ndarray, target_shape: tuple[int, int], project: dict[str, Any],
                       roi: tuple[int, int, int, int], *, source_offset_x: int = 0,
                       source_offset_y: int = 0) -> tuple[np.ndarray, bool]:
    """Warp SOURCE directly into a TARGET-space ROI instead of a full page."""
    xa, ya, xb, yb = roi
    matrix, identity = _source_roi_transform(source.shape[:2], target_shape, project, roi,
                                             source_offset_x, source_offset_y)
    if identity:
        return source[ya:yb, xa:xb].copy(), True
    crop = cv2.warpPerspective(
        source, matrix, (xb - xa, yb - ya), flags=cv2.INTER_LANCZOS4,
        borderMode=cv2.BORDER_CONSTANT, borderValue=(255, 255, 255),
    )
    return crop, False


def warp_source_coverage(source_shape: tuple[int, int], matrix: np.ndarray,
                         size: tuple[int, int]) -> np.ndarray:
    """Mark pixels whose sampling coordinates are inside the registered SOURCE."""
    samples = cv2.warpPerspective(
        np.full(source_shape, 255, np.uint8), matrix, size,
        flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0,
    )
    return cv2.compare(samples, 255, cv2.CMP_EQ)


def aligned_source_coverage_roi(source_shape: tuple[int, int], target_shape: tuple[int, int],
                                project: dict[str, Any], roi: tuple[int, int, int, int], *,
                                source_offset_x: int = 0, source_offset_y: int = 0) -> np.ndarray:
    xa, ya, xb, yb = roi
    matrix, identity = _source_roi_transform(source_shape, target_shape, project, roi,
                                             source_offset_x, source_offset_y)
    if identity:
        return np.full((yb - ya, xb - xa), 255, np.uint8)
    return warp_source_coverage(source_shape, matrix, (xb - xa, yb - ya))


def feather_matched_hole_background(
    source: np.ndarray,
    target: np.ndarray,
    mask: np.ndarray,
    alpha: np.ndarray,
    edge_px: int,
    *,
    screen_tone_aware: bool = False,
) -> np.ndarray:
    """Blend a narrow inset edge where both editions show the same background."""
    if edge_px <= 0:
        return alpha
    radius = min(8, int(edge_px))
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * radius + 1, 2 * radius + 1))
    ring = (cv2.dilate(mask, kernel) > 0) & (mask == 0)
    target_gray = cv2.cvtColor(target, cv2.COLOR_BGR2GRAY)
    if np.count_nonzero(ring) < 64 or float(np.median(target_gray[ring])) >= 239:
        return alpha

    difference = source.astype(np.float32) - target.astype(np.float32)
    smoothed = cv2.GaussianBlur(difference, (0, 0), 1.15)
    bias = np.median(smoothed[ring], axis=0)
    residual = np.max(np.abs(smoothed - bias), axis=2)
    if np.max(np.abs(bias)) > 55 or np.percentile(residual[ring], 75) > 22:
        return alpha

    # Protect dissimilar pixels and their neighbours, including printed ink.
    detail = cv2.GaussianBlur(difference, (3, 3), 0.65) if screen_tone_aware else difference
    detail_difference = np.max(np.abs(detail - bias), axis=2)
    mismatch = (residual > 24) | (detail_difference > 42)
    if screen_tone_aware:
        # A bright outline or a dark stroke absent in the other scan is not an
        # alternate screentone sample, even when the blurred colours are close.
        mismatch |= np.max(np.abs(difference - bias), axis=2) > 78
    protected = cv2.dilate(mismatch.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
    distance = cv2.distanceTransform(mask, cv2.DIST_L2, 5)
    start = 1.0 if screen_tone_aware else 0.5
    fade = np.clip((distance - start) / radius, 0, 1)
    fade = fade * fade * (3 - 2 * fade)
    feathered = np.rint(alpha * fade).astype(np.uint8)
    return np.where((mask > 0) & ~protected, feathered, alpha)


def feather_review_hole_background(
    source: np.ndarray,
    target: np.ndarray,
    selection: np.ndarray,
    valid_source: np.ndarray,
    feather_px: int,
) -> np.ndarray:
    """Keep covered strokes opaque and feather only matching background."""
    alpha = cv2.bitwise_and(selection, valid_source)
    if feather_px <= 0 or not np.any(alpha):
        return alpha

    radius = min(8, feather_px + 3)
    ring_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * radius + 1, 2 * radius + 1))
    # Leave enough registered SOURCE for the largest optical filter to use
    # actual pixels rather than white padding.
    readable = cv2.erode(valid_source, np.ones((9, 9), np.uint8)) > 0
    ring = (cv2.dilate(selection, ring_kernel) > 0) & (selection == 0) & readable
    if np.count_nonzero(ring) < 64:
        return alpha

    difference = source.astype(np.float32) - target.astype(np.float32)
    smooth = cv2.GaussianBlur(difference, (0, 0), 1.15)
    bias = np.median(smooth[ring], axis=0)
    residual = np.max(np.abs(smooth - bias), axis=2)
    target_gray = cv2.cvtColor(target, cv2.COLOR_BGR2GRAY)
    bright = np.median(target_gray[ring]) >= 239
    if np.max(np.abs(bias)) > (25 if bright else 55) or np.percentile(residual[ring], 75) > (12 if bright else 22):
        return alpha

    detail = cv2.GaussianBlur(difference, (3, 3), 0.65)
    fine_error = np.max(np.abs(detail - bias), axis=2)
    raw_error = np.max(np.abs(difference - bias), axis=2)
    absolute_error = np.max(np.abs(difference), axis=2)
    # Subtracting the scan's tone bias can hide a strong printed stroke.
    # Protect it independently of the background fit.
    mismatch = (residual > 24) | (fine_error > 42) | (raw_error > 78) | (absolute_error > 64)
    protected = cv2.dilate(mismatch.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
    common = readable & ~protected & (alpha > 0)
    distance = cv2.distanceTransform(selection, cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
    fade = np.clip((distance - 1) / radius, 0, 1)
    source_weight = fade * fade * (3 - 2 * fade)

    # Recover smooth matching background between letters as well. The
    # contrast gate keeps this wider blend away from outlines and line art.
    texture_kernel = np.ones((5, 5), np.uint8)
    smooth_source = cv2.GaussianBlur(cv2.cvtColor(source, cv2.COLOR_BGR2GRAY), (3, 3), 0.65)
    smooth_target = cv2.GaussianBlur(target_gray, (3, 3), 0.65)
    source_contrast = cv2.dilate(smooth_source, texture_kernel) - cv2.erode(smooth_source, texture_kernel)
    target_contrast = cv2.dilate(smooth_target, texture_kernel) - cv2.erode(smooth_target, texture_kernel)
    stable = (
        common & (source_contrast < 25) & (target_contrast < 25)
        & (residual < 11) & (fine_error < 17) & (raw_error < 28)
        & (absolute_error < 35)
    )
    support = cv2.distanceTransform(stable.astype(np.uint8), cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
    background_weight = np.clip((support - 1) / 3, 0, 1)
    source_weight = np.minimum(source_weight, 1 - background_weight)
    mix = common & (source_weight < 1)
    alpha[mix] = np.rint(255 * source_weight[mix]).astype(np.uint8)
    return alpha
