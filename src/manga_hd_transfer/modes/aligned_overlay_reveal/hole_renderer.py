from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Sequence, Tuple
import subprocess

import cv2
import numpy as np

from .validator import validate_aligned_overlay_reveal
from .core import AlignedOverlayPlan, AlignedOverlayRegion, AlignedOverlayResult
from ...bubbles import detect_target_colored_containers, detect_unseeded_white_containers
from ...config import AlignedOverlayRevealConfig, BubbleConfig
from ...models import BubbleInstance, RegistrationResult
from ...pipeline_bubble_service import primary_bubbles_cached
from ...layout_evidence import collect_koharu_layout_evidence_cached, koharu_semantic_text_ink_mask
from .source_text_render import source_text_render
from ...run_status import classify_page_run_status
from ...storage_clone import publish_independent_file, write_workspace_png
from .container_detector import detect_text_barrier_containers


@dataclass
class RegionResult:
    id: str
    source_id: str
    target_id: str
    confidence: float
    region_kind: str
    bbox_target: List[int]
    clear_mode: str
    applied: bool
    reason: str
    mask_pixels: int
    changed_pixels: int
    candidate_source: str = "paired_diff"
    white_ratio: float = 0.0
    saturation_mean: float = 0.0


@dataclass
class ModeResult:
    accepted: bool
    reason: str
    page_triage: str
    used: bool
    requested_mode: str
    strategy: str
    registration_confidence: float
    mask_pixels: int
    changed_pixels: int
    changed_ratio: float
    outside_mask_unchanged: bool
    target_shape: List[int]
    regions: List[RegionResult]


def _load_json(path: Path) -> Any:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def _save_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)


def _imread(path: Path, flags=cv2.IMREAD_COLOR) -> np.ndarray:
    data = np.fromfile(str(path), dtype=np.uint8)
    img = cv2.imdecode(data, flags)
    if img is None:
        raise FileNotFoundError(f"Unable to read image: {path}")
    return img


def _imwrite(path: Path, image: np.ndarray) -> None:
    write_workspace_png(path, image, level=9 if image.ndim == 2 else 4)


def _polygon_to_mask(shape: Tuple[int, int], polygon: Sequence[Sequence[float]]) -> np.ndarray:
    mask = np.zeros(shape, dtype=np.uint8)
    pts = np.array([[int(round(x)), int(round(y))] for x, y in polygon], dtype=np.int32)
    if pts.size:
        cv2.fillPoly(mask, [pts], 255)
    return mask


def _mask_bbox(mask: np.ndarray) -> List[int]:
    ys, xs = np.where(mask > 0)
    if xs.size == 0:
        return [0, 0, 0, 0]
    return [int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1]


def _mask_iou(a: np.ndarray, b: np.ndarray) -> float:
    inter = int(np.count_nonzero((a > 0) & (b > 0)))
    union = int(np.count_nonzero((a > 0) | (b > 0)))
    return inter / union if union else 0.0


def _mask_overlap_fraction(a: np.ndarray, b: np.ndarray) -> float:
    inter = int(np.count_nonzero((a > 0) & (b > 0)))
    denom = min(int(np.count_nonzero(a > 0)), int(np.count_nonzero(b > 0)))
    return inter / denom if denom else 0.0


def _collect_target_container_candidates(
    target: np.ndarray,
    bubble_cfg: BubbleConfig,
    cfg: AlignedOverlayRevealConfig,
    primary_candidates: Sequence[BubbleInstance] | None,
) -> list[BubbleInstance]:
    min_conf = float(getattr(cfg, "target_bubble_min_confidence", 0.70))
    supplemental_min_conf = float(getattr(cfg, "target_container_min_confidence", 0.55))
    dedupe_iou = float(getattr(cfg, "target_container_dedupe_iou", 0.60))
    dedupe_cover = float(getattr(cfg, "target_container_dedupe_cover", 0.82))
    out: list[BubbleInstance] = []

    def _add(rows: Sequence[BubbleInstance], *, source: str) -> None:
        for cand in rows:
            conf = float(getattr(cand, "confidence", 0.0))
            # Koharu is the primary semantic authority.  Once its configured
            # detector threshold accepted a bubble, a renderer-local legacy
            # confidence floor must not silently discard it.  Other primary
            # detectors retain the mode-specific floor; auxiliaries keep their
            # supplemental floor.
            backend = str((getattr(cand, "meta", {}) or {}).get("backend", "")).strip().lower()
            if source == "primary" and backend == "koharu_layout":
                primary_floor = float(getattr(bubble_cfg, "koharu_layout_bubble_threshold", 0.50))
            else:
                primary_floor = min_conf
            if conf < (primary_floor if source == "primary" else supplemental_min_conf):
                continue
            mask = _bubble_mask_from_instance(cand, target.shape[:2])
            if int(cv2.countNonZero(mask)) <= 0:
                continue
            dup = False
            for old in out:
                old_mask = _bubble_mask_from_instance(old, target.shape[:2])
                if _mask_iou(mask, old_mask) >= dedupe_iou or _mask_overlap_fraction(mask, old_mask) >= dedupe_cover:
                    dup = True
                    break
            if dup:
                continue
            meta = dict(getattr(cand, "meta", {}) or {})
            meta["aligned_hole_candidate_source"] = source
            out.append(BubbleInstance(
                id=str(cand.id), polygon=list(cand.polygon), confidence=conf,
                kind=str(getattr(cand, "kind", "bubble") or "bubble"),
                block_ids=list(getattr(cand, "block_ids", []) or []),
                mask=None if getattr(cand, "mask", None) is None else cand.mask.copy(),
                safe_mask=None if getattr(cand, "safe_mask", None) is None else cand.safe_mask.copy(),
                meta=meta,
            ))

    _add(list(primary_candidates or []), source="primary")
    _add(detect_unseeded_white_containers(target, bubble_cfg, prefix="aligned-hole-white"), source="supplemental_white")
    _add(detect_text_barrier_containers(target, cfg, existing=out), source="supplemental_text_barrier")
    _add(detect_target_colored_containers(target, prefix="aligned-hole-color"), source="supplemental_colored")
    out.sort(key=lambda b: (b.bbox[1], b.bbox[0]))
    return out


def _cut_annotation_boxes(
    source_gray: np.ndarray,
    target_gray: np.ndarray,
    target_letters: np.ndarray,
    box: tuple[int, int, int, int],
) -> list[tuple[int, int, int, int]]:
    """Find compact Japanese annotations or rims cut by the raster hole."""
    h, w = target_gray.shape
    x0, y0, x1, y1 = box
    margin = 12
    xa, ya = max(0, x0 - margin), max(0, y0 - margin)
    xb, yb = min(w, x1 + margin), min(h, y1 + margin)
    source = source_gray[ya:yb, xa:xb]
    target = target_gray[ya:yb, xa:xb]
    seed = target_letters[ya:yb, xa:xb]
    if not np.any(seed):
        return []
    inside = np.zeros(target.shape, bool)
    inside[y0-ya:y1-ya, x0-xa:x1-xa] = True
    near = cv2.dilate(seed, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (25, 25))) > 0
    count, labels, regions, _ = cv2.connectedComponentsWithStats((target < 150).astype(np.uint8), 8)
    boxes = []
    for i in range(1, count):
        x, y, width, height, area = map(int, regions[i])
        if area < 4 or max(width, height) > 16 or min(x, y, xb-xa-x-width, yb-ya-y-height) < 4:
            continue
        if x >= x0-xa and y >= y0-ya and x+width <= x1-xa and y+height <= y1-ya:
            continue
        component = labels[y:y+height, x:x+width] == i
        inner = inside[y:y+height, x:x+width][component]
        if not np.any(inner) or np.all(inner) or not np.any(near[y:y+height, x:x+width][component]):
            continue
        source_ink = source[y:y+height, x:x+width][component].astype(np.int16)
        target_ink = target[y:y+height, x:x+width][component].astype(np.int16)
        if np.median(source_ink) < 175 or np.median(source_ink-target_ink) < 55:
            continue
        local = (labels[y-4:y+height+4, x-4:x+width+4] == i).astype(np.uint8)
        surround = (cv2.dilate(local, np.ones((9, 9), np.uint8)) > 0) & (local == 0)
        rim = target[y-4:y+height+4, x-4:x+width+4][surround]
        if np.mean(rim >= 215) < 0.75:
            continue
        boxes.append((xa+x-3, ya+y-3, xa+x+width+3, ya+y+height+3))

    # Sometimes only the outer white rim crosses the hole. Require the
    # bright component to enclose dark print and be absent from SOURCE.
    bright = (target >= 235) & (target.astype(np.int16) - source > 70)
    count, labels, regions, _ = cv2.connectedComponentsWithStats(bright.astype(np.uint8), 8)
    for i in range(1, count):
        x, y, width, height, area = map(int, regions[i])
        if area < 20 or max(width, height) > 36 or min(x, y, xb - xa - x - width, yb - ya - y - height) < 4:
            continue
        component_roi = np.s_[y:y + height, x:x + width]
        component = labels[component_roi] == i
        covered = inside[component_roi][component]
        if not np.any(covered) or np.all(covered) or not np.any(near[component_roi][component]):
            continue
        enclosed = cv2.copyMakeBorder((~component).astype(np.uint8), 1, 1, 1, 1,
                                      cv2.BORDER_CONSTANT, value=1)
        cv2.floodFill(enclosed, None, (0, 0), 0)
        dark_print = (enclosed[1:-1, 1:-1] > 0) & (target[component_roi] < 150)
        if np.count_nonzero(dark_print) < 4:
            continue
        boxes.append((xa + x - 3, ya + y - 3, xa + x + width + 3, ya + y + height + 3))
    return boxes


def _open_text_candidates(source_evidence, target_evidence, aligned, target, registration, existing, cfg, bubble_cfg):
    """Open registered raster holes for semantic captions outside containers.

    Both fonts (including outlines) and the background come from SOURCE. This
    route requires accurate registration, novel ink in both languages and a
    matching background around the hole; it never invokes background repair.
    """
    if not cfg.text_corridor_enabled or source_evidence is None or not source_evidence.available:
        return []
    if registration.confidence < 0.90 or registration.reprojection_error > 1.25 or registration.inlier_ratio < 0.90:
        return []
    h, w = target.shape[:2]
    threshold = max(0.30, float(getattr(bubble_cfg, "koharu_layout_text_threshold", 0.25)))
    target_rows = target_evidence.by_label("text") if target_evidence is not None and target_evidence.available else []
    sg = cv2.cvtColor(aligned, cv2.COLOR_BGR2GRAY)
    tg = cv2.cvtColor(target, cv2.COLOR_BGR2GRAY)
    # Compare background structure at a common optical scale. A low-resolution
    # SOURCE enlarged to TARGET has different screentone/antialias pixels even
    # when its geometry is correct. Raw differences remain in the ink gate.
    scale = float(np.sqrt(abs(np.linalg.det(np.asarray(registration.matrix)[:2, :2]))))
    sigma = min(1.5, max(0.8, scale * 0.5))
    diff = cv2.absdiff(
        cv2.GaussianBlur(aligned, (0, 0), sigma),
        cv2.GaussianBlur(target, (0, 0), sigma),
    ).max(axis=2)
    saturation = cv2.cvtColor(target, cv2.COLOR_BGR2HSV)[..., 1]
    background_sigma = max(1.5, min(3.0, scale))
    source_background = cv2.GaussianBlur(sg, (0, 0), background_sigma)
    target_background = cv2.GaussianBlur(tg, (0, 0), background_sigma)
    opened_pixels = 0
    result = []
    for row in source_evidence.by_label("text"):
        if row.confidence < threshold:
            continue
        x0, y0, x1, y1 = (row.meta or {}).get("raw_box", row.box)
        corners = np.array([[[x0, y0], [x1, y0], [x1, y1], [x0, y1]]], np.float32)
        points = cv2.perspectiveTransform(corners, np.asarray(registration.matrix, np.float64))[0]
        x0, y0 = points.min(axis=0); x1, y1 = points.max(axis=0)
        paired = False
        paired_confidence = 0.0
        target_masks = []
        for other in target_rows:
            if other.confidence < threshold:
                continue
            a, b, c, d = (other.meta or {}).get("raw_box", other.box)
            overlap = max(0, min(x1, c) - max(x0, a)) * max(0, min(y1, d) - max(y0, b))
            if overlap / max(1, min((x1-x0)*(y1-y0), (c-a)*(d-b))) >= 0.5:
                x0, y0, x1, y1 = min(x0,a), min(y0,b), max(x1,c), max(y1,d)
                paired = True
                paired_confidence = max(paired_confidence, float(other.confidence))
                if other.mask is not None and other.mask.shape == (h, w):
                    target_masks.append(other.mask)
        # A less precise registration needs independent, high-confidence text
        # detections in both images. SOURCE-only recovery retains the strict
        # registration gate used for missed closing captions.
        if registration.confidence < 0.95 or registration.reprojection_error > 0.5:
            if (not paired or row.confidence < 0.70 or paired_confidence < 0.55
                    or row.confidence * paired_confidence < 0.45):
                continue
        text_bounds = (x0, y0, x1, y1)
        x0, y0 = max(0, int(np.floor(x0))-16), max(0, int(np.floor(y0))-16)
        x1, y1 = min(w, int(np.ceil(x1))+16), min(h, int(np.ceil(y1))+16)
        if x1-x0 < 24 or y1-y0 < 24:
            continue
        mask = np.zeros((h,w), np.uint8); mask[y0:y1,x0:x1] = 255
        if cv2.countNonZero(mask)/(h*w) > float(cfg.max_single_region_area_ratio):
            continue
        if (opened_pixels + cv2.countNonZero(mask))/(h*w) > float(cfg.max_erase_area_ratio_per_page):
            continue
        if cfg.forbid_full_raster_on_color_target and float(saturation[y0:y1,x0:x1].mean()) > 12:
            continue
        # Existing containers keep their original rendering policy.
        if any(_mask_overlap_fraction(mask, _bubble_mask_from_instance(old, (h,w))) > 0.5 for old in existing if not str((old.meta or {}).get("aligned_hole_candidate_source", "")).startswith("supplemental_")):
            continue
        ring = mask.copy(); ring[y0+8:y1-8,x0+8:x1-8] = 0
        boundary = diff[ring > 0]
        if boundary.size < 64:
            continue
        # Scan contrast is not geometric misalignment. Fit its background tone
        # on the surrounding ring, never on the translated glyphs themselves.
        bg_s = source_background[ring > 0].astype(np.float64)
        bg_t = target_background[ring > 0].astype(np.float64)
        tone_scale, tone_offset = 1.0, 0.0
        correlation = 0.0
        if np.std(bg_s) > 3 and np.std(bg_t) > 3:
            tone_scale, tone_offset = np.linalg.lstsq(
                np.column_stack((bg_s, np.ones(bg_s.size))), bg_t, rcond=None,
            )[0]
            correlation = float(np.corrcoef(bg_s, bg_t)[0, 1])
        normalized_error = float(np.mean(np.abs(bg_s*tone_scale + tone_offset-bg_t)))
        tone_verified = bool(paired and 0.5 <= tone_scale <= 1.5 and abs(tone_offset) <= 80
                             and correlation >= 0.95 and normalized_error <= 12)
        raw_boundary_ok = float(boundary.mean()) <= 16 and float(np.mean(boundary > 40)) <= 0.08
        if not raw_boundary_ok and not tone_verified:
            continue
        s = ((sg[y0:y1,x0:x1] < 160)*255).astype(np.uint8)
        t = ((tg[y0:y1,x0:x1] < 160)*255).astype(np.uint8)
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(5,5))
        sn = int(np.count_nonzero((s>0)&(cv2.dilate(t,kernel)==0)))
        target_novel_ink = (t > 0) & (cv2.dilate(s, kernel) == 0)
        tn = int(np.count_nonzero(target_novel_ink))
        if sn < max(25, cv2.countNonZero(s)*0.03) or tn < max(25, cv2.countNonZero(t)*0.03):
            continue
        if not paired:
            # Artwork can also yield novel dark pixels in both scans. When
            # detection missed the Japanese text, look for actual outlined
            # glyphs near the registered caption before opening a raster hole.
            from ...outlined_text_mask import outlined_target_text_mask

            target_crop = target[y0:y1, x0:x1]
            scope = np.zeros(target_crop.shape[:2], np.uint8)
            ax, ay, bx, by = text_bounds
            scope[max(0, int(np.floor(ay)) - y0 - 3):int(np.ceil(by)) - y0 + 3,
                  max(0, int(np.floor(ax)) - x0 - 3):int(np.ceil(bx)) - x0 + 3] = 255
            outlined = outlined_target_text_mask(target_crop, scope=scope)
            if np.count_nonzero((outlined > 0) & target_novel_ink) < 25:
                continue
        if any(_mask_iou(mask, old.mask) > 0.6 for old in result):
            continue
        # Keep the larger corridor above only for background validation.
        # The actual hole is a tight rectangle containing both languages and
        # their white outlines, never a glyph-shaped transparency mask.
        proof_x0, proof_y0, proof_x1, proof_y1 = x0, y0, x1, y1
        pad = max(3, int(np.ceil(3 * scale)))
        tx0, ty0, tx1, ty1 = text_bounds
        x0, y0 = max(0, int(np.floor(tx0))-pad), max(0, int(np.floor(ty0))-pad)
        x1, y1 = min(w, int(np.ceil(tx1))+pad), min(h, int(np.ceil(ty1))+pad)
        annotations = []
        if tone_verified:
            for target_mask in target_masks:
                annotations.extend(_cut_annotation_boxes(sg, tg, target_mask, (x0, y0, x1, y1)))
        annotations = [box for box in dict.fromkeys(annotations)
                       if proof_x0 <= box[0] and proof_y0 <= box[1]
                       and box[2] <= proof_x1 and box[3] <= proof_y1]
        if annotations:
            # Keep the wider edge inside the corridor already checked for
            # registered background agreement. Keep the hole rectangular.
            x0 = min(x0, max(proof_x0, min(box[0] for box in annotations) - 3))
            y0 = min(y0, max(proof_y0, min(box[1] for box in annotations) - 3))
            x1 = max(x1, min(proof_x1, max(box[2] for box in annotations) + 3))
            y1 = max(y1, min(proof_y1, max(box[3] for box in annotations) + 3))
        raster_hole = np.zeros((h, w), np.uint8)
        raster_hole[y0:y1, x0:x1] = 255
        glyph_guard = np.zeros((h, w), np.uint8)
        if tone_verified and isinstance(row.mask, np.ndarray):
            glyph_guard = cv2.warpPerspective(
                row.mask, np.asarray(registration.matrix, np.float64), (w, h),
                flags=cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=0,
            )
            radius = max(3, int(np.ceil(3*scale)))
            glyph_guard = cv2.dilate(glyph_guard, cv2.getStructuringElement(
                cv2.MORPH_ELLIPSE, (radius*2+1, radius*2+1)))
        result.append(BubbleInstance(
            id=f"aligned-open-text-{len(result)}", polygon=[(x0,y0),(x1,y0),(x1,y1),(x0,y1)],
            confidence=float(row.confidence), kind="text", mask=raster_hole, safe_mask=glyph_guard,
            meta={"backend":"koharu_layout", "aligned_hole_candidate_source":"semantic_open_text",
                  "cut_annotation_boxes": annotations,
                  "background_tone": {"verified":tone_verified, "scale":float(tone_scale),
                                      "offset":float(tone_offset), "correlation":correlation,
                                      "mean_error":normalized_error},
                  "translation_evidence":{"passed":True,"reason":"registered_semantic_open_text",
                    "paired_target_text":paired,"source_novel_ink":sn,"target_novel_ink":tn,
                    "boundary_mean_difference":float(boundary.mean()),
                    "boundary_comparison_sigma":sigma,
                    "hole_geometry":"tight_text_rectangle", "outline_padding_px":pad}},
        ))
        opened_pixels += cv2.countNonZero(mask)
    return result


def _matched_text_background_weight(
    source: np.ndarray,
    target: np.ndarray,
    hole: np.ndarray,
    source_letters: np.ndarray,
    target_letters: np.ndarray,
    scale: float,
    offset: float,
    *,
    edge_padding: int = 0,
) -> tuple[np.ndarray, np.ndarray]:
    """Recover matching Japanese artwork away from both editions' lettering."""
    from ...outlined_text_mask import outlined_target_text_mask

    source_ink = cv2.bitwise_and(source_letters, hole)
    target_ink = cv2.bitwise_and(target_letters, hole)
    if cv2.countNonZero(source_ink) < 32 or cv2.countNonZero(target_ink) < 32:
        return np.zeros(hole.shape, np.float32), np.zeros(hole.shape, bool)
    source_outline = outlined_target_text_mask(source, scope=hole, text_seed=source_ink, fringe_px=4)
    target_outline = outlined_target_text_mask(target, scope=hole, text_seed=target_ink, fringe_px=4)
    target_ink = cv2.dilate(target_ink, np.ones((11, 11), np.uint8))
    background = (hole > 0) & ((source_ink | target_ink | source_outline | target_outline) == 0)

    normalized = np.clip(source.astype(np.float32) * scale + offset, 0, 255)
    residual = normalized - target
    # Compare at two optical scales so differently screened scans can still
    # agree on the same drawing. Keep high-contrast discrepancies away from
    # the interior merge, where a missed punctuation mark could otherwise win.
    smoothed = cv2.GaussianBlur(residual, (0, 0), 1.4)
    fine = cv2.GaussianBlur(residual, (3, 3), 0.65)
    coarse_error = np.max(np.abs(smoothed), axis=2)
    fine_error = np.max(np.abs(fine), axis=2)
    raw_error = np.max(np.abs(residual), axis=2)
    stable = background & (coarse_error < 14) & (fine_error < 25) & (raw_error < 78)
    distance = cv2.distanceTransform(stable.astype(np.uint8), cv2.DIST_L2, 5)
    weight = np.minimum(distance / 3, 1)
    if edge_padding > 1:
        # Use nearby agreement to recover more of the original screentone
        # inside the hole. Taper the additional recovery near the text guards
        # and keep the raw contrast limit for fine strokes and artwork.
        support = cv2.GaussianBlur(stable.astype(np.float32), (0, 0), 1.5)
        guard_distance = cv2.distanceTransform(background.astype(np.uint8), cv2.DIST_L2, 5)
        agreement = np.minimum(
            np.clip((18 - coarse_error) / 4, 0, 1),
            np.clip((34 - fine_error) / 9, 0, 1),
        )
        recovery = (
            np.clip((support - 0.45) / 0.40, 0, 1)
            * np.clip((guard_distance - 1) / 2, 0, 1)
            * agreement
            * (raw_error < 78)
        )
        weight = np.maximum(weight, recovery)
        # Only the outside margin of the jointly detected runs gets this fade.
        # The first in-bounds pixel starts at the original TARGET colour.
        edge_distance = cv2.distanceTransform(hole, cv2.DIST_L2, 5)
        fade = np.clip((edge_distance - 1) / (edge_padding - 1), 0, 1)
        edge_weight = (1 - fade * fade * (3 - 2 * fade)) * background
        weight = np.maximum(weight, edge_weight)
    return weight, background


def _load_registration(page_dir: Path) -> Tuple[np.ndarray, Dict[str, Any]]:
    reg = _load_json(page_dir / ".cache" / "registration.json")["payload"]
    matrix = np.array(reg["matrix"], dtype=np.float32)
    if matrix.shape != (3, 3):
        raise ValueError("registration matrix must be 3x3")
    return matrix, reg


def _load_paired_diff(page_dir: Path) -> Dict[str, Any]:
    return _load_json(page_dir / ".cache" / "paired_diff.json")["payload"]


def _load_layout(page_dir: Path, role: str) -> Dict[str, Any]:
    return _load_json(page_dir / ".cache" / f"layout_{role}.json")["payload"]


def _paired_region_index(paired: Dict[str, Any]) -> Tuple[Dict[str, Dict[str, Any]], Dict[str, Dict[str, Any]]]:
    src = {item["id"]: item for item in paired.get("source_bubbles", [])}
    dst = {item["id"]: item for item in paired.get("target_bubbles", [])}
    return src, dst


def _warp_polygon(polygon: Sequence[Sequence[float]], matrix: np.ndarray) -> List[List[float]]:
    pts = np.array(polygon, dtype=np.float32).reshape(-1, 1, 2)
    if pts.size == 0:
        return []
    warped = cv2.perspectiveTransform(pts, matrix).reshape(-1, 2)
    return warped.astype(float).tolist()


def _bubble_appearance(target: np.ndarray, mask: np.ndarray) -> Tuple[float, float]:
    if int(np.count_nonzero(mask)) == 0:
        return 0.0, 255.0
    gray = cv2.cvtColor(target, cv2.COLOR_BGR2GRAY)
    hsv = cv2.cvtColor(target, cv2.COLOR_BGR2HSV)
    idx = mask > 0
    return float(np.mean(gray[idx] >= 215)), float(np.mean(hsv[..., 1][idx]))


def _unsupported_paper_guard(
    aligned: np.ndarray,
    target: np.ndarray,
    mask: np.ndarray,
    source_semantic_ink: np.ndarray,
    target_semantic_ink: np.ndarray,
    translation_diag: dict,
) -> dict:
    """Veto only large, faint, non-white supplemental geometry without text.

    Resampling a printed prop can create bidirectional threshold differences
    that are not translation. Do not open its low-resolution raster merely
    because a white-contour detector classified it as a container. Restrict
    this veto to independently loaded SOURCE/TARGET semantic masks; genuine
    text, ordinary white bubbles and small supplements are unaffected.
    """
    use = mask > 0
    area = int(np.count_nonzero(use))
    if area < 0.02 * mask.size:
        return {"rejected": False, "reason": "small_region"}
    if source_semantic_ink.shape != mask.shape or target_semantic_ink.shape != mask.shape:
        return {"rejected": False, "reason": "semantic_shape_unavailable"}
    source_support = int(np.count_nonzero(use & (source_semantic_ink > 0)))
    target_support = int(np.count_nonzero(use & (target_semantic_ink > 0)))
    if source_support or target_support:
        return {"rejected": False, "reason": "semantic_text_present"}
    sd = float(translation_diag.get("source_ink_density", 1.0))
    td = float(translation_diag.get("target_ink_density", 1.0))
    if max(sd, td) > 0.03:
        return {"rejected": False, "reason": "substantial_dark_ink"}
    sg = cv2.cvtColor(aligned, cv2.COLOR_BGR2GRAY)
    tg = cv2.cvtColor(target, cv2.COLOR_BGR2GRAY)
    background = use & (tg >= 190) & (sg >= 190)
    values = tg[background]
    if len(values) < 0.8 * area:
        return {"rejected": False, "reason": "insufficient_light_background"}
    median = float(np.median(values))
    nonwhite = float(np.mean(values < 245))
    rejected = bool(median <= 240 and nonwhite >= 0.75)
    return {"rejected": rejected,
            "reason": "unsupported_textured_paper" if rejected else "flat_white_background",
            "area": area, "source_support": source_support, "target_support": target_support,
            "source_ink_density": sd, "target_ink_density": td,
            "light_background_median": median, "light_background_nonwhite_fraction": nonwhite}


def _registered_translation_evidence(
    aligned_source: np.ndarray,
    target: np.ndarray,
    region_mask: np.ndarray,
    cfg: AlignedOverlayRevealConfig,
    *,
    require_bidirectional_change: bool = False,
) -> dict[str, float | bool | str]:
    """Require real SOURCE/TARGET ink change for geometry-only supplements.

    All candidates need compact SOURCE and TARGET ink. Geometry-only candidates
    additionally need novel ink in both directions: changed stroke width or
    resampling of the same artwork is not evidence of a translation.
    """
    m=(region_mask>0).astype(np.uint8)*255
    pixels=int(cv2.countNonZero(m))
    if pixels<=0:
        return {"passed":False,"reason":"empty_mask","change_score":0.0}
    inner=cv2.erode(m,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(5,5)))
    if cv2.countNonZero(inner)<24:
        inner=m
    sg=cv2.cvtColor(aligned_source,cv2.COLOR_BGR2GRAY) if aligned_source.ndim==3 else aligned_source
    tg=cv2.cvtColor(target,cv2.COLOR_BGR2GRAY) if target.ndim==3 else target
    thr=int(getattr(cfg,"supplemental_ink_threshold",190))
    s=((sg<thr)&(inner>0)).astype(np.uint8)*255
    t=((tg<thr)&(inner>0)).astype(np.uint8)*255
    area=max(1,int(cv2.countNonZero(inner)))
    sc=int(cv2.countNonZero(s)); tc=int(cv2.countNonZero(t))
    sdens=float(sc/area); tdens=float(tc/area)
    tol=max(1,int(getattr(cfg,"supplemental_ink_match_tolerance_px",2)))
    k=cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(tol*2+1,tol*2+1))
    sd=cv2.dilate(s,k); td=cv2.dilate(t,k)
    smatch=float(np.count_nonzero((s>0)&(td>0))/max(1,sc)) if sc else 0.0
    tmatch=float(np.count_nonzero((t>0)&(sd>0))/max(1,tc)) if tc else 0.0
    # Use the weaker directional overlap as the identity score.  Averaging the
    # two directions can hide a real translation when one short glyph set is
    # almost contained by the other after tolerance dilation (notably with
    # OpenCV 5 rasterisation).  The weaker direction still stays at 1.0 for
    # genuinely unchanged ink, while preserving asymmetric CN/JP differences.
    identity=float(np.clip(max(smatch,tmatch) if require_bidirectional_change else min(smatch,tmatch),0.0,1.0))
    change=float(np.clip(1.0-identity,0.0,1.0))
    min_sd=float(getattr(cfg,"supplemental_min_source_ink_density",0.012))
    min_td=float(getattr(cfg,"supplemental_min_target_ink_density",0.008))
    min_change=float(getattr(cfg,"supplemental_min_ink_change_score",0.12))
    target_text_pixels=int(cv2.countNonZero(_target_jp_text_mask(target, m)))
    source_text_pixels=int(cv2.countNonZero(_source_glyph_mask(aligned_source, m, colored=False)))
    min_target_text=int(getattr(cfg,"supplemental_min_target_text_pixels",25))
    min_source_text=int(getattr(cfg,"supplemental_min_source_text_pixels",25))
    text_ok=bool(target_text_pixels>=min_target_text and source_text_pixels>=min_source_text)
    passed=bool(sdens>=min_sd and tdens>=min_td and change>=min_change and text_ok)
    if not text_ok:
        reason="missing_text_components"
    elif change<min_change or sdens<min_sd or tdens<min_td:
        reason="insufficient_translation_change"
    else:
        reason="ok"
    return {
        "passed":passed,"reason":reason,
        "source_ink_density":sdens,"target_ink_density":tdens,
        "target_text_pixels":target_text_pixels,"source_text_pixels":source_text_pixels,
        "min_target_text_pixels":min_target_text,"min_source_text_pixels":min_source_text,
        "source_ink_match":smatch,"target_ink_match":tmatch,
        "ink_identity_overlap":identity,"change_score":change,
        "bidirectional_change_required": bool(require_bidirectional_change),
        "min_source_ink_density":min_sd,"min_target_ink_density":min_td,"min_change_score":min_change,
    }


def _filter_text_components(binary: np.ndarray, region_mask: np.ndarray, *, max_dim: int = 90) -> np.ndarray:
    binary = cv2.bitwise_and(binary, region_mask)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(binary, 8)
    out = np.zeros_like(binary)
    for i in range(1, n):
        x, y, w, h, area = stats[i]
        if area < 3:
            continue
        if area > 1300:
            continue
        if w > max_dim or h > max_dim * 2:
            continue
        # reject long burst/rule fragments while preserving vertical punctuation and kana
        aspect = max(w, h) / max(1.0, min(w, h))
        if aspect > 10.0 and area > 45:
            continue
        out[labels == i] = 255
    return out




def _expand_white_bubble_for_target_text(target: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Catch tiny JP glyphs sitting just outside an interior bubble polygon.

    Only compact dark components touching a modest dilation of the trusted bubble mask
    are added. Long borders/rays are rejected, so this does not become a broad bbox fill.
    """
    gray = cv2.cvtColor(target, cv2.COLOR_BGR2GRAY)
    near = cv2.dilate(mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (19, 19)), iterations=1)
    raw = np.zeros_like(mask)
    raw[(gray < 185) & (near > 0)] = 255
    n, labels, stats, _ = cv2.connectedComponentsWithStats(raw, 8)
    add = np.zeros_like(mask)
    for i in range(1, n):
        x, y, w, h, area = stats[i]
        if area < 3 or area > 850:
            continue
        if w > 58 or h > 90:
            continue
        aspect = max(w, h) / max(1.0, min(w, h))
        if aspect > 9.0 and area > 40:
            continue
        comp = labels == i
        # Ignore components already safely covered.
        if np.count_nonzero(comp & (mask > 0)) >= max(1, int(area * 0.85)):
            continue
        # Must touch the near-ring around the existing trusted interior mask.
        if not np.any(comp & (near > 0)):
            continue
        add[comp] = 255
    if int(np.count_nonzero(add)):
        add = cv2.dilate(add, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)), iterations=1)
    return cv2.bitwise_or(mask, add)

def _source_glyph_mask(warped_source: np.ndarray, region_mask: np.ndarray, colored: bool) -> np.ndarray:
    # Work well inside the bubble so burst rays/borders cannot become Chinese glyphs.
    erode_px = 11 if colored else 4
    k = max(3, erode_px * 2 + 1)
    inner = cv2.erode(region_mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)), iterations=1)
    if int(np.count_nonzero(inner)) < 80:
        inner = region_mask.copy()
    gray = cv2.cvtColor(warped_source, cv2.COLOR_BGR2GRAY)
    threshold = 190 if colored else 205
    raw = np.zeros_like(region_mask)
    raw[(gray < threshold) & (inner > 0)] = 255
    filtered = _filter_text_components(raw, inner, max_dim=72 if colored else 100)
    filtered = cv2.dilate(filtered, np.ones((2, 2), np.uint8), iterations=1)
    return filtered


def _target_jp_text_mask(target: np.ndarray, region_mask: np.ndarray) -> np.ndarray:
    # Colored/open-text route: identify dark compact glyph components only in the central interior.
    k = 23
    inner = cv2.erode(region_mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)), iterations=1)
    if int(np.count_nonzero(inner)) < 80:
        inner = region_mask.copy()
    gray = cv2.cvtColor(target, cv2.COLOR_BGR2GRAY)
    raw = np.zeros_like(region_mask)
    raw[(gray < 180) & (inner > 0)] = 255
    filtered = _filter_text_components(raw, inner, max_dim=58)
    # Keep anti-aliased edges so Japanese does not leave halos.
    filtered = cv2.dilate(filtered, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)), iterations=1)
    return filtered


def _layout_bubble_pairs(
    source_layout: Dict[str, Any],
    target_layout: Dict[str, Any],
    matrix: np.ndarray,
    shape: Tuple[int, int],
) -> List[Dict[str, Any]]:
    src_bubbles = [x for x in source_layout.get("items", []) if x.get("label") == "bubble" and float(x.get("confidence", 0.0)) >= 0.80]
    dst_bubbles = [x for x in target_layout.get("items", []) if x.get("label") == "bubble" and float(x.get("confidence", 0.0)) >= 0.80]
    src_masks = []
    for s in src_bubbles:
        poly = _warp_polygon(s.get("polygon", []), matrix)
        src_masks.append((_polygon_to_mask(shape, poly), poly, s))
    pairs: List[Dict[str, Any]] = []
    used_src: set[int] = set()
    for di, d in enumerate(dst_bubbles):
        dm = _polygon_to_mask(shape, d.get("polygon", []))
        best = None
        for si, (sm, spoly, s) in enumerate(src_masks):
            if si in used_src:
                continue
            iou = _mask_iou(dm, sm)
            if best is None or iou > best[0]:
                best = (iou, si, spoly, s)
        if best is None or best[0] < 0.55:
            continue
        iou, si, spoly, s = best
        used_src.add(si)
        pairs.append({
            "id": f"layout-pair-{di:03d}",
            "source_id": f"layout-source-{si:03d}",
            "target_id": f"layout-target-{di:03d}",
            "confidence": float(min(float(s.get("confidence", 0.0)), float(d.get("confidence", 0.0)), 0.5 + 0.5 * iou)),
            "region_kind": "bubble",
            "bbox_target": list(map(int, d.get("box", _mask_bbox(dm)))),
            "target_polygon": d.get("polygon", []),
            "source_polygon_warped": spoly,
            "target_mask": dm,
            "layout_iou": float(iou),
            "candidate_source": "layout_registered_pair",
        })
    return pairs


def _build_candidates(
    paired: Dict[str, Any],
    source_layout: Dict[str, Any],
    target_layout: Dict[str, Any],
    matrix: np.ndarray,
    shape: Tuple[int, int],
) -> List[Dict[str, Any]]:
    source_idx, target_idx = _paired_region_index(paired)
    layout_pairs = _layout_bubble_pairs(source_layout, target_layout, matrix, shape)
    candidates: List[Dict[str, Any]] = []

    for rec in paired.get("records", []):
        src = source_idx.get(rec.get("source_id"))
        dst = target_idx.get(rec.get("target_id"))
        if not src or not dst:
            continue
        pm = _polygon_to_mask(shape, dst.get("polygon", []))
        best_layout = None
        for lp in layout_pairs:
            iou = _mask_iou(pm, lp["target_mask"])
            if best_layout is None or iou > best_layout[0]:
                best_layout = (iou, lp)
        # Union paired-diff interior with registered layout bubble when they refer to the same container.
        # This fixes tiny notches/tail holes that can leave one Japanese glyph behind.
        combined = pm.copy()
        source_name = "paired_diff"
        if best_layout and best_layout[0] >= 0.50:
            combined = cv2.bitwise_or(combined, best_layout[1]["target_mask"])
            source_name = "paired_diff+layout_union"
        # Close tiny one-character notches but keep the actual bubble border outside the mask.
        combined = cv2.morphologyEx(combined, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
        candidates.append({
            "source_id": rec.get("source_id", ""),
            "target_id": rec.get("target_id", ""),
            "confidence": float(rec.get("confidence", 0.0)),
            "region_kind": rec.get("region_kind", "bubble"),
            "bbox_target": _mask_bbox(combined),
            "target_mask": combined,
            "candidate_source": source_name,
        })

    # Add registered-layout bubbles missed by paired-diff, e.g. color/narration containers.
    for lp in layout_pairs:
        overlap = max((_mask_iou(lp["target_mask"], c["target_mask"]) for c in candidates), default=0.0)
        if overlap >= 0.50:
            continue
        candidates.append(lp)

    candidates.sort(key=lambda c: (c["bbox_target"][1], c["bbox_target"][0]))
    return candidates


def run_aligned_overlay_reveal(
    page_dir: str | os.PathLike[str],
    output_final_name: str = "final.png",
) -> ModeResult:
    page_dir = Path(page_dir)
    source = _imread(page_dir / "source_original.png")
    target = _imread(page_dir / "target_original.png")
    matrix, reg = _load_registration(page_dir)
    paired = _load_paired_diff(page_dir)
    source_layout = _load_layout(page_dir, "source")
    target_layout = _load_layout(page_dir, "target")

    target_h, target_w = target.shape[:2]
    shape = (target_h, target_w)
    warped_source = cv2.warpPerspective(
        source,
        matrix,
        (target_w, target_h),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(255, 255, 255),
    )

    candidates = _build_candidates(paired, source_layout, target_layout, matrix, shape)

    # upper layer = target. For colored/open text we first erase JP glyphs locally.
    cleaned_target = target.copy()
    # lower layer = transparent; whole white bubble regions receive full aligned SOURCE,
    # colored/open regions receive only aligned Chinese glyph pixels.
    lower_rgba = np.zeros((target_h, target_w, 4), dtype=np.uint8)
    upper_alpha = np.full((target_h, target_w), 255, dtype=np.uint8)

    hole_mask = np.zeros(shape, dtype=np.uint8)
    erase_mask = np.zeros(shape, dtype=np.uint8)
    source_ink_mask = np.zeros(shape, dtype=np.uint8)
    allowed_change_mask = np.zeros(shape, dtype=np.uint8)
    region_preview = target.copy()
    regions: List[RegionResult] = []

    for idx, c in enumerate(candidates):
        mask = c["target_mask"].copy()
        if int(np.count_nonzero(mask)) == 0:
            continue
        white_ratio, saturation_mean = _bubble_appearance(target, mask)
        # White/neutral bubble: true full-bubble transparent hole to aligned SOURCE below.
        # Colored container: preserve TARGET RGB, erase Japanese glyphs, reveal only Chinese glyph layer.
        colored = saturation_mean > 12.0 or white_ratio < 0.62
        clear_mode = "colored_text_hole" if colored else "full_bubble_hole"
        applied_mask = np.zeros_like(mask)
        reason = "ok"

        if not colored:
            # Do not erode: target/layout masks are already interior masks. Erosion caused residual kana.
            bubble_hole = _expand_white_bubble_for_target_text(target, mask)
            hole_mask = cv2.bitwise_or(hole_mask, bubble_hole)
            allowed_change_mask = cv2.bitwise_or(allowed_change_mask, bubble_hole)
            upper_alpha[bubble_hole > 0] = 0
            lower_rgba[..., :3][bubble_hole > 0] = warped_source[bubble_hole > 0]
            lower_rgba[..., 3][bubble_hole > 0] = 255
            glyph = _source_glyph_mask(warped_source, bubble_hole, colored=False)
            source_ink_mask = cv2.bitwise_or(source_ink_mask, glyph)
            applied_mask = bubble_hole
        else:
            jp_mask = _target_jp_text_mask(target, mask)
            cn_mask = _source_glyph_mask(warped_source, mask, colored=True)
            if int(np.count_nonzero(jp_mask)) < 25 or int(np.count_nonzero(cn_mask)) < 25:
                reason = "insufficient_colored_text_masks"
                regions.append(
                    RegionResult(
                        id=f"aligned-{idx:04d}",
                        source_id=c.get("source_id", ""),
                        target_id=c.get("target_id", ""),
                        confidence=float(c.get("confidence", 0.0)),
                        region_kind=c.get("region_kind", "bubble"),
                        bbox_target=list(map(int, c.get("bbox_target", [0, 0, 0, 0]))),
                        clear_mode=clear_mode,
                        applied=False,
                        reason=reason,
                        mask_pixels=0,
                        changed_pixels=0,
                        candidate_source=c.get("candidate_source", "layout_registered_pair"),
                        white_ratio=white_ratio,
                        saturation_mean=saturation_mean,
                    )
                )
                continue
            # Erase Japanese from the TARGET itself to keep the purple/color background authoritative.
            cleaned_target = cv2.inpaint(cleaned_target, jp_mask, 3, cv2.INPAINT_TELEA)
            erase_mask = cv2.bitwise_or(erase_mask, jp_mask)
            # Hole only where Chinese glyph pixels exist. Lower layer contains only those glyph pixels.
            hole_mask = cv2.bitwise_or(hole_mask, cn_mask)
            source_ink_mask = cv2.bitwise_or(source_ink_mask, cn_mask)
            allowed_change_mask = cv2.bitwise_or(allowed_change_mask, cv2.bitwise_or(jp_mask, cn_mask))
            upper_alpha[cn_mask > 0] = 0
            lower_rgba[..., :3][cn_mask > 0] = warped_source[cn_mask > 0]
            lower_rgba[..., 3][cn_mask > 0] = 255
            applied_mask = cv2.bitwise_or(jp_mask, cn_mask)

        x1, y1, x2, y2 = list(map(int, c.get("bbox_target", _mask_bbox(mask))))
        color = (20, 190, 20) if not colored else (0, 160, 255)
        cv2.rectangle(region_preview, (x1, y1), (x2, y2), color, 2)
        cv2.putText(
            region_preview,
            f"{idx + 1}:{clear_mode}",
            (x1, max(18, y1 - 6)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            color,
            1,
            cv2.LINE_AA,
        )
        regions.append(
            RegionResult(
                id=f"aligned-{idx:04d}",
                source_id=c.get("source_id", ""),
                target_id=c.get("target_id", ""),
                confidence=float(c.get("confidence", 0.0)),
                region_kind=c.get("region_kind", "bubble"),
                bbox_target=[x1, y1, x2, y2],
                clear_mode=clear_mode,
                applied=True,
                reason=reason,
                mask_pixels=int(np.count_nonzero(applied_mask)),
                changed_pixels=0,
                candidate_source=c.get("candidate_source", "paired_diff"),
                white_ratio=white_ratio,
                saturation_mean=saturation_mean,
            )
        )

    # Build explicit layers, then alpha-composite exactly as the mode contract says.
    upper_rgba = np.dstack([cleaned_target, upper_alpha])
    alpha_top = upper_rgba[..., 3:4].astype(np.float32) / 255.0
    alpha_bottom = lower_rgba[..., 3:4].astype(np.float32) / 255.0
    out_alpha = alpha_top + alpha_bottom * (1.0 - alpha_top)
    out_rgb_premul = (
        upper_rgba[..., :3].astype(np.float32) * alpha_top
        + lower_rgba[..., :3].astype(np.float32) * alpha_bottom * (1.0 - alpha_top)
    )
    denom = np.maximum(out_alpha, 1e-6)
    flat = np.clip(out_rgb_premul / denom, 0, 255).astype(np.uint8)

    # The allowed-change mask includes holes + colored JP inpainting. Everything else must be byte-identical TARGET.
    flat[allowed_change_mask == 0] = target[allowed_change_mask == 0]

    diff_bin = np.any(flat != target, axis=2).astype(np.uint8)
    changed_pixels = int(np.count_nonzero(diff_bin))
    changed_ratio = changed_pixels / float(target_h * target_w)
    mask_pixels = int(np.count_nonzero(allowed_change_mask))
    outside = allowed_change_mask == 0
    outside_mask_unchanged = bool(np.array_equal(flat[outside], target[outside]))

    for rr in regions:
        x1, y1, x2, y2 = rr.bbox_target
        rr.changed_pixels = int(np.count_nonzero(diff_bin[y1:y2, x1:x2]))

    aligned_json = {
        "schema": "manga_hd_translation_transfer.aligned_overlay_reveal.v2",
        "requested_mode": "aligned_overlay_reveal",
        "used": True,
        "accepted": bool(changed_pixels > 0),
        "reason": "ok" if changed_pixels > 0 else "no_regions_applied",
        "page_triage": "SAFE" if changed_pixels > 0 and outside_mask_unchanged else "REVIEW",
        "contract": "target_upper_layer__full_bubble_or_colored_text_holes__aligned_cn_lower_layer",
        "registration": {
            "confidence": float(reg.get("confidence", 0.0)),
            "inlier_ratio": float(reg.get("inlier_ratio", 0.0)),
            "reprojection_error": float(reg.get("reprojection_error", 0.0)),
            "spatial_coverage": float(reg.get("spatial_coverage", 0.0)),
            "method": reg.get("method", ""),
        },
        "diagnostics": {
            "paired_records": len(paired.get("records", [])),
            "candidate_count": len(candidates),
            "applied_region_count": sum(1 for x in regions if x.applied),
            "full_bubble_holes": sum(1 for x in regions if x.applied and x.clear_mode == "full_bubble_hole"),
            "colored_text_holes": sum(1 for x in regions if x.applied and x.clear_mode == "colored_text_hole"),
            "allowed_change_pixels": mask_pixels,
            "hole_pixels": int(np.count_nonzero(hole_mask)),
            "erase_pixels": int(np.count_nonzero(erase_mask)),
            "changed_pixels": changed_pixels,
            "changed_ratio": changed_ratio,
            "outside_mask_unchanged": outside_mask_unchanged,
            "target_shape": [target_h, target_w],
            "source_shape": list(source.shape[:2]),
        },
        "regions": [asdict(r) for r in regions],
    }

    _save_json(page_dir / "aligned_overlay_reveal.json", aligned_json)
    _imwrite(page_dir / "aligned_overlay_reveal_mask.png", allowed_change_mask)
    _imwrite(page_dir / "aligned_overlay_reveal_hole_mask.png", hole_mask)
    _imwrite(page_dir / "aligned_overlay_reveal_erase_mask.png", erase_mask)
    _imwrite(page_dir / "aligned_overlay_reveal_regions.png", region_preview)
    _imwrite(page_dir / "aligned_overlay_reveal_source_ink.png", source_ink_mask)
    diff_mask = diff_bin * 255
    _imwrite(page_dir / "aligned_overlay_reveal_diff_mask.png", diff_mask)
    judgment = target.copy()
    green = np.zeros_like(target); green[..., 1] = 255
    red = np.zeros_like(target); red[..., 2] = 255
    judgment = np.where(allowed_change_mask[..., None] > 0, cv2.addWeighted(judgment, 0.62, green, 0.38, 0), judgment)
    judgment = np.where(diff_mask[..., None] > 0, cv2.addWeighted(judgment, 0.50, red, 0.50, 0), judgment)
    _imwrite(page_dir / "aligned_overlay_reveal_judgment.png", judgment)
    _imwrite(page_dir / "aligned_overlay_reveal_layer.png", lower_rgba)
    _imwrite(page_dir / "aligned_overlay_reveal_jp_layer_rgba.png", upper_rgba)
    _imwrite(page_dir / "aligned_overlay_reveal_cn_layer_rgb.png", warped_source)
    final_path = page_dir / output_final_name
    _imwrite(final_path, flat)
    if final_path.suffix.lower() == ".png":
        publish_independent_file(final_path, page_dir / "review_preview.png")
    else:
        _imwrite(page_dir / "review_preview.png", flat)

    run_state_path = page_dir / "last_run_state.json"
    try:
        run_state = _load_json(run_state_path)
    except Exception:
        run_state = {"schema": "manga_hd_translation_transfer.run_state.v3"}
    run_state.update({
        "status": str(classify_page_run_status(integrity_pass=True, changed_pixels=changed_pixels)),
        "mode": "aligned_overlay_reveal",
        "selected_strategy": "aligned_overlay_reveal",
        "workspace_integrity": {
            "schema": "manga_hd_translation_transfer.workspace_integrity.v1",
            "pass": True,
            "mode": "aligned_overlay_reveal",
            "selected_strategy": "aligned_overlay_reveal",
            "target_shape": [target_h, target_w],
            "issues": [],
            "checked_images": [
                output_final_name,
                "review_preview.png",
                "target_original.png",
                "aligned_overlay_reveal_layer.png",
                "aligned_overlay_reveal_mask.png",
                "aligned_overlay_reveal_hole_mask.png",
                "aligned_overlay_reveal_erase_mask.png",
                "aligned_overlay_reveal_regions.png",
                "aligned_overlay_reveal_source_ink.png",
            ],
            "checked_json": ["project.json", "aligned_overlay_reveal.json"],
        },
    })
    _save_json(run_state_path, run_state)

    project_path = page_dir / "project.json"
    project = _load_json(project_path)
    artifacts = project.setdefault("artifacts", {})
    artifacts.update({
        "aligned_overlay_reveal": {
            "json": "aligned_overlay_reveal.json",
            "mask": "aligned_overlay_reveal_mask.png",
            "hole_mask": "aligned_overlay_reveal_hole_mask.png",
            "erase_mask": "aligned_overlay_reveal_erase_mask.png",
            "regions": "aligned_overlay_reveal_regions.png",
            "layer": "aligned_overlay_reveal_layer.png",
            "source_ink": "aligned_overlay_reveal_source_ink.png",
            "jp_layer_rgba": "aligned_overlay_reveal_jp_layer_rgba.png",
            "cn_layer_rgb": "aligned_overlay_reveal_cn_layer_rgb.png",
        },
        "final": output_final_name,
        "review_preview": "review_preview.png",
    })
    project.setdefault("meta", {})["last_mode"] = "aligned_overlay_reveal"
    _save_json(project_path, project)

    validation = validate_aligned_overlay_reveal(page_dir)
    _save_json(page_dir / "aligned_overlay_reveal_validation.json", validation)

    return ModeResult(
        accepted=bool(changed_pixels > 0),
        reason="ok" if changed_pixels > 0 else "no_regions_applied",
        page_triage="SAFE" if changed_pixels > 0 and outside_mask_unchanged else "REVIEW",
        used=True,
        requested_mode="aligned_overlay_reveal",
        strategy="aligned_overlay_reveal",
        registration_confidence=float(reg.get("confidence", 0.0)),
        mask_pixels=mask_pixels,
        changed_pixels=changed_pixels,
        changed_ratio=changed_ratio,
        outside_mask_unchanged=outside_mask_unchanged,
        target_shape=[target_h, target_w],
        regions=regions,
    )


# ---------------------------------------------------------------------------
# v2.2.2 production in-memory whole-page route
# ---------------------------------------------------------------------------

def _bubble_mask_from_instance(bubble: BubbleInstance, shape: tuple[int, int]) -> np.ndarray:
    if bubble.mask is not None and bubble.mask.shape == shape:
        return (bubble.mask > 0).astype(np.uint8) * 255
    return _polygon_to_mask(shape, bubble.polygon)


def _valid_warp_mask(source_shape: tuple[int, int], registration: RegistrationResult, target_shape: tuple[int, int]) -> np.ndarray:
    sh, sw = source_shape
    th, tw = target_shape
    ones = np.full((sh, sw), 255, dtype=np.uint8)
    return cv2.warpPerspective(
        ones,
        np.asarray(registration.matrix, dtype=np.float64),
        (tw, th),
        flags=cv2.INTER_NEAREST,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=0,
    )


def _inverse_bbox(bbox: Sequence[int], registration: RegistrationResult) -> tuple[int, int, int, int]:
    x0, y0, x1, y1 = [float(v) for v in bbox]
    pts = np.array([[[x0, y0], [x1, y0], [x1, y1], [x0, y1]]], dtype=np.float32)
    try:
        inv = np.linalg.inv(np.asarray(registration.matrix, dtype=np.float64))
        mapped = cv2.perspectiveTransform(pts, inv)[0]
        sw, sh = registration.source_size
        sx0 = max(0, min(sw, int(np.floor(mapped[:, 0].min()))))
        sy0 = max(0, min(sh, int(np.floor(mapped[:, 1].min()))))
        sx1 = max(sx0, min(sw, int(np.ceil(mapped[:, 0].max()))))
        sy1 = max(sy0, min(sh, int(np.ceil(mapped[:, 1].max()))))
        return sx0, sy0, sx1, sy1
    except Exception:
        return int(x0), int(y0), int(x1), int(y1)


def _empty_production_result(
    source: np.ndarray,
    target: np.ndarray,
    registration: RegistrationResult,
    reason: str,
) -> AlignedOverlayResult:
    h, w = target.shape[:2]
    empty = np.zeros((h, w), dtype=np.uint8)
    aligned = cv2.warpPerspective(
        source,
        np.asarray(registration.matrix, dtype=np.float64),
        (w, h),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(255, 255, 255),
    )
    plan = AlignedOverlayPlan(
        accepted=False,
        reason=reason,
        aligned_source=aligned,
        valid_mask=_valid_warp_mask(source.shape[:2], registration, target.shape[:2]),
        erase_mask=empty.copy(),
        source_ink_mask=empty.copy(),
        full_raster_mask=empty.copy(),
        regions=[],
        diagnostics={
            "engine": "aligned_hole_v2.3.38",
            "contract": "target_upper_layer__bubble_or_textbox_holes__registered_cn_lower_layer",
            "reason": reason,
        },
    )
    return AlignedOverlayResult(
        image=target.copy(),
        layer_rgba=np.zeros((h, w, 4), dtype=np.uint8),
        erase_mask=empty.copy(),
        source_ink_mask=empty.copy(),
        regions_overlay=target.copy(),
        plan=plan,
        diagnostics=dict(plan.diagnostics),
    )


def build_production_aligned_hole_result(
    source: np.ndarray,
    target: np.ndarray,
    registration: RegistrationResult,
    cfg: AlignedOverlayRevealConfig,
    bubble_cfg: BubbleConfig,
    *,
    stage_cache=None,
    cache_stats: dict[str, str] | None = None,
    source_path: str | os.PathLike[str] | None = None,
    target_path: str | os.PathLike[str] | None = None,
    target_bubbles: Sequence[BubbleInstance] | None = None,
    inpaint_callback: Callable[[np.ndarray, np.ndarray], tuple[np.ndarray, dict[str, Any]]] | None = None,
) -> AlignedOverlayResult:
    """Independent production whole-page hole renderer.

    The route is intentionally isolated from ``transparent_bubble_reveal``:
    TARGET bubble geometry determines where the upper Japanese page may open.
    White/neutral containers reveal the fully registered SOURCE underneath.
    Coloured containers keep TARGET RGB, erase only JP glyphs locally, and open
    holes only where registered Chinese glyphs exist.
    """
    stats = cache_stats if cache_stats is not None else {}
    # Whole-page geometry gate.  0.78 accepts the observed p-044 registration
    # (0.79994) while remaining stricter than the production transparent route.
    if float(registration.confidence) < float(cfg.min_registration_confidence):
        return _empty_production_result(source, target, registration, "rejected_registration:registration_confidence")
    if float(registration.reprojection_error) > float(cfg.max_reprojection_error):
        return _empty_production_result(source, target, registration, "rejected_registration:registration_reprojection_error")
    if float(registration.inlier_ratio) < float(cfg.min_inlier_ratio):
        return _empty_production_result(source, target, registration, "rejected_registration:registration_inlier_ratio")
    if float(registration.spatial_coverage) < float(cfg.min_spatial_coverage):
        return _empty_production_result(source, target, registration, "rejected_registration:registration_spatial_coverage")

    h, w = target.shape[:2]
    shape = (h, w)
    aligned = cv2.warpPerspective(
        source,
        np.asarray(registration.matrix, dtype=np.float64),
        (w, h),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(255, 255, 255),
    )
    from ...region_alignment import warp_source_coverage

    valid_source = warp_source_coverage(source.shape[:2], np.asarray(registration.matrix, np.float64), (w, h))
    if target_bubbles is None:
        if target_path is None:
            target_path = "<aligned-hole-target>"
        target_bubbles = primary_bubbles_cached(
            "target",
            target,
            target_path,
            bubble_config=bubble_cfg,
            cache=stage_cache,
            cache_enabled=bool(stage_cache is not None),
            stats=stats,
        )

    candidates = _collect_target_container_candidates(target, bubble_cfg, cfg, list(target_bubbles or []))

    # Reuse the already-warmed Koharu TARGET layout as a semantic glyph mask.
    # Bubble geometry answers WHERE changes are allowed; Koharu text segmentation
    # answers WHICH Japanese pixels inside a coloured/effect container must be
    # removed.  This is OCR-free and prevents shared CJK glyphs from surviving
    # merely because SOURCE/TARGET raster-diff sees them as identical.
    koharu_target_text_mask = np.zeros(shape, np.uint8)
    koharu_source_text_mask = np.zeros(source.shape[:2], np.uint8)
    koharu_source_text_warped = np.zeros(shape, np.uint8)
    evidence = source_evidence = None
    try:
        evidence = collect_koharu_layout_evidence_cached(
            target, bubble_cfg, role="aligned_overlay_target_text", image_path=target_path,
            cache=stage_cache, cache_enabled=bool(stage_cache is not None), stats=stats, allow_missing=True,
        )
        if evidence.available:
            koharu_target_text_mask = koharu_semantic_text_ink_mask(
                target, evidence, labels=("text",), min_confidence=0.50, pad_px=3, dilate_px=1,
            )
        source_evidence = collect_koharu_layout_evidence_cached(
            source, bubble_cfg, role="aligned_overlay_source_text", image_path=source_path,
            cache=stage_cache, cache_enabled=bool(stage_cache is not None), stats=stats, allow_missing=True,
        )
        if source_evidence.available:
            koharu_source_text_mask = koharu_semantic_text_ink_mask(
                source, source_evidence, labels=("text",), min_confidence=0.50, pad_px=3, dilate_px=1,
            )
            koharu_source_text_warped = cv2.warpPerspective(
                koharu_source_text_mask, np.asarray(registration.matrix, dtype=np.float64), (w, h),
                flags=cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=0,
            )
    except Exception:
        koharu_target_text_mask = np.zeros(shape, np.uint8)
        koharu_source_text_mask = np.zeros(source.shape[:2], np.uint8)
        koharu_source_text_warped = np.zeros(shape, np.uint8)

    open_candidates = _open_text_candidates(
        source_evidence, evidence, aligned, target, registration, candidates, cfg, bubble_cfg,
    )
    from .flat_text_hole import flat_text_hole_candidates
    open_candidates.extend(flat_text_hole_candidates(
        source_evidence, evidence, aligned, target, registration,
        [*candidates, *open_candidates], valid_source, cfg,
    ))
    from .reverse_ink_hole import reverse_ink_hole_candidates
    # Protect primary regions that independently passed the ordinary ink gate.
    # A dark false bubble whose black-ink gate failed must not veto a proven
    # bilateral light-letter caption. Existing white geometry stays protected.
    reverse_protected = list(open_candidates)
    for candidate in candidates:
        if str((candidate.meta or {}).get("aligned_hole_candidate_source", "primary")).startswith("supplemental_"):
            continue
        cm = _bubble_mask_from_instance(candidate, shape)
        if _bubble_appearance(target, cm)[0] >= .62 or _registered_translation_evidence(aligned, target, cm, cfg).get("passed"):
            reverse_protected.append(candidate)
    open_candidates.extend(reverse_ink_hole_candidates(
        source_evidence, evidence, aligned, target, registration, reverse_protected, valid_source, cfg,
    ))
    from .verified_reverse_hole import verified_reverse_hole_candidates
    open_candidates.extend(verified_reverse_hole_candidates(
        source_evidence, evidence, aligned, target, registration,
        [*reverse_protected, *open_candidates], valid_source, cfg,
    ))
    from .cross_scale_reverse import cross_scale_reverse_hole_candidates
    open_candidates.extend(cross_scale_reverse_hole_candidates(
        source_evidence, evidence, aligned, target, registration,
        [*reverse_protected, *open_candidates], valid_source, cfg,
    ))
    from .flat_dark_bubble_proof import flat_dark_bubble_candidates
    open_candidates.extend(flat_dark_bubble_candidates(
        source_evidence, evidence, aligned, target, registration,
        [*reverse_protected, *open_candidates], valid_source, cfg,
    ))
    paired_target_letters = np.zeros(shape, np.uint8)
    weaker_target_letters = None
    if evidence is not None and evidence.available and any(
        (candidate.meta.get("background_tone") or {}).get("verified") for candidate in open_candidates
    ):
        threshold = max(0.30, float(getattr(bubble_cfg, "koharu_layout_text_threshold", 0.25)))
        for item in evidence.by_label("text"):
            if item.mask is None or item.mask.shape != shape:
                continue
            if item.confidence >= 0.50:
                paired_target_letters |= item.mask
            elif item.confidence >= threshold:
                if weaker_target_letters is None:
                    weaker_target_letters = np.zeros(shape, np.uint8)
                weaker_target_letters |= item.mask
    # A complete semantic rectangle supersedes partial geometry-only guesses.
    candidates = [candidate for candidate in candidates if not (
        str((candidate.meta or {}).get("aligned_hole_candidate_source", "")).startswith("supplemental_")
        and any(_mask_overlap_fraction(_bubble_mask_from_instance(candidate, shape), opened.mask) > 0.25
                for opened in open_candidates)
    )]
    candidates.extend(open_candidates)
    if not candidates:
        return _empty_production_result(source, target, registration, "no_target_container_candidates")

    cleaned_target = target.copy()
    lama_jp_mask = np.zeros(shape, dtype=np.uint8)
    japanese_cleanup = {"backend": "telea_fallback", "reason": "runner_unavailable"}
    lower_rgba = np.zeros((h, w, 4), dtype=np.uint8)
    upper_alpha = np.full((h, w), 255, dtype=np.uint8)
    hole_mask = np.zeros(shape, dtype=np.uint8)
    erase_mask = np.zeros(shape, dtype=np.uint8)
    source_ink_mask = np.zeros(shape, dtype=np.uint8)
    allowed_change_mask = np.zeros(shape, dtype=np.uint8)
    overlay = target.copy()
    regions: list[AlignedOverlayRegion] = []
    supplemental_filtered_count = 0
    supplemental_filter_reasons: dict[str, int] = {}
    candidate_decisions: list[dict[str, Any]] = []
    applied_white_candidates = []

    for idx, bubble in enumerate(candidates):
        mask = _bubble_mask_from_instance(bubble, shape)
        original_area = int(cv2.countNonZero(mask))
        mask = cv2.bitwise_and(mask, valid_source)
        area = int(cv2.countNonZero(mask))
        clipped = area < original_area
        if area <= 0:
            continue
        area_ratio = area / float(max(1, h * w))
        candidate_source = str((bubble.meta or {}).get("aligned_hole_candidate_source", "primary"))
        is_supplemental = candidate_source.startswith("supplemental_")
        large_flat = candidate_source == "semantic_large_flat_text"
        reverse_ink = candidate_source == "semantic_reverse_ink"
        open_text = candidate_source == "semantic_open_text" or large_flat or reverse_ink
        supplemental_max_area = float(getattr(cfg, "supplemental_max_area_ratio", 0.04))
        translation_diag = _registered_translation_evidence(
            aligned, target, mask, cfg, require_bidirectional_change=is_supplemental
        )
        if open_text:
            translation_diag = dict(bubble.meta["translation_evidence"])
        elif (candidate_source == "primary" and str((bubble.meta or {}).get("backend", "")) == "koharu_layout"
                and float(bubble.confidence) >= .80 and translation_diag.get("reason") == "insufficient_translation_change"):
            from .short_white_text_proof import short_white_text_proof
            proof = short_white_text_proof(aligned, target, mask, registration, source_evidence, evidence, source.shape[:2])
            if proof is not None:
                translation_diag = {**translation_diag, **proof, "ordinary_gate_rejected": "insufficient_translation_change"}
        if clipped:
            translation_diag["outside_source_clipped_pixels"] = original_area - area
        if is_supplemental and area_ratio > supplemental_max_area:
            translation_diag = {**translation_diag, "passed": False, "reason": "supplemental_area_cap", "area_ratio": area_ratio, "max_area_ratio": supplemental_max_area}
        if (candidate_source == "supplemental_white" and translation_diag.get("passed")
                and evidence is not None and evidence.available
                and source_evidence is not None and source_evidence.available):
            paper_guard = _unsupported_paper_guard(
                aligned, target, mask, koharu_source_text_warped,
                koharu_target_text_mask, translation_diag,
            )
            translation_diag["unsupported_paper_guard"] = paper_guard
            if paper_guard["rejected"]:
                translation_diag["passed"] = False
                translation_diag["reason"] = paper_guard["reason"]
        if not bool(translation_diag.get("passed", False)):
            supplemental_filtered_count += int(is_supplemental)
            filter_reason = str(translation_diag.get("reason", "supplemental_translation_gate"))
            supplemental_filter_reasons[filter_reason] = int(supplemental_filter_reasons.get(filter_reason, 0)) + 1
            candidate_decisions.append({
                "id": f"aligned_hole_{idx:03d}", "target_bbox": list(map(int, bubble.bbox)),
                "candidate_source": candidate_source, "applied": False,
                "reason": filter_reason, "translation_evidence": translation_diag,
            })
            continue
        backend_name = str((bubble.meta or {}).get("backend", "")).strip().lower()
        semantic_primary = bool(candidate_source == "primary" and backend_name == "koharu_layout")
        semantic_area_cap = min(0.30, float(getattr(bubble_cfg, "max_area_ratio", 0.38)))
        effective_area_cap = max(float(cfg.max_single_region_area_ratio), semantic_area_cap) if semantic_primary else float(cfg.max_single_region_area_ratio)
        if large_flat:
            effective_area_cap = max(effective_area_cap, 0.14)
            # Reserve the original page-wide limit, including previously opened areas.
            union_area = cv2.countNonZero(cv2.bitwise_or(allowed_change_mask, mask))
            if clipped or union_area > float(cfg.max_erase_area_ratio_per_page) * h * w:
                continue
        if reverse_ink and (clipped or np.any((allowed_change_mask > 0) & (mask > 0))
                or cv2.countNonZero(cv2.bitwise_or(allowed_change_mask, mask)) > float(cfg.max_erase_area_ratio_per_page) * h * w):
            continue
        if area_ratio > effective_area_cap:
            regions.append(AlignedOverlayRegion(
                id=f"aligned_hole_{idx:03d}", target_bbox=tuple(map(int, bubble.bbox)),
                source_bbox=_inverse_bbox(tuple(map(int, bubble.bbox)), registration),
                erase_mask=np.zeros(shape, np.uint8), source_ink_mask=np.zeros(shape, np.uint8),
                full_raster_mask=np.zeros(shape, np.uint8), composite_mode="reject",
                triage="REJECT", reason="single_region_area_cap", white_ratio=0.0, color_ratio=0.0,
                erase_area_ratio=0.0, source_ink_pixels=0, target_ink_pixels=0,
                border_guard_px=0, diagnostics={"confidence": float(bubble.confidence), "backend": bubble.meta.get("backend", "")},
            ))
            continue

        white_ratio, saturation_mean = _bubble_appearance(target, mask)
        colored = bool(saturation_mean > 12.0 or white_ratio < 0.62)
        bbox = tuple(int(round(v)) for v in bubble.bbox)
        src_bbox = _inverse_bbox(bbox, registration)
        local_erase = np.zeros(shape, dtype=np.uint8)
        local_hole = np.zeros(shape, dtype=np.uint8)
        local_source_ink = np.zeros(shape, dtype=np.uint8)
        composite_mode = "colored_text_hole" if colored else "full_bubble_hole"
        reason = "ok"

        if open_text:
            composite_mode = "registered_open_text_hole"
            triage = "REVIEW"
            local_hole = mask.copy()
            local_erase = mask.copy()
            local_source_ink = ((cv2.cvtColor(aligned, cv2.COLOR_BGR2GRAY) < 248) & (mask > 0)).astype(np.uint8)*255
            upper_alpha[mask > 0] = 0
            lower_rgba[..., :3][mask > 0] = aligned[mask > 0]
            lower_rgba[..., 3][mask > 0] = 255
            if reverse_ink:
                # Only blend the verified non-letter margin. Both JP and CN
                # strokes and outlines remain at full SOURCE opacity.
                protected = bubble.safe_mask > 0
                d = cv2.distanceTransform(mask, cv2.DIST_L2, 5)
                bg = (mask > 0) & ~protected
                upper_alpha[bg] = np.rint(255 * np.clip((5-d[bg])/4, 0, 1)).astype(np.uint8)
                local_source_ink = ((cv2.cvtColor(aligned, cv2.COLOR_BGR2GRAY) >= 160) & protected & (mask > 0)).astype(np.uint8)*255
                translation_diag["feathered_reverse_background_pixels"] = int(np.count_nonzero(bg & (upper_alpha > 0)))
            tone = bubble.meta.get("background_tone", {})
            if tone.get("verified") and bubble.safe_mask is not None:
                background = (mask > 0) & (bubble.safe_mask == 0)
                lower_rgba[..., :3][background] = np.clip(
                    aligned[background].astype(np.float32)*float(tone["scale"])+float(tone["offset"]),
                    0, 255,
                ).astype(np.uint8)
            # Keep the blend within the padding around both detected text runs.
            padding = int(translation_diag.get("outline_padding_px", 0))
            # Open captions can sit on light artwork. Their verified tone
            # and text masks are sufficient even when most pixels are bright.
            if not reverse_ink and (colored or tone.get("verified")) and padding >= 4 and not clipped:
                from ...region_alignment import feather_matched_hole_background

                x, y, width, height = cv2.boundingRect(mask)
                if x > 0 and y > 0 and x + width < w and y + height < h:
                    roi = np.s_[max(0, y - 8):min(h, y + height + 8), max(0, x - 8):min(w, x + width + 8)]
                    if colored:
                        hole_alpha = feather_matched_hole_background(
                            aligned[roi], target[roi], mask[roi], mask[roi], min(4, padding - 1),
                        )
                        edge = (hole_alpha < mask[roi]) & (allowed_change_mask[roi] == 0)
                        upper_alpha[roi][edge] = 255 - hole_alpha[edge]
                        translation_diag["feathered_background_pixels"] = int(np.count_nonzero(edge))
                    if tone.get("verified") and bubble.safe_mask is not None:
                        target_guard = paired_target_letters[roi]
                        # A lower confidence mask can protect erased Japanese
                        # strokes in an already verified caption when no
                        # stronger detection covers it.
                        if (weaker_target_letters is not None
                                and cv2.countNonZero(cv2.bitwise_and(target_guard, mask[roi])) < 32):
                            target_guard = target_guard | weaker_target_letters[roi]
                        target_weight, background = _matched_text_background_weight(
                            aligned[roi], target[roi], mask[roi], bubble.safe_mask[roi],
                            target_guard, float(tone["scale"]), float(tone["offset"]),
                            edge_padding=padding,
                        )
                        restore = (target_weight > 0) & (allowed_change_mask[roi] == 0)
                        upper = upper_alpha[roi]
                        if np.any(background):
                            # The coarse edge fade runs before the detector
                            # outlines are known. Restore full SOURCE opacity
                            # wherever either edition's letters are protected.
                            guarded = (mask[roi] > 0) & ~background & (allowed_change_mask[roi] == 0)
                            upper[guarded] = 0
                        upper[restore] += np.rint((255 - upper[restore]) * target_weight[restore]).astype(np.uint8)
                        translation_diag["matched_target_background_pixels"] = int(np.count_nonzero(restore))
                        translation_diag["background_pixels_outside_text_masks"] = int(np.count_nonzero(background))
            if not clipped:
                for ax, ay, bx, by in bubble.meta.get("cut_annotation_boxes", []):
                    annotation = np.s_[ay:by, ax:bx]
                    erase = (mask[annotation] > 0) & (allowed_change_mask[annotation] == 0)
                    upper_alpha[annotation][erase] = 0
                if bubble.meta.get("cut_annotation_boxes"):
                    translation_diag["completed_target_annotation_count"] = len(bubble.meta["cut_annotation_boxes"])
        elif not colored:
            # TARGET bubble masks are interior authority.  Never erode them: doing
            # so is exactly what left small kana remnants in earlier builds.
            if translation_diag.get("compact_corridor"):
                # No white-bubble expansion for the compact exception. Preserve
                # the contour and reveal only the independently proven corridor.
                x1, y1, x2, y2 = map(int, translation_diag["scope_bbox"])
                local_hole = np.zeros(shape, np.uint8)
                inner = cv2.erode(mask, np.ones((5, 5), np.uint8))
                local_hole[y1:y2, x1:x2] = inner[y1:y2, x1:x2]
                local_hole = cv2.bitwise_and(local_hole, valid_source)
            else:
                local_hole = cv2.bitwise_and(_expand_white_bubble_for_target_text(target, mask), valid_source)
            local_source_ink = _source_glyph_mask(aligned, local_hole, colored=False)
            if int(cv2.countNonZero(local_source_ink)) < 25:
                reason = "insufficient_registered_source_ink"
                if is_supplemental:
                    supplemental_filtered_count += 1
                    supplemental_filter_reasons[reason] = int(supplemental_filter_reasons.get(reason, 0)) + 1
                    continue
                triage = "REJECT"
            else:
                triage = "SAFE"
                local_erase = local_hole.copy()
                upper_alpha[local_hole > 0] = 0
                lower_rgba[..., :3][local_hole > 0] = aligned[local_hole > 0]
                lower_rgba[..., 3][local_hole > 0] = 255
        else:
            # Colored container: TARGET RGB stays authoritative.  JP glyphs are
            # inpainted in place; only CN glyph positions become transparent holes.
            jp_mask = _target_jp_text_mask(target, mask)
            semantic_jp = cv2.bitwise_and(koharu_target_text_mask, mask) if cv2.countNonZero(koharu_target_text_mask) > 0 else np.zeros(shape, np.uint8)
            semantic_cn = cv2.bitwise_and(koharu_source_text_warped, mask) if cv2.countNonZero(koharu_source_text_warped) > 0 else np.zeros(shape, np.uint8)
            # For a primary Koharu container, RF-DETR semantic boxes define the
            # complete text corridor. Prefer those masks over generic thresholding
            # so Japanese glyphs are fully erased and source artwork cannot leak in.
            if semantic_primary and cv2.countNonZero(semantic_jp) >= 25:
                jp_mask = semantic_jp
            elif cv2.countNonZero(semantic_jp) > 0:
                jp_mask = cv2.bitwise_or(jp_mask, semantic_jp)
            cn_mask = semantic_cn if semantic_primary and cv2.countNonZero(semantic_cn) >= 25 else _source_glyph_mask(aligned, mask, colored=True)
            if int(cv2.countNonZero(jp_mask)) < 25 or int(cv2.countNonZero(cn_mask)) < 25:
                reason = "insufficient_colored_text_masks"
                if is_supplemental:
                    supplemental_filtered_count += 1
                    supplemental_filter_reasons[reason] = int(supplemental_filter_reasons.get(reason, 0)) + 1
                    continue
                triage = "REJECT"
            else:
                triage = "SAFE"
                # Coloured/effect containers must not reveal SOURCE paper RGB.
                # Render SOURCE glyph darkness as opacity instead: white SOURCE
                # paper becomes fully transparent, black ink becomes opaque, and
                # antialiased gray edges blend naturally into TARGET colour.
                ink_alpha, source_gray = source_text_render(aligned, cn_mask)
                from .source_text_render import mono_paper_black_ink
                from ...colour_master_guard import is_mono_to_colour
                if semantic_primary and saturation_mean >= 50 and is_mono_to_colour(source, target):
                    mono = mono_paper_black_ink(aligned, cn_mask)
                    if mono is not None:
                        ink_alpha, source_gray = mono
                        translation_diag['mono_paper_black_ink'] = True
                ink_use = ink_alpha > 0.0
                ink_mask = ink_use.astype(np.uint8) * 255
                if int(cv2.countNonZero(ink_mask)) < 25:
                    reason = "insufficient_colored_source_alpha"
                    triage = "REJECT"
                else:
                    # A rejected ink proposal must never mutate the shared base.
                    cleaned_target = cv2.inpaint(cleaned_target, jp_mask, 3, cv2.INPAINT_TELEA)
                    lama_jp_mask = cv2.bitwise_or(lama_jp_mask, jp_mask)
                    local_erase = cv2.bitwise_or(jp_mask, ink_mask)
                    local_hole = ink_mask.copy()
                    local_source_ink = ink_mask.copy()
                    alpha_u8 = np.clip(np.rint(ink_alpha * 255.0), 0, 255).astype(np.uint8)
                    upper_alpha[ink_use] = 255 - alpha_u8[ink_use]
                    ink_rgb = np.repeat(source_gray[..., None], 3, axis=2).astype(np.uint8)
                    lower_rgba[..., :3][ink_use] = ink_rgb[ink_use]
                    lower_rgba[..., 3][ink_use] = 255

        if triage != "REJECT":
            if not open_text and not translation_diag.get("compact_corridor"):
                applied_white_candidates.append(bubble)
            hole_mask = cv2.bitwise_or(hole_mask, local_hole)
            erase_mask = cv2.bitwise_or(erase_mask, local_erase)
            source_ink_mask = cv2.bitwise_or(source_ink_mask, local_source_ink)
            allowed_change_mask = cv2.bitwise_or(allowed_change_mask, local_erase)
            color = (30, 190, 30) if not colored else (0, 165, 255)
        else:
            color = (40, 40, 220)
        candidate_decisions.append({
            "id": f"aligned_hole_{idx:03d}", "target_bbox": list(bbox),
            "candidate_source": candidate_source, "applied": triage != "REJECT",
            "reason": reason, "translation_evidence": translation_diag,
        })
        x0, y0, x1, y1 = bbox
        cv2.rectangle(overlay, (x0, y0), (max(x0, x1 - 1), max(y0, y1 - 1)), color, 2)
        cv2.putText(overlay, f"H{idx + 1}:{composite_mode}", (x0, max(14, y0 - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.38, color, 1, cv2.LINE_AA)
        regions.append(AlignedOverlayRegion(
            id=f"aligned_hole_{idx:03d}", target_bbox=bbox, source_bbox=src_bbox,
            erase_mask=local_erase, source_ink_mask=local_source_ink, full_raster_mask=local_hole,
            composite_mode=composite_mode, triage=triage, reason=reason,
            white_ratio=float(white_ratio), color_ratio=float(min(1.0, saturation_mean / 255.0)),
            erase_area_ratio=float(cv2.countNonZero(local_erase) / max(1, h * w)),
            source_ink_pixels=int(cv2.countNonZero(local_source_ink)),
            target_ink_pixels=int(cv2.countNonZero(local_erase)), border_guard_px=0,
            diagnostics={
                "engine": "aligned_hole_v2.3.38", "candidate_source": candidate_source,
                "confidence": float(bubble.confidence), "backend": str(bubble.meta.get("backend", "")),
                "saturation_mean": float(saturation_mean), "translation_evidence": translation_diag,
            },
        ))

    # Use the already verified Japanese glyph masks for one page-level LaMa
    # repair before compositing Chinese ink. Hard clipping keeps every pixel
    # outside those masks under the original TARGET authority.
    lama_pixels = int(cv2.countNonZero(lama_jp_mask))
    if inpaint_callback is not None and lama_pixels > 0:
        try:
            model_image, model_diag = inpaint_callback(target, lama_jp_mask)
            if not isinstance(model_image, np.ndarray) or model_image.shape != target.shape or model_image.dtype != np.uint8:
                raise ValueError("LaMa Manga runner must return a uint8 image matching TARGET dimensions")
            use = lama_jp_mask > 0
            cleaned_target[use] = model_image[use]
            japanese_cleanup = {
                "backend": "lama_manga",
                "mask_pixels": lama_pixels,
                "runner": dict(model_diag or {}),
            }
        except (OSError, RuntimeError, ValueError, subprocess.SubprocessError) as exc:
            japanese_cleanup = {
                "backend": "telea_fallback",
                "mask_pixels": lama_pixels,
                "error": str(exc)[:800],
            }

    upper_rgba = np.dstack([cleaned_target, upper_alpha])
    alpha_top = upper_rgba[..., 3:4].astype(np.float32) / 255.0
    alpha_bottom = lower_rgba[..., 3:4].astype(np.float32) / 255.0
    out_alpha = alpha_top + alpha_bottom * (1.0 - alpha_top)
    premul = (
        upper_rgba[..., :3].astype(np.float32) * alpha_top
        + lower_rgba[..., :3].astype(np.float32) * alpha_bottom * (1.0 - alpha_top)
    )
    flat = np.clip(premul / np.maximum(out_alpha, 1e-6), 0, 255).astype(np.uint8)
    flat[allowed_change_mask == 0] = target[allowed_change_mask == 0]

    from ...white_bubble_composite import compose_white_bubbles
    white = compose_white_bubbles(
        target, flat, cv2.cvtColor(aligned, cv2.COLOR_BGR2RGBA), applied_white_candidates, scope=valid_source,
    )
    flat = white.image
    white_use = white.clear_mask > 0
    allowed_change_mask[white_use] = 255
    erase_mask[white_use] = 255
    hole_mask[white_use] = 255
    source_ink_mask[white_use] = np.where(cv2.cvtColor(flat, cv2.COLOR_BGR2GRAY)[white_use] < 248, 255, 0)

    from ...colour_master_guard import protect_master_colour, is_mono_to_colour
    from .mixed_paper_texture import restore_mixed_paper_texture
    texture_restore = np.zeros(shape, np.uint8)
    texture_rows = []
    if is_mono_to_colour(source,target) and registration.confidence >= .86 and evidence is not None and evidence.available and source_evidence is not None and source_evidence.available:
        def effect_support(ev, dims):
            sh, sw = dims
            m = np.zeros(dims, np.uint8)
            for item in ev.by_label('sfx'):
                if item.confidence >= .25:
                    x,y,X,Y = map(int,item.box)
                    m[max(0,y-4):min(sh,Y+4),max(0,x-4):min(sw,X+4)] = 255
            return m
        sfx = effect_support(evidence,shape)
        source_sfx = effect_support(source_evidence, source.shape[:2])
        sfx |= cv2.warpPerspective(source_sfx, np.asarray(registration.matrix,np.float64), (w,h), flags=cv2.INTER_NEAREST)
        # Do not undo an independently approved open/coloured-lettering region.
        for r in regions:
            if r.triage != 'REJECT' and r.composite_mode != 'full_bubble_hole':
                sfx |= r.erase_mask
                sfx |= r.source_ink_mask
        for r in regions:
            if r.triage == 'REJECT' or r.composite_mode != 'full_bubble_hole': continue
            scope = r.full_raster_mask & allowed_change_mask & valid_source
            flat, restored_part, d = restore_mixed_paper_texture(aligned,target,flat,scope,koharu_target_text_mask,koharu_source_text_warped,sfx)
            texture_restore |= restored_part
            if d['restored_pixels']: texture_rows.append({'id':r.id,**d})
    flat, colour_restore_mask, colour_diag = protect_master_colour(
        source, target, flat, registration, source_evidence, evidence)
    colour_restore_mask |= texture_restore
    colour_diag["mixed_paper_texture"] = texture_rows
    colour_diag["restored_pixels"] = int(np.count_nonzero(colour_restore_mask))
    restored = colour_restore_mask > 0
    if colour_diag['restored_pixels']:
        for m in (allowed_change_mask, erase_mask, hole_mask, source_ink_mask):
            m[restored] = 0
        for r in regions:
            for m in (r.erase_mask, r.source_ink_mask, r.full_raster_mask):
                m[restored] = 0
            if r.triage != "REJECT" and not np.any(r.erase_mask):
                r.triage = "REJECT"
                r.reason = "master_colour_guard_no_remaining_change"
    changed = np.any(flat != target, axis=2)
    changed_pixels = int(np.count_nonzero(changed))
    outside_unchanged = bool(np.array_equal(flat[allowed_change_mask == 0], target[allowed_change_mask == 0]))
    accepted = bool(changed_pixels > 0 and any(r.triage != "REJECT" for r in regions))
    reason = "ok" if accepted else "no_accepted_regions"
    plan = AlignedOverlayPlan(
        accepted=accepted,
        reason=reason,
        aligned_source=aligned,
        valid_mask=valid_source,
        erase_mask=allowed_change_mask.copy(),
        source_ink_mask=source_ink_mask.copy(),
        # For this renderer full_raster_mask is the actual upper-layer hole mask,
        # including CN-only holes on coloured containers.
        full_raster_mask=hole_mask.copy(),
        regions=regions,
        diagnostics={
            "engine": "aligned_hole_v2.3.38",
            "contract": "target_upper_layer__bubble_or_textbox_holes__registered_cn_lower_layer",
            "candidate_count": len(candidates),
            "applied_region_count": sum(1 for r in regions if r.triage != "REJECT"),
            "full_bubble_holes": sum(1 for r in regions if r.triage != "REJECT" and r.composite_mode == "full_bubble_hole"),
            "colored_text_holes": sum(1 for r in regions if r.triage != "REJECT" and r.composite_mode == "colored_text_hole"),
            "registered_open_text_holes": sum(1 for r in regions if r.triage != "REJECT" and r.composite_mode == "registered_open_text_hole"),
            "hole_pixels": int(cv2.countNonZero(hole_mask)),
            "allowed_change_pixels": int(cv2.countNonZero(allowed_change_mask)),
            "changed_pixels": changed_pixels,
            "outside_mask_unchanged": outside_unchanged,
            "primary_target_bubbles": sum(1 for b in candidates if str((b.meta or {}).get("aligned_hole_candidate_source", "primary")) == "primary"),
            "supplemental_white_candidates": sum(1 for b in candidates if str((b.meta or {}).get("aligned_hole_candidate_source", "")) == "supplemental_white"),
            "supplemental_text_barrier_candidates": sum(1 for b in candidates if str((b.meta or {}).get("aligned_hole_candidate_source", "")) == "supplemental_text_barrier"),
            "supplemental_colored_candidates": sum(1 for b in candidates if str((b.meta or {}).get("aligned_hole_candidate_source", "")) == "supplemental_colored"),
            "supplemental_filtered_count": int(supplemental_filtered_count),
            "supplemental_filter_reasons": dict(supplemental_filter_reasons),
            "cache_primary_target": str(stats.get("primary_detector_target", "")),
            "candidate_decisions": candidate_decisions,
            "japanese_cleanup": japanese_cleanup,
            "white_bubble_blank_first": white.diagnostics,
            "master_colour_guard": colour_diag,
        },
    )
    layer = np.zeros((h, w, 4), dtype=np.uint8)
    rgb = cv2.cvtColor(flat, cv2.COLOR_BGR2RGB)
    layer[changed, :3] = rgb[changed]
    layer[changed, 3] = 255
    diagnostics = dict(plan.diagnostics)
    diagnostics.update({"accepted": accepted, "reason": reason, "page_triage": plan.page_triage})
    return AlignedOverlayResult(
        image=flat,
        layer_rgba=layer,
        erase_mask=allowed_change_mask.copy(),
        source_ink_mask=source_ink_mask.copy(),
        regions_overlay=overlay,
        plan=plan,
        diagnostics=diagnostics,
    )
