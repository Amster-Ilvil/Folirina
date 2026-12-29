from __future__ import annotations

"""Region-level compositing adapters for the review workbench.

These actions are explicitly manual. They do not change or dispatch the page's
automatic transfer mode. Each action is clipped by a TARGET-space selection mask
and can therefore be stacked with actions from other algorithms in review order.
"""

from copy import deepcopy
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from .models import TextUnit
from .region_selection import selection_mask_from_row, bbox_from_mask
from . import manual_effect as legacy_ops
from .modes.mask_replace import open_text_manual as mask_ops
from .modes.mask_replace import transfer_ops as mask_transfer_ops
from .lettering import fit_text, composite_text
from .review_artifacts import safe_page_artifact_path
from .text_only_transfer import target_text_mask_in_container
from .region_alignment import aligned_source_roi as _aligned_source_roi
from .region_alignment import (
    aligned_source_coverage_roi,
    feather_matched_hole_background,
    feather_review_hole_background,
)

REGION_MODES = {
    "region_direct_patch",
    "region_precise_mask",
    "region_hole_reveal",
    "region_transparent",
    "region_white_bubble",
    "region_ocr",
    "region_brush_reveal",
    "region_lama_repair",
    "region_move_scale",
}


def _project_mode(project: dict[str, Any]) -> str:
    return str(((project.get("meta") or {}).get("transfer_mode") or "")).strip().lower()


def _precise_region_engine(project: dict[str, Any], cfg: Any):
    """Keep regional Precise semantics aligned with the page's private mode.

    Hybrid owns a private copy of the Precise renderer/config namespace.  The
    old region adapter always called Mask's renderer/config, so a Hybrid page
    could behave differently inside the Region workbench even after the two
    automatic modes had been synchronized.  Direct/Reveal/Reletter pages still
    use Mask as the standalone manual Precise engine.
    """
    return mask_transfer_ops._transfer_open_complex_text_region_full, getattr(cfg, "mask_replace", cfg), "mask_replace"


def _transparent_region_ops(project: dict[str, Any]):
    return mask_ops


def is_region_mode(mode: str) -> bool:
    return str(mode or "").strip().lower() in REGION_MODES


def _layer_from_rgb(rgb: np.ndarray, alpha: np.ndarray) -> np.ndarray:
    out = np.zeros((rgb.shape[0], rgb.shape[1], 4), np.uint8)
    out[:, :, :3] = rgb
    out[:, :, 3] = np.asarray(alpha, np.uint8)
    return out


def _alpha_composite(base: np.ndarray, top_rgb: np.ndarray, alpha_u8: np.ndarray) -> np.ndarray:
    a = np.asarray(alpha_u8, np.float32)[:, :, None] / 255.0
    return np.clip(base.astype(np.float32) * (1.0 - a) + top_rgb.astype(np.float32) * a, 0, 255).astype(np.uint8)


def _feather(mask: np.ndarray, amount: int) -> np.ndarray:
    px = max(0, min(8, int(amount)))
    if px <= 0:
        return np.asarray(mask, np.uint8)
    alpha = np.asarray(mask, np.float32) / 255.0
    sigma = max(0.45, px * 0.65)
    alpha = cv2.GaussianBlur(alpha, (0, 0), sigmaX=sigma, sigmaY=sigma)
    alpha[mask > 0] = np.maximum(alpha[mask > 0], 0.96)
    # Feather inward only: the manual selection is a hard authority boundary.
    alpha[mask == 0] = 0.0
    return np.clip(alpha * 255.0, 0, 255).astype(np.uint8)


def _semantic_text_scope(project, side, shape, selection, row):
    """Bound a paper-backed text extraction to saved detector text polygons."""
    from .registration_geometry import registration_homography
    gate = np.zeros(shape, np.uint8)
    for block in project.get(side + '_blocks', []) or []:
        meta = block.get('meta', {})
        if meta.get('backend') != 'koharu_layout' or meta.get('layout_label') != 'text' or block.get('confidence', 0) < .8:
            continue
        points = np.asarray(block.get('polygon', []), np.float32)
        if points.ndim != 2 or points.shape[0] < 3:
            continue
        if side == 'source':
            points = cv2.perspectiveTransform(points[None], registration_homography(project))[0]
            points += [int(row.get('source_offset_x', 0)), int(row.get('source_offset_y', 0))]
        candidate = np.zeros(shape, np.uint8)
        cv2.fillPoly(candidate, [np.round(points).astype(np.int32)], 255)
        area = cv2.countNonZero(candidate)
        if area and cv2.countNonZero(candidate & selection) >= .70 * area:
            gate |= candidate
    # TARGET ruby/ellipsis can extend beyond the detector's main text box.
    radius = 24 if side == 'target' else 2
    return cv2.dilate(gate, np.ones((2 * radius + 1, 2 * radius + 1), np.uint8)) & selection


def _outlined_source_glyphs(aligned_source: np.ndarray, selection: np.ndarray,
                           source_mask: np.ndarray, target: np.ndarray | None = None) -> np.ndarray | None:
    """Recover SOURCE glyphs and their printed rim, without the erase halo."""
    from .outlined_text_mask import outlined_source_text_mask
    xa,ya,xb,yb=_roi_bounds(selection,halo=24)
    scope=selection[ya:yb,xa:xb]
    crop=aligned_source[ya:yb,xa:xb]
    # Glyph-size limits are defined at detector resolution. High-resolution
    # review pages must use the same scale or whole outlined characters are
    # rejected while fine screentone strokes remain eligible.
    scale=min(1.0,1152.0/max(aligned_source.shape[:2]))
    if scale < .85:
        small=cv2.resize(crop,None,fx=scale,fy=scale,interpolation=cv2.INTER_AREA)
        small_scope=cv2.resize(scope,(small.shape[1],small.shape[0]),interpolation=cv2.INTER_NEAREST)
        evidence=cv2.resize(source_mask[ya:yb,xa:xb],(small.shape[1],small.shape[0]),interpolation=cv2.INTER_NEAREST)
        glyphs=outlined_source_text_mask(small,small_scope,evidence,min_overlap_fraction=.10)
        if glyphs is not None:
            glyphs=cv2.resize(glyphs,(crop.shape[1],crop.shape[0]),interpolation=cv2.INTER_NEAREST)
    else:
        glyphs=outlined_source_text_mask(crop,scope,source_mask[ya:yb,xa:xb])
    if glyphs is None:return None
    result=np.zeros_like(selection);result[ya:yb,xa:xb]=glyphs
    result[selection == 0] = 0
    if target is not None:
        # A large display glyph can touch a black character silhouette. Recover
        # its SOURCE component while excluding independently shared TARGET art.
        gate=selection[ya:yb,xa:xb]>0
        sg=cv2.cvtColor(crop,cv2.COLOR_BGR2GRAY)
        tg=cv2.cvtColor(target[ya:yb,xa:xb],cv2.COLOR_BGR2GRAY)
        dark=((sg<180)&gate&(source_mask[ya:yb,xa:xb]>0)).astype(np.uint8)
        td=((tg<180)&gate).astype(np.uint8)
        n,tl,ts,_=cv2.connectedComponentsWithStats(td,8)
        shared=np.zeros_like(td)
        boundary=gate & (cv2.erode(gate.astype(np.uint8),np.ones((3,3),np.uint8))==0)
        for k in range(1,n):
            comp=tl==k
            if ts[k,cv2.CC_STAT_AREA]>.08*np.count_nonzero(gate) and np.any(comp&boundary):
                shared[comp]=255
        shared=cv2.dilate(shared,np.ones((5,5),np.uint8))>0
        n,labels,stats,_=cv2.connectedComponentsWithStats(dark,8)
        local=result[ya:yb,xa:xb]
        for k in range(1,n):
            comp=labels==k
            if (stats[k,cv2.CC_STAT_AREA]<100 or not np.any(comp&shared)
                    or np.count_nonzero(comp&(local>0))<32):
                continue
            core=comp&~shared
            if np.count_nonzero(core)<100:continue
            ring=cv2.dilate(core.astype(np.uint8),np.ones((7,7),np.uint8))>0
            local[core|(ring&(sg>=220)&gate&~shared)]=255
        result[selection==0]=0
    # Old translations can put a whole white backing strip behind open text.
    # Its broad paper must not travel with a transparent glyph. Keep the black
    # raster and a narrow printed rim; leave counter/background pixels to TARGET.
    from .outlined_text_mask import trim_source_white_backing
    result[ya:yb,xa:xb]=trim_source_white_backing(crop,result[ya:yb,xa:xb],scale=scale)
    return result


def _polygon_mask(shape: tuple[int, int], polygons: list[Any]) -> np.ndarray:
    h, w = shape; out = np.zeros((h, w), np.uint8)
    for poly in polygons or []:
        pts = np.asarray(poly, np.float32)
        if pts.ndim != 2 or pts.shape[0] < 3 or pts.shape[1] != 2:
            continue
        pts[:, 0] = np.clip(pts[:, 0], 0, max(0, w - 1)); pts[:, 1] = np.clip(pts[:, 1], 0, max(0, h - 1))
        cv2.fillPoly(out, [np.round(pts).astype(np.int32)], 255)
    if cv2.countNonZero(out):
        out = cv2.dilate(out, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)), iterations=1)
    return out


def _roi_bounds(mask: np.ndarray, *, halo: int = 0) -> tuple[int, int, int, int]:
    box = bbox_from_mask(mask)
    if len(box) != 4:
        raise ValueError("区域工具没有有效选区")
    h, w = mask.shape[:2]
    x0, y0, x1, y1 = [int(v) for v in box]
    pad = max(0, int(halo))
    return max(0, x0 - pad), max(0, y0 - pad), min(w, x1 + pad), min(h, y1 + pad)




def _manual_precise_relaxed_cfg(cfg_obj: Any) -> Any:
    """Clone one Precise config for a human-confirmed Region retry.

    Automatic page processing deliberately requires a minimum amount of unique
    SOURCE/TARGET ink before it trusts a candidate.  A Region selection already
    carries explicit human authority, so tiny punctuation, thin strokes and
    low-contrast glyphs must not be rejected only because they are below the
    automatic candidate threshold.  This clone is local to the manual action;
    mode-owned configuration and automatic renderers are never mutated.
    """
    try:
        local = cfg_obj.model_copy(deep=True)
    except Exception:
        local = deepcopy(cfg_obj)
    for name in ("paired_diff_complex_min_source_ink_pixels", "paired_diff_complex_min_target_ink_pixels"):
        try:
            setattr(local, name, 1)
        except Exception:
            # Config-like objects used by plugins/tests may expose attributes via
            # an immutable proxy.  The subsequent transparent fallback still
            # provides a detector-independent manual path in that case.
            pass
    return local


def _precise_manual_transparent_fallback(
    current: np.ndarray,
    target: np.ndarray,
    source: np.ndarray,
    project: dict[str, Any],
    row: dict[str, Any],
    cfg: Any,
    *,
    page_dir: str | Path | None,
    original_reason: str,
    original_diag: dict[str, Any],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, Any]] | None:
    """Fallback for a *human-selected* Precise region with too little auto ink.

    Reuse the mature Region-transparent text extractor rather than copying the
    whole SOURCE rectangle.  TARGET background therefore remains authoritative,
    SOURCE glyph antialiasing is preserved on neutral paper, and the explicit
    selection remains the hard write boundary.  Returning ``None`` means even the
    manual text extractor found no usable SOURCE/TARGET authority.
    """
    fallback_row = deepcopy(row)
    fallback_row["mode"] = "region_transparent"
    fallback_row["feather_px"] = int(row.get("feather_px", 0) or 0)
    try:
        fb_out, fb_layer, fb_clear, fb_rec = apply_region_action(
            current, target, source, project, fallback_row, cfg, page_dir=page_dir
        )
    except Exception:
        return None
    if not bool(fb_rec.get("success")) or int(fb_rec.get("authority_pixels", 0) or 0) <= 0:
        return None
    fb_rec = dict(fb_rec)
    fb_diag = dict(fb_rec.get("diagnostics") or {})
    fb_diag.update({
        "manual_precise_authority_fallback": True,
        "manual_precise_fallback_mode": "region_transparent",
        "manual_precise_original_reason": str(original_reason or ""),
        "manual_precise_original_diagnostics": {
            k: v for k, v in dict(original_diag or {}).items() if not isinstance(v, np.ndarray)
        },
        "automatic_thresholds_unchanged": True,
    })
    fb_rec["mode"] = "region_precise_mask"
    fb_rec["precise_manual_fallback"] = True
    fb_rec["fallback_mode"] = "region_transparent"
    fb_rec["diagnostics"] = fb_diag
    return fb_out, fb_layer, fb_clear, fb_rec


def _precise_mask_roi_halo(selection: np.ndarray, cfg: Any) -> int:
    box = bbox_from_mask(selection)
    if len(box) != 4:
        return 32
    x0, y0, x1, y1 = box
    mc = getattr(cfg, "mask_replace", cfg)
    base = max(1, int(max(x1 - x0, y1 - y0)))
    inner = max(6, int(round(base * float(getattr(mc, "paired_diff_complex_region_pad_ratio", 0.16)))))
    tol = max(1, int(getattr(mc, "paired_diff_ink_tolerance_px", 2)))
    gap = max(1, int(getattr(mc, "paired_diff_complex_group_gap_px", 5)))
    clear = max(1, int(getattr(mc, "paired_diff_complex_clear_dilate_px", 2)))
    return max(224, inner + tol * 3 + gap * 2 + clear * 2 + 14)


def _expand_roi_mask(value: Any, shape: tuple[int, int], roi: tuple[int, int, int, int]) -> np.ndarray:
    h, w = shape; xa, ya, xb, yb = roi
    out = np.zeros((h, w), np.uint8)
    if isinstance(value, np.ndarray) and value.shape[:2] == (yb - ya, xb - xa):
        out[ya:yb, xa:xb] = np.asarray(value, np.uint8)
    return out


def _fallback_text_mask(target: np.ndarray, safe: np.ndarray) -> np.ndarray:
    ys, xs = np.where(safe > 0)
    out = np.zeros(safe.shape, np.uint8)
    if xs.size == 0:
        return out
    x0, x1 = int(xs.min()), int(xs.max()) + 1; y0, y1 = int(ys.min()), int(ys.max()) + 1
    crop = target[y0:y1, x0:x1]; gate = safe[y0:y1, x0:x1] > 0
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    values = gray[gate]
    if values.size == 0:
        return out
    threshold = min(180, int(np.percentile(values, 35)) + 24)
    cand = ((gray < threshold) & gate).astype(np.uint8)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(cand, 8)
    keep = np.zeros_like(cand); area_total = max(1, int(np.count_nonzero(gate)))
    for lab in range(1, count):
        x, y, bw, bh, area = [int(v) for v in stats[lab]]
        if area < 2 or area > area_total * 0.10:
            continue
        if bw > crop.shape[1] * 0.78 or bh > crop.shape[0] * 0.78:
            continue
        fill = float(area / max(1, bw * bh))
        # OCR fallback must prefer glyph-like compact strokes over filled artwork.
        # A dense triangular/face shadow can sit inside a manual selection and
        # otherwise looks like dark text to a simple threshold.  Reject only large
        # dense blobs; normal punctuation and kanji components stay below this
        # combined area/fill gate.
        if area >= max(420, int(area_total * 0.018)) and min(bw, bh) >= 18 and fill >= 0.46:
            continue
        keep[labels == lab] = 1
    keep = cv2.dilate(keep, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)), iterations=1)
    out[y0:y1, x0:x1] = keep * 255; out[safe == 0] = 0
    return out


def _refine_ocr_clear_mask(target: np.ndarray, selection: np.ndarray, polygon_mask: np.ndarray) -> np.ndarray:
    """Keep manual OCR cleanup tightly attached to actual text ink.

    OCR polygons sometimes include skewed quadrilateral corners or padding that
    leaves a dark triangular artifact after cleanup.  Combine the OCR geometry
    with a compact TARGET-ink heuristic: the heuristic becomes the authority and
    the polygon mask only contributes a small antialias halo around proven text.
    """
    poly = cv2.bitwise_and(np.asarray(polygon_mask, np.uint8), np.asarray(selection, np.uint8))
    heuristic = _fallback_text_mask(target, selection)
    if cv2.countNonZero(heuristic) <= 0:
        return poly
    band = cv2.dilate(heuristic, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)), iterations=1)
    if cv2.countNonZero(poly) > 0:
        poly = cv2.bitwise_and(poly, band)
        clear = cv2.bitwise_or(heuristic, poly)
    else:
        clear = heuristic
    clear = cv2.bitwise_and(clear, selection)
    return clear


def _strengthen_region_transparent_clear_mask(
    target: np.ndarray,
    aligned_source: np.ndarray,
    source_mask: np.ndarray,
    target_clear_mask: np.ndarray,
    selection: np.ndarray,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Recover TARGET lettering fragments missed by the first text-diff pass.

    Region "transparent text" is intentionally *not* a rectangular SOURCE
    reveal: TARGET colour/artwork must remain authoritative.  The old adapter,
    however, treated ``target_clear_mask`` as complete authority.  If the paired
    text detector returned only a subset of one Japanese glyph (AA fringe, a
    dakuten dot, punctuation or a disconnected stroke), those pixels survived
    after the SOURCE Chinese delta was composited.

    The manual selection plus confirmed SOURCE text lane gives us stronger local
    authority than the whole-page automatic renderer has.  Inside that lane we
    can safely recover compact TARGET lettering components, while still refusing
    remote panel lines / hair / artwork.  Work is deliberately performed on the
    tight selection ROI so a 4K/6K manga page does not allocate another stack of
    full-page temporary masks merely for one manual region.
    """
    selection_u8 = np.asarray(selection, np.uint8)
    out = np.zeros_like(selection_u8)
    box = bbox_from_mask(selection_u8)
    if len(box) != 4:
        return out, {
            "base_target_clear_pixels": 0, "source_authority_pixels": 0,
            "recovered_target_text_pixels": 0, "aa_halo_pixels": 0,
            "association_radius": 0, "candidate_target_text_pixels": 0,
            "reason": "empty_selection",
        }
    x0, y0, x1, y1 = [int(v) for v in box]
    sel = selection_u8[y0:y1, x0:x1] > 0
    src = (np.asarray(source_mask[y0:y1, x0:x1], np.uint8) > 0) & sel
    base = (np.asarray(target_clear_mask[y0:y1, x0:x1], np.uint8) > 0) & sel
    base_pixels = int(np.count_nonzero(base)); src_pixels = int(np.count_nonzero(src))
    diag: dict[str, Any] = {
        "base_target_clear_pixels": base_pixels,
        "source_authority_pixels": src_pixels,
        "recovered_target_text_pixels": 0,
        "aa_halo_pixels": 0,
        "association_radius": 0,
        "candidate_target_text_pixels": 0,
        "roi_bbox": [x0, y0, x1, y1],
        "roi_fraction": float(((x1 - x0) * (y1 - y0)) / max(1, selection_u8.shape[0] * selection_u8.shape[1])),
    }
    if src_pixels <= 0 or not np.any(sel):
        out[y0:y1, x0:x1] = base.astype(np.uint8) * 255
        return out, diag

    sw = max(1, x1 - x0); sh = max(1, y1 - y0)
    # Manual text can shift between editions, especially vertical lettering.
    # Keep the corridor generous enough to join disconnected glyph pieces, but
    # hard-cap it so a large freehand selection cannot turn into an artwork erase.
    radius = max(12, min(56, int(round(min(sw, sh) * 0.38))))
    anchor = (src | base).astype(np.uint8)
    near = cv2.dilate(
        anchor,
        cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (radius * 2 + 1, radius * 2 + 1)),
        iterations=1,
    ) > 0
    near &= sel

    target_crop = target[y0:y1, x0:x1]
    aligned_crop = aligned_source[y0:y1, x0:x1]
    selection_crop = sel.astype(np.uint8) * 255
    # The shared compact-text extractor already rejects broad fills and region
    # boundary components.  The spatial corridor then rejects remote artwork.
    candidates = target_text_mask_in_container(target_crop, selection_crop) > 0
    diff = np.max(
        np.abs(np.asarray(aligned_crop, np.int16) - np.asarray(target_crop, np.int16)),
        axis=2,
    )
    recovered = candidates & near & (diff >= 12)
    strengthened = base | recovered

    # One-pixel antialias/dakuten fringe.  Requiring an actual SOURCE/TARGET
    # difference keeps common panel/hair structure out even when it touches text.
    halo = cv2.dilate(
        strengthened.astype(np.uint8),
        cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)),
        iterations=1,
    ) > 0
    halo &= near & sel & (diff >= 7)
    final = strengthened | halo
    out[y0:y1, x0:x1] = final.astype(np.uint8) * 255

    diag.update({
        "association_radius": int(radius),
        "candidate_target_text_pixels": int(np.count_nonzero(candidates)),
        "recovered_target_text_pixels": int(np.count_nonzero(recovered & ~base)),
        "aa_halo_pixels": int(np.count_nonzero(final & ~strengthened)),
        "final_target_clear_pixels": int(np.count_nonzero(final)),
        "authority_policy": "manual_source_lane_compact_target_text_v2",
        "roi_fast_path": True,
    })
    return out, diag


def _manual_flat_colour_clear(target: np.ndarray, selection: np.ndarray):
    """Recover bold lettering holes in a proven flat-colour manual container.

    Compact-component filtering deliberately rejects broad artwork, but can
    also reject a bold Japanese glyph. A connected, closed, uniform coloured
    paper region supplies independent erasure authority without a glyph-size
    assumption. This helper never grants authority to white/gradient paper,
    disconnected artwork, or pixels outside the reviewer's selection.
    """
    from .target_text_removal import coloured_container_removal
    empty = np.zeros(target.shape[:2], np.uint8)
    plan = coloured_container_removal(target, selection, manual_flat_paper=True)
    if plan.diagnostics.get("reason") != "target_colour_container_holes":
        return empty, empty.copy(), None, {"reason": "not_verified_colour_container"}
    domain = plan.domain > 0
    use = np.asarray(selection) > 0
    overlap = float(np.count_nonzero(domain & use) / max(1, np.count_nonzero(use)))
    paper_pixels = target[domain & (plan.mask == 0)]
    if overlap < 0.80 or len(paper_pixels) < 64:
        return empty, empty.copy(), None, {"reason": "selection_not_inside_colour_container"}
    paper = np.median(paper_pixels, axis=0)
    deviations = np.max(np.abs(paper_pixels.astype(np.float32) - paper), axis=1)
    if float(np.percentile(deviations, 95)) > 10:
        return empty, empty.copy(), None, {"reason": "colour_container_not_flat"}
    # Large contrasting objects inside otherwise-flat paper are illustrations,
    # not a licence to erase the entire object as one oversized glyph.
    count, _labels, stats, _centers = cv2.connectedComponentsWithStats(
        (plan.mask > 0).astype(np.uint8), 8
    )
    largest = int(stats[1:, cv2.CC_STAT_AREA].max()) if count > 1 else 0
    if largest > int(np.count_nonzero(domain) * 0.15):
        return empty, empty.copy(), None, {"reason": "colour_container_large_nonpaper_object"}
    clear = cv2.bitwise_and(plan.mask, np.asarray(selection, np.uint8))
    return clear, plan.domain, np.rint(paper).astype(np.uint8), {
        "reason": "verified_flat_colour_lettering_holes", "selection_containment": overlap,
        "clear_pixels": int(cv2.countNonZero(clear)), "paper_bgr": np.rint(paper).astype(int).tolist(),
        "authority_policy": "explicit_manual_selection_intersect_closed_flat_colour_paper",
    }


def _neutral_paper_selection(target: np.ndarray, selection: np.ndarray) -> tuple[bool, dict[str, Any]]:
    """Return whether a manual selection is a bright/neutral paper container.

    In that case the registered SOURCE raster is already the authoritative
    antialiased Chinese lettering.  Copying those pixels verbatim is both more
    faithful and safer than reconstructing the glyph from a luminance delta.
    Dark TARGET lettering is intentionally included in the statistics; it does
    not make neutral paper look saturated.
    """
    use = np.asarray(selection, np.uint8) > 0
    if not np.any(use):
        return False, {"reason": "empty_selection"}
    pixels = np.asarray(target, np.uint8)[use]
    hsv = cv2.cvtColor(pixels.reshape(-1, 1, 3), cv2.COLOR_BGR2HSV).reshape(-1, 3)
    value = hsv[:, 2].astype(np.float32)
    sat = hsv[:, 1].astype(np.float32)
    bright_neutral = (value >= 210.0) & (sat <= 45.0)
    ratio = float(np.mean(bright_neutral)) if bright_neutral.size else 0.0
    median_v = float(np.median(value)) if value.size else 0.0
    p90_sat = float(np.percentile(sat, 90.0)) if sat.size else 255.0
    safe = bool(ratio >= 0.72 and median_v >= 235.0 and p90_sat <= 55.0)
    return safe, {
        "bright_neutral_ratio": ratio,
        "median_value": median_v,
        "saturation_p90": p90_sat,
        "policy": "exact_source_raster" if safe else "target_relative_delta",
    }


def _clean_region_ocr_target(target: np.ndarray, clear: np.ndarray, selection: np.ndarray, bbox: list[int]) -> tuple[np.ndarray, dict[str, Any]]:
    """Restore OCR-cleared TARGET text without pulling dark artwork into paper.

    Telea is useful on textured artwork, but on a white speech bubble a glyph
    close to a panel line/hair stroke can inherit that dark neighbour and form a
    black wedge/triangle.  Detect bright neutral paper and fill each requested
    glyph component from its own local bright ring.  Non-paper regions keep the
    mature manual TARGET cleanup path.
    """
    mask=(np.asarray(clear,np.uint8)>0).astype(np.uint8)*255
    sel=(np.asarray(selection,np.uint8)>0)
    if cv2.countNonZero(mask)<=0:
        return target.copy(), {"mode":"none","pixels":0}
    gray=cv2.cvtColor(target,cv2.COLOR_BGR2GRAY)
    hsv=cv2.cvtColor(target,cv2.COLOR_BGR2HSV)
    ring=cv2.dilate(mask,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(17,17)),iterations=1)>0
    ring &= sel & (mask==0)
    vals=gray[ring]; sats=hsv[...,1][ring]
    paper_like=bool(
        vals.size>=32
        and float(np.median(vals))>=210.0
        and float(np.mean(vals>=195))>=0.76
        and float(np.percentile(sats,90.0))<=48.0
    )
    if not paper_like:
        cleaned,diag=mask_ops.clean_manual_target_text(target,mask,bbox=bbox)
        return cleaned,{**dict(diag or {}),"ocr_paper_restore":False}
    out=target.copy(); count,labels,stats,_=cv2.connectedComponentsWithStats((mask>0).astype(np.uint8),8)
    restored=0; fallback=0
    for lab in range(1,count):
        x,y,bw,bh,area=[int(v) for v in stats[lab]]
        if area<=0: continue
        comp=labels==lab
        radius=max(6,min(20,int(round(max(bw,bh)*0.75))))
        local=cv2.dilate(comp.astype(np.uint8),cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(radius*2+1,radius*2+1)),iterations=1)>0
        local &= sel & (~comp)
        # Bright/neutral samples reject panel lines, hair and manga ink.
        good=local & (gray>=195) & (hsv[...,1]<=55)
        pixels=target[good]
        if len(pixels)<8:
            pixels=target[local & (gray>=180) & (hsv[...,1]<=70)]
        if len(pixels)<4:
            fallback+=area; continue
        color=np.median(pixels,axis=0).astype(np.uint8)
        out[comp]=color; restored+=area
    if fallback:
        missing=(mask>0)&np.all(out==target,axis=2)
        if np.any(missing):
            # Fall back only for components without a safe paper ring; paste only
            # the requested pixels so no triangular expansion can escape mask.
            repaired,_=mask_ops.clean_manual_target_text(target,missing.astype(np.uint8)*255,bbox=bbox)
            out[missing]=repaired[missing]
    return out,{
        "mode":"ocr_local_paper_restore",
        "pixels":int(cv2.countNonZero(mask)),
        "restored_pixels":int(restored),
        "fallback_pixels":int(fallback),
        "ocr_paper_restore":True,
    }


def apply_region_action(current: np.ndarray, target: np.ndarray, source: np.ndarray,
                        project: dict[str, Any], row: dict[str, Any], cfg: Any,
                        *, page_dir: str | Path | None = None,
                        repaired_background_mask: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, Any]]:
    mode = str(row.get("mode") or "").strip().lower()
    if mode not in REGION_MODES:
        raise ValueError(f"unknown region action: {mode}")
    h, w = target.shape[:2]
    out = current.copy(); clear = np.zeros((h, w), np.uint8); layer = np.zeros((h, w, 4), np.uint8)

    # Brush reveal commits are sparse exact-preview patches.  They deliberately
    # do not require a rectangle selection: the painted alpha itself is the
    # authority mask and may span arbitrary disconnected parts of the page.
    if mode in {"region_brush_reveal", "region_lama_repair", "region_move_scale"}:
        root = Path(page_dir) if page_dir is not None else None
        name = str(row.get("reveal_patch_file") or "").strip()
        box = [int(v) for v in list(row.get("reveal_patch_bbox") or row.get("target_bbox") or [])]
        if root is None or not name or len(box) != 4:
            raise ValueError("涂抹揭示补丁缺少文件或范围")
        x0, y0, x1, y1 = box
        x0=max(0,min(w,x0)); x1=max(0,min(w,x1)); y0=max(0,min(h,y0)); y1=max(0,min(h,y1))
        if x1 <= x0 or y1 <= y0:
            raise ValueError("涂抹揭示补丁范围无效")
        patch_path = safe_page_artifact_path(root, name)
        if patch_path is None:
            raise ValueError("涂抹揭示补丁路径无效")
        patch = cv2.imread(str(patch_path), cv2.IMREAD_UNCHANGED)
        if patch is None or patch.ndim != 3 or patch.shape[2] != 4 or patch.shape[:2] != (y1-y0, x1-x0):
            raise ValueError("涂抹揭示补丁缺失或尺寸不一致")
        alpha = np.asarray(patch[:, :, 3], np.uint8).copy()
        mask_name = str(row.get("reveal_mask_file") or "").strip()
        if mask_name:
            mask_path = safe_page_artifact_path(root, mask_name)
            if mask_path is None:
                raise ValueError("涂抹揭示 authority mask 路径无效")
            authority = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
            if authority is None or authority.shape != alpha.shape:
                raise ValueError("涂抹揭示 authority mask 缺失或尺寸不一致")
            alpha[authority == 0] = 0
            patch = patch.copy(); patch[:, :, 3] = alpha
        if cv2.countNonZero(alpha) <= 0:
            raise ValueError("涂抹揭示补丁为空")
        base_roi = out[y0:y1, x0:x1].copy()
        out[y0:y1, x0:x1] = _alpha_composite(base_roi, patch[:, :, :3], alpha)
        layer[y0:y1, x0:x1] = patch
        # Do not report the brush alpha as a TARGET inpaint mask.  The sparse
        # patch already represents the exact top-layer transparency/cut-out;
        # feeding this alpha into review_base inpainting would unnecessarily
        # alter manga background underneath a reveal stroke.
        changed = np.any(out[y0:y1, x0:x1] != base_roi, axis=2)
        rec = {
            "id": str(row.get("id") or "region-brush-reveal"),
            "success": True,
            "mode": mode,
            "region_composite": True,
            "brush_reveal": mode == "region_brush_reveal",
            "move_scale": mode == "region_move_scale",
            "move_offset": list(row.get("move_offset") or []),
            "move_scale_pct": int(row.get("move_scale_pct", 100) or 100),
            "target_bbox": [x0,y0,x1,y1],
            "write_pixels": int(cv2.countNonZero(alpha)),
            "authority_pixels": int(cv2.countNonZero(alpha)),
            "changed_pixels": int(np.count_nonzero(changed)),
            "pixel_changed": bool(np.any(changed)),
            "idempotent_success": bool(cv2.countNonZero(alpha) > 0 and not np.any(changed)),
            "transparent_pixels": int(row.get("transparent_pixels", 0) or 0),
            "hole_pixels": int(row.get("hole_pixels", 0) or 0),
            "restore_pixels": int(row.get("restore_pixels", 0) or 0),
            "preview_patch_replayed": True,
            "diagnostics": {
                "sparse_patch": True,
                "patch_shape": [int(y1-y0), int(x1-x0)],
                **({
                    "transparent_policy": "cn_glyph_only",
                    "source_paper_or_background_revealed": False,
                } if row.get("transparent_policy") == "cn_glyph_only" else {}),
            },
        }
        return out, layer, clear, rec

    selection = selection_mask_from_row(row, (h, w))
    selected_px = int(cv2.countNonZero(selection))
    if selected_px <= 0:
        raise ValueError("区域工具没有有效选区")
    bbox = bbox_from_mask(selection)
    diag: dict[str, Any] = {"selection_pixels": selected_px, "selection_bbox": bbox}

    if mode == "region_transparent" and row.get("transparent_policy") == "cn_glyph_only":
        from .transparent_bubble_reveal import execute_transparent_bubble
        from .transparent_glyph_reveal import build_cn_glyph_only_plan, clip_cn_glyph_plan
        plan, policy = build_cn_glyph_only_plan(
            source, target, project, cfg, page_dir=page_dir,
            source_offset_x=int(row.get("source_offset_x", 0)),
            source_offset_y=int(row.get("source_offset_y", 0)),
        )
        if not plan.accepted:
            raise ValueError(f"中文字形透明处理未取得可信蒙版：{plan.reason}")
        glyph_pixels = clip_cn_glyph_plan(plan, selection)
        result = execute_transparent_bubble(plan, source, current, policy)
        alpha = 255 - result.jp_layer_rgba[:, :, 3]
        out = result.image_rgb
        layer[:, :, :3] = plan.aligned_source
        layer[:, :, 3] = alpha
        changed = np.any(out != current, axis=2)
        return out, layer, clear, {
            "id": str(row.get("id") or ""), "mode": mode, "success": True,
            "target_bbox": bbox, "selection_kind": str((row.get("selection_spec") or {}).get("kind", "rect")),
            "changed_pixels": int(np.count_nonzero(changed)), "pixel_changed": bool(np.any(changed)),
            "authority_pixels": int(np.count_nonzero(alpha)), "target_clear_pixels": 0,
            "outside_selection_changed_pixels": int(np.count_nonzero(changed & (selection == 0))),
            "diagnostics": {**diag, **result.diagnostics, "transparent_policy": "cn_glyph_only",
                            "selected_glyph_pixels": glyph_pixels, "ocr_used": False},
        }

    # Every raster review tool uses the same deterministic erase-before-write
    # rule for a proven white speech balloon. The selection chooses the balloon;
    # its inset semantic polygon becomes the complete replacement authority.
    if mode in {"region_direct_patch", "region_precise_mask", "region_hole_reveal", "region_transparent", "region_white_bubble"}:
        from .white_bubble_composite import apply_white_bubble_blank_first
        try:
            white_out, white_layer, white_clear, white_authority, white_diag = apply_white_bubble_blank_first(
                current, target, source, project, row, selection
            )
        except ValueError as exc:
            if mode == "region_white_bubble":
                raise
            diag["white_bubble_policy_deferred"] = str(exc)
        else:
            changed = np.any(white_out != current, axis=2)
            outside = int(np.count_nonzero(changed & (white_authority == 0)))
            if outside:
                raise RuntimeError(f"白底气泡工具越界写入 {outside} px")
            return white_out, white_layer, white_clear, {
                "id": str(row.get("id") or ""), "success": True, "mode": mode,
                "target_bbox": white_diag["bubble_bbox"], "selection_kind": "verified_white_bubble",
                "changed_pixels": int(np.count_nonzero(changed)), "pixel_changed": bool(np.any(changed)),
                "idempotent_success": not bool(np.any(changed)),
                "authority_pixels": int(cv2.countNonZero(white_authority)),
                "outside_selection_changed_pixels": 0,
                "target_clear_pixels": int(cv2.countNonZero(white_clear)),
                "diagnostics": {**diag, **white_diag, "user_selection_bbox": bbox,
                                "expanded_to_verified_bubble": True, "ocr_used": False},
            }

    if mode in {"region_direct_patch", "region_hole_reveal"}:
        roi = _roi_bounds(selection, halo=max(10, int(row.get("feather_px", 0) or 0) * 4))
        xa, ya, xb, yb = roi
        aligned_crop, identity = _aligned_source_roi(
            source, target.shape[:2], project, roi,
            source_offset_x=int(row.get("source_offset_x", 0) or 0),
            source_offset_y=int(row.get("source_offset_y", 0) or 0),
        )
        effective = selection[ya:yb, xa:xb].copy()
        if mode == "region_hole_reveal":
            inset = max(0, min(12, int(row.get("inset_px", 1) or 0)))
            if inset:
                k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (inset * 2 + 1, inset * 2 + 1))
                effective = cv2.erode(effective, k, iterations=1)
        feather_px = int(row.get("feather_px", 0 if mode == "region_direct_patch" else 1) or 0)
        blend_policy = row.get("feather_matched_background")
        local_background_blend = mode == "region_hole_reveal" and blend_policy == "screen_tone_v3"
        alpha_crop = effective if local_background_blend else _feather(effective, feather_px)
        target_crop = target[ya:yb, xa:xb]
        if mode == "region_hole_reveal":
            valid = aligned_source_coverage_roi(
                source.shape[:2], target.shape[:2], project, roi,
                source_offset_x=int(row.get("source_offset_x", 0) or 0),
                source_offset_y=int(row.get("source_offset_y", 0) or 0),
            )
            if local_background_blend:
                alpha_crop = feather_review_hole_background(aligned_crop, target_crop, effective, valid, feather_px)
                diag["feathered_background_pixels"] = int(
                    np.count_nonzero((effective > 0) & (valid > 0) & (alpha_crop < 255))
                )
                diag["outside_source_clipped_pixels"] = int(np.count_nonzero((effective > 0) & (valid == 0)))
            else:
                if feather_px > 0 and blend_policy:
                    alpha_crop = feather_matched_hole_background(
                        aligned_crop, target_crop, effective, alpha_crop, feather_px + 3,
                        screen_tone_aware=(blend_policy == "screen_tone_v2"),
                    )
                outside_source = (alpha_crop > 0) & (valid == 0)
                alpha_crop[outside_source] = 0
                diag["outside_source_clipped_pixels"] = int(np.count_nonzero(outside_source))
        current_crop = out[ya:yb, xa:xb].copy()
        out[ya:yb, xa:xb] = _alpha_composite(current_crop, aligned_crop, alpha_crop)
        layer_crop = _layer_from_rgb(aligned_crop, alpha_crop); layer[ya:yb, xa:xb] = layer_crop
        diag.update({
            "identity_pixel_lock": bool(identity), "write_pixels": int(cv2.countNonZero(alpha_crop)),
            "inset_px": int(row.get("inset_px", 0) or 0), "roi_fast_path": True,
            "roi_bbox": [xa, ya, xb, yb], "roi_fraction": float(((xb-xa)*(yb-ya))/max(1,h*w)),
        })

    elif mode == "region_precise_mask":
        halo = _precise_mask_roi_halo(selection, cfg)
        roi = _roi_bounds(selection, halo=halo); xa, ya, xb, yb = roi
        aligned_crop, identity = _aligned_source_roi(
            source, target.shape[:2], project, roi,
            source_offset_x=int(row.get("source_offset_x", 0) or 0),
            source_offset_y=int(row.get("source_offset_y", 0) or 0),
        )
        target_crop = target[ya:yb, xa:xb]
        selection_crop = selection[ya:yb, xa:xb]
        renderer, cfg_obj, renderer_owner = _precise_region_engine(project, cfg)
        rendered_crop, write_crop, src_crop, raw_diag = renderer(
            aligned_crop, target_crop, selection_crop, cfg_obj
        )
        raw_diag = dict(raw_diag or {})
        first_failure_diag = dict(raw_diag)
        first_reason = str(raw_diag.get("reason") or "精准蒙版区域处理失败")
        manual_threshold_retry = False
        manual_threshold_retry_succeeded = False
        # Automatic Precise has intentionally conservative minimum-ink gates.
        # A human Region is already authoritative, so retry *only* threshold-like
        # failures with a cloned config whose minimum evidence is one pixel.  This
        # never mutates cfg_obj and therefore cannot weaken whole-page automation.
        if rendered_crop is None and first_reason in {"insufficient_source_ink", "insufficient_target_ink"}:
            manual_threshold_retry = True
            relaxed_cfg = _manual_precise_relaxed_cfg(cfg_obj)
            rendered_crop, write_crop, src_crop, retry_diag = renderer(
                aligned_crop, target_crop, selection_crop, relaxed_cfg
            )
            retry_diag = dict(retry_diag or {})
            if rendered_crop is not None:
                manual_threshold_retry_succeeded = True
                raw_diag = retry_diag
            else:
                # If the Precise detector still cannot form a mask, fall back to
                # the detector-independent manual text extractor.  This is not a
                # Direct/full-rectangle paste: TARGET background stays authoritative.
                fb = _precise_manual_transparent_fallback(
                    current, target, source, project, row, cfg, page_dir=page_dir,
                    original_reason=str(retry_diag.get("reason") or first_reason),
                    original_diag={
                        "first": first_failure_diag,
                        "relaxed_retry": retry_diag,
                    },
                )
                if fb is not None:
                    return fb
                raw_diag = retry_diag or first_failure_diag
        if rendered_crop is None:
            reason = str((raw_diag or {}).get("reason") or first_reason or "精准蒙版区域处理失败")
            if reason in {"insufficient_source_ink", "insufficient_target_ink"}:
                reason = "manual_precise_no_text_authority"
            raise ValueError(reason)
        write_crop = cv2.bitwise_and(np.asarray(write_crop, np.uint8), selection_crop)
        src_crop = cv2.bitwise_and(np.asarray(src_crop, np.uint8), selection_crop)
        clear_crop = cv2.bitwise_and(
            np.asarray((raw_diag or {}).get("clear_mask", np.zeros_like(selection_crop)), np.uint8), selection_crop
        )
        # Do not rely on one private renderer always including clear pixels in
        # its write mask.  Region composition owns the linkage contract: every
        # selected TARGET-clear pixel and every SOURCE-write pixel is applied to
        # the *current reviewed result*, while everything else stays untouched.
        use = (write_crop > 0) | (clear_crop > 0)
        out_roi = out[ya:yb, xa:xb].copy(); out_roi[use] = rendered_crop[use]; out[ya:yb, xa:xb] = out_roi
        clear[ya:yb, xa:xb] = clear_crop
        layer_crop = _layer_from_rgb(aligned_crop, src_crop); layer[ya:yb, xa:xb] = layer_crop
        clean_diag = {k:v for k,v in dict(raw_diag or {}).items() if not isinstance(v, np.ndarray)}
        diag.update(clean_diag)
        diag.update({
            "manual_open_text_box": True, "identity_pixel_lock": bool(identity),
            "renderer_owner": renderer_owner,
            "write_pixels": int(cv2.countNonZero(write_crop)), "ocr_used": False,
            "roi_fast_path": True, "roi_bbox": [xa, ya, xb, yb], "roi_halo": int(halo),
            "roi_fraction": float(((xb-xa)*(yb-ya))/max(1,h*w)),
            "manual_threshold_retry": bool(manual_threshold_retry),
            "manual_threshold_retry_succeeded": bool(manual_threshold_retry_succeeded),
            "automatic_thresholds_unchanged": True,
        })
        if manual_threshold_retry:
            diag["automatic_failure"] = {
                k: v for k, v in first_failure_diag.items() if not isinstance(v, np.ndarray)
            }

    elif mode == "region_transparent":
        local_ops = _transparent_region_ops(project)
        request = deepcopy(row); request["mode"] = "effect_text"
        masks = local_ops.build_manual_effect_masks(source, target, project, request, cfg)
        src_mask = cv2.bitwise_and(np.asarray(masks.source_mask, np.uint8), selection)
        # Manual transparent rectangles must support the same light-on-dark
        # lettering as the brush. Otherwise a dark balloon has no authority
        # and commit rolls back after successfully saving preceding strokes.
        from .region_brush_reveal import _light_text_mask
        lx,ly,rx,ry=_roi_bounds(selection,halo=64)
        light_source=np.zeros_like(selection)
        light_source[ly:ry,lx:rx], _ = _light_text_mask(masks.aligned_source[ly:ry,lx:rx])
        light_source = cv2.bitwise_and(light_source * 255, selection)
        src_mask = cv2.bitwise_or(src_mask, light_source)
        outlined_source=_outlined_source_glyphs(masks.aligned_source,selection,src_mask,target)
        if outlined_source is not None:
            src_mask=outlined_source
        if outlined_source is None:
            src_mask = cv2.bitwise_or(src_mask, light_source)
        source_paper_filtered=False
        semantic_source = _semantic_text_scope(project, 'source', selection.shape, selection, row)
        if np.any(semantic_source):
            semantic_pixels=masks.aligned_source[semantic_source>0]
            if (np.mean((semantic_pixels.min(1)>=230)&(np.ptp(semantic_pixels,axis=1)<=24))>.45
                    and np.median(semantic_pixels)>=220):
                # A partial outlined run on white artwork must not prevent
                # complete semantic ink recovery (large strokes may merge
                # with paper and disappear from the paired-difference seed).
                outlined_source=None
        if outlined_source is None:
            xa,ya,xb,yb=_roi_bounds(selection,halo=64)
            scope=selection[ya:yb,xa:xb]
            sc=masks.aligned_source[ya:yb,xa:xb]
            tc=target[ya:yb,xa:xb]
            use=scope>0
            if np.any(semantic_source):
                use &= semantic_source[ya:yb,xa:xb]>0
            source_white=(sc.min(2)>=230)&(np.ptp(sc,axis=2)<=24)
            target_neutral=(np.ptp(tc,axis=2)<=24)
            if (np.mean(source_white[use])>(.45 if np.any(semantic_source) else .65) and np.mean(target_neutral[use])>.70
                    and (np.any(semantic_source) or np.median(tc[use])<200)):
                from .region_brush_reveal import _source_text_ink_layer
                coverage,_foreground=_source_text_ink_layer(sc,scope=scope)
                semantic_ink=bool(np.any(semantic_source))
                strong=((sc.max(2)<140)&use&((coverage>.10)|semantic_ink)).astype(np.uint8)
                n,labels,stats,_=cv2.connectedComponentsWithStats(strong,8)
                keep=np.zeros(n,np.uint8)
                minimum=max(6,int(np.count_nonzero(use)*.00015))
                for k in range(1,n):
                    if stats[k,cv2.CC_STAT_AREA]>=minimum:keep[k]=1
                near=cv2.dilate(keep[labels],np.ones((3,3),np.uint8))>0
                evidence=((coverage>.02)|semantic_ink)&near&use&(sc.max(2)<235)
                src_mask[:]=0;src_mask[ya:yb,xa:xb]=evidence.astype(np.uint8)*255
                source_paper_filtered=True
        diag['source_white_backing_filtered']=source_paper_filtered
        target_scope = selection
        semantic_target = _semantic_text_scope(project, 'target', selection.shape, selection, row)
        if source_paper_filtered and np.any(semantic_source):
            if np.any(semantic_target):
                target_scope = semantic_target
            diag['semantic_paper_backing_scope'] = True
        clear_base = cv2.bitwise_and(np.asarray(masks.target_clear_mask, np.uint8), selection)
        clear, clear_diag = _strengthen_region_transparent_clear_mask(
            target, masks.aligned_source, src_mask, clear_base, selection
        )
        target_has_outlined_glyphs=False
        target_glyphs=np.zeros_like(selection)
        if cv2.countNonZero(src_mask):
            from .outlined_text_mask import outlined_target_text_mask
            xa,ya,xb,yb=_roi_bounds(selection,halo=24)
            target_crop=target[ya:yb,xa:xb]
            target_scope_crop=target_scope[ya:yb,xa:xb]
            scale=min(1.0,1152.0/max(target.shape[:2]))
            if scale < .85:
                small=cv2.resize(target_crop,None,fx=scale,fy=scale,interpolation=cv2.INTER_AREA)
                small_scope=cv2.resize(target_scope_crop,(small.shape[1],small.shape[0]),interpolation=cv2.INTER_NEAREST)
                target_glyph_roi=outlined_target_text_mask(small,scope=small_scope)
                target_glyph_roi=cv2.resize(target_glyph_roi,(target_crop.shape[1],target_crop.shape[0]),interpolation=cv2.INTER_NEAREST)
            else:
                target_glyph_roi=outlined_target_text_mask(target_crop,scope=target_scope_crop)
            if np.any(target_glyph_roi):
                # Gray halftone differences near the lane are background, not
                # Japanese strokes. Prefer proven outlined glyphs to the broad
                # paired-difference corridor on these textured backgrounds.
                clear[:]=0;clear[ya:yb,xa:xb]=target_glyph_roi
                target_glyphs[ya:yb,xa:xb]=target_glyph_roi
                clear_diag['authority_policy']='outlined_target_glyphs_only'
                clear_diag['final_target_clear_pixels']=int(np.count_nonzero(clear))
                target_has_outlined_glyphs=True
            # Koharu's detector mask can retain small ruby kana that do not
            # form a large enough white-outline component for the raster
            # detector. The manually drawn selection remains the write bound.
            from .outlined_text_mask import trusted_project_text_mask
            trusted_text=trusted_project_text_mask(project,selection.shape)
            trusted_text=cv2.bitwise_and(trusted_text,target_scope)
            trusted_pixels=int(cv2.countNonZero(trusted_text))
            if trusted_pixels:
                clear=cv2.bitwise_or(clear,trusted_text)
                target_glyphs=cv2.bitwise_or(target_glyphs,trusted_text)
                clear_diag['trusted_project_text_pixels']=trusted_pixels
                clear_diag['authority_policy']='koharu_foreground_plus_outlined_glyphs'
                clear_diag['final_target_clear_pixels']=int(cv2.countNonZero(clear))
        light_target=np.zeros_like(selection)
        light_target[ly:ry,lx:rx], _ = _light_text_mask(target[ly:ry,lx:rx])
        if np.count_nonzero(light_source) >= .75 * max(1, np.count_nonzero(src_mask)):
            # On a dark white-lettering field the generic dark-stroke lane
            # finds halftone texture instead of Japanese. Only light glyphs
            # grant cleanup authority in this polarity.
            clear = cv2.bitwise_and(
                cv2.dilate(light_target * 255, np.ones((3, 3), np.uint8)), selection
            )
        else:
            clear = cv2.bitwise_or(clear, cv2.bitwise_and(light_target * 255, selection))
        flat_clear = np.zeros_like(clear); flat_domain = np.zeros_like(clear); flat_paper = None
        if cv2.countNonZero(src_mask):
            flat_clear, flat_domain, flat_paper, flat_diag = _manual_flat_colour_clear(target, selection)
            clear = cv2.bitwise_or(clear, flat_clear)
            if flat_paper is not None:
                # A proven paper container does not authorize edits to its
                # neighbouring rays, hair or background, even if the rectangle
                # and paired-diff masks include those few nonpaper pixels.
                clear = cv2.bitwise_and(clear, flat_domain)
                src_mask = cv2.bitwise_and(src_mask, flat_domain)
                # A closed coloured field may also contain a shared drawing
                # line. Keep coincident dark SOURCE/TARGET structure instead of
                # erasing it as a lettering hole. Coincident Chinese ink is
                # harmless here: the SOURCE foreground is reapplied below.
                source_dark = (masks.aligned_source.max(axis=2) < 160).astype(np.uint8)
                source_near = cv2.dilate(source_dark, np.ones((5, 5), np.uint8)) > 0
                translated_near = cv2.dilate((src_mask > 0).astype(np.uint8), np.ones((7, 7), np.uint8)) > 0
                target_dark = (target.max(axis=2) < 160) & (flat_domain > 0) & (selection > 0)
                _n, components, component_stats, _ = cv2.connectedComponentsWithStats(
                    target_dark.astype(np.uint8), 8
                )
                shared_ink = np.zeros_like(target_dark)
                # Pixel-wise coincidences between unrelated Chinese/Japanese
                # strokes are not shared artwork. Preserve only a complete
                # TARGET component almost wholly explained by SOURCE structure.
                for component in range(1, _n):
                    cx, cy, cw, ch, area = component_stats[component]
                    local = components[cy:cy+ch, cx:cx+cw] == component
                    overlap = np.count_nonzero(local & source_near[cy:cy+ch, cx:cx+cw])
                    translated_overlap = np.any(local & translated_near[cy:cy+ch, cx:cx+cw])
                    if area >= 4 and overlap / float(area) >= 0.90 and not translated_overlap:
                        shared_ink[cy:cy+ch, cx:cx+cw] |= local
                clear[shared_ink] = 0
                flat_diag["shared_dark_structure_preserved_pixels"] = int(np.count_nonzero(shared_ink))
            clear_diag["flat_colour_container"] = flat_diag
        # Re-assert the explicit manual authority boundary after every recovery
        # stage.  This remains a TARGET-background-preserving operation: unlike
        # brush reveal, we do not replace the whole corridor with SOURCE pixels.
        clear = cv2.bitwise_and(clear, target_scope)
        if target_has_outlined_glyphs and ((source_paper_filtered and np.any(semantic_source)) or np.any(semantic_target)):
            # Tiny ruby kana may sit beside the main outlined run and be absent
            # from Koharu's foreground. Recover whole compact ink components;
            # boundary-connected hair and large illustration components cannot
            # grant cleanup authority.
            xa,ya,xb,yb=_roi_bounds(target_scope,halo=1)
            gray=cv2.cvtColor(target[ya:yb,xa:xb],cv2.COLOR_BGR2GRAY)
            gate=(semantic_target if np.any(semantic_target) else target_scope)[ya:yb,xa:xb]>0
            seed=clear[ya:yb,xa:xb]
            near=cv2.dilate(seed,np.ones((21,21),np.uint8))>0
            boundary=gate & (cv2.erode(gate.astype(np.uint8),np.ones((3,3),np.uint8))==0)
            n,labels,stats,_=cv2.connectedComponentsWithStats(((gray<170)&gate).astype(np.uint8),8)
            extra=np.zeros_like(seed)
            for k in range(1,n):
                x,y,bw,bh,area=map(int,stats[k])
                if not 2<=area<=2000 or max(bw,bh)>100:
                    continue
                comp=labels[y:y+bh,x:x+bw]==k
                if np.any(comp & boundary[y:y+bh,x:x+bw]) or not np.any(comp & near[y:y+bh,x:x+bw]):
                    continue
                extra[y:y+bh,x:x+bw][comp]=255
            extra=cv2.dilate(extra,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(7,7)))
            seed[:]=cv2.bitwise_or(seed,extra & target_scope[ya:yb,xa:xb])
            clear_diag['compact_ruby_recovery_pixels']=int(cv2.countNonZero(extra))
        outlined_neutral = bool(outlined_source is not None and target_has_outlined_glyphs
            and np.mean(np.ptp(target[selection > 0], axis=1) <= 24) > .95
            and np.median(target[selection > 0]) < 200)
        if outlined_neutral:
            # Small ruby and disconnected white contour fragments can lack a
            # closed black core. Recover only compact bright components touching
            # the proven TARGET text run; never a panel/paper component.
            xa,ya,xb,yb=_roi_bounds(selection,halo=1)
            crop=target[ya:yb,xa:xb]
            gate=selection[ya:yb,xa:xb]>0
            seed=clear[ya:yb,xa:xb]
            near=cv2.dilate(seed,np.ones((65,65),np.uint8))>0
            n,labels,stats,_=cv2.connectedComponentsWithStats(((crop.min(2)>=220)&gate).astype(np.uint8),8)
            recovered=0
            for k in range(1,n):
                x,y,bw,bh,area=map(int,stats[k])
                if not 2<=area<=12000 or max(bw,bh)>400 or min(bw,bh)>160:
                    continue
                comp=labels[y:y+bh,x:x+bw]==k
                if x == 0 or y == 0 or x+bw == crop.shape[1] or y+bh == crop.shape[0]:
                    continue
                if np.any(comp & near[y:y+bh,x:x+bw]):
                    # Include enclosed dark kana too. Clearing only its white
                    # ring leaves the ink as a conditioning cue for LaMa.
                    holes=cv2.copyMakeBorder((~comp).astype(np.uint8),1,1,1,1,cv2.BORDER_CONSTANT,value=1)
                    cv2.floodFill(holes,None,(0,0),0)
                    seed[y:y+bh,x:x+bw][comp | (holes[1:-1,1:-1]>0)]=255
                    recovered+=area
            clear_diag['disconnected_target_rim_pixels']=recovered
        if (source_paper_filtered or outlined_neutral) and target_has_outlined_glyphs and cv2.countNonZero(clear):
            # Resampling can leave a faint outer edge just beyond the detected
            # Japanese white rim. If LaMa sees that remnant beside a tight mask,
            # it hallucinates a pale blob in screentone. Extend cleanup only
            # a small halo into neutral background; never grow
            # through black line art, colour, or outside the user's
            # manual selection.
            xa,ya,xb,yb=_roi_bounds(selection,halo=3)
            clear_roi=clear[ya:yb,xa:xb]
            selection_roi=selection[ya:yb,xa:xb]>0
            target_crop=target[ya:yb,xa:xb]
            halo_px = 7 if np.any(semantic_source) or outlined_neutral else 3
            grown=cv2.dilate(clear_roi,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(2*halo_px+1,2*halo_px+1)))
            shell=(grown>0)&(clear_roi==0)&selection_roi
            target_gray=cv2.cvtColor(target_crop,cv2.COLOR_BGR2GRAY)
            neutral=(np.ptp(target_crop,axis=2)<=24)
            safe_background=neutral&(target_gray>=40)&((target_gray<=245) | bool(np.any(semantic_source)) | outlined_neutral)
            added=shell&safe_background
            clear_roi[added]=255
            clear_diag['target_background_halo_pixels']=int(np.count_nonzero(added))
            clear_diag['target_background_halo_px']=halo_px
            clear_diag['final_target_clear_pixels']=int(cv2.countNonZero(clear))
        repaired=np.zeros_like(selection,dtype=bool)
        clear_target=bool(row.get('auto_clear_target',True))
        if not clear_target:
            clear[:]=0
        if repaired_background_mask is not None:
            if repaired_background_mask.shape!=selection.shape:
                raise ValueError('repaired background mask shape mismatch')
            repaired=(repaired_background_mask>0)&(selection>0)
            clear[repaired]=0
        diag['preserved_repaired_background_pixels']=int(np.count_nonzero(repaired))
        # Build a canonical TARGET-derived base for this region.  Never add the
        # SOURCE text delta to the *current* reviewed raster: doing so made a
        # repeated identical region action progressively darker/thicker.
        canonical_base = target.copy() if clear_target else current.copy()
        canonical_base[repaired]=current[repaired]
        if cv2.countNonZero(clear):
            if flat_paper is not None and not np.any((clear > 0) & (flat_domain == 0)):
                cleaned = target.copy(); cleaned[clear > 0] = flat_paper
                clean_diag = {"mode": "verified_flat_colour_fill", "model_invoked": False,
                              "background_policy": "exact_target_paper_before_source_ink"}
            else:
                cleaned, clean_diag = local_ops.clean_manual_target_text(target, clear, bbox=bbox)
            if flat_paper is not None:
                cleaned[(clear > 0) & (flat_domain > 0)] = flat_paper
            use = clear > 0
            out[use] = cleaned[use]
            canonical_base[use] = cleaned[use]
            diag["target_cleanup"] = clean_diag
        if cv2.countNonZero(src_mask):
            alpha_u8 = _feather(src_mask, int(row.get("feather_px", 0) or 0))
            write = alpha_u8 > 0
            paper_safe, paper_diag = _neutral_paper_selection(canonical_base, selection)
            if outlined_source is not None or source_paper_filtered or np.any(repaired) or np.any(light_source):
                # A white outline is part of the lettering. Copy its exact
                # SOURCE raster, never a brightness delta against old Japanese
                # or the gray scan background around the glyph.
                canonical=_alpha_composite(canonical_base,masks.aligned_source,alpha_u8)
                delta_diag={'mode':'exact_outlined_source_raster','source_exact_pixels':int(np.count_nonzero(write)),
                            'source_exact_byte_match':bool(int(row.get('feather_px',0) or 0)==0 and np.array_equal(canonical[write],masks.aligned_source[write]))}
                if outlined_source is None:delta_diag['mode']='exact_light_source_raster' if np.any(light_source) else 'exact_source_raster_over_repaired_background'
                if source_paper_filtered and target_has_outlined_glyphs:
                    # A white SOURCE page has no visible rim around black
                    # lettering. Copying its paper would create a rectangle;
                    # copying only its ink can make the text disappear on
                    # TARGET's dark screentone. Rebuild a narrow white rim
                    # from TARGET's measured outline width, around confirmed
                    # SOURCE text strokes only.
                    tx0,ty0,tx1,ty1=_roi_bounds(selection,halo=8)
                    target_crop=target[ty0:ty1,tx0:tx1]
                    clear_crop=clear[ty0:ty1,tx0:tx1]>0
                    target_gray=cv2.cvtColor(target_crop,cv2.COLOR_BGR2GRAY)
                    target_ink=clear_crop&(target_gray<170)
                    target_rim=clear_crop&(target_gray>=220)
                    outline_radius=0
                    if np.any(target_ink) and np.any(target_rim):
                        distance=cv2.distanceTransform((~target_ink).astype(np.uint8),cv2.DIST_L2,3)
                        widths=distance[target_rim]
                        widths=widths[(widths>=1.0)&(widths<=10.0)]
                        if widths.size:
                            outline_radius=int(np.clip(round(float(np.percentile(widths,65))),1,6))
                    if outline_radius<=0:
                        outline_radius=3
                    source_crop=masks.aligned_source[ty0:ty1,tx0:tx1]
                    source_gray=cv2.cvtColor(source_crop,cv2.COLOR_BGR2GRAY)
                    source_core=((src_mask[ty0:ty1,tx0:tx1]>0)&(source_gray<190)).astype(np.uint8)
                    if np.any(source_core):
                        diameter=2*outline_radius+1
                        expanded=cv2.dilate(
                            source_core,
                            cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(diameter,diameter)),
                        )>0
                        source_support=src_mask[ty0:ty1,tx0:tx1]>0
                        manual_scope=selection[ty0:ty1,tx0:tx1]>0
                        rim=expanded&~source_support&manual_scope
                        local=canonical[ty0:ty1,tx0:tx1]
                        local[rim]=255
                        canonical[ty0:ty1,tx0:tx1]=local
                        alpha_crop=alpha_u8[ty0:ty1,tx0:tx1]
                        alpha_crop[rim]=255
                        alpha_u8[ty0:ty1,tx0:tx1]=alpha_crop
                        write=alpha_u8>0
                        paper_diag['synthesized_outline_pixels']=int(np.count_nonzero(rim))
                        paper_diag['target_outline_radius_px']=outline_radius
                        delta_diag['mode']='source_raster_with_target_style_outline'
                paper_diag['policy']=delta_diag['mode']
            elif paper_safe:
                # Match the successful brush-reveal contract: on white/neutral
                # paper the SOURCE pixels themselves contain the correct glyph
                # antialiasing.  Do not dilate, threshold, outline, or re-render
                # them.  For the normal feather=0 case this is byte-for-byte
                # SOURCE fidelity inside the confirmed text authority mask.
                canonical = _alpha_composite(canonical_base, masks.aligned_source, alpha_u8)
                delta_diag = {
                    "mode": "exact_source_raster",
                    "source_exact_pixels": int(np.count_nonzero(write)),
                    "source_exact_byte_match": bool(
                        int(row.get("feather_px", 0) or 0) == 0
                        and np.array_equal(canonical[write], masks.aligned_source[write])
                    ),
                }
            else:
                # Colour/artwork backgrounds keep TARGET authoritative, but the
                # result is still computed from the fixed TARGET base.  Writing
                # this canonical raster makes replay idempotent instead of
                # accumulating the dark text delta on every repeated commit.
                bg = local_ops.estimate_source_background(masks.aligned_source, masks.source_mask)
                alpha = alpha_u8.astype(np.float32) / 255.0
                canonical, delta_diag = local_ops.composite_source_text_delta(
                    canonical_base, masks.aligned_source, src_mask,
                    source_background=bg, alpha=alpha,
                )
            out[write] = canonical[write]
            layer = _layer_from_rgb(canonical, alpha_u8)
            diag["delta_composite"] = delta_diag
            diag["source_fidelity"] = {
                **paper_diag,
                "idempotent_canonical_base": True,
                "write_pixels": int(np.count_nonzero(write)),
            }
        diag["transparent_clear_authority"] = clear_diag
        diag.update({
            "source_pixels": int(cv2.countNonZero(src_mask)),
            "target_clear_pixels": int(cv2.countNonZero(clear)),
            "target_clear_base_pixels": int(cv2.countNonZero(clear_base)),
            "ocr_used": False,
            "renderer_owner": "mask_replace",
        })

    elif mode == "region_ocr":
        text = str(row.get("render_text") or row.get("ocr_text") or "").strip()
        if not text:
            raise ValueError("OCR 区域没有可排版的中文文本")
        clear = _refine_ocr_clear_mask(target, selection, _polygon_mask((h, w), list(row.get("target_ocr_polygons") or [])))
        if cv2.countNonZero(clear):
            cleaned, clean_diag = _clean_region_ocr_target(target, clear, selection, bbox)
            use = clear > 0; out[use] = cleaned[use]; diag["target_cleanup"] = clean_diag
        lcfg = cfg.lettering.model_copy(deep=True)
        lcfg.orientation = str(row.get("orientation") or "auto")
        font_path = str(row.get("font_path") or "").strip()
        if font_path:
            lcfg.font_path = font_path
        font_size = int(row.get("font_size") or 0)
        if font_size > 0:
            lcfg.min_font_size = font_size; lcfg.max_font_size = font_size; lcfg.preferred_font_size = font_size
        columns = int(row.get("columns") or 0)
        if columns > 0:
            lcfg.preferred_columns = columns
        if str(row.get("line_break_mode") or "smart") in {"smart", "balanced", "source"}:
            lcfg.line_break_mode = str(row.get("line_break_mode") or "smart")
        if str(row.get("layout_mode") or "smart_scaling") in {"strict", "smart_scaling", "balloon_fill"}:
            lcfg.layout_mode = str(row.get("layout_mode") or "smart_scaling")
        x0, y0, x1, y1 = bbox
        unit = TextUnit(
            id=str(row.get("id") or "region-ocr"), polygon=[(x0,y0),(x1,y0),(x1,y1),(x0,y1)],
            block_ids=[], text=text, confidence=float(row.get("confidence") or 1.0), kind="speech", reading_order=0,
            bubble_id=None, meta={"manual_region_ocr": True, "box_locked": True},
        )
        lr = fit_text(target.shape[:2], selection, unit, text, lcfg)
        if not lr.success or lr.text_mask is None:
            raise ValueError(str(lr.reason or "OCR 区域排版失败"))
        before = out.copy(); out = composite_text(out, lr, lcfg)
        text_mask = cv2.bitwise_and(np.asarray(lr.text_mask, np.uint8), selection)
        # composite_text is constrained by fit mask, but enforce selection again
        # so a future renderer change cannot leak outside the explicit manual ROI.
        outside = selection == 0; out[outside] = before[outside]
        layer = np.zeros((h, w, 4), np.uint8); use = text_mask > 0; layer[use, :3] = out[use]; layer[use, 3] = text_mask[use]
        diag.update({"text": text, "text_pixels": int(cv2.countNonZero(text_mask)), "font_path": lr.font_path, "font_size": int(lr.font_size), "orientation": lr.orientation, "ocr_used": True})
        # Clear the whole verified balloon beneath the new OCR glyphs, including
        # Japanese columns outside the user's smaller typesetting rectangle.
        from .white_bubble_composite import compose_white_bubbles
        white = compose_white_bubbles(target, out, None, project.get("target_bubbles", []),
                                      text_rgba=cv2.cvtColor(layer, cv2.COLOR_BGRA2RGBA))
        if white.diagnostics["applied"]:
            out = white.image
            clear = np.maximum(clear, white.clear_mask)
            selection = np.maximum(selection, white.clear_mask)
            diag["white_bubble_blank_first"] = white.diagnostics

    changed = np.any(out != current, axis=2)
    outside_changed = int(np.count_nonzero(changed & (selection == 0)))
    if outside_changed:
        raise RuntimeError(f"区域工具越界写入 {outside_changed} px")

    # Success is an execution/authority contract, not a pixel-delta contract.
    # A manual region can be perfectly valid yet idempotent: e.g. the selected
    # SOURCE pixels are already present in the current review base, or a reviewer
    # intentionally reapplies the same operation.  Older code used
    # ``bool(np.any(changed))`` which wrote success=false for such rows; the
    # transaction then threw *after* the visual operation had already completed.
    # Keep the two concepts separate:
    #   - authority_pixels > 0 => the region action genuinely had something to do
    #   - changed_pixels > 0   => this replay changed the current raster
    # Empty authority remains a real failure and is not silently accepted.
    layer_alpha = layer[:, :, 3] if layer.ndim == 3 and layer.shape[2] >= 4 else np.zeros_like(clear)
    authority_mask = np.maximum(np.asarray(clear, np.uint8), np.asarray(layer_alpha, np.uint8))
    authority_pixels = int(cv2.countNonZero(authority_mask))
    pixel_changed = bool(np.any(changed))
    audit = {
        "id": str(row.get("id") or ""), "success": bool(authority_pixels > 0), "mode": mode,
        "target_bbox": bbox, "selection_kind": str((row.get("selection_spec") or {}).get("kind") or "rect"),
        "changed_pixels": int(np.count_nonzero(changed)), "pixel_changed": pixel_changed,
        "idempotent_success": bool(authority_pixels > 0 and not pixel_changed),
        "authority_pixels": authority_pixels,
        "outside_selection_changed_pixels": outside_changed,
        "target_clear_pixels": int(cv2.countNonZero(clear)), "diagnostics": diag,
    }
    if authority_pixels <= 0:
        audit["reason"] = "region_action_empty_authority"
    return out, layer, clear, audit


__all__ = ["REGION_MODES", "is_region_mode", "apply_region_action"]
