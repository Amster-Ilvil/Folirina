"""Move/scale an already-placed region inside the review workbench.

Qt-free core shared by the region editor GUI and its tests.  The interaction
mirrors the extraction-and-repaste result page (purple frame, drag inside to
move, drag a corner to scale uniformly about the centre, numeric offset /
percent controls): geometry therefore reuses ``scaled_box`` from the
roundtrip white-layer renderer instead of inventing a second convention.

Semantics (revised after user testing): the selection box is only a search
window, not the moved object.  Like BallonsTranslator text blocks /
IOPaint layers / the extraction page's transparent text layer, only the
foreground content inside the selection is lifted (glyphs, outlines,
connected backing, SFX), with a soft alpha matte; the rectangular
background inside the box stays behind.  The vacated footprint is exactly
that content alpha (dilated a couple of pixels), restored to background
(uniform paper colour when the surrounding ring is flat, Telea inpainting
on the local crop otherwise), and the content is composited at the new
geometry.  A selection that is essentially all foreground (a photo /
picture patch) falls back to moving the whole selection.

Performance: ``prepare_move_scale`` lifts content and restores the vacated
footprint once, on the selection crop only.  ``render_move_scale`` then
only resizes/blends the union crop per drag event -- no full-page copies,
no repeated inpainting.  The commit artefact is the same sparse BGRA
patch the brush-reveal tools persist, with binary authority alpha so
replay reproduces the preview pixel-for-pixel.
"""
from __future__ import annotations

import cv2
import numpy as np

from .roundtrip_white_layer import scaled_box

SCALE_MIN = 50
SCALE_MAX = 160


def clamp_scale(scale_pct: float) -> int:
    return int(max(SCALE_MIN, min(SCALE_MAX, round(float(scale_pct)))))


def transformed_box(box, offset, scale_pct, shape) -> list[int]:
    """New box for ``offset``/``scale_pct``, clamped inside the page."""
    h, w = int(shape[0]), int(shape[1])
    x0, y0, x1, y1 = [int(v) for v in box]
    scale = clamp_scale(scale_pct)
    a, b, c, d = scaled_box((x0, y0, x1, y1), ((x0 + x1) / 2, (y0 + y1) / 2),
                            (int(offset[0]), int(offset[1])), scale)
    bw, bh = c - a, d - b
    a = max(0, min(w - bw, a)); b = max(0, min(h - bh, b))
    return [int(a), int(b), int(a + bw), int(b + bh)]


def offset_scale_for_box(box, new_box) -> tuple[list[int], int]:
    """Inverse of :func:`transformed_box` for drag-driven geometry."""
    x0, y0, x1, y1 = [float(v) for v in box]
    a, b, c, d = [float(v) for v in new_box]
    scale = clamp_scale(100.0 * (c - a) / max(1.0, x1 - x0))
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    offset = [int(round((a + c) / 2 - cx)), int(round((b + d) / 2 - cy))]
    return offset, scale


def corner_scale_factor(box, corner: str, start, now) -> float:
    """Uniform scale factor for a corner drag (roundtrip canvas formula)."""
    a, b, c, d = [float(v) for v in box]
    cx, cy = (a + c) / 2, (b + d) / 2
    vx = (a if "l" in corner else c) - cx
    vy = (b if "t" in corner else d) - cy
    dx, dy = float(now[0]) - float(start[0]), float(now[1]) - float(start[1])
    return max(0.25, min(3.2, 1.0 + (dx * vx + dy * vy) / max(1.0, vx * vx + vy * vy)))


def _content_alpha(crop: np.ndarray, sel: np.ndarray) -> tuple[np.ndarray, dict]:
    """Soft foreground matte inside the selection crop, glyph-complete.

    Whole-component rule (manga-image-translator / BallonsTranslator style):
    extraction never cuts a stroke.  Strong-evidence seeds are classified
    per connected component (page structure -- bubble border arcs, panel
    lines, body contours -- stays behind), then every ink component that
    touches a kept seed is lifted *whole*, including anti-aliased edges
    and stroke fragments the deviation matte alone would drop.  A final
    ink-coverage self-check (>=99% of non-structure ink inside the
    selection) expands the lift to any missed ink component, and only if
    that still fails falls back to moving the whole selection rather than
    shredding glyphs.
    """
    h, w = sel.shape
    sel_area = int(np.count_nonzero(sel))
    # Kernel must exceed stroke width, not glyph/bubble size: too large a
    # kernel turns the inside band of a white bubble into "foreground".
    k = int(max(15, min(21, (min(h, w) // 10) | 1)))
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    img = crop.astype(np.int16)
    closing = cv2.morphologyEx(crop, cv2.MORPH_CLOSE, kernel).astype(np.int16)
    opening = cv2.morphologyEx(crop, cv2.MORPH_OPEN, kernel).astype(np.int16)
    dev = np.maximum(closing - img, img - opening).max(axis=2)
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    # Local-contrast ink: dark-on-light and light-on-dark strokes even
    # where dense glyph interiors have near-zero morphological deviation.
    blur = cv2.GaussianBlur(gray, (0, 0), 6).astype(np.int16)
    g = gray.astype(np.int16)
    ink_dark = (g < blur - 26) & (g < 205) & (blur > 70)
    ink_light = (g > blur + 26) & (g > 60) & (blur < 175)
    # Saturated colour content (SFX) with modest deviation.
    sat = crop.max(axis=2).astype(np.int16) - crop.min(axis=2).astype(np.int16)
    ink_color = (sat > 70) & (dev >= 14)
    ink = (ink_dark | ink_light | ink_color) & sel
    core = ((dev >= 28) | ink) & sel
    # Solid fills larger than the kernel (bold SFX, filled shapes) have
    # zero morphological deviation inside.  When the ring outside the
    # selection is a fairly uniform background, colour distance from it
    # is direct foreground evidence (also lifts white backing slabs).
    outside = ~sel
    ring_median = None
    if np.count_nonzero(outside) >= 64:
        ring = crop[outside].astype(np.float32)
        ring_std = float(np.mean(np.std(ring, axis=0)))
        ring_median = np.median(ring, axis=0)
        if ring_std <= 28.0:
            dist = np.max(np.abs(crop.astype(np.float32) - ring_median), axis=2)
            core |= (dist > max(40.0, 3.0 * ring_std)) & sel

    ys, xs = np.where(sel)
    sel_h = int(ys.max() - ys.min() + 1) if ys.size else h
    sel_w = int(xs.max() - xs.min() + 1) if xs.size else w
    boundary = sel & ~(cv2.erode(sel.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0)

    def classify(mask):
        """Label components on an eroded copy so thin deviation halos do
        not weld glyphs to the bubble border / body contours; a component
        is page structure when it is long, thin and touches the selection
        boundary (border arcs, panel lines), never when it is compact
        like a glyph column."""
        eroded = cv2.erode(mask.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
        if not np.any(eroded):
            eroded = mask
        n, labels, stats, _ = cv2.connectedComponentsWithStats(
            eroded.astype(np.uint8), 8)
        touching = set(np.unique(labels[boundary]).tolist())
        keep = np.zeros(n, bool)
        structure = np.zeros(n, bool)
        for i in range(1, n):
            area = int(stats[i, cv2.CC_STAT_AREA])
            bw = int(stats[i, cv2.CC_STAT_WIDTH]); bh = int(stats[i, cv2.CC_STAT_HEIGHT])
            if area < 8 and max(bw, bh) < 7:
                continue  # halftone dot / JPEG noise
            fill_ratio = area / max(1, bw * bh)
            if ((fill_ratio < 0.12 and max(bw, bh) > 60)
                    or (bw > 0.55 * sel_w and bh > 0.55 * sel_h and fill_ratio < 0.18)
                    or (i in touching and (bw > 0.7 * sel_w or bh > 0.7 * sel_h)
                        and fill_ratio < 0.22)):
                # Closed bubble/panel contour or long boundary-crossing
                # line: page structure, not placed content.  Glyph
                # columns/rows are far denser (fill ~0.4+).
                structure[i] = True
                continue
            keep[i] = True
        # Assign every mask pixel to the component its eroded seed belongs
        # to (nearest seed via dilation of the label image); pixels with
        # no seed nearby belong to dropped noise/structure.
        seed_labels = np.where(keep[labels], labels, 0)
        struct_labels = np.where(structure[labels], labels, 0)
        grown_keep = cv2.dilate((seed_labels > 0).astype(np.uint8),
                                np.ones((7, 7), np.uint8)) > 0
        grown_struct = cv2.dilate((struct_labels > 0).astype(np.uint8),
                                  np.ones((7, 7), np.uint8)) > 0
        kept = mask & grown_keep & ~grown_struct
        # A kept component that was welded to structure through the halo
        # keeps its own pixels; only the structure side is excluded.
        struct_px = mask & grown_struct & ~grown_keep
        return kept, struct_px

    # Ink-level structure: a bubble/panel border is one long low-fill
    # ink arc (fill ~0.03), while glyph ink components are dense
    # (fill >0.25).  Remove it (plus its deviation halo) before lifting
    # so the border never rides along as a white slab.
    ink_structure = np.zeros(sel.shape, bool)
    n_ink, ink_labels, ink_stats, _ = cv2.connectedComponentsWithStats(
        ink.astype(np.uint8), 8)
    for i in range(1, n_ink):
        area = int(ink_stats[i, cv2.CC_STAT_AREA])
        bw = int(ink_stats[i, cv2.CC_STAT_WIDTH]); bh = int(ink_stats[i, cv2.CC_STAT_HEIGHT])
        if max(bw, bh) > 90 and area < 0.12 * bw * bh:
            ink_structure |= ink_labels == i
    if np.any(ink_structure):
        halo = cv2.dilate(ink_structure.astype(np.uint8),
                          np.ones((5, 5), np.uint8)) > 0
        core = core & ~halo
    core, structure_px = classify(core)
    structure_px = structure_px | ink_structure
    if not np.any(core):
        return (np.where(sel, 255, 0).astype(np.uint8),
                {"lift_mode": "whole_selection_empty"}, np.zeros(sel.shape, bool))
    # Whole ink components: any ink component touching kept content is
    # lifted entire -- strokes, fragments and AA edges included.
    filled = core.copy()
    n, labels, stats, _ = cv2.connectedComponentsWithStats(ink.astype(np.uint8), 8)
    if n > 1:
        touching_kept = set(np.unique(labels[cv2.dilate(
            filled.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0]).tolist())
        for i in range(1, n):
            if i == 0 or i not in touching_kept:
                continue
            comp = labels == i
            if np.count_nonzero(comp & structure_px) > 0.5 * np.count_nonzero(comp):
                continue  # border/contour ink, stays behind
            filled |= comp
    # Enclosed interiors: background components that cannot reach the
    # selection boundary (glyph counters, hollow faces, backing slabs).
    bg = sel & ~filled
    n, labels, stats, _ = cv2.connectedComponentsWithStats(bg.astype(np.uint8), 4)
    if n > 1:
        border_labels = set(np.unique(labels[boundary]).tolist())
        if ring_median is None:
            ring_median = (np.median(crop[outside], axis=0)
                           if np.count_nonzero(outside) >= 32
                           else np.median(crop[sel], axis=0))
        for i in range(1, n):
            if i in border_labels:
                continue
            area = int(stats[i, cv2.CC_STAT_AREA])
            bw = int(stats[i, cv2.CC_STAT_WIDTH]); bh = int(stats[i, cv2.CC_STAT_HEIGHT])
            if area <= 900 and max(bw, bh) <= 56:
                filled[labels == i] = True
                continue
            if area > 0.55 * sel_area:
                continue
            mean = crop[labels == i].mean(axis=0)
            if float(np.max(np.abs(mean - ring_median))) <= 26.0:
                continue
            comp = (labels == i).astype(np.uint8)
            # Adjacent ink (including structure border excluded from the
            # lift) is the contour evidence: bright interior inside a
            # dark contour is bubble paper and stays behind.
            adjacent = (cv2.dilate(comp, np.ones((3, 3), np.uint8)) > 0) & ink
            if np.count_nonzero(adjacent) >= 16:
                if float(np.mean(gray[labels == i])) > 180.0 and float(np.mean(gray[adjacent])) < 100.0:
                    continue
            filled[labels == i] = True
    # Ink-coverage self-check: non-structure ink inside the selection
    # must be lifted essentially whole.  Expand to missed ink components
    # first; fall back to the whole selection only as a last resort.
    check_ink = ink & ~structure_px
    ink_total = int(np.count_nonzero(check_ink))
    ink_cov = 1.0
    if ink_total:
        ink_cov = float(np.count_nonzero(check_ink & filled)) / ink_total
        if ink_cov < 0.99:
            missed = check_ink & ~filled
            n, labels, stats, _ = cv2.connectedComponentsWithStats(
                missed.astype(np.uint8), 8)
            for i in range(1, n):
                if int(stats[i, cv2.CC_STAT_AREA]) >= 4:
                    filled[labels == i] = True
            ink_cov = float(np.count_nonzero(check_ink & filled)) / ink_total
        if ink_cov < 0.99:
            return (np.where(sel, 255, 0).astype(np.uint8), {
                "lift_mode": "whole_selection_ink_coverage",
                "ink_coverage": round(ink_cov, 4)}, np.zeros(sel.shape, bool))
    coverage = float(np.count_nonzero(filled)) / max(1, sel_area)
    if coverage > 0.88:
        return (np.where(sel, 255, 0).astype(np.uint8), {
            "lift_mode": "whole_selection_dense", "content_coverage": round(coverage, 3),
            "ink_coverage": round(ink_cov, 4)}, np.zeros(sel.shape, bool))
    # Soft matte only in a narrow band around kept content (AA edge);
    # every ink/content pixel itself is fully opaque -- no speckled holes.
    near = cv2.dilate(filled.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
    soft = np.clip((dev.astype(np.float32) - 10.0) / 32.0, 0.0, 1.0) * 255.0
    alpha = np.where(near & sel, soft, 0.0)
    alpha[filled] = 255.0
    alpha[structure_px] = 0.0
    return alpha.astype(np.uint8), {
        "lift_mode": "foreground", "content_coverage": round(coverage, 3),
        "ink_coverage": round(ink_cov, 4)}, structure_px


def _restore_footprint(base_crop: np.ndarray, footprint: np.ndarray) -> tuple[np.ndarray, str]:
    """Restore only the vacated content footprint inside a margin crop."""
    out = base_crop.copy()
    if not np.any(footprint):
        return out, "none"
    ring = cv2.dilate(footprint, np.ones((31, 31), np.uint8)) > 0
    ring &= ~(cv2.dilate(footprint, np.ones((7, 7), np.uint8)) > 0)
    if np.count_nonzero(ring) >= 64:
        pixels = base_crop[ring].astype(np.float32)
        if float(np.mean(np.std(pixels, axis=0))) <= 14.0:
            out[footprint > 0] = np.median(pixels, axis=0).astype(np.uint8)
            return out, "paper_median"
    grown = cv2.dilate(footprint, np.ones((5, 5), np.uint8))
    inpainted = cv2.inpaint(base_crop, grown, 6, cv2.INPAINT_TELEA)
    keep = grown > 0
    out[keep] = inpainted[keep]
    return out, "telea_inpaint"


def prepare_move_scale(base_bgr: np.ndarray, selection_mask: np.ndarray, box) -> dict:
    """Lift content + restore vacated footprint once (selection crop only)."""
    base = np.asarray(base_bgr)
    mask = np.asarray(selection_mask)
    if base.ndim != 3 or base.shape[2] != 3 or mask.shape != base.shape[:2]:
        raise ValueError("移动/缩放需要与当前结果同尺寸的选区蒙版")
    x0, y0, x1, y1 = [int(v) for v in box]
    h, w = base.shape[:2]
    x0, y0 = max(0, x0), max(0, y0); x1, y1 = min(w, x1), min(h, y1)
    if x1 - x0 < 3 or y1 - y0 < 3 or cv2.countNonZero(mask[y0:y1, x0:x1]) <= 0:
        raise ValueError("请先框选要移动/缩放的已贴区域")
    margin = 48
    mx0, my0 = max(0, x0 - margin), max(0, y0 - margin)
    mx1, my1 = min(w, x1 + margin), min(h, y1 + margin)
    crop = base[my0:my1, mx0:mx1]
    sel = mask[my0:my1, mx0:mx1] > 0
    alpha_full, lift_diag, structure_full = _content_alpha(crop, sel)
    # Content/restore are expressed in box coordinates for rendering.
    alpha = alpha_full[y0 - my0:y1 - my0, x0 - mx0:x1 - mx0].copy()
    footprint = cv2.dilate((alpha_full > 0).astype(np.uint8) * 255,
                           np.ones((5, 5), np.uint8))
    footprint[~sel] = 0
    # Never restore over page structure (bubble border arcs, panel
    # lines) that happens to sit near the lifted glyphs.
    footprint[structure_full] = 0
    restored_crop, restore_mode = _restore_footprint(crop, footprint)
    return {
        "base": base, "box": [x0, y0, x1, y1],
        "content": base[y0:y1, x0:x1].copy(), "alpha": alpha,
        "margin_box": [mx0, my0, mx1, my1], "restored_crop": restored_crop,
        "footprint": footprint,
        "diagnostics": {"restore_mode": restore_mode, **lift_diag,
                        "source_bbox": [x0, y0, x1, y1],
                        "moved_pixels": int(cv2.countNonZero(alpha))},
    }


def render_move_scale(state: dict, offset, scale_pct) -> dict:
    """Composite one geometry from a prepared state (union crop only)."""
    base = state["base"]; h, w = base.shape[:2]
    x0, y0, x1, y1 = state["box"]
    scale = clamp_scale(scale_pct)
    new_box = transformed_box([x0, y0, x1, y1], offset, scale, (h, w))
    eff_offset, eff_scale = offset_scale_for_box([x0, y0, x1, y1], new_box)
    if new_box == [x0, y0, x1, y1]:
        raise ValueError("位置和大小没有变化")
    content, alpha = state["content"], state["alpha"]
    a, b, c, d = new_box
    if (c - a, d - b) != (x1 - x0, y1 - y0):
        # Premultiplied resize: resizing colour and alpha separately lets
        # background paper bleed into thin strokes (speckled, washed-out
        # glyphs when scaling down); premultiplying keeps stroke colour
        # pure and alpha as true coverage.
        interp = cv2.INTER_AREA if scale < 100 else cv2.INTER_LINEAR
        t0 = (alpha.astype(np.float32) / 255.0)[..., None]
        premul = cv2.resize(content.astype(np.float32) * t0, (c - a, d - b),
                            interpolation=interp)
        alpha = cv2.resize(alpha, (c - a, d - b), interpolation=interp)
        t1 = np.maximum(alpha.astype(np.float32) / 255.0, 1e-6)[..., None]
        content = np.clip(premul / t1, 0, 255).astype(np.uint8)
    ux0, uy0 = min(x0, a), min(y0, b)
    ux1, uy1 = max(x1, c), max(y1, d)
    preview = base[uy0:uy1, ux0:ux1].copy()
    # Vacated footprint: paste restored pixels only where footprint is.
    mx0, my0, mx1, my1 = state["margin_box"]
    rx0, ry0 = max(ux0, mx0), max(uy0, my0)
    rx1, ry1 = min(ux1, mx1), min(uy1, my1)
    if rx1 > rx0 and ry1 > ry0:
        foot = state["footprint"][ry0 - my0:ry1 - my0, rx0 - mx0:rx1 - mx0] > 0
        dst = preview[ry0 - uy0:ry1 - uy0, rx0 - ux0:rx1 - ux0]
        src = state["restored_crop"][ry0 - my0:ry1 - my0, rx0 - mx0:rx1 - mx0]
        dst[foot] = src[foot]
    roi = preview[b - uy0:d - uy0, a - ux0:c - ux0].astype(np.float32)
    t = (alpha.astype(np.float32) / 255.0)[..., None]
    preview[b - uy0:d - uy0, a - ux0:c - ux0] = np.rint(
        roi * (1 - t) + content.astype(np.float32) * t).astype(np.uint8)
    # Binary authority: every pixel the preview changed (or owns) is
    # written verbatim on replay, so preview == committed result exactly.
    authority = np.zeros((uy1 - uy0, ux1 - ux0), np.uint8)
    if rx1 > rx0 and ry1 > ry0:
        foot = state["footprint"][ry0 - my0:ry1 - my0, rx0 - mx0:rx1 - mx0] > 0
        region = authority[ry0 - uy0:ry1 - uy0, rx0 - ux0:rx1 - ux0]
        region[foot] = 255
    moved = authority[b - uy0:d - uy0, a - ux0:c - ux0]
    moved[alpha > 0] = 255
    patch = np.dstack((preview, authority))
    return {
        "preview_crop": preview, "patch_box": [ux0, uy0, ux1, uy1],
        "patch": patch, "authority": authority, "new_box": new_box,
        "offset": eff_offset, "scale": eff_scale,
        "diagnostics": dict(state["diagnostics"]),
    }


def build_move_scale(base_bgr: np.ndarray, selection_mask: np.ndarray, box,
                     offset, scale_pct) -> dict:
    """One-shot prepare+render with a full-page ``preview`` (compat API)."""
    state = prepare_move_scale(base_bgr, selection_mask, box)
    result = render_move_scale(state, offset, scale_pct)
    preview = np.asarray(base_bgr).copy()
    ux0, uy0, ux1, uy1 = result["patch_box"]
    preview[uy0:uy1, ux0:ux1] = result["preview_crop"]
    result["preview"] = preview
    return result


__all__ = [
    "SCALE_MIN", "SCALE_MAX", "clamp_scale", "transformed_box",
    "offset_scale_for_box", "corner_scale_factor", "build_move_scale",
    "prepare_move_scale", "render_move_scale",
]
