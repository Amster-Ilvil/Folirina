"""Move/scale an already-placed region inside the review workbench.

Qt-free core shared by the region editor GUI and its tests.  The selection
box is only a search window, not the moved object (BallonsTranslator text
blocks / IOPaint layers / koharu lettering instances): only lettering
content inside the selection is lifted -- glyphs, outlines, connected
backing and SFX -- with a soft alpha matte, the vacated footprint is
restored to background, and the content is composited at the new geometry.

Content segmentation, in evidence order:

1. Replacement data when present: Koharu donor TEXT/EFFECT instances
   intersecting the selection are tight glyph seeds.  Solid lettering a
   detector missed is seeded by MR changed pixels (final vs Japanese
   original inside the binary mask).  Outline/backing is added by
   expanding into non-background components next to the seed, clipped to
   a band around it, plus whole uniform backing components whose
   boundary contrasts with the ring outside the mask (white backing on a
   dark curtain -- bubble paper, which matches that ring, is excluded).
2. Flat fallback (retained SFX / no replacement data): strong-contour
   barrier segmentation.  Background is the set of non-barrier components
   continuous with the ring outside the selection; glyph/SFX interiors
   enclosed by a contour (saturated fill, black outline) never join it,
   so solid strokes are lifted whole instead of shredding at the
   anti-aliased edge.  Ink components clipped by the selection box
   expand the working box first (whole-component rule).

The vacated plate is never sampled from the donor at the move offset
(that carried panel borders and grey slabs into the footprint).
Per footprint group: flat ring -> paper colour; dominant ring colour ->
that colour; smooth gradient -> Telea; otherwise an exemplar texture
offset chosen by boundary continuity (avoiding other lettering), with a
low-frequency boundary correction so texture and tone both continue.

``prepare_move_scale`` lifts content and restores the footprint once;
``render_move_scale`` only resizes/blends the union crop per drag event.
The commit artefact is a sparse BGRA patch with binary authority alpha,
so replay reproduces the preview pixel-for-pixel.
"""
from __future__ import annotations

import math

import cv2
import numpy as np

from .roundtrip_white_layer import scaled_box

SCALE_MIN = 50
SCALE_MAX = 160


def clamp_scale(scale_pct: float) -> int:
    return int(max(SCALE_MIN, min(SCALE_MAX, round(float(scale_pct)))))


def _shift_box_inside(box, shape) -> list[int]:
    """Translate ``box`` onto the page without changing its size."""
    h, w = int(shape[0]), int(shape[1])
    a, b, c, d = [int(v) for v in box]
    bw, bh = c - a, d - b
    if bw <= w:
        a = max(0, min(w - bw, a))
    else:
        a = 0
    if bh <= h:
        b = max(0, min(h - bh, b))
    else:
        b = 0
    return [int(a), int(b), int(a + bw), int(b + bh)]


def transformed_box(box, offset, scale_pct, shape) -> list[int]:
    """New box for ``offset``/``scale_pct``, clamped inside the page."""
    x0, y0, x1, y1 = [int(v) for v in box]
    scale = clamp_scale(scale_pct)
    a, b, c, d = scaled_box((x0, y0, x1, y1), ((x0 + x1) / 2, (y0 + y1) / 2),
                            (int(offset[0]), int(offset[1])), scale)
    return _shift_box_inside([a, b, c, d], shape)


def offset_scale_for_box(box, new_box) -> tuple[list[int], int]:
    """Inverse of :func:`transformed_box` for drag-driven geometry.

    A pure translation keeps both sides, so the size stays 100% (or the
    already chosen scale).  Width alone is not enough: a frame that grew
    on only one axis must not be read back as a uniform scale.
    """
    x0, y0, x1, y1 = [float(v) for v in box]
    a, b, c, d = [float(v) for v in new_box]
    ow, oh = max(1.0, x1 - x0), max(1.0, y1 - y0)
    nw, nh = max(1.0, c - a), max(1.0, d - b)
    # A move keeps both sides.  One pixel of rounding must not become a resize.
    if abs(nw - ow) <= 1.0 and abs(nh - oh) <= 1.0:
        scale = 100
    else:
        scale = clamp_scale(100.0 * ((nw / ow) + (nh / oh)) / 2.0)
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    offset = [int(round((a + c) / 2 - cx)), int(round((b + d) / 2 - cy))]
    return offset, scale


def transform_rect_about(rect, pivot_box, offset, scale_pct) -> list[int]:
    """Scale ``rect`` about the centre of ``pivot_box``, then translate."""
    x0, y0, x1, y1 = [float(v) for v in rect]
    px0, py0, px1, py1 = [float(v) for v in pivot_box]
    scale = clamp_scale(scale_pct)
    cx, cy = (px0 + px1) / 2.0, (py0 + py1) / 2.0
    factor = scale / 100.0
    a = int(round(cx + (x0 - cx) * factor + int(offset[0])))
    b = int(round(cy + (y0 - cy) * factor + int(offset[1])))
    bw = max(1, int(round((x1 - x0) * factor)))
    bh = max(1, int(round((y1 - y0) * factor)))
    return [a, b, a + bw, b + bh]


def corner_scale_factor(box, corner: str, start, now) -> float:
    """Uniform scale factor for a corner drag (roundtrip canvas formula)."""
    a, b, c, d = [float(v) for v in box]
    cx, cy = (a + c) / 2, (b + d) / 2
    vx = (a if "l" in corner else c) - cx
    vy = (b if "t" in corner else d) - cy
    dx, dy = float(now[0]) - float(start[0]), float(now[1]) - float(start[1])
    return max(0.25, min(3.2, 1.0 + (dx * vx + dy * vy) / max(1.0, vx * vx + vy * vy)))


def _ink_of(img: np.ndarray) -> np.ndarray:
    """Lettering ink: local-contrast dark/light strokes plus solid
    saturated fills.  A bold SFX interior has no local contrast and no
    morphological deviation, so saturated colour is ink by itself
    (bright burst-bubble paper is excluded by the luminance cap and by
    component filtering downstream)."""
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (0, 0), 6).astype(np.int16)
    g = gray.astype(np.int16)
    sat = img.max(axis=2).astype(np.int16) - img.min(axis=2).astype(np.int16)
    dark = (g < blur - 26) & (g < 205) & (blur > 70)
    light = (g > blur + 26) & (g > 60) & (blur < 175)
    dark_frac = cv2.boxFilter((gray < 100).astype(np.float32), -1, (15, 15))
    light &= dark_frac > 0.45
    colour = (sat > 80) & (gray < 225) & ((np.abs(g - blur) > 12) | (sat > 130))
    return dark | light | colour


def _barrier_background(crop, allowed, seed_ring, threshold=56):
    """Background inside ``allowed`` plus the strong-contour barrier.

    Background = non-barrier components touching the seed ring outside
    the allowed region: paper/texture continuous with the outside.
    Anything enclosed by a contour (glyph, outline, backing, SFX fill)
    is not background, however flat its interior is.
    """
    med = cv2.medianBlur(crop, 5)
    kernel = np.ones((3, 3), np.uint8)
    colour_range = (cv2.dilate(med, kernel).astype(np.int16)
                    - cv2.erode(med, kernel).astype(np.int16)).max(axis=2)
    barrier = colour_range > threshold
    region = (allowed | seed_ring) & ~barrier
    _n, labels = cv2.connectedComponents(region.astype(np.uint8), 8)
    bg_labels = set(np.unique(labels[seed_ring & region]).tolist()) - {0}
    if bg_labels:
        bg = np.isin(labels, list(bg_labels)) & allowed
    else:
        bg = np.zeros(allowed.shape, bool)
    return bg, barrier


def _is_structure(area, bw, bh, seed_n):
    """Panel/bubble border segment or long speed/contour line."""
    if min(bw, bh) <= 6 and max(bw, bh) >= 80:
        return True
    return area < 0.12 * bw * bh and max(bw, bh) > 90


def _filter_components(cand, seed_ink, allowed, crop, seed_ring):
    """Keep candidate components that are lettering, drop artwork.

    A component is kept when it carries ink evidence, or when it is an
    enclosed backing/counter against ink.  A large component reaching
    the allowed boundary with almost no ink is paper/artwork unless its
    colour contrasts with the adjacent outside ring (backing)."""
    n, labels, stats, _ = cv2.connectedComponentsWithStats(
        cand.astype(np.uint8), 8)
    keep = np.zeros(cand.shape, bool)
    ink_dil = cv2.dilate(seed_ink.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
    eroded = cv2.erode(allowed.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
    boundary = allowed & ~eroded
    _ys, _xs = np.where(allowed)
    allowed_extent = max(int(_ys.max() - _ys.min() + 1) if len(_ys) else 0,
                         int(_xs.max() - _xs.min() + 1) if len(_xs) else 0)
    for i in range(1, n):
        area = int(stats[i, cv2.CC_STAT_AREA])
        bw = int(stats[i, cv2.CC_STAT_WIDTH]); bh = int(stats[i, cv2.CC_STAT_HEIGHT])
        if area < 12:
            continue
        comp = labels == i
        seed_n = int(np.count_nonzero(comp & seed_ink))
        if _is_structure(area, bw, bh, seed_n):
            continue
        if (area < 0.18 * bw * bh and max(bw, bh) > 0.65 * allowed_extent
                and np.any(comp & boundary)):
            continue  # bubble/panel contour arc continuing outside
        if (max(bw, bh) > 60 and area < 0.45 * bw * bh
                and seed_n < 0.6 * area and np.any(comp & boundary)):
            continue  # contour/artwork fragment at the selection edge
        if seed_n >= max(16, 0.10 * area):
            keep |= comp
            continue
        if np.any(comp & ink_dil) and area >= 60:
            if (np.any(comp & boundary) and area > 2500
                    and seed_n < 0.05 * area):
                edge = comp & (cv2.dilate(seed_ring.astype(np.uint8),
                                           np.ones((5, 5), np.uint8)) > 0)
                near_seed = seed_ring & (cv2.dilate(
                    comp.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0)
                if (np.count_nonzero(edge) >= 20
                        and np.count_nonzero(near_seed) >= 20):
                    diff = float(np.max(np.abs(
                        np.median(crop[edge], axis=0).astype(float)
                        - np.median(crop[near_seed], axis=0).astype(float))))
                    if diff < 42:
                        continue  # paper slab matching the outside ring
            keep |= comp
            continue
        if area >= 400 and not np.any(comp & boundary):
            keep |= comp
    # Drop tiny isolated fragments far from the main lettering cluster
    # (bubble-arc segments, contour specks): they are artwork, and
    # lifting them punches holes in the bubble border.
    n, labels, stats, _ = cv2.connectedComponentsWithStats(
        keep.astype(np.uint8), 8)
    if n > 2:
        total = int(np.count_nonzero(keep))
        boxes = [stats[i] for i in range(1, n)]
        main = max(range(1, n), key=lambda i: int(stats[i, cv2.CC_STAT_AREA]))
        def gap(a, b):
            dx = max(0, max(int(a[0]) - (int(b[0]) + int(b[2])),
                            int(b[0]) - (int(a[0]) + int(a[2]))))
            dy = max(0, max(int(a[1]) - (int(b[1]) + int(b[3])),
                            int(b[1]) - (int(a[1]) + int(a[3]))))
            return max(dx, dy)
        for i in range(1, n):
            if i == main:
                continue
            area = int(stats[i, cv2.CC_STAT_AREA])
            if area < 0.02 * total and max(int(stats[i, 2]), int(stats[i, 3])) < 60:
                near = min(gap(stats[i], stats[j]) for j in range(1, n) if j != i)
                if near > 45:
                    keep[labels == i] = False
    return keep


def _add_backing_components(content, bg, barrier, allowed, crop, seed_ring):
    """Add whole uniform backing components classified as background.

    White backing on a dark curtain is continuous with the outside ring
    only through contour gaps, so barrier segmentation calls it
    background; but its colour contrasts with almost every adjacent
    outside pixel, unlike bubble paper which matches the ring on its
    paper side.  Such a component is lettering backing and must move
    (and be erased) whole, spikes included."""
    bg_core = bg & allowed & ~barrier
    n, labels, stats, _ = cv2.connectedComponentsWithStats(
        bg_core.astype(np.uint8), 8)
    grown = cv2.dilate(content.astype(np.uint8), np.ones((15, 15), np.uint8)) > 0
    added = False
    for i in range(1, n):
        area = int(stats[i, cv2.CC_STAT_AREA])
        if area < 300:
            continue
        comp = labels == i
        if not np.any(comp & grown):
            continue
        pixels = crop[comp].astype(float)
        median = np.median(pixels, axis=0)
        if float(np.mean(np.max(np.abs(pixels - median), axis=1) <= 20)) < 0.52:
            continue  # textured artwork, not a uniform backing
        near_out = seed_ring & (cv2.dilate(comp.astype(np.uint8),
                                           np.ones((7, 7), np.uint8)) > 0)
        if np.count_nonzero(near_out) < 24:
            continue
        diff = np.max(np.abs(crop[near_out].astype(float) - median), axis=1)
        if float(np.percentile(diff, 25)) > 42:
            content |= comp
            added = True
    return content, added


def _complete_selection_lettering(content, crop, sel):
    """Grow a partial glyph seed to the full visible lettering.

    Koharu instances and a 5 px dilate often cover only the stroke core.
    Outlined or solid display lettering (pink fill, white halo, black
    rim) then stays behind, so a move shreds the glyph and leaves a
    ghost.  Foreground components that touch the seed and sit mostly
    inside the selection are lettering; bubble rules and speed lines
    are rejected as structure.
    """
    if content is None or not np.any(content):
        return content
    # A tight box often clips a stroke tip or the outer rim.  Search far
    # enough to finish that glyph, but do not swallow a neighbouring panel.
    allowed = cv2.dilate(sel.astype(np.uint8), np.ones((57, 57), np.uint8)) > 0
    near = cv2.dilate(sel.astype(np.uint8), np.ones((49, 49), np.uint8)) > 0
    seed_ring = (cv2.dilate(allowed.astype(np.uint8), np.ones((7, 7), np.uint8)) > 0) & ~allowed
    bg, _barrier = _barrier_background(crop, allowed, seed_ring)
    fg = allowed & ~bg
    seed = cv2.dilate(content.astype(np.uint8), np.ones((13, 13), np.uint8)) > 0
    n, labels, stats, _ = cv2.connectedComponentsWithStats(fg.astype(np.uint8), 8)
    # Keep the seed even where it already reached past the old 8 px band.
    out = content.copy()
    sel_area = max(1, int(np.count_nonzero(sel)))
    sel_h, sel_w = sel.shape[:2]
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    sat = crop.max(axis=2).astype(np.int16) - crop.min(axis=2).astype(np.int16)
    seed_fill = out & (sat >= 34) & (crop.max(axis=2) >= 70)
    fill_med = (np.median(crop[seed_fill].astype(np.int16), axis=0)
                if np.any(seed_fill) else None)
    for i in range(1, n):
        area = int(stats[i, cv2.CC_STAT_AREA])
        bw = int(stats[i, cv2.CC_STAT_WIDTH])
        bh = int(stats[i, cv2.CC_STAT_HEIGHT])
        if area < 12 or _is_structure(area, bw, bh, area):
            continue
        comp = labels == i
        # Only grow a glyph the seed already touched.  Pulling every
        # mark inside the box also grabs bubble rims and stray art.
        if not np.any(comp & seed):
            continue
        # A neighbouring sound effect, robe fold or panel edge can touch
        # the seed.  Keep only the fill, outline and halo of this lettering.
        comp_med = np.median(crop[comp].astype(np.int16), axis=0)
        comp_sat = float(np.median(sat[comp]))
        comp_gray = float(np.median(gray[comp]))
        if fill_med is not None:
            fill_like = (comp_sat >= 28
                         and float(np.max(np.abs(comp_med - fill_med))) <= 50)
            outline_like = (comp_gray < 110 and np.any(comp & (
                cv2.dilate(seed_fill.astype(np.uint8), np.ones((11, 11), np.uint8)) > 0)))
            halo_anchor = seed_fill | (out & (gray < 110))
            halo_like = (comp_gray >= 205 and comp_sat < 50 and np.any(comp & (
                cv2.dilate(halo_anchor.astype(np.uint8), np.ones((9, 9), np.uint8)) > 0)))
            if not (fill_like or outline_like or halo_like):
                continue
        elif comp_sat >= 40 and float(np.median(crop.max(axis=2)[comp])) >= 70:
            continue
        inside = int(np.count_nonzero(comp & near))
        if inside < 0.40 * area:
            continue
        if area > 0.62 * sel_area:
            continue
        border = np.zeros(sel.shape, bool)
        border[0, :] = border[-1, :] = border[:, 0] = border[:, -1] = True
        if np.any(comp & border) and area < 0.22 * bw * bh:
            continue
        if max(bw, bh) > 0.98 * max(sel_w, sel_h) and area < 0.20 * bw * bh:
            continue
        # Cloth, curtain and skin continue the colour just outside the
        # component. A glyph fill or its outline does not.
        ring = (cv2.dilate(comp.astype(np.uint8), np.ones((9, 9), np.uint8)) > 0) & ~comp
        if int(np.count_nonzero(ring)) >= 20:
            comp_med = np.median(crop[comp].astype(np.float32), axis=0)
            ring_med = np.median(crop[ring].astype(np.float32), axis=0)
            if float(np.max(np.abs(comp_med - ring_med))) < 28.0:
                gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
                outline = ring & (gray < 90)
                if int(np.count_nonzero(outline)) < 0.18 * int(np.count_nonzero(ring)):
                    continue
        out |= comp & allowed
    closed = cv2.morphologyEx(out.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8)) > 0
    return (closed & allowed) | content


def _plate_group(crop, foot, avoid, reference=None, reference_erase=None):
    """Restore one footprint group; returns (filled_crop, mode)."""
    out = crop.copy()
    fp = foot > 0
    if not np.any(fp):
        return out, "none"
    if reference is not None and reference_erase is not None:
        # Japanese-original plate: background pixels in the footprint
        # are exact (hair, hatching, bubble paper); only the Japanese
        # lettering itself needs filling.  Disabled when the content
        # carries a backing, whose shape also exists in the original.
        erase = reference_erase & (cv2.dilate(foot, np.ones((9, 9), np.uint8)) > 0)
        if np.count_nonzero(erase & fp) < 0.98 * np.count_nonzero(fp):
            ref = reference.astype(np.float32)
            ring_ref = (cv2.dilate(foot, np.ones((31, 31), np.uint8)) > 0) & ~fp & ~avoid & ~reference_erase
            if np.count_nonzero(ring_ref) > 200:
                for ch in range(3):
                    src = reference[:, :, ch][ring_ref].astype(np.float32)
                    dst = crop[:, :, ch][ring_ref].astype(np.float32)
                    gain = float(np.clip(np.std(dst) / max(1.0, np.std(src)), 0.6, 1.6))
                    bias = float(np.median(dst) - gain * np.median(src))
                    ref[:, :, ch] = ref[:, :, ch] * gain + bias
            ref = np.clip(ref, 0, 255).astype(np.uint8)
            erase_foot = np.where(erase, 255, 0).astype(np.uint8)
            filled, _mode = _plate_group(ref, erase_foot, avoid | fp)
            out[fp] = filled[fp]
            # Choose by seam discontinuity against the known ring: a
            # plate whose tone is wrong for this footprint (black slab
            # on paper, white slab on hair) seams badly, whichever
            # candidate produced it.
            basic, basic_mode = _plate_group(crop, foot, avoid)
            def seam(img):
                eroded = cv2.erode(fp.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
                edge = fp & ~eroded
                outside = (cv2.dilate(fp.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0) & ~fp
                if not np.any(edge) or not np.any(outside):
                    return 0.0
                _d, labels = cv2.distanceTransformWithLabels(
                    (~outside).astype(np.uint8) * 255, cv2.DIST_L2, 5,
                    labelType=cv2.DIST_LABEL_PIXEL)
                ys, xs = np.where(outside)
                nearest = crop[ys[labels - 1], xs[labels - 1]]
                return float(np.mean(np.max(np.abs(
                    img[edge].astype(float) - nearest[edge].astype(float)), axis=1)))
            if seam(basic) < seam(out):
                return basic, basic_mode
            return out, "target_plate"
    h, w = crop.shape[:2]
    unknown = cv2.dilate(foot, np.ones((17, 17), np.uint8)) > 0
    # A punctuation hole beside other lettering can lose its ring to the
    # avoid mask.  Paper around that hole is still paper, and filling it
    # from the avoid-cut ring leaves a grey speck.
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    sat = crop.max(axis=2).astype(np.int16) - crop.min(axis=2).astype(np.int16)
    wide = (cv2.dilate(foot, np.ones((25, 25), np.uint8)) > 0) & ~fp
    paper = wide & (gray >= 236) & (sat < 24)
    usable = wide & ~((gray < 200) | (sat > 40))
    if (int(np.count_nonzero(paper)) >= 48
            and int(np.count_nonzero(paper)) >= 0.75 * max(1, int(np.count_nonzero(usable)))):
        out[fp] = np.median(crop[paper], axis=0).astype(np.uint8)
        return out, "paper_median"
    ring = (cv2.dilate(foot, np.ones((21, 21), np.uint8)) > 0) & ~(
        cv2.dilate(foot, np.ones((7, 7), np.uint8)) > 0)
    ring &= ~avoid
    if np.count_nonzero(ring) >= 64:
        pixels = crop[ring].astype(np.float32)
        if float(np.mean(np.std(pixels, axis=0))) <= 14.0:
            fill = np.median(pixels, axis=0)
            # Paper fill is only valid when the hole itself is not sitting
            # on a differently coloured surround that the ring missed.
            out[fp] = fill.astype(np.uint8)
            return out, "paper_median"
        # Dominant flat colour in the immediate ring (bubble paper next
        # to a coloured surround): fill it, never extend the surround
        # (panel border / speed lines) into the footprint as a block.
        quant = pixels.astype(np.int32) // 16
        keys, counts = np.unique(quant, axis=0, return_counts=True)
        j = int(np.argmax(counts))
        if counts[j] >= 0.52 * len(pixels):
            chosen = np.all(quant == keys[j], axis=1)
            out[fp] = np.median(pixels[chosen], axis=0).astype(np.uint8)
            return out, "ring_mode"
    # Smooth-gradient background: Telea diffusion is exact enough and
    # exemplar sampling would only add texture that is not there.
    grad = np.abs(np.diff(crop.astype(np.float32), axis=0)).max(axis=2)
    boundary = ring & ~avoid
    by, bx = np.where(boundary)
    ring_grad = float(np.mean(grad[np.clip(by, 0, h - 2), bx])) if len(by) else 0.0
    inpaint_mask = (unknown | (avoid & (cv2.dilate(
        foot, np.ones((51, 51), np.uint8)) > 0))).astype(np.uint8) * 255
    if ring_grad < 4.0:
        filled = cv2.inpaint(crop, inpaint_mask, 6, cv2.INPAINT_TELEA)
        out[fp] = filled[fp]
        return out, "telea_inpaint"
    # Exemplar texture offset: sample the same page at a shift whose
    # boundary continues the known ring, avoiding other lettering and
    # artwork contours inside the sampled footprint.
    fy, fx = np.where(fp)
    if len(by) < 20 or len(fy) == 0:
        filled = cv2.inpaint(crop, inpaint_mask, 6, cv2.INPAINT_TELEA)
        out[fp] = filled[fp]
        return out, "telea_inpaint"
    idx = np.linspace(0, len(by) - 1, min(400, len(by))).astype(int)
    by, bx = by[idx], bx[idx]
    known = crop[by, bx].astype(np.float32)
    fidx = np.linspace(0, len(fy) - 1, min(2500, len(fy))).astype(int)
    fy_s, fx_s = fy[fidx], fx[fidx]
    avoid_dil = cv2.dilate(avoid.astype(np.uint8), np.ones((7, 7), np.uint8)) > 0
    best = None
    for radius in (32, 52, 76, 108, 148, 196):
        for k in range(12):
            dx = int(round(radius * math.cos(k * math.pi / 6)))
            dy = int(round(radius * math.sin(k * math.pi / 6)))
            if dx == 0 and dy == 0:
                continue
            sy, sx = by + dy, bx + dx
            valid = (sy >= 0) & (sy < h) & (sx >= 0) & (sx < w)
            if valid.mean() < 0.85:
                continue
            sy_c, sx_c = np.clip(sy, 0, h - 1), np.clip(sx, 0, w - 1)
            bad = avoid_dil[sy_c, sx_c] | unknown[sy_c, sx_c] | ~valid
            if bad.mean() > 0.62:
                continue
            sample = crop[sy_c, sx_c].astype(np.float32)
            score = float(np.mean(np.max(np.abs(sample - known), axis=1)))
            score += 90.0 * float(bad.mean())
            ty, tx = fy_s + dy, fx_s + dx
            tvalid = (ty >= 0) & (ty < h) & (tx >= 0) & (tx < w)
            if tvalid.mean() < 0.9:
                continue
            ty_c, tx_c = np.clip(ty, 0, h - 1), np.clip(tx, 0, w - 1)
            tbad = avoid_dil[ty_c, tx_c] | unknown[ty_c, tx_c] | ~tvalid
            score += 90.0 * float(tbad.mean())
            sample_grad = float(np.mean(grad[np.clip(ty_c, 0, h - 2), tx_c]))
            score += max(0.0, sample_grad - 2.2 * ring_grad - 6.0) * 1.2
            if best is None or score < best[0]:
                best = (score, dx, dy)
    if best is None or best[0] > 150.0:
        filled = cv2.inpaint(crop, inpaint_mask, 6, cv2.INPAINT_TELEA)
        out[fp] = filled[fp]
        return out, "telea_inpaint"
    _score, dx, dy = best
    map_x = np.tile(np.arange(w, dtype=np.float32), (h, 1)) + dx
    map_y = np.tile(np.arange(h, dtype=np.float32)[:, None], (1, w)) + dy
    sampled = cv2.remap(crop, map_x, map_y, cv2.INTER_LINEAR,
                        borderMode=cv2.BORDER_REPLICATE)
    # Low-frequency boundary correction inpainted across the footprint;
    # sampled texture and tone are preserved (no grey Telea slab).
    # Scale by 1/2 so black<->white corrections do not clip at +-128
    # (clipping was the bright patch in the vacated footprint).
    diff = np.clip((crop.astype(np.float32) - sampled.astype(np.float32)) * 0.5 + 128,
                   0, 255).astype(np.uint8)
    corr = (cv2.inpaint(diff, cv2.dilate(foot, np.ones((7, 7), np.uint8)),
                        6, cv2.INPAINT_TELEA).astype(np.float32) - 128) * 2.0
    corr = cv2.GaussianBlur(corr, (0, 0), 3)
    out[fp] = np.clip(sampled.astype(np.float32) + corr, 0, 255).astype(np.uint8)[fp]
    # A shift that copies a panel, curtain, or neighbouring glyph into the
    # hole seams far worse than continuing the local ring.  Keep texture
    # only when the filled tone still belongs to that ring.
    if np.count_nonzero(ring) >= 32:
        ring_med = np.median(crop[ring].astype(np.float32), axis=0)
        fill_med = np.median(out[fp].astype(np.float32), axis=0)
        if float(np.max(np.abs(fill_med - ring_med))) > 48:
            filled = cv2.inpaint(crop, inpaint_mask, 6, cv2.INPAINT_TELEA)
            out[fp] = filled[fp]
            return out, "telea_inpaint"
    return out, "texture_offset"


def _restore_plate(crop, footprint, avoid, reference=None, reference_erase=None):
    """Restore the vacated footprint, grouped by proximity.

    Separate text columns sit on different backgrounds (hair vs black,
    paper vs artwork); one global fill smears across both, so each
    footprint group gets its own plate decision."""
    out = crop.copy()
    if not np.any(footprint):
        return out, "none"
    grouped = cv2.dilate(footprint, np.ones((5, 5), np.uint8))
    n, labels = cv2.connectedComponents((grouped > 0).astype(np.uint8), 8)
    modes = []
    for i in range(1, n):
        group_foot = np.where((labels == i) & (footprint > 0), 255, 0).astype(np.uint8)
        if not np.any(group_foot):
            continue
        filled, mode = _plate_group(crop, group_foot, avoid, reference, reference_erase)
        keep = group_foot > 0
        out[keep] = filled[keep]
        modes.append(mode)
    if not modes:
        return out, "none"
    return out, modes[0] if len(set(modes)) == 1 else "+".join(sorted(set(modes)))


def load_replacement_data(page_dir, shape):
    """MR artefacts saved per page, or None when unavailable/mismatched.

    Replacement knows what flat move must guess: the binary mask of
    replaced pixels, the aligned Chinese donor, the Japanese original,
    and Koharu donor TEXT/EFFECT instances (tight glyph segmentation).
    Retained SFX absent from the binary mask may still have an instance.
    Older projects without these files return None and the caller falls
    back to flat barrier segmentation, explicitly.
    """
    from pathlib import Path
    root = Path(page_dir)
    names = {"mask": "mr_binary_mask.png", "text_mask": "mr_text_mask.png",
             "donor": "mr_aligned_donor.png", "target": "target_original.png"}
    out = {}
    for key, name in names.items():
        path = root / name
        if not path.is_file():
            return None
        img = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE if "mask" in key
                         else cv2.IMREAD_COLOR)
        if img is None or img.shape[:2] != tuple(shape[:2]):
            return None
        out[key] = img
    out["koharu_mask"] = None
    out["instances"] = []
    out["base_instances"] = []
    out["instance_kinds"] = []
    out["base_instance_kinds"] = []
    audit_path = root / "mr_compat_direct.json"
    if audit_path.is_file():
        try:
            import json
            from .koharu_mr_groups import decode_groups
            audit = json.loads(audit_path.read_text(encoding="utf-8"))
            native = audit.get("native") or {}
            union = np.zeros(shape[:2], bool)
            for side in ("donor", "base"):
                groups = decode_groups((native.get(side) or {}).get("groups"),
                                       tuple(shape[:2]))
                for kind in (0, 1):  # TEXT, EFFECT
                    label = "text" if kind == 0 else "effect"
                    for m in groups[kind]:
                        union |= m
                        if side == "donor":
                            out["instances"].append(m)
                            out["instance_kinds"].append(label)
                        else:
                            out["base_instances"].append(m)
                            out["base_instance_kinds"].append(label)
            if union.any():
                out["koharu_mask"] = union.astype(np.uint8) * 255
        except Exception:
            out["koharu_mask"] = None
            out["instances"] = []
            out["base_instances"] = []
            out["instance_kinds"] = []
            out["base_instance_kinds"] = []
    return out


def _crop_kind_union(repl, kind, origin, shape):
    """Union of Koharu masks of one kind, cropped to the working window."""
    my0, mx0 = origin
    h, w = shape
    union = np.zeros((h, w), bool)
    pairs = (
        (repl.get("instances") or [], repl.get("instance_kinds") or []),
        (repl.get("base_instances") or [], repl.get("base_instance_kinds") or []),
    )
    for masks, kinds in pairs:
        for mask, label in zip(masks, kinds):
            if label != kind:
                continue
            union |= np.asarray(mask[my0:my0 + h, mx0:mx0 + w], bool)
    return union


def _dialogue_guard(repl, origin, shape):
    """Replaced bubble lettering, including a detector mask that swallowed it.

    Open sound effects kept from the Japanese page are absent from the MR
    mask. A Koharu class label is not enough: an open effect can be stored
    as text, and an effect mask can include the neighbouring bubble.
    """
    my0, mx0 = origin
    h, w = shape
    mask = np.asarray(repl["mask"][my0:my0 + h, mx0:mx0 + w]) > 0
    guard = mask.copy()
    pairs = (
        (repl.get("instances") or [], repl.get("instance_kinds") or []),
        (repl.get("base_instances") or [], repl.get("base_instance_kinds") or []),
    )
    for masks, kinds in pairs:
        for item, label in zip(masks, kinds):
            if label != "text":
                continue
            piece = np.asarray(item[my0:my0 + h, mx0:mx0 + w], bool)
            area = int(np.count_nonzero(piece))
            if area and int(np.count_nonzero(piece & mask)) >= 0.25 * area:
                guard |= piece
    return guard


def _open_effect_seed(repl, origin, shape, replaced):
    """Open sound-effect pixels, including an effect stored as text.

    Koharu sometimes labels the pink bang or the yellow shout as text.
    Those instances barely overlap the replaced bubble mask, while real
    dialogue instances sit inside it.
    """
    seed = _crop_kind_union(repl, "effect", origin, shape)
    my0, mx0 = origin
    h, w = shape
    pairs = (
        (repl.get("instances") or [], repl.get("instance_kinds") or []),
        (repl.get("base_instances") or [], repl.get("base_instance_kinds") or []),
    )
    for masks, kinds in pairs:
        for item, label in zip(masks, kinds):
            if label != "text":
                continue
            piece = np.asarray(item[my0:my0 + h, mx0:mx0 + w], bool)
            area = int(np.count_nonzero(piece))
            if area and int(np.count_nonzero(piece & replaced)) < 0.25 * area:
                seed |= piece
    return seed


def _sfx_lettering_mask(crop, seed):
    """Coloured open-effect fill, its dark rim, and a contrasting halo.

    The detector mask is only the stroke core.  Growth follows the fill
    colour and stays inside a band around that seed, so a robe, curtain
    line or bubble outline of another colour is not lifted with it.
    """
    empty = np.zeros(crop.shape[:2], bool)
    if seed is None or not np.any(seed):
        return empty
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    sat = crop.max(axis=2).astype(np.int16) - crop.min(axis=2).astype(np.int16)
    maxc = crop.max(axis=2)
    # Fill colour comes from the detector seed itself.  A dilated
    # neighbourhood also contains robe, skin and curtain, and that mix
    # pulls the median off the sound-effect colour so the real fill is
    # rejected and the moved glyph shreds.
    core = seed & (sat >= 70) & (maxc >= 70)
    if int(np.count_nonzero(core)) < 40:
        core = seed & (sat >= 45) & (maxc >= 60)
    if int(np.count_nonzero(core)) < 20:
        near = cv2.dilate(seed.astype(np.uint8), np.ones((9, 9), np.uint8)) > 0
        core = near & (sat >= 70) & (maxc >= 70)
    if not np.any(core):
        return empty
    med = np.median(crop[core].astype(np.int16), axis=0)
    delta = np.max(np.abs(crop.astype(np.int16) - med), axis=2)
    band = cv2.dilate((seed | core).astype(np.uint8), np.ones((31, 31), np.uint8)) > 0
    fill = band & (sat >= 55) & (maxc >= 60) & (delta <= 62)
    anchor = seed | core
    n, labels, _stats, _ = cv2.connectedComponentsWithStats(fill.astype(np.uint8), 8)
    kept = np.zeros(fill.shape, bool)
    for i in range(1, n):
        comp = labels == i
        if np.any(comp & anchor):
            kept |= comp
    fill = kept if np.any(kept) else fill
    if np.any(fill):
        closed = cv2.morphologyEx(fill.astype(np.uint8), cv2.MORPH_CLOSE,
                                  np.ones((5, 5), np.uint8)) > 0
        fill = closed & band & (delta <= 72) & (sat >= 40)
    outline = ((cv2.dilate(fill.astype(np.uint8), np.ones((9, 9), np.uint8)) > 0)
               & ~fill & (gray < 110))
    outlined = fill | outline
    halo = ((cv2.dilate(outlined.astype(np.uint8), np.ones((7, 7), np.uint8)) > 0)
            & ~outlined & (gray >= 205) & (sat < 48))
    if np.any(halo):
        n, labels, _stats, _ = cv2.connectedComponentsWithStats(halo.astype(np.uint8), 8)
        keep_halo = np.zeros(halo.shape, bool)
        for i in range(1, n):
            comp = labels == i
            ring = (cv2.dilate(comp.astype(np.uint8), np.ones((7, 7), np.uint8)) > 0) & ~comp & ~outlined
            if int(np.count_nonzero(ring)) < 8:
                continue
            bright = ring & (gray >= 205) & (sat < 48)
            # White halo on white paper continues into the page and stays.
            if int(np.count_nonzero(bright)) >= 0.62 * int(np.count_nonzero(ring)):
                continue
            keep_halo |= comp
        halo = keep_halo
    return fill | outline | halo


def _zone_is_filled_bubble(crop, zone):
    """True when the replacement mask is the balloon, not the strokes.

    A stroke mask is mostly ink, and eroding it deletes the other column.
    A filled balloon is mostly the flat background colour, so Manga_Cleaner
    can erode it and reject marks that sit on the rim.
    """
    if zone is None or not np.any(zone):
        return False
    zone = np.asarray(zone, dtype=bool)
    area = int(np.count_nonzero(zone))
    if area < 40:
        return False
    eroded = cv2.erode(zone.astype(np.uint8), np.ones((9, 9), np.uint8)) > 0
    if int(np.count_nonzero(eroded)) < 0.35 * area:
        return False
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    if float(np.mean(gray[zone] < 100)) >= 0.18:
        return False
    bg = _dominant_flat_color(crop, zone)
    if bg is None:
        return False
    delta = np.max(np.abs(crop.astype(np.int16) - np.asarray(bg, dtype=np.int16)), axis=2)
    return float(np.mean(delta[zone] < 24)) >= 0.55


def _dialogue_lettering(crop, bubble, content):
    """Dialogue strokes inside the bubble, without the rim or a panel edge.

    The selection box often covers the bubble outline and the neighbouring
    panel.  Lifting those marks tears the balloon when the text moves.
    Every column inside the bubble is kept.  A 35 px seed neighbourhood
    drops the next column, and eroding a stroke mask deletes the strokes.
    """
    if bubble is None or not np.any(bubble):
        return content
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    sat = crop.max(axis=2).astype(np.int16) - crop.min(axis=2).astype(np.int16)
    bubble = np.asarray(bubble, dtype=bool)
    filled = _zone_is_filled_bubble(crop, bubble)
    if filled:
        interior = cv2.erode(bubble.astype(np.uint8), np.ones((11, 11), np.uint8)) > 0
    else:
        interior = cv2.dilate(bubble.astype(np.uint8), np.ones((9, 9), np.uint8)) > 0
    if not np.any(interior):
        interior = bubble
    bg = _dominant_flat_color(crop, bubble)
    if bg is None:
        ink = interior & (gray < 150) & (sat < 55)
    else:
        delta = np.max(np.abs(crop.astype(np.int16) - np.asarray(bg, dtype=np.int16)), axis=2)
        # Dark cores and the anti-aliased edge both differ from the balloon.
        # Saturation alone misses that edge on a tinted balloon.
        ink = interior & (delta >= 28) & ((gray < 190) | (sat < 55))
    n, labels, stats, _ = cv2.connectedComponentsWithStats(ink.astype(np.uint8), 8)
    keep = np.zeros(ink.shape, bool)
    border = None
    if filled:
        border = bubble & ~(cv2.erode(bubble.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0)
    for i in range(1, n):
        area = int(stats[i, cv2.CC_STAT_AREA])
        bw = int(stats[i, cv2.CC_STAT_WIDTH])
        bh = int(stats[i, cv2.CC_STAT_HEIGHT])
        if area < 8 or _is_structure(area, bw, bh, area):
            continue
        comp = labels == i
        if border is not None and int(np.count_nonzero(comp & border)) >= 0.55 * area:
            continue
        keep |= comp
    if not np.any(keep):
        return content & interior
    # Screentone and anti-aliased edges sit lighter than the stroke core.
    # Leaving them behind shows up as grey dots in the vacated bubble.
    if bg is None:
        fringe = ((cv2.dilate(keep.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0)
                  & interior & ~keep & (gray < 242) & (sat < 60))
    else:
        fringe = ((cv2.dilate(keep.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0)
                  & interior & ~keep & (delta >= 16))
    return keep | fringe


def _dialogue_strokes(crop, dialogue, content):
    """Dark dialogue marks inside a replaced bubble.

    The MR mask covers the whole bubble, including a sound effect drawn
    across its rim.  Blocking that whole mask cuts the effect.  Dialogue
    strokes are the dark marks that are not the effect's own outline.
    """
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    sat = crop.max(axis=2).astype(np.int16) - crop.min(axis=2).astype(np.int16)
    fill = content & (sat >= 36) & (crop.max(axis=2) >= 70)
    if not np.any(fill):
        fill = (sat >= 36) & (crop.max(axis=2) >= 70) & dialogue
    outline = cv2.dilate(fill.astype(np.uint8), np.ones((11, 11), np.uint8)) > 0
    strokes = dialogue & (gray < 130) & ~outline
    return cv2.dilate(strokes.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0


def _grow_open_lettering(content, crop, blocked=None, reach=16):
    """Add the rim and halo that sit outside an open sound-effect fill.

    Koharu masks and a narrow band usually keep the coloured core.  The
    black outline and the white halo then stay behind, so the moved glyph
    looks torn and the old place keeps a ghost.  Growth stays within
    ``reach`` of the fill and does not follow curtain lines or dialogue.
    """
    if content is None or not np.any(content):
        return content
    out = content.astype(bool).copy()
    blocked = np.zeros(out.shape, bool) if blocked is None else np.asarray(blocked, bool)
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    sat = crop.max(axis=2).astype(np.int16) - crop.min(axis=2).astype(np.int16)
    fill_pixels = out & (sat >= 36) & (crop.max(axis=2) >= 70)
    if np.any(fill_pixels):
        fill_med = np.median(crop[fill_pixels].astype(np.int16), axis=0)
    else:
        fill_med = np.median(crop[out].astype(np.int16), axis=0)
    anchor = out.copy()
    dist = cv2.distanceTransform((~anchor).astype(np.uint8), cv2.DIST_L2, 3)
    # Same-colour stroke tips clipped by the selection.
    for _ in range(int(reach)):
        rim = cv2.dilate(out.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
        delta = np.max(np.abs(crop.astype(np.int16) - fill_med), axis=2)
        add = rim & ~out & ~blocked & (dist <= reach) & (delta <= 46) & (sat >= 36)
        if not np.any(add):
            break
        out |= add
    # Black rim connected to the fill, capped so a touching fold line stops.
    for _ in range(int(reach)):
        rim = cv2.dilate(out.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
        add = rim & ~out & ~blocked & (dist <= reach) & (gray < 100)
        if not np.any(add):
            break
        out |= add
    # White halo only where it contrasts with the surround.  On bubble
    # paper the bright band continues into the page and must stay.
    outlined = out.copy()
    halo_dist = cv2.distanceTransform((~outlined).astype(np.uint8), cv2.DIST_L2, 3)
    halo = np.zeros(out.shape, bool)
    for _ in range(8):
        rim = cv2.dilate((out | halo).astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
        add = rim & ~out & ~halo & ~blocked & (halo_dist <= 8) & (gray >= 210) & (sat < 50)
        if not np.any(add):
            break
        halo |= add
    if np.any(halo):
        n, labels, stats, _ = cv2.connectedComponentsWithStats(halo.astype(np.uint8), 8)
        keep = np.zeros(out.shape, bool)
        for i in range(1, n):
            comp = labels == i
            ring = (cv2.dilate(comp.astype(np.uint8), np.ones((7, 7), np.uint8)) > 0) & ~comp & ~out
            if int(np.count_nonzero(ring)) < 8:
                continue
            bright_ring = ring & (gray >= 210) & (sat < 50)
            if int(np.count_nonzero(bright_ring)) >= 0.62 * int(np.count_nonzero(ring)):
                continue
            keep |= comp
        out |= keep
    return out


def _component_owned(comp, sel, area):
    """True when the box is actually on this glyph, not merely clipping it."""
    inside = int(np.count_nonzero(comp & sel))
    if inside <= 0:
        return False
    ys, xs = np.where(comp)
    cy = int(round(float(ys.mean())))
    cx = int(round(float(xs.mean())))
    center_in = 0 <= cy < sel.shape[0] and 0 <= cx < sel.shape[1] and bool(sel[cy, cx])
    return center_in or inside >= max(32, int(round(0.45 * area)))


def _keep_boxed_components(content, sel, margin=8, band_frac=0.45):
    """Drop lettering the selection does not own.

    Two open shouts can sit a few pixels apart.  A box around one of them
    often clips the other's outline.  Touching the box is not enough to
    move that neighbour: the glyph stays unless its centre is inside the
    box or the box covers nearly half of it.  ``margin`` and ``band_frac``
    stay in the signature for callers; ownership is decided on the box.
    """
    del margin, band_frac
    if content is None or not np.any(content):
        return content
    content = np.asarray(content, dtype=bool)
    sel = np.asarray(sel, dtype=bool)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(content.astype(np.uint8), 8)
    kept = np.zeros(content.shape, bool)
    for i in range(1, n):
        comp = labels == i
        area = int(stats[i, cv2.CC_STAT_AREA])
        if area <= 0:
            continue
        if _component_owned(comp, sel, area):
            kept |= comp
    return kept


def _own_selected_glyphs(content, crop, sel):
    """Keep the coloured shout the box is on, plus only its own rim.

    Koharu can store two neighbouring shouts as one instance.  Their fills
    are still separate.  A neighbouring fill whose centre lies outside the
    box is left on the page, and the outline follows the fill it belongs to.
    Black dialogue has no colour fill, so it is left for component ownership.
    """
    if content is None or not np.any(content):
        return content
    content = np.asarray(content, dtype=bool)
    sat = crop.max(axis=2).astype(np.int16) - crop.min(axis=2).astype(np.int16)
    fill = content & (sat >= 42) & (crop.max(axis=2) >= 70)
    if int(np.count_nonzero(fill)) < 80:
        return content
    n, labels, stats, _ = cv2.connectedComponentsWithStats(fill.astype(np.uint8), 8)
    owned = np.zeros(fill.shape, bool)
    for i in range(1, n):
        area = int(stats[i, cv2.CC_STAT_AREA])
        if area < 12:
            continue
        comp = labels == i
        if _component_owned(comp, sel, area):
            owned |= comp
    if not np.any(owned):
        return np.zeros(content.shape, bool)
    # The detector mask is often only the colour core.  BallonsTranslator and
    # the CTD refiners dilate that core so the dark rim travels with the
    # glyph.  The rim is rebuilt from the page, not from the short mask.
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    near_fill = cv2.dilate(owned.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
    outline = near_fill & ~owned & (gray < 120)
    # A curtain line or fold may touch the rim.  Keep only the piece that
    # stays beside this fill; the rest of that line is background.
    if np.any(outline):
        reach = cv2.dilate(owned.astype(np.uint8), np.ones((9, 9), np.uint8)) > 0
        n, labels, _stats, _ = cv2.connectedComponentsWithStats(outline.astype(np.uint8), 8)
        kept_outline = np.zeros(outline.shape, bool)
        for i in range(1, n):
            comp = labels == i
            kept_outline |= comp & reach
        outline = kept_outline
    near = cv2.dilate((owned | outline).astype(np.uint8), np.ones((7, 7), np.uint8)) > 0
    return owned | outline | (content & near)


def _dominant_flat_color(crop, region):
    """Majority colour of a region, which is the balloon rather than the ink.

    Manga_Cleaner reads the bright percentile of the bubble, Koharu and tun
    read the ring median, and BallonsTranslator treats a low-deviation
    surround as one flat colour.  The majority bin is that colour on white
    paper, a tinted balloon, or a dark balloon with light lettering.  Text
    is the minority, so it cannot become the background.
    """
    region = np.asarray(region, dtype=bool)
    if int(np.count_nonzero(region)) < 24:
        return None
    samples = crop[region].reshape(-1, 3).astype(np.int16)
    quant = samples // 16
    keys = quant[:, 0] * 1024 + quant[:, 1] * 32 + quant[:, 2]
    values, counts = np.unique(keys, return_counts=True)
    picked = samples[keys == values[int(np.argmax(counts))]]
    bg = np.median(picked, axis=0)
    delta = np.max(np.abs(samples - bg), axis=1)
    inliers = delta <= 22
    if int(np.count_nonzero(inliers)) < 24:
        return None
    if float(np.mean(inliers)) < 0.40:
        return None
    return np.median(samples[inliers], axis=0)


def _flat_ring_color(crop, foot):
    """Median surround colour when the ring is one flat tone.

    Koharu fills a plain ring with that colour, BallonsTranslator does the
    same when the surround deviation is low, and tun refills flat paper
    from the ring median.  The rule is the tone, not white paper: a yellow,
    grey or dark balloon is flat too.  Burst lines and leftover strokes are
    outliers around that median and are left out of the fill.
    """
    foot = np.asarray(foot, dtype=bool)
    if not np.any(foot):
        return None
    ring = ((cv2.dilate(foot.astype(np.uint8), np.ones((17, 17), np.uint8)) > 0)
            & ~(cv2.dilate(foot.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0))
    if int(np.count_nonzero(ring)) < 24:
        return None
    samples = crop[ring].reshape(-1, 3).astype(np.int16)
    median = np.median(samples, axis=0)
    delta = np.max(np.abs(samples - median), axis=1)
    inliers = delta <= 28
    if int(np.count_nonzero(inliers)) < 24:
        return None
    median = np.median(samples[inliers], axis=0)
    delta = np.max(np.abs(samples - median), axis=1)
    if float(np.mean(delta <= 22)) < 0.70:
        return None
    return np.median(samples[delta <= 22], axis=0).astype(np.uint8)


def _selection_balloon_color(crop, sel):
    """Balloon colour inside the selection, even when the box also covers the page.

    A tight box is mostly balloon, so its majority colour is the paper.
    A loose box around a burst is mostly the page outside.  The page
    colour is read from the ring, and the balloon is the next flat
    colour among the pixels that are not that page.
    """
    sel = np.asarray(sel, bool)
    bg = _dominant_flat_color(crop, sel)
    ring = (cv2.dilate(sel.astype(np.uint8), np.ones((21, 21), np.uint8)) > 0) & ~sel
    page = _dominant_flat_color(crop, ring) if int(np.count_nonzero(ring)) >= 24 else None
    if bg is None:
        return page
    if page is None:
        return bg
    if float(np.max(np.abs(np.asarray(bg, np.int16) - np.asarray(page, np.int16)))) > 24:
        return bg
    # Inside and around the box share a colour.  A tight box on a balloon
    # is that case, and so is a loose box whose balloon matches the page.
    # Only a second flat fill is the balloon.  An off-white balloon on a
    # light page can differ by less than a stroke does, so the search starts
    # just past the paper tolerance used by comic-translate (about 20).
    delta = np.max(np.abs(crop.astype(np.int16) - np.asarray(bg, np.int16)), axis=2)
    alt = _dominant_flat_color(crop, sel & (delta > 18))
    if alt is None:
        return bg
    if float(np.max(np.abs(np.asarray(alt, np.int16) - np.asarray(bg, np.int16)))) <= 16:
        return bg
    alt_mask = sel & (np.max(np.abs(crop.astype(np.int16) - np.asarray(alt, np.int16)), axis=2) <= 24)
    if int(np.count_nonzero(alt_mask)) < 80:
        return bg
    # manga-text-cleaner and Manga_Cleaner keep a mark only when it survives
    # erosion: a flat balloon fill does, a stroke or outline does not.
    # A detector mask that is mostly ink must not turn the ink into the paper.
    eroded = cv2.erode(alt_mask.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
    if int(np.count_nonzero(eroded)) < 0.35 * int(np.count_nonzero(alt_mask)):
        return bg
    # comic-translate rejects a fill that runs into the box border.  A loose
    # box has the page on that rim; the balloon fill stays inside its outline.
    rim = sel & ~(cv2.erode(sel.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0)
    if int(np.count_nonzero(rim)) >= 16 and float(np.mean(alt_mask[rim])) >= 0.35:
        return bg
    if int(np.count_nonzero(alt_mask)) < int(0.08 * np.count_nonzero(sel)):
        return bg
    return alt


def _flat_paper_zone(crop, sel, bg):
    """Flat balloon paper around the selection.

    BallonsTranslator flood-fills the bubble and Manga_Cleaner keeps text
    inside that mask.  The paper is the majority colour, so a white, tinted
    or dark balloon all produce the same zone.  Strokes are holes in it;
    a head, a panel line or a burst spike sits outside.
    """
    if bg is None:
        return None
    sel = np.asarray(sel, dtype=bool)
    delta = np.max(np.abs(crop.astype(np.int16) - np.asarray(bg, dtype=np.int16)), axis=2)
    band = cv2.dilate(sel.astype(np.uint8), np.ones((31, 31), np.uint8)) > 0
    paper = (delta <= 24) & band
    n, labels, stats, _ = cv2.connectedComponentsWithStats(paper.astype(np.uint8), 8)
    zone = np.zeros(sel.shape, bool)
    sel_n = max(1, int(np.count_nonzero(sel)))
    for i in range(1, n):
        overlap = int(np.count_nonzero((labels == i) & sel))
        if overlap < max(80, int(0.10 * sel_n)):
            continue
        zone |= labels == i
    if int(np.count_nonzero(zone & sel)) < max(80, int(0.18 * sel_n)):
        return None
    return zone


def _balloon_parts(paper):
    """Balloon interior and the outline that reaches the outside.

    BallonsTranslator flood-fills the bubble and keeps text inside that
    contour.  A burst spike is also a hole in the flat paper, but it
    joins the burst outside the bubble, while a glyph stays enclosed.
    Only the enclosed holes are lettering.  Manga_Cleaner then drops any
    mark that still touches that outline.
    """
    if paper is None or not np.any(paper):
        return None, None
    # A close welds paper across a thin spike and turns that spike into a
    # lettering hole.  tun keeps the dark contour as a barrier, so a closed
    # pixel stays closed only when its neighbourhood is already paper.
    raw = np.asarray(paper, bool)
    closed = cv2.morphologyEx(raw.astype(np.uint8), cv2.MORPH_CLOSE,
                              np.ones((3, 3), np.uint8)) > 0
    neigh = cv2.boxFilter(raw.astype(np.float32), -1, (3, 3), normalize=True)
    closed = raw | (closed & ~raw & (neigh >= 0.62))
    nonpaper = ~closed
    n, labels = cv2.connectedComponents(nonpaper.astype(np.uint8), 8)
    touch = np.zeros(n, bool)
    if n > 1:
        touch[np.unique(labels[0, :])] = True
        touch[np.unique(labels[-1, :])] = True
        touch[np.unique(labels[:, 0])] = True
        touch[np.unique(labels[:, -1])] = True
        touch[0] = False
    structure = touch[labels] if n > 1 else np.zeros(closed.shape, bool)
    # The burst can sit inside the crop without touching its border.
    # Anything outside the paper hull is still the outline, and a
    # non-paper piece that reaches it is the same outline.
    flood = closed.astype(np.uint8).copy()
    ffmask = np.zeros((closed.shape[0] + 2, closed.shape[1] + 2), np.uint8)
    cv2.floodFill(flood, ffmask, (0, 0), 2)
    hull = closed | (flood == 0)
    outside = ~hull
    if n > 1 and np.any(outside):
        hit = np.unique(labels[outside & nonpaper])
        hit = hit[hit != 0]
        if len(hit):
            structure |= np.isin(labels, hit)
    holes = nonpaper & ~structure
    # A spike tip can be cut off from the outer burst by a hair of paper.
    # Manga_Cleaner still drops a mark that sits on the rim: its median
    # distance to the outline stays small, while a glyph centre does not.
    if np.any(structure) and np.any(holes):
        dist = cv2.distanceTransform((~structure).astype(np.uint8), cv2.DIST_L2, 3)
        n, labels, _stats, _ = cv2.connectedComponentsWithStats(holes.astype(np.uint8), 8)
        kept = np.zeros(holes.shape, bool)
        for i in range(1, n):
            comp = labels == i
            # A long inward spike touches the outline even when its middle
            # sits well inside the paper.  A glyph may come close, but most
            # of the glyph stays off the outline.
            touches = float(np.min(dist[comp])) <= 3.0
            near = float(np.mean(dist[comp] <= 12.0)) >= 0.40
            # A spike is a thin stroke against the rim.  manga-text-cleaner
            # measures that stroke from the distance transform; a glyph is
            # fuller even when one edge comes close to the outline.
            stroke = 2.0 * float(cv2.distanceTransform(comp.astype(np.uint8), cv2.DIST_L2, 3).max())
            thin = stroke <= 8.0
            if float(np.median(dist[comp])) <= 9.0 or (touches and near) or (touches and thin):
                structure |= comp
            else:
                kept |= comp
        holes = kept
    interior = (closed | holes) & ~structure
    return interior, structure


def _filled_paper(paper):
    """Balloon interior with the lettering holes closed."""
    interior, _structure = _balloon_parts(paper)
    return interior


def _spike_tip(comp, area, bw, bh, structure):
    """True when a contrasting piece is an inward burst spike, not a glyph.

    tun stops a mask at the dark contour.  A spike tip left inside the
    paper is thin, sits against that contour, and points out of the
    bubble.  A glyph beside the same contour is fuller and stays.
    """
    if structure is None or not np.any(structure) or area < 6:
        return False
    near = cv2.dilate(structure.astype(np.uint8), np.ones((7, 7), np.uint8)) > 0
    if not np.any(comp & near):
        return False
    fill = area / float(max(1, bw * bh))
    span = max(bw, bh) / float(max(1, min(bw, bh)))
    if fill <= 0.42 and (span >= 1.7 or min(bw, bh) <= 10):
        return True
    if int(np.count_nonzero(comp & near)) >= 0.55 * area and fill <= 0.55:
        return True
    return False


def _lettering_component(comp, area, bw, bh, delta, crop, paper, region_area, structure=None):
    """True when a contrasting component is lettering on the balloon.

    Manga_Cleaner drops a mark that touches the bubble rim, spans the
    bubble, or fills it.  A panel rule is a thin structure line.  Artwork
    such as a head continues outside the flat paper, and its surround is
    not the balloon colour (PanelCleaner's border-uniformity check).
    """
    if area < 6 or _is_structure(area, bw, bh, area):
        return False
    if float(np.median(delta[comp])) < 24:
        return False
    if area > 0.45 * region_area and float(np.mean(delta[comp] < 36)) > 0.35:
        return False
    if max(bw, bh) > 0.85 * max(crop.shape[:2]) and min(bw, bh) > 0.45 * min(crop.shape[:2]):
        return False
    if paper is None or not np.any(paper):
        return True
    balloon = _filled_paper(paper)
    near = cv2.dilate(balloon.astype(np.uint8), np.ones((7, 7), np.uint8)) > 0
    outside = int(np.count_nonzero(comp & ~near))
    if outside >= max(16, int(0.22 * area)):
        return False
    interior = cv2.erode(balloon.astype(np.uint8), np.ones((7, 7), np.uint8)) > 0
    rim = balloon & ~interior
    on_border = int(np.count_nonzero(comp & rim))
    if on_border >= max(8, int(0.28 * area)) and (area >= 180 or max(bw, bh) >= 36):
        return False
    # Burst spikes and the curve of a head cross the rim.  A glyph centre
    # stays inside the balloon even when one stroke comes close to it.
    ys, xs = np.where(comp)
    cy, cx = int(round(float(ys.mean()))), int(round(float(xs.mean())))
    center_inside = 0 <= cy < interior.shape[0] and 0 <= cx < interior.shape[1] and bool(interior[cy, cx])
    thin = area < 0.40 * max(1, bw * bh) or min(bw, bh) <= 9
    extends = int(np.count_nonzero(comp & ~balloon)) >= 4
    if (on_border > 0 or extends) and not center_inside and (thin or extends):
        return False
    if on_border > 0 and thin and int(np.count_nonzero(comp & interior)) < 0.45 * area:
        return False
    if _spike_tip(comp, area, bw, bh, structure):
        return False
    # comic-translate drops a sparse, long component: that is the bubble
    # outline or a burst ray, not a glyph.
    density = area / float(max(1, bw * bh))
    if density < 0.12 and max(bw, bh) >= 22 and structure is not None:
        near = cv2.dilate(structure.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
        if np.any(comp & near):
            return False
    if structure is not None and int(np.count_nonzero(comp & structure)) >= max(6, int(0.20 * area)):
        return False
    if area >= 700:
        ring = (cv2.dilate(comp.astype(np.uint8), np.ones((7, 7), np.uint8)) > 0) & ~comp
        if int(np.count_nonzero(ring)) >= 16:
            ring_delta = delta[ring]
            if float(np.mean(ring_delta <= 28)) < 0.45 and float(np.median(ring_delta)) > 36:
                return False
        gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
        # A glyph mask includes its grey edge, so its deviation is high.
        # Artwork is the component that is textured and not mostly ink.
        dark_frac = float(np.mean(gray[comp] < 90))
        if dark_frac < 0.35 and float(np.std(gray[comp])) > 28 and float(np.median(gray[comp])) > 70:
            return False
    return True


def _text_only_lift_mask(content, crop, sel, zone=None):
    """Lift lettering that differs from its balloon, and leave the balloon.

    The background is the majority colour inside the bubble, not the page
    outside a mask that already swallowed the balloon.  Manga_Cleaner then
    keeps the contrasting strokes and drops marks that touch the rim or
    span the bubble.  comic-text-detector, manga-image-translator and
    PanelCleaner grow that stroke only across pixels that still differ
    from the balloon, so the anti-aliased edge travels and the flat fill
    stays.  Every column inside the selection is kept.  Without a
    replacement mask the balloon is the flat paper itself, so a panel
    border, a burst line and artwork overlapping the box stay on the page.
    """
    if content is None:
        return content
    content = np.asarray(content, dtype=bool)
    sel = np.asarray(sel, dtype=bool)
    band = cv2.dilate(sel.astype(np.uint8), np.ones((21, 21), np.uint8)) > 0
    zone_mask = None
    filled = False
    interior = None
    paper = None
    if zone is not None and np.any(zone):
        zone_mask = np.asarray(zone, dtype=bool)
        filled = _zone_is_filled_bubble(crop, zone_mask)
        if filled:
            allowed = (zone_mask | (cv2.dilate(sel.astype(np.uint8), np.ones((9, 9), np.uint8)) > 0)) & band
            interior = cv2.erode(zone_mask.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
            paper = zone_mask
        else:
            # A stroke-shaped replacement mask disappears if it is eroded.
            # Dilate it just far enough to hold the anti-aliased edge.
            allowed = cv2.dilate(zone_mask.astype(np.uint8), np.ones((9, 9), np.uint8)) > 0
            allowed &= band
        if int(np.count_nonzero(allowed)) < 40:
            allowed = band
            filled = False
            interior = None
            paper = None
    else:
        allowed = band
    # The balloon colour is the paper under the selection.  comic-text-detector,
    # PanelCleaner and Koharu store a stroke mask, and the majority of that
    # mask is ink.  Bubblewright reads the fill from the bubble itself.
    # Only a filled bubble zone may replace the selection as the colour sample.
    region = sel
    if filled and zone_mask is not None and int(np.count_nonzero(zone_mask & sel)) >= 80:
        region = zone_mask & band
    bg = _selection_balloon_color(crop, region)
    if bg is None:
        bg = _selection_balloon_color(crop, sel)
    if bg is None:
        return content
    structure = None
    # The flat paper is the balloon on both the replacement path and the
    # fallback.  A replacement mask that already swallowed the burst still
    # has to stop at that paper, the same way tun stops at the contour.
    flat = _flat_paper_zone(crop, sel, bg)
    if flat is not None:
        balloon, structure = _balloon_parts(flat)
        if balloon is not None and int(np.count_nonzero(balloon & sel)) >= 80:
            allowed = balloon & band
            filled = True
            interior = cv2.erode(balloon.astype(np.uint8), np.ones((7, 7), np.uint8)) > 0
            region = flat & band
            paper = balloon
            paper_bg = _dominant_flat_color(crop, flat)
            if paper_bg is not None:
                bg = paper_bg
    delta = np.max(np.abs(crop.astype(np.int16) - np.asarray(bg, dtype=np.int16)), axis=2)
    # The selection interior is the user's territory.  The balloon zone
    # above is derived from a band clipped around the box; a tight box
    # that cuts a text block ends that band inside the balloon, the
    # clipped glyphs then connect to the non-paper outside the band and
    # are classified as structure, so the whole clipped side stayed
    # behind while the rest moved.  Balloon restriction still applies
    # outside the box (neighbours, rim, artwork); inside it, owned
    # contrasting lettering lifts.  The component filter below still
    # rejects structure lines the earlier stages never claimed.
    allowed = allowed | sel
    # Balloon fill matches the background and stays, even when an earlier
    # stage stored that fill in the content mask.
    letter = content & allowed & (delta >= 22)
    # Every contrasting glyph the box owns is lettering.  Requiring it to
    # touch the current seed drops the next column when the seed is short.
    # The component filter below keeps that column and rejects the rim.
    letter |= allowed & band & (delta >= 30)
    if filled and interior is not None:
        # Strokes sit in holes of the paper, so "outside the eroded paper"
        # is the glyph itself.  Only the paper rim is the balloon outline.
        rim_source = paper if paper is not None else zone_mask
        border = rim_source & ~interior
        # Rim/structure verdicts come from the band-clipped balloon and
        # are only trusted outside the box (see allowed above); inside
        # the box the component filter decides.
        letter &= ~(border & ~sel)
    if structure is not None:
        letter &= ~(structure & ~sel)
    if not np.any(letter):
        return content
    n, labels, stats, _ = cv2.connectedComponentsWithStats(letter.astype(np.uint8), 8)
    kept = np.zeros(letter.shape, bool)
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    sel_near = cv2.dilate(sel.astype(np.uint8), np.ones((11, 11), np.uint8)) > 0
    region_area = max(1, int(np.count_nonzero(region)))
    paper_for_filter = paper if paper is not None else (zone_mask if filled else None)
    for i in range(1, n):
        area = int(stats[i, cv2.CC_STAT_AREA])
        bw = int(stats[i, cv2.CC_STAT_WIDTH])
        bh = int(stats[i, cv2.CC_STAT_HEIGHT])
        comp = labels == i
        if not np.any(comp & sel_near):
            continue
        # Ownership rescue: a glyph the box mostly covers is the user's
        # lettering even when the balloon/paper tests reject it.  Those
        # tests derive the balloon from a band clipped around the box, so
        # a tight box that cuts a text block manufactures an artificial
        # rim through the glyphs on the clipped side and the rim/paper
        # checks then drop that whole side (manga-image-translator's
        # complete_mask assigns components by overlap ratio, Koharu by
        # nearest box; both keep a mostly-covered component whole).
        # Structure lines and pieces the earlier stages never claimed
        # are not rescued, so a bubble outline or curtain line that
        # merely crosses the box still stays on the page.
        owned = (
            _component_owned(comp, sel, area)
            and not _is_structure(area, bw, bh, area)
            and area >= 0.12 * bw * bh
            and ((bw <= 88 and bh <= 88)
                 or int(np.count_nonzero(comp & content)) >= 0.5 * area)
            and float(np.median(delta[comp])) >= 24
            # Dark ink, or a piece earlier stages already claimed as
            # lettering.  A coloured curtain, balloon fill or panel
            # border inside the box is neither and stays.
            and (float(np.median(gray[comp])) < 160
                 or int(np.count_nonzero(comp & content)) >= 0.5 * area)
        )
        if not owned and not _lettering_component(comp, area, bw, bh, delta, crop, paper_for_filter, region_area, structure):
            continue
        if filled and interior is not None and not owned:
            rim_source = paper if paper is not None else zone_mask
            rim_interior = cv2.erode(rim_source.astype(np.uint8), np.ones((7, 7), np.uint8)) > 0
            rim = rim_source & ~rim_interior
            if int(np.count_nonzero(comp & rim)) >= 0.55 * area:
                continue
        kept |= comp
    if not np.any(kept):
        return content & allowed & (delta >= 22)
    # manga-image-translator scales the closing dilation with the glyph.
    # The added pixels still have to differ from the balloon, and they
    # stay inside the paper so the outline is not eaten.
    ys, xs = np.where(kept)
    span = int(min(ys.max() - ys.min() + 1, xs.max() - xs.min() + 1)) if len(xs) else 8
    grow = int(np.clip(round(span * 0.04), 2, 4))
    # tun and manga-image-translator grow the anti-aliased edge one pixel at
    # a time.  The wavefront stops at the balloon outline, so a burst spike
    # beside the glyph is not swallowed by a single wide dilation.
    blocked = np.zeros(kept.shape, bool)
    if structure is not None:
        blocked = cv2.dilate(structure.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
    balloon = None
    if paper_for_filter is not None:
        balloon = _filled_paper(paper_for_filter)
    grown = kept.copy()
    step_k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    for _ in range(grow):
        step = cv2.dilate(grown.astype(np.uint8), step_k) > 0
        add = step & ~grown & allowed & (delta >= 16) & ~blocked
        if filled and interior is not None:
            add &= interior | kept
        if balloon is not None:
            add &= balloon
        if not np.any(add):
            break
        grown |= add
    if filled:
        # Whole-glyph completion inside a balloon.  The band/allowed
        # masks above are search windows, not clipping boundaries: a
        # box that cuts through a glyph column used to lift only the
        # in-band sliver of each glyph, so the moved text looked
        # horizontally squeezed and overlapped the column that stayed.
        # BallonsTranslator/Koharu treat the text block as the object;
        # here every contrasting component the kept lettering already
        # touches, that the box itself intersects, travels whole.
        # Balloon rim and artwork contours are structure-sized and
        # stay on the page.
        ink = delta >= 22
        n, labels, stats, _ = cv2.connectedComponentsWithStats(
            ink.astype(np.uint8), 8)
        for i in range(1, n):
            area = int(stats[i, cv2.CC_STAT_AREA])
            bw = int(stats[i, cv2.CC_STAT_WIDTH])
            bh = int(stats[i, cv2.CC_STAT_HEIGHT])
            if area < 12 or bw > 120 or bh > 120:
                continue
            if _is_structure(area, bw, bh, area):
                continue
            if area < 0.08 * bw * bh:
                continue
            comp = labels == i
            if not np.any(comp & grown):
                continue
            if not np.any(comp & sel):
                continue
            grown |= comp
    return grown


def _restore_flat_pieces(crop, foot):
    """Fill each lettering piece from its own flat ring.

    Koharu retries a plain fill around every separate piece when the whole
    ring is spoiled by a line, and manga-text-cleaner does the same per
    mask component.  A glyph beside a burst spike still sits on flat paper
    even when the union ring does not.
    """
    foot = np.asarray(foot, dtype=bool)
    out = crop.copy()
    pending = np.zeros(foot.shape, bool)
    filled = False
    n, labels, _stats, _ = cv2.connectedComponentsWithStats(foot.astype(np.uint8), 8)
    for i in range(1, n):
        comp = labels == i
        color = _flat_ring_color(crop, comp)
        if color is None:
            pending |= comp
            continue
        out[comp] = color
        filled = True
    if not np.any(pending):
        return out, "flat_color"
    partial, mode = _restore_masked_background(crop, pending)
    out[pending] = partial[pending]
    if filled:
        return out, "flat_pieces"
    return out, mode


def _surround_is_paper(crop, foot):
    """True when the stroke sits on flat bubble paper rather than artwork.

    PanelCleaner and Bubblewright judge the ring around the mask, and the
    paper may be white, tinted or dark.  A ring of one colour is paper.
    """
    foot = np.asarray(foot, dtype=bool)
    ring = (cv2.dilate(foot.astype(np.uint8), np.ones((11, 11), np.uint8)) > 0) & ~foot
    if int(np.count_nonzero(ring)) < 32:
        return False
    color = _flat_ring_color(crop, foot)
    if color is None:
        return False
    delta = np.max(np.abs(crop.astype(np.int16) - np.asarray(color, np.int16)), axis=2)
    return float(np.mean(delta[ring] <= 28)) >= 0.62


def _restore_masked_background(crop, foot):
    """Rebuild the background under the lettering and leave every other pixel.

    Koharu fills a plain ring with that paper colour and otherwise inpaints
    from the known pixels around the mask.  comic-translate and IOPaint then
    paste the result only where the mask is set, so the drawing outside the
    stroke stays the original page.
    """
    foot = np.asarray(foot, dtype=bool)
    out = crop.copy()
    if not np.any(foot):
        return out, "none"
    flat = _flat_ring_color(crop, foot)
    if flat is not None:
        out[foot] = flat
        return out, "flat_color"
    ring = (cv2.dilate(foot.astype(np.uint8), np.ones((9, 9), np.uint8)) > 0) & ~foot
    if int(np.count_nonzero(ring)) >= 16:
        samples = crop[ring].astype(np.float32)
        if float(np.max(np.std(samples, axis=0))) <= 16.0:
            out[foot] = np.median(samples, axis=0).astype(np.uint8)
            return out, "ring_color"
    # The hole must already contain the outline.  MangaTranslator notes that
    # an outline left outside the mask is smeared back into the fill.  Telea
    # radius 5 is the Koharu smooth-gradient tier; BallonsTranslator uses
    # Navier-Stokes radius 3.  Only masked pixels are written back.
    mask = foot.astype(np.uint8) * 255
    filled = cv2.inpaint(crop, mask, 5, cv2.INPAINT_TELEA)
    alt = cv2.inpaint(crop, mask, 3, cv2.INPAINT_NS)
    ring = (cv2.dilate(foot.astype(np.uint8), np.ones((7, 7), np.uint8)) > 0) & ~foot
    if np.any(ring) and np.any(foot):
        ring_med = np.median(crop[ring].astype(np.float32), axis=0)
        telea_gap = float(np.mean(np.max(np.abs(filled[foot].astype(np.float32) - ring_med), axis=1)))
        ns_gap = float(np.mean(np.max(np.abs(alt[foot].astype(np.float32) - ring_med), axis=1)))
        if ns_gap + 4.0 < telea_gap:
            filled = alt
    out[foot] = filled[foot]
    return out, "telea_mask"


def _absorb_glyph_fringe(content, crop, sel):
    """Grow the lettering mask over its anti-aliased edge.

    manga-image-translator and BallonsTranslator dilate the refined text
    mask with a 5 px kernel before inpainting, otherwise the grey rim stays
    behind as a ghost.  The added pixels still have to belong to the glyph:
    bubble paper, a panel border and a curtain line stay on the page.
    """
    if content is None or not np.any(content):
        return content
    content = np.asarray(content, dtype=bool)
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    sat = crop.max(axis=2).astype(np.int16) - crop.min(axis=2).astype(np.int16)
    grown = cv2.dilate(content.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
    added = grown & ~content
    paper = _surround_is_paper(crop, content)
    if paper:
        # The grey anti-aliased edge differs from the balloon, whatever the
        # balloon colour is.  A white-only cutoff leaves that edge on a
        # yellow or dark balloon.
        ring = _flat_ring_color(crop, content)
        if ring is None:
            fringe = added & (gray < 248) & (sat < 60)
        else:
            delta = np.max(np.abs(crop.astype(np.int16) - np.asarray(ring, np.int16)), axis=2)
            fringe = added & (delta >= 16)
        # A bubble outline is a long dark arc.  Its pixels are not the
        # anti-aliased edge of a stroke sitting inside the balloon.
        dark = (gray < 90).astype(np.uint8)
        n, labels, stats, _ = cv2.connectedComponentsWithStats(dark, 8)
        border = np.zeros(gray.shape, bool)
        for i in range(1, n):
            area = int(stats[i, cv2.CC_STAT_AREA])
            bw = int(stats[i, cv2.CC_STAT_WIDTH])
            bh = int(stats[i, cv2.CC_STAT_HEIGHT])
            if _is_structure(area, bw, bh, area) or (max(bw, bh) > 80 and area < 0.28 * bw * bh):
                border |= labels == i
        fringe &= ~border
    else:
        fill = content & (sat >= 36) & (crop.max(axis=2) >= 70)
        if np.any(fill):
            med = np.median(crop[fill].astype(np.int16), axis=0)
            delta = np.max(np.abs(crop.astype(np.int16) - med), axis=2)
            fringe = added & (((sat >= 28) & (delta <= 78)) | (gray < 130))
        else:
            fringe = added & (gray < 160)
        # Keep a touching background line only inside this 5 px rim.
        fringe &= grown
    band = cv2.dilate(sel.astype(np.uint8), np.ones((11, 11), np.uint8)) > 0
    return content | (fringe & band)


def _owned_fill_components(fill, sel):
    """Keep fill pieces the box is on, including a stroke the box clips.

    A neighbouring shout can share the crop.  Its pieces stay only when
    the box covers them; a piece entirely outside the box is the other
    shout and is left on the page.
    """
    owned = np.zeros(fill.shape, bool)
    if not np.any(fill):
        return owned
    n, labels, stats, _ = cv2.connectedComponentsWithStats(fill.astype(np.uint8), 8)
    band = cv2.dilate(sel.astype(np.uint8), np.ones((17, 17), np.uint8)) > 0
    for i in range(1, n):
        area = int(stats[i, cv2.CC_STAT_AREA])
        if area < 12:
            continue
        comp = labels == i
        inside = int(np.count_nonzero(comp & sel))
        if inside <= 0:
            continue
        if _component_owned(comp, sel, area) or inside >= max(24, int(round(0.25 * area))):
            owned |= comp
        elif np.any(comp & band) and inside >= 16:
            # The box clips this stroke.  Keep the piece that stays with
            # the selection rather than the neighbour beyond the band.
            owned |= comp & band
    return owned


def _complete_lettering_mask(content, crop, sel):
    """Finish the lift mask so the outline and its grey edge travel too.

    MangaTranslator grows a glyph mask far enough to cover a thick outline,
    because an inpainter smears any outline fragment left outside the hole
    back into it.  comic-text-detector and BallonsTranslator dilate the
    refined mask for the same reason.  Growth here follows the owned fill:
    the dark rim beside that fill is lettering, while a curtain line, a
    bubble rim or the neighbouring shout stays background.
    """
    if content is None or not np.any(content):
        return content
    content = np.asarray(content, dtype=bool)
    sel = np.asarray(sel, dtype=bool)
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    sat = crop.max(axis=2).astype(np.int16) - crop.min(axis=2).astype(np.int16)
    maxc = crop.max(axis=2)
    fill = content & (sat >= 42) & (maxc >= 70)
    # A tinted balloon is saturated too.  Its pixels match the local
    # background, so they are not the fill of a coloured shout.
    bg = _dominant_flat_color(crop, sel)
    if bg is not None:
        bg_delta = np.max(np.abs(crop.astype(np.int16) - np.asarray(bg, dtype=np.int16)), axis=2)
        fill &= bg_delta >= 36
    dark = content & (gray < 150) & (sat < 60)
    # Dark dialogue can have a saturated anti-aliased rim.  That rim is
    # not a coloured shout, and rebuilding the mask from it drops the strokes.
    if int(np.count_nonzero(fill)) >= 80 and int(np.count_nonzero(fill)) > int(np.count_nonzero(dark)):
        owned = _owned_fill_components(fill, sel)
        if not np.any(owned):
            owned = fill & cv2.dilate(sel.astype(np.uint8), np.ones((21, 21), np.uint8))
        if not np.any(owned):
            return content
        med = np.median(crop[owned].astype(np.int16), axis=0)
        delta = np.max(np.abs(crop.astype(np.int16) - med), axis=2)
        foreign = fill & ~owned
        # Recover the same stroke where the box clipped it.  The search stays
        # near the selection and stops before the neighbouring shout.
        reach = cv2.dilate(sel.astype(np.uint8), np.ones((29, 29), np.uint8)) > 0
        same = reach & (sat >= 36) & (maxc >= 60) & (delta <= 58)
        grown = owned.copy()
        for _ in range(18):
            rim = cv2.dilate(grown.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
            add = rim & ~grown & same & ~foreign
            if not np.any(add):
                break
            grown |= add
        dist_own = cv2.distanceTransform((~grown).astype(np.uint8), cv2.DIST_L2, 5)
        if np.any(foreign):
            dist_foreign = cv2.distanceTransform((~foreign).astype(np.uint8), cv2.DIST_L2, 5)
        else:
            dist_foreign = np.full(grown.shape, 1e6, np.float32)
        # Outline thickness from the dark pixels that touch this fill.
        touch = (gray < 135) & (cv2.dilate(grown.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0) & ~grown
        if np.any(touch):
            thickness = int(np.clip(np.percentile(dist_own[touch], 80) + 2, 4, 10))
        else:
            thickness = 6
        dark = (gray < 140) & (dist_own <= thickness) & (dist_own <= dist_foreign + 0.5)
        # A curtain line that only grazes the rim continues away from the
        # fill.  Keep the dark pixels that stay beside this stroke.
        outline = np.zeros(grown.shape, bool)
        if np.any(dark):
            walk = dark | grown
            n, labels, _stats, _ = cv2.connectedComponentsWithStats(walk.astype(np.uint8), 8)
            seeds = set(np.unique(labels[grown]).tolist()) - {0}
            for i in seeds:
                outline |= (labels == i) & dark & ~grown
        letter = grown | outline
        # Grey edge between the stroke and the drawing.  Two pixels is the
        # anti-aliased rim comic-text-detector keeps; a flat curtain pixel
        # just outside that rim is background and stays.
        near_letter = cv2.dilate(letter.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
        edge = near_letter & ~letter
        edge &= dist_own <= dist_foreign + 0.5
        outer = cv2.dilate(letter.astype(np.uint8), np.ones((11, 11), np.uint8)) > 0
        ring = outer & ~near_letter
        if np.any(ring):
            bg = np.median(crop[ring].astype(np.int16), axis=0)
            bg_delta = np.max(np.abs(crop.astype(np.int16) - bg), axis=2)
            fringe = edge & ((bg_delta >= 18) | (gray < 150) | ((sat >= 28) & (delta <= 70)))
        else:
            fringe = edge & ((gray < 150) | (sat >= 28))
        return letter | fringe
    # Dialogue on paper.  The stroke core is already in the mask; the grey
    # fringe comic-text-detector dilates over is what otherwise remains as
    # specks.  A bubble rim or panel edge is a long dark arc and stays.
    ink = content & (gray < 200)
    if not np.any(ink):
        ink = content
    dark = (gray < 96).astype(np.uint8)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(dark, 8)
    structure = np.zeros(gray.shape, bool)
    for i in range(1, n):
        area = int(stats[i, cv2.CC_STAT_AREA])
        bw = int(stats[i, cv2.CC_STAT_WIDTH])
        bh = int(stats[i, cv2.CC_STAT_HEIGHT])
        if _is_structure(area, bw, bh, area) or (max(bw, bh) > 70 and area < 0.30 * bw * bh):
            structure |= labels == i
    guard = cv2.dilate(structure.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
    band = cv2.dilate(sel.astype(np.uint8), np.ones((21, 21), np.uint8)) > 0
    near = cv2.dilate(ink.astype(np.uint8), np.ones((7, 7), np.uint8)) > 0
    fringe = near & band & ~content & ~guard & (gray < 248) & (sat < 55)
    # Keep only fringe attached to this lettering, not a stray grey mark.
    if np.any(fringe):
        joined = fringe | ink
        n, labels, _stats, _ = cv2.connectedComponentsWithStats(joined.astype(np.uint8), 8)
        seeds = set(np.unique(labels[ink]).tolist()) - {0}
        keep = np.zeros(content.shape, bool)
        for i in seeds:
            keep |= labels == i
        fringe &= keep
    return content | fringe


def _separate_selected_lettering(content, sel, repl, origin, crop=None):
    """Keep the object the selection is about.

    An open sound-effect mask can swallow the neighbouring bubble text,
    and a bubble box can clip that sound effect. Moving either one then
    erases the other and leaves a torn background. Replaced dialogue is
    the MR mask; lettering outside that mask is the open effect.
    """
    if content is None or not repl or repl.get("mask") is None:
        return content
    my0, mx0 = origin
    h, w = content.shape
    replaced = np.asarray(repl["mask"][my0:my0 + h, mx0:mx0 + w]) > 0
    dialogue = _dialogue_guard(repl, origin, content.shape)
    open_hit = int(np.count_nonzero(content & sel & ~cv2.dilate(
        dialogue.astype(np.uint8), np.ones((7, 7), np.uint8))))
    dialogue_hit = int(np.count_nonzero(replaced & sel))
    if open_hit >= 180 and open_hit > dialogue_hit:
        if crop is None:
            guard = cv2.dilate(dialogue.astype(np.uint8), np.ones((7, 7), np.uint8)) > 0
        else:
            guard = _dialogue_strokes(crop, dialogue, content)
        content = content & ~guard
        # Detector fill, plus a Japanese instance the classifier stored as
        # text even though the MR mask never replaced it.
        seed = _crop_kind_union(repl, "effect", origin, content.shape) & ~guard
        pairs = (
            (repl.get("instances") or [], repl.get("instance_kinds") or []),
            (repl.get("base_instances") or [], repl.get("base_instance_kinds") or []),
        )
        for masks, kinds in pairs:
            for item, label in zip(masks, kinds):
                if label != "text":
                    continue
                piece = np.asarray(item[my0:my0 + h, mx0:mx0 + w], bool)
                area = int(np.count_nonzero(piece))
                if area and int(np.count_nonzero(piece & replaced)) < 0.25 * area:
                    seed |= piece & ~guard
        if int(np.count_nonzero(seed)) < 80:
            seed = content.copy()
        if crop is not None and int(np.count_nonzero(seed)) >= 80:
            lettering = _sfx_lettering_mask(crop, seed & ~guard)
            if int(np.count_nonzero(lettering)) >= 80:
                content = lettering & ~guard
            else:
                content = content & ~guard
                content = _grow_open_lettering(content, crop, blocked=guard)
        elif int(np.count_nonzero(seed)) >= 80:
            near = cv2.dilate(seed.astype(np.uint8), np.ones((21, 21), np.uint8)) > 0
            n, labels, _stats, _ = cv2.connectedComponentsWithStats(content.astype(np.uint8), 8)
            kept = np.zeros(content.shape, bool)
            for i in range(1, n):
                comp = labels == i
                if np.any(comp & near):
                    kept |= comp
            content = kept if np.any(kept) else content
    elif dialogue_hit >= 180 and dialogue_hit >= open_hit:
        open_seed = _open_effect_seed(repl, origin, content.shape, replaced)
        if crop is not None and np.any(open_seed):
            # The bang can cross the bubble rim.  Its fill and outline stay
            # on the page even where they overlap the dialogue mask.
            content = content & ~_sfx_lettering_mask(crop, open_seed)
        else:
            content = content & ~open_seed
        if crop is not None:
            content = _dialogue_lettering(crop, dialogue, content)
    return content.astype(bool)


def _ink_coverage(ink, sel, content):
    """Share of non-structure ink inside the selection that is lifted.

    Ink components that mostly continue outside the selection with a
    low fill ratio are page structure (bubble/panel contours, arm/leg
    outlines, speed lines), not lettering to lift."""
    check = ink & sel
    if not np.any(check):
        return 1.0
    n, labels, stats, _ = cv2.connectedComponentsWithStats(
        ink.astype(np.uint8), 8)
    structure = np.zeros(check.shape, bool)
    for i in range(1, n):
        comp = labels == i
        if not np.any(comp & sel):
            continue
        area = int(stats[i, cv2.CC_STAT_AREA])
        bw = int(stats[i, cv2.CC_STAT_WIDTH]); bh = int(stats[i, cv2.CC_STAT_HEIGHT])
        outside_frac = float(np.count_nonzero(comp & ~sel)) / max(1, area)
        if _is_structure(area, bw, bh, area) or (
                area < 0.25 * bw * bh and outside_frac > 0.30) or (
                area < 0.25 * bw * bh and max(bw, bh) > 90):
            structure |= comp & sel
            continue
        # Small ink fragments far from any lifted content are contour
        # segments (bubble arc), not lettering.
        if area < 300 and max(bw, bh) < 60 and np.any(content):
            dist = cv2.distanceTransform(
                (~content).astype(np.uint8), cv2.DIST_L2, 3)
            seg = comp & sel
            if np.any(seg) and float(dist[seg].min()) > 45:
                structure |= seg
    check &= ~structure
    total = int(np.count_nonzero(check))
    if not total:
        return 1.0
    covered = cv2.dilate(content.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
    return float(np.count_nonzero(check & covered)) / total


def _finish_state(base, user_box, crop_box, content, avoid, diagnostics, ink, sel, reference=None, reference_erase=None):
    """Assemble the prepared state from a content mask in crop coords."""
    mx0, my0, mx1, my1 = crop_box
    crop = base[my0:my1, mx0:mx1]
    ys, xs = np.where(content)
    if len(xs) == 0:
        raise ValueError("选区内没有可移动的内容")
    # Working box: user box union content, so clipped glyphs completed
    # outside the box move whole and geometry stays user-box based.
    x0 = min(user_box[0], int(xs.min()) + mx0)
    y0 = min(user_box[1], int(ys.min()) + my0)
    x1 = max(user_box[2], int(xs.max()) + 1 + mx0)
    y1 = max(user_box[3], int(ys.max()) + 1 + my0)
    h, w = base.shape[:2]
    # Margin so the AA matte ring and the dilated vacated footprint stay
    # inside the working box: no changed pixel lands outside the frame.
    x0, y0 = max(0, x0 - 3), max(0, y0 - 3)
    x1, y1 = min(w, x1 + 3), min(h, y1 + 3)
    alpha = np.zeros((y1 - y0, x1 - x0), np.uint8)
    content_box = content[y0 - my0:y1 - my0, x0 - mx0:x1 - mx0]
    alpha[content_box] = 255
    # Only the glyph travels.  A soft ring of neighbouring paper, curtain or
    # clothing would paste that background onto the destination.
    footprint = content.astype(np.uint8) * 255
    flat = _flat_ring_color(crop, content)
    if flat is not None:
        restored = crop.copy()
        restored[content] = flat
        restore_mode = "flat_color"
    else:
        restored, restore_mode = _restore_flat_pieces(crop, content)
        if restore_mode not in ("flat_color", "flat_pieces") and _surround_is_paper(crop, content):
            restored, restore_mode = _restore_plate(crop, footprint, avoid, reference, reference_erase)
            # Paper fill can still miss a stroke the ring classifier treated as
            # art.  The mask itself is the only area allowed to change.
            restored = np.asarray(restored).copy()
            restored[~(footprint > 0)] = crop[~(footprint > 0)]
    diagnostics = dict(diagnostics)
    diagnostics.setdefault("restore_mode", restore_mode)
    # Geometry stays on the user's selection.  The working box may be larger
    # so clipped glyphs and the matte ring move whole, but the purple frame
    # and the offset/scale inverse must not jump to that expanded rectangle.
    user = [int(v) for v in user_box]
    diagnostics["source_bbox"] = list(user)
    diagnostics["work_bbox"] = [x0, y0, x1, y1]
    diagnostics["moved_pixels"] = int(np.count_nonzero(content))
    diagnostics["content_coverage"] = round(
        float(np.count_nonzero(content & sel)) / max(1, int(np.count_nonzero(sel))), 3)
    diagnostics["ink_coverage"] = round(_ink_coverage(ink, sel, content), 4)
    diagnostics.setdefault("lift_mode", "foreground")
    return {
        "base": base, "box": list(user), "work_box": [x0, y0, x1, y1],
        "content": base[y0:y1, x0:x1].copy(), "alpha": alpha,
        "margin_box": [mx0, my0, mx1, my1], "restored_crop": restored,
        "footprint": footprint, "diagnostics": diagnostics,
    }


def _prepare_replacement(base, box, repl, user_box=None):
    """Move using replacement/Koharu data; None when selection has none.

    Retained artwork/SFX absent from both the MR mask and Koharu
    instances returns None (flat fallback) instead of pretending
    replacement data exists for it."""
    h, w = base.shape[:2]
    x0, y0, x1, y1 = box
    margin = 240
    mx0, my0 = max(0, x0 - margin), max(0, y0 - margin)
    mx1, my1 = min(w, x1 + margin), min(h, y1 + margin)
    crop = base[my0:my1, mx0:mx1]
    sel = np.zeros(crop.shape[:2], bool)
    sel[y0 - my0:y1 - my0, x0 - mx0:x1 - mx0] = True
    mask = repl["mask"][my0:my1, mx0:mx1] > 0
    koharu = repl.get("koharu_mask")
    koh_c = (koharu[my0:my1, mx0:mx1] > 0) if koharu is not None \
        else np.zeros(mask.shape, bool)
    instances = []
    partial_effect = False
    kinds = list(repl.get("instance_kinds") or [])
    for index, inst in enumerate(repl.get("instances") or []):
        m = inst[my0:my1, mx0:mx1]
        overlap = int(np.count_nonzero(m & sel))
        total = int(np.count_nonzero(m))
        kind = kinds[index] if index < len(kinds) else "text"
        open_effect = kind == "effect" or (
            total > 0 and int(np.count_nonzero(m & mask)) < 0.25 * total)
        if overlap >= 200 and overlap >= 0.22 * total:
            instances.append(m)
        elif open_effect and overlap >= 80:
            # A box around one small shout still belongs to that effect.
            # The lettering is clipped back to the box after segmentation.
            instances.append(m)
            partial_effect = True
    if np.count_nonzero(mask & sel) < 200 and not instances:
        return None
    # Allowed region: MR mask components intersecting the selection,
    # clipped to a band around it so a mask blob merged with neighbouring
    # text/artwork is not swallowed whole.
    allowed = np.zeros(mask.shape, bool)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(
        mask.astype(np.uint8), 8)
    for i in set(np.unique(labels[sel]).tolist()) - {0}:
        if stats[i, cv2.CC_STAT_WIDTH] * stats[i, cv2.CC_STAT_HEIGHT] \
                <= 3 * (x1 - x0) * (y1 - y0):
            allowed |= labels == i
    if np.count_nonzero(allowed & sel) < 200 and instances:
        for m in instances:
            allowed |= m
        allowed = cv2.dilate(allowed.astype(np.uint8),
                             np.ones((25, 25), np.uint8)) > 0
    allowed &= cv2.dilate(sel.astype(np.uint8), np.ones((41, 41), np.uint8)) > 0
    allowed = cv2.dilate(allowed.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
    seed_ring = (cv2.dilate(allowed.astype(np.uint8),
                            np.ones((7, 7), np.uint8)) > 0) & ~allowed
    bg, barrier = _barrier_background(crop, allowed, seed_ring)
    ink = _ink_of(crop)
    diff = np.max(np.abs(crop.astype(np.int16)
                         - repl["target"][my0:my1, mx0:mx1].astype(np.int16)), axis=2)
    seed_ink = (ink | (diff > 40)) & allowed
    content = np.zeros(allowed.shape, bool)
    for m in instances:
        content |= m
    if np.count_nonzero(content) >= 200:
        core = allowed & ~bg & ~barrier
        n, labels, stats, _ = cv2.connectedComponentsWithStats(
            core.astype(np.uint8), 8)
        # MR changed-pixel seed: solid lettering Koharu missed (a
        # retained glyph replaced in place) differs from the Japanese
        # original inside the mask; artwork/paper does not.
        for i in range(1, n):
            area = int(stats[i, cv2.CC_STAT_AREA])
            if area < 200:
                continue
            comp = labels == i
            if np.any(comp & sel) and \
                    np.count_nonzero(comp & (diff > 40)) > 0.35 * area:
                content |= comp
        dist_seed = cv2.distanceTransform(
            (~content).astype(np.uint8), cv2.DIST_L2, 5)
        # Expand into outline/backing components against the seed,
        # clipped to a band so hair/paper texture is not carried.
        for _pass in range(3):
            grown = cv2.dilate(content.astype(np.uint8),
                               np.ones((11, 11), np.uint8)) > 0
            added = False
            for i in range(1, n):
                area = int(stats[i, cv2.CC_STAT_AREA])
                if area < 40:
                    continue
                comp = labels == i
                if np.count_nonzero(comp & content) > 0.6 * area:
                    continue
                if not np.any(comp & grown):
                    continue
                keep = False
                if np.count_nonzero(comp & seed_ink) > 0.35 * area:
                    keep = True
                else:
                    near_out = seed_ring & (cv2.dilate(
                        comp.astype(np.uint8), np.ones((7, 7), np.uint8)) > 0)
                    edge = comp & (cv2.dilate(
                        seed_ring.astype(np.uint8), np.ones((7, 7), np.uint8)) > 0)
                    if np.count_nonzero(near_out) >= 24 \
                            and np.count_nonzero(edge) >= 24:
                        median = np.median(crop[comp], axis=0).astype(float)
                        d = np.max(np.abs(
                            crop[near_out].astype(float) - median), axis=1)
                        keep = float(np.percentile(d, 25)) > 38
                    elif area >= 300 and not np.any(comp & seed_ring):
                        keep = True
                if keep:
                    content |= comp & (dist_seed <= 12)
                    added = True
            if not added:
                break
        content, backing_added = _add_backing_components(
            content, bg, barrier, allowed, crop, seed_ring)
        content = cv2.dilate(content.astype(np.uint8),
                             np.ones((5, 5), np.uint8)) > 0
        content &= cv2.dilate(sel.astype(np.uint8),
                              np.ones((161, 161), np.uint8)) > 0
        move_source = "replacement_koharu"
    else:
        cand = allowed & ~bg
        content = _filter_components(cand, seed_ink, allowed, crop, seed_ring)
        content, backing_added = _add_backing_components(
            content, bg, barrier, allowed, crop, seed_ring)
        move_source = "replacement"
    content = _complete_selection_lettering(content, crop, sel)
    content = _separate_selected_lettering(content, sel, repl, (my0, mx0), crop)
    content = _own_selected_glyphs(content, crop, sel)
    content = _keep_boxed_components(content, sel)
    content = _absorb_glyph_fringe(content, crop, sel)
    content = _complete_lettering_mask(content, crop, sel)
    dialogue = _dialogue_guard(repl, (my0, mx0), content.shape)
    dialogue_hit = int(np.count_nonzero(dialogue & sel))
    content = _text_only_lift_mask(
        content, crop, sel, dialogue if dialogue_hit >= 80 else None)
    # A dialogue text instance is one object (Koharu/BallonsTranslator
    # text block).  When the box covers a substantial share of it, the
    # whole block moves: component ownership by centre-in-box dropped
    # the column whose glyph centres sat a few pixels outside a tight
    # box, leaving that column behind to overlap the moved one.
    # Only contrasting pixels of the instance lift, so balloon paper
    # stored in the instance mask stays behind.
    bg = _selection_balloon_color(crop, sel)
    if bg is not None:
        delta = np.max(np.abs(crop.astype(np.int16)
                              - np.asarray(bg, dtype=np.int16)), axis=2)
        for index, inst in enumerate(repl.get("instances") or []):
            if (kinds[index] if index < len(kinds) else "text") != "text":
                continue
            m = inst[my0:my1, mx0:mx1]
            total = int(np.count_nonzero(m))
            overlap = int(np.count_nonzero(m & sel))
            if total < 200 or overlap < 200 or overlap < 0.35 * total:
                continue
            seed = m & (delta >= 22)
            near = cv2.dilate(seed.astype(np.uint8),
                              np.ones((5, 5), np.uint8)) > 0
            content |= seed | (near & (delta >= 16)
                               & cv2.dilate(m.astype(np.uint8),
                                            np.ones((9, 9), np.uint8)) > 0)
    if np.count_nonzero(content) < 200:
        return None
    avoid = cv2.dilate((mask | koh_c).astype(np.uint8),
                       np.ones((9, 9), np.uint8)) > 0
    reference = reference_erase = None
    if not backing_added and repl.get("base_instances"):
        erase = np.zeros(mask.shape, bool)
        for inst in repl["base_instances"]:
            m = inst[my0:my1, mx0:mx1]
            if np.count_nonzero(m & sel) >= 100:
                erase |= m
        if np.any(erase):
            reference = repl["target"][my0:my1, mx0:mx1]
            # The lifted rim and halo are lettering too.  Leaving them out
            # of the erase copies the Japanese ghost back from the original.
            erase |= content
            reference_erase = cv2.dilate(erase.astype(np.uint8),
                                         np.ones((11, 11), np.uint8)) > 0
    return _finish_state(base, user_box or box, [mx0, my0, mx1, my1], content, avoid,
                         {"move_source": move_source}, ink, sel,
                         reference, reference_erase)


def prepare_move_scale(base_bgr: np.ndarray, selection_mask: np.ndarray, box,
                       replacement=None) -> dict:
    """Lift content + restore vacated footprint once (selection crop only)."""
    base = np.asarray(base_bgr)
    mask = np.asarray(selection_mask)
    if base.ndim != 3 or base.shape[2] != 3 or mask.shape != base.shape[:2]:
        raise ValueError("移动/缩放需要与当前结果同尺寸的选区蒙版")
    ux0, uy0, ux1, uy1 = [int(v) for v in box]
    user_box = [ux0, uy0, ux1, uy1]
    h, w = base.shape[:2]
    # Search margin only.  The returned geometry box stays the user selection.
    x0, y0 = max(0, ux0 - 3), max(0, uy0 - 3)
    x1, y1 = min(w, ux1 + 3), min(h, uy1 + 3)
    if x1 - x0 < 3 or y1 - y0 < 3 or cv2.countNonZero(mask[uy0:uy1, ux0:ux1]) <= 0:
        raise ValueError("请先框选要移动/缩放的已贴区域")
    box = [x0, y0, x1, y1]
    if replacement is not None:
        state = _prepare_replacement(base, box, replacement, user_box=user_box)
        if state is not None:
            return state
    # Flat fallback: barrier segmentation on the selection crop.
    margin = 240
    mx0, my0 = max(0, x0 - margin), max(0, y0 - margin)
    mx1, my1 = min(w, x1 + margin), min(h, y1 + margin)
    crop = base[my0:my1, mx0:mx1]
    sel = np.zeros(crop.shape[:2], bool)
    sel[y0 - my0:y1 - my0, x0 - mx0:x1 - mx0] = True
    ink = _ink_of(crop)
    # Whole-component completion: a box clipping a glyph/SFX stroke
    # expands to that ink component (capped, glyph-like only), so the
    # clipped fragment is neither left behind nor moved cut.
    ex0, ey0, ex1, ey1 = x0, y0, x1, y1
    n, labels, stats, _ = cv2.connectedComponentsWithStats(
        ink.astype(np.uint8), 8)
    sel_area = max(1, (x1 - x0) * (y1 - y0))
    for i in set(np.unique(labels[sel]).tolist()) - {0}:
        bx = int(stats[i, cv2.CC_STAT_LEFT]) + mx0
        by = int(stats[i, cv2.CC_STAT_TOP]) + my0
        bw = int(stats[i, cv2.CC_STAT_WIDTH]); bh = int(stats[i, cv2.CC_STAT_HEIGHT])
        area = int(stats[i, cv2.CC_STAT_AREA])
        if bw * bh > 2.5 * sel_area or area < 0.06 * bw * bh:
            continue  # border arc / artwork contour, not a glyph
        if bx < x0 - 96 or by < y0 - 96 or bx + bw > x1 + 96 or by + bh > y1 + 96:
            continue
        ex0, ey0 = min(ex0, bx - 3), min(ey0, by - 3)
        ex1, ey1 = max(ex1, bx + bw + 3), max(ey1, by + bh + 3)
    allowed = np.zeros(sel.shape, bool)
    allowed[max(0, ey0 - my0):ey1 - my0, max(0, ex0 - mx0):ex1 - mx0] = True
    seed_ring = (cv2.dilate(allowed.astype(np.uint8),
                            np.ones((7, 7), np.uint8)) > 0) & ~allowed
    bg, barrier = _barrier_background(crop, allowed, seed_ring)
    cand = allowed & ~bg
    content = _filter_components(cand, ink & allowed, allowed, crop, seed_ring)
    content, backing_added = _add_backing_components(
        content, bg, barrier, allowed, crop, seed_ring)
    # Whole ink components: glyph-like ink inside the selection that
    # barrier filtering dropped as fragments is lifted entire; page
    # structure (low fill / thin lines / mostly outside) stays behind.
    n, labels, stats, _ = cv2.connectedComponentsWithStats(
        ink.astype(np.uint8), 8)
    near_content = cv2.dilate(content.astype(np.uint8),
                              np.ones((15, 15), np.uint8)) > 0
    for i in range(1, n):
        area = int(stats[i, cv2.CC_STAT_AREA])
        bw = int(stats[i, cv2.CC_STAT_WIDTH]); bh = int(stats[i, cv2.CC_STAT_HEIGHT])
        if area < 16 or _is_structure(area, bw, bh, area):
            continue
        if area < 0.18 * bw * bh:
            continue
        comp = labels == i
        if np.count_nonzero(comp & sel) < 0.6 * area:
            continue
        if not np.any(comp & near_content):
            continue  # artwork contour fragment away from lettering
        content |= comp & allowed
    content = _complete_selection_lettering(content, crop, sel)
    if replacement is not None:
        content = _separate_selected_lettering(content, sel, replacement, (my0, mx0), crop)
    content = _own_selected_glyphs(content, crop, sel)
    content = _keep_boxed_components(content, sel)
    content = _absorb_glyph_fringe(content, crop, sel)
    content = _complete_lettering_mask(content, crop, sel)
    zone = None
    if replacement is not None:
        dialogue = _dialogue_guard(replacement, (my0, mx0), content.shape)
        if int(np.count_nonzero(dialogue & sel)) >= 80:
            zone = dialogue
    content = _text_only_lift_mask(content, crop, sel, zone)
    if np.count_nonzero(content) < 200:
        raise ValueError("选区内没有可移动的文字")
    avoid = cv2.dilate(ink.astype(np.uint8), np.ones((9, 9), np.uint8)) > 0
    return _finish_state(base, user_box, [mx0, my0, mx1, my1], content, avoid,
                         {"move_source": "flat_fallback"}, ink, sel)


def _aligned_transform(user_box, work_box, offset, scale_pct, shape):
    """Transform the user frame and the content box with one shared shift.

    The purple frame follows the selection.  Lifted pixels follow the
    working box, scaled about the selection centre.  Page-edge clamping
    translates both rectangles together so a move cannot change size.
    """
    scale = clamp_scale(scale_pct)
    new_user = transformed_box(user_box, offset, scale, shape)
    # Unclamped user frame, so the content box uses the same pivot.
    raw_user = transform_rect_about(user_box, user_box, offset, scale)
    raw_work = transform_rect_about(work_box, user_box, offset, scale)
    shift_x = new_user[0] - raw_user[0]
    shift_y = new_user[1] - raw_user[1]
    new_work = [raw_work[0] + shift_x, raw_work[1] + shift_y,
                raw_work[2] + shift_x, raw_work[3] + shift_y]
    # If the content box still leaves the page, shift both frames back
    # without resizing.  A working box larger than the page is clipped later.
    h, w = int(shape[0]), int(shape[1])
    wx0, wy0, wx1, wy1 = new_work
    dx = dy = 0
    if wx1 - wx0 <= w:
        if wx0 < 0:
            dx = -wx0
        elif wx1 > w:
            dx = w - wx1
    if wy1 - wy0 <= h:
        if wy0 < 0:
            dy = -wy0
        elif wy1 > h:
            dy = h - wy1
    if dx or dy:
        new_user = [new_user[0] + dx, new_user[1] + dy, new_user[2] + dx, new_user[3] + dy]
        new_work = [wx0 + dx, wy0 + dy, wx1 + dx, wy1 + dy]
    return new_user, new_work, scale


def render_move_scale(state: dict, offset, scale_pct) -> dict:
    """Composite one geometry from a prepared state (union crop only)."""
    base = state["base"]; h, w = base.shape[:2]
    user_box = [int(v) for v in state["box"]]
    work_box = [int(v) for v in state.get("work_box") or state["box"]]
    x0, y0, x1, y1 = work_box
    new_box, new_work, scale = _aligned_transform(user_box, work_box, offset, scale_pct, (h, w))
    eff_offset, eff_scale = offset_scale_for_box(user_box, new_box)
    # Same size as the selection means the user only moved the frame.
    if (new_box[2] - new_box[0] == user_box[2] - user_box[0]
            and new_box[3] - new_box[1] == user_box[3] - user_box[1]):
        eff_scale = 100
    if new_box == user_box and new_work == work_box:
        raise ValueError("位置和大小没有变化")
    content, alpha = state["content"], state["alpha"]
    a, b, c, d = new_work
    if (c - a, d - b) != (x1 - x0, y1 - y0):
        # Premultiplied resize: resizing colour and alpha separately lets
        # background paper bleed into thin strokes; premultiplying keeps
        # stroke colour pure and alpha as true coverage.  Use the shared
        # lettering sampler (rev4 coverage-blend, no sharpening):
        # area/linear resampling greys small glyph strokes at any scale,
        # which reads as blur even for a 1% change.
        from .roundtrip_resampling import resize_ink
        alpha_f = alpha.astype(np.float32) / 255.0
        alpha_out, premul = resize_ink(alpha_f, content.astype(np.float32),
                                      (c - a, d - b), scale)
        alpha = np.rint(np.clip(alpha_out, 0, 1) * 255).astype(np.uint8)
        t1 = np.maximum(alpha_out, 1e-6)[..., None]
        content = np.clip(premul / t1, 0, 255).astype(np.uint8)
    # Clip the destination to the page; source crop follows the same slice.
    pa, pb = max(0, a), max(0, b)
    pc, pd = min(w, c), min(h, d)
    mx0, my0, mx1, my1 = state["margin_box"]
    foot_ys, foot_xs = np.where(state["footprint"] > 0)
    if len(foot_xs):
        fx0, fy0 = int(foot_xs.min()) + mx0, int(foot_ys.min()) + my0
        fx1, fy1 = int(foot_xs.max()) + 1 + mx0, int(foot_ys.max()) + 1 + my0
    else:
        fx0, fy0, fx1, fy1 = x0, y0, x1, y1
    ux0 = min(x0, pa, user_box[0], new_box[0], fx0)
    uy0 = min(y0, pb, user_box[1], new_box[1], fy0)
    ux1 = max(x1, pc, user_box[2], new_box[2], fx1)
    uy1 = max(y1, pd, user_box[3], new_box[3], fy1)
    ux0, uy0 = max(0, ux0), max(0, uy0)
    ux1, uy1 = min(w, ux1), min(h, uy1)
    preview = base[uy0:uy1, ux0:ux1].copy()
    # Vacated footprint: paste restored plate only where footprint is.
    mx0, my0, mx1, my1 = state["margin_box"]
    rx0, ry0 = max(ux0, mx0), max(uy0, my0)
    rx1, ry1 = min(ux1, mx1), min(uy1, my1)
    restored = state["restored_crop"]
    if rx1 > rx0 and ry1 > ry0:
        foot = state["footprint"][ry0 - my0:ry1 - my0, rx0 - mx0:rx1 - mx0] > 0
        dst = preview[ry0 - uy0:ry1 - uy0, rx0 - ux0:rx1 - ux0]
        src = restored[ry0 - my0:ry1 - my0, rx0 - mx0:rx1 - mx0]
        dst[foot] = src[foot]
    if pc > pa and pd > pb:
        src_x0, src_y0 = pa - a, pb - b
        roi = preview[pb - uy0:pd - uy0, pa - ux0:pc - ux0].astype(np.float32)
        piece = content[src_y0:src_y0 + (pd - pb), src_x0:src_x0 + (pc - pa)]
        piece_a = alpha[src_y0:src_y0 + (pd - pb), src_x0:src_x0 + (pc - pa)]
        t = (piece_a.astype(np.float32) / 255.0)[..., None]
        preview[pb - uy0:pd - uy0, pa - ux0:pc - ux0] = np.rint(
            roi * (1 - t) + piece.astype(np.float32) * t).astype(np.uint8)
    else:
        piece_a = np.zeros((0, 0), np.uint8)
    # Binary authority: every pixel the preview changed (or owns) is
    # written verbatim on replay, so preview == committed result exactly.
    authority = np.zeros((uy1 - uy0, ux1 - ux0), np.uint8)
    if rx1 > rx0 and ry1 > ry0:
        foot = state["footprint"][ry0 - my0:ry1 - my0, rx0 - mx0:rx1 - mx0] > 0
        region = authority[ry0 - uy0:ry1 - uy0, rx0 - ux0:rx1 - ux0]
        region[foot] = 255
    if pc > pa and pd > pb:
        moved = authority[pb - uy0:pd - uy0, pa - ux0:pc - ux0]
        moved[piece_a > 0] = 255
    patch = np.dstack((preview, authority))
    return {
        "preview_crop": preview, "patch_box": [ux0, uy0, ux1, uy1],
        "patch": patch, "authority": authority, "new_box": new_box,
        "offset": eff_offset, "scale": eff_scale,
        "diagnostics": dict(state["diagnostics"]),
    }


def build_move_scale(base_bgr: np.ndarray, selection_mask: np.ndarray, box,
                     offset, scale_pct, replacement=None) -> dict:
    """One-shot prepare+render with a full-page ``preview`` (compat API)."""
    state = prepare_move_scale(base_bgr, selection_mask, box, replacement=replacement)
    result = render_move_scale(state, offset, scale_pct)
    preview = np.asarray(base_bgr).copy()
    ux0, uy0, ux1, uy1 = result["patch_box"]
    preview[uy0:uy1, ux0:ux1] = result["preview_crop"]
    result["preview"] = preview
    return result


__all__ = [
    "SCALE_MIN", "SCALE_MAX", "clamp_scale", "transformed_box",
    "offset_scale_for_box", "corner_scale_factor", "transform_rect_about", "build_move_scale",
    "prepare_move_scale", "render_move_scale", "load_replacement_data",
]
