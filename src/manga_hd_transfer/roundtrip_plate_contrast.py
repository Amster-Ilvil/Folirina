"""Plate-aware lettering for dark and complex clean backgrounds.

Translation rasters often arrive as hollow white faces with black outlines,
or as solid black ink. White-matte extraction treats a white face as
transparent, and solid black ink disappears on a dark plate. This pass
looks at the clean plate immediately around each glyph:

* a verified hollow white face keeps an opaque white body and its black
  keyline, and any missed chamber on a dark plate is filled;
* solid dark ink on a dark plate is redrawn as a white face with a thin
  black keyline, without a white sticker halo.

Light paper is left unchanged. Explicit user palettes are not overridden
by the caller.
"""
from __future__ import annotations

import cv2 as cv
import numpy as np
from scipy.ndimage import distance_transform_edt

from .roundtrip_dark_white import render as dark_render
from .roundtrip_lettering_defaults import _is_uniform_strip_chamber, opaque_white_faces


def _gray(plate):
    if plate.ndim == 2:
        return plate
    return cv.cvtColor(plate, cv.COLOR_RGB2GRAY)


def surround_luminance(alpha, plate, mask):
    """Median and lower quartile of the clean plate just outside a glyph."""
    gray = _gray(plate)
    seed = np.uint8(mask)
    if not seed.any():
        return 255.0, 255.0
    kernel = cv.getStructuringElement(cv.MORPH_ELLIPSE, (9, 9))
    ring = (cv.dilate(seed, kernel) > 0) & ~mask & (alpha < .18)
    if int(ring.sum()) < 8:
        ring = (cv.dilate(seed, kernel) > 0) & ~mask
    if not ring.any():
        return 255.0, 255.0
    samples = gray[ring]
    return float(np.median(samples)), float(np.percentile(samples, 25))


def plate_is_dark(median, lower):
    """Dark or locally complex enough that black ink loses contrast."""
    return median <= 128 or (median <= 158 and lower <= 72)


def _components(alpha):
    solid = alpha >= .40
    count, labels, stats, _ = cv.connectedComponentsWithStats(np.uint8(solid), connectivity=8)
    if count > 1 and np.any((alpha > .14) & ~solid):
        dist, near = distance_transform_edt(~solid, return_indices=True)
        fringe = (alpha > .14) & ~solid & (dist <= 3.)
        labels[fringe] = labels[near[0][fringe], near[1][fringe]]
    return labels, stats


def _owned_chamber(alpha, face, part):
    """Face pixels whose nearest ink belongs to this component."""
    if face is None or not np.any(face) or not np.any(part):
        return np.zeros(part.shape, bool)
    ink = alpha >= .40
    if not ink.any():
        return np.zeros(part.shape, bool)
    _, near = distance_transform_edt(~ink, return_indices=True)
    owned = face & part[near[0], near[1]]
    return owned


def _enclosed_holes(part, alpha):
    """Pixels sealed inside this outline, including a missed inner white stroke.

    The flood runs over the full ink matte so a chamber sealed jointly
    by this component and a neighbouring divider still counts, but the
    result is scoped to this component's filled silhouette: without
    that, every solid glyph's counter on the page is an "enclosed
    hole" of whichever hollow glyph is being reinforced, and the
    inner-core recovery paints those counters opaque white blanks.
    """
    solid = np.uint8(part | (alpha >= .40))
    pad = np.pad(solid, 1, constant_values=0)
    mask = np.zeros((pad.shape[0] + 2, pad.shape[1] + 2), np.uint8)
    cv.floodFill(pad, mask, (0, 0), 2)
    exterior = pad[1:-1, 1:-1] == 2
    holes = ~solid.astype(bool) & ~exterior
    scope = cv.dilate(np.uint8(_filled_silhouette(part)),
                      np.ones((3, 3), np.uint8)) > 0
    return holes & scope


def _filled_silhouette(part):
    """Component mask with enclosed counters filled, used only for ratios."""
    mask = np.uint8(part)
    contours, _ = cv.findContours(mask, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE)
    filled = np.zeros_like(mask)
    if contours:
        cv.drawContours(filled, contours, -1, 1, cv.FILLED)
    return filled.astype(bool)


def _chamber_is_letter_face(alpha, part, chamber):
    """A hollow face occupies the letter body. A solid glyph's counter does not."""
    if int(chamber.sum()) < 8:
        return False
    ink = int((part & (alpha >= .40)).sum())
    body = int(_filled_silhouette(part | chamber).sum())
    if ink < 4 or body < 8:
        return False
    # Outline ink is a minority of a hollow letter. Solid strokes fill the body,
    # and their enclosed counters stay smaller than the ink.
    return int(chamber.sum()) >= max(8, .28 * ink) and int(chamber.sum()) >= .22 * body and ink <= .78 * body


def _hollow_component(donor, alpha, face, part):
    """True when this glyph already carries a white face inside a dark outline."""
    chamber = _owned_chamber(alpha, face, part)
    if not _chamber_is_letter_face(alpha, part, chamber):
        return False
    gray = cv.cvtColor(donor, cv.COLOR_RGB2GRAY)
    ink = part & (alpha >= .40)
    dark_outline = float(np.mean(gray[ink] <= 70)) >= .55
    # Topology already accepted the chamber. JPEG and outline leak can pull
    # the mean down, so the median of the owned chamber is the witness.
    bright_face = float(np.median(gray[chamber])) >= 168
    # Solid black letters also enclose white counters. Their silhouette stays
    # mostly dark; a hollow letter is mostly the white face.
    silhouette = _filled_silhouette(part | chamber)
    if not silhouette.any():
        return False
    body_is_face = float(np.mean(gray[silhouette] <= 90)) <= .56 and float(np.mean(gray[silhouette] >= 180)) >= .36
    return dark_outline and bright_face and body_is_face


def _adaptive_white_ramp(gray, ink_mask, face_mask):
    """White-face transition from this glyph's own ink and face brightness."""
    l_ink = float(np.percentile(gray[ink_mask], 25)) if ink_mask.any() else 25.0
    l_face = float(np.percentile(gray[face_mask], 75)) if face_mask.any() else 245.0
    span = max(40.0, l_face - l_ink)
    # Below 55% of the span the keyline antialias stays untouched. Above 85%
    # the face is opaque. The band between them rises linearly.
    lo = l_ink + 0.55 * span
    hi = l_ink + 0.85 * span
    return lo, max(lo + 16.0, hi)


def _inner_stroke_cores(part, alpha, gray, permit, face=None):
    """White cores of strokes nested inside a cavity, not the cavity itself.

    A hollow counter is bright on the white donor because the paper shows
    through. Filling every bright enclosed pixel paints those counters shut.
    A nested stroke is a smaller bright opening wrapped by its own dark rim,
    beside a larger cavity of the same glyph.
    """
    holes = _enclosed_holes(part, alpha)
    if not holes.any():
        return np.zeros(part.shape, bool)
    count, labels, stats, _ = cv.connectedComponentsWithStats(np.uint8(holes), connectivity=8)
    if count <= 2:
        return np.zeros(part.shape, bool)
    areas = stats[1:, cv.CC_STAT_AREA]
    largest = int(areas.max())
    cores = np.zeros(part.shape, bool)
    for index, area in enumerate(areas, 1):
        if area < 4 or int(area) >= largest:
            continue
        component = labels == index
        if float(np.median(gray[component])) < 200:
            continue
        ring = (cv.dilate(np.uint8(component), np.ones((3, 3), np.uint8)) > 0) & ~component
        if not ring.any():
            continue
        wrapped = float(np.mean((alpha[ring] >= .35) & (gray[ring] <= 110)))
        if wrapped < .45:
            continue
        # A background pocket sealed between neighbouring glyphs is
        # also a bright hole wrapped by dark keylines.  Only a chamber
        # already verified as face, or a uniform strip sharing a thin
        # divider wall with a verified face, is a nested stroke core;
        # pockets sit a full keyline away from every face.
        if face is not None and np.any(face):
            overlap = float(np.count_nonzero(component & face)) / float(area)
            if overlap < .5 and not _is_uniform_strip_chamber(component, face):
                continue
        cores |= component & permit
    return cores


def _reinforce_hollow(sty, color, face, part, permit, alpha, donor, raw_rgb=None,
                      protect=None):
    """Keep this glyph's white body opaque with a smooth keyline transition."""
    # Ownership must use the full ink matte. A mask that contains only this
    # component makes every face pixel "nearest" to it and paints the page.
    chamber = _owned_chamber(alpha, face, part)
    near = cv.dilate(np.uint8(part), cv.getStructuringElement(cv.MORPH_ELLIPSE, (7, 7))) > 0
    chamber = chamber & near
    reach = cv.dilate(np.uint8(part | chamber), np.ones((3, 3), np.uint8)) > 0
    gray = cv.cvtColor(donor, cv.COLOR_RGB2GRAY) if donor.ndim == 3 else donor

    ink_core = part & (alpha >= .45)
    face_core = cv.erode(np.uint8(chamber), np.ones((3, 3), np.uint8)) > 0
    lo, hi = _adaptive_white_ramp(gray, ink_core, face_core)

    # Raise only the white face. The keyline transition follows this glyph's
    # own brightness, so antialias pixels are not snapped to opaque white.
    wall = (part | near) & (alpha >= .40) & (gray <= lo)
    body = chamber & reach & permit & ~wall & (gray > lo)
    cores = _inner_stroke_cores(part, alpha, gray, permit, face)
    if cores.any():
        band = cv.dilate(np.uint8(cores), np.ones((3, 3), np.uint8)) > 0
        holes = _enclosed_holes(part, alpha)
        body |= band & holes & permit & ~wall & (gray > lo)
        chamber = chamber | cores
    filled = 0
    if body.any():
        smooth = np.clip((gray.astype(np.float32) - lo) / (hi - lo), 0.0, 1.0)
        target_a = np.where(body, np.maximum(sty, smooth), sty)
        add_w = np.clip(target_a - sty, 0.0, 1.0)
        missing = body & (sty < .98) & (smooth > 0.5)
        filled = int(missing.sum())
        if np.any(add_w > 0):
            base = color.astype(np.float32)
            new_c = base * (1.0 - add_w[..., None]) + 255.0 * add_w[..., None]
            color[body] = np.clip(np.rint(new_c[body]), 0, 255).astype(color.dtype)
            sty[body] = target_a[body]

    # Clear any stray white sticker halo generated outside the glyph's black
    # keyline while keeping the interior white face and keyline AA intact.
    outline = part & (alpha >= .35) & (gray <= lo)
    halo_zone = cv.dilate(np.uint8(part | body), cv.getStructuringElement(cv.MORPH_ELLIPSE, (17, 17))) > 0
    keep = cv.dilate(np.uint8(outline | body), np.ones((3, 3), np.uint8)) > 0
    # ``face`` is the cluster-gated fill evidence; halo clearing must
    # still protect every verified chamber/rim pixel, or gating the
    # fill also thins the white outline of neighbouring solid glyphs.
    shield = face if protect is None else protect
    halo = halo_zone & ~keep & ~shield & permit & (sty > .02) & (color.min(axis=2) >= 200)
    if halo.any():
        sty[halo] = 0
        color[halo] = 0

    # Restore the keyline from pigment that has already had the white matte
    # removed. The raw donor still carries the JPEG white blend.
    if outline.any():
        sty[outline] = np.maximum(sty[outline], alpha[outline])
        if raw_rgb is not None:
            dark = raw_rgb.max(axis=2) <= 96
            restore = outline & dark
            color[restore] = raw_rgb[restore]
        else:
            color[outline] = donor[outline] if donor.ndim == 3 else 0
    return filled


def _enclosed_bright_cavity(part, alpha, gray, face=None):
    """True when a component encloses a bright white stroke core (e.g. '一')."""
    holes = _enclosed_holes(part, alpha)
    if not holes.any():
        return None
    bright = holes & (gray >= 180)
    if face is not None and np.any(face) and bright.any():
        # Drop background pockets sealed between glyphs: keep only
        # verified face chambers and uniform strips sharing a thin
        # divider wall with one.
        count, labels, stats, _ = cv.connectedComponentsWithStats(
            np.uint8(bright), connectivity=8)
        kept = np.zeros_like(bright)
        for index, area in enumerate(stats[1:, cv.CC_STAT_AREA], 1):
            component = labels == index
            overlap = float(np.count_nonzero(component & face)) / max(1, int(area))
            if overlap >= .5 or _is_uniform_strip_chamber(component, face):
                kept |= component
        bright = kept
    if int(bright.sum()) < 6:
        return None
    ink = int((part & (alpha >= .40)).sum())
    if ink < 4:
        return None
    if int(bright.sum()) >= max(6, int(.12 * ink)):
        return bright
    return None


def _double_outlined_white_rings(donor):
    """Recover the white halo ring of double-outlined black glyphs.

    In a black glyph wrapped by a white halo and a thin black outer keyline:
      depth 0 = thin outer black keyline
      depth 1 = white halo ring
      depth 2 = solid black glyph body
      depth >= 3 (odd) = internal counter (kept transparent by _nested_counter_holes)

    Returns a boolean mask of the white ring pixels (excluding the dark body).
    """
    gray = cv.cvtColor(donor, cv.COLOR_RGB2GRAY) if donor.ndim == 3 else donor
    solid = np.uint8(gray < 175)
    contours, tree = cv.findContours(solid, cv.RETR_TREE, cv.CHAIN_APPROX_SIMPLE)
    rings = np.zeros(gray.shape, bool)
    if tree is None:
        return rings
    tree = tree[0]
    h, w = gray.shape
    for i, c in enumerate(contours):
        parent = int(tree[i, 3])
        if parent < 0 or int(tree[parent, 3]) != -1:
            continue  # only depth == 1
        child = int(tree[i, 2])
        if child < 0:
            continue  # must contain at least one depth-2 dark glyph body
        x, y, bw, bh = cv.boundingRect(c)
        if x <= 0 or y <= 0 or x + bw >= w or y + bh >= h:
            continue
        area = cv.contourArea(c)
        if area < 40 or area > 0.55 * h * w:
            continue
        # Subtract depth-2 dark glyph bodies from the depth-1 cavity so only
        # the white halo ring remains.
        win = np.s_[y:y + bh, x:x + bw]
        shift = (-x, -y)
        ring_mask = cv.drawContours(np.zeros((bh, bw), np.uint8), contours, i, 1, cv.FILLED, offset=shift) > 0
        j = child
        child_area = 0.0
        while j >= 0:
            child_area += cv.contourArea(contours[j])
            cv.drawContours(ring_mask.view(np.uint8), contours, j, 0, cv.FILLED, offset=shift)
            j = int(tree[j, 0])
        if child_area < 20 or child_area > 0.92 * area:
            continue
        ring_only = ring_mask & (gray[win] >= 180)
        if int(ring_only.sum()) < 24:
            continue
        # Verify the ring is genuinely bright neutral white between the outer
        # keyline and the inner dark glyph body.
        if float(np.median(gray[win][ring_mask])) < 185:
            continue
        # Reject huge panel frames / bubbles with sparse text: the ring (or
        # touching sibling column rings sharing one outer keyline) should hug
        # the dark body rather than span a wide open paper interior.
        outer_area = max(1.0, cv.contourArea(contours[parent]))
        sibling_area = 0.0
        s = int(tree[parent, 2])
        while s >= 0:
            sibling_area += cv.contourArea(contours[s])
            s = int(tree[s, 0])
        if sibling_area / outer_area < 0.45:
            continue
        ring_ratio = float(ring_only.sum()) / max(1.0, float(area - child_area))
        if ring_ratio < 0.45:
            continue
        # The described glyph is black body + black keyline.  A coloured
        # solid glyph (e.g. magenta 個) has the same contour nesting --
        # counter cavity around an inner stroke -- but its ink is
        # saturated pigment, not neutral black; filling its counter as a
        # white halo ring plugs the stroke interior with a blank.
        if donor.ndim == 3:
            outer_filled = cv.drawContours(
                np.zeros((bh, bw), np.uint8), contours, parent, 1, cv.FILLED,
                offset=shift) > 0
            ink_win = outer_filled & (gray[win] < 175)
            if ink_win.any():
                px = donor[win][ink_win].astype(np.int16)
                neutral_dark = (px.max(axis=1) - px.min(axis=1) < 28) & (gray[win][ink_win] <= 110)
                if float(np.mean(neutral_dark)) < 0.70:
                    continue
        rings[win] |= ring_only
    return rings


def _nested_counter_holes(donor):
    """Bright enclosed counters nested inside a double-outlined glyph body.

    In a black glyph wrapped by a white halo and a thin black outer keyline:
      depth 0 = outer black keyline
      depth 1 = white outer halo ring
      depth 2 = solid black glyph body
      depth >= 3 (odd) = internal negative space/counter (e.g. 口/目/日)

    Returning those depth >= 3 white cavities lets the background show through
    generically for any character while keeping the outer white ring intact.
    """
    gray = cv.cvtColor(donor, cv.COLOR_RGB2GRAY) if donor.ndim == 3 else donor
    solid = np.uint8(gray < 175)
    contours, tree = cv.findContours(solid, cv.RETR_TREE, cv.CHAIN_APPROX_SIMPLE)
    holes = np.zeros(gray.shape, bool)
    if tree is None:
        return holes
    tree = tree[0]
    for i, c in enumerate(contours):
        depth = 0
        parent = int(tree[i, 3])
        while parent >= 0:
            depth += 1
            parent = int(tree[parent, 3])
        if depth >= 3 and depth % 2 == 1:
            area = cv.contourArea(c)
            if 4 <= area <= 12000:
                cv.drawContours(holes.view(np.uint8), contours, i, 1, cv.FILLED)
    return holes


def _layer_is_uniform_pure_black(alpha, plate):
    """True only when the whole layer sits on a genuinely flat pure-black background."""
    mask = alpha >= .40
    if not mask.any():
        return False
    gray = _gray(plate)
    kernel = cv.getStructuringElement(cv.MORPH_ELLIPSE, (9, 9))
    ring = (cv.dilate(np.uint8(mask), kernel) > 0) & ~mask & (alpha < .18)
    if int(ring.sum()) < 16:
        ring = (cv.dilate(np.uint8(mask), kernel) > 0) & ~mask
    if int(ring.sum()) < 16:
        return False
    samples = gray[ring]
    return float(np.median(samples)) <= 18 and float(np.percentile(samples, 90)) <= 45


def restyle_dark_plate(donor, raw_alpha, raw_rgb, plate, permit, sty, color, face_evidence,
                       outline_px=None):
    """Restyle only glyphs whose clean-plate surround is dark.

    ``sty`` and ``color`` are updated in place and also returned.
    """
    alpha = np.asarray(raw_alpha, np.float32)
    sty = np.asarray(sty, np.float32)
    color = np.asarray(color)
    permit = np.asarray(permit, bool)
    # Local detection still sees small white interiors. Page topology covers
    # chambers that a crop edge would otherwise drop, so keep both.
    face = opaque_white_faces(donor)
    if face_evidence is not None:
        face = face | np.asarray(face_evidence, bool)
    changed = 0
    filled = 0
    outlined = 0
    # Recover genuine white halo rings of double-outlined black glyphs
    # (e.g. thick black body + white ring + thin black outer keyline) that
    # opaque_white_faces rejects as container cavities.
    double_rings = _double_outlined_white_rings(donor)
    if double_rings.any():
        face = face | double_rings
        add_ring = double_rings & permit & (alpha < .40)
        if add_ring.any():
            missing = add_ring & (sty < .98)
            filled += int(missing.sum())
            w_add = np.clip(1.0 - sty[add_ring], 0.0, 1.0)
            color[add_ring] = np.clip(
                np.rint(color[add_ring].astype(np.float32) * (1.0 - w_add[:, None]) + 255.0 * w_add[:, None]),
                0, 255
            ).astype(color.dtype)
            sty[add_ring] = 1.0
            changed += 1
    # Keep outer white rings, but let enclosed counters nested inside
    # double-outlined dark glyphs show the background plate through.
    nested_counters = _nested_counter_holes(donor)
    if nested_counters.any():
        face = face & ~nested_counters
        clear_counters = nested_counters & permit & (sty > .02) & (color.min(axis=2) >= 200)
        if clear_counters.any():
            sty[clear_counters] = 0
            color[clear_counters] = 0
    # Per-component geometry alone cannot tell a hollow face from a
    # solid glyph's counter: a thin-stroked 田 encloses more white than
    # ink and reads as a white-faced glyph, so reinforcing it plugs the
    # counter with an opaque blank over the plate.  Only chambers in a
    # text cluster with hollow evidence (face a substantial fraction of
    # cluster ink, as in the backing/fill decisions) may be reinforced
    # opaque; solid counters stay transparent negative space.
    from .roundtrip_sfx_backing import clustered_face_fill
    gated_face = clustered_face_fill(alpha > .14, face)
    labels, stats = _components(alpha)
    gray = cv.cvtColor(donor, cv.COLOR_RGB2GRAY)
    dark_ids = []
    hollow_ids = set()
    plate_stats = {}
    for index, (x, y, w, h, area) in enumerate(stats[1:], 1):
        if area < 6:
            continue
        part = labels == index
        median, lower = surround_luminance(alpha, plate, part & (alpha >= .40))
        plate_stats[index] = (median, lower)
        if _hollow_component(donor, alpha, gated_face, part):
            filled += _reinforce_hollow(sty, color, gated_face, part, permit, alpha, donor, raw_rgb=raw_rgb, protect=face)
            hollow_ids.add(index)
            changed += 1
            continue
        if not plate_is_dark(median, lower):
            continue
        dark_ids.append(index)
    layer_is_hollow = len(hollow_ids) >= 2
    # Whole-layer decision: only convert solid black text to white when the
    # entire layer sits on a genuinely flat, uniform pure-black background.
    # Never split a sentence or individual radicals into half-black/half-white.
    layer_is_pure_black = _layer_is_uniform_pure_black(alpha, plate)
    solid_ids = []
    for index in dark_ids:
        if index in hollow_ids:
            continue
        part = labels == index
        ink = part & (alpha >= .40)
        # Antialias crumbs beside a hollow glyph are not solid black letters.
        if int(ink.sum()) < 8 or float(np.mean(gray[ink] <= 80)) < .62:
            continue
        # A dark outline that still owns a light chamber is hollow, even when
        # the strict witness missed it. Redrawing that outline as a white
        # stroke would erase the translated glyph.
        chamber = _owned_chamber(alpha, gated_face, part)
        silhouette = _filled_silhouette(part | chamber)
        body_is_face = bool(silhouette.any()) and float(np.mean(gray[silhouette] <= 90)) <= .56 and float(np.mean(gray[silhouette] >= 180)) >= .36
        if (_chamber_is_letter_face(alpha, part, chamber) and body_is_face
                and float(np.median(gray[chamber])) >= 150):
            filled += _reinforce_hollow(sty, color, gated_face, part, permit, alpha, donor, raw_rgb=raw_rgb, protect=face)
            hollow_ids.add(index)
            changed += 1
            continue
        # In a hollow white-text layer, an un-recovered single-stroke glyph
        # (such as '一') encloses a bright white cavity. Reinforce that cavity
        # as white face instead of inverting it with dark_render.
        if layer_is_hollow:
            cavity = _enclosed_bright_cavity(part, alpha, gray, gated_face)
            if cavity is not None:
                filled += _reinforce_hollow(sty, color, gated_face | cavity, part, permit, alpha, donor, raw_rgb=raw_rgb, protect=face)
                hollow_ids.add(index)
                changed += 1
                continue
            # Small dark inner marks (e.g. inner square of '回') beside hollow
            # glyphs should keep their original outline instead of inverting.
            if int(ink.sum()) < 140:
                continue
        if not layer_is_pure_black:
            continue
        solid_ids.append(index)
    if solid_ids:
        chosen = np.isin(labels, solid_ids) & (alpha > .08)
        if chosen.any():
            halo = cv.dilate(np.uint8(chosen), cv.getStructuringElement(cv.MORPH_ELLIPSE, (13, 13))) > 0
            # Clear the previous automatic white rim so the new black keyline
            # is the only contrast edge. Other glyphs stay untouched.
            foreign = (alpha > .14) & ~chosen
            clear = halo & ~foreign & permit
            sty[clear] = 0
            color[clear] = 0
            local_alpha = np.where(chosen, alpha, 0).astype(np.float32)
            local_permit = permit & (halo | chosen)
            rendered_a, rendered_c, info = dark_render(
                donor, local_alpha, raw_rgb, plate, local_permit,
                np.where(chosen, sty, 0), np.where(chosen[..., None], color, 0),
                None, outline_px=outline_px)
            hit = rendered_a > .01
            sty[hit] = rendered_a[hit]
            color[hit] = rendered_c[hit]
            outlined += int(info.get("outline_pixels") or 0)
            filled += int(info.get("face_pixels") or 0)
            changed += len(solid_ids)
    return sty, color, dict(changed=changed, filled=filled, outlined=outlined,
                            dark_components=len(dark_ids))
