"""Silhouette backing, residual-SFX clearing and uniform white outline.

Outlined / hollow lettering (black keyline, white face) is only opaque
inside its enclosed chambers in the legacy pipeline.  The open negative
space between strokes and between glyphs stays transparent, so any old
lettering the clean plate kept shows through the translated glyphs.

This module supplies the missing generic pieces, shared by the full-sheet,
direct-white and layered roundtrip paths:

* :func:`silhouette_backing` -- glyph silhouette = ink + verified white
  face, closed with an elliptical kernel whose radius scales with the
  glyph size (em), holes filled.  Closing bridges the open negative
  space between neighbouring strokes of one glyph without expanding the
  outer envelope the way a plain dilation (or a rectangle) would.
* :func:`residual_sfx_clear` -- old outlined SFX still present on the
  clean plate inside the detector box (closed dark loops with a bright
  chamber and bright halo ring, compact, not touching the search border)
  is inpainted from its surroundings.  Long art lines, panel frames and
  large dark regions do not match that signature and are left alone.
* :func:`auto_outline_width` / :func:`background_needs_outline` -- a
  uniform exterior white rim for dark lettering on a dark or busy plate:
  width = clamp(0.04 em, 2, 3) px (SFX clamp(0.09 em, 2, 5)), decided from the
  plate luminance in a ring around the glyphs.  Light uniform paper
  gets no rim.  An explicit ``white_outline_px`` (including 0) always
  wins over this automatic choice.

The rim itself is rendered with the existing signed-distance band
``clip(radius + 0.5 - dist, 0, 1)`` restricted to the exterior flood
(:func:`roundtrip_ink_fill.glyph_white_outline`).  That band is the
Euclidean (round-join) dilation of the glyph alpha minus the glyph --
the same geometry as an OpenCV ``MORPH_ELLIPSE`` dilation, but with
sub-pixel antialiasing and no staircase at diagonal joins, and it can
never eat into the stroke because it is composited behind the ink and
only where the exterior flood reaches.  :func:`ellipse_outline_alpha`
keeps the literal ellipse-dilation variant for comparison tests.

Switches (default on, conservative evidence gates below):
``FOLIRINA_SFX_BACKING=0`` disables backing + residual clearing,
``FOLIRINA_AUTO_WHITE_OUTLINE=0`` disables the automatic rim.  A single
region can opt out (or force backing) with the edit field
``sfx_backing`` False/True.
"""
from __future__ import annotations

import os

import cv2 as cv
import numpy as np


def backing_enabled(edit=None):
    if edit is not None and edit.get("sfx_backing") is False:
        return False
    return os.environ.get("FOLIRINA_SFX_BACKING", "1").strip() not in ("0", "false", "False")


def auto_outline_enabled():
    return os.environ.get("FOLIRINA_AUTO_WHITE_OUTLINE", "1").strip() not in ("0", "false", "False")


def estimate_em(ink, region_box=None):
    """Approximate glyph size (em) in page pixels from the ink extent.

    A vertical column is one em wide, a horizontal row one em tall, a
    single glyph roughly square.  Falls back to the detector box.

    The ink may be a whole unassigned sheet layer holding several
    captions far apart; the layer bounding box is then page-sized and
    must not be mistaken for one glyph.  Estimate from the connected
    components instead: the area-weighted upper quartile of component
    extents tracks the full glyphs while ignoring radicals, dots and
    speckle.  A single elongated cluster (one column/row) keeps the
    extent rule.
    """
    ink = np.asarray(ink, bool)
    if ink.any():
        count, _labels, stats, _cent = cv.connectedComponentsWithStats(
            ink.astype(np.uint8), connectivity=8)
        total = int(ink.sum())
        comps = [(max(int(w), int(h)), int(a))
                 for _x, _y, w, h, a in stats[1:]
                 if a >= max(40, 0.01 * total)]
        if len(comps) >= 3:
            comps.sort()
            acc = 0
            for extent, area in comps:
                acc += area
                if acc >= 0.75 * sum(a for _e, a in comps):
                    return float(extent)
        ys, xs = np.nonzero(ink)
        w = int(xs.max() - xs.min() + 1)
        h = int(ys.max() - ys.min() + 1)
        if max(w, h) >= 1.6 * max(1, min(w, h)):
            return float(min(w, h))
        return float(max(w, h))
    if region_box is not None:
        x, y, u, v = (int(t) for t in region_box)
        return float(max(8, min(u - x, v - y)))
    return 24.0


OUTLINE_PRESETS = ("thin", "thick")


def outline_preset_width(em, preset):
    """Rim width for the manual thin/thick presets, scaled by glyph size.

    Thin (ordinary lettering): clamp(0.04 em, 2, 3).  At a wider rim
    neighbouring glyphs' rims merge into one white slab and the
    lettering reads as a sticker pasted over the art.
    Thick (display / SFX lettering): clamp(0.09 em, 3, 5), in line
    with the stroke ratios other lettering tools use (koharu caps a
    stroke at 1/8 em, manga-translator-ui defaults to 0.07 em with a
    suggested 0.05-0.15 range).  The same function resolves the
    automatic choice and the repair-tool preset buttons, so manual
    and automatic rims can never drift apart; the width spinbox then
    fine-tunes in single pixels.
    """
    if preset == "thick":
        return int(max(3, min(5, round(0.09 * float(em)))))
    return int(max(2, min(3, round(0.04 * float(em)))))


def auto_outline_preset(kind=None, ink=None):
    """Which preset the automatic pipeline picks for this lettering.

    Detector-labelled SFX and genuinely large display glyphs
    (em >= 84 px) get the thick rim; ordinary dialogue/caption text
    gets the thin rim.  ``ink`` is the accepted glyph mask when the
    caller has it, so unassigned display lettering is still sized
    from its own glyphs rather than the detector label alone.
    """
    if kind == "tight_sfx":
        return "thick"
    if ink is not None and np.asarray(ink, bool).any() and estimate_em(ink) >= 84:
        return "thick"
    return "thin"


def outline_width_for_em(em, kind=None):
    """Uniform rim width for automatic lettering outlines."""
    preset = "thick" if kind == "tight_sfx" or float(em) >= 84 else "thin"
    return outline_preset_width(em, preset)


def _fill_holes(mask):
    ext = np.pad((~mask).astype(np.uint8), 1, constant_values=1)
    cv.floodFill(ext, None, (0, 0), 2, flags=4)
    return mask | (ext[1:-1, 1:-1] == 1)


def hollow_evidence(ink, face):
    """True when a verified white face proves outlined/hollow lettering.

    Solid lettering encloses only small counters; a hollow glyph's face
    is a substantial fraction of its keyline ink.
    """
    ink_n = int(np.count_nonzero(ink))
    face_n = int(np.count_nonzero(face)) if face is not None else 0
    return ink_n >= 24 and face_n >= max(30, 0.30 * ink_n)


def silhouette_backing(ink, face, permit=None, *, em=None, close_factor=0.16):
    """Opaque backing silhouette for outlined lettering (bool mask).

    ``ink`` is the accepted glyph ink, ``face`` its verified enclosed
    white chambers.  The union is closed with an elliptical kernel of
    radius ~0.16 em (bridging open negative space between strokes of
    the same glyph) and hole-filled.  If that would balloon into a slab
    (area > 2.6x the glyph body) the radius shrinks until it does not.
    The result never extends beyond a dilation of the glyph body by the
    closing radius, and is intersected with ``permit`` when given.
    """
    ink = np.asarray(ink, bool)
    body = ink if face is None else (ink | np.asarray(face, bool))
    if not body.any():
        return np.zeros_like(body)
    if em is None:
        em = estimate_em(ink)
    radius = int(max(2, min(10, round(close_factor * em))))
    body_n = int(body.sum())
    silhouette = _fill_holes(body)
    while radius >= 2:
        kernel = cv.getStructuringElement(cv.MORPH_ELLIPSE, (2 * radius + 1, 2 * radius + 1))
        closed = cv.morphologyEx(body.astype(np.uint8), cv.MORPH_CLOSE, kernel) > 0
        candidate = _fill_holes(closed)
        # Closing must not invent territory far from the glyph body.
        reach = cv.dilate(body.astype(np.uint8), kernel) > 0
        candidate &= reach
        if int(candidate.sum()) <= 2.6 * body_n or radius == 2:
            silhouette = candidate
            break
        radius -= 2
    if permit is not None:
        silhouette &= np.asarray(permit, bool)
    return silhouette


def text_clusters(ink, face=None):
    """Spatial clusters of lettering (one caption/bubble/SFX block each).

    Glyphs are joined by dilating roughly one glyph gap, the same
    clustering ``background_needs_outline`` decides with, so backing,
    rim and background decisions can never disagree about what one
    text block is.  Returns ``(count, labels)`` over the ink+face body.
    """
    body = np.asarray(ink, bool)
    if face is not None:
        body = body | np.asarray(face, bool)
    if not body.any():
        return 0, np.zeros(body.shape, np.int32)
    joined = cv.dilate(body.astype(np.uint8),
                       cv.getStructuringElement(cv.MORPH_ELLIPSE, (31, 31))) > 0
    return cv.connectedComponents(joined.astype(np.uint8), connectivity=8)


def clustered_silhouette_backing(ink, face, permit=None):
    """Silhouette backing decided per text cluster, never per layer.

    One unassigned sheet layer can hold solid dialogue, coloured
    lettering and white-faced outlined glyphs at once.  The outlined
    cluster's white face must not license a white silhouette slab
    behind its solid neighbours (their inter-glyph negative space
    would be painted white over the bubble/artwork), so each cluster
    needs its own hollow evidence and its own glyph-size estimate.
    Returns ``(backing, outlined_clusters)`` where the second value
    marks ink belonging to clusters that already carry a verified
    white face + keyline.
    """
    ink = np.asarray(ink, bool)
    face = np.zeros_like(ink) if face is None else np.asarray(face, bool)
    backing = np.zeros_like(ink)
    outlined = np.zeros_like(ink)
    count, labels = text_clusters(ink, face)
    for i in range(1, count):
        cluster = labels == i
        cluster_ink = ink & cluster
        if not cluster_ink.any():
            continue
        cluster_face = face & cluster
        if not hollow_evidence(cluster_ink, cluster_face):
            continue
        outlined |= cluster_ink
        # Outlined glyphs touch each other through their keylines, so
        # ink components merge into whole columns and ink-based em
        # reads the column, not the glyph.  The verified face chambers
        # stay one per glyph; size from them (plus keyline allowance)
        # whenever they are substantial, capped by the ink estimate.
        em = estimate_em(cluster_ink)
        if cluster_face.any():
            em = min(em, estimate_em(cluster_face) * 1.25)
        # Verified face chambers are already opaque; closing only has
        # to seal small keyline gaps.  The full SFX radius bridges the
        # gap between neighbouring columns and paints a white wedge
        # over the artwork between them.
        backing |= silhouette_backing(
            cluster_ink, cluster_face,
            None if permit is None else np.asarray(permit, bool) & cluster,
            em=em, close_factor=0.08)
    return backing, outlined


def clustered_face_fill(ink, face):
    """White-face chambers that may be painted opaque, per text cluster.

    ``opaque_white_faces`` topology cannot tell a hollow glyph's white
    face from a solid glyph's enclosed counter (田, 巴, 個...): both are
    bright chambers sealed by ink, and a thin-stroked solid glyph's
    counter can even outweigh its ink.  Painting every chamber opaque
    plugs solid counters with flat white/grey blanks that hide the
    plate (bubble tint, screentone, artwork) showing through them --
    rendered text layers in BallonsTranslator / manga-image-translator /
    koharu keep counters transparent for exactly this reason; only a
    genuinely hollow face is opaque.  The cluster ratio separates the
    two: in hollow lettering most glyphs carry a face, so face is a
    substantial fraction of cluster ink, while solid text encloses
    only occasional small counters.  Same clustering and evidence gate
    as the silhouette backing, so fill, backing and rim decisions can
    never disagree about what one text block is.  Explicit user fill
    modes do not pass through here.
    """
    ink = np.asarray(ink, bool)
    face = np.zeros_like(ink) if face is None else np.asarray(face, bool)
    fill = np.zeros_like(ink)
    if not face.any():
        return fill
    count, labels = text_clusters(ink, face)
    for i in range(1, count):
        cluster = labels == i
        cluster_face = face & cluster
        if not cluster_face.any():
            continue
        if hollow_evidence(ink & cluster, cluster_face):
            fill |= cluster_face
    return fill


def keyline_silhouettes(ink, donor_rgb=None):
    """Filled silhouettes of source lettering wrapped in a keyline.

    Some translated lettering already carries a connected white backing
    bounded by a thin outer keyline (a whole column inside one wavy
    outline).  White-matte extraction keeps the keyline and glyphs but
    makes the backing transparent, so it must be rebuilt as one opaque
    silhouette -- per-glyph rims leave the inter-glyph gaps showing the
    plate and read as fragmented stickers.  Evidence: a long outer
    contour (a column/row, not one glyph) whose filled area is mostly
    bright cavity with glyph ink inside (ink ratio well below a solid
    glyph's), the same contour-nesting witness other lettering tools
    use for outlined text.  Solid dialogue glyphs are glyph-sized with
    ink ratio >= ~0.8 and never match.
    """
    ink = np.asarray(ink, bool)
    out = np.zeros_like(ink)
    if not ink.any():
        return out
    contours, tree = cv.findContours(ink.astype(np.uint8), cv.RETR_TREE,
                                     cv.CHAIN_APPROX_SIMPLE)
    if tree is None:
        return out
    tree = tree[0]
    for i, contour in enumerate(contours):
        if tree[i, 3] != -1 or tree[i, 2] < 0:
            continue
        x, y, bw, bh = cv.boundingRect(contour)
        if min(bw, bh) < 12 or max(bw, bh) < 1.55 * min(bw, bh):
            continue
        area = cv.contourArea(contour)
        if area < 600:
            continue
        win = np.s_[y:y + bh, x:x + bw]
        filled = cv.drawContours(np.zeros((bh, bw), np.uint8), contours, i,
                                 1, cv.FILLED, offset=(-x, -y)) > 0
        ink_in = ink[win] & filled
        ratio = float(ink_in.sum()) / max(1, int(filled.sum()))
        if not 0.25 <= ratio <= 0.75:
            continue
        cavity = filled & ~ink[win]
        if donor_rgb is not None and cavity.any():
            bright = float(np.mean(
                np.asarray(donor_rgb)[win][cavity].min(axis=1) >= 200))
            if bright < 0.85:
                continue
        out[win] |= filled
    return out


def connected_backing(ink, face=None, permit=None, *, em=None, expand=None,
                      donor_rgb=None):
    """One connected white silhouette behind a text cluster.

    Geometry follows the reference lettering style: the backing hugs
    the glyph column/row outline with rounded joins, bridges the
    inter-glyph and inter-column gaps, and covers plate screentone and
    line art inside it -- neither a per-glyph rim ring nor a rectangle.
    A source keyline silhouette is authoritative when present;
    otherwise the ink+face body is closed at ~0.16 em (bridging glyph
    gaps) and expanded by the rim margin.
    """
    ink = np.asarray(ink, bool)
    if not ink.any():
        return np.zeros_like(ink)
    if em is None:
        em = estimate_em(ink)
    if expand is None:
        expand = int(max(2, min(4, round(0.05 * float(em)))))
    expand = int(max(0, min(16, expand)))
    body = keyline_silhouettes(ink, donor_rgb)
    if not body.any() or int((body & ink).sum()) < 0.5 * int(ink.sum()):
        body = silhouette_backing(ink, face, None, em=em, close_factor=0.16)
    if expand:
        kernel = cv.getStructuringElement(
            cv.MORPH_ELLIPSE, (2 * expand + 1, 2 * expand + 1))
        body = cv.dilate(body.astype(np.uint8), kernel) > 0
        body = _fill_holes(body)
    if permit is not None:
        body &= np.asarray(permit, bool)
    return body


def clustered_connected_backing(ink, face, plate, permit=None, *,
                                donor_rgb=None, expand=None, force=False):
    """Connected backing decided per text cluster.

    Automatic trigger (any one, per cluster): verified hollow face;
    a source keyline silhouette wrapping the cluster; or dark lettering
    on a genuinely dark plate (ring median <= 150) where a thin rim
    cannot separate it from the artwork.  Ordinary dialogue on a light
    or mid-tone bubble keeps the thin rim only -- a white slab there
    reads as a sticker.  ``force`` is the manual repair-tool switch and
    applies to every cluster in the layer.  Returns
    ``(backing, backed_ink)`` like :func:`clustered_silhouette_backing`.
    """
    ink = np.asarray(ink, bool)
    face = np.zeros_like(ink) if face is None else np.asarray(face, bool)
    backing = np.zeros_like(ink)
    backed = np.zeros_like(ink)
    count, labels = text_clusters(ink, face)
    keyline = keyline_silhouettes(ink, donor_rgb)
    for i in range(1, count):
        cluster = labels == i
        cluster_ink = ink & cluster
        if not cluster_ink.any():
            continue
        cluster_face = face & cluster
        trigger = force or hollow_evidence(cluster_ink, cluster_face)
        if not trigger and keyline.any():
            covered = int((keyline & cluster_ink).sum())
            trigger = covered >= 0.5 * int(cluster_ink.sum())
        if not trigger and plate is not None:
            needs, median, _dark = background_needs_outline(cluster_ink, plate)
            trigger = bool(needs and median <= 150)
        if not trigger:
            continue
        em = estimate_em(cluster_ink)
        if cluster_face.any() and hollow_evidence(cluster_ink, cluster_face):
            em = min(em, estimate_em(cluster_face) * 1.25)
        backing |= connected_backing(
            cluster_ink, cluster_face,
            None if permit is None else np.asarray(permit, bool) & cluster,
            em=em, expand=expand, donor_rgb=donor_rgb)
        backed |= cluster_ink
    return backing, backed


def residual_sfx_clear(base, ink, region_box, *, em=None, permit=None):
    """Inpaint old outlined SFX left on the clean plate inside the box.

    ``base`` is the plate crop (RGB), ``ink`` the translated glyph ink in
    the same crop, ``region_box`` the detector box in crop coordinates.
    Returns ``(mask, rgb)``: pixels to repaint and their inpainted
    colours, or ``(empty, base)`` when nothing matches.  A residual
    glyph is a compact dark component with a bright enclosed chamber
    and a mostly bright surrounding ring (its white halo), fully inside
    the search window; art lines and frames touch the border, enclose
    no chamber, or are far larger than one glyph.
    """
    base = np.asarray(base)
    empty = np.zeros(base.shape[:2], bool)
    if base.ndim != 3 or region_box is None:
        return empty, base
    if em is None:
        em = estimate_em(ink, region_box)
    gray = cv.cvtColor(base, cv.COLOR_RGB2GRAY)
    dark = gray < 110
    if not dark.any():
        return empty, base
    x0, y0, x1, y1 = (int(t) for t in region_box)
    pad = int(max(6, round(0.30 * em)))
    count, labels, stats, _ = cv.connectedComponentsWithStats(dark.astype(np.uint8), connectivity=8)
    mask = np.zeros_like(dark)
    for i, (x, y, w, h, area) in enumerate(stats[1:], 1):
        if area < 24 or w > 1.35 * em or h > 1.75 * em or area > 0.55 * w * h:
            continue
        if x <= 2 or y <= 2 or x + w >= dark.shape[1] - 2 or y + h >= dark.shape[0] - 2:
            continue  # touches the search border: frame / art, not a glyph
        cx, cy = x + w / 2, y + h / 2
        if not (x0 - pad <= cx <= x1 + pad and y0 - pad <= cy <= y1 + pad):
            continue
        comp = labels == i
        ring = (cv.dilate(comp.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0) & ~comp
        if not ring.any():
            continue
        bright_ring = float(np.mean(gray[ring] >= 200))
        holes = _fill_holes(comp) & ~comp
        chamber = int(holes.sum())
        if bright_ring < 0.65:
            continue
        if chamber < 0.25 * area and not (bright_ring >= 0.80 and area <= 0.35 * w * h):
            continue
        mask |= comp | holes
    if not mask.any():
        return empty, base
    # Include the old glyph's white halo so no ghost rim survives.
    halo = int(max(2, min(5, round(0.06 * em))))
    kernel = cv.getStructuringElement(cv.MORPH_ELLIPSE, (2 * halo + 1, 2 * halo + 1))
    mask = cv.dilate(mask.astype(np.uint8), kernel) > 0
    if permit is not None:
        mask &= np.asarray(permit, bool)
    if not mask.any():
        return empty, base
    inpainted = cv.inpaint(cv.cvtColor(base, cv.COLOR_RGB2BGR),
                           mask.astype(np.uint8), 4, cv.INPAINT_TELEA)
    return mask, cv.cvtColor(inpainted, cv.COLOR_BGR2RGB)


def _ring_stats(ink, gray):
    em = estimate_em(ink)
    outer = int(max(5, min(16, round(0.35 * em))))
    ring = (cv.dilate(ink.astype(np.uint8),
                      cv.getStructuringElement(cv.MORPH_ELLIPSE, (2 * outer + 1, 2 * outer + 1))) > 0)
    ring &= ~(cv.dilate(ink.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0)
    if int(ring.sum()) < 24:
        return None
    samples = gray[ring].astype(np.float32)
    return (float(np.median(samples)), float(np.mean(samples < 110)),
            float(np.percentile(samples, 75) - np.percentile(samples, 25)))


def background_needs_outline(ink, base):
    """Decide from the plate ring around the glyphs, per text cluster.

    Dark, busy or mid-tone screentone surroundings need a rim; light
    uniform paper does not.  The decision is per spatial cluster of
    lettering, never a whole-layer average: one unassigned sheet layer
    can hold white-bubble dialogue and outlined lettering over artwork
    at once, and the bubbles' white ring median must not cancel the
    rim the artwork lettering needs (its donor halo is transparent in
    the white matte, so the plate shows through the keyline).
    Returns ``(needs, median, dark_fraction)`` of the neediest cluster.
    """
    ink = np.asarray(ink, bool)
    if base is None or not ink.any():
        return False, 255.0, 0.0
    base = np.asarray(base)
    gray = cv.cvtColor(base, cv.COLOR_RGB2GRAY) if base.ndim == 3 else base
    if gray.shape != ink.shape:
        return False, 255.0, 0.0
    # Cluster glyphs that belong to one text block: dilate by roughly a
    # glyph gap so columns of one caption stay together while separate
    # bubbles/captions decide independently.
    joined = cv.dilate(ink.astype(np.uint8),
                       cv.getStructuringElement(cv.MORPH_ELLIPSE, (31, 31))) > 0
    count, labels = cv.connectedComponents(joined.astype(np.uint8), connectivity=8)
    total = int(ink.sum())
    worst = None
    for i in range(1, count):
        cluster = ink & (labels == i)
        n = int(cluster.sum())
        if n < max(60, 0.01 * total):
            continue
        stats = _ring_stats(cluster, gray)
        if stats is None:
            continue
        median, dark_fraction, spread = stats
        # Mid-tone screentone (median ~170) already swallows a donor
        # white halo and leaves black ink low-contrast; light paper
        # (>= ~210) does not need a rim.
        needs = (median <= 185 or dark_fraction >= 0.25
                 or (spread >= 80 and dark_fraction >= 0.15))
        if worst is None or median < worst[1]:
            worst = (bool(needs), median, dark_fraction)
        if needs:
            return True, median, dark_fraction
    if worst is None:
        stats = _ring_stats(ink, gray)
        if stats is None:
            return False, 255.0, 0.0
        median, dark_fraction, spread = stats
        needs = (median <= 185 or dark_fraction >= 0.25
                 or (spread >= 80 and dark_fraction >= 0.15))
        return bool(needs), median, dark_fraction
    return worst


def outline_plate_gate(base):
    """Per-pixel strength for an automatic white rim over this plate.

    Full strength on dark/mid-tone art, fading to zero on light paper,
    so a rim decided for one text cluster never paints a white slab
    over a neighbouring white bubble or light frill.  Explicit user
    widths are not gated by the caller.
    """
    base = np.asarray(base)
    gray = cv.cvtColor(base, cv.COLOR_RGB2GRAY) if base.ndim == 3 else base
    return np.clip((238.0 - gray.astype(np.float32)) / 53.0, 0.0, 1.0)


def auto_outline_width(ink, base, kind=None):
    """Automatic uniform rim width, or 0 on light uniform paper."""
    if not auto_outline_enabled():
        return 0
    needs, _, _ = background_needs_outline(ink, base)
    if not needs:
        return 0
    return outline_preset_width(estimate_em(ink), auto_outline_preset(kind, ink))


def ellipse_outline_alpha(glyphs, permit, radius):
    """Literal user-route rim: MORPH_ELLIPSE dilation minus the glyph.

    Kept for equivalence checks against the SDF band used in production.
    """
    glyphs = np.asarray(glyphs, bool)
    if not radius or not glyphs.any():
        return np.zeros(glyphs.shape, np.float32)
    kernel = cv.getStructuringElement(cv.MORPH_ELLIPSE, (2 * int(radius) + 1, 2 * int(radius) + 1))
    dilated = cv.dilate(glyphs.astype(np.uint8), kernel) > 0
    return np.where(dilated & ~glyphs & np.asarray(permit, bool), 1.0, 0.0).astype(np.float32)
