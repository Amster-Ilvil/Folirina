"""Tone-matched donor overlay for MR replacement.

Pasting scanned donor pixels into a clean page leaves grey patches and specks
of misaligned artwork. Manga-remake forks match each block's paper white to
the base page and keep the base wherever both pages agree; Koharu and
MangaTranslator carry a smooth tone offset measured on flat, agreeing pixels;
manga-translator-ui's replace-translation levels the translated ink before
laying it over the cleared page. This module applies those ideas to the
overlay MR writes.
"""
import cv2
import numpy as np

from .mr_compat_glyph import _connected, _grow, chroma, page_scale


def _gray(image):
    return cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)


def _spread(values, weight, sigma, fallback):
    """Smooth ``values`` measured at ``weight`` across the whole window."""
    w = weight.astype(np.float32)
    density = cv2.GaussianBlur(w, (0, 0), sigma)
    if values.ndim == 3:
        local = cv2.GaussianBlur(values * w[..., None], (0, 0), sigma) / np.maximum(density, 1e-4)[..., None]
        trust = np.clip(density / 0.08, 0, 1)[..., None]
    else:
        local = cv2.GaussianBlur(values * w, (0, 0), sigma) / np.maximum(density, 1e-4)
        trust = np.clip(density / 0.08, 0, 1)
    return trust * local + (1 - trust) * fallback


def _components(mask, gap):
    """Group nearby overlay pieces so one bubble's lettering is handled together."""
    joined = _grow(mask, gap)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(joined.astype(np.uint8), connectivity=8)
    for index in range(1, count):
        x, y, w, h = (int(v) for v in stats[index, :4])
        yield (x, y, w, h), (labels, index)


def missed_bubble_lettering(base, donor, cover, plain, lettering):
    """Changed strokes inside plain bubbles that the detector left out.

    A stroke counts when it is solid ink on one page, clean paper on the other,
    stands clear of the bubble wall and has the size of a glyph.
    """
    out = np.zeros(cover.shape, bool)
    if not plain.any() or not cover.any():
        return out
    scale = page_scale(cover.shape)
    bg, dg = _gray(base), _gray(donor)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(plain.astype(np.uint8), connectivity=8)
    wall = max(5, int(round(8 * scale)))
    k = np.ones((max(3, int(round(3 * scale)) | 1),) * 2, np.uint8)
    for i in range(1, count):
        x, y, bw, bh = (int(v) for v in stats[i, :4])
        sl = (slice(y, y + bh), slice(x, x + bw))
        room = labels[sl] == i
        if not (cover[sl] & room).any():
            continue
        inner = cv2.distanceTransform(np.pad(room, 1).astype(np.uint8), cv2.DIST_L2, 3)[1:-1, 1:-1] > wall
        b, d = bg[sl], dg[sl]
        b_paper, d_paper = _paper_level(b, room), _paper_level(d, room)
        if b_paper is None or d_paper is None:
            continue
        for ink_img, other, ink_paper, other_paper in ((b, d, b_paper, d_paper), (d, b, d_paper, b_paper)):
            ink = (ink_img < ink_paper - 70) & room
            if not ink.any():
                continue
            clear = cv2.erode(other, k) > other_paper - 35
            n, lab, st, _ = cv2.connectedComponentsWithStats(ink.astype(np.uint8), connectivity=8)
            area = st[:, cv2.CC_STAT_AREA]
            span = np.maximum(st[:, cv2.CC_STAT_WIDTH], st[:, cv2.CC_STAT_HEIGHT])
            inside = np.bincount(lab[ink & inner], minlength=n)
            moved = np.bincount(lab[ink & clear], minlength=n)
            held = np.bincount(lab[ink & cover[sl]], minlength=n)
            keep = (inside == area) & (moved >= 0.5 * area) & (held >= 0.5 * area) & \
                   (area >= max(4, int(round(5 * scale * scale)))) & (span <= 60 * scale)
            keep[0] = False
            out[sl] |= keep[lab]
    if out.any():
        # Follow only strokes that sit in the same block as known lettering.
        gap = max(6, int(round(14 * scale)))
        joined = _grow(out | lettering, gap)
        out &= _connected(joined, lettering)
    return out


def drop_stray_fragments(base, donor, cover, lettering, prior=None):
    """Remove overlay pieces that hold no lettering or only misaligned artwork."""
    cover = np.asarray(cover, bool)
    if not cover.any():
        return cover, 0
    scale = page_scale(cover.shape)
    bg, dg = _gray(base), _gray(donor)
    support = _grow(lettering, max(3, int(round(4 * scale))))
    if prior is not None:
        support |= _grow(prior >= 96, max(3, int(round(4 * scale))))
    count, labels, stats, _ = cv2.connectedComponentsWithStats(cover.astype(np.uint8), connectivity=8)
    area = stats[:, cv2.CC_STAT_AREA]
    held = np.bincount(labels[cover & support], minlength=count)
    # Changed strokes: ink on one page where the other is paper nearby.
    k = np.ones((max(3, int(round(3 * scale)) | 1),) * 2, np.uint8)
    b_lo, d_lo = cv2.erode(bg, k), cv2.erode(dg, k)
    b_hi, d_hi = cv2.dilate(bg, k), cv2.dilate(dg, k)
    changed = ((bg < 150) & (d_lo > 185)) | ((dg < 150) & (b_lo > 185)) | \
              ((bg > 200) & (d_hi < 90)) | ((dg > 200) & (b_hi < 90))
    moved = np.bincount(labels[cover & changed], minlength=count)
    # Colour disagreement: a grey donor patch on coloured art.
    clash = np.abs(chroma(base) - chroma(donor)) > 24
    clashed = np.bincount(labels[cover & clash], minlength=count)
    tiny = max(12, int(round(20 * scale * scale)))
    drop = np.zeros(count, bool)
    for i in range(1, count):
        a = area[i]
        share = held[i] / a
        if share < 0.2:
            drop[i] = True
        elif a <= 4 * tiny and moved[i] == 0:
            drop[i] = True
        elif clashed[i] > 0.5 * a and share < 0.6:
            drop[i] = True
        elif a <= tiny and held[i] < 0.5 * a:
            drop[i] = True
    # A sliver of a coloured sound effect that is otherwise kept is drift.
    lc, ll, ls, _ = cv2.connectedComponentsWithStats(lettering.astype(np.uint8), connectivity=8)
    covered = np.bincount(ll[cover & lettering], minlength=lc)
    for i in range(1, count):
        if drop[i]:
            continue
        x, y, bw, bh = (int(v) for v in stats[i, :4])
        piece = labels[y:y + bh, x:x + bw] == i
        owners = np.bincount(ll[y:y + bh, x:x + bw][piece], minlength=lc)
        owners[0] = 0
        owner = int(np.argmax(owners))
        if owner == 0:
            continue
        ox, oy, ow, oh, oa = (int(v) for v in ls[owner])
        if covered[owner] < 0.25 * oa:
            region = ll[oy:oy + oh, ox:ox + ow] == owner
            if float(np.mean(clash[oy:oy + oh, ox:ox + ow][region])) > 0.15:
                drop[i] = True
    drop[0] = False
    out = cover & ~drop[labels]
    return out, int(np.count_nonzero(cover & ~out))


def _paper_level(gray, region):
    vals = gray[region]
    if vals.size < 32:
        return None
    hi = float(np.percentile(vals, 85))
    paper = vals[vals >= hi - 18]
    return float(np.median(paper)) if paper.size >= 16 else hi


def _paper_only_match(base_img, donor_img, b, d, region, room, b_paper, d_paper,
                      b_flat, d_flat, context_count, scale):
    """Normalise near-paper donor pixels to the base paper tone, or ``None``.

    Fallback for blocks the full field match skips because flat paper is a
    minority of the context (an explosion bubble over artwork, outlined
    lettering on a textured page): the scalar paper levels are still
    trustworthy when enough flat pixels exist in absolute terms, so only the
    paper is retouched.  Donor pixels within ~100 levels of the donor paper
    are pulled smoothly onto the base paper colour -- a grey anti-alias halo
    or scan-grey bubble interior lands on the target white, while ink and
    dark anti-aliasing below the ramp are untouched.  The ramp is anchored
    to the donor paper and the target is the base paper, so a donor that is
    brighter than the base is pulled down just as a greyer donor is lifted.
    Pixels qualify only inside a bubble room or where the base itself is
    paper, and only when both pages are locally neutral, so artwork and
    coloured lettering/bubbles keep their own pixels.
    """
    if np.count_nonzero(b_flat) < max(128, 0.03 * context_count) or \
            np.count_nonzero(d_flat) < max(128, 0.03 * context_count):
        return None
    paper_rgb = np.median(base_img[b_flat], axis=0)
    donor_paper_rgb = np.median(donor_img[d_flat], axis=0)
    if paper_rgb.max() - paper_rgb.min() > 24 or \
            donor_paper_rgb.max() - donor_paper_rgb.min() > 24:
        return None
    gate = region & (room | (b >= b_paper - 20))
    gate &= (chroma(donor_img.astype(np.uint8)) < 24) & (chroma(base_img.astype(np.uint8)) < 24)
    if np.count_nonzero(gate) < 32:
        return None
    u = np.clip((d - (d_paper - 100.0)) / 55.0, 0.0, 1.0)
    weight = u * u * (3.0 - 2.0 * u)
    # Feather the room boundary so an outline crossing onto artwork does not
    # stop whitening mid-band.
    soft = cv2.GaussianBlur(gate.astype(np.float32), (0, 0), max(0.8, 1.2 * scale))
    weight = weight * np.clip(soft * 1.4, 0.0, 1.0)
    weight = np.where(gate, weight, 0.0)[..., None]
    if float(weight.max()) <= 0.0:
        return None
    return donor_img + (paper_rgb - donor_img) * weight


def blend_overlay(base, donor, overlay, plain, lettering, rooms=None):
    """Return the overlay pixels to write over ``base`` inside ``overlay``.

    ``rooms`` optionally carries the non-plain bubble rooms (explosion and
    other balloons) so paper normalisation can tell bubble interior from
    artwork even when the balloon is not a plain paper room.
    """
    out = donor.copy()
    if not overlay.any():
        return out, 0
    scale = page_scale(overlay.shape)
    h, w = overlay.shape
    bg, dg = _gray(base), _gray(donor)
    matched = 0
    pad = int(round(24 * scale))
    for (x, y, bw, bh), group in _components(overlay, max(4, int(round(8 * scale)))):
        y0, y1, x0, x1 = max(0, y - pad), min(h, y + bh + pad), max(0, x - pad), min(w, x + bw + pad)
        sl = (slice(y0, y1), slice(x0, x1))
        region = overlay[sl] & (group[0][sl] == group[1])
        if np.count_nonzero(region) < 16:
            continue
        b, d = bg[sl].astype(np.float32), dg[sl].astype(np.float32)
        b_img, d_img = base[sl].astype(np.float32), donor[sl].astype(np.float32)
        room = plain[sl]
        in_room = np.count_nonzero(region & room) >= 0.6 * np.count_nonzero(region)
        context = _grow(region, int(round(14 * scale)))
        if in_room:
            context &= room | region
        b_paper, d_paper = _paper_level(b, context), _paper_level(d, context)
        if b_paper is None or d_paper is None or b_paper < 185 or d_paper < 170:
            continue
        b_flat = context & (b >= b_paper - 16)
        d_flat = context & (d >= d_paper - 16)
        if np.count_nonzero(b_flat) < 0.25 * np.count_nonzero(context) or \
                np.count_nonzero(d_flat) < 0.25 * np.count_nonzero(context):
            # Flat paper is a minority here, so a tone field would be mostly
            # extrapolation; still normalise the paper itself, otherwise the
            # donor's grey halo/interior is pasted verbatim onto the base
            # bubble (the explosion-bubble case).
            room = room if rooms is None else room | rooms[sl]
            result = _paper_only_match(b_img, d_img, b, d, region, room, b_paper,
                                       d_paper, b_flat, d_flat,
                                       int(np.count_nonzero(context)), scale)
            if result is not None:
                out[sl][region] = np.clip(np.rint(result[region]), 0, 255).astype(np.uint8)
                matched += 1
            continue
        sigma = max(6.0, 16 * scale)
        b_field = _spread(b, b_flat, sigma, b_paper)
        d_field = _spread(d, d_flat, sigma, d_paper)
        # Ink tone of each page's lettering in this block.
        b_ink_px = b[region & (b < b_paper - 80)]
        d_ink_px = d[region & (d < d_paper - 80)]
        d_ink = float(np.percentile(d_ink_px, 15)) if d_ink_px.size >= 16 else 0.0
        b_ink = float(np.percentile(b_ink_px, 15)) if b_ink_px.size >= 16 else d_ink
        # Levels: donor paper lands on base paper, donor ink on base ink.
        span = np.maximum(d_field - d_ink, 60.0)
        t = np.clip((d - d_ink) / span, 0.0, 1.0)
        # Scan grain just under the paper tone is paper.
        t = np.clip(t / 0.9, 0.0, 1.0)
        target_ink = min(b_ink, d_ink) if b_ink_px.size < 16 else b_ink
        level = target_ink + t * (b_field - target_ink)
        paper_rgb = _spread(b_img, b_flat, sigma, np.median(b_img[b_flat], axis=0))
        tint = paper_rgb - b_field[..., None]
        if float(np.percentile(chroma(donor[sl])[region], 95)) > 24:
            # Coloured donor lettering keeps its own colours; only shift the tone.
            result = d_img + (level - d)[..., None]
        else:
            result = level[..., None] + tint * t[..., None]
        result = np.clip(result, 0, 255)
        # Where both pages show the same paper or artwork, keep the base.
        agree = np.abs(level - b) < 14
        keep_base = agree & (b >= b_field - 16) & (level >= b_field - 16)
        result[keep_base] = b_img[keep_base]
        # Soften the seam on the inner edge of the overlay.
        edge = cv2.distanceTransform(region.astype(np.uint8), cv2.DIST_L2, 3)
        feather = np.clip(edge / max(1.5, 2 * scale), 0, 1)[..., None]
        seam_ok = (np.abs(b - level) < 40)[..., None]
        result = np.where(seam_ok, b_img + (result - b_img) * feather, result)
        if not in_room:
            # Outside bubbles only the paper is retouched; artwork stays as pasted.
            weight = np.clip((d - (d_paper - 90)) / 60.0, 0, 1)
            near_text = _grow(lettering[sl], int(round(6 * scale)))
            weight = np.where(near_text | (d >= d_paper - 30), weight, 0.0)[..., None]
            result = d_img + (result - d_img) * weight
        out[sl][region] = np.clip(np.rint(result[region]), 0, 255).astype(np.uint8)
        matched += 1
    out, patched = _artwork_tone_patches(base, donor, overlay, out)
    if patched:
        matched += 1
    return out, matched


def _tone_curve(base_gray, donor_gray, ring):
    """Robust donor->base tone curve measured where both pages show the same art.

    The ring around an overlay block is unmodified artwork on both pages, so
    binned medians of (donor, base) pairs trace how the donor scan's tones map
    onto the base page (a washed-out scan lifts mid-tones far more than paper
    or ink, which a paper/ink level stretch cannot express).
    """
    b = base_gray[ring].astype(np.float32)
    d = donor_gray[ring].astype(np.float32)
    keep = (d > 40) & (d < 240) & (b > 20) & (b < 245)
    b, d = b[keep], d[keep]
    if b.size < 2000:
        return None
    xs, ys = [0.0], [0.0]
    for lo in range(0, 256, 16):
        sel = (d >= lo) & (d < lo + 16)
        if np.count_nonzero(sel) >= 100:
            xs.append(float(np.median(d[sel])))
            ys.append(float(np.median(b[sel])))
    if len(xs) < 5:
        return None
    xs.append(255.0)
    ys.append(255.0)
    ys = list(np.maximum.accumulate(ys))
    lut = np.interp(np.arange(256), xs, ys)
    # Only a real mid-tone lift/drop is worth correcting.
    if max(abs(float(lut[v]) - v) for v in (96, 128, 160, 192)) < 25:
        return None
    return lut


def _artwork_tone_patches(base, donor, overlay, out):
    """Tone-match large donor-artwork patches spilled into the overlay.

    Open-plate recovery can carry a whole slab of donor background (screentone
    curtain, clothing) into the mask. Where the donor scan is washed out that
    slab lands as a pale patch on the base art, and paper-level matching both
    skips it (it is not paper) and would lighten it further. Large connected
    mid-tone areas whose tone disagrees with the base art underneath are
    remapped through the tone curve measured on the agreeing artwork around
    the block; glyph ink, paper and outline bands are never touched.
    """
    scale = page_scale(overlay.shape)
    bg, dg = _gray(base), _gray(donor)
    patch = overlay & (dg > 40) & (dg < 225) & (bg > 40) & (bg < 215) & \
        (np.abs(dg.astype(np.int16) - bg.astype(np.int16)) > 40)
    if not patch.any():
        return out, 0
    # Coloured art keeps its own colours; this is for grey artwork on grey.
    patch &= (chroma(base) < 24) & (chroma(donor) < 24)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(patch.astype(np.uint8), connectivity=8)
    big = np.zeros(count, bool)
    big[stats[:, cv2.CC_STAT_AREA] >= max(240, int(round(150 * scale * scale)))] = True
    big[0] = False
    patch = big[labels]
    if not patch.any():
        return out, 0
    fixed = 0
    for (x, y, bw, bh), group in _components(overlay, max(4, int(round(8 * scale)))):
        region = np.zeros(overlay.shape, bool)
        region[y:y + bh, x:x + bw] = overlay[y:y + bh, x:x + bw] & (group[0][y:y + bh, x:x + bw] == group[1])
        local = patch & region
        if np.count_nonzero(local) < max(240, int(round(150 * scale * scale))):
            continue
        ring = _grow(region, int(round(56 * scale))) & ~_grow(region, int(round(8 * scale)))
        ring &= (chroma(base) < 24) & (chroma(donor) < 24)
        lut = _tone_curve(bg, dg, ring)
        if lut is None:
            continue
        mapped = lut[donor].astype(np.float32)
        alpha = cv2.GaussianBlur(local.astype(np.float32), (0, 0), max(0.8, 1.2 * scale))
        alpha = np.clip(alpha * 1.4, 0, 1)[..., None]
        blended = out.astype(np.float32) * (1 - alpha) + mapped * alpha
        touch = alpha[..., 0] > 0
        out[touch] = np.clip(np.rint(blended[touch]), 0, 255).astype(np.uint8)
        fixed += int(np.count_nonzero(local))
    return out, fixed


def clip_to_lettering(base, donor, overlay, plain, lettering, prior=None):
    """Trim overlay that spills from a bubble's lettering onto its rim or artwork."""
    if not overlay.any():
        return overlay
    scale = page_scale(overlay.shape)
    bg, dg = _gray(base), _gray(donor)
    support = lettering.copy()
    if prior is not None:
        support |= prior >= 80
    reach = max(6, int(round(10 * scale)))
    near = _grow(support, reach)
    # Inside plain bubbles, keep only what lies around lettering.
    rooms = plain & overlay
    if rooms.any():
        far = rooms & ~near
        # Keep far ink that is joined to the lettering, such as a long dash.
        ink = (bg < 170) | (dg < 170)
        joined = _connected(ink & plain, near & ink)
        far &= ~_grow(joined, max(2, int(round(3 * scale))))
        overlay = overlay & ~far
    # Grey donor pixels on coloured art outside the lettering are artwork.
    clash = (np.abs(chroma(base) - chroma(donor)) > 24) & overlay & ~_grow(support, max(2, int(round(2 * scale))))
    if clash.any():
        overlay = overlay & ~_grow(clash, 1)
    return overlay
