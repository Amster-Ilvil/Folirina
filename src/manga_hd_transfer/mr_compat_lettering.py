"""Background-conflict lettering repair for MR full replacement.

manga-remake-ui paste donor pixels inside the change mask. That is correct
when both pages share the same paper. When the translated page paints a
white plate over dark artwork, pasting that plate leaves a white island and
the source outlines that sit outside the detector mask stay behind.

Folirina already handles this conflict in manual glyph transfer: keep the
Japanese background, erase the source lettering, and write only the
translated strokes. This module applies that rule automatically inside MR.
"""
import cv2
import numpy as np

from .mr_compat_glyph import (
    chroma, color_mismatch, erase_mask, extract_glyph, glyph_color, outline_color, page_scale,
    shared_rules, stamp_glyph,
)
from .mr_compat_blend import blend_overlay, clip_to_lettering, drop_stray_fragments, missed_bubble_lettering

TEXT, EFFECT = 0, 1


def grow(mask, radius):
    if radius <= 0:
        return np.asarray(mask, dtype=bool)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * radius + 1, 2 * radius + 1))
    return cv2.dilate(np.asarray(mask, dtype=np.uint8), kernel) > 0


def _touching(seed, candidate):
    seed = np.asarray(seed, dtype=bool)
    candidate = np.asarray(candidate, dtype=bool)
    if not seed.any() or not candidate.any():
        return np.zeros(seed.shape, bool)
    _, labels = cv2.connectedComponents(candidate.astype(np.uint8), connectivity=8)
    ids = np.unique(labels[seed])
    ids = ids[ids > 0]
    if not len(ids):
        return np.zeros(seed.shape, bool)
    return np.isin(labels, ids)


def visible_lettering(gray, seed, radius=8):
    """Recover the visible glyph and its contrasting outline around a detector mask."""
    seed = np.asarray(seed, dtype=bool)
    if not seed.any():
        return seed
    strong = (gray <= 55) | (gray >= 225)
    kept = _touching(seed, seed | (strong & grow(seed, radius)))
    rim = grow(kept, 2) & ~kept & strong
    return grow(kept | rim, 1)


def _crop_box(seed, pad):
    ys, xs = np.where(seed)
    y0 = max(0, int(ys.min()) - pad)
    y1 = min(seed.shape[0], int(ys.max()) + pad + 1)
    x0 = max(0, int(xs.min()) - pad)
    x1 = min(seed.shape[1], int(xs.max()) + pad + 1)
    return y0, y1, x0, x1


def _panel_ceiling(gray, seed):
    """Stop plate growth at the panel rule above an open lettering plate."""
    dark = gray <= 90
    ys, xs = np.where(seed)
    y_top = int(ys.min())
    x0, x1 = int(xs.min()), int(xs.max())
    span = dark[:, max(0, x0 - 8):min(dark.shape[1], x1 + 9)]
    gap = 0
    seen = False
    for y in range(y_top, max(0, y_top - 160), -1):
        row_dark = int(span[y].sum()) if span.shape[1] else 0
        if row_dark >= 12:
            seen = True
            gap = 0
            continue
        if seen:
            gap += 1
            if gap >= 8:
                return y + gap
    return max(0, y_top - 80)


def _attached_plate_art(gray, room):
    """Keep a compact hat or blob sitting on the plate. Hair and panel fill stay out."""
    dark = gray <= 95
    thickness = cv2.distanceTransform(dark.astype(np.uint8), cv2.DIST_L2, 3)
    core = dark & (thickness >= 6.0) & grow(room, 28) & ~room
    core = _touching(grow(room, 8), core | room) & core
    if int(core.sum()) < 40:
        return np.zeros(room.shape, bool)
    band = grow(core, 6) & dark & grow(room, 36)
    art = _touching(core, band | core)
    if int(art.sum()) < 80 or int(art.sum()) > int(room.sum()) * 0.55:
        return np.zeros(room.shape, bool)
    if float((art & ~grow(room, 40)).sum()) / max(1, int(art.sum())) > 0.06:
        return np.zeros(room.shape, bool)
    return art | (grow(art, 2) & (gray <= 165))


def _enclosed_paper(local, local_seed, limit):
    """Walk the bright plate interior and stop on the sealed outline.

    A plain brightness flood stops at narrow spike necks, and a lower
    threshold leaks into clothing. Closing the dark outline, then growing
    only paper that is brighter than the surrounding art, keeps the spike
    tips and the hat inside the plate.
    """
    dark = local <= 95
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    barrier = cv2.morphologyEx(dark.astype(np.uint8), cv2.MORPH_CLOSE, kernel, iterations=2) > 0
    edges = cv2.Canny(cv2.GaussianBlur(local, (3, 3), 0), 40, 120) > 0
    edges = cv2.dilate(edges.astype(np.uint8), kernel, iterations=1) > 0
    barrier |= edges & grow(dark, 3)
    barrier |= ~limit
    walk = (~barrier) & (local >= 180)
    body = local_seed | (grow(local_seed, 8) & walk)
    for _ in range(800):
        added = grow(body, 1) & ~body & walk
        if not added.any():
            break
        body |= added
    # Spike necks can pinch the paper into a pocket that still belongs to the plate.
    rooms = walk & ~body
    count, labels, stats, _ = cv2.connectedComponentsWithStats(rooms.astype(np.uint8), 8)
    touch = grow(body, 6)
    seed_x0 = int(np.where(local_seed)[1].min())
    seed_x1 = int(np.where(local_seed)[1].max())
    for index in range(1, count):
        area = int(stats[index, 4])
        if area < 4 or area > 9000:
            continue
        component = labels == index
        if not np.any(component & touch):
            continue
        if int(stats[index, 0]) < seed_x0 - 40 or int(stats[index, 0] + stats[index, 2]) > seed_x1 + 40:
            continue
        ring = grow(component, 2) & ~component
        if not ring.any():
            continue
        if float(np.mean(barrier[ring] | (local[ring] <= 140))) < 0.40:
            continue
        body |= component
    inv = (~body).astype(np.uint8)
    count, labels = cv2.connectedComponents(inv, 4)
    border = set(np.unique(np.concatenate([labels[0], labels[-1], labels[:, 0], labels[:, -1]])).tolist())
    for index in range(1, count):
        if index not in border:
            body |= labels == index
    return body


def recover_open_plate(gray, seed):
    """Recover the outlined plate that manga-remake-ui would treat as a bubble room.

    Upstream compose() replaces an entire plain-paper room. Koharu on the
    translated page often returns no bubble for open SFX, and a text box can
    cover only the inner strokes. Growth walks the bright backing and stops at
    the local outline, including spike tips. A bright field that escapes into
    clothing, hair, or a panel gutter is rejected.
    """
    seed = np.asarray(seed, dtype=bool)
    if not seed.any():
        return None
    gray = np.asarray(gray)
    ys, xs = np.where(seed)
    span = max(int(ys.max() - ys.min()), int(xs.max() - xs.min()), 8)
    pad = int(np.clip(round(max(span * 1.15, 128)), 128, 320))
    y0, y1, x0, x1 = _crop_box(seed, pad)
    local = gray[y0:y1, x0:x1]
    local_seed = seed[y0:y1, x0:x1]
    ceiling = _panel_ceiling(gray, seed) - y0
    limit = np.ones(local.shape, bool)
    # Keep the ceiling above the seed. A cut through the plate would drop the hat.
    seed_top = int(np.where(local_seed)[0].min())
    if 0 < ceiling < seed_top:
        limit[:ceiling] = False
    body = _enclosed_paper(local, local_seed, limit)
    dark = local <= 150
    outline = grow(body, 4) & ~body & dark & limit
    outline = _touching(grow(body, 2), outline | grow(body, 2)) & outline
    body |= outline
    if int(body.sum()) < max(220, int(local_seed.sum() * 1.15)):
        return None
    if int(body.sum()) > max(int(local_seed.sum()) * 8, int(local_seed.sum()) + 36000):
        return None
    sy, sx = np.where(local_seed)
    by, bx = np.where(body)
    # An outlined plate stays near the lettering. Clothing and hair run farther out.
    if int(bx.min()) < int(sx.min()) - 56 or int(bx.max()) > int(sx.max()) + 56:
        return None
    if int(by.min()) < int(sy.min()) - 96:
        return None
    ring = grow(body, 9) & ~grow(body, 3)
    plate_med = float(np.median(local[body]))
    ring_med = float(np.median(local[ring])) if ring.any() else 255.0
    dark_ring = float(np.mean(local[ring] <= 145)) if ring.any() else 0.0
    bright_frac = float(np.mean(local[body] >= 175))
    accepted = (
        bright_frac >= 0.40
        and plate_med >= 168
        and ring_med <= plate_med - 20
        and dark_ring >= 0.28
    )
    if not accepted:
        return None
    # Light screentone can pass the walk's brightness floor. A plate's backing
    # is paper, so grey tone the walk leaked into is cut back off.
    field = body & ~grow(local_seed, 4) & (local >= 175)
    page_paper = float(np.percentile(gray[::8, ::8], 97))
    tone_floor = min(225.0, page_paper - 28.0)
    if np.count_nonzero(field) >= 200 and float(np.mean(local[field] < tone_floor)) > 0.2:
        smooth = cv2.medianBlur(np.ascontiguousarray(local), 7)
        grey = body & (smooth < tone_floor) & (smooth >= 150)
        grey = cv2.morphologyEx(grey.astype(np.uint8), cv2.MORPH_OPEN, np.ones((5, 5), np.uint8)) > 0
        paper_body = _touching(local_seed, (body & ~grey) | local_seed)
        # Close pinholes left inside the paper and carry its outline along.
        paper_body = _fill(cv2.morphologyEx(paper_body.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8)) > 0)
        body = body & (paper_body | (grow(paper_body, 4) & dark))
    body |= _attached_plate_art(local, body)
    recovered = np.zeros(seed.shape, bool)
    recovered[y0:y1, x0:x1] = body
    return recovered


def _plate_seeds(groups):
    lettering = []
    for kind in (TEXT, EFFECT):
        for mask in groups[kind]:
            item = np.asarray(mask, dtype=bool)
            if item.any():
                lettering.append(item)
    bubbles = []
    if len(groups) > 2:
        for mask in groups[2]:
            item = np.asarray(mask, dtype=bool)
            if item.any():
                bubbles.append(item)
    seeds = list(lettering)
    if lettering:
        union = _union(lettering, lettering[0].shape)
        for bubble in bubbles:
            if np.any(bubble & grow(union, 12)):
                seeds.append(bubble)
    return seeds


def _painted_over_dark_art(base_gray, donor_gray, body):
    """True when a recovered bright field sits on darker source artwork."""
    body = np.asarray(body, dtype=bool)
    if int(body.sum()) < 32:
        return False
    base_med = float(np.median(base_gray[body]))
    donor_med = float(np.median(donor_gray[body]))
    return donor_med >= 190.0 and base_med <= donor_med - 40.0 and base_med <= 150.0


def _tone_matched(base_gray, donor_gray):
    """Map donor tones onto the base page so scan contrast is not read as change."""
    q = np.linspace(0, 100, 101)
    src = np.percentile(donor_gray[::4, ::4], q)
    dst = np.percentile(base_gray[::4, ::4], q)
    src, idx = np.unique(src, return_index=True)
    lut = np.interp(np.arange(256), src, dst[idx]).astype(np.uint8)
    return lut[donor_gray]


def changed_pixels(base_gray, donor_gray):
    """Pixels that differ after allowing for tone shift and small misalignment."""
    donor = _tone_matched(base_gray, donor_gray)
    kernel = np.ones((5, 5), np.uint8)

    def outside(ref, other):
        lo = cv2.erode(ref, kernel).astype(np.int16)
        hi = cv2.dilate(ref, kernel).astype(np.int16)
        other = other.astype(np.int16)
        return np.maximum(lo - other, other - hi)

    return np.maximum(outside(base_gray, donor), outside(donor, base_gray)) > 60


def _bubble_rooms(raw, translated, base_gray, donor_gray):
    """Return (plain, other) bubble unions using the compose room test."""
    from .mr_compat_compose import _extract_bubble_rooms, _is_plain_paper_room, _solidify_and_merge_bubbles_roi
    h, w = base_gray.shape
    plain, other = np.zeros((h, w), bool), np.zeros((h, w), bool)
    r = max(2, min(9, round(min(h, w) / 430)))
    bubbles = _solidify_and_merge_bubbles_roi(list(raw[2]), list(translated[2]), h, w)
    rooms, parents = _extract_bubble_rooms(bubbles, r, h, w)
    for core, (parent, bbox) in zip(rooms, parents):
        if bbox is None:
            continue
        y0, y1, x0, x1 = bbox
        sub = parent if parent.shape == (y1 - y0, x1 - x0) else parent[y0:y1, x0:x1]
        target = plain if _is_plain_paper_room(core, bbox, donor_gray, base_gray) else other
        target[y0:y1, x0:x1] |= sub
    return plain, other & ~plain


def _is_active(mask, cover):
    area = int(np.count_nonzero(mask))
    return area > 0 and np.count_nonzero(mask & cover) >= max(8, 0.1 * area)


def _inside(mask, region):
    area = int(np.count_nonzero(mask))
    return area > 0 and np.count_nonzero(mask & region) >= 0.4 * area


def _conflict_zone(base_gray, donor_gray, raw, translated):
    zone = np.zeros(base_gray.shape, bool)
    plain, _other = _bubble_rooms(raw, translated, base_gray, donor_gray)
    for cluster in _clusters(_lettering_masks(raw), _lettering_masks(translated), plain=plain):
        if not cluster["base"] or not cluster["donor"]:
            continue
        a = _union(cluster["base"], base_gray.shape)
        b = _union(cluster["donor"], base_gray.shape)
        if backgrounds_conflict(base_gray, donor_gray, a, b):
            seed = a | b
            zone |= grow(seed, 18) | grow(painted_conflict_region(base_gray, donor_gray, seed), 12)
    return zone


def _fill(mask):
    contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    out = np.zeros(mask.shape, np.uint8)
    cv2.drawContours(out, contours, -1, 1, thickness=cv2.FILLED)
    return out > 0


def complete_matching_lettering(base, donor, raw, translated, cover, coverage=None):
    """Finish replaced lettering that runs past the detector mask.

    Only lettering that compose already replaces is extended, and only along
    pixels that really changed. Plain white bubbles and unchanged sound
    effects keep the compose mask. Painted plates over dark art are left to
    the conflict repair.
    """
    base_gray = cv2.cvtColor(base, cv2.COLOR_RGB2GRAY)
    donor_gray = cv2.cvtColor(donor, cv2.COLOR_RGB2GRAY)
    cover = np.asarray(cover, dtype=bool)
    h, w = cover.shape
    added = np.zeros((h, w), bool)
    recoveries = 0
    if cover.any():
        scale = max(0.5, min(h, w) / 1400.0)
        reach = max(24, int(round(64 * scale)))
        changed = changed_pixels(base_gray, donor_gray)
        # Lettering and its outline are near black or white on at least one page.
        changed &= (base_gray < 90) | (base_gray > 215) | (donor_gray < 90) | (donor_gray > 215)
        plain, other = _bubble_rooms(raw, translated, base_gray, donor_gray)
        blocked = _conflict_zone(base_gray, donor_gray, raw, translated)
        if coverage is not None:
            blocked |= ~np.asarray(coverage, dtype=bool)
        # The merged bubble can already include strokes that leave the source bubble.
        source_bubbles = _union([np.asarray(m, dtype=bool) for m in raw[2]], (h, w))
        core = plain & grow(source_bubbles, 2)
        n_rooms, room_labels = cv2.connectedComponents(plain.astype(np.uint8))
        has_source = np.zeros(n_rooms, bool)
        has_source[np.unique(room_labels[core])] = True
        has_source[0] = True
        core |= ~has_source[room_labels]
        outside_plain = blocked | core
        blocked = blocked | grow(plain, 6)
        seeds = []
        protrusions = []
        for cluster in _clusters(_lettering_masks(raw), _lettering_masks(translated), plain=plain):
            union = _union(cluster["base"] + cluster["donor"], (h, w))
            if not _is_active(union, cover):
                continue
            if _inside(union, plain):
                # Only lettering that the detector already sees leaving the bubble.
                out_part = union & ~grow(core, 4)
                if np.count_nonzero(out_part) >= 0.03 * np.count_nonzero(union) and not _inside(out_part, outside_plain):
                    protrusions.append(out_part)
            elif not _inside(union, blocked):
                seeds.append(union)
        count, labels = cv2.connectedComponents(other.astype(np.uint8))
        for index in range(1, count):
            room = labels == index
            if _is_active(room, cover) and not _inside(room, blocked):
                seeds.append(room)
        jobs = [(seed, blocked, reach) for seed in seeds]
        jobs += [(seed, outside_plain, max(10, reach // 3)) for seed in protrusions]
        for seed, stop, limit in jobs:
            y0, y1, x0, x1 = _crop_box(seed, limit + 8)
            sl = (slice(y0, y1), slice(x0, x1))
            local_seed, local_cover, free = seed[sl], cover[sl], ~stop[sl]
            window = grow(local_seed, limit) & free
            cand = changed[sl] & window
            cand = cv2.morphologyEx(cand.astype(np.uint8), cv2.MORPH_OPEN, np.ones((2, 2), np.uint8)) > 0
            gap = max(3, int(round(5 * scale)))
            if stop is blocked:
                # Close pinholes and notches along the edge of open lettering.
                k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * gap + 1, 2 * gap + 1))
                near = local_cover & grow(local_seed, reach // 2)
                closed = cv2.morphologyEx(near.astype(np.uint8), cv2.MORPH_CLOSE, k) > 0
                added[sl] |= closed & ~local_cover & free
            if not cand.any():
                continue
            joined = grow(cand, gap)
            anchor = local_seed if stop is outside_plain else local_seed & local_cover
            start = grow(anchor, gap) & joined
            body = _touching(start, joined) & cand
            if not body.any():
                continue
            kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * gap + 1, 2 * gap + 1))
            solid = cv2.morphologyEx(body.astype(np.uint8), cv2.MORPH_CLOSE, kernel) > 0
            # Fill stroke interiors that happen to match on both pages.
            holes = _fill(solid | (local_cover & window)) & ~solid & ~local_cover
            n_holes, hole_labels, hole_stats, _ = cv2.connectedComponentsWithStats(holes.astype(np.uint8), connectivity=4)
            small = hole_stats[:, cv2.CC_STAT_AREA] <= int(4000 * scale * scale)
            small[0] = False
            solid |= small[hole_labels]
            if stop is outside_plain:
                # Carry the full contrasting outline of strokes leaving a bubble.
                outline = visible_lettering(donor_gray[sl], local_seed, radius=max(6, int(round(10 * scale))))
                outline |= visible_lettering(base_gray[sl], local_seed, radius=max(6, int(round(10 * scale))))
                solid |= outline & (grow(solid | local_seed, gap))
            solid = grow(solid, max(2, int(round(3 * scale)))) & window
            extra = solid & ~local_cover
            if extra.any():
                added[sl] |= extra
                recoveries += 1
    return cover | added, {
        "matching_lettering_recoveries": recoveries,
        "matching_lettering_pixels": int(added.sum()),
    }


def expand_open_lettering(base, donor, raw, translated, cover, coverage=None):
    """Add recovered open-text plates to the replacement mask."""
    base_gray = cv2.cvtColor(base, cv2.COLOR_RGB2GRAY)
    donor_gray = cv2.cvtColor(donor, cv2.COLOR_RGB2GRAY)
    cover = np.asarray(cover, dtype=bool)
    added = np.zeros(base.shape[:2], bool)
    recoveries = 0
    if not cover.any():
        return cover.copy(), {"open_plate_recoveries": 0, "open_plate_pixels": 0}
    plain, other = _bubble_rooms(raw, translated, base_gray, donor_gray)
    conflict = _conflict_zone(base_gray, donor_gray, raw, translated)
    changed = changed_pixels(base_gray, donor_gray)
    # A bubble whose interior is not plain paper still has to be replaced whole.
    count, labels = cv2.connectedComponents(other.astype(np.uint8))
    for index in range(1, count):
        room = labels == index
        if not _is_active(room, cover) or _inside(room, conflict):
            continue
        area = int(np.count_nonzero(room))
        if np.count_nonzero(changed & room) < 0.05 * area:
            continue
        added |= room
        recoveries += 1
    for gray, groups in ((base_gray, raw), (donor_gray, translated)):
        for seed in _plate_seeds(groups):
            if not _is_active(seed, cover) or _inside(seed, plain) or _inside(seed, conflict):
                continue
            body = recover_open_plate(gray, seed)
            if body is None:
                continue
            # A white plate painted over dark Japanese art is a polarity conflict,
            # not a plain-paper room to paste. An open SFX plate can extend past
            # the source balloon onto darker clothing; that is still a plate when
            # the source keeps bright paper inside the same outline.
            if _painted_over_dark_art(base_gray, donor_gray, body) and float(np.mean(base_gray[body] >= 175)) < 0.28:
                continue
            if np.count_nonzero(changed & body) < 0.03 * np.count_nonzero(body):
                continue
            added |= body
            recoveries += 1
    # Source spike outlines can sit just outside the translated plate. Absorb
    # that dark ink only where the translated page is still bright paper.
    if added.any():
        added |= grow(added, 12) & ~added & (base_gray <= 90) & (donor_gray >= 168)
        added &= ~(grow(plain, 6) | conflict)
    if coverage is not None:
        added &= np.asarray(coverage, dtype=bool)
    return cover | added, {
        "open_plate_recoveries": recoveries,
        "open_plate_pixels": int(added.sum()),
    }


def _ring_stats(gray, mask):
    # Sample past the glyph outline. A white stroke outline is lettering, not paper.
    ring = grow(mask, 28) & ~grow(mask, 12)
    vals = gray[ring]
    if vals.size < 16:
        ring = grow(mask, 14) & ~grow(mask, 3)
        vals = gray[ring]
    if vals.size < 16:
        vals = gray[mask]
    if vals.size == 0:
        return 0.0, 0.0
    median = float(np.median(vals))
    plain = float(np.mean(np.abs(vals.astype(np.float32) - median) <= 16.0))
    return median, plain


def _paper(median, plain):
    # A painted plate can still have a mixed ring where the plate meets artwork.
    # The ring median is the background; flatness only rejects a bright but broken ring.
    return median >= 200.0 and plain >= 0.22


def backgrounds_conflict(base_gray, donor_gray, base_mask, donor_mask):
    """True only when pasting the donor would lay a white plate over darker art.

    manga-remake-ui pastes donor pixels whenever the backgrounds agree enough to
    replace the lettering. A white source plate whose translation sits on the
    artwork is that normal paste. The conflict path is reserved for the opposite
    case: the translated page painted paper over dark source art. The painted
    field is often hatched or compressed, so a bright donor ring is enough even
    when that ring is not flat paper.
    """
    base_median, _ = _ring_stats(base_gray, base_mask)
    donor_median, donor_plain = _ring_stats(donor_gray, donor_mask)
    if donor_median >= 200.0 and base_median <= donor_median - 40.0 and base_median <= 150.0:
        return True
    return bool(_paper(donor_median, donor_plain) and base_median <= donor_median - 40.0)


def painted_conflict_region(base_gray, donor_gray, seed):
    """Local donor paper that covers darker source art around a lettering cluster."""
    seed = np.asarray(seed, dtype=bool)
    if not seed.any():
        return np.zeros(seed.shape, bool)
    candidate = (donor_gray >= 185) & (base_gray <= 145)
    if not candidate.any():
        return candidate
    kept = _touching(grow(seed, 18), candidate)
    area = int(np.count_nonzero(kept))
    if area <= 0.2 * kept.size:
        # Reserve the whole painted plate, including its far rim.
        return _fill(cv2.morphologyEx(kept.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8)) > 0)
    # A page-wide tone mismatch stays local to this cluster.
    return kept & grow(seed, 96)


def _lettering_masks(groups):
    masks = []
    for kind in (TEXT, EFFECT):
        for mask in groups[kind]:
            item = np.asarray(mask, dtype=bool)
            if item.any():
                masks.append(item)
    return masks


def _clusters(base_masks, donor_masks, distance=28, plain=None):
    """Group nearby lettering. Plain-bubble text stays out of open SFX clusters.

    A speech bubble and a sound effect a few pixels apart are different
    objects. Merging them makes the colour/gray repair treat the bubble as
    open lettering, clear only the detector strokes, and leave the rest of
    the Japanese behind.
    """
    items = [("base", mask) for mask in base_masks] + [("donor", mask) for mask in donor_masks]
    parent = list(range(len(items)))

    def find(index):
        while parent[index] != index:
            parent[index] = parent[parent[index]]
            index = parent[index]
        return index

    inside = None
    if plain is not None:
        plain = np.asarray(plain, dtype=bool)
        inside = []
        for _, mask in items:
            area = int(np.count_nonzero(mask))
            inside.append(area > 0 and int(np.count_nonzero(mask & plain)) >= 0.5 * area)

    grown = [grow(mask, distance) for _, mask in items]
    for i in range(len(items)):
        for j in range(i + 1, len(items)):
            if inside is not None and inside[i] != inside[j]:
                continue
            if np.any(grown[i] & items[j][1]) or np.any(grown[j] & items[i][1]):
                parent[find(i)] = find(j)
    grouped = {}
    for index, (role, mask) in enumerate(items):
        grouped.setdefault(find(index), {"base": [], "donor": []})[role].append(mask)
    return list(grouped.values())


def _union(masks, shape):
    out = np.zeros(shape, bool)
    for mask in masks:
        out |= mask
    return out


def _flat_fill(image, region, gray, dark, known):
    """Fill each flat hole with the colour of the matching paper around it."""
    tone = known & ((gray < 70) if dark else (gray > 200))
    if not tone.any():
        return
    _, labels = cv2.distanceTransformWithLabels((~tone).astype(np.uint8), cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL)
    colors = np.zeros((int(labels.max()) + 1, 3), np.uint8)
    colors[labels[tone]] = image[tone]
    nearest = colors[labels]
    smooth = cv2.medianBlur(nearest, 5)
    image[region] = smooth[region]


def _patch_fill(image, mask, radius=5, search=36):
    """Copy nearby known patches into textured holes, coarse then fine."""
    if not mask.any():
        return image
    pad = radius + 2
    canvas = cv2.copyMakeBorder(image, pad, pad, pad, pad, cv2.BORDER_REFLECT)
    hole = np.pad(mask, pad, constant_values=False)
    height, width = hole.shape
    guard = 0
    while hole.any() and guard < 24000:
        guard += 1
        border = hole & grow(~hole, 1)
        ys, xs = np.where(border)
        if not len(ys):
            break
        chosen = None
        known_best = -1
        step = max(1, len(ys) // 70)
        for index in range(0, len(ys), step):
            y, x = int(ys[index]), int(xs[index])
            if y - radius < 0 or x - radius < 0 or y + radius >= height or x + radius >= width:
                continue
            known = int((~hole[y - radius:y + radius + 1, x - radius:x + radius + 1]).sum())
            if known > known_best:
                known_best = known
                chosen = index
        if chosen is None:
            break
        y, x = int(ys[chosen]), int(xs[chosen])
        target = canvas[y - radius:y + radius + 1, x - radius:x + radius + 1].astype(np.int32)
        known = ~hole[y - radius:y + radius + 1, x - radius:x + radius + 1]
        best = 1e18
        found = None
        for yy in range(max(radius, y - search), min(height - radius - 1, y + search) + 1, 2):
            for xx in range(max(radius, x - search), min(width - radius - 1, x + search) + 1, 2):
                if hole[yy - radius:yy + radius + 1, xx - radius:xx + radius + 1].any():
                    continue
                source = canvas[yy - radius:yy + radius + 1, xx - radius:xx + radius + 1].astype(np.int32)
                delta = (source - target)[known]
                error = float(np.sum(delta * delta)) + 3.0 * (((yy - y) ** 2 + (xx - x) ** 2) ** 0.5)
                if error < best:
                    best = error
                    found = (yy, xx)
        if found is None:
            hole[y, x] = False
            continue
        by, bx = found
        for yy in range(max(radius, by - 2), min(height - radius - 1, by + 2) + 1):
            for xx in range(max(radius, bx - 2), min(width - radius - 1, bx + 2) + 1):
                if hole[yy - radius:yy + radius + 1, xx - radius:xx + radius + 1].any():
                    continue
                source = canvas[yy - radius:yy + radius + 1, xx - radius:xx + radius + 1].astype(np.int32)
                delta = (source - target)[known]
                error = float(np.sum(delta * delta)) + 3.0 * (((yy - y) ** 2 + (xx - x) ** 2) ** 0.5)
                if error < best:
                    best = error
                    by, bx = yy, xx
        patch = canvas[by - radius:by + radius + 1, bx - radius:bx + radius + 1].copy()
        dest = hole[y - radius:y + radius + 1, x - radius:x + radius + 1].copy()
        canvas[y - radius:y + radius + 1, x - radius:x + radius + 1][dest] = patch[dest]
        hole[y - radius:y + radius + 1, x - radius:x + radius + 1][dest] = False
    if hole.any():
        painted = cv2.inpaint(canvas, hole.astype(np.uint8) * 255, 3, cv2.INPAINT_TELEA)
        canvas[hole] = painted[hole]
    image[mask] = canvas[pad:-pad, pad:-pad][mask]
    return image


def _flat_support(erase, gray, dark):
    known = ~erase
    tone = known & ((gray < 48) if dark else (gray > 215))
    window = (21, 21)
    tone_support = cv2.blur(tone.astype(np.float32), window)
    known_support = cv2.blur(known.astype(np.float32), window)
    fraction = tone_support / np.maximum(known_support, 1e-3)
    return erase & (known_support > 0.15) & (fraction > 0.72)


def _hide_nearby_outlines(image, erase, dark_ink):
    """Keep other lettering outlines near a hole from being copied into it."""
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    tone = gray if dark_ink else 255 - gray
    near = grow(erase, 30) & ~erase
    bright = (tone > 225) & (chroma(image) < 20)
    if not near.any() or float(np.mean(bright[near])) > 0.3:
        return image
    hide = grow(bright & near, 1) & ~erase
    if not hide.any():
        return image
    filled = cv2.inpaint(image, (hide | erase).astype(np.uint8), 3, cv2.INPAINT_TELEA)
    out = image.copy()
    out[hide] = filled[hide]
    return out


def _clear_lettering(image, erase):
    if not erase.any():
        return image.copy()
    cleaned = image.copy()
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    # Classify from nearby untouched pixels. A rough inpaint can call a hair
    # hole dark and then paint a black blotch over the artwork.
    flat_dark = _flat_support(erase, gray, True)
    flat_light = _flat_support(erase, gray, False) & ~flat_dark
    textured = erase & ~flat_dark & ~flat_light
    if flat_dark.any():
        _flat_fill(cleaned, flat_dark, gray, True, ~erase)
    if flat_light.any():
        _flat_fill(cleaned, flat_light, gray, False, ~erase)
    if textured.any():
        ys, xs = np.where(textured)
        y0, y1 = max(0, int(ys.min()) - 40), min(image.shape[0], int(ys.max()) + 41)
        x0, x1 = max(0, int(xs.min()) - 40), min(image.shape[1], int(xs.max()) + 41)
        crop = cleaned[y0:y1, x0:x1]
        local = textured[y0:y1, x0:x1]
        filled = _patch_fill(crop.copy(), local)
        crop[local] = filled[local]
    return cleaned


def _local_color_conflict(base, donor, region):
    """True when the backgrounds around a cluster differ in colour."""
    y0, y1, x0, x1 = _crop_box(region, 22)
    base, donor, region = base[y0:y1, x0:x1], donor[y0:y1, x0:x1], region[y0:y1, x0:x1]
    ring = grow(region, 20) & ~grow(region, 6)
    if np.count_nonzero(ring) < 32:
        return False
    base_c = chroma(base[ring][None])[0]
    donor_c = chroma(donor[ring][None])[0]
    return float(np.mean(np.abs(base_c - donor_c) > 20)) >= 0.15


def _flat_backing_fill(image, erase, glyph, scale):
    """Fill holes on a flat coloured or tinted backing with that backing's colour.

    Koharu and comic-translate fill lettering on one-colour paper with the
    paper's own colour before reaching for an inpainter.
    """
    ring = grow(erase, max(3, int(round(4 * scale)))) & ~erase
    if np.count_nonzero(ring) < 32:
        return np.zeros(erase.shape, bool)
    tone = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    tone = tone if glyph.dark_ink else 255 - tone
    sample = ring & (tone >= glyph.paper - 24)
    if np.count_nonzero(sample) < 32:
        return np.zeros(erase.shape, bool)
    pixels = image[sample].astype(np.float32)
    color = np.median(pixels, axis=0)
    close = np.abs(image.astype(np.float32) - color).max(axis=2) <= 22
    known = ~erase
    window = (max(9, int(round(15 * scale)) | 1),) * 2
    share = cv2.blur((close & known).astype(np.float32), window) / np.maximum(cv2.blur(known.astype(np.float32), window), 1e-3)
    support = cv2.blur(known.astype(np.float32), window)
    flat = erase & (share > 0.8) & (support > 0.1)
    if not flat.any():
        return flat
    source = close & known
    weight = source.astype(np.float32)
    sigma = max(3.0, 5 * scale)
    density = cv2.GaussianBlur(weight, (0, 0), sigma)
    field = cv2.GaussianBlur(image.astype(np.float32) * weight[..., None], (0, 0), sigma) / np.maximum(density, 1e-3)[..., None]
    trust = np.clip(density / 0.1, 0, 1)[..., None]
    field = trust * field + (1 - trust) * color
    image[flat] = np.clip(np.rint(field[flat]), 0, 255).astype(np.uint8)
    return flat


def _common_marks(base_gray, donor_gray, scale):
    """Dark marks both pages draw in the same place, allowing a little drift."""
    def marks(gray):
        k = max(9, int(round(21 * scale)) | 1)
        paper = cv2.dilate(gray, np.ones((k, k), np.uint8)).astype(np.int16)
        return (paper - gray.astype(np.int16)) > 50
    b, d = marks(base_gray), marks(donor_gray)
    slack = max(1, int(round(1.5 * scale)))
    return (b & grow(d, slack)) | (d & grow(b, slack))


def _room_of(rooms, union):
    """The bubble that holds a lettering cluster, if any."""
    if not rooms.any():
        return None
    count, labels = cv2.connectedComponents(rooms.astype(np.uint8))
    hits = np.bincount(labels[union], minlength=count)
    hits[0] = 0
    index = int(np.argmax(hits))
    if index == 0 or hits[index] < 0.4 * np.count_nonzero(union):
        return None
    return labels == index


def repair_background_conflicts(base, donor, raw, translated, cover, coverage=None, priors=None,
                                recovered=None, whole_bubbles=False, stroke_prior=None):
    """Replace lettering whose page backgrounds disagree, then leave the rest to donor overlay.

    Inside such a cluster the source glyphs are cleared from ``base`` and only
    the translated glyphs are laid over the cleared background. The remaining
    donor overlay is trimmed of stray pieces and matched to the base paper.
    """
    base_gray = cv2.cvtColor(base, cv2.COLOR_RGB2GRAY)
    donor_gray = cv2.cvtColor(donor, cv2.COLOR_RGB2GRAY)
    shape = base_gray.shape
    cover = np.asarray(cover, dtype=bool)
    limit = np.ones(shape, bool) if coverage is None else np.asarray(coverage, dtype=bool)
    base_prior, donor_prior = priors if priors is not None else (None, None)
    scale = page_scale(shape)
    mismatch = color_mismatch(base, donor)
    plain, other = _bubble_rooms(raw, translated, base_gray, donor_gray)
    rooms = plain | other
    base_masks, donor_masks = _lettering_masks(raw), _lettering_masks(translated)
    lettering = _union(base_masks + donor_masks, shape)
    prior = stroke_prior if priors is None else np.maximum(base_prior, donor_prior)
    out = base.copy()
    written = np.zeros(shape, bool)
    reserved = np.zeros(shape, bool)
    held_rooms = np.zeros(shape, bool)
    repaired = np.zeros(shape, bool)
    repairs = 0
    for cluster in _clusters(base_masks, donor_masks, plain=plain):
        if not cluster["base"] or not cluster["donor"]:
            continue
        base_union = _union(cluster["base"], shape)
        donor_union = _union(cluster["donor"], shape)
        union = base_union | donor_union
        if not _is_active(union, cover):
            continue
        conflict = backgrounds_conflict(base_gray, donor_gray, base_union, donor_union)
        if not conflict and not _local_color_conflict(base, donor, union):
            # On a colour/grayscale pair, open lettering is redrawn as glyphs
            # even where the local backgrounds happen to look alike.
            if not mismatch or _inside(union, plain):
                continue
        y0, y1, x0, x1 = _crop_box(union, int(round(48 * scale)))
        sl = (slice(y0, y1), slice(x0, x1))
        b_img, d_img = base[sl], donor[sl]
        b_g, d_g = base_gray[sl], donor_gray[sl]
        b_seed, d_seed = base_union[sl], donor_union[sl]
        rules = shared_rules(b_g, d_g, grow(b_seed | d_seed, 4), scale)
        # The compose cover often reaches lettering the detector missed.
        extra = cover[sl] & grow(b_seed | d_seed, int(round(24 * scale)))
        common = _common_marks(b_g, d_g, scale)
        source = extract_glyph(b_g, b_seed, None if base_prior is None else base_prior[sl], scale, rules, extra, common)
        target = extract_glyph(d_g, d_seed, None if donor_prior is None else donor_prior[sl], scale, rules, extra, common)
        if not target.ink.any():
            continue
        erase = erase_mask(b_g, source, scale) & limit[sl] & ~rules
        canvas = b_img.copy()
        if erase.any():
            if source.on_paper:
                filled = _flat_backing_fill(canvas, erase, source, scale)
                rest = erase & ~filled
                if rest.any():
                    canvas[rest] = _clear_lettering(canvas, rest)[rest]
            else:
                sampler = _hide_nearby_outlines(b_img, erase, source.dark_ink)
                canvas[erase] = _clear_lettering(sampler, erase)[erase]
        # Carry the source lettering's style: its outline, or none, and its colours.
        if source.on_paper:
            outline = 0
            halo = None
        else:
            outline = source.outline
            halo = outline_color(b_img, source)
        ink = None
        if source.ink.any() and source.dark_ink == target.dark_ink:
            ink = glyph_color(b_img, source)
        stamped = stamp_glyph(canvas, d_img, target, scale, outline, ink, halo)
        local = (erase | stamped) & limit[sl]
        out[sl][local] = canvas[local]
        written[sl] |= local
        reserved[sl] |= grow(b_seed | d_seed | source.body | target.body, int(round(24 * scale)))
        repaired |= union
        room = _room_of(rooms, union)
        if room is not None:
            held_rooms |= grow(room, int(round(12 * scale)))
        if conflict:
            reserved |= grow(painted_conflict_region(base_gray, donor_gray, union), 12)
        repairs += 1
    if held_rooms.any():
        # Other lettering sharing that bubble still gets its own overlay.
        others = lettering & ~repaired & cover
        if others.any():
            held_rooms &= ~grow(others, int(round(10 * scale)))
        reserved |= held_rooms
    if reserved.any():
        # Drop the rest of any mask fragment that mostly belongs to a repaired cluster.
        count, labels, stats, _ = cv2.connectedComponentsWithStats(cover.astype(np.uint8), connectivity=8)
        inside = np.bincount(labels[reserved & cover], minlength=count)
        owned = inside >= 0.6 * stats[:, cv2.CC_STAT_AREA]
        owned[0] = False
        reserved |= owned[labels]
    overlay = cover & ~reserved & limit
    stray = 0
    if not whole_bubbles and overlay.any():
        support = lettering | missed_bubble_lettering(base, donor, overlay, plain, lettering)
        # Plates and protrusions recovered on purpose are kept as they are.
        kept = np.zeros(shape, bool) if recovered is None else np.asarray(recovered, bool) & overlay
        if other.any():
            count, labels, stats, _ = cv2.connectedComponentsWithStats(other.astype(np.uint8), connectivity=8)
            filled = np.bincount(labels[overlay & other], minlength=count) >= 0.6 * stats[:, cv2.CC_STAT_AREA]
            filled[0] = False
            kept |= overlay & filled[labels]
        trimmed, _ = drop_stray_fragments(base, donor, overlay, support | kept, prior)
        trimmed = clip_to_lettering(base, donor, trimmed, plain, support | kept, prior) | kept
        stray = int(np.count_nonzero(overlay & ~trimmed))
        overlay = trimmed
    blended, matched = blend_overlay(base, donor, overlay, plain, lettering, rooms=other)
    out[overlay] = blended[overlay]
    final_cover = overlay | written
    return out, final_cover, {"background_conflict_repairs": repairs, "conflict_pixels": int(written.sum()),
                              "stray_mask_pixels": stray, "tone_matched_blocks": matched}


def preserve_open_colored_sfx(base, donor, raw, translated, cover, out):
    """Keep Japanese open sound effects whose fill is a flat colour.

    Speech-bubble replacement stays inside the bubble rooms. Outside those
    rooms a coloured fill is an open sound effect. The Japanese page keeps
    that fill and the dark outline attached to it, even when the donor page
    drew the same mark as a white plate.
    """
    base = np.asarray(base)
    cover = np.asarray(cover, dtype=bool)
    out = np.asarray(out)
    base_gray = cv2.cvtColor(base, cv2.COLOR_RGB2GRAY)
    donor_gray = cv2.cvtColor(donor, cv2.COLOR_RGB2GRAY)
    plain, _other = _bubble_rooms(raw, translated, base_gray, donor_gray)
    chroma_span = base.max(axis=2).astype(np.int16) - base.min(axis=2).astype(np.int16)
    colored = (chroma_span >= 36) & (base.max(axis=2) >= 70) & ~grow(plain, 2)
    keep = np.zeros(cover.shape, bool)
    if colored.any():
        outline = grow(colored, 4) & (base_gray < 96) & ~grow(plain, 1)
        keep = (colored | outline) & ~plain
        count, labels, stats, _ = cv2.connectedComponentsWithStats(keep.astype(np.uint8), connectivity=8)
        cleaned = np.zeros(cover.shape, bool)
        for index in range(1, count):
            if int(stats[index, cv2.CC_STAT_AREA]) >= 24:
                cleaned |= labels == index
        keep = cleaned
    preserved = int(np.count_nonzero(keep & cover))
    if preserved:
        cover = cover & ~keep
        out = out.copy()
        out[keep] = base[keep]
    return cover, out, {"open_sfx_preserved_pixels": preserved}
