"""MR full-page replacement compose, adapted from manga-remake-ui.

Source: KeeE-dor/manga-remake-ui scripts/koharu_layout.py compose path
(plain-paper rooms, external line-art protection, changed-prior merge).
Copyright (c) 2026 KeeE-dor / manga-remake-ui contributors. MIT.
Permission notice: third_party/manga-remake-ui-MIT.txt.

The earlier Koharu-only grow/compose from manga-remake-rs is superseded here.
No model weights or third-party inference runtimes are redistributed.
"""
import cv2
import numpy as np

TEXT, EFFECT, BUBBLE, PANEL = range(4)


def grow(m, n):
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * n + 1, 2 * n + 1))
    return cv2.dilate(m.astype(np.uint8), k) > 0


def _extract_bubble_rooms(bubbles, r):
    if not bubbles:
        return None, [], []
    rim = np.zeros_like(bubbles[0], dtype=bool)
    rooms = []
    parents = []
    for room in bubbles:
        core = ~grow(~room, r)
        rim |= room & ~core
        _, labels, stats, _ = cv2.connectedComponentsWithStats(core.astype(np.uint8))
        for j in range(1, len(stats)):
            if stats[j, 4] >= r * r * 8:
                rooms.append(labels == j)
                parents.append(room)
    return rim, rooms, parents


def _paper_plain(vals):
    if vals.size < 16:
        return False
    med = float(np.median(vals))
    if med < 210.0:
        return False
    plain_ratio = float(np.mean(np.abs(vals.astype(np.float32) - med) <= 16.0))
    return plain_ratio >= 0.90


def _shared_dark_ok(room, top_gray, base_gray, glyph_union):
    diff = cv2.absdiff(base_gray, top_gray)
    shared_dark = room & (base_gray < 110) & (top_gray < 110) & (diff < 28)
    return np.count_nonzero(shared_dark & ~glyph_union) < max(24, int(np.count_nonzero(room) * 0.02))


def _is_plain_paper_room(room, top_gray, base_gray, glyph_union):
    bg = room & ~glyph_union
    if np.count_nonzero(bg) < 32:
        bg = room
    # Same paper test as manga-remake-ui. A clean bubble interior passes here.
    if _paper_plain(top_gray[bg]) and _shared_dark_ok(room, top_gray, base_gray, glyph_union):
        return True
    # Local Koharu bubble masks often include the plate outline and strokes that
    # the glyph union does not cover. Git still replaces the room when the paper
    # itself is plain, so judge that paper instead of the strokes drawn on it.
    # Both pages must already be paper; a white plate painted over dark art stays
    # on the background-conflict path.
    paper = bg & (top_gray >= 210)
    base_paper = bg & (base_gray >= 200)
    if np.count_nonzero(paper) < max(32, int(np.count_nonzero(bg) * 0.55)):
        return False
    if np.count_nonzero(base_paper) < max(32, int(np.count_nonzero(bg) * 0.45)):
        return False
    return _paper_plain(top_gray[paper]) and _shared_dark_ok(room, top_gray, base_gray, glyph_union)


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


def _lettering_rim_changed(bubble, room, base_gray, top_gray):
    rim = np.asarray(bubble, dtype=bool) & ~np.asarray(room, dtype=bool)
    if np.count_nonzero(rim) < 12:
        rim = grow(room, 3) & ~room
    if np.count_nonzero(rim) < 12:
        return False
    diff = cv2.absdiff(base_gray, top_gray)
    return float(np.mean(diff[rim] > 28)) >= 0.35


def _panel_cut_above(dark, bubble):
    """Stop the hat at the panel rule. The hat itself is wide, so a gap separates them."""
    ys, xs = np.where(bubble)
    y_top = int(ys.min())
    x0, x1 = int(xs.min()), int(xs.max())
    span = dark[:, max(0, x0 - 8):min(dark.shape[1], x1 + 9)]
    gap = 0
    seen_hat = False
    for y in range(y_top, max(0, y_top - 140), -1):
        row_dark = int(span[y].sum()) if span.shape[1] else 0
        if row_dark >= 12:
            seen_hat = True
            gap = 0
            continue
        if seen_hat:
            gap += 1
            if gap >= 8:
                return y + gap
    return max(0, y_top - 72)


def _clip_above_panel(limit, bubble, ceiling):
    if ceiling is None or not np.asarray(bubble).any():
        return limit
    ys, xs = np.where(bubble)
    x0 = max(0, int(xs.min()) - 24)
    x1 = min(limit.shape[1], int(xs.max()) + 25)
    cut = max(0, int(ceiling))
    clipped = limit.copy()
    clipped[:cut, x0:x1] = False
    clipped[:cut, x0:x1] |= np.asarray(bubble, dtype=bool)[:cut, x0:x1]
    return clipped


def _geodesic_plate(bubble, base_gray, top_gray, reach, ceiling=None):
    """Follow the plate paper out to the outline the bubble mask stopped short of.

    manga-remake-ui replaces the whole plain-paper room. The local bubble mask
    often ends before the spike tips, and the paper there is darker than flat
    white because of the anti-aliased outline. Growth stays on that paper and
    then takes the dark outline hugging it. Long hair and panel rules are not
    paper, so they stay outside. Spike tips can run well past a short radius,
    so the fill keeps walking enclosed paper until the outline closes.
    """
    seed = np.asarray(bubble, dtype=bool)
    body = seed.copy()
    limit = _clip_above_panel(grow(seed, reach), seed, ceiling)
    paper = (base_gray >= 180) | (top_gray >= 180)
    for _ in range(max(48, reach * 2)):
        added = grow(body, 1) & limit & ~body & paper
        if not added.any():
            break
        body |= added
    outline_limit = _clip_above_panel(grow(seed, reach + 5), seed, ceiling)
    dark = (base_gray <= 150) | (top_gray <= 150)
    outline = grow(body, 5) & ~body & dark & outline_limit
    outline = _touching(grow(body, 2), outline | grow(body, 2)) & outline
    body |= outline
    # A spike tip is a bright pocket inside that outline. Keep filling while the
    # pocket stays surrounded by the plate, so a long tip is not cut after a few pixels.
    soft_paper = (base_gray >= 168) | (top_gray >= 168)
    for _ in range(max(16, reach // 2)):
        support = cv2.blur(body.astype(np.float32), (5, 5))
        added = grow(body, 1) & outline_limit & ~body & soft_paper & (support >= 0.42)
        if not added.any():
            break
        body |= added
    outline = grow(body, 4) & ~body & dark & outline_limit
    outline = _touching(grow(body, 2), outline | grow(body, 2)) & outline
    body |= outline
    return body


def _attached_plate_hat(body, bubble, base_gray, top_gray):
    """Compact dark lettering sitting on the plate. Panel rules and hair stay out."""
    # Mid-gray clothing is not the hat. The hat and panel rules are near black.
    dark = (base_gray <= 48) | (top_gray <= 48)
    thickness = cv2.distanceTransform(dark.astype(np.uint8), cv2.DIST_L2, 3)
    if not np.asarray(bubble).any():
        return np.zeros(body.shape, bool)
    ys, xs = np.where(bubble)
    cut = _panel_cut_above(dark, bubble)
    height, width = body.shape
    band = np.zeros(body.shape, bool)
    band[
        cut:min(height, int(ys.min()) + 40),
        max(0, int(xs.min()) - 18):min(width, int(xs.max()) + 25),
    ] = True
    candidate = dark & (thickness >= 2.4) & band
    candidate = _touching(grow(body, 8), candidate | body) & candidate & band
    if int(candidate.sum()) < 40:
        return np.zeros(body.shape, bool)
    if int(candidate.sum()) > int(np.asarray(bubble).sum()) * 0.45:
        return np.zeros(body.shape, bool)
    halo = grow(candidate, 4) & band & (
        (base_gray >= 170) | (top_gray >= 170) | (base_gray <= 155) | (top_gray <= 155)
    )
    halo = _touching(candidate, halo | candidate) & halo
    return candidate | halo


def _outlined_plate_continues(room, bubble, base_gray, top_gray):
    """True when bright plate paper continues just outside a truncated bubble."""
    seed = np.asarray(bubble, dtype=bool)
    if not seed.any():
        seed = np.asarray(room, dtype=bool)
    if not seed.any():
        return False
    ys, xs = np.where(seed)
    band = grow(seed, 36) & ~seed
    paper = band & ((base_gray >= 180) | (top_gray >= 180))
    if int(paper.sum()) < 40:
        return False
    dark = (base_gray <= 150) | (top_gray <= 150)
    if not np.any(grow(paper, 3) & dark):
        return False
    pys, pxs = np.where(paper)
    return int(pxs.max() - pxs.min()) <= int(xs.max() - xs.min()) + 48


def _complete_open_plate(room, bubble, base_gray, top_gray, r):
    """Finish an open lettering plate that the bubble mask stopped short of.

    manga-remake-ui replaces a plain-paper room and leaves a shared balloon rim.
    An open SFX plate uses that rim as the lettering outline, and the local
    bubble mask often ends before the spike tips and the hat. Once the rim has
    changed, the replacement follows that outline instead of the eroded room.
    """
    bubble = np.asarray(bubble, dtype=bool)
    room = np.asarray(room, dtype=bool)
    if not _lettering_rim_changed(bubble, room, base_gray, top_gray) and not _outlined_plate_continues(room, bubble, base_gray, top_gray):
        return room
    dark = (base_gray <= 90) | (top_gray <= 90)
    ceiling = _panel_cut_above(dark, bubble) if bubble.any() else None
    # The local bubble often stops a full spike length above the page edge.
    reach = max(128, r + 120)
    body = _geodesic_plate(bubble | room, base_gray, top_gray, reach, ceiling)
    body |= room | bubble
    body |= _attached_plate_hat(body, bubble, base_gray, top_gray)
    seed = bubble if bubble.any() else room
    extra = body & ~seed
    if extra.any():
        plate_like = (
            (base_gray >= 165) | (top_gray >= 165) | (base_gray <= 155) | (top_gray <= 155)
        )
        if float(np.mean(plate_like[extra])) < 0.80:
            return room | bubble
    if int(body.sum()) > max(int(seed.sum()) * 3.0, int(seed.sum()) + 24000):
        return room | bubble
    return body


def _collect_changed_regions(raw, translated, rooms, parents, base_gray, top_gray, r):
    h, w = base_gray.shape[:2]
    a, b = base_gray, top_gray
    diff = cv2.absdiff(a, b)
    kernel = np.ones((3, 3), np.uint8)
    ink = ((a < 110) & (cv2.erode(b, kernel) > 150)) | ((b < 110) & (cv2.erode(a, kernel) > 150))
    strong = ink & (diff > 95)
    edge = cv2.morphologyEx(a, cv2.MORPH_GRADIENT, kernel)
    edge_hi = (edge > 55) & (diff > 35)
    text = np.zeros((h, w), bool)
    cover = np.zeros((h, w), bool)
    active_plain_rooms = np.zeros((h, w), bool)
    active_rooms_mask = np.zeros((h, w), bool)
    changed_glyph_union = np.zeros((h, w), bool)
    active_room_indices = set()
    for group in (raw, translated):
        for kind in (TEXT, EFFECT):
            for glyph in group[kind]:
                n = int(glyph.sum())
                owner_idx = max(
                    range(len(rooms)),
                    key=lambda idx: np.count_nonzero(glyph & rooms[idx]),
                    default=None,
                )
                owner = rooms[owner_idx] if owner_idx is not None else None
                inside = owner is not None and np.count_nonzero(glyph & owner) >= 0.5 * n
                nearby = grow(glyph, r)
                if np.count_nonzero(strong & nearby) < max(3, n * (0.012 if inside or kind == TEXT else 0.06)):
                    continue
                text |= nearby
                changed_glyph_union |= nearby
                outline = edge_hi & nearby
                if inside:
                    active_room_indices.add(owner_idx)
                    patch = grow(glyph | outline, r + 1) & (owner | glyph)
                    cover |= patch
                else:
                    cover |= grow(glyph | outline, r + 1)
    for idx in active_room_indices:
        room = rooms[idx]
        active_rooms_mask |= room
        text |= room
        if _is_plain_paper_room(room, top_gray, base_gray, changed_glyph_union):
            plate = room
            if idx < len(parents):
                plate = _complete_open_plate(room, parents[idx], base_gray, top_gray, r)
            cover |= plate
            text |= plate
            active_plain_rooms |= plate
            active_rooms_mask |= plate
        else:
            room_changed = room & ((diff > 18) | ((a < 225) & (b > 200)) | ((b < 225) & (a > 200)))
            cover |= grow(room_changed, max(2, r // 2 + 1)) & room
    if cover.any():
        close_k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))
        cover = cv2.morphologyEx(cover.astype(np.uint8), cv2.MORPH_CLOSE, close_k) > 0
    return cover, text, active_plain_rooms, active_rooms_mask


def _protect_external_lineart(cover, active_plain_rooms, base_gray, top_gray):
    diff = cv2.absdiff(base_gray, top_gray)
    shared = (base_gray < 110) & (top_gray < 110) & (diff < 28)
    outside_shared = shared & ~cover
    if outside_shared.any():
        n_lbl, s_labels = cv2.connectedComponents(shared.astype(np.uint8), connectivity=8)
        keep_lbl = np.unique(s_labels[outside_shared])
        keep_mask = np.zeros(n_lbl, bool)
        keep_mask[keep_lbl] = True
        keep_mask[0] = False
        return keep_mask[s_labels] & ~active_plain_rooms
    return np.zeros_like(shared)


def _merge_changed_prior(cover, text, active_rooms_mask, rim, prior, base_gray, top_gray, r):
    prior_bin = (np.asarray(prior) >= 128) & ~active_rooms_mask & ~rim
    if not prior_bin.any():
        return cover, text
    diff = cv2.absdiff(base_gray, top_gray)
    kernel = np.ones((3, 3), np.uint8)
    ink = ((base_gray < 110) & (cv2.erode(top_gray, kernel) > 150)) | (
        (top_gray < 110) & (cv2.erode(base_gray, kernel) > 150)
    )
    strong = ink & (diff > 95)
    n_lbl, labels, stats, _ = cv2.connectedComponentsWithStats(prior_bin.astype(np.uint8), connectivity=8)
    recovered = np.zeros_like(cover)
    for i in range(1, n_lbl):
        area = int(stats[i, cv2.CC_STAT_AREA])
        if area < 24:
            continue
        x, y, rw, rh = (
            int(stats[i, cv2.CC_STAT_LEFT]),
            int(stats[i, cv2.CC_STAT_TOP]),
            int(stats[i, cv2.CC_STAT_WIDTH]),
            int(stats[i, cv2.CC_STAT_HEIGHT]),
        )
        sub_comp = labels[y:y + rh, x:x + rw] == i
        sub_strong = strong[y:y + rh, x:x + rw]
        if np.count_nonzero(sub_strong & sub_comp) >= max(3, area * 0.012):
            recovered[y:y + rh, x:x + rw] |= sub_comp
    if recovered.any():
        pad = grow(recovered, r + 1) & ~active_rooms_mask & ~rim
        cover = cover | pad
        text = text | pad
    return cover, text


def _lettering_union(groups, shape):
    union = np.zeros(shape, bool)
    for kind in (TEXT, EFFECT):
        for mask in groups[kind]:
            union |= np.asarray(mask, dtype=bool)
    return union


def changed_lettering_prior(base, top, raw, translated):
    """Stroke prior for compose when the upstream CTD mask is not available.

    manga-remake-ui passes a CTD/hybrid prior into compose. `_merge_changed_prior`
    then recovers lettering that Koharu only partly marked, but only where the
    same unmatched-stroke test used for detector boxes also fires. Folirina MR
    keeps the local Koharu model and does not download CTD, so this prior is
    that stroke test, kept only on thin components that touch a detection.
    A filled painted plate is background, not a stroke, and stays out.
    """
    base_gray = cv2.cvtColor(base, cv2.COLOR_RGB2GRAY)
    top_gray = cv2.cvtColor(top, cv2.COLOR_RGB2GRAY)
    diff = cv2.absdiff(base_gray, top_gray)
    kernel = np.ones((3, 3), np.uint8)
    ink = ((base_gray < 110) & (cv2.erode(top_gray, kernel) > 150)) | (
        (top_gray < 110) & (cv2.erode(base_gray, kernel) > 150)
    )
    strong = ink & (diff > 95)
    prior = np.zeros(base_gray.shape, np.uint8)
    if not strong.any():
        return prior
    seeds = _lettering_union(raw, base_gray.shape) | _lettering_union(translated, base_gray.shape)
    if not seeds.any():
        return prior
    # Thick plate interiors have a large distance to the boundary. Strokes do not.
    depth = cv2.distanceTransform(strong.astype(np.uint8), cv2.DIST_L2, 3)
    thin = strong & (depth <= 6.0)
    touch = grow(seeds, 12)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(thin.astype(np.uint8), connectivity=8)
    for index in range(1, count):
        if int(stats[index, cv2.CC_STAT_AREA]) < 24:
            continue
        component = labels == index
        if np.any(component & touch):
            prior[component] = 255
    return prior


def compose(base, top, raw, translated, prior):
    h, w = base.shape[:2]
    r = max(2, min(9, round(min(h, w) / 430)))
    base_gray = cv2.cvtColor(base, cv2.COLOR_RGB2GRAY)
    top_gray = cv2.cvtColor(top, cv2.COLOR_RGB2GRAY)
    bubbles = list(raw[BUBBLE]) + list(translated[BUBBLE])
    rim, rooms, parents = _extract_bubble_rooms(bubbles, r)
    if rim is None:
        rim = np.zeros((h, w), bool)
        parents = []
    cover, text, active_plain_rooms, active_rooms_mask = _collect_changed_regions(
        raw, translated, rooms, parents, base_gray, top_gray, r
    )
    cover, text = _merge_changed_prior(
        cover, text, active_rooms_mask, rim, prior, base_gray, top_gray, r
    )
    protected_shared = _protect_external_lineart(
        cover, active_plain_rooms, base_gray, top_gray
    )
    result = np.zeros((h, w), np.uint8) if cover.any() else np.asarray(prior, np.uint8).copy()
    result[cover & ~protected_shared] = 255
    result[protected_shared | (rim & ~text)] = 0
    return result, text.astype(np.uint8) * 255
