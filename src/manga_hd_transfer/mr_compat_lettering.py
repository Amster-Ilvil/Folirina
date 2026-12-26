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


def complete_matching_lettering(base, donor, raw, translated, cover, coverage=None):
    """Cover open strokes that share the same page background.

    Detector boxes often stop in the middle of an outlined sound effect. When
    both pages keep the same art behind the letters, the missing stroke tails
    and their contrasting outlines still have to be replaced. A painted white
    plate over dark art is left to the conflict repair.
    """
    base_gray = cv2.cvtColor(base, cv2.COLOR_RGB2GRAY)
    donor_gray = cv2.cvtColor(donor, cv2.COLOR_RGB2GRAY)
    base_masks = _lettering_masks(raw)
    donor_masks = _lettering_masks(translated)
    added = np.zeros(base.shape[:2], bool)
    recoveries = 0
    for cluster in _clusters(base_masks, donor_masks):
        if cluster["base"] and cluster["donor"]:
            base_union = _union(cluster["base"], base_gray.shape)
            donor_union = _union(cluster["donor"], donor_gray.shape)
            if backgrounds_conflict(base_gray, donor_gray, base_union, donor_union):
                continue
        body = np.zeros(base_gray.shape, bool)
        for mask in cluster["base"]:
            body |= visible_lettering(base_gray, mask, radius=18)
        for mask in cluster["donor"]:
            body |= visible_lettering(donor_gray, mask, radius=18)
        if not body.any():
            continue
        added |= grow(body, 2)
        recoveries += 1
    if coverage is not None:
        added &= np.asarray(coverage, dtype=bool)
    cover = np.asarray(cover, dtype=bool) | added
    return cover, {
        "matching_lettering_recoveries": recoveries,
        "matching_lettering_pixels": int(added.sum()),
    }


def _extend_conflict_strokes(out, donor, donor_gray, seed, dark_ink):
    """Finish translated strokes that continue past a short detector box."""
    seed = np.asarray(seed, dtype=bool)
    if not seed.any():
        return np.zeros(seed.shape, bool)
    if dark_ink:
        ink_seed = seed & (donor_gray <= 120)
        bright = donor_gray >= 185
        glyph = (donor_gray <= 110) & grow(bright, 6)
    else:
        ink_seed = seed & (donor_gray >= 180)
        bright = donor_gray <= 70
        glyph = (donor_gray >= 190) & grow(bright, 6)
    if not ink_seed.any():
        ink_seed = seed
    body = _touching(ink_seed, ink_seed | (glyph & grow(seed, 48)))
    body &= grow(seed, 40)
    rim = grow(body, 3) & ~body & (bright if dark_ink else (donor_gray <= 70))
    stamped = body | rim
    if stamped.any():
        out[stamped] = donor[stamped]
    return stamped


def expand_open_lettering(base, donor, raw, translated, cover, coverage=None):
    """Add recovered open-text plates to the replacement mask."""
    base_gray = cv2.cvtColor(base, cv2.COLOR_RGB2GRAY)
    donor_gray = cv2.cvtColor(donor, cv2.COLOR_RGB2GRAY)
    added = np.zeros(base.shape[:2], bool)
    recoveries = 0
    for gray, groups in ((base_gray, raw), (donor_gray, translated)):
        for seed in _plate_seeds(groups):
            body = recover_open_plate(gray, seed)
            if body is None:
                continue
            # A white plate painted over dark Japanese art is a polarity conflict,
            # not a plain-paper room to paste. An open SFX plate can extend past
            # the source balloon onto darker clothing; that is still a plate when
            # the source keeps bright paper inside the same outline.
            if _painted_over_dark_art(base_gray, donor_gray, body) and float(np.mean(base_gray[body] >= 175)) < 0.28:
                continue
            added |= body
            recoveries += 1
    # Source spike outlines can sit just outside the translated plate. Absorb
    # that dark ink only where the translated page is still bright paper.
    if added.any():
        added |= grow(added, 12) & ~added & (base_gray <= 90) & (donor_gray >= 168)
    # Keep the union of both outlined plates so translated spike tips are replaced
    # even when they stick out past the source bubble.
    if coverage is not None:
        added &= np.asarray(coverage, dtype=bool)
    cover = np.asarray(cover, dtype=bool) | added
    # A translated white edge over darker source art is not lettering to paste.
    cover &= ~((donor_gray >= 210) & (base_gray <= 96) & ~added)
    return cover, {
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


def lettering_body(gray, seed):
    """Visible strokes around a detector mask. Painted plates stay out of the glyph body."""
    seed = np.asarray(seed, dtype=bool)
    return visible_lettering(gray, seed, radius=12)


def painted_conflict_region(base_gray, donor_gray, seed):
    """Local donor paper that covers darker source art around a lettering cluster."""
    seed = np.asarray(seed, dtype=bool)
    if not seed.any():
        return np.zeros(seed.shape, bool)
    candidate = grow(seed, 72) & (donor_gray >= 185) & (base_gray <= 145)
    if not candidate.any():
        return candidate
    kept = _touching(grow(seed, 18), candidate)
    # Keep the painted field local to this cluster. Page gutters are bright on both pages.
    return kept & grow(seed, 96)


def _lettering_masks(groups):
    masks = []
    for kind in (TEXT, EFFECT):
        for mask in groups[kind]:
            item = np.asarray(mask, dtype=bool)
            if item.any():
                masks.append(item)
    return masks


def _clusters(base_masks, donor_masks, distance=28):
    items = [("base", mask) for mask in base_masks] + [("donor", mask) for mask in donor_masks]
    parent = list(range(len(items)))

    def find(index):
        while parent[index] != index:
            parent[index] = parent[parent[index]]
            index = parent[index]
        return index

    grown = [grow(mask, distance) for _, mask in items]
    for i in range(len(items)):
        for j in range(i + 1, len(items)):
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


def _flat_fill(image, region, gray):
    ring = grow(region, 8) & ~region
    dark = ring & (gray < 70)
    light = ring & (gray > 200)
    sample = dark if int(dark.sum()) >= 16 else light if int(light.sum()) >= 16 else ring
    if int(sample.sum()) < 8:
        return
    image[region] = np.median(image[sample], axis=0)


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


def _clear_lettering(image, erase):
    if not erase.any():
        return image
    cleaned = image.copy()
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    # Classify from nearby untouched pixels. A rough inpaint can call a hair
    # hole dark and then paint a black blotch over the artwork.
    flat_dark = _flat_support(erase, gray, True)
    flat_light = _flat_support(erase, gray, False) & ~flat_dark
    textured = erase & ~flat_dark & ~flat_light
    if flat_dark.any():
        _flat_fill(cleaned, flat_dark, gray)
    if flat_light.any():
        _flat_fill(cleaned, flat_light, gray)
    if textured.any():
        ys, xs = np.where(textured)
        y0, y1 = max(0, int(ys.min()) - 40), min(image.shape[0], int(ys.max()) + 41)
        x0, x1 = max(0, int(xs.min()) - 40), min(image.shape[1], int(xs.max()) + 41)
        crop = cleaned[y0:y1, x0:x1]
        local = textured[y0:y1, x0:x1]
        filled = _patch_fill(crop.copy(), local)
        crop[local] = filled[local]
    return cleaned


def _stamp_strokes(out, cleaned, donor, donor_gray, seed, dark_ink):
    reach = grow(seed, 8)
    if dark_ink:
        ink = _touching(seed, (donor_gray < 130) & reach)
        if not ink.any():
            ink = (donor_gray < 110) & grow(seed, 4)
    else:
        ink = _touching(seed, (donor_gray > 150) & reach)
        if not ink.any():
            ink = (donor_gray > 170) & grow(seed, 4)
    if not ink.any():
        return np.zeros(seed.shape, bool)
    distance = cv2.distanceTransform((~ink).astype(np.uint8), cv2.DIST_L2, 3)
    if dark_ink:
        outline = (distance <= 4.5) & (distance > 0) & (donor_gray > 175) & grow(seed, 10)
    else:
        outline = (distance <= 4.5) & (distance > 0) & (donor_gray < 80) & grow(seed, 10)
    fringe = (distance <= 5.5) & grow(ink, 3) & (donor_gray >= 80) & (donor_gray <= 190)
    halo = grow(ink, 3) & ~ink
    local = cv2.cvtColor(cleaned, cv2.COLOR_RGB2GRAY)
    if dark_ink:
        need_halo = halo & (local < 175)
        out[need_halo] = (245, 245, 245)
    else:
        need_halo = halo & (local > 80)
        out[need_halo] = (16, 16, 16)
    stroke = ink | outline | fringe
    out[stroke] = donor[stroke]
    return stroke | need_halo


def repair_background_conflicts(base, donor, raw, translated, cover, coverage=None):
    """Replace lettering whose page backgrounds disagree, then leave the rest to donor overlay."""
    base_gray = cv2.cvtColor(base, cv2.COLOR_RGB2GRAY)
    donor_gray = cv2.cvtColor(donor, cv2.COLOR_RGB2GRAY)
    base_masks = _lettering_masks(raw)
    donor_masks = _lettering_masks(translated)
    out = base.copy()
    written = np.zeros(base.shape[:2], bool)
    reserved = np.zeros(base.shape[:2], bool)
    repairs = 0
    for cluster in _clusters(base_masks, donor_masks):
        if not cluster["base"] or not cluster["donor"]:
            continue
        base_union = _union(cluster["base"], base_gray.shape)
        donor_union = _union(cluster["donor"], donor_gray.shape)
        if not backgrounds_conflict(base_gray, donor_gray, base_union, donor_union):
            continue
        erase = np.zeros(base_gray.shape, bool)
        base_body = np.zeros(base_gray.shape, bool)
        for mask in cluster["base"]:
            base_body |= lettering_body(base_gray, mask)
        erase |= base_body
        if coverage is not None:
            erase &= coverage
        cleaned = _clear_lettering(base, erase)
        out[erase] = cleaned[erase]
        written |= erase
        donor_median, _ = _ring_stats(donor_gray, donor_union)
        dark_ink = donor_median >= 128.0
        donor_body = np.zeros(base_gray.shape, bool)
        for mask in cluster["donor"]:
            # Stamp the visible translated strokes. The painted plate itself stays Japanese art.
            stamp_seed = lettering_body(donor_gray, mask)
            donor_body |= stamp_seed
            if coverage is not None:
                stamp_seed &= coverage
            written |= _stamp_strokes(out, cleaned, donor, donor_gray, stamp_seed, dark_ink)
            written |= _extend_conflict_strokes(out, donor, donor_gray, stamp_seed | donor_body, dark_ink)
        painted = painted_conflict_region(base_gray, donor_gray, base_union | donor_union | base_body | donor_body)
        reserved |= grow(base_union | donor_union | base_body | donor_body, 18) | painted
        repairs += 1
    overlay = np.asarray(cover, dtype=bool) & ~reserved
    if coverage is not None:
        overlay &= coverage
        written &= coverage
    out[overlay] = donor[overlay]
    final_cover = overlay | written
    return out, final_cover, {"background_conflict_repairs": repairs, "conflict_pixels": int(written.sum())}
