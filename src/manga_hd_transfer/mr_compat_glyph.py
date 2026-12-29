"""Tight glyph extraction and background-preserving lettering composition.

The approach follows two open-source manga tools:
- meangrinch/MangaTranslator clips outside-bubble masks to the text region and
  shrinks them to the glyphs themselves, judging glyphs by their contrasting
  border and dropping components that run off into the artwork.
- hgmzhn/manga-translator-ui's replace-translation workflow erases the source
  lettering on the original page and then lays only the translated ink over it.
"""
from dataclasses import dataclass

import cv2
import numpy as np


def _grow(mask, radius):
    mask = np.asarray(mask, dtype=bool)
    if radius <= 0:
        return mask.copy()
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * radius + 1, 2 * radius + 1))
    return cv2.dilate(mask.astype(np.uint8), kernel) > 0


def _shrink(mask, radius):
    return ~_grow(~np.asarray(mask, dtype=bool), radius)


def _dist(mask):
    return cv2.distanceTransform((~np.asarray(mask, dtype=bool)).astype(np.uint8), cv2.DIST_L2, 3)


def _fill(mask):
    contours, _ = cv2.findContours(np.asarray(mask, np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    out = np.zeros(mask.shape, np.uint8)
    cv2.drawContours(out, contours, -1, 1, thickness=cv2.FILLED)
    return out > 0


def _close(mask, radius):
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * radius + 1, 2 * radius + 1))
    return cv2.morphologyEx(np.asarray(mask, np.uint8), cv2.MORPH_CLOSE, kernel) > 0


def _connected(candidate, seed):
    count, labels = cv2.connectedComponents(candidate.astype(np.uint8), connectivity=8)
    hit = np.zeros(count, bool)
    hit[np.unique(labels[seed & candidate])] = True
    hit[0] = False
    return hit[labels]


def _keep_overlapping(candidate, support, share):
    count, labels, stats, _ = cv2.connectedComponentsWithStats(candidate.astype(np.uint8), connectivity=8)
    if count <= 1:
        return np.zeros(candidate.shape, bool)
    inside = np.bincount(labels[support & candidate], minlength=count)
    keep = (inside > 0) & (inside >= share * stats[:, cv2.CC_STAT_AREA])
    keep[0] = False
    return keep[labels]


def page_scale(shape):
    return float(np.clip(min(shape[:2]) / 1000.0, 0.6, 2.5))


def chroma(image):
    image = image.astype(np.int16)
    return image.max(axis=2) - image.min(axis=2)


def is_color_page(image):
    sample = image[::4, ::4]
    return float(np.mean(chroma(sample) > 24)) >= 0.03


def color_mismatch(base, donor):
    """True when one page is coloured and the other is grayscale."""
    return is_color_page(base) != is_color_page(donor)


def glyph_support(seed, prior, scale):
    """Detector mask plus the stroke prior that belongs to the same lettering."""
    seed = np.asarray(seed, dtype=bool)
    if prior is None or not seed.any():
        return seed.copy()
    reach = max(6, int(round(14 * scale)))
    strokes = (prior >= 110) & _grow(seed, reach)
    joined = _grow(strokes | seed, max(2, int(round(4 * scale))))
    return seed | (strokes & _connected(joined, seed))


def _polarity(gray, support):
    """Return (dark_ink, threshold) for the lettering inside ``support``."""
    values = gray[support]
    if values.size < 16 or float(values.std()) < 8:
        return True, 128
    threshold, _ = cv2.threshold(values.reshape(-1, 1), 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    threshold = int(np.clip(threshold, 90, 170))
    dark = gray < threshold
    ring = _grow(support, 4) & ~support
    ring_dark = float(np.mean(dark[ring])) if ring.any() else 0.0
    dark_in = dark & support
    bright_in = ~dark & support

    def _thick(mask):
        if not mask.any():
            return 0.0
        dist = cv2.distanceTransform(mask.astype(np.uint8), cv2.DIST_L2, 3)
        return float(np.percentile(dist[mask], 90))

    # Outlined lettering nests ink inside a contrasting band inside the art,
    # and the detector mask then holds ink and band in near-equal shares, so
    # area and surroundings alone misjudge the polarity (black glyph, white
    # rim, dark art reads as white ink). Nesting decides instead: the class
    # enclosed by the other, with strokes thicker than the band around them,
    # is the ink.
    enclosed_dark = _fill(~dark & _grow(support, 3)) & dark_in
    if (np.count_nonzero(enclosed_dark) >= 0.5 * max(1, np.count_nonzero(dark_in))
            and np.count_nonzero(dark_in) >= 0.2 * np.count_nonzero(support)
            and _thick(dark_in) >= _thick(bright_in)):
        return True, threshold
    enclosed_bright = _fill(dark & _grow(support, 3)) & bright_in
    if (np.count_nonzero(enclosed_bright) >= 0.5 * max(1, np.count_nonzero(bright_in))
            and np.count_nonzero(bright_in) >= 0.2 * np.count_nonzero(support)
            and _thick(bright_in) >= 1.5 * _thick(dark_in)):
        return False, threshold
    # The class that dominates the immediate surroundings is the backing.
    if ring_dark <= 0.35:
        return True, threshold
    if ring_dark >= 0.65:
        return False, threshold
    return float(np.mean(dark[support])) <= 0.5, threshold


@dataclass
class Glyph:
    ink: np.ndarray
    body: np.ndarray
    dark_ink: bool
    outline: int
    level: int
    on_paper: bool
    paper: float = 255.0


def _tone(gray, dark_ink):
    return gray if dark_ink else 255 - gray


def _drop_uncontrasted(ink, tone, level):
    """Drop stroke candidates whose border does not contrast with a backing."""
    count, labels, stats, _ = cv2.connectedComponentsWithStats(ink.astype(np.uint8), connectivity=8)
    h, w = ink.shape
    keep = np.ones(count, bool)
    keep[0] = False
    for index in range(1, count):
        x, y, bw, bh, area = (int(v) for v in stats[index])
        if area < 6:
            continue
        y0, y1, x0, x1 = max(0, y - 3), min(h, y + bh + 3), max(0, x - 3), min(w, x + bw + 3)
        comp = labels[y0:y1, x0:x1] == index
        border = _grow(comp, 2) & ~comp & ~ink[y0:y1, x0:x1]
        if border.any() and float(np.mean(tone[y0:y1, x0:x1][border] >= level + 30)) < 0.3:
            keep[index] = False
    return keep[labels]


def _main_strokes(ink):
    """The thicker strokes of a cluster, without thin rims of background."""
    thickness = cv2.distanceTransform(ink.astype(np.uint8), cv2.DIST_L2, 3)
    top = float(np.percentile(thickness[ink], 95))
    if top < 2.5:
        return ink
    return _grow(thickness >= 0.6 * top, int(np.ceil(top))) & ink


def _outline_radius(ink, bright, limit):
    """Width of the contrasting band around the strokes, and whether it is open paper."""
    distance = _dist(ink)
    shares = []
    for step in range(1, limit + 1):
        band = (distance > step - 1) & (distance <= step)
        shares.append(float(np.mean(bright[band])) if band.any() else 0.0)
    peak = max(shares)
    # Start past the antialiased edge of the strokes.
    radius = int(np.argmax(shares)) + 1
    for step in range(radius + 1, limit + 1):
        if shares[step - 1] < 0.7 * peak:
            break
        radius = step
    # A backing that never ends is paper or a painted plate, not an outline.
    on_paper = radius >= limit and shares[-1] >= 0.85 * peak
    return radius, on_paper


def _drop_outer_rims(ink, radius):
    """Drop thin background rims that hug the outside of a glyph's outline."""
    main = _main_strokes(ink)
    if main is ink:
        return ink
    rest = ink & ~main
    count, labels, stats, _ = cv2.connectedComponentsWithStats(rest.astype(np.uint8), connectivity=8)
    if count <= 1:
        return ink
    distance = _dist(main)
    area = stats[:, cv2.CC_STAT_AREA]
    mean_d = np.bincount(labels[rest], weights=distance[rest], minlength=count) / np.maximum(area, 1)
    span = np.maximum(stats[:, cv2.CC_STAT_WIDTH], stats[:, cv2.CC_STAT_HEIGHT])
    rim = (mean_d >= radius) & (mean_d <= radius + 4) & (span >= 3 * radius) & (area <= 0.5 * span * 4)
    rim[0] = False
    return ink & ~rim[labels]


def _letter_size(ink, scale):
    """Rough glyph size from the breadth of the lettering's lines."""
    closed = _close(ink, max(2, int(round(3 * scale))))
    depth = cv2.distanceTransform(closed.astype(np.uint8), cv2.DIST_L2, 3)
    size = 2.0 * float(np.percentile(depth[closed], 95))
    return int(np.clip(size, 10 * scale, 48 * scale))


def _complete_paper_ink(tone, ink, support, level, paper, scale, shared=None, extra=None, common=None):
    """Recover strokes on flat paper that the detector or a fixed threshold missed.

    Detector masks often stop short of a glyph's ends and skip punctuation, and
    faded scans leave whole strokes above the threshold. On flat paper, ink is
    judged against the local paper tone, and isolated marks next to the
    lettering are taken whole. Marks that run into the surrounding artwork stay out.
    """
    size = _letter_size(ink, scale)
    reach = max(4, int(round(0.6 * size)))
    tone_f = tone.astype(np.float32)
    # Local paper: the bright envelope around each pixel, so uneven scans keep
    # their faint strokes.
    k = max(9, int(round(size)) | 1)
    envelope = cv2.dilate(tone, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))).astype(np.float32)
    envelope = cv2.GaussianBlur(envelope, (0, 0), k / 3.0)
    envelope = np.maximum(envelope, paper - 25.0)
    contrast = envelope - tone_f
    core = float(np.percentile(tone_f[ink], 30))
    span = max(40.0, paper - core)
    weak = contrast >= max(22.0, 0.28 * span)
    strong = (tone < level) | (contrast >= max(36.0, 0.5 * span))
    candidate = weak | strong
    if shared is not None:
        candidate &= ~shared
    count, labels, stats, _ = cv2.connectedComponentsWithStats(candidate.astype(np.uint8), connectivity=8)
    if count <= 1:
        return ink
    area = stats[:, cv2.CC_STAT_AREA]
    span_px = np.maximum(stats[:, cv2.CC_STAT_WIDTH], stats[:, cv2.CC_STAT_HEIGHT])
    strong_n = np.bincount(labels[strong & candidate], minlength=count)
    known = _grow(ink | support, 1)
    if extra is not None:
        known |= extra
    hit = np.bincount(labels[known & candidate], minlength=count)
    distance = _dist(ink)
    nearest = np.full(count, np.inf, np.float32)
    np.minimum.at(nearest, labels[candidate], distance[candidate])
    h, w = tone.shape
    x, y, bw, bh = (stats[:, i] for i in range(4))
    edge = (x <= 1) | (y <= 1) | (x + bw >= w - 1) | (y + bh >= h - 1)
    small = (span_px <= 2.2 * size) & (area <= 1.5 * size * size) & ~edge
    # Long thin rules beside lettering are decoration, not glyphs.
    short_px = np.minimum(bw, bh)
    rule = (span_px >= 1.2 * size) & (short_px <= np.maximum(3, 0.12 * span_px)) & (area >= 0.5 * bw * bh)
    # A rule the extraction already left out stays out.
    inked = np.bincount(labels[ink & candidate], minlength=count)
    small &= ~(rule & (inked < 0.5 * area))
    min_area = max(3, int(round(3 * scale * scale)))
    solid = (strong_n >= np.maximum(1, 0.15 * area)) & (area >= min_area)
    if common is not None:
        # Marks drawn the same way on both pages are artwork beside the lettering.
        same = np.bincount(labels[common & candidate], minlength=count)
        elongated = span_px >= 3 * np.maximum(short_px, 1)
        small &= ~((same >= 0.6 * area) & (inked < 0.5 * area) & elongated)
    take = small & solid & ((hit > 0) | (nearest <= reach))
    take[0] = False
    # Grow outward a few times so a column of punctuation is followed.
    out = ink | take[labels]
    for _ in range(3):
        distance = _dist(out)
        nearest = np.full(count, np.inf, np.float32)
        np.minimum.at(nearest, labels[candidate], distance[candidate])
        more = small & solid & ~take & (nearest <= 0.6 * reach)
        if extra is not None:
            more |= small & solid & ~take & (hit > 0)
        more[0] = False
        if not more.any():
            break
        take |= more
        out = ink | take[labels]
    # Strokes fused to artwork keep the part inside the known lettering.
    fused = candidate & ~take[labels] & _grow(ink | support, max(2, int(round(2 * scale))))
    out |= _connected(fused, ink) & strong
    return out


def extract_glyph(gray, seed, prior, scale, shared=None, extra=None, common=None):
    """Extract the strokes and the contrasting outline of one lettering cluster.

    ``extra`` marks further pixels known to be changed lettering, such as the
    compose cover; on flat paper, strokes touching it are recovered too.
    """
    support = glyph_support(seed, prior, scale)
    if shared is not None:
        support = support & ~shared
    if not support.any():
        empty = np.zeros(gray.shape, bool)
        return Glyph(empty, empty.copy(), True, 1, 128, False)
    dark_ink, threshold = _polarity(gray, support)
    tone = _tone(gray, dark_ink)
    level = threshold if dark_ink else 255 - threshold
    margin = max(2, int(round(3 * scale)))
    window = _grow(support, margin)
    if shared is not None:
        window &= ~shared
    ink = _keep_overlapping((tone < level) & window, support, 0.35)
    if not ink.any():
        return Glyph(support.copy(), _grow(support, 1), dark_ink, 1, level, False)
    # Strokes that continue into artwork outside the window keep only the part
    # the detector or prior marks.
    leaks = _grow((tone < level) & ~window, 1) & ink
    if leaks.any():
        core = _shrink(support, 1) if prior is None else (prior >= 128) | _shrink(seed, 1)
        ink &= ~_connected(ink, leaks) | (core & support)
        if not ink.any():
            return Glyph(support.copy(), _grow(support, 1), dark_ink, 1, level, False)
    ink = _drop_uncontrasted(ink, tone, level)
    if not ink.any():
        return Glyph(support.copy(), _grow(support, 1), dark_ink, 1, level, False)
    bright = tone >= max(level + 40, 185)
    limit = max(4, int(round(7 * scale)))
    radius, on_paper = _outline_radius(_main_strokes(ink), bright, limit)
    around = _grow(ink, 4) & ~_grow(ink, 1)
    paper = float(np.percentile(tone[around], 75)) if around.any() else 255.0
    if not on_paper:
        ink = _drop_outer_rims(ink, radius)
    else:
        if prior is not None:
            # Hysteresis: faint stroke parts joined to confident ones belong to them.
            faint = _connected(prior >= 60, prior >= 110) & _grow(support, max(6, int(round(14 * scale))))
            extra = faint if extra is None else extra | faint
        ink = _complete_paper_ink(tone, ink, support, level, paper, scale, shared, extra, common)
        support = support | ink
        window = window | _grow(ink, 1)
    distance = _dist(ink)
    if on_paper:
        radius = max(2, int(round(2.5 * scale)))
    outline = _connected((distance <= radius) & (tone >= level), _grow(ink, 1))
    body = _fill(ink | outline | (_grow(ink, 1) & window))
    body &= _grow(support, radius + margin)
    if shared is not None:
        body &= ~shared
    return Glyph(ink, body, dark_ink, radius, level, on_paper, paper)


def shared_rules(base_gray, donor_gray, region, scale):
    """Long straight rules present on both pages beside the lettering."""
    length = max(14, int(round(28 * scale)))
    out = np.zeros(base_gray.shape, bool)
    both = (base_gray < 200) & _grow(donor_gray < 200, 2)
    for kernel in (np.ones((length, 1), np.uint8), np.ones((1, length), np.uint8)):
        runs = cv2.morphologyEx(both.astype(np.uint8), cv2.MORPH_OPEN, kernel) > 0
        count, labels, stats, _ = cv2.connectedComponentsWithStats(runs.astype(np.uint8), connectivity=8)
        for index in range(1, count):
            w, h = stats[index, cv2.CC_STAT_WIDTH], stats[index, cv2.CC_STAT_HEIGHT]
            if min(w, h) > max(3, int(round(4 * scale))):
                continue
            run = labels == index
            if not np.any(run & region):
                continue
            # A rule stands apart from the glyphs: its sides are clear paper.
            side = _grow(run, 4) & ~_grow(run, 1)
            if side.any() and float(np.mean(base_gray[side] > 200)) >= 0.7:
                # Extend across the rule only, so punctuation just past its end survives.
                across = np.ones((1, 7), np.uint8) if h >= w else np.ones((7, 1), np.uint8)
                out |= cv2.dilate(run.astype(np.uint8), across) > 0
    return out


def erase_mask(gray, glyph, scale):
    """Source lettering to clear, including its antialiased edges."""
    if not glyph.ink.any():
        return np.zeros(gray.shape, bool)
    tone = _tone(gray, glyph.dark_ink)
    pad = max(1, int(round(1.5 * scale)))
    if glyph.on_paper:
        around = _grow(glyph.ink, 4) & ~glyph.ink
        paper = float(np.percentile(tone[around], 90)) if around.any() else 255.0
        edge = _connected((tone < paper - 8) & _grow(glyph.ink, pad + 2), glyph.ink)
        return _grow(edge | glyph.ink, pad)
    # Carry the soft rim of the outline with the glyph. Thin strokes such as
    # dashes can have a wider outline than the rest of the lettering.
    extra = max(2, int(round(3 * scale)))
    distance = _dist(glyph.ink)
    reach = glyph.outline + extra
    bright = tone >= max(glyph.level + 40, 200)
    halo = _connected(bright & (distance <= reach) | glyph.body, glyph.body)
    # Only follow outline that is enclosed by darker artwork nearby.
    beyond = (distance > reach) & (distance <= reach + 2)
    enclosed = cv2.blur((beyond & ~bright).astype(np.float32), (2 * extra + 3, 2 * extra + 3))
    total = cv2.blur(beyond.astype(np.float32), (2 * extra + 3, 2 * extra + 3))
    halo &= glyph.body | (enclosed >= 0.5 * np.maximum(total, 1e-3))
    halo = _connected(halo, glyph.body)
    body = _fill(glyph.body | halo)
    rim = _grow(body, pad + 1) & ~body
    return _grow(body, pad) | (rim & (tone >= glyph.level))


def _blend(dst, src, alpha):
    a = alpha[..., None]
    return np.clip(np.rint(dst.astype(np.float32) * (1.0 - a) + src * a), 0, 255).astype(np.uint8)


def glyph_color(image, glyph):
    """Colour of a glyph's strokes."""
    tone = _tone(cv2.cvtColor(image, cv2.COLOR_RGB2GRAY), glyph.dark_ink)
    core = float(np.percentile(tone[glyph.ink], 20))
    darkest = glyph.ink & (tone <= core + 10)
    return np.median(image[darkest if darkest.any() else glyph.ink], axis=0).astype(np.float32)


def outline_color(image, glyph):
    """Colour of the band just outside a glyph's strokes."""
    distance = _dist(glyph.ink)
    band = (distance > 1) & (distance <= max(2, glyph.outline))
    tone = _tone(cv2.cvtColor(image, cv2.COLOR_RGB2GRAY), glyph.dark_ink)
    band &= tone >= glyph.level
    if not band.any():
        return None
    return np.median(image[band], axis=0).astype(np.float32)


def stamp_glyph(canvas, donor, glyph, scale, outline=None, ink_color=None, halo_color=None):
    """Lay translated ink and its outline over ``canvas``. Returns the written mask.

    ``outline`` is the outline width to draw; 0 draws none except where the page
    underneath would swallow the ink. ``ink_color`` and ``halo_color`` carry the
    source lettering's style over to the translation.
    """
    ink = glyph.ink
    if not ink.any():
        return np.zeros(ink.shape, bool)
    gray = cv2.cvtColor(donor, cv2.COLOR_RGB2GRAY)
    tone = _tone(gray, glyph.dark_ink).astype(np.float32)
    near = _grow(ink, max(1, int(round(1.5 * scale))))
    backing = _grow(ink, max(3, int(round(4 * scale)))) & ~ink
    paper = float(np.percentile(tone[backing], 90)) if backing.any() else 255.0
    core = float(np.percentile(tone[ink], 20))
    paper = max(paper, core + 60.0)
    low = min(core + 20.0, paper - 40.0)
    high = paper - 12.0
    alpha = np.clip((high - tone) / max(1.0, high - low), 0.0, 1.0)
    if glyph.on_paper:
        # Faded strokes are measured against their own neighbourhood, so a
        # lightly printed character is drawn as solidly as the rest.
        size = _letter_size(ink, scale)
        k = max(5, int(round(size * 0.8)) | 1)
        local_core = cv2.erode(np.where(ink, tone, 255.0).astype(np.float32),
                               cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
        local_core = cv2.GaussianBlur(np.minimum(local_core, paper - 50.0), (0, 0), k / 3.0)
        local_core = np.maximum(local_core, core)
        local_low = local_core + 0.3 * (high - local_core)
        alpha = np.maximum(alpha, np.clip((high - tone) / np.maximum(1.0, high - local_low), 0.0, 1.0))
    alpha[~near] = 0.0
    alpha[alpha < 0.08] = 0.0
    if ink_color is None:
        ink_color = glyph_color(donor, glyph)
    if halo_color is None:
        lightest = backing & (tone >= paper - 6)
        if lightest.any():
            halo_color = np.median(donor[lightest], axis=0).astype(np.float32)
        else:
            halo_color = np.full(3, 255.0 if glyph.dark_ink else 0.0, np.float32)
    # An outline that matches the ink tone is invisible on the art it was
    # meant to separate the glyphs from (sampled from the wrong band when
    # the source style was misread). Fall back to the contrasting extreme.
    halo_tone = float(_tone(cv2.cvtColor(np.clip(halo_color, 0, 255).astype(np.uint8)[None, None],
                                         cv2.COLOR_RGB2GRAY), glyph.dark_ink)[0, 0])
    ink_tone_pre = float(_tone(cv2.cvtColor(np.clip(ink_color, 0, 255).astype(np.uint8)[None, None],
                                            cv2.COLOR_RGB2GRAY), glyph.dark_ink)[0, 0])
    if abs(halo_tone - ink_tone_pre) < 60.0:
        halo_color = np.full(3, 255.0 if glyph.dark_ink else 0.0, np.float32)

    stroke = (alpha > 0.4) | ink
    under = _tone(cv2.cvtColor(canvas, cv2.COLOR_RGB2GRAY), glyph.dark_ink).astype(np.float32)
    ink_tone = float(_tone(cv2.cvtColor(np.clip(ink_color, 0, 255).astype(np.uint8)[None, None],
                                        cv2.COLOR_RGB2GRAY), glyph.dark_ink)[0, 0])
    if outline is not None and outline <= 0:
        # Plain lettering stays plain; only dark or busy art under it gets a rim.
        radius = max(2, int(round(2 * scale)))
        need = under < max(110.0, ink_tone + 90.0)
    else:
        radius = outline if outline is not None else glyph.outline
        radius = int(np.clip(radius, 2, max(2, round(4 * scale))))
        # The source lettering carried this outline as its style, so the
        # band stays complete around every stroke; gating it by the tone
        # underneath breaks the rim wherever the art turns light.
        need = np.ones(ink.shape, bool)
    distance = _dist(stroke)
    halo = np.clip((radius + 1.0 - distance) / 1.5, 0.0, 1.0)
    # Fill small counters so the outline reads as one shape.
    solid = _fill(_close(distance <= radius, max(1, radius // 3)))
    halo[solid & (distance <= radius * 1.5)] = 1.0
    need = cv2.GaussianBlur(_grow(need, 1).astype(np.float32), (0, 0), 1.0)
    halo_alpha = halo * need
    halo_alpha[halo_alpha < 0.03] = 0.0
    canvas[:] = _blend(canvas, halo_color, halo_alpha)
    canvas[:] = _blend(canvas, ink_color, alpha)
    return (alpha > 0) | (halo_alpha > 0)
