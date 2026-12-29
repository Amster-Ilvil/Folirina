"""Paired watermark filtering for MR replacement.

A watermark is a mark near the page edge that appears on only one of the two
registered editions. Donor (translated) watermarks are kept out of the result,
and base (original) watermarks are covered with the clean donor pixels.
Where both editions carry a watermark on the same pixels, the overlap is
filled from the surrounding clean page.
"""
from __future__ import annotations

import cv2
import numpy as np

TEXT, EFFECT, BUBBLE, PANEL = range(4)


def _grow(mask, radius):
    radius = max(1, int(radius))
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * radius + 1, 2 * radius + 1))
    return cv2.dilate(np.asarray(mask, np.uint8), kernel) > 0


def _bbox(mask):
    x, y, w, h = cv2.boundingRect(np.asarray(mask, np.uint8))
    return (x, y, x + w, y + h) if w and h else None


def _content_frame(raw, translated, h, w):
    boxes = [b for b in (_bbox(m) for m in list(raw[PANEL]) + list(translated[PANEL])) if b]
    if not boxes:
        return None
    x0, y0 = min(b[0] for b in boxes), min(b[1] for b in boxes)
    x1, y1 = max(b[2] for b in boxes), max(b[3] for b in boxes)
    if (x1 - x0) * (y1 - y0) < 0.45 * h * w:
        return None
    return x0, y0, x1, y1


def _zones(frame, h, w):
    """Return (outer margin, search zone) masks."""
    short = min(h, w)
    if frame is None:
        band = max(8, int(round(short * 0.035)))
        frame = (band, band, w - band, h - band)
    x0, y0, x1, y1 = frame
    outer = np.ones((h, w), bool)
    outer[y0:y1, x0:x1] = False
    reach = max(6, int(round(short * 0.04)))
    search = np.ones((h, w), bool)
    search[y0 + reach:max(y0 + reach, y1 - reach), x0 + reach:max(x0 + reach, x1 - reach)] = False
    return outer, search


def _protected_lettering(raw, translated, h, w):
    """Lettering found on both editions at the same place is real page text."""
    def union(groups):
        out = np.zeros((h, w), bool)
        for kind in (TEXT, EFFECT):
            for m in groups[kind]:
                out |= m
        return out
    a, b = union(raw), union(translated)
    pad = max(4, int(round(min(h, w) * 0.01)))
    near_a, near_b = _grow(a, pad), _grow(b, pad)
    keep = np.zeros((h, w), bool)
    for groups, other in ((raw, near_b), (translated, near_a)):
        for kind in (TEXT, EFFECT):
            for m in groups[kind]:
                area = int(np.count_nonzero(m))
                if area and np.count_nonzero(m & other) >= 0.3 * area:
                    keep |= m
    return _grow(keep, max(2, pad // 2)) if keep.any() else keep


def _deviation(image, paper):
    return np.abs(image.astype(np.int16) - paper.astype(np.int16)).max(axis=2)


def _shared_structure(base, donor, paper, h, w):
    """Long straight lines present on both pages, such as panel borders."""
    length = max(24, int(round(min(h, w) * 0.06)))
    lines = np.zeros((h, w), bool)
    a = (_deviation(base, paper) > 90).astype(np.uint8)
    b = (_deviation(donor, paper) > 60).astype(np.uint8)
    both = a & cv2.dilate(b, np.ones((5, 5), np.uint8))
    both = cv2.dilate(both, np.ones((3, 3), np.uint8))
    for k in ((1, length), (length, 1)):
        lines |= cv2.morphologyEx(both, cv2.MORPH_OPEN, np.ones(k, np.uint8)) > 0
    return lines


def _side_marks(image, other, outer, valid, paper, shared_lines):
    dev = _deviation(image, paper)
    ink = (dev > 22) & outer & valid & ~_grow(shared_lines, 2)
    # Content that the other edition shows at nearly the same place is shared.
    other_dev = _deviation(other, paper).astype(np.uint8)
    other_near = cv2.dilate(other_dev, np.ones((5, 5), np.uint8)).astype(np.int16)
    diff = np.abs(image.astype(np.int16) - other.astype(np.int16)).max(axis=2)
    shared = (other_near > 22) & (diff < 28)
    return ink & ~shared, dev


def _groups(marks, h, w):
    if not marks.any():
        return []
    short = min(h, w)
    kx = max(5, int(round(short * 0.018)))
    ky = max(3, int(round(short * 0.008)))
    joined = cv2.morphologyEx(marks.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((ky, kx), np.uint8))
    joined = _grow(joined, 2)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(joined.astype(np.uint8), connectivity=8)
    found = []
    for i in range(1, n):
        x, y, bw, bh, _area = (int(v) for v in stats[i])
        sub = (labels[y:y + bh, x:x + bw] == i) & marks[y:y + bh, x:x + bw]
        count = int(np.count_nonzero(sub))
        if count < max(40, int(h * w * 0.00004)):
            continue
        if bw * bh > 0.06 * h * w or max(bw, bh) < max(12, int(short * 0.02)):
            continue
        if min(bw, bh) < 8:
            continue
        found.append((x, y, x + bw, y + bh, sub))
    return found


def _complete_mark(seed, box, image, other, search, valid, protected, lines, paper, h, w):
    """Follow a watermark across panel borders and pick up its faint edges."""
    x0, y0, x1, y1 = box
    reach = max(6, int(round(min(h, w) * 0.04)))
    sl = (slice(max(0, y0 - reach), min(h, y1 + reach)), slice(max(0, x0 - reach), min(w, x1 + reach)))
    a, b = image[sl].astype(np.int16), other[sl].astype(np.int16)
    dev_a = np.abs(a - paper).max(axis=2)
    dev_b = np.abs(b - paper).max(axis=2)
    diff = np.abs(a - b).max(axis=2)
    local_lines = lines[sl]
    allowed = search[sl] & valid[sl] & ~protected[sl]
    b_clean = cv2.dilate(dev_b.astype(np.uint8), np.ones((3, 3), np.uint8)) < 18
    local_seed = seed[sl]
    cand = (dev_a > 8) & b_clean & allowed & ~local_lines
    # Crossing a border needs a wider bridge than the border itself.
    bridge = _grow(cand | local_seed, 5)
    _, labels = cv2.connectedComponents(bridge.astype(np.uint8), connectivity=8)
    ids = np.unique(labels[local_seed])
    ids = ids[ids > 0]
    body = local_seed | (cand & np.isin(labels, ids))
    # Faint edges and the part of the mark lying on a border.
    halo = _grow(body, 4) & allowed & (diff > 6) & ~local_lines & (dev_a > 6)
    # A light watermark crossing a dark border lifts the border's value.
    cross = _grow(body, 6) & allowed & local_lines & (dev_a < dev_b - 25)
    out = np.zeros((h, w), bool)
    out[sl] = body | halo | cross
    return out


def detect_watermarks(base, donor, raw, translated, valid=None, priors=None):
    """Return (base_mark, donor_mark, regions) for the two registered pages."""
    h, w = base.shape[:2]
    empty = np.zeros((h, w), bool)
    valid = np.ones((h, w), bool) if valid is None else np.asarray(valid, bool)
    frame = _content_frame(raw, translated, h, w)
    outer, search = _zones(frame, h, w)
    sample = outer & valid
    if np.count_nonzero(sample) < 0.005 * h * w:
        return empty, empty.copy(), []
    papers = [np.median(img[sample][::4], axis=0).astype(np.int16) for img in (base, donor)]
    if np.abs(papers[0] - papers[1]).max() > 24:
        return empty, empty.copy(), []
    paper = ((papers[0] + papers[1]) // 2).astype(np.int16)
    for img in (base, donor):
        dev = _deviation(img, paper)[sample]
        if float(np.mean(dev < 18)) < 0.7:
            return empty, empty.copy(), []
    protected = _protected_lettering(raw, translated, h, w)
    if priors is not None:
        pad = max(4, int(round(min(h, w) * 0.01)))
        a, b = (_grow(np.asarray(p) >= 128, pad) for p in priors)
        both = a & b
        # Overlapping watermarks also light up both priors, so only trust this
        # inside detected bubbles.
        bubbles = np.zeros((h, w), bool)
        for m in list(raw[BUBBLE]) + list(translated[BUBBLE]):
            bubbles |= m
        protected = protected | (both & bubbles)
    lines = _shared_structure(base, donor, paper, h, w)
    marks, regions = [], []
    for side, image, other in (("base", base, donor), ("donor", donor, base)):
        ink, dev = _side_marks(image, other, outer, valid, paper, lines)
        ink &= ~protected
        mask = np.zeros((h, w), bool)
        for x0, y0, x1, y1, sub in _groups(ink, h, w):
            seed = np.zeros((h, w), bool)
            seed[y0:y1, x0:x1] = sub
            body = _complete_mark(seed, (x0, y0, x1, y1), image, other, search, valid, protected, lines, paper, h, w)
            mask |= body
            regions.append({"side": side, "box": list(_bbox(body)), "pixels": int(np.count_nonzero(body))})
        marks.append(mask)
    free = search & valid & ~protected & ~lines
    images = (base, donor)
    # Where the two watermarks meet, faint traces of the other one count too.
    for i in range(2):
        if not marks[i].any() or not marks[1 - i].any():
            continue
        meet = _grow(marks[i], 6) & _grow(marks[1 - i], 3) & free
        marks[i] = marks[i] | (meet & (_deviation(images[i], paper) > 6))
    grown = []
    for i, mask in enumerate(marks):
        grown.append(mask | (_grow(mask, 2) & free & ~marks[1 - i]) if mask.any() else mask)
    clash = grown[0] & grown[1] & ~(marks[0] & marks[1])
    grown[1] &= ~clash
    return grown[0], grown[1], regions


def _fill(image, holes, paper):
    """Fill overlap pixels. Paper surroundings get flat paper; art is inpainted."""
    if not holes.any():
        return image
    out = image.copy()
    n, _, stats, _ = cv2.connectedComponentsWithStats(_grow(holes, 4).astype(np.uint8), connectivity=8)
    h, w = holes.shape
    for i in range(1, n):
        x, y, bw, bh = (int(v) for v in stats[i, :4])
        x0, y0, x1, y1 = max(0, x - 12), max(0, y - 12), min(w, x + bw + 12), min(h, y + bh + 12)
        crop = holes[y0:y1, x0:x1]
        if not crop.any():
            continue
        view = out[y0:y1, x0:x1]
        ring = _grow(crop, 6) & ~crop
        dev = _deviation(view, paper)
        if ring.any() and float(np.mean(dev[ring] < 18)) >= 0.6:
            view[crop] = paper.astype(np.uint8)
            continue
        fixed = cv2.inpaint(np.ascontiguousarray(view), crop.astype(np.uint8) * 255, 3, cv2.INPAINT_TELEA)
        view[crop] = fixed[crop]
    return out


def clean_pair(base, donor, base_mark, donor_mark):
    """Return watermark-free copies of both pages."""
    clean_base, clean_donor = base.copy(), donor.copy()
    only_base = base_mark & ~donor_mark
    only_donor = donor_mark & ~base_mark
    both = base_mark & donor_mark
    clean_base[only_base] = donor[only_base]
    clean_donor[only_donor] = base[only_donor]
    if both.any():
        ring = _grow(base_mark | donor_mark, 8) & ~(base_mark | donor_mark)
        paper = np.median(clean_base[ring], axis=0).astype(np.int16)
        clean_base = _fill(clean_base, both, paper)
        clean_donor[both] = clean_base[both]
    return clean_base, clean_donor


def drop_marked(groups, mark):
    """Remove detections that are mostly watermark."""
    if not mark.any():
        return groups
    out = []
    for kind, row in enumerate(groups):
        if kind not in (TEXT, EFFECT):
            out.append(row)
            continue
        out.append([m for m in row if np.count_nonzero(m & mark) < 0.5 * max(1, np.count_nonzero(m))])
    return out
