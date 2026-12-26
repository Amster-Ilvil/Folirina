"""Recover a missed Japanese detection only inside a corroborated white bubble."""
from __future__ import annotations

import cv2
import numpy as np


def _bubble_labels(ctx):
    if ctx is None or ctx.bubble_mask is None or ctx.img_rgb is None:
        return None
    mask = ctx.bubble_mask
    if mask.ndim != 2 or mask.shape != ctx.img_rgb.shape[:2] or not np.any(mask):
        return None
    return cv2.connectedComponentsWithStats(np.uint8(mask > 0), connectivity=8)[1:3]


def _label_overlap(labels, label, rect):
    x, y, width, height = rect
    h, w = labels.shape
    x0, y0 = max(0, int(x)), max(0, int(y))
    x1, y1 = min(w, int(np.ceil(x + width))), min(h, int(np.ceil(y + height)))
    if x1 <= x0 or y1 <= y0:
        return 0.0
    return float(np.mean(labels[y0:y1, x0:x1] == label))


def recover_white_bubble_masks(raw_boxes, translated_boxes, unmatched, target_ctx, source_ctx):
    """Yield isolated translation indices and bounded Japanese ink masks."""
    target_data, source_data = _bubble_labels(target_ctx), _bubble_labels(source_ctx)
    if target_data is None or source_data is None:
        return
    target_labels, target_stats = target_data
    source_labels, source_stats = source_data
    detector_mask = target_ctx.mask_raw
    if (source_labels.shape != target_labels.shape or detector_mask is None
            or detector_mask.shape != target_labels.shape):
        return
    h, w = target_labels.shape
    for index in unmatched:
        x, y, bw, bh = translated_boxes[index]
        cx, cy = int(x + bw / 2), int(y + bh / 2)
        if not (0 <= cx < w and 0 <= cy < h) or min(bw, bh) < 8:
            continue
        tid, sid = int(target_labels[cy, cx]), int(source_labels[cy, cx])
        if not tid or not sid:
            continue
        if min(_label_overlap(target_labels, tid, (x, y, bw, bh)),
               _label_overlap(source_labels, sid, (x, y, bw, bh))) < 0.70:
            continue
        if any(_label_overlap(target_labels, tid, box) > 0.15 for box in raw_boxes):
            continue
        if any(_label_overlap(source_labels, sid, box) > 0.15
               for other, box in enumerate(translated_boxes) if other != index):
            continue

        bx, by, width, height, target_area = map(int, target_stats[tid])
        source_area = int(source_stats[sid, cv2.CC_STAT_AREA])
        if (target_area > 8 * bw * bh or bx == 0 or by == 0
                or bx + width >= w or by + height >= h):
            continue
        ys, xs = slice(by - 1, by + height + 1), slice(bx - 1, bx + width + 1)
        target_bubble = target_labels[ys, xs] == tid
        source_bubble = source_labels[ys, xs] == sid
        intersection = int(np.count_nonzero(target_bubble & source_bubble))
        if intersection / (target_area + source_area - intersection) < 0.85:
            continue
        interior = cv2.erode(np.uint8(target_bubble), np.ones((7, 7), np.uint8)) > 0
        common = interior & source_bubble
        if not np.any(common):
            continue
        target_gray = cv2.cvtColor(target_ctx.img_rgb[ys, xs], cv2.COLOR_RGB2GRAY)
        source_gray = cv2.cvtColor(source_ctx.img_rgb[ys, xs], cv2.COLOR_RGB2GRAY)
        if min(np.mean(target_gray[common] >= 230), np.mean(source_gray[common] >= 230)) < 0.72:
            continue

        # Keep complete components detached from the bubble outline and close to
        # the translation. The raw Japanese detector must support most of the ink.
        dark = np.uint8(target_bubble & (target_gray < 220))
        _, components, stats, _ = cv2.connectedComponentsWithStats(dark, connectivity=8)
        ink = np.zeros_like(dark, dtype=bool)
        margin = max(5, min(14, round(min(bw, bh) * 0.18)))
        ox, oy = xs.start, ys.start
        for label, (ix, iy, iw, ih, area) in enumerate(stats[1:], 1):
            if (area < 4 or ix + ox < x - margin or iy + oy < y - margin
                    or ix + ox + iw > x + bw + margin or iy + oy + ih > y + bh + margin):
                continue
            piece = components == label
            if np.all(interior[piece]):
                ink |= piece
        ink_pixels = int(np.count_nonzero(ink))
        if not 20 <= ink_pixels <= 0.33 * target_area:
            continue
        if np.mean(detector_mask[ys, xs][ink] > 0) < 0.65:
            continue
        erase = (cv2.dilate(np.uint8(ink), np.ones((5, 5), np.uint8)) > 0) & interior
        yield index, ys, xs, erase
