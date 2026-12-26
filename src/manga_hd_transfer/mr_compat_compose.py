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
        return None, []
    rim = np.zeros_like(bubbles[0], dtype=bool)
    rooms = []
    for room in bubbles:
        core = ~grow(~room, r)
        rim |= room & ~core
        _, labels, stats, _ = cv2.connectedComponentsWithStats(core.astype(np.uint8))
        for j in range(1, len(stats)):
            if stats[j, 4] >= r * r * 8:
                rooms.append(labels == j)
    return rim, rooms


def _is_plain_paper_room(room, top_gray, base_gray, glyph_union):
    bg = room & ~glyph_union
    if np.count_nonzero(bg) < 32:
        bg = room
    vals = top_gray[bg]
    if vals.size < 16:
        return False
    med = float(np.median(vals))
    if med < 210.0:
        return False
    plain_ratio = float(np.mean(np.abs(vals.astype(np.float32) - med) <= 16.0))
    if plain_ratio < 0.90:
        return False
    diff = cv2.absdiff(base_gray, top_gray)
    shared_dark = room & (base_gray < 110) & (top_gray < 110) & (diff < 28)
    return np.count_nonzero(shared_dark & ~glyph_union) < max(24, int(np.count_nonzero(room) * 0.02))


def _collect_changed_regions(raw, translated, rooms, base_gray, top_gray, r):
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
            cover |= room
            active_plain_rooms |= room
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


def compose(base, top, raw, translated, prior):
    h, w = base.shape[:2]
    r = max(2, min(9, round(min(h, w) / 430)))
    base_gray = cv2.cvtColor(base, cv2.COLOR_RGB2GRAY)
    top_gray = cv2.cvtColor(top, cv2.COLOR_RGB2GRAY)
    bubbles = list(raw[BUBBLE]) + list(translated[BUBBLE])
    rim, rooms = _extract_bubble_rooms(bubbles, r)
    if rim is None:
        rim = np.zeros((h, w), bool)
    cover, text, active_plain_rooms, active_rooms_mask = _collect_changed_regions(
        raw, translated, rooms, base_gray, top_gray, r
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
