"""MR full-page replacement compose, adapted from manga-remake-ui.

Source: KeeE-dor/manga-remake-ui scripts/layout/geometry.py and scripts/layout/mask.py
at commit 65d6115.
Copyright (c) 2026 KeeE-dor / manga-remake-ui contributors. MIT.
Permission notice: third_party/manga-remake-ui-MIT.txt.

No model weights or third-party inference runtimes are redistributed.
"""
from dataclasses import dataclass
import cv2
import numpy as np

UPSTREAM_COMMIT = "manga-remake-ui@65d6115"
TEXT, EFFECT, BUBBLE, PANEL = range(4)
MASK_COMPACT, MASK_STANDARD, MASK_WIDE = range(3)
MASK_COVERAGE_TEXT_ONLY, MASK_COVERAGE_PLAIN_BUBBLE = 0, 1


def grow(m, n):
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * n + 1, 2 * n + 1))
    return cv2.dilate(m.astype(np.uint8), k) > 0


def _mask_bbox(mask):
    ys, xs = np.where(mask)
    if ys.size == 0:
        return None
    return int(ys.min()), int(ys.max()) + 1, int(xs.min()), int(xs.max()) + 1


def _as_roi(item):
    if item is None:
        return None
    if isinstance(item, tuple):
        sub, bbox = item
        if bbox is None or sub is None:
            return None
        return sub, bbox
    if isinstance(item, np.ndarray):
        bbox = _mask_bbox(item)
        if bbox is None:
            return None
        y0, y1, x0, x1 = bbox
        return item[y0:y1, x0:x1], bbox
    return None


def _roi_overlap_count(sub1, b1, sub2, b2):
    if b1 is None or b2 is None:
        return 0
    y0 = max(b1[0], b2[0])
    y1 = min(b1[1], b2[1])
    x0 = max(b1[2], b2[2])
    x1 = min(b1[3], b2[3])
    if y0 >= y1 or x0 >= x1:
        return 0
    s1 = sub1[y0 - b1[0]:y1 - b1[0], x0 - b1[2]:x1 - b1[2]]
    s2 = sub2[y0 - b2[0]:y1 - b2[0], x0 - b2[2]:x1 - b2[2]]
    return int(np.count_nonzero(s1 & s2))


def _roi_to_window(sub, bbox, sl):
    wy0, wy1 = sl[0].start, sl[0].stop
    wx0, wx1 = sl[1].start, sl[1].stop
    out = np.zeros((wy1 - wy0, wx1 - wx0), dtype=bool)
    if bbox is None:
        return out
    y0, y1, x0, x1 = bbox
    iy0, iy1 = max(wy0, y0), min(wy1, y1)
    ix0, ix1 = max(wx0, x0), min(wx1, x1)
    if iy0 < iy1 and ix0 < ix1:
        out[iy0 - wy0:iy1 - wy0, ix0 - wx0:ix1 - wx0] = sub[iy0 - y0:iy1 - y0, ix0 - x0:ix1 - x0]
    return out


def _write_roi_or(canvas, sub, bbox):
    if bbox is not None:
        y0, y1, x0, x1 = bbox
        canvas[y0:y1, x0:x1] |= sub


def _bbox_slices(bbox, pad, h, w):
    if bbox is None:
        return None
    y0, y1, x0, x1 = bbox
    return slice(max(0, y0 - pad), min(h, y1 + pad)), slice(max(0, x0 - pad), min(w, x1 + pad))


def _fill_holes_sub(sub_mask):
    u8 = sub_mask.astype(np.uint8)
    contours, _ = cv2.findContours(u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return sub_mask.copy()
    solid = np.zeros_like(u8)
    cv2.drawContours(solid, contours, -1, 1, thickness=cv2.FILLED)
    return solid > 0


def _fill_holes(mask):
    h, w = mask.shape[:2]
    sl = _bbox_slices(_mask_bbox(mask), 1, h, w)
    if sl is None:
        return mask.copy()
    sub = mask[sl].astype(np.uint8)
    contours, _ = cv2.findContours(sub, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return mask.copy()
    solid = np.zeros_like(sub)
    cv2.drawContours(solid, contours, -1, 1, thickness=cv2.FILLED)
    out = mask.copy()
    out[sl] = solid > 0
    return out


def _upsample_mask_roi(m, h, w):
    mb = _mask_bbox(m > 0)
    if mb is None:
        return None
    my0, my1, mx0, mx1 = mb
    mh, mw = m.shape[:2]
    factor = mh / max(h, w)
    half = (factor - 1.0) / 2.0
    x0 = 0 if mx0 == 0 else max(0, int(np.floor((mx0 - 1.0 - half) / factor)) - 2)
    x1 = w if mx1 >= mw else min(w, int(np.ceil((mx1 - half) / factor)) + 2)
    y0 = 0 if my0 == 0 else max(0, int(np.floor((my0 - 1.0 - half) / factor)) - 2)
    y1 = h if my1 >= mh else min(h, int(np.ceil((my1 - half) / factor)) + 2)
    if x1 <= x0 or y1 <= y0:
        return None
    M_roi = np.float32([
        [factor, 0.0, x0 * factor + half],
        [0.0, factor, y0 * factor + half],
    ])
    warped = cv2.warpAffine(
        m,
        M_roi,
        (x1 - x0, y1 - y0),
        flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
        borderMode=cv2.BORDER_REPLICATE,
    )
    sub = warped > 0
    sb = _mask_bbox(sub)
    if sb is None:
        return None
    sy0, sy1, sx0, sx1 = sb
    return np.ascontiguousarray(sub[sy0:sy1, sx0:sx1]), (y0 + sy0, y0 + sy1, x0 + sx0, x0 + sx1)


def _is_duplicate_roi(sub, bbox, area, existing, areas):
    for (old_sub, old_bbox), old_area in zip(existing, areas):
        inter = _roi_overlap_count(sub, bbox, old_sub, old_bbox)
        if inter > 0 and inter > 0.72 * (area + old_area - inter):
            return True
    return False


def _postprocess_kept_masks(kept_masks, h, w):
    groups = [[] for _ in range(4)]
    group_areas = [[] for _ in range(4)]
    for k, m in kept_masks:
        # Remap only the visible part of a top-left letterboxed page via exact ROI warp.
        roi = _upsample_mask_roi(m, h, w)
        if roi is None:
            continue
        sub, bbox = roi
        area = int(np.count_nonzero(sub))
        # Text and effect fragments are combined by pixel union downstream.
        if k in (BUBBLE, PANEL) and _is_duplicate_roi(sub, bbox, area, groups[k], group_areas[k]):
            continue
        groups[k].append((sub, bbox))
        group_areas[k].append(area)
    return groups


def select_connected(mask, seed, connectivity=8):
    if not (mask.any() and seed.any()):
        return np.zeros_like(mask, dtype=bool)
    n_lbl, lbl = cv2.connectedComponents(mask.astype(np.uint8), connectivity=connectivity)
    hit = np.zeros(n_lbl, dtype=bool)
    hit[np.unique(lbl[mask & seed])] = True
    hit[0] = False
    return hit[lbl]


def roi_sub(arr, bbox):
    y0, y1, x0, x1 = bbox
    return arr if arr.shape == (y1 - y0, x1 - x0) else arr[y0:y1, x0:x1]


def roi_in_window(item, bbox, sl):
    if isinstance(item, tuple):
        return _roi_to_window(item[0], item[1], sl)
    return _roi_to_window(roi_sub(item, bbox), bbox, sl) if bbox is not None else item[sl]


MASK_THRESH = {
    'dark_ink': 110,
    'dark_ink_erode_bg': 150,
    'light_ink': 195,
    'light_ink_dilate_fg': 95,
    'strong_diff': 95,
    'wall_min3': 195,
    'wall_blur_diff': 24,
    'edge_grad': 55,
    'edge_diff': 35,
    'changed_dark': 160,
    'changed_bright': 190,
    'changed_light_bg': 90,
    'shared_dark_diff': 28,
    'bubble_wall_gray': 185,
    'paper_min_val': 210,
    'paper_med_min': 220.0,
    'paper_tol': 16.0,
    'merge_iou': 0.55,
    'nested_ratio': 0.90,
    'nested_area_mult': 6,
    'halo_white_b3': 185,
    'halo_white_delta': 40,
    'halo_white_diff': 25,
    'halo_dark_t3': 105,
    'halo_dark_delta': 45,
    'halo_dark_diff': 35,
    'box_top_min': 215,
    'box_base_max': 55,
    'box_max_area_frac': 0.025,
}

_LAST_COMPOSE_STATS = {'recovered_ink_px': 0, 'oob_plain_px': 0}


@dataclass(frozen=True)
class InkEvidence:
    base_gray: np.ndarray
    top_gray: np.ndarray
    diff: np.ndarray
    b3: np.ndarray
    t3: np.ndarray
    strong: np.ndarray
    unchanged_wall: np.ndarray
    edge_hi: np.ndarray
    valid_top: np.ndarray


@dataclass
class MaskWorkspace:
    plain_cover: np.ndarray
    non_plain_cover: np.ndarray
    room_text_cover: np.ndarray
    text: np.ndarray
    active_plain_cores: np.ndarray
    active_glyphs: np.ndarray
    active_room_indices: set


def _new_workspace(h, w):
    return MaskWorkspace(
        plain_cover=np.zeros((h, w), dtype=bool),
        non_plain_cover=np.zeros((h, w), dtype=bool),
        room_text_cover=np.zeros((h, w), dtype=bool),
        text=np.zeros((h, w), dtype=bool),
        active_plain_cores=np.zeros((h, w), dtype=bool),
        active_glyphs=np.zeros((h, w), dtype=bool),
        active_room_indices=set(),
    )


def _strong_ink_mask(base_gray, top_gray):
    diff = cv2.absdiff(base_gray, top_gray)
    k3 = np.ones((3, 3), np.uint8)
    di, er_bg = MASK_THRESH['dark_ink'], MASK_THRESH['dark_ink_erode_bg']
    li, dl_fg = MASK_THRESH['light_ink'], MASK_THRESH['light_ink_dilate_fg']
    dark_ink = ((base_gray < di) & (cv2.erode(top_gray, k3) > er_bg)) | (
        (top_gray < di) & (cv2.erode(base_gray, k3) > er_bg)
    )
    light_ink = ((base_gray > li) & (cv2.dilate(top_gray, k3) < dl_fg)) | (
        (top_gray > li) & (cv2.dilate(base_gray, k3) < dl_fg)
    )
    return diff, (dark_ink | light_ink) & (diff > MASK_THRESH['strong_diff'])


def _compute_unchanged_wall(base_gray, top_gray, b3=None, t3=None):
    k3 = np.ones((3, 3), np.uint8)
    if b3 is None:
        b3 = cv2.blur(base_gray, (3, 3)).astype(np.int16)
    if t3 is None:
        t3 = cv2.blur(top_gray, (3, 3)).astype(np.int16)
    b_min3 = cv2.erode(base_gray, k3)
    t_min3 = cv2.erode(top_gray, k3)
    wm = MASK_THRESH['wall_min3']
    return (b_min3 < wm) & (t_min3 < wm) & (np.abs(b3 - t3) < MASK_THRESH['wall_blur_diff'])


def build_ink_evidence(base_gray, top_gray, valid_top):
    diff, strong = _strong_ink_mask(base_gray, top_gray)
    strong &= valid_top
    b3 = cv2.blur(base_gray, (3, 3)).astype(np.int16)
    t3 = cv2.blur(top_gray, (3, 3)).astype(np.int16)
    unchanged_wall = _compute_unchanged_wall(base_gray, top_gray, b3=b3, t3=t3)
    edge = cv2.morphologyEx(base_gray, cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8))
    edge_hi = (edge > MASK_THRESH['edge_grad']) & (diff > MASK_THRESH['edge_diff']) & valid_top
    return InkEvidence(
        base_gray=base_gray,
        top_gray=top_gray,
        diff=diff,
        b3=b3,
        t3=t3,
        strong=strong,
        unchanged_wall=unchanged_wall,
        edge_hi=edge_hi,
        valid_top=valid_top,
    )


def _merge_bubble_into(merged, sub, bb, ba):
    iou = MASK_THRESH['merge_iou']
    for entry in merged:
        inter = _roi_overlap_count(sub, bb, entry[0], entry[1])
        if inter == 0 or inter < iou * (ba + entry[2] - inter):
            continue
        eb = entry[1]
        ny0, ny1 = min(bb[0], eb[0]), max(bb[1], eb[1])
        nx0, nx1 = min(bb[2], eb[2]), max(bb[3], eb[3])
        comb = np.zeros((ny1 - ny0, nx1 - nx0), dtype=bool)
        comb[eb[0] - ny0:eb[1] - ny0, eb[2] - nx0:eb[3] - nx0] |= entry[0]
        comb[bb[0] - ny0:bb[1] - ny0, bb[2] - nx0:bb[3] - nx0] |= sub
        comb = _fill_holes_sub(comb)
        entry[0], entry[1], entry[2] = comb, (ny0, ny1, nx0, nx1), int(np.count_nonzero(comb))
        return True
    return False


def _solidify_and_merge_bubbles_roi(raw_bubbles, top_bubbles, h, w):
    items = []
    for raw_b in raw_bubbles + top_bubbles:
        roi = _as_roi(raw_b)
        if roi is None:
            continue
        sub = _fill_holes_sub(roi[0])
        items.append([sub, roi[1], int(np.count_nonzero(sub))])
    if not items:
        return []
    merged = []
    for sub, bb, ba in items:
        if not _merge_bubble_into(merged, sub, bb, ba):
            merged.append([sub, bb, ba])
    mult, ratio = MASK_THRESH['nested_area_mult'], MASK_THRESH['nested_ratio']
    return [
        (sub, bb) for i, (sub, bb, ba) in enumerate(merged)
        if not any(
            i != j and merged[j][2] > ba * mult and _roi_overlap_count(sub, bb, merged[j][0], merged[j][1]) >= ba * ratio
            for j in range(len(merged))
        )
    ]


def _solidify_and_merge_bubbles(raw_bubbles, top_bubbles):
    shape = next((b.shape[:2] for b in raw_bubbles + top_bubbles if b is not None), (0, 0))
    out = []
    for sub, bb in _solidify_and_merge_bubbles_roi(raw_bubbles, top_bubbles, shape[0], shape[1]):
        full = np.zeros(shape, dtype=bool)
        _write_roi_or(full, sub, bb)
        out.append((full, bb))
    return out


def _split_touching_bubble(bubble, bbox, sub_cores, h=None, w=None):
    if len(sub_cores) == 1:
        return [(bubble, bbox)]
    if h is None or w is None:
        h, w = bubble.shape[:2]
    sl = _bbox_slices(bbox, 1, h, w)
    if sl is None:
        return [(bubble, bbox)] * len(sub_cores)
    wy0, wx0 = sl[0].start, sl[1].start
    sub_b = _roi_to_window(roi_sub(bubble, bbox), bbox, sl)
    dists = np.stack([
        cv2.distanceTransform((~roi_in_window(c, None, sl)).astype(np.uint8), cv2.DIST_L2, 3)
        for c in sub_cores
    ], axis=0)
    nearest = np.argmin(dists, axis=0)
    parents = []
    for idx in range(len(sub_cores)):
        p_win = sub_b & (nearest == idx)
        pb = _mask_bbox(p_win)
        if pb is None:
            parents.append((np.zeros((0, 0), dtype=bool), None))
        else:
            py0, py1, px0, px1 = pb
            parents.append((
                np.ascontiguousarray(p_win[py0:py1, px0:px1]),
                (wy0 + py0, wy0 + py1, wx0 + px0, wx0 + px1),
            ))
    return parents


def _extract_bubble_rooms(bubbles, r, h=None, w=None):
    if not bubbles:
        return [], []
    rooms, room_parents = [], []
    r_small = max(1, r // 2)
    for bubble, bbox in bubbles:
        if bbox is None:
            continue
        ch, cw = (bubble.shape[:2] if (h is None or w is None) else (h, w))
        bubble_sub = roi_sub(bubble, bbox)
        sl = _bbox_slices(bbox, r + 1, ch, cw)
        if sl is None:
            continue
        wy0, wx0 = sl[0].start, sl[1].start
        b_win = _roi_to_window(bubble_sub, bbox, sl)
        sub_cores = []
        for rad, min_area in ((r, r * r * 8), (r_small, max(24, r_small * r_small * 6))):
            core_s = ~grow(~b_win, rad)
            _, labels, stats, _ = cv2.connectedComponentsWithStats(core_s.astype(np.uint8))
            sub_cores = [
                (
                    np.ascontiguousarray(labels[int(s[1]):int(s[1]) + int(s[3]), int(s[0]):int(s[0]) + int(s[2])] == j),
                    (wy0 + int(s[1]), wy0 + int(s[1]) + int(s[3]), wx0 + int(s[0]), wx0 + int(s[0]) + int(s[2])),
                )
                for j, s in enumerate(stats[1:], 1) if s[4] >= min_area
            ]
            if sub_cores:
                break
        if not sub_cores:
            continue
        rooms.extend(sub_cores)
        room_parents.extend(_split_touching_bubble(bubble_sub, bbox, sub_cores, ch, cw))
    return rooms, room_parents


def _is_plain_paper_room(core, parent_bbox, top_gray, base_gray):
    h, w = base_gray.shape[:2]
    sl = _bbox_slices(parent_bbox, 2, h, w)
    if sl is None:
        return False
    c_s = roi_in_window(core, None, sl)
    tg_s, bg_s = top_gray[sl], base_gray[sl]
    vals = tg_s[c_s]
    if vals.size < 16 or float(np.mean(vals >= MASK_THRESH['paper_min_val'])) < 0.42:
        return False
    ink_halo = grow(tg_s < 150, 2)
    paper = tg_s[c_s & (~ink_halo)]
    if paper.size < 16:
        paper = vals[vals >= 180]
    if paper.size < 16:
        return False
    med = float(np.median(paper))
    if med < MASK_THRESH['paper_med_min'] or float(np.mean(np.abs(paper.astype(np.float32) - med) <= MASK_THRESH['paper_tol'])) < 0.88:
        return False
    diff_s = cv2.absdiff(bg_s, tg_s)
    di = MASK_THRESH['dark_ink']
    shared_dark = c_s & (bg_s < di) & (tg_s < di) & (diff_s < MASK_THRESH['shared_dark_diff'])
    solid_art = cv2.erode(shared_dark.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
    return int(np.count_nonzero(solid_art)) < max(16, int(vals.size * 0.02))


def _expand_plain_room(core, parent, parent_bbox, base_gray, top_gray, r):
    h, w = base_gray.shape[:2]
    sl = _bbox_slices(parent_bbox, r + 6, h, w)
    if sl is None:
        return _as_roi(core)
    c_s = roi_in_window(core, None, sl)
    p_s = roi_in_window(parent, parent_bbox, sl)
    bg_s, tg_s = base_gray[sl], top_gray[sl]
    close_r = r + 2
    close_k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * close_r + 1, 2 * close_r + 1))
    closed_p = cv2.morphologyEx(p_s.astype(np.uint8), cv2.MORPH_CLOSE, close_k) > 0
    wall = cv2.morphologyEx((tg_s < MASK_THRESH['bubble_wall_gray']).astype(np.uint8), cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8)) > 0
    passable = closed_p & (~wall) & (tg_s >= 200)
    seed = c_s & passable
    if not seed.any():
        return _as_roi(core)
    expanded = _fill_holes(select_connected(passable, seed, connectivity=4)) | c_s
    bg_erode3 = cv2.erode(bg_s, np.ones((3, 3), np.uint8))
    cn_only = closed_p & (tg_s < 165) & (bg_erode3 > 175)
    expanded |= select_connected(cn_only, grow(expanded, 1), connectivity=8)
    jp_inner = closed_p & (bg_s < 155) & (tg_s >= 200)
    expanded |= select_connected(jp_inner, grow(expanded, 1), connectivity=8)
    return expanded, (sl[0].start, sl[0].stop, sl[1].start, sl[1].stop)


def _trace_protruding_ink(protruding, base_gray, top_gray, r):
    h, w = base_gray.shape[:2]
    roi = _as_roi(protruding)
    if roi is None:
        return None
    p_sub, p_bbox = roi
    sl = _bbox_slices(p_bbox, r + 4, h, w)
    if sl is None:
        return None
    p_s = _roi_to_window(p_sub, p_bbox, sl)
    bg_s, tg_s = base_gray[sl], top_gray[sl]
    k3 = np.ones((3, 3), np.uint8)
    window = grow(p_s, r + 1)
    changed_ink = window & (
        ((bg_s < 150) & (cv2.erode(tg_s, k3) > 175)) | ((tg_s < 150) & (cv2.erode(bg_s, k3) > 175))
    )
    seed = grow(p_s, 2) & changed_ink
    if not seed.any():
        return None
    traced = grow(select_connected(changed_ink, seed, connectivity=8), 2) & window
    return traced, (sl[0].start, sl[0].stop, sl[1].start, sl[1].stop)


def _find_owner_room(region, reg_bbox, room_parents):
    if not room_parents or reg_bbox is None:
        return None, 0
    reg_sub = roi_sub(region, reg_bbox)
    best_idx, best_ov = None, 0
    for idx, (parent, p_bbox) in enumerate(room_parents):
        if p_bbox is None:
            continue
        ov = _roi_overlap_count(reg_sub, reg_bbox, roi_sub(parent, p_bbox), p_bbox)
        if ov > best_ov:
            best_idx, best_ov = idx, ov
    return best_idx, best_ov


def _context_agrees_with_shift(bbox, dx, dy, base_gray, top_gray, ring=36):
    y0, y1, x0, x1 = bbox
    h, w = base_gray.shape[:2]
    by0, by1 = max(max(0, y0 - ring), -dy), min(min(h, y1 + ring), h - dy)
    bx0, bx1 = max(max(0, x0 - ring), -dx), min(min(w, x1 + ring), w - dx)
    if by1 <= by0 or bx1 <= bx0:
        return True
    ctx = np.ones((by1 - by0, bx1 - bx0), dtype=bool)
    ey0, ey1 = max(by0, y0 - 4) - by0, min(by1, y1 + 4) - by0
    ex0, ex1 = max(bx0, x0 - 4) - bx0, min(bx1, x1 + 4) - bx0
    if ey0 < ey1 and ex0 < ex1:
        ctx[ey0:ey1, ex0:ex1] = False
    b_ctx = base_gray[by0:by1, bx0:bx1]
    tex = ctx & (cv2.morphologyEx(b_ctx, cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8)) > 20)
    if int(np.count_nonzero(tex)) < 32:
        return True
    t0 = top_gray[by0:by1, bx0:bx1]
    t1 = top_gray[by0 + dy:by1 + dy, bx0 + dx:bx1 + dx]
    d0 = np.abs(b_ctx.astype(np.int16) - t0.astype(np.int16))[tex]
    d1 = np.abs(b_ctx.astype(np.int16) - t1.astype(np.int16))[tex]
    return float(d1.mean()) <= float(d0.mean()) * 1.10 + 2.0


def _is_shifted_unchanged_art(mask_sub, bbox, base_gray, top_gray, strong_zero, pad=12):
    y0, y1, x0, x1 = bbox
    bh, bw = y1 - y0, x1 - x0
    h, w = base_gray.shape[:2]
    if bh < 8 or bw < 8 or bh * bw > int(h * w * 0.25):
        return False
    sy0, sy1 = max(0, y0 - pad), min(h, y1 + pad)
    sx0, sx1 = max(0, x0 - pad), min(w, x1 + pad)
    b_tpl = base_gray[y0:y1, x0:x1]
    t_win = top_gray[sy0:sy1, sx0:sx1]
    if t_win.shape[0] < bh or t_win.shape[1] < bw or float(b_tpl.std()) < 8.0:
        return False
    _, ncc, _, loc = cv2.minMaxLoc(cv2.matchTemplate(t_win, b_tpl, cv2.TM_CCOEFF_NORMED))
    dx, dy = (sx0 + loc[0]) - x0, (sy0 + loc[1]) - y0
    if ncc < 0.80 or float(np.hypot(dx, dy)) < 2.0:
        return False
    t_zero = top_gray[y0:y1, x0:x1]
    t_best = t_win[loc[1]:loc[1] + bh, loc[0]:loc[0] + bw]
    mae0 = float(np.mean(np.abs(b_tpl.astype(np.int16) - t_zero.astype(np.int16))[mask_sub]))
    mae1 = float(np.mean(np.abs(b_tpl.astype(np.int16) - t_best.astype(np.int16))[mask_sub]))
    if mae0 <= 1.0 or mae1 >= mae0 * 0.72:
        return False
    _, st_best = _strong_ink_mask(b_tpl, t_best)
    if int(np.count_nonzero(st_best & mask_sub)) > strong_zero * 0.30:
        return False
    return _context_agrees_with_shift(bbox, dx, dy, base_gray, top_gray)


def _is_contrast_only_unchanged(bbox, base_gray, top_gray, pad=3):
    y0, y1, x0, x1 = bbox
    bh, bw = y1 - y0, x1 - x0
    h, w = base_gray.shape[:2]
    if bh < 8 or bw < 8 or bh * bw > int(h * w * 0.25):
        return False
    sy0, sy1 = max(0, y0 - pad), min(h, y1 + pad)
    sx0, sx1 = max(0, x0 - pad), min(w, x1 + pad)
    bp, tw = base_gray[y0:y1, x0:x1], top_gray[sy0:sy1, sx0:sx1]
    if tw.shape[0] < bh or tw.shape[1] < bw or float(bp.std()) < 12.0 or float(tw.std()) < 12.0:
        return False
    _, ncc, _, loc = cv2.minMaxLoc(cv2.matchTemplate(tw, bp, cv2.TM_CCOEFF_NORMED))
    if ncc < 0.78:
        return False
    tp = tw[loc[1]:loc[1] + bh, loc[0]:loc[0] + bw]
    bs, ts = cv2.GaussianBlur(bp, (3, 3), 0.9), cv2.GaussianBlur(tp, (3, 3), 0.9)
    ax, ay = cv2.Sobel(bs, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(bs, cv2.CV_32F, 0, 1, ksize=3)
    bx, by = cv2.Sobel(ts, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(ts, cv2.CV_32F, 0, 1, ksize=3)
    dot = float(np.sum(ax * bx + ay * by, dtype=np.float64))
    na = float(np.sum(ax * ax + ay * ay, dtype=np.float64))
    nb = float(np.sum(bx * bx + by * by, dtype=np.float64))
    return (dot / (float(np.sqrt(na * nb)) + 1e-6)) >= 0.72


def _rescue_changed_prior_subclusters(sub_comp, comp_bbox, strong, base_gray, top_gray, r):
    y0, y1, x0, x1 = comp_bbox
    strong_sub = strong[y0:y1, x0:x1]
    cand = sub_comp & grow(strong_sub, r + 2)
    rescued = np.zeros_like(sub_comp)
    if not cand.any():
        return rescued
    h, w = strong.shape[:2]
    n_lbl, lbl, stats, _ = cv2.connectedComponentsWithStats(cand.astype(np.uint8), connectivity=8)
    for j in range(1, n_lbl):
        sub_area = int(stats[j, cv2.CC_STAT_AREA])
        if sub_area < 48:
            continue
        sx, sy, sw, sh = (int(stats[j, k]) for k in (cv2.CC_STAT_LEFT, cv2.CC_STAT_TOP, cv2.CC_STAT_WIDTH, cv2.CC_STAT_HEIGHT))
        m = lbl[sy:sy + sh, sx:sx + sw] == j
        s_cnt = int(np.count_nonzero(strong_sub[sy:sy + sh, sx:sx + sw] & m))
        if s_cnt < max(16, sub_area * 0.08):
            continue
        gb = (y0 + sy, y0 + sy + sh, x0 + sx, x0 + sx + sw)
        if _is_contrast_only_unchanged(gb, base_gray, top_gray):
            continue
        sl = _bbox_slices(gb, r, h, w)
        sl_bbox = (sl[0].start, sl[0].stop, sl[1].start, sl[1].stop)
        if _is_shifted_unchanged_art(grow(_roi_to_window(m, gb, sl), r), sl_bbox, base_gray, top_gray, s_cnt):
            continue
        rescued[sy:sy + sh, sx:sx + sw] |= m
    return rescued


def _eval_prior_component(sub_comp, comp_bbox, area, room_parents, strong, base_gray, top_gray, active_room_indices, r):
    h, w = strong.shape[:2]
    sl = _bbox_slices(comp_bbox, r, h, w)
    near_s = grow(_roi_to_window(sub_comp, comp_bbox, sl), r)
    strong_cnt = int(np.count_nonzero(strong[sl] & near_s))
    if strong_cnt < max(3, area * 0.012):
        return _rescue_changed_prior_subclusters(sub_comp, comp_bbox, strong, base_gray, top_gray, r) if (area >= 2000 and strong_cnt >= 48) else None
    best_idx, best_ov = _find_owner_room(sub_comp, comp_bbox, room_parents)
    if best_idx is not None and best_ov >= 0.35 * area:
        active_room_indices.add(best_idx)
        return None
    sl_bbox = (sl[0].start, sl[0].stop, sl[1].start, sl[1].stop)
    if _is_shifted_unchanged_art(near_s, sl_bbox, base_gray, top_gray, strong_cnt):
        return None
    if _is_contrast_only_unchanged(comp_bbox, base_gray, top_gray):
        return _rescue_changed_prior_subclusters(sub_comp, comp_bbox, strong, base_gray, top_gray, r) if (area >= 2000 and strong_cnt >= 48) else None
    return sub_comp


def _collect_changed_prior(prior, room_parents, active_bubble_union, strong, base_gray, top_gray, active_room_indices, r, unchanged_wall=None):
    h, w = strong.shape[:2]
    prior_bin = (prior >= 128) & (~active_bubble_union)
    recovered_out = np.zeros((h, w), dtype=bool)
    if not prior_bin.any():
        return np.zeros((h, w), dtype=bool), recovered_out
    n_lbl, labels, stats, _ = cv2.connectedComponentsWithStats(prior_bin.astype(np.uint8), connectivity=8)
    for i in range(1, n_lbl):
        area = int(stats[i, cv2.CC_STAT_AREA])
        if area < 24:
            continue
        x, y, rw, rh = (int(stats[i, k]) for k in (cv2.CC_STAT_LEFT, cv2.CC_STAT_TOP, cv2.CC_STAT_WIDTH, cv2.CC_STAT_HEIGHT))
        sub_comp = labels[y:y + rh, x:x + rw] == i
        keep = _eval_prior_component(sub_comp, (y, y + rh, x, x + rw), area, room_parents, strong, base_gray, top_gray, active_room_indices, r)
        if keep is not None:
            recovered_out[y:y + rh, x:x + rw] |= keep
    if not recovered_out.any():
        return np.zeros((h, w), dtype=bool), recovered_out
    grown = _grow_clip_wall(recovered_out, r + 1, unchanged_wall, strong) if unchanged_wall is not None else grow(recovered_out, r + 1)
    prior_pad = (grown & (~active_bubble_union)) | (grown & active_bubble_union & grow(strong, 2))
    return prior_pad, recovered_out


def _scan_oob_side(tw, ba, pad):
    cross_len, axis_len = tw.shape
    edge_w = min(3, axis_len)
    if edge_w == 0 or float(tw[:, :edge_w].mean()) < 0.96 or float(ba[:, :edge_w].mean()) < 0.05:
        return None
    all_w = tw.all(axis=1)
    depths = np.where(all_w, axis_len, np.argmin(tw, axis=1))
    finite = depths[~all_w]
    if finite.size < max(16, int(cross_len * 0.15)):
        return None
    rough = int(np.percentile(finite, 20))
    if rough < 4 or float(ba[:, :rough].mean()) < 0.08:
        return None
    probe_w = min(axis_len, max(rough + 8, int(rough * 1.25)))
    art_rows = ba[:, :probe_w].any(axis=1)
    max_d = min(axis_len, max(rough * 2 + 24, rough + 80))
    anchors = (~all_w) & art_rows & (depths >= max(2, rough // 2)) & (depths <= max_d)
    if int(anchors.sum()) < max(16, int(cross_len * 0.10)):
        return None
    ys, ds = np.where(anchors)[0].astype(np.float64), depths[anchors].astype(np.float64)
    keep = ds <= (np.percentile(ds, 65) + 4.0)
    ys_k, ds_k = (ys[keep], ds[keep]) if int(keep.sum()) >= 8 else (ys, ds)
    a, b = _fit_oob_line(ys_k, ds_k, cross_len)
    inl = np.abs(ds - (a * ys + b)) <= 3.0
    if int(inl.sum()) >= 8:
        a, b = _fit_oob_line(ys[inl], ds[inl], cross_len)
    cut = np.ceil(a * np.arange(cross_len, dtype=np.float64) + b + pad).astype(np.int32)
    return np.clip(np.minimum(cut, depths + pad), 0, axis_len)


def _fit_oob_line(ys, ds, cross_len):
    if ys.max() - ys.min() > cross_len * 0.2:
        slope, intercept = np.polyfit(ys, ds, 1)
        if abs(slope) <= 0.10:
            return float(slope), float(intercept)
    return 0.0, float(np.median(ds))


def _detect_oob_border(base_gray, top_gray, pad=1):
    h, w = top_gray.shape
    oob = np.zeros((h, w), dtype=bool)
    tw, ba = top_gray >= 252, base_gray < 230
    xs, ys = np.arange(w)[None, :], np.arange(h)[:, None]
    left = _scan_oob_side(tw, ba, pad)
    if left is not None:
        oob |= xs < left[:, None]
    right = _scan_oob_side(tw[:, ::-1], ba[:, ::-1], pad)
    if right is not None:
        oob |= xs >= (w - right[:, None])
    top = _scan_oob_side(tw.T, ba.T, pad)
    if top is not None:
        oob |= ys < top[None, :]
    bottom = _scan_oob_side(tw[::-1, :].T, ba[::-1, :].T, pad)
    if bottom is not None:
        oob |= ys >= (h - bottom[None, :])
    return oob


def _prune_zero_strong_fragments(active_mask, plain_cover, strong):
    outside = active_mask & (~plain_cover)
    if not outside.any():
        return active_mask
    n_lbl, labels, stats, _ = cv2.connectedComponentsWithStats(outside.astype(np.uint8), connectivity=8)
    pruned = active_mask.copy()
    for i in range(1, n_lbl):
        x, y, rw, rh = (int(stats[i, k]) for k in (cv2.CC_STAT_LEFT, cv2.CC_STAT_TOP, cv2.CC_STAT_WIDTH, cv2.CC_STAT_HEIGHT))
        sub = labels[y:y + rh, x:x + rw] == i
        if not np.any(strong[y:y + rh, x:x + rw] & sub):
            pruned[y:y + rh, x:x + rw][sub] = False
    return pruned


def _absorb_white_box_on_black(non_plain_cover, plain_cover, b3, t3, valid_top, box_r):
    h, w = b3.shape[:2]
    box_ring = grow(non_plain_cover, box_r) & (~plain_cover) & valid_top
    if not box_ring.any():
        return non_plain_cover
    box_cand = box_ring & (t3 > MASK_THRESH['box_top_min']) & (b3 < MASK_THRESH['box_base_max'])
    if not box_cand.any():
        return non_plain_cover
    seed = box_cand & grow(non_plain_cover, 2)
    if not seed.any():
        return non_plain_cover
    n_lbl, lbl, stats, _ = cv2.connectedComponentsWithStats(box_cand.astype(np.uint8), connectivity=8)
    max_area = int(h * w * MASK_THRESH['box_max_area_frac'])
    hit = np.zeros(n_lbl, dtype=bool)
    for cid in np.unique(lbl[seed]):
        if cid > 0 and int(stats[cid, cv2.CC_STAT_AREA]) <= max_area:
            hit[cid] = True
    return non_plain_cover | (grow(hit[lbl], 2) & box_ring) if hit.any() else non_plain_cover


def _absorb_ring_cc(cover, ring, cand, diff, min_diff):
    if not cand.any():
        return cover
    hit = select_connected(cand, grow(cover, 1), connectivity=8)
    return cover | (grow(hit, 1) & ring & (diff > min_diff))


def _absorb_white_halo_rim(non_plain_cover, plain_cover, base_gray, top_gray, valid_top, diff, halo_r=3, box_r=24, b3=None, t3=None):
    if not non_plain_cover.any():
        return non_plain_cover
    if b3 is None:
        b3 = cv2.blur(base_gray, (3, 3)).astype(np.int16)
    if t3 is None:
        t3 = cv2.blur(top_gray, (3, 3)).astype(np.int16)
    ring = grow(non_plain_cover, halo_r) & (~non_plain_cover) & (~plain_cover) & valid_top
    if ring.any():
        wb, wd = MASK_THRESH['halo_white_b3'], MASK_THRESH['halo_white_delta']
        dt, dd = MASK_THRESH['halo_dark_t3'], MASK_THRESH['halo_dark_delta']
        white_cand = ring & (((b3 > wb) & ((b3 - t3) > wd)) | ((t3 > wb) & ((t3 - b3) > wd)))
        dark_cand = ring & (((t3 < dt) & ((b3 - t3) > dd)) | ((b3 < dt) & ((t3 - b3) > dd)))
        non_plain_cover = _absorb_ring_cc(non_plain_cover, ring, white_cand, diff, MASK_THRESH['halo_white_diff'])
        non_plain_cover = _absorb_ring_cc(non_plain_cover, ring, dark_cand, diff, MASK_THRESH['halo_dark_diff'])
    return _absorb_white_box_on_black(non_plain_cover, plain_cover, b3, t3, valid_top, box_r)


def _grow_clip_wall(seed_s, rad, wall_s, strong_s):
    grown = grow(seed_s, rad)
    blocked = wall_s & (~grow(strong_s, 2))
    return seed_s | ((grown & (~seed_s)) & (~blocked))


def _room_changed_text_cover(exp_sub, exp_bbox, base_gray, top_gray, diff, strong, r):
    y0, y1, x0, x1 = exp_bbox
    bg_s, tg_s = base_gray[y0:y1, x0:x1], top_gray[y0:y1, x0:x1]
    diff_s, strong_s = diff[y0:y1, x0:x1], strong[y0:y1, x0:x1]
    b_vals, t_vals = bg_s[exp_sub], tg_s[exp_sub]
    if b_vals.size == 0:
        return np.zeros_like(exp_sub)
    b_bright, t_bright = b_vals[b_vals >= 180], t_vals[t_vals >= 180]
    b_med = float(np.median(b_bright)) if b_bright.size >= 16 else float(np.percentile(b_vals, 85))
    t_med = float(np.median(t_bright)) if t_bright.size >= 16 else float(np.percentile(t_vals, 85))
    b_ink = bg_s < min(215, int(b_med) - 24)
    t_ink = tg_s < min(215, int(t_med) - 24)
    changed = exp_sub & ((b_ink & (~t_ink)) | (t_ink & (~b_ink)) | (b_ink & t_ink & (diff_s > 35)) | strong_s)
    inner = exp_sub & (~grow(~exp_sub, min(6, max(4, r + 1))))
    if inner.any():
        k7 = np.ones((7, 7), np.uint8)
        shifted_rim = (~inner) & (cv2.erode(bg_s, k7) < 165) & (cv2.erode(tg_s, k7) < 165)
        changed = select_connected(changed & (~shifted_rim), inner, connectivity=8)
    return grow(changed, max(2, r)) & exp_sub if changed.any() else changed


def _filter_recovered_components(cand, base_gray, top_gray):
    h, w = base_gray.shape[:2]
    n_k, k_lbl, k_stats, _ = cv2.connectedComponentsWithStats(cand.astype(np.uint8), connectivity=8)
    recovered = np.zeros((h, w), dtype=bool)
    for i in range(1, n_k):
        area = int(k_stats[i, cv2.CC_STAT_AREA])
        if area < 12:
            continue
        x, y, rw, rh = (int(k_stats[i, k]) for k in (cv2.CC_STAT_LEFT, cv2.CC_STAT_TOP, cv2.CC_STAT_WIDTH, cv2.CC_STAT_HEIGHT))
        sub = k_lbl[y:y + rh, x:x + rw] == i
        if area >= 64 and _is_shifted_unchanged_art(sub, (y, y + rh, x, x + rw), base_gray, top_gray, area):
            continue
        recovered[y:y + rh, x:x + rw] |= sub
    return recovered


def _trace_local_changed_ink(non_plain_cover, plain_cover, base_gray, top_gray, valid_top, unchanged_wall, r):
    seed = non_plain_cover & (~plain_cover) & valid_top
    if not seed.any():
        return non_plain_cover, 0
    k5 = np.ones((5, 5), np.uint8)
    b_min5, t_min5 = cv2.erode(base_gray, k5), cv2.erode(top_gray, k5)
    b_max5, t_max5 = cv2.dilate(base_gray, k5), cv2.dilate(top_gray, k5)
    cd, cb, cl = MASK_THRESH['changed_dark'], MASK_THRESH['changed_bright'], MASK_THRESH['changed_light_bg']
    dark_changed = ((base_gray < cd) & (t_min5 > cb)) | ((top_gray < cd) & (b_min5 > cb))
    light_changed = ((base_gray > cb) & (t_max5 < cl)) | ((top_gray > cb) & (b_max5 < cl))
    changed_ink = (dark_changed | light_changed) & valid_top & (~plain_cover)
    if not changed_ink.any():
        return non_plain_cover, 0
    dist = cv2.distanceTransform((~seed).astype(np.uint8), cv2.DIST_L2, 3)
    corridor = (dist <= float(min(64, max(28, r * 9)))) & valid_top & (~plain_cover) & ((~unchanged_wall) | seed | changed_ink)
    cand_dark = select_connected(corridor, seed, connectivity=4) & dark_changed & (~non_plain_cover) & valid_top
    dark_seed = seed & ((b_max5 < cl) | (t_max5 < cl))
    if dark_seed.any() and light_changed.any():
        d_dark = cv2.distanceTransform((~dark_seed).astype(np.uint8), cv2.DIST_L2, 3)
        cand_light = (d_dark <= float(max(16, r * 4))) & light_changed & (~non_plain_cover) & valid_top
    else:
        cand_light = np.zeros_like(cand_dark)
    if not (cand_dark.any() or cand_light.any()):
        return non_plain_cover, 0
    rec_dark = _filter_recovered_components(cand_dark, base_gray, top_gray) if cand_dark.any() else cand_dark
    rec_light = _filter_recovered_components(cand_light, base_gray, top_gray) if cand_light.any() else cand_light
    if not (rec_dark.any() or rec_light.any()):
        return non_plain_cover, 0
    grown_dark = (grow(rec_dark, max(2, r)) & (~unchanged_wall) & valid_top) if rec_dark.any() else rec_dark
    grown_light = (grow(rec_light, 2) & valid_top) if rec_light.any() else rec_light
    added = (rec_dark | grown_dark | rec_light | grown_light) & (~non_plain_cover)
    return non_plain_cover | added, int(np.count_nonzero(added))


def _extend_oob_plain_bubbles(active_plain_cores, rooms, room_parents, base_gray, valid_top, r, mask_coverage=MASK_COVERAGE_TEXT_ONLY):
    h, w = base_gray.shape[:2]
    oob = ~valid_top
    oob_ext = np.zeros((h, w), dtype=bool)
    wall_g = MASK_THRESH['bubble_wall_gray']
    for _core, (parent, p_bbox) in zip(rooms, room_parents):
        if p_bbox is None:
            continue
        y0, y1, x0, x1 = p_bbox
        p_sub = roi_sub(parent, p_bbox)
        if not (np.any(active_plain_cores[y0:y1, x0:x1] & p_sub) and np.any(oob[y0:y1, x0:x1] & p_sub)):
            continue
        sl = _bbox_slices(p_bbox, r + 4, h, w)
        p_s, oob_s, bg_s = _roi_to_window(p_sub, p_bbox, sl), oob[sl], base_gray[sl]
        ap_s = active_plain_cores[sl] & valid_top[sl]
        dark = bg_s < wall_g
        bubble_wall = select_connected(dark, grow(~p_s, 2), connectivity=8)
        passable = p_s & (~bubble_wall) & (ap_s | oob_s)
        seed = passable & ap_s
        if not seed.any():
            continue
        added = select_connected(passable, seed, connectivity=4) & oob_s & (~grow(bubble_wall, 1))
        if int(np.count_nonzero(added & (bg_s < 165))) >= 8:
            oob_ext[sl] |= (grow(added & (bg_s < wall_g), max(2, r)) & added) if mask_coverage == MASK_COVERAGE_TEXT_ONLY else added
    return oob_ext


def _apply_active_rooms(ws, rooms, room_parents, ev, prior, r, mask_coverage=MASK_COVERAGE_TEXT_ONLY):
    h, w = ev.base_gray.shape[:2]
    for idx in ws.active_room_indices:
        core = rooms[idx]
        parent, p_bbox = room_parents[idx]
        if _is_plain_paper_room(core, p_bbox, ev.top_gray, ev.base_gray):
            exp_roi = _expand_plain_room(core, parent, p_bbox, ev.base_gray, ev.top_gray, r)
            if isinstance(core, tuple):
                _write_roi_or(ws.active_plain_cores, core[0], core[1])
            else:
                ws.active_plain_cores |= core
            if exp_roi is None:
                continue
            if mask_coverage == MASK_COVERAGE_PLAIN_BUBBLE:
                _write_roi_or(ws.plain_cover, exp_roi[0], exp_roi[1])
                _write_roi_or(ws.text, exp_roi[0], exp_roi[1])
            else:
                tc = _room_changed_text_cover(exp_roi[0], exp_roi[1], ev.base_gray, ev.top_gray, ev.diff, ev.strong, r)
                _write_roi_or(ws.non_plain_cover, tc, exp_roi[1])
                _write_roi_or(ws.text, tc, exp_roi[1])
                _write_roi_or(ws.room_text_cover, tc, exp_roi[1])
            continue
        sl = _bbox_slices(p_bbox, r, h, w)
        core_s, parent_s = roi_in_window(core, None, sl), roi_in_window(parent, p_bbox, sl)
        base_s, top_s = ev.base_gray[sl], ev.top_gray[sl]
        low_s, high_s = np.minimum(base_s, top_s), np.maximum(base_s, top_s)
        rc_s = core_s & ((ev.diff[sl] > 18) | ((low_s < 225) & (high_s > 200)))
        # 灰纸排除（吸收 manga-remake-ui d3af01d）：双亮度测试在灰纸上重叠，
        # 均匀纸面漂移不算变更，要求扣除房间中位漂移后的真实局部变化。
        gray_s = core_s & (low_s > 200) & (low_s < MASK_THRESH['paper_med_min'])
        if gray_s.any():
            delta_s = base_s.astype(np.int16) - top_s
            drift = np.median(delta_s[core_s])
            rc_s[gray_s] = (ev.diff[sl][gray_s] > 18) & (np.abs(delta_s[gray_s] - drift) > MASK_THRESH['paper_tol'])
        rim_s = grow(parent_s, r) & (~core_s) & (prior[sl] >= 128) & ((ev.diff[sl] > 35) | ev.strong[sl])
        rim_grow = grow(rim_s, r) if rim_s.any() else rim_s
        ws.non_plain_cover[sl] |= (grow(rc_s, max(2, r // 2 + 1)) & core_s) | rim_grow
        ws.text[sl] |= core_s | rim_grow


def _add_inside_glyph_cover(owner_idx, glyph_s, outline_s, sl, rooms, room_parents, ev, r, non_plain_cover):
    parent_sub, parent_bbox = room_parents[owner_idx]
    core_s = roi_in_window(rooms[owner_idx], None, sl)
    non_plain_cover[sl] |= grow(glyph_s | outline_s, r + 1) & (core_s | glyph_s)
    prot_s = glyph_s & (~roi_in_window(parent_sub, parent_bbox, sl))
    pb = _mask_bbox(prot_s) if prot_s.any() else None
    if pb is None:
        return
    wy0, wx0 = sl[0].start, sl[1].start
    traced_roi = _trace_protruding_ink(
        (prot_s[pb[0]:pb[1], pb[2]:pb[3]], (wy0 + pb[0], wy0 + pb[1], wx0 + pb[2], wx0 + pb[3])),
        ev.base_gray, ev.top_gray, r,
    )
    if traced_roi is not None:
        _write_roi_or(non_plain_cover, traced_roi[0], traced_roi[1])


def _collect_changed_glyph_cover(raw, translated, rooms, room_parents, ev, r, ws):
    h, w = ev.base_gray.shape[:2]
    for kind, glyph in ((kind, g) for grp in (raw, translated) for kind in (TEXT, EFFECT) for g in grp[kind]):
        g_roi = _as_roi(glyph)
        if g_roi is None:
            continue
        g_sub, g_bbox = g_roi
        n = int(np.count_nonzero(g_sub))
        owner_idx, ov = _find_owner_room(g_sub, g_bbox, room_parents)
        inside = owner_idx is not None and ov >= 0.40 * n
        sl = _bbox_slices(g_bbox, r + 2, h, w)
        glyph_s = _roi_to_window(g_sub, g_bbox, sl)
        nearby_s = grow(glyph_s, r)
        strong_cnt = int(np.count_nonzero(ev.strong[sl] & nearby_s))
        if strong_cnt < max(3, n * (0.012 if inside or kind == TEXT else 0.06)):
            continue
        if not inside:
            core_strong = int(np.count_nonzero(ev.strong[sl] & grow(glyph_s, 1)))
            sl_bbox = (sl[0].start, sl[0].stop, sl[1].start, sl[1].stop)
            if core_strong < max(3, n * (0.008 if kind == TEXT else 0.03)):
                continue
            if _is_shifted_unchanged_art(nearby_s, sl_bbox, ev.base_gray, ev.top_gray, strong_cnt):
                continue
            if _is_contrast_only_unchanged(g_bbox, ev.base_gray, ev.top_gray):
                continue
        _write_roi_or(ws.active_glyphs, g_sub, g_bbox)
        ws.text[sl] |= nearby_s
        outline_s = ev.edge_hi[sl] & nearby_s
        if not inside:
            ws.non_plain_cover[sl] |= _grow_clip_wall(glyph_s | outline_s, r + 1, ev.unchanged_wall[sl], ev.strong[sl])
            continue
        ws.active_room_indices.add(owner_idx)
        _add_inside_glyph_cover(owner_idx, glyph_s, outline_s, sl, rooms, room_parents, ev, r, ws.non_plain_cover)


def _build_active_bubble_union(active_room_indices, room_parents, h, w):
    union = np.zeros((h, w), dtype=bool)
    for idx in active_room_indices:
        p_sub, p_bbox = room_parents[idx]
        if p_bbox is not None and p_sub.shape == (p_bbox[1] - p_bbox[0], p_bbox[3] - p_bbox[2]):
            _write_roi_or(union, p_sub, p_bbox)
        else:
            union |= p_sub
    return union


def _finalize_non_plain_cover(ws, ev, r, prior):
    traced, _ = _trace_local_changed_ink(
        ws.non_plain_cover, ws.plain_cover, ev.base_gray, ev.top_gray, ev.valid_top, ev.unchanged_wall, r,
    )
    # Folirina: local tracing may only follow strokes the lettering prior supports,
    # so painted plates and redrawn artwork around open lettering stay out.
    added = traced & ~ws.non_plain_cover
    if np.any(prior >= 96):
        added &= grow(prior >= 96, r)
    ws.non_plain_cover = ws.non_plain_cover | added
    recovered_ink_px = int(np.count_nonzero(added))
    if ws.non_plain_cover.any():
        close_k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))
        closed = cv2.morphologyEx(ws.non_plain_cover.astype(np.uint8), cv2.MORPH_CLOSE, close_k) > 0
        ws.non_plain_cover |= closed & (~(ev.unchanged_wall & (~grow(ev.strong, 2))))
        ws.non_plain_cover = _absorb_white_halo_rim(
            ws.non_plain_cover, ws.plain_cover, ev.base_gray, ev.top_gray, ev.valid_top, ev.diff,
            halo_r=max(5, r + 5), box_r=max(24, r * 7), b3=ev.b3, t3=ev.t3,
        )
    return recovered_ink_px


def _collect_changed_regions(raw, translated, rooms, room_parents, prior, base_gray, top_gray, r, valid_top, mask_coverage=MASK_COVERAGE_TEXT_ONLY):
    h, w = base_gray.shape[:2]
    ev = build_ink_evidence(base_gray, top_gray, valid_top)
    ws = _new_workspace(h, w)
    _collect_changed_glyph_cover(raw, translated, rooms, room_parents, ev, r, ws)
    active_bubble_union = _build_active_bubble_union(ws.active_room_indices, room_parents, h, w)
    prior_pad, recovered_out = _collect_changed_prior(
        prior, room_parents, active_bubble_union, ev.strong, base_gray, top_gray, ws.active_room_indices, r,
        unchanged_wall=ev.unchanged_wall,
    )
    if recovered_out.any():
        ws.active_glyphs |= recovered_out
    if prior_pad.any():
        ws.non_plain_cover |= prior_pad
        ws.text |= prior_pad
    _apply_active_rooms(ws, rooms, room_parents, ev, prior, r, mask_coverage=mask_coverage)
    recovered_ink_px = _finalize_non_plain_cover(ws, ev, r, prior)
    ws.plain_cover &= valid_top
    ws.non_plain_cover &= valid_top
    ws.text = (ws.text | ws.non_plain_cover) & valid_top
    glyph_shield = cv2.erode(ws.active_glyphs.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0 if ws.active_glyphs.any() else np.zeros((h, w), dtype=bool)
    return (
        ws.plain_cover | ws.non_plain_cover, ws.plain_cover, ws.text,
        ws.active_plain_cores, ev.strong | (ws.room_text_cover & valid_top), glyph_shield, recovered_ink_px,
    )


def _protect_external_lineart(cover, active_plain_cores, base_gray, top_gray, glyph_shield=None):
    di = MASK_THRESH['dark_ink']
    diff = cv2.absdiff(base_gray, top_gray)
    shared = (base_gray < di) & (top_gray < di) & (diff < MASK_THRESH['shared_dark_diff'])
    outside_shared = shared & ~cover
    if not outside_shared.any():
        return np.zeros_like(shared)
    keep = select_connected(shared, outside_shared, connectivity=8)
    unprotected = active_plain_cores if glyph_shield is None else (active_plain_cores | glyph_shield)
    return keep & ~unprotected


def compose(base, top, raw, translated, prior, valid_bounds=None, mask_expand=MASK_STANDARD, mask_coverage=MASK_COVERAGE_TEXT_ONLY):
    h, w = base.shape[:2]
    base_r = max(2, min(9, round(min(h, w) / 430)))
    r = max(2, base_r - 2) if mask_expand == MASK_COMPACT else (min(12, base_r + 2) if mask_expand == MASK_WIDE else base_r)
    base_gray, top_gray = cv2.cvtColor(base, cv2.COLOR_RGB2GRAY), cv2.cvtColor(top, cv2.COLOR_RGB2GRAY)
    valid_top = valid_bounds.copy() if valid_bounds is not None else ~_detect_oob_border(base_gray, top_gray)
    bubbles = _solidify_and_merge_bubbles_roi(raw[BUBBLE], translated[BUBBLE], h, w)
    rooms, room_parents = _extract_bubble_rooms(bubbles, r, h, w)
    cover, plain_cover, text, active_plain_cores, strong, glyph_shield, recovered_ink_px = _collect_changed_regions(
        raw, translated, rooms, room_parents, prior, base_gray, top_gray, r, valid_top, mask_coverage=mask_coverage,
    )
    oob_plain_px = 0
    if valid_bounds is not None and (~valid_top).any() and active_plain_cores.any():
        oob_ext = _extend_oob_plain_bubbles(active_plain_cores, rooms, room_parents, base_gray, valid_top, r, mask_coverage=mask_coverage)
        oob_plain_px = int(np.count_nonzero(oob_ext))
        if oob_plain_px > 0:
            plain_cover |= oob_ext
            cover |= oob_ext
            text |= oob_ext
            active_plain_cores |= oob_ext
    _LAST_COMPOSE_STATS.update(recovered_ink_px=recovered_ink_px, oob_plain_px=oob_plain_px)
    protected_shared = _protect_external_lineart(cover, active_plain_cores, base_gray, top_gray, glyph_shield=glyph_shield)
    if cover.any():
        result = _prune_zero_strong_fragments(cover & ~protected_shared, plain_cover, strong).astype(np.uint8) * 255
    else:
        result = np.where(valid_top, prior, 0).astype(np.uint8)
        result[protected_shared] = 0
    return result, text.astype(np.uint8) * 255


def _lettering_union(groups, shape):
    union = np.zeros(shape, bool)
    for kind in (TEXT, EFFECT):
        for mask in groups[kind]:
            union |= np.asarray(mask, dtype=bool)
    return union


def changed_lettering_prior(base, top, raw, translated):
    """Stroke prior for compose when the upstream CTD mask is not available.

    manga-remake-ui passes a CTD/hybrid prior into compose. `_collect_changed_prior`
    then recovers lettering that Koharu only partly marked, but only where the
    same unmatched-stroke test used for detector boxes also fires. When no local
    ctd.onnx is installed, this prior is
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
    # The rim of a thick plate is also thin, so drop everything around a plate core.
    plates = grow(depth > 6.0, 10)
    thin = strong & (depth <= 6.0) & ~plates
    # Without a text detector, only strokes next to a detection are trusted.
    reach = max(12, int(round(min(base_gray.shape) * 0.02)))
    thin &= grow(seeds, reach)
    touch = grow(seeds, 12)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(thin.astype(np.uint8), connectivity=8)
    keep = np.zeros(count, bool)
    keep[np.unique(labels[touch & thin])] = True
    keep &= stats[:, cv2.CC_STAT_AREA] >= 24
    keep[0] = False
    prior[keep[labels]] = 255
    return prior
