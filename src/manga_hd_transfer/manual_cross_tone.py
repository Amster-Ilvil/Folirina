"""Conservative draft masks for an exact, human-confirmed cross-tone transfer."""
from __future__ import annotations

import cv2
import numpy as np

from .manual_hole_lama import kernel, make_hole_lama_action
from .manual_raster import bitmap_selection, selection_mask


def _components(seed, *, bright=False, other=None):
    h, w = seed.shape
    n, labels, stats, _ = cv2.connectedComponentsWithStats(
        seed.astype(np.uint8), connectivity=8
    )
    x, y, ww, hh, area = stats.T
    # Do not accept the paper, panel boundary or edge-connected artwork as ink.
    keep = ((x > 0) & (y > 0) & (x + ww < w) & (y + hh < h)
            & (area >= (8 if bright else 4))
            & (area <= max(64, seed.size * .09))
            & (ww <= max(7, w * .79)) & (hh <= max(7, h * .62))
            & (np.maximum(ww, hh) <= 8 * np.maximum(np.minimum(ww, hh), 1)))
    if not bright:
        d = cv2.distanceTransform(seed.astype(np.uint8), cv2.DIST_L2, 5)
        thickness = np.zeros(n, np.float32)
        np.maximum.at(thickness, labels, d)
        # Thin shared lines are commonly the same pencil/hatching in both
        # editions. This only affects the draft. Small punctuation remains
        # selectable (and is retained when there is no shared evidence).
        if other is not None:
            joint = seed & (other < 125)
            total = np.bincount(labels[joint], minlength=n)
            keep &= ~((total >= .45 * area) & (thickness < 2.8))
        thick_glyphs = keep & (thickness >= 3.0) & (area >= max(24,seed.size*.0015))
        if np.count_nonzero(thick_glyphs[1:]) >= 4:
            glyph_extent = keep[labels] & thick_glyphs[labels]
            median_span = np.median(np.maximum(ww, hh)[thick_glyphs])
            island = (cv2.dilate(glyph_extent.astype(np.uint8),
                                  kernel(int(np.clip(median_span*.23, 5, 24)))) > 0)
            connected = np.bincount(labels[island & seed], minlength=n)
            keep &= (thick_glyphs | (connected >= .40 * area))
            keep &= ~((np.maximum(ww,hh) > 1.85 * median_span)
                      & (np.minimum(ww,hh) < .85 * median_span))
    keep[0] = False
    return keep[labels]


def propose_masks(source, target, allowed):
    """Draft independent selections. No hard-coded columns or dark/white split."""
    if source.shape != target.shape or source.shape[:2] != allowed.shape:
        raise ValueError("中日参考图与选区尺寸不一致")
    if min(allowed.shape) < 12:
        raise ValueError("选区太窄，请框住完整文字")
    # Respect the actual polygon/brush footprint, not just its bounding box.
    safe = cv2.erode(allowed.astype(np.uint8), kernel(2), borderType=cv2.BORDER_CONSTANT,
                     borderValue=0) > 0
    sg, tg = (cv2.cvtColor(im, cv2.COLOR_BGR2GRAY) for im in (source, target))
    wide = kernel(4)
    s_light = cv2.dilate(sg, wide)
    s_seed = _components((sg <= 110) & ((s_light.astype(np.int16) - sg) >= 54), other=tg)
    # Limit the near-ink sample to actual pixels. No white drawing/retypesetting;
    # only expose adjacent real paper if the destination would swallow dark ink.
    s_near = cv2.dilate(s_seed.astype(np.uint8), kernel(2)) > 0
    s_dark = (cv2.dilate(s_seed.astype(np.uint8), kernel(1)) > 0) & (sg < 165)
    # Median of the underlying area ignores a thin prior white outline.
    target_base = cv2.medianBlur(tg, 9)
    s_keep_paper = s_near & (sg >= 180) & (target_base <= 118)
    source_mask = (s_seed | s_dark | s_keep_paper) & safe

    t_light = cv2.dilate(tg, wide)
    t_dark = _components((tg <= 115) & ((t_light.astype(np.int16) - tg) >= 59), other=sg)
    t_outline = _components(tg >= 209, bright=True)
    t_near_dark = cv2.dilate(t_dark.astype(np.uint8), kernel(4)) > 0
    t_near_light = cv2.dilate(t_outline.astype(np.uint8), kernel(2)) > 0
    t_outline &= t_near_dark | (target_base < 154)
    # Enclosed cores of white-outlined dark letters belong to the *erase*
    # selection; never apply this fill to the Chinese donor mask.
    filled = np.zeros(tg.shape, np.uint8)
    contours, _ = cv2.findContours(t_outline.astype(np.uint8), cv2.RETR_EXTERNAL,
                                  cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(filled, contours, -1, 1, cv2.FILLED)
    t_near_light &= (target_base < 154) & (tg >= 173)
    # A verified large outlined component anchors nearby gray/black cores;
    # when such lettering dominates, reject free-floating narrow hatching.
    support = filled > 0
    if support.sum() >= max(80, allowed.sum()*.028):
        close_to_outline = cv2.dilate(support.astype(np.uint8), kernel(6)) > 0
        isolated = t_dark & ~close_to_outline
        dark_center = cv2.distanceTransform(t_dark.astype(np.uint8), cv2.DIST_L2, 5) >= 3
        anchor = cv2.dilate(dark_center.astype(np.uint8), kernel(5)) > 0
        t_dark &= ~isolated | anchor
    t_core = t_dark | support | t_near_light
    near_core = cv2.dilate(t_core.astype(np.uint8), kernel(6)) > 0
    source_max = cv2.dilate(sg, kernel(2)).astype(np.int16)
    # Recover tight bright outlines that run over light hair. Prefer positive
    # evidence from the Japanese pixel, not a fixed box or full line strip.
    only_jp_light = (tg >= 183) & ((tg.astype(np.int16)-source_max) >= 24)
    bright_edging = near_core & only_jp_light
    erase = (cv2.dilate((t_core | bright_edging).astype(np.uint8), kernel(3)) > 0) & safe
    # Overbroad candidates are less helpful than an empty, editable draft.
    count = max(1, int(allowed.sum()))
    if source_mask.sum() > .40 * count:
        source_mask[:] = False
    if erase.sum() > .64 * count:
        erase[:] = False
    return source_mask, erase


def protect_flat_dark(target, clean, mask, confirmed=None):
    """Correct LaMa echo only where nearby original background proves plain black.

    Exclude the entire text mask plus a rim from sampling. Dark and non-dark
    votes are separate, so missing samples are not mistaken for black paper.
    """
    gray = cv2.cvtColor(target, cv2.COLOR_BGR2GRAY)
    # Whole dark fields tolerate large white-letter holes. Requiring
    # connectivity after opening avoids treating isolated dark hair strokes
    # as flat paper. Both the field and independent peripheral samples
    # must agree. Sample only original grayscale darkness, never new fill.
    original_dark = (gray <= 23) & (np.ptp(target, axis=2) <= 12)
    field = cv2.morphologyEx(original_dark.astype(np.uint8), cv2.MORPH_CLOSE,
                             kernel(int(np.clip(min(mask.shape)*.18,12,38)))) > 0
    field = cv2.morphologyEx(field.astype(np.uint8), cv2.MORPH_OPEN, kernel(8)) > 0
    known = cv2.dilate(mask.astype(np.uint8),kernel(7)) == 0
    dark = known & original_dark
    def votes(m):
        return cv2.boxFilter(m.astype(np.float32), -1, (55,55), normalize=False,
                             borderType=cv2.BORDER_CONSTANT)
    sample = votes(known)
    hits = votes(dark)
    flat = mask & field & (sample >= 215) & (hits >= .89 * sample)
    if confirmed is not None:
        manual = mask & confirmed
        support = cv2.dilate(confirmed.astype(np.uint8),kernel(13)) > 0
        if manual.any() and (dark & support).sum() < 32:
            raise ValueError("标记处找不到原图纯黑取样；请取消黑底限定并用 LaMa")
        flat |= manual
    if not flat.any() or not dark.any():
        return clean, 0
    _, labels = cv2.distanceTransformWithLabels((~dark).astype(np.uint8), cv2.DIST_L2, 5,
                                                  labelType=cv2.DIST_LABEL_PIXEL)
    colors = np.zeros((int(labels.max())+1,3),np.uint8)
    colors[labels[dark]] = target[dark]
    fixed = clean.copy()
    fixed[flat] = colors[labels[flat]]
    return fixed, int(flat.sum())


def compose(before, source, target, valid, scope, source_mask, target_mask, confirmed_dark=None):
    """Atomic native operation: transfer original SOURCE samples, never redraw."""
    if not source_mask.any() or not target_mask.any():
        raise ValueError("先补齐中文保留和日文清除两张蒙版")
    allowed = selection_mask(before.shape, scope)
    if np.any((source_mask | target_mask) & ~allowed):
        raise ValueError("笔画超出原选区")
    if source_mask.sum() > .66 * allowed.sum():
        raise ValueError("中文蒙版太大；请减去背景，只留文字")
    action = make_hole_lama_action(
        before, source, target, scope, bitmap_selection(source_mask),
        bitmap_selection(target_mask), valid=valid, source_pad=0,
        target_pad=0, feather=0, write_policy="masks", cleanup_verified_dark=True,
        confirmed_dark=bitmap_selection(confirmed_dark & target_mask) if confirmed_dark is not None and (confirmed_dark & target_mask).any() else None,
    )
    action["review_tool"] = "cross_tone_exact_v1"
    return action
