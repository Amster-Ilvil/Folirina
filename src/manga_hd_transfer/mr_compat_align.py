"""MR alignment and donor post-processing, adapted from manga-remake-ui.

Source: KeeE-dor/manga-remake-ui scripts/koharu_layout.py at commit 04946e6.
Copyright (c) 2026 KeeE-dor / manga-remake-ui contributors. MIT.
Permission notice: third_party/manga-remake-ui-MIT.txt.
"""
import cv2
import numpy as np

from .mr_compat_compose import (
    BUBBLE, EFFECT, MASK_COVERAGE_TEXT_ONLY, MASK_STANDARD, PANEL, TEXT,
    _as_roi, _bbox_slices, _mask_bbox, _roi_to_window,
)

WARP_AUTO, WARP_GLOBAL_H, WARP_PANEL_AFFINE, WARP_SMOOTH_NONRIGID = range(4)
RESAMPLE_LANCZOS4, RESAMPLE_CUBIC = 0, 1
TONE_OFF, TONE_AUTO, TONE_GENTLE, TONE_STRONG = range(4)
SHARPEN_OFF, SHARPEN_LIGHT, SHARPEN_MEDIUM, SHARPEN_STRONG = range(4)

_DEFAULT_ALIGN_OPTS = {
    'warp_mode': WARP_AUTO,
    'nonrigid_strength': 1,
    'resample_filter': RESAMPLE_LANCZOS4,
    'tone_match': TONE_OFF,
    'sharpen_level': SHARPEN_OFF,
    'mask_expand': MASK_STANDARD,
    'mask_coverage': MASK_COVERAGE_TEXT_ONLY,
}

_NONRIGID_PRESETS = {
    0: (2.4, 0.05, 0.025),
    1: (1.8, 0.08, 0.035),
    2: (1.2, 0.10, 0.050),
}

_SHARPEN_PRESETS = {
    SHARPEN_LIGHT: (0.35, 1.0, 14),
    SHARPEN_MEDIUM: (0.65, 1.1, 12),
    SHARPEN_STRONG: (1.00, 1.2, 10),
}


def _build_atomic_text_regions(raw, h, w):
    # Bubbles and text blocks must move as indivisible units during per-panel
    # refinement so noisy RF-DETR panel masks never slice through glyphs.
    union = np.zeros((h, w), dtype=np.uint8)
    for kind in (BUBBLE, TEXT, EFFECT):
        for m in raw[kind]:
            roi = _as_roi(m)
            if roi is not None:
                sub, (y0, y1, x0, x1) = roi
                union[y0:y1, x0:x1][sub] = 1
    if not union.any():
        return []
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
    union = cv2.dilate(union, k)
    n_lbl, labels, stats, _ = cv2.connectedComponentsWithStats(union, connectivity=8)
    regions = []
    for i in range(1, n_lbl):
        area = int(stats[i, cv2.CC_STAT_AREA])
        if area < 32:
            continue
        x, y, rw, rh = (
            int(stats[i, cv2.CC_STAT_LEFT]),
            int(stats[i, cv2.CC_STAT_TOP]),
            int(stats[i, cv2.CC_STAT_WIDTH]),
            int(stats[i, cv2.CC_STAT_HEIGHT]),
        )
        regions.append((y, y + rh, x, x + rw, labels[y:y + rh, x:x + rw] == i, area))
    return regions


def _solidify_panel_mask(panel, atomic_regions, h=None, w=None):
    # Fill noisy internal holes in RF-DETR panel masks, then align boundaries to
    # indivisible bubble/text regions so glyphs are never torn in half.
    if isinstance(panel, tuple):
        sub, bbox = panel
        if h is None or w is None:
            raise ValueError('h and w are required for ROI panel mask')
        paste = np.zeros((h, w), dtype=bool)
        if bbox is None:
            return paste
        sl = _bbox_slices(bbox, 8, h, w)
        u8 = _roi_to_window(sub, bbox, sl).astype(np.uint8)
    else:
        h, w = panel.shape[:2]
        bbox = _mask_bbox(panel)
        paste = np.zeros((h, w), dtype=bool)
        if bbox is None:
            return paste
        sl = _bbox_slices(bbox, 8, h, w)
        u8 = panel[sl].astype(np.uint8)
    close_k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
    u8 = cv2.morphologyEx(u8, cv2.MORPH_CLOSE, close_k)
    contours, _ = cv2.findContours(u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if contours:
        solid = np.zeros_like(u8)
        cv2.drawContours(solid, contours, -1, 1, thickness=cv2.FILLED)
        paste[sl] = solid > 0
    for y0, y1, x0, x1, sub_mask, area in atomic_regions:
        sub_paste = paste[y0:y1, x0:x1]
        overlap = int(np.count_nonzero(sub_paste & sub_mask))
        if overlap == 0:
            continue
        if overlap >= area * 0.55:
            sub_paste[sub_mask] = True
        else:
            sub_paste[sub_mask] = False
    return paste


def _interp_flag(resample_filter):
    if resample_filter == RESAMPLE_CUBIC:
        return cv2.INTER_CUBIC
    return getattr(cv2, 'INTER_LANCZOS4', cv2.INTER_CUBIC)


def _precompute_grad_half(gray):
    h, w = gray.shape[:2]
    max_side = max(h, w)
    if max_side > 1024:
        scale = 1024.0 / max_side
        small = cv2.resize(gray, (max(1, round(w * scale)), max(1, round(h * scale))), interpolation=cv2.INTER_AREA)
    else:
        small = gray
    sm = cv2.GaussianBlur(small, (3, 3), 0.9)
    return cv2.Sobel(sm, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(sm, cv2.CV_32F, 0, 1, ksize=3)


def _grad_cosine_score_half(ax, ay, cand_gray, mask_half):
    if int(np.count_nonzero(mask_half)) < 32:
        return 0.0
    sh, sw = ax.shape[:2]
    small = cand_gray if cand_gray.shape[:2] == (sh, sw) else cv2.resize(cand_gray, (sw, sh), interpolation=cv2.INTER_AREA)
    sm = cv2.GaussianBlur(small, (3, 3), 0.9)
    bx = cv2.Sobel(sm, cv2.CV_32F, 1, 0, ksize=3)
    by = cv2.Sobel(sm, cv2.CV_32F, 0, 1, ksize=3)
    amx, amy = ax[mask_half], ay[mask_half]
    bmx, bmy = bx[mask_half], by[mask_half]
    dot = float(np.sum(amx * bmx + amy * bmy, dtype=np.float64))
    na = float(np.sum(amx * amx + amy * amy, dtype=np.float64))
    nb = float(np.sum(bmx * bmx + bmy * bmy, dtype=np.float64))
    return dot / (float(np.sqrt(na * nb)) + 1e-6)


def _resize_mask_to(mask, shape):
    sh, sw = shape[:2]
    if mask.shape[:2] == (sh, sw):
        return mask
    return cv2.resize(mask.astype(np.uint8) * 255, (sw, sh), interpolation=cv2.INTER_NEAREST) > 0


def _center_resize_with_bounds(top, w, h, interp, top_prior=None):
    th, tw = top.shape[:2]
    if (th, tw) == (h, w):
        ib = np.ones((h, w), dtype=bool)
        if top_prior is None:
            return top.copy(), ib
        return top.copy(), ib, top_prior.copy()
    scale = min(w / max(1, tw), h / max(1, th))
    nw = max(1, min(w, int(round(tw * scale))))
    nh = max(1, min(h, int(round(th * scale))))
    resized = cv2.resize(top, (nw, nh), interpolation=cv2.INTER_AREA if scale < 1.0 else interp)
    canvas = np.full((h, w, 3), 255, dtype=np.uint8)
    in_bounds = np.zeros((h, w), dtype=bool)
    x0, y0 = (w - nw) // 2, (h - nh) // 2
    canvas[y0:y0 + nh, x0:x0 + nw] = resized
    in_bounds[y0:y0 + nh, x0:x0 + nw] = True
    if top_prior is None:
        return canvas, in_bounds
    p_canvas = np.zeros((h, w), dtype=np.uint8)
    p_canvas[y0:y0 + nh, x0:x0 + nw] = cv2.resize(top_prior, (nw, nh), interpolation=cv2.INTER_LINEAR)
    return canvas, in_bounds, p_canvas


def _sample_roma_correspondences(sel, warp, h, w, max_pts, th=None, tw=None):
    th = h if th is None else th
    tw = w if tw is None else tw
    ph, pw = sel.shape[:2]
    ys, xs = np.where(sel)
    if xs.size == 0:
        return None, None
    step = max(1, xs.size // max_pts)
    ys, xs = ys[::step], xs[::step]
    p_base = np.stack([(xs + 0.5) / pw * w - 0.5, (ys + 0.5) / ph * h - 0.5], axis=1).astype(np.float32)
    p_top = np.stack(
        [(warp[ys, xs, 0] + 1.0) * 0.5 * tw - 0.5, (warp[ys, xs, 1] + 1.0) * 0.5 * th - 0.5], axis=1
    ).astype(np.float32)
    return p_base, p_top


def _build_roma_valid_mask(raw, warp, confidence, h, w, th, tw):
    ph, pw = confidence.shape
    rtx = (warp[:, :, 0] + 1.0) * 0.5 * tw - 0.5
    rty = (warp[:, :, 1] + 1.0) * 0.5 * th - 0.5
    mx = 1.0 if tw >= 4 else 0.0
    my = 1.0 if th >= 4 else 0.0
    valid = (
        (confidence > 0.65)
        & np.isfinite(rtx)
        & np.isfinite(rty)
        & (rtx >= mx)
        & (rtx <= tw - 1.0 - mx)
        & (rty >= my)
        & (rty <= th - 1.0 - my)
    )
    glyph_union = np.zeros((h, w), dtype=np.uint8)
    has_glyph = False
    for glyph in raw[TEXT] + raw[EFFECT]:
        roi = _as_roi(glyph)
        if roi is not None:
            sub, (y0, y1, x0, x1) = roi
            glyph_union[y0:y1, x0:x1][sub] = 1
            has_glyph = True
    if has_glyph:
        valid &= ~(cv2.resize(glyph_union * 255, (pw, ph), interpolation=cv2.INTER_AREA) > 0)
    return valid, rtx, rty


def _is_valid_homography(H, w, h):
    if H is None or not np.isfinite(H).all():
        return False
    corners = np.float32([[[0, 0]], [[w, 0]], [[w, h]], [[0, h]]])
    mapped = cv2.perspectiveTransform(corners, H).reshape(4, 2)
    if not cv2.isContourConvex(mapped.astype(np.float32)):
        return False
    area_ratio = cv2.contourArea(mapped) / max(1.0, float(w * h))
    if not (0.85 <= area_ratio <= 1.15):
        return False
    max_shift = float(np.max(np.hypot(mapped[:, 0] - corners[:, 0, 0], mapped[:, 1] - corners[:, 0, 1])))
    return max_shift <= min(w, h) * 0.08


def _is_valid_homography_for_dims(H, tw, th, w, h):
    if H is None or not np.isfinite(H).all():
        return False
    corners = np.float32([[[0.0, 0.0]], [[tw, 0.0]], [[tw, th]], [[0.0, th]]])
    mapped = cv2.perspectiveTransform(corners, H).reshape(4, 2).astype(np.float32)
    if not np.isfinite(mapped).all() or not cv2.isContourConvex(mapped):
        return False
    mx, my = mapped[:, 0], mapped[:, 1]
    signed_area = 0.5 * float(np.sum(mx * np.roll(my, -1) - np.roll(mx, -1) * my))
    page_area = max(1.0, float(w * h))
    if signed_area <= 0.0 or not (0.45 <= signed_area / page_area <= 2.20):
        return False
    page_poly = np.float32([[0.0, 0.0], [w, 0.0], [w, h], [0.0, h]])
    inter_area, _ = cv2.intersectConvexConvex(mapped, page_poly)
    return float(inter_area) >= 0.45 * page_area


def _refine_homography(H, inl_mask, p_top, p_base, tw, th, w, h, ransac_th):
    proj = cv2.perspectiveTransform(p_top.reshape(-1, 1, 2), H).reshape(-1, 2)
    err = np.hypot(proj[:, 0] - p_base[:, 0], proj[:, 1] - p_base[:, 1])
    if inl_mask.all() and float(err.max()) <= 0.5:
        return H
    if float((err <= 2.0).mean()) >= 0.65 and int((err <= 2.0).sum()) >= 64:
        H2, inl2 = cv2.findHomography(p_top, p_base, cv2.RANSAC, 1.5)
        if H2 is not None and inl2 is not None and int(inl2.sum()) >= 64 and _is_valid_homography_for_dims(H2, tw, th, w, h):
            return H2
        return H
    trim = (err <= max(float(np.percentile(err, 85)), 2.0)) & (err <= max(ransac_th * 2.5, 6.0))
    if int(trim.sum()) < 16:
        return H
    H2, _ = cv2.findHomography(p_top[trim], p_base[trim], 0)
    return H2 if (H2 is not None and _is_valid_homography_for_dims(H2, tw, th, w, h)) else H


def _fit_global_homography(p_top, p_base, tw, th, w, h):
    if p_base is None or len(p_base) < 128:
        return None
    ransac_th = float(np.clip(min(w, h) * 0.010, 3.0, 20.0))
    H, inl = cv2.findHomography(p_top, p_base, cv2.RANSAC, ransac_th)
    if H is None or inl is None or int(inl.sum()) < 64:
        return None
    H = _refine_homography(H, inl.ravel() > 0, p_top, p_base, tw, th, w, h, ransac_th)
    return H.astype(np.float64) if _is_valid_homography_for_dims(H, tw, th, w, h) else None


def _warp_perspective_with_bounds(top, H, w, h, interp, top_prior=None):
    th, tw = top.shape[:2]
    warped = cv2.warpPerspective(top, H, (w, h), flags=interp, borderMode=cv2.BORDER_REPLICATE)
    ones = np.full((th, tw), 255, dtype=np.uint8)
    in_bounds = cv2.warpPerspective(
        ones, H, (w, h), flags=cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=0
    ) > 0
    if top_prior is None:
        return warped, in_bounds
    warped_p = cv2.warpPerspective(
        top_prior, H, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0
    )
    return warped, in_bounds, warped_p


def _norm_conv_2d(w_map, wx_map, wy_map, sigma):
    sw = cv2.GaussianBlur(w_map, (0, 0), sigma, borderType=cv2.BORDER_REPLICATE)
    sx = cv2.GaussianBlur(wx_map, (0, 0), sigma, borderType=cv2.BORDER_REPLICATE)
    sy = cv2.GaussianBlur(wy_map, (0, 0), sigma, borderType=cv2.BORDER_REPLICATE)
    return sw, sx / (sw + 1e-6), sy / (sw + 1e-6)


def _build_nonrigid_maps(H_inv, rx_s, ry_s, w, h):
    hi = H_inv.astype(np.float32)
    xs = np.arange(w, dtype=np.float32)
    ys = np.arange(h, dtype=np.float32)
    if abs(float(hi[2, 0])) * w + abs(float(hi[2, 1])) * h < 1e-5:
        s = np.float32(1.0 / (hi[2, 2] if abs(float(hi[2, 2])) >= 1e-6 else 1e-6))
        map_x = cv2.resize(rx_s, (w, h), interpolation=cv2.INTER_LINEAR)
        map_x += (hi[0, 0] * s * xs)[None, :]
        map_x += (hi[0, 1] * s * ys + hi[0, 2] * s)[:, None]
        map_y = cv2.resize(ry_s, (w, h), interpolation=cv2.INTER_LINEAR)
        map_y += (hi[1, 0] * s * xs)[None, :]
        map_y += (hi[1, 1] * s * ys + hi[1, 2] * s)[:, None]
        return map_x, map_y
    den = (hi[2, 0] * xs)[None, :] + (hi[2, 1] * ys + hi[2, 2])[:, None]
    np.reciprocal(den, out=den)
    map_x = (hi[0, 0] * xs)[None, :] + (hi[0, 1] * ys + hi[0, 2])[:, None]
    map_x *= den
    map_x += cv2.resize(rx_s, (w, h), interpolation=cv2.INTER_LINEAR)
    map_y = (hi[1, 0] * xs)[None, :] + (hi[1, 1] * ys + hi[1, 2])[:, None]
    map_y *= den
    map_y += cv2.resize(ry_s, (w, h), interpolation=cv2.INTER_LINEAR)
    return map_x, map_y


def _fit_smooth_residual_field(rtx, rty, H_inv, valid, confidence, h, w, tw, th, warp_mode, nonrigid_strength):
    ph, pw = confidence.shape
    fine_sigma, max_strain, max_res_frac = _NONRIGID_PRESETS.get(nonrigid_strength, _NONRIGID_PRESETS[1])
    yy, xx = np.mgrid[:ph, :pw]
    bx = (xx + 0.5) / pw * w - 0.5
    by = (yy + 0.5) / ph * h - 0.5
    den = H_inv[2, 0] * bx + H_inv[2, 1] * by + H_inv[2, 2]
    den = np.where(np.abs(den) < 1e-6, 1e-6, den)
    rx = rtx - (H_inv[0, 0] * bx + H_inv[0, 1] * by + H_inv[0, 2]) / den
    ry = rty - (H_inv[1, 0] * bx + H_inv[1, 1] * by + H_inv[1, 2]) / den
    scale_tb = float(np.sqrt((w * h) / max(1.0, float(tw * th))))
    rmag_base = np.hypot(rx, ry) * scale_tb
    vals = rmag_base[valid]
    med = float(np.median(vals))
    mad = float(np.median(np.abs(vals - med)))
    rob_cap = float(np.clip(med + max(4.5 * 1.4826 * mad, 6.0), 6.0, min(w, h) * max_res_frac))
    good = valid & (rmag_base <= rob_cap)
    if int(good.sum()) < 256:
        return None, None, 0.0
    p90_res = float(np.percentile(rmag_base[good], 90))
    if warp_mode == WARP_AUTO and p90_res <= 2.0:
        return None, None, p90_res
    cw = 48
    ch = max(48, int(round(48 * h / max(1, w))))
    wt = np.where(good, np.clip(confidence, 0.0, 1.0), 0.0).astype(np.float32)
    wt_c = cv2.resize(wt, (cw, ch), interpolation=cv2.INTER_AREA)
    wrx_c = cv2.resize((rx * wt).astype(np.float32), (cw, ch), interpolation=cv2.INTER_AREA)
    wry_c = cv2.resize((ry * wt).astype(np.float32), (cw, ch), interpolation=cv2.INTER_AREA)
    sw_f, rx_f, ry_f = _norm_conv_2d(wt_c, wrx_c, wry_c, fine_sigma)
    sw_c, rx_c, ry_c = _norm_conv_2d(wt_c, wrx_c, wry_c, 5.5)
    alpha = np.clip(sw_f / 0.15, 0.0, 1.0)
    damp = np.clip(sw_c / 0.05, 0.0, 1.0)
    rx_s = ((alpha * rx_f + (1.0 - alpha) * rx_c) * damp).astype(np.float32)
    ry_s = ((alpha * ry_f + (1.0 - alpha) * ry_c) * damp).astype(np.float32)
    step_x, step_y = max(1.0, w / float(cw)), max(1.0, h / float(ch))
    for _ in range(2):
        sx = float(np.max(np.abs(np.diff(rx_s, axis=1)))) / step_x * scale_tb
        sy = float(np.max(np.abs(np.diff(ry_s, axis=0)))) / step_y * scale_tb
        if max(sx, sy) <= max_strain:
            break
        rx_s = cv2.GaussianBlur(rx_s, (0, 0), 2.0, borderType=cv2.BORDER_REPLICATE)
        ry_s = cv2.GaussianBlur(ry_s, (0, 0), 2.0, borderType=cv2.BORDER_REPLICATE)
    return rx_s, ry_s, p90_res


def _try_smooth_residual_warp(
    top, H, rtx, rty, valid, confidence, ax, ay, valid_half, w, h, warp_mode, nonrigid_strength, interp, top_prior=None
):
    th, tw = top.shape[:2]
    H_inv = np.linalg.inv(H)
    rx_s, ry_s, p90_res = _fit_smooth_residual_field(
        rtx, rty, H_inv, valid, confidence, h, w, tw, th, warp_mode, nonrigid_strength
    )
    if rx_s is None:
        return (None, None, p90_res, 0.0, None) if top_prior is not None else (None, None, p90_res, 0.0)
    map_x, map_y = _build_nonrigid_maps(H_inv, rx_s, ry_s, w, h)
    cand_s = cv2.remap(top, map_x, map_y, interpolation=interp, borderMode=cv2.BORDER_REPLICATE)
    ib_s = (map_x >= 0.0) & (map_x <= tw - 1.0) & (map_y >= 0.0) & (map_y <= th - 1.0)
    mask_s = valid_half & _resize_mask_to(ib_s, ax.shape)
    score_s = _grad_cosine_score_half(ax, ay, cv2.cvtColor(cand_s, cv2.COLOR_RGB2GRAY), mask_s)
    if top_prior is None:
        return cand_s, ib_s, p90_res, score_s
    cand_p = cv2.remap(
        top_prior, map_x, map_y, interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0
    )
    return cand_s, ib_s, p90_res, score_s, cand_p


def _fit_panel_affine_native(sel, paste_mask, warp, h, w, th, tw, scale_tb):
    p_base, p_top = _sample_roma_correspondences(sel, warp, h, w, 4000, th=th, tw=tw)
    p_bbox = _mask_bbox(paste_mask)
    if p_base is None or len(p_base) < 128 or p_bbox is None:
        return None
    pw_box = max(1, p_bbox[3] - p_bbox[2])
    ph_box = max(1, p_bbox[1] - p_bbox[0])
    span_x = float(p_base[:, 0].max() - p_base[:, 0].min())
    span_y = float(p_base[:, 1].max() - p_base[:, 1].min())
    if span_x < 0.25 * pw_box or span_y < 0.25 * ph_box:
        return None
    M, inl = cv2.estimateAffine2D(p_top, p_base, method=cv2.RANSAC, ransacReprojThreshold=2.0)
    if M is None or inl is None or int(inl.sum()) < 64:
        return None
    sv = np.linalg.svd(M[:, :2], compute_uv=False)
    if not (0.80 * scale_tb <= float(sv[1]) and float(sv[0]) <= 1.25 * scale_tb):
        return None
    return M.astype(np.float64)


def _apply_panel_affine_roi(
    a_gray, top, ones_top, M, p_bbox, paste_mask, valid_full, interp, result, in_bounds, cur_gray, top_prior, warped_prior
):
    py0, py1, px0, px1 = p_bbox
    pm_roi = paste_mask[py0:py1, px0:px1]
    M_roi = M.copy()
    M_roi[0, 2] -= px0
    M_roi[1, 2] -= py0
    roi_sz = (px1 - px0, py1 - py0)
    cand_roi = cv2.warpAffine(top, M_roi, roi_sz, flags=interp, borderMode=cv2.BORDER_REPLICATE)
    ib_roi = cv2.warpAffine(
        ones_top, M_roi, roi_sz, flags=cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=0
    ) > 0
    keep_roi = pm_roi & valid_full[py0:py1, px0:px1] & ib_roi
    if int(np.count_nonzero(keep_roi)) < 32:
        return False
    ax_p, ay_p = _precompute_grad_half(a_gray[py0:py1, px0:px1])
    keep_half = _resize_mask_to(keep_roi, ax_p.shape)
    cand_gray_roi = cv2.cvtColor(cand_roi, cv2.COLOR_RGB2GRAY)
    cur_s = _grad_cosine_score_half(ax_p, ay_p, cur_gray[py0:py1, px0:px1], keep_half)
    cand_s = _grad_cosine_score_half(ax_p, ay_p, cand_gray_roi, keep_half)
    if cand_s <= cur_s + 0.015:
        return False
    result[py0:py1, px0:px1][pm_roi] = cand_roi[pm_roi]
    in_bounds[py0:py1, px0:px1][pm_roi] = ib_roi[pm_roi]
    cur_gray[py0:py1, px0:px1][pm_roi] = cand_gray_roi[pm_roi]
    if top_prior is not None and warped_prior is not None:
        p_roi = cv2.warpAffine(
            top_prior, M_roi, roi_sz, flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0
        )
        warped_prior[py0:py1, px0:px1][pm_roi] = p_roi[pm_roi]
    return True


def _refine_panels_from_native(
    a_gray, top, result, in_bounds, raw, warp, valid, valid_full, interp, top_prior=None, warped_prior=None
):
    h, w = a_gray.shape[:2]
    th, tw = top.shape[:2]
    ph, pw = valid.shape[:2]
    scale_tb = float(np.sqrt((w * h) / max(1.0, float(tw * th))))
    atomic_regions = _build_atomic_text_regions(raw, h, w)
    cur_gray = cv2.cvtColor(result, cv2.COLOR_RGB2GRAY)
    ones_top = np.full((th, tw), 255, dtype=np.uint8)
    hits = 0
    for panel in raw[PANEL]:
        paste_mask = _solidify_panel_mask(panel, atomic_regions, h, w)
        p_bbox = _mask_bbox(paste_mask)
        if p_bbox is None:
            continue
        sel = valid & (cv2.resize(paste_mask.astype(np.uint8), (pw, ph), interpolation=cv2.INTER_NEAREST) > 0)
        if int(sel.sum()) < 128:
            continue
        M = _fit_panel_affine_native(sel, paste_mask, warp, h, w, th, tw, scale_tb)
        if M is None:
            continue
        if _apply_panel_affine_roi(
            a_gray, top, ones_top, M, p_bbox, paste_mask, valid_full, interp,
            result, in_bounds, cur_gray, top_prior, warped_prior,
        ):
            hits += 1
    return hits


def _try_global_homography_warp(
    top, valid, warp, ax, ay, valid_half, base_cand, grad_before, same_shape, w, h, interp, top_prior=None
):
    th, tw = top.shape[:2]
    p_base, p_top = _sample_roma_correspondences(valid, warp, h, w, 8000, th=th, tw=tw)
    H = _fit_global_homography(p_top, p_base, tw, th, w, h)
    if H is None:
        return (None, None, None, grad_before, None) if top_prior is not None else (None, None, None, grad_before)
    if top_prior is None:
        cand_H, ib_H = _warp_perspective_with_bounds(top, H, w, h, interp)
        cand_p = None
    else:
        cand_H, ib_H, cand_p = _warp_perspective_with_bounds(top, H, w, h, interp, top_prior=top_prior)
    h_mask = valid_half & _resize_mask_to(ib_H, ax.shape)
    score_H = _grad_cosine_score_half(ax, ay, cv2.cvtColor(cand_H, cv2.COLOR_RGB2GRAY), h_mask)
    if same_shape:
        ref_H = _grad_cosine_score_half(ax, ay, cv2.cvtColor(base_cand, cv2.COLOR_RGB2GRAY), h_mask)
        accepted = score_H > ref_H + 0.002
    else:
        accepted = score_H >= grad_before - 0.005
    out_c, out_ib, out_s = (cand_H if accepted else None), (ib_H if accepted else None), (score_H if accepted else grad_before)
    if top_prior is None:
        return H, out_c, out_ib, out_s
    return H, out_c, out_ib, out_s, (cand_p if accepted else None)


def _apply_roma_warp_with_bounds(
    base, top, raw, warp, confidence,
    warp_mode=WARP_AUTO, nonrigid_strength=1, resample_filter=RESAMPLE_LANCZOS4, top_prior=None,
):
    h, w = base.shape[:2]
    th, tw = top.shape[:2]
    interp = _interp_flag(resample_filter)
    valid, rtx, rty = _build_roma_valid_mask(raw, warp, confidence, h, w, th, tw)
    valid_full = cv2.resize(valid.astype(np.uint8) * 255, (w, h), interpolation=cv2.INTER_NEAREST) > 0 if int(valid.sum()) >= 128 else None
    if valid_full is None or not valid_full.any():
        fb_m = {'mode': 'fallback_few_pts', 'p90_res': 0.0, 'grad_before': 0.0, 'grad_after': 0.0, 'panel_hits': 0}
        res = _center_resize_with_bounds(top, w, h, interp, top_prior=top_prior)
        return (res[0], res[1], fb_m, res[2]) if top_prior is not None else (res[0], res[1], fb_m)
    a_gray = cv2.cvtColor(base, cv2.COLOR_RGB2GRAY)
    ax, ay = _precompute_grad_half(a_gray)
    valid_half = _resize_mask_to(valid_full, ax.shape)
    init = _center_resize_with_bounds(top, w, h, interp, top_prior=top_prior)
    result, in_bounds, warped_prior = init[0], init[1], (init[2] if top_prior is not None else None)
    same_shape = (th, tw) == (h, w)
    mode = 'identity' if same_shape else 'center_resize'
    grad_before = _grad_cosine_score_half(ax, ay, cv2.cvtColor(result, cv2.COLOR_RGB2GRAY), valid_half & _resize_mask_to(in_bounds, ax.shape))
    h_res = _try_global_homography_warp(top, valid, warp, ax, ay, valid_half, result, grad_before, same_shape, w, h, interp, top_prior=top_prior)
    H, cand_H, ib_H, best_score = h_res[:4]
    if cand_H is not None:
        result, in_bounds, mode = cand_H, ib_H, 'homography'
        warped_prior = h_res[4] if top_prior is not None else None
    p90_res = 0.0
    if H is not None and warp_mode not in (WARP_GLOBAL_H, WARP_PANEL_AFFINE):
        s_res = _try_smooth_residual_warp(
            top, H, rtx, rty, valid, confidence, ax, ay, valid_half, w, h, warp_mode, nonrigid_strength, interp, top_prior=top_prior
        )
        cand_s, ib_s, p90_res, score_s = s_res[:4]
        if cand_s is not None and ((score_s > best_score + 0.005) if warp_mode == WARP_AUTO else (score_s >= best_score - 0.005)):
            result, in_bounds, best_score, mode = cand_s, ib_s, score_s, 'smooth_nonrigid'
            warped_prior = s_res[4] if top_prior is not None else None
    panel_hits = 0
    if warp_mode != WARP_GLOBAL_H and raw[PANEL]:
        panel_hits = _refine_panels_from_native(
            a_gray, top, result, in_bounds, raw, warp, valid, valid_full, interp, top_prior=top_prior, warped_prior=warped_prior
        )
        if panel_hits > 0:
            mode = f'{mode}+panel'
            best_score = _grad_cosine_score_half(ax, ay, cv2.cvtColor(result, cv2.COLOR_RGB2GRAY), valid_half & _resize_mask_to(in_bounds, ax.shape))
    metrics = {'mode': mode, 'p90_res': round(p90_res, 3), 'grad_before': round(grad_before, 4), 'grad_after': round(best_score, 4), 'panel_hits': panel_hits}
    return (result, in_bounds, metrics, warped_prior) if top_prior is not None else (result, in_bounds, metrics)


def _apply_roma_warp(base, top, raw, warp, confidence):
    warped, _in_bounds, _metrics = _apply_roma_warp_with_bounds(base, top, raw, warp, confidence)
    return warped


def _build_tone_lut(b_lo, b_hi, t_lo, t_hi, strength, gamma):
    x = np.arange(256, dtype=np.float32)
    mapped = np.empty(256, dtype=np.float32)
    lo_mask = x <= t_lo
    hi_mask = x >= t_hi
    mid_mask = (~lo_mask) & (~hi_mask)
    mapped[lo_mask] = (x[lo_mask] * (b_lo / max(1e-6, t_lo))) if t_lo > 0.0 else 0.0
    norm = (x[mid_mask] - t_lo) / max(1e-6, t_hi - t_lo)
    mapped[mid_mask] = b_lo + (norm ** gamma) * (b_hi - b_lo)
    mapped[hi_mask] = (b_hi + (x[hi_mask] - t_hi) * ((255.0 - b_hi) / max(1e-6, 255.0 - t_hi))) if t_hi < 255.0 else 255.0
    out_x = x + strength * (mapped - x)
    return np.clip(np.rint(out_x), 0, 255).astype(np.uint8)


def _apply_top_tone_match(base, top, in_bounds, mode):
    if mode == TONE_OFF:
        return top, 'off'
    step = 4 if (base.shape[0] * base.shape[1]) >= 400_000 else 1
    ib_s = in_bounds[::step, ::step]
    if int(np.count_nonzero(ib_s)) < 200:
        return top, 'skip_small'
    b_sub = np.ascontiguousarray(base[::step, ::step])
    t_sub = np.ascontiguousarray(top[::step, ::step])
    bs, ts = b_sub[ib_s], t_sub[ib_s]
    sat_b = bs.max(axis=1) - bs.min(axis=1)
    sat_t = ts.max(axis=1) - ts.min(axis=1)
    if float(np.percentile(sat_b, 95)) >= 18.0 or float(np.percentile(sat_t, 95)) >= 18.0:
        return top, 'skip_color'
    bg = cv2.cvtColor(b_sub, cv2.COLOR_RGB2GRAY)[ib_s]
    tg = cv2.cvtColor(t_sub, cv2.COLOR_RGB2GRAY)[ib_s]
    bg_dark, tg_dark = bg[bg < 140], tg[tg < 160]
    if bg_dark.size < 200 or tg_dark.size < 200:
        return top, 'skip_few_dark'
    b_lo, t_lo = float(np.percentile(bg_dark, 15)), float(np.percentile(tg_dark, 15))
    b_hi, t_hi = float(np.percentile(bg, 95)), float(np.percentile(tg, 95))
    if t_hi - t_lo < 40.0 or b_hi - b_lo < 40.0:
        return top, 'skip_flat'
    if mode == TONE_AUTO:
        if (t_lo - b_lo) < 12.0 and (b_hi - t_hi) < 8.0:
            return top, 'auto_noop'
        strength, gamma, t_lo_eff, t_hi_eff, status = 0.85, 1.0, t_lo, t_hi, 'auto_applied'
    elif mode == TONE_GENTLE:
        strength, gamma, t_lo_eff, t_hi_eff, status = 0.70, 1.0, t_lo, t_hi, 'gentle_applied'
    else:
        t_lo_eff = min(t_lo + 10.0, 90.0)
        t_hi_eff = max(t_hi - 5.0, t_lo_eff + 80.0)
        strength, gamma, status = 1.0, 1.12, 'strong_applied'
    lut = _build_tone_lut(b_lo, b_hi, t_lo_eff, t_hi_eff, strength, gamma)
    lut_top = cv2.LUT(top, lut)
    c0, c1, c2 = cv2.split(top)
    sat = cv2.subtract(cv2.max(cv2.max(c0, c1), c2), cv2.min(cv2.min(c0, c1), c2))
    cmask = cv2.threshold(sat, 24, 255, cv2.THRESH_BINARY)[1]
    if cv2.countNonZero(cmask):
        cv2.copyTo(top, cmask, lut_top)
    return lut_top, status


def _apply_top_sharpen(top, level):
    preset = _SHARPEN_PRESETS.get(level)
    if preset is None:
        return top
    amount, sigma, thresh = preset
    src = cv2.bilateralFilter(top, d=5, sigmaColor=18, sigmaSpace=18) if level == SHARPEN_STRONG else top
    blur = cv2.GaussianBlur(src, (0, 0), sigma)
    c0, c1, c2 = cv2.split(cv2.absdiff(src, blur))
    mag = cv2.max(cv2.max(c0, c1), c2)
    m_mid = cv2.threshold(mag, thresh, 255, cv2.THRESH_BINARY)[1]
    if not cv2.countNonZero(m_mid):
        return src
    m_full = cv2.threshold(mag, thresh + 8, 255, cv2.THRESH_BINARY)[1]
    out = src.copy()
    cv2.copyTo(cv2.addWeighted(src, 1.0 + 0.45 * amount, blur, -0.45 * amount, 0), m_mid, out)
    cv2.copyTo(cv2.addWeighted(src, 1.0 + amount, blur, -amount, 0), m_full, out)
    return out


def _trim_residual_white_slit(ib_m, bg_m, tg_m, rows, start_cols, max_extra=8):
    axis = ib_m.shape[1]
    slit = (tg_m >= 230) & (bg_m < 200)
    active = rows.copy()
    cols = start_cols.copy()
    removed = 0
    for _ in range(max_extra):
        ok = cols < axis
        if not ok.any():
            break
        r_ok, c_ok = active[ok], cols[ok]
        hit = ib_m[r_ok, c_ok] & slit[r_ok, c_ok]
        if not hit.any():
            break
        ib_m[r_ok[hit], c_ok[hit]] = False
        removed += int(hit.sum())
        active, cols = r_ok[hit], c_ok[hit] + 1
    return removed


def _trim_white_scan_side(ib_m, bg_m, tg_m, max_rim):
    cross, axis = ib_m.shape
    has_any = ib_m.any(axis=1)
    if int(has_any.sum()) < max(16, int(cross * 0.20)):
        return 0
    first = np.argmax(ib_m, axis=1)
    rows = np.where(has_any)[0]
    first_r = first[rows]
    min_dark = max(24, int(cross * 0.04))
    scan_lim = min(max_rim, axis)
    ratios = []
    for d in range(scan_lim):
        cols = first_r + d
        ok = cols < axis
        r_ok, c_ok = rows[ok], cols[ok]
        in_b = ib_m[r_ok, c_ok]
        r_ok, c_ok = r_ok[in_b], c_ok[in_b]
        dark_b = bg_m[r_ok, c_ok] < 200
        if int(dark_b.sum()) < min_dark:
            ratios.append(0.0)
        else:
            ratios.append(float((tg_m[r_ok, c_ok][dark_b] >= 235).mean()))
    if not ratios or max(ratios[:2]) < 0.65:
        return 0
    trim_d = 0
    for d, r in enumerate(ratios):
        if r >= 0.58:
            trim_d = d + 1
            continue
        if r >= 0.38 and d <= trim_d + 1:
            trim_d = d + 1
            continue
        if d >= 2:
            break
    eff_d = min(scan_lim, trim_d + 2)
    xs = np.arange(axis)[None, :]
    trim_mask = ib_m & (xs < first[:, None] + eff_d)
    removed = int(np.count_nonzero(trim_mask))
    ib_m[trim_mask] = False
    if trim_d > 0:
        removed += _trim_residual_white_slit(ib_m, bg_m, tg_m, rows, first_r + eff_d, 8)
    return removed


def _trim_white_scan_rim(base_gray, top_gray, in_bounds):
    h, w = base_gray.shape[:2]
    max_rim = max(28, min(48, int(round(min(h, w) * 0.025))))
    ib = in_bounds.copy()
    removed = 0
    for ib_m, bg_m, tg_m in (
        (ib, base_gray, top_gray),
        (ib[:, ::-1], base_gray[:, ::-1], top_gray[:, ::-1]),
        (ib.T, base_gray.T, top_gray.T),
        (ib[::-1, :].T, base_gray[::-1, :].T, top_gray[::-1, :].T),
    ):
        removed += _trim_white_scan_side(ib_m, bg_m, tg_m, max_rim)
    return ib, removed


def _post_align_top(base, top, in_bounds, metrics, opts, prior, warped_top_prior):
    top, tone_status = _apply_top_tone_match(base, top, in_bounds, opts['tone_match'])
    in_bounds, rim_trim_px = _trim_white_scan_rim(
        cv2.cvtColor(base, cv2.COLOR_RGB2GRAY), cv2.cvtColor(top, cv2.COLOR_RGB2GRAY), in_bounds
    )
    metrics['rim_trim_px'] = rim_trim_px
    metrics['in_bounds_pct'] = round(float(in_bounds.mean()) * 100.0, 2)
    if warped_top_prior is not None:
        prior = np.maximum(prior, np.where(in_bounds, warped_top_prior, np.uint8(0)))
    return top, in_bounds, tone_status, prior


def _clean_oob_pixels(base, top, in_bounds, mask):
    if in_bounds.all():
        return top
    top = top.copy()
    top[~in_bounds] = base[~in_bounds]
    oob_clean = (~in_bounds) & (mask >= 128)
    if oob_clean.any():
        paper_px = base[oob_clean & (base.min(axis=2) >= 200)]
        fill = np.median(paper_px, axis=0).astype(np.uint8) if paper_px.size else np.uint8(255)
        top[oob_clean] = fill
    return top
