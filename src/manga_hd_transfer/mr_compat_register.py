"""Residual registration for the MR donor when RoMa V2 is not available.

A tilted or slightly warped scan leaves a few pixels of drift after the
similarity fit. Manga-remake forks refine that fit on edge maps and then
resample the donor once; manga-remake-rs scores each candidate against the
page before keeping it; Koharu's inpaint aligner measures motion on locally
normalised images away from the lettering. This module combines those ideas:
tiles of the artwork are matched, a homography and a smooth residual field are
fitted, and the result is kept only when the artwork lines up better.
"""
import cv2
import numpy as np

from .mr_compat_align import (
    _grad_cosine_score_half, _interp_flag, _norm_conv_2d, _precompute_grad_half, _resize_mask_to,
)
from .mr_compat_compose import BUBBLE, EFFECT, TEXT, _as_roi, grow


def _lettering(raw, shape):
    h, w = shape
    out = np.zeros((h, w), bool)
    for kind in (TEXT, EFFECT, BUBBLE):
        for mask in raw[kind]:
            roi = _as_roi(mask)
            if roi is not None:
                sub, (y0, y1, x0, x1) = roi
                out[y0:y1, x0:x1] |= sub
    return out


def _normalised(gray):
    """Local contrast, so colouring and scan tone do not read as motion."""
    g = cv2.GaussianBlur(gray.astype(np.float32), (0, 0), 1.0)
    mean = cv2.GaussianBlur(g, (0, 0), 6.0)
    spread = np.sqrt(cv2.GaussianBlur((g - mean) ** 2, (0, 0), 6.0))
    return np.clip((g - mean) / np.maximum(spread, 12.0), -3.0, 3.0)


def _peak(score, x, y):
    def offset(a, b, c):
        den = a - 2 * b + c
        return 0.0 if abs(den) < 1e-6 else float(np.clip(0.5 * (a - c) / den, -0.5, 0.5))
    h, w = score.shape
    dx = offset(score[y, x - 1], score[y, x], score[y, x + 1]) if 0 < x < w - 1 else 0.0
    dy = offset(score[y - 1, x], score[y, x], score[y + 1, x]) if 0 < y < h - 1 else 0.0
    return dx, dy


def _match_tiles(base, donor, valid, tile, search):
    """Return (base points, donor points, scores) of matched artwork tiles."""
    h, w = base.shape
    step = max(8, tile // 2)
    src, dst, scores = [], [], []
    for y in range(search, h - tile - search, step):
        for x in range(search, w - tile - search, step):
            if valid[y:y + tile, x:x + tile].mean() < 0.8:
                continue
            tpl = base[y:y + tile, x:x + tile]
            if float(tpl.std()) < 0.25:
                continue
            win = donor[y - search:y + tile + search, x - search:x + tile + search]
            res = cv2.matchTemplate(win, tpl, cv2.TM_CCOEFF_NORMED)
            _, best, _, (px, py) = cv2.minMaxLoc(res)
            if best < 0.45 or px in (0, 2 * search) or py in (0, 2 * search):
                continue
            # A second, distant peak means the tile is ambiguous.
            rest = res.copy()
            rest[max(0, py - 2):py + 3, max(0, px - 2):px + 3] = -1
            if float(rest.max()) > best - 0.08:
                continue
            ox, oy = _peak(res, px, py)
            cx, cy = x + tile / 2.0, y + tile / 2.0
            src.append((cx, cy))
            dst.append((cx + px - search + ox, cy + py - search + oy))
            scores.append(best)
    return np.float32(src).reshape(-1, 2), np.float32(dst).reshape(-1, 2), np.float32(scores)


def refine_registration(base, top, coverage, raw, *, native=None, matrix=None, top_prior=None,
                        resample_filter=0):
    """Correct residual drift of ``top`` on ``base``.

    ``top`` is the donor already warped onto ``base``. With ``native`` and the
    ``matrix`` that produced ``top``, the corrected donor is resampled once from
    the native pixels. Returns ``(aligned, coverage, prior, audit)``.
    """
    h, w = base.shape[:2]
    audit = {"residual_align": "skipped"}
    keep = (top, coverage, top_prior, audit)
    if min(h, w) < 256:
        return keep
    base_gray = cv2.cvtColor(base, cv2.COLOR_RGB2GRAY)
    top_gray = cv2.cvtColor(top, cv2.COLOR_RGB2GRAY)
    lettering = grow(_lettering(raw, (h, w)), max(4, round(min(h, w) / 120)))
    valid = coverage & ~lettering
    valid = cv2.erode(valid.astype(np.uint8), np.ones((9, 9), np.uint8)) > 0
    if valid.mean() < 0.15:
        return keep

    scale = min(1.0, 1400.0 / max(h, w))
    size = (max(1, round(w * scale)), max(1, round(h * scale)))
    small_b = cv2.resize(base_gray, size, interpolation=cv2.INTER_AREA)
    small_t = cv2.resize(top_gray, size, interpolation=cv2.INTER_AREA)
    small_v = cv2.resize(valid.astype(np.uint8), size, interpolation=cv2.INTER_NEAREST) > 0
    tile = int(np.clip(min(size) // 14, 40, 96))
    search = int(np.clip(round(min(size) * 0.012), 6, 16))
    p_base, p_top, weights = _match_tiles(_normalised(small_b), _normalised(small_t), small_v, tile, search)
    if len(p_base) < 16:
        audit["residual_align"] = "few_tiles"
        return keep
    p_base /= scale
    p_top /= scale
    shift = p_top - p_base
    magnitude = np.hypot(shift[:, 0], shift[:, 1])
    audit["residual_p90"] = round(float(np.percentile(magnitude, 90)), 2)
    if float(np.percentile(magnitude, 90)) < 0.6:
        audit["residual_align"] = "aligned"
        return keep

    # Inverse map: base pixel -> donor pixel on the registered canvas.
    H, inliers = cv2.findHomography(p_base, p_top, cv2.RANSAC, max(1.5, 2.0 / scale))
    if H is None or inliers is None or int(inliers.sum()) < max(12, len(p_base) // 2):
        audit["residual_align"] = "no_fit"
        return keep
    inliers = inliers.ravel() > 0
    corners = np.float32([[[0, 0]], [[w, 0]], [[w, h]], [[0, h]]])
    moved = cv2.perspectiveTransform(corners, H) - corners
    limit = min(h, w) * 0.03
    if not np.isfinite(H).all() or float(np.hypot(moved[..., 0], moved[..., 1]).max()) > limit:
        audit["residual_align"] = "too_far"
        return keep
    fitted = cv2.perspectiveTransform(p_base.reshape(-1, 1, 2), H).reshape(-1, 2)
    residual = p_top - fitted
    rmag = np.hypot(residual[:, 0], residual[:, 1])
    good = rmag <= max(2.0, float(np.percentile(rmag, 90)) * 1.5)
    good &= rmag <= limit / 2

    cw = 24
    ch = max(24, round(24 * h / w))
    wt = np.zeros((ch, cw), np.float32)
    wx = np.zeros_like(wt)
    wy = np.zeros_like(wt)
    for (bx, by), (rx, ry), s in zip(p_base[good], residual[good], weights[good]):
        i, j = min(ch - 1, int(by / h * ch)), min(cw - 1, int(bx / w * cw))
        wt[i, j] += s
        wx[i, j] += rx * s
        wy[i, j] += ry * s
    density = float(wt.mean()) + 1e-6
    sw, fx, fy = _norm_conv_2d(wt, wx, wy, 1.6)
    sc, cx, cy = _norm_conv_2d(wt, wx, wy, 4.0)
    alpha = np.clip(sw / (0.6 * density), 0, 1)
    damp = np.clip(sc / (0.3 * density), 0, 1)
    fx = ((alpha * fx + (1 - alpha) * cx) * damp).astype(np.float32)
    fy = ((alpha * fy + (1 - alpha) * cy) * damp).astype(np.float32)

    ys, xs = np.mgrid[0:h, 0:w].astype(np.float32)
    den = H[2, 0] * xs + H[2, 1] * ys + H[2, 2]
    gx = (H[0, 0] * xs + H[0, 1] * ys + H[0, 2]) / den
    gy = (H[1, 0] * xs + H[1, 1] * ys + H[1, 2]) / den
    rx_full = cv2.resize(fx, (w, h), interpolation=cv2.INTER_CUBIC)
    ry_full = cv2.resize(fy, (w, h), interpolation=cv2.INTER_CUBIC)

    interp = _interp_flag(resample_filter)
    ax, ay = _precompute_grad_half(base_gray)
    score_mask = _resize_mask_to(valid, ax.shape)
    before = _grad_cosine_score_half(ax, ay, top_gray, score_mask)
    audit["residual_grad_before"] = round(before, 4)

    use_native = native is not None and matrix is not None
    if use_native:
        inv = np.linalg.inv(np.asarray(matrix, np.float64))
        nh, nw = native.shape[:2]

    def warp(mx, my):
        mx, my = mx.astype(np.float32), my.astype(np.float32)
        if use_native:
            d = inv[2, 0] * mx + inv[2, 1] * my + inv[2, 2]
            nx = ((inv[0, 0] * mx + inv[0, 1] * my + inv[0, 2]) / d).astype(np.float32)
            ny = ((inv[1, 0] * mx + inv[1, 1] * my + inv[1, 2]) / d).astype(np.float32)
            image = cv2.remap(native, nx, ny, interp, borderMode=cv2.BORDER_REPLICATE)
            inside = (nx >= 0) & (nx <= nw - 1) & (ny >= 0) & (ny <= nh - 1)
        else:
            image = cv2.remap(top, mx, my, interp, borderMode=cv2.BORDER_REPLICATE)
            inside = cv2.remap(coverage.astype(np.uint8), mx, my, cv2.INTER_NEAREST,
                               borderMode=cv2.BORDER_CONSTANT, borderValue=0) > 0
        return image, inside, mx, my

    best = None
    for name, (mx, my) in (("homography", (gx, gy)), ("smooth", (gx + rx_full, gy + ry_full))):
        image, inside, mx, my = warp(mx, my)
        score = _grad_cosine_score_half(ax, ay, cv2.cvtColor(image, cv2.COLOR_RGB2GRAY),
                                        score_mask & _resize_mask_to(inside, ax.shape))
        if best is None or score > best[0] + 0.002:
            best = (score, name, image, inside, mx, my)
    score, name, image, inside, mx, my = best
    audit["residual_grad_after"] = round(score, 4)
    if score <= before + 0.005:
        audit["residual_align"] = "no_gain"
        return keep
    prior = None
    if top_prior is not None:
        prior = cv2.remap(top_prior, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    audit["residual_align"] = name
    return image, inside, prior, audit
