"""Remove original anti-aliased rims without importing a return's white paper.

All operations are per-region, and only verified original pixels are witnesses.
"""
from __future__ import annotations

import cv2 as cv
import numpy as np


def _dilate(mask: np.ndarray, radius: int) -> np.ndarray:
    kernel = cv.getStructuringElement(cv.MORPH_ELLIPSE, (2 * radius + 1,) * 2)
    return cv.dilate(mask.astype(np.uint8), kernel) > 0


def _tone_witness(source: np.ndarray, ignored: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Estimate paper from opposite sides; do not interpolate along artwork."""
    value = source.astype(np.float32)
    valid = (~ignored).astype(np.float32)
    val = value * valid[..., None]
    sq = value**2 * valid[..., None]

    def side(size, anchor):
        def filt(x):
            return cv.boxFilter(x, -1, size, anchor=anchor, normalize=False,
                                borderType=cv.BORDER_CONSTANT)
        count = filt(valid)
        denom = np.maximum(count, 1)[..., None]
        mean = filt(val) / denom
        variance = np.maximum(0, filt(sq) / denom - mean**2).max(axis=2)
        return count, mean, variance

    axes = []
    for size, a, b in (((29, 1), (28, 0), (0, 0)), ((1, 29), (0, 28), (0, 0))):
        lc, lm, lv = side(size, a)
        rc, rm, rv = side(size, b)
        score = np.abs(lm - rm).max(axis=2) + .35 * np.sqrt(np.maximum(lv, rv))
        ok = (lc >= 7) & (rc >= 7) & (lv <= 100) & (rv <= 100) & (score <= 14)
        axes.append((.5 * (lm + rm), ok, score))
    (h, ho, hs), (v, vo, vs) = axes
    agree = np.abs(h - v).max(axis=2) <= 12
    usable = (ho & vo & agree) | (ho & ~vo & (hs <= 8)) | (vo & ~ho & (vs <= 8))
    return np.where((ho & ~vo)[..., None], h, np.where((vo & ~ho)[..., None], v, .5*(h+v))), usable



def _compact_colored_paper(source, clear, box, luminance, local_floor):
    """Find agreeing surrounding color when rows/columns are blocked by text."""
    x, y, w, h = box
    side = 19
    l, t, r, b = max(0, x-side), max(0, y-side), min(source.shape[1],x+w+side), min(source.shape[0],y+h+side)
    window = np.s_[t:b, l:r]
    rgb = source[window]
    yy, xx = np.ogrid[t:b, l:r]
    dx, dy = xx-(x+(w-1)/2), yy-(y+(h-1)/2)
    angles = np.mod(np.rint(np.arctan2(dy,dx)*4/np.pi).astype(np.int8),8)
    radius = np.hypot(dx,dy)
    contrast = luminance[window].astype(np.int16)-local_floor[window]
    paper = (~_dilate(clear[window], 3) & (contrast < 9)
             & (rgb.min(axis=2) >= 96) & (np.ptp(rgb,axis=2) >= 16)
             & (radius >= max(w,h)/2+2) & (radius <= 23))
    pixels=rgb[paper].astype(np.int16)
    if len(pixels) < 48:
        return None
    median=np.median(pixels,axis=0)
    if np.ptp(median) < 21:
        return None
    consistent = np.abs(pixels-median).max(axis=1) <= 13
    if consistent.mean() < .77:
        return None
    sectors=np.bincount(angles[paper][consistent],minlength=8) >= 6
    if sectors.sum() < 3 or not np.any(sectors & np.roll(sectors,4)):
        return None
    return median

def recover_original_rim(source: np.ndarray, clear: np.ndarray, scope: np.ndarray,
                         dark_core: np.ndarray) -> np.ndarray:
    """Add only bright, locally anomalous source-rim pixels connected to the mask."""
    # A white rim can be too far from the dark core to satisfy a dark threshold,
    # and JPEG antialiasing can remove the bright-neutral signature at its edge.
    # Get the expected paper from untouched space, including just outside the
    # review rectangle (read-only). Exclude both the initial mask and visible rim.
    guarded = _dilate(clear, 4)
    prior, usable = _tone_witness(source, guarded)
    rgb = source.astype(np.float32)
    light = rgb.mean(axis=2) - prior.mean(axis=2)
    chroma_drop = np.ptp(prior, axis=2) - np.ptp(rgb, axis=2)
    candidates = (scope & usable & ~clear & _dilate(clear, 5) & _dilate(dark_core, 14)
                  & (source.min(axis=2) >= 155)
                  & ((light >= 13) | ((light >= 7) & (chroma_drop >= 14))))
    n, ids, stats, _ = cv.connectedComponentsWithStats(candidates.astype(np.uint8), connectivity=8)
    touches = np.bincount(ids[_dilate(clear, 2)], minlength=n)
    # Do not follow a bright border/flash crossing the selection.
    near = np.bincount(ids[scope & _dilate(~scope, 2)], minlength=n)
    x, y, w, h, size = stats.T
    accept = ((touches > 0) & (near == 0) & (size >= 2) & (size <= 2500)
              & ~((np.minimum(w, h) <= 4) & (np.maximum(w, h) >= 44)))
    accept[0] = False
    expanded = accept[ids]
    # Large groups can enclose faint islands with no opposite-side witnesses.
    # Only fill tiny fully enclosed bright holes, not every hole or a rectangle.
    _, gaps, gap_stats, _ = cv.connectedComponentsWithStats((~clear).astype(np.uint8))
    for i, (gx, gy, gw, gh, ga) in enumerate(gap_stats[1:], 1):
        if not (2 <= ga <= 160 and max(gw, gh) <= 23
                and gx > 0 and gy > 0 and gx+gw < clear.shape[1] and gy+gh < clear.shape[0]):
            continue
        clip = np.s_[gy:gy+gh, gx:gx+gw]
        hole = gaps[clip] == i
        if np.all(scope[clip][hole]) and np.mean(source[clip].min(axis=2)[hole] >= 214) >= .8:
            expanded[clip] |= hole

    # Reclaim compact bright punctuation tails cut off by the dark-core
    # threshold. Top-hat supplies contrast evidence, *not* fill colors.
    luminance = cv.cvtColor(source, cv.COLOR_RGB2GRAY)
    local_floor = cv.morphologyEx(luminance, cv.MORPH_OPEN,
                                 cv.getStructuringElement(cv.MORPH_ELLIPSE, (19, 19)))
    bright = ((luminance.astype(np.int16) - local_floor >= 12)
              & (source.min(axis=2) >= 232) & (np.ptp(source, axis=2) <= 24) & scope & ~clear)
    _, marks, parts, _ = cv.connectedComponentsWithStats(bright.astype(np.uint8))
    distance = cv.distanceTransform((~clear).astype(np.uint8), cv.DIST_L2, 5)
    edge = scope & _dilate(~scope, 1)
    for i, (mx, my, mw, mh, ma) in enumerate(parts[1:], 1):
        if not (16 <= ma <= 250 and min(mw, mh) >= 4 and max(mw, mh) <= 24):
            continue
        clip = np.s_[my:my+mh, mx:mx+mw]
        blob = marks[clip] == i
        dd = distance[clip][blob]
        if dd.min() > 2.5 or dd.max() > 15 or np.any(edge[clip][blob]):
            continue
        ordinary = np.mean((usable & (light >= 10))[clip][blob]) >= .22
        if not ordinary:
            # A tight pair of old columns can block all straight witnesses.
            # Accept this bright island only if surrounding colored paper
            # agrees across opposite sectors and the bright island lost color.
            paper = _compact_colored_paper(source, clear, (mx,my,mw,mh),luminance,local_floor)
            if paper is None or not np.ptp(paper)-np.median(np.ptp(source[clip][blob],axis=1)) >= 16:
                continue
            if np.median(luminance[clip][blob]) - float(np.mean(paper)) < 8:
                continue
        expanded[clip] |= blob
    if expanded.sum() > .65 * clear.sum():
        return clear
    return clear | expanded


def restore_verified_tone(source: np.ndarray, repaired: np.ndarray, clear: np.ndarray) -> int:
    """After real LaMa, correct only confidently flat paper, never a whole box."""
    if not clear.any():
        return 0
    tone, verified = _tone_witness(source, _dilate(clear, 4))
    diff = np.abs(repaired.astype(np.float32) - tone).max(axis=2)
    use = clear & verified & (diff >= 6)
    repaired[use] = np.uint8(np.rint(np.clip(tone[use], 0, 255)))
    return int(use.sum())


def restore_colored_plane(source: np.ndarray, repaired: np.ndarray, clear: np.ndarray) -> int:
    """Correct small model smudges on proven pastel gradients, inside LaMa's mask."""
    h,w=clear.shape
    if not clear.any() or min(h,w)<20:
        return 0
    guarded=_dilate(clear,5)
    colorful=(~guarded & (source.min(axis=2)>=130) & (np.ptp(source,axis=2)>=16)
              & (np.ptp(source,axis=2)<=120))
    yy,xx=np.nonzero(colorful)
    if len(yy)<max(100,.10*clear.sum()):
        return 0
    rgb=source[yy,xx].astype(np.float32)
    median=np.median(rgb,axis=0)
    if np.ptp(median)<18:
        return 0
    cluster=np.abs(rgb-median).max(axis=1)<=16
    if cluster.mean()<.83:
        return 0
    xx,yy,rgb=xx[cluster],yy[cluster],rgb[cluster]
    lattice=lambda x,y: np.column_stack((np.ones_like(x),x/max(w-1,1)-.5,y/max(h-1,1)-.5))
    a=lattice(xx,yy)
    if min(np.ptp(a[:,1]),np.ptp(a[:,2])) < .38:
        return 0
    plane,_,rank,_=np.linalg.lstsq(a,rgb,rcond=None)
    if rank<3:
        return 0
    residual=np.abs(a@plane-rgb).max(axis=1)
    inliers=residual<=8
    if inliers.mean()<.85 or np.percentile(residual,85)>7:
        return 0
    plane=np.linalg.lstsq(a[inliers],rgb[inliers],rcond=None)[0]
    if np.max(np.abs(plane[1:]))>59:
        return 0
    # Only extrapolate across nearby old lettering, not across an area with
    # a contrasting drawing, panel edge, or long unsupported gap.
    good=np.zeros_like(clear);good[yy[inliers],xx[inliers]]=True
    inner=clear & (cv.distanceTransform((~good).astype(np.uint8),cv.DIST_L2,5)<=28)
    grid_y,grid_x=np.indices(clear.shape)
    full=(lattice(grid_x.ravel(),grid_y.ravel())@plane).reshape(h,w,3)
    boundary=(~clear)&(np.abs(source.astype(np.float32)-full).max(axis=2)>=24)
    inner &= ~_dilate(boundary,4)
    delta=np.abs(repaired.astype(np.float32)-full).max(axis=2)
    # Pixel correction only for local differences from the model; no blanket
    # flattening. A very dark structure can be a real inked line.
    mask=inner&(delta>=10)&(repaired.min(axis=2)>=66)
    repaired[mask]=np.rint(full[mask]).clip(0,255).astype(np.uint8)
    return int(mask.sum())
