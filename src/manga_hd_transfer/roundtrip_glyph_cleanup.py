"""Conservative source-pixel cleanup using detector masks as anchors, not ink."""
from __future__ import annotations

import cv2 as cv
import numpy as np

from .koharu_mask_codec import decode_mask
from .roundtrip_white_layer import _grow


def recover_glyphs(image, scope, payload, crop, page_shape, *, exclude=None):
    """Return an erasure mask, or None when there is insufficient support.

    Measure full original-pixel components before intersecting with write
    permission. This keeps a cut-off glyph whole and avoids following panel
    lines/neighbor text through the work-zone boundary.
    """
    if not isinstance(payload, dict) or not isinstance(payload.get('png'), str):
        return None
    if len(payload['png']) > 4_000_000:
        return None
    try:
        anchor = decode_mask(payload, page_shape)[crop] > 0
    except (ValueError, KeyError, TypeError, OverflowError, cv.error):
        return None
    if anchor.shape != scope.shape or anchor.sum() < 12 or not scope.any():
        return None
    if exclude is None:
        exclude = np.zeros_like(scope)
    usable = scope & ~exclude
    anchor &= usable
    if anchor.sum() < 12:
        return None
    # The detector may cut a stroke just before the terminal. Recovery follows
    # its actual connected pixels for a short distance, not a new rectangle.
    reach = int(np.clip(round(max(page_shape)*.0045), 8, 13))
    support = _grow(anchor, reach)
    ring = _grow(anchor, reach+5) & ~_grow(anchor, 3) & usable
    if ring.sum() < 24:
        return None
    gray = cv.cvtColor(image, cv.COLOR_RGB2GRAY).astype(np.int16)
    low, mid, high = np.percentile(gray[ring], [15, 50, 85])
    if high-low > 56:  # ambiguous background: leave to conservative caller
        return None
    contrast = max(19., (high-low)*.66+10)
    dark = (gray <= mid-contrast)
    light = (gray >= mid+contrast)
    core = np.zeros_like(scope)
    # Evaluate both polarities independently (white letters on charcoal and
    # black letters with a white rim on color are both legal).
    for candidate in (dark, light):
        n, ids, stats, _ = cv.connectedComponentsWithStats(candidate.astype(np.uint8), 8)
        touched = np.bincount(ids[anchor], minlength=n)
        nearby = np.bincount(ids[support], minlength=n)
        protected = np.bincount(ids[~usable], minlength=n)
        ww, hh, size = stats[:,2:].T
        accepted = (
            (size >= 2) & (size <= min(5500, max(240, .45*int(anchor.sum()))))
            & (touched >= np.maximum(2, .12*size)) & (nearby == size)
            & (protected == 0)
            & ~((np.maximum(ww, hh) > 42) & (np.minimum(ww, hh) <= 4))
        )
        accepted[0] = False
        core |= accepted[ids]
    if core.sum() < max(8,.018*anchor.sum()):
        return None
    # Keep antialiasing as well as the high-contrast cores, but only immediately
    # around the accepted lettering. In a flat color, use all channels so a
    # pale outline on pink isn't invisible to the luma threshold.
    neighborhood = _grow(core, max(1,min(3,round(max(page_shape)/1024))))
    paper = np.median(image[ring],axis=0)
    delta = np.max(np.abs(image.astype(np.int16)-paper),axis=2)
    clear = (core | (neighborhood & ((np.abs(gray-mid)>=max(7,contrast*.34)) | (delta>=15)))) & usable
    if clear.sum() > .45*scope.sum():
        return None
    return clear


def verified_flat_color(image, clear, scope):
    """Use a single fill color only if a broad, near-flat ring corroborates it."""
    ring = _grow(clear, 6) & ~_grow(clear, 1) & scope
    if ring.sum() < max(36, .3*clear.sum()):
        return None
    values = image[ring].astype(np.int16)
    color = np.rint(np.median(values,axis=0)).astype(np.uint8)
    near = (np.abs(values-color.astype(np.int16)).max(axis=1) <= 4)
    if near.mean() < .985:
        return None
    # All disconnected glyph groups need clean paper witnesses, not just
    # enough evidence next to the largest character.
    n, marks, stats, _ = cv.connectedComponentsWithStats(clear.astype(np.uint8), 8)
    for k,(x,y,w,h,area) in enumerate(stats[1:],1):
        if area<2:
            continue
        area_crop=np.s_[max(0,y-6):y+h+6,max(0,x-6):x+w+6]
        local=_grow(marks[area_crop]==k,6)&ring[area_crop]
        if local.sum()<max(6,.25*area) or np.mean(np.abs(image[area_crop][local].astype(np.int16)-color).max(axis=1)<=4)<.96:
            return None
    return color


def restore_smooth_outline_paper(source, filled, clear, scope):
    """Repair LaMa's halo on a well-supported tint gradient, never on texture."""
    if clear.sum() < 24:
        return 0
    h,w=clear.shape
    yy,xx=np.indices((h,w))
    X=(xx-(w-1)/2)/max(w,1)
    Y=(yy-(h-1)/2)/max(h,1)
    design=np.stack([np.ones_like(X), X, Y, X*X, X*Y, Y*Y],axis=-1)
    rgb=source.astype(np.int16)
    chroma=rgb.max(2)-rgb.min(2)
    witnesses=scope & ~_grow(clear,5) & (chroma>=16) & (rgb.min(2)>=75)
    if witnesses.sum() < max(96,.25*clear.sum()):
        return 0
    # Reject high-frequency net dots and drawing lines before fitting a tint.
    nearby=cv.GaussianBlur(source,(5,5),0).astype(np.int16)
    smooth=(np.abs(rgb-nearby).max(2)<=5)
    if np.mean(smooth[witnesses])<.88:
        return 0
    witnesses &= smooth
    if witnesses.sum() < max(96,.25*clear.sum()):
        return 0
    a=design[witnesses]
    b=rgb[witnesses]
    fit,_,rank,_=np.linalg.lstsq(a,b,rcond=None)
    if rank<6:
        return 0
    resid=np.abs(a@fit-b).max(1)
    inlier=resid<=8
    if inlier.mean()<.88 or np.percentile(resid,85)>7:
        return 0
    fit,_,rank,_=np.linalg.lstsq(a[inlier],b[inlier],rcond=None)
    if rank<6 or np.abs(fit[1:]).max()>180:
        return 0
    prediction=design@fit
    good=np.zeros_like(witnesses);good[witnesses]=inlier
    reach=cv.distanceTransform((~good).astype(np.uint8),cv.DIST_L2,5)<=21
    # Demand nearby evidence from both sides in at least one direction.
    def both(k,edge):
        g=good.astype(np.uint8)
        return ((cv.dilate(g,k,anchor=edge)>0) &
                (cv.dilate(g,k,anchor=(k.shape[1]-1-edge[0],k.shape[0]-1-edge[1]))>0))
    if min(h,w)<21:
        return 0
    cross=both(np.ones((5,41),np.uint8),(0,2)) | both(np.ones((41,5),np.uint8),(2,0))
    protect=(scope & ~_grow(clear,1) & (np.abs(rgb-prediction).max(2)>24))
    update=clear & reach & cross & ~_grow(protect,3) & (np.abs(filled.astype(np.int16)-prediction).max(2)>=8)
    filled[update]=np.rint(prediction[update]).clip(0,255).astype(np.uint8)
    return int(update.sum())


def witnessed_model_mask(scope, payload, crop, page_shape, *, blocked=None):
    """A separate opt-in route for busy art with a compact detector glyph mask.

    Inspired by Koharu's detection/cleanup separation. Only the detected
    silhouette and a three-pixel edge allowance are admitted, never a whole
    glyph bounding rectangle. No weak foreground-colour guesses are used.
    """
    if not isinstance(payload,dict) or not isinstance(payload.get("png"),str) or len(payload["png"])>4_000_000:
        return None
    try:
        page=decode_mask(payload,page_shape)>0
    except (ValueError,KeyError,TypeError,OverflowError,cv.error):
        return None
    if np.count_nonzero(page)<22:
        return None
    yy,xx=np.nonzero(page)
    footprint=(np.ptp(xx)+1)*(np.ptp(yy)+1)
    # Large effects often overlap a person or frame. Leave them for review, not
    # a larger blind inpaint; the detector itself may include part of the art.
    if footprint>min(145000,.105*page.size):
        return None
    region=page[crop]
    if region.shape!=scope.shape:
        return None
    allowed=scope if blocked is None else scope&~blocked
    kept=region&allowed
    n=int(kept.sum())
    if n<22 or n<.87*page.sum() or n>.70*max(1,allowed.sum()):
        return None
    mask=(cv.dilate(kept.astype(np.uint8),np.ones((7,7),np.uint8))>0)&allowed
    if mask.sum()>.82*max(1,allowed.sum()):
        return None
    return mask


def segmented_model_mask(image, scope, payload, crop, page_shape, *, blocked=None):
    """Admit corroborated islands independently; never cut a risky island into tiles.

    The detector remains the authority for where to look. Local ink/contrast,
    intact ownership and bounded component geometry decide where to write.
    The second return value counts sizeable islands still needing review.
    """
    if not isinstance(payload, dict) or not isinstance(payload.get('png'), str) or len(payload['png']) > 4_000_000:
        return None, 0
    try:
        page = decode_mask(payload, page_shape) > 0
    except (ValueError, KeyError, TypeError, OverflowError, cv.error):
        return None, 0
    raw = page[crop]
    if raw.shape != scope.shape or not raw.any():
        return None, 0
    allowed = scope if blocked is None else scope & ~blocked
    n, ids, stats, _ = cv.connectedComponentsWithStats(raw.astype(np.uint8), connectivity=8)
    gray = cv.cvtColor(image, cv.COLOR_RGB2GRAY).astype(np.int16)
    unit = float(np.clip(max(page_shape) / 1400, .6, 3.0))
    core_min = max(26, round(55 * unit**2))
    if n > 512:
        return None, 0
    take = np.zeros(n, bool)
    deferred = np.zeros(n, bool)
    halo = max(2, round(3 * unit))
    kernel = np.ones((2*halo+1, 2*halo+1), np.uint8)
    for i, (x,y,w,h,area) in enumerate(stats[1:],1):
        if area < core_min:
            continue
        deferred[i] = True
        # Connected oversize/branchy groups can include the actual drawing:
        # do not split spatially and erase the crossing by accident.
        if (area > 11500*unit**2 or w*h > 64000*unit**2 or
                min(w,h)<3*unit or max(w,h)>330*unit or
                (max(w,h)>100*unit and area/(w*h)>.76)):
            continue
        pad = 3*halo+1
        local = np.s_[max(0,y-pad):y+h+pad,max(0,x-pad):x+w+pad]
        core = ids[local] == i
        permit = allowed[local]
        if not np.all(permit[core]):
            continue
        close = (cv.dilate(core.astype(np.uint8),kernel)>0)
        ring = _grow(core, pad) & ~close & permit & ~raw[local]
        if ring.sum() < max(24, .12*area):
            continue
        ink = gray[local][core]
        context = gray[local][ring]
        # Reject a flat patch mistaken for lettering. Either ink polarity is
        # allowed, including strongly contrasting black-and-white rim pairs.
        center = np.median(context)
        opposing = np.mean(np.abs(ink-center)>=32)
        if opposing < .25:
            continue
        take[i] = True
        deferred[i] = False
    if not take.any():
        return None, int(deferred.sum())
    guard = ~(cv.dilate(deferred[ids].astype(np.uint8),kernel)>0)
    core = take[ids]
    # A safe island that meets a deferred one after expansion is kept whole,
    # but its expansion is never allowed to write into the deferred island.
    clear = (cv.dilate(core.astype(np.uint8),kernel)>0) & allowed & (guard | core)
    if clear.sum() > min(50000*unit**2, .40*allowed.sum()):
        return None, int(deferred.sum()+take.sum())
    return clear, int(deferred.sum())
