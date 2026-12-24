"""Isolate returned coloured sound effects, not surrounding white or line art."""
from __future__ import annotations

import cv2 as cv
import numpy as np


def _traversing_neutral_lines(low, chroma):
    h, w = low.shape
    side = min(h, w)
    out = np.zeros((h, w), np.uint8)
    if side < 55:
        return out
    core = ((low < 110) & (chroma < 18)).astype(np.uint8)
    lines = cv.HoughLinesP(core, 1, np.pi / 180., max(24, min(34, round(.13 * side))),
                           minLineLength=max(43, round(.67 * side)), maxLineGap=24)
    if lines is None:
        return out
    for x0, y0, x1, y1 in lines.reshape(-1, 4):
        # Demand independent evidence near two opposite crop edges. A long
        # dash, punctuation or lettering partly inside the crop isn't a line.
        x_extent = min(x0, x1) <= .08*w and max(x0, x1) >= .92*w
        y_extent = min(y0, y1) <= .08*h and max(y0, y1) >= .92*h
        if (x_extent and abs(y1-y0) <= .28*abs(x1-x0)) or (y_extent and abs(x1-x0) <= .28*abs(y1-y0)):
            cv.line(out, (int(x0), int(y0)), (int(x1), int(y1)), 1, 11)
    return out

def colored_sfx_scope(donor, requested, permitted, *, anchor=None, strict=False):
    """Return local glyph support, or None without reliable colour ink.

    Supply white-return RGB with read-only context around the requested
    selection. Permitted is the ownership fence, e.g. no adjacent boxes or
    balloon edge. Do not include a backing-plate gradient veto: lettering can
    cross artwork without borrowing it as part of the glyph. In automatic
    use, anchor should be this box's original scope. This is not an erase or
    opaque paste mask; the caller still separates letter ink from white.
    """
    if not requested.any():
        return None
    low = donor.min(axis=2)
    chroma = donor.max(axis=2) - low
    seeds = (chroma >= 27) & (low < 233)
    candidate = low < 239
    anchor = requested if anchor is None else anchor & requested
    n, labels, stats, _ = cv.connectedComponentsWithStats(candidate.astype(np.uint8), connectivity=8)
    ink = np.zeros_like(requested)
    seed_count = np.bincount(labels[seeds], minlength=n)
    observed = np.bincount(labels[seeds & anchor & permitted], minlength=n)
    chosen = np.flatnonzero((seed_count >= 9) & (observed >= np.maximum(6, .10 * seed_count)))
    chosen = chosen[chosen != 0]
    good = 0
    lines = None
    core_black = (low < 100) & (chroma < 27)
    dist_to_black = cv.distanceTransform((~core_black).astype(np.uint8), cv.DIST_L2, 5) if core_black.any() else None
    for i in chosen:
        x, y, w, h, size = stats[i]
        lc = np.s_[y:y+h, x:x+w]
        component = labels[lc] == i
        selection = requested[lc]
        allowed = permitted[lc]
        cs = component & seeds[lc]
        if np.count_nonzero(cs & ~(selection & allowed)) > max(3, .012 * seed_count[i]):
            if strict:
                return None
            # A neighbouring box or the selection edge would cut into the
            # actual coloured letter. Don't take a truncated colour group.
            continue
        if dist_to_black is not None and seed_count[i] < .16 * size:
            # A thin chromatic edge fringe (e.g. JPEG/AI color bleed hugging a
            # neutral black outline) is not a coloured lettering face. Skipping
            # it here prevents the rim fallback from slicing off the opposite
            # side of the glyph outline.
            black_count = int(np.count_nonzero(component & core_black[lc]))
            if black_count >= .40 * size and np.percentile(dist_to_black[lc][cs], 95) <= 3.0:
                continue
        good += int(np.count_nonzero(cs & selection & allowed))
        closed = (x > 0 and y > 0 and x+w < low.shape[1] and y+h < low.shape[0]
                  and np.array_equal(component, component & selection & allowed))
        dist = cv.distanceTransform((~cs).astype(np.uint8), cv.DIST_L2, 5)
        if closed and seed_count[i] >= max(10, .16 * size):
            # An intact component may retain its full dark outline, including
            # small stroke tips barely connected to the chromatic face.
            limit = max(6., min(16., .19 * min(w, h)))
            maximum = np.max(dist[component], initial=0)
            if maximum > limit:
                if lines is None:
                    lines = _traversing_neutral_lines(low, chroma)
                # Light-blue/white style faces can fade to near neutral at
                # thick terminals or at a detached exclamation dot. Keep
                # their full enclosing outline if no independent line crosses
                # the component. The wider radius is never a paint mask.
                no_traversing_line = not np.any(component & (lines[lc] > 0))
                if no_traversing_line:
                    limit = max(limit, min(46., .25 * min(w, h)))
            if maximum <= limit:
                ink[lc] |= component
                continue
        # The component can include a line joined by only a few pixels. Keep
        # only the rim immediately adjacent to colour; never flood that line.
        radius = max(3., min(10., .115 * min(w, h)))
        if lines is None:
            lines = _traversing_neutral_lines(low, chroma)
        rim = (dist <= radius) & (~lines[lc].astype(bool) | (dist <= min(3.5, radius)))
        ink[lc] |= component & selection & allowed & rim
    if good < 35 or np.count_nonzero(ink & seeds) < 35:
        return None
    # Give downstream counter/face algorithms enclosed whitespace, without
    # admitting an excluded ink branch by proximity or filling it as ink.
    contours, _ = cv.findContours(ink.astype(np.uint8), cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE)
    support = cv.drawContours(np.zeros(ink.shape, np.uint8), contours, -1, 1, -1) > 0
    return ((support & ~candidate) | ink) & requested & permitted


def page_colored_sfx_scope(donor, coverage, region, edit, regions, *, free_manual=False):
    """Choose a local read window and recover one attributable colour group."""
    from .roundtrip_focus import focus_alpha,pad
    from .roundtrip_direct_donor_scope import _local_requested
    from .roundtrip_geometry import bounds
    if region.get('export_kind')!='tight_sfx' or region.get('export_outline') or region.get('focus_review'):
        return None
    h,w=coverage.shape
    ctx=region['gemini_context_bbox_xyxy']
    a,b,c,d=ctx
    if not (0<=a<c<=w and 0<=b<d<=h):return None
    size=max(c-a,d-b)
    radius=max(20,min(70,round(.20*size)))
    ownshape=region.get('shape') or region['bbox_xyxy']
    shape=edit.get('donor')
    explicit=False
    if shape and shape!=ownshape:
        l,t,r,v=bounds(shape)
        reach=max(64,min(180,round(.10*min(w,h)))) if edit.get('allow_donor_extension') is True else radius
        contained=(a-reach<=l and b-reach<=t and r<=c+reach and v<=d+reach)
        intersects=(l<c and r>a and t<d and v>b)
        explicit=(contained or (free_manual and edit.get('allow_donor_extension') is True)) and (intersects or edit.get('allow_donor_extension') is True)
    manual=edit.get('allow_donor_extension') is True
    if manual and not explicit:return None
    requested_shape=shape if explicit else pad(ctx,w,h,radius)
    l,t,r,v=pad(bounds(requested_shape),w,h,14)
    if manual and free_manual:
        from .roundtrip_area_budget import budget_error_message,within_roi_budget
        if not within_roi_budget(r-l,v-t):
            raise ValueError(budget_error_message('拟声词取字范围'))
    win=np.s_[t:v,l:r]
    request=_local_requested(requested_shape,win)
    if manual:
        if free_manual:
            from .roundtrip_area_budget import roi_pixel_budget
            limit=roi_pixel_budget()
        else:
            limit=min(8_000_000,max(2400,6*(c-a)*(d-b)))
        if request.sum()>limit:return None
    anchor=np.zeros_like(request)
    ox,oy,ex,ey=max(a,l),max(b,t),min(c,r),min(d,v)
    if ox<ex and oy<ey:
        old=focus_alpha(region,ownshape,ctx,w,h)>0
        anchor[oy-t:ey-t,ox-l:ex-l]=old[oy-b:ey-b,ox-a:ex-a]&coverage[oy:ey,ox:ex]
    if not anchor.any() and not explicit:return None
    permit=request.copy()
    for peer in regions:
        if peer['id']==region['id']:continue
        px,py,pu,pv=peer.get('gemini_context_bbox_xyxy') or peer['bbox_xyxy']
        ox,oy,ex,ey=max(px,l),max(py,t),min(pu,r),min(pv,v)
        if ox>=ex or oy>=ey:continue
        other=focus_alpha(peer,peer.get('shape') or peer['bbox_xyxy'],(px,py,pu,pv),w,h)>0
        own=anchor[oy-t:ey-t,ox-l:ex-l]
        fence=other[oy-py:ey-py,ox-px:ex-px]
        permit[oy-t:ey-t,ox-l:ex-l] &= ~fence | own
    support=colored_sfx_scope(donor[win],request,permit,anchor=None if explicit else anchor,strict=manual)
    if support is None:return None
    core=donor[win].min(2)<225
    retained=int(np.count_nonzero(support&core))
    added=int(np.count_nonzero(support&core&~anchor))
    removed=int(np.count_nonzero(anchor&core&~support))
    if not manual and (added<max(18,.010*retained) and removed<max(85,.015*retained)):
        # Even if the old rectangle covers the full group, it may still
        # contain panel fragments. Prefer the isolated glyphs when their
        # chromatic evidence accounts for virtually all in-box dark ink.
        p=donor[win]
        chromatic=(np.ptp(p,axis=2)>=27)&core
        old_total=np.count_nonzero(anchor&core)
        strong_group=(retained>=300 and np.count_nonzero(support&chromatic)>=.28*retained
                      and np.count_nonzero(support&core&anchor)>=.95*old_total)
        if not strong_group:
            return None
    # On unattended imports, a new part of a glyph must be close to its old
    # owner. Never use the rectangle itself as write permission.
    local=donor[win]
    low=local.min(axis=2)
    chroma=local.max(axis=2)-low
    # Discard only proven donor divider ink, not the destination’s line art.
    # A wider overlapping box must not copy it back after this tight SFX box
    # already extracted the whole glyph without the divider.
    line=_traversing_neutral_lines(low,chroma)
    line=cv.dilate(line,np.ones((5,5),np.uint8))>0
    foreign_line=line&(chroma<24)&~support
    return win,anchor,support,foreign_line


def opaque_gradient_faces(donor, owned):
    """Retain the pale part of a real tinted fill without importing paper.

    A white matte cannot represent opaque light-blue or pale-pink artwork
    correctly. Recover a cavity only if a local closed glyph rim owns it and
    a substantial share is tinted. Empty letter counters and page paper stay
    transparent. Opacity is limited to the already-owned glyph footprint.
    """
    low=donor.min(2)
    chroma=np.ptp(donor,axis=2)
    # Separate the dark rim from the gradient (even where the blue starts
    # quite saturated); the absolute gray criterion leaves a pale cavity.
    gray=cv.cvtColor(donor,cv.COLOR_RGB2GRAY)
    rim=owned & (gray<100)
    rim=cv.morphologyEx(rim.astype(np.uint8),cv.MORPH_CLOSE,
                       cv.getStructuringElement(cv.MORPH_ELLIPSE,(3,3)))>0
    n,labels,stats,_=cv.connectedComponentsWithStats((~rim).astype(np.uint8),connectivity=8)
    counts=lambda m:np.bincount(labels[m],minlength=n)
    l,t,w,h,a=stats.T
    owned_count=counts(owned)
    tinted=counts(owned&(chroma>=17)&(low<232))
    pale=counts(owned&(gray>=190))
    good=(a>=18)&(l>0)&(t>0)&(l+w<owned.shape[1])&(t+h<owned.shape[0])
    good&=(owned_count>=.89*a)&(tinted>=np.maximum(9,.18*a))
    good&=(pale>=.08*a)
    good[0]=False
    return owned & good[labels]
