"""Manual donor scopes for direct transparent white-return paste.

A manual polygon or box selects text without depending on the detector's
default translation rectangle. Only the per-region extension opt-in can lift
a locally displaced group beyond the normal export context. No selection here
extends original text removal.
"""
from __future__ import annotations

import cv2 as cv
import numpy as np

from .roundtrip_composite import mask_for
from .roundtrip_geometry import bounds, is_polygon
from .roundtrip_registration import white_layer_bubble
from .roundtrip_translation_guide import added_outline


def manual_direct_donor_scope(source, donor, coverage, region, edit, *, imported=None):
    """None means no manual edit. Otherwise return (existing crop, local mask).

    Bubble growth beyond its detected shape requires an imported clean plate
    and a verified original balloon. For tight SFX, a manually enlarged donor
    box may recover clipped translated strokes, but only within the explicit
    box, the region context and export coverage. No source-erasure scope is
    granted by this function.
    """
    old_shape = region.get('shape') or region['bbox_xyxy']
    shape = edit.get('donor')
    if not shape or shape == old_shape:
        return None
    x,y,u,v = region['gemini_context_bbox_xyxy']
    from .roundtrip_area_budget import budget_error_message,within_roi_budget
    if not within_roi_budget(u-x,v-y):
        raise ValueError(budget_error_message('取字范围'))
    window = np.s_[y:v,x:u]
    local_shape = lambda q: (np.asarray(q,np.int32) - ([x,y] if is_polygon(q) else [x,y,x,y])).tolist()
    crop = donor[window]
    requested = (mask_for(crop.shape,local_shape(shape)) > 0) & coverage[window]
    old = mask_for(crop.shape,local_shape(old_shape)) > 0
    if not np.any(requested & old):
        # A stale/misassigned donor rectangle must not suppress the safe
        # automatic scope. The caller falls back to the original exported
        # region, which cannot expand into neighboring artwork.
        return None
    outline = region.get('export_outline')
    if region.get('export_kind') != 'koharu_bubble' or not outline:
        # Explicitly resized tight-SFX donor boxes must be allowed to reach
        # translated strokes just outside the original detector rectangle.
        # `requested` is already fenced by both the user's shape and export
        # coverage; source clearing remains independently tied to old glyphs.
        if region.get('export_kind') == 'tight_sfx':
            return window, requested
        # Open dialogue text can be narrowed manually, not extended into art.
        return window, requested & old

    reference = mask_for(crop.shape,local_shape(outline)) > 0
    margin = cv.getStructuringElement(cv.MORPH_ELLIPSE, (11,11))
    safe = cv.erode(reference.astype(np.uint8), margin, borderType=cv.BORDER_CONSTANT, borderValue=0)>0
    pick = requested & safe
    sg = cv.cvtColor(source[window],cv.COLOR_RGB2GRAY)
    dg = cv.cvtColor(crop,cv.COLOR_RGB2GRAY)
    a,b,c,d=region['bbox_xyxy']
    center=((b+d)//2-y,(a+c)//2-x)
    found = white_layer_bubble(sg,dg,reference,center)
    if found is None:
        found = white_layer_bubble(sg,dg,reference,center,close=23,strict=True)
    if found is not None:
        donor_safe = cv.erode(found[0].astype(np.uint8),margin,borderType=cv.BORDER_CONSTANT,borderValue=0)>0
        pick &= donor_safe
        safe &= donor_safe

    # An independently drawn inner ring can be wholly inside the original
    # contour. Reject that ambiguous request rather than copying the new art.
    if found is None and added_outline(source[window],crop,bounds(local_shape(shape)),allowed=pick):
        return window, np.zeros_like(pick)

    # Guard each connected ink stroke, not just its center. A 3x3 closure
    # catches tiny JPEG/AA discontinuities in a redrawn border without filling
    # disconnected writing. The labels are a veto only, never paint coverage.
    ink=crop.min(axis=2)<225
    bridge=cv.morphologyEx(ink.astype(np.uint8),cv.MORPH_CLOSE,np.ones((3,3),np.uint8))
    _,labels=cv.connectedComponents(bridge,connectivity=8)
    # Original boundary, returned boundary and export are all hard limits.
    forbidden=np.unique(labels[~safe|~coverage[window]])
    forbidden=forbidden[forbidden!=0]
    if forbidden.size:
        pick &= ~np.isin(labels,forbidden)

    if imported is None:
        if found is None:
            # No independently corroborated return outline: match the old
            # safe fallback on uncleaned originals.
            return window, pick & old
        return window, pick & old

    # Imported-clean extension must land on bright, locally even background,
    # and must not suppress an existing art edge just outside the added ink.
    plate=cv.cvtColor(imported[window],cv.COLOR_RGB2GRAY)
    plate_edge=cv.morphologyEx(plate,cv.MORPH_GRADIENT,np.ones((3,3),np.uint8))>24
    plate_edge=cv.dilate(plate_edge.astype(np.uint8),np.ones((3,3),np.uint8))>0
    bright_flat=(plate>=209)&~plate_edge
    added=pick&~old
    hits=np.unique(labels[added & ink & ~bright_flat])
    hits=hits[hits!=0]
    if hits.size:
        # Never take only half a glyph at the boundary of an art edge.
        pick &= ~np.isin(labels,hits)
    return window, pick & (old|bright_flat)


def _local_requested(shape, window):
    """Rasterize a full-page rectangle/polygon without negative slicing."""
    sy,sx=window
    x,y,u,v=sx.start,sy.start,sx.stop,sy.stop
    local=(np.asarray(shape,np.int32)-([x,y] if is_polygon(shape) else [x,y,x,y])).tolist()
    if is_polygon(shape):
        return mask_for((v-y,u-x),local)>0
    a,b,c,d=local
    out=np.zeros((v-y,u-x),bool)
    if min(v-y,d)>max(0,b) and min(u-x,c)>max(0,a):
        out[max(0,b):min(v-y,d),max(0,a):min(u-x,c)]=True
    return out


def _foreign_box(ink, support):
    """A new closed rectangular panel is not an open-area glyph."""
    contours,tree=cv.findContours(cv.morphologyEx(ink.astype(np.uint8),cv.MORPH_CLOSE,
                                                  np.ones((3,3),np.uint8)),cv.RETR_TREE,cv.CHAIN_APPROX_SIMPLE)
    if tree is None:
        return False
    for i,contour in enumerate(contours):
        child=tree[0,i,2]
        if child<0 or tree[0,i,3]>=0:
            continue
        x,y,w,h=cv.boundingRect(contour)
        area=cv.contourArea(contour)
        if min(w,h)<18 or area<max(380,.46*support.sum()) or area<.87*w*h:
            continue
        corners=cv.approxPolyDP(contour,.022*cv.arcLength(contour,True),True)
        if len(corners)!=4 or cv.contourArea(contours[child])<.68*area:
            continue
        ring=cv.drawContours(np.zeros(ink.shape,np.uint8),contours,i,1,1)>0
        if np.count_nonzero(ring&support)>=.5*ring.sum():
            return True
    return False


def _manual_extension_ink(donor, requested, permitted, edit):
    """Keep complete ink components, excluding art, frame edges and JPG noise."""
    candidate=donor.min(axis=2)<238
    core=donor.min(axis=2)<225
    if (not requested.any() or np.count_nonzero(core&requested)<12
            or np.mean(donor.min(axis=2)[requested]>=232)<.38
            or _foreign_box(core,requested)):
        return np.zeros_like(requested)
    n,labels,stats,_=cv.connectedComponentsWithStats(candidate.astype(np.uint8),connectivity=8)
    xa,ya,ww,hh,count=stats.T
    selected=np.bincount(labels[requested],minlength=n)
    safe=np.bincount(labels[permitted],minlength=n)
    core_size=np.bincount(labels[core],minlength=n)
    core_selected=np.bincount(labels[core&requested],minlength=n)
    core_safe=np.bincount(labels[core&permitted],minlength=n)
    # If the user box cuts a substantial stroke, or one could not be
    # authorized on the target plate, do not erase the old group and then
    # commit an incomplete replacement. Small detached JPG artifacts alone
    # are not enough to veto the rest of the group.
    partial=(core_selected>=8)&(core_size>=12)&((core_size-core_safe)>=3)
    partial[0]=False
    if partial.any():
        return np.zeros_like(requested)
    complete=(selected==count)&(safe==count)&(core_size>=3)
    # Neither lines traversing the selection nor a large contiguous patch are
    # accepted as open lettering. Limit single component size, not group size.
    complete &= (count<=max(800,.69*requested.sum()))
    complete &= ~((np.minimum(ww,hh)<=3)&(np.maximum(ww,hh)>48))
    complete &= (xa>0)&(ya>0)&(xa+ww<candidate.shape[1])&(ya+hh<candidate.shape[0])
    complete[0]=False
    lift=complete[labels]
    if np.count_nonzero(lift&core)<12:
        return np.zeros_like(requested)
    # The matte only writes letter pixels. Approve the immediate letter rim
    # and their enclosed whitespace for separately selected fill/stroke modes.
    contour,_=cv.findContours(lift.astype(np.uint8),cv.RETR_EXTERNAL,cv.CHAIN_APPROX_SIMPLE)
    support=cv.drawContours(np.zeros(lift.shape,np.uint8),contour,-1,1,-1)
    border=edit.get('white_outline_px',0)
    radius=2 + (min(16,max(0,border)) if type(border) is int else 0)
    support=cv.dilate(support,cv.getStructuringElement(cv.MORPH_ELLIPSE,(2*radius+1,)*2))>0
    # A different rejected component must not be accidentally accepted just
    # because it was next to the requested character's antialiasing fringe.
    return support & permitted & (~candidate | lift)


def expanded_direct_donor_scope(source, donor, coverage, region, edit, regions, *, imported=None, plate=None, free_manual=False):
    """Grant new text pixels, not cleanup, for an explicitly edited open area.

    A usual manual adjustment retains the 24px allowance and original overlap
    requirement. The per-box extension opt-in permits a nearby translated
    glyph group with no overlap, but never ignores neighbor/plate boundaries.
    """
    from .roundtrip_focus import focus_alpha, pad
    shape=edit.get('donor')
    old=region.get('shape') or region['bbox_xyxy']
    if shape is None or shape==old or region.get('export_outline') or region.get('export_kind')=='koharu_bubble':
        return None
    h,w=coverage.shape
    l,t,r,b=region['gemini_context_bbox_xyxy']
    a,c,d,e=bounds(shape)
    opted=edit.get('allow_donor_extension') is True and region.get('export_kind') in {'tight_sfx','tight_text'}
    if not opted and (a>=r or c>=b or d<=l or e<=t):
        return None
    free=opted and imported is not None and free_manual
    if not free and l<=a and t<=c and d<=r and e<=b:
        return None
    limit=max(64,min(180,round(.10*min(w,h)))) if opted else 24
    x,y,u,v=pad([a,c,d,e],w,h,14) if free else pad([l,t,r,b],w,h,limit)
    window=np.s_[y:v,x:u]
    # Capture some read-only context so components touching the selection do
    # not suddenly appear whole merely because they hit a crop boundary.
    if opted:
        xx,yy,uu,vv=pad([x,y,u,v],w,h,3)
        window=np.s_[yy:vv,xx:uu]
    else:
        xx,yy,uu,vv=x,y,u,v
    if opted and free:
        from .roundtrip_area_budget import budget_error_message,roi_pixel_budget,within_roi_budget
        if not within_roi_budget(uu-xx,vv-yy):
            raise ValueError(budget_error_message('取字范围'))
    requested=_local_requested(shape,window)
    original=np.zeros_like(requested)
    i,j,k,m=max(l,xx),max(t,yy),min(r,uu),min(b,vv)
    if i<k and j<m:
        original[j-yy:m-yy,i-xx:k-xx]=focus_alpha(region,old,(l,t,r,b),w,h)[j-t:m-t,i-l:k-l]>0
    original &= coverage[window]
    if opted:
        # No unattended partial clamping for an explicitly authorized scope.
        # If the selected shape goes beyond the bounded local allowance, make
        # the invalid edit fail instead of silently pasting the old position.
        if (a<x or c<y or d>u or e>v or not requested.any()
                or requested.sum()>(roi_pixel_budget() if free else min(8_000_000,max(2400,6*(r-l)*(b-t))))):
            return window,original,np.zeros_like(requested)
    elif not np.any(requested & original):
        return None
    blocked=np.zeros_like(requested)
    for peer in regions:
        if peer['id']==region['id']:continue
        if peer.get('focus_review'):
            if not opted:continue
            # Only its detected area is known. Protect it rather than granting
            # this manual attempt ownership inside an unreviewed region.
            px,py,pu,pv=peer['bbox_xyxy']
        else:
            px,py,pu,pv=peer['gemini_context_bbox_xyxy']
        rx,ry,ru,rv=max(xx,px),max(yy,py),min(uu,pu),min(vv,pv)
        if rx>=ru or ry>=rv:continue
        peer_shape=peer.get('shape') or peer['bbox_xyxy']
        stencil=focus_alpha(peer,peer_shape,(px,py,pu,pv),w,h)>0
        blocked[ry-yy:rv-yy,rx-xx:ru-xx]|=stencil[ry-py:rv-py,rx-px:ru-px]
    if opted:
        blocked=cv.dilate(blocked.astype(np.uint8),np.ones((5,5),np.uint8))>0
    backing=plate if plate is not None else imported if imported is not None else source
    local_back=backing[window]
    gradient=cv.morphologyEx(local_back,cv.MORPH_GRADIENT,np.ones((3,3),np.uint8)).max(axis=2)
    edge=cv.dilate((gradient>26).astype(np.uint8),np.ones((3,3),np.uint8))>0
    if opted:
        permit=requested & ~blocked if free else requested & ~blocked & (original | (~coverage[window] & ~edge))
        if added_outline(source[window],donor[window],(a-xx,c-yy,d-xx,e-yy),allowed=permit):
            return window,original,np.zeros_like(requested)
        return window,original,_manual_extension_ink(donor[window],requested,permit,edit)
    permitted=(requested & original) | (requested & ~original & ~blocked & ~edge)
    ink=(donor[window].min(axis=2)<225)&requested
    # Do not add only the disconnected fringe of a stroke blocked by a page
    # detail. Existing original-scope ink stays as it was.
    _,labels=cv.connectedComponents(ink.astype(np.uint8),connectivity=8)
    bad=np.unique(labels[ink & ~permitted])
    bad=bad[bad>0]
    if bad.size:permitted &= original | ~np.isin(labels,bad)
    if added_outline(source[window],donor[window],(a-xx,c-yy,d-xx,e-yy),allowed=permitted):
        permitted &= original
    return window,original,permitted
