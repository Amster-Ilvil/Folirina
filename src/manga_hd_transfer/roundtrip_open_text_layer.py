"""Lift complete neutral lettering into an independently placed donor layer.

The pre-existing detector rectangle supplies seeds/reading order, never a
stencil on the donor. Obtain full connected ink components from the aligned
return and reject components owned by a neighboring caption or an art line.
"""
from __future__ import annotations
import cv2 as cv
import numpy as np

from .roundtrip_direct_donor_scope import _local_requested
from .roundtrip_geometry import bounds


def neutral_open_group(donor,coverage,region,edit,regions,*,free=False):
    sfx=region.get('export_kind')=='tight_sfx'
    if region.get('export_kind') not in {'tight_text','tight_sfx'} or region.get('export_outline'):
        return None
    old=region.get('shape') or region['bbox_xyxy']
    request=edit.get('donor') or old
    if sfx and request!=old:
        # Explicit masks are owned by the manual donor workflow. The
        # automatic rim fallback must not expand or reinterpret them.
        return None
    ax,ay,au,av=map(int,bounds(request))
    x,y,u,v=map(int,bounds(old))
    h,w=coverage.shape
    if not (0<=ax<au<=w and 0<=ay<av<=h):return None
    ow,oh=u-x,v-y
    overlap=max(0,min(au,u)-max(x,ax))*max(0,min(av,v)-max(y,ay))
    explicit=edit.get('allow_donor_extension') is True
    if not overlap and not explicit:return None
    if not free:return None
    from .roundtrip_area_budget import within_roi_budget
    if not within_roi_budget(au-ax,av-ay):return None
    unit=max(16,min(56,round(.41*min(ow,oh))))
    reach=max(24,min(105,round(unit*2.3)))
    # Read beyond the seed. Only complete, attributed components get alpha
    # later; the new rectangle is never used as a trim mask.
    xx,yy,uu,vv=max(0,ax-reach),max(0,ay-reach),min(w,au+reach),min(h,av+reach)
    window=np.s_[yy:vv,xx:uu]
    local=donor[window]
    seed=_local_requested(request,window)
    original=_local_requested(old,window)&coverage[window]
    blocked=np.zeros(seed.shape,bool)
    deep_blocked=np.zeros(seed.shape,bool)
    peer_rim=np.zeros(seed.shape,bool)
    for peer in regions:
        if peer['id']==region['id'] or peer.get('focus_review'):continue
        shape=peer.get('export_outline') or peer.get('shape') or peer['bbox_xyxy']
        pa,pb,pc,pd=bounds(shape)
        if pa>=uu or pb>=vv or pc<=xx or pd<=yy:continue
        peer_mask=_local_requested(shape,window)
        blocked|=peer_mask
        if sfx:
            # A punctuation satellite can end on the rim of the next
            # balloon. This does not make it a glyph in that balloon.
            if peer.get('export_outline'):
                deep=cv.erode(np.uint8(peer_mask),cv.getStructuringElement(
                    cv.MORPH_ELLIPSE,(17,17)),borderType=cv.BORDER_CONSTANT,borderValue=0)>0
                deep_blocked |= deep
                peer_rim |= cv.dilate(np.uint8(peer_mask),np.ones((7,7),np.uint8)).astype(bool)&~deep
            else:
                deep_blocked |= peer_mask
    dark=local.min(2); chroma=np.ptp(local,axis=2)
    weak=(dark<240)&(chroma<65)
    core=(dark<218)&(chroma<54)
    n,labels,stats,centers=cv.connectedComponentsWithStats(weak.astype(np.uint8),connectivity=8)
    if n<=1:return None
    counts=lambda m:np.bincount(labels[m],minlength=n)
    count=counts(core); near=counts(core&seed); foreign=counts(core&blocked)
    l,t,ww,hh,area=stats.T
    # A ligature of two translated glyphs can be taller than a nominal
    # glyph. By contrast a long bubble boundary extends across the read
    # margin or greatly exceeds that scale.
    maxside=max(49,min(155,round(unit*3.45)))
    ordinary=(ww<=maxside)&(hh<=maxside)
    # The detector can be narrower than a *single* Japanese/Chinese glyph.
    # A compact returned letter whose majority is inside this seed still
    # belongs to this owner, even if nominal width alone underestimates it.
    side=np.maximum(ww,hh)
    firmly_seeded=(near>=np.maximum(16,.55*count))
    compact=firmly_seeded&(side<=min(168,round(maxside*1.38)))&(side<=1.48*np.minimum(ww,hh))
    good=(count>=3)&(ordinary | compact)
    if sfx:
        # Allow a firmly anchored, complete neutral SFX component to
        # straddle a guide rim, never a neighbouring balloon interior.
        in_peer=counts(core&deep_blocked)
        anchored=firmly_seeded
        good &= (foreign<=np.maximum(1,.11*count)) | (anchored&(in_peer<=np.maximum(1,.10*count)))
    else:
        good &= (foreign<=np.maximum(1,.11*count))
    good &= ~((np.minimum(ww,hh)<=4)&(np.maximum(ww,hh)>=max(28,unit*1.45)))
    good &= (l>0)&(t>0)&(l+ww<local.shape[1])&(t+hh<local.shape[0])
    good[0]=False
    group=good&(near>=np.maximum(3,.12*count))
    if np.sum(count[group])<45 or np.count_nonzero(group)<2:return None
    a,b=np.nonzero(group[labels]&core)
    vert=(np.ptp(a)>=.80*np.ptp(b)) if len(a)>1 else oh>=ow
    axis=0 if vert else 1
    lead=1-axis
    # Follow the seeded column/row; a genuinely adjacent column is
    # recoverable where it aligns with a seeded head or text row. Allow
    # small mark components within a character, not arbitrary neighbors.
    aligned=max(8,round(unit*.78))
    for _ in range(2):
        extra=group.copy()
        for i in np.flatnonzero(good&~group):
            delta=np.abs(centers[group]-centers[i])
            same=np.any((delta[:,axis]<=aligned)&(delta[:,lead]<=unit*2.05))
            neighbor=np.any((delta[:,axis]<=unit*2.25)&(delta[:,lead]<=max(7,unit*.57)))
            if not (same or neighbor):continue
            # Bound automatic grouping by a coherent local caption, not a
            # chain all the way to another inscription.
            cx,cy=centers[i]+[xx,yy]
            ddx=max(ax-cx,0,cx-au); ddy=max(ay-cy,0,cy-av)
            if ddx>unit*1.8 or ddy>unit*1.7:continue
            extra[i]=True
        if np.array_equal(extra,group):break
        group=extra
    ink=group[labels]
    if np.count_nonzero(ink&core)<55:return None
    # Trigger the new layer only when it solves truncation or the editor
    # explicitly requested a translation selection. Otherwise preserve the
    # well-established source mask, including special white text workflows.
    old_window=np.zeros_like(original)
    sx,sy,su,sv=region['gemini_context_bbox_xyxy']
    old_window[max(0,sy-yy):min(vv-yy,sv-yy),max(0,sx-xx):min(uu-xx,su-xx)]=True
    old_window &= coverage[window]
    recovered=int(np.count_nonzero(ink&core&~(old_window&seed)))
    if sfx:
        # A detector box can truncate an isolated translated SFX even when
        # it does not touch another detected region. The component checks
        # below are the authority for isolated SFX; a peer-rim witness is
        # only needed to protect an overlapping SFX group from taking a
        # neighboring layer's ownership.
        rim_hit=int(np.count_nonzero(ink&core&peer_rim))
        if not explicit and peer_rim.any() and rim_hit<8:
            return None
        recovered+=int(np.count_nonzero(ink&core&peer_rim&old_window&seed))
        chromatic=(dark<218)&(chroma>=65)
        if not explicit and np.count_nonzero(seed&chromatic)>max(22,.05*np.count_nonzero(ink&core)):
            return None
    if recovered<max(8,.018*np.count_nonzero(ink&core)) and not explicit:return None
    if sfx:
        contours,_=cv.findContours(np.uint8(ink),cv.RETR_EXTERNAL,cv.CHAIN_APPROX_SIMPLE)
        interior=cv.drawContours(np.zeros_like(seed,dtype=np.uint8),contours,-1,1,-1)>0
        # Keep owned enclosed faces for white-fill, without granting white
        # opacity to the page or blindly including nearby black art.
        support=ink | ((interior | original)&~weak&~deep_blocked)
        return window,original,support,recovered
    support=cv.dilate(ink.astype(np.uint8),cv.getStructuringElement(cv.MORPH_ELLIPSE,(5,5)))>0
    # Never let dilation pick up neighboring foreground. The ink label
    # itself remains whole; the permitted margin is used only for lettering.
    support=(support&(~weak|ink)&~blocked)|ink
    return window,original,support,recovered
