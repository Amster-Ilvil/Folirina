"""Recover whole glyphs when a remembered text rectangle cuts a returned balloon.

The original exported balloon remains the destination fence. Source sampling
and destination placement are separate; nothing grants a new erase aperture.
"""
from __future__ import annotations
import cv2 as cv
import numpy as np

def _morph(mask,n,op):
    return cv.morphologyEx(mask.astype(np.uint8),op,cv.getStructuringElement(cv.MORPH_ELLIPSE,(2*n+1,2*n+1)))>0

def bright_balloon_ink(source, donor, plate, outline, box, anchor, selection=None):
    """Recognize white lettering on a corroborated black balloon.

    Both original plate and returned design must have independent dark
    backgrounds. A bright component must be enclosed by the returned balloon
    and fit entirely on the original dark plate, not be the exterior paper.
    The positive matte writes glyph luma only, never the returned black body.
    """
    x,y,u,v=box
    outline_mask=np.zeros(donor.shape[:2],np.uint8)
    cv.fillPoly(outline_mask,[np.asarray(outline,np.int32)-[x,y]],1)
    if np.count_nonzero(outline_mask)<900:
        return None
    interior=_morph(outline_mask>0,6,cv.MORPH_ERODE)
    if not interior.any():
        return None
    gray=lambda value: cv.cvtColor(value,cv.COLOR_RGB2GRAY)
    backing=gray(plate)
    old=gray(source)
    incoming=gray(donor)
    if (np.mean(backing[interior]<64)<.78 or np.mean(old[interior]<80)<.65
            or np.mean(incoming[interior]<78)<.65):
        return None
    # A gentle closing merely reconnects background for contour evidence.
    # It never supplies the actual glyph stencil.
    dark=cv.morphologyEx(np.uint8(incoming<82),cv.MORPH_CLOSE,
                        cv.getStructuringElement(cv.MORPH_ELLIPSE,(7,7)))
    contours,_=cv.findContours(dark,cv.RETR_EXTERNAL,cv.CHAIN_APPROX_SIMPLE)
    if not contours:
        return np.zeros_like(interior),np.zeros_like(incoming,dtype=np.float32)
    scores=[]
    for contour in contours:
        body=cv.drawContours(np.zeros_like(outline_mask),[contour],0,1,-1)>0
        scores.append((np.count_nonzero(body & interior),body))
    seen,body=max(scores,key=lambda v:v[0])
    if seen<.73*interior.sum() or seen<.66*body.sum():
        return np.zeros_like(interior),np.zeros_like(incoming,dtype=np.float32)
    permitted=_morph(body,5,cv.MORPH_ERODE)&interior&(backing<105)
    weak=incoming>88
    strong=incoming>=159
    n,labels,stats,_=cv.connectedComponentsWithStats(np.uint8(weak),connectivity=8)
    counts=lambda m:np.bincount(labels[m],minlength=n)
    l,t,w,h,total=stats.T
    core=counts(strong)
    sx,sy,su,sv=anchor
    seed=np.zeros_like(outline_mask,dtype=bool)
    pad=max(12,round(.16*min(su-sx,sv-sy)))
    seed[max(0,sy-y-pad):min(v-y,sv-y+pad),max(0,sx-x-pad):min(u-x,su-x+pad)]=True
    # Explicit automatic donor geometry selects whole components by overlap.
    # The user may deliberately exclude an entire glyph from this selection.
    if selection is not None:
        from .roundtrip_direct_donor_scope import _local_requested
        request=_local_requested(selection,np.s_[y:v,x:u])
        permitted &= request
        seed=request
    good=(core>=3)&(counts(permitted)==total)
    good&=(w<.70*(u-x))&(h<.70*(v-y))
    good&=(l>0)&(t>0)&(l+w<u-x)&(t+h<v-y)
    good[0]=False
    # Establish the owner by its old position, then lift the whole positive
    # body. An additional detached line can legitimately have no old pixels.
    # The independently proven enclosing black silhouette is its owner.
    if counts(strong&seed)[good].sum()<max(20,.07*core[good].sum()):
        good[:]=False
    ink=good[labels]
    return ink,np.where(ink,incoming.astype(np.float32)/255,0.)

def _separate_return_border(components, expected_outline, font):
    """Break text-to-border contacts on a matching closed returned outline."""
    n,labels,stats,_=cv.connectedComponentsWithStats(np.uint8(components),connectivity=8)
    crop=components.copy()
    split=False
    for i,(x,y,w,h,size) in enumerate(stats[1:],start=1):
        if min(w,h)<2.0*font or size<font*5:
            continue
        local=np.s_[y:y+h,x:x+w]
        part=labels[local]==i
        contours,_=cv.findContours(np.uint8(part),cv.RETR_EXTERNAL,cv.CHAIN_APPROX_SIMPLE)
        contour=max(contours,key=cv.contourArea,default=None)
        if contour is None or cv.contourArea(contour)<max(font**2*5,3.3*size):
            continue
        body=cv.drawContours(np.zeros_like(part,dtype=np.uint8),[contour],0,1,-1)
        body_full=np.zeros_like(expected_outline,dtype=bool)
        body_full[local]=body>0
        inter=np.count_nonzero(body_full&expected_outline)
        if inter<.70*np.count_nonzero(body_full|expected_outline):
            continue
        deep=cv.distanceTransform(np.pad(body,1),cv.DIST_L2,5)[1:-1,1:-1]>=3.2
        keep=part&deep
        if np.count_nonzero(keep)<max(30,font*2):
            continue
        # Supply only disconnected components after stripping the verified
        # frame. A long residual frame is still rejected by normal limits.
        crop[local][part&~keep]=False
        split=True
    return crop,split

def bubble_complete_ink(donor, plate, outline, old_scope, coverage, box, shape):
    """Return (RGB canvas, mask, dx, dy) if a single compact text group fits."""
    if not outline or plate is None:
        return None
    height,width=coverage.shape
    x,y,u,v=box
    bx,by,bu,bv=shape
    grow=max(12,min(36,round(.13*min(bu-bx,bv-by))))
    xx,yy,uu,vv=max(0,x-grow),max(0,y-grow),min(width,u+grow),min(height,v+grow)
    read=np.s_[yy:vv,xx:uu]
    local=np.s_[y-yy:v-yy,x-xx:u-xx]
    crop=donor[read]
    exact=np.zeros(crop.shape[:2],dtype=np.uint8)
    cv.fillPoly(exact,[np.asarray(outline,np.int32)-[xx,yy]],1)
    owner=exact!=0
    group_area=int(owner.sum())
    if group_area<1700 or not old_scope.any():
        return None
    candidate_limit=np.zeros_like(owner)
    candidate_limit[max(0,by-yy-grow):min(vv-yy,bv-yy+grow),max(0,bx-xx-grow):min(uu-xx,bu-xx+grow)]=True
    near_owner=_morph(owner,grow,cv.MORPH_DILATE)
    core=(crop.min(2)<219)&(np.ptp(crop,axis=2)<55)
    weak=(crop.min(2)<241)&(np.ptp(crop,axis=2)<65)
    n,ids,stats,_=cv.connectedComponentsWithStats(weak.astype(np.uint8),connectivity=8)
    if n<=1:return None
    old=np.zeros_like(owner);old[local]=old_scope
    counts=lambda mask:np.bincount(ids[mask],minlength=n)
    in_old=counts(core&old); actual=counts(core)
    in_owner=counts(core&owner)
    in_candidate=counts(core&near_owner&candidate_limit)
    left,top,ww,hh,_=stats.T
    maxglyph=max(28,min(94,round(.39*min(bu-bx,bv-by))))
    allowed=(actual>=6)&(actual<=max(200,.080*group_area))&(in_candidate>=.96*actual)
    allowed &= (ww<=maxglyph)&(hh<=maxglyph)&(left>0)&(top>0)&(left+ww<crop.shape[1])&(top+hh<crop.shape[0])
    allowed &= ~((np.minimum(ww,hh)<=4)&(np.maximum(ww,hh)>=22))
    allowed[0]=False
    central=allowed&(in_old>=5)&(in_owner>=.50*actual)
    central_pixels=(central[ids]&core)
    gy,gx=np.nonzero(central_pixels)
    if len(gy)<100 or np.count_nonzero(central)<5:return None
    # Confirm an actual paragraph. Off-frame components must continue its
    # columns/lines, not form a new caption or a surrounding border.
    col=np.zeros(crop.shape[1],bool); col[gx]=True
    row=np.zeros(crop.shape[0],bool); row[gy]=True
    cols=cv.dilate(col.astype(np.uint8)[None,:],np.ones((1,11),np.uint8))[0]>0
    rows=cv.dilate(row.astype(np.uint8)[:,None],np.ones((11,1),np.uint8))[:,0]>0
    cc=counts(core & cols[None,:])
    rr=counts(core & rows[:,None])
    vertical=np.ptp(gy)>=.80*np.ptp(gx)
    continued=(cc if vertical else rr)>=.90*actual
    # Detached punctuation at a text column end is valid even if its entire
    # little dot fell outside the old crop. Larger blobs without any interior
    # support are not credible neighboring glyphs.
    group=central | (allowed&continued&((in_owner>=.35*actual)|(actual<=100)))
    glyph=group[ids]
    relevant=glyph&core
    missed=int(np.count_nonzero(relevant&~old))
    if missed<max(20,.025*np.count_nonzero(relevant)):
        return None
    # Preserve the original balloon and overlap permissions. If the complete
    # set does not fit in place, pick the smallest pure translation that fits;
    # never trim off the top/bottom glyph or overwrite a divider or rim.
    safe=_morph(owner,5,cv.MORPH_ERODE)&coverage[read]&(plate[read].min(2)>=200)
    yg,xg=np.nonzero(glyph)
    if not len(yg):
        return None
    maxshift=min(48,max(grow,24))
    minx,maxx,miny,maxy=xg.min(),xg.max(),yg.min(),yg.max()
    pattern=glyph[miny:maxy+1,minx:maxx+1].astype(np.float32)
    sx,sy=max(0,minx-maxshift),max(0,miny-maxshift)
    su,sv=min(safe.shape[1],maxx+maxshift+1),min(safe.shape[0],maxy+maxshift+1)
    votes=cv.matchTemplate(safe[sy:sv,sx:su].astype(np.float32),pattern,cv.TM_CCORR)
    iy,ix=np.nonzero(votes>=len(xg)-.5)
    shifts=sorted(zip(ix+sx-minx,iy+sy-miny),
                  key=lambda d:(d[0]*d[0]+d[1]*d[1],abs(d[0]),abs(d[1])))
    for dx,dy in shifts:
        if not safe[yg+dy,xg+dx].all():
            continue
        rgb=np.full_like(crop,255)
        rgb[yg+dy,xg+dx]=crop[yg,xg]
        mask=np.zeros_like(safe);mask[yg+dy,xg+dx]=True
        # The write footprint is contained in the passed export context.
        if not np.all(~mask|np.pad(np.ones(old.shape,dtype=bool)[local],
                          ((y-yy,vv-v),(x-xx,uu-u)),constant_values=False)):
            continue
        return rgb[local],mask[local],int(dx),int(dy),missed
    return None


def fit_complete_bubble_group(donor, plate, outline, old_scope, coverage, box, shape,
                              *, selection=None):
    """Read the donor's glyph components before fitting them into a clean balloon.

    The donor may redraw a narrow or slanted bubble. The original silhouette
    defines the destination, not a stencil used to chop up incoming glyphs.
    """
    from .roundtrip_composite import mask_for
    from .roundtrip_geometry import is_polygon
    x,y,u,v=box
    bx,by,bu,bv=shape
    h,w=coverage.shape
    font=max(16,min(54,round(.28*min(bu-bx,bv-by))))
    spill=font+12
    xx,yy,uu,vv=max(0,x-spill),max(0,y-spill),min(w,u+spill),min(h,v+spill)
    local=np.s_[y-yy:v-yy,x-xx:u-xx]
    crop=donor[yy:vv,xx:uu]
    own=np.zeros(crop.shape[:2],np.uint8)
    cv.fillPoly(own,[np.asarray(outline,dtype=np.int32)-[xx,yy]],1)
    paper=(plate[yy:vv,xx:uu].min(2)>=200)
    old=np.zeros_like(own,dtype=bool)
    old[local]=old_scope
    roi=np.zeros_like(old)
    roi[max(0,by-yy-spill):min(vv-yy,bv-yy+spill),max(0,bx-xx-spill):min(uu-xx,bu-xx+spill)]=True
    if selection is not None:
        shape_local=(np.asarray(selection,np.int32)-([xx,yy] if is_polygon(selection) else [xx,yy,xx,yy])).tolist()
        roi &= mask_for(crop.shape,shape_local)>0
    dark=crop.min(2)
    chroma=np.ptp(crop,axis=2)
    # Label by dark cores, not the JPEG's near-white bridge between
    # neighboring characters. Recover their antialiased fringe later.
    weak=(dark<241)&(chroma<67)
    components=(dark<232)&(chroma<67)
    raw_components=components
    if selection is None:
        components,separated_border=_separate_return_border(components,own>0,font)
    else:
        separated_border=False
    strong=components&(dark<217)
    n,labels,stats,centers=cv.connectedComponentsWithStats(components.astype(np.uint8),connectivity=8)
    count=lambda mask: np.bincount(labels[mask],minlength=n)
    totals=count(strong)
    inside=count(strong&roi)
    old_totals=count(strong&old)
    left,top,wide,high,_=stats.T
    compact=min(bu-bx,bv-by)<78 and np.count_nonzero(own)<28000
    # A one-character balloon may be typeset much larger than its old
    # two-kana detector box. Bound it by the balloon rather than that box.
    if compact:
        xx0,yy0,ow,oh=cv.boundingRect(own)
        size=max(34,min(86,round(.72*min(ow,oh))))
    else:
        # Real glyph clusters include ligatures; a slim vertical component
        # may span three glyphs without being a contour or panel divider.
        size=max(30,round(font*2.35))
    compact_size=(wide<=size)&(high<=size)
    if not compact:
        compact_size |= ((wide<=max(21,round(1.12*font)))&(high<=round(3.15*font)))
        compact_size |= ((high<=max(21,round(1.12*font)))&(wide<=round(3.15*font)))
    # A manual donor region selects components; it must not clip them.
    selection_overlap=.72 if selection is not None else .94
    candidate=(totals>=4)&(inside>=selection_overlap*totals)&compact_size
    candidate &= (left>0)&(top>0)&(left+wide<crop.shape[1])&(top+high<crop.shape[0])
    candidate &= ~((np.minimum(wide,high)<=4)&(np.maximum(wide,high)>=max(24,font)))
    if separated_border:
        candidate &= ~((np.maximum(wide,high)>=2.3*font) &
                       (np.maximum(wide,high)>=4.4*np.minimum(wide,high)))
    candidate[0]=False
    # Small components in the top/bottom rim that align with existing
    # plate art are binding rings, border dots, or panel decoration. Leave
    # those pixels to the base layer instead of translating them as ink.
    deep=_morph(own>0,14,cv.MORPH_ERODE)
    nearby=_morph(plate[yy:vv,xx:uu].min(2)<155,12,cv.MORPH_DILATE)
    edge=(top+yy<=by+max(8,font//4))|(top+high+yy>=bv+font//2)
    ornaments=candidate & edge & (high<=max(10,round(.37*font))) & (count(strong&nearby)>=.68*totals)
    ornaments &= count(strong&deep)<=.24*totals
    candidate &= ~ornaments
    removed_ornaments=bool(ornaments.any())
    seeds=candidate&(old_totals>=np.maximum(4,.17*totals))
    minimum_seeds=1 if compact else 5
    if seeds.sum()<minimum_seeds or totals[seeds].sum()<(125 if compact else 170):
        return None
    sy,sx=np.nonzero(seeds[labels]&strong)
    vertical=np.ptp(sy)>=.78*np.ptp(sx)
    axis=0 if vertical else 1
    lead=1-axis
    # Follow the paragraph's columns/rows, including a parallel column
    # that starts beside its neighbors but protrudes past a slanted edge.
    spread=max(12,round(font*.46))
    off=np.flatnonzero(candidate & ~seeds)
    group=seeds.copy()
    for i in off:
        delta=np.abs(centers[seeds]-centers[i])
        continuous=np.any((delta[:,axis]<=spread)&(delta[:,lead]<=font*2.5))
        parallel=np.any((delta[:,axis]<=font*1.45)&(delta[:,lead]<=spread))
        if continuous or parallel:
            group[i]=True
    # A long last column may extend below the others. Accept connected-in-
    # layout continuation in that same column, including end punctuation.
    for _ in range(2):
        for i in np.flatnonzero(candidate & ~group):
            delta=np.abs(centers[group]-centers[i])
            if np.any((delta[:,axis]<=spread)&(delta[:,lead]<=font*2)):
                group[i]=True
    glyph=group[labels]
    fringe=_morph(glyph,1,cv.MORPH_DILATE)&weak&~raw_components
    glyph |= fringe
    missed=int(np.count_nonzero(glyph&strong&~old))
    changed_enough=(missed>=max(25,min(90,.045*totals[group].sum())) or
                   (separated_border and missed>=35))
    if not changed_enough and not removed_ornaments and selection is None:
        return None
    gy,gx=np.nonzero(glyph)
    ly,lx,ry,rx=gy.min(),gx.min(),gy.max()+1,gx.max()+1
    silhouette=glyph[ly:ry,lx:rx]
    source=np.where(silhouette[...,None],crop[ly:ry,lx:rx],255).astype(np.uint8)
    safe=_morph(own>0,6,cv.MORPH_ERODE)&paper
    write=np.zeros_like(safe);write[local]=True
    safe &= write
    distance=cv.distanceTransform(safe.astype(np.uint8),cv.DIST_L2,3)
    max_dx=max(18,font)
    max_dy=max(31,min(82,2*font+18))
    center=np.array([(lx+rx)/2,(ly+ry)/2])
    # First preserve exact size. If it physically cannot fit, shrink the
    # whole group uniformly (never clip a column or stretch its letters).
    for s in (1.0,.97,.94,.91,.88,.85,.82,.79,.76):
        tw,th=max(1,round(source.shape[1]*s)),max(1,round(source.shape[0]*s))
        res=cv.resize(source,(tw,th),interpolation=cv.INTER_AREA) if s!=1 else source
        m=(res.min(2)<246)
        if not m.any() or th>safe.shape[0] or tw>safe.shape[1]:
            continue
        votes=cv.matchTemplate(safe.astype(np.float32),m.astype(np.float32),cv.TM_CCORR)
        ys,xs=np.nonzero(votes>=m.sum()-.45)
        dx=xs+tw/2-center[0];dy=ys+th/2-center[1]
        keep=(np.abs(dx)<=max_dx)&(np.abs(dy)<=max_dy)
        yy2,xx2=ys[keep],xs[keep]
        order=np.argsort(dx[keep]**2+dy[keep]**2,kind='stable')
        for k in order:
            tx,ty=int(xx2[k]),int(yy2[k])
            section=np.s_[ty:ty+th,tx:tx+tw]
            if not np.all(distance[section][m]>=.9):
                continue
            rgb=np.full_like(crop,255); vote=np.zeros_like(safe)
            rgb[section]=res;vote[section]=m
            return rgb[local],vote[local],int(tx-lx),int(ty-ly),missed,removed_ornaments or separated_border
    return None
