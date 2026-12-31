"""Recover editor ownership from the imported lettering, not its detector crop."""
from __future__ import annotations

import cv2 as cv
import numpy as np


def _scope(region, edit):
    return edit.get('donor') or region.get('shape') or region.get('bbox_xyxy')


def _box(shape):
    xy = np.asarray(shape, dtype=np.int32)
    return xy if xy.ndim == 1 else np.r_[xy.min(axis=0), xy.max(axis=0)+1]


def _manual(edit):
    return bool(edit.get('independent_donor') or edit.get('allow_donor_extension'))


def _part(k, labels, owners, stats, padding=4):
    x,y,w,h,_=stats[k]
    height,width=labels.shape
    win=np.s_[max(0,y-padding):min(height,y+h+padding),
              max(0,x-padding):min(width,x+w+padding)]
    mask=labels[win] == k
    return win, owners[win], mask


def refine(owners, allocation, labels, stats, regions, edits, alpha, unassigned):
    """Keep graphic borders static and extend intact dialogue along its bubble."""
    data={}
    for region in regions:
        key=region['id']
        edit=edits.get(key,{})
        shape=_scope(region, edit)
        if key in allocation and shape is not None and edit.get('split_ink_mask') is None:
            data[allocation[key]]=(region, edit, _box(shape))
    if not data:
        return set()

    # A frame often touches a sound effect's box by a few pixels. It is not
    # lettering: its sparse connected outline spans far beyond that scope.
    # Keep its pixels on the immutable/unassigned sheet layer rather than
    # discarding them or moving them with the effect.
    static=set()
    for k,(x,y,w,h,n) in enumerate(stats[1:],1):
        if min(w,h)<45 or n>.20*w*h:
            continue
        win, owner, part=_part(k,labels,owners,stats)
        assigned=np.unique(owner[part])
        if len(assigned)!=1 or assigned[0] not in data:
            continue
        region, edit, a=data[assigned[0]]
        if _manual(edit): continue
        aw,ah=a[2:]-a[:2]
        if aw<1 or ah<1 or (w*h<2.25*aw*ah or max(w/aw,h/ah)<1.65):
            continue
        x0,y0,x1,y1=max(x,a[0]),max(y,a[1]),min(x+w,a[2]),min(y+h,a[3])
        if x0>=x1 or y0>=y1 or np.count_nonzero(labels[y0:y1,x0:x1]==k) > .38*n:
            continue
        owner[part]=unassigned
        static.add(k)

    for index,(region,edit,a) in data.items():
        if _manual(edit) or 'bubble' not in region.get('export_kind',''):
            continue
        outline=region.get('export_outline')
        if not outline or len(outline)<3:
            continue
        xy=np.asarray(outline,np.int32)
        x,y,u,v=_box(xy)
        height,width=labels.shape
        x,y,u,v=max(0,x),max(0,y),min(width,u),min(height,v)
        if x>=u or y>=v: continue
        window=np.s_[y:v,x:u]
        interior=np.zeros((v-y,u-x),np.uint8)
        cv.fillPoly(interior,[xy-[x,y]],1)
        interior=cv.erode(interior,np.ones((5,5),np.uint8))>0
        candidates,hits=np.unique(labels[window][interior & (owners[window]==unassigned)],
                                  return_counts=True)
        for k,n in zip(candidates,hits):
            if not 0<k<len(stats) or k in static:
                continue
            sx,sy,sw,sh,pixels=stats[k]
            # Interior, glyph-size components only; a container outline and
            # lettering belonging to another box are not eligible.
            if (pixels<4 or n<.86*pixels or
                    sw>.65*min(u-x,v-y) or sh>.65*min(u-x,v-y)):
                continue
            win, owner, part=_part(k,labels,owners,stats)
            if np.all(owner[part]==unassigned):
                owner[part]=index

    _split_disjoint(owners,labels,stats,data,static,unassigned)
    return _split_nested(owners, data, alpha)


def _split_disjoint(owners,labels,stats,data,static,unassigned):
    """Disjoint scopes are unambiguous seeds even for a joined stroke."""
    from scipy.ndimage import distance_transform_edt
    entries=[(j,a) for j,(_,e,a) in data.items() if not _manual(e)]
    if len(entries)<2:return
    for k,(x,y,w,h,n) in enumerate(stats[1:],1):
        if k in static or n<25 or max(w,h)<16:continue
        candidates=[]
        for j,a in entries:
            x0,y0,x1,y1=max(x,a[0]),max(y,a[1]),min(x+w,a[2]),min(y+h,a[3])
            if x0>=x1 or y0>=y1:continue
            hits=np.count_nonzero(labels[y0:y1,x0:x1]==k)
            if hits>=max(6,.11*n):
                candidates.append((j,a,(x0,y0,x1,y1)))
        if len(candidates)<2 or any(
                np.all(np.maximum(a[:2],b[:2])<np.minimum(a[2:],b[2:]))
                for ix,(_,a,_) in enumerate(candidates) for _,b,_ in candidates[ix+1:]):
            continue
        win,own,part=_part(k,labels,owners,stats)
        if np.all(own[part]==unassigned):continue
        ybase,xbase=win[0].start,win[1].start
        seeds=np.zeros(part.shape,np.int32)
        for j,_,(x0,y0,x1,y1) in candidates:
            sub=np.s_[y0-ybase:y1-ybase,x0-xbase:x1-xbase]
            seeds[sub][part[sub]]=j
        near=distance_transform_edt(seeds==0,return_distances=False,return_indices=True)
        own[part]=seeds[near[0][part],near[1][part]]


def _split_nested(owners, data, alpha):
    """Separate a reliable two-glyph return for nested source SFX detectors.

    A translator can turn two overlapping original columns into one sequence.
    Use a low-ink seam across that sequence instead of slicing each ideograph
    along the source rectangles. An ambiguous return keeps its ownership.
    """
    entries=[]
    for index,(region,edit,a) in data.items():
        if (_manual(edit) or edit.get('whole_area') or edit.get('direct_excluded')
                or region.get('export_kind') not in {'tight_text','tight_sfx'}):
            continue
        entries.append((index,a))
    used=set()
    def area(a):
        return int(np.prod(np.maximum(0,a[2:]-a[:2])))

    # Resolve the outer envelope once. If the detector emitted one broad
    # box plus overlapping fragments on both sides, don't split the return
    # three ways: assign the leading glyph to the rightmost genuine sub-box,
    # and the remaining glyph to the broad box. Other fragment selectors
    # remain empty, not duplicate movable pixels.
    for main,a in sorted(entries,key=lambda t:-area(t[1])):
        if main in used:continue
        large=area(a)
        ca=(a[:2]+a[2:])/2
        siblings=[]
        for key,b in entries:
            if key==main or key in used:continue
            small=area(b)
            inter=area(np.r_[np.maximum(a[:2],b[:2]),np.minimum(a[2:],b[2:])])
            if not small or inter<.94*small or not .28<=small/large<=.77:
                continue
            cb=(b[:2]+b[2:])/2
            if abs(ca[0]-cb[0])<.16*(a[2]-a[0]) or abs(ca[1]-cb[1])>.20*(a[3]-a[1]):
                continue
            siblings.append((key,cb))
        if not siblings:continue
        # A manually independent neighboring donor already provides the
        # evidence for a separate run in this overlapping detector family.
        # Splitting the remaining run again fabricates duplicate layers.
        if any(_manual(e) and area(np.r_[np.maximum(a[:2],b[:2]),np.minimum(a[2:],b[2:])])
               >=.65*area(b) for _,e,b in data.values() if area(b)):
            continue
        keys=[main,*[key for key,_ in siblings]]
        owned=np.isin(owners,keys)
        yy,xx=np.where(owned)
        if len(yy)<125:continue
        x,y,z,v=xx.min(),yy.min(),xx.max()+1,yy.max()+1
        if not 1.35*(z-x)<=v-y<=3.1*(z-x) or max(z-x,v-y)>360:
            continue
        win=np.s_[y:v,x:z]
        mask=owned[win]
        split=_vertical_seam(alpha[win],mask)
        if split is None:continue
        leading,cb=max(siblings,key=lambda t:t[1][0])
        first,second=(leading,main) if cb[0]>ca[0] else (main,leading)
        owners[win][mask&split]=first
        owners[win][mask&~split]=second
        used.update(keys)
    return used


def _vertical_seam(alpha, owned):
    h,w=owned.shape
    y0,y1=int(.36*h),int(.65*h)+1
    if h<48 or w<28:return None
    aa=alpha[y0:y1]
    ink=(aa>.22)&owned[y0:y1]
    rows,cols=ink.shape
    # Search left-to-right within the central gap. High opacity is expensive,
    # while slope and distance from center break ties in blank paper.
    price=ink.astype(np.float32)*4+aa*.15
    price+=np.abs(np.arange(y0,y1)[:,None]-.51*h)*(.34/h)
    # Honor the two enclosed white glyph faces. Without this constraint a
    # shortest seam can dip between the radicals of the lower glyph simply
    # because crossing that thin radical costs less than crossing a thick
    # junction between the two glyphs.
    rims=np.uint8((alpha>.30)&owned)
    contours,tree=cv.findContours(rims,cv.RETR_TREE,cv.CHAIN_APPROX_SIMPLE)
    if tree is not None:
        row_indexes=np.arange(y0,y1)[:,None]
        for i,contour in enumerate(contours):
            if tree[0,i,3]<0 or cv.contourArea(contour)<max(28,.008*h*w):
                continue
            touch=np.zeros_like(rims)
            cv.drawContours(touch,contours,i,1,-1)
            y,x=np.nonzero(touch)
            if not len(y):continue
            center=float(y.mean())
            if not (center<.37*h or center>.63*h):continue
            edge=np.full(w,-1 if center<.37*h else h,int)
            if center<.37*h:
                np.maximum.at(edge,x,y+2)
                violation=np.maximum(0,edge-row_indexes)
            else:
                np.minimum.at(edge,x,y-3)
                violation=np.maximum(0,row_indexes-edge)
            price+=np.minimum(violation,10)*1.8
    prev=price[:,0].copy()
    path=np.zeros((rows,cols),np.int8)
    indexes=np.arange(rows)
    for x in range(1,cols):
        options=[]
        for step in (-2,-1,0,1,2):
            source=indexes+step
            options.append(np.where((source>=0)&(source<rows),
                                    prev[np.clip(source,0,rows-1)]+.06*abs(step),np.inf))
        options=np.stack(options)
        moves=options.argmin(axis=0)
        path[:,x]=(moves-2)
        prev=price[:,x]+options[moves,indexes]
    r=int(prev.argmin())
    ys=np.empty(cols,int)
    for x in range(cols-1,-1,-1):
        ys[x]=r
        r+=int(path[r,x])
    if np.count_nonzero(ink[ys,np.arange(cols)])>max(4,.18*w):
        return None
    split=np.arange(h)[:,None] <= (ys+y0)
    if min(np.count_nonzero(owned&split),np.count_nonzero(owned&~split)) < .24*np.count_nonzero(owned):
        return None
    return split

def apply_exact_masks(owners,allocation,alpha,edits,unassigned):
    """Apply lossless ownership from the editor after regular discovery.

    A previously split layer is a selection of donor pixels, not an
    approximation made from rectangle bounds. Existing archived sibling masks
    reserve their own pixels even when two bounding boxes intersect.
    """
    from .koharu_mask_codec import decode_mask
    from .roundtrip_split import validate_exact_mask_metadata
    exact=np.zeros_like(owners)
    for key,index in allocation.items():
        payload=edits.get(key,{}).get('split_ink_mask')
        if payload is None:continue
        validate_exact_mask_metadata(payload,*owners.shape)
        mask=(decode_mask(payload,owners.shape)>0) & (alpha>0)
        if np.any(mask & (exact>0)):
            raise ValueError('已保存的独立译字层像素重叠，未改动成品。')
        exact[mask]=index
    written=exact>0
    if written.any():
        # An unchanged residual is part of the imported sheet, even when it
        # has no current owner after a manual split. Keep rendering it.
        owners[(alpha>0)&(owners==0)]=unassigned
        owners[written]=exact[written]


def rejoin_verified_outline(owners, allocation, gray, alpha, groups, regions, edits, unassigned, *, seam_locked=()):
    """Restore single-glyph ownership when nested old boxes split a keyline.

    The face classifier has already verified the actual returned contour. An
    inner outlined radical is part of that contour, not a separate movable
    glyph simply because another detector rectangle intersects it. Only
    resolve conflicting *nested* automatic scopes, and only if one candidate
    covers virtually the complete contour. Disjoint scopes, manually pinned
    selections, explicit exclusions and saved moves remain authoritative.
    """
    if groups is None or not groups.any():
        return
    def protected(e):
        return (bool(e.get('split_ink_mask') or _manual(e) or e.get('whole_area')
                     or e.get('direct_excluded') or e.get('no_paste'))
                or tuple(e.get('paste_offset') or (0,0))!=(0,0)
                or e.get('paste_scale',100)!=100)
    candidates={}
    # A real low-ink seam already separated distinct neighboring glyphs.
    # This is stronger evidence than a shared enclosing contour caused by
    # a thin connecting mark. Do not merge that explicit geometric split.
    locked=set(seam_locked)
    styled=set()
    for r in regions:
        key=r['id']
        if key not in allocation:continue
        ident=allocation[key]
        e=edits.get(key,{})
        if protected(e) or ident in locked:
            locked.add(ident)
            continue
        if (e.get('ink_fill','auto')!='auto' or e.get('ink_face','original')!='original'
                or e.get('white_outline_px') is not None or e.get('ink_palette')):
            styled.add(ident)
        if r.get('focus_review') or r.get('export_kind') not in ('tight_sfx','tight_text','tight_reviewed'):
            continue
        shape=_scope(r,e)
        if shape is not None:
            candidates[ident]=(np.asarray(shape,np.int32),_box(shape))
    if len(candidates)<2:return
    contours,hierarchy=cv.findContours(np.uint8(gray<175),cv.RETR_TREE,cv.CHAIN_APPROX_SIMPLE)
    if hierarchy is None:return
    height,width=gray.shape
    def area(b):return int(np.prod(np.maximum(0,b[2:]-b[:2])))
    def nested(a,b):
        overlap=area(np.r_[np.maximum(a[:2],b[:2]),np.minimum(a[2:],b[2:])])
        return overlap>=.85*min(area(a),area(b))
    kernel=cv.getStructuringElement(cv.MORPH_ELLIPSE,(5,5))
    displaced=set()
    group_ids={int(i) for i in np.unique(groups) if i>0}
    for gid in sorted(group_ids):
        if gid>len(contours):continue
        # An accepted nested contour is still a radical/counter of the
        # surrounding verified outline. Never re-split the recovered glyph
        # by subsequently ranking that smaller inner contour on its own.
        parent=int(hierarchy[0,gid-1,3])
        nested_in_glyph=False
        while parent>=0:
            if parent+1 in group_ids:
                nested_in_glyph=True
                break
            parent=int(hierarchy[0,parent,3])
        if nested_in_glyph:continue
        contour=contours[gid-1]
        x,y,w,h=cv.boundingRect(contour)
        if min(w,h)<8:continue
        l,t,r,b=max(0,x-2),max(0,y-2),min(width,x+w+2),min(height,y+h+2)
        win=np.s_[t:b,l:r]
        shell=cv.drawContours(np.zeros((b-t,r-l),np.uint8),contours,int(gid)-1,1,
                              cv.FILLED,offset=(-l,-t))>0
        confirmed=groups[win]==gid
        if not confirmed.any():continue
        # Re-check contour identity: a mismatch in OpenCV contour ordering
        # must not cause any reassignment.
        if np.count_nonzero(confirmed & shell)<.98*np.count_nonzero(confirmed):
            continue
        solid=shell & (gray[win]<175) & (alpha[win]>=.31)
        if solid.sum()<16:continue
        current=owners[win]
        seen=set(map(int,np.unique(current[solid])))-{0,unassigned}
        if not seen or seen&locked or not seen<=candidates.keys():
            continue
        # An actual overlapping/nested detector conflict, not two intended
        # side-by-side letters accidentally connected by a thin stroke.
        boxes=[candidates[k][1] for k in seen]
        if not all(nested(a,b) for i,a in enumerate(boxes) for b in boxes[i+1:]):
            continue
        eligible=[]
        for ident,(shape,box) in candidates.items():
            if not all(nested(box,other) for other in boxes):continue
            ix=max(0,min(x+w,box[2])-max(x,box[0]))
            iy=max(0,min(y+h,box[3])-max(y,box[1]))
            if w-ix>max(3.,.05*w) or h-iy>max(3.,.05*h):continue
            if shape.ndim==1:
                ys,xs=np.ogrid[t:b,l:r]
                inside=(xs>=box[0])&(xs<box[2])&(ys>=box[1])&(ys<box[3])
            else:
                inside=cv.fillPoly(np.zeros(shell.shape,np.uint8),[shape-[l,t]],1)>0
            if np.count_nonzero(solid&inside)<.90*solid.sum():continue
            eligible.append((area(box),ident))
        if not eligible:continue
        # Tightest complete scope wins, not the biggest overlapping rectangle
        # or the tiny fragment that happens to include all of an inner stroke.
        _,chosen=min(eligible)
        if len(seen)==1:
            previous=next(iter(seen))
            if chosen==previous or area(candidates[chosen][1])>=.85*area(candidates[previous][1]):
                continue
            if previous in styled and chosen not in styled:
                # Don't abandon an intact layer's explicit style in favor
                # of an untouched redundant detector. A tighter complete
                # scope with its own explicit style can take its own glyph.
                continue
        # Include anti-aliased rim pixels, not neighboring outside letters.
        # Ownership changes only; original donor alpha/RGB are untouched.
        fringe=(cv.dilate(np.uint8(solid),kernel)>0)&(alpha[win]>0)
        eligible_ink=(shell|fringe)&(alpha[win]>0)&~np.isin(current,list(locked))
        # Do not take any unrelated owner's exterior pixels just because a
        # one-pixel dilation overlaps its scope.
        eligible_ink &= shell | np.isin(current,[*seen,unassigned,0])
        current[eligible_ink]=chosen
        displaced.update(seen-{chosen})
    # A JPEG speck left outside a recovered glyph must not leave a phantom
    # independently editable box. Keep these exact donor samples on the
    # unassigned layer so the rendered page still has every original pixel.
    if displaced:
        peak=np.zeros(max(allocation.values())+1,np.float32)
        np.maximum.at(peak,owners.ravel(),alpha.ravel())
        for ident in displaced:
            if peak[ident]<.14:
                owners[owners==ident]=unassigned


def coalesce_redundant_sfx(owners, allocation, alpha, regions, edits, *, locked=(), prior_aliases=None):
    """Coalesce duplicate source detections of one translated SFX sequence.

    Only nested, substantially overlapping automatic open-text rectangles
    can qualify, and the actual assigned ink must form an aligned run.
    Independent donor, explicit exact split, move/scale and verified seam
    instructions remain authoritative.  The return aliases are editor
    metadata; every original alpha sample is retained.
    """
    locked=set(locked)
    prior_aliases=prior_aliases or {}
    rows=[]
    def area(b):
        return int(np.prod(np.maximum(0,b[2:]-b[:2])))
    def actual(index):
        y,x=np.nonzero((owners==index)&(alpha>=.28))
        if len(x)<16:return None
        return np.array([x.min(),y.min(),x.max()+1,y.max()+1])
    for r in regions:
        key=r['id']; i=allocation.get(key); e=edits.get(key,{})
        if i is None or i in locked or r.get('focus_review') or r.get('export_kind')!='tight_sfx':continue
        if (_manual(e) or e.get('split_ink_mask') is not None or e.get('whole_area')
            or e.get('direct_excluded') or e.get('no_paste') or
            ((tuple(e.get('paste_offset') or (0,0))!=(0,0) or e.get('paste_scale',100)!=100)
             and key not in prior_aliases.values())):
            continue
        shape=_scope(r,e)
        if shape is None:continue
        b=_box(shape); ab=actual(i)
        rows.append((key,i,b,ab,e))
    aliases={}
    style=lambda e: (e.get('ink_fill','auto'),e.get('ink_face','original'),e.get('white_outline_px'),e.get('ink_palette') or {})
    for parent,pi,pbox,pa,pe in sorted(rows,key=lambda row:-area(row[2])):
        if parent in aliases:continue
        for child,ci,cbox,ca,ce in rows:
            if child==parent or child in aliases or area(cbox)>area(pbox):continue
            moved=tuple(pe.get('paste_offset') or (0,0))!=(0,0) or pe.get('paste_scale',100)!=100
            if moved and prior_aliases.get(child)!=parent:continue
            overlap=area(np.r_[np.maximum(pbox[:2],cbox[:2]),np.minimum(pbox[2:],cbox[2:])])
            if not area(cbox) or overlap<.85*area(cbox) or area(cbox)<.30*area(pbox):continue
            # Don't collapse different explicit appearance choices. A
            # previously established parent style may propagate to the
            # redundant detector when both otherwise match the same ink.
            if style(ce)!=style(pe) and style(ce)!=style({}):continue
            p=actual(pi);c=actual(ci)
            if p is None and c is None:continue
            if p is None: # use broad envelope's stable id, not empty child
                p=c
            if c is None:
                # A wholly redundant child contains no independent ink.
                # Require direct overlap of the actual parent ink with it.
                hit=np.count_nonzero((owners[cbox[1]:cbox[3],cbox[0]:cbox[2]]==pi)&(alpha[cbox[1]:cbox[3],cbox[0]:cbox[2]]>=.28))
                if hit<16:continue
            else:
                sizep=p[2:]-p[:2];sizec=c[2:]-c[:2]
                centerp=(p[:2]+p[2:])/2;centerc=(c[:2]+c[2:])/2
                env=np.r_[np.minimum(p[:2],c[:2]),np.maximum(p[2:],c[2:])]
                axis=int(np.argmax(env[2:]-env[:2]))
                cross=1-axis
                gap=max(0,max(p[axis],c[axis])-min(p[axis+2],c[axis+2]))
                cross_overlap=max(0,min(p[cross+2],c[cross+2])-max(p[cross],c[cross]))
                # Near-coincident detector envelopes alone are not enough.
                # The actual ink must be in a coherent row/column rather
                # than distant or side-by-side independent marks.
                if (cross_overlap<.42*min(sizep[cross],sizec[cross]) or
                    abs(centerp[cross]-centerc[cross])>.62*max(sizep[cross],sizec[cross]) or
                    gap>max(7,.28*max(sizep[axis],sizec[axis]))):continue
            owners[owners==ci]=pi
            aliases[child]=parent
    return aliases


def coalesce_duplicate_text_sfx(owners, allocation, alpha, regions, edits, *, locked=()):
    """Merge a same-box tight_text + tight_sfx duplicate pair, SFX wins.

    The detector sometimes reports one outlined SFX glyph group as both
    text and SFX with (nearly) the same box.  Whichever row happened to
    own the ink then decided the style path, so one route left old
    strokes showing through and another filled the glyph solid.  Merge
    the ink ownership into the SFX row and alias the text row to it;
    explicit style fields from either row survive, SFX winning ties.
    Returns ``(aliases, merged_edits)``.
    """
    locked=set(locked)
    rows=[]
    for r in regions:
        key=r['id']; i=allocation.get(key); e=edits.get(key,{})
        if (i is None or i in locked or r.get('focus_review')
                or r.get('export_kind') not in ('tight_text','tight_sfx')
                or r.get('export_outline') or _manual(e)
                or e.get('split_ink_mask') is not None or e.get('whole_area')
                or e.get('direct_excluded') or e.get('no_paste')):
            continue
        shape=_scope(r,e)
        if shape is None:continue
        rows.append((key,i,_box(shape),r,e))
    def area(b):
        return int(np.prod(np.maximum(0,b[2:]-b[:2])))
    aliases={}; merged={}
    style_fields=('ink_fill','ink_hollow_lock','ink_face','ink_palette','white_outline_px','sfx_backing','connected_backing','connected_backing_px')
    for sfx_key,sfx_i,sfx_box,sfx_r,sfx_e in rows:
        if sfx_r.get('export_kind')!='tight_sfx' or sfx_key in aliases:
            continue
        for key,i,box,r,e in rows:
            if (key==sfx_key or key in aliases or r.get('export_kind')!='tight_text'):
                continue
            overlap=area(np.r_[np.maximum(sfx_box[:2],box[:2]),np.minimum(sfx_box[2:],box[2:])])
            if not overlap or overlap<.85*min(area(sfx_box),area(box)):
                continue
            if min(area(sfx_box),area(box))<.60*max(area(sfx_box),area(box)):
                continue
            owners[owners==i]=sfx_i
            aliases[key]=sfx_key
            combined=dict(sfx_e)
            for field in style_fields:
                if field not in combined and field in e:
                    combined[field]=e[field]
            if combined!=sfx_e:
                merged[sfx_key]=combined
    return aliases,merged


def redundant_empty_outline_aliases(owners,allocation,alpha,faces,groups,regions,edits,aliases):
    """Resolve only a truly empty broad SFX shell to one outlined child.

    Real neighboring glyphs and bubble text retain their own owners. Require
    verified *face rim* contact as well as an enclosed tight SFX scope; an
    ordinary smaller detector touching the old rectangle is not a match.
    """
    style_fields=('ink_fill','ink_hollow_lock','ink_face','ink_palette','white_outline_px','sfx_backing','connected_backing','connected_backing_px')
    items=[]
    for r in regions:
        key=r['id'];e=edits.get(key,{})
        if (key not in allocation or r.get('export_kind')!='tight_sfx'
                or r.get('export_outline') or r.get('focus_review') or
                _manual(e) or e.get('split_ink_mask') is not None or
                e.get('whole_area') or e.get('no_paste') or e.get('direct_excluded')):
            continue
        shape=_scope(r,e)
        if shape is None:continue
        b=_box(shape)
        # All bounds are donor page coordinates and may need clipping.
        h,w=alpha.shape
        b=np.clip(b,[0,0,0,0],[w,h,w,h]);x,y,u,v=b
        if x>=u or y>=v:continue
        items.append((key,allocation[key],b,e))
    if len(items)<2:return {},{}
    resolved={};inherited={}
    # Only the few actual empty candidates need a full-page scan; calculate
    # core counts once for every original layer.
    counts=np.bincount(owners[alpha>=.28].ravel(),minlength=max(allocation.values())+1)
    for parent,pid,pb,pe in items:
        if counts[pid]>=8 or parent in aliases or parent in aliases.values():continue
        a,b,u,v=map(int,pb)
        win=np.s_[b:v,a:u]
        area=(u-a)*(v-b)
        if area<=0:continue
        values=[]
        rim=cv.dilate(np.uint8(faces[win]),np.ones((5,5),np.uint8))>0
        # Bright interiors are face masks, not ink; vote on surrounding
        # real strokes only, never underlying artwork or detector pixels.
        vote=(alpha[win]>=.42)&rim
        for child,cid,cb,ce in items:
            if child==parent or child in aliases:continue
            l,t,r,z=map(int,cb);ca=(r-l)*(z-t)
            inter=max(0,min(u,r)-max(a,l))*max(0,min(v,z)-max(b,t))
            if ca<=0 or ca>.85*area or inter<.90*ca:continue
            n=int(np.count_nonzero(vote&(owners[win]==cid)))
            if n<24 or n<.10*counts[cid]:continue
            values.append((n,child,ce))
        if not values:continue
        values.sort(key=lambda p:-p[0]);n,child,ce=values[0]
        if n<.90*sum(e[0] for e in values):continue
        resolved[parent]=child
        # Preserve the canonical child's explicit appearance (including an
        # explicit Auto choice) over its redundant parent's older settings.
        if not any(k in ce for k in style_fields):
            patch={k:pe[k] for k in style_fields if k in pe}
            if patch:inherited[child]={**ce,**patch}
    return resolved,inherited
