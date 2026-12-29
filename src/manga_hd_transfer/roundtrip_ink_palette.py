"""Per-lettering palette; pigment, the outline, and enclosed space are separate."""
from __future__ import annotations

import re
import cv2 as cv
import numpy as np

from .roundtrip_stroke_geometry import oriented_extent, opposing_channel_mask, representative_ink, preserve_open_channels

from .roundtrip_ink_fill import (glyph_white_outline, glyph_inner_white_outline,
                                complete_glyph_outline, validated_white_outline_px)

FIELDS = frozenset({'face', 'outline', 'counter', 'sides', 'contrast', 'before_dark_contrast'})
SIDES = ('auto','outer','inner','both')
WHITE = np.full(3,255,dtype=np.float32)
HEX = re.compile(r'#[0-9a-fA-F]{6}\Z')
GLYPH_ALPHA_FLOOR = .14


def validated_palette(palette):
    if type(palette) is not dict or set(palette)-FIELDS:
        raise ValueError('无效的自定义字色设置。')
    p=dict(palette)
    for k,v in p.items():
        if k=='sides':
            if v not in SIDES:
                raise ValueError('描边位置不正确。')
        elif k=='contrast':
            if v not in ('adaptive','block','dark_white'):raise ValueError('无效的清晰强化模式。')
        elif k=='before_dark_contrast':
            if v not in ('none','adaptive','block') or p.get('contrast')!='dark_white':
                raise ValueError('无效的深底白字样式恢复记录。')
        elif not isinstance(v,str) or HEX.fullmatch(v) is None:
            raise ValueError('颜色必须为 #RRGGBB。')
        else:
            p[k]=v.upper()
    return p


def without_dark_white(palette):
    """Restore the previously selected contrast mode without touching other
    palette settings, or simply remove the new preset."""
    p=dict(palette or {})
    if p.get('contrast')=='dark_white':
        prior=p.pop('before_dark_contrast','none')
        p.pop('contrast',None)
        if prior!='none':p['contrast']=prior
    return p


def pigment(palette,name,default=WHITE):
    code=palette.get(name)
    if code is None:
        return default
    return np.array([int(code[i:i+2],16) for i in (1,3,5)],dtype=np.float32)


def outline_sides(palette, *, auto_inner=False):
    """Resolve the same side policy in the result, live editor and ink PNG."""
    mode=palette.get('sides','auto')
    return mode in ('inner','both') or (mode=='auto' and auto_inner),mode!='inner'


def outline_width(requested, palette, *, inherited=0):
    """A saved zero disables the rim even when an outline pigment is set."""
    if requested is None:
        requested=inherited or (3 if 'outline' in palette or
                                palette.get('sides','auto')!='auto' else 0)
    return validated_white_outline_px(requested)


def composite_outline(alpha, rgb, stroke, tint, *, counters=None):
    """Put a straight-RGB rim behind ink, never multiplying face tint into it.

    Parameters may be views owned by the caller and are deliberately updated
    in place. Optional counters identify intentionally opaque holes whose
    inner keyline is above their fill rather than hidden behind it.
    """
    edge=stroke>0
    if not edge.any():
        return
    if counters is not None:
        counter_edge=counters&edge
        weight=stroke[counter_edge,None]
        color=tint if np.ndim(tint)<=1 else tint[counter_edge]
        value=rgb[counter_edge]*(1-weight)+color*weight
        rgb[counter_edge]=np.rint(value) if rgb.dtype==np.uint8 else value
    ink=alpha[edge]
    behind=stroke[edge]*(1-ink)
    total=ink+behind
    color=tint if np.ndim(tint)<=1 else tint[edge]
    value=(rgb[edge]*ink[:,None]+color*behind[:,None])/total[:,None]
    rgb[edge]=np.rint(value) if rgb.dtype==np.uint8 else value
    alpha[edge]=total


def ring_mask(glyph, permit, radius, *, inner=False, outer=True, topology=None, adaptive=False,
              inner_glyph=None, inner_topology=None):
    """Draw around accepted glyphs; very thin counters are not painted shut."""
    radius=validated_white_outline_px(radius)
    if outer:
        stroke=glyph_white_outline(glyph,permit,radius,topology=topology)
    else:
        stroke=np.zeros(glyph.shape,np.float32)
    if not inner or not radius:
        return stroke
    if outer:
        # Inner+outer means a rim on every side of every stroke.  The
        # exterior/inner split missed semi-enclosed inter-stroke
        # channels and narrow counters, breaking the rim along strokes;
        # the complete dilation band covers them (deep counter centres
        # stay open).  This is the shared implementation for the
        # automatic pipeline and the repair tools (live layout /
        # direct-white / white-layer all funnel through ring_mask).
        np.maximum(stroke,complete_glyph_outline(glyph,permit,radius,
                                                 topology=topology),out=stroke)
        if inner_glyph is not None:
            np.maximum(stroke,complete_glyph_outline(inner_glyph,permit,radius,
                                                     topology=inner_topology),out=stroke)
    # Geometry for the outer rim follows weak antialiased coverage, while
    # internal counters use actual solid strokes. Dark JPEG fringe may span
    # a one-pixel slit: treating it as stroke erases its inner topology.
    fine_counters=inner_glyph is not None
    if fine_counters:
        glyph=inner_glyph
        topology=inner_topology
        if outer:
            # A weak matte can falsely close a gap that is open in the
            # solid geometry. If only the weak outer rim and solid inner
            # rim are used, that gap is excluded by BOTH. Merge the solid
            # outer rim as well; its narrower seed cannot extend the old
            # exterior envelope.
            np.maximum(stroke,glyph_white_outline(glyph,permit,radius,topology=topology),out=stroke)
    if not adaptive:
        return np.maximum(stroke,glyph_inner_white_outline(glyph,permit,radius,topology=topology))
    barrier=glyph if topology is None else (glyph|topology)
    ext=np.pad(np.uint8(~barrier),1,constant_values=1)
    cv.floodFill(ext,None,(0,0),2,flags=4)
    holes=ext[1:-1,1:-1]==1
    if not np.any(holes&permit):
        return stroke
    _,ids,stats,_=cv.connectedComponentsWithStats(np.uint8(holes),connectivity=4)
    dist=cv.distanceTransform(np.pad(np.uint8(~glyph),1,constant_values=1),
                              cv.DIST_L2,cv.DIST_MASK_PRECISE)[1:-1,1:-1]
    for i,(x,y,w,h,n) in enumerate(stats[1:],1):
        box=np.s_[y:y+h,x:x+w]
        hole=ids[box]==i
        allowed=hole&permit[box]
        if n<4 or allowed.sum()<.72*n or not np.any(dist[box][allowed]<=2.5):
            continue
        depth=float(dist[box][hole].max())
        if depth<1.40:
            if fine_counters:
                # A single-pixel counter has no spare central pixel. Apply
                # an antialiased white separator rather than joining both
                # black strokes visually. This is not opaque counter fill.
                np.maximum(stroke[box],np.where(allowed,.92,0),out=stroke[box])
            continue
        # A medial ridge is always left transparent, including thin arms
        # within a larger hole. Merely retaining its global deepest pixel
        # lets a wide stroke plug thin side branches.
        d=dist[box]
        local=np.where(hole,d,0).astype(np.float32)
        ridge=hole&(local>=cv.dilate(local,np.ones((3,3),np.uint8))-1e-4)
        width=min(radius,depth-.60)
        weight=np.clip(width+1.-d,0,1)
        if fine_counters and depth<=2.1:
            weight=np.maximum(weight,np.where(d<=1.01,.92,0))
        np.maximum(stroke[box],np.where(allowed&~ridge,weight,0),out=stroke[box])
    return stroke


def contrast_ring(glyph, permit, radius, *, inner=True, outer=True,
                  topology=None, solid=None):
    """Per-component white keyline for difficult raster lettering.

    Geometry comes from the unmodified translated ink, never the result
    pixels. The nearest *solid* component determines the local stroke
    radius. Small kana/punctuation do not acquire the same large halo as
    a large SFX glyph; the original ink, existing white faces and medial
    counter ridges are kept. The requested radius is an upper bound.
    """
    cap=validated_white_outline_px(radius)
    if not cap or not glyph.any():
        return np.zeros(glyph.shape,np.float32)
    strong=representative_ink(glyph,solid)
    # Distance labels index the nearest connected black/colored ink
    # component; no bbox or background image controls the component radius.
    dist,near=cv.distanceTransformWithLabels(np.uint8(~strong),cv.DIST_L2,5,
                                             labelType=cv.DIST_LABEL_CCOMP)
    count,components,stats,_=cv.connectedComponentsWithStats(np.uint8(strong),connectivity=8)
    lookup=np.zeros(int(near.max())+1,np.float32)
    thick=cv.distanceTransform(np.uint8(strong),cv.DIST_L2,cv.DIST_MASK_PRECISE)
    compact=[]
    component_labels={}
    for i,(x,y,w,h,n) in enumerate(stats[1:],1):
        slot=np.s_[y:y+h,x:x+w]
        cc=components[slot]==i
        if not cc.any():continue
        # Stroke thickness and glyph dimensions both matter. Compact dots
        # stay legible, thin lines get a usable rim, and wide outlined
        # lettering needs its larger silhouette to separate from art.
        halfstroke=float(np.percentile(thick[slot][cc],75))
        span,size=oriented_extent(cc)
        # A long thin stroke is not a dot, even when its minor dimension
        # is only two or three pixels. Treating such strokes as punctuation
        # formerly capped their keyline at 1.5 px, leaving the spaces
        # between parallel letter strokes exposed to the artwork.
        elongated=(span>=14 and span>=3*size and n>=14)
        width=min(cap,max(2.,round(max(.13*size,1.15*halfstroke+1.5))))
        if elongated:
            width=min(cap,max(width,3.,round(.16*span)))
        elif span<=3 or n<8:
            width=min(cap,1.5)
        elif size>=14:
            # A compact, multi-counter ideograph has fine adjacent lines
            # even though its own ink component is relatively small.
            # Give the external keyline a little more contrast; the
            # counter-aware ring below still preserves meaningful holes.
            cavity=np.pad(np.uint8(~cc),1,constant_values=1)
            cv.floodFill(cavity,None,(0,0),2,flags=4)
            _,_,props,_=cv.connectedComponentsWithStats(np.uint8(cavity==1),connectivity=4)
            if np.count_nonzero(props[1:,4]>=4)>=2:
                width=min(cap,max(width,round(.18*size)))
        # Small punctuation, outline-only symbols and other thin hollow
        # marks need less backing than a full ideograph. Their weak matte
        # must not manufacture a white dot or a bridge to the preceding text.
        contours,_=cv.findContours(np.uint8(cc),cv.RETR_EXTERNAL,cv.CHAIN_APPROX_SIMPLE)
        enclosed=max((cv.contourArea(c) for c in contours),default=0.)
        small_mark=(min(w,h)<=10 and n<=110)
        thin_symbol=(max(w,h)<=52 and n<=.26*w*h and enclosed>=1.8*n
                     and halfstroke<=2.0)
        if not elongated and (small_mark or thin_symbol):
            # Components embedded inside an ideograph are not punctuation:
            # require a real inter-component gap on every side. The bbox
            # test is conservative for diagonally neighboring strokes.
            near_other=False
            for j,(xx,yy,ww,hh,_) in enumerate(stats[1:],1):
                if j==i:continue
                gx=max(xx-(x+w),x-(xx+ww),0)
                gy=max(yy-(y+h),y-(yy+hh),0)
                if np.hypot(gx,gy)<4.:
                    near_other=True;break
            if not near_other:
                compact.append(i)
                width=min(width,1.5 if min(w,h)<=3 else 2.)
        look=np.unique(near[slot][cc])
        component_labels[i]=look
        lookup[look]=np.maximum(lookup[look],width)
    # Preserve a gap around separately positioned small symbols. A dense
    # ideograph's separate strokes generally overlap in one or both axes;
    # do not thin those. Restrict only separable neighboring components.
    spacing_pairs=set()
    for i in compact:
        x,y,w,h,_=stats[i]
        for j,(xx,yy,ww,hh,_) in enumerate(stats[1:],1):
            if j==i:continue
            gx=max(xx-(x+w),x-(xx+ww),0)
            gy=max(yy-(y+h),y-(yy+hh),0)
            gap=float(np.hypot(gx,gy))
            if not 2<=gap<=12:continue
            if i not in component_labels or j not in component_labels:continue
            a=component_labels[i];b=component_labels[j]
            max_a=float(lookup[a].max());max_b=float(lookup[b].max())
            if max_a+max_b>gap-1.:
                limit=max(1.,(gap-1.)/2.)
                lookup[a]=np.minimum(lookup[a],limit)
                # The small mark may trim its own halo, but a single
                # nearby dot must not globally shrink a whole ideograph.
                # Keep only their local separating corridor clear.
                if j in compact:
                    lookup[b]=np.minimum(lookup[b],limit)
                spacing_pairs.add(tuple(sorted((i,j))))
    local=lookup[near]
    # Use the shared counter-aware ring; restrict its extent with the local
    # distance radius. Preserve all accepted pigment with source-over.
    ring=ring_mask(glyph,permit,cap,inner=inner,outer=outer,
                   topology=topology,adaptive=True,inner_glyph=strong,inner_topology=strong)
    # A sub-pixel AA ramp avoids staircase edges at the component boundary.
    weight=np.clip(local+1.-dist,0,1).astype(np.float32)
    out=np.minimum(ring,weight)
    # A busy underlying halftone should not show through the antialias of
    # the actual selected lettering or through one-pixel enclosed separators.
    # Keep big counters and all exterior letter/line spacing transparent.
    if outer:
        out[glyph&permit]=1.
        for i,j in spacing_pairs:
            x,y,w,h,_=stats[i];xx,yy,ww,hh,_=stats[j]
            l,t=max(0,min(x,xx)-cap),max(0,min(y,yy)-cap)
            r,b=min(glyph.shape[1],max(x+w,xx+ww)+cap),min(glyph.shape[0],max(y+h,yy+hh)+cap)
            win=np.s_[t:b,l:r]
            ca,cb=components[win]==i,components[win]==j
            da=cv.distanceTransform(np.uint8(~ca),cv.DIST_L2,cv.DIST_MASK_PRECISE)
            db=cv.distanceTransform(np.uint8(~cb),cv.DIST_L2,cv.DIST_MASK_PRECISE)
            mid=(np.abs(da-db)<=.72)&(da<=cap)&(db<=cap)&~glyph[win]
            # Clear only the actual bisector between adjacent marks.
            out[win][mid]=0.
    if inner:
        free=np.pad(np.uint8(~strong),1,constant_values=1)
        cv.floodFill(free,None,(0,0),2,flags=4)
        holes=free[1:-1,1:-1]==1
        _,ids,hole_stats,_=cv.connectedComponentsWithStats(np.uint8(holes),connectivity=4)
        for k,(x,y,w,h,n) in enumerate(hole_stats[1:],1):
            win=np.s_[y:y+h,x:x+w]
            hole=ids[win]==k
            if n>=2 and float(dist[win][hole].max())<=2.2:
                out[win][hole&permit[win]]=1.
        # Preserve actual opposed contour channels at any orientation,
        # including curved channels in a *single* connected character.
        # This replaces the axis-aligned parallel rectangle heuristic.
        seam=opposing_channel_mask(strong, (out>0)&permit&~glyph, cap)
        out[seam]=0.
        preserve_open_channels(strong,glyph,out,seam,cap)
    return out

def _tight_text_chamber(mask,closing=2):
    """One connected character/restricted stroke group, with opaque holes.

    Close only short gaps, then fill genuinely enclosed spaces. No rectangular
    corners are invented around a tilted or irregular glyph.
    """
    if not mask.any():return mask.copy()
    r=max(1,int(closing))
    kernel=cv.getStructuringElement(cv.MORPH_ELLIPSE,(2*r+1,2*r+1))
    # Work with padded geometry so morphology can't create border artefacts.
    padded=np.pad(mask.astype(np.uint8),r+2)
    closed=cv.morphologyEx(padded,cv.MORPH_CLOSE,kernel)
    closed |= padded
    closed=cv.dilate(closed,cv.getStructuringElement(cv.MORPH_ELLIPSE,(3,3)))
    free=np.uint8(closed==0)
    cv.floodFill(free,None,(0,0),2,flags=4)
    out=(closed>0)|(free==1)
    return out[r+2:-(r+2),r+2:-(r+2)]


def _text_band_backing(mask,axis,maximum_gap):
    """Tight row/column strips; bridges never extend below a short line."""
    # Rows always projected along axis 1; transpose for vertical columns.
    m=mask if axis==0 else mask.T
    occupied=m.any(axis=1)
    indices=np.flatnonzero(occupied)
    if len(indices)==0:return None
    cuts=np.flatnonzero(np.diff(indices)>2)+1
    runs=np.split(indices,cuts)
    if len(runs)<2:return None
    strips=[]
    out=np.zeros_like(m)
    for run in runs:
        a,b=int(run[0]),int(run[-1])+1
        _,xs=np.nonzero(m[a:b])
        if not len(xs):continue
        l,u=int(xs.min()),int(xs.max())+1
        out[a:b,l:u]=True
        strips.append((a,b,l,u))
    for (a,b,l,u),(c,d,v,w) in zip(strips,strips[1:]):
        # Connect the actual facing portions only. In particular, the lower
        # end of a longer vertical column does not paint under its neighbor.
        x0,x1=max(l,v),min(u,w)
        if x0<x1 and c-b<=maximum_gap:out[b:c,x0:x1]=True
    # A candidate must actually connect its lettering, not merely fill a
    # larger rectangle. Unrelated islands remain separate in the caller.
    n,_=cv.connectedComponents(np.uint8(out),connectivity=8)
    if n!=2:return None
    return out if axis==0 else out.T


def connected_text_backing(glyph, permit, radius, *, solid=None):
    """Connected white underneath real text, never a page/frame rectangle.

    Strong foreground determines separate lettering clusters. Distant
    punctuation/ink remains independent; weak matte cannot stretch a fill
    across the artwork. Compact sound effects use a contour-shaped chamber.
    For multi-letter text, local row/column spans connect across actual
    overlapping lines, leaving the area under shorter lines transparent.
    The original glyph layer is always composed independently.
    """
    cap=validated_white_outline_px(radius)
    if not cap or not glyph.any():return np.zeros(glyph.shape,np.float32)
    strong=representative_ink(glyph,solid)
    n,components,stats,_=cv.connectedComponentsWithStats(np.uint8(strong),connectivity=8)
    sizes=[max(int(w),int(h)) for x,y,w,h,area in stats[1:] if area>=12]
    typ=float(np.median(sizes)) if sizes else 8.
    # Connect normal line spacing, not long arbitrary distances between
    # isolated shapes. The cap is a maximum, not a demand to fill that area.
    proximity=max(3,min(12,int(round(.42*typ)),max(4,cap)))
    dil=cv.dilate(np.uint8(strong),cv.getStructuringElement(cv.MORPH_ELLIPSE,
                          (2*proximity+1,2*proximity+1)))>0
    count,groups,group_stats,_=cv.connectedComponentsWithStats(np.uint8(dil),connectivity=8)
    out=np.zeros(glyph.shape,bool)
    for k,(gx,gy,gw,gh,_) in enumerate(group_stats[1:],1):
        win=np.s_[gy:gy+gh,gx:gx+gw]
        group=groups[win]==k
        reliable=strong[win]&group
        if not reliable.any():continue
        # Include actual antialiased fringe within two pixels, not arbitrary
        # faint components farther away. Nothing crops original pigment.
        near=cv.dilate(np.uint8(reliable),cv.getStructuringElement(cv.MORPH_ELLIPSE,(5,5)))>0
        ink=glyph[win]&group&near
        ink|=reliable
        yy,xx=np.nonzero(ink);x,y,u,v=int(xx.min()),int(yy.min()),int(xx.max())+1,int(yy.max())+1
        sub=np.s_[y:v,x:u];m=ink[sub];ids=np.unique(components[win][reliable]);ids=ids[ids>0]
        largest=max((max(int(stats[j,2]),int(stats[j,3])) for j in ids),default=max(m.shape))
        # A single complex ideograph or an outlined SFX must follow actual
        # contours, not its rectangular envelope. Multiple letters can form
        # a continuous local block through proven neighboring text bands.
        compact=len(ids)<=1 or max(m.shape)<=1.35*largest
        candidates=[] if compact else [q for q in (
            _text_band_backing(m,0,2*proximity),_text_band_backing(m,1,2*proximity)) if q is not None]
        if candidates:
            backing=min(candidates,key=lambda q:int(q.sum()))
        else:
            backing=_tight_text_chamber(m,max(2,min(4,cap)))
        out[win][sub]|=backing
    return (out&permit).astype(np.float32)


def outlined_face_inner_stroke(alpha, rgb, face, permit, *, width=None):
    """A second, inner-only keyline for verified white-faced lettering.

    A recognized white face is not evidence that all its nested counters
    already have a readable white rim. Measure each enclosing glyph shell
    independently, rather than borrowing a narrow radius from unrelated
    thin strokes. The mask is behind the original black pigment and cannot
    expand outside the shell or paint verified paper, other owners or faces.
    """
    out=np.zeros(alpha.shape,np.float32)
    if face is None or not face.any() or width==0:
        return out
    solid=(alpha>=.52)&(rgb.max(axis=2)<=85)
    contours,_=cv.findContours(np.uint8(solid),cv.RETR_EXTERNAL,cv.CHAIN_APPROX_SIMPLE)
    for c in contours:
        x,y,w,h=cv.boundingRect(c)
        if min(w,h)<8:continue
        win=np.s_[y:y+h,x:x+w]
        shell=cv.drawContours(np.zeros((h,w),np.uint8),[c],0,1,cv.FILLED,offset=(-x,-y))>0
        evidence=face[win]&shell
        if evidence.sum()<max(18,.12*shell.sum()):continue
        ink=solid[win]&shell
        # All enclosed free spaces, not the outside of the outlined letter.
        free=np.pad(np.uint8(~ink),1,constant_values=1)
        cv.floodFill(free,None,(0,0),2,flags=4)
        holes=(free[1:-1,1:-1]==1)&shell
        _,labels,stats,_=cv.connectedComponentsWithStats(np.uint8(holes),connectivity=4)
        dist=cv.distanceTransform(np.uint8(~ink),cv.DIST_L2,cv.DIST_MASK_PRECISE)
        dark_depth=cv.distanceTransform(np.uint8(ink),cv.DIST_L2,cv.DIST_MASK_PRECISE)
        wall_reach=max(2,round(.035*min(w,h)))
        local_wall=cv.dilate(dark_depth,np.ones((2*wall_reach+1,)*2,np.uint8))
        # A large sound effect must have a proportionately visible rim.
        target=min(8,max(3,round(.043*min(w,h)))) if width is None else width
        for i,(lx,ly,lw,lh,n) in enumerate(stats[1:],1):
            pocket=labels==i
            if n<4 or np.count_nonzero(pocket&evidence)>.20*n:continue
            if width is None:
                # The imported thin black outline already bounds a true
                # transparent aperture; automatically adding white here
                # obscures the aperture without improving the glyph.
                # A thick nested ink keyline can still qualify; explicit
                # inner/both outline requests remain fully supported.
                rim=(cv.dilate(np.uint8(pocket),np.ones((3,3),np.uint8))>0)&ink
                if rim.any() and np.quantile(local_wall[rim],.50)<max(2.6,.024*min(w,h)):
                    continue
            allowed=pocket&permit[win]&~evidence
            if allowed.sum()<.72*n:continue
            depth=float(dist[pocket].max())
            # Preserve an open center whenever there is room. Even a 1px
            # slit receives a fully visible separator; dark ink is untouched.
            effective=min(float(target),max(1.,depth-1.))
            weight=np.clip(effective+1.-dist,0,1)
            if target>=2:
                weight=np.maximum(weight,np.where(dist<=1.01,1.,0.))
            if depth>=2:
                weight[pocket&(dist>=depth-.01)]=0
            np.maximum(out[win],np.where(allowed,weight,0),out=out[win])
    return out


def contrast_clean_matte(donor, alpha):
    """Suppress verified near-white neutral matte, never strong glyph pixels.

    RGB white-backed returns can hold faint checkerboard/JPEG contamination
    between letter strokes. Reconstruct only the antialias fringe immediately
    adjoining real ink; weak disconnected neutral paper haze must not become
    another stroke or trigger a white halo. Genuine RGBA callers opt out.
    """
    a=alpha.astype(np.float32,copy=True)
    if donor.shape[:2]!=a.shape:return a
    # Only clean when an actual, high-confidence ink population exists.
    strong=a>=.25
    if np.count_nonzero(strong)<8:return a
    raw=np.asarray(donor[...,:3])
    neutral=(raw.max(2).astype(np.int16)-raw.min(2).astype(np.int16))<=12
    weak=(a>0)&(a<.14)&neutral&(raw.min(2)>=220)
    distance=cv.distanceTransform(np.uint8(~strong),cv.DIST_L2,cv.DIST_MASK_PRECISE)
    a[weak&(distance>1.75)]=0
    return a


def style_rgba(donor, alpha, rgb, palette, radius, permit, *, keep_holes=True,
               auto_inner=False, glyph_seed=None, topology=None, counter_mask=None, outline_output=None,
               inner_glyph_seed=None, inner_topology=None, clean_matte=False,
               counter_exclude=None):
    """Return a styled layer, without re-extraction or alpha quantization."""
    a=(contrast_clean_matte(donor,alpha) if clean_matte and palette.get('contrast') in ('adaptive','block') and radius
       else alpha.astype(np.float32,copy=True))
    color=np.broadcast_to(np.asarray(rgb,np.float32),(*a.shape,3)).copy()
    if 'face' in palette:
        color[a>0]=pigment(palette,'face')
    glyph=a>GLYPH_ALPHA_FLOOR if glyph_seed is None else glyph_seed
    filled=None
    if keep_holes and 'counter' in palette:
        filled=(compact_counters(donor,permit,glyph) if counter_mask is None
                else (counter_mask & permit & ~glyph))
        # The counter geometry can contain antialiased donor pigment.
        # Backing is always UNDER ink; do not paint over an existing glyph.
        filled &= ~glyph
        if counter_exclude is not None:filled &= ~counter_exclude
        composite_outline(a,color,filled.astype(np.float32),pigment(palette,'counter'))
    if radius and glyph.any():
        inner,outer=outline_sides(palette,auto_inner=auto_inner)
        if palette.get('contrast')=='block':
            stroke=connected_text_backing(glyph,permit,radius,solid=(a>=.52)&glyph)
        elif palette.get('contrast')=='adaptive':
            stroke=contrast_ring(glyph,permit,radius,inner=inner,outer=outer,
                                 topology=topology,solid=(a>=.52)&glyph)
        else:
            stroke=ring_mask(glyph,permit,radius,inner=inner,outer=outer,
                             topology=topology,adaptive=True,inner_glyph=inner_glyph_seed,
                             inner_topology=inner_topology)
        if outline_output is not None:
            outline_output[:]=stroke>0
        composite_outline(a,color,stroke,pigment(palette,'outline'),
                          counters=filled if inner else None)
    return a,np.clip(color,0,255)


def alpha_style(donor, matte, rgb, palette, radius, permit, **opts):
    """8-bit PNG adapter for the shared floating-point style renderer."""
    a,color=style_rgba(donor,matte.astype(np.float32)/255,rgb,palette,
                       radius,permit,**opts)
    return np.uint8(np.rint(a*255)),np.uint8(np.rint(color))


def compact_counters(donor, permit, glyph):
    """Close a one-pixel break only when almost the entire rim is observed."""
    from .roundtrip_ink_fill import solid_white_counters
    out=solid_white_counters(donor,permit,glyph)
    core=permit&glyph&(donor.min(2)<219)
    _,lab,stats,_=cv.connectedComponentsWithStats(np.uint8(core),connectivity=8)
    kernel=cv.getStructuringElement(cv.MORPH_ELLIPSE,(3,3))
    for i,(x,y,w,h,n) in enumerate(stats[1:],1):
        if not (7<=min(w,h)<=max(w,h)<=180 and n>=24
                and x>1 and y>1 and x+w+2<=core.shape[1] and y+h+2<=core.shape[0]):
            continue
        win=np.s_[y-2:y+h+2,x-2:x+w+2]
        ink=lab[win]==i
        closed=cv.morphologyEx(np.uint8(ink),cv.MORPH_CLOSE,kernel)>0
        free=np.uint8(~closed)
        cv.floodFill(free,None,(0,0),2,flags=4)
        _,holes,props,_=cv.connectedComponentsWithStats(np.uint8(free==1),connectivity=4)
        for j,(_,_,_,_,size) in enumerate(props[1:],1):
            if not 6<=size<=min(4600,.80*w*h):
                continue
            hole=holes==j
            if np.any(hole&~permit[win]) or np.mean(donor[win].min(2)[hole]>=188)<.85:
                continue
            rim=(cv.dilate(np.uint8(hole),kernel)>0)&~hole
            if np.count_nonzero(ink&rim)<.90*np.count_nonzero(rim):
                continue
            out[win]|=hole&(donor[win].min(2)>=188)
    return out
