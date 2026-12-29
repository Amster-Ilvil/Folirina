"""Recover opaque lettering interiors from a white-matted return."""
from __future__ import annotations
import cv2 as cv
import numpy as np


def validated_ink_fill(mode):
    if not isinstance(mode,str) or mode not in ('auto','white','hollow','solid_white','underlay_cutout'):
        raise ValueError('无效的译字填充方式。')
    return mode


def underlay_cutout_matte(donor, window, scope, *, radius=2):
    """Build a soft underlay-cutout matte that reveals original donor pixels.

    Used when placing the white-background translation underneath the cleaned
    plate and punching a tight dilated hole around the lettering silhouette.
    """
    radius=max(0,min(16,int(radius)))
    crop=donor[window]
    gray=cv.cvtColor(crop,cv.COLOR_RGB2GRAY)
    cross=cv.getStructuringElement(cv.MORPH_CROSS,(3,3))
    sealed=cv.dilate((gray<175).astype(np.uint8),cross)
    ext=np.pad((sealed==0).astype(np.uint8),1,constant_values=1)
    cv.floodFill(ext,None,(0,0),2,flags=4)
    enclosed=(ext[1:-1,1:-1]==1)
    solid=((gray<185)|enclosed).astype(np.uint8)
    solid&=np.asarray(scope,dtype=np.uint8)
    if radius>0:
        k=cv.getStructuringElement(cv.MORPH_ELLIPSE,(2*radius+1,2*radius+1))
        halo=cv.dilate(solid,k)
    else:
        halo=solid
    alpha=cv.GaussianBlur(halo.astype(np.float32),(3,3),0.7)
    alpha=np.where(scope,alpha,0.0)
    return np.clip(alpha,0.0,1.0)


def validated_white_outline_px(value):
    if type(value) is not int or not 0 <= value <= 16:
        raise ValueError('字体白边必须是 0–16 px 的整数。')
    return value


def perceptible_ink(donor):
    return donor.min(axis=2) < 225


def glyph_white_outline(glyphs, scope, radius, *, topology=None):
    """Exterior-only, antialiased white stroke. Enclosed counters stay open."""
    radius=validated_white_outline_px(radius)
    glyphs=np.asarray(glyphs,dtype=bool)
    if not radius or not glyphs.any():
        return np.zeros(glyphs.shape,np.float32)
    # Flood external space, rather than outlining into the enclosed counters.
    barrier=glyphs if topology is None else (glyphs | topology)
    outside=np.pad((~barrier).astype(np.uint8),1,constant_values=1)
    cv.floodFill(outside,None,(0,0),2,flags=4)
    distance=cv.distanceTransform(np.pad((~glyphs).astype(np.uint8),1,constant_values=1),cv.DIST_L2,5)[1:-1,1:-1]
    # Full strength out to the nominal radius, one AA pixel beyond it.
    # The old radius+.5 ramp was only 50% white AT the nominal width, so
    # the visible rim was ~1px thinner than requested and broke up into
    # grey segments over dark art.
    return np.where((outside[1:-1,1:-1]==2)&scope,
                    np.clip(radius+1.-distance,0,1),0).astype(np.float32)


def complete_glyph_outline(glyphs, scope, radius, *, topology=None):
    """Complete round-join rim around every stroke, inside and out.

    This is the Euclidean dilation band (the SDF form of an elliptical
    kernel dilation) minus the glyph itself: every non-glyph pixel within
    ``radius`` of a stroke is rim, whether it lies on the exterior, in a
    counter, or in the semi-enclosed negative space between strokes.
    The exterior-flood + inner-counter split left exactly those
    semi-enclosed channels (e.g. the right side of 沿) and narrow
    counters without a rim, so the white edge looked broken along the
    strokes.  Deep counters keep their open centre automatically
    (centre depth > radius).  Foreign ink named by ``topology`` is never
    painted over, and the band is composited behind the ink, so strokes
    are never eaten.
    """
    radius=validated_white_outline_px(radius)
    glyphs=np.asarray(glyphs,dtype=bool)
    if not radius or not glyphs.any():
        return np.zeros(glyphs.shape,np.float32)
    distance=cv.distanceTransform(np.pad((~glyphs).astype(np.uint8),1,constant_values=1),
                                  cv.DIST_L2,cv.DIST_MASK_PRECISE)[1:-1,1:-1]
    band=np.clip(radius+1.-distance,0,1)
    allowed=np.asarray(scope,dtype=bool)&~glyphs
    if topology is not None:
        allowed&=~(np.asarray(topology,dtype=bool)&~glyphs)
    return np.where(allowed,band,0).astype(np.float32)


def glyph_inner_white_outline(glyphs, scope, radius, *, topology=None):
    """Stroke the inside boundary of actual counters, never the colored ink.

    Keep the open visual center of each counter. For a very narrow counter
    with no room for two edges plus a center, retain at least one white
    separating edge without dilating into the glyph.
    """
    radius=validated_white_outline_px(radius)
    glyphs=np.asarray(glyphs,dtype=bool)
    out=np.zeros(glyphs.shape,np.float32)
    if not radius or not glyphs.any():
        return out
    barrier=glyphs if topology is None else (glyphs | topology)
    free=np.pad(np.uint8(~barrier),1,constant_values=1)
    cv.floodFill(free,None,(0,0),2,flags=4)
    holes=free[1:-1,1:-1]==1
    if not holes.any():
        return out
    dist=cv.distanceTransform(np.pad(np.uint8(~glyphs),1,constant_values=1),cv.DIST_L2,5)[1:-1,1:-1]
    _,labels,stats,_=cv.connectedComponentsWithStats(np.uint8(holes),connectivity=4)
    for k,(x,y,w,h,area) in enumerate(stats[1:],1):
        if area<6:
            continue
        win=np.s_[y:y+h,x:x+w]
        hole=labels[win]==k
        # The complete, accepted glyph must bound the counter. A clipped
        # region or a nearby, unaccepted glyph may inform topology only.
        accepted=hole & scope[win]
        if np.count_nonzero(accepted)<.72*area or not np.any(dist[win][accepted]<=2.5):
            continue
        depth=float(dist[win][hole].max())
        if depth>2*radius+1:
            width=float(radius)
        else:
            width=min(float(radius),max(1.,depth-.85))
        out[win][accepted]=np.clip(width+1.-dist[win][accepted],0,1)
    return out


def _joined_strip(contour):
    """A nearly parallel-sided short stroke, not a tapered gap/counter."""
    area=cv.contourArea(contour)
    if area<38:
        return None
    length=cv.arcLength(contour,True)
    quad=cv.approxPolyDP(contour,.045*length,True).reshape(-1,2)
    if len(quad)!=4 or not cv.isContourConvex(quad):
        return None
    (cx,cy),(a,b),_=cv.minAreaRect(contour)
    thin,long=sorted((a,b))
    if thin<3 or not 2.15<=long/thin<=6.2 or area/(thin*long)<.77:
        return None
    hull=cv.contourArea(cv.convexHull(contour))
    if area<.90*hull:
        return None
    sides=np.linalg.norm(np.roll(quad,-1,axis=0)-quad,axis=1)
    if min(sides[0],sides[2])<.63*max(sides[0],sides[2]) or min(sides[1],sides[3])<.63*max(sides[1],sides[3]):
        return None
    return np.array([cx,cy]),thin,long,area


def _interior_labels(contours,tree,first,distance,*,joined):
    """Exterior support can miss a white stroke trapped between joined radicals."""
    holes=[]
    j=first
    while j!=-1:
        holes.append(j)
        j=tree[j,0]
    if not joined:
        return distance
    accepted={j for j in holes if distance.get(j,False)}
    samples={j:strip for j in accepted if tree[j,2]==-1
             if (strip:=_joined_strip(contours[j])) is not None}
    recovered=[]
    for j in holes:
        if j in accepted or tree[j,2]!=-1:
            continue
        strip=_joined_strip(contours[j])
        if strip is None:
            continue
        center,thin,long,area=strip
        for peer,(center2,thin2,long2,area2) in samples.items():
            gap=np.linalg.norm(center-center2)
            if (.65<=thin/thin2<=1.50 and .62<=long/long2<=1.42
                    and .59<=area/area2<=1.62 and .42*long2<=gap<=1.62*long2):
                recovered.append((j,peer));distance[j]=True
                break
    if recovered:
        # When the two outlined strokes touch the rest of a character, their
        # joining dark bands can enclose a small tapered gap. Never turn that
        # gap into a third white stroke.
        for j in accepted-samples.keys():
            c=contours[j]
            area=cv.contourArea(c)
            if tree[j,2]!=-1 or len(cv.approxPolyDP(c,.045*cv.arcLength(c,True),True))!=3:
                continue
            (x,y),_,_=cv.minAreaRect(c)
            for _,peer in recovered:
                center,thin,long,a=samples[peer]
                if area<=.35*a and np.linalg.norm(center-[x,y])<.66*long:
                    distance[j]=False
                    break
    return distance


def _paired_mark_cavities(contours, tree, choices, distance, shape, shift):
    """Recover the outlined stem and dot in thick, joined punctuation.

    White-matted JPEGs can join the stem and the dot into one dark contour.
    Relative cavity-to-*outer* area then fails for the dot, and using the
    short mark's detector size underestimates the border thickness. Require
    two simple, aligned, uniformly inset cavities with matching stroke
    widths, not merely two white spaces inside a dark glyph.
    """
    if len(choices)!=2 or any(tree[j,2]!=-1 for j in choices):
        return ()
    parts=[]
    for j in choices:
        rect=cv.minAreaRect(contours[j])
        width,length=sorted(rect[1])
        if width<6 or length<12 or cv.contourArea(contours[j])<.64*width*length:
            return ()
        edge=cv.drawContours(np.zeros(shape,np.uint8),contours,j,1,1,offset=shift)!=0
        near,far=np.percentile(distance[edge],(10,90))
        if near<2 or far>1.46*near or near>min(15.,.67*width):
            return ()
        parts.append((length,width,near,np.asarray(rect[0]),cv.boxPoints(rect)))
    (short,small,near0,c0,_),(long,large,near1,c1,quad)=sorted(parts,key=lambda p:p[0])
    if not (2.05<=long/short<=4.6 and .64<=small/large<=1.45 and
            .68<=near0/near1<=1.46 and short/small<=2.8 and long/large>=3.15):
        return ()
    edges=np.roll(quad,-1,axis=0)-quad
    axis=max(edges,key=np.linalg.norm)/long
    delta=c1-c0
    axial=abs(np.dot(axis,delta))
    cross=np.linalg.norm(delta-axis*np.dot(axis,delta))
    if not (.45*(short+long)<=axial<=.90*(short+long) and cross<=.53*large+3):
        return ()
    return tuple(choices)


def nested_glyph_counter_cluster(contours, tree, hole):
    """Distinguish aligned, solid internal counters from text on paper.

    Outlined CJK radicals can contain many small black divider bars. Their
    number alone cannot establish a balloon. Require several parallel,
    rectangular counters, sparse aggregate area, a shaped (non-paper)
    cavity, and another substantial thin-rim chamber on the SAME keyline.
    This is geometric evidence, not a whitelist of characters.
    """
    contour=contours[hole]
    area=cv.contourArea(contour)
    parent=tree[hole,3]
    if parent<0 or area<200:return False
    x,y,w,h=cv.boundingRect(contour)
    if min(w,h)<12 or area/max(1.,cv.contourArea(cv.convexHull(contour)))>.93:return False
    outer=contours[parent]
    outer_area=cv.contourArea(outer)
    if not .24<=area/max(1.,outer_area)<=.88:return False
    islands=[]
    child=tree[hole,2]
    while child>=0:
        a=cv.contourArea(contours[child])
        if a>=max(5,.0015*area):islands.append((child,a))
        child=tree[child,0]
    if not 4<=len(islands)<=24:return False
    sizes=np.asarray([a for _,a in islands])
    if sizes.max()>.055*area or sizes.sum()>.22*area:return False
    bars=[]
    for child,a in islands:
        box=cv.boxPoints(cv.minAreaRect(contours[child]))
        vectors=np.roll(box,-1,axis=0)-box
        lengths=np.linalg.norm(vectors,axis=1)
        short,long=float(lengths.min()),float(lengths.max())
        if short<1.5 or not 1.7<=long/short<=10 or a<.65*short*long:continue
        # Rectangular solid bars are the common counter form; a small
        # nested cut is also fine, but full outlined letters are not bars.
        sub=tree[child,2]
        if sub>=0 and cv.contourArea(contours[sub])>.24*a:continue
        axis=vectors[int(np.argmax(lengths))]
        angle=float(np.arctan2(axis[1],axis[0]))%np.pi
        bars.append((angle,short,long,np.mean(box,axis=0)))
    if len(bars)<max(4,.70*len(islands)):return False
    aligned=[]
    for angle,*_ in bars:
        compatible=[b for b in bars if abs((b[0]-angle+np.pi/2)%np.pi-np.pi/2)<=np.deg2rad(14)]
        if len(compatible)>len(aligned):aligned=compatible
    if len(aligned)<max(4,.70*len(islands)):return False
    paired=set()
    for i,(_,thin,long,center) in enumerate(aligned):
        for j,(_,thin2,long2,center2) in enumerate(aligned[i+1:],i+1):
            if (.63<=thin/thin2<=1.58 and .64<=long/long2<=1.56
                and .15*max(long,long2)<=np.linalg.norm(center-center2)<=1.9*max(long,long2)):
                paired.update((i,j))
    if len(paired)<4:return False
    # A single speech bubble with repeated printed marks is not an outlined
    # radical. Validate the sibling chamber and thin, real outer keyline.
    ox,oy,ow,oh=cv.boundingRect(outer)
    if ow*oh>2_500_000:return False
    shape=(oh,ow);shift=(-ox,-oy)
    shell=cv.drawContours(np.zeros(shape,np.uint8),contours,parent,1,cv.FILLED,offset=shift)
    dist=cv.distanceTransform(np.pad(shell,1),cv.DIST_L2,5)[1:-1,1:-1]
    limit=max(3.5,.095*min(w,h))
    rim=cv.drawContours(np.zeros(shape,np.uint8),contours,hole,1,1,offset=shift)>0
    near=float(np.quantile(dist[rim],.15))
    if near>limit:return False
    sibling=tree[parent,2]
    while sibling>=0:
        if sibling!=hole and cv.contourArea(contours[sibling])>=.10*outer_area:
            edge=cv.drawContours(np.zeros(shape,np.uint8),contours,sibling,1,1,offset=shift)>0
            if float(np.quantile(dist[edge],.15))<=max(3.,1.8*near):
                return True
        sibling=tree[sibling,0]
    return False


def lettering_container_hole(contours, tree, hole):
    """Recognize a balloon/panel cavity with several disconnected ink islands."""
    _,_,width,height=cv.boundingRect(contours[hole])
    if min(width,height)<60 or cv.contourArea(contours[hole])<6000:
        return False
    if nested_glyph_counter_cluster(contours,tree,hole):
        return False
    child=tree[hole,2]
    islands=[]
    while child!=-1:
        area=cv.contourArea(contours[child])
        if area>=13:
            islands.append((child,area))
            if len(islands)>=7:return True
        child=tree[child,0]
    if len(islands)<3:
        return False
    space=cv.contourArea(contours[hole])
    # Several small hollow islands in a compact cavity can be the nested
    # strokes of a single outlined ideograph, not text inside a balloon.
    # The solid, similarly sized dividers of 嘩 are a typical example.
    micro_counters=(space<18000 and
                    all(tree[j,2]!=-1 and area<=.045*space for j,area in islands) and
                    max(area for _,area in islands)<=3.2*min(area for _,area in islands))
    return not micro_counters


def bounded_white_fill(donor, window, scope, *, glyphs=None, pad=32, legacy=False, lettering_only=False):
    """Use untouched return pixels as read-only contour evidence.

    Resized redraws can cross the original detector margin. Evaluate whether a
    closed return contour really encloses white ink in a padded view. Only its
    authorized in-window pixels are returned; padding never authorizes writes.
    """
    sy,sx=window; y,x,v,u=sy.start,sx.start,sy.stop,sx.stop
    h,w=donor.shape[:2]
    a,b,c,d=max(0,x-pad),max(0,y-pad),min(w,u+pad),min(h,v+pad)
    box=np.s_[y-b:v-b,x-a:u-a]
    permit=np.zeros((d-b,c-a),bool)
    permit[box]=scope
    accepted=np.zeros_like(permit)
    accepted[box]=(perceptible_ink(donor[window]) if glyphs is None else glyphs)&scope
    # Keep a small synthetic paper margin even when the authorized crop touches
    # the physical page edge. Without it, a usable outlined glyph clipped by
    # the page boundary is rejected as an open contour. Padded pixels remain
    # unauthorized; they supply contour context only.
    edge_pad=4 if (x<=4 or y<=4 or u>=w-4 or v>=h-4) else 0
    context=(cv.copyMakeBorder(donor[b:d,a:c],edge_pad,edge_pad,edge_pad,edge_pad,
                               cv.BORDER_CONSTANT,value=(255,255,255))
             if edge_pad else donor[b:d,a:c])
    padded_permit=np.pad(permit,edge_pad) if edge_pad else permit
    padded_evidence=np.pad(accepted,edge_pad) if edge_pad else accepted
    recovered=outlined_white_fill(context,padded_permit,evidence=padded_evidence,legacy=legacy,
                                 lettering_only=lettering_only)
    recovered=recovered[edge_pad:edge_pad+d-b,edge_pad:edge_pad+c-a]
    return recovered[box]


def outlined_white_fill(donor, scope, *, gray_base=None, evidence=None, legacy=False, lettering_only=False):
    """Bounded, bright innermost stroke interiors; skip nested counters and paper."""
    gray=cv.cvtColor(donor,cv.COLOR_RGB2GRAY)
    safe_scope=cv.erode(scope.astype(np.uint8),np.ones((3,3),np.uint8))!=0
    edges=np.uint8((gray<175)&scope) if evidence is None else np.uint8(gray<175)
    contours,tree=cv.findContours(edges,cv.RETR_TREE,cv.CHAIN_APPROX_SIMPLE)
    fill=np.zeros_like(edges)
    if tree is None:
        return fill!=0
    tree=tree[0]
    max_area=(.34 if gray_base is not None else .56)*int(scope.sum())
    for i,outer in enumerate(contours):
        if tree[i,2]==-1:
            continue
        parent=tree[i,3]
        if parent!=-1:
            if not lettering_only:
                continue
            depth=0
            while parent!=-1:
                depth+=1
                parent=tree[parent,3]
            if depth%2:
                continue
        x,y,w,h=cv.boundingRect(outer)
        area=cv.contourArea(outer)
        if area<20 or area>max_area or x==0 or y==0 or x+w==scope.shape[1] or y+h==scope.shape[0]:
            continue
        patch=np.zeros((h,w),np.uint8)
        shift=(-x,-y)
        cv.drawContours(patch,contours,i,1,1,offset=shift)
        roi=np.s_[y:y+h,x:x+w]
        if evidence is not None:
            rim=(patch!=0)
            if np.count_nonzero(rim & evidence[roi]) < max(8,.36*rim.sum()):
                continue
        candidate=np.zeros_like(patch)
        if gray_base is None:
            # A counter in a solid dark glyph sits deep in the dark body.
            # White ink in thin outline lettering follows its exterior closely,
            # even when several white strokes share the same outer contour.
            solid=cv.drawContours(np.zeros_like(patch),contours,i,1,-1,offset=shift)
            distance=cv.distanceTransform(np.pad(solid,1),cv.DIST_L2,5)[1:-1,1:-1]
            thin_limit=max(3.2,min(12.,2.+.054*min(w,h)))
        choices={}
        j=tree[i,2]
        while j!=-1:
            eligible=cv.contourArea(contours[j])>=7
            if eligible and gray_base is None:
                boundary=cv.drawContours(np.zeros_like(patch),contours,j,1,1,offset=shift)!=0
                if boundary.any():
                    near,far=np.percentile(distance[boundary],(10,90))
                    # Small outlined punctuation can have the same ink width
                    # as a neighboring large glyph. A single large, uniformly
                    # inset white cavity is evidence the mark is outlined.
                    single=tree[j,0]==-1 and tree[j,1]==-1 and tree[j,2]==-1
                    uniform=(evidence is not None and single and .24<=cv.contourArea(contours[j])/area<=.80
                             and near<=11 and far<=1.55*near)
                    eligible=near<=thin_limit or uniform
                else:
                    eligible=False
            choices[j]=eligible
            j=tree[j,0]
        if evidence is not None and gray_base is None and not legacy:
            for j in _paired_mark_cavities(contours,tree,choices,distance,patch.shape,shift):
                choices[j]=True
        choices=_interior_labels(contours,tree,tree[i,2],choices,
                                  joined=evidence is not None and gray_base is None and not legacy)
        if lettering_only:
            # An outlined word can form a single connected silhouette. A
            # larger attached radical may exceed the thin-rim heuristic on
            # its own; comparable proven sibling strokes support it.
            supported=[cv.contourArea(contours[j]) for j,yes in choices.items()
                       if yes and cv.contourArea(contours[j])>=100
                       and not lettering_container_hole(contours,tree,j)]
            if supported and area<=24_000:
                typical=float(np.median(supported))
                for j,yes in choices.items():
                    if (not yes and tree[j,2]!=-1 and
                            .55*typical<=cv.contourArea(contours[j])<=3.5*typical
                            and not lettering_container_hole(contours,tree,j)):
                        choices[j]=True
        for j,eligible in choices.items():
            if eligible and not (lettering_only and lettering_container_hole(contours,tree,j)):
                cv.drawContours(candidate,contours,j,1,-1,offset=shift)
                k=tree[j,2]
                while k!=-1:
                    # Counter and its inner outline are not white fill.
                    cv.drawContours(candidate,contours,k,0,-1,offset=shift)
                    k=tree[k,0]
        inner=(candidate!=0)&(edges[roi]==0)
        if gray_base is None:
            inner &= donor[roi].min(axis=2)>=188
        # A short outlined mark can touch a much larger balloon perimeter.
        # Its own verified cavity, not the balloon area, sets its size floor.
        minimum=8 if lettering_only else max(8,(.34 if gray_base is not None else .08)*area)
        if inner.sum()<minimum:
            continue
        allowed=inner & scope[roi]
        if evidence is not None:
            if allowed.sum()<max(7,.30*inner.sum()):
                continue
        else:
            if gray_base is not None and (not allowed.any() or np.mean(gray_base[roi][allowed]<105)<.8):
                continue
            if np.any(patch.astype(bool)&~(scope[roi] if gray_base is not None else safe_scope[roi])):
                continue
        fill[roi]|=allowed
    if lettering_only and evidence is not None:
        # A slanted punctuation stroke can touch a balloon outline, whose
        # large parent contour is not reliable evidence. Its closed white
        # capsule has its own tight, overwhelmingly selected rim instead.
        kernel=np.ones((3,3),np.uint8)
        for i,contour in enumerate(contours):
            if tree[i,3]<0:
                continue
            area=cv.contourArea(contour)
            if not 35<=area<=4800 or lettering_container_hole(contours,tree,i):
                continue
            parent=tree[i,3]
            depth=0
            while parent!=-1:
                depth+=1
                parent=tree[parent,3]
            if depth%2==0:
                continue  # Dark islands inside white cavities are not fill.
            _,(u,v),_=cv.minAreaRect(contour)
            short,long=sorted((u,v))
            if short<2.5 or long<2.4*short or area<.46*short*long:
                continue
            x,y,w,h=cv.boundingRect(contour)
            a,b,c,d=max(0,x-2),max(0,y-2),min(scope.shape[1],x+w+2),min(scope.shape[0],y+h+2)
            roi=np.s_[b:d,a:c]
            closed=cv.drawContours(np.zeros((d-b,c-a),np.uint8),contours,i,1,-1,offset=(-a,-b))>0
            rim=(cv.dilate(np.uint8(closed),kernel)>0)&~closed
            if not rim.any() or np.count_nonzero(rim&evidence[roi])<.65*rim.sum():
                continue
            bright=closed & (donor[roi].min(axis=2)>=188)
            if bright.sum()>=.64*area and np.count_nonzero(bright & scope[roi])>=.85*bright.sum():
                fill[roi]|=bright & scope[roi]
    if gray_base is None and not legacy and evidence is not None and fill.any():
        # Seal 1-2px anti-aliasing/font gaps in dark glyph outlines without
        # altering the strict first pass or filling exterior paper.
        cross=cv.getStructuringElement(cv.MORPH_CROSS,(3,3))
        sealed=cv.dilate(edges,cross)
        free=np.pad(np.uint8(sealed==0),1,constant_values=1)
        cv.floodFill(free,None,(0,0),2,flags=4)
        enclosed=(free[1:-1,1:-1]==1)
        if enclosed.any():
            filled_ext=np.pad(np.uint8(fill==0),1,constant_values=1)
            cv.floodFill(filled_ext,None,(0,0),2,flags=4)
            inside_fill=(filled_ext[1:-1,1:-1]==1)
            restored=(cv.dilate(np.uint8(enclosed),cross)>0)&(edges==0)&(donor.min(axis=2)>=188)&(fill==0)&~inside_fill
            n,labels,stats,_=cv.connectedComponentsWithStats(np.uint8(restored),connectivity=4)
            ring_k=np.ones((3,3),np.uint8)
            for idx in range(1,n):
                x,y,w,h,area=stats[idx]
                if area<6 or area>max_area:
                    continue
                a,b,c,d=max(0,x-2),max(0,y-2),min(scope.shape[1],x+w+2),min(scope.shape[0],y+h+2)
                roi=np.s_[b:d,a:c]
                part=labels[roi]==idx
                rim=(cv.dilate(np.uint8(part),ring_k)>0)&~part
                if not rim.any() or np.count_nonzero(rim & evidence[roi]) < max(8,.50*rim.sum()):
                    continue
                allowed=part & scope[roi]
                if allowed.sum()<max(6,.30*part.sum()):
                    continue
                fill[roi]|=allowed
    return fill!=0



def validated_ink_face(value):
    if not isinstance(value,str) or value not in ('original','white','white_rim'):
        raise ValueError('无效的译字颜色。')
    return value


def white_glyph_face(donor, scope):
    """Recolor proven pigment, not white paper; keep antialiased stroke edges."""
    gray=donor.min(axis=2)
    candidate=(gray<238)&scope
    count,labels,stats,_=cv.connectedComponentsWithStats(np.uint8(candidate),connectivity=8)
    out=np.zeros(gray.shape,np.float32)
    for k,(x,y,w,h,n) in enumerate(stats[1:],1):
        if n<3:continue
        win=np.s_[y:y+h,x:x+w]
        member=labels[win]==k
        intensity=gray[win][member]
        core=intensity[intensity<220]
        if core.size<3:continue
        black=float(np.percentile(core,15))
        strength=np.clip((238.-intensity.astype(np.float32))/max(18.,238.-black),0,1)
        solid=cv.distanceTransform(np.pad(np.uint8(member),1),cv.DIST_L2,5)[1:-1,1:-1]>=2.8
        strength[solid[member]&(intensity.astype(float)<=black+24.)]=1.
        out[win][member]=strength
    return out


def original_ink_keyline(donor, face):
    """Thin tinted inset preserves stroke boundaries between two white planes."""
    support=face>0
    distance=cv.distanceTransform(np.pad(np.uint8(support),1),cv.DIST_L2,5)[1:-1,1:-1]
    core=support & (distance>=2.) & (donor.min(axis=2)<175)
    if not core.any():core=support
    tint=np.median(donor[core],axis=0).astype(np.float32) if core.any() else np.full(3,40,np.float32)
    # A legible keyline, sampled from the original returned pigment.
    tint*=min(1.,155./max(1.,float(tint.max())))
    weight=np.where(support,np.clip((2.7-distance)/1.65,0,1),0).astype(np.float32)
    return weight,tint


def explicit_letter_counters(glyph, permitted):
    """Opaque fill for the enclosed pockets of this glyph, from its own alpha.

    Do not use page luminance or the blended image. The flood isolates each
    cavity from the exterior, including narrow counters larger than the
    search limits used for *automatic* color inference.
    """
    ink=np.asarray(glyph,dtype=bool)
    free=np.pad(np.uint8(~ink),1,constant_values=1)
    cv.floodFill(free,None,(0,0),2,flags=4)
    enclosed=free[1:-1,1:-1]==1
    count,labels,stats,_=cv.connectedComponentsWithStats(np.uint8(enclosed),connectivity=4)
    result=np.zeros_like(ink)
    for key,(x,y,w,h,area) in enumerate(stats[1:],1):
        if area<1:
            continue
        win=np.s_[y:y+h,x:x+w]
        pocket=labels[win]==key
        # A pocket cut by another owned layer or a protected balloon border
        # isn't safe to fill; don't bridge the gap or paint over neighbors.
        if np.any(pocket & ~permitted[win]):
            continue
        result[win]|=pocket
    return result


def solid_white_counters(donor, scope, glyphs):
    """Fill complete, compact enclosed counters only; never a frame or page."""
    darkness=donor.min(axis=2)
    ink=(darkness<219)&glyphs&scope
    out=np.zeros_like(scope)
    _,ids,stats,_=cv.connectedComponentsWithStats(np.uint8(ink),connectivity=8)
    for k,(x,y,w,h,n) in enumerate(stats[1:],1):
        if min(w,h)<4 or max(w,h)>144 or n<14 or n>max(650,.48*scope.sum()):
            continue
        a,b,c,d=max(0,x-1),max(0,y-1),min(scope.shape[1],x+w+1),min(scope.shape[0],y+h+1)
        if a==x or b==y or c==x+w or d==y+h:
            continue
        patch=np.s_[b:d,a:c]
        comp=ids[patch]==k
        free=np.uint8(~comp)
        cv.floodFill(free,None,(0,0),2,flags=4)
        _,labels,props,_=cv.connectedComponentsWithStats(np.uint8(free==1),connectivity=4)
        for j,(hx,hy,hw,hh,size) in enumerate(props[1:],1):
            if size<3 or size>min(4600,.68*w*h) or max(hw,hh)>88:
                continue
            cavity=labels==j
            if np.any(cavity & ~scope[patch]):
                continue
            bright=cavity&(darkness[patch]>=188)
            if bright.sum()>=.68*size:
                out[patch]|=bright
    return out


def estimate_source_white_outline(source, scope):
    """Infer a genuinely white old SFX rim over dark art, not white paper."""
    if min(scope.shape)<24 or scope.sum()<400:
        return 0
    hue,sat,value=cv.cvtColor(source,cv.COLOR_RGB2HSV).transpose(2,0,1)
    selected=scope & (sat>=70) & (value>=65)
    if selected.sum()<max(60,.012*scope.sum()):
        return 0
    bins=np.bincount(hue[selected],minlength=180)
    sample=int(bins.argmax())
    difference=np.abs(hue.astype(np.int16)-sample)
    glyph=selected & (np.minimum(difference,180-difference)<=6)
    if glyph.sum()<.62*selected.sum() or glyph.sum()>.34*scope.sum():
        return 0
    _,ids,stats,_=cv.connectedComponentsWithStats(np.uint8(glyph),connectivity=8)
    components=np.flatnonzero((stats[:,4]>=36)&(stats[:,4]<=.30*glyph.sum())&
                              (stats[:,2]>=4)&(stats[:,3]>=4))
    components=components[components>0]
    if components.size<3:
        return 0
    glyph &= np.isin(ids,components)
    low=source.min(axis=2)
    white=(low>=202)&(np.ptp(source,axis=2)<=33)
    dark=low<=132
    distance=cv.distanceTransform(np.pad(np.uint8(~glyph),1,constant_values=1),cv.DIST_L2,5)[1:-1,1:-1]
    rim=scope&(distance>1)&(distance<=3)
    far=scope&(distance>5)&(distance<=10)
    if rim.sum()<60 or far.sum()<60 or white[rim].mean()<.82 or white[far].mean()>.20 or dark[far].mean()<.65:
        return 0
    width=3
    for r in range(3,8):
        band=scope&(distance>r)&(distance<=r+1)
        if band.sum()<24 or white[band].mean()<.54:
            break
        width=r+1
    return width


def effective_white_outline_px(edit, kind, source, scope, *, legacy=False, ink=None, base=None):
    """Explicit width wins; otherwise a uniform rim on dark/busy plates.

    ``ink``/``base`` are the accepted glyph mask and the plate crop in
    the same coordinates when the caller has them (direct/layered
    paths); without them only the legacy coloured-SFX estimate runs.
    Light uniform paper and bubble lettering get no automatic rim.
    """
    if edit.get('white_outline_px') is not None:
        return validated_white_outline_px(edit['white_outline_px'])
    if legacy is True or kind not in ('tight_sfx','tight_text'):
        return 0
    width=0
    if ink is not None and base is not None and np.asarray(ink).shape==np.asarray(base).shape[:2]:
        from .roundtrip_sfx_backing import auto_outline_width
        width=auto_outline_width(np.asarray(ink,bool),base,kind)
    if kind=='tight_sfx':
        width=max(width,estimate_source_white_outline(source,scope))
    return width
