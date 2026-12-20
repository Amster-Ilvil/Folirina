"""Conservative registration for a full canvas flattened by a translation app.

A matte is evidence for registration only. It never defines letter alpha or a
paste mask. If the independent agreement tests fail, defer to feature matching.
"""
from __future__ import annotations

import cv2 as cv
import numpy as np

from .roundtrip_focus import focus_alpha
from .roundtrip_geometry import export_alpha

LAYERED_RETURN = 'verified_white_text_layer'
SAME_NAME_RETURN = 'same_name_preview'


def white_return_for_paste(metrics):
    """A verified white layer or a user-imported same-name canvas; keep provenance."""
    return (metrics or {}).get('origin') in (LAYERED_RETURN, SAME_NAME_RETURN)


def classify_feature_white_return(aligned, regions, metrics):
    """Classify a *previously verified geometric match*, not a page match.

    The feature matcher is an independent registration proof. On a confirmed
    white canvas there is no need to also prove retained balloon outlines:
    Gemini may have redrawn most of them and discarded the original SFX art.
    """
    report=dict(metrics or {})
    if report.get('origin') or not regions:
        return report
    try:
        p95=float(report['p95_px']);loo=float(report['leave_one_out_p95_px'])
        if (int(report['inliers'])<12 or int(report['quadrants'])<3
                or not 0<=p95<=3.0 or not 0<=loo<=4.0):
            return report
        transform=np.asarray(report['transform'],dtype=float)
        if transform.shape!=(2,3) or not np.isfinite(transform).all():
            return report
    except (ValueError,TypeError,KeyError,OverflowError):
        return report
    support=_support(aligned,regions)
    if support is None:return report
    # Small translated details can lie outside the old detector canvas.
    # They do not turn an otherwise white page into a photographic return.
    outside=cv.dilate(support,np.ones((41,41),np.uint8))[::3,::3]==0
    if not np.any(support) or outside.mean()<.35:return report
    sampled=aligned[::3,::3].min(2)
    dark_fraction=float((sampled[outside]<230).mean())
    if dark_fraction>.010 or (sampled[outside]<246).mean()>.025:return report
    # Reject an empty canvas, a stray mark and digit/registration residue.
    foreground=aligned.min(2)<210
    occupied=0
    for r in regions:
        if r.get('focus_review'):continue
        x,y,u,v=r['bbox_xyxy']
        if np.count_nonzero(foreground[y:v,x:u])>=max(20,.01*(u-x)*(v-y)):
            occupied+=1
    if occupied<min(3,len(regions)) or not np.any(foreground&(support>0)):return report
    return dict(report,origin=LAYERED_RETURN,matte=255,proof='feature_registration_white_canvas',
                outside_dark_fraction=dark_fraction,occupied_feature_canvas_regions=occupied)


def _support(src, regions):
    h,w=src.shape[:2]
    support=np.zeros((h,w),np.uint8)
    for r in regions:
        if r.get('focus_review'):continue
        a,b,c,d=r['gemini_context_bbox_xyxy']
        if not (0<=a<c<=w and 0<=b<d<=h):return None
        shape=r.get('shape') or r['bbox_xyxy']
        context=(a,b,c,d)
        alpha=(focus_alpha(r,shape,context,w,h) if r.get('export_kind')
               else export_alpha(shape,context,w,h))
        support[b:d,a:c]|=alpha
    return support


def _silhouette(visible, kernel):
    # Text is expected to change, so compare only outer boundaries of islands.
    # Small JPEG gaps are closed; genuine black art is handled identically on
    # the source and return, rather than assuming a solid rectangular cutout.
    seen=cv.morphologyEx(np.uint8(visible),cv.MORPH_CLOSE,kernel)
    contours,_=cv.findContours(seen,cv.RETR_EXTERNAL,cv.CHAIN_APPROX_SIMPLE)
    seen.fill(0)
    cv.drawContours(seen,contours,-1,1,-1)
    return seen


def _geometry(expected, actual, regions):
    h,w=expected.shape
    intersection=cv.countNonZero(expected & actual)
    union=cv.countNonZero(expected | actual)
    if not union or intersection/union<.96:return None
    # Never let a good large balloon conceal a missing smaller exported region.
    for r in regions:
        if r.get('focus_review'):continue
        l,t,a,b=r['gemini_context_bbox_xyxy']
        ref=expected[t:b,l:a]
        n=cv.countNonZero(ref)
        if n<30 or cv.countNonZero(ref & actual[t:b,l:a])<.92*n:return None
    kernel=np.ones((3,3),np.uint8)
    a=expected-cv.erode(expected,kernel)
    b=actual-cv.erode(actual,kernel)
    total=cv.countNonZero(a)
    if total<150 or not cv.countNonZero(b):return None
    # Compute symmetric robust contour distance. Test quadrants separately:
    # a translated glyph extending beyond a cutout may affect one sector,
    # but a tilted or offset canvas must not be accepted as an identity.
    da=cv.distanceTransform(1-a,cv.DIST_L2,5)
    db=cv.distanceTransform(1-b,cv.DIST_L2,5)
    p95=max(float(np.percentile(db[a!=0],95)),float(np.percentile(da[b!=0],95)))
    if p95>2.5:return None
    checked=0
    for x,x2 in ((0,w//2),(w//2,w)):
        for y,y2 in ((0,h//2),(h//2,h)):
            q=np.s_[y:y2,x:x2]
            if cv.countNonZero(a[q])<max(30,.035*total):continue
            if not cv.countNonZero(b[q]):return None
            if max(np.percentile(db[q][a[q]!=0],88),np.percentile(da[q][b[q]!=0],88))>2.5:return None
            checked+=1
    if checked<3:return None
    return dict(stencil_iou=intersection/union,quadrants=checked,p95_px=p95)


def _context_agreement(src, returned, support, regions):
    # Labels and interior translation are not stable features. Only compare
    # untouched image context sampled safely inside the exported silhouette.
    anchors=cv.erode(support,np.ones((7,7),np.uint8))
    for r in regions:
        if r.get('focus_review'):continue
        x,y,u,v=r['bbox_xyxy']
        anchors[max(0,y-3):v+3,max(0,x-3):u+3]=0
    m=anchors!=0
    if m.sum()<256:return None
    def samples(image):
        gray=cv.cvtColor(image,cv.COLOR_RGB2GRAY)
        return np.float32(cv.GaussianBlur(gray,(5,5),1.2)[m])
    a,b=samples(src),samples(returned)
    if np.percentile(np.abs(a-b),90)>32:return None
    # White-only contexts need more than silhouettes with no independent
    # structure to prove they came from the same page.
    if min(a.std(),b.std())<9:return None
    corr=float(np.corrcoef(a,b)[0,1])
    if not np.isfinite(corr) or corr<.86:return None
    return dict(context_correlation=corr,context_pixels=int(m.sum()))


def align_verified_matte(src, ret, regions):
    """Verify unchanged island positions after resizing and JPEG matte flattening."""
    h,w=src.shape[:2];rh,rw=ret.shape[:2]
    if min(h,w)<80 or not .985<=(rw/rh)/(w/h)<=1.015:return None
    support=_support(src,regions)
    if support is None or not .008<=cv.countNonZero(support)/(w*h)<=.83:return None
    work=cv.resize(ret,(w,h),interpolation=cv.INTER_AREA if rw>w else cv.INTER_LINEAR)
    k=max(1,min(5,round(min(w,h)*.003)))
    kernel=cv.getStructuringElement(cv.MORPH_ELLIPSE,(2*k+1,2*k+1))
    outside=cv.dilate(support,kernel)==0
    if cv.countNonZero(np.uint8(outside))<.12*w*h:return None
    # Validate both the uniform background and its polarity. We do not use
    # black/white keying as a composition rule; real artwork can be pure black.
    stride=max(1,min(w,h)//400)
    sample=work[::stride,::stride][outside[::stride,::stride]]
    if not sample.size:return None
    bg=np.median(sample,axis=0)
    if np.max(bg)<=12:
        matte=0
        distance=lambda image: image.max(axis=2)
    elif np.min(bg)>=243:
        matte=255
        distance=lambda image: 255-image.min(axis=2)
    else:return None
    delta=distance(work)
    if np.mean(delta[outside]>24)>.018:return None
    # Some white JPEG mattes sit only ~20 levels above aged paper.
    # Choose a conservative threshold from the source, never from candidate ink.
    contrast=distance(src)
    paper=contrast[::stride,::stride][support[::stride,::stride]!=0]
    if not paper.size:return None
    cutoff=max(10,min(32,int(np.median(paper)*.5)))
    expected=_silhouette((support!=0)&(contrast>cutoff),kernel)
    actual=_silhouette(delta>cutoff,kernel)
    geometry=_geometry(expected,actual,regions)
    if geometry is None:return None
    context=_context_agreement(src,work,support,regions)
    if context is None:return None
    # Keep spill visible to the reviewer. It must never expand authorization.
    extras=np.uint8((delta>45)&outside)
    _,_,stats,_=cv.connectedComponentsWithStats(cv.dilate(extras,kernel),connectivity=8)
    spill=[]
    for x,y,ww,hh,area in stats[1:]:
        if area>=max(40,5*k*k) and cv.countNonZero(extras[y:y+hh,x:x+ww])>=max(18,2*k*k):
            spill.append([int(x),int(y),int(x+ww),int(y+hh)])
    metrics=dict(origin='verified_flattened_stencil',matte=matte,
                 extra_pixels=cv.countNonZero(extras),spill_boxes=spill,
                 transform=[[1.,0.,0.],[0.,1.,0.]],**geometry,**context)
    return cv.resize(ret,(w,h),interpolation=cv.INTER_LANCZOS4),metrics


def white_layer_bubble(original_gray, return_gray, outline, center, *, close=7, strict=False):
    """Find a returned balloon whose line is still on the original page."""
    seen = _silhouette(return_gray < 208, cv.getStructuringElement(cv.MORPH_ELLIPSE, (close, close)))
    _, labels = cv.connectedComponents(seen)
    component = labels[center]
    if component == 0:
        return None
    interior = labels == component
    overlap = np.count_nonzero(interior & outline) / np.count_nonzero(interior | outline)
    if overlap < (.92 if strict else .86):
        return None
    kernel = np.ones((17, 17), np.uint8)
    shape = outline.astype(np.uint8)
    band = cv.dilate(shape, kernel) != cv.erode(shape, kernel)
    original_line = (original_gray < 135) & band
    return_line = (return_gray < 135) & band & interior
    if min(original_line.sum(), return_line.sum()) < 80:
        return None
    distance = cv.distanceTransform((~original_line).astype(np.uint8), cv.DIST_L2, 5)
    if np.percentile(distance[return_line], 90) > (3 if strict else 2):
        return None
    if strict:
        # Reconnection is shape evidence only: most raw, unfilled edges must
        # still agree in both directions. Never accept a single translated
        # text blob, or same-size canvas alone, as proof.
        if np.count_nonzero(return_line) < max(160, .30 * np.count_nonzero(original_line)):
            return None
        actual = (return_gray < 157) & band
        src_edge = (original_gray < 157) & band
        if not actual.any() or np.percentile(
                cv.distanceTransform((~actual).astype(np.uint8), cv.DIST_L2, 5)[src_edge], 90) > 6:
            return None
    return interior, float(overlap)



def _redrawn_balloon_witness(return_gray, r):
    """Corroborate strong same-page evidence; never make a paste/erase mask.

    A redrawn outline may extend past the original crop and appear open when
    clipped. Inspect a slightly wider window and compare the closed outer body.
    """
    h,w=return_gray.shape
    x,y,u,v=r['gemini_context_bbox_xyxy']
    a,b,c,d=r['bbox_xyxy']
    margin=min(36,max(16,round(.24*min(u-x,v-y))))
    x,y,u,v=max(0,x-margin),max(0,y-margin),min(w,u+margin),min(h,v+margin)
    gx,gy=(a+c)//2-x,(b+d)//2-y
    if not (0<=gx<u-x and 0<=gy<v-y):return None
    g=return_gray[y:v,x:u]
    outline=np.zeros(g.shape,np.uint8)
    cv.fillPoly(outline,[np.asarray(r['export_outline'],np.int32)-[x,y]],1)
    n=int(outline.sum())
    if n<2000:return None
    seen=_silhouette(g<208,cv.getStructuringElement(cv.MORPH_ELLIPSE,(7,7)))
    _,labels=cv.connectedComponents(seen)
    label=labels[gy,gx]
    if not label:return None
    body=labels==label
    if body[0,:].any() or body[-1,:].any() or body[:,0].any() or body[:,-1].any():return None
    enlarge=float(body.sum()/n)
    iou=float(np.count_nonzero(body & outline)/np.count_nonzero(body | outline))
    if not .80<=enlarge<=1.24 or iou<.83:return None
    by,bx=np.nonzero(body)
    oy,ox=np.nonzero(outline)
    center=float(np.hypot(bx.mean()-ox.mean(),by.mean()-oy.mean()))
    if center>min(6.,max(3.,.04*min(np.ptp(ox)+1,np.ptp(oy)+1))):return None
    return {'iou':iou,'center_shift_px':center,'area_ratio':enlarge}


def _closed_shape_evidence(gray, region, *, original_gray=None):
    """Measure a preserved outer balloon independently of the old/new lettering."""
    h,w=gray.shape
    a,b,c,d=region['gemini_context_bbox_xyxy']
    x,y,u,v=max(0,a-36),max(0,b-36),min(w,c+36),min(h,d+36)
    stencil=np.zeros((v-y,u-x),np.uint8)
    cv.fillPoly(stencil,[np.asarray(region['export_outline'],np.int32)-[x,y]],1)
    n=int(stencil.sum())
    if n<1800:return None
    yy,xx=np.nonzero(stencil)
    ref=np.array([xx.mean(),yy.mean()])
    for k in (7,13):
        outer=_silhouette(gray[y:v,x:u]<208,cv.getStructuringElement(cv.MORPH_ELLIPSE,(k,k)))
        count,labels,stats,cent=cv.connectedComponentsWithStats(outer)
        overlap=np.bincount(labels[stencil>0],minlength=count)
        iou=overlap/np.maximum(1,stats[:,4]+n-overlap)
        iou[0]=0.
        j=int(iou.argmax())
        if iou[j]<.78:continue
        px,py,pw,ph,area=stats[j]
        if min(px,py,u-x-px-pw,v-y-py-ph)<=0 or not .77<=area/n<=1.30:continue
        offset=cent[j]-ref
        if np.linalg.norm(offset)>min(12.,max(5.,.075*min(np.ptp(xx)+1,np.ptp(yy)+1))):
            continue
        center=(ref+[x,y])/[w,h]
        evidence=dict(id=region['id'],iou=float(iou[j]),center=list(map(float,center)),
                      offset=list(map(float,offset)),area_ratio=float(area/n))
        if original_gray is not None:
            # A broken or slightly redrawn balloon may fail the eroded-model
            # band test. Verify the actual returned outline, not the closed
            # mask: morphology is for locating the outline, never for pasting.
            if iou[j]<.84 or np.linalg.norm(offset)>5.:
                continue
            body=np.uint8(labels==j)
            ring=cv.morphologyEx(body,cv.MORPH_GRADIENT,
                                cv.getStructuringElement(cv.MORPH_ELLIPSE,(9,9)))>0
            original=original_gray[y:v,x:u]
            raw=(gray[y:v,x:u]<157)&ring
            orig=(original<158)&ring
            if raw.sum()<160 or orig.sum()<160:
                continue
            # A dark patch also gives short distances to arbitrary donor ink.
            # Confirm a light inner rim so those distances represent a line.
            inner=(cv.erode(body,np.ones((11,11),np.uint8))>0)&(cv.erode(body,np.ones((23,23),np.uint8))==0)
            if inner.sum()<160 or np.mean(original[inner]>185)<.60:
                continue
            distance=cv.distanceTransform(np.uint8(original>=158),cv.DIST_L2,5)
            reverse=cv.distanceTransform(np.uint8(~raw),cv.DIST_L2,5)
            forward_p85=float(np.percentile(distance[raw],85))
            reverse_p90=float(np.percentile(reverse[orig],90))
            if forward_p85>2.5 or reverse_p90>5.0:
                continue
            iy,ix=np.nonzero(raw)
            arc=np.floor((np.arctan2(iy-cent[j,1],ix-cent[j,0])+np.pi)*(4/np.pi)).astype(int)%8
            agreeing=0
            for sector in range(8):
                use=arc==sector
                if use.sum()>=12 and np.mean(distance[iy[use],ix[use]]<=2.)>=.60:
                    agreeing+=1
            if agreeing<6:
                continue
            evidence.update(forward_p85_px=forward_p85,reverse_p90_px=reverse_p90,
                            verified_sectors=agreeing)
        return evidence
    return None


def _white_shape_constellation(gray, regions, line_anchors, outside_nonwhite):
    """Same-canvas evidence from multiple independently placed closed outlines.

    We do not use a translated glyph, aspect ratio alone, or a single redraw.
    A matching layout never enlarges a paste mask.
    """
    if outside_nonwhite>.005:return None
    registry={}
    active=[r for r in regions if not r.get('focus_review')]
    for r in active:
        o=r.get('export_outline')
        if r.get('export_kind')=='koharu_bubble' and o:
            registry.setdefault(tuple(map(tuple,o)),r)
    if len(registry)<2:return None
    witnesses=[]
    for r in registry.values():
        v=_closed_shape_evidence(gray,r)
        if v is None:continue
        center=np.array(v['center'])
        if any(np.linalg.norm(center-np.asarray(p['center']))<.035 for p in witnesses):continue
        witnesses.append(v)
    if len(witnesses)<2:return None
    xy=np.float32([v['center'] for v in witnesses])
    if np.linalg.norm(np.median([v['offset'] for v in witnesses],axis=0))>10.:return None
    if len(active)==2 and len(registry)==2 and len(line_anchors)==2:
        if len(witnesses)!=2 or np.linalg.norm(xy[0]-xy[1])<.10:return None
        if any(np.linalg.norm(v['offset'])>4. for v in witnesses):return None
        return 'two_preserved_balloon_lines',witnesses
    if len(witnesses)<max(3,.57*len(registry)):return None
    if np.any(np.ptp(xy,axis=0)<[.10,.11]) or cv.contourArea(cv.convexHull(xy))<.004:
        return None
    if not line_anchors:
        # With no matching ink lines, require either three very accurate
        # closed shapes or four matching silhouettes spread across the page.
        if sum(v['iou']>=.90 for v in witnesses)<3 and len(witnesses)<4:
            return None
    return 'distributed_closed_balloon_shapes',witnesses

def _two_lines_with_export_occupancy(original_gray, work, support, regions, outside_nonwhite):
    """Prove a sparse balloon page without demanding a third balloon.

    Verify actual lines from two separated balloons. Require additional strong
    ink located inside independently exported islands well away from those
    balloons. SFX occupancy corroborates the page layout but never supplies a
    matching landmark, and neither proof is permission to paste outside a box.
    """
    if outside_nonwhite>.005:
        return None
    h,w=support.shape
    # Count both strongly colored SFX and neutral lettering, but don't mistake
    # white JPEG shading or compression noise for a donor.
    ink=work.min(axis=2)<200
    if ink.sum()<300:
        return None
    allowed=cv.dilate(np.uint8(support>0),cv.getStructuringElement(cv.MORPH_ELLIPSE,(17,17)))>0
    if np.count_nonzero(ink&~allowed)>.075*ink.sum():
        return None
    gray=cv.cvtColor(work,cv.COLOR_RGB2GRAY)
    checked=set()
    witnesses=[]
    for r in regions:
        outline=r.get('export_outline')
        if r.get('focus_review') or r.get('export_kind')!='koharu_bubble' or not outline:
            continue
        key=tuple(map(tuple,outline))
        if key in checked:
            continue
        checked.add(key)
        info=_closed_shape_evidence(gray,r,original_gray=original_gray)
        if info is not None:
            witnesses.append(info)
    if len(witnesses)<2:
        return None
    count,labels,stats,_=cv.connectedComponentsWithStats(np.uint8(support>0))
    balloons=set()
    for entry in witnesses:
        x,y=(int(entry['center'][0]*w),int(entry['center'][1]*h))
        balloons.add(int(labels[y,x]))
    occupied=[]
    for j,(x,y,bw,bh,area) in enumerate(stats[1:],1):
        if j in balloons or area<600 or area>.19*w*h:
            continue
        section=np.s_[y:y+bh,x:x+bw]
        iy,ix=np.nonzero(ink[section]&(labels[section]==j))
        if len(ix)<max(60,.022*area):
            continue
        occupied.append([(x+ix.mean())/w,(y+iy.mean())/h])
    if len(occupied)<2:
        return None
    for i,first in enumerate(witnesses):
        for second in witnesses[i+1:]:
            points=np.float32([first['center'], second['center']])
            if np.linalg.norm(points[0]-points[1])<.14:
                continue
            if np.linalg.norm(np.asarray(first['offset'])-second['offset'])>4.5:
                continue
            independent=[pt for pt in occupied if np.min(np.linalg.norm(points-pt,axis=1))>=.12]
            if len(independent)<2:
                continue
            all_pts=np.float32([first['center'],second['center']]+independent)
            if np.ptp(all_pts[:,1])<.22 or cv.contourArea(cv.convexHull(all_pts))<.028:
                continue
            return [first,second],len(independent)
    return None


def align_verified_white_layer(src, ret, regions):
    """Verify a white text-only return by independent, preserved balloon lines."""
    h, w = src.shape[:2]
    rh, rw = ret.shape[:2]
    if min(h, w) < 80 or abs((rw / rh) / (w / h) - 1) > .006:
        return None
    support = _support(src, regions)
    if support is None:
        return None
    outside = cv.dilate(support, np.ones((13, 13), np.uint8))[::3, ::3] == 0
    if outside.mean() < .35:
        return None
    work = cv.resize(ret, (w, h), interpolation=cv.INTER_LANCZOS4)
    outside_nonwhite=float(np.mean(work[::3, ::3].min(axis=2)[outside] < 230))
    if outside_nonwhite > .015:
        return None
    original_gray = cv.cvtColor(src, cv.COLOR_RGB2GRAY)
    return_gray = cv.cvtColor(work, cv.COLOR_RGB2GRAY)
    anchors = {}
    quadrants = set()
    occupied = set()
    anchor_centers = []
    total = 0
    redraw = {}
    active = [r for r in regions if not r.get('focus_review')]
    single = len(active) == 1
    for r in regions:
        outline = r.get('export_outline')
        if r.get('export_kind') != 'koharu_bubble' or not outline or r.get('focus_review'):
            continue
        polygon = tuple(map(tuple, outline))
        if polygon in occupied:
            continue
        occupied.add(polygon)
        total += 1
        x, y, u, v = r['gemini_context_bbox_xyxy']
        a, b, c, d = r['bbox_xyxy']
        center = ((b + d) // 2, (a + c) // 2)
        if not (y <= center[0] < v and x <= center[1] < u):
            continue
        stencil = np.zeros((v-y, u-x), np.uint8)
        cv.fillPoly(stencil, [np.asarray(outline, np.int32)-[x, y]], 1)
        crop = np.s_[y:v, x:u]
        match = white_layer_bubble(original_gray[crop], return_gray[crop], stencil > 0,
                                   (center[0]-y, center[1]-x))
        if single and (match is None or match[1] < .92):
            # Some returns retain the balloon geometry but leave a small
            # break in its outline. Reconnect only for a sole, sizeable region.
            if min(stencil.shape) < 100 or stencil.sum() < .012*w*h:
                continue
            match = white_layer_bubble(original_gray[crop], return_gray[crop],
                                       stencil > 0, (center[0]-y, center[1]-x),
                                       close=23, strict=True)
        elif single:
            match = white_layer_bubble(original_gray[crop], return_gray[crop],
                                       stencil > 0, (center[0]-y, center[1]-x),
                                       strict=True)
        if match is None:
            if not single:
                witness=_redrawn_balloon_witness(return_gray,r)
                if witness:
                    redraw[r['id']]=(witness,(center[1]/w,center[0]/h))
            continue
        anchors[r['id']] = match[1]
        anchor_centers.append(((center[1] / w, center[0] / h), match[1]))
        quadrants.add((center[0] >= h//2, center[1] >= w//2))
    proof = 'distributed_balloon_lines'
    alternative=None
    occupancy=None
    if single and total == 1 and len(anchors) == 1:
        proof = 'single_selected_balloon'
    elif len(anchors) < max(4, .65*total) or len(quadrants) < 3:
        # Text-only returns can remove all art around sound effects and redraw
        # one balloon. Three independent, nearly identical closed balloons can
        # still certify the *canvas*, not the missing individual region.
        # Require a well-spread triangle of distinct anchors, not three
        # neighboring bubbles, a tall single column, or aspect ratio alone.
        strong=[xy for xy,iou in anchor_centers if iou>=.90]
        def distributed(points):
            pts=np.asarray(points,np.float32)
            return (len(pts)>=3 and not np.any(np.ptp(pts,axis=0)<[.10,.36])
                    and cv.contourArea(cv.convexHull(pts))>=.012)
        if len(anchors)>=max(3,.65*total) and len(quadrants)>=2 and distributed(strong):
            proof='sparse_balloon_lines'
        elif (len(strong)>=2 and len(anchors)>=.65*total and len(quadrants)>=2
              and any(distributed(strong+[xy]) for _,xy in redraw.values())):
            # Two strong, pixel-verified outlines are mandatory. A third
            # independent, closed shape at the expected position corroborates
            # their page/canvas; it does not authorize transferring its edge.
            proof='strong_lines_and_redrawn_balloon'
        else:
            alternative=_white_shape_constellation(return_gray,regions,anchors,outside_nonwhite)
            if alternative is None:
                occupancy=_two_lines_with_export_occupancy(original_gray,work,support,regions,outside_nonwhite)
                if occupancy is None:return None
                proof='two_balloon_lines_with_export_occupancy'
                alternative=(proof,occupancy[0])
            else:
                proof=alternative[0]
    result=dict(origin=LAYERED_RETURN,matte=255,bubble_matches=anchors,proof=proof,
                quadrants=len(quadrants),transform=[[1.,0.,0.],[0.,1.,0.]])
    if alternative is not None:result['outline_geometry']=alternative[1]
    if occupancy is not None:result['occupied_export_islands']=occupancy[1]
    if proof=='strong_lines_and_redrawn_balloon':
        result['redrawn_balloon_witnesses']={key:info for key,(info,xy) in redraw.items()
                                          if distributed(strong+[xy])}
    return work,result
