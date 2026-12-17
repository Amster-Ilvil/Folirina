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


def white_layer_bubble(original_gray, return_gray, outline, center):
    """Find a returned balloon whose line is still on the original page."""
    seen = _silhouette(return_gray < 208, cv.getStructuringElement(cv.MORPH_ELLIPSE, (7, 7)))
    _, labels = cv.connectedComponents(seen)
    component = labels[center]
    if component == 0:
        return None
    interior = labels == component
    overlap = np.count_nonzero(interior & outline) / np.count_nonzero(interior | outline)
    if overlap < .86:
        return None
    kernel = np.ones((17, 17), np.uint8)
    shape = outline.astype(np.uint8)
    band = cv.dilate(shape, kernel) != cv.erode(shape, kernel)
    original_line = (original_gray < 135) & band
    return_line = (return_gray < 135) & band & interior
    if min(original_line.sum(), return_line.sum()) < 80:
        return None
    distance = cv.distanceTransform((~original_line).astype(np.uint8), cv.DIST_L2, 5)
    if np.percentile(distance[return_line], 90) > 2:
        return None
    return interior, float(overlap)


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
    if np.mean(work[::3, ::3].min(axis=2)[outside] < 230) > .015:
        return None
    original_gray = cv.cvtColor(src, cv.COLOR_RGB2GRAY)
    return_gray = cv.cvtColor(work, cv.COLOR_RGB2GRAY)
    anchors = {}
    quadrants = set()
    occupied = set()
    anchor_centers = []
    total = 0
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
        if match is None:
            continue
        anchors[r['id']] = match[1]
        anchor_centers.append(((center[1] / w, center[0] / h), match[1]))
        quadrants.add((center[0] >= h//2, center[1] >= w//2))
    proof = 'distributed_balloon_lines'
    if len(anchors) < max(4, .65*total) or len(quadrants) < 3:
        # Text-only returns can remove all art around sound effects and redraw
        # one balloon. Three independent, nearly identical closed balloons can
        # still certify the *canvas*, not the missing individual region.
        # Require a well-spread triangle of distinct anchors, not three
        # neighboring bubbles, a tall single column, or aspect ratio alone.
        if len(anchors) < max(3, .65*total) or len(quadrants) < 2:
            return None
        pts = np.asarray([xy for xy, iou in anchor_centers if iou >= .90], np.float32)
        if len(pts) < 3 or np.any(np.ptp(pts, axis=0) < [.10, .36]):
            return None
        hull = cv.convexHull(pts)
        if cv.contourArea(hull) < .012:
            return None
        proof = 'sparse_balloon_lines'
    return work, dict(origin=LAYERED_RETURN, matte=255, bubble_matches=anchors, proof=proof,
                      quadrants=len(quadrants), transform=[[1., 0., 0.], [0., 1., 0.]])
