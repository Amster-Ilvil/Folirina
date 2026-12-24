"""Rotation-independent geometry for raster-lettering effects.

An outline is a backing derived from ink coverage, never from the target
artwork. Protect only the medial seam between *observed opposing* solid
contours, not all low-alpha pixels or the inside of an arbitrary rectangle.
"""
from __future__ import annotations

import cv2 as cv
import numpy as np
from scipy.ndimage import distance_transform_edt


def oriented_extent(mask):
    """Major/minor extent of the ink in its own orientation (pixel units)."""
    yy, xx = np.nonzero(mask)
    if len(xx) < 2:
        return float(len(xx)), float(len(xx))
    points = np.column_stack((xx, yy)).astype(np.float32)
    (_, _), (a, b), _ = cv.minAreaRect(points)
    # The rectangle surrounds pixel centers, but a single-pixel stroke has
    # a finite width. Include one pixel in both axes instead of dividing by 0.
    return float(max(a, b) + 1.), float(min(a, b) + 1.)


def representative_ink(glyph, solid=None):
    """Use reliable geometry per component, not one threshold per page.

    RGB white-backed pastel pigment can have low reconstructed alpha. The
    caller's accepted ink geometry limits fallback to actual components;
    a dark word elsewhere must not erase a light word's style authority.
    """
    glyph=np.asarray(glyph,dtype=bool)
    if solid is None:return glyph
    strong=np.asarray(solid,dtype=bool)&glyph
    if not strong.any():return glyph
    if np.array_equal(strong,glyph):return strong
    _,labels=cv.connectedComponents(np.uint8(glyph),connectivity=8)
    witnessed=np.zeros(int(labels.max())+1,bool)
    witnessed[np.unique(labels[strong])]=True
    witnessed[0]=True
    return strong|(~witnessed[labels]&glyph)


def opposing_channel_mask(solid, candidate, radius):
    """Medial protection between observed opposing ink boundary points.

    The exact Euclidean feature transform supplies the nearest ink coordinate
    for each pixel. Neighbor changes in that feature transform reveal a
    Voronoi seam. Only seams with nearly equal distances and anti-parallel
    vectors from the candidate pixel to the two ink points are kept. A convex
    external corner cannot qualify just because its nearest point changes.

    Protect a 1–2 pixel seam in channels with room for a useful outline on
    each side; very small counters are deliberately left to the existing
    fine-counter rendering policy. Works across rotation, curved strokes and
    contours belonging to the same connected ideograph.
    """
    solid = np.asarray(solid, dtype=bool)
    candidate = np.asarray(candidate, dtype=bool) & ~solid
    if radius < 2 or not solid.any() or not candidate.any():
        return np.zeros_like(solid)
    full_shape=solid.shape
    x0,y0,bw,bh=cv.boundingRect(np.uint8(candidate))
    pad=int(np.ceil(radius))+3
    x1,y1=max(0,x0-pad),max(0,y0-pad)
    x2,y2=min(full_shape[1],x0+bw+pad),min(full_shape[0],y0+bh+pad)
    window=np.s_[y1:y2,x1:x2]
    solid=solid[window];candidate=candidate[window]
    if not solid.any():
        return np.zeros(full_shape,bool)
    h,w = solid.shape
    # Feature coordinates rather than connected-component labels also
    # distinguish the opposite walls of a single curved stroke.
    dist, nearest = distance_transform_edt(~solid, return_indices=True)
    candidates = candidate & (dist >= 2.5) & (dist <= radius + .75)
    if not candidates.any():
        return np.zeros(full_shape,bool)
    y,x = np.nonzero(candidates)
    # Use sparse candidate points to avoid full-sized vector planes for long
    # text columns. No array allocation depends on the number of ink pixels.
    ay,ax = nearest[:,y,x]
    vy, vx = ay-y,ax-x
    da = dist[y,x]
    found = np.zeros(y.size, bool)
    for dy,dx in ((-1,-1),(-1,0),(-1,1),(0,-1),(0,1),(1,-1),(1,0),(1,1)):
        yy,xx = y+dy,x+dx
        hit = (~found)&(yy>=0)&(yy<h)&(xx>=0)&(xx<w)
        j, = np.nonzero(hit)
        if not j.size:
            continue
        by,bx = nearest[:,yy[j],xx[j]]
        wy,wx = by-y[j],bx-x[j]
        db = np.hypot(wy,wx)
        # Integer pixels on either side of an even-width seam differ by
        # at most about one pixel; the generous diagonal tolerance is used
        # only with strong evidence of opposing wall directions.
        cosine = (vy[j]*wy + vx[j]*wx) / np.maximum(da[j]*db,1e-6)
        good = ((np.abs(db-da[j]) <= 1.45) & (db <= radius+1.75)
                & (cosine <= -.65))
        found[j[good]] = True
    out = np.zeros(full_shape,bool)
    out[y[found]+y1,x[found]+x1] = True
    return out


def preserve_open_channels(solid, glyph, stroke, seam, radius):
    """Keep an identified open channel connected to the real exterior.

    Even a correct medial seam can be capped by intersecting rounded rims at
    its mouth. On the *original* ink's exterior only, open a short path from
    such a newly sealed seam to the styled exterior. No real pigment, closed
    counter or narrow (below the medial threshold) slit is eligible.
    """
    if not seam.any():
        return stroke
    import heapq
    def exterior(barrier):
        free=np.pad(np.uint8(~barrier),1,constant_values=1)
        cv.floodFill(free,None,(0,0),2,flags=4)
        return free[1:-1,1:-1]==2
    raw_exterior=exterior(glyph)
    opaque=glyph|(stroke>.01)
    styled_exterior=exterior(opaque)
    sealed=raw_exterior & ~opaque & ~styled_exterior
    if not (sealed&seam).any():
        return stroke
    _,ids,stats,_=cv.connectedComponentsWithStats(np.uint8(sealed),connectivity=4)
    wanted=np.unique(ids[sealed&seam])
    dist=cv.distanceTransform(np.uint8(~solid),cv.DIST_L2,cv.DIST_MASK_PRECISE)
    h,w=solid.shape
    # Search only within a small distance from a seam pocket and at a safe
    # distance from the original ink. A real narrow mouth is not widened.
    pad=int(radius)+4
    for k in wanted:
        if k==0:continue
        x,y,bw,bh,n=map(int,stats[k])
        if n<2:continue
        l,t,r,b=max(0,x-pad),max(0,y-pad),min(w,x+bw+pad),min(h,y+bh+pad)
        win=np.s_[t:b,l:r]
        pocket=ids[win]==k
        allowed=raw_exterior[win]&~glyph[win]&(dist[win]>=2.5)
        # Boundary samples are sufficient multi-source start nodes.
        border=pocket & ~(cv.erode(np.uint8(pocket),np.ones((3,3),np.uint8))>0)
        start=border&allowed
        ends=styled_exterior[win]&allowed
        if not start.any() or not ends.any():continue
        H,W=pocket.shape
        cost={};prev={};heap=[]
        for py,px in zip(*np.nonzero(start)):
            node=(int(py),int(px));cost[node]=0.;heapq.heappush(heap,(0.,*node))
        target=None
        while heap:
            d,py,px=heapq.heappop(heap);node=(py,px)
            if d!=cost.get(node):continue
            # The path may remove a handful of *added* rim pixels, not
            # tunnel through the rest of the glyph or distant artwork.
            if d>3*(radius+4):break
            if ends[py,px]:target=node;break
            for dy,dx in ((-1,0),(1,0),(0,-1),(0,1)):
                qy,qx=py+dy,px+dx
                if not (0<=qy<H and 0<=qx<W and allowed[qy,qx]):continue
                step=1.+float(radius)/max(2.5,float(dist[t+qy,l+qx]))
                q=(qy,qx);nd=d+step
                if nd<cost.get(q,float('inf')):
                    cost[q]=nd;prev[q]=node;heapq.heappush(heap,(nd,*q))
        if target is not None:
            while target in prev:
                py,px=target;stroke[t+py,l+px]=0.
                target=prev[target]
    return stroke
