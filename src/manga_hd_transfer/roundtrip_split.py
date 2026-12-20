"""User-directed split along an image pixel boundary."""
from __future__ import annotations

from . import roundtrip_geometry as geo


def divide(shape, axis, percent, width, height, *, edge=None):
    if axis not in ('x', 'y') or not 1 <= percent <= 99:
        raise ValueError('切线位置无效。')
    dim = 0 if axis == 'x' else 1
    box = geo.bounds(shape)
    if edge is None:
        edge = round(box[dim] + (box[dim+2] - box[dim]) * percent / 100)
    elif not (box[dim] < edge < box[dim+2]):
        raise ValueError('切线位置超出当前区域范围；请改切线位置或方向。')
    if not geo.is_polygon(shape):
        first, second = list(shape), list(shape)
        first[dim+2] = second[dim] = edge
        return geo.validate(first,width,height), geo.validate(second,width,height)
    result = []
    for cut, sign in ((edge-1,-1), (edge,1)):
        out = []
        prev = shape[-1]
        for nxt in shape:
            ai, bi = sign*(prev[dim]-cut)>=0, sign*(nxt[dim]-cut)>=0
            if ai != bi:
                ratio = (cut-prev[dim])/(nxt[dim]-prev[dim])
                pos = [round(prev[k]+ratio*(nxt[k]-prev[k])) for k in (0,1)]
                pos[dim] = cut
                if not out or out[-1]!=pos:out.append(pos)
            if bi and (not out or out[-1]!=list(nxt)):out.append(list(nxt))
            prev = nxt
        if len(out)>1 and out[0]==out[-1]:out.pop()
        try:result.append(geo.validate(out,width,height))
        except ValueError as exc:raise ValueError('此切线无法生成两个连续有效区域；请改切线位置或方向。') from exc
    return tuple(result)


def complete_sfx_bounds(image, shape):
    """Expand a rectangular pick to neighboring AA ink of the same glyph.

    The donor is a verified white-background return. Accept only components
    that substantially intersect the selected rectangle, never a merely near
    component. Coverage is checked again by the compositor.
    """
    import cv2 as cv
    import numpy as np
    if geo.is_polygon(shape):return shape
    x,y,u,v=shape
    h,w=image.shape[:2]
    pad=min(64,max(12,round(.55*min(u-x,v-y))))
    left,top,right,bottom=max(0,x-pad),max(0,y-pad),min(w,u+pad),min(h,v+pad)
    crop=image[top:bottom,left:right]
    ink=(crop.min(axis=2)<190).astype('uint8')
    n,labels,stats,_=cv.connectedComponentsWithStats(ink,8)
    inner=labels[y-top:v-top,x-left:u-left]
    hits=np.bincount(inner.ravel(),minlength=n)
    bounds=list(shape)
    for i in range(1,n):
        a,b,r,s,count=map(int,stats[i])
        if (count<18 or hits[i]<max(12,.38*count)
                or a<=0 or b<=0 or a+r>=right-left or b+s>=bottom-top):
            continue
        bounds=[min(bounds[0],left+a-2),min(bounds[1],top+b-2),
                max(bounds[2],left+a+r+2),max(bounds[3],top+b+s+2)]
    return [max(0,bounds[0]),max(0,bounds[1]),min(w,bounds[2]),min(h,bounds[3])]
