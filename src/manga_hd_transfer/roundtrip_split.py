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


def exact_partition(archive, key, axis, percent):
    """Partition a saved donor's raw layer at a user cut; never recapture peers."""
    import numpy as np
    from .koharu_mask_codec import encode_mask
    h,w=archive['shape']
    base=archive.get('base',{})
    layer=base.get(key)
    if layer is None:
        raise ValueError('当前框没有已提取的独立译字，不能按像素拆分。')
    x,y,u,v=layer[0]
    donors=divide([x,y,u,v],axis,percent,w,h)
    raw=np.asarray(layer[1])>0
    first=np.zeros((h,w),np.uint8)
    first[y:v,x:u]=raw
    second=first.copy()
    if axis=='x':
        cut=donors[0][2];first[:,cut:]=0;second[:,:cut]=0
    else:
        cut=donors[0][3];first[cut:,:]=0;second[:cut,:]=0
    children=(encode_mask(first),encode_mask(second))
    if not all(children):
        raise ValueError('切线一侧没有译字。请选择穿过译字组的分割位置；原图层未动。')
    peer_masks={}
    for other,peer in base.items():
        if other==key or other.startswith('__'):continue
        q,s,t,b=peer[0]
        canvas=np.zeros((h,w),np.uint8);canvas[s:b,q:t]=peer[1]>0
        payload=encode_mask(canvas)
        if payload:peer_masks[other]=payload
    return donors,children,peer_masks


def validate_exact_mask_metadata(payload, height, width):
    """Check a persisted split-mask envelope before decoding its bounded PNG."""
    import base64
    import struct
    if (not isinstance(payload,dict) or payload.get('canvas')!=[height,width]
            or not 0<height*width<=16_777_216):
        raise ValueError('拆框像素记录与当前画布不符。')
    box=payload.get('box')
    if not isinstance(box,list) or len(box)!=4 or any(type(n) is not int for n in box):
        raise ValueError('拆框像素范围无效。')
    x,y,u,v=box
    if not (0<=x<u<=width and 0<=y<v<=height):
        raise ValueError('拆框像素范围超出画布。')
    photo=payload.get('png')
    if not isinstance(photo,str) or not 32<=len(photo)<=4_000_000:
        raise ValueError('拆框像素 PNG 无效。')
    head=base64.b64decode(photo[:32],validate=True)
    if (head[:16]!=b'\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR'
            or struct.unpack('>II',head[16:24])!=(u-x,v-y)):
        raise ValueError('拆框像素 PNG 尺寸不符。')
