"""Suggest (never commit) a bounded nearby clone donor using intact context.
Useful for repeated halftone/flat-color regions; not a generative inpainting model.
The operator still approves the preview and can move the suggested donor.
"""
import cv2
import numpy as np
from .manual_raster import selection_mask


def suggest_offset(before,selection,*,source=None,source_valid=None,search=120,context=8):
    if not 8<=int(search)<=240 or not 3<=int(context)<=24:raise ValueError('取样搜索参数超界')
    src=before if source is None else source
    if src.shape!=before.shape or src.dtype!=np.uint8:raise ValueError('取样参考图尺寸或格式错误')
    m=selection_mask(before.shape,selection);h,w=m.shape;yy,xx=np.where(m);x,y,u,v=int(xx.min()),int(yy.min()),int(xx.max()+1),int(yy.max()+1)
    # Restrict cost and maintain enough known surrounding context.
    a,b,c,d=max(0,x-context),max(0,y-context),min(w,u+context),min(h,v+context)
    if (c-a)*(d-b)>120_000:raise ValueError('建议取样区域过大，请缩小蒙版')
    tm=m[b:d,a:c];ring=cv2.dilate(tm.astype(np.uint8),np.ones((2*context+1,2*context+1),np.uint8))>0;ring&=~tm
    if ring.sum()<24:raise ValueError('缺少已知纹理边缘')
    sa,sb,sc,sd=max(0,a-search),max(0,b-search),min(w,c+search),min(h,d+search)
    # Match the intact surrounding area, never the blemish itself.
    result=cv2.matchTemplate(src[sb:sd,sa:sc],before[b:d,a:c],cv2.TM_SQDIFF_NORMED,mask=ring.astype(np.uint8)*255)
    result=np.where(np.isfinite(result),result,np.inf);rh,rw=result.shape
    offsets_x=np.arange(rw)+sa-a;offsets_y=np.arange(rh)+sb-b
    # Disallow self/overlapping donor mask using correlation; also check source-valid pixels.
    bad=m[sb:sd,sa:sc].astype(np.uint8)
    if source_valid is not None:bad=np.maximum(bad,(~source_valid[sb:sd,sa:sc]).astype(np.uint8))
    overlap=cv2.matchTemplate(bad.astype(np.float32),tm.astype(np.float32),cv2.TM_CCORR)
    result[overlap>.5]=np.inf
    # Tie break toward a nearby donor. No forced answer if there is no usable donor.
    distance=np.hypot(offsets_y[:,None],offsets_x[None,:]);result=result+distance.astype(np.float32)*1e-6
    i,j=np.unravel_index(np.argmin(result),result.shape)
    if not np.isfinite(result[i,j]):raise ValueError('附近未找到不重叠的可用供体')
    dx,dy=int(offsets_x[j]),int(offsets_y[i]);donor=src[b+dy:d+dy,a+dx:c+dx]
    diff=np.abs(donor.astype(np.int16)-before[b:d,a:c].astype(np.int16))[ring]
    mae=float(diff.mean())
    if mae>35:raise ValueError(f'附近供体纹理差异过大（平均差 {mae:.1f}），请手动取样')
    return (dx,dy),{'context_mae':mae,'ring_pixels':int(ring.sum()),'requires_preview':True}


def directional_donor(reference, mask, excluded, *, dx_range, slope, context_mask=None, tolerance=3):
    """Reviewer-constrained native donor. Search only parallel translations;
    reject donors touching other text or the repair mask. Preview only.
    """
    if reference.ndim != 3 or reference.shape[2] != 3 or reference.dtype != np.uint8:
        raise ValueError('取样图格式错误')
    m=np.asarray(mask,bool);ex=np.asarray(excluded,bool)
    if m.shape!=reference.shape[:2] or ex.shape!=m.shape or not m.any() or m.sum()>45000:
        raise ValueError('定向取样蒙版无效')
    bad=ex|m
    lo,hi=map(int,dx_range)
    if not -240<=lo<=hi<=240 or hi-lo>100 or not np.isfinite(slope) or abs(slope)>3 or type(tolerance) is not int or not 0<=tolerance<=4:
        raise ValueError('定向取样搜索参数超界')
    ring=(cv2.dilate(m.astype(np.uint8),np.ones((13,13),np.uint8))>0)&~bad
    if context_mask is not None:
        if context_mask.shape!=m.shape:raise ValueError('上下文尺寸无效')
        ring &= context_mask.astype(bool)
    if ring.sum()<50:raise ValueError('缺少有效线条/纹理上下文')
    yy,xx=np.where(m);ry,rx=np.where(ring);h,w=m.shape;best=None
    for dx in range(lo,hi+1):
        for dy in range(round(dx*slope)-tolerance,round(dx*slope)+tolerance+1):
            if dx==dy==0:continue
            sy,sx=yy+dy,xx+dx
            if sy.min()<0 or sx.min()<0 or sy.max()>=h or sx.max()>=w or np.any(bad[sy,sx]):continue
            cy,cx=ry+dy,rx+dx;ok=(cy>=0)&(cy<h)&(cx>=0)&(cx<w)
            idx=np.flatnonzero(ok);idx=idx[~bad[cy[idx],cx[idx]]]
            if len(idx)<max(50,.75*len(ry)):continue
            error=float(np.abs(reference[cy[idx],cx[idx]].astype(np.int16)-reference[ry[idx],rx[idx]].astype(np.int16)).mean())
            score=(error,abs(dx)+abs(dy),dx,dy)
            if best is None or score<best:best=score
    if best is None or best[0]>35:raise ValueError('未找到可靠的定向供体，请缩小选区或调整方向')
    return (best[2],best[3]),{'context_mae':best[0],'directional':True,'donor_excluded':True,'requires_preview':True}
