"""Context-aware clean-plate repair for a manually authorized brush mask.

Koharu's area Remove reads the current *unlettered* raster, gives its model
a generous native-scale window, tone-matches redraws and writes only the brush
area. Adapt that separation here; no translated glyph or original scan is a
repair source. Deterministic routes require surrounding evidence; they are
never reported as AI inference.
"""
from __future__ import annotations

import cv2 as cv
import numpy as np

from .inpaint_preservation import binary_text_mask, preclear_flat_components


def _grow(mask, radius):
    return cv.dilate(mask.astype(np.uint8),cv.getStructuringElement(
        cv.MORPH_ELLIPSE,(radius*2+1,)*2))>0


def _periodic_sample(image, mask):
    """Copy a verified repeating texture, not a neighboring arbitrary color.

    Compare a wide perimeter in the same phase; reject shifts that use any
    masked pixel as a donor. This is deliberately conservative: if the
    surrounding pattern cannot be reproduced, request model-based repair.
    """
    h,w=mask.shape
    y,x=np.nonzero(mask)
    if not len(x) or len(x)>20000:return None
    ring=_grow(mask,10)&~_grow(mask,2)
    sy,sx=np.nonzero(ring)
    if len(sx)<48:return None
    # Sample all sectors evenly, then verify the complete perimeter.
    take=np.linspace(0,len(sx)-1,min(220,len(sx)),dtype=int)
    ys,xs=sy[take],sx[take]
    target=image[ys,xs].astype(np.float32)
    if np.max(np.ptp(target,axis=0))<12:return None  # already a smooth fill
    r=min(64,max(h,w))
    offs=np.array([(dy,dx) for dy in range(-r,r+1) for dx in range(-r,r+1)
                   if abs(dx)+abs(dy)>=4 and
                      0<=min(y.min(),sy.min())+dy and max(y.max(),sy.max())+dy<h and
                      0<=min(x.min(),sx.min())+dx and max(x.max(),sx.max())+dx<w],dtype=np.int32)
    if not len(offs):return None
    scores=[]
    for chunk in np.array_split(offs,max(1,(len(offs)+255)//256)):
        yy=ys[None,:]+chunk[:,0,None];xx=xs[None,:]+chunk[:,1,None]
        valid=~mask[yy,xx].any(axis=1)
        if not valid.any():continue
        selected=chunk[valid]
        vals=image[yy[valid],xx[valid]].astype(np.float32)
        delta=np.abs(vals-target)
        mae=delta.mean(axis=(1,2))
        for (dy,dx),error in zip(selected,mae):
            if error<=4.5:scores.append((float(error),int(dy),int(dx)))
    if not scores:return None
    # Prefer close matching structure instead of distant accidental matches.
    scores.sort(key=lambda item:(item[0]+.012*np.hypot(item[1],item[2]),np.hypot(item[1],item[2])))
    for _,dy,dx in scores[:32]:
        if mask[y+dy,x+dx].any() or mask[sy+dy,sx+dx].any():continue
        err=np.abs(image[sy,sx].astype(np.int16)-image[sy+dy,sx+dx].astype(np.int16))
        if err.mean()>4.0 or np.quantile(err.max(axis=1),.95)>12:continue
        # Require matching texture around all four sides. Without comparable
        # support, a patterned neighbor on just one side is not enough.
        side=((sx>=x.mean()).astype(int)+2*(sy>=y.mean()))
        if any((side==k).sum()<8 or err[side==k].mean()>6 for k in range(4)):continue
        result=image.copy();result[y,x]=image[y+dy,x+dx]
        return result
    return None


def _match_guard_tone(before,drawn,mask,model_mask):
    """Transfer only well-supported low-frequency tonal residuals from guard.

    The narrow guard is predicted by the model but never written. It is
    comparable to intact pixels outside the user's gesture. A robust local
    correction suppresses shifts rather than reintroducing original ink
    through feathering. Strong geometry/edge changes are not color samples.
    """
    ring=model_mask&~mask
    if ring.sum()<32:return drawn
    base=before.astype(np.float32); pred=drawn.astype(np.float32)
    residual=base-pred
    # Use normalized smoothing of measured guard samples only. Exclude strong
    # line changes, where a large residual is more likely structure than tone.
    gray=cv.cvtColor(before,cv.COLOR_RGB2GRAY)
    gray2=cv.cvtColor(drawn,cv.COLOR_RGB2GRAY)
    strength=lambda g:cv.morphologyEx(g,cv.MORPH_GRADIENT,np.ones((3,3),np.uint8))
    guide=(ring & (strength(gray)<48)&(strength(gray2)<48)&
           (np.max(np.abs(residual),axis=2)<48))
    if guide.sum()<32 or guide.sum()<.25*ring.sum():return drawn
    # Extending a reliable boundary offset inward avoids a hard color seam.
    # It modulates only model RGB, never blends the old letter back in.
    med=np.median(residual[guide],axis=0)
    consistent=np.max(np.abs(residual-med),axis=2)<16
    guide &= consistent
    if guide.sum()<32 or guide.sum()<.2*ring.sum():return drawn
    support=guide.astype(np.float32)
    sigma=max(8.,min(24.,float(np.sqrt(mask.sum()))/4))
    den=cv.GaussianBlur(support,(0,0),sigma)
    numerator=cv.GaussianBlur(residual*support[...,None],(0,0),sigma)
    local=numerator/np.maximum(den[...,None],1e-6)
    # Fade toward the reliable overall offset away from the guard, while
    # retaining the model's original detail; clamp any dubious correction.
    reliability=np.clip(den/.045,0,1)[...,None]
    delta=np.clip(local*reliability+med*(1-reliability),-32,32)
    return np.rint(np.clip(pred+delta,0,255)).astype(np.uint8)


def quality_heal(image, mask, *, stopped=lambda:False):
    """Repair the given current clean layer and return an explicit route report.

    Wide context is supplied by caller; outside original mask is exactly
    preserved. No silent Telea fallback on linework/textured art. A user with
    model weights available receives real LaMa; no model is called for a
    verified flat/gradient area.
    """
    mask=binary_text_mask(image,mask)>0
    if not mask.any():raise ValueError('清底笔刷范围为空。')
    if stopped():return None
    flat,left,info=preclear_flat_components(image,mask)
    remaining=left>0
    if not remaining.any():
        return flat,{'backend':'verified-flat','real_inference':False}
    from .roundtrip_manual_paper import repair_paper
    # A smooth proof uses surrounding gradients, with the flat islands now
    # already repaired. Do not use smooth fitting on a line-art perimeter.
    try:
        smooth=repair_paper(flat,remaining)
    except ValueError:
        smooth=None
    if stopped():return None
    if smooth is not None and np.array_equal(smooth[~remaining],flat[~remaining]):
        # repair_paper's robust fit tolerates minority lines for manual
        # paper repair. For an automatic brush, check the boundary itself
        # so an actual crossing contour cannot get silently flattened.
        ring=_grow(remaining,6)&~remaining
        valid=ring&~mask
        g=cv.cvtColor(image,cv.COLOR_RGB2GRAY)
        edges=cv.morphologyEx(g,cv.MORPH_GRADIENT,np.ones((3,3),np.uint8))
        # Pixels right next to still-present lettering see that lettering,
        # so exclude the gradient operator’s full footprint and a guard pixel.
        valid &= ~(cv.dilate(remaining.astype(np.uint8),np.ones((5,5),np.uint8))>0)
        if valid.sum()>=20 and (edges[valid]>25).mean()<=.04:
            return smooth,{'backend':'verified-gradient','real_inference':False}
    from .lama_manga_runtime import status
    if status().ready:
        from .roundtrip_lama import run_lama
        # LaMa preserves outside its *inference* mask. Predict an additional
        # small guard solely to compare against known surrounding color.
        # Never expand the actual edit or change the clean plate beyond the
        # original user gesture.
        model_mask=_grow(remaining,6)&~(mask&~remaining)
        drawn,report=run_lama(flat.copy(),model_mask,crop_margin=256)
        if stopped():return None
        if (not report.get('real_inference') or drawn.shape!=image.shape or
                drawn.dtype!=np.uint8 or np.any(drawn[~model_mask]!=flat[~model_mask])):
            raise RuntimeError('LaMa 清底笔刷推理未通过像素核验，原底图保留。')
        corrected=_match_guard_tone(flat,drawn,remaining,model_mask)
        result=flat.copy();result[remaining]=corrected[remaining]
        return result,{'backend':'lama-manga','real_inference':True}
    repeated=_periodic_sample(flat,remaining)
    if stopped():return None
    if repeated is not None:
        return repeated,{'backend':'verified-repeat','real_inference':False}
    raise RuntimeError('本处底纹/画线复杂，快速填补会留下接缝；请安装 LaMa Manga 模型，或使用修补清底中的 Koharu 原生消除。当前底图未改。')
