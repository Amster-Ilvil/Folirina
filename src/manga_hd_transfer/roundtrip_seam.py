"""Keep matching artwork and paper when extracting text from a verified return."""
from __future__ import annotations

import cv2 as cv
import numpy as np


def verified_return(metrics):
    metrics=metrics or {}
    if metrics.get('origin') in {'verified_flattened_stencil','verified_translation_alpha'}:
        return True
    try:
        return (int(metrics.get('quadrants',0))>=3 and int(metrics.get('inliers',0))>=12
                and 0<=float(metrics.get('p95_px',float('inf')))<=2.5
                and 0<=float(metrics.get('leave_one_out_p95_px',float('inf')))<=2.5)
    except (TypeError,ValueError):
        return False


def protect_matching_return(source, returned, rendered, mask):
    """Suppress unsupported reconstruction, not actual translated strokes.

    A flat-paper estimator may see a dark scan's screen tone as ink and repaint
    it. Large same-page source-to-return differences retain the original paste
    method's result; small JPEG/resampling differences do not license repainting.
    """
    if source.shape!=returned.shape or source.shape!=rendered.shape or mask.shape!=source.shape[:2]:
        raise ValueError('回传、原图和合成区域尺寸不一致。')
    diff=cv.absdiff(source,returned).max(axis=2)
    result=rendered.copy()
    unchanged=mask&(diff<=8)
    result[unchanged]=source[unchanged]
    middle=mask&(diff>8)&(diff<24)
    if np.any(middle):
        weight=(diff[middle].astype(np.float32)-8.)/16.
        weight=(weight*weight*(3.-2.*weight))[:,None]
        result[middle]=np.rint(source[middle].astype(np.float32)*(1.-weight)+rendered[middle]*weight).astype(np.uint8)
    return result,int(np.count_nonzero(np.any(result!=rendered,axis=2)))


def restore_cleared_texture(source, returned, rendered, clear, opacity):
    """Use the verified return's actual paper only at demonstrably erased ink.

    This is not a blanket overlay or a second erase pass: original artwork
    outside the clearance mask and overlapping donor strokes are unchanged.
    A smooth confidence band keeps transitions from creating a new outline.
    """
    if (source.shape!=returned.shape or source.shape!=rendered.shape
            or clear.shape!=source.shape[:2] or opacity.shape!=clear.shape):
        raise ValueError('清底像素和回传证据的尺寸不一致。')
    g=lambda image:cv.cvtColor(image,cv.COLOR_RGB2GRAY).astype(np.float32)
    donor=g(returned)
    gain=donor-g(source)
    excess=g(rendered)-donor
    eligible=clear&(gain>12)&(excess>5)&(donor>=125)&(opacity<.30)
    if not np.any(eligible):return rendered,0
    tone=np.clip((gain[eligible]-12)/18,0,1)
    tone=tone*tone*(3-2*tone)
    lettering=np.clip((.30-opacity[eligible])/.14,0,1)
    # A single percentage blends each RGB pixel, never its independent channels.
    amount=(tone*lettering)[:,None]
    result=rendered.copy()
    result[eligible]=np.rint(rendered[eligible]*(1-amount)+returned[eligible]*amount).astype(np.uint8)
    return result,int(np.count_nonzero(np.any(result[eligible]!=rendered[eligible],axis=1)))


def unchanged_art(source, returned, scope):
    """Reject bitmap paste when native and returned glyph geometry agrees.

    Require two-way local tolerance of luminance AND color; agreement after a
    blur alone can hide an actual small translated stroke.
    """
    if scope.sum()<180:
        return False
    inner=(cv.distanceTransform(np.pad(scope.astype(np.uint8),1),cv.DIST_L2,5)[1:-1,1:-1]>=3)
    if inner.sum()<150:
        return False
    planes=[cv.cvtColor(im,cv.COLOR_RGB2LAB) for im in (source,returned)]
    a,b=[cv.cvtColor(im,cv.COLOR_RGB2GRAY) for im in (source,returned)]
    aa,bb=[cv.GaussianBlur(im,(5,5),0)[inner].astype(np.float32) for im in (a,b)]
    if min(aa.std(),bb.std())<7 or np.corrcoef(aa,bb)[0,1]<.935:
        return False
    if np.percentile(np.abs(aa-bb),75)>16:
        return False
    ker=np.ones((5,5),np.uint8)
    for p,q in (planes,planes[::-1]):
        changed=np.zeros(inner.shape,bool)
        for k,limit in enumerate((34,20,20)):
            band=p[:,:,k].astype(np.int16)
            changed|=(band<cv.erode(q[:,:,k],ker).astype(np.int16)-limit)|(band>cv.dilate(q[:,:,k],ker).astype(np.int16)+limit)
        outside=changed&inner
        _,_,stats,_=cv.connectedComponentsWithStats(outside.astype(np.uint8))
        if outside.sum()>.014*inner.sum() or (stats[1:,4].max(initial=0)>max(18,.0035*inner.sum())):
            return False
    return True
