"""Deterministic, premultiplied resampling for independent lettering layers.

Revision 0 is the historic area/linear path, retained to authenticate already
saved scaled results. Revision 1 preserves the antialiasing footprint while
using bounded cubic enlargement. Revision 2 uses bounded Lanczos in both
directions plus alpha edge restoration. Revision 3 added alpha tone-curve matching. Revisions 2 and 3 are retained
only to authenticate already saved results: their unsharp/tone-curve passes
push edge alpha down outside the stroke, so scaled glyphs read thinner than
unscaled neighbours even when grey statistics match. Revision 4 (current)
never sharpens or remaps alpha. It blends bounded Lanczos with a coverage
render of the mass-equivalent binary glyph shape (threshold chosen so the
binary ink area equals the source alpha mass, then area/linear resampled):
the coverage half anchors stroke width and ink mass geometrically, the
Lanczos half keeps the source antialiasing ramp and pigment detail, and no
pass can erode the stroke. Premultiplied colour follows alpha by ratio.
100% never resamples. No font redraw, AI upscaling, morphology, or repeated
raster transforms: callers always sample the immutable original layer once,
straight to the final size.
"""
from __future__ import annotations
import cv2 as cv
import numpy as np

LEGACY_RESAMPLE = 0
LETTERING_RESAMPLE_REVISION = 4
_SUPPORTED = (LEGACY_RESAMPLE, 1, 2, 3, LETTERING_RESAMPLE_REVISION)


def revision(value):
    if type(value) is not int or value not in _SUPPORTED:
        raise ValueError('译字缩放采样版本不受支持。')
    return value


def entry_revision(entry):
    return revision(entry.get('resample_revision',LEGACY_RESAMPLE))


def _cell_bounds(value,width,height,start,stop):
    h,w=value.shape[:2]
    xs=np.floor((np.arange(width,dtype=np.float64)+.5)*(w/width)-.5).astype(np.intp)
    ys=np.floor((np.arange(start,stop,dtype=np.float64)+.5)*(h/height)-.5).astype(np.intp)
    x0=np.clip(xs,0,w-1);x1=np.clip(xs+1,0,w-1)
    y0=np.clip(ys,0,h-1);y1=np.clip(ys+1,0,h-1)
    first=value[y0[:,None],x0[None,:]]
    lo=first.copy();hi=first
    for y,x in ((y0,x1),(y1,x0),(y1,x1)):
        corner=value[y[:,None],x[None,:]]
        np.minimum(lo,corner,out=lo)
        np.maximum(hi,corner,out=hi)
    return lo,hi


def _bounded(value,width,height,interp):
    candidate=cv.resize(value,(width,height),interpolation=interp)
    # Bound the temporary extrema/corner arrays independently of page size.
    channels=value.shape[2] if value.ndim==3 else 1
    rows=max(1,1_048_576//max(1,width*channels))
    for start in range(0,height,rows):
        stop=min(height,start+rows)
        lo,hi=_cell_bounds(value,width,height,start,stop)
        np.clip(candidate[start:stop],lo,hi,out=candidate[start:stop])
    return candidate


def _bounded_cubic(value,width,height):
    return _bounded(value,width,height,cv.INTER_CUBIC)


def _restore_alpha(alpha,scale):
    """Unsharp alpha edges; amount tapers for large factors to avoid halos."""
    dev=abs(float(scale)-100.0)
    if dev<0.5:
        return alpha
    amount=0.55*min(1.0,30.0/max(dev,1.0))
    blur=cv.GaussianBlur(alpha,(0,0),0.8)
    return np.clip(alpha+amount*(alpha-blur),0,1)


def _match_alpha_distribution(source,out,scale):
    """Steepen scaled alpha back to the source box's own grey statistics.

    Quantile-match ink pixels (>0.02) of ``out`` onto ``source`` with a
    monotonic LUT anchored at 0 and 1, blended by a strength that tapers
    for large factors. Faint fringe at/below 0.02 is left untouched so a
    transparent background never gains a grey wash. Small or near-binary
    boxes have no reliable distribution and are returned unchanged.
    """
    dev=abs(float(scale)-100.0)
    if dev<0.5:
        return out
    src=source[source>0.02]
    dst=out[out>0.02]
    if src.size<200 or dst.size<200:
        return out
    qs=np.linspace(0,1,257)
    sv=np.quantile(src,qs)
    ov=np.quantile(dst,qs)
    if sv[-1]-sv[0]<0.3 or ov[-1]-ov[0]<0.3:
        return out
    grid=np.linspace(0,1,1025)
    lut=np.interp(grid,ov,sv)
    lut=np.maximum.accumulate(np.clip(lut,0,1))
    lut[0]=0.0
    lut[-1]=1.0
    mapped=np.interp(out,grid,lut).astype(np.float32)
    strength=0.85*min(1.0,40.0/max(dev,1.0))
    # Ramp the blend in above the fringe floor; background stays exact.
    weight=strength*np.clip((out-0.02)/0.08,0,1)
    return np.clip(out*(1-weight)+mapped*weight,0,1)


def _coverage_alpha(alpha,width,height,scale):
    """Coverage render of the mass-equivalent binary glyph shape.

    The threshold is the alpha level whose binary ink area equals the
    source alpha mass, so the shape carries exactly the source ink amount;
    resampling that shape gives true geometric coverage at the new size
    (stroke width scales with the box, edge ramp stays ~1px). Falls back
    to plain bounded Lanczos for tiny/empty layers.
    """
    ink=alpha[alpha>0.02]
    if ink.size<50:
        return None
    mass=float(alpha.sum())
    # count(alpha>t) == mass  ->  t is the (1-mass/size) quantile of all px
    flat=np.sort(alpha,axis=None)
    idx=int(np.clip(round(flat.size-mass),0,flat.size-1))
    t=float(flat[idx])
    if not (0.02<t<0.98):
        return None
    shape=(alpha>t).astype(np.float32)
    interp=cv.INTER_AREA if scale<=100 else cv.INTER_LINEAR
    return np.clip(cv.resize(shape,(width,height),interpolation=interp),0,1)


def _rev4_alpha(alpha,width,height,scale):
    base=np.clip(_bounded(alpha,width,height,cv.INTER_LANCZOS4),0,1)
    cov=_coverage_alpha(alpha,width,height,scale)
    if cov is None:
        return base
    return np.clip(0.5*base+0.5*cov,0,1)


def resize_plane(value,target,scale,*,resample_revision=LETTERING_RESAMPLE_REVISION):
    """Shared sampler for separately lifted mask/pigment planes."""
    w,h=target
    if value.shape[:2]==(h,w):return value
    mode=revision(resample_revision)
    if mode>=2:
        return _bounded(value,w,h,cv.INTER_LANCZOS4)
    if scale<100 or mode==LEGACY_RESAMPLE:
        return cv.resize(value,(w,h),interpolation=cv.INTER_AREA if scale<100 else cv.INTER_LINEAR)
    return _bounded_cubic(value,w,h)


def resize_alpha(alpha,target,scale,*,resample_revision=LETTERING_RESAMPLE_REVISION):
    """Match the exact opacity sampler used by rendering and brush witnesses."""
    w,h=target
    if alpha.shape==(h,w):return alpha
    mode=revision(resample_revision)
    if mode>=4:
        return _rev4_alpha(alpha,w,h,scale)
    if mode>=2:
        out=_bounded(alpha,w,h,cv.INTER_LANCZOS4)
        out=_restore_alpha(np.clip(out,0,1),scale)
        if mode>=3:
            out=_match_alpha_distribution(alpha,out,scale)
        return out
    if scale<100 or mode==LEGACY_RESAMPLE:
        out=cv.resize(alpha,(w,h),interpolation=cv.INTER_AREA if scale<100 else cv.INTER_LINEAR)
        return out if mode==LEGACY_RESAMPLE else np.clip(out,0,1,out=out)
    return _bounded_cubic(alpha,w,h)


def resize_ink(alpha,rgb,target,scale,*,resample_revision=LETTERING_RESAMPLE_REVISION):
    """Return alpha and premultiplied RGB, from immutable original pixels."""
    w,h=target
    premul=rgb*alpha[...,None]
    if alpha.shape==(h,w):
        return alpha,premul
    mode=revision(resample_revision)
    alpha_out=resize_alpha(alpha,target,scale,resample_revision=mode)
    if mode>=2:
        premul=_bounded(premul,w,h,cv.INTER_LANCZOS4)
        # Colour follows the restored alpha by ratio so pigment density
        # matches the sharpened coverage instead of lagging behind it.
        base=np.clip(_bounded(alpha,w,h,cv.INTER_LANCZOS4),0,1)
        # Fall back to directly resampled RGB where base alpha is tiny so
        # white/light strokes never pick up a dark fringe (local source).
        # rev4 alpha itself is unchanged: 0.5 Lanczos/coverage blend.
        safe_rgb=(_bounded(rgb,w,h,cv.INTER_CUBIC) if scale>100
                  else cv.resize(rgb,(w,h),interpolation=cv.INTER_AREA))
        has_base=base>1e-4
        ratio=np.where(has_base,alpha_out/np.maximum(base,1e-4),0.0)
        premul=np.where(has_base[...,None],premul*ratio[...,None],safe_rgb*alpha_out[...,None])
    elif scale<100 or mode==LEGACY_RESAMPLE:
        premul=cv.resize(premul,(w,h),interpolation=cv.INTER_AREA if scale<100 else cv.INTER_LINEAR)
    else:
        premul=_bounded_cubic(premul,w,h)
    if mode!=LEGACY_RESAMPLE:
        rows=max(1,1_048_576//max(1,w))
        for start in range(0,h,rows):
            stop=min(h,start+rows)
            np.clip(premul[start:stop],0,alpha_out[start:stop,...,None]*255,out=premul[start:stop])
    return alpha_out,premul
