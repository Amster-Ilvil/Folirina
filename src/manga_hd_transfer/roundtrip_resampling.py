"""Deterministic, premultiplied resampling for independent lettering layers.

Revision 0 is the historic area/linear path, retained to authenticate already
saved scaled results. Revision 1 preserves the antialiasing footprint while
using bounded cubic enlargement. Area integration remains preferable for
shrinkage: it preserves coverage of subpixel strokes instead of inventing
solid edges or erasing narrow counters. 100% never resamples.

Cubic's negative lobes can create negative alpha and bright/dark halos. Clamp
the cubic estimate to the extrema of the enclosing native two-by-two sample
cell, then enforce physical premultiplied bounds. No sharpening of background,
font redraw, AI upscaling, morphology, or repeated raster transforms.
"""
from __future__ import annotations
import cv2 as cv
import numpy as np

LEGACY_RESAMPLE = 0
LETTERING_RESAMPLE_REVISION = 1


def revision(value):
    if type(value) is not int or value not in (LEGACY_RESAMPLE,LETTERING_RESAMPLE_REVISION):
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


def _bounded_cubic(value,width,height):
    candidate=cv.resize(value,(width,height),interpolation=cv.INTER_CUBIC)
    # Bound the temporary extrema/corner arrays independently of page size.
    # Besides the resampled output itself, keep at most about 4 MiB per
    # temporary array for both grayscale and premultiplied RGB.
    channels=value.shape[2] if value.ndim==3 else 1
    rows=max(1,1_048_576//max(1,width*channels))
    for start in range(0,height,rows):
        stop=min(height,start+rows)
        lo,hi=_cell_bounds(value,width,height,start,stop)
        np.clip(candidate[start:stop],lo,hi,out=candidate[start:stop])
    return candidate


def resize_plane(value,target,scale,*,resample_revision=LETTERING_RESAMPLE_REVISION):
    """Shared sampler for separately lifted mask/pigment planes."""
    w,h=target
    if value.shape[:2]==(h,w):return value
    mode=revision(resample_revision)
    if scale<100 or mode==LEGACY_RESAMPLE:
        return cv.resize(value,(w,h),interpolation=cv.INTER_AREA if scale<100 else cv.INTER_LINEAR)
    return _bounded_cubic(value,w,h)


def resize_alpha(alpha,target,scale,*,resample_revision=LETTERING_RESAMPLE_REVISION):
    """Match the exact opacity sampler used by rendering and brush witnesses."""
    w,h=target
    if alpha.shape==(h,w):return alpha
    mode=revision(resample_revision)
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
    if scale<100 or mode==LEGACY_RESAMPLE:
        premul=cv.resize(premul,(w,h),interpolation=cv.INTER_AREA if scale<100 else cv.INTER_LINEAR)
    else:
        premul=_bounded_cubic(premul,w,h)
    if mode!=LEGACY_RESAMPLE:
        # Independent RGB channels must never contain impossible pigment
        # outside alpha's support, even when ringing/clamping differs.
        # Also bound the premultiplied limit in row chunks.
        rows=max(1,1_048_576//max(1,w))
        for start in range(0,h,rows):
            stop=min(h,start+rows)
            np.clip(premul[start:stop],0,alpha_out[start:stop,...,None]*255,out=premul[start:stop])
    return alpha_out,premul
