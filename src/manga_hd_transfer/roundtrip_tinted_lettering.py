"""Lift outlined lettering on an independently proven smooth tinted field."""
import cv2 as cv
import numpy as np


def _blur(im, sigma=10.):
    return cv.GaussianBlur(im, (0,0), sigma, borderType=cv.BORDER_REFLECT101)


def _field(im, mask):
    # A hue witness must be a substantial share of the approved area, not
    # a few colored pixels from adjacent art or a chromatic stroke.
    raw=im.astype(np.float32)
    g=cv.cvtColor(im,cv.COLOR_RGB2GRAY)
    hue=raw - raw.mean(2,keepdims=True)
    colored=mask&(np.ptp(im,axis=2)>=19)&(g>=92)&(g<=247)
    if colored.sum()<max(120,.19*mask.sum()):
        return None
    # On bright/pastel paper a white rim is not separable reliably from
    # a JPEG halo. Keep the existing paper path rather than deleting ink.
    if np.median(g[colored])>205:
        return None
    dominant=np.median(hue[colored],axis=0)
    samples=colored&(np.max(np.abs(hue-dominant),axis=2)<=13)
    if samples.sum()<.80*colored.sum() or np.ptp(dominant)<19:
        return None
    clean=samples.astype(np.float32)
    weight=_blur(clean)
    base=_blur(raw*clean[:,:,None])/np.maximum(weight[:,:,None],.0001)
    dev=np.max(np.abs(raw-base),axis=2)
    witnesses=samples&(weight>.30)
    # Reject spatially complex art and nonstationary fields.
    if witnesses.sum()<max(60,.13*mask.sum()) or np.percentile(dev[witnesses],90)>13:
        return None
    return base, weight, samples


def _grow(a,r=2):
    return cv.dilate(a.astype(np.uint8),cv.getStructuringElement(cv.MORPH_ELLIPSE,(2*r+1,2*r+1)))>0


def _opacity(im, zone, field):
    base, density, samples=field
    raw=im.astype(np.float32)
    g=cv.cvtColor(raw,cv.COLOR_RGB2GRAY)
    value=cv.cvtColor(base,cv.COLOR_RGB2GRAY)
    # A separate bright rim and dark core against the local tinted paper.
    # Use observed lightness and chroma; do not synthesize an outline.
    dark=(value-g)>=48
    light=(g-value)>=24
    neutral=np.ptp(im,axis=2)<=22
    ds=dark & neutral
    ls=light & neutral
    seed=(ds|ls)&zone&(density>=.064)
    n,lab,stats,_=cv.connectedComponentsWithStats(seed.astype(np.uint8),connectivity=8)
    h,w=seed.shape
    accept=np.zeros(n,bool)
    for j,(x,y,ww,hh,area) in enumerate(stats[1:],1):
        if area<5 or area>.18*zone.sum():continue
        if (ww>=.80*w and ww>=4*hh) or (hh>=.85*h and hh>=5*ww):continue
        accept[j]=True
    core=accept[lab]
    # Black strokes on colored paper can be panel lines. Require observed
    # nearby light rim for proposal; white strokes must have a nearby black
    # center or be strong enough in their own right.
    rim=_grow(core&ls,5)
    stem=core&ds&rim
    halo=core&ls
    hit=_grow(stem|halo,2)&zone&(density>=.064)&~samples
    d=np.clip((value-g)/np.maximum(12,value-18),0,1)
    l=np.clip((g-value)/np.maximum(12,250-value),0,1)
    d=np.where(hit&(d>.085),d,0.)
    l=np.where(hit&(l>.10),l,0.)
    return (stem|halo), d, l, hit


def tinted_lettering(src, donor, old_zone, new_zone):
    if src.shape[0]*src.shape[1]>150000 or min(src.shape[:2])<24:
        return None
    src_field=_field(src,old_zone); ret_field=_field(donor,new_zone)
    if src_field is None or ret_field is None:
        return None
    old,od,ol,oh=_opacity(src,old_zone,src_field)
    new,nd,nl,nh=_opacity(donor,new_zone,ret_field)
    for glyph,zone in ((old,old_zone),(new,new_zone)):
        if not (36<=glyph.sum()<=.54*zone.sum()):
            return None
    if (old&~_grow(new,3)).sum()<22 or (new&~_grow(old,3)).sum()<22:
        return None
    source_base,source_weight,_=src_field
    # Clear only the old glyph; soft edges are restored using a native-color
    # local field, never using the returned plate's RGB paper.
    clear=oh & ((ol>0)|(od>0))
    ret_base,ret_weight,ret_samples=ret_field
    src_gap=np.max(np.abs(src.astype(np.float32)-source_base),axis=2)
    ret_gap=np.max(np.abs(donor.astype(np.float32)-ret_base),axis=2)
    # Weak remnants of an original white stroke can retain some paper hue.
    # Clear only a connected rim supported on both plates, not all pixels
    # of the gap or the rectangle. Never guess under a new letter.
    fringe=(_grow(clear,4)&old_zone&(source_weight>.17)&(ret_weight>.23)
            &ret_samples&(ret_gap<12)&(src_gap>=9)&(src_gap<=45)&~_grow(new,2))
    clear|=fringe
    shadow=np.maximum(0.0,1.-np.maximum(nd,nl))[...,None]
    core=(nl>0)|(nd>0)
    out=src.copy()
    out[clear]=np.rint(source_base[clear]).clip(0,255).astype(np.uint8)
    render=out.astype(np.float32)*shadow + (18*nd+250*nl)[...,None]
    out[core]=np.rint(render[core]).clip(0,255).astype(np.uint8)
    return out,{'cleared_text_px':int(clear.sum()),'lifted_ink_px':int(core.sum())}
