"""Conservative text-only reconstruction for independently verified light interiors."""
import cv2 as cv
import numpy as np


def _expand(mask, size=3):
    return cv.dilate(mask.astype(np.uint8), cv.getStructuringElement(cv.MORPH_ELLIPSE,(size,size)))>0


def _glyphs(g, zone):
    # A contrast mask alone also detects halftone dots. Require a dark
    # connected core and grow only the directly adjoining antialias fringe.
    close=cv.morphologyEx(g,cv.MORPH_CLOSE,cv.getStructuringElement(cv.MORPH_ELLIPSE,(13,13)))
    gap=close.astype(np.float32)-g
    strong=(g<=144)&(gap>=64)&zone
    n,labels,stats,_=cv.connectedComponentsWithStats(strong.astype(np.uint8))
    use=[i for i,(_,_,w,h,a) in enumerate(stats[1:],1) if a>=3 and w+h>=4]
    core=np.isin(labels,use)
    support=_expand(core,5)&(gap>=12)&zone
    return core,support,gap,close.astype(np.float32)


def _source_fill(src, allowed, mask, old, new, donor):
    """Only use source pixels. Learn a repeating shift on clean witnesses.

    Each reused offset must predict held-out original pixels better than
    smoothing; otherwise use a local tone only where the paper is stable.
    """
    s=src.astype(np.float32)
    g=cv.cvtColor(s,cv.COLOR_RGB2GRAY)
    valid=allowed&~mask
    f=valid.astype(np.float32)
    blur=lambda x:cv.GaussianBlur(x,(0,0),6,borderType=cv.BORDER_REFLECT101)
    den=blur(f)
    mean=blur(s*f[...,None])/np.maximum(.001,den[...,None])
    glow=cv.cvtColor(mean,cv.COLOR_RGB2GRAY)
    sigma=np.sqrt(np.maximum(0,blur(g*g*f)/np.maximum(.001,den)-glow*glow))
    use=(den>=.075)&(sigma<=13)&(glow>=195)
    fill=mean.copy()
    used=np.zeros(mask.shape,bool)
    # Compare phase shifts only against original high-pass residuals, and
    # check them on spatially separate witnesses across the region.
    residual=g-glow
    yy,xx=np.indices(mask.shape)
    central=valid&(den>.8)
    # Do not extrapolate structure in near-uniform paper or in mixed art.
    if central.sum()>=300 and 2.0<=np.std(residual[central])<=15:
        best=[]
        for dx,dy in [(i,0) for i in range(2,13)]+[(0,i) for i in range(2,13)]:
            other=np.roll(residual,(dy,dx),(0,1))
            witness=central&np.roll(central,(dy,dx),(0,1))&(xx>=dx)&(yy>=dy)
            errors=[]
            for partition in ((xx//12+yy//12)%2==0,(xx//12+yy//12)%2!=0):
                v=witness&partition
                if v.sum()<90:break
                err=np.mean(np.abs(residual[v]-other[v]))
                baseline=np.mean(np.abs(residual[v]))
                if baseline<2 or err>.8*baseline:break
                errors.append(float(err/baseline))
            if len(errors)==2:best.append((max(errors),dx,dy))
        for _,dx,dy in sorted(best)[:2]:
            for dx,dy in ((dx,dy),(-dx,-dy)):
                proof=(xx>=max(dx,0))&(xx<mask.shape[1]+min(dx,0))&(yy>=max(dy,0))&(yy<mask.shape[0]+min(dy,0))
                choose=mask&use&proof&np.roll(central,(dy,dx),(0,1))&~used
                choose&=np.abs(glow-np.roll(glow,(dy,dx),(0,1)))<=9
                fill[choose]+=np.roll(residual,(dy,dx),(0,1))[choose,None]
                used|=choose
    # Any opaque old stroke not covered by a stable local source witness
    # invalidates this route, rather than silently leaving half a glyph.
    if (old&~use).sum()>max(2,.015*old.sum()):
        return None
    # Donor paper brightness is only a sanity check, not an RGB input.
    dg=cv.cvtColor(donor,cv.COLOR_RGB2GRAY).astype(np.float32)
    test=old&use&~_expand(new,5)
    if test.sum()<20 or np.percentile(np.abs(glow[test]-dg[test]),80)>30:
        return None
    clear=mask&use
    # Weak, aperiodic scan grain is also real texture. Match a tone-compatible
    # original witness, but taper it down; never invent periodic screen dots.
    grain=np.zeros(mask.shape,bool)
    low=(residual>=-16)&(residual<=16)&(den>.6)&valid&(sigma>=2)&(sigma<=13)
    for dx,dy in ((5,0),(-5,0),(0,5),(0,-5),(8,0),(-8,0),(0,8),(0,-8),
                  (6,6),(-6,6),(6,-6),(-6,-6),(12,0),(-12,0),(0,12),(0,-12)):
        proof=(xx>=max(dx,0))&(xx<mask.shape[1]+min(dx,0))&(yy>=max(dy,0))&(yy<mask.shape[0]+min(dy,0))
        choose=clear&~(used|grain)&proof&np.roll(low,(dy,dx),(0,1))
        choose&=np.abs(glow-np.roll(glow,(dy,dx),(0,1)))<=7
        fill[choose]+=.75*np.roll(residual,(dy,dx),(0,1))[choose,None]
        grain|=choose
    return np.uint8(np.rint(fill).clip(0,255)),clear,used&clear,grain


def native_lettering(src, donor, old_zone, new_zone):
    if not (old_zone.any() and new_zone.any()) or src.shape[0]*src.shape[1]>120000:
        return None
    gray=lambda x:cv.cvtColor(x,cv.COLOR_RGB2GRAY)
    a,b=gray(src),gray(donor)
    if any(np.percentile(g[m],55)<218 or np.mean(np.ptp(img,axis=2)[m]>20)>.025
           for img,g,m in ((src,a,old_zone),(donor,b,new_zone))):
        return None
    old,old_soft,_,_=_glyphs(a,old_zone)
    new,new_soft,gap,donor_bg=_glyphs(b,new_zone)
    if not all(20<=core.sum()<=.38*zone.sum() for core,zone in ((old,old_zone),(new,new_zone))):
        return None
    for core,zone in ((old,old_zone),(new,new_zone)):
        inner=cv.erode(zone.astype(np.uint8),np.ones((3,3),np.uint8),borderType=cv.BORDER_CONSTANT,borderValue=0)>0
        if np.count_nonzero(core&~inner)>max(2,core.sum()*.007):
            return None
    # Even a thin shared panel rule can touch only 2–4 boundary pixels.
    # Reject spans explicitly; a percentage-only edge check misses them.
    shared=(a<130)&(b<130)&old_zone&new_zone
    _,_,stats,_=cv.connectedComponentsWithStats(shared.astype(np.uint8))
    if any((w>=.80*a.shape[1] and w>=4*h) or (h>=.80*a.shape[0] and h>=4*w)
           for _,_,w,h,_ in stats[1:]):
        return None
    if (old&~_expand(new,3)).sum()<16 or (new&~_expand(old,3)).sum()<16:
        return None
    mask=_expand(old_soft)&old_zone
    # A boundary between two uniform shades is an edge, not a texture.
    # Insist on widespread fine detail on unoccluded source paper.
    flat_pixels=old_zone&~_expand(mask,5)&(a>=195)
    micro=cv.absdiff(a,cv.medianBlur(a,3))
    if flat_pixels.sum()<100 or np.mean(micro[flat_pixels]>=2)<.12:
        return None
    candidate=_source_fill(src,old_zone,mask,old,new,donor)
    if candidate is None:return None
    paper,clear,phase,grain=candidate
    if (phase|grain).sum()<max(24,.10*clear.sum()):return None
    # Restore small near-uniform holes without a rectangular matte. Only
    # the normalized one-channel glyph opacity is taken from the return.
    opacity=np.where(new_soft,np.clip((gap-9)/(np.maximum(32,donor_bg-24)-9),0,1),0).astype(np.float32)
    dark=new&(b<=100)
    opacity[dark]=np.maximum(opacity[dark],np.clip((226-b[dark].astype(np.float32))/200,0,1))
    result=src.copy()
    result[clear]=paper[clear]
    hit=opacity>0
    w=opacity[hit,None]
    result[hit]=np.uint8(np.rint(result[hit]*(1-w)+24*w).clip(0,255))
    return result, dict(cleared_text_px=int(clear.sum()), lifted_ink_px=int(hit.sum()),
                        source_phase_px=int(phase.sum()), source_grain_px=int(grain.sum()))
