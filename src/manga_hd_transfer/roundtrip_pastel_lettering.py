"""Remove and lift outlined ink on a verified bright chromatic field only."""
import cv2 as cv
import numpy as np


def _grow(mask, n):
    kernel=cv.getStructuringElement(cv.MORPH_ELLIPSE,(2*n+1,2*n+1))
    return cv.dilate(mask.astype(np.uint8),kernel)>0


def _field(im, scope):
    g=cv.cvtColor(im,cv.COLOR_RGB2GRAY)
    raw=im.astype(np.float32)
    chroma=raw-raw.mean(2,keepdims=True)
    sat=np.ptp(raw,2)
    ref=scope&(g>=195)&(g<=246)&(sat>=20)&(sat<=61)
    if ref.sum()<max(160,scope.sum()*.23):
        return None
    med=np.median(chroma[ref],axis=0)
    seeds=ref&(np.max(np.abs(chroma-med),axis=2)<=10)
    if seeds.sum()<.83*ref.sum() or np.ptp(med)<19:
        return None
    tone=float(np.median(g[seeds]))
    if not 207<=tone<=245:
        return None
    seeds&=abs(g.astype(np.float32)-tone)<=18
    if np.percentile(g[seeds],90)-np.percentile(g[seeds],10)>22:
        return None
    blur=lambda a:cv.GaussianBlur(a,(0,0),9.,borderType=cv.BORDER_REFLECT101)
    f=seeds.astype(np.float32)
    den=blur(f)
    bg=blur(raw*f[...,None])/np.maximum(den[...,None],.001)
    bc=bg-bg.mean(2,keepdims=True)
    proj=(chroma*bc).sum(2)/np.maximum((bc*bc).sum(2),1)
    proven=seeds&(den>=.3)
    if proven.sum()<82 or np.percentile(np.abs(raw[proven]-bg[proven]).max(1),90)>12:
        return None
    return g,den,bg,proj,seeds


def _field_boundary(field,scope):
    """Do not treat gutters outside a horizontal through-line as white rim."""
    g,_,_,_,known=field
    h,w=g.shape
    scope=scope.copy()
    rail=cv.morphologyEx((g<130).astype(np.uint8),cv.MORPH_OPEN,
                         np.ones((1,max(5,round(w*.72))),np.uint8))
    for j in np.flatnonzero(rail.sum(1)>=w*.72):
        scope[max(0,j-1):j+2]=False
        if j<h*.23 and known[:j].sum()<max(5,.05*known.sum()):
            scope[:j+2]=False
        if j>h*.77 and known[j+1:].sum()<max(5,.05*known.sum()):
            scope[j-1:]=False
    return scope


def _letters(im,field,scope,anchor,*,old):
    g,den,bg,proj,known=field
    raw=im.astype(np.float32)
    # Measure complete connected dark components before spatial selection;
    # an edge-connected scene line must not become a glyph after cropping.
    dark=g<174
    n,lab,stats,_=cv.connectedComponentsWithStats(dark.astype(np.uint8),connectivity=8)
    h,w=dark.shape
    keep=np.zeros(n,bool)
    scores=np.bincount(lab[anchor&scope],minlength=n)
    for i,(x,y,cw,ch,area) in enumerate(stats[1:],1):
        # Round punctuation can be at the edge of the exported context;
        # preserve it only if it connects to a quiet, already selected column.
        if area<3 or x<=0 or y<=0 or x+cw>=w or y+ch>=h or cw>max(32,.33*w) or ch>max(48,.42*h):
            continue
        if area>max(650,.055*scope.sum()) or scores[i]<max(1,.20*area):
            continue
        keep[i]=True
    selected=keep[lab]&scope&(np.ptp(raw,2)<=44)
    if selected.sum()<35:
        return None
    paper_gray=cv.cvtColor(bg,cv.COLOR_RGB2GRAY)
    reach=_grow(selected,13 if old else 9)&scope&(den>(.035 if old else .10))
    near=(proj<.87)&reach
    soft=selected | (near&((g>=paper_gray-18)|_grow(selected,3)))
    # White rim can be continuous around more than one disconnected stroke.
    # Protect lines via _field_boundary and do not chase distant bright blobs.
    if old:
        rim=(g>=paper_gray+4)&(proj<.77)&scope&(den>.025)
        rim|=soft
        rim&=_grow(selected,16)
        _,parts,st,_=cv.connectedComponentsWithStats(rim.astype(np.uint8))
        adjoining=np.unique(parts[soft])
        ids=[k for k in adjoining if k and st[k,4]<=.62*scope.sum()]
        soft|=np.isin(parts,ids)
    if not old:
        # A final dot may sit just outside the detector's rectangle. Accept
        # only a separate compact core close to a validated stroke, surrounded
        # by actual light paper; a connected black matte is not punctuation.
        _,cc,counts,_=cv.connectedComponentsWithStats((g<138).astype(np.uint8),connectivity=8)
        near_ink=_grow(selected,7)
        for i,(x,y,cw,ch,area) in enumerate(counts[1:],1):
            if not (3<=area<=40 and 2<=cw<=8 and 2<=ch<=8 and x>0 and y>0 and x+cw<w and y+ch<h):
                continue
            dot=cc==i
            if not (dot&near_ink).any() or np.any(dot&~scope):
                continue
            around=_grow(dot,2)&~dot
            if (g[around]>=178).mean()<.78:
                continue
            selected|=dot
            soft|=_grow(dot,1)&scope&((proj<.84)|(g<155))
    opacity=np.clip(1-proj,0,1)
    opacity[selected]=1.
    return soft,opacity,selected


def pastel_lettering(source, donor, proven_zone, anchor):
    if source.shape!=donor.shape or source.shape[:2]!=proven_zone.shape or min(proven_zone.shape)<27:
        return None
    if proven_zone.size>95000 or proven_zone.sum()<650:
        return None
    sf,df=(_field(im,proven_zone) for im in (source,donor))
    if sf is None or df is None:
        return None
    # Both plates must actually contain the same class of colored ground.
    sh=[np.median((im.astype(np.float32)-im.astype(np.float32).mean(2,keepdims=True))[f[-1]],axis=0)
        for im,f in ((source,sf),(donor,df))]
    if np.max(np.abs(sh[0]-sh[1]))>16:
        return None
    stable=_field_boundary(sf,proven_zone)&_field_boundary(df,proven_zone)
    a=_letters(source,sf,stable,anchor,old=True)
    b=_letters(donor,df,stable,anchor,old=False)
    if a is None or b is None:
        return None
    erase,_,old=a
    paste,aa,new=b
    if ((old&~_grow(new,3)).sum()<18 or (new&~_grow(old,3)).sum()<18
            or erase.sum()>.60*stable.sum() or paste.sum()>.56*stable.sum()):
        return None
    # Never paste colored rectangular paper; undo its contribution in the
    # donor pixel and blend only the recovered lettering over the source.
    # Tight, verified retouched fringe; don't repaint native pink or any
    # color/ink the translated plate still needs.
    sdev=np.max(np.abs(source.astype(np.float32)-sf[2]),axis=2)
    ddev=np.max(np.abs(donor.astype(np.float32)-df[2]),axis=2)
    erase|=(_grow(erase,3)&stable&~_grow(paste,2)&(sdev>=11)&(sdev<=70)
            &(ddev<12)&df[-1]&(sf[1]>.18))
    base=source.copy()
    base[erase]=np.rint(sf[2][erase]).clip(0,255).astype(np.uint8)
    weight=aa[paste,None]
    value=base[paste].astype(np.float32)*(1-weight)+donor[paste].astype(np.float32)-(1-weight)*df[2][paste]
    base[paste]=np.rint(value).clip(0,255).astype(np.uint8)
    affected=erase|paste
    return base,affected,dict(cleared_text_px=int(erase.sum()),lifted_ink_px=int(paste.sum()),
                              donor_black_core_px=int(new.sum()))
