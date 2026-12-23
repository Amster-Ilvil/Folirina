"""Conservative donor-to-export registration using verified exported outline landmarks.

Caller must authenticate the outline/guide against the current export and original.
No OCR, detector interior, per-region scaling or global best-guess fallback here.
"""
from __future__ import annotations

import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage as ndi
from scipy.optimize import minimize


def _gray(image: np.ndarray) -> np.ndarray:
    a = np.asarray(image)
    if a.ndim == 2:
        return a
    return np.asarray(Image.fromarray(a).convert("RGB").convert("L")) if a.shape[-1] == 3 else _gray_rgba(a)


def _gray_rgba(a: np.ndarray) -> np.ndarray:
    image = Image.fromarray(a)
    white = Image.new("RGBA", image.size, "white")
    white.alpha_composite(image)
    return np.asarray(white.convert("L"))


def _lines(a: np.ndarray) -> np.ndarray:
    ink = a < 165
    length = max(12, round(min(a.shape) * .021))
    return (ndi.binary_opening(ink, structure=np.ones((1, length), dtype=bool))
            | ndi.binary_opening(ink, structure=np.ones((length, 1), dtype=bool)))


def register_full_sheet(reference_outline: np.ndarray, donor_rgb: np.ndarray,
                        outlines: list, /) -> dict | None:
    """Return uniform donor→export scale/translation after checking outline matches.

    `reference_outline` is the original-derived export; `outlines` are its
    authoritative polygon vertices (not inferred from the returned translation).
    """
    guide = _gray(reference_outline)
    donor = _gray(donor_rgb)
    h, w = guide.shape
    dh, dw = donor.shape
    if len(outlines) < 4 or min(h, w, dh, dw) < 96 or max(h*w, dh*dw) > 32_000_000:
        return None
    # Work at bounded resolution. Use the actual scale ratio after rounding.
    factor = min(1., 1056 / w, 1536 / h)
    if factor < 1:
        guide = np.asarray(Image.fromarray(guide).resize((round(w*factor), round(h*factor)), Image.Resampling.BILINEAR))
    # Donor is resampled uniformly near source scale for inexpensive distances.
    sx, sy = w / dw, h / dh
    ds = min(sx, sy) * factor
    rh, rw = round(dh * ds), round(dw * ds)
    if min(rh, rw) < 96 or max(rh,rw) > 2200:
        return None
    donor = np.asarray(Image.fromarray(donor).resize((rw, rh), Image.Resampling.BILINEAR))
    gx,gy = guide.shape[1]/w, guide.shape[0]/h
    dx,dy = rw/dw,rh/dh
    gl, dl = _lines(guide), _lines(donor)
    if dl.sum() < 120:
        return None
    landmarks = []
    quality = max(2.0, w * gx * .0023)
    seen=set()
    for poly in outlines:
        if not poly or len(poly) < 3:
            continue
        signature=frozenset(tuple(pt) for pt in poly)
        if signature in seen:continue
        seen.add(signature)
        mask = Image.new("L", (guide.shape[1], guide.shape[0]))
        pts = [(float(x)*gx,float(y)*gy) for x,y in poly]
        ImageDraw.Draw(mask).line(pts + pts[:1], fill=255, width=max(9, round(guide.shape[1]*.016)))
        yy,xx = np.nonzero((np.asarray(mask)>0) & gl)
        if len(xx) < 36:
            continue
        step = max(1, len(xx)//300)
        xx,yy = xx[::step],yy[::step]
        landmarks.append((xx.astype(float),yy.astype(float)))
    if len(landmarks) < 4:
        return None
    dd = ndi.distance_transform_edt(~dl)
    cap = 3.5*quality
    cx,cy = w*.5,h*.5
    def losses(s, tx, ty):
        return np.array([np.minimum(ndi.map_coordinates(dd,[(y/gy-ty)/s*dy,(x/gx-tx)/s*dx],
                order=1, mode='constant', cval=cap) * s*gx/dx,cap).mean() for x,y in landmarks])
    def old_distance():
        return np.array([np.minimum(ndi.map_coordinates(dd,[y/gy/sy*dy,x/gx/sx*dx],
            order=1,mode='constant',cval=cap)*min(sx*gx/dx,sy*gy/dy),cap).mean() for x,y in landmarks])
    old = old_distance()
    if np.median(old) < quality*.30:
        return None  # No corrective warp needed.
    smin=min(sx,sy)*.975; smax=max(sx,sy)*1.035
    txmax = w*.085; tymax = h*.085
    bounds = [(smin,smax),(-txmax,txmax),(-tymax,tymax)]
    def score(p):
        s,tx,ty = p
        metric=losses(s,tx,ty)
        # Movement prior disambiguates neighboring approximately parallel lines.
        return metric.mean()+.06*(abs(tx)/txmax+abs(ty)/tymax)
    scales=sorted(set(float(v) for v in (sx, sy, (sx+sy)*.5)))
    candidate=[]
    for s in scales:
        for x in (0.,(w-dw*s)/2,w-dw*s):
            for y in (0.,(h-dh*s)/2,h-dh*s):
                if abs(x)<=txmax and abs(y)<=tymax:
                    candidate.append((s,x,y))
    seeded=sorted(candidate,key=score)
    best_options=[(score(p),p) for p in seeded[:3]]
    for seed in seeded[:3]:
        ans=minimize(score,seed,method="Powell",bounds=bounds,
                     options={"maxiter":13,"xtol":.0005,"ftol":.0005})
        if ans.fun < score(seed):
            best_options.append((ans.fun,ans.x))
    optimum,p=min(best_options,key=lambda it:it[0])
    scale,tx,ty=map(float,p)
    new=losses(scale,tx,ty)
    gains=old-new
    # Evidence independent across several landmarks and across the page, not
    # just a visually busy bubble. Do not correct effectively tied solutions.
    good=[i for i in range(len(landmarks)) if gains[i] >= .65*quality]
    if len(good) < 3 or new.mean() > old.mean()*.77 or new.mean() > .85*quality:
        return None
    points=np.asarray([(landmarks[i][0].mean(),landmarks[i][1].mean()) for i in good])
    if np.ptp(points[:,0]) < guide.shape[1]*.24 or np.ptp(points[:,1]) < guide.shape[0]*.27:
        return None
    if sum(new > old + quality) > 1:
        return None
    def far(other):
        ss,xx,yy=other
        gx=abs(xx-tx) + abs(ss-scale)*cx
        gy=abs(yy-ty) + abs(ss-scale)*cy
        return max(gx,gy) > 5*quality
    if any(far(o) and value < optimum+.22*quality for value,o in best_options):
        return None
    return dict(scale=scale,tx=tx,ty=ty,old_error=float(old.mean()),
                new_error=float(new.mean()),landmark_count=len(landmarks), improved_count=len(good))


def register_full_sheet_layout(page_size, donor_rgb: np.ndarray, regions: list, /) -> dict | None:
    """Estimate a common canvas transform from dispersed small text positions.

    Same-name white-layer fallback: some translation tools redraw every word
    and remove every balloon outline. An exact-stroke matcher cannot register
    such a return. Require *many* individually matched compact positions,
    a common uniform page scale, distribution on both axes and clear gains
    over rectangular resize. Text boxes are only positional witnesses here:
    they never clip ink, set ownership, or independently move a glyph.

    This is weaker evidence than matching preserved outlines, so the caller
    must preserve its same-name preview provenance (not certify page identity).
    """
    import cv2 as cv
    from scipy.optimize import least_squares

    w,h=map(int,page_size)
    arr=np.asarray(donor_rgb)
    dh,dw=arr.shape[:2]
    if (arr.ndim!=3 or arr.shape[2]!=3 or min(w,h,dw,dh)<96
            or max(w*h,dw*dh)>32_000_000 or len(regions)>4096):
        return None
    sx,sy=w/dw,h/dh
    # This secondary path corrects significant padding/crop mismatch only.
    # Identity-sized returns can have intentional local text moves.
    if not 1.025<=max(sx,sy)/min(sx,sy)<=1.18:
        return None
    samples=arr[::max(1,dh//640),::max(1,dw//640)]
    if np.mean(samples.min(axis=2)>=240)<.72:
        return None
    lim=min(w,h)
    refs=[]; dims=[]
    for row in regions:
        if row.get('focus_review'):
            continue
        b=np.asarray(row.get('bbox_xyxy',()),float)
        if b.shape!=(4,) or not np.isfinite(b).all() or not (0<=b[0]<b[2]<=w and 0<=b[1]<b[3]<=h):
            continue
        z=b[2:]-b[:2]
        # Prefer positions comparable with a glyph or a short narrow group;
        # long dialogue and free lettering have translation-dependent widths.
        if not (.014*lim<=z[0]<=.075*w and .020*lim<=z[1]<=.072*h):
            continue
        center=(b[:2]+b[2:])*.5
        if any(np.linalg.norm(center-p)<.012*lim for p in refs):
            continue
        refs.append(center);dims.append(z)
        if len(refs)>128:return None
    if len(refs)<8:
        return None
    refs,dims=np.asarray(refs),np.asarray(dims)
    gray=_gray(arr)
    k=max(3, min(9,round(min(dw,dh)*.003)))|1
    ink=cv.morphologyEx(np.uint8(gray<180),cv.MORPH_CLOSE,np.ones((k,k),np.uint8))
    contours,_=cv.findContours(ink,cv.RETR_EXTERNAL,cv.CHAIN_APPROX_SIMPLE)
    centers=[];sizes=[]
    for c in contours:
        x,y,bw,bh=cv.boundingRect(c)
        if not (.010*dw<=bw<=.12*dw and .010*dh<=bh<=.11*dh):
            continue
        if abs(cv.contourArea(c))<.12*bw*bh:
            continue
        centers.append((x+bw*.5,y+bh*.5));sizes.append((bw,bh))
        if len(centers)>min(3000,250_000//len(refs)):return None
    if len(centers)<6:
        return None
    centers,sizes=np.asarray(centers),np.asarray(sizes)
    cap=.032*lim
    tight=.013*lim
    base=np.array([sx,sy])
    smin,smax=min(sx,sy)*.975,max(sx,sy)*1.025
    mx,my=w*.085,h*.085

    def correspond(scales,offset):
        moved=centers*scales+offset
        wh=sizes*scales
        ratio=wh[None,:,:]/dims[:,None,:]
        # A short group can have one of its several glyphs serve as a witness.
        # Require the component width to be roughly compatible with a box.
        ok=((ratio[:,:,0]>=.28)&(ratio[:,:,0]<=1.6)&
            (ratio[:,:,1]>=.20)&(ratio[:,:,1]<=1.65))
        d=np.linalg.norm(refs[:,None,:]-moved[None,:,:],axis=2)
        d[~ok]=cap*2
        # Greedy unique best pair; the cap makes unrelated boxes outliers.
        ii,jj=np.nonzero(d<cap)
        order=np.argsort(d[ii,jj],kind='stable')
        values=np.full(len(refs),cap)
        picked=np.full(len(refs),-1,dtype=int)
        used=set()
        for idx in order:
            i,j=ii[idx],jj[idx]
            if picked[i]>=0 or j in used:continue
            picked[i]=j;used.add(j);values[i]=d[i,j]
        return values,picked

    old,pold=correspond(base,np.zeros(2))
    # Fit the same parameterization for both axes (no squeezing). Iterate
    # correspondence and robust residual fitting for finite seeds covering
    # the usual left/center/right and top/center/bottom padding conventions.
    seeds=[]
    for s in (sx,sy,(sx+sy)*.5):
        for x in (0.,(w-dw*s)/2,w-dw*s):
            for y in (0.,(h-dh*s)/2,h-dh*s):
                if abs(x)<=mx and abs(y)<=my:
                    seeds.append((s,x,y))

    def evaluate(p):
        s,x,y=p
        vals,picks=correspond(np.array([s,s]),np.array([x,y]))
        return float(vals.mean()),vals,picks
    seeds=sorted(seeds,key=lambda p:evaluate(p)[0])[:12]
    results=[]
    for seed in seeds:
        par=np.array(seed,float)
        for _ in range(4):
            _,_,picks=evaluate(par)
            ids=np.where(picks>=0)[0]
            if len(ids)<6:break
            dst,origin=refs[ids],centers[picks[ids]]
            fit=least_squares(lambda v:(origin*v[0]+v[1:]-dst).ravel(),
                par,bounds=([smin,-mx,-my],[smax,mx,my]),loss='soft_l1',
                f_scale=tight*.40,max_nfev=24)
            par=fit.x
        score,values,picks=evaluate(par)
        results.append((score,par,values,picks))
    if not results:return None
    score,par,new,picks=min(results,key=lambda r:r[0])
    good=np.where(new<=tight)[0]
    improved=np.where((old-new)>=.012*lim)[0]
    if (len(good)<max(7,.60*len(refs)) or len(improved)<max(5,.36*len(refs))
            or score>old.mean()*.62 or score>.0105*lim):
        return None
    points=refs[good]
    if (np.ptp(points[:,0])<.32*w or np.ptp(points[:,1])<.38*h or
            cv.contourArea(cv.convexHull(np.float32(points)))<.065*w*h):
        return None
    # Require improvements independent of the central mass.
    ips=refs[improved]
    if np.ptp(ips[:,0])<.22*w or np.ptp(ips[:,1])<.28*h:return None
    if np.sum(new>old+tight)>1:return None
    s,x,y=map(float,par)
    # A common crop/pad correction is safe only when its overflow is blank.
    # Never crop a strong donor stroke to fit the inferred transform. Check
    # all donor pixels, even those unrelated to a matched text position.
    strong=arr.min(axis=2)<210
    xs=np.flatnonzero(strong.any(axis=0));ys=np.flatnonzero(strong.any(axis=1))
    if len(xs):
        bx=(float(xs.min())*s+x,float(xs.max())*s+x)
        by=(float(ys.min())*s+y,float(ys.max())*s+y)
        if bx[0]<-.5 or bx[1]>w-.5 or by[0]<-.5 or by[1]>h-.5:
            return None
    # Ambiguous equal-strength competing layouts are not automatic fixes.
    for score2,p2,_,_ in results:
        if score2<=score+.0015*lim:
            ds=p2[0]-s
            if max(abs(p2[1]-x)+abs(ds)*dw*.5,abs(p2[2]-y)+abs(ds)*dh*.5)>2*tight:
                return None
    return dict(scale=s,tx=x,ty=y,old_error=float(old.mean()),new_error=float(new.mean()),
                landmark_count=len(refs),improved_count=len(improved),inlier_count=len(good),
                old_median_px=float(np.median(old)),new_median_px=float(np.median(new)),
                reference='small_text_layout',provenance='same_name_geometry_only')
