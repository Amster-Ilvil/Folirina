"""Local verified-white-return mattes. Entire components, not detector crops."""
from __future__ import annotations

import cv2 as cv
import numpy as np

from .roundtrip_composite import mask_for
from .roundtrip_geometry import bounds
from .roundtrip_registration import white_layer_bubble, _silhouette
from .roundtrip_ink_fill import outlined_white_fill
from .roundtrip_colored_sfx import opaque_gradient_faces


def _morph(mask, n, op):
    return cv.morphologyEx(mask.astype(np.uint8), op,
        cv.getStructuringElement(cv.MORPH_ELLIPSE,(2*n+1,2*n+1)),
        borderType=cv.BORDER_CONSTANT,borderValue=0)>0


def _rect(shape, x, y, hw):
    q=np.asarray(shape, dtype=np.int32)
    q=q-(np.array([x,y]) if q.ndim==2 else np.array([x,y,x,y]))
    return mask_for(hw,q.tolist())>0


def white_matte(donor, ids, foreground, core, white=None):
    """Unmix the white paper without changing how the pixels render on white."""
    d=(255-donor.astype(np.float32))
    minimum=d.max(2)
    chosen=core&foreground
    lbl=ids[chosen]
    values=minimum[chosen]
    order=np.argsort(lbl,kind='stable')
    lbl,values=lbl[order],values[order]
    labels, starts=np.unique(lbl,return_index=True)
    levels=np.full(int(ids.max())+1,255,np.float32)
    for i,a,b in zip(labels,starts,np.r_[starts[1:],len(values)]):
        seed=values[a:b]
        # Estimate the opaque value from the darkest/chromatic core in each
        # component. Preserve variation (including saturated highlights).
        levels[i]=max(32,float(np.quantile(seed,.74)))
    alpha=np.where(foreground,np.minimum(1,minimum/levels[ids]),0)
    if white is not None:
        alpha[white]=1
    # Quantize alpha before unmixing so recomposition differs by at most one
    # level from the verified return where alpha is nonzero.
    matte=np.uint8(np.ceil(255*alpha))
    opacity=matte.astype(np.float32)/255
    rgb=np.uint8(np.rint(np.clip(255-d/np.maximum(opacity[:,:,None],1/255),0,255)))
    return matte,rgb


def extract_verified_white(original, donor, coverage, region, edit, peers):
    """Read the full connected stroke within a verified local donor envelope."""
    bubble=region.get('export_kind')=='koharu_bubble' and bool(region.get('export_outline'))
    sfx=region.get('export_kind')=='tight_sfx'
    if not (bubble or sfx):
        raise ValueError('区域缺少可验证的气泡或拟声字范围')
    h,w=coverage.shape
    shape=region.get('shape') or region['bbox_xyxy']
    request=edit['donor']
    base=bounds(request)
    ctx=region.get('gemini_context_bbox_xyxy') or bounds(shape)
    cx,cy,cr,ct=map(int,ctx)
    if bubble:
        if edit['clear']!=shape or request!=shape or region.get('split_parent'):
            raise ValueError('手动或拆分的气泡不自动扩大取字')
        radius=32
    else:
        overlaps=max(0,min(cr,base[2])-max(cx,base[0]))*max(0,min(ct,base[3])-max(cy,base[1]))
        if not overlaps or any(abs(int(a)-int(b))>max(48, max(cr-cx,ct-cy)//2)
                               for a,b in zip(base,bounds(shape))):
            raise ValueError('新选框没有足够的本区位置证据')
        radius=max(14,min(36,round(.14*min(cr-cx,ct-cy))))
    x,y,r,t=max(0,cx-radius),max(0,cy-radius),min(w,cr+radius),min(h,ct+radius)
    from .roundtrip_area_budget import within_roi_budget
    if not (0<=x<r<=w and 0<=y<t<=h) or not within_roi_budget(r-x,t-y):
        raise ValueError('请缩到单个文字组')
    win=np.s_[y:t,x:r]
    patch=donor[win]
    hw=patch.shape[:2]
    seed=_rect(request,x,y,hw)
    export=coverage[win]
    if bubble:
        evidence=_rect(region['export_outline'],x,y,hw)
        center=((base[1]+base[3])//2-y,(base[0]+base[2])//2-x)
        ga=cv.cvtColor(original[win],cv.COLOR_RGB2GRAY)
        gb=cv.cvtColor(patch,cv.COLOR_RGB2GRAY)
        m=white_layer_bubble(ga,gb,evidence,center)
        if m is None:
            m=white_layer_bubble(ga,gb,evidence,center,close=23,strict=True)
        # A visibly redrawn balloon does not pass a pixel-identical rim
        # test. Recover a closed, centrally aligned donor interior only.
        # This area selects glyphs for an independent layer; it cannot
        # enlarge the original erase aperture or paste donor paper.
        if m is None:
            old_area=np.count_nonzero(evidence)
            for k in (7,13):
                closed=_silhouette(gb<208,cv.getStructuringElement(cv.MORPH_ELLIPSE,(k,k)))
                n,ids,stat,cent=cv.connectedComponentsWithStats(closed)
                overlap=np.bincount(ids[evidence],minlength=n)
                iou=overlap/np.maximum(1,stat[:,4]+old_area-overlap); iou[0]=0
                j=int(iou.argmax())
                l,u,ww,hh,mass=stat[j]
                yy,xx=np.nonzero(evidence)
                if (old_area>=1500 and iou[j]>=.75 and .73<=mass/old_area<=1.30
                    and l>0 and u>0 and l+ww<hw[1] and u+hh<hw[0]
                    and np.linalg.norm(cent[j]-[xx.mean(),yy.mean()])<=min(11,.13*min(ww,hh))):
                    m=(ids==j,float(iou[j]))
                    break
            if m is None:
                raise ValueError('气泡边界未能与原图相互印证')
        area=_morph(m[0],4,cv.MORPH_ERODE)&_morph(export,8,cv.MORPH_DILATE)
    else:
        # Old detector bounds seed ownership, not the alpha stencil. The
        # nearby context is read even when the requested rectangle clips a glyph.
        area=_morph(_rect(ctx,x,y,hw),radius-4,cv.MORPH_DILATE)
    low=patch.min(2)
    if area.sum()<120 or np.mean(low[area]>=237)<.58:
        raise ValueError('回传局部不是可分离的白底')
    weak=low<240
    core=low<221
    n,ids,stat,_=cv.connectedComponentsWithStats(weak.astype(np.uint8),connectivity=8)
    cnt=lambda mask:np.bincount(ids[mask],minlength=n)
    strong=cnt(core)
    anchored=cnt(core&seed)
    permitted=cnt(weak&area)
    lx,ly,ww,hh,size=stat.T
    local=(lx>0)&(ly>0)&(lx+ww<hw[1])&(ly+hh<hw[0])
    central=anchored>=np.maximum(3,.19*strong)
    eligible=(strong>=3)&local&(permitted==size)&(size<=.24*area.sum())
    eligible&=~((np.minimum(ww,hh)<=4)&(np.maximum(ww,hh)>25))
    if not bubble:
        # A neighboring SFX may extend into our window. Attribute complete
        # components against BOTH seeds rather than clipping at their seam.
        competing=np.zeros(n,np.int64)
        for peer in peers:
            if peer['id']==region['id']:
                continue
            p=peer.get('export_outline') or peer.get('shape') or peer['bbox_xyxy']
            l,u,v,f=bounds(p)
            if l>=r or u>=t or v<=x or f<=y:
                continue
            competing=np.maximum(competing,cnt(core&_rect(p,x,y,hw)))
        claimed=competing>np.maximum(3,.12*strong)
        eligible&=~claimed | (anchored>=1.6*competing)
    else:
        # Both editions have a verified balloon. Its interior, not the old
        # text rectangle, owns all its glyphs. Never include the balloon rim.
        central=cnt(core&area)>=3
        eligible&=(ww<=max(35,round(.6*(cr-cx))))&(hh<=max(45,round(.7*(ct-cy))))
    wanted=eligible&central
    wanted[0]=False
    ink=wanted[ids]
    if np.count_nonzero(ink&core)<24 or np.count_nonzero(ink)>.36*area.sum():
        raise ValueError('没有足够可独立归属的完整笔画')
    if bubble:
        old_dark=(cv.cvtColor(original[win],cv.COLOR_RGB2GRAY)<150)&seed
        if np.count_nonzero(old_dark)<16 or np.count_nonzero(ink&core&~_morph(old_dark,2,cv.MORPH_DILATE))<12:
            raise ValueError('气泡内没有足够译字变化')
    else:
        # Do not silently return selected fragments when the remaining dark
        # pixels in the central request plausibly belong to this same group.
        other=core&seed&~ink&(ids>0)
        if np.count_nonzero(other)>max(16,.12*np.count_nonzero(core&seed)):
            raise ValueError('字与相邻笔画相连或无法完整归属')
    white=None
    if sfx:
        topo=_morph(ink,1,cv.MORPH_DILATE)
        # Topological candidates only; the fallback does not manufacture an
        # outer white stroke from white paper. Donor's enclosed white face
        # is retained when the established contour test accepts it.
        # White paper and an opaque white face can be identical in a
        # flattened donor. Closed counters alone are not proof: an explicit
        # per-region white-face selection supplies the missing intent.
        explicit_white=edit.get('ink_fill') in {'white','solid_white'} or edit.get('ink_style')=='outlined'
        white=outlined_white_fill(patch,area,evidence=ink) if explicit_white else np.zeros_like(ink)
        # A white pocket inside a neighboring panel/caption is not owned.
        count, holes, pos, _=cv.connectedComponentsWithStats(white.astype(np.uint8))
        for i in range(1,count):
            z=holes==i
            ring=_morph(z,2,cv.MORPH_DILATE)&~z
            if np.count_nonzero(ring&topo)<.66*max(1,np.count_nonzero(ring)):
                white[z]=False
        white |= opaque_gradient_faces(patch,ink)
    matte,rgb=white_matte(patch,ids,ink,core,white)
    mode='bubble-full-glyph' if bubble else 'sfx-full-glyph'
    return win,matte,rgb,mode,int(np.count_nonzero((matte>0)&~seed)),int(white.sum()) if white is not None else 0
