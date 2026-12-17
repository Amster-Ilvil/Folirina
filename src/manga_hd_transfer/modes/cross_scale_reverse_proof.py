"""Conservative bilateral reverse-text proof for differently sized monochrome scans.

Photometric fit is evidence only: source glyph pixels are never tone corrected.
The fit is trained on the external ring and independently checked on interior
non-text artwork. Near-identity pages retain their existing separate path.
"""
from __future__ import annotations
import cv2
import numpy as np


def _dense_background_sample_gate(samples, area):
    """Return (allowed, dense_exception) for independent background support."""
    dense = samples < max(180, .13 * area)
    return (not dense or samples >= max(2000, .10 * area)), dense


def _dense_background_quality_gate(rc, bc, ring_mae, bg_mae, ring_tail, bg_tail):
    return min(rc,bc) >= .99 and max(ring_mae,bg_mae) <= 8 and max(ring_tail,bg_tail) <= .02


def cross_scale_reverse_regions(se, te, aligned, target, reg, valid):
    if not (se and te and se.available and te.available and reg.confidence>=.96 and reg.inlier_ratio>=.95 and reg.reprojection_error<=.30): return
    h,w=target.shape[:2]; sw,sh=map(int,reg.source_size); H=np.asarray(reg.matrix,np.float64)
    if (sw,sh)==(w,h) or tuple(reg.target_size)!=(w,h) or aligned.shape!=target.shape or valid.shape!=(h,w):return
    if H.shape!=(3,3) or not np.isfinite(H).all() or abs(np.linalg.det(H))<1e-9 or not np.allclose(H[2],[0,0,1],atol=1e-7):return
    m=H[:2,:2]; scale=float(np.sqrt(abs(np.linalg.det(m))))
    if not .60<=scale<=1.65 or np.linalg.det(m)<=0 or not np.allclose(m.T@m,np.eye(2)*scale**2,atol=.006):return
    if abs(m[1,0])>scale*.012:return
    corners=np.float32([[[0,0],[sw-1,0],[0,sh-1],[sw-1,sh-1]]]); expected=corners*np.float32([(w-1)/max(1,sw-1),(h-1)/max(1,sh-1)])
    if np.max(np.abs(cv2.perspectiveTransform(corners,H)-expected))>max(6,.009*max(h,w)):return
    sg,tg=[cv2.cvtColor(im,cv2.COLOR_BGR2GRAY).astype(np.float32) for im in (aligned,target)]
    ss,ts=[cv2.cvtColor(im,cv2.COLOR_BGR2HSV)[...,1] for im in (aligned,target)]
    pairs=[]
    for s in se.by_label('text'):
        if s.confidence<.35 or not isinstance(s.mask,np.ndarray) or s.mask.shape!=(sh,sw):continue
        x,y,X,Y=s.box;p=cv2.perspectiveTransform(np.float32([[[x,y],[X,y],[X,Y],[x,Y]]]),H)[0];x,y=p.min(0);X,Y=p.max(0);sa=(X-x)*(Y-y)
        if sa<=0:continue
        for t in te.by_label('text'):
            if t.confidence<.80 or not isinstance(t.mask,np.ndarray) or t.mask.shape!=(h,w):continue
            a,b,A,B=t.box;ta=(A-a)*(B-b)
            if ta<=0:continue
            ov=max(0,min(X,A)-max(x,a))*max(0,min(Y,B)-max(y,b))/min(sa,ta)
            if ov<.85 or not .35<=sa/ta<=2.8:continue
            if s.confidence<.70 and (t.confidence<.85 or ov<.90 or not .55<=sa/ta<=1.85):continue
            pairs.append((ov*min(sa/ta,ta/sa),s,t,(min(x,a),min(y,b),max(X,A),max(Y,B))))
    claimed_s=set();claimed_t=set()
    for score,s,t,box in sorted(pairs,key=lambda z:z[0],reverse=True):
        if id(s) in claimed_s or id(t) in claimed_t:continue
        sm=cv2.warpPerspective((s.mask>0).astype(np.uint8),H,(w,h),flags=cv2.INTER_NEAREST);tm=(t.mask>0).astype(np.uint8)
        if not sm.any() or not tm.any():continue
        bx,by,bw,bh=cv2.boundingRect(sm|tm);x,y,X,Y=box; x0=min(int(np.floor(x)),bx)-15;y0=min(int(np.floor(y)),by)-15;x1=max(int(np.ceil(X)),bx+bw)+15;y1=max(int(np.ceil(Y)),by+bh)+15
        area=(x1-x0)*(y1-y0)
        # Page-furniture protection applies to actual detected letter support, not
        # the extra context ring. A safe 15px ring may cross the nominal margin.
        # Keep the complete ring inside the registered image and preserve the
        # outer page pixels. No lowering of semantic or background thresholds.
        support_top=min(int(np.floor(y)),by);support_bottom=max(int(np.ceil(Y)),by+bh)
        if min(x0,y0,w-x1,h-y1)<3 or support_top<.025*h or support_bottom>.96*h or min(x1-x0,y1-y0)<24 or area>.045*h*w:continue
        sl=np.s_[y0:y1,x0:x1]
        if not np.all(valid[sl]) or max(np.percentile(ss[sl],99),np.percentile(ts[sl],99))>15:continue
        S,T=sg[sl],tg[sl]
        if max(np.median(S),np.median(T))>=130:continue
        support=cv2.dilate((sm|tm)[sl],np.ones((11,11),np.uint8))>0
        so=(S>=190)&(T<=110);to=(T>=190)&(S<=110)
        if min(so.sum(),to.sum())<max(80,.008*area) or min(support[so].mean(),support[to].mean())<.97:continue
        protected=cv2.dilate(support.astype(np.uint8),np.ones((3,3),np.uint8))>0
        ring=np.ones(S.shape,bool);ring[7:-7,7:-7]=False
        if np.any(protected&ring):continue
        bg=cv2.erode((~support).astype(np.uint8),np.ones((9,9),np.uint8))>0;bg &= ~ring
        # Dense lettering can leave slightly less background fraction but
        # still thousands of independent samples. Only permit the narrow
        # exception with stronger correlation AND absolute residual tests.
        ok_bg,dense_bg=_dense_background_sample_gate(bg.sum(),area)
        if not ok_bg:continue
        a,b=[cv2.GaussianBlur(q,(0,0),2) for q in (S,T)]
        def corr(q):
            av,bv=a[q],b[q]
            return float(np.corrcoef(av,bv)[0,1]) if min(av.std(),bv.std())>=18 else 0.
        rc,bc=corr(ring),corr(bg)
        if min(rc,bc)<(.985 if s.confidence<.70 else .975):continue
        gain,offset=np.linalg.lstsq(np.stack((a[ring],np.ones(ring.sum(),np.float32)),axis=1),b[ring],rcond=None)[0]
        if not .75<=gain<=1.30 or abs(offset)>42:continue
        res=np.abs(gain*a+offset-b)
        if max(res[ring].mean(),res[bg].mean())>(9 if s.confidence<.70 else 11) or max(np.mean(res[ring]>25),np.mean(res[bg]>25))>.08:continue
        if dense_bg and not _dense_background_quality_gate(rc,bc,res[ring].mean(),res[bg].mean(),np.mean(res[ring]>25),np.mean(res[bg]>25)):continue
        diag={'dense_background_exception':bool(dense_bg),'background_samples':int(bg.sum()),'passed':True,'reason':'cross_scale_reverse_structural_proof','bbox':[x0,y0,x1,y1],'source_confidence':float(s.confidence),'target_confidence':float(t.confidence),'source_id':s.meta.get('item_index'),'target_id':t.meta.get('item_index'),'pair_score':float(score),'ring_correlation':rc,'interior_background_correlation':bc,'ring_fit_mae':float(res[ring].mean()),'interior_fit_mae':float(res[bg].mean()),'fit_gain':float(gain),'fit_offset':float(offset),'source_novel_bright':int(so.sum()),'target_novel_bright':int(to.sum()),'outline_padding_px':15}
        claimed_s.add(id(s));claimed_t.add(id(t));yield sl,protected,so,to,diag
