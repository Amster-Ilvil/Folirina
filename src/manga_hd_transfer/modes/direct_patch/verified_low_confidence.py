"""Late registered raster recovery for proven missing/damaged bilingual ink.

A low-confidence SOURCE detection alone is never sufficient. This independent
Direct-only pass requires near-identity registration, strongly matching local
artwork, bilateral novel glyphs inside detector support, and actual failure in
the final raster. It does not invoke Hole, change detector thresholds or clear QA.
"""
from __future__ import annotations
import cv2
import numpy as np


def recover_verified_low_confidence(source, target, rendered, reg, se, te):
    h,w=target.shape[:2];out=rendered.copy();mask=np.zeros((h,w),np.uint8)
    diag={'policy':'verified_low_confidence_direct_v1','applied':0,'regions':[],'pixels':0}
    if not (se and te and se.available and te.available and source.shape==target.shape==rendered.shape and reg.confidence>=.98 and reg.inlier_ratio>=.97 and reg.reprojection_error<=.15):return out,mask,diag
    H=np.asarray(reg.matrix,np.float64)
    if H.shape!=(3,3) or not np.isfinite(H).all() or abs(np.linalg.det(H))<1e-9:return out,mask,diag
    corners=np.float32([[[0,0],[w-1,0],[0,h-1],[w-1,h-1]]]);mapped=cv2.perspectiveTransform(corners,H)
    if np.max(np.abs(corners-mapped))>2:return out,mask,diag
    aligned=cv2.warpPerspective(source,H,(w,h),flags=cv2.INTER_LINEAR,borderValue=(255,)*3)
    valid=cv2.warpPerspective(np.ones((h,w),np.uint8),H,(w,h),flags=cv2.INTER_NEAREST)>0
    sg,tg,fg=[cv2.cvtColor(im,cv2.COLOR_BGR2GRAY).astype(np.int16) for im in (aligned,target,rendered)]
    ss,ts=[cv2.cvtColor(im,cv2.COLOR_BGR2HSV)[...,1] for im in (aligned,target)]
    pairs=[]
    for s in se.by_label('text'):
        if not .35<=s.confidence<.80 or not isinstance(s.mask,np.ndarray) or s.mask.shape!=(h,w):continue
        x,y,X,Y=map(float,s.box);p=cv2.perspectiveTransform(np.float32([[[x,y],[X,y],[X,Y],[x,Y]]]),H)[0];x,y=p.min(0);X,Y=p.max(0);sa=(X-x)*(Y-y)
        if sa<=0:continue
        for t in te.by_label('text'):
            if t.confidence<.65 or not isinstance(t.mask,np.ndarray) or t.mask.shape!=(h,w):continue
            a,b,A,B=map(float,t.box);ta=(A-a)*(B-b)
            if ta<=0:continue
            ov=max(0,min(X,A)-max(x,a))*max(0,min(Y,B)-max(y,b))/min(sa,ta)
            if ov<.85 or not .22<=sa/ta<=2.2:continue
            pairs.append((ov*min(sa/ta,ta/sa),s,t,(min(x,a),min(y,b),max(X,A),max(Y,B))))
    claimed_s=set();claimed_t=set()
    for score,s,t,box in sorted(pairs,key=lambda z:z[0],reverse=True):
        if id(s) in claimed_s or id(t) in claimed_t:continue
        x,y,X,Y=box;x0,y0=int(np.floor(x))-12,int(np.floor(y))-12;x1,y1=int(np.ceil(X))+12,int(np.ceil(Y))+12
        area=(x1-x0)*(y1-y0)
        if min(x0,y0,w-x1,h-y1)<3 or y0<.025*h or y1>.96*h or min(x1-x0,y1-y0)<20 or area>.055*h*w or area+np.count_nonzero(mask)>.12*h*w:continue
        sl=np.s_[y0:y1,x0:x1]
        if not np.all(valid[sl]) or np.any(mask[sl]):continue
        if max(np.percentile(ss[sl],99),np.percentile(ts[sl],99))>15:continue
        sm=cv2.warpPerspective((s.mask>0).astype(np.uint8),H,(w,h),flags=cv2.INTER_NEAREST)[sl];tm=(t.mask[sl]>0).astype(np.uint8)
        if not sm.any() or not tm.any():continue
        support=cv2.dilate(sm|tm,np.ones((9,9),np.uint8))>0
        S,T,F=sg[sl],tg[sl],fg[sl];d=np.abs(S-T)
        dark=max(np.median(S),np.median(T))<130
        so=(S>=190)&(T<=110) if dark else (S<=110)&(T>=190)
        to=(T>=190)&(S<=110) if dark else (T<=110)&(S>=190)
        if min(so.sum(),to.sum())<max(45,.006*area):continue
        if min(support[so].mean(),support[to].mean())<.97 or np.mean(~support)<.15:continue
        ring=np.ones(S.shape,bool);ring[5:-5,5:-5]=False
        if np.any((so|to)&ring) or d[ring].mean()>6 or np.mean(d[ring]>40)>.025:continue
        if d[~support].mean()>6 or np.mean(d[~support]>40)>.025:continue
        ret=float(np.mean(np.abs(F[so]-S[so])<=np.abs(F[so]-T[so])))
        clear=float(np.mean(np.abs(F[to]-S[to])<np.abs(F[to]-T[to])))
        if min(ret,clear)>.30:continue
        # Restore only the approved local raster; retain a five-pixel TARGET
        # boundary wherever already unchanged, eliminating a rectangular seam.
        changed=np.any(rendered[sl]!=aligned[sl],axis=2)
        write=changed & ~ring
        if not np.any(write):continue
        # No stroke may be truncated by the protected boundary.
        if not np.all(write[so & (np.abs(F-S)>0)]) or not np.all(write[to & (np.abs(F-S)>0)]):continue
        out[sl][write]=aligned[sl][write];mask[sl][write]=255
        diag['regions'].append({'bbox':[x0,y0,x1,y1],'source_id':(s.meta or {}).get('item_index'),'target_id':(t.meta or {}).get('item_index'),'source_confidence':float(s.confidence),'target_confidence':float(t.confidence),'polarity':'reverse' if dark else 'normal','source_distinct_ink':int(so.sum()),'target_distinct_ink':int(to.sum()),'before_source_retention':ret,'before_target_clear':clear,'ring_mean_error':float(d[ring].mean()),'outside_support_mean_error':float(d[~support].mean()),'pixels':int(write.sum())})
        claimed_s.add(id(s));claimed_t.add(id(t))
    diag['applied']=len(diag['regions']);diag['pixels']=int(np.count_nonzero(mask));return out,mask,diag
