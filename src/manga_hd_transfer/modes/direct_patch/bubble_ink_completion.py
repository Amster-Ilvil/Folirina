"""Complete partially missing dark glyphs inside a proven matched white bubble.

This Direct-only pass never erases artwork or copies a rectangular background.
It requires independent masks and a clear, almost completely translated target.
"""
import cv2
import numpy as np


def complete_bubble_ink(source,target,rendered,reg,se,te):
    out=rendered.copy();h,w=target.shape[:2];mask=np.zeros((h,w),np.uint8)
    diag={'policy':'matched_white_bubble_ink_completion_v1','applied':0,'regions':[]}
    if not (se and te and se.available and te.available and reg.confidence>=.96 and reg.inlier_ratio>=.95 and reg.reprojection_error<=.3):return out,mask,diag
    H=np.asarray(reg.matrix,np.float64)
    if H.shape!=(3,3) or not np.isfinite(H).all() or abs(np.linalg.det(H))<1e-9:return out,mask,diag
    if source.shape==target.shape:return out,mask,diag
    A=cv2.warpPerspective(source,H,(w,h),borderValue=(255,)*3)
    valid=cv2.warpPerspective(np.ones(source.shape[:2],np.uint8),H,(w,h),flags=cv2.INTER_NEAREST)>0
    S,T,F=[cv2.cvtColor(x,cv2.COLOR_BGR2GRAY).astype(np.int16) for x in (A,target,rendered)]
    def entries(e,label,conf,src):
        for r in e.by_label(label):
            if r.confidence<conf or not isinstance(r.mask,np.ndarray) or r.mask.shape!=(source.shape[:2] if src else (h,w)):continue
            m=(r.mask>0).astype(np.uint8)
            if src:m=cv2.warpPerspective(m,H,(w,h),flags=cv2.INTER_NEAREST)
            if m.any():yield r,m>0
    bs=list(entries(se,'bubble',.75,True));bt=list(entries(te,'bubble',.75,False))
    st=list(entries(se,'text',.80,True));tt=list(entries(te,'text',.80,False))
    if not bs or not bt or not st or not tt:return out,mask,diag
    for sr,a in bs:
        for tr,b in bt:
            both=a&b;n=int(both.sum())
            if n<2000 or n>.055*h*w or n/max(1,int((a|b).sum()))<.90:continue
            sc=[(r,m) for r,m in st if a[m].mean()>=.97];tc=[(r,m) for r,m in tt if b[m].mean()>=.97]
            if not sc or not tc:continue
            safe=cv2.erode(both.astype(np.uint8),np.ones((11,11),np.uint8))>0
            sm=np.logical_or.reduce([m for r,m in sc]);tm=np.logical_or.reduce([m for r,m in tc])
            sup=cv2.dilate((sm|tm).astype(np.uint8),np.ones((7,7),np.uint8))>0
            if not np.all(valid[safe]) or np.any(mask[safe]):continue
            bounded_edge=False
            if safe[sup].mean()<.985:
                # Dilation of a long text group can intersect the protection
                # inset even when the missing letters themselves are inside.
                # Keep the original 5px inset: authorize only independently
                # proven missing ink inside it, not the whole detection box.
                if (safe[sup].mean()<.95 or min(sr.confidence,tr.confidence)<.90
                        or n/max(1,int((a|b).sum()))<.97 or len(sc)!=1 or len(tc)!=1
                        or min(sc[0][0].confidence,tc[0][0].confidence)<.90):continue
                missing_all=sup&(S<=110)&(T>=200)&(np.abs(F-S)>np.abs(F-T))
                if missing_all.sum()<100 or safe[missing_all].mean()<.96:continue
                bounded_edge=True
            bg=safe&~sup
            if bg.sum()<2000 or bg.sum()<.25*safe.sum():continue
            if np.mean((S[bg]>=225)&(T[bg]>=225))<(.98 if bounded_edge else .95) or np.abs(S[bg]-T[bg]).mean()>(2.5 if bounded_edge else 3):continue
            if max(np.percentile(cv2.cvtColor(A,cv2.COLOR_BGR2HSV)[...,1][safe],99),np.percentile(cv2.cvtColor(target,cv2.COLOR_BGR2HSV)[...,1][safe],99))>15:continue
            so=safe&(S<=110)&(T>=200);to=safe&(T<=110)&(S>=200)
            if min(so.sum(),to.sum())<100 or min(sup[so].mean(),sup[to].mean())<.98:continue
            ret=float(np.mean(np.abs(F[so]-S[so])<=np.abs(F[so]-T[so])))
            clear=float(np.mean(np.abs(F[to]-S[to])<np.abs(F[to]-T[to])))
            if not .25<=ret<=.85 or clear<.95:continue
            # Repair only brightened SOURCE ink (including AA), never erase.
            # The TARGET must independently show clear white at the same pixel.
            source_support=cv2.dilate(sm.astype(np.uint8),np.ones((7,7),np.uint8))>0
            write=safe&sup&source_support&(S<230)&(T>=190)&(F>S+7)
            if write.sum()<50 or write.sum()>.25*safe.sum():continue
            missing=so&(np.abs(F-S)>np.abs(F-T))
            if not missing.any() or write[missing].mean()<(.90 if bounded_edge else .95):continue
            out[write]=A[write];mask[write]=255
            diag['regions'].append({'source_bubble':sr.meta.get('item_index'),'target_bubble':tr.meta.get('item_index'),'source_ids':[r.meta.get('item_index') for r,m in sc],'target_ids':[r.meta.get('item_index') for r,m in tc],'pixels':int(write.sum()),'before_retention':ret,'before_clear':clear,'background_samples':int(bg.sum()),'background_mae':float(np.abs(S[bg]-T[bg]).mean()),'bounded_edge':bounded_edge,'missing_core_recovered':float(write[missing].mean()),'manual_edge_review':bounded_edge})
    diag['applied']=len(diag['regions']);return out,mask,diag
