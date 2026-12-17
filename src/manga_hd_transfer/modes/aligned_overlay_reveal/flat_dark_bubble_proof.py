"""Hole-only admission for matched, almost black speech containers.

The paired container and bilateral glyph masks are independent geometry.
Only the supported ink corridor inside the protected inset may be revealed.
"""
import cv2
import numpy as np
from ...models import BubbleInstance


def flat_dark_bubble_candidates(se,te,aligned,target,reg,existing,valid,cfg):
    if not (cfg.text_corridor_enabled and se and te and se.available and te.available and reg.confidence>=.97 and reg.inlier_ratio>=.97 and reg.reprojection_error<=.25):return []
    h,w=target.shape[:2];sw,sh=map(int,reg.source_size);H=np.asarray(reg.matrix,np.float64)
    if tuple(reg.target_size)!=(w,h) or aligned.shape!=target.shape or valid.shape!=(h,w) or H.shape!=(3,3) or not np.isfinite(H).all() or not np.allclose(H[2],[0,0,1],atol=1e-7):return []
    M=H[:2,:2];scale=np.sqrt(abs(np.linalg.det(M)))
    if np.linalg.det(M)<=0 or not .6<=scale<=1.65 or not np.allclose(M.T@M,np.eye(2)*scale**2,atol=.006) or abs(M[1,0])>scale*.012:return []
    corners=np.float32([[[0,0],[sw-1,0],[0,sh-1],[sw-1,sh-1]]]);expected=corners*np.float32([(w-1)/max(1,sw-1),(h-1)/max(1,sh-1)])
    if np.max(np.abs(cv2.perspectiveTransform(corners,H)-expected))>max(6,.009*max(h,w)):return []
    S,T=[cv2.cvtColor(im,cv2.COLOR_BGR2GRAY).astype(np.int16) for im in (aligned,target)]
    ss,ts=[cv2.cvtColor(im,cv2.COLOR_BGR2HSV)[...,1] for im in (aligned,target)]
    def items(e,label,conf,src):
        for r in e.by_label(label):
            if r.confidence<conf or not isinstance(r.mask,np.ndarray) or r.mask.shape!=((sh,sw) if src else (h,w)):continue
            m=(r.mask>0).astype(np.uint8)
            if src:m=cv2.warpPerspective(m,H,(w,h),flags=cv2.INTER_NEAREST)
            if m.any():yield r,m>0
    sb=list(items(se,'bubble',.55,True));tb=list(items(te,'bubble',.85,False));st=list(items(se,'text',.30,True));tt=list(items(te,'text',.85,False));out=[];used=0
    for sr,a in sb:
        for tr,b in tb:
            both=a&b;area=int(both.sum());iou=area/max(1,(a|b).sum())
            if area<2000 or area>.055*h*w or iou<.95:continue
            sc=[(r,m) for r,m in st if a[m].mean()>=.97];tc=[(r,m) for r,m in tt if b[m].mean()>=.97]
            if not sc or not tc or max(r.confidence for r,m in sc)<.85:continue
            safe=cv2.erode(both.astype(np.uint8),np.ones((11,11),np.uint8))>0
            sm=np.logical_or.reduce([m for r,m in sc]);tm=np.logical_or.reduce([m for r,m in tc]);support=cv2.dilate((sm|tm).astype(np.uint8),np.ones((9,9),np.uint8))>0
            if safe[support].mean()<.995 or not np.all(valid[safe]) or max(np.percentile(ss[safe],99),np.percentile(ts[safe],99))>15:continue
            bg=safe&~support
            if bg.sum()<max(2000,.20*safe.sum()) or min(np.mean(S[bg]<50),np.mean(T[bg]<50))<.99 or np.abs(S[bg]-T[bg]).mean()>2:continue
            so=both&(S>=190)&(T<=110);to=both&(T>=190)&(S<=110)
            if min(so.sum(),to.sum())<100 or min(support[so].mean(),support[to].mean())<.99 or not np.all(safe[so|to]):continue
            protected=(support|so|to)&safe
            mask=(cv2.dilate(protected.astype(np.uint8),np.ones((11,11),np.uint8))>0)&safe
            n=int(mask.sum());x,y,W,Hh=cv2.boundingRect(mask.astype(np.uint8))
            if min(x,y,w-x-W,h-y-Hh)<3 or y<.025*h or y+Hh>.96*h or n>cfg.max_single_region_area_ratio*h*w or used+n>cfg.max_erase_area_ratio_per_page*h*w:continue
            if any(q.mask is not None and q.mask.shape==(h,w) and np.any((q.mask>0)&mask) for q in [*existing,*out]):continue
            proof={'passed':True,'reason':'verified_flat_dark_bubble','source_confidence':float(sr.confidence),'target_confidence':float(tr.confidence),'container_iou':float(iou),'background_samples':int(bg.sum()),'background_mae':float(np.abs(S[bg]-T[bg]).mean()),'source_novel_bright':int(so.sum()),'target_novel_bright':int(to.sum()),'protected_inset_px':5,'hole_pixels':n}
            out.append(BubbleInstance(id=f'aligned-flat-dark-{len(out)}',polygon=[(x,y),(x+W,y),(x+W,y+Hh),(x,y+Hh)],confidence=float(min(sr.confidence,tr.confidence)),kind='text',mask=mask.astype(np.uint8)*255,safe_mask=protected.astype(np.uint8)*255,meta={'backend':'koharu_layout','aligned_hole_candidate_source':'semantic_reverse_ink','translation_evidence':proof}));used+=n
    return out
