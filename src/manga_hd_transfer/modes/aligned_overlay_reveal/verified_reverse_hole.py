"""Independent Hole admission for lower-confidence, registered white lettering.

Only near-identical canvases and independently proven local dark backgrounds
qualify; the Hole renderer keeps its own layer/alpha and overlap protections.
"""
from __future__ import annotations
import cv2
import numpy as np
from ...models import BubbleInstance


def verified_reverse_hole_candidates(se,te,aligned,target,reg,existing,valid,cfg):
    if not (cfg.text_corridor_enabled and se and te and se.available and te.available and reg.confidence>=.98 and reg.inlier_ratio>=.97 and reg.reprojection_error<=.15):return []
    h,w=target.shape[:2];H=np.asarray(reg.matrix,np.float64)
    if H.shape!=(3,3) or not np.isfinite(H).all() or abs(np.linalg.det(H))<1e-9 or aligned.shape!=target.shape or valid.shape!=(h,w):return []
    if tuple(reg.source_size)!=tuple(reg.target_size) or tuple(reg.target_size)!=(w,h):return []
    corners=np.float32([[[0,0],[w-1,0],[0,h-1],[w-1,h-1]]])
    if np.max(np.abs(cv2.perspectiveTransform(corners,H)-corners))>2:return []
    sg,tg=[cv2.cvtColor(im,cv2.COLOR_BGR2GRAY).astype(np.int16) for im in (aligned,target)]
    ss,ts=[cv2.cvtColor(im,cv2.COLOR_BGR2HSV)[...,1] for im in (aligned,target)]
    pairs=[]
    for s in se.by_label('text'):
        if s.confidence<.35 or not isinstance(s.mask,np.ndarray) or s.mask.shape!=(h,w):continue
        x,y,X,Y=map(float,s.box);p=cv2.perspectiveTransform(np.float32([[[x,y],[X,y],[X,Y],[x,Y]]]),H)[0];x,y=p.min(0);X,Y=p.max(0);sa=(X-x)*(Y-y)
        if sa<=0:continue
        for t in te.by_label('text'):
            if t.confidence<.65 or not isinstance(t.mask,np.ndarray) or t.mask.shape!=(h,w):continue
            a,b,A,B=map(float,t.box);ta=(A-a)*(B-b)
            if ta<=0:continue
            ov=max(0,min(X,A)-max(x,a))*max(0,min(Y,B)-max(y,b))/min(sa,ta)
            if ov<.85 or not .22<=sa/ta<=2.2:continue
            pairs.append((ov*min(sa/ta,ta/sa),s,t,(min(x,a),min(y,b),max(X,A),max(Y,B))))
    out=[];claimed_s=set();claimed_t=set();used=0
    for score,s,t,(x,y,X,Y) in sorted(pairs,key=lambda z:z[0],reverse=True):
        if id(s) in claimed_s or id(t) in claimed_t:continue
        # Anchor the corridor to the *actual* segmentation extent, not just
        # the floating detector box. Only a measured <=6px discrepancy may
        # add padding; larger disagreement needs manual review.
        sm_all=cv2.warpPerspective((s.mask>0).astype(np.uint8),H,(w,h),flags=cv2.INTER_NEAREST)
        tm_all=(t.mask>0).astype(np.uint8)
        if not sm_all.any() or not tm_all.any():continue
        bx,by,bw,bh=cv2.boundingRect(sm_all|tm_all)
        raw=(int(np.floor(x)),int(np.floor(y)),int(np.ceil(X)),int(np.ceil(Y)))
        extension=max(0,raw[0]-bx,raw[1]-by,bx+bw-raw[2],by+bh-raw[3])
        if extension>6:continue
        pad=12+extension
        x0,y0=raw[0]-pad,raw[1]-pad;x1,y1=raw[2]+pad,raw[3]+pad
        area=(x1-x0)*(y1-y0)
        if min(x0,y0,w-x1,h-y1)<3 or y0<.025*h or y1>.96*h or min(x1-x0,y1-y0)<20 or area>min(.045,float(cfg.max_single_region_area_ratio))*h*w or used+area>float(cfg.max_erase_area_ratio_per_page)*h*w:continue
        sl=np.s_[y0:y1,x0:x1]
        if not np.all(valid[sl]) or any(q.mask is not None and q.mask.shape==(h,w) and np.any(q.mask[sl]) for q in existing+out):continue
        if max(np.percentile(ss[sl],99),np.percentile(ts[sl],99))>15:continue
        sm=sm_all[sl];tm=tm_all[sl]
        if not sm.any() or not tm.any():continue
        support=cv2.dilate(sm|tm,np.ones((9,9),np.uint8))>0
        S,T=sg[sl],tg[sl];d=np.abs(S-T)
        if max(np.median(S),np.median(T))>=130:continue
        if min(s.confidence,t.confidence)>=.80:
            # High-confidence pairs may prove clipped antialiased components
            # by connectivity to their own detected mask. No global dilation
            # or acceptance of unattached bright artwork.
            for seed,g in ((sm,S),(tm,T)):
                n,labels,stats,_=cv2.connectedComponentsWithStats((g>=150).astype(np.uint8),8)
                for k in range(1,n):
                    a=int(stats[k,cv2.CC_STAT_AREA]);comp=labels==k
                    if 3<=a<=min(2000,.12*area) and np.count_nonzero(comp&(seed>0))>=max(3,.18*a):
                        support|=cv2.dilate(comp.astype(np.uint8),np.ones((3,3),np.uint8))>0
        so=(S>=190)&(T<=110);to=(T>=190)&(S<=110)
        if min(so.sum(),to.sum())<max(45,.006*area):continue
        if min(support[so].mean(),support[to].mean())<.97 or np.mean(~support)<.15:continue
        ring=np.ones(S.shape,bool);ring[5:-5,5:-5]=False
        if np.any((so|to)&ring) or d[ring].mean()>6 or np.mean(d[ring]>40)>.025:continue
        if d[~support].mean()>6 or np.mean(d[~support]>40)>.025:continue
        # The protected union includes both complete bright glyph cores and the
        # local antialiased support. The outer five-pixel margin may blend.
        protect=cv2.dilate((support|so|to).astype(np.uint8),np.ones((3,3),np.uint8))>0
        if np.any(protect&ring):continue
        mask=np.zeros((h,w),np.uint8);mask[sl]=255;safe=np.zeros_like(mask);safe[sl]=protect.astype(np.uint8)*255
        out.append(BubbleInstance(id=f'aligned-verified-reverse-{len(out)}',polygon=[(x0,y0),(x1,y0),(x1,y1),(x0,y1)],confidence=float(min(s.confidence,t.confidence)),kind='text',mask=mask,safe_mask=safe,meta={
            'backend':'koharu_layout','aligned_hole_candidate_source':'semantic_reverse_ink','translation_evidence':{'passed':True,'reason':'verified_lower_confidence_reverse_ink','source_confidence':float(s.confidence),'target_confidence':float(t.confidence),'pair_score':float(score),'source_novel_bright':int(so.sum()),'target_novel_bright':int(to.sum()),'ring_mean_error':float(d[ring].mean()),'outside_support_mean_error':float(d[~support].mean()),'outline_padding_px':int(pad),'segmentation_extent_extension_px':int(extension),'hole_geometry':'verified_reverse_ink_rectangle'}}))
        claimed_s.add(id(s));claimed_t.add(id(t));used+=area
    return out
