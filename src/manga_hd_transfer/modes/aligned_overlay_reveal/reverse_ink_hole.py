"""Bounded reverse-ink hole candidates; both editions must prove text and background."""
from __future__ import annotations
import cv2
import numpy as np
from ...models import BubbleInstance


def reverse_ink_hole_candidates(se, te, aligned, target, reg, existing, valid, cfg):
    if not (cfg.text_corridor_enabled and se and te and se.available and te.available):
        return []
    if reg.confidence < .96 or reg.reprojection_error > .4 or reg.inlier_ratio < .95:
        return []
    h,w = target.shape[:2]; H = np.asarray(reg.matrix, np.float64)
    if H.shape != (3,3) or not np.isfinite(H).all() or abs(np.linalg.det(H)) < 1e-12:
        return []
    if aligned.shape != target.shape or valid.shape != (h,w):
        return []
    sg,tg = [cv2.cvtColor(im,cv2.COLOR_BGR2GRAY).astype(np.int16) for im in (aligned,target)]
    ss,ts = [cv2.cvtColor(im,cv2.COLOR_BGR2HSV)[...,1] for im in (aligned,target)]
    delta = np.abs(sg-tg)
    pairs=[]
    for s in se.by_label('text'):
        if s.confidence < .80 or not isinstance(s.mask,np.ndarray):continue
        x,y,X,Y = map(float,s.box)
        pts=cv2.perspectiveTransform(np.float32([[[x,y],[X,y],[X,Y],[x,Y]]]),H)[0]
        x,y=pts.min(0);X,Y=pts.max(0);sa=(X-x)*(Y-y)
        if sa<=0:continue
        for t in te.by_label('text'):
            if t.confidence<.80 or not isinstance(t.mask,np.ndarray) or t.mask.shape!=(h,w):continue
            a,b,A,B=map(float,t.box);ta=(A-a)*(B-b)
            if ta<=0:continue
            overlap=max(0,min(A,X)-max(a,x))*max(0,min(B,Y)-max(b,y))/min(sa,ta)
            if overlap<.75 or not .45<=sa/ta<=2.25:continue
            pairs.append((overlap*min(sa/ta,ta/sa),s,t,(min(x,a),min(y,b),max(X,A),max(Y,B))))
    result=[];used=0;claimed_s=set();claimed_t=set()
    for score,s,t,(x,y,X,Y) in sorted(pairs,key=lambda p:p[0],reverse=True):
        if id(s) in claimed_s or id(t) in claimed_t:continue
        # Permit a fixed 5/7/9px outline ladder ONLY after the smaller
        # corridor passes every background/semantic test except edge clipping.
        # A larger radius can never be used to evade a failed safety gate.
        sm_all=cv2.warpPerspective((s.mask>0).astype(np.uint8),H,(w,h),flags=cv2.INTER_NEAREST)
        tm_all=(t.mask>0).astype(np.uint8)
        for pad in (5,7,9):
            x0,y0=int(np.floor(x))-pad,int(np.floor(y))-pad;x1,y1=int(np.ceil(X))+pad,int(np.ceil(Y))+pad
            if min(x0,y0,w-x1,h-y1)<8 or min(x1-x0,y1-y0)<24:break
            area=(x1-x0)*(y1-y0)
            if area>min(.045,float(cfg.max_single_region_area_ratio))*h*w or used+area>float(cfg.max_erase_area_ratio_per_page)*h*w:break
            sl=np.s_[y0:y1,x0:x1];ext=np.s_[y0-8:y1+8,x0-8:x1+8]
            if not np.all(valid[ext]):break
            if any(q.mask is not None and q.mask.shape==(h,w) and np.any(q.mask[sl]) for q in existing+result):break
            if max(np.percentile(ss[ext],99),np.percentile(ts[ext],99))>15:break
            S,T,D=sg[sl],tg[sl],delta[sl]
            if max(np.median(S),np.median(T))>130:break
            # Thin Japanese white glyphs may occupy <2.5% of a verified dark
            # corridor. Permit sparse ink only with strong absolute support
            # AND both independently detected novel foregrounds below.
            bright_s,bright_t=float(np.mean(S>=190)),float(np.mean(T>=190))
            if not (.015<=bright_s<=.40 and .015<=bright_t<=.40):break
            if min(bright_s,bright_t)<.025 and min(np.count_nonzero(S>=190),np.count_nonzero(T>=190))<80:break
            ring=np.ones(delta[ext].shape,bool);ring[8:-8,8:-8]=False
            rd=delta[ext][ring]
            if rd.mean()>8 or np.mean(rd>40)>.06:break
            sm,tm=sm_all[sl],tm_all[sl]
            if not sm.any() or not tm.any():break
            support=cv2.dilate(sm|tm,np.ones((7,7),np.uint8))>0
            so=(S>=190)&(T<=110);to=(T>=190)&(S<=110)
            if min(so.sum(),to.sum())<max(45,.012*area):break
            if min(np.mean(support[so]),np.mean(support[to]))<.90:break
            if not np.any(~support):break
            if D[~support].mean()>14 or np.mean(D[~support]>55)>.10:break
            edge=np.ones(S.shape,bool);edge[2:-2,2:-2]=False
            edge_novel=int(np.count_nonzero((so|to)&edge))
            if edge_novel:
                if edge_novel<=max(4,.02*min(so.sum(),to.sum())) and pad<9:continue
                break
            protect=cv2.dilate((support|so|to).astype(np.uint8),np.ones((3,3),np.uint8))>0
            mask=np.zeros((h,w),np.uint8);mask[sl]=255
            safe=np.zeros((h,w),np.uint8);safe[sl]=protect.astype(np.uint8)*255
            result.append(BubbleInstance(id=f'aligned-reverse-ink-{len(result)}',polygon=[(x0,y0),(x1,y0),(x1,y1),(x0,y1)],confidence=float(min(s.confidence,t.confidence)),kind='text',mask=mask,safe_mask=safe,meta={
                'backend':'koharu_layout','aligned_hole_candidate_source':'semantic_reverse_ink',
                'translation_evidence':{'passed':True,'reason':'paired_reverse_ink_dark_background','pair_score':float(score),'source_novel_bright':int(so.sum()),'target_novel_bright':int(to.sum()),'ring_mean_error':float(rd.mean()),'outline_padding_px':pad,'hole_geometry':'reverse_ink_rectangle','sparse_ink':min(bright_s,bright_t)<.025}}))
            used+=area;claimed_s.add(id(s));claimed_t.add(id(t))
            break
    return result
