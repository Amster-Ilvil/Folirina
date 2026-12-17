"""Conservative rectangular reveal for large paired text on verified blank paper.

Independent Hole mode: no Direct renderer, no inpainting, no glyph transplant.
The proof uses both edition masks; the output is a rectangle in the upper layer.
"""
from __future__ import annotations
import cv2
import numpy as np
from ...models import BubbleInstance


def flat_text_hole_candidates(source_evidence, target_evidence, aligned, target,
                              registration, existing, valid, cfg):
    if not (cfg.text_corridor_enabled and source_evidence and target_evidence
            and source_evidence.available and target_evidence.available):
        return []
    # Honor a user-selected lower cap; only the stock 10% cap has a
    # narrowly proven large-flat-text exception.
    if float(getattr(cfg, 'max_single_region_area_ratio', .10)) < .10:
        return []
    if (registration.confidence < .84 or registration.reprojection_error > 1.5
            or registration.inlier_ratio < .85 or registration.spatial_coverage < .55):
        return []
    h,w=target.shape[:2]; H=np.asarray(registration.matrix,np.float64)
    if H.shape!=(3,3) or not np.isfinite(H).all() or abs(np.linalg.det(H))<1e-12:
        return []
    def bounds(row,warp=False):
        x,y,X,Y=map(float,row.box)
        if warp:
            p=cv2.perspectiveTransform(np.float32([[[x,y],[X,y],[X,Y],[x,Y]]]),H)[0]
            x,y=p.min(0);X,Y=p.max(0)
        return x,y,X,Y
    pairs=[]
    for s in source_evidence.by_label('text'):
        if s.confidence<.25 or s.mask is None or s.mask.ndim!=2:continue
        x,y,X,Y=bounds(s,True); sa=(X-x)*(Y-y)
        if sa<=0:continue
        for t in target_evidence.by_label('text'):
            if t.confidence<.25 or t.mask is None or t.mask.shape!=(h,w):continue
            a,b,A,B=bounds(t);ta=(A-a)*(B-b)
            if ta<=0 or not .045*h*w<=max(sa,ta)<=.14*h*w:continue
            ov=max(0,min(X,A)-max(x,a))*max(0,min(Y,B)-max(y,b))/min(sa,ta)
            if ov<.85 or not .65<=sa/ta<=1.55:continue
            pairs.append((ov*min(sa/ta,ta/sa),s,t,(min(x,a),min(y,b),max(X,A),max(Y,B))))
    out=[];used=0
    # Never replace an existing primary/open text candidate; the fallback is
    # only for a previously missed block. Supplemental geometric guesses may
    # be superseded by this independent dual-edition proof.
    protected=[q for q in existing if not str((q.meta or {}).get('aligned_hole_candidate_source','')).startswith('supplemental_')]
    def overlaps(q,sl,x0,y0,x1,y1):
        if q.mask is not None and q.mask.shape==(h,w):
            return bool(np.any(q.mask[sl]))
        # A primary instance may carry polygon geometry without a raster mask.
        a,b,A,B=q.bbox
        return max(a,x0)<min(A,x1) and max(b,y0)<min(B,y1)
    for score,s,t,(x,y,X,Y) in sorted(pairs,key=lambda q:q[0],reverse=True):
        x0,y0=int(np.floor(x))-3,int(np.floor(y))-3;x1,y1=int(np.ceil(X))+3,int(np.ceil(Y))+3
        if min(x0,y0,w-x1,h-y1)<4 or min(x1-x0,y1-y0)<25:continue
        area=(x1-x0)*(y1-y0)
        if area>.14*h*w or used+area>min(.14,float(cfg.max_erase_area_ratio_per_page))*h*w:continue
        sl=np.s_[y0:y1,x0:x1]
        if not np.all(valid[sl]):continue
        if any(overlaps(q,sl,x0,y0,x1,y1) for q in protected+out):continue
        S,T=aligned[sl],target[sl]
        if max(np.percentile(cv2.cvtColor(S,cv2.COLOR_BGR2HSV)[...,1],95),np.percentile(cv2.cvtColor(T,cv2.COLOR_BGR2HSV)[...,1],95))>18:continue
        sg=cv2.cvtColor(S,cv2.COLOR_BGR2GRAY).astype(np.int16);tg=cv2.cvtColor(T,cv2.COLOR_BGR2GRAY).astype(np.int16);delta=np.abs(sg-tg)
        sm=cv2.warpPerspective((s.mask>0).astype(np.uint8),H,(w,h),flags=cv2.INTER_NEAREST)[sl];tm=(t.mask[sl]>0).astype(np.uint8)
        if not sm.any() or not tm.any():continue
        support=cv2.dilate(sm|tm,np.ones((7,7),np.uint8))>0
        if not .15<=support.mean()<=.77:continue
        white=(sg>=225)&(tg>=225);ring=np.ones(sg.shape,bool);ring[6:-6,6:-6]=False
        if white.mean()<.52 or white[~support].mean()<.95 or white[ring].mean()<.90 or delta[~support].mean()>8 or delta[ring].mean()>12:continue
        # The true rectangular seam must be blank on BOTH scans. The outer
        # pixel is never a glyph; any large edge discrepancy rejects the hole.
        edge=np.ones(sg.shape,bool);edge[1:-1,1:-1]=False
        if np.min(sg[edge])<200 or np.min(tg[edge])<200 or delta[edge].mean()>3 or np.mean(delta[edge]>25)>.025:continue
        so=(sg<145)&(tg>205)&support;to=(tg<145)&(sg>205)&support
        if min(so.sum(),to.sum())<.035*sg.size:continue
        mask=np.zeros((h,w),np.uint8);mask[sl]=255
        out.append(BubbleInstance(id=f'aligned-large-flat-{len(out)}',polygon=[(x0,y0),(x1,y0),(x1,y1),(x0,y1)],confidence=float(min(s.confidence,t.confidence)),kind='text',mask=mask,meta={
            'backend':'koharu_layout','aligned_hole_candidate_source':'semantic_large_flat_text',
            'translation_evidence':{'passed':True,'reason':'paired_large_flat_paper','pair_score':float(score),'source_novel_ink':int(so.sum()),'target_novel_ink':int(to.sum()),'paper_outside':float(white[~support].mean()),'edge_mean_difference':float(delta[edge].mean()),'outline_padding_px':0,'hole_geometry':'large_flat_text_rectangle'}}))
        used+=area
    return out
