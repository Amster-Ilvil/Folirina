"""Independent short white-container proof when punctuation masks changed glyphs.

Never changes a generic threshold. Only a registered bilateral white container,
separately detected short text in both editions, and shift-resistant distinct ink
can overturn the ordinary translation-change veto.
"""
from __future__ import annotations
import cv2
import numpy as np


def short_white_text_proof(aligned,target,mask,reg,se,te,source_shape):
    if not (se and te and se.available and te.available and reg.confidence>=.96 and reg.reprojection_error<=.30 and reg.inlier_ratio>=.95):return None
    h,w=target.shape[:2];H=np.asarray(reg.matrix,np.float64)
    if H.shape!=(3,3) or not np.isfinite(H).all():return None
    m=(mask>0).astype(np.uint8)
    area=int(m.sum());
    if not 120<=area<=.025*h*w:return None
    sg,tg=[cv2.cvtColor(im,cv2.COLOR_BGR2GRAY) for im in (aligned,target)]
    ss,ts=[cv2.cvtColor(im,cv2.COLOR_BGR2HSV)[...,1] for im in (aligned,target)]
    inner=cv2.erode(m,np.ones((5,5),np.uint8))>0
    if not inner.any() or np.mean((sg[inner]>=225)&(tg[inner]>=225))<.65:return None
    if max(np.percentile(ss[inner],99),np.percentile(ts[inner],99))>15:return None
    # Confirm a real matching SOURCE white bubble; a TARGET-only prop or
    # detector false positive may not trigger this path.
    sb=False
    best_iou=0.0
    for row in se.by_label('bubble'):
        if row.confidence<.80 or row.mask is None or row.mask.shape!=source_shape:continue
        warped=cv2.warpPerspective((row.mask>0).astype(np.uint8),H,(w,h),flags=cv2.INTER_NEAREST)>0
        iou=np.count_nonzero(warped&inner)/max(1,np.count_nonzero(warped|inner))
        best_iou=max(best_iou,iou)
        if iou>=.65:sb=True
    if not sb:return None
    def text_rows(e,source=False):
        rows=[]
        for r in e.by_label('text'):
            if r.confidence < (.70 if source else .75) or r.mask is None:continue
            rm=(r.mask>0).astype(np.uint8)
            if source:rm=cv2.warpPerspective(rm,H,(w,h),flags=cv2.INTER_NEAREST)
            if rm.shape!=(h,w) or not rm.any() or np.count_nonzero((rm>0)&inner)/rm.sum()<.90:continue
            rows.append((r,rm))
        return rows
    srows,trows=text_rows(se,True),text_rows(te)
    # Only a single compact group on each side; multi-column/large dialogue
    # retains the original independent renderer and review workflow.
    if len(srows)!=1 or len(trows)!=1:return None
    s,sm=srows[0];t,tm=trows[0]
    union=cv2.dilate(sm|tm,np.ones((7,7),np.uint8))>0
    if np.count_nonzero(union&~inner)>0:return None
    x,y,W,HH=cv2.boundingRect(union.astype(np.uint8));
    if min(W,HH)<12 or W*HH>.006*h*w:return None
    sl=np.s_[y:y+HH,x:x+W];S,T=sg[sl],tg[sl]
    support=union[sl];a=((S<=110)&support).astype(np.uint8);b=((T<=110)&support).astype(np.uint8)
    if min(a.sum(),b.sum())<50:return None
    raw_s=int(np.count_nonzero((S<=110)&(T>=220)&support));raw_t=int(np.count_nonzero((T<=110)&(S>=220)&support))
    if min(raw_s,raw_t)<24:return None
    # A subpixel alignment or stroke-width difference is not a translation.
    # The smallest bidirectional difference across all ±1-pixel registrations
    # must still contain appreciable strongly distinct ink.
    k=cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(3,3));bd=cv2.dilate(b,k)
    novel=[]
    for dy in (-1,0,1):
        for dx in (-1,0,1):
            aa=cv2.warpAffine(a,np.float32([[1,0,dx],[0,1,dy]]),a.shape[::-1],flags=cv2.INTER_NEAREST)
            novel.append(min(np.count_nonzero((aa>0)&(bd==0)),np.count_nonzero((b>0)&(cv2.dilate(aa,k)==0))))
    ordinary=(reg.confidence>=.97 and min(raw_s,raw_t)>=40 and min(novel)>=max(25,.055*min(a.sum(),b.sum())))
    # Original paper/border beyond text must agree. Never repair a different
    # rendition or a texture/crop mismatch using this special-case path.
    paper=inner&~union
    if paper.sum()<100 or np.mean((sg[paper]>=225)&(tg[paper]>=225))<.90:return None
    delta=np.abs(sg[paper].astype(np.int16)-tg[paper].astype(np.int16))
    if delta.mean()>5 or np.mean(delta>25)>.035:return None
    # Tiny printed glyphs have fewer absolute pixels. Require stronger local
    # paper agreement, a compact corridor, and proportionate shift-resistant
    # differences. Only the compact corridor will be revealed by the renderer.
    compact=(not ordinary and reg.reprojection_error<=.22 and best_iou>=.82
             and area<=.004*h*w and 12<=min(W,HH)<=30 and max(W,HH)<=55
             and 50<=min(a.sum(),b.sum())<=180 and max(a.sum(),b.sum())<=220
             and min(raw_s,raw_t)>=24 and min(novel)>=max(14,.12*min(a.sum(),b.sum()))
             and paper.sum()>=1000 and delta.mean()<=2 and np.mean(delta>25)<=.005
             and np.mean((sg[paper]>=225)&(tg[paper]>=225))>=.99)
    if not ordinary and not compact:return None
    return {'passed':True,'reason':'bilateral_compact_white_glyph_difference' if compact else 'bilateral_short_white_glyph_difference','compact_corridor':bool(compact),'container_iou':float(best_iou),'source_distinct_ink':raw_s,'target_distinct_ink':raw_t,'min_shift_resistant_novel_ink':int(min(novel)),'background_mean_difference':float(delta.mean()),'source_text_confidence':float(s.confidence),'target_text_confidence':float(t.confidence),'scope_bbox':[x,y,x+W,y+HH]}
