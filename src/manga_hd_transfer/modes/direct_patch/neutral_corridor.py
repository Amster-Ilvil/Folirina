"""Recover missed lettering on verified neutral paper in monochrome-to-colour pairs.

Use bounded detector boxes only as a corridor and actual connected glyphs as
write authority. Reject frame/art components and coloured neighbourhoods.
"""
from __future__ import annotations
import cv2
import numpy as np
from ...colour_master_guard import is_mono_to_colour
from .local_glyph_recovery import _box

def _components(gray,seed,box,protected):
    h,w=gray.shape;out=np.zeros((h,w),np.uint8)
    n,l,stats,_=cv2.connectedComponentsWithStats((gray<205).astype(np.uint8),8)
    x0,y0,x1,y1=box
    for i in range(1,n):
        x,y,ww,hh,a=map(int,stats[i]);c=l==i
        if a<2 or a>.07*gray.size or max(ww,hh)>.5*max(gray.shape) or x<1 or y<1 or x+ww>=w or y+hh>=h:continue
        if protected[c].any():continue
        # Detached punctuation is allowed only within the independently detected
        # box, on a strictly white neighbourhood; no broad contour expansion.
        ring=(cv2.dilate(c.astype(np.uint8),np.ones((5,5),np.uint8))>0)&~c
        overlap=float(seed[c].mean())
        center=(x+ww/2,y+hh/2)
        if overlap<.20:
            if not (x0<=center[0]<=x1 and y0<=center[1]<=y1 and a<=800 and np.mean(gray[ring]>=220)>=.80):continue
        out[c]=1
    return out

def recover_neutral_corridors(source,target,rendered,registration,source_evidence,target_evidence):
    h,w=target.shape[:2];out=rendered.copy();mask=np.zeros((h,w),np.uint8);diag={'policy':'bounded_neutral_paper_glyph_corridor_v1','applied':0,'regions':[],'pixels':0}
    if not is_mono_to_colour(source,target) or not source_evidence or not target_evidence or not source_evidence.available or not target_evidence.available or registration.confidence<.86 or registration.reprojection_error>1.5:return out,mask,diag
    H=np.asarray(registration.matrix,np.float64)
    if H.shape==(2,3):H=np.vstack((H,[0,0,1]))
    if H.shape!=(3,3) or not np.isfinite(H).all() or abs(np.linalg.det(H))<1e-12:return out,mask,diag
    A=cv2.warpPerspective(source,H,(w,h),flags=cv2.INTER_LINEAR,borderValue=(255,)*3)
    valid=cv2.warpPerspective(np.full(source.shape[:2],255,np.uint8),H,(w,h),flags=cv2.INTER_NEAREST)
    pairs=[]
    for s in source_evidence.by_label('text'):
        if s.confidence<.65 or s.mask is None or s.mask.shape!=source.shape[:2]:continue
        x,y,X,Y=_box(s,H);sa=(X-x)*(Y-y)
        if sa<=0:continue
        for t in target_evidence.by_label('text'):
            if t.confidence<.65 or t.mask is None or t.mask.shape!=target.shape[:2]:continue
            a,b,C,D=_box(t);ta=(C-a)*(D-b)
            if ta<=0:continue
            ov=max(0,min(X,C)-max(x,a))*max(0,min(Y,D)-max(y,b))/min(sa,ta);ratio=sa/ta
            if ov>=.82 and .40<=ratio<=2.5:pairs.append((ov*min(ratio,1/ratio),s,t,(x,y,X,Y),(a,b,C,D)))
    used_s=set();used_t=set()
    for score,s,t,sb,tb in sorted(pairs,key=lambda q:q[0],reverse=True):
        if id(s) in used_s or id(t) in used_t:continue
        used_s.add(id(s));used_t.add(id(t))
        x,y,X,Y=sb;a,b,C,D=tb
        x0=int(np.floor(min(x,a)))-8;y0=int(np.floor(min(y,b)))-8;x1=int(np.ceil(max(X,C)))+8;y1=int(np.ceil(max(Y,D)))+8
        if min(x0,y0)<5 or x1>w-5 or y1>h-5 or min(x1-x0,y1-y0)<20 or (x1-x0)*(y1-y0)>.04*w*h:continue
        sl=np.s_[y0:y1,x0:x1];S,T,F=A[sl],target[sl],out[sl]
        if not np.all(valid[sl]) or np.any(mask[sl]):continue
        sg,tg,fg=[cv2.cvtColor(i,cv2.COLOR_BGR2GRAY).astype(np.int16) for i in (S,T,F)]
        delta=np.abs(sg-tg);chroma=np.ptp(T,axis=2)
        protected=cv2.dilate((chroma>=18).astype(np.uint8),np.ones((5,5),np.uint8))>0
        if (chroma>=18).mean()>.04 or np.median(sg)<245 or np.median(tg)<248 or np.mean((sg>=220)&(tg>=235))<.58:continue
        sm=cv2.warpPerspective((s.mask>0).astype(np.uint8),H,(w,h),flags=cv2.INTER_NEAREST)[sl];tm=(t.mask[sl]>0).astype(np.uint8)
        sem=cv2.dilate(sm|tm,np.ones((9,9),np.uint8))>0
        u=(sg<135)&(tg>220)&sem;v=(tg<135)&(sg>220)&sem
        if min(u.sum(),v.sum())<max(70,.025*sg.size):continue
        before_src=float((np.abs(fg[u]-sg[u])<=np.abs(fg[u]-tg[u])).mean());before_dst=float((np.abs(fg[v]-sg[v])<np.abs(fg[v]-tg[v])).mean())
        if min(before_src,before_dst)>=.65:continue
        ss=(x-x0,y-y0,X-x0,Y-y0);ts=(a-x0,b-y0,C-x0,D-y0)
        sc=_components(sg,sm,ss,protected);tc=_components(tg,tm,ts,protected)
        support=cv2.dilate(sc|tc,np.ones((3,3),np.uint8))>0
        ring=(cv2.dilate(support.astype(np.uint8),np.ones((7,7),np.uint8))>0)&~support
        if not np.any(ring) or not .08<=support.mean()<=.65:continue
        paper=(sg>=220)&(tg>=235)
        if paper[ring].mean()<.94 or delta[ring].mean()>10 or paper[~support].mean()<.86 or delta[~support].mean()>12 or protected[support].any():continue
        write=support&~protected
        if min(write[u].mean(),write[v].mean())<.94:continue
        candidate=S.copy();candidate[sg>=245]=255
        new=F.copy();new[write]=candidate[write];ng=cv2.cvtColor(new,cv2.COLOR_BGR2GRAY).astype(np.int16)
        after_src=float((np.abs(ng[u]-sg[u])<=np.abs(ng[u]-tg[u])).mean());after_dst=float((np.abs(ng[v]-sg[v])<np.abs(ng[v]-tg[v])).mean())
        if min(after_src,after_dst)<.94 or after_src+1e-9<before_src or after_dst+1e-9<before_dst:continue
        use=write&np.any(new!=F,axis=2)
        if not use.any():continue
        out[sl][use]=new[use];mask[sl][use]=255
        diag['regions'].append({'bbox':[x0,y0,x1,y1],'pixels':int(use.sum()),'score':float(score),'source_before':before_src,'target_before':before_dst,'source_after':after_src,'target_after':after_dst,'paper_ring':float(paper[ring].mean()),'ring_error':float(delta[ring].mean())});diag['applied']+=1
    diag['pixels']=int((mask>0).sum());return out,mask,diag
