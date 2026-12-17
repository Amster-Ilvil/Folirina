"""Paired large flat-paper glyph recovery. No bounding-box paste or inpainting.

Independent geometric/background proof for detected large text blocks. It is
not used for textured, colored, dark, edge-touching or already edited areas.
"""
from __future__ import annotations
import cv2
import numpy as np


def recover_large_flat_text(source, target, rendered, registration, source_evidence, target_evidence):
    out=rendered.copy(); h,w=target.shape[:2]; result=np.zeros((h,w),np.uint8)
    report={'policy':'paired_large_flat_text_v1','applied':0,'pixels':0,'regions':[]}
    if (not source_evidence or not target_evidence or not source_evidence.available
            or not target_evidence.available or registration.confidence<.84
            or registration.reprojection_error>1.5):
        return out,result,report
    H=np.asarray(registration.matrix,np.float64)
    if H.shape==(2,3):H=np.vstack([H,[0,0,1]])
    if H.shape!=(3,3) or not np.isfinite(H).all() or abs(np.linalg.det(H))<1e-12:return out,result,report
    aligned=cv2.warpPerspective(source,H,(w,h),flags=cv2.INTER_LINEAR,borderValue=(255,)*3)
    valid=cv2.warpPerspective(np.full(source.shape[:2],255,np.uint8),H,(w,h),flags=cv2.INTER_NEAREST)
    def bounds(row,transform=None):
        x,y,X,Y=map(float,row.box)
        if transform is not None:
            points=cv2.perspectiveTransform(np.float32([[[x,y],[X,y],[X,Y],[x,Y]]]),transform)[0]
            x,y=points.min(0);X,Y=points.max(0)
        return x,y,X,Y
    pairs=[]
    for sr in source_evidence.by_label('text'):
        if sr.confidence<.25 or getattr(sr,'mask',None) is None or sr.mask.shape!=source.shape[:2]:continue
        x,y,X,Y=bounds(sr,H);sa=(X-x)*(Y-y)
        if sa<=0:continue
        for tr in target_evidence.by_label('text'):
            if tr.confidence<.25 or getattr(tr,'mask',None) is None or tr.mask.shape!=(h,w):continue
            u,v,U,V=bounds(tr);ta=(U-u)*(V-v)
            if ta<=0 or not .045*h*w<=max(sa,ta)<=.14*h*w:continue
            overlap=max(0,min(X,U)-max(x,u))*max(0,min(Y,V)-max(y,v))/min(sa,ta)
            ratio=sa/ta
            if overlap<.85 or not .65<=ratio<=1.55:continue
            score=overlap*min(ratio,1/ratio)
            pairs.append((score,sr,tr,(x,y,X,Y),(u,v,U,V)))
    for score,sr,tr,(x,y,X,Y),(u,v,U,V) in sorted(pairs,key=lambda q:q[0],reverse=True):
        x0=int(np.floor(min(x,u)))-3;y0=int(np.floor(min(y,v)))-3;x1=int(np.ceil(max(X,U)))+3;y1=int(np.ceil(max(Y,V)))+3
        if x0<4 or y0<4 or x1>w-4 or y1>h-4 or min(x1-x0,y1-y0)<25:continue
        sl=np.s_[y0:y1,x0:x1]; S=aligned[sl];T=target[sl];F=out[sl]
        if not np.all(valid[sl]) or np.any(result[sl]):continue
        changed=np.max(np.abs(F.astype(np.int16)-T.astype(np.int16)),axis=2)>7
        if changed.mean()>.05:continue
        if max(np.percentile(cv2.cvtColor(S,cv2.COLOR_BGR2HSV)[...,1],95),np.percentile(cv2.cvtColor(T,cv2.COLOR_BGR2HSV)[...,1],95))>18:continue
        sg=cv2.cvtColor(S,cv2.COLOR_BGR2GRAY).astype(np.int16);tg=cv2.cvtColor(T,cv2.COLOR_BGR2GRAY).astype(np.int16);delta=np.abs(sg-tg)
        sm=cv2.warpPerspective((sr.mask>0).astype(np.uint8),H,(w,h),flags=cv2.INTER_NEAREST)[sl];tm=(tr.mask[sl]>0).astype(np.uint8)
        if not sm.any() or not tm.any():continue
        support=cv2.dilate(sm|tm,np.ones((7,7),np.uint8))>0
        if not .15<=support.mean()<=.77:continue
        ring=np.ones(sg.shape,bool);ring[6:-6,6:-6]=False
        white=(sg>=225)&(tg>=225)
        if white.mean()<.52 or white[~support].mean()<.95 or white[ring].mean()<.90 or delta[~support].mean()>8 or delta[ring].mean()>12:continue
        # An actual change in both scripts must be supported, not just scan noise.
        src_only=(sg<145)&(tg>205)&support;dst_only=(tg<145)&(sg>205)&support
        if min(src_only.sum(),dst_only.sum())<.035*sg.size:continue
        # Independently complete connected dark strokes, then combine both
        # scripts. Reject huge regions (frames, line art, dark fills).
        selected=np.zeros(sg.shape,np.uint8)
        for gray in (sg,tg):
            n,labels,stats,_=cv2.connectedComponentsWithStats((gray<210).astype(np.uint8),8)
            for i in range(1,n):
                size=int(stats[i,cv2.CC_STAT_AREA]);ww=int(stats[i,cv2.CC_STAT_WIDTH]);hh=int(stats[i,cv2.CC_STAT_HEIGHT])
                if not 2<=size<=.04*sg.size or max(ww,hh)>.45*max(sg.shape):continue
                comp=labels==i
                if support[comp].mean()>=.30:selected[comp]=1
        selected=cv2.dilate(selected,np.ones((3,3),np.uint8))>0
        # Small detached punctuation may be absent from BOTH coarse masks.
        # On independently proven flat paper only, complete compact high-
        # contrast components if the opposite raster is uniformly blank.
        # This is not permitted on gray or textured art, nor near a border.
        detached=np.zeros(sg.shape,np.uint8)
        for ink,blank in ((sg,tg),(tg,sg)):
            n,labels,stats,_=cv2.connectedComponentsWithStats((ink<175).astype(np.uint8),8)
            for i in range(1,n):
                xx,yy,ww,hh,size=map(int,stats[i])
                if not 3<=size<=250 or max(ww,hh)>32 or xx<7 or yy<7 or xx+ww>ink.shape[1]-7 or yy+hh>ink.shape[0]-7:continue
                comp=labels==i
                if selected[comp].mean()>=.90 or ink[comp].min()>145:continue
                near=cv2.dilate(comp.astype(np.uint8),np.ones((5,5),np.uint8))>0
                if np.mean(blank[near]>=235)<.97 or np.mean((blank[comp]-ink[comp])>40)<.90:continue
                detached[near]=1
        selected |= detached>0
        write=selected&(delta>7)&~changed
        # Strong final-pixel evidence for both old/new ink coverage, and
        # exact protection of every pixel not in the accepted glyph stencil.
        if min(np.mean(write[src_only]),np.mean(write[dst_only]))<.90 or not .05<=write.mean()<=.55:continue
        out[sl][write]=S[write];result[sl][write]=255
        report['regions'].append({'bbox':[x0,y0,x1,y1],'pixels':int(write.sum()),'pair_score':float(score),'background':'proven_flat_paper_large','paper_outside':float(white[~support].mean()),'ring_error':float(delta[ring].mean()),'source_only_coverage':float(write[src_only].mean()),'target_only_coverage':float(write[dst_only].mean()),'source_id':(sr.meta or {}).get('item_index'),'target_id':(tr.meta or {}).get('item_index')})
        report['applied']+=1
    report['pixels']=int(np.count_nonzero(result));return out,result,report
