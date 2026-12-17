"""Opt-in Direct text-priority review at the final composition boundary.

A distinct review output: preserve prior QA, require exact paired evidence,
reject conflicting regions, never invoke recognition or claim publication.
"""
from __future__ import annotations
import cv2
import numpy as np
from ...koharu_mask_codec import decode_mask
from .component_review import component_review
from .adaptive_local_transition import build_adaptive_local_raster_candidate
from .text_priority_review import prepare
from .review_conflicts import ReviewRegion, inspect_page_reviews


def recover_page(source,target,current,registration,source_evidence,target_evidence,records):
    h,w=target.shape[:2]; out=current.copy(); changed=np.zeros((h,w),np.uint8)
    report={'status':'review_only','regions':[],'applied':0,'publication_authorized':False}
    if (source_evidence is None or target_evidence is None or not source_evidence.available or not target_evidence.available or registration.confidence<.90 or registration.reprojection_error>1.5):
        report['reason']='insufficient_layout_or_registration';return out,changed,report
    H=np.asarray(registration.matrix,dtype=np.float64)
    if H.shape==(2,3):H=np.vstack((H,[0,0,1]))
    if H.shape!=(3,3) or not np.isfinite(H).all() or abs(np.linalg.det(H))<1e-12:
        report['reason']='invalid_registration';return out,changed,report
    a=cv2.warpPerspective(source,H,(w,h),borderValue=(255,255,255));valid=cv2.warpPerspective(np.full(source.shape[:2],255,np.uint8),H,(w,h),flags=cv2.INTER_NEAREST)
    decoded=[]
    for ev,im,warp in ((source_evidence,source,True),(target_evidence,target,False)):
        masks=[]
        for item in ev.by_label('text','sfx'):
            payload=item.meta.get('foreground_mask')
            if not payload:continue
            m=decode_mask(payload,im.shape[:2]);m=cv2.warpPerspective(m,H,(w,h),flags=cv2.INTER_NEAREST) if warp else m
            if np.any(m):masks.append((m,item.label,float(item.confidence)))
        decoded.append(masks)
    S,T,F=[cv2.cvtColor(im,cv2.COLOR_BGR2GRAY) for im in (a,target,current)]
    entries=[];ids=set()
    for rec in records:
        rid=str(rec.target_bubble_id);row={'id':rid,'status':'skipped'};report['regions'].append(row)
        if rid in ids:row['reason']='duplicate_id';continue
        ids.add(rid)
        x,y,X,Y=map(int,rec.target_bbox)
        if not (0<=x<X<=w and 0<=y<Y<=h):row['reason']='invalid_bbox';continue
        # Only investigate a known failed ink proxy; leave clean regions intact.
        roi=np.zeros((h,w),np.uint8);roi[y:Y,x:X]=255
        cn=(S<=110)&(T>=220)&(roi>0);jp=(T<=110)&(S>=220)&(roi>0)
        before_cn=cn&(F<=160);before_jp=jp&(F>=190)
        if min(int(cn.sum()),int(jp.sum()))<10 or (np.array_equal(cn,before_cn) and np.array_equal(jp,before_jp)):
            row['reason']='no_strong_bilateral_residual';continue
        masks=[];foreign=np.zeros((h,w),np.uint8); conf=[]
        for group in decoded:
            m=np.zeros((h,w),np.uint8);scores=[];owned=[];others=[]
            for v,label,c in group:
                if label=='text' and np.count_nonzero(v[y:Y,x:X])/np.count_nonzero(v)>=.55:
                    m|=v;scores.append(c);owned.append(v)
                else:others.append((v,label))
            # RF-DETR may classify an identical foreground as text AND SFX.
            # Discard only exact duplicate masks, never a partial overlap.
            for v,label in others:
                if label=='sfx' and any(np.array_equal(v,q) for q in owned):
                    row['exact_duplicate_sfx']=row.get('exact_duplicate_sfx',0)+1
                else:foreign|=v
            masks.append(m);conf.append(min(scores,default=0.))
        sm,tm=masks;support=sm|tm
        if not sm.any() or not tm.any():row['reason']='missing_bilateral_mask';continue
        sx,sy,sw,sh=cv2.boundingRect(support);scope=np.zeros((h,w),np.uint8)
        scope[max(0,min(y,sy)-16):min(h,max(Y,sy+sh)+16),max(0,min(x,sx)-16):min(w,max(X,sx+sw)+16)]=255
        result,_,trace=component_review(a,target,current,sm,tm,scope,valid,roi,foreign)
        if result is None:
            attempts=trace.get('base',{}).get('attempts',[])
            row['first_attempt']=attempts[0].get('status') if attempts else None
            # Only retry a ring rejection using the already validated narrower
            # transition. Same numeric gate, strictly smaller write mask,
            # independently checked foreground and no foreign overlap.
            if row['first_attempt']=='rejected_existing_ring_gate':
                baseline,wm,ad=build_adaptive_local_raster_candidate(a,target,current,sm,tm,scope,valid,metric_roi=roi)
                if baseline is not None and not np.any((wm>0)&(foreign>0)):
                    try:result=prepare(a,target,current,baseline,sm,tm,wm,roi,allow_partial=True)
                    except ValueError:result=None
                    if result is not None:row['adaptive_ring_gate']=ad['selected']['ring_mean']
        if result is None:row['reason']='candidate_safety_rejected';continue
        candidate,_,m,d=result;G=cv2.cvtColor(candidate,cv2.COLOR_BGR2GRAY)
        if (np.any(before_cn&(G>160)) or np.any(before_jp&(G<190)) or d['locked_changed'] or d['outside_changed'] or d['cn_proxy_dark']+d['jp_proxy_cleared']<=int(before_cn.sum()+before_jp.sum())):
            row['reason']='no_monotone_gain';continue
        bx,by,bw,bh=cv2.boundingRect(m['write'].astype(np.uint8));sl=np.s_[by:by+bh,bx:bx+bw]
        region=ReviewRegion(rid,(bx,by,bx+bw,by+bh),current[sl].copy(),candidate[sl].copy(),{k:m[k][sl].copy() for k in ('write','lock','clear','editable')})
        row.update(status='candidate',bbox=list(region.bbox),confidence=conf,cn_before=int(before_cn.sum()),jp_before=int(before_jp.sum()),**{k:d[k] for k in ('cn_proxy_total','jp_proxy_total','cn_proxy_dark','jp_proxy_cleared','locked_changed','outside_changed')},pending=int((m['pending_cn']|m['pending_jp']).sum()))
        entries.append((region,row))
    conflicts=inspect_page_reviews(current,[r for r,_ in entries]);report['conflicts']=conflicts
    blocked={i for c in conflicts['conflicts'] for i in c['regions']}
    for r,row in entries:
        if r.region_id in blocked:row['status']='conflict_rejected';continue
        x,y,X,Y=r.bbox;sl=np.s_[y:Y,x:X];mask=r.masks['write'];out[sl][mask]=r.review[mask];changed[sl][mask]=255;row['status']='review_applied';report['applied']+=1
    from .sfx_page_recovery import recover_sfx
    out, sfx_write, sfx_rows, sfx_conflicts = recover_sfx(a,target,out,valid,decoded,changed)
    changed |= sfx_write
    report['regions'].extend(sfx_rows)
    report['sfx_conflicts']=sfx_conflicts
    report['applied'] += sum(row['status']=='review_applied' for row in sfx_rows)
    report['changed_pixels']=int(np.count_nonzero(np.any(out!=current,axis=2)))
    assert np.array_equal(out[changed==0],current[changed==0])
    return out,changed,report
