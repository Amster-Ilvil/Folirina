"""Direct-only review for previously unplanned, spatially paired SFX.

Use actual foreground masks, never OCR, and the existing raster/seam gates.
Repeated detections may contribute only contained, overlapping components;
unrelated components remain foreign, including low-confidence detections.
"""
from __future__ import annotations
import cv2
import numpy as np
from .local_raster_candidate import build_local_raster_candidate
from .adaptive_local_transition import build_adaptive_local_raster_candidate
from .text_priority_review import prepare
from .review_conflicts import ReviewRegion, inspect_page_reviews


def _box_overlap(a,b):
    x,y,w,h=a; X,Y,W,H=b
    i=max(0,min(x+w,X+W)-max(x,X))*max(0,min(y+h,Y+H)-max(y,Y))
    return i/min(w*h,W*H),i/max(w*h,W*H)


def _deduplicate(group):
    out=[]
    for mask,label,conf in sorted(group,key=lambda q:-q[2]):
        m=mask>0
        if not m.any():continue
        match=next((i for i,r in enumerate(out) if np.array_equal(m,r[0])),None)
        if match is not None:
            old=out[match];out[match]=(old[0],old[1] or label=='sfx',old[2],old[3]);continue
        out.append((m,label=='sfx',conf,cv2.boundingRect(m.astype(np.uint8))))
    return out


def _same_seed(a,b):
    small,large=_box_overlap(a[3],b[3]);sa=int(a[0].sum());sb=int(b[0].sum())
    return (small>=.85 and large>=.55 and min(sa,sb)>=.50*max(sa,sb)
            and int((a[0]&b[0]).sum())>=.85*min(sa,sb))


def _owned_and_foreign(group,idx):
    seed=group[idx][0];owned=seed.copy();foreign=np.zeros_like(seed)
    x,y,w,h=group[idx][3];H,W=seed.shape
    # Fixed seed envelope: do not transitively enlarge via duplicate chains.
    box=np.zeros_like(seed);box[max(0,y-8):min(H,y+h+8),max(0,x-8):min(W,x+w+8)]=True
    near=cv2.dilate(seed.astype(np.uint8),cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(11,11)))>0
    for k,(m,_,_,b) in enumerate(group):
        if k==idx:continue
        if not np.any(m&box):
            foreign|=m;continue
        # A giant detection can span multiple words. Classify its connected
        # components independently; do not absorb its whole bounding box.
        n,lab,stats,_=cv2.connectedComponentsWithStats(m.astype(np.uint8),connectivity=8)
        sizes=stats[:,cv2.CC_STAT_AREA];hits=np.bincount(lab[m&seed],minlength=n);close=np.bincount(lab[m&near],minlength=n);inside=np.bincount(lab[m&box],minlength=n)
        same=(hits>=np.maximum(3,sizes*.25))&(close>=sizes*.80)&(inside==sizes);same[0]=False
        owned|=m&same[lab];foreign|=m&~same[lab]
    return owned,foreign&~owned


def recover_sfx(source,target,current,valid,groups,prior_write):
    """Return a review raster and explicit new write authority; not a release."""
    h,w=target.shape[:2];out=current.copy();changed=np.zeros((h,w),np.uint8)
    g=[_deduplicate(q) for q in groups];S,T,F=[cv2.cvtColor(im,cv2.COLOR_BGR2GRAY) for im in (source,target,current)]
    cn=(S<=110)&(T>=220)&(valid>0);jp=(T<=110)&(S>=220)&(valid>0)
    before_cn=cn&(F<=160);before_jp=jp&(F>=190)
    # Both sides must independently provide strong unmet evidence. A relocated
    # or untranslated SFX cannot be paired just because it is nearby.
    pairs=[];rows=[];entries=[]
    source_foreground=np.zeros((h,w),bool)
    for mask,_,_,_ in g[0]:source_foreground|=mask
    exact_source=source_foreground&np.all(current==source,axis=2)
    for i,(sm,is_sfx,c,b) in enumerate(g[0]):
        if c<.35 or int((sm&cn&~before_cn).sum())<20:continue
        for j,(tm,ts,tc,tb) in enumerate(g[1]):
            if tc<.35 or not(is_sfx or ts) or int((tm&jp&~before_jp).sum())<20:continue
            small,large=_box_overlap(b,tb)
            if small<.25 or large<.15:continue
            pairs.append((small*large,i,j))
    # Mutual best, deterministic, and one-to-one. Ambiguous matches abstain.
    # Suppress match competition from near-identical detections only when
    # the higher-confidence seed also independently has a valid pair.
    # Their full masks remain in ownership/conflict analysis below.
    seeds=[]
    for score,i,j in sorted(pairs,key=lambda q:(-g[0][q[1]][2]-g[1][q[2]][2],-q[0],q[1],q[2])):
        if any(_same_seed(g[0][i],g[0][a]) and _same_seed(g[1][j],g[1][b]) for _,a,b in seeds):continue
        seeds.append((score,i,j))
    pairs=seeds
    for score,i,j in sorted(pairs,reverse=True):
        sid=f'sfx-paired-{i:03d}-{j:03d}';row={'id':sid,'status':'skipped','pair_score':float(score)}
        rows.append(row)
        competitors=[s for s,a,b in pairs if (a==i or b==j) and (a,b)!=(i,j)]
        if competitors and max(competitors)>=score*.90:row['reason']='ambiguous_sfx_pair';continue
        sm,sf=_owned_and_foreign(g[0],i);tm,tf=_owned_and_foreign(g[1],j)
        foreign=sf|tf;support=sm|tm;x,y,ww,hh=cv2.boundingRect(support.astype(np.uint8));X=x+ww;Y=y+hh
        # Restrict all pixel operations to a small local rectangle; retain the
        # original full-page area cap rather than accidentally shrinking it.
        if not (ww*hh<=h*w*.20):row['reason']='sfx_bbox_limit';continue
        scope=np.zeros((h,w),np.uint8);scope[max(0,y-16):min(h,Y+16),max(0,x-16):min(w,X+16)]=255
        roi=np.zeros_like(scope);roi[y:Y,x:X]=255
        args=(source,target,current,sm.astype(np.uint8)*255,tm.astype(np.uint8)*255,scope,valid)
        baseline,wm,d=build_local_raster_candidate(*args)
        if baseline is None:row['reason']=d['status'];continue
        if not d['existing_ring_gate_pass']:
            baseline,wm,ad=build_adaptive_local_raster_candidate(*args,metric_roi=roi)
            if baseline is None:row['reason']='sfx_ring_rejected';continue
            row['adaptive_ring_gate']=ad['selected']['ring_mean']
        if np.any((wm>0)&(foreign|(prior_write>0))):row['reason']='sfx_foreign_or_prior_overlap';continue
        try:res=prepare(source,target,current,baseline,args[3],args[4],wm,roi,allow_partial=True)
        except ValueError as e:row['reason']='sfx_prepare:'+str(e);continue
        candidate,_,m,diag=res;G=cv2.cvtColor(candidate,cv2.COLOR_BGR2GRAY)
        gain_cn=int((cn&(G<=160)).sum()-before_cn.sum());gain_jp=int((jp&(G>=190)).sum()-before_jp.sum())
        if (np.any(before_cn&(G>160)) or np.any(before_jp&(G<190)) or np.any(exact_source&np.any(candidate!=source,axis=2)) or gain_cn<=0 or gain_jp<=0 or diag['locked_changed'] or diag['outside_changed']):row['reason']='sfx_no_monotone_gain';continue
        bx,by,bw,bh=cv2.boundingRect(m['write'].astype(np.uint8));sl=np.s_[by:by+bh,bx:bx+bw]
        region=ReviewRegion(sid,(bx,by,bx+bw,by+bh),current[sl].copy(),candidate[sl].copy(),{k:m[k][sl].copy() for k in ('write','lock','clear','editable')})
        row.update(status='candidate',bbox=list(region.bbox),confidence=[g[0][i][2],g[1][j][2]],cn_before=int((cn&before_cn&(roi>0)).sum()),jp_before=int((jp&before_jp&(roi>0)).sum()),**{k:diag[k] for k in ('cn_proxy_total','jp_proxy_total','cn_proxy_dark','jp_proxy_cleared','locked_changed','outside_changed')},pending=int((m['pending_cn']|m['pending_jp']).sum()),sfx_cn_gain=gain_cn,sfx_jp_gain=gain_jp)
        entries.append((region,row))
    conflicts=inspect_page_reviews(current,[r for r,_ in entries]);blocked={i for c in conflicts['conflicts'] for i in c['regions']}
    for r,row in entries:
        if r.region_id in blocked:row['status']='conflict_rejected';continue
        x,y,X,Y=r.bbox;sl=np.s_[y:Y,x:X];m=r.masks['write'];out[sl][m]=r.review[m];changed[sl][m]=255;row['status']='review_applied'
    assert np.array_equal(out[changed==0],current[changed==0])
    return out,changed,rows,conflicts
