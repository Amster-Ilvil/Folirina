"""Review-only connected-component completion for residual Japanese ink.

Design references: manga-image-translator complete_mask (component-to-text
association), EasyOCR CRAFT getDetBoxes_core (seeded components and size
filtering). Independent implementation for paired rasters; no borrowed code.
"""
from __future__ import annotations
import cv2
import numpy as np
from .coverage_review import prepare_coverage_candidate


def component_review(source,target,current,sm,tm,scope,valid,roi,foreign):
    args=(source,target,current,sm,tm,scope,valid,roi,foreign)
    old,trace=prepare_coverage_candidate(*args)
    report={'base':trace,'selected':False,'publication_authorized':False,'components':[]}
    if old is None: return old,tm,report
    oldout,_,om,od=old
    S,T=[cv2.cvtColor(a,cv2.COLOR_BGR2GRAY) for a in (source,target)]
    F=cv2.cvtColor(oldout,cv2.COLOR_BGR2GRAY)
    missing=om['jp_proxy']&(F<190)
    if not missing.any():return old,tm,report
    # Weak ink support must connect to a strong residual, be near an existing
    # model seed, and fit wholly in the existing scope with the same write rim.
    legal=(scope>0)&(valid>0)&~(foreign>0)
    margin=cv2.erode(legal.astype(np.uint8),cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(29,29)),borderType=cv2.BORDER_CONSTANT,borderValue=0)>0
    near=cv2.distanceTransform((tm==0).astype(np.uint8),cv2.DIST_L2,5)<=24
    # No assumption that dark pixels alone are letters. Only paired dark-JP /
    # bright-CN evidence is eligible, and only for existing bilateral regions.
    weak=(T<=140)&(S>=195)&(roi>0)
    n,labels,stats,_=cv2.connectedComponentsWithStats(weak.astype(np.uint8),connectivity=8)
    proposed=tm.copy()
    for k in range(1,n):
        area=int(stats[k,cv2.CC_STAT_AREA]);x,y,w,h=map(int,stats[k,:4]);sel=np.s_[y:y+h,x:x+w];part=labels[sel]==k
        missed=int((part&missing[sel]).sum())
        if not missed:continue
        good=3<=area<=4096 and missed>=3 and bool(np.all(margin[sel][part])) and bool(np.all(near[sel][part]))
        report['components'].append({'bbox':[x,y,x+w,y+h],'area':area,'missed':missed,'eligible':good})
        if good:proposed[sel][part]=255
    if np.array_equal(proposed,tm):return old,tm,report
    new,nt=prepare_coverage_candidate(source,target,current,sm,proposed,scope,valid,roi,foreign)
    report['trial']=nt
    if new is None:return old,tm,report
    out,_,m,d=new;G=cv2.cvtColor(out,cv2.COLOR_BGR2GRAY)
    # Exact coordinate-level monotonicity. No old good pixel may regress.
    if (np.any(om['lock']&~m['lock']) or np.any(om['clear']&~m['clear']) or
        np.any(om['jp_proxy']&(F>=190)&(G<190)) or np.any(om['cn_proxy']&(F<=160)&(G>160)) or
        np.any((m['pending_cn']|m['pending_jp'])&~(om['pending_cn']|om['pending_jp'])) or
        d['jp_proxy_cleared']<=od['jp_proxy_cleared'] or d['locked_changed'] or d['outside_changed']):return old,tm,report
    report['selected']=True
    report['gain']=d['jp_proxy_cleared']-od['jp_proxy_cleared']
    return new,proposed,report
