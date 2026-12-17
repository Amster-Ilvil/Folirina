"""Opt-in bounded mask-coverage review; never authorizes publishing.

Explore a small fixed radius ladder inside an already approved scope. No
fabricated missing model masks, no relaxation of the existing ring gate.
"""
from __future__ import annotations
import cv2
import numpy as np
from .local_raster_candidate import build_local_raster_candidate
from .text_priority_review import prepare


def prepare_coverage_candidate(source,target,current,sm,tm,scope,valid,roi,foreign,*,radii=(9,10,11,12)):
    shape=target.shape[:2]
    if any(a.shape!=shape or a.ndim!=2 for a in (sm,tm,scope,valid,roi,foreign)):
        raise ValueError('invalid coverage mask shape')
    if tuple(radii)!=tuple(sorted(set(radii))) or not radii or radii[0]!=9 or radii[-1]>12:
        raise ValueError('fixed bounded radius ladder required')
    traces=[]; best=None
    for radius in radii:
        baseline,w,diag=build_local_raster_candidate(source,target,current,sm,tm,scope,valid,radius=radius,feather=3)
        rec={'radius':radius,**diag};traces.append(rec)
        if baseline is None or not diag['existing_ring_gate_pass'] or np.any((w>0)&(foreign>0)):
            if baseline is not None:rec['status']='rejected_other_text_overlap' if np.any((w>0)&(foreign>0)) else 'rejected_existing_ring_gate'
            if radius==9:break  # never use radius selection to evade baseline rejection
            continue
        try:
            review,request,m,receipt=prepare(source,target,current,baseline,sm,tm,w,roi,allow_partial=True)
        except ValueError as e:
            rec.update(status='rejected_prepare',reason=str(e))
            if radius==9:break
            continue
        pending=m['pending_cn']|m['pending_jp']; rec.update(pending=int(pending.sum()),cn=receipt['cn_proxy_dark'],jp=receipt['jp_proxy_cleared'])
        # The first approved candidate is the fixed comparison reference.
        # Never give up a previously protected/cleared pixel or overwrite a
        # foreign region; allow a strict reduction in pending pixels only.
        if best is not None:
            _,_,old,oldreceipt=best
            if (np.any(pending&~(old['pending_cn']|old['pending_jp'])) or
                rec['pending']>=int((old['pending_cn']|old['pending_jp']).sum()) or
                np.any(old['lock']&~m['lock']) or np.any(old['clear']&~m['clear']) or
                rec['cn']<oldreceipt['cn_proxy_dark'] or rec['jp']<oldreceipt['jp_proxy_cleared']):
                rec['status']='rejected_no_monotone_coverage_gain';continue
        best=(review,request,m,receipt);rec['selected']=True
        if not pending.any():break
    return best,{'attempts':traces,'selected_radius':next((r['radius'] for r in reversed(traces) if r.get('selected')),None),'publication_authorized':False}
