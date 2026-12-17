"""Narrow the adaptive review candidate's write region, preserving native TARGET detail.

This is a review helper, not a publication route. Both segmentation masks and
strong differing-ink evidence remain exact. No model, glyph sharpening, or
synthesis is used. Uncertain pixels hidden by old glyphs are still SOURCE raster.
"""
from __future__ import annotations
import cv2
import numpy as np
from .adaptive_local_transition import build_adaptive_local_raster_candidate, _dilate, _gradient, _rim


def build_texture_preserving_review(source, target, current, source_mask, target_mask,
                                    scope, valid, *, metric_roi):
    base, authority, prior = build_adaptive_local_raster_candidate(
        source,target,current,source_mask,target_mask,scope,valid,metric_roi=metric_roi)
    def reject(reason, **extra):
        return None,None,dict(status=reason,requires_review=True,publication_authorized=False,prior=prior,**extra)
    if base is None:return reject('rejected_adaptive_prerequisite')
    w=authority>0;roi=(metric_roi>0)&(scope>0)&(valid>0)
    S,T=[cv2.cvtColor(x,cv2.COLOR_BGR2GRAY) for x in (source,target)]
    ps=(S<=110)&(T>=220)&roi;pt=(T<=110)&(S>=220)&roi
    # Include strong difference evidence only inside original authority. Any
    # previous changes outside this authority are immutable.
    support=(source_mask>0)|(target_mask>0)|((ps|pt)&w)
    if np.any(support&~w) or np.any(support&_rim(w)) or not np.array_equal(base[support],source[support]):
        return reject('rejected_inexact_protected_support')
    # Background proxy excludes both masks and difference support with a guard,
    # and excludes areas that already differ from TARGET in the current result.
    bg=w&~_dilate(support,2)&np.all(current==target,axis=2)
    if bg.sum()<32:return reject('rejected_insufficient_background_evidence')
    tx,ty=_gradient(target)
    def measure(im):
        g=cv2.cvtColor(im,cv2.COLOR_BGR2GRAY);gx,gy=_gradient(im);err=np.hypot(gx-tx,gy-ty)[bg]
        return dict(source_proxy=float(np.mean(g[ps]<=160)),target_proxy=float(np.mean(g[pt]>=190)),
                    exact_target_bg=int(np.count_nonzero(np.all(im==target,axis=2)&bg)),
                    background_gradient_mean=float(err.mean()),background_gradient_p95=float(np.percentile(err,95)),
                    changed_pixels=int(np.count_nonzero(np.any(im!=current,axis=2))))
    bm=measure(base);trials=[];best=None
    for radius in (1,2,3,4,5,6,7):
        for feather in (2,3):
            core=_dilate(support,radius)&w;write=_dilate(core,feather)&w
            if np.any(support&_rim(write)):continue
            dist=cv2.distanceTransform((~core).astype(np.uint8),cv2.DIST_L2,5)
            a=np.clip(1-dist/(feather+1),0,1);a=a*a*(3-2*a);a[~write|_rim(write)]=0;a[core&~_rim(write)]=1
            out=current.copy();out[write]=np.rint(current[write]*(1-a[write,None])+base[write]*a[write,None]).astype(np.uint8)
            m=measure(out);m.update(method="narrow_support",radius=radius,feather=feather,write_pixels=int(write.sum()),support_exact=bool(np.array_equal(out[support],source[support])),outside_exact=bool(np.array_equal(out[~write],current[~write])),rim_exact=bool(np.array_equal(out[_rim(write)],current[_rim(write)])))
            outer=_dilate(write,2)&~write
            ring=np.max(np.abs(source[outer].astype(np.int16)-target[outer].astype(np.int16)),axis=1)
            m['ring_mean']=float(ring.mean()) if ring.size else None
            m['ring_fraction_gt60']=float(np.mean(ring>60)) if ring.size else None
            m['ring_gate']=bool(ring.size>=32 and not np.any(outer&~((scope>0)&(valid>0))) and ring.mean()<=22 and np.mean(ring>60)<=.15)
            m['eligible']=bool(m['ring_gate'] and m['support_exact'] and m['outside_exact'] and m['rim_exact'] and m['source_proxy']>=bm['source_proxy'] and m['target_proxy']>=bm['target_proxy'] and m['exact_target_bg']>bm['exact_target_bg'] and m['background_gradient_mean']<=bm['background_gradient_mean'] and m['background_gradient_p95']<=bm['background_gradient_p95'])
            trials.append(m)
            if m['eligible']:
                score=(-m['exact_target_bg'],m['background_gradient_mean'],m['write_pixels'])
                if best is None or score<best[0]:best=(score,out,write,m)
    # Alternative: retain the already accepted outer authority, but restore
    # only small interior patches with independently measured local agreement.
    # This does not grant a narrower ring exemption: the original ring stays
    # unchanged and each restored pixel must satisfy the same error cutoffs
    # over its local neighborhood, excluding a 2px protected support guard.
    delta=np.max(np.abs(source.astype(np.int16)-target.astype(np.int16)),axis=2).astype(np.float32)
    for window in (3,5,7):
        local_mean=cv2.blur(delta,(window,window))
        local_fraction=cv2.blur((delta>60).astype(np.float32),(window,window))
        safe=bg&~_rim(w)&(local_mean<=22)&(local_fraction<=.15)
        distance=cv2.distanceTransform(safe.astype(np.uint8),cv2.DIST_L2,5)
        a=np.clip((distance-1)/2,0,1);a=a*a*(3-2*a)
        out=base.copy();restored=a>0
        out[restored]=np.rint(base[restored]*(1-a[restored,None])+target[restored]*a[restored,None]).astype(np.uint8)
        m=measure(out);m.update(method='local_agreement',window=window,write_pixels=int(w.sum()),restored_candidate_pixels=int(restored.sum()),support_exact=bool(np.array_equal(out[support],source[support])),outside_exact=bool(np.array_equal(out[~w],current[~w])),rim_exact=bool(np.array_equal(out[_rim(w)],current[_rim(w)])),ring_mean=prior['selected']['ring_mean'],ring_gate=prior['selected']['ring_gate'],local_agreement_exact=bool(np.all(~restored|safe)))
        m['eligible']=bool(m['ring_gate'] and m['support_exact'] and m['outside_exact'] and m['rim_exact'] and m['local_agreement_exact'] and m['source_proxy']>=bm['source_proxy'] and m['target_proxy']>=bm['target_proxy'] and m['exact_target_bg']>bm['exact_target_bg'] and m['background_gradient_mean']<=bm['background_gradient_mean'] and m['background_gradient_p95']<=bm['background_gradient_p95'])
        trials.append(m)
        if m['eligible']:
            score=(-m['exact_target_bg'],m['background_gradient_mean'],m['write_pixels'])
            if best is None or score<best[0]:best=(score,out,w,m)
    diag=dict(prior=prior,baseline=bm,background_proxy_pixels=int(bg.sum()),protected_pixels=int(support.sum()),trials=trials,requires_review=True,publication_authorized=False)
    if best is None:return None,None,dict(status='rejected_no_safe_texture_candidate',**diag)
    _,out,write,m=best
    return out,write.astype(np.uint8)*255,dict(status='review_candidate',selected=m,**diag)
