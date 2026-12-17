"""Review-only bounded adaptive seam; never grants publication authority."""
from __future__ import annotations
import cv2
import numpy as np
from .local_raster_candidate import build_local_raster_candidate


def _dilate(m, radius):
    return cv2.dilate(m.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(2*radius+1,)*2))>0


def _rim(write):
    return write & ~(cv2.erode(write.astype(np.uint8), np.ones((3,3), np.uint8))>0)


def _gradient(im):
    gray=cv2.cvtColor(im,cv2.COLOR_BGR2GRAY).astype(np.float32)
    return (cv2.Sobel(gray,cv2.CV_32F,1,0,ksize=3)/8,
            cv2.Sobel(gray,cv2.CV_32F,0,1,ksize=3)/8)


def build_adaptive_local_raster_candidate(source, target, current, source_mask,
                                          target_mask, scope, valid, *, metric_roi):
    """Keep the original 9px exact core, reduce only feather width if necessary.

    Candidate must fit the original 9+3px authority, retain both difference-ink
    proxies, pass the unchanged raw reference ring gate, return the entire
    8-connected outer rim to current, and reduce both gradient error statistics
    over the SAME fixed comparison band. Metrics are review aids, not OCR or
    a substitute for publication approval. A failed search returns no candidate.
    """
    base, base_mask, bd=build_local_raster_candidate(source,target,current,source_mask,target_mask,scope,valid,radius=9,feather=3)
    if base is None:
        return None,None,{**bd,'publication_authorized':False,'requires_review':True}
    if metric_roi.shape!=target.shape[:2] or metric_roi.ndim!=2:
        raise ValueError('metric ROI must share raster shape')
    roi=(metric_roi>0)&(scope>0)&(valid>0)
    core=_dilate((source_mask>0)|(target_mask>0),9)
    fixed=base_mask>0
    # Fixed band for all candidates, including adjacent external pixels.
    compare=_dilate(fixed,1)&~cv2.erode(core.astype(np.uint8),np.ones((3,3),np.uint8)).astype(bool)
    S,T=[cv2.cvtColor(im,cv2.COLOR_BGR2GRAY) for im in (source,target)]
    ink_s=(S<=110)&(T>=220)&roi;ink_t=(T<=110)&(S>=220)&roi
    if not (ink_s.any() and ink_t.any() and compare.any()):
        return None,None,{'status':'rejected_no_metric_evidence','requires_review':True,'publication_authorized':False}
    tx,ty=_gradient(target)
    def metric(im):
        g=cv2.cvtColor(im,cv2.COLOR_BGR2GRAY);gx,gy=_gradient(im);error=np.hypot(gx-tx,gy-ty)[compare]
        return {'source_ink_proxy':float(np.mean(g[ink_s]<=160)), 'target_removed_proxy':float(np.mean(g[ink_t]>=190)), 'fixed_band_gradient_mean':float(error.mean()),'fixed_band_gradient_p95':float(np.percentile(error,95))}
    bm=metric(base); trials=[]; winner=None
    for feather in (3,2):
        _,mask,d=build_local_raster_candidate(source,target,current,source_mask,target_mask,scope,valid,radius=9,feather=feather)
        if mask is None:continue
        write=mask>0;rim=_rim(write)
        if np.any(write&~fixed) or np.any(core&rim) or np.any(core&~write):continue
        ds=cv2.distanceTransform((~core).astype(np.uint8),cv2.DIST_L2,5)
        de=np.maximum(cv2.distanceTransform(write.astype(np.uint8),cv2.DIST_L2,5)-1,0)
        a=np.divide(de,de+ds,out=np.zeros_like(de),where=de+ds>0);a=a*a*(3-2*a);a[core]=1;a[~write|rim]=0
        result=current.copy();result[write]=np.rint(source[write]*a[write,None]+current[write]*(1-a[write,None])).astype(np.uint8)
        m=metric(result);m.update(feather=feather,ring_mean=d['boundary_mean_bgr_error'],ring_gate=d['existing_ring_gate_pass'],write_pixels=int(write.sum()),outer_rim_exact=bool(np.array_equal(result[rim],current[rim])),core_exact=bool(np.array_equal(result[core],source[core])),outside_exact=bool(np.array_equal(result[~write],current[~write])))
        ok=(m['ring_gate'] and m['outer_rim_exact'] and m['core_exact'] and m['outside_exact'] and m['source_ink_proxy']>=bm['source_ink_proxy'] and m['target_removed_proxy']>=bm['target_removed_proxy'] and m['fixed_band_gradient_mean']<=bm['fixed_band_gradient_mean'] and m['fixed_band_gradient_p95']<=bm['fixed_band_gradient_p95'] and (m['fixed_band_gradient_mean']<bm['fixed_band_gradient_mean'] or m['fixed_band_gradient_p95']<bm['fixed_band_gradient_p95']))
        m['eligible']=bool(ok);trials.append(m)
        if ok:
            score=(m['fixed_band_gradient_mean'],m['fixed_band_gradient_p95'],m['write_pixels'])
            if winner is None or score<winner[0]:winner=(score,result,mask,m)
    diag={'status':'review_candidate' if winner else 'rejected_no_safe_transition','requires_review':True,'publication_authorized':False,'baseline':{**bm,'ring_mean':bd['boundary_mean_bgr_error'],'write_pixels':bd['write_pixels']},'trials':trials,'metric_pixels':int(compare.sum()),'source_proxy_pixels':int(ink_s.sum()),'target_proxy_pixels':int(ink_t.sum())}
    if winner is None:return None,None,diag
    _,out,mask,m=winner;diag['selected']=m;return out,mask,diag
