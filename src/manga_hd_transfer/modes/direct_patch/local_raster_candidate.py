"""Review-only paired raster recovery. No automatic publication or QA mutation.

The exact registered SOURCE is copied over a bounded union of native text
supports. An outer transition may blend only beyond that exact core. This
function does not consume another transfer mode's output, and never guesses
missing segmentation or extends beyond the caller's valid scope.
"""
from __future__ import annotations
import cv2
import numpy as np


def build_local_raster_candidate(source, target, current, source_mask, target_mask,
                                 scope, valid, *, radius=9, feather=3):
    arrays=(source,target,current)
    if any(a.dtype != np.uint8 or a.ndim!=3 or a.shape[2]!=3 or a.shape!=target.shape for a in arrays):
        raise ValueError('BGR uint8 rasters must share shape')
    shape=target.shape[:2]
    if any(m.shape!=shape or m.ndim!=2 for m in (source_mask,target_mask,scope,valid)):
        raise ValueError('all masks must share raster shape')
    if not (1<=radius<=12 and 0<=feather<=4):raise ValueError('radius or feather outside review bounds')
    sm=source_mask>0;tm=target_mask>0;legal=(scope>0)&(valid>0)
    support=sm|tm
    if not sm.any() or not tm.any():return None,None,{'status':'rejected_missing_bilateral_support'}
    def dilate(mask,r):
        if r==0:return mask.copy()
        return cv2.dilate(mask.astype(np.uint8),cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(2*r+1,2*r+1)))>0
    core=dilate(support,radius);write=dilate(core,feather)
    if np.any(write&~legal):return None,None,{'status':'rejected_scope_or_registration_clip'}
    if not np.any(write) or write.sum()>shape[0]*shape[1]*.065:
        return None,None,{'status':'rejected_area_limit'}
    outer=dilate(write,2)&~write
    if outer.sum()<32 or np.any(outer&~legal):return None,None,{'status':'rejected_boundary_scope'}
    sat=lambda im:cv2.cvtColor(im,cv2.COLOR_BGR2HSV)[...,1]
    if max(np.percentile(sat(source)[write],90),np.percentile(sat(target)[write],90))>40:
        return None,None,{'status':'rejected_colour_artwork'}
    delta=np.max(np.abs(source.astype(np.int16)-target.astype(np.int16)),axis=2)
    ring=delta[outer]
    out=current.copy();out[core]=source[core]
    # Exact core is inviolable; only the outer transition is blended with the
    # existing Direct raster. No global sharpening, dilation of glyphs or fill.
    band=write&~core
    if band.any():
        dist=cv2.distanceTransform((~core).astype(np.uint8),cv2.DIST_L2,5)
        alpha=np.clip(1-dist[band]/(feather+1),0,1)[:,None]
        out[band]=np.rint(source[band]*alpha+current[band]*(1-alpha)).astype(np.uint8)
    assert np.array_equal(out[core],source[core]) and np.array_equal(out[~write],current[~write])
    diag={'status':'review_candidate','radius':radius,'feather':feather,'core_pixels':int(core.sum()),'write_pixels':int(write.sum()),
          'changed_pixels':int(np.count_nonzero(np.any(out!=current,axis=2))),
          'outside_changed_pixels':0,'source_support_pixels':int(sm.sum()),'target_support_pixels':int(tm.sum()),
          'boundary_mean_bgr_error':float(ring.mean()),'boundary_fraction_gt60':float(np.mean(ring>60)),
          'existing_ring_gate_pass':bool(ring.mean()<=22 and np.mean(ring>60)<=.15),
          'requires_review':True,'publication_authorized':False}
    return out,write.astype(np.uint8)*255,diag
