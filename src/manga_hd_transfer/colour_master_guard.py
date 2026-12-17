"""Conservative master-colour protection for monochrome-source transfers.

The guard never generates replacement content. Only original TARGET pixels
outside the dilated, bounded bilateral lettering evidence may be restored.
"""
from __future__ import annotations
import cv2
import numpy as np

def is_mono_to_colour(source,target):
    if source.ndim!=3 or target.ndim!=3 or source.shape[2]!=3 or target.shape[2]!=3:return False
    # Use absolute channel spread: HSV saturation exaggerates very dark JPEG noise.
    return float(np.mean(np.ptp(source,axis=2)>12))<=.002 and float(np.mean(np.ptp(target,axis=2)>=24))>=.025

def _bounded_support(ev,shape):
    m=np.zeros(shape,np.uint8);h,w=shape
    if ev is None or not ev.available:return m
    for label in ('text','sfx'):
        for row in ev.by_label(label):
            # Retain even low confidence effects as protection against restoring text.
            if row.confidence<.25:continue
            x,y,X,Y=map(int,row.box);x=max(0,x-4);y=max(0,y-4);X=min(w,X+4);Y=min(h,Y+4)
            if x>=X or y>=Y:continue
            # The raw boxes are protection authority, not write authority. An
            # inaccurate segmentation must not cause restoration inside lettering.
            m[y:Y,x:X]=255
    return m

def protect_master_colour(source,target,proposed,registration,source_evidence,target_evidence):
    shape=target.shape[:2];mask=np.zeros(shape,np.uint8);diag={'policy':'monochrome_source_master_colour_guard_v1','restored_pixels':0,'restored_chromatic_pixels':0,'reason':'not_applicable'}
    if not is_mono_to_colour(source,target):return proposed,mask,diag
    if (source_evidence is None or target_evidence is None or not source_evidence.available or not target_evidence.available):
        diag['reason']='missing_bilateral_evidence';return proposed,mask,diag
    H=np.asarray(registration.matrix,np.float64)
    if H.shape==(2,3):H=np.vstack((H,[0,0,1]))
    if H.shape!=(3,3) or not np.isfinite(H).all() or abs(np.linalg.det(H))<1e-12 or registration.confidence<.8:return proposed,mask,diag
    dst=_bounded_support(target_evidence,shape);src=_bounded_support(source_evidence,source.shape[:2]);src=cv2.warpPerspective(src,H,shape[::-1],flags=cv2.INTER_NEAREST)
    if not np.any(dst) or not np.any(src):
        diag['reason']='missing_text_support';return proposed,mask,diag
    support=cv2.dilate(dst|src,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(13,13)))>0
    chroma=np.ptp(target,axis=2)>=24
    # Restore the full coloured fringe around artwork, not scattered isolated
    # pixels. Exclude all detected Chinese/Japanese lettering neighbourhoods.
    protected=(cv2.dilate(chroma.astype(np.uint8),cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(5,5)))>0)&~support
    changed=np.any(proposed!=target,axis=2);use=protected&changed
    if not use.any():diag['reason']='no_unprotected_colour_change';return proposed,mask,diag
    out=proposed.copy();out[use]=target[use];mask[use]=255
    diag.update(reason='restored_master_colour_outside_bilateral_text',restored_pixels=int(use.sum()),restored_chromatic_pixels=int((use&chroma).sum()))
    return out,mask,diag
