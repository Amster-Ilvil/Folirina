"""Allocate independent detector layers before compositing style halos."""
import cv2 as cv
import numpy as np

from .roundtrip_focus import focus_alpha


def core_owners(alpha, coverage, regions, ids, scopes, independent):
    count,labels,stats,_=cv.connectedComponentsWithStats((alpha>0).astype('uint8'),8)
    owners=np.zeros(count,dtype=np.int32)
    active=set(ids)
    ordered=sorted((r for r in regions if r['id'] in active),
        key=lambda r: ((r['gemini_context_bbox_xyxy'][2]-r['gemini_context_bbox_xyxy'][0])*
                       (r['gemini_context_bbox_xyxy'][3]-r['gemini_context_bbox_xyxy'][1]),r['id']))
    allocation={}
    ordered.sort(key=lambda r:r['id'] not in independent)
    explicit_pixels=np.zeros_like(labels)
    for i,r in enumerate(ordered,1):
        allocation[r['id']]=i
        scoped=scopes.get(r['id'])
        if scoped is None:
            box=r['gemini_context_bbox_xyxy'];x,y,u,v=box
            shape=r.get('shape') or r['bbox_xyxy']
            window=np.s_[y:v,x:u]
            scope=focus_alpha(r,shape,box,coverage.shape[1],coverage.shape[0])>0
        else:
            window,scope=scoped
        if r['id'] in independent:
            local=explicit_pixels[window]
            local[scope & (labels[window]>0) & (local==0)]=i
            continue
        samples=labels[window][scope]
        hits=np.bincount(samples,minlength=count)
        free=(owners==0)&(hits==stats[:,cv.CC_STAT_AREA])
        free[0]=False
        owners[free]=i
    return np.where(explicit_pixels!=0,explicit_pixels,owners[labels]),allocation



def nearest_ink_owner(alpha, owners):
    """Assign potential halo pixels to the nearest owned original glyph.

    This reservation does not depend on each layer's stroke width, color or
    whether it is enabled. Styling a neighboring layer later thus cannot
    steal an already committed edge from the first one.
    """
    seeds=(alpha>.14)&(owners>0)
    if not seeds.any():
        return np.zeros_like(owners)
    # OpenCV's label image points to the nearest zero pixel in the input.
    # One distinct label per seed pixel is necessary: diagonally touching
    # strokes can be deliberately assigned to two separate manual layers.
    _,labels=cv.distanceTransformWithLabels(np.uint8(~seeds),cv.DIST_L2,5,
                                             labelType=cv.DIST_LABEL_PIXEL)
    lookup=np.zeros(int(labels.max())+1,dtype=owners.dtype)
    lookup[labels[seeds]]=owners[seeds]
    return lookup[labels]
