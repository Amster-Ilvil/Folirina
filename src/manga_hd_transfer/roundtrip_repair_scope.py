"""Independent, explicitly opted-in bounds for a manual cleanup gesture."""
from __future__ import annotations

import cv2 as cv
import numpy as np

from .roundtrip_composite import mask_for
from .roundtrip_geometry import bounds, validate
from .roundtrip_area_budget import within_roi_budget


def _local(shape, x, y):
    return (np.asarray(shape,np.int32)-([x,y,x,y] if np.ndim(shape)==1 else [x,y])).tolist()


def _dilate(mask,radius):
    k=cv.getStructuringElement(cv.MORPH_ELLIPSE,(2*radius+1,)*2)
    return cv.dilate(np.asarray(mask,np.uint8),k)>0


def _exclusive(guard,crop,region,regions,w,h):
    y,x=crop
    x0,y0,x1,y1=bounds(validate(region['bbox_xyxy'],w,h))
    for other in regions:
        if other['id']==region['id'] or other.get('label') not in {'text','sfx'}:
            continue
        a,b,c,d=bounds(validate(other['bbox_xyxy'],w,h))
        overlap=max(0,min(c,x1)-max(a,x0))*max(0,min(d,y1)-max(b,y0))
        # A small duplicate within an equivalent box is not a distinct word.
        area,other_area=(x1-x0)*(y1-y0),(c-a)*(d-b)
        if (region.get('label')==other.get('label') and
                overlap>=.85*min(area,other_area) and min(area,other_area)>=.67*max(area,other_area)):
            continue
        a,b,c,d=max(a-2,x.start),max(b-2,y.start),min(c+2,x.stop),min(d+2,y.stop)
        if a<c and b<d:guard[b-y.start:d-y.start,a-x.start:c-x.start]=False
    return guard


def manual_guard(region,regions,w,h,*,window=None,coverage=None,approved=None):
    """Pin expansion to one region's context; never broaden donor authorization."""
    if region.get('focus_review') or region.get('label') not in {'text','sfx'}:return None
    shape=validate(approved or region.get('shape') or region['bbox_xyxy'],w,h)
    x,y,u,v=bounds(validate(region['gemini_context_bbox_xyxy'],w,h))
    if window is not None:
        py,px=window
        x,y,u,v=max(x,px.start),max(y,py.start),min(u,px.stop),min(v,py.stop)
    if u-x<5 or v-y<5 or not within_roi_budget(u-x,v-y):return None
    crop=np.s_[y:v,x:u]
    dimensions=(v-y,u-x)
    if region.get('export_kind')=='koharu_bubble' and region.get('export_outline'):
        bubble=validate(region['export_outline'],w,h)
        inside=mask_for(dimensions,_local(bubble,x,y))>0
        guard=~_dilate(~inside,2)
        if approved is not None:
            guard &= _dilate(mask_for(dimensions,_local(shape,x,y))>0,24)
    else:
        guard=_dilate(mask_for(dimensions,_local(shape,x,y))>0,24)
    if coverage is not None:
        guard &= coverage[crop]
    guard[:2,:]=False;guard[-2:,:]=False
    guard[:,:2]=False;guard[:,-2:]=False
    _exclusive(guard,crop,region,regions,w,h)
    return (crop,guard) if guard.any() else None


def gesture_mask(shape,crop,guard,w,h):
    shape=validate(shape,w,h)
    a,b,c,d=bounds(shape)
    if not within_roi_budget(c-a,d-b):
        from .roundtrip_area_budget import budget_error_message
        raise ValueError(budget_error_message())
    y,x=crop
    return (mask_for(guard.shape,_local(shape,x.start,y.start))>0)&guard


def put_mask(target,target_crop,source,source_crop):
    """OR the intersection of a local mask into another local coordinate frame."""
    y,x=target_crop;p,q=source_crop
    a,b,c,d=max(x.start,q.start),max(y.start,p.start),min(x.stop,q.stop),min(y.stop,p.stop)
    if a<c and b<d:
        target[b-y.start:d-y.start,a-x.start:c-x.start] |= source[b-p.start:d-p.start,a-q.start:c-q.start]
    return target
