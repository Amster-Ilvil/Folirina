"""Restore the original Japanese source only for explicitly unchecked frames.

The actual source selection (clear shape) is distinct from the aligned donor
selection.  Never use a moved translated raster to reconstruct source text.
"""
from __future__ import annotations
import numpy as np
import cv2 as cv


def _union_shape(mask, points):
    """Union a box/polygon directly into a preallocated page mask."""
    p=np.asarray(points,dtype=np.int32)
    if p.ndim==1:
        x,y,r,b=map(int,p)
        h,w=mask.shape
        x,y,r,b=max(0,x),max(0,y),min(w,r),min(h,b)
        if x<r and y<b:mask[y:b,x:r]=1
    else:
        cv.fillPoly(mask,[p],1)


def masks(shape, regions, edits):
    h,w=shape[:2]
    source_mask=np.zeros((h,w),np.uint8)
    donor_mask=np.zeros((h,w),np.uint8)
    active_source=np.zeros((h,w),np.uint8)
    active_donor=np.zeros((h,w),np.uint8)
    by_id={e['id']:e for e in edits}
    requested=[]
    for region in regions:
        key=region['id'];e=by_id.get(key,{})
        if e.get('whole_area') or region.get('focus_review') or e.get('focus_review'):
            continue
        # A newly hand-drawn donor-only frame has no source removal authority.
        # Excluding it can suppress its translation but never restore unrelated
        # Japanese behind it.
        source_shape=None if e.get('donor_only') or region.get('donor_only') else (
            e.get('clear') or region.get('shape') or region.get('bbox_xyxy'))
        donor_shape=e.get('donor') or region.get('shape') or region.get('bbox_xyxy')
        if e.get('direct_excluded'):
            if not e.get('restore_excluded_original'):continue
            requested.append(key)
            if source_shape is not None:_union_shape(source_mask,source_shape)
            if donor_shape is not None:_union_shape(donor_mask,donor_shape)
        elif not e.get('no_paste'):
            if source_shape is not None:_union_shape(active_source,source_shape)
            if donor_shape is not None:_union_shape(active_donor,donor_shape)
    # Active independent regions win at intersections: don't restore old
    # characters beneath a still-selected translation, even with nested boxes.
    return (source_mask!=0)&(active_source==0),(donor_mask!=0)&(active_donor==0),requested
