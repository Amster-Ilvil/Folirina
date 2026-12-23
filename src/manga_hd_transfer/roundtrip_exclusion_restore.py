"""Restore the original Japanese source only for explicitly unchecked frames.

The actual source selection (clear shape) is distinct from the aligned donor
selection.  Never use a moved translated raster to reconstruct source text.
"""
from __future__ import annotations
import numpy as np
from .roundtrip_composite import mask_for


def masks(shape, regions, edits):
    h,w=shape[:2]
    source_mask=np.zeros((h,w),bool)
    donor_mask=np.zeros((h,w),bool)
    active_source=np.zeros((h,w),bool)
    active_donor=np.zeros((h,w),bool)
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
            if source_shape is not None:source_mask|=mask_for((h,w),source_shape)>0
            if donor_shape is not None:donor_mask|=mask_for((h,w),donor_shape)>0
        elif not e.get('no_paste'):
            if source_shape is not None:active_source|=mask_for((h,w),source_shape)>0
            if donor_shape is not None:active_donor|=mask_for((h,w),donor_shape)>0
    # Active independent regions win at intersections: don't restore old
    # characters beneath a still-selected translation, even with nested boxes.
    source_mask &= ~active_source
    donor_mask &= ~active_donor
    return source_mask,donor_mask,requested
