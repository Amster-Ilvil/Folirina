"""Non-destructive free positioning of exact archived lettering pixels."""
from __future__ import annotations

import cv2 as cv
import numpy as np

from .roundtrip_white_layer import scaled_box, validated_paste_offset, validated_paste_scale


def valid_order(order, layers):
    return list(dict.fromkeys(i for i in order if i in layers))


def paint(frame, layer, offset=(0,0), scale=100, anchor=None,*,brush_clip=None):
    """Source-over into the page; clipping affects only output, not layer data."""
    box, alpha, rgb, pivot=layer
    pos=list(scaled_box(box,pivot if anchor is None else anchor,offset,scale))
    x,y,u,v=pos
    h,w=frame.shape[:2]
    a,b,c,d=max(x,0),max(y,0),min(u,w),min(v,h)
    if brush_clip is not None:
        window,labels,indices=brush_clip
        a,b,c,d=max(a,window[1].start),max(b,window[0].start),min(c,window[1].stop),min(d,window[0].stop)
    if a>=c or b>=d:return pos,0
    premul=rgb*alpha[...,None]
    if alpha.shape!=(v-y,u-x):
        method=cv.INTER_AREA if scale<100 else cv.INTER_LINEAR
        premul=cv.resize(premul,(u-x,v-y),interpolation=method)
        alpha=cv.resize(alpha,(u-x,v-y),interpolation=method)
    crop=np.s_[b-y:d-y,a-x:c-x]
    dst=frame[b:d,a:c]
    z=alpha[crop]
    used=z>0
    if brush_clip is not None:
        used &= np.isin(labels[b-window[0].start:d-window[0].start,
                               a-window[1].start:c-window[1].start],indices)
    if used.any():
        if dst.shape[2]==4:
            # Straight-alpha PNG preview of just the layers; never sample
            # the clean plate or composited artwork as a lettering source.
            az=z[used,None]
            old=dst[used,3:4].astype(np.float32)/255
            out=az+old*(1-az)
            new_rgb=(premul[crop][used]+dst[used,:3]*old*(1-az))/out
            dst[used]=np.rint(np.concatenate((new_rgb,out*255),axis=1)).clip(0,255).astype(np.uint8)
        else:
            dst[used]=np.rint(dst[used]*(1-z[used,None])+premul[crop][used]).astype(np.uint8)
    return pos,int(used.sum())


def mark_placement(mask, layer, entry):
    """Exact support of a placed RGBA layer, matching paint's interpolator."""
    box,alpha,_,pivot=layer
    offset=validated_paste_offset(entry.get('paste_offset',[0,0]))
    scale=validated_paste_scale(entry.get('paste_scale',100))
    anchor=entry.get('paste_anchor_xy')
    if (not isinstance(anchor,(tuple,list)) or len(anchor)!=2 or
            not all(type(x) in (float,int) and np.isfinite(x) for x in anchor)):
        anchor=pivot
    x,y,u,v=scaled_box(box,anchor,offset,scale)
    h,w=mask.shape
    a,b,c,d=max(x,0),max(y,0),min(u,w),min(v,h)
    if a>=c or b>=d:return
    if alpha.shape!=(v-y,u-x):
        alpha=cv.resize(alpha,(u-x,v-y),interpolation=cv.INTER_AREA if scale<100 else cv.INTER_LINEAR)
    mask[b:d,a:c]|=alpha[b-y:d-y,a-x:c-x]>0


def compose(plate,layers,entries,order=(),restores=(),original=None,*,result_brush=None):
    """Rebuild from the clean plate on each placement, so covered pixels return."""
    frame=plate.copy()
    entries={e['id']:e for e in entries}
    raised=valid_order(order,layers)
    raised_set=set(raised)
    by_order=[k for k in entries if k in layers and k not in raised_set]
    by_order.extend(k for k in layers if k not in entries and k not in raised_set)
    result={}
    # The immutable archive remains intact. A white result stroke anchors an
    # independent suppression mask to the ink it covered before movement;
    # canvas-coordinate paint stays opaque in place, with later moved
    # layers allowed to cover the older stroke where their alpha survives.
    masks={}
    if result_brush:
        from .roundtrip_translation_brush import result_layer_masks
        masks=result_layer_masks(result_brush,layers,list(entries.values()))
    def apply(key,brush_clip=None):
        e=entries.get(key,{})
        offset=validated_paste_offset(e.get('paste_offset',[0,0]))
        scale=validated_paste_scale(e.get('paste_scale',100))
        anchor=e.get('paste_anchor_xy')
        if (not isinstance(anchor,(tuple,list)) or len(anchor)!=2 or
                not all(type(x) in (float,int) and np.isfinite(x) for x in anchor)):
            anchor=None
        layer=layers[key]
        if key in masks:
            box,alpha,rgb,pivot=layer
            alpha=alpha.copy();alpha[masks[key]]=0.
            layer=(box,alpha,rgb,pivot)
        current=paint(frame,layer,offset,scale,anchor,brush_clip=brush_clip)
        if brush_clip is None:result[key]=current
    for key in by_order:apply(key)
    if restores:
        from .roundtrip_original_restore import _selection
        for action in restores:
            _,_,sl,mask=_selection(original,action['shape'])
            frame[sl][mask]=original[sl][mask]
    for key in raised:apply(key)
    if result_brush:
        from .roundtrip_translation_brush import apply_result,result_layer_pose
        # First draw the canvas-fixed brush exactly as before. Then composite
        # only the moved layers that chronologically sit above the final
        # white stroke at each painted pixel. Their premultiplied alpha is
        # applied to that white plate, correctly preserving antialiased ink
        # and allowing other newly painted strokes to cover it.
        crossings={}
        for index,action in enumerate(result_brush['actions'],1):
            for key in action.get('raised_layers',()):
                if key not in layers:continue
                # Returning to the exact pose the stroke originally covered
                # must reproduce the old result pixel-for-pixel.
                pose=action.get('layer_poses',{}).get(key)
                if pose is not None and pose==result_layer_pose(layers[key],entries.get(key,{})):continue
                crossings.setdefault(key,[]).append(index)
        order_map={} if crossings else None
        apply_result(frame,result_brush,order_out=order_map)
        if order_map:
            for key in [*by_order,*raised]:
                if key in crossings:
                    apply(key,(order_map['window'],order_map['labels'],crossings[key]))
    return frame,result
