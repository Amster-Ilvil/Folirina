"""Explicitly unreviewed white-return layer. No per-region approval or matching."""
from __future__ import annotations
import cv2 as cv
import numpy as np

from .roundtrip_focus import focus_alpha
from .koharu_mask_codec import decode_mask


def quick_heal(image, mask, *, radius=3):
    """Fast local brush. The inpainted neighborhood is read-only outside the stroke."""
    if image.shape[:2] != mask.shape:
        raise ValueError('笔刷区域尺寸不匹配。')
    if not mask.any():
        return image.copy()
    baked=cv.inpaint(np.ascontiguousarray(image),np.ascontiguousarray(mask,dtype=np.uint8),
                     radius,cv.INPAINT_TELEA)
    result=image.copy()
    result[mask]=baked[mask]
    return result


def masks_and_matte(source, donor, coverage, regions, reviews, *, early=None, imported=None):
    h,w=coverage.shape
    active=np.zeros_like(coverage)
    protected=np.zeros_like(coverage)
    footprint=[]
    excluded=[]
    edits={e['id']:e for e in reviews}
    for region in regions:
        key=region['id']
        if region.get('focus_review'):continue  # was never exported
        box=region['gemini_context_bbox_xyxy'];x,y,u,v=box
        window=np.s_[y:v,x:u]
        shape=region.get('shape') or region['bbox_xyxy']
        region_mask=(focus_alpha(region,shape,box,w,h)>0)&coverage[window]
        if edits.get(key,{}).get('direct_excluded'):
            excluded.append(key)
            protected[window]|=region_mask
            continue
        if edits.get(key,{}).get('no_paste'):
            continue
        active[window]|=region_mask
        footprint.append((key,region,window,region_mask))
    # An explicitly excluded box wins where another selected box overlaps.
    active &= ~protected
    ink=255-donor.min(axis=2).astype(np.float32)
    alpha=np.where(active&(ink>17),ink/255.0,0.).astype(np.float32)
    # Unmatte RGB from white, so a pale JPG background is never pasted as a rectangle.
    color=np.clip((donor.astype(np.float32)-255*(1-alpha[...,None]))/
                  np.maximum(.001,alpha[...,None]),0,255).astype(np.uint8)
    requested=np.zeros_like(active); reused=np.zeros_like(active)
    ids=[]; blank=[]; missing=[]
    brush=np.ones((5,5),np.uint8)
    for key,r,window,scope in footprint:
        scope=scope & ~protected[window]
        # Coverage-only sampling: find whether there are returned pixels to
        # paste; nothing is checked against a bubble border or another row.
        if not np.any(alpha[window][scope]>.12):
            blank.append(key);continue
        ids.append(key)
        if imported is not None:continue
        owned=np.zeros_like(scope)
        if early is not None:
            from .roundtrip_detect_clean import NATIVE_LABEL
            item=early['keys'].get(key)
            labels=early['early_labels'][window]
            owned=((labels==item[0]) if item else (labels==NATIVE_LABEL if early.get('native') else owned)) & scope
            reused[window]|=owned
        try:
            m=decode_mask(r.get('cleanup_glyph_mask') or {},(h,w))[window]
            old=(cv.dilate((m>0).astype(np.uint8),brush)>0)&scope
        except (KeyError,ValueError,TypeError,OverflowError,cv.error):
            old=np.zeros_like(scope)
        requested[window]|=old
        if not (owned|old).any():missing.append(key)
    if imported is not None:
        base=imported.copy()
        base[protected]=source[protected]
        clear=np.any(base!=source,axis=2)
    else:
        base=source.copy()
        if early is not None:
            from .roundtrip_detect_clean import FREE_LABEL
            reused |= (early['early_labels']==FREE_LABEL)&~protected
            base[reused]=early['prepared']['cleaned'][reused]
        local=requested&~reused
        base=quick_heal(base,local)
        clear=requested|reused
    if not alpha.any():raise ValueError('透明导出范围内没有可见回传像素。')
    return dict(cleaned=base,clear=clear,fix_mask=np.zeros_like(clear),fixes=[],
                plans=[],pending={},guards={},direct=True,direct_alpha=alpha,direct_rgb=color,
                direct_ids=ids,direct_blank=blank,direct_no_erase=missing,direct_excluded=excluded,direct_protected=protected,
                inference={'backend':'direct-plate'},
                detection_reused_pixels=int(reused.sum()),detection_fix_actions=[])


def render(source, prepared):
    a=prepared['direct_alpha']
    ink=a>0
    base=prepared['cleaned']
    pixels=base.copy()
    pixels[ink]=np.rint(base[ink]*(1-a[ink,None])+prepared['direct_rgb'][ink]*a[ink,None]).astype(np.uint8)
    mask=ink|prepared['clear']|prepared['fix_mask']
    protected=prepared.get('direct_protected')
    if protected is not None:
        pixels[protected]=source[protected]
        mask &= ~protected
    return pixels,mask,[dict(id=i,mode='unchecked_white_layer') for i in prepared['direct_ids']],{}
