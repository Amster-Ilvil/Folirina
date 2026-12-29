"""Optional exact donor raster transfer. No synthetic glyph faces in this route.

The prior verified LaMa/letter matte is evidence for the source print's physical
footprint: the output uses observed donor RGB directly, not reconstructed ink.
"""
from __future__ import annotations
import cv2 as cv
import numpy as np
from .roundtrip_composite import mask_for
from .roundtrip_paired_mask import _support,_grow
from .roundtrip_geometry import bounds

def complex_pixels(src,donor,regions,edits,result):
    """Exact original donor RGB in a bounded reliable source-print region.

    Retain the genuine old-text clean plate; only the model-backed donor
    lettering and observed anti-aliased/light collar are copied, never an old
    glyph rectangle. The full model mask remains the original real inference.
    """
    by_id={r['id']:r for r in regions};by_edit={r['id']:r for r in edits}
    old_layer=result['layer'];base=result['base'];model=result['mask']
    shape=src.shape[:2];gray=cv.cvtColor(donor,cv.COLOR_RGB2GRAY);shade=cv.cvtColor(old_layer[...,:3],cv.COLOR_RGB2GRAY)
    old_alpha=old_layer[...,3]>0
    layer=np.zeros_like(old_layer);mask=np.zeros(shape,bool);entries=[]
    for entry in result['entries']:
        key=entry['id'];ed=by_edit[key];rg=by_id[key]
        take=mask_for(src.shape,ed['donor'])>0
        clear=mask_for(src.shape,ed['clear'])>0
        raw=_support(rg.get('donor_glyph_mask'),shape,take,key)
        if ed.get('white_outline_px') is not None:
            # Per-frame explicit white rim is an existing user instruction.
            # Keep that frame's original matte, without changing other exact
            # donor regions on the page.
            cover=old_alpha&take
            if np.any(mask&cover):raise ValueError('原像素字形授权交叠。')
            mask|=cover;layer[cover]=old_layer[cover]
            entries.append(dict(entry,explicit_manual_rim=True))
            continue
        # This geometry is only a seed: final ink, antialias, white print
        # separators and collar pixels are the exact aligned donor image.
        fg=old_alpha&(shade<200)&(gray<213)&take
        dark=((gray<170)&_grow(raw,2)&_grow(fg,2)&take)|fg
        aa=(gray<219)&_grow(dark,1)&_grow(raw,2)&take
        near=_grow(dark,4)&_grow(raw,3)&take
        bright=near&(gray>=172)
        cover=(dark|aa|bright)&take
        if not cover.any():raise ValueError(key+' 无可靠原像素字形。')
        if np.any(mask&cover):raise ValueError('原像素字形授权交叠。')
        if np.any(cover&~(take|clear)):raise RuntimeError('原像素字形越出原选区。')
        mask|=cover
        layer[cover,:3]=donor[cover];layer[cover,3]=255
        entries.append(dict(entry,backend='lama_manga_exact_donor_pixels',tone_style='r43_exact_donor_pixels',
                            donor_alpha_px=int(cover.sum()),exact_donor_px=int(cover.sum()),
                            model_clean_visible_px=int(np.count_nonzero(model&(take|clear)&~cover))))
    alpha=layer[...,3].astype(np.float32)/255.
    out=np.rint(base.astype(np.float32)*(1.-alpha[...,None])+layer[...,:3].astype(np.float32)*alpha[...,None]).clip(0,255).astype(np.uint8)
    authorized=model|mask
    if np.any(out[~authorized]!=src[~authorized]):raise RuntimeError('原像素保真越出授权。')
    return dict(result,output=out,layer=layer,authorized=authorized,entries=entries,exact_donor_mask=mask)

def _protected_border(gray,scope,seed):
    """Real target linework crossing the scoped box, not text evidence."""
    # Work on a bounded read-only halo. Components reaching outside actual
    # selected text, with limited seed overlap, are protected (bubble edge).
    yy,xx=np.where(scope)
    if len(xx)==0:return np.zeros_like(scope)
    h,w=scope.shape;l=max(0,int(xx.min())-8);r=min(w,int(xx.max())+9);t=max(0,int(yy.min())-8);b=min(h,int(yy.max())+9)
    sl=np.s_[t:b,l:r];g=gray[sl];ss=scope[sl];raw=seed[sl]
    n,ids,stats,_=cv.connectedComponentsWithStats((g<155).astype(np.uint8),8)
    protect=np.zeros_like(ss)
    for i,(_,_,_,_,area) in enumerate(stats[1:],1):
        if area<5:continue
        p=ids==i;inside=p&ss
        if not inside.any() or not np.any(p&~ss):continue
        if np.count_nonzero(p&_grow(raw,2))>.75*area:continue
        protect|=p
    result=np.zeros_like(scope);result[sl]=_grow(protect,1)&ss
    return result

def white_pixels(src,donor,reference,region,row,*,protected=None):
    """Guarded fallback for confirmed WHITE text, only in opt-in pixel mode.

    It diagnoses a failed donor ink transfer or modification of the original
    bubble border, then starts from the original local target and overlays
    exact donor text/white paper in its observed physical support. No LaMa.
    """
    shape=src.shape[:2];old_shape=mask_for(src.shape,row['clear'])>0;new_shape=mask_for(src.shape,row['donor'])>0;scope=old_shape|new_shape
    old=_support(region.get('cleanup_glyph_mask'),shape,old_shape,row['id'])
    new=_support(region.get('donor_glyph_mask'),shape,new_shape,row['id'])
    ag=cv.cvtColor(src,cv.COLOR_RGB2GRAY);zg=cv.cvtColor(donor,cv.COLOR_RGB2GRAY);cg=cv.cvtColor(reference,cv.COLOR_RGB2GRAY)
    old_border=_protected_border(ag,scope,old);new_border=_protected_border(zg,scope,new)
    # Actual physical letter evidence from both native model masks. No
    # rectangles, donor bubble contours, invented white, or dark art patches.
    old_dark=(ag<180)&_grow(old,2)&old_shape&~old_border
    color=np.ptp(donor,axis=2)
    new_dark=((zg<180)|((color>24)&(zg<240)))&_grow(new,2)&new_shape&~new_border
    if old_dark.sum()<12 or new_dark.sum()<12:raise ValueError('白底独立字形证据不足。')
    # Source ink and bright collar; original Japanese old strokes are removed
    # only if matched donor paper is proven bright (actual donor white pixels).
    footprint=(_grow(old_dark,2)|_grow(new_dark,2))&scope
    cover=footprint&~old_border&~new_border
    cover&=(zg>=205)|_grow(new_dark,1)
    # Preserve dark target border pixels touching native region. A significant
    # donor ink failure or known original target border change triggers fallback.
    core=(zg<120)&new_dark
    if core.sum()<10:core=new_dark
    before=float(np.mean(cg[core]<155))
    border_dark=(ag<120)&old_border&scope
    border_changed=int(np.count_nonzero(border_dark&np.any(reference!=src,axis=2)))
    need=before<.86 or border_changed>=4
    diagnostic=dict(id=row['id'],before_dark_coverage=round(before,5),border_changed_px=border_changed,attempted=bool(need))
    if not need:return None,diagnostic
    after_img=src.copy();after_img[cover]=donor[cover]
    after_g=cv.cvtColor(after_img,cv.COLOR_RGB2GRAY)
    after=float(np.mean(after_g[core]<155))
    residual=old_dark&(zg>=230)&~_grow(new_dark,1)
    residual_rate=float(np.mean(after_g[residual]<155)) if residual.any() else 0.
    diagnostic.update(after_dark_coverage=round(after,5),clear_residual_rate=round(residual_rate,5),exact_donor_px=int(cover.sum()))
    if after<.88 or after+.01<before or residual_rate>.20 or (before<.86 and after-before<.035):
        diagnostic['reject']='白底候选未证明覆盖完整，保留原 Direct。'
        return None,diagnostic
    if np.any(cover&old_border) or np.any(cover&new_border):raise RuntimeError('白底原像素触及保护气泡边。')
    return dict(scope=scope,cover=cover,output=after_img,entry=dict(id=row['id'],backend='white_exact_donor_pixels',tone_style='r43_white_fallback',exact_donor_px=int(cover.sum()),real_inference=False,diagnostic=diagnostic)),diagnostic
