"""Canonical raster glyph layers captured before cosmetic styling."""
from __future__ import annotations

import numpy as np

from .roundtrip_outline_ownership import core_owners, nearest_ink_owner


def capture_base_layers(alpha, rgb, donor, coverage, regions, ids, scopes,
                        independent, protected, outline_band, *, explicit=()):
    """Capture owned translated pixels and a separate, bounded style authority.

    The materialized alpha is authoritative; later stages never need to
    reapply the detector's rectangle to it. Old outline/guide geometry can
    limit a *new* halo, not pixels that the extractor has already attributed.
    """
    owners,allocation=core_owners(alpha,coverage,regions,ids,scopes,independent)
    # Two separately scoped glyphs may touch at one antialias pixel, forming
    # one global label that does not fit inside either scope. Preserve the
    # extraction evidence for each glyph, instead of making the joined label
    # visible in the composite but impossible to move or persist.
    foreground=(alpha>0)&~protected
    owner_ids=sorted((k for k in scopes if k in allocation),key=allocation.__getitem__)
    for key in owner_ids:
        win,support=scopes[key]
        local=owners[win]
        orphan=(local==0)&foreground[win]&support
        local[orphan]=allocation[key]
    owners[~foreground]=0
    halo=nearest_ink_owner(alpha,owners)
    layers={}
    explicit=set(explicit)
    h,w=alpha.shape
    for key in owner_ids:
        label=allocation[key]
        sy,sx=scopes[key][0]
        hits=owners[sy,sx]==label
        yy,xx=np.nonzero(hits)
        if not len(xx):
            continue
        x0,y0=int(xx.min())+sx.start,int(yy.min())+sy.start
        x1,y1=int(xx.max())+sx.start+1,int(yy.max())+sy.start+1
        pad=18
        x,y,u,v=max(0,x0-pad),max(0,y0-pad),min(w,x1+pad),min(h,y1+pad)
        win=np.s_[y:v,x:u]
        own=owners[win]==label
        authority=(halo[win]==label)&~outline_band[win]&~protected[win]
        if key in explicit:
            # Preserve a consciously drawn donor selection as a hard mask.
            allowed=np.zeros_like(authority)
            ix,iy,iu,iv=max(x,sx.start),max(y,sy.start),min(u,sx.stop),min(v,sy.stop)
            if ix<iu and iy<iv:
                allowed[iy-y:iv-y,ix-x:iu-x]=scopes[key][1][iy-sy.start:iv-sy.start,ix-sx.start:iu-sx.start]
            authority &= allowed
        authority |= own
        local_alpha=np.where(own,alpha[win],0).astype(np.float32)
        # The padded region is context for cosmetics, not extra visible ink.
        local_donor=np.where(authority[...,None],donor[win],255).astype(np.uint8)
        layers[key]=dict(box_xyxy=[x,y,u,v],alpha=local_alpha,
                         rgb=np.where(own[...,None],rgb[win],0).astype(np.uint8),
                         glyph_seed=own&(alpha[win]>.14),authority=authority,
                         topology=own,donor_rgb=local_donor,
                         anchor_xy=[(x0+x1)/2,(y0+y1)/2])
    return layers,owners,allocation,int(np.count_nonzero(foreground&(owners==0)))


def capture_stroke_bases(raw_layers, raw_owners, allocation, raw_alpha,
                         alpha, rgb, fill_masks, geometry, nearest, outline_geometry):
    """Freeze existing face/counter/native fills, leaving the border editable."""
    if nearest is None:
        nearest=nearest_ink_owner(raw_alpha,raw_owners)
    result={}
    height,width=alpha.shape

    def portion(target, target_box, item, field):
        """Copy the overlapping rectangle between independently cropped arrays."""
        y,x=target_box[0].start,target_box[1].start
        v,u=target_box[0].stop,target_box[1].stop
        by,bx=item[0].start,item[1].start
        bv,bu=item[0].stop,item[1].stop
        xx,yy,uu,vv=max(x,bx),max(y,by),min(u,bu),min(v,bv)
        if xx<uu and yy<vv:
            target[yy-y:vv-y,xx-x:uu-x]=field[yy-by:vv-by,xx-bx:uu-bx]

    for key,(region,scope,safe,seed,settings) in geometry.items():
        raw=raw_layers[key]
        label=allocation[key]
        sx,sy=scope[1].start,scope[0].start
        # Faces and fills can materialize where raw alpha is zero (including
        # native white-inside SFX). Attribute only already emitted pixels
        # in this layer's actual scope whose nearest owner is this layer.
        filled=(alpha[scope]>0)&safe&(raw_owners[scope]==0)&(nearest[scope]==label)
        ys,xs=np.nonzero(filled)
        a,b,c,d=raw['box_xyxy']
        if len(xs):
            a,b=min(a,max(0,int(xs.min())+sx-18)),min(b,max(0,int(ys.min())+sy-18))
            c,d=max(c,min(width,int(xs.max())+sx+19)),max(d,min(height,int(ys.max())+sy+19))
        win=np.s_[b:d,a:c]
        crop,glyph,permit,topology=outline_geometry(region,scope,safe,seed)
        shape=(d-b,c-a)
        owned=(raw_owners[win]==label).copy()
        added=np.zeros(shape,bool)
        portion(added,win,scope,filled)
        owned|=added
        outline_seed=np.zeros(shape,bool)
        authority=np.zeros(shape,bool)
        top=np.zeros(shape,bool)
        counters=np.zeros(shape,bool)
        raw_mask=np.zeros(shape,bool)
        explicit_authority=np.zeros(shape,bool)
        portion(outline_seed,win,crop,glyph)
        portion(authority,win,crop,permit)
        if topology is not None:
            portion(top,win,crop,topology)
        elif outline_seed.any():
            top|=outline_seed
        if key in fill_masks:
            counter_win,inside=fill_masks[key]
            portion(counters,win,counter_win,inside)
        rx,ry,ru,rv=raw['box_xyxy']
        prior=np.s_[ry:rv,rx:ru]
        portion(raw_mask,win,prior,raw['alpha']>0)
        portion(explicit_authority,win,prior,raw['authority'])
        # The sampled room from the existing border routine is an upper
        # bound; the capture additionally preserves reviewed protection and
        # the owner partition even when rendering from just one PNG layer.
        authority &= explicit_authority&(nearest[win]==label)
        result[key]=dict(box_xyxy=[a,b,c,d],anchor_xy=list(raw['anchor_xy']),
                         alpha=np.where(owned,alpha[win],0).astype(np.float32),
                         rgb=np.where(owned[...,None],rgb[win],0).astype(np.uint8),
                         glyph_seed=outline_seed,raw_mask=raw_mask,authority=authority,
                         topology=top,counter_mask=counters&owned,**settings)
    return result
