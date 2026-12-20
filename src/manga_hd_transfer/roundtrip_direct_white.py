"""Explicitly unreviewed white-return layer. No per-region approval or matching."""
from __future__ import annotations
import cv2 as cv
import numpy as np

from .roundtrip_focus import focus_alpha
from .roundtrip_geometry import bounds,validate
from .roundtrip_composite import mask_for
from .roundtrip_open_text_layer import neutral_open_group
from .roundtrip_caption_ownership import caption_owners
from .koharu_mask_codec import decode_mask
from .roundtrip_registration import white_layer_bubble
from .roundtrip_translation_guide import added_outline, open_region
from .roundtrip_ink_fill import (bounded_white_fill, glyph_white_outline, glyph_inner_white_outline, outlined_white_fill,
                                validated_ink_fill, validated_white_outline_px, validated_ink_face,
                                white_glyph_face, solid_white_counters, original_ink_keyline, effective_white_outline_px)
from .roundtrip_bubble_ink import bubble_complete_ink, fit_complete_bubble_group
from .roundtrip_colored_sfx import opaque_gradient_faces,page_colored_sfx_scope
from .roundtrip_direct_donor_scope import expanded_direct_donor_scope, manual_direct_donor_scope


def _ink_scope(source, donor, region, box, region_mask, *, with_witness=False):
    """A one-click paste still transfers letters, never a returned bubble edge."""
    outline=region.get('export_outline')
    if region.get('export_kind') != 'koharu_bubble' or not outline:
        return region_mask
    x,y,u,v=box
    old=np.zeros(region_mask.shape,np.uint8)
    cv.fillPoly(old,[np.asarray(outline,np.int32)-[x,y]],1)
    gray0=cv.cvtColor(source,cv.COLOR_RGB2GRAY)
    gray1=cv.cvtColor(donor,cv.COLOR_RGB2GRAY)
    a,b,c,d=region['bbox_xyxy']
    center=((b+d)//2-y,(a+c)//2-x)
    found=white_layer_bubble(gray0,gray1,old!=0,center)
    if found is None:
        found=white_layer_bubble(gray0,gray1,old!=0,center,close=23,strict=True)
    # The original boundary stays intact, including where the return redraws
    # it by a few pixels. If the returned boundary cannot be matched, its
    # original text box still gives a safe central sampling window.
    border=cv.getStructuringElement(cv.MORPH_ELLIPSE,(11,11))
    safe=cv.erode(old,border)!=0
    if found is None:
        inside=np.zeros_like(old)
        inside[max(0,b-y-5):min(v-y,d-y+5),max(0,a-x-5):min(u-x,c-x+5)]=1
    else:
        inside=cv.erode(found[0].astype(np.uint8),border)
    result=region_mask & safe & (inside!=0)
    return (result, found is not None) if with_witness else result



def _direct_white_border(donor, base, coverage, regions, region, window, safe,
                         protected, outline_band, sampled, width, white_support=None, inner=False, legacy_peer_rects=False):
    """Outline authorized glyphs, not the rectangle that sampled their pixels."""
    y,x=window[0].start,window[1].start
    v,u=window[0].stop,window[1].stop
    h,w=coverage.shape
    pad=width+2  # stroke falloff and independent, read-only morphology context
    ax,ay,bx,by=region['gemini_context_bbox_xyxy']
    l,t,r,b=max(0,min(x-pad,ax)),max(0,min(y-pad,ay)),min(w,max(u+pad,bx)),min(h,max(v+pad,by))
    crop=np.s_[t:b,l:r]
    here=np.s_[y-t:v-t,x-l:u-l]
    glyph=np.zeros((b-t,r-l),bool)
    glyph[here]=safe & ((sampled[window]>.14) if white_support is None else white_support)

    original=np.zeros_like(glyph)
    own_shape=region.get('shape') or region['bbox_xyxy']
    own_box=(ax,ay,bx,by)
    stencil=(focus_alpha(region,own_shape,own_box,w,h)>0) & coverage[ay:by,ax:bx]
    own=np.s_[ay-t:by-t,ax-l:bx-l]
    donor_permission=np.zeros_like(glyph)
    donor_permission[here]=safe
    if region.get('export_outline'):
        # Match the established protected interior, not the new donor textbox.
        stencil=_ink_scope(base[ay:by,ax:bx],donor[ay:by,ax:bx],region,own_box,stencil)
        original[own]=stencil
        permit=original | donor_permission
    else:
        original[own]=stencil
        kernel=cv.getStructuringElement(cv.MORPH_ELLIPSE,(2*width+1,)*2)
        permit=cv.dilate(original.astype(np.uint8),kernel)!=0
        # Explicitly authorized donor extension may have accepted new glyphs.
        # Only their local underlay, not all pixels of the larger selection,
        # acquires permission outside the original export.
        permit |= cv.dilate(glyph.astype(np.uint8),kernel)!=0
        gradient=cv.morphologyEx(base[crop],cv.MORPH_GRADIENT,np.ones((3,3),np.uint8)).max(axis=2)
        edge=cv.dilate((gradient>26).astype(np.uint8),np.ones((3,3),np.uint8))!=0
        permit &= original | ~edge
    for peer in regions:
        if peer['id']==region['id']:continue
        peer_box=peer.get('gemini_context_bbox_xyxy') or peer.get('bbox_xyxy')
        if peer_box is None:continue
        px,py,pu,pv=peer_box
        ox,oy,ex,ey=max(l,px),max(t,py),min(r,pu),min(b,pv)
        if ox>=ex or oy>=ey:continue
        slot=np.s_[oy-t:ey-t,ox-l:ex-l]
        pshape=peer.get('shape') or peer['bbox_xyxy']
        other=focus_alpha(peer,pshape,(px,py,pu,pv),w,h)>0
        # Detector rectangles often describe the same lettering, or one
        # rectangle is only a fragment of the other. Rectangle overlap does
        # not revoke pixels already owned by this letter group. Keep the
        # boundary for the extra halo outside both of its actual scopes.
        other_only=other[oy-py:ey-py,ox-px:ex-px]
        if not legacy_peer_rects:
            other_only=other_only&~(original[slot]|donor_permission[slot])
        permit[slot]&=~other_only
    permit &= ~(protected[crop] | outline_band[crop])
    # Read returned strokes beyond the donor rectangle for counters only. They
    # cannot confer authority or act as radius seeds. Other regions' ink is
    # never painted white, even when their manually enlarged scope overlaps.
    paper_ink=np.min(donor[crop],axis=2)<219
    _,labels=cv.connectedComponents(np.uint8(paper_ink),connectivity=8)
    own_labels=np.unique(labels[glyph]); own_labels=own_labels[own_labels>0]
    topology=np.isin(labels,own_labels) if own_labels.size else None
    permit &= ~((sampled[crop]>.067)&~glyph)
    permit &= ~(paper_ink & ~glyph)
    border=glyph_white_outline(glyph,permit,width,topology=topology)

    if inner:
        border=np.maximum(border,glyph_inner_white_outline(glyph,permit,width,topology=topology))

    # Maintain the same ownership footprint for resize/move in the live tool.
    owned=border>0
    owned[here]|=safe
    return crop,owned,border


def _white_sfx_fill(original, donor, base, glyph_mask, scope):
    """Recover bounded white ink, not white page background or nested counters."""
    gray0=cv.cvtColor(original,cv.COLOR_RGB2GRAY)
    gray_base=cv.cvtColor(base,cv.COLOR_RGB2GRAY)
    bright_old=glyph_mask & (gray0>=180) & (gray_base<=75)
    if bright_old.sum()<max(12,.22*glyph_mask.sum()):
        return np.zeros_like(scope)
    return outlined_white_fill(donor,scope,gray_base=gray_base)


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


def masks_and_matte(source, donor, coverage, regions, reviews, *, early=None, imported=None, existing_plate=None, legacy_white_fill=False, legacy_white_outline=False, legacy_peer_rects=False):
    h,w=coverage.shape
    active=np.zeros_like(coverage)
    protected=np.zeros_like(coverage)
    outline_band=np.zeros_like(coverage)
    footprint=[]
    repaired_bubbles={}
    color_lettering=np.zeros_like(coverage)
    donor_dividers=np.zeros_like(coverage)
    color_keys=[]
    lifted_open={}
    excluded=[]
    edits={e['id']:e for e in reviews}
    pending={}
    shadow_captions=caption_owners(donor,regions,edits) if not legacy_white_outline else {}
    independent={}
    reserved=np.zeros_like(coverage)
    for region in regions:
        key=region['id']; edit=edits.get(key,{})
        if (edit.get('independent_donor') is not True or imported is None
                or edit.get('direct_excluded') or edit.get('no_paste') or region.get('focus_review')):continue
        shape=validate(edit['donor'],w,h)
        x,y,u,v=bounds(shape); win=np.s_[y:v,x:u]
        offset=[x,y] if isinstance(shape[0],list) else [x,y,x,y]
        keep=(mask_for((v-y,u-x),np.asarray(shape)-offset)>0)&coverage[win]&~reserved[win]
        keep=_ink_scope(source[win],donor[win],region,[x,y,u,v],keep)
        if not np.any(keep & (donor[win].min(axis=2)<225)):continue
        independent[key]=(win,keep)
        reserved[win]|=keep
    shadow_captions={k:v for k,v in shadow_captions.items() if k not in independent and v not in independent}
    title_layers={}
    if imported is not None and not legacy_white_outline:
        from .roundtrip_title_group import title_groups
        title_layers,title_shadows=title_groups(donor,coverage,regions,edits)
        separate={title_shadows.get(k,k) for k in independent}
        title_layers={k:v for k,v in title_layers.items() if k not in separate}
        shadow_captions.update({k:v for k,v in title_shadows.items() if v in title_layers})
    accepted=set()
    applied_owners={}
    ordered=sorted(regions,key=lambda r:r['id'] in shadow_captions)
    for region in ordered:
        key=region['id']
        if region.get('focus_review'):continue
        owner=shadow_captions.get(key)
        if owner in accepted:
            applied_owners[key]=owner
            continue
        if key in title_layers:
            window,region_mask,ink_scope=title_layers[key]
            active[window]|=ink_scope
            accepted.add(key)
            footprint.append((key,region,window,region_mask,ink_scope))
            continue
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
        edit=edits.get(key,{})
        if edit.get('independent_donor') is True and imported is not None:
            locked=independent.get(key)
            if locked is None:
                pending[key]='独立取字框中没有可用的译字，请核对译图上的蓝框'
                continue
            window,scope=locked
            active[window]|=scope
            accepted.add(key)
            footprint.append((key,region,window,scope,scope))
            continue
        native_layer=(neutral_open_group(donor,coverage,region,edit,regions,
                                         free=imported is not None or existing_plate is not None)
                      if not legacy_white_outline else None)
        if (native_layer is None and open_region(region) and edit.get('allow_donor_extension') is not True
                and added_outline(source,donor,region['bbox_xyxy'])):
            pending[key]='开放文字有新增边框：请另行圈选译字，原字保持'
            protected[window]|=region_mask
            continue
        if region.get('export_kind')=='koharu_bubble' and region.get('export_outline'):
            m=np.zeros(region_mask.shape,np.uint8)
            cv.fillPoly(m,[np.asarray(region['export_outline'],np.int32)-[x,y]],1)
            ring=cv.dilate(m,np.ones((9,9),np.uint8))!=cv.erode(m,np.ones((11,11),np.uint8))
            outline_band[window]|=ring
        edit=edits.get(key,{})
        recovered=(page_colored_sfx_scope(donor,coverage,region,edit,regions,free_manual=imported is not None)
                   if not legacy_white_outline and (imported is not None or existing_plate is not None) else None)
        expanded=None if recovered is not None or native_layer is not None else expanded_direct_donor_scope(source,donor,coverage,region,edit,regions,imported=imported,plate=existing_plate,free_manual=True)
        outline=region.get('export_outline')
        fitted=None
        plate=imported if imported is not None else existing_plate
        if (not legacy_white_outline and plate is not None and outline
                and region.get('export_kind')=='koharu_bubble' and recovered is None and expanded is None):
            baseline,witness=_ink_scope(source[window],donor[window],region,box,region_mask,with_witness=True)
            manual_expand=edit.get('allow_donor_extension') is True
            # Capture the complete glyph group first. An older contour
            # fallback may claim a partial group as fixed.
            selection=edit.get('donor') if manual_expand else None
            fitted=fit_complete_bubble_group(donor,plate,outline,baseline,coverage,
                                              box,region['bbox_xyxy'],selection=selection)
            ornaments=bool(fitted is not None and fitted[5])
            if fitted is not None: fitted=fitted[:5]
            if not witness and not manual_expand and not ornaments:
                legacy=bubble_complete_ink(donor,plate,outline,baseline,coverage,box,region['bbox_xyxy'])
                # Keep the established layout when its complete letter group
                # is at least as well populated as the broader fit.
                core_count=lambda q: np.count_nonzero((q[0].min(2)<217)&q[1])
                if legacy is not None and (fitted is None or core_count(legacy)>=.98*core_count(fitted)):
                    fitted=legacy
        if fitted is not None:
            rgb,ink_scope,dx,dy,missed=fitted
            repaired_bubbles[key]=(window,rgb,ink_scope,dx,dy,missed)
        elif recovered is not None:
            window,region_mask,ink_scope,divider=recovered
            donor_dividers[window]|=divider
            color_lettering[window]|=ink_scope
            color_keys.append(key)
        elif native_layer is not None:
            window,region_mask,ink_scope,regained=native_layer
            lifted_open[key]=regained
        elif expanded is not None:
            window,region_mask,ink_scope=expanded
        else:
            if edit.get('allow_donor_extension') is True and open_region(region) and added_outline(source,donor,region['bbox_xyxy']):
                pending[key]='当前框含新增边框：请只圈选译字，原字保持'
                protected[window]|=region_mask
                continue
            manual=manual_direct_donor_scope(source,donor,coverage,region,edit,imported=imported)
            if manual is not None:
                _,ink_scope=manual
            else:
                outline=region.get('export_outline')
                if (not legacy_white_outline and imported is not None and outline
                        and region.get('export_kind')=='koharu_bubble'):
                    ink_scope,verified=_ink_scope(source[window],donor[window],region,box,region_mask,with_witness=True)
                    if not verified:
                        repaired=bubble_complete_ink(donor,imported,outline,ink_scope,
                                                     coverage,box,region['bbox_xyxy'])
                        if repaired is not None:
                            rgb,ink_scope,dx,dy,missed=repaired
                            repaired_bubbles[key]=(window,rgb,ink_scope,dx,dy,missed)
                else:
                    ink_scope=_ink_scope(source[window],donor[window],region,box,region_mask)
        ink_scope=ink_scope & ~reserved[window]
        tested=donor[window] if key not in repaired_bubbles else repaired_bubbles[key][1]
        if not np.any((tested.min(axis=2)<225) & ink_scope):
            if np.any((tested.min(axis=2)<225) & region_mask & reserved[window]):
                # A manual owner already supplies these strokes; the
                # oversized detector neighbor must not mask that owner.
                continue
            pending[key]='未在文字安全范围内找到译字，原字保持'
            protected[window]|=region_mask & ~reserved[window]
            continue
        active[window]|=ink_scope
        accepted.add(key)
        footprint.append((key,region,window,region_mask,ink_scope))
    # An explicitly excluded box wins where another selected box overlaps.
    for win,_,allowed,_,_,_ in repaired_bubbles.values():
        donor_dividers[win]&=~allowed
    active &= ~protected & (~(outline_band|donor_dividers) | color_lettering | reserved)
    if repaired_bubbles:
        donor=donor.copy()
        for key,(win,rgb,allowed,_,_,_) in repaired_bubbles.items():
            destination=allowed & active[win]
            donor[win][destination]=rgb[destination]
    ink=255-donor.min(axis=2).astype(np.float32)
    alpha=np.where(active&(ink>17),ink/255.0,0.).astype(np.float32)
    # Unmatte RGB from white, so a pale JPG background is never pasted as a rectangle.
    color=np.clip((donor.astype(np.float32)-255*(1-alpha[...,None]))/
                  np.maximum(.001,alpha[...,None]),0,255).astype(np.uint8)
    for key,(win,_,mask) in title_layers.items():
        # Paste dark ink and its exact enclosed white spaces. The white
        # backing remains bounded to the lettering, not its rectangle.
        e=edits.get(key,{})
        if e.get('ink_fill','auto') in ('auto','white','solid_white') and e.get('ink_face','original')=='original':
            paint=mask&active[win]
            alpha[win][paint]=1.
            color[win][paint]=donor[win][paint]
    requested=np.zeros_like(active); reused=np.zeros_like(active)
    ids=[]; blank=[]; missing=[]
    brush=np.ones((5,5),np.uint8)
    for key,r,window,scope,ink_scope in footprint:
        scope=scope & ~(protected[window]|outline_band[window])
        # Attribute only safe returned ink within this region.
        if not np.any(alpha[window][ink_scope]>.12):
            blank.append(key);continue
        ids.append(key)
        if imported is not None or existing_plate is not None:continue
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
    if existing_plate is not None:
        base=existing_plate
        clear=np.any(base!=source,axis=2)
    elif imported is not None:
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
    # Explicit hollow wins over automatic fills from overlapping detector
    # boxes; overlapping protected areas must never acquire opaque pixels.
    if not legacy_peer_rects and not legacy_white_outline:
        from .roundtrip_sfx_style_groups import coalesce_styles
        footprint,style_aliases=coalesce_styles(donor,footprint,active,edits,ids)
        if style_aliases:
            applied_owners.update(style_aliases)
            ids=[key for key in ids if key not in style_aliases]
    modes={key:validated_ink_fill(edits.get(key,{}).get('ink_fill','auto'))
           for key,_,_,_,_ in footprint}
    hollow=np.zeros_like(active)
    for key,_,window,_,ink_scope in footprint:
        if key in ids and modes[key]=='hollow':
            hollow[window]|=ink_scope
    fills={}
    fill_masks={}
    forced=np.zeros_like(active)
    faces=np.zeros_like(alpha)
    face_counts={}
    face_colors=None
    outline_alpha=np.zeros_like(alpha)
    outlines={}
    direct_ink_scopes={}
    for key,r,window,_,ink_scope in footprint:
        if key not in ids:
            continue
        safe=ink_scope & active[window]
        direct_ink_scopes[key]=(window,safe)
        edit=edits.get(key,{})
        ax,ay,bx,by=r['gemini_context_bbox_xyxy']
        own=np.s_[ay:by,ax:bx]
        width=effective_white_outline_px(edit,r.get('export_kind'),source[own],coverage[own],legacy=legacy_white_outline)
        white_support=None
        face_style=validated_ink_face(edit.get('ink_face','original'))
        if face_style!='original':
            ink_alpha=white_glyph_face(donor[window],safe)
            if width and legacy_white_outline is not True:
                # A white fill and outer stroke must meet without a ring of
                # the backing art between their differently thresholded masks.
                # The body's AA boundary is behind the stroked exterior.
                white_support=ink_alpha>0
                ink_alpha[white_support]=1.
            if face_style=='white_rim':
                if face_colors is None:face_colors=np.full_like(donor,255)
                keyline,tint=original_ink_keyline(donor[window],ink_alpha)
                rim=keyline>0
                a=keyline[rim,None]
                face_colors[window][rim]=np.rint(255.*(1.-a)+tint*a).astype(np.uint8)
            np.maximum(faces[window],ink_alpha,out=faces[window])
            face_counts[key]=int(np.count_nonzero(ink_alpha))
        if width:
            if legacy_white_outline is True:
                crop,owned=window,safe
                border=glyph_white_outline((alpha[window]>.14)&safe,safe,width)
            else:
                crop,owned,border=_direct_white_border(donor,base,coverage,regions,r,
                    window,safe,protected,outline_band,alpha,width,white_support=white_support,
                    inner=not legacy_white_outline and r.get('export_kind')=='tight_sfx' and open_region(r)
                    and face_style=='original',legacy_peer_rects=legacy_peer_rects)
            np.maximum(outline_alpha[crop],border,out=outline_alpha[crop])
            direct_ink_scopes[key]=(crop,owned)
            outlines[key]=int(np.count_nonzero(border))
    for key,r,window,_,ink_scope in footprint:
        mode=modes[key]
        if key not in ids or mode=='hollow' or (mode=='auto' and r.get('export_kind')!='tight_sfx'):
            continue
        safe=ink_scope & active[window] & ~hollow[window]
        if mode in ('white','solid_white'):
            if mode=='solid_white':
                fill=solid_white_counters(donor[window],safe,alpha[window]>.14)
            else:
                fill=bounded_white_fill(donor,window,safe,glyphs=alpha[window]>.16,legacy=legacy_white_fill)
            fills[key]=int(fill.sum())
            if fill.any():fill_masks[key]=(window,fill)
            forced[window]|=fill
            continue
        try:
            old=decode_mask(r.get('cleanup_glyph_mask') or {},(h,w))[window]>0
        except (KeyError,ValueError,TypeError,OverflowError,cv.error):
            continue
        fill=_white_sfx_fill(source[window],donor[window],base[window],old,
                             safe)
        alpha[window][fill]=1.
        color[window][fill]=donor[window][fill]
    # Explicit white takes precedence over an overlapping automatic donor tint.
    face=faces>0
    alpha[face]=faces[face]
    color[face]=255 if face_colors is None else face_colors[face]
    alpha[forced]=1.
    color[forced]=255
    edged=outline_alpha>0
    if edged.any():
        a=alpha[edged]
        under=outline_alpha[edged]*(1-a)
        out=a+under
        color[edged]=np.rint((color[edged]*a[:,None]+255*under[:,None])/out[:,None]).astype(np.uint8)
        alpha[edged]=out
    if not alpha.any():
        if pending:
            raise ValueError('本次未回贴：'+'；'.join(f'{k}：{v}' for k,v in pending.items()))
        raise ValueError('透明导出范围内没有可见回传像素。')
    return dict(cleaned=base,clear=clear,fix_mask=np.zeros_like(clear),fixes=[],
                plans=[],pending=pending,guards={},direct=True,direct_alpha=alpha,direct_rgb=color,
                direct_ids=ids,direct_blank=blank,direct_no_erase=missing,direct_excluded=excluded,direct_protected=protected,direct_fill_pixels=fills,
                direct_color_ids=color_keys,caption_owners=applied_owners,whole_open_text_layers=lifted_open,
                direct_bubble_layout={k:{'offset':[dx,dy],'recovered_core':missed} for k,(_,_,_,dx,dy,missed) in repaired_bubbles.items()},
                direct_ink_scopes=direct_ink_scopes,direct_independent_keys=set(independent),direct_fill_masks=fill_masks,direct_outline_pixels=outlines,direct_face_pixels=face_counts,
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
    return pixels,mask,[dict(id=i,mode='unchecked_white_layer',white_fill_pixels=prepared.get('direct_fill_pixels',{}).get(i,0),
                              white_outline_pixels=prepared.get('direct_outline_pixels',{}).get(i,0),
                              white_face_pixels=prepared.get('direct_face_pixels',{}).get(i,0)) for i in prepared['direct_ids']],prepared.get('pending',{})
