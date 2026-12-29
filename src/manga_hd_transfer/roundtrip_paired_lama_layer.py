"""Verified paired-image LaMa clean plate + independently matted donor ink.

No donor-paper pixels are copied into the clean plate or the ink layer.
Conservative first version: reliable neutral dark lettering with light collar;
unverified colored/light lettering remains a manual-reviewed LaMa task.
"""
from __future__ import annotations
from pathlib import Path

import cv2 as cv
import numpy as np
import hashlib,json
from .roundtrip_paired_mask import _grow,_support,_unchanged_glyph,_stroke_radius,_antialiased_rim,_flat_field
from .roundtrip_lama import _same_raster,run_lama
from .roundtrip_composite import read,mask_for
from .roundtrip_geometry import validate,bounds
from .roundtrip_area_budget import within_roi_budget


def _matte_dark_ink(gray,raw,scope,*,margin=3):
    # Native instance evidence gates connected dark cores. Reject texture and
    # stray art without a light collar instead of keying the whole crop.
    gate=_grow(raw,max(3,min(10,int(margin))))&scope
    dark=(gray<155)&gate
    n,labels,stats,_=cv.connectedComponentsWithStats(dark.astype(np.uint8),8)
    kept=[]
    for i,(x,y,w,h,area) in enumerate(stats[1:],1):
        if area<4:continue
        l,t=max(0,x-3),max(0,y-3);r,b=min(gray.shape[1],x+w+3),min(gray.shape[0],y+h+3)
        sl=np.s_[t:b,l:r];part=labels[sl]==i
        if np.count_nonzero(part&raw[sl])<max(3,area*.50):continue
        collar=_grow(part,3)&~part
        if not collar.any() or np.mean(gray[sl][collar]>195)<.45:continue
        depth=cv.distanceTransform(part.astype(np.uint8),cv.DIST_L2,5).max(initial=0.)
        if depth<1.35 and area>12:continue
        kept.append(i)
    ink=np.isin(labels,kept)
    if ink.sum()<20 or ink.sum()<.72*np.count_nonzero(dark):
        raise ValueError('独立黑字蒙版证据不足，请使用逐框 LaMa 核对。')
    face=np.clip((218.-gray.astype(np.float32))/115.,0.,1.)*_grow(ink,1)
    return ink,face.astype(np.float32)


def _complete_glyph_components(gray,raw,scope,ink,*,margin=12):
    """A partial detector mask may cut a real donor stroke or punctuation.
    Recover only actual connected dark components with strong seed evidence,
    bright collar and bounded expansion; never close holes or redraw a shape.
    """
    limit=max(4,min(14,int(margin)))
    raw_near=_grow(raw,limit)
    ink_near=_grow(ink,limit+3)
    radius=_stroke_radius(ink)
    n,ids,stats,_=cv.connectedComponentsWithStats(((gray<155)&scope).astype(np.uint8),8)
    result=ink.copy()
    for k,(x,y,w,h,area) in enumerate(stats[1:],1):
        if area<6:continue
        l,t=max(0,x-3),max(0,y-3);r,b=min(gray.shape[1],x+w+3),min(gray.shape[0],y+h+3)
        sl=np.s_[t:b,l:r];component=ids[sl]==k
        if np.any(component&~raw_near[sl]):continue
        collar=_grow(component,3)&~component
        if not collar.any():continue
        light=float(np.mean(gray[sl][collar]>195))
        overlap=int(np.count_nonzero(component&ink[sl]))
        seeded=overlap>=6 and overlap/area>=.62 and light>=.70
        dot=(8<=area<=max(36,6*radius*radius) and min(w,h)>=3 and max(w,h)<=2*min(w,h)
             and np.count_nonzero(component&raw[sl])/area>=.35 and light>=.72
             and np.any(component&ink_near[sl]))
        if seeded or dot:result[sl]|=component
    return result,np.clip((218.-gray.astype(np.float32))/115.,0.,1.)*_grow(result,1)


def _recover_missing_strokes(gray,raw,scope,ink,prior_authorized,*,margin=3):
    """Recover independently observed dark glyph components rejected by collar filtering.

    Fine disconnected interior radicals and parallel short lines may have a
    narrow bright separation, rather than the 3px light collar of an isolated
    glyph. A second pass accepts only original donor connected dark pixels
    with strong instance support and nearby verified ink. No hole is filled;
    isolated art or pale background without a dark core remains excluded.
    """
    radius=float(max(1.,_stroke_radius(ink)))
    raw_near=_grow(raw,max(2,min(5,int(margin))))
    near=cv.distanceTransform((~ink).astype(np.uint8),cv.DIST_L2,5)
    n,labels,stats,_=cv.connectedComponentsWithStats(((gray<155)&scope).astype(np.uint8),8)
    recovered=np.zeros_like(ink)
    details=[]
    # An interior radical can sit inside the outer stroke's counter, where
    # a broad collar is mostly other genuine ink. Only *observed dark*
    # components with their own local separation can be recovered there.
    holes=np.zeros(ink.shape,np.uint8)
    cs,hierarchy=cv.findContours(ink.astype(np.uint8),cv.RETR_CCOMP,cv.CHAIN_APPROX_SIMPLE)
    if hierarchy is not None:
        for j,c in enumerate(cs):
            if hierarchy[0,j,3]>=0:cv.drawContours(holes,[c],-1,1,cv.FILLED)
    holes=(holes>0)&~ink
    dim_limit=max(10.,min(48.,12.*radius+10.))
    area_limit=max(18.,min(300.,14.*(radius+1.)**2))
    for j,(x,y,w,h,area) in enumerate(stats[1:],1):
        if not (3<=area<=area_limit) or max(w,h)>dim_limit:continue
        l,t=max(0,x-3),max(0,y-3);r,b=min(gray.shape[1],x+w+3),min(gray.shape[0],y+h+3)
        sl=np.s_[t:b,l:r];component=labels[sl]==j
        old=ink[sl]&component
        if old.any():continue  # existing connected-component completion is authoritative
        if np.any(component&~raw_near[sl]):continue
        if float(near[sl][component].min())>max(3.5,min(5.,radius*2.)):continue
        values=gray[sl][component]
        if float(np.percentile(values,20))>78.:continue
        overlap=float(np.count_nonzero(component&raw[sl]))/area
        collar=_grow(component,3)&~component
        if not collar.any():continue
        light=float(np.mean(gray[sl][collar]>195))
        prior=float(np.count_nonzero(component&prior_authorized[sl]))/area
        # Narrow inner components can have neighboring black strokes in their
        # 3px ring; signal from the instance mask must then be very strong.
        strong=overlap>=.65 and light>=.33
        # A disconnected stroke wholly inside an existing glyph contour may
        # lose its supplied white collar under different interpolation.
        # Establish independent observed dark-vs-light separation instead of
        # requiring a fixed white fraction, and never paint the empty hole.
        ring1=_grow(component,1)&~component
        nested=(overlap>=.65 and float(np.mean(holes[sl][component]))>=.90
                and ring1.any() and float(np.median(gray[sl][ring1]))>=154.
                and float(np.median(gray[sl][ring1])-np.percentile(values,20))>=85.)
        # Border-crossing slivers need stronger collar and old authority.
        within=overlap>=.25 and prior>=.88 and light>=.65 and near[sl][component].min()<=2.5
        if not (strong or nested or within):continue
        recovered[sl]|=component
        details.append(dict(pixels=int(area),model_overlap=round(overlap,4),light_collar=round(light,4),prior_overlap=round(prior,4),nested_dark_evidence=bool(nested)))
    return recovered,details


def _contrast_face(face,gray,ink,halo,prior_authorized,variant):
    """Strengthen observed weak antialias ink, without expanding the matte.

    A directional bridge requires *observed* dark donor evidence in the
    candidate pixel AND opposing established stroke neighbours. Closed
    true counters are excluded. There is no closing, fill or copied paper.
    """
    # Amount of confidence in the source gray itself. Do not amplify
    # negligible JPEG fringe. On meaningful dark strokes gamma lifts
    # contrast modestly, never mapping gray to black by hard threshold.
    confidence=np.clip((face-.16)/.32,0.,1.)
    confidence=confidence*confidence*(3.-2.*confidence)
    def gamma(power):
        return face+(np.power(np.maximum(face,0.),power)-face)*confidence
    if variant=='gamma':return gamma(.70).astype(np.float32)*prior_authorized
    darkness=face*halo
    pad=np.pad(darkness,1,mode='constant');h,w=face.shape
    # Two opposite directional neighbours must support a stroke ridge.
    bridge=np.maximum.reduce([
        np.minimum(pad[0:h,1:w+1],pad[2:h+2,1:w+1]),
        np.minimum(pad[1:h+1,0:w],pad[1:h+1,2:w+2]),
        np.minimum(pad[0:h,0:w],pad[2:h+2,2:w+2]),
        np.minimum(pad[0:h,2:w+2],pad[2:h+2,0:w])])
    # A legitimate counter is protected regardless of how close nearby
    # strokes are. Neither this mask nor the stroke is ever hole-filled.
    holes=np.zeros(ink.shape,np.uint8)
    cs,hierarchy=cv.findContours(ink.astype(np.uint8),cv.RETR_CCOMP,cv.CHAIN_APPROX_SIMPLE)
    if hierarchy is not None:
        for j,c in enumerate(cs):
            if hierarchy[0,j,3]>=0:cv.drawContours(holes,[c],-1,1,cv.FILLED)
    holes=(holes>0)&~ink
    # Only source-confirmed neutral gray pixels with some ink (not white
    # apertures or donor paper); cap per-pixel reinforcement at 0.17.
    weak=(face>=.26)&(face<=.78)&(gray<=184.)&halo&prior_authorized&~holes
    ridge=np.where(weak,np.maximum(face,np.minimum(bridge*.86,face+.17)),face)
    if variant=='ridge':return ridge.astype(np.float32)*prior_authorized
    if variant in ('hybrid','restore'):
        g=gamma(.78 if variant=='hybrid' else .84)
        return np.maximum(g,ridge).astype(np.float32)*prior_authorized
    return face

def _local_plan(src,donor,r,row,*,high_contrast=False,smart_outline=False,faithful_face=False,face_variant=None):
    H,W=src.shape[:2];key=row['id']
    clear=validate(row['clear'],W,H);take=validate(row['donor'],W,H)
    a,b,c,d=bounds(clear);e,f,g,i=bounds(take)
    # Add read-only context for polarity/flat-field proof; all changes remain
    # confined to the actual reviewed masks and donor scope.
    l,t,R,B=max(0,min(a,e)-20),max(0,min(b,f)-20),min(W,max(c,g)+20),min(H,max(d,i)+20)
    if not within_roi_budget(R-l,B-t):raise ValueError('局部 LaMa 范围超过预算。')
    o=mask_for(src.shape,clear)>0;v=mask_for(src.shape,take)>0
    if _same_raster(src,donor,o&v):raise ValueError('原译字形接近，保留原图。')
    old=_support(r.get('cleanup_glyph_mask'),(H,W),o,key);new=_support(r.get('donor_glyph_mask'),(H,W),v,key)
    sl=np.s_[t:B,l:R];oo,vv=o[sl],v[sl];old,new=old[sl],new[sl]
    a,z=src[sl],donor[sl]
    ag,zg=cv.cvtColor(a,cv.COLOR_RGB2GRAY),cv.cvtColor(z,cv.COLOR_RGB2GRAY)
    if _unchanged_glyph(ag,zg,old,new):raise ValueError('字形相同，保留高清原图。')
    # This mode must preserve rather than arbitrarily flatten colored text.
    if np.percentile(np.ptp(z[new],axis=1),95)>12:
        raise ValueError('彩色字形请使用原有逐框取字与清底模式。')
    grid=r['cleanup_glyph_mask']['canvas'];step=max(H/max(1,grid[0]),W/max(1,grid[1]))
    radius=max(4,min(12,round(step*.9)+2))
    clean=_grow(old,radius)&oo
    if clean.sum()<16 or clean.sum()>.87*oo.sum():raise ValueError('原字蒙版过大或不足，请调整清字框。')
    donor_grid=r['donor_glyph_mask']['canvas'];donor_step=max(H/max(1,donor_grid[0]),W/max(1,donor_grid[1]))
    ink,face=_matte_dark_ink(zg,new,vv,margin=3)
    try:
        extended,extended_face=_matte_dark_ink(zg,new,vv,margin=max(3,min(10,round(donor_step*.85)+2)))
        if (np.count_nonzero(extended&ink)>=.97*ink.sum() and ink.sum()<=extended.sum()<=1.25*ink.sum()):
            ink,face=extended,extended_face
    except ValueError:pass  # reject risky background admission; keep confident baseline glyphs
    ink,face=_complete_glyph_components(zg,new,vv,ink,margin=max(6,min(14,round(donor_step)+5)))
    black=_flat_field(ag,dark=True)
    old_white=(ag>210)&old&black
    # Where no proven dark field is available, the original white collar near
    # model-backed dark strokes gives a bounded estimate of outline radius.
    if not old_white.any():old_white=(ag>210)&old&_grow((ag<90)&old,5)
    gr=_stroke_radius(ink);rr=_stroke_radius(old_white)
    lo=float(np.clip(.85*gr,1.5,3.5));hi=float(np.clip(1.35*gr+3.,6.,9.))
    width=float(np.clip(1.75*rr if rr else gr+1.5,lo,hi))
    paper_white=_flat_field(zg,dark=False)
    # On a textured neutral donor, infer its genuine white collar from a
    # consecutive run of bright pixels around the observed black glyph core.
    # The flat-white page region is excluded, so paper cannot inflate width.
    dist=cv.distanceTransform((~ink).astype(np.uint8),cv.DIST_L2,5)
    witness=(~paper_white)&_grow(new,10)&vv
    collar_extent=0
    for k in range(2,10):
        band=witness&(dist>=k-.5)&(dist<k+.5)
        if band.sum()<40 or float(np.mean(zg[band]>210))<.88:break
        collar_extent=k
    if collar_extent>=3:width=max(width,min(9.,float(collar_extent)))
    mismatch=black&paper_white&_grow(old|new,6)
    manual_width=row.get('white_outline_px')
    if manual_width is not None and (type(manual_width) is not int or not 0<=manual_width<=16):
        raise ValueError('白边宽度必须为自动或 0–16 原图像素。')
    # Explicit per-frame white rim is a deliberate black-letter/white-outline
    # override, and takes precedence over the optional whole-box white style.
    uniform_white=bool(manual_width is None and high_contrast and mismatch.sum()>=max(100,int((old|new).sum()*.05)))
    if uniform_white:width=float(np.clip(gr*1.05,2.,4.5))
    if smart_outline and manual_width is None and not uniform_white:
        # Open-background Smart Direct follows the measured original/donor rim,
        # with a small bounded contrast reinforcement, not a fixed page-wide width.
        width=float(np.clip(width*1.18,lo,hi))
    if manual_width is not None:width=float(manual_width)
    rim=_antialiased_rim(ink,width) if width>0 else np.zeros(ink.shape,np.float32)
    # The rim must not be clipped by the donor take-scope: a tight take
    # box truncated the white edge where glyphs touched its border.
    # The band itself (<=width from ink, inside the 20px ROI context)
    # is the bound; plan conflict checks still guard neighbours.
    face*=vv
    # Estimate original neutral pigments rather than copying any donor-paper
    # color. Premultiplied alpha prevents a fringe during later compositing.
    pigment=float(np.clip(np.percentile(zg[ink],12),0.,30.))
    face_color=249. if uniform_white else pigment
    rim_color=pigment if uniform_white else 249.
    recovery_details=[]
    if faithful_face and not uniform_white:
        # The donor's neutral dark glyph has already passed instance, collar and
        # component checks. Inverse-matte the *observed* antialias values against
        # the white stroke surround instead of saturating every gray<103 to black.
        # Only the original physically verified one-pixel glyph fringe is eligible.
        # This cannot paint donor art, nor close any aperture by morphological fill.
        halo=_grow(ink,1)&vv
        # Preserve byte-quantized authorization exactly, even where the
        # old distance-field rim has only subpixel coverage.
        prior_authorized=np.rint((rim+(1.-rim)*face)*255.)>0.
        gray=zg.astype(np.float32)
        # White rim is a known rendering color; a dark pixel below the estimated
        # darkest pigment is carried as observed, avoiding quantized black cores.
        if face_variant=='restore':
            recovered,recovery_details=_recover_missing_strokes(zg,new,vv,ink,prior_authorized,
                                                                  margin=max(2,min(5,round(donor_step))))
            # A new observed stroke's antialias fringe must stay within
            # the original backed donor instance and have actual dark-gray
            # evidence. No new white region, rim or clear mask is synthesized.
            fringe=_grow(recovered,1)&_grow(new,1)&vv&(gray<218.)
            halo|=fringe|recovered
            prior_authorized|=fringe|recovered
        face_color=np.minimum(gray,pigment)
        face=np.clip((249.-gray)/np.maximum(249.-face_color,1.),0.,1.)*halo
        # Preserve unpainted closed counter interiors and don't introduce
        # faint/JPEG shadow pixels in transparent parts of the original matte.
        face*=((rim>0.) | ink | (gray<218.))&prior_authorized
        face=face.astype(np.float32)
        if face_variant:
            face=_contrast_face(face,gray,ink if face_variant!='restore' else (ink|recovered),halo,prior_authorized,face_variant)
            if face_variant=='restore':
                # Restore the actual dark donor raster inside a verified
                # previously omitted connected stroke, as binary Direct
                # would do. The antialias fringe remains inverse-matted.
                # Do not weaken it by placing a semitransparent gray face
                # over the newly textured clean plate.
                face[recovered]=1.
                face_color[recovered]=gray[recovered]
    opacity=(rim+(1.-rim)*face).astype(np.float32)
    premul=(rim_color*rim*(1.-face)+face_color*face)
    if opacity.sum()<20:raise ValueError('没有可用独立译字层。')
    # This is a strictly local flat-tone correction on the model output,
    # not a replacement for LaMa on the textured hair or line art.
    neutral=bool(np.max(np.ptp(a,axis=2))<=12)
    dark_fix=(black&clean) if neutral else np.zeros_like(clean)
    tone=int(np.median(ag[black&(ag<=14)])) if dark_fix.any() else 0
    return dict(id=key,rect=(l,t,R,B),clean=clean,opacity=opacity,premul=premul,flat=dark_fix,tone=tone,
                neutral=neutral,width=width,tone_style='uniform_white' if uniform_white else (('recovered_stroke_face' if face_variant=='restore' else 'grayscale_donor_face') if faithful_face else 'faithful_dark_rim'),
                recovered_components=recovery_details, recovered_px=sum(x['pixels'] for x in recovery_details),
                recovered_opaque_px=sum(x['pixels'] for x in recovery_details),
                white_outline_px=manual_width,ink_px=int(np.count_nonzero(ink)),matte_support_px=int(np.count_nonzero(opacity)))


def render(src,donor,regions,edits,*,stopped=lambda:False,selected_only=False,high_contrast=False,inpaint=None,smart_outline=False,faithful_face=False,face_variant=None):
    """Plan scopes first, then exactly one mask-only model call for valid rows."""
    if src.shape!=donor.shape or src.ndim!=3 or src.shape[2]!=3:raise ValueError('供图尺寸不一致。')
    H,W=src.shape[:2];by_id={r['id']:r for r in regions};plans=[];pending={};seen=set()
    for row in edits:
        if stopped():return None
        key=row.get('id','')
        if row.get('no_paste') or row.get('auto_covered') or (selected_only and not row.get('approved')):continue
        if key in seen:pending[key]='重复区域 ID，拒绝。';continue
        seen.add(key)
        r=by_id.get(key)
        try:
            if not r or r.get('focus_review') or row.get('focus_review'):raise ValueError('未知或待复核区域。')
            plans.append(_local_plan(src,donor,r,row,high_contrast=high_contrast,smart_outline=smart_outline,faithful_face=faithful_face,face_variant=face_variant))
        except (KeyError,TypeError,ValueError,cv.error) as e:pending[key]=str(e)
    # Conflict is symmetric, never dependent on scan order.
    for idx,p in enumerate(plans):
        l,t,r,b=p['rect'];m=p['clean']|(p['opacity']>0)
        for q in plans[idx+1:]:
            L,T,R,B=q['rect'];x,y,u,v=max(l,L),max(t,T),min(r,R),min(b,B)
            if x<u and y<v:
                n=q['clean']|(q['opacity']>0)
                if np.any(m[y-t:v-t,x-l:u-l]&n[y-T:v-T,x-L:u-L]):
                    pending[p['id']]=pending[q['id']]='独立蒙版交叠，请复核。'
    plans=[p for p in plans if p['id'] not in pending]
    if not plans:return dict(output=None,pending=pending)
    mask=np.zeros((H,W),bool)
    for p in plans:
        l,t,r,b=p['rect'];mask[t:b,l:r]|=p['clean']
    if stopped():return None
    filled,diagnostics=(inpaint(src,mask) if inpaint is not None else run_lama(src,mask,crop_margin=112))
    if not diagnostics.get('real_inference') or filled.shape!=src.shape or filled.dtype!=src.dtype or np.any(filled[~mask]!=src[~mask]):
        raise RuntimeError('LaMa 没有真实运行或清底蒙版外像素变化，拒绝保存。')
    if stopped():return None
    base=filled.copy();auth=mask.copy();rgba=np.zeros((H,W,4),np.uint8);entries=[]
    for p in plans:
        l,t,r,b=p['rect'];sl=np.s_[t:b,l:r];clean=p['clean']
        if p['neutral']:
            gray=cv.cvtColor(base[sl],cv.COLOR_RGB2GRAY)
            base[sl][clean]=gray[clean,None]
        if p['flat'].any():base[sl][p['flat']]=p['tone']
        alpha=p['opacity'];premul=p['premul']
        color=np.rint(premul/np.maximum(alpha,1e-8)).clip(0,255).astype(np.uint8)
        # RGBA is straight-alpha for portability; render from the same
        # quantized bytes so the saved layer can exactly reproduce the result.
        rgba[sl][alpha>0,:3]=np.repeat(color[...,None],3,axis=2)[alpha>0]
        rgba[sl][alpha>0,3]=np.rint(alpha[alpha>0]*255).astype(np.uint8)
        auth[sl]|=rgba[sl][...,3]>0
        entries.append(dict(id=p['id'],backend='lama_manga_independent_layer',real_inference=True,
                            tone_style=p['tone_style'],old_mask_px=int(clean.sum()),ink_px=p['ink_px'],
                            donor_alpha_px=int(np.count_nonzero(rgba[sl][...,3])),outline_width=p['width'],white_outline_px=p['white_outline_px'],
                            flat_black_corrected_px=int(p['flat'].sum()),recovered_components=p.get('recovered_components',[]),recovered_px=p.get('recovered_px',0),recovered_opaque_px=p.get('recovered_opaque_px',0)))
    # Transparent pixels carry no hidden paper data. Rounding is exactly the
    # same as a standard source-over operation with the stored alpha.
    rgba[rgba[...,3]==0,:3]=0
    al=rgba[...,3].astype(np.float32)/255.
    out=np.rint(base.astype(np.float32)*(1.-al[...,None])+rgba[...,:3].astype(np.float32)*al[...,None]).clip(0,255).astype(np.uint8)
    if np.any(base[~mask]!=src[~mask]) or np.any(out[~auth]!=src[~auth]):raise RuntimeError('底图或字层越出授权蒙版。')
    if stopped():return None
    return dict(output=out,base=base,layer=rgba,mask=mask,authorized=auth,pending=pending,entries=entries,diagnostics=diagnostics)


def _mask_digest(mask):
    # Shape is included to prevent equal flattened byte strings from different
    # canvases being mistaken for the same authorized repair.
    return hashlib.sha256(np.asarray(mask.shape,dtype=np.int64).tobytes()+np.ascontiguousarray(mask,dtype=np.uint8).tobytes()).hexdigest()


def _cached_inpaint(src,mask,candidates,source_sha,return_sha,aligned_sha,stopped):
    from . import roundtrip_service as service
    if stopped():raise RuntimeError('操作已停止。')
    key=_mask_digest(mask)
    for path in candidates:
        try:
            if not path.is_file():continue
            record=json.loads(path.with_suffix('.json').read_text(encoding='utf-8'))
            if (record.get('mode') not in ('lama_independent_layer','smart_direct') or not record.get('real_inference')
                or record.get('model_mask_sha256')!=key or record.get('source_sha256')!=source_sha
                or record.get('return_sha256')!=return_sha or record.get('aligned_sha256')!=aligned_sha):continue
            name=record.get('clean_name')
            if not isinstance(name,str) or Path(name).name!=name:continue
            artifact=path.parent/name
            if artifact.is_symlink() or not artifact.is_file() or service.sha(artifact)!=record.get('clean_sha256'):continue
            plate=read(artifact)
            if plate.shape!=src.shape or np.any(plate[~mask]!=src[~mask]):continue
            return plate,{'backend':'lama-manga','real_inference':True,'reused_verified_clean':True}
        except (OSError,ValueError,TypeError,KeyError):continue
    return run_lama(src,mask,crop_margin=112)


def preview(jp,cn,registered,meta,edits,out,*,stopped=lambda:False,selected_only=False,high_contrast=False):
    from . import roundtrip_service as service
    jp,cn=Path(jp),Path(cn);aligned=Path(registered['path'])
    def verified():
        return (service.sha(jp)==meta['source_sha256'] and service.sha(cn)==registered['return_sha256'] and service.sha(aligned)==registered['aligned_sha256'])
    if (not verified() or registered.get('metrics',{}).get('origin') not in {'imported_project','workspace_cache','reverified_project_pair'}):
        raise ValueError('LaMa 独立字层需要已验证的同页原图/供图。')
    src,donor=read(jp),read(aligned)
    if [src.shape[1],src.shape[0]]!=[meta.get('width'),meta.get('height')]:raise ValueError('原图尺寸已变化。')
    cache_paths=[service.workspace_path(out,Path('04_一键预览')/(jp.stem+suffix+'.png')) for suffix in ('-lama-layer','-lama-layer-white')]
    def cached(src_,mask):
        return _cached_inpaint(src_,mask,cache_paths,meta['source_sha256'],registered['return_sha256'],registered['aligned_sha256'],stopped)
    result=render(src,donor,meta['regions'],edits,stopped=stopped,selected_only=selected_only,high_contrast=high_contrast,inpaint=cached)
    if result is None:return None,{}
    if result.get('output') is None:return None,result['pending']
    if stopped() or not verified():raise ValueError('处理期间输入已变化或停止。')
    prefix=jp.stem+('-lama-layer-white' if high_contrast else '-lama-layer')
    paths={kind:service.workspace_path(out,Path('04_一键预览')/(prefix+suffix+'.png')) for kind,suffix in [('output',''),('base','-clean'),('layer','-ink')]}
    if any(x.resolve() in {jp.resolve(),cn.resolve(),aligned.resolve()} for x in paths.values()):raise ValueError('预览不能覆盖原始输入。')
    for kind,path in paths.items():service.save_png(path,result[kind])
    # Publish the manifest only after all 3 outputs exist, so abandoned partial
    # files can never be mistaken for a verified review result.
    service.save_document(service.workspace_sidecar(out,paths['output']),dict(
        approved_for_publication=False,mode='lama_independent_layer',regions=result['entries'],pending=result['pending'],outside_changed=0,
        source_sha256=meta['source_sha256'],return_sha256=registered['return_sha256'],aligned_sha256=registered['aligned_sha256'],
        output_sha256=service.sha(paths['output']),clean_name=paths['base'].name,clean_sha256=service.sha(paths['base']),
        ink_name=paths['layer'].name,ink_sha256=service.sha(paths['layer']),model_mask_px=int(result['mask'].sum()),model_mask_sha256=_mask_digest(result['mask']),
        reused_verified_clean=bool(result['diagnostics'].get('reused_verified_clean')),
        selected_only=bool(selected_only),high_contrast_requested=bool(high_contrast),real_inference=True))
    return paths['output'],result['pending']
