"""Local raster-transfer preview for verified same-page JP/CN pairs.

Independent from LaMa and the transparent-lettering workflow. Only physical
pixel evidence within reviewed scopes can be changed; no rectangle fallback.
This mode deliberately copies donor pixels (including the immediate glyph
background), rather than claiming to reconstruct or vectorize the lettering.
"""
from __future__ import annotations
from pathlib import Path

import cv2 as cv
import numpy as np
from .koharu_mask_codec import decode_mask
from .roundtrip_composite import mask_for, read
from .roundtrip_geometry import validate, bounds
from .roundtrip_lama import _same_raster
from .roundtrip_area_budget import within_roi_budget


def _grow(m,r):
    return cv.dilate(m.astype(np.uint8),cv.getStructuringElement(cv.MORPH_ELLIPSE,(2*r+1,2*r+1)))>0


def _support(payload,shape,scope,region_id):
    if not payload:
        raise ValueError(f'{region_id} 缺少字形蒙版，请重新检测；未使用整框代替。')
    raw=decode_mask(payload,shape)>0
    support=raw&scope
    if support.sum()<12 or support.sum()>.86*scope.sum():
        raise ValueError(f'{region_id} 字形蒙版不足或疑似整块背景。')
    if float(support.sum())/max(1,int(raw.sum()))<.70:
        raise ValueError(f'{region_id} 已调整的选区截断原检测蒙版，请重新检测。')
    return support


def _edge_admit(gray,seed,scope,radius):
    """Grow the model's coarse mask by nearby connected very-dark/light ink.
    Limit growth by both distance and user scope; never flood-fill brightness.
    """
    vicinity=_grow(seed,radius)&scope
    strong=((gray<=55)|(gray>=225))&vicinity
    count,labels,stats,_=cv.connectedComponentsWithStats(strong.astype(np.uint8),8)
    touched=np.unique(labels[seed&strong]);touched=touched[touched!=0]
    extra=np.isin(labels,touched)&strong if len(touched) else np.zeros_like(seed)
    return (seed|extra)&scope


def _unchanged_glyph(ag,zg,old,new):
    overlap=int(np.count_nonzero(old&new))/max(1,int(np.count_nonzero(old|new)))
    if overlap<.80:return False
    def iou(p,q):
        return int(np.count_nonzero(p&q))/max(1,int(np.count_nonzero(p|q)))
    dark=iou((ag<85)&old,(zg<85)&new)
    light=iou((ag>210)&old,(zg>210)&new)
    support=_grow(old|new,3)
    a,b=ag[support].astype(float),zg[support].astype(float)
    if len(a)<20 or min(a.std(),b.std())<10:return False
    return max(dark,light)>.83 and float(np.corrcoef(a,b)[0,1])>.88


def _flat_field(gray, *, dark):
    """Infer only an extensive flat-paper component attached to the ROI edge.

    Its exterior contour encloses letter holes without changing the letter
    layer itself. An isolated dark/bright graphic or a halftone is not paper.
    """
    seed=gray<=14 if dark else gray>=244
    if np.mean(seed)<.13:return np.zeros(gray.shape,bool)
    n,labels,stats,_=cv.connectedComponentsWithStats(seed.astype(np.uint8),8)
    edge_ids=np.unique(np.concatenate((labels[0],labels[-1],labels[:,0],labels[:,-1])))
    result=np.zeros(gray.shape,np.uint8)
    for i in edge_ids:
        if i==0 or stats[i,4]<max(140,.10*gray.size):continue
        component=labels==i
        solid=cv.erode(component.astype(np.uint8),np.ones((5,5),np.uint8))>0
        if solid.sum()<.55*component.sum():continue
        touched=sum(bool(component[q].any()) for q in (np.s_[0,:],np.s_[-1,:],np.s_[:,0],np.s_[:,-1]))
        if touched<2:continue
        # Closing bridges only <=2px interruptions. Fill holes of proven
        # connected paper; do not extend outside its exterior boundary.
        clean=cv.morphologyEx(component.astype(np.uint8),cv.MORPH_CLOSE,np.ones((3,3),np.uint8))
        contours,_=cv.findContours(clean,cv.RETR_EXTERNAL,cv.CHAIN_APPROX_SIMPLE)
        cv.drawContours(result,contours,-1,255,cv.FILLED)
    return result>0


def _stroke_radius(mask):
    if not mask.any():return 0.
    d=cv.distanceTransform(mask.astype(np.uint8),cv.DIST_L2,5)
    ridge=(d>=cv.dilate(d,np.ones((3,3),np.uint8))-.01)&mask
    return float(np.median(d[ridge])) if ridge.any() else 0.


def _antialiased_rim(ink, width):
    """Euclidean outline derived once from glyph geometry (not paper pixels).

    On closed counters the rim width is capped by local aperture radius;
    leave a dark center instead of filling the entire original hole.
    """
    if not ink.any():return np.zeros(ink.shape,np.float32)
    dist=cv.distanceTransform((~ink).astype(np.uint8),cv.DIST_L2,5)
    # Complete rim: full strength to nominal width (was width+.45, only
    # ~45% white at the nominal edge, breaking up over dark art), and
    # counters/inter-stroke channels get the same band as the exterior
    # (deep counter centres stay open because centre depth > width).
    alpha=np.clip(width+1.-dist,0.,1.).astype(np.float32)
    contours,hierarchy=cv.findContours(ink.astype(np.uint8),cv.RETR_CCOMP,cv.CHAIN_APPROX_SIMPLE)
    if hierarchy is not None:
        holes=np.zeros(ink.shape,np.uint8)
        for i,c in enumerate(contours):
            if hierarchy[0,i,3]>=0:cv.drawContours(holes,[c],-1,255,cv.FILLED)
        holes=(holes>0)&~ink
        n,ids,stats,_=cv.connectedComponentsWithStats(holes.astype(np.uint8),8)
        for i,(x,y,w,h,_) in enumerate(stats[1:],1):
            sl=np.s_[y:y+h,x:x+w];inside=ids[sl]==i
            radius=float(dist[sl][inside].max(initial=0.))
            # Leave >=0.7px dark center (or proportional for tiny apertures).
            limit=max(0.,min(width,radius))
            local=np.clip(limit+1.-dist[sl],0.,1.)
            alpha[sl][inside]=local[inside]
    return alpha


def _whole_group_white(z,zg,raw_new,physical,scope,mismatch,tone):
    """Opt-in uniform white glyphs with dark outline, only in a verified
    mixed-paper region. Keep actual donor glyph shapes and counter centers.
    """
    gate=_grow(raw_new,2)&scope
    dark=(zg<155)&gate
    n,labels,stats,_=cv.connectedComponentsWithStats(dark.astype(np.uint8),8)
    chosen=[]
    for i,(x,y,w,h,area) in enumerate(stats[1:],1):
        if area<4:continue
        l,t=max(0,x-3),max(0,y-3);r,b=min(zg.shape[1],x+w+3),min(zg.shape[0],y+h+3)
        sl=np.s_[t:b,l:r];component=labels[sl]==i
        if np.count_nonzero(component&raw_new[sl])<max(3,area*.50):continue
        collar=_grow(component,3)&~component
        if not collar.any() or np.mean(zg[sl][collar]>195)<.45:continue
        depth=cv.distanceTransform(component.astype(np.uint8),cv.DIST_L2,5).max(initial=0)
        if depth<1.35 and area>12:continue
        chosen.append(i)
    ink=np.isin(labels,chosen)
    if ink.sum()<20 or ink.sum()<.72*np.count_nonzero(dark):return None
    radius=_stroke_radius(ink)
    outline=_antialiased_rim(ink,float(np.clip(radius*1.05,2.0,4.5)))
    face=np.clip((218.-zg.astype(np.float32))/115.,0.,1.)*_grow(ink,1)
    # Only physical, model-backed, user-authorized support can be painted.
    gate=physical&scope
    outline*=gate;face*=gate
    result=z.astype(np.float32).copy()
    result[mismatch]=tone
    result*=1.-outline[...,None]
    result=result*(1.-face[...,None])+249.*face[...,None]
    return np.rint(result).astype(np.uint8)


def _preserve_dark_paper(a,z,ag,zg,old,new,physical,scope,raw_new=None,high_contrast=False,diagnostics=None):
    """Recover coherent ink + anti-aliased stroke on proven polarity changes.

    The tone correction handles old background only; the foreground is
    reconstructed independently from donor darkness and one measured stroke
    width, including a narrow transition band across the paper boundary.
    """
    if diagnostics is not None:diagnostics['tone_style']='direct_raster'
    if np.max(np.ptp(a,axis=2))>12 or np.max(np.ptp(z,axis=2))>12:return z
    black=_flat_field(ag,dark=True);white=_flat_field(zg,dark=False)
    mismatch=black&white&physical&scope
    if int(mismatch.sum())<max(100,int(physical.sum()*.05)):return z
    # Dark foreground is measured inside model support and donor flat-white
    # proof (or a 5px collar). Do not admit any unrelated dark paper objects.
    seed=new if raw_new is None else raw_new
    gate=_grow(seed,3)&_grow(white,2)&scope
    ink=(zg<150)&gate
    n,labels,stats,_=cv.connectedComponentsWithStats(ink.astype(np.uint8),8)
    chosen=[]
    near_mismatch=_grow(mismatch,4)
    for i,(x,y,w,h,area) in enumerate(stats[1:],1):
        if area<4:continue
        sl=np.s_[y:y+h,x:x+w];component=labels[sl]==i
        # Only strokes that are supported by the model and reach the
        # proven dark-paper transition are allowed to synthesize a border.
        if np.count_nonzero(component&seed[sl])<max(3,area*.45):continue
        if not np.any(component&near_mismatch[sl]):continue
        chosen.append(i)
    ink=np.isin(labels,chosen)
    if ink.sum()<20:return z
    tone=int(np.median(ag[black&(ag<=14)])) if np.any(black&(ag<=14)) else 0
    if high_contrast:
        alternative=_whole_group_white(z,zg,seed,physical,scope,mismatch,tone)
        if alternative is not None:
            if diagnostics is not None:diagnostics['tone_style']='uniform_white'
            return alternative
    if diagnostics is not None:diagnostics['tone_style']='faithful_dark_rim'
    old_rim=(ag>210)&old&black
    glyph_radius=_stroke_radius(ink)
    lo=float(np.clip(.85*glyph_radius,1.5,3.5))
    hi=float(np.clip(1.35*glyph_radius+3.,6.0,9.0))
    width=float(np.clip(1.75*_stroke_radius(old_rim),lo,hi))
    if not old_rim.any():width=float(np.clip(glyph_radius+1.5,lo,hi))
    rim=_antialiased_rim(ink,width)
    # A single glyph alpha follows donor antialiasing and keeps real black
    # cores opaque. Apply it across a small transition band, not a per-pixel
    # switch at the black-paper contour.
    face=np.clip((218.-zg.astype(np.float32))/115.,0.,1.)*_grow(ink,1)
    pigment=float(np.percentile(zg[ink],12))
    corrected=z.astype(np.float32).copy()
    corrected[mismatch]=tone
    transition=_grow(mismatch,int(np.ceil(width))+2)&physical&scope
    stroke_alpha=rim*transition
    face_alpha=face*transition
    # Do not copy a bright donor-paper sliver across a dark, registered art
    # boundary if neither newly rendered ink nor its rim owns that pixel.
    seam=transition&~mismatch&_grow(black,4)&(ag<42)&(zg>235)&(stroke_alpha<.01)&(face_alpha<.01)
    corrected[seam]=a[seam]
    corrected=corrected*(1.-stroke_alpha[...,None])+249.*stroke_alpha[...,None]
    corrected=corrected*(1.-face_alpha[...,None])+pigment*face_alpha[...,None]
    return np.rint(corrected).astype(np.uint8)


def render_pair(src,donor,regions,edits,*,stopped=lambda:False,selected_only=False,high_contrast=False):
    if src.shape!=donor.shape or src.ndim!=3 or src.shape[2]!=3:
        raise ValueError('供图与日文画布不一致。')
    H,W=src.shape[:2]
    by_id={r['id']:r for r in regions}
    result=src.copy();auth=np.zeros((H,W),bool);entries=[];pending={};plans=[]
    seen=set()
    for row in edits:
        if stopped():return None,None,[],pending
        key=row.get('id','')
        if row.get('no_paste') or row.get('auto_covered') or (selected_only and not row.get('approved')):continue
        if key in seen:
            pending[key]='重复区域 ID，已拒绝。';continue
        seen.add(key)
        r=by_id.get(key)
        try:
            if not r or row.get('focus_review') or r.get('focus_review'):
                raise ValueError('未知或待复核区域。')
            clear=validate(row['clear'],W,H);take=validate(row['donor'],W,H)
            l,t,rr,b=[min(bounds(clear)[0],bounds(take)[0]),min(bounds(clear)[1],bounds(take)[1]),max(bounds(clear)[2],bounds(take)[2]),max(bounds(clear)[3],bounds(take)[3])]
            if not within_roi_budget(rr-l,b-t):raise ValueError('局部蒙版超出安全内存预算。')
            o=mask_for(src.shape,clear)>0;d=mask_for(src.shape,take)>0
            if _same_raster(src,donor,o&d):
                pending[key]='原译字形接近，保留原图。';continue
            old=_support(r.get('cleanup_glyph_mask'),(H,W),o,key)
            new=_support(r.get('donor_glyph_mask'),(H,W),d,key)
            sl=np.s_[t:b,l:rr]
            oo,dd=o[sl],d[sl];old,new=old[sl],new[sl];a,z=src[sl],donor[sl]
            # Distances scale with the coarse model's physical grid spacing;
            # keep the radius bounded even for low-res or extremely large pages.
            grids=[r[x]['canvas'] for x in ('cleanup_glyph_mask','donor_glyph_mask')]
            step=max(max(H/max(1,g[0]),W/max(1,g[1])) for g in grids)
            margin=max(3,min(12,round(.85*step)+2))
            ag,zg=cv.cvtColor(a,cv.COLOR_RGB2GRAY),cv.cvtColor(z,cv.COLOR_RGB2GRAY)
            if _unchanged_glyph(ag,zg,old,new):
                pending[key]='字形相同，保留高清原图。';continue
            raw_new=new.copy()
            old=_edge_admit(ag,old,oo,margin)
            new=_edge_admit(zg,new,dd,margin)
            core=(_grow(old,max(2,margin//2))&oo)|(_grow(new,max(2,margin//2))&dd)
            scope=oo|dd
            outer=_grow(core,3)&scope
            if not core.any() or outer.sum()>.90*scope.sum():
                raise ValueError('字形局部范围过大，需调整选区。')
            # Full donor in the core, smooth two-pixel edge only. Preserve
            # the donor's actual hollow/solid strokes, colors and outlines.
            dist=cv.distanceTransform((~core).astype(np.uint8),cv.DIST_L2,5)
            alpha=np.clip((3.0-dist)/3.0,0.,1.).astype(np.float32)
            alpha[core]=1.;alpha[~outer]=0.
            physical=alpha>0
            tone={}
            donor_patch=_preserve_dark_paper(a,z,ag,zg,old,new,physical,scope,raw_new,high_contrast,tone)
            planned=np.rint(a.astype(np.float32)*(1.-alpha[...,None])+donor_patch.astype(np.float32)*alpha[...,None]).astype(np.uint8)
            changed=physical&np.any(planned!=a,axis=2)
            if not changed.any():
                pending[key]='没有实际像素变化，保留原图。';continue
            plans.append((key,(l,t,rr,b),physical,planned,int(changed.sum()),int(old.sum()),int(new.sum()),tone.get('tone_style','direct_raster')))
        except (KeyError,TypeError,ValueError,cv.error) as exc:pending[key]=str(exc)
    # Do not let scan order decide overlapping physical supports; skip both.
    for i,(key,box,mask,*_) in enumerate(plans):
        for other,ob,om,*_ in plans[i+1:]:
            l,t,r,b=box;L,T,R,B=ob
            x,y,u,v=max(l,L),max(t,T),min(r,R),min(b,B)
            if x<u and y<v and np.any(mask[y-t:v-t,x-l:u-l]&om[y-T:v-T,x-L:u-L]):
                pending[key]=pending[other]='独立字形蒙版发生交叠，请复核。'
    for key,(l,t,r,b),mask,planned,changed,old_px,new_px,tone_style in plans:
        if key in pending:continue
        sl=np.s_[t:b,l:r]
        result[sl][mask]=planned[mask];auth[sl]|=mask
        entries.append(dict(id=key,changed_px=changed,authorized_px=int(mask.sum()),old_glyph_px=old_px,new_glyph_px=new_px,backend='local_mask_direct',tone_style=tone_style,real_inference=False))
    if stopped():return None,None,[],pending
    if np.any(result[~auth]!=src[~auth]):raise RuntimeError('局部蒙版外像素变化。')
    return result,auth,entries,pending


def preview(jp,cn,registered,meta,edits,out,*,stopped=lambda:False,selected_only=False,high_contrast=False):
    from . import roundtrip_service as service
    jp,cn=Path(jp),Path(cn); aligned=Path(registered['path'])
    def verified():
        return (service.sha(jp)==meta['source_sha256'] and service.sha(cn)==registered['return_sha256']
                and service.sha(aligned)==registered['aligned_sha256'])
    if not verified():raise ValueError('输入已变化，请重新核验。')
    if registered.get('metrics',{}).get('origin') not in {'imported_project','workspace_cache','reverified_project_pair'}:
        raise ValueError('局部蒙版直贴必须使用已核验的同页配对。')
    src,donor=read(jp),read(aligned)
    if [src.shape[1],src.shape[0]]!=[meta.get('width'),meta.get('height')]:raise ValueError('检测尺寸与原图不一致。')
    result,auth,entries,pending=render_pair(src,donor,meta['regions'],edits,stopped=stopped,selected_only=selected_only,high_contrast=high_contrast)
    if result is None or not entries or stopped():return None,pending
    dst=service.workspace_path(out,Path('04_一键预览')/(jp.stem+('-local-mask-white.png' if high_contrast else '-local-mask.png')))
    if dst.resolve() in {jp.resolve(),cn.resolve(),aligned.resolve()}:raise ValueError('预览不能覆盖原始输入。')
    if not verified():raise ValueError('处理期间输入已变化。')
    service.save_png(dst,result)
    service.save_document(service.workspace_sidecar(out,dst),dict(
        approved_for_publication=False,mode='local_mask_direct',regions=entries,pending=pending,
        outside_changed=0,source_sha256=meta['source_sha256'],return_sha256=registered['return_sha256'],
        aligned_sha256=registered['aligned_sha256'],output_sha256=service.sha(dst),
        unmatched=meta.get('paired_detection',{}),selected_only=bool(selected_only),high_contrast_requested=bool(high_contrast)))
    return dst,pending
