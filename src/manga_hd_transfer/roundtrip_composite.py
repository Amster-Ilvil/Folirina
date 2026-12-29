"""Restore whole returned raster onto original using reviewed masks, not black key."""
import argparse, hashlib, json
import cv2 as cv
import numpy as np
from PIL import Image,ImageOps
from .roundtrip_flat_lettering import base_and_clear,lifted_alpha

def read(path):
    with Image.open(path) as im:
        return np.array(ImageOps.exif_transpose(im).convert('RGB'))

def mask_for(shape, points):
    m=np.zeros(shape[:2],np.uint8)
    p=np.array(points,dtype=np.int32)
    if p.ndim==1:
        x,y,r,b=map(int,p)
        h,w=m.shape
        x,y,r,b=max(0,x),max(0,y),min(w,r),min(h,b)
        # NumPy's negative starts refer to the far edge; crop coordinates
        # need geometric intersection, not Python's negative-index wrap.
        if x<r and y<b:
            m[y:b,x:r]=255
    else:
        cv.fillPoly(m,[p],255)
    return m

def align_verified_alpha(src, ret, regions, returned_alpha):
    """Verify an unchanged translated stencil after a whole-canvas resize.
    Opaque returns or altered stencils must go through pixel landmark verification.
    """
    h,w=src.shape[:2];rh,rw=ret.shape[:2]
    if returned_alpha is None or returned_alpha.shape!=(rh,rw) or not .985<=(rw/rh)/(w/h)<=1.015:
        return None
    from .roundtrip_focus import focus_alpha
    expected=np.zeros((h,w),np.uint8)
    for r in regions:
        if r.get('focus_review'):continue
        if not r.get('export_kind'):return None
        a,b,c,d=r['gemini_context_bbox_xyxy']
        expected[b:d,a:c]|=focus_alpha(r,r.get('shape',r['bbox_xyxy']),(a,b,c,d),w,h)
    actual=cv.resize(returned_alpha,(w,h),interpolation=cv.INTER_LINEAR)>=128
    support=expected>0
    if not .008<=support.mean()<=.83 or actual.all() or not actual.any():return None
    inter=np.count_nonzero(support&actual); union=np.count_nonzero(support|actual)
    if inter/union<.975:return None
    edge=cv.morphologyEx(expected,cv.MORPH_GRADIENT,np.ones((3,3),np.uint8))>0
    other=cv.morphologyEx(actual.astype(np.uint8),cv.MORPH_GRADIENT,np.ones((3,3),np.uint8))>0
    # Identity after resizing must agree independently in at least three quadrants.
    # A global overlap alone would falsely accept a few missing or shifted small regions.
    distance=cv.distanceTransform((~other).astype(np.uint8),cv.DIST_L2,5)
    back=cv.distanceTransform((~edge).astype(np.uint8),cv.DIST_L2,5)
    sides=[(slice(None,h//2),slice(None,w//2)),(slice(None,h//2),slice(w//2,None)),
           (slice(h//2,None),slice(None,w//2)),(slice(h//2,None),slice(w//2,None))]
    checked=0; worst=0.
    for q in sides:
        p,z=edge[q],other[q]
        if p.sum()<max(28,.035*edge.sum()):
            if z.sum()>=max(28,.05*other.sum()):return None
            continue
        if not z.any():return None
        error=max(float(np.percentile(distance[q][p],95)),float(np.percentile(back[q][z],95)))
        if error>2:return None
        worst=max(worst,error);checked+=1
    if checked<3:return None
    aligned=cv.resize(ret,(w,h),interpolation=cv.INTER_LANCZOS4)
    return aligned,dict(origin='verified_translation_alpha',alpha_iou=inter/union,
                         quadrants=checked,p95_px=worst,transform=[[1.,0.,0.],[0.,1.,0.]])

def align(src, ret, regions):
    h,w=src.shape[:2]
    rh,rw=ret.shape[:2]
    if abs((rw/rh)/(w/h)-1)>.08: raise ValueError('Aspect ratio mismatch; manual registration required')
    ret=cv.resize(ret,(w,h), interpolation=cv.INTER_LANCZOS4)
    m=np.zeros((h,w),np.uint8)
    for r in regions:
        if r.get('focus_review'):continue
        a,b,c,d=r['gemini_context_bbox_xyxy']
        if r.get('export_kind'):
            from .roundtrip_focus import focus_alpha
            alpha=focus_alpha(r,r.get('shape',r['bbox_xyxy']),(a,b,c,d),w,h)
            m[b:d,a:c]|=cv.erode(alpha,np.ones((3,3),np.uint8))
        else:
            m[b+6:d-6,a+6:c-6]=255
    for r in regions:
        if r.get('focus_review'):continue
        a,b,c,d=r['bbox_xyxy']
        gap=3 if r.get('export_kind') else 20
        m[max(0,b-gap):d+gap,max(0,a-gap):c+gap]=0
    inv=lambda a: cv.cvtColor(a,cv.COLOR_RGB2GRAY)
    sift=cv.SIFT_create(nfeatures=3200,contrastThreshold=.02)
    k1,d1=sift.detectAndCompute(inv(src),m)
    k2,d2=sift.detectAndCompute(inv(ret),m)
    if d1 is None or d2 is None: raise ValueError('No landmarks')
    pairs=[]
    for pair in cv.BFMatcher().knnMatch(d2,d1,k=2):
        if len(pair)!=2:continue
        x,y=pair
        if x.distance>=.76*y.distance:continue
        a,b=k2[x.queryIdx].pt,k1[x.trainIdx].pt
        if np.linalg.norm(np.subtract(a,b))<32: pairs.append((a,b))
    if len(pairs)<12: raise ValueError('Not enough landmark matches')
    p,q=np.asarray(pairs,np.float32).transpose(1,0,2)
    T,keep=cv.estimateAffinePartial2D(np.ascontiguousarray(p),np.ascontiguousarray(q),method=cv.RANSAC,ransacReprojThreshold=2.0,maxIters=5000)
    if keep is None or int(keep.sum())<12: raise ValueError('Insufficient consistent landmarks')
    good=keep[:,0]!=0
    tile=[bool(np.any(good & (p[:,0]>w/2 if a else p[:,0]<=w/2) & (p[:,1]>h/2 if b else p[:,1]<=h/2))) for a,b in [(0,0),(0,1),(1,0),(1,1)]]
    if sum(tile)<3:raise ValueError('Landmarks concentrated in too few areas')
    e=np.linalg.norm(p @ T[:,:2].T+T[:,2]-q,axis=1)
    if np.median(e[good])>1 or np.max(np.abs(T[:,:2]-np.eye(2)))>.035:raise ValueError('Registration unstable')
    pg,qg=p[good],q[good]
    holdout=[]
    for j in range(len(pg)):
        use=np.arange(len(pg))!=j
        tj,_=cv.estimateAffinePartial2D(pg[use],qg[use],method=cv.RANSAC,ransacReprojThreshold=2.0)
        if tj is not None: holdout.append(float(np.linalg.norm(tj[:,:2]@pg[j]+tj[:,2]-qg[j])))
    if len(holdout)<10 or np.percentile(holdout,95)>2.5: raise ValueError('Landmark cross-check failed')
    return cv.warpAffine(ret,T,(w,h),flags=cv.INTER_CUBIC,borderMode=cv.BORDER_CONSTANT),dict(matches=len(pairs),inliers=int(good.sum()),quadrants=sum(tile),median_px=float(np.median(e[good])),p95_px=float(np.percentile(e[good],95)),leave_one_out_p95_px=float(np.percentile(holdout,95)),transform=T.tolist())

def apply(src, aligned, registry, reviewed, *, coverage=None, pending=None):
    out=src.copy(); auth=np.zeros(src.shape[:2],bool); layers=[]
    gray=cv.cvtColor(aligned,cv.COLOR_RGB2GRAY)
    by_id={r['id']:r for r in registry}
    ids=set(by_id)
    lama=[r for r in reviewed if r['kind']=='lama_ink']
    if lama:
        from . import roundtrip_lama as la
        # Preflight every approved scope before launching the inpaint subprocess.
        checked=np.zeros(src.shape[:2],bool);plans=[]
        for r in reviewed:
            if r['id'] not in ids:raise ValueError('Unknown reviewed region')
            old=mask_for(src.shape,r['clear'])>0; donor=mask_for(src.shape,r['donor'])>0
            allowed=old|donor
            if np.any(checked&allowed):
                if pending is None:raise ValueError('Overlapping approved edits; review required')
                pending[r['id']]='与其他已确认框重叠，请调整范围。'
                continue
            if r['kind']=='lama_ink':
                try:plan=la.plan(src,aligned,old,donor,r,by_id[r['id']])
                except ValueError as exc:
                    if pending is None:raise
                    pending[r['id']]=str(exc)
                    continue
                plans.append((r['id'],plan))
            checked|=allowed
        if not plans:raise ValueError(next(iter(pending.values())))
        out,auth,layers=la.combine(src,plans)
    for r in reviewed:
        if r['kind']=='lama_ink':continue
        if r['id'] not in ids:raise ValueError('Unknown reviewed region')
        mr=mask_for(src.shape,r['donor'])
        ms=mask_for(src.shape,r['clear'])
        region=by_id[r['id']]
        if r.get('_export_guard') and coverage is not None:
            guard=coverage
            if (r['kind']=='flat_lettering' and region.get('export_kind')=='koharu_bubble'
                    and region.get('export_outline') and r['clear']==r['donor']==region.get('shape',region.get('bbox_xyxy'))):
                bubble=mask_for(src.shape,region['export_outline'])
                guard=guard & (cv.distanceTransform(bubble,cv.DIST_L2,5)>=2.)
            ms[~guard]=0
            mr[~guard]=0
        active=(mr|ms)>0
        if not active.any():
            raise ValueError('复核框内没有可靠的透明导出支持，请调整选区。')
        if np.any(active&auth):raise ValueError('Overlapping approved edits; review required')
        if (r['kind']=='flat_lettering' and r.get('_seam_safe') and coverage is not None
                and region.get('export_kind')=='tight_text'
                and tuple(r.get('color',[24,24,24]))==(24,24,24)
                and r['clear']==r['donor']==region.get('shape',region.get('bbox_xyxy'))
                and r.get('origin')=='koharu'):
            from .roundtrip_pastel_lettering import pastel_lettering
            from .roundtrip_geometry import bounds
            ox,oy,ou,ov=bounds(r['clear'])
            x,y,u,v=region['gemini_context_bbox_xyxy']
            x,y,u,v=max(x,ox-12),max(y,oy-12),min(u,ou+12),min(v,ov+12)
            if x<u and y<v:
                sl=np.s_[y:v,x:u]
                proof=coverage[sl].copy()&~auth[sl]
                for other in reviewed:
                    if other is r:
                        continue
                    # Reserve every neighboring authorized region, even if
                    # its actual lettering will be processed later.
                    for k in ('clear','donor'):
                        a,b,c,d=bounds(other[k])
                        if a<u and x<c and b<v and y<d:
                            proof&=mask_for(src.shape,other[k])[sl]==0
                proposal=pastel_lettering(src[sl],aligned[sl],proof,active[sl])
                if proposal is not None:
                    rendered,used,details=proposal
                    assert not np.any(used&~proof)
                    out[sl][used]=rendered[used]
                    auth[sl]|=used
                    layers.append(dict(id=r['id'],mode=r['kind'],lettering='pastel_native',
                        authorized_px=int(used.sum()),changed_px=int(np.any(rendered[used]!=src[sl][used],axis=1).sum()),
                        edge_pastel_px=int((used&~active[sl]).sum()),**details))
                    continue
        if r['kind']=='flat_lettering':
            color=r.get('color',[24,24,24])
            if np.any((mr>0)&(ms==0)): raise ValueError('Flat-lettering donor must stay within approved interior')
            if r.get('_seam_safe') and region.get('export_kind')=='tight_text' and tuple(color)==(24,24,24):
                from .roundtrip_tinted_lettering import tinted_lettering
                x,y,w,h=cv.boundingRect(ms)
                roi=np.s_[y:y+h,x:x+w]
                tinted=tinted_lettering(src[roi],aligned[roi],ms[roi]>0,mr[roi]>0)
                if tinted is not None:
                    rendered,details=tinted
                    out[roi][active[roi]]=rendered[active[roi]]
                    auth|=active
                    layers.append(dict(id=r['id'],mode=r['kind'],lettering='tinted_native',
                                       authorized_px=int(active.sum()),changed_px=int((np.any(rendered!=src[roi],axis=2)&active[roi]).sum()),**details))
                    continue
            roi,bg,clear=base_and_clear(src,ms,color)
            allow_ink=mr[roi]>0
            clear_scope=ms[roi]>0
            if max(color)-min(color)<14:
                # Paper mode must protect chromatic art in BOTH directions:
                # not only during erase, but also when recovering donor glyphs.
                chroma=np.ptp(src[roi],axis=2)>25
                neutral=cv.dilate(chroma.astype(np.uint8),np.ones((3,3),np.uint8))==0
                allow_ink &= neutral
                clear_scope &= neutral
            if r.get('_seam_safe') and tuple(color)==(24,24,24):
                from .roundtrip_native_texture import native_lettering
                native=native_lettering(src[roi],aligned[roi],clear_scope,allow_ink)
                if native is not None:
                    rendered,details=native
                    out[roi]=rendered
                    auth|=active
                    layers.append(dict(id=r['id'],mode=r['kind'],lettering='native_texture',
                                       authorized_px=int(active.sum()),
                                       changed_px=int(np.any(rendered!=src[roi],axis=2).sum()),**details))
                    continue
            opacity=np.where(allow_ink,lifted_alpha(aligned[roi],bg,color),0)[...,None]
            base=out[roi]
            base[clear]=bg[clear]
            base[:]=np.rint(base*(1-opacity)+np.array(color,np.float32)*opacity).clip(0,255).astype(np.uint8)
            if r.get('_seam_safe') and tuple(color)==(24,24,24):
                from .roundtrip_seam import protect_matching_return, restore_cleared_texture
                selected=active[roi]
                fixed,protected=protect_matching_return(src[roi],aligned[roi],base,selected)
                fixed,textured=restore_cleared_texture(src[roi],aligned[roi],fixed,clear&selected,opacity[:,:,0])
                base[:]=fixed
                auth|=active
                layers.append(dict(id=r['id'],mode=r['kind'],authorized_px=int(active.sum()),
                                   changed_px=int((np.any(fixed!=src[roi],axis=2)&selected).sum()),kept_original_px=protected,
                                   restored_texture_px=textured))
                continue
        elif r['kind']=='paper_ink':
            color=r.get('color',[24,24,24])
            # Each scan has different paper brightness: estimate JP clear and CN ink independently.
            rr,donor_bg,ink_support=base_and_clear(aligned,mr,color)
            a=np.where((mr[rr]>0)&ink_support,lifted_alpha(aligned[rr],donor_bg,color),0)
            if np.count_nonzero(a>.30)<8:raise ValueError('中文取字框没有足够笔画；原图未改动。')
            roi,bg,clear=base_and_clear(src,ms,color)
            old=out[roi];old[clear]=bg[clear]
            layer=out[rr];alpha=a[...,None]
            layer[:]=np.rint(layer*(1-alpha)+np.array(color,np.float32)*alpha).clip(0,255).astype(np.uint8)
        elif r['kind']=='color_ink':
            # User samples the shared ink hue; donor paper/texture is never pasted.
            color=np.uint8([[r.get('color',[135,55,200])]])
            hue=int(cv.cvtColor(color,cv.COLOR_RGB2HSV)[0,0,0])
            if int(np.ptp(color))<35:raise ValueError('彩色笔画请先指定饱和的原字/译字色。')
            def seeds(img,zone,sat):
                v=cv.cvtColor(img,cv.COLOR_RGB2HSV).astype(np.int16)
                hd=np.abs(v[:,:,0]-hue); hd=np.minimum(hd,180-hd)
                return (hd<=15)&(v[:,:,1]>=sat)&(v[:,:,2]>=53)&(zone>0)
            ns=seeds(aligned,mr,85)
            if ns.sum()<12:raise ValueError('没有足够的匹配彩色译字，请确认取字框和色相。')
            old=seeds(src,ms,61)
            kernel=cv.getStructuringElement(cv.MORPH_ELLIPSE,(5,5))
            old=(cv.dilate(np.uint8(old),kernel)>0)&(ms>0)
            news=(cv.dilate(np.uint8(ns),np.ones((3,3),np.uint8))>0)&seeds(aligned,mr,54)
            if old.sum()>.32*max(1,(ms>0).sum()) or news.sum()>.32*max(1,(mr>0).sum()):
                raise ValueError('选区含太多同色背景；缩小范围或改用多边形。')
            zone=cv.boundingRect(ms|mr);x,y,w,h=zone
            sl=np.s_[max(0,y-8):y+h+8,max(0,x-8):x+w+8]
            block=out[sl]; er=old[sl]
            if np.any(er):
                repaired=cv.inpaint(src[sl],np.uint8(er)*255,3,cv.INPAINT_TELEA)
                block[er]=repaired[er]
            out[news]=aligned[news]
        elif r['kind']=='paper':
            # Clean only old ink and retain untouched paper; donor ink alpha is independent of the clear region.
            sg=cv.cvtColor(src,cv.COLOR_RGB2GRAY)
            protected=cv.dilate(np.uint8(np.ptp(src,axis=2)>25),np.ones((3,3),np.uint8))>0
            ink=cv.dilate(np.uint8((sg<228)&(ms>0)&~protected)*255,np.ones((5,5),np.uint8))
            clear=(ink>0)&(ms>0)&~protected
            x,y,w,h=cv.boundingRect(ms)
            x0,y0=max(0,x-15),max(0,y-15)
            cut=np.s_[y0:y+h+15,x0:x+w+15]
            clean=np.float32((sg[cut]>235)&(ink[cut]==0))
            local=src[cut].astype(np.float32)
            den=cv.GaussianBlur(clean,(0,0),5)
            blur=cv.GaussianBlur(local*clean[...,None],(0,0),5)
            paper=np.rint(np.where(den[...,None]>.11,blur/np.maximum(.001,den[...,None]),251)).clip(0,255).astype(np.uint8)
            out[cut][clear[cut]]=paper[clear[cut]]
            opacity=np.where((mr>0)&~protected,np.clip((247.-gray.astype(np.float32))/210.,0,1),0)
            out=np.rint(out.astype(np.float32)*(1-opacity[:,:,None])+18*opacity[:,:,None]).astype(np.uint8)
        elif r['kind']=='art':
            if r.get('_seam_safe') and region.get('label')=='sfx':
                from .roundtrip_seam import unchanged_art
                x,y,w,h=cv.boundingRect(active.astype(np.uint8))
                cut=np.s_[y:y+h,x:x+w]
                if unchanged_art(src[cut],aligned[cut],active[cut]):
                    auth|=active
                    layers.append(dict(id=r['id'],mode='art',reason='unchanged_return',
                                       authorized_px=int(active.sum()),changed_px=0))
                    continue
            # Restrict reconstructed image to the union of old+new letter footprints.
            d=cv.distanceTransform(np.uint8(active),cv.DIST_L2,5)
            p=np.clip(d/float(r.get('feather',6)),0,1)
            p=(p*p*(3-2*p))[...,None]
            out[active]=np.rint(out[active]*(1-p[active])+aligned[active]*p[active]).astype(np.uint8)
        else:raise ValueError('Unknown region mode')
        auth |= active
        layers.append(dict(id=r['id'],mode=r['kind'],authorized_px=int(active.sum()),changed_px=int(np.any(out!=src,axis=2)[active].sum())))
    changed=np.any(out!=src,axis=2)
    assert not np.any(changed&~auth)
    return out,auth,layers

def main():
    ap=argparse.ArgumentParser()
    for arg in ('source','returned','manifest','review','output'):ap.add_argument(arg)
    a=ap.parse_args(); source=read(a.source); ret=read(a.returned)
    m=json.load(open(a.manifest)); rr=json.load(open(a.review))
    if hashlib.sha256(open(a.source,'rb').read()).hexdigest()!=m['source_sha256']:raise ValueError('Original fingerprint mismatch')
    if hashlib.sha256(open(a.returned,'rb').read()).hexdigest()!=rr['return_sha256']:raise ValueError('Review is for a different return image')
    aligned,metrics=align(source,ret,m['regions'])
    out,auth,entries=apply(source,aligned,m['regions'],rr['regions'])
    Image.fromarray(out).save(a.output+'.png')
    Image.fromarray(np.uint8(auth)*255).save(a.output+'-allowed.png')
    json.dump(dict(original_size=list(source.shape[:2][::-1]),returned_size=list(ret.shape[:2][::-1]),registration=metrics,regions=entries,outside_changed_px=int(np.any((out!=source),axis=2)[~auth].sum())),open(a.output+'.json','w'),ensure_ascii=False,indent=2)

if __name__=='__main__':main()
