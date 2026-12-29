"""Local paired-lettering repair. Never copies donor background into the target."""
from __future__ import annotations
from pathlib import Path
import cv2 as cv
import numpy as np
from . import roundtrip_lama as la
from .roundtrip_composite import read, mask_for
from .roundtrip_geometry import validate
from .roundtrip_detect import sha


def _gray(im):
    return cv.cvtColor(im, cv.COLOR_RGB2GRAY)


def _text_cores(gray, scope, *, outlined):
    """Use pigment and its immediate light surround. Suppress dark art touching the scope."""
    seed=(gray<91)&scope
    if outlined:
        seed &= la.outline_donor_core(gray,scope,seed_threshold=112)
    n, labels, stats, _=cv.connectedComponentsWithStats(seed.astype(np.uint8),8)
    edges=scope&~cv.erode(scope.astype(np.uint8),np.ones((5,5),np.uint8)).astype(bool)
    kept=[]
    for k,(x,y,w,h,a) in enumerate(stats[1:],1):
        if a<11:continue
        roi=np.s_[max(0,y-7):y+h+7,max(0,x-7):x+w+7]
        comp=labels[roi]==k
        rim=la._expand(comp,5)&~la._expand(comp,1)
        if not rim.any():continue
        g=gray[roi]
        paper=np.count_nonzero(rim&(g>=196))/rim.sum()
        touching=np.count_nonzero(comp&edges[roi])
        # A narrow outline around a genuine black stroke may touch a corner;
        # a large silhouette running along the crop border is ambiguous.
        if touching>max(4,a*.06):continue
        if paper<(.20 if outlined else .43):continue
        kept.append(k)
    return np.isin(labels,kept)


def _runs(ink, *, robust=False):
    counts=ink.sum(1)
    threshold=min(14,max(3,int(round(np.percentile(counts[counts>0],90)*.15)))) if robust and np.any(counts) else 2
    ys=np.flatnonzero(counts>=threshold)
    if not len(ys):return []
    ys=np.split(ys,np.flatnonzero(np.diff(ys)>(5 if robust else 6))+1)
    return [(int(y[0]),int(y[-1])+1) for y in ys if len(y)>=5]


def _scope_plan(src,donor,sc,dc,region=None):
    x,y,w,h=cv.boundingRect(np.uint8(sc|dc))
    if not (8<=w<=550 and 8<=h<=650 and w*h<=215000):
        raise ValueError('这个按钮只用于一个已复核文字组，请缩小框。')
    x0,y0=max(0,x-35),max(0,y-35)
    x1,y1=min(src.shape[1],x+w+35),min(src.shape[0],y+h+35)
    sl=np.s_[y0:y1,x0:x1];s=src[sl];d=donor[sl];a,b=sc[sl],dc[sl]
    og,cg=_gray(s),_gray(d)
    if la._same_raster(s,d,a&b):raise ValueError('两版字形近似，先保留原字。')
    # Protect a verified, matching bubble edge, not neighbouring drawing.
    frame=la._shared_frame(og,cg,a)
    donor_frame=la._shared_frame(cg,og,b)
    if region is not None:
        go=la._glyph_support(region.get('cleanup_glyph_mask'),src.shape[:2],sc,sl)
        gd=la._glyph_support(region.get('donor_glyph_mask'),src.shape[:2],dc,sl)
        if go is not None and gd is not None:
            if la._same_glyphs(og,cg,go[0],gd[0]):raise ValueError('两版字形近似，先保留原字。')
            frame=a&~la._glyph_zone(og,go[0],a,go[1])[0]
            donor_frame=b&~la._glyph_zone(cg,gd[0],b,gd[1])[0]
            frame=frame|la._shared_rules(og,cg,a)
            donor_frame=donor_frame|la._shared_rules(cg,og,b)
    old=_text_cores(np.where(frame,255,og).astype(np.uint8),a&~frame,outlined=False)
    new=_text_cores(np.where(donor_frame,255,cg).astype(np.uint8),b&~donor_frame,outlined=True)
    if min(old.sum(),new.sum())<50:
        raise ValueError('没有可靠分离出两版笔画，未修改。')
    clean=la._expand(old,3)&a&~frame
    # Recover small old black AA only where OCR-free paper evidence is nearby.
    p,tone=la._flat_proof(s,clean,bright=True,scope=a&~frame)
    # A thick black letter can consume the whole local sampling window. A
    # second certificate uses its surrounding white paper ring, not CN.
    n,labels,st,_=cv.connectedComponentsWithStats(old.astype(np.uint8))
    for i,(xx,yy,ww,hh,ar) in enumerate(st[1:],1):
        box=np.s_[max(0,yy-10):yy+hh+10,max(0,xx-10):xx+ww+10]
        c=labels[box]==i
        ring=la._expand(c,9)&~clean[box]&a[box]&~frame[box]
        witnesses=og[box][ring]
        if len(witnesses)>=40 and np.mean(witnesses>=240)>=.94:
            inside=la._expand(c,3)&clean[box]
            p[box]|=inside
            tone[box][inside]=np.median(witnesses[witnesses>=240])
    # Donor is already aligned onto the native JP canvas. Never resize,
    # move, or reflow the selected letters based on the old Japanese box.
    # Rebuild AA at the verified edge only; donor shading/background is not copied.
    distance=cv.distanceTransform((~new).astype(np.uint8),cv.DIST_L2,5)
    dark=(np.clip((190-cg.astype(np.float32))/146,0,1)*np.clip((2.25-distance)/1.35,0,1))
    dark*=b
    if np.count_nonzero(dark>.28)<40:
        raise ValueError('未形成有效译字。')
    # Restore a narrow readable rim only where lettering crosses dark art.
    # White bubble areas need no new white pixels.
    rim=np.clip((3.9-distance)/1.6,0,1)*np.clip((224-og.astype(np.float32))/76,0,1)
    rim*=b & (cg>=192) & ~p
    op=np.maximum(dark,rim).astype(np.float32)
    black=int(np.clip(np.percentile(og[old],12),7,35))
    mix=np.divide(dark,op,out=np.zeros_like(dark),where=op>.001)
    ink=np.repeat(np.rint(250-(250-black)*mix).astype(np.uint8)[...,None],3,axis=2)
    return la.InkPlan(clean,op,ink,'plain',(x0,y0,x1-x0,y1-y0),(p&clean,tone))



def _plan_for_review(src, donor, clear, take, selected, region=None):
    """Keep the existing plain preview, but respect the paired ink selector."""
    style=selected.get('ink_style','plain')
    if style=='auto':
        x,y,w,h=cv.boundingRect(np.uint8(clear|take))
        sl=np.s_[y:y+h,x:x+w]
        color=np.asarray(selected.get('color',[24,24,24]),np.float32)
        if not clear.any() or not take.any() or color.shape!=(3,) or not np.isfinite(color).all() or np.any((color<0)|(color>255)):
            raise ValueError('清字框、译字框或字色无效。')
        style=la._choose_auto(_gray(src[sl]),_gray(donor[sl]),clear[sl],take[sl],color)
    if region is not None and selected.get('ink_style','plain')=='auto' and style in ('plain','outlined'):
        try:
            shared=la.plan(src,donor,clear,take,dict(selected,_paired_verified=True),region)
        except ValueError:
            shared=None
        if shared is not None and shared.style=='outlined':
            return shared
    if style=='plain':
        return _scope_plan(src,donor,clear,take,region)
    # The whole-page paired compositor already handles white, outlined and
    # chromatic ink. Reuse those exact guards/masks rather than treating the
    # donor as dark ink on white or pasting its background.
    return la.plan(src,donor,clear,take,dict(selected,ink_style=style,_paired_verified=True),region)


def repair_one(jp,cn,registered,meta,selected,peers,base,out,*,stopped=lambda:False):
    from .roundtrip_service import save_png,save_document,workspace_path,workspace_sidecar
    if registered.get('metrics',{}).get('origin') not in {'imported_project','workspace_cache','reverified_project_pair'}:
        raise ValueError('必须先核验中日为同一页。')
    def check():
        if sha(jp)!=meta['source_sha256'] or sha(cn)!=registered['return_sha256'] or sha(registered['path'])!=registered['aligned_sha256']:
            raise ValueError('图片已变化，请重新核验。')
    check()
    src,donor=read(jp),read(registered['path'])
    if src.shape!=donor.shape:raise ValueError('配准结果不匹配原图。')
    h,w=src.shape[:2]
    ms,ds=(mask_for(src.shape,validate(selected[k],w,h))>0 for k in ('clear','donor'))
    for r in peers:
        if r['id']!=selected['id'] and r.get('approved'):
            if any(np.any((ms|ds) & (mask_for(src.shape,validate(r[k],w,h))>0)) for k in ('clear','donor')):
                raise ValueError('这个框和其他已确认框重叠，未替换。')
    if stopped():return None
    region=next((r for r in meta.get('regions',[]) if r.get('id')==selected['id']),None)
    p=_plan_for_review(src,donor,ms,ds,selected,region)
    if stopped():return None
    result,authority,reports=la.combine(src,[(selected['id'],p)])
    if stopped():return None
    if not reports[0]['real_inference'] or np.any(result[~authority]!=src[~authority]) or np.any(authority&~(ms|ds)):
        raise RuntimeError('没有通过 LaMa 或单框像素核验。')
    check()
    canvas="JP original"
    if base is not None:
        # Compose with a prior audited final only when all evidence still matches
        # and the earlier selected authorization was disjoint from other rows.
        import json
        try:
            base=Path(base); r=json.loads(workspace_sidecar(out,base).read_text())
            if (sha(base)==r.get('output_sha256') and r.get('source_sha256')==meta['source_sha256']
                    and r.get('return_sha256')==registered['return_sha256']
                    and r.get('aligned_sha256')==registered['aligned_sha256']):
                hist=r['review_scopes']
                q=next(e for e in hist if e['id']==selected['id'])
                was=np.logical_or.reduce([mask_for(src.shape,validate(q[k],w,h))>0 for k in ('clear','donor')])
                elsewhere=np.zeros_like(was)
                for record in hist:
                    if record['id']==selected['id']:continue
                    for k in ('clear','donor'):elsewhere|=mask_for(src.shape,validate(record[k],w,h))>0
                area=was|authority
                incumbent=read(base)
                if incumbent.shape==src.shape and not np.any(area&elsewhere):
                    result=np.where(area[...,None],result,incumbent)
                    canvas="audited current output"
                    assert np.array_equal(result[~area],incumbent[~area])
        except (OSError,ValueError,KeyError,TypeError,StopIteration):
            pass
    # Draft never overwrites an earlier finished page.
    import hashlib
    token=hashlib.sha256(str(selected['id']).encode()).hexdigest()[:12]
    file=workspace_path(out,Path('05_单框预览')/f'{Path(jp).stem}-{token}.png')
    if file.resolve() in (Path(jp).resolve(),Path(cn).resolve()):
        raise ValueError('预览不能写回原图。')
    save_png(file,result)
    save_document(workspace_sidecar(out,file),dict(region=reports[0],outside_changed=0,
        approval_changed=False,canvas=canvas,donor_scale=1.0,review=selected))
    return file
