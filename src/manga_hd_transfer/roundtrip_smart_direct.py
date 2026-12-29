"""Smart paired transfer: preserve white-container Direct; independently repair open lettering.

All geometry is read-only during classification. White proof is local background
evidence outside *both* model-backed glyph masks. Ambiguous regions never gain
a new write permission, and a failed real LaMa never becomes an opaque patch.
"""
from __future__ import annotations
from collections import Counter
from pathlib import Path
import math
import cv2 as cv
import numpy as np
from .roundtrip_composite import read,mask_for
from .roundtrip_geometry import bounds,validate
from .roundtrip_area_budget import within_roi_budget
from .roundtrip_paired_mask import _support,_grow,render_pair
from . import roundtrip_paired_lama_layer as lama

def _paper(image,scope,seed):
    gray=cv.cvtColor(image,cv.COLOR_RGB2GRAY)
    neutral=np.ptp(image,axis=2)<=15
    # Sample outside the native mask and its JPEG/anti-alias fringe. The
    # near ring is especially useful for dense vertical glyphs in white boxes.
    outside=scope&~_grow(seed,2)
    near=outside&_grow(seed,14)
    if near.sum()<48:near=outside
    bright=(gray>=236)&neutral
    if outside.sum()<64 or outside.sum()<.08*scope.sum() or near.sum()<48:
        return dict(valid=False,white=False,complex=False,white_ratio=0.,near_white=0.)
    def frac(m,where):return float(np.count_nonzero(m&where))/max(1,int(where.sum()))
    all_white=frac(bright,outside);near_white=frac(bright,near)
    dark=frac((gray<215)|~neutral,near);median=float(np.median(gray[near]))
    # Large flat white surface must be connected near the text, not alternating
    # white halftone dots. A border outside the near ring does not disqualify
    # an otherwise white speech bubble or caption.
    white_pixels=bright&outside
    n,_,stats,_=cv.connectedComponentsWithStats(white_pixels.astype(np.uint8),8)
    connected=(int(stats[1:,4].max(initial=0))/max(1,int(white_pixels.sum()))) if n>1 else 0.
    white=bool((all_white>=.86 and near_white>=.87 and connected>=.37 and median>=243)
               or (all_white>=.66 and near_white>=.94 and connected>=.40 and median>=245)
               or (all_white>=.84 and near_white>=.84 and connected>=.75 and median>=245 and dark<=.10))
    # Positive evidence of a darker or textured field, not merely failure to
    # prove white. Anti-aliased lettering alone cannot qualify.
    complex_=bool(not white and dark>=.20 and all_white<=.82 and near_white<=.80)
    return dict(valid=True,white=white,complex=complex_,white_ratio=round(all_white,5),
                near_white=round(near_white,5),near_nonwhite=round(dark,5),
                connected_white=round(connected,5),near_median=round(median,2))

def _scope_plan(src,donor,region,row):
    h,w=src.shape[:2]
    clear=validate(row['clear'],w,h);take=validate(row['donor'],w,h)
    a,b,c,d=bounds(clear);e,f,g,i=bounds(take)
    l,t,R,B=min(a,e),min(b,f),max(c,g),max(d,i)
    if not within_roi_budget(R-l,B-t):raise ValueError('智能回贴范围超出安全预算。')
    old_scope=mask_for(src.shape,clear)>0;new_scope=mask_for(src.shape,take)>0
    old=_support(region.get('cleanup_glyph_mask'),(h,w),old_scope,row['id'])
    new=_support(region.get('donor_glyph_mask'),(h,w),new_scope,row['id'])
    sl=np.s_[t:B,l:R]
    target=_paper(src[sl],old_scope[sl],old[sl])
    translation=_paper(donor[sl],new_scope[sl],new[sl])
    # White original surfaces never reach LaMa in Smart mode. A discordant
    # donor background is a review issue, not a reason to modify a white box.
    if row.get('white_outline_px') is not None:
        # An explicit white-outline width (incl. 0 = remove) is a repair
        # instruction; the direct route ignores it, so route through the
        # independent-layer renderer that honours it.
        route='lama';reason='已显式设置白边宽度，走独立字层渲染以完整应用/去除白边。'
    elif target['white']:
        route='direct' if translation['white'] else 'review'
        reason='双侧字外连通白底，保持原 Direct 像素。' if route=='direct' else '日文白底明确，但译图底色证据不足；保留原图待复核。'
    elif target['complex'] and translation['valid']:
        route='lama'
        reason='日文字外有可靠深色/纹理背景；验证独立墨迹后仅清日文蒙版。'
    else:
        route='review'
        reason='未能可靠区分白底与开放文字；保留原图待复核。'
    return dict(id=row['id'],route=route,reason=reason,target=target,donor=translation,
                rect=(l,t,R,B),scope=(old_scope|new_scope)[sl].copy(),edit=row)

def classify(src,donor,regions,edits,*,stopped=lambda:False,selected_only=False,protected=None):
    if src.shape!=donor.shape or src.ndim!=3 or src.shape[2]!=3:raise ValueError('供图画布不一致。')
    by_id={r['id']:r for r in regions};counts=Counter(e.get('id','') for e in edits);plans=[];pending={};decisions=[]
    for row in edits:
        if stopped():return None,pending,decisions
        k=row.get('id','')
        if row.get('no_paste') or row.get('auto_covered') or (selected_only and not row.get('approved')):continue
        if counts[k]!=1:
            pending[k]='重复区域 ID，拒绝。';continue
        try:
            r=by_id.get(k)
            if not r or row.get('focus_review') or r.get('focus_review'):raise ValueError('未知或待复核区域。')
            p=_scope_plan(src,donor,r,row)
            if protected is not None and p['route']=='lama':
                l,t,R,B=p['rect']
                if np.any(p['scope']&protected[t:B,l:R]):
                    p['route']='review';p['reason']='可能与已保护白底或排除区域交叠，不进行 LaMa。'
            plans.append(p)
        except (ValueError,TypeError,KeyError,cv.error) as e:pending[k]=str(e)
    # Conflict across routes must not become order-dependent. The existing
    # renderers independently handle physical intersections within one route.
    for i,p in enumerate(plans):
        for q in plans[i+1:]:
            if p['route']==q['route']:continue
            l,t,r,b=p['rect'];L,T,R,B=q['rect'];x,y,u,v=max(l,L),max(t,T),min(r,R),min(b,B)
            if x<u and y<v and np.any(p['scope'][y-t:v-t,x-l:u-l]&q['scope'][y-T:v-T,x-L:u-L]):
                pending[p['id']]=pending[q['id']]='不同路由选区交叠；请复核。'
    for p in plans:
        if p['route']=='review':pending.setdefault(p['id'],p['reason'])
        decisions.append({k:v for k,v in p.items() if k not in ('scope','edit')})
    return plans,pending,decisions

def render(src,donor,regions,edits,*,stopped=lambda:False,selected_only=False,
           high_contrast=False,inpaint=None,complex_only=False,protected=None,strong_face=False,legacy_gray=False,
           pixel_faithful=False,legacy_rgb=None):
    plans,pending,decisions=classify(src,donor,regions,edits,stopped=stopped,
                                    selected_only=selected_only,protected=protected)
    if plans is None:return None
    dirs=[p['edit'] for p in plans if p['route']=='direct' and p['id'] not in pending]
    opens=[p['edit'] for p in plans if p['route']=='lama' and p['id'] not in pending]
    h,w=src.shape[:2];direct_auth=np.zeros((h,w),bool);entries=[];output=src.copy()
    if dirs and not complex_only:
        d,dmask,dentries,dpending=render_pair(src,donor,regions,dirs,stopped=stopped,high_contrast=high_contrast)
        if d is None:return None
        output=d;direct_auth=dmask;entries.extend(dentries);pending.update(dpending)
    layer_result=None;model_error=None
    if opens and not stopped():
        try:
            layer_result=lama.render(src,donor,regions,opens,stopped=stopped,
                        high_contrast=high_contrast,inpaint=inpaint,smart_outline=True,faithful_face=not strong_face,
                        face_variant=None if strong_face or legacy_gray else 'restore')
            if layer_result is None:return None
            pending.update(layer_result.get('pending',{}))
        except (ValueError,RuntimeError,OSError,cv.error) as exc:
            # Never substitute OpenCV or a donor rectangle for failed LaMa.
            model_error=str(exc)[:800]
            for e in opens:pending[e['id']]='真实 LaMa 未完成；保留日文原图，待复核。'+model_error
    if stopped():return None
    clean=output.copy();authorized=direct_auth.copy();complex_mask=np.zeros((h,w),bool)
    raw_clean=None;layer=np.zeros((h,w,4),np.uint8);model_mask=np.zeros((h,w),bool)
    active_scope=np.zeros((h,w),bool);attempted_scope=np.zeros((h,w),bool);complex_entries=[]
    open_ids={e['id'] for e in opens}
    for p in plans:
        if p['id'] in open_ids:
            l,t,r,b=p['rect'];attempted_scope[t:b,l:r]|=p['scope']
    if layer_result and layer_result.get('output') is not None:
        if pixel_faithful and not high_contrast:
            from .roundtrip_pixel_faithful import complex_pixels
            layer_result=complex_pixels(src,donor,regions,opens,layer_result)
        complex_mask=layer_result['authorized'];model_mask=layer_result['mask']
        if np.any(direct_auth&complex_mask):raise RuntimeError('Direct 与 LaMa 授权蒙版交叠，拒绝合成。')
        output[complex_mask]=layer_result['output'][complex_mask]
        clean[complex_mask]=layer_result['base'][complex_mask]
        raw_clean=layer_result['base'];layer=layer_result['layer'];authorized|=complex_mask
        complex_entries=layer_result['entries'];entries.extend(complex_entries)
        done={x['id'] for x in complex_entries}
        for p in plans:
            if p['id'] in done:
                l,t,r,b=p['rect'];active_scope[t:b,l:r]|=p['scope']
    white_scope=np.zeros((h,w),bool);white_mask=np.zeros((h,w),bool);white_checks=[]
    if pixel_faithful and not high_contrast:
        from .roundtrip_pixel_faithful import white_pixels
        by_id={r['id']:r for r in regions}
        reference=legacy_rgb if legacy_rgb is not None else output.copy()
        for p in plans:
            if stopped():return None
            if p['route']!='direct' or p['id'] in pending and p['edit'] not in dirs:continue
            # Avoid resetting another review scope or verified complex region.
            e=p['edit']
            try:fix,check=white_pixels(src,donor,reference,by_id[p['id']],e)
            except (ValueError,RuntimeError,cv.error) as exc:
                white_checks.append(dict(id=p['id'],reject=str(exc)));continue
            white_checks.append(check)
            if fix is None:continue
            sc=fix['scope'];cover=fix['cover']
            conflict=np.any(sc&(attempted_scope|white_scope))
            if not conflict:
                for other in plans:
                    if other is p:continue
                    l,t,r,b=other['rect']
                    if np.any(sc[t:b,l:r]&other['scope']):conflict=True;break
            if conflict:check['reject']='原像素白底候选与其他授权框交叠。';continue
            # Reset only this admitted text scope to original target and paste
            # independently verified donor pixels. Base+RGBA replay exact.
            output[sc]=src[sc];output[cover]=donor[cover];clean[sc]=src[sc]
            layer[sc]=0;layer[cover,:3]=donor[cover];layer[cover,3]=255
            authorized[sc]=False;authorized[cover]=True
            direct_auth[sc]=False;direct_auth[cover]=True
            white_scope|=sc;white_mask|=cover
            entries=[v for v in entries if v['id']!=p['id']]
            entries.append(fix['entry']);pending.pop(p['id'],None)
            check['applied']=True
    if np.any(output[~authorized]!=src[~authorized]):raise RuntimeError('智能回贴超出授权蒙版。')
    alpha=layer[...,3].astype(np.float32)/255.
    replay=np.rint(clean.astype(np.float32)*(1.-alpha[...,None])+layer[...,:3].astype(np.float32)*alpha[...,None]).astype(np.uint8)
    if np.any(replay!=output):raise RuntimeError('智能回贴不能由 Direct 底图与独立译字层精确重现。')
    applied={e['id']:e['backend'] for e in entries}
    for decision in decisions:
        key=decision['id'];decision['status']=('applied' if key in applied else 'review' if key in pending else 'unchanged_direct_route')
        if key in pending:decision['detail']=pending[key]
    return dict(output=output if entries else None,base=clean,layer=layer,raw_clean=raw_clean,model_mask=model_mask,
                direct_authorized=direct_auth,complex_authorized=complex_mask,complex_scope=active_scope,attempted_complex_scope=attempted_scope,
                authorized=authorized,pending=pending,entries=entries,decisions=decisions,model_error=model_error,
                white_fix_scope=white_scope,white_fix_mask=white_mask,white_pixel_checks=white_checks,
                diagnostics=layer_result.get('diagnostics',{}) if layer_result else {})

def preview(jp,cn,registered,meta,edits,out,*,stopped=lambda:False,selected_only=False,high_contrast=False,strong_face=False,legacy_gray=False,pixel_faithful=False):
    from . import roundtrip_service as service
    jp,cn=Path(jp),Path(cn);aligned=Path(registered['path'])
    def verified():
        return (service.sha(jp)==meta['source_sha256'] and service.sha(cn)==registered['return_sha256']
                and service.sha(aligned)==registered['aligned_sha256'])
    if not verified() or registered.get('metrics',{}).get('origin') not in {'imported_project','workspace_cache','reverified_project_pair'}:
        raise ValueError('智能 Direct 需要已核验的同页配对。')
    src,donor=read(jp),read(aligned)
    if [src.shape[1],src.shape[0]]!=[meta.get('width'),meta.get('height')]:raise ValueError('检测尺寸与原图不一致。')
    suffix='-smart-direct'+('-white' if high_contrast else '')+('-pixels' if pixel_faithful else ('-strong' if strong_face else ('' if legacy_gray else '-strokes')))
    prefix=jp.stem+suffix
    def artifact(s):return service.workspace_path(out,Path('04_一键预览')/(jp.stem+s+'.png'))
    paths={k:service.workspace_path(out,Path('04_一键预览')/(prefix+s+'.png')) for k,s in
           [('output',''),('base','-base'),('layer','-ink'),('raw_clean','-lama-clean')]}
    candidates=[artifact(s) for s in ('-smart-direct-pixels','-smart-direct-white-pixels','-smart-direct-strokes','-smart-direct-white-strokes','-smart-direct','-smart-direct-white','-smart-direct-strong','-smart-direct-white-strong','-lama-layer','-lama-layer-white')]
    def cached(a,m):
        return lama._cached_inpaint(a,m,candidates,meta['source_sha256'],registered['return_sha256'],registered['aligned_sha256'],stopped)
    result=render(src,donor,meta['regions'],edits,stopped=stopped,selected_only=selected_only,high_contrast=high_contrast,inpaint=cached,strong_face=strong_face,legacy_gray=legacy_gray,pixel_faithful=pixel_faithful)
    if result is None:return None,{}
    if stopped() or not verified():raise ValueError('处理期间输入已变化或停止。')
    if any(p.resolve() in {jp.resolve(),cn.resolve(),aligned.resolve()} for p in paths.values()):raise ValueError('预览不能覆盖原始输入。')
    audit=dict(mode='smart_direct',approved_for_publication=False,source_sha256=meta['source_sha256'],
        return_sha256=registered['return_sha256'],aligned_sha256=registered['aligned_sha256'],
        regions=result['entries'],pending=result['pending'],decisions=result['decisions'],model_error=result['model_error'],
        outside_changed=0,real_inference=bool(result['diagnostics'].get('real_inference')),
        direct_px=int(result['direct_authorized'].sum()),model_mask_px=int(result['model_mask'].sum()),
        model_mask_sha256=lama._mask_digest(result['model_mask']),reused_verified_clean=bool(result['diagnostics'].get('reused_verified_clean')),
        selected_only=bool(selected_only),high_contrast_requested=bool(high_contrast),strong_face=bool(strong_face),
        legacy_gray=bool(legacy_gray and not strong_face),pixel_faithful=bool(pixel_faithful),white_pixel_checks=result['white_pixel_checks'],glyph_face_style='r43_exact_donor' if pixel_faithful else ('r40_strong' if strong_face else ('r41_donor_gray' if legacy_gray else 'r42_stroke_complete')),unmatched=meta.get('paired_detection',{}))
    if result['output'] is None:
        service.save_document(service.workspace_path(out,Path('04_一键预览')/(prefix+'-待复核.json')),audit)
        return None,result['pending']
    for k,p in paths.items():
        if result[k] is not None:service.save_png(p,result[k])
    audit.update(output_sha256=service.sha(paths['output']),base_name=paths['base'].name,base_sha256=service.sha(paths['base']),
                ink_name=paths['layer'].name,ink_sha256=service.sha(paths['layer']))
    if result['raw_clean'] is not None:
        audit.update(clean_name=paths['raw_clean'].name,clean_sha256=service.sha(paths['raw_clean']))
    service.save_document(service.workspace_sidecar(out,paths['output']),audit)
    return paths['output'],result['pending']
