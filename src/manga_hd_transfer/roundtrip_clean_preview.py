"""Verified, editable clean plate for the standalone white-return workflow."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

from . import roundtrip_service as service
from .roundtrip_composite import mask_for, read
from .roundtrip_geometry import bounds, validate
from .roundtrip_registration import white_return_for_paste
from .roundtrip_white_layer import (
    prepare_white_layer, render_white_layer, scaled_box, validated_paste_offset,
    validated_paste_scale,
)
from .roundtrip_whole_area import verify_export

SECTION = '07_清底预览'
REVIEW_FIELDS = ('id','origin','approved','no_paste','focus_review','clear','donor','kind',
                 'whole_area','whole_area_scope','color','ink_style','paste_offset','paste_scale')


def ui_signature(row):
    reg=row.get('registered') or {}
    meta=row.get('meta') or {}
    result=(bool(row.get('direct_unchecked')),str(row.get('source')),str(row.get('return')),reg.get('return_sha256'),
            reg.get('aligned_sha256'),meta.get('export_sha256'),
            [{**{k:r.get(k) for k in REVIEW_FIELDS},
              **({'ink_fill':r['ink_fill']} if r.get('ink_fill','auto')!='auto' else {}),
              **({'white_outline_px':r['white_outline_px']} if r.get('white_outline_px') is not None else {}),
              **({'allow_donor_extension':True} if r.get('allow_donor_extension') is True else {}),
              **({'independent_donor':True} if r.get('independent_donor') is True else {}),
              **({'ink_face':r['ink_face']} if r.get('ink_face','original')!='original' else {})}
             for r in row.get('edits',[])])
    if row.get('direct_unchecked') and row.get('direct_excluded'):
        result+= (sorted(row['direct_excluded']),)
    return hashlib.sha256(json.dumps(result,sort_keys=True,ensure_ascii=False).encode()).hexdigest()


def _fingerprints(src, ret, registered, data, root):
    aligned=Path(registered['path'])
    export=service.workspace_path(root, Path('01_透明导出')/f'{src.stem}.png')
    manifest=service.workspace_path(root, Path('01_透明导出')/f'{src.stem}.json')
    files={src:data['source_sha256'],ret:registered['return_sha256'],aligned:registered['aligned_sha256']}
    for path,digest in files.items():
        if not path.is_file() or service.sha(path)!=digest:
            raise ValueError('原图或回传已变化，请重新配准与预览。')
    original,donor=read(src),read(aligned)
    if original.shape!=donor.shape:raise ValueError('配准尺寸不符。')
    coverage,export_sha,manifest_sha=verify_export(original,data,export,manifest)
    files.update({export:export_sha,manifest:manifest_sha})
    return original,donor,coverage,files


def _check(state):
    for path,digest in state['files'].items():
        if not path.is_file() or service.sha(path)!=digest:
            raise ValueError('预览所用文件已变化；请重新生成清底预览。')
    path=state.get('path')
    if path is not None and (not path.is_file() or service.sha(path)!=state['preview_sha256']):
        raise ValueError('清底预览文件已变化；请重新生成清底预览。')


def _write_preview(state, *, stopped=lambda:False):
    if state.get('early'):
        from .roundtrip_detect_clean import save
        return save(state,stopped=stopped)
    path=service.workspace_path(state['root'], Path(SECTION)/f"{state['source'].stem}{'-直接' if state.get('direct') else ''}.png")
    if path in state['files']:raise ValueError('清底预览不能覆盖输入。')
    if stopped():return None
    imported_path=state.get('imported_clean_path')
    if (imported_path is not None
            and np.array_equal(state['prepared']['cleaned'],read(imported_path))):
        return dict(state,path=imported_path,preview_sha256=state['imported_clean_sha256'])
    service.save_png(path,state['prepared']['cleaned'])
    return dict(state,path=path,preview_sha256=service.sha(path))


def prepare(src, returned, registered, data, edits, root, *, selected_only=False, direct=False, stopped=lambda:False):
    from .roundtrip_auto import layered_candidates
    src,returned,root=map(Path,(src,returned,root))
    metrics=registered.get('metrics',{})
    if not white_return_for_paste(metrics) or data.get('workflow')=='unified_lama':
        raise ValueError('清底预览需要先导入白底文字回传。')
    rows=[e for e in edits if not selected_only or e.get('approved')]
    _reviewed,candidates=layered_candidates(rows,data['regions'])
    if not direct and not candidates:raise ValueError('没有选中可回贴的框。请勾选右侧想导入的区域。')
    for r in ([] if direct else candidates):
        if r.get('whole_area'):raise ValueError('请拆回单个气泡或文字框后再生成清底。')
        for field in ('clear','donor'):validate(r[field],data['width'],data['height'])
    original,donor,coverage,files=_fingerprints(src,returned,registered,data,root)
    if stopped():return None
    from .roundtrip_detect_clean import load as load_detect_clean
    from .roundtrip_imported_clean import load as load_imported
    imported=load_imported(src,root)
    early=None
    if imported:
        files.update({imported['path']:imported['sha256'],imported['marker']:imported['marker_sha256']})
    else:
        early=load_detect_clean(src,data,root) or load_detect_clean(src,data,root,free_only=True)
    if direct:
        from .roundtrip_direct_white import masks_and_matte
        prepared=masks_and_matte(original,donor,coverage,data['regions'],edits,early=early,
                                 imported=read(imported['path']) if imported else None)
        state=dict(source=src,return_path=returned,root=root,registered=registered,files=files,
                   reviews=edits,prepared=prepared,selected_only=False,undo=[],direct=True,
                   imported_clean_sha256=imported['sha256'] if imported else None,
                   imported_clean_path=imported['path'] if imported else None)
        _check(state)
        return _write_preview(state,stopped=stopped)
    prepared=prepare_white_layer(original,donor,coverage,data['regions'],candidates,
                                 metrics.get('bubble_matches',{}),automatic=True,early=early,
                                 imported=read(imported['path']) if imported else None,
                                 sparse_proof=metrics.get('proof')=='sparse_balloon_lines')
    from .roundtrip_repair_scope import manual_guard
    regions={r['id']:r for r in data['regions']}
    h,w=coverage.shape
    prepared['expand_guards']={}
    for row in candidates:
        key=row['id']
        if key not in prepared['guards']:continue
        normal=prepared['guards'][key]
        region=regions[key]
        # Compare to the shape carried by the detector, not the donor.
        edited=row['clear'] != (region.get('shape') or region['bbox_xyxy'])
        guard=manual_guard(region,data['regions'],w,h,window=normal[0],coverage=coverage,
                           approved=row['clear'] if edited else None)
        if guard is not None:prepared['expand_guards'][key]=guard
    state=dict(source=src,return_path=returned,root=root,registered=registered,files=files,
               reviews=candidates,prepared=prepared,selected_only=selected_only,undo=[],
               imported_clean_sha256=imported['sha256'] if imported else None,
                   imported_clean_path=imported['path'] if imported else None)
    _check(state)
    return _write_preview(state,stopped=stopped)


def repair_guard(state, key, *, expand=False):
    if not state:return None
    prepared=state['prepared']
    return prepared.get('expand_guards' if expand else 'guards',{}).get(key)


def _fix_bounds(state, key, shape, *, clip=False, expand=False):
    prepared=state['prepared'];h,w=prepared['clear'].shape
    current_scope=repair_guard(state,key,expand=expand)
    if current_scope is None:
        raise ValueError('当前框不支持扩展修补。' if expand else '请选一个已进入本次清底预览的框。')
    shape=validate(shape,w,h)
    x,y,u,v=bounds(shape)
    if (u-x)*(v-y)>140000:raise ValueError('请缩小到一个气泡或一处底纹。')
    window=np.s_[y:v,x:u]
    authorized=np.zeros((v-y,u-x),bool)
    crop,guard=current_scope
    a,b=crop[1].start,crop[0].start
    r,t=crop[1].stop,crop[0].stop
    x0,y0,x1,y1=max(a,x),max(b,y),min(r,u),min(t,v)
    if x1<=x0 or y1<=y0:raise ValueError('修补范围不在当前框内。')
    authorized[y0-y:y1-y,x0-x:x1-x]=guard[y0-b:y1-b,x0-a:x1-a]
    offset=[x,y,x,y] if np.ndim(shape)==1 else [x,y]
    mask=mask_for(authorized.shape,(np.asarray(shape,np.int32)-offset).tolist())>0
    candidates=int(mask.sum())
    if clip:
        mask &= authorized
    elif not mask.any() or np.any(mask & ~authorized):
        raise ValueError('修补不能超出当前框核验的清底范围，也不能擦到气泡边框。')
    if state.get('early'):
        i=state['keys'][key][0]
        labels=state['early_labels'][window]
        others=(labels!=0)&(labels!=i)
        if clip:mask &= ~others
        elif np.any(mask & others):
            raise ValueError('修补触及另一文字框，请缩小选区。')
    if not mask.any():raise ValueError('笔画没有落在当前框的可修补范围内。')
    return (x,y,u,v),window,mask,candidates-int(mask.sum())


def repair(state, key, shape, method, color=None, *, stopped=lambda:False, clip=False, expand=False):
    _check(state)
    from .roundtrip_detect_clean import FREE_KEY, FREE_LABEL, MAX_FIXES, free_selection
    previous=state['prepared']
    free=key==FREE_KEY
    if free:
        imported_paper = (method=='paper' and
                          (previous.get('inference',{}).get('backend')=='manual-clean-plate' or state.get('imported_clean_sha256')))
        free_brush=(method=='quick_heal' or (method in {'lama','lama_ctx'} and state.get('direct')))
        if not state.get('early') and not imported_paper and not free_brush:
            raise ValueError('仅检测清底或已核验的手动清底渐变模式支持自由修补。')
        h,w=previous['clear'].shape
        shape,window,mask=free_selection(shape,w,h)
        box=bounds(shape)
        excluded=0
    else:
        box,window,mask,excluded=_fix_bounds(state,key,shape,clip=clip,expand=expand)
    if len(previous['fixes'])>=MAX_FIXES:
        raise ValueError('本页修补记录已满，请先确认并检查清底。')
    if stopped():return None
    prepared=dict(previous, cleaned=previous['cleaned'].copy(),fix_mask=previous['fix_mask'].copy(),
                  fixes=list(previous['fixes']))
    before=previous['cleaned'][window].copy()
    prior_mask=previous['fix_mask'][window].copy()
    if method=='solid':
        if (not isinstance(color,(list,tuple)) or len(color)!=3
            or any(type(c) is not int or not 0<=c<=255 for c in color)):
            raise ValueError('请选择有效的填充颜色。')
        prepared['cleaned'][window][mask]=color
    elif method=='quick_heal':
        from .roundtrip_direct_white import quick_heal
        x,y,u,v=box;h,w=previous['clear'].shape
        a,b,c,d=max(0,x-20),max(0,y-20),min(w,u+20),min(h,v+20)
        local=np.zeros((d-b,c-a),bool);local[y-b:v-b,x-a:u-a]=mask
        result=quick_heal(previous['cleaned'][b:d,a:c],local)
        prepared['cleaned'][window][mask]=result[y-b:v-b,x-a:u-a][mask]
    elif method=='koharu_native':
        from .koharu_native_cleanup import brush
        gesture=np.zeros_like(prepared['clear'])
        gesture[window]=mask
        response=brush(previous['cleaned'],gesture,stopped=stopped)
        if response is None or stopped():return None
        result,changed=response
        if not changed.any():raise ValueError('Koharu 原生笔刷没有改动所涂区域。')
        prepared['cleaned'][window][mask]=result[window][mask]
    elif method in {'lama','lama_ctx','paper'}:
        x,y,u,v=box;h,w=prepared['clear'].shape
        margin=256 if method=="lama_ctx" else 112
        a,b,c,d=max(0,x-margin),max(0,y-margin),min(w,u+margin),min(h,v+margin)
        current=previous['cleaned'][b:d,a:c]
        local=np.zeros(current.shape[:2],bool);local[y-b:v-b,x-a:u-a]=mask
        if method=='paper':
            from .roundtrip_manual_paper import repair_paper
            reference=None
            if (previous.get('inference',{}).get('backend')=='manual-clean-plate' or state.get('imported_clean_sha256')):
                reference=read(state['source'])[b:d,a:c]
                if free:
                    import cv2 as cv
                    gray=cv.cvtColor(current,cv.COLOR_RGB2GRAY)
                    edge=cv.morphologyEx(gray,cv.MORPH_GRADIENT,np.ones((3,3),np.uint8))
                    # This operation targets a stain on a smooth plate, not line art.
                    strong=local & (edge>30)
                    if strong.any():
                        # A tiny bright island already altered by import is
                        # a residual highlight, not intact panel line art.
                        altered=np.abs(current.astype(np.int16)-reference).max(2)>=24
                        _,_,stats,_=cv.connectedComponentsWithStats(strong.astype(np.uint8))
                        safe=(np.all((altered & (gray>=213))[strong])
                              and np.all(stats[1:,4]<=12) and strong.sum()<=40)
                    else:
                        safe=True
                    if not safe or not np.any(previous['clear'][window]&mask):
                        raise ValueError('选区跨过画面边线，或没有导入清底留下的修补痕迹；请缩小范围。')
            result=repair_paper(current,local,imported_reference=reference)
            verified=True
        else:
            from .roundtrip_white_layer import run_lama
            result,info=run_lama(current.copy(),local,**({"crop_margin":256} if method=="lama_ctx" else {}))
            verified=info.get('real_inference')
        if not verified or np.any(result[~local]!=current[~local]):
            raise RuntimeError('区域修补未通过清底核验。')
        prepared['cleaned'][window][mask]=result[y-b:v-b,x-a:u-a][mask]
    else:raise ValueError('不支持该清底工具。')
    prepared['fix_mask'][window]|=mask
    action=dict(id=key,method=method,box=list(box),pixels=int(mask.sum()))
    if excluded:action['clipped_pixels']=excluded
    if free:
        action.update(gesture=shape)
    elif expand:
        action.update(expanded=True,gesture=validate(shape,prepared['clear'].shape[1],prepared['clear'].shape[0]))
    prepared['fixes'].append(action)
    result=dict(state,prepared=prepared)
    snapshot=(window,before,prior_mask)
    if state.get('early'):
        labels=state['early_labels'].copy()
        snapshot+=(labels[window].copy(),)
        labels[window][mask]=FREE_LABEL if free else state['keys'][key][0]
        result['early_labels']=labels
    result['undo']=(state['undo']+[snapshot])[-6:]
    _check(state)
    return _write_preview(result,stopped=stopped)


def undo(state, *, stopped=lambda:False):
    _check(state)
    if not state['undo']:return state
    window,before,mask,*prior_labels=state['undo'][-1]; old=state['prepared']
    p=dict(old,cleaned=old['cleaned'].copy(),fix_mask=old['fix_mask'].copy(),fixes=old['fixes'][:-1])
    p['cleaned'][window]=before;p['fix_mask'][window]=mask
    result=dict(state,prepared=p,undo=state['undo'][:-1])
    if prior_labels:
        labels=state['early_labels'].copy();labels[window]=prior_labels[0]
        result['early_labels']=labels
    return _write_preview(result,stopped=stopped)


def position_preview(state, key, offset, scale=None):
    """Return a validated draft frame without re-running or writing clean-up."""
    _check(state)
    if state.get('early'):
        raise ValueError('请先生成白底回传的清底预览。')
    offset=validated_paste_offset(offset)
    prepared=state['prepared']
    positions=dict(prepared.get('placements',{}))
    if key not in positions:
        raise ValueError('当前框没有可移动的译字。')
    positions[key]=(positions[key][0],offset)
    scales=dict(prepared.get('scales',{}))
    scales[key]=validated_paste_scale(scales.get(key,100) if scale is None else scale)
    p=dict(prepared,placements=positions,scales=scales)
    reviews=[dict(row,paste_offset=list(offset),paste_scale=scales[key]) if row['id']==key else row for row in state['reviews']]
    original=read(state['source'])
    donor=read(Path(state['registered']['path']))
    frame,mask,_,_=render_white_layer(original,donor,p)
    if np.any(frame[~mask]!=original[~mask]):
        raise ValueError('预览超出核对范围。')
    _check(state)
    return dict(state,prepared=p,reviews=reviews),frame


def position_box(state, key, offset=(0,0), scale=100):
    for i,crop,old,glyph,*_ in state['prepared']['plans']:
        if i==key:
            y,x=np.nonzero(glyph)
            box=[int(x.min()+crop[1].start),int(y.min()+crop[0].start),
                 int(x.max()+crop[1].start+1),int(y.max()+crop[0].start+1)]
            a,b,c,d=box
            return list(scaled_box(box,((a+c)/2,(b+d)/2),offset,scale))
    raise ValueError('当前框没有可移动的译字。')


def finish(state, *, stopped=lambda:False):
    _check(state)
    if state.get('early'):raise ValueError('先导入 Gemini 回传，再确认贴字。')
    prepared=state['prepared']
    original=read(state['source'])
    donor=read(Path(state['registered']['path']))
    if state.get('direct'):
        from .roundtrip_direct_white import render
        final,mask,entries,pending=render(original,prepared)
    else:
        final,mask,entries,pending=render_white_layer(original,donor,prepared)
        for entry in entries:
            entry['layout_xyxy']=position_box(state,entry['id'],entry['paste_offset'],entry['paste_scale'])
    if np.any(final[~mask]!=original[~mask]):
        raise RuntimeError('发现清底范围外修改，已拒绝写入。')
    if not entries:
        raise ValueError('没有提取到可实际贴入的译字，未写成品；请核对回传与勾选框。')
    _check(state)
    if stopped():return None
    stem=state['source'].stem
    dst=service.workspace_path(state['root'],Path('03_回贴成品')/f"{stem}{'-直接回贴' if state.get('direct') else ''}.png")
    if dst in state['files']:raise ValueError('成品不能覆盖输入。')
    service.save_png(dst,final)
    reg=state['registered']
    service.save_document(service.workspace_sidecar(state['root'],dst),dict(
        regions=entries,pending=pending,outside_changed=0,registration=reg['metrics'],
        skipped_region_checks=bool(state.get('direct')),
        complete_color_lettering=prepared.get('direct_color_ids',[]),
        bubble_text_fit=prepared.get('direct_bubble_layout',{}),
        duplicate_caption_layers=prepared.get('caption_owners',{}),
        whole_open_text_layers=prepared.get('whole_open_text_layers',{}),
        excluded_regions=prepared.get('direct_excluded',[]),
        white_fill_unavailable=[entry['id'] for entry in entries
            if entry.get('white_fill_pixels',0)==0 and any(
                row['id']==entry['id'] and row.get('ink_fill') in ('white','solid_white') for row in state['reviews'])],
        no_visible_return=prepared.get('direct_blank',[]),no_erase_mask=prepared.get('direct_no_erase',[]),
        source_sha256=state['files'][state['source']],return_sha256=reg['return_sha256'],
        aligned_sha256=reg['aligned_sha256'],output_sha256=service.sha(dst),
        clean_preview_sha256=state['preview_sha256'],
        clean_preview_rel=state['path'].relative_to(Path(state['root']).resolve()).as_posix(),
        clean_fix_actions=prepared['fixes'],
        imported_clean_sha256=state.get('imported_clean_sha256'),
        detection_reused_pixels=prepared['detection_reused_pixels'],
        detection_fix_actions=prepared['detection_fix_actions'],
        review_scopes=[{k:r[k] for k in ('id','clear','donor','paste_offset','paste_scale','ink_fill','white_outline_px','allow_donor_extension','ink_face') if k in r} for r in state['reviews']]))
    return dst
