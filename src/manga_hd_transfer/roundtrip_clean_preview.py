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

from .roundtrip_style_preferences import LETTERING_STYLE_REVISION

SECTION = '07_清底预览'
REVIEW_FIELDS = ('id','origin','approved','no_paste','focus_review','clear','donor','kind',
                 'whole_area','whole_area_scope','color','ink_style','paste_offset','paste_scale')


def ui_signature(row):
    reg=row.get('registered') or {}
    meta=row.get('meta') or {}
    result=(bool(row.get('direct_unchecked')),str(row.get('source')),str(row.get('return')),reg.get('return_sha256'),
            reg.get('aligned_sha256'),meta.get('export_sha256'),
            [{**{k:r.get(k) for k in REVIEW_FIELDS},
              **({'resample_revision':r['resample_revision']} if r.get('resample_revision') else {}),
              **({'ink_fill':r['ink_fill']} if r.get('ink_fill','auto')!='auto' else {}),
              **({'ink_hollow_lock':True} if r.get('ink_hollow_lock') is True else {}),
              **({'white_outline_px':r['white_outline_px']} if r.get('white_outline_px') is not None else {}),
              **({'allow_donor_extension':True} if r.get('allow_donor_extension') is True else {}),
              **({'independent_donor':True} if r.get('independent_donor') is True else {}),
              **({'donor_only':True} if r.get('donor_only') is True else {}),
              **({'split_ink_mask':r['split_ink_mask']} if r.get('split_ink_mask') else {}),
              **({'split_anchor_xy':r['split_anchor_xy']} if r.get('split_anchor_xy') else {}),
              **({'ink_face':r['ink_face']} if r.get('ink_face','original')!='original' else {}),
              **({'ink_palette':r['ink_palette']} if r.get('ink_palette') else {}),
              **({'connected_backing':r['connected_backing']} if r.get('connected_backing') is not None else {}),
              **({'connected_backing_px':r['connected_backing_px']} if r.get('connected_backing_px') is not None else {})}
             for r in row.get('edits',[])])
    if row.get('direct_unchecked') and row.get('direct_excluded'):
        result+= (sorted(row['direct_excluded']),)
        if row.get('restore_excluded_original'):
            result+=(('restore_excluded_original',True),)
    if (row.get('translation_brush') or {}).get('actions'):
        result+=(('translation_brush',row['translation_brush']),)
    if (row.get('result_brush') or {}).get('actions'):
        result+=(('result_brush',row['result_brush']),)
    return hashlib.sha256(json.dumps(result,sort_keys=True,ensure_ascii=False).encode()).hexdigest()


def _full_sheet_donor(registered):
    from PIL import Image
    with Image.open(registered['path']) as image:
        # Only the explicit transparent-lettering registration path produces
        # an RGBA cache; legacy export-stencil alpha is not glyph alpha.
        return np.array(image.convert('RGBA' if registered.get('metrics',{}).get(
            'native_lettering_alpha') else 'RGB'))


def _fingerprints(src, ret, registered, data, root, *, allow_donor_only=False):
    aligned=Path(registered['path'])
    export=service.workspace_path(root, Path('01_透明导出')/f'{src.stem}.png')
    manifest=service.workspace_path(root, Path('01_透明导出')/f'{src.stem}.json')
    files={src:data['source_sha256'],ret:registered['return_sha256'],aligned:registered['aligned_sha256']}
    for path,digest in files.items():
        if not path.is_file() or service.sha(path)!=digest:
            raise ValueError('原图或回传已变化，请重新配准与预览。')
    original,donor=read(src),read(aligned)
    if original.shape!=donor.shape:raise ValueError('配准尺寸不符。')
    coverage,export_sha,manifest_sha=verify_export(original,data,export,manifest,allow_donor_only=allow_donor_only)
    files.update({export:export_sha,manifest:manifest_sha})
    return original,donor,coverage,files


def stale_full_sheet(root,output):
    if not output:return False
    try:
        receipt=json.loads(service.workspace_sidecar(root,Path(output)).read_text(encoding='utf-8'))
        return bool(receipt.get('full_sheet_lettering') and (receipt.get('lettering_ownership') in (None,1,2)
                    or (receipt.get('lettering_style_revision') or 0)<LETTERING_STYLE_REVISION))
    except (OSError,ValueError,TypeError):return False


def _stored_direct_placements(src,registered,data,root,*,full_sheet=False):
    dst=service.workspace_path(root,Path('03_回贴成品')/f'{src.stem}.png')
    if not dst.is_file():  # legacy suffixed direct output
        legacy=service.workspace_path(root,Path('03_回贴成品')/f'{src.stem}-直接回贴.png')
        if legacy.is_file():dst=legacy
    receipt=service.workspace_sidecar(root,dst)
    if not (dst.is_file() and receipt.is_file()):
        return {},{},[],[]
    try:
        receipt_snapshot=receipt.read_bytes()
        prior=json.loads(receipt_snapshot)
        if not (prior.get('skipped_region_checks') is True
                and bool(prior.get('full_sheet_lettering')) == full_sheet
                and prior.get('source_sha256')==data['source_sha256']
                and prior.get('return_sha256')==registered['return_sha256']
                and prior.get('aligned_sha256')==registered['aligned_sha256']):
            return {},{},[],[]
        placements={}
        for entry in prior.get('regions',[]):
            if entry.get('mode')!='unchecked_white_layer':
                continue
            offset=validated_paste_offset(entry.get('paste_offset',(0,0)))
            scale=validated_paste_scale(entry.get('paste_scale',100))
            if offset!=(0,0) or scale!=100:
                anchor=entry.get('paste_anchor_xy')
                placements[entry['id']]=(offset,scale,anchor)
        order=prior.get('free_layer_order',[]) if full_sheet else []
        # A disabled frame may be re-enabled later. Keep its placement
        # separately from active receipt entries so it does not silently
        # snap back to the original position on the next repaste.
        for key,pose in prior.get('excluded_placements',{}).items():
            if key in prior.get('excluded_regions',[]) and key not in placements:
                placements[key]=(validated_paste_offset(pose['offset']),
                    validated_paste_scale(pose['scale']),pose.get('anchor'))
        if full_sheet:
            order=list(dict.fromkeys([*order,*prior.get('excluded_layer_order',[])]))
        from .roundtrip_original_restore import _history
        history=_history(prior) if full_sheet else []
        if not (placements or order or history) or service.sha(dst)!=prior.get('output_sha256'):
            return {},{},[],[]
    except (OSError,ValueError,KeyError,TypeError,AttributeError):
        return {},{},[],[]
    return placements,{receipt:hashlib.sha256(receipt_snapshot).hexdigest(),dst:prior['output_sha256']},order,history


def _check(state):
    for path,digest in state['files'].items():
        if not path.is_file() or service.sha(path)!=digest:
            raise ValueError('预览所用文件已变化；请重新生成清底预览。')
    for path,digest in state.get('analysis_layout_files',{}).items():
        if not path.is_file() or service.sha(path)!=digest:
            raise ValueError('旧成品位置记录已变化，请重新预览。')
    if state.get('direct') and 'translation_brush' in state:
        from .roundtrip_translation_brush import read_record
        h,w=state['prepared']['cleaned'].shape[:2]
        if read_record(state['root'],state['source'],state['registered'],w,h)!=state['translation_brush']:
            raise ValueError('译图笔刷已变化，请重新回贴。')
        if read_record(state['root'],state['source'],state['registered'],w,h,field='result_brush')!=state.get('result_brush'):
            raise ValueError('结果图笔刷已变化，请重新回贴。')
    path=state.get('path')
    if path is not None and (not path.is_file() or service.sha(path)!=state['preview_sha256']):
        raise ValueError('清底预览文件已变化；请重新生成清底预览。')


def _write_preview(state, *, stopped=lambda:False, imported_pixels=None):
    if state.get('early'):
        from .roundtrip_detect_clean import save
        return save(state,stopped=stopped)
    path=service.workspace_path(state['root'], Path(SECTION)/f"{state['source'].stem}{'-直接' if state.get('direct') else ''}.png")
    if path in state['files']:raise ValueError('清底预览不能覆盖输入。')
    if stopped():return None
    imported_path=state.get('imported_clean_path')
    if (imported_path is not None
            and np.array_equal(state['prepared']['cleaned'],
                               read(imported_path) if imported_pixels is None else imported_pixels)):
        return dict(state,path=imported_path,preview_sha256=state['imported_clean_sha256'])
    if state['prepared'].get('restored_original_ids'):
        # A previously saved result may still refer to the prior clean plate.
        # Content-address the derived plate so cancellation/failure cannot
        # replace that old result's only verified reconstruction input.
        digest=hashlib.sha256(state['prepared']['cleaned'].tobytes()).hexdigest()
        path=service.workspace_path(state['root'],Path(SECTION)/
              f"{state['source'].stem}-直接-原字-{digest[:24]}.png")
        if path in state['files']:raise ValueError('清底预览不能覆盖输入。')
        # Rechecking a previous selection often produces the same effective
        # plate. Reuse its verified content, including its original encoding
        # and checksum, instead of needlessly invalidating old receipts.
        if path.is_file():
            try:
                if np.array_equal(read(path),state['prepared']['cleaned']):
                    return dict(state,path=path,preview_sha256=service.sha(path))
            except (ValueError,OSError):
                pass
    service.save_png(path,state['prepared']['cleaned'],
                     compress_level=2 if state['prepared'].get('restored_original_ids') else 6)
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
    from .roundtrip_imported_clean import load as load_imported
    imported=load_imported(src,root)
    if any(e.get('ink_palette',{}).get('contrast')=='dark_white' for e in edits) and (not direct or not imported):
        raise ValueError('深底白字强化需要导入清底图并使用整页直接回贴；可先取消该样式。')
    original,donor,coverage,files=_fingerprints(src,returned,registered,data,root,allow_donor_only=bool(direct and imported))
    from . import roundtrip_translation_brush as brush
    brush_record=brush.read_record(root,src,registered,original.shape[1],original.shape[0])
    result_brush=brush.read_record(root,src,registered,original.shape[1],original.shape[0],field='result_brush')
    if ((brush_record and brush_record['actions']) or (result_brush and result_brush['actions'])) and not direct:
        raise ValueError('译图笔刷已启用；请点「应用译图笔刷」或直接回贴。')
    if stopped():return None
    from .roundtrip_detect_clean import load as load_detect_clean
    early=None
    if imported:
        files.update({imported['path']:imported['sha256'],imported['marker']:imported['marker_sha256']})
    else:
        early=load_detect_clean(src,data,root) or load_detect_clean(src,data,root,free_only=True)
    if direct:
        imported_pixels=None
        layout_files={}
        from .roundtrip_direct_white import masks_and_matte
        if imported:
            # A page-wide clean plate already exists. The old detector stencil
            # verifies the input package but must not become a lettering mask.
            from .roundtrip_full_sheet import prepare as prepare_full_sheet
            placements,layout_files,_,_=_stored_direct_placements(src,registered,data,root,full_sheet=True)
            # Existing independent moves are a user intent, even if those
            # placements are archived in the result rather than in reviews.
            analysis_edits=[dict(e,paste_offset=list(placements[e['id']][0]),
                                 paste_scale=placements[e['id']][1])
                            if e['id'] in placements else e for e in edits]
            prior_aliases={}
            if layout_files:
                # The existing result is a version witness, not input
                # artwork. Keep it outside state['files']: finish is
                # permitted to atomically replace that same result.
                for witness in layout_files:
                    if witness.suffix=='.json':
                        prior_aliases=json.loads(witness.read_text()).get('duplicate_caption_layers',{})
            imported_pixels=read(imported['path'])
            prepared=prepare_full_sheet(imported_pixels,_full_sheet_donor(registered),data['regions'],analysis_edits,source=original,prior_aliases=prior_aliases)
            brush.apply(prepared,brush_record)
        else:
            if (brush_record and brush_record['actions']) or (result_brush and result_brush['actions']):raise ValueError('笔刷需要导入清底图。')
            # In the legacy direct path each unchecked region is already
            # protected against removal. With the explicit restoration
            # switch, selecting nothing is also a valid original-only
            # output instead of a missing-ink error.
            by_id={e['id']:e for e in edits}
            requested=[e['id'] for e in edits if e.get('direct_excluded') and e.get('restore_excluded_original')]
            eligible=[r['id'] for r in data['regions'] if not r.get('focus_review') and not by_id.get(r['id'],{}).get('no_paste')]
            if requested and eligible and all(by_id.get(k,{}).get('direct_excluded') for k in eligible):
                zero=np.zeros(original.shape[:2],bool)
                prepared=dict(cleaned=original.copy(),clear=zero.copy(),fix_mask=zero.copy(),fixes=[],
                    plans=[],pending={},guards={},direct=True,direct_alpha=zero.astype(np.float32),
                    direct_rgb=donor.copy(),direct_ids=[],direct_blank=[],direct_no_erase=[],
                    direct_excluded=eligible,direct_protected=zero.copy(),direct_outline_owners=np.zeros(zero.shape,np.int32),
                    direct_outline_allocation={},inference={'backend':'restore-unchecked-original'},
                    detection_reused_pixels=0,detection_fix_actions=[])
            else:
                prepared=masks_and_matte(original,donor,coverage,data['regions'],edits,early=early)
            if requested:
                prepared['restored_original_ids']=requested
                prepared['restored_original_pixels']=0
        # Direct mode used to ship guards={} so every per-region repair
        # tool was blocked.  Authorize repair inside each pasted
        # region's box (expanded a little for residual strokes); the
        # repair writes the derived clean plate under the lettering.
        if not prepared.get('guards'):
            guards={}
            hh,ww=prepared['cleaned'].shape[:2]
            active_ids=set(prepared.get('direct_ids',[]))
            for region in data['regions']:
                if region['id'] not in active_ids:continue
                x,y,u,v=(int(t) for t in region['bbox_xyxy'])
                x,y=max(0,x-16),max(0,y-16); u,v=min(ww,u+16),min(hh,v+16)
                if u>x and v>y:
                    guards[region['id']]=(np.s_[y:v,x:u],np.ones((v-y,u-x),bool))
            for alias,owner in (prepared.get('caption_owners') or {}).items():
                if owner in guards and alias not in guards:
                    guards[alias]=guards[owner]
            prepared['guards']=guards
            prepared['expand_guards']=guards
        state=dict(source=src,return_path=returned,root=root,registered=registered,files=files,
                   reviews=edits,prepared=prepared,selected_only=False,undo=[],direct=True,analysis_layout_files=layout_files,
                   translation_brush=brush_record,result_brush=result_brush,
                   imported_clean_sha256=imported['sha256'] if imported else None,
                   imported_clean_path=imported['path'] if imported else None,
                   direct_layout_replay=(coverage,data['regions'],data['source_sha256']))
        _check(state)
        # This direct state is immutable and its file digests are rechecked
        # at finish. Avoid a second pair of full-canvas image decodes.
        state['verified_render_inputs']=(original,donor)
        return _write_preview(state,stopped=stopped,imported_pixels=imported_pixels)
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
    from .roundtrip_area_budget import budget_error_message, within_roi_budget
    if not within_roi_budget(u-x,v-y):raise ValueError(budget_error_message())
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
        free_brush=(method in {'quick_heal','koharu_native'} or (method in {'lama','lama_ctx'} and state.get('direct')))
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
    brush_info=None
    if method=='backing':
        # SFX silhouette backing by hand: opaque white under the glyph,
        # clearing residual old strokes inside the painted area.
        prepared['cleaned'][window][mask]=255
    elif method=='restore_original':
        # One-click back to the original pixels inside the painted area.
        prepared['cleaned'][window][mask]=read(state['source'])[window][mask]
    elif method=='solid':
        if (not isinstance(color,(list,tuple)) or len(color)!=3
            or any(type(c) is not int or not 0<=c<=255 for c in color)):
            raise ValueError('请选择有效的填充颜色。')
        prepared['cleaned'][window][mask]=color
    elif method=='quick_heal':
        from .roundtrip_quality_brush import quality_heal
        x,y,u,v=box;h,w=previous['clear'].shape
        # Native-scale wide context, as Koharu's Remove window; only the
        # exact user stroke can be written, never the framing rectangle.
        a,b,c,d=max(0,x-256),max(0,y-256),min(w,u+256),min(h,v+256)
        local=np.zeros((d-b,c-a),bool);local[y-b:v-b,x-a:u-a]=mask
        current=previous['cleaned'][b:d,a:c]
        response=quality_heal(current,local,stopped=stopped)
        if response is None or stopped():return None
        result,brush_info=response
        if result.shape!=current.shape or result.dtype!=np.uint8 or np.any(result[~local]!=current[~local]):
            raise RuntimeError('清底笔刷结果超出涂抹范围，未写入。')
        prepared['cleaned'][window][mask]=result[y-b:v-b,x-a:u-a][mask]
    elif method=='koharu_native':
        from .koharu_native_cleanup import brush
        gesture=np.zeros_like(prepared['clear'])
        gesture[window]=mask
        response=brush(previous['cleaned'],gesture,stopped=stopped)
        if response is None or stopped():return None
        result,changed=response
        if (changed.shape!=gesture.shape or result.shape!=previous['cleaned'].shape or
                result.dtype!=np.uint8 or np.any(changed&~gesture) or
                np.any(result[~gesture]!=previous['cleaned'][~gesture])):
            raise RuntimeError('Koharu 原生笔刷超出涂抹范围，未写入。')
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
    if brush_info is not None:action['brush_quality']=brush_info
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
    from .roundtrip_resampling import LETTERING_RESAMPLE_REVISION
    sampling=dict(prepared.get('resampling',{}))
    if scales[key]!=prepared.get('scales',{}).get(key,100):sampling[key]=LETTERING_RESAMPLE_REVISION
    p=dict(prepared,placements=positions,scales=scales,resampling=sampling)
    reviews=[dict(row,paste_offset=list(offset),paste_scale=scales[key],**({'resample_revision':sampling[key]} if sampling.get(key) else {})) if row['id']==key else row for row in state['reviews']]
    original=read(state['source'])
    donor=read(Path(state['registered']['path']))
    layout_files={}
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
    verified=state.get('verified_render_inputs')
    if verified is None:
        original=read(state['source'])
        donor=read(Path(state['registered']['path']))
    else:
        original,donor=verified
    layout_files={}
    archive=None
    free_order=[]
    excluded_placements={}
    excluded_layer_order=[]
    restore_history=[]
    if state.get('direct'):
        from .roundtrip_direct_white import render
        final,mask,entries,pending=render(original,prepared)
        replay=state.get('direct_layout_replay')
        if replay:
            from .roundtrip_live_layout import replay_direct_layout
            coverage,regions,source_sha=replay
            placements,layout_files,free_order,old_restores=_stored_direct_placements(state['source'],state['registered'],
                                                               {'source_sha256':source_sha},state['root'],
                                                               full_sheet=bool(prepared.get('full_sheet')))
            absent=set(placements)-{entry['id'] for entry in entries}-set(prepared.get('direct_excluded',[]))
            if absent:
                raise ValueError('原有移动图层未能提取，本次未覆盖旧成品：'+', '.join(sorted(absent)))
            inactive=set(prepared.get('direct_excluded',[]))
            # Preserve the per-layer sampler across ordinary repaste,
            # including temporarily unchecked/moved layers.
            from .roundtrip_resampling import entry_revision
            resampling={}
            if layout_files:
                for witness in layout_files:
                    if witness.suffix=='.json':
                        old=json.loads(witness.read_text())
                        resampling.update({e['id']:entry_revision(e) for e in old.get('regions',[])})
                        resampling.update({k:entry_revision(e) for k,e in old.get('excluded_placements',{}).items()})
            excluded_placements={k:dict(offset=list(o),scale=sc,anchor=an,
                    **({'resample_revision':resampling[k]} if resampling.get(k) else {}))
                for k,(o,sc,an) in placements.items() if k in inactive}
            excluded_layer_order=[k for k in free_order if k in inactive]
            if placements and not prepared.get('full_sheet'):
                final,ink=replay_direct_layout(final,prepared['cleaned'],prepared,coverage,regions,entries,placements,resampling)
                mask=(ink|prepared['clear']|prepared['fix_mask'])&~prepared['direct_protected']
            from .roundtrip_live_layout import _allocate_direct_locks
            from .roundtrip_layer_archive import from_page
            _,owners,allocation=_allocate_direct_locks(prepared,coverage,regions)
            archive=from_page(prepared,owners,allocation,donor,regions,{r['id']:r for r in state['reviews']},entries)
            if prepared.get('full_sheet'):
                from .roundtrip_free_layers import compose,valid_order
                free_order=valid_order(free_order,archive['layers'])
                split_poses={r['id']:r for r in state['reviews'] if r.get('split_anchor_xy')}
                for entry in entries:
                    key=entry['id']
                    if key in placements:
                        offset,scale,anchor=placements[key]
                    elif key in split_poses:
                        pose=split_poses[key]
                        offset=validated_paste_offset(pose.get('paste_offset',(0,0)))
                        scale=validated_paste_scale(pose.get('paste_scale',100))
                        anchor=pose['split_anchor_xy']
                    else:continue
                    entry.update(paste_offset=list(offset),paste_scale=scale)
                    if resampling.get(key):entry['resample_revision']=resampling[key]
                    if anchor is not None:entry['paste_anchor_xy']=anchor
                compose_base=(prepared['cleaned'],archive['layers'],entries,free_order)
                if old_restores:
                    from .roundtrip_original_restore import _selection,_snapshot,_digest_pixels
                    for action in old_restores:
                        current,_=compose(*compose_base,restore_history,original,result_brush=state.get('result_brush'))
                        shape,box,sl,target=_selection(original,action['shape'])
                        updated=dict(action,shape=shape,box=box,before_png=_snapshot(current[sl]),
                                     pixels=int(np.count_nonzero(target & np.any(current[sl]!=original[sl],axis=2))))
                        following,_=compose(*compose_base,[*restore_history,updated],original,result_brush=state.get('result_brush'))
                        updated['after_pixel_sha256']=_digest_pixels(following[sl][target])
                        restore_history.append(updated)
                final,placed=compose(*compose_base,restore_history,original,result_brush=state.get('result_brush'))
                mask=np.any(final!=original,axis=2)
                for entry in entries:
                    if entry['id'] in placed:
                        entry['layout_xyxy'],entry['donor_ink_pixels']=placed[entry['id']]
    else:
        final,mask,entries,pending=render_white_layer(original,donor,prepared)
        for entry in entries:
            entry['layout_xyxy']=position_box(state,entry['id'],entry['paste_offset'],entry['paste_scale'])
    if np.any(final[~mask]!=original[~mask]):
        raise RuntimeError('发现清底范围外修改，已拒绝写入。')
    if not entries and not (state.get('direct') and prepared.get('restored_original_ids')):
        raise ValueError('没有提取到可实际贴入的译字，未写成品；请核对回传与勾选框。')
    def check_revision():
        _check(state)
        if any(not path.is_file() or service.sha(path)!=digest for path,digest in layout_files.items()):
            raise ValueError('直接回贴成品的已保存位置已变化，请重试；旧成品未覆盖。')
    stem=state['source'].stem
    dst=service.workspace_path(state['root'],Path('03_回贴成品')/f'{stem}.png')
    if dst in state['files']:raise ValueError('成品不能覆盖输入。')
    reg=state['registered']
    receipt=dict(
        regions=entries,pending=pending,outside_changed=0,registration=reg['metrics'],
        skipped_region_checks=bool(state.get('direct')),
        lettering_ownership=prepared.get("inference",{}).get("ownership"),
        lettering_style_revision=LETTERING_STYLE_REVISION if prepared.get("full_sheet") else 0,
        full_sheet_lettering=bool(prepared.get('full_sheet')),
        translation_brush_pixels=prepared.get('translation_brush_pixels',0),
        translation_brush_paint_pixels=prepared.get('translation_brush_paint_pixels',0),
        free_layer_order=free_order,
        complete_color_lettering=prepared.get('direct_color_ids',[]),
        positive_ink_regions=prepared.get('direct_bright_bubble_ids',[]),
        bubble_text_fit=prepared.get('direct_bubble_layout',{}),
        duplicate_caption_layers=prepared.get('caption_owners',{}),
        whole_open_text_layers=prepared.get('whole_open_text_layers',{}),
        excluded_regions=prepared.get('direct_excluded',[]),
        excluded_placements=excluded_placements,
        excluded_layer_order=excluded_layer_order,
        restored_original_ids=prepared.get('restored_original_ids',[]),
        restored_original_pixels=prepared.get('restored_original_pixels',0),
        white_fill_unavailable=[entry['id'] for entry in entries
            if entry.get('white_fill_pixels',0)==0 and entry['id'] not in prepared.get('direct_bright_bubble_ids',[]) and any(
                row['id']==entry['id'] and row.get('ink_fill') in ('white','solid_white') for row in state['reviews'])],
        no_visible_return=prepared.get('direct_blank',[]),no_erase_mask=prepared.get('direct_no_erase',[]),
        source_sha256=state['files'][state['source']],return_sha256=reg['return_sha256'],
        aligned_sha256=reg['aligned_sha256'],
        clean_preview_sha256=state['preview_sha256'],
        clean_preview_rel=state['path'].relative_to(Path(state['root']).resolve()).as_posix(),
        clean_fix_actions=prepared['fixes'],
        imported_clean_sha256=state.get('imported_clean_sha256'),
        detection_reused_pixels=prepared['detection_reused_pixels'],
        detection_fix_actions=prepared['detection_fix_actions'],
        review_scopes=[{k:r[k] for k in ('id','clear','donor','paste_offset','paste_scale','resample_revision','ink_fill','white_outline_px','allow_donor_extension','ink_face','ink_palette','ink_hollow_lock','connected_backing','connected_backing_px','split_ink_mask') if k in r} for r in state['reviews']])
    if state.get('direct'):
        # Bind first-paste checkpoints to both the registered input and the
        # original detector/transparent export revision.
        receipt['export_sha256']=state['files'].get(
            service.workspace_path(state['root'],Path('01_透明导出')/f'{stem}.png'))
        receipt['export_manifest_sha256']=state['files'].get(
            service.workspace_path(state['root'],Path('01_透明导出')/f'{stem}.json'))
    if restore_history:receipt['original_restore_history']=restore_history
    if state.get('result_brush'):receipt['result_brush']=state['result_brush']
    from .roundtrip_layer_archive import commit
    result=commit(state['root'],final,dst,service.workspace_sidecar(state['root'],dst),receipt,
                  archive=archive,stopped=stopped,check=check_revision,
                  png_compression=2 if prepared.get('restored_original_ids') else 6)
    return dst if result is not None else None
