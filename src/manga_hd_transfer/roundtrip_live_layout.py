"""Non-destructive, single-layer layout edits against an already rendered result."""
from __future__ import annotations

import copy
import json
import os
from pathlib import Path
from shutil import copyfile
import tempfile

import cv2 as cv
import numpy as np

from . import roundtrip_clean_preview as clean, roundtrip_service as service
from .roundtrip_composite import read
from .roundtrip_imported_clean import load as load_imported
from .roundtrip_registration import LAYERED_RETURN
from .roundtrip_white_layer import prepare_white_layer, render_white_layer


def _document(path):
    if not path.is_file() or path.is_symlink() or path.stat().st_size > 8_000_000:
        raise ValueError('成品记录缺失或不可安全读取。')
    result=json.loads(path.read_text(encoding='utf-8'))
    if not isinstance(result,dict):
        raise ValueError('成品记录格式不符。')
    return result


def _check(paths):
    if any(not p.is_file() or service.sha(p)!=digest for p,digest in paths.items()):
        raise ValueError('原图、回传、清底或成品已有变化。请退出调整后重新载入。')


def open_edit(src,ret,registered,meta,root,output,key,*,stopped=lambda:False):
    """Reopen a verified saved result without detector or inpainting calls."""
    src,ret,root,output=map(Path,(src,ret,root,output))
    if registered.get('metrics',{}).get('origin')!=LAYERED_RETURN:
        raise ValueError('只有白底译图的复核成品支持逐框调整。')
    dst=service.workspace_path(root,Path('03_回贴成品')/f'{src.stem}.png')
    direct=service.workspace_path(root,Path('03_回贴成品')/f'{src.stem}-直接回贴.png')
    if output.resolve()==direct and not output.is_symlink():
        return _open_direct(src,ret,registered,meta,root,direct,key,stopped)
    if dst!=output.resolve() or output.is_symlink():
        raise ValueError('此路径不是当前页的回贴成品。')
    receipt_path=dst.with_suffix('.json')
    record_path=service.workspace_path(root,Path('复核记录')/f'{src.stem}.json')
    clean_path=service.workspace_path(root,Path(clean.SECTION)/f'{src.stem}.png')
    receipt,record=_document(receipt_path),_document(record_path)
    if (receipt.get('skipped_region_checks') or record.get('output_rel')!=dst.relative_to(root.resolve()).as_posix()
            or record.get('export_revision')!=meta.get('export_revision')):
        raise ValueError('成品与当前复核不匹配，请先生成复核成品。')
    original,donor,coverage,signatures=clean._fingerprints(src,ret,registered,meta,root)
    if stopped():return None
    for field,expected in [('source_sha256',meta['source_sha256']),('return_sha256',registered['return_sha256']),
                           ('aligned_sha256',registered['aligned_sha256'])]:
        if receipt.get(field)!=expected or record.get(field)!=expected:
            raise ValueError('成品签名与原图或回传不符。')
    if not receipt.get('output_sha256') or receipt['output_sha256']!=record.get('output_sha256'):
        raise ValueError('成品与复核记录版本不一致。')
    paths={**signatures,clean_path:receipt.get('clean_preview_sha256'),dst:receipt['output_sha256'],
           receipt_path:service.sha(receipt_path),record_path:service.sha(record_path)}
    imported=load_imported(src,root)
    if bool(imported)!=bool(receipt.get('imported_clean_sha256')) or (imported and imported['sha256']!=receipt['imported_clean_sha256']):
        raise ValueError('清底图选择已改变，请先生成对应的复核成品。')
    if imported:
        paths.update({imported['path']:imported['sha256'],imported['marker']:imported['marker_sha256']})
    _check(paths)
    baseline,plate=read(dst),read(clean_path)
    if baseline.shape!=original.shape or plate.shape!=original.shape:
        raise ValueError('成品或清底图尺寸不匹配。')
    entry=next((e for e in receipt['regions'] if e.get('id')==key),None)
    edit=next((e for e in record['edits'] if e.get('id')==key),None)
    scope=next((e for e in receipt.get('review_scopes',[]) if e.get('id')==key),None)
    if not entry or entry.get('mode')!='layered_ink' or not edit or not edit.get('approved') or not scope:
        raise ValueError('当前框还没有贴入成品。')
    if any(scope.get(f)!=edit.get(f) for f in ('clear','donor')):
        raise ValueError('取字框已改变，不可直接修改旧成品。')
    offset=clean.validated_paste_offset(edit.get('paste_offset',(0,0)))
    scale=clean.validated_paste_scale(edit.get('paste_scale',100))
    if (tuple(entry.get('paste_offset',(0,0)))!=offset or entry.get('paste_scale',100)!=scale or
            tuple(scope.get('paste_offset',(0,0)))!=offset or scope.get('paste_scale',100)!=scale):
        raise ValueError('译字几何与成品不匹配。')
    metrics=registered['metrics']
    prepared=prepare_white_layer(original,donor,coverage,meta['regions'],[edit],
                  metrics['bubble_matches'],automatic=True,imported=plate,
                  sparse_proof=metrics.get('proof')=='sparse_balloon_lines')
    if len(prepared['plans'])!=1 or prepared['plans'][0][0]!=key:
        raise ValueError('找不到已确认的独立译字层。')
    plan=prepared['plans'][0]; crop=plan[1]
    local_plate=plate[crop].copy()
    empty=np.zeros(local_plate.shape[:2],dtype=bool)
    local=dict(prepared,cleaned=local_plate,clear=empty,fix_mask=empty,
               plans=[(key,np.s_[:,:],empty,*plan[3:])])
    if imported:local['proof_coverage']=coverage[crop]
    else:local.pop('proof_coverage',None)
    ui_state={'prepared':prepared}
    box=clean.position_box(ui_state,key)
    # Keep only the selected tensors in the editing session, plus the existing
    # result pixels. The caller does not reconstruct or clear other regions.
    state=dict(root=root,key=key,paths=paths,dst=dst,record_path=record_path,receipt_path=receipt_path,
               receipt=receipt,record=record,local=local,crop=crop,box=box,offset=list(offset),scale=scale,
               donor=donor[crop].copy(),frame=baseline)
    previous,old_ink=_render(state,offset,scale)
    if np.any(baseline[crop][old_ink]!=previous[old_ink]):
        raise ValueError('此成品的译字与已保存图层不一致；为免误擦图，请先生成一份新的复核成品。')
    return state


def _direct_locks(original, donor, coverage, regions, edits):
    """Allocate whole connected strokes to the smallest scope containing them.
    A component straddling all eligible scopes is not independently movable.
    """
    from .roundtrip_direct_white import masks_and_matte
    from .roundtrip_focus import focus_alpha
    prep=masks_and_matte(original,donor,coverage,regions,edits,imported=original)
    count,labels,stats,_=cv.connectedComponentsWithStats((prep['direct_alpha']>0).astype('uint8'),8)
    owners=np.zeros(count,dtype=np.int32)
    active=set(prep['direct_ids'])
    ordered=sorted((r for r in regions if r['id'] in active),
        key=lambda r: ((r['gemini_context_bbox_xyxy'][2]-r['gemini_context_bbox_xyxy'][0])*
                       (r['gemini_context_bbox_xyxy'][3]-r['gemini_context_bbox_xyxy'][1]),r['id']))
    allocation={}
    for i,r in enumerate(ordered,1):
        allocation[r['id']]=i
        box=r['gemini_context_bbox_xyxy'];x,y,u,v=box
        shape=r.get('shape') or r['bbox_xyxy']
        scope=focus_alpha(r,shape,box,coverage.shape[1],coverage.shape[0])>0
        samples=labels[y:v,x:u][scope]
        hits=np.bincount(samples,minlength=count)
        free=(owners==0)&(hits==stats[:,cv.CC_STAT_AREA])
        free[0]=False
        owners[free]=i
    return prep,owners[labels],allocation


def _open_direct(src,ret,registered,meta,root,dst,key,stopped):
    receipt_path=dst.with_suffix('.json')
    record_path=service.workspace_path(root,Path('复核记录')/f'{src.stem}.json')
    clean_path=service.workspace_path(root,Path(clean.SECTION)/f'{src.stem}-直接.png')
    receipt,record=_document(receipt_path),_document(record_path)
    if (not receipt.get('skipped_region_checks') or record.get('direct_output_rel')!=dst.relative_to(root.resolve()).as_posix()
            or record.get('export_revision')!=meta.get('export_revision')):
        raise ValueError('找不到当前页的可编辑直接成品；请用本版直接回贴一次。')
    original,donor,coverage,signatures=clean._fingerprints(src,ret,registered,meta,root)
    for field,value in [('source_sha256',meta['source_sha256']),('return_sha256',registered['return_sha256']),
                        ('aligned_sha256',registered['aligned_sha256'])]:
        if receipt.get(field)!=value or record.get(field)!=value:
            raise ValueError('成品签名与原图或回传不符。')
    if not receipt.get('output_sha256') or receipt['output_sha256']!=record.get('direct_output_sha256'):
        raise ValueError('直接成品与复核记录不一致。')
    paths={**signatures,clean_path:receipt.get('clean_preview_sha256'),dst:receipt['output_sha256'],
           receipt_path:service.sha(receipt_path),record_path:service.sha(record_path)}
    imported=load_imported(src,root)
    if bool(imported)!=bool(receipt.get('imported_clean_sha256')) or (imported and imported['sha256']!=receipt['imported_clean_sha256']):
        raise ValueError('清底图已改变，暂不能编辑旧成品。')
    if imported:paths.update({imported['path']:imported['sha256'],imported['marker']:imported['marker_sha256']})
    _check(paths)
    if stopped():return None
    frame,plate=read(dst),read(clean_path)
    if frame.shape!=original.shape or plate.shape!=original.shape:raise ValueError('成品或清底图尺寸不匹配。')
    entry=next((e for e in receipt['regions'] if e.get('id')==key and e.get('mode')=='unchecked_white_layer'),None)
    if entry is None:raise ValueError('当前框未贴入成品。')
    excluded=set(receipt.get('excluded_regions',[]))
    edits=copy.deepcopy(record['edits'])
    by_id={e['id']:e for e in edits}
    for ident in excluded:
        by_id.setdefault(ident,{'id':ident})['direct_excluded']=True
    prepared,owners,allocation=_direct_locks(original,donor,coverage,meta['regions'],list(by_id.values()))
    owner=allocation.get(key,-1)
    selected=owners==owner
    if not selected.any():raise ValueError('该框没有独立译字，或与相邻框共用笔画，不能安全单独移动。')
    yy,xx=np.nonzero(selected)
    x,y,u,v=int(xx.min()),int(yy.min()),int(xx.max()+1),int(yy.max()+1)
    box=[x,y,u,v]; crop=np.s_[y:v,x:u]
    alpha=prepared['direct_alpha'][crop]*selected[crop]
    rgb=prepared['direct_rgb'][crop]
    offset=list(clean.validated_paste_offset(entry.get('paste_offset',[0,0])))
    scale=clean.validated_paste_scale(entry.get('paste_scale',100))
    state=dict(root=root,key=key,paths=paths,dst=dst,record_path=record_path,receipt_path=receipt_path,
               receipt=receipt,record=record,local={'cleaned':plate},crop=np.s_[:,:],box=box,
               offset=offset,scale=scale,frame=frame,direct=True,
               alpha=alpha,rgb=rgb,protected=prepared['direct_protected'])
    old,mask=_render(state,offset,scale)
    if np.any(frame[mask]!=old[mask]):
        raise ValueError('无法从旧成品可靠分离该译字。请用本版直接回贴一次。')
    return state


def box_at(state, offset=None, scale=None):
    a,b,c,d=state['box']
    return list(clean.scaled_box((a,b,c,d),((a+c)/2,(b+d)/2),
                   state['offset'] if offset is None else offset,state['scale'] if scale is None else scale))


def _render(state,offset,scale):
    if state.get('direct'):
        plate=state['local']['cleaned']
        h,w=plate.shape[:2]
        x,y,u,v=box_at(state,offset,scale)
        if not (0<=x<u<=w and 0<=y<v<=h):
            raise ValueError('译字超出了页面，请移回或缩小。')
        window=np.s_[y:v,x:u]
        alpha=state['alpha']; rgb=state['rgb']
        if (v-y,u-x)!=alpha.shape:
            method=cv.INTER_AREA if scale<100 else cv.INTER_LINEAR
            premul=cv.resize(rgb*alpha[...,None],(u-x,v-y),interpolation=method)
            alpha=cv.resize(alpha,(u-x,v-y),interpolation=method)
        else:
            premul=rgb*alpha[...,None]
        ink=alpha>0
        mask=np.zeros((h,w),dtype=bool);mask[window]=ink
        if np.any(mask & state['protected']):
            raise ValueError('译字碰到了明确排除的框，请移回或缩小。')
        layer=plate.copy()
        # Keep the exact original arithmetic at 100%, including when undoing.
        layer[window][ink]=np.rint(plate[window][ink]*(1-alpha[ink,None])+premul[ink]).astype(np.uint8)
        return layer,mask
    key=state['key']; local=state['local']
    grant,_=local['placements'][key]
    variant=dict(local,placements={key:(grant,tuple(offset))},scales={key:scale})
    layer,mask,_,_=render_white_layer(local['cleaned'],state['donor'],variant)
    return layer,mask


def _commit(state,frame,receipt,record,stopped):
    """Stage all files before refreshing the result and roll back on write failure."""
    dst,receipt_path,record_path=(state[k] for k in ('dst','receipt_path','record_path'))
    _check(state['paths'])
    with tempfile.TemporaryDirectory(prefix='.译字更新-',dir=state['root']) as tmp:
        staged=Path(tmp); png=staged/'result.png'
        service.save_png(png,frame)
        digest=service.sha(png);receipt['output_sha256']=digest
        record['direct_output_sha256' if state.get('direct') else 'output_sha256']=digest
        r=staged/'receipt.json';v=staged/'review.json'
        service.save_document(r,receipt);service.save_document(v,record)
        changes=list(zip((png,r,v),(dst,receipt_path,record_path)))
        archives=[]
        for i,(_,target) in enumerate(changes):
            backup=staged/f'backup-{i}';copyfile(target,backup);archives.append(backup)
        _check(state['paths'])
        if stopped():return None
        moved=0
        try:
            for fresh,target in changes:
                os.replace(fresh,target);moved+=1
        except OSError:
            for i in reversed(range(moved)):
                os.replace(archives[i],changes[i][1])
            raise
        return {**state['paths'],dst:digest,receipt_path:service.sha(receipt_path),record_path:service.sha(record_path)}


def apply_edit(state,offset,scale,*,stopped=lambda:False):
    offset=list(clean.validated_paste_offset(offset));scale=clean.validated_paste_scale(scale)
    if offset==state['offset'] and scale==state['scale']:return state
    old_pixels,old_ink=_render(state,state['offset'],state['scale'])
    new_pixels,new_ink=_render(state,offset,scale)
    prior=state['frame'][state['crop']]
    plate=state['local']['cleaned']
    entering=new_ink & ~old_ink
    if np.any(prior[old_ink]!=old_pixels[old_ink]) or np.any(prior[entering]!=plate[entering]):
        raise ValueError('译字会压到另一组译字或已有内容，请移回或缩小。')
    if stopped():return None
    frame=state['frame'].copy()
    target=frame[state['crop']]
    target[old_ink]=plate[old_ink]
    target[new_ink]=new_pixels[new_ink]
    receipt=copy.deepcopy(state['receipt']);record=copy.deepcopy(state['record'])
    key=state['key']
    groups=(receipt['regions'],) if state.get('direct') else (receipt['regions'],receipt['review_scopes'],record['edits'])
    for group in groups:
        for entry in group:
            if entry['id']==key:
                entry.update(paste_offset=offset,paste_scale=scale)
    entry=next(e for e in receipt['regions'] if e['id']==key)
    entry.update(layout_xyxy=box_at(state,offset,scale),donor_ink_pixels=int(new_ink.sum()))
    paths=_commit(state,frame,receipt,record,stopped)
    if paths is None:return None
    return dict(state,offset=offset,scale=scale,frame=frame,paths=paths,receipt=receipt,record=record)
