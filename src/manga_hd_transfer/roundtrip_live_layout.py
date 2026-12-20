"""Non-destructive layout edits against an already rendered result."""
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
from .roundtrip_registration import white_return_for_paste
from .roundtrip_white_layer import prepare_white_layer, render_white_layer



class UnplacedInk(ValueError):
    """No previously pasted layer exists for this verified current frame."""

class _StoredInkMismatch(ValueError):
    """An extracted layer failed exact comparison with the existing result."""

def _legacy_versions(edit):
    old_outline=edit.get('white_outline_px') != 0  # includes old unset width, before automatic inheritance
    old_fill=edit.get('ink_fill')=='white'
    if old_outline:yield False,"exterior"
    if old_outline:yield False,True
    if old_fill:yield True,False
    if old_outline and old_fill:
        yield True,"exterior"
        yield True,True

def _document(path):
    if not path.is_file() or path.is_symlink() or path.stat().st_size > 8_000_000:
        raise ValueError('成品记录缺失或不可安全读取。')
    result=json.loads(path.read_text(encoding='utf-8'))
    if not isinstance(result,dict):
        raise ValueError('成品记录格式不符。')
    return result


def _matches_result_path(root, recorded, output):
    if not isinstance(recorded,str):
        return False
    return service.workspace_path(root,recorded)==output


def _check(paths):
    if any(not p.is_file() or service.sha(p)!=digest for p,digest in paths.items()):
        raise ValueError('原图、回传、清底或成品已有变化。请退出调整后重新载入。')


def open_edit(src,ret,registered,meta,root,output,key,*,stopped=lambda:False, _changes=None, _legacy_white_fill=False, _legacy_white_outline=False):
    """Reopen a verified saved result without detector or inpainting calls."""
    src,ret,root,output=map(Path,(src,ret,root,output))
    if isinstance(key,(tuple,list)):
        keys=tuple(dict.fromkeys(key))
        if not 2<=len(keys)<=16:raise ValueError('请选择 2–16 个成品框进行组合移动。')
        members={}
        leader=None
        for ident in keys:
            state=open_edit(src,ret,registered,meta,root,output,ident,stopped=stopped)
            if state is None:return None
            if leader is None:leader=state
            elif state['paths']!=leader['paths']:
                raise ValueError('打开组合时成品已变化，请重新选择。')
            else:
                state['frame']=leader['frame']
                if state.get('direct'):
                    # All direct members share the same immutable full-page plate.
                    state['local']=leader['local']
                    state['protected']=leader['protected']
            if state['key'] in members:
                continue
            members[state['key']]=state
        if len(members)==1:
            return leader
        keys=tuple(members)
        boxes=[box_at(state) for state in members.values()]
        box=[min(b[0] for b in boxes),min(b[1] for b in boxes),max(b[2] for b in boxes),max(b[3] for b in boxes)]
        return dict(leader,key=keys[0],members=members,member_keys=keys,member_offsets={},
                    box=box,offset=[0,0],scale=100)
    if not white_return_for_paste(registered.get('metrics')):
        raise ValueError('只有白底译图的复核成品支持逐框调整。')
    dst=service.workspace_path(root,Path('03_回贴成品')/f'{src.stem}.png')
    direct=service.workspace_path(root,Path('03_回贴成品')/f'{src.stem}-直接回贴.png')
    if output.resolve()==direct and not output.is_symlink():
        return _open_direct(src,ret,registered,meta,root,direct,key,stopped,_changes,_legacy_white_fill,_legacy_white_outline)
    if dst!=output.resolve() or output.is_symlink():
        raise ValueError('此路径不是当前页的回贴成品。')
    receipt_path=service.workspace_sidecar(root,dst)
    record_path=service.workspace_path(root,Path('复核记录')/f'{src.stem}.json')
    clean_path=service.workspace_path(root,Path(clean.SECTION)/f'{src.stem}.png')
    receipt,record=_document(receipt_path),_document(record_path)
    clean_ref=receipt.get('clean_preview_rel')
    if clean_ref is not None:
        clean_path=service.workspace_path(root,clean_ref)
    if (receipt.get('skipped_region_checks') or not _matches_result_path(root,record.get('output_rel'),dst)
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
    if any(scope.get(f)!=edit.get(f) for f in ('clear','donor','ink_fill','white_outline_px','allow_donor_extension','ink_face')):
        raise ValueError('取字框已改变，不可直接修改旧成品。')
    offset=clean.validated_paste_offset(edit.get('paste_offset',(0,0)))
    scale=clean.validated_paste_scale(edit.get('paste_scale',100))
    if (tuple(entry.get('paste_offset',(0,0)))!=offset or entry.get('paste_scale',100)!=scale or
            tuple(scope.get('paste_offset',(0,0)))!=offset or scope.get('paste_scale',100)!=scale):
        raise ValueError('译字几何与成品不匹配。')
    geometry=dict(edit,**(_changes or {}))
    # Older results recorded a requested white fill even when it produced zero
    # pixels. Rebuild their actual empty interior before applying the new fill.
    if (_changes is None and edit.get('ink_fill')=='white'
            and entry.get('white_fill_pixels')==0 and not edit.get('white_outline_px')):
        geometry['ink_fill']='hollow'
    if _changes and 'donor' in _changes and not imported and not geometry.get('allow_donor_extension'):
        from .roundtrip_composite import mask_for
        if np.any((mask_for(original.shape,geometry['donor'])>0)&~coverage):
            raise ValueError('超出原导出范围；如需扩展开放文字，请先导入外部清底图。')
    metrics=registered['metrics']
    prepared=prepare_white_layer(original,donor,coverage,meta['regions'],[geometry],
                  metrics.get('bubble_matches',{}),automatic=True,imported=plate,
                  sparse_proof=metrics.get('proof')=='sparse_balloon_lines',legacy_white_fill=_legacy_white_fill,legacy_white_outline=_legacy_white_outline)
    if len(prepared['plans'])!=1 or prepared['plans'][0][0]!=key:
        raise ValueError('找不到已确认的独立译字层。')
    plan=prepared['plans'][0]; crop=plan[1]
    local_plate=plate[crop].copy()
    empty=np.zeros(local_plate.shape[:2],dtype=bool)
    local=dict(prepared,cleaned=local_plate,clear=empty,fix_mask=empty,
               plans=[(key,np.s_[:,:],empty,*plan[3:])])
    if imported:
        empty=np.zeros(plate.shape[:2],dtype=bool)
        local=dict(prepared,cleaned=plate,clear=empty,fix_mask=empty)
        crop=np.s_[:,:]
    else:
        local.pop('proof_coverage',None)
        local.pop('free_placement',None)
    ui_state={'prepared':prepared}
    box=clean.position_box(ui_state,key)
    # Keep only the selected tensors in the editing session, plus the existing
    # result pixels. The caller does not reconstruct or clear other regions.
    state=dict(root=root,key=key,paths=paths,dst=dst,record_path=record_path,receipt_path=receipt_path,
               receipt=receipt,record=record,local=local,crop=crop,box=box,offset=list(offset),scale=scale,
               donor=donor[crop].copy(),frame=baseline,free_placement=bool(imported))
    if _changes:return state
    previous,old_ink=_render(state,offset,scale)
    if np.any(baseline[crop][old_ink]!=previous[old_ink]):
        if not (_legacy_white_fill or _legacy_white_outline):
            for fill,outline in _legacy_versions(edit):
                try:
                    return open_edit(src,ret,registered,meta,root,output,key,stopped=stopped,
                                     _legacy_white_fill=fill,_legacy_white_outline=outline)
                except _StoredInkMismatch:continue
        raise _StoredInkMismatch('此成品的译字与已保存图层不一致；为免误擦图，请先生成一份新的复核成品。')
    return state


def _direct_locks(original, donor, coverage, regions, edits, *, plate=None, imported=None, legacy_white_fill=False, legacy_white_outline=False, legacy_peer_rects=False):
    """Allocate whole connected strokes to the smallest scope containing them.
    A component straddling all eligible scopes is not independently movable.
    """
    from .roundtrip_direct_white import masks_and_matte
    from .roundtrip_focus import focus_alpha
    prep=masks_and_matte(original,donor,coverage,regions,edits,imported=imported,existing_plate=original if plate is None else plate,legacy_white_fill=legacy_white_fill,legacy_white_outline=legacy_white_outline,legacy_peer_rects=legacy_peer_rects)
    count,labels,stats,_=cv.connectedComponentsWithStats((prep['direct_alpha']>0).astype('uint8'),8)
    owners=np.zeros(count,dtype=np.int32)
    active=set(prep['direct_ids'])
    ordered=sorted((r for r in regions if r['id'] in active),
        key=lambda r: ((r['gemini_context_bbox_xyxy'][2]-r['gemini_context_bbox_xyxy'][0])*
                       (r['gemini_context_bbox_xyxy'][3]-r['gemini_context_bbox_xyxy'][1]),r['id']))
    allocation={}
    independent=prep.get('direct_independent_keys',set())
    ordered.sort(key=lambda r:r['id'] not in independent)
    explicit_pixels=np.zeros_like(labels)
    for i,r in enumerate(ordered,1):
        allocation[r['id']]=i
        scoped=prep.get('direct_ink_scopes',{}).get(r['id'])
        if scoped is None:
            box=r['gemini_context_bbox_xyxy'];x,y,u,v=box
            shape=r.get('shape') or r['bbox_xyxy']
            window=np.s_[y:v,x:u]
            scope=focus_alpha(r,shape,box,coverage.shape[1],coverage.shape[0])>0
        else:
            window,scope=scoped
        if r['id'] in independent:
            local=explicit_pixels[window]
            local[scope & (labels[window]>0) & (local==0)]=i
            continue
        samples=labels[window][scope]
        hits=np.bincount(samples,minlength=count)
        free=(owners==0)&(hits==stats[:,cv.CC_STAT_AREA])
        free[0]=False
        owners[free]=i
    return prep,np.where(explicit_pixels!=0,explicit_pixels,owners[labels]),allocation


def _covered_sfx_owner(donor, prepared, owners, allocation, regions, edits, key):
    """A fragment box with no independent donor core may select a whole glyph."""
    region=next((r for r in regions if r['id']==key),None)
    scope=prepared['direct_ink_scopes'].get(key)
    if not region or region.get('export_kind')!='tight_sfx' or scope is None:
        return None
    win,permit=scope
    local=donor[win]
    core=permit & (local.min(2)<175)
    total=int(core.sum())
    if total<24:return None
    samples=owners[win][core]
    if np.any(samples==allocation.get(key,-1)):return None
    hits=np.bincount(samples)
    if len(hits)<=1:return None
    best=int(np.argmax(hits[1:])+1)
    if hits[best]<.98*total:return None
    alias=next((r for r in regions if allocation.get(r['id'])==best),None)
    if not alias or alias.get('export_kind')!='tight_sfx':return None
    # A deliberately redrawn scope is an independent editing instruction.
    if edits[key].get('allow_donor_extension') or edits[alias['id']].get('allow_donor_extension'):
        return None
    return alias['id']


def _verified_glyph_preimage(state, donor, original):
    """Native donor-ink witness for a legacy flattened contour.
    
    This is only an authorization to replace matching, already-present ink
    in the selected whole component. It is not a write mask by itself.
    """
    if state['offset']!=[0,0] or state['scale']!=100:return None
    x,y,u,v=state['box']
    crop=np.s_[y:v,x:u]
    local=donor[crop]
    ink=255-local.min(2).astype(np.float32)
    alpha=ink/255.
    rgb=np.clip((local.astype(np.float32)-255*(1-alpha[...,None]))/
                np.maximum(.001,alpha[...,None]),0,255).astype(np.uint8)
    plate=state['local']['cleaned'][crop]
    expected=np.rint(plate*(1-alpha[...,None])+rgb*alpha[...,None]).astype(np.uint8)
    match=(state['alpha']>0)&(ink>17)&(np.ptp(local,axis=2)<45)&np.all(original[crop]==expected,axis=2)
    result=np.zeros(original.shape[:2],bool)
    result[crop]=match
    return result


def _open_direct(src,ret,registered,meta,root,dst,key,stopped,changes=None,legacy_white_fill=False,legacy_white_outline=False,legacy_hollow=False,legacy_peer_rects=False,style_followers=()):
    receipt_path=service.workspace_sidecar(root,dst)
    record_path=service.workspace_path(root,Path('复核记录')/f'{src.stem}.json')
    clean_path=service.workspace_path(root,Path(clean.SECTION)/f'{src.stem}-直接.png')
    receipt,record=_document(receipt_path),_document(record_path)
    clean_ref=receipt.get('clean_preview_rel')
    if clean_ref is not None:
        clean_path=service.workspace_path(root,clean_ref)
    if (not receipt.get('skipped_region_checks') or not _matches_result_path(root,record.get('direct_output_rel'),dst)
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
    excluded=set(receipt.get('excluded_regions',[]))
    stored_alias=receipt.get('duplicate_caption_layers',{}).get(key)
    if stored_alias and stored_alias!=key and not changes and key not in excluded:
        shared=_open_direct(src,ret,registered,meta,root,dst,stored_alias,stopped,
                            legacy_white_fill=legacy_white_fill,legacy_white_outline=legacy_white_outline,
                            legacy_hollow=legacy_hollow,legacy_peer_rects=legacy_peer_rects)
        if shared is not None:shared=dict(shared,selected_alias=key)
        return shared
    if key in excluded:
        raise ValueError('当前框已排除。请先将它列入回贴，再补取译字。')
    if entry is None:
        if not changes or changes.get('allow_donor_extension') is not True or 'donor' not in changes:
            raise UnplacedInk('当前框未贴入成品。')
        entry={}
    edits=copy.deepcopy(record['edits'])
    by_id={e['id']:e for e in edits}
    if changes:
        by_id[key].update(changes)
        for fragment in style_followers:
            by_id[fragment].update(changes)
    elif legacy_hollow:
        by_id[key]['ink_fill']='hollow'
    elif (by_id[key].get('ink_fill')=='white' and entry.get('white_fill_pixels')==0
          and not by_id[key].get('white_outline_px')):
        by_id[key]['ink_fill']='hollow'
    for ident in excluded:
        by_id.setdefault(ident,{'id':ident})['direct_excluded']=True
    prepared,owners,allocation=_direct_locks(original,donor,coverage,meta['regions'],list(by_id.values()),plate=plate,imported=plate if imported else None,legacy_white_fill=legacy_white_fill,legacy_white_outline=legacy_white_outline,legacy_peer_rects=legacy_peer_rects)
    owner=allocation.get(key,-1)
    selected=owners==owner
    def try_legacy():
        def remember(state):
            if state is not None:
                state['live_scope_aliases']=prepared.get('caption_owners',{})
            return state
        if changes or legacy_white_fill or legacy_white_outline or legacy_peer_rects:
            raise _StoredInkMismatch('旧成品无法按这一版本的字形精确分离。')
        # Older direct results can represent automatic lettering as hollow.
        # This is a reconstruction candidate only: the saved pixels must match.
        if not legacy_hollow and by_id[key].get('ink_fill','auto')=='auto':
            try:return remember(_open_direct(src,ret,registered,meta,root,dst,key,stopped,legacy_hollow=True))
            except _StoredInkMismatch:pass
        variants=list(_legacy_versions(by_id[key]))
        for fill,outline,rects in [(False,False,True),(True,False,True)]+[(f,o,r) for f,o in variants for r in (False,True)]:
            try:return remember(_open_direct(src,ret,registered,meta,root,dst,key,stopped,
                                    legacy_white_fill=fill,legacy_white_outline=outline,
                                    legacy_hollow=legacy_hollow,legacy_peer_rects=rects))
            except _StoredInkMismatch:continue
        raise _StoredInkMismatch('无法从旧成品可靠分离该译字；请核对本框或先另存一份新版回贴。')
    if not selected.any():
        alias=prepared.get('caption_owners',{}).get(key) or _covered_sfx_owner(donor,prepared,owners,allocation,meta['regions'],by_id,key)
        if alias and not changes:
            # An old receipt can contain independently placed fragments.
            # Never show a different fragment in lieu of a still verifiable
            # requested layer; the next appearance edit can merge them.
            if key in prepared.get('caption_owners',{}) and not legacy_peer_rects:
                try:return try_legacy()
                except _StoredInkMismatch:pass
            shared=_open_direct(src,ret,registered,meta,root,dst,alias,stopped,
                                legacy_white_fill=legacy_white_fill,legacy_white_outline=legacy_white_outline,
                                legacy_hollow=legacy_hollow,legacy_peer_rects=legacy_peer_rects)
            if shared is not None:
                shared=dict(shared,selected_alias=key,live_scope_aliases=prepared.get('caption_owners',{}))
            return shared
        if not changes and by_id[key].get('white_outline_px') != 0:return try_legacy()
        raise _StoredInkMismatch(prepared.get('pending',{}).get(key,
                                 '该框没有独立译字，或选到了画面线条、邻框，不能安全覆盖。'))
    yy,xx=np.nonzero(selected)
    x,y,u,v=int(xx.min()),int(yy.min()),int(xx.max()+1),int(yy.max()+1)
    box=[x,y,u,v]; crop=np.s_[y:v,x:u]
    alpha=prepared['direct_alpha'][crop]*selected[crop]
    rgb=prepared['direct_rgb'][crop]
    offset=list(clean.validated_paste_offset(entry.get('paste_offset',[0,0])))
    scale=clean.validated_paste_scale(entry.get('paste_scale',100))
    fill_mask=prepared.get('direct_fill_masks',{}).get(key)
    fill_pixels=int(np.count_nonzero(selected[fill_mask[0]]&fill_mask[1])) if fill_mask else 0
    state=dict(root=root,key=key,paths=paths,dst=dst,record_path=record_path,receipt_path=receipt_path,
               receipt=receipt,record=record,local={'cleaned':plate},crop=np.s_[:,:],box=box,
               offset=offset,scale=scale,frame=frame,direct=True,
               alpha=alpha,rgb=rgb,protected=prepared['direct_protected'],
               white_fill_pixels=fill_pixels,
               white_outline_pixels=prepared.get('direct_outline_pixels',{}).get(key,0),
               scope_aliases=prepared.get('caption_owners',{}))
    if changes:
        if set(changes)<= {'ink_fill','ink_face','white_outline_px'} and changes.get('ink_fill') in ('white','solid_white'):
            state['verified_preimage']=_verified_glyph_preimage(state,donor,frame)
        return state
    state['fill_owner']=_covered_sfx_owner(donor,prepared,owners,allocation,meta['regions'],by_id,key)
    old,mask=_render(state,offset,scale)
    if np.any(frame[mask]!=old[mask]):
        return try_legacy()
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


def apply_edit(state,offset,scale,snap=False,*,stopped=lambda:False):
    offset=list(clean.validated_paste_offset(offset));scale=clean.validated_paste_scale(scale)
    if offset==state['offset'] and scale==state['scale']:return state
    if state.get('members'):
        if scale!=100:raise ValueError('组合暂只支持平移；缩放请单独调整各框。')
        return _apply_group(state,offset,stopped)
    old_pixels,old_ink=_render(state,state['offset'],state['scale'])
    new_pixels,new_ink=_render(state,offset,scale)
    prior=state['frame'][state['crop']]
    plate=state['local']['cleaned']
    if np.any(prior[old_ink]!=old_pixels[old_ink]):
        raise ValueError('成品的原位置已变化，请退出后重新载入。')
    entering=new_ink & ~old_ink
    snapped_from=None
    if np.any(prior[entering]!=plate[entering]):
        # A direct mouse drag is approximate. Search up to three pixels around
        # the pointer's requested destination, never overprint neighbouring ink.
        if snap and state.get('direct') and scale==state['scale']:
            free=(~old_ink & np.any(prior!=plate,axis=2))|state['protected']
            yy,xx=np.nonzero(new_ink)
            nearby=sorted((x*x+y*y,abs(x)+abs(y),x,y)
                          for x in range(-3,4) for y in range(-3,4) if 0<x*x+y*y<=9)
            for _,_,dx,dy in nearby:
                candidate=[offset[0]+dx,offset[1]+dy]
                if candidate==state['offset']:continue
                if not len(xx) or yy.min()+dy<0 or xx.min()+dx<0 or yy.max()+dy>=free.shape[0] or xx.max()+dx>=free.shape[1]:continue
                if free[yy+dy,xx+dx].any():continue
                try:pixels,mask=_render(state,candidate,scale)
                except ValueError:continue
                if np.any(prior[mask & ~old_ink]!=plate[mask & ~old_ink]):continue
                snapped_from,offset,new_pixels,new_ink=offset,candidate,pixels,mask
                break
        if snapped_from is None:
            raise ValueError('译字会压到另一组译字或已有内容，请移回或缩小；相邻框可使用「组合移动」。')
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
    return dict(state,offset=offset,scale=scale,frame=frame,paths=paths,receipt=receipt,record=record,snapped_from=snapped_from)


def _apply_group(state,offset,stopped):
    # Verify and erase *all* selected old ink before checking new positions.
    # Otherwise siblings falsely block each other even when they move together.
    prior=state['frame']
    shape=prior.shape[:2]
    old_union=np.zeros(shape,dtype=bool)
    new_union=np.zeros(shape,dtype=bool)
    frame=prior.copy()
    placements=[]
    for key,member in state['members'].items():
        if stopped():return None
        base=member['offset']
        old_offset=[base[0]+state['offset'][0],base[1]+state['offset'][1]]
        new_offset=list(clean.validated_paste_offset([base[0]+offset[0],base[1]+offset[1]]))
        box,scale=member['crop'],member['scale']
        old_pixels,old_ink=_render(member,old_offset,scale)
        if np.any(old_ink & old_union[box]) or np.any(prior[box][old_ink]!=old_pixels[old_ink]):
            raise ValueError('组合原图层有重叠或成品已变化，未写入。')
        frame[box][old_ink]=member['local']['cleaned'][old_ink]
        old_union[box]|=old_ink
        placements.append((key,member,new_offset,scale))
    receipt=copy.deepcopy(state['receipt']);record=copy.deepcopy(state['record'])
    edits={}
    for key,member,new_offset,scale in placements:
        if stopped():return None
        box=member['crop']
        pixels,ink=_render(member,new_offset,scale)
        # Outside the selected old mask, the original retained pixel must be
        # the clean plate. Across selected layers, no stroke can be clipped.
        if not np.any(ink) or np.any(ink & new_union[box]) or np.any(frame[box][ink]!=member['local']['cleaned'][ink]):
            raise ValueError('组合移动会压到未选的译字、已有内容或组内笔画，未写入。')
        frame[box][ink]=pixels[ink]
        new_union[box]|=ink
        entry=next(e for e in receipt['regions'] if e['id']==key)
        entry.update(paste_offset=new_offset,paste_scale=scale,
                     layout_xyxy=box_at(member,new_offset,scale),donor_ink_pixels=int(ink.sum()))
        if not state.get('direct'):
            for scope in receipt.get('review_scopes',[]):
                if scope['id']==key:scope.update(paste_offset=new_offset,paste_scale=scale)
            for edit in record['edits']:
                if edit['id']==key:edit.update(paste_offset=new_offset,paste_scale=scale)
        edits[key]={'paste_offset':new_offset,'paste_scale':scale}
    paths=_commit(state,frame,receipt,record,stopped)
    if paths is None:return None
    return dict(state,offset=offset,frame=frame,paths=paths,receipt=receipt,record=record,
                member_offsets=edits)


def apply_scope(src,ret,registered,meta,root,output,key,changes,*,stopped=lambda:False):
    """Lift only one replacement from the existing clear plate, not a new paste."""
    from .roundtrip_geometry import validate
    from .roundtrip_ink_fill import validated_ink_fill
    changes=dict(changes)
    if not changes or set(changes)-{'donor','ink_fill','white_outline_px','allow_donor_extension','ink_face'}:
        raise ValueError('此操作只允许更新选框取字范围、字内填色或白边。')
    if 'donor' in changes:
        changes['donor']=validate(changes['donor'],meta['width'],meta['height'])
    if 'ink_fill' in changes:validated_ink_fill(changes['ink_fill'])
    if 'ink_face' in changes and changes['ink_face'] not in ('original','white','white_rim'):
        raise ValueError('无效的字身颜色设置。')
    if 'white_outline_px' in changes:
        width=changes['white_outline_px']
        if width is not None and (type(width) is not int or not 0<=width<=16):raise ValueError('白边须为自动或 0–16 像素。')
    if 'allow_donor_extension' in changes and (type(changes['allow_donor_extension']) is not bool or 'donor' not in changes):
        raise ValueError('越界补取必须明确指定新取字范围。')
    new_entry=False
    try:
        old=open_edit(src,ret,registered,meta,root,output,key,stopped=stopped)
        if old is None:return None
    except UnplacedInk:
        if changes.get('allow_donor_extension') is not True:raise
        old=None
        new_entry=True
    requested_key=key
    appearance_fill=(set(changes)<= {'ink_fill','ink_face','white_outline_px'} and 'ink_fill' in changes)
    if old is not None and old.get('selected_alias'):
        if set(changes)-{'ink_fill','ink_face','white_outline_px'}:
            raise ValueError('当前框和另一框共用同一组译字；请选独立图层的紫框调整取字。')
        key=old['key']
    styles=set(changes)<= {'ink_fill','ink_face','white_outline_px'}
    followers=[]
    if old is not None and styles and old.get('direct'):
        aliases=old.get('live_scope_aliases',old.get('scope_aliases',{}))
        key=aliases.get(key,key)
        by_region={r['id']:r for r in meta['regions']}
        if by_region.get(key,{}).get('export_kind')=='tight_sfx':
            followers=[f for f,o in aliases.items() if o==key
                       and by_region.get(f,{}).get('export_kind')=='tight_sfx']
        if (appearance_fill and old.get('fill_owner') and not followers):
            key=old['fill_owner']
        if key!=old['key']:
            old=open_edit(src,ret,registered,meta,root,output,key,stopped=stopped)
            if old is None:return None
    if followers:
        new=_open_direct(Path(src),Path(ret),registered,meta,Path(root),Path(output),key,stopped,
                         changes,style_followers=followers)
    else:
        new=open_edit(src,ret,registered,meta,root,output,key,stopped=stopped,_changes=changes)
    if new is None:return None
    if old is not None and new['paths']!=old['paths']:raise ValueError('更新期间成品已变化，请重试。')
    absorbed=[]
    if old is not None and new.get('direct') and set(changes)<= {'ink_fill','ink_face','white_outline_px'}:
        # Older renders may have split a detector fragment into its own
        # layer. Absorb it only after reconstructing that exact old layer.
        present={r['id'] for r in old['receipt']['regions']}
        parent=old['receipt'].get('duplicate_caption_layers',{})
        for fragment,owner in new.get('scope_aliases',{}).items():
            if owner!=key or fragment not in present or parent.get(fragment)==key:continue
            state=_open_direct(Path(src),Path(ret),registered,meta,Path(root),Path(output),fragment,stopped,
                               legacy_white_fill=True,legacy_peer_rects=True)
            if state is None:return None
            if state['offset']!=[0,0] or state['scale']!=100:
                raise ValueError('邻框已有独立的位置调整，不能合并同组译字。')
            absorbed.append(state)
    baseline=old or new
    frame=baseline['frame'].copy()
    new_patch,new_ink=_render(new,new['offset'],new['scale'])
    if not new_ink.any():raise ValueError('新范围没有有效译字，原成品未改。')
    if old is not None:
        old_patch,old_ink=_render(old,old['offset'],old['scale'])
        if np.any(frame[old['crop']][old_ink]!=old_patch[old_ink]):
            raise ValueError('本框的成品像素已修改，不能安全覆盖。')
        frame[old['crop']][old_ink]=old['local']['cleaned'][old_ink]
    for member in absorbed:
        member_image,member_ink=_render(member,[0,0],100)
        if np.any(baseline['frame'][member_ink]!=member_image[member_ink]):
            raise ValueError('同组旧译字的成品像素不一致，原成品未改。')
        frame[member_ink]=member['local']['cleaned'][member_ink]
    collision=new_ink & np.any(frame[new['crop']]!=new['local']['cleaned'],axis=2)
    if np.any(collision):
        proof=new.get('verified_preimage')
        if proof is None or np.any(collision & ~proof):
            raise ValueError('新范围会覆盖别框译字或已恢复的原字，原成品未改。')
    frame[new['crop']][new_ink]=new_patch[new_ink]

    receipt=copy.deepcopy(baseline['receipt']);record=copy.deepcopy(baseline['record'])
    edit=next(r for r in record['edits'] if r['id']==key)
    edit.update(changes)
    for r in record['edits']:
        if r['id'] in followers:r.update(changes)
    for r in receipt.get('review_scopes',[]):
        if r['id'] in followers:r.update(changes)
    if absorbed:
        fragments={member['key'] for member in absorbed}
        receipt['regions']=[r for r in receipt['regions'] if r['id'] not in fragments]
        aliases=receipt.setdefault('duplicate_caption_layers',{})
        aliases.update({f:key for f in fragments})
    saved_scope=next((r for r in receipt.get('review_scopes',[]) if r['id']==key),None)
    if saved_scope is not None:saved_scope.update(changes)
    if new_entry:
        entry=dict(id=key,mode='unchecked_white_layer',paste_offset=[0,0],paste_scale=100,
                   white_fill_pixels=new.get('white_fill_pixels',0),white_outline_pixels=new.get('white_outline_pixels',0))
        receipt['regions'].append(entry)
        receipt.get('pending',{}).pop(key,None)
        for name in ('no_visible_return','white_fill_unavailable'):
            if key in receipt.get(name,[]):receipt[name].remove(key)
    else:
        entry=next(r for r in receipt['regions'] if r['id']==key)
    yy,xx=np.nonzero(new_ink)
    y,x=(0,0) if new.get('direct') else (new['crop'][0].start or 0,new['crop'][1].start or 0)
    entry.update(layout_xyxy=[int(xx.min())+x,int(yy.min())+y,int(xx.max())+x+1,int(yy.max())+y+1],
                 donor_ink_pixels=int(new_ink.sum()))
    if 'ink_face' in changes:entry['ink_face']=changes['ink_face']
    if 'white_outline_px' in changes:
        count=new.get('white_outline_pixels')
        if count is None:count=int(np.count_nonzero(new['local'].get('outlines',{}).get(key,False)))
        entry['white_outline_pixels']=count
    if 'ink_fill' in changes:
        fills=receipt.setdefault('white_fill_unavailable',[])
        if key in fills:fills.remove(key)
        count=new.get('white_fill_pixels')
        if count is None:count=int(new['local'].get('fills',{}).get(key,np.zeros((),bool)).sum())
        entry['white_fill_pixels']=count
        if changes['ink_fill'] in ('white','solid_white') and not count:fills.append(key)
    committed=_commit(baseline,frame,receipt,record,stopped)
    if committed is None:return None
    return dict(edit=edit,entry=entry,direct=bool(baseline.get('direct')),inserted=new_entry,
                redirected_from=requested_key if requested_key!=key else None,
                white_fill_unavailable=key in receipt.get('white_fill_unavailable',[]))
