"""Non-destructive layout edits against an already rendered result."""
from __future__ import annotations

import copy
import json
import re
from pathlib import Path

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
    direct=service.workspace_path(root,Path('03_回贴成品')/f'{src.stem}-直接回贴.png')  # legacy name
    if output.resolve()==dst and not output.is_symlink():
        # Plain name is now the direct output; reviewed legacy receipts keep old path.
        try:
            if _document(service.workspace_sidecar(root,dst)).get('skipped_region_checks'):
                return _open_direct(src,ret,registered,meta,root,dst,key,stopped,_changes,_legacy_white_fill,_legacy_white_outline)
        except (OSError,ValueError):pass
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
    if any(scope.get(f)!=edit.get(f) for f in ('clear','donor','ink_fill','white_outline_px','allow_donor_extension','ink_face','ink_palette')):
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
        if 'donor_container_mask' in prepared:
            local['donor_container_mask']=prepared['donor_container_mask'][crop]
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
    prep=masks_and_matte(original,donor,coverage,regions,edits,imported=imported,existing_plate=original if plate is None else plate,legacy_white_fill=legacy_white_fill,legacy_white_outline=legacy_white_outline,legacy_peer_rects=legacy_peer_rects)
    return _allocate_direct_locks(prep,coverage,regions)


def _allocate_direct_locks(prep,coverage,regions):
    """Reuse the single extracted matte when reapplying saved layouts."""
    from .roundtrip_outline_ownership import core_owners
    if prep.get('direct_outline_owners') is not None:
        owners=prep['direct_outline_owners'].copy()
        allocation=prep['direct_outline_allocation']
    else:
        owners,allocation=core_owners(prep['direct_alpha'],coverage,regions,prep['direct_ids'],
            prep.get('direct_ink_scopes',{}),prep.get('direct_independent_keys',set()))
        # Adjacent donor glyphs may touch after anti-aliasing. Their separately
        # attributed base masks, not the merged global label, own the ink.
        for key,layer in prep.get('base_ink_layers',{}).items():
            if key not in allocation:continue
            x,y,u,v=layer['box_xyxy']
            local=owners[y:v,x:u]
            valid=(layer['alpha']>0)&(prep['direct_alpha'][y:v,x:u]>0)
            local[valid]=allocation[key]
    # A filled counter or white glyph face is real emitted alpha, not an
    # artefact to discard because it was absent from the pre-style glyph seed.
    alpha=prep['direct_alpha']
    for key,(win,fill) in prep.get('direct_fill_masks',{}).items():
        if key not in allocation:continue
        local=owners[win]
        local[(local==0)&(alpha[win]>0)&fill]=allocation[key]
    for key,r in prep.get('stroke_base_layers',{}).items():
        if key not in allocation:continue
        x,y,u,v=r['box_xyxy']
        local=owners[y:v,x:u]
        local[(local==0)&(alpha[y:v,x:u]>0)&(r['alpha']>0)]=allocation[key]
    return prep,owners,allocation


def replay_direct_layout(final, base, prep, coverage, regions, entries, stored, resampling=None):
    """Reapply authenticated direct-result placements to the new glyph masks."""
    work=final.copy()
    _,owners,allocation=_allocate_direct_locks(prep,coverage,regions)
    moved=[]
    occupied=(prep['direct_alpha']>0).copy()
    for entry in entries:
        key=entry['id']
        if key not in stored:
            continue
        offset,scale,*tail=stored[key]
        anchor=tail[0] if tail else None
        if (not isinstance(anchor,(list,tuple)) or len(anchor)!=2 or
                not all(type(a) in (int,float) and np.isfinite(a) for a in anchor)
                or not (0<=anchor[0]<=base.shape[1] and 0<=anchor[1]<=base.shape[0])):
            anchor=None
        selected=owners==allocation.get(key,-1)
        yy,xx=np.nonzero(selected)
        if not len(xx):
            raise ValueError(f'{key} 原有移动无法安全应用到新译字，本次未覆盖旧成品。')
        x,y,u,v=int(xx.min()),int(yy.min()),int(xx.max()+1),int(yy.max()+1)
        crop=np.s_[y:v,x:u]
        state=dict(direct=True,local={'cleaned':base},box=[x,y,u,v],
                   alpha=prep['direct_alpha'][crop]*selected[crop],rgb=prep['direct_rgb'][crop],
                   protected=prep['direct_protected'])
        if anchor is not None:state['anchor_xy']=anchor
        pixels,mask=_render(state,offset,scale,resample_revision=(resampling or {}).get(key,0))
        if (resampling or {}).get(key):entry['resample_revision']=resampling[key]
        moved.append((entry,pixels,mask,box_at(state,offset,scale),offset,scale,anchor))
        work[selected]=base[selected]
        occupied[selected]=False
    for entry,pixels,mask,box,offset,scale,anchor in moved:
        if np.any(mask&occupied):
            raise ValueError(f'{entry["id"]} 的原有位置与新译字重叠，本次未覆盖旧成品。')
        work[mask]=pixels[mask]
        occupied|=mask
        entry.update(paste_offset=list(offset),paste_scale=scale,
                     layout_xyxy=box,donor_ink_pixels=int(mask.sum()))
        if anchor is not None:entry['paste_anchor_xy']=list(anchor)
    return work,occupied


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
    original,donor,coverage,signatures=clean._fingerprints(src,ret,registered,meta,root,allow_donor_only=bool(load_imported(src,root)))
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
    from .roundtrip_layer_archive import load as load_layers
    layer_path,archive=load_layers(root,dst,receipt,frame.shape[:2])
    if archive is not None:
        paths[layer_path]=receipt['direct_layers_sha256']
        if not changes and key in archive['layers']:
            box,alpha,rgb,anchor=archive['layers'][key]
            offset=list(clean.validated_paste_offset(entry.get('paste_offset',[0,0])))
            scale=clean.validated_paste_scale(entry.get('paste_scale',100))
            state=dict(root=root,key=key,paths=paths,dst=dst,record_path=record_path,
                       receipt_path=receipt_path,receipt=receipt,record=record,local={'cleaned':plate},
                       crop=np.s_[:,:],box=box,anchor_xy=anchor,offset=offset,scale=scale,frame=frame,
                       direct=True,alpha=alpha,rgb=rgb,protected=archive['protected'],
                       white_fill_pixels=entry.get('white_fill_pixels',0),
                       white_outline_pixels=entry.get('white_outline_pixels',0),
                       scope_aliases=archive['aliases'],fill_owner=archive['fill_owners'].get(key),
                       layer_archive=archive)
            if receipt.get('full_sheet_lettering'):
                # A layer may be partially covered by another; compare the
                # full stack at save time, not one layer against a flattened PNG.
                return dict(state,free_placement=True,original=original,
                            stack_order=list(receipt.get('free_layer_order',[])))
            old,mask=_render(state,offset,scale)
            if not np.array_equal(frame[mask],old[mask]):
                raise _StoredInkMismatch('保存的独立译字层与成品像素不符，未改成品。')
            return state
        if changes and key in archive.get('strokes',{}) and key in archive['layers']:
            saved=next((e for e in record['edits'] if e['id']==key),None)
            if saved is not None:
                cached=_cached_stroke(root,dst,receipt_path,record_path,paths,
                                      receipt,record,plate,frame,archive,key,entry,saved,changes)
                if cached is not None:return cached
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
    if receipt.get('full_sheet_lettering'):
        from .roundtrip_full_sheet import prepare as prepare_full_sheet
        prepared=prepare_full_sheet(plate,clean._full_sheet_donor(registered),meta['regions'],list(by_id.values()),source=original)
        from . import roundtrip_translation_brush as brush
        brush.apply(prepared,brush.from_record(record,registered,original.shape[1],original.shape[0]))
        prepared,owners,allocation=_allocate_direct_locks(prepared,coverage,meta['regions'])
    else:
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
        for fill,outline,rects in [(False,"pre-ownership",False),(False,False,True),(True,False,True)]+[(f,o,r) for f,o in variants for r in (False,True)]:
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
               scope_aliases=prepared.get('caption_owners',{}),layer_archive=archive)
    if changes:
        if archive is not None and key in archive['layers']:
            state['anchor_xy']=archive['layers'][key][3]
        from .roundtrip_layer_archive import raw_alpha,same_core
        raw=prepared.get('base_ink_layers',{}).get(key)
        state['raw_alpha']=raw_alpha(raw) if raw is not None else None
        state['stroke_base']=prepared.get('stroke_base_layers',{}).get(key)
        style_only=set(changes)<={'ink_fill','ink_face','white_outline_px','ink_palette','ink_hollow_lock','connected_backing','connected_backing_px'}
        if archive is not None and style_only and not same_core(
                archive.get('base',{}).get(key),state['raw_alpha']):
            raise _StoredInkMismatch('样式变更会重分原译字，已保留完整旧图层；请先确认独立取字范围。')
        if set(changes)<= {'ink_fill','ink_face','white_outline_px','ink_palette','ink_hollow_lock','connected_backing','connected_backing_px'} and changes.get('ink_fill') in ('white','solid_white'):
            state['verified_preimage']=_verified_glyph_preimage(state,donor,frame)
        return state
    state['fill_owner']=_covered_sfx_owner(donor,prepared,owners,allocation,meta['regions'],by_id,key)
    old,mask=_render(state,offset,scale)
    if np.any(frame[mask]!=old[mask]):
        return try_legacy()
    return state



def _cached_stroke(root,dst,receipt_path,record_path,paths,receipt,record,plate,frame,
                   archive,key,entry,saved,changes):
    from .roundtrip_ink_palette import (outline_sides,outline_width,ring_mask,contrast_ring,
                                       pigment,composite_outline)
    if set(changes)-{'ink_palette','white_outline_px','ink_face','ink_fill'}:return None
    old_face=saved.get('ink_face','original')
    if old_face!='original' or changes.get('ink_face',old_face)!=old_face:return None
    ink=archive['strokes'][key]
    old_pal=saved.get('ink_palette',{})
    p=changes.get('ink_palette',old_pal)
    if any(x in ('block','dark_white') for x in (p.get('contrast'),old_pal.get('contrast'))):return None
    old_fill=saved.get('ink_fill','auto')
    if changes.get('ink_fill',old_fill)!=old_fill:
        from .roundtrip_layer_archive import raw_alpha,same_core
        raw=archive.get('base',{}).get(key)
        # A hollow preset can reuse an automatic base only when it proves
        # that automatic fill contributed no pixels to this exact glyph.
        if (old_fill!='auto' or changes['ink_fill']!='hollow' or raw is None
                or not same_core(raw,raw_alpha(ink))):return None
    # Face and counter colors are part of the archived pre-stroke image.
    if any(old_pal.get(c)!=p.get(c) for c in ('face','counter')):return None
    width=outline_width(changes.get('white_outline_px',saved.get('white_outline_px')),
                       p,inherited=ink['default_width'])
    inner,outer=outline_sides(p,auto_inner=ink['auto_inner'])
    alpha=ink['alpha'].copy();rgb=ink['rgb'].copy()
    if p.get('contrast')=='adaptive':
        stroke=contrast_ring(ink['glyph_seed'],ink['authority'],width,inner=inner,outer=outer,
                             topology=ink['topology'],solid=(alpha>=.52)&ink['glyph_seed'])
    else:
        stroke=ring_mask(ink['glyph_seed'],ink['authority'],width,inner=inner,outer=outer,
                         topology=ink['topology'],adaptive=True)
    if width and not stroke.any():
        raise ValueError('这个字层没有可绘制的描边像素，原成品未改。')
    composite_outline(alpha,rgb,stroke,pigment(p,'outline'),
                      counters=ink['counter_mask'] if inner else None)
    yy,xx=np.nonzero(alpha)
    if not len(xx):return None
    x0,y0,u0,v0=int(xx.min()),int(yy.min()),int(xx.max()+1),int(yy.max()+1)
    x,y,_,_=ink['box_xyxy']
    box=[x+x0,y+y0,x+u0,y+v0]
    crop=np.s_[y0:v0,x0:u0]
    return dict(root=root,key=key,paths=paths,dst=dst,record_path=record_path,
                receipt_path=receipt_path,receipt=receipt,record=record,local={'cleaned':plate},
                crop=np.s_[:,:],box=box,anchor_xy=archive['layers'][key][3],frame=frame,direct=True,
                offset=list(clean.validated_paste_offset(entry.get('paste_offset',[0,0]))),
                scale=clean.validated_paste_scale(entry.get('paste_scale',100)),
                alpha=alpha[crop],rgb=rgb[crop],protected=archive['protected'],
                white_fill_pixels=entry.get('white_fill_pixels',0),
                white_outline_pixels=int(np.count_nonzero(stroke)),
                scope_aliases=archive['aliases'],fill_owner=archive['fill_owners'].get(key),
                layer_archive=archive,stroke_base=ink)

def box_at(state, offset=None, scale=None):
    a,b,c,d=state['box']
    return list(clean.scaled_box((a,b,c,d),state.get('anchor_xy',((a+c)/2,(b+d)/2)),
                   state['offset'] if offset is None else offset,state['scale'] if scale is None else scale))


def _render(state,offset,scale,*,resample_revision=None):
    from .roundtrip_resampling import resize_ink,entry_revision
    if resample_revision is None:
        entry=next((e for e in (state.get('receipt') or {}).get('regions',[]) if e['id']==state.get('key')),{})
        resample_revision=entry_revision(entry)
    if state.get('direct'):
        plate=state['local']['cleaned']
        h,w=plate.shape[:2]
        x,y,u,v=box_at(state,offset,scale)
        if not (0<=x<u<=w and 0<=y<v<=h):
            raise ValueError('译字超出了页面，请移回或缩小。')
        window=np.s_[y:v,x:u]
        alpha,premul=resize_ink(state['alpha'],state['rgb'],(u-x,v-y),scale,resample_revision=resample_revision)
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
    variant=dict(local,placements={key:(grant,tuple(offset))},scales={key:scale},resampling={key:resample_revision})
    layer,mask,_,_=render_white_layer(local['cleaned'],state['donor'],variant)
    return layer,mask


def _commit(state,frame,receipt,record,stopped,*,archive=None,png_compression=6):
    from .roundtrip_layer_archive import commit
    fresh=commit(state['root'],frame,state['dst'],state['receipt_path'],receipt,
                 record_path=state['record_path'],record=record,archive=archive,
                 stopped=stopped,check=lambda:_check(state['paths']),png_compression=png_compression)
    return None if fresh is None else {**state['paths'],**fresh}


def _apply_free_edit(state,offset,scale,stopped):
    from .roundtrip_free_layers import compose,valid_order
    archive=state['layer_archive']
    layers=archive['layers']
    receipt=copy.deepcopy(state['receipt'])
    entries=receipt['regions']
    history=receipt.get('original_restore_history',[])
    order=valid_order(receipt.get('free_layer_order',[]),layers)
    if stopped():return None
    check,_=compose(state['local']['cleaned'],layers,entries,order,history,state['original'],result_brush=receipt.get('result_brush'))
    if not np.array_equal(check,state['frame']):
        raise _StoredInkMismatch('已有成品与图层记录不一致；未覆盖原成品。')
    # Bind legacy page-only white strokes before changing the authenticated
    # positions. Persist the same canonical anchors in receipt and review.
    if receipt.get('result_brush'):
        from .roundtrip_translation_brush import capture_result_poses
        capture_result_poses(receipt['result_brush'],layers,entries)
    moves={}
    if state.get('members'):
        for key,member in state['members'].items():
            bx,by=member['offset']
            moves[key]=(list(clean.validated_paste_offset([bx+offset[0],by+offset[1]])),member['scale'])
    else:
        moves[state['key']]=(offset,scale)
    if receipt.get('result_brush'):
        from .roundtrip_translation_brush import raise_result_layers
        raise_result_layers(receipt['result_brush'],moves)
    from .roundtrip_resampling import entry_revision,revision,LETTERING_RESAMPLE_REVISION
    restored_resampling=state.get('_restore_resampling',{})
    for entry in entries:
        if entry['id'] in moves:
            previous_scale=entry.get('paste_scale',100)
            entry['paste_offset'],entry['paste_scale']=moves[entry['id']]
            # An existing linear-raster revision remains exactly authentic
            # on pure moves. Explicit size changes adopt the improved
            # sampler; undo restores the historic revision as well.
            mode=entry_revision(entry)
            if entry['id'] in restored_resampling:mode=revision(restored_resampling[entry['id']])
            elif previous_scale!=entry['paste_scale']:mode=LETTERING_RESAMPLE_REVISION
            if mode:entry['resample_revision']=mode
            else:entry.pop('resample_revision',None)
    restored_order=state.get('_restore_layer_order')
    if restored_order is None:
        order=[k for k in order if k not in moves]
        # Preserve sibling order while lifting the selected group above others.
        order+= [e['id'] for e in entries if e['id'] in moves]
    else:
        order=valid_order(restored_order,layers)
    receipt['free_layer_order']=order
    frame,placements=compose(state['local']['cleaned'],layers,entries,order,history,state['original'],result_brush=receipt.get('result_brush'))
    for entry in entries:
        if entry['id'] in moves:
            box,pixels=placements[entry['id']]
            entry.update(layout_xyxy=box,donor_ink_pixels=pixels)
    record=copy.deepcopy(state['record'])
    if receipt.get('result_brush'):
        record['result_brush']=copy.deepcopy(receipt['result_brush'])
    paths=_commit(state,frame,receipt,record,stopped)
    if paths is None:return None
    result=dict(state,offset=offset,scale=scale,frame=frame,paths=paths,receipt=receipt,record=record,
                stack_order=order,member_offsets={k:dict(paste_offset=v[0],paste_scale=v[1]) for k,v in moves.items()})
    result.pop('_restore_layer_order',None)
    result.pop('_restore_resampling',None)
    return result


def apply_edit(state,offset,scale,snap=False,*,stopped=lambda:False):
    offset=list(clean.validated_paste_offset(offset));scale=clean.validated_paste_scale(scale)
    if offset==state['offset'] and scale==state['scale'] and '_restore_layer_order' not in state:return state
    if state.get('free_placement'):
        return _apply_free_edit(state,offset,scale,stopped)
    if state.get('members'):
        if scale!=100:raise ValueError('组合暂只支持平移；缩放请单独调整各框。')
        return _apply_group(state,offset,stopped)
    from .roundtrip_resampling import entry_revision,revision,LETTERING_RESAMPLE_REVISION
    prior_entry=next(e for e in state['receipt']['regions'] if e['id']==state['key'])
    old_sampling=entry_revision(prior_entry)
    new_sampling=state.get('_restore_resampling',{}).get(state['key'], LETTERING_RESAMPLE_REVISION if scale!=state['scale'] else old_sampling)
    new_sampling=revision(new_sampling)
    old_pixels,old_ink=_render(state,state['offset'],state['scale'],resample_revision=old_sampling)
    new_pixels,new_ink=_render(state,offset,scale,resample_revision=new_sampling)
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
                try:pixels,mask=_render(state,candidate,scale,resample_revision=new_sampling)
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
                if new_sampling:entry['resample_revision']=new_sampling
                else:entry.pop('resample_revision',None)
    entry=next(e for e in receipt['regions'] if e['id']==key)
    entry.update(layout_xyxy=box_at(state,offset,scale),donor_ink_pixels=int(new_ink.sum()))
    if state.get('anchor_xy') is not None:entry['paste_anchor_xy']=list(state['anchor_xy'])
    paths=_commit(state,frame,receipt,record,stopped)
    if paths is None:return None
    result=dict(state,offset=offset,scale=scale,frame=frame,paths=paths,receipt=receipt,record=record,snapped_from=snapped_from)
    result.pop('_restore_resampling',None)
    return result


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


def _apply_full_sheet_scope(src,ret,registered,meta,root,dst,key,changes,*,stopped):
    """Atomically change ownership on the existing full-page donor, never paste twice."""
    from .roundtrip_direct_white import render
    from .roundtrip_full_sheet import prepare
    from .roundtrip_layer_archive import from_page,load as load_layers
    from .roundtrip_original_restore import HISTORY,_selection
    from .roundtrip_free_layers import compose
    src,ret,root,dst=map(Path,(src,ret,root,dst))
    receipt_path=service.workspace_sidecar(root,dst)
    receipt=_document(receipt_path)
    if not receipt.get('full_sheet_lettering'):
        return NotImplemented
    record_path=service.workspace_path(root,Path('复核记录')/f'{src.stem}.json')
    record=_document(record_path)
    if (not receipt.get('skipped_region_checks')
            or not _matches_result_path(root,record.get('direct_output_rel'),dst)
            or receipt.get('output_sha256')!=record.get('direct_output_sha256')
            or record.get('export_revision')!=meta.get('export_revision')):
        raise ValueError('找不到当前页的可编辑整页成品。')
    for field,expected in (('source_sha256',meta['source_sha256']),
                           ('return_sha256',registered['return_sha256']),
                           ('aligned_sha256',registered['aligned_sha256'])):
        if receipt.get(field)!=expected or record.get(field)!=expected:
            raise ValueError('成品签名与原图或回传不符。')
    original,donor,coverage,paths=clean._fingerprints(src,ret,registered,meta,root,allow_donor_only=bool(load_imported(src,root)))
    imported=load_imported(src,root)
    if not imported or imported['sha256']!=receipt.get('imported_clean_sha256'):
        raise ValueError('清底图已改变，暂不能编辑旧成品。')
    clean_path=service.workspace_path(root,receipt['clean_preview_rel'])
    archive_path,prior_archive=load_layers(root,dst,receipt,original.shape[:2])
    if prior_archive is None:raise ValueError('找不到当前成品的独立译字层。')
    paths.update({archive_path:receipt['direct_layers_sha256'],dst:receipt['output_sha256'],
                  receipt_path:service.sha(receipt_path),record_path:service.sha(record_path),
                  clean_path:receipt['clean_preview_sha256'],imported['path']:imported['sha256'],
                  imported['marker']:imported['marker_sha256']})
    _check(paths)
    if stopped():return None
    plate=read(clean_path)
    full=clean._full_sheet_donor(registered)
    excluded=set(receipt.get('excluded_regions',[]))
    reset_frame=changes.pop('reset_frame',False)
    if key in excluded:raise ValueError('当前框已排除，请先恢复它的回贴。')
    edits=record['edits']
    # The source detector may produce redundant boxes. Appearance changes
    # target the canonical translated layer; an explicit donor redraw is
    # still allowed on the original independent rectangle.
    alias_map=prior_archive.get('aliases',{})
    if reset_frame and (alias_map.get(key,key)!=key or key not in prior_archive['layers']):
        raise UnplacedInk('当前框没有独立译字层，请先独立取字，再初始化本框。')
    if 'donor' not in changes and 'ink_style_members' not in changes:
        key=alias_map.get(key,key)
        if changes.get('ink_batch_updates'):
            normalized={}
            for ident,patch in changes['ink_batch_updates'].items():
                owner=alias_map.get(ident,ident)
                if owner in normalized and normalized[owner]!=patch:
                    raise ValueError('同一译字组包含不同样式，请统一后再应用。')
                normalized[owner]=patch
            changes=dict(changes,ink_batch_updates=normalized)
    found=next((e for e in edits if e['id']==key),None)
    if found is None:raise ValueError('找不到要调整的译字框。')
    if found.get('donor_only') and 'donor' in changes:raise ValueError('纯译字范围不能改作清底框；请删除后重新选取。')
    batch_updates=changes.get('ink_batch_updates')
    if batch_updates is not None:
        by_id={e['id']:e for e in edits}
        if any(k not in by_id or k in excluded or by_id[k].get('whole_area') or by_id[k].get('no_paste') for k in batch_updates):
            raise ValueError('多选包含不可编辑或已排除的框，未修改任何成品。')
        if not set(batch_updates)<=set(prior_archive['layers']):
            raise UnplacedInk('多选包含没有独立译字层的框，未修改任何成品。')
    requested_members=changes.get('ink_style_members')
    if requested_members is not None:
        available={e['id'] for e in edits}
        if (not set(requested_members)<=available or key not in requested_members
                or any(next(e for e in edits if e['id']==member).get('whole_area')
                       for member in requested_members)):
            raise ValueError('样式组合框与当前页面不符。')
    from .roundtrip_resampling import entry_revision
    resampling={e['id']:entry_revision(e) for e in receipt['regions']}
    placements={}
    for entry in receipt['regions']:
        offset=clean.validated_paste_offset(entry.get('paste_offset',[0,0]))
        scale=clean.validated_paste_scale(entry.get('paste_scale',100))
        if offset!=(0,0) or scale!=100:
            placements[entry['id']]=(offset,scale,entry.get('paste_anchor_xy'))
    if reset_frame:
        # Legacy page-space brush actions acquire their original layer poses
        # before a reset, just as when the user moves a letter.
        if receipt.get('result_brush'):
            from .roundtrip_translation_brush import capture_result_poses
            capture_result_poses(receipt['result_brush'],prior_archive['layers'],receipt['regions'])
            record['result_brush']=copy.deepcopy(receipt['result_brush'])
        # Clear only this frame's saved pose and raised stacking state. Keep
        # every other layer's pose, user painting and original-art restores.
        placements.pop(key,None)
        receipt['free_layer_order']=[ident for ident in receipt.get('free_layer_order',[]) if ident!=key]
        changes=dict(ink_face='original',ink_fill='auto',ink_palette={},
                     white_outline_px=None,ink_hollow_lock=False,ink_style_sync=False,connected_backing=None,connected_backing_px=None,
                     paste_offset=[0,0],paste_scale=100)

    def project(rows):
        rows=copy.deepcopy(rows)
        by_id={e['id']:e for e in rows}
        for ident in excluded:by_id.setdefault(ident,{'id':ident})['direct_excluded']=True
        for ident,(offset,scale,_) in placements.items():
            if ident in by_id:
                by_id[ident].update(paste_offset=list(offset),paste_scale=scale)
        p=prepare(plate,full,meta['regions'],list(by_id.values()),source=original,prior_aliases=prior_archive.get('aliases',{}))
        from . import roundtrip_translation_brush as brush
        brush.apply(p,brush.from_record(record,registered,original.shape[1],original.shape[0]))
        frame,_,entries,_=render(original,p)
        # Existing user moves survive. Recompose the archive in its stacking
        # order instead of checking it as a row of mutually exclusive patches.
        missing=set(placements)-{e['id'] for e in entries}
        if missing:raise ValueError('新选区会移走已手动摆放的整层，请缩小选区或先还原该层的位置。')
        for entry in entries:
            if entry['id'] in placements:
                offset,scale,anchor=placements[entry['id']]
                entry.update(paste_offset=list(offset),paste_scale=scale)
                if resampling.get(entry['id']):entry['resample_revision']=resampling[entry['id']]
                if anchor is not None:entry['paste_anchor_xy']=anchor
        _,owners,allocation=_allocate_direct_locks(p,coverage,meta['regions'])
        archive=from_page(p,owners,allocation,donor,meta['regions'],by_id,entries)
        from .roundtrip_free_layers import compose
        frame,rendered=compose(plate,archive['layers'],entries,receipt.get('free_layer_order',[]),
                               receipt.get(HISTORY,[]),original,result_brush=receipt.get('result_brush'))
        for entry in entries:
            if entry['id'] in rendered:
                entry['layout_xyxy'],entry['donor_ink_pixels']=rendered[entry['id']]
        return frame,entries,archive,p

    # The archived result is the authority for any original-art restores.
    # Other pixels must still produce the same old result before we replace
    # its ownership records and render the new appearance.
    prior=read(dst)
    if prior.shape!=plate.shape:raise ValueError('成品尺寸与清底图不符。')
    restored=np.zeros(plate.shape[:2],bool)
    for action in receipt.get(HISTORY,[]):
        _,_,sl,mask=_selection(original,action['shape'])
        restored[sl]|=mask
    if service.sha(dst)!=receipt["output_sha256"]:
        raise ValueError("成品已在外部修改；未覆盖原成品。")
    group_members=set(changes.pop('ink_style_members',[]))
    batch_updates=changes.pop('ink_batch_updates',None)
    # A contrast preset is a pure image-layer style, not a new detection.
    # Its activation and removal must never re-extract other owners.
    before_contrast=found.get('ink_palette',{}).get('contrast') in ('adaptive','block','dark_white')
    after_contrast=changes.get('ink_palette',found.get('ink_palette',{})).get('contrast') in ('adaptive','block','dark_white')
    contrast_only=reset_frame or bool(batch_updates) or ('connected_backing' in changes and not group_members) or ((before_contrast or after_contrast) and set(changes)<={'ink_fill','ink_face','white_outline_px','ink_palette','ink_hollow_lock','connected_backing','connected_backing_px'} and not group_members)
    if 'donor' in changes:
        found.pop('split_ink_mask',None)
    found.update(changes)
    if batch_updates:
        for member in edits:
            if member['id'] in batch_updates:member.update(copy.deepcopy(batch_updates[member['id']]))
    if group_members:
        for member in edits:
            if member['id'] in group_members:
                member.update(ink_style_group=found.get('ink_style_group'),
                              ink_style_sync=bool(found.get('ink_style_sync')))
                for field in ('ink_fill','ink_face','white_outline_px','ink_palette','ink_hollow_lock','connected_backing','connected_backing_px'):
                    if field in changes:member[field]=copy.deepcopy(changes[field])
    synced_group = found.get('ink_style_group') if found.get('ink_style_sync') else None
    style_changes={k:copy.deepcopy(v) for k,v in changes.items()
                   if k in {"ink_fill","ink_face","white_outline_px","ink_palette","ink_hollow_lock","connected_backing","connected_backing_px"}}
    if synced_group and style_changes and not batch_updates:
        for member in edits:
            if member.get("ink_style_group") == synced_group and member.get("ink_style_sync"):
                member.update(copy.deepcopy(style_changes))
    frame,entries,archive,prepared=project(edits)
    if key not in archive['layers']:
        raise UnplacedInk('新蓝框未选中可见译字；成品未改。')
    changed_ids=set(batch_updates) if batch_updates else group_members or ({e["id"] for e in edits if synced_group and style_changes and
                                   e.get("ink_style_group")==synced_group and e.get("ink_style_sync")} | {key})
    if contrast_only:
        # Full-sheet analysis can round/re-match other antialiasing while
        # resolving a selected style. The saved per-layer archive is the
        # authority; replace only the explicitly selected layer(s), never
        # publish newly computed neighbors.
        from .roundtrip_layer_archive import same_core
        proposed={r['id']:r for r in entries}
        old_entries={r['id']:r for r in receipt['regions']}
        if not changed_ids <= set(prior_archive['layers']) or not changed_ids <= set(archive['layers']):
            raise UnplacedInk('当前选框没有独立译字层，不能执行清晰强化。')
        for ident in changed_ids:
            if not reset_frame and not same_core(prior_archive.get('base',{}).get(ident),archive.get('base',{}).get(ident)):
                raise ValueError('清晰强化会改变选框的原译字笔画，已保留旧成品；请重新选取完整译字。')
        combined=dict(prior_archive)
        combined['layers']=dict(prior_archive['layers'])
        combined['strokes']=dict(prior_archive.get('strokes',{}))
        if reset_frame:
            combined['base']=dict(prior_archive.get('base',{}))
            combined['fill_owners']=dict(prior_archive.get('fill_owners',{}))
        for ident in changed_ids:
            combined['layers'][ident]=archive['layers'][ident]
            if reset_frame:
                for field in ('base','fill_owners'):
                    if ident in archive.get(field,{}):combined[field][ident]=archive[field][ident]
                    else:combined[field].pop(ident,None)
            if ident in archive.get('strokes',{}):combined['strokes'][ident]=archive['strokes'][ident]
            else:combined['strokes'].pop(ident,None)
        entries=[copy.deepcopy(proposed[r['id']] if r['id'] in changed_ids else r)
                 for r in receipt['regions']]
        if reset_frame:
            entry=next(e for e in entries if e['id']==key)
            entry.update(paste_offset=[0,0],paste_scale=100)
            entry.pop('paste_anchor_xy',None)
        archive=combined
        frame,rendered=compose(plate,archive['layers'],entries,receipt.get('free_layer_order',[]),
                               receipt.get(HISTORY,[]),original,result_brush=receipt.get('result_brush'))
        # Retain the existing pixels anywhere no selected old/new layer can
        # contribute. This also preserves manual edits and old rounding.
        affected=np.zeros(prior.shape[:2],bool)
        from .roundtrip_free_layers import mark_placement
        current_entries={r['id']:r for r in entries}
        for ident in changed_ids:
            mark_placement(affected,prior_archive['layers'][ident],old_entries[ident])
            mark_placement(affected,archive['layers'][ident],current_entries[ident])
        frame[~affected]=prior[~affected]
        for entry in entries:
            if entry['id'] in changed_ids and entry['id'] in rendered:
                entry['layout_xyxy'],entry['donor_ink_pixels']=rendered[entry['id']]
    if not reset_frame and not receipt.get('free_layer_order'):frame[restored]=prior[restored]
    receipt.update(regions=entries,lettering_ownership=prepared["inference"]["ownership"], lettering_style_revision=clean.LETTERING_STYLE_REVISION,
                   duplicate_caption_layers=archive['aliases'],
                   excluded_regions=prepared['direct_excluded'],
                   translation_brush_pixels=prepared.get('translation_brush_pixels',0),
                   translation_brush_paint_pixels=prepared.get('translation_brush_paint_pixels',0))
    review_by_id={e["id"]:e for e in edits}
    for scope in receipt.get("review_scopes",[]):
        if scope["id"] in changed_ids:
            saved=review_by_id[scope["id"]]
            scope.update({field:saved[field] for field in (batch_updates[scope['id']] if batch_updates else changes) if field in saved})
    state=dict(root=root,dst=dst,receipt_path=receipt_path,record_path=record_path,paths=paths)
    if _commit(state,frame,receipt,record,stopped,archive=archive) is None:return None
    entry=next(e for e in entries if e['id']==key)
    wanted_fill=found.get('ink_fill') in ('white','solid_white')
    fill_unavailable=wanted_fill and not entry.get('white_fill_pixels',0)
    batch_unavailable=[r['id'] for r in entries if batch_updates and r['id'] in batch_updates and review_by_id[r['id']].get('ink_fill') in ('white','solid_white') and not r.get('white_fill_pixels',0)]
    prior_layer=prior_archive['layers'].get(key)
    new_layer=archive['layers'][key]
    from .roundtrip_layer_archive import same_core
    return dict(edit=found,group_edits=[copy.deepcopy(e) for e in edits if e['id'] in changed_ids],
                entry=entry,direct=True,redirected_from=None,
                inserted=prior_layer is None,white_fill_unavailable=fill_unavailable,
                full_sheet_scope=True,scope_rebound=not same_core(prior_layer,new_layer),
                batch_count=len(batch_updates or {}),batch_fill_unavailable=batch_unavailable,
                frame_reset=reset_frame,result_brush=record.get('result_brush'))


def apply_scope(src,ret,registered,meta,root,output,key,changes,*,stopped=lambda:False):
    """Lift only one replacement from the existing clear plate, not a new paste."""
    from .roundtrip_geometry import validate
    from .roundtrip_ink_fill import validated_ink_fill
    changes=dict(changes)
    if 'reset_frame' in changes:
        if changes != {'reset_frame':True}:
            raise ValueError('初始化仅允许操作一个独立译字框。')
        existing=_document(service.workspace_sidecar(root,Path(output)))
        if not existing.get('full_sheet_lettering'):
            raise ValueError('旧成品缺少独立译字层，请先整页直接回贴。')
        result=_apply_full_sheet_scope(src,ret,registered,meta,root,output,key,changes,stopped=stopped)
        if result is NotImplemented:raise ValueError('当前成品没有独立字层，未改成品。')
        return result
    allowed={'donor','ink_fill','white_outline_px','allow_donor_extension','ink_face','ink_palette',
             'ink_style_group','ink_style_sync','ink_style_members','ink_hollow_lock','connected_backing','connected_backing_px','ink_batch_updates'}
    if not changes or set(changes)-allowed:
        raise ValueError('此操作只允许更新选框取字范围、字内填色或白边。')
    if 'donor' in changes:
        changes['donor']=validate(changes['donor'],meta['width'],meta['height'])
    if 'ink_fill' in changes:validated_ink_fill(changes['ink_fill'])
    if 'ink_hollow_lock' in changes and type(changes['ink_hollow_lock']) is not bool:
        raise ValueError('无效的透底设置。')
    if 'connected_backing' in changes and changes['connected_backing'] is not None and type(changes['connected_backing']) is not bool:
        raise ValueError('无效的连片白底设置。')
    if 'connected_backing_px' in changes:
        width=changes['connected_backing_px']
        if width is not None and (type(width) is not int or not 0<=width<=16):raise ValueError('连片白底膨胀须为自动或 0–16 像素。')
    if 'ink_palette' in changes:
        from .roundtrip_ink_palette import validated_palette
        changes['ink_palette']=validated_palette(changes['ink_palette'])
    if 'ink_face' in changes and changes['ink_face'] not in ('original','white','white_rim'):
        raise ValueError('无效的字身颜色设置。')
    if 'white_outline_px' in changes:
        width=changes['white_outline_px']
        if width is not None and (type(width) is not int or not 0<=width<=16):raise ValueError('白边须为自动或 0–16 像素。')
    if 'allow_donor_extension' in changes and (type(changes['allow_donor_extension']) is not bool or 'donor' not in changes):
        raise ValueError('越界补取必须明确指定新取字范围。')
    if 'ink_style_group' in changes and not re.fullmatch('[0-9a-f]{32}',str(changes['ink_style_group'])):
        raise ValueError('样式组编号无效。')
    if 'ink_style_sync' in changes and type(changes['ink_style_sync']) is not bool:
        raise ValueError('样式同步开关无效。')
    if 'ink_style_members' in changes:
        members=changes['ink_style_members']
        if (not isinstance(members,list) or not 2<=len(members)<=16
                or any(not isinstance(member,str) or not member for member in members)
                or len(set(members))!=len(members)
                or changes.get('ink_style_group') is None or changes.get('ink_style_sync') is not True):
            raise ValueError('样式组合框编号无效。')
    if 'ink_batch_updates' in changes:
        from .roundtrip_ink_palette import validated_palette
        updates=changes['ink_batch_updates']
        style_fields={'ink_fill','ink_face','white_outline_px','ink_palette','ink_hollow_lock','connected_backing','connected_backing_px'}
        if (set(changes)!={'ink_batch_updates'} or not isinstance(updates,dict)
                or not 1<=len(updates)<=500 or key not in updates):
            raise ValueError('多框修图仅允许一次提交本页独立字层样式。')
        for member,patch in updates.items():
            if not isinstance(member,str) or not member or not isinstance(patch,dict) or not patch or set(patch)-style_fields:
                raise ValueError('多框修图选区或样式无效。')
            if 'ink_fill' in patch:validated_ink_fill(patch['ink_fill'])
            if 'ink_hollow_lock' in patch and type(patch['ink_hollow_lock']) is not bool:raise ValueError('无效的透底设置。')
            if 'connected_backing' in patch and patch['connected_backing'] is not None and type(patch['connected_backing']) is not bool:raise ValueError('无效的连片白底设置。')
            if 'connected_backing_px' in patch:
                width=patch['connected_backing_px']
                if width is not None and (type(width) is not int or not 0<=width<=16):raise ValueError('连片白底膨胀须为自动或 0–16 像素。')
            if 'ink_palette' in patch:patch['ink_palette']=validated_palette(patch['ink_palette'])
            if 'ink_face' in patch and patch['ink_face'] not in ('original','white','white_rim'):raise ValueError('无效的字身颜色设置。')
            if 'white_outline_px' in patch:
                width=patch['white_outline_px']
                if width is not None and (type(width) is not int or not 0<=width<=16):raise ValueError('白边须为自动或 0–16 像素。')
        existing=_document(service.workspace_sidecar(root,Path(output)))
        if not existing.get('full_sheet_lettering'):
            raise ValueError('当前旧成品没有整页独立译字层；请先直接回贴整页，再执行多框修图。')
        result=_apply_full_sheet_scope(src,ret,registered,meta,root,output,key,changes,stopped=stopped)
        if result is NotImplemented:raise ValueError('当前成品没有独立字层，未改成品。')
        return result
    existing=_document(service.workspace_sidecar(root,Path(output)))
    if changes.get('ink_palette',{}).get('contrast')=='dark_white' and not existing.get('full_sheet_lettering'):
        raise ValueError('深底白字强化需要整页独立译字层，请先直接回贴整页。')
    style_fields={'ink_fill','ink_face','white_outline_px','ink_palette','ink_hollow_lock','connected_backing','connected_backing_px'}
    group_update=bool({'ink_style_group','ink_style_sync','ink_style_members'}&set(changes))
    if existing.get('full_sheet_lettering') and (
            'donor' in changes or existing.get('free_layer_order') or set(changes)<=style_fields or group_update):
        result=_apply_full_sheet_scope(src,ret,registered,meta,root,output,key,changes,stopped=stopped)
        if result is not NotImplemented:return result
    new_entry=False
    try:
        old=open_edit(src,ret,registered,meta,root,output,key,stopped=stopped)
        if old is None:return None
    except UnplacedInk:
        if changes.get('allow_donor_extension') is not True:raise
        old=None
        new_entry=True
    requested_key=key
    appearance_fill=(set(changes)<= {'ink_fill','ink_face','white_outline_px','ink_palette','ink_hollow_lock','connected_backing','connected_backing_px'} and 'ink_fill' in changes)
    if old is not None and old.get('selected_alias'):
        if set(changes)-{'ink_fill','ink_face','white_outline_px','ink_palette','ink_hollow_lock','connected_backing','connected_backing_px'}:
            raise ValueError('当前框和另一框共用同一组译字；请选独立图层的紫框调整取字。')
        key=old['key']
    styles=set(changes)<= {'ink_fill','ink_face','white_outline_px','ink_palette','ink_hollow_lock','connected_backing','connected_backing_px'}
    followers=[]
    if old is not None and styles and old.get('direct'):
        saved_edit=next((item for item in old.get('record',{}).get('edits',[])
                         if item.get('id')==requested_key),{})
        group=saved_edit.get('ink_style_group') if saved_edit.get('ink_style_sync') else None
        if group:
            followers=[item['id'] for item in old['record']['edits']
                       if item.get('ink_style_group')==group and item['id']!=requested_key]
        aliases=old.get('live_scope_aliases',old.get('scope_aliases',{}))
        key=aliases.get(key,key)
        by_region={r['id']:r for r in meta['regions']}
        if by_region.get(key,{}).get('export_kind')=='tight_sfx':
            followers.extend(f for f,o in aliases.items() if o==key
                             and by_region.get(f,{}).get('export_kind')=='tight_sfx')
        followers=list(dict.fromkeys(f for f in followers if f!=key))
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
    if (new.get('direct') and (changes.get('white_outline_px') or 0)>0
            and not new.get('white_outline_pixels',0)):
        raise ValueError('这个字层没有可绘制的描边像素，原成品未改。')
    if old is not None and new['paths']!=old['paths']:raise ValueError('更新期间成品已变化，请重试。')
    absorbed=[]
    if old is not None and new.get('direct') and set(changes)<= {'ink_fill','ink_face','white_outline_px','ink_palette','ink_hollow_lock','connected_backing','connected_backing_px'}:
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
    if new.get('anchor_xy') is not None:entry['paste_anchor_xy']=list(new['anchor_xy'])
    if 'ink_face' in changes:entry['ink_face']=changes['ink_face']
    if 'ink_palette' in changes:entry['ink_palette']=changes['ink_palette']
    if 'white_outline_px' in changes or 'ink_palette' in changes:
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
    archive=baseline.get('layer_archive')
    if archive is not None and new.get('direct'):
        from .roundtrip_layer_archive import with_edit
        archive=with_edit(archive,new,(item['key'] for item in absorbed))
    committed=_commit(baseline,frame,receipt,record,stopped,archive=archive)
    if committed is None:return None
    return dict(edit=edit,entry=entry,direct=bool(baseline.get('direct')),inserted=new_entry,
                redirected_from=requested_key if requested_key!=key else None,
                white_fill_unavailable=key in receipt.get('white_fill_unavailable',[]))
