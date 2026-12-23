"""Page-local first direct-paste checkpoint and guarded, reversible restoration.

Only direct result artifacts and its review / generated clean preview can be
replaced. The original, registration, imported clean plate, export and detector
records are inputs and remain byte-for-byte unchanged.
"""
from __future__ import annotations

import copy
import hashlib
import json
import os
import shutil
import tempfile
from pathlib import Path

from . import roundtrip_service as service, roundtrip_workspace as ws
from . import roundtrip_imported_clean as imported_clean
from .roundtrip_layer_archive import archive_path

STORAGE = '.folirina-first-paste'
VERSION = 1


def output_path(root, source):
    return service.workspace_path(root, Path('03_回贴成品') / f'{Path(source).stem}-直接回贴.png')


def _digest(path):
    if path.is_symlink() or (path.exists() and not path.is_file()):
        raise ValueError('回贴恢复遇到非普通文件。')
    return service.sha(path) if path.is_file() else None


def _read(path):
    if path.is_symlink() or not path.is_file():
        raise ValueError('回贴恢复记录不存在或无效。')
    return json.loads(path.read_text(encoding='utf-8'))


def _targets(root, source):
    root, src, known = ws._page_identity(root, Path(source))
    result = output_path(root, src)
    paths = (result, service.workspace_sidecar(root, result), archive_path(root, result),
             service.workspace_path(root, Path('复核记录') / f'{src.stem}.json'),
             service.workspace_path(root, Path('07_清底预览') / f'{src.stem}-直接.png'))
    for path in paths:
        rel = path.relative_to(root)
        owners = ws._page_file_owners(rel)
        if ws.stem_key(src) not in owners or (owners & known) - {ws.stem_key(src)}:
            raise ValueError(f'回贴文件名与其他页冲突：{path.name}')
        if path.is_symlink() or (path.exists() and not path.is_file()):
            raise ValueError('回贴恢复遇到非普通文件。')
    return root, src, paths


def first_for_state(state):
    """Is the pending direct paste the first for this actual input revision?

    Do not bless a pre-feature existing result as a first snapshot. A result
    with known different return/aligned/clean/export input hashes is a *new*
    revision, even if it uses the same output filename.
    """
    root=state['root'];source=state['source'];registered=state['registered']
    output=output_path(root,source)
    if not output.exists():return True
    try:prior=_read(service.workspace_sidecar(root,output))
    except (ValueError,OSError):return False
    if not prior.get('skipped_region_checks'):return False
    now={'source_sha256':state['files'][source],'return_sha256':registered['return_sha256'],
         'aligned_sha256':registered['aligned_sha256'],'imported_clean_sha256':state.get('imported_clean_sha256'),
         'export_sha256':state['files'].get(service.workspace_path(root,Path('01_透明导出')/f'{source.stem}.png')),
         'export_manifest_sha256':state['files'].get(service.workspace_path(root,Path('01_透明导出')/f'{source.stem}.json'))}
    # Old receipts do not know the export hashes. Absence is unknown, not
    # proof that the old input revision changed.
    return any(k in prior and prior[k]!=v for k,v in now.items())


def _inputs(root, source, returned, registered):
    root, source, _ = _targets(root, source)
    returned = Path(returned)
    aligned = Path(registered['path'])
    export = service.workspace_path(root, Path('01_透明导出') / f'{source.stem}.png')
    manifest = service.workspace_path(root, Path('01_透明导出') / f'{source.stem}.json')
    plate_record = imported_clean.marker(root, source)
    plate = imported_clean.load(source, root)
    paths = {'source':source,'return':returned,'aligned':aligned,
             'export':export,'manifest':manifest,'imported_marker':plate_record}
    if plate:paths['imported_plate']=plate['path']
    values={}
    for key,path in paths.items():
        # Registration uses existing files but cannot authorize a writable
        # symlink. External legacy return files are read-only inputs.
        if path.is_symlink():raise ValueError('回贴恢复输入不能使用符号链接。')
        p=path.resolve()
        values[key]={'path':p.relative_to(root).as_posix() if p.is_relative_to(root) else str(p),
                     'sha256':_digest(p)}
    if (not values['source']['sha256'] or
            values['return']['sha256']!=registered['return_sha256'] or
            values['aligned']['sha256']!=registered['aligned_sha256']):
        raise ValueError('原图或回传图已变化，未恢复。')
    if not values['export']['sha256'] or not values['manifest']['sha256']:
        raise ValueError('缺少原检测/透明导出清单，不能安全恢复首次回贴。')
    meta=_read(manifest)
    if meta.get('source_sha256')!=values['source']['sha256'] or meta.get('export_sha256')!=values['export']['sha256']:
        raise ValueError('原检测/导出文件已变化，未恢复。')
    token=hashlib.sha256(json.dumps(values,ensure_ascii=False,sort_keys=True).encode()).hexdigest()
    return values,token,paths


def _page_folder(root,source):
    key=hashlib.sha256(Path(source).name.encode('utf-8')).hexdigest()
    return service.workspace_path(root,Path(STORAGE)/key)


def has_undo(root,source):
    """Cheap UI hint only. Actual undo verifies every recorded witness."""
    try:
        folder=_page_folder(root,source)
        if not folder.is_dir():return False
        return any(p.is_dir() and not p.is_symlink() and (p/'undo'/'record.json').is_file()
                   for p in folder.iterdir())
    except (OSError,ValueError):return False


def has_initial(root,source):
    """Cheap UI hint; a checkpoint for an older input revision is not used."""
    try:
        folder=_page_folder(root,source)
        return folder.is_dir() and any(p.is_dir() and not p.is_symlink() and (p/'initial'/'record.json').is_file()
                                       for p in folder.iterdir())
    except (OSError,ValueError):return False


def _slot(root,source,token,name):
    return service.workspace_path(root,_page_folder(root,source).relative_to(root)/token/name)


def _witness(root, targets):
    return {p.relative_to(root).as_posix():_digest(p) for p in targets}


def _write_snapshot(slot,root,targets,inputs,*,expected=None,staged_from=None):
    slot.mkdir(parents=True,exist_ok=False)
    records={}
    for target in targets:
        rel=target.relative_to(root).as_posix()
        source=target if staged_from is None else staged_from/rel
        digest=_digest(source)
        records[rel]=digest
        if digest is not None:
            dest=slot/'files'/rel
            dest.parent.mkdir(parents=True,exist_ok=True)
            shutil.copyfile(source,dest)
            if _digest(dest)!=digest or _digest(source)!=digest:
                raise ValueError('回贴文件备份期间发生变化。')
    service.save_document(slot/'record.json',dict(version=VERSION,inputs=inputs,
                                                files=records,expected=expected))
    return records


def _load_snapshot(slot,root,targets,inputs):
    record=_read(slot/'record.json')
    keys={p.relative_to(root).as_posix() for p in targets}
    if (not isinstance(record,dict) or record.get('version')!=VERSION or
            record.get('inputs')!=inputs or not isinstance(record.get('files'),dict)
            or set(record['files'])!=keys):
        raise ValueError('回贴恢复备份与本页当前输入不匹配。')
    for rel,digest in record['files'].items():
        wanted=slot/'files'/rel
        if any(p.is_symlink() for p in (wanted,*wanted.parents) if p==slot or p.is_relative_to(slot)):
            raise ValueError('回贴恢复备份不能使用符号链接。')
        if _digest(wanted)!=digest:
            raise ValueError('首次回贴备份已损坏，未覆盖成品。')
    return record


def _verify_first_receipt(root,targets):
    image,receipt,layers,review,preview=targets
    rec=_read(receipt);doc=_read(review)
    if (not rec.get('skipped_region_checks') or
            rec.get('output_sha256')!=_digest(image) or not _digest(image) or
            doc.get('direct_output_rel')!=image.relative_to(root).as_posix() or
            doc.get('direct_output_sha256')!=rec.get('output_sha256') or
            rec.get('direct_layers_sha256')!=_digest(layers)):
        raise ValueError('首次回贴成品或复核记录没有完整保存。')
    if rec.get('clean_preview_rel')==preview.relative_to(root).as_posix() and (
            rec.get('clean_preview_sha256')!=_digest(preview) or not _digest(preview)):
        raise ValueError('首次回贴清底预览缺失。')


def capture_initial(root,source,returned,registered):
    """Called once, after the first actual direct output and review commit."""
    root,source,targets=_targets(root,source)
    inputs,token,_=_inputs(root,source,returned,registered)
    slot=_slot(root,source,token,'initial')
    if slot.exists():return False
    _verify_first_receipt(root,targets)
    slot.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='.initial-',dir=slot.parent) as tm:
        stage=Path(tm)/'snapshot'
        files=_write_snapshot(stage,root,targets,inputs)
        if _inputs(root,source,returned,registered)[0]!=inputs or _witness(root,targets)!=files:
            raise ValueError('首次回贴文件已变化，未建立恢复点。')
        # Never overwrite a checkpoint already captured by another operation.
        if slot.exists():return False
        stage.rename(slot)
    return True


def _stage_legacy(root,source,returned,registered,inputs,paths,stage,*,stopped):
    """Re-render from the immutable original export in an isolated workspace.

    This is an explicitly labelled approximation for pre-feature projects,
    not a claim that an unavailable historic image was recovered.
    """
    from . import roundtrip_clean_preview as clean_preview
    from . import roundtrip_detect_clean as detected
    from .roundtrip_restore import RestoreState
    for name in ('00_原图',ws.IMAGE_DIR,ws.RECORD_DIR):
        (stage/name).mkdir(parents=True,exist_ok=True)
    service.save_document(stage/ws.MARKER,dict(format=ws.FORMAT,schema_version=1,pages=[source.name]))
    staged={}
    for key,path in paths.items():
        if not inputs[key]['sha256']:continue
        p=Path(path).resolve()
        rel=p.relative_to(root) if p.is_relative_to(root) else Path(ws.IMAGE_DIR)/'02_导入回传'/p.name
        dst=service.workspace_path(stage,rel)
        dst.parent.mkdir(parents=True,exist_ok=True)
        shutil.copyfile(p,dst)
        if _digest(dst)!=inputs[key]['sha256']:raise ValueError('输入复制期间发生变化。')
        staged[key]=dst
    # Initial detection/clean-up is read-only. Preserve any verified current
    # detection clean record as an input (no subsequent direct-preview fixes).
    for p in detected.paths(root,source):
        if p.is_file():
            if p.is_symlink():raise ValueError('检测清底不能使用符号链接。')
            dst=service.workspace_path(stage,p.relative_to(root))
            dst.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(p,dst)
            if _digest(dst)!=_digest(p):raise ValueError('检测清底复制时发生变化。')
    meta=_read(staged['manifest'])
    edits=RestoreState.edit_rows(meta)
    for edit in edits:edit['kind']='layered_ink'
    reg=copy.deepcopy(registered);reg['path']=staged['aligned']
    state=clean_preview.prepare(staged['source'],staged['return'],reg,meta,edits,stage,direct=True,stopped=stopped)
    if state is None or stopped():return False
    result=clean_preview.finish(state,stopped=stopped)
    if result is None or stopped():return False
    ret=Path(returned).resolve()
    field={'return_rel':ret.relative_to(root).as_posix()} if ret.is_relative_to(root) else {'return_path':str(ret)}
    record=dict(source_sha256=inputs['source']['sha256'],**field,
                aligned_sha256=registered['aligned_sha256'],return_sha256=registered['return_sha256'],
                metrics=registered['metrics'],edits=edits,regions=meta['regions'],
                direct_unchecked=True,direct_excluded=[],
                direct_return=False,export_revision=meta.get('export_revision'),
                direct_output_rel=result.relative_to(stage).as_posix(),direct_output_sha256=service.sha(result))
    review=service.workspace_path(stage,Path('复核记录')/f'{source.stem}.json')
    service.save_document(review,record)
    return True


def _publish(root,source,targets,snapshot,expected,check,include_sfx,*,stopped,require_result):
    """Stage copies, verify old revision and publish with rollback on failure."""
    from .roundtrip_restore import RestoreState
    with tempfile.TemporaryDirectory(prefix='.first-paste-',dir=root) as tmp:
        stage=Path(tmp)
        fresh=[];backups=[]
        for index,target in enumerate(targets):
            rel=target.relative_to(root).as_posix()
            prior=target if expected[rel] is not None else None
            backup=stage/f'old-{index}'
            if prior is not None:
                shutil.copyfile(prior,backup)
                if _digest(backup)!=expected[rel]:raise ValueError('旧回贴备份发生变化。')
            backups.append(backup if prior is not None else None)
            source_file=snapshot/'files'/rel
            new=stage/f'new-{index}'
            record=_read(snapshot/'record.json')['files']
            if source_file.is_file():shutil.copyfile(source_file,new)
            if _digest(new)!=record[rel]:raise ValueError('恢复点复制期间发生变化。')
            fresh.append(new if new.is_file() else None)
        check()
        if _witness(root,targets)!=expected:
            raise ValueError('本页已有更新，恢复不会覆盖新修改。')
        if stopped():return None
        moved=[]
        try:
            for index,(target,new) in enumerate(zip(targets,fresh)):
                target.parent.mkdir(parents=True,exist_ok=True)
                if new is None:target.unlink(missing_ok=True)
                else:os.replace(new,target)
                moved.append(index)
            row={'source':source,'edits':[],'message':'待检测'}
            status=RestoreState(root,include_sfx).restore_page(source.stem,row)
            if status=='invalid' or not row.get('registered') or (require_result and not row.get('direct_output')):
                raise ValueError('恢复后的回贴记录不能重新打开，旧成品保留。')
            return row
        except BaseException:
            for index in reversed(moved):
                target=targets[index];backup=backups[index]
                if backup is None:target.unlink(missing_ok=True)
                else:os.replace(backup,target)
            raise


def restore(root,source,returned,registered,include_sfx=True,*,stopped=lambda:False):
    root,source,targets=_targets(root,source)
    inputs,token,paths=_inputs(root,source,returned,registered)
    check=lambda: _check_inputs(root,source,returned,registered,inputs)
    initial=_slot(root,source,token,'initial')
    undo=_slot(root,source,token,'undo')
    undo.parent.mkdir(parents=True,exist_ok=True)
    expected=_witness(root,targets)
    if not expected[targets[0].relative_to(root).as_posix()]:
        raise ValueError('本页还没有直接回贴成品。')
    with tempfile.TemporaryDirectory(prefix='.restore-',dir=undo.parent) as tmp:
        tmp=Path(tmp)
        if initial.exists():
            record=_load_snapshot(initial,root,targets,inputs)
            snapshot=initial;method='initial'
        else:
            staged=tmp/'workspace';staged.mkdir()
            if not _stage_legacy(root,source,returned,registered,inputs,paths,staged,stopped=stopped):return None
            snapshot=tmp/'rebuilt'
            _write_snapshot(snapshot,root,targets,inputs,staged_from=staged)
            record=_load_snapshot(snapshot,root,targets,inputs);method='rebuilt'
        if stopped():return None
        if expected==record['files']:
            return {'method':method,'unchanged':True}
        backup=tmp/'undo'
        files=_write_snapshot(backup,root,targets,inputs,expected=record['files'])
        if files!=expected:raise ValueError('备份时本页已有新修改，未恢复。')
        # Make undo durable BEFORE touching the real output. Preserve the old
        # undo slot if the restore fails before commit.
        former=tmp/'former'
        if undo.exists():undo.rename(former)
        try:
            backup.rename(undo)
            row=_publish(root,source,targets,snapshot,expected,check,include_sfx,
                         stopped=stopped,require_result=True)
            if row is None:
                undo.rename(backup)
                if former.exists():former.rename(undo)
                return None
        except BaseException:
            if undo.exists():undo.rename(backup)
            if former.exists():former.rename(undo)
            raise
        return {'method':method,'row':row}


def _check_inputs(root,source,returned,registered,inputs):
    if _inputs(root,source,returned,registered)[0]!=inputs:
        raise ValueError('本页输入已变化，未恢复。')


def undo_restore(root,source,returned,registered,include_sfx=True,*,stopped=lambda:False):
    root,source,targets=_targets(root,source)
    inputs,token,_=_inputs(root,source,returned,registered)
    undo=_slot(root,source,token,'undo')
    rec=_load_snapshot(undo,root,targets,inputs)
    expected=rec.get('expected')
    if not isinstance(expected,dict) or expected!=_witness(root,targets):
        raise ValueError('恢复后本页已有新修改，撤销不会覆盖它们。')
    check=lambda: _check_inputs(root,source,returned,registered,inputs)
    row=_publish(root,source,targets,undo,expected,check,include_sfx,
                 stopped=stopped,require_result=False)
    if row is None:return None
    # Retain the previous-state copy as an inactive recovery receipt. Failure
    # to rename does not make it reusable: expected hashes no longer match.
    try:undo.rename(undo.with_name('undone-'+os.urandom(8).hex()))
    except OSError:pass
    return {'method':'undo','row':row}
