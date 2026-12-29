"""R18: combine confirmed R17 candidates in an isolated Koharu 0.106.0 project.
Native export numbers are project-order based (commands/export.rs). No GUI automation.
Acceptance is all-or-nothing; only candidate folders, never publish to workspace.
"""
from __future__ import annotations
import json, shutil, sqlite3, uuid, tempfile
from pathlib import Path
from .structured_koharu_bridge import COMPATIBLE_KOHARU_VERSIONS, KOHARU_VERSION, SCHEMA, _json, _blake3, sha, accept_native_png

BATCH_SCHEMA='folirina-koharu-batch-1'

def _load_candidate(folder):
    folder=Path(folder).resolve(strict=True)
    req=json.loads((folder/'request.json').read_text(encoding='utf-8'))
    raw=(folder/'clean.png').read_bytes()
    if req.get('schema')!='folirina-koharu-exchange-1' or req.get('koharu_version') not in COMPATIBLE_KOHARU_VERSIONS or req.get('state')!='awaiting_native_export' or req.get('publication_authority') is not False or not req.get('review_required'):
        raise ValueError('仅接受 R17/R18 独立候选：'+str(folder))
    if sha(raw)!=req['clean_sha256'] or _blake3(raw)!=req['background_blake3']:
        raise ValueError('底图校验失败：'+str(folder))
    if not req.get('layers') or len(req['layers'])!=len(req['boxes']):raise ValueError('文字框缺失')
    # Bind manifest to the original generated single-page project, not an edited copy.
    with sqlite3.connect((folder/'candidate.khr').as_uri()+'?mode=ro',uri=True) as db:
        if db.execute('PRAGMA application_id').fetchone()!=(0x4B485255,) or db.execute('PRAGMA integrity_check').fetchone()!=('ok',):raise ValueError('原单页工程损坏')
        project=db.execute('SELECT id,version,pages FROM project').fetchall()
        if len(project)!=1 or project[0][0]!=req['project_id'] or project[0][1]!='1.3.0' or json.loads(project[0][2])!=[req['page_id']]:raise ValueError('原单页工程 ID 不一致')
        row=db.execute('SELECT page FROM pages WHERE id=?',(req['page_id'],)).fetchone()
        if not row:raise ValueError('原单页工程缺页')
        page=json.loads(row[0]);blob=db.execute('SELECT bytes FROM blobs WHERE hash=?',(req['background_blake3'],)).fetchone()
        if page['layers']!=req['layers'] or page['size']!={'width':req['width'],'height':req['height']} or page['background']['file']!=req['background_blake3'] or not blob or blob[0]!=raw:raise ValueError('单页请求与原工程不一致；请重新生成候选')
    return folder,req,raw

def prepare_batch(output, candidates):
    output=Path(output).resolve(); candidates=[Path(p).resolve(strict=True) for p in candidates]
    if not 2<=len(candidates)<=200:raise ValueError('批量工程需 2–200 个候选')
    if output.exists():raise FileExistsError(output)
    if len(set(candidates))!=len(candidates) or any(output.is_relative_to(p) for p in candidates):raise ValueError('候选重复或输出位于候选内部')
    # Source candidates and generated project are independent. No native project is read or modified.
    pid=str(uuid.uuid4()); page_ids=[]; entries=[]; digests=set()
    digits=max(3,len(str(len(candidates))))
    stage=Path(tempfile.mkdtemp(prefix='.koharu-batch-',dir=output.parent))
    try:
        with sqlite3.connect(stage/'batch.khr') as db:
            db.executescript(SCHEMA);db.execute('PRAGMA application_id='+str(0x4B485255))
            for i,path in enumerate(candidates,1):
                folder,r,raw=_load_candidate(path)
                if r['clean_sha256'] in digests:raise ValueError('相同底图重复出现，无法可靠区分导出页')
                digests.add(r['clean_sha256']); page_id=str(uuid.uuid4());page_ids.append(page_id)
                # Avoid duplicate layer IDs between candidate copies.
                layers=json.loads(_json(r['layers']))
                for layer in layers:layer['id']=str(uuid.uuid4())
                page={'id':page_id,'size':{'width':r['width'],'height':r['height']},'background':{'file':r['background_blake3'],'visible':True},'layers':layers}
                db.execute('INSERT INTO pages VALUES (?,?)',(page_id,_json(page)))
                db.execute('INSERT INTO blobs VALUES (?,?)',(r['background_blake3'],raw))
                name=f'{i:0{digits}d}'; sub=stage/'pages'/name;sub.mkdir(parents=True)
                request={**r,'project_id':pid,'page_id':page_id,'layers':layers}
                (sub/'request.json').write_text(_json(request),encoding='utf-8');(sub/'clean.png').write_bytes(raw)
                entries.append({'index':i,'name':folder.name,'page_id':page_id,'export':name+'.png','request_sha256':sha((sub/'request.json').read_bytes()),'clean_sha256':r['clean_sha256'],'size':[r['width'],r['height']]})
            db.execute('INSERT INTO project VALUES (?,?,?,?)',(pid,'1.3.0',_json(page_ids),'{}'))
            if db.execute('PRAGMA integrity_check').fetchone()!=('ok',):raise ValueError('工程完整性检查失败')
        manifest={'schema':BATCH_SCHEMA,'koharu_version':KOHARU_VERSION,'project_id':pid,'pages':entries,'project_sha256':sha((stage/'batch.khr').read_bytes()),'review_required':True,'publication_authority':False}
        (stage/'batch.json').write_text(_json(manifest),encoding='utf-8')
        if output.exists():raise FileExistsError(output)
        stage.rename(output);return manifest
    except BaseException:
        shutil.rmtree(stage,ignore_errors=True);raise

def accept_batch(folder, exports):
    folder=Path(folder).resolve(strict=True);exports=Path(exports).resolve(strict=True)
    manifest=json.loads((folder/'batch.json').read_text(encoding='utf-8'))
    if manifest.get('schema')!=BATCH_SCHEMA or manifest.get('koharu_version') not in COMPATIBLE_KOHARU_VERSIONS or manifest.get('publication_authority') is not False:raise ValueError('批量清单无效')
    if sha((folder/'batch.khr').read_bytes())!=manifest['project_sha256']:raise ValueError('原始批量工程已修改；请在 Koharu 中使用副本')
    pages=manifest['pages'];digits=max(3,len(str(len(pages))))
    if not 2<=len(pages)<=200 or [p['export'] for p in pages]!=[f'{i:0{digits}d}.png' for i in range(1,len(pages)+1)]:raise ValueError('页序清单无效')
    expected={p['export'] for p in pages};found={p.name for p in exports.iterdir() if p.suffix.lower()=='.png'}
    if expected!=found:raise ValueError('导出文件数量/命名不符：缺少 '+str(sorted(expected-found))+'；多出 '+str(sorted(found-expected)))
    if any((exports/n).is_symlink() or not (exports/n).is_file() for n in expected):raise ValueError('导出文件必须为普通 PNG')
    dest=folder/'accepted'
    if dest.exists():raise FileExistsError(dest)
    stage=Path(tempfile.mkdtemp(prefix='.accept-',dir=folder));receipts=[]
    try:
        for p in pages:
            key=Path(p['export']).stem;sub=folder/'pages'/key
            try:
                if sha((sub/'request.json').read_bytes())!=p['request_sha256'] or sha((sub/'clean.png').read_bytes())!=p['clean_sha256']:raise ValueError('候选输入已修改')
                r=json.loads((sub/'request.json').read_text(encoding='utf-8'))
                if r['project_id']!=manifest['project_id'] or r['page_id']!=p['page_id']:raise ValueError('工程页 ID 不一致')
                scratch=stage/key;scratch.mkdir();shutil.copyfile(sub/'clean.png',scratch/'clean.png');shutil.copyfile(sub/'request.json',scratch/'request.json')
                receipt=accept_native_png(scratch,exports/p['export']);receipts.append({'page':key,'name':p['name'],**receipt});(scratch/'clean.png').unlink();(scratch/'request.json').unlink()
                (scratch/'result.png').rename(stage/p['export']);(scratch/'receipt.json').rename(stage/(key+'.json'));scratch.rmdir()
            except Exception as e:raise ValueError(f"{p['export']} ({p['name']}) 验收失败：{e}") from e
        report={'schema':'folirina-koharu-batch-receipt-1','project_id':manifest['project_id'],'pages':receipts,'review_required':True,'publication_authority':False}
        (stage/'batch_receipt.json').write_text(_json(report),encoding='utf-8')
        if dest.exists():raise FileExistsError(dest)
        stage.rename(dest);return report
    except BaseException:
        shutil.rmtree(stage,ignore_errors=True);raise
