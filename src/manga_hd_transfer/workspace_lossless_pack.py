"""Whole-workspace, byte-metadata-preserving PNG optimization.

Unlike deleting cache files or hardlinking editable layers, this creates a NEW
fully materialized project with every original path still present. Only PNG
IDAT zlib streams are re-compressed; decompressed scanlines and every non-IDAT
chunk remain byte-identical.  SHA-256 pointers in recognized live project JSON
are rebased and audited. The original project is *never* touched.

No temporary files are published until the new workspace passes
mode-agnostic page-integrity and all-file verification. Requires sufficient temporary disk.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import stat
import struct
import tempfile
import zlib
import uuid
from datetime import datetime, timezone
from collections import defaultdict
from pathlib import Path
from typing import Callable

_SIGNATURE=b'\x89PNG\r\n\x1a\n'
_ALLOWED_HASH_JSON={
    'routing.json','region_status.json','regions.json','status.json',
    'smart_hybrid_status.json','smart_hybrid_regions.json',
}
_DIGEST_RE=re.compile(r'(?<![0-9a-fA-F])[0-9a-fA-F]{64}(?![0-9a-fA-F])')
_TEXT_SUFFIXES={'.json','.jsonl','.md','.txt','.yaml','.yml','.csv'}


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def png_idat_reencode(blob:bytes, levels:tuple[int,...]=(3,), *, max_raw:int=350_000_000) -> bytes | None:
    """Return a smaller PNG with exactly identical uncompressed IDAT data.

    No PNG filter, color-mode, alpha or ancillary chunk conversion occurs.
    Animated PNGs and malformed/non-consecutive IDATs are conservatively skipped.
    """
    if not blob.startswith(_SIGNATURE):return None
    pos=8; chunks=[]; data=[]; idat_indices=[]
    while pos<len(blob):
        if len(blob)-pos<12: return None
        start=pos
        size=struct.unpack('>I',blob[pos:pos+4])[0]
        pos += 8
        if size>len(blob)-pos-4: return None
        kind=blob[start+4:start+8]
        payload=blob[pos:pos+size]
        crc=struct.unpack('>I',blob[pos+size:pos+size+4])[0]
        if zlib.crc32(kind+payload)&0xffffffff!=crc:return None
        pos += size+4
        chunks.append((kind,blob[start:pos]))
        if kind in (b'acTL',b'fcTL',b'fdAT'):return None
        if kind==b'IDAT':
            idat_indices.append(len(chunks)-1)
            data.append(payload)
        if kind==b'IEND':
            if pos!=len(blob):return None
            break
    if not chunks or chunks[-1][0]!=b'IEND' or not idat_indices:return None
    if idat_indices != list(range(idat_indices[0],idat_indices[-1]+1)):return None
    joined=b''.join(data)
    # Bounded inflate prevents decompression bombs in untrusted inputs.
    inflater=zlib.decompressobj()
    raw=inflater.decompress(joined,max_raw+1)
    if len(raw)>max_raw or not inflater.eof or inflater.unused_data:
        return None
    raw+=inflater.flush()
    if len(raw)>max_raw:return None
    best=None
    for level in levels:
        comp=zlib.compress(raw,int(level))
        if best is None or len(comp)<len(best):best=comp
    assert best is not None
    first=idat_indices[0]
    csum=zlib.crc32(b'IDAT'+best)&0xffffffff
    idat=struct.pack('>I',len(best))+b'IDAT'+best+struct.pack('>I',csum)
    result=_SIGNATURE+b''.join((idat if i==first else b'') if i in idat_indices else entry for i,(_,entry) in enumerate(chunks))
    if len(result)>=len(blob):return None
    # Re-decode every candidate, not just trusting encoder output.
    checked=png_idat_raw(result,max_raw=max_raw)
    if checked!=raw:raise ValueError('candidate PNG scanline mismatch')
    return result


def png_idat_raw(blob:bytes, *, max_raw:int=350_000_000)->bytes:
    p=8; compressed=[]
    while p<len(blob):
        n=int.from_bytes(blob[p:p+4],'big');typ=blob[p+4:p+8]
        if typ==b'IDAT':compressed.append(blob[p+8:p+8+n])
        p+=12+n
    z=zlib.decompressobj();out=z.decompress(b''.join(compressed),max_raw+1)
    if len(out)>max_raw or not z.eof:raise ValueError('invalid PNG compressed stream')
    return out+z.flush()



def _sha256_file(path: Path) -> str:
    digest=hashlib.sha256()
    with path.open('rb') as fh:
        for chunk in iter(lambda:fh.read(2**20),b''):
            digest.update(chunk)
    return digest.hexdigest()


def _files(root:Path):
    for directory,dirs,names in os.walk(root,followlinks=False):
        cur=Path(directory)
        for d in dirs:
            if (cur/d).is_symlink():raise ValueError(f'symlink directory not allowed: {cur/d}')
        for name in sorted(names):
            p=cur/name
            if not p.is_file() or p.is_symlink():raise ValueError(f'non-regular file not allowed: {p}')
            yield p


def _check_overlap(source:Path,destination:Path):
    source=source.resolve(); destination=destination.resolve()
    if source==destination or source in destination.parents or destination in source.parents:
        raise ValueError('Source and destination must be independent non-nested folders')
    if destination.exists():raise FileExistsError(f'destination already exists: {destination}')
    if not source.is_dir():raise NotADirectoryError(source)


def _audit(root: Path, *, deep: bool = False) -> dict:
    """Read-only, mode-agnostic workspace audit, including MTU projects.

    This deliberately does NOT import the retired Smart Hybrid subsystem.  It
    inspects files regardless of which Folirina mode originally produced them.
    Pre-existing errors may be retained, but the optimized copy may not add any.
    """
    issues: list[str] = []
    pages = root / "output" / "pages"
    if not pages.is_dir():
        pages = root / "pages" if (root / "pages").is_dir() else root
    if (pages / "project.json").exists():
        candidates = [pages]
    elif pages == root and (root / ".folirina-project.json").exists():
        candidates = []
    else:
        candidates = sorted(
            p for p in pages.iterdir() if p.is_dir() and
            ((p / "project.json").exists() or (p / "final.png").exists())
        ) if pages.is_dir() else []
    checked = 0
    for page in candidates:
        checked += 1
        target_shape = None
        target = page / "target_original.png"
        if deep and target.is_file():
            import cv2
            img = cv2.imread(str(target), cv2.IMREAD_UNCHANGED)
            if img is None:
                issues.append(f"{page.relative_to(root)}:invalid target")
            else:
                target_shape = img.shape[:2]
        for name in ("final.png", "final_reviewed.png", "mtu_inpainted.png"):
            path = page / name
            if not deep or not path.is_file():
                continue
            import cv2
            img = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
            if img is None or (target_shape and img.shape[:2] != target_shape):
                issues.append(f"{path.relative_to(root)}:invalid or mismatched image")
        for name in ("project.json", "qa.json", "run_receipt.json", "mtu_replace.json"):
            path = page / name
            if path.is_file():
                try: json.loads(path.read_text(encoding="utf-8"))
                except (ValueError, UnicodeError, OSError):
                    issues.append(f"{path.relative_to(root)}:invalid JSON")
    for name in (".folirina-project.json", "metadata/session.json"):
        path = root / name
        if path.is_file():
            try: json.loads(path.read_text(encoding="utf-8"))
            except (ValueError, UnicodeError, OSError):
                issues.append(f"{name}:invalid JSON")
    return {"pages_checked": checked, "passed": checked - len({x.split(':')[0] for x in issues if ':' in x}),
            "warned": len(issues), "failed": 0, "issues": sorted(issues)}


def _assert_idle(root: Path) -> None:
    """Never snapshot while live Folirina page writes are in progress."""
    from .workspace_guard import _is_stale, _load_lock, _DEFAULT_STALE_SECONDS
    for path in root.rglob('.page_processing.lock'):
        if path.is_symlink():
            raise ValueError(f"refusing symlink processing lock: {path}")
        if not _is_stale(path, _load_lock(path), _DEFAULT_STALE_SECONDS):
            raise RuntimeError(f"active page operation: {path}")



def _rebase_project_owned_paths(value, source: Path, destination: Path, changed: list[str]):
    """Update only whole string values referring to files *inside* this project.

    Never modify external model paths, user comments, URLs or historical logs.
    """
    if isinstance(value, dict):
        return {k: _rebase_project_owned_paths(v, source, destination, changed)
                for k, v in value.items()}
    if isinstance(value, list):
        return [_rebase_project_owned_paths(v, source, destination, changed)
                for v in value]
    if isinstance(value, str) and value.startswith(str(source) + os.sep):
        try:
            rel = Path(value).relative_to(source)
        except ValueError:
            return value
        if (source / rel).exists():
            changed.append(str(rel))
            return str(destination / rel)
    return value


def pack_workspace_copy(source:str|Path, destination:str|Path, *,
                       levels:tuple[int,...]=(3,),
                       min_saving:int=8192,
                       progress:Callable[[int,int,str],None]|None=None,
                       cancel:Callable[[],bool]|None=None,
                       verify_editability:bool=True)->dict:
    """Copy a full project to a new folder; never change the source.

    Unknown SHA attestations prevent recompression; modified PNGs retain
    old/new SHA evidence and unchanged files receive independent byte checks.
    The project is published only after its audits complete.
    """
    source=Path(source).expanduser().resolve()
    destination=Path(destination).expanduser().absolute()
    _check_overlap(source,destination)
    _assert_idle(source)
    all_files=list(_files(source))
    original_stats={str(p.relative_to(source)):(p.stat().st_size,p.stat().st_mtime_ns,p.stat().st_ctime_ns) for p in all_files}
    pre=_audit(source,deep=True) if verify_editability else None
    if pre is not None and pre['failed']:
        raise ValueError(f'original workspace fails editability audit on {pre["failed"]} pages')
    # Build a hash-reference index. Unknown references are conservatively not rewritten.
    text_files=[]
    png_hashes=defaultdict(list)
    for p in all_files:
        if p.suffix.lower()=='.png':
            png_hashes[sha256(p.read_bytes())].append(p.relative_to(source))
        elif p.suffix.lower() in _TEXT_SUFFIXES and p.stat().st_size<20_000_000:
            try:text_files.append((p.relative_to(source),p.read_text(encoding='utf-8')))
            except UnicodeError:pass
    ref_index=defaultdict(list)
    for rel,txt in text_files:
        for digest in set(x.lower() for x in _DIGEST_RE.findall(txt)):
            if digest in png_hashes:ref_index[digest].append(rel)
    unsafe_hashes={digest for digest,refs in ref_index.items() if any(r.name not in _ALLOWED_HASH_JSON for r in refs)}
    dest_parent=destination.parent;dest_parent.mkdir(parents=True,exist_ok=True)
    stage=Path(tempfile.mkdtemp(prefix='.'+destination.name+'.pack.',dir=str(dest_parent)))
    # Preserve even empty user-created folders and the project-owned layout.
    try:
        for directory, _dirs, _names in os.walk(source, followlinks=False):
            rel=Path(directory).relative_to(source)
            (stage/rel).mkdir(parents=True, exist_ok=True)
    except Exception:
        shutil.rmtree(stage,ignore_errors=True)
        raise
    changes=[];copied=0;saved=0;unchanged=0;skipped_unsafe=0
    cow_cloned_files=0; cow_logical_bytes=0
    try:
        for i,p in enumerate(all_files,1):
            if cancel is not None and cancel():
                raise RuntimeError("workspace packing cancelled")
            rel=p.relative_to(source); q=stage/rel
            q.parent.mkdir(parents=True,exist_ok=True)
            old_size=p.stat().st_size
            data=None
            if p.suffix.lower()=='.png':
                old=p.read_bytes(); digest=sha256(old)
                if digest not in unsafe_hashes:
                    data=png_idat_reencode(old,levels)
                    if data is not None and len(old)-len(data) < min_saving:data=None
                else:skipped_unsafe+=1
                if data is not None:
                    new_hash=sha256(data)
                    changes.append({'path':str(rel),'before_bytes':old_size,'after_bytes':len(data),
                                    'old_sha256':digest,'new_sha256':new_hash,
                                    'raw_scanline_sha256':sha256(png_idat_raw(old))})
                    saved+=len(old)-len(data)
            cloned=False
            if data is None:
                # APFS clonefile / Linux FICLONE copies are independent COW
                # inodes, NOT hardlinks.  They can reduce the *physical* peak
                # disk needed for an independent, editable workspace copy.
                from .storage_clone import _clone_macos, _clone_linux
                cloned=_clone_macos(p,q) or _clone_linux(p,q)
                if cloned:
                    cow_cloned_files += 1
                    cow_logical_bytes += old_size
                else:
                    with q.open('wb') as out, p.open('rb') as inp:
                        shutil.copyfileobj(inp,out,1024*1024)
                        out.flush()
                        os.fsync(out.fileno())
                unchanged+=1
            else:
                with q.open('wb') as out:
                    out.write(data)
                    out.flush()
                    os.fsync(out.fileno())
            shutil.copystat(p,q)
            copied+=old_size
            if progress:progress(i,len(all_files)*2,'复制：'+str(rel))
        # Rebase only recognized current route digests; unknown historical and
        # foreign references prevented PNG recompression during planning.
        old_new={c['old_sha256']:c['new_sha256'] for c in changes}
        rebased=[]
        rebased_paths=[]
        for rel, text in text_files:
            is_live_json = rel.suffix.lower()=='.json' and not any(
                part in ('logs', 'history', 'snapshots', 'audit') for part in rel.parts)
            rewritten = text
            if rel.name in _ALLOWED_HASH_JSON and is_live_json:
                rewritten = _DIGEST_RE.sub(
                    lambda match: old_new.get(match.group(0).lower(),match.group(0)), rewritten)
            if is_live_json:
                try:
                    data=json.loads(rewritten)
                except (ValueError, UnicodeError):
                    # Nonparseable JSON is retained untouched and reported by audit.
                    data=None
                if data is not None:
                    updated = _rebase_project_owned_paths(data, source, destination, rebased_paths)
                    if updated != data:
                        rewritten=json.dumps(updated,ensure_ascii=False,indent=2)
            if rewritten != text:
                target=stage/rel
                target.write_text(rewritten,encoding='utf-8')
                shutil.copystat(source/rel,target)
                rebased.append(str(rel))
        # Detect concurrent writes or newly created files.  Workspaces must be
        # quiescent when snapshotting; fail closed rather than deliver a mixed edit.
        current_files=list(_files(source))
        current_stats={str(p.relative_to(source)):(p.stat().st_size,p.stat().st_mtime_ns,p.stat().st_ctime_ns) for p in current_files}
        if original_stats!=current_stats:
            raise RuntimeError('Source workspace changed during packing; no destination published')
        _assert_idle(source)
        # Failure before here never publishes even a partially converted tree.
        for c in changes:
            dst=stage/c['path'];orig=source/c['path']
            if sha256(dst.read_bytes())!=c['new_sha256']:raise RuntimeError(f'hash mismatch: {dst}')
            if png_idat_raw(dst.read_bytes())!=png_idat_raw(orig.read_bytes()):
                raise RuntimeError(f'scanline mismatch: {dst}')
        # Verify unchanged source files byte-for-byte, not merely sizes or
        # mtimes.  Editable layers, input originals, MTU caches and metadata
        # must survive even on filesystems that cannot provide CoW clones.
        modified={c['path'] for c in changes}
        modified.update(rebased)
        modified.add('.folirina-project.json')
        verified_untouched=0
        for j, p in enumerate(all_files,1):
            if cancel is not None and cancel():
                raise RuntimeError('workspace packing cancelled during verification')
            rel=str(p.relative_to(source))
            if rel not in modified:
                if _sha256_file(p)!=_sha256_file(stage/rel):
                    raise RuntimeError(f'byte verification failed: {rel}')
                verified_untouched+=1
            if progress: progress(len(all_files)+j,len(all_files)*2,'校验：'+rel)
        post=_audit(stage,deep=True) if verify_editability else None
        if post is not None and (post['issues']!=pre['issues'] or post['pages_checked']!=pre['pages_checked']):
            raise RuntimeError(f'optimized workspace changed audit results: {post["issues"]}')
        # It is a NEW project, not a second folder masquerading as the same ID.
        marker = stage / '.folirina-project.json'
        if marker.is_file():
            payload = json.loads(marker.read_text(encoding='utf-8'))
            previous_id = str(payload.get('project_id') or '')
            payload['project_id'] = uuid.uuid4().hex
            payload['packed_from_project_id'] = previous_id
            payload['name'] = str(payload.get('name') or source.name) + ' · 无损瘦身副本'
            payload['updated_at'] = datetime.now(timezone.utc).isoformat()
            marker.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding='utf-8')
        actual_payload_size=sum(p.stat().st_size for p in stage.rglob('*') if p.is_file())
        report={'schema':'folirina.workspace.lossless_pack.v2','source':str(source),
                'destination':str(destination),'files':len(all_files),
                'source_bytes':copied,'destination_payload_bytes':actual_payload_size,
                'net_payload_saving_bytes':copied-actual_payload_size,
                'pngs_reencoded':len(changes),'png_bytes_saved':saved,
                'byte_identical_files_verified':verified_untouched,
                'cow_cloned_files':cow_cloned_files,
                'cow_logical_bytes':cow_logical_bytes,
                'project_metadata_rebased':rebased, 'relative_paths_rebased':sorted(set(rebased_paths)), 'skipped_hash_unsafe':skipped_unsafe,
                'audit_before':{k:pre[k] for k in ('pages_checked','passed','warned','failed')} if pre else None,
                'audit_after':{k:post[k] for k in ('pages_checked','passed','warned','failed')} if post else None,
                'manifest':changes, 'source_unchanged':True,
                'notes':'All files retain paths; only PNG IDAT streams reencoded and live hash references adjusted. Source remains unchanged. Duplicate files are not hardlinked.'}
        report_path=stage/'FOLIRINA_WORKSPACE_LOSSLESS_PACK.json'
        report_path.write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
        # Directory attributes as well as file attributes survive the copy.
        for source_dir, _dirs, _names in os.walk(source):
            src=Path(source_dir)
            if src==source:continue
            shutil.copystat(src,stage/src.relative_to(source))
        if cancel is not None and cancel():
            raise RuntimeError('workspace packing cancelled before publication')
        os.replace(stage,destination)
        return report
    except Exception:
        shutil.rmtree(stage,ignore_errors=True)
        raise


def main(argv=None):
    parser=argparse.ArgumentParser(description='Create a separate, fully-editable, smaller Folirina project')
    parser.add_argument('source',help='Original complete workspace folder')
    parser.add_argument('destination',help='New folder, must not already exist')
    parser.add_argument('--deep',action='store_true',help='Also try slower zlib level 6')
    args=parser.parse_args(argv)
    report=pack_workspace_copy(args.source,args.destination,levels=(3,6) if args.deep else (3,))
    print(json.dumps({k:v for k,v in report.items() if k!='manifest'},ensure_ascii=False,indent=2))
    return 0

if __name__=='__main__':raise SystemExit(main())
