"""Rename an idle portable project without copying or modifying its images."""
from __future__ import annotations

import json
import os
from pathlib import Path
import shutil
import tempfile
import unicodedata

from .io_utils import load_json,save_json
from .project_workspace import _now_iso


def _fold(text):
    return unicodedata.normalize('NFC',str(text)).casefold()


def valid_name(value):
    name=unicodedata.normalize('NFC',str(value or '')).strip()
    if (not name or len(name)>120 or name in ('.','..') or name.endswith('.') or
            any(c in '\\/:*?"<>|' or ord(c)<32 for c in name)):
        raise ValueError('请输入有效项目名（1–120 字符，不能含路径分隔符或系统保留字符）。')
    if name.startswith('.') or _fold(name.split('.')[0]) in {
        'con','prn','aux','nul',*(f'com{i}' for i in range(1,10)),*(f'lpt{i}' for i in range(1,10))
    }:
        raise ValueError('项目名不能使用隐藏目录或系统保留名称。')
    return name


def _target(project,name,reserved=()):
    target=project.with_name(valid_name(name))
    if _fold(target.name) in {_fold(v) for v in reserved}:
        raise ValueError('这个名称是工作区保留目录，请换一个项目名。')
    for sibling in project.parent.iterdir():
        if _fold(sibling.name)==_fold(target.name) and sibling!=project:
            # macOS may expose a decomposed Unicode spelling of the same
            # directory. It is safe only when it is the actual source inode.
            if not sibling.is_symlink() and sibling.samefile(project):continue
            raise ValueError('已有同名项目或文件，不能覆盖：'+sibling.name)
    return target


def _assert_idle(root):
    from .workspace_guard import _is_stale,_load_lock,_DEFAULT_STALE_SECONDS
    for path in root.rglob('.page_processing.lock'):
        if path.is_symlink() or not _is_stale(path,_load_lock(path),_DEFAULT_STALE_SECONDS):
            raise ValueError('项目正在处理，请等待任务结束。')


def rebase(value,old,new,*,existing_only=True):
    """Remap exact absolute project-owned path values; leave external files untouched.

    Runtime callers can opt out of existence checking after the old root has
    moved. JSON rewriting occurs before that move and verifies real ownership.
    """
    old,new=Path(old),Path(new)
    if isinstance(value,(str,Path)):
        raw=str(value)
        if raw!=str(old) and not raw.startswith(str(old)+os.sep):
            return value
        try:
            path=Path(raw)
            rel=path.relative_to(old)
            if '..' in rel.parts:return value
            if existing_only and (not path.exists() or not path.resolve().is_relative_to(old)):
                return value
        except (ValueError,OSError):
            return value
        dest=new/rel
        return dest if isinstance(value,Path) else str(dest)
    if isinstance(value,dict):
        out={}
        for key,item in value.items():
            updated=rebase(key,old,new,existing_only=existing_only)
            if updated in out:raise ValueError('改名后路径键冲突，项目未改动。')
            out[updated]=rebase(item,old,new,existing_only=existing_only)
        return out
    if isinstance(value,list):
        return [rebase(v,old,new,existing_only=existing_only) for v in value]
    if isinstance(value,tuple):
        return tuple(rebase(v,old,new,existing_only=existing_only) for v in value)
    return value


def _live_records(root,sections):
    # User inputs/images, arbitrary attachments and log prose are not edited.
    for section in sections:
        folder=root/section
        if folder.is_symlink():
            raise ValueError('项目记录目录是链接，不能安全改名。')
        if not folder.is_dir():continue
        for current,dirs,files in os.walk(folder,followlinks=False):
            base=Path(current)
            dirs[:]=[d for d in dirs if not (base/d).is_symlink()
                     and d not in ('logs','.folirina-recovery')]
            for filename in files:
                path=base/filename
                if path.suffix.casefold()=='.json' and not path.is_symlink() and path.is_file():
                    yield path


def _repair_moved_paths(value, root, names):
    """Reconnect paths from a moved project when the relative file exists."""
    if isinstance(value,(str,Path)):
        path=Path(value)
        if not path.is_absolute() or path.exists():
            return value
        for parent in path.parents:
            if parent.name not in names:
                continue
            candidate=root/path.relative_to(parent)
            if candidate.exists() and candidate.resolve().is_relative_to(root):
                return candidate if isinstance(value,Path) else str(candidate)
        return value
    if isinstance(value,dict):
        return {_repair_moved_paths(k,root,names):_repair_moved_paths(v,root,names)
                for k,v in value.items()}
    if isinstance(value,list):
        return [_repair_moved_paths(v,root,names) for v in value]
    return value


def rename_workspace(project,name,*,marker,sections,reserved=()):
    """Stage changed JSON, move directory, then publish; rollback on any error.

    The only large operation is a same-filesystem directory rename. Images,
    NPZ layers, masks and every unaffected artifact remain byte-identical.
    """
    candidate=Path(project).expanduser()
    if candidate.is_symlink():raise ValueError('不能改名链接指向的项目。')
    root=candidate.resolve()
    if not root.is_dir() or not (root/marker).is_file() or (root/marker).is_symlink():
        raise ValueError('项目清单无效。')
    target=_target(root,name,reserved)
    _assert_idle(root)
    info=load_json(root/marker)
    if not isinstance(info,dict):raise ValueError('项目清单损坏。')
    stage=Path(tempfile.mkdtemp(prefix='.folirina-rename-',dir=root.parent))
    holding=stage/'project'
    changes=[]
    replaced=[]
    moved=False
    try:
        paths=[root/marker,*_live_records(root,sections)]
        for path in paths:
            rel=path.relative_to(root)
            before=path.read_bytes()
            try:data=json.loads(before.decode('utf-8'))
            except (UnicodeError,ValueError):
                if path==root/marker:raise ValueError('项目清单损坏。')
                continue
            original_data=data
            # A folder may already have been renamed in Finder. Its manifest
            # still holds the previous name, which can identify stale paths.
            previous_name=info.get('name')
            if (isinstance(previous_name,str) and previous_name not in ('','.','..')
                    and Path(previous_name).name==previous_name):
                previous=root.with_name(previous_name)
                if previous!=root and not previous.exists():
                    data=rebase(data,previous,root,existing_only=False)
            names={root.name}
            if isinstance(info.get('name'),str):names.add(info['name'])
            data=_repair_moved_paths(data,root,names)
            new_data=rebase(data,root,target,existing_only=False)
            if path==root/marker:
                new_data.update(name=target.name,updated_at=_now_iso())
            if new_data==original_data:continue
            backup=stage/'backup'/rel
            backup.parent.mkdir(parents=True,exist_ok=True)
            shutil.copy2(path,backup)
            fresh=stage/'new'/rel
            save_json(fresh,new_data)
            if path!=root/marker:shutil.copystat(path,fresh)
            changes.append(rel)
        if root==target and not changes:
            shutil.rmtree(stage)
            return root
        _assert_idle(root)
        _target(root,target.name,reserved)
        for rel in changes:
            if (root/rel).read_bytes()!=(stage/'backup'/rel).read_bytes():
                raise ValueError('项目记录刚发生变化，请稍后重试。')
        # A temporary intermediate also handles case-only renames on typical
        # macOS/Windows case-insensitive volumes.
        root.rename(holding);moved=True
        for rel in changes:
            os.replace(stage/'new'/rel,holding/rel)
            replaced.append(rel)
        if target.exists() or target.is_symlink():
            raise ValueError('目标名称刚被占用，项目未改名。')
        holding.rename(target)
        moved=False
    except BaseException:
        try:
            if moved:
                for rel in reversed(replaced):
                    os.replace(stage/'backup'/rel,holding/rel)
                if root.exists() or root.is_symlink():
                    raise OSError('原目录名称已被占用。')
                holding.rename(root)
                moved=False
        except OSError as exc:
            # Never delete a staged project if rollback itself fails.
            raise OSError(f'改名中断，项目数据保留在 {holding}，请勿删除该目录。') from exc
        shutil.rmtree(stage,ignore_errors=True)
        raise
    shutil.rmtree(stage,ignore_errors=True)
    return target
