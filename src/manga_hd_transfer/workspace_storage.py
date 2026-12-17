"""Read-only storage accounting and opt-in cache maintenance for Folirina.

Never infer that a file is disposable from its size or from a generic image
name.  In particular MTU inpainted images, editable PSD/ORA, review overrides,
layer masks, registration caches and any user-authored file are not cleanup
candidates.
"""
from __future__ import annotations

import os
import shutil
import stat
import uuid
from collections import defaultdict
from hashlib import file_digest
from pathlib import Path

from .io_utils import load_json, save_json, stem_id
from .storage_clone import publish_independent_file
from .workspace_guard import PageRunGuard


CATEGORIES = {
    'inputs': 'SOURCE/TARGET 原始输入',
    'output/pages': '逐页原图、图层和编辑状态',
    'output/final': '最终页面镜像',
    'output/reprocess_history': '重新处理历史',
    'exports': '出版导出',
    'cache': '项目级可再生缓存',
    'logs': '日志与审计证据',
    'metadata': '项目和配对元数据',
    'other': '其他（包括自定义附件）',
}


def _category(rel: Path) -> str:
    if len(rel.parts) >= 2 and '/'.join(rel.parts[:2]) in CATEGORIES:
        return '/'.join(rel.parts[:2])
    if rel.parts and rel.parts[0] in ('inputs', 'exports', 'cache', 'logs', 'metadata'):
        return rel.parts[0]
    return 'other'


def _walk_regular(root: Path):
    for dirname, folders, names in os.walk(root, followlinks=False):
        here = Path(dirname)
        for d in folders:
            if (here / d).is_symlink():
                raise ValueError(f'工作区含符号链接目录，不进行操作：{here / d}')
        for name in names:
            path = here / name
            if path.is_symlink() or not path.is_file():
                raise ValueError(f'工作区含符号链接或非普通文件，不进行操作：{path}')
            yield path


def storage_report(project: str | Path) -> dict:
    """No writes, no image decoding and no assumption that duplicates are deletable."""
    root = Path(project).expanduser().resolve()
    if not (root / '.folirina-project.json').is_file():
        raise ValueError('仅对 Folirina 命名项目进行空间分析')
    items = defaultdict(lambda: {'bytes': 0, 'files': 0})
    count = total = png_bytes = png_files = 0
    biggest = []
    abandoned_candidates = []
    for path in _walk_regular(root):
        n = path.stat().st_size
        key = _category(path.relative_to(root))
        items[key]['bytes'] += n
        items[key]['files'] += 1
        total += n
        count += 1
        biggest.append((n, str(path.relative_to(root))))
        # Crash-leftover names are shown only, never deleted automatically.
        if any(part.startswith(('.output.import-', '.output.old-',
                                '.source.import-', '.target.import-', '.cache.purge-'))
               for part in path.relative_to(root).parts):
            abandoned_candidates.append((n, str(path.relative_to(root))))
        if path.suffix.casefold() == '.png':
            png_bytes += n
            png_files += 1
    return {'schema': 'folirina.workspace.storage.v1', 'project': str(root),
            'total_bytes': total, 'file_count': count, 'png_bytes': png_bytes,
            'png_files': png_files,
            'largest_files': [{'bytes': n, 'path': path} for n, path in sorted(biggest, reverse=True)[:10]],
            'possible_interrupted_staging': [{'bytes': n, 'path': path} for n, path in sorted(abandoned_candidates, reverse=True)[:20]],
            'categories': {k: {'label': label, **items[k]} for k, label in CATEGORIES.items()},
            'notes': 'PNG 体积是可无损重压缩的候选量，不是承诺可节省的空间。项目副本不会删除原项目。'}


_SHAREABLE_PAGE_IMAGES = (
    'final.png', 'final_reviewed.png', 'review_preview.png', 'final_auto.png',
    'manual_effect_base.png', 'review_base.png', 'target_clean_base.png',
    'source_original.png', 'source_authority_original.png', 'target_original.png',
    'mtu_inpainted.png', 'inpainted.png', 'aligned_overlay_reveal_regions.png',
    'direct_patch_layer.png', 'mask_transfer_layer.png', 'chinese_transfer_layer.png',
    'aligned_overlay_reveal_layer.png', 'aligned_overlay_reveal_judgment.png',
    'aligned_overlay_reveal_jp_layer_rgba.png', 'aligned_overlay_reveal_cn_layer_rgb.png',
    'target_layer_erase_base.png', 'target_layer_restore_base.png',
    'final_rgba.png', 'jp_layer_rgba.png', 'cn_layer_rgb.png',
)
_HISTORY_INPUTS = ('source_original.png', 'source_authority_original.png', 'target_original.png')


def _regular_dirs(parent: Path):
    if parent.is_dir() and not parent.is_symlink():
        return sorted(p for p in parent.iterdir() if p.is_dir() and not p.is_symlink())
    return []


def _record_file(path: Path):
    try:
        info = path.lstat()
    except FileNotFoundError:
        return None
    if stat.S_ISREG(info.st_mode):
        return info
    return None


def _identity(info: os.stat_result) -> list[int]:
    return [info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns]


def _duplicate_images(paths, root, recorded, *, apply):
    sizes = defaultdict(list)
    groups = defaultdict(list)
    count = linked = bytes_matched = bytes_shared = 0
    for path in paths:
        info = _record_file(path)
        if info and info.st_size >= 128 * 1024:
            sizes[info.st_size].append((path, info))
    for rows in sizes.values():
        if len(rows) < 2:
            continue
        for path, info in rows:
            with path.open('rb') as stream:
                groups[(info.st_dev, file_digest(stream, 'sha256').digest())].append((path, info))
    for rows in groups.values():
        # Prefer an active path, and keep existing shared inodes intact.
        src, src_info = rows[0]
        source_record = [str(src.relative_to(root)), _identity(src_info)]
        for dst, dst_info in rows[1:]:
            if dst_info.st_ino == src_info.st_ino or dst_info.st_nlink != 1:
                continue
            key = str(dst.relative_to(root))
            if recorded.get(key) == [*source_record, _identity(dst_info)]:
                continue
            count += 1
            bytes_matched += dst_info.st_size
            if not apply:
                continue
            # Recheck both directory entries before replacing the candidate.
            current_src, current_dst = _record_file(src), _record_file(dst)
            if not current_src or not current_dst:
                continue
            if _identity(current_src) != _identity(src_info) or _identity(current_dst) != _identity(dst_info):
                continue
            if publish_independent_file(src, dst, clone_only=True, preserve_destination_stat=True) == 'reflink':
                recorded[key] = [*source_record, _identity(dst.stat())]
                linked += 1
                bytes_shared += dst_info.st_size
    return count, bytes_matched, linked, bytes_shared


def compact_duplicate_artifacts(project: str | Path, *, dry_run=True, progress=None, cancel=None) -> dict:
    """Share blocks of byte-identical, app-owned page PNGs in an existing project."""
    root = Path(project).expanduser().resolve()
    if not _record_file(root / '.folirina-project.json'):
        raise ValueError('仅对 Folirina 命名项目合并重复产物')
    output = root / 'output'
    metadata = root / 'metadata'
    if output.is_symlink() or metadata.is_symlink():
        raise ValueError('项目输出或元数据目录为符号链接')
    ledger = metadata / 'artifact-clones.json'
    if ledger.is_symlink():
        raise ValueError('项目产物记录为符号链接')
    recorded = load_json(ledger) if ledger.is_file() else {}
    if not isinstance(recorded, dict):
        raise ValueError('项目产物记录格式无效')
    pages = [p for p in _regular_dirs(output / 'pages') if _record_file(p / 'project.json')]
    finals = output / 'final'
    history = output / 'reprocess_history'
    mirrors = defaultdict(list)
    if finals.is_dir() and not finals.is_symlink():
        for p in sorted(finals.glob('*.png')):
            mirrors[stem_id(p).casefold()].append(p)
    if not dry_run:
        from .workspace_lossless_pack import _assert_idle
        _assert_idle(root)
    count = matched = linked = shared = 0
    for i, page in enumerate(pages, 1):
        if cancel and cancel():
            break
        paths = [page / name for name in _SHAREABLE_PAGE_IMAGES]
        paths.extend(mirrors[page.name.casefold()])
        if not history.is_symlink():
            for backup in _regular_dirs(history / page.name):
                paths.extend(backup / name for name in (*_SHAREABLE_PAGE_IMAGES, 'published_final.png'))
                retained = backup / 'retained_inputs'
                if not retained.is_symlink():
                    paths.extend(retained / name for name in _HISTORY_INPUTS)
        if dry_run:
            row = _duplicate_images(paths, root, recorded, apply=False)
        else:
            with PageRunGuard(page, 'workspace_compaction'):
                row = _duplicate_images(paths, root, recorded, apply=True)
        count += row[0]
        matched += row[1]
        linked += row[2]
        shared += row[3]
        if row[2]:
            save_json(ledger, recorded)
        if progress:
            progress(i, len(pages), page.name)
    return {'candidates': count, 'candidate_bytes': matched, 'shared_files': linked,
            'shared_bytes': shared, 'cancelled': bool(cancel and cancel())}


def _assert_cache_safe(root: Path) -> None:
    if not (root / '.folirina-project.json').is_file():
        raise ValueError('不是有效的 Folirina 项目')
    from .workspace_lossless_pack import _assert_idle
    _assert_idle(root)
    cache = root / 'cache'
    if cache.is_symlink():
        raise ValueError('cache 目录是外部符号链接，拒绝清理')
    if cache.exists() and not cache.is_dir():
        raise ValueError('cache 不是普通文件夹，拒绝清理')


def cache_preview(project: str | Path) -> dict:
    """Only top-level project/cache is eligible; per-page .cache stays untouched."""
    root = Path(project).expanduser().resolve()
    _assert_cache_safe(root)
    cache = root / 'cache'
    if not cache.exists():
        return {'project': str(root), 'bytes': 0, 'files': 0,
                'scope': 'project/cache only', 'reclaimable': True}
    count = total = 0
    for p in _walk_regular(cache):
        count += 1
        total += p.stat().st_size
    return {'project': str(root), 'bytes': total, 'files': count,
            'scope': 'project/cache only', 'reclaimable': True,
            'preserved': ['inputs', 'output', 'metadata', 'exports',
                          'per-page .cache', 'MTU editable images and configurations']}


def clear_project_cache(project: str | Path, *, dry_run: bool = True) -> dict:
    """Opt-in cache purge with safe rename, never follow symlinks.

    The call requires an idle project and is intentionally limited to its own
    top-level cache folder.  There is no unverified heuristic deletion of PNGs.
    """
    root = Path(project).expanduser().resolve()
    preview = cache_preview(root)
    if dry_run or not preview['files']:
        return {**preview, 'dry_run': dry_run, 'bytes_freed': 0}
    _assert_cache_safe(root)
    cache = root / 'cache'
    staging = root / f'.cache.purge-{uuid.uuid4().hex}'
    if staging.exists():
        raise FileExistsError(str(staging))
    # Move the whole project-owned cache atomically out of the active location;
    # this does not touch per-page review or registration caches.
    os.replace(cache, staging)
    try:
        cache.mkdir(mode=0o755)
    except Exception:
        os.replace(staging, cache)
        raise
    try:
        shutil.rmtree(staging)
    except OSError as exc:
        # The active cache is safely recreated; retain undisposed staging for
        # manual recovery rather than silently deleting unrelated files.
        raise RuntimeError(f'缓存已隔离但释放空间未完成，请检查：{staging}') from exc
    return {**preview, 'dry_run': False, 'bytes_freed': preview['bytes']}
