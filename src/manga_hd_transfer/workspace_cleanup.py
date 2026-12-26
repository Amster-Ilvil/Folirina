from __future__ import annotations

import hashlib
import shutil
from pathlib import Path
from typing import Any

from .io_utils import load_json, save_json
from .schema_compat import as_dict, as_dict_rows


def _file_digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def _review_queue_present(project: dict[str, Any]) -> bool:
    meta = as_dict(project.get('meta'))
    for key in ('direct_patch', 'mask_replace', 'aligned_overlay_reveal', 'transparent_bubble_reveal'):
        row = as_dict(meta.get(key))
        if as_dict_rows(row.get('review_regions')) or as_dict_rows(row.get('manual_reletter_required')) or as_dict_rows(row.get('manual_effect_candidates')):
            return True
    return False


def cleanup_page_workspace(page_dir: str | Path, *, keep_review_preview: bool | None = True, keep_authority_alias: bool = True, aggressive_component_masks: bool = False) -> dict[str, int]:
    """Remove reproducible diagnostics while preserving every manual-edit contract.

    This is deliberately conservative: originals, final/result-state files,
    transfer/text layers, core clear masks, review overrides and every manual_*/
    target_layer_erase_* artifact remain.  Only artifacts that can be regenerated
    from those files are removed.
    """
    root = Path(page_dir)
    if not root.exists() or not root.is_dir():
        return {'files_removed': 0, 'dirs_removed': 0, 'bytes_freed': 0}
    project_path = root / 'project.json'
    try:
        project = as_dict(load_json(project_path)) if project_path.exists() else {}
    except Exception:
        project = {}
    if keep_review_preview is None:
        keep_review_preview = _review_queue_present(project)

    files: list[Path] = []
    if project_path.is_file() and project:
        files.extend(root.glob('debug_*.png'))
    # Never discard existing inpainting bases or artist-editable ORA/PSD files.
    # They may have been changed after auto-generation and are not provably
    # reproducible.  MTU review needs these artefacts for text re-rendering.
    # review_preview.png may contain accepted MTU/manual edits; preserve it.
    # A no-review-queue flag is not evidence that its bytes are reproducible.

    # source_authority_original is commonly byte-identical to source_original.
    # Delete only when equality is proven; secondary-source workflows retain it.
    authority = root / 'source_authority_original.png'
    source = root / 'source_original.png'
    if not keep_authority_alias and authority.exists() and source.exists():
        try:
            if authority.stat().st_size == source.stat().st_size and _file_digest(authority) == _file_digest(source):
                files.append(authority)
                artifacts = as_dict(project.get('artifacts'))
                if artifacts:
                    artifacts['source_authority_original'] = str(source)
                    project['artifacts'] = artifacts
                    save_json(project_path, project)
        except OSError:
            pass

    removed = 0
    freed = 0
    seen: set[Path] = set()
    for path in files:
        if path in seen or not path.exists() or not path.is_file():
            continue
        seen.add(path)
        try:
            freed += int(path.stat().st_size)
            path.unlink()
            removed += 1
        except OSError:
            pass

    dirs_removed = 0
    # Component masks/bubble geometry are optional on disk, but when the user
    # explicitly generated them they remain valuable review/replay authority.
    # Automatic/page-finalization cleanup must never trade away that precision
    # just to save space.  Only an explicitly aggressive maintenance action may
    # remove them.
    if aggressive_component_masks:
        for name in ('masks', 'bubbles'):
            d = root / name
            if not d.exists() or not d.is_dir():
                continue
            try:
                for child in d.rglob('*'):
                    if child.is_file():
                        freed += int(child.stat().st_size)
                        removed += 1
                shutil.rmtree(d)
                dirs_removed += 1
            except OSError:
                pass
    return {'files_removed': removed, 'dirs_removed': dirs_removed, 'bytes_freed': freed}


def cleanup_output_workspace(output_dir: str | Path, *, aggressive_component_masks: bool = False) -> dict[str, int]:
    root = Path(output_dir)
    pages = root / 'pages' if (root / 'pages').is_dir() else root
    total = {'pages_scanned': 0, 'files_removed': 0, 'dirs_removed': 0, 'bytes_freed': 0}
    if not pages.exists():
        return total
    if (pages / 'project.json').exists() or (pages / 'target_original.png').exists():
        candidates = [pages]
    else:
        candidates = [p for p in pages.iterdir() if p.is_dir() and ((p / 'project.json').exists() or (p / 'target_original.png').exists())]
    for page in candidates:
        row = cleanup_page_workspace(page, keep_review_preview=True,
                                     keep_authority_alias=True,
                                     aggressive_component_masks=aggressive_component_masks)
        total['pages_scanned'] += 1
        for key in ('files_removed', 'dirs_removed', 'bytes_freed'):
            total[key] += int(row.get(key, 0))
    return total


def page_has_active_review_state(page_dir: str | Path) -> bool:
    root = Path(page_dir)
    if (root / 'review_overrides.json').is_file():
        return True
    try:
        project = as_dict(load_json(root / 'project.json')) if (root / 'project.json').is_file() else {}
    except Exception:
        project = {}
    return _review_queue_present(project)


def prune_stage_cache(page_dir: str | Path, *, preserve_review_pages: bool = True) -> dict[str, int | bool]:
    """Delete only the recomputable ``.cache`` tree of a completed old page."""
    root = Path(page_dir)
    cache_dir = root / '.cache'
    if not cache_dir.is_dir():
        return {'pruned': False, 'bytes_freed': 0, 'files_removed': 0}
    if preserve_review_pages and page_has_active_review_state(root):
        return {'pruned': False, 'bytes_freed': 0, 'files_removed': 0}
    total = 0
    count = 0
    try:
        for child in cache_dir.rglob('*'):
            if child.is_file():
                try:
                    total += int(child.stat().st_size)
                    count += 1
                except OSError:
                    pass
        shutil.rmtree(cache_dir)
        return {'pruned': True, 'bytes_freed': total, 'files_removed': count}
    except OSError:
        return {'pruned': False, 'bytes_freed': 0, 'files_removed': 0}


def retain_project_registration(project_dir: str | Path, *, dry_run: bool = False) -> dict:
    """Keep project input images, pair mapping and registration; discard results.

    Validate every pair before deleting anything. Symlinks are never followed for
    deletion and input images must be owned by this project, so an external source
    cannot silently become the only surviving copy.
    """
    root = Path(project_dir).resolve()
    marker = root / '.folirina-project.json'
    session_path = root / 'metadata/session.json'
    if not marker.is_file() or not session_path.is_file():
        raise ValueError('缺少项目标记或配对信息，不能清理为配准图片')
    if marker.is_symlink() or session_path.is_symlink():
        raise ValueError('项目元数据是外部链接，不能自动清理')
    from .workspace_guard import _is_stale, _load_lock, _DEFAULT_STALE_SECONDS
    for lock in (root / 'output/pages').glob('*/.page_processing.lock'):
        if not _is_stale(lock, _load_lock(lock), _DEFAULT_STALE_SECONDS):
            raise ValueError('项目正在处理页面，请等待任务结束后清理')
    for name in ('inputs', 'metadata', 'output'):
        if (root / name).is_symlink():
            raise ValueError(f'项目 {name} 是外部链接，不能自动清理')
    session = load_json(session_path)
    pairs = session.get('pairs', [])
    if not pairs:
        raise ValueError('没有已保存的配对信息，不能清理为配准图片')
    for row in pairs:
        for key in ('source_path', 'target_path'):
            value = row.get(key)
            if isinstance(value, dict):
                image = root / value['relative'] if value.get('relative') else Path(value.get('external') or value.get('absolute') or '')
            else:
                image = Path(value or '')
                if not image.is_absolute(): image = root / image
            if not image.is_file() or not image.resolve().is_relative_to(root / 'inputs'):
                raise ValueError(f'配对图片缺失或在项目输入目录之外：{image}')
    image_exts = {'.png', '.jpg', '.jpeg', '.webp', '.bmp', '.tif', '.tiff', '.avif'}
    keep = {marker, session_path}
    keep.update(p for p in (root / 'inputs').rglob('*') if p.is_file() and p.suffix.lower() in image_exts)
    keep.update(p for p in (root / 'output/pages').glob('*/.cache/registration.json') if p.is_file() and not p.is_symlink())
    paths = [p for p in root.rglob('*') if p.is_file() or p.is_symlink()]
    remove = [p for p in paths if p not in keep]
    freed = sum(p.lstat().st_size for p in remove)
    report = {'project': str(root), 'pair_count': len(pairs), 'images_kept': sum(p.suffix.lower() in image_exts for p in keep),
              'registrations_kept': sum(p.name == 'registration.json' for p in keep),
              'files_removed': len(remove), 'bytes_freed': freed}
    if dry_run:
        return report
    # Clear stale processing/review state before removal; pairing order survives.
    session['page_marks'] = {}
    session['restored_processed_only'] = False
    session['book_pairing_ready'] = True
    save_json(session_path, session)
    for p in remove:
        p.unlink()
    for p in sorted((p for p in root.rglob('*') if p.is_dir() and not p.is_symlink()), key=lambda p: len(p.parts), reverse=True):
        if not any(p.iterdir()): p.rmdir()
    return report
