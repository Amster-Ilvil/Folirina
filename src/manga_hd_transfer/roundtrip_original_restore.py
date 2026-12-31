"""Restore original page pixels to a user-selected part of an existing result.

No detector, text extraction, mask regeneration, or re-composition is performed.
The output and its receipts are committed together, with bounded lossless undo.
"""
from __future__ import annotations

import base64
import binascii
import copy
import io
from pathlib import Path

import numpy as np
from PIL import Image

from . import roundtrip_service as service
from .roundtrip_composite import mask_for, read
from .roundtrip_geometry import bounds, validate

# A single large sound effect can legitimately occupy a few hundred thousand
# pixels. Keep the separate half-page guard below to prevent whole-page restores.
MAX_SELECTION = 600_000
MAX_HISTORY = 6
HISTORY = 'original_restore_history'


def _selection(source, shape):
    h, w = source.shape[:2]
    shape = validate(shape, w, h)
    x, y, u, v = bounds(shape)
    if (u-x)*(v-y) > min(MAX_SELECTION, (h*w)//2):
        raise ValueError('请缩小到一处原字或拟声词，不能恢复整页。')
    offset = [x,y,x,y] if np.ndim(shape) == 1 else [x,y]
    mask = mask_for((v-y,u-x), (np.asarray(shape, np.int32)-offset).tolist()) > 0
    if not mask.any():
        raise ValueError('恢复选区内没有像素。')
    return shape, [x,y,u,v], np.s_[y:v,x:u], mask


def _inputs(root, source, output):
    from .roundtrip_live_layout import _document, _check
    root, source, output = Path(root).resolve(), Path(source), Path(output)
    if source.is_symlink() or output.is_symlink():
        raise ValueError('原图或成品不能使用符号链接。')
    source, output = source.resolve(), output.resolve()
    if output == source:
        raise ValueError('不能修改原图。')
    candidates = {
        service.workspace_path(root, Path('03_回贴成品')/f'{source.stem}.png'): None,
        service.workspace_path(root, Path('03_回贴成品')/f'{source.stem}-直接回贴.png'): True,  # legacy
    }
    if output not in candidates:
        raise ValueError('只能恢复当前页已回贴的结果图。')
    direct = candidates[output]
    receipt_path = service.workspace_sidecar(root, output)
    record_path = service.workspace_path(root, Path('复核记录')/f'{source.stem}.json')
    # Record their fingerprints before parsing so concurrent changes never get
    # accepted as the same version.
    receipt_hash, record_hash = service.sha(receipt_path), service.sha(record_path)
    receipt, record = _document(receipt_path), _document(record_path)
    if direct is None:direct=bool(receipt.get('skipped_region_checks'))
    key = 'direct_output' if direct else 'output'
    ref = record.get(f'{key}_rel')
    source_hash, digest = receipt.get('source_sha256'), receipt.get('output_sha256')
    if (not isinstance(ref, str) or service.workspace_path(root,ref) != output
            or not source_hash or source_hash != record.get('source_sha256')
            or not digest or digest != record.get(f'{key}_sha256')
            or direct != bool(receipt.get('skipped_region_checks'))):
        raise ValueError('成品记录不匹配；请重新载入当前页。')
    paths = {source:source_hash, output:digest, receipt_path:receipt_hash, record_path:record_hash}
    _check(paths)
    original, frame = read(source), read(output)
    if original.shape != frame.shape:
        raise ValueError('原图与结果图尺寸不一致，未恢复。')
    return (dict(root=root,dst=output,receipt_path=receipt_path,record_path=record_path,
                 direct=direct,paths=paths), original, frame, receipt, record)


def _history(receipt):
    entries = receipt.get(HISTORY, [])
    if not isinstance(entries,list) or len(entries)>MAX_HISTORY:
        raise ValueError('原图恢复记录格式不符。')
    return list(entries)


def _snapshot(pixels):
    buf=io.BytesIO()
    Image.fromarray(pixels).save(buf,format='PNG')
    return base64.b64encode(buf.getvalue()).decode('ascii')


def _decode(value, shape):
    if not isinstance(value,str) or len(value)>1_000_000:
        raise ValueError('恢复撤销记录损坏。')
    try:
        with Image.open(io.BytesIO(base64.b64decode(value,validate=True))) as pic:
            if pic.format!='PNG' or pic.size!=shape[:2][::-1] or pic.mode!='RGB':
                raise ValueError('恢复撤销记录尺寸不符。')
            return np.array(pic)
    except (OSError,binascii.Error) as exc:
        raise ValueError('恢复撤销记录损坏。') from exc


def _digest_pixels(frame):
    import hashlib
    return hashlib.sha256(frame.tobytes()).hexdigest()


def _write(state, frame, receipt, record, changed, stopped):
    from .roundtrip_live_layout import _commit
    paths = _commit(state,frame,receipt,record,stopped)
    if paths is None:
        return None
    return dict(path=state['dst'],changed_pixels=changed,undo_available=bool(receipt.get(HISTORY)))


def apply(root, source, output, shape, *, stopped=lambda:False):
    """Restore original pixels in a rectangle/polygon, keeping all others exact."""
    state, original, frame, receipt, record = _inputs(root,source,output)
    shape, box, sl, mask = _selection(original,shape)
    if stopped():
        return None
    before = frame[sl].copy()
    replacement = original[sl].copy()
    if receipt.get('result_brush'):
        from .roundtrip_translation_brush import planes
        _,paint,rgb=planes(receipt['result_brush'],white_is_erase=False)
        replacement[paint[sl]]=rgb[sl][paint[sl]]
    changed = int(np.count_nonzero(mask & np.any(before != replacement,axis=2)))
    entries = _history(receipt)
    if not changed:
        return dict(path=state['dst'],changed_pixels=0,undo_available=bool(entries))
    frame[sl][mask] = replacement[mask]
    entries.append(dict(shape=shape, box=box, pixels=changed, before_png=_snapshot(before),
                        after_pixel_sha256=_digest_pixels(frame[sl][mask])))
    receipt=copy.deepcopy(receipt)
    receipt[HISTORY]=entries[-MAX_HISTORY:]
    return _write(state,frame,receipt,record,changed,stopped)


def undo(root, source, output, *, stopped=lambda:False):
    """Undo the last retained original restore, even after reopening the project."""
    state, original, frame, receipt, record = _inputs(root,source,output)
    entries = _history(receipt)
    if not entries:
        return dict(path=state['dst'],changed_pixels=0,undo_available=False)
    last=entries.pop()
    if not isinstance(last,dict):
        raise ValueError('恢复撤销记录损坏。')
    _, box, sl, mask = _selection(original,last.get('shape'))
    if last.get('box')!=box or last.get('after_pixel_sha256')!=_digest_pixels(frame[sl][mask]):
        raise ValueError('恢复区域已被其他操作修改，不能覆盖新改动。')
    prior=_decode(last.get('before_png'),frame[sl].shape)
    changed=int(np.count_nonzero(mask & np.any(frame[sl]!=prior,axis=2)))
    frame[sl][mask] = prior[mask]
    receipt=copy.deepcopy(receipt)
    receipt[HISTORY]=entries
    return _write(state,frame,receipt,record,changed,stopped)


def can_undo(root, source, output):
    """Fast UI affordance; undo itself still revalidates all inputs on execution."""
    from .roundtrip_live_layout import _document
    try:
        receipt=_document(service.workspace_sidecar(root,output))
        return receipt.get('source_sha256') == service.sha(Path(source)) and bool(_history(receipt))
    except (OSError, ValueError, TypeError):
        return False
