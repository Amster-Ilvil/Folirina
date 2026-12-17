
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict

import cv2
import numpy as np


def _load_json(path: Path) -> Any:
    with path.open('r', encoding='utf-8') as f:
        return json.load(f)


def _imread(path: Path, flags=cv2.IMREAD_COLOR):
    data = np.fromfile(str(path), dtype=np.uint8)
    img = cv2.imdecode(data, flags)
    if img is None:
        raise FileNotFoundError(f'Unable to read image: {path}')
    return img


def validate_aligned_overlay_reveal(page_dir: str | Path) -> Dict[str, Any]:
    """Validate saved raster and layer contract; missing/corrupt data fails closed."""
    page = Path(page_dir)
    issues = []
    def read(name, flags):
        try:
            return _imread(page / name, flags)
        except (OSError, ValueError, cv2.error):
            issues.append("missing_or_invalid:" + name)
            return None
    target = read('target_original.png', cv2.IMREAD_COLOR)
    final = read('final.png', cv2.IMREAD_COLOR)
    mask = read('aligned_overlay_reveal_mask.png', cv2.IMREAD_GRAYSCALE)
    layer = read('aligned_overlay_reveal_layer.png', cv2.IMREAD_UNCHANGED)
    try:
        meta = _load_json(page / 'aligned_overlay_reveal.json')
        if not isinstance(meta, dict): raise ValueError('not an object')
    except (OSError, ValueError):
        meta = {}
        issues.append('missing_or_invalid:aligned_overlay_reveal.json')
    same_shape = target is not None and final is not None and mask is not None and target.shape == final.shape and target.shape[:2] == mask.shape
    inside_change = outside_change = total_change = 0
    changed_ratio = 0.0
    replay_mismatch = None
    layer_outside = None
    if not same_shape:
        issues.append('shape_mismatch')
    else:
        changed = np.any(final != target, axis=2)
        inside_change = int(np.count_nonzero(changed & (mask > 0)))
        outside_change = int(np.count_nonzero(changed & (mask == 0)))
        total_change = int(np.count_nonzero(changed))
        changed_ratio = total_change / float(mask.size)
        if outside_change: issues.append('outside_mask_changed')
        if not total_change: issues.append('no_effect')
        if layer is not None:
            if layer.shape != (*mask.shape, 4) or layer.dtype != np.uint8:
                issues.append('layer_shape_or_dtype_mismatch')
            else:
                upper_path = page / 'aligned_overlay_reveal_jp_layer_rgba.png'
                # Legacy file-level renderer writes explicit upper/lower layers.
                # The standard pipeline writes an opaque changed-pixel overlay.
                if upper_path.exists():
                    upper = read(upper_path.name, cv2.IMREAD_UNCHANGED)
                    if upper is not None:
                        if upper.shape != layer.shape or upper.dtype != np.uint8:
                            issues.append('upper_layer_shape_or_dtype_mismatch')
                        else:
                            at = upper[...,3:4].astype(np.float32)/255.0
                            ab = layer[...,3:4].astype(np.float32)/255.0
                            a = at + ab*(1-at)
                            rgb = upper[...,:3].astype(np.float32)*at + layer[...,:3].astype(np.float32)*ab*(1-at)
                            replay = np.clip(rgb / np.maximum(a,1e-6),0,255).astype(np.uint8)
                            replay[mask==0] = target[mask==0]
                            replay_mismatch = int(np.count_nonzero(np.any(replay!=final,axis=2)))
                else:
                    active = layer[...,3] > 0
                    if np.any(active & (layer[...,3] != 255)):
                        issues.append('nonbinary_replacement_alpha')
                    layer_outside = int(np.count_nonzero(active & (mask==0)))
                    if layer_outside: issues.append('layer_outside_mask')
                    replay = target.copy()
                    replay[active] = layer[active,:3]
                    replay_mismatch = int(np.count_nonzero(np.any(replay!=final,axis=2)))
                if replay_mismatch is not None and replay_mismatch:
                    issues.append('layer_replay_mismatch')
    if not meta.get('used'): issues.append('mode_not_used')
    if not meta.get('accepted'): issues.append('mode_not_accepted')
    return {
        'schema': 'manga_hd_translation_transfer.aligned_overlay_reveal.validation.v1',
        'page_dir': str(page), 'pass': not issues, 'issues': issues,
        'same_shape': bool(same_shape),
        'outside_mask_unchanged': bool(same_shape and outside_change == 0),
        'inside_change_pixels': inside_change, 'outside_change_pixels': outside_change,
        'total_change_pixels': total_change, 'changed_ratio': changed_ratio,
        'layer_replay_mismatch_pixels': replay_mismatch,
        'layer_outside_mask_pixels': layer_outside,
        'meta_requested_mode': meta.get('requested_mode'),
        'meta_used': meta.get('used'), 'meta_accepted': meta.get('accepted'),
    }
