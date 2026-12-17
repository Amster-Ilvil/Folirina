"""Final Direct editable-layer contract, independent of any renderer.

Arrays in memory: BGR base/final, straight RGBA overlays. PNG files: BGRA
when decoded by OpenCV. Only already-approved transfer pixels may be repaired.
"""
from pathlib import Path
import cv2
import numpy as np


def over(base, rgba):
    # integer round-to-nearest straight-alpha source-over, opaque destination.
    a = rgba[..., 3:4].astype(np.uint16)
    b = base.astype(np.uint16)
    t = rgba[..., :3][..., ::-1].astype(np.uint16)
    return ((t*a + b*(255-a) + 127)//255).astype(np.uint8)


def finalize_direct_layers(target, base, final, rgba, approved, text):
    shape = target.shape[:2]
    if any(x.shape != target.shape or x.dtype != np.uint8 for x in (base, final)):
        raise ValueError('Direct layer raster shape/dtype mismatch')
    if rgba is None:
        rgba = np.zeros((*shape, 4), np.uint8)
    if rgba.shape != (*shape, 4) or text.shape != rgba.shape or approved.shape != shape:
        raise ValueError('Direct layer shape mismatch')
    rgba = rgba.copy()
    replay = over(over(base, rgba), text)
    bad = np.any(replay != final, axis=2)
    # Never enlarge transfer authority, or flatten independent editable text.
    # A raster correction is allowed only inside the already approved patch.
    repair = bad & (approved > 0) & (text[..., 3] == 0)
    rgba[repair, :3] = final[repair, ::-1]
    rgba[repair, 3] = 255
    after = np.any(over(over(base, rgba), text) != final, axis=2)
    return rgba, {'schema':'folirina.direct_layer_contract.v1',
                  'initial_mismatch_pixels':int(bad.sum()),
                  'reconciled_patch_pixels':int(repair.sum()),
                  'remaining_mismatch_pixels':int(after.sum()),
                  'pass':not bool(after.any())}


def validate_saved_direct_layers(root):
    root = Path(root)
    issues = []
    def read(name, mode):
        p = root/name
        a = cv2.imread(str(p), mode) if p.is_file() else None
        if a is None: issues.append('missing_or_invalid:'+name)
        return a
    base = read('target_clean_base.png', cv2.IMREAD_COLOR)
    final = read('final.png', cv2.IMREAD_COLOR)
    top = read('direct_patch_layer.png', cv2.IMREAD_UNCHANGED)
    text = read('text_layer.png', cv2.IMREAD_UNCHANGED)
    target = read('target_original.png', cv2.IMREAD_COLOR)
    patch = read('direct_patch_regions.png', cv2.IMREAD_GRAYSCALE)
    clear = read('target_clear_mask.png', cv2.IMREAD_GRAYSCALE)
    auxiliary = []
    for name in ('clear_mask.png', 'koharu_text_clear_mask.png'):
        if (root/name).is_file(): auxiliary.append(read(name, cv2.IMREAD_GRAYSCALE))
    count = outside = layer_outside = base_outside = None
    if not issues:
        if base.shape != final.shape or target.shape != final.shape or top.shape != (*base.shape[:2],4) or text.shape != top.shape or top.dtype != np.uint8 or text.dtype != np.uint8 or any(m.shape != base.shape[:2] for m in (patch, clear, *auxiliary)):
            issues.append('shape_or_dtype_mismatch')
        else:
            replay = over(over(base, top[..., [2,1,0,3]]), text[..., [2,1,0,3]])
            count = int(np.any(replay != final, axis=2).sum())
            if count: issues.append('layer_replay_mismatch:'+str(count))
            allowed = (patch>0) | (clear>0) | (text[...,3]>0)
            for mask in auxiliary: allowed |= mask>0
            outside = int((np.any(final!=target,axis=2)&~allowed).sum())
            layer_outside = int(((top[...,3]>0)&(patch==0)).sum())
            base_outside = int((np.any(base!=target,axis=2)&~allowed).sum())
            if outside: issues.append('final_outside_saved_authority:'+str(outside))
            if layer_outside: issues.append('layer_outside_patch:'+str(layer_outside))
            if base_outside: issues.append('base_outside_saved_authority:'+str(base_outside))
    return {'pass':not issues, 'issues':issues, 'mismatch_pixels':count,
            'outside_changed_pixels':outside, 'layer_outside_patch_pixels':layer_outside,
            'base_outside_saved_authority_pixels':base_outside}
