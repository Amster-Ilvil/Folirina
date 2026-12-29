"""Explicitly approved whole-area composition for the stand-alone roundtrip."""
from __future__ import annotations

import hashlib
import json
import re

import cv2 as cv
import numpy as np
from PIL import Image

from .roundtrip_composite import apply
from .roundtrip_geometry import is_polygon, validate
from .roundtrip_review_scopes import _scope, scope_contains


FEATHER_PX = 3.0
TOKEN_FORMAT = re.compile(r'[0-9a-f]{32}')


def _export_stencil(regions):
    """Project review-enriched regions onto the fields that define PNG alpha."""
    result=[]
    for region in regions:
        shape=region.get('shape') or region.get('bbox_xyxy')
        item={
            'id':region.get('id'),
            'focus_review':bool(region.get('focus_review')),
            'bbox_xyxy':region.get('bbox_xyxy'),
            'gemini_context_bbox_xyxy':region.get('gemini_context_bbox_xyxy'),
            'shape':shape,
            'export_kind':region.get('export_kind'),
        }
        if region.get('export_kind'):
            item['export_outline']=region.get('export_outline')
            item['export_margin']=region.get('export_margin',4)
        result.append(item)
    return result


def verify_export(src, data, export_file, manifest_file, *, allow_donor_only=False):
    """Read and verify the original stencil contract; never infer alpha from RGB."""
    height, width = src.shape[:2]
    try:
        raw = manifest_file.read_bytes()
        meta = json.loads(raw)
        source_regions=meta.get('regions',[])
        review_regions=list(data['regions'])
        donor_only=[r for r in review_regions if r.get('donor_only')]
        if donor_only:
            source_ids={r['id'] for r in source_regions}
            ids=[r['id'] for r in review_regions]
            if (not allow_donor_only or len(set(ids))!=len(ids)
                    or any(r.get('donor_only') is not True or r['id'] in source_ids
                           or not re.fullmatch(r'd[1-9][0-9]*',r['id'])
                           or r.get('split_parent') or r.get('focus_review')
                           or r.get('export_outline') for r in donor_only)):
                raise ValueError('纯译字选区仅用于经核验的整页清底回贴。')
            review_regions=[r for r in review_regions if not r.get('donor_only')]

        if any(r.get('split_parent') for r in review_regions):
            # Split geometry is a review-only refinement, not proof of a larger
            # stencil. Collapse it against the immutable original export.
            parents={r['id']:r for r in source_regions}
            verified=[]; seen=set()
            for r in review_regions:
                parent=r.get('split_parent')
                if not parent:
                    if r['id'] in seen:raise ValueError('导出区域重复。')
                    seen.add(r['id']);verified.append(r);continue
                prior=parents.get(parent)
                if not prior or not scope_contains(prior.get('shape') or prior['bbox_xyxy'],r['shape']):
                    raise ValueError('拆分范围不能超出原始检测框。')
                if parent not in seen:
                    seen.add(parent);verified.append(prior)
            review_regions=verified
        if (meta.get('source_sha256') != data['source_sha256']
                or meta.get('width') != width or meta.get('height') != height
                or _export_stencil(meta.get('regions',[])) != _export_stencil(review_regions)):
            raise ValueError('透明导出清单已经变化，请打开原导出清单并重新配准。')
        with export_file.open('rb') as stream:
            digest = hashlib.file_digest(stream, 'sha256').hexdigest()
            if digest != meta.get('export_sha256') or data.get('export_sha256', digest) != digest:
                raise ValueError('透明导出 PNG 已变化，请重新导出并导入相应回传图。')
            stream.seek(0)
            with Image.open(stream) as im:
                if im.format != 'PNG' or im.mode != 'RGBA' or im.size != (width, height):
                    raise ValueError('整块回贴需要本页原尺寸的透明导出 PNG。')
                pixels = np.asarray(im)
    except (OSError, KeyError, TypeError, AttributeError) as exc:
        raise ValueError('找不到可核验的透明导出 PNG 与清单，不能执行整块回贴。') from exc
    from .roundtrip_registration import _support
    expected = _support(src, meta['regions'])
    observed=pixels[:,:,3]
    if expected is None or not np.isin(observed,[0,255]).all():
        raise ValueError('透明导出轮廓与原清单不符，不能执行整块回贴。')
    coverage=observed==255
    computed=expected==255
    if not np.array_equal(computed,coverage):
        # Different OpenCV builds can rasterize a saved polygon's edge
        # one pixel differently. The exact archived PNG already passed
        # manifest SHA; never broaden its actual alpha to the local raster.
        diff=computed^coverage
        union=computed|coverage
        erode=lambda m: cv.erode(m.astype(np.uint8),cv.getStructuringElement(cv.MORPH_CROSS,(3,3)),
                                 borderType=cv.BORDER_CONSTANT,borderValue=0)>0
        inner=erode(computed)|erode(coverage)
        if diff.sum() > max(0, .001*union.sum()) or np.any(diff&inner):
            raise ValueError('透明导出轮廓与原清单不符，不能执行整块回贴。')
    # A fully cleaned plate (empty bubbles, no retained SFX) legitimately
    # has zero detector regions and an empty stencil; the manifest/SHA
    # checks above already prove the export contract.  Only a non-empty
    # stencil must carry the original pixels.
    if coverage.any() and not np.array_equal(pixels[:, :, :3][coverage], src[coverage]):
        raise ValueError('透明导出图与原图像素不一致，不能执行整块回贴。')
    if not coverage.any() and source_regions:
        raise ValueError('透明导出图与原图像素不一致，不能执行整块回贴。')
    return coverage, digest, hashlib.sha256(raw).hexdigest()


def verified_shared_bubble(regions, members, width, height):
    """Return the same original Koharu polygon only when it covers every selected scope."""
    keys = [m['id'] for m in members]
    if len(keys) < 2 or len(set(keys)) != len(keys):
        return None
    entries = {r['id']: r for r in regions}
    outline = None
    for member in members:
        row = entries.get(member['id'], {})
        shape = row.get('export_outline')
        if row.get('export_kind') != 'koharu_bubble' or row.get('focus_review') or not is_polygon(shape):
            return None
        if outline is None:
            try:
                outline = validate(shape, width, height)
            except ValueError:
                return None
        elif [list(p) for p in shape] != outline:
            return None
        if not all(scope_contains(outline, member[k]) for k in ('clear', 'donor')):
            return None
    return outline


def _merge_connected(parts):
    # The bounding rectangle only limits allocation; authorization is the
    # exact mask union, with concavities and holes retained.
    left = min(box[0] for box, _ in parts)
    top = min(box[1] for box, _ in parts)
    right = max(box[2] for box, _ in parts)
    bottom = max(box[3] for box, _ in parts)
    union = np.zeros((bottom - top, right - left), dtype=bool)
    _, first = parts[0]
    x, y, u, v = parts[0][0]
    union[y-top:v-top, x-left:u-left] |= first
    todo = list(parts[1:])
    while todo:
        pending = []
        for (x, y, u, v), mask in todo:
            local = union[y-top:v-top, x-left:u-left]
            if (local & mask).any():
                local |= mask
            else:
                pending.append(((x, y, u, v), mask))
        if len(pending) == len(todo):
            raise ValueError('整块回贴组的成员必须互相重叠连通，请确认后重新分组。')
        todo = pending
    return np.s_[top:bottom, left:right], union


def apply_whole_areas(src, aligned, regions, reviews, coverage):
    """Honor explicitly grouped scopes and keep every other approved scope intact."""
    height, width = src.shape[:2]
    valid = {r['id']: not r.get('focus_review') for r in regions}
    checked = set()
    groups = {}
    individual = []
    for row in reviews:
        key = row['id']
        if key in checked or key not in valid:
            raise ValueError('复核成员缺失或重复，不能执行整块回贴。')
        checked.add(key)
        if 'whole_area' not in row:
            individual.append(row)
            continue
        token = row['whole_area']
        if not isinstance(token, str) or TOKEN_FORMAT.fullmatch(token) is None:
            raise ValueError('整块回贴分组标识无效，请重新确认范围。')
        if not valid[key]:
            raise ValueError('未导出的区域不能加入整块回贴。')
        groups.setdefault(token, []).append(row)

    occupied = np.zeros((height, width), dtype=bool)
    planned = []
    for token, members in groups.items():
        if len(members) < 2:
            raise ValueError('整块回贴的每组至少需要两个已确认的成员。')
        mode = members[0].get('whole_area_scope', 'mask_union')
        if mode not in ('mask_union', 'bubble_outline') or any(
                r.get('whole_area_scope', 'mask_union') != mode for r in members):
            raise ValueError('整块回贴组使用了不同的范围，请重新确认。')
        outline = None
        if mode == 'bubble_outline':
            outline = verified_shared_bubble(regions, members, width, height)
            if outline is None:
                raise ValueError('只有同属一个已导出的 Koharu 气泡，且旧字和译字范围均在轮廓内，才可整气泡回贴。')
            (x,y,u,v), mask = _scope(dict(clear=outline,donor=outline), width, height)
            cut = np.s_[y:v,x:u]
        else:
            cut, mask = _merge_connected([_scope(row, width, height) for row in members])
        if (mask & ~coverage[cut]).any():
            raise ValueError('整块回贴范围超出透明导出的有效区域；请缩小或重新导出。')
        if (occupied[cut] & mask).any():
            raise ValueError('整块回贴组之间重叠；请合并为一个组或缩小范围。')
        occupied[cut] |= mask
        planned.append((token, cut, mask, [r['id'] for r in members], mode, outline))

    # Check before apply(): a conflicting LaMa job must not start its worker.
    for row in individual:
        (x,y,u,v), mask = _scope(row, width, height)
        if (occupied[y:v, x:u] & mask).any():
            raise ValueError('整块回贴组与单独复核区域重叠；请检查勾选。')

    final, auth, entries = apply(src, aligned, regions, individual, coverage=coverage) if individual else (
        src.copy(), np.zeros((height, width), dtype=bool), [])
    for token, cut, mask, ids, mode, outline in planned:
        # Pad with zeros so feather distance is measured from real boundaries,
        # not accidentally infinity at the edge of the cropped allocation.
        padded = np.pad(mask.astype(np.uint8), 1)
        dist = cv.distanceTransform(padded, cv.DIST_L2, 5)[1:-1, 1:-1]
        weight = np.minimum(dist[mask] / FEATHER_PX, 1.0)[:, None]
        weight = weight * weight * (3 - 2 * weight)
        original = src[cut][mask]
        translated = aligned[cut][mask]
        changed = np.rint(original * (1 - weight) + translated * weight).astype(np.uint8)
        final[cut][mask] = changed
        auth[cut] |= mask
        entries.append(dict(id=token, mode='whole_area', scope=mode, members=ids,
                            **({'outline': outline} if outline else {}),
                            authorized_px=int(mask.sum()),
                            changed_px=int(np.any(changed != original, axis=1).sum()),
                            feather_px=FEATHER_PX))
    return final, auth, entries
