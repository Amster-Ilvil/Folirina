"""Rebuild original backgrounds and independently lift ink from white returns."""
from __future__ import annotations

import cv2 as cv
import numpy as np

from .manual_ink_transfer import decode_ink_planes, ink_transfer
from .manual_raster import apply_action, bitmap_selection, selection_mask
from .roundtrip_composite import mask_for
from .roundtrip_color_cleanup import recover_original_rim, restore_colored_plane, restore_verified_tone
from .roundtrip_geometry import bounds, is_polygon
from .roundtrip_lama import run_lama
from .roundtrip_registration import white_layer_bubble
from .roundtrip_translation_guide import RedrawnOutline, added_outline, open_region


def _grow(mask, radius):
    kernel = cv.getStructuringElement(cv.MORPH_ELLIPSE, (2*radius+1,)*2)
    return cv.dilate(mask.astype(np.uint8), kernel) > 0


def validated_paste_offset(value):
    if (not isinstance(value, (list, tuple)) or len(value) != 2
            or any(type(v) is not int or abs(v) > 1024 for v in value)):
        raise ValueError('译字偏移须为 ±1024 px 内的整数。')
    return tuple(value)


def validated_paste_scale(value):
    if type(value) is not int or not 50 <= value <= 160:
        raise ValueError('译字大小必须是 50%–160% 的整数。')
    return value


def _mask_bounds(mask):
    y,x=np.nonzero(mask)
    if not len(x):
        raise ValueError('没有可缩放的译字。')
    return int(x.min()),int(y.min()),int(x.max()+1),int(y.max()+1)


def scaled_box(box, pivot, offset, percent):
    x,y,u,v=box
    cx,cy=pivot
    dx,dy=offset
    f=percent/100
    a,b=round(cx+(x-cx)*f+dx),round(cy+(y-cy)*f+dy)
    return a,b,a+max(1,round((u-x)*f)),b+max(1,round((v-y)*f))


def _resize_patch(value, target, percent):
    w,h=target[2]-target[0],target[3]-target[1]
    return cv.resize(value,(w,h),interpolation=cv.INTER_AREA if percent<100 else cv.INTER_LINEAR)


def _shift(image, offset, fill):
    dx, dy = offset
    h, w = image.shape[:2]
    out = np.full_like(image, fill)
    if abs(dx) < w and abs(dy) < h:
        l, t = max(0, -dx), max(0, -dy)
        r, b = min(w, w-dx), min(h, h-dy)
        out[t+dy:b+dy,l+dx:r+dx] = image[t:b,l:r]
    return out


def _inside_components(seed, scope):
    """Select complete strokes and exclude lines crossing the reviewed area."""
    n, labels, stats, _ = cv.connectedComponentsWithStats(seed.astype(np.uint8))
    inside = np.bincount(labels[scope], minlength=n)
    width, height, size = stats[:, 2:].T
    valid = ((inside == size) & (size >= 2) & (size <= 6000)
             & ~((np.maximum(width, height) >= 70) & (np.minimum(width, height) <= 5)))
    valid[0] = False
    return valid[labels]


def _color_plan(source, donor, old, new, support):
    a, b = [cv.cvtColor(image, cv.COLOR_RGB2HSV) for image in (source, donor)]
    sample = new & support & (b[:, :, 1] > 90)
    if sample.sum() < 24 or sample.sum() < .64*support.sum():
        return None
    hue = int(np.median(b[:, :, 0][sample]))

    def matching(hsv, saturation):
        diff = np.abs(hsv[:, :, 0].astype(np.int16)-hue)
        return (np.minimum(diff, 180-diff) <= 10) & (hsv[:, :, 1] >= saturation)

    seed = _inside_components(matching(a, 62), old)
    colored = support & matching(b, 55)
    if seed.sum() < 24 or seed.sum() > .24*old.sum() or colored.sum() < .68*support.sum():
        raise ValueError('原图与回传的彩色笔画难以独立确认')
    color = np.median(donor[sample], axis=0).astype(np.uint8)
    return _grow(seed, 4) & old, colored, color, int(cv.cvtColor(color[None, None], cv.COLOR_RGB2GRAY)[0, 0])


def _plan_region(source, donor, coverage, region, review, *, bubble, automatic, guard_out=None, ink_allow=None):
    original_gray, return_gray = [cv.cvtColor(image, cv.COLOR_RGB2GRAY) for image in (source, donor)]
    h, w = coverage.shape
    if automatic and bubble:
        polygon = mask_for(source.shape, region['export_outline']) > 0
        x, y, u, v = region['bbox_xyxy']
        match = white_layer_bubble(original_gray, return_gray, polygon, ((y+v)//2, (x+u)//2))
        if match is None:
            raise ValueError('气泡位置或边框不一致')
        interior, _ = match
        old = new = ~_grow(~interior, 3) & coverage
    else:
        old = mask_for(source.shape, review['clear']) > 0
        new = mask_for(source.shape, review['donor']) > 0
        if not automatic and (np.any(old & ~coverage)
                              or np.any(new & ~(coverage if ink_allow is None else ink_allow))):
            raise ValueError('手动选区超出授权范围：只能少量扩展译字，不能扩展清字')
        old &= coverage
        new &= coverage if ink_allow is None else ink_allow
        if automatic:
            if region.get('export_kind') == 'koharu_bubble':
                raise ValueError('气泡边框未通过定位核验')
            # The export includes a small context margin for antialiasing and
            # translated strokes. Never use it to enlarge the original erase.
            old = _grow(old, 5) & coverage
            new = _grow(new, 12) & coverage
    if guard_out is not None:
        guard_out['repair'] = old.copy()
    if min(old.sum(), new.sum()) < 40 or min(h, w) < 8:
        raise ValueError('清字框或取字框缺少导出像素')

    if np.mean(donor.min(axis=2)[new] >= 228) < .48:
        raise ValueError('回传框内含大面积背景')
    seed = return_gray <= 197
    _, labels, stats, _ = cv.connectedComponentsWithStats(seed.astype(np.uint8))
    inside = np.bincount(labels[new], minlength=len(stats))
    sizes = stats[:, 4]
    # Detect a word bisected by a selection. Never silently drop only the
    # crossing stroke while committing the rest of the translation.
    short = np.maximum(stats[:, 2],stats[:, 3]) < max(55,round(min(new.shape)*.5))
    clipped = short & (inside >= 4) & (inside < sizes) & (sizes >= 8) & (sizes <= 1800)
    clipped[0] = False
    if clipped.any():
        raise ValueError('译字被取字框截断，请重画取字框后确认')
    glyphs = _inside_components(seed, new)
    if glyphs.sum() < 16 or glyphs.sum() > .38*new.sum():
        raise ValueError('回传框内没有可靠译字')
    old_dark = _inside_components(original_gray <= 145, old)
    new_only = glyphs & ~_grow(old_dark, 2)
    if new_only.sum() < max(9, .06*glyphs.sum()):
        raise ValueError('回传字形没有足够变化')

    base = np.array([20, 20, 20], np.uint8)
    colored = _color_plan(source, donor, old, new, glyphs)
    if colored is not None:
        clean, glyphs, color, low = colored
        return clean, glyphs, new, color, low, 0, 'color'
    manual_outline = (not automatic and review.get('approved') and is_polygon(review['clear'])
                      and old.sum() <= 36000 and np.count_nonzero((original_gray < 135) & old) >= 16
                      and np.count_nonzero((original_gray >= 215) & old) >= 18)
    if old_dark.sum() < 16 and not manual_outline:
        raise ValueError('原字无法与背景分离')

    # Bright, neutral interiors can use just the old dark strokes.
    flat = (original_gray >= 230) & (np.ptp(source, axis=2) <= 16)
    if old_dark.sum() >= 16 and np.mean(flat[old]) >= .63:
        return _grow(old_dark, 3) & old, glyphs, new, base, 34, 0, 'paper'
    if manual_outline:
        return old, glyphs, new, base, 34, 2, 'outline'

    # On colored backgrounds, white outlining must be supported by the
    # source itself. Avoid guessing a cleanup mask over faces or large art.
    white = (original_gray >= 220) & (np.ptp(source, axis=2) <= 23)
    rim = white & _grow(old_dark, 8) & old
    eligible = old_dark & _grow(rim, 5)
    crossing = (original_gray <= 145) & old & ~_grow(old_dark, 2)
    near_translation = _grow(glyphs, 5)
    if (eligible.sum() < .75*old_dark.sum()
            or np.mean(crossing[near_translation]) > .095
            or np.percentile(original_gray[old & ~crossing], 40) < 166
            or rim.sum() < max(24, .18*old_dark.sum())):
        raise ValueError('原字与彩色画面相连，需独立圈选')
    clean = (_grow(eligible, 3) | _grow(rim, 2)) & old
    if clean.sum() > .65*old.sum():
        raise ValueError('清字范围覆盖太多原画')
    # Keep expansion pixel-specific and inside the approved/exported region.
    rim_scope = (_grow(old, 4) & coverage) if automatic and not bubble else old
    clean = recover_original_rim(source, clean, rim_scope, eligible)
    return clean, glyphs, new, base, 34, 2, 'outline'


def _contained(region, regions):
    x, y, u, v = region['bbox_xyxy']
    area = (u-x)*(v-y)
    for other in regions:
        if other is region or other['label'] != region['label']:
            continue
        a, b, c, d = other['bbox_xyxy']
        overlap = max(0, min(u,c)-max(x,a))*max(0, min(v,d)-max(y,b))
        if overlap >= .94*area and (c-a)*(d-b) >= 1.20*area:
            return True
    return False


def _restore_flat_color(source, repaired, old):
    # Use original witnesses when they agree on both sides of a thin erased
    # line. Keep the model reconstruction wherever the background is mixed.
    kernel = (25, 1)
    allowed = (~_grow(old, 2)).astype(np.float32)
    colors = source.astype(np.float32)
    box = lambda x, anchor: cv.boxFilter(x, -1, kernel, anchor=anchor, normalize=False)
    left, right = [(box(colors*allowed[:, :, None], p)
                    / np.maximum(1, box(allowed, p)[:, :, None]), box(allowed, p))
                   for p in ((24, 0), (0, 0))]
    tone = .5*(left[0]+right[0])
    replace = (old & (left[1] >= 8) & (right[1] >= 8)
               & (np.abs(left[0]-right[0]).max(axis=2) <= 9)
               & (np.abs(repaired-tone).max(axis=2) >= 6))
    repaired[replace] = np.rint(tone[replace]).astype(np.uint8)


def prepare_white_layer(source, donor, coverage, regions, reviews, anchors, *, automatic, early=None, imported=None, sparse_proof=False):
    """Batch real LaMa cleanup and reuse the region editor's glyph compositor."""
    if imported is not None and (imported.shape != source.shape or imported.dtype != source.dtype):
        raise ValueError('手动清底图尺寸或颜色格式不匹配。')
    registry = {r['id']: r for r in regions}
    from .roundtrip_detect_clean import FREE_KEY, FREE_LABEL, NATIVE_ID, NATIVE_LABEL
    native = early is not None and early.get('native') == NATIVE_ID
    plans, pending, guards, placements, scales = [], {}, {}, {}, {}
    used = np.zeros(coverage.shape, bool)
    clear = np.zeros_like(used)
    h, w = coverage.shape

    def priority(review):
        region = registry[review['id']]
        x, y, u, v = region['bbox_xyxy']
        return (not review.get('approved'), review['id'] not in anchors, -(u-x)*(v-y))

    for row in sorted(reviews, key=priority):
        key = row['id']
        region = registry[key]
        shape = region.get('shape', region['bbox_xyxy'])
        use_default = (row.get('origin') == 'koharu'
                       and row['clear'] == row['donor'] == shape)
        try:
            if row.get('whole_area') or region.get('focus_review'):
                raise ValueError('白底文字图需要分别确认原字和译字')
            if row['kind'] != 'layered_ink':
                raise ValueError('请选择「原底融合 / 只贴译字」')
            if automatic and not row.get('approved') and use_default and key not in anchors and _contained(region, regions):
                raise ValueError('此框是较大文字框的一部分，请按整组复核')
            if open_region(region):
                check_box=region['bbox_xyxy'] if use_default else bounds(row['donor'])
                permit=None if use_default else (mask_for(source.shape,row['donor'])!=0)&coverage
                if added_outline(source,donor,check_box,allowed=permit):
                    raise RedrawnOutline('开放文字周围出现新增气泡框，请圈内取字后再回贴')
            if sparse_proof and key not in anchors and (use_default or not row.get('approved')):
                # Sparse geometry certifies the page, not a redrawn local area.
                pending[key] = '未通过单框定位核验，请调整清字框和取字框后确认'
                continue
            # Make the ROI local. Both shapes keep page coordinates in saved reviews.
            boxes = [bounds(row['clear']), bounds(row['donor'])]
            boxes.append(region['gemini_context_bbox_xyxy'])
            x = max(0, min(box[0] for box in boxes)-10)
            y = max(0, min(box[1] for box in boxes)-10)
            u = min(w, max(box[2] for box in boxes)+10)
            v = min(h, max(box[3] for box in boxes)+10)
            if (u-x)*(v-y) > 240000:
                raise ValueError('请缩小到一个文字组')
            crop = np.s_[y:v, x:u]

            def local(shape):
                return (np.asarray(shape, np.int32)-([x,y,x,y] if np.ndim(shape)==1 else [x,y])).tolist()

            local_region = dict(region, bbox_xyxy=local(region['bbox_xyxy']))
            if region.get('export_outline'):
                local_region['export_outline'] = local(region['export_outline'])
            local_review = dict(row, clear=local(row['clear']), donor=local(row['donor']))
            guard = {}
            ink_allow = None
            requested = mask_for(source[crop].shape,local_review['donor']) > 0
            overspill = requested & ~coverage[crop]
            if overspill.any() and not use_default:
                if imported is None or not row.get('approved') or not open_region(region):
                    raise ValueError('只有手动清底图上的开放文字，重画取字框并复核后，才可扩展译字')
                own = mask_for(source[crop].shape,local(shape)) > 0
                if np.any(overspill & ~_grow(own,24)) or np.any(overspill & used[crop]):
                    raise ValueError('取字范围超过本框周边 24 像素，或与他框相交')
                blocked = np.zeros_like(requested)
                for peer in regions:
                    if peer is region:
                        continue
                    other = peer.get('export_outline') or peer.get('shape') or peer['bbox_xyxy']
                    a,b,c,d = bounds(other)
                    if a<u and c>x and b<v and d>y:
                        if is_polygon(other):
                            blocked |= mask_for(source[crop].shape,local(other)) > 0
                        else:
                            blocked[max(b,y)-y:min(d,v)-y,max(a,x)-x:min(c,u)-x] = True
                if np.any(overspill & _grow(blocked,2)):
                    raise ValueError('译字扩展触及相邻文字框，不能回贴')
                plategray=cv.cvtColor(imported[crop],cv.COLOR_RGB2GRAY)
                plateedge=cv.morphologyEx(plategray,cv.MORPH_GRADIENT,np.ones((3,3),np.uint8))>22
                if np.any((_grow(plateedge,1) & overspill)
                          & _grow(cv.cvtColor(donor[crop],cv.COLOR_RGB2GRAY)<210,3)):
                    raise ValueError('扩展文字会覆盖清底图的边线，请缩小取字框')
                ink_allow = coverage[crop] | (overspill & ~blocked)
            old, glyphs, new, color, low, halo, style = _plan_region(
                source[crop], donor[crop], coverage[crop], local_region, local_review,
                bubble=key in anchors, automatic=use_default, guard_out=guard, ink_allow=ink_allow)
            # A separately movable destination is authorized only inside its
            # own original export footprint, never another region's stencil.
            from .roundtrip_focus import focus_alpha
            ax,ay,bx,by=region['gemini_context_bbox_xyxy']
            placement = np.zeros_like(new)
            footprint = focus_alpha(region, shape, (ax,ay,bx,by), w,h) > 0
            placement[ay-y:by-y,ax-x:bx-x] = footprint
            placement &= coverage[crop]
            if region.get('export_outline'):
                placement &= ~_grow(~(mask_for(source[crop].shape,local_region['export_outline'])>0),3)
            offset = validated_paste_offset(row.get('paste_offset',(0,0)))
            scale=validated_paste_scale(row.get('paste_scale',100))
            if ink_allow is not None and (offset != (0,0) or scale != 100):
                raise ValueError("扩展取字前请先恢复译字原位和 100% 大小")
            if native:
                labels=early['early_labels'][crop]
                support=((labels==NATIVE_LABEL)&guard['repair']&coverage[crop]) | (labels==FREE_LABEL)
                # Coverage is a minimum evidence check, not proof all ink
                # was erased. Leave poorly supported areas in review.
                if (support&old).sum()<max(1,.35*old.sum()):
                    raise ValueError('已选区域缺少足够 Koharu 原生清底证据，请先用原生笔刷补修')
                old=support & guard['repair'] & coverage[crop]
            scope = old | (_grow(glyphs, 3+halo) & new)
            if np.any(used[crop] & scope):
                raise ValueError('与已选原字或译字范围重叠')
        except RedrawnOutline as exc:
            pending[key] = str(exc)
            continue
        except ValueError as exc:
            if row.get('approved') or not automatic:
                raise ValueError(f'{key}：{exc}') from exc
            pending[key] = str(exc)
            continue
        used[crop] |= scope
        clear[crop] |= old
        guards[key] = (crop, guard['repair'])
        placements[key] = (placement, offset)
        scales[key]=scale
        plans.append((key, crop, old, glyphs, new, color, low, halo, style))

    if not plans:
        detail = next(iter(pending.values()), '没有可处理的框')
        raise ValueError(f'没有能可靠回贴的字形：{detail}')
    if imported is not None:
        # This whole plate was explicitly chosen by the user. Glyph locations
        # still come from the original and the registered return, not the plate.
        changed=np.any(imported!=source,axis=2)
        return {'cleaned':imported.copy(),'clear':changed,'plans':plans,'pending':pending,
                'guards':guards,'placements':placements,'scales':scales,'toned':dict.fromkeys((p[0] for p in plans),0),
                'inference':{'real_inference':False,'backend':'manual-clean-plate'},
                'proof_coverage':coverage.copy(),
                'fixes':[],'detection_reused_pixels':0,'detection_fix_actions':[],
                'fix_mask':np.zeros_like(clear)}
    reused = np.zeros_like(clear)
    base = source.copy() if early is not None else source
    reused_actions = []
    if early is not None:
        reused|=early['early_labels']==FREE_LABEL
        for key,crop,*_ in plans:
            entry=early['keys'].get(key)
            if entry is None:continue
            part=(early['early_labels'][crop]==entry[0]) & guards[key][1] & coverage[crop]
            extra=early.get('expanded',{}).get(key)
            if extra is not None:
                from .roundtrip_repair_scope import put_mask
                extra_crop,manual=extra
                allowed=put_mask(np.zeros_like(part),crop,manual,extra_crop)
                part |= allowed & (early['early_labels'][crop]==entry[0]) & coverage[crop]
            reused[crop]|=part
        if native:
            # Plans have already limited native writes to the authorized
            # regions. Unmatched native areas remain identical to the scan.
            reused |= clear
        base[reused]=early['prepared']['cleaned'][reused]
        if reused.any():
            reused_actions=[a for a in early['prepared']['fixes'] if a.get('id')==FREE_KEY or any(p[0]==a.get('id') for p in plans)]
    remaining = clear & ~reused
    if remaining.any():
        cleaned, inference = run_lama(base, remaining)
        if not inference.get('real_inference') or np.any(cleaned[~remaining] != base[~remaining]):
            raise RuntimeError('LaMa 清字未通过像素核验')
    else:
        cleaned, inference = base, {'real_inference':True, 'backend':('koharu-native-v1' if native else 'verified-detection-lama')}
    clear |= reused
    toned = {}
    for key, crop, old, _glyphs, _new, _color, _low, _halo, style in plans:
        old = old & ~reused[crop]
        if not old.any():
            toned[key]=0;continue
        if style == 'color':
            _restore_flat_color(source[crop], cleaned[crop], old)
        count = restore_verified_tone(source[crop], cleaned[crop], old)
        if style in {'color', 'outline'}:
            count += restore_colored_plane(source[crop], cleaned[crop], old)
        toned[key] = count
    return {'cleaned':cleaned, 'clear':clear, 'plans':plans, 'pending':pending,
            'guards':guards, 'placements':placements, 'scales':scales, 'toned':toned, 'inference':inference, 'fixes':[],
            'detection_reused_pixels':int(reused.sum()),'detection_fix_actions':reused_actions,
            'fix_mask':np.zeros_like(clear)}


def render_white_layer(source, donor, prepared):
    """Apply only verified per-region ink; geometry never re-erases the backing image."""
    final=prepared['cleaned'].copy()
    write=(prepared['clear'] | prepared['fix_mask']).copy()
    touched=np.zeros_like(write)
    entries=[]; jobs=[]
    altered=False
    for key,crop,old,glyphs,new,color,low,halo,style in prepared['plans']:
        ink=_grow(glyphs,3+halo)&new
        use=_grow(glyphs,2)&new
        allowed,offset=prepared.get('placements',{}).get(key,(new,(0,0)))
        scale=validated_paste_scale(prepared.get('scales',{}).get(key,100))
        transformed=(offset!=(0,0) or scale!=100)
        safe=ink
        mapping=None
        if transformed:
            altered=True
            if 'proof_coverage' in prepared and np.any(new & ~prepared['proof_coverage'][crop]):
                raise ValueError('已扩展的取字框不能同时移动或缩放，请先缩回取字框。')
            if scale==100:
                safe=_shift(ink,offset,False)
                if safe.sum()!=ink.sum():
                    raise ValueError(f'{key}：译字或描边超出本区原导出范围，请往回移。')
            else:
                xx,yy,uu,vv=_mask_bounds(glyphs)
                a,b,c,d=_mask_bounds(ink)
                source_box=np.s_[b:d,a:c]
                target=scaled_box((a,b,c,d),((xx+uu)/2,(yy+vv)/2),offset,scale)
                x,y,u,v=target
                if x<0 or y<0 or u>ink.shape[1] or v>ink.shape[0]:
                    raise ValueError(f'{key}：缩放会切掉译字，请缩小或移回。')
                destination=np.s_[y:v,x:u]
                safe=np.zeros_like(ink)
                safe[destination]=_resize_patch(ink[source_box].astype(np.float32),target,scale)>0
                mapping=(source_box,destination,target)
            if np.any(safe & ~allowed):
                raise ValueError(f'{key}：译字或描边超出本区原导出范围，请往回移或缩小。')
        jobs.append((key,crop,old,glyphs,new,color,low,halo,style,ink,use,safe,mapping,offset,scale))
    if altered:
        for key,crop,old,_,_,_,_,_,_,_,_,safe,_,_,_ in jobs:
            scope=old|safe
            if np.any(touched[crop]&scope):
                raise ValueError(f'{key}：译字与其它复核区重叠，请往回移或缩小。')
            touched[crop]|=scope
    for key,crop,old,glyphs,new,color,low,halo,style,ink,use,safe,mapping,offset,scale in jobs:
        sampled=donor[crop]
        before=np.ascontiguousarray(final[crop][:,:,::-1])
        if mapping is None:
            if offset!=(0,0):
                sampled=_shift(sampled,offset,255)
                use=_shift(use,offset,False)
            action=ink_transfer(before,np.ascontiguousarray(sampled[:,:,::-1]),
                                bitmap_selection(safe),support=use,valid=safe,
                                color=tuple(int(c) for c in color[::-1]),low=min(low,180),high=226,
                                halo_radius=halo)
            final[crop]=apply_action(before,action)[:,:,::-1]
            pasted=selection_mask(before.shape,action['selection'])
            if 'proof_coverage' in prepared and style=='outline':
                sat=np.ptp(sampled,axis=2)
                chroma=pasted&_shift(_grow(glyphs,2),offset,False)&(sat>=18)
                if chroma.any():
                    weight=np.clip((sat[chroma].astype(np.float32)-18)/48,0,1)[:,None]
                    final[crop][chroma]=np.rint(final[crop][chroma]*(1-weight)+sampled[chroma]*weight).astype(np.uint8)
        else:
            # Lift the proven original alpha/outline before resizing (no white
            # donor paper is resampled into the page).
            action=ink_transfer(before,np.ascontiguousarray(sampled[:,:,::-1]),
                                bitmap_selection(ink),support=use,valid=new,
                                color=tuple(int(c) for c in color[::-1]),low=min(low,180),high=226,
                                halo_radius=halo)
            box,destination,target=mapping
            x,y,u,v=action['box']
            lifted=decode_ink_planes(before,action)
            planes=np.zeros((*ink.shape,2),np.float32)
            planes[y:v,x:u]=lifted[:,:,:2]/255
            scaled=_resize_patch(planes[box],target,scale)
            a,h=scaled[:,:,:1],scaled[:,:,1:2]
            pasted=np.zeros_like(ink)
            pasted[destination]=np.max(scaled,axis=2)>0
            if not pasted.any() or np.any(pasted & ~safe):
                raise ValueError(f'{key}：缩放后的实际笔画越界或为空。')
            base=final[crop][destination].astype(np.float32)
            result=(base*(1-h)+255*h)*(1-a)+color*a
            if 'proof_coverage' in prepared and style=='outline':
                sat=np.ptp(sampled,axis=2)
                chroma=np.clip((sat.astype(np.float32)-18)/48,0,1)
                chroma *= (_grow(glyphs,2) & (planes.max(2)>0))
                weight=_resize_patch(chroma[box],target,scale)[:,:,None]
                premult=_resize_patch((sampled*chroma[:,:,None])[box],target,scale)
                result=result*(1-weight)+premult
            final[crop][destination]=np.rint(np.clip(result,0,255)).astype(np.uint8)
        write[crop]|=pasted
        changed=np.any(final[crop]!=source[crop],axis=2)&(old|pasted)
        entries.append(dict(id=key,mode='layered_ink',style=style,paste_offset=list(offset),paste_scale=scale,
                            changed_px=int(changed.sum()),old_mask_pixels=int(old.sum()),
                            donor_ink_pixels=int(pasted.sum()),
                            ink_beyond_export=int((pasted&~prepared['proof_coverage'][crop]).sum()) if 'proof_coverage' in prepared else 0,
                            verified_tone_pixels=prepared['toned'][key],
                            real_inference=bool(prepared['inference'].get('real_inference')),backend=prepared['inference'].get('backend')))
    return final,write,entries,prepared['pending']


def compose_white_layer(source, donor, coverage, regions, reviews, anchors, *, automatic, sparse_proof=False):
    return render_white_layer(source, donor, prepare_white_layer(
        source, donor, coverage, regions, reviews, anchors, automatic=automatic, sparse_proof=sparse_proof))
