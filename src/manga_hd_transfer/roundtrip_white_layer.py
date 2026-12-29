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


MAX_PASTE_OFFSET = 1_000_000


def validated_paste_offset(value):
    if (not isinstance(value, (list, tuple)) or len(value) != 2
            or any(type(v) is not int or abs(v) > MAX_PASTE_OFFSET for v in value)):
        raise ValueError('译字偏移不是有效的页面像素整数。')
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


def _resize_patch(value, target, percent, resample_revision=0):
    from .roundtrip_resampling import resize_plane
    w,h=target[2]-target[0],target[3]-target[1]
    return resize_plane(value,(w,h),percent,resample_revision=resample_revision)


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


def _plan_region(source, donor, coverage, region, review, *, bubble, automatic, guard_out=None, ink_allow=None, exact_ink_allow=False, geometry_donor=None):
    original_gray, return_gray = [cv.cvtColor(image, cv.COLOR_RGB2GRAY) for image in (source, donor)]
    h, w = coverage.shape
    if automatic and bubble:
        polygon = mask_for(source.shape, region['export_outline']) > 0
        x, y, u, v = region['bbox_xyxy']
        match_gray=return_gray if geometry_donor is None else cv.cvtColor(geometry_donor,cv.COLOR_RGB2GRAY)
        match = white_layer_bubble(original_gray, match_gray, polygon, ((y+v)//2, (x+u)//2))
        if match is None:
            # Re-use the strict broken-contour evidence allowed at import.
            match = white_layer_bubble(original_gray, match_gray, polygon,
                                       ((y+v)//2, (x+u)//2), close=23, strict=True)
        if match is None:
            raise ValueError('气泡位置或边框不一致')
        interior, _ = match
        old = new = ~_grow(~interior, 3) & coverage
    else:
        old = mask_for(source.shape, review['clear']) > 0
        new = mask_for(source.shape, review['donor']) > 0
        if not automatic and (np.any(old & ~coverage)
                              or (not exact_ink_allow and np.any(new & ~(coverage if ink_allow is None else ink_allow)))):
            raise ValueError('手动选区超出授权范围：只能少量扩展译字，不能扩展清字')
        old &= coverage
        density_scope=new.copy()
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

    evidence_scope=density_scope if exact_ink_allow else new
    if np.mean(donor.min(axis=2)[evidence_scope] >= 228) < .48:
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
    if glyphs.sum() < 16 or glyphs.sum() > .38*evidence_scope.sum():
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


def prepare_white_layer(source, donor, coverage, regions, reviews, anchors, *, automatic, early=None, imported=None, sparse_proof=False, legacy_white_fill=False, legacy_white_outline=False):
    """Batch real LaMa cleanup and reuse the region editor's glyph compositor."""
    if imported is not None and (imported.shape != source.shape or imported.dtype != source.dtype):
        raise ValueError('手动清底图尺寸或颜色格式不匹配。')
    geometry_donor=donor
    if not legacy_white_outline and not legacy_white_fill:
        from .roundtrip_lettering_topology import text_only_donor
        donor=text_only_donor(donor,regions,source=source)
    container_mask=np.any(donor!=geometry_donor,axis=2)
    registry = {r['id']: r for r in regions}
    from .roundtrip_detect_clean import FREE_KEY, FREE_LABEL, NATIVE_ID, NATIVE_LABEL
    native = early is not None and early.get('native') == NATIVE_ID
    from .roundtrip_ink_palette import validated_palette,ring_mask,compact_counters
    from .roundtrip_ink_fill import bounded_white_fill, glyph_white_outline, glyph_inner_white_outline, validated_ink_fill, validated_white_outline_px
    from .roundtrip_ink_fill import (validated_ink_face, white_glyph_face, solid_white_counters,
                                     effective_white_outline_px, original_ink_keyline)
    plans, pending, guards, placements, scales, fills, outlines, faces, keylines = [], {}, {}, {}, {}, {}, {}, {}, {}
    used = np.zeros(coverage.shape, bool)
    clear = np.zeros_like(used)
    h, w = coverage.shape

    def priority(review):
        region = registry[review['id']]
        x, y, u, v = region['bbox_xyxy']
        return (not review.get('approved'), review['id'] not in anchors, -(u-x)*(v-y))

    from .roundtrip_caption_ownership import caption_owners
    eligible={r['id'] for r in reviews if r.get('kind')=='layered_ink'
              and not r.get('whole_area') and (not sparse_proof or r['id'] in anchors or r.get('approved'))}
    owners=(caption_owners(donor,regions,{r['id']:r for r in reviews},selected=eligible)
            if imported is not None and not legacy_white_outline else {})
    independent=[r for r in regions if r['id'] not in owners]
    applied_owners={}
    # Same-box tight_text + tight_sfx duplicate: keep the SFX row so the
    # layered route applies the same backing/fill policy as direct.
    dup_aliases={}
    _rows={r['id']:r for r in reviews}
    def _area(b):return max(0,b[2]-b[0])*max(0,b[3]-b[1])
    for row in reviews:
        reg=registry.get(row['id'])
        if not reg or reg.get('export_kind')!='tight_sfx' or reg.get('export_outline'):
            continue
        for other in reviews:
            oreg=registry.get(other['id'])
            if (other['id']==row['id'] or other['id'] in dup_aliases or not oreg
                    or oreg.get('export_kind')!='tight_text' or oreg.get('export_outline')
                    or other.get('whole_area') or oreg.get('focus_review')):
                continue
            a,b=reg['bbox_xyxy'],oreg['bbox_xyxy']
            overlap=_area([max(a[0],b[0]),max(a[1],b[1]),min(a[2],b[2]),min(a[3],b[3])])
            if overlap and overlap>=.85*min(_area(a),_area(b)) and min(_area(a),_area(b))>=.60*max(_area(a),_area(b)):
                dup_aliases[other['id']]=row['id']
                for field in ('ink_fill','ink_face','ink_palette','white_outline_px','sfx_backing','connected_backing','connected_backing_px'):
                    if field not in row and field in other:row[field]=other[field]
    for row in sorted(reviews, key=lambda r:(r['id'] in owners,priority(r))):
        key = row['id']
        if key in dup_aliases:
            applied_owners[key]=dup_aliases[key]
            continue
        owner=owners.get(key)
        if owner in placements:
            applied_owners[key]=owner
            continue
        region = registry[key]
        shape = region.get('shape', region['bbox_xyxy'])
        use_default = (row.get('origin') == 'koharu'
                       and row['clear'] == row['donor'] == shape)
        try:
            if row.get('whole_area') or region.get('focus_review'):
                raise ValueError('白底文字图需要分别确认原字和译字')
            if row['kind'] != 'layered_ink':
                raise ValueError('请选择「原底融合 / 只贴译字」')
            if automatic and not row.get('approved') and use_default and key not in anchors and _contained(region, independent):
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
            whole=None
            if imported is not None and use_default and not legacy_white_outline:
                from .roundtrip_open_text_layer import neutral_open_group
                whole=neutral_open_group(donor,coverage,region,row,regions,free=True)
                if whole:
                    win=whole[0]
                    boxes.append((win[1].start,win[0].start,win[1].stop,win[0].stop))
            rim_pad = 10 if legacy_white_outline is True else max(10, validated_white_outline_px(row.get('white_outline_px') or 0)+2)
            x = max(0, min(box[0] for box in boxes)-rim_pad)
            y = max(0, min(box[1] for box in boxes)-rim_pad)
            u = min(w, max(box[2] for box in boxes)+rim_pad)
            v = min(h, max(box[3] for box in boxes)+rim_pad)
            from .roundtrip_area_budget import budget_error_message, within_roi_budget
            if not within_roi_budget(u-x,v-y):
                raise ValueError(budget_error_message('取字选区'))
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
            explicit_extension=bool(overspill.any() and row.get('allow_donor_extension') is True)
            if explicit_extension:
                if use_default or not row.get('approved') or imported is None or not open_region(region):
                    raise ValueError('只有手动清底图上已确认的开放文字，可启用扩展取字')
                from .roundtrip_direct_donor_scope import expanded_direct_donor_scope
                from .roundtrip_repair_scope import put_mask
                extension=expanded_direct_donor_scope(source,donor,coverage,region,row,regions,imported=imported)
                if extension is None:
                    raise ValueError('取字框不符合开放文字扩展范围')
                extension_crop,_,allowed=extension
                ink_allow=put_mask(np.zeros_like(requested),crop,allowed,extension_crop)
                if not np.any(ink_allow & requested & overspill & (donor[crop].min(2)<225)):
                    raise ValueError('扩展区没有完整译字，或与相邻区域、底图线条冲突')
                if np.any(ink_allow & used[crop]):
                    raise ValueError('扩展译字与其它已选区域冲突')
            elif overspill.any() and not use_default:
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
            if whole is not None:
                win,_,supported,_=whole
                old=(mask_for(source[crop].shape,local_review['clear'])>0)&coverage[crop]
                guard['repair']=old.copy()
                new=np.zeros_like(requested)
                new[win[0].start-y:win[0].stop-y,win[1].start-x:win[1].stop-x]=supported
                local_donor=donor[crop]
                glyphs=new&(local_donor.min(2)<225)&(np.ptp(local_donor,axis=2)<65)
                if not glyphs.any():raise ValueError('未找到完整的中性译字')
                color,low,halo,style=np.array([20,20,20],np.uint8),34,0,'paper'
            else:
                old, glyphs, new, color, low, halo, style = _plan_region(
                    source[crop], donor[crop], coverage[crop], local_region, local_review,
                    bubble=key in anchors, automatic=use_default, guard_out=guard, ink_allow=ink_allow,
                    exact_ink_allow=explicit_extension, geometry_donor=geometry_donor[crop])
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
            if ink_allow is not None and imported is None and (offset != (0,0) or scale != 100):
                raise ValueError("扩展取字前请先恢复译字原位和 100% 大小")
            if native:
                labels=early['early_labels'][crop]
                support=((labels==NATIVE_LABEL)&guard['repair']&coverage[crop]) | (labels==FREE_LABEL)
                # Coverage is a minimum evidence check, not proof all ink
                # was erased. Leave poorly supported areas in review.
                if (support&old).sum()<max(1,.35*old.sum()):
                    raise ValueError('已选区域缺少足够 Koharu 原生清底证据，请先用原生笔刷补修')
                old=support & guard['repair'] & coverage[crop]
            palette=validated_palette(row.get('ink_palette',{}))
            sides=palette.get('sides','auto')
            mode=validated_ink_fill(row.get('ink_fill','auto'))
            if 'counter' in palette and mode!='hollow':mode='solid_white'
            if mode=='white':
                fill=bounded_white_fill(donor,crop,new,glyphs=_grow(glyphs,2),legacy=legacy_white_fill)
            elif mode=='solid_white':
                finder=compact_counters if palette else solid_white_counters
                fill=finder(donor[crop],new,_grow(glyphs,2)&new)
            elif (mode=='auto' and region.get('export_kind') in ('tight_sfx','tight_text')
                    and not region.get('export_outline') and not legacy_white_fill):
                # Hollow/outlined lettering gets an opaque silhouette
                # backing (see roundtrip_sfx_backing); solid lettering
                # has no substantial white face and stays unfilled.
                from .roundtrip_sfx_backing import backing_enabled,hollow_evidence,silhouette_backing,estimate_em
                evidence=bounded_white_fill(donor,crop,new,glyphs=_grow(glyphs,2),legacy=legacy_white_fill)
                if backing_enabled(row) and hollow_evidence(glyphs&new,evidence):
                    permit=new|_grow(glyphs,10)
                    fill=silhouette_backing(glyphs&new,evidence,permit,em=estimate_em(glyphs&new))&~glyphs
                else:
                    fill=np.zeros_like(new)
            else:
                fill=np.zeros_like(new)
            if mode=='white' and fill.any() and not legacy_white_fill:
                from .roundtrip_sfx_backing import backing_enabled,hollow_evidence,silhouette_backing,estimate_em
                if backing_enabled(row) and hollow_evidence(glyphs&new,fill):
                    permit=new|_grow(glyphs,10)
                    fill=fill|(silhouette_backing(glyphs&new,fill,permit,em=estimate_em(glyphs&new))&~glyphs)
            face_style=validated_ink_face(row.get('ink_face','original'))
            face=white_glyph_face(donor[crop],_grow(glyphs,2)&new) if face_style!='original' or 'face' in palette else None
            own=np.s_[ay:by,ax:bx]
            width=effective_white_outline_px(row,region.get('export_kind'),source[own],coverage[own],legacy=legacy_white_outline,ink=glyphs,base=(imported[crop] if imported is not None else source[crop]))
            authority=new|placement
            if whole is not None and width:
                # The stroke may grow outside the former erase mask. Other
                # glyphs visible in the donor stay out of this layer's halo.
                authority|=_grow(glyphs,width+1)&((donor[crop].min(2)>=219)|glyphs)&~used[crop]
            if width and face is not None and legacy_white_outline is not True and 'face' not in palette:
                # Join face and outline as one white mask before composing.
                # Interior counters still classified by the accepted glyph.
                face[face>0]=1.
                outline_seed=face>0
            else:
                outline_seed=glyphs&authority if legacy_white_outline is True else glyphs
            outline=glyph_white_outline(outline_seed,authority,width)
            if width and sides!='auto' and not legacy_white_outline:
                if palette.get('contrast')=='block':
                    from .roundtrip_ink_palette import connected_text_backing
                    outline=connected_text_backing(outline_seed,authority,width)
                elif palette.get('contrast')=='adaptive':
                    from .roundtrip_ink_palette import contrast_ring
                    outline=contrast_ring(outline_seed,authority,width,inner=sides in ('inner','both'),
                                          outer=sides!='inner')
                else:
                    outline=ring_mask(outline_seed,authority,width,inner=sides in ('inner','both'),
                                      outer=sides!='inner',adaptive=True)
            if width and sides=='auto' and not legacy_white_outline and face_style=='original' and region.get('export_kind') in ('tight_sfx','tight_text') and open_region(region):
                # Complete rim on every stroke side (counters and
                # semi-enclosed inter-stroke channels included), same
                # shared ring_mask as the automatic pipeline and repair
                # tools.  Donor paper bounds the counter support so art
                # ink is never painted; the exterior band above already
                # covers the outside.
                from .roundtrip_ink_palette import ring_mask
                counter_scope=authority & (donor[crop].min(axis=2)>=219)
                outline=np.maximum(outline,ring_mask(outline_seed,counter_scope,width,
                                                     inner=True,outer=True,adaptive=True))
            scope = old | (_grow(glyphs, 3+halo) & new) | fill | (outline>0)
            if face is not None:scope |= face>0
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
        if fill.any():fills[key]=fill
        if outline.any():outlines[key]=outline
        if face is not None and face.any():
            faces[key]=face
            if face_style=='white_rim' and 'face' not in palette:keylines[key]=original_ink_keyline(donor[crop],face)
        plans.append((key, crop, old, glyphs, new, color, low, halo, style))

    if not plans:
        detail = next(iter(pending.values()), '没有可处理的框')
        raise ValueError(f'没有能可靠回贴的字形：{detail}')
    if imported is not None:
        # This whole plate was explicitly chosen by the user. Glyph locations
        # still come from the original and the registered return, not the plate.
        changed=np.any(imported!=source,axis=2)
        return {'cleaned':imported.copy(),'clear':changed,'plans':plans,'pending':pending,'caption_owners':applied_owners,
                'guards':guards,'placements':placements,'scales':scales,'resampling':{r['id']:r.get('resample_revision',0) for r in reviews},'fills':fills,'outlines':outlines,'faces':faces,'face_keylines':keylines,'ink_palettes':{r['id']:r.get('ink_palette',{}) for r in reviews},'toned':dict.fromkeys((p[0] for p in plans),0),
                'inference':{'real_inference':False,'backend':'manual-clean-plate'},
                'proof_coverage':coverage.copy(),'free_placement':True,
                'fixes':[],'detection_reused_pixels':0,'detection_fix_actions':[],
                'fix_mask':np.zeros_like(clear), 'donor_container_mask':container_mask}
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
            'guards':guards, 'placements':placements, 'scales':scales,'resampling':{r['id']:r.get('resample_revision',0) for r in reviews},'fills':fills,'outlines':outlines,'faces':faces,'face_keylines':keylines,'ink_palettes':{r['id']:r.get('ink_palette',{}) for r in reviews}, 'toned':toned, 'inference':inference, 'fixes':[],
            'detection_reused_pixels':int(reused.sum()),'detection_fix_actions':reused_actions,
            'fix_mask':np.zeros_like(clear), 'donor_container_mask':container_mask}


def _plate_move_windows(prepared):
    """Extend only the render window, never the approved donor or erase mask."""
    if not prepared.get('free_placement'):
        return prepared
    h,w=prepared['cleaned'].shape[:2]
    p=dict(prepared,plans=[], placements=dict(prepared.get('placements',{})))
    for name in ('fills','outlines','faces','face_keylines'):
        p[name]=dict(prepared.get(name,{}))
    for key,crop,old,glyphs,new,color,low,halo,style in prepared['plans']:
        _,offset=p['placements'].get(key,(new,(0,0)))
        scale=prepared.get('scales',{}).get(key,100)
        if offset==(0,0) and scale==100:
            p['plans'].append((key,crop,old,glyphs,new,color,low,halo,style))
            continue
        y,x=crop[0].start,crop[1].start
        xx,yy,uu,vv=_mask_bounds(glyphs)
        ink=_grow(glyphs,3+halo)&new
        for name in ('fills','outlines','faces'):
            if key in p[name]:ink |= p[name][key]>0
        a,b,c,d=_mask_bounds(ink)
        l,t,r,v=scaled_box((a+x,b+y,c+x,d+y),((xx+uu)/2+x,(yy+vv)/2+y),offset,scale)
        if not (0<=l<r<=w and 0<=t<v<=h):
            raise ValueError(f'{key}：译字会超出页面，请移回或缩小。')
        l,t,r,v=min(l,x),min(t,y),max(r,crop[1].stop),max(v,crop[0].stop)
        win=np.s_[t:v,l:r]
        dest=np.s_[y-t:crop[0].stop-t,x-l:crop[1].stop-l]
        def lift(mask):
            out=np.zeros((v-t,r-l),mask.dtype);out[dest]=mask
            return out
        for name in ('fills','outlines','faces','face_keylines'):
            if key in p[name]:
                value=p[name][key]
                p[name][key]=(lift(value[0]), value[1]) if name=='face_keylines' else lift(value)
        p['plans'].append((key,win,lift(old),lift(glyphs),lift(new),color,low,halo,style))
        p['placements'][key]=(np.ones((v-t,r-l),bool),offset)
    return p


def render_white_layer(source, donor, prepared):
    """Apply only verified per-region ink; geometry never re-erases the backing image."""
    prepared=_plate_move_windows(prepared)
    suppressed=prepared.get('donor_container_mask')
    if suppressed is not None and suppressed.shape==donor.shape[:2] and suppressed.any():
        donor=donor.copy();donor[suppressed]=255
    final=prepared['cleaned'].copy()
    write=(prepared['clear'] | prepared['fix_mask']).copy()
    touched=np.zeros_like(write)
    entries=[]; jobs=[]
    altered=False
    for key,crop,old,glyphs,new,color,low,halo,style in prepared['plans']:
        fill=prepared.get('fills',{}).get(key,np.zeros_like(new))
        outline=prepared.get('outlines',{}).get(key)
        face=prepared.get('faces',{}).get(key)
        ink=(_grow(glyphs,3+halo)&new)|fill
        if face is not None:
            ink |= face>0
        if outline is not None:
            ink |= outline>0
        use=_grow(glyphs,2)&new
        allowed,offset=prepared.get('placements',{}).get(key,(new,(0,0)))
        scale=validated_paste_scale(prepared.get('scales',{}).get(key,100))
        sampling=prepared.get('resampling',{}).get(key,0)
        transformed=(offset!=(0,0) or scale!=100)
        safe=ink
        mapping=None
        if transformed:
            altered=True
            if not prepared.get('free_placement') and 'proof_coverage' in prepared and np.any(new & ~prepared['proof_coverage'][crop]):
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
                safe[destination]=_resize_patch(ink[source_box].astype(np.float32),target,scale,sampling)>0
                mapping=(source_box,destination,target)
            if np.any(safe & ~allowed):
                raise ValueError(f'{key}：译字或描边超出本区原导出范围，请往回移或缩小。')
        jobs.append((key,crop,old,glyphs,new,color,low,halo,style,ink,use,safe,mapping,offset,scale))
    if altered:
        for key,crop,old,_,_,_,_,_,_,_,_,safe,_,_,_ in jobs:
            scope=safe if prepared.get('free_placement') else old|safe
            if np.any(touched[crop]&scope):
                raise ValueError(f'{key}：译字与其它复核区重叠，请往回移或缩小。')
            touched[crop]|=scope
    for key,crop,old,glyphs,new,color,low,halo,style,ink,use,safe,mapping,offset,scale in jobs:
        sampling=prepared.get('resampling',{}).get(key,0)
        from .roundtrip_ink_palette import pigment as swatch
        palette=prepared.get('ink_palettes',{}).get(key,{})
        body=swatch(palette,'face'); stroke=swatch(palette,'outline'); counter=swatch(palette,'counter')
        sampled=donor[crop]
        before=np.ascontiguousarray(final[crop][:,:,::-1])
        outline=prepared.get('outlines',{}).get(key)
        outlined=None
        if outline is not None:
            if mapping is None:
                outlined=_shift(outline,offset,0.)
            else:
                box,destination,target=mapping
                outlined=np.zeros_like(outline)
                outlined[destination]=_resize_patch(outline[box],target,scale,sampling)
            outlined=np.where(safe,outlined,0)
        face=prepared.get('faces',{}).get(key)
        white_face_pixels=0
        if face is not None:
            if mapping is None:
                pigment=_shift(face,offset,0.)
            else:
                box,destination,target=mapping
                pigment=np.zeros_like(face)
                pigment[destination]=_resize_patch(face[box],target,scale,sampling)
            pigment=np.where(safe,np.clip(pigment,0.,1.),0.)
            white_face_pixels=int(np.count_nonzero(pigment))
            shades=pigment if outlined is None else pigment+outlined*(1.-pigment)
            pasted=(shades>0)&safe
            if 'face' not in palette and 'outline' not in palette:
                weight=shades[pasted,None]
                pix=final[crop][pasted]*(1.-weight)+255.*weight
            elif outlined is None:
                pix=final[crop][pasted]*(1.-pigment[pasted,None])+body*pigment[pasted,None]
            else:
                edge_weight=outlined[pasted,None]*(1.-pigment[pasted,None])
                pix=final[crop][pasted]*(1.-shades[pasted,None])+stroke*edge_weight+body*pigment[pasted,None]
            if key in prepared.get('face_keylines',{}):
                keyline,tint=prepared['face_keylines'][key]
                if mapping is None:
                    line=_shift(keyline,offset,0.)
                else:
                    box,destination,target=mapping
                    line=np.zeros_like(face)
                    line[destination]=_resize_patch(keyline[box],target,scale,sampling)
                pix-=pigment[pasted,None]*np.clip(line[pasted,None],0.,1.)*(255.-tint)
            final[crop][pasted]=np.rint(np.clip(pix,0,255)).astype(np.uint8)
        elif mapping is None:
            if outlined is not None:
                edge=outlined>0
                shade=outlined[edge,None]
                before[edge]=np.rint(before[edge]*(1-shade)+stroke[::-1]*shade).astype(np.uint8)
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
            scaled=_resize_patch(planes[box],target,scale,sampling)
            a,h=scaled[:,:,:1],scaled[:,:,1:2]
            pasted=np.zeros_like(ink)
            pasted[destination]=np.max(scaled,axis=2)>0
            if not pasted.any() or np.any(pasted & ~safe):
                raise ValueError(f'{key}：缩放后的实际笔画越界或为空。')
            base=final[crop][destination].astype(np.float32)
            if outlined is not None:
                shade=outlined[destination][...,None]
                base=base*(1-shade)+stroke*shade
            result=(base*(1-h)+255*h)*(1-a)+color*a
            if 'proof_coverage' in prepared and style=='outline':
                sat=np.ptp(sampled,axis=2)
                chroma=np.clip((sat.astype(np.float32)-18)/48,0,1)
                chroma *= (_grow(glyphs,2) & (planes.max(2)>0))
                from .roundtrip_resampling import resize_ink
                weight,premult=resize_ink(chroma[box],sampled[box],(target[2]-target[0],target[3]-target[1]),scale,resample_revision=sampling)
                result=result*(1-weight[...,None])+premult
            final[crop][destination]=np.rint(np.clip(result,0,255)).astype(np.uint8)
        fill=prepared.get('fills',{}).get(key)
        white_pixels=0
        if fill is not None:
            if mapping is None:
                filled=_shift(fill,offset,False)
            else:
                box,destination,target=mapping
                filled=np.zeros_like(fill)
                filled[destination]=_resize_patch(fill[box].astype(np.float32),target,scale,sampling)>.75
            filled &= safe
            if outlined is not None and palette.get('sides') in ('inner','both'):
                edge=outlined[filled,None]
                final[crop][filled]=np.rint(counter*(1-edge)+stroke*edge).astype(np.uint8)
            else:
                final[crop][filled]=counter
            pasted |= filled
            white_pixels=int(filled.sum())
        if outlined is not None:
            pasted |= outlined>0
        write[crop]|=pasted
        changed=np.any(final[crop]!=source[crop],axis=2)&(old|pasted)
        entries.append(dict(id=key,mode='layered_ink',style=style,paste_offset=list(offset),paste_scale=scale,
                            **({'resample_revision':sampling} if sampling else {}),
                            changed_px=int(changed.sum()),old_mask_pixels=int(old.sum()),
                            donor_ink_pixels=int(pasted.sum()),white_fill_pixels=white_pixels,
                            white_outline_pixels=0 if outlined is None else int(np.count_nonzero(outlined)),white_face_pixels=white_face_pixels,
                            ink_beyond_export=int((pasted&~prepared['proof_coverage'][crop]).sum()) if 'proof_coverage' in prepared else 0,
                            verified_tone_pixels=prepared['toned'][key],
                            real_inference=bool(prepared['inference'].get('real_inference')),backend=prepared['inference'].get('backend')))
    return final,write,entries,prepared['pending']


def compose_white_layer(source, donor, coverage, regions, reviews, anchors, *, automatic, sparse_proof=False):
    return render_white_layer(source, donor, prepare_white_layer(
        source, donor, coverage, regions, reviews, anchors, automatic=automatic, sparse_proof=sparse_proof))
