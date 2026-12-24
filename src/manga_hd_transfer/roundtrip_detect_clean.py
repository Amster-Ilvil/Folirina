"""Source-only clean plates generated alongside detection, before any return."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

import cv2 as cv
import numpy as np
from PIL import Image

from . import roundtrip_service as service
from .roundtrip_color_cleanup import recover_original_rim, restore_colored_plane, restore_verified_tone
from .roundtrip_composite import mask_for, read
from .roundtrip_focus import focus_alpha
from .roundtrip_geometry import bounds, validate
from .roundtrip_area_budget import within_roi_budget
from .roundtrip_repair_scope import gesture_mask, manual_guard
from .roundtrip_glyph_cleanup import recover_glyphs, verified_flat_color, restore_smooth_outline_paper, witnessed_model_mask, segmented_model_mask
from .roundtrip_white_layer import _grow, _inside_components, _restore_flat_color

SECTION='07_清底预览'
VERSION=1
FREE_KEY='__manual_free__'
FREE_LABEL=255
NATIVE_LABEL=254
NATIVE_ID="koharu-native-v1"
MAX_FIXES=500


def free_selection(shape,w,h):
    shape=validate(shape,w,h)
    a,b,c,d=bounds(shape)
    if not within_roi_budget(c-a,d-b):
        from .roundtrip_area_budget import budget_error_message
        raise ValueError(budget_error_message())
    window=np.s_[b:d,a:c]
    shift=[a,b] if np.ndim(shape)==2 else [a,b,a,b]
    mask=mask_for((d-b,c-a),(np.asarray(shape,np.int32)-shift).tolist())>0
    if not mask.any():raise ValueError('未圈出可修补的像素。')
    return shape,window,mask


def _validate_saved_free_selection(shape,labels,validated):
    """Validate persisted edits without rechecking the current ROI budget."""
    shape=validate(shape,labels.shape[1],labels.shape[0])
    left,top,right,bottom=bounds(shape)
    if np.ndim(shape)==2:
        cv.fillPoly(validated,[np.asarray(shape,np.int32)],FREE_LABEL)
    else:
        validated[top:bottom,left:right]=FREE_LABEL
    # `validated` is already a page-sized work array. Clear the temporary
    # raster outside persisted free labels, retaining exact OpenCV edge pixels.
    for y in range(top,bottom):
        row=validated[y,left:right]
        stale=(row==FREE_LABEL)&(labels[y,left:right]!=FREE_LABEL)
        row[stale]=0


def start_manual(src, data, root):
    state=load(src,data,root,editable=True) or load(src,data,root,editable=True,free_only=True)
    if state:return state
    src,root=Path(src).resolve(),Path(root).resolve()
    original=read(src);h,w=original.shape[:2]
    if service.sha(src)!=data['source_sha256'] or (w,h)!=(data['width'],data['height']):
        raise ValueError('原图已变化，无法开启自由修补。')
    # An in-memory original is not written until the user draws an actual repair.
    labels=np.zeros((h,w),np.uint8)
    return dict(early=True,source=src,root=root,files={src:data['source_sha256']},
                keys={},early_labels=labels,selected_only=False,undo=[],
                prepared=dict(cleaned=original,clear=labels>0,fix_mask=np.zeros_like(labels,bool),
                    pending={},guards={},expand_guards={},plans=[],fixes=[],routes={}))



def paths(root,src):
    p=service.workspace_path(root,Path(SECTION)/f'{src.stem}-检测清底.png')
    return p,p.with_name(p.stem+'-范围.png'),service.workspace_sidecar(root,p)


def region_key(r):
    fields=[
        r.get('id'),r.get('label'),r.get('shape') or r.get('bbox_xyxy'),
        r.get('export_kind'),r.get('export_outline'),r.get('export_margin'),
        r.get('gemini_context_bbox_xyxy'),bool(r.get('focus_review')),
    ]
    if r.get('cleanup_glyph_mask'):
        fields.extend(['source_glyph_v1',r['cleanup_glyph_mask']])
    return hashlib.sha256(json.dumps(fields,ensure_ascii=False,separators=(',',':'),sort_keys=True).encode()).hexdigest()


def _scope(r,w,h):
    x,y,u,v=service.rect(r['gemini_context_bbox_xyxy'],w,h)
    shape=validate(r.get('shape') or r['bbox_xyxy'],w,h)
    auth=focus_alpha(r,shape,(x,y,u,v),w,h)>0
    if r.get('export_kind')=='koharu_bubble' and r.get('export_outline'):
        p=np.asarray(r['export_outline'],np.int32)-[x,y]
        interior=mask_for(auth.shape,p.tolist())>0
        guard=~_grow(~interior,5)&auth
    else:
        p=np.asarray(shape,np.int32)-([x,y] if np.ndim(shape)==2 else [x,y,x,y])
        guard=_grow(mask_for(auth.shape,p.tolist())>0,5)&auth
    # No edit can touch the local cut boundary; omitted outside pixels are
    # not "paper", even if the crop starts on the edge of the image.
    guard[[0,-1],:]=False;guard[:,[0,-1]]=False
    return np.s_[y:v,x:u],guard


def _source_mask(image, scope, region):
    gray=cv.cvtColor(image,cv.COLOR_RGB2GRAY);chroma=np.ptp(image,axis=2)
    dark=_inside_components(gray<=145,scope)
    paper=(gray>=229)&(chroma<=17)
    if (region.get('label')=='text' and dark.sum()>=16
            and dark.sum()<=.28*scope.sum() and np.mean(paper[scope])>=.60):
        return _grow(dark,3)&scope,'paper'
    if region.get('label')=='sfx':
        hsv=cv.cvtColor(image,cv.COLOR_RGB2HSV);s=hsv[:,:,1]
        sample=scope & (s>=98) & (hsv[:,:,2]>=108)
        if not 24<=sample.sum()<=.26*scope.sum():
            raise ValueError('拟声字和画线难以安全分开')
        hues=hsv[:,:,0][sample]
        # Circular hue distance avoids red wrap-around.
        mode=int(np.bincount(hues,minlength=180).argmax())
        delta=np.abs(hsv[:,:,0].astype(np.int16)-mode)
        same=np.minimum(delta,180-delta)<=10
        color=_inside_components((s>=64)&same,scope)
        if (np.mean(same[sample])<.80 or color.sum()<24 or color.sum()>.26*scope.sum()
                or (dark&~_grow(color,3)).sum()>.04*scope.sum()):
            raise ValueError('拟声字与其他颜色或画线相交')
        return _grow(color,4)&scope,'color'
    if not 16<=dark.sum()<=.25*scope.sum():
        raise ValueError('缺少独立原字笔画')
    bright=(gray>=220)&(chroma<=23)
    rim=bright&_grow(dark,8)&scope
    ink=dark&_grow(rim,5)
    crossing=(gray<=145)&scope&~_grow(dark,2)
    near=_grow(rim|ink,5)&scope
    if (ink.sum()<.75*dark.sum() or rim.sum()<max(24,.18*dark.sum())
            or not near.any() or np.mean(crossing[near])>.080
            or np.percentile(gray[scope & ~crossing],40)<166):
        raise ValueError('原字与彩底或画线难分，留待复核')
    clear=(_grow(ink,3)|_grow(rim,2))&scope
    if clear.sum()>.65*scope.sum():
        raise ValueError('拟清除范围过大')
    # A dark panel border may occupy a corner; keep its pixels even when
    # the independent nearby lettering is otherwise safe to clean.
    return recover_original_rim(image,clear,scope,ink)&~_grow(crossing,1),'outline'


def save(state, *, stopped=lambda:False):
    src=state['source'];root=state['root']; p,m,j=paths(root,src)
    if stopped():return None
    if any(x==src for x in (p,m,j)) or service.sha(src)!=state['files'][src]:
        raise ValueError('原图已变化，不能保存检测清底。')
    service.save_png(p,state['prepared']['cleaned'])
    service.save_png(m,state['early_labels'])
    digest=service.sha(p)
    service.save_document(j,dict(version=VERSION,source_sha256=state['files'][src],
        image_sha256=digest,mask_sha256=service.sha(m),regions=state['keys'],
        pending=state['prepared']['pending'],fixes=state['prepared']['fixes'],
        routes=state['prepared'].get('routes',{}),native=state.get('native')))
    return dict(state,path=p,preview_sha256=digest)


def prepare_native(src,data,root,*,include_sfx,stopped=lambda:False):
    from .koharu_native_cleanup import automatic
    src,root=Path(src).resolve(),Path(root).resolve()
    checksum=service.sha(src)
    if checksum!=data['source_sha256']:
        raise ValueError('原图已变化，不能生成 Koharu 原生清底。')
    prior=load(src,data,root,free_only=True)
    result=automatic(src,include_sfx=include_sfx,stopped=stopped)
    if result is None or stopped():return None
    plate,mask=result
    if mask.shape!=(data['height'],data['width']):
        raise ValueError('原生清底尺寸与当前页不符。')
    if not mask.any() and prior is None:
        raise ValueError('Koharu 原生清底没有改动像素，原预览保留。')
    labels=np.where(mask,NATIVE_LABEL,0).astype(np.uint8)
    fixes=[]
    if prior is not None:
        free=prior['early_labels']==FREE_LABEL
        labels[free]=FREE_LABEL
        plate[free]=prior['prepared']['cleaned'][free]
        fixes=prior['prepared']['fixes']
    state=dict(early=True,native=NATIVE_ID,source=src,root=root,files={src:checksum},
               keys={},early_labels=labels,selected_only=False,undo=[],
               prepared=dict(cleaned=plate,clear=labels>0,fix_mask=np.zeros_like(mask),
                             pending={},guards={},expand_guards={},plans=[],fixes=fixes,
                             routes={NATIVE_ID:('native_pipeline_lama' if os.environ.get('FOLIRINA_KOHARU_NATIVE','').strip() else 'koharu_desktop_mcp')}))
    return save(state,stopped=stopped)


def prepare(src,data,root,*,stopped=lambda:False,glyph_cleanup=False):
    from .roundtrip_white_layer import run_lama
    src,root=Path(src).resolve(),Path(root).resolve()
    checksum=data['source_sha256']
    if service.sha(src)!=checksum:raise ValueError('原图已变化，不能生成检测清底。')
    original=read(src);h,w=original.shape[:2]
    if (w,h)!=(data['width'],data['height']):raise ValueError('检测页尺寸与原图不符。')
    prior=load(src,data,root,free_only=True)
    labels=np.zeros((h,w),np.uint8)
    guards={};expand_guards={};keys={};pending={};regions=[]
    rows=data['regions']
    for r in sorted(rows,key=lambda a:(a.get('label')!='text',a.get('export_kind')!='koharu_bubble',
                                       -(a['bbox_xyxy'][2]-a['bbox_xyxy'][0])*(a['bbox_xyxy'][3]-a['bbox_xyxy'][1]))):
        if stopped():return None
        key=r['id']
        try:
            if r.get('focus_review') or len(keys)>=200:
                raise ValueError('超大候选或框数过多')
            crop,guard=_scope(r,w,h)
            can_segment = (glyph_cleanup and r.get('origin')=='koharu'
                           and r.get('score',0)>=.25 and r.get('label') in {'text','sfx'}
                           and not (r.get('export_kind')=='koharu_bubble' and r.get('export_outline')))
            oversized = guard.sum()>145000
            if guard.sum()<40 or not within_roi_budget(guard.shape[1],guard.shape[0]):
                raise ValueError('原字范围过大或过小')
            mask=None
            flat_color=None
            if not oversized and r.get('cleanup_glyph_mask') and r.get('label')=='text':
                # Keep the existing, separately vetted route for open lettering
                # with proven opaque rims: a partly removed outline is worse
                # than reusing its complete legacy scope. On a defensibly
                # flat color or a verified bubble, use the model evidence.
                try:
                    legacy_full, legacy_style = _source_mask(original[crop],guard,r)
                except ValueError:
                    legacy_full, legacy_style = None, ''
                # No pixel claimed by another detected word is mine. These
                # fences only narrow cleaning; return alpha is never widened.
                excluded=np.zeros(guard.shape,bool)
                cy,cx=crop
                rx,ry,ru,rv=service.rect(r['bbox_xyxy'],w,h)
                for other in rows:
                    if other['id']==key or other.get('label') not in {'text','sfx'}:
                        continue
                    a,b,c,d=service.rect(other['bbox_xyxy'],w,h)
                    shared=max(0,min(c,ru)-max(a,rx))*max(0,min(d,rv)-max(b,ry))
                    # Nested annotations/duplicate text hypotheses do not
                    # constitute an independently owned neighboring word.
                    if (other.get('label')==r.get('label') and shared>0
                            and shared >= .75*min((ru-rx)*(rv-ry),(c-a)*(d-b))):
                        continue
                    a,b,c,d=max(a,cx.start),max(b,cy.start),min(c,cx.stop),min(d,cy.stop)
                    if a<c and b<d:
                        excluded[b-cy.start:d-cy.start,a-cx.start:c-cx.start]=True
                mask=recover_glyphs(original[crop],guard,r['cleanup_glyph_mask'],crop,(h,w),exclude=excluded)
                if mask is not None:
                    style='glyph'
                    # The seed can still miss disconnected punctuation or
                    # whole strokes. Where the detected bubble provides a
                    # trusted ownership boundary, retain established legacy
                    # evidence rather than replacing it with a partial seed.
                    try:
                        legacy,kind=_source_mask(original[crop],guard&~excluded,r)
                    except ValueError:
                        pass
                    else:
                        trusted_paper=(kind=='paper' and r.get('export_kind')=='koharu_bubble'
                                       and r.get('export_outline'))
                        if kind=='outline' or trusted_paper:
                            if (legacy|mask).sum() <= .45*guard.sum():
                                mask |= legacy
                                if kind=='outline':style='glyph_outline'
                            else:
                                mask,style=legacy,kind
                    flat_color=verified_flat_color(original[crop],mask,guard&~excluded)
                    if legacy_full is not None and (legacy_style=='outline' or (
                            flat_color is None and r.get('export_kind')!='koharu_bubble'
                            and np.count_nonzero(legacy_full & ~mask)>.18*legacy_full.sum())):
                        mask,style,flat_color=legacy_full,legacy_style,None
                else:
                    # Keep the legacy in-bounds route for regions where
                    # model masks are weak, without ignoring neighbor guards.
                    if legacy_full is not None and legacy_style=='outline':
                        mask,style=legacy_full,legacy_style
                    else:
                        try:
                            mask,style=_source_mask(original[crop],guard&~excluded,r)
                        except ValueError:
                            if not can_segment:raise
            if mask is None:
                try:
                    if oversized and can_segment:
                        # Prefer existing segmented evidence for ambiguous large regions.
                        try:
                            mask,style=_source_mask(original[crop],guard,r)
                            if style != 'paper' or not r.get('export_outline'):
                                mask=None
                                raise ValueError('大范围开放字形使用分段掩膜')
                        except ValueError:
                            mask=None
                            raise
                    elif oversized and not r.get('export_outline') and r.get('origin') not in {'manual','koharu_edited'}:
                        raise ValueError('大范围自动候选需要独立字形或人工复核')
                    else:
                        mask,style=_source_mask(original[crop],guard,r)
                except ValueError:
                    if not glyph_cleanup or r.get('origin')!='koharu' or r.get('score',0)<.25:
                        raise
                    # Already cleaned glyphs and detected neighbouring normal text
                    # are not writable for this fallback. Leave unowned regions pending.
                    blocked=labels[crop]>0
                    cy,cx=crop
                    for other in rows:
                        if other['id']==key or other.get('label')!='text':
                            continue
                        a,b,c,d=service.rect(other['bbox_xyxy'],w,h)
                        a,b,c,d=max(a,cx.start),max(b,cy.start),min(c,cx.stop),min(d,cy.stop)
                        if a<c and b<d:
                            blocked[b-cy.start:d-cy.start,a-cx.start:c-cx.start]=True
                    bx,by,bw,bh=r['bbox_xyxy']
                    long_open_text=(can_segment and r.get('label')=='text'
                                    and bh-by>=3*max(1,bw-bx) and bh-by>=.18*h)
                    if not oversized and not long_open_text:
                        mask=witnessed_model_mask(guard,r.get('cleanup_glyph_mask'),crop,(h,w),blocked=blocked)
                    if mask is not None:
                        style='detector_shape'
                    elif can_segment:
                        mask,held=segmented_model_mask(original[crop],guard,r.get('cleanup_glyph_mask'),crop,(h,w),blocked=blocked)
                        if mask is None:raise
                        style='segmented_shape'
                        if held:pending[key]=f'已分段清底，仍有 {held} 个高风险字形片段待复核'
                    else:raise
            if not mask.any() or np.any(labels[crop][mask]):
                raise ValueError('与已清理框重叠，留待复核')
        except ValueError as exc:
            pending[key]=str(exc);continue
        label=len(keys)+1
        labels[crop][mask]=label
        regions.append((crop,mask,style,flat_color))
        keys[key]=[label,region_key(r)]
        guards[key]=(crop,guard)
        extended=manual_guard(r,rows,w,h)
        if extended is not None:expand_guards[key]=extended
    if not keys and prior is None:raise ValueError('没有足够证据可安全自动清字，检测框仍可正常使用。')
    clear=labels>0
    if stopped():return None
    plate=original.copy()
    model_clear=np.zeros_like(clear)
    segmented_clear=np.zeros_like(clear)
    cleanup_routes={}
    for key,(crop,mask,style,color) in zip(keys,regions):
        cleanup_routes[key]='flat_rgb' if color is not None else ('segmented_shape_lama' if style=='segmented_shape' else 'detector_shape_lama' if style=='detector_shape' else 'glyph_lama' if style in {'glyph','glyph_outline'} else 'legacy_lama')
        if color is not None:plate[crop][mask]=color
        elif style=='segmented_shape':segmented_clear[crop] |= mask
        else:model_clear[crop] |= mask
    if model_clear.any():
        repaired,info=run_lama(plate,model_clear)
        if not info.get('real_inference') or np.any(repaired[~model_clear]!=plate[~model_clear]):
            raise RuntimeError('LaMa 清字没有通过像素核验。')
        plate=repaired
    for key,(crop,mask,style,color) in zip(keys,regions):
        if color is not None or style in {'detector_shape','segmented_shape'}:continue
        if style=='color':_restore_flat_color(original[crop],plate[crop],mask)
        restore_verified_tone(original[crop],plate[crop],mask)
        if style in {'color','outline','glyph_outline'}:restore_colored_plane(original[crop],plate[crop],mask)
        if style in {'outline','glyph_outline'} and next(r for r in rows if r['id']==key).get('cleanup_glyph_mask'):
            restore_smooth_outline_paper(original[crop],plate[crop],mask,guards[key][1])
    if segmented_clear.any():
        if stopped():return None
        # Synthesize against the existing cleaned plate, without letting
        # complex lettering perturb the already validated rendering pass.
        repaired,info=run_lama(plate,segmented_clear,crop_margin=192)
        if not info.get('real_inference') or np.any(repaired[~segmented_clear]!=plate[~segmented_clear]):
            raise RuntimeError('LaMa 分段清字没有通过像素核验。')
        plate=repaired
    fixes=[]
    if prior is not None:
        free=prior['early_labels']==FREE_LABEL
        labels[free]=FREE_LABEL
        clear|=free
        plate[free]=prior['prepared']['cleaned'][free]
        fixes=prior['prepared']['fixes']
    if np.any(plate[~clear]!=original[~clear]):
        raise RuntimeError('检测清底改变了核准范围外像素。')
    state=dict(early=True,source=src,root=root,files={src:checksum},
               keys=keys,early_labels=labels,selected_only=False,undo=[],
               prepared=dict(cleaned=plate,clear=clear,fix_mask=np.zeros_like(clear),
                             pending=pending,guards=guards,expand_guards=expand_guards,plans=[],fixes=fixes,routes=cleanup_routes))
    return save(state,stopped=stopped)


def load(src,data,root,*,editable=False,free_only=False):
    """Check the source, fingerprints, shapes and every authorized labeled pixel."""
    src,root=Path(src).resolve(),Path(root).resolve()
    p,m,j=paths(root,src)
    try:
        if not (p.is_file() and m.is_file() and j.is_file() and j.stat().st_size<1000000):return None
        doc=json.loads(j.read_text(encoding='utf8'))
        checksum=doc['source_sha256']
        if (doc['version']!=VERSION or data['source_sha256']!=checksum or service.sha(src)!=checksum
                or service.sha(p)!=doc['image_sha256'] or service.sha(m)!=doc['mask_sha256']):return None
        original,plate=read(src),read(p)
        with Image.open(m) as mask_image:
            if mask_image.mode!='L':return None
            labels=np.asarray(mask_image)
        if labels is None or labels.shape!=original.shape[:2] or plate.shape!=original.shape or original.shape[:2]!=(data['height'],data['width']):return None
        h,w=labels.shape
        by_id={r['id']:r for r in data['regions']}
        keys=doc['regions']; guards={};expand_guards={};expanded={};validated=np.zeros_like(labels)
        native=doc.get('native')
        if native not in {None,NATIVE_ID} or (native and keys):return None
        if native and not free_only:validated[labels==NATIVE_LABEL]=NATIVE_LABEL
        fixes=doc.get('fixes',[])
        if not isinstance(fixes,list) or len(fixes)>MAX_FIXES:return None
        by_action={}; free_actions=[]
        for action in fixes:
            if not isinstance(action,dict):return None
            if action.get('id')==FREE_KEY:
                _validate_saved_free_selection(action['gesture'],labels,validated)
                free_actions.append(action)
        if free_only:
            free=labels==FREE_LABEL
            if not free.any() or not np.array_equal(free,validated==FREE_LABEL):return None
            overlay=original.copy();overlay[free]=plate[free]
            plate=overlay;labels=validated.copy();keys={};fixes=free_actions;native=None
        for action in fixes:
            if not isinstance(action,dict):return None
            if action.get('expanded') is True:
                if action.get('id') not in keys:return None
                by_action.setdefault(action['id'],[]).append(action)
        if not len(keys)<=200 or (not keys and not free_actions and not native and np.any(labels)):return None
        seen=set()
        for key,(i,version) in keys.items():
            if (key not in by_id or type(i) is not int or not 1<=i<=200 or i in seen
                    or version!=region_key(by_id[key])):return None
            seen.add(i)
            crop,guard=_scope(by_id[key],w,h)
            valid=(labels[crop]==i)&guard
            validated[crop][valid]=i
            if editable:
                guards[key]=(crop,guard)
            if editable or key in by_action:
                extra=manual_guard(by_id[key],data['regions'],w,h)
                if extra is not None and editable:expand_guards[key]=extra
                if key in by_action:
                    if extra is None:return None
                    clip,extended=extra
                    gestures=np.zeros_like(extended)
                    for action in by_action[key]:
                        gestures |= gesture_mask(action['gesture'],clip,extended,w,h)
                    manual=(labels[clip]==i)&gestures
                    validated[clip][manual]=i
                    expanded[key]=(clip,manual)
        if not np.array_equal(labels,validated) or np.any(plate[labels==0]!=original[labels==0]):return None
        return dict(early=True,native=native,source=src,root=root,path=p,preview_sha256=doc['image_sha256'],
                    keys=keys,early_labels=labels,expanded=expanded,selected_only=False,undo=[],files={src:checksum},
                    prepared=dict(cleaned=plate,clear=labels>0,fix_mask=np.zeros_like(labels,bool),
                                  pending=doc.get('pending',{}),guards=guards,expand_guards=expand_guards,plans=[],fixes=fixes,routes={} if free_only else doc.get('routes',{})))
    except (ValueError,OSError,AttributeError,TypeError,KeyError,IndexError):return None
