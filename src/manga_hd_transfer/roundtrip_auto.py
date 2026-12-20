"""Conservative, user-triggered stand-alone roundtrip planning."""
from __future__ import annotations

import copy
import json
import uuid
from pathlib import Path

import cv2 as cv
import numpy as np

from .roundtrip_composite import read
from .roundtrip_review_scopes import (
    _scope, automatic_review_order, select_review_scopes,
    shared_bubble_outline, with_bubble_scopes,
)


def _paint(canvas, scope):
    (x,y,u,v), mask=scope
    canvas[y:v,x:u] |= mask


def _hit(first, second):
    (x,y,u,v), a=first
    (l,t,r,b), c=second
    x0,y0,x1,y1=max(x,l),max(y,t),min(u,r),min(v,b)
    if x0>=x1 or y0>=y1:
        return 0
    return int(np.count_nonzero(a[y0-y:y1-y,x0-x:x1-x]&c[y0-t:y1-t,x0-l:x1-l]))


def _signal(source, returned):
    gray=[cv.cvtColor(image,cv.COLOR_RGB2GRAY).astype(np.int16) for image in (source,returned)]
    kernel=cv.getStructuringElement(cv.MORPH_ELLIPSE,(5,5))
    sig=[]
    for a,b in (gray,gray[::-1]):
        sig.append((a<cv.erode(b,kernel)-35)|(a>cv.dilate(b,kernel)+45))
    # Gray alone must not hide saturated recoloring. Compare signed chroma
    # channels locally as an additional veto in candidate-only pixels.
    ca,cb=[image.astype(np.int16) for image in (source,returned)]
    chroma=np.zeros(source.shape[:2],bool)
    for left,right in ((0,1),(2,1)):
        a,b=ca[:,:,left]-ca[:,:,right],cb[:,:,left]-cb[:,:,right]
        chroma|=(a<cv.erode(b,kernel)-28)|(a>cv.dilate(b,kernel)+28)
    return (*sig,chroma)


def _strength(mask):
    if not np.any(mask):
        return 0,0,False
    _,_,stats,_=cv.connectedComponentsWithStats(mask.astype(np.uint8),connectivity=8)
    parts=stats[1:]
    compact=bool(np.any((parts[:,cv.CC_STAT_WIDTH]>=3)&(parts[:,cv.CC_STAT_HEIGHT]>=3)
                        &(parts[:,cv.CC_STAT_AREA]>=5)))
    return int(parts[:,cv.CC_STAT_AREA].max(initial=0)),int(mask.sum()),compact


def coverage_check(scope, coverage):
    (x,y,u,v), mask=scope
    return bool(np.all(coverage[y:v,x:u][mask]))


def likely_duplicate(scope, accepted_mask, signal):
    (x,y,u,v), mask=scope
    common=mask&accepted_mask[y:v,x:u]
    left=mask&~common
    if not np.any(left):
        return bool(mask.any())
    if common.sum()<.35*mask.sum():
        return False
    # Cluster evidence in both directions. Small registration/compression
    # residue is allowed, but independent dark/light or colored detail is not.
    inside=[_strength(ev[y:v,x:u]&common) for ev in signal[:2]]
    outside=[_strength(ev[y:v,x:u]&left) for ev in signal]
    return all(peak>=20 and total>=40 for peak,total,_ in inside) and all(peak<20 and total<=65 and not dot for peak,total,dot in outside)


def _is_original(edit, region):
    # Automated merges/skips may act on model boxes only, not on hand edits,
    # arbitrary methods, or other detectors. Geometry must still match export.
    if edit.get('origin')!='koharu' or edit.get('whole_area') or region.get('focus_review'):
        return False
    shape=region.get('shape',region.get('bbox_xyxy'))
    return (edit.get('clear')==shape and edit.get('donor')==shape
            and edit.get('kind') in {'art','flat_lettering'})


def _is_default_layered_edit(edit, region):
    """Recognize untouched Koharu proposals after the UI selects layered ink."""
    if edit.get('origin')!='koharu' or edit.get('whole_area') or region.get('focus_review'):
        return False
    shape=region.get('shape',region.get('bbox_xyxy'))
    return edit.get('clear')==edit.get('donor')==shape


def layered_candidates(edits, regions):
    """Select default Koharu rows and explicitly approved manual rows."""
    reviewed=copy.deepcopy(edits)
    registry={r['id']:r for r in regions}
    candidates=[]
    for row in reviewed:
        row.pop('layered_issue',None)
        if row.get('no_paste') or row.get('focus_review'):
            continue
        region=registry.get(row.get('id'))
        if region is None:
            continue
        default=_is_default_layered_edit(row,region)
        if row.get('approved') or default:
            if default:
                row['kind']='layered_ink'
            row.pop('auto_covered',None)
            candidates.append(row)
    return reviewed,candidates


def plan_auto(edits, data, source, returned, coverage):
    reviews=copy.deepcopy(edits)
    h,w=source.shape[:2]
    registry=data['regions']
    rows={r['id']:r for r in registry}
    pending={r['id'] for r in registry if r.get('focus_review')}
    for e in reviews:
        e.pop('auto_covered',None)
        if e.pop('auto_group',None):
            e.pop('whole_area',None)
            e.pop('whole_area_scope',None)
            e['approved']=False
    def allowed(e):
        if e.get('id') not in rows or e['id'] in pending or e.get('no_paste') or e.get('focus_review'):
            return False
        return (e.get('approved') or e.get('whole_area') or _is_original(e,rows[e['id']]))
    effective=with_bubble_scopes(reviews,registry)
    scopes={i:_scope(e,w,h) for i,e in enumerate(effective) if allowed(e)}
    def covered_single(index):
        (x,y,u,v),mask=scopes[index]
        if coverage_check(scopes[index],coverage):
            return True
        edit=reviews[index]
        reg=rows[edit['id']]
        # A detector's rectangle can clip a few corner pixels of the
        # exported bubble. This only authorizes a clipped ordinary region,
        # never an explicit/manual or whole-area edit.
        return (_is_original(edit,reg) and edit['kind']=='flat_lettering'
                and reg.get('export_kind')=='koharu_bubble'
                and bool(mask.any()) and np.mean(coverage[y:v,x:u][mask])>=.97)
    order=[i for i in automatic_review_order(reviews,registry,pending) if i in scopes and covered_single(i)]
    accepted,_=select_review_scopes(effective,order,w,h)
    existing=[i for i,e in enumerate(reviews) if e.get('approved')]
    if any(i not in accepted for i in existing):
        raise ValueError('原有人工确认与当前导出范围冲突，请先在复核栏调整；没有覆盖上次成品。')
    active=np.zeros((h,w),bool)
    for i in accepted:
        _paint(active,scopes[i])
    signal=_signal(source,returned)
    redundant=set()
    for i in order:
        e=reviews[i]
        if i not in accepted and not e.get('approved') and _is_original(e,rows[e['id']]):
            if likely_duplicate(scopes[i],active,signal):
                redundant.add(i)

    # Avoid chains from wide uncertain detections: automatic mask merging is
    # only a simple isolated pair, or an exact same exported bubble.
    remaining={i for i in order if i not in redundant}
    original={i for i in remaining if _is_original(reviews[i],rows[reviews[i]['id']])}
    enrolled=set()
    bubble_keys={}
    bucket={}
    for i in original:
        region=rows[reviews[i]['id']]
        contour=region.get('export_outline')
        if region.get('export_kind')=='koharu_bubble' and contour:
            key=tuple(map(tuple,contour))
            bubble_keys[i]=key
            bucket.setdefault(key,set()).add(i)
    for i in order:
        if i not in original-enrolled:
            continue
        matches=bucket.get(bubble_keys.get(i),set())-enrolled-{i}
        mates=[j for j in sorted(matches) if shared_bubble_outline([reviews[i],reviews[j]],registry)]
        bubble=bool(mates)
        if not bubble and i in accepted:continue
        neighbours=[j for j in remaining-{i} if _hit(scopes[i],scopes[j])] if not bubble else []
        if bubble:
            group=[i,*mates]
            contour=shared_bubble_outline([reviews[j] for j in group],registry)
            combined=[_scope(dict(clear=contour,donor=contour),w,h)]
        elif i not in accepted and len(neighbours)==1:
            j=neighbours[0]
            if j not in (accepted&original)-enrolled or reviews[j].get('approved'):
                continue
            if any(_hit(scopes[j],scopes[k]) for k in remaining-{i,j}):
                continue
            overlap=_hit(scopes[i],scopes[j])
            denominator=min(int(scopes[i][1].sum()),int(scopes[j][1].sum()))
            if not 0<overlap<=.12*denominator:
                continue
            # Must show actual unique translated or erased detail before
            # converting a mere edge collision into additional paste work.
            (x,y,u,v), mask=scopes[i]
            unique=mask&~active[y:v,x:u]
            if max(_strength(ev[y:v,x:u]&unique)[0] for ev in signal[:2])<20:
                continue
            group=[i,j]
            combined=[scopes[k] for k in group]
        else:
            continue
        if any(not coverage_check(s,coverage) for s in combined):
            continue
        if any(_hit(s,scopes[k]) for s in combined for k in remaining-set(group)):
            continue
        token=uuid.uuid5(uuid.NAMESPACE_OID,data['source_sha256']+':'+','.join(sorted(reviews[j]['id'] for j in group))).hex
        for j in group:
            reviews[j].update(whole_area=token,auto_group=True)
            if bubble:reviews[j]['whole_area_scope']='bubble_outline'
        for j in group:
            if bubble:scopes[j]=combined[0]
        accepted.update(group)
        enrolled.update(group)
    for i,e in enumerate(reviews):
        e['approved']=i in accepted
        if i in redundant:
            e['auto_covered']=True
    return reviews


def run_auto_roundtrip(src, returned, registered, data, edits, root, *, stopped=lambda: False, preview_first=False):
    from . import roundtrip_service as service
    from .roundtrip_whole_area import verify_export
    from .roundtrip_registration import LAYERED_RETURN, SAME_NAME_RETURN
    src,returned,root=Path(src),Path(returned),Path(root)
    if service.sha(src)!=data.get('source_sha256'):
        raise ValueError('原图已变化，请重新导出。')
    if registered:
        if (service.sha(returned)!=registered['return_sha256']
                or service.sha(registered['path'])!=registered['aligned_sha256']):
            raise ValueError('回传图或配准预览已变化，请重新导入。')
    else:
        returned=service.store_workspace_image(root,'02_导入回传',returned,stem=src.stem)
        path,digest,metrics=service.intermediate(src,returned,data,root)
        registered={'path':path,'return_sha256':digest,'aligned_sha256':service.sha(path),'metrics':metrics}
    if stopped():return None
    source,aligned=read(src),read(registered['path'])
    if source.shape!=aligned.shape:
        raise ValueError('配准预览尺寸不匹配。')
    if registered['metrics'].get('origin') == SAME_NAME_RETURN:
        from .roundtrip_clean_preview import prepare,finish
        state=prepare(src,returned,registered,data,edits,root,direct=True,stopped=stopped)
        if not state:return None
        if preview_first:return {'clean_state':state,'registered':registered,'return':returned}
        output=finish(state,stopped=stopped)
        return {'edits':edits,'output':output,'return':returned,'registered':registered} if output else None
    if registered['metrics'].get('origin') == LAYERED_RETURN:
        if preview_first:
            from .roundtrip_clean_preview import prepare
            state=prepare(src,returned,registered,data,edits,root,stopped=stopped)
            return {'clean_state':state,'registered':registered,'return':returned} if state else None
        reviewed,candidates=layered_candidates(edits,data['regions'])
        if stopped():
            return None
        output = service.compose_page(src, returned, registered, data, candidates, root,
                                      auto_continuation=True)
        receipt = json.loads(output.with_suffix('.json').read_text(encoding='utf-8'))
        applied = {entry['id'] for entry in receipt['regions']}
        for row in candidates:
            row['approved'] = row['id'] in applied
            if row['id'] in receipt['pending']:
                row['layered_issue'] = receipt['pending'][row['id']]
        return {'edits': reviewed, 'output': output, 'return': returned, 'registered': registered}
    export=service.workspace_path(root,Path('01_透明导出')/(src.stem+'.png'))
    manifest=service.workspace_path(root,Path('01_透明导出')/(src.stem+'.json'))
    coverage,_,_=verify_export(source,data,export,manifest)
    from .roundtrip_translation_guide import review_outline_conflicts
    blocked=review_outline_conflicts(source,aligned,data['regions'],edits,automatic=True)
    staged=[dict(e,approved=False,no_paste=True) if e['id'] in blocked else e for e in edits]
    reviewed=plan_auto(staged,data,source,aligned,coverage)
    original={e['id']:e for e in edits}
    for row in reviewed:
        if row['id'] in blocked:
            if not original[row['id']].get('no_paste'):
                row.pop('no_paste',None)
            row['layered_issue']='开放文字周围出现新增气泡框，请圈内取字后再回贴'
    chosen=[e for e in reviewed if e['approved']]
    if not chosen:
        if blocked:raise ValueError('开放文字疑似被加上气泡框，本页未回贴。请圈内取字或重新生成译图。')
        raise ValueError('没有能可靠贴回的区域，请检查文字框与回传图。')
    if stopped():return None
    output=service.compose_page(src,returned,registered,data,chosen,root,auto_continuation=True)
    return {'edits':reviewed,'output':output,'return':returned,'registered':registered}
