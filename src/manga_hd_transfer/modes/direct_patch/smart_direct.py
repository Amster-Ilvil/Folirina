"""Apply the paired Smart Direct algorithm to the regular Direct page pipeline.

The legacy renderer is the white-container authority. A successful complex
region replaces its earlier raster within its verified review scope with a
real clean TARGET and independent glyph layer. Outside those scopes every
legacy pixel is bit-identical; unresolved complex candidates restore the
original TARGET only within their mutually verified, non-conflicting scopes.
"""
from __future__ import annotations
import cv2 as cv
import numpy as np
from ... import roundtrip_service as service
from ... import roundtrip_smart_direct as smart
from ...lama_manga_runtime import inpaint_koharu_text

def complete(source,target,rendered,registration,pair_check,config,*,protected=None,stopped=lambda:False,
             session=None,inpaint=None):
    pixel_faithful=bool(getattr(config.direct_patch,'smart_direct_pixel_faithful',False))
    strong_face=bool(getattr(config.direct_patch,'smart_direct_strong_core',False)) and not pixel_faithful
    legacy_gray=bool(getattr(config.direct_patch,'smart_direct_legacy_gray',False)) and not strong_face and not pixel_faithful
    result_diag={'policy':'smart_direct_r43' if pixel_faithful else 'smart_direct_r42','glyph_face_style':'r43_exact_donor' if pixel_faithful else ('r40_strong' if strong_face else ('r41_donor_gray' if legacy_gray else 'r42_stroke_complete')),'applied':0,'reason':'','decisions':[],'pending':{},
                 'white_direct_unchanged':True,'real_inference':False}
    def skip(reason):
        result_diag['reason']=reason
        return None,result_diag
    if not getattr(pair_check,'same_page',False) or getattr(pair_check,'diagnostics',{}).get('disabled'):
        return skip('未通过有效同页核验，未启用智能修复。')
    # Smart Direct is an optional enhancement on top of Direct, not the
    # page itself: weak evidence skips only the enhancement, never the page.
    from ...registration import registration_evidence_level,registration_usability
    usable,usable_detail=registration_usability(registration)
    evidence_level,evidence_detail=registration_evidence_level(registration)
    result_diag['registration_evidence_level']=evidence_level
    if not usable or evidence_level=='weak':
        return skip(f'配准证据弱（{evidence_detail}），保留现有 Direct，待复核。')
    if getattr(config.direct_patch,'approved_source_exclusion_dir',''):
        return skip('已启用人工 SOURCE 排除清单；保留该页原有权限合同。')
    h,w=target.shape[:2];m=np.asarray(registration.matrix,np.float64)
    if m.shape==(2,3):m=np.vstack((m,[0,0,1]))
    if m.shape!=(3,3) or not np.isfinite(m).all() or abs(np.linalg.det(m))<1e-12:return skip('无效配准矩阵。')
    aligned=cv.warpPerspective(source,m,(w,h),flags=cv.INTER_LINEAR,borderMode=cv.BORDER_CONSTANT,borderValue=(255,255,255))
    coverage=cv.warpPerspective(np.full(source.shape[:2],255,np.uint8),m,(w,h),flags=cv.INTER_NEAREST)>0
    protect=(~coverage).copy()
    if protected is not None:protect|=np.asarray(protected,dtype=bool)
    if stopped():return skip('已停止')
    try:
        if session is None:
            path=service.existing_model(config)
            if not path:return skip('未配置可用的配对字形模型；原 Direct 保留，无智能 LaMa。')
            session=service.model_session(path,config.bubbles)
        src=cv.cvtColor(target,cv.COLOR_BGR2RGB);donor=cv.cvtColor(aligned,cv.COLOR_BGR2RGB)
        meta=service.detect_paired_arrays(session,src,donor,include_sfx=bool(getattr(config.bubbles,'koharu_semantic_include_sfx',False)))
        result_diag['paired_detection']=meta['paired_detection']
        if not meta['regions']:return skip('没有互相匹配的字形。')
        # No checked/approved user record is invented: automatic suggestions
        # remain reviewable and are bounded by model-backed original/donor scope.
        edits=[dict(id=r['id'],clear=r['bbox_xyxy'],donor=r['donor_shape'],label=r['label'],approved=False,
                    focus_review=bool(r.get('focus_review'))) for r in meta['regions']]
        if inpaint is None:
            def inpaint(s,mask):
                fill,diagnostics=inpaint_koharu_text(np.ascontiguousarray(s[...,::-1]),mask.astype(np.uint8)*255,
                    model_path=getattr(config.inpainting,'lama_model_path',None),force_model=True,crop_margin=112)
                return np.ascontiguousarray(fill[...,::-1]),diagnostics
        data=smart.render(src,donor,meta['regions'],edits,stopped=stopped,
                          complex_only=True,protected=protect,inpaint=inpaint,strong_face=strong_face,legacy_gray=legacy_gray,pixel_faithful=pixel_faithful,
                          legacy_rgb=cv.cvtColor(rendered,cv.COLOR_BGR2RGB) if pixel_faithful else None)
        if data is None:return skip('已停止')
    except (ValueError,RuntimeError,OSError,TypeError,KeyError,cv.error) as e:
        return skip('智能配对未完成；保留原 Direct 待复核：'+str(e)[:300])
    result_diag.update(decisions=data['decisions'],pending=data['pending'],model_error=data['model_error'],
                       real_inference=bool(data['diagnostics'].get('real_inference')),
                       applied=len(data['entries']),model_mask_px=int(data['model_mask'].sum()),regions=data['entries'],
                       white_pixel_checks=data['white_pixel_checks'],white_pixel_fix_px=int(data['white_fix_mask'].sum()),
                       white_direct_unchanged=not bool(data['white_fix_scope'].any()))
    scope=data['attempted_complex_scope']|data['white_fix_scope']
    if np.any(data['attempted_complex_scope']&protect) or np.any(data['white_fix_scope']&~coverage):raise RuntimeError('智能 Direct 触及保护区域。')
    if not scope.any():return skip('无可安全处理的开放文字；保留原 Direct。')
    # Roll back only legacy writes inside the admitted complex scopes to
    # original TARGET; neither white container nor other regions are touched.
    out=rendered.copy();out[scope]=target[scope]
    base=target.copy();model=data['model_mask'];write=data['complex_authorized']|data['white_fix_mask']
    if data['output'] is not None:
        out[write]=cv.cvtColor(data['output'],cv.COLOR_RGB2BGR)[write]
        base[model]=cv.cvtColor(data['base'],cv.COLOR_RGB2BGR)[model]
    if np.any(out[~scope]!=rendered[~scope]) or np.any(write&~scope):raise RuntimeError('智能 Direct 超出复杂文字权限。')
    result_diag.update(reason=('原像素保真；复杂背景实际模型清底后保留供图像素；可靠白底漏贴/切边局部补贴，无 LaMa；未完成框待复核。' if pixel_faithful else '复杂背景独立字层；白底沿用原 Direct；未完成框已保留原图。'),
                       scope_px=int(scope.sum()),legacy_rolled_back_px=int(np.count_nonzero(scope&np.any(rendered!=target,axis=2))),
                       changed_px=int(np.count_nonzero(np.any(out!=rendered,axis=2))),outside_scope_changed=0)
    return dict(image=out,base=base,layer=data['layer'],scope=scope,mask=model,authorized=write),result_diag
