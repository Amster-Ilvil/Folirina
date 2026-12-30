"""Separate, early MR-compatible Direct route, before all legacy layout/rendering."""
from pathlib import Path
import cv2
import numpy as np
from ... import mr_compat_direct as mr
from ... import roundtrip_service as service
from ...cache import page_job_fingerprint
from ...io_utils import save_json, stem_id, write_image, atomic_hardlink
from ...storage_clone import publish_independent_file, write_workspace_png, workspace_png_params
from ...export import write_rgba
from ...models import PageProject, QAItem
from ...mode_contracts import get_mode_contract, mode_artifact_violations
from ...qa import qa_summary

def run(config,pair,root,final_path,mark,source,target,registration,pair_check,cache_stats,*,cancel_cb,check_cancel,emit_progress,source_exclusion=False):
    if source_exclusion or getattr(config.direct_patch,'approved_source_exclusion_dir',''):
        raise ValueError('MR 兼容整页直覆不能应用旧 SOURCE 排除清单；请取消模式或复核排除清单。')
    # Paired input is the user's decision: same-page/evidence scores grade
    # review flags, they never refuse a page the user paired/registered.
    # The only hard stop is geometry that cannot map the page at all.
    from ...registration import registration_evidence_level,registration_usability
    usable,usable_detail=registration_usability(registration)
    if not usable:
        raise ValueError(f'MR 兼容直覆：配准几何不可用，未生成结果（{usable_detail}）。')
    evidence_level,evidence_detail=registration_evidence_level(registration)
    same_page_ok=bool(pair_check.same_page) and not pair_check.diagnostics.get('disabled')
    model=mr.resolve_local_model(service.existing_model(config))
    m=np.asarray(registration.matrix,np.float64)
    if m.shape!=(3,3) or not np.isfinite(m).all():raise ValueError('无效配准矩阵')
    h,w=target.shape[:2]
    aligned=cv2.warpPerspective(source,m,(w,h),flags=cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT,borderValue=(255,255,255))
    coverage=cv2.warpPerspective(np.full(source.shape[:2],255,np.uint8),m,(w,h),flags=cv2.INTER_NEAREST)>0
    emit_progress(35,'mr_compat_direct','MR 完整替换 · 本机 Koharu 检测与原像素直覆')
    rgb=lambda a:cv2.cvtColor(a,cv2.COLOR_BGR2RGB)
    donor={}
    result,mask,txt,audit=mr.render(rgb(target),rgb(aligned),model,coverage=coverage,stopped=lambda:bool(cancel_cb and cancel_cb()),native_top=rgb(source),donor_out=donor,matrix=m,replace_sfx=bool(getattr(config.direct_patch,'mr_replace_sfx',True)))
    aligned=rgb(donor['aligned'])
    check_cancel(cancel_cb,'mr_compat_direct')
    root=Path(root);final=root/'final.png';book=Path(final_path) if final_path is not None else final
    level=config.export.persistent_png_compression
    paths={'final':str(final),'book_final':str(book)}
    # Write original target and aligned source separately before exact composition.
    for role,img in [('source_original',source),('target_original',target),('mr_aligned_donor',aligned),('target_clean_base',target),('final',rgb(result)),('review_preview',rgb(result))]:
        dest=root/(role+'.png');write_workspace_png(dest,img,level=level);paths[role]=str(dest)
    if book!=final:publish_independent_file(final,book)
    source_auth=root/'source_authority_original.png'
    if not atomic_hardlink(source_auth,root/'source_original.png'):publish_independent_file(root/'source_original.png',source_auth)
    paths['source_authority_original']=str(source_auth)
    for role,img in [('mr_binary_mask',mask),('mr_text_mask',txt),('direct_patch_regions',mask),('target_clear_mask',np.zeros_like(mask)),('clear_mask',np.zeros_like(mask))]:
        dest=root/(role+'.png');write_image(dest,img,params=workspace_png_params(config.export.sparse_png_compression));paths[role]=str(dest)
    layer=np.zeros((*mask.shape,4),np.uint8);on=mask>0;layer[on,:3]=result[on];layer[...,3]=mask
    for role in ('direct_patch_layer','chinese_transfer_layer','text_layer'):
        dest=root/(role+'.png');write_rgba(dest,layer,params=workspace_png_params(config.export.sparse_png_compression));paths[role]=str(dest)
    audit.update(source_sha256=service.sha(Path(pair.source_path)),target_sha256=service.sha(Path(pair.target_path)),aligned_sha256=service.sha(root/'mr_aligned_donor.png'),output_sha256=service.sha(final),
                 legacy_direct_used=False,lama_used=False,actual_changed_pixels=int(np.count_nonzero(np.any(rgb(result)!=target,axis=2))),
                 registration_evidence_level=evidence_level,registration_evidence_detail=evidence_detail,
                 same_page_ok=same_page_ok,same_page_confidence=float(pair_check.confidence),
                 needs_review=bool(evidence_level!='strong' or not same_page_ok))
    save_json(root/'mr_compat_direct.json',audit);paths['mr_compat_direct_json']=str(root/'mr_compat_direct.json')
    # MR runs before the shared layout prefetch, so persist its own Koharu
    # target detections where review/display consumers look for them.
    # The signature deliberately never matches the layout cache signature:
    # a later non-MR run must rebuild real layout evidence, not reuse this.
    try:
        from ...koharu_review import mr_audit_layout_payload
        cache_dir=root/'.cache';cache_dir.mkdir(parents=True,exist_ok=True)
        save_json(cache_dir/'layout_target.json',{'schema':'mr_compat_direct','signature':'mr_compat_direct','payload':mr_audit_layout_payload(audit,target.shape[:2])})
    except Exception:
        pass
    save_json(root/'direct_patch.json',{'diagnostics':audit})
    qa=[QAItem('mr_compat_review','warning','MR 完整替换使用本机 Koharu 与二值原像素直覆；请核对页边与未检测文字。')]
    if evidence_level!='strong':
        qa.append(QAItem('mr_registration_evidence_'+evidence_level,'warning',
            f'本页已按配对输入处理，但配准证据等级为 {evidence_level}，请复核对位（{evidence_detail}）。'))
    if not same_page_ok:
        qa.append(QAItem('mr_same_page_suspect','warning',
            f'本页已按配对输入处理，但同页核验未通过（同页置信度 {float(pair_check.confidence):.3f}，'
            f'结构 {float(pair_check.structure_score):.3f}，边缘 {float(pair_check.edge_score):.3f}），疑似错配，请复核。'))
    if not audit['mask_pixels']:qa.append(QAItem('mr_compat_empty_mask','warning','未检测到可安全覆盖的变化，原底图未改。'))
    violations=mode_artifact_violations('direct_patch',root)
    if violations:raise RuntimeError('MR 兼容模式存在其他模式的旧产物：'+str(violations))
    contract=get_mode_contract('direct_patch')
    project=PageProject(page_id=stem_id(pair.target_path),pair=pair,registration=registration,source_blocks=[],target_blocks=[],source_bubbles=[],target_bubbles=[],source_units=[],target_units=[],matches=[],lettering=[],qa=qa,artifacts=paths,meta={
        'transfer_mode':'direct_patch','page_management':mark.to_dict(),'page_pairing_check':pair_check.to_dict(),'mr_compat_direct':audit,'direct_patch':{'diagnostics':audit},
        'mode_contract':contract.to_dict(),'mode_execution':{'pass':True,'violations':[],'direct_used':True,'mask_used':False,'reletter_used':False,'transparent_used':False,'aligned_used':False},
        'mode_isolation':{'pass':True,'violations':[],'requested_mode':'direct_patch','selected_strategy':'mr_compat_direct'},
        'job_fingerprint':page_job_fingerprint(pair,config),'registration_route':registration.diagnostics.get('route',registration.method),'cache':dict(cache_stats),'qa_summary':qa_summary(qa)})
    save_json(root/'page_management.json',mark.to_dict())
    if config.export.save_project_json:save_json(root/'project.json',project.to_dict())
    emit_progress(96,'mr_compat_direct','MR 原像素直覆已写入工作区')
    return project
