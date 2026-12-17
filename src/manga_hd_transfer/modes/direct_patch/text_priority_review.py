"""Explicit, fail-closed local text-first review. No auto-publication.

A native aligned CN raster is the authority, not a generated glyph. The
external image editor is allowed to change only JP-removal background that
is outside the protected CN mask. Pixel proxies are not OCR certification.
"""
from __future__ import annotations
import hashlib
import cv2
import numpy as np


def digest(a):
    a = np.ascontiguousarray(a)
    return hashlib.sha256(str((a.shape, str(a.dtype))).encode() + a.tobytes()).hexdigest()


def _dilate(m, radius):
    return cv2.dilate(m.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2*radius+1,)*2)) > 0


def _check(source, target, current, baseline, masks):
    if any(a.dtype != np.uint8 or a.shape != target.shape or a.ndim != 3 or a.shape[2] != 3 for a in (source,target,current,baseline)):
        raise ValueError('same-size BGR uint8 rasters required')
    if any(m.shape != target.shape[:2] or m.ndim != 2 or m.dtype not in (np.uint8,np.bool_) for m in masks):
        raise ValueError('same-size binary uint8/bool masks required')


def prepare(source, target, current, baseline, source_mask, target_mask, write_mask, metric_roi, *, guard=3, allow_partial=False):
    _check(source,target,current,baseline,(source_mask,target_mask,write_mask,metric_roi))
    if not 1 <= guard <= 4: raise ValueError('guard outside conservative bounds')
    sm,tm,w,roi = [m>0 for m in (source_mask,target_mask,write_mask,metric_roi)]
    if not sm.any() or not tm.any() or not roi.any(): raise ValueError('missing bilateral text evidence')
    if np.any((sm|tm)&~w) or np.any(baseline[~w]!=current[~w]): raise ValueError('upstream authority inconsistent')
    if np.any(baseline[sm]!=source[sm]): raise ValueError('upstream source not exact')
    # Strong, asymmetric ink evidence is confined to the supplied region.
    S,T = [cv2.cvtColor(a,cv2.COLOR_BGR2GRAY) for a in (source,target)]
    cn=(S<=110)&(T>=220)&roi
    jp=(T<=110)&(S>=220)&roi
    rim=w&~(cv2.erode(w.astype(np.uint8),np.ones((3,3),np.uint8),borderType=cv2.BORDER_CONSTANT,borderValue=0)>0)
    safe=~_dilate(~w|rim,guard)
    if np.any((sm|tm)&~safe): raise ValueError('segmentation touches authorization boundary')
    pending_cn=cn&~safe; pending_jp=jp&~safe
    if (pending_cn.any() or pending_jp.any()) and not allow_partial:
        raise ValueError('uncovered difference evidence; expand approved scope manually')
    # Explicit partial review may not broaden authorization. All excluded
    # proxy pixels remain in the receipt and in the final full-ROI denominator.
    # Attribute contrasting marks by bilateral geometry, not by assuming
    # every glyph is dark on white. On exclusive support, either polarity
    # is legal. Retain the legacy conservative routing for ambiguous pixels.
    sn,tn=_dilate(sm,guard),_dilate(tm,guard)
    source_only=sn&~tn;target_only=tn&~sn
    source_ev=(cn&~target_only)|(jp&source_only)
    target_ev=(jp&~source_only)|(cn&target_only)
    lock=_dilate(sm|(source_ev&safe),guard)
    clear=_dilate(tm|(target_ev&safe),guard)
    if np.any((lock|clear)&(~w|rim)): raise ValueError('text evidence touches authorization boundary')
    review=baseline.copy(); review[lock|clear]=source[lock|clear]
    editable=clear&~lock
    # Export a clean raster as the fallback plus a separately masked provider
    # request. The provider must never be given authorization over CN pixels.
    request=review.copy(); request[editable]=127
    delta=np.max(np.abs(source.astype(np.int16)-target.astype(np.int16)),axis=2)
    residual=editable&(delta>=70)
    masks={'lock':lock,'clear':clear,'editable':editable,'write':w,'cn_proxy':cn,'jp_proxy':jp,'residual_evidence':residual,'pending_cn':pending_cn,'pending_jp':pending_jp,'source_bright_evidence':jp&source_only,'target_bright_evidence':cn&target_only}
    receipt={'status':'text_first_review_candidate','publication_authorized':False,'requires_review':True,
             'backend':'registered_source_raster','guard':guard,'partial_scope':bool(pending_cn.any() or pending_jp.any()),'mask_pixels':{k:int(v.sum()) for k,v in masks.items()},
             'input_digests':{k:digest(v) for k,v in {'source':source,'target':target,'current':current,'baseline':baseline,'source_mask':source_mask,'target_mask':target_mask,'write_mask':write_mask,'metric_roi':metric_roi}.items()}}
    receipt.update(audit(source,target,current,review,masks))
    receipt['review_digest']=digest(review);receipt['request_digest']=digest(request)
    receipt['mask_digests']={k:digest(v) for k,v in masks.items()}
    return review,request,masks,receipt


def audit(source,target,current,out,masks):
    lock,clear,w,cn,jp,res=[masks[k] for k in ('lock','clear','write','cn_proxy','jp_proxy','residual_evidence')]
    F=cv2.cvtColor(out,cv2.COLOR_BGR2GRAY)
    dsrc=np.max(np.abs(out.astype(np.int16)-source.astype(np.int16)),axis=2)
    djp=np.max(np.abs(out.astype(np.int16)-target.astype(np.int16)),axis=2)
    return {'locked_changed':int(np.count_nonzero(lock & (dsrc>0))),
            'outside_changed':int(np.count_nonzero(np.any(out!=current,axis=2)&~w)),
            'cn_proxy_total':int(cn.sum()),'cn_proxy_dark':int((cn&(F<=160)).sum()),
            'jp_proxy_total':int(jp.sum()),'jp_proxy_cleared':int((jp&(F>=190)).sum()),
            'residual_evidence_total':int(res.sum()),
            'old_raster_closer_pixels':int((res&(djp<=dsrc)).sum()),
            'changed_vs_current':int(np.count_nonzero(np.any(out!=current,axis=2))),
            'clear_exact_source_pixels':int((clear&(dsrc==0)).sum()),
            'source_bright_total':int(masks.get('source_bright_evidence',np.zeros_like(lock)).sum()),
            'source_bright_exact':int((masks.get('source_bright_evidence',np.zeros_like(lock))&(dsrc==0)).sum()),
            'target_bright_total':int(masks.get('target_bright_evidence',np.zeros_like(lock)).sum()),
            'target_bright_removed_exact':int((masks.get('target_bright_evidence',np.zeros_like(lock))&(dsrc==0)).sum()),
            'target_bright_cleared_proxy':int((masks.get('target_bright_evidence',np.zeros_like(lock))&(F<=160)&(dsrc<djp)).sum())}


def commit_background(source,target,current,review,masks,receipt,external,*,backend_label):
    """Accept only an explicitly supplied, same-coordinate image-edit result.

    Backend label is user declared, not evidence of actual model inference.
    Unchanged/unsafe output is rejected; no silent synthetic substitute.
    """
    if not backend_label.strip(): raise ValueError('declare backend provenance')
    if external.dtype!=np.uint8 or external.shape!=review.shape: raise ValueError('external output size or type mismatch; no resampling')
    if set(masks)!=set(receipt['mask_digests']) or digest(review)!=receipt['review_digest'] or any(digest(v)!=receipt['mask_digests'][k] for k,v in masks.items()): raise ValueError('stale/tampered review bundle')
    if any(v.dtype!=np.bool_ or v.shape!=review.shape[:2] for v in masks.values()): raise ValueError('invalid review mask types')
    if np.any(masks['editable'] != (masks['clear'] & ~masks['lock'])) or np.any((masks['lock']|masks['clear'])&~masks['write']): raise ValueError('inconsistent review authority')
    for k,a in [('source',source),('target',target),('current',current)]:
        if digest(a)!=receipt['input_digests'][k]: raise ValueError('stale input')
    e=masks['editable'];out=review.copy();out[e]=external[e]
    before=audit(source,target,current,review,masks);after=audit(source,target,current,out,masks)
    # Reject new evidence of old Japanese, missing dark CN, or weakened clear
    # proxy. This is a pixel gate, not language recognition or visual approval.
    ds=lambda im,ref: np.max(np.abs(im.astype(np.int16)-ref.astype(np.int16)),axis=2)
    res=masks['residual_evidence']
    new_old_closer=int(np.count_nonzero(res & (ds(out,target)<=ds(out,source)) & (ds(review,target)>ds(review,source))))
    # Registered source/target agreement is strong evidence against invented
    # high-contrast marks. Preserve it regardless of foreground polarity.
    agreement=e & (ds(source,target)<=24) & (ds(review,source)<=24)
    new_disagreement=agreement & (ds(out,source)>=80) & (ds(out,target)>=80) & (ds(out,review)>=80)
    new_disagreement_pixels=int(new_disagreement.sum())
    # Count regressions at their exact coordinates, not just aggregate scores.
    # Protect a previously passing mark even if another pixel improves.
    before_gray=cv2.cvtColor(review,cv2.COLOR_BGR2GRAY)
    after_gray=cv2.cvtColor(out,cv2.COLOR_BGR2GRAY)
    regression=(masks['cn_proxy']&(before_gray<=160)&(after_gray>160)) | (masks['jp_proxy']&(before_gray>=190)&(after_gray<190))
    regression |= masks['target_bright_evidence']&(before_gray<=160)&(after_gray>160)
    regression_pixels=int(regression.sum())
    # A provider should not add chroma to an essentially monochrome area.
    # Both original references and the accepted local review must agree.
    spread=lambda im: im.max(axis=2).astype(np.int16)-im.min(axis=2).astype(np.int16)
    new_chroma=e&(spread(source)<=18)&(spread(target)<=18)&(spread(review)<=18)&(spread(out)>=48)
    chroma_pixels=int(new_chroma.sum())
    # Even a weak-difference region must not accept an exact rollback of the
    # complete authorized background to the original Japanese raster.
    exact_jp_rollback=bool(e.any() and np.array_equal(out[e],target[e]) and np.any(out[e]!=review[e]))
    accepted=(not exact_jp_rollback and regression_pixels==0 and chroma_pixels==0 and new_disagreement_pixels==0 and new_old_closer==0 and np.any(out!=review) and after['locked_changed']==0 and after['outside_changed']==0
              and after['cn_proxy_dark']>=before['cn_proxy_dark'] and after['jp_proxy_cleared']>=before['jp_proxy_cleared']
              and after['old_raster_closer_pixels']<=before['old_raster_closer_pixels']
              and after['source_bright_exact']>=before['source_bright_exact']
              and after['target_bright_cleared_proxy']>=before['target_bright_cleared_proxy'])
    diag={'status':'external_background_review_candidate' if accepted else 'rejected_external_background',
          'backend_declared':backend_label,'backend_inference_verified':False,'publication_authorized':False,
          'external_digest':digest(external),'ignored_outside_editable_pixels':int(np.count_nonzero(np.any(external!=review,axis=2)&~e)),
          'before':before,'after':after,'new_old_closer_pixels':new_old_closer,
          'agreement_pixels':int(agreement.sum()),'new_agreement_damage_pixels':new_disagreement_pixels,'new_pixel_regressions':regression_pixels,'new_chroma_pixels':chroma_pixels,'exact_jp_rollback':exact_jp_rollback}
    return (out if accepted else None),diag
