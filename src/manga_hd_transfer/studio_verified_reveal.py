"""Verified Gemini underlay for one local selection in Studio's review tool.

Uses exact original export alpha, never a chroma/luminance key. Only a preview
may expand a selected speech region, and the finished patch stores explicit
pixel authorization and the existing Studio stale-preview hash.
"""
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import uuid

import cv2 as cv
import numpy as np
from PIL import Image, ImageOps

from .roundtrip_composite import align_verified_alpha
from .roundtrip_registration import _context_agreement, _support, align_verified_matte
from .roundtrip_whole_area import verify_export
from .region_selection import bbox_from_mask, selection_mask_from_spec, spec_from_mask
from .region_composite import apply_region_action

MAX_PAGE_PIXELS = 20_000_000
MAX_BOX_PIXELS = 500_000


def file_digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


@dataclass(frozen=True)
class VerifiedReveal:
    coverage: np.ndarray
    aligned: np.ndarray
    regions: tuple
    files: tuple
    hashes: tuple
    target_sha: str

    @classmethod
    def load(cls, export_path, return_path, target_bgr):
        exp, ret = Path(export_path), Path(return_path)
        manifest = exp.with_suffix('.json')
        assets = (exp, manifest, ret)
        if len({p.resolve(strict=True) for p in assets}) < 3:
            raise ValueError('透明导出和回传图不能是同一个文件。')
        if manifest.stat().st_size > 4_000_000 or max(exp.stat().st_size,ret.stat().st_size)>128_000_000:
            raise ValueError('导出文件过大，请先核对原始导出。')
        initial = tuple(file_digest(p) for p in assets)
        meta = json.loads(manifest.read_bytes())
        if not isinstance(meta,dict) or not isinstance(meta.get('regions'),list) or not 1<=len(meta['regions'])<=512:
            raise ValueError('原透明导出清单无效。')
        sha=meta.get('source_sha256')
        if not isinstance(sha,str) or len(sha)!=64 or any(c not in '0123456789abcdef' for c in sha):
            raise ValueError('导出清单缺少原图指纹。')
        target_rgb = cv.cvtColor(target_bgr, cv.COLOR_BGR2RGB)
        # The replacement cache often re-encodes the JP file, so verify its
        # actual raster inside the original export rather than file encoding.
        support, _, _ = verify_export(target_rgb, meta, exp, manifest)
        with Image.open(ret) as image:
            if image.width*image.height>MAX_PAGE_PIXELS:
                raise ValueError('回传图过大，未载入。')
            oriented=ImageOps.exif_transpose(image)
            rgba=np.asarray(oriented.convert('RGBA'))
        rgb=rgba[:,:,:3].copy(); alpha=rgba[:,:,3].copy()
        coverage=support
        if not np.all(alpha==255):
            confirmed=align_verified_alpha(target_rgb,rgb,meta['regions'],alpha)
            if confirmed is not None:
                h,w=target_bgr.shape[:2]
                valid=cv.resize(alpha,(w,h),interpolation=cv.INTER_LINEAR)>=250
                valid=cv.erode(np.uint8(valid),np.ones((3,3),np.uint8),
                               borderType=cv.BORDER_CONSTANT,borderValue=0)>0
                coverage=support & valid
                # Matching shape alone does not prove the same page. Verify
                # independently preserved surrounding linework/paper too.
                if not _context_agreement(target_rgb,confirmed[0],np.uint8(coverage)*255,meta['regions']):
                    confirmed=None
        else:
            confirmed=align_verified_matte(target_rgb,rgb,meta['regions'])
        if confirmed is None:
            raise ValueError('回传图未能通过原透明导出轮廓配准；请确认同页，保留画布和图块位置。')
        donor, _=confirmed
        if donor.shape!=target_bgr.shape:
            raise ValueError('回传图尺寸不匹配。')
        result=cls(coverage,cv.cvtColor(donor,cv.COLOR_RGB2BGR),tuple(meta['regions']),
                   assets,initial,hashlib.sha256(target_bgr.tobytes()).hexdigest())
        result.assert_fresh()
        return result

    def assert_fresh(self):
        if self.hashes != tuple(file_digest(p) for p in self.files):
            raise ValueError('回传图或透明导出已变化，请重新载入并预览。')


def _scope(proof, target, spec):
    shape=target.shape[:2]; h,w=shape
    seed=selection_mask_from_spec(spec,shape)>0
    box=bbox_from_mask(seed)
    if not box:
        raise ValueError('请先框住一处要替换的文字。')
    x,y,u,v=box
    area=(u-x)*(v-y)
    if area>min(MAX_BOX_PIXELS,.13*h*w):
        raise ValueError('一次只预览一处文字，不能整页或多区替换。')
    scored=[]
    seed_area=int(seed[y:v,x:u].sum())
    for region in proof.regions:
        if region.get('focus_review'): continue
        a,b,c,d=region['bbox_xyxy']
        cut=int(np.count_nonzero(seed[b:d,a:c]))
        iou=cut/max(1,(c-a)*(d-b)+seed_area-cut)
        if cut and iou>=.22:
            scored.append((iou,region))
    scored.sort(key=lambda item:item[0],reverse=True)
    if not scored:
        raise ValueError('选区里没有可核验的原导出文字，请缩小或使用人工工具。')
    best, region=scored[0]
    if len(scored)>1 and scored[1][0]>=best*.70:
        raise ValueError('选区同时命中多处文字，请分别框选。')
    one=_support(target,[region])
    if one is None:
        raise ValueError('未找到当前文字的导出轮廓。')
    allowed=cv.erode(np.uint8(proof.coverage & (one>0)),
                     cv.getStructuringElement(cv.MORPH_RECT,(7,7)),
                     borderType=cv.BORDER_CONSTANT,borderValue=0)>0
    expand=region.get('export_kind')=='koharu_bubble' and region.get('label')!='sfx'
    # Bounded, local growth around the user's box. For an open effect/text
    # retain only the user's original selection, not the neighbouring artwork.
    dx=dy=0
    if expand:
        width,height=u-x,v-y
        end=max(6,min(32,round(min(width,height)*.27)))
        if height>=1.35*width:
            dx,dy=4,end
        elif width>=1.35*height:
            dx,dy=end,4
        else:
            dx=dy=8
    a,b,c,d=max(0,x-dx),max(0,y-dy),min(w,u+dx),min(h,v+dy)
    local=allowed[b:d,a:c].copy()
    if not expand:
        local &= seed[b:d,a:c]
    _,labels,_stats,_=cv.connectedComponentsWithStats(local.astype(np.uint8),connectivity=8)
    votes=np.bincount(labels[seed[b:d,a:c]],minlength=int(labels.max())+1)
    votes[0]=0
    winner=int(votes.argmax())
    if votes[winner] <16 or (votes>=max(16,round(votes[winner]*.25))).sum()>1:
        raise ValueError('选区未落在一块连续有效的导出区域，请重新框选。')
    mask=np.zeros(shape,bool)
    mask[b:d,a:c]=labels==winner
    return mask,region,expand


class UnchangedDonor(ValueError):
    """The verified local drawing is effectively unchanged; no write planned."""


def _same_focused_ink(source, donor, scope):
    """Conservative unchanged check, not OCR and not a claim about language.

    Multiple contrasts test black cores, thicker glyphs and antialiasing.
    An isolated cohesive added/removed stroke vetoes the skip even if a large
    surrounding image makes the overall similarity very high.
    """
    if np.array_equal(source[scope],donor[scope]): return True
    if int(scope.sum())<1000: return False
    src=cv.cvtColor(source,cv.COLOR_BGR2GRAY); dst=cv.cvtColor(donor,cv.COLOR_BGR2GRAY)
    a,b=src[scope].astype(np.float32),dst[scope].astype(np.float32)
    if min(a.std(),b.std())<20 or np.percentile(np.abs(a-b),90)>48:
        return False
    if float(np.corrcoef(a,b)[0,1])<.95:
        return False
    kernel=cv.getStructuringElement(cv.MORPH_ELLIPSE,(5,5))
    for level in (60,100,150,170):
        fg1=(src<=level)&scope
        fg2=(dst<=level)&scope
        if min(int(fg1.sum()),int(fg2.sum()))<90:
            return False
        for candidate, reference in ((fg1,fg2),(fg2,fg1)):
            residual=candidate&(cv.dilate(np.uint8(reference),kernel)==0)
            if residual.sum()>max(18,.027*int(candidate.sum())):
                return False
            if np.any(cv.connectedComponentsWithStats(np.uint8(residual),connectivity=8)[2][1:,4]>=8):
                return False
    # Protect punctuation-sized changes which the more tolerant signature
    # could hide. JPEG can shift isolated edges, not an entire small island.
    for lighter, darker in ((src,dst),(dst,src)):
        contrast=(lighter>=180)&(darker<=85)&scope
        near_far=cv.erode(np.uint8(contrast),np.ones((2,2),np.uint8))
        if np.any(cv.connectedComponentsWithStats(near_far,connectivity=8)[2][1:,4]>=4):
            return False
    return True


def _preserve_pale_paper(before, source, donor, out, scope):
    """Protect original paper only where every raster agrees it is paper.

    The old glyphs themselves and incoming glyphs are protected by a hard
    safety band around *both* ink maps. Elsewhere smoothly attenuate a colour
    change only when pale and neutral in all views, with no extra footprint.
    """
    original, returned, current, patch=(cv.cvtColor(z,cv.COLOR_BGR2GRAY) for z in (source,donor,before,out))
    light=np.minimum.reduce((original,returned,current,patch))
    if not np.any(scope&(light>=220)):
        return 0
    chroma=np.maximum.reduce([z.max(axis=2)-z.min(axis=2) for z in (source,donor,before,out)])
    delta=np.maximum(cv.absdiff(original,returned),cv.absdiff(original,current))
    distance=cv.distanceTransform(np.uint8(light>=184),cv.DIST_L2,5)
    def fade(v):
        v=np.clip(v.astype(np.float32),0,1)
        return v*v*(3.-2.*v)
    weight=fade((light.astype(np.float32)-192)/24)*fade((39-delta.astype(np.float32))/17)
    weight*=fade((distance-1.75)/2.25)*fade((23-chroma.astype(np.float32))/10)
    covered=scope&(weight>.04)&np.any(out!=before,axis=2)
    if not covered.any():
        return 0
    values=out[covered]
    blend=weight[covered,None]
    corrected=np.rint(values*(1-blend)+before[covered]*blend).astype(np.uint8)
    out[covered]=corrected
    return int(np.any(corrected!=values,axis=1).sum())


def plan_reveal(proof, before, target_bgr, spec, cfg):
    proof.assert_fresh()
    if (before.shape!=target_bgr.shape
            or hashlib.sha256(target_bgr.tobytes()).hexdigest()!=proof.target_sha):
        raise ValueError('日文原图或成品已变化，请重新导入。')
    scope,region,expanded=_scope(proof,target_bgr,spec)
    x,y,u,v=bbox_from_mask(scope)
    if (u-x)*(v-y)>MAX_BOX_PIXELS:
        raise ValueError('预览范围过大，请缩小选择。')
    cut=np.s_[y:v,x:u]
    if _same_focused_ink(target_bgr[cut],proof.aligned[cut],scope[cut]):
        raise UnchangedDonor(f"{region['id']} 未见可核验的字形变化，已保留当前结果；如仍需替换请检查回传图。")
    # Do not box-replace textures. Use the existing background-aware hole
    # tool, with no extra inset so verified glyphs near the inside edge survive.
    # The tool's legacy polygon serializer may simplify holes, so the explicit
    # pixel authority below always clips the output again to the exact mask.
    safe_spec=spec_from_mask(scope)
    row={'mode':'region_hole_reveal','selection_spec':safe_spec,
         'target_bbox':[x,y,u,v],'inset_px':0,'feather_px':1,
         'feather_matched_background':'screen_tone_v3'}
    project={'registration':{'matrix':np.eye(3).tolist()}}
    out,*_=apply_region_action(before,target_bgr,proof.aligned,project,row,cfg)
    out[~scope]=before[~scope]
    paper_preserved=0
    if region.get('label')!='sfx':
        paper_preserved=_preserve_pale_paper(before[cut],target_bgr[cut],proof.aligned[cut],out[cut],scope[cut])
    changed=np.any(out!=before,axis=2)
    if not changed.any():
        raise ValueError('回传和当前选区没有可预览的变化。')
    if np.any(changed & ~proof.coverage):
        raise ValueError('回传候选越过了透明导出范围，未提交。')
    x,y,u,v=bbox_from_mask(changed)
    box=[x,y,u,v]; local=changed[y:v,x:u].astype(np.uint8)*255
    patch=np.dstack((out[y:v,x:u],local)); blank=np.zeros_like(local)
    journal={'id':'region-review-'+uuid.uuid4().hex[:12], 'enabled':True,
             'mode':'region_brush_reveal','target_bbox':box,'reveal_patch_bbox':box,
             'reveal_mask_bbox':box,'origin':'region_composite_editor',
             'tool_kind':'region_verified_reveal','brush_reveal_kind':'review_tool',
             'owner_transfer_mode':'','selection_spec':safe_spec,
             'studio_preview_before_sha256':hashlib.sha256(before.tobytes()).hexdigest(),
             'studio_preview_after_sha256':hashlib.sha256(out.tobytes()).hexdigest()}
    snapshot={'box':box,'tr':blank,'ho':local,'restore':blank.copy()}
    diagnostic={'region':region['id'],'changes':int(changed.sum()),'expanded':expanded,
                'open_text':not expanded,'paper_preserved':paper_preserved}
    return snapshot,(journal,local,patch),out,diagnostic
