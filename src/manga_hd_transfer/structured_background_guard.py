"""Review-only monochrome outlined-text repair. Never authorizes publication.
Coarse mask is user-confirmed authority, not a pixel-perfect text annotation.
The JP0053-calibrated profile is deliberately narrow; reject unsupported inputs.
"""
from __future__ import annotations
import cv2
import numpy as np


def exact_gray(image):
    return (image.ndim == 3 and image.shape[2] == 3 and image.dtype == np.uint8
            and np.array_equal(image[:,:,0], image[:,:,1])
            and np.array_equal(image[:,:,1], image[:,:,2]))


def _binary(mask, shape):
    if mask.shape != shape or mask.dtype != np.uint8:
        raise ValueError('蒙版尺寸或类型不匹配')
    return mask >= 128


def conservative_outline_mask(target, authority, threshold=235, padding=6):
    """Fill enclosed dark letter interiors from bright outlines; never grow beyond authority.
    Assumes exact gray BGR and confirmed white-outlined dark text; not a detector.
    Threshold and pixel limits calibrated on JP0053, not universal.
    """
    if not exact_gray(target):raise ValueError('保守白描边候选仅支持纯灰度原图；彩色请使用其他模式')
    if not (225<=threshold<=250 and 1<=padding<=10):raise ValueError('描边参数超出实验范围')
    allowed=_binary(authority,target.shape[:2]);total=int(allowed.sum())
    if not 0<total<.65*allowed.size:raise ValueError('无有效粗蒙版权限')
    seeds=((target[:,:,0]>=threshold)&allowed).astype(np.uint8)*255
    closed=cv2.morphologyEx(seeds,cv2.MORPH_CLOSE,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(5,5)))
    n,labels,stats,_=cv2.connectedComponentsWithStats(closed)
    if n>10000:raise ValueError('描边候选过多，请使用手工确认蒙版')
    mask=np.zeros_like(seeds);kept=0
    for i in range(1,n):
        x,y,w,h,area=map(int,stats[i])
        if area<40:continue
        # Do not silently discard merged large components (can drop whole words).
        if max(w,h)>200:raise ValueError('发现大面积相连亮区；疑似背景或文字相连，拒绝自动缩窄')
        local=(labels[y:y+h,x:x+w]==i).astype(np.uint8)
        contours,_=cv2.findContours(local,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(mask[y:y+h,x:x+w],contours,-1,255,-1);kept+=1
    if not kept:raise ValueError('没有可靠白描边证据')
    mask=cv2.dilate(mask,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(2*padding+1,2*padding+1)));mask[~allowed]=0
    # Check each connected original authority component; avoid complete text omissions.
    nc,coarse,cs,_=cv2.connectedComponentsWithStats(allowed.astype(np.uint8));details=[]
    if nc>1000:raise ValueError('粗蒙版碎片过多；请使用其他模式')
    for i in range(1,nc):
        x,y,w,h,a=map(int,cs[i]);region=coarse[y:y+h,x:x+w]==i
        hit=int(np.count_nonzero(mask[y:y+h,x:x+w][region]));bright=seeds[y:y+h,x:x+w][region]>0
        omitted=int(np.count_nonzero(bright & (mask[y:y+h,x:x+w][region]==0)))
        if not .05<=hit/a<=.80 or omitted/max(1,int(bright.sum()))>.05:
            raise ValueError('至少一处文字缺少可靠覆盖或缩窄幅度不合理，请复核粗蒙版')
        details.append(dict(box=[x,y,x+w,y+h],coarse=a,refined=hit,uncovered_bright=omitted))
    return mask,dict(profile='JP0053_white_outline_gray_v1',threshold=threshold,padding=padding,coarse_pixels=total,refined_pixels=int(np.count_nonzero(mask)),components=details,retained_components=kept,review_required=True,publication_authority=False)


def protect_repair(target, clean, mask):
    """Enforce hard pixel authority and remove model chroma only on EXACT gray originals."""
    if target.shape!=clean.shape or target.dtype!=np.uint8 or clean.dtype!=np.uint8:
        raise ValueError('底图尺寸或类型不匹配')
    area=_binary(mask,target.shape[:2]);out=clean.copy()
    if np.any(out[~area]!=target[~area]):raise ValueError('修补越界，拒绝合成')
    is_gray=exact_gray(target)
    chroma=np.ptp(out,axis=2)
    before=int(np.count_nonzero(area & (chroma>0)))
    if is_gray:
        gray=cv2.cvtColor(out,cv2.COLOR_BGR2GRAY);out[area]=gray[area,None]
    after=int(np.count_nonzero(area & (np.ptp(out,axis=2)>0)))
    if is_gray and after:raise RuntimeError('灰度保护失败')
    return out,dict(exact_gray_target=is_gray,masked_color_pixels_before=before,masked_color_pixels_after=after,mask_pixels=int(area.sum()),changed_pixels=int(np.count_nonzero(np.any(out!=target,axis=2))),outside_mask_changed=int(np.count_nonzero(np.any(out!=target,axis=2)&~area)),texture_review_required=True,publication_authority=False)
