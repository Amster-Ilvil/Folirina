"""Small, reviewer-authorized residual repair; never a page-wide inference."""
from __future__ import annotations
import cv2
import numpy as np
from .manual_raster import bitmap_selection, make_action, apply_action
from .manual_reletter import patch_action
from .manual_clone_suggest import suggest_offset


def snap_spot(image, scope, protected, point, *, polarity='dark', threshold=175, radius=20, grow=1):
    """Select only the clicked connected component within a bounded circle.
    Reject components touching the radius/authorization boundary (use manual brush instead).
    Protected pixels are excluded both before and after expansion.
    """
    if image.dtype != np.uint8 or image.ndim != 3 or image.shape[2] != 3: raise ValueError('图像格式无效')
    h,w=image.shape[:2]; x,y=map(int,point)
    if not (0<=x<w and 0<=y<h and 3<=radius<=60 and 0<=grow<=4 and 0<=threshold<=255):raise ValueError('点选参数无效')
    if scope.shape!=(h,w) or protected.shape!=(h,w):raise ValueError('蒙版尺寸不匹配')
    if polarity not in ('dark','light'):raise ValueError('残笔极性无效')
    l,t,r,b=max(0,x-radius),max(0,y-radius),min(w,x+radius+1),min(h,y+radius+1)
    sl=np.s_[t:b,l:r]; yy,xx=np.ogrid[t:b,l:r]
    allowed=scope[sl].astype(bool)&~protected[sl].astype(bool)&((xx-x)**2+(yy-y)**2<=radius**2)
    gray=cv2.cvtColor(image[sl],cv2.COLOR_BGR2GRAY)
    cand=allowed & ((gray<=threshold) if polarity=='dark' else (gray>=threshold))
    _,labels=cv2.connectedComponents(cand.astype(np.uint8),connectivity=8)
    label=labels[y-t,x-l]
    if not label:raise ValueError('未点中符合阈值的残笔，或该点已锁定')
    hit=labels==label
    safe=cv2.erode(np.pad(allowed.astype(np.uint8),1),np.ones((3,3),np.uint8))[1:-1,1:-1]>0
    if np.any(hit&~safe):raise ValueError('候选接触范围/锁定边界；扩大粗选或改用手绘残笔')
    if grow:hit=cv2.dilate(hit.astype(np.uint8),cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(grow*2+1,)*2))>0
    out=np.zeros((h,w),bool);out[sl]=hit&allowed
    return out


def flat_sample(before, mask, protected, *, margin=5):
    """Conservative locally uniform ring, with no automatic texture flattening."""
    ring=(cv2.dilate(mask.astype(np.uint8),cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(2*margin+1,)*2))>0)&~mask&~protected
    pix=before[ring]
    if len(pix)<24:raise ValueError('背景取样不足，请手动取样或使用图章')
    med=np.median(pix,axis=0).astype(np.uint8)
    delta=np.max(np.abs(pix.astype(np.int16)-med.astype(np.int16)),axis=1)
    fraction=float(np.mean(delta<=12))
    if fraction<.85:raise ValueError(f'附近背景不够平坦（{fraction:.0%}），请改用其他候选')
    return tuple(map(int,med)),fraction


def make_spot_action(before,target,scope,mask,protected,*,method='auto_flat',color=None,donor_role='target',search=80,offset=None, previous=None, previous_mask=None):
    """Return a checked PNG patch; no SOURCE data or writes outside authorization."""
    if before.shape!=target.shape or before.dtype!=np.uint8 or target.dtype!=np.uint8:raise ValueError('底图不一致')
    if any(a.shape!=before.shape[:2] for a in (scope,mask,protected)):raise ValueError('蒙版尺寸无效')
    scope,mask,protected=(np.asarray(a,bool) for a in (scope,mask,protected))
    mask=mask&scope&~protected
    if not mask.any() or mask.sum()>12000:raise ValueError('请选择小范围残笔（最多12000像素）')
    sel=bitmap_selection(mask);diag={'method':method,'requested_pixels':int(mask.sum()),'protected_pixels':int((protected&scope).sum())}
    if method=='auto_flat':
        color,fraction=flat_sample(before,mask,protected);diag.update(color=list(color),flat_fraction=fraction)
        a=make_action(before,sel,'paint',color=color)
    elif method=='sample':
        if color is None:raise ValueError('请 Alt+点击干净背景取样')
        diag.update(color=list(color));a=make_action(before,sel,'paint',color=color)
    elif method=='previous_spot':
        if previous is None or previous_mask is None or previous.shape!=before.shape or previous.dtype!=np.uint8 or previous_mask.shape!=scope.shape:
            raise ValueError('没有可验证的历史点修，请使用其他修复方式')
        mask &= previous_mask.astype(bool)
        if not mask.any():raise ValueError('手绘范围没有可撤回的点修像素')
        sel=bitmap_selection(mask);a=make_action(before,sel,'overlay',source=previous,source_role='target')
    elif method=='master':
        a=make_action(before,sel,'overlay',source=target,source_role='target')
    elif method in ('donor','manual_donor'):
        if donor_role not in ('target','current'):raise ValueError('供体类型无效')
        src=target if donor_role=='target' else before
        # No sampling from the repair scope or reviewer-protected pixels.
        if method=='donor':
            off,d=suggest_offset(before,sel,source=src,source_valid=~(scope|protected),search=int(search),context=5)
        else:
            if offset is None or len(offset)!=2 or any(abs(int(v))>300 for v in offset):raise ValueError('手动供体偏移超界')
            off=tuple(map(int,offset));d={'requires_preview':True}
        diag.update(offset=list(off),donor_role=donor_role,**d)
        a=make_action(before,sel,'clone',source=src,source_role=donor_role,offset=off,source_valid=~(scope|protected))
    else:raise ValueError('修复方式无效')
    out=apply_action(before,a);actual=np.any(out!=before,axis=2)
    if np.any(actual&~mask):raise RuntimeError('写入越界')
    if not actual.any():raise ValueError('候选没有实际变化')
    exact=bitmap_selection(actual);x,y,u,v=exact['box'];act=patch_action(before,exact['box'],out[y:v,x:u],'')
    act.update(kind='manual_raster',operation='spot_repair',selection=exact,opacity=100,spot_diagnostics={**diag,'written_pixels':int(actual.sum())},spot_authorization=bitmap_selection(scope),spot_protection=bitmap_selection(protected&scope) if (protected&scope).any() else None)
    return act
