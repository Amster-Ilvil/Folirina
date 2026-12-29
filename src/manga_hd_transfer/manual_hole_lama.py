"""Explicit two-mask repair for aligned native-resolution review rasters.
No automatic renderer changes. The complete authorized selection is rebuilt
from immutable TARGET; only the Chinese glyph window is revealed from SOURCE.
"""
from __future__ import annotations
import cv2
import numpy as np
from .manual_raster import selection_mask, bitmap_selection
from .manual_reletter import patch_action


def kernel(radius):
    if isinstance(radius, bool) or not isinstance(radius, (int, np.integer)) or int(radius) < 0:
        raise ValueError(f'kernel 半径必须是非负整数，收到 {radius!r}')
    radius = int(radius)
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(2*radius+1,2*radius+1))


def glyph_window(image, boxes, threshold=218, *, white=True, hull=False):
    """Optional reviewer-selected glyph rectangles; never a whole-page detector."""
    if not 0<=threshold<=255 or not 1<=len(boxes)<=128:raise ValueError('字形阈值或框数错误')
    g=cv2.GaussianBlur(cv2.cvtColor(image,cv2.COLOR_BGR2GRAY),(3,3),.55);out=np.zeros_like(g)
    h,w=g.shape
    for box in boxes:
        x,y,u,v=map(int,box)
        if not 0<=x<u<=w or not 0<=y<v<=h:raise ValueError('字形框超界')
        q=g[y:v,x:u];b=(q>=threshold if white else q<=threshold).astype(np.uint8)*255
        b=cv2.morphologyEx(b,cv2.MORPH_CLOSE,kernel(2 if white else 1))
        if white:b=cv2.morphologyEx(b,cv2.MORPH_OPEN,kernel(1))
        contours,_=cv2.findContours(b,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE);m=np.zeros_like(b)
        for co in contours:
            if cv2.contourArea(co)>(12 if white and hull else 16 if white else 1):cv2.drawContours(m,[cv2.convexHull(co) if hull else co],-1,255,-1)
        out[y:v,x:u]|=m
    return out


def place_source(source, authorization, source_selection, valid, *, dx=0, dy=0, scale=100):
    """Move only the explicitly selected SOURCE glyph window in target coordinates.

    Identity returns the original pixels; nonidentity is an explicit review edit,
    never a change to the book registration. The caller must rebuild its scope
    to remove the previous text position, rather than stacking a duplicate.
    """
    if any(type(k) is not int for k in (dx,dy,scale)) or not (-300<=dx<=300 and -300<=dy<=300 and 50<=scale<=150):
        raise ValueError('中文字形位移或缩放超出范围')
    if (dx,dy,scale)==(0,0,100):return source,source_selection,valid
    if not isinstance(valid,np.ndarray) or valid.shape!=source.shape[:2]:raise ValueError('缺少配准有效区')
    scope=selection_mask(source.shape,authorization);m=selection_mask(source.shape,source_selection)
    if np.any(m&~scope) or np.any(m&~valid.astype(bool)):raise ValueError('原中文字形超出授权或有效配准区')
    x,y,w,h=cv2.boundingRect(m.astype(np.uint8));cx=x+(w-1)/2;cy=y+(h-1)/2;k=scale/100
    M=np.array([[k,0,cx*(1-k)+dx],[0,k,cy*(1-k)+dy]],np.float64)
    H,W=m.shape
    if x*k+M[0,2]<0 or y*k+M[1,2]<0 or (x+w-1)*k+M[0,2]>=W or (y+h-1)*k+M[1,2]>=H:raise ValueError('移动中文字形超出页面')
    moved=cv2.warpAffine(m.astype(np.uint8),M,(W,H),flags=cv2.INTER_NEAREST)>0
    if not moved.any() or np.any(moved&~scope):raise ValueError('移动中文字形超出授权范围')
    # Linear validity interpolation excludes invalid source samples and border.
    v=cv2.warpAffine(valid.astype(np.float32),M,(W,H),flags=cv2.INTER_LINEAR)>=.999
    image=cv2.warpAffine(source,M,(W,H),flags=cv2.INTER_LINEAR,borderValue=(255,255,255))
    return image,bitmap_selection(moved),v


def placed_source_exclusion(source, authorization, source_selection, exclusion, *, dx=0, dy=0, scale=100):
    """SOURCE-only exclusion, in aligned coordinates before glyph placement.

    Include a one-pixel sampling guard and transport the mask with the exact
    glyph affine. Positive interpolation support is forbidden, not just the
    nearest mask pixel, so resampling cannot reintroduce an excluded sample.
    """
    if exclusion is None:return None
    scope=selection_mask(source.shape,authorization)
    forbidden=selection_mask(source.shape,exclusion)
    if np.any(forbidden & ~scope):raise ValueError('SOURCE 排除区超出授权范围')
    forbidden=cv2.dilate(forbidden.astype(np.uint8),kernel(1))>0
    if (dx,dy,scale)==(0,0,100):return forbidden
    m=selection_mask(source.shape,source_selection)
    x,y,w,h=cv2.boundingRect(m.astype(np.uint8));cx=x+(w-1)/2;cy=y+(h-1)/2;k=scale/100
    M=np.array([[k,0,cx*(1-k)+dx],[0,k,cy*(1-k)+dy]],np.float64)
    H,W=m.shape
    return cv2.warpAffine(forbidden.astype(np.float32),M,(W,H),flags=cv2.INTER_LINEAR)>0


def prepare_masks(before,source,target,authorization,source_selection,target_selection,*,valid,source_pad=2,target_pad=5,feather=2,source_exclusion=None):
    if any(not isinstance(im,np.ndarray) or im.shape!=before.shape or im.dtype!=np.uint8 for im in (source,target)) or before.ndim!=3 or before.shape[2]!=3 or before.dtype!=np.uint8:raise ValueError('图像尺寸或类型不一致')
    if any(type(k) is not int or not 0<=k<=12 for k in (source_pad,target_pad,feather)):raise ValueError('扩展/柔边必须为 0–12 像素')
    scope=selection_mask(before.shape,authorization);ys,xs=np.where(scope);x,y,u,v=int(xs.min()),int(ys.min()),int(xs.max()+1),int(ys.max()+1)
    if (u-x)*(v-y)>1_000_000:raise ValueError('授权区超过100万像素')
    if not isinstance(valid,np.ndarray) or valid.shape!=scope.shape:raise ValueError('缺少配准有效区')
    sm=selection_mask(before.shape,source_selection);tm=selection_mask(before.shape,target_selection)
    if np.any((sm|tm)&~scope):raise ValueError('字形蒙版超出授权范围')
    sm=cv2.dilate(sm.astype(np.uint8),kernel(source_pad))>0;tm=cv2.dilate(tm.astype(np.uint8),kernel(target_pad))>0
    if source_exclusion is not None:
        if not isinstance(source_exclusion,np.ndarray) or source_exclusion.shape!=scope.shape:raise ValueError('SOURCE 排除蒙版尺寸错误')
        sm &= ~source_exclusion.astype(bool)
        if not sm.any():raise ValueError('SOURCE 排除区覆盖全部中文孔')
    dist=cv2.distanceTransform((~sm).astype(np.uint8),cv2.DIST_L2,5)
    alpha=np.clip(1-dist/feather,0,1) if feather else sm.astype(np.float32);alpha[sm]=1
    if source_exclusion is not None:alpha[source_exclusion.astype(bool)]=0
    if np.any((tm|(alpha>0))&~scope):raise ValueError('扩边或柔边超出授权区，请扩大授权框或缩小参数')
    if np.any((alpha>0)&~valid.astype(bool)):raise ValueError('中文挖孔越过有效配准区')
    # Conservative guard: the proven workflow is for similar monochrome renditions.
    # Never reveal grayscale source background onto saturated artwork silently.
    sc=np.ptp(source[scope],axis=1);tc=np.ptp(target[scope],axis=1)
    if np.mean(tc>25)>.05 and np.mean(sc>25)<.01:raise ValueError('黑白中文／彩色日文背景不兼容，请改用只迁移字形或彩色清底')
    # Detect small coloured islands even when the whole authorization box is
    # mostly white/grey. Never expose a monochrome SOURCE over a coloured
    # TARGET without explicit use of the separate colour-safe ink tool.
    tc_full=np.ptp(target,axis=2);sc_full=np.ptp(source,axis=2)
    hole=alpha>0
    mismatch=hole & (tc_full>25) & (sc_full<15)
    if int(mismatch.sum())>=32 and mismatch.sum()/max(1,int(hole.sum()))>=.03:
        raise ValueError('挖孔局部存在彩色背景与黑白中文冲突，请改用中文字形迁移')
    if tm[scope].mean()>.85:raise ValueError('日文清除区过大，缺少可靠背景上下文')
    return scope,sm,tm,alpha,(x,y,u,v)


def make_hole_lama_action(before,source,target,authorization,source_selection,target_selection,*,valid,source_pad=2,target_pad=5,feather=2,model_path=None,write_policy="scope",source_dx=0,source_dy=0,source_scale=100,source_exclusion=None,cleanup_verified_dark=False,confirmed_dark=None):
    if write_policy not in ("scope","masks"):raise ValueError("未知写入策略")
    if (source_dx,source_dy,source_scale)!=(0,0,100) and write_policy!='scope':raise ValueError('移动或缩放文字必须重建授权区，防止旧中文残留')
    if source_exclusion is not None and write_policy!='scope':raise ValueError('SOURCE 排除需要重建授权区，防止旧水印残留')
    original_selection=source_selection
    excluded=placed_source_exclusion(source,authorization,source_selection,source_exclusion,dx=source_dx,dy=source_dy,scale=source_scale)
    source,source_selection,valid=place_source(source,authorization,source_selection,valid,dx=source_dx,dy=source_dy,scale=source_scale)
    scope,sm,tm,alpha,(x,y,u,v)=prepare_masks(before,source,target,authorization,source_selection,target_selection,valid=valid,source_pad=source_pad,target_pad=target_pad,feather=feather,source_exclusion=excluded)
    manual_dark = None
    if confirmed_dark is not None:
        if not cleanup_verified_dark:
            raise ValueError("黑底标记仅用于跨底保护")
        manual_dark = selection_mask(before.shape,confirmed_dark)
        if np.any(manual_dark & ~tm):
            raise ValueError("黑底只能标在日文清除蒙版内")
    from .lama_manga_runtime import inpaint_koharu_text
    # Use the selected ROI as inference context, matching the accepted trial.
    # Scope is the sole write authority; a nonrectangular selection is respected.
    sl=np.s_[y:v,x:u];T=np.ascontiguousarray(target[sl]);A=source[sl];m=tm[sl];a=alpha[sl]
    clean,diag=inpaint_koharu_text(T,m.astype(np.uint8)*255,model_path=model_path,force_model=True)
    if not diag.get('real_inference') or clean.shape!=T.shape or clean.dtype!=np.uint8 or np.any(clean[~m]!=T[~m]):raise RuntimeError('LaMa 推理未验证或写入蒙版外，拒绝提交')
    flat_dark_pixels = 0
    if cleanup_verified_dark:
        from .manual_cross_tone import protect_flat_dark
        clean,flat_dark_pixels = protect_flat_dark(T,clean,m,None if manual_dark is None else manual_dark[sl])
    mixed=np.rint(A*a[...,None]+clean*(1-a[...,None])).astype(np.uint8)
    write=scope if write_policy=="scope" else (tm | (alpha>0))
    local=before[sl].copy();local[write[sl]]=mixed[write[sl]]
    if np.any(local[sm[sl]]!=A[sm[sl]]):raise RuntimeError('中文锁定像素损伤')
    # Journal the actual write mask, not the larger context rectangle. This
    # keeps conflict detection and layer visibility faithful to the edit.
    write_selection=authorization if write_policy=='scope' else bitmap_selection(write)
    xx,yy,uu,vv=map(int,write_selection.get('box',[x,y,u,v])) if write_policy=='masks' else (x,y,u,v)
    patch=local[yy-y:vv-y,xx-x:uu-x]
    action=patch_action(before,[xx,yy,uu,vv],patch,'');action.update(kind='manual_raster',operation='hole_lama',selection=write_selection,opacity=100,hole_recipe={'authorization':authorization,'source_selection':original_selection,'source_exclusion':source_exclusion,'placed_source_selection':source_selection,'source_dx':source_dx,'source_dy':source_dy,'source_scale':source_scale,'target_selection':target_selection,'source_pad':source_pad,'target_pad':target_pad,'feather':feather,'write_policy':write_policy},lama_diagnostics={**diag,'source_locked_pixels':int(sm.sum()),'source_excluded_pixels':int((scope&excluded).sum()) if excluded is not None else 0,'source_excluded_reveal_pixels':int(((alpha>0)&excluded).sum()) if excluded is not None else 0,'target_clear_pixels':int(tm.sum()),'context_role':'target','verified_flat_dark_pixels':flat_dark_pixels,'source_dx':source_dx,'source_dy':source_dy,'source_scale':source_scale,'write_policy':write_policy,'write_authority_pixels':int(write.sum()),'preserved_scope_pixels':int((scope&~write).sum())})
    if confirmed_dark is not None: action['hole_recipe']['confirmed_dark'] = confirmed_dark
    return action
