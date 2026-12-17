"""Bounded native-pixel exemplar repair. Human preview only; not AI inpainting.
Donors are immutable, explicitly selected original artwork. Known text and the
repair mask are excluded from donor patches. Reuse no synthesized donor pixels.
"""
import time
import cv2
import numpy as np


def exemplar_repair(before, reference, mask, *, excluded, patch_radius=5, search_radius=100, max_steps=1500):
    if before.shape != reference.shape or before.dtype != np.uint8 or reference.dtype != np.uint8 or before.ndim != 3 or before.shape[2] != 3:
        raise ValueError('原图与取样图尺寸不一致')
    m=np.asarray(mask,bool)
    if m.shape != before.shape[:2] or excluded is None or excluded.shape != m.shape or not m.any():
        raise ValueError('需要人工修复蒙版及真实供体文字保护蒙版')
    if not 3 <= patch_radius <= 9 or not 30 <= search_radius <= 180 or not 1 <= max_steps <= 3000:
        raise ValueError('纹理修复参数超界')
    if m.sum()>45000: raise ValueError('请缩小纹理修复范围（最多45000像素）')
    ys,xs=np.where(m);h,w=m.shape;r=int(patch_radius);k=2*r+1;pad=search_radius+k
    x,y,u,v=max(0,int(xs.min())-pad),max(0,int(ys.min())-pad),min(w,int(xs.max())+1+pad),min(h,int(ys.max())+1+pad)
    if (u-x)*(v-y)>600000: raise ValueError('纹理搜索范围过大，请分区处理')
    out=before[y:v,x:u].copy(); hole=m[y:v,x:u].copy(); ref=reference[y:v,x:u].copy(); denied=(np.asarray(excluded,bool)|m)[y:v,x:u]
    # Source patches must contain no text, invalid area or selected repair pixel.
    allowed=cv2.boxFilter(denied.astype(np.float32),-1,(k,k),normalize=False,borderType=cv2.BORDER_CONSTANT)==0
    allowed[:r]=False;allowed[-r:]=False;allowed[:,:r]=False;allowed[:,-r:]=False
    steps=0; errors=[]; started=time.monotonic(); local_h,local_w=hole.shape
    # Search from the most confident fill front; use L1 locality penalty to
    # discourage importing unrelated motifs from far away. Context similarity
    # includes all three colour channels, preserving actual screen-dot texture.
    ref_f=ref.astype(np.float32)
    while hole.any():
        if time.monotonic()-started>12: raise ValueError('纹理候选生成超过12秒，请缩小选区')
        if steps>=max_steps: raise ValueError('纹理修复超过迭代预算，请缩小选区')
        known=(~hole).astype(np.float32);count=cv2.boxFilter(known,-1,(k,k),normalize=False,borderType=cv2.BORDER_CONSTANT)
        frontier=hole & (cv2.dilate(known.astype(np.uint8),np.ones((3,3),np.uint8))>0)
        frontier[:r]=False;frontier[-r:]=False;frontier[:,:r]=False;frontier[:,-r:]=False
        if not frontier.any(): raise ValueError('选区贴近图像边缘，缺少完整纹理上下文')
        py,px=np.unravel_index(np.argmax(np.where(frontier,count,-1)),hole.shape)
        if count[py,px]<max(10,k*k*.18): raise ValueError('纹理修复缺少可靠上下文')
        p=(slice(py-r,py+r+1),slice(px-r,px+r+1));known_p=~hole[p];template=out[p].astype(np.float32)
        sx,sy=max(0,px-search_radius-r),max(0,py-search_radius-r);ex,ey=min(local_w,px+search_radius+r+1),min(local_h,py+search_radius+r+1)
        if ex-sx<k or ey-sy<k: raise ValueError('纹理取样区域过小')
        scores=cv2.matchTemplate(ref_f[sy:ey,sx:ex],template,cv2.TM_SQDIFF,mask=known_p.astype(np.uint8))
        scores=np.maximum(scores,0)/(3*int(known_p.sum()));valid=allowed[sy+r:ey-r,sx+r:ex-r]
        gy,gx=np.indices(scores.shape);dist=np.abs(gx+sx+r-px)+np.abs(gy+sy+r-py)
        scores=np.where(valid & np.isfinite(scores),scores+dist*0.8,np.inf)
        dy,dx=np.unravel_index(np.argmin(scores),scores.shape)
        if not np.isfinite(scores[dy,dx]):raise ValueError('选区附近没有无文字的有效供体')
        q=ref[sy+dy:sy+dy+k,sx+dx:sx+dx+k];rmse=float(np.sqrt(np.mean((q[known_p].astype(np.float32)-template[known_p])**2)))
        if rmse>70:raise ValueError('供体纹理色差过大，请缩小选区或另选取样区域')
        unknown=hole[p].copy();out[p][unknown]=q[unknown];hole[p][unknown]=False;errors.append(rmse);steps+=1
    result=before.copy();result[y:v,x:u][m[y:v,x:u]]=out[m[y:v,x:u]]
    return result,{'patch_radius':r,'search_radius':search_radius,'steps':steps,'median_context_rmse':float(np.median(errors)),'max_context_rmse':max(errors),'donor_text_excluded':True,'semantic_certified':False}
