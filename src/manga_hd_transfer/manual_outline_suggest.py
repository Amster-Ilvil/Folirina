"""Conservative, reviewer-scoped vertical outline proposals (no OCR).
The enclosing selection is an explicit human authorization, never inferred.
Proposal masks are not proof of textual correspondence or publication approval.
"""
import cv2
import numpy as np
from .manual_hole_lama import glyph_window


def vertical_outline_boxes(image, threshold, *, target=False):
    if image.ndim != 3 or image.shape[2] != 3 or image.dtype != np.uint8:
        raise ValueError('建议仅支持 8 位三通道图像')
    h,w=image.shape[:2]
    if min(h,w)<40 or h*w>1_000_000:
        raise ValueError('请框选较小的竖排文字区域')
    if np.any(np.ptp(image,axis=2)>25):
        raise ValueError('检测到彩色区域，请使用人工选区')
    mask=glyph_window(image,[[0,0,w,h]],threshold,white=True,hull=target)>0
    active=(mask.sum(0)>=max(8,round(h*.08))).astype(np.uint8)
    active=cv2.morphologyEx(active[None],cv2.MORPH_CLOSE,np.ones((1,7),np.uint8))[0]>0
    edges=np.flatnonzero(np.diff(np.r_[False,active,False].astype(np.int8)))
    boxes=[]
    for l,r in zip(edges[::2],edges[1::2]):
        if r-l<12:continue
        ys=np.flatnonzero(mask[:,l:r].any(axis=1))
        if not len(ys):continue
        y,v=int(ys[0]),int(ys[-1])+1
        if v-y<max(30,(r-l)*1.25):raise ValueError('检测到非竖排或不完整字形，请人工调整')
        # Keep the proposal off the scope edge so padding cannot silently clip it.
        x,u=int(l)-6,int(r)+6;y-=6;v+=6
        if not(0<x<u<w and 0<y<v<h):raise ValueError('候选贴近授权边缘，请扩大选区或人工圈字')
        boxes.append([x,y,u,v])
    if not 1<=len(boxes)<=12:raise ValueError('未发现可信竖列或候选过多，请手动选择')
    # Large white paper areas and overlapping columns are not outline candidates.
    for a,b in zip(boxes,boxes[1:]):
        if a[2]>b[0]:
            mid=(a[2]+b[0])//2
            a[2]=b[0]=mid
    if sum((u-x)*(v-y) for x,y,u,v in boxes)>h*w*.84:raise ValueError('白区过大，可能是气泡或图案')
    return boxes


def suggest_outline_columns(source,target,source_threshold=227,target_threshold=230):
    if source.shape!=target.shape:raise ValueError('中日授权区尺寸不一致')
    s=vertical_outline_boxes(source,source_threshold)
    t=vertical_outline_boxes(target,target_threshold,target=True)
    if len(s)!=len(t):raise ValueError('中日竖列数量不一致，请人工配对')
    for a,b in zip(s,t):
        overlap=max(0,min(a[2],b[2])-max(a[0],b[0]))
        if overlap/min(a[2]-a[0],b[2]-b[0])<.35:
            raise ValueError('中日竖列位置差异过大，请人工配对')
    return {'source':s,'target':t}


def protect_previous_edits(before,target,write):
    if before.shape!=target.shape or write.shape!=before.shape[:2]:raise ValueError('保护蒙版尺寸错误')
    if np.any(write & np.any(before!=target,axis=2)):
        raise ValueError('推荐蒙版与已修改的成品像素重叠，拒绝预览；请缩小选区或改为完全人工操作')
