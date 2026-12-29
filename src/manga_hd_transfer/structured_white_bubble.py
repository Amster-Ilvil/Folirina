"""Opt-in white-paper repair; no publication or learned inference. Uses confirmed
paired text boxes and conservative detector bubble polygons, not source pixels.
Rejects doubtful paper rather than removing non-text art automatically.
"""
from __future__ import annotations
import cv2
import numpy as np
from .structured_background_guard import exact_gray


def repair_white_bubbles(target, rows, regions, pad=20, inset=10):
    if not exact_gray(target):
        raise ValueError('白底专项仅支持纯灰度原图')
    if not rows or not 4 <= pad <= 24 or not 8 <= inset <= 20:
        raise ValueError('无有效白底候选或参数')
    h,w=target.shape[:2]; gray=target[:,:,0]; clean=target.copy(); mask=np.zeros((h,w),np.uint8); details=[]
    ids=[r.get('target_id') for r in rows]
    if len(set(ids))!=len(ids) or not all(r.get('confirmed') is True for r in rows):
        raise ValueError('须确认唯一文字框')
    for tid in ids:
        t=regions.get(tid); bubble=regions.get(t.parent) if t else None
        if not t or t.kind!='text' or not bubble or bubble.kind!='bubble' or len(bubble.polygon)<3:
            raise ValueError('缺少独立对白框轮廓：'+str(tid))
        x,y,u,v=map(int,t.box)
        if not 0<=x<u<=w or not 0<=y<v<=h:raise ValueError('无效文字框')
        pts=np.asarray(bubble.polygon,dtype=float)
        if pts.ndim!=2 or pts.shape[1]!=2 or not np.isfinite(pts).all() or np.any(pts<0) or np.any(pts[:,0]>=w) or np.any(pts[:,1]>=h):raise ValueError('无效对白框轮廓')
        safe=np.zeros_like(mask);cv2.fillPoly(safe,[np.rint(pts).astype(np.int32)],255)
        bubble_pixels=safe.copy();safe=cv2.erode(safe,np.ones((2*inset+1,2*inset+1),np.uint8),borderType=cv2.BORDER_CONSTANT,borderValue=0)>0
        roi=np.zeros_like(mask);roi[max(0,y-pad):min(h,v+pad),max(0,x-pad):min(w,u+pad)]=255
        region=(roi>0)&safe
        if (region[y:v,x:u].mean()<.98 or np.any((~region[y:v,x:u]) & (gray[y:v,x:u]<245))) or np.any(region & (mask>0)) or not region.any():raise ValueError('文字框接近气泡边缘或候选相交：'+str(tid))
        for oid,obj in regions.items():
            if oid==tid or obj.kind not in ('text','sfx'):continue
            a,b,c,d=map(int,obj.box)
            if np.any(region[max(0,b-3):min(h,d+3),max(0,a-3):min(w,c+3)]):raise ValueError('候选接近其他文字/效果字：'+str(oid))
        rim=(cv2.dilate(region.astype(np.uint8),np.ones((7,7),np.uint8))>0)&~region
        # Ring must lie inside the bubble and be near white across ALL pixels.
        if np.count_nonzero(rim)<32 or not np.all(bubble_pixels[rim]>0) or np.min(gray[rim])<235 or np.median(gray[rim])<250:
            raise ValueError('候选边界非可靠白底，可能有残缺字形或画线：'+str(tid))
        vals=gray[region]; ink=int(np.count_nonzero(vals<200)); paper=int(np.count_nonzero(vals>=245)); fill=int(np.median(gray[rim]))
        if not .005<=ink/len(vals)<=.30 or paper/len(vals)<.68:raise ValueError('白底或文字占比不可信：'+str(tid))
        clean[region]=fill;mask[region]=255
        details.append(dict(target_id=tid,box=list(t.box),bubble=bubble.id,area=int(region.sum()),ink_before=ink,paper=fill,ring_min=int(gray[rim].min()),ring_median=fill))
    if np.any(clean[mask==0]!=target[mask==0]):raise RuntimeError('修补越界')
    return clean,mask,dict(profile='strict_white_bubble_v1',regions=details,mask_pixels=int(np.count_nonzero(mask)),outside_mask_changed=0,real_lama_inference=False,review_required=True,publication_authority=False)
