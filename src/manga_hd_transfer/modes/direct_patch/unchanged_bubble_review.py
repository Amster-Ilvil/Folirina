"""Independent read-only check for plausible missed lettering in bright containers.

Both editions can contain different lettering inside a bright connected
region while the accepted candidate list misses it entirely. Search the
original target rather than reusing that list. This does not classify a
language, assert a dialogue match, or add any authority to write pixels.
"""
from __future__ import annotations
import cv2
import numpy as np


def find_unchanged_bubbles(source, target, final, matrix, *, limit=12):
    if source.ndim != 3 or target.ndim != 3 or final.shape != target.shape:
        return []
    h,w=target.shape[:2]
    if min(h,w)<120 or h*w>16_000_000 or limit<1:
        return []
    H=np.asarray(matrix,dtype=np.float64)
    if H.shape==(2,3):
        H=np.vstack((H,[0.,0.,1.]))
    if H.shape!=(3,3) or not np.isfinite(H).all() or abs(np.linalg.det(H))<1e-12:
        return []
    t=cv2.cvtColor(target,cv2.COLOR_BGR2GRAY)
    s=cv2.warpPerspective(cv2.cvtColor(source,cv2.COLOR_BGR2GRAY),H,(w,h),borderValue=255)
    valid=cv2.warpPerspective(np.ones(source.shape[:2],np.uint8),H,(w,h),flags=cv2.INTER_NEAREST)>0
    changes=np.any(final!=target,axis=2)
    _,labels,stats,_=cv2.connectedComponentsWithStats((t>=236).astype(np.uint8))
    k=min(2.,max(.45,w/1125.))
    inset=max(2,round(4*k)); tolerance=max(1,round(2*k))
    erode=np.ones((2*inset+1,)*2,np.uint8); grow=np.ones((2*tolerance+1,)*2,np.uint8)
    findings=[]
    for i,(x,y,bw,bh,area) in enumerate(stats[1:],1):
        if not(40*k<=bw<=430*k and 50*k<=bh<=500*k and area>2000*k*k and area>=.40*bw*bh):
            continue
        # Outer-edge gutters, frames and page headers aren't balloons here.
        if x<=1 or y<=1 or x+bw>=w-1 or y+bh>=h-1:
            continue
        roi=np.s_[y:y+bh,x:x+bw]
        mask=(labels[roi]==i).astype(np.uint8)
        shapes,_=cv2.findContours(mask,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
        if not shapes:continue
        mask[:]=0
        cv2.drawContours(mask,[max(shapes,key=cv2.contourArea)],-1,1,cv2.FILLED)
        m=cv2.erode(mask,erode,borderType=cv2.BORDER_CONSTANT,borderValue=0)>0
        if not m.any() or not np.all(valid[roi][m]):
            continue
        jp=(t[roi]<140)&m;cn=(s[roi]<140)&m
        j=int(jp.sum()); c=int(cn.sum())
        changed=int((changes[roi]&m).sum())
        if min(j,c)<max(45,100*k*k) or changed>min(j,c)*.03:
            continue
        j_near=cv2.dilate(jp.astype(np.uint8),grow)>0
        c_near=cv2.dilate(cn.astype(np.uint8),grow)>0
        difference=.5*((jp&~c_near).sum()/j+(cn&~j_near).sum()/c)
        if difference<.24:
            continue
        _,_,letters,_=cv2.connectedComponentsWithStats(jp.astype(np.uint8))
        count=sum(max(3,8*k*k)<=v[4]<=1100*k*k and v[2]<=60*k and v[3]<=80*k for v in letters[1:])
        if count<6:
            continue
        findings.append(dict(bbox=[int(x),int(y),int(x+bw),int(y+bh)],target_dark_pixels=j,
            reference_dark_pixels=c, final_changed_pixels=changed, ink_disagreement=round(float(difference),4),
            compact_components=int(count), evidence="bright_container_ink_disagreement", writes_pixels=False))
    return sorted(findings,key=lambda a:-a['ink_disagreement'])[:limit]
