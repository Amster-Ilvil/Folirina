"""Late Direct-only recovery of destroyed reverse lettering in scaled scans."""
from __future__ import annotations
import cv2
import numpy as np
from ..cross_scale_reverse_proof import cross_scale_reverse_regions


def recover_cross_scale_reverse(source,target,rendered,reg,se,te):
    h,w=target.shape[:2];out=rendered.copy();mask=np.zeros((h,w),np.uint8)
    diag={'policy':'direct_cross_scale_reverse_structural_v1','applied':0,'regions':[],'pixels':0}
    if source.shape==target.shape or target.shape!=rendered.shape:return out,mask,diag
    H=np.asarray(reg.matrix,np.float64)
    if H.shape!=(3,3) or not np.isfinite(H).all() or abs(np.linalg.det(H))<1e-9:return out,mask,diag
    aligned=cv2.warpPerspective(source,H,(w,h),flags=cv2.INTER_LINEAR,borderValue=(255,)*3)
    valid=cv2.warpPerspective(np.ones(source.shape[:2],np.uint8),H,(w,h),flags=cv2.INTER_NEAREST)>0
    S,T,F=[cv2.cvtColor(im,cv2.COLOR_BGR2GRAY).astype(np.int16) for im in (aligned,target,rendered)]
    for sl,protected,so,to,proof in cross_scale_reverse_regions(se,te,aligned,target,reg,valid):
        so=so&protected;to=to&protected
        s,t,f=S[sl],T[sl],F[sl]
        ret=float(np.mean(np.abs(f[so]-s[so])<=np.abs(f[so]-t[so])))
        clear=float(np.mean(np.abs(f[to]-s[to])<np.abs(f[to]-t[to])))
        # Only intervene when actual output lost most source lettering. A
        # correctly rendered region, or an unchanged region, is not rewritten.
        if ret>.25 or clear<.80 or np.any(mask[sl]) or mask.sum()/255+protected.size>.09*h*w:continue
        if np.mean(np.abs(f[so]-s[so]))<60:continue
        # Preserve previously rendered edge pixels. Source raster is exact
        # everywhere except a non-letter margin, including its outlines.
        inner=np.ones(protected.shape,np.uint8);inner[[0,-1],:]=0;inner[:,[0,-1]]=0
        d=cv2.distanceTransform(inner,cv2.DIST_L2,5)
        alpha=np.clip(d/7,0,1);alpha[protected]=1
        blend=np.rint(aligned[sl].astype(np.float32)*alpha[...,None]+rendered[sl].astype(np.float32)*(1-alpha[...,None])).astype(np.uint8)
        changed=np.any(blend!=rendered[sl],axis=2);out[sl][changed]=blend[changed];mask[sl][changed]=255
        if changed.any():diag['regions'].append({**proof,'before_source_retention':ret,'before_target_clear':clear,'pixels':int(changed.sum())})
    diag['applied']=len(diag['regions']);diag['pixels']=int(np.count_nonzero(mask));return out,mask,diag
