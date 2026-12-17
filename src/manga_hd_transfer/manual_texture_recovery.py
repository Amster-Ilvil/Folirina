"""Manual-only matched reference texture recovery, with local colour fitting.

The registered source supplies texture; the existing colour composite supplies
colour samples. No fabricated pixels outside the operator's mask. The fit is a
candidate, not a substitute for inspecting art / text / registration.
"""
import cv2
import numpy as np


def recover_texture(before, reference, mask, *, radius=20, valid=None, protected=None):
    if before.shape!=reference.shape or before.dtype!=np.uint8 or reference.dtype!=np.uint8 or before.ndim!=3 or before.shape[2]!=3:
        raise ValueError('纹理参考尺寸或类型不一致')
    m=np.asarray(mask,dtype=bool)
    if m.shape!=before.shape[:2] or not m.any() or not 6<=int(radius)<=60:raise ValueError('纹理选区或取样范围无效')
    if valid is None or valid.shape!=m.shape or not np.all(valid[m]):raise ValueError('需要有效的配准参考区域')
    if protected is not None:
        if protected.shape!=m.shape:raise ValueError('中文前景尺寸无效')
        if np.any(m&protected):raise ValueError('选区包含参考文字前景；请先减去文字，避免复制旧字')
    else:
        raise ValueError('纹理匹配要求真实参考文字前景记录')
    ys,xs=np.where(m);x,y,u,v=int(xs.min()),int(ys.min()),int(xs.max()+1),int(ys.max()+1)
    if (u-x)*(v-y)>1_000_000:raise ValueError('请缩小纹理修复选区')
    pad=int(radius)+4;h,w=m.shape;a,b,c,d=max(0,x-pad),max(0,y-pad),min(w,u+pad),min(h,v+pad)
    local=m[b:d,a:c];cur=before[b:d,a:c];ref=reference[b:d,a:c];good=np.asarray(valid[b:d,a:c],bool)&~np.asarray(protected[b:d,a:c],bool)
    # Sample a bounded ring outside the selected pixels; robustly reject text,
    # scan mismatch, and other material/colour surfaces. Affine luminance fit
    # preserves registered source texture while avoiding grey overlays.
    ring=(cv2.dilate(local.astype(np.uint8),cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(2*int(radius)+1,)*2))>0)&~local&good
    if ring.sum()<48:raise ValueError('纹理周围缺少可靠取样像素')
    lum=cv2.cvtColor(ref,cv2.COLOR_BGR2GRAY).astype(np.float64);xx=lum[ring];yy=cur[ring].astype(np.float64)
    keep=np.ones(len(xx),bool);slope=np.ones(3);offset=np.zeros(3)
    for _ in range(4):
        x1,y1=xx[keep],yy[keep]
        if len(x1)<48:raise ValueError('可靠配色样本不足')
        xm=float(np.median(x1));ym=np.median(y1,axis=0);center=x1-xm
        # Flat samples cannot establish contrast; use conservative unit slope.
        if np.percentile(x1,90)-np.percentile(x1,10)<12: slope=np.ones(3)
        else:
            denom=float(np.sum(center**2));slope=np.clip(np.sum(center[:,None]*(y1-ym),axis=0)/max(1,denom),.15,2.5)
        offset=np.median(y1-x1[:,None]*slope,axis=0)
        err=np.mean(np.abs(np.clip(xx[:,None]*slope+offset,0,255)-yy),axis=1)
        med=float(np.median(err));keep=err<=max(12,min(48,med*2.8+4))
    mae=float(np.mean(err[keep])) if keep.any() else 999.;fraction=float(keep.mean());p90=float(np.percentile(err,90))
    if fraction<.55 or mae>20 or p90>75:raise ValueError(f'局部参考配色不可靠（有效样本 {fraction:.0%}，色差 {mae:.1f}），请缩小范围或改用图章')
    # A gentle 2-D colour residual plane can follow an existing sky/paper
    # gradient. Fit only trusted ring pixels, check held-out ring samples and
    # bound the correction across the entire crop. Never extrapolate freely.
    predicted=lum[:,:,None]*slope+offset
    gy,gx=np.indices(local.shape,dtype=np.float64)
    design=np.stack([np.ones_like(gx),(gx-gx.mean())/max(1,gx.shape[1]),(gy-gy.mean())/max(1,gy.shape[0])],axis=-1)
    z=design[ring];residual=yy-predicted[ring];idx=np.flatnonzero(keep);plane_used=False;validation_mae=None
    if len(idx)>=96:
        test=idx[::5];train=np.setdiff1d(idx,test,assume_unique=True)
        if len(train)>=48 and len(test)>=16 and np.linalg.matrix_rank(z[train])==3:
            try:
                coeff=np.linalg.lstsq(z[train],residual[train],rcond=None)[0]
                correction=design@coeff
                base_err=float(np.mean(np.abs(residual[test])))
                fit_err=float(np.mean(np.abs(residual[test]-z[test]@coeff)))
                if np.max(np.abs(correction))<=32 and fit_err+0.5<base_err*.85:
                    predicted+=correction;plane_used=True;validation_mae=fit_err
            except np.linalg.LinAlgError:pass
    predicted=np.clip(np.rint(predicted),0,255).astype(np.uint8)
    out=before.copy();out[b:d,a:c][local]=predicted[local]
    return out,{'samples':int(len(xx)),'inliers':int(keep.sum()),'inlier_fraction':fraction,'inlier_mae':mae,'context_p90':p90,'gradient_fit':plane_used,'gradient_validation_mae':validation_mae,'scope_only':True,'semantic_certified':False}
