"""Local color-gradient repair for an explicitly selected smooth manga background."""
from __future__ import annotations
import cv2 as cv
import numpy as np


def repair_paper(image: np.ndarray, mask: np.ndarray, *, imported_reference: np.ndarray | None = None) -> np.ndarray:
    """Fit to intact paper around the user's exact mask; refuse textured areas."""
    mask=np.asarray(mask,dtype=bool)
    if image.ndim!=3 or image.shape[:2]!=mask.shape or not 4<=int(mask.sum())<=20000:
        raise ValueError('渐变补底只支持小范围，请单独圈住残影。')
    yy,xx=np.nonzero(mask)
    x,y,u,v=int(xx.min()),int(yy.min()),int(xx.max()+1),int(yy.max()+1)
    a,b,c,d=max(0,x-42),max(0,y-42),min(image.shape[1],u+42),min(image.shape[0],v+42)
    sl=np.s_[b:d,a:c]; rgb=image[sl].astype(np.float64); local=mask[sl]
    Y,X=np.indices(local.shape)
    X=(X+a-(x+u-1)/2)/max(22,u-x)
    Y=(Y+b-(y+v-1)/2)/max(22,v-y)
    design=np.stack((np.ones_like(X),X,Y,X*X,X*Y,Y*Y),axis=-1)
    distance=cv.distanceTransform((~local).astype(np.uint8),cv.DIST_L2,5)
    ring=(distance>=4)&(distance<=24)
    why='周围底色不连续，不能安全渐变补底。请缩小选区或改用 LaMa。'
    if imported_reference is not None:
        if imported_reference.shape != image.shape:
            raise ValueError(why)
        original=imported_reference[sl].astype(np.float64)
        # Samples modified by another app are not evidence of intact paper.
        # The caller may write only inside its existing reviewed repair mask.
        agreement=np.abs(original-rgb).max(2)<=3
        ring &= agreement
    if ring.sum()<100:
        raise ValueError(why)
    blurred=cv.GaussianBlur(rgb,(5,5),0)
    smooth=np.abs(rgb-blurred).max(2)<=5
    if np.mean(smooth[ring])<.83:
        raise ValueError(why)
    n=np.count_nonzero(ring & smooth)
    if n<100:
        raise ValueError(why)
    sample=ring & smooth
    basis=design[sample]; colors=rgb[sample]
    # Trim minority line/art pixels and fit again, but insist on agreement
    # from the bulk of unselected paper, not just a conveniently sampled strip.
    keep=np.ones(len(colors),bool)
    for degree in (3,6):
        for _ in range(4):
            fit,_,rank,_=np.linalg.lstsq(basis[keep,:degree],colors[keep],rcond=None)
            if rank<degree:raise ValueError(why)
            delta=np.abs(basis[:,:degree]@fit-colors).max(1)
            keep=delta <= max(7.,float(np.quantile(delta,.76)))
    keep=delta<=8
    if keep.mean()<.82 or np.quantile(delta,.82)>8:
        raise ValueError(why)
    positions=np.column_stack((X[sample][keep],Y[sample][keep]))
    sectors=((positions[:,0]>=0).astype(int)+2*(positions[:,1]>=0))
    if (np.bincount(sectors,minlength=4)>=12).sum()<3:
        raise ValueError(why)
    fit,_,rank,_=np.linalg.lstsq(basis[keep],colors[keep],rcond=None)
    if rank<6 or np.abs(fit[3:]).max()>32:
        raise ValueError(why)
    predicted=design[local]@fit
    if predicted.min() < -1 or predicted.max() > 256:
        raise ValueError(why)
    output=image.copy()
    output[sl][local]=np.rint(np.clip(predicted,0,255)).astype(np.uint8)
    return output
