"""Repair missed white body chambers in *confirmed* outlined lettering.
Never paint open exterior, preserve original black keyline and genuine
counter geometry; use matching local stroke and existing face evidence.
"""
import cv2 as cv
import numpy as np
from scipy.ndimage import distance_transform_edt

def restore(layer,raw,face,base_alpha,*,permit=None):
    box,A,C,anchor=layer
    A=A.copy();C=C.copy()
    gray=cv.cvtColor(raw,cv.COLOR_RGB2GRAY)
    # Do not treat filled ordinary black text or other art as outlined face.
    if face.sum()<max(40,.45*np.count_nonzero(base_alpha>=.52)):
        return layer,{'repair_pixels':0}
    if permit is None:permit=np.ones(A.shape,bool)
    neutral=(raw.max(2).astype(np.int16)-raw.min(2).astype(np.int16))<=24
    solid=gray<170
    free=np.pad(np.uint8(~solid),1,constant_values=1);cv.floodFill(free,None,(0,0),2,flags=4)
    exterior=free[1:-1,1:-1]==2
    chamber=free[1:-1,1:-1]==1
    n,labels,stats,_=cv.connectedComponentsWithStats(np.uint8(chamber),connectivity=4)
    near_face=distance_transform_edt(~face)
    to_ext=distance_transform_edt(~exterior)
    recovered=np.zeros(A.shape,bool);witnesses=[]
    for i,(x,y,w,h,area) in enumerate(stats[1:],1):
        part=labels==i
        miss=part&~face&(gray>=185)&neutral&(A<.98)&permit&(base_alpha<.70)
        if not miss.any():continue
        # Any accepted face spanning a large majority of the SAME enclosed
        # compartment is evidence for the rest of that chamber; do not expand
        # its outer black wall.
        ratio=np.count_nonzero(part&face)/area
        supported=ratio>=.70
        why='same-face continuation'
        if not supported and ratio<.08 and 9<=area<=100:
            # Detached strokes: a narrow straight strip, oblique short stroke
            # or compact dot bounded by a dark wall of the same verified glyph.
            yy,xx=np.nonzero(part)
            (_, _),(rw,rh),_=cv.minAreaRect(np.column_stack([xx,yy]).astype(np.float32))
            sh,lo=sorted((rw+1,rh+1))
            ctr,_=cv.findContours(np.uint8(part),cv.RETR_EXTERNAL,cv.CHAIN_APPROX_SIMPLE)
            contour_area=cv.contourArea(ctr[0]);hull=max(1.,cv.contourArea(cv.convexHull(ctr[0])))
            aspect=lo/max(1.,sh);solidity=contour_area/hull
            local=(slice(max(0,y-7),min(A.shape[0],y+h+7)),slice(max(0,x-7),min(A.shape[1],x+w+7)))
            local_face=face[local].sum()
            # Only a stroke-size cavity immediately adjacent to true face.
            # Broad or independently nested counter spaces remain untouched.
            strip=(aspect>=2.2 and sh<=5.5 and solidity>=.55)
            dot=(aspect>=1.45 and sh<=6.5 and lo<=11 and solidity>=.75)
            supported=((strip or dot) and local_face>=24 and
                       np.quantile(near_face[part],.25)<=3.0 and
                       np.median(near_face[part])<=4.2 and
                       np.min(to_ext[part])>=2.5 and
                       np.median(gray[part])>=225)
            why='closed strip/dot with verified sibling'
        if not supported:continue
        recovered|=miss
        witnesses.append({'box':[int(x),int(y),int(w),int(h)],'pixels':int(miss.sum()),'why':why})
    # Full opaque donor pigment only at approved white-body pixels. Retain
    # original gray AA sample for a genuinely gray edge; restore near-white
    # neutral stroke body to opaque white.
    color=raw.copy();color[(gray>=235)&neutral]=255
    A[recovered]=1;C[recovered]=color[recovered]
    assert not np.any(recovered&exterior)
    assert not np.any(recovered&solid)
    assert not np.any(recovered&(base_alpha>=.70))
    assert np.array_equal(A[~recovered],layer[1][~recovered])
    return (box,A,C,anchor),{'repair_pixels':int(recovered.sum()),'witnesses':witnesses,'repaired_bright':int((recovered&(gray>=200)).sum()),'mask':recovered}
