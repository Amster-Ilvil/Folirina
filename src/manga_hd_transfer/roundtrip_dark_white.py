"""Uniform white lettering preset for independent full-sheet raster ink.

All face pigment is white. Only the narrow black keyline responds to the
clean plate. Preserve genuine imported white-faced black outlines, and
recover missed closed stroke chambers using observed donor topology.
No OCR, resynthesis, detection box clipping or change to archived base ink.
"""
from __future__ import annotations
import cv2 as cv
import numpy as np
from scipy.ndimage import distance_transform_edt
from .roundtrip_ink_palette import composite_outline
from .roundtrip_stroke_geometry import opposing_channel_mask,preserve_open_channels
from .roundtrip_lettering_defaults import opaque_white_faces
from .roundtrip_white_body_recovery import restore

MODE='dark_white'

def spans(v):
    d=np.diff(np.r_[False,v,False].astype(np.int8))
    return [(int(a),int(b)) for a,b in zip(np.flatnonzero(d==1),np.flatnonzero(d==-1))]

def regular_grid(a):
    """Use actual gaps in the solid ink. If a connected stroke crosses a
    proposed cell boundary reject the grid; irregular/diagonal lettering
    is styled as one layer instead of clipping or re-extraction."""
    s=a>=.52
    xs=spans(s.sum(0)>1);ys=spans(s.sum(1)>1)
    if not xs or not ys:return None
    def check(bands):
        w=np.array([b-a for a,b in bands],float);med=np.median(w)
        return med>=12 and np.mean((w>=.60*med)&(w<=1.4*med))>=.85,med
    okx,wx=check(xs);oky,wy=check(ys)
    if not (okx and oky and .60<=wx/wy<=1.65):return None
    xb=[0]+[(xs[i][1]+xs[i+1][0])//2 for i in range(len(xs)-1)]+[a.shape[1]]
    yb=[0]+[(ys[i][1]+ys[i+1][0])//2 for i in range(len(ys)-1)]+[a.shape[0]]
    owner=np.zeros(s.shape,np.int32);cells=[]
    for y0,y1 in zip(yb,yb[1:]):
        for x0,x1 in zip(xb,xb[1:]):
            crop=s[y0:y1,x0:x1]
            if crop.sum()<8:continue
            l,t,w,h=cv.boundingRect(np.uint8(crop))
            if w>.04*s.shape[1] or h>.04*s.shape[0] or crop.sum()>=12:
                cells.append((x0,y0,x1,y1));owner[y0:y1,x0:x1]=len(cells)
    if len(cells)<2 or len(cells)>200:return None
    n,labels=cv.connectedComponents(np.uint8(s),connectivity=8)
    low=np.full(n,np.iinfo(np.int32).max,np.int32);high=np.zeros(n,np.int32)
    np.minimum.at(low,labels[s],owner[s]);np.maximum.at(high,labels[s],owner[s])
    if np.any(low[1:]!=high[1:]) or np.any(low[1:]==0):return None
    return owner,cells

def _luminance(v):
    v=np.asarray(v,np.float32)/255.
    return np.where(v<=.04045,v/12.92,((v+.055)/1.055)**2.4)

def _contrast_ring(a, plate, permit, width=None):
    """Straight-alpha black keyline rendered only under actual stroke
    support. All local variation is confined to edge width."""
    a=a.astype(np.float32,copy=True)
    if not np.any(a>0):
        return a,np.zeros((*a.shape,3),np.uint8),np.zeros(a.shape,bool)
    forced=None if width is None else float(width)
    solid=a>=.52
    if not solid.any():
        solid=(a>.14) if np.any(a>.14) else a>0
    dist,near=distance_transform_edt(~solid,return_indices=True)
    clean=a.copy()
    clean[(clean>0)&(clean<.14)&(dist>2.25)]=0
    grid=regular_grid(a)
    owner,cells=grid if grid is not None else (np.ones(a.shape,np.int32),[(0,0,a.shape[1],a.shape[0])])
    owner_near=owner[near[0],near[1]]
    face=clean.copy();m=clean>=.14
    # Preserve the donor coverage on the antialiased fringe and only
    # boost the core to opaque white.  A plain smoothstep thins every
    # fringe pixel below 50% coverage, so white strokes rendered
    # narrower than the donor glyph and their edges went grey where
    # the plate showed through.  Lettering renderers composite the
    # stroke behind a full-coverage fill (paint-order: stroke fill);
    # max(coverage, smoothstep) is that fill for raster ink.
    face[m]=np.maximum(clean[m],clean[m]*clean[m]*(3-2*clean[m]))
    face[clean>=.87]=1.
    bg=cv.cvtColor(plate,cv.COLOR_RGB2GRAY)
    if forced is None:
        # One uniform keyline width for the whole layer, scaled by
        # glyph size like every other lettering stroke (koharu:
        # stroke proportional to size, capped at 1/8 em;
        # manga-translator-ui: 0.07 em default).  The previous fixed
        # 0.85-2.25 px, re-decided per glyph cell from local plate
        # contrast and multiplied by 0.28 on dark cells, made the
        # black edge around white text uneven within one caption,
        # hairline on large SFX and counter-filling on small text.
        # Plate brightness only picks the ratio, once per layer:
        # a near-black plate needs just a separating hairline, a
        # mid/light busy plate needs a real keyline.
        from .roundtrip_sfx_backing import estimate_em
        em=estimate_em(solid)
        ring_zone=(dist>=2)&(dist<=max(6.,0.18*em))&permit
        median=float(np.median(bg[ring_zone])) if int(ring_zone.sum())>=24 else 0.
        ratio=.035 if median<=70 else .05 if median<=150 else .065
        layer_width=float(np.clip(ratio*em,1.25,5.))
    else:
        layer_width=max(0.,forced)
    ring=np.zeros_like(a)
    H,W=a.shape
    for i,(cx0,cy0,cx1,cy1) in enumerate(cells,1):
        # A halo includes every generated keyline sample while
        # avoiding repeated full-frame distance transforms on dense pages.
        halo=int(max(5,np.ceil(layer_width)+2))
        win=np.s_[max(0,cy0-halo):min(H,cy1+halo),max(0,cx0-halo):min(W,cx1+halo)]
        gm=solid[win]&(owner[win]==i)
        if not gm.any():continue
        width=layer_width
        if width<=0:
            continue
        dd=cv.distanceTransform(np.uint8(~gm),cv.DIST_L2,cv.DIST_MASK_PRECISE)
        # Sub-pixel smooth Euclidean distance ramp avoids the stair-stepped
        # jagged outline produced by discrete ellipse dilation.
        edge=np.clip(width+0.5-dd,0.0,1.0).astype(np.float32)
        edge*=((owner_near[win]==i)&~gm&permit[win])
        np.maximum(ring[win],edge,out=ring[win])
    seam=opposing_channel_mask(solid,ring>0,3)
    seam&=(bg<145)|(dist>=3.0)
    ring[seam]=0
    ring=preserve_open_channels(solid,clean>.14,ring,seam,3)
    ring[~permit]=0
    C=np.full((*a.shape,3),255,np.float32)
    composite_outline(face,C,ring,np.array([12,12,12],np.float32))
    assert np.all(face[a>=.52]>=a[a>=.52]-1e-6)
    return face,np.uint8(np.rint(C)),ring>0

def render(donor,raw_alpha,raw_rgb,plate,permit,auto_alpha,auto_rgb,face_evidence,outline_px=None):
    """Style only an independent layer. auto_alpha/auto_rgb contain the
    original no-extra-rim automatic white-face layer. Guards apply to newly
    recovered pixels and generated keyline, not to existing actual ink."""
    a=np.asarray(raw_alpha,np.float32);own=a>0
    white=np.uint8(np.rint(255*(1-a[...,None])+raw_rgb*a[...,None]))
    face=opaque_white_faces(white)
    if face_evidence is not None:face |= np.asarray(face_evidence,bool)
    face &= permit|own
    core=int(np.count_nonzero(a>=.52))
    # A single enclosed paper hole in ordinary black text is ambiguous.
    # Require repeated face witnesses before preserving existing dark outlines.
    _,_,face_stats,_=cv.connectedComponentsWithStats(np.uint8(face),connectivity=8)
    verified=(face.sum()>=max(40,.45*core) and core>=8 and
              np.count_nonzero(face_stats[1:,cv.CC_STAT_AREA]>=8)>=2)
    if verified:
        layer=([0,0,a.shape[1],a.shape[0]],auto_alpha,
               np.uint8(np.rint(auto_rgb)),[0.,0.])
        repaired,detail=restore(layer,donor,face,a,permit=permit)
        _,A,C,_=repaired
        neutral=(C.max(2).astype(np.int16)-C.min(2).astype(np.int16))<=12
        black=neutral&(C.max(2)<=55)&(A>=.65)
        whitecore=neutral&(C.min(2)>=230)&(A>=.90)
        C[black]=np.rint(C[black]*.35).astype(np.uint8)
        A[black]=np.minimum(1.,A[black]*1.055)
        C[whitecore]=255
        # A frame may mix existing outlined white SFX and ordinary black
        # lettering. A clearly independent black component far from all
        # verified white chambers is not an existing dark keyline.
        strong=a>=.52
        n,labels,stats,_=cv.connectedComponentsWithStats(np.uint8(strong),connectivity=8)
        nearface=distance_transform_edt(~face)
        nearest=np.full(n,np.inf,np.float32)
        np.minimum.at(nearest,labels[strong],nearface[strong])
        isolated=(nearest>5)&(stats[:,cv.CC_STAT_AREA]>=8);isolated[0]=False
        independent=isolated[labels]&strong
        extra_outline=0
        if independent.any():
            distance,loc=distance_transform_edt(~strong,return_indices=True)
            own_solid=isolated[labels[loc[0],loc[1]]]&own&(distance<=3.)
            independent_alpha=np.where(own_solid,a,0)
            A[own_solid]=0;C[own_solid]=0
            available=permit&((A<=.01)|own_solid)
            wa,wc,rim=_contrast_ring(independent_alpha,plate,available,outline_px)
            hit=wa>0
            A[hit]=wa[hit];C[hit]=wc[hit]
            extra_outline=int(rim.sum())
        return A,C,dict(recovered=int(detail['repair_pixels']),outlined=True,
                       outline_pixels=extra_outline,face_pixels=int(whitecore.sum())+int(independent.sum()))
    A,C,rim=_contrast_ring(a,plate,permit|own,outline_px)
    return A,C,dict(recovered=0,outlined=False,outline_pixels=int(rim.sum()),
                   face_pixels=int(np.count_nonzero(a>=.52)))
