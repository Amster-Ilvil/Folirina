"""Non-destructive paper/gradient lettering for reviewed ROIs, including colored SFX."""
import cv2 as cv
import numpy as np

def base_and_clear(src, zone, color):
    l,t,w,h=cv.boundingRect(zone)
    if w<3 or h<3:raise ValueError('Empty clear range')
    roi=(slice(t,t+h),slice(l,l+w))
    raw=src[roi].astype(np.float32)
    selected=zone[roi]>0
    rgb=np.float32(color)
    if np.max(rgb)-np.min(rgb)<14:
        g=cv.cvtColor(src[roi],cv.COLOR_RGB2GRAY)
        chroma=(raw.max(axis=2)-raw.min(axis=2))>25
        selected=selected & (cv.dilate(chroma.astype(np.uint8),np.ones((3,3),np.uint8))==0)
        strong=(g<215)&selected
        seed=(g<239)&selected
        clean=(g>243)&selected
        # Flat-paper median, rather than filling glyph holes with a fixed off-white value.
        # Rows/columns of paper noise remain untouched unless connected to visible ink.
        values=raw[clean]
        if values.shape[0]<20:raise ValueError('Bright paper evidence insufficient')
        median=np.median(values,axis=0)
        bg=np.broadcast_to(median,raw.shape).copy()
    else:
        # Purple SFX on a nearly uniform horizontal pink gradient. Robust lighting by row.
        g=raw[:,:,1]
        quant=np.percentile(g,65,axis=1)
        clean=(g>=quant[:,None]-5)&selected
        rows=np.stack([np.median(raw[i,clean[i]],axis=0) if clean[i].sum()>=3 else np.percentile(raw[i],65,axis=0) for i in range(h)])
        rows=cv.GaussianBlur(rows[:,None,:].astype(np.float32),(1,15),3,borderType=cv.BORDER_REPLICATE)
        bg=np.broadcast_to(rows,raw.shape).copy()
        d=bg[:,:,1]-g
        strong=(d>35)&selected
        seed=(d>8)&selected
    _, labels,stats,_=cv.connectedComponentsWithStats(seed.astype(np.uint8))
    good=[]
    for k,(_,_,cw,ch,area) in enumerate(stats[1:],1):
        if area<3: continue
        mask=labels==k
        if not np.any(strong&mask):continue
        if cw>=.91*w and ch<max(5,h*.10): continue
        if ch>=.91*h and cw<max(5,w*.10): continue
        good.append(k)
    ink=np.isin(labels,good)
    clear=(cv.dilate(np.uint8(ink),cv.getStructuringElement(cv.MORPH_ELLIPSE,((5,5) if np.ptp(rgb)<14 else (7,7))))>0)&selected
    return roi,np.uint8(np.rint(bg).clip(0,255)),clear

def lifted_alpha(donor, base, color):
    donn=donor.astype(np.float32)
    base=base.astype(np.float32)
    color=np.array(color,np.float32)
    delta=base-color
    scale=np.sum(delta*delta,axis=2)
    a=np.sum((base-donn)*delta,axis=2)/np.maximum(25,scale)
    a=np.clip((a-.034)/.926,0,1)
    # JPEG specks are not letters: antialias fringes must touch an actual stroke.
    seed=cv.dilate(np.uint8(a>.24),cv.getStructuringElement(cv.MORPH_ELLIPSE,(5,5)))>0
    return np.where(seed,a,0).astype(np.float32)
