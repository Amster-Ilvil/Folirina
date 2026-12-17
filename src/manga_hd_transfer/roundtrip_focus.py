"""Geometry for translation exports only. It never increases paste authorization."""
from __future__ import annotations
import cv2 as cv
import numpy as np
from .roundtrip_geometry import bounds, is_polygon, validate

def pad(box,w,h,n):
    a,b,c,d=box
    return [max(0,a-n),max(0,b-n),min(w,c+n),min(h,d+n)]

def cover(a,b):
    x,y,r,d=a;u,v,s,t=b
    return max(0,min(r,s)-max(x,u))*max(0,min(d,t)-max(y,v))

def area(box):
    return (box[2]-box[0])*(box[3]-box[1])

def bubble_outline(mask,w,h):
    # Convert model mask to original coordinates once; keep only its dominant component.
    m=np.asarray(mask,np.uint8)
    mh,mw=m.shape
    contours,_=cv.findContours(m,cv.RETR_EXTERNAL,cv.CHAIN_APPROX_SIMPLE)
    if not contours:return None
    ctr=max(contours,key=cv.contourArea)
    if cv.contourArea(ctr)<.74*np.count_nonzero(m) or cv.contourArea(ctr)>.23*mw*mh:
        return None
    pts=np.rint((ctr.reshape(-1,2)+.5)*[w/mw,h/mh]-.5).astype(np.int32)
    pts=np.clip(pts,[0,0],[w-1,h-1]).astype(np.int32)
    for scale in (.004,.008,.016,.025):
        try:
            poly=validate(cv.approxPolyDP(pts,max(1,cv.arcLength(pts,True)*scale),True).reshape(-1,2).tolist(),w,h)
            if cv.contourArea(np.asarray(poly,np.int32))<.88*cv.contourArea(pts):return None
            return poly
        except ValueError:pass
    return None

def apply_focus(rows,bubbles,w,h):
    found=[]
    for b in bubbles:
        if not 0<area(b['bbox_xyxy'])<=.30*w*h:continue
        outline=bubble_outline(b['mask'],w,h)
        if outline is not None:
            found.append((outline,bounds(outline)))
    for r in rows:
        box=r['bbox_xyxy']; x,y,rr,bb=box
        if r['label']=='sfx' and (rr-x)>.70*w and (bb-y)>.50*h:
            # Nearly page-wide art mistaken for a single SFX must be reviewed.
            # Keep it editable, but do not automatically expose the rectangle.
            r['focus_review']=True
        margin=max(5,min(12,round(min(w,h)*.009)))
        if r['label']=='text':
            eligible=[]
            for outline, ob in found:
                if area(ob)<area(box)*.98 or area(ob)>area(box)*11 or cover(ob,box)<.95*area(box):continue
                inter=np.zeros((bb-y,rr-x),np.uint8)
                cv.fillPoly(inter,[np.asarray(outline,np.int32)-np.asarray([x,y],np.int32)],1)
                if inter.mean()>=.94:
                    eligible.append((area(ob),outline))
            if eligible:
                outline=min(eligible,key=lambda a:a[0])[1]
                a,b,c,d=bounds(outline)
                r.update(export_outline=outline,export_kind='koharu_bubble',export_margin=min(4,margin),
                         gemini_context_bbox_xyxy=pad([min(x,a),min(y,b),max(rr,c),max(bb,d)],w,h,margin))
                continue
        r.update(export_kind='tight_text' if r['label']=='text' else 'tight_sfx',export_margin=margin,
                 gemini_context_bbox_xyxy=pad(box,w,h,margin))
    return rows

def focus_alpha(region, shape, context, w,h):
    a,b,c,d=context
    outline=region.get('export_outline')
    if outline is None:
        if not is_polygon(shape):
            return np.full((d-b,c-a),255,np.uint8)
        outline=shape
    outline=validate(outline,w,h)
    pts=np.asarray(outline,np.int32)-np.array([a,b],np.int32)
    mask=np.zeros((d-b,c-a),np.uint8)
    cv.fillPoly(mask,[pts],255)
    mar=max(0,min(12,int(region.get('export_margin',4))))
    if not mar:return mask
    return cv.dilate(mask,cv.getStructuringElement(cv.MORPH_ELLIPSE,(2*mar+1,2*mar+1)))
