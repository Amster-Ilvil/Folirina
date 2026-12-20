"""Recover outlined horizontal lettering overlapping split detector boxes.

A compound outline around an entire row of large glyphs is lettering, not
an invented speech bubble. Only recognize when a parent and two separated
children corroborate the same row, on a trusted standalone clean plate.
"""
from __future__ import annotations
import cv2 as cv
import numpy as np


def title_groups(donor, coverage, regions, edits):
    layers={}
    shadow={}
    h,w=coverage.shape
    available=[]
    for r in regions:
        key=r['id'];e=edits.get(key,{})
        if r.get('export_kind') not in ('tight_text','tight_sfx') or r.get('export_outline') or r.get('focus_review'):
            continue
        own=r.get('shape') or r['bbox_xyxy']
        if e.get('donor',own)!=own or e.get('clear',own)!=own or e.get('whole_area'):
            continue
        available.append(r)
    for r in available:
        key=r['id']; e=edits.get(key,{})
        if r['export_kind']!='tight_text' or e.get('direct_excluded') or e.get('no_paste'):
            continue
        x,y,u,v=r['bbox_xyxy']; ww,hh=u-x,v-y
        if hh<26 or ww<3.5*hh:continue
        children=[]
        for r2 in available:
            if r2['id']==key:continue
            a,b,c,d=r2['bbox_xyxy']; sw,sh=c-a,d-b
            inset=max(1,round(.04*hh))
            if not (x-inset<=a<c<=u+inset and y-inset<=b<d<=v+inset):continue
            if not (.52*hh<=sh<=1.08*hh and .22*ww<=sw<=.65*ww):continue
            children.append(r2)
        children.sort(key=lambda q:q['bbox_xyxy'][0])
        if len(children)!=2:continue
        if any(edits.get(c['id'],{}).get('direct_excluded') or edits.get(c['id'],{}).get('no_paste')
               for c in children):continue
        left,right=[c['bbox_xyxy'] for c in children]
        if not (0<=right[0]-left[2]<=.32*ww and
                left[2]-left[0]+right[2]-right[0]>=.68*ww):continue
        margin=max(6,round(.12*hh))
        a,b,c,d=max(0,x-margin),max(0,y-margin),min(w,u+margin),min(h,v+margin)
        win=np.s_[b:d,a:c]; tile=donor[win]
        neutral=(tile.min(2)<231)&(np.ptp(tile,axis=2)<48)
        contours,_=cv.findContours(neutral.astype(np.uint8),cv.RETR_EXTERNAL,cv.CHAIN_APPROX_SIMPLE)
        outlines=[]
        for poly in contours:
            gx,gy,gw,gh=cv.boundingRect(poly)
            if .30*hh<=gh<=1.12*hh and .48*hh<=gw<=3.30*hh and cv.contourArea(poly)>=.12*hh*hh:
                if gx>1 and gy>1 and gx+gw<c-a-1 and gy+gh<d-b-1:
                    outlines.append(poly)
        if len(outlines)!=2:continue
        # Each child must contribute its own typographic silhouette, not
        # merely overlap one big ring encompassing both independent words.
        center=sorted(a+cv.boundingRect(poly)[0]+cv.boundingRect(poly)[2]/2 for poly in outlines)
        if any(not q[0]-.30*hh <= k <= q[2]+.30*hh for k,q in zip(center,(left,right))):continue
        stencil=np.zeros(neutral.shape,np.uint8)
        cv.drawContours(stencil,outlines,-1,1,cv.FILLED)
        mask=stencil>0
        if np.count_nonzero(mask&neutral)<max(90,.045*hh*ww):continue
        # White interiors are part of the deliberately outlined title. Only
        # the connected typographic silhouettes acquire an opaque interior.
        source_coverage=np.zeros(mask.shape,bool)
        source_coverage[y-b:v-b,x-a:u-a]=coverage[y:v,x:u]
        if not np.any(source_coverage&mask):continue
        layers[key]=(win,source_coverage,mask)
        shadow.update({q['id']:key for q in children})
    return layers,shadow
