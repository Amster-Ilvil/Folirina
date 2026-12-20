"""Coalesce overlapping detector descriptions of one physical caption.

A detected rectangle and the balloon enclosing the same returned lettering
are not separate layers. Use the enclosed caption as the one owner; keep
nearby open sound effects and deliberate independently edited regions.
"""
from __future__ import annotations
import cv2 as cv
import numpy as np


def _rect_area(b):
    return max(0,b[2]-b[0])*max(0,b[3]-b[1])


def _intersect(a,b):
    return [max(a[0],b[0]),max(a[1],b[1]),min(a[2],b[2]),min(a[3],b[3])]


def caption_owners(donor, regions, edits, *, selected=None):
    available=[]
    for r in regions:
        k=r['id']; e=edits.get(k,{})
        if (r.get('label')!='text' or r.get('focus_review') or e.get('no_paste')
                or e.get('direct_excluded') or e.get('whole_area')
                or (selected is not None and k not in selected)):
            continue
        original=r.get('shape') or r['bbox_xyxy']
        if e.get('donor',original)!=original or e.get('clear',original)!=original:
            # A manual donor selection can deliberately split a caption.
            continue
        available.append(r)
    shadows=[r for r in available if r.get('export_kind')=='tight_text']
    owners=[r for r in available if r.get('export_kind')=='koharu_bubble' and r.get('export_outline')]
    ownership={}
    for shadow in shadows:
        a=shadow['bbox_xyxy']
        wa,ha=a[2]-a[0],a[3]-a[1]
        if min(wa,ha)<10: continue
        pairs=[]
        for own in owners:
            b=own['bbox_xyxy'];wb,hb=b[2]-b[0],b[3]-b[1]
            overlap=_rect_area(_intersect(a,b))
            if min(wb,hb)<10 or overlap<.90*wb*hb or overlap<.46*wa*ha:
                continue
            if not (.7<=wa/wb<=1.45 and .65<=ha/hb<=1.90):
                continue
            if abs((a[0]+a[2])-(b[0]+b[2]))>.40*wb or abs((a[1]+a[3])-(b[1]+b[3]))>.68*hb:
                continue
            ax,ay,au,av=a
            span=donor[ay:av,ax:au]
            if span.size==0: continue
            interior=np.zeros(span.shape[:2],np.uint8)
            cv.fillPoly(interior,[np.asarray(own['export_outline'],np.int32)-[ax,ay]],1)
            neutral=(span.min(2)<215)&(np.ptp(span,axis=2)<55)
            stable=cv.erode(interior,np.ones((9,9),np.uint8))!=0
            bx,by,bu,bv=_intersect(a,b)
            shared=np.zeros_like(stable); shared[by-ay:bv-ay,bx-ax:bu-ax]=True
            # Exclude rule lines, binding and foreign coloured glyphs from
            # the equivalence witness. Require the actual neutral caption
            # to be shared, not merely two intersecting rectangles.
            n,ids,stats,_=cv.connectedComponentsWithStats(neutral.astype(np.uint8),connectivity=8)
            counts=np.bincount(ids[stable&neutral],minlength=n)
            left,top,ww,hh,area=stats.T
            glyph=(area>=9)&(ww<=.36*wb)&(hh<=.40*hb)&(counts>=.80*area)
            glyph[0]=False
            text=glyph[ids]&neutral
            common=np.count_nonzero(text&shared); total=np.count_nonzero(text)
            if common<90 or common<.84*total:
                continue
            pairs.append((common/total,common,own['id']))
        if pairs:
            ownership[shadow['id']]=max(pairs)[2]
    return ownership
