"""Conservative instance-mask grouping for paired text detection.

Low-score instances can extend a confident, geometrically supported group;
they never create a new region or bridge otherwise distinct text groups.
No OCR, image upload, or external model is used here.
"""
from __future__ import annotations

import cv2
import numpy as np
from .koharu_mask_codec import encode_mask, decode_mask


def _area(b):
    return max(0,b[2]-b[0])*max(0,b[3]-b[1])


def _same(a,b):
    x,y=a['bbox_xyxy'],b['bbox_xyxy']
    inter=max(0,min(x[2],y[2])-max(x[0],y[0]))*max(0,min(x[3],y[3])-max(x[1],y[1]))
    aa,bb=_area(x),_area(y)
    if not min(aa,bb) or inter/min(aa,bb)<.76 or inter/(aa+bb-inter)<.25:
        return False
    m,n=a['_comparison_mask'],b['_comparison_mask']
    minimum=min(int(m.sum()),int(n.sum()))
    return minimum>=8 and int(np.count_nonzero(m&n))/minimum>=.86


def fuse_candidates(rows, width, height, *, thresholds=None):
    """Merge duplicates, retaining original confidence and mask evidence.

    Rows are copied, and all emitted groups require at least one accepted
    primary detection. Comparison uses at most a 288x288 grid regardless of
    page size, so native-resolution masks do not cause quadratic memory use.
    Missing/invalid masks cannot authorize candidate fusion.
    """
    thresholds=thresholds or {'text':.25,'sfx':.20}
    valid=[];fallback=[]
    for row in rows:
        r=dict(row)
        label=r.get('label')
        if label not in thresholds:continue
        strong=float(r.get('score',0))>=float(thresholds[label])
        try:
            payload=r['cleanup_glyph_mask']
            shape=tuple(map(int,payload['canvas']))
            native=decode_mask(payload,shape)>0
            if not native.any():raise ValueError('empty')
            compare=cv2.resize(native.astype('uint8'),(288,288),interpolation=cv2.INTER_AREA)>0
            if int(compare.sum())<8:raise ValueError('too small')
        except (KeyError,TypeError,ValueError,cv2.error):
            if strong:fallback.append(r)
            continue
        if not strong and float(r.get('score',0))<.15:continue
        r['_comparison_mask']=compare;r['_primary']=strong
        valid.append(r)
    ordered=sorted((r for r in valid if r['_primary']),key=lambda r:(-float(r['score']),r['id']))
    groups=[]
    for row in ordered:
        hits=[g for g in groups if any(_same(row,x) for x in g)]
        if len(hits)==1:hits[0].append(row)
        elif len(hits)>1:
            # A single ambiguous proposal must not combine two independent
            # established groups. Treat as another candidate for review.
            groups.append([row])
        else:groups.append([row])
    for row in sorted((r for r in valid if not r['_primary']),key=lambda r:(-float(r['score']),r['id'])):
        hits=[g for g in groups if any(x['_primary'] and _same(row,x) for x in g)]
        if len(hits)==1:hits[0].append(row)
    result=list(fallback)
    for g in groups:
        seed=g[0]
        r={k:v for k,v in seed.items() if not k.startswith('_')}
        b=[min(x['bbox_xyxy'][0] for x in g),min(x['bbox_xyxy'][1] for x in g),max(x['bbox_xyxy'][2] for x in g),max(x['bbox_xyxy'][3] for x in g)]
        # Do not allow a small text seed to balloon into page-wide artwork.
        if _area(b)>max(3*_area(seed['bbox_xyxy']),.008*width*height) and len(g)>1:
            g=[seed];b=list(seed['bbox_xyxy'])
        canvas=tuple(map(int,seed['cleanup_glyph_mask']['canvas']))
        union=np.zeros(canvas,bool)
        for x in g:
            native=decode_mask(x['cleanup_glyph_mask'],tuple(map(int,x['cleanup_glyph_mask']['canvas'])))>0
            if native.shape!=canvas:native=cv2.resize(native.astype('uint8'),(canvas[1],canvas[0]),interpolation=cv2.INTER_NEAREST)>0
            union|=native
        r['bbox_xyxy']=b
        r['cleanup_glyph_mask']=encode_mask(union)
        r['candidate_ids']=[x['id'] for x in g]
        r['candidate_recovered']=sum(not x['_primary'] for x in g)
        dx=min(83,max(29,round((b[2]-b[0])*.32)));dy=min(100,max(32,round((b[3]-b[1])*.24)))
        r['gemini_context_bbox_xyxy']=[max(0,b[0]-dx),max(0,b[1]-dy),min(width,b[2]+dx),min(height,b[3]+dy)]
        result.append(r)
    return sorted(result,key=lambda r:r['id'])
