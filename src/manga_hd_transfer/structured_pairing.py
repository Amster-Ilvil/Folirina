"""Conservative, read-only SOURCE→TARGET correspondence. Not render authority."""
from __future__ import annotations
import math
from pathlib import Path
import cv2
import numpy as np
from .structured_layers import LayerPage, _json, _read
from .registration_geometry import normalize_registration_matrix

KINDS=('panel','bubble','sfx','text')

def _iou(a,b):
    x,y,u,v=a; i,j,k,l=b
    inter=max(0,min(u,k)-max(x,i))*max(0,min(v,l)-max(y,j))
    return inter/max(1,(u-x)*(v-y)+(k-i)*(l-j)-inter)

def _project(box,m,shape):
    x,y,u,v=box; pts=np.array([[x,y,1],[u,y,1],[u,v,1],[x,v,1]],float)@m.T
    z=pts[:,2]
    if np.any(abs(z)<1e-9) or np.any(z*z[0]<=0): return None
    q=pts[:,:2]/z[:,None]
    if not np.isfinite(q).all():return None
    h,w=shape; a,b=np.maximum(q.min(0),[0,0]);c,d=np.minimum(q.max(0),[w,h])
    return (float(a),float(b),float(c),float(d)) if a<c and b<d else None

def _duplicates(page):
    # Same-position text/SFX: keep SFX as review identity, preserve both detections.
    flags={}
    for t in page.regions:
        if t.kind!='text':continue
        for s in page.regions:
            if s.kind=='sfx' and _iou(t.box,s.box)>=.85:
                flags[t.id]=s.id;break
    # A large text candidate that overlaps two separate child text regions is
    # a group/individual ambiguity; do not assign all three as independent text.
    texts=[r for r in page.regions if r.kind=='text' and r.id not in flags]
    for big in texts:
        a,b,c,d=big.box; area=(c-a)*(d-b)
        children=[]
        for small in texts:
            if small.id==big.id:continue
            x,y,u,v=small.box;sa=(u-x)*(v-y)
            inter=max(0,min(c,u)-max(a,x))*max(0,min(d,v)-max(b,y))
            if sa<area*.80 and inter/max(sa,1)>=.85:children.append(small)
        if any(_iou(p.box,q.box)<.15 for i,p in enumerate(children) for q in children[i+1:]):
            flags[big.id]='group_candidate'
    return flags

def persisted_registration(root,source,target):
    """Require exact saved original images and explicit validated geometry."""
    if root is None:raise ValueError('无页面工作区')
    root=Path(root)
    for role,im in [('source',source),('target',target)]:
        saved=_read(root,role+'_original.png',cv2.IMREAD_COLOR)
        if saved is None or not np.array_equal(saved,im):raise ValueError(f'{role.upper()} 原图缺失或与当前页面不同')
    row=_json(root/'project.json').get('registration') or _json(root/'.cache'/'registration.json').get('payload')
    if not isinstance(row,dict) or 'matrix' not in row:raise ValueError('无显式配准矩阵')
    if list(row.get('source_size',[]))!=list(source.shape[:2][::-1]) or list(row.get('target_size',[]))!=list(target.shape[:2][::-1]):raise ValueError('配准尺寸不一致')
    confidence=float(row.get('confidence',0))
    if not math.isfinite(confidence) or confidence<.65:raise ValueError('配准置信度不足')
    return normalize_registration_matrix(row['matrix'])

def pair_layers(source:LayerPage,target:LayerPage,matrix):
    m=normalize_registration_matrix(matrix)
    sf,tf=_duplicates(source),_duplicates(target)
    s=[r for r in source.regions if r.kind in KINDS and r.id not in sf]
    t=[r for r in target.regions if r.kind in KINDS and r.id not in tf]
    projected={r.id:_project(r.box,m,target.shape) for r in s}
    paired={}; used=set(); matches=[]; candidates=[]
    # Parent pairs first; text is only a geometric suggestion, not text identity.
    for kind in KINDS:
        sk=[r for r in s if r.kind==kind];tk=[r for r in t if r.kind==kind]
        scores={}
        for a in sk:
            for b in tk:
                if projected[a.id] is None:continue
                if a.parent and a.parent in paired and b.parent!=paired[a.parent]:continue
                score=_iou(projected[a.id],b.box)
                if score>=.15:scores[a.id,b.id]=score
        threshold=.55 if kind in ('panel','bubble') else .35
        for a in sk:
            ranking=sorted(((v,k[1]) for k,v in scores.items() if k[0]==a.id),reverse=True)
            if not ranking:continue
            score,bid=ranking[0]
            rev=sorted(((v,k[0]) for k,v in scores.items() if k[1]==bid),reverse=True)
            margin=min(score-(ranking[1][0] if len(ranking)>1 else 0),score-(rev[1][0] if len(rev)>1 else 0))
            if score>=threshold and rev[0][1]==a.id and margin>=.12 and bid not in used:
                paired[a.id]=bid;used.add(bid);matches.append(dict(kind=kind,source=a.id,target=bid,iou=round(score,4),margin=round(margin,4),status='geometry_candidate'))
            else:candidates.append(dict(kind=kind,source=a.id,target=bid,iou=round(score,4),status='review_required'))
    return dict(schema='folirina-structured-pairs-v2',read_only=True,render_authority=False,matrix=m.tolist(),matches=matches,ambiguous=candidates,source_flags=sf,target_flags=tf,unmatched_source=[r.id for r in s if r.id not in paired],unmatched_target=[r.id for r in t if r.id not in used])
