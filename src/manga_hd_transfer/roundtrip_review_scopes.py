"""Crop-local conflict checks for the review UI, using composition's masks."""
from __future__ import annotations

import math

import numpy as np

from .roundtrip_composite import mask_for
from .roundtrip_geometry import bounds, is_polygon


def scope_contains(outer, inner):
    """True only when every inner pixel was already authorized by outer."""
    l,t,r,b=bounds(outer)
    a,y,c,d=bounds(inner)
    if not (l<=a<c<=r and t<=y<d<=b):
        return False
    if not is_polygon(outer):
        return True
    def moved(shape):
        if is_polygon(shape):
            return [[x-l,y-t] for x,y in shape]
        x,y,u,v=shape
        return [x-l,y-t,u-l,v-t]
    size=(b-t,r-l)
    return not np.any((mask_for(size,moved(inner))>0)&(mask_for(size,moved(outer))==0))


def _scope(edit, width, height):
    shapes = (edit['clear'], edit['donor'])
    rects = [bounds(shape) for shape in shapes]
    a = max(0, min(r[0] for r in rects))
    b = max(0, min(r[1] for r in rects))
    c = min(width, max(r[2] for r in rects))
    d = min(height, max(r[3] for r in rects))
    if a >= c or b >= d:
        raise ValueError('审核框超出原图。')
    box = (a, b, c, d)
    crop = (d-b, c-a)
    active = np.zeros(crop, dtype=bool)
    for shape in shapes:
        if is_polygon(shape):
            offset = [[x-a,y-b] for x,y in shape]
            active |= mask_for(crop,offset)>0
        else:
            x,y,u,v = shape
            active[max(b,y)-b:min(d,v)-b,max(a,x)-a:min(c,u)-a] = True
    return box, active


def select_review_scopes(edits, ordered, width, height, *, probe=()):
    """Keep ordered scopes; probe additional candidates without accepting them."""
    occupied = np.zeros((height,width),dtype=np.int32)
    accepted=set()
    conflicts={}
    groups={}
    for i,e in enumerate(edits):
        token=e.get('whole_area')
        if token:groups.setdefault(token,[]).append(i)
    def bundle(i):
        token=edits[i].get('whole_area')
        return groups.get(token,[i]) if token else [i]
    for indices,commit in [(list(ordered),True),(list(probe),False)]:
        desired=set(indices)
        seen=set()
        for index in indices:
            if index in seen:continue
            members=bundle(index)
            seen.update(members)
            leader=members[0]
            if not set(members).issubset(desired):
                for i in members:
                    if i in desired:conflicts[i]=leader
                continue
            pixels=[_scope(edits[i],width,height) for i in members]
            touches=[]
            for (a,b,c,d),active in pixels:
                prior=occupied[b:d,a:c][active]
                other=prior[(prior!=0)&(prior!=leader+1)]
                if other.size:touches.append(int(other[0])-1)
            if touches:
                for i in members:conflicts[i]=touches[0]
                continue
            if commit:
                for (a,b,c,d),active in pixels:
                    occupied[b:d,a:c][active]=leader+1
                accepted.update(members)
    return accepted, conflicts


def connected_review_indices(edits,start,width,height):
    """Find the actual pixel-overlap component of an explicitly selected box."""
    eligible={i for i,e in enumerate(edits) if not any(e.get(k) for k in ('focus_review','no_paste','whole_area'))}
    if start not in eligible:return []
    masks={i:_scope(edits[i],width,height) for i in eligible}
    def shares(i,j):
        (l,t,r,b),m=masks[i]
        (x,y,u,v),n=masks[j]
        a,c,d,f=max(l,x),max(t,y),min(r,u),min(b,v)
        return a<d and c<f and bool(np.any(m[c-t:f-t,a-l:d-l]&n[c-y:f-y,a-x:d-x]))
    found={start}
    stack=[start]
    while stack:
        i=stack.pop()
        more=[j for j in eligible-found if shares(i,j)]
        stack.extend(more)
        found.update(more)
    return sorted(found)


def automatic_review_order(edits, regions, pending):
    scores={region['id']:region.get('score') for region in regions}
    def priority(i):
        edit=edits[i]
        score=scores.get(edit['id'])
        score=score if isinstance(score,(float,int)) and math.isfinite(score) else 0
        # Existing choices come first. When nothing is checked yet, prioritize
        # explicitly drawn/revised regions, dialogue, then stronger detections.
        return (not edit.get('approved'),edit.get('origin') not in {'manual','koharu_edited'},
                edit.get('label')=='sfx',-score,i)
    return sorted((i for i,e in enumerate(edits) if e['id'] not in pending and not e.get('focus_review') and not e.get('no_paste')),key=priority)


def shared_bubble_outline(members, regions):
    """Exactly the same verified outline, not just similar-looking bounding boxes."""
    if len(members)<2:
        return None
    lookup={r['id']:r for r in regions}
    mask=None
    for edit in members:
        region=lookup.get(edit['id'],{})
        contour=region.get('export_outline')
        if (region.get('export_kind')!='koharu_bubble' or not is_polygon(contour)
                or (mask is not None and contour!=mask)):
            return None
        mask=contour
        if not all(scope_contains(mask,edit[k]) for k in ('clear','donor')):
            return None
    return mask


def with_bubble_scopes(edits, regions):
    """UI conflict/preview geometry for groups that cover a whole known bubble."""
    tokens={}
    for i,e in enumerate(edits):
        if token:=e.get('whole_area'):tokens.setdefault(token,[]).append(i)
    if not tokens:return edits
    active=list(edits)
    for indices in tokens.values():
        if not all(edits[i].get('whole_area_scope')=='bubble_outline' for i in indices):
            continue
        contour=shared_bubble_outline([edits[i] for i in indices],regions)
        if contour:
            for i in indices:active[i]=dict(edits[i],clear=contour,donor=contour)
    return active


def proposed_review_group(edits,start,width,height,regions):
    """Give the exact same bubble precedence over unrelated overlapping boxes."""
    current=edits[start]
    if any(current.get(k) for k in ('focus_review','no_paste','whole_area')):
        return []
    groups=[]
    for i,other in enumerate(edits):
        if i==start or any(other.get(k) for k in ('focus_review','no_paste','whole_area')):
            continue
        if shared_bubble_outline([current,other],regions):
            groups.append(i)
    if groups:return sorted([start,*groups])
    # After prior grouping the caller passes effective scopes, but members of
    # another approved group are excluded from this new proposal.
    return connected_review_indices(edits,start,width,height)
