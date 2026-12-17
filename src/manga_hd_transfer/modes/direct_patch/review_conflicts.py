"""Inspect independent review bundles on one immutable page, without publishing.

A successful per-region gate does not prove two independently edited regions
are composable. Reject incompatible raster writes or potential provider edits
into another region's write authority. No last-writer-wins behavior.
"""
from __future__ import annotations
from dataclasses import dataclass
from itertools import combinations
import numpy as np

@dataclass(frozen=True)
class ReviewRegion:
    region_id: str
    bbox: tuple[int,int,int,int]
    current: np.ndarray
    review: np.ndarray
    masks: dict[str,np.ndarray]


def inspect_page_reviews(page: np.ndarray, regions: list[ReviewRegion]) -> dict:
    if page.ndim!=3 or page.shape[2]!=3 or page.dtype!=np.uint8:
        raise ValueError('page must be BGR uint8')
    ids=set();H,W=page.shape[:2]
    for r in regions:
        if not r.region_id or r.region_id in ids:raise ValueError('duplicate/empty region ID')
        ids.add(r.region_id)
        if len(r.bbox)!=4 or any(type(v) is not int for v in r.bbox):raise ValueError('integer bbox required')
        x,y,X,Y=r.bbox
        if not (0<=x<X<=W and 0<=y<Y<=H):raise ValueError('bbox outside page')
        current=page[y:Y,x:X]
        if r.current.shape!=current.shape or r.review.shape!=current.shape or r.current.dtype!=np.uint8 or r.review.dtype!=np.uint8:
            raise ValueError('review size/type differs from page crop')
        if not np.array_equal(current,r.current):raise ValueError('stale or differently aligned page base')
        for k in ('write','lock','clear','editable'):
            m=r.masks[k]
            if m.dtype!=np.bool_ or m.shape!=current.shape[:2]:raise ValueError('invalid region mask')
        w,l,c,e=(r.masks[k] for k in ('write','lock','clear','editable'))
        if np.any((l|c)&~w) or np.any(e!=(c&~l)) or np.any(r.review[~w]!=current[~w]):
            raise ValueError('invalid write authority')
    overlaps=[];conflicts=[]
    for a,b in combinations(regions,2):
        x,y,X,Y=max(a.bbox[0],b.bbox[0]),max(a.bbox[1],b.bbox[1]),min(a.bbox[2],b.bbox[2]),min(a.bbox[3],b.bbox[3])
        if x>=X or y>=Y:continue
        i=np.s_[y-a.bbox[1]:Y-a.bbox[1],x-a.bbox[0]:X-a.bbox[0]];j=np.s_[y-b.bbox[1]:Y-b.bbox[1],x-b.bbox[0]:X-b.bbox[0]]
        aw,bw=a.masks['write'][i],b.masks['write'][j];overlap=aw&bw
        if not overlap.any():continue
        different=overlap&np.any(a.review[i]!=b.review[j],axis=2)
        ae,be=a.masks['editable'][i],b.masks['editable'][j]
        cross_edit=(ae&bw)|(be&aw)
        cross_lock=(ae&b.masks['lock'][j])|(be&a.masks['lock'][i])
        row={'regions':[a.region_id,b.region_id],'overlap_pixels':int(overlap.sum()),'different_pixels':int(different.sum()),'cross_provider_write_pixels':int(cross_edit.sum()),'cross_provider_lock_pixels':int(cross_lock.sum())}
        overlaps.append(row)
        if different.any() or cross_edit.any():conflicts.append(row)
    return {'status':'conflict_review_required' if conflicts else 'no_detected_overlap_conflict','regions':len(regions),'overlaps':overlaps,'conflicts':conflicts,'publication_authorized':False}
