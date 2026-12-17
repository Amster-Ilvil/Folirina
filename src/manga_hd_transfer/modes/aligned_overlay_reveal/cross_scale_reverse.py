"""Independent Hole admission; never calls the Direct renderer."""
from __future__ import annotations
import numpy as np
from ...models import BubbleInstance
from ..cross_scale_reverse_proof import cross_scale_reverse_regions


def cross_scale_reverse_hole_candidates(se,te,aligned,target,reg,existing,valid,cfg):
    if not cfg.text_corridor_enabled:return []
    h,w=target.shape[:2];out=[];used=0
    for sl,protected,so,to,proof in cross_scale_reverse_regions(se,te,aligned,target,reg,valid):
        area=protected.size
        if area>cfg.max_single_region_area_ratio*h*w or used+area>cfg.max_erase_area_ratio_per_page*h*w:continue
        if any(q.mask is not None and q.mask.shape==(h,w) and np.any(q.mask[sl]) for q in [*existing,*out]):continue
        mask=np.zeros((h,w),np.uint8);mask[sl]=255;safe=np.zeros_like(mask);safe[sl]=protected.astype(np.uint8)*255
        x,y,X,Y=proof['bbox'];out.append(BubbleInstance(id=f'aligned-cross-scale-reverse-{len(out)}',polygon=[(x,y),(X,y),(X,Y),(x,Y)],confidence=min(proof['source_confidence'],proof['target_confidence']),kind='text',mask=mask,safe_mask=safe,meta={'backend':'koharu_layout','aligned_hole_candidate_source':'semantic_reverse_ink','translation_evidence':proof}))
        used+=area
    return out
