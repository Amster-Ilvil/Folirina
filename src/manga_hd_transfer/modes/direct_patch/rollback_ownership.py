"""Per-proposal raster provenance for the final shared-art guard (never persisted)."""
import cv2
import numpy as np


def crop_receipt(mask, image, box=None):
    h, w = mask.shape
    if box is None:
        x,y,ww,hh = cv2.boundingRect((mask > 0).astype(np.uint8))
        u,v=x+ww,y+hh
    else:
        x,y,u,v = map(int,box)
        x,y,u,v=max(0,x),max(0,y),min(w,u),min(h,v)
    if x>=u or y>=v:return None
    m=np.asarray(mask[y:v,x:u])>0
    if not m.any():return None
    return (x,y,u,v,m.copy(),image[y:v,x:u].copy())


def note_primary(result, bubbles):
    """Only retain proven, already applied writes inside their actual bubble authority."""
    by_id={b.id:b for b in bubbles}
    for r in result.records:
        if not r.applied or not r.content_complete or r.review_required:continue
        b=by_id.get(r.target_bubble_id)
        bm=getattr(b,'safe_mask',None)
        if not isinstance(bm,np.ndarray) or bm.shape!=result.composite_mask.shape:continue
        saved=crop_receipt(cv2.bitwise_and(result.composite_mask,bm),result.image,r.target_bbox)
        if saved is not None:result.rollback_receipts[id(r)]=saved
