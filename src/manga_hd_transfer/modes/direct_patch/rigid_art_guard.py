"""Veto a rigid proposal that erases a long dark stroke present in both editions.

This is a conservative review trigger, not OCR or an art/text classifier. The
threshold is for near-black to near-white transitions; antialiasing and small
registration errors alone do not warrant a veto.
"""
from __future__ import annotations
import cv2
import numpy as np

REASON = "rigid_shared_art_stroke_loss"

def _box(value):
    if not isinstance(value, (list, tuple, np.ndarray)):
        return None
    try:
        if len(value) != 4 or not np.isfinite(np.asarray(value, dtype=np.float64)).all():
            return None
        x, y, u, v = map(int, value)
    except (TypeError, ValueError, OverflowError):
        return None
    return (x, y, u, v) if u > x and v > y else None


def erased_shared_stroke(source_gray, target_gray, previous, proposed, geometry, box, protected=None):
    box = _box(box)
    if geometry is None or box is None:
        return None
    x,y,u,v=map(int,box); H=np.asarray(geometry,dtype=np.float64)
    if H.shape==(2,3): H=np.vstack((H,[0,0,1]))
    if H.shape!=(3,3) or not np.isfinite(H).all():return None
    h,w=target_gray.shape
    x,y,u,v=max(0,x-3),max(0,y-3),min(w,u+3),min(h,v+3)
    if u<=x or v<=y:return None
    tg=target_gray[y:v,x:u];old=cv2.cvtColor(previous[y:v,x:u],cv2.COLOR_BGR2GRAY)
    new=cv2.cvtColor(proposed[y:v,x:u],cv2.COLOR_BGR2GRAY)
    scale=min(w,h)/1125.;radius=max(1,min(4,int(round(2*scale))))
    ko=np.ones((2*radius+1,)*2,np.uint8)
    # Attribution is to THIS transaction: already missing strokes can't veto
    # an unrelated proposal. Keep native lines that remain close in output.
    lost=(tg<120)&(old<145)&(cv2.erode(new,ko)>160)
    span_limit=max(28,int(round(34*scale)))
    if np.count_nonzero(lost)<span_limit:return None
    n,labels,stats,_=cv2.connectedComponentsWithStats(lost.astype(np.uint8),connectivity=8)
    candidates=[(i,*map(int,s)) for i,s in enumerate(stats[1:],1)
                if max(s[2],s[3])>=span_limit and s[4]>=max(45,1.25*max(s[2],s[3]))]
    if not candidates:return None
    # Use the saved full-page alignment, not the local container raster fit
    # that could itself have shifted or clipped the proposed edit.
    crop_h=np.array([[1.,0,-x],[0,1.,-y],[0,0,1.]])@H
    src=cv2.warpPerspective(source_gray,crop_h,(u-x,v-y),borderValue=255)
    src_ink=cv2.erode(src,ko)<120
    count=0; worst=None
    for i,left,top,ww,hh,area in candidates:
        patch=labels[top:top+hh,left:left+ww]==i
        agreement=float(src_ink[top:top+hh,left:left+ww][patch].mean())
        if agreement<.85:continue
        if protected is not None:
            # All confirmed long components, not just the worst bounding box.
            protected[y+top:y+top+hh,x+left:x+left+ww] |= patch
        count+=1
        if worst is None or max(ww,hh)>worst['span_px']:
            worst={'bbox':[x+left,y+top,x+left+ww,y+top+hh],'span_px':max(ww,hh),
                   'lost_pixels':area,'source_support_fraction':round(agreement,4)}
    return {'reason':REASON,'candidate_reverted':True,'component_count':count,'worst':worst} if worst else None

def guard_final_rigid_pixels(source,target,rendered,registration,transfer,*,clean,clear,layout_clear,rgba,project,audit,white_supports=None):
    """Revert mixed art/text rectangles only after the last compositing pass.

    Keep the flagged work in the manual queue. Use byte-identical TARGET for it
    instead of claiming to have automatically isolated the enclosed dialogue.
    Unrelated rectangles are left alone. Overlapping records, if any, must
    also be reviewed, not reported as publication-ready.
    """
    from ...models import QAItem
    from ...qa import qa_summary
    from ...mask_transfer_audit import transfer_records_to_dict, summarize_transfer_records
    records=transfer.records
    active=[r for r in records if r.applied and r.reason=="applied_rigid_container_raster"]
    if not active:return
    sg=cv2.cvtColor(source,cv2.COLOR_BGR2GRAY);tg=cv2.cvtColor(target,cv2.COLOR_BGR2GRAY)
    flags=[]; protected=np.zeros(tg.shape,bool); white_supports=white_supports or {}
    for r in active:
        diag=erased_shared_stroke(sg,tg,target,rendered,registration.matrix,r.target_bbox,protected)
        if diag:flags.append((r,diag))
    if not flags:return
    h,w=tg.shape;guard=np.zeros((h,w),bool);affected=[]
    order={id(rr):i for i,rr in enumerate(records)}
    latest=np.full((h,w),-1,np.int32)
    receipts=getattr(transfer,'rollback_receipts',{})
    for r,diag in flags:
        x,y,u,v=map(int,r.target_bbox);x=max(x-3,0);y=max(y-3,0);u=min(w,u+3);v=min(h,v+3)
        receipt=receipts.get(id(r))
        late=white_supports.get(r.target_bubble_id)
        if receipt is None:
            guard[y:v,x:u]=True;latest[y:v,x:u]=order[id(r)]  # Legacy/unproven: never relax the rectangle.
        else:
            for footprint in (receipt,late):
                if footprint is None:continue
                ax,ay,au,av,support=footprint[:5]
                guard[ay:av,ax:au] |= support
                latest[ay:av,ax:au][support]=order[id(r)]
        affected.append({'target_bubble_id':r.target_bubble_id,'roi':[x,y,u,v],
                         'rollback_authority':'write_receipt' if receipt is not None else 'legacy_rectangle',**diag})
        r.applied=False;r.candidate=True;r.content_complete=False;r.review_required=True;r.editable=True;r.triage_state='REJECT'
        r.review_reason=REASON;r.reason=REASON;r.content_check='reverted_final_shared_stroke_loss'
        r.meta['shared_art_guard']=diag
    # Restoring TARGET wins on every threatened shared stroke. Dilate the exact
    # evidence to protect antialiasing, not an entire unrelated speech balloon.
    margin=max(1,min(4,int(round(2*min(w,h)/1125.))))
    art=cv2.dilate(protected.astype(np.uint8),np.ones((2*margin+1,2*margin+1),np.uint8))>0
    guard |= art
    # Reconstruct earlier accepted, independently owned writes if a later veto
    # actually overlapped them. Never keep the untrusted later result here.
    safe=~art
    # Unknown ownership retains the fail-closed legacy behavior.
    for rr,di in flags:
        if receipts.get(id(rr)) is None:
            x,y,u,v=map(int,rr.target_bbox);safe[max(0,y-3):min(h,v+3),max(0,x-3):min(w,u+3)]=False
    replay=[]; owned_counts={}
    for i,rr in enumerate(records):
        if not rr.applied or not rr.content_complete or rr.review_required:continue
        rec=receipts.get(id(rr))
        if rec is None:continue
        x,y,u,v,mask,pixels=rec
        # Only an actual, later veto is eligible. Do not rely on record names.
        keep=mask & (latest[y:v,x:u] > i) & safe[y:v,x:u]
        if keep.any():
            replay.append((x,y,u,v,keep,pixels))
            owned_counts[id(rr)]=keep
    for r in records:
        if not r.applied:continue
        box = _box(getattr(r, 'target_bbox', None))
        if box is None:continue
        x,y,u,v=box
        if x>=w or y>=h or u<=0 or v<=0:continue
        m=guard[max(0,y):min(v,h),max(0,x):min(u,w)]
        rec=receipts.get(id(r))
        if rec is not None:
            ax,ay,au,av,support,_=rec
            m=guard[ay:av,ax:au] & support
            if id(r) in owned_counts:m &= ~owned_counts[id(r)]
        if not m.any():continue
        r.review_required=True;r.content_complete=False;r.review_reason='overlap_with_reverted_art_roi'
        r.triage_state='REVIEW';r.content_check='unverified_overlap';r.editable=True
        if (bool(np.all(m[support])) if rec is not None else bool(m.all())):r.applied=False;r.triage_state='REJECT'
    rendered[guard]=target[guard];clean[guard]=target[guard];transfer.image=rendered
    for layer in [clear,layout_clear,rgba,transfer.composite_mask,transfer.clear_mask,transfer.layer_rgba,getattr(transfer,'authority_allow_mask',None)]:
        if layer is not None:layer[guard]=0
    # Clear immutable TARGET under the restored write. An opaque source-owned
    # patch stores its captured RGB exactly; a later discarded layer cannot bleed.
    for x,y,u,v,keep,pixels in replay:
        rendered[y:v,x:u][keep]=pixels[keep]
        for layer in (rgba,transfer.layer_rgba):
            if layer is not None:
                loc=layer[y:v,x:u];loc[keep,:3]=pixels[keep,::-1];loc[keep,3]=255
        transfer.composite_mask[y:v,x:u][keep]=255
    info={'independent_prior_pixels_replayed':sum(int(row[4].sum()) for row in replay),
          'shared_art_pixels_protected':int(art.sum()),'rollback_scope_pixels':int(guard.sum()),'reverted':affected,'instruction':'Review rejected lettering; threatened shared art is original TARGET and verified earlier writes retain their original pixels.'}
    project.qa.append(QAItem(code=REASON,severity='error',message='Rigid edit erased artwork common to both editions. Restored TARGET in the suspect region; manual review required.',meta=info))
    dp=project.meta['direct_patch'];dp.update(applied_count=transfer.applied_count,records=transfer_records_to_dict(records))
    dp.setdefault('diagnostics',{})['final_art_guard']=info;project.meta['direct_final_art_guard']=info
    # The project/transfer audit was assembled before late raster recovery.
    # Synchronize serialized status and counts with the actual final layers.
    project.meta['auto_applied_count']=len(project.meta.get('auto_applied_match_ids',[]))+transfer.applied_count
    pending=dp.setdefault('review_regions',[]);idx={row.get('target_bubble_id'):i for i,row in enumerate(pending)}
    for r in records:
        if r.review_reason not in {REASON,'overlap_with_reverted_art_roi'}:continue
        entry={'source_bubble_id':r.source_bubble_id,'target_bubble_id':r.target_bubble_id,
               'source_bbox':list(_box(getattr(r,'source_bbox',None)) or ()),'target_bbox':list(r.target_bbox),'reason':r.review_reason,
               'candidate_applied':r.applied,'editable':True,'restorable':False,'review_level':'required'}
        if r.target_bubble_id in idx:pending[idx[r.target_bubble_id]]=entry
        else:pending.append(entry)
    for item in (audit,project.meta.get('transfer_audit')):
        if not item:continue
        fields=item.get('transfer',{})
        fields.update(summarize_transfer_records(records,verification_scope=fields.get('verification_scope','detected_regions_only_no_ocr'),
            clear_pixels=int(np.count_nonzero(clear)),write_pixels=int(np.count_nonzero(transfer.composite_mask))))
        item['qa']={'summary':qa_summary(project.qa),'issue_codes':[q.code for q in project.qa]}
