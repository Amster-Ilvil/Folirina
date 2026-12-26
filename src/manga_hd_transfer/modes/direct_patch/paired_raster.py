"""Complete matched nonwhite lettering with registered SOURCE pixels.

Independent implementation of region pairing followed by opaque raster placement,
examined in MTU's replace-translation workflow. Uses Koharu geometry, not OCR;
never invokes background inpainting or the transparent-mode renderer.
"""
from __future__ import annotations
import cv2
import numpy as np


def complete_paired_raster(source, target, rendered, registration, source_evidence, target_evidence):
    out = rendered.copy()
    h, w = target.shape[:2]
    mask = np.zeros((h, w), np.uint8)
    diag = {'policy': 'paired_nonwhite_source_raster', 'applied': 0, 'regions': []}
    if (source_evidence is None or target_evidence is None
            or not source_evidence.available or not target_evidence.available
            or registration.confidence < .90 or registration.reprojection_error > 1.5):
        diag['reason'] = 'insufficient_registration_or_layout'
        return out, mask, diag
    H = np.asarray(registration.matrix, np.float64)
    if H.shape == (2, 3): H = np.vstack((H, [0, 0, 1]))
    if H.shape != (3, 3) or not np.all(np.isfinite(H)) or abs(np.linalg.det(H)) < 1e-12:
        diag['reason'] = 'invalid_registration_matrix'
        return out, mask, diag
    aligned = cv2.warpPerspective(source, H, (w, h), flags=cv2.INTER_LINEAR,
                                 borderMode=cv2.BORDER_CONSTANT, borderValue=(255,)*3)
    valid = cv2.warpPerspective(np.full(source.shape[:2], 255, np.uint8), H, (w, h), flags=cv2.INTER_NEAREST)
    projected = []
    for row in source_evidence.by_label('text'):
        if row.confidence < .45: continue
        x,y,X,Y = row.box
        pts = cv2.perspectiveTransform(np.float32([[[x,y],[X,y],[X,Y],[x,Y]]]), H)[0]
        projected.append((row, [float(pts[:,0].min()),float(pts[:,1].min()),float(pts[:,0].max()),float(pts[:,1].max())]))
    for row in target_evidence.by_label('text'):
        if row.confidence < .35: continue
        a,b,A,B = row.box
        if B <= h*.025 or b >= h*.94: continue  # running headers / watermarks
        choices=[]
        for src, (x,y,X,Y) in projected:
            intersection=max(0,min(X,A)-max(x,a))*max(0,min(Y,B)-max(y,b))
            sa=max(1,(X-x)*(Y-y));ta=max(1,(A-a)*(B-b))
            overlap=intersection/min(sa,ta)
            if overlap >= .65 and .30 <= sa/ta <= 3.3:
                choices.append((overlap,src,(x,y,X,Y)))
        if not choices: continue
        _,src,(x,y,X,Y)=max(choices,key=lambda v:v[0])
        x0,y0=max(0,int(min(x,a))-5),max(0,int(min(y,b))-5)
        x1,y1=min(w,int(np.ceil(max(X,A)))+5),min(h,int(np.ceil(max(Y,B)))+5)
        area=(x1-x0)*(y1-y0)
        if area <= 0 or area > h*w*.065 or np.count_nonzero(mask)+area > h*w*.22: continue
        if not np.all(valid[y0:y1,x0:x1]): continue
        roi=target[y0:y1,x0:x1]
        # A monochrome translation must not replace a colour master's artwork.
        if np.percentile(cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)[...,1], 90) > 40:
            continue
        if np.percentile(cv2.cvtColor(aligned[y0:y1,x0:x1], cv2.COLOR_BGR2HSV)[...,1], 90) > 40:
            continue
        # Keep the proven white-container route unchanged. This completion is
        # for dark paper, gradients and artwork behind lettering.
        gray=cv2.cvtColor(roi,cv2.COLOR_BGR2GRAY)
        if np.mean(gray>=240) >= .68 and np.median(gray)>=248: continue
        px,py=max(0,x0-8),max(0,y0-8);pX,pY=min(w,x1+8),min(h,y1+8)
        ring=np.ones((pY-py,pX-px),bool);ring[y0-py:y1-py,x0-px:x1-px]=False
        delta=np.max(np.abs(aligned[py:pY,px:pX].astype(np.int16)-target[py:pY,px:pX].astype(np.int16)),axis=2)
        samples=delta[ring & (valid[py:pY,px:pX]>0)]
        entry={'bbox':[x0,y0,x1,y1], 'source_confidence':float(src.confidence), 'target_confidence':float(row.confidence)}
        if len(samples)<32 or np.mean(samples)>22 or np.mean(samples>60)>.15:
            entry['status']='rejected_background_mismatch';diag['regions'].append(entry);continue
        # An identical SOURCE/TARGET patch needs no rewrite, even if a detector
        # calls unchanged artwork a text block.
        if np.mean(np.abs(aligned[y0:y1,x0:x1].astype(np.float32)-roi)) < 2: continue
        out[y0:y1,x0:x1]=aligned[y0:y1,x0:x1]
        mask[y0:y1,x0:x1]=255
        entry.update(status='applied',background_mean_error=float(np.mean(samples)))
        diag['regions'].append(entry);diag['applied']+=1
    diag['pixels']=int(np.count_nonzero(mask))
    return out,mask,diag


def reconcile_completed_free_text(project, records, aligned, target, rendered, paired_mask, paired_diag):
    """Settle only stale whole-container findings after exact late raster proof.

    No pixel writes, no acceptance of incomplete or unproven containers. A
    single admitted late region must cover the entire free-text record, the
    exact final raster must match SOURCE, and both editions must contain
    distinct ink. The original finding survives in the audit trail.
    """
    from ...models import QAItem
    by_id = {str(r.target_bubble_id): r for r in records or ()}
    regions = paired_diag.get('regions', [])
    settled = []
    for issue in list(project.qa):
        if issue.code != 'target_first_colour_review' or issue.severity != 'error':
            continue
        remaining = []
        for finding in issue.meta.get('deferred', []):
            r = by_id.get(str(finding.get('id')))
            if (finding.get('status') != 'deferred_target_container_unproven' or r is None
                or getattr(r, 'geometry_mode', '') != 'free_text' or not r.applied
                or not r.content_complete or not r.target_bbox or len(r.target_bbox) != 4):
                remaining.append(finding); continue
            x,y,X,Y = map(int,r.target_bbox)
            if not (0 <= x < X <= target.shape[1] and 0 <= y < Y <= target.shape[0]):
                remaining.append(finding); continue
            admitted = next((p for p in regions if p.get('status') == 'applied'
                and p.get('source_confidence',0) >= .80 and p.get('target_confidence',0) >= .80
                and len(p.get('bbox',[])) == 4 and p['bbox'][0] <= x and p['bbox'][1] <= y
                and p['bbox'][2] >= X and p['bbox'][3] >= Y), None)
            sl = np.s_[y:Y,x:X]
            if admitted is None or not np.all(paired_mask[sl] > 0) or not np.array_equal(rendered[sl],aligned[sl]):
                remaining.append(finding); continue
            s=cv2.cvtColor(aligned[sl],cv2.COLOR_BGR2GRAY); t=cv2.cvtColor(target[sl],cv2.COLOR_BGR2GRAY)
            src=int(np.count_nonzero((s<=110)&(t>=220))); dst=int(np.count_nonzero((t<=110)&(s>=220)))
            if min(src,dst)<100:
                remaining.append(finding); continue
            proof={'id':finding['id'],'status':'resolved_exact_late_paired_raster','original_finding':dict(finding),
                   'bbox':[x,y,X,Y],'verified_pixels':(X-x)*(Y-y),'source_distinct_dark_pixels':src,
                   'target_distinct_dark_pixels':dst,'paired_region':dict(admitted)}
            settled.append(proof)
        if len(remaining) == len(issue.meta.get('deferred', [])):
            continue
        issue.meta['deferred']=remaining
        if not remaining and not issue.meta.get('possible_residual'):
            project.qa.remove(issue)
            project.qa.append(QAItem('target_first_colour_resolved_exact_raster','info',
                'Earlier free-text container finding settled by complete, independently admitted final raster evidence.',
                meta={'resolved':[p for p in settled]}))
    return settled


def reconcile_late_rejected_telea(project, records, aligned, target, rendered, paired_mask, paired_diag):
    """An earlier rejected Telea candidate stays rejected; only independent
    late paired raster completion may settle its stale page-level findings."""
    from ...models import QAItem
    resolved=[]
    regions=paired_diag.get('regions',[])
    def proof(box):
        if not box or len(box)!=4:return None
        x,y,X,Y=map(int,box)
        if not (0<=x<X<=target.shape[1] and 0<=y<Y<=target.shape[0]):return None
        reg=next((p for p in regions if p.get('status')=='applied' and p.get('source_confidence',0)>=.8 and p.get('target_confidence',0)>=.8 and len(p.get('bbox',[]))==4 and p['bbox'][0]<=x and p['bbox'][1]<=y and p['bbox'][2]>=X and p['bbox'][3]>=Y),None)
        sl=np.s_[y:Y,x:X]
        if reg is None or not np.all(paired_mask[sl]>0) or not np.array_equal(rendered[sl],aligned[sl]):return None
        s=cv2.cvtColor(aligned[sl],cv2.COLOR_BGR2GRAY);t=cv2.cvtColor(target[sl],cv2.COLOR_BGR2GRAY)
        sn=int(np.count_nonzero((s<=110)&(t>=220)));tn=int(np.count_nonzero((t<=110)&(s>=220)))
        if min(sn,tn)<100:return None
        return {'bbox':[x,y,X,Y],'verified_pixels':(X-x)*(Y-y),'source_distinct_dark_pixels':sn,'target_distinct_dark_pixels':tn,'paired_region':dict(reg)}
    for r in records or ():
        if r.applied or r.reason!='unsafe_semantic_telea_brightening' or r.geometry_mode!='free_text':continue
        evidence=proof(r.target_bbox)
        if evidence is None:continue
        original=[]
        for q in list(project.qa):
            if q.severity!='error':continue
            matching=(q.code in {'direct_patch_rejected','direct_unsafe_semantic_telea_brightening'} and q.meta.get('target')==r.target_bubble_id and q.unit_id==r.source_bubble_id)
            # The uncovered detector issue has its own bbox and must satisfy its
            # own proof, not just overlap with a repaired record.
            if q.code=='koharu_semantic_uncovered_text' and str(r.target_bubble_id).startswith('koharu-semantic-dst-text-'):
                matching=q.unit_id=='koharu-text-'+str(r.target_bubble_id).split('-')[-1] and proof(q.meta.get('bbox')) is not None
            if matching:
                original.append(q.to_dict());project.qa.remove(q)
        if original:
            row={'id':r.target_bubble_id,'status':'resolved_exact_late_raster_after_telea_rejection','proof':evidence,'original_findings':original}
            resolved.append(row)
            project.qa.append(QAItem('direct_telea_rejected_late_raster_completed','info','Unsafe Telea candidate was rejected; independent late paired raster covers the full text region exactly.',meta=row))
    return resolved


def reconcile_uncovered_standalone(project, aligned, target, rendered, paired_mask, paired_diag):
    """Resolve stale semantic coverage only after complete final raster proof.

    No raster edits. Keep the original issue and the independently admitted
    late-region evidence; a low-confidence or partially written region stays open.
    """
    from ...models import QAItem
    resolved=[]
    for q in list(project.qa):
        if q.code!='koharu_semantic_uncovered_text' or q.severity not in ('error','warning'):continue
        box=q.meta.get('bbox',[])
        if len(box)!=4:continue
        x,y,X,Y=map(int,box)
        if not (0<=x<X<=target.shape[1] and 0<=y<Y<=target.shape[0]):continue
        region=next((p for p in paired_diag.get('regions',[]) if p.get('status')=='applied' and p.get('source_confidence',0)>=.80 and p.get('target_confidence',0)>=.75 and p.get('background_mean_error',99)<=8 and len(p.get('bbox',[]))==4 and p['bbox'][0]<=x and p['bbox'][1]<=y and p['bbox'][2]>=X and p['bbox'][3]>=Y),None)
        sl=np.s_[y:Y,x:X]
        if region is None or not np.all(paired_mask[sl]>0) or not np.array_equal(rendered[sl],aligned[sl]):continue
        s=cv2.cvtColor(aligned[sl],cv2.COLOR_BGR2GRAY); t=cv2.cvtColor(target[sl],cv2.COLOR_BGR2GRAY)
        sn=int(np.count_nonzero((s<=110)&(t>=190)));tn=int(np.count_nonzero((t<=110)&(s>=190)))
        if min(sn,tn)<max(100,.01*s.size):continue
        proof={'bbox':list(box),'verified_pixels':int(s.size),'source_distinct_pixels':sn,'target_distinct_pixels':tn,'paired_region':dict(region),'original_finding':q.to_dict()}
        resolved.append(proof);project.qa.remove(q)
        project.qa.append(QAItem('direct_uncovered_standalone_final_raster_verified','info','Earlier semantic coverage warning settled by complete final raster evidence; original finding retained.',meta=proof))
    return resolved
