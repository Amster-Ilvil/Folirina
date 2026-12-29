"""Recover clipped, already-transferred vertical glyph columns on proven flat paper.

Preserves pixels outside the independently supported column stencil; never used
for unrendered text or for colored, textured or low-confidence page geometry.
"""
import cv2
import numpy as np
from dataclasses import asdict, is_dataclass

def runs(flags):
 a=np.r_[False,flags,False].astype(np.int8); return list(zip(np.flatnonzero(np.diff(a)==1),np.flatnonzero(np.diff(a)==-1)))

def recover_partial_columns(source,target,rendered,reg,se,te,records):
 h,w=target.shape[:2];out=rendered.copy();mask=np.zeros((h,w),np.uint8);report=[]
 if (reg.confidence<.84 or reg.reprojection_error>1.5 or not se or not te
     or not se.available or not te.available):return out,mask,report
 H=np.asarray(reg.matrix,np.float64)
 if H.shape==(2,3):H=np.vstack([H,[0,0,1]])
 if H.shape!=(3,3) or not np.isfinite(H).all() or abs(np.linalg.det(H))<1e-12:return out,mask,report
 A=cv2.warpPerspective(source,H,(w,h));valid=cv2.warpPerspective(np.ones(source.shape[:2],np.uint8),H,(w,h),flags=cv2.INTER_NEAREST);sg,tg,fg=[cv2.cvtColor(x,cv2.COLOR_BGR2GRAY) for x in (A,target,rendered)]
 for raw in records:
  rec=asdict(raw) if is_dataclass(raw) else raw
  if not isinstance(rec,dict):continue
  if not rec.get('applied') or not rec.get('meta',{}).get('standalone'):continue
  proof=rec['meta'].get('paired_source_text_proof',{});i=proof.get('source_item_index');
  if not isinstance(i,int) or i<0:continue
  sr=next((row for j,row in enumerate(se.items) if (row.meta or {}).get('item_index',j)==i),None)
  if sr is None or not isinstance(sr.mask,np.ndarray) or sr.mask.shape!=source.shape[:2]:continue
  if sr.label!='text' or sr.confidence<.85 or rec.get('confidence',0)<.85:continue
  x,y,X,Y=map(int,rec['target_bbox'])
  # Require an independently detected target text group at the accepted location.
  if not any(row.confidence>=.85 and row.mask.shape==(h,w) and max(0,min(X,row.box[2])-max(x,row.box[0]))*max(0,min(Y,row.box[3])-max(y,row.box[1]))>=.80*max(1,(X-x)*(Y-y)) for row in te.by_label('text')):continue
  sm=cv2.warpPerspective((sr.mask>0).astype('uint8'),H,(w,h),flags=cv2.INTER_NEAREST);xx,yy,ww,hh=cv2.boundingRect(sm)
  if min(ww,hh)<25 or hh<1.2*ww or ww*hh>.045*h*w or xx<5 or yy<5 or xx+ww>w-5 or yy+hh>h-5:continue
  if xx>=x-6 and xx+ww<=X+6:continue
  # Column segmentation from actual source glyph darkness, not the raw box.
  yy0=max(0,yy-3);yy1=min(h,yy+hh+3);xx0=max(0,xx-3);xx1=min(w,xx+ww+3)
  loc=np.s_[yy0:yy1,xx0:xx1];s=sg[loc];st=sm[loc];cols=np.sum((s<210)&(st>0),axis=0)>2
  cols=cv2.morphologyEx(cols.astype('uint8')[None,:],cv2.MORPH_CLOSE,np.ones((1,3),np.uint8))[0]>0
  for u,v in runs(cols):
   l=xx0+u;r=xx0+v;wid=r-l
   if not 14<=wid<=60 or (max(0,min(r,x)-l)+max(0,r-max(l,X)))/wid<.40:continue
   # Require a true column with an isolated inter-column gap.
   if u<2 or v+2>len(cols) or cols[u-2:u].any() or cols[v:v+2].any():continue
   l-=1;r+=1;roi=np.s_[yy0:yy1,l:r];S=sg[roi];T=tg[roi];F=fg[roi];core=S<175;sup=S<238;existing=F<175
   if not np.all(valid[roi]) or np.any(mask[roi]):continue
   if max(np.percentile(cv2.cvtColor(A[roi],cv2.COLOR_BGR2HSV)[...,1],95),np.percentile(cv2.cvtColor(target[roi],cv2.COLOR_BGR2HSV)[...,1],95))>18:continue
   if core.sum()<100 or (T>=225).mean()<.92 or (S>=225).mean()<.35:continue
   if min((S[:2]>=225).mean(),(S[-2:]>=225).mean())<.85:continue
   # This must already be partially rendered, with genuinely missing ink.
   cov=(existing&core).sum()/core.sum();near=cv2.dilate(core.astype('uint8'),np.ones((5,5),np.uint8))>0
   if not .15<=cov<=.82 or existing.sum()<30 or (existing&near).sum()/existing.sum()<.85:continue
   if (T[core]>=225).mean()<.90:continue
   # Existing foreign dark strokes not associated with source ink prevent a write.
   if np.any((F<125)&~near):continue
   # Rebuild the entire column: erase clipped antialias then paste intact source ink.
   old=rendered[roi];res=old.copy();write=(sup|(F<242));res[write]=A[roi][write]
   changed=np.any(res!=old,axis=2)
   if changed.sum()<50 or changed.sum()>0.6*S.size:continue
   out[roi][changed]=res[changed];mask[roi][changed]=255;report.append({'bbox':list(map(int,[l,yy0,r,yy1])),'pixels':int(changed.sum()),'prior_core_coverage':float(cov),'white_target':float((T>=225).mean()),'source_text_index':i})
 return out,mask,report

