"""Local paired glyph completion, preserving the untouched master background."""
import cv2
import numpy as np

def _box(row,H=None):
    x,y,X,Y=map(float,row.box)
    if H is None:return x,y,X,Y
    p=cv2.perspectiveTransform(np.float32([[[x,y],[X,y],[X,Y],[x,Y]]]),H)[0]
    return (*p.min(0),*p.max(0))

def _foreground_candidate(s,t,H,aligned,target,rendered,valid):
    """Actual Koharu foreground, not detector boxes; compare surrounding artwork."""
    sm=getattr(s,'mask',None);tm=getattr(t,'mask',None)
    if sm is None or tm is None or tm.shape!=target.shape[:2]:return None
    h,w=target.shape[:2]
    sm=cv2.warpPerspective((sm>0).astype(np.uint8),H,(w,h),flags=cv2.INTER_NEAREST)
    tm=(tm>0).astype(np.uint8)
    if not sm.any() or not tm.any():return None
    points=cv2.findNonZero(sm|tm);x,y,W,Hh=cv2.boundingRect(points)
    if min(W,Hh)<10 or W*Hh>.045*h*w:return None
    x0,y0=max(0,x-12),max(0,y-12);x1,y1=min(w,x+W+12),min(h,y+Hh+12);sl=np.s_[y0:y1,x0:x1]
    if not np.all(valid[sl]):return None
    S,T,F=aligned[sl],target[sl],rendered[sl]
    sg=cv2.cvtColor(S,cv2.COLOR_BGR2GRAY).astype(np.int16);tg=cv2.cvtColor(T,cv2.COLOR_BGR2GRAY).astype(np.int16)
    if max(np.percentile(cv2.cvtColor(S,cv2.COLOR_BGR2HSV)[...,1],95),np.percentile(cv2.cvtColor(T,cv2.COLOR_BGR2HSV)[...,1],95))>25:return None
    # The low-res scan must agree with the master around each actual glyph.
    # Extend complete connected glyph strokes, not broad background regions.
    def complete(seed,gray):
        n,labels,stats,_=cv2.connectedComponentsWithStats((gray<125).astype(np.uint8),8)
        out=seed.copy()
        for i in range(1,n):
            a=int(stats[i,cv2.CC_STAT_AREA]);comp=labels==i
            if a<2 or a>seed.size*.15:continue
            if np.count_nonzero(comp&(seed>0))/a>=.20:
                out[comp]=1
        return out
    a=complete(sm[sl],sg);b=complete(tm[sl],tg)
    support=cv2.dilate(a|b,np.ones((9,9),np.uint8))>0
    ring=(cv2.dilate(support.astype(np.uint8),np.ones((9,9),np.uint8))>0)&~support
    delta=np.abs(sg-tg)
    if not np.any(ring) or np.mean(support)>.75 or np.mean(support)<.08:return None
    if delta[ring].mean()>17 or np.mean(delta[ring]>60)>.085 or delta[~support].mean()>13 or np.mean(delta[~support]>60)>.065:return None
    # Text difference must dominate, and the region must still be untouched.
    if delta[support].mean()<42 or np.mean((sg<130)&(tg>185)&support)<.025 or np.mean((tg<130)&(sg>185)&support)<.025:return None
    changed=np.max(np.abs(F.astype(np.int16)-T.astype(np.int16)),axis=2)
    if np.mean(changed[support]>25)>.025:return None
    # No visible boundary jumps: only actual changed pixels inside the
    # foreground support. Low-delta boundary pixels remain TARGET.
    write=support&(delta>7)&(changed<=7)
    if not np.any(write):return None
    return sl,S,write,{'bbox':[x0,y0,x1,y1],'background':'paired_artwork_foreground','pixels':int(write.sum()),'ring_error':float(delta[ring].mean())}

def recover_missed_glyphs(source,target,rendered,registration,source_evidence,target_evidence):
    out=rendered.copy();h,w=target.shape[:2];mask=np.zeros((h,w),np.uint8)
    diag={'policy':'paired_local_glyph_only_v1','applied':0,'regions':[],'pixels':0}
    if not source_evidence or not target_evidence or not source_evidence.available or not target_evidence.available or registration.confidence<.84 or registration.reprojection_error>1.5:return out,mask,diag
    H=np.asarray(registration.matrix,np.float64)
    if H.shape==(2,3):H=np.vstack([H,[0,0,1]])
    if H.shape!=(3,3) or not np.isfinite(H).all() or abs(np.linalg.det(H))<1e-12:return out,mask,diag
    aligned=cv2.warpPerspective(source,H,(w,h),flags=cv2.INTER_LINEAR,borderValue=(255,)*3)
    valid=cv2.warpPerspective(np.full(source.shape[:2],255,np.uint8),H,(w,h),flags=cv2.INTER_NEAREST)
    src=[(r,_box(r,H)) for r in source_evidence.by_label('text') if r.confidence>=.45]
    dst=[(r,_box(r)) for r in target_evidence.by_label('text') if r.confidence>=.35]
    pairs=[]
    for t,(a,b,A,B) in dst:
        ta=(A-a)*(B-b)
        if ta<=0:continue
        for s,(x,y,X,Y) in src:
            sa=(X-x)*(Y-y)
            if sa<=0:continue
            ov=max(0,min(A,X)-max(a,x))*max(0,min(B,Y)-max(b,y))/min(sa,ta);ratio=sa/ta
            if ov>=.80 and .55<=ratio<=1.8:pairs.append((float(ov*min(ratio,1/ratio)),s,t,(x,y,X,Y),(a,b,A,B)))
    used_s=set();used_t=set()
    for score,s,t,(x,y,X,Y),(a,b,A,B) in sorted(pairs,key=lambda p:p[0],reverse=True):
        if id(s) in used_s or id(t) in used_t:continue
        used_s.add(id(s));used_t.add(id(t))
        x0=max(0,int(np.floor(min(a,x)))-3);y0=max(0,int(np.floor(min(b,y)))-3);x1=min(w,int(np.ceil(max(A,X)))+3);y1=min(h,int(np.ceil(max(B,Y)))+3)
        if min(x1-x0,y1-y0)<15 or (x1-x0)*(y1-y0)>.045*h*w or y0<.025*h or y1>.96*h:continue
        sl=np.s_[y0:y1,x0:x1]
        if not np.all(valid[sl]) or np.any(mask[sl]):continue
        S=aligned[sl];T=target[sl];F=rendered[sl]
        changed=np.max(np.abs(F.astype(np.int16)-T.astype(np.int16)),axis=2)
        if np.mean(changed>25)>.025:continue
        if max(np.percentile(cv2.cvtColor(S,cv2.COLOR_BGR2HSV)[...,1],95),np.percentile(cv2.cvtColor(T,cv2.COLOR_BGR2HSV)[...,1],95))>25:continue
        sg=cv2.cvtColor(S,cv2.COLOR_BGR2GRAY).astype(np.int16);tg=cv2.cvtColor(T,cv2.COLOR_BGR2GRAY).astype(np.int16);delta=np.abs(sg-tg)
        ring=np.ones(sg.shape,bool);ring[5:-5,5:-5]=False
        # If a real detector mask extends beyond its raw box, prefer the
        # actual paired foreground proof rather than truncating its strokes.
        target_fg=getattr(t,'mask',None)
        if target_fg is not None and target_fg.shape==target.shape[:2]:
            outside=int(np.count_nonzero(target_fg))-int(np.count_nonzero(target_fg[sl]))
            if outside>max(15,.015*np.count_nonzero(target_fg)):
                foreground=_foreground_candidate(s,t,H,aligned,target,rendered,valid)
                if foreground is not None:
                    fs,fp,fw,fd=foreground
                    if not np.any(mask[fs][fw]):
                        out[fs][fw]=fp[fw];mask[fs][fw]=255
                        fd.update(pair_score=score,source_id=(s.meta or {}).get('item_index'),target_id=(t.meta or {}).get('item_index'))
                        diag['regions'].append(fd);diag['applied']+=1
                    continue
        if np.mean((sg>=225)&(tg>=225))>=.34 and delta[ring].mean()<=17 and (delta[ring]>60).mean()<=.085:
            src_core=sg<185;dst_core=tg<185;support=cv2.dilate((src_core|dst_core).astype(np.uint8),np.ones((3,3),np.uint8))>0
            write=support & ((sg<230)|(tg<230)) & (delta>7);kind='light_paper'
        else:
            # Independently admit an actual foreground-only candidate on
            # aligned line art; do not require flat white paper.
            foreground=_foreground_candidate(s,t,H,aligned,target,rendered,valid)
            if foreground is not None:
                fs,fp,fw,fd=foreground
                if not np.any(mask[fs][fw]):
                    out[fs][fw]=fp[fw];mask[fs][fw]=255
                    fd.update(pair_score=score,source_id=(s.meta or {}).get('item_index'),target_id=(t.meta or {}).get('item_index'))
                    diag['regions'].append(fd);diag['applied']+=1
                continue
            # Fill glyph cavities via the external black-label contour, not
            # morphology alone (large white glyphs otherwise remain holes).
            def label_field(g):
                # A black title strip has continuous dark side rails even
                # where a large white glyph splits the dark components.
                dark=g<60
                cols=np.flatnonzero(dark.mean(axis=0)>=.18)
                if len(cols)<12 or np.any(np.diff(cols)>1):return None
                x0,x1=int(cols[0]),int(cols[-1])+1
                if min(dark[:,x0:min(x0+2,x1)].mean(),dark[:,max(x0,x1-2):x1].mean())<.78:return None
                rows=np.flatnonzero(dark[:,x0:x1].mean(axis=1)>=.06)
                if len(rows)<20 or np.any(np.diff(rows)>1):return None
                y0,y1=int(rows[0]),int(rows[-1])+1
                if (x1-x0)*(y1-y0)<.65*g.size:return None
                field=np.zeros(g.shape,bool);field[y0:y1,x0+1:x1-1]=True
                return field
            sd=label_field(sg);td=label_field(tg)
            if sd is None or td is None or np.mean((sg<35)&(tg<35))<.30:continue
            if np.count_nonzero(sd&td)/max(1,np.count_nonzero(sd|td))<.75:continue
            src_core=(sg>110)&sd;dst_core=(tg>110)&td
            if np.count_nonzero(src_core&~td)>max(2,.005*src_core.sum()):continue
            # Existing TARGET black field is authoritative. Erase the old
            # white strokes even where the SOURCE label has a different end.
            src_aa=(sg>35)&sd;dst_aa=(tg>35)&td
            write=(src_aa|dst_aa)&td
            background=np.median(T[(tg<25)&td],axis=0).astype(np.uint8)
            candidate=np.broadcast_to(background,T.shape).copy()
            candidate[src_aa]=S[src_aa]
            S=candidate;kind='dark_label'
        us=src_core&~dst_core;ut=dst_core&~src_core
        if min(us.sum(),ut.sum())<max(40,int(sg.size*.025)) or not .035<=write.mean()<=.70:continue
        if np.mean(write[us])<.85 or np.mean(write[ut])<.85:continue
        write &= (changed<=7)
        if not np.any(write):continue
        out[sl][write]=S[write];mask[sl][write]=255
        diag['regions'].append({'bbox':[x0,y0,x1,y1],'pair_score':score,'background':kind,'pixels':int(write.sum()),'ring_error':float(delta[ring].mean()),'source_id':(s.meta or {}).get('item_index'),'target_id':(t.meta or {}).get('item_index')});diag['applied']+=1
    diag['pixels']=int(np.count_nonzero(mask));return out,mask,diag
