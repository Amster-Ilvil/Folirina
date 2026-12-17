"""Experimental local high-frequency correction; manual review only, never auto-publish.
Inputs are aligned uint8 BGR crops of the same shape and already-authorized
previous candidate/mask. No access to model or pipeline state. No image synthesis
outside the existing authority. A target's hidden background cannot be verified.
"""
import cv2
import numpy as np

def dilate(m,r):
    return cv2.dilate(m.astype(np.uint8),cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(2*r+1,)*2))>0

def local_fit(residual,train,sigma=10,n=2):
    h,w=residual.shape;y,x=np.indices((h,w));fy=np.fft.fftfreq(h);fx=np.fft.fftfreq(w)
    freq=np.hypot(fy[:,None],fx[None,:]);power=np.abs(np.fft.fft2(np.where(train,residual,0)))
    power[(freq<.16)|(freq>.65)|(fy[:,None]<=0)]=0
    den=cv2.GaussianBlur(train.astype(np.float32),(0,0),sigma);val=np.zeros_like(residual);res=residual.copy();peaks=[]
    for _ in range(n):
        iy,ix=np.unravel_index(power.argmax(),power.shape)
        if power[iy,ix]<=0:break
        phase=(2*np.pi*(fy[iy]*y+fx[ix]*x)).astype(np.float32);co=np.cos(phase);si=np.sin(phase)
        a=cv2.GaussianBlur(np.where(train,res*co,0).astype(np.float32),(0,0),sigma)
        b=cv2.GaussianBlur(np.where(train,res*si,0).astype(np.float32),(0,0),sigma)
        add=2*(a*co+b*si)/np.maximum(den,.12);val+=add;res-=add;peaks.append([float(fy[iy]),float(fx[ix])]);power[max(0,iy-4):iy+5,max(0,ix-7):ix+8]=0
    return np.clip(val,-45,45),peaks

def build_halftone_review(source,target,current,previous,source_mask,target_mask,authority,roi):
    """Return candidate, changed mask, receipt. Reject by returning None, None, receipt."""
    def reject(reason,**extra):return None,None,dict(status=reason,publication_authorized=False,**extra)
    ims=[source,target,current,previous];masks=[source_mask,target_mask,authority,roi]
    if any(not isinstance(i,np.ndarray) or i.dtype!=np.uint8 or i.ndim!=3 or i.shape[2]!=3 or i.shape!=source.shape for i in ims) or any(not isinstance(m,np.ndarray) or m.shape!=source.shape[:2] for m in masks):return reject('rejected_shape')
    if min(source.shape[:2])<40:return reject('rejected_small_crop')
    sm,tm,w,roi=[m>0 for m in masks];S,T=[cv2.cvtColor(i,cv2.COLOR_BGR2GRAY).astype(np.float32) for i in [source,target]]
    if not np.array_equal(previous[~w],current[~w]):return reject('rejected_input_authority')
    ps=(S<=110)&(T>=220)&roi;pt=(T<=110)&(S>=220)&roi;strong=ps|pt
    protected=dilate(sm,5)|strong;rim=w&~(cv2.erode(w.astype(np.uint8),np.ones((3,3),np.uint8))>0)
    # Safe training background excludes BOTH original masks, with a guard larger than the high-pass filter support.
    clean=~dilate(sm|tm,6)&(T>35)&(T<220)&(S>35)&(S<220)
    if clean.sum()<1000:return reject('rejected_insufficient_tone')
    SR=S-cv2.GaussianBlur(S,(0,0),1.5);TR=T-cv2.GaussianBlur(T,(0,0),1.5);D=TR-SR;y,x=np.indices(S.shape)
    validations=[]
    # Two fixed spatial partitions. Keep a 5px exclusion gap so training high-pass samples cannot use held-out pixels.
    for off in [0,1]:
        fold=((y+12*off)//32+(x+8*off)//32)%4;rows=[]
        for k in range(4):
            test=clean&(fold==k);train=clean&~dilate(test,5)
            if train.sum()<500 or test.sum()<100:return reject('rejected_insufficient_holdout')
            pred,_=local_fit(D,train);rows.append(dict(baseline_mse=float(np.mean(D[test]**2)),candidate_mse=float(np.mean((D[test]-pred[test])**2)),test_pixels=int(test.sum()),train_pixels=int(train.sum())))
        bm=float(np.mean([r['baseline_mse'] for r in rows]));cm=float(np.mean([r['candidate_mse'] for r in rows]));validations.append(dict(baseline_mse=bm,candidate_mse=cm,relative_improvement=1-cm/max(bm,1e-9),folds=rows))
    if any(v['relative_improvement']<.10 or any(r['candidate_mse']>=r['baseline_mse'] for r in v['folds']) for v in validations):return reject('rejected_holdout',validation=validations)
    pred,peaks=local_fit(D,clean)
    # Only restore original target where both masks are absent, low-frequency backgrounds agree, and current equals target.
    sr,tr=[cv2.GaussianBlur(g,(0,0),2) for g in (S,T)]
    safe=w&~rim&~protected&~dilate(sm|tm,6)&(np.abs(sr-tr)<=22)&(S>35)&(S<220)&(T>35)&(T<220)&np.all(current==target,axis=2)
    def alpha(mask):
        a=np.clip((cv2.distanceTransform(mask.astype(np.uint8),cv2.DIST_L2,5)-1)/2,0,1);return a*a*(3-2*a)
    a=alpha(safe);out=previous.copy();m=a>0;out[m]=np.rint(previous[m]*(1-a[m,None])+target[m]*a[m,None]).astype(np.uint8);visible_changed=int(np.count_nonzero(np.any(out!=previous,axis=2)))
    # Old Japanese glyph may obscure target background. Only add predicted residual to known SOURCE raster; preserve source low frequencies.
    hidden=w&~rim&~protected&dilate(tm,3)&~dilate(sm,6)&(S>45)&(S<205)&np.all(previous==source,axis=2)
    a=alpha(hidden);m=a>0;out[m]=np.clip(np.rint(out[m].astype(np.float32)+(pred*a)[m,None]),0,255).astype(np.uint8)
    g0,g1=[cv2.cvtColor(i,cv2.COLOR_BGR2GRAY) for i in (previous,out)]
    proxies=lambda g:[float(np.mean(g[ps]<=160)) if ps.any() else None,float(np.mean(g[pt]>=190)) if pt.any() else None]
    before,after=proxies(g0),proxies(g1)
    if not np.array_equal(out[protected],previous[protected]) or not np.array_equal(out[~w],current[~w]) or not np.array_equal(out[rim],previous[rim]) or before!=after:return reject('rejected_pixel_contract',validation=validations)
    changed=np.any(out!=previous,axis=2)
    if not changed.any():return reject('rejected_no_change',validation=validations)
    return out,changed.astype(np.uint8)*255,dict(status='experimental_review_candidate',publication_authorized=False,validation=validations,peaks=peaks,protected_pixels=int(protected.sum()),protected_changed=0,outside_changed=0,rim_changed=0,source_proxy=after[0],target_proxy=after[1],visible_changed=visible_changed,hidden_participating=int(m.sum()),changed_pixels=int(changed.sum()))
