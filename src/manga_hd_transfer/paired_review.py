"""Offline, reviewer-only fallback. Produces bounded proposals, never approves pages.
A good alternative mode is used only where the selected ROI actually differs.
When both fail, neutral paper is eligible for a paired glyph-only repair; complex
backgrounds remain manual unless an explicitly prepared candidate is imported.
"""
from __future__ import annotations
import numpy as np
import cv2


def neutral_glyph_proposal(source,target,current,support,valid):
    if not (source.shape==target.shape==current.shape) or target.dtype!=np.uint8 or target.ndim!=3 or target.shape[2]!=3 or any(x.dtype!=np.uint8 for x in (source,current)) or support.shape!=target.shape[:2] or valid.shape!=support.shape:
        raise ValueError('invalid paired review arrays')
    roi=(support>0)&(valid>0)
    if roi.sum()<100:return None,{'status':'insufficient_support'}
    s,t,f=[cv2.cvtColor(x,cv2.COLOR_BGR2GRAY).astype(np.int16) for x in (source,target,current)]
    tc=np.ptp(target,axis=2);sc=np.ptp(source,axis=2)
    # Only truly neutral, bright, independently matched paper. No texture synthesis.
    bg=(s>=225)&(t>=225)&(tc<=12)&(sc<=12)&roi
    if bg.sum()<max(100,.60*roi.sum()) or np.mean(np.abs(s[bg]-t[bg]))>12 or np.mean(tc[roi]>20)>.015:
        return None,{'status':'paper_or_chroma_gate'}
    cn=(s<=110)&(t>=200)&roi; jp=(t<=110)&(s>=200)&roi
    if min(cn.sum(),jp.sum())<20:return None,{'status':'bilateral_ink_gate'}
    core=(cn|jp).astype(np.uint8)
    near=cv2.dilate(core,np.ones((5,5),np.uint8))>0
    write=near&roi&(tc<=12)&(sc<=12)&(np.abs(s-t)>=12)
    # Existing colour, neighboring artwork and untouched pixels are immutable.
    if not np.all(write[cn|jp]):return None,{'status':'protected_ink_conflict'}
    out=current.copy();out[write]=source[write]
    g=cv2.cvtColor(out,cv2.COLOR_BGR2GRAY).astype(np.int16)
    def scores(z):return [float((np.abs(z[m]-s[m])<np.abs(z[m]-t[m])).mean()) for m in (cn,jp)]
    before,after=scores(f),scores(g)
    if min(after)<.95 or min(after)-min(before)<.10 or any(a<b for a,b in zip(after,before)):
        return None,{'status':'no_monotone_improvement','before':before,'after':after}
    return out,{'status':'review_candidate','before':before,'after':after,'changed_pixels':int(np.any(out!=current,axis=2).sum()),'publication_authorized':False}


def alternate_mode_proposal(current,alternate,target,support,valid):
    if not(current.shape==alternate.shape==target.shape) or support.shape!=target.shape[:2] or valid.shape!=support.shape:raise ValueError('invalid alternative shapes')
    change=np.any(current!=alternate,axis=2)&(support>0)&(valid>0)
    # Protect native chroma: alternative must not increase severe color loss.
    tc=np.ptp(target,axis=2);fc=np.ptp(current,axis=2);ac=np.ptp(alternate,axis=2)
    change &= ~((tc>=30)&(ac<fc)&(ac<=10))
    out=current.copy();out[change]=alternate[change]
    return out,{'status':'review_candidate','changed_pixels':int(change.sum()),'publication_authorized':False}


def similar_ink_hint(source,target,*,reverse=False):
    """High structural similarity is a reason to withhold a suggestion, not OCR.

    Blur slightly and search a small translation window to tolerate resampling.
    A missed translation can still be similar; always keep the manual review row.
    """
    if source.shape!=target.shape or source.ndim!=3 or min(source.shape[:2])<10:raise ValueError('invalid ink similarity crop')
    a,b=[cv2.cvtColor(x,cv2.COLOR_BGR2GRAY).astype(np.float32)/255 for x in (source,target)]
    if not reverse:a,b=1-a,1-b
    a=np.maximum(0,(a-.10)/.90);b=np.maximum(0,(b-.10)/.90)
    mass=float(a.sum()/max(float(b.sum()),1e-8));scores=[]
    if min(a.sum(),b.sum())<20 or not .55<=mass<=1.8:return {'withhold':False,'ink_mass_ratio':mass,'scores':[]}
    for sigma in (1.,2.):
        s=cv2.GaussianBlur(a,(0,0),sigma);t=cv2.GaussianBlur(b,(0,0),sigma);pad=8
        z=cv2.matchTemplate(cv2.copyMakeBorder(t,pad,pad,pad,pad,cv2.BORDER_CONSTANT,value=0),s,cv2.TM_CCORR_NORMED)
        scores.append(float(z.max()))
    return {'withhold':scores[0]>=.935 and scores[1]>=.955,'ink_mass_ratio':mass,'scores':scores,'not_ocr':True}


def mixed_outline_preview(source,target,source_support,target_support,valid,*,method='ns',halo=3):
    """Explicit ROI preview for a scan white-plate caption over mixed-colour art.

    Uses actual model support from BOTH sides and preserves all pixels outside
    the two masks. Inpainted pixels are approximations; never auto-publish.
    Caller must select/inspect the ROI. Returns distinct removal and ink masks.
    """
    if source.shape!=target.shape or source.dtype!=np.uint8 or target.dtype!=np.uint8 or source.ndim!=3 or source.shape[2]!=3 or min(source.shape[:2])<32 or any(m.shape!=source.shape[:2] or m.ndim!=2 for m in (source_support,target_support,valid)):
        raise ValueError('matching BGR crops and masks required')
    if method not in ('ns','telea') or not 2<=halo<=4:raise ValueError('unsupported review parameters')
    sm=source_support>0;tm=target_support>0;v=valid>0
    if min(sm.sum(),tm.sum())<40 or np.any((sm|tm)&~v):raise ValueError('missing valid bilateral mask')
    g=cv2.cvtColor(source,cv2.COLOR_BGR2GRAY);chroma=np.ptp(source,axis=2)
    if np.mean(chroma[sm]>20)>.03 or np.mean(g[sm]>=175)<.25:raise ValueError('source plate not proven')
    core=sm&(g<150);n,lab,st,_=cv2.connectedComponentsWithStats(core.astype(np.uint8),8);ink=np.zeros(core.shape,bool)
    for i,(x,y,w,h,area) in enumerate(st[1:],1):
        if 3<=area<2000 and w<65 and h<90:ink|=lab==i
    if ink.sum()<40 or not .015<=ink.sum()/max(1,sm.sum())<=.80:raise ValueError('source glyph support not proven')
    near=cv2.dilate(ink.astype(np.uint8),np.ones((3,3),np.uint8))>0;alpha=np.clip((235-g.astype(np.float32))/205,0,1);alpha[~near]=0;alpha[alpha<.10]=0
    outer=cv2.dilate(alpha,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(2*halo+1,)*2));outer=np.clip(outer*1.4,0,1)
    clear=cv2.dilate(tm.astype(np.uint8),np.ones((5,5),np.uint8))>0;write=clear|(outer>0)
    if np.any(write&~v) or write[0].any() or write[-1].any() or write[:,0].any() or write[:,-1].any() or write.mean()>.65:raise ValueError('review mask touches scope boundary')
    base=cv2.inpaint(target,clear.astype(np.uint8)*255,3,cv2.INPAINT_NS if method=='ns' else cv2.INPAINT_TELEA).astype(np.float32)
    out=base*(1-outer[...,None])+255*outer[...,None];out*=1-alpha[...,None];out=np.rint(out).clip(0,255).astype(np.uint8);out[~write]=target[~write]
    return out,clear.astype(np.uint8)*255,(outer>0).astype(np.uint8)*255,{'method':'mixed_outline_manual_preview','inpaint':method,'halo_px':halo,'source_core_pixels':int(ink.sum()),'clear_pixels':int(clear.sum()),'ink_pixels':int((outer>0).sum()),'write_pixels':int(write.sum()),'outside_changed_pixels':0,'texture_reconstruction':'approximate','requires_review':True,'publication_authorized':False}
