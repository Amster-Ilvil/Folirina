"""Conservative mixed-white-paper chroma restoration (no generated pixels).

Only restore original master chroma away from both neutral dark glyph cores.
Never treat this heuristic as proof of complete lettering or colour fidelity.
"""
import cv2
import numpy as np


def restore_mixed_paper_texture(aligned, target, proposed, scope, jp_sem, cn_sem, sfx_scope):
    mask = np.zeros(target.shape[:2], np.uint8)
    diag = {'restored_pixels': 0, 'reason': 'unproven_mixed_paper'}
    if target.ndim != 3 or target.shape[2] != 3 or any(a.dtype != np.uint8 for a in (aligned,target,proposed)) or aligned.shape != target.shape or proposed.shape != target.shape or any(m.shape != mask.shape for m in (scope,jp_sem,cn_sem,sfx_scope)):
        return proposed, mask, diag
    if np.count_nonzero(scope) < 1000: return proposed, mask, diag
    x,y,w,h = cv2.boundingRect((scope>0).astype(np.uint8))
    sl = np.s_[y:y+h,x:x+w]
    s,t,f = aligned[sl],target[sl],proposed[sl]; use = scope[sl]>0
    if np.any((sfx_scope[sl]>0)&use): return proposed,mask,diag
    sg = cv2.cvtColor(s,cv2.COLOR_BGR2GRAY);tg=cv2.cvtColor(t,cv2.COLOR_BGR2GRAY)
    ch=np.ptp(t,axis=2);color=ch>=24
    if not .005 <= float(color[use].mean()) <= .20 or np.median(sg[use])<225 or np.median(tg[use])<230 or np.mean(np.ptp(s,axis=2)[use]>12)>.002:
        return proposed,mask,diag
    jp_dark=(jp_sem[sl]>0)&(tg<=150)&use
    jp=jp_dark&(ch<=24);cn=(cn_sem[sl]>0)&(sg<=180)&use
    if min(jp.sum(),cn.sum())<25 or jp.sum()/max(1,jp_dark.sum())<.80:return proposed,mask,diag
    protect=cv2.dilate((jp|cn).astype(np.uint8),np.ones((5,5),np.uint8))>0
    # Restore only original chromatic samples outside both dark glyph cores.
    # Paper or shared luminance is additional evidence, not permission to erase.
    paper_or_shared=(sg>=220)|(np.abs(sg.astype(np.int16)-tg.astype(np.int16))<=25)
    chroma_loss = ch.astype(np.int16) - np.ptp(f,axis=2).astype(np.int16)
    restore=use&color&~protect&paper_or_shared&(tg>=95)&(chroma_loss>=12)&np.any(f!=t,axis=2)
    if not restore.any():return proposed,mask,diag
    out=proposed.copy();out[sl][restore]=t[restore];mask[sl][restore]=255
    diag={'restored_pixels':int(restore.sum()),'reason':'mixed_paper_chroma_restore_v1'}
    return out,mask,diag
