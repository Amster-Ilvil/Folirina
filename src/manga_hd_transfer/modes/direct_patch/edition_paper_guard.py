"""Refuse automatic open-lettering transfers across incompatible paper styles.

A Chinese white caption pasted over a dark Japanese artwork/outlined caption
is not proof of equivalent background. Preserve target and request review.
"""
import cv2
import numpy as np


def incompatible_caption_paper(source, target, gate):
    result = {'rejected': False, 'reason': 'insufficient_evidence'}
    if source.shape != target.shape or source.ndim != 3 or source.shape[2] != 3 or gate.shape != target.shape[:2]:
        return result
    x,y,w,h = cv2.boundingRect((gate>0).astype(np.uint8))
    if min(w,h)<32 or w*h<3000 or w*h>target.shape[0]*target.shape[1]*.10:
        return result
    s=source[y:y+h,x:x+w];t=target[y:y+h,x:x+w]
    if np.mean(np.ptp(s,axis=2)>12)>.002: return result
    sg=cv2.cvtColor(s,cv2.COLOR_BGR2GRAY);tg=cv2.cvtColor(t,cv2.COLOR_BGR2GRAY)
    sb=float((sg>=220).mean());tb=float((tg>=220).mean());sd=float((sg<=90).mean());td=float((tg<=90).mean())
    # Broad white plate on SOURCE, broad dark artwork on TARGET. Neutral dark
    # strokes and white reverse glyphs are not interchangeable without a
    # dedicated style-aware lettering engine. Restrict to strong disagreement.
    rejected=bool(sb>=.55 and tb<=.25 and sb-tb>=.35 and td>=.55 and sd<=.25)
    return {'rejected':rejected,'reason':'incompatible_caption_paper_manual_review' if rejected else 'no_strong_paper_mismatch','bbox':[x,y,x+w,y+h],'source_bright':sb,'target_bright':tb,'source_dark':sd,'target_dark':td}
