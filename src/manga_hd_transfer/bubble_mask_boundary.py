"""Bound automatic dilation without cutting the original text evidence."""
from __future__ import annotations
import cv2
import numpy as np


def constrain_text_dilation(seed, grown, bubble, *, inset=2):
    if seed.shape != grown.shape or bubble.shape != grown.shape:
        raise ValueError('text/bubble mask dimensions differ')
    if np.any((seed>0)&(grown==0)):
        raise ValueError('grown mask must contain the original text evidence')
    radius=max(0,int(inset))
    interior=cv2.erode((bubble>0).astype(np.uint8),cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(2*radius+1,2*radius+1)))>0
    count,labels,stats,_=cv2.connectedComponentsWithStats((grown>0).astype(np.uint8),8)
    out=grown.copy()
    for label in range(1,count):
        x,y,w,h,_=map(int,stats[label])
        component=labels[y:y+h,x:x+w]==label
        original=(seed[y:y+h,x:x+w]>0)&component
        # Open lettering, crossing text and uncertain bubble assignments keep
        # their full mask. Mere contact with a balloon cannot authorise clipping.
        if not original.any() or np.mean(bubble[y:y+h,x:x+w][original]>0)<.90:
            continue
        discard=component&~original&~interior[y:y+h,x:x+w]
        out[y:y+h,x:x+w][discard]=0
    return out
