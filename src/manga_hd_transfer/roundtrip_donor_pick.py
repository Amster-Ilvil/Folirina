"""Select previously unassigned returned lettering, never source/clean pixels."""
from __future__ import annotations
import copy
import cv2 as cv
import numpy as np
from pathlib import Path
from . import roundtrip_geometry as geo
from .roundtrip_clean_preview import _fingerprints, _full_sheet_donor
from .roundtrip_imported_clean import load
from .roundtrip_full_sheet import prepare, white_matte, UNASSIGNED
from .roundtrip_composite import mask_for
from .koharu_mask_codec import encode_mask

def select(row, edits, root, shape):
    src,ret=map(Path,(row['source'],row['return']))
    reg=row['registered']
    meta=copy.deepcopy(row['meta'])
    if not load(src,root):
        raise ValueError('未导入可核验的整页清底图。')
    original,_,_,_= _fingerprints(src,ret,reg,meta,root,allow_donor_only=True)
    h,w=original.shape[:2]
    shape=geo.validate(shape,w,h)
    donor=_full_sheet_donor(reg)
    pp=prepare(np.full_like(original,255),donor,meta['regions'],edits)
    owners=pp['direct_outline_owners']
    unowned=owners==pp['direct_outline_allocation'][UNASSIGNED]
    _,alpha=white_matte(donor)
    selected=mask_for((h,w),shape)>0
    shell=pp.get('direct_recovered_shells')
    possible=unowned & (alpha>0)
    if shell is not None:
        counts=np.bincount(shell[selected & (shell>0)].ravel())
        whole=np.bincount(shell.ravel())
        keys=[k for k in range(1,len(counts)) if counts[k] and counts[k]>=whole[k]*.60]
        if keys:
            # If recovery found complete closed keylines here, choose only
            # those keylines; do not take a thin connected speech-balloon edge.
            selected=np.isin(shell,keys)
    strong=possible & selected & (alpha>=18/255)
    if donor.shape[2]==4:strong=possible & selected
    mask=possible & selected & (cv.dilate(strong.astype(np.uint8),np.ones((5,5),np.uint8))>0)
    if not mask.any():raise ValueError('选区没有独立未归属的译字。请扩大到完整字形，或选中已有译字层。')
    payload=encode_mask(mask)
    ids={e['id'] for e in edits}|{r['id'] for r in meta['regions']}
    n=1
    while 'd'+str(n) in ids:n+=1
    key='d'+str(n)
    bbox=payload['box']
    meta['regions'].append(dict(id=key,label='manual',origin='manual',bbox_xyxy=bbox,shape=bbox,
        gemini_context_bbox_xyxy=bbox,donor_only=True))
    edit=dict(id=key,label='manual',origin='manual',approved=False,clear=bbox,donor=bbox,
        kind='layered_ink',color=[24,24,24],independent_donor=True,donor_only=True,split_ink_mask=payload)
    return edit,meta
