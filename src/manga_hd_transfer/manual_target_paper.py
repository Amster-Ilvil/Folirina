"""Explicit local review: restore only original target white paper.
Never accept a page or alter automatic layers. Both authorization and glyph
protection are reviewer selections in native TARGET coordinates.
"""
import cv2
import numpy as np
from .manual_raster import bitmap_selection, selection_mask, make_action


def propose_target_paper(before, target, selection, protected):
    if before.shape != target.shape or before.ndim != 3 or before.shape[2] != 3 or before.dtype != np.uint8 or target.dtype != np.uint8:
        raise ValueError('母版与成品格式不一致')
    scope = selection_mask(before.shape, selection)
    keep = selection_mask(before.shape, protected)
    if not keep.any(): raise ValueError('需要确认保留字形')
    gray = cv2.cvtColor(target, cv2.COLOR_BGR2GRAY)
    fg = cv2.cvtColor(before, cv2.COLOR_BGR2GRAY)
    paper = (gray >= 245) & (np.ptp(target, axis=2) <= 10)
    # Protect manual glyphs and any strong current ink plus a one-pixel fringe.
    guard = cv2.dilate((keep | (fg < 100)).astype(np.uint8), np.ones((3,3),np.uint8)) > 0
    eligible = scope & paper & ~guard & (np.ptp(before, axis=2) <= 15)
    different = np.any(before != target, axis=2)
    write = eligible & different
    pending = scope & different & ~eligible & ~keep
    diag = dict(requested_pixels=int(scope.sum()), written_pixels=int(write.sum()), pending_pixels=int(pending.sum()), protected_pixels=int(keep.sum()), target_nonpaper_pending=int((pending & ~paper).sum()), publication_authorized=False)
    if not write.any(): return None, diag
    action=make_action(before,bitmap_selection(write),'overlay',source=target,source_role='target',opacity=100)
    action['target_paper_review']=diag
    return action, diag
