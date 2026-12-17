from __future__ import annotations

"""Mode-private SOURCE glyph rendering for aligned-overlay reveal.

This helper intentionally mirrors the shared historical raster math without
importing ``text_only_transfer``.  The aligned renderer owns this capsule so
Koharu-driven reveal can remain architecture-isolated from other modes.
"""

import cv2
import numpy as np


def _gray(image: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image.astype(np.uint8)


def source_text_render(source: np.ndarray, source_mask: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Build SOURCE-derived glyph opacity plus grayscale ink tone."""
    sg = _gray(source).astype(np.float32)
    use = source_mask > 0
    alpha = np.zeros(source_mask.shape, np.float32)
    if not np.any(use):
        return alpha, sg

    dil = cv2.dilate(source_mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))) > 0
    ring = dil & ~use
    if np.count_nonzero(ring) >= 16:
        paper = float(np.percentile(sg[ring], 70.0))
    else:
        paper = float(np.percentile(sg, 82.0))
    core_vals = sg[use]
    core = float(np.percentile(core_vals, 15.0)) if core_vals.size else 0.0
    denom = max(32.0, paper - core)
    raw = np.clip((paper - sg) / denom, 0.0, 1.0)

    dist = cv2.distanceTransform(use.astype(np.uint8), cv2.DIST_L2, 3)
    strong = use & ((dist >= 1.05) | (raw >= 0.58) | (sg <= (paper - max(18.0, denom * 0.34))))
    near = cv2.dilate(
        strong.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)), iterations=1
    ) > 0
    fringe = use & (~strong) & near & (raw >= 0.06)

    alpha[fringe] = np.clip(raw[fringe] * 0.65, 0.0, 0.28)
    alpha[strong] = np.clip(np.maximum(raw[strong], 0.72), 0.0, 1.0)
    alpha[use & (~near) & (~strong)] = 0.0
    return np.clip(alpha, 0.0, 1.0), sg


__all__ = ["source_text_render"]


def mono_paper_black_ink(source: np.ndarray, source_mask: np.ndarray):
    """Extract opacity from flat monochrome paper without treating the semantic mask as ink.

    Return None for reverse/texture/colour or insufficient paper evidence.
    The caller owns the TARGET container and the approved mask.
    """
    use = source_mask > 0
    if not use.any() or source.ndim != 3:
        return None
    x,y,w,h = cv2.boundingRect(source_mask.astype(np.uint8))
    s=np.s_[max(0,y-6):min(source.shape[0],y+h+6),max(0,x-6):min(source.shape[1],x+w+6)]
    roi=source[s]; u=use[s]; g=_gray(roi).astype(np.float32)
    if np.mean(np.ptp(roi,axis=2)>12)>.002:
        return None
    ring=(cv2.dilate(u.astype(np.uint8),cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(9,9)))>0)&~u
    if ring.sum()<100:
        return None
    rv=g[ring]; paper=float(np.percentile(rv,75)); dark=float(np.percentile(g[u],10))
    if paper<180 or dark>paper-90 or np.mean(np.abs(rv-paper)<=22)<.75:
        return None
    alpha=np.zeros(source_mask.shape,np.float32)
    a=np.clip((paper-g)/max(paper-dark,90),0,1)
    a[(g>=paper-5)|~u]=0
    if np.count_nonzero(a>=.5)<25:
        return None
    alpha[s]=a
    tone=np.full(source_mask.shape,max(0,min(32,dark)),np.float32)
    return alpha,tone
