"""Keep solid-pigment recoloring separate from inferred outline backing.

A white-matte RGB donor may enclose actual inter-stroke space as well as
true white-faced lettering. A neutral cavity does not establish a glyph
face. Adjacent source pigment identifies when a verified colored body is
part of the same connected stroke, without clipping to detector geometry.
"""
from __future__ import annotations

import cv2 as cv
import numpy as np


def protect_solid_black_negative_space(complete_face, owned, alpha, donor_rgb):
    """Reject invented backing only for demonstrably chromatic solid strokes.

    Use the chamber's interior as evidence of an actual pale-colored body.
    Propagate that evidence locally through its own connected source pigment
    to sibling cavities. An unrelated white outlined glyph in the same
    selection is not implicated merely because another glyph is colored.
    This is a backing-mask operation, not a modification to source ink.
    """
    result = complete_face.copy()
    ys, xs = np.nonzero(complete_face | owned)
    if not len(xs):
        return result
    h, w = owned.shape
    win = np.s_[max(0, ys.min()-4):min(h, ys.max()+5),
                max(0, xs.min()-4):min(w, xs.max()+5)]
    faces = complete_face[win]
    core = owned[win] & (alpha[win] >= .14)
    chromatic = core & (np.ptp(donor_rgb[win], axis=2) >= 12)
    if not chromatic.any():
        return result
    count, solid = cv.connectedComponents(np.uint8(core), connectivity=8)
    _, chambers, stats, _ = cv.connectedComponentsWithStats(np.uint8(faces), connectivity=4)
    witness = np.zeros(count, dtype=bool)
    direct_colored = set()
    kernel3 = np.ones((3, 3), np.uint8)
    kernel7 = np.ones((7, 7), np.uint8)
    # First pass: a majority of chromatic pixels inside an eroded chamber
    # supplies stronger evidence than colored anti-alias on its perimeter.
    for j, (x,y,cw,ch,n) in enumerate(stats[1:], 1):
        region = np.s_[y:y+ch, x:x+cw]
        chamber = chambers[region] == j
        actual = chamber & chromatic[region]
        k = np.count_nonzero(actual)
        if k > .25*n:  # retain the direct-color protection from the old rule
            direct_colored.add(j)
        if k < 12 or k <= .60*n:
            continue
        interior = cv.erode(np.uint8(chamber), kernel3,
                            borderType=cv.BORDER_CONSTANT, borderValue=0) > 0
        inside = np.count_nonzero(interior)
        if not inside or np.count_nonzero(interior & actual) <= .60*inside:
            continue
        ids, hits = np.unique(solid[region][actual], return_counts=True)
        witness[ids[(ids>0)&(hits>=max(8, .10*k))]] = True
    # Second pass: only a dominant adjacent source-ink component that has
    # its OWN verified colored body can reject another neutral cavity.
    # Do not infer that all chambers in a mixed text box share this style.
    out = result[win]
    for j, (x,y,cw,ch,n) in enumerate(stats[1:], 1):
        rx,ry=max(0,x-3),max(0,y-3)
        ru,rv=min(faces.shape[1],x+cw+3),min(faces.shape[0],y+ch+3)
        region=np.s_[ry:rv,rx:ru]
        chamber=chambers[region]==j
        fringe=(cv.dilate(np.uint8(chamber),kernel7)>0) & ~chamber & core[region]
        adjacent=solid[region][fringe]
        promote = j in direct_colored or (adjacent.size >= 8 and
                    np.count_nonzero(witness[adjacent]) > .5*adjacent.size)
        if promote:
            out[region][chamber & ~core[region]] = False
    return result
