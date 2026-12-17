from __future__ import annotations

"""SOURCE-backed repair for tiny lost-ink defects in white Direct balloons.

Unlike morphology-based 'bold text' filters, this routine never creates ink
that was not present in the geometrically placed original Chinese raster.
Only an isolated *new* white spot surrounded by existing output ink and
supported by dark SOURCE pixels may be repaired.  In particular, ordinary
white counters in characters (口/日/田) are not filled.
"""

from typing import Any

import cv2
import numpy as np


def restore_source_backed_pinholes(
    candidate: np.ndarray,
    source_raster: np.ndarray,
    source_ink_evidence: np.ndarray,
    write_authority: np.ndarray,
    *,
    protected: np.ndarray | None = None,
    enabled: bool = True,
    max_component_pixels: int = 6,
) -> tuple[np.ndarray, dict[str, Any]]:
    info: dict[str, Any] = {
        "enabled": bool(enabled), "candidate_pixels": 0, "repaired_pixels": 0,
        "repaired_components": 0, "reason": "no_safe_pinholes",
    }
    if not enabled:
        info["reason"] = "disabled"
        return candidate, info
    if (
        not isinstance(candidate, np.ndarray) or candidate.ndim != 3
        or candidate.shape[2] != 3 or candidate.dtype != np.uint8
        or not isinstance(source_raster, np.ndarray) or source_raster.shape != candidate.shape
        or source_raster.dtype != np.uint8
        or not isinstance(source_ink_evidence, np.ndarray)
        or source_ink_evidence.shape != candidate.shape[:2]
        or not isinstance(write_authority, np.ndarray)
        or write_authority.shape != candidate.shape[:2]
        or (protected is not None and protected.shape != candidate.shape[:2])
    ):
        info["reason"] = "invalid_shape_or_dtype"
        return candidate, info
    if min(candidate.shape[:2]) < 3:
        info["reason"] = "too_small"
        return candidate, info

    # The source evidence is a *permission*, not a source of newly drawn ink.
    # Only a dark SOURCE core can authorize restoring a lost output pixel.
    source_gray = cv2.cvtColor(source_raster, cv2.COLOR_BGR2GRAY)
    output_gray = cv2.cvtColor(candidate, cv2.COLOR_BGR2GRAY)
    authorized = (source_ink_evidence > 0) & (write_authority > 0)
    if protected is not None:
        authorized &= protected == 0
    newly_light = (
        authorized & (source_gray <= 145) & (output_gray >= 193)
        & ((output_gray.astype(np.int16) - source_gray.astype(np.int16)) >= 70)
    )
    # A 3x3 neighborhood must contain substantial *existing* dark output ink.
    # This excludes missing whole glyphs, outer antialias edges and art regions.
    dark_output = (output_gray < 175).astype(np.uint8)
    neighbors = cv2.filter2D(dark_output, cv2.CV_16S, np.ones((3, 3), np.uint8), borderType=cv2.BORDER_CONSTANT)
    neighbors -= dark_output.astype(np.int16)
    # First group the *whole missing SOURCE-ink area*. Taking connected
    # components only after filtering neighbors could accept a few corners of
    # a large missing glyph, producing random black dust instead of repair.
    missing = newly_light.astype(np.uint8)
    missing[0, :] = missing[-1, :] = 0
    missing[:, 0] = missing[:, -1] = 0
    info["candidate_pixels"] = int(np.count_nonzero(missing))
    if not info["candidate_pixels"]:
        return candidate, info

    count, labels, stats, _ = cv2.connectedComponentsWithStats(missing, 8)
    repair = np.zeros(missing.shape, dtype=bool)
    for label in range(1, count):
        x, y, width, height, area = map(int, stats[label])
        if area <= 0 or area > max(1, int(max_component_pixels)):
            continue
        if width > 3 or height > 3:
            continue
        pixels = labels[y:y + height, x:x + width] == label
        # Each pixel must touch ink on at least four sides/diagonals.
        # A legitimate counter / edge may have fewer, but is never ink in the
        # SOURCE in the first place and cannot pass the SOURCE proof above.
        if not np.all(neighbors[y:y + height, x:x + width][pixels] >= 4):
            continue
        repair[y:y + height, x:x + width][pixels] = True
        info["repaired_components"] += 1
    info["repaired_pixels"] = int(np.count_nonzero(repair))
    if not info["repaired_pixels"]:
        return candidate, info
    output = candidate.copy()
    # Preserve the SOURCE's actual gray/antialias rather than painting jet black.
    output[repair] = source_raster[repair]
    info["reason"] = "source_ink_restored"
    return output, info


__all__ = ["restore_source_backed_pinholes"]
