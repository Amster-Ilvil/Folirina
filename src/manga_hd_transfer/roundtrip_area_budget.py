"""Bound temporary ROI allocation, not the size of individual lettering.
 
The mask/peer/outline checks remain responsible for pixel authorization.
A typical page (even a high-resolution one) no longer hits a fixed
single-word limit. The hard memory budget matches the existing brush raster.
"""
MAX_ROI_PIXELS = 8_000_000


def within_roi_budget(width, height):
    return 0 < width and 0 < height and width * height <= MAX_ROI_PIXELS
