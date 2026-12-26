"""Non-destructive MTU text-box geometry preflight.

Only pure Python primitives are used.  These shapes are *estimates* based on
MTU's persisted render_box_rect_local, NOT a substitute for final ink masks.
The preflight intentionally rejects destructive intersections during editing.
"""
from __future__ import annotations

from math import cos, radians, sin, isfinite
from typing import Any


def footprint(region: dict, edit: Any = None) -> list[tuple[float, float]]:
    """Page-space polygon of an MTU render box after the pending edit."""
    x0, y0, x1, y1 = map(float, region["render_box_rect_local"])
    old_size = max(1, int(region.get("font_size") or 1))
    size = int(edit.font_size) if edit is not None else old_size
    scale = size / old_size
    cx, cy = (tuple(map(float, edit.center)) if edit is not None
              else tuple(map(float, region["center"])))
    angle = float(edit.angle if edit is not None and edit.angle is not None
                  else region.get("angle", 0) or 0)
    c, s = cos(radians(angle)), sin(radians(angle))
    points = []
    for x, y in ((x0, y0), (x1, y0), (x1, y1), (x0, y1)):
        x, y = x * scale, y * scale
        points.append((cx + c*x - s*y, cy + s*x + c*y))
    if not all(isfinite(v) for point in points for v in point):
        raise ValueError("MTU 文本框坐标无效")
    return points


def area(poly: list[tuple[float, float]]) -> float:
    if len(poly) < 3:
        return 0.0
    return abs(sum(x*y2-x2*y for ((x,y),(x2,y2))
                   in zip(poly, poly[1:]+poly[:1]))) / 2


def clip(subject: list[tuple[float, float]], outer: list[tuple[float, float]]) -> list[tuple[float, float]]:
    """Convex polygon intersection (the MTU rectangle may be rotated)."""
    if not subject or not outer:
        return []
    # Use signed polygon area to orient the inside half-plane.
    signed = sum(x*y2 - x2*y for (x,y),(x2,y2) in zip(outer,outer[1:]+outer[:1]))
    sign = 1 if signed >= 0 else -1
    points = list(subject)
    for a,b in zip(outer,outer[1:]+outer[:1]):
        def cross(p):
            return sign*((b[0]-a[0])*(p[1]-a[1])-(b[1]-a[1])*(p[0]-a[0]))
        new=[]
        if not points:
            return []
        for p,q in zip(points,points[1:]+points[:1]):
            cp,cq=cross(p),cross(q)
            if (cp>=-1e-9) != (cq>=-1e-9):
                t=cp/(cp-cq)
                new.append((p[0]+t*(q[0]-p[0]),p[1]+t*(q[1]-p[1])))
            if cq>=-1e-9:
                new.append(q)
        points=new
    return points


def analyze_layout(rows: list[dict], saved: dict, edits: dict, page_size: tuple[int,int]) -> dict:
    """Compute issues for editor hints and hard collision guard before renderer.

    The old render region of every changed box is cleared from the clean base;
    if that region overlaps another box, it can erase its lettering.  Reject
    such cases rather than producing a subtly damaged exported image.
    """
    width,height=map(int,page_size)
    if width <= 0 or height <= 0:
        raise ValueError("无效的 MTU 页面尺寸")
    originals=[]; after=[]; issues=[]; critical=[]
    for i, original in enumerate(rows):
        region=saved.get(str(i),{}).get('region',original)
        try:
            old=footprint(region)
            new=footprint(region,edits.get(i))
        except (KeyError,TypeError,ValueError) as e:
            if i in edits:
                critical.append(f"文字框 {i+1} 无法计算位置：{e}")
            old=[];new=[]
        originals.append(old);after.append(new)
        if i in edits and new:
            page_rect=[(0,0),(width,0),(width,height),(0,height)]
            full=area(new)
            visible=area(clip(new,page_rect))
            if full > 0 and visible < full-2:
                critical.append(f"文字框 {i+1} 已超出页面（约 {100*(full-visible)/full:.1f}%）")
    for index in edits:
        old=originals[index];new=after[index]
        for other in range(len(rows)):
            if other==index or not after[other]:
                continue
            compare=after[other]
            old_hit=area(clip(old,compare)) if old else 0
            new_hit=area(clip(new,compare)) if new else 0
            # Absolute + relative thresholds limit false positives at a shared edge.
            extent=max(1,min(area(compare),max(area(old),area(new))))
            if max(old_hit,new_hit) > max(16,extent*0.01):
                problem=f"文字框 {index+1} 与 {other+1} 重叠（旧清理 {int(old_hit)}px²，新排版 {int(new_hit)}px²）"
                if other not in edits:
                    critical.append(problem+"；可能擦掉相邻未编辑文字")
                else:
                    issues.append(problem+"；两框均在编辑中，请检查叠字")
    return {"warnings":list(dict.fromkeys(issues)),"blocking":list(dict.fromkeys(critical)),
            "polygons":after,"old_polygons":originals}
