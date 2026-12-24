"""Pixel-edge coordinates; rectangles are half open and polygons use pixel centres."""
from __future__ import annotations

import cv2 as cv
import numpy as np


def is_polygon(shape):
    return bool(shape) and isinstance(shape[0], (tuple,list))


def bounds(shape):
    if not is_polygon(shape):
        return list(shape)
    xs,ys=zip(*shape)
    return [min(xs),min(ys),max(xs)+1,max(ys)+1]


def vertices(shape):
    if is_polygon(shape):return [list(p) for p in shape]
    a,b,c,d=shape
    return [[a,b],[c-1,b],[c-1,d-1],[a,d-1]]


def orient(a,b,c):
    return (b[0]-a[0])*(c[1]-a[1])-(b[1]-a[1])*(c[0]-a[0])


def crosses(a,b,c,d):
    def in_segment(p,x,y):
        return min(x[0],y[0])<=p[0]<=max(x[0],y[0]) and min(x[1],y[1])<=p[1]<=max(x[1],y[1])
    A,B,C,D=orient(a,b,c),orient(a,b,d),orient(c,d,a),orient(c,d,b)
    return (A*B<0 and C*D<0) or any((z==0 and in_segment(p,x,y)) for z,p,x,y in [(A,c,a,b),(B,d,a,b),(C,a,c,d),(D,b,c,d)])


def validate(shape,w,h):
    if not isinstance(shape,(list,tuple)) or not shape:
        raise ValueError('区域不能为空。')
    if not is_polygon(shape):
        if len(shape)!=4 or any(type(x) is not int for x in shape):raise ValueError('矩形坐标需为整数。')
        a,b,c,d=shape
        if not (0<=a<c<=w and 0<=b<d<=h and c-a>=3 and d-b>=3):
            raise ValueError('区域超出页面，或宽高小于 3 像素。')
        return list(shape)
    if not 3<=len(shape)<=96:raise ValueError('多边形需要 3–96 个顶点。')
    if any(not isinstance(p,(list,tuple)) or len(p)!=2 or any(type(x) is not int for x in p) for p in shape):
        raise ValueError('顶点需是一对整数坐标。')
    if any(not (0<=x<w and 0<=y<h) for x,y in shape) or len(set(map(tuple,shape)))!=len(shape):
        raise ValueError('顶点重复或超出页面。')
    for i,a in enumerate(shape):
        b=shape[(i+1)%len(shape)]
        for j in range(i+2,len(shape)):
            if i==0 and j==len(shape)-1:continue
            if crosses(a,b,shape[j],shape[(j+1)%len(shape)]):raise ValueError('区域边缘相交，请移动顶点后重试。')
    if abs(cv.contourArea(np.array(shape,np.int32)))<6:raise ValueError('区域面积太小。')
    a,b,c,d=bounds(shape)
    if c-a<3 or d-b<3:raise ValueError('区域宽高太小。')
    return [list(p) for p in shape]


def resize_to(shape,rect,w,h):
    a,b,c,d=validate(rect,w,h)
    if not is_polygon(shape):return [a,b,c,d]
    l,t,r,u=bounds(shape)
    return validate([[round(a+(x-l)*(c-a-1)/max(1,r-l-1)),round(b+(y-t)*(d-b-1)/max(1,u-t-1))] for x,y in shape],w,h)


def translate(shape,dx,dy,w,h):
    l,t,r,b=bounds(shape)
    dx=max(-l,min(w-r,int(dx)));dy=max(-t,min(h-b,int(dy)))
    if is_polygon(shape):return [[x+dx,y+dy] for x,y in shape]
    return [l+dx,t+dy,r+dx,b+dy]


def export_alpha(shape,context,w,h):
    """Margin is separate from authorization. For polygons, grow its outline, not its AABB."""
    a,b,c,d=context
    if not is_polygon(shape):return np.full((d-b,c-a),255,np.uint8)
    mask=np.zeros((d-b,c-a),np.uint8)
    pts=np.asarray([[x-a,y-b] for x,y in shape],np.int32)
    cv.fillPoly(mask,[pts],255)
    l,t,r,u=bounds(shape)
    dx=max(0,min(120,max(l-a,c-r)));dy=max(0,min(120,max(t-b,d-u)))
    if dx or dy:
        mask=cv.dilate(mask,cv.getStructuringElement(cv.MORPH_ELLIPSE,(2*dx+1,2*dy+1)))
    return mask

def brush_shape(points, width, w, h):
    """Rasterize a stroke inside its local footprint, then encode a simple polygon."""
    if not points or len(points)>4096 or not 6<=width<=160:
        raise ValueError('笔刷尺寸无效或笔迹过长，请分开涂抹。')
    rad=width//2
    x0=max(0,min(x for x,_ in points)-rad-2)
    y0=max(0,min(y for _,y in points)-rad-2)
    x1=min(w,max(x for x,_ in points)+rad+3)
    y1=min(h,max(y for _,y in points)+rad+3)
    from .roundtrip_area_budget import budget_error_message, within_roi_budget
    if not within_roi_budget(x1-x0,y1-y0):
        raise ValueError(budget_error_message('涂抹范围'))
    mask=np.zeros((y1-y0,x1-x0),np.uint8)
    pts=np.asarray(points,np.int32)-np.asarray([x0,y0],np.int32)
    for v in pts:
        cv.circle(mask,(int(v[0]),int(v[1])),rad,1,-1)
    if len(pts)>1:
        cv.polylines(mask,[pts],False,1,2*rad)
    contours,tree=cv.findContours(mask,cv.RETR_CCOMP,cv.CHAIN_APPROX_SIMPLE)
    if not contours:
        raise ValueError('没有画出有效区域。')
    if any(tree[0,i,3]>=0 and cv.contourArea(c)>max(8,rad**2) for i,c in enumerate(contours)):
        raise ValueError('这笔涂抹围出了空洞，请分两笔涂，或改用多边形。')
    contour=max(contours,key=cv.contourArea)
    area=cv.countNonZero(mask)
    for eps in (.7,1.0,1.5,2.25,3.0):
        poly=cv.approxPolyDP(contour,eps,True).reshape(-1,2)
        try:
            result=validate((poly+np.asarray([x0,y0],np.int32)).tolist(),w,h)
        except ValueError:
            continue
        check=np.zeros_like(mask);cv.fillPoly(check,[poly],1)
        if cv.countNonZero(mask^check)<=max(12,round(area*.12)):
            return result
    raise ValueError('这一笔的形状太复杂，请分段涂抹。')
