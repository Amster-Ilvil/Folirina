"""Manual white-paper suggestion: no automatic writes, no learned model.
Only a connected, neutral near-white component enclosed by the user's
scope can authorize deterministic cleanup of previously selected old text.
"""
from __future__ import annotations
import cv2
import numpy as np


def suggest_white_paper(target: np.ndarray, scope: np.ndarray, erase: np.ndarray,
                        point: tuple[int,int], *, threshold: int=220,
                        edge_guard: int=2) -> np.ndarray:
    if target.ndim != 3 or target.shape[2] != 3 or target.dtype != np.uint8:
        raise ValueError('需要 uint8 BGR 母版')
    scope=np.asarray(scope,dtype=bool); erase=np.asarray(erase,dtype=bool)
    if scope.shape != target.shape[:2] or erase.shape != scope.shape:
        raise ValueError('蒙版尺寸不一致')
    if not 210 <= threshold <= 250 or not 1 <= edge_guard <= 6:
        raise ValueError('白底参数无效')
    x,y=map(int,point); h,w=scope.shape
    if not (0<=x<w and 0<=y<h and scope[y,x]):
        raise ValueError('请点击授权区内的白底')
    gray=cv2.cvtColor(target,cv2.COLOR_BGR2GRAY)
    neutral=target.max(axis=2).astype(np.int16)-target.min(axis=2).astype(np.int16)<=12
    bright=(gray>=threshold)&neutral&scope
    if not bright[y,x]: raise ValueError('点击处不是中性白底，请重新点选')
    n,labels,stats,_=cv2.connectedComponentsWithStats(bright.astype(np.uint8),8)
    label=int(labels[y,x]); area=int(stats[label,cv2.CC_STAT_AREA]); comp=labels==label
    if area<50: raise ValueError('白底连通域太小')
    # Reject clipped/open components; zeros outside the image count as a boundary.
    eroded=cv2.erode(scope.astype(np.uint8),np.ones((3,3),np.uint8),borderType=cv2.BORDER_CONSTANT,borderValue=0)>0
    if np.any(comp & ~eroded): raise ValueError('白底连通域接触授权边界，可能漏出气泡；扩大授权区或手绘')
    contours,_=cv2.findContours(comp.astype(np.uint8),cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
    interior=np.zeros_like(gray)
    cv2.drawContours(interior,contours,-1,1,cv2.FILLED)
    # Only fill enclosed dark holes, not the surrounding panel or background.
    if int(interior.sum()) > 3*area:
        raise ValueError('内部白底证据不足，请手绘确认')
    k=2*edge_guard+1
    interior=cv2.erode(interior,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(k,k)),borderType=cv2.BORDER_CONSTANT,borderValue=0)>0
    result=interior & scope & erase
    if np.any(result & ~neutral):
        raise ValueError('拟直填范围含彩色像素，请改用手绘或 AI 修复')
    if not result.any(): raise ValueError('白底内无已选日文清除像素，请先标记旧字')
    return result
