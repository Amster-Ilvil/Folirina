"""Human-selected flat-background relettering. No OCR or automatic approval.
The target supplies the background; the operator supplies verbatim text.
"""
from __future__ import annotations
import base64, hashlib
import cv2
import numpy as np


def clean_flat_background(target):
    if target.ndim!=3 or target.shape[2]!=3 or min(target.shape[:2])<12:raise ValueError('请框选完整文字及少量干净背景')
    pixels=target.reshape(-1,3)
    # Quantized mode is robust to dark lettering and antialiasing.
    quant=(pixels.astype(np.int32)//16)
    codes=quant[:,0]*256+quant[:,1]*16+quant[:,2]
    mode=np.bincount(codes,minlength=4096).argmax()
    sample=pixels[codes==mode];bg=np.median(sample,axis=0).astype(np.uint8)
    if int(bg.max())<150:raise ValueError('此工具仅适用于亮色纯底气泡')
    dist=np.max(np.abs(target.astype(np.int16)-bg.astype(np.int16)),axis=2)
    near=dist<=30
    if near.mean()<.60:raise ValueError('背景不够均匀；请使用较小的纯色文字选区')
    # Bright, differently colored objects are not glyphs. Refuse such regions.
    # Black ink and antialiased edges should lie near the line from black to paper.
    paper=bg.astype(np.float32);pix=target.astype(np.float32)
    frac=np.clip((pix*paper).sum(axis=2)/max(1.,float((paper*paper).sum())),0,1)
    residual=np.max(np.abs(pix-frac[:,:,None]*paper),axis=2)
    other=(residual>45)&(target.max(axis=2)>150)
    if other.mean()>.012:raise ValueError('选区包含其他亮色画面，拒绝平底重排')
    # Keep the boundary-connected outlines and panel features intact.
    bad=(dist>22).astype(np.uint8)
    n,labels,stats,_=cv2.connectedComponentsWithStats(bad,8)
    border=np.unique(np.concatenate((labels[0],labels[-1],labels[:,0],labels[:,-1])))
    border=border[border!=0]; protected=np.isin(labels,border)
    if protected.mean()>.08:raise ValueError('选区边缘含明显画线或文字，请重新框选')
    # Use the actual high-resolution target as the paper layer, removing only internal glyphs.
    protected |= other
    erase=(bad>0)&~protected
    # Remove low-contrast JPEG/scan halos around the old glyph, not only its core.
    # Feather into original paper and keep boundary-connected features intact.
    distance=cv2.distanceTransform((~erase).astype(np.uint8),cv2.DIST_L2,5)
    weight=np.clip((6.0-distance)/2.0,0.,1.)
    weight[cv2.dilate(protected.astype(np.uint8),np.ones((3,3),np.uint8))>0]=0.
    out=np.rint(target.astype(np.float32)*(1.-weight[:,:,None])+bg.astype(np.float32)*weight[:,:,None]).astype(np.uint8)
    return out,protected,bg


def patch_action(before, box, patch, text):
    x,y,u,v=map(int,box)
    if patch.shape!=(v-y,u-x,3) or patch.dtype!=np.uint8:raise ValueError('重排图像尺寸错误')
    ok,data=cv2.imencode('.png',patch)
    if not ok:raise ValueError('重排 PNG 编码失败')
    raw=data.tobytes()
    return {'kind':'reletter','role':'manual_patch','box':[x,y,u,v],'text':text,'png':base64.b64encode(raw).decode('ascii'),'png_sha256':hashlib.sha256(raw).hexdigest(),'before_sha256':hashlib.sha256(before[y:v,x:u].tobytes()).hexdigest()}


def decode_patch(a, shape):
    x,y,u,v=map(int,a['box']);h,w=shape[:2]
    if not (0<=x<u<=w and 0<=y<v<=h and (u-x)*(v-y)<=1_000_000):raise ValueError('重排选区超界或过大')
    s=a['png'];
    if not isinstance(s,str) or len(s)>6_000_000:raise ValueError('重排数据过大')
    raw=base64.b64decode(s,validate=True)
    if hashlib.sha256(raw).hexdigest()!=a['png_sha256']:raise ValueError('重排图像校验失败')
    # PNG IHDR dimensions checked before decoding.
    if raw[:8]!=b'\x89PNG\r\n\x1a\n' or len(raw)<33 or int.from_bytes(raw[16:20],'big')!=u-x or int.from_bytes(raw[20:24],'big')!=v-y:raise ValueError('重排 PNG 尺寸不符')
    patch=cv2.imdecode(np.frombuffer(raw,np.uint8),cv2.IMREAD_COLOR)
    if patch is None or patch.shape!=(v-y,u-x,3):raise ValueError('重排图像无效')
    return patch
