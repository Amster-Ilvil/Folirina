"""Local, explicitly authorized manual raster edits. No model or OCR required.
Coordinates are native target pixels. Only changed pixels inside the selection
are committed; the checked PNG patch is replayable without re-running repair.
"""
from __future__ import annotations
import hashlib,base64,uuid
import cv2
import numpy as np
from .manual_reletter import patch_action, decode_patch


def selection_mask(shape, selection):
    h,w=shape[:2]; m=np.zeros((h,w),np.uint8)
    k=selection['kind']
    if k=='compound':
        strokes=selection['strokes']
        if not isinstance(strokes,list) or not 1<=len(strokes)<=128:raise ValueError('复合蒙版笔画数量无效')
        for stroke in strokes:
            part=stroke['selection'];mode=stroke['mode']
            if part['kind'] not in ('rect','brush','polygon','bitmap') or mode not in ('add','subtract'):raise ValueError('复合蒙版操作无效')
            hit=selection_mask(shape,part);m[hit]=255 if mode=='add' else 0
    elif k=='bitmap':
        x,y,u,v=map(int,selection['box']);enc=selection['png']
        if not isinstance(enc,str) or len(enc)>2_700_000:raise ValueError('蒙版数据过大')
        raw=base64.b64decode(enc,validate=True)
        if not (0<=x<u<=w and 0<=y<v<=h and (u-x)*(v-y)<=1_000_000) or len(raw)>2_000_000 or hashlib.sha256(raw).hexdigest()!=selection['sha256']:raise ValueError('蒙版数据无效')
        if raw[:8]!=b'\x89PNG\r\n\x1a\n' or len(raw)<33 or int.from_bytes(raw[16:20],'big')!=u-x or int.from_bytes(raw[20:24],'big')!=v-y:raise ValueError('蒙版 PNG 尺寸不符')
        a=cv2.imdecode(np.frombuffer(raw,np.uint8),cv2.IMREAD_GRAYSCALE)
        if a is None or a.shape!=(v-y,u-x) or not np.isin(a,[0,255]).all():raise ValueError('仅支持二值蒙版')
        m[y:v,x:u]=a
    elif k=='rect':
        x,y,u,v=map(int,selection['box'])
        if not (0<=x<u<=w and 0<=y<v<=h):raise ValueError('选区超界')
        m[y:v,x:u]=255
    elif k=='brush':
        pts=np.asarray(selection['points'],dtype=np.int32);r=int(selection['radius'])
        if pts.ndim!=2 or pts.shape[1]!=2 or not 1<=len(pts)<=10000 or not 1<=r<=150:raise ValueError('画笔轨迹无效')
        if np.any(pts<0) or np.any(pts[:,0]>=w) or np.any(pts[:,1]>=h):raise ValueError('画笔超界')
        cv2.circle(m,tuple(pts[0]),r,255,-1)
        if len(pts)>1:cv2.polylines(m,[pts],False,255,r*2,lineType=cv2.LINE_8)
        cv2.circle(m,tuple(pts[-1]),r,255,-1)
    elif k=='polygon':
        pts=np.asarray(selection['points'],np.int32)
        if pts.ndim!=2 or pts.shape[1]!=2 or not 3<=len(pts)<=10000 or np.any(pts<0) or np.any(pts[:,0]>=w) or np.any(pts[:,1]>=h):raise ValueError('套索无效')
        cv2.fillPoly(m,[pts],255)
    else:raise ValueError('未知选区')
    if not m.any():raise ValueError('空选区')
    return m>0


def make_action(before,selection,operation,*,radius=3,source=None,offset=(0,0),color=(255,255,255),opacity=100,source_valid=None,source_role=None,source_foreground=None,feather=0):
    m=selection_mask(before.shape,selection);ys,xs=np.where(m);x,y,u,v=int(xs.min()),int(ys.min()),int(xs.max()+1),int(ys.max()+1)
    if (u-x)*(v-y)>1_000_000:raise ValueError('请缩小选区（最大100万像素）')
    local=before[y:v,x:u].copy();mask=m[y:v,x:u]
    if operation in ('telea','ns'):
        if not 1<=radius<=30:raise ValueError('修复半径无效')
        if m.all():raise ValueError('缺少背景采样像素')
        pad=max(12,4*int(radius)); h,w=m.shape; a,b,c,d=max(0,x-pad),max(0,y-pad),min(w,u+pad),min(h,v+pad)
        context=before[b:d,a:c];mm=m[b:d,a:c].astype(np.uint8)*255
        if mm.all():raise ValueError('缺少背景采样像素')
        repaired=cv2.inpaint(context,mm,float(radius),cv2.INPAINT_TELEA if operation=='telea' else cv2.INPAINT_NS)[y-b:v-b,x-a:u-a]
    elif operation=='lama':
        # Explicit optional model path; never substitute Telea on failure.
        from .lama_manga_runtime import status,inpaint_koharu_text
        ready=status()
        if not ready.ready:raise ValueError('LaMa Manga 未安装：'+ready.detail)
        pad=96;h,w=m.shape;a,b,c,d=max(0,x-pad),max(0,y-pad),min(w,u+pad),min(h,v+pad)
        # A bad automatic result may contain artificial white blocks. Allow the
        # immutable master as model context, but commit only to the current
        # draft through its existing selection/hash safeguards.
        if source_role not in (None,'current','target'):raise ValueError('LaMa 上下文仅支持当前成品或日文母版')
        model_input=before if source_role!='target' else source
        if not isinstance(model_input,np.ndarray) or model_input.shape!=before.shape or model_input.dtype!=np.uint8:raise ValueError('LaMa 母版上下文尺寸或类型错误')
        context=np.ascontiguousarray(model_input[b:d,a:c]);mm=m[b:d,a:c].astype(np.uint8)*255
        result,diagnostics=inpaint_koharu_text(context,mm,force_model=True)
        if not diagnostics.get("real_inference"):raise RuntimeError("LaMa did not report actual model inference")
        if not isinstance(result,np.ndarray) or result.shape!=context.shape or result.dtype!=np.uint8:raise ValueError('LaMa 输出尺寸或类型不一致')
        repaired=result[y-b:v-b,x-a:u-a]
    elif operation=='exemplar':
        if source is None or source_role!='target':raise ValueError('高清纹理修复需要日文母版供体')
        from .manual_exemplar import exemplar_repair
        restored,exemplar_diagnostics=exemplar_repair(before,source,m,excluded=source_foreground,patch_radius=int(radius))
        repaired=restored[y:v,x:u]
    elif operation=='texture':
        if source is None or source_role!='source':raise ValueError('纹理匹配只能使用配准中文参考')
        from .manual_texture_recovery import recover_texture
        restored,texture_diagnostics=recover_texture(before,source,m,radius=max(6,int(radius)),valid=source_valid,protected=source_foreground)
        repaired=restored[y:v,x:u]
    elif operation=='clone':
        dx,dy=map(int,offset);src=before if source is None else source
        if src.shape!=before.shape:raise ValueError('图章来源尺寸不一致')
        sy,sx=ys+dy,xs+dx
        if np.any(sx<0) or np.any(sx>=m.shape[1]) or np.any(sy<0) or np.any(sy>=m.shape[0]):raise ValueError('图章取样超界')
        if source_valid is not None and not np.all(source_valid[sy,sx]):raise ValueError('图章取样包含无效配准区域')
        repaired=local.copy();repaired[mask]=src[sy,sx]
    elif operation=='paint':
        if len(color)!=3 or any(not 0<=int(c)<=255 for c in color):raise ValueError('颜色无效')
        repaired=np.broadcast_to(np.array(color,np.uint8),local.shape)
    elif operation=='overlay':
        if source is None or source.shape!=before.shape:raise ValueError('贴片来源尺寸不一致')
        if source_valid is not None and not np.all(source_valid[m]):raise ValueError('贴片越过有效配准范围')
        repaired=source[y:v,x:u]
    else:raise ValueError('未知修复操作')
    if not 1<=int(opacity)<=100:raise ValueError('透明度无效')
    a=int(opacity)
    if type(feather) is not int or not 0<=feather<=150:raise ValueError('柔边半径无效')
    if feather and operation not in ('clone','paint','overlay'):raise ValueError('该修复不支持柔边')
    if feather:
        # Pad the local selection to measure its real exterior, even at image edges.
        dist=cv2.distanceTransform(np.pad(mask.astype(np.uint8),1),cv2.DIST_L2,5)[1:-1,1:-1]
        weight=np.rint(np.clip(dist/feather,0,1)*a).astype(np.uint32)[mask,None]
        local[mask]=((local[mask].astype(np.uint32)*(100-weight)+repaired[mask].astype(np.uint32)*weight+50)//100).astype(np.uint8)
    else:local[mask]=((local[mask].astype(np.uint32)*(100-a)+repaired[mask].astype(np.uint32)*a+50)//100).astype(np.uint8)
    # Reuse the checked native PNG patch codec; store the authorization separately.
    action=patch_action(before,[x,y,u,v],local,'');action.update(kind='manual_raster',operation=operation,selection=selection,opacity=a,repair_id=uuid.uuid4().hex,repair_recipe=dict(radius=int(radius),offset=list(map(int,offset)),color=list(map(int,color)),opacity=a,feather=feather,source_role=source_role or ('current' if source is None else 'external')))
    if operation=='lama':action['lama_diagnostics']={**diagnostics,'context_role':source_role or 'current'}
    if operation=='texture':action['texture_diagnostics']=texture_diagnostics
    if operation=='exemplar':action['exemplar_diagnostics']=exemplar_diagnostics
    return action


def apply_action(before,action):
    m=selection_mask(before.shape,action['selection']);x,y,u,v=map(int,action['box']);patch=decode_patch(action,before.shape)
    ys,xs=np.where(m)
    if [int(xs.min()),int(ys.min()),int(xs.max()+1),int(ys.max()+1)]!=[x,y,u,v]:raise ValueError('选区与补丁范围不匹配')
    local=before[y:v,x:u]
    if hashlib.sha256(local.tobytes()).hexdigest()!=action.get('before_sha256'):raise ValueError('修复底图已经改变，请撤销冲突编辑')
    if np.any(patch[~m[y:v,x:u]]!=local[~m[y:v,x:u]]):raise ValueError('补丁修改超出人工选区')
    out=before.copy();out[y:v,x:u]=patch;return out


def bitmap_selection(mask):
    m=np.asarray(mask,dtype=bool);ys,xs=np.where(m)
    if not len(xs):raise ValueError('空选区')
    x,y,u,v=int(xs.min()),int(ys.min()),int(xs.max()+1),int(ys.max()+1)
    if (u-x)*(v-y)>1_000_000:raise ValueError('蒙版过大')
    ok,png=cv2.imencode('.png',m[y:v,x:u].astype(np.uint8)*255)
    if not ok:raise IOError('无法编码蒙版')
    raw=png.tobytes();return {'kind':'bitmap','box':[x,y,u,v],'png':base64.b64encode(raw).decode('ascii'),'sha256':hashlib.sha256(raw).hexdigest()}
