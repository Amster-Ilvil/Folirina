"""Explicit human-selected foreground transfer, independent of automatic modes.
Uses only real registered source foreground, a user-selected contrast range,
and a checked native raster patch. The current background is never cleared.
"""
import numpy as np
import base64, hashlib
import cv2
from .manual_raster import selection_mask,bitmap_selection
from .manual_reletter import patch_action
from uuid import uuid4

def exclusion_mask(shape, authorization, exclusion):
    scope=selection_mask(shape,authorization)
    if exclusion is None:return np.zeros(scope.shape,bool)
    blocked=selection_mask(shape,exclusion)
    if np.any(blocked&~scope):raise ValueError("SOURCE 排除区超出文字授权范围")
    return cv2.dilate(blocked.astype(np.uint8),np.ones((3,3),np.uint8))>0

def ink_transfer(before, source, authorization, *, support, valid, polarity='dark', low=35, high=220, color=(0,0,0), opacity=100, halo_radius=0, halo_color=(255,255,255), support_grow=0, manual_support=False, source_exclusion=None):
    if before.shape!=source.shape or before.dtype!=np.uint8 or source.dtype!=np.uint8 or before.ndim!=3 or before.shape[2]!=3:raise ValueError('原图尺寸或类型不匹配')
    m=selection_mask(before.shape,authorization)
    excluded=exclusion_mask(before.shape,authorization,source_exclusion)
    if valid is None or valid.shape!=m.shape:raise ValueError('需要有效配准范围')
    if manual_support:
        if authorization.get('kind') not in ('bitmap','compound','brush','polygon'):raise ValueError('手绘字形模式需要画笔、套索或多笔蒙版')
        support=m.copy()
    elif support is None or support.shape!=m.shape:raise ValueError('需要真实中文前景和有效配准范围')
    if not (0<=low<high<=255 and high-low>=24 and 1<=opacity<=100 and len(color)==3 and all(0<=int(c)<=255 for c in color)):raise ValueError('字形对比参数无效')
    if polarity not in ('dark','light'):raise ValueError('未知字形极性')
    if not 0<=int(halo_radius)<=12 or len(halo_color)!=3 or not all(0<=int(c)<=255 for c in halo_color):raise ValueError('描边参数无效')
    if type(support_grow) is not int or not 0<=support_grow<=12:raise ValueError('前景扩展半径无效')
    support=np.asarray(support,dtype=bool)
    if not support.any():raise ValueError('真实中文前景为空')
    if support_grow and not manual_support:
        support=cv2.dilate(support.astype(np.uint8),cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(2*support_grow+1,)*2))>0
    g=cv2.cvtColor(source,cv2.COLOR_BGR2GRAY).astype(np.float32)
    a=np.clip((high-g)/(high-low) if polarity=='dark' else (g-low)/(high-low),0,1)
    a=np.rint(a*255*opacity/100).astype(np.uint8);a[~(m&support.astype(bool)&valid.astype(bool))]=0
    # faint low-contrast source texture must not become a colored veil
    a[a<16]=0;a[excluded]=0; glyph=a>0
    if not glyph.any():raise ValueError('当前选区内没有符合条件的字形')
    halo=np.zeros_like(a)
    if halo_radius:
        kernel=cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(2*int(halo_radius)+1,)*2)
        halo=cv2.dilate(a,kernel);halo[~(m&valid.astype(bool))|excluded]=0
    mask=glyph|(halo>0)
    selection=bitmap_selection(mask);x,y,u,v=selection['box'];local=before[y:v,x:u].copy();alpha=a[y:v,x:u].astype(np.uint32)[:,:,None];h=halo[y:v,x:u].astype(np.uint32)[:,:,None]
    bg=((local.astype(np.uint32)*(255-h)+np.array(halo_color,dtype=np.uint32)*h+127)//255)
    patch=((bg*(255-alpha)+np.array(color,dtype=np.uint32)*alpha+127)//255).astype(np.uint8)
    act=patch_action(before,[x,y,u,v],patch,'');act.update(kind='manual_raster',operation='source_ink',selection=selection,opacity=opacity,ink_transfer_recipe={'polarity':polarity,'low':low,'high':high,'color':list(color),'opacity':opacity,'halo_radius':int(halo_radius),'halo_color':list(halo_color),'authorization':authorization,'support_grow':support_grow,'manual_support':bool(manual_support),'source_exclusion':source_exclusion},ink_diagnostics={'selected_pixels':int(mask.sum()),'glyph_pixels':int(glyph.sum()),'halo_pixels':int((halo>0).sum()),'authorized_pixels':int(m.sum()),'support_grow':support_grow,'source_foreground_required':not manual_support,'manual_support':bool(manual_support),'background_cleared':False,'source_excluded_pixels':int((excluded&m).sum()),'source_excluded_glyph_pixels':int((glyph&excluded).sum()),'source_excluded_halo_pixels':int(((halo>0)&excluded).sum())})
    # Preserve the exact two alpha planes; combining them into one RGBA would
    # introduce a rounding difference on rebase. Independent of source mask.
    planes=np.stack([a[y:v,x:u],halo[y:v,x:u],np.zeros((v-y,u-x),np.uint8)],axis=-1)
    ok,png=cv2.imencode('.png',planes)
    if not ok:raise ValueError('字形图层编码失败')
    raw=png.tobytes();act['ink_planes']={'png':base64.b64encode(raw).decode('ascii'),'sha256':hashlib.sha256(raw).hexdigest()}
    return act


def decode_ink_planes(before,action):
    """Read and validate exact stored glyph/halo alpha planes."""
    x,y,u,v=map(int,action['box']);h,w=before.shape[:2];p=action['ink_planes'];enc=p['png']
    if not (0<=x<u<=w and 0<=y<v<=h and (u-x)*(v-y)<=1_000_000) or not isinstance(enc,str) or len(enc)>6_000_000:raise ValueError('字形图层尺寸不符')
    raw=base64.b64decode(enc,validate=True)
    if hashlib.sha256(raw).hexdigest()!=p['sha256'] or raw[:8]!=b'\x89PNG\r\n\x1a\n' or len(raw)<33 or int.from_bytes(raw[16:20],'big')!=u-x or int.from_bytes(raw[20:24],'big')!=v-y:raise ValueError('字形图层校验失败')
    planes=cv2.imdecode(np.frombuffer(raw,np.uint8),cv2.IMREAD_COLOR)
    if planes is None or planes.shape!=(v-y,u-x,3) or np.any(planes[:,:,2]):raise ValueError('字形图层格式错误')
    m=selection_mask(before.shape,action['selection'])[y:v,x:u]
    if not np.array_equal((planes[:,:,0]>0)|(planes[:,:,1]>0),m):raise ValueError('字形图层超出原蒙版')
    recipe=action.get('ink_transfer_recipe',{})
    if recipe.get('source_exclusion') is not None:
        excluded=exclusion_mask(before.shape,recipe['authorization'],recipe['source_exclusion'])[y:v,x:u]
        if np.any(planes[:,:,:2][excluded]):raise ValueError('字形图层包含 SOURCE 排除像素')
    return planes


def rebase_ink(before,action):
    """Exact two-stage alpha composition on a different background."""
    x,y,u,v=map(int,action['box']);planes=decode_ink_planes(before,action)
    a,h=planes[:,:,:1].astype(np.uint32),planes[:,:,1:2].astype(np.uint32)
    recipe=action['ink_transfer_recipe'];color=np.asarray(recipe['color'],np.uint32);halo=np.asarray(recipe['halo_color'],np.uint32)
    bg=(before[y:v,x:u].astype(np.uint32)*(255-h)+halo*h+127)//255
    patch=((bg*(255-a)+color*a+127)//255).astype(np.uint8)
    out={**action,**patch_action(before,[x,y,u,v],patch,'')};out['kind']='manual_raster';return out


def edit_ink_mask(background,source,action,selection,*,valid,mode):
    """Add or subtract native glyph pixels, within original authorization only.
    The existing glyph plane is unchanged elsewhere; halo is recalculated only
    in the changed stroke neighbourhood. Never infer a legacy alpha plane.
    """
    if 'ink_planes' not in action:raise ValueError('旧版字形没有独立 Alpha，请先重新提取')
    if mode not in ('add','subtract') or source.shape!=background.shape or valid.shape!=background.shape[:2]:raise ValueError('字形编辑参数无效')
    planes=decode_ink_planes(background,action);r=action['ink_transfer_recipe'];x,y,u,v=action['box'];h,w=background.shape[:2]
    auth=selection_mask(background.shape,r['authorization']) & valid.astype(bool)
    excluded=exclusion_mask(background.shape,r['authorization'],r.get('source_exclusion'))
    stroke=selection_mask(background.shape,selection)
    if mode=='add' and np.any(stroke&excluded):raise ValueError('补笔触及 SOURCE 排除区域，请先重新确认排除蒙版')
    if np.any(stroke&~auth):raise ValueError('补笔或减笔超出原文字授权区')
    glyph=np.zeros((h,w),np.uint8);halo=np.zeros_like(glyph);glyph[y:v,x:u]=planes[:,:,0];halo[y:v,x:u]=planes[:,:,1]
    if mode=='add':
        gray=cv2.cvtColor(source,cv2.COLOR_BGR2GRAY).astype(np.float32);lo,hi=r['low'],r['high'];values=np.clip((hi-gray)/(hi-lo) if r['polarity']=='dark' else (gray-lo)/(hi-lo),0,1)
        values=np.rint(values*255*r['opacity']/100).astype(np.uint8);values[values<16]=0;glyph[stroke]=np.maximum(glyph[stroke],values[stroke])
    else:glyph[stroke]=0
    rad=int(r['halo_radius']);kernel=cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(2*rad+1,)*2)
    affected=cv2.dilate(stroke.astype(np.uint8),kernel)>0;affected&=auth
    if rad:
        new=cv2.dilate(glyph,kernel);halo[affected]=new[affected]
    if mode=='subtract':halo[stroke]=0
    glyph[~auth|excluded]=0;halo[~auth|excluded]=0
    if not glyph.any():raise ValueError('减笔后字形为空；请保留至少一个笔画')
    sel=bitmap_selection((glyph>0)|(halo>0));x,y,u,v=sel['box'];data=np.stack([glyph[y:v,x:u],halo[y:v,x:u],np.zeros((v-y,u-x),np.uint8)],axis=-1);ok,png=cv2.imencode('.png',data)
    if not ok:raise ValueError('字形图层编码失败')
    raw=png.tobytes();new={**action,'box':sel['box'],'selection':sel,'ink_planes':{'png':base64.b64encode(raw).decode('ascii'),'sha256':hashlib.sha256(raw).hexdigest()},'ink_diagnostics':{**action['ink_diagnostics'],'selected_pixels':int(((glyph>0)|(halo>0)).sum()),'glyph_pixels':int((glyph>0).sum()),'halo_pixels':int((halo>0).sum()),'last_brush_mode':mode,'last_brush_pixels':int(stroke.sum())}}
    return rebase_ink(background,new)


def suggest_frame_traces(background,action,*,min_length=28,max_width=3,edge_band=14,allow_connected=False):
    """Suggest isolated straight, thin components near the authorization edge.

    Never commits or classifies a component as non-text; long Chinese strokes
    can meet the same geometry. Show exact candidate for human confirmation.
    """
    if not 8<=int(min_length)<=1000 or not 1<=int(max_width)<=12 or not 1<=int(edge_band)<=60:raise ValueError('白框边线参数无效')
    planes=decode_ink_planes(background,action);x,y,u,v=action['box'];auth=selection_mask(background.shape,action['ink_transfer_recipe']['authorization'])
    # Measure actual authorized boundary, including concave hand-drawn masks.
    distance=cv2.distanceTransform(np.pad(auth.astype(np.uint8),1),cv2.DIST_L2,5)[1:-1,1:-1][y:v,x:u]
    binary=(planes[:,:,0]>0).astype(np.uint8);n,labels,stats,_=cv2.connectedComponentsWithStats(binary,8);chosen=np.zeros_like(binary,bool);components=[]
    for j in range(1,n):
        a,b,w,h,area=map(int,stats[j]);long,short=max(w,h),min(w,h)
        if long<int(min_length) or short>int(max_width) or long<8*short or area/(w*h)<.65:continue
        comp=labels==j
        if np.mean(distance[comp]<=int(edge_band))<.85:continue
        chosen|=comp;components.append({'box':[x+a,y+b,x+a+w,y+b+h],'pixels':area})
    if allow_connected:
        # Optional stronger candidate: extract long horizontal/vertical runs
        # close to the true authorization boundary, even if a corner attaches.
        # Refuse short glyph-like strokes and thick regions; preview mandatory.
        ys,xs=np.where(auth);aw=int(xs.max()-xs.min()+1);ah=int(ys.max()-ys.min()+1)
        for axis,extent in ((0,aw),(1,ah)):
            length=max(int(min_length),int(np.ceil(extent*.60)))
            if length>binary.shape[1-axis]:continue
            k=np.ones((1,length) if axis==0 else (length,1),np.uint8)
            runs=cv2.morphologyEx(binary,cv2.MORPH_OPEN,k)&binary
            runs[(distance>int(edge_band))]=0
            nr,lr,sr,_=cv2.connectedComponentsWithStats(runs,8)
            for j in range(1,nr):
                a,b,w,h,area=map(int,sr[j]);long,short=(w,h) if axis==0 else (h,w)
                if long<length or short>int(max_width) or area/(w*h)<.70:continue
                comp=lr==j;chosen|=comp;components.append({'box':[x+a,y+b,x+a+w,y+b+h],'pixels':area,'connected_candidate':True})
    if not chosen.any():raise ValueError('未找到符合条件的边框直线；可继续人工减笔')
    if chosen.sum()==binary.sum():raise ValueError('建议覆盖了全部字形，拒绝')
    mask=np.zeros(auth.shape,bool);mask[y:v,x:u]=chosen
    return bitmap_selection(mask),{'components':components,'pixels':int(mask.sum()),'semantic_certified':False}
