"""Human-guided removal of tightly traced lettering on the current canvas.

Only the current canvas is available here; there is no reference raster input.
The full selection is never used as a fill by default. Threshold the neutral rim,
close narrow gaps, fill enclosed dark cores, and constrain expansion to the trace.
"""
import uuid
from copy import deepcopy
import cv2
import numpy as np
from .manual_raster import bitmap_selection, make_action, selection_mask

MODES = ('dark_rim', 'light_ink', 'mixed_rim', 'exact_trace')

def rim_mask(current, selection, *, threshold=152, fringe=2, mode='dark_rim'):
    if current.dtype != np.uint8 or current.ndim!=3 or current.shape[2]!=3:
        raise ValueError('需要 8 位 BGR 底稿')
    if type(threshold) is not int or not 64<=threshold<=245 or type(fringe) is not int or not 0<=fringe<=6:
        raise ValueError('描边识别参数超界')
    if mode not in MODES: raise ValueError('未知清字模式')
    scope=selection_mask(current.shape, selection)
    if mode=='exact_trace':
        # Explicit fallback after confirming the narrow brush footprint. No
        # automatic threshold/fringe expansion (nor donor outside this proof).
        return scope
    yy,xx=np.where(scope)
    x,y,u,v=xx.min(),yy.min(),xx.max()+1,yy.max()+1
    if (v-y)*(u-x)>1_000_000: raise ValueError('请缩小扫字选区')
    s=scope[y:v,x:u]; patch=current[y:v,x:u]
    g=cv2.cvtColor(patch,cv2.COLOR_BGR2GRAY)
    lo=max(0,y-9);hi=min(scope.shape[0],v+9);left=max(0,x-9);right=min(scope.shape[1],u+9)
    sr=scope[lo:hi,left:right]
    ring=(cv2.dilate(sr.astype(np.uint8),np.ones((15,15),np.uint8))>0)&~sr
    context=cv2.cvtColor(current[lo:hi,left:right],cv2.COLOR_BGR2GRAY)
    if ring.sum()<8: raise ValueError('选区外缺少背景采样')
    median=float(np.median(context[ring]))
    if mode=='light_ink':
        # The ceiling is applied to grayscale, not saturation: examples include
        # saturated yellow bubbles and colored ink. Never run on dark art.
        if median<145:
            raise ValueError('选区外不是可靠浅底；请细画，或改用白边模式')
        seed=(g<=min(threshold,median-28))&s
    else:
        seed=(g>=threshold)&(np.ptp(patch,axis=2)<=48)&s
    kernel=cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(3,3))
    # Padding prevents a disconnected arc along the selection boundary from
    # becoming a closed ring merely because it touches a cropped-array edge.
    bw=np.pad(seed.astype(np.uint8)*255,2)
    bw=cv2.morphologyEx(bw,cv2.MORPH_CLOSE,kernel)
    contours,_=cv2.findContours(bw,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
    filled=np.zeros_like(bw)
    if mode=='light_ink':
        # Do not fill white counters in black text; also retain isolated dots.
        filled=bw
    else:
        for c in contours:
            if cv2.contourArea(c)>=2:cv2.drawContours(filled,[c],-1,255,cv2.FILLED)
    local=filled[2:-2,2:-2].copy()
    if fringe:
        local=cv2.dilate(local,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(2*fringe+1,)*2))
    out=np.zeros_like(scope);out[y:v,x:u]=(local!=0)&s
    if not out.any():
        raise ValueError('笔迹内没有找到深色字' if mode=='light_ink' else '笔迹内没有找到亮色描边')
    # Do not silently authorize white edges on scene art. Mixed-outline mode
    # is an explicit opt-in for a narrowly traced, visually inspected mask.
    if mode=='dark_rim' and median>140:
        raise ValueError('选区外不是可靠暗底，请细画、减去背景，或改用其他工具')
    return out

def propose(current, selection, *, threshold=152, fringe=2, fill='texture', mode='dark_rim', exact=None):
    scope=selection_mask(current.shape,selection)
    if exact is None:
        mask=rim_mask(current,selection,threshold=threshold,fringe=fringe,mode=mode)
        exact=bitmap_selection(mask)
    else:
        # Revision uses the recorded exact mask, not a fresh segmentation.
        mask=selection_mask(current.shape,exact)
        if np.any(mask & ~scope):
            raise ValueError('旧蒙版超出原画笔范围')

    if fill=='paper':
        # Nearby pixels outside the *entire* brush authorization are donors.
        # Avoid bleeding surviving ink back into the letter strokes.
        x,y,u,v=map(int,exact['box']);h,w=scope.shape
        l,t,r,b=max(0,x-28),max(0,y-28),min(w,u+28),min(h,v+28)
        area=scope[t:b,l:r].astype(np.uint8)
        near=(cv2.dilate(area,np.ones((25,25),np.uint8))>0)&(area==0)
        donors=current[t:b,l:r][near]
        if len(donors)<24: raise ValueError('纯色取样不足，请缩小选区')
        color=np.median(donors,axis=0)
        consistent=np.max(np.abs(donors.astype(np.float32)-color),axis=1)<=24
        if float(consistent.mean())<.65:
            raise ValueError('周边不是可靠纯色底，请改用 LaMa 或纹理修复')
        color=np.rint(np.median(donors[consistent],axis=0)).astype(np.uint8)
        action=make_action(current,exact,'paint',color=tuple(color))
    elif fill=='smooth':
        action=make_action(current,exact,'ns',radius=4)
    elif fill=='lama':
        action=make_action(current,exact,'lama')
    elif fill=='texture':
        from .manual_exemplar import exemplar_repair
        from .manual_reletter import patch_action
        # Use only unedited patches from this snapshot. Exclude the entire
        # human search trace, not merely pixels eventually judged to be ink.
        fixed,diag=exemplar_repair(current,current,mask,excluded=scope,
                                   patch_radius=4,search_radius=48)
        x,y,u,v=exact['box']
        action=patch_action(current,[x,y,u,v],fixed[y:v,x:u],'')
        action.update(kind='manual_raster',operation='rim_exemplar',selection=exact,
                      opacity=100,repair_id=uuid.uuid4().hex,repair_recipe={'radius':4,'opacity':100,'source_role':'current'},
                      exemplar_diagnostics=diag)
    else: raise ValueError('未知补底类型')
    action['manual_rim']={'threshold':threshold,'fringe':fringe,'scope':deepcopy(selection),
                          'mask_pixels':int(mask.sum()),'context':'current_only','fill':fill,'mode':mode}
    return action
