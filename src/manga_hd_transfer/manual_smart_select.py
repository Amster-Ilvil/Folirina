"""Explicit, bounded smart selection for human review. No automatic edit.

Native target coordinates. Colour/foreground hints are candidates, not OCR or
language detection; the operator must inspect the result before applying it.
"""
from __future__ import annotations
import cv2
import numpy as np
from .manual_raster import selection_mask, bitmap_selection


def snap_selection(image, authorization, *, mode='dark', threshold=120,
                   grow=2, min_area=3, sample=None, support=None, valid=None,
                   close=0, fill_holes=0):
    if image.dtype!=np.uint8 or image.ndim!=3 or image.shape[2]!=3:
        raise ValueError('选区需要原尺寸 BGR 图像')
    if any(type(v) is not int for v in (threshold,grow,min_area)):
        raise ValueError(
            f'吸附参数必须是整数，收到 threshold={threshold!r} grow={grow!r} min_area={min_area!r}')
    if not 0<=threshold<=255 or not 0<=grow<=12 or not 1<=min_area<=1000:
        raise ValueError('吸附参数超界')
    if type(close) is not int or not 0<=close<=12 or type(fill_holes) is not int or not 0<=fill_holes<=4096:
        raise ValueError('闭合/填孔参数超界')
    permitted=selection_mask(image.shape,authorization)
    if valid is not None:
        if valid.shape!=permitted.shape: raise ValueError('有效配准区域尺寸不一致')
        permitted &= np.asarray(valid,dtype=bool)
    ys,xs=np.where(permitted)
    if not len(xs): raise ValueError('无有效授权区域')
    x,y,u,v=int(xs.min()),int(ys.min()),int(xs.max()+1),int(ys.max()+1)
    if (u-x)*(v-y)>1_000_000: raise ValueError('请缩小授权范围（最大100万像素）')
    local=image[y:v,x:u]; bound=permitted[y:v,x:u]; gray=cv2.cvtColor(local,cv2.COLOR_BGR2GRAY)
    if mode=='dark': candidate=gray<=threshold
    elif mode=='light': candidate=gray>=threshold
    elif mode=='sample':
        if sample is None or len(sample)!=2: raise ValueError('请先 Alt+点击选取目标颜色')
        sx,sy=map(int,sample)
        if not 0<=sx<image.shape[1] or not 0<=sy<image.shape[0]: raise ValueError('取样超界')
        lab=cv2.cvtColor(local,cv2.COLOR_BGR2LAB).astype(np.int32)
        value=cv2.cvtColor(image[sy:sy+1,sx:sx+1],cv2.COLOR_BGR2LAB).astype(np.int32)[0,0]
        candidate=np.sum((lab-value)**2,axis=2)<=int(threshold)**2
    elif mode=='foreground': candidate=np.ones(bound.shape,bool)
    else: raise ValueError('未知吸附类型')
    if support is not None:
        if support.shape!=permitted.shape: raise ValueError('前景蒙版尺寸不一致')
        candidate &= np.asarray(support[y:v,x:u],dtype=bool)
    elif mode=='foreground': raise ValueError('此参考图没有真实模型前景蒙版')
    candidate &= bound
    n,labels,stats,_=cv2.connectedComponentsWithStats(candidate.astype(np.uint8),8)
    keep=stats[:,cv2.CC_STAT_AREA]>=int(min_area); keep[0]=False
    candidate=keep[labels]
    if grow:
        kernel=cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(2*int(grow)+1,)*2)
        candidate=cv2.dilate(candidate.astype(np.uint8),kernel)>0
    candidate &= bound
    # Fill only genuinely enclosed background components. Padding makes the
    # crop boundary exterior, and excluded authorization pixels remain protected.
    initial=int(candidate.sum())
    if close:
        kernel=cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(2*close+1,)*2)
        closed=cv2.morphologyEx(candidate.astype(np.uint8),cv2.MORPH_CLOSE,kernel)>0
        candidate |= closed & bound
    if fill_holes:
        inverse=np.pad(~candidate,1,constant_values=True).astype(np.uint8)
        _,labels,stats,_=cv2.connectedComponentsWithStats(inverse,4)
        keep=(stats[:,cv2.CC_STAT_AREA]<=fill_holes);keep[0]=False;keep[labels[0,0]]=False
        # Do not fill components crossing a subtractive/manual protection area.
        forbidden=np.unique(labels[1:-1,1:-1][~bound]);keep[forbidden]=False
        candidate |= keep[labels[1:-1,1:-1]] & bound
    candidate &= bound
    result=np.zeros(permitted.shape,bool);result[y:v,x:u]=candidate
    if not result.any():raise ValueError('没有吸附到像素，请调整阈值或范围')
    return bitmap_selection(result), {'authorized_pixels':int(permitted.sum()),'selected_pixels':int(result.sum()),
           'components':int(keep.sum()),'fraction':float(result.sum()/permitted.sum()),'mode':mode,
           'model_constrained':support is not None,'grow':int(grow),'threshold':int(threshold),
           'close':close,'fill_holes':fill_holes,'added_closure_pixels':int(candidate.sum())-initial}


def review_foreground(book,role):
    """Optional manifest-bound native-coordinate real model foreground, never bbox fallback."""
    entry=book.pages[book.page_id].get('foregrounds',{}).get(role)
    if entry is None: return None
    from .quick_review import digest
    path=(book.root/entry['path']).resolve()
    if not path.is_relative_to(book.root) or digest(path)!=entry['sha256']:
        raise ValueError('模型前景校验失败')
    mask=cv2.imdecode(np.fromfile(path,dtype=np.uint8),cv2.IMREAD_GRAYSCALE)
    if mask is None or mask.shape!=book.valid.shape or not np.isin(mask,[0,255]).all():
        raise ValueError('模型前景格式错误')
    return mask>0


def residual_proxy(before, after, source, target, authorization, *, valid=None):
    """Only count bidirectional ink-difference evidence. No semantic approval."""
    if any(a.shape!=before.shape for a in (after,source,target)): raise ValueError('图片尺寸不一致')
    m=selection_mask(before.shape,authorization)
    if valid is not None:
        if valid.shape!=m.shape: raise ValueError('有效配准区域尺寸不一致')
        m &= valid.astype(bool)
    b,a,s,t=(cv2.cvtColor(x,cv2.COLOR_BGR2GRAY).astype(np.int16) for x in (before,after,source,target))
    # Strongly distinct dark/bright evidence; mixed or subtle colour is inconclusive.
    source_ink=m & (s<=100)&(t>=205)
    target_ink=m & (t<=100)&(s>=205)
    def count(img):
        return {'source_dark_missing':int((source_ink & (img>160)).sum()),
                'target_dark_remaining':int((target_ink & (img<150)).sum())}
    return {'source_dark_evidence':int(source_ink.sum()), 'target_dark_evidence':int(target_ink.sum()),
            'before':count(b),'after':count(a), 'outside_changed':int((np.any(before!=after,axis=2)&~m).sum()),
            'semantic_certified':False,'kind':'strong_dark_ink_proxy_only'}


def residual_selection(current, target, authorization, *, target_support, source_support,
                       valid, polarity='both', tolerance=28, grow=2, min_area=3,
                       close=0, fill_holes=0, support_grow=5, protect_grow=3, extra_protection=None):
    """Conservative *candidate* for a second cleanup pass, never an OCR verdict.

    Search for remaining master-like dark ink / bright outlines only near real
    target foreground. Exclude source foreground (including halo protection)
    before morphology and again at the end. All bounds are native pixels.
    """
    if current.shape != target.shape or current.dtype != np.uint8 or target.dtype != np.uint8 or current.ndim != 3 or current.shape[2] != 3:
        raise ValueError('残字检查需要同尺寸原图与当前成品')
    if polarity not in ('dark','light','both') or type(tolerance) is not int or not 0<=tolerance<=80:
        raise ValueError('残字极性或色差阈值无效')
    if any(type(x) is not int or not 0<=x<=12 for x in (support_grow,protect_grow)):
        raise ValueError('前景补边或中文保护超界')
    shape=current.shape[:2]
    for a in (target_support,source_support,valid):
        if not isinstance(a,np.ndarray) or a.shape!=shape:raise ValueError('需要真实中日双侧前景及有效配准范围')
    def expand(a,r):
        a=np.asarray(a,dtype=bool)
        return cv2.dilate(a.astype(np.uint8),cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(2*r+1,)*2))>0 if r else a.copy()
    auth=selection_mask(shape,authorization)
    protected=source_support.astype(bool).copy()
    if extra_protection is not None:
        if not isinstance(extra_protection,np.ndarray) or extra_protection.shape!=shape:raise ValueError('手动文字保护尺寸不一致')
        protected |= extra_protection.astype(bool)
    permitted=auth & valid.astype(bool) & ~expand(protected,protect_grow)
    if not permitted.any():raise ValueError('中文保护后没有可处理区域')
    region=expand(target_support,support_grow)&permitted
    t=cv2.cvtColor(target,cv2.COLOR_BGR2GRAY);c=cv2.cvtColor(current,cv2.COLOR_BGR2GRAY)
    match=np.max(np.abs(current.astype(np.int16)-target.astype(np.int16)),axis=2)<=tolerance
    dark=target_support.astype(bool)&(t<=110)&(c<=145);light=(t>=215)&(c>=195)
    seed=region & match & (dark if polarity=='dark' else light if polarity=='light' else dark|light)
    if not seed.any():raise ValueError('没有符合阈值的疑似旧字像素；不代表无残字')
    selection,diag=snap_selection(current,bitmap_selection(permitted),mode='foreground',support=seed,grow=grow,min_area=min_area,close=close,fill_holes=fill_holes)
    m=selection_mask(shape,selection)
    assert not np.any(m&~permitted)
    diag.update(authorized_pixels=int(auth.sum()),fraction=float(m.sum()/auth.sum()),protected_pixels=int((auth&~permitted).sum()),seed_pixels=int(seed.sum()),polarity=polarity,tolerance=tolerance,semantic_certified=False)
    return selection,diag


def review_ink_protection(book):
    """Protect applied source-ink masks and active editable text glyphs.

    Historical source-ink masks are deliberately conservative; users can switch
    to ordinary hand selection if intentionally replacing one of those areas.
    """
    from .manual_layer_revision import visible_layers,layer_rgba
    mask=np.zeros(book.valid.shape,bool)
    e=book.entry()
    for action in e['actions'][:e['cursor']]:
        if action.get('operation')=='source_ink':mask |= book._action_mask(action)
    for _,action in visible_layers(book):
        x,y,u,v=map(int,action['box']);mask[y:v,x:u] |= layer_rgba(action)[:,:,3]>0
    return mask
