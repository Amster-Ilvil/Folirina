"""Explicit, pair-bound SOURCE non-transfer masks for Direct.

Only verified white-paper selections are accepted by this automatic preflight.
Complex backgrounds stay in the existing manual review route. Original input
files are immutable; the filtered raster is a separate rendering input.
"""
from __future__ import annotations
import hashlib, json, os, tempfile
from pathlib import Path
import cv2
import numpy as np
from .manual_raster import selection_mask, bitmap_selection

SCHEMA = 'folirina.direct_source_exclusion.v1'

def raster_digest(im):
    a=np.ascontiguousarray(im)
    return hashlib.sha256(str((a.shape,a.dtype.str)).encode()+a.tobytes()).hexdigest()

def approval_path(directory, source, target):
    return Path(directory).expanduser()/f'{raster_digest(source)}_{raster_digest(target)}.json'

def _atomic_bytes(path, data):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    fd,tmp=tempfile.mkstemp(prefix='.source-exclusion-',dir=path.parent)
    try:
        with os.fdopen(fd,'wb') as f:f.write(data)
        os.replace(tmp,path)
    finally:
        if os.path.exists(tmp):os.unlink(tmp)

def filter_approved_source(source,target,approval):
    if approval.get('schema')!=SCHEMA or approval.get('confirmed') is not True:
        raise ValueError('SOURCE 排除需要明确人工确认')
    if approval.get('source_sha256')!=raster_digest(source) or approval.get('target_sha256')!=raster_digest(target):
        raise ValueError('SOURCE 排除清单与当前中日原图不匹配')
    if source.ndim!=3 or source.dtype!=np.uint8 or source.shape[2]!=3:
        raise ValueError('SOURCE 图像格式无效')
    mask=selection_mask(source.shape,approval['exclusion']) if approval.get('exclusion') else np.zeros(source.shape[:2],bool)
    protect=selection_mask(source.shape,approval['protected']) if approval.get('protected') else np.zeros_like(mask)
    if mask.any() and not protect.any():raise ValueError('请先标记确认保留的中文字形')
    if np.any(mask&protect):raise ValueError('排除蒙版与保留字形重叠；请重新检查')
    if mask.sum()>min(100000,source.shape[0]*source.shape[1]*.03):raise ValueError('SOURCE 排除区域过大；请分区域人工复核')
    out=source.copy()
    # Require neighboring white paper around each connected component; no generic
    # gray threshold applied to the page, no texture or colour reconstruction.
    if mask.any():
        n,labels,stats,_=cv2.connectedComponentsWithStats(mask.astype(np.uint8),8)
        gray=cv2.cvtColor(source,cv2.COLOR_BGR2GRAY); chroma=np.ptp(source,axis=2)
        for i in range(1,n):
            x,y,w,h,area=map(int,stats[i]);x0=max(0,x-5);y0=max(0,y-5);x1=min(mask.shape[1],x+w+5);y1=min(mask.shape[0],y+h+5)
            sl=np.s_[y0:y1,x0:x1]; comp=labels[sl]==i
            ring=(cv2.dilate(comp.astype(np.uint8),np.ones((9,9),np.uint8))>0)&~mask[sl]&~protect[sl]
            white=(gray[sl]>=240)&(chroma[sl]<=15)
            if ring.sum()<12 or float(white[ring].mean())<.60 or np.any(chroma[sl][comp]>20):
                raise ValueError('排除区不是可验证白底，转人工复核（彩色/复杂背景不自动处理）')
            out[sl][comp]=255
    return out,{'schema':SCHEMA,'status':'applied' if mask.any() else 'confirmed_no_exclusion','source_sha256':approval['source_sha256'],'target_sha256':approval['target_sha256'],'excluded_pixels':int(mask.sum()),'protected_pixels':int(protect.sum()),'changed_pixels':int(np.any(out!=source,axis=2).sum()),'outside_changed':int((np.any(out!=source,axis=2)&~mask).sum()),'protected_changed':int((np.any(out!=source,axis=2)&protect).sum()),'filtered_sha256':raster_digest(out)}

def save_approval(directory,source,target,mask,protect):
    data={'schema':SCHEMA,'confirmed':True,'source_sha256':raster_digest(source),'target_sha256':raster_digest(target),'exclusion':bitmap_selection(mask) if mask.any() else None,'protected':bitmap_selection(protect) if protect.any() else None}
    filter_approved_source(source,target,data) # reject before publishing approval
    path=approval_path(directory,source,target);_atomic_bytes(path,json.dumps(data,ensure_ascii=False,sort_keys=True).encode());return path

def load_approved_source(directory,source,target,page_root):
    path=approval_path(directory,source,target)
    if not path.is_file():raise ValueError('当前页缺少经确认的 SOURCE 排除清单（无水印页也需明确确认）')
    raw=path.read_bytes();out,diag=filter_approved_source(source,target,json.loads(raw))
    diag['approval_sha256']=hashlib.sha256(raw).hexdigest()
    if not diag['excluded_pixels']:return out,None,diag
    filtered=Path(page_root)/'.cache'/('source_excluded_'+diag['filtered_sha256']+'.png')
    ok,buf=cv2.imencode('.png',out)
    if not ok:raise IOError('SOURCE 过滤图编码失败')
    if not filtered.is_file() or not np.array_equal(cv2.imread(str(filtered)),out):_atomic_bytes(filtered,buf.tobytes())
    return out,filtered,diag

def approval_identity(directory,source_path,target_path):
    from .io_utils import read_image
    p=approval_path(directory,read_image(source_path),read_image(target_path))
    return hashlib.sha256(p.read_bytes()).hexdigest() if p.is_file() else 'missing'

def export_review_approval(book,directory,*,confirm_no_exclusion=False):
    """Export only active saved actions, never undone or uncommitted previews.

    Calling UI must obtain explicit approval of the page-wide exclusion decision.
    This is not a whole-page publication approval.
    """
    p=book.pages[book.page_id];from .io_utils import read_image
    source=read_image(book._file(p,'source'));target=read_image(book._file(p,'target'))
    H=np.asarray(p['matrix'],np.float64)
    if H.shape==(2,3):H=np.vstack([H,[0,0,1]])
    if H.shape!=(3,3) or not np.isfinite(H).all() or abs(np.linalg.det(H))<1e-12:raise ValueError('配准矩阵无效')
    entry=book.entry();actions=entry['actions'][:entry['cursor']]
    ex=np.zeros(target.shape[:2],bool);keep=np.zeros_like(ex)
    for action in actions:
        recipe=action.get('hole_recipe') or {}; exc=recipe.get('source_exclusion'); sel=recipe.get('source_selection')
        if exc and sel:
            e=selection_mask(target.shape,exc); k=selection_mask(target.shape,sel)&~e
            if np.any(e&keep) or np.any(k&ex):raise ValueError('不同复核操作的正文和排除区冲突，请先整理')
            ex|=e;keep|=k
    if not ex.any():
        if not confirm_no_exclusion:raise ValueError('本页没有已保存的 SOURCE 排除操作')
        return save_approval(directory,source,target,np.zeros(source.shape[:2],bool),np.zeros(source.shape[:2],bool))
    w,h=source.shape[1],source.shape[0];inv=np.linalg.inv(H)
    def native(m):return cv2.warpPerspective(m.astype(np.uint8)*255,inv,(w,h),flags=cv2.INTER_NEAREST)>0
    protected=cv2.dilate(native(keep).astype(np.uint8),np.ones((3,3),np.uint8))>0
    exclusion=native(ex)&~protected
    if not exclusion.any():raise ValueError('排除区域与中文字形重叠，无法生成安全清单')
    return save_approval(directory,source,target,exclusion,protected)
