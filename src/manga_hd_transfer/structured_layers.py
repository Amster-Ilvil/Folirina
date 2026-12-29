"""Read-only, page-local structural evidence. Never grants render authority."""
from __future__ import annotations
from dataclasses import dataclass, field
from pathlib import Path
import math
import base64
import cv2
import numpy as np
from .io_utils import load_json
from .layout_evidence_models import normalize_layout_label
from .review_artifacts import safe_page_artifact_path

LABELS = {'panel':'分格','bubble':'对白框','text':'日文文字','sfx':'效果字',
          'clear':'日文清除范围','repair':'背景修补差异','transfer':'中文迁移范围','source_ink':'源中文字形证据'}
COLORS = {'panel':(145,115,90),'bubble':(255,135,45),'text':(65,65,240),
          'sfx':(205,70,160),'clear':(0,180,245),'repair':(0,125,240),'transfer':(55,170,30),'source_ink':(55,180,190)}

@dataclass
class LayerRegion:
    id: str
    kind: str
    box: tuple[int,int,int,int]
    evidence: str
    confidence: float | None = None
    parent: str | None = None
    polygon: list = field(default_factory=list, repr=False)
    foreground: dict | None = field(default=None, repr=False)
    artifact: str | None = None
    channel: str | None = None

    def record(self):
        return {**{k:v for k,v in vars(self).items() if k != 'foreground'}, 'foreground_mask_available':bool(self.foreground)}

@dataclass
class LayerPage:
    shape: tuple[int,int]
    regions: list[LayerRegion] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    mode: str = ''
    space: str = 'TARGET'

    def manifest(self):
        return {'schema':'folirina-structured-evidence-v1','space':self.space,'shape':list(self.shape),
                'mode':self.mode,'read_only':True,'raster_payloads_embedded':False,'warnings':self.warnings,
                'regions':[r.record() for r in self.regions]}


def _json(path):
    try:
        value=load_json(path)
        return value if isinstance(value,dict) else {}
    except (OSError,ValueError,TypeError): return {}


def _box(value, shape):
    h,w=shape
    try:
        a,b,c,d=map(float,value)
        if not all(map(math.isfinite,(a,b,c,d))): return None
        a,b,c,d=max(0,math.floor(a)),max(0,math.floor(b)),min(w,math.ceil(c)),min(h,math.ceil(d))
        return (a,b,c,d) if a<c and b<d else None
    except (TypeError,ValueError,OverflowError): return None


def _polygon(value,shape):
    if not isinstance(value,list) or len(value)<3: return []
    h,w=shape
    try:
        pts=[(float(x),float(y)) for x,y in value]
        if not all(math.isfinite(x) and math.isfinite(y) for x,y in pts): return []
        return [(max(0,min(w-1,x)),max(0,min(h-1,y))) for x,y in pts]
    except (TypeError,ValueError,OverflowError): return []


def _coverage(child,parent):
    a,b,c,d=child.box; x,y,u,v=parent.box
    return max(0,min(c,u)-max(a,x))*max(0,min(d,v)-max(b,y))/((c-a)*(d-b))


def _link(regions):
    # Approximate container relationships only; ambiguous overlap remains unlinked.
    for child in regions:
        kinds={'bubble':('panel',),'text':('bubble','panel'),'sfx':('bubble','panel')}.get(child.kind,())
        for kind in kinds:
            candidates=sorted(((_coverage(child,p),p.id) for p in regions if p.kind==kind),reverse=True)
            if candidates and candidates[0][0]>=.85:
                if len(candidates)==1 or candidates[0][0]-candidates[1][0]>.10:
                    child.parent=candidates[0][1]
                break


def _read(root,name,flags):
    path=safe_page_artifact_path(root,name)
    if path is None or not path.is_file(): return None
    try: return cv2.imdecode(np.fromfile(path,dtype=np.uint8),flags)
    except (OSError,ValueError,cv2.error): return None


def _artifact_mask(root,name,channel,shape,target=None):
    a=_read(root,name,cv2.IMREAD_UNCHANGED)
    if a is None or a.shape[:2]!=shape: return None
    if channel=='gray' and a.ndim==2: return a>0
    if channel=='alpha' and a.ndim==3 and a.shape[2]==4: return a[:,:,3]>0
    if channel=='hole' and a.ndim==3 and a.shape[2]==4: return a[:,:,3]<250
    if channel=='difference' and target is not None:
        # Direct exports grayscale clean bases losslessly on monochrome pages.
        if a.ndim==2 and target.ndim==3 and target.shape[2]==3:
            a=cv2.cvtColor(a,cv2.COLOR_GRAY2BGR)
        if a.shape==target.shape:return np.any(a!=target,axis=2)
    return None


MR_KINDS=('text','sfx','bubble','panel')


def mr_audit(root):
    """The MR audit when the page's current result came from the MR route."""
    if root is None:return None
    root=Path(root)
    meta=_json(root/'project.json').get('meta')
    if isinstance(meta,dict) and meta:
        audit=meta.get('mr_compat_direct')
        return audit if isinstance(audit,dict) and meta.get('transfer_mode')=='direct_patch' else None
    audit=_json(root/'direct_patch.json').get('diagnostics')
    return audit if isinstance(audit,dict) and audit.get('mode')=='mr_compat_direct' else None


def _mr_regions(audit,side,shape):
    native=audit.get('native')
    row=native.get(side) if isinstance(native,dict) else None
    groups=row.get('groups') if isinstance(row,dict) else None
    regions=[]
    h,w=shape
    for kind,items in zip(MR_KINDS,groups if isinstance(groups,list) else []):
        for i,payload in enumerate(items if isinstance(items,list) else []):
            try:
                ch,cw=map(int,payload['canvas']);x,y,u,v=map(int,payload['box'])
                if ch<=0 or cw<=0:continue
                sx,sy=w/cw,h/ch
                box=_box((x*sx,y*sy,u*sx,v*sy),shape)
                if box is None:continue
                crop=_foreground_crop(payload)
            except (KeyError,TypeError,ValueError,OverflowError,cv2.error):continue
            polygon=[];foreground=payload
            if kind in ('panel','bubble'):
                # Containers are outlines so the lettering inside stays readable.
                contours,_=cv2.findContours((crop>0).astype(np.uint8),cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
                if contours:
                    c=max(contours,key=cv2.contourArea)
                    c=cv2.approxPolyDP(c,1.5,True).reshape(-1,2)
                    polygon=_polygon([((px+x)*sx,(py+y)*sy) for px,py in c.tolist()],shape)
                foreground=None
            regions.append(LayerRegion(f'{kind}-{i:04d}',kind,box,'MR 检测 · '+('实例轮廓' if foreground is None else '实例蒙版'),polygon=polygon,foreground=foreground))
    _link(regions)
    return regions


def load_mr_donor_layers(root,target):
    """MR donor detections live on the aligned donor, in TARGET coordinates."""
    audit=mr_audit(root)
    if audit is None:return None
    donor=_read(Path(root),'mr_aligned_donor.png',cv2.IMREAD_COLOR)
    if donor is None or donor.shape!=target.shape:return None
    page=LayerPage(target.shape[:2],space='TARGET',mode='mr_compat_direct')
    page.regions=_mr_regions(audit,'donor',page.shape)
    return donor,page


def load_layers(root: Path | None,target: np.ndarray, *, role='target') -> LayerPage:
    if role not in ('source','target'): raise ValueError('Invalid role')
    shape=target.shape[:2]; page=LayerPage(shape,space=role.upper())
    if root is None:
        page.warnings.append('尚无页面工作区；未运行检测。'); return page
    root=Path(root)
    saved_target=_read(root,role+'_original.png',cv2.IMREAD_COLOR)
    if saved_target is not None and (saved_target.shape!=target.shape or not np.array_equal(saved_target,target)):
        page.warnings.append(f'当前 {role.upper()} 与工作区保存原图不同，已拒绝显示旧检测或像素层。'); return page
    del saved_target
    mr=mr_audit(root) if role=='target' else None
    payload=_json(root/'.cache'/f'layout_{role}.json').get('payload')
    diagnostics=payload.get('diagnostics') if isinstance(payload,dict) else None
    if mr is not None:
        page.regions=_mr_regions(mr,'base',shape)
        page.warnings.append('MR 模式检测结果；容器关系按边框覆盖推断，不构成清除授权。' if page.regions else 'MR 结果没有保存检测区域；重新处理本页后可查看。')
    elif not isinstance(payload,dict) or not payload.get('available'):
        page.warnings.append(f'无可用 Koharu {role.upper()} 检测缓存；不自动重跑。')
    elif not isinstance(diagnostics,dict) or diagnostics.get('shape') != list(shape):
        page.warnings.append(f'检测缓存尺寸与 {role.upper()} 不一致，已忽略。')
    elif payload.get('backend','koharu_layout') != 'koharu_layout':
        page.warnings.append('本页缓存并非 Koharu Layout，已忽略。')
    else:
        items=payload.get('items')
        for i,row in enumerate(items if isinstance(items,list) else []):
            if not isinstance(row,dict): continue
            kind=normalize_layout_label(row.get('label'))
            if kind not in ('panel','bubble','text','sfx'): continue
            box=_box(row.get('box'),shape)
            if box is None: continue
            polygon=_polygon(row.get('polygon'),shape)
            meta=row.get('meta') if isinstance(row.get('meta'),dict) else {}
            fg=meta.get('foreground_mask')
            if not isinstance(fg,dict): fg=None
            try:
                conf=float(row.get('confidence')); conf=conf if math.isfinite(conf) and 0<=conf<=1 else None
            except (ValueError,TypeError): conf=None
            detail='Koharu 缓存 · '+('字形蒙版（如损坏则显示轮廓）' if fg else '检测轮廓 / 边框')
            page.regions.append(LayerRegion(f'{kind}-{i:04d}',kind,box,detail,conf,polygon=polygon,foreground=fg))
        _link(page.regions)
        page.warnings.append('容器关系按边框覆盖推断；缓存尺寸已核对，但未重新验证模型配置和检测签名；不构成清除授权。')
    if role=='source': return page
    project=_json(root/'project.json'); meta=project.get('meta') or {}; page.mode=str(meta.get('transfer_mode') or '') if isinstance(meta,dict) else ''
    # Only inspect mode-owned artifacts; avoid showing previous mode's pixels.
    specs=[]
    if page.mode in ('direct_patch','mask_replace','hybrid','reletter','aligned_overlay_reveal','transparent_bubble_reveal','mtu_replace'):
        specs.append(('clear','mtu_erase_mask.png' if page.mode=='mtu_replace' else 'target_clear_mask.png','gray','自动清除蒙版；非修补成品'))
    if page.mode in ('direct_patch','mask_replace','hybrid','reletter'):
        specs.append(('transfer','chinese_transfer_layer.png','alpha','迁移 Alpha；可能包含整块背景'))
        if page.mode=='direct_patch':specs.append(('source_ink','source_ink_layer.png','alpha','已保存 SOURCE 字形证据；不等于最终迁移像素'))
        specs.append(('repair','target_clean_base.png' if page.mode=='direct_patch' else 'inpainted.png','difference','已保存清洁底图与 TARGET 的像素差异；非当前人工编辑'))
    elif page.mode=='aligned_overlay_reveal':
        specs.append(('transfer','aligned_overlay_reveal_source_ink.png','gray','已保存 SOURCE 字形范围'))
    elif page.mode=='transparent_bubble_reveal':
        specs.append(('transfer','jp_layer_rgba.png','hole','日文层透明孔；不是独立中文字形'))
    elif page.mode=='mtu_replace':
        specs.append(('repair','mtu_inpainted.png','difference','MTU 清洁底图差异'))
    if mr is not None:
        page.mode='mr_compat_direct'
        specs=[('transfer','mr_binary_mask.png','gray','MR 替换蒙版；蒙版内像素来自对齐后的中文页'),
               ('source_ink','mr_text_mask.png','gray','MR 识别到的文字变化范围')]
    for kind,name,channel,description in specs:
        mask=_artifact_mask(root,name,channel,shape,target)
        if mask is None: continue
        x,y,w,h=cv2.boundingRect(mask.astype(np.uint8))
        if w and h:
            page.regions.append(LayerRegion(f'{kind}-{name}',kind,(x,y,x+w,y+h),description,artifact=name,channel=channel))
    if not any(r.artifact for r in page.regions): page.warnings.append('没有可用的当前模式像素层；不从最终图反推字形或修补。')
    return page


def _foreground_crop(payload):
    h,w=map(int,payload['canvas']);x,y,u,v=map(int,payload['box'])
    if not (0<h and 0<w and 0<=x<u<=w and 0<=y<v<=h and (u-x)*(v-y)<=16777216):
        raise ValueError('Invalid foreground crop')
    raw=base64.b64decode(payload['png'],validate=True)
    # Verify PNG header dimensions before decoding.
    if len(raw)<24 or raw[:8]!=b'\x89PNG\r\n\x1a\n' or int.from_bytes(raw[16:20],'big')!=u-x or int.from_bytes(raw[20:24],'big')!=v-y:
        raise ValueError('Invalid foreground PNG')
    crop=cv2.imdecode(np.frombuffer(raw,np.uint8),cv2.IMREAD_GRAYSCALE)
    if crop is None or crop.shape!=(v-y,u-x):raise ValueError('Invalid foreground PNG shape')
    return crop


def _foreground_preview(payload,size):
    """Decode the cropped PNG and map only its pixels onto the preview grid."""
    crop=_foreground_crop(payload)
    h,w=map(int,payload['canvas']);x,y,u,v=map(int,payload['box'])
    dw,dh=size
    xs=np.arange(dw,dtype=np.int64)*w//dw;ys=np.arange(dh,dtype=np.int64)*h//dh
    ix=np.flatnonzero((xs>=x)&(xs<u));iy=np.flatnonzero((ys>=y)&(ys<v))
    result=np.zeros((dh,dw),bool)
    result[np.ix_(iy,ix)]=crop[np.ix_(ys[iy]-y,xs[ix]-x)]>0
    return result


def preview(target,root,page,enabled,selected=None,max_side=1600):
    h,w=page.shape; scale=min(1.,max_side/max(h,w)); size=(max(1,round(w*scale)),max(1,round(h*scale)))
    out=cv2.resize(target,size,interpolation=cv2.INTER_AREA) if scale<1 else target.copy()
    for r in page.regions:
        if r.kind not in enabled or (selected and r.id!=selected): continue
        color=COLORS[r.kind]; mask=None; m=None
        if r.artifact:
            mask=_artifact_mask(root,r.artifact,r.channel,page.shape,target)
        elif r.foreground:
            try: m=_foreground_preview(r.foreground,size)
            except (ValueError,TypeError,KeyError,OverflowError,cv2.error): pass
        if mask is not None:
            m=cv2.resize(mask.astype(np.uint8),size,interpolation=cv2.INTER_NEAREST)>0
        if m is not None:
            out[m]=(out[m].astype(np.float32)*.55+np.array(color)*.45).astype(np.uint8)
        elif r.polygon:
            pts=np.rint(np.asarray(r.polygon)*[size[0]/w,size[1]/h]).astype(np.int32)
            cv2.polylines(out,[pts],True,color,2,cv2.LINE_AA)
        else:
            x,y,u,v=r.box; cv2.rectangle(out,(round(x*size[0]/w),round(y*size[1]/h)),(round((u-1)*size[0]/w),round((v-1)*size[1]/h)),color,2)
    return out
