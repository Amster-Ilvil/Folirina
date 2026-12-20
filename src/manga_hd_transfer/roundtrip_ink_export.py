"""Extract aligned lettering, without writing a page composite or importing donor paper."""
from pathlib import Path
import hashlib

import json

import cv2 as cv
import numpy as np

from .roundtrip_composite import read, mask_for
from .roundtrip_geometry import validate
from .roundtrip_native_texture import _glyphs, _expand
from .roundtrip_seam import verified_return
from .roundtrip_service import save_document, save_png, sha, workspace_path, workspace_sidecar
from .roundtrip_whole_area import verify_export

_PAIR = {'imported_project','workspace_cache','reverified_project_pair'}


def _dark_or_light(src, translated, old, new, style):
    """Return a monochrome matte only with witnesses for both editions."""
    if min(old.sum(),new.sum()) < 120:
        raise ValueError('文字选区过小')
    ga,gb=(cv.cvtColor(x,cv.COLOR_RGB2GRAY) for x in (src,translated))
    neutral=lambda a,m: np.mean(np.ptp(a,axis=2)[m]>22)<.025
    if not neutral(src,old) or not neutral(translated,new):
        raise ValueError('彩色或混合图像，请单独复核字色和描边')
    sa,sb=ga[old],gb[new]
    if style in ('color','outlined'):
        raise ValueError('彩字或白描边尚未自动提取')
    if style!='white' and all(np.percentile(v,55)>=211 and np.mean(v<145)<.35 for v in (sa,sb)):
        polarity='dark_on_light'; color=24
    elif style!='plain' and all(np.percentile(v,45)<=112 and np.mean(v>145)<.33 for v in (sa,sb)):
        polarity='light_on_dark'; color=245
        ga,gb=255-ga,255-gb
    else:
        raise ValueError('底纹与字的明暗难以可靠分离')
    a,_,_,_= _glyphs(ga,old)
    b,soft,gap,paper= _glyphs(gb,new)
    if not all(14<=m.sum()<=.33*p.sum() for m,p in ((a,old),(b,new))):
        raise ValueError('没找到完整笔画或取字范围过大')
    # A long frame / art stroke at the scope edge is not a letter. Test both
    # editions independently; do not rely on a bounding box or global IoU.
    for core,scope in ((a,old),(b,new)):
        edge=scope&~(cv.erode(scope.astype(np.uint8),np.ones((3,3),np.uint8),borderType=cv.BORDER_CONSTANT,borderValue=0)>0)
        if (core&edge).sum()>max(3,.012*core.sum()):
            raise ValueError('笔画碰到取字框边缘，请扩大或细画范围')
        _,_,stats,_=cv.connectedComponentsWithStats(core.astype(np.uint8))
        if any((w>=.72*core.shape[1] and w>=5*h) or (h>=.72*core.shape[0] and h>=5*w)
               for _,_,w,h,_ in stats[1:]):
            raise ValueError('疑似边框或跨区画线，请复核')
    # Require evidence of both missing old ink and added donor ink; never
    # claim an unchanged SFX/drawing is a translated layer.
    if min((a&~_expand(b,3)).sum(),(b&~_expand(a,3)).sum())<max(12,.06*min(a.sum(),b.sum())):
        raise ValueError('两版笔画过于相近，未确认有译字')
    guard=(a&b)
    _,labels,stats,_=cv.connectedComponentsWithStats(b.astype(np.uint8))
    # Weak fragments at the outer rim are not reliable punctuation. Only
    # suppress tiny isolated components separated from every other glyph.
    rim=new&~(cv.erode(new.astype(np.uint8),np.ones((11,11),np.uint8),borderType=cv.BORDER_CONSTANT,borderValue=0)>0)
    # Large near-unchanged components are often art inside an oversized box.
    drafted=np.isin(labels,[i for i,row in enumerate(stats[1:],1) if row[4]>14])
    for i,(x,y,w,h,area) in enumerate(stats[1:],1):
        clip=np.s_[y:y+h,x:x+w]
        part=labels[clip]==i
        if area<=14 and (part&rim[clip]).any():
            near=np.s_[max(0,y-10):y+h+10,max(0,x-10):x+w+10]
            if not drafted[near].any():
                comp=labels==i
                keep=_expand(b&~comp,5)
                soft&=~_expand(comp,5)|keep
                b&=~comp
                continue
        if area>=28:
            if np.count_nonzero(part&guard[clip])>=.84*area:
                raise ValueError('取字框混有疑似原画线条或未译文字')
    alpha=np.where(soft,np.clip((gap-10)/np.maximum(32,paper-34),0,1),0).astype(np.float32)
    solid=b&(gb<=100)
    alpha[solid]=np.maximum(alpha[solid],np.clip((226-gb[solid].astype(np.float32))/200,0,1))
    return np.uint8(np.rint(255*alpha)),color,polarity


def _hash_text(obj):
    return hashlib.sha256(json.dumps(obj,ensure_ascii=False,sort_keys=True,separators=(',',':')).encode()).hexdigest()


def extract_page(src, donor, registered, meta, edits, root, *, stopped=lambda:False):
    """Reuse verified same-page alignment, log each region, and never approve it."""
    src,donor,root=map(Path,(src,donor,root))
    ap=Path(registered['path'])
    hashes=(meta['source_sha256'],registered['return_sha256'],registered['aligned_sha256'])
    def check():
        if (sha(src),sha(donor),sha(ap))!=hashes:
            raise ValueError('输入或配准预览已变更，请重新配准。')
    check()
    original,aligned=read(src),read(ap)
    h,w=original.shape[:2]
    if original.shape!=aligned.shape or (w,h)!=(meta['width'],meta['height']):
        raise ValueError('配准画布与原图尺寸不一致。')
    metrics=registered.get('metrics',{})
    paired=metrics.get('origin') in _PAIR
    proof=None
    if not paired:
        if not verified_return(metrics):raise ValueError('回传图尚未通过几何验证。')
        exp=workspace_path(root,Path('01_透明导出')/(src.stem+'.png'))
        manifest=workspace_path(root,Path('01_透明导出')/(src.stem+'.json'))
        coverage,*digests=verify_export(original,meta,exp,manifest)
        proof=(exp,manifest,digests)
    else:coverage=None
    valid={r['id']:r for r in meta['regions']}
    if len({r['id'] for r in edits})!=len(edits):raise ValueError('重复的复核框标识。')
    rgba=np.zeros((h,w,4),np.uint8)
    reports=[]; prepared=[]
    for row in edits:
        if stopped():return None
        key=row['id']
        info=dict(id=key,label=row.get('label','text'))
        if row.get('no_paste') or row.get('auto_covered'):
            reports.append(dict(info,status='skipped',reason='标记为无需替换或重复'))
            continue
        try:
            if key not in valid or valid[key].get('focus_review'):
                raise ValueError('未经核验的候选区或超大框')
            # Restrict masks to the local bounding window; no allocation or
            # morphology proportional to whole-page size per OCR box.
            a,b=[validate(row[k],w,h) for k in ('clear','donor')]
            style=row.get('ink_style','auto')
            if row.get('label')=='sfx' and style not in ('plain','white'):
                raise ValueError('拟声字可能有白描边或与画线相连，请细画后复核取字')
            if row.get('kind')=='color_ink':
                raise ValueError('彩字或白描边尚未自动提取')
            from .roundtrip_geometry import bounds
            z,u=bounds(a),bounds(b)
            grow=(12 if coverage is not None and valid[key].get('export_kind')=='koharu_bubble'
                  and a==b==valid[key].get('shape',valid[key].get('bbox_xyxy'))
                  and not isinstance(a[0],(tuple,list)) else 0)
            x,y,r,t=max(0,min(z[0],u[0])-grow),max(0,min(z[1],u[1])-grow),min(w,max(z[2],u[2])+grow),min(h,max(z[3],u[3])+grow)
            if (r-x)*(t-y)>150000:raise ValueError('画框过大，请缩到单个文字组')
            sl=np.s_[y:t,x:r]
            def local(p):
                if isinstance(p[0],(list,tuple)):return [[xx-x,yy-y] for xx,yy in p]
                return [p[0]-x,p[1]-y,p[2]-x,p[3]-y]
            o,n=[mask_for((t-y,r-x),local(shape))>0 for shape in (a,b)]
            if coverage is not None:
                if np.any(n&~coverage[sl]):raise ValueError('取字框超出原透明导出范围')
                o&=coverage[sl]
            if not paired and any(
                max(x,k[0])<min(r,k[2]) and max(y,k[1])<min(t,k[3])
                for k in metrics.get('spill_boxes',[]) if isinstance(k,(list,tuple)) and len(k)==4
            ):
                raise ValueError('相邻处有回传越界内容，请复核')
            try:
                matte,color,polarity=_dark_or_light(original[sl],aligned[sl],o,n,style)
            except ValueError as exc:
                if not grow or '碰到取字框边缘' not in str(exc):raise
                o=_expand(o,2*grow+1)&coverage[sl]
                n=_expand(n,2*grow+1)&coverage[sl]
                matte,color,polarity=_dark_or_light(original[sl],aligned[sl],o,n,style)
            if np.any((matte>0)&~n):raise RuntimeError('透明层超出取字范围。')
            prepared.append((len(reports),sl,matte,color))
            reports.append(dict(info,status='extracted',polarity=polarity,ink_pixels=int((matte>0).sum())))
        except ValueError as exc:
            reports.append(dict(info,status='review',reason=str(exc)))
    # Reject both sides of a conflicting extraction; queue order does not
    # decide which set of pixels wins. The same bubble may use separate rows
    # if their actual extracted alpha supports are disjoint.
    occupancy=np.zeros((h,w),np.uint16)
    for _,sl,matte,_ in prepared:occupancy[sl]+=(matte>0)
    for idx,sl,matte,color in prepared:
        hit=matte>0
        if np.any(hit&(occupancy[sl]>1)):
            reports[idx].update(status='review',reason='与另一文字层重叠，请调整或合组')
            reports[idx].pop('ink_pixels',None)
            continue
        pixels=rgba[sl]
        pixels[hit,:3]=color
        pixels[hit,3]=matte[hit]
    if stopped():return None
    check()
    if proof and [sha(p) for p in proof[:2]]!=proof[2]:
        raise ValueError('原导出文件已变化，未写入字层。')
    version=_hash_text([list(hashes),edits,proof[2] if proof else None,'ink-preview-v2'])[:16]
    png=workspace_path(root,Path('06_透明字层')/f'{src.stem}-{version}.png')
    doc=workspace_sidecar(root,png)
    stats={k:sum(r['status']==k for r in reports) for k in ('extracted','review','skipped')}
    if (rgba[:,:,3]>0).sum()!=sum(r.get('ink_pixels',0) for r in reports):
        raise RuntimeError('字层统计与透明图不一致。')
    data=dict(mode='paired' if paired else 'return',width=w,height=h,stats=stats,regions=reports,
              source_sha256=hashes[0],return_sha256=hashes[1],aligned_sha256=hashes[2])
    if stats['extracted']:
        save_png(png,rgba)
        data['output_sha256']=sha(png)
    save_document(doc,data)
    return dict(ink_preview=png if stats['extracted'] else None,ink_receipt=doc,ink_stats=stats,
                ink_report={r['id']:r for r in reports},ink_signature=preview_signature(registered,edits))


def preview_signature(reg,edits):
    return _hash_text([reg.get('return_sha256'),reg.get('aligned_sha256'),edits])
