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
from .roundtrip_registration import LAYERED_RETURN
from .roundtrip_service import save_document, save_png, sha, workspace_path, workspace_sidecar
from .roundtrip_whole_area import verify_export

_PAIR = {'imported_project','workspace_cache','reverified_project_pair'}
INK_PREVIEW_VERSION = 'ink-preview-v8'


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


def _extract_full_sheet(src, donor, registered, meta, edits, root, imported, *, stopped):
    """Same canonical page-wide lettering extraction as direct repaste.

    The existing verified inputs and review manifest remain mandatory, but
    detector stencils are not clipping masks and same-name white inputs are
    deliberately supported by the direct workflow.
    """
    from .roundtrip_clean_preview import _fingerprints,_full_sheet_donor
    from .roundtrip_full_sheet import prepare
    from . import roundtrip_translation_brush as brush
    original,_,_,files=_fingerprints(src,donor,registered,meta,root,allow_donor_only=True)
    files.update({imported['path']:imported['sha256'],imported['marker']:imported['marker_sha256']})
    h,w=original.shape[:2]
    record_path=workspace_path(root,Path('复核记录')/f'{src.stem}.json')
    if record_path.is_file():files[record_path]=sha(record_path)
    payload=brush.read_record(root,src,registered,w,h)
    if stopped():return None
    pre=prepare(read(imported['path']),_full_sheet_donor(registered),meta['regions'],edits,source=original)
    brush.apply(pre,payload)
    alpha=np.rint(pre['direct_alpha']*255).astype(np.uint8)
    rgba=np.dstack((pre['direct_rgb'],alpha))
    owners=pre['direct_outline_owners'];allocation=pre['direct_outline_allocation']
    reports=[]
    for key in dict.fromkeys([r['id'] for r in edits]+list(pre['direct_ids'])):
        n=int(np.count_nonzero((owners==allocation.get(key,-1))&(alpha>0)))
        reports.append(dict(id=key,status='extracted' if n else 'skipped',ink_pixels=n))
    if stopped():return None
    if any(not p.is_file() or sha(p)!=digest for p,digest in files.items()):
        raise ValueError('原图、清底、回传或复核已变化，未写入字层。')
    stats={k:sum(r['status']==k for r in reports) for k in ('extracted','review','skipped')}
    version=_hash_text([list(files.values()),edits,payload,INK_PREVIEW_VERSION,'full-sheet'])[:16]
    png=workspace_path(root,Path('06_透明字层')/f'{src.stem}-{version}.png')
    doc=workspace_sidecar(root,png)
    data=dict(mode='full_sheet_return',width=w,height=h,stats=stats,regions=reports,
              ink_pixels=int(np.count_nonzero(alpha)),source_sha256=meta['source_sha256'],
              return_sha256=registered['return_sha256'],aligned_sha256=registered['aligned_sha256'])
    if not data['ink_pixels']:raise ValueError('当前译图未提取到译字。')
    save_png(png,rgba);data['output_sha256']=sha(png);save_document(doc,data)
    return dict(ink_preview=png,ink_receipt=doc,ink_stats=stats,
                ink_report={r['id']:r for r in reports},ink_signature=preview_signature(registered,edits))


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
    from .roundtrip_registration import white_return_for_paste
    from .roundtrip_imported_clean import load as load_imported
    if not paired and white_return_for_paste(metrics):
        imported=load_imported(src,root)
        if imported:return _extract_full_sheet(src,donor,registered,meta,edits,root,imported,stopped=stopped)
    proof=None
    white_proof=False
    if not paired:
        # Reuse the white-layer registration proof already accepted by the
        # compositor. An unverified, resized same-name preview is distinct.
        white_proof=(metrics.get('origin')==LAYERED_RETURN and bool(metrics.get('proof')))
        if not (verified_return(metrics) or white_proof):
            raise ValueError('回传图尚未通过几何验证。')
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
            use_white=white_proof and valid[key].get('export_kind') in ('koharu_bubble','tight_sfx')
            if use_white and row.get('label')=='sfx' and style != 'white':
                from .roundtrip_ink_matte import extract_verified_white
                win,matte,rgb,mode,recovered,faces=extract_verified_white(original,aligned,coverage,valid[key],row,valid.values())
                prepared.append((len(reports),win,matte,rgb))
                reports.append(dict(info,status='extracted',polarity=mode,ink_pixels=int((matte>0).sum()),
                                    outside_seed_pixels=recovered,opaque_face_pixels=faces))
                continue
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
            from .roundtrip_area_budget import budget_error_message, within_roi_budget
            if not within_roi_budget(r-x,t-y):raise ValueError(budget_error_message('取字选区'))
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
                try:
                    matte,color,polarity=_dark_or_light(original[sl],aligned[sl],o,n,style)
                except ValueError:
                    if not use_white:raise
                    from .roundtrip_ink_matte import extract_verified_white
                    win,matte,rgb,mode,recovered,faces=extract_verified_white(original,aligned,coverage,valid[key],row,valid.values())
                    prepared.append((len(reports),win,matte,rgb))
                    reports.append(dict(info,status='extracted',polarity=mode,ink_pixels=int((matte>0).sum()),
                                        outside_seed_pixels=recovered,opaque_face_pixels=faces))
                    continue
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
    # Give each accepted base (not its current outline) a durable identity
    # in this extraction. Style application order must not decide which of
    # two nearby independent glyphs receives a shared margin pixel.
    label_ids={k:i for i,k in enumerate(sorted(valid),1)}
    ink_owner=np.zeros((h,w),np.int32)
    for idx,sl,matte,color in prepared:
        hit=matte>0
        if np.any(hit&(occupancy[sl]>1)):
            reports[idx].update(status='review',reason='与另一文字层重叠，请调整或合组')
            reports[idx].pop('ink_pixels',None)
            continue
        pixels=rgba[sl]
        pixels[hit,:3]=color[hit] if isinstance(color,np.ndarray) else color
        pixels[hit,3]=matte[hit]
        ink_owner[sl][hit]=label_ids[reports[idx]['id']]
    # Style the validated per-region alpha only. Exclude other base ink and
    # never reinterpret a larger area of the donor as part of this glyph.
    from .roundtrip_ink_palette import validated_palette,alpha_style,outline_width
    from .roundtrip_ink_fill import effective_white_outline_px
    from .roundtrip_outline_ownership import nearest_ink_owner
    from .roundtrip_translation_guide import open_region
    by_id={e['id']:e for e in edits}
    reservation=None
    for idx,sl,raw,_ in prepared:
        info=reports[idx]
        if info['status']!='extracted':continue
        row=by_id[info['id']]
        region=valid[info['id']]
        palette=validated_palette(row.get('ink_palette',{}))
        requested=row.get('white_outline_px')
        inferred=0
        if requested is None and coverage is not None and region.get('export_kind')=='tight_sfx':
            x,y,u,v=region['gemini_context_bbox_xyxy']
            area=np.s_[y:v,x:u]
            inferred=effective_white_outline_px({},'tight_sfx',original[area],coverage[area])
        width=outline_width(requested,palette,inherited=inferred)
        if not palette and not width:continue
        if reservation is None:
            reservation=nearest_ink_owner(rgba[:,:,3].astype(np.float32)/255,ink_owner)
        y,x=sl[0].start or 0,sl[1].start or 0
        t,r=sl[0].stop or h,sl[1].stop or w
        pad=width+2
        a,b,c,d=max(0,x-pad),max(0,y-pad),min(w,r+pad),min(h,t+pad)
        win=np.s_[b:d,a:c]
        own=np.s_[y-b:t-b,x-a:r-a]
        current=rgba[win]
        base=np.zeros(current.shape[:2],np.uint8)
        base[own]=raw
        # The rim may reach outside the original detector rectangle, but
        # do not paint over a returned bubble edge / unrelated donor ink.
        owner=label_ids[info['id']]
        permit=((reservation[win]==owner)&(aligned[win].min(2)>=219)&
                 ((ink_owner[win]==0)|(ink_owner[win]==owner)))|(base>0)
        new,rgb=alpha_style(aligned[win],base,current[:,:,:3],palette,width,permit,
                            keep_holes=row.get('ink_fill')!='hollow',
                            auto_inner=open_region(region) and row.get('ink_face','original')=='original')
        hit=new>0
        current[hit,:3]=rgb[hit]
        current[hit,3]=new[hit]
        info.update(ink_pixels=int(hit.sum()),custom_palette=bool(palette),white_outline_px=width)
    if stopped():return None
    check()
    if proof and [sha(p) for p in proof[:2]]!=proof[2]:
        raise ValueError('原导出文件已变化，未写入字层。')
    version=_hash_text([list(hashes),edits,proof[2] if proof else None,INK_PREVIEW_VERSION])[:16]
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
    return _hash_text([reg.get('return_sha256'),reg.get('aligned_sha256'),edits,INK_PREVIEW_VERSION])


def extract_saved_result(src, donor, registered, meta, edits, result, result_sha, root, *, stopped=lambda:False):
    """Result-view export uses committed RGBA and its placement, not detector boxes."""
    from .roundtrip_live_layout import _document,box_at
    from .roundtrip_layer_archive import load as load_layers
    from .roundtrip_white_layer import validated_paste_offset,validated_paste_scale
    src,donor,result,root=map(Path,(src,donor,result,root))
    expected={workspace_path(root,Path('03_回贴成品')/f'{src.stem}.png'),
              workspace_path(root,Path('03_回贴成品')/f'{src.stem}-直接回贴.png')}  # legacy name
    if result.is_symlink() or result.resolve() not in expected:
        raise ValueError('此路径不是当前页的直接回贴成品。')
    doc=workspace_sidecar(root,result)
    record=_document(doc);doc_sha=sha(doc)
    h,w=meta['height'],meta['width']
    if (record['output_sha256']!=result_sha or not record.get('skipped_region_checks')
            or record.get('source_sha256')!=meta['source_sha256']
            or record.get('return_sha256')!=registered['return_sha256']
            or record.get('aligned_sha256')!=registered['aligned_sha256']):
        raise ValueError('成品和当前回传图版本不同，请重新载入。')
    archive_file,archive=load_layers(root,result,record,(h,w))
    if not archive or not archive['layers']:
        raise ValueError('旧成品没有保存独立字层，请用新版直接回贴一次。')
    plate=workspace_path(root,record['clean_preview_rel'])
    fixed={src:meta['source_sha256'],donor:registered['return_sha256'],
           Path(registered['path']):registered['aligned_sha256'],
           result:result_sha,doc:doc_sha,plate:record['clean_preview_sha256'],
           archive_file:record['direct_layers_sha256']}
    def check():
        if any(not p.is_file() or sha(p)!=sign for p,sign in fixed.items()):
            raise ValueError('成品、清底或回传已变化，未导出旧字层。')
    check()
    image,back=read(result),read(plate)
    if image.shape!=back.shape or image.shape[:2]!=(h,w):raise ValueError('成品画布尺寸不符。')
    if record.get('full_sheet_lettering'):
        from .roundtrip_style_preferences import LETTERING_STYLE_REVISION
        if (record.get('lettering_style_revision') or 0)<LETTERING_STYLE_REVISION:
            raise ValueError('旧成品尚未应用容器过滤；请先直接回贴当前页，再提取透明字层。')
        # Free layers may overlap or extend past the canvas on purpose.
        # Authenticate the *whole* composed result, then export only the
        # lettering with identical stacking and clipping. Manual result
        # paint is not lettering; restoration masks erase the same lower
        # layers without introducing any original artwork into the PNG.
        from .roundtrip_free_layers import compose
        from .roundtrip_original_restore import HISTORY
        order=record.get('free_layer_order',[])
        history=record.get(HISTORY,[])
        original=read(src)
        expected,placed=compose(back,archive['layers'],record['regions'],order,history,
                                original,result_brush=record.get('result_brush'))
        if not np.array_equal(expected,image):
            raise ValueError('成品和已保存的独立字层不一致，请重新回贴。')
        blank=np.zeros((h,w,4),np.uint8)
        rgba,_=compose(blank,archive['layers'],record['regions'],order,history,blank)
        reports=[]
        for key in dict.fromkeys([e['id'] for e in record['regions']]+list(archive['layers'])):
            n=int(placed.get(key,(None,0))[1])
            reports.append(dict(id=key,status='extracted' if n else 'skipped',ink_pixels=n))
        check()
        if stopped():return None
        if not (rgba[...,3]>0).any():raise ValueError('当前成品没有可导出的译字。')
        version=_hash_text([result_sha,record['direct_layers_sha256'],'full-sheet-result-2'])[:16]
        png=workspace_path(root,Path('06_透明字层')/f'{src.stem}-{version}.png')
        docout=workspace_sidecar(root,png)
        stats={k:sum(r['status']==k for r in reports) for k in ('extracted','review','skipped')}
        data=dict(mode='saved_full_sheet_result',width=w,height=h,stats=stats,regions=reports,
                  ink_pixels=int(np.count_nonzero(rgba[...,3])),result_sha256=result_sha)
        save_png(png,rgba);data['output_sha256']=sha(png);save_document(docout,data)
        return dict(ink_preview=png,ink_receipt=docout,ink_stats=stats,
                    ink_report={r['id']:r for r in reports},ink_signature=preview_signature(registered,edits),
                    ink_result_sha256=result_sha)
    rgba=np.zeros((h,w,4),np.uint8)
    occupied=np.zeros((h,w),bool)
    reports=[]
    for entry in record['regions']:
        if stopped():return None
        key=entry['id']
        if key not in archive['layers']:
            reports.append(dict(id=key,status='review',reason='当前成品未分出独立译字层'))
            continue
        box,a,c,anchor=archive['layers'][key]
        scale=validated_paste_scale(entry.get('paste_scale',100))
        offset=validated_paste_offset(entry.get('paste_offset',(0,0)))
        x,y,u,v=box_at(dict(box=box,offset=offset,scale=scale,anchor_xy=anchor))
        if not (0<=x<u<=w and 0<=y<v<=h):raise ValueError('译字层位置超出当前画布。')
        sl=np.s_[y:v,x:u]
        from .roundtrip_resampling import resize_ink,entry_revision
        a,premul=resize_ink(a,c,(u-x,v-y),scale,resample_revision=entry_revision(entry))
        on=a>0
        expected=np.rint(back[sl][on]*(1-a[on,None])+premul[on]).astype(np.uint8)
        if np.any(occupied[sl]&on) or not np.array_equal(expected,image[sl][on]):
            raise ValueError(f'{key}：成品与独立译字层不一致，未导出错误字层。')
        occupied[sl]|=on
        alpha=np.uint8(np.rint(a*255))
        on=alpha>0
        rgba[sl][on,:3]=np.uint8(np.rint(np.clip(premul[on]/a[on,None],0,255)))
        rgba[sl][on,3]=alpha[on]
        reports.append(dict(id=key,status='extracted',ink_pixels=int(on.sum())))
    check()
    if stopped():return None
    version=_hash_text([result_sha,record['direct_layers_sha256'],'saved-result-1'])[:16]
    png=workspace_path(root,Path('06_透明字层')/f'{src.stem}-{version}.png')
    docout=workspace_sidecar(root,png)
    stats={k:sum(r['status']==k for r in reports) for k in ('extracted','review','skipped')}
    if not stats['extracted']:raise ValueError('当前成品没有可导出的译字。')
    other=np.any(image!=back,axis=2)&~occupied
    unexplained=other&~archive['protected']
    if unexplained.any() and not record.get('original_restore_history'):
        raise ValueError('成品含未归属的像素，不能把不完整的透明图冒充完整字层。')
    data=dict(mode='saved_result',width=w,height=h,stats=stats,regions=reports,result_sha256=result_sha,
              outside_layers_changed=int(other.sum()))
    save_png(png,rgba)
    data['output_sha256']=sha(png)
    save_document(docout,data)
    return dict(ink_preview=png,ink_receipt=docout,ink_stats=stats,
                ink_report={r['id']:r for r in reports},ink_signature=preview_signature(registered,edits),
                ink_result_sha256=result_sha)
