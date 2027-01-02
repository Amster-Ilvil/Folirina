"""Local desktop roundtrip boundaries; independent of the book transfer pipeline."""
from __future__ import annotations

import json
from pathlib import Path

import cv2 as cv
import numpy as np
from PIL import Image

from .roundtrip_composite import align, align_verified_alpha, apply, read
from .roundtrip_detect import detect, sha, widen_sparse_context
from .roundtrip_geometry import bounds, export_alpha, validate

SUFFIXES={'.jpg','.jpeg','.png','.webp','.tif','.tiff','.bmp'}
MODEL_SHA256='7cc10d4316371946b8441da3512261a8e148b129abcdb0ea6235ed1d1d06d351'


def image_files(folder):
    return sorted((p for p in Path(folder).iterdir() if p.is_file() and p.suffix.lower() in SUFFIXES),key=lambda p:p.name.casefold())


def exact_return_name(returned, original):
    """Match before copying into the workspace (which renames files)."""
    from unicodedata import normalize
    key=lambda f: normalize('NFC',Path(f).stem).casefold()
    return bool(key(returned)) and key(returned)==key(original)


def matches(paths, originals):
    """Match canonical names first, then only unambiguous download aliases.

    Never pair by selection order; a normalized identifier must be unique on
    *both* sides and a return cannot be consumed more than once.
    """
    import re
    import unicodedata
    def canonical(p):
        return unicodedata.normalize('NFC',p.stem).casefold().strip()
    def alias(p):
        # Safari/Chrome copy suffixes and explicitly named translation outputs.
        name=canonical(p)
        name=re.sub(r'\s*[(（]\d+[)）]$','',name)
        name=re.sub(r'[ _.-]+(?:translated|translation|zh(?:-cn)?|cn|中文|翻译|译图|回传)$','',name)
        return name
    def numbered(p):
        match=re.fullmatch(r'(?:jp|cn|zh|page|p|第)?[ _-]*([0-9]{1,8})(?:页)?',alias(p))
        return str(int(match[1])) if match else None
    paths=list(map(Path,paths));originals=list(map(Path,originals))
    result={};seen=set()
    for name in (canonical,alias,numbered):
        left={};right={}
        for source in originals:left.setdefault(name(source),[]).append(source)
        for path in paths:right.setdefault(name(path),[]).append(path)
        for key,items in left.items():
            candidates=right.get(key,[])
            if not key or len(items)!=1 or len(candidates)!=1:continue
            stem=items[0].stem.casefold()
            if stem in result or candidates[0] in seen:continue
            result[stem]=candidates[0];seen.add(candidates[0])
    return result


def koharu_model_for_variant(variant, config=None):
    """Resolve an already-installed Koharu variant without downloading it."""
    from .model_downloads import koharu_model_dir_for_variant, koharu_variant_for_model_dir
    bubble_cfg = getattr(config, 'bubbles', config)
    ocr_cfg = getattr(config, 'ocr', None)
    configured = getattr(bubble_cfg, 'koharu_layout_model_path', None) or getattr(ocr_cfg, 'koharu_layout_model_path', None)
    try:
        path = koharu_model_dir_for_variant(variant, configured=configured)
    except ValueError:
        return None
    if koharu_variant_for_model_dir(path) != variant:
        return None
    if not all((path / name).is_file() for name in ('inference_config.json', 'load_model.py', 'model.safetensors')):
        return None
    return str(path.resolve())


def existing_model(config, remembered='', extra=''):
    from .model_downloads import discovered_model_path, model_home
    from .model_downloads import koharu_variant_for_model_dir
    native_cfg=getattr(config,'bubbles',None)
    ocr_cfg=getattr(config,'ocr',None)
    local_path=lambda c: getattr(c,'koharu_layout_model_path',None)
    # A model explicitly selected in this page must survive restart, even if
    # the main project detector is configured for a different Koharu variant.
    for choice in (remembered,local_path(native_cfg),local_path(ocr_cfg),extra):
        if not choice:continue
        p=Path(choice).expanduser()
        if p.is_dir() and koharu_variant_for_model_dir(p):
            from .model_downloads import ensure_koharu_runtime_files
            ensure_koharu_runtime_files(p)
            if all((p/x).is_file() for x in ('load_model.py','model.safetensors')):
                return str(p)
        if p.is_file() and p.suffix.lower()=='.onnx':return str(p)
    native=discovered_model_path('koharu_layout',None)
    if native:return str(native)
    root=model_home()
    for p in (root/'koharu_layout/rfdetr-seg-2xlarge.onnx',root/'koharu_layout/koharu-layout-rfdetr-seg-2xl-1152/rfdetr-seg-2xlarge.onnx',root/'rfdetr-seg-2xlarge.onnx'):
        if p.is_file():return str(p)
    # Native Koharu installs may live in the variant-specific cache and are
    # not always returned by the legacy generic model discovery path.
    for variant in ('highres','1152'):
        candidate=koharu_model_for_variant(variant,config)
        if candidate:return candidate
    return ''


class NativeDetector:
    def __init__(self,path,cfg):
        from .config import BubbleConfig
        from .model_downloads import ensure_koharu_runtime_files, koharu_variant_for_model_dir
        ensure_koharu_runtime_files(path)
        variant=koharu_variant_for_model_dir(path)
        if not variant or not all((Path(path)/f).is_file() for f in ('load_model.py','model.safetensors')):
            raise ValueError('该目录不是 Folirina 的 Koharu 模型目录。请选择含 inference_config.json、load_model.py、model.safetensors 的现有目录。')
        cfg=cfg or BubbleConfig()
        side=1920 if variant=='highres' else 1152
        self.cfg=cfg.model_copy(update={'koharu_layout_model_path':str(path),'koharu_layout_shape':side,'koharu_layout_postprocess_max_side':side})

    def detect(self,rgb,*,focused=False,include_sfx=True,paired=False):
        from .layout_evidence import collect_koharu_layout_evidence
        cfg=self.cfg
        from .koharu_highres import configured_thresholds
        thresholds=configured_thresholds(str(cfg.koharu_layout_model_path),cfg)
        if paired:
            cfg=cfg.model_copy(update={key:min(.15,float(getattr(cfg,key))) for key in (
                'koharu_layout_text_threshold','koharu_layout_sfx_threshold',
                'koharu_highres_text_threshold','koharu_highres_sfx_threshold')})
        e=collect_koharu_layout_evidence(cv.cvtColor(rgb,cv.COLOR_RGB2BGR),cfg,role='roundtrip',allow_missing=False)
        h,w=rgb.shape[:2]
        out=[];bubbles=[]
        for j,item in enumerate(e.items):
            if item.label not in (('text','sfx','bubble') if focused else ('text','sfx')) or (item.label=='sfx' and not include_sfx):continue
            box=item.meta.get('raw_box') or item.box
            if len(box)!=4:continue
            x,y,r,b=map(lambda z:int(round(float(z))),box)
            x,y,r,b=max(0,x),max(0,y),min(w,r),min(h,b)
            if r-x<5 or b-y<5:continue
            if item.label=='bubble':
                if item.confidence>=.5:bubbles.append(dict(bbox_xyxy=[x,y,r,b],mask=item.mask>0))
                continue
            dx=min(83,max(29,round((r-x)*.32)));dy=min(100,max(32,round((b-y)*.24)))
            out.append(dict(id=f'q{j:03d}',origin='koharu',label=item.label,score=item.confidence,bbox_xyxy=[x,y,r,b],
                            gemini_context_bbox_xyxy=[max(0,x-dx),max(0,y-dy),min(w,r+dx),min(h,b+dy)]))
            if item.meta.get('foreground_mask'):
                # Keep cleanup evidence separate from export/paste geometry.
                out[-1]['cleanup_glyph_mask']=item.meta['foreground_mask']
        if paired:
            from .roundtrip_candidate_fusion import fuse_candidates
            out=fuse_candidates(out,w,h,thresholds={'text':thresholds['text_threshold'],'sfx':thresholds['sfx_threshold']})
        if focused:
            from .roundtrip_focus import apply_focus
            return apply_focus(out,bubbles,w,h)
        return widen_sparse_context(out,w,h)


def model_session(path,cfg=None):
    if Path(path).is_dir():return NativeDetector(path,cfg)
    # Official process-level opt-out must be set before importing ORT.
    import os
    os.environ.setdefault('ORT_DISABLE_TELEMETRY','1')
    try:
        from .windows_gpu_runtime import load_onnxruntime
        ort = load_onnxruntime()
    except ImportError as exc:raise ValueError('这个 ONNX 模型还缺 ONNX Runtime 依赖；可改选原有 Folirina Koharu 模型目录。') from exc
    if not Path(path).is_file() or sha(Path(path))!=MODEL_SHA256:
        raise ValueError('请选择说明指定的 Koharu 1152 ONNX 文件；文件版本或校验值不匹配。')
    # Apple Silicon uses the same CoreML GPU session as MR detection. CPU keeps
    # the older allocator limits, because the 1152 masks are large.
    from .mr_compat_direct import inference_providers, _open_onnx_session
    if inference_providers()[0] != "CPUExecutionProvider":
        try:
            return _open_onnx_session(path)
        except Exception:
            pass
    options=ort.SessionOptions();options.intra_op_num_threads=2;options.inter_op_num_threads=1
    # The large 1152 segmentation outputs exhausted the CPU allocator on
    # constrained machines when both pages were inferred in one session.
    options.enable_cpu_mem_arena=False;options.enable_mem_pattern=False
    options.graph_optimization_level=ort.GraphOptimizationLevel.ORT_ENABLE_BASIC
    return ort.InferenceSession(str(path),sess_options=options,providers=['CPUExecutionProvider'])


def save_png(path,arr,*,compress_level=6):
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix('.png.part')
    try:
        Image.fromarray(arr).save(tmp,format='PNG',compress_level=compress_level)
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)


def save_document(path,data):
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix('.json.part')
    try:
        tmp.write_text(json.dumps(data,ensure_ascii=False,indent=2),encoding='utf-8')
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)


def workspace_path(root, relative):
    from .roundtrip_workspace import artifact_relative
    root=Path(root).resolve()
    candidate=Path(relative)
    if candidate.is_absolute() or '..' in candidate.parts or not candidate.parts:
        raise ValueError('工作区仅接受目录内的相对路径。')
    mapped=artifact_relative(root,candidate)

    def safe(path):
        chain=(path,*path.parents)
        if any((root/part).is_symlink() for part in chain if part.parts):
            raise ValueError('工作区文件或目录不能使用符号链接。')
        result=(root/path).resolve()
        if not result.is_relative_to(root) or result==root:
            raise ValueError('工作区路径超出目录。')
        return result

    return safe(mapped)


def workspace_sidecar(root, image, suffix='.json'):
    """Find the matching record even if image and metadata live in separate trees."""
    from .roundtrip_workspace import IMAGE_DIR
    root=Path(root).resolve()
    image=Path(image)
    relative=image.resolve().relative_to(root).with_suffix(suffix)
    if relative.parts[0] == IMAGE_DIR:
        relative=Path(*relative.parts[1:])
    return workspace_path(root,relative)


def store_workspace_image(root, section, source, *, stem=None):
    import shutil
    source=Path(source).resolve()
    if not source.is_file() or source.suffix.lower() not in SUFFIXES:
        raise ValueError('请选择有效的原图或回传图片。')
    name=(stem or source.stem)+source.suffix.lower()
    if Path(name).name!=name:
        raise ValueError('图片名称无效。')
    dst=workspace_path(root,Path(section)/name)
    if dst==source:return dst
    dst.parent.mkdir(parents=True,exist_ok=True)
    source_hash=sha(source)
    if section=='02_导入回传':
        page=stem or source.stem
        size=source.stat().st_size
        for stem_variant in (page,f'{page}-{source_hash[:16]}'):
            for suffix in sorted(SUFFIXES):
                existing=dst.parent/(stem_variant+suffix)
                if (not existing.is_symlink() and existing.is_file()
                        and existing.stat().st_size==size and sha(existing)==source_hash):
                    return existing
    if dst.exists():
        if dst.is_file() and sha(dst)==source_hash:return dst
        if section!='02_导入回传':
            raise ValueError(f'工作区有不同内容的同名原图：{name}')
        dst=workspace_path(root,Path(section)/f'{stem or source.stem}-{source_hash[:16]}{source.suffix.lower()}')
        if dst.exists():
            if dst.is_file() and sha(dst)==source_hash:return dst
            raise ValueError('回传副本冲突，没有覆盖旧文件。')
    tmp=dst.with_suffix(dst.suffix+'.part')
    try:
        shutil.copyfile(source,tmp)
        if sha(tmp)!=source_hash:raise ValueError('复制时图片发生变化，未导入。')
        tmp.replace(dst)
    finally:
        tmp.unlink(missing_ok=True)
    return dst


def retire_previous_returns(root, stem, keep):
    """Keep only the active return for a page after the replacement succeeds."""
    from . import roundtrip_workspace as ws

    root = Path(root).resolve()
    folder = ws.artifact_directory(root, '02_导入回传')
    keep = Path(keep).resolve()
    if keep.parent != folder or not keep.is_file():
        raise ValueError('新译图不在当前工作区，无法替换旧译图。')
    if not folder.is_dir() or folder.is_symlink():
        return 0
    key = ws.stem_key(Path(stem))
    old = []
    for path in image_files(folder):
        name_key = ws.stem_key(path)
        if (path.resolve() != keep and not path.is_symlink()
                and (name_key == key
                     or (name_key.startswith(key + '-')
                         and len(name_key) == len(key) + 17
                         and all(c in '0123456789abcdef' for c in name_key[-16:])))):
            old.append(path)
    if not old:
        return 0
    for path in old:
        path.unlink()
    return len(old)


def workspace_originals(root):
    d=workspace_path(root,'00_原图')
    if not d.is_dir():return []
    import re
    paths=[p for p in image_files(d) if p.resolve().is_relative_to(d)]
    return sorted(paths,key=lambda p:[int(x) if x.isdigit() else x.casefold() for x in re.split(r'(\d+)',p.name)])



def detect_page(session,p,*,focused=True,include_sfx=True,paired=False):
    src=read(p);h,w=src.shape[:2]
    regions=(session.detect(src,focused=focused,include_sfx=include_sfx,paired=paired) if isinstance(session,NativeDetector)
             else detect(session,src,focused=focused,include_sfx=include_sfx,paired=paired))
    return {'source_sha256':sha(p),'width':w,'height':h,'regions':regions}


def export_page(session,p,out):
    data=detect_page(session,p)
    dst=workspace_path(out,Path('01_透明导出')/f'{p.stem}.png')
    if not data['regions']:
        raise ValueError('没找到文字候选。请导入已有清单，或在页面里手动画框后导出。')
    write_export(read(p),data,p,out)
    return data,dst


def export_coverage(src,data):
    h,w=src.shape[:2]
    coverage=np.zeros((h,w),dtype=bool)
    for r in data['regions']:
        if r.get('focus_review'):continue
        a,b,c,d=rect(r['gemini_context_bbox_xyxy'],w,h)
        s=validate(r.get('shape') or r['bbox_xyxy'],w,h)
        l,t,z,u=bounds(s)
        if not (a<=l and b<=t and z<=c and u<=d):raise ValueError('透明导出的参照范围没有覆盖文字区。')
        if r.get('export_kind'):
            from .roundtrip_focus import focus_alpha
            alpha=focus_alpha(r,s,(a,b,c,d),w,h)
        else:
            alpha=export_alpha(s,(a,b,c,d),w,h)
        coverage[b:d,a:c] |= alpha>0
    if data['regions'] and not coverage.any():
        raise ValueError('仅有超大待复核候选，未导出整页画面；请先调整文字框。')
    return coverage


def write_export(src,data,p,out):
    h,w=src.shape[:2]
    coverage=export_coverage(src,data)
    rgba=np.zeros((h,w,4),np.uint8)
    np.copyto(rgba[:,:,:3],src,where=coverage[:,:,None])
    rgba[coverage,3]=255
    dst=workspace_path(out,Path('01_透明导出')/f'{p.stem}.png')
    if dst.resolve()==p.resolve():raise ValueError('透明导出不能覆盖原图。')
    save_png(dst,rgba)
    record=dict(data,export_sha256=sha(dst))
    save_document(workspace_sidecar(out,dst),record)
    return dst


def rect(v,w,h):
    if len(v)!=4 or any(type(n) is not int for n in v):
        raise ValueError('范围需为四个整数坐标。')
    a,b,c,d=v
    if not 0<=a<c<=w or not 0<=b<d<=h or c-a<3 or d-b<3:
        raise ValueError('范围超出页面，或宽高小于 3px。')
    return v


def manual_meta(p):
    height,width=read(p).shape[:2]
    return {'source_sha256':sha(p),'width':width,'height':height,'regions':[]}


def intermediate(src_path,return_path,data,out,*,exact_name=False):
    if sha(src_path)!=data['source_sha256']:
        raise ValueError('原图已变化，请重新检测导出。')
    if src_path.resolve()==return_path.resolve():
        raise ValueError('回传图不能是原图本身。')
    from .roundtrip_translation_guide import SECTION
    guide=workspace_path(out,Path(SECTION)/(src_path.stem+'.png'))
    is_guide=guide.is_file() and sha(guide)==sha(return_path)
    src=read(src_path)
    ret=read(return_path)
    from PIL import ImageOps
    with Image.open(return_path) as im:
        oriented=ImageOps.exif_transpose(im)
        returned_alpha=np.array(oriented.convert('RGBA').getchannel('A')) if 'A' in oriented.getbands() or 'transparency' in oriented.info else None
    ready=bool(data['regions']) and not is_guide
    confirmed=align_verified_alpha(src,ret,data['regions'],returned_alpha) if ready else None
    if ready and confirmed is None and (returned_alpha is None or np.all(returned_alpha==255)):
        from .roundtrip_registration import align_verified_matte, align_verified_white_layer
        # An actual white text layer can also resemble a flattened stencil.
        # Prefer independent outline evidence so the selected pipeline pastes
        # letters rather than copying a white rectangle over the original.
        confirmed=align_verified_white_layer(src,ret,data['regions'])
        if confirmed is None:
            confirmed=align_verified_matte(src,ret,data['regions'])
    if confirmed is None:
        try:
            if not ready:raise ValueError('缺少可核验的文字区域，或选到未翻译的标注图。')
            a,report=align(src,ret,data['regions'])
            if returned_alpha is None or np.all(returned_alpha==255):
                from .roundtrip_registration import classify_feature_white_return
                report=classify_feature_white_return(a,data['regions'],report)
        except (ValueError,cv.error):
            h,w=src.shape[:2]
            rh,rw=ret.shape[:2]
            if returned_alpha is not None:
                mat=returned_alpha.astype(np.float32)[...,None]/255
                ret=np.rint(ret*mat+255*(1-mat)).astype(np.uint8)
            a=cv.resize(ret,(w,h),interpolation=cv.INTER_AREA if rh>=h and rw>=w else cv.INTER_LINEAR)
            report=dict(origin='same_name_preview',same_name_paste_flow=1,confidence=0.,scale_preview=[w/rw,h/rh],
                        reason='未核验配准，仅按画布尺寸对齐。')
    else:a,report=confirmed
    # Direct paste onto a verified clean plate uses one page transform. For
    # cropped/padded returns, only corroborated distributed outline evidence
    # may improve the ordinary canvas-resize fallback.
    from .roundtrip_imported_clean import load as load_imported_clean
    if report.get('origin')=='same_name_preview' and load_imported_clean(src_path,out):
        export=workspace_path(out,Path('01_透明导出')/f'{src_path.stem}.png')
        manifest=workspace_path(out,Path('01_透明导出')/f'{src_path.stem}.json')
        if returned_alpha is not None and returned_alpha.any() and not np.all(returned_alpha==255) and not is_guide:
            # No verified stencil contract: keep a native RGBA donor as
            # straight alpha. Scale premultiplied colors to prevent dark seams.
            aw=returned_alpha.astype(np.float32)/255
            native=read(return_path)
            pm=np.dstack((native*aw[...,None],aw))
            h,w=src.shape[:2]
            res=cv.resize(pm,(w,h),interpolation=cv.INTER_LINEAR)
            aa=res[...,3]
            rgb=np.divide(res[...,:3],aa[...,None],out=np.zeros_like(res[...,:3]),where=aa[...,None]>0)
            a=np.dstack((np.rint(rgb),np.rint(aa*255))).clip(0,255).astype(np.uint8)
            report={**report,'native_lettering_alpha':True}
        elif export.is_file() and manifest.is_file() and ready:
            from .roundtrip_whole_area import verify_export
            from .roundtrip_full_sheet_registration import register_full_sheet, register_full_sheet_layout
            layout_only=False
            try:
                verify_export(src,data,export,manifest)
                with Image.open(export) as im:ref=np.array(im.convert('RGBA'))
                fit=register_full_sheet(ref,ret,[r['export_outline'] for r in data['regions']
                                              if r.get('export_outline') and not r.get('focus_review')])
                if fit is None:
                    fit=register_full_sheet_layout((data['width'],data['height']),ret,data['regions'])
                    layout_only=fit is not None
            except (ValueError,cv.error):
                fit=None
            if fit:
                scale,tx,ty=(fit[k] for k in ('scale','tx','ty'))
                matrix=np.array([[scale,0.,tx],[0.,scale,ty]],np.float64)
                h,w=src.shape[:2]
                a=cv.warpAffine(ret,matrix,(w,h),flags=cv.INTER_LINEAR,
                                borderMode=cv.BORDER_CONSTANT,borderValue=(255,255,255))
                from .roundtrip_registration import LAYERED_RETURN
                if layout_only:
                    # Translated positions corroborate geometry but cannot certify
                    # that the donor came from this page. Keep the import's
                    # same-name provenance and full-sheet editing/paste behavior.
                    report.update(proof='distributed_text_layout_uniform',
                                  reason='按多个独立文字位置修正整页等比配准，保留同名回传预览。',
                                  transform=matrix.tolist(),transform_space='raw_return_to_page',
                                  alignment_evidence=fit)
                else:
                    report=dict(origin=LAYERED_RETURN,proof='distributed_full_sheet_outlines',
                                transform=matrix.tolist(),transform_space='raw_return_to_page',
                                alignment_evidence=fit)
    cache=workspace_path(out,Path('02_配准预览')/f'{src_path.stem}.png')
    if cache.resolve() in {src_path.resolve(),return_path.resolve()}:
        raise ValueError('配准预览不能覆盖输入。')
    save_png(cache,a)
    return cache,sha(return_path),report


def compose_page(src_path,return_path,registered,data,reviews,out,*,auto_continuation=False):
    if sha(src_path)!=data['source_sha256'] or sha(return_path)!=registered['return_sha256']:
        raise ValueError('输入已变化，请重新导入并核对范围。')
    if sha(registered['path'])!=registered['aligned_sha256']:
        raise ValueError('配准预览已变化，请重新配准。')
    if not reviews:raise ValueError('请先勾选复核通过的文字区域。')
    is_project=(data.get('workflow')=='unified_lama'
                or registered.get('metrics',{}).get('origin') in
                {'imported_project','workspace_cache','reverified_project_pair'})
    from .roundtrip_registration import white_return_for_paste
    layered = not is_project and white_return_for_paste(registered.get('metrics'))
    if not is_project:
        from .roundtrip_imported_clean import load as load_imported
        if load_imported(src_path,out):
            raise ValueError('当前页已选手动清底图，请用白底回传的「预览清底」后确认回贴；或先取消使用手动清底图。')
    grouped=any('whole_area' in row for row in reviews)
    if grouped and is_project:
        raise ValueError('整块回贴仅供提取与回贴，不能用于中日替换。')
    if is_project and any(row.get('kind')!='lama_ink' for row in reviews):
        raise ValueError('中日文字图层替换已统一使用 LaMa，请重新确认旧复核框。')
    if layered and grouped:
        raise ValueError('白底回传只能逐框清字和贴字，请拆回检测框。')
    if not layered and any(row.get('kind') == 'layered_ink' for row in reviews):
        raise ValueError('「原底融合 / 只贴译字」需要已核验位置的白底文字回传。')
    h,w=data['height'],data['width']
    for row in reviews:
        for key in ('clear','donor'):validate(row[key],w,h)
        # For flat lettering, both scopes can differ but donor must be inside the
        # reviewed interior; otherwise nearby strokes could leak onto the page.
        if row['kind']=='flat_lettering' and 'whole_area' not in row:
            a,b,c,d=bounds(row['clear']); e,f,g,i=bounds(row['donor'])
            if not(a<=e<g<=c and b<=f<i<=d):raise ValueError('字形取样框应在清理框内；请调整或使用原「白底」模式。')
    a=read(registered['path']); src=read(src_path)
    if a.shape!=src.shape:raise ValueError('配准预览尺寸不匹配。')
    if not is_project and not layered:
        from .roundtrip_translation_guide import review_outline_conflicts
        if review_outline_conflicts(src,a,data['regions'],reviews):
            raise ValueError('开放文字的选区仍包含新增气泡框，未写入成品；请把取字框移到轮廓以内。')
    paired_verified=registered.get('metrics',{}).get('origin') in {'imported_project','workspace_cache','reverified_project_pair'}
    from .roundtrip_seam import verified_return
    seam_safe=(not is_project and verified_return(registered.get('metrics'))
               and any(r.get('kind') in {'flat_lettering','art'} and not r.get('whole_area') for r in reviews))
    coverage=None
    if grouped or seam_safe or layered:
        from .roundtrip_whole_area import apply_whole_areas,verify_export
        exp=workspace_path(out,Path('01_透明导出')/f'{src_path.stem}.png')
        manifest=workspace_path(out,Path('01_透明导出')/f'{src_path.stem}.json')
        try:
            coverage,export_sha,manifest_sha=verify_export(src,data,exp,manifest)
        except ValueError:
            # A manual, legacy direct return without a matching exported mask
            # retains its existing methods; verified groups cannot bypass proof.
            if grouped or layered:raise
            seam_safe=False
    checked=[dict(r,_paired_verified=paired_verified,_seam_safe=False) for r in reviews]
    if seam_safe:
        from .roundtrip_composite import mask_for
        for r in checked:
            if r.get('kind') in {'flat_lettering','art'} and not r.get('whole_area'):
                scope=(mask_for(src.shape,r['clear'])|mask_for(src.shape,r['donor']))>0
                r['_export_guard']=True
                r['_seam_safe']=bool(scope.any() and np.mean(coverage[scope])>=.90)
    pending = {}
    if layered:
        from .roundtrip_white_layer import compose_white_layer
        final, mask, entries, pending = compose_white_layer(
            src, a, coverage, data['regions'], checked,
            registered['metrics'].get('bubble_matches',{}), automatic=auto_continuation,
            sparse_proof=registered['metrics'].get('proof')=='sparse_balloon_lines')
    elif grouped:
        final,mask,entries=apply_whole_areas(src,a,data['regions'],checked,coverage)
    elif seam_safe:
        final,mask,entries=apply(src,a,data['regions'],checked,coverage=coverage)
    elif is_project:
        final,mask,entries=apply(src,a,data['regions'],checked,pending=pending)
    else:
        final,mask,entries=apply(src,a,data['regions'],checked)
    if auto_continuation and seam_safe and coverage is not None:
        from .roundtrip_continuation import recover
        recover(src,a,final,mask,coverage,data['regions'],checked,entries)
    if grouped or seam_safe or layered:
        if (sha(exp)!=export_sha or sha(manifest)!=manifest_sha or sha(src_path)!=data['source_sha256']
                or sha(return_path)!=registered['return_sha256'] or sha(registered['path'])!=registered['aligned_sha256']):
            raise ValueError('回贴过程中输入已变化，未写入成品。')
    if is_project and (len(entries)!=len(reviews)-len(pending) or any(not r.get('real_inference') for r in entries)):
        raise RuntimeError('该页没有为全部已审核区域实际运行 LaMa，未写入结果。')
    if np.any(final[~mask]!=src[~mask]):raise ValueError('框外像素改变，已拒绝输出。')
    if not any(r['changed_px'] for r in entries):
        raise ValueError('未检测到有效字形变化；请检查页面和取样范围。')
    dst=workspace_path(out,Path('03_回贴成品')/f'{src_path.stem}.png')
    if dst.resolve() in {src_path.resolve(),return_path.resolve()}:
        raise ValueError('成品目录不能覆盖输入。')
    save_png(dst,final)
    save_document(workspace_sidecar(out,dst),{'regions':entries,**({'pending':pending} if layered or is_project else {}),'outside_changed':0,'registration':registered['metrics'],'source_sha256':data['source_sha256'],'return_sha256':registered['return_sha256'],'aligned_sha256':registered['aligned_sha256'],
        'output_sha256':sha(dst),'review_scopes':[{k:r[k] for k in ('id','clear','donor','whole_area','whole_area_scope') if k in r} for r in reviews if not (is_project and r['id'] in pending)]})
    return dst


def paired_preview(jp, cn, registered, meta, candidates, out, *, stopped=lambda: False):
    """Render confident proposals in a separate directory; do not approve or alter input rows."""
    from . import roundtrip_lama as la
    from .roundtrip_composite import mask_for
    if (sha(jp)!=meta['source_sha256'] or sha(cn)!=registered['return_sha256']
            or sha(registered['path'])!=registered['aligned_sha256']):
        raise ValueError('输入已变化，未生成预览。')
    origin=registered.get('metrics',{}).get('origin')
    if origin not in {'imported_project','workspace_cache','reverified_project_pair'}:
        raise ValueError('一键预览需要已核验的同一页。')
    src,donor=read(jp),read(registered['path'])
    if src.shape!=donor.shape:raise ValueError('对齐图与底图尺寸不一致。')
    h,w=src.shape[:2]
    checked=[]; pending={}
    valid_ids={r['id']:r for r in meta['regions']}
    seen=set()
    for row in candidates:
        if stopped():return None,pending
        key=row['id']
        try:
            if key in seen or key not in valid_ids or row['kind']!='lama_ink':
                raise ValueError('请确认区域 ID 和 LaMa 取字方式。')
            seen.add(key)
            a,b=(mask_for(src.shape,validate(row[k],w,h))>0 for k in ('clear','donor'))
            p=la.plan(src,donor,a,b,dict(row,_paired_verified=True),valid_ids[key])
            if not row.get('approved') and (p.style not in ('plain','white') or row.get('label')=='sfx'):
                raise ValueError('复杂描边或跨画线，建议看框后再确认。')
            checked.append((key,p,cv.boundingRect(np.uint8(a|b))))
        except ValueError as e:
            pending[key]=str(e)
    # A conflict must skip both rather than silently preferring scan order.
    for i,(key,_,mask) in enumerate(checked):
        for other,_,omask in checked[i+1:]:
            x,y,w0,h0=mask; a,b,w1,h1=omask
            if min(x+w0,a+w1)>max(x,a) and min(y+h0,b+h1)>max(y,b):
                pending[key]=pending[other]='区域有重叠，调整框后再预览。'
    plans=[(k,p) for k,p,_ in checked if k not in pending]
    dst=workspace_path(out,Path('04_一键预览')/f'{Path(jp).stem}.png')
    if dst.resolve() in {Path(jp).resolve(),Path(cn).resolve()}:
        raise ValueError('预览目录不能覆盖原图。')
    if not plans:
        return None,pending
    result,auth,entries=la.combine(src,plans)
    if stopped():return None,pending
    if (np.any(result[~auth]!=src[~auth]) or len(entries)!=len(plans)
            or not all(e.get('real_inference') for e in entries)):
        raise RuntimeError('一键预览没有通过蒙版或 LaMa 核验。')
    if (sha(jp)!=meta['source_sha256'] or sha(cn)!=registered['return_sha256']
            or sha(registered['path'])!=registered['aligned_sha256']):
        raise ValueError('处理期间输入已变化，未写入预览。')
    save_png(dst,result)
    save_document(workspace_sidecar(out,dst),dict(approved_for_publication=False,regions=entries,
        pending=pending, unmatched=meta.get('paired_detection',{}),outside_changed=0))
    return dst,pending

def detect_paired(session, jp, aligned_cn, include_sfx=True):
    """Suggest only mutually supported regions; isolated text remains a manual review task."""
    t=detect_page(session,jp,focused=False,include_sfx=include_sfx,paired=True)
    c=detect_page(session,aligned_cn,focused=False,include_sfx=include_sfx,paired=True)
    return pair_detected_regions(t,c)


def detect_paired_arrays(session,src,donor,*,include_sfx=False):
    if src.shape!=donor.shape:raise ValueError('中文供图未映射到日文画布。')
    h,w=src.shape[:2]
    def rows(image):
        return (session.detect(image,focused=False,include_sfx=include_sfx,paired=True) if isinstance(session,NativeDetector)
                else detect(session,image,focused=False,include_sfx=include_sfx,paired=True))
    return pair_detected_regions({'width':w,'height':h,'regions':rows(src)},
                                 {'width':w,'height':h,'regions':rows(donor)})


def pair_detected_regions(t,c):
    # The exact R36/R39 mutual-match policy is shared by both Direct entries.
    t=dict(t)
    w,h=t['width'],t['height']
    if (w,h)!=(c['width'],c['height']):raise ValueError('中文供图未映射到日文画布。')
    def proposal(a,b):
        u,v,r,z=a['bbox_xyxy'];x,y,q,s=b['bbox_xyxy']
        aa=(r-u)*(z-v);bb=(q-x)*(s-y)
        overlap=max(0,min(r,q)-max(u,x))*max(0,min(z,s)-max(v,y))
        if overlap/min(aa,bb)<.25 or min(aa,bb)/max(aa,bb)<.13:return 0
        return overlap/(aa+bb-overlap)
    def pad(q):
        a,b,c,d=q; m=max(3,min(14,round(min(c-a,d-b)*.14)))
        return [max(0,a-m),max(0,b-m),min(w,c+m),min(h,d+m)]
    left,right=t['regions'],c['regions']
    scores=[(proposal(a,b),i,j) for i,a in enumerate(left) for j,b in enumerate(right)]
    ix=set();jx=set();out=[]
    for score,i,j in sorted(scores,reverse=True):
        if score<=0:break
        if i in ix or j in jx:continue
        a,b=left[i],right[j]
        # Ambiguous one-to-many stays manual; don't guess which text belongs here.
        if any((p==i or q==j) and (p,q)!=(i,j) and f>=score*.85 for f,p,q in scores):continue
        ix.add(i);jx.add(j);q=pad(a['bbox_xyxy']);r=pad(b['bbox_xyxy'])
        x,y,u,v=q
        out.append(dict(a,id=f'p{i:03d}',bbox_xyxy=q,donor_shape=r,
                        recommended_mode='lama_ink', donor_glyph_mask=b.get('cleanup_glyph_mask'),
                        donor_candidate_ids=b.get('candidate_ids', [b['id']]),
                        gemini_context_bbox_xyxy=[max(0,min(x,r[0])-30),max(0,min(y,r[1])-30),min(w,max(u,r[2])+30),min(h,max(v,r[3])+30)]))
    t['regions']=out
    t['paired_detection']={'revision':2,'jp':len(left),'cn':len(right),'paired':len(out),'unpaired_jp':len(left)-len(ix),'unpaired_cn':len(right)-len(jx)}
    return t
