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
        if p.is_dir() and koharu_variant_for_model_dir(p) and all((p/x).is_file() for x in ('load_model.py','model.safetensors')):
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
        from .model_downloads import koharu_variant_for_model_dir
        variant=koharu_variant_for_model_dir(path)
        if not variant or not all((Path(path)/f).is_file() for f in ('load_model.py','model.safetensors')):
            raise ValueError('该目录不是 Folirina 的 Koharu 模型目录。请选择含 inference_config.json、load_model.py、model.safetensors 的现有目录。')
        cfg=cfg or BubbleConfig()
        side=1920 if variant=='highres' else 1152
        self.cfg=cfg.model_copy(update={'koharu_layout_model_path':str(path),'koharu_layout_shape':side,'koharu_layout_postprocess_max_side':side})

    def detect(self,rgb,*,focused=False,include_sfx=True):
        from .layout_evidence import collect_koharu_layout_evidence
        e=collect_koharu_layout_evidence(cv.cvtColor(rgb,cv.COLOR_RGB2BGR),self.cfg,role='roundtrip',allow_missing=False)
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
        if focused:
            from .roundtrip_focus import apply_focus
            return apply_focus(out,bubbles,w,h)
        return widen_sparse_context(out,w,h)


def model_session(path,cfg=None):
    if Path(path).is_dir():return NativeDetector(path,cfg)
    try:import onnxruntime as ort
    except ImportError as exc:raise ValueError('这个 ONNX 模型还缺 ONNX Runtime 依赖；可改选原有 Folirina Koharu 模型目录。') from exc
    if not Path(path).is_file() or sha(Path(path))!=MODEL_SHA256:
        raise ValueError('请选择说明指定的 Koharu 1152 ONNX 文件；文件版本或校验值不匹配。')
    options=ort.SessionOptions();options.intra_op_num_threads=4;options.inter_op_num_threads=1
    return ort.InferenceSession(str(path),sess_options=options,providers=['CPUExecutionProvider'])


def save_png(path,arr):
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix('.png.part')
    try:
        Image.fromarray(arr).save(tmp,format='PNG')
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
    root=Path(root).resolve()
    candidate=Path(relative)
    if candidate.is_absolute() or '..' in candidate.parts:
        raise ValueError('工作区仅接受目录内的相对路径。')
    result=(root/candidate).resolve()
    if not result.is_relative_to(root) or result==root:
        raise ValueError('工作区路径超出目录。')
    return result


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


def workspace_originals(root):
    d=workspace_path(root,'00_原图')
    if not d.is_dir():return []
    import re
    paths=[p for p in image_files(d) if p.resolve().is_relative_to(d)]
    return sorted(paths,key=lambda p:[int(x) if x.isdigit() else x.casefold() for x in re.split(r'(\d+)',p.name)])



def detect_page(session,p,*,focused=True,include_sfx=True):
    src=read(p);h,w=src.shape[:2]
    regions=(session.detect(src,focused=focused,include_sfx=include_sfx) if isinstance(session,NativeDetector)
             else detect(session,src,focused=focused,include_sfx=include_sfx))
    return {'source_sha256':sha(p),'width':w,'height':h,'regions':regions}


def export_page(session,p,out):
    data=detect_page(session,p)
    dst=out/'01_透明导出'/f'{p.stem}.png'
    if not data['regions']:
        raise ValueError('没找到文字候选。请导入已有清单，或在页面里手动画框后导出。')
    write_export(read(p),data,p,out)
    return data,dst


def write_export(src,data,p,out):
    h,w=src.shape[:2]
    rgba=np.zeros((h,w,4),np.uint8)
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
        keep=alpha>0
        rgba[b:d,a:c,:3][keep]=src[b:d,a:c][keep]
        rgba[b:d,a:c,3][keep]=255
    if data['regions'] and not rgba[:,:,3].any():
        raise ValueError('仅有超大待复核候选，未导出整页画面；请先调整文字框。')
    dst=out/'01_透明导出'/f'{p.stem}.png'
    if dst.resolve()==p.resolve():raise ValueError('透明导出不能覆盖原图。')
    save_png(dst,rgba)
    record=dict(data,export_sha256=sha(dst))
    save_document(dst.with_suffix('.json'),record)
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


def intermediate(src_path,return_path,data,out):
    if sha(src_path)!=data['source_sha256']:
        raise ValueError('原图已变化，请重新检测导出。')
    if src_path.resolve()==return_path.resolve():
        raise ValueError('回传图不能是原图本身。')
    from .roundtrip_translation_guide import SECTION
    guide=workspace_path(out,Path(SECTION)/(src_path.stem+'.png'))
    if guide.is_file() and sha(guide)==sha(return_path):
        raise ValueError('选到的是未翻译的白底标注图，请选择翻译后的整页回传。')
    src=read(src_path)
    ret=read(return_path)
    from PIL import ImageOps
    with Image.open(return_path) as im:
        oriented=ImageOps.exif_transpose(im)
        returned_alpha=np.array(oriented.convert('RGBA').getchannel('A')) if 'A' in oriented.getbands() or 'transparency' in oriented.info else None
    confirmed=align_verified_alpha(src,ret,data['regions'],returned_alpha)
    if confirmed is None and (returned_alpha is None or np.all(returned_alpha==255)):
        from .roundtrip_registration import align_verified_matte, align_verified_white_layer
        confirmed=align_verified_matte(src,ret,data['regions'])
        if confirmed is None:
            confirmed=align_verified_white_layer(src,ret,data['regions'])
    if confirmed is None:
        try:a,report=align(src,ret,data['regions'])
        except ValueError as exc:
            from .roundtrip_translation_guide import suspect_white_return
            suspect=suspect_white_return(src,ret,data['regions'])
            note=(f' 白底预查发现 {len(suspect)} 处开放文字疑似被加上气泡框，请去掉新增框、保留斜排及原位置后再导入。'
                  if suspect else '')
            raise ValueError('回传图无法与本页可靠对齐。请确认选中同一页的完整画布，保留导出位置和透明或纯色背景。'+note+str(exc)) from exc
    else:a,report=confirmed
    cache=out/'02_配准预览'/f'{src_path.stem}.png'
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
    from .roundtrip_registration import LAYERED_RETURN
    layered = not is_project and registered.get('metrics',{}).get('origin') == LAYERED_RETURN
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
            registered['metrics']['bubble_matches'], automatic=auto_continuation,
            sparse_proof=registered['metrics'].get('proof')=='sparse_balloon_lines')
    elif grouped:
        final,mask,entries=apply_whole_areas(src,a,data['regions'],checked,coverage)
    elif seam_safe:
        final,mask,entries=apply(src,a,data['regions'],checked,coverage=coverage)
    else:
        final,mask,entries=apply(src,a,data['regions'],checked)
    if auto_continuation and seam_safe and coverage is not None:
        from .roundtrip_continuation import recover
        recover(src,a,final,mask,coverage,data['regions'],checked,entries)
    if grouped or seam_safe or layered:
        if (sha(exp)!=export_sha or sha(manifest)!=manifest_sha or sha(src_path)!=data['source_sha256']
                or sha(return_path)!=registered['return_sha256'] or sha(registered['path'])!=registered['aligned_sha256']):
            raise ValueError('回贴过程中输入已变化，未写入成品。')
    if is_project and (len(entries)!=len(reviews) or any(not r.get('real_inference') for r in entries)):
        raise RuntimeError('该页没有为全部已审核区域实际运行 LaMa，未写入结果。')
    if np.any(final[~mask]!=src[~mask]):raise ValueError('框外像素改变，已拒绝输出。')
    if not any(r['changed_px'] for r in entries):
        raise ValueError('未检测到有效字形变化；请检查页面和取样范围。')
    dst=out/'03_回贴成品'/f'{src_path.stem}.png'
    if dst.resolve() in {src_path.resolve(),return_path.resolve()}:
        raise ValueError('成品目录不能覆盖输入。')
    save_png(dst,final)
    save_document(dst.with_suffix('.json'),{'regions':entries,**({'pending':pending} if layered else {}),'outside_changed':0,'registration':registered['metrics'],'source_sha256':data['source_sha256'],'return_sha256':registered['return_sha256'],'aligned_sha256':registered['aligned_sha256'],
        'output_sha256':sha(dst),'review_scopes':[{k:r[k] for k in ('id','clear','donor','whole_area','whole_area_scope') if k in r} for r in reviews]})
    return dst
