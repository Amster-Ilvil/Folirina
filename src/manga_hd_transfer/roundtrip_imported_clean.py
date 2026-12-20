"""Manual, page-local clean plate import; no external application integration."""
import json
import re
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

from . import roundtrip_service as service

SECTION = '08_手动清底图'
SUPPORTED = {'PNG', 'JPEG', 'WEBP', 'TIFF'}


def _path(root,name):
    base=Path(root).resolve()
    folder=base/SECTION
    candidate=folder/name
    if folder.is_symlink() or candidate.is_symlink():
        raise ValueError('工作区的手动清底图目录或记录不能使用符号链接。')
    return service.workspace_path(base,Path(SECTION)/name)


def marker(root, src):
    return _path(root,f'{Path(src).stem}.json')


def load(src, root):
    src = Path(src)
    record = marker(root, src)
    if not record.exists():return None
    data = json.loads(record.read_text(encoding='utf-8'))
    digest = data.get('sha256', '') if isinstance(data,dict) else ''
    if not re.fullmatch(r'[0-9a-f]{64}',digest) or data.get('source_sha256') != service.sha(src):
        raise ValueError('手动清底图与当前原图不匹配，请重新导入或取消使用。')
    plate = _path(root,f'{src.stem}-{digest}.png')
    if not plate.is_file() or service.sha(plate) != digest:
        raise ValueError('工作区清底图已变化，请重新导入或取消使用。')
    return dict(path=plate,sha256=digest,marker=record,marker_sha256=service.sha(record))


def import_page(src, chosen, root, *, stopped=lambda:False):
    src,chosen=map(Path,(src,chosen))
    if src.resolve() == chosen.resolve():
        raise ValueError('请选择另存的清底整页，不要选当前原图文件。')
    source_hash = service.sha(src)
    with Image.open(src) as image:
        # Same visual coordinates as the extraction renderer.
        orientation=image.getexif().get(274,1)
        w,h=image.size[::-1] if orientation in {5,6,7,8} else image.size
    with Image.open(chosen) as image:
        if image.format not in SUPPORTED or getattr(image,'n_frames',1)!=1:
            raise ValueError('请选择单张 PNG、JPEG、WebP 或 TIFF 清底整页。')
        orientation=image.getexif().get(274,1)
        size=image.size[::-1] if orientation in {5,6,7,8} else image.size
        if size!=(w,h):
            raise ValueError(f'清底图尺寸为 {size[0]}×{size[1]}，原图为 {w}×{h}。请按原尺寸导出，不缩放、不裁切。')
        image=ImageOps.exif_transpose(image)
        if ('A' in image.getbands() or 'transparency' in image.info) and image.convert('RGBA').getchannel('A').getextrema()!=(255,255):
            raise ValueError('清底图有透明像素；需要完整、不透明的清底整页。')
        pixels=np.array(image.convert('RGB'))
    if stopped():return None
    # Stage on the project volume; activate by atomically replacing the manifest.
    import tempfile,os
    record=marker(root,src)
    record.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='.clean-',dir=record.parent) as tmp:
        staged=Path(tmp)/'plate.png'
        service.save_png(staged,pixels)
        digest=service.sha(staged)
        plate=service.workspace_path(root,Path(SECTION)/f'{src.stem}-{digest}.png')
        if plate.resolve() in {src.resolve(),chosen.resolve()}:
            if not plate.is_file() or service.sha(plate)!=digest:raise ValueError('不能覆盖输入文件。')
        elif not plate.exists():
            plate.parent.mkdir(parents=True,exist_ok=True)
            os.replace(staged,plate)
        elif service.sha(plate)!=digest:
            raise ValueError('工作区同名清底图的内容已变化，不能覆盖。')
    if service.sha(src)!=source_hash:
        raise ValueError('导入期间原图已变化，未启用这张清底图。')
    if stopped():return None
    service.save_document(record,dict(source_sha256=source_hash,sha256=digest,width=w,height=h))
    return load(src,root)


def clear(src,root):
    # Clearing a choice must never delete the user's input or saved plate.
    marker(root,src).unlink(missing_ok=True)


def output_matches(src,root,output):
    try:
        plate=load(src,root)
        receipt=service.workspace_sidecar(root,output)
        recorded=json.loads(receipt.read_text(encoding='utf-8')).get('imported_clean_sha256') if receipt.is_file() else None
        return recorded==(plate['sha256'] if plate else None)
    except (OSError,ValueError,TypeError,AttributeError):
        return False


def match_batch(sources, selected):
    """Plan independent imports in queue order; never pair by file order or size."""
    from collections import defaultdict
    from unicodedata import normalize

    def key(stem):
        return normalize('NFC', stem).casefold()

    suffixes={'.png','.jpg','.jpeg','.webp','.tif','.tiff'}
    # Some exporters retain the input extension or append a named variant.
    # Strip at most these known suffixes, never normalize page numbers.
    variant=re.compile(r'[ _.-]+(?:clean(?:ed|[-_ ]?plate)?|inpainted|清底图?|修复图?)$')
    by_stem=defaultdict(list)
    for page, src in sources.items():
        by_stem[key(Path(src).stem)].append(page)
    by_page=defaultdict(list)
    issues=[]
    seen=set()
    for choice in selected:
        p=Path(choice)
        identity=p.resolve()
        if identity in seen:
            continue
        seen.add(identity)
        if p.name.startswith('._') or p.suffix.casefold() not in suffixes or not p.is_file():
            issues.append(f'{p.name}：不是可导入的清底图文件。')
            continue
        name=key(p.stem)
        targets=by_stem.get(name)
        if not targets:
            # Prefer an exact original basename to any variant.
            base=variant.sub('',name)
            ext=Path(base).suffix
            candidates={base,base[:-len(ext)]} if ext in suffixes else {base}
            targets=[page for candidate in candidates for page in by_stem.get(candidate,())]
        if not targets:
            issues.append(f'{p.name}：找不到同名原图。')
        elif len(targets)!=1:
            issues.append(f'{p.name}：能匹配多个原图，未导入。')
        elif Path(sources[targets[0]]).resolve()==identity:
            issues.append(f'{p.name}：这是原图，请选择另存的清底图。')
        else:
            by_page[targets[0]].append(p)
    jobs=[]
    for page,src in sources.items():
        copies=by_page.get(page,())
        if len(copies)==1:
            jobs.append((page,(src,copies[0])))
        elif copies:
            names='、'.join(p.name for p in copies)
            issues.append(f'{Path(src).name}：收到多张对应清底图（{names}），本页未导入。')
    return jobs,issues
