#!/usr/bin/env python3
"""R9 review-only: local Koharu mask + existing LaMa + recovered MTU native CJK rasterizer.
Caller supplies confirmed transcription, registered source boxes and erase authority.
No OCR or network, no writes to existing project, no publication authority.
Run as separate process (isolated optional MTU imports)."""
from __future__ import annotations
import argparse, ast, importlib.util, json, os, sys, types
from pathlib import Path
import cv2, numpy as np

def load_renderer(root: Path, font: str):
    root=root.resolve()
    if not (root/'rendering/text_render/_render.py').is_file():raise ValueError('missing recovered MTU source')
    if 'manga_translator' in sys.modules:raise RuntimeError('run in a fresh isolated process')
    os.environ.setdefault('QT_QPA_PLATFORM','offscreen')
    def pkg(name,path):
        m=types.ModuleType(name);m.__path__=[str(path)];sys.modules[name]=m;return m
    pkg('manga_translator',root);pkg('manga_translator.rendering',root/'rendering');u=pkg('manga_translator.utils',root/'utils');u.BASE_PATH=str(root.parent)
    generic=root/'utils/generic.py';tree=ast.parse(generic.read_text());fn=next(x for x in tree.body if isinstance(x,ast.FunctionDef) and x.name=='parse_color')
    exec(compile(ast.Module(body=[fn],type_ignores=[]),str(generic),'exec'),u.__dict__)
    qt='PyQt6'
    if importlib.util.find_spec('PyQt6') is None:
        from PySide6 import QtCore,QtGui
        p=types.ModuleType('PyQt6');p.QtCore=QtCore;p.QtGui=QtGui;sys.modules.update({'PyQt6':p,'PyQt6.QtCore':QtCore,'PyQt6.QtGui':QtGui});qt='PySide6 compatibility'
    def unavailable(*a,**kw):raise RuntimeError('Western hyphenation unavailable in CJK-only probe')
    if importlib.util.find_spec('hyphen') is None:
        h=types.ModuleType('hyphen');d=types.ModuleType('hyphen.dictools');d.LANGUAGES=[];h.Hyphenator=unavailable;sys.modules.update({'hyphen':h,'hyphen.dictools':d})
    if importlib.util.find_spec('langcodes') is None:
        l=types.ModuleType('langcodes');l.standardize_tag=unavailable;sys.modules['langcodes']=l
    from manga_translator.rendering import text_render as tr
    from manga_translator.rendering.text_render import _glyphs
    if qt!='PyQt6':
        def alpha(im):return np.frombuffer(im.bits(),np.uint8).reshape(im.height(),im.bytesPerLine()//4,4)[:,:im.width(),3].copy()
        _glyphs._qimage_alpha_to_array=alpha
    tr.set_font(font)
    return tr,qt

def overlap_small(a,b):
    a,b=np.array(a,float),np.array(b,float)
    if a.shape!=(4,) or b.shape!=(4,) or not np.isfinite([a,b]).all():raise ValueError('invalid box')
    aw,ah=a[2:]-a[:2];bw,bh=b[2:]-b[:2]
    if min(aw,ah,bw,bh)<=0:return 0.
    x,y=np.maximum(0,np.minimum(a[2:],b[2:])-np.maximum(a[:2],b[:2]));return float(x*y/min(aw*ah,bw*bh))

def many_to_one_groups(target_boxes, source_boxes, threshold=.5):
    """MTU-style smaller-area overlap with ambiguity rejection; not semantic confirmation."""
    if not 0<threshold<=1:raise ValueError('invalid threshold')
    groups={i:[] for i in range(len(source_boxes))};ambiguous=[]
    for j,t in enumerate(target_boxes):
        hits=[(i,overlap_small(t,s)) for i,s in enumerate(source_boxes)];hits=[(i,r) for i,r in hits if r>=threshold]
        if len(hits)==1:groups[hits[0][0]].append(j)
        elif len(hits)>1:ambiguous.append(j)
    return {'groups':groups,'ambiguous_target':ambiguous,'review_required':True}

def normalize_direction(value):
    value={"v":"vertical","h":"horizontal"}.get(value,value)
    if value not in {"vertical","horizontal"}:raise ValueError("choose vertical or horizontal explicitly")
    return value

def render_text_for_direction(text,direction):
    # Rendering-only compatibility forms. Preserve each ellipsis, including doubled ones.
    if direction=="vertical":
        return text.translate(str.maketrans({"…":"︙","⋯":"︙","—":"︱"}))
    return text

def fit_text(renderer,text,box,stroke=.08,alignment='center',direction='vertical',*,fg=(0,0,0),bg=(255,255,255),line_spacing=1.,letter_spacing=1.):
    direction=normalize_direction(direction)
    if not isinstance(text,str) or not text.strip() or len(text)>1000:raise ValueError('invalid transcription')
    if alignment not in {'left','center','right'}:raise ValueError('invalid alignment')
    x0,y0,x1,y1=map(int,box);w,h=x1-x0,y1-y0
    if not (8<=w<=2048 and 8<=h<=2048 and 0<=stroke<=.4):raise ValueError('invalid layout bounds')
    text=text.replace('\r\n','\n').replace('\r','\n').replace('\n','[BR]')
    lines=text.split('[BR]')
    if any(not line.strip() for line in lines):raise ValueError('empty text column/line')
    if not all(len(c)==3 and all(isinstance(v,int) and 0<=v<=255 for v in c) for c in (fg,bg)) or not (.5<=line_spacing<=3 and .5<=letter_spacing<=3):raise ValueError('invalid style')
    extra={} if letter_spacing==1 else {'letter_spacing':letter_spacing}
    display=render_text_for_direction(text,direction)
    cross,main=(w,h) if direction=='vertical' else (h,w)
    hi=max(1,min(256,int(cross/len(lines)*1.3),int(main/max(map(len,lines))*1.4)))
    lo=1;best=None
    while lo<=hi:
        size=(lo+hi)//2
        if direction=='vertical':
            rgba=renderer.put_text_vertical(size,display,h,alignment,tuple(fg),tuple(bg),line_spacing,stroke_width=stroke,**extra)
        else:
            rgba=renderer.put_text_horizontal(size,display,w,h,alignment,False,tuple(fg),tuple(bg),lang='zh_CN',hyphenate=False,line_spacing=line_spacing,stroke_width=stroke,**extra)
        if rgba is not None and rgba.ndim==3 and rgba.shape[2]==4 and rgba.shape[0]<=h and rgba.shape[1]<=w and rgba[:,:,3].any():
            best=(size,rgba);lo=size+1
        else:hi=size-1
    if best is None:raise ValueError('cannot fit text')
    size,rgba=best;rh,rw=rgba.shape[:2];x=x0+(w-rw)//2;y=y0+(h-rh)//2
    return rgba,(x,y),size

def fit_vertical(renderer,text,box,stroke=.08,alignment='center'):
    return fit_text(renderer,text,box,stroke,alignment,'vertical')

def composite_rgba(clean,rgba,xy):
    if clean.ndim!=3 or clean.shape[2]!=3 or rgba.ndim!=3 or rgba.shape[2]!=4:raise ValueError('invalid raster')
    x,y=xy;h,w=rgba.shape[:2]
    if x<0 or y<0 or x+w>clean.shape[1] or y+h>clean.shape[0]:raise ValueError('ink exceeds canvas')
    result=clean.copy();a=rgba[:,:,3:4].astype(np.float32)/255.;result[y:y+h,x:x+w]=np.rint(result[y:y+h,x:x+w]*(1-a)+rgba[:,:,:3]*a).astype(np.uint8)
    mask=np.zeros(clean.shape[:2],np.uint8);mask[y:y+h,x:x+w]=rgba[:,:,3];return result,mask

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--mtu-source',type=Path,required=True);p.add_argument('--target',type=Path,required=True);p.add_argument('--erase',type=Path,required=True);p.add_argument('--regions',type=Path,required=True);repair=p.add_mutually_exclusive_group(required=True);repair.add_argument('--weights',type=Path);repair.add_argument('--clean',type=Path);p.add_argument('--direction',choices=['source','vertical','horizontal'],default='source');p.add_argument('--output',type=Path,required=True);p.add_argument('--font',required=True);a=p.parse_args()
    from PIL import Image
    import hashlib,time
    target=np.array(Image.open(a.target).convert('RGB'));erase=np.array(Image.open(a.erase).convert('L'))
    if erase.shape!=target.shape[:2] or not 0<(erase>=128).sum()<.65*erase.size:raise ValueError('invalid erase mask')
    regions=json.loads(a.regions.read_text());
    if not regions:raise ValueError('no confirmed region')
    for r in regions:
        if r.get('confirmed') is not True:raise ValueError('unconfirmed text or geometry')
        x0,y0,x1,y1=map(int,r['box'])
        if not 0<=x0<x1<=target.shape[1] or not 0<=y0<y1<=target.shape[0]:raise ValueError('invalid region')
    a.output.mkdir(parents=True,exist_ok=False)
    start=time.monotonic()
    if a.clean:
        clean=np.array(Image.open(a.clean).convert('RGB'));receipt={'real_inference':False,'reused_clean':True}
        Image.fromarray(clean).save(a.output/'clean.png')
    else:
        from lama_manga_runner import run
        receipt=run(a.target,a.erase,a.output/'clean.png',a.weights,device_name='cpu')
        if not receipt.get('real_inference'):raise RuntimeError('LaMa inference missing')
        clean=np.array(Image.open(a.output/'clean.png').convert('RGB'))
    if clean.shape!=target.shape:raise ValueError('clean image dimensions differ')
    if not np.array_equal(clean[erase<128],target[erase<128]):raise RuntimeError('repair exceeded mask')
    tr,qt=load_renderer(a.mtu_source,a.font);result=clean.copy();ink=np.zeros(erase.shape,np.uint8);rows=[]
    for r in regions:
        direction=normalize_direction(r.get('direction','vertical') if a.direction=='source' else a.direction)
        rgba,xy,size=fit_text(tr,r['text'],r['box'],r.get('stroke',.08),r.get('alignment','center'),direction,fg=r.get('fg',(0,0,0)),bg=r.get('bg',(255,255,255)),line_spacing=r.get('line_spacing',1.),letter_spacing=r.get('letter_spacing',1.));result,m=composite_rgba(result,rgba,xy)
        if np.any((ink>0)&(m>0)):raise RuntimeError('overlapping rendered regions')
        ink=np.maximum(ink,m);rows.append(dict(box=r['box'],text=r['text'],direction=direction,font_size=size,ink_pixels=int((m>0).sum()),origin=r.get('origin','manual'),mtu_index=r.get('mtu_index'),fg=r.get('fg',[0,0,0]),bg=r.get('bg',[255,255,255]),line_spacing=r.get('line_spacing',1.),letter_spacing=r.get('letter_spacing',1.)))
    authority=(erase>=128)|(ink>0)
    if not np.array_equal(result[~authority],target[~authority]):raise RuntimeError('outside authority write')
    for name,img in [('result',result),('ink',ink),('erase',erase)]:Image.fromarray(img).save(a.output/(name+'.png'))
    (a.output/'receipt.json').write_text(json.dumps(dict(model=receipt,qt=qt,font=a.font,regions=rows,review_required=True,publication_authority=False,ocr=False,source_sha256=hashlib.sha256((a.mtu_source/'rendering/text_render/_render.py').read_bytes()).hexdigest(),outside_authority_changed=int(np.any(result!=target,2)[~authority].sum()),seconds=time.monotonic()-start),ensure_ascii=False,indent=2))
if __name__=='__main__':main()
