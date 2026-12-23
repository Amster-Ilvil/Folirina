"""Exact rendered ink layers for a saved direct result.

Detection and extraction choose the ink once. Reopening a result is not
allowed to reinterpret the detector rectangles or change its saved masks.
"""
from __future__ import annotations

import hashlib
import io
import json
import os
from pathlib import Path
from shutil import copyfile
import tempfile
from zipfile import BadZipFile, ZipFile

import numpy as np

from . import roundtrip_service as service

VERSION = 1


def archive_path(root, result):
    return service.workspace_sidecar(root, result, suffix='.npz')


def _layer(box, alpha, rgb, anchor):
    return (list(map(int,box)), np.asarray(alpha,dtype=np.float32),
            np.asarray(rgb,dtype=np.uint8),list(map(float,anchor)))


def from_page(prepared, owners, allocation, donor, regions, edits, entries):
    from .roundtrip_live_layout import _covered_sfx_owner
    alpha=prepared['direct_alpha']; rgb=prepared['direct_rgb']
    valid={entry['id'] for entry in entries}
    aliases={k:v for k,v in prepared.get('caption_owners',{}).items() if v in valid}
    fill_owners={}
    layers={}
    for entry in entries:
        key=entry['id']
        styled=prepared.get('styled_ink_layers',{}).get(key)
        if styled is not None:
            layers[key]=raw_alpha(styled)
            continue
        selected=(owners==allocation.get(key,-1))&(alpha>0)
        if not selected.any():continue
        yy,xx=np.nonzero(selected)
        x,y,u,v=int(xx.min()),int(yy.min()),int(xx.max()+1),int(yy.max()+1)
        c=np.s_[y:v,x:u]
        layers[key]=_layer([x,y,u,v],alpha[c]*selected[c],rgb[c],
                           entry.get('paste_anchor_xy',((x+u)/2,(y+v)/2)))
        parent=_covered_sfx_owner(donor,prepared,owners,allocation,regions,edits,key)
        if parent in valid and parent!=key:fill_owners[key]=parent
    base={k:raw_alpha(r) for k,r in prepared.get('base_ink_layers',{}).items() if k in valid}
    return dict(shape=alpha.shape,layers=layers,protected=prepared['direct_protected'],
                aliases=aliases,fill_owners=fill_owners,base=base,
                strokes={k:r for k,r in prepared.get('stroke_base_layers',{}).items() if k in layers})


def raw_alpha(raw):
    return _layer(raw['box_xyxy'],raw['alpha'],raw['rgb'],raw['anchor_xy'])


def same_core(before,after):
    if before is None:return True
    if after is None:return False
    def view(r):
        (x,y,_,_),a,c,_=r
        ys,xs=np.nonzero(a>0)
        return ys+y,xs+x,a[ys,xs],c[ys,xs]
    return all(np.array_equal(a,b) for a,b in zip(view(before),view(after)))


def with_edit(archive, state, removed=()):
    removed=set(removed)
    layers={k:v for k,v in archive['layers'].items() if k not in removed}
    base={k:v for k,v in archive.get('base',{}).items() if k not in removed}
    if state.get('raw_alpha') is not None:base[state['key']]=state['raw_alpha']
    strokes={k:v for k,v in archive.get('strokes',{}).items() if k not in removed}
    if 'stroke_base' in state:
        if state['stroke_base'] is None:strokes.pop(state['key'],None)
        else:strokes[state['key']]=state['stroke_base']
    x,y,u,v=state['box']
    layers[state['key']]=_layer(state['box'],state['alpha'],state['rgb'],
                                state.get('anchor_xy',((x+u)/2,(y+v)/2)))
    aliases=dict(archive['aliases'])
    aliases.update({key:state['key'] for key in removed})
    return dict(archive,layers=layers,aliases=aliases,base=base,strokes=strokes)


def encode(archive):
    h,w=archive['shape']
    arrays={'p':np.packbits(archive['protected'].reshape(-1))}
    def store(prefix,layers):
        entries=[]
        for i,key in enumerate(sorted(layers)):
            box,alpha,rgb,anchor=layers[key]
            entries.append([key,box,anchor])
            arrays[f'{prefix}a{i}']=alpha
            arrays[f'{prefix}c{i}']=rgb
        return entries
    entries=store('',archive['layers'])
    base=store('b',archive.get('base',{}))
    masks=('glyph_seed','authority','topology','counter_mask')
    planes=('alpha','rgb',*masks)
    strokes=[]
    for i,(key,r) in enumerate(sorted(archive.get('strokes',{}).items())):
        strokes.append([key,r['box_xyxy'],r['anchor_xy'],int(r['default_width']),bool(r.get('auto_inner'))])
        for k in planes:
            a=r.get(k)
            if a is None:a=np.zeros(r['alpha'].shape,bool)
            if k in masks:a=np.asarray(a,dtype=bool)
            arrays[f's{i}{k}']=a
    arrays['m']=np.frombuffer(json.dumps(dict(v=VERSION,shape=[h,w],layers=entries,base=base,strokes=strokes,
                    aliases=archive['aliases'],fill_owners=archive['fill_owners']),
                    ensure_ascii=False,separators=(',',':')).encode(),dtype=np.uint8)
    with io.BytesIO() as file:
        np.savez_compressed(file,**arrays)
        return file.getvalue()


def decode(data, shape, valid):
    h,w=shape
    with ZipFile(io.BytesIO(data)) as z:
        info=z.infolist()
        if len(info)>2+10*len(valid) or len({i.filename for i in info})!=len(info):
            raise ValueError('译字层记录数量异常。')
        if sum(i.file_size for i in info)>max(1_000_000,80*h*w+4096*len(valid)):
            raise ValueError('译字层记录超出页面大小。')
    with np.load(io.BytesIO(data),allow_pickle=False) as z:
        meta=json.loads(z['m'].tobytes())
        if meta['v']!=VERSION or tuple(meta['shape'])!=(h,w):
            raise ValueError('译字层记录与页面尺寸不符。')
        p=z['p']
        if p.dtype!=np.uint8 or p.shape!=((h*w+7)//8,):
            raise ValueError('译字层保护范围无效。')
        protected=np.unpackbits(p,count=h*w).reshape(h,w).astype(bool)
        def read_layers(prefix,entries):
            layers={}
            for i,(key,box,anchor) in enumerate(entries):
                x,y,u,v=box
                a,c=z[f'{prefix}a{i}'],z[f'{prefix}c{i}']
                if (key not in valid or key in layers or any(type(n) is not int for n in box)
                        or not (0<=x<u<=w and 0<=y<v<=h)
                        or a.shape!=(v-y,u-x) or a.dtype!=np.float32
                        or c.dtype!=np.uint8 or c.shape!=a.shape+(3,)
                        or not np.isfinite(a).all() or a.min()<0 or a.max()>1
                        or len(anchor)!=2 or not (0<=anchor[0]<=w and 0<=anchor[1]<=h)):
                    raise ValueError('译字独立图层数据不符。')
                layers[key]=(box,a,c,anchor)
            return layers
        layers=read_layers('',meta['layers'])
        base=read_layers('b',meta.get('base',[]))
        strokes={}
        for i,(key,box,anchor,width,auto_inner) in enumerate(meta.get('strokes',[])):
            x,y,u,v=box
            if (key not in layers or key in strokes or any(type(n) is not int for n in box)
                    or not (0<=x<u<=w and 0<=y<v<=h)
                    or type(width) is not int or not 0<=width<=16
                    or type(auto_inner) is not bool or len(anchor)!=2
                    or not (0<=anchor[0]<=w and 0<=anchor[1]<=h)):
                raise ValueError('保存的描边图层数据不符。')
            r=dict(box_xyxy=box,anchor_xy=anchor,default_width=width,auto_inner=auto_inner)
            for k in ('alpha','rgb','glyph_seed','authority','topology','counter_mask'):
                a=z[f's{i}{k}']
                local_shape=(v-y,u-x)
                if a.shape!=(local_shape+(3,) if k=="rgb" else local_shape):
                    raise ValueError('保存的描边图层尺寸不符。')
                if a.dtype!=dict(alpha=np.float32,rgb=np.uint8).get(k,bool):
                    raise ValueError('保存的描边图层格式不符。')
                if k=='alpha' and (not np.isfinite(a).all() or a.min()<0 or a.max()>1):
                    raise ValueError('保存的描边透明度不符。')
                r[k]=a
            strokes[key]=r
    if not all(isinstance(k,str) and v in valid for m in ('aliases','fill_owners')
               for k,v in meta[m].items()):
        raise ValueError('译字归属记录不符。')
    return dict(shape=shape,layers=layers,base=base,strokes=strokes,protected=protected,aliases=meta['aliases'],
                fill_owners=meta['fill_owners'])


def load(root, dst, receipt, shape):
    digest=receipt.get('direct_layers_sha256')
    if digest is None:return None,None
    try:
        p=archive_path(root,dst)
        with p.open('rb') as f:data=f.read(min(128_000_000,48*shape[0]*shape[1]+1_000_000)+1)
        if hashlib.sha256(data).hexdigest()!=digest:raise ValueError('译字层校验失败。')
        return p,decode(data,shape,{e['id'] for e in receipt['regions']})
    except (OSError,KeyError,TypeError,ValueError,BadZipFile) as exc:
        raise ValueError('独立译字层有变更或损坏。请另存新版回贴；旧成品未改。') from exc


def checksum(data):
    return hashlib.sha256(data).hexdigest()


def commit(root,frame,dst,receipt_path,receipt,*,record_path=None,record=None,archive=None,
           stopped=lambda:False,check=lambda:None,png_compression=6):
    """Stage a complete result revision; safely roll back raised I/O failures."""
    with tempfile.TemporaryDirectory(prefix='.译字成品-',dir=root) as tmp:
        staged=Path(tmp);png=staged/'result.png'
        service.save_png(png,frame,compress_level=png_compression)
        digest=service.sha(png);receipt['output_sha256']=digest
        changes=[(png,dst)]
        if archive is not None:
            blob=encode(archive)
            path=staged/'layers.npz';path.write_bytes(blob)
            receipt['direct_layers_sha256']=checksum(blob)
            changes.append((path,archive_path(root,dst)))
        r=staged/'receipt.json';service.save_document(r,receipt)
        changes.append((r,receipt_path))
        if record_path is not None:
            record['direct_output_sha256' if receipt.get('skipped_region_checks') else 'output_sha256']=digest
            v=staged/'review.json';service.save_document(v,record)
            changes.append((v,record_path))
        backups=[]
        for i,(_,target) in enumerate(changes):
            target.parent.mkdir(parents=True,exist_ok=True)
            if target.exists():
                backup=staged/f'backup-{i}';copyfile(target,backup)
            else:
                backup=None
            backups.append(backup)
        check()
        if stopped():return None
        moved=0
        try:
            for fresh,target in changes:
                os.replace(fresh,target);moved+=1
        except OSError:
            for i in reversed(range(moved)):
                if backups[i] is not None:os.replace(backups[i],changes[i][1])
                else:changes[i][1].unlink(missing_ok=True)
            raise
    return {target:service.sha(target) for _,target in changes}
