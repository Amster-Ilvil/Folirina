"""Read-only bridge for saved MTU OCR/review rows. No detection, OCR or publish."""
from __future__ import annotations
import math
from pathlib import Path
import numpy as np
from .structured_pairing import _iou


def _rgb(value, default):
    if isinstance(value, str) and len(value) == 7 and value.startswith('#'):
        try: return [int(value[i:i+2],16) for i in (1,3,5)]
        except ValueError: pass
    if isinstance(value,(list,tuple)) and len(value)==3 and all(isinstance(x,(int,float)) and math.isfinite(x) and 0<=x<=255 for x in value):
        return [round(x) for x in value]
    return list(default)


def native_rows(payload, shape, saved=None):
    """MTU rows use TARGET coordinates. Prefer effective saved review over OCR.
    Never guess text from the original JP field. Reject unsupported rotated rows.
    Each imported row is unconfirmed, even if the historical result was reviewed.
    """
    rows=payload.get('regions') if isinstance(payload,dict) else payload
    if not isinstance(rows,list) or not rows or len(rows)>2000: raise ValueError('无有效 MTU regions 数据')
    saved=saved or {};h,w=shape[:2];result=[];issues=[]
    for i,base in enumerate(rows):
        try:
            if not isinstance(base,dict): raise ValueError('文字框不是对象')
            entry=saved.get(str(i),{})
            row={**base,**entry.get('region',{})}
            text=entry.get('text',row.get('translation') or row.get('translation_raw'))
            if not isinstance(text,str) or not text.strip(): raise ValueError('缺少中文 translation')
            if len(text)>1000: raise ValueError('文字过长')
            # Plain text only; rich styles require the original MTU editor.
            if abs(float(row.get('angle',0)))>0.1: raise ValueError('旋转框请使用原生 MTU 编辑器')
            rect=row.get('render_box_rect_local')
            if rect is not None:
                rect=np.asarray(rect,float);center=np.asarray(row.get('center'),float)
                if rect.shape!=(4,) or center.shape!=(2,): raise ValueError('无效 MTU 渲染框')
                box=rect+np.tile(center,2)
            else:
                pts=np.asarray(row.get('lines'),float).reshape(-1,2)
                if len(pts)<4: raise ValueError('无效 MTU 文字行')
                box=np.r_[pts.min(0),pts.max(0)]
            if not np.isfinite(box).all(): raise ValueError('无效坐标')
            x,y,u,v=box
            if not 0<=x<u<=w or not 0<=y<v<=h: raise ValueError('文字框越界，不能自动截断')
            direction={'v':'vertical','h':'horizontal'}.get(row.get('direction'),row.get('direction'))
            if direction not in ('vertical','horizontal'): raise ValueError('方向未确认，请使用原生编辑器')
            stroke=float(row.get('stroke_width',.08));spacing=float(row.get('line_spacing',1) or 1);letter=float(row.get('letter_spacing',1) or 1)
            if not (0<=stroke<=.4 and .5<=spacing<=3 and .5<=letter<=3): raise ValueError('样式超出候选支持范围')
            align=row.get('alignment','center');align=align if align in ('left','center','right') else 'center'
            result.append(dict(confirmed=False,box=[math.floor(x),math.floor(y),math.ceil(u),math.ceil(v)],text=text.replace('\r\n','\n').replace('\r','\n').replace('\n','[BR]'),direction=direction,stroke=stroke,alignment=align,fg=_rgb(row.get('fg_colors',row.get('font_color',row.get('fg_color'))),(0,0,0)),bg=_rgb(row.get('bg_colors',row.get('bg_color')),(255,255,255)),line_spacing=spacing,letter_spacing=letter,mtu_index=i,origin='mtu_saved_review' if entry else 'mtu_translation',original_font=str(row.get('font_family','')),original_font_size=row.get('font_size')))
        except (ValueError,TypeError,KeyError,OverflowError) as exc: issues.append(f'框 {i+1}: {exc}')
    return result,issues


def from_workspace(root,target):
    """Read only the current generation and verify exact target identity."""
    from .io_utils import read_image
    from .modes.mtu_replace.text_review import load_text_boxes
    root=Path(root)
    if not np.array_equal(read_image(root/'target_original.png'),target): raise ValueError('MTU 原图与当前页不同')
    rows,edits,_,_=load_text_boxes(root)
    return native_rows(rows,target.shape,edits)


def bind_to_koharu(native,candidates):
    """Mutual unique geometric overlap. Keep exact cached coords; never confirm."""
    result=[dict(r) for r in candidates];issues=[];hits={}
    for i,row in enumerate(native):
        ranking=sorted(((_iou(row['box'],r['box']),j) for j,r in enumerate(candidates)),reverse=True)
        if ranking and ranking[0][0]>=.5 and (len(ranking)==1 or ranking[0][0]-ranking[1][0]>=.15):
            hits.setdefault(ranking[0][1],[]).append(i)
        else: issues.append(f'MTU 框 {row["mtu_index"]+1}: 无唯一 Koharu 几何匹配')
    for j,indices in hits.items():
        if len(indices)!=1:
            issues.append(f'Koharu 框 {j+1}: 多个 MTU 框冲突');continue
        row=native[indices[0]];result[j]={**row,**{k:result[j][k] for k in ('box','target_id','source_id')},'confirmed':False}
    return result,issues
