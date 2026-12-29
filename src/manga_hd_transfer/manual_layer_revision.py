"""Non-destructive text/repair revision in the append-only quick-review journal.
A revision is bound to the original background, and refuses later overlaps.
The raster snapshot is lossless and replayable even on machines without the font.
"""
from __future__ import annotations
import base64, hashlib, uuid
import cv2
import numpy as np
from .manual_reletter import patch_action, decode_patch
from .manual_raster import selection_mask, bitmap_selection


def attach_text_layer(action, rgba, style):
    # Store the independent transparent glyph raster as well as the editable recipe.
    ok, data = cv2.imencode('.png', cv2.cvtColor(rgba, cv2.COLOR_RGBA2BGRA))
    if not ok: raise ValueError('文字图层编码失败')
    raw = data.tobytes()
    return {**action, 'editable_layer': {'id':uuid.uuid4().hex, 'type':'text', 'style':style,
            'rgba_png':base64.b64encode(raw).decode('ascii'), 'rgba_sha256':hashlib.sha256(raw).hexdigest()}}


def visible_layers(book):
    e=book.entry(); latest={}
    for i,a in enumerate(e['actions'][:e['cursor']]):
        layer=a.get('editable_layer')
        if layer and layer.get('type')=='text': latest[layer['id']]=(i,a)
    return [(i,a) for i,a in latest.values() if not a['editable_layer'].get('deleted')]


def revision_context(book, index):
    e=book.entry(); active=e['actions'][:e['cursor']]
    if not 0<=index<len(active):raise ValueError('编辑层已失效')
    old=active[index];layer=old.get('editable_layer')
    if not layer:raise ValueError('此旧版像素补丁没有可编辑参数')
    lid=layer['id'];origin=next(i for i,a in enumerate(active) if a.get('editable_layer',{}).get('id')==lid)
    if any(a.get('editable_layer',{}).get('id')==lid for a in active[index+1:]):raise ValueError('请选择最新版本的图层')
    # A full rectangular authorization is deliberately conservative for text.
    x,y,u,v=map(int,old['box']); mask=np.zeros(book.valid.shape,bool);mask[y:v,x:u]=True
    for a in active[index+1:]:
        if np.any(book._action_mask(a)&mask):raise ValueError('后续修复与该文字层重叠；请先撤销重叠编辑，避免覆盖')
    original=book.render({**e,'cursor':origin})
    return original,old


def revise_text(book,index,new_action):
    original,old=revision_context(book,index);layer=old['editable_layer'];new_layer=new_action.get('editable_layer',{})
    if layer.get('type')!='text' or new_layer.get('type')!='text' or new_action['box']!=old['box']:raise ValueError('文字修改必须留在原授权文字框内')
    x,y,u,v=old['box'];expected=hashlib.sha256(original[y:v,x:u].tobytes()).hexdigest()
    if new_action['before_sha256']!=expected:raise ValueError('文字层底图已改变，请重新预览')
    patch=decode_patch(new_action,original.shape);current=book.render()
    action=patch_action(current,old['box'],patch,new_action['text']);action['editable_layer']={**new_layer,'id':layer['id']};action['revision_of']=index
    return book.edit(action)


def delete_text(book,index):
    """Hide the independent glyph layer by appending a reversible transparent revision."""
    original,old=revision_context(book,index);x,y,u,v=map(int,old['box']);bg=original[y:v,x:u].copy()
    action=attach_text_layer(patch_action(original,old['box'],bg,''),np.zeros((v-y,u-x,4),np.uint8),{**old['editable_layer']['style'],'text':''})
    action['editable_layer']['deleted']=True
    return revise_text(book,index,action)


def local_check(before,after,selection):
    """Pixel-scope check, not OCR or semantic QA, and never approval."""
    if before.shape!=after.shape:raise ValueError('修复前后尺寸不一致')
    m=selection_mask(before.shape,selection);changed=np.any(before!=after,axis=2)
    return {'selected_pixels':int(m.sum()),'changed_pixels':int(changed.sum()),'outside_pixels':int((changed&~m).sum()),'unchanged_in_selection':int((m&~changed).sum())}


def layer_rgba(action):
    layer=action.get('editable_layer') if isinstance(action,dict) else None
    if not isinstance(layer,dict):
        raise ValueError('文字层记录缺失或格式错误')
    style=layer.get('style')
    if not isinstance(style,dict) or 'text' not in style:
        raise ValueError('文字层 style 缺少 text，记录不完整')
    x,y,u,v=map(int,action['box']);enc=layer['rgba_png']
    if not isinstance(enc,str) or len(enc)>6_000_000 or (u-x)*(v-y)>1_000_000:raise ValueError('透明文字层数据过大')
    raw=base64.b64decode(enc,validate=True)
    if hashlib.sha256(raw).hexdigest()!=layer['rgba_sha256'] or raw[:8]!=b'\x89PNG\r\n\x1a\n' or len(raw)<33 or int.from_bytes(raw[16:20],'big')!=u-x or int.from_bytes(raw[20:24],'big')!=v-y:raise ValueError('透明文字层校验失败')
    a=cv2.imdecode(np.frombuffer(raw,np.uint8),cv2.IMREAD_UNCHANGED)
    if a is None or a.dtype!=np.uint8 or a.shape!=(v-y,u-x,4):raise ValueError('透明文字层格式错误')
    if layer.get('type')!='text' or layer['style']['text']!=action['text']:raise ValueError('文字层参数与记录不一致')
    return a


def compose_text_layer(background, action):
    bgra=layer_rgba(action);alpha=bgra[:,:,3,None].astype(np.uint32)
    if background.shape!=bgra[:,:,:3].shape:raise ValueError('文字层背景尺寸不一致')
    return ((background.astype(np.uint32)*(255-alpha)+bgra[:,:,:3].astype(np.uint32)*alpha+127)//255).astype(np.uint8)


def visible_repairs(book):
    e=book.entry();latest={}
    for i,a in enumerate(e['actions'][:e['cursor']]):
        if a.get('repair_id'):latest[a['repair_id']]=(i,a)
    return list(latest.values())


def repair_context(book,index):
    e=book.entry();active=e['actions'][:e['cursor']]
    if not 0<=index<len(active) or not active[index].get('repair_id'):raise ValueError('无可重跑的局部修复记录')
    old=active[index];rid=old['repair_id'];origin=next(i for i,a in enumerate(active) if a.get('repair_id')==rid)
    if any(a.get('repair_id')==rid for a in active[index+1:]):raise ValueError('请选择最新修复版本')
    # Original source and repair selection must be reused, not stale patched pixels.
    mask=book._action_mask(old)
    if any(np.any(book._action_mask(a)&mask) for a in active[index+1:]):raise ValueError('后续编辑与修复蒙版重叠，请先撤销冲突操作')
    return book.render({**e,'cursor':origin}),old


def revise_repair(book,index,new_action):
    original,old=repair_context(book,index);before=book.render();mask=book._action_mask(old);new_mask=book._action_mask(new_action)
    if not np.array_equal(mask,new_mask) or old['box']!=new_action['box']:raise ValueError('局部重跑必须使用原蒙版；请新建操作以扩展区域')
    from .manual_raster import apply_action
    candidate=apply_action(original,new_action);x,y,u,v=old['box'];patch=before[y:v,x:u].copy();m=mask[y:v,x:u];patch[m]=candidate[y:v,x:u][m]
    action=patch_action(before,old['box'],patch,'');action.update(kind='manual_raster',operation=new_action['operation'],selection=old['selection'],opacity=new_action['opacity'],repair_id=old['repair_id'],repair_recipe=new_action['repair_recipe'],revision_of=index)
    if 'lama_diagnostics' in new_action:action['lama_diagnostics']=new_action['lama_diagnostics']
    if 'texture_diagnostics' in new_action:action['texture_diagnostics']=new_action['texture_diagnostics']
    if 'exemplar_diagnostics' in new_action:action['exemplar_diagnostics']=new_action['exemplar_diagnostics']
    return book.edit(action)
