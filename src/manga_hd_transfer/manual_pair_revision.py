"""Rebase an adjacent repair + source-ink pair without erasing its lettering.
Legacy opaque edits cannot be decomposed. Reject overlapping unrelated edits;
append a verified native patch with the two independent recipes and PNGs.
"""
import numpy as np
from .manual_raster import apply_action, bitmap_selection, selection_mask
from .manual_reletter import patch_action
from .manual_ink_transfer import ink_transfer,rebase_ink
from .manual_smart_select import review_foreground


def pair_indices(book):
    e=book.entry(); active=e['actions'][:e['cursor']]
    return [i for i in range(len(active)-1) if active[i].get('repair_id') and active[i+1].get('operation')=='source_ink' and active[i+1].get('ink_transfer_recipe')]


def regenerate_ink(book,bg,old):
    if 'ink_planes' in old:return rebase_ink(bg,old)
    recipe=dict(old['ink_transfer_recipe']);auth=recipe.pop('authorization')
    return ink_transfer(bg,book.images['source'],auth,support=None if recipe.get('manual_support') else review_foreground(book,'source'),valid=book.valid,**recipe)


def context(book,index):
    e=book.entry();active=e['actions'][:e['cursor']]
    if index not in pair_indices(book):raise ValueError('请选择相邻的背景修复与中文字形层')
    bg,ink=active[index:index+2];original=book.render({**e,'cursor':index});auth=ink['ink_transfer_recipe']['authorization']
    scope=book._action_mask(bg)|selection_mask(original.shape,auth)
    latest=index+1
    for j,a in enumerate(active[index+2:],index+2):
        if a.get('pair_revision',{}).get('origin')==index:
            bg=a['pair_revision']['background'];ink=a['pair_revision']['ink'];latest=j
        elif np.any(book._action_mask(a)&scope):raise ValueError('存在其他重叠编辑；拒绝重组以免覆盖')
    # Prove reconstruction of the current pair from its stored independent patches.
    base=apply_action(original,bg);expected=apply_action(base,ink);current=book.render()
    if not np.array_equal(expected[scope],current[scope]):raise ValueError('当前图层与独立背景/字形不一致')
    return original,bg,ink,scope,latest


def preview(book,index,*,background=None,ink=None):
    original,old_bg,old_ink,scope,latest=context(book,index)
    background=old_bg if background is None else background
    if not np.array_equal(book._action_mask(background),book._action_mask(old_bg)):raise ValueError('背景必须使用原授权蒙版')
    old_auth=selection_mask(original.shape,old_ink['ink_transfer_recipe']['authorization'])
    base=apply_action(original,background)
    if ink is None:
        # Legacy recipe must reproduce exact old pixels before changing context.
        old_base=apply_action(original,old_bg);replayed=regenerate_ink(book,old_base,old_ink)
        if not np.array_equal(apply_action(old_base,replayed),apply_action(old_base,old_ink)):raise ValueError('旧字形无法精确重放，拒绝替换背景')
        ink=regenerate_ink(book,base,old_ink)
    if ink.get('operation')!='source_ink' or not ink.get('ink_transfer_recipe'):raise ValueError('需要独立中文字形操作')
    if not np.array_equal(old_auth,selection_mask(original.shape,ink['ink_transfer_recipe']['authorization'])):raise ValueError('文字授权区域不可扩大')
    if np.any(book._action_mask(ink)&~old_auth):raise ValueError('字形越出授权区域')
    result=apply_action(base,ink);current=book.render();selection=bitmap_selection(scope);x,y,u,v=selection['box'];patch=current[y:v,x:u].copy();m=scope[y:v,x:u];patch[m]=result[y:v,x:u][m]
    action=patch_action(current,[x,y,u,v],patch,'');action.update(kind='manual_raster',operation='pair_revision',selection=selection,opacity=100,pair_revision={'origin':index,'previous':latest,'background':background,'ink':ink})
    return action


def commit(book,index,**kwargs):
    return book.edit(preview(book,index,**kwargs))
