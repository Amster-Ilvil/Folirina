"""Read-only visibility preview for verified adjacent repair/ink pairs.
Never changes the journal, approval, or export state. Only the pair's
original authorization can be replaced in a preview.
"""
import numpy as np
from .manual_pair_revision import context,regenerate_ink
from .manual_raster import apply_action


def pair_visibility(book,index,*,background=True,ink=True):
    original,bg,fg,scope,_=context(book,index)
    if background and ink:return book.render()
    base=apply_action(original,bg) if background else original
    if ink:
        if not fg.get('ink_planes'):raise ValueError('旧字形没有独立 Alpha，无法安全隔离预览')
        base=apply_action(base,regenerate_ink(book,base,fg))
    current=book.render();current[scope]=base[scope]
    return current
