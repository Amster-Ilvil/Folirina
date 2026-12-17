"""Multiple native-coordinate strokes against a frozen donor; one checked patch.
No edits until the complete session is accepted. Each stroke may be undone.
"""
import numpy as np
from .manual_raster import make_action,apply_action,selection_mask,bitmap_selection
from .manual_reletter import patch_action

class CloneSession:
    def __init__(self,before):
        self.before=before.copy();self.current=before.copy();self.strokes=[];self.scope=np.zeros(before.shape[:2],bool)
    def stroke(self,selection,*,source,offset,opacity=100,feather=0,source_valid=None,source_role='current'):
        if len(self.strokes)>=128:raise ValueError('每次图章会话最多128笔')
        m=selection_mask(self.before.shape,selection);scope=self.scope|m
        bitmap_selection(scope) # enforce bounded aggregate before mutating
        a=make_action(self.current,selection,'clone',source=source,offset=offset,opacity=opacity,feather=feather,source_valid=source_valid,source_role=source_role)
        if sum(len(z['png']) for z in self.strokes)+len(a['png'])>32*1024*1024:raise ValueError('会话补丁过大，请先确认本次操作')
        after=apply_action(self.current,a);self.strokes.append(a);self.current=after;self.scope=scope
        return self.current
    def undo(self):
        if self.strokes:self.strokes.pop()
        self.current=self.before.copy();self.scope[:]=False
        for a in self.strokes:
            self.current=apply_action(self.current,a);self.scope|=selection_mask(self.before.shape,a['selection'])
        return self.current
    def action(self):
        selection=bitmap_selection(self.scope);x,y,u,v=selection['box'];a=patch_action(self.before,[x,y,u,v],self.current[y:v,x:u],'');a.update(kind='manual_raster',operation='clone_session',selection=selection,opacity=100,clone_strokes=len(self.strokes),clone_recipes=[a['repair_recipe'] for a in self.strokes]);return a
