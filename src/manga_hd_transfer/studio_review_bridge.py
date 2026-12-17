"""Adapt independent review dialogs to Studio's existing sparse-patch journal.
No quick-review manifest is created; Studio remains the sole persistence owner.
"""
from pathlib import Path
import uuid
import hashlib
import cv2
import numpy as np
from .region_alignment import aligned_source_roi, aligned_source_coverage_roi
from .registration_geometry import registration_homography
from .region_selection import selection_mask_from_spec
from .manual_raster import bitmap_selection, apply_action

class StudioReviewSnapshot:
    def __init__(self, before, source, target, project, source_path, *, dx=0, dy=0):
        if before.shape != target.shape: raise ValueError('当前成品与母版尺寸不同')
        if 'matrix' not in project.get('registration', {}): raise ValueError('缺少已保存配准矩阵，请先处理当前页')
        h,w=target.shape[:2]; roi=(0,0,w,h)
        self.require_explicit_ink_scope=True  # Studio authorization is not foreground evidence.
        self._before=before.copy(); self.root=Path(source_path).parent
        self._source_path=Path(source_path); self.page_id='current'
        self.images={'target':target.copy(), 'source':aligned_source_roi(source,(h,w),project,roi,source_offset_x=dx,source_offset_y=dy)[0]}
        self.valid=aligned_source_coverage_roi(source.shape[:2],(h,w),project,roi,source_offset_x=dx,source_offset_y=dy)>0
        matrix=np.array([[1.,0.,dx],[0.,1.,dy],[0.,0.,1.]]) @ registration_homography(project)
        self.pages={self.page_id:{'matrix':matrix.tolist()}}
    def render(self): return self._before.copy()
    def _file(self,page,role):
        if role!='source': raise ValueError('仅允许读取当前 SOURCE')
        return self._source_path

def prepare_studio_patch(before, action, spec, tool):
    scope=selection_mask_from_spec(spec,before.shape[:2])>0
    out=apply_action(before,action)
    changed=np.any(out!=before,axis=2)
    if np.any(changed & ~scope): raise ValueError('修复候选超出工作台授权选区')
    if not changed.any(): raise ValueError('没有实际像素变化')
    ys,xs=np.where(changed); x,y,u,v=int(xs.min()),int(ys.min()),int(xs.max()+1),int(ys.max()+1)
    box=[x,y,u,v]; local=changed[y:v,x:u].astype(np.uint8)*255
    patch=np.dstack((out[y:v,x:u],local)); blank=np.zeros_like(local)
    row={'id':'region-review-'+uuid.uuid4().hex[:12], 'enabled':True, 'mode':'region_brush_reveal',
         'target_bbox':box,'reveal_patch_bbox':box,'reveal_mask_bbox':box,'origin':'region_composite_editor',
         'tool_kind':tool,'brush_reveal_kind':'review_tool','owner_transfer_mode':'', 'selection_spec':spec,
         'studio_preview_before_sha256':hashlib.sha256(before.tobytes()).hexdigest(),
         'studio_preview_after_sha256':hashlib.sha256(out.tobytes()).hexdigest()}
    if tool=='region_review_spot':
        row['spot_method']=action.get('spot_diagnostics',{}).get('method','')
    if tool=='region_review_ink' and action.get('operation')=='source_ink':
        # Exact glyph/halo support includes same-colour overlaps, unlike changed pixels.
        row['studio_ink_support']=action['selection']
    return {'box':box,'tr':blank,'ho':local,'restore':blank.copy(),'_prepared_brush':(row,local,patch)}
