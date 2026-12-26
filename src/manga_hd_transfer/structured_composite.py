"""Verified, reversible Direct layer previews. No writeback or render authority."""
from dataclasses import dataclass
from pathlib import Path
import cv2
import numpy as np
from .structured_layers import _read,_json

def _alpha_over(base,layer):
    # Integer arithmetic with nearest rounding; never mutate inputs.
    alpha=layer[:,:,3:4].astype(np.uint16)
    return ((base.astype(np.uint16)*(255-alpha)+layer[:,:,:3].astype(np.uint16)*alpha+127)//255).astype(np.uint8)

@dataclass
class DirectLayers:
    original: np.ndarray
    repair: np.ndarray
    transfer: np.ndarray
    final: np.ndarray
    def preview(self,repair=True,transfer=True):
        base=self.repair if repair else self.original
        return _alpha_over(base,self.transfer) if transfer else base.copy()
    def metrics(self):
        return {'repair_changed_pixels':int(np.count_nonzero(np.any(self.repair!=self.original,axis=2))), 'transfer_support_pixels':int(np.count_nonzero(self.transfer[:,:,3])), 'final_changed_pixels':int(np.count_nonzero(np.any(self.final!=self.original,axis=2))), 'recompose_diff_pixels':int(np.count_nonzero(np.any(self.preview()!=self.final,axis=2))), 'read_only':True}

def load_verified_direct_layers(root,target):
    if root is None:raise ValueError('尚无工作区')
    root=Path(root)
    meta=_json(root/'project.json').get('meta') or {}
    if meta.get('transfer_mode')!='direct_patch':raise ValueError('独立合成目前仅支持 Direct Patch')
    original=_read(root,'target_original.png',cv2.IMREAD_COLOR)
    repair=_read(root,'target_clean_base.png',cv2.IMREAD_COLOR)
    transfer=_read(root,'chinese_transfer_layer.png',cv2.IMREAD_UNCHANGED)
    final=_read(root,'final.png',cv2.IMREAD_COLOR)
    if any(a is None for a in (original,repair,transfer,final)):raise ValueError('缺少原图、清洁底图、迁移层或成品')
    if not np.array_equal(original,target):raise ValueError('当前原图与工作区不一致')
    if repair.shape!=original.shape or final.shape!=original.shape or transfer.shape!=(*original.shape[:2],4) or transfer.dtype!=np.uint8:raise ValueError('图层尺寸或格式不一致')
    obj=DirectLayers(original,repair,transfer,final)
    if not np.array_equal(obj.preview(),final):raise ValueError('图层复合与成品不一致，可能有后续人工修改；拒绝预览为可复合状态')
    return obj
