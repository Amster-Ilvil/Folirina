"""Read-only sparse journal replay for local rollback. Refuse stale or mixed histories."""
import hashlib,json
from pathlib import Path
import cv2
import numpy as np

def prior_spot_pixels(page_dir, current, scope):
    root=Path(page_dir)
    base=cv2.imread(str(root/'manual_effect_base.png'),cv2.IMREAD_COLOR)
    if base is None or base.shape!=current.shape:raise ValueError('缺少可靠复核基线')
    rows=json.loads((root/'review_overrides.json').read_text(encoding='utf-8')).get('manual_effect_regions',[])
    if not isinstance(rows,list) or len(rows)>2000:raise ValueError('复核记录无效')
    out=base.copy(); old=base.copy(); available=np.zeros(scope.shape,bool)
    digest=lambda a:hashlib.sha256(a.tobytes()).hexdigest()
    for row in rows:
        if not row.get('enabled',True):continue
        if row.get('mode')!='region_brush_reveal':raise ValueError('存在非稀疏复核记录，无法安全重放')
        x,y,u,v=map(int,row['reveal_patch_bbox']);h,w=scope.shape
        if not (0<=x<u<=w and 0<=y<v<=h):raise ValueError('历史选区越界')
        name=row['reveal_patch_file']
        if Path(name).name!=name:raise ValueError('历史文件名无效')
        patch=cv2.imread(str(root/name),cv2.IMREAD_UNCHANGED)
        if patch is None or patch.shape!=(v-y,u-x,4):raise ValueError('历史补丁缺失或尺寸错误')
        if row.get('studio_preview_before_sha256') and digest(out)!=row['studio_preview_before_sha256']:raise ValueError('历史前置图校验失败')
        mask=patch[:,:,3]>0; sl=np.s_[y:v,x:u]; touched=mask & scope[sl]
        # Later writes invalidate earlier candidates at the same pixel.
        available[sl][mask]=False
        if row.get('tool_kind')=='region_review_spot' and row.get('spot_method')!='previous_spot' and touched.any():
            old[sl][touched]=out[sl][touched];available[sl][touched]=True
        out[sl][mask]=patch[:,:,:3][mask]
        if row.get('studio_preview_after_sha256') and digest(out)!=row['studio_preview_after_sha256']:raise ValueError('历史结果校验失败')
    if not np.array_equal(out,current):raise ValueError('当前成品与历史重放不一致，禁止局部撤回')
    if not available.any():raise ValueError('选区没有可撤回的历史点修')
    return old,available
