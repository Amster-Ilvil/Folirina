"""Prepare reviewed JP/Chinese pairs for the text-layer workflow."""
from __future__ import annotations

import json
from pathlib import Path
import cv2 as cv
import numpy as np

from .models import PagePair, RegistrationResult
from .roundtrip_composite import read
from .roundtrip_detect import sha

def local_web_project(root):
    root=Path(root).resolve()
    data=json.loads((root/'project.json').read_text(encoding='utf-8'))
    if data.get('format')!='folirina-web-lite' or data.get('version')!=1:
        raise ValueError('请选择已解压的 Folirina 配准工程目录。')
    pairs=[]; registrations={}; seen=set()
    def image(records,i,role):
        if type(i) is not int or not 0<=i<len(records):raise ValueError('配页索引无效。')
        p=(root/records[i]['path']).resolve()
        if not p.is_relative_to(root/role) or not p.is_file():raise ValueError('配对图片缺失或超出工程目录。')
        return p
    for q in data['pairs']:
        if q.get('skip') or q.get('src') is None:continue
        ti,si=q['tgt'],q['src']
        tr=image(data['targets'],ti,'target'); sr=image(data['sources'],si,'source')
        if tr in seen:raise ValueError('同一日文页有多个供图，请先确认配页。')
        seen.add(tr); pairs.append(PagePair(str(sr),str(tr),si,ti,1.,1.,['imported_reviewed_project']))
        d=q.get('alignDiagnostics') or {}
        if q.get('homography') is not None:
            mat=np.asarray(q['homography'],float).reshape(3,3)
        elif q.get('affine') is not None:
            a,b,c,e,x,y=map(float,q['affine'])
            mat=np.array([[a,c,x],[b,e,y],[0,0,1]],float)
        else:continue
        if (q.get('dx',0),q.get('dy',0),q.get('scale',1))!=(0,0,1):
            # Manual override is handled by the project alignment tool first.
            # Never silently apply an ambiguous transform from the archive.
            continue
        registrations[tr]={'matrix':mat.tolist(),'inliers':int(d.get('inliers',0)),
                           'total':int(d.get('total',0)),'median_px':float(d.get('medianError',99)),
                           'coverage':float(d.get('coverage',0))}
    if not pairs:raise ValueError('工程内没有可用的中日配对。')
    return pairs,registrations

def _matrix_valid(m):
    return (m.shape==(3,3) and np.isfinite(m).all() and abs(m[2,2])>1e-9
            and np.linalg.det(m[:2,:2]/m[2,2])>0.01 and np.linalg.cond(m)<1e6)

def align_project(pair, out, config, saved=None):
    from .registration import register_images
    from .page_pairing import verify_registered_page_pair
    from .roundtrip_service import save_png
    from .cache import PageStageCache, registration_stage_signature
    from .workspace import page_id_for_pair
    jp=Path(pair.target_path);cn=Path(pair.source_path)
    if jp.resolve()==cn.resolve():raise ValueError('日文底图不能兼作中文供图。')
    before=(sha(jp),sha(cn))
    target,source=read(jp),read(cn);th,tw=target.shape[:2];sh,sw=source.shape[:2]
    a=cv.cvtColor(source,cv.COLOR_RGB2BGR); b=cv.cvtColor(target,cv.COLOR_RGB2BGR)
    reg=None;origin=''
    if saved:
        m=np.asarray(saved['matrix'], dtype=float)
        n=int(saved['inliers']); total=int(saved['total'])
        cov=float(saved['coverage']); err=float(saved['median_px'])
        if not (_matrix_valid(m) and n>=12 and total>=n and n/max(1,total)>=.40
                and 0.06<=cov<=1.0 and 0<=err<=3):
            raise ValueError('工程配准矩阵证据不足，请先复核配准。')
        reg=RegistrationResult(m/m[2,2],'imported_project',.90,n/total,err,cov,total,(sw,sh),(tw,th))
        origin='imported_project'
    else:
        old_cfg=config.registration
        sig=registration_stage_signature(pair,old_cfg)
        # Normal results are keyed by target stem. A mismatched signature is never reused.
        pages=(Path(out).parent/'pages').resolve()
        page_dir=(pages/page_id_for_pair(pair)).resolve()
        cached=PageStageCache(page_dir).load_registration(sig) if page_dir.is_relative_to(pages) else None
        if cached and cached.source_size==(sw,sh) and cached.target_size==(tw,th) and _matrix_valid(cached.matrix):
            reg=cached;origin='workspace_cache'
        if reg is None:
            cfg=old_cfg.model_copy(update={'allow_model_downloads':False})
            reg=register_images(a,b,cfg);origin='reverified_project_pair'
    if not _matrix_valid(reg.matrix) or reg.confidence<.55 or not np.isfinite(reg.reprojection_error) or reg.reprojection_error>4:
        raise ValueError('中日图配准不可靠，未生成可编辑供图。')
    check=verify_registered_page_pair(a,b,reg,min_confidence=.72)
    if not check.same_page:raise ValueError('中日图未通过同页核验，请检查配错页或分格变化。')
    if source.shape==target.shape and np.allclose(reg.matrix,np.eye(3),rtol=0,atol=1e-7):
        aligned=source
    else:aligned=cv.warpPerspective(source,reg.matrix,(tw,th),flags=cv.INTER_CUBIC,borderMode=cv.BORDER_CONSTANT,borderValue=(255,255,255))
    if before!=(sha(jp),sha(cn)):raise ValueError('配准期间输入已变化。')
    cache=Path(out)/'02_配准预览'/f'{jp.stem}.png'
    if cache.resolve() in {jp.resolve(),cn.resolve()}:raise ValueError('预览不能覆盖原图。')
    save_png(cache,aligned)
    return {'path':cache,'return_sha256':before[1],'aligned_sha256':sha(cache),'source_sha256':before[0],
            'metrics':{'origin':origin,'same_page':check.confidence,'median_px':reg.reprojection_error,'matrix':reg.matrix.tolist()}}
