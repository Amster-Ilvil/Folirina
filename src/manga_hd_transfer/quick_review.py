"""Offline human review, deliberately independent of automatic renderer / QA.

An immutable review bundle carries source, target, Direct and hole images. Edits
are replayed from a small atomic journal in target coordinates. No OCR/model
invocation; the user explicitly owns every manually selected pixel.
"""
from __future__ import annotations
import copy, hashlib, json, os, shutil, tempfile, unicodedata
from pathlib import Path
import cv2
import numpy as np


def digest(path):
    with Path(path).open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()


def atomic_bytes(path, data):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    fd,name=tempfile.mkstemp(dir=path.parent,prefix='.'+path.name+'.')
    try:
        with os.fdopen(fd,'wb') as f:f.write(data);f.flush();os.fsync(f.fileno())
        os.replace(name,path)
    finally:
        if os.path.exists(name):os.unlink(name)


def atomic_json(path, value):
    atomic_bytes(path,json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False).encode())


def read_rgb(path):
    a=cv2.imdecode(np.fromfile(path,dtype=np.uint8),cv2.IMREAD_COLOR)
    if a is None:raise ValueError(f'图片读取失败: {path}')
    return a


def box_clip(box,w,h):
    if len(box)!=4:raise ValueError('矩形坐标无效')
    x0,y0,x1,y1=map(int,box)
    return [max(0,min(w,x0)),max(0,min(h,y0)),max(0,min(w,x1)),max(0,min(h,y1))]


class ReviewBook:
    def __init__(self, manifest):
        self.manifest=Path(manifest).resolve();self.root=self.manifest.parent
        self.data=json.loads(self.manifest.read_text(encoding='utf-8'))
        if self.data.get('schema')!='folirina.quick_review.v1':raise ValueError('不支持的复核包')
        self.pages={p['id']:p for p in self.data['pages']}
        if len(self.pages)!=len(self.data['pages']):raise ValueError('重复页面 ID')
        self.signature=digest(self.manifest);self.state_path=self.root/'manual_state.json'
        self.state=json.loads(self.state_path.read_text(encoding='utf-8')) if self.state_path.exists() else {'schema':1,'bundle':self.signature,'pages':{}}
        if self.state.get('bundle')!=self.signature:raise ValueError('复核清单已变化，拒绝套用旧编辑记录。')
        self.page_id=None;self.images={};self.valid=None

    def _file(self,p,role):
        ref=p['files'][role];path=(self.root/ref['path']).resolve()
        if not path.is_relative_to(self.root) or digest(path)!=ref['sha256']:raise ValueError(f'{p["id"]}/{role}: 文件校验失败')
        return path

    def mode_status(self,role,pid=None):
        """Immutable run evidence, not the user's checked/approved state."""
        p=self.pages[pid if pid is not None else self.page_id]
        if role not in ('direct','hole'):
            raise ValueError('未知自动模式')
        ev=p.get('mode_evidence',{}).get(role,{})
        qa=p.get('qa',{}).get(role,{})
        summary=qa.get('summary',qa)
        report=p.get('qa_reports',{}).get(role,{})
        reasons=[]
        for doc in (ev,qa,summary,report):
            if doc.get('same_page') is False:
                reasons.append('rejected_page_pair_verification')
            reason=str(doc.get('reason') or '')
            if doc.get('accepted') is False or reason.startswith(('rejected_','rejected:')):
                reasons.append(reason or 'rejected_by_mode')
        for item in (*qa.get('issues',()),*report.get('issues',())):
            if item.get('code') in ('page_pair_verification_failed','aligned_overlay_reveal_rejected'):
                reasons.append(str((item.get('meta') or {}).get('reason') or item['code']))
        if reasons:return {'available':False,'reason':reasons[0],'review_only':True,'rejected':True}
        if role not in p['files'] or p.get('manual_only_seed') is True:
            return {'available':False,'reason':'无可用模式图','review_only':True,'rejected':False}
        # Early paired manifests kept the PNGs and QA totals but discarded
        # the very issues that distinguished a wrong pair from reparable QA.
        # Quarantine only explicit dual failures with no usable role proof.
        def old_failed(r):
            q=p.get('qa',{}).get(r,{})
            return r in p['files'] and q.get('summary',q).get('pass') is False
        if (all(old_failed(r) for r in ('direct','hole')) and
                ev.get('same_page') is not True and ev.get('accepted') is not True
                and not qa.get('issues') and not report.get('issues')):
            return {'available':False,'reason':'旧包仅有两项失败摘要，无法验证配对；请用 tools/build_paired_review.py 的 --direct-runs 和 --hole-runs 从原工作区重建',
                    'review_only':True,'rejected':False,'unverified':True}
        failed=any(q.get('pass') is False or bool(q.get('errors',0)) for q in (summary,report.get('summary',{})))
        return {'available':True,'reason':'QA 有错误：须人工复核后确认' if failed else '',
                'review_only':failed,'rejected':False}

    def _bases(self,pid):
        p=self.pages[pid]
        if p.get('manual_only_seed') is True:return ('target',)
        roles=tuple(r for r in ('direct','hole') if self.mode_status(r,pid)['available'])
        if roles:return roles
        if any(self.mode_status(r,pid)['rejected'] or self.mode_status(r,pid).get('unverified')
               for r in ('direct','hole')):return ('target',)
        raise ValueError('复核包缺少必需图像')

    def _pair_blocked(self,pid):
        # A rejected/no-output book may retain Chinese reference for identification,
        # never as an editable donor when the original pair is unverified.
        ev=self.pages[pid].get('mode_evidence',{})
        return self._bases(pid)==('target',) and any(
            ev.get(role,{}).get('same_page') is False or self.mode_status(role,pid).get('unverified')
            or self.mode_status(role,pid)['reason'] in ('rejected_page_pair_verification','page_pair_verification_failed')
            for role in ('direct','hole'))

    def page_editable(self,pid=None):
        return not self._pair_blocked(pid if pid is not None else self.page_id)

    def _check_roles(self,e,pid):
        """Apply the same gate on old journal replay, undo/redo and offline export."""
        bases=self._bases(pid)
        if e['base'] not in bases:
            reason=self.mode_status(e['base'],pid)['reason'] if e['base'] in ('direct','hole') else ''
            raise ValueError('底图模式已被拒绝或未运行：'+reason)
        if type(e['cursor']) is not int or not 0<=e['cursor']<=len(e['actions']):raise ValueError('编辑记录无效')
        active=e['actions'][:e['cursor']]
        if active and self._pair_blocked(pid):
            raise ValueError('配对未核实：请先核对原工作区；本页仅可查看原图')
        roles={e['base']}
        for action in active:
            roles.add(action.get('role'))
            recipe=action.get('repair_recipe') or {}
            roles.add(recipe.get('source_role'))
            for r in action.get('clone_recipes',[]):roles.add(r.get('source_role'))
            if action.get('kind')=='suggested_mask':
                index=action.get('region')
                regions=self.pages[pid]['regions']
                if type(index) is not int or not 0<=index<len(regions):raise ValueError('建议蒙版编号无效')
                row=regions[index];roles.add(row.get('expected_base'))
                if row.get('suggested_role')=='candidate':
                    # Older synthetic suggestions don't bind a donor role. Do not
                    # trust their PNG when one of the paired modes was rejected.
                    if any(self.mode_status(r,pid)['rejected'] or self.mode_status(r,pid).get('unverified')
                           for r in ('direct','hole')):
                        raise ValueError('模式已被拒绝：合成建议的来源无法验证')
        for role in roles.intersection(('direct','hole')):
            st=self.mode_status(role,pid)
            if not st['available']:
                raise ValueError(f"{role} 模式不可用于此操作：{st['reason']}")

    def open(self,pid):
        # A failed open must keep the previously opened page intact.
        previous=(self.page_id,self.images,self.valid)
        try:
            p=self.pages[pid]
            if not all(k in p['files'] for k in ('source','target')):raise ValueError('复核包缺少必需图像')
            if ('direct' not in p['files'] and p.get('manual_only_seed') is not True
                    and not self.mode_status('direct',pid)['rejected']):raise ValueError('复核包缺少必需图像')
            self._check_roles(self.entry(pid),pid)
            roles=('source','target')+tuple(r for r in ('direct','hole') if self.mode_status(r,pid)['available'])
            imgs={k:read_rgb(self._file(p,k)) for k in roles}
            h,w=imgs['target'].shape[:2];H=np.asarray(p['matrix'],np.float64)
            if H.shape==(2,3):H=np.vstack([H,[0,0,1]])
            if H.shape!=(3,3) or not np.isfinite(H).all() or abs(np.linalg.det(H))<1e-12:raise ValueError('配准矩阵无效')
            if any(imgs[k].shape!=imgs['target'].shape for k in ('direct','hole') if k in imgs):raise ValueError('成品尺寸错误')
            s=imgs['source'];imgs['source']=cv2.warpPerspective(s,H,(w,h),borderValue=(255,255,255))
            valid=cv2.warpPerspective(np.full(s.shape[:2],255,np.uint8),H,(w,h),flags=cv2.INTER_NEAREST)>0
            if self._pair_blocked(pid):valid.fill(False)
            self.images=imgs;self.page_id=pid;self.valid=valid
            return self.render()
        except Exception:
            self.page_id,self.images,self.valid=previous
            raise

    def entry(self,pid=None):
        key=pid or self.page_id
        base=self._bases(key)[0]
        return self.state['pages'].get(key,{'base':base,'actions':[],'cursor':0,'approved':False,'checked':[],'decisions':{}})

    def _save(self,e):
        # Fail closed if a second instance has edited the same journal.
        if self.state_path.exists():
            old=json.loads(self.state_path.read_text(encoding='utf-8'))
            if old!=self.state:raise RuntimeError('另一窗口已修改记录，请重新打开复核包。')
        new={**self.state,'pages':{**self.state['pages'],self.page_id:e}}
        atomic_json(self.state_path,new);self.state=new

    def _suggested_alpha(self,a):
        # A prepared proposal is bound to one manifest, one page, one role and one immutable mask.
        index=a.get('region')
        if type(index) is not int or not 0<=index<len(self.pages[self.page_id]['regions']):raise ValueError('建议蒙版编号无效')
        r=self.pages[self.page_id]['regions'][index];ref=r.get('suggested_alpha')
        if not ref or a.get('role')!=r.get('suggested_role'):raise ValueError('建议蒙版来源无效')
        path=(self.root/ref['path']).resolve()
        if not path.is_relative_to(self.root) or digest(path)!=ref['sha256']:raise ValueError('建议蒙版校验失败')
        alpha=cv2.imdecode(np.fromfile(path,dtype=np.uint8),cv2.IMREAD_UNCHANGED)
        if alpha is None or alpha.dtype!=np.uint8 or alpha.shape!=self.valid.shape or not alpha.any():raise ValueError('建议蒙版尺寸或格式错误')
        x0,y0,x1,y1=box_clip(r['box'],alpha.shape[1],alpha.shape[0]);support=np.zeros(alpha.shape,bool);support[y0:y1,x0:x1]=True
        if np.any((alpha>0)&~support) or (a['role'] in ('source','candidate') and np.any((alpha>0)&~self.valid)):raise ValueError('建议蒙版超出授权区域')
        return alpha

    def _proposal_pixels(self,a):
        # Synthesized previews are immutable, scoped review assets, not new automatic layers.
        r=self.pages[self.page_id]['regions'][a['region']]
        if a['role']!='candidate':return self.images[a['role']]
        ref=r.get('suggested_rgb')
        if not ref:raise ValueError('缺少修复预览图')
        path=(self.root/ref['path']).resolve()
        if not path.is_relative_to(self.root) or digest(path)!=ref['sha256']:raise ValueError('修复预览校验失败')
        rgb=read_rgb(path)
        if rgb.shape!=self.images['target'].shape:raise ValueError('修复预览尺寸不一致')
        return rgb

    def preview_suggestion(self,index):
        r=self.pages[self.page_id]['regions'][index]
        a={'kind':'suggested_mask','region':index,'role':r['suggested_role']}
        e=self.entry()
        # Use the same checked compositor as a real edit; preview never changes journal.
        return self.render({**e,'actions':e['actions'][:e['cursor']]+[a],'cursor':e['cursor']+1})

    def _action_mask(self,a):
        h,w=self.valid.shape;mask=np.zeros((h,w),np.uint8)
        if a['kind']=='manual_raster':
            from .manual_raster import selection_mask
            return selection_mask(self.valid.shape,a['selection'])
        if a['kind'] in ('rect','reletter'):
            x0,y0,x1,y1=box_clip(a['box'],w,h);mask[y0:y1,x0:x1]=255
        elif a['kind']=='suggested_mask':return self._suggested_alpha(a)>0
        elif a['kind']=='brush':
            pts=np.asarray(a['points'],dtype=np.int32)
            if pts.ndim!=2 or pts.shape[1]!=2 or not 1<=len(pts)<=10000:raise ValueError('画笔轨迹无效')
            r=int(a['radius']);
            if not 1<=r<=150:raise ValueError('画笔半径无效')
            pts[:,0]=np.clip(pts[:,0],0,w-1);pts[:,1]=np.clip(pts[:,1],0,h-1)
            cv2.circle(mask,tuple(pts[0]),r,255,-1)
            if len(pts)>1:cv2.polylines(mask,[pts],False,255,r*2,lineType=cv2.LINE_8)
            cv2.circle(mask,tuple(pts[-1]),r,255,-1)
        else:raise ValueError('未知编辑类型')
        if a['role']=='source':mask[~self.valid]=0
        return mask>0

    def render(self,e=None):
        e=self.entry() if e is None else e
        self._check_roles(e,self.page_id)
        if e['base'] not in self.images:raise ValueError('编辑记录无效')
        out=self.images[e['base']].copy();layer_backgrounds={}
        for a in e['actions'][:e['cursor']]:
            if a['role'] not in ('source','target','direct','hole') and not (a['role']=='candidate' and a['kind']=='suggested_mask') and not (a['role']=='manual_patch' and a['kind'] in ('reletter','manual_raster')):raise ValueError('编辑来源无效')
            if a['kind']=='manual_raster':
                if a['role']!='manual_patch':raise ValueError('手动修复来源无效')
                from .manual_raster import apply_action
                out=apply_action(out,a)
            elif a['kind']=='reletter':
                if a['role']!='manual_patch':raise ValueError('重排来源无效')
                from .manual_reletter import decode_patch
                patch=decode_patch(a,out.shape);x,y,u,v=map(int,a['box'])
                if hashlib.sha256(out[y:v,x:u].tobytes()).hexdigest()!=a.get('before_sha256'):raise ValueError('重排对应的底图已改变，请撤销冲突编辑')
                layer=a.get('editable_layer')
                if layer:
                    from .manual_layer_revision import compose_text_layer
                    key=layer['id'];bg=layer_backgrounds.setdefault(key,out[y:v,x:u].copy())
                    if not np.array_equal(compose_text_layer(bg,a),patch):raise ValueError('透明文字层与无损补丁不一致')
                out[y:v,x:u]=patch
            elif a['kind']=='suggested_mask':
                alpha=self._suggested_alpha(a);mask=alpha>0
                expected=self.pages[self.page_id]['regions'][a['region']].get('expected_before_sha256')
                if self.pages[self.page_id]['regions'][a['region']].get('expected_base', e['base'])!=e['base'] or expected is None or hashlib.sha256(out[mask].tobytes()).hexdigest()!=expected:raise ValueError('建议蒙版对应的底图像素已变化，请撤销冲突编辑或重新生成建议')
                weight=alpha[mask].astype(np.uint32)[:,None]
                out[mask]=((out[mask].astype(np.uint32)*(255-weight)+self._proposal_pixels(a)[mask].astype(np.uint32)*weight+127)//255).astype(np.uint8)
            else:
                if a['role'] not in self.images:raise ValueError('该参考模式未生成')
                mask=self._action_mask(a);out[mask]=self.images[a['role']][mask]
        return out

    def edit(self,action):
        e=self.entry()
        if action.get('kind')=='suggested_mask' and any(a.get('kind')=='suggested_mask' and a.get('region')==action.get('region') for a in e['actions'][:e['cursor']]):raise ValueError('当前建议蒙版已经应用，请先撤销')
        self._check_roles({**e,'actions':e['actions'][:e['cursor']]+[action],'cursor':e['cursor']+1},self.page_id)
        mask=self._action_mask(action)
        if not mask.any():return self.render()
        if action['role'] not in self.images and not (action['role']=='candidate' and action['kind']=='suggested_mask') and not (action['role']=='manual_patch' and action['kind'] in ('reletter','manual_raster')):raise ValueError('编辑来源无效')
        touched=set()
        for i,r in enumerate(self.pages[self.page_id]['regions']):
            x0,y0,x1,y1=r['box']
            if mask[y0:y1,x0:x1].any():touched.add(i)
        checked=[i for i in e['checked'] if i not in touched]
        decisions={k:v for k,v in e.get('decisions',{}).items() if int(k) not in touched or v=='defer'}
        new={**e,'actions':e['actions'][:e['cursor']]+[action],'cursor':e['cursor']+1,'approved':False,'checked':checked,'decisions':decisions}
        out=self.render(new);self._save(new);return out

    def step(self,delta):
        e=self.entry();n=max(0,min(len(e['actions']),e['cursor']+delta))
        if n==e['cursor']:return self.render()
        new={**e,'cursor':n,'approved':False,'checked':[],'decisions':{k:v for k,v in e.get('decisions',{}).items() if v=='defer'}};out=self.render(new);self._save(new);return out

    def _allowed_bases(self):
        return self._bases(self.page_id)

    def base(self,role):
        if role not in self._allowed_bases() or role not in self.images:raise ValueError('底图来源无效或未运行此模式')
        e=self.entry();new={**e,'base':role,'approved':False,'checked':[],'decisions':{k:v for k,v in e.get('decisions',{}).items() if v=='defer'}};out=self.render(new);self._save(new);return out

    def checked(self,index):
        e=self.entry();n=len(self.pages[self.page_id]['regions'])
        if type(index) is not int or not 0<=index<n:raise ValueError('问题编号无效')
        self._save({**e,'checked':sorted(set(e['checked'])|{index}),'approved':False})

    def mark_region(self,index,decision):
        """Explicit reviewer decision. No pixels are altered; defer is not approval."""
        e=self.entry();n=len(self.pages[self.page_id]['regions'])
        if type(index) is not int or not 0<=index<n or decision not in ('keep_same_text','accept_current','defer'):
            raise ValueError('问题或复核决定无效')
        checked=set(e['checked'])
        if decision=='defer':checked.discard(index)
        else:checked.add(index)
        self._save({**e,'checked':sorted(checked),'decisions':{**e.get('decisions',{}),str(index):decision},'approved':False})

    def _require_complete_review(self, pid):
        if self._bases(pid)==('target',):raise ValueError('母版起步仅支持待审稿，不允许发布整页成品')
        e=self.entry(pid);self._check_roles(e,pid);n=len(self.pages[pid]['regions'])
        if 'defer' in e.get('decisions',{}).values():raise ValueError('仍有明确待修的问题，请处理或更新复核决定后再确认整页')
        missing=set(range(n))-set(e.get('checked',[]))
        if missing:raise ValueError(f'仍有 {len(missing)} 项问题未逐项确认，拒绝成品导出或整页确认')

    def is_approved(self,pid):
        if not self.entry(pid).get('approved',False):return False
        try:self._require_complete_review(pid)
        except ValueError:return False
        return True

    def approve(self):
        # Human approval, never a replacement for original pipeline QA.
        e=self.entry()
        self._require_complete_review(self.page_id)
        self._save({**e,'approved':True})

    def export_draft(self,folder):
        """Explicit unapproved page export, clearly separate from final delivery."""
        if not self.page_id:raise ValueError('请先打开页面')
        folder=Path(folder).resolve()
        if folder==self.root or folder.is_relative_to(self.root/'assets'):raise ValueError('请选择独立导出文件夹')
        folder.mkdir(parents=True,exist_ok=True)
        p=self.pages[self.page_id];name=Path(str(p['name'])).name
        dest=folder/(name+'_REVIEW_DRAFT.png');receipt=folder/(name+'_REVIEW_DRAFT.json')
        if dest.exists() or receipt.exists():raise FileExistsError('已存在待审稿，请选择新目录')
        e=self.entry();out=self.render();ok,data=cv2.imencode('.png',out)
        if not ok:raise IOError('PNG编码失败')
        atomic_bytes(dest,data.tobytes())
        report={'page':self.page_id,'status':'REVIEW_REQUIRED','publication_authorized':False,'base':e['base'],'actions':e['actions'][:e['cursor']],'checked':e['checked'],'decisions':e.get('decisions',{}),'original_qa':p.get('qa',{}),'mode_evidence':p.get('mode_evidence',{}),'manual_only_seed':p.get('manual_only_seed') is True,'bundle_sha256':self.signature,'output_sha256':digest(dest)}
        try:atomic_json(receipt,report)
        except Exception:
            dest.unlink(missing_ok=True);raise
        return dest,receipt

    def export(self,folder):
        """Stage a complete batch using a detached view; never retarget the editor."""
        folder=Path(folder).resolve()
        if folder==self.root or folder.is_relative_to(self.root/'assets'):
            raise ValueError('请选择独立导出文件夹')
        selected=[pid for pid in self.pages if self.entry(pid)['approved']]
        for pid in selected:self._require_complete_review(pid)
        if not selected:return []
        names={}
        for pid in selected:
            name=self.pages[pid]['name']
            if (not isinstance(name,str) or not name.strip() or name in ('.','..')
                    or any(c in '/\\:<>"|?*' or ord(c)<32 for c in name)):
                raise ValueError('导出页名无效，不允许路径或特殊字符')
            filename=name+'.png'
            key=unicodedata.normalize('NFC',filename).casefold()
            if key in names:raise ValueError('导出页名重复：'+filename)
            names[key]=(pid,filename)
        folder.mkdir(parents=True,exist_ok=True)
        report_name='manual_export_report.json'
        if (folder/report_name).exists() or any((folder/n).exists() for _,n in names.values()):
            raise FileExistsError('导出目录含既有成品或报告，请选择新目录。')
        reader=copy.copy(self)
        report=[]
        with tempfile.TemporaryDirectory(dir=folder,prefix='.folirina-review-') as temp:
            stage=Path(temp)
            for pid,filename in names.values():
                out=reader.open(pid);ok,data=cv2.imencode('.png',out)
                if not ok:raise IOError('PNG编码失败')
                path=stage/filename;path.write_bytes(data.tobytes())
                report.append({'id':pid,'name':filename,'sha256':digest(path),'original_qa':self.pages[pid].get('qa',{}),'mode_evidence':self.pages[pid].get('mode_evidence',{}),'human_approved':True,'edits':self.entry(pid)['cursor']})
            atomic_json(stage/report_name,report)
            written=[]
            try:
                for name in [r['name'] for r in report]+[report_name]:
                    dest=folder/name
                    with (stage/name).open('rb') as src,dest.open('xb') as out:
                        written.append((dest,os.fstat(out.fileno())))
                        shutil.copyfileobj(src,out)
            except BaseException:
                for path,stat in reversed(written):
                    try:
                        if os.path.samestat(path.lstat(),stat):path.unlink()
                    except FileNotFoundError:pass
                raise
        return report
