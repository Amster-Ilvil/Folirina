"""Filesystem-only validation of one extraction page; safe to run off the GUI thread."""
from __future__ import annotations

import copy
import json
import re
import unicodedata
from pathlib import Path

from . import roundtrip_service as service, roundtrip_geometry as geo
from . import roundtrip_clean_preview as clean_preview
from . import roundtrip_imported_clean as imported_clean
from . import roundtrip_detect_clean as detect_clean
from .roundtrip_detect import sha
from .roundtrip_registration import SAME_NAME_RETURN, white_return_for_paste

LAMA_INK_STYLES={'auto':'自动判断','plain':'浅底黑字','outlined':'黑字白描边','color':'彩色拟声','white':'深底白字'}
PROVENANCE={
    'koharu':('Koharu','#1679e7'),
    'koharu_edited':('Koharu · 已调整','#7956d9'),
    'manual':('手动','#b26300'),
    'unknown':('已有','#516176'),
}
def origin_for(region, *, project=False):
    ident=str(region.get('id') or '')
    value=region.get('origin')
    if isinstance(value,str) and value in PROVENANCE:return value
    if region.get('label')=='manual' or re.fullmatch(r'm\d+',ident):return 'manual'
    if re.fullmatch(r'q\d+',ident) or (project and re.fullmatch(r'p\d+',ident)):return 'koharu'
    return 'unknown'



class RestoreState:
    def __init__(self, root, include_sfx):
        self.dest=root
        self.include_sfx=include_sfx
        self._project_context=None
        self._artifact_names={}

    def _section_names(self,section,*,records=False):
        """Cache a section's names for one restore pass, not one path per page."""
        cache=getattr(self,"_artifact_names",None)
        if not isinstance(cache,dict):return None
        key=(section,records)
        if key not in cache:
            from .roundtrip_workspace import artifact_directory
            directory=artifact_directory(self.dest,section,records=records)
            try:cache[key]={unicodedata.normalize('NFC',item.name) for item in directory.iterdir()}
            except FileNotFoundError:cache[key]=set()
            except OSError:cache[key]=None
        return cache[key]

    def _artifact_file(self,section,name,*,records=False):
        """Skip known-missing names; resolve present or unknown paths securely."""
        names=RestoreState._section_names(self,section,records=records)
        if names is not None and unicodedata.normalize('NFC',name) not in names:return None
        return service.workspace_path(self.dest,Path(section)/name)

    def _draft_path(self,row):
        return service.workspace_path(self.dest,Path('检测草稿')/f"{row['source'].stem}.json")

    def review_path(self,row):
        return service.workspace_path(self.dest,Path('复核记录')/f"{row['source'].stem}.json")

    def _early_meta(self,row):
        return self._export_meta(row,include_sfx=self.include_sfx)

    def restore_page(self,key,row):
        try:
            stem=row['source'].stem
            p=self._artifact_file('01_透明导出',f'{stem}.png')
            meta_path=self._artifact_file('01_透明导出',f'{stem}.json',records=True)
            draft=self._artifact_file('检测草稿',f'{stem}.json',records=True)
            use_draft=draft is not None and draft.is_file()
            if (use_draft and p is not None and p.is_file()
                    and meta_path is not None and meta_path.is_file()):
                saved=json.loads(draft.read_text(encoding='utf-8'))
                prior=json.loads(meta_path.read_text(encoding='utf-8'))
                # Older versions wrote an empty detection draft over an active
                # export, hiding the known-good boxes when reopening the page.
                if (not saved.get('regions') and not saved.get('intentional_empty')
                        and saved.get('export_revision')==prior.get('export_revision')
                        and prior.get('regions')):
                    use_draft=False
            if use_draft:
                self._restore_draft(key,row,draft)
                review=self._artifact_file('复核记录',f'{stem}.json',records=True)
                if (review is not None and review.is_file()
                        and json.loads(review.read_text(encoding='utf-8')).get('metrics',{}).get('origin')=='same_name_preview'):
                    self.load_review_state(row,review)
                self._restore_early_path(row)
                return "draft"
            review=self._artifact_file('复核记录',f'{stem}.json',records=True)
            if (meta_path is None or not meta_path.is_file()) and review is not None and review.is_file() and json.loads(review.read_text(encoding='utf-8')).get('direct_return'):
                row['meta']=service.manual_meta(row['source'])
                self.load_review_state(row,review)
                if row.get('registered'):
                    self._restore_early_path(row)
                    return "found"
                row.pop('meta',None)
            if ((p is None or not p.is_file())
                    and (meta_path is None or not meta_path.is_file())):
                self._restore_early_path(row)
                return "ready"
            if p is None or meta_path is None:
                raise ValueError()
            data=json.loads(meta_path.read_text(encoding='utf-8'))
            if not p.is_file() or data['source_sha256']!=sha(row['source']):raise ValueError()
            if data.get('export_sha256') and data['export_sha256']!=sha(p):raise ValueError()
            for r in data['regions']:
                for k in ('bbox_xyxy','gemini_context_bbox_xyxy'):service.rect(r[k],data['width'],data['height'])
                if 'shape' in r:geo.validate(r['shape'],data['width'],data['height'])
                if 'export_outline' in r:geo.validate(r['export_outline'],data['width'],data['height'])
            self._install_export_state(row,data,p)
            if review is not None and review.is_file():self.load_review_state(row,review)
            self._restore_early_path(row);return "found"
        except (OSError,ValueError,KeyError,TypeError,AttributeError,IndexError):
            row['message']='记录损坏或版本不符 · 请复核'
            return 'invalid'

    def _restore_draft(self,key,row,path):
        from PIL import Image, ExifTags
        meta=json.loads(path.read_text(encoding='utf-8'))
        if meta['source_sha256']!=sha(row['source']):raise ValueError('原图已变化。')
        with Image.open(row['source']) as image:
            orientation=image.getexif().get(ExifTags.Base.Orientation,1)
            size=image.size[::-1] if orientation in (5,6,7,8) else image.size
            if size!=(meta['width'],meta['height']):raise ValueError('原图尺寸不符。')
        w,h=meta['width'],meta['height']
        edits=self.edit_rows(meta)
        seen=set()
        for r,e in zip(meta['regions'],edits):
            if not isinstance(r['id'],str) or r['id'] in seen:raise ValueError('草稿区域编号不匹配。')
            seen.add(r['id'])
            for k in ('bbox_xyxy','gemini_context_bbox_xyxy'):service.rect(r[k],w,h)
            if 'export_outline' in r:geo.validate(r['export_outline'],w,h)
            for k in ('clear','donor'):geo.validate(e[k],w,h)
            if e['kind'] not in {'flat_lettering','paper','paper_ink','color_ink','art','lama_ink','layered_ink'}:
                raise ValueError('草稿方式无效。')
            color=r.get('color',[24,24,24]);style=r.get('ink_style','auto')
            if len(color)!=3 or any(type(v) is not int or not 0<=v<=255 for v in color) or style not in LAMA_INK_STYLES:
                raise ValueError('草稿颜色无效。')
            e.update(color=color,ink_style=style,approved=False)
        for field in ('export','registered','return','output'):row.pop(field,None)
        row.update(meta=meta,edits=edits,undo=[],message=f'已恢复草稿 · {len(edits)} 框')

    def load_review_state(self,row,path=None):
        try:
            s=json.loads((path or self.review_path(row)).read_text(encoding='utf-8'))
            if s['source_sha256']!=row['meta']['source_sha256']:return
            if ((row.get('export') or not s.get('direct_return'))
                    and s.get('export_revision')!=row['meta'].get('export_revision')):return
            if 'return_rel' in s:
                return_path=service.workspace_path(self.dest,s['return_rel'])
            else:
                return_path=Path(s['return_path'])
                root=self.dest.resolve()
                if return_path.is_absolute() and return_path.is_relative_to(root):
                    return_path=service.workspace_path(root,return_path.relative_to(root))
            aligned=service.workspace_path(self.dest,Path('02_配准预览')/f"{row['source'].stem}.png")
            if not (return_path.is_file() and aligned.is_file()):return
            if row.get('project_donor') and return_path.resolve()!=row['project_donor'].resolve():return
            if row.get('project_registration') and s['metrics'].get('origin')!='imported_project':return
            if row.get('project_registration'):
                import numpy as np
                m=np.asarray(row['project_registration']['matrix']); saved=np.asarray(s['metrics'].get('matrix'))
                if saved.shape!=(3,3) or not np.allclose(m/m[2,2],saved):return
            if sha(return_path)!=s['return_sha256'] or sha(aligned)!=s['aligned_sha256']:return
            w,h=row['meta']['width'],row['meta']['height']
            approved_regions=copy.deepcopy(s.get('regions',row['meta']['regions']))
            allowed={r['id'] for r in approved_regions}
            for r in approved_regions:
                if 'shape' in r:geo.validate(r['shape'],w,h)
                for k in ('bbox_xyxy','gemini_context_bbox_xyxy'):service.rect(r[k],w,h)
            edits=s['edits']
            donor_ids={r['id'] for r in approved_regions if r.get('donor_only')}
            if donor_ids or any(r.get('donor_only') for r in edits):
                if (row.get('project_pair') or not s.get('direct_unchecked')
                        or not white_return_for_paste(s['metrics'])
                        or not imported_clean.load(row['source'],self.dest)
                        or donor_ids!={r['id'] for r in edits if r.get('donor_only')}
                        or donor_ids & {r['id'] for r in row['meta']['regions']}):
                    return
                for r in edits:
                    if r['id'] in donor_ids and (not r.get('split_ink_mask')
                            or r.get('independent_donor') is not True or r.get('whole_area')
                            or not re.fullmatch(r'd[1-9][0-9]*',r['id']) or r['clear']!=r['donor']):
                        return
            style_groups={}
            for r in edits:
                geo.validate(r['clear'],w,h);geo.validate(r['donor'],w,h)
                if 'paste_offset' in r:clean_preview.validated_paste_offset(r['paste_offset'])
                if 'paste_scale' in r:clean_preview.validated_paste_scale(r['paste_scale'])
                if 'ink_palette' in r:
                    from .roundtrip_ink_palette import validated_palette
                    validated_palette(r['ink_palette'])
                if r.get('ink_face','original') not in ('original','white','white_rim'):return
                if 'allow_donor_extension' in r and type(r['allow_donor_extension']) is not bool:return
                if 'independent_donor' in r and type(r['independent_donor']) is not bool:return
                if 'split_ink_mask' in r:
                    from .roundtrip_split import validate_exact_mask_metadata
                    validate_exact_mask_metadata(r['split_ink_mask'],h,w)
                if 'split_anchor_xy' in r:
                    point=r['split_anchor_xy']
                    if (not isinstance(point,list) or len(point)!=2 or
                            any(type(n) not in (int,float) or not 0<=n<=cap
                                for n,cap in zip(point,(w,h)))):return
                if r.get('white_outline_px') is not None and (type(r['white_outline_px']) is not int or not 0<=r['white_outline_px']<=16):
                    return
                if type(r.get('ink_hollow_lock',False)) is not bool:return
                if 'ink_fill' in r:
                    from .roundtrip_ink_fill import validated_ink_fill
                    validated_ink_fill(r['ink_fill'])
                if 'ink_style_group' in r:
                    if not isinstance(r['ink_style_group'],str) or not re.fullmatch('[0-9a-f]{32}',r['ink_style_group']):return
                    style_groups.setdefault(r['ink_style_group'],[]).append(r['id'])
                if type(r.get('ink_style_sync',False)) is not bool:return
                if r['id'] not in allowed or r['kind'] not in {'flat_lettering','paper','paper_ink','color_ink','art','lama_ink','layered_ink'}:return
                if not isinstance(r.get('layered_issue',''),str):return
                if len(r['color'])!=3 or any(type(v) is not int or not 0<=v<=255 for v in r['color']):return
                if type(r['approved']) is not bool or type(r.get('no_paste',False)) is not bool:return
                if r.get('no_paste') and r['approved']:return
                if type(r.get('auto_covered',False)) is not bool or (r.get('auto_covered') and r['approved']):return
                if 'whole_area' in r and (row.get('project_pair') or r.get('no_paste')
                        or not isinstance(r['whole_area'],str) or not re.fullmatch('[0-9a-f]{32}',r['whole_area'])):return
                if 'whole_area_scope' in r and (r['whole_area_scope']!='bubble_outline' or not r.get('whole_area')):return
                if type(r.get('auto_group',False)) is not bool or (r.get('auto_group') and not r.get('whole_area')):return
                if r.get('ink_style','auto') not in LAMA_INK_STYLES:return
            if any(len(members)<2 for members in style_groups.values()):return
            if not row.get('project_pair') and not s['metrics'].get('origin') and s['metrics'].get('inliers'):
                from .roundtrip_registration import classify_feature_white_return
                metrics=classify_feature_white_return(service.read(aligned),approved_regions,s['metrics'])
                if white_return_for_paste(metrics):
                    s['metrics']=metrics
                    for e in edits:
                        if e.get('whole_area') or e.get('no_paste'):continue
                        # Geometry and choices persist across reopen; only
                        # replace the legacy color/white crop method.
                        e['kind']='layered_ink'
            row.update(registered={'path':aligned,'return_sha256':s['return_sha256'],
                       'aligned_sha256':s['aligned_sha256'],'metrics':s['metrics']},edits=edits)
            row['meta']['regions']=approved_regions
            if row.get('project_pair'):
                paired=s.get('paired_detection')
                if isinstance(paired,dict) and paired.get('revision')==2 and all(type(paired.get(k)) is int and 0<=paired[k]<=2000 for k in ('jp','cn','paired','unpaired_jp','unpaired_cn')):
                    row['meta']['paired_detection']=paired
                if 'paired_mask_preview_rel' in s:
                    try:
                        result=service.workspace_path(self.dest,s['paired_mask_preview_rel'])
                        if result.is_file() and sha(result)==s.get('paired_mask_preview_sha256'):
                            record=json.loads(service.workspace_sidecar(self.dest,result).read_text(encoding='utf-8'))
                            if (record.get('mode') in ('local_mask_direct','lama_independent_layer','smart_direct','mr_compat_direct') and record.get('output_sha256')==sha(result)
                                and record.get('source_sha256')==s['source_sha256']
                                and record.get('return_sha256')==s['return_sha256']
                                and record.get('aligned_sha256')==s['aligned_sha256']):
                                if record.get('mode') in ('lama_independent_layer','smart_direct'):
                                    expected=[('ink_name','ink_sha256')]
                                    if record['mode']=='smart_direct':expected.append(('base_name','base_sha256'))
                                    if record['mode']=='lama_independent_layer' or record.get('real_inference'):expected.append(('clean_name','clean_sha256'))
                                    for name,digest in expected:
                                        supplied=record.get(name,'')
                                        if not isinstance(supplied,str) or Path(supplied).name!=supplied:raise ValueError('独立字层文件名无效')
                                        artifact=service.workspace_path(self.dest,(result.parent/supplied).relative_to(self.dest.resolve()))
                                        if not artifact.is_file() or sha(artifact)!=record.get(digest):raise ValueError('独立字层或清底文件不匹配')
                                if record.get('mode')=='mr_compat_direct':
                                    supplied=record.get('mask_name','')
                                    if not supplied or Path(supplied).name!=supplied:raise ValueError('MR 蒙版名无效')
                                    artifact=service.workspace_path(self.dest,(result.parent/supplied).relative_to(self.dest.resolve()))
                                    if not artifact.is_file() or sha(artifact)!=record.get('mask_sha256'):raise ValueError('MR 蒙版未校验')
                                issues=record.get('pending',{})
                                if not isinstance(issues,dict):issues={}
                                skipped={k:v for k,v in issues.items() if v in ('原译字形接近，保留原图。','字形相同，保留高清原图。','没有实际像素变化，保留原图。')}
                                row.update(quick_output=result,quick_mode=record['mode'],quick_signature=json.dumps(edits,sort_keys=True),
                                           quick_strong_face=bool(record['mode']=='smart_direct' and record.get('strong_face',True)),
                                           quick_legacy_gray=bool(record['mode']=='smart_direct' and record.get('glyph_face_style')=='r41_donor_gray'),
                                           quick_pixel_faithful=bool(record['mode']=='smart_direct' and record.get('pixel_faithful',False)),
                                           quick_issues={k:v for k,v in issues.items() if k not in skipped},quick_skipped=skipped)
                    except (OSError,ValueError,KeyError,TypeError):pass
            row['return']=return_path
            if not row.get('project_pair') and self._is_white_return(row):
                metrics=row['registered']['metrics']
                if metrics.get('origin')==SAME_NAME_RETURN and not metrics.get('same_name_paste_flow'):
                    metrics['same_name_paste_flow']=1
                    row['direct_unchecked']=True
                else:
                    row['direct_unchecked']=s.get('direct_unchecked') is True
                from .roundtrip_translation_brush import from_record
                payload=from_record(s,row['registered'],w,h)
                if payload and payload['actions']:row['translation_brush']=payload
                result_brush=from_record(s,row['registered'],w,h,field='result_brush')
                if result_brush and result_brush['actions']:row['result_brush']=result_brush
                row['restore_excluded_original']=bool(s.get('restore_excluded_original',False))
                skipped=s.get('direct_excluded',[])
                if isinstance(skipped,list):
                    row['direct_excluded']={k for k in skipped if isinstance(k,str) and k in self._direct_eligible(row)}
                if 'direct_output_rel' in s:
                    result=service.workspace_path(self.dest,s['direct_output_rel'])
                    if (result.is_file() and sha(result)==s.get('direct_output_sha256')
                            and imported_clean.output_matches(row['source'],self.dest,result)):
                        row.update(direct_output=result,direct_output_signature=clean_preview.ui_signature(row))
            if 'output_rel' in s:
                output=service.workspace_path(self.dest,s['output_rel'])
                if (output.is_file() and sha(output)==s['output_sha256']
                        and (row.get('project_pair') or imported_clean.output_matches(row['source'],self.dest,output))):
                    row['output']=output
            row['message']='同名已导入 · 可直接回贴' if s['metrics'].get('origin')=='same_name_preview' else '已读回复核记录'
            self._migrate_project_edits(row)
        except (ValueError,OSError,KeyError,TypeError,AttributeError):return

    @staticmethod
    def _migrate_project_edits(row):
        if not row.get('project_pair'):return 0
        migrated=0
        for edit in row.get('edits',[]):
            if edit.get('kind')!='lama_ink':
                edit.update(kind='lama_ink',ink_style='auto',approved=False)
                migrated+=1
        if migrated:
            row.pop('output',None)
            row['undo']=[]
            row['message']=f'已改用 LaMa · {migrated} 框需重新勾选'
        return migrated

    @staticmethod
    def edit_rows(meta, *, project=False):
        return [{'id':r['id'],'label':r['label'],'origin':origin_for(r,project=project),'focus_review':bool(r.get('focus_review')),'clear':copy.deepcopy(r.get('shape',r['bbox_xyxy'])),'donor':copy.deepcopy(r.get('donor_shape',r.get('shape',r['bbox_xyxy']))),
                 'approved':False,'kind':('lama_ink' if project else r.get('recommended_mode') or ('flat_lettering' if r['label']!='sfx' else 'art')),'color':[24,24,24],**({'ink_style':'auto'} if project else {})}
                for r in meta['regions']]

    @staticmethod
    def _export_meta(row,*,include_sfx=True):
        meta=copy.deepcopy(row.get('meta') or service.manual_meta(row['source']))
        meta.pop('export_sha256',None)
        w,h=meta['width'],meta['height']
        prior={r['id']:r for r in meta['regions']}
        meta['regions']=[]
        for e in row['edits']:
            if e.get('donor_only'):continue
            if not include_sfx and e.get('label')=='sfx':continue
            a,b,c,d=geo.bounds(e['clear'])
            from .roundtrip_focus import pad
            old=prior.get(e['id'],{})
            shape=copy.deepcopy(e['clear'])
            same=(shape==old.get('shape',old.get('bbox_xyxy')) and e['label']==old.get('label'))
            if same and old.get('export_kind'):
                region=copy.deepcopy(old)
                region['shape']=shape
            else:
                margin=max(5,min(12,round(min(w,h)*.009)))
                region=dict(id=e['id'],label=e['label'],bbox_xyxy=[a,b,c,d],shape=shape,
                            gemini_context_bbox_xyxy=pad([a,b,c,d],w,h,margin),
                            export_kind='tight_reviewed',export_margin=margin)
            region['origin']=origin_for(e if 'origin' in e else old or e,project=bool(row.get('project_pair')))
            meta['regions'].append(region)
        return meta

    def _restore_imported_clean(self,row):
        if not self.dest or self._project_context is not None:return
        row.pop('imported_clean',None)
        row.pop('imported_clean_error',None)
        name=f"{row['source'].stem}.json"
        names=RestoreState._section_names(self,'08_手动清底图',records=True)
        if names is not None and name not in names:return
        try:
            plate=imported_clean.load(row['source'],self.dest)
            if plate:row['imported_clean']=plate
        except (OSError,ValueError,TypeError,AttributeError) as exc:
            row['imported_clean_error']=str(exc)

    def _restore_early_path(self,row):
        if not self.dest:return
        self._restore_imported_clean(row)
        try:
            name=f"{row['source'].stem}-检测清底.png"
            path=RestoreState._artifact_file(self,'07_清底预览',name)
            if path is None or not path.is_file():return
            if not detect_clean.paths(self.dest,row['source'])[0].is_file():return
            meta=self._early_meta(row)
            state=detect_clean.load(row['source'],meta,self.dest) or detect_clean.load(row['source'],meta,self.dest,free_only=True)
            if state:row['early_path']=state['path']
        except (OSError,ValueError,TypeError,KeyError):pass

    @staticmethod
    def _direct_eligible(row):
        row=row or {}
        skip={e['id'] for e in row.get('edits',[]) if e.get('no_paste')}
        return {r['id']:r for r in (row.get('meta') or {}).get('regions',[])
                if not r.get('focus_review') and r['id'] not in skip}

    @staticmethod
    def _is_white_return(row):
        return white_return_for_paste(((row or {}).get('registered') or {}).get('metrics'))

    def _install_export_state(self,row,meta,p):
        row.update(meta=meta,export=p,edits=self.edit_rows(meta),undo=[],message=f"已导出 · {len(meta['regions'])} 框" + (' · 有超大框待复核' if any(r.get('focus_review') for r in meta['regions']) else ''))
        for k in ('return','registered','output','direct_output','direct_output_signature','direct_excluded','direct_unchecked','translation_brush','result_brush'):
            row.pop(k,None)
