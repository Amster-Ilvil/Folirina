"""Explicit single-page MTU candidates. Never publish into the project workspace."""
from __future__ import annotations
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import cv2
import numpy as np
from PySide6.QtCore import Qt, QProcess, QTimer, QProcessEnvironment
from PySide6.QtGui import QPixmap
from PySide6.QtWidgets import (QDialog,QVBoxLayout,QHBoxLayout,QFormLayout,QLabel,QComboBox,
    QLineEdit,QPushButton,QPlainTextEdit,QFileDialog,QMessageBox,QCheckBox,QScrollArea,QTableWidget,QTableWidgetItem,QHeaderView)
from .gui_components import StableSpinBox as QSpinBox, StableDoubleSpinBox as QDoubleSpinBox
from .io_utils import read_image,write_image
from .modes.mtu_replace.installation import installation_paths
from .structured_layers import load_layers
from .structured_pairing import persisted_registration,pair_layers,_project
from .koharu_mask_codec import decode_mask
from .structured_mtu_rows import native_rows,from_workspace,bind_to_koharu
from .structured_background_guard import conservative_outline_mask, protect_repair
from .structured_white_bubble import repair_white_bubbles


def cache_recipes(root,source,target):
    """Candidate coordinates only; no automatic text or erase authority."""
    matrix=persisted_registration(root,source,target)
    sp=load_layers(root,source,role='source');tp=load_layers(root,target)
    paired=pair_layers(sp,tp,matrix);s={r.id:r for r in sp.regions};t={r.id:r for r in tp.regions}
    rows=[]
    for m in paired['matches']:
        if m['kind']!='text' or not t[m['target']].foreground:continue
        box=_project(s[m['source']].box,matrix,target.shape[:2])
        if box is None:continue
        x,y,u,v=box
        rows.append(dict(confirmed=False,target_id=m['target'],source_id=m['source'],box=[int(np.floor(x)),int(np.floor(y)),int(np.ceil(u)),int(np.ceil(v))],text='',direction='vertical',stroke=.08,alignment='left'))
    return rows,t


def selected_mask(rows,regions,shape,padding):
    if not 0<=padding<=10:raise ValueError('擦除扩张必须在 0–10 像素内')
    mask=np.zeros(shape,np.uint8);selected=set()
    for r in rows:
        tid=r.get('target_id');obj=regions.get(tid)
        if obj is None or obj.kind!='text' or not obj.foreground or tid in selected:raise ValueError('缺少唯一的 Koharu 文字证据：'+str(tid))
        selected.add(tid);m=decode_mask(obj.foreground,shape)
        if not m.any():raise ValueError('Koharu 蒙版为空')
        if padding:m=cv2.dilate(m,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(padding*2+1,padding*2+1)))
        mask|=m
    # A selected region must not erase an unselected independent text region.
    # Duplicate/group candidates may overlap; refuse instead of silently guessing.
    for tid,obj in regions.items():
        if tid in selected or obj.kind not in ('text','sfx') or not obj.foreground:continue
        m=decode_mask(obj.foreground,shape)>0
        if np.any(m & (mask>0)):
            raise ValueError('擦除蒙版与未选文字/效果字重叠，请改用人工确认的现有蒙版。')
    return mask


class StructuredMTUDialog(QDialog):
    def __init__(self,config,root,source_path,target_path,parent=None):
        super().__init__(parent);self.setWindowTitle('MTU / Koharu 排版 · 单页候选');self.resize(1040,780)
        self.config=config;self.root=Path(root) if root else None;self.target=Path(target_path);self.source=Path(source_path) if source_path else None
        self.process=None;self.tmp=None;self.stage='';self.output=None;self.regions={}
        layout=QVBoxLayout(self);note=QLabel('使用现有 Koharu / LaMa 与 MTU 或 Koharu 原生排版。Koharu 须通过独立工程手动导出 PNG。先确认中文文本、方向、坐标和擦除范围。候选只保存到新目录，不覆盖正式成品；可读取现有 MTU OCR/编辑结果；不重新识别。');note.setWordWrap(True);layout.addWidget(note)
        form=QFormLayout();layout.addLayout(form)
        self.mode=QComboBox();self.mode.addItem('Koharu 蒙版 + LaMa + 选定排版引擎','koharu');self.mode.addItem('已有擦除蒙版 + LaMa + 选定排版引擎','mask');self.mode.addItem('已有擦字底图 + 选定排版引擎','clean');self.mode.addItem('保守白描边 + LaMa + 选定排版引擎（灰度专项）','outline');self.mode.addItem('严格白底对白框修复（免 LaMa，实验）','white_bubble');form.addRow('修补底图模式',self.mode)
        self.renderer=QComboBox();self.renderer.addItem('MTU 原生（原有）','mtu');self.renderer.addItem('Koharu 0.106.0 原生工程交换（实验）','koharu');form.addRow('排版引擎',self.renderer)
        self.koharu_font=QLineEdit('Noto Sans CJK SC');form.addRow('Koharu 字体家族',self.koharu_font)
        self.koharu_spacing=QDoubleSpinBox();self.koharu_spacing.setRange(1,1.6);self.koharu_spacing.setSingleStep(.05);self.koharu_spacing.setValue(1.25);form.addRow('Koharu 多列距倍率',self.koharu_spacing)
        self.direction=QComboBox();self.direction.addItem('按每框方向（默认竖排）','source');self.direction.addItem('强制竖排','vertical');self.direction.addItem('强制横排','horizontal');self.direction.setCurrentIndex(1);form.addRow('排版方向',self.direction)
        self.padding=QSpinBox();self.padding.setRange(0,10);self.padding.setValue(4);form.addRow('Koharu 扩张（像素）',self.padding)
        self.mask=self._file_row(form,'擦除蒙版');self.clean=self._file_row(form,'擦字底图');self.font=QLineEdit(str(config.mtu_replace.font_path or ''));self.font.setPlaceholderText('沿用 MTU 配置');form.addRow('字体',self.font)
        if self.root:
            for name in ('mtu_erase_mask.png','target_clear_mask.png'):
                if (self.root/name).is_file():self.mask.setText(str(self.root/name));break
            for name in ('mtu_inpainted.png','target_clean_base.png','inpainted.png'):
                if (self.root/name).is_file():self.clean.setText(str(self.root/name));break
        line=QHBoxLayout();layout.addLayout(line);b=QPushButton('读取 Koharu 配对');b.clicked.connect(self.load_cache);line.addWidget(b)
        b=QPushButton('读取本页 MTU 文字框');b.clicked.connect(self.load_mtu_workspace);line.addWidget(b)
        b=QPushButton('导入 MTU 排版 JSON');b.clicked.connect(self.import_native);line.addWidget(b)
        b=QPushButton('导入候选 JSON');b.clicked.connect(self.import_rows);line.addWidget(b)
        label=QLabel('双击修改中文或方向；[BR] 表示换列。勾选框后核对蒙版。坐标为 TARGET；导入历史结果不自动确认。');label.setWordWrap(True);layout.addWidget(label)
        self.table=QTableWidget(0,5);self.table.setHorizontalHeaderLabels(['确认','中文 / 分列','方向','TARGET 坐标','来源']);self.table.horizontalHeader().setSectionResizeMode(1,QHeaderView.ResizeMode.Stretch);self.table.horizontalHeader().setSectionResizeMode(3,QHeaderView.ResizeMode.ResizeToContents);self.table.setColumnWidth(0,50);self.table.setColumnWidth(2,90);self.table.setMinimumHeight(190);layout.addWidget(self.table,1)
        self.editor=QPlainTextEdit('[]');self.editor.setMinimumHeight(120);self.editor.hide();layout.addWidget(self.editor)
        self.advanced=QCheckBox('显示高级 JSON');self.advanced.toggled.connect(self.editor.setVisible);layout.addWidget(self.advanced)
        self._table_sync=False;self.editor.textChanged.connect(self.refresh_table);self.table.itemChanged.connect(self.table_changed)
        self.confirm=QCheckBox('已核对原图、中文内容、所有选中坐标和擦除范围');layout.addWidget(self.confirm)
        self.status=QLabel('未运行');self.status.setWordWrap(True);layout.addWidget(self.status)
        controls=QHBoxLayout();layout.addLayout(controls);self.start=QPushButton('生成独立候选');self.start.clicked.connect(self.run);controls.addWidget(self.start);self.cancel=QPushButton('停止');self.cancel.setEnabled(False);self.cancel.clicked.connect(self.stop);controls.addWidget(self.cancel);self.close_btn=QPushButton('关闭');self.close_btn.clicked.connect(self.reject);controls.addWidget(self.close_btn)
        import sys
        if sys.platform == 'darwin':
            handoff = QPushButton('复制到 Koharu 并启动')
            handoff.clicked.connect(self.open_koharu_copy)
            controls.addWidget(handoff)
        self.import_koharu=QPushButton('验收 Koharu 导出的原尺寸 PNG');self.import_koharu.clicked.connect(self.accept_koharu_export);controls.addWidget(self.import_koharu)
        self.batch_koharu=QPushButton('Koharu 多页工程');self.batch_koharu.clicked.connect(self.open_koharu_batch);controls.addWidget(self.batch_koharu)
        self.preview=QLabel();self.preview.setAlignment(Qt.AlignmentFlag.AlignCenter);self.preview.setMinimumHeight(170);layout.addWidget(self.preview,1)
        self.mode.currentIndexChanged.connect(self._mode_changed);self.renderer.currentIndexChanged.connect(self._mode_changed);self._mode_changed()
        for widget in (self.editor,self.mask,self.clean,self.font,self.koharu_font):widget.textChanged.connect(lambda:self.confirm.setChecked(False))
        for widget in (self.direction,self.mode,self.renderer):widget.currentIndexChanged.connect(lambda:self.confirm.setChecked(False))
        self.padding.valueChanged.connect(lambda:self.confirm.setChecked(False));self.koharu_spacing.valueChanged.connect(lambda:self.confirm.setChecked(False))
    def _file_row(self,form,label):
        row=QHBoxLayout();field=QLineEdit();row.addWidget(field,1);b=QPushButton('选择');row.addWidget(b)
        def choose():
            path,_=QFileDialog.getOpenFileName(self,label,'','Images (*.png *.jpg *.jpeg *.webp)')
            if path:field.setText(path)
        b.clicked.connect(choose);form.addRow(label,row);return field
    def _mode_changed(self):
        mode=self.mode.currentData();native=self.renderer.currentData()=='koharu';self.koharu_font.setEnabled(native);self.koharu_spacing.setEnabled(native);self.font.setEnabled(not native);self.padding.setEnabled(mode=='koharu');self.mask.setEnabled(mode not in ('koharu','white_bubble'));self.clean.setEnabled(mode=='clean')
        if hasattr(self,'confirm'):
            self.confirm.setText('已核对所有文字框；确认粗蒙版内为灰度白描边黑字，须复核残影和纹理' if mode=='outline' else ('已核对选中文字所在对白框为纯白纸面且无插画；拒绝复杂背景' if mode=='white_bubble' else '已核对原图、中文内容、所有选中坐标和擦除范围'))
    def load_cache(self):
        try:
            if not self.root or not self.source:raise ValueError('缺少配对工作区，请先运行现有检测流程。')
            rows,self.regions=cache_recipes(self.root,read_image(self.source),read_image(self.target));self.editor.setPlainText(json.dumps(rows,ensure_ascii=False,indent=2));self.status.setText(f'{len(rows)} 个几何候选；需要人工填入中文并确认。')
        except (OSError,ValueError,TypeError,KeyError) as e:QMessageBox.warning(self,'无法读取 Koharu 缓存',str(e))
    def refresh_table(self):
        if self._table_sync:return
        try:
            rows=json.loads(self.editor.toPlainText())
            if not isinstance(rows,list) or any(not isinstance(r,dict) for r in rows):return
        except ValueError:return
        self._table_sync=True
        try:
            self.table.setRowCount(len(rows))
            for i,r in enumerate(rows):
                c=QTableWidgetItem();c.setFlags(Qt.ItemFlag.ItemIsEnabled|Qt.ItemFlag.ItemIsSelectable|Qt.ItemFlag.ItemIsUserCheckable);c.setCheckState(Qt.CheckState.Checked if r.get('confirmed') is True else Qt.CheckState.Unchecked);self.table.setItem(i,0,c)
                for j,value in enumerate((r.get('text',''),r.get('direction','vertical'),str(r.get('box',[])),r.get('origin','Koharu / 手工')),1):
                    item=QTableWidgetItem(str(value))
                    if j>=3:item.setFlags(item.flags() & ~Qt.ItemFlag.ItemIsEditable)
                    self.table.setItem(i,j,item)
        finally:self._table_sync=False
    def table_changed(self,item):
        if self._table_sync:return
        try:
            rows=json.loads(self.editor.toPlainText());r=rows[item.row()];col=item.column()
            if col==0:r['confirmed']=item.checkState()==Qt.CheckState.Checked
            elif col==1:r['text']=item.text();r['confirmed']=False
            elif col==2:
                value={'竖排':'vertical','横排':'horizontal','v':'vertical','h':'horizontal'}.get(item.text(),item.text())
                if value not in ('vertical','horizontal'):raise ValueError('方向必须是 vertical / horizontal 或竖排 / 横排')
                r['direction']=value;r['confirmed']=False
            else:return
            self.editor.setPlainText(json.dumps(rows,ensure_ascii=False,indent=2))
        except (ValueError,IndexError,TypeError) as exc:self.status.setText(str(exc));self.refresh_table()
    def _use_native(self,rows,issues):
        if not rows:raise ValueError('没有可导入的 MTU 中文框：'+'；'.join(issues[:5]))
        if self.mode.currentData() not in ('koharu','white_bubble') and issues:raise ValueError('整页底图/蒙版存在无法导入的文字框；拒绝漏字：'+'；'.join(issues[:5]))
        if self.mode.currentData() in ('koharu','white_bubble'):
            if not self.root or not self.source:raise ValueError('Koharu 模式需要当前页中日缓存；否则请选择已有蒙版/底图。')
            candidates,self.regions=cache_recipes(self.root,read_image(self.source),read_image(self.target));rows,extra=bind_to_koharu(rows,candidates);issues+=extra
        self.editor.setPlainText(json.dumps(rows,ensure_ascii=False,indent=2));self.direction.setCurrentIndex(self.direction.findData('source'))
        n=sum(bool(r.get('text')) for r in rows);self.status.setText(f'已读取 {n} 个中文框；全部待确认。统一使用当前字体；字号自动适配。'+(' 跳过/冲突：'+'；'.join(issues) if issues else ''))
    def load_mtu_workspace(self):
        try:
            if not self.root:raise ValueError('无本页工作区')
            rows,issues=from_workspace(self.root,read_image(self.target));self._use_native(rows,issues)
        except Exception as exc:QMessageBox.warning(self,'读取本页 MTU 失败',str(exc))
    def import_native(self):
        path,_=QFileDialog.getOpenFileName(self,'MTU 排版 JSON（须对应当前 TARGET 原图）','','JSON (*.json)')
        if path:
            try:
                rows,issues=native_rows(json.loads(Path(path).read_text(encoding='utf-8-sig')),read_image(self.target).shape);self._use_native(rows,issues)
            except Exception as exc:QMessageBox.warning(self,'读取 MTU JSON 失败',str(exc))
    def import_rows(self):
        path,_=QFileDialog.getOpenFileName(self,'确认文本框 JSON','','JSON (*.json)')
        if path:
            try:
                rows=json.loads(Path(path).read_text(encoding='utf-8-sig'));self.editor.setPlainText(json.dumps(rows,ensure_ascii=False,indent=2))
            except (OSError,ValueError) as e:QMessageBox.warning(self,'读取失败',str(e))
    def run(self):
        try:
            if not self.confirm.isChecked():raise ValueError('必须先核对文本及蒙版范围。')
            all_rows=json.loads(self.editor.toPlainText());rows=[r for r in all_rows if r.get('confirmed') is True]
            if self.mode.currentData() not in ('koharu','white_bubble') and len(rows)!=len(all_rows):raise ValueError('整页蒙版/底图不能跳过未确认文字框；请确认全部框或改用局部蒙版。')
            if not rows:raise ValueError('没有已确认文本框')
            mode=self.mode.currentData();self.run_mode=mode;self.repair_log=None;self.background_report=None;self.outline_report=None;target=read_image(self.target);h,w=target.shape[:2]
            for r in rows:
                box=r.get('box',[])
                if len(box)!=4 or not 0<=box[0]<box[2]<=w or not 0<=box[1]<box[3]<=h or not str(r.get('text','')).strip():raise ValueError('存在无效文本框')
            self.native_run=self.renderer.currentData()=='koharu'
            if self.native_run:
                # Keep original MTU path untouched; Koharu needs no MTU installation.
                self.native_font=self.koharu_font.text().strip();self.native_spacing=self.koharu_spacing.value();self.native_direction=self.direction.currentData()
                from .structured_koharu_bridge import make_layers
                make_layers(rows,w,h,self.native_font,self.native_direction,self.native_spacing)
            else:
                mturoot,python,profile=installation_paths(self.config.mtu_replace.model_dump());mtusrc=mturoot/'manga_translator'
                script=Path(__file__).resolve().parents[2]/'scripts'/'structured_mtu_render_probe.py'
                if not all(p.is_file() for p in (python,profile,script,mtusrc/'rendering/text_render/_render.py')):raise ValueError('未找到本机 MTU Python、配置或渲染脚本。源码版需要完整 scripts 目录。')
                font=self.font.text().strip() or str(json.loads(profile.read_text(encoding='utf-8-sig')).get('render',{}).get('font_family') or '')
                if not font:raise ValueError('请选择支持中文的字体')
            folder=QFileDialog.getExistingDirectory(self,'选择候选导出父目录')
            if not folder:return
            from uuid import uuid4
            parent=Path(folder).resolve()
            if self.root and parent.is_relative_to(self.root.resolve()):raise ValueError('请导出到页面工作区之外。')
            self.output=parent/(('Koharu-candidate-' if self.native_run else 'MTU-candidate-')+self.target.stem+'-'+uuid4().hex[:8]);self.tmp=TemporaryDirectory(prefix='folirina-mtu-candidate-');work=Path(self.tmp.name)
            if mode in ('koharu','white_bubble'):
                # Re-read cache at execution; stale JSON IDs cannot bypass target identity.
                suggested,self.regions=cache_recipes(self.root,read_image(self.source),target)
                by_id={r['target_id']:r for r in suggested}
                for r in rows:
                    ref=by_id.get(r.get('target_id'))
                    if not ref or ref['source_id']!=r.get('source_id') or ref['box']!=r['box']:raise ValueError('缓存配对或坐标已变更；请重新读取配对。')
                if mode=='white_bubble':
                    white_clean,mask,self.background_report=repair_white_bubbles(target,rows,self.regions)
                else:mask=selected_mask(rows,self.regions,(h,w),self.padding.value())
            else:
                mask=cv2.imdecode(np.fromfile(self.mask.text(),np.uint8),cv2.IMREAD_GRAYSCALE)
                if mask is None or mask.shape!=(h,w):raise ValueError('蒙版尺寸不匹配')
            if not 0<np.count_nonzero(mask>=128)<.65*mask.size:raise ValueError('无效擦除范围')
            if mode=='outline':
                # Explicit user-selected experiment; do not automatically shrink standard masks.
                mask,self.outline_report=conservative_outline_mask(target,mask)
            write_image(work/'target.png',target);write_image(work/'erase.png',mask);(work/'regions.json').write_text(json.dumps(rows,ensure_ascii=False),encoding='utf-8')
            if not self.native_run:self.render_command=[str(python),str(script),'--mtu-source',str(mtusrc),'--target',str(work/'target.png'),'--erase',str(work/'erase.png'),'--regions',str(work/'regions.json'),'--font',font,'--direction',self.direction.currentData(),'--output',str(self.output),'--clean',str(work/'clean.png')]
            self.batch_koharu.setEnabled(False);self.import_koharu.setEnabled(False);self.start.setEnabled(False);self.cancel.setEnabled(True);self.close_btn.setEnabled(False);self.table.setEnabled(False);self.editor.setEnabled(False)
            if mode=='white_bubble':
                write_image(work/'clean.png',white_clean);self.render_or_prepare()
            elif mode=='clean':
                clean=read_image(self.clean.text())
                if clean.shape!=target.shape or not np.array_equal(clean[mask<128],target[mask<128]):raise ValueError('既有擦字底图与蒙版不一致，拒绝合成')
                write_image(work/'clean.png',clean);self.render_or_prepare()
            else:
                from .lama_manga_runtime import status
                rt=status(self.config.inpainting.lama_model_path)
                if not rt.ready:raise ValueError(rt.detail)
                self.launch([str(rt.python_path),str(rt.runner_path),'--input',str(work/'target.png'),'--mask',str(work/'erase.png'),'--output',str(work/'clean.png'),'--weights',str(rt.model_path),'--device','cpu'],'修补')
        except Exception as e:self.finish_error(str(e))
    def render_or_prepare(self):
        if not self.native_run:self.launch(self.render_command,'排版');return
        try:
            from .structured_koharu_bridge import prepare_candidate
            work=Path(self.tmp.name)
            prepare_candidate(self.output,work/'clean.png',json.loads((work/'regions.json').read_text()),self.native_font,self.native_direction,self.native_spacing)
            if self.run_mode=='white_bubble':
                import shutil
                shutil.copyfile(work/'erase.png',self.output/'erase.png')
            (self.output/'candidate_run.json').write_text(json.dumps({'mode':self.run_mode,'real_lama_inference':bool(self.repair_log),'repair_log':self.repair_log,'publication_authority':False,'outline':self.outline_report,'background_guard':self.background_report,'renderer':'koharu_project_exchange'},ensure_ascii=False,indent=2),encoding='utf-8')
            self.status.setText('Koharu 工程已生成（尚未渲染）：'+str(self.output/'candidate.khr')+'。请在 Koharu 0.106.0 打开/导入此独立工程，导出原尺寸 PNG 后点击验收。');self.reset()
        except Exception as e:self.finish_error(str(e))
    def open_koharu_copy(self):
        if self.process:
            return
        try:
            from .structured_koharu_mac import open_project_copy
            if not self.output:
                raise ValueError('请先生成独立单页候选。')
            destination = open_project_copy(self.output / 'candidate.khr')
            self.status.setText(f'请在 Koharu 项目列表打开 {destination.stem}，导出 PNG 后返回验收。')
        except (OSError, ValueError, TimeoutError) as error:
            self.status.setText(str(error))

    def open_koharu_batch(self):
        if self.process:return
        from .structured_koharu_batch_gui import KoharuBatchDialog
        KoharuBatchDialog(self.root,self).exec()
    def accept_koharu_export(self):
        if self.process:return
        try:
            from .structured_koharu_bridge import accept_native_png
            folder=QFileDialog.getExistingDirectory(self,'选择 Koharu 候选目录',str(self.output or ''))
            if not folder:return
            if self.root and Path(folder).resolve().is_relative_to(self.root.resolve()):raise ValueError('请勿向正式工作区写入候选。')
            png,_=QFileDialog.getOpenFileName(self,'选择 Koharu 原尺寸 PNG','','PNG (*.png)')
            if not png:return
            receipt=accept_native_png(folder,png);pix=QPixmap(str(Path(folder)/'result.png'));self.preview.setPixmap(pix.scaled(720,300,Qt.AspectRatioMode.KeepAspectRatio,Qt.TransformationMode.SmoothTransformation));self.status.setText('Koharu 导出通过像素验收，须人工复核文本与字体（未写回工程）：'+folder)
        except Exception as e:self.status.setText('Koharu 验收失败：'+str(e))
    def launch(self,cmd,stage):
        self.stage=stage;self.status.setText('正在'+stage+'…');self.process=QProcess(self);env=QProcessEnvironment.systemEnvironment()
        for key in ('PYTHONHOME','PYTHONPATH','QT_PLUGIN_PATH','QT_QPA_PLATFORM_PLUGIN_PATH'):env.remove(key)
        for key,value in [('QT_QPA_PLATFORM','offscreen'),('HF_HUB_OFFLINE','1'),('TRANSFORMERS_OFFLINE','1')]:env.insert(key,value)
        self.process.setProcessEnvironment(env);self.process.setProcessChannelMode(QProcess.ProcessChannelMode.MergedChannels)
        self.process.finished.connect(self.process_done);self.process.errorOccurred.connect(self.process_error);self.timer=QTimer(self);self.timer.setSingleShot(True);self.timer.timeout.connect(self.stop);self.timer.start(self.config.mtu_replace.timeout_seconds*1000);self.process.start(cmd[0],cmd[1:])
    def process_error(self,error):
        if error==QProcess.ProcessError.FailedToStart and self.process:
            message=self.process.errorString();self.process.deleteLater();self.process=None;self.finish_error(message)
    def process_done(self,code,status):
        if not self.process:return
        self.timer.stop();log=bytes(self.process.readAllStandardOutput()).decode('utf-8','replace');self.process.deleteLater();self.process=None
        if code or status!=QProcess.ExitStatus.NormalExit:self.finish_error(log[-2400:] or '候选任务已停止或失败');return
        if self.stage=='修补':
            if 'real_inference=True' not in log:self.finish_error('LaMa 未返回真实推理回执');return
            self.repair_log=log
            try:
                work=Path(self.tmp.name);clean=read_image(work/'clean.png');target=read_image(work/'target.png');mask=cv2.imdecode(np.fromfile(work/'erase.png',np.uint8),cv2.IMREAD_GRAYSCALE)
                clean,self.background_report=protect_repair(target,clean,mask);write_image(work/'clean.png',clean)
            except Exception as e:self.finish_error(str(e));return
            self.render_or_prepare();return
        try:
            receipt=json.loads((self.output/'receipt.json').read_text());assert receipt['outside_authority_changed']==0 and receipt['review_required'];(self.output/'candidate_run.json').write_text(json.dumps({'mode':self.run_mode,'real_lama_inference':bool(self.repair_log),'repair_log':self.repair_log,'publication_authority':False,'outline':self.outline_report,'background_guard':self.background_report},ensure_ascii=False,indent=2),encoding='utf-8');pix=QPixmap(str(self.output/'result.png'));self.preview.setPixmap(pix.scaled(720,300,Qt.AspectRatioMode.KeepAspectRatio,Qt.TransformationMode.SmoothTransformation));self.status.setText('候选已导出（未写回工程，须复核残影/纹理）：'+str(self.output));self.reset()
        except Exception as e:self.finish_error(str(e))
    def stop(self):
        if self.process:self.process.kill()
    def reset(self):
        if hasattr(self,'timer'):self.timer.stop()
        if self.tmp:self.tmp.cleanup();self.tmp=None
        self.batch_koharu.setEnabled(True);self.import_koharu.setEnabled(True);self.start.setEnabled(True);self.cancel.setEnabled(False);self.close_btn.setEnabled(True);self.table.setEnabled(True);self.editor.setEnabled(True)
    def finish_error(self,message):self.reset();self.status.setText('未完成：'+message)
    def reject(self):
        if self.process and self.process.state()!=QProcess.ProcessState.NotRunning:self.stop();return
        self.reset();super().reject()
