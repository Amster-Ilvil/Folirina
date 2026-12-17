"""Two independent manual glyph masks, explicit inference and preview/commit."""
import cv2
import logging
import numpy as np
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QDialog,QVBoxLayout,QHBoxLayout,QLabel,QComboBox,QSpinBox,QPushButton,QCheckBox,QDialogButtonBox,QFileDialog,QMessageBox
from .manual_raster import selection_mask,bitmap_selection,apply_action
from .manual_hole_lama import glyph_window,prepare_masks,make_hole_lama_action,place_source,placed_source_exclusion

logger=logging.getLogger(__name__)
from .manual_review_window import ReviewDialog
from .gui_components import StableComboBox as QComboBox, StableSpinBox as QSpinBox

class HoleLamaDialog(ReviewDialog):
    def __init__(self,book,authorization,parent=None):
        super().__init__(parent)
        from .quick_review_gui import Canvas
        self.book=book;self.authorization=authorization;self.before=book.render();self.action=None;self.outline_proposal=False
        scope=selection_mask(self.before.shape,authorization);ys,xs=np.where(scope);self.box=(int(xs.min()),int(ys.min()),int(xs.max()+1),int(ys.max()+1));x,y,u,v=self.box
        if (u-x)*(v-y)>1_000_000:raise ValueError('请缩小授权区（最大100万像素）')
        self.sl=np.s_[y:v,x:u];self.scope=scope;self.crops={r:book.images[r][self.sl].copy() for r in ('source','target')};self.strokes={r:[] for r in (*self.crops,"exclude")}
        self.resize(1100,740);self.setWindowTitle('人工窄孔 + LaMa 修底（独立复核）');root=QVBoxLayout(self)
        root.addWidget(QLabel('默认只修改孔和清除蒙版；取消保护选项可重建整个授权区，未圈入中文孔的旧编辑可能被恢复。请分别圈出全部需清除的日文和全部需保留的中文；支持画笔、套索、减笔。生成预览后才可确认。'))
        row=QHBoxLayout();root.addLayout(row);self.tool=QComboBox();self.tool.addItem('矩形吸附白描边','white');self.tool.addItem('矩形吸附黑字','dark');self.tool.addItem('矩形精确蒙版','rect');self.tool.addItem('画笔精确蒙版','brush');self.tool.addItem('套索精确蒙版','polygon');row.addWidget(self.tool)
        self.subtract=QCheckBox('减笔');row.addWidget(self.subtract)
        self.exclude=QCheckBox('SOURCE 排除（水印/非正文）');row.addWidget(self.exclude);self.exclude.toggled.connect(self.refresh)
        self.repeat=QPushButton('跨页水印建议…');row.addWidget(self.repeat);self.repeat.clicked.connect(self.suggest_repeat)
        self.outline_button=QPushButton('推荐联合白描边（竖排）');row.addWidget(self.outline_button);self.outline_button.clicked.connect(self.suggest_outline)
        def spin(label,lo,hi,value):
            s=QSpinBox();s.setRange(lo,hi);s.setValue(value);s.setPrefix(label);row.addWidget(s);return s
        primary=row;row=QHBoxLayout();root.addLayout(row);thresholds=row
        self.st=spin('中文白阈 ',0,255,218);self.tt=spin('日文白阈 ',0,255,222);self.sd=spin('中文黑阈 ',0,255,100);self.td=spin('日文黑阈 ',0,255,100);self.sp=spin('中文扩边 ',0,12,2);self.tp=spin('日文扩边 ',0,12,5);self.feather=spin('孔柔边 ',0,12,2);row=primary;self.radius=spin('画笔 ',1,150,12)
        row=QHBoxLayout();root.addLayout(row)
        placement=row
        self.dx=spin('中文横移 ', -300,300,0);self.dy=spin('中文纵移 ', -300,300,0);self.scale=spin('中文比例 % ',50,150,100)
        row.addWidget(QLabel('移动/缩放需取消“仅修改孔”以清除旧文字；保持授权区避开边框。'))
        self.preserve=QCheckBox('仅修改孔与清除蒙版（保留其余旧编辑）');self.preserve.setChecked(True);primary.addWidget(self.preserve);self.preserve.toggled.connect(self.refresh)
        self.views={};panel=QHBoxLayout();root.addLayout(panel,1)
        for role,label in [('source','配准中文 · 窄孔'),('target','高清日文 · LaMa 清除'),('result','候选预览')]:
            col=QVBoxLayout();panel.addLayout(col,1);col.addWidget(QLabel(label));canvas=Canvas(role!='result');self.views[role]=canvas;col.addWidget(canvas,1);canvas.display(self.before[self.sl] if role=='result' else self.crops[role]);canvas.locate()
            if role!='result':
                canvas.drawn.connect(lambda a,r=role:self.add(r,a));btn=QPushButton('撤销一笔');col.addWidget(btn);btn.clicked.connect(lambda _,r=role:self.undo(r));btn=QPushButton('清空此层');col.addWidget(btn);btn.clicked.connect(lambda _,r=role:self.clear(r))
        self.status=QLabel('请分别标记中日文字。仅适用于匹配的黑白／相近底图，不自动批准。');self.status.setWordWrap(True);root.addWidget(self.status)
        buttons=QDialogButtonBox(QDialogButtonBox.StandardButton.Apply|QDialogButtonBox.StandardButton.Cancel);root.addWidget(buttons);self.commit=buttons.button(QDialogButtonBox.StandardButton.Apply);self.commit.setText('确认应用');self.commit.setEnabled(False);self.commit.clicked.connect(self.accept);buttons.rejected.connect(self.reject);self.generate=buttons.addButton('生成真实 LaMa 预览',QDialogButtonBox.ButtonRole.ActionRole);self.generate.clicked.connect(self.preview)
        self.tool.currentIndexChanged.connect(self.set_tool);self.radius.valueChanged.connect(self.set_tool)
        for s in (self.st,self.tt,self.sd,self.td,self.sp,self.tp,self.feather,self.dx,self.dy,self.scale):s.valueChanged.connect(self.refresh)
        from .manual_review_window import configure_review_window
        configure_review_window(self,root,[("选区工具",[primary]),("阈值与扩边",[thresholds]),("位置与比例",[placement])],panel)
        self.set_tool();self.refresh()
    def suggest_outline(self):
        # Do not replace a reviewer’s strokes or expand the authorization.
        if any(self.strokes.values()):
            self.status.setText('已有人工笔画，请先清空各层再生成联合建议。');return
        if self.exclude.isChecked():
            self.status.setText('请先退出 SOURCE 排除模式。');return
        from .manual_outline_suggest import suggest_outline_columns
        controls=(self.st,self.tt,self.sp,self.tp,self.feather)
        old=[c.value() for c in controls]
        try:
            if not self.preserve.isChecked() or (self.dx.value(),self.dy.value(),self.scale.value())!=(0,0,100):
                raise ValueError('推荐模式仅支持原位、仅修改孔与清除蒙版')
            boxes=suggest_outline_columns(self.crops['source'],self.crops['target'])
            for c,v in zip(controls,(227,230,1,4,1)):
                c.blockSignals(True);c.setValue(v);c.blockSignals(False)
            self.outline_proposal=True
            for role in ('source','target'):
                self.strokes[role]=[('white',{'kind':'rect','box':b},False) for b in boxes[role]]
            self.refresh()
            if not self.generate.isEnabled():raise ValueError(self.status.text())
            self.status.setText(f"推荐中日各 {len(boxes['source'])} 列（未确认），请检查蒙版，可撤销/减笔；生成预览后才能应用。")
        except Exception as e:
            self.outline_proposal=False
            for role in ('source','target'):self.strokes[role].clear()
            for c,v in zip(controls,old):
                c.blockSignals(True);c.setValue(v);c.blockSignals(False)
            self.refresh();self.status.setText(str(e))
    def guard_outline(self,write):
        if self.outline_proposal:
            from .manual_outline_suggest import protect_previous_edits
            if not self.preserve.isChecked() or (self.dx.value(),self.dy.value(),self.scale.value())!=(0,0,100):
                raise ValueError('推荐模式只能原位修改孔与清除蒙版')
            protect_previous_edits(self.before,self.book.images['target'],write)
            if hasattr(self.book,'entry'):
                for i in self.book.entry()['checked']:
                    x,y,u,v=self.book.pages[self.book.page_id]['regions'][i]['box']
                    if write[y:v,x:u].any():raise ValueError('推荐蒙版与已确认问题框重叠，请先标记待修或缩小选区')
    def suggest_repeat(self):
        from .source_repeat_review import load,suggest,project_candidate,protect_confirmed_glyphs
        from .quick_review import read_rgb
        path=QFileDialog.getOpenFileName(self.native_dialog_parent(),'选择已确认跨页水印模板','','水印模板 (*.json)')[0]
        if not path:return
        try:
            page=self.book.pages[self.book.page_id];raw=read_rgb(self.book._file(page,'source'));d=suggest(raw,load(path))
            if not d['candidate']:raise ValueError('未获得可信候选；不修改蒙版。')
            mask=project_candidate(d['candidate'],page['matrix'],raw.shape[:2],self.scope,self.book.valid)
            if not mask.any():raise ValueError('候选不在当前授权区。')
            confirmed=np.zeros(self.scope.shape,bool);confirmed[self.sl]=self.mask('source')
            if not confirmed.any():raise ValueError('请先精确框选并确认要保留的中文正文，再导入水印建议。')
            mask,guard=protect_confirmed_glyphs(mask,confirmed,radius=max(2,self.sp.value()+1))
            if not mask.any():raise ValueError('候选与已选正文冲突；请检查正文蒙版并手动标记。')
            local=mask[self.sl];self.views['source'].preview_mask(local.astype(np.uint8)*255)
            msg=f"重复图案匹配 {d['score']:.3f}。已保护选中正文，重叠 {guard['confirmed_overlap']} px。蓝色建议仍非精确水印蒙版。是否加入 SOURCE 排除草稿？请减笔保护正文，再生成 LaMa 预览。"
            if QMessageBox.question(self.native_dialog_parent(),'跨页建议（人工确认）',msg)!=QMessageBox.StandardButton.Yes:self.refresh();return
            if len(self.strokes['exclude'])>=128:raise ValueError('排除笔画已满，请撤销或清空。')
            self.strokes['exclude'].append(('rect',bitmap_selection(local),False));self.exclude.setChecked(True);self.refresh()
        except Exception as e:self.refresh();self.status.setText(str(e))
    def set_tool(self,*_):
        mode=self.tool.currentData()
        for r in self.crops:self.views[r].tool=mode if mode in ('brush','polygon') else 'rect';self.views[r].radius=self.radius.value()
    def add(self,role,a):
        if role=='source' and self.exclude.isChecked():role='exclude'
        if len(self.strokes[role])>=128:self.status.setText('最多128笔，请先撤销或清空。');return
        self.strokes[role].append(("rect" if role=="exclude" else self.tool.currentData(),a,self.subtract.isChecked()));self.refresh()
    def undo(self,role):
        if role=="source" and self.exclude.isChecked():role="exclude"
        if self.strokes[role]:self.strokes[role].pop()
        if not any(self.strokes.values()):self.outline_proposal=False
        self.refresh()
    def clear(self,role):
        if role=="source" and self.exclude.isChecked():role="exclude"
        self.strokes[role].clear()
        if not any(self.strokes.values()):self.outline_proposal=False
        self.refresh()
    def mask(self,role):
        im=self.crops["source" if role=="exclude" else role];m=np.zeros(im.shape[:2],bool)
        for mode,a,sub in self.strokes[role]:
            if mode in ('white','dark') and not sub:
                thr=((self.st if role=='source' else self.tt) if mode=='white' else (self.sd if role=='source' else self.td)).value()
                hit=glyph_window(im,[a['box']],thr,white=mode=='white',hull=mode=='white' and role=='target')>0
            else:hit=selection_mask(im.shape,a)
            m[hit]=not sub
        return m
    def masks(self):
        sels=[]
        for r in ('source','target'):
            m=np.zeros(self.scope.shape,bool);m[self.sl]=self.mask(r);sels.append(bitmap_selection(m))
        return sels
    def exclusion_selection(self):
        m=np.zeros(self.scope.shape,bool);m[self.sl]=self.mask('exclude')
        return bitmap_selection(m) if m.any() else None
    def placed(self,s):
        if self.preserve.isChecked() and (self.dx.value(),self.dy.value(),self.scale.value())!=(0,0,100):raise ValueError('移动或缩放文字必须重建授权区，防止旧中文残留')
        return place_source(self.book.images['source'],self.authorization,s,self.book.valid,dx=self.dx.value(),dy=self.dy.value(),scale=self.scale.value())
    def refresh(self,*_):
        self.action=None;self.commit.setEnabled(False);self.views['result'].display(self.before[self.sl]);self.views['result'].preview_mask()
        try:
            for r in self.crops:self.views[r].preview_mask(self.mask('exclude' if r=='source' and self.exclude.isChecked() else r).astype(np.uint8)*255)
            s,t=self.masks();ex=self.exclusion_selection()
            if ex is not None and self.preserve.isChecked():raise ValueError('SOURCE 排除需要取消“仅修改孔”以重建授权区，防止旧水印残留')
            placed,ps,pv=self.placed(s);excluded=placed_source_exclusion(self.book.images['source'],self.authorization,s,ex,dx=self.dx.value(),dy=self.dy.value(),scale=self.scale.value());scope,sm,tm,a,_=prepare_masks(self.before,placed,self.book.images['target'],self.authorization,ps,t,valid=pv,source_pad=self.sp.value(),target_pad=self.tp.value(),feather=self.feather.value(),source_exclusion=excluded);self.guard_outline(tm|(a>0));self.views['result'].preview_mask(np.rint(a[self.sl]*255).astype(np.uint8));self.views['target'].preview_mask(tm[self.sl].astype(np.uint8)*255);self.status.setText(f'中文锁定 {sm.sum()} px；日文清除 {tm.sum()} px；SOURCE 排除 {int((scope&excluded).sum()) if excluded is not None else 0} px。请目检蒙版后生成候选。');self.generate.setEnabled(True)
        except Exception as e:self.generate.setEnabled(False);self.status.setText(str(e))
    def preview(self):
        self.action=None;self.commit.setEnabled(False);self.generate.setEnabled(False);self.status.setText('正在运行真实 LaMa；不会修改当前复核稿。');self.repaint()
        try:
            s,t=self.masks()
            if self.outline_proposal:
                placed,ps,pv=self.placed(s);excluded=placed_source_exclusion(self.book.images['source'],self.authorization,s,self.exclusion_selection(),dx=self.dx.value(),dy=self.dy.value(),scale=self.scale.value())
                _,_,tm,alpha,_=prepare_masks(self.before,placed,self.book.images['target'],self.authorization,ps,t,valid=pv,source_pad=self.sp.value(),target_pad=self.tp.value(),feather=self.feather.value(),source_exclusion=excluded);self.guard_outline(tm|(alpha>0))
            a=make_hole_lama_action(self.before,self.book.images['source'],self.book.images['target'],self.authorization,s,t,valid=self.book.valid,source_pad=self.sp.value(),target_pad=self.tp.value(),feather=self.feather.value(),write_policy="masks" if self.preserve.isChecked() else "scope",source_dx=self.dx.value(),source_dy=self.dy.value(),source_scale=self.scale.value(),source_exclusion=self.exclusion_selection());out=apply_action(self.before,a)
            if self.outline_proposal:a['outline_proposal_used']=True
            self.views['result'].display(out[self.sl]);self.views['result'].preview_mask();self.action=a;self.commit.setEnabled(True);self.status.setText('真实 LaMa 推理通过；仅在授权区写入。请核对残笔、描边、纹理及孔边，确认后才保存为待审稿。')
        except Exception as e:
            logger.exception('Hole LaMa preview failed');self.status.setText(str(e))
        finally:
            if self.action is not None:self.generate.setEnabled(True)
            else:
                try:
                    s,t=self.masks();ex=self.exclusion_selection()
                    if ex is not None and self.preserve.isChecked():raise ValueError('SOURCE 排除需要重建授权区')
                    placed,ps,pv=self.placed(s);excluded=placed_source_exclusion(self.book.images['source'],self.authorization,s,ex,dx=self.dx.value(),dy=self.dy.value(),scale=self.scale.value())
                    _,_,tm,alpha,_=prepare_masks(self.before,placed,self.book.images['target'],self.authorization,ps,t,valid=pv,source_pad=self.sp.value(),target_pad=self.tp.value(),feather=self.feather.value(),source_exclusion=excluded);self.guard_outline(tm|(alpha>0));self.generate.setEnabled(True)
                except Exception:self.generate.setEnabled(False)
