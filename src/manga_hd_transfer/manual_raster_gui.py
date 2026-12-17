"""Preview and confirm precise manual retouching inside QuickReview."""
from PySide6.QtCore import Qt,QThread,Signal
from PySide6.QtGui import QColor,QImage,QPixmap
from PySide6.QtWidgets import (QDialog,QVBoxLayout,QHBoxLayout,QLabel,QComboBox,QPushButton,QDialogButtonBox,QColorDialog)
from .gui_components import StableSpinBox as QSpinBox
import numpy as np
from .manual_raster import make_action,apply_action

from .manual_review_window import ResponsiveReviewPreview

class LamaPreviewWorker(QThread):
    completed=Signal(object)
    failed=Signal(str)
    def __init__(self,before,selection,opacity,parent=None,*,source=None,source_role='current'):
        super().__init__(parent);self.before=before;self.selection=selection;self.opacity=opacity;self.source=source;self.source_role=source_role
    def run(self):
        try:self.completed.emit(make_action(self.before,self.selection,'lama',opacity=self.opacity,source=self.source,source_role=self.source_role))
        except Exception as e:self.failed.emit(str(e))

class RasterDialog(QDialog):
    def __init__(self,book,selection,operation,parent=None,*,sample=None,before=None,recipe=None):
        super().__init__(parent);self.book=book;self.before=book.render() if before is None else before;self.selection=selection;self.operation=operation;self.action=None;self.paint_color=QColor('white');self.setWindowTitle('局部人工修复 · 先预览再应用');self.resize(770,570)
        root=QVBoxLayout(self);root.addWidget(QLabel('只修改框选 / 画笔 / 套索范围内像素；原图和原始 QA 不变。'))
        row=QHBoxLayout();root.addLayout(row);self.source=QComboBox();self.source.addItem('当前成品','current');self.source.addItem('日文母版','target');self.source.addItem('配准中文','source');self.source.addItem('Direct 底图','direct');row.addWidget(self.source)
        self.dx=QSpinBox();self.dx.setRange(-20000,20000);self.dx.setPrefix('取样 ΔX ');row.addWidget(self.dx);self.dy=QSpinBox();self.dy.setRange(-20000,20000);self.dy.setPrefix('ΔY ');row.addWidget(self.dy)
        self.radius=QSpinBox();self.radius.setRange(3 if operation=='exemplar' else (6 if operation=='texture' else 1),9 if operation=='exemplar' else (60 if operation=='texture' else 30));self.radius.setValue(5 if operation=='exemplar' else (20 if operation=='texture' else 3));self.radius.setPrefix('修复半径 ');row.addWidget(self.radius)
        self.opacity=QSpinBox();self.opacity.setRange(1,100);self.opacity.setValue(100);self.opacity.setSuffix('%');row.addWidget(self.opacity)
        self.feather=QSpinBox();self.feather.setRange(0,150);self.feather.setPrefix('柔边 ');self.feather.setSuffix(' px');self.feather.setEnabled(operation in ('clone','paint','overlay'));row.addWidget(self.feather);self.color=QPushButton('选色');row.addWidget(self.color);self.color.clicked.connect(self.choose_color);self.suggest=QPushButton('建议取样');row.addWidget(self.suggest);self.suggest.setEnabled(operation=='clone');self.suggest.clicked.connect(self.suggest_clone);self.directional=QPushButton('沿偏移方向取样');row.addWidget(self.directional);self.directional.setVisible(operation=='clone');self.directional.clicked.connect(self.suggest_directional_clone);self.lama_preview=QPushButton('AI 修复预览');row.addWidget(self.lama_preview);self.lama_preview.setVisible(operation=='lama');self.lama_preview.clicked.connect(self.run_lama);self.lama_worker=None
        for c in (self.source,self.dx,self.dy):c.setEnabled(operation in ('clone','overlay'))
        if operation=='lama':
            self.source.clear();self.source.addItem('AI 上下文：当前成品','current');self.source.addItem('AI 上下文：日文母版','target');self.source.setEnabled(True)
        if operation in ('overlay','texture'):self.source.setCurrentIndex(2);self.dx.setEnabled(False);self.dy.setEnabled(False)
        if operation=='exemplar':self.source.setCurrentIndex(1)
        self.radius.setEnabled(operation in ('telea','ns','texture','exemplar'));self.color.setEnabled(operation=='paint')
        # Show the immutable reference for operations that use one; omit unrelated controls.
        self.source.setVisible(operation in ('clone','overlay','texture','exemplar','lama'))
        for field in (self.dx,self.dy,self.radius,self.feather,self.color,self.suggest):
            field.setVisible(field.isEnabled())
        self.opacity.setPrefix('不透明度 ')
        self.opacity.setAccessibleName('写入不透明度')

        self.preview=ResponsiveReviewPreview();self.preview.setAlignment(Qt.AlignmentFlag.AlignCenter);self.preview.setMinimumHeight(120);root.addWidget(self.preview,1);self.status=QLabel();self.status.setWordWrap(True);root.addWidget(self.status)
        self.buttons=QDialogButtonBox(QDialogButtonBox.StandardButton.Apply|QDialogButtonBox.StandardButton.Cancel);root.addWidget(self.buttons);self.apply=self.buttons.button(QDialogButtonBox.StandardButton.Apply);self.apply.setText('确认应用');self.apply.clicked.connect(self.accept);self.buttons.rejected.connect(self.reject)
        self.source.currentIndexChanged.connect(self.refresh)
        for c in (self.dx,self.dy,self.radius,self.opacity,self.feather):c.valueChanged.connect(self.refresh)
        if sample and operation in ('clone','paint'):
            from .manual_raster import selection_mask
            role,pt=sample; role=('direct' if book.entry()['base']=='hole' else 'hole') if role=='hole' else role
            img=self.before if role=='current' else book.images.get(role)
            if img is not None:
                if operation=='paint':
                    b,g,r=map(int,img[pt[1],pt[0]]);self.paint_color=QColor(r,g,b)
                elif self.source.findData(role)>=0:
                    self.source.setCurrentIndex(self.source.findData(role));ys,xs=np.where(selection_mask(self.before.shape,selection));anchor=selection.get('points',[[int(xs.min()),int(ys.min())]])[0];self.dx.setValue(pt[0]-anchor[0]);self.dy.setValue(pt[1]-anchor[1])
        if recipe:
            role=recipe.get('source_role','current');idx=self.source.findData(role)
            if idx>=0:self.source.setCurrentIndex(idx)
            dx,dy=recipe.get('offset',(0,0));self.dx.setValue(dx);self.dy.setValue(dy);self.radius.setValue(recipe.get('radius',3));self.opacity.setValue(recipe.get('opacity',100));self.feather.setValue(recipe.get('feather',0) if operation in ('clone','paint','overlay') else 0);b,g,r=recipe.get('color',(255,255,255));self.paint_color=QColor(r,g,b)
        self.refresh()
        from .manual_review_window import configure_simple_review_dialog
        configure_simple_review_dialog(self)
    def run_lama(self):
        if self.lama_worker is not None and self.lama_worker.isRunning():return
        from .lama_manga_runtime import status
        s=status()
        if not s.ready:self.status.setText('LaMa Manga 未安装：'+s.detail);return
        self.action=None;self.apply.setEnabled(False);self.lama_preview.setEnabled(False);self.opacity.setEnabled(False);self.source.setEnabled(False);self.buttons.button(QDialogButtonBox.StandardButton.Cancel).setEnabled(False);self.status.setText('正在生成局部 AI 修复预览，尚未修改成品。')
        role=self.source.currentData();worker=LamaPreviewWorker(self.before,self.selection,self.opacity.value(),self,source=self.book.images['target'] if role=='target' else None,source_role=role);self.lama_worker=worker;worker.completed.connect(self.present_action);worker.failed.connect(self.status.setText);worker.finished.connect(self.lama_finished);worker.start()
    def lama_finished(self):
        self.lama_preview.setEnabled(True);self.opacity.setEnabled(True);self.source.setEnabled(True);self.buttons.button(QDialogButtonBox.StandardButton.Cancel).setEnabled(True);self.apply.setEnabled(self.action is not None)
    def reject(self):
        if self.lama_worker is not None and self.lama_worker.isRunning():return
        super().reject()
    def closeEvent(self,e):
        if self.lama_worker is not None and self.lama_worker.isRunning():e.ignore();return
        super().closeEvent(e)
    def suggest_clone(self):
        try:
            from .manual_clone_suggest import suggest_offset
            role=self.source.currentData();src=self.before if role=='current' else self.book.images[role]
            (dx,dy),diag=suggest_offset(self.before,self.selection,source=src,source_valid=self.book.valid if role=='source' else None)
            self.dx.setValue(dx);self.dy.setValue(dy);self.status.setText(self.status.text()+f"  供体边缘平均色差 {diag['context_mae']:.1f}，请目检确认。")
        except (ValueError,KeyError) as e:self.status.setText(str(e))
    def suggest_directional_clone(self):
        try:
            from .manual_clone_suggest import directional_donor
            from .manual_raster import selection_mask
            from .manual_smart_select import review_foreground
            if self.source.currentData()!='target':raise ValueError('定向取样请先选日文母版')
            dx,dy=self.dx.value(),self.dy.value()
            if abs(dx)<8 or abs(dx)>220:raise ValueError('先取样设置横向偏移（8至220像素）及纵向偏移，确定线条方向')
            src=self.book.images['target'];m=selection_mask(src.shape,self.selection);fg=review_foreground(self.book,'target')
            if fg is None:raise ValueError('缺少母版文字保护蒙版，拒绝自动建议')
            (x,y),diag=directional_donor(src,m,fg,dx_range=(max(-240,dx-20),min(240,dx+20)),slope=dy/dx)
            self.dx.setValue(x);self.dy.setValue(y);self.status.setText(self.status.text()+f" 定向供体色差 {diag['context_mae']:.1f}；请目检线条与网点。")
        except (ValueError,KeyError) as e:self.status.setText(str(e))
    def choose_color(self):
        c=QColorDialog.getColor(self.paint_color,self)
        if c.isValid():self.paint_color=c;self.refresh()
    def refresh(self,*_):
        self.action=None;self.apply.setEnabled(False)
        if self.operation=='lama':
            from .lama_manga_runtime import status
            s=status();self.lama_preview.setEnabled(s.ready);self.preview.clear();self.status.setText('点击 AI 修复预览，确认后才应用。' if s.ready else 'LaMa Manga 未安装：'+s.detail);return
        try:
            role=self.source.currentData();src=self.before if role=='current' else self.book.images[role];valid=self.book.valid if role=='source' else None
            from .manual_smart_select import review_foreground
            source_foreground=review_foreground(self.book,'source') if self.operation=='texture' else (review_foreground(self.book,'target') if self.operation=='exemplar' else None)
            if self.operation=='exemplar' and source_foreground is not None:
                import cv2
                source_foreground=cv2.dilate(source_foreground.astype(np.uint8),np.ones((9,9),np.uint8))>0
            c=self.paint_color;act=make_action(self.before,self.selection,self.operation,source=src,source_valid=valid,offset=(self.dx.value(),self.dy.value()),radius=self.radius.value(),color=(c.blue(),c.green(),c.red()),opacity=self.opacity.value(),source_role=role,source_foreground=source_foreground,feather=self.feather.value());self.present_action(act)
        except (ValueError,KeyError) as e:self.preview.clear();self.status.setText(str(e))
    def present_action(self,act):
        try:
            out=apply_action(self.before,act);x,y,u,v=act['box'];h,w=out.shape[:2];a,b,c,d=max(0,x-24),max(0,y-24),min(w,u+24),min(h,v+24)
            compare=np.concatenate([self.before[b:d,a:c],out[b:d,a:c]],axis=1);rgb=np.ascontiguousarray(compare[:,:,::-1]);im=QImage(rgb.data,rgb.shape[1],rgb.shape[0],rgb.strides[0],QImage.Format.Format_RGB888).copy();self.preview.setPixmap(QPixmap.fromImage(im));changed=int(np.count_nonzero(np.any(self.before!=out,axis=2)));self.status.setText(f'左：修复前　右：修复预览　｜　改变 {changed} 像素。确认后可撤销。');
            if act.get('texture_diagnostics'):
                f=act['texture_diagnostics'];self.status.setText(self.status.text()+f" 参考配色样本 {f['inliers']}/{f['samples']}，平均色差 {f['inlier_mae']:.1f}；非无损重建。")
            if act.get('exemplar_diagnostics'):
                f=act['exemplar_diagnostics'];self.status.setText(self.status.text()+f" 母版纹理供体 {f['steps']}块，匹配误差 {f['median_context_rmse']:.1f}；请检查画线及网点。")
            self.action=act;self.apply.setEnabled(changed>0 and not (self.lama_worker is not None and self.lama_worker.isRunning()))
        except (ValueError,KeyError) as e:self.preview.clear();self.status.setText(str(e))
