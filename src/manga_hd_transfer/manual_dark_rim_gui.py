"""Explicit preview gate: mask and repaired image are both visible before write."""
import numpy as np
from PySide6.QtCore import Qt,QThread,Signal
from PySide6.QtGui import QImage,QPixmap
from PySide6.QtWidgets import (QComboBox,QDialog,QDialogButtonBox,QLabel,QHBoxLayout,QVBoxLayout,QPushButton)
from .gui_components import StableSpinBox as QSpinBox
from .manual_dark_rim import propose,rim_mask
from .manual_raster import apply_action,selection_mask,bitmap_selection

from .manual_review_window import ResponsiveReviewPreview

class InkPreviewWorker(QThread):
    ready=Signal(object)
    failed=Signal(str)

    def __init__(self,current,selection,params,parent=None):
        super().__init__(parent)
        self.current=current;self.selection=selection;self.params=params

    def run(self):
        try:
            self.ready.emit(propose(self.current,self.selection,**self.params))
        except Exception as exc:
            self.failed.emit(str(exc))


class DarkRimDialog(QDialog):
    def __init__(self,current,selection,parent=None,*,revision=None):
        super().__init__(parent);self.current=current;self.selection=selection;self.action=None;self.revision=revision;self.worker=None
        self.setWindowTitle('沿画笔清字 · 当前底稿修底')
        layout=QVBoxLayout(self); hint=QLabel('只沿人工笔迹清字，不用参考图。红色若压到人物、建筑、气泡边或光斑，请取消并减笔；跨底模式不会辨认画线。');hint.setWordWrap(True);layout.addWidget(hint)
        controls=QHBoxLayout();layout.addLayout(controls)
        self.mode=QComboBox()
        for label,mode in [('暗底白边','dark_rim'),('浅底深字（含彩底）','light_ink'),('跨底白边（务必检查蒙版）','mixed_rim'),('精细画笔范围（不自动猜字）','exact_trace')]: self.mode.addItem(label,mode)
        self.threshold=QSpinBox();self.threshold.setRange(64,245);self.threshold.setValue(152);self.threshold.setPrefix('亮度下限 ')
        self.fringe=QSpinBox();self.fringe.setRange(0,6);self.fringe.setValue(2);self.fringe.setPrefix('边缘扩展 ')
        self.fill=QComboBox();self.fill.addItem('当前底稿纹理块修补','texture');self.fill.addItem('NS 平滑（平坦底色）','smooth')
        self.fill.addItem('纯色取样（白色 / 彩色气泡）','paper')
        self.fill.addItem('LaMa 修补（点击生成）','lama')
        self.generate=QPushButton('生成 LaMa 预览')
        for w in [self.mode,self.threshold,self.fringe,self.fill,self.generate]:controls.addWidget(w)
        if revision:
            saved=revision['manual_rim']
            self.mode.setCurrentIndex(self.mode.findData(saved.get('mode','dark_rim')))
            self.threshold.setValue(saved['threshold']);self.fringe.setValue(saved['fringe'])
            self.fill.setCurrentIndex(max(0,self.fill.findData(saved['fill'])))
            for w in (self.mode,self.threshold,self.fringe): w.setEnabled(False)
        row=QHBoxLayout();layout.addLayout(row);self.left=ResponsiveReviewPreview();self.right=ResponsiveReviewPreview()
        for w in [self.left,self.right]:row.addWidget(w)
        self.status=QLabel();layout.addWidget(self.status)
        buttons=QDialogButtonBox(QDialogButtonBox.StandardButton.Apply|QDialogButtonBox.StandardButton.Cancel)
        layout.addWidget(buttons);self.apply=buttons.button(QDialogButtonBox.StandardButton.Apply);self.apply.setText('应用清字');self.apply.clicked.connect(self.accept);buttons.rejected.connect(self.reject);self.cancel=buttons.button(QDialogButtonBox.StandardButton.Cancel)
        for w in [self.threshold,self.fringe]:w.valueChanged.connect(self.refresh)
        self.mode.currentIndexChanged.connect(self.change_mode)
        self.fill.currentIndexChanged.connect(self.refresh)
        self.generate.clicked.connect(lambda: self.refresh(run_model=True))
        self.refresh()
        from .manual_review_window import configure_simple_review_dialog
        configure_simple_review_dialog(self)
    def change_mode(self,*_):
        self.threshold.setPrefix('亮度上限 ' if self.mode.currentData()=='light_ink' else '亮度下限 ')
        self.refresh()

    def refresh(self,*_,run_model=False):
        if self.worker is not None and self.worker.isRunning():return
        self.action=None;self.apply.setEnabled(False)
        self.threshold.setPrefix('亮度上限 ' if self.mode.currentData()=='light_ink' else '亮度下限 ')
        if not self.revision:
            for w in (self.threshold,self.fringe): w.setEnabled(self.mode.currentData()!='exact_trace')
        using_model=self.fill.currentData()=='lama'
        self.generate.setVisible(using_model)
        self.generate.setEnabled(False)
        try:
            before=self.current; mode=self.mode.currentData();threshold=self.threshold.value(); fringe=self.fringe.value()
            if self.revision:
                exact=self.revision['selection']
                m=selection_mask(before.shape,exact)
            else:
                m=rim_mask(before,self.selection,threshold=threshold,fringe=fringe,mode=mode)
                exact=bitmap_selection(m)
            self.generate.setEnabled(True)
            if using_model and not run_model:
                self.show_comparison(before,before,m)
                self.status.setText(f'左：待写入蒙版（{m.sum():,} 像素）；右：未修原图。确认范围后点击生成。')
                return
            params=dict(threshold=threshold,fringe=fringe,fill=self.fill.currentData(),mode=mode,exact=exact)
            if using_model:
                for w in (self.mode,self.threshold,self.fringe,self.fill,self.generate,self.cancel):w.setEnabled(False)
                self.status.setText('正在后台生成 LaMa 预览，尚未修改底稿。')
                self.worker=InkPreviewWorker(before,self.selection,params,self)
                self.worker.ready.connect(self.present)
                self.worker.failed.connect(self.failure)
                self.worker.finished.connect(self.worker_finished)
                self.worker.start()
                return
            self.present(propose(before,self.selection,**params))
        except (ValueError,RuntimeError,OSError) as exc:
            self.left.clear();self.right.clear();self.failure(str(exc))

    def failure(self,message):
        self.action=None
        self.apply.setEnabled(False)
        self.status.setText(message)

    def present(self,action):
        before=self.current
        try:
            after=apply_action(before,action)
            m=selection_mask(before.shape,action['selection'])
            self.show_comparison(before,after,m)
            self.status.setText(f'左：写入蒙版；右：修底预览。蒙版 {m.sum():,} 像素。不含新文字。')
            self.action=action
            self.apply.setEnabled(not (self.worker is not None and self.worker.isRunning()))
        except (ValueError,RuntimeError,OSError) as exc:
            self.failure(str(exc))

    def worker_finished(self):
        mode=self.mode.currentData()
        self.mode.setEnabled(self.revision is None)
        for w in (self.threshold,self.fringe):w.setEnabled(self.revision is None and mode!='exact_trace')
        for w in (self.fill,self.generate,self.cancel):w.setEnabled(True)
        self.apply.setEnabled(self.action is not None)
        self.worker.deleteLater()
        self.worker=None

    def reject(self):
        if self.worker is None or not self.worker.isRunning():
            super().reject()

    def closeEvent(self,event):
        if self.worker is not None and self.worker.isRunning():
            event.ignore()
        else:
            super().closeEvent(event)

    def show_comparison(self,before,after,m):
        ys,xs=np.where(selection_mask(before.shape,self.selection));x,y,u,v=max(0,xs.min()-8),max(0,ys.min()-8),min(before.shape[1],xs.max()+9),min(before.shape[0],ys.max()+9)
        marked=before[y:v,x:u].copy();q=m[y:v,x:u];marked[q]=np.rint(marked[q]*.32+np.array([60,40,255])*.68).astype(np.uint8)
        for view,crop in ((self.left,marked),(self.right,after[y:v,x:u])):
            rgb=np.ascontiguousarray(crop[:,:,::-1]);h,w=rgb.shape[:2]
            image=QImage(rgb.data,w,h,rgb.strides[0],QImage.Format.Format_RGB888).copy()
            view.setPixmap(QPixmap.fromImage(image))
