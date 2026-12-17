"""Compare candidates against one immutable before snapshot. No auto commit."""
import numpy as np
import cv2
from PySide6.QtCore import Qt,QThread,Signal
from PySide6.QtGui import QImage,QPixmap
from PySide6.QtWidgets import QDialog,QVBoxLayout,QHBoxLayout,QLabel,QPushButton,QDialogButtonBox,QRadioButton,QButtonGroup,QComboBox
from .manual_raster import make_action,apply_action,selection_mask
from .manual_smart_select import review_foreground


from .manual_review_window import ResponsiveReviewPreview

class CandidateWorker(QThread):
    completed=Signal(object)
    def __init__(self,before,selection,target,foreground,parent=None,*,lama_context='current'):
        super().__init__(parent);self.before=before;self.selection=selection;self.target=target;self.foreground=foreground;self.lama_context=lama_context
    def run(self):
        result={}
        requests=[('telea','telea',3,'current'),('ns','ns',3,'current'),('exemplar','exemplar',5,'target'),('lama','lama',3,'target' if self.lama_context=='target' else 'current')]
        if self.lama_context=='both':requests.append(('lama_target','lama',3,'target'))
        for key,op,radius,role in requests:
            try:
                a=make_action(self.before,self.selection,op,radius=radius,source=self.target if role=='target' else None,source_role=role,source_foreground=self.foreground)
                result[key]=(a,apply_action(self.before,a),None)
            except Exception as e:result[key]=(None,None,str(e))
        self.completed.emit(result)


class CompareDialog(QDialog):
    def __init__(self,book,selection,parent=None):
        super().__init__(parent);self.book=book;self.selection=selection;self.before=book.render();self.action=None;self.results={};self.worker=None;self.resize(1500,540);self.setWindowTitle('同一蒙版 · 修复方案对比')
        m=selection_mask(self.before.shape,selection);ys,xs=np.where(m);h,w=m.shape;self.crop=(max(0,int(xs.min())-16),max(0,int(ys.min())-16),min(w,int(xs.max())+17),min(h,int(ys.max())+17))
        root=QVBoxLayout(self);root.addWidget(QLabel('所有方案从同一张当前成品生成。候选失败时明确显示原因；不自动选择、不提交。'))
        self.lama_context=QComboBox();self.lama_context.addItem('LaMa 上下文：当前成品','current');self.lama_context.addItem('LaMa 上下文：日文母版（只提交蒙版内像素）','target');self.lama_context.addItem('LaMa 双上下文同时比较','both');root.addWidget(self.lama_context);self.run_button=QPushButton('生成候选');root.addWidget(self.run_button);self.run_button.clicked.connect(self.start);self.lama_context.currentIndexChanged.connect(self.invalidate)
        row=QHBoxLayout();root.addLayout(row,1);self.labels={};self.radios={};self.group=QButtonGroup(self)
        for op,title in [('before','修复前'),('telea','Telea'),('ns','NS'),('exemplar','高清母版纹理'),('lama','LaMa Manga AI'),('lama_target','LaMa 日文母版')]:
            col=QVBoxLayout();row.addLayout(col,1);label=ResponsiveReviewPreview(title);label.setAlignment(Qt.AlignmentFlag.AlignCenter);label.setWordWrap(True);col.addWidget(label,1);self.labels[op]=label
            if op!='before':
                r=QRadioButton(title);r.setEnabled(False);col.addWidget(r);self.group.addButton(r);self.radios[op]=r;r.toggled.connect(self.select)
        self.status=QLabel('先生成候选，再选择需要应用的方案。');self.status.setWordWrap(True);root.addWidget(self.status)
        self.buttons=QDialogButtonBox(QDialogButtonBox.StandardButton.Apply|QDialogButtonBox.StandardButton.Cancel);root.addWidget(self.buttons);self.apply=self.buttons.button(QDialogButtonBox.StandardButton.Apply);self.apply.setEnabled(False);self.apply.clicked.connect(self.accept);self.buttons.rejected.connect(self.reject);self.show_image('before',self.before)
        from .manual_review_window import configure_simple_review_dialog
        configure_simple_review_dialog(self)
    def show_image(self,op,img):
        x,y,u,v=self.crop;rgb=np.ascontiguousarray(img[y:v,x:u,::-1]);im=QImage(rgb.data,rgb.shape[1],rgb.shape[0],rgb.strides[0],QImage.Format.Format_RGB888).copy();self.labels[op].setPixmap(QPixmap.fromImage(im))
    def invalidate(self,*_):
        self.action=None;self.results={};self.apply.setEnabled(False)
        for op,r in self.radios.items():r.setEnabled(False);self.labels[op].clear();self.labels[op].setText('重新生成候选')
        self.status.setText('AI 上下文已变化，请重新生成候选。')
    def start(self):
        if self.worker and self.worker.isRunning():return
        try:
            fg=review_foreground(self.book,'target')
            if fg is not None:fg=cv2.dilate(fg.astype(np.uint8),np.ones((9,9),np.uint8))>0
        except ValueError:fg=None
        self.action=None;self.results={};self.apply.setEnabled(False);self.run_button.setEnabled(False);self.lama_context.setEnabled(False);self.buttons.button(QDialogButtonBox.StandardButton.Cancel).setEnabled(False);self.status.setText('生成候选中，原图尚未修改。')
        for r in self.radios.values():r.setEnabled(False)
        self.worker=CandidateWorker(self.before,self.selection,self.book.images['target'],fg,self,lama_context=self.lama_context.currentData());self.worker.completed.connect(self.present);self.worker.finished.connect(self.worker_done);self.worker.start()
    def present(self,results):
        self.results=results
        for op,r in self.radios.items():
            if op not in results:r.setEnabled(False);self.labels[op].clear();self.labels[op].setText('本次未运行')
        for op,(a,img,error) in results.items():
            self.radios[op].setEnabled(a is not None)
            if a is not None:self.show_image(op,img)
            else:self.labels[op].clear();self.labels[op].setText('拒绝预览：'+error)
        self.select()
    def worker_done(self):
        self.run_button.setEnabled(True);self.lama_context.setEnabled(True);self.buttons.button(QDialogButtonBox.StandardButton.Cancel).setEnabled(True);self.select()
    def select(self,*_):
        self.action=None
        for op,r in self.radios.items():
            if r.isChecked() and op in self.results and self.results[op][0] is not None:self.action=self.results[op][0]
        self.apply.setEnabled(self.action is not None and not (self.worker and self.worker.isRunning()))
        self.status.setText('确认选择后才提交；纹理相似不代表语义正确。' if self.action else '请选择有效候选。')
    def reject(self):
        if self.worker and self.worker.isRunning():return
        super().reject()
    def closeEvent(self,e):
        if self.worker and self.worker.isRunning():e.ignore();return
        super().closeEvent(e)
