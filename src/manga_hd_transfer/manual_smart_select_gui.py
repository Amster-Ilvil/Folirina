"""Preview smart selection; no raster commit here."""
import cv2,numpy as np
from PySide6.QtCore import Qt
from PySide6.QtGui import QImage,QPixmap
from PySide6.QtWidgets import QDialog,QVBoxLayout,QHBoxLayout,QLabel,QComboBox,QCheckBox,QDialogButtonBox
from .gui_components import StableSpinBox as QSpinBox
from .manual_raster import selection_mask
from .manual_smart_select import snap_selection,review_foreground,residual_selection,review_ink_protection

from .manual_review_window import ResponsiveReviewPreview

class SmartSelectDialog(QDialog):
    def __init__(self,book,authorization,parent=None,*,sample=None):
        super().__init__(parent);self.book=book;self.authorization=authorization;self.sample=sample;self.selection=None;self.setWindowTitle('R10 字形吸附 · 只生成选区');self.resize(820,570)
        self.before=book.render();root=QVBoxLayout(self);root.addWidget(QLabel('只在手动范围内筛选像素，蓝色为候选蒙版。选区确认后可继续加笔、减笔，再执行修复。'))
        row=QHBoxLayout();root.addLayout(row);self.role=QComboBox()
        for name,key in [('当前成品','current'),('日文母版','target'),('配准中文','source'),('Direct 底图','direct')]:self.role.addItem(name,key)
        row.addWidget(self.role);self.mode=QComboBox()
        for name,key in [('深色文字','dark'),('浅色描边','light'),('取样近色','sample'),('模型前景','foreground'),('二次残字：深浅','residual'),('二次残字：深色','residual_dark'),('二次残字：白边','residual_light')]:self.mode.addItem(name,key)
        row.addWidget(self.mode);self.threshold=QSpinBox();self.threshold.setRange(0,255);self.threshold.setValue(120);self.threshold.setPrefix('阈值 ');row.addWidget(self.threshold)
        self.grow=QSpinBox();self.grow.setRange(0,12);self.grow.setValue(2);self.grow.setPrefix('扩边 ');row.addWidget(self.grow)
        self.area=QSpinBox();self.area.setRange(1,1000);self.area.setValue(3);self.area.setPrefix('最小点 ');row.addWidget(self.area)
        self.model=QCheckBox('限制在真实模型前景');row.addWidget(self.model)
        morphology=QHBoxLayout();root.addLayout(morphology)
        self.closing=QSpinBox();self.closing.setRange(0,12);self.closing.setPrefix('描边闭合 ');self.closing.setSuffix(' px');morphology.addWidget(self.closing)
        self.holes=QSpinBox();self.holes.setRange(0,4096);self.holes.setPrefix('封闭小孔 ≤ ');self.holes.setSuffix(' px²');morphology.addWidget(self.holes)
        morphology.addWidget(QLabel('默认关闭；仅在粗选范围内补全描边。'))
        self.preview=ResponsiveReviewPreview();self.preview.setAlignment(Qt.AlignmentFlag.AlignCenter);root.addWidget(self.preview,1);self.status=QLabel();self.status.setWordWrap(True);root.addWidget(self.status)
        buttons=QDialogButtonBox(QDialogButtonBox.StandardButton.Apply|QDialogButtonBox.StandardButton.Cancel);root.addWidget(buttons);self.apply=buttons.button(QDialogButtonBox.StandardButton.Apply);self.apply.setText('采用此蒙版');self.apply.clicked.connect(self.accept);buttons.rejected.connect(self.reject)
        self.mode.currentIndexChanged.connect(self.change_mode);self.role.currentIndexChanged.connect(self.refresh);self.model.toggled.connect(self.refresh)
        for w in (self.threshold,self.grow,self.area,self.closing,self.holes):w.valueChanged.connect(self.refresh)
        self.refresh()
        from .manual_review_window import configure_simple_review_dialog
        configure_simple_review_dialog(self)
    def change_mode(self,*_):
        key=self.mode.currentData();self.role.setEnabled(not key.startswith('residual'));self.model.setEnabled(not key.startswith('residual'));self.threshold.setMaximum(80 if key.startswith('residual') else 255);self.threshold.setValue({'dark':120,'light':210,'sample':32,'foreground':120,'residual':28,'residual_dark':28,'residual_light':28}[key]);self.refresh()
    def refresh(self,*_):
        self.selection=None;self.apply.setEnabled(False)
        try:
            role=self.role.currentData();key=self.mode.currentData();image=self.before if role=='current' else self.book.images[role]
            sample=None
            if self.sample and self.sample[0]==role:sample=self.sample[1]
            if key.startswith('residual'):
                image=self.before
                s,diag=residual_selection(image,self.book.images['target'],self.authorization,target_support=review_foreground(self.book,'target'),source_support=review_foreground(self.book,'source'),valid=self.book.valid,polarity={'residual':'both','residual_dark':'dark','residual_light':'light'}[key],tolerance=self.threshold.value(),grow=self.grow.value(),min_area=self.area.value(),close=self.closing.value(),fill_holes=self.holes.value(),extra_protection=review_ink_protection(self.book))
            else:
                support=None
                if self.model.isChecked() or key=='foreground':
                    support=review_foreground(self.book,role)
                    if support is None:raise ValueError('此参考图没有真实前景记录，请选择日文或中文原图，或取消模型限制。')
                s,diag=snap_selection(image,self.authorization,mode=key,threshold=self.threshold.value(),grow=self.grow.value(),min_area=self.area.value(),sample=sample,support=support,valid=self.book.valid if role=='source' else None,close=self.closing.value(),fill_holes=self.holes.value())
            m=selection_mask(image.shape,s);ys,xs=np.where(selection_mask(image.shape,self.authorization));h,w=image.shape[:2];x,y,u,v=max(0,int(xs.min())-16),max(0,int(ys.min())-16),min(w,int(xs.max())+17),min(h,int(ys.max())+17)
            crop=image[y:v,x:u].copy();mask=m[y:v,x:u];show=crop.copy();show[mask]=((crop[mask].astype(np.uint16)+np.array([255,140,20],np.uint16))//2).astype(np.uint8)
            rgb=np.ascontiguousarray(np.concatenate([crop,show],axis=1)[:,:,::-1]);im=QImage(rgb.data,rgb.shape[1],rgb.shape[0],rgb.strides[0],QImage.Format.Format_RGB888).copy();self.preview.setPixmap(QPixmap.fromImage(im))
            self.status.setText(f"左：参考图　右：吸附选区　{diag['selected_pixels']} / {diag['authorized_pixels']} 像素；闭合/填孔新增 {diag['added_closure_pixels']}；{'范围占比过大，谨慎缩小。' if diag['fraction']>.7 else '可继续人工修整。'} 非语义判断，不自动清字。")
            self.selection=s;self.apply.setEnabled(True)
        except (ValueError,KeyError) as e:self.preview.clear();self.status.setText(str(e))
