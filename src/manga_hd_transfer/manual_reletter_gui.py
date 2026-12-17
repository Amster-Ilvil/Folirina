"""Explicit GUI preview for manual relettering of selected flat bubbles."""
from PySide6.QtCore import Qt,QRectF
from PySide6.QtGui import QFont,QPainter,QColor,QImage,QPixmap,QFontDatabase
from PySide6.QtWidgets import QDialog,QVBoxLayout,QHBoxLayout,QLabel,QPlainTextEdit,QComboBox,QPushButton,QDialogButtonBox
from .gui_components import StableSpinBox as QSpinBox
import numpy as np
from .manual_reletter import clean_flat_background,patch_action

from .manual_review_window import ResponsiveReviewPreview

class ReletterDialog(QDialog):
    def __init__(self,before,target,box,parent=None):
        super().__init__(parent);self.setWindowTitle('人工纯色气泡重排 · 不修改原图');self.resize(500,660);self.before=before;self.box=box;self.action=None
        x,y,u,v=box
        if not (0<=x<u<=before.shape[1] and 0<=y<v<=before.shape[0] and (u-x)*(v-y)<=1_000_000):raise ValueError('重排选区超界或过大')
        self.paper,self.protected,self.bg=clean_flat_background(target[y:v,x:u]);self.h,self.w=self.paper.shape[:2]
        root=QVBoxLayout(self);root.addWidget(QLabel('按中文参考逐字录入，每行一列，自右向左。仅用于纯色气泡；预览满意后再应用。'))
        self.text=QPlainTextEdit();self.text.setPlaceholderText('右侧一列\n左侧一列');self.text.setMaximumHeight(90);root.addWidget(self.text)
        row=QHBoxLayout();root.addLayout(row);self.font=QComboBox();families=QFontDatabase.families();preferred=[x for x in ['Noto Sans CJK TC','Noto Sans CJK SC','PingFang TC','PingFang SC','Microsoft JhengHei','Microsoft YaHei'] if x in families];self.font.addItems(preferred+[x for x in families if x not in preferred]);row.addWidget(self.font,1)
        self.size=QSpinBox();self.size.setRange(8,140);self.size.setValue(min(34,max(10,self.w//3)));self.size.setPrefix('字号 ');row.addWidget(self.size)
        self.weight=QComboBox();self.weight.addItems(['常规','中粗','粗体']);self.weight.setCurrentIndex(1);row.addWidget(self.weight)
        self.preview=ResponsiveReviewPreview();self.preview.setAlignment(Qt.AlignmentFlag.AlignCenter);self.preview.setMinimumHeight(120);root.addWidget(self.preview,1);self.status=QLabel();self.status.setWordWrap(True);root.addWidget(self.status)
        self.buttons=QDialogButtonBox(QDialogButtonBox.StandardButton.Apply|QDialogButtonBox.StandardButton.Cancel);self.buttons.button(QDialogButtonBox.StandardButton.Apply).setText('应用重排');self.buttons.button(QDialogButtonBox.StandardButton.Cancel).setText('取消');root.addWidget(self.buttons)
        self.buttons.button(QDialogButtonBox.StandardButton.Apply).clicked.connect(self.accept);self.buttons.rejected.connect(self.reject)
        for b in self.buttons.buttons():b.setAutoDefault(False);b.setDefault(False)
        self.text.textChanged.connect(self.refresh);self.size.valueChanged.connect(self.refresh);self.font.currentTextChanged.connect(self.refresh);self.weight.currentIndexChanged.connect(self.refresh);self.refresh()
        from .manual_review_window import configure_simple_review_dialog
        configure_simple_review_dialog(self)
    def refresh(self):
        self.action=None;self.buttons.button(QDialogButtonBox.StandardButton.Apply).setEnabled(False)
        try:
            cols=[x.strip() for x in self.text.toPlainText().splitlines() if x.strip()];n=self.size.value();step=n*1.18;gap=n*1.25
            if not cols:raise ValueError('请录入中文原文')
            if len(cols)*gap>self.w-4 or max(map(len,cols))*step>self.h-4:raise ValueError('文字超出选区，请减小字号或重新框选')
            # High-resolution antialiased vector glyphs, rendered at native final resolution.
            scale=3;im=QImage(self.w*scale,self.h*scale,QImage.Format.Format_ARGB32);im.fill(Qt.GlobalColor.transparent);p=QPainter(im);p.setRenderHint(QPainter.RenderHint.TextAntialiasing,True);p.scale(scale,scale);font=QFont(self.font.currentText());font.setPixelSize(n);font.setWeight([QFont.Weight.Normal,QFont.Weight.DemiBold,QFont.Weight.Bold][self.weight.currentIndex()]);p.setFont(font);p.setPen(QColor(15,15,15))
            for j,col in enumerate(cols):
                x=self.w/2+(len(cols)-1)*gap/2-j*gap;top=(self.h-max(map(len,cols))*step)/2
                for k,c in enumerate(col):p.drawText(QRectF(x-gap/2,top+k*step,gap,step),Qt.AlignmentFlag.AlignCenter,'⋮' if c=='…' else c)
            p.end();im=im.scaled(self.w,self.h,Qt.AspectRatioMode.IgnoreAspectRatio,Qt.TransformationMode.SmoothTransformation).convertToFormat(QImage.Format.Format_RGBA8888);rgba=np.frombuffer(im.bits(),np.uint8).reshape(self.h,im.bytesPerLine())[:,:self.w*4].reshape(self.h,self.w,4).copy();alpha=rgba[:,:,3]
            if not alpha.any() or np.any((alpha>0)&self.protected):raise ValueError('字形触及保护画线，请减小字号或重新框选')
            weight=alpha[:,:,None].astype(np.uint16);patch=((self.paper.astype(np.uint16)*(255-weight)+15*weight+127)//255).astype(np.uint8)
            self.action=patch_action(self.before,self.box,patch,self.text.toPlainText());rgb=np.ascontiguousarray(patch[:,:,::-1]);q=QImage(rgb.data,self.w,self.h,rgb.strides[0],QImage.Format.Format_RGB888).copy();self.preview.setPixmap(QPixmap.fromImage(q));self.status.setText('预览：原母版背景 + 人工录入清晰字形。确认前无任何写入。');self.buttons.button(QDialogButtonBox.StandardButton.Apply).setEnabled(True)
        except ValueError as e:self.preview.clear();self.status.setText(str(e))
