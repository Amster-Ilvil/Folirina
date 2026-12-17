"""Click-to-repair residuals, with explicit protected strokes and before/after preview."""
from __future__ import annotations
import cv2
import logging
import numpy as np
from PySide6.QtCore import Qt
from PySide6.QtGui import QImage,QPixmap
from PySide6.QtWidgets import (QDialog,QVBoxLayout,QHBoxLayout,QLabel,QComboBox,QSpinBox,QPushButton,QDialogButtonBox,QCheckBox)
from .manual_raster import selection_mask,apply_action
from .manual_spot_repair import snap_spot,make_spot_action

logger=logging.getLogger(__name__)
from .manual_review_window import ReviewDialog
from .gui_components import StableComboBox as QComboBox, StableSpinBox as QSpinBox

class SpotRepairDialog(ReviewDialog):
    def __init__(self,book,authorization,parent=None,*,history_root=None):
        super().__init__(parent)
        from .quick_review_gui import Canvas
        self.history_root=history_root;self.previous=None;self.previous_mask=None;self.before=book.render();self.target=book.images['target'];self.source=book.images['source'];self.scope=selection_mask(self.before.shape,authorization)
        ys,xs=np.where(self.scope);h,w=self.scope.shape
        if (xs.max()-xs.min()+1)*(ys.max()-ys.min()+1)>150000:raise ValueError('请缩小残笔复核范围')
        self.box=(max(0,int(xs.min())-24),max(0,int(ys.min())-24),min(w,int(xs.max())+25),min(h,int(ys.max())+25));x,y,u,v=self.box
        self.sl=np.s_[y:v,x:u];self.mask=np.zeros_like(self.scope);self.protected=np.zeros_like(self.scope);self.history=[];self.color=None;self.action=None;self._protection_item=None
        self.setWindowTitle('残笔点修 · 字形锁定与背景取样');self.resize(1180,720)
        root=QVBoxLayout(self);desc=QLabel('粗框仅为授权范围。左图点残笔或手绘，橙色为锁定笔画，蓝色为待修区；Alt+点击左/中图取样。右图仅预览，确认后保存。');desc.setWordWrap(True);root.addWidget(desc)
        bar=QHBoxLayout();root.addLayout(bar);self.mode=QComboBox()
        for label,key in [('点选残笔','snap'),('手绘残笔','draw'),('锁定笔画','protect'),('解除局部锁定','unprotect'),('减去残笔选区','subtract')]:self.mode.addItem(label,key)
        bar.addWidget(self.mode);self.polarity=QComboBox();self.polarity.addItem('深色残笔','dark');self.polarity.addItem('浅色残笔','light');bar.addWidget(self.polarity)
        self.threshold=QSpinBox();self.threshold.setRange(0,255);self.threshold.setValue(175);self.threshold.setPrefix('阈值 ');bar.addWidget(self.threshold)
        self.radius=QSpinBox();self.radius.setRange(3,60);self.radius.setValue(20);self.radius.setPrefix('搜索半径 ');bar.addWidget(self.radius)
        self.grow=QSpinBox();self.grow.setRange(0,4);self.grow.setValue(1);self.grow.setPrefix('扩边 ');bar.addWidget(self.grow)
        self.brush=QSpinBox();self.brush.setRange(1,40);self.brush.setValue(2);self.brush.setPrefix('画笔 ');bar.addWidget(self.brush)
        self.shape=QComboBox();self.shape.addItem('画笔','brush');self.shape.addItem('矩形','rect');self.shape.addItem('套索','polygon');bar.addWidget(self.shape)
        row=QHBoxLayout();root.addLayout(row);self.method=QComboBox()
        for label,key in [('自动平坦背景（保守）','auto_flat'),('手动取样色','sample'),('恢复母版原位','master'),('自动匹配母版供体','donor'),('自动匹配当前图供体','donor_current'),('手动母版供体偏移','manual_donor')]:self.method.addItem(label,key)
        if history_root is not None:self.method.addItem('局部撤回之前点修（历史）','previous_spot')
        row.addWidget(self.method);self.dx=QSpinBox();self.dy=QSpinBox()
        for w,prefix in ((self.dx,'dx '),(self.dy,'dy ')):
            w.setRange(-300,300);w.setPrefix(prefix);w.setEnabled(False);row.addWidget(w);w.valueChanged.connect(self.invalidate)
        self.reference=QComboBox();self.reference.addItem('对照：日文母版','target');self.reference.addItem('对照：配准中文（只读）','source');row.addWidget(self.reference);self.sample_label=QLabel('尚未取样');row.addWidget(self.sample_label)
        self.undo=QPushButton('撤销一笔蒙版');self.undo.clicked.connect(self.undo_mask);
        self.clear=QPushButton('清空残笔');self.clear.clicked.connect(self.clear_mask);row.addStretch()
        panes=QHBoxLayout();root.addLayout(panes,1);self.views={}
        for key,title in [('current','当前待审 · 选区/保护'),('target','日文高清母版 · 对照/取样'),('result','候选结果 · 无损预览')]:
            col=QVBoxLayout();panes.addLayout(col,1);col.addWidget(QLabel(title));c=Canvas(key=='current');self.views[key]=c;col.addWidget(c,1);c.display((self.target if key=='target' else self.before)[self.sl]);c.locate()
            if key=='current':col.addWidget(self.undo);col.addWidget(self.clear)
            if key!='result':c.sampled.connect(lambda p,k=key:self.sample(k,p))
        self.views['current'].drawn.connect(self.stroke)
        self.status=QLabel('请先锁定需要保留的字形，再点选残笔。');self.status.setWordWrap(True);root.addWidget(self.status)
        btns=QDialogButtonBox(QDialogButtonBox.StandardButton.Apply|QDialogButtonBox.StandardButton.Cancel);root.addWidget(btns)
        self.commit=btns.button(QDialogButtonBox.StandardButton.Apply);self.commit.setText('确认应用');self.commit.clicked.connect(self.accept);self.commit.setEnabled(False);btns.rejected.connect(self.reject)
        self.generate=btns.addButton('生成修复预览',QDialogButtonBox.ButtonRole.ActionRole);self.generate.clicked.connect(self.preview)
        self.reference.currentIndexChanged.connect(self.reference_changed);self.mode.currentIndexChanged.connect(self.sync_tool);self.shape.currentIndexChanged.connect(self.sync_tool);self.brush.valueChanged.connect(self.sync_tool);self.method.currentIndexChanged.connect(self.method_changed);self.polarity.currentIndexChanged.connect(self.set_polarity);self.sync_tool()
        from .manual_review_window import configure_review_window
        configure_review_window(self,root,[("残笔与锁定",[bar]),("修复与供体",[row])],panes)
    def zoom_all(self,factor):
        for c in self.views.values():c.set_zoom(factor)
    def pan_all(self,p):
        for c in self.views.values():c.centerOn(p)
    def sync_tool(self,*_):
        c=self.views['current'];c.tool='brush' if self.mode.currentData()=='snap' else self.shape.currentData();c.radius=self.brush.value()
    def set_polarity(self,*_):self.threshold.setValue(175 if self.polarity.currentData()=='dark' else 195)
    def method_changed(self,*_):
        for w in (self.dx,self.dy):w.setEnabled(self.method.currentData()=='manual_donor')
        self.invalidate()
    def reference_changed(self,*_):
        self.views['target'].display((self.target if self.reference.currentData()=='target' else self.source)[self.sl])
        from .manual_review_window import rename_review_pane
        rename_review_pane(self, self.views['target'], '配准中文 · 仅供对照' if self.reference.currentData()=='source' else '日文高清母版')
    def sample(self,role,p):
        if role=='target' and self.reference.currentData()=='source':self.status.setText('中文参考仅供对照，不作背景供体');return
        x,y,_,_=self.box;im=self.before if role=='current' else self.target;px,py=x+p[0],y+p[1];self.color=tuple(map(int,im[py,px]));self.sample_label.setText(f'已取样 BGR {self.color}');self.invalidate()
    def invalidate(self,*_):
        self.action=None;self.commit.setEnabled(False);self.views['result'].display(self.before[self.sl]);self.views['result'].preview_mask()
    def overlays(self):
        c=self.views['current'];c.preview_mask(self.mask[self.sl].astype(np.uint8)*255)
        if self._protection_item is not None:c.scene().removeItem(self._protection_item);self._protection_item=None
        m=self.protected[self.sl];h,w=m.shape;rgba=np.zeros((h,w,4),np.uint8);rgba[:,:,:3]=(240,140,15);rgba[:,:,3]=m.astype(np.uint8)*120
        img=QImage(rgba.data,w,h,rgba.strides[0],QImage.Format.Format_RGBA8888).copy();self._protection_item=c.scene().addPixmap(QPixmap.fromImage(img));self._protection_item.setZValue(1.5)
        self.status.setText(f'残笔选中 {int(self.mask.sum())} px · 锁定 {int(self.protected.sum())} px。生成预览后才可确认。')
    def stroke(self,s):
        try:
            mode=self.mode.currentData();x,y,_,_=self.box
            if mode=='snap':
                p=s['points'][0];hit=snap_spot(self.before,self.scope,self.protected,(x+p[0],y+p[1]),polarity=self.polarity.currentData(),threshold=self.threshold.value(),radius=self.radius.value(),grow=self.grow.value())
            else:
                loc=selection_mask(self.before[self.sl].shape,s);hit=np.zeros_like(self.scope);hit[self.sl]=loc;hit&=self.scope
            if not hit.any():raise ValueError('无有效选区')
            if len(self.history)>=64:raise ValueError('最多64笔，请先确认或取消')
            self.history.append((self.mask[self.sl].copy(),self.protected[self.sl].copy()))
            if mode=='protect':self.protected|=hit;self.mask&=~self.protected
            elif mode=='unprotect':self.protected&=~hit
            elif mode=='subtract':self.mask&=~hit
            else:self.mask|=hit&~self.protected
            self.invalidate();self.overlays()
        except Exception as e:
            logger.warning('Spot repair operation rejected: %s',e,exc_info=not isinstance(e,ValueError));self.status.setText(str(e))
    def undo_mask(self):
        if self.history:self.mask[self.sl],self.protected[self.sl]=self.history.pop();self.invalidate();self.overlays()
    def clear_mask(self):
        if len(self.history)>=64:self.status.setText('最多64笔，请先确认或撤销');return
        self.history.append((self.mask[self.sl].copy(),self.protected[self.sl].copy()));self.mask[:]=False;self.invalidate();self.overlays()
    def preview(self):
        self.invalidate()
        try:
            method=self.method.currentData()
            if method=='previous_spot':
                from .spot_history import prior_spot_pixels
                self.previous,self.previous_mask=prior_spot_pixels(self.history_root,self.before,self.scope)
            a=make_spot_action(self.before,self.target,self.scope,self.mask,self.protected,method='donor' if method=='donor_current' else method,color=self.color,donor_role='current' if method=='donor_current' else 'target',offset=(self.dx.value(),self.dy.value()),previous=self.previous,previous_mask=self.previous_mask)
            out=apply_action(self.before,a);self.views['result'].display(out[self.sl]);self.action=a;self.commit.setEnabled(True);d=a['spot_diagnostics'];self.status.setText(f"预览：写入 {d['written_pixels']} px，保护 {d['protected_pixels']} px。{d.get('offset','')} {('环带平均差 %.1f' % d['context_mae']) if 'context_mae' in d else ''} 请核对正常笔画及纹理，再确认。")
        except Exception as e:
            logger.warning('Spot repair operation rejected: %s',e,exc_info=not isinstance(e,ValueError));self.status.setText(str(e))
