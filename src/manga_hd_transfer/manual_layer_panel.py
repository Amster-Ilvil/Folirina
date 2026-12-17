"""Inspect logical layers and their checked edit history without rewriting it."""
from PySide6.QtWidgets import QDialog,QVBoxLayout,QHBoxLayout,QListWidget,QLabel,QPushButton,QDialogButtonBox,QCheckBox
from .manual_layer_revision import visible_layers,visible_repairs
from .manual_pair_revision import pair_indices
from .manual_layer_visibility import pair_visibility
import numpy as np
from PySide6.QtGui import QImage,QPixmap
from PySide6.QtCore import Qt

def layer_rows(book):
    e=book.entry();rows=[];texts={i:a for i,a in visible_layers(book)};repairs={i:a for i,a in visible_repairs(book)}
    for i,a in enumerate(e['actions'][:e['cursor']]):
        if i in texts:rows.append((i,'文字',a.get('text','')[:40],a.get('box')))
        elif a.get('operation')=='source_ink':rows.append((i,'中文字形','独立 Alpha' if a.get('ink_planes') else '旧版像素记录',a.get('box')))
        elif a.get('pair_revision'):rows.append((i,'图层重组',f'背景 + 字形 #{a["pair_revision"]["origin"]+1}',a.get('box')))
        elif i in repairs:rows.append((i,'修复',a.get('operation',''),a.get('box')))
        elif a.get('editable_layer') or a.get('repair_id'):continue
        else:rows.append((i,'像素',a.get('operation',a.get('role','')),a.get('box')))
    return rows

class LayerPanel(QDialog):
    def __init__(self,book,parent=None):
        super().__init__(parent);self.book=book;self.rows=layer_rows(book);self.index=None;self.setWindowTitle('本页图层与人工编辑');self.resize(630,400);root=QVBoxLayout(self);root.addWidget(QLabel('显示当前有效文字层、修复层及像素操作。定位不修改成品；重排或局部重跑仍使用原来的安全规则。'));self.list=QListWidget();root.addWidget(self.list,1)
        for i,kind,label,box in self.rows:self.list.addItem(f'{i+1:03d} · {kind} · {label} · {box or "画笔/建议"}')
        self.status=QLabel();root.addWidget(self.status);self.background=QCheckBox('显示背景修复');self.background.setChecked(True);self.ink=QCheckBox('显示中文前景');self.ink.setChecked(True);controls=QHBoxLayout();controls.addWidget(self.background);controls.addWidget(self.ink);root.addLayout(controls);self.preview=QLabel();self.preview.setMinimumHeight(160);self.preview.setAlignment(Qt.AlignmentFlag.AlignCenter);root.addWidget(self.preview,1);self.background.toggled.connect(self.refresh);self.ink.toggled.connect(self.refresh);buttons=QDialogButtonBox(QDialogButtonBox.StandardButton.Close);root.addWidget(buttons);self.locate=buttons.addButton('定位选区',QDialogButtonBox.ButtonRole.AcceptRole);self.locate.clicked.connect(self.choose);buttons.rejected.connect(self.reject);self.list.currentRowChanged.connect(self.refresh);self.list.setCurrentRow(len(self.rows)-1);self.refresh()
    def refresh(self,*_):
        n=self.list.currentRow();self.locate.setEnabled(0<=n<len(self.rows));self.status.setText(f'{len(self.rows)} 个有效项目；{self.book.entry()["cursor"]} 次已应用编辑。')
        self.preview.clear();valid=False
        if 0<=n<len(self.rows):
            index=self.rows[n][0];a=self.book.entry()['actions'][index];origin=a.get('pair_revision',{}).get('origin',index if index in pair_indices(self.book) else index-1 if index-1 in pair_indices(self.book) else -1)
            if origin in pair_indices(self.book):
                valid=True
                try:
                    from .manual_pair_revision import context
                    _,_,_,scope,_=context(self.book,origin);ys,xs=np.where(scope);h,w=scope.shape;x,y,u,v=max(0,int(xs.min())-16),max(0,int(ys.min())-16),min(w,int(xs.max())+17),min(h,int(ys.max())+17)
                    img=pair_visibility(self.book,origin,background=self.background.isChecked(),ink=self.ink.isChecked());rgb=np.ascontiguousarray(img[y:v,x:u,::-1]);im=QImage(rgb.data,rgb.shape[1],rgb.shape[0],rgb.strides[0],QImage.Format.Format_RGB888).copy();self.preview.setPixmap(QPixmap.fromImage(im).scaled(600,230,Qt.AspectRatioMode.KeepAspectRatio,Qt.TransformationMode.SmoothTransformation));self.status.setText('仅预览：隐藏不修改编辑历史或导出。')
                except ValueError as e:self.status.setText(str(e));valid=False
        self.background.setEnabled(valid);self.ink.setEnabled(valid)
    def choose(self):
        n=self.list.currentRow()
        if 0<=n<len(self.rows):self.index=self.rows[n][0];self.accept()
