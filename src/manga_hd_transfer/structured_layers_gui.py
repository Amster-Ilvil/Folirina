"""Independent inspector; no mutation of the workbench or review history."""
from pathlib import Path
import cv2
import numpy as np
from PySide6.QtCore import Qt
from PySide6.QtGui import QImage,QPixmap
from PySide6.QtWidgets import (QDialog,QVBoxLayout,QHBoxLayout,QLabel,QCheckBox,QListWidget,
    QListWidgetItem,QPushButton,QDialogButtonBox,QGraphicsView,QGraphicsScene,QFileDialog,QMessageBox)
from .io_utils import read_image, save_json
from .structured_layers import LABELS,COLORS,load_layers,preview

class StructuredLayersDialog(QDialog):
    def __init__(self,root,target_path,parent=None,source_path=None):
        super().__init__(parent)
        self.setWindowTitle('结构化图层 · TARGET（只读）');self.resize(1100,780)
        self.root=Path(root) if root else None
        self.target=read_image(target_path);self.page=load_layers(self.root,self.target)
        self.source_path=source_path
        layout=QVBoxLayout(self)
        note=QLabel('分格 / 对白框 / 文字 / 效果字是检测证据；清除、修补和迁移来自当前模式的已保存文件。只读预览，不改变成品。');note.setWordWrap(True);layout.addWidget(note)
        flags=QHBoxLayout();self.checks={}
        for key,label in LABELS.items():
            n=sum(r.kind==key for r in self.page.regions)
            cb=QCheckBox(f'{label} ({n})');cb.setChecked(key in ('panel','bubble','text','sfx'));cb.setEnabled(n>0)
            cb.toggled.connect(self.rebuild);flags.addWidget(cb);self.checks[key]=cb
        layout.addLayout(flags)
        body=QHBoxLayout();layout.addLayout(body,1)
        self.list=QListWidget();self.list.setMinimumWidth(270);body.addWidget(self.list,1)
        self.scene=QGraphicsScene(self);self.view=QGraphicsView(self.scene);self.view.setDragMode(QGraphicsView.DragMode.ScrollHandDrag);body.addWidget(self.view,3)
        self.detail=QLabel();self.detail.setWordWrap(True);layout.addWidget(self.detail)
        warn=QLabel(' · '.join(self.page.warnings));warn.setWordWrap(True);layout.addWidget(warn)
        buttons=QDialogButtonBox(QDialogButtonBox.StandardButton.Close);buttons.rejected.connect(self.reject)
        for name,f in [('放大',lambda:self.view.scale(1.25,1.25)),('缩小',lambda:self.view.scale(.8,.8)),('适应窗口',self.fit),('导出结构 JSON',self.export)]:
            b=buttons.addButton(name,QDialogButtonBox.ButtonRole.ActionRole);b.clicked.connect(f)
        if source_path:
            b=buttons.addButton("SOURCE / TARGET 配对",QDialogButtonBox.ButtonRole.ActionRole);b.clicked.connect(self.open_pairs)
        b=buttons.addButton("Direct 独立合成预览",QDialogButtonBox.ButtonRole.ActionRole);b.setEnabled(self.page.mode=="direct_patch");b.clicked.connect(self.open_composite)
        layout.addWidget(buttons);self.list.currentRowChanged.connect(self.redraw);self.rebuild()
    def enabled(self): return {key for key,cb in self.checks.items() if cb.isChecked() and cb.isEnabled()}
    def rebuild(self,*_):
        self.list.blockSignals(True);self.list.clear();self.list.addItem('全部可见图层')
        for r in self.page.regions:
            if r.kind not in self.enabled(): continue
            name=f'{LABELS[r.kind]} · {r.id}'
            if r.confidence is not None:name+=f' · {r.confidence:.0%}'
            item=QListWidgetItem(name);item.setData(Qt.ItemDataRole.UserRole,r.id);self.list.addItem(item)
        self.list.setCurrentRow(0);self.list.blockSignals(False);self.redraw()
    def redraw(self,*_):
        item=self.list.currentItem();selected=item.data(Qt.ItemDataRole.UserRole) if item else None
        r=next((r for r in self.page.regions if r.id==selected),None)
        self.detail.setText(f'{r.evidence} · {r.box} · 上级（推断）：{r.parent or "无/不确定"}' if r else f'当前模式：{self.page.mode or "未知"}；{len(self.page.regions)} 个证据项目。')
        image=preview(self.target,self.root,self.page,self.enabled(),selected)
        rgb=np.ascontiguousarray(cv2.cvtColor(image,cv2.COLOR_BGR2RGB));q=QImage(rgb.data,rgb.shape[1],rgb.shape[0],rgb.strides[0],QImage.Format.Format_RGB888).copy()
        self.scene.clear();p=self.scene.addPixmap(QPixmap.fromImage(q));self.scene.setSceneRect(p.boundingRect());self.fit()
    def fit(self):
        if not self.scene.sceneRect().isEmpty():self.view.fitInView(self.scene.sceneRect(),Qt.AspectRatioMode.KeepAspectRatio)
    def resizeEvent(self,event):
        super().resizeEvent(event)
        if hasattr(self,'scene'):self.fit()
    def export(self):
        path,_=QFileDialog.getSaveFileName(self,'导出只读结构证据','structured_layers.json','JSON (*.json)')
        if path:
            try:
                # No workspace writes, even if a user selects an existing project file.
                p=Path(path)
                if p.exists():raise ValueError('请选择不存在的新文件，避免覆盖任何项目。')
                if self.root and p.resolve().is_relative_to(self.root.resolve()):raise ValueError('请导出到页面工作区之外。')
                save_json(p,self.page.manifest())
            except (OSError,ValueError) as e:QMessageBox.warning(self,'导出失败',str(e))

    def open_composite(self):
        try: DirectCompositeDialog(self.root,self.target,self).exec()
        except (OSError,ValueError) as e: QMessageBox.warning(self,"合成预览不可用",str(e))

    def open_pairs(self):
        try: PairedLayersDialog(self.root,self.source_path,self.target,self).exec()
        except (OSError,ValueError) as e: QMessageBox.warning(self,'配对不可用',str(e))

class PairedLayersDialog(QDialog):
    def __init__(self,root,source_path,target,parent=None):
        super().__init__(parent)
        from .structured_pairing import persisted_registration,pair_layers
        self.setWindowTitle('SOURCE / TARGET · 结构候选配对（只读）');self.resize(1250,800)
        self.root=root;self.source=read_image(source_path);self.target=target
        self.sp=load_layers(root,self.source,role='source');self.tp=load_layers(root,target)
        m=persisted_registration(root,self.source,target);self.report=pair_layers(self.sp,self.tp,m)
        layout=QVBoxLayout(self);layout.addWidget(QLabel('仅几何候选，非文字对应或迁移授权；重复候选保留证据但不参与配对。'))
        body=QHBoxLayout();layout.addLayout(body,1);self.items=QListWidget();self.items.setMinimumWidth(225);body.addWidget(self.items,1);self.views=[]
        for label in ('SOURCE · 中文','TARGET · 日文'):
            col=QVBoxLayout();col.addWidget(QLabel(label));scene=QGraphicsScene(self);view=QGraphicsView(scene);col.addWidget(view);body.addLayout(col,3);self.views.append((scene,view))
        self.items.addItem('全部结构')
        self.rows=self.report['matches']+self.report['ambiguous']
        for row in self.rows:
            label="文字" if row["kind"]=="text" else LABELS[row["kind"]]
            status="几何候选" if row["status"]=="geometry_candidate" else "待复核"
            self.items.addItem(f"{label} · {row['iou']:.0%} · {status}")
        self.detail=QLabel(f"候选 {len(self.report['matches'])} · 歧义 {len(self.report['ambiguous'])} · 未配对 SOURCE {len(self.report['unmatched_source'])} / TARGET {len(self.report['unmatched_target'])} · 重复标记 {len(self.report['source_flags'])+len(self.report['target_flags'])}");self.detail.setWordWrap(True);layout.addWidget(self.detail)
        buttons=QDialogButtonBox(QDialogButtonBox.StandardButton.Close);buttons.rejected.connect(self.reject);b=buttons.addButton('导出配对 JSON',QDialogButtonBox.ButtonRole.ActionRole);b.clicked.connect(self.export);layout.addWidget(buttons);self.items.currentRowChanged.connect(self.redraw);self.items.setCurrentRow(0);self.redraw(0)
    def resizeEvent(self,event):
        super().resizeEvent(event)
        for scene,view in getattr(self,"views",[]):
            if not scene.sceneRect().isEmpty():view.fitInView(scene.sceneRect(),Qt.AspectRatioMode.KeepAspectRatio)
    def redraw(self,index):
        row=self.rows[index-1] if 0<index<=len(self.rows) else None
        for (scene,view),im,page,key in zip(self.views,(self.source,self.target),(self.sp,self.tp),('source','target')):
            image=preview(im,self.root,page,{'panel','bubble','text','sfx'},row[key] if row else None)
            rgb=np.ascontiguousarray(cv2.cvtColor(image,cv2.COLOR_BGR2RGB));q=QImage(rgb.data,rgb.shape[1],rgb.shape[0],rgb.strides[0],QImage.Format.Format_RGB888).copy();scene.clear();p=scene.addPixmap(QPixmap.fromImage(q));scene.setSceneRect(p.boundingRect());view.fitInView(scene.sceneRect(),Qt.AspectRatioMode.KeepAspectRatio)
    def export(self):
        path,_=QFileDialog.getSaveFileName(self,'导出几何配对证据','structured_pairs.json','JSON (*.json)')
        if path:
            try:
                p=Path(path)
                if p.exists() or (self.root and p.resolve().is_relative_to(Path(self.root).resolve())):raise ValueError('请选择工作区之外的全新文件。')
                save_json(p,self.report)
            except (OSError,ValueError) as e:QMessageBox.warning(self,'导出失败',str(e))

class DirectCompositeDialog(QDialog):
    def __init__(self,root,target,parent=None):
        super().__init__(parent)
        from .structured_composite import load_verified_direct_layers
        self.layers=load_verified_direct_layers(root,target);self.setWindowTitle('Direct 独立合成预览 · 不写回');self.resize(850,800)
        layout=QVBoxLayout(self);layout.addWidget(QLabel('两层全开时已与保存成品逐像素校验一致。关闭修补层可能让日文重新出现，仅用于检查。'))
        bar=QHBoxLayout();layout.addLayout(bar);self.repair=QCheckBox('背景修补');self.transfer=QCheckBox('中文迁移（含整块背景）')
        for cb in (self.repair,self.transfer):cb.setChecked(True);bar.addWidget(cb);cb.toggled.connect(self.redraw)
        self.scene=QGraphicsScene(self);self.view=QGraphicsView(self.scene);layout.addWidget(self.view,1);self.detail=QLabel(str(self.layers.metrics()));self.detail.setWordWrap(True);layout.addWidget(self.detail)
        buttons=QDialogButtonBox(QDialogButtonBox.StandardButton.Close);buttons.rejected.connect(self.reject);layout.addWidget(buttons);self.redraw()
    def resizeEvent(self,event):
        super().resizeEvent(event)
        if hasattr(self,"scene") and not self.scene.sceneRect().isEmpty():self.view.fitInView(self.scene.sceneRect(),Qt.AspectRatioMode.KeepAspectRatio)
    def redraw(self,*_):
        im=self.layers.preview(self.repair.isChecked(),self.transfer.isChecked());rgb=np.ascontiguousarray(cv2.cvtColor(im,cv2.COLOR_BGR2RGB));q=QImage(rgb.data,rgb.shape[1],rgb.shape[0],rgb.strides[0],QImage.Format.Format_RGB888).copy();self.scene.clear();p=self.scene.addPixmap(QPixmap.fromImage(q));self.scene.setSceneRect(p.boundingRect());self.view.fitInView(self.scene.sceneRect(),Qt.AspectRatioMode.KeepAspectRatio)
