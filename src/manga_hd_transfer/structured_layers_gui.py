"""Independent inspector; no mutation of the workbench or review history."""
from pathlib import Path
import cv2
import numpy as np
from PySide6.QtCore import Qt
from PySide6.QtGui import QImage,QPainter,QPixmap
from PySide6.QtWidgets import (QDialog,QVBoxLayout,QHBoxLayout,QLabel,QCheckBox,QListWidget,
    QListWidgetItem,QPushButton,QDialogButtonBox,QGraphicsView,QGraphicsScene,QFileDialog,QMessageBox,QGridLayout)
from .io_utils import read_image, save_json
from .structured_layers import LABELS,COLORS,load_layers,load_mr_donor_layers,preview

def _pixmap(image):
    rgb=np.ascontiguousarray(cv2.cvtColor(image,cv2.COLOR_BGR2RGB))
    return QPixmap.fromImage(QImage(rgb.data,rgb.shape[1],rgb.shape[0],rgb.strides[0],QImage.Format.Format_RGB888).copy())

class _LayerView(QGraphicsView):
    """Keeps the page fitted while the dialog settles into its final layout."""
    def __init__(self,scene):
        super().__init__(scene)
        self._auto=True;self._item=None
        self.setDragMode(QGraphicsView.DragMode.ScrollHandDrag)
        self.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform,True)
        self.setTransformationAnchor(QGraphicsView.ViewportAnchor.AnchorUnderMouse)
        self.setMinimumSize(200,200)
    def show_image(self,image):
        pix=_pixmap(image)
        if self._item is None:self._item=self.scene().addPixmap(pix)
        else:self._item.setPixmap(pix)
        self.scene().setSceneRect(self._item.boundingRect())
        if self._auto:self.fit()
    def fit(self):
        self._auto=True
        rect=self.scene().sceneRect()
        if not rect.isEmpty() and self.viewport().width()>8 and self.viewport().height()>8:
            self.fitInView(rect,Qt.AspectRatioMode.KeepAspectRatio)
    def zoom(self,factor):
        self._auto=False;self.scale(factor,factor)
    def wheelEvent(self,event):
        delta=event.angleDelta().y()
        if delta:self.zoom(1.15 if delta>0 else 1/1.15)
        event.accept()
    def resizeEvent(self,event):
        super().resizeEvent(event)
        if self._auto:self.fit()
    def showEvent(self,event):
        super().showEvent(event)
        if self._auto:self.fit()


class StructuredLayersDialog(QDialog):
    def __init__(self,root,target_path,parent=None,source_path=None):
        super().__init__(parent)
        self.setWindowTitle('结构化图层 · TARGET（只读）');self.resize(1100,780)
        self.root=Path(root) if root else None
        self.target=read_image(target_path);self.page=load_layers(self.root,self.target)
        self.source_path=source_path
        layout=QVBoxLayout(self)
        note=QLabel('分格 / 对白框 / 文字 / 效果字是检测证据；清除、修补和迁移来自当前模式的已保存文件。只读预览，不改变成品。');note.setWordWrap(True);layout.addWidget(note)
        flags=QGridLayout();self.checks={}
        detected=any(r.kind in ('panel','bubble','text','sfx') for r in self.page.regions)
        for i,(key,label) in enumerate(LABELS.items()):
            n=sum(r.kind==key for r in self.page.regions)
            cb=QCheckBox(f'{label} ({n})');cb.setChecked(key in ('panel','bubble','text','sfx') or (not detected and key=='transfer'));cb.setEnabled(n>0)
            b,g,r=COLORS[key];cb.setStyleSheet(f'QCheckBox:enabled {{ color: rgb({r},{g},{b}); font-weight: 600; }}')
            cb.toggled.connect(self.rebuild);flags.addWidget(cb,i//4,i%4);self.checks[key]=cb
        layout.addLayout(flags)
        body=QHBoxLayout();layout.addLayout(body,1)
        self.list=QListWidget();self.list.setMinimumWidth(270);body.addWidget(self.list,1)
        self.scene=QGraphicsScene(self);self.view=_LayerView(self.scene);body.addWidget(self.view,3)
        self.detail=QLabel();self.detail.setWordWrap(True);layout.addWidget(self.detail)
        warn=QLabel(' · '.join(self.page.warnings));warn.setWordWrap(True);layout.addWidget(warn)
        buttons=QDialogButtonBox(QDialogButtonBox.StandardButton.Close);buttons.rejected.connect(self.reject)
        for name,f in [('放大',lambda:self.view.zoom(1.25)),('缩小',lambda:self.view.zoom(.8)),('适应窗口',self.fit),('导出结构 JSON',self.export)]:
            b=buttons.addButton(name,QDialogButtonBox.ButtonRole.ActionRole);b.clicked.connect(f)
        if source_path:
            b=buttons.addButton("SOURCE / TARGET 配对",QDialogButtonBox.ButtonRole.ActionRole);b.clicked.connect(self.open_pairs)
        b=buttons.addButton("Direct 独立合成预览",QDialogButtonBox.ButtonRole.ActionRole);b.setEnabled(self.page.mode in ("direct_patch","mr_compat_direct"));b.clicked.connect(self.open_composite)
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
        self.view.show_image(image)
    def fit(self):
        self.view.fit()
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
        self.tp=load_layers(root,target)
        m=persisted_registration(root,self.source,target)
        donor=load_mr_donor_layers(root,target)
        source_label='SOURCE · 中文'
        if donor is not None:
            # MR detects the donor after alignment, so both sides share TARGET coordinates.
            self.source,self.sp=donor;m=np.eye(3);source_label='SOURCE · 中文（已对齐到日文页）'
        else:
            self.sp=load_layers(root,self.source,role='source')
        self.report=pair_layers(self.sp,self.tp,m)
        layout=QVBoxLayout(self);layout.addWidget(QLabel('仅几何候选，非文字对应或迁移授权；重复候选保留证据但不参与配对。'))
        body=QHBoxLayout();layout.addLayout(body,1);self.items=QListWidget();self.items.setMinimumWidth(225);body.addWidget(self.items,1);self.views=[]
        for label in (source_label,'TARGET · 日文'):
            col=QVBoxLayout();col.addWidget(QLabel(label));scene=QGraphicsScene(self);view=_LayerView(scene);col.addWidget(view);body.addLayout(col,3);self.views.append((scene,view))
        self.items.addItem('全部结构')
        self.rows=self.report['matches']+self.report['ambiguous']
        for row in self.rows:
            label="文字" if row["kind"]=="text" else LABELS[row["kind"]]
            status="几何候选" if row["status"]=="geometry_candidate" else "待复核"
            self.items.addItem(f"{label} · {row['iou']:.0%} · {status}")
        self.detail=QLabel(f"候选 {len(self.report['matches'])} · 歧义 {len(self.report['ambiguous'])} · 未配对 SOURCE {len(self.report['unmatched_source'])} / TARGET {len(self.report['unmatched_target'])} · 重复标记 {len(self.report['source_flags'])+len(self.report['target_flags'])}");self.detail.setWordWrap(True);layout.addWidget(self.detail)
        buttons=QDialogButtonBox(QDialogButtonBox.StandardButton.Close);buttons.rejected.connect(self.reject);b=buttons.addButton('导出配对 JSON',QDialogButtonBox.ButtonRole.ActionRole);b.clicked.connect(self.export);layout.addWidget(buttons);self.items.currentRowChanged.connect(self.redraw);self.items.setCurrentRow(0);self.redraw(0)
    def redraw(self,index):
        row=self.rows[index-1] if 0<index<=len(self.rows) else None
        for (scene,view),im,page,key in zip(self.views,(self.source,self.target),(self.sp,self.tp),('source','target')):
            image=preview(im,self.root,page,{'panel','bubble','text','sfx'},row[key] if row else None)
            view.show_image(image)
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
        self.scene=QGraphicsScene(self);self.view=_LayerView(self.scene);layout.addWidget(self.view,1);self.detail=QLabel(str(self.layers.metrics()));self.detail.setWordWrap(True);layout.addWidget(self.detail)
        buttons=QDialogButtonBox(QDialogButtonBox.StandardButton.Close);buttons.rejected.connect(self.reject);layout.addWidget(buttons);self.redraw()
    def redraw(self,*_):
        self.view.show_image(self.layers.preview(self.repair.isChecked(),self.transfer.isChecked()))
