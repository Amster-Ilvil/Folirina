"""Manual batch exchange dialog: choose prepared independent candidates, order, export once."""
from pathlib import Path
import sys
from uuid import uuid4
from PySide6.QtWidgets import QDialog,QVBoxLayout,QHBoxLayout,QLabel,QPushButton,QListWidget,QFileDialog
from .structured_koharu_batch import prepare_batch,accept_batch

class KoharuBatchDialog(QDialog):
    def __init__(self,root=None,parent=None):
        super().__init__(parent);self.root=Path(root).resolve() if root else None;self.batch=None
        self.setWindowTitle('Koharu 原生多页工程交换（实验）');self.resize(800,480)
        v=QVBoxLayout(self);note=QLabel('选择已确认的单页 Koharu 候选 request.json（必须含 clean.png 和 candidate.khr），按显示顺序合成 2–200 页。只处理独立候选；在官方 Koharu 打开工程副本，执行 Export Project > PNG，再验收整个输出目录。不会修改正式工程。');note.setWordWrap(True);v.addWidget(note)
        self.items=QListWidget();v.addWidget(self.items,1)
        line=QHBoxLayout();v.addLayout(line)
        for label,fn in [('添加候选',self.add),('移除',self.remove),('上移',lambda:self.move(-1)),('下移',lambda:self.move(1))]:
            b=QPushButton(label);b.clicked.connect(fn);line.addWidget(b)
        self.status=QLabel('尚未生成');self.status.setWordWrap(True);v.addWidget(self.status)
        line=QHBoxLayout();v.addLayout(line)
        for label,fn in [('生成独立多页工程',self.prepare),('验收整批 PNG',self.accept),('关闭',self.reject)]:
            b=QPushButton(label);b.clicked.connect(fn);line.addWidget(b)
        if sys.platform == 'darwin':
            handoff = QPushButton('复制到 Koharu 并启动')
            handoff.clicked.connect(self.open_koharu_copy)
            line.insertWidget(1, handoff)

    def open_koharu_copy(self):
        try:
            from .structured_koharu_mac import open_project_copy
            if not self.batch:
                raise ValueError('请先生成独立多页工程。')
            destination = open_project_copy(self.batch / 'batch.khr')
            self.status.setText(f'请在 Koharu 项目列表打开 {destination.stem}，按原顺序导出整批 PNG。')
        except (OSError, ValueError, TimeoutError) as error:
            self.status.setText(str(error))

    def add(self):
        files,_=QFileDialog.getOpenFileNames(self,'选择已确认单页候选 request.json','','Request (request.json)')
        present={self.items.item(i).text() for i in range(self.items.count())}
        for f in files:
            p=Path(f).resolve();folder=str(p.parent)
            if p.name=='request.json' and folder not in present:self.items.addItem(folder);present.add(folder)
    def remove(self):
        i=self.items.currentRow()
        if i>=0:self.items.takeItem(i)
    def move(self,n):
        i=self.items.currentRow();j=i+n
        if i>=0 and 0<=j<self.items.count():self.items.insertItem(j,self.items.takeItem(i));self.items.setCurrentRow(j)
    def _outside_workspace(self,path):
        if self.root and Path(path).resolve().is_relative_to(self.root):raise ValueError('不得写入正式工作区')
    def prepare(self):
        try:
            parent=QFileDialog.getExistingDirectory(self,'选择独立批量候选保存位置')
            if not parent:return
            self._outside_workspace(parent);out=Path(parent)/('Koharu-batch-'+uuid4().hex[:8]);m=prepare_batch(out,[self.items.item(i).text() for i in range(self.items.count())]);self.batch=out
            self.status.setText(f"{len(m['pages'])} 页工程已生成，尚未渲染：{out/'batch.khr'}。打开副本后不要调整页序，导出整个工程 PNG。")
        except Exception as e:self.status.setText('生成失败：'+str(e))
    def accept(self):
        try:
            folder=QFileDialog.getExistingDirectory(self,'选择批量候选目录',str(self.batch or ''))
            if not folder:return
            self._outside_workspace(folder);exports=QFileDialog.getExistingDirectory(self,'选择官方 Koharu 的整批 PNG 导出目录')
            if not exports:return
            m=accept_batch(folder,exports);self.status.setText(f"{len(m['pages'])} 页全部通过像素验收；结果在 {Path(folder)/'accepted'}，仍须人工核对文字，不自动发布。")
        except Exception as e:self.status.setText('批量验收失败：'+str(e))
