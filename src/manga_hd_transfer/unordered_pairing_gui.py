"""Cancelable content matching and a non-mutating preview of the proposed pairs."""
from pathlib import Path

from PySide6.QtCore import Qt, QThread, Signal
from PySide6.QtWidgets import (QDialog,QDialogButtonBox,QLabel,QProgressBar,
                               QPlainTextEdit,QTabWidget,QVBoxLayout)
from .unordered_pairing import pair_unordered,PairingCancelled


class _Search(QThread):
    progress=Signal(str,int,int)

    def __init__(self,source,target,parent):
        super().__init__(parent)
        self.source=source;self.target=target
        self.value=None;self.error=None

    def run(self):
        try:
            self.value=pair_unordered(self.source,self.target,
                                      stopped=self.isInterruptionRequested,progress=self.progress.emit)
        except PairingCancelled:
            pass
        except Exception as exc:
            self.error=exc


class _SearchDialog(QDialog):
    def __init__(self,parent,source,target):
        super().__init__(parent)
        self.setWindowTitle("乱序配对 · 按图像内容")
        self.setWindowModality(Qt.WindowModality.WindowModal)
        self.setMinimumWidth(410)
        layout=QVBoxLayout(self)
        self.label=QLabel("读取中日页面特征…")
        self.label.setWordWrap(True);layout.addWidget(self.label)
        self.bar=QProgressBar();self.bar.setRange(0,0);layout.addWidget(self.bar)
        self.actions=QDialogButtonBox(QDialogButtonBox.StandardButton.Cancel)
        self.actions.button(QDialogButtonBox.StandardButton.Cancel).setText("取消")
        self.actions.rejected.connect(self.reject)
        layout.addWidget(self.actions)
        self.worker=_Search(source,target,self)
        self.worker.progress.connect(self._progress)
        self.worker.finished.connect(self._finish)
        self.cancelled=False

    def _progress(self,label,value,total):
        if self.cancelled:return
        self.label.setText(f"{label} · {value}/{total}")
        self.bar.setRange(0,max(1,total));self.bar.setValue(value)

    def reject(self):
        if self.worker.isRunning():
            self.cancelled=True
            self.worker.requestInterruption()
            self.label.setText("正在取消；不会改变当前配对。")
            self.actions.setEnabled(False)
        else:
            super().reject()

    def _finish(self):
        if self.cancelled:super().reject()
        else:super().accept()


def search(parent,source,target):
    dialog=_SearchDialog(parent,source,target)
    dialog.worker.start()
    accepted=dialog.exec()==QDialog.DialogCode.Accepted
    # The finished callback may have reached the GUI just before thread
    # teardown; ensure the worker wrapper survives until it fully returns.
    dialog.worker.wait()
    try:
        if not accepted:return None
        if dialog.worker.error is not None:raise dialog.worker.error
        return dialog.worker.value
    finally:
        dialog.deleteLater()


def preview(parent,pairs,unmatched_cn,unmatched_jp,*,prior=0,changes=0,protected=False):
    dialog=QDialog(parent)
    dialog.setWindowTitle("乱序配对预览")
    dialog.resize(720,510)
    layout=QVBoxLayout(dialog)
    note=QLabel(f"核验通过 {len(pairs)} 对　·　中文未配 {len(unmatched_cn)} 张　·　日文未配 {len(unmatched_jp)} 张")
    note.setWordWrap(True);layout.addWidget(note)
    tip=QLabel("仅按图像内容配对；重复、缺页或证据不足的页面不强配。列表按日文文件名展示，不重排原图。")
    tip.setWordWrap(True);layout.addWidget(tip)
    if protected:
        label=QLabel("有新配对会碰到已有成品或已处理记录。为避免混用，请在新工作区配对；当前工作区不会更改。")
        label.setWordWrap(True);layout.addWidget(label)
    elif prior and changes:
        label=QLabel(f"应用后会替换当前配对表；其中 {changes} 条关系与原表不同。不会修改原图。")
        label.setWordWrap(True);layout.addWidget(label)
    tabs=QTabWidget()
    def add(title,items):
        box=QPlainTextEdit();box.setReadOnly(True)
        box.setPlainText("\n".join(items) or "无")
        tabs.addTab(box,title)
    add("已核验", (f"{Path(item.target_path).name}  ←  {Path(item.source_path).name}" for item in pairs))
    add("中文未配", (Path(x).name for x in unmatched_cn))
    add("日文未配", (Path(x).name for x in unmatched_jp))
    layout.addWidget(tabs,1)
    apply=bool(pairs and not protected)
    buttons=QDialogButtonBox((QDialogButtonBox.StandardButton.Ok|QDialogButtonBox.StandardButton.Cancel)
                             if apply else QDialogButtonBox.StandardButton.Close)
    if apply:
        buttons.button(QDialogButtonBox.StandardButton.Ok).setText("应用配对")
        buttons.button(QDialogButtonBox.StandardButton.Cancel).setText("取消")
    buttons.accepted.connect(dialog.accept);buttons.rejected.connect(dialog.reject);layout.addWidget(buttons)
    applied=dialog.exec()==QDialog.DialogCode.Accepted and apply
    dialog.deleteLater()
    return applied
