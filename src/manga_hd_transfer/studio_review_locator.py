"""Read-only navigation to the workbench's existing page-review controls."""
from __future__ import annotations

from PySide6.QtCore import QEvent, Qt
from PySide6.QtWidgets import (
    QDialog, QHBoxLayout, QLabel, QLineEdit, QListWidget, QListWidgetItem,
    QPushButton, QVBoxLayout,
)

# Keys name existing buttons. Choosing a result locates, never activates, it.
REVIEW_TOOLS = (
    ("edit_clear_mask", "蒙版", "清字 mask 自动 边界"),
    ("remove_text_only", "蒙版", "预览 去字"),
    ("apply_mask_review", "蒙版", "应用 最终结果"),
    ("reset_clear_mask", "蒙版", "重置 恢复"),
    ("force_transfer_mask", "蒙版", "强制 人工 遗漏 OCR"),
    ("reset_force_transfer_mask", "蒙版", "清空 移除 强制"),
    ("target_layer_erase", "TARGET 图层", "残字 擦除 黑点 日文"),
    ("reset_target_layer_erase", "TARGET 图层", "清空 擦除"),
    ("target_layer_restore", "TARGET 图层", "恢复 日文 原画 误贴"),
    ("reset_target_layer_restore", "TARGET 图层", "清空 恢复"),
    ("region_composite", "区域复合", "专项 选区 补漏 精准 挖孔 透明 排版 残笔 极性 LaMa"),
    ("open_text_box", "区域复合", "开放文字 框选 漏字"),
    ("add_manual_effect", "人工补漏", "框选 漏字 区域"),
    ("add_manual_effect_candidate", "人工补漏", "候选"),
    ("undo_manual_effect", "人工补漏", "撤销 undo"),
    ("redo_manual_effect", "人工补漏", "重做 redo"),
    ("source_exclusion_pick", "SOURCE 图层", "设置 排除 来源 中文"),
    ("source_exclusion_clear", "SOURCE 图层", "关闭 排除"),
    ("run", "QA", "处理 当前页"),
    ("reprocess_current", "QA", "重新处理 当前页"),
    ("reprocess_aligned", "QA", "重新 对齐 挖孔"),
    ("edit_mtu_text", "MTU", "文字 编辑 OCR 排版"),
)


class ReviewToolLocator(QDialog):
    def __init__(self, workbench):
        super().__init__(workbench)
        self.workbench = workbench
        self.setWindowTitle("查找复核工具")
        self.setWindowModality(Qt.WindowModality.WindowModal)
        self.resize(440, 360)
        layout = QVBoxLayout(self)
        self.search = QLineEdit()
        self.search.setAccessibleName("复核工具关键词")
        self.search.setPlaceholderText("输入工具名或用途，如「残笔」「擦除」「撤销」")
        self.search.setClearButtonEnabled(True)
        layout.addWidget(self.search)
        self.results = QListWidget()
        self.results.setAccessibleName("匹配的复核工具")
        layout.addWidget(self.results, 1)
        self.summary = QLabel()
        self.summary.setWordWrap(True)
        layout.addWidget(self.summary)
        row = QHBoxLayout()
        row.addStretch()
        cancel = QPushButton("取消")
        cancel.setAutoDefault(False)
        self.locate = QPushButton("定位工具")
        self.locate.setDefault(True)
        row.addWidget(cancel)
        row.addWidget(self.locate)
        layout.addLayout(row)
        cancel.clicked.connect(self.reject)
        self.locate.clicked.connect(self.accept)
        self.results.itemActivated.connect(lambda _: self.accept())
        self.search.textChanged.connect(self.refresh)
        self.search.installEventFilter(self)
        self.refresh()

    def refresh(self, query=None):
        terms = self.search.text().casefold().split()
        self.results.clear()
        for key, group, aliases in REVIEW_TOOLS:
            button = getattr(self.workbench, key)
            title = button.text().strip("…")
            if not all(t in f"{group} {title} {aliases}".casefold() for t in terms):
                continue
            unavailable = not button.isEnabled() or button.isHidden()
            label = f"{group} · {title}" + (" 〔当前不可用〕" if unavailable else "")
            item = QListWidgetItem(label)
            item.setData(Qt.ItemDataRole.UserRole, key)
            item.setToolTip(button.toolTip() or label)
            self.results.addItem(item)
        count = self.results.count()
        self.locate.setEnabled(bool(count))
        if count:
            self.results.setCurrentRow(0)
        self.summary.setText(f"{count} 个匹配 · ↑↓ 选择，回车仅定位，不执行操作。" if count
                             else "没有匹配的工具。试试「蒙版」「TARGET」或「补漏」。")

    def eventFilter(self, obj, event):
        if obj is self.search and event.type() == QEvent.Type.KeyPress:
            key = event.key()
            if key in (Qt.Key.Key_Up, Qt.Key.Key_Down) and self.results.count():
                step = 1 if key == Qt.Key.Key_Down else -1
                self.results.setCurrentRow(max(0, min(self.results.count()-1, self.results.currentRow()+step)))
                return True
        return super().eventFilter(obj, event)

    def selected_key(self):
        item = self.results.currentItem()
        return item.data(Qt.ItemDataRole.UserRole) if item else None
