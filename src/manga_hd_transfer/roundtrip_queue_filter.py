"""Filter the visible rail without shifting the actual project page numbers."""
from pathlib import Path
from unicodedata import normalize

from PySide6.QtCore import Qt, QTimer
from PySide6.QtGui import QActionGroup
from PySide6.QtWidgets import QHBoxLayout, QLabel, QLineEdit, QMenu, QPushButton, QVBoxLayout, QWidget


STAGES=(
    ('all', '全部阶段'), ('undetected', '待检测'), ('unexported', '待导出'),
    ('unregistered', '待配准'), ('unpasted', '待回贴'), ('finished', '已回贴'),
    ('attention', '异常待处理'),
)
LABELS=dict(STAGES)
ROLE=Qt.ItemDataRole.UserRole


def _query(text):
    return normalize('NFC',text).casefold().strip()


def queue_stage(row):
    """Use the in-memory row only. Never read a page, marker or output file."""
    message=str(row.get('message') or '')
    if message.startswith(('待处理：','复核未恢复','读取已暂停','记录损坏')) or row.get('imported_clean_error'):
        return 'attention'
    if message.startswith('正在读取'):
        return 'loading'
    if row.get('output'):
        return 'finished'
    if row.get('direct_unchecked') and row.get('direct_output'):
        signature=row.get('direct_output_signature')
        if signature:
            from .roundtrip_clean_preview import ui_signature
            if signature==ui_signature(row):
                return 'finished'
    if row.get('registered'):
        return 'unpasted'
    if row.get('export'):
        return 'unregistered'
    if row.get('meta') or row.get('edits'):
        return 'unexported'
    return 'undetected'


class RoundtripQueueFilter(QWidget):
    def __init__(self, book, rows, parent=None):
        super().__init__(parent)
        self.book=book
        self._rows=rows
        self._query=''
        self._stage='all'
        self._hits=set()
        self._search_timer=QTimer(self)
        self._search_timer.setSingleShot(True)
        self._search_timer.setInterval(90)
        self._search_timer.timeout.connect(self.refresh)
        self._structure_timer=QTimer(self)
        self._structure_timer.setSingleShot(True)
        self._structure_timer.timeout.connect(self.refresh)

        layout=QVBoxLayout(self)
        layout.setContentsMargins(0,0,0,0)
        layout.setSpacing(3)
        controls=QHBoxLayout()
        controls.setSpacing(4)
        layout.addLayout(controls)
        self.search=QLineEdit(self)
        self.search.setPlaceholderText('查找文件名')
        self.search.setAccessibleName('筛选页面文件名')
        self.search.setClearButtonEnabled(True)
        self.search.setMinimumWidth(64)
        self.search.textChanged.connect(lambda _: self._search_timer.start())
        self.search.returnPressed.connect(self.refresh)
        controls.addWidget(self.search,1)
        self.stage_button=QPushButton('阶段',self)
        self.stage_button.setObjectName('pageNav')
        self.stage_button.setAccessibleName('筛选处理阶段')
        self.menu=QMenu(self.stage_button)
        self.menu.setObjectName('roundtripMenu')
        self.stage_button.setMenu(self.menu)
        self._actions={}
        group=QActionGroup(self)
        group.setExclusive(True)
        for stage,label in STAGES:
            action=self.menu.addAction(label)
            action.setCheckable(True)
            action.setChecked(stage=='all')
            action.triggered.connect(lambda checked, s=stage: self.set_stage(s) if checked else None)
            group.addAction(action)
            self._actions[stage]=action
        controls.addWidget(self.stage_button)
        self.count=QLabel(self)
        self.count.setObjectName('hint')
        self.count.setWordWrap(True)
        self.count.hide()
        layout.addWidget(self.count)
        self.book.currentItemChanged.connect(self._selection_changed)
        for signal in (self.book.model().rowsInserted,self.book.model().rowsRemoved,self.book.model().modelReset):
            signal.connect(self._structure_changed)

    def set_stage(self,stage):
        if stage not in LABELS:
            raise ValueError('未知页面阶段。')
        self._stage=stage
        self._actions[stage].setChecked(True)
        self.stage_button.setText('阶段' if stage=='all' else LABELS[stage])
        self.refresh()

    def _structure_changed(self,*_):
        # addItem signals can arrive before the owning page installs its row.
        self._structure_timer.start(0)

    def _matches(self,row):
        src=row.get('source')
        return ((not self._query or (src is not None and self._query in _query(Path(src).name))) and
                (self._stage=='all' or queue_stage(row)==self._stage))

    def _active(self):
        return bool(self._query) or self._stage!='all'

    def _apply_row(self,key,row):
        item=row.get('item')
        if item is None or item.listWidget() is not self.book:
            self._hits.discard(key)
            return
        matched=self._matches(row)
        if matched:self._hits.add(key)
        else:self._hits.discard(key)
        hide=not matched and item is not self.book.currentItem()
        if item.isHidden()!=hide:item.setHidden(hide)

    def _show_count(self,rows):
        if not self._active():
            self.count.hide()
            return
        current=self.book.currentItem()
        pinned=current is not None and current.data(ROLE) in rows and current.data(ROLE) not in self._hits
        self.count.setText(f'{len(self._hits)} / {len(rows)} 页' + (' · 保留当前页' if pinned else ''))
        self.count.show()

    def update_row(self,key):
        rows=self._rows()
        if key in rows and self._active():
            self._apply_row(key,rows[key])
            self._show_count(rows)

    def _selection_changed(self,current,previous):
        if not self._active():return
        rows=self._rows()
        for selected in (current,previous):
            if selected is None:continue
            try:key=selected.data(ROLE)
            except RuntimeError:continue  # C++ row already removed
            if key in rows:self._apply_row(key,rows[key])
        self._show_count(rows)

    def refresh(self):
        """After a filter edit or a structural change, preserve the live selection."""
        self._search_timer.stop()
        self._query=_query(self.search.text())
        rows=self._rows()
        self._hits.clear()
        active=self._active()
        updates=self.book.updatesEnabled()
        self.book.setUpdatesEnabled(False)
        try:
            for key,row in rows.items():
                if active:
                    self._apply_row(key,row)
                else:
                    item=row.get('item')
                    if item is not None and item.listWidget() is self.book and item.isHidden():
                        item.setHidden(False)
        finally:
            self.book.setUpdatesEnabled(updates)
        self._show_count(rows)
