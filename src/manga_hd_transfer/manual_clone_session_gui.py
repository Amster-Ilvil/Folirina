"""Native-pixel multi-stroke clone dialog. Donor is frozen during the session."""
from PySide6.QtWidgets import QDialog,QVBoxLayout,QHBoxLayout,QLabel,QComboBox,QPushButton,QDialogButtonBox
from .gui_components import StableSpinBox as QSpinBox
from .quick_review_gui import Canvas
from .manual_clone_session import CloneSession

class CloneSessionDialog(QDialog):
    def __init__(self,book,parent=None):
        super().__init__(parent);self.book=book;self.session=CloneSession(book.render());self.anchor=None;self.offset=None;self.action=None
        self.setWindowTitle('连续仿制图章 · 多笔预览后统一提交');self.resize(1100,720);root=QVBoxLayout(self);root.addWidget(QLabel('左侧 Alt+点击供体取样，右侧画笔拖动。固定偏移连续绘制；每笔可撤销。供体冻结，确认前不修改成品。'))
        controls=QHBoxLayout();root.addLayout(controls);self.role=QComboBox();self.role.addItem('当前成品（冻结）','current');self.role.addItem('高清日文母版','target');self.role.addItem('配准中文','source');self.role.addItem('Direct 底图','direct');controls.addWidget(self.role)
        self.radius=QSpinBox();self.radius.setRange(1,150);self.radius.setValue(12);self.radius.setPrefix('半径 ');controls.addWidget(self.radius);self.feather=QSpinBox();self.feather.setRange(0,150);self.feather.setValue(5);self.feather.setPrefix('柔边 ');controls.addWidget(self.feather);self.opacity=QSpinBox();self.opacity.setRange(1,100);self.opacity.setValue(100);self.opacity.setPrefix('强度 ');self.opacity.setSuffix('%');controls.addWidget(self.opacity)
        undo=QPushButton('撤销本次一笔');undo.clicked.connect(self.undo);controls.addWidget(undo);self.status=QLabel();self.status.setWordWrap(True);root.addWidget(self.status)
        views=QHBoxLayout();root.addLayout(views,1);self.donor=Canvas(False);self.canvas=Canvas(True);self.canvas.tool='brush';self.canvas.radius=self.radius.value();views.addWidget(self.donor);views.addWidget(self.canvas)
        self.donor.sampled.connect(self.sample);self.canvas.drawn.connect(self.stroke);self.radius.valueChanged.connect(lambda v:setattr(self.canvas,'radius',v));self.role.currentIndexChanged.connect(self.change_role)
        self.donor.zoom_requested.connect(self.zoom);self.canvas.zoom_requested.connect(self.zoom);self.donor.pan_requested.connect(self.pan);self.canvas.pan_requested.connect(self.pan)
        buttons=QDialogButtonBox(QDialogButtonBox.StandardButton.Ok|QDialogButtonBox.StandardButton.Cancel);root.addWidget(buttons);buttons.accepted.connect(self.finish);buttons.rejected.connect(self.reject);self.ok=buttons.button(QDialogButtonBox.StandardButton.Ok);self.ok.setEnabled(False);self.canvas.display(self.session.before);self.canvas.locate();self.change_role()
        from .manual_review_window import configure_simple_review_dialog
        configure_simple_review_dialog(self)
    def zoom(self,value):
        for view in (self.donor,self.canvas):view.set_zoom(value)
    def pan(self,point):
        for view in (self.donor,self.canvas):view.centerOn(point)
    def change_role(self,*_):
        self.anchor=self.offset=None;role=self.role.currentData();self.source=self.session.before if role=='current' else self.book.images[role];self.donor.display(self.source);self.donor.locate();self.canvas.locate();self.status.setText('Alt+点击左侧供体。')
    def sample(self,point):
        self.anchor=point;self.offset=None;self.status.setText(f'取样 {point}；下一笔确定固定偏移。')
    def stroke(self,selection):
        if self.anchor is None:self.status.setText('请先取样');return
        try:
            p=selection['points'][0];offset=self.offset if self.offset is not None else (self.anchor[0]-p[0],self.anchor[1]-p[1]);role=self.role.currentData()
            out=self.session.stroke(selection,source=self.source,offset=offset,opacity=self.opacity.value(),feather=self.feather.value(),source_valid=self.book.valid if role=='source' else None,source_role=role);self.offset=offset;self.canvas.display(out);self.ok.setEnabled(True);self.status.setText(f'已预览 {len(self.session.strokes)} 笔；固定偏移 {offset}。原始成品未修改。')
        except ValueError as e:self.status.setText(str(e))
    def undo(self):
        self.canvas.display(self.session.undo());self.ok.setEnabled(bool(self.session.strokes));self.status.setText(f'已撤销，保留 {len(self.session.strokes)} 笔。')
    def finish(self):
        try:self.action=self.session.action();self.accept()
        except ValueError as e:self.status.setText(str(e))
