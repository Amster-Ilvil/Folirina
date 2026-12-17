"""Fast review window for completed Folirina pairs (no model dependencies)."""
from __future__ import annotations
import sys
import numpy as np
import cv2
from PySide6.QtCore import Qt, QRectF, QPointF, Signal
from PySide6.QtGui import QImage,QPixmap,QPen,QColor,QShortcut,QKeySequence
from PySide6.QtWidgets import (QApplication,QDialog,QGraphicsScene,QGraphicsView,QListWidget,QListWidgetItem,QLabel,QPushButton,QComboBox,QCheckBox,QVBoxLayout,QHBoxLayout,QGridLayout,QSplitter,QWidget,QFileDialog,QMessageBox,QInputDialog,QScrollArea,QFrame,QSizePolicy,QMenu,QToolButton,QTextBrowser)
from .gui_components import StableSpinBox as QSpinBox
from .quick_review import ReviewBook,box_clip

class Canvas(QGraphicsView):
    drawn=Signal(object)
    zoom_requested=Signal(float)
    pan_requested=Signal(object)
    pan_mode_changed=Signal(bool)
    sampled=Signal(object)
    def __init__(self,editable=False):
        super().__init__();self.setScene(QGraphicsScene(self));self.image=self.scene().addPixmap(QPixmap());self.editable=editable;self.tool='rect';self.radius=12;self.points=[];self.focus=None;self.mark=None;self.ghost=None;self.mask_preview=None;self._fitting=False;self.zoom_factor=1.0;self.pan_start=None;self.pan_center=None;self.pan_mode=False;self.pan_button=None
        # Fixed policies prevent fitInView/resizeEvent scrollbar oscillation at extreme zoom.
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOn);self.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOn)
        self.setMinimumSize(160,120);self.setBackgroundBrush(QColor('#e4e8ee'));self.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.setDragMode(QGraphicsView.DragMode.NoDrag);self.setMouseTracking(True)
        self.setToolTip('点击鼠标中键切换鼠标模式，再用左键拖动画面；再次点击中键返回当前复核工具。')
    def display(self,a):
        self.set_pan_mode(self.pan_mode)
        h,w=a.shape[:2];rgb=np.ascontiguousarray(a[:,:,::-1]);im=QImage(rgb.data,w,h,rgb.strides[0],QImage.Format.Format_RGB888).copy();self.image.setPixmap(QPixmap.fromImage(im));self.setSceneRect(0,0,w,h)
    def locate(self,box=None):
        self.zoom_factor=1.0;self.focus=QRectF(*[box[0],box[1],box[2]-box[0],box[3]-box[1]]) if box else self.sceneRect()
        self._fit_focus()
    def _fit_focus(self):
        if self._fitting or self.focus is None or self.focus.isEmpty():return
        self._fitting=True
        try:
            self.fitInView(self.focus,Qt.AspectRatioMode.KeepAspectRatio);self.scale(self.zoom_factor,self.zoom_factor)
        finally:self._fitting=False
    def highlight(self,box=None):
        if self.mark:self.scene().removeItem(self.mark);self.mark=None
        if box:
            pen=QPen(QColor('#db861a'),2,Qt.PenStyle.DashLine);pen.setCosmetic(True);self.mark=self.scene().addRect(QRectF(box[0],box[1],box[2]-box[0],box[3]-box[1]),pen);self.mark.setZValue(2)
    def resizeEvent(self,e):
        super().resizeEvent(e)
        self._fit_focus()
    def preview_mask(self,alpha=None, *, color=(30,145,240)):
        if self.mask_preview is not None:self.scene().removeItem(self.mask_preview);self.mask_preview=None
        if alpha is not None:
            x,y,w,h=cv2.boundingRect(alpha)
            if not w or not h:return
            alpha=alpha[y:y+h,x:x+w]
            rgba=np.zeros((h,w,4),np.uint8);rgba[:,:,:3]=color;rgba[:,:,3]=(alpha.astype(np.uint16)*85//255).astype(np.uint8)
            im=QImage(rgba.data,w,h,rgba.strides[0],QImage.Format.Format_RGBA8888).copy();self.mask_preview=self.scene().addPixmap(QPixmap.fromImage(im));self.mask_preview.setOffset(x,y);self.mask_preview.setZValue(1)
    def _pos(self,e):
        p=self.mapToScene(e.position().toPoint());r=self.sceneRect();return [int(max(0,min(r.width()-1,p.x()))),int(max(0,min(r.height()-1,p.y())))]
    def set_zoom(self,factor):
        center=self.mapToScene(self.viewport().rect().center());self.zoom_factor=max(.5,min(12.,factor));self._fit_focus();self.centerOn(center)
    def set_pan_mode(self,enabled):
        self.pan_mode=bool(enabled);self.pan_start=None;self.pan_center=None;self.pan_button=None
        if self.ghost:self.scene().removeItem(self.ghost);self.ghost=None
        self.points=[];self.setCursor(Qt.CursorShape.OpenHandCursor if self.pan_mode else Qt.CursorShape.ArrowCursor)
    def wheelEvent(self,e):
        if e.modifiers() & Qt.KeyboardModifier.ControlModifier:
            self.zoom_requested.emit(self.zoom_factor*(1.25 if e.angleDelta().y()>0 else .8));e.accept();return
        super().wheelEvent(e)
    def mousePressEvent(self,e):
        if not self.pan_mode and e.button()==Qt.MouseButton.LeftButton and e.modifiers() & Qt.KeyboardModifier.AltModifier and self.sceneRect().contains(self.mapToScene(e.position().toPoint())):
            self.sampled.emit(self._pos(e));e.accept();return
        if e.button()==Qt.MouseButton.MiddleButton:
            self.set_pan_mode(not self.pan_mode);self.pan_mode_changed.emit(self.pan_mode);e.accept();return
        if self.pan_mode:
            if e.button()==Qt.MouseButton.LeftButton:
                self.pan_start=e.position().toPoint();self.pan_center=self.mapToScene(self.viewport().rect().center());self.pan_button=Qt.MouseButton.LeftButton;self.setCursor(Qt.CursorShape.ClosedHandCursor)
            e.accept();return
        if self.editable and e.button()==Qt.MouseButton.LeftButton and not self.image.pixmap().isNull():
            if not self.sceneRect().contains(self.mapToScene(e.position().toPoint())):e.accept();return
            self.points=[self._pos(e)];e.accept();return
        super().mousePressEvent(e)
    def mouseMoveEvent(self,e):
        if self.pan_start is not None:
            if self.pan_button is None or not (e.buttons() & self.pan_button):
                self.pan_start=None;self.pan_center=None;self.pan_button=None;self.setCursor(Qt.CursorShape.OpenHandCursor if self.pan_mode else Qt.CursorShape.ArrowCursor)
            else:
                delta=self.mapToScene(self.pan_start)-self.mapToScene(e.position().toPoint());self.pan_requested.emit(self.pan_center+delta);e.accept();return
        if self.points:
            if not (e.buttons() & Qt.MouseButton.LeftButton):
                self.set_pan_mode(self.pan_mode);e.accept();return
            p=self._pos(e);self.points.append(p)
            pen=QPen(QColor('#1976d2'),2);pen.setCosmetic(True)
            if self.tool=='rect':
                a=self.points[0];rect=QRectF(QPointF(*a),QPointF(*p)).normalized()
                if self.ghost:self.ghost.setRect(rect)
                else:self.ghost=self.scene().addRect(rect,pen)
            else:
                from PySide6.QtGui import QPainterPath
                path=QPainterPath(QPointF(*self.points[0]))
                for pt in self.points[1:]:path.lineTo(QPointF(*pt))
                pen.setCosmetic(self.tool=='polygon');pen.setWidth(2 if self.tool=='polygon' else 2*self.radius);pen.setCapStyle(Qt.PenCapStyle.RoundCap);pen.setJoinStyle(Qt.PenJoinStyle.RoundJoin);pen.setColor(QColor(25,118,210,115))
                if self.ghost:self.ghost.setPath(path)
                else:self.ghost=self.scene().addPath(path,pen)
            self.ghost.setZValue(3);e.accept();return
        super().mouseMoveEvent(e)
    def mouseReleaseEvent(self,e):
        if self.pan_start is not None and e.button()==self.pan_button:
            self.pan_start=None;self.pan_center=None;self.pan_button=None;self.setCursor(Qt.CursorShape.OpenHandCursor if self.pan_mode else Qt.CursorShape.ArrowCursor);e.accept();return
        if e.button()==Qt.MouseButton.MiddleButton:
            e.accept();return
        if self.points and e.button()==Qt.MouseButton.LeftButton:
            p=self._pos(e);a=self.points[0];pts=self.points+[p];self.points=[]
            if self.ghost:self.scene().removeItem(self.ghost);self.ghost=None
            if self.tool=='rect':
                if abs(a[0]-p[0])<2 or abs(a[1]-p[1])<2:e.accept();return
                self.drawn.emit({'kind':'rect','box':[min(a[0],p[0]),min(a[1],p[1]),max(a[0],p[0])+1,max(a[1],p[1])+1]})
            elif self.tool=='polygon':
                if len(pts)>=3:self.drawn.emit({'kind':'polygon','points':pts})
            else:self.drawn.emit({'kind':'brush','points':pts,'radius':self.radius})
            e.accept();return
        super().mouseReleaseEvent(e)
    def focusOutEvent(self,e):
        self.set_pan_mode(self.pan_mode)
        super().focusOutEvent(e)

# Keyboard order / data IDs stay compatible with saved macros. Only the menu presentation is grouped.
_ROLE_GROUPS = (
    ('常用贴回与恢复', ('source', 'target', 'direct', 'hole')),
    ('补中文字 / 清残笔', ('cross_tone', 'source_ink', 'spot_repair', 'glyph_polar', 'outline', 'reletter', 'dark_rim')),
    ('修背景 / 纹理', ('target_paper', 'telea', 'ns', 'lama', 'hole_lama', 'texture', 'exemplar', 'compare')),
    ('手动绘制', ('clone', 'paint', 'overlay')),
)
_ROLE_ITEMS = (('贴回配准中文', 'source'), ('采用挖孔区域', 'hole'), ('恢复日文原图', 'target'), ('恢复 Direct 区域', 'direct'), ('纯色气泡清底重排', 'reletter'), ('局部修复 · Telea', 'telea'), ('局部修复 · NS', 'ns'), ('LaMa Manga 局部 AI', 'lama'), ('仿制图章', 'clone'), ('手动涂色', 'paint'), ('透明度贴片', 'overlay'), ('参考纹理匹配', 'texture'), ('高清母版纹理修复', 'exemplar'), ('多方案修复对比', 'compare'), ('透明描边排字', 'outline'), ('中文字形迁移', 'source_ink'), ('窄孔 + LaMa 修底', 'hole_lama'), ('跨底保字', 'cross_tone'), ('字形迁移 + 极性清底', 'glyph_polar'), ('母版白底残片修复', 'target_paper'), ('残笔点修 / 字形锁定', 'spot_repair'), ('沿画笔清字 · 暗底 / 浅底 / 跨底', 'dark_rim'))


class GroupedRolePicker(QComboBox):
    """A native menu for browsing by purpose; stable flat combo data for callers."""
    def __init__(self, parent=None):
        super().__init__(parent)
        for text, key in _ROLE_ITEMS:
            self.addItem(text, key)
        self.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        self.setMinimumContentsLength(8)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self.setMaximumWidth(265)
        self.palette_menu = QMenu(self)
        self.role_actions = {}
        for title, keys in _ROLE_GROUPS:
            group = self.palette_menu.addMenu(title)
            for key in keys:
                idx = self.findData(key)
                action = group.addAction(self.itemText(idx))
                action.setCheckable(True)
                action.triggered.connect(lambda _=False, i=idx: self.setCurrentIndex(i))
                self.role_actions[key] = action

    def showPopup(self):
        for key, action in self.role_actions.items():
            idx = self.findData(key)
            action.setEnabled(bool(self.model().flags(self.model().index(idx, 0)) & Qt.ItemFlag.ItemIsEnabled))
            action.setChecked(idx == self.currentIndex())
        self.palette_menu.popup(self.mapToGlobal(self.rect().bottomLeft()))
        self.palette_menu.setActiveAction(self.palette_menu.actions()[0])

    def hidePopup(self):
        if hasattr(self, 'palette_menu'):
            self.palette_menu.hide()
        super().hidePopup()


class QuickReviewDialog(QDialog):
    def __init__(self,manifest,parent=None):
        super().__init__(parent);self.setWindowTitle('Folirina · 快速人工复核');self.resize(min(1450,self.screen().availableGeometry().width()-24),min(900,self.screen().availableGeometry().height()-48));self.book=ReviewBook(manifest);self.current=None;self._saved_pixels=None;self.preview_index=None;self.mask_strokes=[];self._draft_alpha=None;self.sample=None
        root = QVBoxLayout(self)
        root.setContentsMargins(9, 7, 9, 7)
        root.setSpacing(5)

        def line(parent):
            row = QHBoxLayout()
            row.setSpacing(5)
            parent.addLayout(row)
            return row

        def button(text, fn, layout, tip=''):
            b = QPushButton(text)
            b.setAutoDefault(False)
            b.setDefault(False)
            b.clicked.connect(fn)
            if tip:
                b.setToolTip(tip)
            layout.addWidget(b)
            return b

        def menu_button(text, layout):
            b = QToolButton()
            b.setText(text)
            b.setPopupMode(QToolButton.ToolButtonPopupMode.InstantPopup)
            b.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextOnly)
            m = QMenu(b)
            b.setMenu(m)
            layout.addWidget(b)
            return b, m

        title = line(root)
        head = QLabel('<b>快速人工复核</b>　修改自动保存在复核包，不覆盖原图')
        head.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        title.addWidget(head, 1)
        self.mode_notice=QLabel()
        self.mode_notice.setTextFormat(Qt.TextFormat.PlainText)
        self.mode_notice.setWordWrap(True)
        self.mode_notice.setSizePolicy(QSizePolicy.Policy.Ignored,QSizePolicy.Policy.Preferred)
        self.mode_notice.setStyleSheet('color:#804300; font-weight:600')
        self.mode_notice.hide()
        self.export_menu_button, export_menu = menu_button('导出', title)
        for text, fn in [('导出当前待审稿', self.export_draft), ('导出已确认页', self.export),
                         ('导出 Direct 排除清单', self.export_direct_exclusion)]:
            export_menu.addAction(text, fn)
        self.help_button = button('操作指南 F1', self.show_guide, title)

        root.addWidget(self.mode_notice)
        step = line(root)
        self.step_progress = QLabel()
        self.step_progress.setStyleSheet('font-weight:600')
        self.step_progress.setToolTip('缩放倍数相对于适合问题框或整页的视图。Ctrl + 滚轮可同步缩放。')
        step.addWidget(self.step_progress)
        self.step_hint = QLabel()
        self.step_hint.setSizePolicy(QSizePolicy.Policy.Ignored,QSizePolicy.Policy.Preferred)
        self.step_hint.setTextFormat(Qt.TextFormat.PlainText)
        step.addWidget(self.step_hint,1)
        self.raw_compare_button = button('Direct ↔ 挖孔 F5',self.compare_raw,step,
            '只读比较两种自动输出，不含人工编辑，不切换底图。Esc 返回。')
        self.apply_next_button = button('应用并下一处 F9',self.apply_next,step,
            '仅提交眼前已预览的建议，再跳到下一待查问题。不会标记已查或批准整页。')
        self.apply_next_button.setStyleSheet('QPushButton:enabled {font-weight:600;}')
        self._raw_shortcut=QShortcut(QKeySequence('F5'),self)
        self._raw_shortcut.activated.connect(self.compare_raw)
        self._advance_shortcut=QShortcut(QKeySequence('F9'),self)
        self._advance_shortcut.setAutoRepeat(False)
        self._advance_shortcut.activated.connect(self.apply_next)

        workflow = line(root)
        self.preview_button = button('预览修复建议', self.preview_region, workflow, 'F6：只预览，不写入成品。')
        self.apply_button = button('应用当前问题框 / 建议蒙版', self.apply_region, workflow,
                                   '建议必须先预览。F7 仅提交当前预览；不会确认整页。')
        self.cancel_button = button('取消预览', self.cancel_preview, workflow, 'Esc：退出预览，恢复已保存成品。')
        workflow.addStretch()
        self.undo = button('撤销', lambda: self._step_history(-1), workflow, '撤销最后一步：Ctrl/Cmd+Z')
        self.redo = button('重做', lambda: self._step_history(1), workflow, '重做：Ctrl/Cmd+Shift+Z')
        self.next_issue_button = button('下一待修 / 未查（F8）', self.next_unresolved, workflow, '向后查找未查或待修区域，可跨页，不会自动批准。')

        drawing = line(root)
        drawing.addWidget(QLabel('修补工具'))
        self.role = GroupedRolePicker()
        self.role.setAccessibleName('按用途选择修补工具')
        self.role.setToolTip('点击按用途浏览 21 种工具。只在左上角当前成品选择区域。')
        drawing.addWidget(self.role, 1)
        self.tool = QComboBox()
        for text, val in [('矩形','rect'),('画笔','brush'),('自由套索','polygon')]:
            self.tool.addItem(text, val)
        self.tool.setAccessibleName('选区形状')
        drawing.addWidget(self.tool)
        self.radius = QSpinBox()
        self.radius.setRange(1,150)
        self.radius.setValue(12)
        self.radius.setPrefix('半径 ')
        self.radius.setSuffix(' px')
        self.radius.setToolTip('画笔半径，按原图像素计算。')
        drawing.addWidget(self.radius)
        self.mask_mode = QCheckBox('多笔蒙版')
        self.mask_mode.setSizePolicy(QSizePolicy.Policy.Maximum,QSizePolicy.Policy.Fixed)
        self.mask_mode.setToolTip('先圈定范围，可加笔、减笔；处理前不改成品。')
        drawing.addWidget(self.mask_mode)
        self.advanced_button, advanced = menu_button('进阶操作', drawing)
        for name, entries in [
            ('图层与文字', [('图层面板', self.layer_panel), ('编辑文字层', self.edit_text_layer), ('删除文字层', self.delete_text_layer)]),
            ('修补与检查', [('重跑局部修复', self.rerun_repair), ('局部复核检查', self.check_local_edit), ('独立重组背景/字形', self.rebase_pair), ('连续图章', self.clone_session)]),
        ]:
            sub = advanced.addMenu(name)
            for text, fn in entries:
                sub.addAction(text, fn)
        self.base = QComboBox()
        for text, val in [('Direct 底图','direct'),('挖孔底图','hole'),('日文母版起步（仅待审）','target')]:
            self.base.addItem(text, val)
        self.base.setAccessibleName('当前复核底图')
        self.base.setToolTip('更换整页起步底图，不是选择局部贴片。')
        self.base.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        self.base.setMinimumContentsLength(7)
        drawing.addWidget(self.base)

        self.mask_controls = QWidget()
        maskbar = QHBoxLayout(self.mask_controls)
        maskbar.setContentsMargins(0, 0, 0, 0)
        self.mask_sub = QCheckBox('减笔 / 橡皮')
        maskbar.addWidget(self.mask_sub)
        button('清空蒙版', self.clear_mask, maskbar)
        button('字形吸附', self.smart_select, maskbar)
        button('处理蒙版', self.apply_composed_mask, maskbar)
        maskbar.addWidget(QLabel('当前成品上加笔；蓝色为临时选区。'), 1)
        root.addWidget(self.mask_controls)
        self.mask_controls.hide()
        self.mask_mode.toggled.connect(self._toggle_mask_controls)

        split = QSplitter()
        split.setChildrenCollapsible(False)
        root.addWidget(split, 1)
        left = QWidget()
        lv = QVBoxLayout(left)
        lv.setContentsMargins(0, 0, 4, 0)
        lv.setSpacing(3)
        self.pending = QCheckBox('仅显示未确认页')
        self.pending.setChecked(True)
        lv.addWidget(self.pending)
        self.pages = QListWidget()
        self.pages.setMinimumHeight(52)
        lv.addWidget(self.pages, 2)
        lv.addWidget(QLabel('本页问题'))
        self.issues = QListWidget()
        self.issues.setMinimumHeight(55)
        lv.addWidget(self.issues, 3)
        self.evidence = QLabel()
        self.evidence.setWordWrap(True)
        lv.addWidget(self.evidence)
        self.outline_review_button = button('当前问题 · 联合描边补漏', self.outline_review_region, lv)
        button('标记当前问题已检查', self.check_issue, lv)
        classify = line(lv)
        button('同文／标点，保留现状', lambda: self.mark_issue('keep_same_text'), classify)
        button('标记待修（不确认）', lambda: self.mark_issue('defer'), classify)
        self.approve_button=button('确认整页并下一页', self.approve, lv, 'Ctrl/Cmd+Enter：整页目检、逐项确认后使用。')
        button('下一未确认页', self.next_page, lv)
        split.addWidget(left)

        views = QWidget()
        right = QVBoxLayout(views)
        right.setContentsMargins(0, 0, 0, 0)
        right.setSpacing(3)
        nav = line(right)
        button('整页', lambda: self.focus(None), nav)
        button('适合问题框', self.focus_selected, nav)
        button('缩小 −', lambda: self.zoom_all(self.views['current'].zoom_factor*.8), nav)
        button('放大 +', lambda: self.zoom_all(self.views['current'].zoom_factor*1.25), nav)
        self.pan_toggle = QCheckBox('拖动画布')
        self.pan_toggle.setToolTip('勾选后用左键同步拖动；中键也能切换。松开画笔前请勿切换模式。')
        self.pan_toggle.toggled.connect(self.sync_pan_mode)
        nav.addWidget(self.pan_toggle)
        nav.addStretch()
        self.view_mode = QComboBox()
        for title,mode in [('四图对照','all'),('成品＋另一模式 F4','hole'),('成品＋中文','source'),('成品＋日文','target'),('只看成品','current')]:
            self.view_mode.addItem(title,mode)
        self.view_mode.setAccessibleName('画布布局')
        self.view_mode.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        self.view_mode.setMinimumContentsLength(5)
        self.view_mode.setSizePolicy(QSizePolicy.Policy.Preferred,QSizePolicy.Policy.Fixed)
        self.view_mode.setToolTip('F4 一键比较当前成品与另一自动模式，再按返回原布局。不改底图，不写入草稿。')
        self._last_comparison_layout='all'
        self._compare_shortcut=QShortcut(QKeySequence('F4'),self)
        self._compare_shortcut.activated.connect(self.toggle_alternate_layout)
        nav.addWidget(self.view_mode)
        grid = QGridLayout()
        grid.setContentsMargins(0, 0, 0, 0)
        grid.setSpacing(4)
        right.addLayout(grid, 1)
        self.views = {}
        self.view_labels = {}
        self.view_panels = {}
        self.view_grid = grid
        for i,(role,label) in enumerate([('current','当前复核成品（在此框选或涂抹）'),('source','配准中文参考'),('target','日文高清原图'),('hole','另一模式参考（随底图切换）')]):
            panel=QWidget();self.view_panels[role]=panel;p=QVBoxLayout(panel);p.setContentsMargins(0,0,0,0);self.view_labels[role]=QLabel(label);self.view_labels[role].setSizePolicy(QSizePolicy.Policy.Ignored,QSizePolicy.Policy.Preferred);p.addWidget(self.view_labels[role]);v=Canvas(role=='current');p.addWidget(v,1);self.views[role]=v;v.zoom_requested.connect(self.zoom_all);v.pan_requested.connect(self.pan_all);v.pan_mode_changed.connect(self.sync_pan_mode);v.sampled.connect(lambda p,r=role:self.sample_point(r,p));grid.addWidget(panel,i//2,i%2)
        self.view_mode.currentIndexChanged.connect(self.arrange_canvases)
        split.addWidget(views);split.setSizes([290,1100]);self.status=QLabel();self.status.setWordWrap(True);root.addWidget(self.status)
        self.pages.currentItemChanged.connect(self.page_selected);self.issues.currentRowChanged.connect(self.issue_selected);self.pending.toggled.connect(self._filter_pages);self.base.currentIndexChanged.connect(self.change_base)
        self.tool.currentIndexChanged.connect(lambda:setattr(self.views['current'],'tool',self.tool.currentData()));self.radius.valueChanged.connect(lambda n:setattr(self.views['current'],'radius',n));self.views['current'].drawn.connect(self.apply_action)
        self.shortcuts=[QShortcut(QKeySequence(k),self) for k in ['Ctrl+Z','Ctrl+Shift+Z','Ctrl+Return']]
        self.shortcuts[0].activated.connect(self.undo.click);self.shortcuts[1].activated.connect(self.redo.click);self.shortcuts[2].activated.connect(self.approve)
        self.next_issue_shortcut=QShortcut(QKeySequence('F8'),self);self.next_issue_shortcut.activated.connect(self.next_unresolved)
        self.help_shortcut = QShortcut(QKeySequence('F1'), self)
        self.help_shortcut.activated.connect(self.show_guide)
        self.preview_shortcut = QShortcut(QKeySequence('F6'), self)
        self.preview_shortcut.activated.connect(self.preview_button.click)
        self.apply_shortcut = QShortcut(QKeySequence('F7'), self)
        self.apply_shortcut.activated.connect(self._apply_preview_only)
        self.fill_pages()

    def _step_bar(self):
        if not self.current:
            self.step_progress.setText('未选页')
            self.step_hint.setText('请选择复核页')
            self.raw_compare_button.setEnabled(False)
            self.apply_next_button.setEnabled(False)
            return
        i=self.issues.currentRow()
        entry=self.book.entry()
        region=self.book.pages[self.current]['regions'][i] if i>=0 else {}
        zoom=self.views['current'].zoom_factor
        self.step_progress.setText(f'页 {self.pages.currentRow()+1}/{self.pages.count()}  ·  问题 {i+1}/{self.issues.count()}  ·  {zoom:.2f}×')
        pair=self._usable('direct') and self._usable('hole')
        self.raw_compare_button.setEnabled(pair)
        self.raw_compare_button.setToolTip('两种自动输出，只读对照，不含人工修改。' if pair else '缺少可用的 Direct 或挖孔结果，不能对照。')
        preview=i>=0 and self.preview_index==i and bool(region.get('suggested_alpha'))
        self.apply_next_button.setEnabled(preview and self.apply_button.isEnabled() and not self.mask_strokes)
        if self.mask_strokes:
            tip=f'临时蒙版 {len(self.mask_strokes)} 笔：处理或清空后再切换'
        elif not self._page_editable():tip='只读：请先校正配对'
        elif preview:tip='预览未保存：F7 应用 · Esc 取消 · F9 应用并跳转'
        elif i<0:tip='整页目检，或 F8 查找下一处'
        elif i in entry['checked']:tip='本处已查 · F8 下一处'
        elif any(a.get('kind')=='suggested_mask' and a.get('region')==i for a in entry['actions'][:entry['cursor']]):
            tip='已应用，仍需目检 · 确认后标记已检查'
        elif self.preview_button.isEnabled():tip='F6 预览建议 · F8 下一处'
        else:tip='无可用建议：在当前成品圈选修补范围'
        self.step_hint.setText(tip)
        self.step_hint.setToolTip(tip)

    def apply_next(self):
        if not self.current or self.mask_strokes or self.preview_index is None or self.preview_index!=self.issues.currentRow() or not self.apply_next_button.isEnabled():
            self.status.setText('F9 只应用已预览的建议。请先处理临时蒙版并按 F6 预览。')
            return
        page=self.current
        idx=self.preview_index
        cursor=self.book.entry()['cursor']
        self.apply_region()
        if self.current!=page or self.preview_index is not None or self.book.entry()['cursor']!=cursor+1:
            return
        self.next_unresolved()
        if not self.current:return
        result='仅余当前待查项' if (page,idx)==(self.current,self.issues.currentRow()) else '已跳至下一处'
        self.status.setText(f'{page} 问题 {idx+1} 已应用，未标记已查，未批准整页。{result}。')

    def compare_raw(self):
        """Use aligned, bounded native-resolution crops without changing editor state."""
        if not self.current or not all(self._usable(role) for role in ('direct','hole')):
            self.status.setText('缺少可用的 Direct 或挖孔结果，不能对照。未修改成品。')
            return
        i=self.issues.currentRow()
        h,w=self.book.valid.shape
        box=self.book.pages[self.current]['regions'][i]['box'] if i>=0 else None
        if box:
            x,y,u,v=box
            cx,cy=(x+u)//2,(y+v)//2
            rw,rh=min(w,1536,max(192,u-x+96)),min(h,1536,max(192,v-y+96))
        else:
            current=self.views['current']
            center=current.mapToScene(current.viewport().rect().center())
            cx,cy=int(center.x()),int(center.y())
            rw,rh=min(w,1536),min(h,1536)
        x=max(0,min(cx-rw//2,w-rw));y=max(0,min(cy-rh//2,h-rh))
        dialog=QDialog(self)
        dialog.setObjectName('rawComparison')
        dialog.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
        dialog.setWindowTitle('自动结果对照 · 只读')
        area=self.screen().availableGeometry()
        dialog.resize(min(1100,area.width()-36),min(760,area.height()-64))
        layout=QVBoxLayout(dialog)
        layout.addWidget(QLabel(f'只读局部对照 · ({x}, {y})  {rw} × {rh} · 不含人工修改 · Ctrl + 滚轮缩放，中键切换拖动，Esc 返回'))
        row=QHBoxLayout();layout.addLayout(row,1)
        pair=[]
        for role,name in (('direct','Direct'),('hole','挖孔')):
            col=QVBoxLayout();row.addLayout(col,1)
            col.addWidget(QLabel(name))
            panel=Canvas(False);panel.setObjectName('raw_'+role)
            panel.display(self.book.images[role][y:y+rh,x:x+rw]);panel.locate()
            pair.append(panel);col.addWidget(panel,1)
        for panel in pair:
            for peer in pair:
                panel.zoom_requested.connect(peer.set_zoom)
                panel.pan_requested.connect(peer.centerOn)
                panel.pan_mode_changed.connect(peer.set_pan_mode)
        back=QPushButton('返回复核  Esc')
        back.clicked.connect(dialog.reject);layout.addWidget(back)
        dialog.finished.connect(self._return_from_compare)
        self._raw_dialog=dialog
        dialog.open()

    def _return_from_compare(self,*_):
        if self.isVisible():
            self.activateWindow()
            self.views['current'].setFocus(Qt.FocusReason.OtherFocusReason)

    def toggle_alternate_layout(self):
        mode=self.view_mode.currentData()
        self.view_mode.setCurrentIndex(self.view_mode.findData(self._last_comparison_layout if mode=='hole' else 'hole'))

    def arrange_canvases(self, _index=None):
        mode=self.view_mode.currentData()
        if mode!='hole':self._last_comparison_layout=mode
        view=self.views['current']
        center=view.mapToScene(view.viewport().rect().center()) if self.current else None
        roles=('current','source','target','hole') if mode=='all' else (('current',) if mode=='current' else ('current',mode))
        for role,panel in self.view_panels.items():
            self.view_grid.removeWidget(panel)
            panel.setVisible(role in roles)
        for i,role in enumerate(roles):
            self.view_grid.addWidget(self.view_panels[role],i//2,i%2)
        self.view_grid.setRowStretch(1,1 if mode=='all' else 0)
        self.view_grid.setColumnStretch(1,0 if mode=='current' else 1)
        self.view_grid.setRowStretch(0,1);self.view_grid.setColumnStretch(0,1)
        self.view_grid.activate()
        if center is not None:self.pan_all(center)

    def _apply_preview_only(self):
        if self.preview_index is not None and self.preview_index == self.issues.currentRow():
            self.apply_button.click()
        else:
            self.status.setText('F7 仅提交已预览的建议；先选中问题，按 F6 预览。未修改成品。')

    def _toggle_mask_controls(self, enabled):
        if not enabled and self.mask_strokes:
            self.mask_mode.blockSignals(True)
            self.mask_mode.setChecked(True)
            self.mask_mode.blockSignals(False)
            self.status.setText('临时蒙版仍保留。请先处理或清空，再关闭多笔蒙版。')
            return
        self.mask_controls.setVisible(enabled)
        if not enabled:
            self.mask_sub.setChecked(False)

    def focus_selected(self):
        i = self.issues.currentRow()
        self.focus(self.book.pages[self.current]['regions'][i]['box'] if self.current and i >= 0 else None)

    def closeEvent(self,event):
        if self.mask_strokes or self.preview_index is not None:
            self.status.setText('窗口未关闭：请先提交或清空临时蒙版，或结束预览。')
            event.ignore();return
        super().closeEvent(event)

    def keyPressEvent(self, event):
        if event.key() == Qt.Key.Key_Escape and self.preview_index is not None:
            self.cancel_preview()
            event.accept()
            return
        if event.key() == Qt.Key.Key_Escape and self.mask_strokes:
            self.status.setText('仍有临时蒙版。请处理或清空蒙版后退出。')
            event.accept()
            return
        super().keyPressEvent(event)

    def show_guide(self):
        guide = getattr(self, '_guide', None)
        if guide is None:
            guide = self._guide = QDialog(self)
            guide.setWindowTitle('复核操作指南')
            layout = QVBoxLayout(guide)
            text = QTextBrowser()
            text.setHtml('<h3>先比较，再修改</h3><p>左上是可编辑的当前成品；其余三个画布只作对照。'
                         '选中左侧问题，比较中文参考、日文母版与当前结果。<b>按 F4</b> 单独并排比较当前成品与另一模式，再按返回；不切换底图、不修改成品。</p>'
                         '<p><b>有修复建议：</b>F5 只读对比原始 Direct 与挖孔局部，F6 预览，F7 应用，F9 应用并下一处，Esc 取消。应用不等于标记已查或整页批准。'
                         '<br><b>没有建议：</b>选择修补工具和形状，只在当前成品上圈出要改的位置。'
                         '需要精确边界时，打开多笔蒙版，再用减笔或字形吸附。</p>'
                         '<p><b>导航：</b>F8 下一待修 / 未查；Ctrl+滚轮四图同步缩放；中键或“拖动画布”切换平移。'
                         '<br><b>取样：</b>Alt+点击参考图，再在当前成品选修补位置。'
                         '<br><b>撤销 / 重做：</b>Ctrl/Cmd+Z、Ctrl/Cmd+Shift+Z。'
                         '<br><b>完成：</b>标记本项处理结果，整页目检后再按 Ctrl/Cmd+Enter 确认。</p>'
                         '<p><b>导出：</b>待审稿与已确认页分开导出；原文件不被覆盖。</p>')
            layout.addWidget(text)
            close = QPushButton('关闭指南')
            close.clicked.connect(guide.hide)
            layout.addWidget(close)
            geom = self.screen().availableGeometry()
            guide.resize(min(510, geom.width()-30), min(410, geom.height()-50))
        guide.show()
        guide.raise_()
        guide.activateWindow()

    def export_direct_exclusion(self):
        if not self.current or self.preview_index is not None:return
        try:
            e=self.book.entry();active=e['actions'][:e['cursor']]
            has=any((a.get('hole_recipe') or {}).get('source_exclusion') for a in active)
            message=('确认本页所有已保存的 SOURCE 排除蒙版及保留字形均已检查？白底安全门禁可能拒绝导出。' if has else '本页无已保存 SOURCE 排除操作。是否确认本页不需要 SOURCE 排除？')
            if QMessageBox.question(self,'确认 Direct 前置排除',message)!=QMessageBox.StandardButton.Yes:return
            folder=QFileDialog.getExistingDirectory(self,'选择 Direct 排除清单目录')
            if not folder:return
            from .approved_source_exclusion import export_review_approval
            p=export_review_approval(self.book,folder,confirm_no_exclusion=not has)
            self.status.setText('已导出排除清单：'+str(p)+'；需在 Direct 工作台选择该目录。未执行替换。')
        except Exception as exc:self.error(exc)
    def zoom_all(self,factor):
        for v in self.views.values():v.set_zoom(factor)
        self._step_bar()
        self.pan_all(self.views['current'].mapToScene(self.views['current'].viewport().rect().center()))
    def sync_pan_mode(self,enabled):
        self.pan_toggle.blockSignals(True)
        self.pan_toggle.setChecked(enabled)
        self.pan_toggle.blockSignals(False)
        for view in self.views.values():view.set_pan_mode(enabled)
    def pan_all(self,center):
        for v in self.views.values():v.centerOn(center)
    def cancel_preview(self):
        if self.current and self.preview_index is not None:
            self.preview_index=None;self.views['current'].display(self._saved_pixels);self.update_status()
    def error(self,e):QMessageBox.critical(self,'复核操作失败',str(e))
    def _filter_pages(self, enabled):
        if self.mask_strokes or self.preview_index is not None:
            self.pending.blockSignals(True);self.pending.setChecked(not enabled);self.pending.blockSignals(False)
            self.status.setText('当前草稿仍保留。先处理临时蒙版或结束预览，再筛选页面。')
            return
        self.fill_pages()

    def _step_history(self, direction):
        if self.mask_strokes or self.preview_index is not None:
            self.status.setText('未更改历史。请先处理或清空临时蒙版、结束预览。');return
        self.change(lambda: self.book.step(direction))

    def fill_pages(self):
        old=self.current;self.pages.blockSignals(True);self.pages.clear()
        # Highest residual counts first, then page order. No hidden approval.
        ordered=sorted(self.book.pages.values(),key=lambda p:(-p.get('priority',0),p['id']))
        for p in ordered:
            e=self.book.entry(p['id']);
            if self.pending.isChecked() and self.book.is_approved(p['id']):continue
            item=QListWidgetItem(f"{'✓' if self.book.is_approved(p['id']) else '○'} {p['name']}  · {len(p['regions'])} 项");item.setData(Qt.ItemDataRole.UserRole,p['id']);self.pages.addItem(item)
        self.pages.blockSignals(False)
        for i in range(self.pages.count()):
            if self.pages.item(i).data(Qt.ItemDataRole.UserRole)==old:self.pages.setCurrentRow(i);return
        if self.pages.count():self.pages.setCurrentRow(0)
        else:
            self._clear_page("没有待确认页面。可取消仅显示未确认页，或导出已确认页。")
    def _clear_page(self,message):
        self.current=None;self._saved_pixels=None;self.preview_index=None;self.mask_strokes=[];self._draft_alpha=None;self.sample=None
        self.book.page_id=None;self.book.images={};self.book.valid=None
        self.issues.clear();self.evidence.clear()
        for view in self.views.values():
            view.set_pan_mode(False);view.preview_mask();view.highlight()
            view.image.setPixmap(QPixmap());view.focus=None;view.setSceneRect(QRectF());view.editable=False
        self.undo.setEnabled(False);self.redo.setEnabled(False);self.cancel_button.setEnabled(False)
        self.apply_button.setEnabled(False);self.preview_button.setEnabled(False);self.next_issue_button.setEnabled(False)
        self.sync_pan_mode(False)
        self.mode_notice.hide();self.mode_notice.clear()
        self.view_labels['current'].setText('当前复核成品（没有可编辑页面）')
        self._step_bar()
        self.status.setText(message)

    def next_unresolved(self):
        """Follow visible page order and original issue indices; navigation never writes."""
        if self.preview_index is not None or self.mask_strokes:
            self.status.setText('请先应用或取消预览、处理或清空临时蒙版，再切换问题。');return
        start=self.pages.currentRow()
        if start<0:return
        # Only visit page metadata until the first unchecked/deferred issue is found.
        original=self.current; current_index=self.issues.currentRow()
        for offset in range(self.pages.count()+1):
            row=(start+offset)%self.pages.count();pid=self.pages.item(row).data(Qt.ItemDataRole.UserRole)
            n=len(self.book.pages[pid]['regions']);e=self.book.entry(pid);checked=set(e['checked'])
            begin=current_index+1 if offset==0 and pid==original else 0
            stop=current_index+1 if offset==self.pages.count() and pid==original else n
            for idx in range(begin,min(n,stop)):
                if idx in checked and e.get('decisions',{}).get(str(idx))!='defer':continue
                if pid!=self.current:self.pages.setCurrentRow(row)
                if self.current==pid:self.issues.setCurrentRow(idx)
                return
        self.status.setText('当前列表没有待修或未查问题。没有问题框的页面仍需整页面检。')

    def show_evidence(self,index):
        if not self.current or self._saved_pixels is None or index<0:
            self.evidence.setText('无选中问题框。仍需整页面检。');return
        region=self.book.pages[self.current]['regions'][index]
        h,w=self._saved_pixels.shape[:2];x,y,u,v=box_clip(region['box'],w,h)
        if u<=x or v<=y:self.evidence.setText('问题框超出画面，请整页复核。');return
        # Count only this box, in strips to avoid a full-page H×W×3 boolean temporary.
        target=self.book.images['target'];n=(v-y)*(u-x)
        changed=sum(np.count_nonzero(np.any(self._saved_pixels[j:min(j+64,v),x:u]!=target[j:min(j+64,v),x:u],axis=2)) for j in range(y,v,64))
        valid=np.count_nonzero(self.book.valid[y:v,x:u])
        self.evidence.setText(f'问题 {index+1} · 已保存成品对比日文母版\n框内改动 {changed:,}/{n:,} 像素 · 中文参考有效覆盖 {valid/n:.0%}。像素差异不等于文字已替换。')
    def page_selected(self,item,_prev=None):
        if not item:return
        if self.mask_strokes:
            self.pages.blockSignals(True)
            try:
                for row in range(self.pages.count()):
                    if self.pages.item(row).data(Qt.ItemDataRole.UserRole)==self.current:
                        self.pages.setCurrentRow(row);break
            finally:self.pages.blockSignals(False)
            self.status.setText('临时蒙版仍保留。请先处理或清空，再切换页面。');return
        try:
            self._active_issue=None
            pid=item.data(Qt.ItemDataRole.UserRole);out=self.book.open(pid);self.current=pid;self._saved_pixels=out;self.preview_index=None;self.mask_strokes=[];self._draft_alpha=None;self.sample=None
            self.base.blockSignals(True);self.base.setCurrentIndex(self.base.findData(self.book.entry()['base']));self.base.blockSignals(False)
            self._refresh_alternate_image()
            for k,v in self.views.items():
                if k!='hole':
                    v.display(out if k=='current' else self.book.images[k])
                v.preview_mask();v.highlight();v.locate()
            for role in ('target','direct','hole'):
                permitted=role in self.book._allowed_bases() and self._usable(role)
                opt=self.base.model().item(self.base.findData(role))
                opt.setEnabled(permitted)
                if role in ('direct','hole'):opt.setToolTip(self.book.mode_status(role)['reason'])
            for role in ('hole','direct'):
                permitted=self._usable(role)
                opt=self.role.model().item(self.role.findData(role));opt.setEnabled(permitted)
                opt.setToolTip(self.book.mode_status(role)['reason'])
                if not permitted and self.role.currentData()==role:self.role.setCurrentIndex(0)
            self.issues.blockSignals(True);self.issues.clear();self.issues.blockSignals(False)
            self.fill_issues()
            if self.issues.count():self.issues.setCurrentRow(0)
            else:self.focus(None);self.show_evidence(-1);self.update_status()
        except Exception as e:self._clear_page('本页未能加载，无法编辑。请选择其他页或修复文件后重试。');self.error(e)
    def fill_issues(self):
        if not self.current:return
        old=self.issues.currentRow();e=self.book.entry();self.issues.blockSignals(True);self.issues.clear()
        for i,r in enumerate(self.book.pages[self.current]['regions']):
            decision=e.get('decisions',{}).get(str(i));prefix={'keep_same_text':'同文','accept_current':'已确认','defer':'待修'}.get(decision,'✓' if i in e['checked'] else '○');self.issues.addItem(f'{prefix} {i+1:02d} {r["label"]}')
        self.issues.setCurrentRow(min(old,self.issues.count()-1));self.issues.blockSignals(False)
    def issue_selected(self,i):
        if self.mask_strokes:
            active=getattr(self,'_active_issue',None)
            self.issues.blockSignals(True);self.issues.setCurrentRow(active if active is not None else -1);self.issues.blockSignals(False)
            self.status.setText('临时蒙版仍保留。请先处理或清空，再切换问题。');return
        self._active_issue=i
        was_preview=self.preview_index is not None;self.clear_mask();self.preview_index=None
        if was_preview and self.current:self.views['current'].display(self._saved_pixels)
        self.views['current'].preview_mask()
        if self.current and i>=0:
            r=self.book.pages[self.current]['regions'][i];self.focus(r['box'])
            if r.get('suggested_alpha') and self._usable(r.get('suggested_role')) and r.get('expected_base',self.book.entry()['base'])==self.book.entry()['base']:
                try:self.views['current'].preview_mask(self.book._suggested_alpha({'kind':'suggested_mask','region':i,'role':r['suggested_role']}))
                except Exception as e:self.error(e)
        self.show_evidence(i);self.update_status()
    def focus(self,box):
        if not self.current:return
        h,w=self.book.valid.shape;region=None
        if box:
            x0,y0,x1,y1=box;pad=max(24,int(max(x1-x0,y1-y0)*.25));region=box_clip([x0-pad,y0-pad,x1+pad,y1+pad],w,h)
        if not box and not self.mask_strokes:self.views['current'].preview_mask()
        for v in self.views.values():v.highlight(box);v.locate(region)
        self._step_bar()
    def update_status(self):
        if not self.current:return
        i=self.issues.currentRow()
        r=self.book.pages[self.current]['regions'][i] if i>=0 else {}
        previewing=self.preview_index is not None
        has_suggestion=bool(r.get('suggested_alpha'))
        compatible=r.get('expected_base',self.book.entry()['base'])==self.book.entry()['base'] and self._usable(r.get('suggested_role'))
        self.preview_button.setEnabled(has_suggestion and compatible and not previewing)
        self.apply_button.setEnabled(i>=0 and (self.preview_index==i if has_suggestion else not r.get('manual_only')))
        self.next_issue_button.setEnabled(not previewing)
        e=self.book.entry();p=self.book.pages[self.current];base=e['base']
        editable=self._page_editable()
        for ctl in (self.role,self.tool,self.radius,self.mask_mode,self.advanced_button,self.outline_review_button):
            ctl.setEnabled(editable)
        self.approve_button.setEnabled(editable and base!='target')
        if not editable:
            self.apply_button.setEnabled(False);self.preview_button.setEnabled(False)
        current_title='修复预览 · 未保存' if previewing else ('当前成品 · 可编辑' if editable else '仅供核对 · 不可编辑')
        self.view_labels['current'].setText(f"{current_title}：{self._mode_name(base)}")
        other=self.alternate_role()
        self.view_labels['hole'].setText(f"{self._mode_name(other)}自动成品 · 只读对照" if other else "无可用的另一模式 · 不显示候选")
        done=sum(self.book.is_approved(k) for k in self.book.pages)
        self.undo.setEnabled(not previewing and e['cursor']>0);self.redo.setEnabled(not previewing and e['cursor']<len(e['actions']));self.cancel_button.setEnabled(previewing);self.views['current'].editable=editable and not previewing
        notices=[]
        for role in ('direct','hole'):
            st=self.book.mode_status(role)
            if st['rejected']:
                why=st.get('reason') or 'rejected_by_mode'
                explanation={'rejected_page_pair_verification':'未通过同页配对核验', 'page_pair_verification_failed':'未通过同页配对核验','rejected_by_mode':'该模式拒绝输出'}.get(why,why)
                notices.append(f"{self._mode_name(role)}已隔离：{explanation}")
            elif st['available'] and st.get('review_only'):
                notices.append(f"{self._mode_name(role)}仅供人工判断：{st.get('reason') or '自动 QA 需复核'}")
        if not editable:notices.append('本页只读；请先校正配对。')
        notice='；'.join(notices)
        self.mode_notice.setToolTip(notice);self.mode_notice.setText(notice);self.mode_notice.setVisible(bool(notice))
        self._step_bar()
        qa_roles=[base]+[r for r in ('direct','hole') if r!=base and (r in p['files'] or self.book.mode_status(r)['rejected'])]
        qa=' ｜ '.join(self._mode_qa(role) for role in qa_roles)
        self.status.setText(f"{p['name']} · {qa} · 人工 {done}/{len(self.book.pages)} 页 · 修改 {e['cursor']} 步 · 问题已查 {len(e['checked'])}/{len(p['regions'])}。整页仍需目检。")

    @staticmethod
    def _mode_name(role):
        return {'direct':'Direct','hole':'挖孔','target':'日文母版'}.get(role,'参考')

    def _mode_qa(self,role):
        if role=='target':return '日文母版（待审）'
        q=(self.book.pages[self.current].get('qa') or {}).get(role) or {}
        q=q.get('summary',q)
        return f"{self._mode_name(role)} QA {q['errors']} 错 / {q['warnings']} 警告" if 'errors' in q and 'warnings' in q else f"{self._mode_name(role)} QA 未提供"

    def _page_editable(self):
        return self.current is not None and self.book.page_editable()

    def _usable(self,role):
        if role=='source' and not self._page_editable():return False
        if role=='candidate':
            return self._page_editable() and not any(self.book.mode_status(r)['rejected'] for r in ('direct','hole'))

        if role in ('direct','hole'):return bool(self.book.mode_status(role)['available'] and role in self.book.images)
        return role in self.book.images

    def _refresh_alternate_image(self):
        role=self.alternate_role();v=self.views['hole']
        if role:
            v.display(self.book.images[role]);v.setToolTip(f'{self._mode_name(role)}自动成品，只读对照。')
        else:
            # Never present a refused mode, or a grey placeholder copied from it, as a result.
            v.image.setPixmap(QPixmap());v.setSceneRect(self.views['current'].sceneRect());v.setToolTip('本页无可用的另一模式；不会载入未通过同页核验的结果。')

    def change(self,fn):
        if not self.current:return
        try:
            pixels=fn();self.preview_index=None;self._saved_pixels=pixels;self.views['current'].display(pixels)
            self.clear_mask();self.fill_issues();self.show_evidence(self.issues.currentRow());self.update_status()
        except Exception as e:self.error(e)
    def change_base(self):
        if not self.current:return
        old=self.book.entry()['base'];requested=self.base.currentData()
        if old==requested:return
        if self.mask_strokes or self.preview_index is not None or not self._usable(requested):
            self.base.blockSignals(True);self.base.setCurrentIndex(self.base.findData(old));self.base.blockSignals(False)
            if self.mask_strokes:self.status.setText('临时蒙版保留，未切底图。可按 F4 比较两图；先处理或清空蒙版后再换底图。')
            elif self.preview_index is not None:self.status.setText('修复预览保留，未切底图。请先应用或取消预览。')
            else:self.status.setText('此底图不可用，未修改草稿。')
            return
        try:
            pixels=self.book.base(requested);self.sample=None;self.clear_mask();self.preview_index=None;self._saved_pixels=pixels;self.views['current'].display(pixels)
            self._refresh_alternate_image()
            self.fill_issues();self.show_evidence(self.issues.currentRow());self.update_status()
        except Exception as e:
            self.base.blockSignals(True);self.base.setCurrentIndex(self.base.findData(self.book.entry()['base']));self.base.blockSignals(False);self.error(e)
    def alternate_role(self):
        if not self.current:return None
        base=self.book.entry()['base']
        options={'hole':('direct',),'direct':('hole',),'target':('direct','hole')}.get(base,())
        return next((r for r in options if self._usable(r)),None)

    def sample_point(self,role,p):
        if not self._page_editable() or self.preview_index is not None:return
        if role=='hole':role=self.alternate_role()
        if role is None or (role in ('direct','hole') and not self._usable(role)):return
        self.sample=(role,p);self.status.setText(f'已取样：{role} ({p[0]}, {p[1]})，请在当前成品选择修复位置。')
    def clear_mask(self):
        self.mask_strokes=[];self._draft_alpha=None
        if hasattr(self,'views') and 'current' in self.views:self.views['current'].preview_mask()
        self._step_bar()
    def smart_select(self):
        if not self.current or self.preview_index is not None:return
        if not self.mask_strokes:
            self.status.setText('先开启多笔蒙版，圈出允许编辑的粗略范围，再点击字形吸附。');return
        try:
            from .manual_raster import selection_mask,bitmap_selection
            from .manual_smart_select_gui import SmartSelectDialog
            authorization=bitmap_selection(selection_mask(self.book.valid.shape,{'kind':'compound','strokes':self.mask_strokes}))
            d=SmartSelectDialog(self.book,authorization,self,sample=self.sample)
            if d.exec()==QDialog.DialogCode.Accepted and d.selection:
                self.mask_strokes=[{'mode':'add','selection':d.selection}]
                self._draft_alpha=selection_mask(self.book.valid.shape,d.selection).astype(np.uint8)*255
                self.views['current'].preview_mask(self._draft_alpha)
                self._step_bar()
                self.status.setText('已采用吸附蒙版。可继续加笔、减笔，选择修复操作后点击处理蒙版；图像尚未修改。')
        except Exception as e:self.error(e)
    def apply_composed_mask(self):
        if self.preview_index is not None or not self.mask_strokes or not self.current:return
        from .manual_raster import selection_mask,bitmap_selection
        try:
            mask=selection_mask(self.book.valid.shape,{'kind':'compound','strokes':self.mask_strokes})
            selection=bitmap_selection(mask)
            donor=self.role.currentData()
            if donor in ('source','target','direct','hole'):
                # Use the existing lossless native-pixel patch codec; never expand the
                # drawn mask to its bounding box. The donor is the one displayed in the picker.
                from .manual_raster import make_action,apply_action
                if not self._usable(donor):
                    raise ValueError('当前页没有该参考图。')
                before=self._saved_pixels
                act=make_action(before,selection,'overlay',source=self.book.images[donor],
                                source_valid=self.book.valid if donor=='source' else None,
                                source_role=donor)
                after=apply_action(before,act)
                count=int(np.count_nonzero(np.any(after[mask]!=before[mask],axis=1)))
                if not count:
                    self.status.setText('范围内的像素与所选参考相同。没有写入，临时蒙版仍保留。');return
                self.views['current'].preview_mask()
                self.views['current'].display(after)
                try:
                    accepted=QMessageBox.question(self,'应用多笔蒙版？',
                        f'{self.role.currentText()}：将改动选区内 {count:,} 像素。取消可继续调整蒙版。',
                        QMessageBox.StandardButton.Yes|QMessageBox.StandardButton.No,
                        QMessageBox.StandardButton.No)==QMessageBox.StandardButton.Yes
                finally:
                    self.views['current'].display(before)
                    self.views['current'].preview_mask(mask.astype(np.uint8)*255)
                if accepted:self.change(lambda:self.book.edit(act))
            else:
                self._apply_raster(selection)
        except ValueError as e:self.status.setText(str(e))
    def _apply_raster(self,selection):
        op=self.role.currentData()
        if op=='dark_rim':
            try:
                from .manual_dark_rim_gui import DarkRimDialog
                d=DarkRimDialog(self.book.render(),selection,self)
                if d.exec()==QDialog.DialogCode.Accepted and d.action:self.change(lambda:self.book.edit(d.action))
            except Exception as e:self.error(e)
            return
        if op=='spot_repair':
            try:
                from .manual_spot_repair_gui import SpotRepairDialog
                d=SpotRepairDialog(self.book,selection,self)
                if d.exec()==QDialog.DialogCode.Accepted and d.action:self.change(lambda:self.book.edit(d.action));self.clear_mask()
            except Exception as e:self.error(e)
            return
        if op=='target_paper':
            try:
                from .manual_target_paper import propose_target_paper
                from .manual_raster import bitmap_selection, apply_action
                path,_=QFileDialog.getOpenFileName(self,'选择已确认中文字形保护蒙版（TARGET 原尺寸二值 PNG）','','PNG (*.png)')
                if not path:return
                mask=cv2.imread(path,cv2.IMREAD_GRAYSCALE)
                if mask is None or mask.shape!=self.book.valid.shape or not np.isin(mask,[0,255]).all() or not mask.any():raise ValueError('保护蒙版必须是 TARGET 原尺寸非空二值 PNG')
                before=self.book.render();action,diag=propose_target_paper(before,self.book.images['target'],selection,bitmap_selection(mask>0))
                if action is None:self.status.setText('没有安全可修白底残片；其他区域保留待审。');return
                self.views['current'].display(apply_action(before,action))
                try:yes=QMessageBox.question(self,'母版白底残片预览',f"实际写入 {diag['written_pixels']} 像素；未处理候选 {diag['pending_pixels']} 像素。仅复制原母版白底，不代表整页验收。确认保存？")==QMessageBox.StandardButton.Yes
                finally:self.views['current'].display(before)
                if yes:self.change(lambda:self.book.edit(action));self.clear_mask()
            except Exception as e:self.error(e)
            return
        if op=='cross_tone':
            try:
                from .manual_cross_tone_gui import CrossToneDialog
                d=CrossToneDialog(self.book,selection,self)
                if d.exec()==QDialog.DialogCode.Accepted and d.action:self.change(lambda:self.book.edit(d.action));self.clear_mask()
            except Exception as e:self.error(e)
            return
        if op=='hole_lama':
            try:
                from .manual_hole_lama_gui import HoleLamaDialog
                d=HoleLamaDialog(self.book,selection,self)
                if d.exec()==QDialog.DialogCode.Accepted and d.action:self.change(lambda:self.book.edit(d.action));self.clear_mask()
            except Exception as e:self.error(e)
            return
        if op=='glyph_polar':
            try:
                from .manual_glyph_polar_gui import GlyphPolarDialog
                d=GlyphPolarDialog(self.book,selection,self)
                if d.exec()==QDialog.DialogCode.Accepted and d.action:self.change(lambda:self.book.edit(d.action));self.clear_mask()
            except Exception as e:self.error(e)
            return
        if op=='compare':
            try:
                from .manual_compare_gui import CompareDialog
                d=CompareDialog(self.book,selection,self)
                if d.exec()==QDialog.DialogCode.Accepted and d.action:self.change(lambda:self.book.edit(d.action));self.clear_mask()
            except Exception as e:self.error(e)
            return
        if op=='source_ink':
            try:
                from .manual_ink_gui import InkDialog
                d=InkDialog(self.book,selection,self)
                if d.exec()==QDialog.DialogCode.Accepted and d.action:self.change(lambda:self.book.edit(d.action));self.clear_mask()
            except Exception as e:self.error(e)
            return
        if op not in ('telea','ns','clone','paint','overlay','lama','texture','exemplar'):self.status.setText('请选择局部修复、图章、涂色或透明贴片工具。');return
        try:
            from .manual_raster_gui import RasterDialog
            d=RasterDialog(self.book,selection,op,self,sample=self.sample)
            if d.exec()==QDialog.DialogCode.Accepted and d.action:
                self.change(lambda:self.book.edit(d.action));self.clear_mask()
        except Exception as e:self.error(e)
    def clone_session(self):
        if not self.current or self.preview_index is not None:return
        try:
            from .manual_clone_session_gui import CloneSessionDialog
            d=CloneSessionDialog(self.book,self)
            if d.exec()==QDialog.DialogCode.Accepted and d.action:self.change(lambda:self.book.edit(d.action))
        except Exception as e:self.error(e)
    def layer_panel(self):
        if not self.current:return
        try:
            from .manual_layer_panel import LayerPanel
            d=LayerPanel(self.book,self)
            if d.exec()==QDialog.DialogCode.Accepted and d.index is not None:
                a=self.book.entry()["actions"][d.index];m=self.book._action_mask(a);ys,xs=np.where(m)
                if len(xs):self.focus([int(xs.min()),int(ys.min()),int(xs.max()+1),int(ys.max()+1)])
        except Exception as e:self.error(e)
    def edit_text_layer(self):
        if not self.current or self.preview_index is not None:return
        try:
            from .manual_layer_revision import visible_layers,revision_context,revise_text
            from .manual_outline_gui import OutlineDialog
            layers=visible_layers(self.book)
            if not layers:self.status.setText('本页没有 R9 可编辑文字层。');return
            names=[f"{i+1:02d} · {a['text'][:35]}" for i,a in layers]
            choice,ok=QInputDialog.getItem(self,'编辑文字层','选择文字图层',names,0,False)
            if not ok:return
            index,a=layers[names.index(choice)];original,_=revision_context(self.book,index)
            d=OutlineDialog(original,a['box'],self,style=a['editable_layer']['style'])
            if d.exec()==QDialog.DialogCode.Accepted and d.action:self.change(lambda:revise_text(self.book,index,d.action))
        except Exception as e:self.error(e)
    def delete_text_layer(self):
        if not self.current or self.preview_index is not None:return
        try:
            from .manual_layer_revision import visible_layers,delete_text
            layers=visible_layers(self.book)
            if not layers:self.status.setText('本页没有独立文字层。');return
            names=[f"{i+1:02d} · {a['text'][:35]}" for i,a in layers]
            choice,ok=QInputDialog.getItem(self,'删除独立文字层','只移除字形并恢复此层的清字背景，可撤销。',names,0,False)
            if ok:self.change(lambda:delete_text(self.book,layers[names.index(choice)][0]))
        except Exception as e:self.error(e)
    def rerun_repair(self):
        if not self.current or self.preview_index is not None:return
        try:
            from .manual_layer_revision import visible_repairs,repair_context,revise_repair
            from .manual_raster_gui import RasterDialog
            repairs=visible_repairs(self.book)
            if not repairs:self.status.setText('本页没有可重跑的 R9 修复。');return
            names=[f"{i+1:02d} · {a['operation']} · {a['box']}" for i,a in repairs]
            choice,ok=QInputDialog.getItem(self,'重跑局部修复','选择原蒙版',names,len(names)-1,False)
            if not ok:return
            index,a=repairs[names.index(choice)];original,_=repair_context(self.book,index)
            if 'manual_rim' in a:
                from .manual_dark_rim_gui import DarkRimDialog
                rim=a['manual_rim'];d=DarkRimDialog(original,rim['scope'],self,revision=a)
                if d.exec()==QDialog.DialogCode.Accepted and d.action:self.change(lambda:revise_repair(self.book,index,d.action))
                return
            ops=['telea','ns','clone','paint','overlay','lama','texture','exemplar'];labels=['Telea 清字','NS 清字','仿制图章','涂色','透明贴片','LaMa Manga AI','参考纹理匹配','高清母版纹理'];chosen,ok=QInputDialog.getItem(self,'修复方式','重新选择算法',labels,ops.index(a['operation']),False)
            if not ok:return
            d=RasterDialog(self.book,a['selection'],ops[labels.index(chosen)],self,before=original,recipe=a['repair_recipe'])
            if d.exec()==QDialog.DialogCode.Accepted and d.action:self.change(lambda:revise_repair(self.book,index,d.action))
        except Exception as e:self.error(e)
    def rebase_pair(self):
        if not self.current or self.preview_index is not None:return
        try:
            from .manual_pair_revision import pair_indices,context,preview
            from .manual_raster import apply_action
            from .manual_raster_gui import RasterDialog
            from .manual_ink_gui import InkDialog
            ids=pair_indices(self.book)
            if not ids:self.status.setText('需要相邻的背景修复及中文前景迁移记录。');return
            names=[f'{i+1:03d} + {i+2:03d}' for i in ids]
            choice,ok=QInputDialog.getItem(self,'独立图层重组','选择背景及字形记录',names,len(names)-1,False)
            if not ok:return
            i=ids[names.index(choice)];original,bg,ink,_,_=context(self.book,i)
            mode,ok=QInputDialog.getItem(self,'独立图层重组','编辑哪一层？',['重跑背景并保留字形','重新提取中文前景','当前蒙版补笔','当前蒙版减笔','建议清除孤立白框边线','建议清除边框长线（含连通）'],0,False)
            if not ok:return
            if mode=='重跑背景并保留字形':
                ops=['telea','ns','lama','clone','paint','overlay','texture','exemplar'];op,ok=QInputDialog.getItem(self,'背景算法','选择修复方式',ops,ops.index(bg['operation']),False)
                if not ok:return
                d=RasterDialog(self.book,bg['selection'],op,self,before=original,recipe=bg['repair_recipe'])
                if d.exec()!=QDialog.DialogCode.Accepted or not d.action:return
                a=preview(self.book,i,background=d.action)
            elif mode=='重新提取中文前景':
                recipe=ink['ink_transfer_recipe'];d=InkDialog(self.book,recipe['authorization'],self,before=apply_action(original,bg),recipe=recipe)
                if d.exec()!=QDialog.DialogCode.Accepted or not d.action:return
                a=preview(self.book,i,ink=d.action)
            elif mode in ('建议清除孤立白框边线','建议清除边框长线（含连通）'):
                from .manual_ink_transfer import suggest_frame_traces,edit_ink_mask
                base=apply_action(original,bg);connected=mode=='建议清除边框长线（含连通）';selection,diag=suggest_frame_traces(base,ink,max_width=6 if connected else 3,allow_connected=connected)
                new=edit_ink_mask(base,self.book.images['source'],ink,selection,valid=self.book.valid,mode='subtract')
                a=preview(self.book,i,ink=new)
                a['frame_trace_candidate']=diag
            else:
                if not self.mask_strokes:raise ValueError('先开启多笔蒙版并圈出需要补笔或减笔的位置')
                from .manual_ink_transfer import edit_ink_mask
                from .manual_raster import bitmap_selection,selection_mask
                selection=bitmap_selection(selection_mask(self.book.valid.shape,{'kind':'compound','strokes':self.mask_strokes}))
                new=edit_ink_mask(apply_action(original,bg),self.book.images['source'],ink,selection,valid=self.book.valid,mode='add' if mode=='当前蒙版补笔' else 'subtract')
                a=preview(self.book,i,ink=new)
            # Final composite confirmation, distinct from the background-only preview.
            from .manual_pair_preview_gui import PairPreviewDialog
            d=PairPreviewDialog(self.book,a,self)
            if d.exec()==QDialog.DialogCode.Accepted:self.change(lambda:self.book.edit(a));self.clear_mask()
        except Exception as e:self.error(e)
    def check_local_edit(self):
        if not self.current:return
        try:
            from .manual_layer_revision import local_check
            from .manual_raster import bitmap_selection
            e=self.book.entry();n=e['cursor']
            if not n:self.status.setText('没有人工编辑可检查。');return
            before=self.book.render({**e,'cursor':n-1});after=self.book.render();mask=self.book._action_mask(e['actions'][n-1]);report=local_check(before,after,bitmap_selection(mask))
            from .manual_smart_select import residual_proxy
            hint=residual_proxy(before,after,self.book.images['source'],self.book.images['target'],bitmap_selection(mask),valid=self.book.valid)
            self.status.setText(f"末次操作：改动 {report['changed_pixels']} 像素，越界 {report['outside_pixels']}；强黑字疑似缺笔 {hint['before']['source_dark_missing']}→{hint['after']['source_dark_missing']}，疑似残笔 {hint['before']['target_dark_remaining']}→{hint['after']['target_dark_remaining']}。仅供目检，不是 OCR 或批准。")
        except Exception as e:self.error(e)
    def apply_action(self,action):
        if not self._page_editable():return
        if not self.current or self.current!=self.book.page_id or self.preview_index is not None:return
        chosen=self.role.currentData()
        if chosen in ('direct','hole') and not self._usable(chosen):
            self.status.setText('此模式不可作为修补来源；未修改成品。');return
        if self.mask_mode.isChecked():
            if len(self.mask_strokes)>=128:self.status.setText('蒙版最多128笔，请先处理当前蒙版。');return
            from .manual_raster import selection_mask
            try:
                if action['kind'] not in ('rect','brush','polygon','bitmap'):raise ValueError('不支持的蒙版笔画')
                hit=selection_mask(self.book.valid.shape,action)
            except (ValueError,KeyError,TypeError) as exc:
                self.status.setText(f'笔画未添加：{exc}');return
            if self._draft_alpha is None:self._draft_alpha=np.zeros(self.book.valid.shape,np.uint8)
            subtract=self.mask_sub.isChecked()
            self._draft_alpha[hit]=0 if subtract else 255
            self.mask_strokes.append({'mode':'subtract' if subtract else 'add','selection':action})
            self.views['current'].preview_mask(self._draft_alpha)
            self._step_bar()
            self.status.setText(f'临时蒙版 {len(self.mask_strokes)} 笔，尚未修改成品。');return
        if self.role.currentData() in ('telea','ns','clone','paint','overlay','lama','texture','exemplar','compare','source_ink','hole_lama','cross_tone','glyph_polar','target_paper','spot_repair','dark_rim'):
            self._apply_raster(action);return
        if action['kind']=='polygon':self.status.setText('套索用于局部修复、图章、涂色、透明度贴片。');return
        if self.role.currentData()=='outline':
            if action['kind']!='rect':self.status.setText('请框选文字排版区域');return
            try:
                from .manual_outline_gui import OutlineDialog
                d=OutlineDialog(self.book.render(),action['box'],self)
                if d.exec()==QDialog.DialogCode.Accepted and d.action:self.change(lambda:self.book.edit(d.action))
            except Exception as e:self.error(e)
            return
        if self.role.currentData()=='reletter':
            if action['kind']!='rect':self.status.setText('请使用矩形框选完整文字和少量纯色背景。');return
            try:
                from .manual_reletter_gui import ReletterDialog
                d=ReletterDialog(self.book.render(),self.book.images['target'],action['box'],self)
                if d.exec()==QDialog.DialogCode.Accepted and d.action:self.change(lambda:self.book.edit(d.action))
            except Exception as e:self.error(e)
            return
        self.change(lambda:self.book.edit({**action,'role':self.role.currentData()}))
    def outline_review_region(self):
        i=self.issues.currentRow()
        if not self.current or i<0:return
        if self.preview_index is not None or self.mask_strokes:
            self.status.setText('请先取消预览或清空临时蒙版。');return
        try:
            from .manual_hole_lama_gui import HoleLamaDialog
            region=self.book.pages[self.current]['regions'][i]
            if i in self.book.entry()['checked']:
                self.status.setText('此问题已检查。如需重修，请先标记待修。');return
            d=HoleLamaDialog(self.book,{'kind':'rect','box':region['box']},self)
            d.suggest_outline()
            if d.exec()==QDialog.DialogCode.Accepted and d.action:
                self.change(lambda:self.book.edit(d.action))
        except Exception as e:self.error(e)
    def preview_region(self):
        if self.mask_strokes:
            self.status.setText('请先处理或清空临时蒙版，再预览建议。');return
        i=self.issues.currentRow()
        if not self.current or i<0:return
        r=self.book.pages[self.current]['regions'][i]
        if not r.get('suggested_alpha'):
            self.status.setText('此区域没有通过安全筛查的建议，请手动使用画笔；原图未改动。');return
        if not self._usable(r.get('suggested_role')):
            self.status.setText('该建议引用的自动成品不可用，不能预览或应用。');return
        try:
            self.views['current'].display(self.book.preview_suggestion(i));self.preview_index=i;self.views['current'].preview_mask();self.focus(r['box']);self.update_status()
            self.status.setText('仅预览，尚未保存。请比较中日原图，确认后应用建议或重新选择问题。')
        except Exception as e:self.error(e)
    def apply_region(self):
        i=self.issues.currentRow()
        if self.current and i>=0:
            r=self.book.pages[self.current]['regions'][i]
            if r.get('suggested_alpha'):
                if self.preview_index!=i:
                    self.status.setText('请先预览此建议，再确认应用。');return
                self.change(lambda:self.book.edit({'kind':'suggested_mask','region':i,'role':r['suggested_role']}));self.views['current'].preview_mask()
            else:
                if r.get('manual_only'):
                    self.status.setText('此区域需要人工选择实际字形，不支持整框覆盖。');return
                self.apply_action({'kind':'rect','box':r['box']})
    def mark_issue(self,decision):
        if self.preview_index is not None:self.status.setText("请先应用或取消预览，再标记问题。");return
        i=self.issues.currentRow()
        if self.current and i>=0:
            try:self.book.mark_region(i,decision);self.fill_issues();self.update_status()
            except Exception as e:self.error(e)
    def check_issue(self):
        if self.preview_index is not None:self.status.setText("请先应用或取消预览，再标记问题。");return
        i=self.issues.currentRow()
        if self.current and i>=0:
            try:self.book.mark_region(i,'accept_current');self.fill_issues();self.update_status()
            except Exception as e:self.error(e)
    def approve(self):
        if not self._page_editable() or self.book.entry()['base']=='target':
            self.status.setText('本页仅供目检与导出待审稿，不能确认整页。');return
        if self.mask_strokes:self.status.setText('请先处理或清空临时蒙版，再确认整页。');return
        if self.preview_index is not None:self.status.setText("请先应用或取消预览，再确认整页。");return
        e=self.book.entry();p=self.book.pages[self.current]
        if len(e['checked'])<len(p['regions']):
            self.status.setText('仍有未逐项确认的问题，请逐项检查后再确认整页。');return
        try:
            next_id=None
            for step in range(1,self.pages.count()):
                row=(self.pages.currentRow()+step)%self.pages.count();pid=self.pages.item(row).data(Qt.ItemDataRole.UserRole)
                if not self.book.is_approved(pid):next_id=pid;break
            self.book.approve();self.current=next_id if next_id else self.current;self.fill_pages();self.update_status()
        except Exception as e:self.error(e)
    def next_page(self):
        if not self.pages.count():return
        for step in range(1,self.pages.count()+1):
            row=(self.pages.currentRow()+step)%self.pages.count()
            if not self.book.is_approved(self.pages.item(row).data(Qt.ItemDataRole.UserRole)):
                self.pages.setCurrentRow(row);return
        self.status.setText('没有未确认页。')
    def export_draft(self):
        if not self.current:return
        if self.preview_index is not None:self.status.setText("请先应用或取消预览，再导出。");return
        folder=QFileDialog.getExistingDirectory(self,'选择独立的待审稿目录')
        if not folder:return
        try:
            path,_=self.book.export_draft(folder);QMessageBox.information(self,'待审稿导出',f'{path.name} 已保存；未授权出版，原 QA 保留。')
        except Exception as e:self.error(e)
    def export(self):
        folder=QFileDialog.getExistingDirectory(self,'选择新的成品导出目录')
        if not folder:return
        try:
            report=self.book.export(folder);QMessageBox.information(self,'导出完成',f'已导出 {len(report)} 张人工确认页，原始 QA 未修改。')
        except Exception as e:self.error(e)

def main(argv=None):
    args=sys.argv[1:] if argv is None else argv;app=QApplication.instance() or QApplication([sys.argv[0]])
    manifest=args[0] if args else QFileDialog.getOpenFileName(None,'打开人工复核包','', '复核清单 (review_manifest.json)')[0]
    if not manifest:return 0
    dialog=QuickReviewDialog(manifest);dialog.show();return app.exec()
