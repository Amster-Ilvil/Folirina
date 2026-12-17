import logging
import numpy as np
from PySide6.QtCore import Qt
from PySide6.QtGui import QImage,QPixmap,QColor
from PySide6.QtWidgets import QDialog,QVBoxLayout,QHBoxLayout,QLabel,QComboBox,QSpinBox,QPushButton,QColorDialog,QDialogButtonBox,QCheckBox,QMessageBox,QSizePolicy,QWidget,QGridLayout,QScrollArea
from .manual_ink_transfer import ink_transfer
from .manual_smart_select import review_foreground
from .manual_raster import apply_action, selection_mask, bitmap_selection

logger=logging.getLogger(__name__)
from .manual_review_window import ReviewDialog
from .gui_components import StableComboBox as QComboBox, StableSpinBox as QSpinBox

class InkDialog(ReviewDialog):
    def __init__(self,book,authorization,parent=None,*,before=None,recipe=None):
        super().__init__(parent);self.book=book;self.authorization=authorization;self.before=book.render() if before is None else before;self.action=None;self.require_explicit_scope=authorization.get('kind')=='rect' or getattr(book,'require_explicit_ink_scope',False);self._source_strokes=[];self._actual_mask=None;self._guided_mask=None;self.protect_background=None;self.source_exclusion=(recipe or {}).get("source_exclusion");self.ink=QColor('black');self.halo_color=QColor('white');self.resize(800,550);self.setWindowTitle('中文前景迁移 · 只叠加字形')
        root=QVBoxLayout(self);root.addWidget(QLabel('仅在人工选区与真实中文前景（可扩展）交集内叠加字形。请先单独清除旧字；本工具不会清底，也不会自动识别文字。'))
        row=QHBoxLayout();root.addLayout(row);self.polarity=QComboBox();self.polarity.addItem('深色字形','dark');self.polarity.addItem('浅色字形 / 描边','light');row.addWidget(self.polarity)
        self.low=QSpinBox();self.low.setRange(0,255);self.low.setValue(35);self.low.setPrefix('低阈值 ');row.addWidget(self.low);self.high=QSpinBox();self.high.setRange(0,255);self.high.setValue(180 if self.require_explicit_scope else 220);self.high.setPrefix('高阈值 ');row.addWidget(self.high)
        self.opacity=QSpinBox();self.opacity.setRange(1,100);self.opacity.setValue(100);self.opacity.setSuffix('%');row.addWidget(self.opacity);self.halo=QSpinBox();self.halo.setRange(0,12);self.halo.setPrefix('描边 ');row.addWidget(self.halo);self.color=QPushButton('字形颜色');row.addWidget(self.color);self.color.clicked.connect(self.choose_color);self.halo_color_button=QPushButton('描边颜色');row.addWidget(self.halo_color_button);self.halo_color_button.clicked.connect(self.choose_halo_color)
        growrow=QHBoxLayout();root.addLayout(growrow);self.grow=QSpinBox();self.grow.setRange(0,12);self.grow.setPrefix('前景补边 ');self.grow.setSuffix(' px');growrow.addWidget(self.grow);growrow.addWidget(QLabel('模型漏掉笔画时可小幅扩展；注意避免带入邻近画线。'));self.manual=QCheckBox('人工确认：从当前授权选区提取中文字形（无模型前景时使用）');self.manual.setSizePolicy(QSizePolicy.Policy.Maximum,QSizePolicy.Policy.Fixed);self.manual.setEnabled(authorization.get('kind') in ('bitmap','compound','brush','polygon'));self.manual.toggled.connect(self.refresh);exrow=QHBoxLayout();root.addLayout(exrow);exbtn=QPushButton("编辑 SOURCE 排除（水印/非正文）");exrow.addWidget(exbtn);exbtn.clicked.connect(self.edit_exclusion);self.exstatus=QLabel();exrow.addWidget(self.exstatus);from .quick_review_gui import Canvas
        self.views={};panes=QHBoxLayout();root.addLayout(panes,1)
        for key,title in [('source','配准中文 · 在这里圈字' if self.require_explicit_scope else '配准中文 · 参考'),('current','当前待审 · 原样'),('result','候选结果 · 字形迁移')]:
            col=QVBoxLayout();panes.addLayout(col,1);col.addWidget(QLabel(title));c=Canvas(key=='source' and self.require_explicit_scope);self.views[key]=c;col.addWidget(c,1)
        # Show the reference and current pixels even before there is a valid
        # foreground recipe. A missing optional model is not a blank/crashed UI.
        scope=selection_mask(self.before.shape,authorization);ys,xs=np.where(scope)
        h,w=scope.shape;self._reference_box=(max(0,int(xs.min())-24),max(0,int(ys.min())-24),min(w,int(xs.max())+25),min(h,int(ys.max())+25))
        self._source_scope=scope;self._source_mask=np.zeros(scope.shape,bool);self._guided_mask=np.zeros(scope.shape,bool);self._preview_box=None;self.status=QLabel();self.status.setWordWrap(True);root.addWidget(self.status)
        buttons=QDialogButtonBox(QDialogButtonBox.StandardButton.Apply|QDialogButtonBox.StandardButton.Cancel);root.addWidget(buttons);self.apply=buttons.button(QDialogButtonBox.StandardButton.Apply);self.apply.setText('确认应用');self.apply.clicked.connect(self.accept);buttons.rejected.connect(self.reject)
        self.polarity.currentIndexChanged.connect(self.refresh)
        for w in (self.low,self.high,self.opacity,self.halo,self.grow):w.valueChanged.connect(self.refresh)
        if recipe:
            self.polarity.setCurrentIndex(self.polarity.findData(recipe['polarity']))
            self.low.setValue(recipe['low']);self.high.setValue(recipe['high']);self.opacity.setValue(recipe['opacity']);self.halo.setValue(recipe['halo_radius']);self.grow.setValue(recipe.get('support_grow',0));self.manual.setChecked(recipe.get('manual_support',False));b,g,r=recipe['color'];self.ink=QColor(r,g,b);b,g,r=recipe.get('halo_color',(255,255,255));self.halo_color=QColor(r,g,b)
        from .manual_review_window import configure_review_window
        configure_review_window(self,root,[("字形参数",[row]),("补边与排除",[growrow,exrow])],panes)
        # Required fallback is a primary action, not a hidden parameter.
        if not self.require_explicit_scope:
            root.insertWidget(root.indexOf(self.review_splitter),self.manual)
        if self.require_explicit_scope:
            self.manual.setEnabled(True)
            self.manual.setText('人工圈字 · 在配准中文图绘制')
            bar=QHBoxLayout();self.source_tool=QComboBox();self.source_tool.addItem('矩形 · 自动提取','rect');self.source_tool.addItem('套索 · 自动提取','polygon');self.source_tool.addItem('画笔 · 点选补笔','brush');bar.addWidget(self.source_tool)
            self.source_radius=QSpinBox();self.source_radius.setRange(1,32);self.source_radius.setValue(8);self.source_radius.setPrefix('画笔 ');bar.addWidget(self.source_radius)
            self.source_subtract=QCheckBox('减笔');bar.addWidget(self.source_subtract)
            undo=QPushButton('撤销字形选区');undo.clicked.connect(self.undo_source);bar.addWidget(undo)
            clear=QPushButton('清空字形选区');clear.clicked.connect(self.clear_source);bar.addWidget(clear);bar.addStretch()

            self.protect_background=QCheckBox('背景保护 · 自动提取字芯');self.protect_background.setChecked(True);self.protect_background.toggled.connect(self._switch_protection)
            self._stroke_sets = {True: self._source_strokes, False: []}
            self.protect_background.setToolTip('保护与精细模式分别保留选区；切换不会把自动框当成手绘字形。')
            self.guide_button=QPushButton('未识别？点这里补笔');self.guide_button.clicked.connect(self.activate_guided_brush);bar.insertWidget(2,self.guide_button);self.guide_button.setVisible(True)
            self.exact_button=QPushButton('精细手工（不检测字芯）');self.exact_button.clicked.connect(self.activate_exact_manual);self.exact_button.setAutoDefault(False)
            head=QHBoxLayout()
            for control in (self.manual,self.protect_background,self.exact_button):
                head.addWidget(control)
            head.addStretch(1)
            root.insertLayout(root.indexOf(self.review_splitter),head)
            tools=QWidget()
            grid=QGridLayout(tools)
            grid.setContentsMargins(4,2,4,2)
            field=0
            while bar.count():
                control=bar.takeAt(0).widget()
                if control is not None:
                    if isinstance(control,QPushButton):control.setAutoDefault(False)
                    grid.addWidget(control,field//3,field%3)
                    field+=1
            scroll=QScrollArea()
            scroll.setWidgetResizable(True)
            scroll.setWidget(tools)
            self.review_parameters.setCurrentIndex(self.review_parameters.addTab(scroll,'手工圈字'))
            c=self.views['source'];c.tool='rect';c.radius=self.source_radius.value();c.drawn.connect(self.draw_source)
            self.source_tool.currentIndexChanged.connect(lambda _:setattr(c,'tool',self.source_tool.currentData()))
            self.source_radius.valueChanged.connect(lambda n:setattr(c,'radius',n))
        self.refresh()
    def draw_source(self,selection):
        x,y,u,v=self._reference_box
        hit=selection_mask((v-y,u-x),selection)&self._source_scope[y:v,x:u]&self.book.valid[y:v,x:u]
        if not hit.any():
            self._hint('本笔超出授权区或配准有效区，未改变选区。')
            return
        if len(self._source_strokes)>=128:
            self.status.setText('最多128笔，请撤销或清空后继续。');return
        self._source_strokes.append((hit.copy(),self.source_subtract.isChecked(),selection['kind']=='brush'))
        self._rebuild_source()
        if not self.manual.isChecked():self.manual.setChecked(True)
        else:self.refresh()
    def _hint(self, text):
        # Instructions must not hide the reason a preview cannot be applied.
        self.status.setText(text + ' ' + getattr(self, '_preview_status', ''))

    def _switch_protection(self, enabled):
        # Keep independent undo histories, including when the checkbox itself
        # is clicked. Never turn an old detection rectangle into raw ink.
        self._source_strokes = self._stroke_sets[enabled]
        self._rebuild_source()
        self.source_tool.setItemText(0, '矩形 · 自动提取' if enabled else '矩形 · 手工范围')
        self.source_tool.setItemText(1, '套索 · 自动提取' if enabled else '套索 · 手工范围')
        self.guide_button.setEnabled(enabled)
        if not self.manual.isChecked():
            self.manual.setChecked(True)
        else:
            self.refresh()
        self._hint('已恢复本模式选区；另一模式的笔画已保留。' if self._source_strokes
                   else '本模式暂无选区，请在配准中文图圈字。另一模式的笔画已保留。')

    def _focus_source(self):
        if self.review_focus.currentIndex() not in (0, 1):
            self.review_focus.setCurrentIndex(1)
        self.views['source'].setFocus()

    def activate_guided_brush(self):
        self.source_tool.setCurrentIndex(self.source_tool.findData('brush'))
        self.source_subtract.setChecked(False)
        self._focus_source()
        self._hint('在配准中文图点按或沿漏笔拖动，不必圈住整字。')

    def activate_exact_manual(self):
        self.protect_background.setChecked(False)
        if not self.manual.isChecked():
            self.manual.setChecked(True)
        self.source_tool.setCurrentIndex(self.source_tool.findData('brush'))
        self.source_subtract.setChecked(False)
        self._focus_source()
        self._hint('精细手工：仅按极性和阈值提取手绘范围。勾回背景保护可找回自动选区。')

    def _rebuild_source(self):
        x,y,u,v=self._reference_box;self._source_mask[:]=False
        local=self._source_mask[y:v,x:u];self._guided_mask[:]=False;guided=self._guided_mask[y:v,x:u]
        for hit,subtract,is_brush in self._source_strokes:
            local[hit]=not subtract
            if subtract:guided[hit]=False
            elif is_brush:guided[hit]=True
    def undo_source(self):
        if self._source_strokes:self._source_strokes.pop();self._rebuild_source();self.refresh()
    def clear_source(self):
        self._source_strokes.clear();self._rebuild_source();self.refresh()
    def edit_exclusion(self):
        try:
            dialog=InkExclusionDialog(self.book,self.authorization,self.source_exclusion,self.native_dialog_parent())
            if dialog.exec()==QDialog.DialogCode.Accepted:
                self.source_exclusion=dialog.selection();self.refresh()
        except (ValueError,KeyError) as e:QMessageBox.warning(self.native_dialog_parent(),'排除蒙版',str(e))
    def choose_color(self):
        c=QColorDialog.getColor(self.ink,self.native_dialog_parent())
        if c.isValid():self.ink=c;self.refresh()
    def choose_halo_color(self):
        c=QColorDialog.getColor(self.halo_color,self.native_dialog_parent())
        if c.isValid():self.halo_color=c;self.refresh()
    def refresh(self,*_):
        self.action=None;self._actual_mask=None;self.apply.setEnabled(False)

        self.exstatus.setText("已设置 SOURCE 排除" if self.source_exclusion is not None else "未设置排除")
        try:
            auth=self.authorization;exclusion=self.source_exclusion;auto_diag=None;auto_support=None
            if self.require_explicit_scope and self.manual.isChecked():
                if not self._source_mask.any():raise ValueError('请在左侧配准中文逐字圈选，不能直接把授权矩形当作字形。')
                auth=bitmap_selection(self._source_mask)
                if exclusion is not None:
                    from .manual_ink_transfer import exclusion_mask
                    blocked=exclusion_mask(self.before.shape,self.authorization,exclusion)
                    safe=self._source_mask & ~blocked
                    if not safe.any():raise ValueError('排除后没有字形选区')
                    auth=bitmap_selection(safe);exclusion=None
                if self.protect_background is not None and self.protect_background.isChecked():
                    from .manual_ink_protection import protected_ink_support,guided_ink_support
                    scope=selection_mask(self.before.shape,auth);params=dict(polarity=self.polarity.currentData(),low=self.low.value(),high=self.high.value())
                    try:
                        auto_support,auto_diag=protected_ink_support(self.book.images['source'],self.before,scope,**params)
                    except ValueError as exc:
                        if '未发现可靠' not in str(exc) or not (self._guided_mask&scope).any():raise
                        auto_support=np.zeros_like(scope);auto_diag=dict(accepted_components=0,existing_components=0,rejected_components=0,core_pixels=0,support_pixels=0)
                    if (self._guided_mask&scope).any():
                        try:
                            guided,diag=guided_ink_support(self.book.images['source'],self.before,scope,self._guided_mask,**params)
                            auto_support|=guided;auto_diag.update(diag)
                        except ValueError:
                            if not auto_support.any():raise
                    if not auto_support.any():raise ValueError('未发现可靠字芯，请在左图用小画笔补选。')
            c=self.ink
            a=ink_transfer(self.before,self.book.images['source'],auth,support=auto_support if auto_support is not None else (None if self.manual.isChecked() else review_foreground(self.book,'source')),valid=self.book.valid,polarity=self.polarity.currentData(),low=self.low.value(),high=self.high.value(),color=(c.blue(),c.green(),c.red()),opacity=self.opacity.value(),halo_radius=self.halo.value(),halo_color=(self.halo_color.blue(),self.halo_color.green(),self.halo_color.red()),support_grow=0 if auto_support is not None else self.grow.value(),manual_support=self.manual.isChecked() and auto_support is None,source_exclusion=exclusion)
            if auto_diag is not None:a['ink_diagnostics']['background_protection']=auto_diag
            out=apply_action(self.before,a);self._actual_mask=np.any(out!=self.before,axis=2);changed=int(self._actual_mask.sum());self.action=a if changed else None;self.apply.setEnabled(changed>0)
            if auto_diag is not None:self.status.setText(f"保护模式（补笔 {auto_diag.get('guided_core_pixels',0)} 像素）：提取 {auto_diag['accepted_components']} 个字芯，保留 {auto_diag['existing_components']} 个已有成分，排除 {auto_diag['rejected_components']} 个不可靠成分；修改 {changed} 像素。蓝色为实际写入范围；未清底，请检查预览。")
            else:self.status.setText(f'精细模式：修改 {changed} 像素；未清底。蓝色为实际写入范围，请确认没有背景混入。')
        except Exception as e:
            out=self.before
            if isinstance(e,ValueError) and '需要真实中文前景' in str(e) and self.manual.isEnabled():
                self.status.setText('没有可用的模型前景；'+('请在左侧配准中文逐字圈选。' if self.require_explicit_scope else '请核对授权范围并勾选人工确认。'))
            elif hasattr(self,'guide_button') and isinstance(e,ValueError) and ('未发现可靠' in str(e) or '画笔未触及' in str(e)):
                self.guide_button.setVisible(True);self.status.setText('自动提取未找到新字芯。可直接用补笔画笔（不要求完整字芯），或点击「精细手工（不检测字芯）」重新圈字；仅在手绘范围内提取。若颜色不符请调整极性及阈值。')
            else:self.status.setText(str(e));logger.warning('Ink preview rejected: %s',e,exc_info=not isinstance(e,(ValueError,KeyError)))
        x,y,u,v=self._reference_box;box=self._reference_box
        for key,im in [('source',self.book.images['source']),('current',self.before),('result',out)]:
            canvas=self.views[key];canvas.display(im[y:v,x:u])
            if box!=self._preview_box:canvas.locate()
        self._preview_box=box
        if self._actual_mask is not None and not self.apply.isEnabled():
            self.status.setText('预览与当前图相同，未产生新像素。请检查选区、阈值或字形颜色。')
        if not self.apply.isEnabled():
            self.status.setText('暂不可应用：' + self.status.text())
        self._preview_status = self.status.text()
        self.apply.setToolTip(self._preview_status)
        self.apply.setAccessibleDescription(self._preview_status)
        # Do not show broad hand selection as if it were a valid write mask.
        mask = self._actual_mask
        if mask is None and self.require_explicit_scope and self._source_mask.any():
            mask = self._source_mask
            self._hint('蓝色仅为圈选范围，不会写入。')
        self.views['source'].preview_mask(None if mask is None else mask[y:v,x:u].astype(np.uint8)*255)


class InkExclusionDialog(QDialog):
    """Explicit aligned-coordinate exclusion editor; never modify original source."""
    def __init__(self,book,authorization,previous,parent=None):
        super().__init__(parent)
        from .quick_review_gui import Canvas
        self.setWindowTitle('中文字形 · SOURCE 排除蒙版');self.resize(700,650)
        scope=selection_mask(book.images['source'].shape,authorization);ys,xs=np.where(scope)
        self.scope=scope;self.sl=np.s_[ys.min():ys.max()+1,xs.min():xs.max()+1];self.local_scope=scope[self.sl];self.mask=selection_mask(scope.shape,previous)[self.sl].copy() if previous is not None else np.zeros_like(self.local_scope)
        root=QVBoxLayout(self);root.addWidget(QLabel('蓝色表示禁止迁移的区域；请勿圈入正常正文。仅在当前文字授权区内生效，另有1px保护边缘。'))
        row=QHBoxLayout();root.addLayout(row);self.tool=QComboBox();self.tool.addItem('矩形','rect');self.tool.addItem('画笔','brush');self.tool.addItem('套索','polygon');row.addWidget(self.tool);self.radius=QSpinBox();self.radius.setRange(1,150);self.radius.setValue(10);row.addWidget(self.radius);self.subtract=QCheckBox('减笔');row.addWidget(self.subtract);clear=QPushButton('清空排除');row.addWidget(clear);clear.clicked.connect(self.clear)
        self.canvas=Canvas(True);root.addWidget(self.canvas,1);self.canvas.display(book.images['source'][self.sl]);self.canvas.locate();self.canvas.zoom_requested.connect(self.canvas.set_zoom);self.canvas.pan_requested.connect(self.canvas.centerOn);self.canvas.drawn.connect(self.draw);self.tool.currentIndexChanged.connect(lambda _:setattr(self.canvas,'tool',self.tool.currentData()));self.radius.valueChanged.connect(lambda n:setattr(self.canvas,'radius',n));self.canvas.radius=self.radius.value()
        buttons=QDialogButtonBox(QDialogButtonBox.StandardButton.Ok|QDialogButtonBox.StandardButton.Cancel);root.addWidget(buttons);buttons.accepted.connect(self.accept);buttons.rejected.connect(self.reject);self.refresh()
        from .manual_review_window import configure_simple_review_dialog
        configure_simple_review_dialog(self)
    def draw(self,selection):
        try:
            hit=selection_mask(self.mask.shape,selection)&self.local_scope;self.mask[hit]=not self.subtract.isChecked();self.refresh()
        except ValueError as e:QMessageBox.warning(self,'排除蒙版',str(e))
    def clear(self):self.mask[:]=False;self.refresh()
    def refresh(self):self.canvas.preview_mask(self.mask.astype(np.uint8)*255)
    def selection(self):
        full=np.zeros_like(self.scope);full[self.sl]=self.mask
        return bitmap_selection(full) if full.any() else None
