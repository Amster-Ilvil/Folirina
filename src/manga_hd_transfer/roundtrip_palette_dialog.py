"""Local, per-region color choices. Nothing is saved before Apply."""
from PySide6.QtGui import QColor
from PySide6.QtWidgets import (QColorDialog,QComboBox,QDialog,QDialogButtonBox,QCheckBox,
    QFormLayout,QHBoxLayout,QLabel,QLineEdit,QPushButton,QSpinBox,QVBoxLayout)
from .roundtrip_ink_palette import validated_palette


class InkPaletteDialog(QDialog):
    def __init__(self,edit,parent=None):
        super().__init__(parent)
        self.setWindowTitle('自定义译字外观')
        self.setMinimumWidth(440)
        box=QVBoxLayout(self)
        note=QLabel('填色范围直接取自配准翻译图中的字形和干净字芯，不从回贴结果重新识字。字身颜色作用于字形笔画与字芯；封闭字孔颜色只作用于“口、日”等字孔，不铺整框或改底图。')
        note.setWordWrap(True);box.addWidget(note)
        form=QFormLayout();box.addLayout(form)
        self.fields={}
        self.changes=None
        palette=edit.get('ink_palette',{})
        if palette.get('contrast')=='dark_white':
            mode_note=QLabel('当前深底白字强化生效；应用自定义样式将退出该模式。')
            mode_note.setWordWrap(True);box.addWidget(mode_note)
        for key,label in [('face','字身及字芯颜色'),('outline','描边颜色'),('counter','封闭字孔颜色')]:
            row=QHBoxLayout()
            field=QLineEdit(palette.get(key,''));field.setPlaceholderText('#RRGGBB')
            field.setMaxLength(7);field.setAccessibleName(label)
            self.fields[key]=field;row.addWidget(field,1)
            b=QPushButton('选色…');b.setAccessibleName(label+'选色')
            b.clicked.connect(lambda _v=False,f=field:self.pick(f));row.addWidget(b)
            clear=QPushButton('清空');clear.setAccessibleName('清空'+label)
            clear.clicked.connect(field.clear);row.addWidget(clear)
            form.addRow(label,row)
        self.sides=QComboBox()
        for key,label in [('auto','沿用原规则'),('outer','仅外边'),('inner','仅内边'),('both','内外描边')]:
            self.sides.addItem(label,key)
        self.sides.setCurrentIndex(max(0,self.sides.findData(palette.get('sides','auto'))))
        form.addRow('描边位置',self.sides)
        self.contrast=QComboBox()
        for key,label in [('', '关闭'),('adaptive','贴字白边'),('block','连片白底')]:self.contrast.addItem(label,key)
        self.contrast.setCurrentIndex(max(0,self.contrast.findData(palette.get('contrast',''))));form.addRow('清晰强化',self.contrast)
        self.width=QSpinBox();self.width.setRange(-1,16);self.width.setSpecialValueText('自动');self.width.setSuffix(' px')
        width=edit.get('white_outline_px')
        self.width.setValue(-1 if width is None else width)
        width_row=QHBoxLayout();width_row.addWidget(self.width,1)
        # Thin/thick presets resolve through the same em-scaled rule
        # as the automatic pipeline; the spinbox stays for fine tuning.
        from .roundtrip_sfx_backing import outline_preset_width
        from . import roundtrip_geometry as geo
        em=40.
        shape=edit.get('donor') or edit.get('clear')
        if shape is not None:
            try:
                a,b,c,d=geo.bounds(shape);em=float(max(12,min(c-a,d-b)))
            except Exception:
                pass
        for preset,label in [('thin','细边'),('thick','粗边')]:
            b=QPushButton(label);b.setAccessibleName('描边'+label+'预设')
            b.clicked.connect(lambda _v=False,p=preset:self.width.setValue(outline_preset_width(em,p)))
            width_row.addWidget(b)
        form.addRow('描边宽度',width_row)
        self.fill=QComboBox()
        for key,label in [('auto','自动识别'),('hollow','透明字孔'),('white','填空心字身内部'),('solid_white','仅填封闭字孔'),('underlay_cutout','底图挖孔透字（带白边）')]:
            self.fill.addItem(label,key)
        from .roundtrip_style_preferences import resolved_fill_mode
        self.fill.setCurrentIndex(max(0,self.fill.findData(resolved_fill_mode(edit))))
        form.addRow('字孔处理',self.fill)
        self.error=QLabel('');self.error.setWordWrap(True);box.addWidget(self.error)
        buttons=QDialogButtonBox(QDialogButtonBox.StandardButton.Ok|QDialogButtonBox.StandardButton.Cancel)
        buttons.button(QDialogButtonBox.StandardButton.Ok).setText('应用到本框')
        buttons.button(QDialogButtonBox.StandardButton.Cancel).setText('取消')
        buttons.accepted.connect(self.apply);buttons.rejected.connect(self.reject);box.addWidget(buttons)
        self.apply_button=buttons.button(QDialogButtonBox.StandardButton.Ok)

    def pick(self, field):
        current=QColor(field.text())
        if not current.isValid():current=QColor('white')
        # Keep the platform picker enabled. On macOS Qt 6.11 the forced
        # non-native QColorDialog can open as a blank white window.
        color=QColorDialog.getColor(current,self,'选取译字颜色')
        if color.isValid():field.setText(color.name().upper())

    def apply(self):
        raw={k:f.text().strip() for k,f in self.fields.items() if f.text().strip()}
        sides=self.sides.currentData()
        if sides!='auto':raw['sides']=sides
        if self.contrast.currentData():raw['contrast']=self.contrast.currentData()
        try:palette=validated_palette(raw)
        except ValueError as exc:self.error.setText(str(exc));return
        width=self.width.value()
        if width<0 and palette.get('contrast') in ('adaptive','block'):width=8
        elif width<0 and ('outline' in palette or sides!='auto'):
            width=3
        fill=self.fill.currentData()
        if 'face' in palette and fill=='auto':fill='white'
        elif 'counter' in palette and fill=='auto':fill='solid_white'
        self.changes={'ink_palette':palette,'ink_fill':fill,'white_outline_px':None if width<0 else width}
        self.accept()
