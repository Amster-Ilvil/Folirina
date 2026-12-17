"""Transparent native-resolution lettering. Cleaning is an independent operation."""
from PySide6.QtCore import Qt,QRectF,Signal
from PySide6.QtGui import QFont,QFontDatabase,QColor,QPainter,QPainterPath,QPen,QImage,QPixmap,QTransform
from PySide6.QtWidgets import QDialog,QVBoxLayout,QHBoxLayout,QLabel,QComboBox,QPlainTextEdit,QPushButton,QDialogButtonBox,QColorDialog
from .gui_components import StableSpinBox as QSpinBox
import numpy as np
from .manual_reletter import patch_action

def outlined_patch(before,box,text,font_family='Noto Sans CJK TC',size=28,stroke=3,vertical=True,fg=(255,255,255),outline=(0,0,0),spacing=120,dx=0,dy=0,rotation=0,column_align="center"):
    x,y,u,v=map(int,box);h,w=v-y,u-x
    if not 0<=x<u<=before.shape[1] or not 0<=y<v<=before.shape[0] or h*w>1_000_000:raise ValueError('文字选区超界或过大')
    if not 8<=size<=160 or not 0<=stroke<=20 or not 80<=spacing<=200 or not -180<=rotation<=180:raise ValueError('文字参数超界')
    lines=[a for a in text.splitlines() if a.strip()]
    if not lines or sum(map(len,lines))>400:raise ValueError('请输入原中文短句')
    scale=2;im=QImage(w*scale,h*scale,QImage.Format.Format_ARGB32);im.fill(Qt.GlobalColor.transparent)
    font=QFont(font_family);font.setPixelSize(size);font.setWeight(QFont.Weight.DemiBold)
    paths=QPainterPath();step=size*spacing/100;gap=size*1.25
    if column_align not in ('center','top'):raise ValueError('未知竖排对齐方式')
    if vertical:
        tallest=max(map(len,lines))
        for j,line in enumerate(lines):
            cx=w/2+dx+(len(lines)-1)*gap/2-j*gap;top=(h-(tallest if column_align=='top' else len(line))*step)/2+dy
            for i,c in enumerate(line):
                q=QPainterPath();q.addText(0,0,font,'⋮' if c=='…' else c);b=q.boundingRect();q.translate(cx-b.center().x(),top+(i+.5)*step-b.center().y());paths.addPath(q)
    else:
        for j,line in enumerate(lines):
            q=QPainterPath();q.addText(0,0,font,line);b=q.boundingRect();q.translate(w/2+dx-b.center().x(),h/2+dy+(j-(len(lines)-1)/2)*step-b.center().y());paths.addPath(q)
    if rotation:
        transform=QTransform();cx,cy=w/2+dx,h/2+dy
        transform.translate(cx,cy);transform.rotate(float(rotation));transform.translate(-cx,-cy);paths=transform.map(paths)
    b=paths.boundingRect().adjusted(-stroke-1,-stroke-1,stroke+1,stroke+1)
    if paths.isEmpty() or not QRectF(0,0,w,h).contains(b):raise ValueError('文字超出选区，请调整位置、字号、描边或选区')
    p=QPainter(im);p.setRenderHint(QPainter.RenderHint.Antialiasing,True);p.scale(scale,scale)
    if stroke:p.strokePath(paths,QPen(QColor(*outline),stroke*2,Qt.PenStyle.SolidLine,Qt.PenCapStyle.RoundCap,Qt.PenJoinStyle.RoundJoin))
    p.fillPath(paths,QColor(*fg));p.end()
    im=im.scaled(w,h,Qt.AspectRatioMode.IgnoreAspectRatio,Qt.TransformationMode.SmoothTransformation).convertToFormat(QImage.Format.Format_RGBA8888)
    rgba=np.frombuffer(im.bits(),np.uint8).reshape(h,im.bytesPerLine())[:,:w*4].reshape(h,w,4).copy();alpha=rgba[:,:,3,None].astype(np.uint32)
    original=before[y:v,x:u];patch=((original.astype(np.uint32)*(255-alpha)+rgba[:,:,:3][:,:,::-1].astype(np.uint32)*alpha+127)//255).astype(np.uint8)
    from .manual_layer_revision import attach_text_layer
    style=dict(text=text,font_family=font_family,size=size,stroke=stroke,vertical=vertical,fg=list(fg),outline=list(outline),spacing=spacing,dx=dx,dy=dy,rotation=rotation,column_align=column_align)
    return attach_text_layer(patch_action(before,box,patch,text),rgba,style)

class OutlinePreview(QLabel):
    """Drag in scaled preview, report movement in original pixels."""
    moved=Signal(int,int)
    def __init__(self,native_size,parent=None):
        super().__init__(parent);self.native_size=native_size;self.anchor=None;self.remainder=(0.,0.);self.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.setCursor(Qt.CursorShape.OpenHandCursor)
    def _scale(self):
        pm=self.pixmap()
        if pm is None or pm.isNull():return None
        w,h=pm.width()/pm.devicePixelRatio(),pm.height()/pm.devicePixelRatio();native_w,native_h=self.native_size
        return w/native_w,h/native_h,w,h
    def mousePressEvent(self,event):
        sc=self._scale()
        if event.button()==Qt.MouseButton.LeftButton and sc:
            _,_,w,h=sc;p=event.position()
            if QRectF((self.width()-w)/2,(self.height()-h)/2,w,h).contains(p):
                self.anchor=p;self.remainder=(0.,0.);self.setCursor(Qt.CursorShape.ClosedHandCursor);event.accept();return
        super().mousePressEvent(event)
    def mouseMoveEvent(self,event):
        sc=self._scale()
        if self.anchor is not None and sc:
            dx=(event.position().x()-self.anchor.x())/sc[0]+self.remainder[0];dy=(event.position().y()-self.anchor.y())/sc[1]+self.remainder[1]
            ix,iy=round(dx),round(dy);self.anchor=event.position();self.remainder=(dx-ix,dy-iy)
            if ix or iy:self.moved.emit(ix,iy)
            event.accept();return
        super().mouseMoveEvent(event)
    def mouseReleaseEvent(self,event):
        self.anchor=None;self.setCursor(Qt.CursorShape.OpenHandCursor);super().mouseReleaseEvent(event)

class OutlineDialog(QDialog):
    def __init__(self,before,box,parent=None,*,style=None):
        super().__init__(parent);self.before=before;self.box=box;self.action=None;self.fg=QColor('white');self.outline=QColor('black');self.setWindowTitle('透明描边排字 · 不覆盖背景');self.resize(680,580)
        root=QVBoxLayout(self);root.addWidget(QLabel('请先使用清字/图章处理旧文字，再录入原中文；每行一列（竖排）或一行（横排）。'))
        self.text=QPlainTextEdit();self.text.setMaximumHeight(100);root.addWidget(self.text)
        row=QHBoxLayout();root.addLayout(row);self.font=QComboBox();families=QFontDatabase.families();preferred=[x for x in ['Noto Sans CJK TC','Noto Sans CJK SC','PingFang TC','Microsoft JhengHei'] if x in families];self.font.addItems(preferred+[x for x in families if x not in preferred]);row.addWidget(self.font)
        self.direction=QComboBox();self.direction.addItems(['竖排','横排']);row.addWidget(self.direction)
        self.align=QComboBox();self.align.addItem('每列居中','center');self.align.addItem('各列顶部对齐','top');row.addWidget(self.align)
        def spin(label,lo,hi,val):
            s=QSpinBox();s.setRange(lo,hi);s.setValue(val);s.setPrefix(label);row.addWidget(s);return s
        self.size=spin('字号 ',8,160,28);self.stroke=spin('描边 ',0,20,3);self.spacing=spin('间距 ',80,200,120)
        row2=QHBoxLayout();root.addLayout(row2);row=row2;self.dx=spin('横移 ',-2000,2000,0);self.dy=spin('纵移 ',-2000,2000,0);self.rotation=spin('旋转 ',-180,180,0);self.rotation.setSuffix('°')
        for label,attr in [('字色','fg'),('描边色','outline')]:
            b=QPushButton(label);row.addWidget(b);b.clicked.connect(lambda _,a=attr:self.choose(a))
        self.preview=OutlinePreview((box[2]-box[0],box[3]-box[1]));self.preview.moved.connect(self.drag_text);root.addWidget(self.preview,1);self.status=QLabel();self.status.setWordWrap(True);root.addWidget(self.status)
        buttons=QDialogButtonBox(QDialogButtonBox.StandardButton.Apply|QDialogButtonBox.StandardButton.Cancel);root.addWidget(buttons);self.apply=buttons.button(QDialogButtonBox.StandardButton.Apply);self.apply.setText('应用文字');self.apply.clicked.connect(self.accept);buttons.rejected.connect(self.reject)
        self.text.textChanged.connect(self.refresh);self.font.currentTextChanged.connect(self.refresh);self.direction.currentIndexChanged.connect(self.refresh);self.align.currentIndexChanged.connect(self.refresh)
        for s in [self.size,self.stroke,self.spacing,self.dx,self.dy,self.rotation]:s.valueChanged.connect(self.refresh)
        if style:
            self.align.setCurrentIndex(max(0,self.align.findData(style.get('column_align','center'))));self.text.setPlainText(style['text']);self.font.setCurrentText(style['font_family']);self.direction.setCurrentIndex(0 if style['vertical'] else 1)
            self.size.setValue(style['size']);self.stroke.setValue(style['stroke']);self.spacing.setValue(style['spacing']);self.dx.setValue(style['dx']);self.dy.setValue(style['dy']);self.rotation.setValue(style.get('rotation',0));self.fg=QColor(*style['fg']);self.outline=QColor(*style['outline'])
        self.refresh()
        from .manual_review_window import configure_simple_review_dialog
        configure_simple_review_dialog(self)
    def drag_text(self,dx,dy):
        # Do not make an invalid drag destructive; snap back to last valid position.
        old=(self.dx.value(),self.dy.value())
        for w,n in ((self.dx,old[0]+dx),(self.dy,old[1]+dy)):
            w.blockSignals(True);w.setValue(n);w.blockSignals(False)
        self.refresh()
        if self.action is None:
            for w,n in ((self.dx,old[0]),(self.dy,old[1])):
                w.blockSignals(True);w.setValue(n);w.blockSignals(False)
            self.refresh();self.status.setText('到达原授权框边缘，已保持上一次有效位置。')
    def choose(self,a):
        c=QColorDialog.getColor(getattr(self,a),self)
        if c.isValid():setattr(self,a,c);self.refresh()
    def refresh(self,*_):
        self.action=None;self.apply.setEnabled(False)
        try:
            from .manual_reletter import decode_patch
            fg=self.fg;ol=self.outline;a=outlined_patch(self.before,self.box,self.text.toPlainText(),self.font.currentText(),self.size.value(),self.stroke.value(),self.direction.currentIndex()==0,(fg.red(),fg.green(),fg.blue()),(ol.red(),ol.green(),ol.blue()),self.spacing.value(),self.dx.value(),self.dy.value(),self.rotation.value(),self.align.currentData());p=decode_patch(a,self.before.shape);rgb=np.ascontiguousarray(p[:,:,::-1]);h,w=rgb.shape[:2];im=QImage(rgb.data,w,h,rgb.strides[0],QImage.Format.Format_RGB888).copy();self.preview.setPixmap(QPixmap.fromImage(im).scaled(620,340,Qt.AspectRatioMode.KeepAspectRatio,Qt.TransformationMode.SmoothTransformation));self.status.setText('透明字形预览：拖动预览可移动，字号可缩放，旋转可调；仅在授权框内。');self.action=a;self.apply.setEnabled(True)
        except ValueError as e:self.preview.clear();self.status.setText(str(e))
