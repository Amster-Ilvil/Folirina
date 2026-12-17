"""Non-modal solid cleanup: automatic TARGET evidence or explicit manual mask, with recorded overlays protected."""
from __future__ import annotations
import cv2
import numpy as np
from PySide6.QtCore import Qt, QTimer
from PySide6.QtGui import QColor
from PySide6.QtWidgets import (QDialog,QVBoxLayout,QHBoxLayout,QLabel,QPushButton,QLineEdit,QCheckBox,QSizePolicy,QWidget)
from shiboken6 import isValid
from .studio_review_views import MaskPaintView
from .gui_components import StableSpinBox, _configure_responsive_dialog
from .region_selection import selection_mask_from_spec
from .manual_review_window import ReviewDialog


def composite_protection_masks(page_dir, shape):
    """Conservatively protect automatic overlays and committed edits.

    Old Studio rows contain changed pixels, not exact foreground alpha. Protect
    their full explicit scope when exact support is unavailable. Never infer
    that visually identical pixels are Japanese just because they are black.
    """
    from pathlib import Path
    from .io_utils import load_json
    from .manual_raster import selection_mask
    root=Path(page_dir); h,w=shape; protected=np.zeros(shape,bool); exact=np.zeros(shape,bool)
    for name in ('direct_patch_layer','mask_transfer_layer','hybrid_transfer_layer',
                 'hybrid_text_layer','reletter_text_layer','text_layer'):
        for path in (root/(name+'_reviewed.png'),root/(name+'.png')):
            if not path.is_file():continue
            rgba=cv2.imread(str(path),cv2.IMREAD_UNCHANGED)
            if rgba is None or rgba.shape != (h,w,4):
                raise ValueError('已合成图层无法验证，已禁止纯色清理：'+path.name)
            protected |= rgba[:,:,3]>0
            if name in ('hybrid_text_layer','reletter_text_layer','text_layer'):
                exact |= rgba[:,:,3]>0
            break
    history=root/'review_overrides.json'
    if history.exists():
        rows=load_json(history)
        if not isinstance(rows,dict):raise ValueError('无法核对已提交的复核记录')
        for row in rows.get('manual_effect_regions',[]) or []:
            if not row.get('enabled',True) or row.get('tool_kind')=='region_solid_paint':continue
            if row.get('studio_ink_support') is not None:
                support=selection_mask((h,w),row['studio_ink_support']);protected |= support;exact |= support;continue
            spec=row.get('selection_spec')
            if spec:
                protected |= selection_mask_from_spec(spec,shape)>0;continue
            box=row.get('target_bbox')
            if not isinstance(box,list) or len(box)!=4:raise ValueError('旧复核记录缺少保护范围')
            x,y,u,v=map(int,box)
            if not (0<=x<u<=w and 0<=y<v<=h):raise ValueError('旧复核范围无效')
            protected[y:v,x:u]=True
    return protected,exact


def protected_composite_mask(page_dir, shape):
    return composite_protection_masks(page_dir,shape)[0]


def visible_target_mask(target,current,scope,protected=None):
    if target.shape!=current.shape or scope.shape!=target.shape[:2]:
        raise ValueError('日文母版与当前成品尺寸不一致')
    # Flattened pixels that differ from the original are not safe to erase.
    # Layer/commit provenance also protects identical-colour overlaps.
    allowed=scope.astype(bool)&np.all(target==current,axis=2)
    if protected is not None:
        if protected.shape!=scope.shape:raise ValueError('已编辑图层保护蒙版尺寸不一致')
        allowed &= ~protected.astype(bool)
    return allowed


def white_cleanup_mask(target, current, scope, inset=2, protected=None):
    """Only original TARGET ink holes in a verified white bubble."""
    from .target_text_removal import coloured_container_removal
    from .white_bubble_composite import white_bubble_interior
    seed=np.asarray(scope,dtype=np.uint8)*255 if scope.dtype==bool else np.asarray(scope,dtype=np.uint8)
    if not np.any(seed) or np.count_nonzero(seed)>target.shape[0]*target.shape[1]*.22:
        raise ValueError('请先框选单个白底气泡内区')
    plan=coloured_container_removal(target,seed)
    if plan.diagnostics.get('reason')!='target_white_container_holes':
        raise ValueError('未证实封闭白底气泡；请用点选旧字、画笔，或返回套索圈定需要清理的区域')
    contours,_=cv2.findContours(plan.domain,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
    if not contours: raise ValueError('未找到白底轮廓')
    polygon=max(contours,key=cv2.contourArea).reshape(-1,2).tolist()
    inner,diag=white_bubble_interior(target,{'polygon':polygon,'kind':'speech','confidence':1.},inset=inset)
    if inner is None: raise ValueError('白底或边框未通过保护检查；请用点选旧字或手工画笔/套索')
    return ((inner>0)&(plan.mask>0)&visible_target_mask(target,current,seed>0,protected)&np.any(target!=255,axis=2)).astype(np.uint8)*255


def clicked_ink_mask(current,scope,x,y):
    """A user-selected dark component, not a broad dark-pixel threshold fill."""
    h,w=scope.shape
    if not (0<=x<w and 0<=y<h and scope[y,x]):raise ValueError('请点在授权范围内的旧字黑芯上')
    a,b,c,d=cv2.boundingRect(scope.astype(np.uint8));roi=current[b:b+d,a:a+c];gate=scope[b:b+d,a:a+c]
    gray=cv2.cvtColor(roi,cv2.COLOR_BGR2GRAY);dark=(gray<180)&gate
    _,labels,stats,_=cv2.connectedComponentsWithStats(dark.astype(np.uint8),8)
    label=int(labels[y-b,x-a])
    if not label:raise ValueError('请点击实际旧字黑芯，或切换画笔')
    core=labels==label;area=int(stats[label,cv2.CC_STAT_AREA]);k=cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(5,5))
    safe=cv2.erode(gate.astype(np.uint8),k,borderType=cv2.BORDER_CONSTANT,borderValue=0)>0
    if area>max(32,gate.sum()*.35) or np.any(core&~safe):raise ValueError('该线条连接到背景或选区边缘；请扩大授权范围或改用画笔')
    grow=cv2.dilate(core.astype(np.uint8),k)>0
    ring=grow&~core
    if not ring.any() or np.mean(gray[ring]>=215)<.40:raise ValueError('字芯周边不是可靠白底或白描边；请用画笔精确清理')
    # JPEG ringing can survive several pixels beyond the dark core. Extend
    # only over near-white neutral paper, never over dark neighbouring art.
    white=(roi.min(axis=2)>=225)&(np.ptp(roi,axis=2)<=12)&gate
    halo=core | (grow & (gray>=180))
    for _ in range(4):halo |= (cv2.dilate(halo.astype(np.uint8),np.ones((3,3),np.uint8))>0)&white
    mask=np.zeros(scope.shape,np.uint8);mask[b:b+d,a:a+c]=(halo&gate).astype(np.uint8)*255
    return mask


class SolidPaintView(MaskPaintView):
    def mousePressEvent(self,event):
        if getattr(self,'point_mode',False) and event.button() in (Qt.MouseButton.LeftButton,Qt.MouseButton.RightButton):
            xy=self.mapToScene(event.position().toPoint());self.point_handler(int(xy.x()),int(xy.y()),event.button()==Qt.MouseButton.RightButton);event.accept();return
        super().mousePressEvent(event)


class SolidPaintDialog(ReviewDialog):
    def __init__(self,path,before,target,spec,color='#ffffff',parent=None,*,protected=None,target_text_mask=None,exact_protected=None):
        super().__init__(parent)
        self.setWindowTitle('纯色清理 · 仅日文层')
        _configure_responsive_dialog(self,(1160,780),(640,480))
        self.before=before;self.target=target;self.spec=spec;self.action=None
        self.scope=selection_mask_from_spec(spec,before.shape[:2])>0
        self.protected=np.zeros_like(self.scope) if protected is None else np.asarray(protected,bool)
        self.exact_protected=self.protected.copy() if exact_protected is None else np.asarray(exact_protected,bool)
        self.visible_target=visible_target_mask(target,before,self.scope,self.protected)
        # Explicit user selection is a separate source of evidence. Automatic
        # recognition must never gate the manual brush. Known overlays remain locked.
        self.manual_limit=self.scope & ~self.protected
        self.manual_evidence=np.zeros_like(self.scope)
        self.evidence=np.zeros_like(self.scope)
        if target_text_mask is not None:
            if target_text_mask.shape!=self.scope.shape:raise ValueError('日文文字证据尺寸不一致')
            self.evidence |= (target_text_mask>0)&self.scope
        self.color=QColor(color) if QColor(color).isValid() else QColor('#ffffff')
        root=QVBoxLayout(self);root.setContentsMargins(8,8,8,8)
        hint=QLabel('默认白色手动清理：左键涂抹旧日文，右键减笔，无需自动识别字芯。已记录的中文及描边锁定。可切换日文母版核对；手动仅按你圈画的范围写入，请勿涂到背景。');hint.setWordWrap(True);root.addWidget(hint)
        colors=QHBoxLayout();self.white=QPushButton('白色');self.black=QPushButton('黑色');self.hex=QLineEdit(self.color.name());self.hex.setMaxLength(7);self.hex.setMaximumWidth(110);self.swatch=QLabel('色样');self.swatch.setFixedWidth(58);self.choose_color=QPushButton('选择颜色…');self.choose_color.setCheckable(True)
        for b in (self.white,self.black,self.choose_color,self.hex,self.swatch):colors.addWidget(b)
        colors.addWidget(QLabel('画笔 px'));self.brush=StableSpinBox();self.brush.setRange(2,240);self.brush.setValue(32);colors.addWidget(self.brush);colors.addStretch();root.addLayout(colors)
        self.palette=QWidget();palette=QHBoxLayout(self.palette);palette.setContentsMargins(0,0,0,0)
        self.palette_buttons={}
        for value in ('#ffffff','#000000','#808080','#c0c0c0','#ff0000','#00ff00','#0000ff','#ffff00'):
            b=QPushButton();b.setFixedSize(27,27);b.setStyleSheet('background:'+value+';border:1px solid #888;');b.setToolTip(value);b.clicked.connect(lambda checked=False,c=value:self.set_color(c));palette.addWidget(b);self.palette_buttons[value]=b
        self.rgb=[]
        for label in ('R','G','B'):
            palette.addWidget(QLabel(label));v=StableSpinBox();v.setRange(0,255);v.setValue(255);v.setMaximumWidth(84);palette.addWidget(v);self.rgb.append(v)
        self.pick=QPushButton('应用 RGB');self.pick.clicked.connect(lambda:self.set_color(QColor(*(v.value() for v in self.rgb)).name()));palette.addWidget(self.pick);palette.addStretch();root.addWidget(self.palette);self.palette.hide();self.choose_color.toggled.connect(self.palette.setVisible)
        self.view=SolidPaintView(path,np.zeros(before.shape[:2],np.uint8),self);self.view.brush_size=32;root.addWidget(self.view,1)
        self.view.mask_limit=self.manual_limit;self.view.point_handler=self.point_ink;self.view.point_mode=False
        self.view._refresh_overlay()
        self._overlay=False
        toolbar=QHBoxLayout();self.clean=QPushButton('自动白底清理');self.point=QCheckBox('自动点选旧字');self.fill=QPushButton('填充已确认日文');self.clear=QPushButton('清空本次');self.fit=QPushButton('聚焦选区');self.show_mask=QCheckBox('显示写入蒙版');self.show_target=QCheckBox('显示日文母版');self.show_locked=QCheckBox('显示保护区')
        self.fill.setEnabled(True)
        self.fill.setToolTip('只填充已确认日文蒙版；无证据时不写入。')
        for b in (self.clean,self.point,self.fill,self.clear,self.fit,self.show_mask):toolbar.addWidget(b)
        root.addLayout(toolbar)
        reference=QHBoxLayout();reference.addWidget(self.show_target);reference.addWidget(self.show_locked);self.unlock=QCheckBox('手动解除粗范围保护（仅按笔刷，谨慎）');self.unlock.setVisible(bool(np.any(self.scope & self.protected & ~self.exact_protected)));reference.addWidget(self.unlock);reference.addStretch();root.addLayout(reference)
        self.status=QLabel();self.status.setWordWrap(True);root.addWidget(self.status)
        footer=QHBoxLayout();self.save=QPushButton('保存纯色涂抹');self.save.setObjectName('primary');self.cancel=QPushButton('取消并返回');footer.addStretch();footer.addWidget(self.save);footer.addWidget(self.cancel);root.addLayout(footer)
        self.timer=QTimer(self);self.timer.setSingleShot(True);self.timer.setInterval(60);self.timer.timeout.connect(self.refresh)
        self.view.mask_changed.connect(self.manual_stroke_changed);self.view.stroke_finished.connect(self.refresh)
        self.white.clicked.connect(lambda:self.set_color('#ffffff'));self.black.clicked.connect(lambda:self.set_color('#000000'));self.hex.editingFinished.connect(self.read_color)
        self.brush.valueChanged.connect(lambda v:setattr(self.view,'brush_size',v));self.clean.clicked.connect(self.auto_clean);self.point.toggled.connect(self.set_point_mode);self.fill.clicked.connect(self.fill_scope);self.clear.clicked.connect(self.clear_mask);self.fit.clicked.connect(self.focus);self.show_mask.toggled.connect(self.toggle_mask);self.save.clicked.connect(self.accept);self.cancel.clicked.connect(self.reject);self.show_target.toggled.connect(self.refresh);self.show_locked.toggled.connect(self.refresh)
        self.unlock.toggled.connect(self.set_manual_unlock);self.point.setChecked(False);self.refresh();QTimer.singleShot(0,self,self.focus)
    def embed_in(self,stack):
        self._review_embedded=True;self.setParent(stack,Qt.WindowType.Widget);self.setMinimumSize(0,0);self.setSizePolicy(QSizePolicy.Policy.Ignored,QSizePolicy.Policy.Ignored);stack.addWidget(self);stack.setCurrentWidget(self);self.show();QTimer.singleShot(0,self,self.focus)
    def focus(self):
        if not isValid(self) or self._review_finished:return
        x,y,w,h=cv2.boundingRect(self.scope.astype(np.uint8));self.view.fit_to_rect([x,y,x+w,y+h],margin_ratio=.18)
    def set_color(self,c):
        self.color=QColor(c);self.hex.setText(self.color.name());
        for v,n in zip(self.rgb,(self.color.red(),self.color.green(),self.color.blue())):v.setValue(n)
        self.refresh()
    def read_color(self):
        c=QColor(self.hex.text())
        if not c.isValid() or len(self.hex.text())!=7 or not self.hex.text().startswith('#'):
            self.hex.setText(self.color.name());self.status.setText('颜色格式为 #RRGGBB，已保留之前颜色');return
        self.set_color(c.name())
    def set_manual_unlock(self,on):
        # Explicit opt-in for ambiguous flattened Direct/legacy write footprints.
        # Never unlock exact glyph support or change automatic evidence.
        self.manual_limit=self.scope & ~(self.exact_protected if on else self.protected)
        self.point.setChecked(False)
        self.clear_mask()
        if on:self.status.setText('手工模式：粗合成范围已解锁，精确中文字形仍锁定。旧合成无法分层，请只涂旧日文并核对预览。')
    def manual_stroke_changed(self):
        if not self.point.isChecked():
            self.manual_evidence |= (self.view.mask>0)&self.manual_limit
            self.manual_evidence &= self.view.mask>0
        self.timer.start()
    def toggle_mask(self,on):
        self._overlay=on;self.refresh()
    def set_point_mode(self,on):
        self.view.point_mode=on
        self.refresh()
        if on:self.status.setText('自动点选：点击原日文黑芯；识别失败可取消勾选，直接手动涂抹。')
    def point_ink(self,x,y,erase):
        try:
            if not (0<=y<self.scope.shape[0] and 0<=x<self.scope.shape[1] and self.visible_target[y,x]):
                raise ValueError('此处不是可安全清除的原日文像素（已迁移或已编辑区域受保护）')
            m=clicked_ink_mask(self.target,self.scope,x,y)>0
            self.evidence |= m
            safe=m & self.visible_target
            if not safe.any():raise ValueError('没有可安全清除的日文像素')
            self.view.mask[safe]=0 if erase else 255;self.view._refresh_overlay();self.refresh()
        except ValueError as exc:self.status.setText(str(exc)+'；取消自动点选，直接手动画笔。')
    def fill_scope(self):
        if not self.fill.isEnabled():return
        self.view.mask[self.visible_target & self.evidence]=255;self.view._refresh_overlay();self.refresh()
    def clear_mask(self):
        self.view.mask.fill(0);self.manual_evidence.fill(False);self.view._refresh_overlay();self.refresh()
    def auto_clean(self):
        try:
            m=white_cleanup_mask(self.target,self.before,self.scope,protected=self.protected)
            if not m.any():raise ValueError('当前授权区已经是白底，没有需要清理的像素')
            self.evidence |= m>0;self.view.mask[m>0]=255;self.set_color('#ffffff');self.view._refresh_overlay();self.refresh()
        except ValueError as exc:self.status.setText(str(exc)+'；取消自动点选，直接手动画笔。')
    def refresh(self):
        if not isValid(self) or self._review_finished:return
        self.timer.stop()
        self.view.mask_limit=self.manual_limit
        self.view.mask[~self.manual_limit]=0
        # A brush stroke is itself user evidence; no automatic threshold is needed.
        self.manual_evidence &= self.view.mask>0
        self.view.mask[~(self.manual_evidence | (self.visible_target & self.evidence))]=0
        self.swatch.setStyleSheet('background:'+self.color.name()+';color:'+('#000000' if self.color.lightness()>127 else '#ffffff')+';border:1px solid #888;')
        mask=self.view.mask>0;bgr=(self.color.blue(),self.color.green(),self.color.red());out=self.before.copy();out[mask]=bgr
        display=self.target.copy() if self.show_target.isChecked() else out.copy()
        if self.show_locked.isChecked():
            locked=self.scope & ~self.manual_limit
            display[locked]=((display[locked].astype(np.uint16)+np.array([60,80,255],np.uint16))//2).astype(np.uint8)
        self.view.set_preview_image(display)
        for item in self.view._overlay_tiles.values():item.setVisible(self._overlay or self.show_target.isChecked())
        changed=mask&np.any(out!=self.before,axis=2);n=int(changed.sum());self.save.setEnabled(n>0 and not self.show_target.isChecked())
        locked=int((self.scope&~self.manual_limit).sum());mode='自动点选' if self.point.isChecked() else '手动清理'
        self.status.setText(f'{mode}：实际修改 {n:,} 像素 · 保护区 {locked:,} 像素（不可覆盖） · 当前颜色 {self.color.name()}' if n else f'{mode}：左键圈画旧日文，右键减笔；保护区 {locked:,} 像素。可先显示日文母版核对。')
        if self.show_target.isChecked():self.status.setText(self.status.text()+' · 母版参照模式，取消勾选查看合成预览后保存。')
        if not self.manual_limit.any():self.status.setText('本区粗合成范围锁定；可勾选手动解除粗范围保护，再按旧日文精确涂抹。' if np.any(self.scope & self.protected & ~self.exact_protected) else '本区全部为精确中文字形保护区；请调整授权范围。')
        elif self.unlock.isChecked():self.status.setText(self.status.text()+' · 粗范围已解锁：仅人工圈画，不能保证旧合成可分层。')
    def accept(self):
        if self._review_finished or self.show_target.isChecked():return
        self.refresh();mask=(self.view.mask>0)&self.manual_limit&(self.manual_evidence|(self.visible_target&self.evidence));bgr=(self.color.blue(),self.color.green(),self.color.red());changed=mask&np.any(self.before!=np.array(bgr,np.uint8),axis=2)
        if not changed.any():return
        self.action={'mask':changed,'color':bgr,'color_hex':self.color.name(),'target_evidence':self.evidence.copy(),'manual_evidence':self.manual_evidence.copy(),'manual_unlock_coarse':self.unlock.isChecked()};self.done(QDialog.DialogCode.Accepted)
    def done(self,result):
        if isValid(self):self.timer.stop()
        super().done(result)


def prepare_solid_patch(before,action,spec,*,target,protected=None,exact_protected=None):
    import uuid
    scope=selection_mask_from_spec(spec,before.shape[:2])>0
    m=np.asarray(action['mask'],bool)
    evidence=np.asarray(action['target_evidence'],bool)
    allowed=visible_target_mask(target,before,scope,protected)
    manual=np.asarray(action.get('manual_evidence',np.zeros_like(scope)),bool)
    unlock=bool(action.get('manual_unlock_coarse',False))
    if unlock and exact_protected is None:raise ValueError('缺少精确保护蒙版，不能解除粗保护')
    manual_protection=exact_protected if unlock else protected
    manual_limit=scope if manual_protection is None else scope & ~np.asarray(manual_protection,bool)
    if m.shape!=scope.shape or evidence.shape!=scope.shape or manual.shape!=scope.shape or np.any(m&~((allowed&evidence)|(manual&manual_limit))) or not m.any():
        raise ValueError('纯色蒙版触及非日文层或已编辑区域，拒绝提交')
    x,y,w,h=cv2.boundingRect(m.astype(np.uint8));box=[x,y,x+w,y+h];local=m[y:y+h,x:x+w].astype(np.uint8)*255
    patch=np.zeros((h,w,4),np.uint8);patch[:,:,:3]=action['color'];patch[:,:,3]=local;blank=np.zeros_like(local)
    row={'id':'region-solid-'+uuid.uuid4().hex[:10],'enabled':True,'mode':'region_brush_reveal','tool_kind':'region_solid_paint','target_bbox':box,'reveal_patch_bbox':box,'reveal_mask_bbox':box,'origin':'region_composite_editor','brush_reveal_kind':'solid','target_only_cleanup':True,'manual_target_selection':bool(np.any(m&manual)),'manual_unlock_coarse':unlock,'solid_color':action['color_hex'],'selection_spec':spec}
    return {'box':box,'tr':blank,'ho':local,'restore':blank.copy(),'_prepared_brush':(row,local,patch)}
