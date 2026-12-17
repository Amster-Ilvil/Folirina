from __future__ import annotations

import copy
import json
import re
import uuid
from collections import OrderedDict
from pathlib import Path

from PySide6.QtCore import Qt, QPointF, QRectF, QSettings, QThread, QTimer, Signal, QUrl
from PySide6.QtGui import QColor, QDesktopServices, QImageReader, QPen, QPixmap, QBrush, QPolygonF, QPainterPath, QTransform
from PySide6.QtWidgets import (
    QAbstractItemView, QAbstractScrollArea, QButtonGroup, QSizePolicy, QCheckBox, QColorDialog, QComboBox, QFileDialog, QFrame, QGraphicsScene, QGraphicsItem, QInputDialog, QMenu, QMessageBox, QDialog, QDialogButtonBox, QFormLayout, QSpinBox,
    QGraphicsView, QGridLayout, QHBoxLayout, QHeaderView, QLabel, QListWidget, QListWidgetItem,
    QProgressBar, QPushButton, QScrollArea, QSplitter, QTableWidget, QTableWidgetItem, QTabWidget, QVBoxLayout, QWidget,
)

from . import roundtrip_service as service
from . import roundtrip_geometry as geo
from . import roundtrip_clean_preview as clean_preview
from . import roundtrip_imported_clean as imported_clean
from . import roundtrip_detect_clean as detect_clean
from .graphics_zoom import GraphicsZoomController
from . import roundtrip_workspace as ws
from .roundtrip_composite import read
from .roundtrip_detect import sha
from .roundtrip_registration import LAYERED_RETURN
from .roundtrip_review_scopes import automatic_review_order, proposed_review_group, scope_contains, select_review_scopes, shared_bubble_outline, with_bubble_scopes

ITEM_ROLE=Qt.ItemDataRole.UserRole
CHECKED=Qt.CheckState.Checked
UNCHECKED=Qt.CheckState.Unchecked
CENTER=Qt.AlignmentFlag.AlignCenter
LAMA_INK_STYLES={'auto':'自动判断','plain':'浅底黑字','outlined':'黑字白描边','color':'彩色拟声','white':'深底白字'}
IMAGE_FILTER='图片 (*.png *.jpg *.jpeg *.webp *.bmp *.tif *.tiff)'


PROVENANCE={
    'koharu':('Koharu','#1679e7'),
    'koharu_edited':('Koharu · 已调整','#7956d9'),
    'manual':('手动','#b26300'),
    'unknown':('已有','#516176'),
}
def origin_for(region, *, project=False):
    ident=str(region.get('id') or '')
    value=region.get('origin')
    if isinstance(value,str) and value in PROVENANCE:return value
    if region.get('label')=='manual' or re.fullmatch(r'm\d+',ident):return 'manual'
    if re.fullmatch(r'q\d+',ident) or (project and re.fullmatch(r'p\d+',ident)):return 'koharu'
    return 'unknown'


class RoundtripTask(QThread):
    result=Signal(str,object)
    fault=Signal(str,str)
    progress=Signal(int,int,str)

    def __init__(self, mode, jobs, out, model=None, parent=None):
        super().__init__(parent)
        self.mode=mode
        self.jobs=jobs
        self.out=out
        self.model=model

    def _detect_and_clean(self):
        try:session=service.model_session(*self.model)
        except Exception as exc:
            self.fault.emit('',str(exc));return
        rows=[];n=len(self.jobs)
        for i,(key,args) in enumerate(self.jobs):
            if self.isInterruptionRequested():break
            self.progress.emit(i,n*2,key+' · 检测')
            try:
                src=args[0]
                data=service.detect_page(session,src,include_sfx=args[1] if len(args)>1 else True)
                rows.append((i,key,src,data,args[2] if len(args)>2 else True,args[3] if len(args)>3 else False,args[4] if len(args)>4 else False,args[1] if len(args)>1 else True))
            except Exception as exc:self.fault.emit(key,str(exc))
        # The detector and LaMa must not compete for the same page memory.
        del session
        import gc
        gc.collect()
        for i,key,src,data,want,glyph,native,sfx in rows:
            value={'detection':data}
            if self.isInterruptionRequested():
                self.result.emit(key,value);continue
            self.progress.emit(n+i,n*2,key+' · 清底')
            if want:
                try:
                    if imported_clean.load(src,self.out):
                        self.result.emit(key,value)
                        self.progress.emit(n+i+1,n*2,key)
                        continue
                    if native:
                        state=detect_clean.prepare_native(src,data,self.out,include_sfx=sfx,stopped=self.isInterruptionRequested)
                    else:
                        state=detect_clean.prepare(src,data,self.out,stopped=self.isInterruptionRequested,**({"glyph_cleanup":True} if glyph else {}))
                    if state:
                        value['early_path']=state['path']
                        value['early_count']=len(state['keys'])
                        if native:value['early_native']=True
                        del state
                except Exception as exc:value['early_error']=str(exc)
            self.result.emit(key,value)
            self.progress.emit(n+i+1,n*2,key)

    def run(self):
        if self.mode=='detect':
            self._detect_and_clean();return
        total=len(self.jobs)
        for i,(key,args) in enumerate(self.jobs):
            if self.isInterruptionRequested():break
            self.progress.emit(i,total,key)
            try:
                if self.mode=='export':
                    src,meta=args
                    local=service.store_workspace_image(self.out,'00_原图',src)
                    if sha(local)!=meta['source_sha256']:raise ValueError('检测后原图已改变，请重检。')
                    dst=service.write_export(read(local),meta,local,self.out)
                    # Install the new manifest, including the digest of this export,
                    # not the previous digest inherited from a reopened project.
                    saved=json.loads(dst.with_suffix('.json').read_text(encoding='utf-8'))
                    value={'meta':saved,'export':dst,'workspace_source':local}
                elif self.mode=='guide_export':
                    from .roundtrip_translation_guide import export_guide
                    src,meta,marked_only=args
                    value=export_guide(src,meta,self.out,marked_only=marked_only)
                elif self.mode=='align':
                    src,ret,meta=args
                    local=service.store_workspace_image(self.out,'02_导入回传',ret,stem=Path(src).stem)
                    path,digest,metrics=service.intermediate(src,local,meta,self.out)
                    value={'registered':{'path':path,'return_sha256':digest,'aligned_sha256':sha(path),'metrics':metrics},'return':local}
                elif self.mode in {'live_ink_open','live_ink_apply'}:
                    from . import roundtrip_live_layout as layout
                    method=layout.open_edit if self.mode=='live_ink_open' else layout.apply_edit
                    state=method(*args,stopped=self.isInterruptionRequested)
                    if state is None:break
                    value={'live_layout':state}
                elif self.mode=='extract_ink':
                    from .roundtrip_ink_export import extract_page
                    value=extract_page(*args,self.out,stopped=self.isInterruptionRequested)
                    if value is None:break
                elif self.mode=='import_clean':
                    state=imported_clean.import_page(*args,self.out,stopped=self.isInterruptionRequested)
                    if state is None:break
                    value={'imported_clean':state}
                elif self.mode=='native_clean':
                    src,meta,sfx=args
                    state=detect_clean.prepare_native(src,meta,self.out,include_sfx=sfx,stopped=self.isInterruptionRequested)
                    if state is None:break
                    value={'clean_state':state}
                elif self.mode=='detect_clean_again':
                    src,meta,*options=args
                    state=detect_clean.prepare(src,meta,self.out,stopped=self.isInterruptionRequested,**({"glyph_cleanup":True} if options and options[0] else {}))
                    if state is None:break
                    value={'clean_state':state}
                elif self.mode=='clean_direct_finish':
                    if len(args)==1:
                        state=args[0]
                    else:
                        state=clean_preview.prepare(*args,self.out,direct=True,stopped=self.isInterruptionRequested)
                    if state is None:break
                    result=clean_preview.finish(state,stopped=self.isInterruptionRequested)
                    if result is None:break
                    value={'direct_output':result}
                elif self.mode in {'clean_prepare','clean_repair','clean_undo','clean_finish'}:
                    stopped=self.isInterruptionRequested
                    if self.mode=='clean_prepare':
                        src,ret,reg,meta,edits,selected,*extra=args
                        direct=bool(extra and extra[0])
                        state=clean_preview.prepare(src,ret,reg,meta,edits,self.out,selected_only=selected,direct=direct,stopped=stopped)
                    elif self.mode=='clean_repair':
                        *request,expand=args
                        state=clean_preview.repair(*request,stopped=stopped,clip=True,expand=expand)
                    elif self.mode=='clean_undo':
                        state=clean_preview.undo(*args,stopped=stopped)
                    else:
                        result=clean_preview.finish(*args,stopped=stopped)
                        if result is None:break
                        value={'output':result}
                        self.result.emit(key,value)
                        self.progress.emit(i+1,total,key)
                        continue
                    if state is None:break
                    value={'clean_state':state}
                elif self.mode=='auto_compose':
                    from .roundtrip_auto import run_auto_roundtrip
                    value=run_auto_roundtrip(*args,self.out,stopped=self.isInterruptionRequested,preview_first=True)
                    if value is None:break
                else:
                    dst=service.compose_page(*args,self.out,auto_continuation=True)
                    value={'output':dst}
                self.result.emit(key,value)
            except Exception as exc:
                self.fault.emit(key,str(exc))
            self.progress.emit(i+1,total,key)


class RoundtripCanvas(QGraphicsView):
    drawn=Signal(object)
    geometry_changed=Signal(str,object)
    edit_error=Signal(str)
    cancelled=Signal()
    region_picked=Signal(int)
    placement_edit_requested=Signal(int)

    def __init__(self):
        super().__init__()
        self.setScene(QGraphicsScene(self))
        self.setObjectName('roundtripCanvas')
        self.setMinimumSize(230,225)
        self.setSizePolicy(QSizePolicy.Policy.Expanding,QSizePolicy.Policy.Expanding)
        self.setSizeAdjustPolicy(QAbstractScrollArea.SizeAdjustPolicy.AdjustIgnored)
        self.setTransformationAnchor(QGraphicsView.ViewportAnchor.AnchorViewCenter)
        self.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.setResizeAnchor(QGraphicsView.ViewportAnchor.AnchorViewCenter)
        self._fit_mode='window'
        self._fit_pending=False
        self._zoom=GraphicsZoomController(self,on_manual_zoom=self._leave_fit)
        self._scrollbars(False)
        self.image_size=(0,0)
        self.mode='pan';self.target='clear';self._selected=None
        self._points=[];self._hover=None;self._draft=[];self._edit_items=[];self._drag=None
        self.setMouseTracking(True);self.viewport().setMouseTracking(True)
        self._start=None
        self._rubber=None
        self._overlays=[]
        self._pix=None
        self._preview_key=None
        self._preview_cache=OrderedDict()
        self.brush_width=32
        self._brush_points=[];self._brush_path=None;self._brush_item=None
        self._pick_start=None;self._pick_rows=[]
        self.setDragMode(QGraphicsView.DragMode.ScrollHandDrag)

    def load(self,path,*,preserve_view=False):
        key=None
        if path:
            try:
                resolved=Path(path).resolve()
                st=resolved.stat()
                key=(resolved,st.st_mtime_ns,st.st_size,st.st_ino)
            except OSError:
                pass
        if key is not None and key==self._preview_key and self._pix is not None:
            return
        self._preview_key=None
        self._zoom.cancel_pending()
        mode=self._fit_mode or 'window'
        old_size=self.image_size
        previous_center=self.mapToScene(self.viewport().rect().center())
        previous_scale=self.transform().m11()
        manual=bool(preserve_view and self._fit_mode is None and self._pix is not None)
        previous_width_fit=bool(preserve_view and self._fit_mode in ('width','cover') and self._pix is not None)
        self.scene().clear()
        self._brush_points=[];self._brush_path=None;self._brush_item=None
        self._pick_start=None;self._pick_rows=[]
        self._rubber=None; self._start=None; self._overlays=[]; self._pix=None
        self._edit_items=[];self._draft=[];self._drag=None;self._hover=None;self._points=[];self._selected=None
        self.image_size=(0,0)
        if not path:
            item=self.scene().addText('添加原图后，在这里检查预览与文字范围')
            item.setDefaultTextColor(QColor('#718096'))
            self.setSceneRect(item.boundingRect().adjusted(-50,-60,50,60))
        else:
            cached=self._preview_cache.pop(key,None)
            if cached is None:
                reader=QImageReader(str(path));reader.setAutoTransform(True)
                img=reader.read()
                if img.isNull():
                    item=self.scene().addText('无法读取图像')
                    self.setSceneRect(item.boundingRect().adjusted(-50,-60,50,60))
                    self.fit(mode)
                    return
                size=(img.width(),img.height())
                # The scene keeps original coordinates; only the view raster is limited.
                if max(size)>2300:
                    img=img.scaled(2300,2300,Qt.AspectRatioMode.KeepAspectRatio,Qt.TransformationMode.SmoothTransformation)
                cached=(QPixmap.fromImage(img),size)
            pix,self.image_size=cached
            if key is not None:
                self._preview_key=key
                self._preview_cache[key]=cached
                while len(self._preview_cache)>3:
                    self._preview_cache.popitem(last=False)
            self._pix=self.scene().addPixmap(pix)
            self._pix.setTransform(QTransform.fromScale(
                self.image_size[0]/pix.width(),self.image_size[1]/pix.height()))
            self.setSceneRect(0,0,*self.image_size)
        if manual and self._pix is not None and all(old_size):
            # Same-page comparison stays on the same bubble at the same visual
            # magnification, even if the original return raster is larger.
            ratio=old_size[0]/self.image_size[0]
            factor=max(.05,min(12.,previous_scale*ratio))
            self._leave_fit()
            self.setTransform(QTransform.fromScale(factor,factor))
            self.centerOn(previous_center.x()*self.image_size[0]/old_size[0],
                          previous_center.y()*self.image_size[1]/old_size[1])
        else:
            self.fit(mode)
            if previous_width_fit and self._pix is not None and all(old_size):
                self._fit_pending=False
                self.centerOn(previous_center.x()*self.image_size[0]/old_size[0],
                              previous_center.y()*self.image_size[1]/old_size[1])

    def _scrollbars(self, show):
        horizontal = Qt.ScrollBarPolicy.ScrollBarAsNeeded if show is True else Qt.ScrollBarPolicy.ScrollBarAlwaysOff
        vertical = Qt.ScrollBarPolicy.ScrollBarAlwaysOn if show == 'width' else horizontal
        self.setHorizontalScrollBarPolicy(horizontal)
        self.setVerticalScrollBarPolicy(vertical)

    def _leave_fit(self):
        self._fit_mode=None
        self._scrollbars(True)

    def _schedule_fit(self):
        if getattr(self,'_fit_mode',None) and not self._fit_pending:
            self._fit_pending=True
            QTimer.singleShot(0,self._apply_fit)

    def _apply_fit(self):
        if not self._fit_pending:return
        self._fit_pending=False
        if not self._fit_mode or self._pix is None or min(self.viewport().width(),self.viewport().height())<8:
            return
        rect=self.sceneRect()
        if self._fit_mode=='width':
            factor=(self.viewport().width()-8)/rect.width()
            self.setTransform(QTransform.fromScale(factor,factor))
            self.centerOn(rect.center().x(), min(rect.center().y(), self.viewport().height()/factor/2))
        else:
            # Explicit transform uses the full viewport and keeps the original
            # aspect ratio. Fill may crop the visible viewport, never the file.
            vw,vh=self.viewport().width()-4,self.viewport().height()-4
            if self._fit_mode=='cover':factor=max((vw+4)/rect.width(),(vh+4)/rect.height())
            else:factor=min(vw/rect.width(),vh/rect.height())
            self.setTransform(QTransform.fromScale(factor,factor))
            self.centerOn(rect.center())

    def fit(self,mode='window'):
        self._zoom.cancel_pending()
        self._fit_mode=mode
        self._scrollbars('width' if mode=='width' and self._pix is not None else False)
        if self._pix is None:
            self.resetTransform()
            self.centerOn(self.sceneRect().center())
        else:
            self._fit_pending=True
            self._apply_fit()
            self._schedule_fit()

    def resizeEvent(self,event):
        super().resizeEvent(event)
        self._schedule_fit()

    def actual_size(self):
        if self._pix is not None:
            self._zoom.cancel_pending()
            self._leave_fit()
            self.resetTransform()
            self.centerOn(self.sceneRect().center())

    def zoom_by(self,factor):
        if self._pix is not None:
            self._zoom.zoom_now(factor)

    def event(self,event):
        zoom=getattr(self,'_zoom',None)
        if zoom is not None and getattr(self,'_pix',None) is not None and zoom.handle_native_event(event):
            return True
        return super().event(event)

    def remove_items(self, seq):
        for item in seq:
            if item.scene() is self.scene():self.scene().removeItem(item)
        seq.clear()

    def _pen(self,color,width=1.6,dash=False):
        pen=QPen(QColor(color),width);pen.setCosmetic(True)
        if dash:pen.setStyle(Qt.PenStyle.DashLine)
        return pen

    def _outline(self,s,pen):
        if geo.is_polygon(s):
            return self.scene().addPolygon(QPolygonF([QPointF(x,y) for x,y in s]),pen)
        a,b,c,d=s
        return self.scene().addRect(a,b,c-a,d-b,pen)

    def _outline_area(self, members, active=False):
        for key,color in [('clear','#00a991'),('donor','#3384ff')]:
            path=QPainterPath()
            for edit in members:
                element=QPainterPath()
                shape=edit[key]
                if geo.is_polygon(shape):
                    element.addPolygon(QPolygonF([QPointF(x,y) for x,y in shape]))
                    element.closeSubpath()
                else:
                    a,b,c,d=shape
                    element.addRect(a,b,c-a,d-b)
                path=path.united(element)
            line=self.scene().addPath(path,self._pen(color,2.9 if active else 1.8,key=='donor'))
            line.setZValue(2);line.setAcceptedMouseButtons(Qt.MouseButton.NoButton)
            self._overlays.append(line)

    def show_repair_guard(self,crop,guard):
        import cv2
        import numpy as np
        contours,_=cv2.findContours(guard.astype(np.uint8),cv2.RETR_LIST,cv2.CHAIN_APPROX_SIMPLE)
        x,y=crop[1].start,crop[0].start
        pen=self._pen('#008e81',2.0,True)
        for contour in contours:
            if len(contour)<3 or cv2.contourArea(contour)<4:continue
            points=QPolygonF([QPointF(float(q[0])+x,float(q[1])+y) for q in contour[:,0]])
            item=self.scene().addPolygon(points,pen)
            item.setZValue(3);item.setAcceptedMouseButtons(Qt.MouseButton.NoButton)
            self._overlays.append(item)

    def boxes(self,rows,index,*,mark_sources=False,show_outlines=True,spill_boxes=(),proposal=(),pick_key='clear',table_indices=None):
        self.remove_items(self._overlays)
        self._selected=None
        self._direct_chips=[]
        self._pick_rows=rows if show_outlines else []
        self._pick_key=pick_key
        self._pick_indices=list(table_indices) if table_indices is not None else list(range(len(rows)))
        if self._pix is None:return
        for box in spill_boxes:
            try:service.rect(box,*self.image_size)
            except (TypeError,ValueError):continue
            edge=self._outline(box,self._pen('#e27b19',2.0,True))
            edge.setAcceptedMouseButtons(Qt.MouseButton.NoButton)
            edge.setZValue(1)
            self._overlays.append(edge)
        if pick_key=='direct':
            for i,r in enumerate(rows):
                on=r['checked'];shape=r['direct']
                color='#087c55' if on else '#ae511d'
                edge=self._outline(shape,self._pen(color,2.4,not on))
                edge.setAcceptedMouseButtons(Qt.MouseButton.NoButton);edge.setZValue(4);self._overlays.append(edge)
                label=('✓ ' if on else '□ ')+str(self._pick_indices[i]+1)
                x,y,*_=geo.bounds(shape)
                chip=self.scene().addRect(0,0,24+7*len(label),24,QPen(Qt.PenStyle.NoPen),QBrush(QColor(color)))
                chip.setPos(x,y);chip.setFlag(QGraphicsItem.GraphicsItemFlag.ItemIgnoresTransformations)
                chip.setAcceptedMouseButtons(Qt.MouseButton.NoButton);chip.setZValue(5)
                tag=self.scene().addSimpleText(label);tag.setBrush(QBrush(QColor('#ffffff')))
                tag.setParentItem(chip);tag.setPos(4,1);tag.setAcceptedMouseButtons(Qt.MouseButton.NoButton)
                self._overlays.append(chip)
                self._direct_chips.append((self._pick_indices[i],chip))
            self.paint_edit()
            return
        if pick_key=='placement':
            for i,r in enumerate(rows):
                if i==index:self._selected=r
                if not show_outlines:continue
                shape=r.get('placement')
                if not shape:continue
                color='#a12fbd'
                if i==index and self.mode=='edit' and self.target=='placement':
                    continue  # the draggable outline already marks this group
                edge=self._outline(shape,self._pen(color,2.8 if i==index else 1.5,i!=index))
                edge.setAcceptedMouseButtons(Qt.MouseButton.NoButton);edge.setZValue(4)
                self._overlays.append(edge)
                label=str((self._pick_indices[i] if i<len(self._pick_indices) else i)+1)
                a,b,*_=geo.bounds(shape)
                chip=self.scene().addRect(0,-19,15+6*len(label),16,QPen(Qt.PenStyle.NoPen),QBrush(QColor(color)))
                chip.setPos(a,b);chip.setFlag(QGraphicsItem.GraphicsItemFlag.ItemIgnoresTransformations)
                chip.setAcceptedMouseButtons(Qt.MouseButton.NoButton);chip.setZValue(5)
                tag=self.scene().addSimpleText(label);tag.setBrush(QBrush(QColor('#ffffff')))
                tag.setParentItem(chip);tag.setPos(4,-21);tag.setAcceptedMouseButtons(Qt.MouseButton.NoButton)
                self._overlays.append(chip)
            self.paint_edit()
            return
        groups={}
        for i,r in enumerate(rows):
            if i==index:self._selected=r
            if not show_outlines:continue
            token=r.get('whole_area')
            if token:
                groups.setdefault(token,[]).append((i,r))
                continue
            if i in proposal:continue
            if mark_sources:
                name,color=PROVENANCE[origin_for(r)]
                pending=bool(r.get('focus_review'))
                self._overlays.append(self._outline(r['clear'],self._pen(color,2.5 if i==index else 1.4,pending)))
                a,b,*_=geo.bounds(r['clear'])
                chip_text=str(i+1)+('?' if pending else '')
                chip=self.scene().addRect(0,-15,12+5*len(chip_text),14,QPen(Qt.PenStyle.NoPen),QBrush(QColor(color)))
                chip.setPos(a,b)
                chip.setFlag(QGraphicsItem.GraphicsItemFlag.ItemIgnoresTransformations)
                chip.setAcceptedMouseButtons(Qt.MouseButton.NoButton)
                chip.setZValue(2)
                tag=self.scene().addSimpleText(chip_text)
                tag.setBrush(QBrush(QColor('#ffffff')))
                tag.setParentItem(chip)
                tag.setPos(3,-17)
                tag.setAcceptedMouseButtons(Qt.MouseButton.NoButton)
                self._overlays.append(chip)
            elif i!=index:
                self._overlays.append(self._outline(r['clear'],self._pen('#32a36a' if r['approved'] else '#dc9b35',1.0)))
            else:
                for key,color in [('clear','#15a873'),('donor','#2979ff')]:
                    self._overlays.append(self._outline(r[key],self._pen(color,2.1,key=='donor')))
        for members in groups.values():
            self._outline_area([r for _,r in members],any(i==index for i,_ in members))
        if proposal:self._outline_area([rows[i] for i in proposal],True)
        self.paint_edit()

    def _brush_reset(self):
        if self._brush_item is not None:self.scene().removeItem(self._brush_item)
        self._brush_item=None;self._brush_path=None;self._brush_points=[]

    def _brush_extend(self,p):
        q=self._point_int(p)
        if q==self._brush_points[-1] or len(self._brush_points)>=4096:return
        self._brush_points.append(q)
        self._brush_path.lineTo(QPointF(*q));self._brush_item.setPath(self._brush_path)

    def _handles(self,s):
        if self.target=='placement':
            a,b,c,d=s
            return [(k,QPointF(x,y)) for k,x,y in [('lt',a,b),('rt',c,b),('rb',c,d),('lb',a,d)]]
        if geo.is_polygon(s):return [(i,QPointF(*p)) for i,p in enumerate(s)]
        a,b,c,d=s
        return [(k,QPointF(x,y)) for k,x,y in [
            ('lt',a,b),('t',(a+c)/2,b),('rt',c,b),('r',c,(b+d)/2),('rb',c,d),
            ('b',(a+c)/2,d),('lb',a,d),('l',a,(b+d)/2)]]

    def paint_edit(self):
        self.remove_items(self._edit_items)
        self.remove_items(self._draft)
        if self._pix is None:return
        if self.mode=='edit' and self._selected:
            shape=self._drag['preview'] if self._drag is not None else self._selected[self.target]
            hue={'clear':'#0da369','placement':'#9a35bb'}.get(self.target,'#2171ff')
            edge=self._outline(shape,self._pen(hue,2.8 if self.target=='placement' else 2.5))
            edge.setZValue(8);self._edit_items.append(edge)
            for _,p in self._handles(shape):
                size=6.5 if self.target=='placement' else 3.9
                node=self.scene().addEllipse(-size,-size,2*size,2*size,self._pen(hue,1.7),QBrush(QColor('white')))
                node.setFlag(QGraphicsItem.GraphicsItemFlag.ItemIgnoresTransformations);node.setPos(p);node.setZValue(9)
                self._edit_items.append(node)
        if self.mode=='polygon' and self._points:
            pen=self._pen('#287cff',2)
            chain=[QPointF(x,y) for x,y in self._points]
            if self._hover is not None:chain.append(self._hover)
            for a,b in zip(chain,chain[1:]):self._draft.append(self.scene().addLine(a.x(),a.y(),b.x(),b.y(),pen))
            for x,y in self._points:
                node=self.scene().addEllipse(-3,-3,6,6,pen,QBrush(QColor('white')))
                node.setFlag(QGraphicsItem.GraphicsItemFlag.ItemIgnoresTransformations);node.setPos(QPointF(x,y));node.setZValue(10)
                self._draft.append(node)

    def set_draw(self,on):
        self.set_mode('rectangle' if on else 'pan')

    def set_mode(self,mode,target='clear'):
        self._brush_reset()
        self._pick_start=None
        self.mode=mode
        self.target=target
        self._points=[];self._hover=None;self._drag=None
        self._start=None
        if self._rubber is not None:
            self.scene().removeItem(self._rubber);self._rubber=None
        self.setDragMode(QGraphicsView.DragMode.ScrollHandDrag if mode=='pan' else QGraphicsView.DragMode.NoDrag)
        self.viewport().setCursor(Qt.CursorShape.ArrowCursor if mode=='pan' else Qt.CursorShape.CrossCursor)
        self.paint_edit()
        if mode!='pan':self.setFocus()

    def wheelEvent(self,event):
        if self._pix is None:return super().wheelEvent(event)
        self._zoom.handle_wheel(event)
        event.accept()

    def _point(self,event):
        p=self.mapToScene(event.position().toPoint())
        return QPointF(max(0,min(self.image_size[0],p.x())),max(0,min(self.image_size[1],p.y())))

    def _point_int(self,p):
        w,h=self.image_size
        return [min(w-1,round(p.x())),min(h-1,round(p.y()))]

    def nearest(self,event,shape):
        pt=event.position()
        for key,p in self._handles(shape):
            q=self.mapFromScene(p)
            if (pt.x()-q.x())**2+(pt.y()-q.y())**2<=81:return key
        return None

    def finish_polygon(self):
        try: v=geo.validate(self._points,*self.image_size)
        except ValueError as exc:self.edit_error.emit(str(exc));return
        self.drawn.emit(v)

    def mousePressEvent(self,event):
        if self.mode=='pan' or self._pix is None:
            self._pick_start=event.position().toPoint() if self._pix is not None and event.button()==Qt.MouseButton.LeftButton else None
            return super().mousePressEvent(event)
        p=self._point(event)
        button=event.button()
        if self.mode=='brush' and button==Qt.MouseButton.LeftButton:
            self._brush_reset()
            q=self._point_int(p);self._brush_points=[q]
            self._brush_path=QPainterPath(QPointF(*q))
            self._brush_path.lineTo(q[0]+.01,q[1]+.01)
            pen=QPen(QColor(41,126,227,145),self.brush_width,Qt.PenStyle.SolidLine,Qt.PenCapStyle.RoundCap,Qt.PenJoinStyle.RoundJoin)
            self._brush_item=self.scene().addPath(self._brush_path,pen)
            self._brush_item.setZValue(8)
            event.accept();return
        if self.mode=='polygon':
            if button==Qt.MouseButton.RightButton:
                if self._points:self._points.pop()
            elif button==Qt.MouseButton.LeftButton:
                q=self._point_int(p)
                if len(self._points)>=3 and (self.mapFromScene(QPointF(*self._points[0]))-event.position().toPoint()).manhattanLength()<=10:
                    self.finish_polygon();event.accept();return
                if q not in self._points and len(self._points)<96:self._points.append(q)
            self.paint_edit();event.accept();return
        if self.mode=='rectangle' and button==Qt.MouseButton.LeftButton:
            self._start=p
            self._rubber=self.scene().addRect(QRectF(p,p),self._pen('#287cff',2))
            event.accept();return
        if self.mode=='edit' and self._selected:
            s=self._selected[self.target]
            hit=self.nearest(event,s)
            if button==Qt.MouseButton.RightButton and geo.is_polygon(s) and hit is not None and len(s)>3:
                self.geometry_changed.emit(self.target,[v for i,v in enumerate(s) if i!=hit]);event.accept();return
            inside=QPolygonF([QPointF(x,y) for x,y in geo.vertices(s)]).containsPoint(p,Qt.FillRule.OddEvenFill)
            if button==Qt.MouseButton.LeftButton and (hit is not None or inside):
                self._drag=dict(start=p,ref=copy.deepcopy(s),preview=copy.deepcopy(s),hit=hit)
            elif button==Qt.MouseButton.LeftButton and self.target=='placement':
                for idx,row in enumerate(self._pick_rows):
                    a,b,c,d=row['placement']
                    if a<=p.x()<c and b<=p.y()<d:
                        self.region_picked.emit(self._pick_indices[idx]);break
            event.accept();return
        super().mousePressEvent(event)

    def mouseDoubleClickEvent(self,event):
        if (self._pix is not None and self.mode=='pan' and self._pick_key=='placement'
                and event.button()==Qt.MouseButton.LeftButton):
            point=self._point(event)
            hits=[]
            for i,row in enumerate(self._pick_rows):
                x,y,u,v=row['placement']
                if x<=point.x()<u and y<=point.y()<v:
                    hits.append(((u-x)*(v-y),self._pick_indices[i]))
            if hits:
                self.placement_edit_requested.emit(min(hits)[1]);event.accept();return
        if self.mode=='polygon':
            self.finish_polygon();event.accept();return
        if self.mode=='edit' and self._selected and self._pix is not None:
            s=self._selected[self.target]
            if geo.is_polygon(s) and len(s)<96 and self.nearest(event,s) is None:
                v=self._point_int(self._point(event)); best=None
                for i,a in enumerate(s):
                    b=s[(i+1)%len(s)]
                    dx,dy=b[0]-a[0],b[1]-a[1]
                    k=max(0,min(1,((v[0]-a[0])*dx+(v[1]-a[1])*dy)/max(1,dx*dx+dy*dy)))
                    p=QPointF(a[0]+k*dx,a[1]+k*dy)
                    q=self.mapFromScene(p); distance=(q-event.position().toPoint()).manhattanLength()
                    if best is None or distance<best[0]:best=(distance,i,self._point_int(p))
                if best and best[0]<=11 and best[2] not in s:
                    seq=copy.deepcopy(s);seq.insert(best[1]+1,best[2]);self.geometry_changed.emit(self.target,seq)
            event.accept();return
        super().mouseDoubleClickEvent(event)

    def mouseMoveEvent(self,event):
        if self._pix is None:return super().mouseMoveEvent(event)
        p=self._point(event)
        if self._brush_points:
            self._brush_extend(p);event.accept();return
        if self._rubber is not None:
            self._rubber.setRect(QRectF(self._start,p).normalized());return
        if self.mode=='polygon':
            self._hover=p;self.paint_edit();return
        if self._drag is not None:
            info=self._drag;ref=info['ref'];key=info['hit'];w,h=self.image_size
            if key is None:v=geo.translate(ref,p.x()-info['start'].x(),p.y()-info['start'].y(),w,h)
            elif self.target=='placement':
                a,b,c,d=ref;cx,cy=(a+c)/2,(b+d)/2
                vx,vy=(a if 'l' in key else c)-cx,(b if 't' in key else d)-cy
                dx,dy=p.x()-info['start'].x(),p.y()-info['start'].y()
                factor=max(.25,min(3.2,1+(dx*vx+dy*vy)/max(1,vx*vx+vy*vy)))
                v=[round(cx+(a-cx)*factor),round(cy+(b-cy)*factor),
                   round(cx+(c-cx)*factor),round(cy+(d-cy)*factor)]
            elif geo.is_polygon(ref):
                v=copy.deepcopy(ref);v[key]=self._point_int(p)
            else:
                a,b,c,d=ref
                if 'l' in key:a=max(0,min(c-3,round(p.x())))
                if 'r' in key:c=min(w,max(a+3,round(p.x())))
                if 't' in key:b=max(0,min(d-3,round(p.y())))
                if 'b' in key:d=min(h,max(b+3,round(p.y())))
                v=[a,b,c,d]
            info['preview']=v;self.paint_edit();return
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self,event):
        if self._brush_points and event.button()==Qt.MouseButton.LeftButton:
            self._brush_extend(self._point(event))
            points=self._brush_points;self._brush_reset()
            try:shape=geo.brush_shape(points,self.brush_width,*self.image_size)
            except ValueError as exc:self.edit_error.emit(str(exc))
            else:self.drawn.emit(shape)
            event.accept();return
        if self.mode=='pan' and self._pick_start is not None:
            press=self._pick_start;self._pick_start=None
            super().mouseReleaseEvent(event)
            if (press-event.position().toPoint()).manhattanLength()<=5:
                p=self._point(event);hits=[]
                if getattr(self,'_pick_key',None)=='direct':
                    point=event.position()
                    for idx,badge in reversed(getattr(self,'_direct_chips',[])):
                        transform=badge.deviceTransform(self.viewportTransform())
                        if transform.mapRect(badge.rect()).contains(point):
                            self.region_picked.emit(idx)
                            return
                for i,row in enumerate(self._pick_rows):
                    shape=row.get(getattr(self,'_pick_key','clear'),row['clear'])
                    if QPolygonF([QPointF(x,y) for x,y in geo.vertices(shape)]).containsPoint(p,Qt.FillRule.OddEvenFill):
                        a,b,c,d=geo.bounds(shape)
                        table_index=self._pick_indices[i] if i<len(self._pick_indices) else i
                        hits.append(((c-a)*(d-b),table_index))
                if hits:self.region_picked.emit(min(hits)[1])
            return
        if self._rubber is not None:
            r=QRectF(self._start,self._point(event)).normalized()
            self.scene().removeItem(self._rubber);self._rubber=None;self._start=None
            if r.width()>=4 and r.height()>=4:self.drawn.emit([round(r.left()),round(r.top()),round(r.right()),round(r.bottom())])
            return
        if self._drag is not None:
            v=self._drag['preview'];ref=self._drag['ref'];hit=self._drag['hit'];self._drag=None
            if v!=ref:self.geometry_changed.emit('placement_scale' if self.target=='placement' and hit else self.target,v)
            self.paint_edit();return
        super().mouseReleaseEvent(event)

    def keyPressEvent(self,event):
        k=event.key()
        if k==Qt.Key.Key_Escape and self.mode!='pan':
            self.cancelled.emit();event.accept();return
        if self.mode=='polygon':
            if k in (Qt.Key.Key_Return,Qt.Key.Key_Enter):self.finish_polygon();event.accept();return
            if k in (Qt.Key.Key_Backspace,Qt.Key.Key_Delete) and self._points:
                self._points.pop();self.paint_edit();event.accept();return
        arrows={Qt.Key.Key_Left:(-1,0),Qt.Key.Key_Right:(1,0),Qt.Key.Key_Up:(0,-1),Qt.Key.Key_Down:(0,1)}
        if self.mode=='edit' and self._selected and k in arrows:
            x,y=arrows[k]
            m=10 if event.modifiers()&Qt.KeyboardModifier.ShiftModifier else 1
            self.geometry_changed.emit(self.target,geo.translate(self._selected[self.target],x*m,y*m,*self.image_size))
            event.accept();return
        super().keyPressEvent(event)


class RoundtripPage(QWidget):
    def __init__(self,studio):
        super().__init__()
        self.setObjectName('roundtripPage')
        self.studio=studio
        self.settings=QSettings('Folirina','TextRoundtrip')
        self.model=service.existing_model(studio.state.config,str(self.settings.value('model','') or ''))
        # Remember the last location for Open, never as the new import target.
        self.dest=None
        self.pages={}
        self._project_context=None
        self._standalone=None
        self._edits_loading=False
        self._draw_kind=None
        self._clean_repair_session=None
        self._task=None
        self._mode=''
        self._ok=0
        self._failed=0
        self._hidden_error=False
        self._build()

    def _button(self,name,fn,row,style=''):
        b=QPushButton(name,self)
        if style:b.setObjectName(style)
        b.clicked.connect(fn)
        row.addWidget(b)
        return b

    def _build(self):
        root=QVBoxLayout(self)
        root.setContentsMargins(0,0,0,0);root.setSpacing(0)
        self.title=QLabel('提取与回贴',self);self.title.setObjectName('sectionTitle')
        self.tools_btn=QPushButton('批量与设置 ▾',self);self.tools_btn.setCheckable(True)
        self.tools_btn.setObjectName('pageNav')

        actions=QFrame();actions.setObjectName('card')
        opts=QVBoxLayout(actions);opts.setContentsMargins(8,5,8,5);opts.setSpacing(4)
        details=QFrame();self.more_actions=details
        more_opts=QVBoxLayout(details);more_opts.setContentsMargins(0,0,0,0);more_opts.setSpacing(4)
        setup=QHBoxLayout();more_opts.addLayout(setup)
        setup_files=QHBoxLayout();more_opts.addLayout(setup_files)
        extra_review=QHBoxLayout()
        self.tools_btn.toggled.connect(details.setVisible)
        self.tools_btn.toggled.connect(lambda opened:self.tools_btn.setText('批量与设置 ▴' if opened else '批量与设置 ▾'))
        self.new_workspace_btn=self._button('新建工作区',self.new_workspace,setup,'softPrimary')
        self.output_btn=self.new_workspace_btn
        self.model_btn=self._button('更换本机模型',lambda:None,setup)
        model_menu=QMenu(self.model_btn)
        model_menu.addAction('复用 Folirina 模型中心配置',self.reuse_model)
        model_menu.addSeparator()
        self.model_variant_actions={}
        for variant,label in [('1152','使用本机 Koharu 1152'),('highres','使用本机 HighRes 1920')]:
            action=model_menu.addAction(label,lambda _checked=False,v=variant:self.use_koharu_variant(v))
            action.setEnabled(bool(service.koharu_model_for_variant(variant,self.studio.state.config)))
            self.model_variant_actions[variant]=action
        model_menu.addSeparator()
        model_menu.addAction('选择现有 Koharu 模型目录',self.pick_model_dir)
        model_menu.addAction('选择现有 Koharu 1152 ONNX 文件',self.pick_model)
        self.model_btn.setMenu(model_menu)
        self.reopen_btn=self._button('重读清单',self.read_exports,setup_files)
        self.workspace_open_btn=QPushButton('打开工作区',self)
        self.workspace_open_btn.setObjectName('softPrimary')
        self.workspace_open_btn.clicked.connect(self.pick_portable_workspace)

        self.setup_label=QPushButton('工作区目录')
        self.setup_label.setObjectName('compactAction')
        self.setup_label.setMaximumWidth(215)
        self.setup_label.clicked.connect(self.open_workspace_directory)
        setup_files.addWidget(self.setup_label,1)
        setup.addStretch(1)
        model_row=QHBoxLayout();more_opts.addLayout(model_row)
        self.model_label=QLabel('');self.model_label.setWordWrap(True);model_row.addWidget(self.model_label,1);self.model_status()
        self.sfx_checkbox=QCheckBox('检测并导出拟声词')
        self.sfx_checkbox.setObjectName('roundtripIncludeSfx')
        self.sfx_checkbox.setChecked(self.settings.value('includeSfx',True,type=bool))
        self.sfx_checkbox.setAccessibleDescription('仅影响提取与回贴的后续检测和导出；不会改动已导出的文件。')
        self.sfx_checkbox.toggled.connect(self._sfx_toggled)
        self.model_home_btn=self._button('没有模型？',self.open_model_download,model_row)
        self.legacy_btn=self._button('读取旧版目录',self.pick_dest,model_row)
        self.legacy_btn.setAccessibleDescription('仅用于旧目录缺少原图时迁移。原图完整的工程请用「打开工作区」。')
        model_row.addWidget(self.sfx_checkbox)
        clean_options=QHBoxLayout();more_opts.addLayout(clean_options)
        self.detect_clean_checkbox=QCheckBox('检测时生成清底')
        self.detect_clean_checkbox.setChecked(self.settings.value('detectClean',True,type=bool))
        self.detect_clean_checkbox.setAccessibleDescription('检测结束直接用原图和文字框生成清底，不需要 Gemini 图。')
        self.detect_clean_checkbox.toggled.connect(lambda on:self.settings.setValue('detectClean',on))
        clean_options.addWidget(self.detect_clean_checkbox)
        self.glyph_clean_checkbox=QCheckBox('字形分段清底（试验）')
        self.glyph_clean_checkbox.setChecked(self.settings.value('glyphClean',False,type=bool))
        self.glyph_clean_checkbox.toggled.connect(lambda on:self.settings.setValue('glyphClean',on))
        self.glyph_clean_checkbox.setAccessibleDescription('只用于清底预览。独立字形分段清除；与画线连成一片的高风险部分留待复核。不扩大导出或回贴范围。')
        clean_options.addWidget(self.glyph_clean_checkbox)
        self.native_clean_checkbox=QCheckBox('Koharu 原生清底（本机）')
        self.native_clean_checkbox.setChecked(self.settings.value('koharuNativeClean',False,type=bool))
        self.native_clean_checkbox.setAccessibleDescription('连接已打开的 Koharu 桌面应用。请打开专用空项目；模型和拟声词以 Koharu 内的设置为准。')
        self.native_clean_checkbox.toggled.connect(self._native_cleanup_toggled)
        clean_options.addWidget(self.native_clean_checkbox)
        clean_options.addStretch(1)

        pipeline=QVBoxLayout();opts.addLayout(pipeline)
        single_row=QHBoxLayout();self.single_flow=single_row;pipeline.addLayout(single_row)
        single_title=QLabel('当前页');single_title.setObjectName('hint');single_row.addWidget(single_title)
        self.detect_btn=self._button('① 检测',self.start_detect,single_row,'primary')
        self.export_btn=self._button('② 导出',self.export_current,single_row,'softPrimary')
        self.single_return_btn=self._button('③ 选回传图并配准',self.pick_one_return,single_row,'softPrimary')
        self.compose_btn=self._button('④ 合成当前页',self.start_compose_current,single_row,'primary')
        self.auto_compose_btn=self._button('一键回贴',self.start_auto_compose,single_row,'primary')
        self.guide_export_btn=self._button('导出白底翻译图',self.export_translation_guide,single_row,'softPrimary')
        single_row.addStretch(1)
        self.direct_row=QWidget()
        direct_flow=QHBoxLayout(self.direct_row);direct_flow.setContentsMargins(0,0,0,0)
        self.direct_unchecked=QCheckBox('一键回贴时跳过逐框检查')
        self.direct_unchecked.setAccessibleDescription('启用后，一键回贴将跳过逐框确认；单独的「直接回贴」按钮始终执行此模式。')
        self.direct_unchecked.toggled.connect(self._toggle_direct_unchecked)
        direct_flow.addWidget(self.direct_unchecked)
        self.direct_finish_btn=self._button('直接回贴',self.start_direct_finish,direct_flow,'primary')
        self.direct_finish_btn.setAccessibleDescription('回贴当前页勾选的译字区域，跳过逐框检查，成品另存。')
        self.direct_pick_btn=self._button('在图上勾选回贴框',self.open_direct_selection,direct_flow,'softPrimary')
        self.direct_hint=QLabel('先导入并配准白底译图')
        self.direct_hint.setObjectName('hint')
        direct_flow.addWidget(self.direct_hint);direct_flow.addStretch(1)
        pipeline.addWidget(self.direct_row)
        batch_row=QHBoxLayout();more_opts.addLayout(batch_row)
        batch_title=QLabel('批量');batch_title.setObjectName('hint');batch_row.addWidget(batch_title)
        self.batch_detect_btn=self._button('检测队列',self.start_detect_batch,batch_row)
        self.batch_export_btn=self._button('导出已检测页',self.export_batch,batch_row)
        self.return_btn=self._button('导入回传并配准',self.pick_returns,batch_row)
        self.batch_compose_btn=self._button('合成已审核页',self.start_compose_batch,batch_row)
        batch_row.addStretch(1)
        support_row=QHBoxLayout();more_opts.addLayout(support_row);more_opts.addLayout(extra_review)
        self.open_btn=self._button('打开成品目录',self.open_result,support_row)
        self.guide_open_btn=self._button('打开白底图目录',self.open_translation_guides,support_row)
        self.guide_select_btn=self._button('自选角标导出…',self.export_selected_guide,support_row)
        self.ink_btn=self._button('提取字层',self.start_ink_preview,single_row,'softPrimary')
        single_row.insertWidget(single_row.count()-1,self.ink_btn)
        self.open_ink_btn=self._button('打开字层目录',self.open_ink_directory,support_row)
        self.next_ink_btn=self._button('下一字层待查',self.next_ink_review,support_row)
        self.ink_btn.setAccessibleDescription('用已配准的整图提取透明字层。只记录预览，不勾选、不清字、不覆盖成品。')
        self.save_btn=self._button('保存复核',self.save_review_state,extra_review)
        self.next_review_btn=self._button('下一待审框',self.next_review,extra_review)
        self.no_paste_btn=self._button('标记无需替换',self.toggle_no_paste,extra_review)
        self.whole_area_btn=self._button('整区替换',self.toggle_whole_area,extra_review,'softPrimary')
        self._area_proposal=()
        support_row.addStretch(1);extra_review.addStretch(1)
        self.clean_bar=QWidget();clean_row=QHBoxLayout(self.clean_bar)
        clean_row.setContentsMargins(0,0,0,0)
        self.import_clean_btn=self._button('导入清底图…',self.choose_clean_plate,clean_row,'softPrimary')
        self.import_clean_btn.setAccessibleDescription('手动选当前页同尺寸的、不透明的清底整图。不会调用 Koharu，也不是译图入口。')
        self.clear_imported_clean_btn=self._button('取消使用导入底图',self.clear_clean_plate,clean_row)
        self.clean_prepare_btn=self._button('预览清底',self.start_clean_preview,clean_row,'softPrimary')
        self.clean_selected=QCheckBox('仅勾选框')
        self.clean_selected.setAccessibleDescription('勾选后，只清底和回贴右侧勾选通过的区域。')
        self.clean_selected.toggled.connect(self.configure_buttons)
        clean_row.addWidget(self.clean_selected)
        self.quick_clean_btn=self._button('清底笔刷',self.start_quick_clean,clean_row,'softPrimary')
        self.clean_repair_btn=self._button('修补清底 ▾',lambda:None,clean_row)
        clean_menu=QMenu(self.clean_repair_btn)
        clean_menu.addAction('LaMa 修补 · 笔刷',lambda:self.start_clean_draw('lama','brush'))
        clean_menu.addAction('LaMa 修补 · 矩形',lambda:self.start_clean_draw('lama','rectangle'))
        clean_menu.addAction('LaMa 修补 · 多边形',lambda:self.start_clean_draw('lama','polygon'))
        clean_menu.addAction('渐变补底 · 笔刷',lambda:self.start_clean_draw('paper','brush'))
        clean_menu.addAction('渐变补底 · 矩形',lambda:self.start_clean_draw('paper','rectangle'))
        clean_menu.addAction('渐变补底 · 多边形',lambda:self.start_clean_draw('paper','polygon'))
        clean_menu.addAction('纯色填充 · 矩形',lambda:self.start_clean_draw('solid','rectangle'))
        clean_menu.addAction('纯色涂抹 · 笔刷',lambda:self.start_clean_draw('solid','brush'))
        clean_menu.addSeparator()
        clean_menu.addAction('重新运行 Koharu 原生清底',self.start_native_clean)
        clean_menu.addAction('Koharu 原生消除 · 笔刷',lambda:self.start_clean_draw('koharu_native','brush',free=True))
        clean_menu.addAction('LaMa 宽上下文 · 笔刷',lambda:self.start_clean_draw('lama_ctx','brush',free=True))
        clean_menu.addAction('LaMa 自由修补 · 笔刷',lambda:self.start_clean_draw('lama','brush',free=True))
        clean_menu.addAction('LaMa 自由修补 · 多边形',lambda:self.start_clean_draw('lama','polygon',free=True))
        clean_menu.addAction('LaMa 自由修补 · 矩形',lambda:self.start_clean_draw('lama','rectangle',free=True))
        clean_menu.addAction('渐变自由补底 · 多边形',lambda:self.start_clean_draw('paper','polygon',free=True))
        clean_menu.addAction('纯色自由涂抹 · 笔刷',lambda:self.start_clean_draw('solid','brush',free=True))
        self.clean_repair_btn.setMenu(clean_menu)
        self.clean_undo_btn=self._button('撤销修补',self.start_clean_undo,clean_row)
        self.clean_move_btn=self._button('移动／缩放译字…',self.move_clean_ink,clean_row,'softPrimary')
        self.clean_move_btn.setAccessibleDescription('预览并拖动或等比缩放所选译字；不动气泡线、取字框或清字框。')
        self.clean_finish_btn=self._button('确认清底并回贴',self.start_clean_finish,clean_row,'primary')
        self.clean_repair_done=self._button('确认修复',self.confirm_clean_repair,clean_row,'primary')
        self.clean_repair_done.hide()
        self.clean_repair_expand=QCheckBox('扩展修补范围')
        self.clean_repair_expand.toggled.connect(self.toggle_clean_expand)
        self.clean_repair_expand.hide()
        clean_row.addWidget(self.clean_repair_expand)
        self.clean_repair_label=QLabel('');self.clean_repair_label.setWordWrap(True);self.clean_repair_label.setObjectName('hint');clean_row.addWidget(self.clean_repair_label);self.clean_repair_label.hide()
        clean_row.addStretch(1)
        self.flow_hint=QLabel('导入原图后，按“检测 → 导出 → 配准 → 复核 → 合成”操作。')
        self.flow_hint.setObjectName('hint');self.flow_hint.setWordWrap(True);opts.addWidget(self.flow_hint)
        opts.addWidget(details);details.hide()
        menu=QMenu(self)
        menu.addAction('新建工作区',self.new_workspace)
        self.workspace_reset_action=menu.addAction('整项目重置为未处理…',lambda:self.manage_workspace(False))
        self.workspace_delete_action=menu.addAction('删除项目',lambda:self.manage_workspace(True))
        menu.addSeparator()
        self.workspace_menu_btn=QPushButton('工作区 ▾')
        self.workspace_menu_btn.setObjectName('softPrimary')
        self.workspace_menu_btn.setMenu(menu)

        split=QSplitter(Qt.Orientation.Horizontal);self.main_split=split;root.addWidget(split,1)
        split.setChildrenCollapsible(False)
        page_rail=QFrame();page_rail.setObjectName('card')
        rail=QVBoxLayout(page_rail);rail.setContentsMargins(6,5,6,5)
        page_rail.setMinimumWidth(218);page_rail.setMaximumWidth(290)
        self.page_rail_title=QLabel('页面 · 0');self.page_rail_title.setObjectName('hint');rail.addWidget(self.page_rail_title)
        self.book=QListWidget();self.book.setMinimumWidth(116)
        self.book.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        rail.addWidget(self.book,1)
        self.reset_page_btn=self._button('重置当前页…',self.reset_current_page,rail)
        self.reset_page_btn.setAccessibleDescription('保留当前页原图、队列位置及其他页；只把这页的处理文件移入备份。')
        self.undo_reset_page_btn=self._button('撤销本页重置',self.undo_current_page_reset,rail)
        self.undo_reset_page_btn.hide()
        self.remove_btn=self._button('移除当前页',self.remove_current,rail)
        split.addWidget(page_rail)
        middle=QFrame();self.canvas_panel=middle;middle.setObjectName('roundtripCanvasPanel');m=QVBoxLayout(middle);m.setContentsMargins(0,0,0,0);m.setSpacing(0)
        select_row=QHBoxLayout();select_row.setSpacing(2)
        viewbar=QHBoxLayout();viewbar.setSpacing(4)
        # Invisible compatibility selector keeps the established numeric view
        # contract; the real controls are one-click segments below the canvas.
        self.view=QComboBox(middle)
        self.view.addItems(['原图','导出图','配准译图','结果图','透明字层','回传原件','清底预览','局部预览'])
        self.view.hide()
        self.view_buttons=[]
        self.view_group=QButtonGroup(self)
        self.view_group.setExclusive(True)
        self.mark_origins=QCheckBox('标出识别区')
        self.mark_origins.setChecked(self.settings.value('markOrigins',True,type=bool))
        self.mark_origins.toggled.connect(self._mark_origins_toggled)
        viewbar.addWidget(self.mark_origins)
        self.origin_legend=QLabel('蓝·检测  紫·调整  橙·手动')
        self.origin_legend.setObjectName('hint');viewbar.addWidget(self.origin_legend)
        self.brush_width=QSpinBox()
        self.brush_width.setRange(6,160);self.brush_width.setValue(16)
        self.brush_width.setPrefix('笔刷 ');self.brush_width.setSuffix(' px')
        self.brush_width.hide()
        self.pick_donor_check=QCheckBox('点图勾选')
        self.pick_donor_check.setAccessibleDescription('在已配准的导入图点文字框，切换右侧勾选，并启用仅勾选框。不会改回传原件。')
        self.pick_donor_check.toggled.connect(self._donor_pick_toggled)
        viewbar.addWidget(self.pick_donor_check)
        viewbar.addStretch(1)

        # Keep tools beside the image, and return actions immediately under
        # it. Panel switches do not tear down or reload the canvas.
        viewport_row=QHBoxLayout();viewport_row.setSpacing(2);m.addLayout(viewport_row,1)
        tool_strip=QVBoxLayout();tool_strip.setSpacing(4);viewport_row.addLayout(tool_strip)
        self.canvas_tools={}
        self.canvas_tool_group=QButtonGroup(self)
        self.canvas_tool_group.setExclusive(True)
        for key,label,desc,fn in (
            ('select','选取','结束区域绘制，点框查看或拖动画布。',self._canvas_select),
            ('rectangle','框选','在原图拖出矩形，新增一个文字区域。',lambda:self.begin_draw('add','rectangle')),
            ('polygon','套索','点选轮廓，回车闭合并新增区域。',lambda:self.begin_draw('add','polygon')),
            ('brush','涂抹','按住拖动画笔，新增自定义区域。',lambda:self.begin_draw('add','brush')),
            ('remove','消除','在清底图上连续修补，完成后确认。',self._canvas_remove),
        ):
            b=self._button(label,fn,tool_strip,'segmented')
            b.setCheckable(True);b.setFixedWidth(51);b.setAccessibleDescription(desc)
            self.canvas_tool_group.addButton(b)
            self.canvas_tools[key]=b
        self.canvas_tools['select'].setChecked(True)
        self.canvas=RoundtripCanvas()
        self.canvas.setObjectName('roundtripCanvas')
        self.canvas.setFrameShape(QFrame.Shape.NoFrame)
        self.canvas.setAccessibleDescription('滚轮缩放；大于视口时可拖动。整页保留全部内容，铺满保持比例但可能只显示局部。')
        viewport_row.addWidget(self.canvas,1)
        self._live_ink=None;self._live_history=[];self._live_undo_pending=False
        self._live_initial_key=None
        self._live_debounce=QTimer(self);self._live_debounce.setSingleShot(True)
        self._live_debounce.setInterval(220);self._live_debounce.timeout.connect(self.apply_live_ink)
        self.live_bar=QFrame();self.live_bar.setObjectName('card')
        layout_bar=QVBoxLayout(self.live_bar);layout_bar.setContentsMargins(8,5,8,5)
        live_controls=QHBoxLayout();layout_bar.addLayout(live_controls)
        self.live_x=QSpinBox();self.live_y=QSpinBox();self.live_scale=QSpinBox()
        for spin,label,low,high,unit in [(self.live_x,'横移 ', -1024,1024,' px'),
                                        (self.live_y,'纵移 ', -1024,1024,' px'),
                                        (self.live_scale,'大小 ',50,160,' %')]:
            spin.setPrefix(label);spin.setRange(low,high);spin.setSuffix(unit)
            spin.setKeyboardTracking(False);spin.setMinimumWidth(105);spin.setMinimumHeight(32)
            spin.valueChanged.connect(self.queue_live_ink);live_controls.addWidget(spin)
        self.live_scale.setValue(100);self.live_scale.setSingleStep(5)
        live_controls.addStretch(1)
        live_controls=QHBoxLayout();layout_bar.addLayout(live_controls)
        self.live_zoom_btn=self._button('放大看选区',self.focus_live_ink,live_controls)
        self.live_page_btn=self._button('看整页',lambda:self.canvas.fit('window'),live_controls)
        self.live_undo_btn=self._button('撤销调整',self.undo_live_ink,live_controls)
        self.live_reset_btn=self._button('恢复原位',lambda:self._set_live_controls(0,0,100,True),live_controls)
        self.live_done_btn=self._button('结束调整',self.leave_live_ink,live_controls,'primary')
        live_controls.addStretch(1)
        self.live_status=QLabel('拖紫框移动，拖四角等比缩放。松手自动应用。')
        self.live_status.setWordWrap(True);layout_bar.addWidget(self.live_status)
        self.live_bar.hide()
        self.canvas.region_picked.connect(self.canvas_pick_region)
        self.canvas.placement_edit_requested.connect(self.open_layout_at_row)
        self.canvas.brush_width=self.brush_width.value()
        self.brush_width.valueChanged.connect(lambda n:setattr(self.canvas,'brush_width',n))
        split.addWidget(middle)
        inspector=QFrame();inspector.setObjectName('card');inspector.setMaximumWidth(355)
        side=QVBoxLayout(inspector);side.setContentsMargins(5,5,5,5)
        self.inspector_tabs=QTabWidget()
        self.inspector_tabs.setObjectName('roundtripInspector')
        side.addLayout(select_row)
        side.addWidget(self.brush_width)
        side.addWidget(self.inspector_tabs,1)
        regions=QWidget();iv=QVBoxLayout(regions);iv.setContentsMargins(5,5,5,5)
        settings=QWidget();options=QVBoxLayout(settings);options.setContentsMargins(7,7,7,7)
        layers=QWidget();layer_layout=QVBoxLayout(layers);layer_layout.setContentsMargins(5,5,5,5)
        self.inspector_tabs.addTab(regions,'区域')
        self.inspector_tabs.addTab(layers,'图层')
        self.inspector_tabs.addTab(settings,'框设置')
        clean_tools=QWidget();ct=QVBoxLayout(clean_tools);ct.setContentsMargins(5,5,5,5)
        self.clean_tools_tab=self.inspector_tabs.addTab(clean_tools,'修图')
        repair_scroll=QScrollArea()
        repair_scroll.setFrameShape(QFrame.Shape.NoFrame)
        repair_scroll.setWidgetResizable(True)
        repair_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        repair_tools=QWidget();rt=QVBoxLayout(repair_tools)
        rt.setContentsMargins(0,0,0,0);rt.setSpacing(5)
        rt.addWidget(self.live_bar)
        rt.addWidget(self.clean_bar)
        rt.addStretch(1)
        repair_scroll.setWidget(repair_tools);ct.addWidget(repair_scroll,1)
        layer_layout.addLayout(viewbar)
        self.layer_list=QListWidget();self.layer_list.setObjectName('roundtripLayers')
        self.layer_list.setAccessibleDescription('按处理阶段切换当前页的原图、清底、导出、回传和结果。')
        for i,title in ((3,'结果图'),(4,'透明字层'),(2,'配准译图'),(5,'回传原件'),
                        (1,'导出图'),(6,'清底预览'),(0,'原图'),(7,'局部预览')):
            item=QListWidgetItem(title);item.setData(ITEM_ROLE,i)
            item.setData(ITEM_ROLE+1,title)
            self.layer_list.addItem(item)
        self.layer_list.currentItemChanged.connect(self._layer_selected)
        layer_layout.addWidget(self.layer_list,1)
        self.tip=QLabel('绿：清理原字　蓝虚线：导入译字');self.tip.setWordWrap(True);iv.addWidget(self.tip)
        self.table=QTableWidget(0,3);self.table.setHorizontalHeaderLabels(['确认','检测区域','回贴方式'])
        self.table.setMinimumWidth(205)
        self.table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.table.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.table.verticalHeader().hide()
        self.table.verticalHeader().setMinimumSectionSize(25)
        self.table.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOn)
        self.table.setVerticalScrollMode(QAbstractItemView.ScrollMode.ScrollPerPixel)
        self.table.horizontalHeader().setSectionResizeMode(0,QHeaderView.ResizeMode.ResizeToContents)
        self.table.horizontalHeader().setSectionResizeMode(1,QHeaderView.ResizeMode.Stretch)
        self.table.horizontalHeader().setSectionResizeMode(2,QHeaderView.ResizeMode.ResizeToContents)
        self.table.setWordWrap(False)
        iv.addWidget(self.table,1)
        review_bar=QHBoxLayout();iv.addLayout(review_bar)
        self.approve_all_btn=self._button('全选当前页',self.approve_all_current,review_bar,'softPrimary')
        self.reset_box_btn=self._button('取消全选',self.uncheck,review_bar)
        self.selection_label=QLabel('已确认 0 · 待核对 0');self.selection_label.setObjectName('hint');iv.addWidget(self.selection_label)
        review_bar.addStretch(1)
        chooser=QHBoxLayout();options.addLayout(chooser)
        self.kind=QComboBox()
        for label,key in [('浅底 / 只贴字','flat_lettering'),('浅底 / 两框独立','paper'),('中日浅底 / 独立取墨','paper_ink'),('彩色拟声 / 只贴笔画','color_ink'),('复杂底 / 小范围融合','art'),('LaMa 清字＋中文笔画','lama_ink'),('原底融合 / 只贴译字','layered_ink')]:
            self.kind.addItem(label,key)
        self.kind.setItemData(self.kind.findData('layered_ink'),
                              '用于位置已核验的白底文字回传。用 LaMa 清旧字，只叠加译字或描边。',Qt.ItemDataRole.AccessibleDescriptionRole)
        self.kind.setItemData(self.kind.findData('lama_ink'),'需本机已有 LaMa Manga；分别确认旧字和译字框。不会自动下载。',Qt.ItemDataRole.AccessibleDescriptionRole)
        chooser.addWidget(self.kind,1)
        self.lama_locked=QLabel('清除旧字：统一使用 LaMa Manga');self.lama_locked.setObjectName('hint')
        self.lama_locked.setAccessibleDescription('使用本机模型清除绿框内旧字；下方只选择蓝框内的中文取字方式。不会自动下载模型。')
        chooser.addWidget(self.lama_locked,1);self.lama_locked.hide()
        self.color_btn=self._button('字色',self.pick_color,chooser)
        self.lama_style=QComboBox()
        for key,label in LAMA_INK_STYLES.items():
            self.lama_style.addItem(label,key)
        self.lama_style.setAccessibleDescription('只影响 LaMa 模式的取字。选择彩色拟声时，用「字色」取同类颜色。')
        self.lama_style.currentIndexChanged.connect(self.lama_style_changed)
        self.lama_style.hide()
        options.addWidget(self.lama_style)
        local_bar=QHBoxLayout();options.addLayout(local_bar)

        draw=QHBoxLayout();options.addLayout(draw)
        self.add_box_btn=self._button('新增区域 ▾',lambda:None,draw,'softPrimary')
        add=QMenu(self.add_box_btn)
        add.addAction('画矩形',lambda:self.begin_draw('add','rectangle'))
        add.addAction('画多边形',lambda:self.begin_draw('add','polygon'))
        add.addAction('笔刷涂抹',lambda:self.begin_draw('add','brush'))
        self.add_box_btn.setMenu(add)
        self.brush_btn=self.canvas_tools['brush']
        self.clear_box_btn=self._button('旧字区域 ▾',lambda:None,draw)
        self.donor_box_btn=self._button('译字区域 ▾',lambda:None,draw)
        for button,key in [(self.clear_box_btn,'clear'),(self.donor_box_btn,'donor')]:
            menu=QMenu(button)
            menu.addAction('拖边、角或顶点',lambda _=False,f=key:self.edit_shape(f))
            menu.addAction('精确位置与尺寸…',lambda _=False,f=key:self.edit_size(f))
            menu.addAction('编辑顶点坐标…',lambda _=False,f=key:self.edit_coords(f))
            menu.addSeparator()
            menu.addAction('重画矩形',lambda _=False,f=key:self.begin_draw(f,'rectangle'))
            menu.addAction('重画多边形',lambda _=False,f=key:self.begin_draw(f,'polygon'))
            menu.addAction('涂抹重画',lambda _=False,f=key:self.begin_draw(f,'brush'))
            menu.addAction('转换为可拖顶点的形状',lambda _=False,f=key:self.convert_shape(f))
            menu.addAction('复制另一框的范围',lambda _=False,f=key:self.copy_other_shape(f))
            button.setMenu(menu)
        more=QHBoxLayout();options.addLayout(more)
        self.add_export_btn=self._button('按当前框重导',self.export_current,more)
        self.del_box_btn=self._button('删除该框',self.delete_row,more)
        self.undo_btn=self._button('撤销',self.undo_edit,more)
        options.addStretch(1)
        split.addWidget(inspector);split.setSizes([216,880,300]);split.setStretchFactor(1,1)
        self.view_buttons=[None]*self.view.count()
        primary=(0,6,1,2,3)
        for i in (*primary,4,5,7):
            button=QPushButton({6:'清底',2:'译图'}.get(i,self.view.itemText(i)));button.setCheckable(True)
            button.setObjectName('segmented')
            button.setSizePolicy(QSizePolicy.Policy.Ignored,QSizePolicy.Policy.Fixed)
            button.setMinimumWidth(45)
            self.view_group.addButton(button,i)
            if i in primary:select_row.addWidget(button,1)
            else:
                button.setParent(layers)
                button.hide()
            self.view_buttons[i]=button
        self.view_group.idClicked.connect(self.view.setCurrentIndex)
        self.view_buttons[2].setAccessibleDescription('已配准的导入回传图，可核对译字区域。')
        self.view_buttons[5].setAccessibleDescription('未经配准的原始导入文件，仅供查看。')
        self.view_buttons[6].setAccessibleDescription('只看已擦除旧字的原图，不包含译字。可修补后按此预览回贴。')
        zoomrow=QVBoxLayout();zoomrow.setSpacing(3);tool_strip.addLayout(zoomrow)
        for label,fn in [('−',lambda:self.canvas.zoom_by(.8)),('100%',self.canvas.actual_size),
                         ('＋',lambda:self.canvas.zoom_by(1.25)),('整页',lambda:self.canvas.fit()),
                         ('适宽',lambda:self.canvas.fit('width')),('铺满',lambda:self.canvas.fit('cover'))]:
            b=self._button(label,fn,zoomrow,'compactAction')
            b.setFixedWidth(51)
        self._side_controls=[];self._focus_snapshot=None
        for label,panel in [('页栏',page_rail),('复核栏',inspector)]:
            toggle=QPushButton(label);toggle.setObjectName('compactAction');toggle.setFixedWidth(51)
            toggle.setCheckable(True);toggle.setChecked(True)
            toggle.toggled.connect(panel.setVisible);zoomrow.addWidget(toggle);self._side_controls.append(toggle)
        # All rows are in side panels. The central image is the sole child
        # with vertical stretch and keeps the entire height in every view.
        rail.insertWidget(0,self.title)
        self.focus_btn=self._button('专注',self.toggle_focus,tool_strip,'pageNav')
        self.focus_btn.setFixedWidth(51)
        self.result_move_btn=self._button('调译字',self.move_clean_ink,tool_strip,'compactAction')
        self.result_move_btn.setFixedWidth(51)
        tool_strip.addStretch(1)
        # Native menu actions are not widgets and cannot leak floating windows
        # when configure_buttons changes visibility after a workspace switch.
        upload=QPushButton('添加原图 ▾',self);upload.setObjectName('softPrimary')
        self.upload_btn=upload
        upload_menu=QMenu(upload)
        self.add_action=upload_menu.addAction('导入图片',self.pick_originals)
        self.folder_action=upload_menu.addAction('导入文件夹',self.pick_folder)
        upload.setMenu(upload_menu)
        self.workspace_menu_btn.setText('项目 ▾')
        top=QGridLayout();top.setSpacing(4)
        top.addWidget(upload,0,0,1,2)
        top.addWidget(self.workspace_open_btn,1,0)
        top.addWidget(self.workspace_menu_btn,1,1)
        top.setColumnStretch(0,1);top.setColumnStretch(1,1)
        rail.insertLayout(1,top)
        rail.insertWidget(2,self.tools_btn)

        def columns(row, count=2):
            grid=QGridLayout();grid.setSpacing(4)
            for i in range(count):grid.setColumnStretch(i,1)
            n=0
            while row.count():
                w=row.takeAt(0).widget()
                if w is None:continue
                w.setSizePolicy(QSizePolicy.Policy.Ignored,QSizePolicy.Policy.Fixed)
                grid.addWidget(w,n//count,n%count);n+=1
            row.addLayout(grid)
            return grid

        self.single_return_btn.setText('③ 导入译图')
        self.compose_btn.setText('④ 合成')
        self.direct_unchecked.setText('跳过逐框检查')
        self.direct_hint.setWordWrap(True)
        direct_flow.removeWidget(self.direct_hint);pipeline.addWidget(self.direct_hint)
        self.guide_export_btn.setText('导出白底图')
        self.direct_pick_btn.setText('点图勾选回贴框')
        self.clean_move_btn.setText('移动／缩放译字')
        self.clear_imported_clean_btn.setText('取消导入底图')
        self.single_flow=columns(single_row,2);columns(direct_flow,1)
        for row in (setup,setup_files,model_row,clean_options,batch_row,support_row,extra_review):columns(row,1)
        columns(clean_row,1);columns(viewbar,1)
        for row in (chooser, local_bar, draw, more):columns(row,1)
        for i in range(layout_bar.count()):
            row=layout_bar.itemAt(i).layout()
            if row is not None:columns(row,2)
        self.flow_hint.hide()
        scroll=QScrollArea();scroll.setWidgetResizable(True);scroll.setFrameShape(QFrame.Shape.NoFrame)
        scroll.setMinimumHeight(130)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        scroll.setWidget(actions)
        opts.addStretch(1)
        rail.insertWidget(3,scroll,2)
        self.status=QLabel('添加图片开始，或打开已有工作区。')
        self.status.setWordWrap(True);self.status.setMaximumHeight(64);rail.addWidget(self.status)
        progress=QHBoxLayout();rail.addLayout(progress)
        self.bar=QProgressBar();progress.addWidget(self.bar,1)
        self.stop_btn=self._button('停止',self.stop,progress)
        split.setStretchFactor(0,0);split.setStretchFactor(1,1);split.setStretchFactor(2,0)
        split.setSizes([232,720,315])
        self.book.currentItemChanged.connect(self.page_changed)
        self.view.currentIndexChanged.connect(lambda _:self.preview())
        self.table.currentCellChanged.connect(lambda *_:self.row_changed())
        self.table.cellClicked.connect(self.live_pick_cell)
        self.table.itemChanged.connect(self.check_changed)
        self.kind.currentIndexChanged.connect(self.kind_changed)
        self.canvas.drawn.connect(self.finish_draw)
        self.canvas.geometry_changed.connect(self.canvas_geometry_changed)
        self.canvas.edit_error.connect(self.say)
        self.canvas.cancelled.connect(self.cancel_canvas_gesture)
        self.configure_buttons()

    def say(self,s):self.status.setText(s)

    def _sfx_toggled(self,on):
        self.settings.setValue('includeSfx',on)
        self.settings.sync()
        self.configure_buttons()
        self.say('拟声词已开启；需要补回先前跳过的拟声，请重新检测。' if on
                 else '拟声词已关闭；后续检测和导出会跳过拟声，已导出文件不变。')

    def _eligible_for_transparent_export(self,row):
        return any(self.sfx_checkbox.isChecked() or e.get('label')!='sfx'
                   for e in row.get('edits',[]))

    def configure_buttons(self):
        busy=self._task is not None
        project=self._project_context is not None
        row=self.current()
        self.page_rail_title.setText(f'页面 · {len(self.pages)}')
        detect_pending=sum(1 for item in self.pages.values() if not item.get('meta') and not item.get('edits'))
        export_pending=sum(1 for item in self.pages.values()
                           if not item.get('export') and self._eligible_for_transparent_export(item))
        approved_pages=sum(1 for item in self.pages.values()
                           if item.get('registered') and not item.get('output') and not self._is_white_return(item)
                           and any(e.get('approved') for e in item.get('edits',[])))
        for b in [self.upload_btn,self.add_action,self.folder_action,self.output_btn,self.model_btn,self.reopen_btn,self.model_home_btn,
                  self.detect_btn,self.batch_detect_btn,self.export_btn,self.batch_export_btn,
                  self.single_return_btn,self.return_btn,self.compose_btn,self.batch_compose_btn,
                  self.approve_all_btn,self.reset_box_btn,self.save_btn]:
            b.setEnabled(not busy)
        self.batch_detect_btn.setText(f'检测待处理页（{sum(1 for r in self.pages.values() if r.get("registered") and not r.get("edits")) if self._project_context is not None else detect_pending}）')
        self.batch_export_btn.setText(f'导出待处理页（{export_pending}）')
        self.batch_compose_btn.setText(f'合成已审核页（{approved_pages}）')
        self.detect_btn.setAccessibleDescription('检测当前页；默认同时用 LaMa 生成清底，不需要先导入回传图。')
        self.batch_detect_btn.setAccessibleDescription('只检测队列里尚无检测结果的图片；已检测页面会跳过，不导出。')
        self.export_btn.setAccessibleDescription('导出当前页透明 PNG 到本项目的 01_透明导出。')
        self.guide_export_btn.setAccessibleDescription('从当前透明导出生成独立白底标注图和翻译提示，不改变回贴用透明图。')
        self.guide_export_btn.setVisible(not project)
        self.guide_export_btn.setEnabled(not busy and not project and bool(row and row.get('export')))
        self.guide_select_btn.setVisible(not project)
        self.guide_select_btn.setEnabled(self.guide_export_btn.isEnabled())
        self.guide_open_btn.setVisible(not project)
        self.guide_open_btn.setEnabled(not busy and not project and bool(self.dest and (self.dest/'09_白底翻译图').is_dir()))
        self.batch_export_btn.setAccessibleDescription('只导出已检测、尚未导出的页面；已导出页面会跳过。')
        self.single_return_btn.setAccessibleDescription('选择当前页的 Gemini 回传图并配准。')
        self.return_btn.setAccessibleDescription('按文件名匹配队列中所有回传图并配准。')
        self.compose_btn.setAccessibleDescription('只合成当前页已勾选通过的区域。')
        self.batch_compose_btn.setAccessibleDescription('合成队列中所有已配准页面的已通过区域。')
        approved=sum(1 for edit in (row or {}).get('edits',[]) if edit.get('approved'))
        total=len((row or {}).get('edits',[]))
        pending=self._remaining_reviews(row or {})
        ignored=max(0,total-approved-pending)
        grouped={e['whole_area'] for e in (row or {}).get('edits',[]) if e.get('whole_area') and e.get('approved')}
        grouped_count=sum(bool(e.get('whole_area') and e.get('approved')) for e in (row or {}).get('edits',[]))
        count=f'{approved-grouped_count+len(grouped)} 区' if grouped else str(approved)
        covered=sum(bool(e.get('auto_covered')) for e in (row or {}).get('edits',[]))
        self.selection_label.setText(f'{total} 框 · '+('已合成' if (row or {}).get('output') else '已确认')
                                     +f' {count} · 待核对 {pending}'
                                     +(f' · 疑似重复 {covered}' if covered else '')
                                     +(f' · 无需替换 {ignored-covered}' if ignored>covered else ''))
        self.selection_label.setAccessibleDescription('「确认」列显示每框的状态，滚动可查看当前页全部区域。')
        self._update_no_paste_button()
        self._update_whole_area_button()
        self.approve_all_btn.setText(('重新全选' if total and approved==total else '全选当前页')
                                     if project else '批量勾选')
        self.approve_all_btn.setAccessibleDescription('配准完成后，一次勾选当前页全部文字区域。' if project
                                      else '勾选不重叠的区域；冲突框保留待复核，不会扩大选区。')
        self.open_btn.setEnabled(not busy and self.dest is not None)
        active_result=self._quick_current(row) if self.view.currentIndex()==7 else self._result_preview_path(row)
        self.open_btn.setText('打开预览目录' if active_result and active_result==self._quick_current(row) and active_result!=(row or {}).get('output') else '打开成品目录')
        self.ink_btn.setEnabled(not busy and bool(self.dest and row and row.get('registered') and row.get('meta') and row.get('edits')))
        self.open_ink_btn.setEnabled(not busy and bool(self.dest and (self.dest/'06_透明字层').is_dir()))
        self.next_ink_btn.setEnabled(not busy and bool((self._ink_current(row) or {}).get('ink_stats',{}).get('review')))
        self.remove_btn.setEnabled(not busy and bool(row))
        reset_ready=not project and bool(row and self.dest)
        can_restore=reset_ready and bool(row.get('reset_page_backup'))
        self.reset_page_btn.setVisible(not project)
        self.reset_page_btn.setEnabled(reset_ready and not busy and not self.clean_repair_active())
        self.undo_reset_page_btn.setVisible(can_restore)
        self.undo_reset_page_btn.setEnabled(can_restore and not busy and not self.clean_repair_active())
        for b in [self.add_box_btn,self.brush_btn,self.clear_box_btn,self.donor_box_btn,self.del_box_btn,self.color_btn,self.kind,self.table]:
            b.setEnabled(not busy and bool(row))
        self._sync_kind_options(row)
        self.reset_box_btn.setEnabled(not busy and bool(row and approved))
        self.approve_all_btn.setEnabled(not busy and bool(row))
        self.add_export_btn.setEnabled(not busy and bool(row and row.get('edits')))
        self.stop_btn.setEnabled(busy)
        self.lama_style.setEnabled(not busy and bool(self.active_edit()))
        self.undo_btn.setEnabled(not busy and bool(row and row.get('undo')))
        self.sfx_checkbox.setVisible(not project);self.sfx_checkbox.setEnabled(not busy and not project)
        self.workspace_open_btn.setVisible(not project);self.workspace_open_btn.setEnabled(not busy and not project)
        for action in (self.workspace_reset_action,self.workspace_delete_action):
            action.setVisible(not project)
            action.setEnabled(bool(self.dest) and not busy and not self.clean_repair_active())
        self.legacy_btn.setVisible(not project)
        self.legacy_btn.setEnabled(not busy and not project and bool(self.pages))
        self.setup_label.setEnabled(bool(self.dest))
        self.reopen_btn.setEnabled(not busy and bool(self.dest and self.pages))
        self.reopen_btn.setText('重读复核' if project else '重读清单')
        self.kind.setVisible(not project)
        self.lama_locked.setVisible(project)
        self.table.horizontalHeaderItem(2).setText('中文取字方式' if project else '回贴方式')
        for b in (self.upload_btn,self.output_btn,self.export_btn,self.return_btn,self.batch_export_btn,self.add_export_btn,self.remove_btn):
            b.setVisible(not project)
        self.save_btn.setEnabled(not busy and bool(row and row.get('registered')))
        self.next_review_btn.setEnabled(not busy and bool(row and row.get('registered') and row.get('edits')))
        self.detect_btn.setEnabled(not busy and bool(row and (not project or row.get('registered'))))
        self.approve_all_btn.setEnabled(not busy and bool(row and row.get('registered') and total))
        self.compose_btn.setEnabled(not busy and bool(row and row.get('registered') and (approved or (not project and self._is_white_return(row) and row.get('direct_unchecked')))))
        self.auto_compose_btn.setVisible(not project)
        self.auto_compose_btn.setEnabled(not project and not busy and bool(row and self.dest and row.get('export') and row.get('edits')))
        self.auto_compose_btn.setAccessibleDescription('白底回传先预览清底，确认后再贴字；其他模式沿用原有一键回贴。')
        self.export_btn.setEnabled(not busy and not project and bool(row and self._eligible_for_transparent_export(row)))
        self.batch_export_btn.setEnabled(not busy and bool(export_pending))
        self.batch_compose_btn.setEnabled(not busy and bool(approved_pages))
        self.single_return_btn.setText('① 验证并载入中文页' if project else '③ 导入回传')
        if project:self.single_return_btn.setAccessibleDescription('复用工程配准并验证确为同一页；不通过时不写入成品。')
        self.detect_btn.setText('② 检测中日文字' if project else '① 检测')
        self.compose_btn.setText('③ 合成' if project else '④ 合成')
        self.single_return_btn.setEnabled(not busy and bool(row and (project or self._has_exportable_regions(row))))
        self.table.setEnabled(not busy and bool(row))
        layered=not project and self._is_white_return(row)
        early_path=self._early_path(row)
        state=self._current_clean(row)
        early=not project and bool(row and row.get('meta') and row.get('edits'))
        self.clean_bar.setVisible(not project and bool(row))
        use_external=bool(row and (row.get('imported_clean') or row.get('imported_clean_error')))
        self.import_clean_btn.setEnabled(not project and not busy and bool(row) and not self.clean_repair_active())
        self.clear_imported_clean_btn.setVisible(use_external)
        self.clear_imported_clean_btn.setEnabled(not busy and not self.clean_repair_active())
        self.detect_clean_checkbox.setVisible(not project)
        self.detect_clean_checkbox.setEnabled(not project and not busy)
        self.glyph_clean_checkbox.setVisible(not project)
        self.native_clean_checkbox.setVisible(not project)
        self.native_clean_checkbox.setEnabled(not project and not busy and not self.clean_repair_active())
        native=self.native_clean_checkbox.isChecked()
        self.glyph_clean_checkbox.setEnabled(not native and not project and not busy and not self.clean_repair_active())
        self.clean_prepare_btn.setText('预览清底' if (layered or use_external) else '原生清底' if native else '更新清底')
        self.clean_prepare_btn.setEnabled(not busy and bool(row) and ((layered and bool(row.get('edits'))) or (not use_external and (native or early))))
        direct=layered and bool(row.get('direct_unchecked'))
        blocked=self.direct_unchecked.blockSignals(True)
        self.direct_unchecked.setChecked(direct)
        self.direct_unchecked.blockSignals(blocked)
        self.direct_row.setVisible(not project)
        self.direct_hint.setVisible(not project)
        self.direct_unchecked.setEnabled(layered and not busy and not self.clean_repair_active())
        self.direct_finish_btn.setVisible(not project)
        self.direct_finish_btn.setEnabled(
            layered and not busy and not self.clean_repair_active()
            and bool(row and row.get('export') and row.get('meta') and row.get('edits'))
        )
        eligible=self._direct_eligible(row) if layered else {}
        excluded=(row or {}).get('direct_excluded',set())
        count=len(eligible)-len(set(eligible)&excluded)
        self.direct_pick_btn.setEnabled(layered and bool(eligible) and not busy and not self.clean_repair_active())
        self.direct_finish_btn.setEnabled(self.direct_finish_btn.isEnabled() and count>0)
        self.direct_hint.setText(f'将回贴 {count}/{len(eligible)} 框 · 成品另存' if layered else '配准白底译图后可直接回贴')
        self.clean_selected.setVisible(layered and not direct)
        self.clean_selected.setEnabled(layered and not direct and not busy)
        self.quick_clean_btn.setEnabled(not busy and not project and bool(row))
        self.auto_compose_btn.setText('直接回贴' if direct else '一键回贴')
        self.clean_finish_btn.setText('确认清底并直接回贴' if direct else '确认清底并回贴')
        self.clean_repair_btn.setEnabled(not busy and not project and bool(row) and (not use_external or bool(state)))

        self.clean_finish_btn.setEnabled(not busy and bool(state))
        self.clean_move_btn.setVisible(layered)
        self._sync_move_ink_button()
        editable=self._clean_repair_state(row)
        self.clean_undo_btn.setEnabled(not busy and bool(editable and editable['undo']))
        self.clean_finish_btn.setVisible(layered)
        if layered:
            self.compose_btn.setText('④ 直接回贴' if direct else '④ 预览勾选框')
            self.compose_btn.setAccessibleDescription('仅处理右侧勾选框，先清底预览，确认后才回贴。')
        if not busy:
            previews=self._preview_paths(row)
            if previews!=getattr(self,'_loaded_preview_paths',None):self.preview(previews=previews)
        self.pick_donor_check.setVisible(layered and self.view.currentIndex()==2)
        self.pick_donor_check.setEnabled(layered and not busy)
        if not busy:self._update_flow_hint()
        self._sync_clean_repair_controls()
        self._sync_canvas_tools()

    def _sync_layers(self,available,active):
        blocker=self.layer_list.blockSignals(True)
        try:
            for n in range(self.layer_list.count()):
                item=self.layer_list.item(n)
                i=item.data(ITEM_ROLE)
                item.setHidden(i==7 and self._project_context is None)
                enabled=available[i] and not self.clean_repair_active() and self._task is None
                title=item.data(ITEM_ROLE+1)
                status=title if available[i] else title+' · 尚无图像'
                if item.text()!=status:item.setText(status)
                item.setFlags((item.flags() | Qt.ItemFlag.ItemIsEnabled) if enabled else
                              (item.flags() & ~Qt.ItemFlag.ItemIsEnabled))
                if i==active:self.layer_list.setCurrentItem(item)
        finally:
            self.layer_list.blockSignals(blocker)

    def _layer_selected(self,item,_previous):
        if item and item.flags() & Qt.ItemFlag.ItemIsEnabled and self._task is None and not self.clean_repair_active():
            self.view.setCurrentIndex(item.data(ITEM_ROLE))

    def _canvas_select(self):
        if self._task is not None or self.clean_repair_active():return
        self.end_draw()
        self.overlay()
        self._sync_canvas_tools()

    def _canvas_remove(self):
        if self._task is not None or self._project_context is not None:return
        if self.clean_repair_active():
            self._sync_canvas_tools();return
        row=self.current()
        if row and (row.get('imported_clean') or row.get('imported_clean_error')):
            self.say('当前页使用手动清底图。请在外部补修后重新手动导入，或先预览回贴再按框修补。')
            return
        self.start_clean_draw('koharu_native' if self.native_clean_checkbox.isChecked()
                              else 'lama','brush',free=True)
        self._sync_canvas_tools()

    def _sync_canvas_tools(self):
        active=self.clean_repair_active()
        current='remove' if active else (
            getattr(self,'_canvas_tool_mode','select') if self._draw_kind else 'select')
        for key,button in self.canvas_tools.items():
            button.setEnabled(self._task is None and self.current() is not None and (
                key=='remove' if active else key!='remove' or self._project_context is None))
            button.setChecked(key==current)
        self._sync_layers([bool(p) for p in self._preview_paths(self.current())],max(0,self.view.currentIndex()))

    def _update_flow_hint(self):
        row=self.current()
        total=len(self.pages)
        if row is None:
            self.flow_hint.setText(f'队列共 {total} 页。先导入单张图片或添加文件夹；单页和批量按钮已分开。')
            return
        page=self.book.currentRow()+1
        label=f'当前第 {page}/{total} 页：{row["source"].name}。'
        if self._project_context is not None:
            if not row.get('registered'): step='先核验中日是否同页，再载入中文供图。'
            elif not row.get('edits'): step='可检测中日文字，或直接手动画框。'
            elif not row.get('output'): step='绿框统一由 LaMa 清除旧字；检查蓝框取字方式并勾选后合成。深底白字可手动指定。'
            else: step='已输出，可切到成品或继续下一页。'
            d=(row.get('meta') or {}).get('paired_detection')
            warn=f" 未配对：日文 {d['unpaired_jp']}／中文 {d['unpaired_cn']}，可手动补框。" if d and (d['unpaired_jp'] or d['unpaired_cn']) else ''
            self.flow_hint.setText(label+step+warn)
            return
        if self.clean_repair_active():
            self.flow_hint.setText(label+'清底修复模式：可连续圈选或涂抹。Esc 只清除当前选区；完成后点「确认修复」。')
            return
        if not row.get('meta') and row.get('edits'):
            next_step='已有手动画框，可直接导出；也可先检测，再补充区域。'
        elif not row.get('meta'):
            next_step='下一步点“① 检测”；检测框自动保存为草稿，确认后再导出。'
        elif not row.get('export'):
            next_step='检测区域已就绪。检查绿色清理范围和蓝色译字范围后，点“② 导出”。'
        elif not row.get('registered'):
            next_step='透明图已导出。点「一键回贴」选择回传图后直接处理；也可先单独配准复核。'
        elif self._current_clean(row) and not row.get('output'):
            next_step=f'清底预览已就绪。检查气泡和背景后，点「{self.clean_finish_btn.text()}」。'
        elif not any(e.get('approved') for e in row.get('edits',[])):
            next_step='回传图已配准。可以「一键回贴」，也可批量勾选或逐框复核。'
        elif not row.get('output'):
            next_step=(f'已有通过区域。点「{self.compose_btn.text()}」检查清底，再确认回贴。'
                       if self._is_white_return(row) else f'已有通过区域。点「{self.compose_btn.text()}」，也可批量合成。')
        else:
            n=self._remaining_reviews(row)
            next_step=(f'当前页已生成部分成品，仍有 {n} 框待复核。可点“下一待审框”继续。'
                       if n else '当前页已合成。可打开成品目录，或继续切换并处理下一页。')
        self.flow_hint.setText(label+next_step)

    def current(self):
        item=self.book.currentItem()
        return self.pages.get(item.data(ITEM_ROLE)) if item else None

    def next_review(self):
        if self._task is not None:return
        rows=(self.current() or {}).get('edits',[])
        start=self.table.currentRow()
        for i in list(range(start+1,len(rows)))+list(range(0,start+1)):
            if not rows[i]['approved'] and not rows[i].get('no_paste') and not rows[i].get('auto_covered'):
                if self.view.currentIndex() not in (0,2):
                    self.view.setCurrentIndex(2 if (self.current() or {}).get('registered') else 0)
                self.table_pick_region(i)
                q=rows[i]['donor'] if self.view.currentIndex()==2 else rows[i]['clear']
                x,y,r,b=geo.bounds(q)
                self.canvas.centerOn((x+r)*.5,(y+b)*.5)
                return
        self.say('本页没有待审区域。')

    def _rebuild_queue(self):
        self.book.blockSignals(True)
        try:
            self.book.clear()
            for key,row in self.pages.items():
                item=QListWidgetItem()
                item.setData(ITEM_ROLE,key);self.book.addItem(item);row['item']=item;self.paint_queue(key)
            if self.pages:self.book.setCurrentRow(0)
        finally:self.book.blockSignals(False)







    def _workspace_root(self):
        manager=getattr(self.studio,'project_workspace_manager',None)
        return Path(manager.workspace_root) if manager else Path.home()/'Documents'/'Folirina Workspace'

    def _workspace_caption(self):
        if self.dest:
            name=self.dest.name
            self.setup_label.setText('目录 · '+(name if len(name)<=14 else name[:8]+'…'+name[-5:]))
            self.setup_label.setAccessibleDescription(str(self.dest))
        else:
            self.setup_label.setText('首次导入自动建工作区')
            self.setup_label.setAccessibleDescription(str(self._workspace_root()/ws.GROUP))
        self.setup_label.setEnabled(bool(self.dest))

    def open_workspace_directory(self):
        if self.dest and self.dest.is_dir():
            QDesktopServices.openUrl(QUrl.fromLocalFile(str(self.dest)))

    def manage_workspace(self,delete):
        if self.dest is None or self._project_context is not None:
            return
        self.studio.workspace._manage_extract(delete,path=self.dest,parent=self)

    def reset_standalone(self):
        if self._task is not None or self._project_context is not None:
            raise ValueError('请先结束任务或退出中日替换。')
        self.end_draw()
        self._area_proposal=()
        self.canvas._preview_cache.clear()
        self.book.blockSignals(True)
        try:self.book.clear();self.pages={};self.dest=None
        finally:self.book.blockSignals(False)
        self._workspace_caption()
        self.view.setCurrentIndex(0)
        self.page_changed()

    def new_workspace(self):
        if self._task is not None or self._project_context is not None:return
        name,ok=QInputDialog.getText(self,'新建工作区 · 提取与回贴',
                                   '项目名称（旧工作区保留在磁盘上）')
        if not ok or not name.strip():return
        try:
            directory=ws.create(self._workspace_root(),name.strip())
            self.reset_standalone()
            self.set_destination(directory)
            self.say('已新建提取与回贴工作区：'+str(directory))
        except (ValueError,OSError) as exc:self.say('无法新建工作区：'+str(exc))

    def pick_originals(self):
        path,_=QFileDialog.getOpenFileName(self,'导入一张漫画原图',str(self.settings.value('source_directory','')),IMAGE_FILTER)
        if path:
            self.settings.setValue('source_directory',str(Path(path).parent))
            added=self.add_paths([path])
            if added:self.book.setCurrentItem(self.pages[added[0]]['item'])

    def pick_folder(self):
        folder=QFileDialog.getExistingDirectory(self,'批量添加原图文件夹',str(self.settings.value('source_directory','')))
        if folder:
            try:
                self.settings.setValue('source_directory',str(Path(folder).parent))
                added=self.add_paths(service.image_files(folder),project_name=Path(folder).name)
                if added:self.book.setCurrentItem(self.pages[added[0]]['item'])
            except OSError as e:self.say(str(e))

    def _install_sources(self,paths):
        added=[]
        for p in paths:
            key=p.stem.casefold()
            item=QListWidgetItem()
            item.setData(ITEM_ROLE,key);self.book.addItem(item)
            self.pages[key]={'source':p,'item':item,'edits':[],'message':'待检测'}
            self.paint_queue(key)
            added.append(key)
        if self.book.currentRow()<0 and self.book.count():self.book.setCurrentRow(0)
        self.configure_buttons()
        return added

    def add_paths(self,paths,*,project_name=None):
        if self._task is not None or self._project_context is not None:return []
        valid=[]
        for value in paths:
            p=Path(value).expanduser()
            if (p.is_file() and p.suffix.casefold() in service.SUFFIXES
                    and not p.is_symlink() and not p.name.startswith('._')):
                valid.append(p.resolve())
        if not valid:
            self.say('没有可导入的图片；工作区未变。')
            return []
        from .io_utils import natural_key
        if project_name:valid.sort(key=natural_key)
        try:
            if self.dest is None:
                self.set_destination(ws.create(self._workspace_root(),project_name or valid[0].stem))
            ws.read_manifest(self.dest)
            existing=[r['source'] for r in self.pages.values()]
            known={ws.stem_key(p):p for p in existing}
            stored={ws.stem_key(p):p for p in service.workspace_originals(self.dest)}
            conflicts=[];added=[];duplicates=0
            for p in valid:
                k=ws.stem_key(p)
                previous=known.get(k) or stored.get(k)
                if previous is not None:
                    if previous!=p and sha(previous)!=sha(p):
                        conflicts.append(p.name)
                        continue
                    if k in known:
                        duplicates+=1
                        continue
                local=previous or service.store_workspace_image(self.dest,'00_原图',p)
                known[k]=local;added.append(local)
            if added:
                ws.write_queue(self.dest,existing+added)
                self.view.setCurrentIndex(0)
                keys=self._install_sources(added)
            else:keys=[]
            info=f'工作区「{self.dest.name}」新增 {len(keys)} 页，队列共 {len(self.pages)} 页。'
            if duplicates:info+=f'已跳过 {duplicates} 张重复图片。'
            if conflicts:info+=f'未覆盖 {len(conflicts)} 张同名但内容不同的图片，请改名再导入：'+'、'.join(conflicts[:4])
            self.say(info)
            return keys
        except (ValueError,OSError) as exc:
            self.say('导入失败，未覆盖已有页面：'+str(exc))
            return []

    def paint_queue(self,key):
        row=self.pages[key]
        row['item'].setText(row['source'].name+'\n'+row['message'])

    def pick_dest(self):
        # Explicit migration only. Never make a different workspace the
        # destination of this queue as a side effect of opening a folder.
        v=QFileDialog.getExistingDirectory(self,'选择含 01_透明导出 且缺少原图的旧目录',str(self._workspace_root()))
        if not v:return
        try:
            root=Path(v).resolve()
            if (root/ws.MARKER).exists() or (root/'00_原图').is_dir():
                self.open_portable_workspace(root,confirm=True)
                return
            if not (root/'01_透明导出').is_dir():
                raise ValueError('该文件夹没有 01_透明导出。')
            self.set_destination(root)
            self.read_exports()
        except (ValueError,OSError) as exc:self.say(str(exc))

    def set_destination(self,path):
        path=Path(path).expanduser().resolve()
        if self._task is not None or self._project_context is not None:
            raise ValueError('请先结束任务或退出中日替换。')
        payload=ws.read_manifest(path)
        if self.dest!=path and self.pages:
            if (payload and payload['pages']) or service.workspace_originals(path):
                raise ValueError('目录已有原图，请用「打开工作区」，不能覆盖已有队列。')
            copies=[service.store_workspace_image(path,'00_原图',row['source']) for row in self.pages.values()]
            ws.write_queue(path,copies)
            for (key,row),local in zip(self.pages.items(),copies):
                row['source']=local
                for field in ('export','registered','return','output'):row.pop(field,None)
                for edit in row.get('edits',[]):edit['approved']=False
                row['undo']=[]
                row['message']='检测结果保留 · 工作目录已更改'
                self.paint_queue(key)
        self.dest=path
        self.settings.setValue('destination',str(path))
        self._workspace_caption()
        self.page_changed()

    def open_model_download(self):
        QDesktopServices.openUrl(QUrl('https://huggingface.co/ShiniShiho/koharu-layout-rfdetr-seg-2xl-1152-onnx/blob/bfbbd4e5ab34a50459865074fa044da496cebb57/rfdetr-seg-2xlarge.onnx'))

    def model_status(self):
        if self.model:
            path=Path(self.model)
            if path.is_dir():
                from .model_downloads import koharu_variant_for_model_dir
                variant=koharu_variant_for_model_dir(path)
                version='HighRes 1920' if variant=='highres' else '1152' if variant=='1152' else '原生目录'
                self.model_label.setText(f'复用本机 Koharu · {version} · {path.name}')
            else:self.model_label.setText('复用本机 Koharu · 1152 ONNX · '+path.name)
        else:self.model_label.setText('本机未找到 Koharu；可在「更换本机模型」里指定原有目录或 ONNX。无需下载其他模型即可手动画框。')

    def reuse_model(self):
        self.model=service.existing_model(self.studio.state.config)
        if self.model:self.settings.setValue('model',self.model)
        else:self.settings.remove('model')
        self.model_status();self.configure_buttons()
        self.say('已重新读取 Folirina 模型中心配置。' if self.model else '没有发现模型，请指定已有模型的目录。')

    def use_koharu_variant(self,variant):
        path=service.koharu_model_for_variant(variant,self.studio.state.config)
        if not path:
            self.say(f'本机模型中心未找到 Koharu {"HighRes 1920" if variant=="highres" else "1152"}，没有下载模型。')
            return
        self.model=path;self.settings.setValue('model',path)
        self.model_status();self.configure_buttons()
        self.say(f'已选择本机 Koharu {"HighRes 1920" if variant=="highres" else "1152"}，直接复用现有权重。')

    def pick_model_dir(self):
        path=QFileDialog.getExistingDirectory(self,'选择已有的 Folirina Koharu 模型目录',str(self.model or ''))
        if path:
            self.model=path;self.settings.setValue('model',path);self.model_status();self.configure_buttons()

    def pick_model(self):
        path,_=QFileDialog.getOpenFileName(self,'选择 Koharu Layout 1152 ONNX',str(self.model or ''),'ONNX (*.onnx)')
        if path:
            self.model=path;self.settings.setValue('model',path);self.say('已选择模型；首次检测时会校验版本。');self.model_status();self.configure_buttons()

    def remove_current(self):
        item=self.book.currentItem()
        if item and self._project_context is None and self._task is None:
            key=item.data(ITEM_ROLE)
            if self.dest:
                try:ws.write_queue(self.dest,[row['source'] for k,row in self.pages.items() if k!=key])
                except (ValueError,OSError) as exc:
                    self.say('未能保存队列，未移除页面：'+str(exc));return
            self.pages.pop(key,None)
            self.book.takeItem(self.book.row(item))
            self.page_changed()
            self.say('本页已从队列移除，原图副本和已有导出仍保留在工作区。')

    def reset_current_page(self):
        row=self.current()
        if (not row or self.dest is None or self._project_context is not None or
                self._task is not None or self.clean_repair_active() or self.studio._busy_running()):
            return
        from .gui_dialogs import confirm_action
        name=row['source'].name
        if not confirm_action(self,'重置当前页',
                              f'只重置 {name} 的检测、清底、回传、复核和成品。'
                              '原图、排页顺序及其他页不动；已有处理文件会移到恢复目录。',
                              confirm_text='重置本页'):
            return
        try:
            backup=ws.reset_page(self.dest,row['source'])
        except (OSError,ValueError) as exc:
            self.say('本页未重置：'+str(exc));return
        source,item=row['source'],row['item']
        old_backup=row.get('reset_page_backup')
        row.clear()
        row.update(source=source,item=item,edits=[],message='待检测')
        if backup or old_backup:row['reset_page_backup']=backup or old_backup
        self._area_proposal=()
        self.canvas._preview_cache.clear()
        self.paint_queue(item.data(ITEM_ROLE))
        self.view.setCurrentIndex(0);self.page_changed()
        self.say(f'{name} 已重置为待检测。其他页未改动。'+
                 ('旧处理文件已备份，可点「撤销本页重置」。' if backup else ''))

    def undo_current_page_reset(self):
        row=self.current()
        if (not row or not row.get('reset_page_backup') or self._project_context is not None
                or self._task is not None or self.clean_repair_active() or self.studio._busy_running()):
            return
        if any(row.get(k) for k in ('meta','edits','output','direct_output','registered','early_state','imported_clean')):
            self.say('此页已有新处理进度，撤销不会覆盖它。')
            return
        try:ws.undo_page_reset(self.dest,row['source'],row['reset_page_backup'])
        except (OSError,ValueError) as exc:
            self.say('未撤销本页重置：'+str(exc));return
        row.pop('reset_page_backup',None)
        self.read_exports(only_key=row['item'].data(ITEM_ROLE))
        self.say(f"{row['source'].name} 的处理文件已恢复，其他页未改动。")

    def pick_portable_workspace(self):
        last=self.dest or Path(str(self.settings.value('destination','') or self._workspace_root()/ws.GROUP))
        v=QFileDialog.getExistingDirectory(self,'打开提取与回贴工作区',str(last.parent if last.is_dir() else self._workspace_root()))
        if not v:return
        try:self.open_portable_workspace(Path(v),confirm=True)
        except (OSError,ValueError) as e:self.say(str(e))

    def open_portable_workspace(self,path,*,confirm=False):
        if self._task is not None or self._project_context is not None:
            raise ValueError('先结束当前任务或退出中日项目。')
        source=ws.read_queue(Path(path))
        if confirm and self.pages and Path(path).resolve()!=self.dest:
            from PySide6.QtWidgets import QMessageBox
            ok=QMessageBox.question(self,'切换工作区','切换将替换当前队列；磁盘文件不会删除。继续？',
                                   QMessageBox.StandardButton.Yes|QMessageBox.StandardButton.No,QMessageBox.StandardButton.No)
            if ok!=QMessageBox.StandardButton.Yes:return False
        self.reset_standalone()
        self.set_destination(Path(path).resolve())
        self._install_sources(source)
        if source:self.read_exports()
        else:self.say('空工作区已打开，可继续导入原图。')
        return True

    def read_exports(self, *, only_key=None):
        if self._project_context is not None:
            self.read_project_reviews();return
        if not self.dest:
            self.say('请先打开工作区，再读取导出清单。');return
        if not self.pages:
            self.say('请先导入原图或添加原图文件夹，再读取对应清单。');return
        found=0; invalid=0; drafts=0; ready=0
        items=self.pages.items() if only_key is None else ((only_key,self.pages[only_key]),)
        for key,row in items:
            try:
                p=service.workspace_path(self.dest,Path('01_透明导出')/f"{row['source'].stem}.png")
                meta_path=service.workspace_path(self.dest,p.with_suffix('.json').relative_to(self.dest.resolve()))
                draft=self._draft_path(row)
                if draft.is_file():
                    self._restore_draft(key,row,draft)
                    self._restore_early_path(row)
                    drafts+=1;continue
                review=self.review_path(row)
                if not meta_path.is_file() and review.is_file() and json.loads(review.read_text(encoding='utf-8')).get('direct_return'):
                    row['meta']=service.manual_meta(row['source'])
                    self.load_review_state(row)
                    if row.get('registered'):
                        self._restore_early_path(row)
                        found+=1;continue
                    row.pop('meta',None)
                if not p.is_file() and not meta_path.is_file():
                    self._restore_early_path(row)
                    ready+=1;continue
                data=json.loads(meta_path.read_text(encoding='utf-8'))
                if not p.is_file() or data['source_sha256']!=sha(row['source']):raise ValueError()
                if data.get('export_sha256') and data['export_sha256']!=sha(p):raise ValueError()
                for r in data['regions']:
                    for k in ('bbox_xyxy','gemini_context_bbox_xyxy'):service.rect(r[k],data['width'],data['height'])
                    if 'shape' in r:geo.validate(r['shape'],data['width'],data['height'])
                    if 'export_outline' in r:geo.validate(r['export_outline'],data['width'],data['height'])
                self.install_export(key,data,p)
                self.load_review_state(self.pages[key]);self._restore_early_path(row);found+=1
            except (OSError,ValueError,KeyError,TypeError,AttributeError,IndexError):
                invalid+=1
                row['message']='记录损坏或版本不符 · 请复核'
                self.paint_queue(key)
        if self.current():
            self.view.setCurrentIndex(2 if self.current().get('registered') else
                                      (0 if self.mark_origins.isChecked() or not self.current().get('export') else 1))
        self.say(f'工作区 {len(self.pages)} 页 · 已载入 {found} 页 · 草稿 {drafts} 页 · 待检测 {ready} 页'
                 +(f' · {invalid} 页记录不匹配，请检查。' if invalid else '。'))
        self.page_changed()

    def _draft_path(self,row):
        return service.workspace_path(self.dest,Path('检测草稿')/f"{row['source'].stem}.json")

    def _save_draft(self,row):
        if not self.dest or row.get('project_pair') or row.get('registered') or row.get('export'):return
        try:
            meta=self._export_meta(row)
            # Preserve the two independent shapes and the selection style only.
            # Drafts cannot grant permission to paste, even if a file was edited.
            for r,e in zip(meta['regions'],row['edits']):
                r['donor_shape']=e['donor']
                r['recommended_mode']=e['kind']
                r['color']=e['color']
                r['ink_style']=e.get('ink_style','auto')
            service.save_document(self._draft_path(row),meta)
        except (OSError,ValueError,KeyError,TypeError) as exc:
            self.say('未能保存草稿，请先导出再切换工作区：'+str(exc))

    def _forget_draft(self,row):
        if self.dest and not row.get('project_pair'):
            self._draft_path(row).unlink(missing_ok=True)

    def _restore_draft(self,key,row,path):
        from PIL import Image, ExifTags
        meta=json.loads(path.read_text(encoding='utf-8'))
        if meta['source_sha256']!=sha(row['source']):raise ValueError('原图已变化。')
        with Image.open(row['source']) as image:
            orientation=image.getexif().get(ExifTags.Base.Orientation,1)
            size=image.size[::-1] if orientation in (5,6,7,8) else image.size
            if size!=(meta['width'],meta['height']):raise ValueError('原图尺寸不符。')
        w,h=meta['width'],meta['height']
        edits=self.edit_rows(meta)
        seen=set()
        for r,e in zip(meta['regions'],edits):
            if not isinstance(r['id'],str) or r['id'] in seen:raise ValueError('草稿区域编号不匹配。')
            seen.add(r['id'])
            for k in ('bbox_xyxy','gemini_context_bbox_xyxy'):service.rect(r[k],w,h)
            if 'export_outline' in r:geo.validate(r['export_outline'],w,h)
            for k in ('clear','donor'):geo.validate(e[k],w,h)
            if e['kind'] not in {'flat_lettering','paper','paper_ink','color_ink','art','lama_ink','layered_ink'}:
                raise ValueError('草稿方式无效。')
            color=r.get('color',[24,24,24]);style=r.get('ink_style','auto')
            if len(color)!=3 or any(type(v) is not int or not 0<=v<=255 for v in color) or style not in LAMA_INK_STYLES:
                raise ValueError('草稿颜色无效。')
            e.update(color=color,ink_style=style,approved=False)
        for field in ('export','registered','return','output'):row.pop(field,None)
        row.update(meta=meta,edits=edits,undo=[],message=f'已恢复草稿 · {len(edits)} 框')
        self.paint_queue(key)

    def review_path(self,row):
        return service.workspace_path(self.dest,Path('复核记录')/f"{row['source'].stem}.json")

    def save_review_state(self,checked=False):
        if not self.dest:
            self.say('先选择工作目录，再保存复核记录。');return
        if not self.pages:
            self.say('当前队列没有页面可保存。');return
        n=0
        try:
            for row in self.pages.values():
                if not row.get('registered'):continue
                self.save_row_review(row)
                n+=1
            self.say(f'已保存 {n} 页复核。用「打开工作区」可继续。')
        except (ValueError,OSError) as exc:self.say(f'无法保存：{exc}')

    def save_row_review(self,row):
        root=self.dest.resolve()
        ret=Path(row['return']).resolve()
        field={'return_rel':ret.relative_to(root).as_posix()} if ret.is_relative_to(root) else {'return_path':str(ret)}
        review=dict(source_sha256=row['meta']['source_sha256'],**field,
                    aligned_sha256=row['registered']['aligned_sha256'],
                    return_sha256=row['registered']['return_sha256'],
                    metrics=row['registered']['metrics'],edits=row['edits'],regions=row['meta']['regions'])
        if not row.get('project_pair'):
            review['direct_unchecked']=bool(row.get('direct_unchecked'))
            review['direct_excluded']=sorted(row.get('direct_excluded',set()) & self._direct_eligible(row).keys())
            direct=row.get('direct_output')
            if direct and row.get('direct_output_signature')==clean_preview.ui_signature(row) and Path(direct).is_file() and Path(direct).resolve().is_relative_to(root):
                review['direct_output_rel']=Path(direct).resolve().relative_to(root).as_posix()
                review['direct_output_sha256']=sha(Path(direct))
            review['direct_return']=not bool(row.get('export'))
            review['export_revision']=row['meta'].get('export_revision')
        out=row.get('output')
        if out and Path(out).is_file() and Path(out).resolve().is_relative_to(root):
            review['output_rel']=Path(out).resolve().relative_to(root).as_posix()
            review['output_sha256']=sha(Path(out))
        service.save_document(self.review_path(row),review)
        self._forget_draft(row)

    def load_review_state(self,row):
        try:
            s=json.loads(self.review_path(row).read_text(encoding='utf-8'))
            if s['source_sha256']!=row['meta']['source_sha256']:return
            if s.get('direct_return') and row.get('export'):return
            if not s.get('direct_return') and s.get('export_revision')!=row['meta'].get('export_revision'):return
            return_path=service.workspace_path(self.dest,s['return_rel']) if 'return_rel' in s else Path(s['return_path'])
            aligned=service.workspace_path(self.dest,Path('02_配准预览')/f"{row['source'].stem}.png")
            if not (return_path.is_file() and aligned.is_file()):return
            if row.get('project_donor') and return_path.resolve()!=row['project_donor'].resolve():return
            if row.get('project_registration') and s['metrics'].get('origin')!='imported_project':return
            if row.get('project_registration'):
                import numpy as np
                m=np.asarray(row['project_registration']['matrix']); saved=np.asarray(s['metrics'].get('matrix'))
                if saved.shape!=(3,3) or not np.allclose(m/m[2,2],saved):return
            if sha(return_path)!=s['return_sha256'] or sha(aligned)!=s['aligned_sha256']:return
            w,h=row['meta']['width'],row['meta']['height']
            approved_regions=copy.deepcopy(s.get('regions',row['meta']['regions']))
            allowed={r['id'] for r in approved_regions}
            for r in approved_regions:
                if 'shape' in r:geo.validate(r['shape'],w,h)
                for k in ('bbox_xyxy','gemini_context_bbox_xyxy'):service.rect(r[k],w,h)
            edits=s['edits']
            for r in edits:
                geo.validate(r['clear'],w,h);geo.validate(r['donor'],w,h)
                if 'paste_offset' in r:clean_preview.validated_paste_offset(r['paste_offset'])
                if 'paste_scale' in r:clean_preview.validated_paste_scale(r['paste_scale'])
                if r['id'] not in allowed or r['kind'] not in {'flat_lettering','paper','paper_ink','color_ink','art','lama_ink','layered_ink'}:return
                if not isinstance(r.get('layered_issue',''),str):return
                if len(r['color'])!=3 or any(type(v) is not int or not 0<=v<=255 for v in r['color']):return
                if type(r['approved']) is not bool or type(r.get('no_paste',False)) is not bool:return
                if r.get('no_paste') and r['approved']:return
                if type(r.get('auto_covered',False)) is not bool or (r.get('auto_covered') and r['approved']):return
                if 'whole_area' in r and (row.get('project_pair') or r.get('no_paste')
                        or not isinstance(r['whole_area'],str) or not re.fullmatch('[0-9a-f]{32}',r['whole_area'])):return
                if 'whole_area_scope' in r and (r['whole_area_scope']!='bubble_outline' or not r.get('whole_area')):return
                if type(r.get('auto_group',False)) is not bool or (r.get('auto_group') and not r.get('whole_area')):return
                if r.get('ink_style','auto') not in LAMA_INK_STYLES:return
            row.update(registered={'path':aligned,'return_sha256':s['return_sha256'],
                       'aligned_sha256':s['aligned_sha256'],'metrics':s['metrics']},edits=edits)
            row['meta']['regions']=approved_regions
            row['return']=return_path
            if not row.get('project_pair') and self._is_white_return(row):
                row['direct_unchecked']=s.get('direct_unchecked') is True
                skipped=s.get('direct_excluded',[])
                if isinstance(skipped,list):
                    row['direct_excluded']={k for k in skipped if isinstance(k,str) and k in self._direct_eligible(row)}
                if 'direct_output_rel' in s:
                    result=service.workspace_path(self.dest,s['direct_output_rel'])
                    if (result.is_file() and sha(result)==s.get('direct_output_sha256')
                            and imported_clean.output_matches(row['source'],self.dest,result)):
                        row.update(direct_output=result,direct_output_signature=clean_preview.ui_signature(row))
            if 'output_rel' in s:
                output=service.workspace_path(self.dest,s['output_rel'])
                if (output.is_file() and sha(output)==s['output_sha256']
                        and (row.get('project_pair') or imported_clean.output_matches(row['source'],self.dest,output))):
                    row['output']=output
            row['message']='已读回复核记录'
            self._migrate_project_edits(row)
            self.paint_queue(row['source'].stem.casefold())
        except (ValueError,OSError,KeyError,TypeError,AttributeError):return

    @staticmethod
    def _migrate_project_edits(row):
        if not row.get('project_pair'):return 0
        migrated=0
        for edit in row.get('edits',[]):
            if edit.get('kind')!='lama_ink':
                edit.update(kind='lama_ink',ink_style='auto',approved=False)
                migrated+=1
        if migrated:
            row.pop('output',None)
            row['undo']=[]
            row['message']=f'已改用 LaMa · {migrated} 框需重新勾选'
        return migrated

    @staticmethod
    def edit_rows(meta, *, project=False):
        return [{'id':r['id'],'label':r['label'],'origin':origin_for(r,project=project),'focus_review':bool(r.get('focus_review')),'clear':copy.deepcopy(r.get('shape',r['bbox_xyxy'])),'donor':copy.deepcopy(r.get('donor_shape',r.get('shape',r['bbox_xyxy']))),
                 'approved':False,'kind':('lama_ink' if project else r.get('recommended_mode') or ('flat_lettering' if r['label']!='sfx' else 'art')),'color':[24,24,24],**({'ink_style':'auto'} if project else {})}
                for r in meta['regions']]

    def install_export(self,key,meta,p):
        row=self.pages[key]
        row.update(meta=meta,export=p,edits=self.edit_rows(meta),undo=[],message=f"已导出 · {len(meta['regions'])} 框" + (' · 有超大框待复核' if any(r.get('focus_review') for r in meta['regions']) else ''))
        for k in ('return','registered','output','direct_output','direct_output_signature','direct_excluded','direct_unchecked'):
            row.pop(k,None)
        self.paint_queue(key)

    def _ensure_detector(self):
        if not self.pages:
            self.say('请先导入一张图片，或添加文件夹后再处理。')
            return False
        if not self.model:
            self.model=service.existing_model(self.studio.state.config,str(self.settings.value('model','') or ''))
            if self.model:
                self.settings.setValue('model',self.model)
                self.model_status()
            else:
                self.say('没有发现可用的本机 Koharu 模型。请打开“更换本机模型”，选择已安装的 1152 或 HighRes 模型目录；不会下载模型。')
                self.configure_buttons()
                return False
        return True

    def _ensure_output_dir(self,anchor):
        if self.dest is not None:return True
        try:
            self.set_destination(ws.create(self._workspace_root(),Path(anchor).stem))
            return True
        except (OSError,ValueError) as exc:
            self.say('不能新建工作区：'+str(exc));return False

    def start_detect(self):
        row=self.current()
        if row is None:
            self.say('请先导入图片，并在左侧队列选中要处理的页面。')
            return
        if not self._ensure_detector():return
        item=self.book.currentItem()
        key=item.data(ITEM_ROLE)
        if row.get('edits') and not self.confirm_redetect():return
        if not self._ensure_output_dir(row['source']):return
        self.begin('detect',[(key,(row['source'],self.sfx_checkbox.isChecked(),self.detect_clean_checkbox.isChecked(),self.glyph_clean_checkbox.isChecked(),self.native_clean_checkbox.isChecked()))])

    def confirm_redetect(self):
        from PySide6.QtWidgets import QMessageBox
        return QMessageBox.question(self,'重跑检测','本页手动框和审核记录会被新检测替换；旧导出对应的译图可能无法配准，请按新导出重新回传。继续？',
                                   QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                                   QMessageBox.StandardButton.No)==QMessageBox.StandardButton.Yes

    def start_detect_batch(self):
        include_sfx=self.sfx_checkbox.isChecked()
        jobs=[(k,(r['source'],include_sfx,self.detect_clean_checkbox.isChecked(),self.glyph_clean_checkbox.isChecked(),self.native_clean_checkbox.isChecked())) for k,r in self.pages.items() if not r.get('meta') and not r.get('edits')]
        if not jobs:
            self.say('队列里没有待检测页面；如需重跑，请选中页面后点“① 检测”。');return
        if not self._ensure_detector() or not self._ensure_output_dir(jobs[0][1][0]):return
        self.begin('detect',jobs)

    def export_current(self):
        row=self.current()
        if not row:return
        if not self._has_exportable_regions(row):
            self.say('当前页尚未检测，也没有手动画框；请先点击“检测当前页”。')
            return
        if not self._eligible_for_transparent_export(row):
            self.say('当前页仅有拟声词；开关关闭，未导出。');return
        if not self._ensure_output_dir(row['source']):return
        try:
            meta=self._export_meta(row,include_sfx=self.sfx_checkbox.isChecked())
            self.begin('export',[(row['source'].stem.casefold(),(row['source'],meta))])
        except Exception as e:self.say(str(e))

    def export_translation_guide(self, *, marked_only=None):
        row=self.current()
        if self._project_context is not None or self._task is not None:return
        if not row or not row.get('export') or not row.get('meta'):
            self.say('先按当前框导出透明图，再导出白底翻译图。');return
        key=self.book.currentItem().data(ITEM_ROLE)
        self.begin('guide_export',[(key,(row['source'],copy.deepcopy(row['meta']),marked_only))])

    def pick_guide_marks(self, meta):
        from PySide6.QtWidgets import QDialog, QDialogButtonBox, QListWidget
        from .roundtrip_translation_guide import open_region
        box=QDialog(self);box.setWindowTitle('选择要加角标的开放字')
        layout=QVBoxLayout(box)
        layout.addWidget(QLabel('只标勾选处；不删其它文字，不改透明图或回贴复核。'))
        choices=QListWidget()
        layout.addWidget(choices)
        for i,r in enumerate(meta['regions'],1):
            if not open_region(r):continue
            x,y,u,v=r['bbox_xyxy']
            desc='拟声' if r.get('label')=='sfx' else '文字'
            item=QListWidgetItem(f"第 {i} 框 · {desc} · 横向 {(x+u)*50/meta['width']:.0f}% · 纵向 {(y+v)*50/meta['height']:.0f}%")
            item.setData(ITEM_ROLE,r['id'])
            item.setFlags(item.flags()|Qt.ItemFlag.ItemIsUserCheckable)
            item.setCheckState(UNCHECKED)
            choices.addItem(item)
        if not choices.count():
            self.say('本页没有可加角标的开放字。');return None
        actions=QDialogButtonBox(QDialogButtonBox.StandardButton.Ok|QDialogButtonBox.StandardButton.Cancel)
        layout.addWidget(actions)
        actions.accepted.connect(box.accept);actions.rejected.connect(box.reject)
        ok=actions.button(QDialogButtonBox.StandardButton.Ok)
        ok.setEnabled(False)
        ok.setText('导出白底图')
        choices.itemChanged.connect(lambda _:ok.setEnabled(any(choices.item(i).checkState()==CHECKED for i in range(choices.count()))))
        box.resize(460,330)
        if box.exec()!=QDialog.DialogCode.Accepted:return None
        return [choices.item(i).data(ITEM_ROLE) for i in range(choices.count())
                if choices.item(i).checkState()==CHECKED]

    def export_selected_guide(self):
        row=self.current()
        if self._task is not None or self._project_context is not None or not row or not row.get('export'):
            return
        selected=self.pick_guide_marks(row['meta'])
        if selected:self.export_translation_guide(marked_only=selected)

    def open_translation_guides(self):
        if self.dest:
            path=self.dest/'09_白底翻译图'
            if path.is_dir() and not path.is_symlink():
                QDesktopServices.openUrl(QUrl.fromLocalFile(str(path)))

    def export_batch(self):
        rows=[(key,row) for key,row in self.pages.items()
              if not row.get('export') and self._eligible_for_transparent_export(row)]
        if not rows:
            self.say('没有待导出页面；已导出页面和关闭时的纯拟声页会跳过。')
            return
        if not self._ensure_output_dir(rows[0][1]['source']):return
        jobs=[]
        try:
            for key,row in rows:
                jobs.append((key,(row['source'],self._export_meta(row,include_sfx=self.sfx_checkbox.isChecked()))))
            self.begin('export',jobs)
        except Exception as exc:self.say(str(exc))

    @staticmethod
    def _has_exportable_regions(row):
        return bool(row.get('edits'))

    def _invalidate_export(self,row):
        row.pop('early_path',None);row.pop('early_state',None)
        for field in (('output',) if row.get('project_pair') else ('export','return','registered','output')):
            row.pop(field,None)
        for edit in row.get('edits',[]):
            if edit.pop('whole_area',None):edit['approved']=False
            edit.pop('whole_area_scope',None)
            edit.pop('auto_covered',None)
            edit.pop('auto_group',None)
        self._save_draft(row)
        self._restore_early_path(row)

    @staticmethod
    def _export_meta(row,*,include_sfx=True):
        meta=copy.deepcopy(row.get('meta') or service.manual_meta(row['source']))
        meta.pop('export_sha256',None)
        w,h=meta['width'],meta['height']
        prior={r['id']:r for r in meta['regions']}
        meta['regions']=[]
        for e in row['edits']:
            if not include_sfx and e.get('label')=='sfx':continue
            a,b,c,d=geo.bounds(e['clear'])
            from .roundtrip_focus import pad
            old=prior.get(e['id'],{})
            shape=copy.deepcopy(e['clear'])
            same=(shape==old.get('shape',old.get('bbox_xyxy')) and e['label']==old.get('label'))
            if same and old.get('export_kind'):
                region=copy.deepcopy(old)
                region['shape']=shape
            else:
                margin=max(5,min(12,round(min(w,h)*.009)))
                region=dict(id=e['id'],label=e['label'],bbox_xyxy=[a,b,c,d],shape=shape,
                            gemini_context_bbox_xyxy=pad([a,b,c,d],w,h,margin),
                            export_kind='tight_reviewed',export_margin=margin)
            region['origin']=origin_for(e if 'origin' in e else old or e,project=bool(row.get('project_pair')))
            meta['regions'].append(region)
        return meta

    def pick_returns(self):
        eligible=[row for row in self.pages.values() if row.get('meta') and row.get('export')]
        if not eligible:
            self.say('没有已导出页面可配准。先检测并导出需要处理的页面。');return
        start=self._return_start_dir()
        paths,_=QFileDialog.getOpenFileNames(self,'选择 Gemini 回传整图（按文件名匹配）',start,IMAGE_FILTER)
        if paths:
            self.settings.setValue('return_directory',str(Path(paths[0]).parent))
            self.import_returns([Path(p) for p in paths])

    def import_returns(self,paths):
        eligible=[r['source'] for r in self.pages.values() if r.get('meta') and r.get('export')]
        matched=service.matches(paths,eligible)
        if not matched:
            self.say('没有唯一的同名页。先检查文件名，或用「③ 选回传图并配准」。');return
        self.align_matches(matched)

    def pick_one_return(self):
        row=self.current()
        if not row:return
        if not self._has_exportable_regions(row):
            self.say('先检测或手动画框，再导入已有回传图。');return
        if not self._ensure_output_dir(row['source']):return
        if not row.get('meta') or not row.get('export'):
            if not self._eligible_for_transparent_export(row):
                self.say('当前页仅有拟声词；请先开启开关或补画对白框。');return
            row['meta']=self._export_meta(row,include_sfx=self.sfx_checkbox.isChecked())
        start=self._return_start_dir()
        path,_=QFileDialog.getOpenFileName(self,'选择当前页的 Gemini 回传整图',start,IMAGE_FILTER)
        if path:
            self.settings.setValue('return_directory',str(Path(path).parent))
            self.align_matches({row['source'].stem.casefold():Path(path)})

    def _return_start_dir(self):
        saved_text=str(self.settings.value('return_directory','') or '').strip()
        saved=Path(saved_text).expanduser() if saved_text else None
        if saved is not None and saved.is_dir():return str(saved)
        if self.dest and self._project_context is None:
            inside=self.dest/'02_导入回传'
            inside.mkdir(parents=True,exist_ok=True)
            return str(inside)
        return str(self.dest) if self.dest else str(self.current()['source'].parent) if self.current() else ''

    def align_matches(self,matched):
        if not self.dest:
            self.say('先选择工作目录，再进行配准。');return
        jobs=[]
        for key,path in matched.items():
            row=self.pages.get(key)
            if not row or not row.get('meta') or not row.get('edits'):continue
            path=Path(path)
            if not path.is_file():continue
            # A failed replacement must not discard the previous approved proof.
            jobs.append((key,(row['source'],path,copy.deepcopy(row['meta']))))
        if not jobs:self.say('匹配到的原图还没有透明导出清单。');return
        if len(jobs)!=len(self.pages): self.say(f'此次只配准 {len(jobs)} 页；其余页保持不变。')
        self.begin('align',jobs)

    @staticmethod
    def _compose_job(key,row):
        if not row.get('registered') or not row.get('return') or not row.get('meta'):
            return None
        pending={r['id'] for r in row['meta'].get('regions',[]) if r.get('focus_review')}
        selected=[copy.deepcopy(e) for e in row['edits'] if e['approved'] and e['id'] not in pending]
        if not selected:return None
        data=copy.deepcopy(row['meta'])
        return key,(row['source'],row['return'],copy.deepcopy(row['registered']),data,selected)



    @staticmethod
    def _is_white_return(row):
        return ((row or {}).get('registered') or {}).get('metrics',{}).get('origin')==LAYERED_RETURN

    def _early_path(self,row):
        p=(row or {}).get('early_path')
        return p if p and Path(p).is_file() else None

    def _early_meta(self,row):
        return self._export_meta(row,include_sfx=self.sfx_checkbox.isChecked())

    def _restore_imported_clean(self,row):
        if not self.dest or self._project_context is not None:return
        row.pop('imported_clean',None)
        row.pop('imported_clean_error',None)
        try:
            plate=imported_clean.load(row['source'],self.dest)
            if plate:row['imported_clean']=plate
        except (OSError,ValueError,TypeError,AttributeError) as exc:
            row['imported_clean_error']=str(exc)

    def choose_clean_plate(self):
        row=self.current()
        if not row or self._task is not None or self._project_context is not None or self.clean_repair_active():return
        if not self._ensure_output_dir(row['source']):return
        choice,_=QFileDialog.getOpenFileName(self,'选择当前页清底整图',self.settings.value('clean_plate_dir',str(Path(row['source']).parent)), '清底图 (*.png *.jpg *.jpeg *.webp *.tif *.tiff)')
        if not choice:return
        chosen=Path(choice)
        self.settings.setValue('clean_plate_dir',str(chosen.parent))
        self.begin('import_clean',[(self._clean_job(),(row['source'],chosen))])

    def _after_clean_plate_change(self,row):
        for field in ('clean_state','clean_signature','output','quick_output','quick_signature'):
            row.pop(field,None)
        if row.get('registered') and row.get('return'):
            try:self.save_row_review(row)
            except (OSError,ValueError):pass

    def clear_clean_plate(self):
        row=self.current()
        if (not row or not self.dest or self._task is not None
                or self._project_context is not None or self.clean_repair_active()):return
        try:imported_clean.clear(row['source'],self.dest)
        except (OSError,ValueError) as exc:
            self.say(f'无法取消使用清底图：{exc}');return
        self._restore_imported_clean(row)
        self._after_clean_plate_change(row)
        self.preview()
        self.configure_buttons()
        self.say('已取消使用手动清底图，原图和导入文件未删除。')

    def _restore_early_path(self,row):
        if not self.dest:return
        self._restore_imported_clean(row)
        try:
            if not detect_clean.paths(self.dest,row['source'])[0].is_file():return
            meta=self._early_meta(row)
            state=detect_clean.load(row['source'],meta,self.dest) or detect_clean.load(row['source'],meta,self.dest,free_only=True)
            if state:row['early_path']=state['path']
        except (OSError,ValueError,TypeError,KeyError):pass

    def _early_for_edit(self,row):
        if not self._early_path(row):return None
        cache=row.get('early_state')
        if cache:return cache
        meta=self._early_meta(row)
        state=detect_clean.load(row['source'],meta,self.dest,editable=True) or detect_clean.load(row['source'],meta,self.dest,editable=True,free_only=True)
        if state:row['early_state']=state
        return state

    def _current_clean(self,row):
        if not row or not row.get('clean_state'):return None
        state=row['clean_state']
        return state if (row.get('clean_signature')==clean_preview.ui_signature(row)
                         and (state.get('direct') or state['selected_only']==self.clean_selected.isChecked())) else None

    def _clean_job(self):
        return self.book.currentItem().data(ITEM_ROLE)

    def _native_cleanup_toggled(self, on):
        self.settings.setValue('koharuNativeClean',on)
        self.configure_buttons()

    def start_native_clean(self):
        row=self.current()
        if not row or self._task is not None or self._project_context is not None or self.clean_repair_active():return
        if row.get('imported_clean') or row.get('imported_clean_error'):
            self.say('当前页使用手动清底图；如要重新清底，请先取消使用。');return
        if not self._ensure_output_dir(row['source']):return
        self.begin('native_clean',[(self._clean_job(),(row['source'],self._early_meta(row),self.sfx_checkbox.isChecked()))])

    def _toggle_direct_unchecked(self, enabled):
        row=self.current()
        if row is None or not self._is_white_return(row) or self._task is not None:return
        row['direct_unchecked']=bool(enabled)
        self.configure_buttons()
        self.refresh_table(self.table.currentRow())
        self.preview()
        if enabled:self.say('直接回贴不会逐框确认或检查重叠；成品另存。请核对气泡边线和漏字。')

    @staticmethod
    def _direct_eligible(row):
        row=row or {}
        skip={e['id'] for e in row.get('edits',[]) if e.get('no_paste')}
        return {r['id']:r for r in (row.get('meta') or {}).get('regions',[])
                if not r.get('focus_review') and r['id'] not in skip}

    def _direct_edits(self,row):
        edits=copy.deepcopy(row['edits'])
        by_id={e['id']:e for e in edits}
        for key in row.get('direct_excluded',set()) & self._direct_eligible(row).keys():
            if key not in by_id:
                by_id[key]={'id':key}
                edits.append(by_id[key])
            by_id[key]['direct_excluded']=True
        return edits

    def open_direct_selection(self):
        if not self.direct_pick_btn.isEnabled():return
        self._toggle_direct_unchecked(True)
        self.end_draw()
        self.view.setCurrentIndex(2)
        self._side_controls[1].setChecked(True)
        self.inspector_tabs.setCurrentIndex(0)
        self.overlay()
        self.say('首次默认全选。点图上的框或右侧复选框可切换；橙虚线框不会清字或回贴。')

    def _set_direct_excluded(self,keys,*,selected=None):
        row=self.current()
        if not row or self._task is not None or self.clean_repair_active():return
        row['direct_excluded']=set(keys)
        self.refresh_table(self.table.currentRow() if selected is None else selected)
        self.configure_buttons()
        self.overlay()
        if self.dest and row.get('return') and row.get('registered'):
            try:self.save_row_review(row)
            except (ValueError,OSError) as exc:self.say(f'本次选择有效，但无法保存复核：{exc}')

    def start_direct_finish(self):
        row=self.current()
        if (not row or not self._is_white_return(row)
                or self._task is not None or self.clean_repair_active()):return
        if not (self._direct_eligible(row).keys()-row.get('direct_excluded',set())):
            self.say('没有勾选回贴框，成品未改动。');return
        row['direct_unchecked']=True
        self.refresh_table(self.table.currentRow())
        state=self._current_clean(row)
        args=(state,) if state and state.get('direct') else (row['source'],row['return'],
              copy.deepcopy(row['registered']),copy.deepcopy(row['meta']),self._direct_edits(row))
        self.begin('clean_direct_finish',[(self._clean_job(),args)])

    def start_quick_clean(self):
        row=self.current()
        if not row or self._task is not None:return
        if row.get('imported_clean') and not self._current_clean(row):
            if not self._is_white_return(row):
                self.say('请先导入并配准白底回传，再直接在这张导入清底图上涂抹。')
                return
            self._quick_after_prepare=row
            self.start_clean_preview(selected=False)
            if self._task is None:self._quick_after_prepare=None
        else:self.start_clean_draw('quick_heal','brush',free=True)

    def start_clean_preview(self, *, selected=None):
        row=self.current()
        if self._task is not None or self._project_context is not None or not row:return
        if not self._is_white_return(row):
            if row.get('imported_clean') or row.get('imported_clean_error'):
                self.say('先检查导入的清底图，再单独导入并配准白底译图。');return
            if self.native_clean_checkbox.isChecked():
                self.start_native_clean();return
            if row.get('edits'):
                self.begin('detect_clean_again',[(self._clean_job(),(row['source'],self._early_meta(row),self.glyph_clean_checkbox.isChecked()))])
            return
        direct=bool(row.get('direct_unchecked'))
        only=False if direct else (self.clean_selected.isChecked() if selected is None else selected)
        if only and not any(e.get('approved') for e in row['edits']):
            self.say('先勾选要从导入图取字的框，再预览清底。');return
        self.begin('clean_prepare',[(self._clean_job(),(row['source'],row['return'],
                 copy.deepcopy(row['registered']),copy.deepcopy(row['meta']),self._direct_edits(row) if direct else copy.deepcopy(row['edits']),only,direct))])

    def clean_repair_active(self):
        return self._clean_repair_session is not None

    def _clean_repair_state(self,row):
        early=(row or {}).get('early_state')
        if row and ((self._clean_repair_session or {}).get('late')
                    or row.get('imported_clean') or row.get('imported_clean_error')):
            return self._current_clean(row)
        return early if (self._clean_repair_session or {}).get('free') else self._current_clean(row) or early

    def _sync_clean_repair_controls(self):
        session=self._clean_repair_session
        busy=self._task is not None
        active=session is not None
        self.clean_repair_done.setVisible(active)
        self.clean_repair_done.setEnabled(active and not busy)
        self.clean_repair_label.setVisible(active)
        free=bool(active and session.get('free'))
        self.clean_repair_expand.setVisible(active and not free)
        region=(self.active_edit() or {}).get('id') if active else None
        ext=active and not free and bool(clean_preview.repair_guard(self._clean_repair_state(self.current()),region,expand=True))
        toggle_signals=self.clean_repair_expand.blockSignals(True)
        self.clean_repair_expand.setChecked(bool(active and session.get('expand') and ext))
        self.clean_repair_expand.blockSignals(toggle_signals)
        self.clean_repair_expand.setEnabled(ext and not busy)
        self.book.setEnabled(not active)
        self.canvas.setEnabled(not active or not busy)
        for i,b in enumerate(self.view_buttons):
            if active:b.setEnabled(not busy and i==6)
        if not active:
            self.clean_repair_btn.setText('修补清底 ▾')
            return
        method,shape,fill=session['tool']
        tag={'lama':'LaMa ','lama_ctx':'LaMa 宽上下文 ','koharu_native':'Koharu 原生消除 ','solid':'纯色 ','paper':'渐变补底 ','quick_heal':'快速清底 '}[method]+{'brush':'笔刷','polygon':'多边形','rectangle':'矩形'}[shape]
        self.clean_repair_btn.setText(tag+' ▾')
        self.clean_repair_label.setText(('自由修补中 · ' if free else '修复中 · ')+tag+(f' · 第 {self.table.currentRow()+1} 框' if not free and self.active_edit() else ''))
        self.clean_repair_btn.setEnabled(not busy)
        for b in (self.upload_btn,self.add_action,self.folder_action,self.new_workspace_btn,self.workspace_open_btn,
                  self.workspace_menu_btn,self.remove_btn,self.focus_btn,
                  self.reset_page_btn,self.undo_reset_page_btn,
                  self.reopen_btn,self.legacy_btn,self.detect_btn,self.batch_detect_btn,
                  self.export_btn,self.batch_export_btn,self.add_export_btn,self.single_return_btn,
                  self.guide_export_btn,self.guide_select_btn,self.guide_open_btn,
                  self.return_btn,self.compose_btn,self.batch_compose_btn,self.auto_compose_btn,
                  self.ink_btn,self.clean_prepare_btn,self.clean_selected,self.clean_move_btn,self.clean_finish_btn,
                  self.direct_unchecked,
                  self.approve_all_btn,self.reset_box_btn,self.add_box_btn,self.brush_btn,
                  self.clear_box_btn,self.donor_box_btn,self.del_box_btn,self.undo_btn,
                  self.color_btn,self.kind,self.lama_style,self.no_paste_btn,self.whole_area_btn,
                  self.next_review_btn,self.next_ink_btn,self.save_btn,self.sfx_checkbox):
            b.setEnabled(False)

    def _arm_clean_repair(self):
        session=self._clean_repair_session
        row=self.current()
        if not session or row is not session['row'] or self._task is not None:return
        state=self._clean_repair_state(row)
        e=self.active_edit()
        self._side_controls[1].setChecked(True)
        self.inspector_tabs.setCurrentIndex(self.clean_tools_tab)
        self._draw_kind='cleanfix'
        shape=session['tool'][1]
        editable=bool(state and (session.get('free') or (e and e['id'] in state['prepared']['guards'])))
        self.canvas.set_mode(shape if editable else 'pan','clear')
        self.brush_width.setVisible(editable and shape=='brush')
        self._sync_clean_repair_controls()

    def start_clean_draw(self,method,shape,*,free=False):
        row=self.current()
        if self._task is not None or not row or self._project_context is not None:return
        imported=row.get('imported_clean') or row.get('imported_clean_error')
        imported_paper=bool(imported and free and method=='paper')
        quick=bool(free and method=='quick_heal')
        direct_lama=bool(free and method in {'lama','lama_ctx'} and
                         (self._current_clean(row) or {}).get('direct'))
        if imported and ((free and not imported_paper and not quick and not direct_lama) or method=='koharu_native'):
            self.say('手动清底图只支持渐变自由补底，不会调用 Koharu。')
            return
        try:
            late=self._current_clean(row)
            late_free=bool((quick and late) or imported_paper or (free and late and late.get('direct') and method in {'lama','lama_ctx'}))
            if late_free:
                if not late:
                    self.say('请先生成回贴清底预览，再圈选渐变底残影。')
                    return
                state=late
            elif free:
                if late and late['prepared']['fixes']:
                    self.say('请先按当前清底回贴，再重新进入自由修补，以免丢失本次回贴预览的手动修补。')
                    return
                if not self._ensure_output_dir(row['source']):return
                state=row.get('early_state') or detect_clean.start_manual(row['source'],self._early_meta(row),self.dest)
            else:
                state=late or self._early_for_edit(row)
        except (ValueError,OSError,KeyError,TypeError) as exc:
            self.say('清底预览无法编辑，请更新清底后重试：'+str(exc));return
        guards=(state or {}).get('prepared',{}).get('guards',{})
        if not free and not guards:
            self.say('当前没有可安全修补的框。请先生成清底预览，再试一次。');return
        active=self.active_edit()
        if not free and (not active or active['id'] not in guards):
            if self.clean_repair_active():
                self.say('该框没有通过清底核验，请在右侧选一个可修补的框。');return
            candidate=next((i for i,e in enumerate(row['edits']) if e['id'] in guards and not self.table.isRowHidden(i)),None)
            if candidate is None:
                self.say('当前没有可选的清底框。请先调整范围并更新清底。');return
            self.table_pick_region(candidate)
        fill=None
        if method=='solid':
            session=self._clean_repair_session
            current=(session['tool'][2] if session else None) or [255,255,255]
            color=QColorDialog.getColor(QColor(*current),self,'选择清底填充色')
            if not color.isValid():return
            fill=[color.red(),color.green(),color.blue()]
        old=self._clean_repair_session or {}
        if free and not late_free:row['early_state']=state
        self._clean_repair_session={'row':row,'tool':(method,shape,fill),'free':free,'late':late_free,
                                    'expand':bool(old.get('expand')) if old.get('row') is row else False}
        self.view.setCurrentIndex(6)
        self.preview()
        self._arm_clean_repair()
        self.configure_buttons()
        self.say(('自由笔刷：按住涂抹，松开后用 LaMa 修补；可连续涂抹。完成后点「确认修复」。'
                  if method in {'lama','lama_ctx'} and shape=='brush' else
                  'Koharu 原生消除：松开笔刷即运行，可连续涂抹。完成后点「确认修复」。' if method=='koharu_native' else
                  '自由修补：只改实际圈选的区域，不需要检测框。完成后点「确认修复」。') if free
                 else '已进入修复模式。在青色边线内连续修补；完成后点「确认修复」。')

    def toggle_clean_expand(self,checked):
        session=self._clean_repair_session
        if not session or self._task is not None:return
        session['expand']=bool(checked)
        self._arm_clean_repair()
        self.preview()
        if checked:self.say('已扩展本框清底边线，只修补实际画到的区域。相邻框和回贴范围不变。')
        else:self.say('已恢复默认清底边线，已完成的修补不受影响。')

    def cancel_canvas_gesture(self):
        if self.clean_repair_active():
            if self._task is None:
                self._arm_clean_repair()
                self.say('已取消这次选区，仍在修复模式。完成后点「确认修复」。')
            return
        self.end_draw()

    def confirm_clean_repair(self):
        if not self.clean_repair_active() or self._task is not None:return
        self._clean_repair_session=None
        self.end_draw()
        self.refresh_table(self.table.currentRow())
        self.preview()
        self.configure_buttons()
        self.say('已确认清底修复，尚未回贴译字。可继续导出或点「确认清底并回贴」。')

    def start_clean_undo(self):
        row=self.current();state=self._clean_repair_state(row)
        if state and state['undo']:
            self.begin('clean_undo',[(self._clean_job(),(state,))])

    def _shown_direct_result(self,row):
        direct=(row or {}).get('direct_output')
        return direct if direct and self._result_preview_path(row)==direct else None

    def _edit_result_path(self,row):
        return self._shown_direct_result(row) or (row or {}).get('output')

    def _result_boxes(self,row,output):
        if not output:return {}
        output=Path(output)
        token=(output,output.stat().st_mtime_ns) if output.is_file() else (output,0)
        memo=row.get('_visible_layout_boxes')
        if memo is not None and memo[0]==token:return memo[1]
        boxes={}
        try:
            receipt=json.loads(output.with_suffix('.json').read_text(encoding='utf-8'))
            boxes={r['id']:r.get('layout_xyxy') for r in receipt['regions']
                   if r.get('mode') in {'layered_ink','unchecked_white_layer'}}
        except (ValueError,OSError,TypeError,KeyError):pass
        row['_visible_layout_boxes']=(token,boxes)
        return boxes

    def _sync_move_ink_button(self):
        row=self.current() or {}
        active=self.active_edit()
        state=self._current_clean(row)
        path=self._shown_direct_result(row)
        normal=self._is_white_return(row) and not row.get('direct_unchecked') and not self._project_context
        placed=bool(active and ((path and active['id'] in self._result_boxes(row,path))
                or (normal and (active['id'] in (state or {}).get('prepared',{}).get('placements',{})
                               or (row.get('output') and active.get('approved'))))))
        allowed=self._task is None and placed and not self.clean_repair_active()
        self.clean_move_btn.setEnabled(allowed)
        self.result_move_btn.setVisible(self.view.currentIndex()==3)
        self.result_move_btn.setEnabled(allowed)
        self.clean_move_btn.setToolTip('')
        self.clean_move_btn.setAccessibleDescription('在成品上直接移动或等比缩放译字，松手自动保存。')
        self._sync_live_controls()

    def _sync_live_controls(self):
        state=self._live_ink
        visible=bool(state and self.view.currentIndex()==3 and
                     self._edit_result_path(self.current())==state['dst'])
        self.live_bar.setVisible(visible)
        if visible:
            idle=self._task is None
            for w in (self.live_x,self.live_y,self.live_scale,self.live_zoom_btn,
                      self.live_page_btn,self.live_reset_btn,self.live_done_btn):
                w.setEnabled(idle)
            self.live_undo_btn.setEnabled(idle and bool(self._live_history))

    def move_clean_ink(self):
        row,edit=self.current(),self.active_edit()
        if not row or not edit or not self.clean_move_btn.isEnabled():return
        if not self._edit_result_path(row):
            # Only the first result needs composing. After that updates run
            # directly on the existing result and verified clean plate.
            self._live_initial_key=edit['id']
            self.start_clean_finish()
            if self._task is None:self._live_initial_key=None
            return
        self._open_live_ink(row,edit['id'])

    def _open_live_ink(self,row,key):
        if self._task is not None:return
        self._live_debounce.stop()
        output=self._edit_result_path(row)
        if self._live_ink and self._live_ink['key']==key and self._live_ink['dst']==output:
            self.view.setCurrentIndex(3);self.preview();self.focus_live_ink();return
        self.begin('live_ink_open',[(self._clean_job(),(row['source'],row['return'],
              copy.deepcopy(row['registered']),copy.deepcopy(row['meta']),self.dest,output,key))])

    def _set_live_controls(self,x,y,scale,queue=False):
        for spin,value in ((self.live_x,x),(self.live_y,y),(self.live_scale,scale)):
            previous=spin.blockSignals(True);spin.setValue(value);spin.blockSignals(previous)
        if queue:self.queue_live_ink()

    def queue_live_ink(self,*_):
        if self._live_ink is not None and self.view.currentIndex()==3 and self._task is None:
            self._live_debounce.start()

    def apply_live_ink(self):
        state=self._live_ink
        if state is None or self._task is not None or self.view.currentIndex()!=3:return
        offset=[self.live_x.value(),self.live_y.value()];scale=self.live_scale.value()
        if offset==state['offset'] and scale==state['scale']:return
        self.live_status.setText('正在更新本框…')
        self.begin('live_ink_apply',[(self._clean_job(),(state,offset,scale))])

    def leave_live_ink(self):
        if self._task is not None:return
        self._live_debounce.stop()
        self._live_ink=None;self._live_history=[];self._live_undo_pending=False
        if self.canvas.target=='placement':self.canvas.set_mode('pan')
        self.preview();self._sync_live_controls()

    def undo_live_ink(self):
        if not self._live_history or self._task is not None:return
        offset,scale=self._live_history[-1]
        self._live_debounce.stop()
        self._live_undo_pending=True
        self._set_live_controls(*offset,scale)
        self.apply_live_ink()
        if self._task is None:self._live_undo_pending=False

    def focus_live_ink(self):
        if self._live_ink is None:return
        from .roundtrip_live_layout import box_at
        a,b,c,d=box_at(self._live_ink)
        view=self.canvas
        vw,vh=view.viewport().width(),view.viewport().height()
        factor=max(.3,min(3.0,vw/max(c-a+160,220),vh/max(d-b+150,200)))
        view._zoom.cancel_pending();view._fit_pending=False;view._leave_fit()
        view.setTransform(QTransform.fromScale(factor,factor))
        view.centerOn((a+c)/2,(b+d)/2)

    def canvas_geometry_changed(self,key,box):
        if key not in ('placement','placement_scale'):
            return self.change_shape(key,box)
        state=self._live_ink
        if not state or self._task is not None:return
        from .roundtrip_live_layout import box_at
        a,b,c,d=box_at(state)
        if key=='placement_scale':
            oa,ob,oc,od=state['box']
            scale=round(100*max(box[2]-box[0],box[3]-box[1])/max(1,oc-oa,od-ob))
            self._set_live_controls(*state['offset'],max(50,min(160,scale)))
        else:
            self._set_live_controls(state['offset'][0]+box[0]-a,
                                    state['offset'][1]+box[1]-b,state['scale'])
        self._live_debounce.stop()
        self.apply_live_ink()

    def start_clean_finish(self):
        if self.clean_repair_active():return
        state=self._current_clean(self.current())
        if state:
            if state.get('direct'):
                self.start_direct_finish();return
            self.begin('clean_finish',[(self._clean_job(),(state,))])
        else:self.say('区域或回传已变化，请重新预览清底。')

    def _donor_pick_toggled(self,on):
        if on and self._is_white_return(self.current()):
            self.clean_selected.setChecked(True)
        self.overlay()

    def open_layout_at_row(self,index):
        if self.view.currentIndex()!=3 or self._task is not None:return
        self.table_pick_region(index)
        self._sync_move_ink_button()
        self.move_clean_ink()

    def live_pick_cell(self,_row,_column):
        if self.view.currentIndex()!=3 or self._task is not None or not self._live_ink:return
        edit=self.active_edit()
        if edit and edit['id']!=self._live_ink['key']:
            row=self.current()
            if edit['id'] in self._result_boxes(row,self._edit_result_path(row)):
                self._open_live_ink(row,edit['id'])

    def canvas_pick_region(self,index):
        row=self.current() or {}
        if self.view.currentIndex()==2 and row.get('direct_unchecked') and 0<=index<len(row.get('edits',[])):
            key=row['edits'][index]['id']
            if key in self._direct_eligible(row):
                self._set_direct_excluded(row.get('direct_excluded',set()) ^ {key},selected=index)
            return
        self.table_pick_region(index)
        self.live_pick_cell(index,0)
        if (self._task is None and self.view.currentIndex()==2 and self.pick_donor_check.isChecked()
                and self._is_white_return(self.current()) and 0<=index<self.table.rowCount()):
            item=self.table.item(index,0)
            if item is not None and item.flags() & Qt.ItemFlag.ItemIsUserCheckable:
                item.setCheckState(UNCHECKED if item.checkState()==CHECKED else CHECKED)

    def start_auto_compose(self):
        row=self.current()
        if self._task is not None or self._project_context is not None:return
        if not row or not row.get('export') or not row.get('meta') or not row.get('edits'):
            self.say('先检测并导出当前页，再选择回传图。');return
        if self._is_white_return(row):
            if row.get('direct_unchecked'):
                self.start_direct_finish();return
            if self._current_clean(row):
                self.view.setCurrentIndex(6)
                self.say(f'已打开现有清底预览。检查无误后，点「{self.clean_finish_btn.text()}」。')
            else:self.start_clean_preview()
            return
        returned=row.get('return') if row.get('registered') else None
        if not returned:
            choice,_=QFileDialog.getOpenFileName(self,'选择回传图并一键回贴',self._return_start_dir(),IMAGE_FILTER)
            if not choice:return
            returned=Path(choice)
            self.settings.setValue('return_directory',str(returned.parent))
        key=self.book.currentItem().data(ITEM_ROLE)
        args=(row['source'],returned,copy.deepcopy(row.get('registered')),copy.deepcopy(row['meta']),copy.deepcopy(row['edits']))
        self.begin('auto_compose',[(key,args)])

    def start_ink_preview(self):
        row=self.current()
        if self._task is not None or not row:return
        donor=row.get('return') or row.get('project_donor')
        if not (donor and row.get('registered') and row.get('meta') and row.get('edits')):
            self.say('先核验配准并准备当前页的文字框。');return
        key=self.book.currentItem().data(ITEM_ROLE)
        self.begin('extract_ink',[(key,(row['source'],donor,copy.deepcopy(row['registered']),
                                       copy.deepcopy(row['meta']),copy.deepcopy(row['edits'])))])

    @staticmethod
    def _ink_current(row):
        if not row or not row.get('ink_signature'):return None
        from .roundtrip_ink_export import preview_signature
        return row if row['ink_signature']==preview_signature(row.get('registered') or {},row.get('edits',[])) else None

    def next_ink_review(self):
        row=self._ink_current(self.current())
        if not row:return
        report=row['ink_report']; cursor=self.table.currentRow()
        indices=[i for i,e in enumerate(row['edits']) if report.get(e['id'],{}).get('status')=='review']
        if not indices:return
        target=next((i for i in indices if i>cursor),indices[0])
        self.view.setCurrentIndex(2)
        self.table_pick_region(target)
        self.say(f"第 {target+1} 框待查：{report[row['edits'][target]['id']]['reason']}。")

    def open_ink_directory(self):
        if self.dest:
            p=self.dest/'06_透明字层'
            if p.is_dir():QDesktopServices.openUrl(QUrl.fromLocalFile(str(p.resolve())))

    def start_compose_current(self):
        row=self.current()
        if not row:
            self.say('请先在左侧队列选中要合成的页面。');return
        if not row.get('registered'):
            self.say('当前页还未配准。先选择回传整图并完成配准。');return
        if self._is_white_return(row) and self._project_context is None:
            if row.get('direct_unchecked'):
                self.start_direct_finish();return
            self.clean_selected.setChecked(True)
            self.start_clean_preview(selected=True);return
        job=self._compose_job(self.book.currentItem().data(ITEM_ROLE),row)
        if job and self._project_context is None:
            meta=row['meta']
            indices=[i for i,e in enumerate(row['edits']) if e['approved']]
            _,conflicts=select_review_scopes(with_bubble_scopes(row['edits'],meta['regions']),indices,meta['width'],meta['height'])
            if conflicts:
                i,j=next(iter(conflicts.items()))
                self.table_pick_region(i)
                self.say(f'第 {i+1} 框与第 {j+1} 框重叠。同一块可用「整区替换」合并；不在同一区域则取消或调整其中一框。')
                return
        if not job:
            self.say('当前页没有已通过区域。先检查右侧区域并勾选要合成的文字框。');return
        if not self.dest:
            self.say('先选择工作目录，再合成页面。');return
        self.begin('compose',[job])

    def start_compose_batch(self):
        jobs=[]
        for key,row in self.pages.items():
            if row.get('output') or self._is_white_return(row):continue
            job=self._compose_job(key,row)
            if job:jobs.append(job)
        if jobs:self.begin('compose',jobs)
        else:self.say('没有可直接批量合成的页面。白底回传请逐页预览清底并确认。')

    @staticmethod
    def _quick_current(row):
        return (row or {}).get('quick_output') if row and row.get('quick_signature')==json.dumps(row.get('edits',[]),sort_keys=True) else None

    def _result_preview_path(self,row):
        row=row or {}
        direct=(row.get('direct_output') if row.get('direct_unchecked')
                and row.get('direct_output_signature')==clean_preview.ui_signature(row) else None)
        for candidate in (direct,row.get('output'),None if self._project_context is not None else self._quick_current(row)):
            if candidate and Path(candidate).is_file():return candidate
        return None

    def open_result(self):
        if not self.dest:return
        row=self.current()
        active=self._quick_current(row) if self.view.currentIndex()==7 else self._result_preview_path(row)
        p=Path(active).parent if active else self.dest/'03_回贴成品'
        QDesktopServices.openUrl(QUrl.fromLocalFile(str((p if p.exists() else self.dest).resolve())))

    def begin(self,mode,jobs):
        if self._task is not None:return
        if self.clean_repair_active() and mode not in {'clean_repair','clean_undo'}:
            self.say('请先点「确认修复」再继续。');return
        if mode!='detect' and not self.dest:
            self.say('先选择工作目录，再执行导出、配准或合成。');return
        if not jobs:
            self.say('当前没有符合条件的页面可处理。');return
        if self.studio._busy_running():
            self.say('原替换工作台还有任务在跑，请先等它结束。');return
        if mode=='export':
            import uuid
            for _,(_,meta) in jobs:meta['export_revision']=uuid.uuid4().hex
        self._mode=mode;self._ok=self._failed=0
        self._last_error=''; self.bar.setRange(0,len(jobs));self.bar.setValue(0)
        self.end_draw()
        t=RoundtripTask(mode,jobs,self.dest,(self.model,self.studio.state.config.bubbles.model_copy(deep=True)),parent=self)
        self._task=t
        t.result.connect(self.done_one);t.fault.connect(self.fail_one)
        t.progress.connect(self.tick);t.finished.connect(self.ended)
        self.configure_buttons();t.start()

    def tick(self,i,n,key):
        self.bar.setValue(i)
        pending=self._task is not None and self._task.isInterruptionRequested()
        self.say(('停止中，当前页结束后停止' if pending else f'处理中 {i}/{n}')+f' · {key}')

    def done_one(self,key,val):
        row=self.pages[key];self._ok+=1
        if self._mode in {'live_ink_open','live_ink_apply'}:
            state=val['live_layout']
            previous=self._live_ink
            if self._mode=='live_ink_open':
                self._live_history=[]
            elif self._live_undo_pending:
                if self._live_history:self._live_history.pop()
            elif previous:
                self._live_history=(self._live_history+[(previous['offset'],previous['scale'])])[-12:]
            self._live_undo_pending=False
            self._live_ink=state if row is self.current() else None
            if self._mode=='live_ink_apply':
                for e in row['edits']:
                    if not state.get('direct') and e['id']==state['key']:
                        e.update(paste_offset=state['offset'],paste_scale=state['scale'])
                # The saved plate remains unchanged; this cached layout was the
                # previous version and must not silently restore its old size.
                row.pop('clean_state',None);row.pop('clean_signature',None)
                row['message']='译字已就地更新'
                self.paint_queue(key)
            self._set_live_controls(*state['offset'],state['scale'])
        elif self._mode=='clean_direct_finish':
            row.update(val)
            row['direct_output_signature']=clean_preview.ui_signature(row)
            row['message']='已另存直接回贴 · 未逐框核验'
            try:self.save_row_review(row)
            except (ValueError,OSError) as exc:row['message']+=f' · 复核未保存：{exc}'
            self.paint_queue(key)
        elif self._mode=='guide_export':
            row.update(val)
        elif 'imported_clean' in val:
            row.update(val)
            row.pop('imported_clean_error',None)
            self._after_clean_plate_change(row)
            row['message']='手动清底图 · 已导入'
            self.paint_queue(key)
        elif 'clean_state' in val and val['clean_state'].get('early'):
            for other in self.pages.values():
                if other is not row:other.pop('early_state',None)
            state=val['clean_state']
            row.update(early_state=state,early_path=state['path'],early_count=len(state['keys']))
            if state.get('native') or (self._clean_repair_session or {}).get('free'):
                for field in ('clean_state','clean_signature','output'):
                    row.pop(field,None)
            row.pop('early_error',None)
            row['message']='Koharu 原生清底' if state.get('native') else f"检测清底 · {len(state['keys'])} 区"
            self.paint_queue(key)
        elif 'clean_state' in val:
            for other in self.pages.values():
                if other is not row:
                    other.pop('clean_state',None);other.pop('clean_signature',None)
            row.update(val)
            state=val['clean_state']
            blocked=self.clean_selected.blockSignals(True)
            self.clean_selected.setChecked(state['selected_only'])
            self.clean_selected.blockSignals(blocked)
            row['clean_signature']=clean_preview.ui_signature(row)
            n=len(state['prepared'].get('direct_ids',state['prepared']['plans']))
            row['message']=f'清底预览 · {n} 个范围' if state.get('direct') else f'待确认 · {n} 区清底'
            self.paint_queue(key)
        elif self._mode=='clean_finish':
            row.update(val)
            state=row['clean_state']
            applied={x[0] for x in state['prepared']['plans']}
            issues=state['prepared']['pending']
            for e in row['edits']:
                e['approved']=e['id'] in applied
                e.pop('auto_covered',None)
                e.pop('layered_issue',None)
                if e['id'] in issues:e['layered_issue']=issues[e['id']]
            row['clean_signature']=clean_preview.ui_signature(row)
            try:self.save_row_review(row)
            except (ValueError,OSError):pass
            row['message']='已按核对的清底回贴'
            self.paint_queue(key)
        elif self._mode=='extract_ink':
            row.update(val)
            n=val['ink_stats']
            row['message']=f"透明字层 · {n['extracted']} 框提取 · {n['review']} 框待查"
            self.paint_queue(key)
        elif 'detection' in val:
            meta=val['detection']
            row.update(meta=meta,edits=self.edit_rows(meta),undo=[],message=f"检测完成 · {len(meta['regions'])} 框" + (' · 有超大框待复核' if any(r.get('focus_review') for r in meta['regions']) else ''))
            for field in ('export','registered','return','output','early_state','early_path','early_count','early_error','early_native'):row.pop(field,None)
            for field in ('early_path','early_count','early_error','early_native'):
                if field in val:row[field]=val[field]
            if row.get('early_path'):row['message']+=(' · Koharu 原生清底' if row.get('early_native') else f" · 清底 {row['early_count']} 区")
            if row.get('early_error'):row['message']+=' · 清底待处理'
            self._save_draft(row)
            self.paint_queue(key)
        elif 'meta' in val:
            if self._mode=='export':
                edits=row['edits']
                self.install_export(key,val['meta'],val['export'])
                if val.get('workspace_source'):row['source']=val['workspace_source']
                try:self._forget_draft(row)
                except (OSError,ValueError) as exc:self.say('工作区草稿未能更新：'+str(exc))
                allowed={r['id'] for r in val['meta']['regions']}
                row['edits']=[e for e in edits if e['id'] in allowed]
                for e in row['edits']:
                    e['approved']=False
                    e.pop('whole_area',None);e.pop('whole_area_scope',None);e.pop('auto_covered',None);e.pop('auto_group',None)
            else:self.install_export(key,val['meta'],val['export'])
        else:
            if self._mode=='align' and 'registered' in val:
                old=row.get('registered') or {}
                new=val['registered']
                if any(old.get(field)!=new.get(field) for field in ('return_sha256','aligned_sha256')):
                    row.pop('output',None)
                    layered = new.get('metrics',{}).get('origin') == LAYERED_RETURN
                    for edit in row['edits']:
                        edit['approved']=False
                        edit.pop('no_paste',None)
                        edit.pop('auto_covered',None)
                        edit.pop('layered_issue',None)
                        if layered:
                            edit['kind']='layered_ink'
                            for field in ('whole_area','whole_area_scope','auto_group'):
                                edit.pop(field,None)
                        elif edit['kind']=='layered_ink':
                            edit['kind']='art' if edit['label']=='sfx' else 'flat_lettering'
            row.update(val)
            if 'output' in val:row.pop('quick_output',None)
            if 'registered' in val and 'output' not in val:
                row['message']='待审核 · 已配准'
                if val['registered'].get('metrics',{}).get('spill_boxes'):
                    row['message']+=' · 发现框外内容'
            else:
                n=self._remaining_reviews(row)
                row['message']=f'部分成品 · {n} 框待审' if n else '已输出 · 框外未改动'
            if self._project_context is None and row.get('registered') and row.get('return'):
                try:self.save_row_review(row)
                except (ValueError,OSError) as exc:row['message']+=' · 记录写入失败：'+str(exc)
            self.paint_queue(key)

    def fail_one(self,key,why):
        self._failed+=1;self._last_error=why
        if key in self.pages:
            self.pages[key]['message']='待处理：'+why
            self.paint_queue(key)

    def ended(self):
        t=self._task
        if t is None:return
        cancelled=t.isInterruptionRequested()
        self._task=None;t.deleteLater()
        if self._mode in {'live_ink_open','live_ink_apply'}:
            state=self._live_ink
            if self._ok and state:
                self.view.setCurrentIndex(3);self.preview()
                self.live_status.setText('拖紫框移动，拖四角等比缩放。松手自动应用。'
                                         if self._mode=='live_ink_open' else '本框已更新 · 未重新清底')
                if self._mode=='live_ink_open':
                    self._side_controls[1].setChecked(True)
                    self.inspector_tabs.setCurrentIndex(self.clean_tools_tab)
                    self.focus_live_ink()
                self.say('可在成品上调整译字。' if self._mode=='live_ink_open' else '已自动更新成品，其他区域不变。')
            else:
                self._live_undo_pending=False
                if state:self._set_live_controls(*state['offset'],state['scale'])
                self.preview()
                self.live_status.setText(self._last_error or '本次调整未应用。')
                self.say(self._last_error or '本次调整未应用。')
            self.configure_buttons()
            return
        if self._mode=='clean_finish' and self._live_initial_key is not None:
            key=self._live_initial_key;self._live_initial_key=None
            if self._ok and self.current() and self.current().get('output'):
                self._open_live_ink(self.current(),key)
                return
        if self._ok:
            self.view.setCurrentIndex({'detect':6 if self._early_path(self.current()) else 0,'detect_clean_again':6,'native_clean':6,'import_clean':6,'export':1,'guide_export':1,'align':2,'compose':3,'pair_prepare':2,'pair_detect':0,'pair_single':7,'auto_compose':6 if self._current_clean(self.current()) else 3,'clean_prepare':6,'clean_repair':6,'clean_undo':6,'clean_finish':3,'clean_direct_finish':3,'extract_ink':4 if (self._ink_current(self.current()) or {}).get('ink_preview') else 2,'pair_quick':7 if (self.current() or {}).get('quick_output') else 0}[self._mode])
        pending_quick=getattr(self,'_quick_after_prepare',None)
        if self._mode=='clean_prepare' and pending_quick is not None:
            self._quick_after_prepare=None
            if self._ok and pending_quick is self.current():
                self.start_clean_draw('quick_heal','brush',free=True)
                return
        if self.clean_repair_active() and self._mode in {'clean_repair','clean_undo'}:
            self.preview()
            self._arm_clean_repair()
            self.configure_buttons()
            state=self._clean_repair_state(self.current())
            action=((state or {}).get('prepared',{}).get('fixes') or [{}])[-1]
            status=('未改变清底：'+self._last_error if self._failed else '已停止本次操作' if cancelled
                    else '已撤销上一次修复' if self._mode=='clean_undo'
                    else '已修补本次范围'+('，框外已自动避开' if action.get('clipped_pixels') else ''))
            self.say(status+'。可继续修补，完成后点「确认修复」。')
            return
        self.page_changed()
        suffix=f'。最近一项：{self._last_error}' if self._failed else ''
        if self._mode=='detect':
            row=self.current() or {}
            detail=('当前页已生成 Koharu 原生清底；还没导入译图。' if row.get('early_native') else f"当前页已生成 {row.get('early_count',0)} 区检测清底；还没导入译图。" if row.get('early_path') else
                    f"当前页检测框已保留；清底未生成：{row['early_error']}" if row.get('early_error') else '尚未导出翻译图。')
            self.say(f"{'已停止' if cancelled else '检测完成'}：{self._ok} 页通过，{self._failed} 页失败。{detail}{suffix}")
        elif self._mode=='import_clean':
            self.say('手动清底图已导入。请对照原图核对同页及位置，再单独导入白底译图。' if self._ok else ('未启用新的手动清底图'+suffix))
        elif self._mode=='export':
            self.say(f"{'已停止' if cancelled else '导出完成'}：{self._ok} 页通过，{self._failed} 页失败。下一步选择回传整图并配准{suffix}")
        elif self._mode=='align':
            self.say(f"{'已停止' if cancelled else '配准完成'}：{self._ok} 页通过，{self._failed} 页失败。{'下一步检查要合成的文字框' if self._ok else '未通过的回传不会覆盖原有预览或复核'}{suffix}")
        elif self._mode=='extract_ink':
            n=(self._ink_current(self.current()) or {}).get('ink_stats',{})
            if self._ok:
                self.say(f"字层预览：{n.get('extracted',0)} 框已提取 · {n.get('review',0)} 框待查 · {n.get('skipped',0)} 框跳过。未清字、未覆盖成品。")
            else:self.say(('已停止。' if cancelled else '未生成字层。')+suffix)
        elif self._mode=='guide_export':
            if self._ok:
                row=self.current() or {}
                kinds=row.get('guide_type_counts',{})
                self.say(f"白底翻译图已保存 · 气泡 {kinds.get('bubble',0)} · 文本框 {kinds.get('textbox',0)}"
                         f" · 开放字角标 {len(row.get('guide_marked',[]))} 组。原透明图不变。")
            else:self.say('未导出白底翻译图'+suffix)
        elif self._mode=='native_clean':
            self.say('Koharu 原生清底已保存，原图未改。' if self._ok else '未生成 Koharu 原生清底'+suffix)
        elif self._mode=='detect_clean_again' or (self._mode in {'clean_repair','clean_undo'}
                and self._ok and self._early_path(self.current()) and not self._current_clean(self.current())):
            if self._ok:
                state=(self.current() or {}).get('early_state') or {}
                issues=state.get('prepared',{}).get('pending',{})
                partial=set(state.get('keys',{})) & set(issues)
                hint=(f' {len(issues)} 框待查（{len(partial)} 框已部分清除），可用清底笔刷补修。'
                      if issues else '不需要回传图；可核对残笔或继续导出。')
                self.say('检测清底已保存。'+hint)
            else:self.say('未生成检测清底'+suffix)
        elif self._mode in {'clean_prepare','clean_repair','clean_undo'} or (
                self._mode=='auto_compose' and self._ok and self._current_clean(self.current())):
            state=self._current_clean(self.current())
            if self._ok and state:
                prep=state['prepared']
                if state.get('direct'):
                    self.say('直接模式的清底预览：点「清底笔刷」即可涂抹；完成后点「确认清底并直接回贴」。')
                else:
                    self.say(f"清底预览：{len(prep['plans'])} 区 · {len(prep['pending'])} 框待查。"
                             "还没贴译字；可修补后点「确认清底并回贴」。")
            else:self.say('未更新清底预览'+suffix)
        elif self._mode=='clean_direct_finish':
            self.say(('直接回贴已另存，未改动审核成品或原图。' if self._ok else '未生成直接回贴成品。')+suffix)
        elif self._mode=='clean_finish':
            self.say(('已按核对的清底图回贴。' if self._ok else '未生成新成品')+suffix)
        elif self._mode=='auto_compose':
            row=self.current() or {}
            n=self._remaining_reviews(row)
            covered=sum(bool(e.get('auto_covered')) for e in row.get('edits',[]))
            spill=bool((row.get('registered') or {}).get('metrics',{}).get('spill_boxes',[]))
            if self._ok:
                group_count=sum(bool(e.get('approved') and not e.get('whole_area')) for e in row.get('edits',[]))
                group_count+=len({e['whole_area'] for e in row.get('edits',[]) if e.get('approved') and e.get('whole_area')})
                unchanged=0
                if row.get('output'):
                    try:
                        receipt=json.loads(Path(row['output']).with_suffix('.json').read_text(encoding='utf-8'))
                        unchanged=sum(r.get('reason')=='unchanged_return' for r in receipt.get('regions',[]))
                    except (ValueError,OSError,TypeError):
                        pass
                detail=f'另有 {unchanged} 处回传拟声未改字，已保留原图。' if unchanged else ''
                self.say(f'一键回贴完成：已贴回 {max(0,group_count-unchanged)} 区，疑似重复 {covered} 框未再贴，待核对 {n} 框。'
                         +detail+('框外内容未自动贴回。' if spill else ''))
            else:self.say(('已停止；未改动原图。' if cancelled else '一键回贴未生成新成品。')+suffix)
        elif self._mode=='compose':
            row=self.current() or {}
            n=self._remaining_reviews(row) if row.get('output') and self._project_context is None else 0
            detail=(f'本页还有 {n} 框待复核，不算全部替换。' if n
                    else '可打开成品目录检查结果' if self._ok else '没有新成品')
            self.say(f"{'已停止' if cancelled else '合成完成'}：{self._ok} 页通过，{self._failed} 页失败。{detail}{suffix}")
        else:
            self.say(f"{'已停止' if cancelled else '本批完成'}：{self._ok} 页通过，{self._failed} 页待处理{suffix}")

    def stop(self):
        if self._task is not None:
            self._task.requestInterruption();self.say('等待当前页完成，再停下其余处理。')

    def stop_for_close(self):
        if self.clean_repair_active():
            self.say('请先点「确认修复」，再关闭窗口。');return False
        if self._task is None:return True
        self.stop();return False

    def page_changed(self,*_):
        if self._live_ink and self._edit_result_path(self.current())!=self._live_ink['dst']:
            self._live_debounce.stop();self._live_ink=None;self._live_history=[]
        if self.clean_repair_active():
            original=self._clean_repair_session['row']
            if self.current() is not original and original.get('item'):
                previous=self.book.blockSignals(True)
                self.book.setCurrentItem(original['item'])
                self.book.blockSignals(previous)
            self.preview()
            self._arm_clean_repair()
            return
        self.end_draw()
        self.refresh_table()
        self.preview()
        self.configure_buttons()

    def toggle_focus(self):
        if self._focus_snapshot is None:
            self._focus_snapshot=([b.isChecked() for b in self._side_controls],self.tools_btn.isChecked())
            self.tools_btn.setChecked(False)
            for b in self._side_controls:b.setChecked(False)
            self.focus_btn.setText('还原')
        else:
            sides,tools=self._focus_snapshot
            self._focus_snapshot=None
            self.tools_btn.setChecked(tools)
            for b,shown in zip(self._side_controls,sides):b.setChecked(shown)
            self.focus_btn.setText('专注')
        if self.canvas._fit_mode:self.canvas.fit(self.canvas._fit_mode)

    def _preview_paths(self,row):
        row=row or {}
        free=bool((self._clean_repair_session or {}).get('free')) and not row.get('imported_clean') and not (self._clean_repair_session or {}).get('late')
        clean=((row.get('early_state') or {}).get('path') or row.get('source')) if free else (self._current_clean(row) or {}).get('path') or (row.get('imported_clean') or {}).get('path') or self._early_path(row)
        paths=[row.get('source'),row.get('export') if self._project_context is None else None,
               (row.get('registered') or {}).get('path'),self._result_preview_path(row),
               (self._ink_current(row) or {}).get('ink_preview'),row.get('return') or row.get('project_donor'),
               clean,
               self._quick_current(row) if self._project_context is not None else None]
        return tuple(p if p and Path(p).is_file() else None for p in paths)

    def preview(self, *, previews=None):
        row=self.current() or {}
        i=6 if self.clean_repair_active() else max(0,self.view.currentIndex())
        paths=self._preview_paths(row) if previews is None else previews
        self._loaded_preview_paths=paths
        available=[bool(p) for p in paths]
        if not available[i]:i=next((j for j,ready in enumerate(available) if ready),0)
        previous=self.view.blockSignals(True)
        try:
            for j,button in enumerate(self.view_buttons):
                self.view.model().item(j).setEnabled(available[j])
                button.setEnabled(available[j]);button.setChecked(j==i)
                if j in {4,5,7}:button.hide()
            self.view.setCurrentIndex(i)
        finally:self.view.blockSignals(previous)
        page_id=row.get('source')
        same=page_id is not None and page_id==getattr(self,'_preview_source',None)
        self._preview_source=page_id
        self._sync_layers(available,i)
        self.canvas.load(paths[i] if available[i] else None,preserve_view=same)
        if i!=3 and self.canvas.target=='placement':self.canvas.set_mode('pan')
        self.overlay()
        self._sync_move_ink_button()

    def refresh_table(self,selected=0):
        self._edits_loading=True
        page=self.current() or {}
        self._migrate_project_edits(page)
        rows=page.get('edits',[])
        project=bool(page.get('project_pair'))
        ink=(self._ink_current(page) or {}).get('ink_report',{})
        self.table.setRowCount(len(rows))
        groups={}
        for i,r in enumerate(rows):
            if r.get('whole_area'):groups.setdefault(r['whole_area'],[]).append(i)
        for i,r in enumerate(rows):
            c=QTableWidgetItem()
            c.setFlags(Qt.ItemFlag.ItemIsSelectable|Qt.ItemFlag.ItemIsUserCheckable|Qt.ItemFlag.ItemIsEnabled)
            c.setCheckState(CHECKED if r['approved'] else UNCHECKED);self.table.setItem(i,0,c)
            label={'sfx':'拟声','text':'文字','manual':'补区'}.get(r['label'],r['label'])
            method=LAMA_INK_STYLES[r.get('ink_style','auto')] if project else {'flat_lettering':'浅底取字','paper':'双框取字','paper_ink':'两版独立取墨','color_ink':'只贴彩色笔画','art':'局部融合','lama_ink':'LaMa＋独立字层','layered_ink':'原底融合'}[r['kind']]
            ink_item=ink.get(r['id'])
            if ink_item:
                tag={'extracted':'已取字','review':'字层待查','skipped':'字层跳过'}[ink_item['status']]
                label+=f' · {tag}'
            token=r.get('whole_area')
            group=groups.get(token,[i])
            if token:
                label_text=f'{i+1} · 整区（{len(group)} 框）'
                method='整区贴回'
            else:
                label_text=f'{i+1} · '+PROVENANCE[origin_for(r,project=project)][0]+' · '+label+(' · 待查' if r.get('focus_review') else '')
            for k,value in [(1,label_text),(2,method)]:
                item=QTableWidgetItem(value);item.setFlags(Qt.ItemFlag.ItemIsSelectable|Qt.ItemFlag.ItemIsEnabled)
                details=[]
                if token:details.append('包含原检测框：'+ '、'.join(str(j+1) for j in group))
                if ink_item and ink_item.get('reason'):details.append(ink_item['reason'])
                if details:item.setData(Qt.ItemDataRole.AccessibleDescriptionRole,'\n'.join(details))
                self.table.setItem(i,k,item)
            self.table.setRowHidden(i, not page.get('direct_unchecked') and i!=group[0])
        if rows:self.table_pick_region(min(max(0,selected),len(rows)-1))
        self._edits_loading=False
        self.refresh_review_status()
        self.row_changed()

    @staticmethod
    def _remaining_reviews(row):
        return sum(not any(e.get(k) for k in ('approved','no_paste','auto_covered')) for e in row.get('edits',[]))

    def refresh_review_status(self):
        row=self.current() or {}
        edits=row.get('edits',[])
        meta=row.get('meta') or {}
        exported={r['id']:r for r in meta.get('regions',[])}
        if row.get('direct_unchecked'):
            eligible=self._direct_eligible(row)
            excluded=row.get('direct_excluded',set())
            previous=self.table.blockSignals(True)
            try:
                self.table.setHorizontalHeaderItem(0,QTableWidgetItem('回贴'))
                for i,e in enumerate(edits):
                    c=self.table.item(i,0)
                    if c is None:continue
                    take=e['id'] in eligible
                    flags=c.flags() & ~Qt.ItemFlag.ItemIsUserCheckable
                    c.setFlags(flags | Qt.ItemFlag.ItemIsUserCheckable if take else flags)
                    yes=take and e['id'] not in excluded
                    c.setData(Qt.ItemDataRole.CheckStateRole,(CHECKED if yes else UNCHECKED) if take else None)
                    c.setText('回贴' if yes else '保留' if take else '不可选')
                self.selection_label.setText(f'直接回贴 · {len(eligible)-len(excluded & eligible.keys())}/{len(eligible)} 框')
            finally:
                self.table.blockSignals(previous)
            return
        if self.table.horizontalHeaderItem(0).text()!='确认':
            self.table.setHorizontalHeaderItem(0,QTableWidgetItem('确认'))
        on=[i for i,e in enumerate(edits) if e.get('approved')]
        off=[i for i,e in enumerate(edits)
             if not e.get('approved') and not e.get('focus_review') and not e.get('no_paste')]
        conflicts={}
        if on and row.get('registered') and self._project_context is None and 'width' in meta and 'height' in meta:
            _,conflicts=select_review_scopes(with_bubble_scopes(edits,meta.get('regions',[])),on,meta['width'],meta['height'],probe=off)
        previous=self.table.blockSignals(True)
        try:
            for i,e in enumerate(edits):
                c=self.table.item(i,0)
                if c is None:continue
                if e.get('no_paste'):
                    label,extra='无需替换','人工确认应保留原样，或已由另一框覆盖。'
                elif e.get('auto_covered'):
                    label,extra='疑似重复','一键回贴时未发现框外独立字形；仍可手动复核，不会删除该框。'
                elif e.get('focus_review') or exported.get(e['id'],{}).get('focus_review'):
                    label,extra='未导出','调整该框后重新导出。'
                elif i in conflicts:
                    label,extra='重叠待审',f'与第 {conflicts[i]+1} 框的清理区或取字区重叠。'
                elif e.get('approved'):
                    label,extra=('已合成','已纳入本页当前成品。') if row.get('output') else ('已确认','已勾选，等待合成。')
                elif not row.get('registered'):
                    label,extra='待配准','先导入回传图。'
                else:
                    label,extra='待确认',e.get('layered_issue') or '未纳入当前成品。'
                flags=c.flags()
                c.setFlags(flags & ~Qt.ItemFlag.ItemIsUserCheckable if e.get('no_paste')
                           else flags | Qt.ItemFlag.ItemIsUserCheckable)
                c.setText(label)
                c.setData(Qt.ItemDataRole.AccessibleDescriptionRole,f'第 {i+1} 框 · {label}。{extra}')
                c.setData(Qt.ItemDataRole.AccessibleTextRole,f'第 {i+1} 框：{label}')
        finally:
            self.table.blockSignals(previous)

    def active_edit(self):
        row=self.current()
        i=self.table.currentRow()
        if row and 0<=i<len(row['edits']):return row['edits'][i]
        return None

    def _sync_kind_options(self,row):
        active=self.active_edit()
        white=self._is_white_return(row)
        for i in range(self.kind.count()):
            self.kind.model().item(i).setEnabled((self.kind.itemData(i)=='layered_ink')==white)
        self.kind.setEnabled(self._task is None and bool(active and not active.get('whole_area')) and not white)
        if (row or {}).get('direct_unchecked'):
            self.tip.setText('绿色 ✓ 回贴，橙色 □ 保留原样。点图或清单即可切换。')
            return
        self.tip.setText(
            '白底回传固定使用 LaMa 清旧字、只贴译字。勾选区域后预览清底，检查无误再回贴。' if white else
            '绿框：清理范围　蓝虚线：译字范围。可批量勾选，或逐框复核。'
        )

    def row_changed(self):
        data=self.active_edit()
        previous=self.kind.blockSignals(True)
        self.kind.setCurrentIndex(self.kind.findData(data['kind']) if data else -1)
        self.kind.blockSignals(previous)
        self._sync_kind_options(self.current())
        self.lama_style.blockSignals(True)
        self.lama_style.setCurrentIndex(self.lama_style.findData((data or {}).get('ink_style','auto')))
        project=self._project_context is not None
        self.color_btn.setVisible((not project and (data or {}).get('kind')!='layered_ink') or
                                  bool(project and data and data.get('ink_style')=='color'))
        self.lama_style.setVisible(project or bool(data and data['kind']=='lama_ink'))
        self.lama_style.setEnabled(self._task is None and bool(data))
        self.lama_style.blockSignals(False)
        self._update_no_paste_button()
        self._update_whole_area_button()
        self.overlay()

        state=self._current_clean(self.current())
        e=self.active_edit()
        self._sync_move_ink_button()
        self.clean_repair_btn.setEnabled(self._task is None and self._project_context is None and bool(self.current()))
        if self.clean_repair_active():
            self._arm_clean_repair()
            self._sync_clean_repair_controls()

    def _update_whole_area_button(self):
        e=self.active_edit()
        row=self.current() or {}
        shown=self._project_context is None
        self.whole_area_btn.setVisible(shown)
        layered = (row.get('registered') or {}).get('metrics',{}).get('origin') == LAYERED_RETURN
        self.whole_area_btn.setEnabled(shown and self._task is None and bool(e and row.get('export')
                                      and row.get('registered') and not e.get('no_paste') and not layered))
        self.whole_area_btn.setText('拆回检测框' if e and e.get('whole_area') else '整区替换')
        self.whole_area_btn.setAccessibleDescription('选中一个区域，合并与它相连的检测框，按原形状并集贴回，不扩成大矩形。')

    def toggle_whole_area(self):
        row=self.current();e=self.active_edit();index=self.table.currentRow()
        if not row or not e or not row.get('registered') or not row.get('export') or self._task is not None or self._project_context is not None:
            return
        edits=row['edits']
        token=e.get('whole_area')
        if token:
            indices=[i for i,part in enumerate(edits) if part.get('whole_area')==token]
        else:
            meta=row['meta']
            indices=proposed_review_group(edits,index,meta['width'],meta['height'],meta.get('regions',[]))
            if len(indices)<2:
                self.say('此处没有与所选框相交、可合并的检测框。可以直接确认这一框。');return
            self._area_proposal=indices
            use_bubble=bool(shared_bubble_outline([edits[i] for i in indices],meta.get('regions',[])))
            area_description=('贴回已核验的同一气泡轮廓。' if use_bubble else
                              '只贴框的形状并集，不填框间空白。')
            self.view.setCurrentIndex(2)
            self.overlay()
            listed='、'.join(str(i+1) for i in indices)
            try:
                ok=QMessageBox.question(self,'整区替换',
                    f'将第 {listed} 框作为一个替换区域，用画布上的青色/蓝色外轮廓一起回贴。{area_description} '

                    '这块若不属于同一处理区域，请取消。确认后仍可拆回原框。',
                    QMessageBox.StandardButton.Yes|QMessageBox.StandardButton.No,QMessageBox.StandardButton.No)
            finally:
                self._area_proposal=()
                self.overlay()
            if ok!=QMessageBox.StandardButton.Yes:return
            new_token=uuid.uuid4().hex
            # Check other approved areas before altering any approval or output.
            plan=copy.deepcopy(edits)
            for i in indices:
                plan[i].update(whole_area=new_token,approved=True)
                if use_bubble:plan[i]['whole_area_scope']='bubble_outline'
            approved=[i for i,r in enumerate(plan) if r.get('approved')]
            _,conflicts=select_review_scopes(with_bubble_scopes(plan,meta.get('regions',[])),approved,meta['width'],meta['height'])
            if conflicts:
                self.say('这组与另一个已确认的区域相交，未合并；请先取消相邻区域或拆开复核。');return
        before=copy.deepcopy(edits);output=row.pop('output',None)
        for i in indices:
            if token:
                edits[i].pop('whole_area',None)
                edits[i].pop('whole_area_scope',None)
                edits[i].pop('auto_group',None)
                edits[i]['approved']=False
            else:
                edits[i].update(whole_area=new_token,approved=True)
                if use_bubble:edits[i]['whole_area_scope']='bubble_outline'
        for part in edits:part.pop('auto_covered',None)
        try:self.save_row_review(row)
        except (ValueError,OSError) as exc:
            row['edits']=before
            if output:row['output']=output
            self.say(f'未能保存整区复核：{exc}');return
        row['message']='整区已拆回原框' if token else f'{len(indices)} 个框已合为一个替换区'
        self.paint_queue(row['source'].stem.casefold())
        self.refresh_table(indices[0]);self.configure_buttons()
        self.say('已拆回检测框，原图与回传图未动。' if token else f'已确认 1 个替换区域（含 {len(indices)} 框）。点「④ 合成当前页」即可。')

    def _update_no_paste_button(self):
        e=self.active_edit()
        row=self.current() or {}
        shown=self._project_context is None
        self.no_paste_btn.setVisible(shown)
        self.no_paste_btn.setEnabled(shown and self._task is None and bool(e and row.get('registered') and not e.get('approved') and not e.get('whole_area')))
        if e and e.get('whole_area'):
            for button in (self.clear_box_btn,self.donor_box_btn,self.del_box_btn,self.kind,self.color_btn):
                button.setEnabled(False)
        elif shown and e and self._task is None:
            for button in (self.clear_box_btn,self.donor_box_btn,self.del_box_btn,self.kind,self.color_btn):
                button.setEnabled(True)
        self.no_paste_btn.setText('恢复待审' if e and (e.get('no_paste') or e.get('auto_covered')) else '标记无需替换')
        self.no_paste_btn.setAccessibleDescription('只对人工确认的重复或无须替换区域使用。不会删除框、图片或复核记录。')

    def toggle_no_paste(self):
        row=self.current();e=self.active_edit()
        if not row or not e or e.get('approved') or e.get('whole_area') or self._project_context is not None or self._task is not None or not row.get('registered'):
            return
        prior_auto=e.pop('auto_covered',None)
        marked=not e.get('no_paste') and not prior_auto
        if marked:e['no_paste']=True
        else:e.pop('no_paste',None)
        try:self.save_row_review(row)
        except (ValueError,OSError) as exc:
            if marked:e.pop('no_paste',None)
            elif not prior_auto:e['no_paste']=True
            if prior_auto:e['auto_covered']=prior_auto
            self.say(f'未能保存复核状态：{exc}')
            return
        self.refresh_review_status()
        self.configure_buttons()
        self.say('已标记无需替换；原图与成品未改动。' if marked else '已恢复待审。')

    def lama_style_changed(self,_index):
        row=self.current();edit=self.active_edit()
        value=self.lama_style.currentData()
        if (not row or not edit or (edit['kind']!='lama_ink' and self._project_context is None)
                or self._task is not None or value not in LAMA_INK_STYLES or edit.get('ink_style','auto')==value):return
        self.checkpoint(row)
        edit.update(ink_style=value,approved=False)
        row.pop('output',None)
        row['message']='LaMa 取字方式已调整 · 待重新审核'
        self.paint_queue(row['source'].stem.casefold())
        self.refresh_table(self.table.currentRow());self.preview();self.configure_buttons()

    def _mark_origins_toggled(self,on):
        self.settings.setValue('markOrigins',on)
        self.overlay()

    def table_pick_region(self,index):
        if 0<=index<self.table.rowCount():
            rows=(self.current() or {}).get('edits',[])
            if self.table.isRowHidden(index) and index<len(rows):
                token=rows[index].get('whole_area')
                if token:index=next(i for i,e in enumerate(rows) if e.get('whole_area')==token)
            self.table.setCurrentCell(index,1)
            self.table.selectRow(index)
            self.table.scrollToItem(self.table.item(index,0),QAbstractItemView.ScrollHint.EnsureVisible)

    def overlay(self):
        i=self.view.currentIndex()
        raw=i==0
        sources=raw and self.mark_origins.isChecked()
        self.origin_legend.setVisible(sources)
        self.mark_origins.setEnabled(raw)
        row=self.current() or {}
        spills=((row.get('registered') or {}).get('metrics') or {}).get('spill_boxes',[]) if i==2 else []
        if i==2 and row.get('direct_unchecked'):
            eligible=self._direct_eligible(row)
            excluded=row.get('direct_excluded',set())
            boxes=[];indices=[]
            for j,e in enumerate(row.get('edits',[])):
                region=eligible.get(e['id'])
                if not region:continue
                shape=region.get('export_outline') or region.get('shape') or region['bbox_xyxy']
                if not geo.is_polygon(shape):shape=region['gemini_context_bbox_xyxy']
                boxes.append({'clear':shape,'direct':shape,'checked':e['id'] not in excluded})
                indices.append(j)
            self.tip.setText('绿色 ✓ 回贴，橙色 □ 保留原样。点图或清单即可切换。')
            self.canvas.boxes(boxes,-1,pick_key='direct',table_indices=indices)
            return
        clean_state=self._current_clean(row) if i==6 else None
        placement_rows=[];placement_indices=[]
        if clean_state and not clean_state.get('direct'):
            prepared=clean_state.get('prepared',{})
            placements=prepared.get('placements',{})
            for table_index,edit in enumerate(row.get('edits',[])):
                key=edit.get('id')
                if key not in placements:continue
                placement_rows.append(dict(id=key,clear=edit['clear'],placement=clean_preview.position_box(
                    clean_state,key,edit.get('paste_offset',(0,0)),edit.get('paste_scale',100))))
                placement_indices.append(table_index)
        guide=('原图编号对应右侧列表；点击框可选中。带「?」的框待查。' if sources
               else '绿框：清理范围　蓝虚线：译字范围。先检查效果，再勾选通过。')
        if i==6:
            if clean_state and clean_state.get('direct'):
                guide='清底预览不含文字。直接回贴完成后，在结果图双击紫框可调整。'
            elif placement_rows:
                guide='紫框是中文译字的实际贴入位置。点击紫框或右侧对应文字行，再点「移动／缩放译字」。'
            else:
                guide='清底预览不含译字；先在右侧勾选要回贴的文字框，再重新预览以显示中文译字位置。'
        guard=None
        if i==6 and row.get('imported_clean'):
            guide='手动导入的整页清底图。请核对同一页、位置未偏移；回贴只从白底译图取字。'
        if i==6 and self.clean_repair_active() and (self._clean_repair_session or {}).get('free'):
            guide='自由修补：圈在哪里就修哪里；不改变译字选区。'
        elif i==6 and self.clean_repair_active():
            state=self._clean_repair_state(row); active=self.active_edit()
            key=(active or {}).get('id')
            expanded=(self._clean_repair_session or {}).get('expand') and clean_preview.repair_guard(state,key,expand=True)
            guard=expanded or clean_preview.repair_guard(state,key)
            guide=(('青色边线已扩展，只修改你画到的部分。' if expanded else '青色边线内可修补；超出的部分不会写入。')
                   if guard else '这框没有通过清底核验，请在右侧选择其他框。')
        if i==5:guide='回传原件：未配准，仅查看；调整译字范围请切到导入图。'
        if i==4:
            guide='只显示透明中文字层，不含回传背景。调整复核框后请重新提取；暂未清理原日文。'
        self.pick_donor_check.setVisible(i==2 and self._is_white_return(row))
        self.tip.setText(guide+(' 橙虚线：回传图超出原导出的内容，不会自动回贴。' if spills else ''))
        edits=row.get('edits',[]) if i in (0,2) else []
        if i in (0,2):
            regions=(row.get('meta') or {}).get('regions',[])
            proposal_members=[edits[j] for j in self._area_proposal]
            preview_bubble=bool(shared_bubble_outline(proposal_members,regions))
            proposed=[dict(e,whole_area='preview',**({'whole_area_scope':'bubble_outline'} if preview_bubble else {}))
                      if j in self._area_proposal else e for j,e in enumerate(edits)]
            scoped=with_bubble_scopes(proposed,regions)
            edits=[{k:v for k,v in e.items() if k!='whole_area'} if j in self._area_proposal else e for j,e in enumerate(scoped)]
        output=self._edit_result_path(row) if i==3 and self._is_white_return(row) else None
        if output and self._result_preview_path(row)==output:
            from .roundtrip_live_layout import box_at
            output=Path(output)
            boxes=self._result_boxes(row,output)
            session=self._live_ink if self._live_ink and self._live_ink['dst']==output else None
            placement_rows=[];placement_indices=[]
            for idx,edit in enumerate(row.get('edits',[])):
                if edit['id'] not in boxes:continue
                if session and edit['id']==session['key']:
                    shape=box_at(session)
                else:shape=boxes[edit['id']] or geo.bounds(edit['donor'])
                placement_rows.append({'id':edit['id'],'clear':edit['clear'],'placement':shape})
                placement_indices.append(idx)
            selected=next((idx for idx,e in enumerate(placement_rows) if session and e['id']==session['key']),-1)
            if session and selected>=0:
                if self.canvas.target!='placement' or self.canvas.mode!='edit':
                    self.canvas.set_mode('edit','placement')
                self.tip.setText('紫框内拖动可移位，四角可等比缩放。只更新该框，松手自动应用。')
            else:
                if self.canvas.target=='placement':self.canvas.set_mode('pan')
                self.tip.setText('紫框是已回贴的译字。双击紫框进入调整，或选框后点「移动／缩放译字」。')
            self.canvas.boxes(placement_rows,selected,pick_key='placement',table_indices=placement_indices)
        elif i==6 and placement_rows:
            selected=placement_indices.index(self.table.currentRow()) if self.table.currentRow() in placement_indices else -1
            self.canvas.boxes(placement_rows,selected,pick_key='placement',table_indices=placement_indices)
        else:
            self.canvas.boxes(edits,self.table.currentRow(),mark_sources=sources,show_outlines=(not raw or sources),
                              spill_boxes=spills,proposal=self._area_proposal,
                              pick_key='donor' if i==2 and self.pick_donor_check.isChecked() else 'clear')
        if i==6 and self.clean_repair_active() and guard:
            self.canvas.show_repair_guard(*guard)

    def check_changed(self,item):
        if self._edits_loading or item.column()!=0:return
        row=self.current()
        if not row:return
        if self.clean_repair_active():
            previous=self.table.blockSignals(True)
            item.setCheckState(CHECKED if row['edits'][item.row()].get('approved') else UNCHECKED)
            self.table.blockSignals(previous)
            return
        if row.get('direct_unchecked'):
            key=row['edits'][item.row()]['id']
            if key not in self._direct_eligible(row):return
            excluded=set(row.get('direct_excluded',set()))
            (excluded.discard if item.checkState()==CHECKED else excluded.add)(key)
            self._set_direct_excluded(excluded,selected=item.row())
            return
        if item.checkState()==CHECKED and row['edits'][item.row()].get('no_paste'):
            self.table.blockSignals(True);item.setCheckState(UNCHECKED);self.table.blockSignals(False)
            self.say('这框已标记无需替换。要贴回，请先点「恢复待审」。')
            return
        if item.checkState()==CHECKED and not row.get('registered'):
            self.say('要先导入并配准回传图，才能确认该框。')
            self.table.blockSignals(True);item.setCheckState(UNCHECKED);self.table.blockSignals(False)
            return
        if item.checkState()==CHECKED and any(r.get('focus_review') and r['id']==row['edits'][item.row()]['id'] for r in (row.get('meta') or {}).get('regions',[])):
            self.table.blockSignals(True);item.setCheckState(UNCHECKED);self.table.blockSignals(False)
            self.say('这个超大框没有导出。请缩到文字范围，重新导出并导入回传图。');return
        token=row['edits'][item.row()].get('whole_area')
        if token:
            idxs=[j for j,e in enumerate(row['edits']) if e.get('whole_area')==token]
            checked=item.checkState()==CHECKED
            if checked:
                existing=[j for j,e in enumerate(row['edits']) if j not in idxs and e['approved']]
                meta=row['meta']
                _,conflicts=select_review_scopes(with_bubble_scopes(row['edits'],meta['regions']),existing+idxs,meta['width'],meta['height'])
                if any(j in conflicts for j in idxs):
                    self.refresh_table(idxs[0]);self.say('整区与其他已确认区域重叠。请先调整相邻区域。');return
            for j in idxs:row['edits'][j]['approved']=checked
            for part in row['edits']:part.pop('auto_covered',None)
            row.pop('output',None)
            self.refresh_table(idxs[0]);self.configure_buttons()
            return
        if item.checkState()==CHECKED and self._project_context is None and row.get('meta'):
            i=item.row()
            existing=[j for j,e in enumerate(row['edits']) if j!=i and e['approved']]
            meta=row['meta']
            _,conflicts=select_review_scopes(with_bubble_scopes(row['edits'],meta['regions']),existing+[i],meta['width'],meta['height'])
            if i in conflicts:
                self.table.blockSignals(True);item.setCheckState(UNCHECKED);self.table.blockSignals(False)
                self.say(f'第 {i+1} 框与已勾选的第 {conflicts[i]+1} 框重叠。请先缩框或取消其中一框。')
                return
        row['edits'][item.row()]['approved']=item.checkState()==CHECKED
        for part in row['edits']:part.pop('auto_covered',None)
        row.pop('output',None)
        approved=sum(1 for edit in row['edits'] if edit.get('approved'))
        row['message']=f'待合成 · {approved} 框已通过' if approved else '待审核 · 已配准'
        self.paint_queue(row['source'].stem.casefold())
        self.refresh_review_status()
        self.overlay()
        self.configure_buttons()

    def approve_all_current(self):
        if (self.current() or {}).get('direct_unchecked'):
            self._set_direct_excluded(set());return
        row=self.current()
        if not row:
            self.say('请先选中要复核的页面。');return
        if not row.get('registered'):
            self.say('请先导入当前页回传整图并完成配准，再确认区域。');return
        if not row.get('edits'):
            self.say('当前页没有可确认的文字区域；可用“新增区域”手动补框。');return
        pending={r['id'] for r in (row.get('meta') or {}).get('regions',[]) if r.get('focus_review')}
        conflicts={}
        edits=row['edits']
        meta=row.get('meta') or {}
        if self._project_context is None and 'width' in meta and 'height' in meta:
            order=automatic_review_order(edits,meta.get('regions',[]),pending)
            accepted,conflicts=select_review_scopes(with_bubble_scopes(edits,meta.get('regions',[])),order,meta['width'],meta['height'])
        else:
            accepted={i for i,e in enumerate(edits) if e['id'] not in pending}
        for i,edit in enumerate(edits):
            edit['approved']=i in accepted
            edit.pop('auto_covered',None)
        approved=len(accepted)
        row.pop('output',None)
        row['message']=f'待合成 · {approved} 框已通过'+(f' · {len(conflicts)} 框重叠待审' if conflicts else '')
        self.paint_queue(row['source'].stem.casefold())
        self.refresh_table(min(conflicts) if conflicts else self.table.currentRow());self.configure_buttons()
        excluded='、'.join(str(i+1) for i in sorted(conflicts)[:12])
        self.say(f'已勾选 {approved} 框。'
                 +(f'{len(conflicts)} 个重叠框留待复核（{excluded}'+('…' if len(conflicts)>12 else '')+'）。' if conflicts else '')
                 +(f'跳过 {len(pending)} 个未导出的超大框。' if pending else '')
                 +'可以合成已勾选的区域。')

    def kind_changed(self):
        e=self.active_edit()
        value=self.kind.currentData()
        if (not e or e.get('whole_area') or self._edits_loading or self._project_context is not None
                or self._task is not None or value is None or value==e.get('kind')
                or self._is_white_return(self.current()) or value=='layered_ink'):return
        e.update(kind=value,approved=False)
        e.pop('layered_issue',None)
        if self.current():
            row=self.current();row.pop('output',None);row['message']='复核方式已调整 · 需要重新审核'
            for part in row['edits']:part.pop('auto_covered',None)
            self.paint_queue(row['source'].stem.casefold())
        self.refresh_table(self.table.currentRow())
        self.preview();self.configure_buttons()

    def pick_color(self):
        e=self.active_edit()
        if not e:return
        c=QColorDialog.getColor(QColor(*e['color']),self,'选择译字实际墨色')
        if c.isValid():
            e.update(color=list(c.getRgb()[:3]),approved=False)
            if self.current():
                row=self.current();row.pop('output',None);row['message']='字色已调整 · 需要重新审核'
                for part in row['edits']:part.pop('auto_covered',None)
                self.paint_queue(row['source'].stem.casefold())
            self.refresh_table(self.table.currentRow())
            self.configure_buttons()

    def begin_draw(self,key,mode='rectangle'):
        row=self.current()
        if not row or (key!='add' and self.active_edit() is None):return
        self.view.setCurrentIndex(2 if key=='donor' and row.get('registered') else 0)
        self._draw_kind=key
        self._canvas_tool_mode=mode
        self._sync_canvas_tools()
        self.canvas.set_mode(mode,key)
        self.brush_width.setVisible(mode=='brush')
        self.say({'polygon':'点选轮廓，回车或点首点闭合；右键退一步，Esc 取消。','brush':'按住拖动涂抹，松开生成一个区域；删除选中框可撤销范围，Esc 取消。'}.get(mode,'在预览拖出矩形；Esc 取消。'))

    def end_draw(self):
        self._draw_kind=None
        self.brush_width.hide()
        self.canvas.set_draw(False)
        if hasattr(self,'canvas_tools'):self._sync_canvas_tools()

    def edit_shape(self,key):
        row=self.current()
        if not row or not self.active_edit():return
        self.view.setCurrentIndex(2 if key=='donor' and row.get('registered') else 0)
        self.overlay()
        self.canvas.set_mode('edit',key)
        self.say('拖边、角、顶点或内部；多边形双击边加点、右键顶点删点。方向键移动 1 像素，Shift 加速。')

    def copy_other_shape(self,key):
        e=self.active_edit()
        if e:self.change_shape(key,e['donor' if key=='clear' else 'clear'])

    def edit_size(self,key):
        row=self.current();e=self.active_edit()
        if not row or not e:return
        try:
            m=row.get('meta') or service.manual_meta(row['source'])
        except Exception as exc:
            self.say(str(exc));return
        w,h=m['width'],m['height']
        a,b,c,d=geo.bounds(e[key])
        dlg=QDialog(self)
        dlg.setWindowTitle('原图像素位置与尺寸')
        form=QFormLayout(dlg)
        form.addRow(QLabel('调整外接范围，多边形内部比例保持不变。'))
        spins=[]
        for label,lower,upper,value in [('左 X',0,w-3,a),('上 Y',0,h-3,b),('宽',3,w-a,c-a),('高',3,h-b,d-b)]:
            field=QSpinBox();field.setRange(lower,upper);field.setValue(value);field.setSuffix(' px')
            form.addRow(label,field);spins.append(field)
        x,y,sw,sh=spins
        x.valueChanged.connect(lambda v:sw.setMaximum(w-v));y.valueChanged.connect(lambda v:sh.setMaximum(h-v))
        bar=QDialogButtonBox(QDialogButtonBox.StandardButton.Ok|QDialogButtonBox.StandardButton.Cancel)
        bar.accepted.connect(dlg.accept);bar.rejected.connect(dlg.reject);form.addRow(bar)
        if dlg.exec()==QDialog.DialogCode.Accepted:
            rect=[x.value(),y.value(),x.value()+sw.value(),y.value()+sh.value()]
            try:self.change_shape(key,geo.resize_to(e[key],rect,w,h))
            except ValueError as exc:self.say(str(exc))
        dlg.deleteLater()

    def edit_coords(self,key):
        e=self.active_edit()
        if not e:return
        value=e[key]
        text,ok=QInputDialog.getMultiLineText(self,'精确像素坐标',
            '矩形：[左, 上, 右, 下]（右/下不含）。多边形：[[x,y],[x,y],…]。使用原图像素。',
            json.dumps(value,ensure_ascii=False))
        if ok:
            try:self.change_shape(key,json.loads(text))
            except ValueError as exc:self.say(f'坐标无法读取：{exc}')

    def convert_shape(self,key):
        e=self.active_edit()
        if e and not geo.is_polygon(e[key]):
            self.change_shape(key,geo.vertices(e[key]))
        self.edit_shape(key)

    def checkpoint(self,row):
        log=row.setdefault('undo',[])
        log.append((copy.deepcopy(row['edits']),copy.deepcopy(row.get('meta'))))
        del log[:-20]

    def undo_edit(self):
        row=self.current()
        if not row or not row.get('undo'):return
        row['edits'],meta=row['undo'].pop()
        if meta is None:row.pop('meta',None)
        else:row['meta']=meta
        for r in row['edits']:r['approved']=False
        self._invalidate_export(row)
        self.refresh_table(self.table.currentRow());self.configure_buttons()
        self.say('已撤销上一步区域编辑；请重新确认有关区域。')

    def finish_draw(self,value):
        row=self.current();key=self._draw_kind
        if not row or not key:return
        if key=='cleanfix':
            session=self._clean_repair_session
            state=self._clean_repair_state(row)
            e=self.active_edit()
            if self._task is not None or not session or session['row'] is not row:return
            free=session.get('free')
            if state and (free or (e and e['id'] in state['prepared']['guards'])):
                method,_,fill=session['tool']
                target=detect_clean.FREE_KEY if free else e['id']
                expand=bool(not free and session.get('expand') and clean_preview.repair_guard(state,target,expand=True))
                self.begin('clean_repair',[(self._clean_job(),(state,target,value,method,fill,expand))])
            else:self.say('该框没有通过清底核验，请选另一个框。')
            return
        if key!='add':
            if self.change_shape(key,value):self.end_draw();self.overlay()
            return
        try:
            s=geo.validate(value,*self.canvas.image_size)
        except ValueError as exc:self.say(str(exc));return
        self.checkpoint(row)
        ident='m'+str(1+max([int(r['id'][1:]) for r in row['edits'] if re.fullmatch(r'm\d+',r['id'])] or [0]))
        if row.get('meta'):
            existing={r['id'] for r in row['meta']['regions']}
            while ident in existing:ident='m'+str(int(ident[1:])+1)
        row['edits'].append(dict(id=ident,label='manual',origin='manual',approved=False,clear=s,donor=copy.deepcopy(s),kind='lama_ink' if row.get('project_pair') else 'flat_lettering',color=[24,24,24],**({'ink_style':'auto'} if row.get('project_pair') else {})))
        if row.get('meta'):
            w,h=row['meta']['width'],row['meta']['height'];a,b,c,d=geo.bounds(s)
            row['meta']['regions'].append(dict(id=ident,label='manual',origin='manual',bbox_xyxy=[a,b,c,d],shape=copy.deepcopy(s),gemini_context_bbox_xyxy=[max(0,a-42),max(0,b-55),min(w,c+42),min(h,d+55)]))
        self.end_draw()
        self._invalidate_export(row)
        row['message']='区域已调整 · 待复核' if row.get('project_pair') else '区域已调整 · 需要重新导出'
        self.paint_queue(row['source'].stem.casefold())
        self.refresh_table(len(row['edits'])-1);self.configure_buttons()

    def change_shape(self,key,val):
        row=self.current();e=self.active_edit()
        if not row or e is None:return False
        if e.get('whole_area'):
            self.say('请先点「拆回检测框」，再调整框的形状。');return False
        try:
            dims=self.canvas.image_size
            if not all(dims):
                m=row.get('meta') or service.manual_meta(row['source'])
                dims=(m['width'],m['height'])
            val=geo.validate(val,*dims)
        except ValueError as exc:
            self.say(str(exc));self.overlay();return False
        if val!=e[key]:
            layered = ((row.get('registered') or {}).get('metrics',{}).get('origin') == LAYERED_RETURN
                       and bool(row.get('export')))
            within_export = False
            if layered:
                from PIL import Image
                import numpy as np
                from .roundtrip_composite import mask_for
                x,y,u,v=geo.bounds(val)
                with Image.open(row['export']) as image:
                    alpha=np.asarray(image.getchannel('A').crop((x,y,u,v)))
                shape=np.asarray(val)-([x,y] if geo.is_polygon(val) else [x,y,x,y])
                within_export=not np.any((mask_for(alpha.shape,shape)>0)&(alpha!=255))
                if key=='donor' and not within_export and not row.get('imported_clean'):
                    self.say('取字范围超出透明导出；如需补斜排笔画，请先手动导入清底图。')
                    self.overlay()
                    return False
            reuse=(key=='clear' and self._project_context is None and bool(row.get('registered'))
                   and bool(row.get('return')) and not e.get('focus_review')
                   and (within_export if layered else scope_contains(e[key],val)))
            self.checkpoint(row)
            e[key]=val;e['approved']=False;e.pop('no_paste',None)
            e.pop('layered_issue',None)
            for part in row['edits']:part.pop('auto_covered',None)
            if origin_for(e,project=bool(row.get('project_pair')))=='koharu':e['origin']='koharu_edited'
            if key=='clear':
                e.pop('focus_review',None)
                if reuse:
                    row.pop('output',None)
                    row['message']='清理范围已缩小 · 沿用回传'
                else:
                    self._invalidate_export(row)
                    row['message']='清理范围已调整 · 待复核' if row.get('project_pair') else '清理范围已调整 · 需要重新导出'
                self.paint_queue(row['source'].stem.casefold())
            else:
                row.pop('output',None);row['message']='译字范围已调整 · 需要重新审核'
                if layered and not within_export:row['message']='取字已外扩 · 重新勾选，再预览清底核验'
                self._save_draft(row)
                self.paint_queue(row['source'].stem.casefold())
            self.refresh_table(self.table.currentRow());self.configure_buttons()
            self.say('外扩只用于取字。请重新勾选，然后预览核验。' if key=='donor' and layered and not within_export else
                     '已沿用回传配准。检查译字框也在范围内，然后重新勾选。' if reuse else
                     '范围已调整，已取消该区审核勾选。' if row.get('project_pair') else
                     '清理范围已调整，请重新导出并配准；已取消审核勾选。' if key=='clear' else
                     '译字范围已调整，已取消该区的审核勾选。')
        return True

    def delete_row(self):
        row=self.current();i=self.table.currentRow()
        if row and 0<=i<len(row['edits']):
            if row['edits'][i].get('whole_area'):
                self.say('请先拆回检测框，再删除单个检测框。');return
            self.checkpoint(row);row['edits'].pop(i);self._invalidate_export(row)
            row['message']='区域已删除 · 待复核' if row.get('project_pair') else '区域已删除 · 需要重新导出'
            self.paint_queue(row['source'].stem.casefold())
            self.refresh_table(i);self.configure_buttons()

    def uncheck(self):
        if (self.current() or {}).get('direct_unchecked'):
            self._set_direct_excluded(set(self._direct_eligible(self.current())));return
        row=self.current()
        if not row:return
        for r in row['edits']:
            r['approved']=False
            r.pop('auto_covered',None)
        row.pop('output',None)
        row['message']='待审核 · 已配准'
        self.paint_queue(row['source'].stem.casefold())
        self.refresh_table(self.table.currentRow())
        self.configure_buttons()
        self.say('已取消当前页全部区域的通过状态。')
