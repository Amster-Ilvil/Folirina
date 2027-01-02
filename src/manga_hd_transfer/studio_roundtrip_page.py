from __future__ import annotations

import copy
import json
import re
import uuid
import time
from collections import OrderedDict
from pathlib import Path

from PySide6.QtCore import Qt, QPointF, QRect, QRectF, QSize, QSettings, QThread, QTimer, Signal, QUrl, QEvent
from PySide6.QtGui import QColor, QKeySequence, QShortcut, QDesktopServices, QImage, QImageReader, QIcon, QPen, QPixmap, QBrush, QPolygonF, QPainterPath, QTransform
from PySide6.QtWidgets import (
    QApplication, QAbstractSpinBox, QComboBox, QTextEdit, QAbstractItemView, QAbstractScrollArea, QButtonGroup, QSizePolicy, QCheckBox, QColorDialog, QFileDialog, QFrame, QGraphicsScene, QGraphicsItem, QInputDialog, QMenu, QMessageBox, QDialog, QDialogButtonBox, QFormLayout, QSpinBox, QSlider,
    QGraphicsView, QGridLayout, QHBoxLayout, QHeaderView, QLabel, QLayout, QLineEdit, QListWidget, QListWidgetItem,
    QProgressBar, QPushButton, QScrollArea, QSplitter, QStackedWidget, QTableWidget, QTableWidgetItem, QTabWidget, QVBoxLayout, QPlainTextEdit, QWidget,
)

from . import roundtrip_service as service
from . import roundtrip_geometry as geo
from . import roundtrip_clean_preview as clean_preview
from . import roundtrip_imported_clean as imported_clean
from . import roundtrip_detect_clean as detect_clean
from . import roundtrip_project
from .roundtrip_queue_filter import RoundtripQueueFilter
from .io_utils import natural_key as _natural_key
from .graphics_zoom import GraphicsZoomController
from .gui_components import StableComboBox, PageNumberControl
from .reader_navigation import ReaderWheel
from . import roundtrip_workspace as ws
from .roundtrip_composite import read
from .roundtrip_detect import sha
from .roundtrip_restore import RestoreState, LAMA_INK_STYLES, PROVENANCE, origin_for
from .roundtrip_registration import SAME_NAME_RETURN, white_return_for_paste
IMAGE_FILTER='图片 (*.png *.jpg *.jpeg *.webp *.bmp *.tif *.tiff)'
from .roundtrip_review_scopes import automatic_review_order, proposed_review_group, scope_contains, select_review_scopes, shared_bubble_outline, with_bubble_scopes

ITEM_ROLE=Qt.ItemDataRole.UserRole
CHECKED=Qt.CheckState.Checked
UNCHECKED=Qt.CheckState.Unchecked
CENTER=Qt.AlignmentFlag.AlignCenter
class _RepairFlowLayout(QLayout):
    """Wrap the existing repair controls to the current inspector viewport.

    Horizontal box layouts advertise the sum of their children's minimum
    widths. In the fixed-width inspector that made the scroll content wider
    than its viewport, and the disabled horizontal scrollbar hid controls.
    Keep logical groups together when they fit, otherwise wrap without
    shrinking a button below its natural label width. Hidden controls take
    no space; the scroll area can derive the wrapped content height.
    """
    def __init__(self, parent=None):
        super().__init__(parent)
        self._items=[]
        self.setContentsMargins(0,0,0,0)
        self.setSpacing(5)

    def addItem(self,item):
        self._items.append(item)

    def count(self):return len(self._items)
    def itemAt(self,index):return self._items[index] if 0<=index<len(self._items) else None
    def takeAt(self,index):return self._items.pop(index) if 0<=index<len(self._items) else None
    def expandingDirections(self):return Qt.Orientation.Horizontal
    def hasHeightForWidth(self):return True
    def heightForWidth(self,width):return self._arrange(QRect(0,0,width,0),False)
    def sizeHint(self):return self.minimumSize()

    def minimumSize(self):
        size=QSize()
        for item in self._items:
            if not item.isEmpty():size=size.expandedTo(item.minimumSize())
        margins=self.contentsMargins()
        return size+QSize(margins.left()+margins.right(),margins.top()+margins.bottom())

    def setGeometry(self,rect):
        super().setGeometry(rect)
        self._arrange(rect,True)

    def _arrange(self,rect,apply):
        margins=self.contentsMargins()
        width=max(1,rect.width()-margins.left()-margins.right())
        spacing=self.spacing()
        rows=[];row=[];used=0
        for item in self._items:
            if item.isEmpty():continue
            widget=item.widget()
            full=bool(isinstance(widget,QLabel) and widget.wordWrap())
            want=width if full else min(width,max(item.sizeHint().width(),item.minimumSize().width(),1))
            if row and (full or used+spacing+want>width):
                rows.append(row);row=[];used=0
            row.append((item,want))
            used+=want+(spacing if len(row)>1 else 0)
            if full:rows.append(row);row=[];used=0
        if row:rows.append(row)
        y=rect.y()+margins.top()
        for row in rows:
            free=max(0,width-sum(w for _,w in row)-spacing*(len(row)-1))
            # Fill each line neatly without equal-width squeezing groups.
            # Labels stay at their natural width beside expanding fields.
            grow=[i for i,(item,_) in enumerate(row)
                  if not isinstance(item.widget(),QLabel)]
            sizes=[w for _,w in row]
            if grow:
                extra,left=divmod(free,len(grow))
                for j,i in enumerate(grow):sizes[i]+=extra+(j<left)
            heights=[]
            for (item,_),w in zip(row,sizes):
                h=item.heightForWidth(w) if item.hasHeightForWidth() else item.sizeHint().height()
                heights.append(max(item.minimumSize().height(),h))
            row_height=max(heights)
            if apply:
                x=rect.x()+margins.left()
                for (item,_),w,h in zip(row,sizes,heights):
                    item.setGeometry(QRect(x,y+(row_height-h)//2,w,h))
                    x+=w+spacing
            y+=row_height+spacing
        if rows:y-=spacing
        return y-rect.y()+margins.bottom()


class _RepairStyleCombo(StableComboBox):
    """Independent, native-style popup tied to the selected page/region.

    A style choice must not land on a new frame if a queued page change
    invalidates the menu while it is open. The inherited menu uses a
    standalone QMenu instead of the unstable proxy-widget combo popup.
    """
    def __init__(self,context,parent=None):
        super().__init__(parent)
        self._style_context=context
        self._opened_context=None

    def showPopup(self):
        self._opened_context=self._style_context()
        super().showPopup()

    def _activate_menu_row(self,row):
        if self.isEnabled() and self._opened_context==self._style_context():
            super()._activate_menu_row(row)

    def close_stale_popup(self):
        if self._stable_popup is not None and (
                not self.isEnabled() or self._opened_context!=self._style_context()):
            self.hidePopup()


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
        self._interrupted=False

    @property
    def interrupted(self):
        return self._interrupted or self.isInterruptionRequested()

    @interrupted.setter
    def interrupted(self,value):
        self._interrupted=bool(value)

    def requestInterruption(self):
        self._interrupted=True
        super().requestInterruption()

    def _ready_model_session(self):
        path = self.model[0] if self.model else ""
        cfg = self.model[1] if self.model and len(self.model) > 1 else None
        if not path or not Path(path).exists():
            from .config import PipelineConfig
            from .model_use import ensure_runtime_for_use, resolve_model_for_use
            self.progress.emit(0, max(1, len(self.jobs)), "正在安装 Koharu")
            config = PipelineConfig()
            if cfg is not None:
                config.bubbles = cfg
            path = str(resolve_model_for_use("koharu_layout", path or None, config=config))
            ensure_runtime_for_use("koharu_layout")
            self.model = (path, cfg)
        return service.model_session(*self.model)

    def _detect_and_clean(self):
        try:session=self._ready_model_session()
        except Exception as exc:
            self.fault.emit('',str(exc));return
        rows=[];n=len(self.jobs)
        total=n+sum(len(args)>2 and bool(args[2]) for _,args in self.jobs)
        for i,(key,args) in enumerate(self.jobs):
            if self.isInterruptionRequested():break
            self.progress.emit(i,total,key+' · 检测')
            try:
                src=args[0]
                include_sfx=args[1] if len(args)>1 else True
                data=service.detect_page(session,src,include_sfx=include_sfx)
                if len(args)>2 and args[2]:
                    rows.append((key,src,data,bool(args[3]) if len(args)>3 else False,
                                 bool(args[4]) if len(args)>4 else False,include_sfx))
                else:
                    self.result.emit(key,{'detection':data})
            except Exception as exc:self.fault.emit(key,str(exc))
            self.progress.emit(i+1,total,key)
        # Do not hold the detector in memory while running the cleanup model.
        del session
        if not rows:return
        import gc
        gc.collect()
        for i,(key,src,data,glyph,native,sfx) in enumerate(rows,n):
            value={'detection':data}
            if self.isInterruptionRequested():
                self.result.emit(key,value)
                continue
            self.progress.emit(i,total,key+' · 清底')
            try:
                if not imported_clean.load(src,self.out):
                    if native:
                        state=detect_clean.prepare_native(src,data,self.out,include_sfx=sfx,stopped=self.isInterruptionRequested)
                    else:
                        state=detect_clean.prepare(src,data,self.out,stopped=self.isInterruptionRequested,**({"glyph_cleanup":True} if glyph else {}))
                    if state:
                        value.update(early_path=state['path'],early_count=len(state['keys']))
                        if native:value['early_native']=True
            except Exception as exc:value['early_error']=str(exc)
            self.result.emit(key,value)
            self.progress.emit(i+1,total,key)

    def run(self):
        if self.mode=='detect':
            self._detect_and_clean();return
        try:
            session=self._ready_model_session() if self.mode in {'detect','pair_detect'} else None
        except Exception as exc:
            self.fault.emit('',str(exc));return
        total=len(self.jobs)
        restore_state=None
        for i,(key,args) in enumerate(self.jobs):
            if self.isInterruptionRequested():break
            self.progress.emit(i,total,key)
            try:
                if self.mode=='restore_workspace':
                    source,sfx=args
                    row={'source':source,'edits':[],'message':'待检测'}
                    if restore_state is None or restore_state.include_sfx!=sfx:
                        restore_state=RestoreState(self.out,sfx)
                    status=restore_state.restore_page(key,row)
                    value={'restored_row':row,'status':status}
                elif self.mode=='pair_prepare':
                    pair,cfg,record=args
                    reg=roundtrip_project.align_project(pair,self.out,cfg,record)
                    value={'registered':reg,'meta':service.manual_meta(Path(pair.target_path))}
                elif self.mode=='pair_detect':
                    jp_path, cn_path, *rest = args
                    include_sfx = bool(rest[0]) if rest else True
                    value={'detection':service.detect_paired(session, jp_path, cn_path, include_sfx)}
                elif self.mode=='pair_single':
                    from .roundtrip_single import repair_one
                    path=repair_one(*args,self.out,stopped=self.isInterruptionRequested)
                    if self.isInterruptionRequested():break
                    value={'single_output':path,'single_id':args[4]['id']}
                elif self.mode=='pair_quick':
                    pair,cfg,record,registered,meta,edits,*options=args
                    direct=bool(options and options[0])
                    selected_only=bool(len(options)>1 and options[1])
                    high_contrast=bool(len(options)>2 and options[2])
                    lama_layer=bool(len(options)>3 and options[3])
                    smart_direct=bool(len(options)>4 and options[4])
                    strong_face=bool(len(options)>5 and options[5])
                    legacy_gray=bool(len(options)>6 and options[6]) and not strong_face
                    pixel_faithful=bool(len(options)>7 and options[7])
                    mr_compat=bool(len(options)>8 and options[8])
                    if registered is None:
                        registered=roundtrip_project.align_project(pair,self.out,cfg,record)
                    jp,cn=Path(pair.target_path),Path(pair.source_path)
                    if mr_compat and not meta:meta=service.manual_meta(jp)
                    if not edits and not mr_compat:
                        if self.isInterruptionRequested():break
                        lease=self._ready_model_session()
                        include_sfx = bool(options[9]) if len(options)>9 else True
                        meta=service.detect_paired(lease,jp,registered['path'], include_sfx)
                        del lease
                        edits=RoundtripPage.edit_rows(meta,project=True)
                    if self.isInterruptionRequested():break
                    if mr_compat:
                        from .mr_compat_direct import preview
                        out,issues=preview(jp,cn,registered,meta,self.out,service.existing_model(cfg,remembered=self.model[0]),stopped=self.isInterruptionRequested)
                    elif smart_direct:
                        from .roundtrip_smart_direct import preview
                        out,issues=preview(jp,cn,registered,meta,edits,self.out,stopped=self.isInterruptionRequested,selected_only=selected_only,high_contrast=high_contrast,strong_face=strong_face,legacy_gray=legacy_gray,pixel_faithful=pixel_faithful)
                    elif lama_layer:
                        from .roundtrip_paired_lama_layer import preview
                        out,issues=preview(jp,cn,registered,meta,edits,self.out,stopped=self.isInterruptionRequested,selected_only=selected_only,high_contrast=high_contrast)
                    elif direct:
                        from .roundtrip_paired_mask import preview
                        out,issues=preview(jp,cn,registered,meta,edits,self.out,stopped=self.isInterruptionRequested,selected_only=selected_only,high_contrast=high_contrast)
                    else:
                        out,issues=service.paired_preview(jp,cn,registered,meta,edits,self.out,stopped=self.isInterruptionRequested)
                    if self.isInterruptionRequested():break
                    skipped={k:v for k,v in issues.items() if v in ('原译字形接近，保留原图。','字形相同，保留高清原图。','没有实际像素变化，保留原图。')}
                    value={'registered':registered,'meta':meta,'edits':edits,'quick_output':out,
                           'quick_issues':{k:v for k,v in issues.items() if k not in skipped},'quick_skipped':skipped,
                           'quick_strong_face':bool(smart_direct and strong_face),'quick_legacy_gray':bool(smart_direct and legacy_gray),'quick_pixel_faithful':bool(smart_direct and pixel_faithful),'quick_mode':'mr_compat_direct' if mr_compat else ('smart_direct' if smart_direct else ('lama_independent_layer' if lama_layer else ('local_mask_direct' if direct else 'lama_preview')))}
                elif self.mode=='export':
                    src,meta=args
                    local=service.store_workspace_image(self.out,'00_原图',src)
                    if sha(local)!=meta['source_sha256']:raise ValueError('检测后原图已改变，请重检。')
                    dst=service.write_export(read(local),meta,local,self.out)
                    # Install the new manifest, including the digest of this export,
                    # not the previous digest inherited from a reopened project.
                    saved=json.loads(service.workspace_sidecar(self.out,dst).read_text(encoding='utf-8'))
                    value={'meta':saved,'export':dst,'workspace_source':local}
                elif self.mode=='guide_refresh_all':
                    from .roundtrip_translation_guide import export_guide
                    row,include_sfx=args
                    fresh=bool(row.get('edits'))
                    meta=RoundtripPage._export_meta(row,include_sfx=include_sfx) if fresh else row['meta']
                    value=export_guide(row['source'],meta,self.out,overwrite=True,from_regions=fresh)
                elif self.mode=='guide_export':
                    from .roundtrip_translation_guide import export_guide
                    src,meta,marked_only,*options=args
                    value=export_guide(src,meta,self.out,marked_only=marked_only,
                                       overwrite=options[0] if options else True)
                elif self.mode=='align':
                    src,ret,meta,*extra=args
                    exact_name=bool(extra and extra[0] and service.exact_return_name(ret,src))
                    if Path(src).resolve()==Path(ret).resolve():
                        raise ValueError('回传图不能是原图本身。')
                    return_directory=ws.artifact_directory(self.out,'02_导入回传')
                    existing=set(return_directory.iterdir()) if return_directory.is_dir() else set()
                    local=service.store_workspace_image(self.out,'02_导入回传',ret,stem=Path(src).stem)
                    try:
                        path,digest,metrics=service.intermediate(src,local,meta,self.out,exact_name=exact_name)
                    except Exception:
                        # A rejected candidate must not replace a previous return or become an orphan workspace copy.
                        if local not in existing:
                            try:local.unlink(missing_ok=True)
                            except OSError:pass
                        raise
                    value={'registered':{'path':path,'return_sha256':digest,'aligned_sha256':sha(path),'metrics':metrics},'return':local,'return_meta':meta}
                elif self.mode in {'restore_first_paste','undo_first_paste'}:
                    from . import roundtrip_first_paste as first_paste
                    method=first_paste.restore if self.mode=='restore_first_paste' else first_paste.undo_restore
                    state=method(self.out,*args,stopped=self.isInterruptionRequested)
                    if state is None:break
                    value={'first_paste_restore':state}
                elif self.mode=='live_scope_apply':
                    from .roundtrip_live_layout import apply_scope
                    state=apply_scope(*args,stopped=self.isInterruptionRequested)
                    if state is None:break
                    value={'live_scope':state}
                elif self.mode in {'live_ink_open','live_ink_apply'}:
                    from . import roundtrip_live_layout as layout
                    method=layout.open_edit if self.mode=='live_ink_open' else layout.apply_edit
                    state=method(*args,stopped=self.isInterruptionRequested)
                    if state is None:break
                    value={'live_layout':state}
                elif self.mode in {'original_restore_apply','original_restore_undo'}:
                    from . import roundtrip_original_restore as original_restore
                    method=original_restore.apply if self.mode=='original_restore_apply' else original_restore.undo
                    state=method(self.out,*args,stopped=self.isInterruptionRequested)
                    if state is None:break
                    value={'restore_original':state}
                elif self.mode=='extract_ink':
                    from .roundtrip_ink_export import extract_page,extract_saved_result
                    method=extract_saved_result if len(args)==7 else extract_page
                    value=method(*args,self.out,stopped=self.isInterruptionRequested)
                    if value is not None:value.setdefault('ink_result_sha256',None)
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
                elif self.mode in {'clean_direct_finish','batch_direct_finish'}:
                    if len(args)==1:
                        state=args[0]
                    else:
                        state=clean_preview.prepare(*args,self.out,direct=True,stopped=self.isInterruptionRequested)
                    if state is None:break
                    from .roundtrip_first_paste import first_for_state
                    first_direct=first_for_state(state)
                    result=clean_preview.finish(state,stopped=self.isInterruptionRequested)
                    if result is None:break
                    prepared=state['prepared']
                    value={'direct_output':result,'first_direct':first_direct,'direct_feedback':{
                        'pending':dict(prepared.get('pending') or {}),
                        'blank':list(prepared.get('direct_blank') or []),
                        'no_erase':list(prepared.get('direct_no_erase') or []),
                        'full_sheet':bool(prepared.get('full_sheet')),
                    }}
                    # Release the previous page before preparing the next.
                    if self.mode=='batch_direct_finish':del prepared,state
                elif self.mode=='batch_layered_finish':
                    variant, payload=args
                    stopped=self.isInterruptionRequested
                    if variant=='ordinary':
                        if stopped():break
                        value={'output':service.compose_page(*payload,self.out,auto_continuation=True)}
                    else:
                        direct=variant=='direct'
                        state=(payload[0] if len(payload)==1 else clean_preview.prepare(
                            *payload,self.out,selected_only=not direct,direct=direct,stopped=stopped))
                        if state is None:break
                        prepared=state['prepared']
                        if not direct and prepared.get('pending'):
                            first=next(iter(prepared['pending'].values()))
                            raise ValueError(f'白底回贴仍有待核对的框：{first}。请在该页预览清底。')
                        from .roundtrip_first_paste import first_for_state
                        first_direct=direct and first_for_state(state)
                        out=clean_preview.finish(state,stopped=stopped)
                        if out is None:break
                        if direct:
                            value={'direct_output':out,'first_direct':first_direct,'direct_feedback':{
                                'pending':dict(prepared.get('pending') or {}),
                                'blank':list(prepared.get('direct_blank') or []),
                                'no_erase':list(prepared.get('direct_no_erase') or []),
                                'full_sheet':bool(prepared.get('full_sheet')),
                            }}
                        else:
                            value={'output':out}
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
    translation_stroke=Signal(object,int)
    geometry_changed=Signal(str,object)
    edit_error=Signal(str)
    cancelled=Signal()
    page_turn=Signal(int)
    region_picked=Signal(int)
    overlapping_region_picked=Signal(int)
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
        self._reader_wheel=ReaderWheel()
        self.reading_mode=False
        self.reading_wheel_enabled=True
        self._scrollbars(False)
        self.image_size=(0,0)
        self.mode='pan';self.target='clear';self._selected=None
        self._points=[];self._hover=None;self._draft=[];self._edit_items=[];self._drag=None
        self.setMouseTracking(True);self.viewport().setMouseTracking(True)
        self._start=None
        self._rubber=None
        self._overlays=[]
        self._selection_items=[]
        self._static_overlay_key=None
        self._static_selected=-1
        self._pix=None
        self._preview_key=None
        self._preview_cache=OrderedDict()
        self.brush_width=32
        self._brush_points=[];self._brush_path=None;self._brush_item=None
        self._brush_cursor=None
        self._brush_press_width=self.brush_width
        self._brush_paint_time=0.
        self._pick_start=None;self._pick_rows=[]
        self.setDragMode(QGraphicsView.DragMode.ScrollHandDrag)

    def load(self,path,*,preserve_view=False,preview_rgb=None,preview_key=None):
        key=preview_key if preview_rgb is not None else None
        if path and preview_rgb is None:
            try:
                resolved=Path(path).resolve()
                st=resolved.stat()
                key=(resolved,st.st_mtime_ns,st.st_size,st.st_ino)
            except OSError:
                pass
        if key is not None and key==self._preview_key and self._pix is not None:
            return
        # Brush preview arrives as RGB in RAM. Update the existing scene item
        # rather than PNG encode/decode + scene.clear + re-fit after every pen.
        in_memory=None
        if preview_rgb is not None:
            height,width=preview_rgb.shape[:2]
            img=QImage(preview_rgb.data,width,height,preview_rgb.strides[0],QImage.Format.Format_RGB888)
            size=(width,height)
            if max(size)>3200:
                img=img.scaled(3200,3200,Qt.AspectRatioMode.KeepAspectRatio,Qt.TransformationMode.SmoothTransformation)
            pix=QPixmap.fromImage(img)
            in_memory=(pix,size)
            if preserve_view and self._pix is not None and self.image_size==size:
                self._pix.setPixmap(pix)
                self._pix.setTransform(QTransform.fromScale(width/pix.width(),height/pix.height()))
                self._preview_key=key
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
        self._brush_cursor=None
        self._brush_points=[];self._brush_path=None;self._brush_item=None
        self._pick_start=None;self._pick_rows=[]
        self._rubber=None; self._start=None; self._overlays=[]; self._selection_items=[]; self._static_overlay_key=None; self._static_selected=-1; self._pix=None
        self._edit_items=[];self._draft=[];self._drag=None;self._hover=None;self._points=[];self._selected=None
        self.image_size=(0,0)
        if not path and in_memory is None:
            item=self.scene().addText('添加原图后，在这里检查预览与文字范围')
            item.setDefaultTextColor(QColor('#718096'))
            self.setSceneRect(item.boundingRect().adjusted(-50,-60,50,60))
        else:
            cached=in_memory if in_memory is not None else self._preview_cache.pop(key,None)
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
                if max(size)>3200:
                    img=img.scaled(3200,3200,Qt.AspectRatioMode.KeepAspectRatio,Qt.TransformationMode.SmoothTransformation)
                cached=(QPixmap.fromImage(img),size)
            pix,self.image_size=cached
            if key is not None:
                self._preview_key=key
                if in_memory is None:
                    self._preview_cache[key]=cached
                    while len(self._preview_cache)>8:
                        self._preview_cache.popitem(last=False)
            self._pix=self.scene().addPixmap(pix)
            self._pix.setTransformationMode(Qt.TransformationMode.SmoothTransformation)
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

    def _selection_ring(self,shape,items=None):
        # Separate selection from workflow colors and increase contrast on dark art.
        for color,width,z in (('#ffffff',6.0,5.7),('#0071cf',3.3,5.8)):
            item=self._outline(shape,self._pen(color,width))
            item.setZValue(z);item.setAcceptedMouseButtons(Qt.MouseButton.NoButton)
            (self._overlays if items is None else items).append(item)

    def show_repair_guard(self,crop,guard):
        self._static_overlay_key=None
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

    @staticmethod
    def _shape_key(shape):
        if not shape:return ()
        return tuple(tuple(x) if isinstance(x,(tuple,list)) else x for x in shape)

    def _static_selection(self,rows,index,pick_key):
        # Static scene geometry stays intact. Only the selection ring and
        # selected placement chip need repainting on a frame selection.
        self.remove_items(self._selection_items)
        if pick_key=='placement':
            for pos in (self._static_selected,index):
                if 0<=pos<len(self._pick_chips):
                    _,chip=self._pick_chips[pos]
                    color='#0071cf' if pos==index else ('#ad6b29' if rows[pos].get('unplaced') else '#a12fbd')
                    chip.setBrush(QBrush(QColor(color)));chip.setZValue(7 if pos==index else 6)
        if 0<=index<len(rows) and rows[index].get(pick_key):
            self._selection_ring(rows[index][pick_key],self._selection_items)
        self._static_selected=index

    def boxes(self,rows,index,*,mark_sources=False,show_outlines=True,spill_boxes=(),proposal=(),pick_key='clear',table_indices=None,style_indices=()):
        indices=list(table_indices) if table_indices is not None else list(range(len(rows)))
        static_key=None
        if self._pix is not None and self.mode=='pan' and pick_key in ('direct','placement') and show_outlines and not spill_boxes and not proposal:
            static_key=(pick_key,tuple(indices),tuple(sorted(style_indices)),
                        tuple((self._shape_key(r.get(pick_key)),self._shape_key(r.get('clear')),
                               bool(r.get('checked')),bool(r.get('unplaced')),bool(r.get('layout_group')),
                               str(r.get('id',''))) for r in rows))
            if pick_key=='placement' and any(not r.get('placement') for r in rows):static_key=None
        self._selected=rows[index] if pick_key!='direct' and 0<=index<len(rows) else None
        self._pick_rows=rows if show_outlines else []
        self._pick_key=pick_key
        self._pick_indices=indices
        self._active_pick_index=indices[index] if 0<=index<len(indices) else None
        if static_key is not None and static_key==self._static_overlay_key:
            self._static_selection(rows,index,pick_key)
            self.paint_edit()
            return
        self.remove_items(self._selection_items)
        self.remove_items(self._overlays)
        self._static_overlay_key=static_key
        self._static_selected=-1
        self._pick_chips=[]
        if self._pix is None:return
        def paint_batch():
            chosen=set(style_indices)
            for j,r in enumerate(rows):
                if self._pick_indices[j] not in chosen:continue
                shape=r.get(pick_key) or r.get('donor') or r.get('clear')
                if not shape:continue
                edge=self._outline(shape,self._pen('#00a99a',3.4))
                edge.setZValue(9);edge.setAcceptedMouseButtons(Qt.MouseButton.NoButton)
                self._overlays.append(edge)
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
                if i==index and static_key is None:self._selection_ring(shape)
                label=('✓ ' if on else '□ ')+str(self._pick_indices[i]+1)
                x,y,*_=geo.bounds(shape)
                chip=self.scene().addRect(0,0,24+7*len(label),24,QPen(Qt.PenStyle.NoPen),QBrush(QColor(color)))
                chip.setPos(x,y);chip.setFlag(QGraphicsItem.GraphicsItemFlag.ItemIgnoresTransformations)
                chip.setAcceptedMouseButtons(Qt.MouseButton.NoButton);chip.setZValue(5)
                tag=self.scene().addSimpleText(label);tag.setBrush(QBrush(QColor('#ffffff')))
                tag.setParentItem(chip);tag.setPos(4,1);tag.setAcceptedMouseButtons(Qt.MouseButton.NoButton)
                self._overlays.append(chip)
                self._pick_chips.append((self._pick_indices[i],chip))
            if static_key is not None:self._static_selection(rows,index,pick_key)
            paint_batch();self.paint_edit()
            return
        if pick_key=='placement':
            for i,r in enumerate(rows):
                if i==index:self._selected=r
                if not show_outlines:continue
                shape=r.get('placement')
                if not shape:continue
                color='#ad6b29' if r.get('unplaced') else '#a12fbd'
                if i==index and self.mode=='edit' and self.target=='placement' and not r.get('unplaced'):
                    continue  # the draggable outline already marks this group
                if i==index and static_key is None:self._selection_ring(shape)
                edge=self._outline(shape,self._pen(color,1.5,True))
                edge.setAcceptedMouseButtons(Qt.MouseButton.NoButton);edge.setZValue(4)
                self._overlays.append(edge)
                label=str((self._pick_indices[i] if i<len(self._pick_indices) else i)+1)
                a,b,*_=geo.bounds(shape)
                chip=self.scene().addRect(0,-19,15+6*len(label),16,QPen(Qt.PenStyle.NoPen),QBrush(QColor(color)))
                chip.setPos(a,b);chip.setFlag(QGraphicsItem.GraphicsItemFlag.ItemIgnoresTransformations)
                if i==index:chip.setBrush(QBrush(QColor('#0071cf')))
                chip.setAcceptedMouseButtons(Qt.MouseButton.NoButton);chip.setZValue(7 if i==index else 6)
                tag=self.scene().addSimpleText(label);tag.setBrush(QBrush(QColor('#ffffff')))
                tag.setParentItem(chip);tag.setPos(4,-20);tag.setAcceptedMouseButtons(Qt.MouseButton.NoButton)
                self._overlays.append(chip);self._pick_chips.append((self._pick_indices[i],chip))
            if static_key is not None:self._static_selection(rows,index,pick_key)
            paint_batch();self.paint_edit()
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
        if show_outlines and self._selected:
            token=self._selected.get('whole_area')
            for _,member in groups.get(token,[(index,self._selected)]):
                self._selection_ring(member.get(pick_key,member['clear']))
        paint_batch();self.paint_edit()

    def _clear_brush_cursor(self):
        if self._brush_cursor is not None:
            self.scene().removeItem(self._brush_cursor)
            self._brush_cursor=None

    def _brush_cursor_at(self,p):
        if self.mode!='brush' or self._brush_points:
            self._clear_brush_cursor();return
        r=self.brush_width/2.
        if self._brush_cursor is None:
            self._brush_cursor=self.scene().addEllipse(-r,-r,2*r,2*r,self._pen('#207df1',1.5),QBrush(Qt.BrushStyle.NoBrush))
            self._brush_cursor.setZValue(15)
            self._brush_cursor.setAcceptedMouseButtons(Qt.MouseButton.NoButton)
        else:self._brush_cursor.setRect(-r,-r,2*r,2*r)
        self._brush_cursor.setPos(p)

    def set_live_brush_width(self,n):
        self.brush_width=int(n)
        if self._brush_cursor is not None:
            r=self.brush_width/2.
            self._brush_cursor.setRect(-r,-r,2*r,2*r)

    def leaveEvent(self,event):
        self._clear_brush_cursor()
        super().leaveEvent(event)

    def _brush_reset(self):
        if self._brush_item is not None:self.scene().removeItem(self._brush_item)
        self._brush_item=None;self._brush_path=None;self._brush_points=[]

    def _brush_extend(self,p):
        q=self._point_int(p)
        if q==self._brush_points[-1] or len(self._brush_points)>=4096:return
        self._brush_points.append(q)
        self._brush_path.lineTo(QPointF(*q))
        # Retain every actual sample, but redraw no faster than display refresh.
        now=time.monotonic()
        if now-self._brush_paint_time>=.012:
            self._brush_item.setPath(self._brush_path)
            self._brush_paint_time=now

    def _handles(self,s):
        if self.target=='placement':
            if self._selected and self._selected.get('layout_group'):return []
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
            outer=self._outline(shape,self._pen('#ffffff',6.0))
            outer.setZValue(7.5);outer.setAcceptedMouseButtons(Qt.MouseButton.NoButton)
            self._edit_items.append(outer)
            edge=self._outline(shape,self._pen('#0071cf',3.3))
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
        self._clear_brush_cursor()
        self._brush_reset()
        self._pick_start=None
        if self.mode!=mode or self.target!=target:self._static_overlay_key=None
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
        if self.reading_mode and self.reading_wheel_enabled and self._reader_wheel.handle(event,self.page_turn.emit):return
        if self._pix is None:return super().wheelEvent(event)
        self._zoom.handle_wheel(event)
        event.accept()

    def _point(self,event):
        p=self.mapToScene(event.position().toPoint())
        if self.mode=='edit' and self.target=='placement' and getattr(self,'free_placement',False):
            return p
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

    @staticmethod
    def _contains(shape,p):
        x,y,u,v=shape
        return x<=p.x()<u and y<=p.y()<v

    def mousePressEvent(self,event):
        if self.mode=='pan' or self._pix is None:
            self._pick_start=event.position().toPoint() if self._pix is not None and event.button()==Qt.MouseButton.LeftButton else None
            return super().mousePressEvent(event)
        p=self._point(event)
        button=event.button()
        if self.mode=='brush' and button==Qt.MouseButton.LeftButton:
            self._clear_brush_cursor()
            self._brush_reset()
            self._brush_press_width=self.brush_width
            self._brush_paint_time=time.monotonic()
            q=self._point_int(p);self._brush_points=[q]
            self._brush_path=QPainterPath(QPointF(*q))
            self._brush_path.lineTo(q[0]+.01,q[1]+.01)
            pen=QPen((getattr(self,'translation_brush_preview_color',None) if self.target=='translation_brush' else None) or QColor(41,126,227,145),self.brush_width,Qt.PenStyle.SolidLine,Qt.PenCapStyle.RoundCap,Qt.PenJoinStyle.RoundJoin)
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
            if (self.target=='placement' and button==Qt.MouseButton.LeftButton
                    and event.modifiers() & Qt.KeyboardModifier.AltModifier):
                candidates=sorted({self._pick_indices[i] for i,r in enumerate(self._pick_rows)
                                   if self._contains(r['placement'],p)})
                if candidates:
                    active=self._active_pick_index
                    self.overlapping_region_picked.emit(
                        candidates[(candidates.index(active)+1)%len(candidates)] if active in candidates else candidates[0])
                    event.accept();return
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
        if self.mode=='brush':
            self._brush_cursor_at(p);event.accept();return
        if self._rubber is not None:
            self._rubber.setRect(QRectF(self._start,p).normalized());return
        if self.mode=='polygon':
            self._hover=p;self.paint_edit();return
        if self._drag is not None:
            info=self._drag;ref=info['ref'];key=info['hit'];w,h=self.image_size
            if key is None and self.target=='placement' and getattr(self,'free_placement',False):
                dx,dy=round(p.x()-info['start'].x()),round(p.y()-info['start'].y())
                v=[ref[0]+dx,ref[1]+dy,ref[2]+dx,ref[3]+dy]
            elif key is None:v=geo.translate(ref,p.x()-info['start'].x(),p.y()-info['start'].y(),w,h)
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
            if self.target=='translation_brush':
                self.translation_stroke.emit(points,self._brush_press_width)
                event.accept();return
            try:shape=geo.brush_shape(points,self._brush_press_width,*self.image_size)
            except ValueError as exc:self.edit_error.emit(str(exc))
            else:self.drawn.emit(shape)
            event.accept();return
        if self.mode=='pan' and self._pick_start is not None:
            press=self._pick_start;self._pick_start=None
            super().mouseReleaseEvent(event)
            if (press-event.position().toPoint()).manhattanLength()<=5:
                p=self._point(event);hits=[]
                point=event.position()
                if event.modifiers() & Qt.KeyboardModifier.AltModifier:
                    candidates=[]
                    for i,row in enumerate(self._pick_rows):
                        shape=row.get(self._pick_key,row['clear'])
                        if QPolygonF([QPointF(x,y) for x,y in geo.vertices(shape)]).containsPoint(p,Qt.FillRule.OddEvenFill):
                            candidates.append(self._pick_indices[i])
                    candidates=sorted(set(candidates))
                    if candidates:
                        i=(candidates.index(self._active_pick_index)+1)%len(candidates) if self._active_pick_index in candidates else 0
                        self.overlapping_region_picked.emit(candidates[i])
                        return
                for idx,badge in sorted(self._pick_chips,key=lambda entry: entry[1].zValue(),reverse=True):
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
        if event.modifiers()==Qt.KeyboardModifier.NoModifier and event.key() in (Qt.Key.Key_PageUp,Qt.Key.Key_PageDown):
            self.page_turn.emit(-1 if event.key()==Qt.Key.Key_PageUp else 1)
            event.accept()
            return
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
            ref=self._selected[self.target]
            if self.target=='placement' and getattr(self,'free_placement',False):
                out=[ref[0]+x*m,ref[1]+y*m,ref[2]+x*m,ref[3]+y*m]
            else:out=geo.translate(ref,x*m,y*m,*self.image_size)
            self.geometry_changed.emit(self.target,out)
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
        self._queued_workspace=None
        self._saved_page_cursor=None
        self._edits_loading=False
        self._draw_kind=None
        self._scope_extension_target=None
        self._clean_repair_session=None
        self._task=None
        self._mode=''
        self._ok=0
        self._failed=0
        self._clean_batch=False
        self._clean_batch_issues=[]
        self._batch_direct_run=None
        self._last_direct_batch_report=None
        self._guide_batch=False
        self._guide_batch_skipped=0
        self._guide_replaced=0
        self._hidden_error=False
        self._build()
        self.setAcceptDrops(True)
        # Esc must exit brush painting even when focus is on a slider,
        # spin box or button (canvas-only key handling missed those).
        self._brush_escape=QShortcut(QKeySequence(Qt.Key.Key_Escape),self)
        self._brush_escape.setContext(Qt.ShortcutContext.WidgetWithChildrenShortcut)
        self._brush_escape.activated.connect(self._escape_brush)

    def _button(self,name,fn,row,style=''):
        b=QPushButton(name,self)
        if style:b.setObjectName(style)
        b.clicked.connect(fn)
        row.addWidget(b)
        return b

    @staticmethod
    def _menu(parent):
        menu=QMenu(parent)
        menu.setObjectName('roundtripMenu')
        return menu

    @staticmethod
    def _combo(parent=None,*,style_context=None):
        # The studio window is uniformly scaled through a graphics proxy.
        # A stock QComboBox popup in that hierarchy can be dismissed during
        # unrelated layout/focus events (especially with Qt/macOS). Reuse
        # the application's independently positioned top-level menu.
        combo=StableComboBox(parent) if style_context is None else _RepairStyleCombo(style_context,parent)
        combo.setObjectName('roundtripCombo')
        return combo

    def _build(self):
        root=QVBoxLayout(self)
        root.setContentsMargins(0,0,0,0);root.setSpacing(0)
        self.title=QLabel('提取与回贴',self);self.title.setObjectName('sectionTitle');self.title.setMinimumHeight(24)
        self.tools_btn=QPushButton('批量处理与高级设置 ▾',self);self.tools_btn.setCheckable(True)
        self.tools_btn.setObjectName('pageNav')

        actions=QFrame();actions.setObjectName('card')
        opts=QVBoxLayout(actions);opts.setContentsMargins(9,9,9,9);opts.setSpacing(7)
        details=QFrame();self.more_actions=details
        more_opts=QVBoxLayout(details);more_opts.setContentsMargins(0,0,0,0);more_opts.setSpacing(4)
        setup=QHBoxLayout();more_opts.addLayout(setup)
        setup_files=QHBoxLayout();more_opts.addLayout(setup_files)
        extra_review=QHBoxLayout()
        self.tools_btn.toggled.connect(details.setVisible)
        self.tools_btn.toggled.connect(lambda opened:self._refresh_batch_counts() if opened else None)
        self.tools_btn.toggled.connect(lambda opened:self.tools_btn.setText(
            '收起批量与高级设置 ▴' if opened else '批量处理与高级设置 ▾'))
        self.new_workspace_btn=self._button('新建项目',self.new_workspace,setup,'softPrimary')
        self.output_btn=self.new_workspace_btn
        self.model_btn=self._button('更换本机模型',lambda:None,setup)
        model_menu=self._menu(self.model_btn)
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
        self.import_project_btn=self._button('打开已配准工程',self.pick_paired_project,setup_files)
        self.leave_project_btn=self._button('返回回传图',self.detach_project_pairs,setup_files)
        self.setup_label=QPushButton('工作区目录')
        self.setup_label.setObjectName('compactAction')
        self.setup_label.setMaximumWidth(215)
        self.setup_label.clicked.connect(self.open_workspace_directory)
        setup_files.addWidget(self.setup_label,1)
        setup.addStretch(1)
        model_row=QHBoxLayout();more_opts.addLayout(model_row);self.model_row=model_row
        self.model_label=QLabel('');self.model_label.setWordWrap(True);model_row.addWidget(self.model_label,1);self.model_status()
        self.sfx_checkbox=QCheckBox('检测并导出拟声词')
        self.sfx_checkbox.setObjectName('roundtripIncludeSfx')
        self.sfx_checkbox.setChecked(self.settings.value('includeSfx',True,type=bool))
        self.sfx_checkbox.setAccessibleDescription('Koharu 拟声词检查。关闭后后续检测跳过拟声词；提取与回贴也不会导出拟声词。')
        self.sfx_checkbox.toggled.connect(self._sfx_toggled)
        self.model_home_btn=self._button('没有模型？',self.open_model_download,model_row)
        model_row.addWidget(self.sfx_checkbox)
        clean_options=QHBoxLayout();more_opts.addLayout(clean_options)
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

        pipeline=QVBoxLayout();pipeline.setSpacing(7);opts.addLayout(pipeline)
        self.detect_clean_checkbox=QCheckBox('检测后同时清底')
        self.detect_clean_checkbox.setObjectName('roundtripDetectAndClean')
        self.detect_clean_checkbox.setChecked(False)
        self.detect_clean_checkbox.setAccessibleDescription('默认关闭。开启后本次窗口中的单页、批量检测均生成清底；关闭后只检测框。')
        self.detect_clean_checkbox.toggled.connect(self._detect_clean_changed)
        single_row=QHBoxLayout();self.single_flow=single_row;pipeline.addLayout(single_row)
        single_title=QLabel('当前页 · 按顺序操作');single_title.setObjectName('roundtripSection');pipeline.insertWidget(0,single_title)
        self.detect_btn=self._button('检测文字',self.start_detect,single_row,'roundtripStepAction')
        self.export_btn=self._button('导出透明图',self.export_current,single_row,'roundtripStepAction')
        self.single_return_btn=self._button('导入译图',self.pick_one_return,single_row,'roundtripStepAction')
        self.compose_btn=self._button('合成当前页',self.start_compose_current,single_row,'roundtripStepAction')
        self.sfx_host=QWidget();self.sfx_row=QHBoxLayout(self.sfx_host)
        self.sfx_row.setContentsMargins(0,0,0,0);self.sfx_row.addStretch(1)
        pipeline.addWidget(self.sfx_host);self.sfx_host.hide()
        quick_primary=QVBoxLayout();pipeline.addLayout(quick_primary)
        self.auto_compose_btn=self._button('一键回贴',self.start_auto_compose,quick_primary,'primary')
        self.auto_compose_btn.setMinimumHeight(40)
        self.batch_direct_finish_btn=self._button('一键直接回贴全部页',self.start_batch_direct_finish,quick_primary,'softPrimary')
        self.batch_direct_finish_btn.setMinimumHeight(34)
        self.pair_preview_btn=self._button('LaMa 一键预览',lambda:self.start_paired_quick(),quick_primary,'softPrimary')
        self.pair_mask_preview_btn=self._button('智能 Direct 一键直贴',self.start_paired_mask_preview,quick_primary,'primary')
        self.pair_legacy_direct_btn=self._button('传统局部蒙版直贴（不清底）',self.start_paired_legacy_mask_preview,quick_primary,'softPrimary')
        self.pair_mask_preview_btn.setMinimumHeight(36)
        self.pair_pixel_direct_btn=self._button('原像素保真 Direct 一键直贴',self.start_paired_pixel_faithful,quick_primary,'softPrimary')
        self.pair_pixel_direct_btn.setToolTip('可选 R43：直接贴实际汉化像素，已核验旧字清底仅留在未覆盖处。白底可靠漏贴/切边时才补贴。默认智能 Direct 不变。')
        self.pair_mr_direct_btn=self._button('MR 兼容原像素直覆',self.start_paired_mr_direct,quick_primary,'softPrimary')
        self.pair_mr_direct_btn.setToolTip('整页独立 MR 完整替换：复用本机 Koharu，二值蒙版直覆对齐汉化像素。不用旧 Direct、旧字层或 LaMa，也不下载 Koharu。手动框和6px请切回其他模式。')
        self.pair_lama_layer_btn=self._button('LaMa 清底＋独立字层',self.start_paired_lama_layer,quick_primary,'primary')
        self.pair_lama_layer_btn.setMinimumHeight(36)
        self.pair_lama_layer_btn.setToolTip('真实 LaMa 仅修复日文原字蒙版，再回贴独立字形透明层。不会拷贝译图底色；另存清底图、透明字层与结果。仅支持可靠黑字/白边区域，其他留待复核。')
        self.pair_mask_preview_btn.setToolTip('白底气泡与文本框按传统 Direct 原样处理；开放/深色文字经过真实 LaMa 日文清底与独立字层，无法确认的区域保留原文。')
        self.pair_legacy_direct_btn.setToolTip('传统 Direct：验证同页后局部蒙版直接复制，不运行 LaMa；保留原先行为。')
        self.pair_mask_selected=QCheckBox('直贴／独立字层仅处理已勾选框')
        self.pair_mask_selected.setToolTip('默认处理自动检测的全部有效框，并跳过标记无需替换的框。启用后，只预览已勾选的区域；其他区域保持原图。')
        quick_primary.addWidget(self.pair_mask_selected)
        self.pair_mask_selected.toggled.connect(self.configure_buttons)
        self.pair_mask_high_contrast=QCheckBox('深浅交界框统一白字（可选）')
        self.pair_mask_high_contrast.setToolTip('默认不勾选，保留原黑字白描边。勾选后仅在可靠的黑／白底色差异且完整译字蒙版已核验时，将整组文字统一为白字黑边；颜色或背景证据不足仍沿用原样。')
        quick_primary.addWidget(self.pair_mask_high_contrast)
        self.pair_mask_high_contrast.toggled.connect(self.configure_buttons)
        self.pair_mask_strong_face=QCheckBox('复杂字使用旧 R40 实黑强化（可选）')
        self.pair_mask_strong_face.setChecked(False)
        self.pair_mask_strong_face.setToolTip('默认 R42 恢复真实漏笔与适度对比；勾选恢复 R40 实黑字芯。仅影响智能 Direct 的复杂区域，不改变白底、LaMa 清底和逐框白边。')
        quick_primary.addWidget(self.pair_mask_strong_face)
        self.pair_mask_strong_face.toggled.connect(self.configure_buttons)
        self.pair_mask_legacy_gray=QCheckBox('复杂字使用旧 R41 原灰阶（可选）')
        self.pair_mask_legacy_gray.setChecked(False)
        self.pair_mask_legacy_gray.setToolTip('两项均不选为 R42：依据实际汉化字形恢复旧版漏笔，不填真实孔洞，不影响白底及白边设置。')
        quick_primary.addWidget(self.pair_mask_legacy_gray)
        self.pair_mask_strong_face.toggled.connect(lambda checked: self.pair_mask_legacy_gray.setChecked(False) if checked else None)
        self.pair_mask_legacy_gray.toggled.connect(lambda checked: self.pair_mask_strong_face.setChecked(False) if checked else None)
        self.pair_mask_legacy_gray.toggled.connect(self.configure_buttons)
        # Keep the main paired actions in view and fold the variants away.
        quick_primary.removeWidget(self.pair_lama_layer_btn)
        quick_primary.insertWidget(quick_primary.indexOf(self.pair_mask_preview_btn)+1,self.pair_lama_layer_btn)
        self.pair_more_btn=self._button('更多替换方式 ▾',lambda:None,quick_primary,'pageNav')
        self.pair_more_btn.setCheckable(True)
        quick_primary.removeWidget(self.pair_more_btn)
        quick_primary.insertWidget(quick_primary.indexOf(self.pair_lama_layer_btn)+1,self.pair_more_btn)
        self.pair_more_panel=QWidget()
        more_pairs=QVBoxLayout(self.pair_more_panel);more_pairs.setContentsMargins(0,0,0,0);more_pairs.setSpacing(4)
        for w in (self.pair_legacy_direct_btn,self.pair_pixel_direct_btn,self.pair_mr_direct_btn,self.pair_mask_selected,
                  self.pair_mask_high_contrast,self.pair_mask_strong_face,self.pair_mask_legacy_gray):
            quick_primary.removeWidget(w);more_pairs.addWidget(w)
            w.setSizePolicy(QSizePolicy.Policy.Ignored,QSizePolicy.Policy.Fixed)
        quick_primary.addWidget(self.pair_more_panel);self.pair_more_panel.hide()
        self.pair_more_btn.toggled.connect(self.pair_more_panel.setVisible)
        self.pair_more_btn.toggled.connect(self.configure_buttons)
        self.pair_more_btn.toggled.connect(lambda on:QTimer.singleShot(0,lambda:self._actions_scroll.ensureWidgetVisible(self.pair_mask_selected,0,8)) if on else None)
        for w in (self.pair_preview_btn,self.pair_mask_preview_btn,self.pair_lama_layer_btn):
            w.setSizePolicy(QSizePolicy.Policy.Ignored,QSizePolicy.Policy.Fixed)
        self.batch_direct_finish_btn.setAccessibleDescription('处理整个工作区所有已具备直接回贴条件的页面，包括已有成品。每页按自己的配准、清底、样式和排除框更新直接成品；不改原图或已审核的普通成品。')
        self.batch_direct_finish_btn.setToolTip('全部页（含已回贴页）依次直接回贴，更新同名直接成品。保留每页的排除框、清底、字形设置和已保存的移动缩放。缺少输入的页面跳过；失败不拦住其它页。')
        quick_row=QHBoxLayout();quick_row.setSpacing(5);pipeline.addLayout(quick_row)
        self.guide_export_btn=self._button('白底导出',lambda:None,quick_row,'softPrimary')
        guide_menu=self._menu(self.guide_export_btn)
        self.guide_export_action=guide_menu.addAction('直接导出白底图',self.export_translation_guide)
        self.guide_select_action=guide_menu.addAction('自选角标后导出…',self.export_selected_guide)
        self.guide_batch_action=guide_menu.addAction('批量导出待处理页白底图',self.export_translation_guides_batch)
        self.guide_all_action=guide_menu.addAction('批量导出全部白底图（覆盖同名）',self.refresh_all_translation_guides)
        self.guide_open_action=guide_menu.addAction('打开白底图目录',self.open_translation_guides)
        self.guide_export_btn.setMenu(guide_menu)
        guide_menu.aboutToShow.connect(self._refresh_batch_counts)
        self.direct_row=QWidget()
        direct_flow=QHBoxLayout(self.direct_row);direct_flow.setContentsMargins(0,0,0,0)
        self.direct_unchecked=QCheckBox('一键回贴时跳过逐框检查')
        self.direct_unchecked.setAccessibleDescription('启用后，一键回贴将跳过逐框确认；单独的「直接回贴」按钮始终执行此模式。')
        self.direct_unchecked.setChecked(True)
        self.direct_unchecked.toggled.connect(self._toggle_direct_unchecked)
        direct_flow.addWidget(self.direct_unchecked);self.direct_unchecked.hide()  # direct paste only
        self.restore_excluded_original=QCheckBox('未勾选框恢复原日文（本页）')
        self.restore_excluded_original.setAccessibleDescription('直接回贴时启用：取消勾选的框恢复对应原图区域；再次勾选恢复译字。关闭保留原直接回贴行为。不修改原图或清底图。')
        self.restore_excluded_original.setToolTip(self.restore_excluded_original.accessibleDescription())
        self.restore_excluded_original.toggled.connect(self._toggle_restore_excluded_original)
        self.direct_finish_btn=self._button('直接回贴',self.start_direct_finish,direct_flow,'primary')
        self.direct_finish_btn.setAccessibleDescription('回贴当前页勾选的译字区域，跳过逐框检查，成品另存。')
        self.direct_pick_btn=self._button('在图上勾选回贴框',self.open_direct_selection,direct_flow,'softPrimary')
        self.direct_hint=QLabel('先导入并配准白底译图')
        self.direct_hint.setObjectName('hint')
        direct_flow.addWidget(self.direct_hint);direct_flow.addStretch(1)
        pipeline.addWidget(self.detect_clean_checkbox)
        preclean=QHBoxLayout()
        self.manual_clean_btn=self._button('单独生成清底',self.start_page_clean,preclean,'softPrimary')
        self.manual_clean_btn.setAccessibleDescription('只生成当前页清底，不重新检测，也不需要译图。')
        pipeline.addLayout(preclean)
        pipeline.addWidget(self.direct_row)
        pipeline.addWidget(self.restore_excluded_original)
        batch_row=QHBoxLayout();more_opts.addLayout(batch_row)
        batch_title=QLabel('批量');batch_title.setObjectName('hint');batch_row.addWidget(batch_title)
        self.batch_detect_btn=self._button('检测队列',self.start_detect_batch,batch_row)
        self.batch_clean_btn=self._button('清底已检测页',self.start_batch_clean,batch_row)
        self.batch_export_btn=self._button('导出已检测页',self.export_batch,batch_row)
        self.return_btn=self._button('批量导入',lambda:None,quick_row,'softPrimary')
        return_menu=self._menu(self.return_btn)
        self.return_files_action=return_menu.addAction('选择多个译图文件…',self.pick_returns)
        self.return_folder_action=return_menu.addAction('选择译图文件夹…',lambda:self.pick_returns(folder=True))
        self.return_manifest_action=return_menu.addAction('按译图对应清单（JSON）导入…',self.pick_return_manifest)
        self.return_btn.setMenu(return_menu)
        self.batch_compose_btn=self._button('合成已审核页',self.start_compose_batch,batch_row);self.batch_compose_btn.hide()  # direct paste only
        self.batch_direct_pending_btn=self._button('只直接回贴待处理页',lambda:self.start_batch_direct_finish(pending_only=True),batch_row,'softPrimary')
        self.batch_direct_pending_btn.setAccessibleDescription('跳过已有且记录与当前设置一致的直接成品，仅回贴未完成或设置变化的白底译图页；上方全部回贴按钮仍会更新全部可用页。')
        self.batch_direct_pending_btn.setToolTip(self.batch_direct_pending_btn.accessibleDescription())
        self.prepare_batch_btn=self._button('准备待配页',lambda:self.prepare_pairs(batch=True),batch_row)
        batch_row.addStretch(1)
        support_row=QHBoxLayout();more_opts.addLayout(support_row);more_opts.addLayout(extra_review)
        self.open_btn=self._button('打开成品目录',self.open_result,support_row)
        self.ink_btn=self._button('提取字层',self.start_ink_preview,support_row,'softPrimary')
        self.open_ink_btn=self._button('打开字层目录',self.open_ink_directory,support_row)
        self.next_ink_btn=self._button('下一字层待查',self.next_ink_review,support_row)
        self.ink_btn.setAccessibleDescription('用已配准的整图提取透明字层。只记录预览，不勾选、不清字、不覆盖成品。')
        self.save_btn=self._button('保存复核',self.save_review_state,extra_review)
        self.next_review_btn=self._button('下一待审框',self.next_review,extra_review)
        self.no_paste_btn=self._button('标记无需替换',self.toggle_no_paste,extra_review)
        self.whole_area_btn=self._button('整区替换',self.toggle_whole_area,extra_review,'softPrimary')
        self._area_proposal=()
        support_row.addStretch(1);extra_review.addStretch(1)
        self.clean_bar=QWidget();clean_row=_RepairFlowLayout(self.clean_bar)
        clean_row.setContentsMargins(0,0,0,0)
        self.import_clean_btn=self._button('导入清底图',lambda:None,clean_row,'softPrimary')
        self.import_clean_btn.setAccessibleDescription('手动导入外部同尺寸清底图。不调用 Koharu，不是译图入口。')
        clean_import=self._menu(self.import_clean_btn)
        clean_import.addAction('当前页 · 选择一张…',self.choose_clean_plate)
        clean_import.addAction('批量 · 选择多个文件…',self.choose_clean_plates)
        clean_import.addAction('批量 · 选择文件夹…',lambda:self.choose_clean_plates(folder=True))
        self.import_clean_btn.setMenu(clean_import)
        self.clear_imported_clean_btn=self._button('取消使用导入底图',self.clear_clean_plate,clean_row)
        self.clean_prepare_btn=self._button('预览清底',self.start_clean_preview,clean_row,'softPrimary')
        self.clean_selected=QCheckBox('仅勾选框')
        self.clean_selected.setAccessibleDescription('勾选后，只清底和回贴右侧勾选通过的区域。')
        self.clean_selected.toggled.connect(self.configure_buttons)
        clean_row.addWidget(self.clean_selected)
        self.quick_clean_btn=self._button('清底笔刷',self.start_quick_clean,clean_row,'softPrimary')
        self.clean_brush_width=QSpinBox()
        self.clean_brush_width.setRange(6,160)
        self.clean_brush_width.setPrefix('清底大小 ');self.clean_brush_width.setSuffix(' px')
        self.clean_brush_width.setKeyboardTracking(False)
        self.clean_brush_width.setAccessibleName('清底笔刷大小')
        self.clean_brush_slider=QSlider(Qt.Orientation.Horizontal)
        self.clean_brush_slider.setRange(6,160)
        self.clean_brush_slider.setMinimumWidth(90)
        self.clean_brush_slider.setAccessibleName('清底笔刷大小滑块')
        try:clean_width=max(6,min(160,int(self.settings.value('cleanBrushWidth',16))))
        except (TypeError,ValueError):clean_width=16
        self.clean_brush_width.setValue(clean_width);self.clean_brush_slider.setValue(clean_width)
        self.clean_brush_width.valueChanged.connect(self.clean_brush_slider.setValue)
        self.clean_brush_slider.valueChanged.connect(self.clean_brush_width.setValue)
        self.clean_brush_width.valueChanged.connect(self._clean_brush_width_changed)
        clean_row.addWidget(self.clean_brush_width);clean_row.addWidget(self.clean_brush_slider)
        self.quick_clean_btn.setToolTip('自适应清底：核验纯色/渐变；复杂底纹优先 LaMa 宽上下文，缺少模型时仅修复已核验重复纹理。涂抹范围外不变。')
        self.clean_repair_btn=self._button('修补清底 ▾',lambda:None,clean_row)
        clean_menu=self._menu(self.clean_repair_btn)
        clean_menu.addAction('LaMa 修补 · 笔刷',lambda:self.start_clean_draw('lama','brush'))
        clean_menu.addAction('LaMa 修补 · 矩形',lambda:self.start_clean_draw('lama','rectangle'))
        clean_menu.addAction('LaMa 修补 · 多边形',lambda:self.start_clean_draw('lama','polygon'))
        clean_menu.addAction('渐变补底 · 笔刷',lambda:self.start_clean_draw('paper','brush'))
        clean_menu.addAction('渐变补底 · 矩形',lambda:self.start_clean_draw('paper','rectangle'))
        clean_menu.addAction('渐变补底 · 多边形',lambda:self.start_clean_draw('paper','polygon'))
        clean_menu.addAction('纯色填充 · 矩形',lambda:self.start_clean_draw('solid','rectangle'))
        clean_menu.addAction('纯色涂抹 · 笔刷',lambda:self.start_clean_draw('solid','brush'))
        clean_menu.addAction('拟声字白背衬清残字 · 笔刷',lambda:self.start_clean_draw('backing','brush'))
        clean_menu.addAction('恢复原像素 · 笔刷',lambda:self.start_clean_draw('restore_original','brush'))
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
        self.clean_move_btn=QPushButton('移动／缩放译字…',self);self.clean_move_btn.setObjectName('softPrimary')
        self.clean_move_btn.clicked.connect(self.move_clean_ink)
        self.clean_move_btn.setAccessibleDescription('预览并拖动或等比缩放所选译字；不动气泡线、取字框或清字框。')
        self.clean_finish_btn=self._button('确认清底并回贴',self.start_clean_finish,clean_row,'primary')
        self.clean_repair_done=self._button('确认修复',self.confirm_clean_repair,clean_row,'primary')
        self.clean_repair_done.hide()
        self.clean_repair_expand=QCheckBox('扩展修补范围')
        self.clean_repair_expand.toggled.connect(self.toggle_clean_expand)
        self.clean_repair_expand.hide()
        clean_row.addWidget(self.clean_repair_expand)
        self.clean_repair_label=QLabel('');self.clean_repair_label.setWordWrap(True);self.clean_repair_label.setObjectName('hint');clean_row.addWidget(self.clean_repair_label);self.clean_repair_label.hide()
        self.flow_hint=QLabel('导入原图后，按“检测 → 导出 → 配准 → 复核 → 合成”操作。')
        self.flow_hint.setObjectName('roundtripFlowHint');self.flow_hint.setWordWrap(True);opts.addWidget(self.flow_hint)
        opts.addWidget(details);details.hide()
        split=QSplitter(Qt.Orientation.Horizontal);self.main_split=split;root.addWidget(split,1)
        split.setChildrenCollapsible(False)
        page_rail=QFrame();page_rail.setObjectName('card')
        rail=QVBoxLayout(page_rail);rail.setContentsMargins(6,5,6,5)
        page_rail.setMinimumWidth(218);page_rail.setMaximumWidth(290)
        self.page_rail_title=QLabel('页面 · 0');self.page_rail_title.setObjectName('hint');rail.addWidget(self.page_rail_title)
        self.book=QListWidget();self.book.setMinimumWidth(116)
        self.book.setUniformItemSizes(True)
        self.book.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.queue_filter=RoundtripQueueFilter(self.book,lambda:self.pages,parent=page_rail)
        rail.addWidget(self.queue_filter)
        self.next_pending_page_btn=self._button('下一待处理页',self.next_pending_page,rail,'softPrimary')
        self.next_pending_page_btn.setAccessibleDescription('在当前文件名和阶段筛选中跳转至下一个未完成或异常页面；到末尾循环，不改变原队列页码。')
        self.next_pending_page_btn.setToolTip(self.next_pending_page_btn.accessibleDescription())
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
        self.view=self._combo(middle)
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
        # A compact, always-visible reading header. Use the actual queue
        # ordinal, not the source filename or the currently visible filter.
        self.reader_header=QFrame();self.reader_header.setObjectName('roundtripNavigation')
        header=QHBoxLayout(self.reader_header);header.setContentsMargins(6,4,6,4);header.setSpacing(6)
        self._reader_header_layout=header
        header.addStretch(1)
        label=QLabel('页码');label.setObjectName('hint');header.addWidget(label)
        self.reader_page_number=PageNumberControl()
        self.reader_page_number.setObjectName('pageCounter')
        self.reader_page_number.setFixedWidth(135)
        self.reader_page_number.setAccessibleName('阅读页码（当前页／总页数）')
        self.reader_page_number.setAccessibleDescription('输入队列页码，按回车或点击跳转。页码包含未回贴页面。')
        self.reader_page_number.pageRequested.connect(self._jump_reader_page)
        header.addWidget(self.reader_page_number)
        self.reader_jump_btn=self._button('跳转',self.reader_page_number._request_page,header,'pageNav')
        self.reader_jump_btn.setMinimumWidth(58)
        self.reader_jump_btn.setAccessibleDescription('跳转到页码输入框指定的页面。')
        self.reader_name_jump_btn=self._button('按文件名…',self.jump_page,header,'pageNav')
        self.reader_name_jump_btn.setMinimumWidth(94)
        self.reader_name_jump_btn.setAccessibleDescription('按完整原图文件名或队列页码定位。')
        from PySide6.QtCore import QSettings as _ReaderSettings
        _wheel_on=_ReaderSettings('Folirina','Reader').value('wheel_paging',True,type=bool)
        self.reader_wheel_btn=QPushButton('滚轮翻页',self.reader_header)
        self.reader_wheel_btn.setObjectName('pageNav')
        self.reader_wheel_btn.setCheckable(True)
        self.reader_wheel_btn.setChecked(bool(_wheel_on))
        self.reader_wheel_btn.setMinimumWidth(78)
        self.reader_wheel_btn.setToolTip('开启：鼠标滚轮翻页；关闭：鼠标滚轮改为缩放画面。')
        self.reader_wheel_btn.setAccessibleName('阅读模式鼠标滚轮翻页开关')
        def _toggle_reader_wheel(checked):
            if hasattr(self,'canvas'):
                self.canvas.reading_wheel_enabled=bool(checked)
            self.reader_wheel_btn.setText('滚轮翻页' if checked else '滚轮缩放')
            _ReaderSettings('Folirina','Reader').setValue('wheel_paging',bool(checked))
        self.reader_wheel_btn.setText('滚轮翻页' if _wheel_on else '滚轮缩放')
        self.reader_wheel_btn.toggled.connect(_toggle_reader_wheel)
        header.addWidget(self.reader_wheel_btn)
        header.addStretch(1)
        self._reader_cursor_state=None
        self.reader_header.hide();m.addWidget(self.reader_header)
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
        self._reader_nav_layout=viewport_row
        self._live_ink=None;self._live_history=[];self._live_undo_pending=False
        self._finish_live_after_save=False
        self._live_initial_key=None
        self._live_debounce=QTimer(self);self._live_debounce.setSingleShot(True)
        self._live_debounce.setInterval(220);self._live_debounce.timeout.connect(self.apply_live_ink)
        self.live_bar=QFrame();self.live_bar.setObjectName('card')
        layout_bar=QVBoxLayout(self.live_bar);layout_bar.setContentsMargins(8,5,8,5)
        live_controls=_RepairFlowLayout();layout_bar.addLayout(live_controls)
        self.live_x=QSpinBox();self.live_y=QSpinBox();self.live_scale=QSpinBox()
        for spin,label,low,high,unit in [(self.live_x,'横移 ', -1024,1024,' px'),
                                        (self.live_y,'纵移 ', -1024,1024,' px'),
                                        (self.live_scale,'大小 ',50,160,' %')]:
            spin.setPrefix(label);spin.setRange(low,high);spin.setSuffix(unit)
            spin.setKeyboardTracking(False);spin.setMinimumWidth(105);spin.setMinimumHeight(32)
            spin.valueChanged.connect(self.queue_live_ink);live_controls.addWidget(spin)
        self.live_scale.setValue(100);self.live_scale.setSingleStep(5)
        live_controls=_RepairFlowLayout();layout_bar.addLayout(live_controls)
        self.live_zoom_btn=self._button('放大看选区',self.focus_live_ink,live_controls)
        self.live_page_btn=self._button('看整页',lambda:self.canvas.fit('window'),live_controls)
        self.live_undo_btn=self._button('撤销调整',self.undo_live_ink,live_controls)
        self.live_reset_btn=self._button('恢复原位',lambda:self._set_live_controls(0,0,100,True),live_controls)
        self.live_done_btn=self._button('结束调整',self.finish_live_ink,live_controls,'primary')
        self.live_status=QLabel('拖紫框移动，拖四角等比缩放。松手自动应用。')
        self.live_status.setWordWrap(True);layout_bar.addWidget(self.live_status)
        self.live_bar.hide()
        self.canvas.region_picked.connect(self.canvas_pick_region)
        self.canvas.overlapping_region_picked.connect(self.pick_overlapping_region)
        self.canvas.placement_edit_requested.connect(self.open_layout_at_row)
        self.canvas.brush_width=self.brush_width.value()
        self.brush_width.valueChanged.connect(lambda n:self.canvas.set_live_brush_width(n) if self._draw_kind not in ('translation_brush','cleanfix') else None)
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
        # Separate by the layer being edited. Controls remain the same objects,
        # with their original connections, state, and independent undo semantics.
        repair_nav=QGridLayout();repair_nav.setSpacing(4)
        ct.addLayout(repair_nav)
        self.repair_stack=QStackedWidget();ct.addWidget(self.repair_stack,1)
        self.repair_sections={};self.repair_section_buttons={}
        self.repair_section_group=QButtonGroup(self);self.repair_section_group.setExclusive(True)
        repair_specs=(
            ('glyph','字形',0,0,2,'填充、白边与字色；作用于选中的译字图层。'),
            ('placement','位置',0,2,2,'移动、缩放和调整取字范围。'),
            ('clean','清底',0,4,2,'修复底图，不修改译字。'),
            ('translation','译图笔刷',1,0,3,'擦除或上色译图；白色代表透明擦除。'),
            ('result','成品修整',1,3,3,'直接修整结果像素，或恢复初次回贴。'))
        for key,title,r,c,span,description in repair_specs:
            button=QPushButton(title);button.setObjectName('segmented');button.setCheckable(True)
            button.setAccessibleDescription(description);button.setToolTip(description)
            button.setSizePolicy(QSizePolicy.Policy.Expanding,QSizePolicy.Policy.Fixed)
            self.repair_section_group.addButton(button)
            button.clicked.connect(lambda checked=False,k=key:self._show_repair_section(k))
            repair_nav.addWidget(button,r,c,1,span)
            self.repair_section_buttons[key]=button
            scroll=QScrollArea();scroll.setFrameShape(QFrame.Shape.NoFrame)
            scroll.setWidgetResizable(True)
            scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)
            content=QWidget();layout=QVBoxLayout(content)
            layout.setContentsMargins(2,3,2,3);layout.setSpacing(6)
            title_label=QLabel(title);title_label.setObjectName('roundtripSection')
            layout.addWidget(title_label)
            detail=QLabel(description);detail.setObjectName('hint');detail.setWordWrap(True)
            layout.addWidget(detail)
            scroll.setWidget(content);self.repair_stack.addWidget(scroll)
            self.repair_sections[key]=(scroll,layout)
        for i in range(6):repair_nav.setColumnStretch(i,1)
        def section_heading(layout,title):
            label=QLabel(title);label.setObjectName('roundtripSection');layout.addWidget(label)
        clean_layout=self.repair_sections['clean'][1]
        clean_layout.addWidget(self.clean_bar)
        placement_layout=self.repair_sections['placement'][1]
        section_heading(placement_layout,'移动与缩放')
        # A single move button serves both the original placement panel and
        # keyboard/double-click compatibility; do not duplicate it on the
        # left canvas toolbar.
        placement_layout.addWidget(self.clean_move_btn)
        placement_layout.addWidget(self.live_bar)
        rt=self.repair_sections['result'][1]
        section_heading(rt,'恢复与撤销')
        first_paste_row=_RepairFlowLayout()
        self.restore_first_paste_btn=self._button('恢复初次回贴…',self.restore_first_paste,first_paste_row,'softPrimary')
        self.restore_first_paste_btn.setAccessibleDescription('恢复当前页首次直接回贴的译字样式与位置，并备份当前成品；原图、回传、导入清底和原检测导出不变。旧项目没有首次快照时按原导出重建。')
        self.undo_first_paste_btn=self._button('撤销恢复',self.undo_first_paste,first_paste_row)
        self.undo_first_paste_btn.setAccessibleDescription('撤销本页上一次恢复初次回贴；若此后又有修改则拒绝覆盖。')
        rt.addLayout(first_paste_row)
        rt=self.repair_sections['translation'][1]
        section_heading(rt,'笔刷工具')
        translated_tools=_RepairFlowLayout()
        self.translation_erase_btn=self._button('译图橡皮擦',lambda:self.start_translation_brush('erase'),translated_tools)
        self.translation_erase_btn.setAccessibleDescription('涂掉译图中任意文字，既可去除框内字也可去除框外多余字。不会清理原图。')
        self.translation_paint_btn=self._button('译图纯色笔',lambda:self.start_translation_brush('solid'),translated_tools)
        self.translation_paint_btn.setAccessibleDescription('直接使用上次选择颜色涂抹译图。纯白色等同橡皮擦（透明，不覆盖清底图）；其他颜色是不透明译图墨色。')
        rt.addLayout(translated_tools)
        self._build_brush_preferences(rt,result=False)
        translated_apply=_RepairFlowLayout()
        self.translation_undo_btn=self._button('撤销译图笔刷',self.undo_translation_brush,translated_apply)
        self.translation_apply_btn=self._button('应用译图笔刷',self.apply_translation_brush,translated_apply,'softPrimary')
        self.translation_exit_btn=self._button('退出译图笔刷',self.exit_translation_brush,translated_apply)
        self.translation_exit_btn.setToolTip('结束涂抹，恢复普通选择/平移（Esc 也可以）。')
        rt.addLayout(translated_apply)
        self.translation_brush_hint=QLabel('导入清底图和配准译图后可用。');self.translation_brush_hint.setWordWrap(True)
        rt.addWidget(self.translation_brush_hint)
        rt=self.repair_sections['result'][1]
        section_heading(rt,'成品笔刷')
        result_brush_tools=_RepairFlowLayout()
        self.result_white_btn=self._button('结果白笔',lambda:self.start_translation_brush('white',result=True),result_brush_tools)
        self.result_paint_btn=self._button('结果纯色笔',lambda:self.start_translation_brush('solid',result=True),result_brush_tools)
        self.result_white_btn.setToolTip('在结果图上涂真正的不透明白色；原图、清底图及导入译图不变。松手即保存。')
        rt.addLayout(result_brush_tools)
        self._build_brush_preferences(rt,result=True)
        result_brush_actions=_RepairFlowLayout()
        self.result_erase_btn=self._button('擦除结果笔刷',lambda:self.start_translation_brush('erase',result=True),result_brush_actions)
        self.result_undo_btn=self._button('撤销结果笔刷',self.undo_result_brush,result_brush_actions)
        self.result_exit_btn=self._button('退出成品修整',self.exit_translation_brush,result_brush_actions,'softPrimary')
        self.result_exit_btn.setToolTip('结束涂抹，恢复普通选择/平移（Esc 也可以）。')
        self.result_erase_btn.setToolTip('只擦除手工结果笔刷，露出下方正常合成图。')
        rt.addLayout(result_brush_actions)
        self.result_brush_hint=QLabel('整图回贴后可用。白笔可覆盖成品像素；松手即保存。点「退出成品修整」或按 Esc 结束涂抹。')
        self.result_brush_hint.setWordWrap(True);rt.addWidget(self.result_brush_hint)
        rt=self.repair_sections['glyph'][1]
        section_heading(rt,'选择范围')
        batch_style_row=_RepairFlowLayout()
        self.style_multi_check=QCheckBox('多选框（批量修图）')
        self.style_multi_check.setAccessibleDescription('开启后，点击画面或区域清单选择多个独立译字框；最后点击修图按钮统一应用，不合并或同步这些框。')
        self._style_batch_ids=set();self._style_batch_draft={};self._style_batch_row=None
        self.style_multi_check.toggled.connect(self._toggle_style_batch)
        batch_style_row.addWidget(self.style_multi_check)
        self.style_multi_clear=self._button('清空多选',self._clear_style_batch,batch_style_row)
        self.style_multi_label=QLabel('单框模式');self.style_multi_label.setWordWrap(True)
        batch_style_row.addWidget(self.style_multi_label);rt.addLayout(batch_style_row)
        section_heading(rt,'常用样式')
        letter_presets=_RepairFlowLayout()
        self.white_face_preset=self._button('白芯＋细边',self.apply_white_face_preset,letter_presets)
        self.white_face_preset.setAccessibleDescription('本框改白字身，保留细色线以分隔白芯和白外边，不填背景。')
        self.full_white_preset=self._button('全白（含字孔）',self.apply_full_white_preset,letter_presets)
        self.full_white_preset.setAccessibleDescription('将字身设为白色，普通实心文字可同时填封闭字孔；已确认的描边字保留真实笔画间隙和负空间，不铺方框背景。')
        self.full_white_preset.setToolTip(self.full_white_preset.accessibleDescription())
        self.pure_black_preset=self._button('全黑译字',self.apply_pure_black_preset,letter_presets)
        self.pure_black_preset.setAccessibleDescription('将选中的完整译字改成黑色，清除旧白底和白边，保留笔画抗锯齿。')
        rt.addLayout(letter_presets)
        self.inner_edge_preset=self._button('一键完整白边',self.apply_inner_edge_preset,rt)
        self.inner_edge_preset.setAccessibleDescription('给选中译字加完整均匀白边：每根笔画内外两侧、字孔和笔画间隙都描白，圆角无毛刺不吃笔画，与自动回贴共用同一实现。宽度用下方字体白边数值（默认3px），去白边按钮可移除。')
        outline_presets=_RepairFlowLayout()
        self.thin_outline_preset=self._button('白边·细边',lambda:self.apply_outline_preset('thin'),outline_presets)
        self.thin_outline_preset.setAccessibleDescription('普通文字细白边：宽度按字号取 clamp(0.04em,2,3)px，与自动回贴普通文字同一规则。应用后可用下方字体白边数值逐像素微调，去白边可移除。')
        self.thick_outline_preset=self._button('白边·粗边',lambda:self.apply_outline_preset('thick'),outline_presets)
        self.thick_outline_preset.setAccessibleDescription('拟声/大字粗白边：宽度按字号取 clamp(0.09em,3,5)px，与自动回贴拟声字同一规则。应用后可用下方字体白边数值逐像素微调，去白边可移除。')
        self.connected_backing_preset=self._button('连片白底',self.apply_connected_backing_preset,outline_presets)
        self.connected_backing_preset.setAccessibleDescription('在每一列译字背后各铺一片单列竖立连通白色背衬：形状贴合单列轮廓、列内字间连成一片、列与列之间不连通保持透明透出底图、边缘圆润，盖住列内底图网点与线条，不是逐字描边环带也不是多列横向连片或矩形白条。自动回贴仅对空心字、源图自带外框背衬自动启用，深底实心字只加逐字白边；点此手动强制开关，膨胀量用下方字体白边数值（自动为按字号 2–4px）。再次点击关闭。')
        rt.addLayout(outline_presets)
        colored_preset=_RepairFlowLayout()
        self.contrast_ink_preset=self._button('清晰强化·贴字白边',self.apply_contrast_ink_preset,colored_preset)
        self.contrast_ink_preset.setAccessibleDescription('对当前译字层逐字自适应加粗内外白边，保留原字色、原有白芯和字孔，不填整框、不修改底图。再次点击恢复自动描边；字色与空心/填充选择仍保持。')
        self.block_ink_preset=self._button('清晰强化·连片白底',self.apply_block_ink_preset,colored_preset)
        self.block_ink_preset.setAccessibleDescription('在每一列实际译字轮廓的单列连片包络内铺不透明白底，列间保持透明不横向连片；不扩大到整框或裁剪原译字。再次点击取消。')
        self.dark_white_preset=self._button('一键变白字',self.apply_dark_white_preset,colored_preset)
        self.dark_white_preset.setAccessibleDescription('一键将本框强制改为白字身和细黑描边。自动回贴默认保留翻译图黑字，仅纯黑背景自动转白字；描边宽度可继续调整。再次点击恢复之前样式。')
        self.dark_white_preset.setToolTip(self.dark_white_preset.accessibleDescription())
        rt.addLayout(colored_preset)
        section_heading(rt,'精细参数')
        ink_appearance=_RepairFlowLayout()
        ink_appearance.addWidget(QLabel('字身填充'))
        self._pending_ink_combo=None
        self._ink_combo_timer=QTimer(self);self._ink_combo_timer.setSingleShot(True)
        self._ink_combo_timer.timeout.connect(self._commit_ink_combo)
        self.ink_fill_combo=self._combo(style_context=self._ink_combo_context)
        self.ink_fill_combo.setAccessibleDescription('仅作用于所选文字的内部：自动、空心透底、填空心字身、填普通实心字的封闭字孔。已确认描边字的真实笔画间隔与负空间不误填。')
        self.ink_fill_combo.setToolTip(self.ink_fill_combo.accessibleDescription())
        for label,key in (('自动','auto'),('空心透底','hollow'),('填空心字身','white'),('仅填封闭字孔','solid_white'),('底图挖孔透字','underlay_cutout')):
            self.ink_fill_combo.addItem(label,key)
        self.ink_fill_combo.activated.connect(self.change_ink_fill)
        ink_appearance.addWidget(self.ink_fill_combo)
        rt.addLayout(ink_appearance)
        face_tools=_RepairFlowLayout()
        face_tools.addWidget(QLabel('字身颜色'))
        self.ink_face_combo=self._combo(style_context=self._ink_combo_context)
        self.ink_face_combo.addItem('保留译图颜色','original')
        self.ink_face_combo.addItem('白字保留细色线','white_rim')
        self.ink_face_combo.addItem('纯白字身','white')
        self.ink_face_combo.setAccessibleDescription('更改当前译字笔画颜色；在自定义颜色中设置字身颜色时，也会填充空心字的内部，不影响背景。')
        self.ink_face_combo.activated.connect(self.change_ink_face)
        face_tools.addWidget(self.ink_face_combo)
        rt.addLayout(face_tools)
        outline_tools=_RepairFlowLayout()
        outline_tools.addWidget(QLabel('字体白边'))
        self.ink_outline_px=QSpinBox()
        self.ink_outline_px.setRange(-1,16)
        self.ink_outline_px.setSpecialValueText('无')
        self.ink_outline_px.setSuffix(' px')
        self.ink_outline_px.setKeyboardTracking(False)
        self.ink_outline_px.setAccessibleDescription('回贴不自动加白边：无/0 为不加白边，手动填 1–16 为原图像素白边宽度。')
        self.ink_outline_px.valueChanged.connect(self.change_ink_outline)
        outline_tools.addWidget(self.ink_outline_px)
        self.apply_ink_style_btn=self._button('应用本框字形',self.apply_current_ink_appearance,outline_tools)
        rt.addLayout(outline_tools)
        remove_style=_RepairFlowLayout()
        self.remove_ink_fill_btn=self._button('去填充',self.remove_ink_fill,remove_style)
        self.remove_ink_fill_btn.setAccessibleDescription('仅让选中字层的填充恢复透明；不关白边，不改底图。')
        self.remove_ink_outline_btn=self._button('去白边',self.remove_ink_outline,remove_style)
        self.remove_ink_outline_btn.setAccessibleDescription('关闭选中字层的自动或手动描边；保留填充和字体颜色。')
        rt.addLayout(remove_style)
        self.reset_frame_btn=self._button('初始化本框（原始译图）',self.reset_frame_ink,rt,'softPrimary')
        self.reset_frame_btn.setAccessibleDescription('仅将所选独立译字恢复为配准译图的默认字色、自动填白／白边和初始位置、原尺寸；不会影响其他框或清底及成品笔刷。')
        self.reset_frame_btn.setToolTip(self.reset_frame_btn.accessibleDescription())
        self.ink_palette_btn=self._button('自定义填色与描边…',self.edit_ink_palette,rt)
        self.ink_palette_btn.setAccessibleDescription('为选中的译字分别设置字身、内外描边和封闭字孔的颜色。')
        section_heading(rt,'样式组（可选）')
        style_group_row=_RepairFlowLayout()
        self.ink_style_sync_checkbox=QCheckBox('同步合并组颜色/填充')
        self.ink_style_sync_checkbox.setAccessibleDescription('默认每个检测框独立设置。只有先用右侧按钮合并框后，开启此项才会把颜色、填充和描边同步到组内框。')
        self.ink_style_sync_checkbox.setChecked(False)
        self.ink_style_sync_checkbox.toggled.connect(self._toggle_ink_style_sync)
        style_group_row.addWidget(self.ink_style_sync_checkbox)
        self.ink_style_group_btn=self._button('合并选框样式…',self.configure_ink_style_group,style_group_row)
        self.ink_style_group_btn.setAccessibleDescription('显式选择多个译字框组成样式组；检测框、文字位置和清底范围保持独立。')
        rt.addLayout(style_group_row)
        rt=placement_layout
        section_heading(rt,'取字范围')
        self.result_donor_btn=self._button('调整取字范围',lambda:self.edit_shape('donor'),rt)
        self.result_donor_btn.setAccessibleDescription('打开当前框的配准译图。拖边或角后松手，自动应用到当前结果。')
        self.donor_extension_btn=self._button('扩大译字取字范围',self.expand_donor_scope,rt)
        self.donor_extension_btn.setAccessibleDescription('拖大蓝色译字框，必要时可超出原导出范围。松手更新本框，不扩大清底。')
        for _,layout in self.repair_sections.values():layout.addStretch(1)
        self._show_repair_section('glyph')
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
        self.reviewed_fallback_label=QLabel('');self.reviewed_fallback_label.setWordWrap(True)
        self.reviewed_fallback_label.setObjectName('hint')
        iv.addWidget(self.reviewed_fallback_label)
        self.reviewed_fallback_btn=QPushButton('保留配准，改用直接回贴')
        self.reviewed_fallback_btn.setObjectName('softPrimary')
        self.reviewed_fallback_btn.setAccessibleDescription('使用已经核验的同页配准，显式改用直接回贴；完成后仍可检查或调整译字。')
        self.reviewed_fallback_btn.clicked.connect(self.start_direct_finish)
        iv.addWidget(self.reviewed_fallback_btn)
        self.reviewed_fallback_label.hide();self.reviewed_fallback_btn.hide()
        self.table=QTableWidget(0,3);self.table.setHorizontalHeaderLabels(['确认','检测区域','回贴方式'])
        self.table.setObjectName('roundtripRegionTable')
        self.table.setStyleSheet(
            'QTableWidget#roundtripRegionTable::item:selected {'
            ' background: #075aa6; color: #ffffff; font-weight: bold; }')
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
        self.kind=self._combo()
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
        self.lama_style=self._combo()
        for key,label in LAMA_INK_STYLES.items():
            self.lama_style.addItem(label,key)
        self.lama_style.setAccessibleDescription('只影响 LaMa 模式的取字。选择彩色拟声时，用「字色」取同类颜色。')
        self.lama_style.currentIndexChanged.connect(self.lama_style_changed)
        self.lama_style.hide()
        options.addWidget(self.lama_style)
        local_bar=QHBoxLayout();options.addLayout(local_bar)
        self.single_swap_btn=self._button('本框：一键色差＋替换',self.start_single_swap,local_bar,'primary')
        self.single_swap_btn.setAccessibleDescription('只复核当前行：LaMa 清原字，译字独立去底，保留配准后的原字号和位置。不检测或重跑整页。')
        # Paired-page review tools: the existing white-return glyph panel is
        # deliberately separate. These controls affect the independent LaMa
        # letter layer, not the restored JP plate or other reviewed rows.
        self.pair_outline_panel=QWidget()
        pair_outline=QVBoxLayout(self.pair_outline_panel);pair_outline.setContentsMargins(0,2,0,2)
        pair_outline.addWidget(QLabel('复核字层 · 字体白边'))
        self.pair_outline_hint=QLabel('选择一个已检测框；仅调整该框透明字层')
        self.pair_outline_hint.setObjectName('hint');self.pair_outline_hint.setWordWrap(True)
        pair_outline.addWidget(self.pair_outline_hint)
        width_row=_RepairFlowLayout()
        self.pair_outline_px=QSpinBox()
        self.pair_outline_px.setRange(-1,16);self.pair_outline_px.setSpecialValueText('自动');self.pair_outline_px.setSuffix(' px')
        self.pair_outline_px.setValue(-1)
        self.pair_outline_px.setToolTip('自动以原作描边估算；0关闭；1–16为原图像素。改宽后点应用，不会扩大清底蒙版。显式白边优先使用黑字白边样式。')
        self._pair_outline_context=None
        self.pair_outline_px.valueChanged.connect(self._pair_outline_draft_changed)
        width_row.addWidget(self.pair_outline_px)
        self.pair_outline_apply_btn=self._button('应用白边',self.apply_pair_outline,width_row,'softPrimary')
        pair_outline.addLayout(width_row)
        presets=_RepairFlowLayout()
        self.pair_outline_thin_btn=self._button('细边',lambda:self.apply_pair_outline_preset('thin'),presets)
        self.pair_outline_thin_btn.setAccessibleDescription('普通文字细白边，宽度按本框字号取 clamp(0.04em,2,3)px；之后可用上方数值微调。')
        self.pair_outline_thick_btn=self._button('粗边',lambda:self.apply_pair_outline_preset('thick'),presets)
        self.pair_outline_thick_btn.setAccessibleDescription('拟声/大字粗白边，宽度按本框字号取 clamp(0.09em,3,5)px；之后可用上方数值微调。')
        self.pair_outline_enhance_btn=self._button('清晰强化 6px',lambda:self.apply_pair_outline_width(6),presets)
        self.pair_outline_none_btn=self._button('去白边',lambda:self.apply_pair_outline_width(0),presets)
        self.pair_outline_auto_btn=self._button('恢复自动',lambda:self.apply_pair_outline_width(None),presets)
        pair_outline.addLayout(presets)
        iv.addWidget(self.pair_outline_panel)
        self.pair_outline_panel.hide()

        draw=QHBoxLayout();options.addLayout(draw)
        self.add_box_btn=self._button('新增区域',lambda:None,draw,'softPrimary')
        add=self._menu(self.add_box_btn)
        add.addAction('画矩形',lambda:self.begin_draw('add','rectangle'))
        add.addAction('画多边形',lambda:self.begin_draw('add','polygon'))
        add.addAction('笔刷涂抹',lambda:self.begin_draw('add','brush'))
        add.addSeparator()
        add.addAction('框选未检测译字（不改清底）',lambda:self.begin_draw('add_donor_only','rectangle'))
        add.addAction('套索未检测译字（不改清底）',lambda:self.begin_draw('add_donor_only','polygon'))
        self.add_box_btn.setMenu(add)
        self.brush_btn=self.canvas_tools['brush']
        self.clear_box_btn=self._button('旧字区域',lambda:None,draw)
        self.donor_box_btn=self._button('译字区域',lambda:None,draw)
        for button,key in [(self.clear_box_btn,'clear'),(self.donor_box_btn,'donor')]:
            menu=self._menu(button)
            menu.addAction('拖边、角或顶点',lambda _=False,f=key:self.edit_shape(f))
            menu.addAction('精确位置与尺寸…',lambda _=False,f=key:self.edit_size(f))
            menu.addAction('编辑顶点坐标…',lambda _=False,f=key:self.edit_coords(f))
            menu.addSeparator()
            menu.addAction('重画矩形',lambda _=False,f=key:self.begin_draw(f,'rectangle'))
            menu.addAction('重画多边形',lambda _=False,f=key:self.begin_draw(f,'polygon'))
            if key=='donor':
                menu.addAction('扩大取字范围（拖边或角）',self.expand_donor_scope)
                menu.addAction('越界补取译字（矩形）',self.draw_donor_extension)
                menu.addAction('越界补取译字（多边形）',lambda:self.draw_donor_extension(mode='polygon'))
            menu.addAction('涂抹重画',lambda _=False,f=key:self.begin_draw(f,'brush'))
            menu.addAction('转换为可拖顶点的形状',lambda _=False,f=key:self.convert_shape(f))
            menu.addAction('复制另一框的范围',lambda _=False,f=key:self.copy_other_shape(f))
            if key=='donor':
                menu.addSeparator()
                menu.addAction('独立回贴此框（不与相邻框合并）',self.separate_donor)
                menu.addAction('把当前框拆成两个…',self.choose_split_box)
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
        self.zoom_controls=[]
        for label,fn in [('−',lambda:self.canvas.zoom_by(.8)),('100%',self.canvas.actual_size),
                         ('＋',lambda:self.canvas.zoom_by(1.25)),('整页',lambda:self.canvas.fit()),
                         ('适宽',lambda:self.canvas.fit('width')),('铺满',lambda:self.canvas.fit('cover'))]:
            b=self._button(label,fn,zoomrow,'compactAction')
            b.setFixedWidth(51)
            self.zoom_controls.append(b)
        self._side_controls=[];self._focus_snapshot=None;self._reading_mode=False
        for label,panel in [('页栏',page_rail),('复核',inspector)]:
            toggle=QPushButton(label);toggle.setObjectName('compactAction');toggle.setFixedWidth(51)
            toggle.setCheckable(True);toggle.setChecked(True)
            toggle.setAccessibleName('切换页面列表' if label=='页栏' else '切换复核面板')
            toggle.setToolTip(toggle.accessibleName())
            toggle.toggled.connect(panel.setVisible);zoomrow.addWidget(toggle);self._side_controls.append(toggle)
        # All rows are in side panels. The central image is the sole child
        # with vertical stretch and keeps the entire height in every view.
        rail.insertWidget(0,self.title)
        nav_panel=QFrame(self);nav_panel.setObjectName('roundtripNavigation')
        self._editor_nav_panel=nav_panel
        nav_column=QVBoxLayout(nav_panel)
        nav_column.setContentsMargins(4,4,4,4);nav_column.setSpacing(4)
        self._editor_nav_layout=nav_column
        tool_strip.addWidget(nav_panel)
        self.focus_btn=self._button('阅读',self.toggle_focus,nav_column,'compactAction')
        self.focus_btn.setCheckable(True)
        self.focus_btn.setAccessibleName('阅读模式')
        self.focus_btn.setToolTip('阅读模式：当前页成品全屏预览')
        self.focus_btn.setAccessibleDescription('进入阅读模式：只显示当前页回贴结果，不显示区域框和编辑侧栏。')
        # The labels themselves are vertical, in the original left-hand rail.
        self.jump_page_btn=self._button('跳转',self.jump_page,nav_column,'compactAction')
        self.previous_page_btn=self._button('上页',lambda:self.turn_page(-1),nav_column,'compactAction')
        self.next_page_btn=self._button('下页',lambda:self.turn_page(1),nav_column,'compactAction')
        for button,name,description in (
            (self.jump_page_btn,'快捷跳转','按队列页码或原图文件名跳转。'),
            (self.previous_page_btn,'上一页','查看队列中的上一页。'),
            (self.next_page_btn,'下一页','查看队列中的下一页。'),
        ):
            height=36
            button.setFixedSize(48,height)
            button.setSizePolicy(QSizePolicy.Policy.Fixed,QSizePolicy.Policy.Fixed)
            button.setAccessibleName(name)
            button.setAccessibleDescription(description)
        self.focus_btn.setFixedSize(48,36)
        self.focus_btn.setSizePolicy(QSizePolicy.Policy.Fixed,QSizePolicy.Policy.Fixed)
        # Moved to 修图 → 位置. Keep result_move_btn as an alias for
        # compatibility with existing actions and workspace extensions.
        self.result_move_btn=self.clean_move_btn
        self.result_restore_btn=self._button('恢复',lambda:None,nav_column,'compactAction')
        self.result_restore_btn.setFixedSize(48,42)
        self.result_restore_btn.setSizePolicy(QSizePolicy.Policy.Fixed,QSizePolicy.Policy.Fixed)
        self.result_restore_btn.setAccessibleName('恢复原字')
        self.result_restore_btn.setToolTip('恢复原字：矩形／多边形／笔刷')
        self.result_restore_btn.setAccessibleDescription('直接在结果图上框选要恢复的原图区域，不需要检测框，不会清除选区以外的译字。')
        original_menu=self._menu(self.result_restore_btn)
        original_menu.addAction('恢复原图 · 矩形',lambda:self.draw_original_restore('rectangle'))
        original_menu.addAction('恢复原图 · 多边形',lambda:self.draw_original_restore('polygon'))
        original_menu.addAction('恢复原图 · 笔刷',lambda:self.draw_original_restore('brush'))
        self.restore_undo_action=original_menu.addAction('撤销上一次恢复原字',self.undo_original_restore)
        self.result_restore_btn.setMenu(original_menu)
        self.result_restore_btn.hide()
        nav_column.addStretch(1)
        placement_heading=QLabel('组合与独立框');placement_heading.setObjectName('roundtripSection')
        placement_layout.insertWidget(placement_layout.count()-1,placement_heading)
        placement_actions=_RepairFlowLayout()
        self.result_group_btn=self._button('组合移动…',self.choose_live_group,placement_actions)
        self.result_split_btn=self._button('分框 ▾',lambda:None,placement_actions)
        placement_layout.insertLayout(placement_layout.count()-1,placement_actions)
        split_menu=self._menu(self.result_split_btn)
        self.result_independent_action=split_menu.addAction('独立取字（保留原检测框）',self.separate_donor)
        split_menu.addAction('把当前框拆成两个…',self.choose_split_box)
        self.result_split_btn.setMenu(split_menu)
        self.result_split_btn.setAccessibleDescription('把当前译字从重叠区域独立出来，或用切线拆成两个框；不改清底。')
        self.result_group_btn.setAccessibleName('组合移动译字')
        self.result_group_btn.setAccessibleDescription('按右侧表格的编号勾选已回贴框，再整体移动；未选框不变。')
        tool_strip.addStretch(1)
        # Native menu actions are not widgets and cannot leak floating windows
        # when configure_buttons changes visibility after a workspace switch.
        upload=QPushButton('添加原图',self);upload.setObjectName('softPrimary')
        self.upload_btn=upload
        upload_menu=self._menu(upload)
        self.add_action=upload_menu.addAction('导入图片',self.pick_originals)
        self.folder_action=upload_menu.addAction('导入文件夹',self.pick_folder)
        upload.setMenu(upload_menu)
        rail.insertWidget(1,upload)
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

        self.direct_unchecked.setText('跳过逐框检查')
        self.direct_hint.setWordWrap(True)
        direct_flow.removeWidget(self.direct_hint);pipeline.addWidget(self.direct_hint)
        self.direct_pick_btn.setText('点图勾选回贴框')
        self.clean_move_btn.setText('移动／缩放译字')
        self.clear_imported_clean_btn.setText('取消导入底图')
        self.single_flow=QGridLayout();self.single_flow.setSpacing(5)
        self.single_flow.setColumnStretch(1,1)
        single_row.addLayout(self.single_flow)
        self.flow_step_labels=[]
        for number,button in enumerate((self.detect_btn,self.export_btn,self.single_return_btn,self.compose_btn),1):
            single_row.removeWidget(button)
            step=QLabel(f'{number:02d}')
            step.setObjectName('roundtripFlowStep')
            step.setAlignment(CENTER)
            step.setFixedWidth(27)
            self.flow_step_labels.append(step)
            self.single_flow.addWidget(step,number-1,0)
            button.setSizePolicy(QSizePolicy.Policy.Expanding,QSizePolicy.Policy.Fixed)
            self.single_flow.addWidget(button,number-1,1)
        self.flow_sequence=(self.detect_btn,self.export_btn,self.single_return_btn,self.compose_btn)
        columns(quick_row,2);columns(direct_flow,1)
        # Keep frequent export/import actions visible regardless of scroll.
        pipeline.removeItem(quick_row)
        quick_row.setParent(None)
        self.quick_action_panel=QWidget()
        quick_layout=QVBoxLayout(self.quick_action_panel)
        quick_layout.setContentsMargins(0,0,0,0)
        quick_layout.addLayout(quick_row)
        self.direct_row.layout().removeWidget(self.direct_finish_btn)
        quick_layout.addWidget(self.direct_finish_btn)
        for row in (setup,setup_files,model_row,clean_options,batch_row,support_row,extra_review):columns(row,1)
        # The advanced drawer opens on batch actions first, not model setup.
        for pos,row in enumerate((batch_row,support_row,extra_review)):
            more_opts.removeItem(row);row.setParent(None);more_opts.insertLayout(pos,row)
        columns(viewbar,1)
        for row in (chooser, local_bar, draw, more):columns(row,1)
        self.flow_hint.show()
        scroll=QScrollArea();scroll.setWidgetResizable(True);scroll.setFrameShape(QFrame.Shape.NoFrame)
        scroll.setMinimumHeight(180)
        scroll.setMaximumHeight(365)
        self._actions_scroll=scroll
        def reveal_actions(opened):
            if opened:self._advanced_scroll_before=scroll.verticalScrollBar().value()
            scroll.setMaximumHeight(460 if opened else self._actions_height())
            def reveal():
                if self.tools_btn.isChecked()!=opened:return
                if opened:scroll.ensureWidgetVisible(self.batch_detect_btn,0,16)
                else:scroll.verticalScrollBar().setValue(min(getattr(self,"_advanced_scroll_before",0),scroll.verticalScrollBar().maximum()))
            QTimer.singleShot(0,reveal)
        self.tools_btn.toggled.connect(reveal_actions)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        scroll.setWidget(actions)
        opts.addStretch(1)
        rail.insertWidget(3,scroll,2)
        rail.insertWidget(4,self.quick_action_panel)
        self.status=QLabel('添加图片开始，或打开已有工作区。')
        self.status.setWordWrap(True);self.status.setMaximumHeight(64);rail.addWidget(self.status)
        progress=QHBoxLayout();rail.addLayout(progress)
        self.bar=QProgressBar();progress.addWidget(self.bar,1)
        self.stop_btn=self._button('停止',self.stop,progress)
        split.setStretchFactor(0,0);split.setStretchFactor(1,1);split.setStretchFactor(2,0)
        split.setSizes([275,720,315])
        self.previous_page_btn.setToolTip('上一页 · Page Up 或 Alt+←')
        self.next_page_btn.setToolTip('下一页 · Page Down 或 Alt+→')
        self._install_review_shortcuts()
        self.jump_page_btn.setToolTip('输入队列页码或原图文件名跳转')
        self.focus_btn.setToolTip('仅查看当前页回贴成品，退出后继续编辑')
        self.live_done_btn.setToolTip('保存尚未应用的位置和缩放，再结束调整')
        self.book.currentItemChanged.connect(self.page_changed)
        self.view.currentIndexChanged.connect(self._view_changed)
        self.table.currentCellChanged.connect(lambda *_:self.row_changed())
        self.table.cellClicked.connect(self._style_table_clicked)
        self.table.itemChanged.connect(self.check_changed)
        self.kind.currentIndexChanged.connect(self.kind_changed)
        self.canvas.drawn.connect(self.finish_draw)
        self.canvas.translation_stroke.connect(self._save_translation_stroke)
        self.canvas.geometry_changed.connect(self.canvas_geometry_changed)
        self.canvas.edit_error.connect(self.say)
        self.canvas.cancelled.connect(self.cancel_canvas_gesture)
        self.canvas.page_turn.connect(self.turn_page)
        self.configure_buttons()

    def say(self,s):self.status.setText(s)

    def _detect_clean_changed(self,on):
        self.configure_buttons()
        self.say('本窗口已开启检测后清底。' if on else '检测只出文字框，不生成清底。')

    def _model_option_layout(self):
        if self.model_row.count()==1 and self.model_row.itemAt(0).layout() is not None:
            return self.model_row.itemAt(0).layout()
        return self.model_row

    def _place_sfx_checkbox(self):
        project=self._project_context is not None
        home=self._model_option_layout()
        if project:
            if home.indexOf(self.sfx_checkbox)>=0:home.removeWidget(self.sfx_checkbox)
            if self.sfx_row.indexOf(self.sfx_checkbox)<0:self.sfx_row.insertWidget(0,self.sfx_checkbox)
            self.sfx_checkbox.setSizePolicy(QSizePolicy.Policy.Preferred,QSizePolicy.Policy.Fixed)
            self.sfx_host.show()
        else:
            if self.sfx_row.indexOf(self.sfx_checkbox)>=0:self.sfx_row.removeWidget(self.sfx_checkbox)
            if home.indexOf(self.sfx_checkbox)<0:
                home.addWidget(self.sfx_checkbox)
                self.sfx_checkbox.setSizePolicy(QSizePolicy.Policy.Ignored,QSizePolicy.Policy.Fixed)
            self.sfx_host.hide()
        self.sfx_checkbox.show()

    def _sfx_toggled(self,on):
        self.settings.setValue('includeSfx',on)
        self.settings.sync()
        self.configure_buttons()
        if self._project_context is not None:
            self.say('Koharu 拟声词检查已开启；需要补回先前跳过的拟声，请重新检测。' if on
                     else 'Koharu 拟声词检查已关闭；后续中日检测会跳过拟声词。')
        else:
            self.say('拟声词已开启；需要补回先前跳过的拟声，请重新检测。' if on
                     else '拟声词已关闭；后续检测和导出会跳过拟声，已导出文件不变。')

    def _eligible_for_transparent_export(self,row):
        return any(self.sfx_checkbox.isChecked() or e.get('label')!='sfx'
                   for e in row.get('edits',[]))

    def _read_batch_counts(self):
        """Book-wide UI availability only. Actual batch workers revalidate all rows."""
        project=self._project_context is not None
        detect=export=approved=direct=guide_all=clean=0
        for item in self.pages.values():
            if project:
                detect+=bool(item.get('registered') and not item.get('edits'))
            else:
                detect+=not (item.get('meta') or {}).get('detection_attempted') and not (item.get('meta') or {}).get('regions') and not item.get('edits')
            export+=bool(not item.get('export') and self._eligible_for_transparent_export(item))
            approved+=self._batch_variant(item) is not None
            if not project:
                direct+=self._batch_direct_skip_reason(item) is None
                guide_all+=bool(self._eligible_for_guide_refresh(item))
                clean+=bool(self._page_cleanable(item,pending=True))
        guides=len(self._pending_guide_rows()) if not project else 0
        return detect,export,approved,direct,guides,guide_all,clean

    def _batch_counts(self,*,force=False):
        # Current-page selection/drag/etc. must never synchronously hash every
        # other completed page. Recalculate at workspace/job boundaries or
        # explicit batch menu opening. Actual batch jobs revalidate eligibility.
        key=(id(self.pages),len(self.pages),id(self._project_context),str(self.dest))
        busy=self._task is not None
        last=getattr(self,'_batch_counts_cache',None)
        timer=getattr(self,'_batch_counts_timer',None)
        if timer is None:
            timer=QTimer(self);timer.setSingleShot(True)
            timer.timeout.connect(self._refresh_batch_counts)
            self._batch_counts_timer=timer
        was_busy=getattr(self,'_batch_counts_busy',False)
        self._batch_counts_busy=busy
        if force or last is None or last[0]!=key or (was_busy and not busy):
            timer.stop()
            result=self._read_batch_counts()
            self._batch_counts_cache=(key,result)
            return result
        if not busy:timer.start(240)
        return last[1]

    def _refresh_batch_counts(self):
        if self._task is not None or self._live_pending():return
        detect,export,approved,direct,guides,guide_all,clean=self._batch_counts(force=True)
        project=self._project_context is not None
        blocked=self.clean_repair_active()
        self.batch_detect_btn.setText(f'检测待处理页（{detect}）')
        self.batch_export_btn.setText(f'导出待处理页（{export}）')
        self.batch_export_btn.setEnabled(bool(export))
        self.batch_compose_btn.setText(f'合成已审核页（{approved}）')
        self.batch_compose_btn.setEnabled(bool(approved))
        self.batch_direct_finish_btn.setText(f'一键直接回贴全部页（{direct}/{len(self.pages)}）')
        self.batch_direct_finish_btn.setEnabled(not project and bool(self.dest and direct) and not blocked)
        self.batch_direct_pending_btn.setEnabled(self.batch_direct_finish_btn.isEnabled())
        self.guide_batch_action.setText(f'批量导出待处理页白底图（{guides}）')
        self.guide_batch_action.setEnabled(not project and bool(guides))
        self.guide_all_action.setText(f'批量导出全部白底图（覆盖同名，{guide_all} 页）')
        self.guide_all_action.setEnabled(bool(guide_all))
        self.guide_open_action.setEnabled(not project and bool(self.dest and ws.artifact_directory(self.dest,'09_白底翻译图').is_dir()))
        self.guide_export_btn.setEnabled(self.guide_export_action.isEnabled() or self.guide_batch_action.isEnabled() or self.guide_all_action.isEnabled() or self.guide_open_action.isEnabled())
        self.batch_clean_btn.setEnabled(not project and not blocked and bool(clean))
        self.batch_clean_btn.setText(f'清底已检测页（{clean}）')

    def configure_buttons(self):
        busy=self._task is not None
        project=self._project_context is not None
        row=self.current()
        self.page_rail_title.setText(f'页面 · {len(self.pages)}')
        detect_pending,export_pending,approved_pages,direct_pages,guide_pending,all_count,can_clean=self._batch_counts()
        for b in [self.upload_btn,self.add_action,self.folder_action,self.output_btn,self.model_btn,self.reopen_btn,self.model_home_btn,
                  self.detect_btn,self.batch_detect_btn,self.export_btn,self.batch_export_btn,
                  self.single_return_btn,self.return_btn,self.compose_btn,self.batch_compose_btn,
                  self.approve_all_btn,self.reset_box_btn,self.save_btn]:
            b.setEnabled(not busy)
        self.batch_detect_btn.setText(f'检测待处理页（{detect_pending}）')
        self.batch_export_btn.setText(f'导出待处理页（{export_pending}）')
        self.batch_compose_btn.setText(f'合成已审核页（{approved_pages}）')
        self.batch_direct_finish_btn.setVisible(not project)
        self.batch_direct_finish_btn.setText(f'一键直接回贴全部页（{direct_pages}/{len(self.pages)}）')
        self.batch_direct_finish_btn.setEnabled(not project and not busy and bool(self.dest and direct_pages)
                                                   and not self.clean_repair_active())
        self.batch_direct_pending_btn.setVisible(not project)
        self.batch_direct_pending_btn.setEnabled(self.batch_direct_finish_btn.isEnabled())
        detected=bool(row and ((row.get('meta') or {}).get('detection_attempted') or row.get('edits') or row.get('export')))
        self.detect_btn.setAccessibleDescription('可重复检测当前页；勾选「检测后同时清底」才会额外生成清底。')
        self.batch_detect_btn.setAccessibleDescription('只检测队列里尚无检测结果的图片；已检测页面会跳过，不导出。')
        self.export_btn.setAccessibleDescription('导出当前页透明 PNG 到本项目的 01_透明导出。')
        self.guide_export_btn.setAccessibleDescription('生成独立白底图和翻译提示；全部导出使用最新文字框，并覆盖同名白底图。')
        self.guide_export_btn.setVisible(not project)
        can_guide=not busy and not project and bool(row and row.get('export'))
        self.guide_export_action.setEnabled(can_guide)
        self.guide_select_action.setEnabled(can_guide)
        self.guide_batch_action.setText(f'批量导出待处理页白底图（{guide_pending}）')
        self.guide_batch_action.setEnabled(not busy and not project and bool(guide_pending))
        self.guide_all_action.setText(f'批量导出全部白底图（覆盖同名，{all_count} 页）')
        self.guide_all_action.setEnabled(not busy and bool(all_count))
        self.guide_open_action.setEnabled(not busy and not project and bool(self.dest and ws.artifact_directory(self.dest,'09_白底翻译图').is_dir()))
        self.guide_export_btn.setEnabled(can_guide or self.guide_batch_action.isEnabled() or self.guide_all_action.isEnabled() or self.guide_open_action.isEnabled())
        self.batch_export_btn.setAccessibleDescription('只导出已检测、尚未导出的页面；已导出页面会跳过。')
        self.single_return_btn.setAccessibleDescription('选择当前页的 Gemini 回传图并配准。')
        self.return_btn.setAccessibleDescription('选多个译图或整个文件夹，按文件名匹配并配准；汇报未匹配、重复和配准失败。')
        self.return_btn.setEnabled(not busy and not project and bool(self.dest and self.pages) and not self.clean_repair_active())
        self.compose_btn.setAccessibleDescription('只合成当前页已勾选通过的区域。')
        self.batch_compose_btn.setAccessibleDescription('合成已审核的普通及白底回传页，或已手动启用直接回贴的页。保留原图、排除框及配准核验。')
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
        self.open_ink_btn.setEnabled(not busy and bool(self.dest and (ws.artifact_directory(self.dest,'06_透明字层')).is_dir()))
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
        # Direct-paste checkboxes track exclusion, not reviewed approval.
        # The two selection modes must each enable "取消全选" from their
        # actual included frames; otherwise it is disabled in direct mode.
        has_selection=(bool(self._direct_eligible(row).keys()-row.get('direct_excluded',set()))
                       if row and row.get('direct_unchecked') else bool(row and approved))
        self.reset_box_btn.setEnabled(not busy and has_selection)
        self.approve_all_btn.setEnabled(not busy and bool(row))
        self.add_export_btn.setEnabled(not busy and bool(row and row.get('edits')))
        self.stop_btn.setEnabled(busy)
        self.lama_style.setEnabled(not busy and bool(self.active_edit()))
        self.undo_btn.setEnabled(not busy and bool(row and (row.get('undo') or row.get('separation_undo'))))
        self.sfx_checkbox.setVisible(True)
        self.sfx_checkbox.setEnabled(not busy)
        self.sfx_checkbox.setText('Koharu 拟声词检查' if project else '检测并导出拟声词')
        self.setup_label.setEnabled(bool(self.dest))
        self.reopen_btn.setEnabled(not busy and bool(self.dest and self.pages))
        self.reopen_btn.setText('重读复核' if project else '重读清单')
        self.kind.setVisible(not project)
        self.single_swap_btn.setVisible(project)
        self._sync_pair_outline()
        self.single_swap_btn.setEnabled(not busy and bool(project and row and row.get('registered') and self.active_edit()))
        self.lama_locked.setVisible(project)
        self.table.horizontalHeaderItem(2).setText('中文取字方式' if project else '回贴方式')
        for b in (self.upload_btn,self.output_btn,self.export_btn,self.return_btn,self.batch_export_btn,self.add_export_btn,self.import_project_btn,self.remove_btn):
            b.setVisible(not project)
        self.leave_project_btn.setVisible(project);self.leave_project_btn.setEnabled(not busy)
        self.prepare_batch_btn.setVisible(project);self.prepare_batch_btn.setEnabled(not busy)
        self.save_btn.setEnabled(not busy and bool(row and row.get('registered')))
        self.next_review_btn.setEnabled(not busy and bool(row and row.get('registered') and row.get('edits')))
        self.detect_btn.setEnabled(not busy and bool(row and (not project or row.get('registered'))))
        self.approve_all_btn.setEnabled(not busy and bool(row and row.get('registered') and total))
        self.compose_btn.setEnabled(not busy and bool(row and row.get('registered') and (approved or (not project and self._is_white_return(row) and row.get('direct_unchecked')))))
        self.pair_preview_btn.setVisible(project)
        self.pair_more_btn.setVisible(project)
        self.pair_more_panel.setVisible(project and self.pair_more_btn.isChecked())
        options=sum(w.isChecked() for w in (self.pair_mask_selected,self.pair_mask_high_contrast,self.pair_mask_strong_face,self.pair_mask_legacy_gray))
        self.pair_more_btn.setText('收起更多替换方式 ▴' if self.pair_more_btn.isChecked() else '更多替换方式'+(f'（{options} 项已选）' if options else '')+' ▾')
        self.pair_mask_preview_btn.setVisible(project)
        self.pair_pixel_direct_btn.setVisible(project)
        self.pair_mr_direct_btn.setVisible(project)
        self.pair_legacy_direct_btn.setVisible(project)
        self.pair_lama_layer_btn.setVisible(project)
        self.pair_mask_selected.setVisible(project)
        self.pair_mask_high_contrast.setVisible(project)
        self.pair_mask_strong_face.setVisible(project)
        self.pair_mask_legacy_gray.setVisible(project)
        pair_ready=bool(project and row and row.get('project_pair') and self.dest and not busy)
        self.pair_preview_btn.setEnabled(pair_ready)
        self.pair_mask_preview_btn.setEnabled(pair_ready and (not self.pair_mask_selected.isChecked() or approved>0))
        self.pair_lama_layer_btn.setEnabled(self.pair_mask_preview_btn.isEnabled())
        self.pair_pixel_direct_btn.setEnabled(self.pair_mask_preview_btn.isEnabled())
        self.pair_mr_direct_btn.setEnabled(pair_ready and not self.pair_mask_selected.isChecked())
        self.pair_legacy_direct_btn.setEnabled(self.pair_mask_preview_btn.isEnabled())
        self.pair_mask_selected.setEnabled(pair_ready)
        self.pair_mask_high_contrast.setEnabled(pair_ready)
        self.pair_mask_strong_face.setEnabled(pair_ready)
        self.pair_mask_legacy_gray.setEnabled(pair_ready)
        self.auto_compose_btn.setVisible(not project)
        self.auto_compose_btn.setEnabled(not project and not busy and bool(row and self.dest and row.get('export') and row.get('edits')))
        self.auto_compose_btn.setAccessibleDescription('白底回传先预览清底，确认后再贴字；其他模式沿用原有一键回贴。')
        self.export_btn.setEnabled(not busy and not project and bool(row and self._eligible_for_transparent_export(row)))
        self.batch_export_btn.setEnabled(not busy and bool(export_pending))
        self.batch_compose_btn.setEnabled(not busy and bool(approved_pages))
        self.single_return_btn.setText('验证并载入中文页' if project else '导入译图')
        if project:self.single_return_btn.setAccessibleDescription('复用工程配准并验证确为同一页；不通过时不写入成品。')
        self.detect_btn.setText(('重新检测中日文字' if detected else '检测中日文字') if project else ('重新检测文字' if detected else '检测文字'))
        self.compose_btn.setText('合成当前页')
        self.single_return_btn.setEnabled(not busy and bool(row) and not self.clean_repair_active())
        self.table.setEnabled(bool(row) and (not busy or self._exclusion_inflight()))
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
        self.detect_clean_checkbox.setEnabled(not project and not busy and not self.clean_repair_active())
        self.manual_clean_btn.setVisible(not project)
        self.manual_clean_btn.setEnabled(not project and not busy and not self.clean_repair_active() and self._page_cleanable(row))
        self.batch_clean_btn.setVisible(not project)
        self.batch_clean_btn.setEnabled(not project and not busy and not self.clean_repair_active() and bool(can_clean))
        self.batch_clean_btn.setText(f'清底已检测页（{can_clean}）')
        self.glyph_clean_checkbox.setVisible(not project)
        self.native_clean_checkbox.setVisible(not project)
        self.native_clean_checkbox.setEnabled(not project and not busy and not self.clean_repair_active())
        native=self.native_clean_checkbox.isChecked()
        self.glyph_clean_checkbox.setEnabled(not native and not project and not busy and not self.clean_repair_active())
        self.clean_prepare_btn.setText('预览回贴清底' if layered else '生成／更新清底')
        self.clean_prepare_btn.setEnabled(not busy and bool(row) and ((layered and bool(row.get('edits'))) or (not use_external and (native or early))))
        direct=layered and bool(row.get('direct_unchecked'))
        blocked=self.direct_unchecked.blockSignals(True)
        self.direct_unchecked.setChecked(direct)
        self.direct_unchecked.blockSignals(blocked)
        self.direct_row.setVisible(layered)
        self.direct_hint.setVisible(layered)
        self.direct_unchecked.setEnabled(layered and not busy and not self.clean_repair_active())
        blocked=self.restore_excluded_original.blockSignals(True)
        self.restore_excluded_original.setChecked(bool((row or {}).get('restore_excluded_original')))
        self.restore_excluded_original.blockSignals(blocked)
        self.restore_excluded_original.setVisible(layered and not project)
        self.restore_excluded_original.setEnabled(layered and not busy and not self.clean_repair_active())
        self.direct_finish_btn.setVisible(layered and not project)
        self.direct_finish_btn.setEnabled(
            layered and not busy and not self.clean_repair_active()
            and bool(row and row.get('export') and row.get('meta') and (row.get('imported_clean') or row.get('edits')))
        )
        eligible=self._direct_eligible(row) if layered else {}
        excluded=(row or {}).get('direct_excluded',set())
        count=len(eligible)-len(set(eligible)&excluded)
        self.direct_pick_btn.setEnabled(layered and bool(eligible) and not busy and not self.clean_repair_active())
        self.direct_finish_btn.setEnabled(self.direct_finish_btn.isEnabled() and (use_external or count>0 or bool((row or {}).get('restore_excluded_original') and excluded)))
        self.direct_hint.setText('整页叠加译字 · 旧检测框不裁切' if layered and use_external else
                                 f'将回贴 {count}/{len(eligible)} 框 · 成品另存' if layered else '配准白底译图后可直接回贴')
        reason=(row or {}).get('reviewed_failure')
        recovery=bool(layered and reason and reason[0]==(row['registered'] or {}).get('return_sha256')
                      and not (row or {}).get('direct_unchecked') and count>0)
        self.reviewed_fallback_label.setVisible(recovery)
        self.reviewed_fallback_btn.setVisible(recovery)
        self.reviewed_fallback_btn.setEnabled(recovery and not busy and not self.clean_repair_active())
        if recovery:self.reviewed_fallback_label.setText('配准已通过；逐框复核拦下回贴。'+str(reason[1]))
        self.clean_selected.setVisible(layered and not direct)
        self.clean_selected.setEnabled(layered and not direct and not busy)
        self.quick_clean_btn.setEnabled(not busy and not project and bool(row))
        self.clean_brush_width.setEnabled(not busy and not project and bool(row))
        self.clean_brush_slider.setEnabled(not busy and not project and bool(row))
        self.auto_compose_btn.setText('一键回贴（直接模式）' if direct else '一键回贴')
        self.clean_finish_btn.setText('确认清底并直接回贴' if direct else '确认清底并回贴')
        self.clean_repair_btn.setEnabled(not busy and not project and bool(row) and (not use_external or bool(state)))

        self.clean_finish_btn.setEnabled(not busy and bool(state))
        self.clean_move_btn.setVisible(layered)
        self._sync_ink_fill()
        from . import roundtrip_first_paste as first_paste
        restore_ready=bool(not busy and not project and row and self.dest and row.get('registered')
                           and row.get('return') and row.get('meta') and self._is_white_return(row)
                           and not self.clean_repair_active() and self._can_navigate_pages())
        self.restore_first_paste_btn.setEnabled(restore_ready and bool(row.get('direct_output')))
        self.undo_first_paste_btn.setEnabled(restore_ready and first_paste.has_undo(self.dest,row['source']))
        self._sync_translation_brush()
        self._sync_original_restore()
        self._sync_move_ink_button()
        editable=self._clean_repair_state(row)
        self.clean_undo_btn.setEnabled(not busy and bool(editable and editable['undo']))
        self.clean_finish_btn.setVisible(layered)
        if layered:
            self.compose_btn.setText('预览勾选框' if not direct else '预览直接回贴')
            self.compose_btn.setAccessibleDescription('仅处理右侧勾选框，先清底预览，确认后才回贴。')
        previews=None
        if not busy:
            previews=self._preview_paths(row)
            if previews!=getattr(self,'_loaded_preview_paths',None):self.preview(previews=previews)
        self.pick_donor_check.setVisible(layered and self.view.currentIndex()==2)
        self.pick_donor_check.setEnabled(layered and not busy)
        if not busy:self._update_flow_hint()
        self._sync_clean_repair_controls()
        self._sync_canvas_tools(previews=previews)
        self._sync_page_navigation()
        self._sync_flow_steps()

    def _sync_flow_steps(self):
        row=self.current() or {}
        project=self._project_context is not None
        detected=bool(row.get('edits') or (row.get('meta') or {}).get('detection_attempted'))
        finished=bool(self._result_preview_path(row))
        if project:
            complete=(bool(row.get('registered')),detected,finished)
        else:
            complete=(detected,bool(row.get('export')),bool(row.get('registered')),finished)
        next_step=next((i for i,done in enumerate(complete) if not done),-1) if row else -1
        for i,(label,button) in enumerate(zip(self.flow_step_labels,self.flow_sequence)):
            state='done' if i<len(complete) and complete[i] else 'current' if i==next_step else 'waiting'
            for widget in (label,button):
                if widget.property('flowState')==state:continue
                widget.setProperty('flowState',state)
                widget.style().unpolish(widget)
                widget.style().polish(widget)
            label.setAccessibleDescription({'done':'已完成','current':'当前步骤','waiting':'后续步骤'}[state])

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

    def _sync_canvas_tools(self, *, previews=None):
        active=self.clean_repair_active()
        current='remove' if active else (
            getattr(self,'_canvas_tool_mode','select') if self._draw_kind else 'select')
        for key,button in self.canvas_tools.items():
            button.setEnabled(self._task is None and self.current() is not None and (
                key=='remove' if active else key!='remove' or self._project_context is None))
            button.setChecked(key==current)
        self._sync_layers([bool(p) for p in (self._preview_paths(self.current()) if previews is None else previews)],max(0,self.view.currentIndex()))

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
        elif not (row.get('meta') or {}).get('regions') and not row.get('edits'):
            next_step='下一步点“检测文字”；检测框自动保存为草稿，确认后再导出。'
        elif not row.get('export'):
            next_step='文字框已就绪。可直接导出；需要去字底图时，再单独生成或导入清底。'
        elif not row.get('registered'):
            next_step='已导出。翻译完成后，导入译图并检查配准。'
        elif self._current_clean(row) and not row.get('output'):
            next_step=f'清底预览已就绪。检查气泡和背景后，点「{self.clean_finish_btn.text()}」。'
        elif row['registered'].get('metrics',{}).get('origin')=='same_name_preview':
            next_step=('同名译图已按画布对齐，可直接回贴；字位偏差可在结果图微调。'
                       if not self._result_preview_path(row) else '已按画布对齐并生成成品，可在结果图微调。')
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

    def _actions_height(self):
        return 480 if self._project_context is not None else 365

    def _set_project_ui(self):
        project=self._project_context is not None
        if not self.tools_btn.isChecked():self._actions_scroll.setMaximumHeight(self._actions_height())
        # Keep the visual button order aligned with the workflow step numbers.
        sequence=(self.single_return_btn,self.detect_btn,self.compose_btn,self.export_btn) if project else (
            self.detect_btn,self.export_btn,self.single_return_btn,self.compose_btn)
        for w in sequence:self.single_flow.removeWidget(w)
        for i,w in enumerate(sequence):self.single_flow.addWidget(w,i,1)
        self.flow_sequence=sequence
        for i,label in enumerate(self.flow_step_labels):
            label.setVisible(not project or i<3)
        self._sync_flow_steps()
        self.title.setText('中日文字图层替换' if project else '提取与回贴')
        self.view.setItemText(0,'日文底图' if project else '原图')
        self.view.setItemText(2,'配准中文图' if project else '配准译图')
        for i,button in enumerate(self.view_buttons):
            button.setText({6:'清底',2:'中文图' if project else '译图'}.get(i,self.view.itemText(i)))
        self._workspace_caption()

    def open_project_pairs(self,pairs,root,*,focus_target=None,registrations=None):
        if self._task is not None:raise ValueError('当前任务还在处理，请先停止或等待。')
        root=Path(root).resolve()
        jobs=[]; seen=set()
        for pair in pairs:
            jp=Path(pair.target_path).resolve();cn=Path(pair.source_path).resolve();key=jp.stem.casefold()
            if jp==cn or not jp.is_file() or not cn.is_file():continue
            if key in seen:raise ValueError('日文底图文件名重复，无法安全区分成品，请先调整配页。')
            seen.add(key);jobs.append((key,jp,cn,pair))
        if not jobs:raise ValueError('没有可用的中日文件，请先完成工作区配页。')
        if self._project_context is None:
            self._standalone=(self.dest,self.pages,self.book.currentRow())
        same_root=self._project_context==root
        prev=self.pages if same_root else {}
        new=dict(prev) if same_root else {}
        for key,jp,cn,pair in jobs:
            previous=new.get(key)
            if previous and (previous['source']!=jp or previous['project_donor']!=cn):
                # Different input paths must never silently share reviewed output state.
                new.pop(key)
            row=new.setdefault(key,{'source':jp,'edits':[],'message':'待核验 · 中文供图已配对','project_donor':cn})
            record=(registrations or {}).get(jp,row.get('project_registration'))
            if record!=row.get('project_registration'):
                for field in ('registered','return','output','quick_output'):row.pop(field,None)
                for e in row['edits']:e['approved']=False
            row.update(project_pair=pair,project_registration=record)
            self._migrate_project_edits(row)
        self._project_context=root;self.dest=root;self.pages=new
        self._rebuild_queue()
        if focus_target is not None:
            focus=Path(focus_target).resolve()
            k=focus.stem.casefold()
            if k in self.pages and self.pages[k]['source']==focus:self.book.setCurrentItem(self.pages[k]['item'])
        self._set_project_ui()
        if not same_root:
            self.read_project_reviews()
        row=self.current()
        self.view.setCurrentIndex(2 if row and row.get('registered') else 0)
        self._place_sfx_checkbox()
        self.page_changed();self.say(f'工作区已加入 {len(jobs)} 对中日页；原图不会覆盖。')
        return True

    def detach_project_pairs(self, *_):
        if self._project_context is None:return True
        if self._task is not None:return False
        self.dest,self.pages,index=self._standalone or (None,{},-1)
        self._standalone=None;self._project_context=None
        self._rebuild_queue()
        if 0<=index<self.book.count():self.book.setCurrentRow(index)
        self._set_project_ui();self._place_sfx_checkbox();self.view.setCurrentIndex(0);self.page_changed()
        return True

    def pick_paired_project(self):
        folder=QFileDialog.getExistingDirectory(self,'选择已解压的 Folirina 配准工程',str(self.dest or ''))
        if not folder:return
        try:
            pairs,regs=roundtrip_project.local_web_project(folder)
            self.open_project_pairs(pairs,Path(folder)/'output'/'text_layer_replace',registrations=regs)
        except (ValueError,OSError,KeyError,TypeError) as exc:self.say(str(exc))

    def read_project_reviews(self):
        for row in self.pages.values():
            try:
                if not self.review_path(row).is_file():continue
                row['meta']=service.manual_meta(row['source'])
                self.load_review_state(row)
            except (ValueError,OSError):
                row['message']='复核未恢复 · 原图无法读取'
                self.paint_queue(row['source'].stem.casefold())
        self.page_changed()

    def prepare_pairs(self,batch=False):
        row=self.current()
        chosen=self.pages.items() if batch else ([(self.book.currentItem().data(ITEM_ROLE),row)] if row else [])
        config=self.studio.state.config.model_copy(deep=True)
        jobs=[(key,(r['project_pair'],config,r.get('project_registration')))
              for key,r in chosen if r.get('project_pair') and not r.get('registered')]
        if jobs:self.begin('pair_prepare',jobs)
        else:self.say('已准备完成，或还没有可准备的中日页面。')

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

    def reset_standalone(self):
        if self._task is not None or self._project_context is not None:
            raise ValueError('请先结束任务或退出中日替换。')
        self.end_draw()
        self._live_debounce.stop()
        self._live_ink=None;self._live_history=[];self._live_undo_pending=False
        self._live_initial_key=None
        if self._reading_mode:self.toggle_focus()
        self._area_proposal=()
        self._loaded_preview_paths=None
        self._region_page_context=None
        self._saved_page_cursor=None
        self.canvas._preview_cache.clear()
        self.book.blockSignals(True)
        try:self.book.clear();self.pages={};self.dest=None
        finally:self.book.blockSignals(False)
        self._workspace_caption()
        self.view.setCurrentIndex(0)
        self.page_changed()

    def new_workspace(self):
        if self._task is not None or self._project_context is not None:return
        name,ok=QInputDialog.getText(self,'新建项目 · 提取与回贴',
                                   '项目名称（旧工作区保留在磁盘上）')
        if not ok or not name.strip():return
        try:
            directory=ws.create(self._workspace_root(),name.strip())
            self.reset_standalone()
            self.set_destination(directory)
            self.say('已新建提取与回贴工作区：'+str(directory))
        except (ValueError,OSError) as exc:self.say('无法新建工作区：'+str(exc))

    def pick_originals(self):
        paths,_=QFileDialog.getOpenFileNames(self,'导入漫画原图（可多选，任意张数）',str(self.settings.value('source_directory','')),IMAGE_FILTER)
        if paths:
            self.settings.setValue('source_directory',str(Path(paths[0]).parent))
            added=self.add_paths(sorted(paths,key=lambda x:_natural_key(Path(x))))
            if added:self.book.setCurrentItem(self.pages[added[0]]['item'])

    def pick_folder(self):
        folder=QFileDialog.getExistingDirectory(self,'批量添加原图文件夹',str(self.settings.value('source_directory','')))
        if folder:
            try:
                self.settings.setValue('source_directory',str(Path(folder).parent))
                added=self.add_paths(service.image_files(folder),project_name=Path(folder).name)
                if added:self.book.setCurrentItem(self.pages[added[0]]['item'])
            except OSError as e:self.say(str(e))

    def dragEnterEvent(self,event):
        urls=event.mimeData().urls() if event.mimeData() else []
        if urls and any(u.isLocalFile() for u in urls):event.acceptProposedAction()
        else:event.ignore()

    def dropEvent(self,event):
        paths=[]
        for url in event.mimeData().urls():
            if not url.isLocalFile():continue
            local=Path(url.toLocalFile())
            if local.is_dir():
                try:paths.extend(service.image_files(local))
                except Exception:pass
            elif local.is_file():paths.append(local)
        if not paths:event.ignore();return
        event.acceptProposedAction()
        added=self.add_paths(sorted(paths,key=lambda x:_natural_key(Path(x))))
        if added:self.book.setCurrentItem(self.pages[added[0]]['item'])

    def _install_sources(self,paths,*,initial_index=0):
        added=[]
        for p in paths:
            key=p.stem.casefold()
            item=QListWidgetItem()
            item.setData(ITEM_ROLE,key);self.book.addItem(item)
            self.pages[key]={'source':p,'item':item,'edits':[],'message':'待检测'}
            self.paint_queue(key)
            added.append(key)
        if self.book.currentRow()<0 and self.book.count():self.book.setCurrentRow(max(0,min(initial_index,self.book.count()-1)))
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
        valid.sort(key=natural_key)  # any number of originals, natural order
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
        self.queue_filter.update_row(key)

    def set_destination(self,path):
        path=Path(path).expanduser().resolve()
        if self._task is not None or self._project_context is not None:
            raise ValueError('请先结束任务或退出中日替换。')
        payload=ws.read_manifest(path)
        if self.dest!=path and self.pages:
            if (payload and payload['pages']) or service.workspace_originals(path):
                raise ValueError('目录已有原图，请回到「工作区 → 提取与回贴」打开该项目；不能覆盖已有队列。')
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
        else:self.model_label.setText('本机未找到 Koharu。检测时会安装当前模型；手动画框不必先下载。')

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

    def _workspace_switch_barrier(self):
        if self.clean_repair_active():
            return '请先点「确认修复」，再切换工作区。'
        if self._task is not None and self._mode=='restore_workspace':
            return ''  # This task only reads; it can stop between pages.
        if self._task is not None or self.studio._busy_running():
            return '请先停止或等待当前写入任务完成，再切换工作区。'
        if not self._can_navigate_pages():
            return '当前译字位置正在保存，请稍后再切换工作区。'
        return ''

    def pick_portable_workspace(self):
        if reason:=self._workspace_switch_barrier():
            self.say(reason);return False
        parked=(self._standalone or (None,))[0]
        recent=self.settings.value('destination','')
        last=parked if self._project_context is not None else self.dest
        last=Path(last or str(recent or (self._workspace_root()/ws.GROUP))).expanduser()
        start=last.parent if last.is_dir() and last.name!=ws.GROUP else self._workspace_root()
        v=QFileDialog.getExistingDirectory(self,'打开提取与回贴工作区',str(start))
        if not v:return False
        try:return self.open_portable_workspace(Path(v),confirm=True)
        except (OSError,ValueError) as e:self.say(str(e));return False

    def open_portable_workspace(self,path,*,confirm=False):
        if reason:=self._workspace_switch_barrier():
            raise ValueError(reason)
        root=ws.resolve_project_folder(path)
        source=ws.read_queue(root)
        selected_index=ws.resume_index(root,source)
        if confirm and self.pages and (root!=self.dest or self._project_context is not None):
            ok=QMessageBox.question(self,'切换工作区',f'切换到「{root.name}」？当前项目的磁盘文件不变。',
                                   QMessageBox.StandardButton.Yes|QMessageBox.StandardButton.No,QMessageBox.StandardButton.No)
            if ok!=QMessageBox.StandardButton.Yes:return False
        # A modal confirmation can process pending worker callbacks.
        if reason:=self._workspace_switch_barrier():
            raise ValueError(reason)
        if self._task is not None:
            if root==self.dest and not self._task.isInterruptionRequested():
                self.say(f'正在读取「{root.name}」。')
                return True
            self._queued_workspace=root
            self._task.requestInterruption()
            self.say(f'正在停止读取；当前页读取完后切换到「{root.name}」。')
            return True
        if self._project_context is not None and not self.detach_project_pairs():
            return False
        self.reset_standalone()
        self.set_destination(root)
        # Suppress transient row-zero selection until the saved page is set.
        previous=self.book.blockSignals(True)
        try:
            self._install_sources(source,initial_index=selected_index)
            if source:self.book.setCurrentRow(selected_index)
        finally:self.book.blockSignals(previous)
        self.queue_filter.refresh()
        if self.book.currentItem() is not None:
            self.book.scrollToItem(self.book.currentItem(),QAbstractItemView.ScrollHint.EnsureVisible)
        self.page_changed()
        raw=self.settings.value('recent_workspaces',[],type=list)
        paths=[str(root)]+[p for p in raw if isinstance(p,str) and p!=str(root)]
        self.settings.setValue('recent_workspaces',paths[:20])
        remember=getattr(self.studio,'workspace_remember_extract',None)
        if callable(remember):
            remember(root)
        if source:self.read_exports()
        else:self.say('空工作区已打开，可继续导入原图。')
        return True

    def read_exports(self, *, only_key=None):
        if self._project_context is not None:
            self.read_project_reviews();return
        if not self.dest:
            self.say('请先从「工作区 → 提取与回贴」双击打开项目，再读取导出清单。');return
        if not self.pages:
            self.say('请先导入原图或添加原图文件夹，再读取对应清单。');return
        found=0; invalid=0; drafts=0; ready=0
        items=self.pages.items() if only_key is None else ((only_key,self.pages[only_key]),)
        if only_key is not None:
            row=self.pages[only_key]
            # This action restores one page after an explicit undo.
            loader=RestoreState(self.dest,self.sfx_checkbox.isChecked())
            loader.restore_page(only_key,row)
            self.paint_queue(only_key)
            self._show_restored_view()
            self.page_changed()
            return
        for row in self.pages.values():
            row['message']='正在读取…'
        self.book.setUpdatesEnabled(False)
        try:
            for key in self.pages:self.paint_queue(key)
        finally:
            self.book.setUpdatesEnabled(True)
        self.begin('restore_workspace',[(key,(row['source'],self.sfx_checkbox.isChecked()))
                                        for key,row in self.pages.items()])

    def _show_restored_view(self):
        if self.current():
            row=self.current()
            self.view.setCurrentIndex(3 if self._result_preview_path(row) else
                                      2 if row.get('registered') else
                                      (0 if self.mark_origins.isChecked() or not row.get('export') else 1))
    def _draft_path(self,row):
        return service.workspace_path(self.dest,Path('检测草稿')/f"{row['source'].stem}.json")

    def _save_draft(self,row,*,allow_registered=False):
        if not self.dest or row.get('project_pair') or (row.get('registered') and not allow_registered) or row.get('export'):return
        try:
            meta=self._export_meta(row)
            # Preserve the two independent shapes and the selection style only.
            # Drafts cannot grant permission to paste, even if a file was edited.
            for r,e in zip(meta['regions'],row['edits']):
                r['donor_shape']=e['donor']
                r['recommended_mode']=e['kind']
                r['color']=e['color']
                r['ink_style']=e.get('ink_style','auto')
            if row.get('intentional_empty'):meta['intentional_empty']=True
            service.save_document(self._draft_path(row),meta)
        except (OSError,ValueError,KeyError,TypeError) as exc:
            self.say('未能保存草稿，请先导出再切换工作区：'+str(exc))

    def _forget_draft(self,row):
        if self.dest and not row.get('project_pair'):
            self._draft_path(row).unlink(missing_ok=True)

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
            self.say(f'已保存 {n} 页复核。可从「工作区 → 提取与回贴」双击该项目继续。')
        except (ValueError,OSError) as exc:self.say(f'无法保存：{exc}')

    def save_row_review(self,row):
        root=self.dest.resolve()
        ret=Path(row['return']).resolve()
        field={'return_rel':ret.relative_to(root).as_posix()} if ret.is_relative_to(root) else {'return_path':str(ret)}
        review=dict(source_sha256=row['meta']['source_sha256'],**field,
                    aligned_sha256=row['registered']['aligned_sha256'],
                    return_sha256=row['registered']['return_sha256'],
                    metrics=row['registered']['metrics'],edits=row['edits'],regions=row['meta']['regions'])
        if row.get('project_pair'):
            paired=row['meta'].get('paired_detection')
            if isinstance(paired,dict) and paired.get('revision')==2:review['paired_detection']=paired
            quick=self._quick_current(row)
            if row.get('quick_mode') in ('local_mask_direct','lama_independent_layer','smart_direct','mr_compat_direct') and quick and Path(quick).is_file() and Path(quick).resolve().is_relative_to(root):
                review['paired_mask_preview_rel']=Path(quick).resolve().relative_to(root).as_posix()
                review['paired_mask_preview_sha256']=sha(Path(quick))
        if not row.get('project_pair'):
            review['direct_unchecked']=bool(row.get('direct_unchecked'))
            review['direct_excluded']=sorted(row.get('direct_excluded',set()) & self._direct_eligible(row).keys())
            review['restore_excluded_original']=bool(row.get('restore_excluded_original'))
            from . import roundtrip_translation_brush as brush
            payload=brush.from_record(row,row['registered'],row['meta']['width'],row['meta']['height'])
            if payload and payload['actions']:review['translation_brush']=payload
            else:row.pop('translation_brush',None)
            result_brush=brush.from_record(row,row['registered'],row['meta']['width'],row['meta']['height'],field='result_brush')
            if result_brush and result_brush['actions']:review['result_brush']=result_brush
            else:row.pop('result_brush',None)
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

    edit_rows=staticmethod(RestoreState.edit_rows)
    _migrate_project_edits=staticmethod(RestoreState._migrate_project_edits)
    _export_meta=staticmethod(RestoreState._export_meta)
    _direct_eligible=staticmethod(RestoreState._direct_eligible)
    _is_white_return=staticmethod(RestoreState._is_white_return)
    _restore_imported_clean=RestoreState._restore_imported_clean
    _restore_early_path=RestoreState._restore_early_path

    def load_review_state(self,row):
        RestoreState.load_review_state(self,row)
        self.paint_queue(row['source'].stem.casefold())

    def install_export(self,key,meta,p):
        row=self.pages[key]
        keep=self._can_keep_return_on_export(row,meta)
        ret,reg=row.get('return'),row.get('registered')
        direct=row.get('direct_unchecked',True)
        RestoreState._install_export_state(self,row,meta,p)
        if keep:
            row.update(registered=reg,direct_unchecked=direct,
                       message='译图配准已保留 · 可继续回贴')
            row['return']=ret
        self.paint_queue(key)

    @staticmethod
    def _can_keep_return_on_export(row,meta):
        reg=row.get('registered') or {}
        if not white_return_for_paste(reg.get('metrics')) or not row.get('return'):
            return False
        try:
            return (bool(meta.get('source_sha256'))
                    and service.sha(row['source'])==meta['source_sha256']
                    and service.sha(row['return'])==reg['return_sha256']
                    and service.sha(reg['path'])==reg['aligned_sha256'])
        except (OSError,KeyError,TypeError,ValueError):
            return False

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
                self.say('本机还没有 Koharu。开始检测时会安装当前选用的 Koharu 模型。')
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
        if self._project_context is not None:
            if not row.get('registered'):
                self.say('先核验并载入中文页。');return
            if (row.get('edits') or row.get('export')) and not self.confirm_redetect():return
            self.begin('pair_detect',[(key,(row['source'],row['registered']['path'],self.sfx_checkbox.isChecked()))])
        else:
            if (row.get('edits') or row.get('export')) and not self.confirm_redetect():return
            if not self._ensure_output_dir(row['source']):return
            self.begin('detect',[(key,(row['source'],self.sfx_checkbox.isChecked(),self.detect_clean_checkbox.isChecked(),self.glyph_clean_checkbox.isChecked(),self.native_clean_checkbox.isChecked()))])

    def confirm_redetect(self):
        from .gui_dialogs import confirm_action
        return confirm_action(
            self,'重跑检测',
            '本页手动框和审核记录会被新检测替换；旧导出对应的译图可能无法配准，请按新导出重新回传。继续？',
            confirm_text='继续重新检测',cancel_text='取消',destructive=True,
        )

    def start_detect_batch(self):
        if self._project_context is not None:
            jobs=[(k,(r['source'],r['registered']['path'],self.sfx_checkbox.isChecked())) for k,r in self.pages.items()
                  if r.get('registered') and not r.get('edits')]
            if jobs and self._ensure_detector():self.begin('pair_detect',jobs)
            elif not jobs:self.say('先准备中日页；已存在复核框的页面不会批量覆盖。')
            return
        include_sfx=self.sfx_checkbox.isChecked()
        jobs=[(k,(r['source'],include_sfx,self.detect_clean_checkbox.isChecked(),self.glyph_clean_checkbox.isChecked(),self.native_clean_checkbox.isChecked())) for k,r in self.pages.items() if not (r.get('meta') or {}).get('detection_attempted') and not (r.get('meta') or {}).get('regions') and not r.get('edits')]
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

    def _pending_guide_rows(self):
        if self.dest is None or self._project_context is not None:
            return []
        # Validate both directories once, rather than walk/resolve the whole
        # workspace for each pair on every table change. The export worker
        # independently validates each path again before any write.
        candidates=[(key,row) for key,row in self.pages.items()
                    if row.get('source') and row.get('export') and row.get('meta')]
        if not candidates:return []
        def index(directory):
            try:
                return {p.name:p.is_symlink() for p in directory.iterdir()}
            except FileNotFoundError:
                return {}
        try:
            images=index(ws.artifact_directory(self.dest,'09_白底翻译图'))
            notes=index(ws.artifact_directory(self.dest,'09_白底翻译图',records=True))
        except (OSError,ValueError):
            # Report unsafe directories through the existing worker checks.
            return candidates
        pending=[]
        for key,row in candidates:
            stem=Path(row['source']).stem
            image=f'{stem}.png';note=f'{stem}-翻译说明.txt'
            if images.get(image,False) or notes.get(note,False) or (image not in images and note not in notes):
                pending.append((key,row))
        return pending

    def export_translation_guides_batch(self):
        if self._task is not None or self._project_context is not None:
            return
        rows=self._pending_guide_rows()
        if not rows:
            self.say('没有待导出的白底图；请先导出透明图，已有白底图不会覆盖。')
            return
        eligible=sum(bool(r.get('source') and r.get('export') and r.get('meta')) for r in self.pages.values())
        jobs=[(key,(row['source'],copy.deepcopy(row['meta']),None,False)) for key,row in rows]
        self.begin('guide_export',jobs)
        if self._task is not None:
            self._guide_batch=True
            self._guide_batch_skipped=eligible-len(rows)

    def _eligible_for_guide_refresh(self,row):
        if not row.get('source'):
            return False
        if row.get('edits'):
            return self._eligible_for_transparent_export(row)
        return bool(row.get('export') and row.get('meta'))

    def refresh_all_translation_guides(self):
        if self._task is not None or self._project_context is not None:
            return
        rows=[(key,row) for key,row in self.pages.items() if self._eligible_for_guide_refresh(row)]
        if not rows:
            self.say('没有可导出的页面；请先检测或手动画框。')
            return
        if not self._ensure_output_dir(rows[0][1]['source']):
            return
        sfx=self.sfx_checkbox.isChecked()
        jobs=[(key,(copy.deepcopy({k:row[k] for k in ('source','edits','meta') if k in row}),sfx))
              for key,row in rows]
        self.begin('guide_refresh_all',jobs)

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
            path=ws.artifact_directory(self.dest,'09_白底翻译图')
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
        keep=((row.get('registered') or {}).get('metrics',{}).get('origin')=='same_name_preview')
        for field in (('output',) if row.get('project_pair') else ('export','return','registered','output')):
            if not keep or field not in ('return','registered'):row.pop(field,None)
        for edit in row.get('edits',[]):
            if edit.pop('whole_area',None):edit['approved']=False
            edit.pop('whole_area_scope',None)
            edit.pop('auto_covered',None)
            edit.pop('auto_group',None)
        self._save_draft(row)
        self._restore_early_path(row)

    def pick_returns(self, checked=False, *, folder=False):
        if not self.dest or self._task is not None or self._project_context is not None or self.clean_repair_active():return
        start=self._return_start_dir()
        if folder:
            directory=QFileDialog.getExistingDirectory(self,'批量导入译图 · 选择文件夹',start)
            if not directory:return
            try:paths=service.image_files(directory)
            except OSError as exc:self.say('无法读取译图文件夹：'+str(exc));return
        else:
            paths,_=QFileDialog.getOpenFileNames(self,'批量导入译图 · 选择多个文件',start,IMAGE_FILTER)
            if not paths:return
            directory=str(Path(paths[0]).parent)
        self.settings.setValue('return_directory',directory)
        self.import_returns(paths)

    def pick_return_manifest(self):
        if not self.dest or self._task is not None or self._project_context is not None or self.clean_repair_active():return
        path,_=QFileDialog.getOpenFileName(
            self,'选择译图对应清单（JSON：译图文件名 → 原图文件名；与译图放在同一文件夹）',
            self._return_start_dir(),'JSON (*.json)')
        if not path:return
        file=Path(path)
        try:
            if file.stat().st_size>1_000_000:raise ValueError('清单超过 1 MB。')
            def unique_pairs(pairs):
                result={}
                for key,value in pairs:
                    if key in result:raise ValueError(f'清单含重复的译图名称：{key}')
                    result[key]=value
                return result
            def basename(name):
                return isinstance(name,str) and bool(name.strip()) and name not in ('.','..') and '/' not in name and chr(92) not in name
            mapping=json.loads(file.read_text(encoding='utf-8-sig'),object_pairs_hook=unique_pairs)
            if not isinstance(mapping,dict) or not mapping or not all(
                basename(k) and basename(v) and Path(k).suffix.lower() in service.SUFFIXES for k,v in mapping.items()):
                raise ValueError('清单须为非空 JSON 对象，格式如 {"译图.jpeg":"i-0010.jpg"}；不可使用路径。')
        except (OSError,ValueError) as exc:self.say('无法读取译图清单：'+str(exc));return
        self.settings.setValue('return_directory',str(file.parent))
        self.import_returns([file.parent/name for name in mapping],mapping=mapping)

    def import_returns(self,paths,*,mapping=None):
        if not self.dest or self._task is not None or self._project_context is not None or self.clean_repair_active():return
        originals=[r['source'] for r in self.pages.values()]
        unique_paths=set()
        candidates={}
        issues=[]
        for raw in paths:
            path=Path(raw)
            try:
                if path.is_symlink() or not path.is_file() or path.suffix.lower() not in service.SUFFIXES:
                    issues.append(f'{path.name}：不是可用的图片文件。')
                    continue
                identity=path.resolve()
                if identity in unique_paths:continue
            except OSError as exc:issues.append(f'{path.name}：无法读取。{exc}');continue
            unique_paths.add(identity)
            # Resolve each name against the full queue first. Multiple returns
            # claiming the same page require an explicit single-page choice.
            if mapping is None:
                exact=[src.stem.casefold() for src in originals if service.exact_return_name(path,src)]
                matches=exact or list(service.matches([path],originals))
            else:
                target=mapping[path.name].casefold()
                matches=[src.stem.casefold() for src in originals
                         if target in (src.stem.casefold(),src.name.casefold())]
            if len(matches)!=1:
                issues.append(f'{path.name}：没有唯一对应的原图。' + ('请核对清单。' if mapping is not None else '页码不明的译图可用对应清单导入。'))
                continue
            key=matches[0]
            candidates.setdefault(key,[]).append(path)
        matched={}
        for key,files in candidates.items():
            row=self.pages[key]
            # A later selection for the same page replaces the earlier one.
            matched[key]=files[-1]
        if not matched:
            self.say(f'没有可配准的译图 · {len(issues)} 项未导入。' if issues else '所选文件夹顶层没有可导入的图片。')
            if issues:self._show_return_batch_issues(issues)
            return
        self._return_batch={'total':len(matched),'skipped':len(issues),'issues':issues,'fallback':0,
                            'names':{key:path.name for key,path in matched.items()}}
        self.align_matches(matched)
        if self._task is None:self._return_batch=None

    def _show_batch_import_issues(self,title,summary,issues):
        # Keep the report bounded and non-modal: a large batch must never leave
        # the main editor inaccessible behind a native QMessageBox.
        issues=list(issues or [])
        visible=[]
        for issue in issues[:80]:
            text=str(issue)
            visible.append(text if len(text)<=600 else text[:597]+'...')
        omitted=len(issues)-len(visible)
        if omitted:visible.append(f'…另有 {omitted} 项未显示。')

        previous=getattr(self,'_batch_issue_dialog',None)
        if previous is not None:
            try:previous.close()
            except RuntimeError:pass
        dialog=QDialog(self)
        self._batch_issue_dialog=dialog
        dialog.setWindowTitle(title)
        dialog.setWindowModality(Qt.WindowModality.NonModal)
        dialog.setModal(False)
        dialog.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
        dialog.resize(680,460)
        layout=QVBoxLayout(dialog)
        heading=QLabel(summary,dialog)
        heading.setWordWrap(True)
        layout.addWidget(heading)
        report=QPlainTextEdit(dialog)
        report.setReadOnly(True)
        report.setPlainText('\n'.join(visible))
        layout.addWidget(report,1)
        buttons=QDialogButtonBox(QDialogButtonBox.StandardButton.Close,dialog)
        buttons.rejected.connect(dialog.close)
        buttons.button(QDialogButtonBox.StandardButton.Close).clicked.connect(dialog.close)
        layout.addWidget(buttons)
        dialog.destroyed.connect(lambda *_: setattr(self,'_batch_issue_dialog',None)
                                 if getattr(self,'_batch_issue_dialog',None) is dialog else None)
        dialog.show()
        dialog.raise_()

    def _show_return_batch_issues(self,issues):
        self._show_batch_import_issues('批量导入译图',f'{len(issues)} 组未导入或未通过配准。',issues)

    def pick_one_return(self):
        if self._project_context is not None:
            self.prepare_pairs();return
        row=self.current()
        if not row:return
        if not self._ensure_output_dir(row['source']):return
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
            inside=ws.artifact_directory(self.dest,'02_导入回传')
            inside.mkdir(parents=True,exist_ok=True)
            return str(inside)
        return str(self.dest) if self.dest else str(self.current()['source'].parent) if self.current() else ''

    def align_matches(self,matched):
        if not self.dest:
            self.say('先选择工作目录，再进行配准。');return
        jobs=[]; donor_only_blocked=0
        for key,path in matched.items():
            row=self.pages.get(key)
            if not row:continue
            path=Path(path)
            if not path.is_file():continue
            exact=service.exact_return_name(path,row['source']) and sum(
                service.exact_return_name(path,other['source']) for other in self.pages.values())==1
            try:
                meta=row.get('meta') or (self._export_meta(row,include_sfx=self.sfx_checkbox.isChecked())
                                        if row.get('edits') else service.manual_meta(row['source']))
            except (OSError,ValueError) as exc:
                self.say('无法读取原图：'+str(exc));continue
            if any(r.get('donor_only') for r in meta['regions']):
                donor_only_blocked+=1;continue
            jobs.append((key,(row['source'],path,copy.deepcopy(meta),exact)))
        if not jobs:
            self.say('已有独立译字层，请先还原该层的位置并删除，再导入新的译图。' if donor_only_blocked else '匹配到的原图还没有透明导出清单。');return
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
        if row.get('project_pair'):
            if any(e.get('kind')!='lama_ink' for e in selected):return None
            data['workflow']='unified_lama'
        return key,(row['source'],row['return'],copy.deepcopy(row['registered']),data,selected)

    def start_single_swap(self):
        row=self.current();edit=self.active_edit()
        if not row or not edit or not row.get('project_pair') or not row.get('registered'):
            self.say('先核验中日配对，选中要修复的一个区域。');return
        self.begin('pair_single',[(self.book.currentItem().data(ITEM_ROLE),
            (row['source'],row['project_donor'],copy.deepcopy(row['registered']),
             copy.deepcopy(row['meta']),copy.deepcopy(edit),copy.deepcopy(row['edits']),row.get('output')))])

    def _pair_outline_ready(self):
        row=self.current();edit=self.active_edit()
        if not row or not edit or not row.get('project_pair') or not row.get('registered') or self._task is not None:
            return False
        if row.get('quick_mode')=='mr_compat_direct':return False
        if edit.get('no_paste') or edit.get('focus_review'):return False
        if self.pair_mask_selected.isChecked() and not edit.get('approved'):return False
        meta=row.get('meta') or {}
        if meta.get('paired_detection',{}).get('revision')!=2:return False
        r=next((r for r in meta.get('regions',[]) if r.get('id')==edit.get('id')),None)
        return bool(r and r.get('cleanup_glyph_mask') and r.get('donor_glyph_mask'))

    def _sync_pair_outline(self,*,force=False):
        project=self._project_context is not None
        self.pair_outline_panel.setVisible(project)
        row=self.current();edit=self.active_edit()
        context=(id(row),edit.get('id')) if row and edit else None
        if force or context!=self._pair_outline_context:
            self._pair_outline_context=context
            old=self.pair_outline_px.blockSignals(True)
            v=(edit or {}).get('white_outline_px')
            self.pair_outline_px.setValue(-1 if v is None else int(v))
            self.pair_outline_px.blockSignals(old)
        ready=project and self._pair_outline_ready()
        for w in (self.pair_outline_px,self.pair_outline_apply_btn,self.pair_outline_thin_btn,self.pair_outline_thick_btn,self.pair_outline_enhance_btn,self.pair_outline_none_btn,self.pair_outline_auto_btn):
            w.setEnabled(ready)
        if project:self.pair_outline_hint.setText(
            '仅本框字层；同一清底蒙版可直接复用，无需重跑 LaMa。' if ready
            else '请核验配对、检测并选中有效框；仅勾选模式下需先勾选此框。')

    def _pair_outline_draft_changed(self,_value):
        if self._pair_outline_ready():
            self.pair_outline_hint.setText('调整完成后点应用白边；清底与其他框保持不变。')

    def apply_pair_outline(self):
        width=self.pair_outline_px.value()
        self.apply_pair_outline_width(None if width<0 else width)

    def apply_pair_outline_width(self,width):
        if not self._pair_outline_ready():
            self.say('请先选中已核验的译字框，再调整白边。');return
        if width is not None and (type(width) is not int or not 0<=width<=16):
            self.say('白边宽度应为自动或 0–16 原图像素。');return
        row=self.current();edit=self.active_edit()
        self.checkpoint(row)
        edit['white_outline_px']=width
        self._sync_pair_outline(force=True)
        # This launches a fresh layer composition; the clean-plate cache is
        # reused only if the exact source mask and input hashes still match.
        self.start_paired_quick(direct=True,smart_direct=row.get('quick_mode')=='smart_direct',lama_layer=row.get('quick_mode')!='smart_direct',pixel_faithful=bool(row.get('quick_pixel_faithful')))

    def start_paired_mask_preview(self):
        self.start_paired_quick(direct=True,smart_direct=True)

    def start_paired_pixel_faithful(self):
        self.pair_mask_strong_face.setChecked(False)
        self.pair_mask_legacy_gray.setChecked(False)
        self.pair_mask_high_contrast.setChecked(False)
        self.start_paired_quick(direct=True,smart_direct=True,pixel_faithful=True)

    def start_paired_mr_direct(self):
        row=self.current()
        if not row:return
        if self.pair_mask_selected.isChecked() or any(e.get('no_paste') for e in row.get('edits',[])):
            self.say('MR 为独立整页模式，不会绕过禁贴区域或选中框限制；请使用其它模式。');return
        self.start_paired_quick(direct=True,mr_compat=True)

    def start_paired_legacy_mask_preview(self):
        self.start_paired_quick(direct=True)

    def start_paired_lama_layer(self):
        self.start_paired_quick(direct=True,lama_layer=True)

    def start_paired_quick(self,*,direct=False,lama_layer=False,smart_direct=False,pixel_faithful=False,mr_compat=False):
        row=self.current()
        if not row or not row.get('project_pair'):return
        if not mr_compat and not row.get('edits') and not self._ensure_detector():return
        if not mr_compat and direct and row.get('edits') and (row.get('meta') or {}).get('paired_detection',{}).get('revision')!=2:
            self.say('旧检测没有完整的原／译字形蒙版。请先重新检测当前页（不会自动丢弃手动框）。');return
        cfg=self.studio.state.config.model_copy(deep=True)
        key=self.book.currentItem().data(ITEM_ROLE)
        self.begin('pair_quick',[(key,(row['project_pair'],cfg,copy.deepcopy(row.get('project_registration')),
           copy.deepcopy(row.get('registered')),copy.deepcopy(row.get('meta')),copy.deepcopy(row.get('edits',[])),direct,bool(self.pair_mask_selected.isChecked()),bool(self.pair_mask_high_contrast.isChecked()),lama_layer,smart_direct,bool(self.pair_mask_strong_face.isChecked()),bool(self.pair_mask_legacy_gray.isChecked()),bool(pixel_faithful),bool(mr_compat),bool(self.sfx_checkbox.isChecked())))])

    def _early_path(self,row):
        p=(row or {}).get('early_path')
        return p if p and Path(p).is_file() else None

    def _early_meta(self,row):
        return self._export_meta(row,include_sfx=self.sfx_checkbox.isChecked())

    def choose_clean_plate(self):
        row=self.current()
        if not row or self._task is not None or self._project_context is not None or self.clean_repair_active():return
        if not self._ensure_output_dir(row['source']):return
        choice,_=QFileDialog.getOpenFileName(self,'选择当前页清底整图',self.settings.value('clean_plate_dir',str(Path(row['source']).parent)), '清底图 (*.png *.jpg *.jpeg *.webp *.tif *.tiff)')
        if not choice:return
        chosen=Path(choice)
        self.settings.setValue('clean_plate_dir',str(chosen.parent))
        self._clean_batch=False
        self.begin('import_clean',[(self._clean_job(),(row['source'],chosen))])

    def choose_clean_plates(self, checked=False, *, folder=False):
        if not self.dest or not self.pages or self._task is not None or self._project_context is not None or self.clean_repair_active():return
        previous=str(self.settings.value('clean_plate_dir',str(self.dest)))
        if folder:
            directory=QFileDialog.getExistingDirectory(self,'批量导入清底图 · 选择文件夹',previous)
            if not directory:return
            # Do not descend into other books, workspace caches or backup directories.
            try:selected=service.image_files(directory)
            except OSError as exc:self.say('无法读取清底文件夹：'+str(exc));return
        else:
            selected,_=QFileDialog.getOpenFileNames(self,'批量导入清底图 · 选择多个文件',previous,IMAGE_FILTER)
            if not selected:return
            directory=str(Path(selected[0]).parent)
        self.settings.setValue('clean_plate_dir',directory)
        jobs,issues=imported_clean.match_batch({key:row['source'] for key,row in self.pages.items()},selected)
        if not jobs:
            self.say('没有找到可按文件名配对的清底图。'+(issues[0] if issues else ''))
            if issues:self._show_clean_batch_issues(issues)
            return
        self._clean_batch_issues=list(issues)
        self._clean_batch=True
        self.begin('import_clean',jobs)
        if self._task is None:self._clean_batch=False

    def _show_clean_batch_issues(self, issues):
        self._show_batch_import_issues('批量导入清底图',f'{len(issues)} 项未导入，请核对文件名和尺寸。',issues)

    def _after_clean_plate_change(self,row):
        for field in ('clean_state','clean_signature','output','quick_output','quick_signature','direct_output','direct_output_signature','direct_feedback','ink_signature'):
            row.pop(field,None)
        if row.get('registered') and row.get('return'):
            try:self.save_row_review(row)
            except (OSError,ValueError):pass

    def clear_clean_plate(self):
        row=self.current()
        if (not row or not self.dest or self._task is not None
                or self._project_context is not None or self.clean_repair_active()):return
        if any(e.get('donor_only') for e in row['edits']):
            self.say('新增的独立译字层需要整页清底图。请先还原位置并删除独立译字层。');return
        try:imported_clean.clear(row['source'],self.dest)
        except (OSError,ValueError) as exc:
            self.say(f'无法取消使用清底图：{exc}');return
        self._restore_imported_clean(row)
        self._after_clean_plate_change(row)
        self.preview()
        self.configure_buttons()
        self.say('已取消使用手动清底图，原图和导入文件未删除。')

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

    def _page_cleanable(self,row,*,pending=False):
        return bool(row and self.dest and row.get('edits')
                    and not (row.get('imported_clean') or row.get('imported_clean_error'))
                    and (not pending or not row.get('early_path')))

    def start_page_clean(self):
        row=self.current()
        if not self._page_cleanable(row) or self._task is not None or self.clean_repair_active() or self._project_context is not None:return
        self._start_independent_clean([(self._clean_job(),row)])

    def start_batch_clean(self):
        if self._task is not None or self.clean_repair_active() or self._project_context is not None:return
        self._start_independent_clean([(k,row) for k,row in self.pages.items() if self._page_cleanable(row,pending=True)],batch=True)

    def _start_independent_clean(self,items,*,batch=False):
        native=self.native_clean_checkbox.isChecked()
        option=self.sfx_checkbox.isChecked() if native else self.glyph_clean_checkbox.isChecked()
        self._independent_batch=batch
        self.begin('native_clean' if native else 'detect_clean_again',
                   [(k,(r['source'],self._early_meta(r),option)) for k,r in items])

    def start_native_clean(self):
        row=self.current()
        if not row or self._task is not None or self._project_context is not None or self.clean_repair_active():return
        if row.get('imported_clean') or row.get('imported_clean_error'):
            self.say('当前页使用手动清底图；如要重新清底，请先取消使用。');return
        if not self._ensure_output_dir(row['source']):return
        self._independent_batch=False
        self.begin('native_clean',[(self._clean_job(),(row['source'],self._early_meta(row),self.sfx_checkbox.isChecked()))])

    def _toggle_direct_unchecked(self, enabled):
        enabled=True  # direct paste is the only mode
        row=self.current()
        if row is None or not self._is_white_return(row) or self._task is not None:return
        if not enabled and any(e.get('donor_only') for e in row['edits']):
            blocked=self.direct_unchecked.blockSignals(True)
            self.direct_unchecked.setChecked(True)
            self.direct_unchecked.blockSignals(blocked)
            self.say('独立译字层需要整页清底直接回贴。请先删除这些新增选区。');return
        row['direct_unchecked']=bool(enabled)
        self.queue_filter.update_row(self._clean_job())
        self.configure_buttons()
        self.refresh_table(self.table.currentRow())
        self.preview()
        if enabled:self.say('直接回贴不会逐框确认或检查重叠；成品另存。请核对气泡边线和漏字。')

    def _direct_edits(self,row):
        edits=copy.deepcopy(row['edits'])
        by_id={e['id']:e for e in edits}
        for key in row.get('direct_excluded',set()) & self._direct_eligible(row).keys():
            if key not in by_id:
                by_id[key]={'id':key}
                edits.append(by_id[key])
            by_id[key]['direct_excluded']=True
            if row.get('restore_excluded_original'):
                by_id[key]['restore_excluded_original']=True
        return edits

    def open_direct_selection(self):
        if not self.direct_pick_btn.isEnabled():return
        self._toggle_direct_unchecked(True)
        self.end_draw()
        self.view.setCurrentIndex(2)
        self._side_controls[1].setChecked(True)
        self.inspector_tabs.setCurrentIndex(0)
        self.overlay()
        self.say('首次默认全选。点图上的框或右侧复选框可切换；'+
                 ('橙虚线框恢复原日文区域。' if (self.current() or {}).get('restore_excluded_original')
                  else '橙虚线框不回贴译字；可开启「未勾选框恢复原日文」。'))

    def _toggle_restore_excluded_original(self,enabled):
        row=self.current()
        if row is None or not self._is_white_return(row) or self._task is not None:return
        row['restore_excluded_original']=bool(enabled)
        row.pop('clean_state',None);row.pop('clean_signature',None)
        self.queue_filter.update_row(self._clean_job())
        self.refresh_table(self.table.currentRow())
        self.configure_buttons()
        self.overlay()
        if self.dest and row.get('return') and row.get('registered'):
            try:self.save_row_review(row)
            except (ValueError,OSError) as exc:
                self.say(f'开关设置无法保存：{exc}');return
        if row.get('direct_excluded') and self._refresh_excluded_result(row):
            return
        self.say('已开启；取消勾选的框将恢复原图日文。' if enabled else '已关闭；使用原直接回贴选择方式。')

    def _refresh_excluded_result(self,row):
        # Existing results update in place through the same authenticated
        # direct-paste path. Keep the view the user is working in.
        output=row.get('direct_output')
        if not (row.get('direct_unchecked') and output and Path(output).is_file()
                and self._task is None and not self.clean_repair_active()):
            return False
        # The non-imported legacy path requires at least one eligible box.
        if (not row.get('imported_clean') and not row.get('restore_excluded_original')
                and not (self._direct_eligible(row).keys()-row.get('direct_excluded',set()))):
            return False
        self._exclude_refresh_view=self.view.currentIndex()
        self._exclude_refresh_cancelled=False
        self.start_direct_finish()
        if self._task is None:
            self._exclude_refresh_view=None
            return False
        return True

    def _exclusion_inflight(self):
        return bool(self._task is not None and getattr(self,'_mode',None)=='clean_direct_finish'
            and getattr(self,'_exclude_refresh_view',None) is not None
            and not getattr(self,'_exclude_refresh_cancelled',False)
            and not self.clean_repair_active())

    def _exclusion_selection(self,row):
        pending=getattr(self,'_queued_exclusion',None)
        return pending[1] if pending is not None and pending[0] is row else row.get('direct_excluded',set())

    def _set_direct_excluded(self,keys,*,selected=None,refresh=True):
        row=self.current()
        if not row or self.clean_repair_active():return
        new=set(keys)
        if self._task is not None:
            # Do not mutate the persisted review used by the in-flight
            # worker or give its result an incorrect selection signature.
            # Show and coalesce the latest requested selection separately;
            # after the current result commits, render the pending state.
            if self._exclusion_inflight():
                self._queued_exclusion=(row,new,selected)
                self.refresh_review_status();self.overlay()
                self.say('已记录后续选择；当前回贴完成后自动应用。')
            return
        if new==row.get('direct_excluded',set()):return
        row['direct_excluded']=new
        row.pop('clean_state',None);row.pop('clean_signature',None)
        self.queue_filter.update_row(self._clean_job())
        self.refresh_table(self.table.currentRow() if selected is None else selected)
        self.configure_buttons()
        self.overlay()
        if self.dest and row.get('return') and row.get('registered'):
            try:self.save_row_review(row)
            except (ValueError,OSError) as exc:
                self.say(f'本次选择有效，但无法保存复核：{exc}');return
        if refresh and row.get('restore_excluded_original'):
            self._refresh_excluded_result(row)

    def start_direct_finish(self):
        row=self.current()
        if (not row or not self._is_white_return(row)
                or self._task is not None or self.clean_repair_active()):return
        if (not row.get('imported_clean') and not row.get('restore_excluded_original')
                and not (self._direct_eligible(row).keys()-row.get('direct_excluded',set()))):
            self.say('没有勾选回贴框，成品未改动。');return
        if self._draw_kind=='translation_brush':self.end_draw()
        row['direct_unchecked']=True
        self.refresh_table(self.table.currentRow())
        state=self._current_clean(row)
        args=(state,) if state and state.get('direct') else (row['source'],row['return'],
              copy.deepcopy(row['registered']),copy.deepcopy(row['meta']),self._direct_edits(row))
        self.begin('clean_direct_finish',[(self._clean_job(),args)])

    def _start_first_paste_restore(self,undo=False):
        row=self.current()
        button=self.undo_first_paste_btn if undo else self.restore_first_paste_btn
        if not row or not button.isEnabled() or not self._can_navigate_pages() or self.studio._busy_running():return
        from .gui_dialogs import confirm_action
        if undo:
            title='撤销恢复初次回贴'
            detail=f'将 {row["source"].name} 恢复为上一次「恢复初次回贴」前的样子。若之后有新改动，不会覆盖。'
        else:
            title='恢复初次回贴'
            detail=(f'仅处理 {row["source"].name}。恢复首次直接回贴时的译字区域、字形、位置、笔刷及成品；'
                    '保留原图、导入译图、导入清底和检测/导出记录。没有匹配首次快照的旧项目将按原导出和当前配准输入重新生成默认回贴，'
                    '不会伪称精确恢复历史结果。当前状态将备份，可撤销。')
        if not confirm_action(self,title,detail,confirm_text='撤销恢复' if undo else '恢复本页'):return
        if self.current() is not row or not self._can_navigate_pages():return
        self.leave_live_ink();self.end_draw()
        self.begin('undo_first_paste' if undo else 'restore_first_paste',[(self._clean_job(),(
            row['source'],row['return'],copy.deepcopy(row['registered']),self.sfx_checkbox.isChecked()))])

    def restore_first_paste(self):
        self._start_first_paste_restore()

    def undo_first_paste(self):
        self._start_first_paste_restore(True)

    def _batch_direct_skip_reason(self,row):
        # Match the current-page direct workflow. Do not select by current
        # page, by ordinary approval, or by the presence of an old result.
        row=row or {}
        if not (row.get('registered') and row.get('return')):return '尚未导入并配准译图'
        if not self._is_white_return(row):return '不是白底译图回贴流程'
        if not (row.get('meta') and row.get('export')):return '缺少透明导出或区域清单'
        if row['meta'].get('workflow')=='unified_lama':return '属于中日替换流程'
        if row.get('imported_clean_error'):return '清底图记录需检查'
        if (not row.get('imported_clean') and not row.get('restore_excluded_original')
                and not (self._direct_eligible(row).keys()-set(row.get('direct_excluded',set())))):
            return '没有可回贴的框'
        return None

    def start_batch_direct_finish(self,*,pending_only=False):
        if self._task is not None or self.clean_repair_active() or self._project_context is not None:return
        if not self.dest or not self.pages:return
        if not self._can_navigate_pages():
            self.say('当前译字位置正在保存；保存完成后再一键直接回贴全部页。');return
        self.leave_live_ink()
        jobs=[];skipped={};current=[]
        for key,row in self.pages.items():
            reason=self._batch_direct_skip_reason(row)
            if reason is not None:
                skipped[key]=reason
                continue
            if (pending_only and row.get('direct_unchecked') and row.get('direct_output')
                    and Path(row['direct_output']).is_file()
                    and row.get('direct_output_signature')==clean_preview.ui_signature(row)):
                current.append(key)
                continue
            cached=self._current_clean(row)
            # Reuse only a current direct clean preview, never a reviewed preview.
            if cached is not None and cached.get('direct') and row.get('direct_unchecked'):
                args=(cached,)
            else:
                args=(row['source'],row['return'],copy.deepcopy(row['registered']),
                      copy.deepcopy(row['meta']),self._direct_edits(row))
            jobs.append((key,args))
        if not jobs:
            self.say(f'没有待更新的直接回贴页；{len(current)} 页已有当前成品。' if current else '没有可直接回贴的页面；先导入并配准白底译图、准备透明导出。')
            return
        # Plan without changing persisted flags. Only a completed page is
        # switched to direct mode; cancellation and failures leave flags alone.
        self._batch_direct_run=dict(scheduled=[k for k,_ in jobs],skipped=skipped,
                                    succeeded=[],failed={},review_errors={},current=current,pending_only=pending_only)
        self.begin('batch_direct_finish',jobs)
        if self._task is None:
            self._batch_direct_run=None;return
        for key,reason in skipped.items():
            self.pages[key]['message']='全部直接回贴跳过：'+reason
            self.paint_queue(key)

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
            self.start_page_clean()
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
        tag={'lama':'LaMa ','lama_ctx':'LaMa 宽上下文 ','koharu_native':'Koharu 原生消除 ','solid':'纯色 ','paper':'渐变补底 ','quick_heal':'自适应清底 ','backing':'白背衬清残字 ','restore_original':'恢复原像素 '}[method]+{'brush':'笔刷','polygon':'多边形','rectangle':'矩形'}[shape]
        self.clean_repair_btn.setText(tag+' ▾')
        self.clean_repair_label.setText(('自由修补中 · ' if free else '修复中 · ')+tag+(f' · 第 {self.table.currentRow()+1} 框' if not free and self.active_edit() else ''))
        self.clean_repair_btn.setEnabled(not busy)
        for b in (self.upload_btn,self.add_action,self.folder_action,self.new_workspace_btn,
                  self.import_project_btn,self.remove_btn,self.focus_btn,
                  self.reset_page_btn,self.undo_reset_page_btn,
                  self.reopen_btn,self.detect_btn,self.batch_detect_btn,self.detect_clean_checkbox,self.manual_clean_btn,self.batch_clean_btn,
                  self.export_btn,self.batch_export_btn,self.add_export_btn,self.single_return_btn,
                  self.guide_export_btn,self.guide_select_action,self.guide_batch_action,self.guide_all_action,self.guide_open_action,
                  self.return_btn,self.compose_btn,self.batch_compose_btn,self.auto_compose_btn,
                  self.ink_btn,self.clean_prepare_btn,self.clean_selected,self.clean_move_btn,self.clean_finish_btn,
                  self.direct_unchecked,
                  self.approve_all_btn,self.reset_box_btn,self.add_box_btn,self.brush_btn,
                  self.clear_box_btn,self.donor_box_btn,self.del_box_btn,self.undo_btn,
                  self.color_btn,self.kind,self.lama_style,self.no_paste_btn,self.whole_area_btn,
                  self.next_review_btn,self.next_ink_btn,self.save_btn,self.sfx_checkbox):
            b.setEnabled(False)

    def _clean_brush_width_changed(self,n):
        self.settings.setValue('cleanBrushWidth',int(n))
        if self._draw_kind=='cleanfix' and self.canvas.mode=='brush':
            self.canvas.set_live_brush_width(n)

    def _show_repair_section(self,key):
        """Switch section; leaving the brush section ends brush painting."""
        if getattr(self,'_draw_kind',None)=='translation_brush':
            brush_section='result' if getattr(self,'_brush_on_result',False) else 'translation'
            if key!=brush_section:
                self.exit_translation_brush()
        scroll,_=self.repair_sections[key]
        self.repair_stack.setCurrentWidget(scroll)
        self.repair_section_buttons[key].setChecked(True)
        self.repair_scroll=scroll
        self.repair_section_key=key

    def _arm_clean_repair(self):
        session=self._clean_repair_session
        row=self.current()
        if not session or row is not session['row'] or self._task is not None:return
        state=self._clean_repair_state(row)
        e=self.active_edit()
        self._side_controls[1].setChecked(True)
        self.inspector_tabs.setCurrentIndex(self.clean_tools_tab)
        self._show_repair_section('clean')
        self._draw_kind='cleanfix'
        shape=session['tool'][1]
        editable=bool(state and (session.get('free') or (e and e['id'] in state['prepared']['guards'])))
        self.canvas.set_mode(shape if editable else 'pan','clear')
        # The detector brush is a separate tool; re-arm the clean brush
        # with its persistent size after every preview and worker completion.
        self.brush_width.hide()
        if editable and shape=='brush':
            self.canvas.set_live_brush_width(self.clean_brush_width.value())
        self._sync_clean_repair_controls()

    def start_clean_draw(self,method,shape,*,free=False):
        row=self.current()
        if self._task is not None or not row or self._project_context is not None:return
        imported=row.get('imported_clean') or row.get('imported_clean_error')
        imported_paper=bool(imported and free and method=='paper')
        quick=bool(free and method=='quick_heal')
        native_brush=bool(free and method=='koharu_native')
        direct_lama=bool(free and method in {'lama','lama_ctx'} and
                         (self._current_clean(row) or {}).get('direct'))
        if imported and (free and not imported_paper and not quick and not direct_lama and not native_brush):
            self.say('手动清底图支持自适应笔刷、渐变补底，以及已确认清底预览上的 LaMa/Koharu 修补。')
            return
        try:
            late=self._current_clean(row)
            late_free=bool((quick and late) or imported_paper or (native_brush and (imported or late))
                           or (free and late and late.get('direct') and method in {'lama','lama_ctx'}))
            if late_free:
                if not late:
                    self.say('请先生成回贴清底预览，再使用自由清底笔刷。')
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
        was_brush=getattr(self,'_draw_kind',None) in ('translation_brush','restore_original','add_donor_only')
        self.end_draw()
        if was_brush:
            self._sync_translation_brush();self.overlay()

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
        owners={}
        try:
            receipt=json.loads(service.workspace_sidecar(self.dest,output).read_text(encoding='utf-8'))
            boxes={r['id']:r.get('layout_xyxy') for r in receipt['regions']
                   if r.get('mode') in {'layered_ink','unchecked_white_layer'}}
            owners={k:v for k,v in receipt.get('duplicate_caption_layers',{}).items() if v in boxes}
        except (ValueError,OSError,TypeError,KeyError,AttributeError):pass
        row['_visible_layout_boxes']=(token,boxes,owners)
        return boxes

    def _result_owner(self,row,output,key):
        if output:
            self._result_boxes(row,output)
            cache=row.get('_visible_layout_boxes',())
            if len(cache)>2:return cache[2].get(key,key)
        return key

    def _sync_move_ink_button(self):
        row=self.current() or {}
        active=self.active_edit()
        state=self._current_clean(row)
        path=self._shown_direct_result(row)
        normal=self._is_white_return(row) and not row.get('direct_unchecked') and not self._project_context
        placed=bool(active and ((path and self._result_owner(row,path,active['id']) in self._result_boxes(row,path))
                or (normal and (active['id'] in (state or {}).get('prepared',{}).get('placements',{})
                               or (row.get('output') and active.get('approved'))))))
        separate=bool(path and self._can_separate(row,active))
        allowed=self._task is None and (placed or separate) and not self.clean_repair_active()
        self.result_move_btn.setText('独立取字' if separate and not placed else '移动／缩放译字')
        self.result_split_btn.setVisible(self.view.currentIndex()==3 and not self._reading_mode)
        self.result_split_btn.setEnabled(separate)
        self.clean_move_btn.setEnabled(allowed)
        # The shared move action is also usable before the first paste.
        self.result_move_btn.setVisible(not self._reading_mode and (placed or separate or normal or self._is_white_return(row)))
        self.result_move_btn.setEnabled(allowed)
        output=self._edit_result_path(row)
        self.result_group_btn.setVisible(self.view.currentIndex()==3 and not self._reading_mode)
        self.result_group_btn.setEnabled(self._task is None and not self.clean_repair_active()
                                         and self.view.currentIndex()==3
                                         and len(self._result_boxes(row,output))>=2)
        self.clean_move_btn.setToolTip('')
        self.clean_move_btn.setAccessibleDescription('在成品上直接移动或等比缩放译字，松手自动保存。')
        self._sync_live_controls()

    def _sync_live_controls(self):
        state=self._live_ink
        visible=bool(state and self.view.currentIndex()==3 and
                     self._edit_result_path(self.current())==state['dst'])
        self.live_bar.setVisible(visible)
        self._sync_page_navigation()
        if visible:
            idle=self._task is None
            for w in (self.live_x,self.live_y,self.live_scale,self.live_zoom_btn,
                      self.live_page_btn,self.live_reset_btn,self.live_done_btn):
                w.setEnabled(idle)
            self.live_scale.setEnabled(idle and not state.get('members'))
            self.live_undo_btn.setEnabled(idle and bool(self._live_history))

    def choose_live_group(self):
        row=self.current()
        if not row or not self.result_group_btn.isEnabled():return
        boxes=self._result_boxes(row,self._edit_result_path(row))
        dlg=QDialog(self);dlg.setWindowTitle('选择一起移动的译字框')
        layout=QVBoxLayout(dlg)
        hint=QLabel('勾选 2–16 个已回贴的框（编号与复核表一致），然后拖动紫色组合框或填写横移 / 纵移。')
        hint.setWordWrap(True);layout.addWidget(hint)
        choices=QListWidget(dlg);layout.addWidget(choices)
        indexes={}
        current=(self.active_edit() or {}).get('id')
        checked=set((self._live_ink or {}).get('member_keys',(current,)))
        for i,edit in enumerate(row['edits']):
            key=edit['id']
            if key not in boxes:continue
            item=QListWidgetItem(f'{i+1}　{key}',choices)
            item.setData(ITEM_ROLE,key)
            item.setFlags(item.flags()|Qt.ItemFlag.ItemIsUserCheckable)
            item.setCheckState(CHECKED if key in checked else UNCHECKED)
            indexes[key]=i
        btns=QDialogButtonBox(QDialogButtonBox.StandardButton.Ok|QDialogButtonBox.StandardButton.Cancel)
        layout.addWidget(btns);btns.accepted.connect(dlg.accept);btns.rejected.connect(dlg.reject)
        accept=btns.button(QDialogButtonBox.StandardButton.Ok);accept.setText('打开组合')
        def selected():
            return tuple(choices.item(i).data(ITEM_ROLE) for i in range(choices.count())
                         if choices.item(i).checkState()==CHECKED)
        def update(*_):accept.setEnabled(2<=len(selected())<=16)
        choices.itemChanged.connect(update);update()
        if dlg.exec()!=QDialog.DialogCode.Accepted:return
        keys=selected()
        if 2<=len(keys)<=16:
            self.table_pick_region(indexes[keys[0]])
            self._open_live_ink(row,keys)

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
        result=self._edit_result_path(row)
        if self._shown_direct_result(row) and self._result_owner(row,result,edit['id']) not in self._result_boxes(row,result):
            self.separate_donor(open_layout=True)
            return
        self._open_live_ink(row,self._result_owner(row,result,edit['id']))

    def _open_live_ink(self,row,key):
        if self._task is not None:return
        if self._live_pending():
            self.say('请等当前译字调整保存后，再切换译字框。');return
        self._live_debounce.stop()
        output=self._edit_result_path(row)
        if isinstance(key,str):key=self._result_owner(row,output,key)
        if self._shown_direct_result(row) and row.get('imported_clean') and clean_preview.stale_full_sheet(self.dest,output):
            # Update only the current result, using the exact same registered
            # translation and clear plate. An old archive is still viewable.
            self._direct_reopen_key=key
            row.pop('clean_state',None);row.pop('clean_signature',None)
            self.start_direct_finish()
            if self._task is None:self._direct_reopen_key=None
            return
        if self._live_ink and self._live_ink['dst']==output:
            state=self._live_ink
            if key==state.get('member_keys',state['key']):
                self.view.setCurrentIndex(3);self.preview();self.focus_live_ink();return
        self.begin('live_ink_open',[(self._clean_job(),(row['source'],row['return'],
              copy.deepcopy(row['registered']),copy.deepcopy(row['meta']),self.dest,output,key))])

    def _set_live_controls(self,x,y,scale,queue=False):
        state=self._live_ink
        if state and (state.get('direct') or state.get('free_placement')):
            h,w=state['frame'].shape[:2]
            if state.get('free_placement'):
                from .roundtrip_white_layer import MAX_PASTE_OFFSET
                w=h=MAX_PASTE_OFFSET
            for spin,span in ((self.live_x,w),(self.live_y,h)):
                previous=spin.blockSignals(True);spin.setRange(-span,span);spin.blockSignals(previous)
        else:
            for spin in (self.live_x,self.live_y):
                previous=spin.blockSignals(True);spin.setRange(-1024,1024);spin.blockSignals(previous)
        for spin,value in ((self.live_x,x),(self.live_y,y),(self.live_scale,scale)):
            previous=spin.blockSignals(True);spin.setValue(value);spin.blockSignals(previous)
        if queue:self.queue_live_ink()

    def queue_live_ink(self,*_):
        if self._live_ink is not None and self.view.currentIndex()==3 and self._task is None:
            self._live_debounce.start()
            self.table.setEnabled(False)
            self._sync_page_navigation()

    def apply_live_ink(self,*,snap=False,restore_order=None,restore_resampling=None):
        state=self._live_ink
        if state is None or self._task is not None or self.view.currentIndex()!=3:return
        offset=[self.live_x.value(),self.live_y.value()];scale=self.live_scale.value()
        if offset==state['offset'] and scale==state['scale'] and restore_order is None:
            self.table.setEnabled(True)
            self._sync_page_navigation()
            return
        self.live_status.setText('正在更新组合…' if state.get('members') else '正在更新本框…')
        if restore_order is not None:state=dict(state,_restore_layer_order=restore_order)
        if restore_resampling is not None:state=dict(state,_restore_resampling=restore_resampling)
        self.begin('live_ink_apply',[(self._clean_job(),(state,offset,scale,snap))])

    def _live_pending(self):
        state=self._live_ink
        return bool(state and (self._live_debounce.isActive()
                    or [self.live_x.value(),self.live_y.value()]!=list(state['offset'])
                    or self.live_scale.value()!=state['scale']))

    def finish_live_ink(self):
        if self._task is not None:return
        if self._live_pending():
            self._live_debounce.stop()
            if self._live_pending():
                self._finish_live_after_save=True
                self.apply_live_ink()
                if self._task is None:
                    self._finish_live_after_save=False
                    self.say('译字调整未保存，请留在当前页重试。')
                return
        self.leave_live_ink()

    def _view_changed(self,index):
        # An autosave timer is tied to the result view. Switching layers
        # before it fires used to discard a pending numeric/scale edit.
        if index!=3 and self._live_pending():
            previous=self.view.blockSignals(True)
            self.view.setCurrentIndex(3)
            self.view.blockSignals(previous)
            self.say('正在保存译字调整；保存后即可切换图层。')
        self.preview()

    def leave_live_ink(self):
        if self._task is not None:return
        if self._live_pending():
            self.say('请等当前译字调整保存完成。');return
        self._live_debounce.stop()
        self._finish_live_after_save=False
        self._live_ink=None;self._live_history=[];self._live_undo_pending=False
        if self.canvas.target=='placement':self.canvas.set_mode('pan')
        self.preview();self._sync_live_controls()

    def undo_live_ink(self):
        if not self._live_history or self._task is not None:return
        offset,scale,order,resampling=self._live_history[-1]
        self._live_debounce.stop()
        self._live_undo_pending=True
        self._set_live_controls(*offset,scale)
        self.apply_live_ink(restore_order=order,restore_resampling=resampling)
        if self._task is None:self._live_undo_pending=False

    def focus_live_ink(self):
        if self._live_ink is None:return
        from .roundtrip_live_layout import box_at
        a,b,c,d=box_at(self._live_ink)
        view=self.canvas
        vw,vh=view.viewport().width(),view.viewport().height()
        factor=max(.3,min(3.0,vw/max(c-a+160,220),vh/max(d-b+150,200)))
        # At 100% or more, use whole-pixel steps for predictable fine positioning.
        if factor>=1:factor=float(int(factor))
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
            if state.get('members'):
                self.preview()
                return
            oa,ob,oc,od=state['box']
            scale=round(100*max(box[2]-box[0],box[3]-box[1])/max(1,oc-oa,od-ob))
            self._set_live_controls(*state['offset'],max(50,min(160,scale)))
        else:
            self._set_live_controls(state['offset'][0]+box[0]-a,
                                    state['offset'][1]+box[1]-b,state['scale'])
        self._live_debounce.stop()
        self.apply_live_ink(snap=key=='placement' and not state.get('members'))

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
        if self._style_batch_on():return
        if self.view.currentIndex()!=3 or self._task is not None:return
        self.table_pick_region(index)
        self._sync_move_ink_button()
        self.move_clean_ink()

    def pick_overlapping_region(self,index):
        if self._style_batch_on():
            self._toggle_style_batch_index(index);return
        # Alt/Option selects without toggling the direct include checkbox.
        self.table_pick_region(index)
        self.live_pick_cell(index,0)

    def live_pick_cell(self,_row,_column):
        if self.view.currentIndex()!=3 or self._task is not None or not self._live_ink or self._live_pending():return
        edit=self.active_edit()
        if edit and edit['id'] not in self._live_ink.get('member_keys',(self._live_ink['key'],)):
            row=self.current()
            if edit['id'] in self._result_boxes(row,self._edit_result_path(row)):
                self._open_live_ink(row,edit['id'])
            else:self.leave_live_ink()

    def _style_batch_on(self):
        return bool(getattr(self,'style_multi_check',None) and self.style_multi_check.isChecked())

    def _style_batch_available(self,row):
        return bool(row and self._project_context is None and self._is_white_return(row) and not self.clean_repair_active())

    def _style_batch_members(self,row=None):
        row=row if row is not None else self.current()
        if not self._style_batch_on() or row is None or self._style_batch_row is not row:return []
        excluded=set(row.get('direct_excluded',set()))
        return [e for e in row.get('edits',[]) if e['id'] in self._style_batch_ids
                and not e.get('whole_area') and not e.get('no_paste') and e['id'] not in excluded]

    def _style_batch_indices(self):
        row=self.current()
        chosen={e['id'] for e in self._style_batch_members(row)}
        return tuple(i for i,e in enumerate((row or {}).get('edits',[])) if e['id'] in chosen)

    def _paint_style_batch_table(self):
        selected=set(self._style_batch_indices())
        old=self.table.blockSignals(True)
        try:
            for i in range(self.table.rowCount()):
                it=self.table.item(i,1)
                if it is None:continue
                name=it.text()
                if name.startswith('✓ 批量 '):name=name[5:]
                if i in selected:
                    it.setText('✓ 批量 '+name)
                    it.setBackground(QBrush(QColor('#b7e5dc')))
                else:
                    it.setText(name);it.setBackground(QBrush())
        finally:self.table.blockSignals(old)

    def _clear_style_batch(self):
        self._style_batch_ids.clear();self._style_batch_draft.clear()
        self._paint_style_batch_table();self._sync_ink_fill();self.overlay()

    def _toggle_style_batch(self,on):
        if self._live_pending():
            previous=self.style_multi_check.blockSignals(True)
            self.style_multi_check.setChecked(not on)
            self.style_multi_check.blockSignals(previous)
            self.say('请等译字位置保存完成后，再切换多选修图。')
            return
        # Never let a selection gesture mutate include checkboxes or live
        # positioning. This mode has temporary page-local IDs only.
        self._style_batch_row=self.current() if on else None
        self._style_batch_ids.clear();self._style_batch_draft.clear()
        if on:
            self.leave_live_ink();self.end_draw()
            self.canvas.set_mode('pan')
        self._paint_style_batch_table();self._sync_ink_fill();self.overlay()
        self.say('多选修图：点击多个框，然后点击样式按钮；下拉和宽度先暂存，最后点击应用。' if on else '已恢复单框修图。')

    def _toggle_style_batch_index(self,index):
        row=self.current()
        if not self._style_batch_on() or self._task is not None or not self._style_batch_available(row):return
        if not 0<=index<len(row.get('edits',[])):return
        if self._style_batch_row is not row:
            self._style_batch_row=row;self._style_batch_ids.clear();self._style_batch_draft.clear()
        item=row['edits'][index];key=item['id']
        if item.get('whole_area') or item.get('no_paste') or key in row.get('direct_excluded',set()):
            self.say('此框已排除或不是独立译字，未选中。');return
        if key in self._style_batch_ids:self._style_batch_ids.remove(key)
        else:self._style_batch_ids.add(key)
        self.table_pick_region(index)
        self._paint_style_batch_table();self._sync_ink_fill();self.overlay()

    def _style_table_clicked(self,row,column):
        if self._style_batch_on():
            self._toggle_style_batch_index(row);return
        self.live_pick_cell(row,column)

    def canvas_pick_region(self,index):
        if self._style_batch_on():
            self._toggle_style_batch_index(index);return
        row=self.current() or {}
        if self.view.currentIndex()==2 and row.get('direct_unchecked') and 0<=index<len(row.get('edits',[])):
            key=row['edits'][index]['id']
            if key in self._direct_eligible(row):
                self._set_direct_excluded(self._exclusion_selection(row) ^ {key},selected=index)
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
        args=(row['source'],donor,copy.deepcopy(row['registered']),
              copy.deepcopy(row['meta']),copy.deepcopy(row['edits']))
        result=self._shown_direct_result(row) if self.view.currentIndex()==3 else None
        if result:
            from .roundtrip_layer_archive import archive_path
            if archive_path(self.dest,Path(result)).is_file():
                args+=(result,sha(Path(result)))
        self.begin('extract_ink',[(key,args)])

    @staticmethod
    def _ink_current(row):
        if not row or not row.get('ink_signature'):return None
        from .roundtrip_ink_export import preview_signature
        saved=row.get('ink_result_sha256')
        if saved:
            dst=row.get('direct_output')
            if not dst or not Path(dst).is_file() or row.get('direct_output_signature')!=clean_preview.ui_signature(row):return None
            dst=Path(dst)
            stat=dst.stat()
            token=(str(dst),stat.st_mtime_ns,stat.st_ctime_ns,stat.st_size)
            stamp=row.get('_ink_result_stat')
            if stamp is None or stamp[0]!=token:
                stamp=(token,sha(dst))
                row['_ink_result_stat']=stamp
            if stamp[1]!=saved:return None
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
            p=ws.artifact_directory(self.dest,'06_透明字层')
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

    def _batch_variant(self,row):
        if not (row.get('registered') and row.get('return') and row.get('meta')):
            return None
        if self._project_context is None and self._is_white_return(row):
            if row.get('direct_unchecked'):
                if (row.get('direct_output') and Path(row['direct_output']).is_file()
                        and row.get('direct_output_signature')==clean_preview.ui_signature(row)):
                    return None
                active=self._direct_eligible(row).keys()-row.get('direct_excluded',set())
                return 'direct' if active else None
            if row.get('output') and Path(row['output']).is_file():return None
            pending={r['id'] for r in row['meta'].get('regions',[]) if r.get('focus_review')}
            return 'reviewed' if any(e.get('approved') and not e.get('no_paste')
                                     and not e.get('focus_review') and e['id'] not in pending
                                     for e in row.get('edits',[])) else None
        if row.get('output') and Path(row['output']).is_file():return None
        pending={r['id'] for r in row['meta'].get('regions',[]) if r.get('focus_review')}
        selected=[e for e in row.get('edits',[]) if e.get('approved') and e['id'] not in pending]
        if not selected or (row.get('project_pair') and any(e.get('kind')!='lama_ink' for e in selected)):
            return None
        return 'ordinary'

    def start_compose_batch(self):
        if self._task is not None or self.clean_repair_active():return
        jobs=[]
        for key,row in self.pages.items():
            variant=self._batch_variant(row)
            if variant is None:continue
            if variant=='ordinary':
                _,args=self._compose_job(key,row)
            else:
                state=row.get('clean_state')
                direct=variant=='direct'
                if (state and bool(state.get('direct'))==direct
                        and (direct or state.get('selected_only'))
                        and row.get('clean_signature')==clean_preview.ui_signature(row)):
                    args=(state,)
                else:
                    args=(row['source'],row['return'],copy.deepcopy(row['registered']),
                          copy.deepcopy(row['meta']),self._direct_edits(row) if direct else copy.deepcopy(row['edits']))
            jobs.append((key,(variant,args)))
        if not jobs:
            self.say('没有待批量回贴的页面。先导入并配准回传，再审核文字框，或为该页开启直接回贴。')
            return
        reviewed=sum(args[0]=='reviewed' for _,args in jobs)
        if reviewed:
            reply=QMessageBox.question(self,'确认批量回贴',
                f'{len(jobs)} 页待处理，其中 {reviewed} 页是白底已审核回传。'
                '批量只回贴已勾选的框；发现白底待核问题时保留该页待处理，不写该页成品。继续？',
                QMessageBox.StandardButton.Yes|QMessageBox.StandardButton.No,QMessageBox.StandardButton.No)
            if reply!=QMessageBox.StandardButton.Yes:return
        self.begin('batch_layered_finish',jobs)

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
        p=Path(active).parent if active else ws.artifact_directory(self.dest,'03_回贴成品')
        QDesktopServices.openUrl(QUrl.fromLocalFile(str((p if p.exists() else self.dest).resolve())))

    def begin(self,mode,jobs):
        if self._task is not None:return
        if mode!='live_ink_apply' and self._live_pending():
            self.say('译字调整正在保存，请完成后再执行其他操作。');return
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
        if mode=='guide_refresh_all':
            self._guide_replaced=0
            self._guide_refresh_total=len(jobs)
        if mode=='restore_workspace':self._restore_tally={}
        self._last_error=''; self.bar.setRange(0,len(jobs));self.bar.setValue(0)
        self.end_draw()
        t=RoundtripTask(mode,jobs,self.dest,(self.model,self.studio.state.config.bubbles.model_copy(deep=True)),parent=self)
        self._task=t
        # Keep restore callbacks on the GUI thread. The worker only emits.
        # Connect QObject methods, not a replaced Python attribute: the restore
        # test swaps ``ended`` and a queued call to that plain function can miss
        # the GUI thread on some Python builds.
        queued=Qt.ConnectionType.QueuedConnection
        t.result.connect(self.done_one,queued);t.fault.connect(self.fail_one,queued)
        t.progress.connect(self.tick,queued);t.finished.connect(self._task_finished,queued)
        self.configure_buttons();t.start()
        self._watch_task_finish()

    def _task_finished(self):
        if self._task is None:
            return
        self.ended()

    def _watch_task_finish(self):
        timer=getattr(self,'_task_finish_timer',None)
        if timer is None:
            timer=QTimer(self);timer.setInterval(30)
            timer.timeout.connect(self._reap_finished_task)
            self._task_finish_timer=timer
        timer.start()

    def _reap_finished_task(self):
        task=self._task
        if task is None:
            timer=getattr(self,'_task_finish_timer',None)
            if timer is not None:timer.stop()
            return
        if not task.isFinished():
            return
        # The thread is done. Give result signals already posted to this
        # thread one more turn, then clear the busy flag if finished was missed.
        QTimer.singleShot(0,self._task_finished)

    def tick(self,i,n,key):
        total=max(1,int(n))
        if self.bar.maximum()!=total:self.bar.setRange(0,total)
        self.bar.setValue(min(total,max(0,int(i))))
        pending=self._task is not None and self._task.isInterruptionRequested()
        self.say(('停止中，当前页结束后停止' if pending else f'处理中 {i}/{n}')+f' · {key}')

    def done_one(self,key,val):
        self._ok+=1
        row=self.pages[key]
        if self._mode=='restore_workspace':
            row.update(val['restored_row'])
            row.pop('needs_restore', None)
            status=val['status']
            self._restore_tally[status]=self._restore_tally.get(status,0)+1
            self.paint_queue(key)
            if row is self.current():
                self._show_restored_view()
                self.page_changed()
        elif self._mode in {'restore_first_paste','undo_first_paste'}:
            update=val['first_paste_restore']
            self._first_paste_feedback=update['method']
            if not update.get('unchanged'):
                # Replace the in-memory review, not merely update it. In
                # particular absent brushes/positions must remain absent.
                item,source=row['item'],row['source']
                reset_backup=row.get('reset_page_backup')
                row.clear();row.update(update['row'],item=item,source=source)
                if reset_backup:row['reset_page_backup']=reset_backup
                row['message']='已撤销恢复' if update['method']=='undo' else '已恢复初次回贴'
            else:self._first_paste_feedback='unchanged'
            self._loaded_preview_paths=None
            self.canvas._preview_cache.clear()
            self._brush_preview_ram=None
            self._result_brush_cache={}
            self._area_proposal=()
            self.paint_queue(key)
        elif self._mode in {'original_restore_apply','original_restore_undo'}:
            row['original_restore_feedback']=val['restore_original']
            row.pop('_visible_layout_boxes',None)
            row['message']='已恢复原图区域' if self._mode=='original_restore_apply' else '已撤销恢复原字'
            self.paint_queue(key)
        elif self._mode=='live_scope_apply':
            update=val['live_scope']
            edit=next(e for e in row['edits'] if e['id']==update['edit']['id'])
            if self._scope_changes_donor and 'split_ink_mask' not in update['edit']:
                edit.pop('split_ink_mask',None)
            edit.update(update['edit'])
            for grouped_edit in update.get('group_edits',[]):
                target=next((e for e in row['edits'] if e['id']==grouped_edit['id']),None)
                if target is not None:target.update(grouped_edit)
            if update.get('frame_reset'):
                if update.get('result_brush'):row['result_brush']=copy.deepcopy(update['result_brush'])
                else:row.pop('result_brush',None)
            if update['direct'] and row.get('direct_output'):
                row['direct_output_signature']=clean_preview.ui_signature(row)
            for field in ('clean_state','clean_signature','_visible_layout_boxes'):
                row.pop(field,None)
            self._scope_frame_reset=bool(update.get('frame_reset'))
            row['message']='已初始化本框 · 未重新清底' if self._scope_frame_reset else '已更新本框 · 未重新清底'
            self._scope_fill_unavailable=update['white_fill_unavailable']
            self._scope_fill_owner=edit['id'] if update.get('redirected_from') else None
            self._scope_new_ink=update.get('inserted',False)
            self._scope_batch_count=update.get('batch_count',0)
            self._scope_batch_unavailable=update.get('batch_fill_unavailable',[])
            self._scope_full_sheet=update.get('full_sheet_scope',False)
            if self._scope_new_ink:
                feedback=row.get('direct_feedback') or {}
                feedback.get('pending',{}).pop(edit['id'],None)
                for name in ('blank','no_erase'):
                    if edit['id'] in feedback.get(name,[]):feedback[name].remove(edit['id'])
            self.paint_queue(key)
        elif self._mode in {'live_ink_open','live_ink_apply'}:
            state=val['live_layout']
            previous=self._live_ink
            if self._mode=='live_ink_open':
                self._live_history=[]
            elif self._live_undo_pending:
                if self._live_history:self._live_history.pop()
            elif previous:
                from .roundtrip_resampling import entry_revision
                revisions={e['id']:entry_revision(e) for e in (previous.get('receipt') or {}).get('regions',[])} if previous.get('receipt') else None
                self._live_history=(self._live_history+[(previous['offset'],previous['scale'],previous.get('stack_order'),revisions)])[-12:]
            self._live_undo_pending=False
            self._live_ink=state if row is self.current() else None
            if self._mode=='live_ink_apply':
                # Old result brush paths are anchored on the original glyph
                # placement on first movement. Persist the new payload in UI
                # too, otherwise the next operation could overwrite anchors.
                if state.get('direct') and state.get('record') is not None:
                    if state['record'].get('result_brush'):row['result_brush']=copy.deepcopy(state['record']['result_brush'])
                    else:row.pop('result_brush',None)
                    if row.get('direct_output'):row['direct_output_signature']=clean_preview.ui_signature(row)
                for e in row['edits']:
                    offsets=state.get('member_offsets')
                    if not state.get('direct') and offsets and e['id'] in offsets:
                        e.update(offsets[e['id']])
                    elif not state.get('direct') and not offsets and e['id']==state['key']:
                        e.update(paste_offset=state['offset'],paste_scale=state['scale'])
                        placed=next((v for v in state['receipt']['regions'] if v['id']==e['id']),{})
                        if placed.get('resample_revision'):e['resample_revision']=placed['resample_revision']
                        else:e.pop('resample_revision',None)
                # The saved plate remains unchanged; this cached layout was the
                # previous version and must not silently restore its old size.
                row.pop('clean_state',None);row.pop('clean_signature',None)
                row['message']='译字已就地更新'
                self.paint_queue(key)
            self._set_live_controls(*state['offset'],state['scale'])
        elif self._mode in {'clean_direct_finish','batch_direct_finish'} or (self._mode=='batch_layered_finish' and 'direct_output' in val):
            batch=self._batch_direct_run if self._mode=='batch_direct_finish' else None
            if batch is not None:
                row['direct_unchecked']=True
                row.pop('_visible_layout_boxes',None)
                batch['succeeded'].append(key)
            first_direct=val.pop('first_direct',False)
            row.update(val)
            row['direct_output_signature']=clean_preview.ui_signature(row)
            feedback=val.get('direct_feedback') or {}
            skipped=len(set(feedback.get('pending',{}))|set(feedback.get('blank',[])))
            row['message']='已整页回贴 · 以译图位置为准' if feedback.get('full_sheet') else '已另存直接回贴 · 未逐框核验'
            if skipped:row['message']+=f' · {skipped} 框未贴'
            elif feedback.get('no_erase'):row['message']+=f" · {len(feedback['no_erase'])} 框未确认清字"
            try:self.save_row_review(row)
            except (ValueError,OSError) as exc:
                row['message']+=' · 复核未保存：'+str(exc)
                if batch is not None:batch['review_errors'][key]=str(exc)
            else:
                if first_direct:
                    try:
                        from .roundtrip_first_paste import capture_initial
                        capture_initial(self.dest,row['source'],row['return'],row['registered'])
                    except (ValueError,OSError,KeyError,TypeError) as exc:
                        row['message']+=' · 首次恢复点未保存：'+str(exc)
            self.paint_queue(key)
        elif self._mode in {'guide_export','guide_refresh_all'}:
            row.update(val)
            if self._mode=='guide_refresh_all':self._guide_replaced+=int(val['guide_replaced'])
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
        elif self._mode=='pair_prepare' and 'registered' in val:
            row['registered']=val['registered'];row['return']=row['project_donor']
            if not row.get('meta'):row['meta']=val['meta']
            row['message']='同页已验证 · 等待检测或手动画框';self.paint_queue(key)
        elif self._mode=='pair_single':
            row.update(val)
            row['quick_output']=val['single_output']
            row['quick_signature']=json.dumps(row['edits'],sort_keys=True)
            row['message']='仅本框 · 已另存预览'
            self.paint_queue(key)
        elif self._mode=='pair_quick':
            row.update(val)
            row['return']=row['project_donor']
            row['quick_signature']=json.dumps(row['edits'],sort_keys=True)
            row['message']=f"{ {'smart_direct':'原像素保真 Direct' if row.get('quick_pixel_faithful') else '智能 Direct','lama_independent_layer':'LaMa 清底＋独立字层','local_mask_direct':'传统局部蒙版直贴','mr_compat_direct':'MR 完整替换原像素直覆'}.get(row.get('quick_mode'),'LaMa 一键预览') } · {len(row['quick_issues'])} 框待复核"+(f" · {len(row.get('quick_skipped',{}))} 框保留原文" if row.get('quick_skipped') else '')
            if row.get('quick_mode') in ('lama_independent_layer','smart_direct','mr_compat_direct') and row.get('quick_output'):
                try:self.save_row_review(row)
                except (ValueError,OSError,KeyError) as exc:row['message']+=' · 复核记录未保存：'+str(exc)
            self.paint_queue(key)
        elif self._mode=='pair_detect' and 'detection' in val:
            m=val['detection'];row.update(meta=m,edits=self.edit_rows(m,project=True),undo=[],message=f"两版候选 · {len(m['regions'])} 框待审")
            row.pop('output',None);self.paint_queue(key)
        elif 'detection' in val:
            meta=val['detection']
            meta['detection_attempted']=True
            if not meta['regions'] and (row.get('edits') or row.get('export')):
                row['message']='重新检测 0 框 · 保留旧框与导出'
                self.paint_queue(key)
                return
            row.pop('intentional_empty',None)
            row.update(meta=meta,edits=self.edit_rows(meta),undo=[],message=f"检测完成 · {len(meta['regions'])} 框" + (' · 有超大框待复核' if any(r.get('focus_review') for r in meta['regions']) else ''))
            keep=((row.get('registered') or {}).get('metrics',{}).get('origin')=='same_name_preview')
            for field in ('export','registered','return','output','direct_output','direct_output_signature',
                          'direct_excluded','clean_state','clean_signature','early_state','early_path',
                          'early_count','early_error','early_native'):
                if not keep or field not in ('registered','return'):row.pop(field,None)
            if not keep:row.pop('direct_unchecked',None)
            elif self._is_white_return(row):
                for edit in row['edits']:edit['kind']='layered_ink'
                try:self.save_row_review(row)
                except (ValueError,OSError) as exc:row['message']+=f' · 复核未保存：{exc}'
            for field in ('early_path','early_count','early_error','early_native'):
                if field in val:row[field]=val[field]
            if row.get('early_path'):row['message']+=(' · Koharu 原生清底' if row.get('early_native') else f" · 清底 {row['early_count']} 区")
            if row.get('early_error'):row['message']+=' · 清底待处理'
            self._save_draft(row,allow_registered=keep)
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
                aligned_meta=val.pop('return_meta',None)
                if not row.get('meta') and aligned_meta is not None:row['meta']=aligned_meta
                if getattr(self,'_return_batch',None) and new.get('metrics',{}).get('origin')=='same_name_preview':
                    self._return_batch['fallback']+=1
                if any(old.get(field)!=new.get(field) for field in ('return_sha256','aligned_sha256')):
                    row.pop('output',None)
                    layered = white_return_for_paste(new.get('metrics'))
                    for edit in row['edits']:
                        edit['approved']=False
                        edit.pop('no_paste',None)
                        edit.pop('auto_covered',None)
                        edit.pop('layered_issue',None)
                        edit.pop('split_ink_mask',None)
                        edit.pop('split_anchor_xy',None)
                        if layered:
                            edit['kind']='layered_ink'
                            for field in ('whole_area','whole_area_scope','auto_group'):
                                edit.pop(field,None)
                        elif edit['kind']=='layered_ink':
                            edit['kind']='art' if edit['label']=='sfx' else 'flat_lettering'
            row.update(val)
            if self._mode=='align' and (row.get('registered') or {}).get('metrics',{}).get('origin')==SAME_NAME_RETURN:
                row['direct_unchecked']=True
            if 'output' in val:row.pop('quick_output',None)
            if self._mode=='compose' and 'output' in val and row.get('project_pair'):
                try:issues=json.loads(service.workspace_sidecar(self.dest,Path(val['output'])).read_text(encoding='utf-8')).get('pending') or {}
                except (ValueError,OSError,TypeError):issues={}
                for e in row.get('edits',[]):
                    if e.get('approved'):e.pop('layered_issue',None)
                    if e['id'] in issues:
                        e['approved']=False
                        e['layered_issue']=str(issues[e['id']])
                try:self.save_row_review(row)
                except (ValueError,OSError,KeyError):pass
            if 'registered' in val and 'output' not in val:
                row['message']=('同名已导入 · 可直接回贴' if val['registered'].get('metrics',{}).get('origin')=='same_name_preview' else '待审核 · 已配准')
                if val['registered'].get('metrics',{}).get('spill_boxes'):
                    row['message']+=' · 发现框外内容'
            else:
                n=self._remaining_reviews(row)
                row['message']=f'部分成品 · {n} 框待审' if n else '已输出 · 框外未改动'
            if self._project_context is None and row.get('registered') and row.get('return'):
                review_saved=False
                try:
                    self.save_row_review(row)
                    review_saved=True
                except (ValueError,OSError) as exc:
                    row['message']+=' · 记录写入失败：'+str(exc)
                if self._mode=='align' and review_saved:
                    try:
                        retired=service.retire_previous_returns(self.dest,row['source'].stem,row['return'])
                        if retired:row['message']+=' · 已替换旧译图'
                    except (ValueError,OSError) as exc:row['message']+=' · 旧译图删除失败：'+str(exc)
            self.paint_queue(key)

    def fail_one(self,key,why):
        self._failed+=1;self._last_error=why
        if self._mode=='batch_direct_finish' and self._batch_direct_run is not None:
            self._batch_direct_run['failed'][key]=why
        if self._mode=='guide_refresh_all':
            self._last_error=f'{key}：{why}'
            return
        if self._mode=='import_clean' and getattr(self,'_clean_batch',False):
            self._clean_batch_issues.append(f'{key}：{why}')
        if self._mode=='align' and (batch:=getattr(self,'_return_batch',None)):
            batch['issues'].append(f'{batch["names"].get(key,key)} → {key}：{why}')
        if key in self.pages and self._mode!='live_scope_apply':
            row=self.pages[key]
            if (self._mode in {'clean_prepare','auto_compose'}
                    and not row.get('direct_unchecked') and self._is_white_return(row)):
                row['reviewed_failure']=(row['registered'].get('return_sha256'),why)
            row['message']='待处理：'+why
            self.paint_queue(key)

    def ended(self):
        t=self._task
        if t is None:return
        timer=getattr(self,'_task_finish_timer',None)
        if timer is not None:timer.stop()
        cancelled=t.isInterruptionRequested() or bool(getattr(t, 'interrupted', False)) or bool(
            self._mode=='batch_direct_finish' and (self._batch_direct_run or {}).get('stop_requested'))
        self._task=None;t.deleteLater()
        if self._mode=='restore_workspace':
            if cancelled:
                for key,row in self.pages.items():
                    if row.get('message')=='正在读取…':
                        row['message']='读取已暂停 · 可重新读取'
                        row['needs_restore']=True
                        self.paint_queue(key)
            queued,self._queued_workspace=self._queued_workspace,None
            if queued is not None:
                # The old QThread has delivered all of its signals. Only now
                # swap the queue; equal page names cannot take callbacks from it.
                try:
                    self.open_portable_workspace(queued)
                    return
                except (ValueError,OSError) as exc:
                    self.page_changed()
                    self.say('未切换工作区：'+str(exc))
                    return
            counts=self._restore_tally
            self.page_changed()
            self.say(f"工作区 {len(self.pages)} 页 · 已载入 {counts.get('found',0)} 页 · 草稿 {counts.get('draft',0)} 页 · 待检测 {counts.get('ready',0)} 页"+
                     (f" · {counts.get('invalid',0)+self._failed} 页记录需检查" if counts.get('invalid',0) or self._failed else '')+
                     (' · 已暂停，重新读取可继续。' if cancelled else '。'))
            return
        if self._mode in {'restore_first_paste','undo_first_paste'}:
            if self._ok:
                self._show_restored_view()
                self.page_changed()
                method=getattr(self,'_first_paste_feedback','')
                self.say({'undo':'已撤销恢复，上一版回贴及复核记录已恢复。',
                          'initial':'已精确恢复本页初次回贴；可点「撤销恢复」。',
                          'rebuilt':'旧项目无匹配首次快照，已按原导出与当前配准输入重新生成默认回贴；可撤销。',
                          'unchanged':'本页已处于初始回贴状态，无需恢复。'}.get(method,'本页已恢复。'))
            else:
                self.configure_buttons()
                self.say('未恢复本页：'+(self._last_error or '已停止。'))
            return
        if self._mode=='live_scope_apply':
            if self._ok:
                self._loaded_preview_paths=None
                index=self.table.currentRow()
                owner=getattr(self,'_scope_fill_owner',None)
                row=self.current()
                if owner and row:
                    index=next((i for i,e in enumerate(row['edits']) if e['id']==owner),index)
                donor_changed=getattr(self,'_scope_changes_donor',False)
                self.view.setCurrentIndex(3 if donor_changed else getattr(self,'_scope_requested_view',4))
                self.refresh_table(index)
                self.preview()
                self.say('已初始化本框的译字样式、位置及大小；其它框、清底与笔刷不变。' if getattr(self,'_scope_frame_reset',False) else (f'已统一处理 {self._scope_batch_count} 框，各字层独立保留。' + (f' {len(self._scope_batch_unavailable)} 框未找到可填白芯。' if self._scope_batch_unavailable else ''))
                         if getattr(self,'_scope_batch_count',0) else
                         '已更新取字范围并返回结果图。整页译字仍完整显示，清底不变。'
                         if donor_changed and getattr(self,'_scope_full_sheet',False) else
                         '已把漏贴的译字补进结果图。清底不变，旧字残留需另修。'
                         if getattr(self,'_scope_new_ink',False) else
                         '已更新字形。没有找到可安全填白的封闭内芯；如果是框裁断的笔画，请先扩大取字范围。'
                         if getattr(self,'_scope_fill_unavailable',False)
                         else '已在主框更新整组译字，清底和其它区域不变。' if owner
                         else '已直接更新本框，清底和其它区域不变。')
            else:
                self.preview()
                self.say(self._last_error or '本次未应用，原成品不变。')
            self.configure_buttons()
            return
        if self._mode in {'live_ink_open','live_ink_apply'}:
            state=self._live_ink
            if self._ok and state:
                self.view.setCurrentIndex(3);self.preview()
                if state.get('members'):
                    self.live_status.setText('组合：拖大紫框整体移动，保持各框间距。' if self._mode=='live_ink_open' else '组合已移动 · 未重新清底')
                else:
                    self.live_status.setText('拖紫框移动，拖四角等比缩放。松手自动应用。'
                                             if self._mode=='live_ink_open' else '本框已更新 · 未重新清底')
                if self._mode=='live_ink_open':
                    self._side_controls[1].setChecked(True)
                    self.inspector_tabs.setCurrentIndex(self.clean_tools_tab)
                    self._show_repair_section('placement')
                    self.focus_live_ink()
                if state.get('snapped_from') is not None:
                    self.live_status.setText('已微调拖放位置（≤3 px），避开相邻译字；位置已保存。')
                self.say('可在成品上调整译字。' if self._mode=='live_ink_open' else '已保存译字位置，其他区域不变。')
            else:
                self._live_undo_pending=False
                if state:self._set_live_controls(*state['offset'],state['scale'])
                self.preview()
                self.live_status.setText(self._last_error or '本次调整未应用。')
                self.say(self._last_error or '本次调整未应用。')
            finish_requested=self._finish_live_after_save
            self._finish_live_after_save=False
            if finish_requested and self._ok and state:
                self.leave_live_ink()
                self.say('译字位置已保存，调整已结束。')
            self.configure_buttons()
            return
        if self._mode in {'original_restore_apply','original_restore_undo'}:
            self._loaded_preview_paths=None
            self.preview()
            self.configure_buttons()
            status=(self.current() or {}).get('original_restore_feedback',{})
            if self._ok:
                count=status.get('changed_pixels',0)
                self.say((f'已恢复选区内 {count:,} 个原图像素，框外不变。' if count else '选区和原图一致，无需恢复。')
                         if self._mode=='original_restore_apply' else '已撤销上一次恢复原字。')
            return
        if self._mode=='clean_finish' and self._live_initial_key is not None:
            key=self._live_initial_key;self._live_initial_key=None
            if self._ok and self.current() and self.current().get('output'):
                self._open_live_ink(self.current(),key)
                return
        if self._ok and self._mode=='batch_direct_finish' and not self._result_preview_path(self.current()):
            successes=(self._batch_direct_run or {}).get('succeeded',[])
            if successes and successes[0] in self.pages:
                self.book.setCurrentItem(self.pages[successes[0]]['item'])
        if self._ok and self._mode!='guide_refresh_all' and not (self._mode=='guide_export' and self._guide_batch) and (self._mode!='import_clean' or (self.current() or {}).get('imported_clean')) and (self._mode not in {'native_clean','detect_clean_again'} or self._early_path(self.current())):
            self.view.setCurrentIndex({'detect':6 if self._early_path(self.current()) else 0,'detect_clean_again':6,'native_clean':6,'import_clean':6,'export':1,'guide_export':1,'align':2,'compose':3,'pair_prepare':2,'pair_detect':0,'pair_single':7,'auto_compose':6 if self._current_clean(self.current()) else 3,'clean_prepare':6,'clean_repair':6,'clean_undo':6,'clean_finish':3,'clean_direct_finish':3,'batch_direct_finish':3,'batch_layered_finish':3,'extract_ink':4 if (self._ink_current(self.current()) or {}).get('ink_preview') else 2,'pair_quick':7 if (self.current() or {}).get('quick_output') else 0}[self._mode])
        exclude_view=getattr(self,'_exclude_refresh_view',None)
        if self._mode=='clean_direct_finish' and exclude_view is not None:
            self._exclude_refresh_view=None
            self.view.setCurrentIndex(exclude_view)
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
            if self._ok and self._mode=='clean_repair' and action.get('brush_quality'):
                backend=action['brush_quality']['backend']
                quality={'verified-flat':'已核验纯色补底','verified-gradient':'已核验连续渐变补底',
                         'verified-repeat':'已核验同相纹理补底','lama-manga':'LaMa 宽上下文清底'}.get(backend,backend)
                status+='（'+quality+'，非涂抹区域不变）'
            self.say(status+'。可继续修补，完成后点「确认修复」。')
            return
        if self._mode=='guide_refresh_all':
            self.configure_buttons()
        else:
            self.page_changed()
        suffix=f'。最近一项：{self._last_error}' if self._failed else ''
        if self._mode=='detect':
            row=self.current() or {}
            detail=(('检测只生成文字框，未运行清底。' if self._ok else '') if not self.detect_clean_checkbox.isChecked() else '当前页已生成 Koharu 原生清底；还没导入译图。' if row.get('early_native') else f"当前页已生成 {row.get('early_count',0)} 区检测清底；还没导入译图。" if row.get('early_path') else
                    f"当前页检测框已保留；清底未生成：{row['early_error']}" if row.get('early_error') else '尚未导出翻译图。')
            if row.get('message')=='重新检测 0 框 · 保留旧框与导出':
                detail='当前页新检测未找到文字，原有区域和导出未改动。'
            elif self._ok and not row.get('edits'):
                detail='当前页未找到文字框；仍可重新检测或手动新增。'
            self.say(f"{'已停止' if cancelled else '检测完成'}：{self._ok} 页通过，{self._failed} 页失败。{detail}{suffix}")
        elif self._mode=='import_clean' and getattr(self,'_clean_batch',False):
            issues=self._clean_batch_issues;self._clean_batch=False
            self.say(f"{'已停止' if cancelled else '导入完毕'} · {self._ok} 页清底图已导入 · {self._failed} 页失败 · {len(issues)-self._failed} 项未匹配。")
            if issues:self._show_clean_batch_issues(issues)
        elif self._mode=='import_clean':
            self.say('手动清底图已导入。请对照原图核对同页及位置，再单独导入白底译图。' if self._ok else ('未启用新的手动清底图'+suffix))
        elif self._mode=='export':
            self.say(f"{'已停止' if cancelled else '导出完成'}：{self._ok} 页通过，{self._failed} 页失败。下一步选择回传整图并配准{suffix}")
        elif self._mode=='align':
            batch=getattr(self,'_return_batch',None)
            self._return_batch=None
            if batch:
                remaining=batch['total']-self._ok-self._failed
                pending=f' · {remaining} 页未执行' if remaining else ''
                self.say(f"{'批量导入已停止' if cancelled else '批量导入完毕'} · {self._ok-batch['fallback']} 页通过配准 · {batch['fallback']} 页同名导入（可直接回贴） · {self._failed} 页配准失败 · {batch['skipped']} 组未匹配或跳过{pending}。")
                if batch['issues']:self._show_return_batch_issues(batch['issues'])
            elif ((self.current() or {}).get('registered') or {}).get('metrics',{}).get('origin')=='same_name_preview' and self._ok:
                self.say('同名译图已导入，可直接回贴。仅按画布尺寸对齐，字位可在结果图微调。')
            else:
                self.say(f"{'已停止' if cancelled else '配准完成'}：{self._ok} 页通过，{self._failed} 页失败。{'下一步检查要合成的文字框' if self._ok else '未通过的回传不会覆盖原有预览或复核'}{suffix}")
        elif self._mode=='pair_prepare':
            self.say(f'配对核验：{self._ok} 页通过，{self._failed} 页待处理。通过后可检测或画框{suffix}')
        elif self._mode=='pair_detect':
            self.say(f'两版检测：{self._ok} 页完成，{self._failed} 页待处理。请逐框审核{suffix}')
        elif self._mode=='pair_single' and self._ok:
            self.say('本框已另存预览。未跑整页、未改审核状态、未覆盖成品。')
        elif self._mode=='pair_quick' and self._ok:
            row=self.current() or {}
            n=len(row.get('quick_issues',{})); m=(row.get('meta') or {}).get('paired_detection',{})
            out=row.get('quick_output')
            skipped=len(row.get('quick_skipped',{}))
            if n and not out:self.next_review()
            self.say(f"{'预览已另存' if out else '未写入预览'}：{n} 框待复核；{skipped} 框保留原文；未配对日文 {m.get('unpaired_jp',0)} / 中文 {m.get('unpaired_cn',0)}。不会覆盖成品。")
        elif self._mode=='extract_ink':
            n=(self._ink_current(self.current()) or {}).get('ink_stats',{})
            if self._ok:
                self.say(f"字层预览：{n.get('extracted',0)} 框已提取 · {n.get('review',0)} 框待查 · {n.get('skipped',0)} 框跳过。未清字、未覆盖成品。")
            else:self.say(('已停止。' if cancelled else '未生成字层。')+suffix)
        elif self._mode=='guide_refresh_all':
            remaining=self._guide_refresh_total-self._ok-self._failed
            self.say(f"批量白底图{'已停止' if cancelled else '导出完成'}：新增 {self._ok-self._guide_replaced} 页"
                     f' · 覆盖 {self._guide_replaced} 页 · 失败 {self._failed} 页 · 未处理 {remaining} 页。'
                     + (f'最近错误：{self._last_error}' if self._failed else '透明图和回贴结果未改动。'))
        elif self._mode=='guide_export':
            if self._guide_batch:
                skipped=self._guide_batch_skipped
                self._guide_batch=False
                self._guide_batch_skipped=0
                self.say(f'批量白底图：{self._ok} 页已导出 · {self._failed} 页失败 · {skipped} 页已有文件跳过。'
                         + ('已停止，剩余页面未处理。' if cancelled else '')
                         + (f'最近错误：{self._last_error}' if self._failed else '原透明图和回贴结果未改动。'))
            elif self._ok:
                row=self.current() or {}
                kinds=row.get('guide_type_counts',{})
                self.say(f"白底翻译图已保存 · 气泡 {kinds.get('bubble',0)} · 文本框 {kinds.get('textbox',0)}"
                         f" · 开放字角标 {len(row.get('guide_marked',[]))} 组。原透明图不变。")
            else:self.say('未导出白底翻译图'+suffix)
        elif self._mode in {'detect_clean_again','native_clean'} and getattr(self,'_independent_batch',False):
            self._independent_batch=False
            self.say(f'批量清底：{self._ok} 页已生成，{self._failed} 页失败。未重新检测；原图未改。'+suffix)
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
                    skipped=len(set(prep.get('pending') or {})|set(prep.get('direct_blank') or []))
                    self.say('直接模式的清底预览：完成修补后点「确认清底并直接回贴」。'
                             +(f' 有 {skipped} 框缺少可安全贴入的译字。' if skipped else ''))
                else:
                    self.say(f"清底预览：{len(prep['plans'])} 区 · {len(prep['pending'])} 框待查。"
                             "还没贴译字；可修补后点「确认清底并回贴」。")
            else:
                row=self.current() or {}
                if row.get('reviewed_failure') and self._is_white_return(row):
                    self.inspector_tabs.setCurrentIndex(0)
                    self._side_controls[1].setChecked(True)
                    self.say('已核验同页配准，但逐框复核未通过。可调整取字范围，或点「保留配准，改用直接回贴」'+(suffix or '。'))
                else:self.say('未更新清底预览'+suffix)
        elif self._mode=='clean_direct_finish':
            if self._ok:self._pending_separation=None
            else:self._rollback_separation()
            detail=''
            if self._ok:
                feedback=(self.current() or {}).get('direct_feedback') or {}
                issues=feedback.get('pending') or {}
                skipped=len(set(issues)|set(feedback.get('blank') or []))
                if skipped:
                    detail+=f' {skipped} 框未贴。'
                    if issues:detail+=' '+next(iter(issues.values()))+'。'
                if feedback.get('no_erase'):
                    detail+=f" {len(feedback['no_erase'])} 框没有已确认的清字范围，请检查旧字。"
            self.say(('直接回贴已另存，未改动审核成品或原图。'+detail if self._ok else '未生成直接回贴成品。')+suffix)
            split_pending=getattr(self,'_direct_split_after_rebuild',None)
            self._direct_split_after_rebuild=None
            if split_pending and self._ok:
                witness,key,axis,percent=split_pending
                def continue_split():
                    if self.current() is not witness:return
                    idx=next((i for i,e in enumerate(witness['edits']) if e['id']==key),None)
                    if idx is not None:
                        self.table_pick_region(idx)
                        self.split_box(axis,percent)
                QTimer.singleShot(0,continue_split)
            reopen=getattr(self,'_direct_reopen_key',None)
            self._direct_reopen_key=None
            row=self.current()
            if reopen and self._ok and row:
                result=self._shown_direct_result(row)
                if result and all(k in self._result_boxes(row,result) for k in (reopen if isinstance(reopen,tuple) else (reopen,))):
                    QTimer.singleShot(0,lambda r=row,k=reopen:self._open_live_ink(r,k) if self.current() is r else None)
                else:
                    self.say('这两个框没有各自独立的译字。请选择实际文字框，或用「分框」手动切开；不会复制相邻框的字。')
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
                        receipt=json.loads(service.workspace_sidecar(self.dest,Path(row['output'])).read_text(encoding='utf-8'))
                        unchanged=sum(r.get('reason')=='unchanged_return' for r in receipt.get('regions',[]))
                    except (ValueError,OSError,TypeError):
                        pass
                detail=f'另有 {unchanged} 处回传拟声未改字，已保留原图。' if unchanged else ''
                self.say(f'一键回贴完成：已贴回 {max(0,group_count-unchanged)} 区，疑似重复 {covered} 框未再贴，待核对 {n} 框。'
                         +detail+('框外内容未自动贴回。' if spill else ''))
            else:self.say(('已停止；未改动原图。' if cancelled else '一键回贴未生成新成品。')+suffix)
        elif self._mode=='batch_direct_finish':
            report=self._batch_direct_run or {}
            self._batch_direct_run=None
            report['pending']=[key for key in report.get('scheduled',[])
                               if key not in report.get('succeeded',[]) and key not in report.get('failed',{})]
            # Qt may clear the interruption flag once QThread has finished;
            # keep the explicit UI stop request and any unconsumed jobs.
            report['cancelled']=bool(cancelled or report['pending'])
            self._last_direct_batch_report=report
            self.say(f"{'全部直接回贴已停止' if report['cancelled'] else '全部直接回贴完成'}：{self._ok} 页生成或更新成品，{self._failed} 页失败，{len(report.get('skipped',{}))} 页缺少条件跳过，{len(report['pending'])} 页未处理。"
                     +(f" {len(report['current'])} 页已有当前成品，未重算。" if report.get('current') else '')
                     +(f" {len(report.get('review_errors',{}))} 页成品已写入但复核保存失败。" if report.get('review_errors') else '')
                     +'跳过/失败原因见页面列表，原图不变。')
        elif self._mode=='batch_layered_finish':
            self.say(f"{'已停止' if cancelled else '批量回贴完成'}：{self._ok} 页生成成品，{self._failed} 页需处理。"
                     '失败页原因见左侧队列；直接回贴仍需抽查遗漏。'+suffix)
        elif self._mode=='compose':
            row=self.current() or {}
            n=self._remaining_reviews(row) if row.get('output') and self._project_context is None else 0
            detail=(f'本页还有 {n} 框待复核，不算全部替换。' if n
                    else '可打开成品目录检查结果' if self._ok else '没有新成品')
            if row.get('output') and self._project_context is not None:
                held=[e['layered_issue'] for e in row.get('edits',[]) if not e.get('approved') and e.get('layered_issue')]
                if held:detail=f'本页 {len(held)} 框保留原图，待复核：{held[0]}'
            self.say(f"{'已停止' if cancelled else '合成完成'}：{self._ok} 页通过，{self._failed} 页失败。{detail}{suffix}")
        else:
            self.say(f"{'已停止' if cancelled else '本批完成'}：{self._ok} 页通过，{self._failed} 页待处理{suffix}")
        if self._mode=='clean_direct_finish':
            queued=getattr(self,'_queued_exclusion',None)
            self._queued_exclusion=None
            cancelled=cancelled or getattr(self,'_exclude_refresh_cancelled',False)
            self._exclude_refresh_cancelled=False
            if queued is not None and queued[0] is self.current():
                self._set_direct_excluded(queued[1],selected=queued[2],refresh=not cancelled)
                if cancelled:self.say('已停止回贴；已保存后续选择，请再次直接回贴。')

    def stop(self):
        if self._task is not None:
            if self._mode=='batch_direct_finish' and self._batch_direct_run is not None:
                self._batch_direct_run['stop_requested']=True
            if self._exclusion_inflight():self._exclude_refresh_cancelled=True
            self._task.requestInterruption();self.configure_buttons();self.say('等待当前页完成，再停下其余处理。')

    def stop_for_close(self):
        if self.clean_repair_active():
            self.say('请先点「确认修复」，再关闭窗口。');return False
        if self._task is None and self._live_pending():
            self.finish_live_ink()
            self.say('正在保存译字调整；保存完成后再关闭窗口。')
            return False
        if self._task is None:return True
        self.stop();return False

    def _remember_current_page(self):
        row=self.current()
        if not row or not self.dest:return
        source=Path(row['source'])
        if self._project_context is not None:
            # Managed CN/JP review uses the same cursor as the page manager.
            manager=getattr(self.studio,'project_workspace_manager',None)
            if manager and manager.active_project and manager.output_dir:
                from .studio_state import TEXT_LAYER_REPLACE
                if self._project_context==(manager.output_dir/TEXT_LAYER_REPLACE).resolve():
                    for i,pair in enumerate(self.studio.state.pairs):
                        if Path(pair.target_path).resolve()==source.resolve():
                            self.studio.remember_selected_page(i)
                            break
            return
        cursor=(self.dest,source,self.book.currentRow())
        if cursor==self._saved_page_cursor:return
        try:
            ws.remember_page(self.dest,source)
            self._saved_page_cursor=cursor
        except (ValueError,OSError) as exc:
            self.studio.statusBar().showMessage('上次所在页保存失败：'+str(exc),5000)

    def page_changed(self,*args):
        if self._live_pending() and self._edit_result_path(self.current())!=self._live_ink['dst']:
            old=next((r for r in self.pages.values() if r.get('source')==getattr(self,'_region_page_context',None)),None)
            if old and old.get('item'):
                previous=self.book.blockSignals(True)
                self.book.setCurrentItem(old['item'])
                self.book.blockSignals(previous)
                self.queue_filter.refresh()
                self.say('译字调整正在保存，请稍后翻页。')
                return
        if getattr(self,'_style_batch_row',None) is not self.current():
            self._style_batch_ids.clear();self._style_batch_draft.clear()
            self._style_batch_row=self.current() if self._style_batch_on() else None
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
        self._remember_current_page()
        current_row=self.current()
        if getattr(self,'_smart_face_row',None) is not current_row:
            self._smart_face_row=current_row
            prev=self.pair_mask_strong_face.blockSignals(True)
            prev_gray=self.pair_mask_legacy_gray.blockSignals(True)
            self.pair_mask_strong_face.setChecked(bool((current_row or {}).get('quick_strong_face',False)))
            self.pair_mask_legacy_gray.setChecked(bool((current_row or {}).get('quick_legacy_gray',False)) and not self.pair_mask_strong_face.isChecked())
            self.pair_mask_strong_face.blockSignals(prev)
            self.pair_mask_legacy_gray.blockSignals(prev_gray)
        if self._reading_mode:
            self._region_page_context=(self.current() or {}).get('source')
            self.preview()
            self._sync_page_navigation()
            self.say('阅读模式：仅显示当前页回贴结果，不显示区域框。' if self._result_preview_path(self.current())
                     else '当前页还没有回贴结果；阅读模式不会显示原图。')
            return
        selected=0
        source=(self.current() or {}).get('source')
        if source is not None and source==getattr(self,'_region_page_context',None):
            selected=max(0,self.table.currentRow())
        self._region_page_context=source
        # A page switch updates the inspector once, then draws only after the
        # new image is loaded. Do not paint new-page outlines on the old image.
        self.end_draw()
        previous=self.table.blockSignals(True)
        try:self.refresh_table(selected,paint=False)
        finally:self.table.blockSignals(previous)
        self.preview()
        self.configure_buttons()

    def _install_review_shortcuts(self):
        # A responsive graphics proxy owns native keyboard focus, so a
        # WidgetWithChildrenShortcut on this embedded page never receives
        # physical Alt-key input. Inspect the real proxy focus when the event
        # arrives and consume only the seven scoped editing combinations.
        app=QApplication.instance()
        if app is not None:app.installEventFilter(self)

    def _review_focus_allowed(self, current):
        scaler=getattr(self.studio,'_responsive_scaler',None)
        if scaler is not None and current in (scaler,scaler.viewport()):
            if scaler.scene().focusItem() is not scaler._proxy:return False
            current=scaler.content_root.focusWidget()
        if not self.isVisible() or current is None or not (current is self or self.isAncestorOf(current)):
            return False
        widget=current
        while widget is not None and widget is not self:
            if isinstance(widget,(QLineEdit,QPlainTextEdit,QTextEdit,QAbstractSpinBox,QComboBox,QDialog)):
                return False
            widget=widget.parentWidget()
        return True

    def eventFilter(self,watched,event):
        kind=event.type()
        if kind not in (QEvent.Type.KeyPress,QEvent.Type.ShortcutOverride):
            return super().eventFilter(watched,event)
        if event.modifiers()!=Qt.KeyboardModifier.AltModifier:
            return super().eventFilter(watched,event)
        key=event.key()
        layers={Qt.Key.Key_1:0,Qt.Key.Key_2:6,Qt.Key.Key_3:1,Qt.Key.Key_4:2,Qt.Key.Key_5:3}
        if key not in (Qt.Key.Key_Left,Qt.Key.Key_Right) and key not in layers:
            return super().eventFilter(watched,event)
        app=QApplication.instance()
        scaler=getattr(self.studio,'_responsive_scaler',None)
        outer=scaler is not None and watched in (scaler,scaler.viewport())
        inner=isinstance(watched,QWidget) and (watched is self or self.isAncestorOf(watched))
        if not (outer or inner) or app.activePopupWidget() is not None or app.activeModalWidget() is not None:
            return super().eventFilter(watched,event)
        if not self._review_focus_allowed(app.focusWidget()):
            return super().eventFilter(watched,event)
        if self.clean_repair_active() or not self._can_navigate_pages():
            return super().eventFilter(watched,event)
        if key in layers and self._reading_mode:
            return super().eventFilter(watched,event)
        event.accept()
        if kind==QEvent.Type.KeyPress and not event.isAutoRepeat():
            if key==Qt.Key.Key_Left:self.turn_page(-1)
            elif key==Qt.Key.Key_Right:self.turn_page(1)
            else:self._shortcut_layer(layers[key])
        return True

    def _shortcut_layer(self,index):
        if self._reading_mode or not self._can_navigate_pages() or self.clean_repair_active():return
        item=self.view.model().item(index)
        if item is not None and item.isEnabled():self.view.setCurrentIndex(index)

    def _can_navigate_pages(self):
        # Don't discard a queued position edit or switch the source of a repair.
        if (self._task is not None and self._mode!='restore_workspace') or self.clean_repair_active():return False
        return not self._live_pending()

    def _sync_page_navigation(self):
        count,index=self.book.count(),self.book.currentRow()
        ready=self._can_navigate_pages() and count>0
        self.book.setEnabled(self._can_navigate_pages())
        self.next_pending_page_btn.setEnabled(ready and count>1 and not self._reading_mode)
        self.focus_btn.setEnabled(ready)
        self.jump_page_btn.setEnabled(ready)
        self.previous_page_btn.setEnabled(ready and index>0)
        self.next_page_btn.setEnabled(ready and index<count-1)
        if hasattr(self,'reader_page_number'):
            cursor=(index+1,count)
            # Avoid resetting an in-progress text edit on unrelated preview
            # refreshes. A real page/queue change always changes the display.
            if self._reader_cursor_state!=cursor:
                self.reader_page_number.set_page(*cursor)
                self._reader_cursor_state=cursor
            self.reader_page_number.setEnabled(ready and self._reading_mode)
            self.reader_jump_btn.setEnabled(ready and self._reading_mode)
            self.reader_name_jump_btn.setEnabled(ready and self._reading_mode)

    def _jump_reader_page(self,page):
        if self._reading_mode and self._can_navigate_pages() and 1<=page<=self.book.count():
            self.book.setCurrentRow(page-1)
        # Restore canonical number on blocked navigation or same-page input.
        self._reader_cursor_state=None
        self._sync_page_navigation()
        self.canvas.setFocus()

    def next_pending_page(self):
        if not self._can_navigate_pages() or self._reading_mode:return
        from .roundtrip_queue_filter import queue_stage
        count=self.book.count()
        start=self.book.currentRow()
        for offset in range(1,count):
            i=(start+offset)%count
            item=self.book.item(i)
            if item.isHidden():continue
            row=self.pages.get(item.data(ITEM_ROLE),{})
            if queue_stage(row) in {'undetected','unexported','unregistered','unpasted','attention'}:
                self.book.setCurrentRow(i)
                self.say(f'已跳到第 {i+1}/{count} 页 · {row["source"].name} · {row.get("message","待处理")}')
                return
        self.say('当前筛选范围内没有其他待处理页。')

    def turn_page(self,step):
        if not self._can_navigate_pages():return False
        target=self.book.currentRow()+step
        if not 0<=target<self.book.count():return False
        self.book.setCurrentRow(target)
        return True

    def _jump_page_index(self,query):
        query=query.strip()
        if not query:return None
        # Plain decimal input jumps by queue order; zero-padded input and
        # filenames identify the actual source even in a partial chapter.
        digits=query.removeprefix('#')
        if re.fullmatch(r'[1-9][0-9]*',digits) or (query.startswith('#') and re.fullmatch(r'[0-9]+',digits)):
            # Clamp the length before converting user input of arbitrary size.
            if len(digits)>12:return None
            index=int(digits)-1
            return index if 0<=index<self.book.count() else None
        name=query.replace(chr(92),'/').rsplit('/',1)[-1].casefold()
        def matches(full):
            return [i for i in range(self.book.count())
                    if (src:=(self.pages.get(self.book.item(i).data(ITEM_ROLE)) or {}).get('source'))
                    and (Path(src).name if full else Path(src).stem).casefold()==name]
        found=matches(True) or matches(False)
        return found[0] if len(found)==1 else None

    def jump_page(self):
        if not self._can_navigate_pages() or not self.book.count():return
        box=QDialog(self);box.setWindowTitle('快捷跳转')
        layout=QVBoxLayout(box)
        count=self.book.count()
        index=self.book.currentRow()+1
        title=QLabel(f'当前 {index} / {count} 页。输入队列页码或原图文件名（例如 0013.png）。')
        title.setWordWrap(True);layout.addWidget(title)
        field=QLineEdit(str(self.book.currentRow()+1),box)
        field.setPlaceholderText('队列页码或文件名')
        field.setAccessibleName('队列页码或文件名')
        layout.addWidget(field)
        hint=QLabel();hint.setWordWrap(True);hint.setObjectName('hint');layout.addWidget(hint)
        bar=QDialogButtonBox(QDialogButtonBox.StandardButton.Ok|QDialogButtonBox.StandardButton.Cancel)
        bar.button(QDialogButtonBox.StandardButton.Ok).setText('跳转')
        bar.button(QDialogButtonBox.StandardButton.Cancel).setText('取消')
        layout.addWidget(bar)
        target=None
        def accept():
            nonlocal target
            target=self._jump_page_index(field.text())
            if target is None:
                hint.setText('没有找到唯一匹配的页面。请检查页码，或输入完整文件名。')
                field.setFocus();field.selectAll()
                return
            box.accept()
        bar.accepted.connect(accept);bar.rejected.connect(box.reject)
        field.returnPressed.connect(accept)
        field.setFocus();field.selectAll()
        if box.exec()==QDialog.DialogCode.Accepted and self._can_navigate_pages() and target is not None:
            self.book.setCurrentRow(target)

    def _layout_reader_navigation(self, reading):
        self.canvas.reading_mode=reading
        self.reader_header.setVisible(reading)
        self._reader_cursor_state=None
        self.canvas._reader_wheel.reset()
        prev,next_=self.previous_page_btn,self.next_page_btn
        if reading:
            # Move the SAME exit control to the reading header; the editor
            # rail (including destructive restore tools) is not available
            # in read-only mode.
            self._editor_nav_layout.removeWidget(self.focus_btn)
            self.focus_btn.setText('退出阅读');self.focus_btn.setFixedSize(90,34)
            self.focus_btn.setAccessibleName('退出阅读模式')
            self._reader_header_layout.addWidget(self.focus_btn)
            self._editor_nav_panel.hide()
            self.focus_btn.show()
            for button,label in ((prev,'← 上一页'),(next_,'下一页 →')):
                self._editor_nav_layout.removeWidget(button)
                button.setText(label)
                button.setFixedSize(78,50)
            self._reader_nav_layout.insertWidget(1,prev,0,Qt.AlignmentFlag.AlignVCenter)
            self._reader_nav_layout.addWidget(next_,0,Qt.AlignmentFlag.AlignVCenter)
            self.canvas.setAccessibleDescription('滚轮向上上一页，向下下一页；Ctrl/Command+滚轮缩放。')
        else:
            self._reader_header_layout.removeWidget(self.focus_btn)
            self.focus_btn.setText('阅读');self.focus_btn.setFixedSize(48,36)
            self.focus_btn.setAccessibleName('阅读模式')
            self._editor_nav_layout.insertWidget(0,self.focus_btn)
            self._editor_nav_panel.show();self.focus_btn.show()
            for index,button,label in ((2,prev,'上页'),(3,next_,'下页')):
                self._reader_nav_layout.removeWidget(button)
                button.setText(label)
                button.setFixedSize(48,36)
                self._editor_nav_layout.insertWidget(index,button)
            self.canvas.setAccessibleDescription('滚轮缩放；大于视口时可拖动。整页保留全部内容，铺满保持比例但可能只显示局部。')
        self._sync_page_navigation()

    def toggle_focus(self):
        if not self._reading_mode:
            if not self._can_navigate_pages():
                self.focus_btn.setChecked(False)
                self.say('请先结束当前修补或保存译字位置，再进入阅读模式。')
                return
            self._focus_snapshot=([b.isChecked() for b in self._side_controls],
                                  self.tools_btn.isChecked(),self.view.currentIndex())
            self._reading_mode=True
            if hasattr(self,'reader_wheel_btn'):
                self.canvas.reading_wheel_enabled=self.reader_wheel_btn.isChecked()
            self._layout_reader_navigation(True)
            self.focus_btn.setChecked(True)
            self.tools_btn.setChecked(False)
            for b in self._side_controls:b.setChecked(False)
            self.end_draw()
            for button in (*self.canvas_tools.values(),*self.zoom_controls,*self._side_controls,
                           self.result_move_btn,self.result_group_btn,self.result_split_btn):
                button.hide()
            self.view.setCurrentIndex(3)
            self.preview()
            if self._result_preview_path(self.current()):
                self.say('阅读模式：仅显示回贴结果，不显示区域框。滚轮或图片两侧按钮翻页；顶部输入页码跳转；Ctrl/Command+滚轮缩放；点击「阅读模式」返回编辑。')
            else:
                self.say('当前页还没有回贴结果；阅读模式不会改显示原图。完成回贴后再进入阅读。')
        else:
            sides,tools,previous_view=self._focus_snapshot or ([True,True],False,0)
            self._focus_snapshot=None
            self._reading_mode=False
            self._layout_reader_navigation(False)
            self.focus_btn.setChecked(False)
            self.tools_btn.setChecked(tools)
            for b,shown in zip(self._side_controls,sides):b.setChecked(shown)
            for button in (*self.canvas_tools.values(),*self.zoom_controls,*self._side_controls):button.show()
            self.refresh_table(0)
            self.view.setCurrentIndex(previous_view)
            self.preview()
            self.configure_buttons()
            self.say('已退出阅读模式。')
        if self.canvas._fit_mode:self.canvas.fit(self.canvas._fit_mode)

    def _translation_ink_preview(self,row,output):
        """Visualize the same styled alpha layers used by direct composition."""
        fallback=(self._ink_current(row) or {}).get('ink_preview')
        if not self._is_white_return(row) or not self.dest or self._project_context is not None:
            return fallback
        reg=row.get('registered') or {}
        meta=row.get('meta') or {}
        if not reg.get('path') or not meta.get('width'):
            return fallback
        # A file-backed placeholder makes the view selectable. Compose a
        # transparent preview lazily, only when that view is actually shown.
        if self.view.currentIndex()!=4:
            return fallback or reg['path']
        from .roundtrip_layer_archive import load
        from .roundtrip_free_layers import compose
        from .roundtrip_full_sheet import prepare
        import numpy as np
        try:
            receipt={}
            shape=(meta['height'],meta['width'])
            sidecar=service.workspace_sidecar(self.dest,output) if output else None
            if sidecar and sidecar.is_file():
                receipt=json.loads(sidecar.read_text(encoding='utf-8'))
            signature=(clean_preview.ui_signature(row),receipt.get('output_sha256'),
                       receipt.get('direct_layers_sha256'))
            cache=row.get('_styled_ink_preview')
            if cache and cache[0]==signature and cache[1].is_file():
                return cache[1]
            archive=None
            if receipt.get('direct_layers_sha256'):
                _,archive=load(self.dest,Path(output),receipt,shape)
            if archive:
                transparent,_=compose(np.zeros((*shape,4),np.uint8),archive['layers'],
                                      receipt['regions'],receipt.get('free_layer_order',[]))
            else:
                donor=clean_preview._full_sheet_donor(reg)
                # The lettering preview must use the same original container
                # evidence and clean plate as the extraction/compositor.
                source=read(row['source'])
                imported=row.get('imported_clean')
                base=read(imported['path']) if imported else np.zeros((*shape,3),np.uint8)
                ink=prepare(base,donor,meta['regions'],self._direct_edits(row),source=source)
                from . import roundtrip_translation_brush as brush
                brush.apply(ink,brush.from_record(row,reg,meta['width'],meta['height']))
                transparent=np.dstack((ink['direct_rgb'],
                                      np.rint(ink['direct_alpha']*255).astype(np.uint8)))
            path=ws.artifact_directory(self.dest,'06_透明字层')/f"{Path(row['source']).stem}-样式预览.png"
            service.save_png(path,transparent)
            row['_styled_ink_preview']=(signature,path)
            return path
        except (ValueError,TypeError,KeyError,OSError):
            return fallback

    def _preview_paths(self,row):
        row=row or {}
        if self._reading_mode:
            return (None,None,None,self._result_preview_path(row),None,None,None,None)
        free=bool((self._clean_repair_session or {}).get('free')) and not row.get('imported_clean') and not (self._clean_repair_session or {}).get('late')
        clean=((row.get('early_state') or {}).get('path') or row.get('source')) if free else (self._current_clean(row) or {}).get('path') or (row.get('imported_clean') or {}).get('path') or self._early_path(row)
        output=self._result_preview_path(row)
        paths=[row.get('source'),row.get('export') if self._project_context is None else None,
               self._edited_translation_path(row),output,
               self._translation_ink_preview(row,output),row.get('return') or row.get('project_donor'),
               clean,
               self._quick_current(row) if self._project_context is not None else None]
        return tuple(p if p and Path(p).is_file() else None for p in paths)

    def preview(self, *, previews=None, result_rendered=None):
        row=self.current() or {}
        i=6 if self.clean_repair_active() else max(0,self.view.currentIndex())
        paths=self._preview_paths(row) if previews is None else previews
        self._loaded_preview_paths=paths
        available=[bool(p) for p in paths]
        if self._reading_mode:
            # Never substitute an original or intermediate image for a result.
            i=3
        elif not available[i]:i=next((j for j,ready in enumerate(available) if ready),0)
        previous=self.view.blockSignals(True)
        try:
            for j,button in enumerate(self.view_buttons):
                self.view.model().item(j).setEnabled(available[j])
                button.setEnabled(available[j]);button.setChecked(j==i)
                # Restore the normal preview strip when leaving reading mode.
                # The auxiliary views stay in the layer list, as before.
                button.setVisible(j not in {4,5,7} and not self._reading_mode)
            self.view.setCurrentIndex(i)
        finally:self.view.blockSignals(previous)
        page_id=row.get('source')
        same=page_id is not None and page_id==getattr(self,'_preview_source',None)
        self._preview_source=page_id
        self._sync_layers(available,i)
        if self._reading_mode and not available[3]:
            self.canvas.load(None)
            self.canvas.scene().clear()
            empty=self.canvas.scene().addText('当前页还没有回贴结果')
            empty.setDefaultTextColor(QColor('#718096'))
            self.canvas.setSceneRect(empty.boundingRect().adjusted(-70,-60,70,60))
        else:
            if not same:
                self._brush_preview_ram=None
                self._result_brush_cache={}
            rgb,key=self._edited_translation_rgb(row) if i==2 and available[i] else (None,None)
            if i==3 and available[i] and result_rendered:
                try:
                    path=Path(paths[i]).resolve();st=path.stat()
                    result_key=(path,st.st_mtime_ns,st.st_size,st.st_ino)
                    if result_rendered['key']==result_key:
                        rgb,key=result_rendered['rgb'],result_key
                except OSError:pass
            opts=dict(preserve_view=same and not self._reading_mode)
            if rgb is not None:opts.update(preview_rgb=rgb,preview_key=key)
            self.canvas.load(paths[i] if available[i] else None,**opts)
        if i!=3 and self.canvas.target=='placement':self.canvas.set_mode('pan')
        self.overlay()
        self._sync_move_ink_button()

    def refresh_table(self,selected=0,*,paint=True):
        self._edits_loading=True
        page=self.current() or {}
        self._migrate_project_edits(page)
        rows=page.get('edits',[])
        project=bool(page.get('project_pair'))
        ink=(self._ink_current(page) or {}).get('ink_report',{})
        self.table.setRowCount(len(rows))
        groups={}
        owner_map={}
        id_number={r['id']:i+1 for i,r in enumerate(rows)}
        if page.get('direct_output') and not project:
            self._result_boxes(page,page['direct_output'])
            visible=page.get('_visible_layout_boxes',())
            if len(visible)>2:owner_map=visible[2]
        for i,r in enumerate(rows):
            if r.get('whole_area'):groups.setdefault(r['whole_area'],[]).append(i)
        for i,r in enumerate(rows):
            c=QTableWidgetItem()
            c.setFlags(Qt.ItemFlag.ItemIsSelectable|Qt.ItemFlag.ItemIsUserCheckable|Qt.ItemFlag.ItemIsEnabled)
            c.setCheckState(CHECKED if r['approved'] else UNCHECKED);self.table.setItem(i,0,c)
            label={'sfx':'拟声','text':'文字','manual':'补区'}.get(r['label'],r['label'])
            method=LAMA_INK_STYLES[r.get('ink_style','auto')] if project else {'flat_lettering':'浅底取字','paper':'双框取字','paper_ink':'两版独立取墨','color_ink':'只贴彩色笔画','art':'局部融合','lama_ink':'LaMa＋独立字层','layered_ink':'原底融合'}[r['kind']]
            ink_item=ink.get(r['id'])
            from .roundtrip_style_preferences import resolved_fill_mode
            fill_mode=resolved_fill_mode(r)
            if not project and fill_mode in {'hollow','white','solid_white','underlay_cutout'}:
                method+=' · '+{'white':'白底填芯','hollow':'空心透底','solid_white':'字孔填白','underlay_cutout':'挖孔透字'}[fill_mode]
            if not project and r.get('ink_face') in {'white','white_rim'}:method+=' · 白字'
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
            # Retain the original detector row for manual re-selection but
            # show clearly that the translated lettering is ONE layer.
            if page.get('direct_output') and not project:
                owner=owner_map.get(r['id'],r['id'])
                if owner!=r['id']:
                    parent=id_number.get(owner)
                    if parent is not None:
                        label_text+=f' · 同一译字组→{parent}'
                        method='共用译字层'
            for k,value in [(1,label_text),(2,method)] :
                item=QTableWidgetItem(value);item.setFlags(Qt.ItemFlag.ItemIsSelectable|Qt.ItemFlag.ItemIsEnabled)
                details=[]
                if token:details.append('包含原检测框：'+ '、'.join(str(j+1) for j in group))
                if ink_item and ink_item.get('reason'):details.append(ink_item['reason'])
                if details:item.setData(Qt.ItemDataRole.AccessibleDescriptionRole,'\n'.join(details))
                self.table.setItem(i,k,item)
            self.table.setRowHidden(i, not page.get('direct_unchecked') and i!=group[0])
        if rows:self.table_pick_region(min(max(0,selected),len(rows)-1))
        self._edits_loading=False
        self._paint_style_batch_table()
        self.refresh_review_status()
        self.row_changed(paint=paint)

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
            excluded=self._exclusion_selection(row)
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
                    c.setText('回贴' if yes else ('原日文' if row.get('restore_excluded_original') else '保留') if take else '不可选')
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
            self.tip.setText('多选修图：点框切换批量选择，不会改变回贴勾选。' if self._style_batch_on() else '绿色 ✓ 回贴，橙色 □ 保留原样。点图或清单即可切换。')
            return
        self.tip.setText(
            '白底回传固定使用 LaMa 清旧字、只贴译字。勾选区域后预览清底，检查无误再回贴。' if white else
            '绿框：清理范围　蓝虚线：译字范围。可批量勾选，或逐框复核。'
        )

    def row_changed(self,*,paint=True):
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
        self.single_swap_btn.setEnabled(self._task is None and bool(project and data and (self.current() or {}).get('registered')))
        self.lama_style.blockSignals(False)
        self._sync_pair_outline()
        self._sync_ink_fill()
        self._update_no_paste_button()
        self._update_whole_area_button()
        if paint:self.overlay()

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
        layered = self._is_white_return(row)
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

    def _translation_brush_ready(self,row=None):
        row=self.current() if row is None else row
        return bool(row and self.dest and row.get('imported_clean') and row.get('registered')
                    and row.get('meta') and self._is_white_return(row) and self._project_context is None
                    and self._task is None and not self.clean_repair_active() and not self._reading_mode)

    def _result_brush_ready(self,row=None):
        row=self.current() if row is None else row
        if not self._translation_brush_ready(row):return False
        output=self._shown_direct_result(row)
        if not output:return False
        try:
            receipt=json.loads(service.workspace_sidecar(self.dest,Path(output)).read_text(encoding='utf-8'))
            return bool(receipt.get('full_sheet_lettering') and receipt.get('direct_layers_sha256'))
        except (OSError,ValueError,TypeError):return False

    def _brush_setting_prefix(self,result):
        return 'resultBrush' if result else 'translationBrush'

    def _build_brush_preferences(self,layout,*,result):
        """Visible controls belong to the repair panel, not detector tools."""
        prefix=self._brush_setting_prefix(result)
        try:width=max(1,min(512,int(self.settings.value(prefix+'Width',16))))
        except (TypeError,ValueError):width=16
        color=QColor(str(self.settings.value(prefix+'Color','#FFFFFF' if result else '#000000')))
        if not color.isValid():color=QColor('#FFFFFF' if result else '#000000')
        line=QHBoxLayout()
        line.addWidget(QLabel('大小'),1)
        slider=QSlider(Qt.Orientation.Horizontal);slider.setRange(1,512);slider.setValue(width)
        slider.setAccessibleName(('结果图' if result else '译图')+'笔刷大小滑块')
        spin=QSpinBox();spin.setRange(1,512);spin.setSuffix(' px');spin.setValue(width)
        spin.setKeyboardTracking(False);spin.setMinimumWidth(78)
        spin.setAccessibleName(('结果图' if result else '译图')+'笔刷大小')
        line.addWidget(spin)
        layout.addLayout(line)
        layout.addWidget(slider)
        color_row=QHBoxLayout()
        button=self._button('颜色…',lambda:self.choose_brush_color(result=result),color_row)
        button.setAccessibleDescription('单独选择纯色笔颜色，记忆上次选择；点击纯色笔直接使用。')
        color_row.addStretch(1);layout.addLayout(color_row)
        if result:
            self.result_brush_width=spin;self.result_brush_slider=slider;self.result_brush_color_btn=button
        else:
            self.translation_brush_width=spin;self.translation_brush_slider=slider;self.translation_brush_color_btn=button
        setattr(self,'_result_brush_saved_color' if result else '_translation_brush_saved_color',color)
        def changed(n):
            self.settings.setValue(prefix+'Width',int(n))
            if self._draw_kind=='translation_brush' and bool(getattr(self,'_brush_on_result',False))==result:
                self.canvas.set_live_brush_width(n)
        spin.valueChanged.connect(slider.setValue)
        slider.valueChanged.connect(spin.setValue)
        spin.valueChanged.connect(changed)
        self._sync_brush_color_button(result)

    def _brush_color(self,result):
        return getattr(self,'_result_brush_saved_color' if result else '_translation_brush_saved_color')

    def _sync_brush_color_button(self,result):
        color=self._brush_color(result)
        button=self.result_brush_color_btn if result else self.translation_brush_color_btn
        swatch=QPixmap(14,14);swatch.fill(color)
        button.setIcon(QIcon(swatch))
        button.setText('颜色 '+color.name().upper()+'…')

    def _apply_brush_tool(self,tool,result):
        color=None
        kind=tool
        if tool=='white':kind,color='solid',[255,255,255]
        elif tool=='solid':
            color=list(self._brush_color(result).getRgb()[:3])
            if not result and color==[255,255,255]:kind,color='erase',None
        self._translation_brush_tool=tool
        self._translation_brush_kind=kind
        self._translation_brush_color=color
        self.canvas.translation_brush_preview_color=QColor(*color) if color is not None else (QColor('#FFFFFF') if not result else None)

    def choose_brush_color(self,*,result=False):
        if self._task is not None:return
        c=QColorDialog.getColor(self._brush_color(result),self,
            '选择结果图颜色（不透明）' if result else '选择译图颜色（白色=透明擦除）')
        if not c.isValid():return
        c=QColor(c.red(),c.green(),c.blue())
        setattr(self,'_result_brush_saved_color' if result else '_translation_brush_saved_color',c)
        self.settings.setValue(self._brush_setting_prefix(result)+'Color',c.name())
        self._sync_brush_color_button(result)
        if (self._draw_kind=='translation_brush' and bool(getattr(self,'_brush_on_result',False))==result
                and getattr(self,'_translation_brush_tool',None)=='solid'):
            self._apply_brush_tool('solid',result)

    def _sync_translation_brush(self):
        if not hasattr(self,'translation_erase_btn'):return
        row=self.current() or {}
        ready=self._translation_brush_ready(row)
        n=len((row.get('translation_brush') or {}).get('actions',[]))
        for control in (self.translation_erase_btn,self.translation_paint_btn,self.translation_brush_width,
                        self.translation_brush_slider,self.translation_brush_color_btn):
            control.setEnabled(ready)
        self.translation_undo_btn.setEnabled(ready and n>0)
        self.translation_apply_btn.setEnabled(ready)
        brush_active=getattr(self,'_draw_kind',None)=='translation_brush'
        if hasattr(self,'translation_exit_btn'):
            self.translation_exit_btn.setEnabled(brush_active and not getattr(self,'_brush_on_result',False))
        if hasattr(self,'result_exit_btn'):
            self.result_exit_btn.setEnabled(brush_active and bool(getattr(self,'_brush_on_result',False)))
        self.translation_brush_hint.setText(
            f'已保存 {n} 笔；白色=透明擦除，其他颜色=上色。点应用更新结果。' if ready else '导入清底图和配准白底译图后可用。')
        result_ready=self._result_brush_ready(row)
        count=len((row.get('result_brush') or {}).get('actions',[]))
        for control in (self.result_white_btn,self.result_paint_btn,self.result_brush_width,
                        self.result_brush_slider,self.result_brush_color_btn):
            control.setEnabled(result_ready)
        self.result_erase_btn.setEnabled(result_ready and count>0)
        self.result_undo_btn.setEnabled(result_ready and count>0)
        self.result_brush_hint.setText(f'已保存 {count} 笔。结果白笔=不透明白色，松手即保存。' if result_ready else '完成整图直接回贴后可用。')

    def _edited_translation_path(self,row):
        # Only the registered path is needed for layer availability. The
        # displayed edited preview is returned via the RAM cache below.
        return (row.get('registered') or {}).get('path')

    def _edited_translation_rgb(self,row):
        from . import roundtrip_translation_brush as brush
        reg=row.get('registered') or {}
        meta=row.get('meta') or {}
        p=brush.from_record(row,reg,meta.get('width'),meta.get('height'))
        if not p or not p['actions']:
            self._brush_preview_ram=None
            return None,None
        path=Path(reg['path'])
        st=path.stat()
        identity=(row.get('source'),path,st.st_mtime_ns,st.st_size,reg.get('aligned_sha256'))
        cache=getattr(self,'_brush_preview_ram',None)
        actions=p['actions']
        if cache is None or cache['identity']!=identity:
            base=brush.preview_base(clean_preview._full_sheet_donor(reg))
            cache=dict(identity=identity,base=base,rgb=base.copy(),actions=[],version=0)
        if cache['actions']!=actions:
            if len(actions)>=len(cache['actions']) and actions[:len(cache['actions'])]==cache['actions']:
                start=len(cache['actions'])
            else:
                cache['rgb'][:]=cache['base']
                start=0
            for action in actions[start:]:
                brush.preview_stroke(cache['rgb'],action)
            cache['actions']=copy.deepcopy(actions)
            cache['version']+=1
        self._brush_preview_ram=cache
        # The key includes identity and a monotonic snapshot version. No
        # hashing or JSON serialization of a bitmap is needed per stroke.
        return cache['rgb'],('translation-brush-ram',identity,id(cache),cache['version'])

    def _escape_brush(self):
        if getattr(self,'_draw_kind',None)=='translation_brush':
            self.exit_translation_brush()
        elif getattr(self,'_draw_kind',None):
            self.end_draw();self.overlay()

    def exit_translation_brush(self):
        """Leave brush painting and restore ordinary select/pan."""
        if getattr(self,'_draw_kind',None)!='translation_brush':
            return
        was_result=bool(getattr(self,'_brush_on_result',False))
        self.end_draw()
        self._sync_translation_brush()
        # Entering the brush cleared overlay boxes/pick state; rebuild the
        # purple placement boxes so selection editing works again.
        self.overlay()
        if hasattr(self,'_sync_move_ink_button'):self._sync_move_ink_button()
        self.say('已退出成品修整。' if was_result else '已退出译图笔刷。')

    def start_translation_brush(self,kind,*,result=False):
        # Pressing the active brush tool again exits painting.
        if (getattr(self,'_draw_kind',None)=='translation_brush'
                and bool(getattr(self,'_brush_on_result',False))==result
                and getattr(self,'_translation_brush_tool',None)==kind):
            self.exit_translation_brush();return
        if self._live_pending():
            self.say('请等译字位置保存完成，再使用笔刷。');return
        row=self.current()
        if not (self._result_brush_ready(row) if result else self._translation_brush_ready(row)):return
        self.leave_live_ink()
        self.end_draw()
        self.view.setCurrentIndex(3 if result else 2)
        self.inspector_tabs.setCurrentIndex(self.clean_tools_tab)
        self._show_repair_section('result' if result else 'translation')
        self._draw_kind='translation_brush'
        self._brush_on_result=result
        self._canvas_tool_mode='select'
        self._apply_brush_tool(kind,result)
        self._translation_brush_source=row['source']
        self.canvas.set_live_brush_width((self.result_brush_width if result else self.translation_brush_width).value())
        self.canvas.set_mode('brush','translation_brush')
        self.overlay();self._sync_translation_brush()
        if result:self.say('结果图笔刷：拖动涂抹，松手立即更新成品。可连续绘制及撤销；点「退出成品修整」或按 Esc 结束。')
        else:self.say(('透明擦除（恢复清底图）' if self._translation_brush_kind=='erase' else '译图上色')+'：拖动涂抹，松手保存；可连续多笔、撤销，再点应用。Esc 结束。')

    def _store_translation_brush(self,row,payload):
        old=row.get('translation_brush')
        old_direct=row.get('direct_unchecked')
        if payload and payload.get('actions'):row['translation_brush']=payload
        else:row.pop('translation_brush',None)
        row['direct_unchecked']=True
        try:self.save_row_review(row)
        except (OSError,ValueError,KeyError) as exc:
            if old is None:row.pop('translation_brush',None)
            else:row['translation_brush']=old
            row['direct_unchecked']=old_direct
            self.say('译图笔刷未保存：'+str(exc));return False
        for key in ('clean_state','clean_signature','_translation_brush_preview','_styled_ink_preview','ink_signature'):
            row.pop(key,None)
        self.preview()
        if not old_direct:
            self.configure_buttons()
        else:
            self._sync_translation_brush()
            self._sync_move_ink_button()
        return True

    def _store_result_brush(self,row,payload):
        from . import roundtrip_translation_brush as brush
        output=self._shown_direct_result(row)
        if not output:return False
        rendered={}
        try:
            if not hasattr(self,'_result_brush_cache'):self._result_brush_cache={}
            if not brush.edit_result(self.dest,row['source'],output,row['registered'],payload,cache=self._result_brush_cache,rendered=rendered):
                return False
        except (OSError,ValueError,KeyError,TypeError) as exc:
            self.say('结果图笔刷未保存：'+str(exc));return False
        if payload and payload['actions']:row['result_brush']=payload
        else:row.pop('result_brush',None)
        row['direct_output_signature']=clean_preview.ui_signature(row)
        for key in ('clean_state','clean_signature','_visible_layout_boxes','_styled_ink_preview'):
            row.pop(key,None)
        self.preview(result_rendered=rendered);self.configure_buttons()
        return True

    def _save_translation_stroke(self,points,width):
        row=self.current()
        result=getattr(self,'_brush_on_result',False)
        if (not (self._result_brush_ready(row) if result else self._translation_brush_ready(row))
                or self._draw_kind!='translation_brush'
                or self._translation_brush_source!=row['source'] or self.view.currentIndex()!=(3 if result else 2)):return
        from . import roundtrip_translation_brush as brush
        try:
            meta=row['meta']
            payload=brush.add(row.get('result_brush' if result else 'translation_brush'),row['registered'],meta['width'],meta['height'],
                              self._translation_brush_kind,points,width,self._translation_brush_color,white_is_erase=not result)
        except ValueError as exc:self.say(str(exc));return
        if result:
            if self._store_result_brush(row,payload):
                self.say('结果图已更新并保存；可继续涂抹或撤销。')
        elif self._store_translation_brush(row,payload):
            self.say('已保存译图笔刷；继续涂抹或点应用更新成品。')

    def undo_translation_brush(self):
        row=self.current()
        if not self._translation_brush_ready(row):return
        p=copy.deepcopy(row.get('translation_brush'))
        if not p or not p['actions']:return
        p['actions'].pop()
        if self._store_translation_brush(row,p):
            self.say('已撤销上一笔译图编辑；点应用更新成品。')

    def undo_result_brush(self):
        row=self.current()
        if not self._result_brush_ready(row):return
        p=copy.deepcopy(row.get('result_brush'))
        if not p or not p['actions']:return
        p['actions'].pop()
        if self._store_result_brush(row,p):
            self.say('已撤销上一笔结果图编辑，成品已更新。')

    def apply_translation_brush(self):
        if not self._translation_brush_ready():return
        self.end_draw()
        self.start_direct_finish()

    def _sync_ink_fill(self):
        e=self.active_edit()
        row=self.current()
        combo=self.ink_fill_combo
        batching=self._style_batch_on()
        members=self._style_batch_members(row)
        if batching:e=e if e in members else (members[0] if members else None)
        self.style_multi_check.setEnabled(self._task is None and (batching or self._style_batch_available(row)))
        self.style_multi_clear.setEnabled(bool(batching and members and self._task is None))
        self.style_multi_label.setText((f'已选 {len(members)} 框 · 参数待应用' if self._style_batch_draft else f'已选 {len(members)} 框 · 只在点击处理时应用') if batching else '单框模式')
        self.apply_ink_style_btn.setText('应用所选字形' if batching else '应用本框字形')
        draft=self._style_batch_draft if batching else {}
        allowed=(self._task is None and self._project_context is None and not self.clean_repair_active()
                 and bool(e and not e.get('whole_area') and self._is_white_return(row)))
        previous=combo.blockSignals(True)
        from .roundtrip_style_preferences import resolved_fill_mode
        combo.setCurrentIndex(max(0,combo.findData(draft.get('ink_fill',resolved_fill_mode(e or {})))))
        combo.blockSignals(previous)
        combo.setEnabled(allowed)
        combo.close_stale_popup()
        face=self.ink_face_combo
        previous=face.blockSignals(True)
        face.setCurrentIndex(max(0,face.findData(draft.get('ink_face',(e or {}).get('ink_face','original')))))
        face.blockSignals(previous)
        face.setEnabled(allowed)
        face.close_stale_popup()
        self.ink_palette_btn.setEnabled(allowed)
        self.ink_palette_btn.setText('自定义填色与描边…' + (' · 已设置' if (e or {}).get('ink_palette') else ''))
        self.white_face_preset.setEnabled(allowed)
        self.full_white_preset.setEnabled(allowed)
        self.pure_black_preset.setEnabled(allowed)
        self.inner_edge_preset.setEnabled(allowed)
        self.thin_outline_preset.setEnabled(allowed)
        self.thick_outline_preset.setEnabled(allowed)
        self.connected_backing_preset.setEnabled(allowed)
        self.connected_backing_preset.setText('取消连片白底' if ((bool(members) and all(x.get('connected_backing') is True for x in members)) if batching else (e or {}).get('connected_backing') is True) else '连片白底')
        self.contrast_ink_preset.setEnabled(allowed)
        self.contrast_ink_preset.setText('取消贴字白边' if ((bool(members) and all(x.get('ink_palette',{}).get('contrast')=='adaptive' for x in members)) if batching else (e or {}).get('ink_palette',{}).get('contrast')=='adaptive') else '清晰强化·贴字白边')
        self.block_ink_preset.setEnabled(allowed)
        self.block_ink_preset.setText('取消连片白底' if ((bool(members) and all(x.get('ink_palette',{}).get('contrast')=='block' for x in members)) if batching else (e or {}).get('ink_palette',{}).get('contrast')=='block') else '清晰强化·连片白底')
        dark_active=((bool(members) and all(x.get('ink_palette',{}).get('contrast')=='dark_white' for x in members))
                     if batching else (e or {}).get('ink_palette',{}).get('contrast')=='dark_white')
        output=self._edit_result_path(row)
        dark_ready=bool((row or {}).get('imported_clean'))
        if dark_ready and output and Path(output).is_file():
            try:dark_ready=bool(json.loads(service.workspace_sidecar(self.dest,output).read_text(encoding='utf-8')).get('full_sheet_lettering'))
            except (OSError,ValueError,TypeError,AttributeError):dark_ready=False
        self.dark_white_preset.setEnabled(bool(allowed and (dark_ready or dark_active)))
        self.dark_white_preset.setText('取消白字' if dark_active else '一键变白字')
        self.remove_ink_fill_btn.setEnabled(allowed)
        self.remove_ink_outline_btn.setEnabled(allowed)
        reset_ok=bool(allowed and not batching and e and not e.get('no_paste')
                      and e['id'] not in (row or {}).get('direct_excluded',set()))
        if reset_ok and output:
            # Do not alias duplicate boxes or trigger a full-page fallback.
            reset_ok=e['id'] in self._result_boxes(row,output)
            try:
                reset_ok=bool(reset_ok and json.loads(service.workspace_sidecar(self.dest,output).read_text(encoding='utf-8')).get('full_sheet_lettering'))
            except (OSError,ValueError,TypeError,AttributeError):reset_ok=False
        self.reset_frame_btn.setEnabled(reset_ok)
        spin=self.ink_outline_px
        previous=spin.blockSignals(True)
        width=draft.get('white_outline_px',(e or {}).get('white_outline_px'))
        spin.setValue(-1 if width is None else width)
        spin.blockSignals(previous)
        spin.setEnabled(allowed)
        self.apply_ink_style_btn.setEnabled(allowed)
        self.result_donor_btn.setVisible(self.view.currentIndex()==3)
        self.result_donor_btn.setEnabled(not batching and allowed and bool(self._edit_result_path(row)))
        self.donor_extension_btn.setEnabled(bool(not batching and allowed and self._can_explicit_extension(row,e)))
        group=(e or {}).get('ink_style_group')
        members=[item for item in (row or {}).get('edits',[])
                 if group and item.get('ink_style_group')==group]
        previous=self.ink_style_sync_checkbox.blockSignals(True)
        self.ink_style_sync_checkbox.setChecked(bool((e or {}).get('ink_style_sync')))
        self.ink_style_sync_checkbox.blockSignals(previous)
        self.ink_style_sync_checkbox.setEnabled(bool(not batching and allowed and len(members)>=2))
        self.ink_style_group_btn.setEnabled(bool(not batching and allowed and row and len(row.get('edits',[]))>=2))
        self.ink_style_group_btn.setText('拆分样式组' if len(members)>=2 else '合并选框样式…')
        self.ink_style_group_btn.setToolTip('拆开当前框的颜色/填充同步组；只改变样式同步关系。'
                                            if len(members)>=2 else
                                            '选择多个框，仅同步其颜色、填充和描边；框的位置和取字范围不会合并。')

    def configure_ink_style_group(self):
        active=self.active_edit()
        token=(active or {}).get('ink_style_group')
        if token and sum(item.get('ink_style_group')==token for item in (self.current() or {}).get('edits',[]))>=2:
            self.split_ink_style_group()
        else:
            self.merge_ink_style_group()

    def merge_ink_style_group(self):
        row=self.current();active=self.active_edit()
        if (not row or not active or self._task is not None or self._project_context is not None
                or not self._is_white_return(row) or active.get('whole_area')):
            self.say('请选择可编辑的白底译图文字框后再合并样式。');return
        dlg=QDialog(self);dlg.setWindowTitle('合并字形样式')
        layout=QVBoxLayout(dlg)
        note=QLabel('选择 2–16 个框后，这些框仍各自保留位置和取字范围，只共享颜色、填充和描边。')
        note.setWordWrap(True);layout.addWidget(note)
        choices=QListWidget(dlg);layout.addWidget(choices)
        indexes={};current=active['id']
        for i,edit in enumerate(row['edits']):
            if edit.get('whole_area') or edit.get('no_paste'):continue
            item=QListWidgetItem(f'{i+1}　{edit["id"]}　{edit.get("label","")}',choices)
            item.setData(ITEM_ROLE,edit['id'])
            item.setFlags(item.flags()|Qt.ItemFlag.ItemIsUserCheckable)
            item.setCheckState(CHECKED if edit['id']==current else UNCHECKED)
            indexes[edit['id']]=i
        buttons=QDialogButtonBox(QDialogButtonBox.StandardButton.Ok|QDialogButtonBox.StandardButton.Cancel)
        layout.addWidget(buttons);buttons.accepted.connect(dlg.accept);buttons.rejected.connect(dlg.reject)
        accept=buttons.button(QDialogButtonBox.StandardButton.Ok);accept.setText('合并样式')
        def selected():
            return tuple(choices.item(i).data(ITEM_ROLE) for i in range(choices.count())
                         if choices.item(i).checkState()==CHECKED)
        def update(*_):accept.setEnabled(2<=len(selected())<=16)
        choices.itemChanged.connect(update);update()
        if dlg.exec()!=QDialog.DialogCode.Accepted:return
        keys=selected()
        if not 2<=len(keys)<=16:return
        edits=copy.deepcopy(row['edits'])
        old_groups={item.get('ink_style_group') for item in edits
                    if item['id'] in keys and item.get('ink_style_group')}
        # Re-group only what the user selected. Any old groups touched by this
        # selection are cleared first, so no hidden member keeps stale sync.
        for item in edits:
            if item.get('ink_style_group') in old_groups:
                item.pop('ink_style_group',None);item.pop('ink_style_sync',None)
        token=uuid.uuid4().hex
        for item in edits:
            if item['id'] in keys:item.update(ink_style_group=token,ink_style_sync=True)
        before=row['edits'];row['edits']=edits
        try:self.save_row_review(row)
        except (OSError,ValueError) as exc:
            row['edits']=before;self.say(f'未能保存样式组：{exc}');return
        self.refresh_table(indexes[current]);self.configure_buttons()
        self.say(f'已合并 {len(keys)} 个框的样式联动；各框原有样式和位置不变。')

    def _toggle_ink_style_sync(self,enabled):
        row=self.current();active=self.active_edit();token=(active or {}).get('ink_style_group')
        members=[item for item in (row or {}).get('edits',[])
                 if token and item.get('ink_style_group')==token]
        if len(members)<2:
            previous=self.ink_style_sync_checkbox.blockSignals(True)
            self.ink_style_sync_checkbox.setChecked(False)
            self.ink_style_sync_checkbox.blockSignals(previous)
            return
        before=[item.copy() for item in members]
        for item in members:
            item['ink_style_sync']=bool(enabled)
        try:self.save_row_review(row)
        except (OSError,ValueError) as exc:
            for item,old in zip(members,before):item.clear();item.update(old)
            self._sync_ink_fill();self.say(f'无法保存样式同步设置：{exc}');return
        self.say('已开启组内样式同步。' if enabled else '已关闭组内同步；之后仅修改当前框。')

    def split_ink_style_group(self):
        row=self.current();active=self.active_edit();token=(active or {}).get('ink_style_group')
        if not row or not active or not token:return
        members=[item for item in row['edits'] if item.get('ink_style_group')==token]
        if len(members)<2:return
        before=[item.copy() for item in members]
        for item in members:
            item.pop('ink_style_group',None);item.pop('ink_style_sync',None)
        try:self.save_row_review(row)
        except (OSError,ValueError) as exc:
            for item,old in zip(members,before):item.clear();item.update(old)
            self.say(f'无法拆分样式组：{exc}');return
        self.refresh_table(self.table.currentRow());self.configure_buttons()
        self.say('已拆分样式组；每个框可独立设置颜色和填充。')

    def _can_explicit_extension(self,row,edit):
        if (not row or not edit or edit.get('donor_only') or self._task is not None or self.clean_repair_active()
                or self._project_context is not None or not self._is_white_return(row)):
            return False
        from .roundtrip_translation_guide import open_region
        region=next((r for r in (row.get('meta') or {}).get('regions',[])
                     if r['id']==edit['id']),None)
        return bool(region and not region.get('focus_review') and (open_region(region) or (
                         row.get('direct_unchecked') and row.get('imported_clean')))
                    and not edit.get('whole_area') and not edit.get('no_paste')
                    and edit['id'] not in row.get('direct_excluded',set()))

    def expand_donor_scope(self):
        row=self.current();edit=self.active_edit()
        if not self._can_explicit_extension(row,edit):
            self.say('先选一个未排除的拟声或开放文字框；气泡需使用导入清底图的直接回贴。')
            return
        region=next(r for r in row['meta']['regions'] if r['id']==edit['id'])
        x,y,u,v=region['gemini_context_bbox_xyxy']
        a,b,c,d=geo.bounds(edit['donor'])
        if a>=u or b>=v or c<=x or d<=y:
            # Recover a stale donor box pointing elsewhere (e.g. archived 0074)
            # without making the incorrect saved range editable by accident.
            self.draw_donor_extension()
            self.say('原取字框偏离该区域。请在配准译图上重新框住整组译字；不改清底。')
            return
        output=self._edit_result_path(row)
        if output and edit['id'] not in self._result_boxes(row,output):
            self.draw_donor_extension()
            return
        self.edit_shape('donor',explicit_extension=True)

    def draw_donor_extension(self,*,mode='rectangle'):
        row=self.current();edit=self.active_edit()
        if not self._can_explicit_extension(row,edit):
            self.say('请选择未排除的开放文字或拟声框；气泡需使用导入清底图的直接回贴。')
            return
        self.begin_draw('donor',mode)
        self._scope_extension_target=(row['source'],edit['id'])
        self.say('在配准译图上只圈完整译字，可超出原导出。松手或闭合后更新；不会扩大旧字清底。')

    def _apply_existing_scope(self,row,edit,changes):
        if self._live_pending():
            self.say('请等译字位置保存完成，再调整样式或取字范围。');return True
        output=self._edit_result_path(row)
        if not output or not self._is_white_return(row) or self._task is not None:return False
        receipt_path=service.workspace_sidecar(self.dest,output)
        try:full_sheet=json.loads(receipt_path.read_text(encoding='utf-8')).get('full_sheet_lettering')
        except (OSError,ValueError,TypeError,AttributeError):full_sheet=False
        key=edit['id'] if full_sheet or 'donor' in changes else self._result_owner(row,output,edit['id'])
        is_placed=key in self._result_boxes(row,output)
        may_add=bool(changes.get('allow_donor_extension') and self._shown_direct_result(row)
                     and (row.get('imported_clean') or edit['id'] in self._direct_eligible(row))
                     and edit['id'] not in row.get('direct_excluded',set()))
        if not is_placed and not may_add and not full_sheet:return False
        self.leave_live_ink()
        # An appearance action must show the updated result, not leave the
        # old registered source visible and make both modes look identical.
        prior_mode=(edit.get('ink_palette') or {}).get('contrast')
        next_mode=(changes.get('ink_palette') or {}).get('contrast')
        contrast_edit=prior_mode in ('adaptive','block','dark_white') or next_mode in ('adaptive','block','dark_white') or 'connected_backing' in changes
        self._scope_requested_view=3 if contrast_edit or changes.get('reset_frame') else self.view.currentIndex()
        self._scope_frame_reset=False
        self._scope_changes_donor='donor' in changes
        self._scope_fill_unavailable=False
        self._scope_fill_owner=None
        self._scope_new_ink=False
        self._scope_batch_count=0;self._scope_batch_unavailable=[]
        self._scope_full_sheet=False
        self.begin('live_scope_apply',[(self._clean_job(),(row['source'],row['return'],
                   copy.deepcopy(row['registered']),copy.deepcopy(row['meta']),self.dest,
                   output,key,changes))])
        return self._task is not None

    def _apply_style_batch(self,row,updates):
        members=self._style_batch_members(row)
        if not members or self._task is not None:return
        selected={e['id'] for e in members}
        if set(updates)!=selected:return
        updates=copy.deepcopy(updates)
        from .roundtrip_ink_palette import without_dark_white
        for member in members:
            patch=updates[member['id']]
            prior=member.get('ink_palette',{})
            if 'ink_palette' not in patch and prior.get('contrast')=='dark_white':
                patch['ink_palette']=without_dark_white(prior)
            if 'ink_fill' in patch:patch['ink_hollow_lock']=patch['ink_fill']=='hollow'
        output=self._edit_result_path(row)
        if output and Path(output).is_file():
            try:full_sheet=bool(json.loads(service.workspace_sidecar(self.dest,Path(output)).read_text()).get('full_sheet_lettering'))
            except(OSError,ValueError,TypeError,AttributeError):full_sheet=False
            if not full_sheet:
                self.say('旧成品缺少整页独立译字层，请先直接回贴整页，再批量修图。原成品未改。');return
            if self._apply_existing_scope(row,members[0],{'ink_batch_updates':updates}):
                self._scope_requested_view=3
                self._style_batch_draft.clear()
            return
        old=[copy.deepcopy(e) for e in members]
        for e in members:e.update(updates[e['id']])
        try:self.save_row_review(row)
        except (ValueError,OSError) as exc:
            for e,prior in zip(members,old):e.clear();e.update(prior)
            self._sync_ink_fill();self.say(f'批量字形未保存：{exc}');return
        self._style_batch_draft.clear()
        row.pop('clean_state',None);row.pop('clean_signature',None)
        self.refresh_table(self.table.currentRow());self.configure_buttons()
        if self.view.currentIndex()==4:self.preview()
        self.say(f'已保存 {len(members)} 框样式，首次回贴时应用；各框保持独立。')

    def _change_ink_appearance(self,field,value,default):
        row=self.current();edit=self.active_edit()
        if self._style_batch_on():
            if self._style_batch_members(row):
                self._style_batch_draft[field]=value
                self.style_multi_label.setText(f'已选 {len(self._style_batch_members(row))} 框 · 参数待应用')
            return
        if not row or not edit:return
        from .roundtrip_style_preferences import resolved_fill_mode
        prior=resolved_fill_mode(edit) if field=='ink_fill' else edit.get(field,default)
        if prior==value:return
        self._apply_ink_appearance(row,edit,{field:value})

    def _apply_ink_appearance(self,row,edit,changes):
        if self._style_batch_on():
            self._apply_style_batch(row,{e['id']:changes for e in self._style_batch_members(row)})
            return
        if ('ink_palette' not in changes and edit.get('ink_palette',{}).get('contrast')=='dark_white'
                and not changes.get('reset_frame') and set(changes)-{'white_outline_px'}):
            from .roundtrip_ink_palette import without_dark_white
            changes=dict(changes,ink_palette=without_dark_white(edit['ink_palette']))
        if 'ink_fill'  in changes:
            changes=dict(changes,ink_hollow_lock=changes['ink_fill']=='hollow')
        if self._apply_existing_scope(row,edit,changes):return
        token=edit.get('ink_style_group') if edit.get('ink_style_sync') else None
        targets=[item for item in row['edits'] if token and item.get('ink_style_group')==token] or [edit]
        old=[item.copy() for item in targets]
        for item in targets:item.update(copy.deepcopy(changes))
        try:self.save_row_review(row)
        except (ValueError,OSError) as exc:
            for item,prior in zip(targets,old):item.clear();item.update(prior)
            self._sync_ink_fill()
            self.say(f'字形设置未保存：{exc}');return
        row.pop('clean_state',None);row.pop('clean_signature',None)
        self.refresh_table(self.table.currentRow())
        self.configure_buttons()
        if self.view.currentIndex()==4:self.preview()
        self.say('已更新组内透明译字；首次回贴时使用这些样式。' if len(targets)>1
                 else '已更新本框透明译字；首次回贴时使用此样式。')

    def reset_frame_ink(self):
        row,edit=self.current(),self.active_edit()
        if not row or not edit or not self.reset_frame_btn.isEnabled():return
        output=self._edit_result_path(row)
        if output:
            if self._apply_existing_scope(row,edit,{'reset_frame':True}):
                self._scope_requested_view=3
            else:self.say('请选择一个有独立译字层的框；未修改成品。')
            return
        # Before first paste, the same initialization only touches the
        # selected review row, not synchronized styles or detector geometry.
        old=copy.deepcopy(edit)
        edit.update(ink_face='original',ink_fill='auto',ink_palette={},white_outline_px=None,
                    ink_hollow_lock=False,ink_style_sync=False,connected_backing=None,connected_backing_px=None,paste_offset=[0,0],paste_scale=100)
        try:self.save_row_review(row)
        except (ValueError,OSError) as exc:
            edit.clear();edit.update(old);self._sync_ink_fill()
            self.say(f'初始化未保存：{exc}');return
        row.pop('clean_state',None);row.pop('clean_signature',None)
        self.refresh_table(self.table.currentRow());self.configure_buttons()
        if self.view.currentIndex()==4:self.preview()
        self.say('已初始化本框，未修改其他框。')

    def remove_ink_fill(self):
        row=self.current();edit=self.active_edit()
        if row and edit and self.remove_ink_fill_btn.isEnabled():
            self._apply_ink_appearance(row,edit,{'ink_fill':'hollow'})

    def remove_ink_outline(self):
        row=self.current();edit=self.active_edit()
        if row and edit and self.remove_ink_outline_btn.isEnabled():
            self._apply_ink_appearance(row,edit,{'white_outline_px':0})

    def apply_current_ink_appearance(self):
        row=self.current();edit=self.active_edit()
        if self._style_batch_on():
            if not self._style_batch_draft:self.say('请先调整下拉参数或白边宽度，再点击应用。');return
            self._apply_style_batch(row,{e['id']:self._style_batch_draft for e in self._style_batch_members(row)});return
        if row and edit:
            self._apply_ink_appearance(row,edit,{'ink_face':self.ink_face_combo.currentData(),
                                                 'ink_fill':self.ink_fill_combo.currentData(),
                                                 'white_outline_px':self.ink_outline_px.value() if self.ink_outline_px.value()>=0 else None})

    def apply_inner_edge_preset(self):
        row=self.current();edit=self.active_edit()
        if row and edit and self.inner_edge_preset.isEnabled():
            current=self.ink_outline_px.value()
            from .roundtrip_style_preferences import resolved_fill_mode
            # One-click complete white outline: merge into the existing
            # palette (keep face/counter colours) instead of replacing
            # it, force both sides + white rim, drop contrast capping so
            # the width is uniform.  Renders through the same ring_mask
            # complete band as the automatic pipeline.
            def complete(e):
                palette={k:v for k,v in (e.get('ink_palette') or {}).items() if k!='contrast'}
                palette.update(sides='both',outline='#FFFFFF')
                return {'ink_fill':resolved_fill_mode(e),'ink_palette':palette,
                        'white_outline_px':current if current>=1 else 3}
            if self._style_batch_on():
                self._apply_style_batch(row,{e['id']:complete(e) for e in self._style_batch_members(row)});return
            self._apply_ink_appearance(row,edit,complete(edit))

    @staticmethod
    def _outline_preset_width_for(edit,preset):
        # Glyph size from the donor shape: a vertical column is one em
        # wide, a horizontal row one em tall, a single SFX glyph is
        # roughly square, so the short side tracks em.  The width
        # itself comes from the shared automatic-pipeline preset rule.
        from .roundtrip_sfx_backing import outline_preset_width
        em=40.
        shape=(edit or {}).get('donor') or (edit or {}).get('clear')
        if shape is not None:
            try:
                a,b,c,d=geo.bounds(shape)
                em=float(max(12,min(c-a,d-b)))
            except Exception:
                pass
        return outline_preset_width(em,preset)

    def apply_outline_preset(self,preset):
        row=self.current();edit=self.active_edit()
        button=self.thin_outline_preset if preset=='thin' else self.thick_outline_preset
        if row and edit and button.isEnabled():
            from .roundtrip_style_preferences import resolved_fill_mode
            def complete(e):
                palette={k:v for k,v in (e.get('ink_palette') or {}).items() if k!='contrast'}
                palette.update(sides='both',outline='#FFFFFF')
                return {'ink_fill':resolved_fill_mode(e),'ink_palette':palette,
                        'white_outline_px':self._outline_preset_width_for(e,preset)}
            if self._style_batch_on():
                self._apply_style_batch(row,{e['id']:complete(e) for e in self._style_batch_members(row)});return
            self._apply_ink_appearance(row,edit,complete(edit))

    def apply_connected_backing_preset(self):
        row=self.current();edit=self.active_edit()
        if row and edit and self.connected_backing_preset.isEnabled():
            current=self.ink_outline_px.value()
            def complete(e):
                on=e.get('connected_backing') is not True
                return {'connected_backing':on,
                        'connected_backing_px':current if on and current>=1 else None}
            if self._style_batch_on():
                self._apply_style_batch(row,{e['id']:complete(e) for e in self._style_batch_members(row)});return
            self._apply_ink_appearance(row,edit,complete(edit))

    def apply_pair_outline_preset(self,preset):
        edit=self.active_edit()
        self.apply_pair_outline_width(self._outline_preset_width_for(edit,preset))

    def apply_contrast_ink_preset(self):
        self._apply_contrast_mode('adaptive',self.contrast_ink_preset)

    def apply_block_ink_preset(self):
        self._apply_contrast_mode('block',self.block_ink_preset)

    def apply_dark_white_preset(self):
        row,edit=self.current(),self.active_edit()
        if not row or not edit or not self.dark_white_preset.isEnabled():return
        from .roundtrip_ink_palette import without_dark_white
        members=self._style_batch_members(row) if self._style_batch_on() else [edit]
        cancel=bool(members) and all(e.get('ink_palette',{}).get('contrast')=='dark_white' for e in members)
        updates={}
        for e in members:
            p=dict(e.get('ink_palette') or {})
            if cancel:p=without_dark_white(p)
            elif p.get('contrast')!='dark_white':
                p['before_dark_contrast']=p.get('contrast','none')
                p['contrast']='dark_white'
            updates[e['id']]={'ink_palette':p}
        if self._style_batch_on():self._apply_style_batch(row,updates)
        else:self._apply_ink_appearance(row,edit,updates[edit['id']])

    def _apply_contrast_mode(self,mode,button):
        row=self.current();edit=self.active_edit()
        if not row or not edit or not button.isEnabled():return
        from .roundtrip_style_preferences import resolved_fill_mode
        if self._style_batch_on():
            members=self._style_batch_members(row)
            cancel=bool(members) and all(e.get('ink_palette',{}).get('contrast')==mode for e in members)
            updates={}
            for e in members:
                p=dict(e.get('ink_palette') or {})
                from .roundtrip_ink_palette import without_dark_white
                if p.get('contrast')=='dark_white':p=without_dark_white(p)
                if cancel:
                    for name in ('contrast','outline','sides'):p.pop(name,None)
                else:p.update(contrast=mode,outline='#FFFFFF',sides='both')
                updates[e['id']]={'ink_palette':p,'white_outline_px':None if cancel else 8,'ink_fill':resolved_fill_mode(e)}
            self._apply_style_batch(row,updates);return
        fill=resolved_fill_mode(edit)
        palette=dict(edit.get('ink_palette') or {})
        from .roundtrip_ink_palette import without_dark_white
        if palette.get('contrast')=='dark_white':palette=without_dark_white(palette)
        if palette.pop('contrast',None)==mode:
            palette.pop('outline',None);palette.pop('sides',None)
            self._apply_ink_appearance(row,edit,{'ink_palette':palette,'white_outline_px':None,'ink_fill':fill})
        else:
            palette.update(contrast=mode,outline='#FFFFFF',sides='both')
            self._apply_ink_appearance(row,edit,{'ink_palette':palette,'white_outline_px':8,'ink_fill':fill})

    def apply_white_face_preset(self):
        row=self.current();edit=self.active_edit()
        if row and edit and self.white_face_preset.isEnabled():
            # No white rim around a white face: it only fattens the
            # glyph into a blob on dark art.  The retained keyline is
            # the separator; the user can still add a rim manually.
            self._apply_ink_appearance(row,edit,{'ink_face':'white_rim','ink_fill':'auto','ink_palette':{},
                                                  'white_outline_px':0})

    def apply_pure_black_preset(self):
        row=self.current();edit=self.active_edit()
        if row and edit and self.pure_black_preset.isEnabled():
            self._apply_ink_appearance(row,edit,{'ink_face':'original','ink_fill':'hollow',
                                                  'ink_palette':{'face':'#000000'},'white_outline_px':0})

    def apply_full_white_preset(self):
        row=self.current();edit=self.active_edit()
        if row and edit and self.full_white_preset.isEnabled():
            self._apply_ink_appearance(row,edit,{'ink_face':'white','ink_fill':'solid_white','ink_palette':{},
                                                  'white_outline_px':0})

    def edit_ink_palette(self):
        from .roundtrip_palette_dialog import InkPaletteDialog
        row=self.current();edit=self.active_edit()
        if self._style_batch_on():
            members=self._style_batch_members(row)
            edit=edit if edit in members else (members[0] if members else None)
        if not row or not edit or not self.ink_palette_btn.isEnabled():
            return
        selected=edit['id'];batch_context=tuple(e['id'] for e in self._style_batch_members(row)) if self._style_batch_on() else None
        dialog=InkPaletteDialog(edit,self)
        if (dialog.exec()==QDialog.DialogCode.Accepted and row is self.current()
                and ((batch_context is not None and batch_context==tuple(e['id'] for e in self._style_batch_members(row))) or
                     (batch_context is None and self.active_edit() and self.active_edit()['id']==selected)) and dialog.changes):
            from .roundtrip_style_preferences import resolved_fill_mode
            changes=dialog.changes if self._style_batch_on() else {k:v for k,v in dialog.changes.items()
                     if (resolved_fill_mode(edit) if k=='ink_fill' else edit.get(k))!=v}
            if changes:self._apply_ink_appearance(row,edit,changes)

    def _ink_combo_context(self):
        row=self.current();edit=self.active_edit()
        return (id(row),edit.get('id'),tuple(sorted(self._style_batch_ids)) if self._style_batch_on() else ()) if row is not None and edit is not None else None

    def _queue_ink_combo(self,combo,index,field,default):
        context=self._ink_combo_context()
        if not combo.isEnabled() or context is None or not 0<=index<combo.count():return
        # Capture the explicit selection rather than reading currentData
        # later (configure_buttons can resync the combobox). Never rebuild
        # the layout, change page/view or start a worker from inside a
        # native popup's triggered/activated signal stack.
        self._pending_ink_combo=(context,combo,field,combo.itemData(index),default)
        self._ink_combo_timer.start(0)

    def _commit_ink_combo(self):
        request=self._pending_ink_combo
        if request is None:return
        context,combo,field,value,default=request
        if combo._stable_popup is not None:
            # User selection has committed, but platform hide/destruction
            # may be a turn later. Do not start a worker until the menu is
            # closed; hide outside the menu activation callback.
            combo.hidePopup()
            self._ink_combo_timer.start(0)
            return
        self._pending_ink_combo=None
        if self._task is not None or not combo.isEnabled() or context!=self._ink_combo_context():
            self._sync_ink_fill()
            return
        self._change_ink_appearance(field,value,default)

    def change_ink_face(self,index):
        self._queue_ink_combo(self.ink_face_combo,index,'ink_face','original')

    def change_ink_fill(self,index):
        self._queue_ink_combo(self.ink_fill_combo,index,'ink_fill','auto')

    def change_ink_outline(self,value):
        if self.ink_outline_px.isEnabled():
            self._change_ink_appearance('white_outline_px',None if value<0 else value,None)

    def _sync_original_restore(self):
        row=self.current()
        supported=self._project_context is None
        path=self._result_preview_path(row) if supported else None
        self.result_restore_btn.setVisible(True)
        ready=bool(path and row and self.dest and self._task is None and not self.clean_repair_active())
        self.result_restore_btn.setEnabled(ready)
        if ready:
            from .roundtrip_original_restore import can_undo
            try:has_history=can_undo(self.dest,row['source'],path)
            except (ValueError,OSError,TypeError,KeyError):has_history=False
        else:has_history=False
        self.restore_undo_action.setEnabled(has_history)

    def draw_original_restore(self,mode='rectangle'):
        if self._live_pending():
            self.say('请等译字位置保存完成，再恢复原字。');return
        if self._reading_mode:self.toggle_focus()
        row=self.current()
        if not row or not self.result_restore_btn.isEnabled():return
        self.leave_live_ink()
        if self.view.currentIndex()!=3:
            self.view.setCurrentIndex(3)
        self._draw_kind='restore_original'
        self.canvas.set_mode(mode,'clear')
        self.brush_width.setVisible(mode=='brush')
        if mode=='brush':self.canvas.set_live_brush_width(self.brush_width.value())
        self.overlay()
        self.say('在结果图上圈选要恢复的原字。选中的像素会换回原图，区外不变；Esc 可取消。')

    def undo_original_restore(self):
        row=self.current()
        dst=self._result_preview_path(row)
        if not row or not dst or not self.restore_undo_action.isEnabled():return
        self.end_draw()
        self.begin('original_restore_undo',[(self._clean_job(),(row['source'],dst))])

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
        self.canvas.free_placement=bool((self._live_ink or {}).get('free_placement'))
        i=self.view.currentIndex()
        raw=i==0
        sources=raw and self.mark_origins.isChecked()
        self.origin_legend.setVisible(sources)
        self.mark_origins.setEnabled(raw)
        row=self.current() or {}
        if self._reading_mode:
            self.origin_legend.hide()
            self.canvas.boxes([],-1)
            return
        spills=((row.get('registered') or {}).get('metrics') or {}).get('spill_boxes',[]) if i==2 else []
        if i in (2,3) and self._draw_kind in ('translation_brush','add_donor_only'):
            self.canvas.boxes([],-1)
            return
        if i==3 and self._draw_kind=='restore_original':
            self.tip.setText('圈选要恢复的原图文字；选区外不会改动。')
            self.canvas.boxes([],-1)
            return
        donor_gesture=(self._draw_kind=='donor' or self.canvas.mode=='edit' and self.canvas.target=='donor')
        if i==2 and row.get('direct_unchecked') and not donor_gesture:
            eligible=self._direct_eligible(row)
            excluded=self._exclusion_selection(row)
            boxes=[];indices=[]
            for j,e in enumerate(row.get('edits',[])):
                region=eligible.get(e['id'])
                if not region:continue
                shape=region.get('export_outline') or region.get('shape') or region['bbox_xyxy']
                if not geo.is_polygon(shape):shape=region['gemini_context_bbox_xyxy']
                boxes.append({'clear':shape,'direct':shape,'checked':e['id'] not in excluded})
                indices.append(j)
            self.tip.setText('绿色 ✓ 回贴，橙色 □ 保留原样。点图或清单即可切换。')
            selected=indices.index(self.table.currentRow()) if self.table.currentRow() in indices else -1
            self.canvas.boxes(boxes,selected,pick_key='direct',table_indices=indices,style_indices=self._style_batch_indices())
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
            guide='只显示透明译字。选一个框可直接填色或描边；清底和原画不会参与字形计算。'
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
        output=self._edit_result_path(row) if i in (3,4) and self._is_white_return(row) else None
        if output and self._result_preview_path(row)==output:
            from .roundtrip_live_layout import box_at
            output=Path(output)
            boxes=self._result_boxes(row,output)
            cache=row.get('_visible_layout_boxes',())
            owners=cache[2] if len(cache)>2 else {}
            shown_direct=self._shown_direct_result(row)
            session=self._live_ink if self._live_ink and self._live_ink['dst']==output else None
            placement_rows=[];placement_indices=[]
            for idx,edit in enumerate(row.get('edits',[])):
                if owners.get(edit['id'],edit['id'])!=edit['id']:continue
                missing=edit['id'] not in boxes
                if missing and (not shown_direct or edit.get('focus_review')
                                or edit['id'] in row.get('direct_excluded',set())):continue
                is_group=bool(session and session.get('members') and edit['id']==session['key'])
                if session and edit['id']==session['key']:
                    shape=box_at(session)
                elif session and edit['id'] in session.get('members',{}):
                    member=session['members'][edit['id']]
                    shape=box_at(member,[member['offset'][0]+session['offset'][0],member['offset'][1]+session['offset'][1]])
                else:shape=boxes.get(edit['id']) or geo.bounds(edit['donor'])
                placement_rows.append({'id':edit['id'],'clear':edit['clear'],'placement':shape,'layout_group':is_group,'unplaced':missing})
                placement_indices.append(idx)
            active=self.active_edit()
            selected_key=(session['key'] if session else
                          owners.get(active['id'],active['id']) if active else None)
            selected=next((idx for idx,e in enumerate(placement_rows) if e['id']==selected_key),-1)
            if session and selected>=0:
                if self.canvas.target!='placement' or self.canvas.mode!='edit':
                    self.canvas.set_mode('edit','placement')
                self.tip.setText('拖大紫框整体移动。选中框之间的间距不变。' if session.get('members')
                                 else '紫框内拖动可移位，四角可等比缩放。相邻框可用「组合移动」。')
            else:
                if self.canvas.target=='placement':self.canvas.set_mode('pan')
                if i==3:self.tip.setText('紫框可双击移动或缩放。棕虚框尚无独立译字，选中后点「独立取字」；Alt／Option 单击切换重叠框。')
            self.canvas.boxes(placement_rows,selected,pick_key='placement',table_indices=placement_indices,style_indices=self._style_batch_indices())
        elif i==6 and placement_rows:
            selected=placement_indices.index(self.table.currentRow()) if self.table.currentRow() in placement_indices else -1
            self.canvas.boxes(placement_rows,selected,pick_key='placement',table_indices=placement_indices,style_indices=self._style_batch_indices())
        else:
            self.canvas.boxes(edits,self.table.currentRow(),mark_sources=sources,show_outlines=(not raw or sources),
                              spill_boxes=spills,proposal=self._area_proposal,
                              pick_key='donor' if i==2 and self.pick_donor_check.isChecked() else 'clear',style_indices=self._style_batch_indices())
        if self._style_batch_on():self.tip.setText('多选修图：点框或右侧清单选中／取消，青色标记为批量选择；最后点击修图按钮。')
        if i==6 and self.clean_repair_active() and guard:
            self.canvas.show_repair_guard(*guard)

    def check_changed(self,item):
        if self._edits_loading or item.column()!=0:return
        row=self.current()
        if not row:return
        if self._style_batch_on():
            previous=self.table.blockSignals(True)
            if not row.get('direct_unchecked') and 0<=item.row()<len(row['edits']):
                item.setCheckState(CHECKED if row['edits'][item.row()].get('approved') else UNCHECKED)
            self.table.blockSignals(previous)
            self.refresh_review_status();return
        if self.clean_repair_active():
            previous=self.table.blockSignals(True)
            item.setCheckState(CHECKED if row['edits'][item.row()].get('approved') else UNCHECKED)
            self.table.blockSignals(previous)
            return
        if row.get('direct_unchecked'):
            key=row['edits'][item.row()]['id']
            if key not in self._direct_eligible(row):return
            excluded=set(self._exclusion_selection(row))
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
        if not row or (key not in ('add','add_donor_only') and self.active_edit() is None):return
        if key=='add_donor_only' and not (row.get('imported_clean') and row.get('export') and
              row.get('registered') and self._is_white_return(row) and self._task is None
              and self._project_context is None and not self.clean_repair_active()):
            self.say('请先导入可核验的整页清底图、白底译图，再框选未检测译字。');return
        self.view.setCurrentIndex(2 if key in ('donor','add_donor_only') and row.get('registered') else 0)
        self._scope_extension_target=None
        self._draw_kind=key
        self._canvas_tool_mode=mode
        self._sync_canvas_tools()
        self.canvas.set_mode(mode,key)
        self.overlay()
        self.brush_width.setVisible(mode=='brush')
        if mode=='brush':self.canvas.set_live_brush_width(self.brush_width.value())
        self.say({'polygon':'点选轮廓，回车或点首点闭合；右键退一步，Esc 取消。','brush':'按住拖动涂抹，松开生成一个区域；删除选中框可撤销范围，Esc 取消。'}.get(mode,'在预览拖出矩形；Esc 取消。'))

    def end_draw(self):
        if self._draw_kind in ('translation_brush','cleanfix'):
            self.canvas.set_live_brush_width(self.brush_width.value())
        self._draw_kind=None
        self._scope_extension_target=None
        self.brush_width.hide()
        self.canvas.translation_brush_preview_color=None
        self.canvas.set_draw(False)
        if hasattr(self,'canvas_tools'):self._sync_canvas_tools()

    def edit_shape(self,key,*,explicit_extension=False):
        row=self.current()
        if not row or not self.active_edit():return
        self.view.setCurrentIndex(2 if key=='donor' and row.get('registered') else 0)
        self._scope_extension_target=None
        edit=self.active_edit()
        if key=='donor' and explicit_extension and self._can_explicit_extension(row,edit):
            self._scope_extension_target=(row['source'],edit['id'])
        self.canvas.set_mode('edit',key)
        self.overlay()
        self.say('拖大蓝框，留出整组笔画和标点。松手只更新译字，不改清底。贴入位置请在结果图拖紫框。'
                 if self._scope_extension_target else
                 '拖边、角、顶点或内部；多边形双击边加点、右键顶点删点。已有回贴结果时，松手自动更新本框。')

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
        if not row:return
        if row.get('separation_undo') and self._task is None:
            (edits,meta),excluded=row['separation_undo']
            if self._commit_separation(row,edits,meta,self.table.currentRow(),description='已撤销上一次译字框分离',exclude=excluded):
                row.pop('separation_undo',None)
            return
        if not row.get('undo'):return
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
        if key=='restore_original':
            dst=self._result_preview_path(row)
            self.end_draw()
            if dst is not None:
                self.begin('original_restore_apply',[(self._clean_job(),(row['source'],dst,value))])
            return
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
        if key=='add_donor_only':
            try:
                from .roundtrip_donor_pick import select
                edit,meta=select(row,self._direct_edits(row),self.dest,value)
                self.end_draw()
                edits=copy.deepcopy(row['edits'])+[edit]
                self._commit_separation(row,edits,meta,len(edits)-1,description='已新增独立译字层（未更改清底）')
            except (OSError,ValueError) as exc:self.say(str(exc))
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

    def _commit_separation(self,row,edits,meta,index,*,description,exclude=None,open_layout=False):
        if self._live_pending():
            self.say('请等译字位置保存完成，再分离框。');return False
        # Keep verified source/return and authorization manifest intact.
        # The previous image remains on disk; its layout signature is now stale.
        before=(row['edits'],row['meta'])
        was={k:row[k] for k in ('output','direct_output_signature','direct_unchecked',
                                'direct_excluded','separation_undo') if k in row}
        direct_before=row.get('direct_unchecked')
        self.leave_live_ink()
        old_excluded=set(row.get('direct_excluded',set()))
        row.update(edits=edits,meta=meta,direct_unchecked=True)
        eligible=self._direct_eligible(row)
        row['direct_excluded']=(old_excluded if exclude is None else set(exclude)) & eligible.keys()
        try:self.save_row_review(row)
        except (OSError,ValueError) as exc:
            row.update(edits=before[0],meta=before[1],direct_excluded=old_excluded,direct_unchecked=direct_before)
            self.say(f'未能保存分离：{exc}');return False
        row['separation_undo']=(before,old_excluded)
        for field in ('clean_state','clean_signature','output','direct_output_signature'):
            row.pop(field,None)
        row['message']=description
        self.paint_queue(self._clean_job())
        self.refresh_table(index)
        self.configure_buttons()
        if row.get('direct_output'):
            if open_layout:self._direct_reopen_key=row['edits'][index]['id']
            self._pending_separation=(row,before,was,index)
            self.start_direct_finish()
            if self._task is None:
                self._direct_reopen_key=None
                self._rollback_separation()
                return False
        else:self.say(description+'；点击「直接回贴」即可应用。')
        return True

    def _rollback_separation(self):
        pending=getattr(self,'_pending_separation',None)
        self._pending_separation=None
        if not pending:return
        row,before,was,index=pending
        row.update(edits=before[0],meta=before[1])
        for k in ('output','direct_output_signature','direct_unchecked','direct_excluded','separation_undo'):
            row.pop(k,None)
        row.update(was)
        try:self.save_row_review(row)
        except (OSError,ValueError) as error:
            self.say(f'旧成品未改，但复核记录回退失败：{error}')
        self.refresh_table(index);self.preview();self.configure_buttons()

    def _can_separate(self,row,edit):
        return bool(row and edit and row.get('return') and self._is_white_return(row)
                    and row.get('imported_clean') and self._task is None
                    and self._project_context is None and not self.clean_repair_active()
                    and not edit.get('focus_review') and not edit.get('donor_only') and edit['id'] not in row.get('direct_excluded',set()))

    @staticmethod
    def _clear_group(edit):
        for field in ('whole_area','whole_area_scope','auto_covered','auto_group','no_paste','layered_issue'):
            edit.pop(field,None)

    def separate_donor(self,checked=False,*,open_layout=False):
        row=self.current();edit=self.active_edit();idx=self.table.currentRow()
        if not self._can_separate(row,edit):
            self.say('分离需本页已导入清底图及白底译图，且该框未排除。');return False
        edits=copy.deepcopy(row['edits'])
        target=edits[idx]
        token=target.get('whole_area')
        for item in edits:
            if item is target or token and item.get('whole_area')==token:self._clear_group(item)
        target.pop('split_ink_mask',None)
        target.update(independent_donor=True,approved=False,kind='layered_ink')
        if target.get('label')=='sfx' and not target.get('allow_donor_extension'):
            from .roundtrip_split import complete_sfx_bounds
            try:
                aligned=Path(row['registered']['path'])
                if sha(aligned)!=row['registered']['aligned_sha256']:
                    raise ValueError('配准预览已变化，请重新导入译图。')
                target['donor']=complete_sfx_bounds(read(aligned),target['donor'])
            except (OSError,ValueError) as exc:
                self.say(str(exc));return False
        return self._commit_separation(row,edits,copy.deepcopy(row['meta']),idx,
                                       description='已设为独立取字，清底图未改',open_layout=open_layout)

    def choose_split_box(self,checked=False):
        row=self.current();edit=self.active_edit()
        if not self._can_separate(row,edit):
            self.say('拆分需本页已导入清底图及白底译图，且该框未排除。');return
        axis,ok=QInputDialog.getItem(self,'拆分当前译字框','切线方向',
                                    ['纵向切（左右）','横向切（上下）'],0,False)
        if not ok:return
        percent,ok=QInputDialog.getInt(self,'拆分当前译字框','切线位置（左侧或上侧占比 %）',50,5,95)
        if ok:self.split_box('x' if axis.startswith('纵') else 'y',percent)

    def split_box(self,axis,percent):
        row=self.current();edit=self.active_edit();idx=self.table.currentRow()
        if not self._can_separate(row,edit):return False
        from .roundtrip_split import divide, exact_partition
        meta=copy.deepcopy(row['meta']);w,h=meta['width'],meta['height']
        exact=None;pose={}
        result=self._shown_direct_result(row)
        try:
            if result:
                if clean_preview.stale_full_sheet(self.dest,result):
                    self._direct_split_after_rebuild=(row,edit['id'],axis,percent)
                    row.pop('clean_state',None);row.pop('clean_signature',None)
                    self.start_direct_finish()
                    if self._task is None:self._direct_split_after_rebuild=None
                    return self._task is not None
                receipt=json.loads(service.workspace_sidecar(self.dest,Path(result)).read_text(encoding='utf-8'))
                if receipt.get('full_sheet_lettering'):
                    from .roundtrip_layer_archive import load
                    _,archive=load(self.dest,Path(result),receipt,(h,w))
                    if not archive:raise ValueError('请先重新回贴当前页，恢复独立译字层。')
                    exact=exact_partition(archive,edit['id'],axis,percent)
                    entry=next(e for e in receipt['regions'] if e['id']==edit['id'])
                    pose={k:entry[k] for k in ('paste_offset','paste_scale') if k in entry}
                    if pose:
                        pose['split_anchor_xy']=entry.get('paste_anchor_xy') or archive['base'][edit['id']][3]
            original=next(r for r in meta['regions'] if r['id']==edit['id'])
            cbox=geo.bounds(edit['clear'])
            dim=0 if axis=='x' else 1
            cut_edge=round(cbox[dim]+(cbox[dim+2]-cbox[dim])*percent/100)
            clears=divide(edit['clear'],axis,percent,w,h,edge=cut_edge)
            donor_shape=edit['donor']
            if not exact and edit.get('label')=='sfx' and not edit.get('allow_donor_extension') and not edit.get('independent_donor'):
                from .roundtrip_split import complete_sfx_bounds
                aligned=Path(row['registered']['path'])
                if sha(aligned)!=row['registered']['aligned_sha256']:
                    raise ValueError('配准预览已变化，请重新导入译图。')
                donor_shape=complete_sfx_bounds(read(aligned),donor_shape)
            dbox=geo.bounds(donor_shape)
            donors=exact[0] if exact else divide(donor_shape,axis,percent,w,h,
                          edge=cut_edge if dbox[dim]<cut_edge<dbox[dim+2] else None)
        except (ValueError,OSError,StopIteration) as exc:self.say(str(exc) or '未找到原框。');return False
        existing={r['id'] for r in meta['regions']}
        new='m'+str(1+max([int(k[1:]) for k in existing if re.fullmatch(r'm\d+',k)] or [0]))
        children=[];regions=[]
        for i,(key,clear,donor) in enumerate(zip((edit['id'],new),clears,donors)):
            part=copy.deepcopy(edit);self._clear_group(part)
            part.update(id=key,clear=clear,donor=donor,origin='koharu_edited' if edit.get('origin')=='koharu' else edit.get('origin','manual'),
                        independent_donor=True,approved=False,kind='layered_ink')
            part.pop('allow_donor_extension',None)
            part.pop('paste_offset',None);part.pop('paste_scale',None)
            part.pop('split_ink_mask',None);part.pop('split_anchor_xy',None)
            if exact:part.update(split_ink_mask=exact[1][i],**copy.deepcopy(pose))
            children.append(part)
            region=copy.deepcopy(original)
            region.update(id=key,shape=clear,bbox_xyxy=geo.bounds(clear),origin=part['origin'],split_parent=original.get('split_parent',original['id']))
            regions.append(region)
        edits=copy.deepcopy(row['edits'])
        token=edit.get('whole_area')
        if token:
            for item in edits:
                if item.get('whole_area')==token:self._clear_group(item)
        if exact:
            for part in edits:
                if part['id'] in exact[2]:part['split_ink_mask']=exact[2][part['id']]
        edits[idx:idx+1]=children
        pos=meta['regions'].index(original);meta['regions'][pos:pos+1]=regions
        return self._commit_separation(row,edits,meta,idx,description='已拆成两个独立取字框，清底图未改')

    def change_shape(self,key,val):
        row=self.current();e=self.active_edit()
        if not row or e is None:return False
        if e.get('donor_only'):
            self.say('独立译字层，仅在结果图修改位置及样式；可删除后重新选取。');return False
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
        manual_extension=(key=='donor' and self._can_explicit_extension(row,e) and (
            self._scope_extension_target==(row['source'],e['id']) or
            bool(row.get('imported_clean') and self._shown_direct_result(row))))

        if val!=e[key] or manual_extension:
            changes={'donor':val}
            if manual_extension or 'allow_donor_extension' in e:
                changes['allow_donor_extension']=manual_extension
            if key=='donor' and self._apply_existing_scope(row,e,changes):
                return True
            layered = (self._is_white_return(row)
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
                if key=='donor' and not within_export and not row.get('imported_clean') and not manual_extension:
                    self.say('取字范围超出透明导出；开放文字可用「越界补取译字」。')
                    self.overlay()
                    return False
            reuse=(key=='clear' and self._project_context is None and bool(row.get('registered'))
                   and bool(row.get('return')) and not e.get('focus_review')
                   and (within_export if layered else scope_contains(e[key],val)))
            self.checkpoint(row)
            e[key]=val;e['approved']=False;e.pop('no_paste',None)
            if key=='donor':
                if manual_extension:e['allow_donor_extension']=True
                else:e.pop('allow_donor_extension',None)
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
                if layered and row.get('registered'):
                    try:self.save_row_review(row)
                    except (ValueError,OSError) as exc:self.say(f'调整有效，但复核记录未能保存：{exc}');return True
                else:self._save_draft(row)
                self.paint_queue(row['source'].stem.casefold())
            self.refresh_table(self.table.currentRow());self.configure_buttons()
            self.say('已保存手动越界范围。没有可更新的已贴框；可直接回贴，或勾选本框后预览清底再回贴。' if manual_extension else
                     '新版取字范围已保存，点「直接回贴」更新本页。' if key=='donor' and layered and row.get('direct_unchecked') else
                     '外扩只用于取字。请重新勾选，然后预览核验。' if key=='donor' and layered and not within_export else
                     '已沿用回传配准。检查译字框也在范围内，然后重新勾选。' if reuse else
                     '范围已调整，已取消该区审核勾选。' if row.get('project_pair') else
                     '清理范围已调整，请重新导出并配准；已取消审核勾选。' if key=='clear' else
                     '译字范围已调整，已取消该区的审核勾选。')
        return True

    def delete_row(self):
        row=self.current();i=self.table.currentRow()
        if row and 0<=i<len(row['edits']):
            if row['edits'][i].get('donor_only'):
                key=row['edits'][i]['id']
                edits=[copy.deepcopy(e) for e in row['edits'] if e['id']!=key]
                meta=copy.deepcopy(row['meta'])
                meta['regions']=[r for r in meta['regions'] if r['id']!=key]
                self._commit_separation(row,edits,meta,min(i,len(edits)-1),description='已还原未归属译字（未更改清底）')
                return
            if row['edits'][i].get('whole_area'):
                self.say('请先拆回检测框，再删除单个检测框。');return
            self.checkpoint(row);row['edits'].pop(i)
            if not row['edits']:row['intentional_empty']=True
            self._invalidate_export(row)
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
