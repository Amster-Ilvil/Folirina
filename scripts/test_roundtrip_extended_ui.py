"""R24 interactive non-reading workflows not previously covered by R23 tests."""
import os
os.environ.setdefault('QT_QPA_PLATFORM','offscreen')
import copy,json,tempfile,time,unittest
from pathlib import Path
from unittest.mock import patch
import numpy as np
import cv2 as cv
from PIL import Image
from PySide6.QtCore import Qt,QPointF,QTimer
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication,QDialog,QDialogButtonBox,QFileDialog,QInputDialog,QSpinBox,QMessageBox
from manga_hd_transfer.gui_qt import StudioWindow
from manga_hd_transfer import roundtrip_workspace as ws,roundtrip_geometry as geo
from manga_hd_transfer import roundtrip_service as service
from manga_hd_transfer.roundtrip_queue_filter import queue_stage
import test_roundtrip_batch_direct as fixtures

BUTTON=Qt.MouseButton.LeftButton
class ExtendedUI(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.addCleanup(self.tmp.cleanup)
        self.base=Path(self.tmp.name)
        env=patch.dict(os.environ,{'XDG_CONFIG_HOME':self.tmp.name});env.start();self.addCleanup(env.stop)
        self.root=ws.create(self.base/'workspaces','audit')
        self.app=QApplication.instance() or QApplication([])
        self.win=StudioWindow();self.win.resize(1450,940);self.win.show();self.win.show_page_key('roundtrip')
        self.app.processEvents()
        self.p=self.win.loaded_page('roundtrip')
    def tearDown(self):
        if self.p._task:self.p._task.requestInterruption();self.p._task.wait(3000);self.app.processEvents()
        self.win.close();self.app.processEvents()
    def idle(self):
        deadline=time.monotonic()+20
        while time.monotonic()<deadline:
            self.app.processEvents()
            if self.p._task is None:return
            time.sleep(.01)
        self.fail('timeout: '+self.p.status.text())
    def click(self,b):
        self.assertTrue(b.isEnabled(), b.text()+': '+self.p.status.text())
        b.click();self.app.processEvents();self.idle()
    def action(self,button,name):
        a=next((a for a in button.menu().actions() if a.text().startswith(name)),None)
        self.assertIsNotNone(a,name)
        self.assertTrue(a.isEnabled(),a.text())
        a.trigger();self.app.processEvents();self.idle()
    def src(self,name,tint=150):
        p=self.root/'00_原图'/f'{name}.png';Image.new('RGB',(320,420),(tint,tint,tint)).save(p);return p
    def open(self,sources):
        ws.write_queue(self.root,sources);self.p.open_portable_workspace(self.root);self.idle()
    def pos(self,x,y):
        p=self.p.canvas.mapFromScene(QPointF(x,y))
        self.assertTrue(self.p.canvas.viewport().rect().contains(p),(x,y,p))
        return p
    def drag(self,a,b):
        QTest.mousePress(self.p.canvas.viewport(),BUTTON,pos=self.pos(*a))
        QTest.mouseMove(self.p.canvas.viewport(),self.pos(*b),delay=15)
        QTest.mouseRelease(self.p.canvas.viewport(),BUTTON,pos=self.pos(*b));self.app.processEvents();self.idle()
    def polygon(self,points):
        for q in points:QTest.mouseClick(self.p.canvas.viewport(),BUTTON,pos=self.pos(*q))
        QTest.keyClick(self.p.canvas,Qt.Key.Key_Return);self.app.processEvents();self.idle()
    def select(self,key):
        self.p.book.setCurrentItem(self.p.pages[key]['item']);self.app.processEvents()
    def test_geometry_menus_coordinates_invalid_undo_export(self):
        src=self.src('geometry');self.open([src]);p=self.p
        original=service.sha(src)
        # Add an actual polygon and then an actual brush region.
        self.click(p.canvas_tools['polygon']);self.polygon([(50,60),(110,65),(100,123),(57,115)])
        self.assertTrue(geo.is_polygon(p.active_edit()['clear']))
        self.click(p.canvas_tools['brush']);p.brush_width.setValue(24);self.drag((190,190),(220,205))
        self.assertEqual(len(p.current()['edits']),2)
        self.assertTrue(geo.is_polygon(p.active_edit()['clear']))
        # Exact numeric rectangle edit from the menu, through the real modal.
        p.table.selectRow(0);self.app.processEvents()
        def exact():
            d=next((x for x in self.app.topLevelWidgets() if isinstance(x,QDialog) and x.isVisible() and x.windowTitle()=='原图像素位置与尺寸'),None)
            if not d:QTimer.singleShot(20,exact);return
            fields=d.findChildren(QSpinBox)
            for f,v in zip(fields,[44,54,78,68]):f.setValue(v)
            d.findChild(QDialogButtonBox).button(QDialogButtonBox.StandardButton.Ok).click()
        QTimer.singleShot(20,exact)
        self.action(p.clear_box_btn,'精确位置')
        self.assertEqual(geo.bounds(p.active_edit()['clear']),[44,54,122,122])
        # Coordinates entry accepts valid and rejects invalid input.
        target=[42,53,125,127]
        with patch.object(QInputDialog,'getMultiLineText',return_value=(json.dumps(target),True)):
            self.action(p.clear_box_btn,'编辑顶点')
        self.assertEqual(p.active_edit()['clear'],target)
        with patch.object(QInputDialog,'getMultiLineText',return_value=('[-1,0,12,20]',True)):
            self.action(p.clear_box_btn,'编辑顶点')
        self.assertEqual(p.active_edit()['clear'],target)
        self.assertIn('超出',p.status.text())
        self.action(p.clear_box_btn,'转换为可拖')
        self.assertTrue(geo.is_polygon(p.active_edit()['clear']))
        before=copy.deepcopy(p.active_edit()['clear'])
        QTest.keyClick(p.canvas,Qt.Key.Key_Right);self.app.processEvents();self.idle()
        self.assertEqual(p.active_edit()['clear'],geo.translate(before,1,0,320,420))
        self.action(p.donor_box_btn,'复制另一框')
        self.assertEqual(p.active_edit()['donor'],p.active_edit()['clear'])
        self.action(p.donor_box_btn,'重画矩形');self.drag((35,55),(125,130))
        self.assertFalse(geo.is_polygon(p.active_edit()['donor']))
        before=copy.deepcopy(p.active_edit()['donor'])
        self.action(p.donor_box_btn,'涂抹重画');p.brush_width.setValue(18);self.drag((65,80),(90,95))
        self.assertTrue(geo.is_polygon(p.active_edit()['donor']))
        self.click(p.undo_btn);self.assertEqual(p.active_edit()['donor'],before)
        self.action(p.clear_box_btn,'重画多边形');self.polygon([(38,51),(125,51),(128,128),(36,126)])
        # Export reflects geometry; raw image contents remain unchanged.
        self.click(p.export_btn)
        self.assertTrue(p.current()['export'].is_file(),p.status.text())
        self.assertEqual(service.sha(src),original)
        self.assertEqual(len(p.current()['meta']['regions']),2)
        print('geometry: polygon, brush, exact size, coordinates validation, convert, keyboard move, copy range, rectangle & brush redraw, undo, export')
    def test_direct_unselect_all_and_queue_filters(self):
        ready=fixtures.BatchDirectTest._fixture(self.root,self.base,'ready',80)
        raw=self.src('待处理');self.open([ready,raw]);self.select('ready');p=self.p
        self.assertEqual(queue_stage(p.current()),'unpasted')
        self.assertEqual(queue_stage(p.pages['待处理']),'undetected')
        # Search preserves selected page even when hidden by query.
        p.queue_filter.search.setText('待处理');QTest.qWait(120);self.app.processEvents()
        self.assertFalse(p.current()['item'].isHidden())
        self.assertIn('保留当前页',p.queue_filter.count.text())
        self.select('待处理');self.assertTrue(p.pages['ready']['item'].isHidden())
        p.queue_filter.search.clear();QTest.qWait(120);self.app.processEvents()
        self.action(p.queue_filter.stage_button,'待配准');self.assertIn('0 / 2',p.queue_filter.count.text())
        self.action(p.queue_filter.stage_button,'待回贴');self.assertFalse(p.pages['ready']['item'].isHidden())
        self.action(p.queue_filter.stage_button,'全部阶段');self.select('ready')
        original=service.sha(ready)
        self.click(p.direct_pick_btn)
        self.click(p.approve_all_btn)
        self.assertEqual(p.current()['direct_excluded'],set())
        self.assertTrue(p.reset_box_btn.isEnabled(),'直接回贴模式全部勾选，但「取消全选」按钮禁用')
        self.click(p.reset_box_btn)
        self.assertEqual(p.current()['direct_excluded'],set(p._direct_eligible(p.current())))
        self.assertFalse(p.reset_box_btn.isEnabled())
        self.click(p.approve_all_btn);self.assertEqual(p.current()['direct_excluded'],set())
        self.click(p.save_btn)
        self.click(p.reopen_btn)
        self.assertEqual(p.current()['direct_excluded'],set())
        self.assertEqual(service.sha(ready),original)
        self.assertEqual(queue_stage(p.pages['待处理']),'undetected')
        print('queue/direct: search/pinning/stage filter, select all, exclude all, save/reopen')
    def test_redetect_and_batch_worker_with_mock_detector(self):
        # Run the real GUI/QThread and storage paths; only neural inference
        # is substituted. This makes retries and zero-result preservation
        # deterministic without downloading model weights.
        sources=[self.src('det-a'),self.src('det-b')]
        self.open(sources);p=self.p
        original={x:service.sha(x) for x in sources}
        p.model='synthetic-model-for-test'
        p.detect_clean_checkbox.setChecked(False)
        calls=[];response={'regions':1}
        def detected(session,source,*,include_sfx=True):
            calls.append((source.stem,include_sfx))
            meta=service.manual_meta(source)
            boxes=[[30,30,85,85],[120,110,175,160]][:response['regions']]
            meta['regions']=[dict(id=f'g{i}',label='text',origin='detection',
                bbox_xyxy=b,shape=b,gemini_context_bbox_xyxy=b,export_kind='tight_reviewed',
                export_margin=4) for i,b in enumerate(boxes)]
            return meta
        with patch.object(service,'model_session',return_value=object()),patch.object(service,'detect_page',side_effect=detected):
            self.click(p.batch_detect_btn)
            self.assertEqual({key for key,_ in calls},{'det-a','det-b'})
            self.assertTrue(all(len(r['edits'])==1 for r in p.pages.values()))
            self.select('det-a');self.click(p.export_btn)
            old_export=p.current()['export'];before=service.sha(old_export)
            self.assertTrue(p.detect_btn.isEnabled())
            self.assertIn('重新检测',p.detect_btn.text())
            with patch.object(p,'confirm_redetect',return_value=False):
                self.click(p.detect_btn)
            self.assertEqual(len(calls),2)
            self.assertEqual(service.sha(old_export),before)
            response['regions']=0
            with patch.object(p,'confirm_redetect',return_value=True):
                self.click(p.detect_btn)
            self.assertEqual(service.sha(old_export),before)
            self.assertEqual(len(p.current()['edits']),1)
            self.assertIn('保留旧框',p.current()['message'])
            response['regions']=2
            p.sfx_checkbox.setChecked(False)
            with patch.object(p,'confirm_redetect',return_value=True):
                self.click(p.detect_btn)
            self.assertEqual(len(p.current()['edits']),2)
            self.assertFalse(p.current().get('export'))
            self.assertEqual(len(p.pages['det-b']['edits']),1)
            self.assertEqual(calls[-1],('det-a',False))
            self.assertEqual(original,{x:service.sha(x) for x in sources})
        print('detect worker mocked: batch, re-detect cancel, zero results preserve, nonempty replaces, SFX flag')

    def test_original_restore_polygon_brush_and_undo(self):
        src=fixtures.BatchDirectTest._fixture(self.root,self.base,'restore',80)
        self.open([src]);p=self.p
        self.click(p.direct_pick_btn);self.click(p.approve_all_btn)
        p.start_direct_finish();self.idle()
        out=p.current()['direct_output']
        initial=np.asarray(Image.open(out).convert('RGB')).copy()
        original=np.asarray(Image.open(src).convert('RGB')).copy()
        source_hash=service.sha(src)
        from manga_hd_transfer.roundtrip_composite import mask_for
        from manga_hd_transfer.roundtrip_original_restore import HISTORY
        for shape in ('多边形','笔刷'):
            self.action(p.result_restore_btn,'恢复原图 · '+shape)
            if shape=='多边形':self.polygon([(20,27),(70,27),(68,82),(20,82)])
            else:
                p.brush_width.setValue(22);self.drag((24,30),(62,30))
            current=np.asarray(Image.open(out).convert('RGB'))
            receipt=json.loads(service.workspace_sidecar(self.root,out).read_text())
            latest=receipt[HISTORY][-1]
            mask=mask_for(original.shape[:2],latest['shape'])>0
            self.assertGreater(latest['pixels'],0)
            np.testing.assert_array_equal(current[mask],original[mask])
            np.testing.assert_array_equal(current[~mask],initial[~mask])
            self.assertEqual(service.sha(src),source_hash)
            self.action(p.result_restore_btn,'撤销上一次恢复原字')
            np.testing.assert_array_equal(np.asarray(Image.open(out).convert('RGB')),initial)
        print('original restoration: polygon and brush both replace only intended pixels, exact undo')
    def test_reviewed_paste_only_selected_and_batch_confirmation(self):
        sources=[fixtures.BatchDirectTest._fixture(self.root,self.base,name,tint) for name,tint in [('a',245),('b',255)]]
        # The older fixture uses dense solid rectangle glyphs on purpose.
        # Use sparse actual lettering for the reviewed path's matte check.
        for src in sources:
            ret=service.workspace_path(self.root,Path('02_导入回传')/src.name)
            aligned=service.workspace_path(self.root,Path('02_配准预览')/src.name)
            donor=np.full((140,180,3),255,np.uint8)
            cv.putText(donor,'A',(30,65),cv.FONT_HERSHEY_DUPLEX,.8,(0,0,0),2,cv.LINE_AA)
            cv.putText(donor,'B',(101,65),cv.FONT_HERSHEY_DUPLEX,.8,(0,0,0),2,cv.LINE_AA)
            service.save_png(ret,donor);service.save_png(aligned,donor)
            review=service.workspace_path(self.root,Path('复核记录')/(src.stem+'.json'))
            row=json.loads(review.read_text());row.update(return_sha256=service.sha(ret),aligned_sha256=service.sha(aligned))
            original=np.full_like(donor,245 if src.stem=='a' else 255)
            cv.putText(original,'X',(46,51),cv.FONT_HERSHEY_DUPLEX,.8,(0,0,0),2,cv.LINE_AA)
            cv.putText(original,'Y',(116,51),cv.FONT_HERSHEY_DUPLEX,.8,(0,0,0),2,cv.LINE_AA)
            service.save_png(src,original)
            # Re-import the plate against the new source hash and re-export.
            from manga_hd_transfer import roundtrip_imported_clean
            roundtrip_imported_clean.import_page(src,self.base/f'clean-{src.stem}.png',self.root)
            meta=dict(service.manual_meta(src),regions=row['regions'],export_revision=row['export_revision'],detection_attempted=True)
            ex=service.write_export(original,meta,src,self.root)
            meta=json.loads(service.workspace_sidecar(self.root,ex).read_text())
            row.update(source_sha256=meta['source_sha256'],regions=meta['regions'])
            service.save_document(review,row)
        self.open(sources);p=self.p;self.select('a')
        originals={src:service.sha(src) for src in sources}
        p.table.selectRow(1);self.app.processEvents()
        self.click(p.no_paste_btn);self.assertTrue(p.active_edit().get('no_paste'))
        self.click(p.approve_all_btn);self.assertEqual([x['approved'] for x in p.current()['edits']],[True,False])
        self.click(p.reset_box_btn);self.assertFalse(any(x['approved'] for x in p.current()['edits']))
        p.table.selectRow(0);self.app.processEvents()
        self.click(p.next_review_btn)
        self.assertEqual(p.active_edit()['id'],'a')
        self.click(p.approve_all_btn)
        # Actual reviewed preview/finish; this must not silently switch to direct.
        self.click(p.compose_btn);self.assertTrue(p._current_clean(p.current()),p.status.text())
        self.assertTrue(p._current_clean(p.current())['selected_only'])
        self.assertFalse(p._current_clean(p.current()).get('direct'))
        self.click(p.clean_finish_btn)
        out=p.current().get('output')
        self.assertTrue(out and out.is_file(),p.status.text())
        self.assertFalse(p.current().get('direct_unchecked'))
        receipt=json.loads(service.workspace_sidecar(self.root,out).read_text())
        self.assertTrue(receipt.get('regions'),receipt)
        applied=[r['id'] for r in receipt['regions']]
        self.assertEqual(applied,['a'])
        saved=service.sha(out)
        self.select('b');self.click(p.approve_all_btn)
        with patch.object(QMessageBox,'question',return_value=QMessageBox.StandardButton.No):
            self.click(p.batch_compose_btn)
        self.assertFalse(p.current().get('output'))
        with patch.object(QMessageBox,'question',return_value=QMessageBox.StandardButton.Yes):
            self.click(p.batch_compose_btn)
        self.assertTrue(p.current().get('output'),p.status.text())
        self.assertEqual(service.sha(out),saved)
        self.assertEqual(originals,{src:service.sha(src) for src in sources})
        print('reviewed paste: skip marking, bulk review & uncheck, next review, selected-only preview, batch decline/accept, old output unchanged')
if __name__=='__main__':unittest.main()
