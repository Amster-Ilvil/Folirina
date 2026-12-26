"""R35: real UI race, guide inventory and lazy reading regression."""
import os
os.environ.setdefault('QT_QPA_PLATFORM','offscreen')
import tempfile, time, unittest, json
from pathlib import Path
from unittest.mock import patch
from PIL import Image
from PySide6.QtWidgets import QApplication
from PySide6.QtCore import Qt
from PySide6.QtTest import QTest
from manga_hd_transfer.gui_qt import StudioWindow
from manga_hd_transfer import roundtrip_workspace as ws, roundtrip_service as service
from test_roundtrip_scale_controls import fixture

class WorkflowEfficiencyTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.addCleanup(self.tmp.cleanup)
        self.env=patch.dict(os.environ,{'XDG_CONFIG_HOME':self.tmp.name})
        self.env.start();self.addCleanup(self.env.stop)
        self.root=ws.create(Path(self.tmp.name)/'workspaces','r35')
        self.app=QApplication.instance() or QApplication([])
        self.win=StudioWindow();self.win.resize(1400,900);self.win.show();self.win.show_page_key('roundtrip')
        self.app.processEvents();self.p=self.win.loaded_page('roundtrip')
    def tearDown(self):
        if self.p._task:self.p._task.requestInterruption();self.p._task.wait(3000)
        self.win.close();self.app.processEvents()
    def idle(self):
        end=time.monotonic()+35
        while time.monotonic()<end:
            self.app.processEvents()
            if self.p._task is None:return
            time.sleep(.01)
        self.fail(self.p.status.text())
    def open(self):
        first=fixture(self.root,Path(self.tmp.name),'p1')
        second=fixture(self.root,Path(self.tmp.name),'p2')
        ws.write_queue(self.root,[first,second]);self.p.open_portable_workspace(self.root);self.idle()
        self.p.book.setCurrentItem(self.p.pages['p1']['item']);self.app.processEvents()
        return first,second
    def test_fast_finish_commits_and_guards_page_and_layer(self):
        first,second=self.open();p=self.p
        original={f:service.sha(f) for f in (first,second)}
        p.direct_finish_btn.click();self.idle();out=p.current()['direct_output']
        p.view.setCurrentIndex(3);p.table.selectRow(0);self.app.processEvents()
        p.result_move_btn.click();self.idle();self.assertIsNotNone(p._live_ink)
        # Values change immediately; do not allow the 220ms timer to fire yet.
        p.live_x.setValue(22);p.live_y.setValue(-13);p.live_scale.setValue(125)
        self.assertFalse(p.book.isEnabled(),'Page queue must lock until autosave')
        self.assertFalse(p.table.isEnabled())
        self.assertTrue(p._apply_existing_scope(p.current(),p.active_edit(),{'ink_fill':'white'}))
        self.assertIsNone(p._task)
        self.assertTrue(p._live_pending())
        p.view.setCurrentIndex(0)
        self.assertEqual(p.view.currentIndex(),3,'Layer switch would abandon pending save')
        # Programmatic selection must not bypass the disabled rail.
        p.book.setCurrentItem(p.pages['p2']['item'])
        self.assertIs(p.current(),p.pages['p1'])
        self.assertIsNotNone(p._live_ink)
        p.live_done_btn.click();self.idle()
        self.assertIsNone(p._live_ink,p.status.text())
        self.assertTrue(p.book.isEnabled())
        receipt=json.loads(service.workspace_sidecar(self.root,out).read_text())
        region=next(r for r in receipt['regions'] if r['id']=='a')
        self.assertEqual(region['paste_offset'],[22,-13])
        self.assertEqual(region['paste_scale'],125)
        self.assertEqual(receipt['output_sha256'],service.sha(out))
        self.assertEqual(original,{f:service.sha(f) for f in (first,second)})
        p.book.setCurrentItem(p.pages['p2']['item'])
        self.assertIs(p.current(),p.pages['p2'])

    def test_guide_inventory_uses_one_directory_scan_and_preserves_existing(self):
        p=self.p;p.dest=self.root
        images=ws.artifact_directory(self.root,'09_白底翻译图')
        notes=ws.artifact_directory(self.root,'09_白底翻译图',records=True)
        images.mkdir(parents=True,exist_ok=True);notes.mkdir(parents=True,exist_ok=True)
        p.pages={}
        for i in range(300):
            stem=f'{i:04}'
            p.pages[stem]={'source':self.root/'00_原图'/f'{stem}.png','export':True,'meta':{'width':100}}
            if i%3==0:(images/f'{stem}.png').touch()
            if i%3==1:(notes/f'{stem}-翻译说明.txt').touch()
        expected={f'{i:04}' for i in range(300) if i%3==2}
        # User symlink must be reported by the worker, not silently skipped.
        (images/'0001.png').symlink_to(images/'does-not-exist.png');expected.add('0001')
        with patch.object(service,'workspace_path',wraps=service.workspace_path) as path:
            got={k for k,r in p._pending_guide_rows()}
            self.assertEqual(got,expected)
            self.assertLessEqual(path.call_count,2,len(got))
        (images/'0002.png').touch()
        self.assertNotIn('0002',{k for k,r in p._pending_guide_rows()})
        p.pages={}

    def test_pending_page_and_pending_only_batch(self):
        self.open();p=self.p
        first=p.pages['p1'];second=p.pages['p2']
        p.direct_finish_btn.click();self.idle()
        old=service.sha(first['direct_output'])
        self.assertTrue(p.next_pending_page_btn.isEnabled())
        p.next_pending_page_btn.click();self.app.processEvents()
        self.assertIs(p.current(),second)
        p.batch_direct_pending_btn.click();self.idle()
        report=p._last_direct_batch_report
        self.assertEqual(report['current'],['p1'])
        self.assertEqual(report['succeeded'],['p2'])
        self.assertEqual(service.sha(first['direct_output']),old)
        self.assertTrue(second['direct_output'].is_file())
        p.next_pending_page_btn.click()
        self.assertIn('没有其他待处理页',p.status.text())
        self.assertIs(p.current(),second)
        p.batch_direct_pending_btn.click();self.idle()
        self.assertIn('2 页已有当前成品',p.status.text())

    def test_frequent_import_export_are_pinned_and_batch_reachable(self):
        self.open();p=self.p
        for width in (1250,1450):
            self.win.resize(width,850);self.app.processEvents()
            for b in (p.guide_export_btn,p.return_btn):
                self.assertTrue(p.quick_action_panel.isAncestorOf(b))
                self.assertTrue(b.isVisible())
                self.assertGreaterEqual(b.width(),b.minimumSizeHint().width())
            p.tools_btn.setChecked(True);QTest.qWait(20)
            from PySide6.QtWidgets import QScrollArea
            scroll=p.batch_detect_btn.parentWidget()
            while scroll and not isinstance(scroll,QScrollArea):scroll=scroll.parentWidget()
            self.assertIsNotNone(scroll)
            scroll.ensureWidgetVisible(p.batch_direct_pending_btn);self.app.processEvents()
            self.assertEqual(scroll.horizontalScrollBar().maximum(),0)
            self.assertTrue(scroll.viewport().rect().contains(p.batch_direct_pending_btn.mapTo(scroll.viewport(),p.batch_direct_pending_btn.rect().center())))
            p.tools_btn.setChecked(False);QTest.qWait(20)
            self.assertEqual(scroll.verticalScrollBar().value(),0)
    def test_actual_one_click_and_donor_range_entry(self):
        self.open();p=self.p
        p.auto_compose_btn.click();self.idle()
        self.assertTrue(p.current()['direct_output'].is_file(),p.status.text())
        p.view.setCurrentIndex(3);p.table.selectRow(0);self.app.processEvents()
        p.inspector_tabs.setCurrentIndex(p.clean_tools_tab);p._show_repair_section('placement');self.app.processEvents()
        self.assertTrue(p.donor_extension_btn.isEnabled())
        p.donor_extension_btn.click();self.app.processEvents()
        self.assertEqual(p.view.currentIndex(),2)
        self.assertEqual(p.canvas.target,'donor')
        self.assertIn(p.canvas.mode,{'edit','rectangle','polygon'})
        self.assertEqual(p._scope_extension_target,(p.current()['source'],p.active_edit()['id']))
        QTest.keyClick(p.canvas,Qt.Key.Key_Escape);self.app.processEvents()
        p.view.setCurrentIndex(3);p.table.selectRow(0);self.app.processEvents()
        p.result_move_btn.click();self.idle()
        self.assertIsNotNone(p._live_ink)
        p.live_zoom_btn.click();self.app.processEvents()
        p.live_page_btn.click();self.app.processEvents()
        p.live_done_btn.click();self.idle()
    def test_reader_does_not_build_hidden_edit_panel(self):
        self.open();p=self.p
        p.direct_finish_btn.click();self.idle()
        p.focus_btn.click();self.app.processEvents()
        self.assertTrue(p._reading_mode)
        with patch.object(p,'refresh_table',wraps=p.refresh_table) as table, patch.object(p,'configure_buttons',wraps=p.configure_buttons) as controls:
            p.turn_page(1);self.app.processEvents()
            self.assertIs(p.current(),p.pages['p2'])
            self.assertIsNone(p.canvas._pix)  # no result, never display raw
            self.assertEqual(table.call_count,0)
            self.assertEqual(controls.call_count,0)
            p.focus_btn.click();self.app.processEvents()
            self.assertFalse(p._reading_mode)
            self.assertGreaterEqual(table.call_count,1)
            self.assertEqual(p.table.rowCount(),len(p.current()['edits']))

if __name__=='__main__':unittest.main()
