"""Real popup lifecycle and repeated style commits on disposable workspaces."""
import os
os.environ.setdefault('QT_QPA_PLATFORM','offscreen')
from pathlib import Path
import json
import tempfile
import time
import unittest
from unittest.mock import patch

from PySide6.QtCore import QPoint, Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication
from manga_hd_transfer.gui_qt import StudioWindow
from manga_hd_transfer.gui_components import StableComboBox
from manga_hd_transfer import roundtrip_service as service
from manga_hd_transfer import roundtrip_workspace as ws
from manga_hd_transfer.roundtrip_style_preferences import resolved_fill_mode
import test_roundtrip_batch_direct as fixtures


class StylePopupTest(unittest.TestCase):
    def test_real_popup_commit_and_scope_lifecycle(self):
        with tempfile.TemporaryDirectory() as tmp,patch.dict(os.environ,{'XDG_CONFIG_HOME':tmp}):
            staging=Path(tmp)
            root=ws.create(staging/'workspaces','popup')
            sources=[fixtures.BatchDirectTest._fixture(root,staging,name,tint)
                     for name,tint in (('a',80),('b',100))]
            ws.write_queue(root,sources)
            app=QApplication.instance() or QApplication([])
            win=StudioWindow();win.show();win.show_page_key('roundtrip');app.processEvents()
            page=win.loaded_page('roundtrip')

            def idle():
                deadline=time.monotonic()+20
                while time.monotonic()<deadline:
                    app.processEvents()
                    if page._task is None and not page._ink_combo_timer.isActive() and page._pending_ink_combo is None:return
                    time.sleep(.01)
                self.fail('style operation timed out: '+page.status.text())

            def show_menu(combo):
                self.assertIsInstance(combo,StableComboBox)
                self.assertTrue(combo.isEnabled(),page.status.text())
                page.repair_scroll.ensureWidgetVisible(combo)
                app.processEvents()
                # Invoke the same QWidget path as the dropdown arrow.
                QTest.mouseClick(combo,Qt.MouseButton.LeftButton,
                                 pos=QPoint(max(1,combo.width()-12),combo.height()//2))
                app.processEvents()
                menu=combo._stable_popup
                self.assertIsNotNone(menu)
                self.assertTrue(menu.isVisible())
                self.assertIsNone(menu.parentWidget()) # not a popup embedded in the graphics proxy
                self.assertEqual(len(menu.actions()),combo.count())
                return menu

            activations=[]
            def choose(combo,value):
                index=combo.findData(value)
                self.assertGreaterEqual(index,0)
                menu=show_menu(combo)
                QTest.mouseClick(menu,Qt.MouseButton.LeftButton,
                                 pos=menu.actionGeometry(menu.actions()[index]).center())
                app.processEvents()
                idle()
                self.assertIsNone(combo._stable_popup)
                self.assertEqual(combo.currentData(),value)

            try:
                page.open_portable_workspace(root);idle()
                page.book.setCurrentItem(page.pages['a']['item']);page.page_changed()
                page.table.selectRow(0)
                page.inspector_tabs.setCurrentIndex(page.clean_tools_tab)
                page.repair_scroll.setFixedHeight(500)
                page.main_split.setSizes([220,600,245])
                app.processEvents()
                fill=page.ink_fill_combo;face=page.ink_face_combo
                fill.activated.connect(lambda i:activations.append((i,page._task)))
                # The real popup stays open across ordinary state syncs and
                # can be explicitly dismissed with Escape without mutation.
                menu=show_menu(fill)
                for _ in range(3):
                    page._sync_ink_fill();app.processEvents()
                    self.assertTrue(menu.isVisible())
                # Native resize / settle timers cannot dismiss the popup.
                win.resize(win.width()-55,win.height())
                QTest.qWait(350)
                self.assertTrue(menu.isVisible())
                QTest.keyClick(menu,Qt.Key.Key_Escape);app.processEvents()
                self.assertIsNone(fill._stable_popup)
                self.assertFalse(activations)

                for _ in range(2):
                    for value in ('hollow','white','solid_white','auto'):
                        choose(fill,value)
                        self.assertEqual(resolved_fill_mode(page.active_edit()),value)
                self.assertEqual(len(activations),8)
                self.assertTrue(all(task is None for _,task in activations))
                for value in ('white_rim','white','original'):
                    choose(face,value)
                    self.assertEqual(page.active_edit()['ink_face'],value)

                # A queued selection must never land on a different frame.
                fill.showPopup();app.processEvents();self.assertTrue(fill._stable_popup.isVisible())
                page.table.selectRow(1);app.processEvents()
                self.assertIsNone(fill._stable_popup)
                self.assertEqual(resolved_fill_mode(page.active_edit()),'auto')
                page.table.selectRow(0);app.processEvents()
                old=resolved_fill_mode(page.active_edit())
                menu=show_menu(fill)
                menu.actions()[fill.findData('white')].trigger()
                self.assertIsNotNone(page._pending_ink_combo)
                page.book.setCurrentItem(page.pages['b']['item']);page.page_changed()
                idle()
                self.assertEqual(resolved_fill_mode(page.pages['a']['edits'][0]),old)
                self.assertEqual(resolved_fill_mode(page.pages['b']['edits'][0]),'auto')

                # Existing raster output exercises the asynchronous live
                # restyle worker, not only saving a pre-composition setting.
                page.book.setCurrentItem(page.pages['a']['item']);page.page_changed()
                page.table.selectRow(0);app.processEvents()
                page.start_direct_finish();idle()
                self.assertTrue(page.current().get('direct_output'),page.status.text())
                page.inspector_tabs.setCurrentIndex(page.clean_tools_tab);app.processEvents()
                for _ in range(2):
                    for value in ('hollow','auto'):
                        choose(fill,value)
                        self.assertEqual(resolved_fill_mode(page.active_edit()),value)
                        output=page.current()['direct_output']
                        receipt=json.loads(service.workspace_sidecar(root,output).read_text())
                        self.assertEqual(receipt['output_sha256'],service.sha(output))
                self.assertTrue(all(task is None for _,task in activations))
                self.assertTrue(win.isVisible())
            finally:
                if page._task:
                    page._task.requestInterruption();page._task.wait(3000);app.processEvents()
                win.close();app.processEvents()


if __name__=='__main__':unittest.main()
