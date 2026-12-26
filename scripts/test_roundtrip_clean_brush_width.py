"""Real Qt clean brush controls/gesture masks, undo, and persisted size."""
import os
os.environ.setdefault('QT_QPA_PLATFORM','offscreen')
from pathlib import Path
import tempfile
import time
import unittest
from unittest.mock import patch
from types import SimpleNamespace
import numpy as np
from PIL import Image
from PySide6.QtCore import QPointF, QPoint, QRect, Qt
from PySide6.QtWidgets import QApplication
from PySide6.QtTest import QTest
from manga_hd_transfer.gui_qt import StudioWindow
from manga_hd_transfer import roundtrip_workspace as ws, roundtrip_imported_clean as imported
from manga_hd_transfer import roundtrip_service as service
import test_roundtrip_batch_direct as fixtures

class CleanBrushWidthTest(unittest.TestCase):
    def test_actual_brush_width_mask_and_undo(self):
        with tempfile.TemporaryDirectory() as tmp,patch.dict(os.environ,{'XDG_CONFIG_HOME':tmp}),patch(
                'manga_hd_transfer.lama_manga_runtime.status',return_value=SimpleNamespace(ready=False)):
            root=ws.create(Path(tmp)/'workspaces','clean')
            src=fixtures.BatchDirectTest._fixture(root,Path(tmp),'a',180)
            plate=np.full((140,180,3),180,np.uint8)
            plate[107:110,39:42]=10
            plate[103:116,126:136]=10
            filename=Path(tmp)/'marked-clean.png';Image.fromarray(plate).save(filename)
            imported.import_page(src,filename,root)
            ws.write_queue(root,[src])
            original_hash=service.sha(src)
            app=QApplication.instance() or QApplication([])
            win=StudioWindow();win.show();win.show_page_key('roundtrip');app.processEvents()
            page=win.loaded_page('roundtrip')
            def idle():
                deadline=time.monotonic()+15
                while time.monotonic()<deadline:
                    app.processEvents()
                    if page._task is None:return
                    time.sleep(.01)
                self.fail(page.status.text())
            def click(button):
                self.assertTrue(button.isEnabled(),(button.text(),page.status.text()))
                QTest.mouseClick(button,Qt.MouseButton.LeftButton);app.processEvents();idle()
            def prepared():return page._clean_repair_state(page.current())['prepared']
            def stroke(x,y,width):
                pos=page.canvas.mapFromScene(QPointF(x,y));end=page.canvas.mapFromScene(QPointF(x+5,y))
                self.assertTrue(page.canvas.viewport().rect().contains(pos))
                QTest.mouseMove(page.canvas.viewport(),pos);app.processEvents()
                self.assertIsNotNone(page.canvas._brush_cursor)
                self.assertEqual(page.canvas._brush_cursor.rect().width(),width)
                QTest.mousePress(page.canvas.viewport(),Qt.MouseButton.LeftButton,pos=pos)
                QTest.mouseMove(page.canvas.viewport(),end,delay=10)
                self.assertEqual(page.canvas._brush_item.pen().width(),width)
                QTest.mouseRelease(page.canvas.viewport(),Qt.MouseButton.LeftButton,pos=end)
                app.processEvents();idle()
            try:
                page.open_portable_workspace(root);idle()
                page.current()['direct_unchecked']=True;page.configure_buttons()
                page.inspector_tabs.setCurrentIndex(page.clean_tools_tab)
                page._show_repair_section("clean")
                win.resize(1250,850);page.main_split.setSizes([220,600,245]);app.processEvents()
                # Both width inputs must be shown without horizontal scrolling.
                scroll=page.repair_scroll
                for widget in (page.clean_brush_width,page.clean_brush_slider):
                    scroll.ensureWidgetVisible(widget);app.processEvents()
                    self.assertTrue(scroll.viewport().rect().contains(QRect(widget.mapTo(scroll.viewport(),QPoint()),widget.size())))
                self.assertEqual(scroll.horizontalScrollBar().maximum(),0)
                page.clean_brush_width.setValue(12)
                self.assertEqual(page.clean_brush_slider.value(),12)
                scroll.ensureWidgetVisible(page.quick_clean_btn);app.processEvents()
                click(page.quick_clean_btn)
                self.assertTrue(page.clean_repair_active(),page.status.text())
                self.assertEqual(page.canvas.brush_width,12)
                stroke(39,108,12)
                first=prepared()
                self.assertEqual(len(first['fixes']),1,page.status.text())
                self.assertEqual(first['fixes'][0]['brush_quality']['backend'],'verified-flat')
                n1=first['fixes'][0]['pixels']
                self.assertTrue(80<n1<260,n1)
                np.testing.assert_array_equal(first['cleaned'][107:110,39:42],180)
                np.testing.assert_array_equal(first['cleaned'][103:116,126:136],10)

                # Changing width during an active brush session updates the
                # actual next mask and hover; workers rearm with same value.
                page.clean_brush_slider.setValue(40);app.processEvents()
                self.assertEqual(page.clean_brush_width.value(),40)
                self.assertEqual(page.canvas.brush_width,40)
                stroke(127,108,40)
                second=prepared()
                self.assertEqual(len(second['fixes']),2,page.status.text())
                n2=second['fixes'][1]['pixels'];self.assertTrue(n2>n1*5,(n1,n2))
                self.assertEqual(page.canvas.brush_width,40)
                np.testing.assert_array_equal(second['cleaned'],180)
                scroll.ensureWidgetVisible(page.clean_undo_btn);app.processEvents()
                click(page.clean_undo_btn)
                np.testing.assert_array_equal(prepared()['cleaned'],first['cleaned'])
                self.assertEqual(page.canvas.brush_width,40)
                click(page.clean_undo_btn)
                np.testing.assert_array_equal(prepared()['cleaned'],plate)
                self.assertEqual(service.sha(src),original_hash)
                self.assertEqual(page.translation_brush_width.value(),16)
                self.assertEqual(int(page.settings.value('cleanBrushWidth')),40)
                page.settings.sync()
                scroll.ensureWidgetVisible(page.clean_repair_done);app.processEvents()
                click(page.clean_repair_done)
                win.close();app.processEvents()
                win=StudioWindow();win.show();win.show_page_key('roundtrip');app.processEvents()
                page=win.loaded_page('roundtrip')
                self.assertEqual(page.clean_brush_width.value(),40)
                self.assertEqual(page.clean_brush_slider.value(),40)
                print(f'Actual masks: 12px = {n1}, 40px = {n2} pixels')
            finally:
                if page._task:page._task.requestInterruption();page._task.wait(3000)
                win.close();app.processEvents()

if __name__=='__main__':unittest.main()
