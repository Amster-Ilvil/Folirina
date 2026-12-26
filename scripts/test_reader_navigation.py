"""Exercise both real Qt reading entry points, including missing pages."""
import os
os.environ.setdefault('QT_QPA_PLATFORM','offscreen')
from pathlib import Path
import tempfile
import time
import unittest
from unittest.mock import patch
from PIL import Image, ImageDraw
from PySide6.QtCore import QPoint, QPointF, Qt
from PySide6.QtGui import QWheelEvent
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication
from manga_hd_transfer.studio_reader import MangaReaderDialog, ReadingPage
from manga_hd_transfer.gui_qt import StudioWindow
from manga_hd_transfer import roundtrip_workspace as ws

BUTTON=Qt.MouseButton.LeftButton
NO_MOD=Qt.KeyboardModifier.NoModifier
NO_PHASE=Qt.ScrollPhase.NoScrollPhase

def wheel(widget, angle=0, pixel=0, modifiers=NO_MOD, phase=NO_PHASE):
    center=widget.rect().center()
    event=QWheelEvent(QPointF(center),QPointF(widget.mapToGlobal(center)),
                      QPoint(0,pixel),QPoint(0,angle),Qt.MouseButton.NoButton,
                      modifiers,phase,False)
    QApplication.sendEvent(widget,event)
    QApplication.processEvents()

def image(path, n):
    im=Image.new('RGB',(360,520),(230,235,241))
    d=ImageDraw.Draw(im)
    d.rectangle((16,16,344,504),outline=(56,70,85),width=3)
    d.text((130,240),f'PAGE {n}',fill=(16,22,31))
    im.save(path)

class ReaderNavigationTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app=QApplication.instance() or QApplication([])

    def test_dialog_both_modes_buttons_wheel_missing_and_zoom(self):
        with tempfile.TemporaryDirectory() as tmp:
            files=[Path(tmp)/f'{i}.png' for i in range(3)]
            for i,path in enumerate(files):image(path,i+1)
            def resolve(i):
                path=str(files[i])
                return ReadingPage(path,path,'' if i==1 else path)
            dialog=MangaReaderDialog(3,0,resolve)
            dialog.resize(1100,700);dialog.show();self.app.processEvents()
            try:
                result=dialog.panels['result'][2]
                self.assertFalse(dialog.previous_button.isEnabled())
                self.assertTrue(dialog.next_button.isEnabled())
                self.assertLess(dialog.previous_button.mapTo(dialog,QPoint(0,0)).x(),
                                result.mapTo(dialog,QPoint(0,0)).x())
                self.assertGreater(dialog.next_button.mapTo(dialog,QPoint(0,0)).x(),
                                   result.mapTo(dialog,QPoint(result.width()-1,0)).x())
                wheel(result.viewport(),angle=-120)
                self.assertEqual(dialog.page_index,1)
                missing=dialog.panels['result'][3]
                self.assertTrue(missing.isVisible())
                wheel(missing,angle=-120)
                self.assertEqual(dialog.page_index,2)
                self.assertFalse(dialog.next_button.isEnabled())
                wheel(result.viewport(),angle=-120)
                self.assertEqual(dialog.page_index,2)
                wheel(result.viewport(),angle=120)
                self.assertEqual(dialog.page_index,1)
                QTest.mouseClick(dialog.previous_button,BUTTON)
                self.assertEqual(dialog.page_index,0)
                self.assertFalse(dialog.previous_button.isEnabled())
                for _ in range(3):wheel(result.viewport(),pixel=-20,phase=Qt.ScrollPhase.ScrollUpdate)
                self.assertEqual(dialog.page_index,1)
                wheel(missing,pixel=-200,phase=Qt.ScrollPhase.ScrollMomentum)
                self.assertEqual(dialog.page_index,1)
                QTest.mouseClick(dialog.next_button,BUTTON)
                self.assertEqual(dialog.page_index,2)
                wheel(result.viewport(),angle=120,modifiers=Qt.KeyboardModifier.ControlModifier)
                QTest.qWait(110)
                self.assertEqual(dialog.page_index,2)
                dialog.mode.setCurrentIndex(1);self.app.processEvents()
                source=dialog.panels['source'][2]
                self.assertTrue(source.isVisible())
                self.assertLess(dialog.previous_button.mapTo(dialog,QPoint(0,0)).x(),
                                source.mapTo(dialog,QPoint(0,0)).x())
                wheel(source.viewport(),angle=120)
                self.assertEqual(dialog.page_index,1)
                QTest.mouseClick(dialog.previous_button,BUTTON)
                self.assertEqual(dialog.page_index,0)
                QTest.mouseClick(dialog.next_button,BUTTON)
                self.assertEqual(dialog.page_index,1)
                self.assertEqual(dialog.page_number.value(),2)
                self.assertEqual(dialog.page_number.suffix(),' / 3')
                field=dialog.page_number.lineEdit();field.setFocus();field.selectAll()
                QTest.keyClicks(field,'3');QTest.keyClick(field,Qt.Key.Key_Return)
                self.app.processEvents()
                self.assertEqual(dialog.page_index,2)
            finally:dialog.close()

    def test_roundtrip_reader_wheel_buttons_and_restore_editor(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=ws.create(Path(tmp),'reader')
            paths=[root/'00_原图'/f'{i}.png' for i in range(3)]
            for i,path in enumerate(paths):image(path,i+1)
            ws.write_queue(root,paths)
            win=StudioWindow();win.resize(1280,800);win.show();win.show_page_key('roundtrip')
            self.app.processEvents()
            page=win.loaded_page('roundtrip')
            try:
                page.open_portable_workspace(root)
                deadline=time.monotonic()+10
                while page._task is not None and time.monotonic()<deadline:
                    self.app.processEvents();time.sleep(.01)
                self.assertIsNone(page._task)
                # Fixture uses distinct result files; middle page has no result.
                for i in (0,2):
                    row=page.pages[str(i)]
                    out=root/'03_回贴成品'/f'{i}.png'
                    out.parent.mkdir(parents=True,exist_ok=True)
                    image(out,i+1)
                    row['output']=out
                page.book.setCurrentRow(0);page.preview()
                self.assertFalse(page.canvas.reading_mode)
                original_transform=page.canvas.transform().m11()
                wheel(page.canvas.viewport(),angle=120)
                QTest.qWait(110)
                self.assertEqual(page.book.currentRow(),0)
                self.assertNotEqual(page.canvas.transform().m11(),original_transform)
                QTest.mouseClick(page.focus_btn,BUTTON);self.app.processEvents()
                self.assertTrue(page.canvas.reading_mode)
                self.assertTrue(page.reader_header.isVisible())
                self.assertFalse(page._editor_nav_panel.isVisible())
                self.assertFalse(page.result_restore_btn.isVisible())
                self.assertEqual(page.focus_btn.text(),'退出阅读')
                self.assertEqual(page.reader_page_number.value(),1)
                self.assertEqual(page.reader_page_number.suffix(),' / 3')
                self.assertFalse(page.previous_page_btn.isEnabled())
                self.assertTrue(page.next_page_btn.isVisible())
                self.assertLess(page.previous_page_btn.mapTo(page,QPoint()).x(),
                                page.canvas.mapTo(page,QPoint()).x())
                self.assertGreater(page.next_page_btn.mapTo(page,QPoint()).x(),
                                   page.canvas.mapTo(page,QPoint(page.canvas.width()-1,0)).x())
                wheel(page.canvas.viewport(),angle=-120)
                self.assertEqual(page.book.currentRow(),1)
                self.assertEqual(page.reader_page_number.value(),2)
                self.assertIsNone(page.canvas._pix)
                wheel(page.canvas.viewport(),angle=-120)
                self.assertEqual(page.book.currentRow(),2)
                self.assertFalse(page.next_page_btn.isEnabled())
                wheel(page.canvas.viewport(),angle=-120)
                self.assertEqual(page.book.currentRow(),2)
                wheel(page.canvas.viewport(),angle=120,modifiers=Qt.KeyboardModifier.MetaModifier)
                self.assertEqual(page.book.currentRow(),2)
                QTest.mouseClick(page.previous_page_btn,BUTTON)
                self.assertEqual(page.book.currentRow(),1)
                QTest.mouseClick(page.next_page_btn,BUTTON)
                self.assertEqual(page.book.currentRow(),2)
                self.assertEqual(page.reader_page_number.value(),3)
                # Direct jump via real text entry, Enter, and the explicit button.
                def type_page(n,enter=True):
                    field=page.reader_page_number.lineEdit()
                    field.setFocus();field.selectAll()
                    QTest.keyClicks(field,str(n))
                    if enter:QTest.keyClick(field,Qt.Key.Key_Return)
                    else:QTest.mouseClick(page.reader_jump_btn,BUTTON)
                    self.app.processEvents()
                type_page(1)
                self.assertEqual(page.book.currentRow(),0)
                self.assertEqual(page.reader_page_number.value(),1)
                type_page(2,False)
                self.assertEqual(page.book.currentRow(),1)
                self.assertIsNone(page.canvas._pix)
                self.assertEqual(page.reader_page_number.value(),2)
                # Filtering the rail must not renumber or prevent a jump to
                # the selected hidden item; current page is pinned by filter.
                page.queue_filter.search.setText('0.png');page.queue_filter.refresh()
                self.assertEqual(page.reader_page_number.suffix(),' / 3')
                type_page(3)
                self.assertEqual(page.book.currentRow(),2)
                self.assertEqual(page.reader_page_number.value(),3)
                self.assertFalse(page.book.currentItem().isHidden())
                # Filename-aware dialog is the same validated entry point.
                from PySide6.QtCore import QTimer
                from PySide6.QtWidgets import QDialog,QLineEdit,QDialogButtonBox
                def submit():
                    dialog=next((w for w in self.app.topLevelWidgets() if isinstance(w,QDialog) and w.isVisible() and w.windowTitle()=='快捷跳转'),None)
                    if dialog is None:
                        QTimer.singleShot(30,submit);return
                    field=dialog.findChild(QLineEdit)
                    field.setText('1.png')
                    QTest.mouseClick(dialog.findChild(QDialogButtonBox).button(QDialogButtonBox.StandardButton.Ok),BUTTON)
                QTimer.singleShot(30,submit)
                QTest.mouseClick(page.reader_name_jump_btn,BUTTON);self.app.processEvents()
                self.assertEqual(page.book.currentRow(),1)
                self.assertEqual(page.reader_page_number.value(),2)
                page.queue_filter.search.clear();page.queue_filter.refresh()
                # In-progress typing survives unrelated navigation-state sync.
                field=page.reader_page_number.lineEdit()
                field.setFocus();field.selectAll();QTest.keyClicks(field,'3')
                text=field.text();page._sync_page_navigation();self.assertEqual(field.text(),text)
                QTest.keyClick(field,Qt.Key.Key_Return);self.app.processEvents()
                self.assertEqual(page.book.currentRow(),2)
                self.assertEqual(ws.require_manifest(root)['last_page'],'2.png')
                # Invalid programmatic jump and disabled navigation must
                # leave the last real page and durable cursor untouched.
                page.reader_page_number.pageRequested.emit(999)
                self.assertEqual(page.book.currentRow(),2)
                with patch.object(page,'_can_navigate_pages',return_value=False):
                    page._sync_page_navigation()
                    self.assertFalse(page.reader_page_number.isEnabled())
                    self.assertFalse(page.reader_jump_btn.isEnabled())
                    page.reader_page_number.pageRequested.emit(1)
                    self.assertEqual(page.book.currentRow(),2)
                page._sync_page_navigation();self.assertTrue(page.reader_jump_btn.isEnabled())
                self.assertEqual(ws.require_manifest(root)['last_page'],'2.png')
                if os.environ.get('FOLIRINA_READER_SCREENSHOT'):
                    page.canvas_panel.grab().save(os.environ['FOLIRINA_READER_SCREENSHOT'])
                # Both the same original controls and editing wheel behavior return.
                QTest.mouseClick(page.focus_btn,BUTTON);self.app.processEvents()
                self.assertFalse(page.canvas.reading_mode)
                self.assertFalse(page.reader_header.isVisible())
                self.assertTrue(page._editor_nav_panel.isVisible())
                self.assertEqual(page.focus_btn.text(),'阅\n读\n模\n式')
                self.assertFalse(page.reader_page_number.isEnabled())
                self.assertGreaterEqual(page._editor_nav_layout.indexOf(page.previous_page_btn),0)
                self.assertGreaterEqual(page._editor_nav_layout.indexOf(page.next_page_btn),0)
                self.assertEqual(page.previous_page_btn.text(),'上\n一\n页')
                wheel(page.canvas.viewport(),angle=120)
                self.assertEqual(page.book.currentRow(),2)
            finally:
                if page._task:
                    page._task.requestInterruption();page._task.wait(3000);self.app.processEvents()
                win.close()

if __name__=='__main__':
    unittest.main()
